"""Build zero-overlap train/eval datasets for Halo ft-nemotron analytical SQLite post-training.

- Eval split: 200 deterministic tasks from 10 held-out domains (EVAL_DOMAINS), zero LLM dependency.
- Train split: up to 960 tasks from 24 disjoint domains (TRAIN_DOMAINS), with teacher trajectories
  generated via Baseten Model APIs (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B) and rejection-sampled
  with deterministic SQLite execution verification so only 100% exact trajectories are kept.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from schemas import EVAL_DOMAINS, TRAIN_DOMAINS
from tasks import SYSTEM_PROMPT, SqlTask, build_tasks_for_domains
from verifier import compare_results, execute_readonly_sql, extract_sql


BASETEN_ENDPOINT = "https://inference.baseten.co/v1/chat/completions"
DEFAULT_TEACHER_MODEL = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _call_baseten(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = urllib.request.Request(
        BASETEN_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = data.get("usage") or {}
            if reasoning and "<think>" not in content:
                full = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.strip()}"
            else:
                full = content.strip()
            return full, usage
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Baseten API failed after retries: {last_err}")


def _generate_verified_example(
    task: SqlTask,
    api_key: str,
    model: str,
    max_attempts: int,
) -> dict:
    ref_res = execute_readonly_sql(task.schema_sql, task.seed_sql, task.reference_sql)
    assert ref_res.ok, f"Reference SQL failed for {task.task_id}: {ref_res.error}"

    teacher_sys = (
        SYSTEM_PROMPT
        + " Before the ```sql``` block, briefly state in 3-5 concise bullet points how you avoid "
        "fan-out, NULL/anti-join traps, LEFT JOIN filter errors, integer division, and tie-breaking issues."
    )

    total_prompt_tokens = 0
    total_completion_tokens = 0
    for attempt in range(max_attempts):
        temp = 0.2 if attempt == 0 else 0.5
        reply, usage = _call_baseten(
            api_key=api_key,
            model=model,
            system_prompt=teacher_sys,
            user_prompt=task.prompt,
            temperature=temp,
            max_tokens=1400,
            seed=task.db_seed + attempt * 997,
        )
        total_prompt_tokens += int(usage.get("prompt_tokens", 0))
        total_completion_tokens += int(usage.get("completion_tokens", 0))

        pred_sql = extract_sql(reply)
        pred_res = execute_readonly_sql(task.schema_sql, task.seed_sql, pred_sql)
        cmp = compare_results(pred_res, ref_res)
        if cmp["exact_exec_match"]:
            return {
                "accepted": True,
                "attempts": attempt + 1,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "record": {
                    "task_id": task.task_id,
                    "domain_id": task.domain_id,
                    "family": task.family,
                    "db_seed": task.db_seed,
                    "teacher_model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task.prompt},
                        {"role": "assistant", "content": reply},
                    ],
                },
            }

    return {
        "accepted": False,
        "attempts": max_attempts,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "task_id": task.task_id,
        "family": task.family,
    }


def verify_zero_overlap(train_rows: list[dict], eval_rows: list[dict]) -> None:
    train_domains = {r["domain_id"] for r in train_rows}
    eval_domains = {r["domain_id"] for r in eval_rows}
    overlap_domains = train_domains & eval_domains
    assert not overlap_domains, f"Domain overlap detected: {overlap_domains}"

    train_prompts = {r["messages"][1]["content"].strip() for r in train_rows}
    eval_prompts = {r["prompt"].strip() for r in eval_rows}
    overlap_prompts = train_prompts & eval_prompts
    assert not overlap_prompts, f"Prompt overlap detected: {len(overlap_prompts)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--train-variants", type=int, default=4)
    parser.add_argument("--eval-variants", type=int, default=2)
    parser.add_argument("--max-train", type=int, default=960)
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    eval_tasks = build_tasks_for_domains(EVAL_DOMAINS, variants_per_family=args.eval_variants, base_db_seed=90000)
    eval_rows = []
    for t in eval_tasks:
        ref = execute_readonly_sql(t.schema_sql, t.seed_sql, t.reference_sql)
        assert ref.ok and len(ref.rows) > 0, f"Invalid eval task {t.task_id}: {ref.error}"
        eval_rows.append(
            {
                "task_id": t.task_id,
                "split": t.split,
                "domain_id": t.domain_id,
                "family": t.family,
                "variant": t.variant,
                "db_seed": t.db_seed,
                "system_prompt": SYSTEM_PROMPT,
                "prompt": t.prompt,
                "schema_sql": t.schema_sql,
                "seed_sql": t.seed_sql,
                "reference_sql": t.reference_sql,
            }
        )
    eval_path = args.out_dir / "eval_tasks.jsonl"
    _write_jsonl(eval_path, eval_rows)
    print(f"Wrote {len(eval_rows)} eval tasks to {eval_path}")

    if args.eval_only:
        return

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY environment variable is required to generate training trajectories.")

    train_tasks = build_tasks_for_domains(TRAIN_DOMAINS, variants_per_family=args.train_variants, base_db_seed=10000)
    train_tasks = train_tasks[: args.max_train]
    print(f"Generating rejection-sampled trajectories for {len(train_tasks)} train tasks using {args.teacher_model} on Baseten...")

    accepted_records: list[dict] = []
    rejected = 0
    total_ptok = 0
    total_ctok = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_generate_verified_example, t, api_key, args.teacher_model, args.max_attempts): t
            for t in train_tasks
        }
        done = 0
        errors = 0
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception:
                errors += 1
                rejected += 1
                continue
            total_ptok += res["prompt_tokens"]
            total_ctok += res["completion_tokens"]
            if res["accepted"]:
                accepted_records.append(res["record"])
            else:
                rejected += 1
            if done % 25 == 0 or done == len(train_tasks):
                elapsed = time.time() - t0
                print(
                    f"[{done}/{len(train_tasks)}] accepted={len(accepted_records)} rejected={rejected} "
                    f"errors={errors} ptok={total_ptok} ctok={total_ctok} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    accepted_records.sort(key=lambda r: r["task_id"])
    verify_zero_overlap(accepted_records, eval_rows)

    train_path = args.out_dir / "train_sft.jsonl"
    _write_jsonl(train_path, accepted_records)

    meta = {
        "teacher_platform": "Baseten Model APIs",
        "teacher_model": args.teacher_model,
        "train_attempted": len(train_tasks),
        "train_accepted": len(accepted_records),
        "train_rejected": rejected,
        "acceptance_rate": round(len(accepted_records) / max(1, len(train_tasks)), 4),
        "eval_count": len(eval_rows),
        "train_domains": len(TRAIN_DOMAINS),
        "eval_domains": len(EVAL_DOMAINS),
        "prompt_tokens": total_ptok,
        "completion_tokens": total_ctok,
        "estimated_baseten_usd": round(total_ptok * 0.6e-6 + total_ctok * 2.4e-6, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "generation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Dataset generation summary:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
