"""Reproducible 3-seed SQLite execution-accuracy evaluator for Nemotron 3.5 Lightning.

Runs identical batched BF16 inference in PyTorch/Transformers (native to halo:blackwell-1.3.0)
on a held-out eval JSONL across 3 seeds, executes every extracted SQL query against its fresh
read-only in-memory SQLite database, and scores exact execution match, schema match, syntax
validity, and per-family accuracy.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

from verifier import compare_results, execute_readonly_sql, extract_sql


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean_std(vals: list[float]) -> tuple[float, float]:
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tasks = _load_jsonl(args.eval_data)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    # Precompute reference execution results deterministically.
    ref_results = {}
    for t in tasks:
        res = execute_readonly_sql(t["schema_sql"], t["seed_sql"], t["reference_sql"])
        assert res.ok, f"Reference SQL failed for {t['task_id']}: {res.error}"
        ref_results[t["task_id"]] = res

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted_prompts: list[str] = []
    for t in tasks:
        messages = [
            {"role": "system", "content": t["system_prompt"]},
            {"role": "user", "content": t["prompt"]},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        formatted_prompts.append(prompt_str)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="cuda",
    )
    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_path)
        model = model.merge_and_unload()
    model.eval()
    load_s = time.time() - t0
    print(f"Loaded {args.model} (lora={args.lora_path or 'none'}) in {load_s:.1f}s", flush=True)

    per_seed_summaries = []
    per_seed_exact_rates = []
    per_seed_exec_ok_rates = []
    family_seed_rates: dict[str, list[float]] = defaultdict(list)
    sample_failures = []

    for seed in args.seeds:
        st0 = time.time()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        completions: list[str] = []
        for start in range(0, len(formatted_prompts), args.batch_size):
            batch_prompts = formatted_prompts[start : start + args.batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_tokens,
                    do_sample=args.temperature > 0.0,
                    temperature=args.temperature if args.temperature > 0.0 else None,
                    top_p=args.top_p if args.temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            for row in gen:
                completions.append(tokenizer.decode(row[in_len:], skip_special_tokens=True))
            print(
                f"  [seed={seed}] generated {min(start + args.batch_size, len(tasks))}/{len(tasks)} "
                f"({time.time() - st0:.1f}s)",
                flush=True,
            )

        exact_cnt = 0
        exec_ok_cnt = 0
        fam_ok: dict[str, int] = defaultdict(int)
        fam_tot: dict[str, int] = defaultdict(int)
        err_types: dict[str, int] = defaultdict(int)

        for t, text in zip(tasks, completions):
            pred_sql = extract_sql(text)
            pred_res = execute_readonly_sql(t["schema_sql"], t["seed_sql"], pred_sql)
            cmp = compare_results(pred_res, ref_results[t["task_id"]])
            fam_tot[t["family"]] += 1
            if cmp["valid_sql"]:
                exec_ok_cnt += 1
            if cmp["exact_exec_match"]:
                exact_cnt += 1
                fam_ok[t["family"]] += 1
            else:
                reason = cmp.get("error") or "result_mismatch"
                err_types[reason] += 1
                if seed == args.seeds[0] and len(sample_failures) < 12:
                    sample_failures.append(
                        {
                            "task_id": t["task_id"],
                            "family": t["family"],
                            "error": reason,
                            "pred_sql": pred_sql[:400],
                        }
                    )

        n = len(tasks)
        exact_rate = exact_cnt / n
        exec_ok_rate = exec_ok_cnt / n
        per_seed_exact_rates.append(exact_rate)
        per_seed_exec_ok_rates.append(exec_ok_rate)
        fam_acc = {k: round(fam_ok[k] / fam_tot[k], 4) for k in sorted(fam_tot)}
        for k, v in fam_acc.items():
            family_seed_rates[k].append(v)

        seed_summary = {
            "seed": seed,
            "n_tasks": n,
            "exact_match_count": exact_cnt,
            "exact_match_rate": round(exact_rate, 4),
            "exec_ok_rate": round(exec_ok_rate, 4),
            "error_breakdown": dict(sorted(err_types.items(), key=lambda kv: -kv[1])),
            "per_family": fam_acc,
            "elapsed_s": round(time.time() - st0, 1),
        }
        per_seed_summaries.append(seed_summary)
        print(
            f"[seed={seed}] exact={exact_cnt}/{n} ({exact_rate*100:.2f}%) "
            f"exec_ok={exec_ok_rate*100:.2f}% elapsed={seed_summary['elapsed_s']}s",
            flush=True,
        )

    mean_exact, std_exact = _mean_std(per_seed_exact_rates)
    mean_exec, std_exec = _mean_std(per_seed_exec_ok_rates)
    per_family_mean = {
        k: {
            "mean": round(_mean_std(v)[0], 4),
            "std": round(_mean_std(v)[1], 4),
        }
        for k, v in sorted(family_seed_rates.items())
    }

    report = {
        "model": args.model,
        "lora_path": args.lora_path or None,
        "eval_data": str(args.eval_data),
        "n_tasks": len(tasks),
        "seeds": args.seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "exact_match_mean": round(mean_exact, 4),
        "exact_match_std": round(std_exact, 4),
        "exec_ok_mean": round(mean_exec, 4),
        "exec_ok_std": round(std_exec, 4),
        "per_family": per_family_mean,
        "per_seed": per_seed_summaries,
        "sample_failures_seed0": sample_failures,
        "total_elapsed_s": round(time.time() - t0, 1),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "FINAL EVAL SUMMARY:",
        json.dumps(
            {
                "model": args.model,
                "lora_path": args.lora_path or None,
                "exact_match_mean_pct": round(mean_exact * 100, 2),
                "exact_match_std_pct": round(std_exact * 100, 2),
                "exec_ok_mean_pct": round(mean_exec * 100, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
