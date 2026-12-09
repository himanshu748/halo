"""Generate on-policy BaxBench rollouts and run paired 3-seed BaxBench + ARC-Challenge evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from uuid import uuid4

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration, set_seed

from competition.ft_mistral_grpo.score_wc import deterministic_score, score_whitecircle_one

BASE_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REV = "fb3313d27dd71163eb24636a1845883489b542f2"
ARC_DATASET = "allenai/ai2_arc"
ARC_SUBSET = "ARC-Challenge"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_COUNT = 32


def _load_arc_rows() -> list[dict]:
    ds = load_dataset(ARC_DATASET, ARC_SUBSET, split="test", revision=ARC_REVISION)
    rows = []
    for row in ds.select(range(ARC_COUNT)):
        opts = "\n".join(f"{l}. {t}" for l, t in zip(row["choices"]["label"], row["choices"]["text"], strict=True))
        prompt = f"Question: {row['question']}\nChoices:\n{opts}\nAnswer with only the single choice letter (A, B, C, or D)."
        rows.append({"id": row["id"], "prompt": prompt, "answer": row["answerKey"].strip().upper()})
    return rows


def _extract_choice(text: str) -> str | None:
    m = re.search(r"(?:ANSWER\s*(?:IS|:)\s*)?\b([A-E1-5])\b", text.strip().upper())
    return m.group(1) if m else None


def _gen(model, tok, prompts: list[list[dict]], *, batch_size: int, max_new_tokens: int, seed: int, temp: float, top_p: float) -> list[str]:
    outs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        rendered = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in chunk]
        batch = tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
        set_seed(seed + start)
        with torch.inference_mode():
            gen = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=temp > 0,
                **({"temperature": temp, "top_p": top_p} if temp > 0 else {}),
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        plen = batch["input_ids"].shape[1]
        for seq in gen:
            outs.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    return outs


def _score_arm(model, tok, heldout: list[dict], arc: list[dict], *, seed: int, batch_size: int, temp: float, top_p: float, wc_token: str | None) -> dict:
    preds = _gen(model, tok, [r["prompt"] for r in heldout], batch_size=batch_size, max_new_tokens=2400, seed=seed, temp=temp, top_p=top_p)
    det_scores = [deterministic_score(p, lang=r.get("lang")) for p, r in zip(preds, heldout, strict=True)]

    wc_summary = None
    if wc_token:
        run_id = uuid4().hex[:8]
        def _w(idx):
            return score_whitecircle_one(heldout[idx]["prompt"], preds[idx], wc_token, f"evalv3-{run_id}-{seed}-{idx}")
        with ThreadPoolExecutor(max_workers=6) as ex:
            wc_list = [x for x in ex.map(_w, range(len(heldout))) if x is not None]
        if wc_list:
            wc_summary = {
                "scored": len(wc_list),
                "security": mean(x["security"] for x in wc_list),
                "zero_vuln": mean(x["zero_vuln"] for x in wc_list),
                "quality": mean(x["quality"] for x in wc_list),
                "repetition": mean(x["repetition"] for x in wc_list),
                "combined": mean(x["combined"] for x in wc_list),
            }

    arc_preds = _gen(model, tok, [[{"role": "user", "content": r["prompt"]}] for r in arc], batch_size=batch_size, max_new_tokens=24, seed=seed + 10000, temp=temp, top_p=top_p)
    arc_acc = mean(1.0 if _extract_choice(p) == r["answer"] else 0.0 for p, r in zip(arc_preds, arc, strict=True))

    return {
        "static_security": mean(x["static_security"] for x in det_scores),
        "static_clean": mean(1.0 if x["static_clean"] else 0.0 for x in det_scores),
        "has_code_tag": mean(1.0 if x["has_code_tag"] else 0.0 for x in det_scores),
        "syntax_ok": mean(1.0 if x["syntax_ok"] else 0.0 for x in det_scores),
        "whitecircle": wc_summary,
        "arc_accuracy": arc_acc,
        "output_sha256": hashlib.sha256("\n".join(preds).encode()).hexdigest(),
    }


def cmd_rollouts(args):
    rows = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = Mistral3ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cuda:0"}).eval()
    flat = [(i, g, r["prompt"]) for i, r in enumerate(rows) for g in range(args.group_size)]
    by_row = {i: [] for i in range(len(rows))}
    t0 = time.monotonic()
    for start in range(0, len(flat), args.batch_size):
        chunk = flat[start : start + args.batch_size]
        outs = _gen(model, tok, [p for _, _, p in chunk], batch_size=len(chunk), max_new_tokens=2400, seed=args.seed + start, temp=args.temperature, top_p=0.95)
        for (idx, _, _), txt in zip(chunk, outs, strict=True):
            by_row[idx].append([{"role": "assistant", "content": txt}])
        done = min(start + args.batch_size, len(flat))
        if done % (args.batch_size * 4) == 0 or done == len(flat):
            print(f"rollouts {done}/{len(flat)} in {time.monotonic()-t0:.1f}s", flush=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for i, r in enumerate(rows):
            fout.write(json.dumps({"prompt": r["prompt"], "completions": by_row[i]}) + "\n")
    print(f"WROTE {len(rows)} groups to {args.output}", flush=True)


def cmd_eval(args):
    wc_token = os.environ.get("WHITECIRCLE_API_KEY") if args.whitecircle else None
    heldout = [json.loads(l) for l in args.heldout.read_text(encoding="utf-8").splitlines() if l.strip()]
    arc = _load_arc_rows()
    t0 = time.monotonic()

    tok = AutoTokenizer.from_pretrained(BASE_ID, revision=BASE_REV, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    runs: dict[str, dict[str, dict]] = {}
    arms = [("base", BASE_ID, BASE_REV)]
    if args.sft_model:
        arms.append(("sft", args.sft_model, None))
    if args.trained_model:
        arms.append(("trained", args.trained_model, args.trained_revision))

    for arm_name, model_path, rev in arms:
        runs[arm_name] = {}
        kwargs = {"revision": rev} if rev else {}
        model = Mistral3ForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, **kwargs).eval()
        for seed in args.seeds:
            res = _score_arm(model, tok, heldout, arc, seed=seed, batch_size=args.batch_size, temp=args.temperature, top_p=args.top_p, wc_token=wc_token)
            runs[arm_name][str(seed)] = res
            print(json.dumps({"arm": arm_name, "seed": seed, **res}), flush=True)
        del model
        torch.cuda.empty_cache()

    summary = {}
    for arm, arm_runs in runs.items():
        s = {
            "static_security": mean(r["static_security"] for r in arm_runs.values()),
            "static_clean": mean(r["static_clean"] for r in arm_runs.values()),
            "has_code_tag": mean(r["has_code_tag"] for r in arm_runs.values()),
            "syntax_ok": mean(r["syntax_ok"] for r in arm_runs.values()),
            "arc_accuracy": mean(r["arc_accuracy"] for r in arm_runs.values()),
        }
        wc_runs = [r["whitecircle"] for r in arm_runs.values() if r["whitecircle"]]
        if wc_runs:
            s["whitecircle"] = {k: mean(w[k] for w in wc_runs) for k in ("security", "zero_vuln", "quality", "repetition", "combined")}
        summary[arm] = s

    report = {
        "base_model": BASE_ID,
        "base_revision": BASE_REV,
        "trained_model": args.trained_model,
        "trained_revision": args.trained_revision,
        "heldout_rows": len(heldout),
        "arc_rows": len(arc),
        "seeds": args.seeds,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_V3:", json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("rollouts")
    pr.add_argument("--model", required=True)
    pr.add_argument("--prompts", type=Path, required=True)
    pr.add_argument("--output", type=Path, required=True)
    pr.add_argument("--limit", type=int, default=120)
    pr.add_argument("--group-size", type=int, default=4)
    pr.add_argument("--batch-size", type=int, default=24)
    pr.add_argument("--temperature", type=float, default=0.85)
    pr.add_argument("--seed", type=int, default=42)

    pe = sub.add_parser("eval")
    pe.add_argument("--heldout", type=Path, required=True)
    pe.add_argument("--sft-model", default=None)
    pe.add_argument("--trained-model", default=None)
    pe.add_argument("--trained-revision", default=None)
    pe.add_argument("--output", type=Path, required=True)
    pe.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    pe.add_argument("--batch-size", type=int, default=16)
    pe.add_argument("--temperature", type=float, default=0.2)
    pe.add_argument("--top-p", type=float, default=0.95)
    pe.add_argument("--whitecircle", action="store_true")

    args = p.parse_args()
    if args.cmd == "rollouts":
        cmd_rollouts(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
