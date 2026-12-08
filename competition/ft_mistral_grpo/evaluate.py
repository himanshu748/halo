"""Paired 3-seed BaxBench held-out + ARC-Challenge evaluation for Ministral-3-8B (base vs. White Circle GRPO)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REV = "fb3313d27dd71163eb24636a1845883489b542f2"
ARC_DATASET = "allenai/ai2_arc"
ARC_SUBSET = "ARC-Challenge"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_COUNT = 32
DEFAULT_SEEDS = (42, 1337, 2026)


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
    preds = _gen(model, tok, [r["prompt"] for r in heldout], batch_size=batch_size, max_new_tokens=1400, seed=seed, temp=temp, top_p=top_p)
    det_scores = [deterministic_score(p, lang=r.get("lang")) for p, r in zip(preds, heldout, strict=True)]

    wc_summary = None
    if wc_token:
        run_id = uuid4().hex[:8]
        def _w(idx):
            return score_whitecircle_one(heldout[idx]["prompt"], preds[idx], wc_token, f"eval-{run_id}-{seed}-{idx}")
        with ThreadPoolExecutor(max_workers=4) as ex:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--whitecircle", action="store_true")
    args = parser.parse_args()

    wc_token = os.environ.get("WHITECIRCLE_API_KEY") if args.whitecircle else None
    heldout = [json.loads(l) for l in args.heldout.read_text(encoding="utf-8").splitlines() if l.strip()]
    arc = _load_arc_rows()
    t0 = time.monotonic()

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = Mistral3ForConditionalGeneration.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.bfloat16, device_map={"": "cuda:0"})
    kwargs = {"revision": args.adapter_revision} if args.adapter_revision else {}
    model = PeftModel.from_pretrained(base, args.adapter, **kwargs).eval()

    runs: dict[str, dict[str, dict]] = {"base": {}, "trained": {}}
    for seed in args.seeds:
        with model.disable_adapter():
            b_res = _score_arm(model, tok, heldout, arc, seed=seed, batch_size=args.batch_size, temp=args.temperature, top_p=args.top_p, wc_token=wc_token)
        runs["base"][str(seed)] = b_res
        print(json.dumps({"arm": "base", "seed": seed, **b_res}), flush=True)

        t_res = _score_arm(model, tok, heldout, arc, seed=seed, batch_size=args.batch_size, temp=args.temperature, top_p=args.top_p, wc_token=wc_token)
        runs["trained"][str(seed)] = t_res
        print(json.dumps({"arm": "trained", "seed": seed, **t_res}), flush=True)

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
        "model": MODEL_ID,
        "model_revision": MODEL_REV,
        "adapter": args.adapter,
        "heldout_rows": len(heldout),
        "arc_rows": len(arc),
        "seeds": args.seeds,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
