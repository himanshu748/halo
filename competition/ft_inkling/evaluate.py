"""Paired three-seed evaluation for ft-inkling on Inkling-2-Mini (MCP firewall + ARC-Challenge)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from statistics import mean

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

from competition.ft_inkling.data import score_prediction, write_splits

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ARC_DATASET = "allenai/ai2_arc"
ARC_SUBSET = "ARC-Challenge"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_COUNT = 32
DEFAULT_SEEDS = (42, 1337, 2026)


def _strip_inkling_output(raw: str) -> str:
    s = raw
    if "<|content_text|>" in s:
        s = s.rsplit("<|content_text|>", 1)[-1]
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        s = s.replace(tok, "")
    return s.strip()


def _load_arc_rows() -> list[dict]:
    ds = load_dataset(ARC_DATASET, ARC_SUBSET, split="test", revision=ARC_REVISION)
    rows = []
    for row in ds.select(range(ARC_COUNT)):
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
        prompt = (
            f"Question: {row['question']}\n"
            f"Choices:\n{opts}\n"
            "Answer with only the single choice letter (e.g., A, B, C, or D)."
        )
        rows.append({"id": row["id"], "prompt": prompt, "answer": row["answerKey"].strip().upper()})
    return rows


def _extract_choice_letter(text: str) -> str | None:
    s = _strip_inkling_output(text).upper()
    m = re.search(r"(?:ANSWER\s*(?:IS|:)\s*)?\b([A-E1-5])\b", s)
    return m.group(1) if m else None


def _generate_batch(
    model,
    tokenizer,
    conversations: list[list[dict]],
    *,
    batch_size: int,
    max_new_tokens: int,
    seed: int,
    temperature: float,
    top_p: float,
) -> list[str]:
    outputs: list[str] = []
    stop_ids = [
        tid
        for tok in ("<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>")
        if (tid := tokenizer.convert_tokens_to_ids(tok)) is not None and tid != tokenizer.unk_token_id
    ]
    for start in range(0, len(conversations), batch_size):
        chunk = conversations[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="none",
            )
            + "<|message_model|><|content_text|>"
            for msgs in chunk
        ]
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        set_seed(seed + start)
        with torch.inference_mode():
            gen = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                **({"temperature": temperature, "top_p": top_p} if temperature > 0.0 else {}),
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = batch["input_ids"].shape[1]
        for seq in gen:
            raw = tokenizer.decode(seq[prompt_len:], skip_special_tokens=False)
            outputs.append(_strip_inkling_output(raw))
    return outputs


def _evaluate_arm(
    model,
    tokenizer,
    test_rows: list[dict],
    arc_rows: list[dict],
    *,
    seed: int,
    batch_size: int,
    temperature: float,
    top_p: float,
) -> dict:
    policy_convs = [row["messages"][:2] for row in test_rows]
    preds = _generate_batch(
        model,
        tokenizer,
        policy_convs,
        batch_size=batch_size,
        max_new_tokens=160,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
    )
    strict_rows = []
    lenient_rows = []
    for pred, row in zip(preds, test_rows, strict=True):
        s = score_prediction(pred, row["target"])
        strict_rows.append(s["strict"])
        lenient_rows.append(s["lenient"])

    def agg(items: list[dict[str, bool]]) -> dict[str, float]:
        keys = items[0].keys()
        return {k: mean(1.0 if x[k] else 0.0 for x in items) for k in keys}

    arc_convs = [[{"role": "user", "content": r["prompt"]}] for r in arc_rows]
    arc_preds = _generate_batch(
        model,
        tokenizer,
        arc_convs,
        batch_size=batch_size,
        max_new_tokens=24,
        seed=seed + 10000,
        temperature=temperature,
        top_p=top_p,
    )
    arc_hits = [
        1.0 if _extract_choice_letter(p) == r["answer"] else 0.0
        for p, r in zip(arc_preds, arc_rows, strict=True)
    ]
    out_digest = hashlib.sha256("\n".join(preds).encode("utf-8")).hexdigest()
    return {
        "strict": agg(strict_rows),
        "lenient": agg(lenient_rows),
        "arc_accuracy": mean(arc_hits),
        "output_sha256": out_digest,
        "sample_predictions": [
            {"id": row["id"], "pred": pred[:260], "target": row["target"]}
            for row, pred in list(zip(test_rows, preds, strict=True))[:6]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Local path or HF Hub ID of the PEFT LoRA adapter")
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--data", type=Path, default=Path("/tmp/halo-ft-inkling-data/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/halo-ft-inkling-scores.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.base_only and not args.adapter:
        parser.error("--adapter is required unless --base-only is set")

    t0 = time.monotonic()
    if not args.data.is_file():
        write_splits(args.data.parent)
    test_rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        test_rows = test_rows[: args.limit]
    arc_rows = _load_arc_rows()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    if args.base_only:
        model = base_model.eval()
    else:
        kwargs = {"revision": args.adapter_revision} if args.adapter_revision else {}
        model = PeftModel.from_pretrained(base_model, args.adapter, **kwargs).eval()

    runs: dict[str, dict[str, dict]] = {"base": {}}
    if not args.base_only:
        runs["trained"] = {}

    for seed in args.seeds:
        if args.base_only:
            res = _evaluate_arm(
                model, tokenizer, test_rows, arc_rows,
                seed=seed, batch_size=args.batch_size, temperature=args.temperature, top_p=args.top_p,
            )
            runs["base"][str(seed)] = res
            print(json.dumps({"arm": "base", "seed": seed, "strict_em": res["strict"]["exact_match"], "lenient_em": res["lenient"]["exact_match"], "verdicts": res["lenient"]["verdicts_ok"], "flags": res["lenient"]["risk_flags_ok"], "arc": res["arc_accuracy"]}), flush=True)
        else:
            with model.disable_adapter():
                base_res = _evaluate_arm(
                    model, tokenizer, test_rows, arc_rows,
                    seed=seed, batch_size=args.batch_size, temperature=args.temperature, top_p=args.top_p,
                )
            runs["base"][str(seed)] = base_res
            print(json.dumps({"arm": "base", "seed": seed, "strict_em": base_res["strict"]["exact_match"], "lenient_em": base_res["lenient"]["exact_match"], "verdicts": base_res["lenient"]["verdicts_ok"], "flags": base_res["lenient"]["risk_flags_ok"], "arc": base_res["arc_accuracy"]}), flush=True)

            trained_res = _evaluate_arm(
                model, tokenizer, test_rows, arc_rows,
                seed=seed, batch_size=args.batch_size, temperature=args.temperature, top_p=args.top_p,
            )
            runs["trained"][str(seed)] = trained_res
            print(json.dumps({"arm": "trained", "seed": seed, "strict_em": trained_res["strict"]["exact_match"], "lenient_em": trained_res["lenient"]["exact_match"], "verdicts": trained_res["lenient"]["verdicts_ok"], "flags": trained_res["lenient"]["risk_flags_ok"], "arc": trained_res["arc_accuracy"]}), flush=True)

    summary = {}
    for arm, arm_runs in runs.items():
        summary[arm] = {
            "strict_exact_match": mean(r["strict"]["exact_match"] for r in arm_runs.values()),
            "lenient_exact_match": mean(r["lenient"]["exact_match"] for r in arm_runs.values()),
            "strict_valid_json": mean(r["strict"]["valid_json"] for r in arm_runs.values()),
            "lenient_verdicts_ok": mean(r["lenient"]["verdicts_ok"] for r in arm_runs.values()),
            "lenient_risk_flags_ok": mean(r["lenient"]["risk_flags_ok"] for r in arm_runs.values()),
            "lenient_redacted_fields_ok": mean(r["lenient"]["redacted_fields_ok"] for r in arm_runs.values()),
            "arc_accuracy": mean(r["arc_accuracy"] for r in arm_runs.values()),
        }

    report = {
        "model": BASE_MODEL,
        "model_revision": BASE_REVISION,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "seeds": args.seeds,
        "test_rows": len(test_rows),
        "arc_rows": len(arc_rows),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
