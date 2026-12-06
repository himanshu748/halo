"""Score a base model, a PEFT adapter, or both on matched routing and regression tasks."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config, set_seed

BASE_MODEL = "openai/gpt-oss-20b"
BASE_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SEEDS = (11, 29, 47)
FINAL = "<|channel|>final<|message|>"
ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _object_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    return obj


def _cardinal(text):
    if text in ONES:
        return str(ONES.index(text))
    parts = text.replace("-", " ").split()
    if len(parts) == 1 and parts[0] in TENS:
        return str((TENS.index(parts[0]) + 2) * 10)
    if len(parts) == 2 and parts[0] in TENS and parts[1] in ONES[1:10]:
        return str((TENS.index(parts[0]) + 2) * 10 + ONES.index(parts[1]))
    return text


def score_response(response, answer, prompt=""):
    if isinstance(answer, str):
        text = response.strip().removesuffix(".").casefold()
        if answer.isascii() and answer.isdecimal():
            unit = re.search(r"\bhow many ([a-z]+)\b", prompt.casefold())
            if unit:
                text = text.removesuffix(" " + unit[1])
            return _cardinal(text) == answer
        return text == answer.casefold()
    try:
        return json.loads(response, object_pairs_hook=_object_pairs) == answer
    except (ValueError, RecursionError):
        return False


def extract_response(raw, tokenizer):
    if FINAL in raw:
        raw = raw.split(FINAL, 1)[1]
    elif "<|channel|>" in raw:
        return ""
    for token in tokenizer.all_special_tokens:
        if token in raw:
            raw = raw.split(token, 1)[0]
    return raw.strip()


def _load_suite(data_dir, limit, splits):
    suites = {}
    for split in splits:
        rows = [json.loads(line) for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        if not rows:
            raise ValueError(f"No rows in {split}")
        suites[split] = rows[:limit]
    return suites


def _sample(model, tokenizer, rows, seed, batch_size, max_new_tokens, harmony):
    device = next(model.parameters()).device
    set_seed(seed)
    predictions = []
    for index in range(0, len(rows), batch_size):
        batch = rows[index : index + batch_size]
        conversations = [
            row["messages"][:1] if "messages" in row else [{"role": "user", "content": row["prompt"]}] for row in batch
        ]
        inputs = tokenizer.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            add_generation_prompt=True,
            **({"reasoning_effort": "low"} if harmony else {}),
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row, raw in zip(batch, tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1] :]), strict=True):
            answer = extract_response(raw, tokenizer)
            correct = score_response(answer, row["answer"], row.get("prompt", ""))
            predictions.append({"id": row["id"], "response": answer, "correct": correct})
    return predictions


def evaluate(
    model_id,
    revision,
    adapter,
    paired,
    data_dir,
    seeds,
    batch_size,
    max_new_tokens,
    limit=None,
    *,
    splits=("test", "regression"),
):
    suites = _load_suite(data_dir, limit, splits)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="eager",
        device_map={"": device},
        **({"quantization_config": Mxfp4Config(dequantize=True)} if model_id == BASE_MODEL else {}),
    )
    harmony = model.config.model_type == "gpt_oss"
    report = {}
    arms = ("base", "trained") if paired else ("trained",) if adapter else ("base",)
    for arm in arms:
        if arm == "trained":
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        results = {}
        for seed in seeds:
            results[str(seed)] = {}
            for split, rows in suites.items():
                preds = _sample(model, tokenizer, rows, seed, batch_size, max_new_tokens, harmony)
                results[str(seed)][split] = {
                    "accuracy": sum(p["correct"] for p in preds) / len(preds),
                    "predictions": preds,
                }
        report[arm] = {
            "mean_accuracy": {
                split: sum(result[split]["accuracy"] for result in results.values()) / len(results) for split in suites
            },
            "seeds": results,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--adapter")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", choices=("test", "regression"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.paired and not args.adapter:
        parser.error("--paired requires --adapter")
    if (
        len(set(args.seeds)) != len(args.seeds)
        or min(args.batch_size, args.max_new_tokens, 1 if args.limit is None else args.limit) < 1
    ):
        parser.error("seeds must be distinct and batch size, generation length, and limit must be positive")
    payload = evaluate(
        args.model,
        args.revision or (BASE_REVISION if args.model == BASE_MODEL else None),
        args.adapter,
        args.paired,
        args.data_dir,
        args.seeds,
        args.batch_size,
        args.max_new_tokens,
        args.limit,
        splits=(args.split,) if args.split else ("test", "regression"),
    )
    serialized = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")
    else:
        sys.stdout.write(serialized)


if __name__ == "__main__":
    main()
