"""Score paired inventory reconciliation runs on one CUDA GPU."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from competition.ft_mistral.data import DATA_SEED, EVAL_ROWS, build_examples, exact_match

MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
SEEDS = (42, 1729, 31415)


@torch.inference_mode()
def score(model, processor, prompts: list[str], expected: list[str], batch_size: int) -> list[dict]:
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        answers = []
        for start in range(0, len(prompts), batch_size):
            batch = processor.tokenizer(
                prompts[start : start + batch_size], add_special_tokens=False, return_tensors="pt", padding=True
            )
            batch = batch.to("cuda")
            tokens = model.generate(
                **batch,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            answers.extend(
                processor.tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
            )
        correct = sum(exact_match(answer, label) for answer, label in zip(answers, expected, strict=True))
        results.append(
            {"seed": seed, "correct": correct, "examples": len(expected), "exact_match": correct / len(expected)}
        )
    return results


def main() -> None:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--batch-size", default=16, type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    rows = (
        [json.loads(line) for line in args.eval_data.read_text().splitlines()]
        if args.eval_data
        else build_examples(DATA_SEED, "validation", EVAL_ROWS)
    )
    if not rows:
        parser.error("--eval-data must contain at least one example")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    prompts = [
        processor.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True) for row in rows
    ]
    expected = [row["messages"][-1]["content"] for row in rows]
    base = (
        AutoModelForImageTextToText.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    baseline = score(base, processor, prompts, expected, args.batch_size)
    trained = score(
        PeftModel.from_pretrained(base, args.adapter).eval(), processor, prompts, expected, args.batch_size
    )
    for label, results in (("baseline", baseline), ("trained", trained)):
        summary = {"model": label, "runs": results, "exact_match": mean(run["exact_match"] for run in results)}
        sys.stdout.write(json.dumps(summary) + "\n")
    sys.stdout.write(json.dumps({"elapsed_seconds": perf_counter() - started}) + "\n")


if __name__ == "__main__":
    main()
