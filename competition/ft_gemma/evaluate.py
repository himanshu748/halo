"""Evaluate Gemma with and without a policy adapter on three paired seeds."""

import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

from competition.ft_gemma.scoring import parse_first_object, score_answers

BASE = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
DATASET = "HIMANSHUKUMARJHA/halo-gemma-ecfr-firecrawl-v2"
DATASET_FILE = "data/test.jsonl"
SEEDS = (64831, 64832, 64833)


@torch.inference_mode()
def generate(model, tokenizer, prompts, seed, *, sampled):
    set_seed(seed)
    decoding = {"temperature": 0.7, "top_p": 0.95} if sampled else {}
    outputs = []
    for start in range(0, len(prompts), 16):
        rendered = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for prompt in prompts[start:start + 16]]
        encoded = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        sequences = model.generate(
            **encoded, max_new_tokens=120, do_sample=sampled, **decoding,
        )
        outputs.extend(tokenizer.batch_decode(sequences[:, encoded.input_ids.shape[1]:], skip_special_tokens=True))
    return outputs


def regression_set():
    data = load_dataset("openai/gsm8k", "main", split="test", revision="740312add88f781978c0658806c59bc2815b9866")
    return [data[index] for index in range(0, 1200, 50)]


def score_regression(outputs, rows):
    def answer(text):
        text = text.strip().replace(",", "")
        return text if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else None

    return sum(answer(output) == row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
               for output, row in zip(outputs, rows, strict=True)) / len(rows)


def summarize(runs):
    summary = {}
    for label in ("base", "trained"):
        pairs = [pair[label] for pair in runs.values()]
        metrics = {f"{mode}_{metric}": [pair[mode][metric] for pair in pairs]
                   for mode in ("strict", "lenient") for metric in pairs[0][mode]}
        metrics["gsm8k_accuracy"] = [pair["gsm8k_accuracy"] for pair in pairs]
        summary[label] = {
            metric: {"mean": statistics.mean(values), "std": statistics.pstdev(values)}
            if values[0] is not None else {"mean": None, "std": None}
            for metric, values in metrics.items()
        }
        summary[label]["distinct_regulatory_output_sets"] = len({pair["regulatory_output_sha256"] for pair in pairs})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-revision")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    split = args.data or Path(hf_hub_download(
        DATASET, DATASET_FILE, repo_type="dataset", revision=args.dataset_revision,
    ))
    rows = [json.loads(line) for line in split.read_text().splitlines()]
    regression = regression_set()
    prompts = [row["messages"][0]["content"] for row in rows]
    prompts += [row["question"] + "\nReturn only the final number." for row in regression]
    expected = [json.loads(row["messages"][1]["content"]) for row in rows]

    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, padding_side="left")
    base = AutoModelForImageTextToText.from_pretrained(
        BASE, revision=REVISION, dtype=torch.bfloat16, attn_implementation="eager",
    ).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter, revision=args.adapter_revision).eval()
    results = {}
    for mode in ("greedy", "sampled"):
        runs = {}
        for seed in SEEDS:
            with model.disable_adapter():
                untreated = generate(model, tokenizer, prompts, seed, sampled=mode == "sampled")
            adapted = generate(model, tokenizer, prompts, seed, sampled=mode == "sampled")
            for label, answers in (("base", untreated), ("trained", adapted)):
                regulatory = answers[:len(rows)]
                scores = {
                    "strict": score_answers(regulatory, expected),
                    "lenient": score_answers(regulatory, expected, parser=parse_first_object),
                    "gsm8k_accuracy": score_regression(answers[len(rows):], regression),
                    "regulatory_output_sha256": hashlib.sha256(json.dumps(regulatory).encode()).hexdigest(),
                }
                runs.setdefault(str(seed), {})[label] = scores
                sys.stdout.write(json.dumps({"decoding": mode, "seed": seed, "model": label, **scores}) + "\n")
                sys.stdout.flush()
        results[mode] = {"runs": runs, "summary": summarize(runs)}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
