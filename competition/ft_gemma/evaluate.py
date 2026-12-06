"""Evaluate Gemma with and without a policy adapter on three paired seeds."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed

from competition.ft_gemma.scoring import score_answers

BASE = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"
DATASET = "HIMANSHUKUMARJHA/halo-gemma-policy-extraction"
SEEDS = (64831, 64832, 64833)


@torch.inference_mode()
def generate(model, tokenizer, prompts, seed):
    set_seed(seed)
    outputs = []
    for start in range(0, len(prompts), 16):
        rendered = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for prompt in prompts[start:start + 16]]
        encoded = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        sequences = model.generate(
            **encoded, max_new_tokens=120, do_sample=True, temperature=0.2, top_p=0.95,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-revision")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    split = args.data or Path(hf_hub_download(
        DATASET, "test.jsonl", repo_type="dataset", revision=args.dataset_revision,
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
    for seed in SEEDS:
        with model.disable_adapter():
            untreated = generate(model, tokenizer, prompts, seed)
        adapted = generate(model, tokenizer, prompts, seed)
        for label, answers in (("base", untreated), ("trained", adapted)):
            scores = score_answers(answers[:len(rows)], expected)
            scores["gsm8k_accuracy"] = score_regression(answers[len(rows):], regression)
            results.setdefault(str(seed), {})[label] = scores
            sys.stdout.write(json.dumps({"seed": seed, "model": label, **scores}) + "\n")
            sys.stdout.flush()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
