"""Score Qwen3 and optionally its Halo adapter on the frozen extraction suite."""

import argparse
import json
import re
from pathlib import Path

import torch
from data import FIELDS, write_corpus
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SEEDS = (17, 31, 53)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def generate(model, tokenizer, questions, *, limit):
    answers = []
    for start in range(0, len(questions), 24):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for question in questions[start : start + 24]
        ]
        tokens = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
        output = model.generate(
            **tokens,
            max_new_tokens=limit,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
        )
        answers.extend(tokenizer.batch_decode(output[:, tokens.input_ids.shape[1] :], skip_special_tokens=True))
    return answers


def extraction_scores(predictions, targets):
    exact, valid = 0, 0
    field_hits = dict.fromkeys(FIELDS, 0)
    for answer, target in zip(predictions, targets, strict=True):
        try:
            parsed = json.loads(answer)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        valid += 1
        for key in FIELDS:
            field_hits[key] += key in parsed and parsed[key] == target[key]
        exact += parsed == target
    count = len(targets)
    return {
        "exact_match": exact / count,
        "json_object_rate": valid / count,
        "field_accuracy": sum(field_hits.values()) / (count * len(FIELDS)),
        **{f"field_{key}": hits / count for key, hits in field_hits.items()},
    }


def norm_answer(answer):
    return re.sub(r"[^a-z0-9]+", "", answer.lower())


@torch.inference_mode()
def score(model, tokenizer, examples, regression):
    questions = [row["messages"][0]["content"] for row in examples]
    targets = [json.loads(row["messages"][1]["content"]) for row in examples]
    quick_questions = [row["question"] + "\nReturn only the short answer." for row in regression]
    results = []
    for seed in SEEDS:
        set_seed(seed)
        result = extraction_scores(generate(model, tokenizer, questions, limit=112), targets)
        set_seed(seed)
        short_answers = generate(model, tokenizer, quick_questions, limit=16)
        result["regression_accuracy"] = sum(
            norm_answer(answer) == norm_answer(row["answer"])
            for answer, row in zip(short_answers, regression, strict=True)
        ) / len(regression)
        results.append({"seed": seed, **result})
    return {
        "seeds": results,
        "mean": {key: sum(run[key] for run in results) / len(results) for key in results[0] if key != "seed"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/halo-ft-hf/data"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/halo-ft-hf/eval.json"))
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    audit = write_corpus(args.data_dir)
    examples = read_jsonl(args.data_dir / f"{args.split}.jsonl")
    regression = read_jsonl(args.data_dir / "regression.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to("cuda").eval()
    result = {"split": args.split, "audit": audit, "base": score(model, tokenizer, examples, regression)}
    if args.adapter:
        adapted = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision).eval()
        result["trained"] = score(adapted, tokenizer, examples, regression)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
