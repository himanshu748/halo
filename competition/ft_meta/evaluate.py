"""Score the pinned base and/or LoRA adapter on frozen data with paired seeds."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from itertools import batched
from pathlib import Path
from statistics import mean

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, set_seed

from competition.ft_meta.challenge import ARC_REPO, ARC_REVISION, arc_prompt, load_challenge
from competition.ft_meta.overlap import load_frozen
from competition.ft_meta.score import END_OF_TURN, completion_rate, score_arc, score_handoffs

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
ARC_TEST = f"{ARC_REPO}/test-00000-of-00001.parquet"
SEEDS = (17, 29, 43)
REASONING_EFFORT = "low"


def regression_rows():
    source = load_dataset("parquet", data_files=ARC_TEST, split="train")
    rows = sorted(source, key=lambda row: hashlib.sha256(f"ft-meta-arc-v1:{row['id']}".encode()).digest())[:32]
    for row in rows:
        row["messages"] = [{"role": "user", "content": arc_prompt(row)}]
    return rows


def generate(model, tokenizer, rows, *, batch_size, max_new_tokens):
    eot = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if eot == tokenizer.unk_token_id:
        raise ValueError("Glimmer end-of-turn token is unavailable")
    prompts = [
        tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True, reasoning_effort=REASONING_EFFORT
        )
        for row in rows
    ]
    with torch.inference_mode():
        for prompts_batch in batched(prompts, batch_size):
            inputs = tokenizer(list(prompts_batch), add_special_tokens=False, padding=True, return_tensors="pt")
            inputs = inputs.to(model.device)
            output = model.generate(
                **inputs,
                do_sample=True,
                temperature=0.3,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                eos_token_id=eot,
                pad_token_id=tokenizer.pad_token_id,
            )
            for ids in output[:, inputs.input_ids.shape[1] :].tolist():
                if eot in ids:
                    ids = ids[: ids.index(eot) + 1]
                yield tokenizer.decode(ids, skip_special_tokens=False)


def score_model(model, tokenizer, tasks, seed, batch_size):
    scores, generations = {}, {}
    for name, (rows, cap) in tasks.items():
        set_seed(seed)
        outputs = list(generate(model, tokenizer, rows, batch_size=batch_size, max_new_tokens=cap))
        generations[name] = dict(zip((row["id"] for row in rows), outputs, strict=True))
        if name == "arc":
            scores.update(score_arc(rows, outputs), arc_completion_rate=completion_rate(outputs))
        else:
            task_scores = score_handoffs([row["answer"] for row in rows], outputs)
            task_scores["handoff_completion_rate"] = completion_rate(outputs)
            prefix = "challenge_" if name == "challenge" else ""
            scores.update({prefix + key: value for key, value in task_scores.items()})
    return scores, generations


def handoff_prompts(rows):
    return [
        {**row, "messages": row["messages"][:-1], "answer": json.loads(row["messages"][-1]["content"])} for row in rows
    ]


def load_model_and_tokenizer(adapter=None):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    tokenizer.chat_template = TEMPLATE.read_text()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "adapter", "both"), required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, action="append", choices=SEEDS)
    parser.add_argument("--split", choices=("dev", "test", "challenge"), default="test")
    parser.add_argument("--include-challenge", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("competition/ft_meta/data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--handoff-max-new-tokens", type=int, default=160)
    parser.add_argument("--arc-max-new-tokens", type=int, default=96)
    args = parser.parse_args()
    if (args.model != "base") != bool(args.adapter):
        parser.error("--adapter is required for adapter/both and must not be supplied for base")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if min(args.handoff_max_new_tokens, args.arc_max_new_tokens) < 1:
        parser.error("generation caps must be positive")
    if args.include_challenge and args.split == "challenge":
        parser.error("--include-challenge is only for a combined test/dev run")
    tasks = {}
    if args.split != "challenge":
        tasks["handoffs"] = (handoff_prompts(load_frozen(args.data)[args.split]), args.handoff_max_new_tokens)
        tasks["arc"] = (regression_rows(), args.arc_max_new_tokens)
    if args.include_challenge or args.split == "challenge":
        tasks["challenge"] = (handoff_prompts(load_challenge()), args.handoff_max_new_tokens)
    model, tokenizer = load_model_and_tokenizer(args.adapter)
    settings = {
        "reasoning_effort": REASONING_EFFORT,
        "handoff_max_new_tokens": args.handoff_max_new_tokens,
        "arc_max_new_tokens": args.arc_max_new_tokens,
        "batch_size": args.batch_size,
    }
    report = {
        "split": args.split,
        "arc_revision": ARC_REVISION,
        "arc_ids": [row["id"] for row in tasks.get("arc", ([], 0))[0]],
        "generation": settings,
        "runs": {},
    }
    generations_path = args.output.with_suffix(".generations.json")
    report["generations"] = generations_path.name
    raw = {"split": args.split, "arc_revision": ARC_REVISION, "generation": settings, "runs": {}}
    variants = ("base", "adapter") if args.model == "both" else (args.model,)
    for seed in args.seed or SEEDS:
        for variant in variants:
            with model.disable_adapter() if variant == "base" and args.adapter else nullcontext():
                results, generations = score_model(model, tokenizer, tasks, seed, args.batch_size)
            report["runs"].setdefault(variant, {})[seed] = results
            raw["runs"].setdefault(variant, {})[seed] = generations
            print(json.dumps({"variant": variant, "seed": seed, **results}), flush=True)  # noqa: T201
    report["mean"] = {
        variant: {
            metric: mean(run[metric] for run in runs.values())
            for metric in next(iter(runs.values()))
            if metric not in ("rows", "arc_rows", "challenge_rows") and next(iter(runs.values()))[metric] is not None
        }
        for variant, runs in report["runs"].items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generations_path.write_text(json.dumps(raw, indent=2) + "\n")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
