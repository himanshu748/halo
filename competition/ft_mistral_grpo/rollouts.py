"""Generate grouped rollouts on LogicStar/BaxBench train prompts for Halo Offline GRPO."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration, set_seed

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REV = "fb3313d27dd71163eb24636a1845883489b542f2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=1400)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # Expand (prompt_idx, gen_idx) flat list for fast batched B200 generation
    flat_items = [(i, g, row["prompt"]) for i, row in enumerate(rows) for g in range(args.group_size)]
    completions_by_row: dict[int, list[list[dict]]] = {i: [] for i in range(len(rows))}

    t0 = time.monotonic()
    for start in range(0, len(flat_items), args.batch_size):
        chunk = flat_items[start : start + args.batch_size]
        rendered = [
            tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for _, _, p in chunk
        ]
        batch = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
        set_seed(args.seed + start)
        with torch.inference_mode():
            gen = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        plen = batch["input_ids"].shape[1]
        for (row_idx, _, _), seq in zip(chunk, gen, strict=True):
            text = tokenizer.decode(seq[plen:], skip_special_tokens=True).strip()
            completions_by_row[row_idx].append([{"role": "assistant", "content": text}])
        done = min(start + args.batch_size, len(flat_items))
        if done % (args.batch_size * 4) == 0 or done == len(flat_items):
            print(f"generated {done}/{len(flat_items)} in {time.monotonic()-t0:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for i, row in enumerate(rows):
            fout.write(json.dumps({"prompt": row["prompt"], "completions": completions_by_row[i]}) + "\n")
    print(f"WROTE {len(rows)} groups ({len(flat_items)} completions) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
