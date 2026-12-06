# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-3B-Instruct-2512-BF16`
- Team lead: @himanshu748
- Branch for final code: `work-ft-mistral`

## What changed and why

Warehouse systems can deliver inventory revisions out of order. This recipe uses Halo SFT LoRA to teach Ministral to keep the latest revision per SKU, filter current shortages by a quantity threshold, and emit the sorted IDs as JSON. The synthetic labels come from a deterministic reference implementation, not a teacher model. Train and validation use disjoint SKU namespaces; a duplicate check compares sorted tables and also compares token trigrams after stripping the SKU values.

## Result

GPU scores are pending. The paired evaluator parses and compares the entire output array, rejecting extra prose, wrong ordering, and repeated IDs. It scores the base checkpoint and adapter against the same held-out rows and seeds.

## How to reproduce

```bash
python -m competition.ft_mistral.evaluate --adapter HIMANSHUKUMARJHA/halo-ft-mistral-inventory-lora
```

For training, mount the checkout at `/workspace` in the Halo image, generate the JSONL files with `python -m competition.ft_mistral.data --output "$HALO_DATA_ROOT"`, and run `finetune.command`. The evaluation command regenerates the same validation file contents if no file is supplied.

## What it builds on

[Ministral 3 Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) and [Halo's Ministral 3 LoRA example](../examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml).

## Limits

The data is synthetic. The evaluation does not cover real ERP exports, tied revisions, or general model-quality regressions.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
