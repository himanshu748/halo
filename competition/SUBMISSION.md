# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-3B-Instruct-2512-BF16`
- Best-use tracks: `modal`
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-ft-mistral`
- Writeup: [Halo Ministral Inventory Reconciliation](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-mistral-writeup)

## What changed and why

Warehouse systems can deliver inventory revisions out of order. This recipe uses Halo SFT LoRA to teach Ministral to keep the latest revision per SKU, filter current shortages by a quantity threshold, and emit the sorted IDs as JSON. The synthetic labels come from a deterministic reference implementation, not a teacher model. Train and validation use disjoint SKU namespaces; a duplicate check compares sorted tables and also compares token trigrams after stripping the SKU values.

## Result

Mean exact match went from 0.00% to 81.94% on one H200, with the same 96 held-out rows under each seed. The scorer checks the entire array, so a formatting error and a wrong answer both count as failures.

| CUDA seed | Base | LoRA |
|---|---:|---:|
| 42 | 0.00% | 82.29% |
| 1729 | 0.00% | 81.25% |
| 31415 | 0.00% | 82.29% |

## How to reproduce

```bash
python -m competition.ft_mistral.evaluate --adapter HIMANSHUKUMARJHA/halo-ft-mistral-inventory-lora
```

Run the command from this checkout in the Halo image. It regenerates the validation data and evaluates both checkpoints. `run.command` in the manifest fetches the pinned public evaluator so it can run from the original competition checkout as well. For training, mount this checkout at `/workspace`, generate the JSONL files with `python -m competition.ft_mistral.data --output "$HALO_DATA_ROOT"`, and run `finetune.command`.

## Platforms used

Modal ran 125 SFT LoRA steps and the paired evaluation on one ephemeral H200. The recorded evaluation took about 0.69 minutes. Both Modal apps are stopped.

## What it builds on

[Ministral 3 Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) and [Halo's Ministral 3 LoRA example](../examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml).

## Limits

The data is synthetic. The evaluation does not cover real ERP exports, tied revisions, or general model-quality regressions.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
