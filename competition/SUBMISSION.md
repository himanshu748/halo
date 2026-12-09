# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-0.6B`
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: `modal`
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `ft-hf`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-hf-invoice-extraction)

## What changed and why

We used Halo SFT to train a LoRA adapter for extracting strict JSON from invoice and receipt text.
The examples cover missing fields, multiple formats for dates and currencies, and distractor amounts.
The frozen test uses different layout templates, vendors and references from training, with an audit for exact and near duplicates.

## Result

| Metric | Base | Trained |
| --- | ---: | ---: |
| Standalone JSON record exact match | 17.71% | 98.96% |
| Standalone JSON object rate | 100% | 100% |
| Standalone field accuracy | 68.19% | 99.58% |
| Lenient field accuracy | 68.19% | 99.58% |
| Unrelated short-answer accuracy | 41.6667% | 55.5556% |

Means over decoding seeds 17, 31 and 53 on 96 frozen extraction records. Both models used the same Qwen3
chat template with thinking disabled. Standalone scoring removes leading thinking blocks and a surrounding
JSON fence; lenient scoring extracts the first parseable object. The base fenced every answer, which explains its
0% raw JSON object rate. Neither model emitted a leading thinking block.
For ambiguous slash dates such as `11/09/2024`, both month-first and day-first ISO readings count as correct.
The paired rerun left every reported score and the frozen splits unchanged.
See [eval.json](ft_hf/artifacts/eval.json) for per-seed scores and example outputs. Training used seed 42.

## How to reproduce

Run `run.command` in the manifest from either clean checkout on the public Halo Hopper image. It fetches the pinned public recipe and evaluator, trains with the checkout’s Halo, and prints the paired headline scores as `base.mean.exact_match` and `trained.mean.exact_match`. From the submitted checkout, `finetune.command` retrains and `finetune.eval_command` evaluates the base and published adapter together. Training alone took about two minutes on one Modal H100; the combined wrapper has not been timed cold on H100.
The date-aware evaluation rerun cost $0.07945405, bringing total Modal metered cost to $0.43920195.

The token-free wrapper reproduced both headline scores from the exact base checkout in **4.21 minutes** on one H100 from an empty Hugging Face cache. See [rerun evidence](ft_hf/artifacts/cold-judge-rerun.json).

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | LoRA training and paired three-seed evaluation on one H100; $0.43920195 total metered cost, including the startup retry and both evaluation reruns. |
| HuggingFace | Hosted the public training dataset, the LoRA adapter, and the writeup Space. |

## What it builds on

The Apache-2.0 [Qwen3-0.6B base checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) is pinned to the revision in the manifest.

## Limits

This uses synthetic English text and does not measure OCR, complex real-world layouts, other languages,
or broad general ability. The unrelated short-answer check is a limited regression signal.
Field scores require ISO dates and exact amount formatting.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
