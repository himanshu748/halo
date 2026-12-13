# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Best-use tracks: Firecrawl
- Team lead: @himanshu748
- Public fork branch: `ft-gemma`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-gemma-writeup)

## What changed and why

The Halo SFT recipe adapts Gemma's text attention to extract numbers from federal regulations and cite supporting clauses. Firecrawl retrieves dated eCFR XML across six CFR titles (Titles 14, 33, 36, 43, 49, and 50). We assign entire CFR parts to separate splits before collecting and generating examples, filter out any training source within 0.5 5-gram Jaccard of a held-out source, and evaluate base versus adapter on the exact same held-out Title 36 test split as v1 (84 items).

## Result

Greedy strict exact match (including clause IDs) is the headline: 0/84 for the base versus 78/84 (92.86%) for the adapter, up from 77/84 (91.67%) in v1. Sampled strict exact match rose from 90.48 ± 0.97% in v1 to 94.05 ± 0.97% in v2, and validation strict exact match reached 32/32 (100.00%). Lenient parsing recovered 23/84 schema-valid base answers, including 12/84 exact matches.

Values are mean ± population standard deviation across seeds 64831, 64832, and 64833. Greedy repeats were identical; sampling at temperature 0.7 and top-p 0.95 produced three distinct regulatory output sets for each model.

| Metric | Greedy base | Greedy adapter | Sampled base | Sampled adapter |
| --- | ---: | ---: | ---: | ---: |
| Strict exact match | 0.00 ± 0.00% | 92.86 ± 0.00% | 0.00 ± 0.00% | 94.05 ± 0.97% |
| Lenient exact match | 14.29 ± 0.00% | 92.86 ± 0.00% | 18.25 ± 2.02% | 94.05 ± 0.97% |
| Strict valid JSON | 0.00 ± 0.00% | 98.81 ± 0.00% | 0.00 ± 0.00% | 99.60 ± 0.56% |
| Lenient valid JSON | 27.38 ± 0.00% | 98.81 ± 0.00% | 29.37 ± 1.48% | 99.60 ± 0.56% |
| GSM8K accuracy | 12.50 ± 0.00% | 12.50 ± 0.00% | 13.89 ± 1.96% | 13.89 ± 1.96% |

See [all paired test scores](ft_gemma/artifacts/scores.json) and [validation scores](ft_gemma/artifacts/val-scores.json), including field accuracy, evidence accuracy, and abstention recall. The GSM8K column reports a 24-item regression check, not a full benchmark.

## How to reproduce

Run `run.command` in the manifest from either clean checkout in the public Halo Hopper image. It fetches the pinned public harness and the pinned public Firecrawl source export (`web-sources-v2.json`), deterministically regenerates the splits without a token (3,600 train, 32 validation, 84 test), runs 450 steps of Halo SFT (228.5 s on one H200), and evaluates `checkpoint-450` on the held-out test split. From the submitted checkout, `bash competition/ft_gemma/reproduce.sh` is the checkout-local equivalent.

To evaluate without retraining, use `finetune.eval_command` from the manifest with the public [v2 adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-gemma-4-e2b-regulatory-lora-v2) and [v2 dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gemma-ecfr-firecrawl-v2).

## What it builds on

- [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it), the base checkpoint.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), for a small arithmetic regression check only.
- [eCFR](https://www.ecfr.gov/on/2026-11-01/title-36), public-domain federal regulatory text across Titles 14, 33, 36, 43, 49, and 50.

## Limits

The evaluation uses numeric fill-in-the-blank questions tied to clause wording. It does not measure legal interpretation or open-ended policy QA.

## Platforms used

Firecrawl scraped 122 dated, public-domain eCFR XML endpoints across six CFR titles (14, 33, 36, 43, 49, and 50): 8 initial Title 36 parts (5 train, 1 validation, 2 held-out test) plus a 114-page Firecrawl batch export (`firecrawl_job_0999b37833578de2b4512e28.jsonl`) for training, yielding 4,122 sections and 3,600 training rows after near-held-out filtering while keeping the validation and test splits byte-identical to v1. The build script checks both source sections and generated excerpts for exact and near duplicates across splits (`train vs test` max source shingle similarity 0.196, example 0.124).

Hugging Face Jobs hosted the v2 one-H200 training run (450 steps, 228.5 s) and paired evaluations. The earlier v1 150-step run ran on Modal (one H100, $1.07478300 metered); because v2 replaced the training run on Hugging Face Jobs, Modal is removed from `partner_tracks` for this entry.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
