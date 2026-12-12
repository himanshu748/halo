# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Best-use tracks: Firecrawl, Modal
- Team lead: @himanshu748
- Public fork branch: `ft-gemma`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-gemma-writeup)

## What changed and why

The Halo SFT recipe adapts Gemma's text attention to extract numbers from federal regulations and cite supporting clauses. Firecrawl retrieves dated eCFR text. We assign entire CFR parts to separate splits before collecting and generating examples, so the paired evaluator compares the base and adapter on unseen parts.

## Result

Greedy strict exact match (including clause IDs) is the headline: 0/84 for the base versus 77/84 for the adapter. Lenient parsing recovered 27/84 schema-valid base answers, including 15/84 exact matches. It extracts the first JSON object despite surrounding prose or Markdown fences and applies the same schema checks.

Values are mean ± population standard deviation across seeds 64831, 64832, and 64833. Greedy repeats were identical; sampling at temperature 0.7 and top-p 0.95 produced three distinct regulatory output sets for each model.

| Metric | Greedy base | Greedy adapter | Sampled base | Sampled adapter |
| --- | ---: | ---: | ---: | ---: |
| Strict exact match | 0.00 ± 0.00% | 91.67 ± 0.00% | 0.00 ± 0.00% | 90.48 ± 0.97% |
| Lenient exact match | 17.86 ± 0.00% | 91.67 ± 0.00% | 19.44 ± 1.12% | 90.48 ± 0.97% |
| Strict valid JSON | 0.00 ± 0.00% | 100.00 ± 0.00% | 0.00 ± 0.00% | 99.60 ± 0.56% |
| Lenient valid JSON | 32.14 ± 0.00% | 100.00 ± 0.00% | 30.16 ± 1.12% | 99.60 ± 0.56% |
| GSM8K accuracy | 12.50 ± 0.00% | 12.50 ± 0.00% | 13.89 ± 1.96% | 12.50 ± 0.00% |

See [all paired scores](ft_gemma/artifacts/scores.json), including field accuracy, evidence accuracy, and abstention recall. The GSM8K column reports a 24-item regression check, not a full benchmark.

## How to reproduce

Run `run.command` in the manifest from either clean checkout in the public Halo Hopper image. It fetches the pinned public harness, regenerates the splits from committed Firecrawl excerpts without a token, trains with the checkout’s Halo, and evaluates the resulting checkpoint. From the submitted checkout, `bash competition/ft_gemma/reproduce.sh` is the historical checkout-local equivalent; its cold H100 run took 6.88 minutes. The public-harness wrapper has not been timed cold on H100.

To evaluate without retraining, use `finetune.eval_command` from the manifest with the public [adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-gemma-4-e2b-regulatory-lora) and [dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gemma-policy-extraction).

## What it builds on

- [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it), the base checkpoint.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), for a small arithmetic regression check only.
- [36 CFR](https://www.ecfr.gov/on/2026-11-01/title-36), public-domain regulatory text dated November 1, 2026.

## Limits

The evaluation uses numeric fill-in-the-blank questions tied to clause wording. It does not measure legal interpretation or open-ended policy QA.

The exact wrapper reproduced both headline scores in **11.40 min** from the base checkout and an empty Hugging Face cache. See [rerun evidence](ft_gemma/artifacts/cold-judge-rerun.json).

## Platforms used

Firecrawl scraped eight dated eCFR Title 36 XML endpoints: five for training, one for validation, and two for testing. The collector saves the URLs, public-domain notice, response hashes, and section excerpts in `competition/ft_gemma/web-sources.json`. The build script checks both source sections and generated excerpts for exact and near duplicates across splits.

Modal hosted the H100 work on December 6: the smoke tests (one failed before its first optimizer step), the 150-step Halo SFT run (136.5 s of training), the six paired base-versus-adapter evaluations (three greedy repeats and three sampled runs) and one evaluation-only rerun. Those Modal apps metered $1.07478300 in total, as recorded in the committed trajectory.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
