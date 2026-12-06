# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Best-use tracks: Firecrawl
- Team lead: @himanshu748
- Planned public fork branch: `ft-gemma`

## What changed and why

The Halo SFT recipe adapts Gemma's text attention to extract numbers from federal regulations and cite supporting clauses. Firecrawl retrieves dated eCFR text. We assign entire CFR parts to separate splits before collecting and generating examples, so the paired evaluator compares the base and adapter on unseen parts.

## Result

Not measured yet.

## How to reproduce

```bash
bash competition/ft_gemma/reproduce.sh
```

Run inside the public Halo Hopper image. Regenerating the splits from the committed Firecrawl excerpts requires no token.

## What it builds on

- [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it), the base checkpoint.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), for a small arithmetic regression check only.
- [36 CFR](https://www.ecfr.gov/on/2026-11-01/title-36), public-domain regulatory text dated November 1, 2026.

## Limits

The evaluation uses numeric fill-in-the-blank questions tied to clause wording. It does not measure legal interpretation or open-ended policy QA.

## Platforms used

Firecrawl scraped eight dated eCFR Title 36 XML endpoints: five for training, one for validation, and two for testing. The collector saves the URLs, public-domain notice, response hashes, and section excerpts in `competition/ft_gemma/web-sources.json`. The build script checks both source sections and generated excerpts for exact and near duplicates across splits.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
