# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Best-use tracks: none recorded yet
- Team lead: @himanshu748
- Planned public fork branch: `ft-gemma`

## What changed and why

The Halo SFT recipe adapts Gemma's text attention to extract booking terms and cite their supporting policy clauses. The synthetic policies contain distractor services and sometimes omit terms, so a correct answer must select the right source and abstain when it lacks evidence. The generator partitions fictional organizations before generating examples, and the evaluator compares the unchanged base and trained adapter on the same held-out policies.

## Result

Not measured yet.

## How to reproduce

```bash
python -m competition.ft_gemma.generate_data --sources competition/ft_gemma/sources.json --output /tmp/halo-ft-gemma-data
python scripts/training/sft.py competition/ft_gemma/policy-sft.yaml
python -m competition.ft_gemma.evaluate --adapter /tmp/halo-ft-gemma-checkpoints/checkpoint-150 --data /tmp/halo-ft-gemma-data/test.jsonl --output /tmp/halo-ft-gemma-scores.json
```

Run inside the public Halo Hopper image. Regenerating the splits from the committed inventory needs no OpenAI token.

## What it builds on

- [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it), the base checkpoint.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), for a small arithmetic regression check only.

## Limits

The main task uses fictional policies with clause IDs and does not establish performance on real policy documents.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
