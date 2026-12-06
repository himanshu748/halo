# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss` (draft)
- Model: `openai/gpt-oss-20b`
- Best-use tracks: OpenRouter
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-ft-gpt-oss`

## What changed and why

This Halo SFT recipe trains an attention-only LoRA adapter to route a synthetic English support ticket to a queue and assign urgency. The response must be a JSON object with exactly two fields. Training and evaluation use different issue families, phrasing templates, and contextual details to test whether the model can generalize beyond the training examples.

## Platforms used

OpenRouter routed two calls to `openai/gpt-5.4-nano` on Azure ($0.00047775 total); six validated teacher frames diversify 305 training inputs. Rule-based labels and the two holdouts were unchanged.

## Result

No GPT-OSS results yet. The primary metric is the fraction of held-out tickets with both labels correct in strict JSON. A separate set of short arithmetic, factual, and language questions checks for obvious regressions and is not used in training.

## How to reproduce

```bash
bash competition/ft_gpt_oss/eval.sh
```

This evaluates the base model on the pinned Halo image. Add `--adapter ADAPTER_ID --paired` to evaluate both arms with matched seeds once an adapter is available.

## What it builds on

- [OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b)
- [White Circle Halo](https://github.com/whitecircle/halo/tree/competition)

## Limits

Synthetic tickets and the small regression set do not establish performance on real support queues or broad capability retention.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
