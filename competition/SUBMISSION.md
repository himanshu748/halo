# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: OpenRouter
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-ft-gpt-oss`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing)

## What changed and why

We trained an attention-only LoRA adapter with Halo SFT to route a synthetic English support ticket to a queue and assign urgency. The response must be a JSON object with exactly two fields. Training uses a 3-lab cross-labeled OpenRouter teacher pool (1,600 training rows, 1,542 containing OpenRouter clauses or frames) filtered for held-out phrase overlap (`max_cross_split_trigram_jaccard: 0.0323`), while the 80 held-out test tickets and 24 fresh general regression prompts remain rule-based and identical to v1.

## Platforms used

OpenRouter ran a 3-lab cross-labeled teacher pool (`openai/gpt-5.4-nano`, `anthropic/claude-haiku-5.5`, `deepseek/deepseek-v4-flash`): each teacher authored candidate training clauses and both non-author teachers blindly judged every candidate, dropping 274 disagreements to keep 202 consensus clauses (128 issue, 35 impact, 39 context) across 982 calls ($0.030596, 91,246 prompt + 25,923 completion tokens), plus the 6 v1 OpenRouter frames ($0.000478). Rule-based labels and the two holdouts were unchanged.

Hugging Face Jobs hosted the v2 one-H200 training run (200 steps, 129.7 s) and paired 3-seed evaluation. The earlier v1 run ran on Modal (one H100, $0.8295 metered); because v2 replaced the training and evaluation run on Hugging Face Jobs, Modal is removed from `partner_tracks` for this entry.

## Result

Mean accuracy ± sample SD across matched seeds 11, 29, and 47, on one H200:

| Check | Base | Adapter |
|---|---:|---:|
| Exact routing (80 held-out tickets) | 66.67% ± 4.73 pp | 97.50% ± 1.25 pp |
| Fresh general regression (24 prompts; automated) | 62.50% ± 4.17 pp | 76.39% ± 2.41 pp |

See [per-item predictions](ft_gpt_oss/evaluation.json) and the manifest for all seed scores and settings. The training seed was 27031.

## How to reproduce

```bash
bash competition/ft_gpt_oss/eval.sh --adapter HIMANSHUKUMARJHA/halo-gpt-oss-20b-ticket-routing-lora-v2 --paired
```

The paired eval took about 3.5 minutes on the pinned Hopper Halo image. The [v2 adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-gpt-oss-20b-ticket-routing-lora-v2) and [v2 dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing-v2) are public.

From an unmodified base checkout, use `run.command` in the manifest: it fetches only the pinned evaluation harness into a temporary directory, without changing the checkout or installing anything.

## What it builds on

- [OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b)
- [White Circle Halo](https://github.com/whitecircle/halo/tree/competition)

## Limits

Synthetic tickets and the small regression set do not establish performance on real support queues or broad capability retention. The general scorer was frozen before generating responses on the fresh prompts and can reject correct answers in other formats. The original 12 development prompts are excluded from the table.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
