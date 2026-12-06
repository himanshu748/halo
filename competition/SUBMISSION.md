# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Best-use tracks: OpenRouter, Modal
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-ft-gpt-oss`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing)

## What changed and why

We trained an attention-only LoRA adapter with Halo SFT to route a synthetic English support ticket to a queue and assign urgency. The response must be a JSON object with exactly two fields. Training and evaluation use different issue families, phrase templates, and contextual details.

## Platforms used

OpenRouter routed two calls to `openai/gpt-5.4-nano` on Azure ($0.00047775 total); six validated teacher frames diversify 305 training inputs. Rule-based labels and the two holdouts were unchanged.
Modal provided the H100 for the smoke, SFT, and paired evaluation ($0.82947448 metered app usage, including the failed smoke attempt and $0.07248508 for the fresh regression run).

## Result

Mean accuracy ± sample SD across seeds 11, 29, and 47, on one H100:

| Check | Base | Adapter |
|---|---:|---:|
| Exact routing (80 held-out tickets) | 75.42% ± 5.64 pp | 85.83% ± 1.91 pp |
| Fresh general regression (24 prompts; automated) | 63.89% ± 2.41 pp | 68.06% ± 2.41 pp |

See [per-item predictions](ft_gpt_oss/evaluation.json) and the manifest for all seed scores and settings. The training seed was 27031.

## How to reproduce

```bash
bash competition/ft_gpt_oss/eval.sh --adapter HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing --paired
```

The paired eval took about 4 minutes on the pinned Hopper Halo image. The [adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing) and [dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing) are public.

From an unmodified base checkout, use `run.command` in the manifest: it fetches only the pinned evaluation harness into a temporary directory, without changing the checkout or installing anything.

## What it builds on

- [OpenAI GPT-OSS 20B](https://huggingface.co/openai/gpt-oss-20b)
- [White Circle Halo](https://github.com/whitecircle/halo/tree/competition)

## Limits

Synthetic tickets and the small regression set do not establish performance on real support queues or broad capability retention. The general scorer was frozen before generating responses on the fresh prompts and can reject correct answers in other formats. The original 12 development prompts are excluded from the table.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
