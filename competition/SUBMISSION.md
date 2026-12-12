# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Best-use tracks: `nebius`, `white-circle`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `ft-inkling`
- Writeup: [Inkling-2-Mini Low-Latency MCP Policy Firewall](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-inkling-mcp-credential-grpo)

## What changed and why

An inline MCP security firewall sits in the critical path of every tool call and cannot afford multi-thousand-token chain-of-thought latency. At `reasoning_effort="none"`, base `thinkingmachines/Inkling-2-Mini` already emits valid JSON 98.75% of the time, but struggles to reconcile out-of-order timestamped RBAC/path policy mutations, expiring temporary domain exceptions, POSIX `..` path normalization, live-secret scanning, and indirect prompt injections across 4-call batches (18.33% exact match across 4 completely unseen enterprise domains).

We trained an attention-only LoRA adapter (`r=16`, `alpha=32`, 7.72M trainable parameters = 0.03% of the 26.39B model) with White Circle Halo SFT on 1× H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) over 800 zero-overlap training examples spanning 6 enterprise domains, diversified using 192 natural-language frames authored via Nebius Token Factory (`thinkingmachines/Inkling-2-Small`) with 100% deterministic policy-solver ground truth (`competition/ft_inkling/data.py`). Validation (2 domains) and held-out test (4 domains: Biotech LIMS, Aviation MRO, Energy SCADA, Maritime Fleet) share zero paths, tables, hostnames, secret keys, or phrasing templates with train (verified by `tests/cpu/data/test_ft_inkling_policy.py`).

## Result

Measured on 1× NVIDIA H100 80GB (`hopper-1.3.0`), paired across seeds 42, 1337, and 2026 on 80 unseen-domain held-out tasks + 32 fixed `ARC-Challenge` items (`temperature=0.2`, `top_p=0.95`, `reasoning_effort="none"`):

| Metric | Base `Inkling-2-Mini` | Halo LoRA (Trained) | Delta |
| --- | ---: | ---: | ---: |
| **Strict & Lenient Exact Match (3-seed mean)** | **18.33%** | **84.58%** | **+66.25 pp** |
| Seed 42 / 1337 / 2026 Exact Match | 18.75% / 17.50% / 18.75% | 86.25% / 85.00% / 82.50% | +67.5 / +67.5 / +63.8 pp |
| Strict Valid JSON | 98.75% | 100.00% | +1.25 pp |
| Batch Call Verdicts Exact | 52.08% | 90.83% | +38.75 pp |
| Risk Flags Exact | 25.00% | 91.25% | +66.25 pp |
| Redacted Fields Exact | 72.92% | 100.00% | +27.08 pp |
| ARC-Challenge (32 fixed items, general regression) | 87.50% | 90.63% | +3.13 pp |

White Circle Events API audit (`competition/ft_inkling/artifacts/whitecircle-audit.json`): 36 paired sample sessions (72 events) sent to `https://us.whitecircle.com/api/events` (environment `e2acaf1e-e142-437f-9e0e-b92ca9a0accd`) completed with 0 failures, 36/36 assistant outputs policy-checked, and 0 assistant policy flags.

## How to reproduce

Run `run.command` in the manifest from either clean checkout in the public Halo Hopper image. It fetches the pinned public harness and regenerates the same evaluation split in fresh scratch. From the submitted checkout, `finetune.eval_command` runs the same paired evaluation with local scripts.

On one NVIDIA H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), the historical checkout-local three-seed paired evaluation took 20.58 minutes. To retrain, first run `python -m competition.ft_inkling.data --output /tmp/halo-ft-inkling-data`, then `finetune.command`.

The exact wrapper reproduced both headline scores in **33.86 min** from the base checkout and an empty Hugging Face cache. See [rerun evidence](ft_inkling/artifacts/cold-judge-rerun.json).

## Platforms used

- **Nebius Token Factory (`nebius`):** Called `thinkingmachines/Inkling-2-Small` (`https://api.tokenfactory.nebius.com/v1/chat/completions`) to synthesize 192 training-only enterprise request and indirect prompt-injection frames across 6 training domains (6 requests, 2,567 prompt + 8,703 completion = 11,270 total tokens, <$0.05 spend; recorded in `competition/ft_inkling/nebius_frames.json`).
- **White Circle (`white-circle`):** Independent output-safety check of the paired evaluation: 18 base and 18 trained sessions across seeds 42, 1337 and 2026, sent as 72 events to `https://us.whitecircle.com/api/events`. All 36 assistant outputs were policy-checked with 0 failures, and neither arm drew a policy flag, so the fine-tune introduced no White Circle policy violations. White Circle did not score or select training data. Per-session records: `competition/ft_inkling/artifacts/whitecircle-audit.json`.
- **Lor Compute (1× H100 80GB):** Ran the base probe, 10-step smoke test, 140-step Halo LoRA SFT training (18.24 min), and paired 3-seed evaluation (20.58 min) in the unmodified `hopper-1.3.0` judge image (~$6.95 spend).
- **Hugging Face Hub:** Public adapter ([`halo-inkling-2-mini-policy-firewall-lora`](https://huggingface.co/HIMANSHUKUMARJHA/halo-inkling-2-mini-policy-firewall-lora)), dataset ([`halo-inkling-policy-firewall`](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-inkling-policy-firewall)), and writeup Space.

## What it builds on

- [Thinking Machines Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and `thinkingmachines/Inkling-2-Small` on Nebius Token Factory
- [AllenAI ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (`210d026faf9955653af8916fad021475a3f00453`)
- [White Circle Halo](https://github.com/whitecircle/halo/tree/competition)

## Limits

Synthetic out-of-order policy logs and 4-call batches evaluated at `reasoning_effort="none"`; real production MCP gateways involve longer multi-turn tool histories, richer policy DSLs, and adversarial obfuscations outside our 8-flag taxonomy.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-06
