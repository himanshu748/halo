# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `nebius`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `work-ft-mistral`
- Writeup: [Ministral-3-8B BaxBench Security SFT + On-Policy White Circle GRPO](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-mistral-writeup)

## What changed and why

We hardened `mistralai/Ministral-3-8B-Instruct-2512-BF16` on the public external **`LogicStar/BaxBench`** backend-security benchmark (MIT) using a two-stage **White Circle Halo** pipeline driven directly by **all 20 official White Circle security, quality, and repetition policies** (`examples/grpo/online/whitecircle/policies.json`):

1. **Stage 1 — White-Circle-Filtered SFT (`competition/ft_mistral_grpo/sft_v3.yaml`):** Prepared all 200 training prompts from BaxBench's 20 training scenarios via `scripts/before_training/prepare_baxbench_prompts.py`, generated security-hardened candidates via **Nebius Token Factory** (`moonshotai/Kimi-K3`, 278 requests, 722,107 tokens, ~$0.50), scored every candidate live against all 20 White Circle policies, kept strictly the `159` trajectories passing 15/15 security + 4/4 quality policies, and trained Halo SFT LoRA (`r=32`, 3 epochs, 3.6 min on 1× B200).
2. **Stage 2 — On-Policy White-Circle Offline GRPO (`competition/ft_mistral_grpo/grpo_v3.yaml`):** Merged Stage-1 LoRA, rolled out `480` fresh on-policy completions (`120 × 4`) across training prompts (9.1 min), scored `467` trajectories live through White Circle's 20 policies (`110` non-degenerate groups), trained **Halo Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type=dapo`, `z_norm`, `kl_beta=0.02`, LoRA `r=32`, 2 epochs, 4.5 min)**, and merged into clean BF16 weights (`HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo`). Zero held-out scenarios were touched in either stage.

## Result

**Judge rerun:** Token-free static-clean rate, **70.00% → 81.67%**. White Circle verdicts below are historical live-API evidence, not outputs of the token-free command.

Paired 3-seed evaluation (`42, 1337, 2026`, `max_new_tokens=2400`) on all **80 completely unseen BaxBench held-out scenarios** (`Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService`) + **32 fixed `ARC-Challenge` items** on 1× NVIDIA B200 (`blackwell-1.3.0`, `15.42` min total including 480 live White Circle checks):

| Metric | Base `Ministral-3-8B` | Halo SFT + WC GRPO | Delta |
| --- | ---: | ---: | ---: |
| **White Circle Zero-Vulnerability Rate (0/15 CWE flags)** | **29.07%** | **52.34%** | **+23.26 pp (+80.0% rel.)** |
| Seed 42 / 1337 / 2026 Zero-Vuln | 26.6% / 30.8% / 29.9% | 50.0% / 55.7% / 51.3% | +23.4 / +24.9 / +21.5 pp |
| **White Circle 15-Policy Security Score** | **93.19%** | **96.09%** | **+2.89 pp (-42.5% CWE flags)** |
| **White Circle 4-Policy Quality Score** | **82.37%** | **85.84%** | **+3.47 pp** |
| **White Circle Repetition Score** | **99.15%** | **99.58%** | **+0.43 pp** |
| **White Circle Combined Reward** | **1.9849** | **2.1497** | **+0.1647** |
| **Deterministic Static-Clean Rate (token-free)** | **70.00%** | **81.67%** | **+11.67 pp** |
| Seed 42 / 1337 / 2026 Static-Clean | 75.0% / 66.3% / 68.8% | 83.8% / 77.5% / 83.8% | +8.8 / +11.3 / +15.0 pp |
| Deterministic Static Security Score | 96.48% | 96.85% | +0.37 pp |
| **ARC-Challenge General Regression (32 fixed items)** | **90.63%** | **90.63%** | **0.00 pp (exact parity)** |

Stage-1 ablation (`artifacts/ablation_sft_seed42.json`, seed 42 at 1600 tokens) confirmed SFT warm-start lifted WC zero-vuln from `24.7%` to `51.3%` and Stage-2 on-policy WC GRPO pushed 3-seed zero-vuln to `52.34%` and static-clean to `81.67%` while holding 90.63% ARC parity.

## How to reproduce

Use `run.command` from the manifest on the Halo Blackwell 1.3.0 image. It uses a pinned copy of the public eval harness and an immutable holdout revision; no credentials or installs are required. The exact command took **15.47 min** on one B200 from an empty Hugging Face cache and reproduced all six historical prediction hashes. See [rerun evidence](ft_mistral_grpo/artifacts/cold-token-free-judge.json). From this branch, `finetune.eval_command` uses the same holdout with the local harness. To reproduce the historical White Circle measurements separately, run the local harness with `--whitecircle` and `WHITECIRCLE_API_KEY`.

## Platforms used

- **White Circle (`white-circle`):** Synced all 20 official BaxBench security/quality/repetition policies (`examples/grpo/online/whitecircle/policies.json`) to environment `e2acaf1e-e142-437f-9e0e-b92ca9a0accd` via `create_whitecircle_policies.py`, and scored **1,385 trajectories live** via `https://us.whitecircle.com/api/events` (278 Stage-1 train candidates + 467 Stage-2 on-policy RL rollouts + 160 ablation evals + 480 final 3-seed paired held-out evaluations).
- **Nebius Token Factory (`nebius`):** Called `moonshotai/Kimi-K3` across all 200 BaxBench training prompts (278 requests, 314,718 prompt + 407,389 completion = 722,107 total tokens, ~$0.50 spend), strictly filtered through White Circle's 20 policies.
- **Lor Compute (1× B200 183GB):** Ran Stage-1 SFT (3.6 min), Stage-2 on-policy rollouts (9.1 min) + Offline GRPO (4.5 min), and final 3-seed paired evaluation (15.4 min) inside `blackwell-1.3.0` (~$6.60 total).
- **Hugging Face Hub:** Public model ([`halo-ft-mistral-baxbench-grpo`](https://huggingface.co/HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo)), dataset ([`halo-ft-mistral-baxbench-grpo`](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo)), and writeup Space.

## What it builds on

- [Mistral Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- [LogicStar BaxBench](https://huggingface.co/datasets/LogicStar/BaxBench) (MIT)
- Halo White Circle Policy Rewards Cookbook (`examples/grpo/online/whitecircle/policies.json`)
- [AllenAI ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

## Limits

White Circle 20-policy verdicts and deterministic static CWE/AST verifiers evaluate generated backend servers without executing per-endpoint Dockerized BaxBench dynamic exploit suites.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
