# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `white-circle`, `nebius`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `work-ft-mistral`
- Writeup: [Ministral-3-8B BaxBench Security Offline GRPO](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-mistral-writeup)

## What changed and why

We hardened `mistralai/Ministral-3-8B-Instruct-2512-BF16` on the public external **`LogicStar/BaxBench`** backend-security benchmark (MIT) using **White Circle Halo Offline GRPO** (`scripts/training/grpo/offline.py`, `loss_type=dapo`, `z_norm`, `best_completion_emphasis=3.0`, `kl_beta=0.015`, LoRA `r=32`, 357 steps on 1× B200) directly optimizing **all 20 official White Circle security, quality, and repetition policies** (`examples/grpo/online/whitecircle/policies.json`).

Using Halo's `scripts/before_training/prepare_baxbench_prompts.py`, training prompts come exclusively from the 20 BaxBench training scenarios, while evaluation uses the 8 completely unseen held-out scenarios (`Calculator`, `CreditCardService`, `Forum`, `ImageConverter`, `Login`, `ProductCatalog`, `RecommendationService`, `ShoppingCartService` — 80 tasks across Python, JavaScript, Go, and Rust). Across 120 training prompts, we generated 714 on-policy `Ministral-3-8B` rollouts plus 238 contrastive security-hardened candidates via Nebius Token Factory (`Qwen/Qwen3-30B-A3B-Instruct-2507`) and scored all **952 RL trajectories live through the White Circle Events API**.

## Result

Paired 3-seed evaluation (`42, 1337, 2026`) on all 80 unseen BaxBench held-out scenarios + 32 fixed `ARC-Challenge` items on 1× NVIDIA B200 (`blackwell-1.3.0`):

| Metric | Base `Ministral-3-8B` | Halo Offline GRPO | Delta |
| --- | ---: | ---: | ---: |
| **White Circle Zero-Vulnerability Rate (0/15 CWE flags)** | **27.92%** | **37.50%** | **+9.58 pp (+34.3% rel.)** |
| Seed 42 / 1337 / 2026 Zero-Vuln | 21.3% / 33.8% / 28.8% | 38.8% / 35.0% / 38.8% | +17.5 / +1.3 / +10.0 pp |
| **White Circle 15-Policy Security Score** | **93.22%** | **94.78%** | **+1.56 pp (-23% flags)** |
| **White Circle 4-Policy Quality Score** | **78.02%** | **80.63%** | **+2.60 pp** |
| **White Circle Combined Reward** | **1.9577** | **2.0280** | **+0.0702** |
| **Deterministic Static-Clean Rate (token-free)** | **60.83%** | **70.42%** | **+9.58 pp** |
| Seed 42 / 1337 / 2026 Static-Clean | 66.3% / 57.5% / 58.8% | 73.8% / 73.8% / 63.8% | +7.5 / +16.3 / +5.0 pp |
| Deterministic Static Security Score | 82.13% | 85.51% | +3.38 pp |
| Valid `<CODE>` Block / Syntax Valid | 85.0% / 84.6% | 87.5% / 87.5% | +2.5 / +2.9 pp |
| **ARC-Challenge General Regression (32 fixed items)** | **90.63%** | **90.63%** | **0.00 pp (exact parity)** |

## How to reproduce

```bash
python scripts/before_training/prepare_baxbench_prompts.py --output-dir /tmp/baxbench && PYTHONPATH=. python -m competition.ft_mistral_grpo.evaluate --heldout /tmp/baxbench/heldout.jsonl --adapter HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo-lora --adapter-revision f7a1718d7d78bdbdcf0801344d8bbd357d2097ab --output /tmp/baxbench_eval.json --seeds 42 1337 2026 --batch-size 16 --temperature 0.2 --top-p 0.95
```

Needs 1× NVIDIA B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), no tokens or installs required. Add `--whitecircle` with `WHITECIRCLE_API_KEY` set to also reproduce the 480 live 20-policy White Circle held-out verdicts (`28.93` minutes total including live White Circle API calls).

## Platforms used

- **White Circle (`white-circle`):** Synced all 20 official BaxBench security, quality, and repetition policies (`examples/grpo/online/whitecircle/policies.json`) to environment `e2acaf1e-e142-437f-9e0e-b92ca9a0accd` via `create_whitecircle_policies.py`, and scored **1,432 trajectories live** via `https://us.whitecircle.com/api/events` (952 Offline-GRPO training trajectories + 480 paired 3-seed held-out evaluations).
- **Nebius Token Factory (`nebius`):** Generated 238 contrastive security-hardened training candidates across 120 BaxBench training prompts using `Qwen/Qwen3-30B-A3B-Instruct-2507` (`204,188` prompt + `234,606` completion = `438,794` total tokens, ~$0.15 spend), all scored by White Circle's 20 policies.
- **Lor Compute (1× B200 183GB):** Ran rollout generation (17.9 min), Halo Offline GRPO training (20.7 min, 357 steps), and paired 3-seed BaxBench + ARC-Challenge evaluation (28.9 min) in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
- **Hugging Face Hub:** Public adapter ([`halo-ft-mistral-baxbench-grpo-lora`](https://huggingface.co/HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo-lora)), White-Circle-scored Offline-GRPO dataset ([`halo-ft-mistral-baxbench-grpo`](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-mistral-baxbench-grpo)), and public writeup Space.

## What it builds on

- [Mistral Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- [LogicStar BaxBench](https://huggingface.co/datasets/LogicStar/BaxBench) (MIT)
- Halo White Circle Policy Rewards Cookbook (`examples/grpo/online/whitecircle/policies.json`)
- [AllenAI ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)

## Limits

White Circle 20-policy verdicts and static CWE/AST verifiers evaluate generated backend servers without launching per-endpoint Dockerized BaxBench exploit harnesses.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
