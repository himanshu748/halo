# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `baseten`
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `ft-nemotron`
- [Public writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-nemotron-writeup)

## What changed and why

We post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo LoRA SFT (`r=32`, `alpha=64`, targeting attention `q_proj/k_proj/v_proj/o_proj` and Mamba `in_proj/out_proj`, 18.29M trainable parameters) to fix silent analytical SQLite bugs: multi-child join fan-out double counting, `NOT IN` NULL foreign-key traps, `LEFT JOIN` `ON`-vs-`WHERE` filter placement, SQLite integer division truncation, and tie-sensitive window ranking. Training data (780 execution-verified trajectories across 24 domains) was generated via Baseten Model APIs (`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B`) with strict SQLite rejection sampling, and evaluation spans 200 held-out tasks across 10 completely disjoint domains with zero overlap in domain IDs, table names, vocabularies, or prompts. After 3 epochs (4m 46s on 1x B200 on Modal), we merged the adapter into standalone BF16 shards using Halo's `scripts/after_training/merge_peft_adapters.py --streaming` and published both the model and dataset publicly on Hugging Face.

## Result

Headline metric: **exact SQLite execution match** improved from **43.00%** (std 0.50%) to **74.83%** (std 2.36%), a **+31.83 percentage point** (+74.0% relative) gain across 3 seeds (`101, 202, 303`) on 1x B200 (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, BF16, `temperature=0.6`, `top_p=0.95`, `max_tokens=1024`, `batch_size=25`, training `seed=42`).

- Overall exact execution match (3-seed mean): `43.00%` -> `74.83%`
- Overall valid SQL execution rate (3-seed mean): `74.00%` -> `86.17%`
- Seed 101 exact match: `42.50%` -> `77.50%`
- Seed 202 exact match: `43.00%` -> `73.00%`
- Seed 303 exact match: `43.50%` -> `74.00%`
- `above_group_avg`: `28.33%` -> `93.33%`
- `null_safe_antijoin_summary`: `16.67%` -> `65.00%`
- `mom_growth_and_cum`: `56.67%` -> `100.00%`
- `category_pivot`: `23.33%` -> `61.67%`
- `weighted_unit_val_share`: `65.00%` -> `98.33%`
- `multi_child_b_audit`: `43.33%` -> `71.67%`
- `orphan_audit`: `68.33%` -> `91.67%`
- `dense_rank_within_group`: `73.33%` -> `90.00%`
- `fanout_net_margin`: `40.00%` -> `53.33%`
- `left_join_group_activity`: `15.00%` -> `23.33%`

## How to reproduce

From the root of either the declared base checkout or the submission checkout,
run `run.command` from `competition/submission.yaml` on one B200 inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. It evaluates the pinned merged
checkpoint (17.25 minutes from an empty Hugging Face cache on the exact base checkout) and writes `/tmp/trained_eval.json`.
`finetune.eval_command` scores both pinned checkpoints on the same frozen rows
with the recorded settings and writes the paired reports under `/tmp`.
`finetune.command` reruns the LoRA recipe (~5 minutes in the original training run)
using Halo from the current checkout. All three commands stage the pinned public
harness outside the checkout; none regenerates the teacher trajectories.

## What it builds on

- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

The paired token-free replay reproduced both headline scores in **31.19 minutes**. See [rerun evidence](ft_nemotron/results/cold-judge-rerun.json).

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | 1x B200 Halo LoRA SFT training, CPU streaming LoRA merge, 3-seed base and trained evaluation, and HF Hub upload, using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; ~$3.80 total spend. |
| Baseten Model APIs | Teacher trajectory generation with `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B` and deterministic SQLite rejection sampling across 960 tasks (624,087 prompt tokens + 477,417 completion tokens); $1.52 spend. |
| HuggingFace | Hosted the public dataset, merged checkpoint, and writeup. |

## Limits

Evaluated on synthetic 4-table SQLite analytical schemas across 10 unseen domains; PostgreSQL/BigQuery dialects, very wide production schemas (>50 tables), and non-SQL general benchmarks were not tested. `left_join_group_activity` improved modestly (`15.00%` -> `23.33%`) and remains a candidate for follow-up RLVR/GRPO.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, `2026-12-06`
