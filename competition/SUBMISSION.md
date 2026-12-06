# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: Modal
- Team lead: @himanshu748
- Branch of the public fork: `himanshu748/halo:work-opt-hf`

## What changed and why

Batches raw-text preparation with gigatoken's Rust tokenizer core, already installed in the judge image. Plain Arrow string columns pass their UTF-8 buffers to gigatoken without creating Python strings. Halo builds Arrow rows from native token ID buffers without converting individual IDs to Python integers. The reference comparison verified identical batch digests across the sample.

## Result

Measured head: `01537debf748de41a734b578fc93dd67574d927e`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. `final_review` remains false.

**3,595,506.9 → 16,498,464.0 text-tokens/s (4.5886×)**, the median of three interleaved cold launches per side after one discarded warm-up per side. The row tokenizes the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` text with 16 CPU workers. The input, batch digest, cold launch and whole launch checks passed. The [kit report](artifacts/qwen3-4b-tokenization-cpu16/report.txt) records the full conditions; the [raw evidence](artifacts/qwen3-4b-tokenization-cpu16/launches.tar.gz) includes the dataset and tokenizer revisions.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## Platforms used

Modal ran the comparison on the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image with one H100 80GB, 16 reserved and capped CPUs, and 32 GiB RAM. The GPU was allocated for the judge host; tokenization ran on CPU.

## What it builds on

- OpenAI and Shantanu Jain: tiktoken 0.14.0 CoreBPE (MIT; halo/data/pipeline/TIKTOKEN_LICENSE)
- Halo's existing Hugging Face tokenizer and Apache Arrow APIs
- gigatoken 0.9.0 and Halo's existing gigatoken compatibility backend

## Limits

The gigatoken path requires a compatible tokenizer and applies only to raw-text preparation. Chat, VLM and runtime training are unaffected. GPU training throughput and other datasets were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
