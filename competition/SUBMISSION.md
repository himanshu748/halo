# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-hf`

## What changed and why

Batches raw-text preparation with the judge image's gigatoken Rust encoder. On one rank, Arrow string columns pass UTF-8 buffers directly to gigatoken, and the output is assembled in memory without temporary map shards. Eligible local Parquet reads and ephemeral tokenized outputs fingerprint Arrow buffers directly rather than serializing the tables. Unsupported schemas and persisted fingerprints keep the standard path. The reference comparison verified identical batch digests across the sample.

## Result

Measured head: `179a66e2ebdf47925cd8037fc77e90130f0833d7`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. `final_review` remains false.

**3,352,892.0 → 35,313,167.9 text-tokens/s (10.5322×)**, the median of three interleaved cold launches per side after one discarded warm-up per side. The row tokenizes the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` text on 16 CPUs. The input, batch digest, cold launch and whole launch checks passed. The [kit report](artifacts/qwen3-4b-tokenization-cpu16/report.txt) records the full conditions; the [raw evidence](artifacts/qwen3-4b-tokenization-cpu16/launches.tar.gz) includes the dataset and tokenizer revisions. The [prior public head comparison](artifacts/qwen3-4b-tokenization-cpu16/public-head-comparison.tar.gz) is separate from the result against the competition base.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## Platforms used

Modal ran the comparison on the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image with one H100 80GB, 16 reserved and capped CPUs, and 32 GiB RAM. The GPU was allocated for the judge host; tokenization ran on CPU.

Lovable hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## What it builds on

- Halo's existing Hugging Face tokenizer and Apache Arrow APIs
- gigatoken 0.9.0 and Halo's existing gigatoken compatibility backend
- [Halo opt-gpt-oss](https://github.com/himanshu748/halo/tree/c4e09d9cef9f7f0d58da6062a3b5c750145a4e0e) and [Halo opt-mistral](https://github.com/himanshu748/halo/tree/ca404c2045d6bbb13755b6220bccf94518993599): direct Arrow dataset construction and local Parquet loading patterns
- [Halo opt-nemotron](https://github.com/himanshu748/halo/commit/8de5d154): in-memory Dataset fingerprint optimization

## Limits

The gigatoken path requires a compatible tokenizer and applies only to raw-text preparation. Direct Arrow tokenization holds the output in memory; other input formats and multi-rank jobs keep the map path. Chat and VLM tokenization and runtime training are unchanged. GPU training throughput and other datasets were not measured.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
