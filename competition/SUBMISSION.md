# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-inkling`

## What changed and why

Compatible local Parquet text columns are decoded in one pass directly into contiguous Arrow offsets and values. Tokenizer construction starts while the input is read. For the exact pinned tokenizer.json, the constructor loads serialized immutable vocabulary, merge and added-token tables selected by the file's SHA-256 instead of reparsing and rebuilding them. The validated Arrow buffers then pass to a patched gigatoken encoder without Python strings, intermediate batch objects or a full-table output copy, and token IDs with EOS are written in parallel into chunk output buffers. Inputs or tokenizers outside that shape use the existing Halo path. The reference comparison verified identical inputs and batch digests on every repeat.

## Result

Measured head: `8724147ba0a2933c90a1b72b3a2708aaf49c0907`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. The final branch has the same benchmarked `halo/` tree as the measured head.

**Tokenization throughput rose from 4,121,460.8 to 307,137,244.1 text-tokens/s, a 74.5215× speedup**, the median of three interleaved cold launches per side after one discarded warm-up per side. The row tokenizes the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` text on 16 CPUs. The input, batch digest, cold launch and whole launch checks passed. The [kit report](artifacts/inkling2-small-tokenization-cpu16/report.txt) records the full conditions, and the [raw evidence](artifacts/inkling2-small-tokenization-cpu16/launches.tar.gz) holds the launch records.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## Platforms used

Hugging Face Jobs ran the comparison in the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image on one H200 host. The row used 16 host CPUs; the GPU did not perform tokenization.

Modal ran earlier H100 validation for the original optimization entries. Lovable hosts an earlier public writeup draft (https://halo-tokenizer-track-record.lovable.app). The canonical writeup is the public Hugging Face Space (https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup).

## What it builds on

- Halo's existing data pipeline, Hugging Face tokenizer integration and Apache Arrow APIs
- gigatoken 0.9.0 and Halo's existing gigatoken compatibility backend
- raunak2007's published one-pass Parquet string-page decoder and populated read-only file mapping, reused in the patched input decoder

## Limits

The fast path applies to compatible raw-text Arrow and Parquet inputs whose tokenizer gigatoken can load. Other input shapes use the existing path. The serialized tokenizer tables cover the exact pinned tokenizer.json files and fall back to ordinary construction for any other file. Direct tokenization holds the output in memory. The result covers one CPU tokenization row; packing time and GPU training throughput were not measured.

Public writeup: [Halo opt-* tracks tokenization writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
