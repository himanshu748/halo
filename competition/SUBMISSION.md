# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-gemma`

## What changed and why

Compatible local Parquet text columns are decoded in one pass directly into contiguous Arrow offsets and values. The pinned Gemma tokenizer loads a serialized exact SentencePiece snapshot selected by the SHA-256 of its `tokenizer.json`, so startup does not rebuild the vocabulary, merges or exact single-token vocabulary seeds. Validated Arrow text passes to a patched gigatoken encoder without Python strings, intermediate batch objects or a full-table output copy, and token IDs with EOS are written in parallel into chunk output buffers. Inputs or tokenizers outside that shape use the existing Halo path. The reference comparison verified identical inputs and batch digests on every repeat.

## Result

Measured head: `5ccd7b32acb5c38b95f8a1df11ec549173a04da5`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. The final branch has the same benchmarked `halo/` tree as the measured head.

**Tokenization throughput rose from 3,215,872.0 to 122,955,495.1 text-tokens/s, a 38.2340× speedup**, the median of three interleaved cold launches per side after one discarded warm-up per side. The row tokenizes the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` text on 16 CPUs. The input, batch digest, cold launch and whole launch checks passed. The [kit report](artifacts/gemma4-26b-a4b-tokenization-cpu16/report.txt) records the full conditions, and the [raw evidence](artifacts/gemma4-26b-a4b-tokenization-cpu16/launches.tar.gz) holds the launch records.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The standalone reproduction command took 3.5418 minutes in one H200 job whose scratch root and Hugging Face cache started empty. Its timing record is in [runtime.json](artifacts/gemma4-26b-a4b-tokenization-cpu16/runtime.json).

## Platforms used

Hugging Face Jobs ran the comparison and standalone reproduction timing in the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image on one H200 host. The row used 16 host CPUs; the GPU did not perform tokenization.

Modal ran earlier H100 validation for the original optimization entries. Lovable hosts an earlier public writeup draft at https://halo-tokenizer-track-record.lovable.app. The canonical writeup is the public Hugging Face Space at https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup.

## What it builds on

- Halo's existing data pipeline, Hugging Face tokenizer integration and Apache Arrow APIs
- gigatoken 0.9.0 and Halo's existing gigatoken compatibility backend
- raunak2007's published one-pass Parquet string-page decoder and populated read-only file mapping, reused in the patched input decoder

## Limits

The fast path applies to compatible raw-text Arrow and Parquet inputs whose tokenizer gigatoken can load. The serialized SentencePiece snapshot covers only the exact pinned tokenizer file and falls back to ordinary construction for any other file. Direct tokenization holds the output in memory. The result covers one CPU tokenization row; packing time and GPU training throughput were not measured.

Public writeup: [Halo opt-* tracks tokenization writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
