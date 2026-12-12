# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-mistral`

## What changed and why

Compatible local Parquet string columns are decoded natively in one pass directly into contiguous Arrow offsets and values. Tokenizer construction starts while the input is read, and the bundled native extension loads uncompressed. When tokenizer_config.json does not define EOS, the lazy loader decodes only tokenizer.json's leading added-token array, with a full JSON parse as the fallback. For the exact pinned tokenizer.json, the constructor loads serialized immutable vocabulary, merge and added-token tables selected by the file's SHA-256 instead of reparsing and rebuilding them. The validated Arrow buffers then pass to a patched gigatoken encoder without Python strings, intermediate batch objects or a full-table output copy, and token IDs with EOS are written in parallel into chunk output buffers. For the packed raw-text shape the direct table omits the all-ones attention mask because coordinated packing discards it before packing; fallback paths keep the mask. Empty and null rows in contiguous Arrow columns are skipped before direct encoding, matching the rows the established map drops. Multi-chunk and large-string columns can use the same direct encoder, and compatible uncompressed Parquet columns use the native decoder. Inputs or tokenizers outside those shapes use the existing Halo path. The reference comparison verified identical inputs and batch digests on every repeat.

## Result

Measured head: `4b7eae1cd8c0b754043933a39e4ebc9a89676089`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. The final branch has the same benchmarked `halo/` tree as the measured head.

**Tokenization throughput rose from 4,802,532.9 to 410,252,840.0 text-tokens/s, a 85.4243× speedup**, the median of three interleaved cold launches per side after one discarded warm-up per side. The row tokenizes the pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` text on 16 CPUs of one RTX 6000 PRO host. The input, batch digest, cold launch and whole launch checks passed. The [kit report](artifacts/mistral-small-4-tokenization-cpu16/report.txt) records the full conditions, and the [raw evidence](artifacts/mistral-small-4-tokenization-cpu16/launches.tar.gz) holds the launch records.

A supplementary 20,000-row local Parquet input with empty, null and non-empty unique strings produced identical tokenized row counts, token counts, content digests and batch digests on base and head in multi-row-group snappy and one-row-group uncompressed forms. This check is robustness evidence, not the reported result.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HALO_RAW_TEXT_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## Platforms used

Hugging Face Jobs ran the comparison and the standalone reproduction check in the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image on one RTX 6000 PRO host. The row used 16 host CPUs; the GPU did not perform tokenization.

Modal hosted early development runs on December 6: 12 apps for the Gemma tokenization row (2,912 H100-app seconds and 560 CPU-only-app seconds, about $4.17 at list rates for app wall time, not billed usage, recorded in competition/artifacts/gemma4-26b-a4b-tokenization-cpu16/round3-evidence.tar.gz on the work-opt-gemma branch) plus short probe runs for the gpt-oss, Nemotron and Mistral rows. None of the final reported numbers ran on Modal. Lovable generated one public writeup page at https://halo-tokenizer-track-record.lovable.app, including its page structure, results table, method section and limits section; that page is the Best use of Lovable entry, and no measurement ran there. The optimization-track writeup is also published as a Hugging Face Space at https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup.

## What it builds on

- Halo's existing data pipeline, Hugging Face tokenizer integration and Apache Arrow APIs
- gigatoken 0.9.0 and Halo's existing gigatoken compatibility backend
- raunak2007's published one-pass Parquet string-page decoder and populated read-only file mapping, reused in the patched input decoder

## Limits

The fast path applies to compatible raw-text Arrow and Parquet inputs whose tokenizer gigatoken can load. Other input shapes use the existing path. The serialized tokenizer tables cover the exact pinned tokenizer.json files and fall back to ordinary construction for any other file. Direct tokenization holds the output in memory. The result covers one CPU tokenization row; packing time and GPU training throughput were not measured.

Public writeup: [Halo opt-* tokenization speedups](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-opt-tokenizer-writeup).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
