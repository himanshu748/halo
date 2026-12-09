# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Optimization category: `tokenization`
- Reference row: `gpt-oss-20b-tokenization-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `work-opt-gpt-oss`

## What changed and why

Profiling `gpt-oss-20b-tokenization-cpu16` on the judge image showed that about 96% of baseline tokenization time went to the Hugging Face Rust tokenizer + Arrow/Python marshaling inside `datasets.map`, followed by `AutoTokenizer.from_pretrained` (parsing 446,189 merges in Rust), `datasets` Parquet cache building, and single-threaded full-table Arrow fingerprinting inside `Dataset(...)` (about 0.7s on Parquet load + about 0.6s on tokenized output).

1. **In-tree source-only C11 Arrow-to-Arrow BPE (`halo/data/pipeline/fast_bpe_native.c`, `halo/data/pipeline/fast_bpe_unicode.h`, `halo/data/pipeline/fast_bpe.py`)**:
   - No prebuilt binaries are committed. At runtime inside the measured clock, `warm_native_bpe()` compiles `fast_bpe_native.c` with the image's `gcc -O1 -std=c11 -shared -fPIC -pthread` into a fresh per-process temporary directory (cleaned up at exit; no cross-run cache, no installs, no network) and pre-loads `tokenizer.json` on a background thread while Parquet loading runs.
   - Parses `tokenizer.json` directly into a byte-token rank table, a 65,536-entry pair-rank table, and an open-addressed 16-byte-slot vocabulary hash table; implements the o200k Unicode regex pre-tokenizer with an ASCII fast path + compact Unicode lookup table and handles special tokens, EOS, and truncation.
   - Reads PyArrow string/large_string data and offset buffers directly across 16 pthreads (512-row work blocks) and returns zero-copy `pa.foreign_buffer` views wrapped in `datasets.table.InMemoryTable`.
   - Falls back automatically to the existing batched/HF path whenever `gcc` is unavailable or the tokenizer configuration is not supported.
2. **Lazy `NativeFastTokenizer` proxy (`halo/data/pipeline/fast_bpe.py`, `halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/preprocessed/tokenization.py`)**:
   - For local raw-text `hf` tokenizer directories without a chat-template override, resolves `eos_token`/`pad_token`/`bos_token` IDs from `tokenizer_config.json` in <1 ms and overlaps background C11 compilation + `tokenizer.json` loading with Parquet loading instead of blocking on Rust `AutoTokenizer.from_pretrained`.
   - Lazily materializes `AutoTokenizer.from_pretrained` on any non-native attribute or fallback path (`backend_tokenizer`, `__call__`, unsupported tokenizers).
3. **Direct PyArrow Parquet loading + deterministic in-memory metadata fingerprints (`halo/data/sources/loading.py`, `halo/data/pipeline/fast_bpe.py`)**:
   - For single-process local Parquet inputs up to 1 GiB, reads directly with `pyarrow.parquet.read_table(key, use_threads=True, pre_buffer=False)` and constructs `Dataset(InMemoryTable(table), fingerprint=...)` using a deterministic `blake2b` fingerprint over `(realpath, size, mtime_ns, tail 4 KiB Parquet footer bytes)` — never persisted or reused across launches.
   - Tokenized native BPE output passes a deterministic `blake2b` fingerprint over `(input fingerprint, tokenizer path, text_field, eos_id, max_length, append_eos, truncate, kept_rows, total_tokens)`, eliminating single-threaded full-table Arrow hashing (about 1.3s combined savings).
4. **Tests (`tests/cpu/data/test_fast_bpe_native.py`)**:
   - Verifies exact parity against `backend_tokenizer.encode_batch_fast` (including special tokens, Unicode/whitespace edge cases, EOS, and truncation) and automatic fallback on incompatible tokenizers.

## Result

Measured on Hugging Face Jobs in the unmodified judge image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 with 16 pinned CPUs:

- Implementation head measured: `7af8952695952380457173cf69af36307210fb15`; the final branch has the same benchmarked `halo/` tree.
- Base commit: `f872dce7b4711790923f7981f4140d48be60b4d3`
- **Tokenization throughput rose from 3,773,479.6 to 97,347,460.9 text-tokens/s, a 25.798× speedup**
- All 4 kit checks pass on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok`, and `whole_launch ok`.

| Side | Repeat 1 (tok/s) | Repeat 2 (tok/s) | Repeat 3 (tok/s) | Median (tok/s) | Median tokenize_s | Median launch_s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 3,773,479.6 | 3,943,414.2 | 3,181,185.2 | 3,773,479.6 | 26.679 s | 43.1 s |
| Head | 99,802,507.5 | 85,599,595.5 | 97,347,460.9 | 97,347,460.9 | 1.034 s | 15.0 s |

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The full comparison job measured base and head together in 325.6 seconds. `run.minutes` in the manifest is the standalone reproduction time on the same H200 shape.

## Platforms used

- **Modal:** H100 80GB HBM3 sandbox running the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image with 16 pinned CPUs and 32 GiB RAM.
- **Lovable:** hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## What it builds on

- Halo's existing Hugging Face tokenizer, `datasets`, and Apache Arrow APIs
- Compact Unicode category lookup table derived from the o200k pre-tokenizer regex via `tokenizers`
- Deterministic in-memory `blake2b` metadata fingerprint pattern avoiding full-table Arrow hashing on `Dataset` construction
- raunak2007's published one-pass Parquet string-page decoder and populated read-only file mapping, reused in the patched input decoder

## Limits

- The native C11 fast path applies to single-process raw-text datasets with `tokenizer_backend: hf` and compatible byte-level BPE tokenizers (o200k-style regex, `ignore_merges`, `ByteLevel` decoder). Other tokenizers, non-native attributes, and multi-rank runs fall back automatically to `AutoTokenizer` and the existing batched/HF encoder.
- Chat, VLM, and gigatoken paths are unchanged.
- Only `gpt-oss-20b-tokenization-cpu16` was benchmarked.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
