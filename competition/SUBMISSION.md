# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `tokenization`
- Reference row: `gpt-oss-20b-tokenization-cpu16`
- Partner tracks: `modal`
- Team lead: `@himanshu748`
- Public fork branch: `work-opt-gpt-oss` (`final_review: false` pending owner approval)

## What changed and why

Profiling `gpt-oss-20b-tokenization-cpu16` on the judge image showed that ~96% of tokenization time went to the Hugging Face Rust tokenizer + Arrow/Python marshaling inside `datasets.map`.

1. **In-tree source-only C11 Arrow-to-Arrow BPE (`halo/data/pipeline/fast_bpe_native.c`, `halo/data/pipeline/fast_bpe_unicode.h`, `halo/data/pipeline/fast_bpe.py`)**:
   - No prebuilt binaries are committed. At runtime inside the measured clock, `warm_native_bpe()` (called from `load_tokenizer()` in `halo/data/preprocessed/prepare_dataset_tool.py`) compiles `fast_bpe_native.c` with the image's `gcc -O3 -std=c11 -shared -fPIC -pthread` into a fresh per-process temporary directory (cleaned up at exit; no cross-run cache, no installs, no network), overlapping compilation with single-threaded `AutoTokenizer.from_pretrained`.
   - Parses `tokenizer.json` directly into a byte-token rank table, a 65,536-entry pair-rank table, and an open-addressed vocabulary hash table; implements the o200k Unicode regex pre-tokenizer using a compact lookup table and handles special tokens, EOS, and truncation.
   - Reads PyArrow string/large_string data and offset buffers directly across pthreads and returns zero-copy `pa.foreign_buffer` views wrapped in `datasets.table.InMemoryTable`.
   - Falls back automatically to the existing batched/HF path whenever `gcc` is unavailable or the tokenizer configuration is not supported.
2. **Direct mmap Parquet loading (`halo/data/sources/loading.py`)**:
   - For single-process local Parquet inputs up to 2 GiB, reads directly with `pyarrow.parquet.read_table(pa.memory_map(...), use_threads=True, pre_buffer=False)` instead of copying through Hugging Face `datasets` Arrow cache builders.
3. **Tests (`tests/cpu/data/test_fast_bpe_native.py`)**:
   - Verifies exact parity against `backend_tokenizer.encode_batch_fast` (including special tokens, Unicode/whitespace edge cases, EOS, and truncation) and automatic fallback on incompatible tokenizers.

## Result

Measured on Modal (NVIDIA H100 80GB HBM3, 16 pinned CPUs, 32 GiB RAM) running the unmodified judge image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

- Implementation head measured: `41e6f08b0c22d480cdfe25c541d326624263bad9`
- Base commit: `f872dce7b4711790923f7981f4140d48be60b4d3`
- Headline speedup: **3,984,179.7 -> 26,994,814.7 text-tokens/s**, gain **6.776x (+577.6%)**
- All 4 kit checks pass on every repeat: `inputs ok`, `batch_digests ok` (0 token mismatches across all 100,000 rows / 100,674,116 tokens), `cold_launches ok` (head warm-up ratio 1.04 vs limit 4.0), `whole_launch ok` (21.5s clock saved, 21.9s launch saved, +15.75s margin).

| Side | Repeat 1 (tok/s) | Repeat 2 (tok/s) | Repeat 3 (tok/s) | Median (tok/s) | Median tokenize_s | Median launch_s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 3,984,179.7 | 4,015,209.8 | 3,957,886.8 | 3,984,179.7 | 25.268 s | 48.4 s |
| Head | 27,084,469.5 | 26,994,814.7 | 26,986,239.2 | 26,994,814.7 | 3.729 s | 26.5 s |

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

Full 8-launch base-vs-head comparison wall time on Modal H100 (16 pinned CPUs, 32 GiB RAM): 419.4 s (~7 minutes).

## What it builds on

- Halo's existing Hugging Face tokenizer, `datasets`, and Apache Arrow APIs
- Compact Unicode category lookup table derived from the o200k pre-tokenizer regex via `tokenizers`

## Limits

- The native C11 fast path applies to single-process raw-text datasets with `tokenizer_backend: hf` and compatible byte-level BPE tokenizers (o200k-style regex, `ignore_merges`, `ByteLevel` decoder). Other tokenizers and multi-rank runs fall back automatically to the existing batched/HF encoder.
- Chat, VLM, and gigatoken paths are unchanged.
- Only `gpt-oss-20b-tokenization-cpu16` was benchmarked.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
