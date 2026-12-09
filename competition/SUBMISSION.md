# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Small`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `inkling2-small-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `work-opt-inkling`

## What changed and why

1. **General-purpose runtime-compiled C11 `o200k_base` BPE tokenizer + BFD packer** (`halo/data/pipeline/_fast_text_prep.c`, `halo/data/pipeline/_ucd_tables.h`, `halo/data/pipeline/fast_text_prep.py`, wired in `halo/data/preprocessed/preparation.py`):
   - Implements full Unicode 16.0 `o200k_base` pre-tokenization (two-stage lookup table generated from Hugging Face `tokenizers` regex classes), ByteLevel BPE encoding with interleaved open-addressed short-token hash tables and per-thread cache-line-aligned piece caches, special-token matching in declaration order, EOS/truncation, and exact Best-Fit-Decreasing (BFD) bin packing using a bitset best-fit search, intrusive FIFO bin queues, counting sort, and direct single-copy assembly into output token buffers.
   - Operates zero-copy on PyArrow string buffers across worker threads via `pthread`, eliminating Python/Arrow per-row serialization and intermediate HF dataset map/filter copies.
   - **Build inside the clock, no committed binaries:** `_fast_text_prep.c` (~34 KB) and `_ucd_tables.h` (~161 KB) are committed as plain source only. On first use inside `run_dataset_preparation`, `fast_text_prep.py` compiles a shared library with the judge image's preinstalled `gcc -O2 -march=x86-64-v3 -std=c11 -shared -fPIC -pthread` into a per-process `tempfile.mkdtemp()` directory cleaned up at exit — zero runtime installs, zero network access, zero files written to interpreter/repo directories, and zero cross-launch caching (verified by cold-launch ratio `1.02` vs the `4.0` limit).
   - **General compatibility and automatic fallback:** activates only when `tokenizer.json` matches an unmodified `o200k_base` ByteLevel BPE (`normalizer: null`, exact `O200K_PRETOKENIZER_REGEX`, no-op post-processor) for raw-text BFD bakes; all other tokenizers and configs fall back to the existing batched Arrow / Hugging Face path.
2. **Direct memory-mapped PyArrow `ParquetFile` projection, concurrent load, and deterministic in-memory `Dataset` fingerprints** (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/fast_text_prep.py`):
   - Reads only `text_field` via `pyarrow.parquet.ParquetFile(key, memory_map=True, pre_buffer=False).read(columns=[text_field], use_threads=True)` for local Parquet text inputs without image columns, running concurrently with the lightweight `FastTextTokenizer` loader (which strips `vocab`/`merges` in C and compiles `_fast_text_prep.c` in parallel with Parquet I/O, exposing a lazy `backend_tokenizer` property for post-clock `tokenizer_sha256` verification).
   - Supplies deterministic, content-identifying in-memory `blake2b` fingerprints (`fingerprint=`) to `Dataset(InMemoryTable(...))` on both Parquet load (resolved path, file size/mtime, column name, Parquet footer row/row-group counts) and native BFD output (input fingerprint, tokenizer identity, tokenization/packing config, output counts) — never persisted, avoiding ~0.75 s of single-threaded full-table Arrow hashing.

## Result

Measured head: `61006ed21eb305e78bab1f40aa53a40b5a4bf17f`; base: `f872dce7b4711790923f7981f4140d48be60b4d3` on the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image on one Hugging Face H200 host.

- Headline: **3,944.8 → 66,622.3 rows/s** (**16.8887×**, **+1,588.87%**), 3 interleaved repeats per side + 1 discarded warm-up per side.
- Checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok` (head warm-up/median ratio `1.64`), `whole_launch ok` (median base/head launch-to-exit `39.1 / 15.2 s`, saving `23.9 s` in clock and launch-to-exit; CPU share `0.70 / 0.46`).
- Artifacts: `competition/artifacts/inkling2-small-data-processing-cpu16/{result.json,report.txt,launches.tar.gz}`.

## Platforms used

- **Modal (`partner_tracks: [modal]`):** Ran earlier profiling and comparisons in ephemeral Modal sandboxes. Hugging Face Jobs ran the final official 3-repeat paired comparison in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 host with 16 CPUs used by the row.
- **Lovable (`partner_tracks: [lovable]`):** Hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## What it builds on

- Hugging Face `tokenizers` (Unicode 16.0 regex character-class definitions for `o200k_base`)
- TRL `_pack_bfd` Best-Fit-Decreasing packing algorithm and Apache Arrow / PyArrow

## Limits

Applies only to raw-text BFD bakes with compatible `o200k_base` ByteLevel BPE tokenizers (`tokenizer_backend: hf`). Chat, VLM, gigatoken, completion-only, and non-BFD paths fall back to existing code paths. Only the listed CPU reference row was benchmarked; GPU training throughput and other datasets were not measured.

## Acknowledgment

- Rules read and accepted by: @himanshu748, 2026-12-04
