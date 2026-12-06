# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Small`
- Category: `data-processing`
- Reference row: `inkling2-small-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@himanshu748`
- Public fork branch: `work` (`final_review: false`, held for owner review)

## What changed and why

1. **General-purpose runtime-compiled C11 `o200k_base` BPE tokenizer + BFD packer** (`halo/data/pipeline/_fast_text_prep.c`, `halo/data/pipeline/_ucd_tables.h`, `halo/data/pipeline/fast_text_prep.py`, wired in `halo/data/preprocessed/preparation.py`):
   - Implements full Unicode 16.0 `o200k_base` pre-tokenization (two-stage lookup table generated from Hugging Face `tokenizers` regex classes), ByteLevel BPE encoding with interleaved open-addressed short-token hash tables and per-thread cache-line-aligned piece caches, special-token matching in declaration order, EOS/truncation, and exact Best-Fit-Decreasing (BFD) bin packing using a bitset best-fit search, intrusive FIFO bin queues, counting sort, and direct single-copy assembly into output token buffers.
   - Operates zero-copy on PyArrow string buffers across worker threads via `pthread`, eliminating Python/Arrow per-row serialization and intermediate HF dataset map/filter copies.
   - **Build inside the clock, no committed binaries:** `_fast_text_prep.c` (~34 KB) and `_ucd_tables.h` (~161 KB) are committed as plain source only. On first use inside `run_dataset_preparation`, `fast_text_prep.py` compiles a shared library with the judge image's preinstalled `gcc -O2 -march=x86-64-v3 -std=c11 -shared -fPIC -pthread` into a per-process `tempfile.mkdtemp()` directory cleaned up at exit — zero runtime installs, zero network access, zero files written to interpreter/repo directories, and zero cross-launch caching (verified by cold-launch ratio `0.97` vs the `4.0` limit).
   - **General compatibility and automatic fallback:** activates only when `tokenizer.json` matches an unmodified `o200k_base` ByteLevel BPE (`normalizer: null`, exact `O200K_PRETOKENIZER_REGEX`, no-op post-processor) for raw-text BFD bakes; all other tokenizers and configs fall back to the existing batched Arrow / `FastBPE` / Hugging Face path.
2. **Direct memory-mapped PyArrow `ParquetFile` projection + concurrent load** (`halo/data/preprocessed/prepare_dataset_tool.py`):
   - Reads only `text_field` via `pyarrow.parquet.ParquetFile(key, memory_map=True, pre_buffer=False).read(columns=[text_field], use_threads=True)` for local Parquet text inputs without image columns, running concurrently with the lightweight `FastTextTokenizer` loader (which strips `vocab`/`merges` in C and compiles `_fast_text_prep.c` in parallel with Parquet I/O, exposing a lazy `backend_tokenizer` property for post-clock `tokenizer_sha256` verification).

## Result

Measured head: `43f28b67a8cfe747680d125df6478cd93a6d3eff`; base: `f872dce7b4711790923f7981f4140d48be60b4d3` on the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image (Modal H100 80GB HBM3, 16 pinned CPUs, 32 GiB RAM).

- Headline: **2,914.3 → 34,106.4 rows/s** (**11.7033×**, **+1,070.33%**), 3 interleaved repeats per side + 1 discarded warm-up per side.
- Checks passed on every repeat: `inputs ok`, `batch_digests ok`, `cold_launches ok` (head warm-up/median ratio `0.97`), `whole_launch ok` (median base/head launch-to-exit `58.7 / 26.9 s`, saving `31.4 s` in clock and `31.8 s` launch-to-exit; CPU share `0.70 / 0.30`).
- Artifacts: `competition/artifacts/inkling2-small-data-processing-cpu16/{result.json,report.txt,compare.log,preflight.log}`.

## Platforms used

- **Modal (`partner_tracks: [modal]`):** Ran the official 3-repeat paired H100 comparison (8 launches, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, H100 80GB HBM3, 16 pinned CPUs, 32 GiB RAM) as well as in-image CPU tests and profiling in ephemeral Modal sandboxes.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

## What it builds on

- OpenAI and Shantanu Jain: `tiktoken` 0.14.0 CoreBPE (MIT; `halo/data/pipeline/TIKTOKEN_LICENSE`)
- Hugging Face `tokenizers` (Unicode 16.0 regex character-class definitions for `o200k_base`)
- TRL `_pack_bfd` Best-Fit-Decreasing packing algorithm and Apache Arrow / PyArrow

## Limits

Applies only to raw-text BFD bakes with compatible `o200k_base` ByteLevel BPE tokenizers (`tokenizer_backend: hf`). Chat, VLM, gigatoken, completion-only, and non-BFD paths fall back to existing code paths. Only the listed CPU reference row was benchmarked; GPU training throughput and other datasets were not measured.

## Acknowledgment

- Rules read and accepted by: @himanshu748, 2026-12-04
