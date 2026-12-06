# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `nemotron-3.5-lightning-tokenization-cpu16`
- Partner tracks: `modal`
- Team lead: `@himanshu748`
- Branch: `work-opt-nemotron` (`final_review: false`, held for owner review)

## What changed and why

1. **In-tree C11 multi-threaded zero-copy Arrow BPE tokenizer** (`halo/data/pipeline/_native_bpe.c`, `halo/data/pipeline/_unicode_table.h`, `halo/data/pipeline/native_bpe.py`, `halo/data/preprocessed/tokenization.py`):
   - Compiles an in-tree C11 extension (`gcc -O2 -std=c11 -pthread`) inside the measured process and parses `tokenizer.json` directly in C, strictly verifying the supported contract (null normalizer, exact Tekken regex `Split(Isolated)` + `ByteLevel` pre-tokenizer, BPE model options, and non-normalized added tokens) and falling back cleanly to the Hugging Face backend for any other tokenizer.
   - Reads UTF-8 Arrow string buffers directly across 16 POSIX threads using SWAR special-token prefix scanning, a compact two-stage Unicode category table matching `tokenizers 0.23.1`, LeftmostLongest added-token trie matching, a 16K-entry thread-local direct-mapped chunk cache, and exact `ignore_merges` / BPE merge semantics.
   - Exposes each 1024-row block's `offsets` and `input_ids` buffers directly to PyArrow via a zero-copy `OwnedBuf` Python buffer object (eliminating whole-array copy passes and page faults), shares a single `int8(1)` buffer across all `attention_mask` `ListArray` chunks, and wraps the resulting Arrow table directly in `InMemoryTable` without Python per-row list materialization.
2. **Lazy native tokenizer proxy and overlapped compile/Parquet loading** (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/native_bpe.py`):
   - Reads special-token strings and IDs (`eos_token`, `pad_token`, `bos_token`) directly from local `tokenizer_config.json` via `NativeFastTokenizer`, avoiding eager `AutoTokenizer.from_pretrained` inside the measured clock while preserving transparent lazy fallback for any non-native attribute or call.
   - Starts compiling `_native_bpe.c` and loading local `tokenizer.json` on a background thread at the start of `load_tokenizer` so compilation and vocab loading overlap Parquet loading inside `run_dataset_preparation`.
3. **Direct memory-mapped local Parquet loading** (`halo/data/sources/loading.py`):
   - Reads local `.parquet` files via `pyarrow.parquet.read_table(..., use_threads=True, memory_map=True, pre_buffer=False)` directly into `Dataset`, avoiding Hugging Face `datasets` cache-arrow round-trips and extra read-buffer copies.
4. **Unit tests** (`tests/cpu/data/test_native_bpe.py`):
   - Verifies token-for-token equivalence against `PreTrainedTokenizerFast` across `ignore_merges` and `truncate` modes, special-token longest-match precedence, Unicode/emoji handling, empty/null filtering, lazy `NativeFastTokenizer` avoidance of eager HF loads, and fallback rejection of unsupported tokenizers.

## Result

Measured on Modal using the unmodified judge image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (NVIDIA H100 80GB HBM3, 16 pinned CPUs `0-15`, 32 GiB RAM, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), comparing base `f872dce7b4711790923f7981f4140d48be60b4d3` against implementation head `070a7cd59280aa47860f4798519ba36e85c73f94`:

- **Headline speedup:** **9.755x** (`+875.5%`, `4,107,030.9` → `40,062,894.3` text-tokens/s median over 3 interleaved cold repeats per side + 1 discarded warm-up launch per side).
- **Raw base repeats:** `4,159,299.8`, `3,842,590.8`, `4,107,030.9` text-tokens/s (median `4,107,030.9`, `25.479s` in-clock, `45.6s` launch-to-exit).
- **Raw head repeats:** `38,637,194.5`, `40,602,698.8`, `40,062,894.3` text-tokens/s (median `40,062,894.3`, `2.612s` in-clock, `21.2s` launch-to-exit).
- **Standalone `compare.py measure` on head:** `39,748,835.5` text-tokens/s (`20.5s` launch-to-exit).
- **Kit checks:** `inputs ok`, `batch_digests ok` (`e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` identical across all 100,000 docs / 104,644,897 tokens), `cold_launches ok` (head warm-up/median ratio `0.939`, limit `4.0`), `whole_launch ok` (`22.9s` saved in-clock, `24.4s` saved launch-to-exit).
- **Raw artifacts:** `competition/artifacts/nemotron-3.5-lightning-tokenization-cpu16/report.txt`, `result.json`, and `measure.txt`.

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on a supported GPU host with at least 16 CPUs:

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16 \
  --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

Three-repeat base-vs-head comparison:

```bash
HF_HOME="/tmp/halo-scratch/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 \
  --base f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 3 \
  --root /tmp/halo-scratch/reference --out /tmp/halo-job/results
```

## What it builds on

- Halo's existing Hugging Face tokenizer and Apache Arrow data pipeline APIs.
- HuggingFace `tokenizers 0.23.1` Unicode category definitions (table generated into `halo/data/pipeline/_unicode_table.h`).
- OpenAI and Shantanu Jain: `tiktoken 0.14.0` CoreBPE (MIT; `halo/data/pipeline/TIKTOKEN_LICENSE`, retained from earlier branch commits).

## Limits

- Applies to raw-text datasets (`tokenizer_backend: hf`) whose `tokenizer.json` satisfies the verified Tekken/ByteLevel BPE contract; all other tokenizers fall back to the existing Hugging Face path.
- Requires `gcc` on `PATH` for native compilation (falls back cleanly if unavailable).
- Only `nemotron-3.5-lightning-tokenization-cpu16` was measured; GPU training throughput and other datasets were not benchmarked.

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
