# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `nemotron-3.5-lightning-tokenization-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@himanshu748`
- Branch of the public fork that holds the final code: `work-opt-nemotron`

## What changed and why

1. **In-tree C11 multi-threaded zero-copy Arrow BPE tokenizer** (`halo/data/pipeline/_native_bpe.c`, `halo/data/pipeline/_unicode_table.h`, `halo/data/pipeline/native_bpe.py`, `halo/data/preprocessed/tokenization.py`):
   - Compiles an in-tree C11 extension (`gcc -O2 -std=c11 -pthread`) inside the measured process and parses `tokenizer.json` directly in C, strictly verifying the supported contract (null normalizer, exact Tekken regex `Split(Isolated)` + `ByteLevel` pre-tokenizer, BPE model options, and non-normalized added tokens) and falling back cleanly to the Hugging Face backend for any other tokenizer.
   - Reads UTF-8 Arrow string buffers directly across 16 POSIX threads using SWAR special-token prefix scanning, a compact two-stage Unicode category table matching `tokenizers 0.23.1`, LeftmostLongest added-token trie matching, a 16K-entry thread-local direct-mapped chunk cache, and exact `ignore_merges` / BPE merge semantics.
   - Exposes each 1024-row block's `offsets` and `input_ids` buffers directly to PyArrow via a zero-copy `OwnedBuf` Python buffer object (eliminating whole-array copy passes and page faults), shares a single `int8(1)` buffer across all `attention_mask` `ListArray` chunks, and wraps the resulting Arrow table directly in `InMemoryTable` without Python per-row list materialization.
2. **Lazy native tokenizer proxy and overlapped compile/Parquet loading** (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/native_bpe.py`):
   - Reads special-token strings and IDs (`eos_token`, `pad_token`, `bos_token`) directly from local `tokenizer_config.json` via `NativeFastTokenizer`, avoiding eager `AutoTokenizer.from_pretrained` inside the measured clock while preserving transparent lazy fallback for any non-native attribute or call.
   - Starts compiling `_native_bpe.c` and loading local `tokenizer.json` on a background thread at the start of `load_tokenizer` so compilation and vocab loading overlap Parquet loading inside `run_dataset_preparation`.
3. **Direct memory-mapped local Parquet loading and deterministic `InMemoryTable` fingerprinting** (`halo/data/sources/loading.py`, `halo/data/preprocessed/tokenization.py`):
   - Reads local `.parquet` files via `pyarrow.parquet.read_table(..., use_threads=True, memory_map=True, pre_buffer=False)` directly into `Dataset(InMemoryTable(table), fingerprint=...)` using a deterministic blake2b metadata fingerprint, and supplies a deterministic input+config fingerprint to the tokenized output `Dataset(InMemoryTable(table), info=..., fingerprint=...)`, avoiding two single-threaded full-table Arrow fingerprint hashes (~1.28 s combined).
4. **Unit tests** (`tests/cpu/data/test_native_bpe.py`):
   - Verifies token-for-token equivalence against `PreTrainedTokenizerFast` across `ignore_merges` and `truncate` modes, special-token longest-match precedence, Unicode/emoji handling, empty/null filtering, lazy `NativeFastTokenizer` avoidance of eager HF loads, and fallback rejection of unsupported tokenizers.

## Result

Measured on Modal using the unmodified judge image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (NVIDIA H100 80GB HBM3, 16 pinned CPUs `0-15`, 32 GiB RAM, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), comparing base `f872dce7b4711790923f7981f4140d48be60b4d3` against implementation head `dbb93a48e52193e99b004b2fa8207914f8452b20`:

- **Headline speedup:** **14.965x** (`+1396.5%`, `4,526,223.9` → `67,733,540.9` text-tokens/s median over 3 interleaved cold repeats per side + 1 discarded warm-up launch per side).
- **Raw base repeats:** `4,519,063.1`, `4,526,223.9`, `4,535,583.4` text-tokens/s (median `4,526,223.9`, `23.119s` in-clock, `41.2s` launch-to-exit).
- **Raw head repeats:** `66,320,865.6`, `68,972,639.7`, `67,733,540.9` text-tokens/s (median `67,733,540.9`, `1.545s` in-clock, `19.0s` launch-to-exit).
- **Standalone `compare.py measure` on head:** `66,485,387.6` text-tokens/s (`19.0s` launch-to-exit).
- **Kit checks:** `inputs ok`, `batch_digests ok` (`e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` identical across all 100,000 docs / 104,644,897 tokens), `cold_launches ok` (head warm-up/median ratio `1.036`, limit `4.0`), `whole_launch ok` (`21.6s` saved in-clock, `22.2s` saved launch-to-exit).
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

## Platforms used

- **Modal:** sandboxes running the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image (NVIDIA H100 80GB HBM3, 16 pinned CPUs, 32 GiB RAM) ran the 3-repeat comparison and measure verification.
- **Lovable:** hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## What it builds on

- Halo's existing Hugging Face tokenizer and Apache Arrow data pipeline APIs.
- HuggingFace `tokenizers 0.23.1` Unicode category definitions (table generated into `halo/data/pipeline/_unicode_table.h`).

## Limits

- Applies to raw-text datasets (`tokenizer_backend: hf`) whose `tokenizer.json` satisfies the verified Tekken/ByteLevel BPE contract; all other tokenizers fall back to the existing Hugging Face path.
- Requires `gcc` on `PATH` for native compilation (falls back cleanly if unavailable).
- Only `nemotron-3.5-lightning-tokenization-cpu16` was measured; GPU training throughput and other datasets were not benchmarked.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

- Rules read and accepted by: `@himanshu748`, 2026-12-04
