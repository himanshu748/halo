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

1. **In-tree C11 multi-threaded Arrow-direct BPE tokenizer** (`halo/data/pipeline/_native_bpe.c`, `halo/data/pipeline/_unicode_table.h`, `halo/data/pipeline/native_bpe.py`, `halo/data/preprocessed/tokenization.py`):
   - Compiles an in-tree C11 extension (`gcc -O2 -std=c11 -pthread`) inside the measured process and parses `tokenizer.json` directly in C, strictly verifying the supported contract (null normalizer, exact Tekken regex `Split(Isolated)` + `ByteLevel` pre-tokenizer, BPE model options, and non-normalized added tokens) and falling back cleanly to the Hugging Face backend for any other tokenizer.
   - Reads UTF-8 Arrow string buffers directly across 16 POSIX threads using SWAR special-token prefix scanning, a compact two-stage Unicode category table matching `tokenizers 0.23.1`, LeftmostLongest added-token trie matching, a thread-local direct-mapped chunk cache, and exact `ignore_merges` / BPE merge semantics.
   - Writes packed Arrow `ListArray` buffers (`input_ids` as `int32` and `attention_mask` as `int8`) directly without Python per-row list materialization, preserving empty/null filtering, EOS appending, and truncation.
2. **Overlapped compile and vocab warming** (`halo/data/preprocessed/prepare_dataset_tool.py`, `halo/data/pipeline/native_bpe.py`):
   - Starts compiling `_native_bpe.c` and loading local `tokenizer.json` on a background thread at the start of `load_tokenizer` so compilation overlaps `AutoTokenizer.from_pretrained` and Parquet loading inside the measured run.
3. **Direct buffered local Parquet loading** (`halo/data/sources/loading.py`):
   - Reads local `.parquet` files via `pyarrow.parquet.read_table(..., use_threads=True, memory_map=False, pre_buffer=True)` directly into `Dataset`, avoiding Hugging Face `datasets` cache-arrow round-trips and container overlayfs `mmap` page-fault overhead.
4. **Unit tests** (`tests/cpu/data/test_native_bpe.py`):
   - Verifies token-for-token equivalence against `PreTrainedTokenizerFast` across `ignore_merges` and `truncate` modes, special-token longest-match precedence, Unicode/emoji handling, empty/null filtering, and fallback rejection of unsupported tokenizers.

## Result

Measured on Modal using the unmodified judge image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (NVIDIA H100 80GB HBM3, 16 pinned CPUs `0-15`, 32 GiB RAM, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), comparing base `f872dce7b4711790923f7981f4140d48be60b4d3` against implementation head `ca508f93e3874825f162c8d094eab933586576b6`:

- **Headline speedup:** **7.766x** (`+676.6%`, `4,830,430.4` → `37,511,509.2` text-tokens/s median over 3 interleaved cold repeats per side + 1 discarded warm-up launch per side).
- **Raw base repeats:** `4,830,430.4`, `4,700,680.4`, `4,854,988.1` text-tokens/s (median `4,830,430.4`, `21.663s` in-clock, `38.9s` launch-to-exit).
- **Raw head repeats:** `36,716,723.9`, `37,511,509.2`, `37,747,573.1` text-tokens/s (median `37,511,509.2`, `2.790s` in-clock, `18.0s` launch-to-exit).
- **Standalone `compare.py measure` on head:** `37,602,541.8` text-tokens/s (`17.7s` launch-to-exit).
- **Kit checks:** `inputs ok`, `batch_digests ok` (`e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5` identical across all 100,000 docs / 104,641,092 tokens), `cold_launches ok` (head warm-up/median ratio `1.083`, limit `4.0`), `whole_launch ok` (`18.9s` saved in-clock, `20.9s` saved launch-to-exit).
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
