# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Public submission branch: `work-opt-gemma`.

## What changed and why

Raw-text datasets using the Hugging Face backend encode in batches. Compatible BPE tokenizers use a source-built encoder over Arrow string buffers. Compilation overlaps tokenizer loading, and a subprocess prepares compact model tables during input loading. Both finish before encoding; the prepared tables are reused only if they match the current tokenizer. Single-rank bakes without Arrow index indirection encode on native threads sharing the read-only model. Arrow reuses the native token buffers in row order without forked encode workers, scratch shards or concatenation. EOS and truncation are unchanged. Eligible local Parquet files use memory-mapped reads and parallel decode.

## Result

Provisional: **3,682,178.9 → 22,744,070.6 text-tokens/s (6.1768×)** against the competition base. Median whole launch was **47.1 → 23.6 s** on 16 pinned CPUs in the pinned Halo image on Modal. Three cold repeats per side passed the kit's inputs, batch digests, cold launches and whole-launch checks. See the [kit report](artifacts/gemma4-26b-a4b-tokenization-cpu16/report.txt).

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The host had an H100; the tokenization row did not use it. From empty caches, the standalone command took 76 seconds on the competition base and 56 seconds on measured revision `2cd73d63`, with matching batch digests. The subsequent metadata update does not change executable code.

## Platforms used

Modal ran the H100 comparison in the pinned judge image and the CPU-only profiling and iteration.

Coding agents: Qoder and Devin by Cognition AI. Their underlying model IDs are not disclosed.

## What it builds on

Builds on the public `work-opt-gemma` batching implementation (`2969f828`) and Halo's Hugging Face tokenizer and Arrow APIs. The opt-nemotron and opt-inkling sessions suggested compiling an in-tree BPE encoder over Arrow buffers inside the clock. [Opt-nemotron's public implementation](https://github.com/himanshu748/halo/commit/8de5d15477cc5749dfd4d92f8d465f942350871b) also inspired the single-rank threaded encoding and chunked output design. The Gemma implementation uses no code from those sessions.

## Limits

Applies to raw text with `tokenizer_backend: hf`. Multi-rank and indexed inputs retain the coordinated map path. Unsupported BPE configurations still use Hugging Face. Chat, VLM and gigatoken are unchanged. No GPU training throughput or other datasets were measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
