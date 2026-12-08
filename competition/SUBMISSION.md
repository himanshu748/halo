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

Raw-text datasets using the Hugging Face backend encode in batches. For supported local Gemma BPE tokenizers, a lazy proxy resolves special IDs from the local tokenizer files and loads Hugging Face only when needed. A separately compiled C11 parser validates tokenizer JSON and prepares native tables during memory-mapped, threaded Parquet loading. Both the parser and the C++ encoder compile from source inside the clock. Single-rank bakes without Arrow index indirection encode on native threads sharing the read-only model. Arrow reuses native token buffers in row order without forked encode workers, scratch shards or concatenation. EOS and truncation are unchanged.

## Result

Provisional: **3,738,595.7 → 41,385,102.4 text-tokens/s (11.0697×)** against the competition base. Median whole launch was **47.5 → 22.4 s** on 16 pinned CPUs in the pinned Halo image on Modal. Three cold repeats per side passed the kit's inputs, batch digests, cold launches and whole-launch checks. See the [kit report](artifacts/gemma4-26b-a4b-tokenization-cpu16/report.txt).

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The host had an H100; the tokenization row did not use it. From empty caches, the standalone command took 126 seconds on the competition base and 102 seconds on measured revision `f4c6d1ca`, with matching batch digests. The subsequent metadata update does not change executable code.

## Platforms used

Modal ran the H100 comparison in the pinned judge image and the CPU-only profiling and iteration.

Lovable hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

Coding agents: Qoder and Devin by Cognition AI. Their underlying model IDs are not disclosed.

## What it builds on

Builds on the public `work-opt-gemma` batching implementation (`2969f828`) and Halo's Hugging Face tokenizer and Arrow APIs. The opt-nemotron and opt-inkling sessions suggested compiling an in-tree BPE encoder over Arrow buffers inside the clock. [Opt-nemotron](https://github.com/himanshu748/halo/commit/8de5d15477cc5749dfd4d92f8d465f942350871b) inspired the single-rank threaded encoding and chunked output; [opt-gpt-oss](https://github.com/himanshu748/halo/commit/ef35b2028134ec28bebbd2c6ab75d07c08ee681c) inspired the lazy tokenizer proxy. The Gemma implementation uses no code from those sessions.

## Limits

Applies to raw text with `tokenizer_backend: hf`. Multi-rank and indexed inputs retain the coordinated map path. Unsupported BPE configurations still use Hugging Face. Chat, VLM and gigatoken are unchanged. No GPU training throughput or other datasets were measured.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
