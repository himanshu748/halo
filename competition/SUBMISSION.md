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

Raw-text datasets using the Hugging Face backend encode in batches. Compatible BPE tokenizers use a source-built encoder over Arrow string buffers. It caches short normalized chunks only at boundaries no merge can cross, writes token IDs into Arrow buffers, and preserves EOS, truncation and row order. Other tokenizers use the Hugging Face path.

## Result

Provisional: **3,581,990.2 → 12,322,577.8 text-tokens/s (3.4401×)** against the competition base. Median whole launch was **49.2 → 29.5 s** on 16 pinned CPUs in the pinned Halo image on Modal. Three cold repeats per side passed the kit's inputs, batch digests, cold launches and whole-launch checks. See the [kit report](artifacts/gemma4-26b-a4b-tokenization-cpu16/report.txt).

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The host had an H100; the tokenization row did not use it. The standalone command was verified from empty caches on the base and the preceding native revision, before the unknown-character fix.

## Platforms used

Modal ran the H100 comparison in the pinned judge image and the CPU-only profiling and iteration.

## What it builds on

Builds on the public `work-opt-gemma` batching implementation (`2969f828`) and Halo's Hugging Face tokenizer and Arrow APIs. The opt-nemotron and opt-inkling sessions suggested compiling an in-tree BPE encoder over Arrow buffers inside the clock. This implementation is Gemma-compatible and uses no code from those sessions.

## Limits

Applies to raw text with `tokenizer_backend: hf`. Non-fork workers retain the serialized callable path. Chat, VLM and gigatoken are unchanged. No GPU training throughput or other datasets were measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
