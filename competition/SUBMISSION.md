# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Intended public branch: `work-opt-gemma`. This candidate is private.

## What changed and why

Raw-text datasets using the Hugging Face backend encode in batches and assemble token IDs into Arrow arrays. Forked map workers inherit the tokenizer instead of serializing it. The batched path materializes each row's token IDs once and preserves EOS, truncation and row order.

## Result

Provisional: **3,308,859.2 → 7,782,350.8 text-tokens/s (2.3520×)** against the competition base. Median whole launch was **56.1 → 37.0 s** on 16 pinned CPUs in the pinned Halo image on Modal. Three cold repeats per side passed the kit's inputs, batch digests, cold launches and whole-launch checks. See the [kit report](artifacts/gemma4-26b-a4b-tokenization-cpu16/report.txt).

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The host had an H100; the tokenization row did not use it. The standalone command still needs a fresh-checkout reproduction.

## Platforms used

Modal ran the H100 comparison in the pinned judge image and the CPU-only profiling and iteration.

## What it builds on

Builds on the public `work-opt-gemma` batching implementation (`2969f828`) and Halo's Hugging Face tokenizer and Arrow APIs. Participant attribution is pending. The opt-nemotron and opt-inkling reports motivated a separate native BPE experiment; this candidate does not include it.

## Limits

Applies to raw text with `tokenizer_backend: hf`. Non-fork workers retain the serialized callable path. Chat, VLM and gigatoken are unchanged. No GPU training throughput or other datasets were measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
