# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: work-opt-meta

## What changed and why

For supported local ByteLevel BPE tokenizers, the text bake encodes Arrow strings directly with an in-tree C11 encoder and OpenMP. The tokenizer configuration determines whether the native encoder applies. Halo builds the encoder with the image's GCC in temporary scratch while the input loads, within the benchmark clock. The build uses no installs, network calls, or compiled cache across launches.

The bake reads all columns from a memory-mapped local Parquet file directly into Arrow when the file and decoded data fit the memory budget. Unsupported tokenizers and compiler failures fall back to the batched Hugging Face path, which reads each encoding's token IDs once before assembling Arrow output.

## Result

No official result block is available for `muse-glimmer-30b-tokenization-cpu16`. Baseline, value, repeats and points are intentionally empty.

A single smoke run on the stock Hopper 1.3.0 image took 2.150 s in the tokenization clock (46.96 million tokens/s). All 100,954,325 token IDs matched the reference in order, with matching content and batch digests. A paired three-repeat comparison is still pending.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The reference row runs on 16 pinned CPUs; the manifest declares 1 GPU as the kit requires for CPU rows. The smoke ran in the stock Hopper image on an H100 host.

## What it builds on

The Unicode category table is derived from Oniguruma; its license is in `halo/data/pipeline/bpe_categories.h`. The fallback uses Halo's existing Hugging Face and Arrow APIs.

## Limits

The native encoder applies to raw-text datasets with `tokenizer_backend: hf` and supported ByteLevel BPE semantics. Chat, VLM and gigatoken encoding are unchanged. The direct path keeps token buffers in memory. The smoke measures only the listed CPU row, not packing time or GPU training throughput.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
