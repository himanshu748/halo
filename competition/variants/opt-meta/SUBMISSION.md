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

Raw-text datasets using the HF tokenizer backend now take a batched path in `halo/data/preprocessed/tokenization.py` and `halo/data/pipeline/text_rows.py`. Each map encodes 1,000 documents per call and assembles token IDs directly into NumPy/Arrow arrays. Empty and non-string inputs are omitted during that map, removing the second rejected-row filter. EOS reservation, truncation, packing and the emitted token IDs stay aligned with the row processor, reducing host overhead without changing training rows.

## Result

No official result block is available for `muse-glimmer-30b-tokenization-cpu16`. Baseline, value, repeats and points are intentionally empty.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The reference row runs on 16 pinned CPUs; the manifest declares 1 GPU as the kit requires for CPU rows. Hardware label: pending: the CPU-only worker had no GPU. Runtime is not verified for this row.

## What it builds on

Pending participant confirmation. The committed head uses Halo's existing Hugging Face tokenizer and Arrow APIs.

## Limits

Applies only to raw-text datasets with tokenizer_backend: hf. Chat, VLM and gigatoken paths are unchanged. The batched map holds up to 1,000 encoded documents before Arrow assembly, which can increase peak memory. Only the listed CPU reference row was measured; GPU training throughput and other datasets were not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
