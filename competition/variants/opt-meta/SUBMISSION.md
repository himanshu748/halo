# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Intended final branch of the public fork: work-opt-meta (publication is not authorized in this update)

## What changed and why

Batches raw-text preparation in halo/data/preprocessed/tokenization.py and halo/data/pipeline/text_rows.py, writing token IDs directly into NumPy/Arrow arrays and omitting rejected rows in the same map. Compatible byte-level BPEs use native tiktoken threads through halo/data/pipeline/fast_bpe.py; other tokenizers use HF's threaded batch encoder. NFC normalization avoids a full Unicode rescan at every Qwen launch. EOS, truncation, packing and token IDs are preserved.

## Result

Implementation head: `ba6000c530bd160bd8fc851987676fd435e1bc2e`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. The implementation matches that head; `final_review` remains false.

No official result block is available for `muse-glimmer-30b-tokenization-cpu16`. Baseline, value, repeats and points are intentionally empty.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The reference row specifies 16 pinned CPUs. `run.gpus: 1` follows the README's explicit CPU-row convention, not an observed GPU count. Hardware label: unresolved: no GPU was measured and the template has no CPU label. Runtime is unknown because this row has no measurement. See `competition/VERIFY.md` for the unresolved public-image dependency issue.

## What it builds on

- OpenAI and Shantanu Jain: tiktoken 0.14.0 CoreBPE (MIT; halo/data/pipeline/TIKTOKEN_LICENSE)
- Halo's existing Hugging Face tokenizer and Apache Arrow APIs

## Limits

Muse Glimmer has no measurement; no performance or correctness result is claimed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
