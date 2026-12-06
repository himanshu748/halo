# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Intended final branch of the public fork: work-opt-nemotron (publication is not authorized in this update)

## What changed and why

Batches raw-text preparation in halo/data/preprocessed/tokenization.py and halo/data/pipeline/text_rows.py, writing token IDs directly into NumPy/Arrow arrays and omitting rejected rows in the same map. Compatible byte-level BPEs use native tiktoken threads through halo/data/pipeline/fast_bpe.py; other tokenizers use HF's threaded batch encoder. NFC normalization avoids a full Unicode rescan at every Qwen launch. EOS, truncation, packing and token IDs are preserved.

## Result

Implementation head: `ba6000c530bd160bd8fc851987676fd435e1bc2e`; base: `f872dce7b4711790923f7981f4140d48be60b4d3`. The implementation matches that head; `final_review` remains false.

Provisional headline: **3788869.9 → 3788869.9 text-tokens/s**, gain **1.0000x**. This is not final.

- Repeats: 3 per side; seed: not set for this CPU row.
- Conditions: reference row nemotron-3.5-lightning-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base f872dce7b4711790923f7981f4140d48be60b4d3, gain 1.0000 (+0.00%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (whole sample). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 55.1/49.9, 53.7. Seconds the head's median saves in the clock and from launch to exit: whole sample 3.2/5.2. The head's warm-up launch in the clock over its measured median: whole sample 1.05. CPU seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.72/0.46 by process tree, -/- by cgroup.
- whole sample: baseline 3788869.9, value 4282296.0 text-tokens/s.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The reference row specifies 16 pinned CPUs. `run.gpus: 1` follows the README's explicit CPU-row convention, not an observed GPU count. Hardware label: unresolved: no GPU was measured and the template has no CPU label. Conservative runtime estimate: 10 minute(s), rounding up the full comparison-job duration including checkout, downloads, preparation, all launches and reporting; this overestimates one measure command. This is not a fresh-checkout timing verification on the bare public image. See `competition/VERIFY.md` for the unresolved public-image dependency issue.

## What it builds on

- OpenAI and Shantanu Jain: tiktoken 0.14.0 CoreBPE (MIT; halo/data/pipeline/TIKTOKEN_LICENSE)
- Halo's existing Hugging Face tokenizer and Apache Arrow APIs

## Limits

Applies only to raw-text datasets with tokenizer_backend: hf. Chat, VLM and gigatoken paths are unchanged. The batched map holds up to 1,000 encoded documents before Arrow assembly, which can increase peak memory. Only the listed CPU reference row was measured; GPU training throughput and other datasets were not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
