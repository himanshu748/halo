# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gpt-oss-20b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: work-opt-gpt-oss

## What changed and why

Raw-text datasets using the HF tokenizer backend now take a batched path in `halo/data/preprocessed/tokenization.py` and `halo/data/pipeline/text_rows.py`. Each map encodes 1,000 documents per call and assembles token IDs directly into NumPy/Arrow arrays. Empty and non-string inputs are omitted during that map, removing the second rejected-row filter. EOS reservation, truncation, packing and the emitted token IDs stay aligned with the row processor, reducing host overhead without changing training rows.

## Result

Provisional headline: **4871681.1 → 8214126.7 text-tokens/s**, gain **1.6861x**. This is not final.

- Repeats: 3 per side; seed: not set for this CPU row.
- Conditions: reference row gpt-oss-20b-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base f872dce7b4711790923f7981f4140d48be60b4d3, gain 1.6861 (+68.61%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 37.7/29.3, 36.6. Seconds the head's median saves in the clock and from launch to exit: whole sample 8.4/8.4. The head's warm-up launch in the clock over its measured median: whole sample 1.05. CPU seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.71/0.65 by process tree, -/- by cgroup.
- whole sample: baseline 4871681.1, value 8214126.7 text-tokens/s.

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

The reference row runs on 16 pinned CPUs; the manifest declares 1 GPU as the kit requires for CPU rows. Hardware label: pending: the CPU-only worker had no GPU. Runtime is not verified for this row.

## What it builds on

Pending participant confirmation. The committed head uses Halo's existing Hugging Face tokenizer and Arrow APIs.

## Limits

Applies only to raw-text datasets with tokenizer_backend: hf. Chat, VLM and gigatoken paths are unchanged. The batched map holds up to 1,000 encoded documents before Arrow assembly, which can increase peak memory. Only the listed CPU reference row was measured; GPU training throughput and other datasets were not tested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
