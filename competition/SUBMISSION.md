# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: Modal
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: work-opt-mistral

## What changed and why

The raw-text map reads Arrow string buffers directly and runs byte-level BPE in C++. It takes the split, vocabulary and merge ranks from the loaded tokenizer. The map builds the encoder with the image's `g++` inside the tokenization clock, in a temporary directory, with no install or persistent cache. Unsupported configurations, build failures, added-token matches and Unicode property differences use Hugging Face Tokenizers instead.

On the entire pinned sample, the native path and Hugging Face produced identical token IDs and attention masks.

## Result

Median throughput rose from 4,010,965.2 to 10,301,565.4 text-tokens/s (2.5684×). Median launch-to-exit time fell from 52.7 to 36.3 seconds. Three interleaved measured launches per side followed the discarded warm-ups. Inputs, batch digests, cold launches and whole launches passed the reference kit checks.

[Kit report](artifacts/mistral-small-4-tokenization-cpu16/report.txt) · [Raw result](artifacts/mistral-small-4-tokenization-cpu16/result.json) · [Launch logs](artifacts/mistral-small-4-tokenization-cpu16/launches.tar.gz)

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

Run the command from the base and measured code checkouts. To reproduce the paired comparison from the measured code, use `python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 3`.

## What it builds on

The encoder uses Halo's raw-text pipeline, Apache Arrow, Oniguruma and Hugging Face Tokenizers. It follows the in-tree BPE and temporary-build approach reported by the team's opt-nemotron and opt-inkling tracks; no encoder source was copied. The team's opt-gemma session supplied the Modal harness.

## Platforms used

Modal ran the paired comparisons and standalone reproduction commands in the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image. Each sandbox had one H100 80 GB GPU, 16 reserved and capped CPU cores and 32 GiB RAM. The row measures CPU tokenization, not GPU throughput.

## Limits

The native path handles compatible byte-level BPE configurations on raw-text Arrow strings. The result covers only the pinned CPU tokenization row. Chat, VLM and gigatoken paths are unchanged. The result does not measure GPU training throughput.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
