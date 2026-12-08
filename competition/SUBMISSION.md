# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-mistral`

## What changed and why

The raw-text map reads Arrow string buffers directly and runs byte-level BPE in C11. It takes the split, vocabulary and merge ranks from the loaded tokenizer. The map builds the encoder with the image's `gcc -O2` inside the tokenization clock, in a temporary directory, with no install or persistent cache. Unsupported configurations and build failures retain the Hugging Face path. Literal added tokens are recognized natively; a row that might match an added token with stripping, normalization or word boundaries goes through Hugging Face.

For bounded local inputs, the preparation tool reads Parquet through a memory map and the tokenizer shares one encoder across threads. It wraps native-owned token buffers in Arrow blocks of up to 1,024 rows and uses one attention-mask buffer for all blocks. The in-memory table needs no Python worker processes or map shards. Short BPE pieces update only the merge ranks next to each new token.

A native state machine handles the recognized split pattern, with an ASCII fast path and Unicode categories queried from the installed Hugging Face Tokenizers engine. Each worker can reuse recent short-piece encodings from a 16,384-entry cache keyed by their bytes. Vocabulary buffer preparation overlaps the temporary compiler run. Prepared dataset export still writes the requested artifact and its metadata.

Eligible local text tokenizers read the BPE model and EOS ID from the tokenizer files. After the native pass, only deferred rows need Hugging Face; other operations can still load it on demand. On the entire pinned sample, the native path deferred no rows and matched Hugging Face token IDs and attention masks.

## Result

On public revision `8839116fbe29899df7ccf0578edefc7766ade91f`, median throughput rose from 4,283,916.6 to 56,520,641.6 text-tokens/s (13.1937×). Median launch-to-exit time fell from 47.0 to 24.5 seconds. Three interleaved measured launches per side followed the discarded warm-ups. Inputs, batch digests, cold launches and whole launches passed the reference kit checks.

[Kit report](artifacts/mistral-small-4-tokenization-cpu16/report.txt) · [Raw result](artifacts/mistral-small-4-tokenization-cpu16/result.json) · [Launch logs](artifacts/mistral-small-4-tokenization-cpu16/launches.tar.gz)

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

Run the command from the base and measured code checkouts. To reproduce the paired comparison from the measured code, use `python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base f872dce7b4711790923f7981f4140d48be60b4d3 --repeats 3`.

## What it builds on

The encoder uses Halo's raw-text pipeline, Apache Arrow and Hugging Face Tokenizers. The team's opt-nemotron and opt-inkling tracks demonstrated in-tree BPE and temporary builds. Opt-inkling also demonstrated the faster C11 build. Opt-nemotron also demonstrated direct Parquet reads and threaded Arrow encoding. Its [`8de5d15` revision](https://github.com/himanshu748/halo/tree/8de5d15477cc5749dfd4d92f8d465f942350871b) provided the design for native-owned Arrow blocks, the shared mask, and the larger piece cache. Opt-gpt-oss `c4e09d9` inspired the lazy tokenizer. Opt-gemma `c32c22f` uses a similar wrapper, but this submission does not use its parser or overlapping load. No encoder source was copied. The team's opt-gemma session supplied the Modal harness.

## Platforms used

Modal ran the paired comparisons and standalone reproduction commands in the unmodified `public.ecr.aws/whitecircle/halo:hopper-1.3.0` judge image. Each sandbox had one H100 80 GB GPU, 16 reserved and capped CPU cores and 32 GiB RAM. The row measures CPU tokenization, not GPU throughput.

Lovable hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## Limits

The native path handles compatible byte-level BPE configurations on raw-text Arrow strings. Indexed, larger and multi-rank inputs retain the coordinated map. The result covers only the pinned CPU tokenization row.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
