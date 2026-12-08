# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: Modal, Lovable
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: `work-opt-meta`

## What changed and why

The text bake encodes Arrow string buffers directly with an in-tree C11 BPE encoder. OpenMP workers write the token
IDs and attention masks in parallel. Halo starts native initialization without blocking the input load. The image's
GCC compiles the encoder on demand into the launch's `TMPDIR`, inside the benchmark clock. The build needs no
installs or network access, carries no compiled cache across launches, and commits no binaries.
Compilation and tokenizer initialization both count toward `tokenize_s` and the kit's launch-to-exit check.

The text bake memory-maps local Parquet and reads all columns if the file and decoded data fit the memory budget.
A BLAKE2b fingerprint uses the resolved path, file metadata and Parquet footer, avoiding a second pass over the
decoded table. The fingerprint identifies the in-memory dataset; each cold launch reads and tokenizes the full
sample again without reusing a Hugging Face datasets cache.
The fast paths check the input format, available memory and tokenizer settings, not model or dataset names.
Unsupported tokenizer configurations and compiler failures fall back automatically to Hugging Face.

## Result

On `muse-glimmer-30b-tokenization-cpu16`, the median rose from **3,486,072.5 to 52,765,824.7 tokens/s**
(**15.136×**, **+1413.6%**). The reference kit compared base `f872dce7b4711790923f7981f4140d48be60b4d3` with head
`a6ee511213e7f39bd3194eb8ec3d0c38250eb0c0` in three interleaved repeats per side after discarding one warm-up per side.

| Repeat | Base tokens/s | Head tokens/s | Base tokenization (s) | Head tokenization (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,486,072.5 | 51,111,562.8 | 28.959 | 1.975 |
| 2 | 3,592,037.3 | 52,765,824.7 | 28.105 | 1.913 |
| 3 | 3,454,563.7 | 53,434,229.8 | 29.223 | 1.889 |
| Median | 3,486,072.5 | 52,765,824.7 | 28.959 | 1.913 |

Every launch produced 100,954,325 tokens in the same order. The inputs, batch digests, cold launches and whole-launch
checks passed. Median launch-to-exit time was 54.0 s on base and 29.9 s on head.

- Content SHA-256: `521cdfea2b8fc43c96c9ed0c69183e1e1dce074e732816d5b64642a25f40e9d6`
- Ordered batch SHA-256: `7358369a7f365094cfbf632a3568d96956d71141f1226b3ade31e3ee2ee71391`

## How to reproduce

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

For the full paired three-repeat comparison from the measured checkout:

```bash
SCRATCH=$(mktemp -d)
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-tokenization-cpu16 \
  --base f872dce7b4711790923f7981f4140d48be60b4d3 \
  --repeats 3 \
  --root "$SCRATCH"
python scripts/benchmarks/reference/compare.py report "$SCRATCH/results/muse-glimmer-30b-tokenization-cpu16"
```

## Platforms used

Modal hosted the profiling, CPU test suites and paired benchmark using the unmodified
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` image. The paired job took about eight minutes on a sandbox with
one NVIDIA H100 80GB HBM3, 16 pinned CPUs and 32 GiB RAM. Tokenization ran on the CPUs; the GPU was reserved
because the kit requires one for this row.

Lovable hosts the public writeup, a published Lovable app, for the seven opt-* tracks (https://halo-tokenizer-track-record.lovable.app).

## What it builds on

The Unicode category table comes from Oniguruma; its license is in `halo/data/pipeline/bpe_categories.h`.
The fallback uses Halo's existing Hugging Face and Arrow APIs. Coding agents: Qoder and Devin by Cognition AI.

## Limits

The native encoder applies to raw text with `tokenizer_backend: hf` and supported ByteLevel BPE semantics.
Chat, VLM and gigatoken encoding are unchanged. The direct path keeps token buffers in memory.
The benchmark does not measure packing time or GPU training throughput.

Public writeup: [Halo opt-* tracks: native tokenizers on the judge image](https://halo-tokenizer-track-record.lovable.app).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
