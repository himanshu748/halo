# Historical reproduce-command verification

This document records the older `e0ad1ce6` experiment only. It does not verify `ba6000c5`, and none of its timings supplies a current manifest field. Current results and conservative runtime estimates come exclusively from `deepopt-finish2`; see `competition/DONE.md`. The bare-image dependency issue below remains unresolved.

## Command verified

```bash
HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16 --root "/tmp/halo-reference-$(git rev-parse HEAD)"
```

This exact command was run from fresh, detached checkouts of both commits:

- Base: `f872dce7b4711790923f7981f4140d48be60b4d3`
- Head: `e0ad1ce69b63e9069597db65d8713b6bf1ac3fbd`

The worker had 16 CPUs and no GPU. No GPU job was launched. The image and dependency refresh matched the official measurement kit in `/home/ubuntu/fleet/breadth-kit/kit_run.py`: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with `aiobotocore`, `aiohttp`, and `typing_extensions` upgraded while building the image. The reproduce command itself installs nothing.

The GitHub credential was used only to clone the private repository. `GITHUB_PAT`, `HF_TOKEN`, `WHITECIRCLE_API_KEY`, and `PYTHONPATH` were removed from each measurement environment. The command downloaded only public data, performed no uploads, invoked the script through `python`, and wrote its cache and measurement tree under `/tmp`, outside the checkout.

## Outcome

| Checkout | Exit | Elapsed | Checkout clean afterward |
| --- | ---: | ---: | --- |
| Base | 0 | 95.2 seconds | yes |
| Head | 0 | 81.3 seconds | yes |

Both commands emitted `REFERENCE_RESULT`. The base and head batch digest was identical:

```text
2876d98e55328484cd9777fbfa6d312017c6d5415e7bc39a44509c4afdd28d01
```

Their tokenizer and input-sample digests also matched. Both records reported 16 workers pinned to CPUs 0-15 and `gpu_name: null`. The slower observed command duration rounds up to 2 minutes, which is the verified `run.minutes` value for this row.

This was a one-launch `measure` verification, not a replacement for the official three-repeat comparison. Manifest result values continue to come only from the official `report.txt` result block.

Verification driver and output are outside the Halo repository:

- `/home/ubuntu/fleet/halo-pkg/verify_measure.py`
- `/home/ubuntu/fleet/halo-pkg/verify-measure-kit-image.log`

## Public-image dependency issue

An earlier attempt with the bare `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image failed on both base and head before measurement. Data loading raised `ImportError: cannot import name 'SocketFactoryType' from 'aiohttp'` through the `s3fs`/`aiobotocore` path. Both checkouts remained clean. The log is `/home/ubuntu/fleet/halo-pkg/verify-measure.log`.

The successful verification therefore applies to the official kit's dependency-refreshed image, not the bare public image. This environment discrepancy remains a submission blocker to resolve or confirm with the organizers; it is not evidence of a base/head correctness difference.

## Other rows

Only the Inkling data-processing command above was verified end to end on fresh base and head checkouts. Other manifests leave `run.minutes` empty until their row-specific commands receive the same verification. Their row IDs follow the same base-compatible `compare.py measure` pattern, but that alone is not treated as verification.
