# Submission packaging status

All packages are provisional drafts for head `e0ad1ce69b63e9069597db65d8713b6bf1ac3fbd`. They are not final-reviewed submissions.

## Ready

| Track | Selected reference row | Category | Official result |
| --- | --- | --- | --- |
| `opt-inkling` | `inkling2-small-data-processing-cpu16` | data-processing | included, 3 repeats per side |
| `opt-gpt-oss` | `gpt-oss-20b-tokenization-cpu16` | tokenization | included, 3 repeats per side |
| `opt-mistral` | `mistral-small-4-tokenization-cpu16` | tokenization | included, 3 repeats per side |
| `opt-hf` | `qwen3-4b-tokenization-cpu16` | tokenization | included, 3 repeats per side |
| `opt-gemma` | `gemma4-26b-a4b-tokenization-cpu16` | tokenization | included, 3 repeats per side |
| `opt-nemotron` | `nemotron-3.5-lightning-tokenization-cpu16` | tokenization | included, 3 repeats per side |
| `opt-meta` | `muse-glimmer-30b-tokenization-cpu16` | tokenization | pending; result fields intentionally empty |

The reference `opt-inkling` package is in `competition/submission.yaml` and `competition/SUBMISSION.md`. The other six pairs are under `competition/variants/<track>/`.

`competition/variants/generate.py` reads `tracks.json`, the unchanged `template.yaml`, Halo's `rows.yaml`, and official measurement reports. It selects the completed data-processing or tokenization row with the highest official gain for each track. Reports with a different base or head are rejected for manifest use. Missing measurements leave result fields empty rather than borrowing preview or estimated values.

Official reports and available result JSON files are under `competition/artifacts/<row>/`. Every artifact referenced by a manifest exists, is a regular file, matches the configured head, and is below 10 MB. All manifests preserve the template's keys and value types, use quoted `extra` strings, retain `result.seed: null`, and keep `final_review: false`. The acknowledgment text is unchanged.

The Inkling reproduce command passed fresh-checkout verification on both base and head with matching batch digests and no repository changes. See `competition/VERIFY.md` for the command, environment, timings, and the bare-image dependency issue.

To sync newly finished measurements and regenerate every package from the Halo repository root:

```bash
python3 competition/variants/generate.py --measurements /home/ubuntu/fleet/breadth-kit
```

Update `competition/variants/tracks.json` first if the head, branch mapping, hardware, verified runtime, reuse credits, or agent list changes.

## Blocked before final submission

- Muse data processing was still running and Muse tokenization was still queued when this package was generated. `opt-meta` cannot be completed until an official three-repeat report exists; the generator may select either Muse category once both are available.
- `run.hardware` is empty in every manifest. The CPU-only workers recorded `gpu_name: null`, so none of the allowed GPU labels can be inferred honestly. Fill this only from the actual rerun hardware.
- Only Inkling data processing has a verified `run.minutes` value. The other rows retain `null` pending fresh base/head verification of their exact commands.
- The bare public Halo image has an `aiohttp`/`aiobotocore` dependency failure. Verification succeeded only with the official measurement kit's dependency-refreshed image. Resolve or confirm the final rerun environment with the organizers.
- `builds_on` is empty and the agent list contains only Qoder with model `not disclosed`. The participant must confirm third-party reuse credits and the complete coding-agent/model list.
- The final public writeup is not yet supplied. Any desired trajectory archive and partner-track disclosures also remain unprovided.
- A deeper optimization worker may replace the head or improve results. Regenerate all packages from the final reports and final head before submission; do not carry these provisional numbers forward automatically.
- The public-fork branches, final publication, and final review remain for the orchestrator and participant. Nothing has been committed or pushed by this packaging task, and no `final_review: true` was written.

The FastBPE/tiktoken commits `60389c18` and `ba6000c5` are later than the measured `e0ad1ce` head and are not described or credited by these packages. Public draft branches must therefore be built from `e0ad1ce` plus the packaging change, not from the later `work` tip, until fresh measurements and descriptions cover those commits.
