# Submission packaging status

These are provisional drafts for implementation head `ba6000c530bd160bd8fc851987676fd435e1bc2e`, measured against `f872dce7b4711790923f7981f4140d48be60b4d3`. All manifests keep `final_review: false`.

## Measurement source and categories

Every result comes from the single official run recorded in `/home/ubuntu/fleet/deepopt-finish2/RESULT.md`. Its twelve reports and result JSON files replace the older artifacts under `competition/artifacts/`. No result from an older head is used.

| Track | Category retained from existing branch | Official gain |
| --- | --- | ---: |
| opt-inkling | data-processing | 1.9969x |
| opt-gpt-oss | tokenization | 1.9306x |
| opt-gemma | tokenization | 1.4569x |
| opt-mistral | tokenization | 1.1918x |
| opt-hf | tokenization | 1.5951x |
| opt-nemotron | tokenization | 1.0000x |
| opt-meta | tokenization | no measurement; result stays empty |

Categories are preserved rather than reselected by maximum gain. Nemotron's headline is deliberately noise-adjusted to 1.0000x; its observed point value remains in the unchanged official block. Gemma, Mistral and Nemotron have lower gains than in the old run. Whether to enter those tracks is the participant's decision; Nemotron tokenization shows no scored improvement.

## Reproduction and generation

Each branch's active submission pair names its own track. The six non-Inkling templates also remain under `competition/variants/<track>/`. `tracks.json` pins the measured head and each declared category. The generator preserves the official result block verbatim, inserting only the template's `seed: null`.

```bash
python3 competition/variants/generate.py --measurements /home/ubuntu/fleet/deepopt-finish2
```

Run this on `work`: the generator writes the Inkling pair to `competition/` and the other pairs to their variant directories. A track branch selects its matching variant pair afterward.

`run.gpus: 1` follows the README's explicit convention for CPU data-processing and tokenization rows; it does not claim a GPU was used. No seed was set. Runtime estimates round up each complete comparison job's duration from this run's `status.jsonl`, including checkout, downloads, preparation, all launches and reporting. They conservatively overestimate one `measure` command, not a verified empty-cache command on the bare public image.

The implementation tree outside `competition/` must match the measured head exactly. The unmeasured `629d9a18` change on `work` is reversed without rewriting history; older track branches merge the corrected `work` history, including `ba6000c5`. The native tiktoken dependency is credited in the manifests.

## Unresolved before final submission

- `run.hardware` remains empty. The worker allocated no GPU; the README asks for the machine's GPU and the template permits only GPU labels. There is no documented CPU-only label, so none is invented.
- Muse Glimmer has no measurement. Its result, artifacts and runtime remain empty.
- The measurement image upgraded `aiobotocore`, `aiohttp` and `typing_extensions`. The bare public image's known dependency issue remains unresolved. `competition/VERIFY.md` is historical evidence for the old head only, not verification of this head or a source for its runtime estimates.
- The completeness of third-party reuse credits and the coding-agent list still needs participant review.
- The final writeup, any trajectory archive, public publication and final review remain the participant's decisions. This update does not authorize any public push.
