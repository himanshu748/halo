# Executable-task pivot protocol

The original handoff adapter is a negative result on the
[wide-cap baseline](paired-eval-wide.json) and
[conflict challenge](challenge-baseline.json): modest average lift on the
original handoffs, worse transfer on explicit conflicts, and a small ARC drop.

Probe these deterministic synthetic tasks, in increasing order of expected
generation cost, in one B200 container:

- **Tool calls:** compile reservation requests into a fixed JSON API schema;
  verify exact argument semantics, including optional keys, quantity
  corrections, exclusions, routing, holds, and split shipments.
- **SQL:** synthesize a read-only SQLite report over stores, products, and sales;
  compare ordered result rows on four independent database fixtures, accepting
  equivalent queries rather than requiring a reference string.
- **Scheduling:** schedule six maintenance jobs on two lanes under start
  windows and prerequisites. Verify feasibility then optimal makespan and
  weighted delay. Accept ties on both objectives.

`pivot_data.py` composes three axes of rules per task and holds entire
combinations out of training. `pivot-freeze.json` hashes 768 train, 64
development, 64 probe, 64 confirmation, and 96 final-test rows per task.
Preparation enforces disjoint family IDs, normalized prompts, and cross-split
trigram similarity below the existing handoff threshold. Generated datasets
live outside the checkout. Training uses the winning task plus 192 rows of
CC BY-SA 4.0 [ARC-Challenge training replay](challenge_data/README.md),
filtered against the full ARC-Challenge test split at its pinned revision.

The original SQLite fixtures could only represent four distinct stores per
region, making some gold outputs empty on every database. The corrected
checker uses a dense fixture with twelve stores per region alongside three
sparse fixtures and requires a nonempty reference on at least one. We
re-froze the unmeasured SQL train and confirmation splits to avoid inherently
empty net-unit threshold prompts. The probe, development, and final-test SQL
prompts and digests stayed unchanged. Existing probe generations are rescored
with the corrected checker before any selection decision.
Probe reports record a scorer-source hash and task-specific frozen prompt
hashes. Modal refuses stale reports; `pivot_eval --rescore-probe REPORT RAW DESTINATION`
refreshes scores only when the prompt hashes match. For an unstamped report,
pass its original split manifest via `--source-freeze`.

## Decisions before measurement

- Use 1,024 new tokens, Glimmer's lowest supported reasoning effort, temperature
  0.3, top-p 0.95, and batch size 8 for the first probe and the ARC screen. Save raw
  completions. First probe uses seed 17. A task qualifies only at **<60% accuracy
  and at least 95% end-of-turn completion**. If more than one qualifies, prefer
  SQL, then scheduling, then tool calls; SQL has practical utility and
  learned code primitives that can transfer across report combinations.
- If no candidate qualifies, run the same gate once on the independent frozen
  confirmation slice at seed 29. No automatic retries. If neither round
  qualifies, do not train. Cap each probe at 350 seconds of generation and
  scoring and each shared container at 19 minutes, or about $0.87/task with the
  overhead distributed at the observed B200 rate.
  SQL hit the first probe's wall-clock cap at batch size 8; before running
  the independent confirmation slice, increase task batch size to 32 for
  that slice and the later paired evaluation. The time and token caps, prompts,
  and decoding policy stay fixed, and paired task variants use the same batch size.
- Retrain from the pinned base with seed 42, 120 Halo LoRA steps, and replay.
  Use seeds 17, 29, and 43 for a matched base/adapter comparison on the same
  frozen rows and the original 32 ARC test questions. Keep a candidate only
  if base is <60%, adapter is at least 70%, the absolute gain is at least
  20 points, both task completion rates are at least 95%, and adapter ARC
  trails base by at most 1/32 (3.125 points). This is a practical regression
  tolerance, not a statistical equivalence claim.
- If the first candidate fails, run the second, predeclared learning rate
  (1e-4 instead of 6e-5), scored on the independent, previously untouched
  development split as a secondary holdout. Do not retune a recipe using the
  first holdout. Report both attempts and both ARC outcomes. Reject the
  candidate if this second check also fails. Training and paired scoring have
  respective 19-minute and 22-minute timeouts, zero retries, and use one B200.
  For a named first evaluation (`pivot_paired --run-id example`), point trial
  two at that run with `pivot_train --trial 2 --previous-run-id example`;
  it checks that run's report and success marker.

The worst-case GPU timeout sum is 120 minutes across both probes and attempts;
at about $8.20/hour that is $16.40 incremental, or $22.22 including prior work,
before incidental storage and CPU overhead. Check measured spend before each
launch and stop if the next projected run would exceed the $25 total cap.

## Outcome

### Follow-up decision (fixed before launch)

Use a smaller five-task instance with the same two-lane objective and checker.
Canonicalize lane labels before splitting template families. The initial
five-task probe was stopped after finding split leakage; its uncorrected
outputs are excluded. In a single B200 container with a 22-minute timeout
and no retries, probe 64 refrozen confirmation rows per case:
five-task scheduling at 1,024 and 4,096 new tokens on the same rows, and SQL
at 4,096 on the previous SQL confirmation slice. Use seed 29, low effort,
and batch size 32.

Select scheduling at the smallest cap with accuracy below 60% and at least
95% end-of-turn completion. Otherwise select SQL at 4,096, regardless of
its probe accuracy. Train once with the same 120-step seed-42 SFT recipe and
192 ARC-Challenge train replay rows. Compare with base on the untouched test
split at the selected cap and seeds 17, 29, and 43; ARC stays at 1,024.
Keep SQL only for a gain of at least 8 percentage points. For scheduling,
retain the original headroom, accuracy and gain thresholds. Both require
at least 95% task completion per model and at most 1/32 mean ARC accuracy
drop. If the test fails, do not promote the adapter.

```bash
modal run competition/ft_meta/modal_runner.py::pivot_followup_probe
modal run competition/ft_meta/modal_runner.py::pivot_followup_train
modal run competition/ft_meta/modal_runner.py::pivot_followup_paired
```

The corrected [batched probe](pivot-followup.json) measured the following base
results on 64 rows per case:

| Task | New-token cap | Accuracy | Completion |
| --- | ---: | ---: | ---: |
| Five-task scheduling | 1,024 | 0/64 | 0/64 |
| Five-task scheduling | 4,096 | 33/64 | 59/64 |
| Executable SQLite reports | 4,096 | 54/64 | 64/64 |

Scheduling was below 60% at both caps, but neither cap met the completion
gate. The 4,096-token SQL probe produced ten wrong answers despite all rows
reaching end-of-turn. The precommitted fallback selected SQL at 4,096.

The [paired evaluation](pivot-paired-followup.json) passed the keep-gate:
52.08% → 100% mean SQL execution accuracy and 96.875% → 95.833% mean
ARC accuracy. The probe and paired test have different held-out families.
The main result includes a schema-convention effect: in the net-units
family, changing only `'return'` to `'returned'` in saved base queries
turns 0/96 scored answers into 96/96 (32 rows across three seeds). The
prompt did not specify that literal. This CPU diagnostic is not a rerun.
Across the other two families the unmodified scores were 150/192 for
base and 192/192 for the adapter.
The [adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-ft-meta-glimmer-sql)
and [datasets](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-meta-sql-reports)
are available on Hugging Face. The reports linked above contain the published
aggregates; the original raw outputs were retained for offline rescoring.
The aggregate hashes identify the measured source at `9e798de7`. The loader
recognizes that historical source hash only when the current scorer AST
and frozen split digests still match; later formatting changes do not
invalidate the selection.

### Initial screening

The [first probe](pivot-probe.json) scored 64/64 for tool calls. SQL and
scheduling reached their wall-clock limits and have no complete first-round
scores to rescore. The [independent confirmation](pivot-confirm.json) scored
64/64 for tool calls and 55/64 for SQL; 60 SQL rows reached end-of-turn.
Scheduling scored 0/64, and none reached end-of-turn. Neither round selected
a winner. No candidate training or paired ARC evaluation was launched in
the initial screening.

For the historical handoff comparison, reproduce the wide-cap run from its
existing checkpoint with
`modal run competition/ft_meta/modal_runner.py::evaluate_wide --run-id reproduce-01`.
Choose a fresh run ID; the marker makes each ID once-only and automatic retries
remain off. Set `HALO_FT_META_VOLUME` to select an existing run volume.
Historical handoff splits are generated from the recorded seed and checked
against the committed manifest; the raw generated rows are not in the branch.
