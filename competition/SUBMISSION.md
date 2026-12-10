# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Best-use tracks: `modal`
- Team lead: @himanshu748
- Branch of the public fork that holds the final code: [`ft-meta`](https://github.com/himanshu748/halo/tree/ft-meta)
- Artifacts: [adapter](https://huggingface.co/HIMANSHUKUMARJHA/halo-ft-meta-glimmer-sql), [dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-meta-sql-reports), [writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-meta-sql-writeup)

## What changed and why

We trained a Halo LoRA adapter to turn sales-report requests into read-only
SQLite queries. The scorer compares ordered query results with references
on four deterministic databases. Training pairs synthetic SQL with licensed
ARC-Challenge replay; the SQL test holds out reporting combinations.

## Result

The [screening follow-up](ft_meta/pivot-followup.json) selected SQL: five-task
scheduling did not meet the completion gate at either cap, while the base got
84.375% on the separate SQL confirmation slice with 100% completion.

On [96 untouched SQL test rows](ft_meta/pivot-paired-followup.json), both models
completed every row with low reasoning effort and a cap of 4,096 new tokens.
The 32-item ARC screen used a 1,024-token cap.

| Generation seed | SQL execution accuracy, base → adapter | ARC accuracy, base → adapter |
| --- | ---: | ---: |
| 17 | 50.00% → 100% | 96.875% → 96.875% |
| 29 | 52.08% → 100% | 96.875% → 96.875% |
| 43 | 54.17% → 100% | 96.875% → 93.75% |
| Mean | 52.08% → 100% | 96.875% → 95.833% |

The adapter passed the preset keep-gate. This measures adaptation to one
synthetic schema and its conventions, not general SQL. In particular, the
net-units prompts do not specify the literal database status for a return.
The base used `'return'` throughout that family; substituting the fixture's
`'returned'` in saved queries made every answer in that family pass.
Across the other two families, the unmodified paired scores were 150/192 for
the base and 192/192 for the adapter. The seeds repeat the same
test rows, and the small ARC screen does not establish general parity.
The [earlier handoff work](ft_meta/PIVOT.md) is archived as a negative result.

## Reproduce

From the root of either the declared base checkout or the submission checkout
in the public Halo Blackwell image, run the manifest's `run.command` on one
B200. It stages the pinned public harness, generates the frozen training mix,
and trains with seed 42 using the current checkout's Halo trainer. It then
scores the pinned base and the published adapter
`HIMANSHUKUMARJHA/halo-ft-meta-glimmer-sql` on identical inputs and prints
both means. This measures the published adapter, not the newly trained one.
The training and evaluation stages are also available separately as
`finetune.command` and `finetune.eval_command`. Outputs go under
`/tmp/halo-ft-meta-pivot`; the checkout is not modified.
The previous fresh-checkout B200 run (`blackwell-1.3.0`) used the same recipe
and evaluator directly from the submission tree: training took 14.85 minutes
and the paired test took 16.58 minutes, reproducing 0.5208 → 1.0000 SQL
accuracy and 0.9688 → 0.9583 ARC-Challenge accuracy (`keep: true`).

## What it builds on

[Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
and [AllenAI ARC](https://huggingface.co/datasets/allenai/ai2_arc).

Clean base-checkout verification on one B200: **7.46 min** for token-free training from an empty cache; **7.90 min** for paired evaluation with the base cached after training. The paired evaluation reproduced the headline and ARC results. See [rerun evidence](ft_meta/cold-judge-rerun.json).

The combined command ran in **15.45 minutes** from the exact base checkout and an empty Hugging Face cache. It printed the paired SQL and ARC means unchanged. See [combined rerun evidence](ft_meta/cold-combined-judge-rerun.json).

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | One B200 for the executable-task probes, the 120-step Halo LoRA SFT training for the selected SQL task, and the paired base-versus-adapter evaluations. |
| HuggingFace | Hosted the public dataset, adapter, and this writeup. |

## Limits

The evaluation covers one synthetic sales schema and held-out combinations of known reporting operations,
not unseen schemas or real databases. The generation seeds repeat the same test rows, and the 32-item ARC
screen is not a general-capability result. The net-units prompts do not pin the literal database status for
a return, so one family turns on a schema convention.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
