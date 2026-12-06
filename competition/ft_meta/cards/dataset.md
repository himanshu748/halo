---
language:
- en
license: other
license_name: apache-2.0-and-cc-by-sa-4.0
license_link: LICENSE.md
configs:
- config_name: training
  default: true
  data_files:
  - split: train
    path: training/train.jsonl
- config_name: sql
  data_files:
  - split: train
    path: sql/train.jsonl
  - split: validation
    path: sql/dev.jsonl
  - split: probe
    path: sql/probe.jsonl
  - split: confirm
    path: sql/confirm.jsonl
  - split: test
    path: sql/test.jsonl
- config_name: arc
  data_files:
  - split: train
    path: arc/replay.jsonl
  - split: test
    path: arc/regression.jsonl
- config_name: handoff_challenge
  data_files:
  - split: test
    path: handoff/challenge.jsonl
---

# Synthetic SQLite sales reports and ARC replay

Synthetic data draft for the **White Circle Halo Competition**, track
`ft-meta`. The selected SQL task has 768 training, 64 development, 64
probe, 64 confirmation and 96 test rows over a single synthetic sales schema.
It holds out combinations of metric, filter and report type. The scorer
compares the ordered result of a read-only SQLite query to the reference on
four seeded databases. The split manifest freezes row digests. Normalized
exact matches and token-trigram Jaccard similarity are checked across splits.

No production data or model-generated labels were used. The training
mixture includes 192 deterministic replay rows from the ARC-Challenge train
split of [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc), revision
`210d026faf9955653af8916fad021475a3f00453`, by Clark et al. (2018),
licensed CC BY-SA 4.0. Replay IDs and normalized questions are checked against
the full ARC-Challenge test split; the generated replay retains that license.
The separate ARC regression screen uses 32 frozen examples from the test split.

The `training` config is the exact 960-row adapter training file. The
`sql` config includes checker inputs, and the `handoff_challenge` config
reproduces the prior conflict-resolution screen; it was not used to train
or evaluate the SQLite adapter. The generators and frozen digests are in
the [release code](https://github.com/himanshu748/halo/tree/ft-meta/competition/ft_meta).

Synthetic rows are Apache-2.0. The ARC-derived rows, including the
`arc-replay` family in the mixed training file, remain CC BY-SA 4.0.
See the [split-level license and attribution](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-meta-sql-reports/blob/main/LICENSE.md).
