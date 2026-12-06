---
base_model: meta-models/Muse-Glimmer-30B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
datasets:
- HIMANSHUKUMARJHA/halo-ft-meta-sql-reports
---

# Muse Glimmer 30B — executable SQLite reports

LoRA adapter draft for the **White Circle Halo Competition**, track `ft-meta`.
Load over Meta's Apache-2.0 base at revision
`1297fd7dfeac4598948a5d15886968435c81c2b7`.

Trained with Halo (https://github.com/whitecircle/halo). The adapter is
Apache-2.0, following the base model license. The bundled chat template is
the template used in training and evaluation; load the tokenizer from the
pinned base model and set its chat template to that file.

The adapter translates synthetic sales-report requests into SQLite queries.
Halo SFT used seed 42 and ARC-Challenge training replay. On 96 held-out SQL
rows, mean execution accuracy across three generation seeds was 52.08%
for base and 100% for the adapter, at low reasoning effort and 4,096 new
tokens. Both finished every row. Mean ARC-Challenge accuracy on 32 fixed
questions fell from 96.875% to 95.833% at a 1,024-token cap. The adapter
passed the precommitted retention gate.

These scores cover one synthetic schema and its reporting conventions, not
unseen schemas or production data. In particular, the adapter learns the
database's return-status convention, which the net-units prompt does not
spell out. Do not use this benchmark as a reason to run model output directly
against production databases.

[Training and evaluation data](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-meta-sql-reports)
includes a separately attributed CC BY-SA 4.0 portion from Clark et al.'s
ARC-Challenge training split. See the
[release code](https://github.com/himanshu748/halo/tree/ft-meta/competition/ft_meta)
and [writeup](https://huggingface.co/spaces/HIMANSHUKUMARJHA/halo-ft-meta-sql-writeup)
for the exact recipe and evaluation commands.
