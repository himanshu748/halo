---
license: apache-2.0
language: [en]
task_categories: [text-classification]
---

# Structured support-ticket routing

Draft dataset card for the White Circle Halo Competition, track `ft-gpt-oss`.

The dataset contains synthetic English support tickets with expected `queue` and `priority` labels. The generator balances five queues and two priority levels. It uses no real tickets, personal data, external APIs, or language-model generations.

- `train.jsonl`: 480 labeled tickets rendered as user/assistant messages for Halo SFT.
- `test.jsonl`: 80 labeled tickets with separate issue families, frames, urgency phrases, and context.
- `regression.jsonl`: 12 short general questions, never supplied to SFT.

Each ticket includes an ID, source issue family, template index, ticket text, expected labels, and messages. The generator refuses exact normalized duplicates, shared scenario families, and cross-split ticket trigram Jaccard similarity of 0.75 or higher. This audit ignores the instructions intentionally shared by both splits.

Recreate the full archive from the submission repository with:

```bash
python -m competition.ft_gpt_oss.data --output /tmp/halo-ft-data
```

The small vocabulary and artificial phrasing limit its value as evidence for production support.
