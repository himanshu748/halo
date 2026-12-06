---
license: apache-2.0
language: [en]
task_categories: [text-classification]
configs:
  - config_name: routing_train
    data_files:
      - split: train
        path: train.jsonl
  - config_name: routing_eval
    data_files:
      - split: test
        path: test.jsonl
  - config_name: general_regression
    data_files:
      - split: test
        path: regression.jsonl
---

# Structured support-ticket routing

Created for the White Circle Halo Competition, track `ft-gpt-oss`.

The dataset contains synthetic English support tickets with expected `queue` and `priority` labels. It balances five queues and two priority levels and uses no real tickets or personal data.

OpenRouter routed two training-only generation requests to OpenAI GPT-5.4 Nano on Azure ($0.00047775 total). Six reviewed templates from those responses diversify the framing of 305 training tickets. Each template preserves the rule-based site, issue, impact, and context clauses; the routing labels never come from the teacher. The two evaluation splits were not sent to OpenRouter and are byte-identical to their pre-teacher versions.

- `train.jsonl`: 480 labeled tickets rendered as user/assistant messages for Halo SFT.
- `test.jsonl`: 80 labeled tickets with separate issue families, frames, urgency phrases, and context.
- `regression.jsonl`: 12 short general questions, never supplied to SFT.

Each ticket includes an ID, source issue family, template index, ticket text, expected labels, and messages. The generator refuses exact normalized duplicates, shared scenario families, and cross-split ticket trigram Jaccard similarity of 0.75 or higher. This audit ignores the instructions intentionally shared by both splits.

Recreate the full archive from the submission repository with:

```bash
python -m competition.ft_gpt_oss.data --output /tmp/halo-ft-data
```

The small vocabulary and artificial phrasing limit its value as evidence for production support.
