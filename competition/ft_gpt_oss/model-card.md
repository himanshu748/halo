---
base_model: openai/gpt-oss-20b
base_model_relation: adapter
library_name: peft
license: apache-2.0
language: [en]
datasets: [HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing]
---

# GPT-OSS 20B support-ticket routing adapter

Trained for the White Circle Halo Competition, track `ft-gpt-oss`.

The PEFT adapter targets the attention projections of `openai/gpt-oss-20b` revision `6cee5e81ee83917806bbde320786a8fb61efebee`. The Halo SFT recipe uses rank 16, alpha 32, one epoch, and seed 27031. The frozen base is not included.

The intended output is a JSON object with exactly two strings, `queue` and `priority`. Exact agreement on both labels is the primary metric; a separate 12-item general suite checks for regressions. Base and adapter use matched eval seeds 11, 29, and 47. Accuracy is the mean ± sample standard deviation across seeds.

| Dataset | Base | Adapter |
|---|---:|---:|
| Held-out routing (80 tickets) | 75.42% ± 5.64 pp | 85.83% ± 1.91 pp |
| General regression (12 prompts; automated) | 91.67% ± 0.00 pp | 97.22% ± 4.81 pp |

We rescored the saved responses without another GPU run. The general scorer accepts concise number words and matching units for count questions. On manual inspection, all saved general responses were correct in both arms; the automated gap reflects response format, not an observed capability gain. Routing scores were unchanged.

The [dataset](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing) includes source and teacher provenance. The [submission branch](https://github.com/himanshu748/halo/tree/work-ft-gpt-oss/competition/ft_gpt_oss) contains the exact Halo recipe, evaluation code, and per-item predictions.

```bash
bash competition/ft_gpt_oss/eval.sh --adapter HIMANSHUKUMARJHA/halo-gpt-oss-ticket-routing --paired
```

This synthetic English task does not establish accuracy in a real ticketing workflow. Validate responses against the allowed schema and review any routing decisions before production use.
