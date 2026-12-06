---
base_model: openai/gpt-oss-20b
base_model_relation: adapter
library_name: peft
license: apache-2.0
language: [en]
---

# GPT-OSS 20B support-ticket routing adapter

Draft model card for the White Circle Halo Competition, track `ft-gpt-oss`. No trained weights or measured model results are available yet.

The proposed PEFT adapter targets the attention projections of pinned `openai/gpt-oss-20b` revision `6cee5e81ee83917806bbde320786a8fb61efebee`. The Halo SFT recipe uses rank 16, alpha 32, one epoch, and seed 27031. The frozen base is not included.

The intended output is a JSON object with exactly two strings, `queue` and `priority`. Exact agreement on both labels is the primary metric; a separate short general suite checks for regressions. Base and adapter use matched eval seeds 11, 29, and 47.

This synthetic English task does not establish accuracy in a real ticketing workflow. Validate responses against the allowed schema and review any routing decisions before production use.
