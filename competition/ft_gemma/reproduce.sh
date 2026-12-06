#!/usr/bin/env bash
set -euo pipefail

python -m competition.ft_gemma.build_web_data \
  --sources competition/ft_gemma/web-sources.json --output /tmp/halo-ft-gemma-data
python scripts/training/sft.py competition/ft_gemma/policy-sft.yaml
python -m competition.ft_gemma.evaluate \
  --adapter /tmp/halo-ft-gemma-checkpoints/checkpoint-150 \
  --data /tmp/halo-ft-gemma-data/test.jsonl --output /tmp/halo-ft-gemma-scores.json
