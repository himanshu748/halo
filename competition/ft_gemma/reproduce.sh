#!/usr/bin/env bash
set -euo pipefail

SOURCES=/tmp/halo-ft-gemma-web-sources-v2.json
curl -fsSL "https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-gemma-ecfr-firecrawl-v2/resolve/0844b9a308ca1c58b26ac262920bd6e9691f1eb3/web-sources-v2.json" -o "$SOURCES"
python -m competition.ft_gemma.build_web_data \
  --sources "$SOURCES" --output /tmp/halo-ft-gemma-data \
  --train-size 3600 --drop-near-held-out
python scripts/training/sft.py competition/ft_gemma/policy-sft.yaml
python -m competition.ft_gemma.evaluate \
  --adapter /tmp/halo-ft-gemma-checkpoints/checkpoint-450 \
  --data /tmp/halo-ft-gemma-data/test.jsonl --output /tmp/halo-ft-gemma-scores.json
