#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python competition/ft_hf/data.py /tmp/halo-ft-hf/data
python scripts/training/sft.py competition/ft_hf/lora.yaml
