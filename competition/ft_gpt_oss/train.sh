#!/usr/bin/env bash
set -euo pipefail
package_dir="$(dirname -- "${BASH_SOURCE[0]}")"
data_dir="${1:?usage: train.sh DATA_DIR OUTPUT_DIR [HALO_OVERRIDES...]}"
output_dir="${2:?usage: train.sh DATA_DIR OUTPUT_DIR [HALO_OVERRIDES...]}"
shift 2
python -m competition.ft_gpt_oss.data --output "$data_dir"
python -m scripts.training.sft "$package_dir/sft.yaml" \
    "--dataset=$data_dir/train.jsonl" "--output_dir=$output_dir" "$@"
