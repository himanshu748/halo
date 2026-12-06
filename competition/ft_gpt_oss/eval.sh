#!/usr/bin/env bash
set -euo pipefail
data_dir="$(mktemp -d)"
trap 'rm -rf -- "$data_dir"' EXIT
python -m competition.ft_gpt_oss.data --output "$data_dir" >&2
python -m competition.ft_gpt_oss.evaluate --data-dir "$data_dir" "$@"
