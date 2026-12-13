"""Generate the training data and launch Halo with a resolved YAML recipe."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from competition.ft_gpt_oss.data import write_bundle

RECIPE = Path(__file__).with_name("sft.yaml")


def write_training_config(data_dir, checkpoint_dir):
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    config["dataset"] = str((data_dir / "train.jsonl").resolve())
    config["output_dir"] = str(checkpoint_dir.resolve())
    target = data_dir / "training-config.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--pool", type=Path, help="teacher_pool_v2.json from teacher_v2.py")
    parser.add_argument("--per-cell", type=int, default=160)
    args = parser.parse_args()
    pool = None if args.pool is None else json.loads(args.pool.read_text(encoding="utf-8"))
    sys.stdout.write(json.dumps(write_bundle(args.data_dir, pool, args.per_cell), sort_keys=True) + "\n")
    sys.stdout.flush()
    recipe = write_training_config(args.data_dir, args.output_dir)
    overrides = [] if args.max_steps is None else [f"--max_steps={args.max_steps}"]
    subprocess.run([sys.executable, "-m", "scripts.training.sft", recipe, *overrides], check=True)


if __name__ == "__main__":
    main()
