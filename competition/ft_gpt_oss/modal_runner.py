"""Run the H100 smoke, training, and paired evaluation in separate capped stages."""

import re
import subprocess
import sys
from pathlib import Path

import modal

PACKAGE = "competition.ft_gpt_oss"
ROOT = Path("/mnt/halo-ft")
WORKSPACE = "/workspace"
SMOKE_SECONDS, TRAIN_SECONDS, EVAL_SECONDS = 20 * 60, 75 * 60, 55 * 60
REGRESSION_SECONDS = 15 * 60

app = modal.App("halo-ft-gpt-oss")
volume = modal.Volume.from_name("halo-ft-gpt-oss", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": f"/submission:{WORKSPACE}",
            "HALO_DATA_ROOT": str(ROOT),
            "HF_HOME": str(ROOT / "hf"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(Path(__file__).parent, remote_path="/submission/competition/ft_gpt_oss", ignore=["__pycache__"])
)
RESOURCES = {"image": image, "gpu": "H100", "cpu": 8, "memory": 98304, "volumes": {str(ROOT): volume}, "retries": 0}


def _run(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], cwd=WORKSPACE, check=True)


def _checkpoint(stage_dir):
    paths = sorted(stage_dir.glob("checkpoints/checkpoint-*/adapter_config.json"))
    if len(paths) != 1 or not (paths[0].parent / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Expected exactly one complete adapter checkpoint in {stage_dir}")
    return paths[0].parent


def _train(run_dir, *, smoke):
    stage_dir = run_dir / ("smoke" if smoke else "train")
    stage_dir.mkdir(parents=True)
    data_dir = run_dir / "data"
    overrides = ("--max-steps", 2) if smoke else ()
    _run(f"{PACKAGE}.train", "--data-dir", data_dir, "--output-dir", stage_dir / "checkpoints", *overrides)
    checkpoint = _checkpoint(stage_dir)
    if smoke:
        _run(
            f"{PACKAGE}.evaluate",
            "--data-dir",
            data_dir,
            "--adapter",
            checkpoint,
            "--paired",
            "--seeds",
            11,
            "--limit",
            2,
            "--max-new-tokens",
            32,
            "--output",
            stage_dir / "smoke.json",
        )
    volume.commit()
    return str(checkpoint)


@app.function(**RESOURCES, timeout=SMOKE_SECONDS)
def smoke_job(run_id):
    return _train(ROOT / run_id, smoke=True)


@app.function(**RESOURCES, timeout=TRAIN_SECONDS)
def train_job(run_id):
    run_dir = ROOT / run_id
    if not (run_dir / "smoke/smoke.json").is_file():
        raise RuntimeError("Complete the smoke stage before training")
    return _train(run_dir, smoke=False)


@app.function(**RESOURCES, timeout=EVAL_SECONDS)
def eval_job(run_id):
    run_dir = ROOT / run_id
    output = run_dir / "evaluation.json"
    if output.exists():
        raise FileExistsError(output)
    _run(
        f"{PACKAGE}.evaluate",
        "--data-dir",
        run_dir / "data",
        "--adapter",
        _checkpoint(run_dir / "train"),
        "--paired",
        "--output",
        output,
    )
    volume.commit()
    return output.read_text(encoding="utf-8")


@app.function(**RESOURCES, timeout=REGRESSION_SECONDS)
def regression_job(run_id):
    run_dir = ROOT / run_id
    stage_dir = run_dir / "fresh-regression"
    stage_dir.mkdir()
    data_dir = stage_dir / "data"
    output = stage_dir / "evaluation.json"
    _run(f"{PACKAGE}.data", "--output", data_dir)
    _run(
        f"{PACKAGE}.evaluate",
        "--data-dir",
        data_dir,
        "--adapter",
        _checkpoint(run_dir / "train"),
        "--paired",
        "--split",
        "regression",
        "--output",
        output,
    )
    volume.commit()
    return str(output)


@app.local_entrypoint()
def main(run_id: str, stage: str):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("run_id must be a single alphanumeric, underscore, or hyphen path segment")
    jobs = {"smoke": smoke_job, "train": train_job, "eval": eval_job, "regression": regression_job}
    if stage not in jobs:
        raise ValueError("stage must be smoke, train, eval, or regression")
    sys.stdout.write(jobs[stage].remote(run_id) + "\n")
