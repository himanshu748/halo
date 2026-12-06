"""Launch bounded one-GPU Halo jobs; no publishing or detached jobs."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP = modal.App("halo-ft-gemma-policy")
SOURCE = Path(__file__).resolve().parent
ENTRY = Path("/entry")
RECIPE = ENTRY / "competition/ft_gemma/policy-sft.yaml"
DATA = Path("/tmp/halo-ft-gemma-data")
CHECKPOINTS = Path("/tmp/halo-ft-gemma-checkpoints")
RESULTS = Path("/results")
VOLUME = modal.Volume.from_name("halo-ft-gemma-policy-v1", create_if_missing=True, version=2)
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/results/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(SOURCE, remote_path=str(RECIPE.parent), ignore=["__pycache__", "*.log"])
)
JOB = {
    "image": IMAGE, "gpu": "H100", "cpu": 4, "memory": 24576, "volumes": {str(RESULTS): VOLUME},
    "retries": 0, "max_containers": 1, "startup_timeout": 600,
}


def prepare_data():
    subprocess.run([
        sys.executable, "-m", "competition.ft_gemma.build_web_data", "--sources", str(RECIPE.parent / "web-sources.json"),
        "--output", str(DATA),
    ], cwd=ENTRY, check=True)


def train(overrides=(), log=None):
    started = time.monotonic()
    command = [sys.executable, "scripts/training/sft.py", str(RECIPE), *overrides]
    if log is None:
        subprocess.run(command, cwd="/workspace", check=True)
    else:
        with log.open("w") as stream, subprocess.Popen(
            command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            for line in process.stdout:
                stream.write(line)
                sys.stdout.write(line)
                sys.stdout.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    return time.monotonic() - started


@APP.function(**JOB, timeout=720)
def smoke():
    prepare_data()
    seconds = train(("--max_steps=1", "--save_strategy=no", "--warmup_steps=0"))
    sys.stdout.write(f"Smoke seconds: {seconds:.1f}\n")
    VOLUME.commit()


@APP.function(**JOB, timeout=2700)
def fit():
    prepare_data()
    seconds = train(log=RESULTS / "training.log")
    shutil.copytree(CHECKPOINTS / "checkpoint-150", RESULTS / "adapter")
    (RESULTS / "train-seconds.txt").write_text(f"{seconds:.3f}\n")
    VOLUME.commit()
    sys.stdout.write(f"Training seconds: {seconds:.1f}\n")


@APP.function(**JOB, timeout=1200)
def evaluate():
    prepare_data()
    subprocess.run([
        sys.executable, "-m", "competition.ft_gemma.evaluate", "--adapter", str(RESULTS / "adapter"),
        "--data", str(DATA / "test.jsonl"), "--output", str(RESULTS / "scores.json"),
    ], cwd=ENTRY, check=True)
    VOLUME.commit()


@APP.local_entrypoint()
def main(phase: str):
    jobs = {"smoke": smoke, "train": fit, "eval": evaluate}
    if phase not in jobs:
        raise ValueError(f"Choose one of {', '.join(jobs)}")
    jobs[phase].remote()
