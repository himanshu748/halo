"""Run the competition recipe and paired evaluation in a capped Modal job."""

import os
import shutil
import subprocess
from pathlib import Path

import modal

RUN = Path("/tmp/halo-ft-hf")
OUTPUT = Path("/results/ft-hf")
APP = "halo-competition-ft-hf"
VOLUME = "halo-competition-ft-hf-results"

app = modal.App(APP)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/tmp/halo-ft-hf/hf", "PYTHONDONTWRITEBYTECODE": "1"})
)
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    image = (
        image.add_local_dir(root / "halo", "/workspace/halo")
        .add_local_dir(root / "scripts", "/workspace/scripts")
        .add_local_dir(root / "jinja-templates", "/workspace/jinja-templates")
        .add_local_dir(Path(__file__).parent, "/workspace/competition/ft_hf")
    )


def run_logged(command, name):
    with (
        (OUTPUT / name).open("w", encoding="utf-8") as log,
        subprocess.Popen(
            command,
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)  # noqa: T201
            log.write(line)
            log.flush()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


@app.function(image=image, gpu="H100", timeout=1800, cpu=4, memory=16384, volumes={"/results": volume})
def train_and_eval():
    OUTPUT.mkdir(exist_ok=True)
    try:
        run_logged(["nvidia-smi"], "gpu.txt")
        run_logged(["df", "-h", "/tmp", "/results"], "disk.txt")
        run_logged(["free", "-m"], "memory.txt")
        free_vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        ).splitlines()
        if len(free_vram) != 1 or int(free_vram[0]) < 24000 or shutil.disk_usage("/tmp").free < 12 << 30:
            raise RuntimeError("Training requires one GPU with 24 GB free VRAM and 12 GiB free scratch disk.")
        run_logged(["bash", "competition/ft_hf/train.sh"], "train.log")
        (adapter,) = (RUN / "adapter").glob("checkpoint-*")
        shutil.copytree(adapter, OUTPUT / "adapter", dirs_exist_ok=True)
        shutil.copy2(RUN / "data" / "audit.json", OUTPUT / "audit.json")
        volume.commit()
        run_logged(
            [
                "python",
                "competition/ft_hf/evaluate.py",
                "--adapter",
                str(adapter),
                "--output",
                str(OUTPUT / "eval.json"),
            ],
            "eval.log",
        )
    finally:
        volume.commit()


@app.function(image=image, gpu="H100", timeout=600, cpu=4, memory=16384, volumes={"/results": volume})
def evaluate_only():
    OUTPUT.mkdir(exist_ok=True)
    try:
        run_logged(
            [
                "python",
                "competition/ft_hf/evaluate.py",
                "--adapter",
                "HIMANSHUKUMARJHA/halo-ft-hf-qwen3-06b-invoice-lora",
                "--adapter-revision",
                "ed21edef046448ebe2730b5e1d4cdf87960dbde5",
                "--output",
                str(OUTPUT / "eval-dates.json"),
            ],
            "eval-dates.log",
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    train_and_eval.remote()
