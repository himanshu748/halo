"""Run the inventory LoRA and paired evaluation on one bounded Modal worker."""

import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import modal

APP = modal.App("halo-ft-mistral-inventory")
WORKSPACE = Path("/workspace")
SCRATCH = Path("/mnt/halo")
ENTRY = WORKSPACE / "competition" / "ft_mistral"
VOLUME = modal.Volume.from_name("halo-ft-mistral-inventory", create_if_missing=True, version=2)
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(WORKSPACE),
            "HALO_DATA_ROOT": str(SCRATCH),
            "HF_HOME": str(SCRATCH / "hf"),
            "HF_DATASETS_CACHE": str(SCRATCH / "hf" / "datasets"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(Path(__file__).parent, remote_path=str(ENTRY), ignore=["__pycache__"])
)


@APP.function(
    image=IMAGE,
    gpu="H200",
    cpu=4,
    memory=16384,
    volumes={str(SCRATCH): VOLUME},
    timeout=35 * 60,
    startup_timeout=10 * 60,
    max_containers=1,
    retries=0,
)
def train_and_evaluate() -> str:
    run = SCRATCH / uuid4().hex
    run.mkdir()
    if shutil.disk_usage(run).free < 20 * 1024**3:
        raise RuntimeError("Reserve at least 20 GiB of free storage for the Hub model and artifacts.")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True, timeout=10)
    with (run / "data-summary.json").open("w") as report:
        subprocess.run(
            ["python", "-m", "competition.ft_mistral.data", "--output", str(run)],
            cwd=WORKSPACE,
            stdout=report,
            check=True,
            timeout=60,
        )
    output = run / "adapter"
    subprocess.run(
        [
            "python",
            str(WORKSPACE / "scripts" / "training" / "sft.py"),
            str(ENTRY / "sft.yaml"),
        ],
        cwd=run,
        check=True,
        timeout=26 * 60,
    )
    checkpoints = [path.parent for path in output.glob("checkpoint-*/adapter_model.safetensors")]
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one LoRA checkpoint in {output}, found {len(checkpoints)}.")
    (adapter,) = checkpoints
    VOLUME.commit()
    with (run / "eval.jsonl").open("w") as report:
        subprocess.run(
            [
                "python",
                "-m",
                "competition.ft_mistral.evaluate",
                "--adapter",
                str(adapter),
                "--eval-data",
                str(run / "validation.jsonl"),
            ],
            cwd=WORKSPACE,
            stdout=report,
            check=True,
            timeout=8 * 60,
        )
    VOLUME.commit()
    sys.stdout.write((run / "eval.jsonl").read_text())
    return run.name


@APP.local_entrypoint()
def main() -> None:
    run_id = train_and_evaluate.remote()
    sys.stdout.write(f"Saved report and adapter in volume halo-ft-mistral-inventory: /{run_id}\n")
