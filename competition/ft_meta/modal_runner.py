"""Run each bounded ft-meta stage on one B200 using the competition checkout."""

import json
import os
import re
import subprocess
from pathlib import Path

import modal

from competition.ft_meta.pivot_provenance import load_verified_probe

WORKSPACE = Path("/workspace")
VOLUME_ROOT = Path("/mnt/halo")
RUN = VOLUME_ROOT / "ft-meta-v1"
RECIPE = "competition/ft_meta/glimmer-handoff-lora.yaml"
CANDIDATE_RECIPE = "competition/ft_meta/glimmer-conflict-replay.yaml"
PIVOT_RECIPE = "competition/ft_meta/glimmer-pivot.yaml"
PIVOT = VOLUME_ROOT / "ft-meta-pivot"
app = modal.App("halo-ft-meta-glimmer", tags={"project": "halo-ft-meta"})
volume = modal.Volume.from_name(
    os.environ.get("HALO_FT_META_VOLUME", "halo-ft-meta-artifacts"), create_if_missing=True, version=2
)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(WORKSPACE),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(VOLUME_ROOT / "hf"),
            "HF_DATASETS_CACHE": str(VOLUME_ROOT / "hf/datasets"),
            "TMPDIR": str(VOLUME_ROOT / "tmp"),
            "HALO_DATA_ROOT": str(VOLUME_ROOT),
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        Path(__file__).resolve().parents[2],
        remote_path=str(WORKSPACE),
        ignore=modal.FilePatternMatcher(
            ".git", ".env*", ".venv", "**/__pycache__", ".pytest_cache", ".ruff_cache", "checkpoints"
        ),
    )
RESOURCES = {
    "image": image,
    "gpu": "B200",
    "cpu": 4,
    "memory": 64 * 1024,
    "retries": 0,
    "max_containers": 1,
    "volumes": {str(VOLUME_ROOT): volume},
}


def run_command(*args):
    subprocess.run(args, cwd=WORKSPACE, check=True)


def start_stage(stage, previous=None):
    for directory in (
        RUN,
        Path(os.environ["HF_HOME"]),
        Path(os.environ["HF_DATASETS_CACHE"]),
        Path(os.environ["TMPDIR"]),
    ):
        directory.mkdir(parents=True, exist_ok=True)
    if previous and not (RUN / f"{previous}.ok").exists():
        raise RuntimeError(f"Missing successful {previous} stage")
    marker = RUN / f"{stage}.started"
    with marker.open("x"):
        pass
    volume.commit()


def finish_stage(stage):
    (RUN / f"{stage}.ok").touch()
    volume.commit()
    print(f"FT_META_STAGE_OK {stage}", flush=True)  # noqa: T201


@app.function(image=image, timeout=5 * 60, retries=0, memory=4096, volumes={str(VOLUME_ROOT): volume})
def verify_checkout():
    for path in (RECIPE, "scripts/training/sft.py", "competition/ft_meta/data/manifest.json"):
        if not (WORKSPACE / path).is_file():
            raise FileNotFoundError(WORKSPACE / path)
    run_command("python", "-m", "competition.ft_meta.probe")


@app.function(timeout=15 * 60, **RESOURCES)
def probe():
    start_stage("probe")
    run_command("python", "-m", "competition.ft_meta.data", "--output", str(RUN / "data"))
    run_command("nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv")
    run_command("df", "-h", str(VOLUME_ROOT), "/")
    run_command("python", "-m", "competition.ft_meta.probe")
    run_command(
        "python",
        "scripts/training/sft.py",
        RECIPE,
        f"--output_dir={RUN / 'probe'}",
        "--max_steps=3",
        "--warmup_steps=0",
        "--save_strategy=no",
        "--logging_steps=1",
    )
    finish_stage("probe")


@app.function(timeout=105 * 60, **RESOURCES)
def train():
    start_stage("train", "probe")
    run_command("python", "scripts/training/sft.py", RECIPE)
    if not (RUN / "train/checkpoint-100/adapter_model.safetensors").is_file():
        raise FileNotFoundError("100-step checkpoint has no adapter weights")
    finish_stage("train")


def run_evaluation(stage, report, *options, checkpoint="train/checkpoint-100", previous="train"):
    start_stage(stage, previous)
    run_command(
        "python",
        "-m",
        "competition.ft_meta.evaluate",
        "--model",
        "both",
        "--adapter",
        str(RUN / checkpoint),
        "--output",
        str(RUN / report),
        *options,
    )
    finish_stage(stage)


@app.function(timeout=45 * 60, **RESOURCES)
def evaluate():
    run_evaluation("eval", "paired-eval.json")


@app.function(timeout=19 * 60, **RESOURCES)
def reevaluate():
    run_evaluation("reeval", "paired-reeval.json")


@app.function(timeout=65 * 60, **RESOURCES)
def evaluate_wide(run_id: str = ""):
    if run_id and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id):
        raise ValueError("run_id must be 1–40 lowercase letters, digits, or hyphens, starting with a letter or digit")
    suffix = f"-{run_id}" if run_id else ""
    run_evaluation(
        f"eval-wide{suffix}",
        f"paired-eval-wide{suffix}.json",
        "--handoff-max-new-tokens=1024",
        "--arc-max-new-tokens=1024",
    )


@app.function(timeout=12 * 60, **RESOURCES)
def challenge_baseline():
    run_evaluation(
        "challenge-baseline",
        "challenge-baseline.json",
        "--split=challenge",
        "--handoff-max-new-tokens=1024",
    )


@app.function(timeout=16 * 60, **RESOURCES)
def train_candidate():
    start_stage("train-candidate", "challenge-baseline")
    baseline = json.loads((RUN / "challenge-baseline.json").read_text())["mean"]["base"]
    if baseline["challenge_record_exact_match"] >= 0.90 or baseline["challenge_handoff_completion_rate"] < 0.95:
        raise RuntimeError("Challenge baseline did not qualify: require <90% exact match and >=95% completion")
    run_command("python", "-m", "competition.ft_meta.challenge")
    run_command("python", "scripts/training/sft.py", CANDIDATE_RECIPE)
    if not (RUN / "candidate/checkpoint-108/adapter_model.safetensors").is_file():
        raise FileNotFoundError("Candidate checkpoint has no adapter weights")
    finish_stage("train-candidate")


@app.function(timeout=24 * 60, **RESOURCES)
def evaluate_candidate():
    run_evaluation(
        "eval-candidate",
        "paired-candidate.json",
        "--include-challenge",
        "--handoff-max-new-tokens=1024",
        "--arc-max-new-tokens=1024",
        checkpoint="candidate/checkpoint-108",
        previous="train-candidate",
    )


@app.function(timeout=19 * 60, **RESOURCES)
def pivot_probe(round_number: int = 1):
    split = {1: "probe", 2: "confirm"}[round_number]
    if round_number == 2 and load_verified_probe(PIVOT / "probe.json", "probe", WORKSPACE)["winner"]:
        raise RuntimeError("Confirmation is only for a round-one gate failure")
    marker = f"pivot-{split}"
    start_stage(marker, "pivot-probe" if round_number == 2 else None)
    run_command("python", "-m", "competition.ft_meta.pivot_eval", "--probe", split)
    finish_stage(marker)


def pivot_winner():
    for split in ("probe", "confirm"):
        path = PIVOT / f"{split}.json"
        if path.exists() and (winner := load_verified_probe(path, split, WORKSPACE)["winner"]):
            return winner
    raise RuntimeError("No task passed the frozen probe gate")


def pivot_eval_suffix(run_id):
    if run_id and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id):
        raise ValueError("run_id must be 1–40 lowercase letters, digits, or hyphens, starting with a letter or digit")
    return f"-{run_id}" if run_id else ""


def pivot_trial(trial, previous_run_id):
    if trial not in (1, 2):
        raise ValueError("trial must be 1 or 2")
    if trial == 1:
        if previous_run_id:
            raise ValueError("previous_run_id is only for trial two")
        return "6e-5", None
    suffix = pivot_eval_suffix(previous_run_id)
    previous = json.loads((PIVOT / f"paired-1{suffix}.json").read_text())
    if previous["keep"]:
        raise RuntimeError("The first trial already passed")
    return "1e-4", f"pivot-paired-1{suffix}"


def train_pivot(task, marker, previous, output, lr):
    start_stage(marker, previous)
    run_command("python", "-m", "competition.ft_meta.pivot_data", "--task", task)
    run_command("python", "scripts/training/sft.py", PIVOT_RECIPE, f"--learning_rate={lr}", f"--output_dir={output}")
    if not (output / "checkpoint-120/adapter_model.safetensors").is_file():
        raise FileNotFoundError("Pivot checkpoint has no adapter weights")
    finish_stage(marker)


@app.function(timeout=19 * 60, **RESOURCES)
def pivot_train(trial: int = 1, previous_run_id: str = ""):
    winner = pivot_winner()
    lr, previous = pivot_trial(trial, previous_run_id)
    train_pivot(winner, f"pivot-train-{trial}", previous, PIVOT / f"train-{trial}", lr)


@app.function(timeout=22 * 60, **RESOURCES)
def pivot_paired(trial: int = 1, run_id: str = ""):
    if trial not in (1, 2):
        raise ValueError("trial must be 1 or 2")
    suffix = pivot_eval_suffix(run_id)
    winner = pivot_winner()
    marker = f"pivot-paired-{trial}{suffix}"
    start_stage(marker, f"pivot-train-{trial}")
    run_command(
        "python",
        "-m",
        "competition.ft_meta.pivot_eval",
        "--task",
        winner,
        "--adapter",
        str(PIVOT / f"train-{trial}/checkpoint-120"),
        "--name",
        f"paired-{trial}{suffix}",
        "--split",
        "test" if trial == 1 else "dev",
    )
    finish_stage(marker)


@app.function(timeout=22 * 60, **RESOURCES)
def pivot_followup_probe():
    marker = "pivot-followup-probe-v2"
    start_stage(marker, "pivot-confirm")
    run_command("python", "-m", "competition.ft_meta.pivot_eval", "--probe", "followup")
    finish_stage(marker)


def followup_selection():
    report = load_verified_probe(PIVOT / "followup.json", "confirm", WORKSPACE)
    return report["winner"], report["cap"]


@app.function(timeout=19 * 60, **RESOURCES)
def pivot_followup_train():
    winner, _ = followup_selection()
    train_pivot(winner, "pivot-followup-train", "pivot-followup-probe-v2", PIVOT / "train-followup", "6e-5")


@app.function(timeout=48 * 60, **RESOURCES)
def pivot_followup_paired():
    winner, cap = followup_selection()
    marker = "pivot-followup-paired"
    start_stage(marker, "pivot-followup-train")
    run_command(
        "python",
        "-m",
        "competition.ft_meta.pivot_eval",
        "--task",
        winner,
        "--cap",
        str(cap),
        "--followup",
        "--adapter",
        str(PIVOT / "train-followup/checkpoint-120"),
        "--name",
        "paired-followup",
    )
    finish_stage(marker)
