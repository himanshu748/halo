"""Modal 1x B200 runner for Halo ft-nemotron training, 3-seed vLLM evaluation, and HF upload.

Uses the official Halo Blackwell image (public.ecr.aws/whitecircle/halo:blackwell-1.3.0) and
persistent Modal volume `halo-ft-nemotron` so model weights, datasets, checkpoints, and eval
reports stay cached across runs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import modal


APP_NAME = "halo-ft-nemotron"
VOLUME_NAME = "halo-ft-nemotron"
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REMOTE_WORK = "/mnt/halo/ft_nemotron"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _upload_files_to_vol(files: dict[str, bytes]) -> None:
    for rel, content in files.items():
        dst = Path(REMOTE_WORK) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)


@app.function(
    image=halo_image,
    gpu="B200:1",
    timeout=3600,
    volumes={"/mnt/halo": vol},
)
def run_eval_remote(
    model_path: str,
    files: dict[str, bytes],
    output_name: str,
    seeds: list[int],
    limit: int = 0,
) -> dict:
    vol.reload()
    _upload_files_to_vol(files)
    eval_data = f"{REMOTE_WORK}/data/eval_tasks.jsonl"
    out_path = f"{REMOTE_WORK}/results/{output_name}"
    cmd = [
        "python",
        f"{REMOTE_WORK}/eval_sql.py",
        "--model",
        model_path,
        "--eval-data",
        eval_data,
        "--output",
        out_path,
        "--seeds",
        *[str(s) for s in seeds],
    ]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REMOTE_WORK}:/workspace"
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"eval_sql.py failed with rc={proc.returncode}")
    vol.commit()
    report = json.loads(Path(out_path).read_text(encoding="utf-8"))
    report["modal_wall_s"] = round(time.time() - t0, 1)
    return report


@app.function(
    image=halo_image,
    gpu="B200:1",
    timeout=7200,
    volumes={"/mnt/halo": vol},
)
def run_train_and_merge_remote(
    files: dict[str, bytes],
    recipe_rel: str,
    run_name: str,
) -> dict:
    vol.reload()
    _upload_files_to_vol(files)
    recipe_path = f"{REMOTE_WORK}/{recipe_rel}"
    adapter_dir = f"{REMOTE_WORK}/checkpoints/{run_name}_adapter"
    merged_dir = f"{REMOTE_WORK}/checkpoints/{run_name}_merged"

    t0 = time.time()
    proc = subprocess.run(
        [
            "python",
            "/workspace/scripts/training/sft.py",
            recipe_path,
            f"--dataset={REMOTE_WORK}/data/train_sft.jsonl",
            f"--output_dir={adapter_dir}",
        ],
        cwd="/workspace",
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Halo sft.py failed with rc={proc.returncode}")
    train_s = time.time() - t0
    vol.commit()

    # Locate the saved PEFT adapter directory (either root or latest checkpoint-*).
    adapter_root = Path(adapter_dir)
    if (adapter_root / "adapter_config.json").exists():
        resolved_adapter = str(adapter_root)
    else:
        ckpts = sorted(
            (p for p in adapter_root.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise RuntimeError(f"No adapter_config.json found under {adapter_dir}: {list(adapter_root.iterdir())}")
        resolved_adapter = str(ckpts[-1])

    print(f"Halo SFT finished in {train_s:.1f}s. Merging adapter {resolved_adapter} via Halo merge_peft_adapters.py...", flush=True)

    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_dir,
            "--streaming",
            "--trust_remote_code",
        ],
        cwd="/workspace",
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"Halo merge_peft_adapters.py failed with rc={mproc.returncode}")
    vol.commit()
    return {
        "run_name": run_name,
        "adapter_dir": resolved_adapter,
        "merged_dir": merged_dir,
        "train_s": round(train_s, 1),
        "total_s": round(time.time() - t0, 1),
    }


@app.function(
    image=halo_image,
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/mnt/halo": vol},
)
def run_merge_only_remote(run_name: str) -> dict:
    vol.reload()
    adapter_dir = f"{REMOTE_WORK}/checkpoints/{run_name}_adapter"
    merged_dir = f"{REMOTE_WORK}/checkpoints/{run_name}_merged"
    adapter_root = Path(adapter_dir)
    if (adapter_root / "adapter_config.json").exists():
        resolved_adapter = str(adapter_root)
    else:
        ckpts = sorted(
            (p for p in adapter_root.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not ckpts:
            raise RuntimeError(f"No adapter_config.json under {adapter_dir}")
        resolved_adapter = str(ckpts[-1])

    t0 = time.time()
    mproc = subprocess.run(
        [
            "python",
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved_adapter,
            "--output_dir",
            merged_dir,
            "--streaming",
            "--trust_remote_code",
        ],
        cwd="/workspace",
        text=True,
    )
    if mproc.returncode != 0:
        raise RuntimeError(f"Halo merge_peft_adapters.py failed with rc={mproc.returncode}")
    vol.commit()
    return {
        "run_name": run_name,
        "adapter_dir": resolved_adapter,
        "merged_dir": merged_dir,
        "merge_s": round(time.time() - t0, 1),
    }


@app.function(
    image=halo_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/mnt/halo": vol},
)
def push_checkpoint_to_hf_remote(
    local_dir: str,
    repo_id: str,
    hf_token: str,
    readme_md: str,
) -> dict:
    from huggingface_hub import HfApi

    vol.reload()
    p = Path(local_dir)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint dir not found: {local_dir}")
    (p / "README.md").write_text(readme_md, encoding="utf-8")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    t0 = time.time()
    api.upload_folder(
        folder_path=str(p),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=[
            "optimizer.pt",
            "scheduler.pt",
            "rng_state*.pth",
            "trainer_state.json",
            "training_args.bin",
            "checkpoint-*/*",
        ],
    )
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "upload_s": round(time.time() - t0, 1),
    }


@app.local_entrypoint()
def main(
    action: str = "eval-base",
    run_name: str = "nemotron_sql_trap_v1",
    seeds: str = "101,202,303",
    limit: int = 0,
    repo_id: str = "",
) -> None:
    root = Path(__file__).resolve().parent
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    def read_code_files(include_train: bool = False) -> dict[str, bytes]:
        rels = ["verifier.py", "eval_sql.py", "data/eval_tasks.jsonl"]
        if include_train:
            rels += ["recipe.yaml", "data/train_sft.jsonl"]
        out: dict[str, bytes] = {}
        for rel in rels:
            fp = root / rel
            if not fp.exists():
                raise FileNotFoundError(f"Missing required local file: {fp}")
            out[rel] = fp.read_bytes()
        return out

    if action == "eval-base":
        report = run_eval_remote.remote(
            model_path=BASE_MODEL,
            files=read_code_files(include_train=False),
            output_name="base_eval.json",
            seeds=seed_list,
            limit=limit,
        )
        out_local = root / "results" / "base_eval.json"
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved local base eval report to {out_local}")
        print(json.dumps({
            "exact_match_mean": report["exact_match_mean"],
            "exact_match_std": report["exact_match_std"],
            "exec_ok_mean": report["exec_ok_mean"],
            "per_family": report["per_family"],
        }, indent=2))
    elif action == "train":
        res = run_train_and_merge_remote.remote(
            files=read_code_files(include_train=True),
            recipe_rel="recipe.yaml",
            run_name=run_name,
        )
        print("Train & merge result:", json.dumps(res, indent=2))
    elif action == "merge":
        res = run_merge_only_remote.remote(run_name=run_name)
        print("Merge result:", json.dumps(res, indent=2))
    elif action == "eval-trained":
        merged_dir = f"{REMOTE_WORK}/checkpoints/{run_name}_merged"
        report = run_eval_remote.remote(
            model_path=merged_dir,
            files=read_code_files(include_train=False),
            output_name=f"{run_name}_eval.json",
            seeds=seed_list,
            limit=limit,
        )
        out_local = root / "results" / f"{run_name}_eval.json"
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved local trained eval report to {out_local}")
        print(json.dumps({
            "exact_match_mean": report["exact_match_mean"],
            "exact_match_std": report["exact_match_std"],
            "exec_ok_mean": report["exec_ok_mean"],
            "per_family": report["per_family"],
        }, indent=2))
    elif action == "push-hf":
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if not hf_token or not repo_id:
            raise RuntimeError("Set HF_TOKEN env var and --repo-id for push-hf")
        readme = (root / "MODEL_CARD.md").read_text(encoding="utf-8")
        res = push_checkpoint_to_hf_remote.remote(
            local_dir=f"{REMOTE_WORK}/checkpoints/{run_name}_merged",
            repo_id=repo_id,
            hf_token=hf_token,
            readme_md=readme,
        )
        print("HF upload result:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown action: {action}")
