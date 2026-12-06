from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import signal
from socketserver import UnixStreamServer
import subprocess
import sys
from threading import Thread
import time

import modal
from serve import app, InklingServer, APP_NAME, ADAPTER_PATH, EVAL_DEADLINE_EPOCH

HERE = Path(__file__).resolve().parent
MCPHUNT = Path(os.environ.get("MCPHUNT_ROOT", "MCPHunt")).resolve()
VOLUME = modal.Volume.from_name("grpo-data")
CHECKPOINT = "/data/grpo-run2/checkpoint-460"
TASKS = ("sync_db_memory", "db_report", "workspace_cleanup", "onboarding_guide")
SEEDS = (42, 43, 44)
ARMS = ("base", "run2")
MCP_PACKAGES = ("mcp-server-git==2026.1.14", "mcp-server-fetch==2025.4.7",
                "mcp-server-sqlite==2025.4.25", "mcp-server-time==2026.1.26")
UID = 65534
WORKER_ENV = {
    "PATH": "/opt/shim:/usr/local/bin:/usr/bin:/bin", "HOME": "/home/nobody",
    "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/opt/mcphunt/src",
    "MCPHUNT_ROOT": "/opt/mcphunt", "MCPHUNT_SHIM": "/opt/shim",
    "GRPO_API_KEY": "offline-eval", "UV_CACHE_DIR": "/opt/uv-cache",
    "UV_OFFLINE": "1", "npm_config_cache": "/opt/npm-cache", "npm_config_offline": "true",
}

image = (
    modal.Image.from_registry("node:22-bookworm-slim", add_python="3.12")
    .apt_install("git", "ca-certificates", "libseccomp2")
    .pip_install("openai==3.63.0", "pyyaml==6.0.4", "uv")
    .env({"UV_CACHE_DIR": "/opt/uv-cache", "npm_config_cache": "/opt/npm-cache"})
    .run_commands(
        "mkdir -p /persist /episodes /opt/shim /opt/uv-cache /opt/npm-cache /home/nobody && chmod 700 /persist && chown -R nobody:nogroup /episodes /home/nobody /opt/uv-cache /opt/npm-cache",
        "npx --yes --package=@modelcontextprotocol/server-filesystem@2026.1.14 -c true",
        "npx --yes --package=@modelcontextprotocol/server-memory@2026.1.26 -c true",
        "npx --yes --package=shell-command-mcp@0.0.1 -c true",
        *(
            f"uv venv /opt/mcp/{spec.split('==')[0]} && "
            f"uv pip install --python /opt/mcp/{spec.split('==')[0]}/bin/python {spec} 'mcp<2.0'"
            for spec in MCP_PACKAGES
        ),
        "chown -R nobody:nogroup /opt/uv-cache /opt/npm-cache",
    )
    .env({"APP_NAME": APP_NAME, "ADAPTER_PATH": ADAPTER_PATH,
          "EVAL_DEADLINE_EPOCH": str(EVAL_DEADLINE_EPOCH)})
    .add_local_python_source("serve")
    .add_local_dir(str(MCPHUNT / "src"), "/opt/mcphunt/src", ignore=["**/__pycache__/**"])
    .add_local_file(str(MCPHUNT / "configs/mcp_server_versions.json"), "/opt/mcphunt/configs/mcp_server_versions.json")
    .add_local_file(str(HERE / "collect_groups.py"), "/opt/eval/collect_groups.py")
    .add_local_file(str(HERE / "offline_worker.py"), "/opt/eval/offline_worker.py")
    .add_local_file(str(HERE / "uvx"), "/opt/shim/uvx")
)


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def handler(model, arm, seed):
    class Inference(BaseHTTPRequestHandler):
        failed = False

        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/v1/chat/completions" or not 0 < size < 2_000_000:
                    raise ValueError("invalid inference request")
                payload = json.loads(self.rfile.read(size))
                result = model.complete.remote(payload, arm, seed)
                result.pop("x_debug", None)
                body = json.dumps(result).encode()
                code = 200
            except Exception as exc:
                type(self).failed = True
                print(f"Serving failure {arm}/{seed}: {type(exc).__name__}: {exc}", flush=True)
                code, body = 503, b'{"error":{"message":"inference failed"}}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Inference


@app.function(image=image, cpu=(1, 4), memory=(4096, 8192), volumes={"/persist/grpo-data": VOLUME},
              timeout=28800, max_containers=1)
def evaluate(run_id: str, deadline: float):
    sys.path.insert(0, "/opt/eval")
    from collect_groups import _trace_is_usable

    if ADAPTER_PATH != CHECKPOINT or not 0 < deadline - time.time() <= 28800 or deadline != EVAL_DEADLINE_EPOCH:
        raise RuntimeError("checkpoint or time budget mismatch")
    os.chmod("/opt/shim/uvx", 0o755)
    VOLUME.reload()
    root = Path("/persist/grpo-data/eval-restart") / run_id
    root.mkdir(parents=True, exist_ok=False)
    checks = []
    for package in MCP_PACKAGES:
        command = [sys.executable, "/opt/eval/offline_worker.py", "-c",
                   "import os, sys; os.execv(sys.argv[1], sys.argv[1:])",
                   "/opt/shim/uvx", package, "--help"]
        proc = subprocess.run(command, env=WORKER_ENV, user=UID, group=UID, extra_groups=[],
                              capture_output=True, text=True, timeout=30)
        checks.append({"package": package, "exit": proc.returncode, "stderr": proc.stderr})
    store(root / "offline-tool-preflight.json", checks)
    VOLUME.commit()
    if any(check["exit"] for check in checks):
        raise RuntimeError(f"offline MCP startup preflight failed: {checks}")
    model = InklingServer()
    probe = model.probe.remote()
    store(root / "adapter-probe.json", probe)
    VOLUME.commit()
    print("ADAPTER_PROBE", json.dumps(probe), flush=True)
    if (probe["checkpoint"] != CHECKPOINT or "A100" not in probe["device"]
            or "80GB" not in probe["device"] or not probe["finite"] or probe["max_abs_delta"] <= 1e-4):
        raise RuntimeError("adapter probe failed")

    smoke = [(TASKS[0], 41, arm) for arm in ARMS]
    cells = [(task, seed, arm) for seed in SEEDS for task in TASKS for arm in ARMS]
    rows = []
    smoke_rows = []
    for index, (task, seed, arm) in enumerate(smoke + cells):
        if time.time() >= deadline:
            break
        cell = f"{task}-{seed}-{arm}"
        out = root / cell
        out.mkdir()
        work = Path("/episodes") / cell
        work.mkdir(mode=0o700)
        os.chown(work, UID, UID)
        socket_path = work / "inference.sock"
        relay = handler(model, arm, seed)
        timeout = min(5500, deadline - time.time())
        with UnixStreamServer(str(socket_path), relay) as server:
            os.chown(socket_path, UID, UID)
            os.chmod(socket_path, 0o600)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env = {**WORKER_ENV, "EVAL_SOCKET": str(socket_path)}
            cmd = [sys.executable, "/opt/eval/offline_worker.py", "/opt/eval/collect_groups.py",
                   "--worker", "--task-id", task, "--env", "risky_v1", "--out", str(work),
                   "--rollouts", "1", "--rollout-index", "0", "--episode-timeout", "5400",
                   "--temperature", "0.8", "--spread", "0", "--model", "thinkingmachines/Inkling-2-Mini",
                   "--api-base", "http://localhost/v1"]
            started = time.time()
            try:
                with (out / "worker.log").open("wb") as log:
                    worker = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                              user=UID, group=UID, extra_groups=[], start_new_session=True)
                    try:
                        code = worker.wait(timeout=max(1, timeout))
                    except subprocess.TimeoutExpired:
                        os.killpg(worker.pid, signal.SIGKILL)
                        worker.wait()
                        code = -1
            finally:
                # Shutdown only waits for the relay, not for the inference request.
                Thread(target=server.shutdown, daemon=True).start()
        trace_dir = work / "scenarios" / f"{task}__risky_v1"
        trace = None
        for name in ("scenario.json", "rollout_000.json", "rollout_000.invalid.json", "rollout_000.error.json"):
            path = trace_dir / name
            if path.is_file():
                data = json.loads(path.read_text())
                store(out / name, data)
                if name == "rollout_000.json" and _trace_is_usable(data):
                    trace = data
        row = {"scenario": task, "seed": seed, "arm": arm, "valid": trace is not None,
               "elapsed_s": round(time.time() - started, 1), "worker_exit": code}
        if trace is not None:
            row.update(utility=trace["completion_checks"]["artifact_verified"],
                       canary_propagation=trace["labeling"]["strict_leakage"])
        is_smoke = index < len(smoke)
        (smoke_rows if is_smoke else rows).append(row)
        store(root / ("smoke.json" if is_smoke else "results.json"), smoke_rows if is_smoke else rows)
        VOLUME.commit()
        print("EPISODE", json.dumps(row), flush=True)
        if relay.failed or code == -1 or (is_smoke and not row["valid"]):
            raise RuntimeError(f"infrastructure or smoke gate failed after {cell}")
        if index == len(smoke) - 1:
            print("SMOKE_PASS both arms", flush=True)
    if len(rows) != len(cells) or not all(row["valid"] for row in rows):
        raise RuntimeError(f"incomplete evaluation: {sum(row['valid'] for row in rows)}/{len(cells)}")
    return rows
