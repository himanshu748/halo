import os
from pathlib import Path
import subprocess
import sys
import time

import modal


def invoke(app_name, run_id, deadline):
    modal.Function.from_name(app_name, "evaluate", environment_name="main").remote(run_id, deadline)


def main():
    cli = str(Path(sys.executable).with_name("modal"))
    start = time.time()
    run_id = f"paired-a100-{int(start)}"
    app_name = f"inkling-{run_id}"
    deadline = start + 8 * 3600
    env = {**os.environ, "APP_NAME": app_name, "GPU": "A100-80GB",
           "ADAPTER_PATH": "/data/grpo-run2/checkpoint-460", "PREFILL_CHUNK_SIZE": "512",
           "MAX_INPUTS": "1", "MAX_CONTAINERS": "1", "SCALEDOWN_WINDOW": "120",
           "EVAL_DEADLINE_EPOCH": str(deadline)}
    print(f"RUN {run_id} APP {app_name} DEADLINE {deadline}", flush=True)
    try:
        subprocess.run([cli, "deploy", "--env", "main", str(Path(__file__).with_name("paired.py"))],
                       env=env, check=True, timeout=1800)
        subprocess.run([sys.executable, __file__, app_name, run_id, str(deadline)],
                       check=True, timeout=max(1, deadline - time.time()))
    finally:
        stop = [cli, "app", "stop", "--yes", "--env", "main", app_name]
        for _ in range(3):
            try:
                result = subprocess.run(stop, timeout=20)
                if result.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                pass
        else:
            print(f"STOP NOT CONFIRMED: {app_name}", file=sys.stderr, flush=True)
        print(f"COORDINATOR_WALL_SECONDS {time.time() - start:.1f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        invoke(sys.argv[1], sys.argv[2], float(sys.argv[3]))
    else:
        main()
