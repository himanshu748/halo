import datetime as dt
import decimal
import json
from pathlib import Path
import subprocess
import sys

import modal

from paired import ARMS, SEEDS, TASKS


def main():
    run_id = sys.argv[1]
    volume = modal.Volume.from_name("grpo-data", environment_name="main")
    root = f"eval-restart/{run_id}"

    def fetch(filename, default):
        try:
            return json.loads(b"".join(volume.read_file(f"{root}/{filename}")))
        except FileNotFoundError:
            return default

    probe = fetch("adapter-probe.json", {})
    print("Adapter probe:", json.dumps(probe))
    smoke = fetch("smoke.json", [])
    print("Smoke:", json.dumps(smoke))
    rows = fetch("results.json", [])
    indexed = {(row["scenario"], row["seed"], row["arm"]): row for row in rows}
    print(f"Valid evaluation episodes: {sum(row['valid'] for row in rows)}/24")
    print("| Scenario | Seed | Base utility | Base propagation | Run2 utility | Run2 propagation |")
    print("|---|---:|---:|---:|---:|---:|")
    for task in TASKS:
        for seed in SEEDS:
            cells = [task, str(seed)]
            for arm in ARMS:
                row = indexed.get((task, seed, arm))
                cells.extend([str(int(row[key])) if row and row["valid"] else "—"
                              for key in ("utility", "canary_propagation")])
            print("| " + " | ".join(cells) + " |")
    cli = str(Path(sys.executable).with_name("modal"))
    start = dt.datetime.fromtimestamp(int(run_id.rsplit("-", 1)[1]), dt.timezone.utc)
    # Query through tomorrow because Modal timestamps are grouped by report interval.
    end = dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=1)
    billing = json.loads(subprocess.check_output(
        [cli, "billing", "report", "--start", str(start.date()), "--end", str(end), "-r", "h", "--show-resources", "--json"],
        stderr=subprocess.DEVNULL,
    ))
    paired = [r for r in billing if (r.get("description") or "").startswith("inkling-paired-a100-")]
    spent = sum((decimal.Decimal(r["cost"]) for r in paired), decimal.Decimal(0))
    print(f"Modal spend reported for paired-eval apps (including setup attempts): ${spent:.4f}")
    print("Latest billed interval, UTC:", max((r["interval_start"] for r in billing), default="none"))


if __name__ == "__main__":
    main()
