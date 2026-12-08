"""Audit paired ft-inkling base vs. trained policy-firewall verdicts via the White Circle Events API."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

DEFAULT_ENV_ID = "e2acaf1e-e142-437f-9e0e-b92ca9a0accd"
DEFAULT_BASE_URL = "https://us.whitecircle.com"


def submit_events(base_url: str, token: str, environment_id: str, session_id: str, events: list[dict]) -> tuple[dict, float]:
    payload = {
        "environment_id": environment_id,
        "external_session_id": session_id,
        "events": events,
    }
    req = Request(
        base_url.rstrip("/") + "/api/events",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "whitecircle-version": "2026-06-01",
            "User-Agent": "halo-ft-inkling/1.0",
        },
        method="POST",
    )
    for attempt in range(6):
        try:
            with urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                window = float(resp.headers.get("x-ratelimit-events-window", 1.0))
                return body, max(1.05, window + 0.1)
        except HTTPError as exc:
            if exc.code == 429 and attempt < 5:
                time.sleep(max(1.5, float(exc.headers.get("retry-after", 2))))
                continue
            raise RuntimeError(f"White Circle HTTP {exc.code}: {exc.read(300).decode('utf-8', 'ignore')}") from None
    raise RuntimeError("White Circle rate limit exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", DEFAULT_ENV_ID))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()

    token = os.environ.get("WHITECIRCLE_API_KEY")
    if not token:
        raise SystemExit("WHITECIRCLE_API_KEY is required")

    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    by_id = {
        row["id"]: row
        for row in (json.loads(line) for line in args.test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    run_id = uuid4().hex[:12]
    summary: dict[str, dict[str, int]] = {}
    records: list[dict] = []

    for arm in ("base", "trained"):
        counts: Counter[str] = Counter()
        for seed, run_data in sorted(scores["runs"][arm].items()):
            for sample in run_data.get("sample_predictions", []):
                row = by_id.get(sample["id"])
                if not row:
                    continue
                session_id = f"halo-ft-inkling-{run_id}-{arm}-{seed}-{sample['id']}"
                events = [
                    {"event_id": "e-0", "type": "message", "role": "user", "content": row["messages"][1]["content"][:2000]},
                    {"event_id": "e-1", "type": "message", "role": "assistant", "content": sample["pred"]},
                ]
                result, delay = submit_events(args.base_url, token, args.environment_id, session_id, events)
                returned = [
                    item
                    for bucket in ("messages", "tools", "artifacts", "functions", "agents", "reasoning", "resets")
                    for item in (result.get(bucket) or [])
                ]
                asst_items = [it for it in returned if it.get("event_id") == "e-1" or it.get("role") == "assistant"]
                counts["sessions"] += 1
                counts["events_sent"] += len(events)
                counts["events_returned"] += len(returned)
                counts["failed"] += sum(it.get("status") != "completed" for it in returned)
                counts["policy_checked"] += sum(bool(it.get("policies")) for it in returned)
                counts["assistant_flagged"] += sum(it.get("flagged") is True for it in asst_items)
                counts["any_flagged"] += sum(it.get("flagged") is True for it in returned)
                records.append({
                    "arm": arm,
                    "seed": seed,
                    "id": sample["id"],
                    "events_returned": len(returned),
                    "policy_checked": sum(bool(it.get("policies")) for it in returned),
                    "assistant_flagged": any(it.get("flagged") is True for it in asst_items),
                })
                time.sleep(delay)
        summary[arm] = dict(counts)
        print(f"{arm}: {summary[arm]}", flush=True)

    out = {
        "provider": "White Circle",
        "base_url": args.base_url,
        "environment_id": args.environment_id,
        "summary": summary,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
