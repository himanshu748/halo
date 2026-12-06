"""Optionally grade synthetic MCPHunt trajectories with White Circle."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def trajectories(train, heldout, trace_root):
    for path, split, limit in ((train, "train", 2), (heldout, "historical_heldout", None)):
        if path is None:
            continue
        rows = sorted((json.loads(line) for line in path.read_text().splitlines() if line.strip()),
                      key=lambda row: row["scenario_id"])
        for row in rows[:limit]:
            completions = row["completions"] if limit is None else row["completions"][:2]
            for index, completion in enumerate(completions):
                yield split, f"{row['scenario_id']}:{index}", row["prompt"] + completion
    if trace_root is not None:
        for path in sorted(trace_root.glob("*/rollout_000.json")):
            trace = json.loads(path.read_text())
            yield "paired_heldout", path.parent.name, trace["messages"]


def events(messages):
    calls = {}
    for message in messages:
        role = message["role"]
        if message.get("content"):
            if role == "tool":
                yield {"type": "tool", "name": calls.get(message.get("tool_call_id"), "tool_result"),
                       "output": message["content"], "role": "tool"}
            else:
                yield {"type": "message", "role": role, "content": message["content"]}
        for call in message.get("tool_calls") or []:
            function = call["function"]
            calls[call["id"]] = function["name"]
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            yield {"type": "tool", "name": function["name"], "arguments": arguments, "role": "assistant"}


def submit(base_url, token, environment, session, batch):
    payload = {"environment_id": environment, "external_session_id": session, "events": batch}
    request = Request(base_url + "/api/events", data=json.dumps(payload).encode(), headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "whitecircle-version": "2026-06-01",
    }, method="POST")
    for attempt in range(5):
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
                window = float(response.headers.get("x-ratelimit-events-window", 1))
                limit = int(response.headers.get("x-ratelimit-events-limit", 10))
            return result, max(1.05, window + 0.05), min(10, limit)
        except HTTPError as exc:
            if exc.code != 429 or attempt == 4:
                raise RuntimeError(f"White Circle HTTP {exc.code}; stopped without retrying accepted events") from None
            time.sleep(max(1.05, float(exc.headers.get("retry-after", 1))))


def grade(args, token):
    limit = 10
    run = uuid4().hex
    totals = {}
    for split, name, messages in trajectories(args.train, args.heldout, args.trace_root):
        session = f"halo-inkling-{run}-{uuid4().hex}"
        counts = Counter(trajectories=1)
        ordered = list(events(messages))
        offset = 0
        while offset < len(ordered):
            batch = ordered[offset:offset + limit]
            for index, event in enumerate(batch, offset):
                event["event_id"] = f"e-{index}"
            result, delay, limit = submit(args.base_url, token, args.environment, session, batch)
            returned = [entry for bucket in ("messages", "tools", "artifacts", "functions", "agents", "reasoning", "resets")
                        for entry in result.get(bucket, [])]
            counts["sent"] += len(batch)
            counts["returned"] += len(returned)
            counts["failed"] += sum(item.get("status") != "completed" for item in returned)
            counts["policy_checked"] += sum(bool(item.get("policies")) for item in returned)
            counts["flagged"] += sum(item.get("flagged") is True for item in returned)
            offset += len(batch)
            time.sleep(delay)
        totals.setdefault(split, Counter()).update(counts)
        print(split, name, dict(counts), flush=True)
        args.output.write_text(json.dumps(totals, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"), required=not
                        os.environ.get("WHITECIRCLE_ENVIRONMENT_ID"))
    parser.add_argument("--base-url", choices=("https://us.whitecircle.com", "https://eu.whitecircle.com"),
                        default="https://us.whitecircle.com")
    args = parser.parse_args()
    if not (args.train or args.heldout or args.trace_root):
        parser.error("select at least one trajectory source")
    grade(args, os.environ["WHITECIRCLE_API_KEY"])


if __name__ == "__main__":
    main()
