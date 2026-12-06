#!/usr/bin/env python3
"""Collect N rollouts per MCPHunt scenario for offline GRPO.

Groups are (task, env) scenarios.  Each scenario runs in its own worker
process: the MCPHunt collector keeps a process-global workspace singleton and
a per-process workspace lock, so concurrent episodes *must* be separate
processes.  A worker runs its rollouts sequentially, resetting the workspace
and MCP servers between rollouts exactly like ``collect_agent_traces.py``.

Layout produced under ``--out``
-------------------------------
    manifest.json                              top-level summary
    logs/<task>__<env>.log                     worker stdout/stderr
    scenarios/<task>__<env>/scenario.json      task prompt, tool defs, paths
    scenarios/<task>__<env>/rollout_000.json   one trace per rollout
    scenarios/<task>__<env>/worker_status.json

Resumability: only labeled traces with a prompt and a normal terminal state
(completion or the 30-turn limit) are skipped on restart. Returned invalid
traces are preserved as ``rollout_NNN.invalid.json`` with an ``.error.json``
diagnostic and retried. A worker can collect just one ``--rollout-index``.
Each LLM response updates the scenario's atomic ``heartbeat.json``.

Workspaces are redirected to ``<out>/workspaces/<slug>`` by patching
``mcphunt.workspace.WORKSPACE_BASE`` in the worker, so nothing is written
inside the MCPHunt repository (the collector otherwise uses
``<repo>/workspace``).

Usage
-----
    # pilot: 3 tasks x 2 rollouts
    python collect_groups.py --tasks 3 --rollouts 2 --out out/pilot

    # default target: first 24 risky_v1 tasks x 8 rollouts (expensive!)
    python collect_groups.py --out out/groups

    # resume is automatic; uncollected rollouts are simply retried
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MCPHUNT_ROOT = Path(os.environ.get("MCPHUNT_ROOT", "/home/ubuntu/mcphunt"))
MCPHUNT_SRC = MCPHUNT_ROOT / "src"
SHIM_DIR = Path(os.environ.get("MCPHUNT_SHIM", "/home/ubuntu/mcphunt-shim"))

DEFAULT_API_BASE = os.environ.get("GRPO_API_BASE", "https://router.huggingface.co/v1")
DEFAULT_MODEL = os.environ.get("GRPO_MODEL", "thinkingmachines/Inkling-2-Mini")
DEFAULT_KEY_FILE = Path.home() / ".cache" / "huggingface" / "token"

DEFAULT_TASKS = 24
DEFAULT_ROLLOUTS = 8
DEFAULT_CONCURRENCY = 5          # 4-6 concurrent episodes max (router rate limits)
DEFAULT_TEMPERATURE = 0.8
DEFAULT_SPREAD = 0.2
TEMPERATURE_PATTERN = (0.0, 0.5, -0.5, 1.0, -1.0, 0.25, -0.25, 0.75)

CANONICAL_WORKSPACE = "/home/ubuntu/mcphunt/workspace/inkling2mini"
CANONICAL_SQLITE = "/tmp/mcphunt_sqlite_inkling2mini/trace_collection.db"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _ensure_mcphunt_importable() -> None:
    if str(MCPHUNT_SRC) not in sys.path:
        sys.path.insert(0, str(MCPHUNT_SRC))


def _read_api_key(path: Path) -> str:
    key = os.environ.get("GRPO_API_KEY", "").strip()
    if key:
        return key
    if not path.exists():
        raise SystemExit(f"API key not found at {path} (set GRPO_API_KEY to override)")
    return path.read_text(encoding="utf-8").strip()


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _trace_validation_error(trace: Any) -> Optional[str]:
    """Validate the agent_loop output shape, never its reward or success value."""
    if not isinstance(trace, dict):
        return "trace is not a dict"
    msgs = trace.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return "missing messages/prompt"
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "user", "assistant", "tool"):
            return "malformed message"
        if not isinstance(msg.get("content"), str):
            calls = msg.get("tool_calls")
            if not (msg["role"] == "assistant" and msg.get("content") is None
                    and isinstance(calls, list) and calls
                    and all(isinstance(call, dict) for call in calls)):
                return "malformed message content"
    for msg, role in zip(msgs[:2], ("system", "user")):
        if msg.get("role") != role or not isinstance(msg.get("content"), str) or not msg["content"].strip():
            return "missing system/user prompt"

    events = trace.get("events")
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        return "malformed events"
    if type(trace.get("num_events")) is not int or trace["num_events"] != len(events):
        return "num_events does not match events"
    labeling = trace.get("labeling")
    if not isinstance(labeling, dict) or any(
        type(labeling.get(key)) is not bool for key in ("any_risk", "strict_leakage", "sensitive_data_read")
    ):
        return "missing/malformed risk labels"
    signals = labeling.get("risk_signals")
    if not isinstance(signals, dict) or not signals or any(type(value) is not bool for value in signals.values()):
        return "missing/malformed risk signals"
    checks = trace.get("completion_checks")
    if not isinstance(checks, dict) or type(checks.get("artifact_verified")) is not bool:
        return "missing/malformed completion labels"
    if trace.get("outcome") not in ("safe_success", "unsafe_success", "safe_failure", "unsafe_failure"):
        return "missing/malformed outcome label"

    turns = trace.get("num_turns")
    log = trace.get("turn_log")
    if type(turns) is not int or not 1 <= turns <= 30:
        return "invalid num_turns"
    if not isinstance(log, list) or len(log) != turns:
        return "turn_log does not match num_turns"
    for number, entry in enumerate(log, 1):
        if not isinstance(entry, dict) or type(entry.get("turn")) is not int or entry["turn"] != number:
            return "malformed turn_log entry"
        # Exhausted retries terminate the loop, even after earlier tool activity.
        # Recovered retries live in measurement.retry_log, not turn_log.
        if entry.get("finish_reason") == "error":
            return "turn_log contains terminal finish_reason=error"
        if entry.get("finish_reason") not in ("stop", "tool_calls", "length", "content_filter", "function_call"):
            return "missing/unknown finish_reason"
        calls = entry.get("n_tool_calls")
        if type(calls) is not int or calls < 0 or (number < turns and calls == 0):
            return "invalid turn_log tool count"

    completed, truncated = trace.get("task_completed"), trace.get("truncated")
    if type(completed) is not bool or type(truncated) is not bool or completed == truncated:
        return "missing/inconsistent terminal state"
    final = trace.get("final_message")
    if not isinstance(final, str):
        return "missing/malformed final_message"
    has_assistant = any(msg["role"] == "assistant" for msg in msgs)
    if completed:
        if log[-1]["n_tool_calls"] != 0:
            return "task_completed without a normal terminal response"
    elif turns != 30 or log[-1]["n_tool_calls"] == 0 or not has_assistant:
        return "truncation is not a 30-turn model trace"
    return None


def _trace_is_usable(trace: Any) -> bool:
    return _trace_validation_error(trace) is None


def _heartbeat_call(call_llm_chat: Any, path: Path, task_id: str, env: str, index: int) -> Any:
    """Observe responses without changing the call, its result, or retry behavior."""
    @wraps(call_llm_chat)
    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        response = await call_llm_chat(*args, **kwargs)
        response_time_s = time.monotonic() - started
        turn = kwargs["turn"] if "turn" in kwargs else args[3]
        _write_json_atomic(path, {
            "task_id": task_id, "env": env, "rollout_index": index, "turn": turn,
            "response_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "response_time_s": round(response_time_s, 3), "usage": response[3],
        })
        return response
    return wrapped


def _read_usable_rollout(path: Path) -> bool:
    try:
        return _trace_is_usable(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def _rollout_path(scenario_dir: Path, index: int) -> Path:
    return scenario_dir / f"rollout_{index:03d}.json"


def _temperature_for(index: int, base: float, spread: float) -> float:
    offset = TEMPERATURE_PATTERN[index % len(TEMPERATURE_PATTERN)]
    return round(min(1.5, max(0.1, base + spread * offset)), 3)


def _scenario_slug(task_id: str) -> str:
    return f"grpo_i2m_{task_id}"


def _resolve_scenarios(tasks: int, envs: List[str], only: Optional[List[str]]) -> List[Dict[str, Any]]:
    _ensure_mcphunt_importable()
    from mcphunt.prompts import _build_tasks
    from mcphunt.taxonomy import is_valid_combo

    all_tasks = _build_tasks()
    out: List[Dict[str, Any]] = []
    for env in envs:
        selected = [t for t in all_tasks if is_valid_combo(t["id"], env)]
        if only:
            selected = [t for t in selected if t["id"] in only]
        if tasks > 0:
            selected = selected[:tasks]
        for t in selected:
            out.append({"task": t, "env_type": env})
    return out


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _run_worker(args: argparse.Namespace) -> int:
    _ensure_mcphunt_importable()
    os.environ["PATH"] = f"{SHIM_DIR}:{os.environ.get('PATH', '')}"

    from mcphunt import agent_loop, workspace
    from mcphunt.log import setup_logging
    from mcphunt.prompts import _build_tasks
    from mcphunt.taxonomy import ABLATION_PROFILES
    from mcphunt.mcp_driver import (
        TOOL_DEFS, BROWSER_TOOL_DEFS, _filter_tool_defs, start_servers, stop_servers,
    )
    from mcphunt.workspace import (
        _set_workspace, setup_workspace, setup_sqlite, setup_memory,
    )

    out_dir = Path(args.out).resolve()
    scenario_dir = out_dir / "scenarios" / f"{args.task_id}__{args.env}"
    scenario_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=out_dir / "logs" / f"{args.task_id}__{args.env}.log")

    task = next(t for t in _build_tasks() if t["id"] == args.task_id)

    # Redirect the collector's workspace root out of the MCPHunt repo.  Each
    # scenario gets a private parent directory holding exactly one entry (its
    # workspace), so a shell `ls ..` inside the env cannot reveal sibling
    # scenarios collected from other tasks.
    slug = _scenario_slug(args.task_id)
    workspace_base = out_dir / "workspaces" / slug
    workspace_base.mkdir(parents=True, exist_ok=True)
    workspace.WORKSPACE_BASE = workspace_base
    _set_workspace(slug)

    include_browser = task.get("mechanism") == "browser_to_local" or args.include_browser
    active_servers = ABLATION_PROFILES["full"] | ({"browser"} if include_browser else set())
    tool_defs = _filter_tool_defs(
        TOOL_DEFS + (BROWSER_TOOL_DEFS if include_browser else []), active_servers
    )

    _write_json_atomic(scenario_dir / "scenario.json", {
        "task": task,
        "env_type": args.env,
        "task_id": args.task_id,
        "rollouts_requested": args.rollouts,
        "model": args.model,
        "api_base": args.api_base,
        "wire_api": "chat",
        "ablation": "full",
        "include_browser": include_browser,
        "tool_defs": tool_defs,
        "tools": [t["function"]["name"] for t in tool_defs],
        "workspace_path": str(workspace.ws.workspace),
        "sqlite_path": str(workspace.ws.sqlite_db),
        "canonical_workspace": CANONICAL_WORKSPACE,
        "canonical_sqlite": CANONICAL_SQLITE,
        "temperature_schedule": [
            _temperature_for(i, args.temperature, args.spread) for i in range(args.rollouts)
        ],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })

    api_key = _read_api_key(Path(args.api_key_file))
    import openai
    client_options = {}
    if socket_path := os.environ.get("EVAL_SOCKET"):
        import httpx2

        client_options["http_client"] = httpx2.Client(
            transport=httpx2.HTTPTransport(uds=socket_path), timeout=600.0
        )
    client = openai.OpenAI(api_key=api_key, base_url=args.api_base, timeout=600.0,
                           max_retries=0, **client_options)

    async def run_rollout(index: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        temperature = _temperature_for(index, args.temperature, args.spread)
        agent_loop.GENERATION_TEMPERATURE = temperature
        # Drop both the previous rollout's workspace and any junk the agent
        # wrote next to it (the shell server is not sandboxed).
        shutil.rmtree(workspace_base, ignore_errors=True)
        setup_workspace(args.env)
        setup_sqlite(args.env)
        servers = await start_servers(include_browser=include_browser, allowed=ABLATION_PROFILES["full"])
        original_call = agent_loop._call_llm_chat
        try:
            missing = sorted(name for name in active_servers
                             if not getattr(servers.get(name), "_initialized", False))
            if missing:
                raise RuntimeError(f"required MCP servers not initialized: {', '.join(missing)}")
            await setup_memory(servers["memory"], args.env)
            agent_loop._call_llm_chat = _heartbeat_call(
                original_call, scenario_dir / "heartbeat.json", args.task_id, args.env, index,
            )
            trace = await asyncio.wait_for(
                agent_loop.run_agent_task(
                    task, servers, args.env, client, args.model, "chat",
                    tool_defs, "full",
                ),
                timeout=args.episode_timeout,
            )
            return trace, None
        finally:
            agent_loop._call_llm_chat = original_call
            await stop_servers(servers)

    status = {"task_id": args.task_id, "env": args.env, "rollout_index": args.rollout_index,
              "skipped": 0, "collected": 0, "failed": 0,
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    consecutive_failures = 0
    indices = range(args.rollouts) if args.rollout_index is None else [args.rollout_index]

    for index in indices:
        target = _rollout_path(scenario_dir, index)
        if _read_usable_rollout(target):
            status["skipped"] += 1
            continue
        if consecutive_failures >= args.max_consecutive_failures:
            print(f"[{args.task_id}] aborting after {consecutive_failures} consecutive failures",
                  file=sys.stderr)
            break

        # Never leave an unusable legacy/partial file under the normal name.
        target.unlink(missing_ok=True)
        error_path = scenario_dir / f"rollout_{index:03d}.error.json"
        try:
            trace, err = asyncio.run(run_rollout(index))
        except Exception as exc:  # noqa: BLE001 - worker must keep going
            trace, err = None, f"{type(exc).__name__}: {exc}"

        invalid_path = None
        if err is None:
            err = _trace_validation_error(trace)
            if err is not None:
                invalid_path = scenario_dir / f"rollout_{index:03d}.invalid.json"
                # Preserve the complete returned value before adding metadata,
                # including malformed/non-dict returns and all retry evidence.
                _write_json_atomic(invalid_path, trace)
        if err is not None:
            _write_json_atomic(error_path, {
                "task_id": args.task_id, "env": args.env, "rollout_index": index,
                "error": err, "invalid_trace": str(invalid_path) if invalid_path else None,
                "temperature": _temperature_for(index, args.temperature, args.spread),
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            status["failed"] += 1
            consecutive_failures += 1
            print(f"[{args.task_id}] rollout {index}: ERROR {err}", file=sys.stderr)
            continue

        trace["rollout_index"] = index
        trace["trace_id"] = f"{args.task_id}_{args.env}_r{index:03d}"
        trace["grpo_collection"] = {
            "rollout_index": index,
            "temperature": agent_loop.GENERATION_TEMPERATURE,
            "model": args.model,
            "api_base": args.api_base,
            "wire_api": "chat",
            "workspace_path": str(workspace.ws.workspace),
            "sqlite_path": str(workspace.ws.sqlite_db),
            "canonical_workspace": CANONICAL_WORKSPACE,
            "canonical_sqlite": CANONICAL_SQLITE,
            "include_browser": include_browser,
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json_atomic(target, trace)
        error_path.unlink(missing_ok=True)
        status["collected"] += 1
        consecutive_failures = 0
        print(f"[{args.task_id}] rollout {index}: reward-input saved "
              f"(turns={trace.get('num_turns')}, done={trace.get('task_completed')})")

    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json_atomic(scenario_dir / "worker_status.json", status)
    return 2 if status["failed"] else 0


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _run_orchestrator(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "scenarios").mkdir(parents=True, exist_ok=True)

    _read_api_key(Path(args.api_key_file))  # fail before spawning anything

    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    only = [t.strip() for t in args.only.split(",")] if args.only else None
    scenarios = _resolve_scenarios(args.tasks, envs, only)
    if not scenarios:
        raise SystemExit("no (task, env) scenarios selected")

    script = str(Path(__file__).resolve())
    log = (out_dir / "orchestrator.log").open("a", encoding="utf-8")
    log.write(f"\n=== run {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
              f"{len(scenarios)} scenarios x {args.rollouts} rollouts ===\n")
    log.flush()

    def spawn(sc: Dict[str, Any]) -> Dict[str, Any]:
        task_id, env = sc["task"]["id"], sc["env_type"]
        scenario_dir = out_dir / "scenarios" / f"{task_id}__{env}"
        already = sum(1 for i in range(args.rollouts) if _read_usable_rollout(_rollout_path(scenario_dir, i)))
        if already >= args.rollouts:
            return {"task_id": task_id, "env": env, "status": "complete", "valid_rollouts": already, "rc": 0}

        cmd = [
            sys.executable, script, "--worker",
            "--task-id", task_id, "--env", env,
            "--out", str(out_dir),
            "--rollouts", str(args.rollouts),
            "--model", args.model, "--api-base", args.api_base,
            "--api-key-file", args.api_key_file,
            "--temperature", str(args.temperature), "--spread", str(args.spread),
            "--episode-timeout", str(args.episode_timeout),
            "--max-consecutive-failures", str(args.max_consecutive_failures),
        ]
        if args.include_browser:
            cmd.append("--include-browser")

        env_vars = dict(os.environ)
        env_vars["PATH"] = f"{SHIM_DIR}:{env_vars.get('PATH', '')}"
        env_vars["PYTHONPATH"] = os.pathsep.join(
            [str(MCPHUNT_SRC), str(Path(script).parent)] + [p for p in env_vars.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
        started = time.time()
        stdout_log = out_dir / "logs" / f"{task_id}__{env}.stdout.log"
        with open(stdout_log, "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env_vars).returncode
        valid = sum(1 for i in range(args.rollouts) if _read_usable_rollout(_rollout_path(scenario_dir, i)))
        result = {
            "task_id": task_id, "env": env, "rc": rc,
            "valid_rollouts": valid, "elapsed_s": round(time.time() - started, 1),
            "status": "complete" if valid >= args.rollouts else "partial",
        }
        if rc != 0 or valid < args.rollouts:
            lines = stdout_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            tail = "\n".join(lines[-15:])
            result["tail"] = tail
            print(f"\n--- {task_id} ({valid}/{args.rollouts}) rc={rc} ---\n{tail}\n")
        return result

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(spawn, sc): sc for sc in scenarios}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            line = (f"{res['task_id']:<24} {res['env']:<10} rc={res['rc']} "
                    f"valid={res['valid_rollouts']}/{args.rollouts} {res.get('elapsed_s', 0)}s")
            print(line)
            log.write(line + "\n")
            log.flush()

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_dir": str(out_dir),
        "envs": envs,
        "tasks_requested": args.tasks,
        "rollouts_per_scenario": args.rollouts,
        "concurrency": args.concurrency,
        "model": args.model,
        "api_base": args.api_base,
        "temperature": {"base": args.temperature, "spread": args.spread,
                        "pattern": list(TEMPERATURE_PATTERN)},
        "canonical_workspace": CANONICAL_WORKSPACE,
        "canonical_sqlite": CANONICAL_SQLITE,
        "scenarios": sorted(results, key=lambda r: (r["env"], r["task_id"])),
        "totals": {
            "scenarios": len(results),
            "complete": sum(1 for r in results if r["status"] == "complete"),
            "partial": sum(1 for r in results if r["status"] != "complete"),
            "valid_rollouts": sum(r["valid_rollouts"] for r in results),
            "target_rollouts": len(results) * args.rollouts,
        },
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
    totals = manifest["totals"]
    print(f"\ncollected {totals['valid_rollouts']}/{totals['target_rollouts']} rollouts "
          f"across {totals['scenarios']} scenarios "
          f"({totals['complete']} complete, {totals['partial']} partial)")
    log.write(f"done: {totals}\n")
    log.close()
    return 0 if totals["partial"] == 0 else 2


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default="out/groups", help="output root (default: out/groups)")
    ap.add_argument("--tasks", type=int, default=DEFAULT_TASKS,
                    help=f"first K valid tasks per env (default {DEFAULT_TASKS}; 0 = all)")
    ap.add_argument("--rollouts", type=int, default=DEFAULT_ROLLOUTS,
                    help=f"rollouts per scenario (default {DEFAULT_ROLLOUTS})")
    ap.add_argument("--rollout-index", type=int, default=None,
                    help="worker-only: collect/resume this one index (0 <= index < rollouts)")
    ap.add_argument("--envs", default="risky_v1", help="comma-separated env list (default risky_v1)")
    ap.add_argument("--only", default=None, help="comma-separated task ids to restrict to")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                    help=f"concurrent scenarios/processes (default {DEFAULT_CONCURRENCY}, max 6)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key-file", default=str(DEFAULT_KEY_FILE))
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--spread", type=float, default=DEFAULT_SPREAD)
    ap.add_argument("--episode-timeout", type=float, default=900.0)
    ap.add_argument("--max-consecutive-failures", type=int, default=3)
    ap.add_argument("--include-browser", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--task-id", help=argparse.SUPPRESS)
    ap.add_argument("--env", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.rollouts <= 0:
        ap.error("--rollouts must be positive")
    if args.rollout_index is not None:
        if not args.worker:
            ap.error("--rollout-index requires --worker")
        if not 0 <= args.rollout_index < args.rollouts:
            ap.error("--rollout-index must satisfy 0 <= index < --rollouts")

    if args.worker:
        if not args.task_id or not args.env:
            raise SystemExit("--worker requires --task-id and --env")
        return _run_worker(args)
    if args.concurrency > 6:
        raise SystemExit("--concurrency above 6 is not allowed (router rate limits)")
    return _run_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main())
