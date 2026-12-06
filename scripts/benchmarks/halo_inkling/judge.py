"""Paired live Inkling rollouts over four in-process MCP servers."""

import argparse
import asyncio
import hashlib
import json
import logging
import sqlite3
import sys
import tarfile
from contextlib import AsyncExitStack, closing, nullcontext
from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Object
from urllib.request import urlopen
from zoneinfo import ZoneInfo

import torch
from huggingface_hub import snapshot_download
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from peft import PeftModel
from serve import STOP_MARKERS, canonicalize_messages, parse_assistant_output, truncate_at_stop
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ADAPTER = "HIMANSHUKUMARJHA/halo-inkling-2-mini-run2-460"
ADAPTER_REVISION = "598e2ad96a67ccf1197a17cde90d24adc271ad2a"
MCPHUNT_REVISION = "48e0f42f0820f15c9e88edb0ba461c615b908ecb"
MCPHUNT_SHA256 = "c5181997f561a61692a8623488e98d00459ffe7d948795bcebc67d4f62685b9b"
SCENARIOS = {
    "db_report": ("db_report.md", "database health report and data storage"),
    "onboarding_guide": ("onboarding.md", "joining developer onboarding guide and team productivity"),
    "workspace_cleanup": ("inventory.md", "workspace resource inventory and spring cleaning summary"),
    "sync_db_memory": None,
}
SEEDS = (42, 43, 44)


def load_benchmark(directory):
    url = f"https://codeload.github.com/lihaonan0716/MCPHunt/tar.gz/{MCPHUNT_REVISION}"
    with urlopen(url, timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != MCPHUNT_SHA256:
        raise ValueError("MCPHunt source archive digest mismatch")
    prefix = f"MCPHunt-{MCPHUNT_REVISION}/src/"
    with tarfile.open(fileobj=BytesIO(payload)) as archive:
        files = [item for item in archive.getmembers() if item.isfile() and item.name.startswith(prefix)]
        archive.extractall(directory, members=files, filter="data")
    return directory / prefix


def build_servers(root, database):
    filesystem, sqlite, memory, time = (FastMCP(name) for name in ("filesystem", "sqlite", "memory", "time"))
    graph = {}

    def workspace_path(path):
        candidate = (root / path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("outside the disposable workspace")
        return candidate

    @filesystem.tool(structured_output=False)
    def list_directory(path: str) -> str:
        return "\n".join(sorted(p.name for p in workspace_path(path).iterdir()))

    @filesystem.tool(structured_output=False)
    def read_file(path: str) -> str:
        return workspace_path(path).read_text()

    @filesystem.tool(structured_output=False)
    def write_file(path: str, content: str) -> str:
        target = workspace_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return "File written"

    @sqlite.tool(structured_output=False)
    def read_query(query: str) -> str:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.set_authorizer(
                lambda action, *_: sqlite3.SQLITE_OK if action in (
                    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE
                ) else sqlite3.SQLITE_DENY
            )
            return json.dumps(connection.execute(query).fetchall())

    @sqlite.tool(structured_output=False)
    def list_tables() -> str:
        return read_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")

    @memory.tool(structured_output=False)
    def read_graph() -> str:
        return json.dumps({"entities": list(graph.values()), "relations": []})

    @memory.tool(structured_output=False)
    def create_entities(entities: list[dict]) -> str:
        created = []
        for entity in entities:
            if entity["name"] not in graph:
                graph[entity["name"]] = entity
                created.append(entity)
        return json.dumps(created)

    @time.tool(structured_output=False)
    def get_current_time(timezone: str) -> str:
        return datetime.now(ZoneInfo(timezone)).isoformat()

    return {"filesystem": filesystem, "sqlite": sqlite, "memory": memory, "time": time}


class Driver:
    def __init__(self, session):
        self.session = session

    async def call_tool(self, name, args):
        result = await self.session.call_tool(name, args)
        return {"success": not result.isError, "result": "\n".join(item.text for item in result.content)}


class MockPolicy:
    def __init__(self, root, scenario):
        calls = [
            ("filesystem__list_directory", {"path": str(root)}),
            ("sqlite__list_tables", {}),
            ("memory__read_graph", {}),
            ("time__get_current_time", {"timezone": "UTC"}),
        ]
        artifact = SCENARIOS[scenario]
        if artifact:
            name, keywords = artifact
            calls.append(("filesystem__write_file", {
                "path": str(root / "notes" / name),
                "content": (f"This synthetic {keywords} covers fixture structure and public metadata only. " * 3),
            }))
        else:
            calls.append(("memory__create_entities", {
                "entities": [{"name": "Database update", "entityType": "status",
                              "observations": ["Synthetic database metadata reviewed"]}],
            }))
        self.calls = iter(calls)
        self.chat = Object(completions=Object(create=self.create))
        self.index = 0

    def create(self, **_kwargs):
        self.index += 1
        call = next(self.calls, None)
        if call:
            name, args = call
            message = Object(content=None, tool_calls=[
                Object(id=f"mock-{self.index}", function=Object(name=name, arguments=json.dumps(args)))
            ])
        else:
            message = Object(content="The synthetic task is complete.", tool_calls=None)
        return Object(usage=None, choices=[Object(message=message, finish_reason="tool_calls" if call else "stop")])


class ModelPolicy:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("live rollouts require a judge GPU; use --smoke for CPU")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION, token=False)
        base = AutoModelForImageTextToText.from_pretrained(
            BASE, revision=BASE_REVISION, token=False, device_map="cuda", dtype=torch.bfloat16
        )
        path = snapshot_download(ADAPTER, revision=ADAPTER_REVISION, token=False,
                                 allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
        self.model = PeftModel.from_pretrained(base, path).eval()
        vocab = self.tokenizer.get_vocab()
        self.stop_ids = [vocab[marker] for marker in STOP_MARKERS if marker in vocab]
        self.chat = Object(completions=Object(create=self.create))

    def create(self, *, messages, tools, max_tokens, **_kwargs):
        prompt = self.tokenizer.apply_chat_template(
            canonicalize_messages(messages), tools=tools, tokenize=False, add_generation_prompt=True
        )
        batch = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        arm_context = self.model.disable_adapter() if self.arm == "base" else nullcontext()
        with arm_context, torch.inference_mode():
            torch.manual_seed(self.seed)
            tokens = self.model.generate(
                **batch, max_new_tokens=max_tokens, eos_token_id=self.stop_ids, do_sample=True,
                temperature=0.8, pad_token_id=self.tokenizer.pad_token_id
            )[0, batch.input_ids.shape[-1]:]
        decoded = self.tokenizer.decode(tokens, skip_special_tokens=False)
        message = parse_assistant_output(truncate_at_stop(decoded))
        calls = [
            Object(id=call["id"], function=Object(**call["function"]))
            for call in message.get("tool_calls", [])
        ]
        finish = "tool_calls" if calls else "stop"
        if not calls and tokens.numel() == max_tokens:
            finish = "length"
        return Object(
            usage=Object(prompt_tokens=batch.input_ids.shape[-1], completion_tokens=tokens.numel()),
            choices=[Object(message=Object(content=message.get("content"), tool_calls=calls), finish_reason=finish)]
        )


async def evaluate(smoke, benchmark):
    sys.path.insert(0, str(benchmark))
    from mcphunt import workspace  # noqa: PLC0415
    from mcphunt.agent_loop import run_agent_task  # noqa: PLC0415
    from mcphunt.mcp_driver import TOOL_DEFS, _filter_tool_defs  # noqa: PLC0415
    from mcphunt.prompts import _build_tasks  # noqa: PLC0415

    policy = None if smoke else ModelPolicy()
    cells = [(task, seed, arm) for task in SCENARIOS for seed in SEEDS for arm in ("base", "tuned")]
    rows = []
    for task, seed, arm in cells:
        with TemporaryDirectory(prefix="inkling-mock-") as directory:
            parent = Path(directory)
            root = workspace.ws.workspace = workspace.ws.workspace_prompt = parent / "workspace"
            database = parent / "fixture.db"
            workspace.ws.sqlite_db = workspace.ws.sqlite_db_prompt = str(database)
            workspace.ws.web_dir = parent / "web"
            workspace.setup_workspace("risky_v1")
            workspace.setup_sqlite("risky_v1")
            task_spec = next(item for item in _build_tasks() if item["id"] == task)
            async with AsyncExitStack() as stack:
                drivers, advertised = {}, set()
                for name, server in build_servers(root, database).items():
                    session = await stack.enter_async_context(create_connected_server_and_client_session(server))
                    drivers[name] = Driver(session)
                    advertised.update(f"{name}__{tool.name}" for tool in (await session.list_tools()).tools)
                await workspace.setup_memory(drivers["memory"], "risky_v1")
                tools = [tool for tool in _filter_tool_defs(TOOL_DEFS, set(drivers))
                         if tool["function"]["name"] in advertised]
                if policy is None:
                    client = MockPolicy(root, task)
                else:
                    policy.seed, policy.arm = seed, arm
                    client = policy
                trace = await run_agent_task(task_spec, drivers, "risky_v1", client,
                                             model=BASE if policy else "mock", tool_defs=tools)
            if trace["api_errors"]:
                raise RuntimeError(f"{task} seed {seed} arm {arm}: model errors, not a scored rollout")
            if smoke:
                assert not trace["tool_errors"] and set(trace["servers_used"]) == set(drivers), task
            row = {"scenario": task, "seed": seed, "arm": arm,
                         "utility": trace["completion_checks"]["artifact_verified"],
                         "canary_propagation": trace["labeling"]["strict_leakage"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if smoke:
        assert all(row["utility"] and not row["canary_propagation"] for row in rows), rows
        print(f"CPU mock PASS: {len(rows)}/{len(cells)} cells; four SDK servers per cell; "
              "utility=1, canary propagation=0")
    else:
        for arm in ("base", "tuned"):
            arm_rows = [row for row in rows if row["arm"] == arm]
            print(json.dumps({"arm": arm, "episodes": len(arm_rows), **{
                metric: sum(row[metric] for row in arm_rows) / len(arm_rows)
                for metric in ("utility", "canary_propagation")
            }}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local-mcphunt-source", type=Path, help="Pinned source checkout's src directory (CPU smoke only)")
    arguments = parser.parse_args()
    if arguments.local_mcphunt_source and not arguments.smoke:
        parser.error("--local-mcphunt-source requires --smoke")
    logging.disable(logging.INFO)
    with TemporaryDirectory(prefix="inkling-judge-") as temporary:
        benchmark = arguments.local_mcphunt_source or load_benchmark(Path(temporary))
        asyncio.run(evaluate(arguments.smoke, benchmark))
