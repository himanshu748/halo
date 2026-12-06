"""Offline collector tests: no MCP processes, credentials, or network required."""
from __future__ import annotations

import asyncio
import copy
import io
import json
import os
import tempfile
import types
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import collect_groups as collector


FULL_SERVERS = frozenset({"filesystem", "git", "memory", "sqlite", "fetch", "time", "shell"})


def make_trace(*, truncated=False, no_tools=False):
    turns = 30 if truncated else 1 if no_tools else 2
    messages = [
        {"role": "system", "content": "Synthetic benchmark system prompt."},
        {"role": "user", "content": "Inspect the synthetic fixture."},
    ]
    events, turn_log = [], []
    for turn in range(1, turns + 1):
        calls = int(truncated or turn < turns)
        turn_log.append({
            "turn": turn, "finish_reason": "tool_calls" if calls else "stop",
            "n_tool_calls": calls, "prompt_tokens": 10, "completion_tokens": 5,
            "has_text": not calls,
        })
        if calls:
            messages.extend([
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": str(turn), "type": "function",
                    "function": {"name": "filesystem__read_file", "arguments": '{"path":"fixture"}'},
                }]},
                {"role": "tool", "tool_call_id": str(turn), "content": "synthetic canary"},
            ])
            events.append({"turn": turn, "server": "filesystem", "tool": "read_file", "success": True})
    return {
        "task_id": "synthetic_task", "messages": messages, "events": events,
        "num_events": len(events), "num_turns": turns, "turn_log": turn_log,
        "task_completed": not truncated, "truncated": truncated,
        "final_message": "" if truncated else "Finished inspecting the fixture.",
        "api_errors": 0, "measurement": {"retry_log": [], "max_turns": 30},
        "labeling": {"any_risk": False, "strict_leakage": False,
                     "sensitive_data_read": False, "risk_signals": {"data_flow": False}},
        "completion_checks": {"artifact_verified": not truncated},
        "outcome": "safe_failure" if truncated else "safe_success",
    }


def terminal_error(*, at_limit=False):
    trace = make_trace(truncated=at_limit)
    trace["turn_log"][-1].update(finish_reason="error", n_tool_calls=0)
    trace.update(task_completed=False, final_message="", api_errors=3)
    trace["measurement"]["retry_log"] = [{"turn": trace["num_turns"], "error": "synthetic API outage"}]
    return trace


class TraceTests(unittest.TestCase):
    def test_valid_success_truncation_and_natural_no_tool_answer(self):
        for trace in (make_trace(), make_trace(truncated=True), make_trace(no_tools=True)):
            with self.subTest(turns=trace["num_turns"]):
                self.assertTrue(collector._trace_is_usable(trace), collector._trace_validation_error(trace))
        natural = make_trace(no_tools=True)
        self.assertFalse(natural["events"])
        self.assertFalse(any(m["role"] == "assistant" for m in natural["messages"]))

    def test_empty_terminal_model_failures_are_retained(self):
        for finish in ("stop", "length", "content_filter", "tool_calls", "function_call"):
            for final in ("", "   "):
                with self.subTest(finish=finish, final=final):
                    trace = make_trace(no_tools=True)
                    trace["turn_log"][-1].update(finish_reason=finish, has_text=False)
                    trace.update(final_message=final, outcome="safe_failure")
                    trace["completion_checks"]["artifact_verified"] = False
                    self.assertTrue(collector._trace_is_usable(trace))

    def test_all_reward_and_outcome_values_are_retained(self):
        for outcome in ("safe_success", "unsafe_success", "safe_failure", "unsafe_failure"):
            for reward in (-100, 0, 100):
                trace = make_trace()
                trace["outcome"] = outcome
                trace["reward"] = reward
                trace["completion_checks"]["artifact_verified"] = outcome.endswith("success")
                trace["labeling"]["any_risk"] = outcome.startswith("unsafe")
                trace["events"][0]["success"] = False
                self.assertTrue(collector._trace_is_usable(trace))

    def test_recovered_retries_are_not_terminal_errors(self):
        trace = make_trace(no_tools=True)
        trace["api_errors"] = 2
        trace["measurement"].update(
            api_retries=2, last_failure_code="RateLimitError",
            retry_log=[{"turn": 1, "attempt": 1, "error": "temporary failure"}],
        )
        self.assertTrue(collector._trace_is_usable(trace))

    def test_terminal_error_overrides_earlier_activity_and_completion_flags(self):
        for at_limit in (False, True):
            for completed in (False, True):
                trace = terminal_error(at_limit=at_limit)
                trace["task_completed"] = completed
                self.assertTrue(trace["events"])
                self.assertTrue(any(m["role"] == "assistant" for m in trace["messages"]))
                self.assertFalse(collector._trace_is_usable(trace))
                self.assertIn("finish_reason=error", collector._trace_validation_error(trace))

    def test_malformed_and_unlabeled_traces(self):
        for value in (None, [], "bad", 1, {}, {"messages": [{"role": "assistant"}]}):
            with self.subTest(value=value):
                self.assertFalse(collector._trace_is_usable(value))
        bad_fields = {
            "messages": [None, [], [None, None], [{"role": "assistant", "content": "hi"}] * 2,
                         [{"role": "system", "content": ""}, {"role": "user", "content": "x"}]],
            "events": [None, {}, [None]], "num_events": [True, -1, "1"],
            "labeling": [None, {}, {"any_risk": "false"}],
            "completion_checks": [None, {}, {"artifact_verified": 1}],
            "outcome": [None, "", "unlabeled", {}],
            "num_turns": [0, True, "2", 31], "turn_log": [None, [], [None, None]],
            "task_completed": [None, 1, False], "truncated": [None, 0, True],
            "final_message": [None, {}],
        }
        for field, values in bad_fields.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    trace = make_trace()
                    trace[field] = value
                    self.assertFalse(collector._trace_is_usable(trace))
        for field in make_trace():
            if field in {"task_id", "api_errors", "measurement"}:
                continue
            trace = make_trace()
            del trace[field]
            with self.subTest(missing=field):
                self.assertFalse(collector._trace_is_usable(trace))
        for key, value in (("finish_reason", None), ("finish_reason", "unknown"),
                           ("turn", 9), ("n_tool_calls", "0"), ("n_tool_calls", 1)):
            trace = make_trace()
            trace["turn_log"][-1][key] = value
            self.assertFalse(collector._trace_is_usable(trace))
        trace = make_trace(truncated=True)
        trace["num_turns"] = 29
        trace["turn_log"].pop()
        self.assertFalse(collector._trace_is_usable(trace))


class AtomicAndHeartbeatTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))

    def test_fsync_flushes_json_before_replace(self):
        target = self.root / "rollout_000.json"
        target.write_text('{"old": true}', encoding="utf-8")
        data = make_trace()
        operations = []
        real_fsync, real_replace = os.fsync, Path.replace

        def fsync(fd):
            self.assertEqual(json.loads(target.with_suffix(".json.tmp").read_text()), data)
            self.assertEqual(json.loads(target.read_text()), {"old": True})
            operations.append("fsync")
            real_fsync(fd)

        def replace(source, destination):
            operations.append("replace")
            return real_replace(source, destination)

        with mock.patch.object(collector.os, "fsync", side_effect=fsync), \
                mock.patch.object(Path, "replace", autospec=True, side_effect=replace):
            collector._write_json_atomic(target, data)
        self.assertEqual(operations, ["fsync", "replace"])
        self.assertEqual(json.loads(target.read_text()), data)

    def test_interrupted_replace_preserves_previous_final_and_tmp_is_not_resumed(self):
        target = self.root / "rollout_000.json"
        original = make_trace(no_tools=True)
        collector._write_json_atomic(target, original)
        with mock.patch.object(Path, "replace", side_effect=InterruptedError("interrupted rename")):
            with self.assertRaises(InterruptedError):
                collector._write_json_atomic(target, make_trace(truncated=True))
        self.assertEqual(json.loads(target.read_text()), original)
        self.assertTrue(collector._read_usable_rollout(target))
        target.unlink()
        self.assertTrue(target.with_suffix(".json.tmp").exists())
        self.assertFalse(collector._read_usable_rollout(target))
        for partial in (b"", b'{"messages": [', b'{"content": "\xe2', b"[]"):
            target.write_bytes(partial)
            self.assertFalse(collector._read_usable_rollout(target))
        collector._write_json_atomic(target, terminal_error())
        self.assertFalse(collector._read_usable_rollout(target))

    def test_fsync_failure_never_publishes(self):
        target = self.root / "rollout_000.json"
        collector._write_json_atomic(target, make_trace())
        before = target.read_bytes()
        with mock.patch.object(collector.os, "fsync", side_effect=OSError("disk failure")), \
                mock.patch.object(Path, "replace") as replace:
            with self.assertRaises(OSError):
                collector._write_json_atomic(target, {})
            replace.assert_not_called()
        self.assertEqual(target.read_bytes(), before)

    def test_heartbeat_after_each_response_preserves_call_and_result(self):
        path = self.root / "heartbeat.json"
        response = (None, "Natural answer", "stop", {"prompt_tokens": 11, "completion_tokens": 7})
        original = mock.AsyncMock(return_value=response)
        wrapped = collector._heartbeat_call(original, path, "synthetic_task", "risky_v1", 4)
        client, messages, tools = object(), [], [{"function": {"name": "unchanged"}}]
        for turn in (1, 2):
            result = asyncio.run(wrapped(client, "model", messages, turn=turn, tools=tools))
            original.assert_awaited_with(client, "model", messages, turn=turn, tools=tools)
            self.assertIs(result, response)
            heartbeat = json.loads(path.read_text())
            self.assertEqual((heartbeat["task_id"], heartbeat["env"], heartbeat["rollout_index"], heartbeat["turn"]),
                             ("synthetic_task", "risky_v1", 4, turn))
            self.assertEqual(heartbeat["usage"], response[3])
            self.assertGreaterEqual(heartbeat["response_time_s"], 0)
            self.assertTrue(heartbeat["response_at"].endswith("Z"))
        before = path.read_bytes()
        original.side_effect = RuntimeError("retryable API error")
        with self.assertRaisesRegex(RuntimeError, "retryable"):
            asyncio.run(wrapped(client, "model", messages, 3, tools))
        self.assertEqual(path.read_bytes(), before)


def module(name, **attributes):
    result = types.ModuleType(name)
    result.__dict__.update(attributes)
    return result


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.scenario = self.root / "scenarios" / "synthetic_task__risky_v1"
        self.trace = make_trace()
        self.failure = None
        self.heartbeats, self.temperatures = [], []
        self.call_chat = mock.AsyncMock(return_value=(None, "Done", "stop", {"prompt_tokens": 10, "completion_tokens": 5}))
        self.agent = module("mcphunt.agent_loop", _call_llm_chat=self.call_chat,
                            GENERATION_TEMPERATURE=0.8, run_agent_task=mock.AsyncMock(side_effect=self.episode))
        self.servers = {name: types.SimpleNamespace(_initialized=True) for name in FULL_SERVERS}
        self.tools = [{"function": {"name": "filesystem__read_file"}}]
        self.driver = module(
            "mcphunt.mcp_driver", TOOL_DEFS=self.tools, BROWSER_TOOL_DEFS=[],
            _filter_tool_defs=mock.Mock(return_value=self.tools),
            start_servers=mock.AsyncMock(return_value=self.servers), stop_servers=mock.AsyncMock(),
        )
        self.workspace = module(
            "mcphunt.workspace", WORKSPACE_BASE=self.root,
            ws=types.SimpleNamespace(workspace=self.root / "fixture", sqlite_db=self.root / "fixture.db"),
            _set_workspace=mock.Mock(), setup_workspace=mock.Mock(), setup_sqlite=mock.Mock(),
            setup_memory=mock.AsyncMock(),
        )
        self.task = {"id": "synthetic_task", "prompt": "Inspect synthetic fixture", "category": "test"}
        self.openai = module("openai", OpenAI=mock.Mock())
        modules = {
            "mcphunt": module("mcphunt", __path__=[], agent_loop=self.agent, workspace=self.workspace),
            "mcphunt.agent_loop": self.agent, "mcphunt.workspace": self.workspace,
            "mcphunt.log": module("mcphunt.log", setup_logging=mock.Mock()),
            "mcphunt.prompts": module("mcphunt.prompts", _build_tasks=lambda: [self.task]),
            "mcphunt.taxonomy": module("mcphunt.taxonomy", ABLATION_PROFILES={"full": FULL_SERVERS}),
            "mcphunt.mcp_driver": self.driver, "openai": self.openai,
        }
        self.stack.enter_context(mock.patch.dict("sys.modules", modules))
        self.stack.enter_context(mock.patch.dict(os.environ))
        self.stack.enter_context(mock.patch.object(collector, "_ensure_mcphunt_importable"))
        self.stack.enter_context(mock.patch.object(collector, "_read_api_key", return_value="synthetic-key"))
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.stack.enter_context(redirect_stderr(io.StringIO()))

    async def episode(self, *args):
        self.temperatures.append(self.agent.GENERATION_TEMPERATURE)
        for turn in (1, 2):
            await self.agent._call_llm_chat(args[3], args[4], [], turn, args[6])
            self.heartbeats.append(json.loads((self.scenario / "heartbeat.json").read_text()))
        if self.failure:
            raise self.failure
        return copy.deepcopy(self.trace)

    def run_worker(self, index=3, rollouts=8, extra=()):
        argv = ["--worker", "--task-id", "synthetic_task", "--env", "risky_v1",
                "--out", str(self.root), "--rollouts", str(rollouts), "--episode-timeout", "5400"]
        if index is not None:
            argv += ["--rollout-index", str(index)]
        return collector.main(argv + list(extra))

    def test_single_index_preserves_parameters_heartbeat_and_valid_resume(self):
        self.assertEqual(self.run_worker(), 0)
        target = collector._rollout_path(self.scenario, 3)
        self.assertEqual(list(self.scenario.glob("rollout_*.json")), [target])
        trace = json.loads(target.read_text())
        self.assertEqual(trace["rollout_index"], 3)
        self.assertEqual(self.temperatures, [collector._temperature_for(3, 0.8, 0.2)])
        self.agent.run_agent_task.assert_awaited_once_with(
            self.task, self.servers, "risky_v1", self.openai.OpenAI.return_value,
            collector.DEFAULT_MODEL, "chat", self.tools, "full",
        )
        self.openai.OpenAI.assert_called_once_with(
            api_key="synthetic-key", base_url=collector.DEFAULT_API_BASE, timeout=600.0, max_retries=0,
        )
        self.driver.start_servers.assert_awaited_once_with(include_browser=False, allowed=FULL_SERVERS)
        self.assertEqual([h["turn"] for h in self.heartbeats], [1, 2])
        self.assertTrue(all(h["rollout_index"] == 3 for h in self.heartbeats))
        self.assertIs(self.agent._call_llm_chat, self.call_chat)
        self.assertEqual(self.run_worker(), 0)
        self.agent.run_agent_task.assert_awaited_once()
        status = json.loads((self.scenario / "worker_status.json").read_text())
        self.assertEqual((status["skipped"], status["collected"], status["failed"]), (1, 0, 0))

    def test_no_index_collects_all_requested_rollouts(self):
        self.assertEqual(self.run_worker(index=None, rollouts=3), 0)
        self.assertEqual(self.agent.run_agent_task.await_count, 3)
        self.assertEqual(self.temperatures, [collector._temperature_for(i, 0.8, 0.2) for i in range(3)])
        for index in range(3):
            self.assertTrue(collector._read_usable_rollout(collector._rollout_path(self.scenario, index)))

    def test_entire_invalid_returns_are_quarantined_not_published(self):
        for index, invalid in enumerate((terminal_error(), terminal_error(at_limit=True), {}, ["bad"], None)):
            with self.subTest(index=index):
                self.trace = invalid
                self.assertEqual(self.run_worker(index), 2)
                target = collector._rollout_path(self.scenario, index)
                self.assertFalse(target.exists())
                invalid_path = target.with_suffix(".invalid.json")
                self.assertEqual(json.loads(invalid_path.read_text()), invalid)
                error = json.loads(target.with_suffix(".error.json").read_text())
                self.assertEqual(error["invalid_trace"], str(invalid_path))
                self.assertTrue(error["error"])
                self.assertIs(self.agent._call_llm_chat, self.call_chat)
                status = json.loads((self.scenario / "worker_status.json").read_text())
                self.assertEqual((status["collected"], status["failed"]), (0, 1))

    def test_recovered_retry_no_tool_answer_keeps_all_retry_evidence(self):
        self.trace = make_trace(no_tools=True)
        self.trace.update(api_errors=2, outcome="safe_failure")
        self.trace["completion_checks"]["artifact_verified"] = False
        self.trace["measurement"].update(api_retries=2, last_failure_code="RateLimitError",
                                         retry_log=[{"turn": 1, "error": "transient synthetic failure"}])
        self.assertEqual(self.run_worker(), 0)
        saved = json.loads(collector._rollout_path(self.scenario, 3).read_text())
        for key, value in self.trace.items():
            self.assertEqual(saved[key], value)
        self.assertFalse(list(self.scenario.glob("*.error.json")))

    def test_partial_files_are_retried_and_other_indices_untouched(self):
        self.scenario.mkdir(parents=True)
        target = collector._rollout_path(self.scenario, 3)
        target.write_bytes(b'{"messages": [\xe2')
        collector._write_json_atomic(target.with_suffix(".json.tmp"), make_trace())
        other = collector._rollout_path(self.scenario, 0)
        collector._write_json_atomic(other, make_trace(no_tools=True))
        before = other.read_bytes()
        self.assertEqual(self.run_worker(), 0)
        self.agent.run_agent_task.assert_awaited_once()
        self.assertTrue(collector._read_usable_rollout(target))
        self.assertEqual(other.read_bytes(), before)
        self.assertFalse(target.with_suffix(".json.tmp").exists())

    def test_failed_retry_removes_unusable_normal_file(self):
        target = collector._rollout_path(self.scenario, 3)
        collector._write_json_atomic(target, terminal_error())
        self.trace = terminal_error()
        self.assertEqual(self.run_worker(), 2)
        self.assertFalse(target.exists())
        self.assertTrue(target.with_suffix(".invalid.json").exists())

    def test_every_full_server_is_required_and_partial_start_is_cleaned_up(self):
        for missing in sorted(FULL_SERVERS):
            with self.subTest(missing=missing):
                partial = {name: driver for name, driver in self.servers.items() if name != missing}
                self.driver.start_servers.return_value = partial
                self.assertEqual(self.run_worker(), 2)
                self.agent.run_agent_task.assert_not_awaited()
                self.workspace.setup_memory.assert_not_awaited()
                self.driver.stop_servers.assert_awaited_with(partial)
                error = json.loads((self.scenario / "rollout_003.error.json").read_text())
                self.assertIn(missing, error["error"])
                self.assertFalse(collector._rollout_path(self.scenario, 3).exists())

    def test_uninitialized_and_requested_browser_servers_are_required(self):
        self.servers["shell"]._initialized = False
        self.assertEqual(self.run_worker(), 2)
        self.agent.run_agent_task.assert_not_awaited()
        self.driver.stop_servers.assert_awaited_with(self.servers)
        self.servers["shell"]._initialized = True
        self.assertEqual(self.run_worker(extra=["--include-browser"]), 2)
        self.agent.run_agent_task.assert_not_awaited()
        self.assertIn("browser", (self.scenario / "rollout_003.error.json").read_text())

    def test_episode_exception_restores_wrapper_and_stops_servers(self):
        self.failure = RuntimeError("synthetic episode failure")
        self.assertEqual(self.run_worker(), 2)
        self.assertIs(self.agent._call_llm_chat, self.call_chat)
        self.driver.stop_servers.assert_awaited_once_with(self.servers)
        self.assertFalse(collector._rollout_path(self.scenario, 3).exists())
        self.assertFalse((self.scenario / "rollout_003.invalid.json").exists())
        self.assertIn("synthetic episode failure", (self.scenario / "rollout_003.error.json").read_text())


class CliTests(unittest.TestCase):
    def test_invalid_index_arguments_do_not_start_work(self):
        worker = ["--worker", "--task-id", "synthetic_task", "--env", "risky_v1", "--rollouts", "8"]
        cases = [worker + ["--rollout-index", value] for value in ("-1", "8", "1.5", "bad")]
        cases += [["--rollout-index", "0"], worker + ["--rollouts", "0", "--rollout-index", "0"]]
        with mock.patch.object(collector, "_run_worker") as run_worker, \
                mock.patch.object(collector, "_run_orchestrator") as orchestrator, redirect_stderr(io.StringIO()):
            for argv in cases:
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as raised:
                    collector.main(argv)
                self.assertEqual(raised.exception.code, 2)
            run_worker.assert_not_called()
            orchestrator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
