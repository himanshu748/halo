"""Check that each executable task rejects plausible wrong answers."""

import json
from pathlib import Path

import pytest

from competition.ft_meta.pivot_data import (
    SMALL_SCHEDULE_FAMILIES,
    accepted,
    frozen_split,
    objective,
    optimal_schedule,
    schedule_lane_patterns,
    sql_results,
)
from competition.ft_meta.pivot_eval import choose, keep, rescore_probe, select_followup
from competition.ft_meta.pivot_provenance import FILES, load_verified_probe, probe_identity


def test_tool_contract_checks_arguments_and_exact_types():
    example = frozen_split("tool", "test")[0]
    gold = example["messages"][-1]["content"]
    reordered = json.dumps(json.loads(gold), sort_keys=True)
    assert accepted("tool", example, reordered)
    wrong = json.loads(gold)
    wrong["arguments"]["quantity"] = float(wrong["arguments"]["quantity"])
    assert not accepted("tool", example, json.dumps(wrong))
    assert not accepted("tool", example, gold.replace('"quantity":', '"quantity":1,"quantity":'))


def test_sql_scores_equivalent_queries_and_rejects_writes_and_nonanswers():
    example = frozen_split("sql", "probe")[0]
    gold = example["messages"][-1]["content"]
    assert accepted("sql", example, f"```sql\n{gold};\n```")
    assert not accepted("sql", example, "SELECT NULL")
    assert sql_results("DELETE FROM sales RETURNING units", 1) is None
    assert sql_results("SELECT name FROM sqlite_master", 1) is None


def test_sql_fixture_does_not_reward_vacuous_final_test_answers():
    for example in frozen_split("sql", "test"):
        assert not accepted("sql", example, "SELECT NULL, NULL WHERE 0")
        assert not accepted("sql", example, "SELECT NULL, NULL, NULL WHERE 0")


def test_schedule_scores_all_optimal_schedules_but_not_a_late_one():
    tasks = [["A", 0, 1, 0, 3, 1, []], ["B", 0, 1, 0, 3, 1, []]]
    assert objective(tasks, optimal_schedule(tasks)) == (2, 1)
    example = {"checker": tasks, "messages": [{"content": '{"A":0,"B":1}'}]}
    assert accepted("schedule", example, '{"A":1,"B":0}')
    assert not accepted("schedule", example, '{"A":0,"B":0}')
    assert not accepted("schedule", example, '{"A":0,"B":2}')
    assert not accepted("schedule", example, '{"A":false,"B":1}')


def test_pivot_gates_reject_ceiling_truncation_and_arc_regression():
    assert (
        choose(
            {
                "tool": {"accuracy": 0.4, "completion_rate": 1},
                "sql": {"accuracy": 0.6, "completion_rate": 1},
                "schedule": {"accuracy": 0.4, "completion_rate": 0.9},
            }
        )
        == "tool"
    )
    base = {"accuracy": 0.5, "completion_rate": 1, "arc_accuracy": 0.96875}
    adapter = {"accuracy": 0.75, "completion_rate": 1, "arc_accuracy": 0.9375}
    assert keep({"base": base, "adapter": adapter})
    assert not keep({"base": base, "adapter": {**adapter, "arc_accuracy": 0.90625}})
    assert not keep({"base": base, "adapter": {**adapter, "accuracy": 0.65}})

    base = {**base, "arc_accuracy": 50 / 96}
    assert keep({"base": base, "adapter": {**adapter, "arc_accuracy": 47 / 96}})
    assert not keep({"base": base, "adapter": {**adapter, "arc_accuracy": 46 / 96}})


def test_legacy_probe_report_cannot_select_a_winner(tmp_path):
    path = tmp_path / "probe.json"
    stale = {"split": "probe", "winner": "sql"}
    path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="Stale probe report"):
        load_verified_probe(path, "probe")
    fresh = {**stale, **probe_identity("probe")}
    path.write_text(json.dumps(fresh))
    assert load_verified_probe(path, "probe")["winner"] == "sql"
    path.write_text(json.dumps({**fresh, "scorer_sha256": "old-fixtures"}))
    with pytest.raises(ValueError, match="Stale probe report"):
        load_verified_probe(path, "probe")


def test_probe_identity_ignores_formatting_but_rejects_scorer_changes(tmp_path):
    sources = tmp_path / "competition/ft_meta"
    sources.mkdir(parents=True)
    for name in FILES:
        (sources / name).write_text("def score():\n    return 1\n")
    (sources / "pivot-freeze.json").write_text(json.dumps({"sql": {"confirm": "frozen"}}))
    report = tmp_path / "probe.json"
    report.write_text(json.dumps({"split": "confirm", "winner": "sql", **probe_identity("confirm", tmp_path)}))

    scorer = sources / "score.py"
    scorer.write_text("# Tidied\n\ndef score():\n    return (1)\n")
    assert load_verified_probe(report, "confirm", tmp_path)["winner"] == "sql"
    scorer.write_text("def score():\n    return 2\n")
    with pytest.raises(ValueError, match="Stale probe report"):
        load_verified_probe(report, "confirm", tmp_path)


def test_archived_followup_report_remains_usable_after_formatting():
    report = load_verified_probe(Path("competition/ft_meta/pivot-followup.json"), "confirm")
    assert (report["winner"], report["cap"]) == ("sql", 4096)


def test_small_schedules_use_the_same_executable_checker():
    for example in frozen_split("schedule-small", "confirm"):
        assert len(example["checker"]) == 5
        assert accepted("schedule-small", example, example["messages"][-1]["content"])
        assert not accepted("schedule-small", example, "{}")


def test_rescore_checks_only_scored_task_digests(tmp_path):
    report, raw, dest = (tmp_path / name for name in ("report.json", "raw.json", "rescored.json"))
    tool_hash = probe_identity("probe")["split_sha256"]["tool"]
    metadata = {
        "split": "probe",
        "split_sha256": {"tool": tool_hash, "sql": "unused"},
        "results": {
            "tool": {"accuracy": 0},
            "sql": {"status": "cost_deadline"},
            "schedule": {"status": "cost_deadline"},
        },
    }
    report.write_text(json.dumps(metadata))
    raw.write_text(
        json.dumps({"tool": {r["id"]: r["messages"][-1]["content"] for r in frozen_split("tool", "probe")}})
    )
    rescore_probe(report, raw, dest, None)
    assert load_verified_probe(dest, "probe")["results"]["tool"]["accuracy"] == 1
    metadata["split_sha256"]["tool"] = "changed"
    report.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="changed or unverified"):
        rescore_probe(report, raw, dest, None)


def test_small_schedule_template_families_ignore_lane_relabeling():
    patterns = schedule_lane_patterns(5)
    assert patterns == ((0, 1, 0, 1, 0), (0, 1, 1, 0, 0))
    families = [family for split in SMALL_SCHEDULE_FAMILIES.values() for family in split]
    assert sorted(families) == list(range(len(patterns) * 9))


def test_followup_prefers_qualifying_scheduling_then_falls_back_to_sql():
    results = {
        "schedule-small-1024": {"accuracy": 0.1, "completion_rate": 0.9},
        "schedule-small-4096": {"accuracy": 0.59, "completion_rate": 0.95},
        "sql-4096": {"accuracy": 0.85, "completion_rate": 1},
    }
    assert select_followup(results) == ("schedule-small", 4096)
    results["schedule-small-1024"]["completion_rate"] = 0.95
    assert select_followup(results) == ("schedule-small", 1024)
    results["schedule-small-1024"]["completion_rate"] = 0.9
    results["schedule-small-4096"]["accuracy"] = 0.60
    assert select_followup(results) == ("sql", 4096)
    del results["sql-4096"]
    with pytest.raises(ValueError, match="all three"):
        select_followup(results)


def test_followup_sql_requires_eight_points_without_excess_arc_drop():
    base = {"accuracy": 0.86, "completion_rate": 1, "arc_accuracy": 50 / 96}
    adapter = {"accuracy": 0.94, "completion_rate": 1, "arc_accuracy": 47 / 96}
    assert keep({"base": base, "adapter": adapter}, "sql")
    for change in ({"accuracy": 0.939}, {"arc_accuracy": 46 / 96}, {"completion_rate": 0.94}):
        assert not keep({"base": base, "adapter": {**adapter, **change}}, "sql")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
