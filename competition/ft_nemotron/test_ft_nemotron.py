"""Unit tests for the ft-nemotron analytical SQLite benchmark and verifier."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schemas import EVAL_DOMAINS, TRAIN_DOMAINS
from tasks import build_tasks_for_domains
from verifier import compare_results, execute_readonly_sql, extract_sql


def test_disjoint_train_eval_domains() -> None:
    tr_ids = {d.domain_id for d in TRAIN_DOMAINS}
    ev_ids = {d.domain_id for d in EVAL_DOMAINS}
    assert len(tr_ids) == 24
    assert len(ev_ids) == 10
    assert not (tr_ids & ev_ids)

    tr_tables = {t for d in TRAIN_DOMAINS for t in (d.entity_table, d.parent_table, d.child_a_table, d.child_b_table)}
    ev_tables = {t for d in EVAL_DOMAINS for t in (d.entity_table, d.parent_table, d.child_a_table, d.child_b_table)}
    assert not (tr_tables & ev_tables)

    tr_entities = {n for d in TRAIN_DOMAINS for n in d.entity_names}
    ev_entities = {n for d in EVAL_DOMAINS for n in d.entity_names}
    assert not (tr_entities & ev_entities)


def test_extract_sql_handles_think_and_fences() -> None:
    raw = "<think>Check NOT IN trap</think>\n```sql\nSELECT 1 AS a;\n```\nDone."
    assert extract_sql(raw) == "SELECT 1 AS a;"

    unclosed = "```sql\nWITH x AS (SELECT 1) SELECT * FROM x;\n```<think>cut off"
    assert extract_sql(unclosed) == "WITH x AS (SELECT 1) SELECT * FROM x;"


def test_readonly_guard_blocks_mutations() -> None:
    res = execute_readonly_sql("CREATE TABLE t (x INT);", "INSERT INTO t VALUES (1);", "DROP TABLE t;")
    assert not res.ok
    assert res.error == "non_select_statement"


def test_all_eval_reference_queries_execute_and_match() -> None:
    eval_tasks = build_tasks_for_domains(EVAL_DOMAINS, variants_per_family=2, base_db_seed=90000)
    assert len(eval_tasks) == 200
    for t in eval_tasks:
        res = execute_readonly_sql(t.schema_sql, t.seed_sql, t.reference_sql)
        assert res.ok, f"Failed {t.task_id}: {res.error}"
        assert len(res.rows) > 0, f"Empty output for {t.task_id}"
        cmp = compare_results(res, res)
        assert cmp["exact_exec_match"]


if __name__ == "__main__":
    test_disjoint_train_eval_domains()
    test_extract_sql_handles_think_and_fences()
    test_readonly_guard_blocks_mutations()
    test_all_eval_reference_queries_execute_and_match()
    print("All ft-nemotron unit tests passed!")
