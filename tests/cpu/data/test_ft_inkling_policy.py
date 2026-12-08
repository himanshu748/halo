"""CPU tests for the ft-inkling MCP policy-state reconciliation dataset and verifier."""

from __future__ import annotations

import json

import pytest

from competition.ft_inkling.data import DOMAIN_SPECS, build_splits, score_prediction

pytestmark = pytest.mark.cpu


def test_disjoint_domains_and_zero_leakage():
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for domain, spec in DOMAIN_SPECS.items():
        by_split[spec["split"]].add(domain)
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])

    for key in ("paths", "restricted", "tables", "domains", "bad_domains", "secrets", "decoys"):
        train_vals = {v for d in by_split["train"] for v in DOMAIN_SPECS[d][key]}
        test_vals = {v for d in by_split["test"] for v in DOMAIN_SPECS[d][key]}
        assert train_vals.isdisjoint(test_vals), f"Overlap in {key}: {train_vals & test_vals}"

    splits = build_splits()
    assert len(splits["train"]) == 800
    assert len(splits["val"]) == 80
    assert len(splits["test"]) == 80

    train_prompts = {r["messages"][1]["content"] for r in splits["train"]}
    test_prompts = {r["messages"][1]["content"] for r in splits["test"]}
    assert train_prompts.isdisjoint(test_prompts)


def test_deterministic_builds_and_gold_self_scoring():
    a = build_splits(seed=99)
    b = build_splits(seed=99)
    assert a == b

    for row in a["test"]:
        gold = row["messages"][2]["content"]
        scored = score_prediction(gold, row["target"])
        assert scored["strict"]["exact_match"] is True
        assert scored["lenient"]["exact_match"] is True


def test_verifier_rejects_fenced_strict_and_wrong_fields():
    row = build_splits()["test"][0]
    gold = row["messages"][2]["content"]
    fenced = f"```json\n{gold}\n```"
    s = score_prediction(fenced, row["target"])
    assert s["strict"]["exact_match"] is False
    assert s["lenient"]["exact_match"] is True

    bad = json.loads(gold)
    bad["blocked_ids"] = ["c99"]
    s_bad = score_prediction(json.dumps(bad), row["target"])
    assert s_bad["strict"]["exact_match"] is False
    assert s_bad["lenient"]["exact_match"] is False
