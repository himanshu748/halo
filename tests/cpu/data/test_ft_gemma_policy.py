"""Check the competition data isolation and evidence scorer."""

import json
import random

import pytest

from competition.ft_gemma.generate_data import audit_splits, build_row, source_splits
from competition.ft_gemma.scoring import parse_answer, score_answers


def test_policy_document_sources_are_disjoint():
    splits = source_splits()
    assert len(set().union(*map(set, splits.values()))) == sum(map(len, splits.values()))
    first = build_row("photography", ["Studio", "Portrait", "Print"], 0, 0, random.Random(0))
    same_source = {**first, "document": "Entirely different text"}
    with pytest.raises(ValueError, match="Exact overlap"):
        audit_splits({"train": [first], "test": [same_source]})
    near_duplicate = {**first, "source_id": "other", "document": first["document"] + " Thank you."}
    with pytest.raises(ValueError, match="Near duplicate"):
        audit_splits({"train": [first], "test": [near_duplicate]})


def test_policy_scoring_requires_correct_values_and_evidence():
    answer = {
        "notice_hours": 24, "refund_percent": None, "reschedules": 1,
        "evidence": {"notice_hours": "C01", "refund_percent": None, "reschedules": "C02"},
    }
    output = json.dumps(answer)
    assert parse_answer(output) == answer
    assert parse_answer(output.replace('"notice_hours": 24', '"notice_hours": 24, "notice_hours": 24')) is None
    assert parse_answer(output.replace('"reschedules": 1', '"reschedules": true')) is None
    assert parse_answer(f"```json\n{output}\n```") is None
    scores = score_answers([output, output.replace("C02", "C03")], [answer, answer])
    assert scores == {
        "exact_match": 0.5, "valid_json": 1.0, "field_accuracy": 1.0,
        "evidence_accuracy": 5 / 6, "abstention_recall": 1.0,
    }
