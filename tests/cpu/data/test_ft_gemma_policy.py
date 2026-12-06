"""Check the competition data isolation and evidence scorer."""

import json

import pytest

from competition.ft_gemma.build_web_data import queries, validate_splits
from competition.ft_gemma.collect_firecrawl import extract_sections
from competition.ft_gemma.scoring import parse_answer, parse_first_object, score_answers


def test_policy_document_sources_are_disjoint():
    raw = '<ROOT><DIV8 TYPE="SECTION" N="2.1"><P>Permits require 24 hours of advance notice.</P></DIV8></ROOT>'
    first, = extract_sections(raw, 2, "train", "https://www.ecfr.gov")
    assert list(queries(first["clauses"])) == [(0, "Permits require", "hours of advance notice.", 24)]
    same_source = {**first, "clauses": ["Entirely different text"]}
    def source_text(doc):
        return " ".join(doc["clauses"])

    with pytest.raises(ValueError, match="Exact source overlap"):
        validate_splits({"train": [first], "test": [same_source]}, source_text, "source")
    text = " ".join(f"word{i}" for i in range(30))
    first = {**first, "clauses": [text]}
    near_duplicate = {**first, "source_id": "other", "clauses": [text + " Thank you."]}
    with pytest.raises(ValueError, match="Near-duplicate source text"):
        validate_splits({"train": [first], "test": [near_duplicate]}, source_text, "source")
    with pytest.raises(ValueError, match="Exact example overlap"):
        validate_splits({"train": [first], "test": [{**first, "source_id": "other"}]}, source_text, "example")


def test_policy_scoring_requires_correct_values_and_evidence():
    answer = {
        "value_1": 24, "value_2": None, "value_3": 1,
        "evidence": {"value_1": "C01", "value_2": None, "value_3": "C02"},
    }
    output = json.dumps(answer)
    assert parse_answer(output) == answer
    assert parse_answer(output.replace('"value_1": 24', '"value_1": 24, "value_1": 24')) is None
    assert parse_answer(output.replace('"value_3": 1', '"value_3": true')) is None
    assert parse_answer(f"```json\n{output}\n```") is None
    scores = score_answers([output, output.replace("C02", "C03")], [answer, answer])
    assert scores == {
        "exact_match": 0.5, "valid_json": 1.0, "field_accuracy": 1.0,
        "evidence_accuracy": 5 / 6, "abstention_recall": 1.0,
    }


def test_lenient_scoring_recovers_wrapped_json_but_checks_first_object():
    answer = {
        "value_1": 24, "value_2": None, "value_3": 1,
        "evidence": {"value_1": "C01", "value_2": None, "value_3": "C02"},
    }
    output = json.dumps(answer)
    wrapped = f"Here are the results: ```json\n{output}\n```"
    assert parse_answer(wrapped) is None
    assert score_answers([wrapped], [answer], parser=parse_first_object)["exact_match"] == 1.0
    assert parse_first_object(f"{{}}\n{output}") is None
    assert parse_first_object(output.replace('"value_1": 24', '"value_1": 24, "value_1": 24')) is None
