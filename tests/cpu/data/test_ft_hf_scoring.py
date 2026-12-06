import importlib
import json
from pathlib import Path

import pytest

TARGET = {"vendor": "A {B}", "reference": "X-42", "issued": None, "currency": "EUR", "total": "2.10"}


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "competition" / "ft_hf"))
    return importlib.import_module("scoring").extraction_scores


def test_thinking_and_json_fence_are_removed_before_strict_scoring(score):
    answer = '<think>{"vendor":"not the answer"}</think>\n```json\n' + json.dumps(TARGET) + "\n```"
    result = score([answer], [TARGET], [""])
    assert result["raw_json_object_rate"] == 0
    assert result["thinking_wrapper_rate"] == result["fenced_wrapper_rate"] == 1
    assert result["exact_match"] == result["json_object_rate"] == result["lenient_field_accuracy"] == 1


def test_embedded_objects_use_the_first_parseable_object_without_cherry_picking(score):
    answer = 'Here is {not JSON}: {"issued":null,"vendor":"A {B}"}\n' + json.dumps(TARGET)
    result = score([answer], [TARGET], [""])
    assert result["exact_match"] == result["json_object_rate"] == result["field_accuracy"] == 0
    assert result["embedded_object_rate"] == 1
    assert result["lenient_field_accuracy"] == 0.4


def test_unfinished_thought_cannot_supply_an_answer(score):
    result = score(["<think>" + json.dumps(TARGET)], [TARGET], [""])
    assert result["thinking_wrapper_rate"] == 1
    assert result["json_object_rate"] == result["lenient_field_accuracy"] == 0


@pytest.mark.parametrize("prediction", ["2024-11-09", "2024-09-11"])
def test_ambiguous_slash_dates_accept_both_iso_readings(score, prediction):
    target = {**TARGET, "issued": "2024-11-09"}
    answer = json.dumps({**TARGET, "issued": prediction})
    document = "Date of issue: 11/09/2024"
    standalone = score([answer], [target], [document])
    assert standalone["exact_match"] == standalone["field_issued"] == 1
    assert standalone["field_accuracy"] == standalone["lenient_field_accuracy"] == 1
    embedded = score(["Here is the answer: " + answer], [target], [document])
    assert embedded["exact_match"] == 0
    assert embedded["lenient_field_accuracy"] == 1


@pytest.mark.parametrize(
    ("document", "issued", "prediction"),
    [
        ("Issued 2024-11-09", "2024-11-09", "2024-09-11"),
        ("Issued 2024/11/09", "2024-11-09", "2024-09-11"),
        ("Issued 11/19/2024", "2024-11-19", "2024-19-11"),
        ("Issued 11/09/2024", "2024-11-09", "2024-11-08"),
        ("Issued 11/09/2023", "2024-11-09", "2024-09-11"),
    ],
)
def test_issue_date_scoring_does_not_accept_other_date_changes(score, document, issued, prediction):
    target = {**TARGET, "issued": issued}
    answer = json.dumps({**TARGET, "issued": prediction})
    result = score([answer], [target], [document])
    assert result["exact_match"] == result["field_issued"] == 0
    assert result["field_accuracy"] == result["lenient_field_accuracy"] == 0.8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
