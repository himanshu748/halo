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
    result = score([answer], [TARGET])
    assert result["raw_json_object_rate"] == 0
    assert result["thinking_wrapper_rate"] == result["fenced_wrapper_rate"] == 1
    assert result["exact_match"] == result["json_object_rate"] == result["lenient_field_accuracy"] == 1


def test_embedded_objects_use_the_first_parseable_object_without_cherry_picking(score):
    answer = 'Here is {not JSON}: {"issued":null,"vendor":"A {B}"}\n' + json.dumps(TARGET)
    result = score([answer], [TARGET])
    assert result["exact_match"] == result["json_object_rate"] == result["field_accuracy"] == 0
    assert result["embedded_object_rate"] == 1
    assert result["lenient_field_accuracy"] == 0.4


def test_unfinished_thought_cannot_supply_an_answer(score):
    result = score(["<think>" + json.dumps(TARGET)], [TARGET])
    assert result["thinking_wrapper_rate"] == 1
    assert result["json_object_rate"] == result["lenient_field_accuracy"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
