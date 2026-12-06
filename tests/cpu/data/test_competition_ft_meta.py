"""CPU checks for the competition handoff task's frozen data and exact scoring."""

import json
from pathlib import Path

import pytest

from competition.ft_meta.challenge import COUNTS, load_challenge, matched_rows, replay_rows
from competition.ft_meta.data import FIELDS, SPLITS, build_splits, write_splits
from competition.ft_meta.overlap import load_frozen, verify_splits
from competition.ft_meta.score import completion_rate, parse_handoff, score_arc, score_handoffs, visible_answer


def answer(content):
    return f" to=user<|message|>{content}<|eot|>"


def test_frozen_splits_match_generator_and_have_no_family_overlap(tmp_path):
    frozen = load_frozen(Path("competition/ft_meta/data"))
    assert frozen == build_splits()
    assert {key: len(rows) for key, rows in frozen.items()} == SPLITS
    assert len({row["id"] for rows in frozen.values() for row in rows}) == sum(SPLITS.values())
    assert all(parse_handoff(row["messages"][-1]["content"]) is not None for rows in frozen.values() for row in rows)
    verify_splits(frozen)
    write_splits(tmp_path)
    assert load_frozen(tmp_path) == frozen
    with (tmp_path / "test.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Frozen split changed"):
        load_frozen(tmp_path)


def test_load_builtin_splits_from_outside_checkout(tmp_path, monkeypatch):
    data = Path(__file__).resolve().parents[3] / "competition/ft_meta/data"
    monkeypatch.chdir(tmp_path)
    assert load_frozen(data) == build_splits()


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ("", "Exact overlap"),
        (" please", "Near overlap"),
    ],
)
def test_overlap_rejects_copied_content_even_with_new_family(edit, message):
    row = build_splits()["train"][0]
    copy = json.loads(json.dumps(row))
    copy["family"] = "unknown"
    copy["id"] = "dev-9999"
    copy["messages"][1]["content"] += edit
    with pytest.raises(ValueError, match=message):
        verify_splits({"train": [row], "dev": [copy]})


def test_overlap_rejects_shared_template_families_first():
    row = build_splits()["train"][0]
    with pytest.raises(ValueError, match="share families"):
        verify_splits({"train": [row], "dev": [row]})


def test_scoring_balances_abstention_with_invalid_outputs():
    expected = dict(zip(FIELDS, ("dispatch queue", None, "SEV-2", "check the replica lag"), strict=True))
    exact = json.dumps(expected)
    wrong = json.dumps({**expected, "severity": None})
    reasoning = " to=self<|message|>ignore<|eom|><|start|>assistant"
    assert visible_answer(reasoning + answer(exact)) == exact
    assert not visible_answer(" to=self<|message|>" + exact + "<|eom|>")
    assert parse_handoff(exact[:-1] + ', "owner": "double"}') is None
    assert parse_handoff(json.dumps({**expected, "next_action": 1})) is None
    assert score_handoffs([expected] * 3, [reasoning + answer(exact), answer(wrong), "invalid"]) == {
        "rows": 3,
        "schema_validity": 2 / 3,
        "record_exact_match": 1 / 3,
        "field_accuracy": 7 / 12,
        "abstention_recall": 2 / 3,
        "false_abstention_rate": 1 / 9,
    }


def test_handoff_schema_is_strict_across_visible_answer_formats():
    expected = dict.fromkeys(FIELDS)
    content = json.dumps(expected)
    reasoning = " to=self<|message|>private<|eom|><|start|>assistant"
    valid = [answer(content), content, content + "<|eot|>", reasoning + "<|message|>" + content + "<|eot|>"]
    invalid = [
        answer("```json\n" + content + "\n```"),
        " to=self<|message|>" + content + "<|eom|>",
        " to=tool<|message|>" + content + "<|eot|>",
        reasoning + content,
    ]
    scores = score_handoffs([expected] * (len(valid) + len(invalid)), valid + invalid)
    assert scores["schema_validity"] == scores["record_exact_match"] == 0.5


def test_completion_rate_counts_end_of_turn_separately_from_answer_validity():
    assert completion_rate([answer("invalid JSON"), answer("B") + "  ", " to=self<|message|>still thinking"]) == 2 / 3


def test_frozen_extension_is_disjoint_and_has_matched_resolution_pairs():
    original = load_frozen(Path("competition/ft_meta/data"))
    extension = {"challenge": load_challenge(), "matched-train": list(matched_rows("matched-train"))}
    assert {split: len(rows) for split, rows in extension.items()} == {k: COUNTS[k] for k in extension}
    verify_splits({**original, **extension})
    for split in ("challenge", "matched-train"):
        rows = extension[split]
        assert rows == list(matched_rows(split))
        for first, second in zip(rows[::2], rows[1::2], strict=True):
            a = parse_handoff(first["messages"][-1]["content"])
            b = parse_handoff(second["messages"][-1]["content"])
            assert sum(value is None for value in a.values()) == sum(value is None for value in b.values()) == 1
            assert sum(a[key] != b[key] for key in FIELDS) == 2


def test_replay_rejects_overlapping_arc_source_ids():
    with pytest.raises(ValueError, match="ARC train/test IDs overlap"):
        replay_rows([{"id": "same"}], [{"id": "same"}])


@pytest.mark.parametrize(
    ("completion", "correct"),
    [
        ("The answer is (B)", True),
        ("<|message|>Answer: option b.<|eot|>", True),
        (answer("B."), True),
        (answer("The correct answer is (b)."), True),
        (answer("The answer is (B) or (C)"), False),
        (answer("B is possible, but I cannot decide."), False),
        (answer("(B"), False),
        (" to=self<|message|>B<|eom|>", False),
        (answer("D"), False),
    ],
)
def test_arc_scores_unambiguous_choices_in_natural_answer_formats(completion, correct):
    rows = [{"choices": {"label": ["A", "B", "C"]}, "answerKey": "B"}]
    assert score_arc(rows, [completion]) == {"arc_accuracy": float(correct), "arc_rows": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
