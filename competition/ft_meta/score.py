"""Score handoff records and ARC choices from visible completions."""

import json
import re
from statistics import mean

from competition.ft_meta.data import FIELDS

END_OF_TURN = "<|eot|>"


def visible_answer(completion):
    *reasoning, answer = completion.removeprefix("<|start|>assistant").split("<|start|>assistant")
    if any(
        not segment.lstrip().startswith("to=self<|message|>") or not segment.endswith("<|eom|>")
        for segment in reasoning
    ):
        return ""
    answer = answer.strip().removesuffix(END_OF_TURN).lstrip()
    if answer.startswith(("to=user<|message|>", "<|message|>")):
        answer = answer.split("<|message|>", 1)[1]
    elif reasoning:
        return ""
    return answer.strip() if "<|" not in answer else ""


def completion_rate(completions):
    return mean(text.rstrip().endswith(END_OF_TURN) for text in completions)


def parse_arc_answer(answer, labels):
    match = re.fullmatch(
        r"(?:(?:the\s+)?(?:correct\s+)?answer\s*(?:is\s+|:\s*))?(?:option\s+)?"
        r"(?:\(([a-z0-9])\)|([a-z0-9]))\.?",
        answer,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    label = (match[1] or match[2]).upper()
    return label if label in labels else None


def score_arc(rows, completions):
    return {
        "arc_accuracy": mean(
            parse_arc_answer(visible_answer(text), row["choices"]["label"]) == row["answerKey"]
            for row, text in zip(rows, completions, strict=True)
        ),
        "arc_rows": len(rows),
    }


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate keys")
    return obj


def parse_handoff(answer):
    try:
        obj = json.loads(answer, object_pairs_hook=unique_object)
    except ValueError:
        return None
    if not isinstance(obj, dict) or obj.keys() != set(FIELDS):
        return None
    return obj if all(value is None or (isinstance(value, str) and value.strip()) for value in obj.values()) else None


def score_handoffs(references, completions):
    valid = exact = correct = null_correct = null_total = false_null = present_total = 0
    for gold, text in zip(references, completions, strict=True):
        predicted = parse_handoff(visible_answer(text))
        valid += predicted is not None
        exact += predicted == gold
        for field, value in gold.items():
            matches = predicted is not None and predicted[field] == value
            correct += matches
            null_total += value is None
            present_total += value is not None
            null_correct += value is None and matches
            false_null += value is not None and predicted is not None and predicted[field] is None
    return {
        "rows": len(references),
        "schema_validity": valid / len(references),
        "record_exact_match": exact / len(references),
        "field_accuracy": correct / (len(references) * len(FIELDS)),
        "abstention_recall": null_correct / null_total if null_total else None,
        "false_abstention_rate": false_null / present_total if present_total else None,
    }
