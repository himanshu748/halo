"""Score grounded policy extraction with strict and lenient JSON parsing."""

import json
import re

from competition.ft_gemma.build_web_data import FIELDS


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key")
    return result


def parse_answer(text):
    try:
        answer = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return None
    if not isinstance(answer, dict) or set(answer) != {*FIELDS, "evidence"}:
        return None
    evidence = answer["evidence"]
    if not isinstance(evidence, dict) or set(evidence) != set(FIELDS):
        return None
    for field in FIELDS:
        value, label = answer[field], evidence[field]
        if value is None and label is None:
            continue
        if type(value) is not int or not isinstance(label, str) or re.fullmatch(r"C\d{2}", label) is None:
            return None
    return answer


def parse_first_object(text):
    decoder = json.JSONDecoder()
    for start in re.finditer(r"\{", text):
        try:
            _, end = decoder.raw_decode(text, start.start())
        except ValueError:
            continue
        return parse_answer(text[start.start():end])
    return None


def score_answers(outputs, expected, *, parser=parse_answer):
    if not outputs or len(outputs) != len(expected):
        raise ValueError("Expected one output per item")
    exact = valid = fields = evidence = abstained = missing = 0
    for text, gold in zip(outputs, expected, strict=True):
        answer = parser(text)
        missing += sum(gold[field] is None for field in FIELDS)
        if answer is None:
            continue
        valid += 1
        exact += answer == gold
        for field in FIELDS:
            fields += answer[field] == gold[field]
            evidence += answer["evidence"][field] == gold["evidence"][field]
            abstained += gold[field] is None and answer[field] is None
    return {
        "exact_match": exact / len(outputs),
        "valid_json": valid / len(outputs),
        "field_accuracy": fields / (len(outputs) * len(FIELDS)),
        "evidence_accuracy": evidence / (len(outputs) * len(FIELDS)),
        "abstention_recall": abstained / missing if missing else None,
    }
