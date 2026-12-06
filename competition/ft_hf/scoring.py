"""Score standalone JSON and recoverable JSON consistently for both models."""

import json
import re

from data import FIELDS


def strip_thinking(answer):
    answer = answer.strip()
    while answer.startswith("<think>"):
        _, separator, answer = answer.partition("</think>")
        if not separator:
            return ""
        answer = answer.lstrip()
    return answer


def unwrap_fence(answer):
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.IGNORECASE | re.DOTALL)
    return fence[1] if fence else answer


def parse_object(answer):
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def find_first_object(answer):
    decoder = json.JSONDecoder()
    for opening in re.finditer(r"\{", answer):
        try:
            parsed, _ = decoder.raw_decode(answer, opening.start())
        except json.JSONDecodeError:
            continue
        return parsed
    return None


def extraction_scores(predictions, targets):
    exact, valid, raw_valid, lenient_hits = 0, 0, 0, 0
    thinking_wrappers, fenced_wrappers, recovered = 0, 0, 0
    field_hits = dict.fromkeys(FIELDS, 0)
    for answer, target in zip(predictions, targets, strict=True):
        raw_valid += parse_object(answer) is not None
        cleaned = strip_thinking(answer)
        thinking_wrappers += cleaned != answer.strip()
        payload = unwrap_fence(cleaned)
        fenced_wrappers += payload != cleaned
        standalone = parse_object(payload)
        first = standalone if standalone is not None else find_first_object(payload)
        if first is not None:
            lenient_hits += sum(key in first and first[key] == target[key] for key in FIELDS)
            recovered += standalone is None
        if standalone is None:
            continue
        valid += 1
        exact += standalone == target
        for key in FIELDS:
            field_hits[key] += key in standalone and standalone[key] == target[key]
    count = len(targets)
    return {
        "exact_match": exact / count,
        "json_object_rate": valid / count,
        "field_accuracy": sum(field_hits.values()) / (count * len(FIELDS)),
        "lenient_field_accuracy": lenient_hits / (count * len(FIELDS)),
        "raw_json_object_rate": raw_valid / count,
        "thinking_wrapper_rate": thinking_wrappers / count,
        "fenced_wrapper_rate": fenced_wrappers / count,
        "embedded_object_rate": recovered / count,
        **{f"field_{key}": hits / count for key, hits in field_hits.items()},
    }
