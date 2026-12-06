"""Score standalone JSON and recoverable JSON consistently for both models."""

import json
import re

from data import FIELDS

SLASH_DATE = re.compile(r"(?<![0-9/])([0-9]{2})/([0-9]{2})/([0-9]{4})(?![0-9/])")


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


def issue_date_options(document, issued):
    for first, second, year in SLASH_DATE.findall(document):
        if first == second or not all(1 <= int(part) <= 12 for part in (first, second)):
            continue
        options = (f"{year}-{first}-{second}", f"{year}-{second}-{first}")
        if issued in options:
            return options
    return (issued,)


def matching_fields(candidate, target, issue_dates):
    return {
        key
        for key in FIELDS
        if key in candidate and (candidate[key] in issue_dates if key == "issued" else candidate[key] == target[key])
    }


def extraction_scores(predictions, targets, documents):
    exact, valid, raw_valid, lenient_hits = 0, 0, 0, 0
    thinking_wrappers, fenced_wrappers, recovered = 0, 0, 0
    field_hits = dict.fromkeys(FIELDS, 0)
    for answer, target, document in zip(predictions, targets, documents, strict=True):
        raw_valid += parse_object(answer) is not None
        cleaned = strip_thinking(answer)
        thinking_wrappers += cleaned != answer.strip()
        payload = unwrap_fence(cleaned)
        fenced_wrappers += payload != cleaned
        standalone = parse_object(payload)
        issue_dates = issue_date_options(document, target["issued"])
        if standalone is None:
            first = find_first_object(payload)
            if first is not None:
                recovered += 1
                lenient_hits += len(matching_fields(first, target, issue_dates))
            continue
        matches = matching_fields(standalone, target, issue_dates)
        lenient_hits += len(matches)
        valid += 1
        exact += standalone.keys() == target.keys() and len(matches) == len(FIELDS)
        for key in matches:
            field_hits[key] += 1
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
