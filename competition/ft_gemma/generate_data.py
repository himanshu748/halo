"""Generate and audit synthetic policy extraction data."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

MODEL = "gpt-5-mini-2025-08-07"
SEED = 64831
DOMAINS = (
    "makerspace", "bike repair", "art studio", "seed library", "food cooperative", "indoor climbing", "language exchange",
    "music rehearsal", "community garden", "costume rental", "printmaking", "pottery", "bakery preorder", "bookbinding",
    "camera lending", "cooking class", "toy swap", "ice rink", "astronomy club", "boat hire", "museum tours",
    "fabric shop", "board games", "dog grooming", "dance lessons", "upcycling", "model railway", "plant nursery",
    "sewing service", "coffee tasting", "volunteer tutoring", "camping gear", "film screenings", "choir", "local history",
    "bird watching", "paper crafts", "textile dyeing", "pottery kilns", "floral workshop", "archive visits", "chess club",
    "sculpture", "community radio", "watercolor class", "kite festival", "fruit picking", "hiking group", "story hour",
    "houseplant clinic", "puppet theater", "rock collecting", "house concert", "tea workshop", "aquarium tours",
    "woodcarving", "garden tools", "recycling booth", "pottery painting", "puppet making", "craft fair",
    "solar cooking", "puzzle meetup", "improv workshop", "mosaic making", "yarn exchange", "cookbook club",
    "school fair", "ceramics repair", "poetry readings", "color photography", "fountain pens",
)
FIELDS = ("notice_hours", "refund_percent", "reschedules")
PROMPT = (
    "Extract reservation terms for {service} only. Return exactly one JSON object with these keys: "
    "notice_hours, refund_percent, reschedules, evidence. Values must be integers, or null when unstated. "
    "Evidence is an object with the same three field names and the supporting clause ID (or null) for each. "
    "Do not borrow terms from a different service.\n\n{document}"
)


def source_splits():
    domains = list(DOMAINS)
    random.Random(SEED).shuffle(domains)
    return {"train": domains[:50], "validation": domains[50:58], "test": domains[58:]}


def request_sources(domains):
    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "reasoning_effort": "minimal",
            "max_completion_tokens": 3000,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": (
                "Invent a fictional organization and its two distinct bookable services for each domain below. "
                "Return a JSON object mapping each exact domain string to a list of three strings: "
                "[fictional organization name, service A name, service B name]. Use unique service names, "
                "avoid commas, and do not name any real organizations. Domains: " + ", ".join(domains)
            )}],
        }).encode(),
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY_HALO"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=100) as response:
        completion = json.load(response)
    sources = json.loads(completion["choices"][0]["message"]["content"])
    if set(sources) != set(domains) or any(
        not isinstance(names, list) or len(names) != 3 or len(set(names)) != 3
        or any(not isinstance(name, str) or not name.strip() for name in names)
        for names in sources.values()
    ):
        raise ValueError("Invalid synthetic source inventory")
    return sources


def clause_text(field, service, value, variant):
    days = value // 24
    templates = {
        "notice_hours": (
            f"{service} cancellations must reach us at least {value} hours before the booking begins.",
            f"Give {days} {'day' if days == 1 else 'days'} of advance notice to cancel {service}.",
            f"For {service}, the minimum lead time for cancellation is {value} hours before the scheduled start.",
        ),
        "refund_percent": (
            f"A timely cancellation of {service} returns {value}% of the booking price.",
            f"When {service} is canceled on time, the refundable share of the reservation charge is {value} percent.",
            f"On eligible cancellations, {service} refunds {value} percent of the amount originally paid.",
        ),
        "reschedules": (
            f"A booking for {service} may be rescheduled up to {value} times.",
            f"The cap on date changes for {service} is {value} per reservation.",
            f"At most {value} calendar changes are permitted for each {service} booking.",
        ),
    }
    return templates[field][variant]


def build_row(domain, names, number, variant, rng):
    organization, *services = names
    target = rng.choice(services)
    plan = dict.fromkeys(FIELDS)
    evidence = plan.copy()
    clauses = []
    for service, field in itertools.product(services, FIELDS):
        if rng.random() < 0.22:
            continue
        values = {"notice_hours": (24, 48, 72, 96, 120, 168), "refund_percent": tuple(range(0, 101, 5)),
                  "reschedules": tuple(range(6))}
        value = rng.choice(values[field])
        clauses.append((service, field, value, clause_text(field, service, value, variant)))
    clauses.append((None, None, None, f"Send booking questions to the front desk at {organization}."))
    rng.shuffle(clauses)
    lines = []
    for index, (service, field, value, clause) in enumerate(clauses, 1):
        label = f"C{index:02d}"
        lines.append(f"[{label}] {clause}")
        if service == target:
            plan[field] = value
            evidence[field] = label
    document = f"{organization}: booking policy\n" + "\n".join(lines)
    expected = {**plan, "evidence": evidence}
    return {
        "source_id": domain,
        "document_id": domain + "/" + str(number),
        "document": document,
        "messages": [
            {"role": "user", "content": PROMPT.format(service=target, document=document)},
            {"role": "assistant", "content": json.dumps(expected, separators=(",", ":"))},
        ],
    }


def fingerprints(rows):
    for row in rows:
        tokens = re.findall(r"\w+", row["document"].lower())
        yield row["source_id"], " ".join(tokens), set(zip(*(tokens[i:] for i in range(5)), strict=False))


def audit_splits(splits):
    """Reject shared source IDs, exact normalized documents, or 5-shingle Jaccard >= 0.8 across splits."""
    artifacts = {split: list(fingerprints(rows)) for split, rows in splits.items()}
    for (left, a), (right, b) in itertools.combinations(artifacts.items(), 2):
        score = 0.0
        for (source, text, shingles), (other, other_text, other_shingles) in itertools.product(a, b):
            if source == other or text == other_text:
                raise ValueError(f"Exact overlap between {left} and {right}")
            score = max(score, len(shingles & other_shingles) / max(1, len(shingles | other_shingles)))
        if score >= 0.8:
            raise ValueError(f"Near duplicate between {left} and {right}: {score:.3f}")
        sys.stdout.write(f"{left} vs {right}: max shingle similarity {score:.3f}\n")


def generate(directory, sources):
    splits = {}
    for variant, (split, domains) in enumerate(source_splits().items()):
        rng = random.Random(SEED + variant)
        count = (24, 4, 6)[variant]
        splits[split] = [build_row(domain, sources[domain], number, variant, rng)
                         for domain in domains for number in range(count)]
    audit_splits(splits)
    for split, rows in splits.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (directory / f"{split}.jsonl").write_bytes(payload)
        sys.stdout.write(f"{split}: {len(rows)} rows, sha256={hashlib.sha256(payload).hexdigest()}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        if args.sources.exists():
            parser.error("source inventory exists; use it or choose a different output path")
        sources = {}
        for domains in source_splits().values():
            for offset in range(0, len(domains), 12):
                sources.update(request_sources(domains[offset:offset + 12]))
        args.sources.write_text(json.dumps(sources, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        generate(args.output, json.loads(args.sources.read_text()))


if __name__ == "__main__":
    main()
