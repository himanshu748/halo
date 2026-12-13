"""Create grounded numeric extraction examples from collected CFR sections."""

import argparse
import hashlib
import itertools
import json
import random
import re
import sys
from pathlib import Path

from competition.ft_gemma.collect_firecrawl import FACT, SEED

FIELDS = ("value_1", "value_2", "value_3")
SPLIT_SIZE = {"train": 1200, "validation": 32, "test": 84}
PROMPT = (
    "For each item, fill in the missing number from the listed policy clauses. Match the surrounding wording. "
    "Return exactly one JSON object with keys value_1, value_2, value_3, and evidence. The three values must be "
    "integers or null if the wording does not occur. Evidence is an object with those same three value keys; "
    "give the supporting clause ID, or null when the value is null.\n\n"
)


def validate_splits(groups, text_key, level):
    def profiles(documents):
        for doc in documents:
            words = re.findall(r"\w+", text_key(doc).casefold())
            yield doc["source_id"], tuple(words), set(zip(*(words[i:] for i in range(5)), strict=False))

    fingerprints = {key: list(profiles(docs)) for key, docs in groups.items()}
    for (left, train), (right, test) in itertools.combinations(fingerprints.items(), 2):
        score = 0.0
        for (id_a, text_a, tokens_a), (id_b, text_b, tokens_b) in itertools.product(train, test):
            if id_a == id_b or text_a == text_b:
                raise ValueError(f"Exact {level} overlap between {left} and {right}")
            score = max(score, len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b)))
        if score >= 0.8:
            raise ValueError(f"Near-duplicate {level} text between {left} and {right}: {score:.3f}")
        sys.stdout.write(f"{left} vs {right}: max {level} shingle similarity {score:.3f}\n")


def drop_near_held_out(documents, threshold=0.5):
    """Drop training sources whose 5-gram Jaccard with any validation or test source reaches threshold."""
    def grams(doc):
        words = re.findall(r"\w+", " ".join(doc["clauses"]).casefold())
        return set(zip(*(words[i:] for i in range(5)), strict=False))

    held = [grams(doc) for doc in documents if doc["split"] != "train"]
    kept = []
    for doc in documents:
        if doc["split"] == "train":
            mine = grams(doc)
            if any(len(mine & other) / max(1, len(mine | other)) >= threshold for other in held):
                continue
        kept.append(doc)
    sys.stdout.write(f"dropped {len(documents) - len(kept)} training sources near a held-out source\n")
    return kept


def queries(clauses):
    for index, clause in enumerate(clauses):
        for match in FACT.finditer(clause):
            left = " ".join(clause[:match.start()].split()[-7:])
            right = " ".join(clause[match.end():].split()[:7])
            if len(left.split()) >= 2 and right:
                yield index, left, right, int(match["value"])


def match_query(clause, left, right):
    match = re.search(rf"{re.escape(left)} (\d{{1,6}}) {re.escape(right)}", clause, re.IGNORECASE)
    return int(match[1]) if match else None


def build_row(doc, docs, rng):
    clauses = doc["clauses"]
    choices = list(queries(clauses))
    available = rng.sample(choices, min(len(choices), rng.choice((1, 2, 2, 3))))
    clause_indices = {index for index, *_ in available}
    distractors = sorted(set(range(len(clauses))) - clause_indices)
    clause_indices.update(rng.sample(distractors, min(len(distractors), 5 - len(clause_indices))))
    selected = [clauses[index] for index in sorted(clause_indices)]
    rng.shuffle(selected)
    others = [candidate for candidate in docs if candidate["source_id"] != doc["source_id"]]
    items = [(left, right) for _, left, right, _ in available]
    while len(items) < len(FIELDS):
        other = rng.choice(others)
        for _, left, right, _ in queries(other["clauses"]):
            if (left, right) not in items and all(match_query(clause, left, right) is None for clause in selected):
                items.append((left, right))
                break
        else:
            return None
    if len(set(items)) != len(FIELDS):
        return None
    rng.shuffle(items)
    fields, evidence = {}, {}
    for field, (left, right) in zip(FIELDS, items, strict=True):
        matches = [(f"C{i:02d}", match_query(clause, left, right)) for i, clause in enumerate(selected, 1)]
        matches = [(label, value) for label, value in matches if value is not None]
        if len(matches) > 1:
            return None
        evidence[field], fields[field] = matches[0] if matches else (None, None)
    if not any(value is not None for value in fields.values()):
        return None
    title = doc.get("title", 36)
    section = doc["source_id"] if title == 36 else doc["source_id"].split("-", 1)[1]
    document = "\n".join([f"{title} CFR § {section}", *(
        f"[C{i:02d}] {clause}" for i, clause in enumerate(selected, 1)
    )])
    questions = "\n".join(f"{field}: {left} ___ {right}" for field, (left, right) in zip(FIELDS, items, strict=True))
    return {
        "source_id": doc["source_id"], "url": doc["url"], "document": document,
        "messages": [
            {"role": "user", "content": f"{PROMPT}{questions}\n\n{document}"},
            {"role": "assistant", "content": json.dumps({**fields, "evidence": evidence}, separators=(",", ":"))},
        ],
    }


def build_dataset(documents, output, train_size=SPLIT_SIZE["train"]):
    sizes = {**SPLIT_SIZE, "train": train_size}
    splits = {name: [doc for doc in documents if doc["split"] == name and list(queries(doc["clauses"]))]
              for name in sizes}
    validate_splits(splits, lambda doc: " ".join(doc["clauses"]), "source")
    examples = {}
    for offset, (name, count) in enumerate(sizes.items()):
        rng = random.Random(SEED + offset)
        subset = splits[name]
        if len(subset) < 3:
            raise ValueError(f"Need at least three sources in {name}; got {len(subset)}")
        rows = {}
        for _ in range(count * 20):
            if (row := build_row(rng.choice(subset), subset, rng)) is not None:
                rows[row["messages"][0]["content"]] = row
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError(f"Generated {len(rows)} of {count} unique examples in {name}")
        examples[name] = list(rows.values())
    validate_splits(examples, lambda row: row["document"].partition("\n")[2], "example")
    for name, rows in examples.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (output / f"{name}.jsonl").write_bytes(payload)
        count = len({row["source_id"] for row in rows})
        sys.stdout.write(f"{name}: {len(rows)} rows, {count} sources, sha256={hashlib.sha256(payload).hexdigest()}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-size", type=int, default=SPLIT_SIZE["train"])
    parser.add_argument("--drop-near-held-out", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    documents = json.loads(args.sources.read_text())
    if args.drop_near_held_out:
        documents = drop_near_held_out(documents)
    build_dataset(documents, args.output, args.train_size)


if __name__ == "__main__":
    main()
