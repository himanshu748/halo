"""Synthetic inventory-reconciliation conversations and split verification."""

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Iterable
from pathlib import Path

SYSTEM = "You reconcile inventory updates for a warehouse. Return only the requested JSON."
REQUEST = (
    "The CSV is in arbitrary order. For each SKU, keep only the row with the highest revision. "
    "On those latest rows, select SKUs whose state is short and whose units are at least {minimum}. "
    "Return a JSON array of the selected SKU strings in ascending SKU order.\n\n"
)
HEADER = "sku,revision,state,units"
TRAIN_ROWS = 1024
EVAL_ROWS = 96
DATA_SEED = 8342


def reconcile(rows: list[tuple[str, int, str, int]], minimum: int) -> list[str]:
    latest = {}
    for sku, revision, state, units in rows:
        if sku not in latest or revision > latest[sku][0]:
            latest[sku] = (revision, state, units)
    return sorted(sku for sku, (_, state, units) in latest.items() if state == "short" and units >= minimum)


def build_examples(seed: int, split: str, count: int) -> list[dict]:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unknown split: {split}")
    rng = random.Random(f"{seed}:{split}")
    namespace = 0 if split == "train" else 1 << 23
    examples = []
    for index in range(count):
        sku_count = rng.randint(3, 7)
        skus = [f"{namespace | code:06x}" for code in rng.sample(range(1 << 23), sku_count)]
        minimum = rng.randint(4, 21)
        rows = []
        for sku in skus:
            revision_count = rng.choices([1, 2, 3], weights=[1, 5, 2], k=1)[0]
            for revision in rng.sample(range(1, 40), revision_count):
                rows.append((sku, revision, rng.choice(["short", "short", "hold", "ok"]), rng.randint(0, 28)))
        rng.shuffle(rows)
        table = "\n".join([HEADER, *(",".join(map(str, row)) for row in rows)])
        examples.append(
            {
                "id": f"{split}-{index:04d}",
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": REQUEST.format(minimum=minimum) + table},
                    {"role": "assistant", "content": json.dumps(reconcile(rows, minimum))},
                ],
            }
        )
    return examples


def _fingerprints(examples: Iterable[dict]) -> list[tuple[str, set[tuple[str, ...]]]]:
    fingerprints = []
    for row in examples:
        prompt = row["messages"][1]["content"]
        table = sorted(prompt.split("\n\n", 1)[1].splitlines()[1:])
        tokens = " ".join(row.split(",", 1)[1] for row in table).replace(",", " ").split()
        fingerprints.append(("\n".join(table), set(zip(tokens, tokens[1:], tokens[2:], strict=False))))
    return fingerprints


def verify_split(train: list[dict], validation: list[dict]) -> dict[str, float | int]:
    train_tables = _fingerprints(train)
    validation_tables = _fingerprints(validation)
    exact = len({table for table, _ in train_tables} & {table for table, _ in validation_tables})
    near = 0
    maximum = 0.0
    for _, validation_shingles in validation_tables:
        for _, train_shingles in train_tables:
            intersection = len(validation_shingles & train_shingles)
            similarity = intersection / (len(validation_shingles) + len(train_shingles) - intersection)
            near += similarity >= 0.8
            maximum = max(maximum, similarity)
    if exact or near:
        raise ValueError(f"Train/eval overlap: {exact} exact tables, {near} near matches")
    return {"exact_tables": exact, "near_matches": near, "max_shingle_jaccard": maximum}


def exact_match(completion: str, expected: str) -> bool:
    try:
        result = json.loads(completion)
    except json.JSONDecodeError:
        return False
    return isinstance(result, list) and result == json.loads(expected)


def write_examples(path: Path, rows: list[dict]) -> str:
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DATA_SEED)
    args = parser.parse_args()
    train = build_examples(args.seed, "train", TRAIN_ROWS)
    validation = build_examples(args.seed, "validation", EVAL_ROWS)
    summary = verify_split(train, validation)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("validation", validation)):
        summary[f"{name}_rows"] = len(rows)
        summary[f"{name}_sha256"] = write_examples(args.output / f"{name}.jsonl", rows)
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
