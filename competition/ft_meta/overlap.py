"""Reject exact, near-duplicate, or shared-family rows across the frozen splits."""

import argparse
import hashlib
import json
import re
import unicodedata
from itertools import combinations
from pathlib import Path

from competition.ft_meta.data import SPLITS, build_splits, encode_rows

THRESHOLD = 0.75
BUILTIN_DATA = Path(__file__).resolve().parent / "data"


def tokens(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    return tuple("#" if word.isdecimal() or re.fullmatch(r"[0-9a-f]{12}", word) else word for word in words)


def signature(row):
    words = tokens(next(message["content"] for message in row["messages"] if message["role"] == "user"))
    return words, set(zip(words, words[1:], words[2:], strict=False))


def verify_splits(splits):
    for (left_name, left_rows), (right_name, right_rows) in combinations(splits.items(), 2):
        shared = {row["family"] for row in left_rows} & {row["family"] for row in right_rows}
        if shared:
            raise ValueError(f"{left_name}/{right_name} share families: {sorted(shared)}")
        right = [(row["id"], *signature(row)) for row in right_rows]
        for row in left_rows:
            left_words, left_trigrams = signature(row)
            for right_id, right_words, right_trigrams in right:
                if left_words == right_words:
                    raise ValueError(f"Exact overlap: {row['id']} / {right_id}")
                intersection = len(left_trigrams & right_trigrams)
                union = len(left_trigrams) + len(right_trigrams) - intersection
                if union and intersection / union >= THRESHOLD:
                    raise ValueError(f"Near overlap: {row['id']} / {right_id} ({intersection / union:.3f})")


def load_frozen(path):
    manifest = json.loads((path / "manifest.json").read_text())
    generated = (
        build_splits(manifest["seed"])
        if path.resolve() == BUILTIN_DATA and not any((path / f"{split}.jsonl").exists() for split in SPLITS)
        else None
    )
    splits = {}
    for split in SPLITS:
        source = path / f"{split}.jsonl"
        data = encode_rows(generated[split]) if generated is not None else source.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Frozen split changed: {source}")
        splits[split] = [json.loads(line) for line in data.splitlines()]
        if len(splits[split]) != manifest["splits"][split]["rows"]:
            raise ValueError(f"Frozen split row count changed: {source}")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify_splits(load_frozen(parser.parse_args().directory))
    print("No exact, near-duplicate, or template-family overlap across train/dev/test.")  # noqa: T201


if __name__ == "__main__":
    main()
