"""Shared identity checks for pivot task scoring and frozen prompts."""

import ast
import hashlib
import json
from pathlib import Path

FILES = ("pivot_data.py", "pivot_eval.py", "score.py")
LEGACY_SCORERS = {
    # Follow-up reports from 9e798de7 used the raw source digest. The scorer
    # source is unchanged, but its AST digest depends on the interpreter:
    # Python 3.12 (the competition image) then Python 3.13.
    "040a908ed36662d59e358c16d6b1f3055b887d8938c5449197eb9ca5bf13cdb7": (
        "604f5fa05f99dfc81c6833801a4c57ac62fa257dadba4722dfb7a07ba4e6ee21",
        "58a1bef4aa76daea72f6bb734c8cd56d3f697237fc7daf2bcf3b1a7b24c53430",
    ),
}


def probe_identity(split, checkout=Path(".")):
    sources = checkout / "competition/ft_meta"
    h = hashlib.sha256()
    for file in FILES:
        tree = ast.parse((sources / file).read_bytes())
        h.update(file.encode())
        h.update(hashlib.sha256(ast.dump(tree).encode()).digest())
    manifest = json.loads((sources / "pivot-freeze.json").read_text())
    return {"scorer_sha256": h.hexdigest(), "split_sha256": {task: parts[split] for task, parts in manifest.items()}}


def load_verified_probe(path, split, checkout=Path(".")):
    report = json.loads(path.read_text())
    expected = probe_identity(split, checkout)
    scorer = report.get("scorer_sha256")
    if (
        report.get("split") != split
        or report.get("split_sha256") != expected["split_sha256"]
        or expected["scorer_sha256"] not in LEGACY_SCORERS.get(scorer, (scorer,))
    ):
        raise ValueError(f"Stale probe report {path.name}; rescore its saved completions before selecting a winner")
    return report
