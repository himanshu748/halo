"""Freeze matched evidence-resolution examples and disjoint ARC replay."""

import argparse
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

from competition.ft_meta.data import ACTIONS, FIELDS, SERVICES, SYSTEM
from competition.ft_meta.overlap import THRESHOLD, load_frozen, signature, verify_splits

DATA = Path("competition/ft_meta/challenge_data")
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_REPO = f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REVISION}/ARC-Challenge"
SEEDS = {"challenge": 24503, "matched-train": 24519}
COUNTS = {"challenge": 64, "matched-train": 384, "replay": 192}
LABELS = ("Affected service", "Accountable owner", "Declared severity", "Approved follow-up")
DEFAULT_OUTPUT = Path("/mnt/halo/ft-meta-v1/candidate-inputs")


def matched_rows(split):
    evaluation = split == "challenge"
    for i in range(COUNTS[split]):
        rng = random.Random(SEEDS[split] + i // 2)
        family_no = (i // 8) % 2
        focus = (i // 2) % len(FIELDS)
        second = (focus + 1 + (i // 16) % 3) % len(FIELDS)
        resolved = i % 2 == 0
        options = (
            SERVICES,
            tuple(f"{team} {rng.randrange(10, 90)}" for team in ("Slate", "Birch", "Flint", "Linden")),
            ("SEV-1", "SEV-2", "SEV-3", "SEV-4"),
            ACTIONS,
        )
        candidates = [rng.sample(values, 3) for values in options]
        gold = [values[0] for values in candidates]
        label = LABELS[focus]
        accepted, rival, decoy = candidates[focus]
        ref = f"{rng.getrandbits(48):012x}"
        alternatives = [accepted, rival]
        rng.shuffle(alternatives)
        if evaluation and family_no == 0:
            lines = [
                f"Reconciliation board / {ref}. All excerpts except the appendix concern the current incident.",
                f"Operations witness entered {label.lower()} as {alternatives[0]}; field response recorded {alternatives[1]}.",
                (
                    f"Incident lead signed off on {accepted} and marked the other entry superseded."
                    if resolved
                    else "The incident lead did not reconcile the two witness entries; both remain current claims."
                ),
                f"Appendix: {decoy} belonged to an earlier incident and is not evidence for the current one.",
            ]
        elif evaluation:
            lines = [
                f"Escalation call transcript {ref} (quotes are in speaking order, not decision order).",
                f"Lee: My desk has {alternatives[0]} for {label.lower()}. Pat: My desk has {alternatives[1]}.",
                (
                    f"Chair: Freeze the incident record with {accepted}; the competing account is superseded."
                    if resolved
                    else "Chair: I am closing the call, not choosing between the desks. Keep both accounts on file."
                ),
                f"Observer: I heard {decoy} suggested as a fallback, but nobody approved it.",
            ]
        elif family_no == 0:
            lines = [
                f"Decision digest {ref}. Reconcile only the active incident.",
                f"Candidate statements for {label.lower()}: Ops says {alternatives[0]}, field team says {alternatives[1]}.",
                (
                    f"Supervisor ratification: use {accepted}; withdraw the contradictory statement."
                    if resolved
                    else "Supervisor disposition: disagreement was logged without ruling for either statement."
                ),
                f"Do not copy {decoy}: that value is from a different event.",
            ]
        else:
            lines = [
                f"Incident packet {ref}. Dispatch has not copied any proposals into the official record.",
                f"{label} reports: dispatch board lists {alternatives[0]}; response log lists {alternatives[1]}.",
                (
                    f"The duty commander confirmed {accepted} and canceled the conflicting entry."
                    if resolved
                    else "The duty commander left the competing reports unresolved; neither is preferred."
                ),
                f"Planning-only candidate: {decoy}. It was never accepted.",
            ]
        second_name = LABELS[second].lower()
        v1, v2, v3 = candidates[second]
        if evaluation:
            history = [
                f"Later, a coordinator relayed {v3} for {second_name}, quoting an unrelated case.",
                f"The clerk attributed {v2} to page K and {v1} to page R for the current {second_name}.",
                (
                    "The signing officer left pages K and R equally authoritative for this field."
                    if resolved
                    else "The signing officer struck page K for that field and incorporated page R into the signed record."
                ),
            ]
        else:
            history = [
                f"For {second_name}, intake card A says {v1}, card B says {v2}; a different incident used {v3}.",
                (
                    "No adjudication was issued for these cards; retain the discrepancy."
                    if resolved
                    else "Final decision for that field: approve the value on card A and void card B."
                ),
            ]
        lines.extend(history)
        other = [
            f"{name}: {value}."
            for j, (name, value) in enumerate(zip(LABELS, gold, strict=True))
            if j not in (focus, second)
        ]
        rng.shuffle(other)
        lines[1:1] = other
        gold[second if resolved else focus] = None
        yield row(
            f"{split}-{i:04d}",
            f"{split}-evidence-{family_no}",
            "\n".join(lines),
            json.dumps(dict(zip(FIELDS, gold, strict=True)), separators=(",", ":")),
            system=SYSTEM,
        )


def row(row_id, family, prompt, answer, *, system=None):
    messages = [{"role": "system", "content": system}] if system else []
    messages.extend(({"role": "user", "content": prompt}, {"role": "assistant", "content": answer}))
    return {"id": row_id, "family": family, "reasoning_effort": "low", "messages": messages}


def arc_prompt(example):
    choices = "\n".join(
        f"{label}. {text}" for label, text in zip(example["choices"]["label"], example["choices"]["text"], strict=True)
    )
    return f"Answer with only the option label.\n{example['question']}\n{choices}"


def replay_rows(train, test):
    if {r["id"] for r in train} & {r["id"] for r in test}:
        raise ValueError("ARC train/test IDs overlap")
    test_signatures = [signature(row(r["id"], "arc-test", r["question"], "")) for r in test]
    train = sorted(train, key=lambda r: hashlib.sha256(f"ft-meta-replay-v1:{r['id']}".encode()).digest())
    selected = []
    for example in train:
        if example["answerKey"] not in example["choices"]["label"]:
            continue
        words, trigrams = signature(row(example["id"], "arc-replay", example["question"], ""))
        if any(
            words == other_words
            or (
                trigrams
                and other_trigrams
                and len(trigrams & other_trigrams) >= THRESHOLD * len(trigrams | other_trigrams)
            )
            for other_words, other_trigrams in test_signatures
        ):
            continue
        selected.append(row(example["id"], "arc-replay", arc_prompt(example), example["answerKey"]))
        if len(selected) == COUNTS["replay"]:
            return selected
    raise ValueError("Too few non-overlapping ARC training rows")


def payload(rows):
    return ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode()


def metadata(groups):
    return {
        "seeds": SEEDS,
        "arc_revision": ARC_REVISION,
        "splits": {k: {"rows": len(v), "sha256": hashlib.sha256(payload(v)).hexdigest()} for k, v in groups.items()},
    }


def build_extension(train, test):
    groups = {**{split: list(matched_rows(split)) for split in SEEDS}, "replay": replay_rows(train, test)}
    if metadata(groups) != json.loads((DATA / "manifest.json").read_text()):
        raise ValueError("Inputs do not reproduce the frozen extension")
    verify_splits({**load_frozen(Path("competition/ft_meta/data")), **groups})
    return groups


def load_challenge():
    rows = list(matched_rows("challenge"))
    frozen = json.loads((DATA / "manifest.json").read_text())
    if metadata({"challenge": rows})["splits"]["challenge"] != frozen["splits"]["challenge"]:
        raise ValueError("Frozen challenge changed")
    return rows


def read_parquet(source):
    if source.startswith("https://"):
        with urlopen(source, timeout=45) as response:  # noqa: S310
            return pq.read_table(BytesIO(response.read())).to_pylist()
    return pq.read_table(source).to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arc-train", default=f"{ARC_REPO}/train-00000-of-00001.parquet")
    parser.add_argument("--arc-test", default=f"{ARC_REPO}/test-00000-of-00001.parquet")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    groups = build_extension(read_parquet(args.arc_train), read_parquet(args.arc_test))
    print("Replay IDs and normalized questions are disjoint from the full ARC-Challenge test split.")  # noqa: T201
    print("No exact, near-duplicate, or template-family overlap across original and extension splits.")  # noqa: T201
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in groups.items():
        (args.output / f"{name}.jsonl").write_bytes(payload(rows))


if __name__ == "__main__":
    main()
