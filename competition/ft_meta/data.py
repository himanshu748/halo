"""Generate the fixed operations handoff splits from independent template families."""

import argparse
import hashlib
import json
import random
from pathlib import Path

FIELDS = ("service", "owner", "severity", "next_action")
SPLITS = {"train": 960, "dev": 96, "test": 96}
DATA_SEED = 17403
SYSTEM = (
    "Extract the affected service, assigned owner, declared severity and agreed next action from the handoff. "
    'Return one JSON object with exactly the keys "service", "owner", "severity", and "next_action". '
    "Copy each value verbatim and use null separately for any missing or unresolved conflicting value. "
    "Ignore unconfirmed proposals and unrelated background. Do not add prose."
)
FAMILIES = {
    "train": {
        "shift-log": (
            "SHIFT LOG {ref}",
            "Service affected: {}",
            "Owner on duty: {}",
            "Severity declared: {}",
            "Next action agreed: {}",
        ),
        "incident-ticket": (
            "Incident ticket {ref}; review before shift change.",
            "Component | {}",
            "Assigned engineer | {}",
            "Priority level | {}",
            "Agreed follow-up | {}",
        ),
        "chat-relay": (
            "Chat relay for case {ref}",
            "Jo: The impacted system is {}.",
            "Kai: I confirm the designated contact is {}.",
            "Jo: The incident is rated {}.",
            "Kai: The plan we agreed on is to {}.",
        ),
        "status-mail": (
            "Subject: relay notes ({ref})",
            "The alert concerns {}.",
            "Please route this to {}.",
            "Incident level is recorded as {}.",
            "The team committed to {}.",
        ),
    },
    "dev": {
        "bulletin": (
            "On-call bulletin / {ref}",
            "Under impact, enter {}.",
            "The pager is in the hands of {}.",
            "Triage recorded {}.",
            "The instruction passed forward was: {}.",
        ),
        "call-minutes": (
            "Bridge minutes for {ref}",
            "Scribe noted the outage at {}.",
            "Chair put {} in charge.",
            "The bridge assessed impact as {}.",
            "Agreement at close: {}.",
        ),
    },
    "test": {
        "ledger": (
            "Audit ledger {ref}. Entries below are independent.",
            "System taking the hit -> {}",
            "Responsibility accepted by -> {}",
            "Active classification -> {}",
            "Only approved work item -> {}",
        ),
        "audio-transcript": (
            "Spoken update transcribed from dispatch tape {ref}.",
            "If you're asking what's down, it's {}.",
            "The handover landed with {}.",
            "We called the level at {}.",
            "What we actually settled on: {}.",
        ),
    },
}
SERVICES = (
    "inventory sync",
    "dispatch queue",
    "usage export",
    "invoice renderer",
    "consent registry",
    "profile index",
)
ACTIONS = (
    "replay the held batch",
    "compare the latest snapshots",
    "pause the next scheduled job",
    "check the replica lag",
    "verify the previous restore",
    "page the upstream team",
)
DISTRACTORS = (
    "A restart was mentioned as a possibility but nobody approved it.",
    "The weekly metrics review is unrelated to this incident.",
    "Yesterday's ticket named a backup contact, not an owner for this event.",
    "An earlier low-impact alert was closed before this incident.",
)


def build_row(rng, split, index, family):
    header, *labels = FAMILIES[split][family]
    reference = f"{rng.getrandbits(48):012x}"
    teams = [
        f"{rng.choice(('Amber', 'Cedar', 'Harbor', 'Juniper', 'Pine'))} {rng.randrange(10, 99)}" for _ in range(3)
    ]
    options = (SERVICES, tuple(dict.fromkeys(teams)), ("SEV-1", "SEV-2", "SEV-3", "SEV-4"), ACTIONS)
    mode = rng.choices(("complete", "missing", "conflict", "mixed"), weights=(4, 3, 2, 1))[0]
    changed = rng.sample(list(FIELDS), 2)
    evidence, answer = [], {}
    for field, label, values in zip(FIELDS, labels, options, strict=True):
        first = rng.choice(values)
        answer[field] = first
        if field == changed[0] and mode in ("missing", "mixed"):
            answer[field] = None
            continue
        evidence.append(label.format(first))
        if (field == changed[0] and mode == "conflict") or (field == changed[1] and mode == "mixed"):
            other = rng.choice(tuple(value for value in values if value != first) or ("Maple 50",))
            evidence.append(label.format(other))
            answer[field] = None
    evidence.append(rng.choice(DISTRACTORS))
    rng.shuffle(evidence)
    return {
        "id": f"{split}-{index:04d}",
        "family": family,
        "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n".join((header.format(ref=reference), *evidence))},
            {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))},
        ],
    }


def build_splits(seed=DATA_SEED):
    splits = {}
    for split, count in SPLITS.items():
        rng = random.Random(f"{seed}:{split}")
        families = tuple(FAMILIES[split])
        splits[split] = [build_row(rng, split, i, families[i % len(families)]) for i in range(count)]
    return splits


def encode_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def write_splits(path):
    path.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for split, rows in build_splits().items():
        payload = encode_rows(rows)
        (path / f"{split}.jsonl").write_bytes(payload)
        manifest[split] = {"rows": len(rows), "sha256": hashlib.sha256(payload).hexdigest()}
    (path / "manifest.json").write_text(json.dumps({"seed": DATA_SEED, "splits": manifest}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_splits(parser.parse_args().output)


if __name__ == "__main__":
    main()
