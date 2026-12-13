"""Generate and audit a synthetic, group-held-out ticket routing dataset."""

import argparse
import json
import random
import re
import string
import sys
from itertools import product
from pathlib import Path

SEED = 27031
ROUTES = {
    "access": (
        ("password reset messages never arrive", "a new team member cannot sign in", "the login page loops"),
        ("the identity provider rejects our SSO certificate", "a service account's recovery key was revoked"),
    ),
    "billing": (
        ("an invoice shows the wrong currency", "we were charged twice for a renewal", "our tax details are wrong"),
        ("a credit note did not offset our balance", "a canceled seat still appears on the prorated bill"),
    ),
    "integrations": (
        ("events never reach our webhook", "the API rejects our requests", "the connector cannot sync records"),
        ("the callback signature fails verification after rotating the secret", "cursor pagination drops API records"),
    ),
    "reliability": (
        ("the dashboard keeps timing out", "uploads are stuck for our team", "the site returns server errors"),
        ("report generation stopped after a regional failover", "the application intermittently returns blank pages"),
    ),
    "data_rights": (
        ("we need a copy of our account data", "please erase a departing user's data", "we need a retention change"),
        (
            "a former subscriber filed a right-to-erasure request",
            "our counsel requested a portable personal-data export",
        ),
    ),
}
TRAIN_FRAMES = (
    "Hi support, from {site}: {issue}. {impact}. {context}.",
    "Queue note for {site}. Reported issue: {issue}. Business impact: {impact}. {context}.",
    "{context}. We are reporting that {issue} at {site}. {impact}.",
)
TEST_FRAMES = (
    "[{site}] {impact}; the underlying problem is that {issue}. For reference: {context}.",
    "Chat handover — {context}. The customer confirmed that, at {site}, {issue}, and that {impact}.",
)
TEACHER_SNAPSHOT = Path(__file__).with_name("teacher_frames.json")
TRAIN_IMPACTS = (
    ("all affected staff cannot continue work", "our entire production workflow stopped"),
    ("a single user can continue using a workaround", "the problem is limited to a nonblocking test run"),
)
TEST_IMPACTS = (
    ("no operational processing can continue for the customer", "there is no workaround and all live work is blocked"),
    ("operations are continuing normally using the alternative", "the requester says their work is not blocked"),
)
INSTRUCTION = (
    'Route this support ticket. Return only a JSON object with exactly two string fields: "queue" and "priority". '
    f'Allowed queues: {", ".join(ROUTES)}. Use "urgent" only if all affected operations are blocked without a '
    'workaround; otherwise use "normal". Route by the underlying issue, not the incidental context.'
)
REGRESSION = (
    ("What is 54 minus 27?", "27"),
    ("What is 7 multiplied by 6?", "42"),
    ("What is the square root of 81?", "9"),
    ("What is the remainder when 17 is divided by 5?", "2"),
    ("What is the next number in the sequence 4, 9, 14, 19?", "24"),
    ("How many minutes are in three hours?", "180"),
    ("How many vertices does a cube have?", "8"),
    ("What is 12 squared?", "144"),
    ("On which continent is Peru?", "South America"),
    ("Which is the largest planet in the Solar System?", "Jupiter"),
    ("What is the chemical symbol for helium?", "He"),
    ("Which organ pumps blood around the human body?", "heart"),
    ("Which ocean lies between California and Japan?", "Pacific Ocean"),
    ("What is the SI base unit of mass?", "kilogram"),
    ("Which material are solid ice cubes made of?", "water"),
    ("Which gas makes up most of Earth's atmosphere?", "nitrogen"),
    ("Write the English past tense of teach.", "taught"),
    ("Write the English plural of mouse, the animal.", "mice"),
    ("What is the usual English opposite of awake?", "asleep"),
    ("What is the first letter of the word bridge?", "B"),
    ("Which word comes first alphabetically: lemon or lime?", "lemon"),
    ("What language is the word bonjour from?", "French"),
    ("Which word in 'The quiet dog barked' is an adjective?", "quiet"),
    ("What is the comparative form of the adjective good?", "better"),
)


def validate_teacher_frames(frames):
    known = {_ticket_signature(frame) for frame in TRAIN_FRAMES + TEST_FRAMES}
    accepted = []
    for frame in frames:
        parts = list(string.Formatter().parse(frame))
        fields = [name for _, name, _, _ in parts if name is not None]
        if sorted(fields) != ["context", "impact", "issue", "site"] or any(
            spec or conversion for _, _, spec, conversion in parts
        ):
            raise ValueError("Teacher frames must preserve each rule source slot exactly once")
        signature = _ticket_signature(frame)
        if signature in known:
            raise ValueError("Duplicate teacher or rule frame")
        known.add(signature)
        accepted.append(frame)
    if not accepted:
        raise ValueError("No teacher frames")
    return tuple(accepted)


def _build_split(split, seed, teacher=()):
    train = split == "train"
    rng = random.Random(seed)
    frames = TRAIN_FRAMES + teacher if train else TEST_FRAMES
    impacts = TRAIN_IMPACTS if train else TEST_IMPACTS
    sites = ("Orchid", "Cobalt", "Cedar", "Onyx") if train else ("Harbor", "Summit", "Vale", "Dune")
    contexts = (
        ("the case was logged by our office coordinator", "the weekly status call is tomorrow")
        if train
        else ("the message was transcribed from a voicemail", "the contact is covering the evening shift")
    )
    rows = []
    for queue, issues in ROUTES.items():
        for priority, phrasings in zip(("urgent", "normal"), impacts, strict=True):
            choices = list(product(issues[not train], frames, phrasings, sites, contexts))
            rng.shuffle(choices)
            for issue, frame, impact, site, context in choices[: 48 if train else 8]:
                ticket = frame.format(issue=issue, impact=impact, site=site, context=context)
                answer = {"queue": queue, "priority": priority}
                rows.append(
                    {
                        "id": f"{split}-{len(rows):04d}",
                        "family": issue,
                        "template": frames.index(frame),
                        "ticket": ticket,
                        "answer": answer,
                        "messages": [
                            {"role": "user", "content": f"{INSTRUCTION}\n\nTicket:\n{ticket}"},
                            {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))},
                        ],
                    }
                )
                if train:
                    rows[-1]["template_source"] = "openrouter" if frame in teacher else "rule"
    rng.shuffle(rows)
    return rows


def _ticket_signature(ticket):
    return tuple(re.findall(r"[a-z0-9]+", ticket.lower()))


def _trigrams(tokens):
    return set(zip(tokens, tokens[1:], tokens[2:], strict=False))


def verify_disjoint(train, test):
    signatures = [{_ticket_signature(row["ticket"]) for row in rows} for rows in (train, test)]
    if any(len(sigs) != len(rows) for sigs, rows in zip(signatures, (train, test), strict=True)):
        raise ValueError("Repeated tickets within a split")
    if signatures[0] & signatures[1] or {row["family"] for row in train} & {row["family"] for row in test}:
        raise ValueError("A ticket or scenario family appears in both splits")
    grams = [[_trigrams(tokens) for tokens in sigs] for sigs in signatures]
    maximum = max(len(left & right) / len(left | right) for left in grams[0] for right in grams[1])
    if maximum >= 0.75:
        raise ValueError(f"Near duplicate across splits: trigram Jaccard {maximum:.3f}")
    return maximum


def _build_pool_train(pool, teacher, per_cell, seed):
    """Training rows drawing issues, impacts and contexts from the rule lists plus a cross-labeled teacher pool."""
    rng = random.Random(seed)
    frames = TRAIN_FRAMES + teacher
    sites = ("Orchid", "Cobalt", "Cedar", "Onyx")
    contexts = ("the case was logged by our office coordinator", "the weekly status call is tomorrow") + tuple(
        entry["text"] for entry in pool["accepted"]["context"]
    )
    rows, seen = [], set()
    for queue, issues in ROUTES.items():
        queue_issues = [(issue, "rule") for issue in issues[0]]
        queue_issues += [(entry["text"], "openrouter") for entry in pool["accepted"]["issue"][queue]]
        for priority, phrasings in zip(("urgent", "normal"), TRAIN_IMPACTS, strict=True):
            impacts = list(phrasings) + [entry["text"] for entry in pool["accepted"]["impact"][priority]]
            added = 0
            for _ in range(per_cell * 50):
                (issue, source), frame = rng.choice(queue_issues), rng.choice(frames)
                ticket = frame.format(issue=issue, impact=rng.choice(impacts), site=rng.choice(sites),
                                      context=rng.choice(contexts))
                if ticket in seen:
                    continue
                seen.add(ticket)
                answer = {"queue": queue, "priority": priority}
                rows.append({
                    "id": f"train-{len(rows):04d}", "family": issue, "template": frames.index(frame), "ticket": ticket,
                    "answer": answer, "issue_source": source,
                    "template_source": "openrouter" if frame in teacher else "rule",
                    "messages": [
                        {"role": "user", "content": f"{INSTRUCTION}\n\nTicket:\n{ticket}"},
                        {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))},
                    ],
                })
                added += 1
                if added == per_cell:
                    break
            if added != per_cell:
                raise ValueError(f"Generated {added} of {per_cell} unique rows for {queue}/{priority}")
    rng.shuffle(rows)
    return rows


def build_bundle(pool=None, per_cell=160):
    snapshot = json.loads(TEACHER_SNAPSHOT.read_text(encoding="utf-8"))
    teacher = validate_teacher_frames([frame for request in snapshot["requests"] for frame in request["accepted"]])
    train = _build_split("train", SEED, teacher=teacher) if pool is None else _build_pool_train(
        pool, teacher, per_cell, SEED
    )
    test = _build_split("test", SEED + 1)
    regression = [
        {"id": f"general-fresh-{index:02d}", "prompt": f"Answer concisely. {prompt}", "answer": answer}
        for index, (prompt, answer) in enumerate(REGRESSION)
    ]
    return {"train": train, "test": test, "regression": regression}


def write_bundle(output, pool=None, per_cell=160):
    splits = build_bundle(pool, per_cell)
    maximum = verify_disjoint(splits["train"], splits["test"])
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        (output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return {
        **{split: len(rows) for split, rows in splits.items()},
        "openrouter_train_rows": sum(
            row["template_source"] == "openrouter" or row.get("issue_source") == "openrouter" for row in splits["train"]
        ),
        "max_cross_split_trigram_jaccard": maximum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool", type=Path, help="teacher_pool_v2.json from teacher_v2.py")
    parser.add_argument("--per-cell", type=int, default=160)
    args = parser.parse_args()
    pool = None if args.pool is None else json.loads(args.pool.read_text(encoding="utf-8"))
    sys.stdout.write(json.dumps(write_bundle(args.output, pool, args.per_cell), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
