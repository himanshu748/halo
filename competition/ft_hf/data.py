"""Generate and audit the synthetic business-document extraction corpus."""

import argparse
import hashlib
import json
import random
import re
from itertools import combinations
from pathlib import Path

FIELDS = ("vendor", "reference", "issued", "currency", "total")
PROMPT = (
    "Extract vendor, reference, issued (YYYY-MM-DD), currency (ISO code), and total "
    "(a string with two decimal places). Use null for missing fields. Return only a JSON object.\n\n"
)
TEMPLATES = {
    "train": (
        "PURCHASE RECEIPT {reference}\n{vendor}\nIssued {issued}\nSubtotal {subtotal}\nGrand total {total}",
        "Bill from {vendor}\nInvoice ID: {reference}\nDate issued: {issued}\nBalance due: {total}\nPrior balance: {subtotal}",
        "Merchant={vendor}; invoice={reference}; created={issued}; taxable={subtotal}; payable={total}",
        "Payment confirmation\nTransaction no. {reference}\nSeller: {vendor}\nSale date: {issued}\nCharged: {total}",
        "Statement / supplier {vendor}\nDocument ref {reference}\nDate of issue {issued}\nAmount payable {total}",
        "Supplier\tRef\tIssued on\tNet\tGross\n{vendor}\t{reference}\t{issued}\t{subtotal}\t{total}",
    ),
    "dev": (
        "Dispatch note — sold by {vendor}\nDocument key {reference}\nOn {issued}\nFinal charge {total}",
        "Receipt register\nDate | Counterparty | Ref | Amount received\n{issued} | {vendor} | {reference} | {total}",
    ),
    "test": (
        "Please book {total} for the invoice from {vendor}. It was issued on {issued}; use {reference} as the reference.",
        "# Paid invoice\n- Total paid: {total}\n- Issuer: {vendor}\n- Invoice number: {reference}\n- Issued on: {issued}",
        "Accounts payable export\nTOTAL DUE <> DATE <> DOCUMENT NUMBER <> SELLER\n{total} <> {issued} <> {reference} <> {vendor}",
        "For your records, {vendor} sent document {reference} on {issued}. Preliminary estimate: {subtotal}. Pay {total}.",
    ),
}
VENDORS = {
    "train": ("Amber", "Cedar", "Dune", "Forge", "Harbor", "Juniper", "Marble", "Pine", "Stone", "Willow"),
    "dev": ("Acorn", "Bluebell", "Coral", "Grove"),
    "test": ("Birch", "Cobalt", "Elm", "Ivy", "Maple", "Quartz", "Reed", "Spruce"),
}
SUFFIXES = ("Office Supply", "Studio", "Logistics", "Market", "Works")
SPLITS = {"train": (1729, 2048, "TR"), "dev": (4177, 64, "DV"), "test": (7919, 96, "EV")}
CURRENCIES = {"USD": "$", "EUR": "€", "GBP": "£"}
REGRESSION = (
    ("What is 17 plus 29?", "46"),
    ("How many centimeters are in a meter?", "100"),
    ("What is the capital city of Japan?", "Tokyo"),
    ("How many sides does a hexagon have?", "6"),
    ("What is 12 times 7?", "84"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("What planet is closest to the Sun?", "Mercury"),
    ("What is the opposite of 'increase'?", "decrease"),
    ("What number comes after 199?", "200"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("What is 90 divided by 15?", "6"),
    ("How many minutes are in two hours?", "120"),
)


def money(cents, currency, style):
    grouped = f"{cents // 100:,}.{cents % 100:02d}"
    european = grouped.translate(str.maketrans({",": ".", ".": ","}))
    return (f"{currency} {grouped}", f"{CURRENCIES[currency]}{grouped}", f"{european} {currency}")[style]


def rows(split):
    seed, size, prefix = SPLITS[split]
    rng = random.Random(seed)
    templates = TEMPLATES[split]
    for index in range(size):
        vendor = f"{rng.choice(VENDORS[split])} {rng.choice(SUFFIXES)}"
        reference = f"{prefix}-{index:05d}"
        month, day = rng.randint(1, 12), rng.randint(1, 28)
        issued = f"{rng.randint(2022, 2025)}-{month:02d}-{day:02d}"
        cents = rng.randint(3000, 900000)
        currency = rng.choice(tuple(CURRENCIES))
        target = dict(
            zip(FIELDS, (vendor, reference, issued, currency, f"{cents // 100}.{cents % 100:02d}"), strict=True)
        )
        date = rng.choice((issued, issued.replace("-", "/"), f"{month:02d}/{day:02d}/{issued[:4]}"))
        style = rng.randrange(3)
        total = money(cents, currency, style)
        if index % 7 == 0:
            issued = None
            date = "not supplied"
        if index % 11 == 0:
            total = "not supplied"
            target["currency"] = target["total"] = None
        target["issued"] = issued
        document = templates[index % len(templates)].format(
            vendor=vendor,
            reference=reference,
            issued=date,
            total=total,
            subtotal=money(cents * 4 // 5, rng.choice(tuple(CURRENCIES)), style),
        )
        yield {
            "id": reference,
            "entity": vendor,
            "template": f"{split}-{index % len(templates)}",
            "document": document,
            "messages": [
                {"role": "user", "content": PROMPT + document},
                {"role": "assistant", "content": json.dumps(target, separators=(",", ":"))},
            ],
        }


def shingles(document):
    tokens = re.findall(r"[a-z]+|\d+", document.lower())
    return set(zip(tokens, tokens[1:], tokens[2:], strict=False))


def audit(corpus):
    pairs = {}
    for left, right in combinations(SPLITS, 2):
        a, b = corpus[left], corpus[right]
        for key in ("id", "entity", "template", "document"):
            if {row[key] for row in a} & {row[key] for row in b}:
                raise ValueError(f"{left}/{right} share {key}")
        first, second = ([shingles(row["document"]) for row in group] for group in (a, b))
        maximum = max(len(x & y) / len(x | y) for x in first for y in second)
        if maximum >= 0.5:
            raise ValueError(f"{left}/{right} exceed the near-duplicate threshold: {maximum:.3f}")
        pairs[f"{left}/{right}"] = round(maximum, 6)
    return pairs


def write_corpus(output):
    output.mkdir(parents=True, exist_ok=True)
    corpus = {split: list(rows(split)) for split in SPLITS}
    report = {"max_token_trigram_jaccard": audit(corpus), "near_duplicate_threshold": 0.5, "splits": {}}
    corpus["regression"] = [{"question": question, "answer": answer} for question, answer in REGRESSION]
    for split, items in corpus.items():
        data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items).encode()
        (output / f"{split}.jsonl").write_bytes(data)
        report["splits"][split] = {"count": len(items), "sha256": hashlib.sha256(data).hexdigest()}
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    print(json.dumps(write_corpus(parser.parse_args().output), indent=2))  # noqa: T201
