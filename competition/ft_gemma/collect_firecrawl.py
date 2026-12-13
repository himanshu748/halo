"""Collect public-domain federal regulation excerpts using Firecrawl."""

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SNAPSHOT = "2026-11-01"
SEED = 64831
PARTS = {"train": (2, 3, 4, 7, 261), "validation": (327,), "test": (13, 251)}
LICENSE = "U.S. federal regulatory text; U.S. public domain, 17 USC 105"
FACT = re.compile(
    r"(?<![\w.,$-])(?P<value>\d{1,6})(?= (?:calendar |business |consecutive |square )?"
    r"(?:days?|hours?|minutes?|years?|months?|weeks?|feet|foot|inches?|miles?|percent|dollars?|pounds?|acres?|mph)\b)",
    re.IGNORECASE,
)


def extract_sections(raw, part, split, url, title=36):
    root = ET.fromstring(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    sections = []
    for section in root.findall(".//*[@TYPE='SECTION']"):
        clauses = []
        for node in section.findall("P"):
            paragraph = " ".join(" ".join(node.itertext()).split())
            blocks = [paragraph] if len(paragraph) <= 530 else re.split(r"(?<=[.;])\s+", paragraph)
            clauses.extend(block for block in blocks if 40 <= len(block) <= 530)
        if clauses:
            # Other titles reuse part numbers (50 CFR 13 beside the held-out 36 CFR 13), so their IDs carry the title.
            source_id = section.attrib["N"] if title == 36 else f"{title}-{section.attrib['N']}"
            sections.append({
                "split": split, "source_id": source_id, "title": title, "part": part, "url": url, "license": LICENSE,
                "response_sha256": digest, "clauses": clauses,
            })
    if not sections:
        raise ValueError(f"No CFR sections in fetched part {part}")
    return sections


def scrape(job):
    split, part = job
    url = f"https://www.ecfr.gov/api/versioner/v1/full/{SNAPSHOT}/title-36.xml?part={part}"
    request = urllib.request.Request(
        "https://api.firecrawl.dev/v2/scrape",
        data=json.dumps({"url": url, "formats": ["rawHtml"], "maxAge": 86400000}).encode(),
        headers={"Authorization": "Bearer " + os.environ["FIRECRAWL_API_KEY"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=65) as response:
        raw = json.load(response)["data"]["rawHtml"]
    return extract_sections(raw, part, split, url)


def sections_from_export(path):
    """Training sections from a Firecrawl batch-job JSONL export of eCFR part XML."""
    sections = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] != "completed":
            raise ValueError(f"Firecrawl op {row['op_id']} did not complete: {row['error']}")
        match = re.search(r"/title-(\d+)\.xml\?part=(\w+)$", row["url"])
        title, part = int(match[1]), match[2]
        if title == 36 and part in {str(p) for parts in (PARTS["validation"], PARTS["test"]) for p in parts}:
            raise ValueError(f"Export holds held-out part 36 CFR {part}")
        raw = json.loads(row["content"])["rawHtml"]
        sections.extend(extract_sections(raw, part, "train", row["url"], title=title))
    return sections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export", type=Path, help="extend --base-sources with a Firecrawl batch export")
    parser.add_argument("--base-sources", type=Path)
    args = parser.parse_args()
    if args.export:
        base = json.loads(args.base_sources.read_text())
        added = sections_from_export(args.export)
        args.output.write_text(json.dumps(base + added, indent=1, ensure_ascii=False) + "\n")
        sys.stdout.write(f"{len(base)} base sections + {len(added)} Firecrawl export sections\n")
        return
    jobs = [(split, part) for split, parts in PARTS.items() for part in parts]
    with ThreadPoolExecutor(max_workers=3) as workers:
        sections = [section for result in workers.map(scrape, jobs) for section in result]
    args.output.write_text(json.dumps(sections, indent=2, ensure_ascii=False) + "\n")
    for split, parts in PARTS.items():
        kept = sum(doc["split"] == split and any(FACT.search(clause) for clause in doc["clauses"])
                   for doc in sections)
        sys.stdout.write(f"{split}: {len(parts)} Firecrawl pages, {kept} sections with numeric facts\n")


if __name__ == "__main__":
    main()
