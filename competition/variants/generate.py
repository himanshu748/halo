from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "competition" / "variants"
ARTIFACTS = ROOT / "competition" / "artifacts"
RESULT_KEYS = {"metric", "unit", "repeats", "baseline", "value", "conditions", "points"}
DESCRIPTION = (
    "Adds a batched raw-text path for HF tokenizers in halo/data/preprocessed/tokenization.py and "
    "halo/data/pipeline/text_rows.py. It encodes 1,000 documents per call, writes token IDs directly into "
    "NumPy/Arrow arrays, and removes the second rejected-row filter while preserving EOS, truncation, packing "
    "and token IDs."
)
LIMITATIONS = (
    "Applies only to raw-text datasets with tokenizer_backend: hf. Chat, VLM and gigatoken paths are unchanged. "
    "The batched map holds up to 1,000 encoded documents before Arrow assembly, which can increase peak memory. "
    "Only the listed CPU reference row was measured; GPU training throughput and other datasets were not tested."
)
ACKNOWLEDGMENT = """## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @himanshu748, 2026-12-04
"""


class QuotedString(str):
    pass


class ManifestDumper(yaml.SafeDumper):
    pass


ManifestDumper.add_representer(
    QuotedString,
    lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"'),
)


def write_if_changed(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = content.encode() if isinstance(content, str) else content
    if not path.is_file() or path.read_bytes() != encoded:
        path.write_bytes(encoded)


def result_block(report: str) -> dict:
    match = re.search(r"(?m)^result:\n", report)
    if not match:
        raise ValueError("report has no result block")
    block = yaml.safe_load(report[match.end() :])
    if set(block) != RESULT_KEYS:
        raise ValueError(f"unexpected result keys: {sorted(block)}")
    if not block["points"]:
        raise ValueError("result block has no points")
    return block


def current_report(report: str, row: str, config: dict) -> dict | None:
    first = report.splitlines()[0] if report else ""
    match = re.fullmatch(rf"{re.escape(row)}: base ([0-9a-f]{{12}}), head ([0-9a-f]{{12}})", first)
    if not match or "\nresult:\n" not in report:
        return None
    base, head = match.groups()
    if not config["base_commit"].startswith(base) or not config["head_commit"].startswith(head):
        return None
    block = result_block(report)
    if config["base_commit"] not in block["conditions"] or row not in block["conditions"]:
        raise ValueError(f"{row}: result conditions do not match the configured base and row")
    return block


def sync_reports(measurements: Path, rows: list[str], config: dict) -> None:
    status_records = []
    status_path = measurements / "status.jsonl"
    if status_path.is_file():
        status_records = [json.loads(line) for line in status_path.read_text().splitlines() if line.strip()]
    for row in rows:
        report = ""
        for record in reversed(status_records):
            candidate = record.get("report", "")
            if (
                record.get("row") == row
                and record.get("exit") == 0
                and "\nresult:\n" in candidate
                and current_report(candidate, row, config) is not None
            ):
                report = candidate
                break
        source = measurements / "results" / row
        direct_report = source / "report.txt"
        if direct_report.is_file() and "\nresult:\n" in direct_report.read_text():
            direct = direct_report.read_text()
            if current_report(direct, row, config) is not None:
                report = direct
        if current_report(report, row, config) is not None:
            write_if_changed(ARTIFACTS / row / "report.txt", report)
            result_json = source / "result.json"
            if result_json.is_file():
                write_if_changed(ARTIFACTS / row / "result.json", result_json.read_bytes())


def load_current_results(rows: list[str], config: dict) -> dict[str, dict]:
    current = {}
    for row in rows:
        path = ARTIFACTS / row / "report.txt"
        if not path.is_file():
            continue
        block = current_report(path.read_text(), row, config)
        if block is not None:
            current[row] = block
    return current


def gain(block: dict) -> float:
    match = re.search(r"\bgain ([0-9]+(?:\.[0-9]+)?)", block["conditions"])
    if not match:
        raise ValueError("result conditions have no gain")
    return float(match.group(1))


def select_row(track_config: dict, current: dict[str, dict], preferred: str) -> tuple[str, dict | None]:
    prefix = track_config["prefix"]
    candidates = []
    for category in ("data-processing", "tokenization"):
        row = f"{prefix}-{category}-cpu16"
        if row in current:
            candidates.append((gain(current[row]), category == preferred, row))
    if not candidates:
        return f"{prefix}-{preferred}-cpu16", None
    row = max(candidates)[2]
    return row, current[row]


def run_command(row: str) -> str:
    return (
        'HF_HOME="/tmp/halo-hf-$(git rev-parse HEAD)" '
        f"python scripts/benchmarks/reference/compare.py measure {row} "
        '--root "/tmp/halo-reference-$(git rev-parse HEAD)"'
    )


def pending_notes(config: dict, row: str, block: dict | None) -> str:
    notes = [f"Provisional draft for head {config['head_commit']}; not the final reviewed submission."]
    if block is None:
        notes.append(f"No official result block is available for {row}; result fields are intentionally empty.")
    else:
        notes.append(f"Result values come unchanged from competition/artifacts/{row}/report.txt.")
    if not config["hardware"]:
        notes.append("run.hardware is empty because the CPU-only measurement workers recorded no GPU type.")
    if row not in config["verified_minutes"]:
        notes.append("run.minutes is empty pending verification of this row's exact reproduce command.")
    if not config["credits_confirmed"]:
        notes.append("builds_on and the completeness of agents require participant confirmation.")
    notes.append("Regenerate from final measurement reports before submission.")
    return " ".join(notes)


def build_manifest(track: str, track_config: dict, row: str, block: dict | None, rows: dict, config: dict, template: dict) -> dict:
    row_config = rows[row]
    result = {key: None for key in template["result"]}
    result.update({"metric": "", "unit": "", "conditions": "", "points": []})
    if block is not None:
        for key in result:
            if key != "seed":
                result[key] = block[key]
    manifest = dict(template)
    manifest.update(
        {
            "track": track,
            "title": "Batched Arrow-native tokenization for raw-text preparation",
            "description": DESCRIPTION,
            "base_commit": config["base_commit"],
            "artifacts": [],
            "builds_on": config["builds_on"],
            "agents": config["agents"],
            "notes": pending_notes(config, row, block),
            "limitations": LIMITATIONS,
            "extra": {"model": row_config["model"]["id"], "reference_row": row},
        }
    )
    manifest["run"] = dict(template["run"])
    manifest["run"].update(
        {
            "command": run_command(row),
            "config": row_config["config"],
            "gpus": 1,
            "hardware": config["hardware"],
            "minutes": config["verified_minutes"].get(row),
        }
    )
    manifest["result"] = result
    manifest["optimization"] = dict(template["optimization"])
    manifest["optimization"].update(
        {
            "category": row_config["category"],
            "dataset": row_config["dataset"]["id"],
            "subset": row_config["dataset"]["config"] or row_config["dataset"]["split"],
            "dataset_reason": "",
        }
    )
    manifest["finetune"] = dict(template["finetune"])
    manifest["partner"] = dict(template["partner"])
    manifest["final_review"] = False
    if block is not None:
        manifest["artifacts"].append(f"competition/artifacts/{row}/report.txt")
        result_json = ARTIFACTS / row / "result.json"
        if result_json.is_file():
            recorded = json.loads(result_json.read_text())
            if recorded.get("head_commit") == config["head_commit"]:
                manifest["artifacts"].append(f"competition/artifacts/{row}/result.json")
    validate_types(manifest, template)
    return manifest


def validate_types(value, template, path: str = "manifest") -> None:
    if isinstance(template, dict):
        if not isinstance(value, dict) or set(value) != set(template):
            raise ValueError(f"{path}: keys differ from the template")
        for key in template:
            if path == "manifest" and key == "extra":
                continue
            validate_types(value[key], template[key], f"{path}.{key}")
    elif isinstance(template, list):
        if not isinstance(value, list):
            raise ValueError(f"{path}: expected a list")
    elif template is not None and value is not None and type(value) is not type(template):
        raise ValueError(f"{path}: expected {type(template).__name__}, got {type(value).__name__}")
    if path == "manifest":
        if not all(isinstance(key, str) and isinstance(item, str) for key, item in value["extra"].items()):
            raise ValueError("manifest.extra: every key and value must be a string")
        if value["final_review"] is not False:
            raise ValueError("final_review must remain false")


def description(track: str, track_config: dict, row: str, block: dict | None, manifest: dict, config: dict) -> str:
    if block is None:
        result = f"No official result block is available for `{row}`. Baseline, value, repeats and points are intentionally empty."
    else:
        headline_gain = re.search(r"\bgain ([0-9]+(?:\.[0-9]+)?)", block["conditions"]).group(1)
        points = "\n".join(
            f"- {point['label']}: baseline {point['baseline']}, value {point['value']} {block['unit']}."
            for point in block["points"]
        )
        result = (
            f"Provisional headline: **{block['baseline']} → {block['value']} {block['unit']}**, "
            f"gain **{headline_gain}x**. This is not final.\n\n"
            f"- Repeats: {block['repeats']} per side; seed: not set for this CPU row.\n"
            f"- Conditions: {block['conditions']}\n{points}"
        )
    minutes = manifest["run"]["minutes"]
    timing = f"Verified runtime: {minutes} minutes." if minutes is not None else "Runtime is not verified for this row."
    hardware = manifest["run"]["hardware"] or "pending: the CPU-only worker had no GPU"
    builds_on = (
        "\n".join(f"- {entry}" for entry in config["builds_on"])
        if config["builds_on"]
        else "Pending participant confirmation. The committed head uses Halo's existing Hugging Face tokenizer and Arrow APIs."
    )
    return f"""# Submission

## Track

- Track: {track}
- Model: {manifest['extra']['model']}
- Category (optimization tracks): {manifest['optimization']['category']}
- Reference row (optimization tracks): {row}
- Best-use tracks: none
- Team lead: {config['team_lead']}
- Branch of the public fork that holds the final code: {track_config['branch']}

## What changed and why

Raw-text datasets using the HF tokenizer backend now take a batched path in `halo/data/preprocessed/tokenization.py` and `halo/data/pipeline/text_rows.py`. Each map encodes 1,000 documents per call and assembles token IDs directly into NumPy/Arrow arrays. Empty and non-string inputs are omitted during that map, removing the second rejected-row filter. EOS reservation, truncation, packing and the emitted token IDs stay aligned with the row processor, reducing host overhead without changing training rows.

## Result

{result}

## How to reproduce

```bash
{manifest['run']['command']}
```

The reference row runs on 16 pinned CPUs; the manifest declares 1 GPU as the kit requires for CPU rows. Hardware label: {hardware}. {timing}

## What it builds on

{builds_on}

## Limits

{LIMITATIONS}

{ACKNOWLEDGMENT}"""


def manifest_yaml(manifest: dict) -> str:
    output = dict(manifest)
    output["base_commit"] = QuotedString(manifest["base_commit"])
    output["extra"] = {key: QuotedString(value) for key, value in manifest["extra"].items()}
    return yaml.dump(output, Dumper=ManifestDumper, sort_keys=False, width=120)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    config = json.loads((VARIANTS / "tracks.json").read_text())
    template = yaml.safe_load((VARIANTS / "template.yaml").read_text())
    rows = {row["id"]: row for row in yaml.safe_load((ROOT / "scripts/benchmarks/reference/rows.yaml").read_text())["rows"]}
    expected_rows = [f"{track['prefix']}-{category}-cpu16" for track in config["tracks"].values() for category in ("data-processing", "tokenization")]
    if args.measurements:
        sync_reports(args.measurements, expected_rows, config)
    current = load_current_results(expected_rows, config)
    for track, track_config in config["tracks"].items():
        row, block = select_row(track_config, current, config["preferred_category"])
        manifest = build_manifest(track, track_config, row, block, rows, config, template)
        destination = ROOT / "competition" if track == config["reference_track"] else VARIANTS / track
        write_if_changed(destination / "submission.yaml", manifest_yaml(manifest))
        write_if_changed(destination / "SUBMISSION.md", description(track, track_config, row, block, manifest, config))
        print(f"{track}: {row} ({'measured' if block else 'pending'}) -> {destination}")


if __name__ == "__main__":
    main()
