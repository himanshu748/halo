"""Spend-bounded probes and paired wide-cap evaluation."""

import argparse
import json
import signal
from math import isclose
from pathlib import Path
from statistics import mean
from time import monotonic

from transformers import set_seed

from competition.ft_meta.evaluate import REASONING_EFFORT, SEEDS, generate, load_model_and_tokenizer, regression_rows
from competition.ft_meta.pivot_data import ROOT, accepted, frozen_split
from competition.ft_meta.pivot_provenance import probe_identity
from competition.ft_meta.score import completion_rate, score_arc, visible_answer

CAP = 1024
INITIAL_BATCH_SIZE = 8
LARGE_BATCH_SIZE = 32
PROBE_TIME_S = 350
PREFERENCE = ("sql", "schedule", "tool")
PROBE_TASKS = ("tool", "sql", "schedule")
WIDE_CAP = 4096
FOLLOWUP_CASES = (("schedule-small", CAP), ("schedule-small", WIDE_CAP), ("sql", WIDE_CAP))
FOLLOWUP_SPLIT = "confirm"


def settings(batch_size, cap=CAP):
    return {"max_new_tokens": cap, "batch_size": batch_size, "reasoning_effort": REASONING_EFFORT}


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def measure_task(model, tokenizer, task, rows, seed, batch_size, cap=CAP):
    set_seed(seed)
    prompts = [{**row, "messages": row["messages"][:-1]} for row in rows]
    outputs = list(generate(model, tokenizer, prompts, batch_size=batch_size, max_new_tokens=cap))
    outcomes = [accepted(task, row, visible_answer(text)) for row, text in zip(rows, outputs, strict=True)]
    return (
        {"accuracy": mean(outcomes), "completion_rate": completion_rate(outputs), "rows": len(rows)},
        dict(zip((row["id"] for row in rows), outputs, strict=True)),
    )


def choose(results):
    return next(
        (
            task
            for task in PREFERENCE
            if results[task].get("accuracy", 1) < 0.6 and results[task]["completion_rate"] >= 0.95
        ),
        None,
    )


def rescore_probe(report_path, raw_path, destination, source_freeze):
    report = json.loads(report_path.read_text())
    raw = json.loads(raw_path.read_text())
    split = report["split"]
    identity = probe_identity(split)
    source_digests = report.get("split_sha256")
    if source_digests is None and source_freeze:
        source_digests = {task: parts[split] for task, parts in json.loads(source_freeze.read_text()).items()}
    if set(raw) != {task for task, result in report["results"].items() if "accuracy" in result}:
        raise ValueError("Raw probe outputs do not cover all scored tasks")
    if source_digests is None or any(
        task not in identity["split_sha256"] or source_digests.get(task) != identity["split_sha256"][task]
        for task in raw
    ):
        raise ValueError("Cannot rescore changed or unverified probe prompts")
    for task, outputs_by_id in raw.items():
        rows = frozen_split(task, split)
        if list(outputs_by_id) != [row["id"] for row in rows]:
            raise ValueError(f"Raw probe IDs for {task} do not match the frozen split")
        outputs = list(outputs_by_id.values())
        outcomes = [accepted(task, row, visible_answer(text)) for row, text in zip(rows, outputs, strict=True)]
        report["results"][task].update(accuracy=mean(outcomes), completion_rate=completion_rate(outputs))
    report["winner"] = choose(report["results"])
    report.update(identity, rescored=True)
    write(destination, report)


def expire(_signum, _frame):
    raise TimeoutError("Probe reached its cost deadline")


def probe(output, split):
    rows = {task: frozen_split(task, split) for task in PROBE_TASKS}
    model, tokenizer = load_model_and_tokenizer()
    seed = {"probe": 17, "confirm": 29}[split]
    batch_size = INITIAL_BATCH_SIZE if split == "probe" else LARGE_BATCH_SIZE
    results, raw = {}, {}
    signal.signal(signal.SIGALRM, expire)
    for task in PROBE_TASKS:
        start = monotonic()
        signal.setitimer(signal.ITIMER_REAL, PROBE_TIME_S)
        try:
            results[task], raw[task] = measure_task(model, tokenizer, task, rows[task], seed, batch_size)
        except TimeoutError:
            results[task] = {"status": "cost_deadline"}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        results[task]["seconds"] = round(monotonic() - start, 3)
        write(output / f"{split}.generations.json", raw)
        print(json.dumps({"task": task, "split": split, **results[task]}), flush=True)  # noqa: T201
    write(
        output / f"{split}.json",
        {
            "settings": settings(batch_size),
            "split": split,
            "seed": seed,
            "results": results,
            "winner": choose(results),
            **probe_identity(split),
        },
    )


def select_followup(results):
    if set(results) != {f"{task}-{cap}" for task, cap in FOLLOWUP_CASES}:
        raise ValueError("Follow-up selection needs all three probe measurements")
    for task, cap in FOLLOWUP_CASES:
        result = results[f"{task}-{cap}"]
        if task == "schedule-small" and result["accuracy"] < 0.60 and result["completion_rate"] >= 0.95:
            return task, cap
    return "sql", WIDE_CAP


def followup_probe(output):
    rows = {task: frozen_split(task, FOLLOWUP_SPLIT) for task in ("schedule-small", "sql")}
    model, tokenizer = load_model_and_tokenizer()
    seed = 29
    results, raw = {}, {}
    for task, cap in FOLLOWUP_CASES:
        name = f"{task}-{cap}"
        start = monotonic()
        results[name], raw[name] = measure_task(model, tokenizer, task, rows[task], seed, LARGE_BATCH_SIZE, cap)
        results[name]["seconds"] = round(monotonic() - start, 3)
        write(output / "followup.generations.json", raw)
        print(json.dumps({"task": task, "cap": cap, **results[name]}), flush=True)  # noqa: T201
    task, cap = select_followup(results)
    write(
        output / "followup.json",
        {
            "split": FOLLOWUP_SPLIT,
            "seed": seed,
            "batch_size": LARGE_BATCH_SIZE,
            "reasoning_effort": REASONING_EFFORT,
            "results": results,
            "winner": task,
            "cap": cap,
            **probe_identity(FOLLOWUP_SPLIT),
        },
    )


def keep(means, task=None):
    base, adapter = means["base"], means["adapter"]
    arc_drop = base["arc_accuracy"] - adapter["arc_accuracy"]
    gain = adapter["accuracy"] - base["accuracy"]
    task_passed = (
        gain >= 0.08 - 1e-12
        if task == "sql"
        else base["accuracy"] < 0.60 and adapter["accuracy"] >= 0.70 and gain >= 0.20 - 1e-12
    )
    return (
        task_passed
        and min(base["completion_rate"], adapter["completion_rate"]) >= 0.95
        and (arc_drop < 1 / 32 or isclose(arc_drop, 1 / 32, rel_tol=0.0, abs_tol=1e-12))
    )


def paired(output, task, adapter, name, split, cap=CAP, followup=False):
    rows = frozen_split(task, split)
    arc = regression_rows()
    model, tokenizer = load_model_and_tokenizer(adapter)
    results, raw = {"base": {}, "adapter": {}}, {"base": {}, "adapter": {}}
    for seed in SEEDS:
        for variant in results:
            if variant == "base":
                with model.disable_adapter():
                    metrics, generations = measure_both(model, tokenizer, task, rows, arc, seed, cap)
            else:
                metrics, generations = measure_both(model, tokenizer, task, rows, arc, seed, cap)
            results[variant][seed] = metrics
            raw[variant][seed] = generations
            write(output / f"{name}.generations.json", raw)
            print(json.dumps({"task": task, "variant": variant, "seed": seed, **metrics}), flush=True)  # noqa: T201
    means = {
        variant: {k: mean(r[k] for r in runs.values()) for k in runs[SEEDS[0]] if k not in ("rows", "arc_rows")}
        for variant, runs in results.items()
    }
    write(
        output / f"{name}.json",
        {
            "settings": {
                **settings(LARGE_BATCH_SIZE, cap),
                "arc_batch_size": INITIAL_BATCH_SIZE,
                "arc_max_new_tokens": CAP,
            },
            "task": task,
            "split": split,
            "arc_ids": [r["id"] for r in arc],
            "runs": results,
            "mean": means,
            "keep": keep(means, task if followup else None),
            **probe_identity(split),
        },
    )


def measure_both(model, tokenizer, task, rows, arc, seed, cap):
    scores, task_outputs = measure_task(model, tokenizer, task, rows, seed, LARGE_BATCH_SIZE, cap)
    set_seed(seed)
    outputs = list(generate(model, tokenizer, arc, batch_size=INITIAL_BATCH_SIZE, max_new_tokens=CAP))
    scores.update(score_arc(arc, outputs), arc_completion_rate=completion_rate(outputs))
    return scores, {"task": task_outputs, "arc": dict(zip((r["id"] for r in arc), outputs, strict=True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--rescore-probe", nargs=3, type=Path, metavar=("REPORT", "RAW", "DESTINATION"))
    parser.add_argument("--source-freeze", type=Path)
    parser.add_argument("--probe", choices=("probe", "confirm", "followup"))
    parser.add_argument("--task", choices=(*PROBE_TASKS, "schedule-small"))
    parser.add_argument("--cap", type=int, choices=(CAP, WIDE_CAP), default=CAP)
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--adapter")
    parser.add_argument("--name", default="paired")
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    args = parser.parse_args()
    if args.rescore_probe:
        rescore_probe(*args.rescore_probe, args.source_freeze)
        return
    if bool(args.probe) == bool(args.task) or bool(args.task) != bool(args.adapter):
        parser.error("specify a probe round or both --task and --adapter")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe == "followup":
        followup_probe(args.output)
    elif args.probe:
        probe(args.output, args.probe)
    else:
        paired(args.output, args.task, args.adapter, args.name, args.split, args.cap, args.followup)


if __name__ == "__main__":
    main()
