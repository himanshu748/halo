"""Build deterministic, family-disjoint data for three executable tasks."""

import argparse
import hashlib
import json
import random
import sqlite3
from contextlib import closing
from functools import cache
from itertools import combinations
from pathlib import Path

from competition.ft_meta.challenge import ARC_REPO, payload, read_parquet, replay_rows, row
from competition.ft_meta.overlap import THRESHOLD, signature, verify_splits
from competition.ft_meta.score import unique_object

TASKS = ("tool", "sql", "schedule", "schedule-small")
SPLITS = {"train": 768, "dev": 64, "probe": 64, "confirm": 64, "test": 96}
FAMILIES = {
    "train": (0, 1, 3, 4, 5, 7, 9, 11, 12, 15, 18, 20, 23, 24, 26),
    "dev": (2, 16, 22),
    "probe": (6, 10, 25),
    "confirm": (8, 14, 19),
    "test": (13, 17, 21),
}
SMALL_SCHEDULE_FAMILIES = {
    "train": (0, 1, 3, 5, 6, 9, 11, 12, 14, 16),
    "dev": (2, 10),
    "probe": (4, 13),
    "confirm": (7, 15),
    "test": (8, 17),
}
SCHEDULE_LANES = ((0, 1, 0, 1, 0, 1), (0, 1, 1, 0, 0, 1), (1, 0, 1, 0, 1, 1))
MANIFEST = Path("competition/ft_meta/pivot-freeze.json")
ROOT = Path("/mnt/halo/ft-meta-pivot")
TOPICS = ("books", "garden", "office", "audio", "kitchen")
SITES = ("north", "south", "east", "west", "lake")
TOOL_SPEC = (
    "Compile one reservation request to a machine call. Return only one JSON object with keys name and arguments. "
    "Use name stock.reserve for COMMIT or stock.quote for QUOTE. In arguments send sku (the uppercase item code), "
    "destination (station, uppercase), quantity (integer), and tags (lowercase, unique, alphabetically sorted). "
    "For units expressed as cases, multiply cases by units per case and add any loose units. "
    "For a correction, the replacement supersedes the earlier value. For exclusions, subtract the excluded amount. "
    "If a fallback station is given, add fallback_destination (uppercase); never infer one. "
    "For timed requests only, add hold_minutes = hours * 60 + minutes. "
    "For a split shipment only, add shipment as [first delivery units, remaining units]. "
    "Ignore draft examples marked EXAMPLE. Do not add any other keys."
)
SQL_SPEC = (
    "Write a single read-only SQLite query, without prose. Schema: "
    "stores(id INTEGER, region TEXT); products(id INTEGER, category TEXT); "
    "sales(store_id INTEGER, product_id INTEGER, day INTEGER, units INTEGER, status TEXT). "
    "Join through the corresponding id columns. A category is represented in a region only if it has matching sales. "
    "Produce precisely the requested columns and ordering. Treat day bounds as inclusive."
)
SCHEDULE_SPEC = (
    "Find the optimal two-lane maintenance schedule. Start times are integer hours. "
    "Each task occupies its lane from start (inclusive) to start+duration (exclusive), within its listed inclusive start "
    "window. Tasks on a lane must not overlap. Every prerequisite must finish before or at the dependent task's start. "
    "First minimize the latest finish, then minimize the sum of priority times delay from earliest start. "
    "Any schedule tied on both objectives is valid. Return only a JSON object mapping each task ID to its integer start."
)


def tool_example(rng, factors):
    quantity_rule, timing, routing = factors
    sku = f"{rng.choice(('TP', 'WR', 'BX', 'MS'))}-{rng.randrange(100, 999)}"
    destination, fallback = rng.sample(SITES, 2)
    intent = rng.choice(("COMMIT", "QUOTE"))
    tags = rng.choices(TOPICS, k=rng.randint(3, 6))
    cases, per_case, loose = rng.randint(2, 7), rng.randint(4, 18), rng.randint(1, 6)
    quantity = cases * per_case + loose
    number = f"{cases} cases of {per_case} plus {loose} loose"
    if quantity_rule == 1:
        number = f"draft {quantity + 7} units, corrected to {number}"
    if quantity_rule == 2:
        removed = rng.randint(1, loose)
        quantity -= removed
        number += f"; exclude {removed} damaged units"
    args = {"sku": sku, "destination": destination.upper(), "quantity": quantity, "tags": sorted(set(tags))}
    routing_text = f"deliver to {destination}"
    if routing:
        routing_text += f"; fallback to {fallback}"
        args["fallback_destination"] = fallback.upper()
    if routing == 2:
        first = rng.randint(1, quantity - 1)
        routing_text += f"; split: deliver {first} units first, then the remainder"
        args["shipment"] = [first, quantity - first]
    clock = ""
    if timing:
        h, m = rng.randint(1, 8), rng.randint(5, 58)
        clock = f"; hold for {h} hours {m} minutes" if timing == 1 else f"; hold for {60 * h + m} minutes"
        args["hold_minutes"] = 60 * h + m
    tag_text = ", ".join(tag.upper() if rng.random() < 0.5 else tag for tag in tags)
    prompt = f"{intent} {sku.lower()}: {routing_text}{clock}. Quantity: {number}. Tags: {tag_text}."
    prompt += f" EXAMPLE (not a request): QUOTE {rng.choice(TOPICS)} with {rng.randrange(10, 90)} units."
    return (
        TOOL_SPEC,
        prompt,
        json.dumps(
            {"name": {"COMMIT": "stock.reserve", "QUOTE": "stock.quote"}[intent], "arguments": args},
            separators=(",", ":"),
        ),
        None,
    )


def sql_example(rng, factors):
    metric, filter_type, report = factors
    regions = rng.sample(SITES, 3)
    categories = rng.sample(TOPICS, 2)
    day = rng.randint(2, 7)
    status = rng.choice(("paid", "returned", "pending"))
    if (metric, filter_type, report, status) == (2, 0, 1, "returned"):
        status = "paid"
    threshold = rng.randint(2, 6)
    condition, explanation = [
        (f"x.day >= {day} AND x.status = '{status}'", f"from day {day} onward with status {status}"),
        (
            f"x.day BETWEEN {day} AND {day + 3} AND x.units >= {threshold}",
            f"on days {day}–{day + 3}, with at least {threshold} units per sale",
        ),
        (f"x.day <= {day + 3} AND x.status <> '{status}'", f"up to day {day + 3}, excluding status {status}"),
    ][filter_type]
    expr, description = [
        ("SUM(x.units)", "total units"),
        ("COUNT(DISTINCT x.store_id)", "number of distinct stores with matching sales"),
        ("SUM(CASE WHEN x.status = 'returned' THEN -x.units ELSE x.units END)", "net units (returns count negative)"),
    ][metric]
    quoted_regions = ", ".join(f"'{val}'" for val in regions)
    quoted_categories = ", ".join(f"'{val}'" for val in categories)
    grouping = (
        f"SELECT s.region, p.category, {expr} AS metric FROM sales x "
        "JOIN stores s ON s.id = x.store_id JOIN products p ON p.id = x.product_id "
        f"WHERE {condition} AND s.region IN ({quoted_regions}) AND p.category NOT IN ({quoted_categories}) "
        "GROUP BY s.region, p.category"
    )
    n = rng.choice((1, 2))
    min_metric = rng.randint(2, 9)
    if report == 0:
        ask = f"Return region, category and metric for the top {n} categories per region, ranked by metric descending; break ties by category ascending."
        result = f"SELECT region, category, metric FROM ranked WHERE rank <= {n} ORDER BY region, rank"
        query = (
            f"WITH grouped AS ({grouping}), ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY region "
            f"ORDER BY metric DESC, category) AS rank FROM grouped) {result}"
        )
        ask += " Sort by region ascending and then by rank."
    elif report == 1:
        ask = f"Return region and number of categories where the metric is at least {min_metric}. Omit regions with zero qualifying categories. Sort by region ascending."
        query = f"WITH grouped AS ({grouping}) SELECT region, COUNT(*) FROM grouped WHERE metric >= {min_metric} GROUP BY region ORDER BY region"
    else:
        ask = "Return category and its metric summed across the selected regions, but only if represented in every selected region. Sort by summed metric descending, then category ascending."
        query = f"WITH grouped AS ({grouping}) SELECT category, SUM(metric) FROM grouped GROUP BY category HAVING COUNT(*) = {len(regions)} ORDER BY SUM(metric) DESC, category"
    prompt = (
        f"Consider only sales {explanation} in regions {quoted_regions}; exclude categories {quoted_categories}. "
        f"Compute {description} per region and category. {ask}"
    )
    return SQL_SPEC, prompt, query, [rng.getrandbits(40) for _ in range(4)]


def schedule_lane_patterns(size):
    if size == 6:
        return SCHEDULE_LANES
    return tuple(dict.fromkeys(tuple(lane ^ pattern[0] for lane in pattern[:size]) for pattern in SCHEDULE_LANES))


def schedule_example(rng, factors, *, size=6):
    lane_pattern, dependency_pattern, window_pattern = factors
    names = rng.sample(("A", "B", "C", "D", "E", "F", "G", "H", "I", "J"), size)
    lanes = schedule_lane_patterns(size)[lane_pattern]
    deps = (((0, 3), (1, 4)), ((0, 2), (2, 4), (1, 5)), ((0, 3), (1, 3), (3, 5), (2, 4)))[dependency_pattern]
    cursors = [0, 0]
    task_rows = []
    for i, (name, lane) in enumerate(zip(names, lanes, strict=True)):
        parents = [names[a] for a, b in deps if b == i]
        dur = rng.randint(1, 3)
        feasible = max(cursors[lane], *(task_rows[names.index(p)][-1] for p in parents), 0)
        lo = max(0, feasible - rng.randrange(1, 4 + window_pattern))
        hi = feasible + rng.randrange(1 + window_pattern, 4 + window_pattern)
        priority = rng.randint(1, 8)
        cursors[lane] = feasible + dur
        task_rows.append((name, lane, dur, lo, hi, priority, parents, feasible + dur))
    tasks = [list(values[:-1]) for values in task_rows]
    answer = optimal_schedule(tasks)
    rng.shuffle(tasks)
    prompt = "Task / lane / duration / earliest start / latest start / priority / prerequisites\n" + "\n".join(
        f"{name} / {lane} / {dur} / {lo} / {hi} / {p} / {','.join(deps) or '-'}"
        for name, lane, dur, lo, hi, p, deps in tasks
    )
    return SCHEDULE_SPEC, prompt, json.dumps(answer, separators=(",", ":")), tasks


def objective(tasks, starts):
    if set(starts) != {t[0] for t in tasks} or any(type(s) is not int for s in starts.values()):
        return None
    ends = {name: starts[name] + dur for name, _, dur, *_ in tasks}
    if any(
        not lo <= starts[name] <= hi or any(ends[p] > starts[name] for p in deps)
        for name, _, _, lo, hi, _, deps in tasks
    ):
        return None
    if any(
        a[1] == b[1] and starts[a[0]] < ends[b[0]] and starts[b[0]] < ends[a[0]] for a, b in combinations(tasks, 2)
    ):
        return None
    return max(ends.values()), sum(p * (starts[name] - lo) for name, _, _, lo, _, p, _ in tasks)


def optimal_schedule(tasks):
    best_score = (float("inf"), float("inf"))
    best = None
    lanes = ([], [])
    starts, ends = {}, {}

    def search(i, finish, cost):
        nonlocal best_score, best
        if (finish, cost) >= best_score:
            return
        if i == len(tasks):
            best_score, best = (finish, cost), starts.copy()
            return
        name, lane, dur, lo, hi, priority, deps = tasks[i]
        earliest = max(lo, *(ends[p] for p in deps), 0)
        for start in range(earliest, hi + 1):
            end = start + dur
            if any(start < prev_end and prev_start < end for prev_start, prev_end in lanes[lane]):
                continue
            starts[name], ends[name] = start, end
            lanes[lane].append((start, end))
            search(i + 1, max(finish, end), cost + priority * (start - lo))
            lanes[lane].pop()
        starts.pop(name, None)
        ends.pop(name, None)

    search(0, 0, 0)
    if best is None:
        raise ValueError("Generated schedule is infeasible")
    return best


def database(seed, *, dense):
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE stores(id INTEGER, region TEXT); CREATE TABLE products(id INTEGER, category TEXT); "
        "CREATE TABLE sales(store_id INTEGER, product_id INTEGER, day INTEGER, units INTEGER, status TEXT);"
    )
    stores = len(SITES) * (12 if dense else 4)
    db.executemany("INSERT INTO stores VALUES (?, ?)", ((i, SITES[i % len(SITES)]) for i in range(stores)))
    db.executemany("INSERT INTO products VALUES (?, ?)", ((i, topic) for i, topic in enumerate(TOPICS * 3)))
    statuses = ("paid", "returned", "pending")
    if dense:
        rows = (
            (store, category + 5 * rng.randrange(3), day, rng.randint(6, 12) + 6 * (status != "returned"), status)
            for store in range(stores)
            for category in range(len(TOPICS))
            for day in (2, 6, 9)
            for status in statuses
        )
    else:
        rows = (
            (rng.randrange(stores), rng.randrange(15), rng.randint(0, 12), rng.randint(1, 10), rng.choice(statuses))
            for _ in range(rng.randint(160, 340))
        )
    db.executemany(
        "INSERT INTO sales VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    return db


def authorize_sql(action, arg1, arg2, _db_name, _source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg1 in ("stores", "products", "sales"):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 in (
        "abs",
        "avg",
        "coalesce",
        "count",
        "dense_rank",
        "ifnull",
        "max",
        "min",
        "nullif",
        "rank",
        "round",
        "row_number",
        "sum",
        "total",
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def sql_results(query, seed, *, dense=False):
    if len(query) > 8192:
        return None
    with closing(database(seed, dense=dense)) as db:
        db.set_authorizer(authorize_sql)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        db.set_progress_handler(lambda: 1, 300_000)
        try:
            cursor = db.execute(query)
            return (len(cursor.description), cursor.fetchmany(100)) if cursor.description is not None else None
        except sqlite3.Error:
            return None


def accepted(task, example, answer):
    gold = example["messages"][-1]["content"]
    if task == "sql":
        if answer.startswith(("```sql\n", "```\n")) and answer.endswith("```"):
            answer = answer.split("\n", 1)[1][:-3].strip()
        fixtures = [(seed, i == 0) for i, seed in enumerate(example["checker"])]
        expected = [sql_results(gold, seed, dense=dense) for seed, dense in fixtures]
        if any(result is None for result in expected) or not any(result[1] for result in expected):
            raise ValueError(f"Reference SQL failed or had no rows on every fixture: {example['id']}")
        for (seed, dense), result in zip(fixtures, expected, strict=True):
            if sql_results(answer, seed, dense=dense) != result:
                return False
        return True
    try:
        decoded = json.loads(answer, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return False
    if not isinstance(decoded, dict):
        return False
    if task in ("schedule", "schedule-small"):
        return objective(example["checker"], decoded) == objective(example["checker"], json.loads(gold))
    return json.dumps(decoded, sort_keys=True) == json.dumps(json.loads(gold), sort_keys=True)


def candidates(task, split):
    rng = random.Random(f"halo-ft-meta-pivot-v1:{task}:{split}")
    build = {
        "tool": tool_example,
        "sql": sql_example,
        "schedule": schedule_example,
        "schedule-small": schedule_example,
    }[task]
    families = families_for(task, split)
    options = {"size": 5} if task == "schedule-small" else {}
    for serial in range(30 * SPLITS[split]):
        family = families[serial % len(families)]
        factors = family // 9, family // 3 % 3, family % 3
        system, prompt, answer, checker = build(rng, factors, **options)
        example = row(f"{task}-{split}-{serial:05d}", f"{task}-{family:02d}", prompt, answer, system=system)
        yield {**example, "checker": checker}


def families_for(task, split):
    return (SMALL_SCHEDULE_FAMILIES if task == "schedule-small" else FAMILIES)[split]


@cache
def frozen_groups(task):
    groups = {}
    prior = []
    distinct = set()
    for split in ("test", "probe", "confirm", "dev", "train"):
        rows, signatures = [], []
        families = families_for(task, split)
        counts = dict.fromkeys(families, 0)
        for example in candidates(task, split):
            family = int(example["family"].rsplit("-", 1)[1])
            n, extra = divmod(SPLITS[split], len(counts))
            if counts[family] >= n + (families.index(family) < extra):
                continue
            words, trigrams = signature(example)
            if words in distinct or any(
                len(trigrams & other) >= THRESHOLD * (len(trigrams) + len(other) - len(trigrams & other))
                for other in prior
            ):
                continue
            distinct.add(words)
            signatures.append(trigrams)
            rows.append(example)
            counts[family] += 1
            if len(rows) == SPLITS[split]:
                break
        if len(rows) != SPLITS[split]:
            raise ValueError(f"Could not generate enough independent {task}/{split} rows")
        prior.extend(signatures)
        groups[split] = rows
    return groups


def digest(rows):
    return hashlib.sha256(payload(rows)).hexdigest()


def metadata():
    result = {}
    for task in TASKS:
        groups = frozen_groups(task)
        verify_splits(groups)
        result[task] = {split: digest(rows) for split, rows in groups.items()}
    return result


def frozen_split(task, split):
    rows = frozen_groups(task)[split]
    if digest(rows) != json.loads(MANIFEST.read_text())[task][split]:
        raise ValueError(f"Frozen {task}/{split} changed")
    return rows


def prepare(task, output):
    train = frozen_split(task, "train")
    replay = replay_rows(
        read_parquet(f"{ARC_REPO}/train-00000-of-00001.parquet"),
        read_parquet(f"{ARC_REPO}/test-00000-of-00001.parquet"),
    )
    prior = json.loads(Path("competition/ft_meta/challenge_data/manifest.json").read_text())
    if digest(replay) != prior["splits"]["replay"]["sha256"]:
        raise ValueError("ARC replay no longer matches its pinned digest")
    verify_splits({**frozen_groups(task), "replay": replay})
    output.mkdir(parents=True, exist_ok=True)
    (output / "train.jsonl").write_bytes(
        payload([{key: val for key, val in example.items() if key != "checker"} for example in train + replay])
    )
    print(f"Verified non-overlap: {task} held-out families and 192 ARC replay rows against the full ARC test split.")  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps(metadata(), indent=2))  # noqa: T201
    elif args.task:
        prepare(args.task, args.output)
    elif metadata() != json.loads(MANIFEST.read_text()):
        raise ValueError("Frozen split digest mismatch")
    else:
        print("Verified frozen split digests, held-out families, and prompt overlap for all tasks.")  # noqa: T201


if __name__ == "__main__":
    main()
