"""Compound analytical SQLite task generators with deterministic reference SQL.

Each task family combines multiple real-world SQLite pitfalls:
- Fan-out double counting across two 1-to-many child tables
- NULL-safe anti-joins (NOT IN trap with NULL foreign keys)
- LEFT JOIN ON vs WHERE filter placement and zero-activity entity preservation
- DENSE_RANK ties + deterministic tie-breakers
- SQLite integer division vs floating-point percentages
- Month-over-month LAG + cumulative running totals
- Conditional pivoting with deterministic tie-breaking
- Group average including zero-activity entities in the denominator
- Weighted averages vs naive AVG
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from schemas import DomainSpec, build_schema_sql, build_seed_sql

SYSTEM_PROMPT = (
    "You are an expert SQLite analytical engineer. Given a SQLite schema and an analytical "
    "question, write a single read-only SQLite query (SELECT or WITH ... SELECT) that returns "
    "the exact columns, rounding, NULL handling, and ordering requested. "
    "Watch out for fan-out double counting when joining multiple child tables, NOT IN traps with "
    "NULL foreign keys, LEFT JOIN filter placement (ON vs WHERE), SQLite integer division, and "
    "zero-activity entities. Return the final SQL query inside a single ```sql ... ``` block."
)


@dataclass(frozen=True)
class SqlTask:
    task_id: str
    split: str
    domain_id: str
    family: str
    variant: int
    db_seed: int
    schema_sql: str
    seed_sql: str
    question: str
    reference_sql: str
    prompt: str


def _format_prompt(d: DomainSpec, schema_sql: str, question: str) -> str:
    return (
        f"Domain: {d.domain_title}\n\n"
        f"SQLite Schema:\n```sql\n{schema_sql}\n```\n\n"
        f"Task:\n{question}\n\n"
        "Requirements:\n"
        "- Write one valid SQLite read-only query (`SELECT` or `WITH ... SELECT`).\n"
        "- Match every requested column alias, rounding (`ROUND(..., 2)`), NULL/zero rule, and `ORDER BY`.\n"
        "- Output your final query in a ```sql``` code block."
    )


def _task_fanout_net_margin(d: DomainSpec, variant: int) -> tuple[str, str]:
    p_status = d.parent_statuses[0] if variant % 2 == 0 else d.parent_statuses[2]
    cat = d.child_a_cats[variant % 3]
    b_status = d.child_b_statuses[0]
    question = (
        f"For EVERY entity in `{d.entity_table}` (including entities with zero matching records), "
        f"compute their `{d.parent_table}` activity where `{d.parent_status} = '{p_status}'`:\n"
        f"1. `{d.entity_name}`\n"
        f"2. `qualifying_parents`: count of distinct `{d.parent_id}` with `{d.parent_status} = '{p_status}'` (0 if none)\n"
        f"3. `parent_fee_total`: `ROUND(COALESCE(SUM({d.parent_amount}), 0.0), 2)` across those qualifying parents (do NOT double-count across child rows)\n"
        f"4. `cat_gross`: `ROUND(COALESCE(SUM({d.child_a_qty} * {d.child_a_unit_val}), 0.0), 2)` from `{d.child_a_table}` "
        f"for those qualifying parents where `{d.child_a_cat} = '{cat}'`\n"
        f"5. `adj_total`: `ROUND(COALESCE(SUM({d.child_b_amt}), 0.0), 2)` from `{d.child_b_table}` "
        f"for those qualifying parents where `{d.child_b_status} = '{b_status}'`\n"
        f"6. `adj_pct_of_gross`: `ROUND(100.0 * adj_total / cat_gross, 2)` when `cat_gross > 0`, otherwise `NULL`\n"
        f"Order by `cat_gross DESC, {d.entity_name} ASC`."
    )
    sql = f"""WITH qp AS (
    SELECT {d.parent_id}, {d.entity_id}, {d.parent_amount}
    FROM {d.parent_table}
    WHERE {d.parent_status} = '{p_status}'
),
p_agg AS (
    SELECT {d.entity_id}, COUNT(*) AS qualifying_parents, SUM({d.parent_amount}) AS parent_fee_total
    FROM qp
    GROUP BY {d.entity_id}
),
a_agg AS (
    SELECT qp.{d.entity_id}, SUM(a.{d.child_a_qty} * a.{d.child_a_unit_val}) AS cat_gross
    FROM qp
    JOIN {d.child_a_table} a ON a.{d.parent_id} = qp.{d.parent_id}
    WHERE a.{d.child_a_cat} = '{cat}'
    GROUP BY qp.{d.entity_id}
),
b_agg AS (
    SELECT qp.{d.entity_id}, SUM(b.{d.child_b_amt}) AS adj_total
    FROM qp
    JOIN {d.child_b_table} b ON b.{d.parent_id} = qp.{d.parent_id}
    WHERE b.{d.child_b_status} = '{b_status}'
    GROUP BY qp.{d.entity_id}
)
SELECT
    e.{d.entity_name} AS {d.entity_name},
    COALESCE(p.qualifying_parents, 0) AS qualifying_parents,
    ROUND(COALESCE(p.parent_fee_total, 0.0), 2) AS parent_fee_total,
    ROUND(COALESCE(a.cat_gross, 0.0), 2) AS cat_gross,
    ROUND(COALESCE(b.adj_total, 0.0), 2) AS adj_total,
    CASE
        WHEN COALESCE(a.cat_gross, 0.0) > 0
        THEN ROUND(100.0 * COALESCE(b.adj_total, 0.0) / a.cat_gross, 2)
        ELSE NULL
    END AS adj_pct_of_gross
FROM {d.entity_table} e
LEFT JOIN p_agg p ON p.{d.entity_id} = e.{d.entity_id}
LEFT JOIN a_agg a ON a.{d.entity_id} = e.{d.entity_id}
LEFT JOIN b_agg b ON b.{d.entity_id} = e.{d.entity_id}
ORDER BY cat_gross DESC, e.{d.entity_name} ASC;"""
    return question, sql


def _task_null_safe_antijoin_summary(d: DomainSpec, variant: int) -> tuple[str, str]:
    p_status = d.parent_statuses[0]
    reason = d.child_b_reasons[variant % 3]
    question = (
        f"Find all entities in `{d.entity_table}` that have AT LEAST ONE `{d.parent_table}` row with "
        f"`{d.parent_status} = '{p_status}'` AND ZERO `{d.child_b_table}` rows with `{d.child_b_reason} = '{reason}'` "
        f"attached to any of their `{d.parent_table}` rows (note: `{d.child_b_table}.{d.parent_id}` may contain NULLs). "
        f"Return:\n"
        f"1. `{d.entity_name}`\n"
        f"2. `valid_parent_count`: count of `{d.parent_table}` rows with `{d.parent_status} = '{p_status}'`\n"
        f"3. `avg_parent_amount`: `ROUND(AVG({d.parent_amount}), 2)` across those `{p_status}` rows\n"
        f"Order by `valid_parent_count DESC, {d.entity_name} ASC`."
    )
    sql = f"""SELECT
    e.{d.entity_name} AS {d.entity_name},
    COUNT(p.{d.parent_id}) AS valid_parent_count,
    ROUND(AVG(p.{d.parent_amount}), 2) AS avg_parent_amount
FROM {d.entity_table} e
JOIN {d.parent_table} p
    ON p.{d.entity_id} = e.{d.entity_id}
   AND p.{d.parent_status} = '{p_status}'
WHERE NOT EXISTS (
    SELECT 1
    FROM {d.parent_table} p2
    JOIN {d.child_b_table} b ON b.{d.parent_id} = p2.{d.parent_id}
    WHERE p2.{d.entity_id} = e.{d.entity_id}
      AND b.{d.child_b_reason} = '{reason}'
)
GROUP BY e.{d.entity_id}, e.{d.entity_name}
ORDER BY valid_parent_count DESC, e.{d.entity_name} ASC;"""
    return question, sql


def _task_left_join_group_activity(d: DomainSpec, variant: int) -> tuple[str, str]:
    p_status = d.parent_statuses[0]
    cutoff = "2025-03-01" if variant % 2 == 0 else "2025-02-01"
    cat = d.child_a_cats[variant % 3]
    question = (
        f"For EVERY distinct `{d.entity_group}` in `{d.entity_table}`, compute:\n"
        f"1. `{d.entity_group}`\n"
        f"2. `total_entities`: total number of entities in that group\n"
        f"3. `active_entities`: number of distinct entities in that group with at least one `{d.parent_table}` row "
        f"having `{d.parent_status} = '{p_status}'` and `{d.parent_date} >= '{cutoff}'`\n"
        f"4. `active_pct`: `ROUND(100.0 * active_entities / total_entities, 2)`\n"
        f"5. `filtered_cat_gross`: `ROUND(COALESCE(SUM({d.child_a_qty} * {d.child_a_unit_val}), 0.0), 2)` from `{d.child_a_table}` "
        f"where `{d.child_a_cat} = '{cat}'` for those same qualifying `{d.parent_table}` rows\n"
        f"Order by `{d.entity_group} ASC`."
    )
    sql = f"""WITH qp AS (
    SELECT {d.parent_id}, {d.entity_id}
    FROM {d.parent_table}
    WHERE {d.parent_status} = '{p_status}'
      AND {d.parent_date} >= '{cutoff}'
),
entity_cat AS (
    SELECT qp.{d.entity_id}, SUM(a.{d.child_a_qty} * a.{d.child_a_unit_val}) AS cat_gross
    FROM qp
    JOIN {d.child_a_table} a ON a.{d.parent_id} = qp.{d.parent_id}
    WHERE a.{d.child_a_cat} = '{cat}'
    GROUP BY qp.{d.entity_id}
),
active_e AS (
    SELECT DISTINCT {d.entity_id} FROM qp
)
SELECT
    e.{d.entity_group} AS {d.entity_group},
    COUNT(e.{d.entity_id}) AS total_entities,
    COUNT(ae.{d.entity_id}) AS active_entities,
    ROUND(100.0 * COUNT(ae.{d.entity_id}) / COUNT(e.{d.entity_id}), 2) AS active_pct,
    ROUND(COALESCE(SUM(ec.cat_gross), 0.0), 2) AS filtered_cat_gross
FROM {d.entity_table} e
LEFT JOIN active_e ae ON ae.{d.entity_id} = e.{d.entity_id}
LEFT JOIN entity_cat ec ON ec.{d.entity_id} = e.{d.entity_id}
GROUP BY e.{d.entity_group}
ORDER BY e.{d.entity_group} ASC;"""
    return question, sql


def _task_dense_rank_within_group(d: DomainSpec, variant: int) -> tuple[str, str]:
    excl_status = d.parent_statuses[1]
    top_k = 2 if variant % 2 == 0 else 3
    question = (
        f"Rank EVERY entity in `{d.entity_table}` within its `{d.entity_group}` by `total_gross`, defined as "
        f"`ROUND(COALESCE(SUM({d.child_a_qty} * {d.child_a_unit_val}), 0.0), 2)` from `{d.child_a_table}` across all "
        f"`{d.parent_table}` rows where `{d.parent_status} != '{excl_status}'` (entities with no such rows have `total_gross = 0.0`). "
        f"Use `DENSE_RANK() OVER (PARTITION BY {d.entity_group} ORDER BY total_gross DESC)` as `dr` and keep all rows with `dr <= {top_k}` "
        f"(preserving ties). Return `{d.entity_group}`, `{d.entity_name}`, `total_gross`, `dr`. "
        f"Order by `{d.entity_group} ASC, dr ASC, {d.entity_name} ASC`."
    )
    sql = f"""WITH entity_totals AS (
    SELECT
        e.{d.entity_group} AS {d.entity_group},
        e.{d.entity_name} AS {d.entity_name},
        ROUND(COALESCE(SUM(a.{d.child_a_qty} * a.{d.child_a_unit_val}), 0.0), 2) AS total_gross
    FROM {d.entity_table} e
    LEFT JOIN {d.parent_table} p
        ON p.{d.entity_id} = e.{d.entity_id}
       AND p.{d.parent_status} != '{excl_status}'
    LEFT JOIN {d.child_a_table} a
        ON a.{d.parent_id} = p.{d.parent_id}
    GROUP BY e.{d.entity_id}, e.{d.entity_group}, e.{d.entity_name}
),
ranked AS (
    SELECT
        {d.entity_group},
        {d.entity_name},
        total_gross,
        DENSE_RANK() OVER (PARTITION BY {d.entity_group} ORDER BY total_gross DESC) AS dr
    FROM entity_totals
)
SELECT {d.entity_group}, {d.entity_name}, total_gross, dr
FROM ranked
WHERE dr <= {top_k}
ORDER BY {d.entity_group} ASC, dr ASC, {d.entity_name} ASC;"""
    return question, sql


def _task_mom_growth_and_cum(d: DomainSpec, variant: int) -> tuple[str, str]:
    s1 = d.parent_statuses[0]
    s2 = d.parent_statuses[2] if variant % 2 == 0 else d.parent_statuses[1]
    question = (
        f"For `{d.parent_table}` rows where `{d.parent_status} IN ('{s1}', '{s2}')`, group by calendar month "
        f"`ym = strftime('%Y-%m', {d.parent_date})` and compute:\n"
        f"1. `ym`\n"
        f"2. `month_total`: `ROUND(SUM({d.parent_amount}), 2)`\n"
        f"3. `prev_month_total`: the previous month's `month_total` using `LAG` ordered by `ym ASC` (`NULL` for the first month)\n"
        f"4. `mom_delta_pct`: `ROUND(100.0 * (month_total - prev_month_total) / prev_month_total, 2)` when `prev_month_total` is not NULL and != 0, else `NULL`\n"
        f"5. `cum_total`: `ROUND(SUM(month_total) OVER (ORDER BY ym ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2)`\n"
        f"Order by `ym ASC`."
    )
    sql = f"""WITH monthly AS (
    SELECT
        strftime('%Y-%m', {d.parent_date}) AS ym,
        ROUND(SUM({d.parent_amount}), 2) AS month_total
    FROM {d.parent_table}
    WHERE {d.parent_status} IN ('{s1}', '{s2}')
    GROUP BY strftime('%Y-%m', {d.parent_date})
),
with_lag AS (
    SELECT
        ym,
        month_total,
        LAG(month_total) OVER (ORDER BY ym ASC) AS prev_month_total
    FROM monthly
)
SELECT
    ym,
    month_total,
    prev_month_total,
    CASE
        WHEN prev_month_total IS NOT NULL AND prev_month_total != 0
        THEN ROUND(100.0 * (month_total - prev_month_total) / prev_month_total, 2)
        ELSE NULL
    END AS mom_delta_pct,
    ROUND(SUM(month_total) OVER (ORDER BY ym ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cum_total
FROM with_lag
ORDER BY ym ASC;"""
    return question, sql


def _task_multi_child_b_audit(d: DomainSpec, variant: int) -> tuple[str, str]:
    min_b = 2 if variant % 2 == 0 else 1
    question = (
        f"Find all `{d.parent_table}` records that have AT LEAST {min_b} matching row(s) in `{d.child_b_table}` "
        f"(any `{d.child_b_status}`). Without fan-out double counting between `{d.child_a_table}` and `{d.child_b_table}`, return:\n"
        f"1. `{d.parent_id}`\n"
        f"2. `{d.entity_name}`\n"
        f"3. `child_a_count`: number of `{d.child_a_table}` rows for that `{d.parent_id}` (0 if none)\n"
        f"4. `child_b_count`: number of `{d.child_b_table}` rows for that `{d.parent_id}`\n"
        f"5. `child_b_sum`: `ROUND(SUM({d.child_b_amt}), 2)` across `{d.child_b_table}` rows for that `{d.parent_id}`\n"
        f"6. `adj_to_parent_pct`: `ROUND(100.0 * child_b_sum / {d.parent_amount}, 2)` when `{d.parent_amount} > 0`, else `NULL`\n"
        f"Order by `child_b_sum DESC, {d.parent_id} ASC`."
    )
    sql = f"""WITH b_agg AS (
    SELECT
        {d.parent_id},
        COUNT(*) AS child_b_count,
        ROUND(SUM({d.child_b_amt}), 2) AS child_b_sum
    FROM {d.child_b_table}
    WHERE {d.parent_id} IS NOT NULL
    GROUP BY {d.parent_id}
    HAVING COUNT(*) >= {min_b}
),
a_agg AS (
    SELECT {d.parent_id}, COUNT(*) AS child_a_count
    FROM {d.child_a_table}
    GROUP BY {d.parent_id}
)
SELECT
    p.{d.parent_id} AS {d.parent_id},
    e.{d.entity_name} AS {d.entity_name},
    COALESCE(a.child_a_count, 0) AS child_a_count,
    b.child_b_count AS child_b_count,
    b.child_b_sum AS child_b_sum,
    CASE
        WHEN p.{d.parent_amount} > 0
        THEN ROUND(100.0 * b.child_b_sum / p.{d.parent_amount}, 2)
        ELSE NULL
    END AS adj_to_parent_pct
FROM b_agg b
JOIN {d.parent_table} p ON p.{d.parent_id} = b.{d.parent_id}
JOIN {d.entity_table} e ON e.{d.entity_id} = p.{d.entity_id}
LEFT JOIN a_agg a ON a.{d.parent_id} = p.{d.parent_id}
ORDER BY b.child_b_sum DESC, p.{d.parent_id} ASC;"""
    return question, sql


def _task_category_pivot(d: DomainSpec, variant: int) -> tuple[str, str]:
    p_status = d.parent_statuses[0] if variant % 2 == 0 else d.parent_statuses[2]
    c0, c1, c2 = d.child_a_cats
    sorted_cats = sorted([c0, c1, c2])
    question = (
        f"For EVERY entity in `{d.entity_table}` (including zero-activity entities), pivot `{d.child_a_table}` gross "
        f"(`{d.child_a_qty} * {d.child_a_unit_val}`) across the three `{d.child_a_cat}` values ONLY for `{d.parent_table}` rows "
        f"with `{d.parent_status} = '{p_status}'`:\n"
        f"1. `{d.entity_name}`\n"
        f"2. `cat0_gross`: `ROUND(COALESCE(SUM(...), 0.0), 2)` for `{d.child_a_cat} = '{c0}'`\n"
        f"3. `cat1_gross`: `ROUND(COALESCE(SUM(...), 0.0), 2)` for `{d.child_a_cat} = '{c1}'`\n"
        f"4. `cat2_gross`: `ROUND(COALESCE(SUM(...), 0.0), 2)` for `{d.child_a_cat} = '{c2}'`\n"
        f"5. `dominant_cat`: the `{d.child_a_cat}` name with the highest gross among `'{c0}'`, `'{c1}'`, `'{c2}'`, "
        f"breaking ties in alphabetical order of category name (`'{sorted_cats[0]}'` < `'{sorted_cats[1]}'` < `'{sorted_cats[2]}'`), "
        f"or `'none'` if all three are 0.\n"
        f"Order by `{d.entity_name} ASC`."
    )
    val_for = {c0: "cat0_gross", c1: "cat1_gross", c2: "cat2_gross"}
    s0, s1, s2 = sorted_cats
    sql = f"""WITH piv AS (
    SELECT
        e.{d.entity_name} AS {d.entity_name},
        ROUND(COALESCE(SUM(CASE WHEN a.{d.child_a_cat} = '{c0}' THEN a.{d.child_a_qty} * a.{d.child_a_unit_val} ELSE 0.0 END), 0.0), 2) AS cat0_gross,
        ROUND(COALESCE(SUM(CASE WHEN a.{d.child_a_cat} = '{c1}' THEN a.{d.child_a_qty} * a.{d.child_a_unit_val} ELSE 0.0 END), 0.0), 2) AS cat1_gross,
        ROUND(COALESCE(SUM(CASE WHEN a.{d.child_a_cat} = '{c2}' THEN a.{d.child_a_qty} * a.{d.child_a_unit_val} ELSE 0.0 END), 0.0), 2) AS cat2_gross
    FROM {d.entity_table} e
    LEFT JOIN {d.parent_table} p
        ON p.{d.entity_id} = e.{d.entity_id}
       AND p.{d.parent_status} = '{p_status}'
    LEFT JOIN {d.child_a_table} a
        ON a.{d.parent_id} = p.{d.parent_id}
    GROUP BY e.{d.entity_id}, e.{d.entity_name}
)
SELECT
    {d.entity_name},
    cat0_gross,
    cat1_gross,
    cat2_gross,
    CASE
        WHEN cat0_gross = 0 AND cat1_gross = 0 AND cat2_gross = 0 THEN 'none'
        WHEN {val_for[s0]} >= {val_for[s1]} AND {val_for[s0]} >= {val_for[s2]} THEN '{s0}'
        WHEN {val_for[s1]} >= {val_for[s2]} THEN '{s1}'
        ELSE '{s2}'
    END AS dominant_cat
FROM piv
ORDER BY {d.entity_name} ASC;"""
    return question, sql


def _task_orphan_audit(d: DomainSpec, variant: int) -> tuple[str, str]:
    b_status = d.child_b_statuses[0] if variant % 2 == 0 else d.child_b_statuses[1]
    question = (
        f"Produce a single-row data-quality audit of `{d.entity_table}`, `{d.parent_table}`, and `{d.child_b_table}` with:\n"
        f"1. `entities_without_parents`: count of `{d.entity_table}` rows with zero matching `{d.parent_table}` rows\n"
        f"2. `parents_without_status_b`: count of `{d.parent_table}` rows that have zero matching `{d.child_b_table}` rows "
        f"with `{d.child_b_status} = '{b_status}'` (handle NULL `{d.parent_id}` values in `{d.child_b_table}` safely)\n"
        f"3. `orphan_child_b_count`: count of `{d.child_b_table}` rows where `{d.parent_id} IS NULL`\n"
        f"4. `orphan_child_b_amt`: `ROUND(COALESCE(SUM({d.child_b_amt}), 0.0), 2)` across those orphan `{d.child_b_table}` rows."
    )
    sql = f"""SELECT
    (SELECT COUNT(*)
     FROM {d.entity_table} e
     WHERE NOT EXISTS (
         SELECT 1 FROM {d.parent_table} p WHERE p.{d.entity_id} = e.{d.entity_id}
     )) AS entities_without_parents,
    (SELECT COUNT(*)
     FROM {d.parent_table} p
     WHERE NOT EXISTS (
         SELECT 1 FROM {d.child_b_table} b
         WHERE b.{d.parent_id} = p.{d.parent_id}
           AND b.{d.child_b_status} = '{b_status}'
     )) AS parents_without_status_b,
    (SELECT COUNT(*)
     FROM {d.child_b_table}
     WHERE {d.parent_id} IS NULL) AS orphan_child_b_count,
    (SELECT ROUND(COALESCE(SUM({d.child_b_amt}), 0.0), 2)
     FROM {d.child_b_table}
     WHERE {d.parent_id} IS NULL) AS orphan_child_b_amt;"""
    return question, sql


def _task_above_group_avg(d: DomainSpec, variant: int) -> tuple[str, str]:
    excl_status = d.parent_statuses[1] if variant % 2 == 0 else d.parent_statuses[2]
    question = (
        f"Compute each entity's `entity_total = ROUND(COALESCE(SUM({d.parent_amount}), 0.0), 2)` across `{d.parent_table}` rows "
        f"where `{d.parent_status} != '{excl_status}'` (zero-activity entities have `entity_total = 0.0` and MUST be included "
        f"in their `{d.entity_group}` average denominator). Return only entities where `entity_total > group_avg`:\n"
        f"1. `{d.entity_group}`\n"
        f"2. `{d.entity_name}`\n"
        f"3. `entity_total`\n"
        f"4. `group_avg`: `ROUND(AVG(entity_total) OVER (PARTITION BY {d.entity_group}), 2)`\n"
        f"5. `diff_from_avg`: `ROUND(entity_total - group_avg, 2)` (using the rounded `group_avg` or exact? use `ROUND(entity_total - AVG(entity_total) OVER (PARTITION BY {d.entity_group}), 2)`)\n"
        f"Order by `{d.entity_group} ASC, diff_from_avg DESC, {d.entity_name} ASC`."
    )
    sql = f"""WITH et AS (
    SELECT
        e.{d.entity_group} AS {d.entity_group},
        e.{d.entity_name} AS {d.entity_name},
        ROUND(COALESCE(SUM(p.{d.parent_amount}), 0.0), 2) AS entity_total
    FROM {d.entity_table} e
    LEFT JOIN {d.parent_table} p
        ON p.{d.entity_id} = e.{d.entity_id}
       AND p.{d.parent_status} != '{excl_status}'
    GROUP BY e.{d.entity_id}, e.{d.entity_group}, e.{d.entity_name}
),
with_avg AS (
    SELECT
        {d.entity_group},
        {d.entity_name},
        entity_total,
        AVG(entity_total) OVER (PARTITION BY {d.entity_group}) AS raw_group_avg
    FROM et
)
SELECT
    {d.entity_group},
    {d.entity_name},
    entity_total,
    ROUND(raw_group_avg, 2) AS group_avg,
    ROUND(entity_total - raw_group_avg, 2) AS diff_from_avg
FROM with_avg
WHERE entity_total > raw_group_avg
ORDER BY {d.entity_group} ASC, diff_from_avg DESC, {d.entity_name} ASC;"""
    return question, sql


def _task_weighted_unit_val_share(d: DomainSpec, variant: int) -> tuple[str, str]:
    p_status = d.parent_statuses[0]
    excl_b_status = d.child_b_statuses[0] if variant % 2 == 0 else d.child_b_statuses[1]
    question = (
        f"Consider `{d.child_a_table}` rows belonging to `{d.parent_table}` rows that have `{d.parent_status} = '{p_status}'` "
        f"AND have NO matching `{d.child_b_table}` row with `{d.child_b_status} = '{excl_b_status}'` (handle NULL `{d.parent_id}`s safely). "
        f"Group by `{d.child_a_cat}` and compute:\n"
        f"1. `{d.child_a_cat}`\n"
        f"2. `total_qty`: `SUM({d.child_a_qty})`\n"
        f"3. `weighted_avg_unit_val`: `ROUND(1.0 * SUM({d.child_a_qty} * {d.child_a_unit_val}) / SUM({d.child_a_qty}), 2)` (quantity-weighted average, NOT simple AVG)\n"
        f"4. `pct_of_all_gross`: `ROUND(100.0 * SUM({d.child_a_qty} * {d.child_a_unit_val}) / SUM(SUM({d.child_a_qty} * {d.child_a_unit_val})) OVER (), 2)`\n"
        f"Order by `pct_of_all_gross DESC, {d.child_a_cat} ASC`."
    )
    sql = f"""WITH clean_parents AS (
    SELECT p.{d.parent_id}
    FROM {d.parent_table} p
    WHERE p.{d.parent_status} = '{p_status}'
      AND NOT EXISTS (
          SELECT 1 FROM {d.child_b_table} b
          WHERE b.{d.parent_id} = p.{d.parent_id}
            AND b.{d.child_b_status} = '{excl_b_status}'
      )
),
cat_agg AS (
    SELECT
        a.{d.child_a_cat} AS {d.child_a_cat},
        SUM(a.{d.child_a_qty}) AS total_qty,
        SUM(a.{d.child_a_qty} * a.{d.child_a_unit_val}) AS cat_gross
    FROM clean_parents cp
    JOIN {d.child_a_table} a ON a.{d.parent_id} = cp.{d.parent_id}
    GROUP BY a.{d.child_a_cat}
)
SELECT
    {d.child_a_cat},
    total_qty,
    ROUND(1.0 * cat_gross / total_qty, 2) AS weighted_avg_unit_val,
    ROUND(100.0 * cat_gross / SUM(cat_gross) OVER (), 2) AS pct_of_all_gross
FROM cat_agg
ORDER BY pct_of_all_gross DESC, {d.child_a_cat} ASC;"""
    return question, sql


TASK_FAMILIES: tuple[tuple[str, Callable[[DomainSpec, int], tuple[str, str]]], ...] = (
    ("fanout_net_margin", _task_fanout_net_margin),
    ("null_safe_antijoin_summary", _task_null_safe_antijoin_summary),
    ("left_join_group_activity", _task_left_join_group_activity),
    ("dense_rank_within_group", _task_dense_rank_within_group),
    ("mom_growth_and_cum", _task_mom_growth_and_cum),
    ("multi_child_b_audit", _task_multi_child_b_audit),
    ("category_pivot", _task_category_pivot),
    ("orphan_audit", _task_orphan_audit),
    ("above_group_avg", _task_above_group_avg),
    ("weighted_unit_val_share", _task_weighted_unit_val_share),
)


def build_tasks_for_domains(
    domains: tuple[DomainSpec, ...],
    variants_per_family: int,
    base_db_seed: int,
) -> list[SqlTask]:
    tasks: list[SqlTask] = []
    for d_idx, d in enumerate(domains):
        schema_sql = build_schema_sql(d)
        for f_idx, (family_name, fn) in enumerate(TASK_FAMILIES):
            for variant in range(variants_per_family):
                db_seed = base_db_seed + d_idx * 1000 + f_idx * 37 + variant
                seed_sql = build_seed_sql(d, db_seed)
                question, ref_sql = fn(d, variant)
                prompt = _format_prompt(d, schema_sql, question)
                task_id = f"{d.split}_{d.domain_id}_{family_name}_v{variant}"
                tasks.append(
                    SqlTask(
                        task_id=task_id,
                        split=d.split,
                        domain_id=d.domain_id,
                        family=family_name,
                        variant=variant,
                        db_seed=db_seed,
                        schema_sql=schema_sql,
                        seed_sql=seed_sql,
                        question=question,
                        reference_sql=ref_sql,
                        prompt=prompt,
                    )
                )
    return tasks
