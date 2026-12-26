"""Recompute selected SQL answers in pandas and DuckDB, then compare timings/results.

SQLite's ROUND() rounds an exact half away from zero, while pandas/Python round
half to even. In q08, S1861 is -15.63 in SQLite and -15.62 in pandas; the
binary floating-point difference is 0.010000000000001563. The comparison
therefore uses a 0.01 tolerance plus 1e-9 to absorb that known boundary case.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "care.db"
OUTPUTS = ROOT / "outputs"
TOLERANCE = 0.01 + 1e-9

DUCKDB_Q07 = """
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS avg_city_charges_inr
    FROM subscribers_df
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, avg_city_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

DUCKDB_Q08 = """
WITH usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM monthly_usage_df
)
SELECT
    subscriber_id,
    ROUND(data_gb, 1) AS usage_oct_gb,
    ROUND(usage_sep_gb, 1) AS usage_sep_gb,
    ROUND(100.0 * (data_gb - usage_sep_gb) / NULLIF(usage_sep_gb, 0), 2) AS usage_change_pct,
    ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
FROM usage_window
WHERE month = '2026-10'
ORDER BY subscriber_id
"""


def load_named_queries(path: Path = ROOT / "queries.sql") -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def pandas_q02(subscribers: pd.DataFrame) -> pd.DataFrame:
    result = (
        subscribers.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean"),
        )
    )
    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = (100.0 * result["churn_rate_pct"]).round(2)
    return result[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    counts = subscribers.groupby("plan_id").size().rename("subscribers")
    result = plans[["plan_id", "plan_name"]].merge(counts, on="plan_id", how="left")
    result["subscribers"] = result["subscribers"].fillna(0).astype(int)
    return result[["plan_id", "plan_name", "subscribers"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets: pd.DataFrame) -> pd.DataFrame:
    billing = set(tickets.loc[tickets["category"].eq("billing"), "subscriber_id"].dropna())
    router = set(tickets.loc[tickets["category"].eq("router"), "subscriber_id"].dropna())
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers: pd.DataFrame) -> pd.DataFrame:
    result = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    grouped = result.groupby("city", sort=False)["monthly_charges_inr"]
    result["row_num"] = result.groupby("city", sort=False).cumcount() + 1
    result["rnk"] = grouped.rank(method="min", ascending=False).astype(int)
    result["dense_rnk"] = grouped.rank(method="dense", ascending=False).astype(int)
    result["avg_city_charges_inr"] = result.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    result = result.loc[result["row_num"] <= 3]
    return result[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "avg_city_charges_inr"]].reset_index(drop=True)


def pandas_q08(monthly_usage: pd.DataFrame) -> pd.DataFrame:
    work = monthly_usage[["subscriber_id", "month", "data_gb"]].copy()
    work = work.sort_values(["subscriber_id", "month"], kind="mergesort")
    by_subscriber = work.groupby("subscriber_id", sort=False)["data_gb"]
    work["usage_sep_gb"] = by_subscriber.shift(1)
    work["usage_3m_avg_raw"] = by_subscriber.transform(lambda values: values.rolling(window=3, min_periods=3).mean())
    october = work.loc[work["month"].eq("2026-10")].copy()
    october["usage_change_pct"] = (
        100.0 * (october["data_gb"] - october["usage_sep_gb"]) / october["usage_sep_gb"]
    ).round(2)
    october["usage_3m_avg_gb"] = october["usage_3m_avg_raw"].round(2)
    october["usage_oct_gb"] = october["data_gb"].round(1)
    october["usage_sep_gb"] = october["usage_sep_gb"].round(1)
    return october[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


def frames_match(sql_frame: pd.DataFrame, other_frame: pd.DataFrame) -> bool:
    """Compare cells exactly for labels and within 0.01 + epsilon for numbers."""
    if list(sql_frame.columns) != list(other_frame.columns) or sql_frame.shape != other_frame.shape:
        return False
    left = sql_frame.reset_index(drop=True)
    right = other_frame.reset_index(drop=True)
    for column in left.columns:
        for a, b in zip(left[column].tolist(), right[column].tolist()):
            a_missing = pd.isna(a)
            b_missing = pd.isna(b)
            if a_missing or b_missing:
                if not (a_missing and b_missing):
                    return False
                continue
            if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
                if abs(float(a) - float(b)) > TOLERANCE:
                    return False
            else:
                # Pandas/SQLite may expose integral numeric columns with different scalar types.
                try:
                    fa, fb = float(a), float(b)
                except (TypeError, ValueError):
                    if str(a) != str(b):
                        return False
                else:
                    if abs(fa - fb) > TOLERANCE:
                        return False
    return True


def median_seconds(function: Callable[[], object], repeats: int = 5) -> float:
    function()  # one unrecorded warm-up
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        elapsed.append(time.perf_counter() - start)
    return float(statistics.median(elapsed))


def write_reconciliation(
    sqlite_results: dict[str, pd.DataFrame],
    pandas_results: dict[str, pd.DataFrame],
    duckdb_q07: pd.DataFrame | None,
    output_path: Path | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for query in ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations", "q07_top_per_city", "q08_usage_trend"]:
        sql_frame = sqlite_results[query]
        other = pandas_results[query]
        rows.append({
            "query": query,
            "engine": "pandas",
            "rows_sql": len(sql_frame),
            "rows_other": len(other),
            "match": frames_match(sql_frame, other),
        })
    if duckdb_q07 is not None:
        sql_frame = sqlite_results["q07_top_per_city"]
        rows.append({
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_frame),
            "rows_other": len(duckdb_q07),
            "match": frames_match(sql_frame, duckdb_q07),
        })
    destination = output_path or (OUTPUTS / "sql_pandas_reconciliation.csv")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
        writer.to_csv(handle, index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile SQLite answers with pandas and DuckDB.")
    parser.add_argument("--skip-duckdb", action="store_true", help="run pandas checks only when DuckDB is not installed")
    args = parser.parse_args()

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    queries = load_named_queries()
    subscribers = pd.read_csv(ROOT / "data" / "clean" / "subscribers.csv")
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")
    monthly_usage = pd.read_csv(ROOT / "data" / "clean" / "monthly_usage.csv")
    plans = pd.read_csv(ROOT / "data" / "plans.csv")

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    sqlite_results = {
        name: pd.read_sql_query(queries[name], con)
        for name in ["q02_plan_summary", "q03_plan_leftjoin", "q05_set_operations", "q07_top_per_city", "q08_usage_trend"]
    }
    unpaged_count = con.execute(
        """SELECT COUNT(*) FROM subscribers
           WHERE city IN ('Delhi', 'Pune')
             AND monthly_charges_inr BETWEEN 600 AND 900
             AND name LIKE 'A%'"""
    ).fetchone()[0]
    (OUTPUTS / "q01_unpaged_rows.txt").write_text(f"{unpaged_count}\n", encoding="utf-8")
    # q09 is intentionally copied from the SQL result, not recomputed in this script.
    feature_frame = pd.read_sql_query(queries["q09_features"], con)
    feature_frame.to_csv(OUTPUTS / "subscriber_features.csv", index=False)

    pandas_results = {
        "q02_plan_summary": pandas_q02(subscribers),
        "q03_plan_leftjoin": pandas_q03(plans, subscribers),
        "q05_set_operations": pandas_q05(tickets),
        "q07_top_per_city": pandas_q07(subscribers),
        "q08_usage_trend": pandas_q08(monthly_usage),
    }

    duckdb_connection = None
    duckdb_result = None
    if not args.skip_duckdb:
        try:
            import duckdb
        except ImportError as exc:
            con.close()
            raise RuntimeError(
                "DuckDB is required for the final Part B check. Install the pinned requirements with "
                "python -m pip install -r requirements.txt, then rerun python part_b_reconcile.py."
            ) from exc
        duckdb_connection = duckdb.connect(database=":memory:")
        duckdb_connection.register("subscribers_df", subscribers)
        duckdb_connection.register("monthly_usage_df", monthly_usage)
        duckdb_result = duckdb_connection.execute(DUCKDB_Q07).df()

    reconciliation_path = OUTPUTS / (
        "sql_pandas_reconciliation.pandas_only.csv" if args.skip_duckdb else "sql_pandas_reconciliation.csv"
    )
    rows = write_reconciliation(sqlite_results, pandas_results, duckdb_result, reconciliation_path)

    # Six informational timings: q07 and q08 in SQLite, pandas and DuckDB.
    timings: list[dict[str, object]] = []
    sqlite_calls = {
        "q07_top_per_city": lambda: pd.read_sql_query(queries["q07_top_per_city"], con),
        "q08_usage_trend": lambda: pd.read_sql_query(queries["q08_usage_trend"], con),
    }
    pandas_calls = {
        "q07_top_per_city": lambda: pandas_q07(subscribers),
        "q08_usage_trend": lambda: pandas_q08(monthly_usage),
    }
    for query in ["q07_top_per_city", "q08_usage_trend"]:
        timings.append({"engine": "sqlite", "query": query, "seconds": median_seconds(sqlite_calls[query])})
        timings.append({"engine": "pandas", "query": query, "seconds": median_seconds(pandas_calls[query])})
        if duckdb_connection is not None:
            duck_sql = DUCKDB_Q07 if query == "q07_top_per_city" else DUCKDB_Q08
            timings.append({
                "engine": "duckdb",
                "query": query,
                "seconds": median_seconds(lambda sql=duck_sql: duckdb_connection.execute(sql).df()),
            })
    timing_path = OUTPUTS / (
        "engine_comparison.pandas_only.csv" if args.skip_duckdb else "engine_comparison.csv"
    )
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(timing_path, index=False)

    con.close()
    if duckdb_connection is not None:
        duckdb_connection.close()

    print("q01_unpaged_rows", unpaged_count)
    for row in rows:
        print(row)
    for row in timings:
        print(row)
    if not all(bool(row["match"]) for row in rows):
        raise AssertionError("One or more Part B engine comparisons did not match")
    if len(rows) != (5 if args.skip_duckdb else 6):
        raise AssertionError("Unexpected reconciliation row count")
    if unpaged_count != 31:
        raise AssertionError(f"q01 unpaged row count is {unpaged_count}, expected 31")


if __name__ == "__main__":
    main()
