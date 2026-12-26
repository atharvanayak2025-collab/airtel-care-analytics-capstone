"""Audit, validate and clean the synthetic subscriber, ticket and usage data for Part A."""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import write_validation_report


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")
MISSING_MARKERS = {"", "na", "null", "none"}
AUDIT_CHECKS = [
    "rows",
    "exact_duplicate_rows",
    "key_duplicate_rows_after_exact",
    "missing_tenure_months",
    "missing_monthly_charges_inr",
    "missing_support_calls_30d",
    "missing_plan_id",
    "contract_distinct_raw",
    "city_distinct_raw",
    "tenure_out_of_range",
    "monthly_charges_not_positive",
    "billing_total_mismatch",
    "unparseable_signup_date",
    "unknown_plan_id",
]

SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def is_missing_raw(series: pd.Series) -> pd.Series:
    """Identify the brief's missing markers after trimming and case folding."""
    normalised = series.astype(str).str.strip().str.casefold()
    return normalised.isin(MISSING_MARKERS)


def audit_subscribers(
    raw_path: Path | str = DATA_DIR / "raw_subscribers.csv",
    plans_path: Path | str = DATA_DIR / "plans.csv",
    output_path: Path | str = OUTPUT_DIR / "audit_report.csv",
) -> pd.DataFrame:
    """Create the 14-row raw subscriber audit report required by Part A."""
    raw_path = Path(raw_path)
    plans_path = Path(plans_path)
    output_path = Path(output_path)

    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)

    exact_duplicate_rows = int(raw.duplicated(keep="first").sum())
    after_exact = raw.drop_duplicates(keep="first")
    key_duplicate_rows = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    tenure_numeric = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges_numeric = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total_billed_numeric = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    tenure_in_range = tenure_numeric.between(1, 72, inclusive="both")
    charges_positive = charges_numeric.gt(0)
    billing_comparable = tenure_in_range & charges_positive
    billing_mismatch = billing_comparable & total_billed_numeric.ne(
        tenure_numeric * charges_numeric
    )

    known_plan_ids = set(plans["plan_id"].astype(str))
    nonempty_plan_id = ~is_missing_raw(raw["plan_id"])
    unknown_plan_id = nonempty_plan_id & ~raw["plan_id"].isin(known_plan_ids)

    values = {
        "rows": int(len(raw)),
        "exact_duplicate_rows": exact_duplicate_rows,
        "key_duplicate_rows_after_exact": key_duplicate_rows,
        "missing_tenure_months": int(is_missing_raw(raw["tenure_months"]).sum()),
        "missing_monthly_charges_inr": int(is_missing_raw(raw["monthly_charges_inr"]).sum()),
        "missing_support_calls_30d": int(is_missing_raw(raw["support_calls_30d"]).sum()),
        "missing_plan_id": int(is_missing_raw(raw["plan_id"]).sum()),
        "contract_distinct_raw": int(raw["contract"].nunique(dropna=False)),
        "city_distinct_raw": int(raw["city"].nunique(dropna=False)),
        "tenure_out_of_range": int((tenure_numeric.notna() & ~tenure_in_range).sum()),
        "monthly_charges_not_positive": int((charges_numeric.notna() & ~charges_positive).sum()),
        "billing_total_mismatch": int(billing_mismatch.sum()),
        "unparseable_signup_date": int(
            pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()
        ),
        "unknown_plan_id": int(unknown_plan_id.sum()),
    }

    report = pd.DataFrame(
        [{"check": check, "value": values[check]} for check in AUDIT_CHECKS],
        columns=["check", "value"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    return report


def _read_and_standardise_raw(raw_path: Path | str) -> pd.DataFrame:
    """Read the raw export as strings and apply only the specified text cleanup."""
    frame = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    for column in frame.columns:
        frame[column] = (
            frame[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Empty / NA / null / None are missing everywhere except cancellation_reason.
    for column in frame.columns:
        if column == "cancellation_reason":
            continue
        missing = frame[column].str.casefold().isin(MISSING_MARKERS)
        frame.loc[missing, column] = pd.NA

    frame["name"] = frame["name"].str.title()
    frame["phone"] = frame["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    frame["contract"] = (
        frame["contract"].str.lower().str.replace(" ", "-", regex=False)
        # The provided generator deliberately emits this one misspelling;
        # canonicalise it so the cleaned values satisfy the supplied schema.
        .replace({"mnth-to-month": "month-to-month"})
    )
    frame["city"] = frame["city"].str.strip().str.title()
    return frame


def _deduplicate_and_reject_subscribers(
    standardised: pd.DataFrame,
    plans_path: Path | str,
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Drop exact/stale duplicates and return valid-plan rows plus rejections."""
    before_exact = len(standardised)
    frame = standardised.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(frame)

    # Sort by parsed update time and stable source order; keep the newest row.
    frame["_source_order"] = range(len(frame))
    frame["_last_updated_sort"] = pd.to_datetime(frame["last_updated"], errors="coerce")
    before_key = len(frame)
    frame = frame.sort_values(
        ["_last_updated_sort", "_source_order"], kind="stable", na_position="first"
    )
    frame = frame.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_dropped = before_key - len(frame)
    frame = frame.drop(columns=["_source_order", "_last_updated_sort"])

    plans = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    known_plan_ids = set(plans["plan_id"].astype(str).str.strip())
    missing_plan = frame["plan_id"].isna() | frame["plan_id"].astype("string").str.strip().eq("")
    unknown_plan = ~missing_plan & ~frame["plan_id"].isin(known_plan_ids)

    rejected_parts = []
    if missing_plan.any():
        rejected_parts.append(
            pd.DataFrame(
                {
                    "entity": "subscriber",
                    "record_id": frame.loc[missing_plan, "subscriber_id"].astype(str),
                    "reason": "missing_plan_id",
                }
            )
        )
    if unknown_plan.any():
        rejected_parts.append(
            pd.DataFrame(
                {
                    "entity": "subscriber",
                    "record_id": frame.loc[unknown_plan, "subscriber_id"].astype(str),
                    "reason": "unknown_plan_id",
                }
            )
        )
    rejected = (
        pd.concat(rejected_parts, ignore_index=True)
        if rejected_parts
        else pd.DataFrame(columns=["entity", "record_id", "reason"])
    )
    valid = frame.loc[~(missing_plan | unknown_plan)].copy()
    return valid, rejected, exact_dropped, stale_dropped


def clean_subscribers(
    raw_path: Path | str = DATA_DIR / "raw_subscribers.csv",
    plans_path: Path | str = DATA_DIR / "plans.csv",
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Apply the Part A subscriber-cleaning rules and return clean rows and counts."""
    standardised = _read_and_standardise_raw(raw_path)
    valid, rejected, exact_dropped, stale_dropped = _deduplicate_and_reject_subscribers(
        standardised, plans_path
    )

    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned",
    ]
    for column in numeric_columns:
        valid[column] = pd.to_numeric(valid[column], errors="coerce")

    # Values outside allowed ranges are treated as missing before imputation.
    tenure_invalid = ~valid["tenure_months"].between(1, 72, inclusive="both")
    tenure_imputed = valid["tenure_months"].isna() | tenure_invalid
    valid.loc[tenure_invalid, "tenure_months"] = pd.NA

    charges_invalid = valid["monthly_charges_inr"].le(0)
    charges_imputed = valid["monthly_charges_inr"].isna() | charges_invalid
    valid.loc[charges_invalid, "monthly_charges_inr"] = pd.NA

    calls_imputed = valid["support_calls_30d"].isna()

    # The brief specifies overall medians for tenure and calls, and plan medians for charges.
    tenure_median = valid["tenure_months"].median()
    calls_median = valid["support_calls_30d"].median()
    valid["tenure_months"] = valid["tenure_months"].fillna(tenure_median).astype(int)
    valid["support_calls_30d"] = valid["support_calls_30d"].fillna(calls_median).astype(int)

    plan_medians = valid.groupby("plan_id")["monthly_charges_inr"].median()
    global_charge_median = valid["monthly_charges_inr"].median()
    for plan_id, median_value in plan_medians.items():
        mask = valid["plan_id"].eq(plan_id) & valid["monthly_charges_inr"].isna()
        valid.loc[mask, "monthly_charges_inr"] = median_value
    # Defensive fallback for a plan with no observed charge values.
    valid["monthly_charges_inr"] = valid["monthly_charges_inr"].fillna(global_charge_median)
    valid["monthly_charges_inr"] = valid["monthly_charges_inr"].astype(float)

    # Date parsing: invalid values become blank with a separately recorded flag.
    signup_parsed = pd.to_datetime(valid["signup_date"], errors="coerce")
    signup_date_invalid = signup_parsed.isna()
    valid["signup_date"] = signup_parsed.dt.strftime("%Y-%m-%d").fillna("")

    # Compare the original billed total only when neither comparison input was imputed.
    billing_mismatch = (
        valid["tenure_months"].mul(valid["monthly_charges_inr"]).ne(valid["total_billed_inr"])
        & ~tenure_imputed
        & ~charges_imputed
        & valid["total_billed_inr"].notna()
    )

    clean = valid.copy()
    clean["retention_offer_declined"] = clean["retention_offer_declined"].fillna(0).astype(int)
    clean["churned"] = clean["churned"].fillna(0).astype(int)
    clean["tenure_months_imputed"] = tenure_imputed.astype(bool)
    clean["monthly_charges_inr_imputed"] = charges_imputed.astype(bool)
    clean["support_calls_30d_imputed"] = calls_imputed.astype(bool)
    clean["billing_mismatch"] = billing_mismatch.astype(bool)
    clean["signup_date_invalid"] = signup_date_invalid.astype(bool)
    clean = clean.sort_values("subscriber_id", kind="stable").reset_index(drop=True)
    clean = clean[SUBSCRIBER_COLUMNS]

    counts = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": int(len(rejected)),
        "imputed_tenure_months": int(tenure_imputed.sum()),
        "imputed_monthly_charges_inr": int(charges_imputed.sum()),
        "imputed_support_calls_30d": int(calls_imputed.sum()),
        "billing_mismatch_flagged": int(billing_mismatch.sum()),
        "signup_date_invalid_flagged": int(signup_date_invalid.sum()),
        "subscribers_out": int(len(clean)),
    }
    return clean, counts, rejected


def clean_tickets(
    clean_subscriber_ids: set[str],
    ticket_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep tickets for clean subscribers; write orphan tickets to rejection output."""
    tickets = pd.DataFrame(ticket_rows)
    if tickets.empty:
        tickets = pd.DataFrame(columns=TICKET_COLUMNS)
    else:
        tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
        tickets["created_at"] = tickets["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("")
        tickets["resolution_hours"] = pd.to_numeric(
            tickets["resolution_hours"], errors="coerce"
        )

    orphan = ~tickets["subscriber_id"].astype(str).isin(clean_subscriber_ids)
    rejected = pd.DataFrame(
        {
            "entity": "ticket",
            "record_id": tickets.loc[orphan, "ticket_id"].astype(str),
            "reason": "orphan_subscriber",
        }
    )
    clean = tickets.loc[~orphan, TICKET_COLUMNS].copy()
    clean = clean.sort_values("ticket_id", kind="stable").reset_index(drop=True)
    return clean, rejected


def clean_monthly_usage(
    clean_subscriber_ids: set[str],
    usage_path: Path | str = DATA_DIR / "monthly_usage.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove usage rows for subscribers rejected from the clean subscriber table."""
    usage = pd.read_csv(usage_path, dtype=str, keep_default_na=False)
    for column in usage.columns:
        usage[column] = usage[column].astype(str).str.strip()
    usage["data_gb"] = pd.to_numeric(usage["data_gb"], errors="coerce")
    orphan = ~usage["subscriber_id"].isin(clean_subscriber_ids)

    rejected = pd.DataFrame(
        {
            "entity": "monthly_usage",
            "record_id": usage.loc[orphan, "subscriber_id"].astype(str)
            + "|"
            + usage.loc[orphan, "month"].astype(str),
            "reason": "orphan_subscriber",
        }
    )
    clean = usage.loc[~orphan, ["subscriber_id", "month", "data_gb"]].copy()
    clean = clean.sort_values(["subscriber_id", "month"], kind="stable").reset_index(drop=True)
    return clean, rejected


def run_imputation_experiment(
    clean_subscribers: pd.DataFrame,
    output_path: Path | str = OUTPUT_DIR / "imputation_experiment.csv",
) -> pd.DataFrame:
    """Compare global mean, global median and plan median on a seeded holdout."""
    eligible = clean_subscribers.loc[
        ~clean_subscribers["monthly_charges_inr_imputed"].astype(bool)
    ].sort_values("subscriber_id", kind="stable").reset_index(drop=True)

    rng = random.Random(7)
    sample_indices = rng.sample(range(len(eligible)), 200)
    hidden = eligible.loc[sample_indices, ["monthly_charges_inr", "plan_id"]].copy()
    remaining = eligible.drop(index=sample_indices)

    global_mean = float(remaining["monthly_charges_inr"].mean())
    global_median = float(remaining["monthly_charges_inr"].median())
    plan_medians = remaining.groupby("plan_id")["monthly_charges_inr"].median()

    actual = hidden["monthly_charges_inr"].astype(float)
    predictions = {
        "global_mean": pd.Series(global_mean, index=hidden.index),
        "global_median": pd.Series(global_median, index=hidden.index),
        "plan_median": hidden["plan_id"].map(plan_medians).astype(float),
    }
    results = []
    for strategy in ["global_mean", "global_median", "plan_median"]:
        mae = float((actual - predictions[strategy]).abs().mean())
        results.append({"strategy": strategy, "mae_inr": round(mae, 2)})

    report = pd.DataFrame(results, columns=["strategy", "mae_inr"])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)
    return report


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise deterministically for the required two-run SHA-256 check."""
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task 3: keep raw audit measurements separate from any cleaning.
    audit = audit_subscribers()

    # Task 5: two independent full subscriber-cleaning runs from raw data.
    clean_first, counts, rejected_subscribers = clean_subscribers()
    hash_run1 = hashlib.sha256(_csv_bytes(clean_first)).hexdigest()
    clean_second, counts_second, rejected_second = clean_subscribers()
    hash_run2 = hashlib.sha256(_csv_bytes(clean_second)).hexdigest()
    if hash_run1 != hash_run2 or counts != counts_second:
        raise RuntimeError("Subscriber cleaning is not reproducible across two full runs")

    # Commit the reproducible clean subscriber table from the second run.
    clean_second.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

    # Fetch tickets again using a fresh deterministic mock client, then clean all sources.
    ticket_rows, _ingest_stats = fetch_all(
        MockTicketAPI(), per_page=50, sleep=lambda _seconds: None
    )
    clean_ids = set(clean_second["subscriber_id"].astype(str))
    clean_ticket_rows, rejected_tickets = clean_tickets(clean_ids, ticket_rows)
    clean_usage_rows, rejected_usage = clean_monthly_usage(clean_ids)

    clean_ticket_rows.to_csv(CLEAN_DIR / "tickets.csv", index=False)
    clean_usage_rows.to_csv(CLEAN_DIR / "monthly_usage.csv", index=False)

    rejected_rows = pd.concat(
        [rejected_subscribers, rejected_tickets, rejected_usage], ignore_index=True
    )
    rejected_rows = rejected_rows[["entity", "record_id", "reason"]]
    rejected_rows.to_csv(OUTPUT_DIR / "rejected_rows.csv", index=False)

    # Task 4: validate the untouched raw records and the final cleaned records.
    write_validation_report(
        raw_path=DATA_DIR / "raw_subscribers.csv",
        clean_path=CLEAN_DIR / "subscribers.csv",
        output_path=OUTPUT_DIR / "validation_report.csv",
    )

    # Task 6: compare charge imputation choices on a fixed 200-row holdout.
    run_imputation_experiment(clean_second)

    log = {
        **counts,
        "tickets_out": int(len(clean_ticket_rows)),
        "usage_rows_out": int(len(clean_usage_rows)),
        "rejected_tickets": int(len(rejected_tickets)),
        "rejected_usage_rows": int(len(rejected_usage)),
        "sha256_run1": hash_run1,
        "sha256_run2": hash_run2,
    }
    with (OUTPUT_DIR / "clean_log.json").open("w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=2)
        handle.write("\n")

    print("Audit report:")
    print(audit.to_string(index=False))
    print("\nClean log:")
    print(json.dumps(log, indent=2))
    print("\nImputation experiment:")
    print(pd.read_csv(OUTPUT_DIR / "imputation_experiment.csv").to_string(index=False))


if __name__ == "__main__":
    main()
