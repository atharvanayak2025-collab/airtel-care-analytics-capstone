"""Schema validation helpers for Part A of the Airtel-style care capstone."""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_MARKERS = {"", "na", "null", "none"}


def _is_missing(value: Any) -> bool:
    """Return True for empty values and the brief's textual missing markers."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().casefold() in MISSING_MARKERS
    return False


def safe_int(value: Any) -> int | None:
    """Convert a value to int without allowing malformed values to raise."""
    try:
        if isinstance(value, bool):
            return None
        # int('3.0') intentionally fails: the schema requires an integer.
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value: Any) -> float | None:
    """Convert a value to a finite float without allowing malformed values to raise."""
    try:
        if isinstance(value, bool):
            return None
        converted = float(value)
        return converted if math.isfinite(converted) else None
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(
    record: Mapping[str, Any], schema: Mapping[str, Mapping[str, Any]] = SCHEMA
) -> list[tuple[str, str]]:
    """Return (field, rule) violations in schema order.

    Missing required values and unconvertible typed values stop validation for
    that field. Values are never normalised; allowed-value checks are exact.
    """
    violations: list[tuple[str, str]] = []

    for field, rules in schema.items():
        value = record.get(field)

        if _is_missing(value):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        declared_type = rules.get("type")
        numeric_value: int | float | None = None

        if declared_type == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue
        elif declared_type == "int":
            numeric_value = safe_int(value)
            if numeric_value is None:
                violations.append((field, "type"))
                continue
        elif declared_type == "float":
            numeric_value = safe_float(value)
            if numeric_value is None:
                violations.append((field, "type"))
                continue
        else:
            raise ValueError(f"Unsupported schema type {declared_type!r} for {field!r}")

        if "min" in rules:
            comparable = numeric_value if numeric_value is not None else value
            if comparable < rules["min"]:
                violations.append((field, "min"))

        if "max" in rules:
            comparable = numeric_value if numeric_value is not None else value
            if comparable > rules["max"]:
                violations.append((field, "max"))

        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def _stage_validation(
    records: Iterable[Mapping[str, Any]], stage: str
) -> tuple[list[dict[str, Any]], int]:
    counts: Counter[tuple[str, str]] = Counter()
    rows_with_any_violation = 0

    for record in records:
        row_violations = validate_record(record)
        if row_violations:
            rows_with_any_violation += 1
            counts.update(row_violations)

    rows: list[dict[str, Any]] = []
    # Keep output deterministic: schema field order, then the order checks run.
    rule_order = {"required": 0, "type": 1, "min": 2, "max": 3, "allowed": 4}
    ordered = sorted(
        counts.items(),
        key=lambda item: (list(SCHEMA).index(item[0][0]), rule_order[item[0][1]]),
    )
    for (field, rule), violations in ordered:
        rows.append(
            {"stage": stage, "field": field, "rule": rule, "violations": int(violations)}
        )
    return rows, rows_with_any_violation


def build_validation_report(
    raw_records: Iterable[Mapping[str, Any]],
    clean_records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the required raw/clean field-rule counts and row-level totals."""
    raw_rows, raw_any = _stage_validation(raw_records, "raw")
    clean_rows, clean_any = _stage_validation(clean_records, "clean")

    return raw_rows + [
        {
            "stage": "raw",
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": raw_any,
        },
    ] + clean_rows + [
        {
            "stage": "clean",
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": clean_any,
        }
    ]


def read_csv_records(path: str | Path) -> list[dict[str, str]]:
    """Read CSV fields as strings and preserve empty values for validation."""
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_validation_report(
    raw_path: str | Path = "data/raw_subscribers.csv",
    clean_path: str | Path = "data/clean/subscribers.csv",
    output_path: str | Path = "outputs/validation_report.csv",
) -> list[dict[str, Any]]:
    """Validate raw and cleaned subscriber rows and write the required CSV."""
    raw_records = read_csv_records(raw_path)
    clean_records = read_csv_records(clean_path)
    report = build_validation_report(raw_records, clean_records)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["stage", "field", "rule", "violations"]
        )
        writer.writeheader()
        writer.writerows(report)
    return report


if __name__ == "__main__":
    rows = write_validation_report()
    for row in rows:
        print(row)
