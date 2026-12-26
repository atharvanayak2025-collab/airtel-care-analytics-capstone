"""Build the constrained SQLite database from Part A's clean CSV outputs."""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "care.db"
SCHEMA_PATH = ROOT / "schema.sql"
OUTPUTS = ROOT / "outputs"


def connect_db(path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a database connection with foreign-key enforcement enabled."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def read_csv(name: str) -> list[dict[str, str]]:
    path = ROOT / name
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_optional(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() in {"nan", "none", "null"} else value


def build_database() -> dict[str, int]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    con = connect_db()
    try:
        con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

        plans = read_csv("data/plans.csv")
        con.executemany(
            "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
            [
                (r["plan_id"], r["plan_name"], r["line"], float(r["monthly_price_inr"]), float(r["data_cap_gb"]))
                for r in plans
            ],
        )

        agents = read_csv("data/agents.csv")
        con.executemany(
            "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
            [
                (r["agent_id"], r["agent_name"], r["city"], float(r["hours_before"]), float(r["hours_after"]))
                for r in agents
            ],
        )

        subscribers = read_csv("data/clean/subscribers.csv")
        subscriber_rows = []
        for r in subscribers:
            subscriber_rows.append(
                (
                    r["subscriber_id"],
                    r["name"],
                    str(r["phone"]).strip(),
                    r["city"],
                    r["plan_id"],
                    r["contract"],
                    int(float(r["tenure_months"])),
                    float(r["monthly_charges_inr"]),
                    int(float(r["support_calls_30d"])),
                    1 if r["autopay"].strip().lower() == "yes" else 0,
                    as_optional(r["signup_date"]),
                    as_optional(r["cancellation_reason"]),
                    int(float(r["retention_offer_declined"])),
                    int(float(r["churned"])),
                )
            )
        con.executemany(
            """INSERT INTO subscribers (
                   subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                   monthly_charges_inr, support_calls_30d, autopay, signup_date,
                   cancellation_reason, retention_offer_declined, churned
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            subscriber_rows,
        )

        tickets = read_csv("data/clean/tickets.csv")
        ticket_rows = [
            (
                r["ticket_id"], r["subscriber_id"], r["created_at"], r["category"],
                r["channel"], r["priority"], r["city"], r["agent_id"],
                None if as_optional(r["resolution_hours"]) is None else float(r["resolution_hours"]),
                r["text"],
            )
            for r in tickets
        ]
        con.executemany(
            """INSERT INTO tickets (
                   ticket_id, subscriber_id, created_at, category, channel, priority,
                   city, agent_id, resolution_hours, text
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            ticket_rows,
        )

        usage = read_csv("data/clean/monthly_usage.csv")
        con.executemany(
            "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
            [(r["subscriber_id"], r["month"], float(r["data_gb"])) for r in usage],
        )
        con.commit()
    except Exception:
        con.rollback()
        con.close()
        raise

    table_order = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = {
        table: int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in table_order
    }
    write_db_counts(counts)
    run_constraint_tests(con)
    con.close()
    return counts


def write_db_counts(counts: dict[str, int]) -> None:
    path = OUTPUTS / "db_counts.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["table", "rows"])
        writer.writerows((table, counts[table]) for table in ["plans", "subscribers", "agents", "tickets", "monthly_usage"])


def run_constraint_tests(con: sqlite3.Connection) -> None:
    """Prove five constraints fail and defaults work, rolling back each test insert."""
    table_order = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts_before = {table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in table_order}
    sample = con.execute(
        """SELECT subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                  monthly_charges_inr, support_calls_30d, autopay, signup_date,
                  cancellation_reason, retention_offer_declined, churned
           FROM subscribers ORDER BY subscriber_id LIMIT 1"""
    ).fetchone()
    assert sample is not None
    (
        _sid, _name, _phone, city, plan_id, contract, tenure, charges,
        support_calls, autopay, signup_date, cancellation_reason, declined, churned,
    ) = sample
    existing_phone = con.execute("SELECT phone FROM subscribers ORDER BY subscriber_id LIMIT 1").fetchone()[0]

    def attempt(name: str, sql: str, params: tuple[Any, ...], expected_failure: bool = True,
                readback_sql: str | None = None) -> tuple[str, bool, str]:
        con.execute("SAVEPOINT constraint_probe")
        raised = False
        message = ""
        try:
            con.execute(sql, params)
            if readback_sql:
                values = con.execute(readback_sql).fetchone()
                message = f"country={values[0]};support_calls_30d={values[1]}"
            else:
                message = "insert unexpectedly succeeded"
        except sqlite3.IntegrityError as exc:
            raised = True
            message = str(exc)
        finally:
            con.execute("ROLLBACK TO constraint_probe")
            con.execute("RELEASE constraint_probe")
        if expected_failure and not raised:
            raise AssertionError(f"Constraint test {name} did not raise IntegrityError")
        if not expected_failure and raised:
            raise AssertionError(f"Defaults test unexpectedly failed: {message}")
        return name, raised, message

    subscriber_insert = """INSERT INTO subscribers (
        subscriber_id, name, phone, city, plan_id, contract, tenure_months,
        monthly_charges_inr, support_calls_30d, autopay, signup_date,
        cancellation_reason, retention_offer_declined, churned
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

    tests: list[tuple[str, bool, str]] = []
    tests.append(attempt(
        "fk_unknown_plan", subscriber_insert,
        ("S_TEST_FK_PLAN", "Test Subscriber", "9000000001", city, "P99", contract, tenure,
         charges, support_calls, autopay, signup_date, cancellation_reason, declined, churned),
    ))
    tests.append(attempt(
        "pk_duplicate", subscriber_insert,
        ("S0001", "Duplicate Key", "9000000002", city, plan_id, contract, tenure,
         charges, support_calls, autopay, signup_date, cancellation_reason, declined, churned),
    ))
    tests.append(attempt(
        "unique_phone", subscriber_insert,
        ("S_TEST_PHONE", "Duplicate Phone", str(existing_phone), city, plan_id, contract, tenure,
         charges, support_calls, autopay, signup_date, cancellation_reason, declined, churned),
    ))
    tests.append(attempt(
        "not_null_name", subscriber_insert,
        ("S_TEST_NULL_NAME", None, "9000000004", city, plan_id, contract, tenure,
         charges, support_calls, autopay, signup_date, cancellation_reason, declined, churned),
    ))

    ticket_insert = """INSERT INTO tickets (
        ticket_id, subscriber_id, created_at, category, channel, priority,
        city, agent_id, resolution_hours, text
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
    first_agent = con.execute("SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1").fetchone()[0]
    tests.append(attempt(
        "fk_unknown_subscriber", ticket_insert,
        ("T_TEST_FK_SUB", "S9999", "2026-10-31T12:00:00", "other", "app", "Low",
         city, first_agent, 1.0, "constraint probe"),
    ))

    defaults_sql = """INSERT INTO subscribers (
        subscriber_id, name, phone, city, plan_id, contract, tenure_months,
        monthly_charges_inr, autopay, signup_date, cancellation_reason,
        retention_offer_declined, churned
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
    tests.append(attempt(
        "defaults", defaults_sql,
        ("S_TEST_DEFAULTS", "Defaults Probe", "9000000006", city, plan_id, contract,
         tenure, charges, autopay, signup_date, cancellation_reason, declined, churned),
        expected_failure=False,
        readback_sql="SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S_TEST_DEFAULTS'",
    ))

    with (OUTPUTS / "constraint_tests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test", "raised", "message"])
        for name, raised, message in tests:
            writer.writerow([name, str(raised).lower(), message])

    counts_after = {table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in table_order}
    if counts_after != counts_before:
        raise AssertionError(f"Constraint probes changed table counts: {counts_before} -> {counts_after}")


def main() -> None:
    counts = build_database()
    for table, rows in counts.items():
        print(table, rows)


if __name__ == "__main__":
    main()
