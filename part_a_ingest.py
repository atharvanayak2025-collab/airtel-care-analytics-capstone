"""Ingest tickets from the supplied offline care API for Part A."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import requests

from mock_api import MockTicketAPI


OUTPUT_DIR = Path("outputs")


def fetch_all(api, per_page: int = 50, sleep: Callable[[float], None] = time.sleep):
    """Fetch all pages, retry transient failures, and keep the first ticket per ID.

    Returns
    -------
    rows : list[dict]
        Unique ticket rows in first-seen order.
    stats : dict
        Counts and retry/wait statistics for the ingestion run.
    """
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    fetched_rows = []
    page = 1

    while True:
        consecutive_failures = 0

        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers,
                )
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        "Ticket API timed out 5 consecutive times on page %s" % page
                    )
                wait_seconds = 2 ** (consecutive_failures - 1)
                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                continue

            status = response.status_code
            if status == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        "Ticket API returned HTTP 429 5 consecutive times on page %s" % page
                    )

                # MockTicketAPI uses a plain dict, so the exact key casing matters.
                retry_after = response.headers.get("Retry-After")
                if retry_after is not None:
                    try:
                        wait_seconds = int(retry_after)
                    except (TypeError, ValueError):
                        try:
                            wait_seconds = float(retry_after)
                        except (TypeError, ValueError):
                            wait_seconds = 2 ** (consecutive_failures - 1)
                else:
                    wait_seconds = 2 ** (consecutive_failures - 1)

                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                continue

            if status in (400, 401):
                raise RuntimeError("Ticket API request failed with HTTP %s" % status)
            if not response.ok:
                raise RuntimeError("Ticket API request failed with HTTP %s" % status)

            # A successful response resets the consecutive-failure counter.
            payload = response.json()
            if not isinstance(payload, list):
                raise RuntimeError("Ticket API returned a non-list JSON payload on page %s" % page)
            break

        if not payload:
            # The first empty page is the stopping condition and counts as an API call.
            break

        stats["pages_with_data"] += 1
        fetched_rows.extend(payload)
        page += 1

    stats["raw_rows_fetched"] = len(fetched_rows)

    unique_rows = []
    seen_ticket_ids = set()
    for row in fetched_rows:
        ticket_id = row.get("ticket_id")
        if ticket_id is None:
            # Preserve malformed rows for downstream rejection rather than conflating
            # multiple missing IDs into one duplicate.
            unique_rows.append(row)
        elif ticket_id not in seen_ticket_ids:
            seen_ticket_ids.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = stats["raw_rows_fetched"] - stats["unique_tickets"]
    return unique_rows, stats


def check_auth_failure():
    """Make the required one-shot unauthenticated request using a fresh API client."""
    fresh_api = MockTicketAPI()
    response = fresh_api.get(page=1, per_page=50)
    return {
        "auth_failure_status": response.status_code,
        "auth_failure_retried": False,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    api = MockTicketAPI()
    _rows, stats = fetch_all(api, per_page=50, sleep=lambda seconds: None)
    stats.update(check_auth_failure())

    report_path = OUTPUT_DIR / "ingest_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
        file.write("\n")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
