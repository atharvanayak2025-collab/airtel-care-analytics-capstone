"""Validated extraction, retry-with-feedback and E1 measurements."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
TICKET_FILE = ROOT / "data" / "clean" / "tickets.csv"

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    """Call the deterministic stand-in and retry only after parse/validation failure."""
    feedback = ""
    prompt_chars = 0
    last_reason = "parse"
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: it was not a valid JSON object ({exc.__class__.__name__}). Return the complete corrected JSON object."
            continue
        problems = check(result)
        if problems:
            last_reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + ". Return the complete corrected JSON object."
            continue
        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "result": result,
            "prompt_chars": prompt_chars,
        }
    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


def first_sample() -> pd.DataFrame:
    df = pd.read_csv(TICKET_FILE, dtype={"ticket_id": str})
    return df.sort_values("ticket_id", kind="stable").head(300).copy()


def run_tradeoff(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for max_attempts in (1, 2, 3):
        accepted = rejected = calls = total_prompt_chars = 0
        for row in sample.itertuples(index=False):
            result = extract(row.ticket_id, row.text, max_attempts)
            calls += result["attempts"]
            total_prompt_chars += result["prompt_chars"]
            if result["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1
        rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": calls / len(sample),
            "prompt_chars": total_prompt_chars,
        })
    return pd.DataFrame(rows, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"])


def run_results(sample: pd.DataFrame, max_attempts: int = 2) -> pd.DataFrame:
    rows = []
    for row in sample.itertuples(index=False):
        outcome = extract(row.ticket_id, row.text, max_attempts)
        result = outcome["result"] or {}
        rows.append({
            "ticket_id": row.ticket_id,
            "status": outcome["status"],
            "attempts": outcome["attempts"],
            "failure_reason": outcome["failure_reason"],
            "issue_type": result.get("issue_type", ""),
            "urgency": result.get("urgency", ""),
        })
    return pd.DataFrame(rows, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sample = first_sample()
    before = int(sample["text"].astype(str).str.len().sum())
    cleaned = sample["text"].map(clean_for_prompt)
    after = int(cleaned.str.len().sum())
    reduction = 100.0 * (before - after) / before if before else 0.0

    tradeoff = run_tradeoff(sample)
    tradeoff.to_csv(OUT / "extraction_tradeoff.csv", index=False)

    results = run_results(sample, max_attempts=2)
    results.to_csv(OUT / "extraction_results.csv", index=False)

    (OUT / "prompt_cleaning.json").write_text(json.dumps({
        "chars_before": before,
        "chars_after": after,
        "reduction_pct": reduction,
    }, indent=2), encoding="utf-8")

    merged = results.merge(sample[["ticket_id", "category"]], on="ticket_id", how="left", validate="one_to_one")
    accepted = merged[merged["status"] == "accepted"]
    agreement = (accepted["issue_type"] == accepted["category"].map(CATEGORY_MAP)).mean() if len(accepted) else 0.0
    (OUT / "extraction_quality.json").write_text(json.dumps({
        "accepted": int(len(accepted)),
        "issue_type_agreement": float(agreement),
    }, indent=2), encoding="utf-8")

    print("closed_sample", len(sample))
    print(tradeoff.to_string(index=False))
    print("extraction_results", results["status"].value_counts().to_dict())
    print("prompt_cleaning", {"chars_before": before, "chars_after": after, "reduction_pct": round(reduction, 2)})
    print("extraction_quality", {"accepted": int(len(accepted)), "issue_type_agreement": round(float(agreement), 4)})


if __name__ == "__main__":
    main()
