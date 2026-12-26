"""Create urgency-only and churn-risk-aware care ticket queues."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def make_queue(extracted: pd.DataFrame, tickets: pd.DataFrame, scores: pd.DataFrame,
               features: pd.DataFrame, risk_aware: bool) -> pd.DataFrame:
    accepted = extracted[extracted["status"] == "accepted"].copy()
    merged = accepted.merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="left", validate="one_to_one")
    merged = merged.merge(scores[["subscriber_id", "risk_band", "churn_probability"]], on="subscriber_id", how="left", validate="many_to_one")
    merged = merged.merge(features[["subscriber_id", "churned"]], on="subscriber_id", how="left", validate="many_to_one")
    merged["urgency_rank"] = merged["urgency"].map(URGENCY_ORDER).fillna(99).astype(int)
    merged["risk_rank"] = merged["risk_band"].map(RISK_ORDER).fillna(99).astype(int)
    sort_cols = ["urgency_rank"]
    if risk_aware:
        sort_cols.append("risk_rank")
    sort_cols += ["created_at", "ticket_id"]
    merged = merged.sort_values(sort_cols, kind="stable").head(25)
    return merged[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability", "churned"]].copy()


def distinct_metrics(queue: pd.DataFrame) -> tuple[int, float]:
    unique = queue.drop_duplicates("subscriber_id", keep="first")
    n = int(unique["subscriber_id"].nunique())
    rate = float(unique["churned"].mean()) if n else 0.0
    return n, rate


def main() -> None:
    OUT.mkdir(exist_ok=True)
    extracted = pd.read_csv(OUT / "extraction_results.csv", dtype={"ticket_id": str})
    tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv", dtype={"ticket_id": str, "subscriber_id": str})
    scores = pd.read_csv(OUT / "churn_scores.csv", dtype={"subscriber_id": str})
    features = pd.read_csv(OUT / "subscriber_features.csv", dtype={"subscriber_id": str})

    urgency_queue = make_queue(extracted, tickets, scores, features, risk_aware=False)
    risk_queue = make_queue(extracted, tickets, scores, features, risk_aware=True)
    risk_queue.drop(columns=["churned"]).to_csv(OUT / "priority_queue.csv", index=False)

    urgency_n, urgency_rate = distinct_metrics(urgency_queue)
    risk_n, risk_rate = distinct_metrics(risk_queue)
    base_rate = float(features["churned"].mean())
    metrics = {
        "base_churn_rate": base_rate,
        "urgency_only_distinct_subscribers": urgency_n,
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": risk_n,
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": risk_rate / base_rate if base_rate else 0.0,
        "urgency_only_low_band_tickets": int((urgency_queue["risk_band"] == "Low").sum()),
    }
    (OUT / "queue_evaluation.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("queue_evaluation", json.dumps(metrics, sort_keys=True))
    print("priority_queue_head\n", risk_queue.head(5).drop(columns=["churned"]).to_string(index=False))


if __name__ == "__main__":
    main()
