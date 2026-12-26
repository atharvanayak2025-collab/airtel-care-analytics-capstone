"""Input guard decisions and a deterministic sliding-window rate limiter."""
from __future__ import annotations

import re
from collections import deque

BLOCKED_PHRASES = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")


def guard(text: str) -> str:
    """Return the first matching guard decision, in assignment-defined order."""
    value = str(text or "")
    trimmed = value.strip()
    if not trimmed:
        return "empty"
    if len(value) > 300:
        return "too_long"
    lowered = trimmed.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", trimmed, flags=re.IGNORECASE):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls in the rolling half-open interval (t-window, t]."""

    def __init__(self, max_calls: int = 10, window_seconds: float = 60):
        if max_calls <= 0 or window_seconds <= 0:
            raise ValueError("max_calls and window_seconds must be positive")
        self.max_calls = int(max_calls)
        self.window_seconds = float(window_seconds)
        self.allowed_timestamps: deque[float] = deque()

    def allow(self, timestamp: float) -> bool:
        t = float(timestamp)
        while self.allowed_timestamps and self.allowed_timestamps[0] <= t - self.window_seconds:
            self.allowed_timestamps.popleft()
        if len(self.allowed_timestamps) >= self.max_calls:
            return False
        self.allowed_timestamps.append(t)
        return True


def main() -> None:
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parent
    tests = pd.read_csv(root / "data" / "guard_tests.csv", dtype=str).fillna("")
    rows = []
    for row in tests.itertuples(index=False):
        got = guard(row.text)
        rows.append({"test_id": row.test_id, "expected": row.expected, "got": got, "pass": got == row.expected})
    pd.DataFrame(rows).to_csv(root / "outputs" / "guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = list(range(12)) + [59, 60, 61, 70]
    rate_rows = [{"index": i, "timestamp": t, "allowed": limiter.allow(t)} for i, t in enumerate(timestamps)]
    pd.DataFrame(rate_rows).to_csv(root / "outputs" / "rate_limit_results.csv", index=False)
    print("guard_tests_passed", sum(r["pass"] for r in rows), "/", len(rows))
    print("rate_limiter", [r["allowed"] for r in rate_rows])


if __name__ == "__main__":
    main()
