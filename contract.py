"""Single source of truth for the care-ticket extraction contract."""
from __future__ import annotations

import json
import math
from typing import Any

CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"], "boolean_is_not_number": True},
}


def clean_for_prompt(text: str) -> str:
    """Remove shouting punctuation and normalise all whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    """Build extraction prompt from the one shared CONTRACT definition."""
    instruction = "Write only valid JSON following this contract:\n"
    instruction += json.dumps(CONTRACT, ensure_ascii=False, indent=2)
    if feedback:
        instruction += "\n" + feedback.strip()
    return instruction + "\nMESSAGE: " + clean_for_prompt(text)


def parse(raw: str) -> dict[str, Any]:
    """Strict JSON parser. Markdown fences and prose are deliberately rejected."""
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


def check(result: dict[str, Any]) -> list[str]:
    """Return validation problems; never coerce or repair model output."""
    problems: list[str] = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue
        value = result[key]
        kinds = rule["type"]
        if isinstance(kinds, str):
            kinds = [kinds]
        ok = False
        for kind in kinds:
            if kind == "string" and isinstance(value, str):
                ok = True
            elif kind == "boolean" and isinstance(value, bool):
                ok = True
            elif kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
                ok = True
            elif kind == "null" and value is None:
                ok = True
        if not ok:
            problems.append(f"wrong type: {key}")
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"value outside allowed list: {key}")
        if key == "reasoning" and isinstance(value, str):
            sentences = [s for s in value.replace("!", ".").replace("?", ".").split(".") if s.strip()]
            if len(sentences) != 1:
                problems.append("reasoning must be one sentence")
    return problems
