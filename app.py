"""Offline Streamlit care console; no network, key, URL or deployment code."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_all

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_care_resources():
    data = build_all()
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
    return data, choice


st.set_page_config(page_title="Care Desk Assistant", page_icon="☎️", layout="centered")
st.title("Care Desk Assistant")
st.caption("Offline, policy-grounded support for the synthetic care dataset.")

resources, choice = load_care_resources()
question = st.text_input("Ask the care desk", key="question")
if "history" not in st.session_state:
    st.session_state.history = []

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        answer = answer_question(
            question,
            resources,
            strategy=choice["strategy"],
            k=int(choice["k"]),
            threshold=float(choice["threshold"]),
        )
        outcome = answer
        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### Conversation history")
st.sidebar.divider()
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}")
    st.sidebar.markdown(f"**Result:** {item['outcome']}")
    st.sidebar.divider()
