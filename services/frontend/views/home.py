"""First page: what the site offers, how the two tutors differ, and their results when they exist."""

import json
import os
from pathlib import Path

import streamlit as st

from services.frontend import api
from services.frontend.views.chat import saved_answers

RESULTS = Path(os.environ.get("NLPROF_RESULTS", Path(__file__).resolve().parents[3] / "results/final/test.json"))


def scores() -> dict | None:
    """Right answers of both tutors on the test questions, or None before the final run."""
    try:
        d = json.loads(RESULTS.read_text(encoding="utf-8"))
        return {name: (d[name]["right"], d[name]["n"]) for name in ("rag", "moe")}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def page(chat, exercises, quiz, dashboard) -> None:
    st.title("NLProf")
    st.markdown("A tutor for the Natural Language Processing course: ask questions, practise, and get marks.")
    tutors = [name for name in ("rag", "moe") if api.connected(name)]
    rows = [
        (chat, "Ask a question", "Explanations, summaries, formulas and code, with one tutor or both side by side."),
        (exercises, "Do an exercise", "Multiple choice, theory or code, at three levels, with marks and feedback."),
        (quiz, "Take a quiz", "Several questions on the topics you choose, marked together at the end."),
        (dashboard, "For instructors", "Marks by topic and by student, common mistakes, similar answers, CSV export."),
    ]
    grid = [*st.columns(2), *st.columns(2)]  # two rows, which keeps the order on a phone
    for cell, (target, label, text) in zip(grid, rows, strict=True):
        with cell.container(border=True, height="stretch"):
            st.page_link(target, label=f"**{label}**", icon=target.icon)
            if target is chat and not tutors:
                text = "No tutor is running for this site at the moment."
                text += " You can read answers that they gave earlier." if saved_answers() else ""
            st.markdown(text)

    st.subheader("Two tutors, one language model")
    st.markdown("Both are built on the same open model, Qwen3, and follow the same safety rules.")
    found, (left, right) = scores(), st.columns(2)
    for column, name, title, text in (
        (left, "rag", "RAG", "Searches the course slides first, then answers and cites the pages it used."),
        (right, "moe", "MoE", "Chooses an expert for the request: explain, summarise, write an exercise or comment."),
    ):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.markdown(text)
            if found:
                right_answers, n = found[name]
                st.metric("Right answers on the test questions", f"{right_answers / n:.0%}")
                st.caption(f"{right_answers} of {n}, marked by the automatic grader")
    if found:
        st.caption(
            "These marks are probably too high, and a difference of a few questions can be chance. "
            "On the test, all answers of the MoE came from the base model, without a trained expert."
        )
    st.caption("Both tutors can be wrong. Check important answers against the lectures.")
