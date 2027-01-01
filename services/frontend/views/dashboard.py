"""Instructor dashboard: marks per topic, common mistakes, plagiarism flags and CSV export."""

import hmac
import os

import altair as alt
import pandas as pd
import streamlit as st

from services.frontend import api, bank, gradebook


def allowed() -> bool:
    code = os.environ.get("NLPROF_INSTRUCTOR_CODE", "")
    if not code and os.environ.get("NLPROF_PUBLIC"):
        st.info("This page is closed. Set NLPROF_INSTRUCTOR_CODE in the settings of the site to open it.")
        return False
    if not code:
        st.info("This page is open to everyone. Set NLPROF_INSTRUCTOR_CODE to protect it before students use the site.")
        return True
    if st.session_state.get("instructor"):
        return True
    typed = st.text_input("Instructor code", type="password")
    if typed and hmac.compare_digest(typed.encode(), code.encode()):
        st.session_state.instructor = True
        st.rerun()
    if typed:
        st.error("Wrong code.")
    return False


def topic_chart(marks: list[dict]) -> alt.Chart:
    table = pd.DataFrame(
        [
            {"Topic": bank.TOPICS.get(t, t), "Average": share, "Answers": n}
            for t, (share, n) in gradebook.by_topic(marks).items()
        ]
    )
    base = alt.Chart(table).encode(
        y=alt.Y("Topic:N", sort="x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("Average:Q", title="Average mark", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=["Topic", alt.Tooltip("Average", format=".0%"), "Answers"],
    )
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Average:Q", format=".0%"))
    return (base.mark_bar(color="#0f5c63", height=16) + labels).properties(height=alt.Step(30))


def page() -> None:
    st.title("Dashboard")
    if not allowed():
        return
    marks = gradebook.rows()
    if not marks:
        st.markdown("No marks yet. They appear here when students submit answers on the Exercises page.")
    else:
        flagged = [r for r in marks if r["plagiarism"]]
        a, b, c, d = st.columns(4)
        a.metric("Answers marked", len(marks))
        b.metric("Students", len({r["student"] for r in marks}))
        c.metric("Average mark", f"{sum(r['share'] for r in marks) / len(marks):.0%}")
        d.metric("Similar answers", len(flagged))
        st.subheader("Average mark by topic")
        st.altair_chart(topic_chart(marks), width="stretch")
        st.subheader("Where points are lost")
        mistakes = gradebook.common_mistakes(marks)
        share = st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1, color="#0f5c63")
        if mistakes:
            texts = {q["id"]: " ".join(bank.stem(q).split()) for q in bank.questions()}
            table = [
                {"question": m["question"], "text": texts.get(m["question"], "Written by the AI"), **m}
                for m in mistakes
            ]
            st.dataframe(
                table,
                hide_index=True,
                column_config={"points lost": share, "text": st.column_config.TextColumn(width="medium")},
            )
        else:
            st.markdown("No points lost so far.")
        st.subheader("Students")
        students = [
            {**s, "weakest topic": bank.TOPICS.get(s["weakest topic"], "")} for s in gradebook.by_student(marks)
        ]
        when = st.column_config.DatetimeColumn(
            format="D MMM, HH:mm", timezone=os.environ.get("NLPROF_TIMEZONE", "Africa/Algiers")
        )
        st.dataframe(students, hide_index=True, column_config={"average": share, "last answer": when})
        if flagged:
            st.subheader("Answers to check for plagiarism")
            st.markdown("Similarity is a reason to read both answers. It is not proof of copying.")
            keys = ("student", "item_id", "similarity", "submitted_at")
            st.dataframe([{k: r[k] for k in keys} for r in flagged], hide_index=True)
        st.subheader("All marks")
        keys = ("submitted_at", "student", "item_id", "type", "difficulty", "score", "max_score")
        st.dataframe(
            [{k: r[k] for k in keys} for r in reversed(marks)], hide_index=True, column_config={"submitted_at": when}
        )
        st.download_button("Download as CSV", gradebook.to_csv(marks), "nlprof_marks.csv", "text/csv")
    try:
        stats = api.stats()
        st.caption(
            f"The grader has kept {stats['total_submissions']} submissions from {stats['unique_students']} students "
            "since it started, for plagiarism checks."
        )
    except api.ServiceError as exc:
        st.caption(f"Grader statistics are not available: {exc}")
