"""Quiz page: several course questions at once, answered together and marked at the end."""

from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from services.frontend import bank
from services.frontend.views import question


def results(items: list[dict], marks: list[dict]) -> None:
    done = [m for m in marks if m and "unmarked" not in m]
    empty, unmarked = sum(m is None for m in marks), sum(bool(m) and "unmarked" in m for m in marks)
    st.subheader("Your result")
    if done or empty:
        # Each question counts the same. An empty answer counts as wrong, an unmarked one does not count.
        share = sum(m["score"] / m["max_score"] for m in done) / (len(done) + empty)
        st.metric("Average mark", f"{share:.0%}")
    notes = [f"{len(done)} of {len(items)} questions marked"]
    notes += [f"{empty} left empty, counted as wrong"] if empty else []
    notes += [f"{unmarked} could not be marked and do not count"] if unmarked else []
    st.caption(". ".join(notes) + ".")
    for i, (item, m) in enumerate(zip(items, marks, strict=True), 1):
        if m is None:
            title = f"Question {i}: no answer"
        elif "unmarked" in m:
            title = f"Question {i}: not marked"
        else:
            title = f"Question {i}: {m['score']:g} out of {m['max_score']:g}"
        with st.expander(title):
            question.show(item, with_options=True)
            if m:
                if bank.choices(item):
                    st.markdown(f"**Your answer: {m['answer']}**")
                else:
                    st.markdown("**Your answer**")
                    st.code(m["answer"], language="python" if question.is_code(item) else None, wrap_lines=True)
                question.show_marks(item, m)
            st.markdown("**Reference answer and marking grid**")
            question.show_reference(item)


def page() -> None:
    st.title("Quiz")
    student = question.student()
    quiz = st.session_state.get("quiz")
    if quiz is None:
        st.markdown(
            "Course questions, answered together and marked at the end. Leave the topics empty for all of them."
        )
        topics = st.multiselect("Topics", bank.TOPICS, format_func=bank.TOPICS.get, placeholder="All topics")
        kinds = st.pills("Types", question.KINDS, format_func=question.KINDS.get, selection_mode="multi", default="mcq")
        left, right = st.columns(2)
        level = left.selectbox("Difficulty", question.LEVELS, format_func=question.LEVELS.get, index=1)
        n = right.selectbox("Questions", (5, 10, 15))
        if st.button("Start the quiz", type="primary"):
            items = bank.quiz(topics, kinds or list(question.KINDS), level, n)
            if not items:
                st.warning("The course has no question of this type on these topics. Choose another type.")
                return
            number = st.session_state.get("quiz_number", 0) + 1
            st.session_state.quiz_number = number
            st.session_state.quiz = {"items": items, "level": level, "n": n, "number": number}
            st.rerun()
        return

    items = quiz["items"]
    if len(items) < quiz["n"]:
        st.caption(f"The course has only {len(items)} questions for this choice.")
    if other := sum(i["difficulty"] != quiz["level"] for i in items):
        st.caption(f"{other} of the {len(items)} questions have another difficulty, because there were not enough.")
    if "marks" in quiz:
        results(items, quiz["marks"])
        if st.button("New quiz", type="primary"):
            del st.session_state.quiz
            st.rerun()
        return
    with st.form(f"quiz{quiz['number']}"):
        answers = []
        for i, item in enumerate(items, 1):
            topics = ", ".join(bank.TOPICS.get(t, t) for t in item["topic_ids"])
            st.markdown(f"**Question {i}** · {topics} · {question.LEVELS[item['difficulty']]}")
            question.show(item)
            answers.append(question.answer_field(item, f"quiz{quiz['number']}_{i}"))
            st.divider()
        sent = st.form_submit_button("Submit the quiz", type="primary")
    if st.button("Leave this quiz", type="tertiary"):
        del st.session_state.quiz
        st.rerun()
    if not sent:
        return
    # Code that was not changed is not an answer.
    given = [
        a if a.strip() and a.strip() != i.get("code", "").strip() else "" for i, a in zip(items, answers, strict=True)
    ]
    if not student:
        st.error("Write your name first, at the top of the page, then submit again. Your answers are kept.")
    elif not any(given):
        st.error("All answers are empty.")
    else:
        with st.spinner("Marking your answers"), ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(question.mark, i, student, a) if a else None for i, a in zip(items, given, strict=True)]
            quiz["marks"] = [job.result() if job else None for job in jobs]
        for item, result in zip(items, quiz["marks"], strict=True):
            if result:
                question.save(item, student, result)
        st.rerun()
