"""Exercises page: choose or generate a question, answer it, get marks and feedback."""

import random

import streamlit as st

from services.frontend import api, bank, gradebook, render
from services.frontend.views import question

ORIGINS = {"course": "Course questions", "generated": "New question written by the AI"}
KINDS, LEVELS = question.KINDS, question.LEVELS


def new_question(origin: str, topic: str, kind: str, level: int) -> None:
    """Put a question in the session, or an explanation of why there is none."""
    st.session_state.pop("result", None)
    st.session_state.pop("exercise", None)
    st.session_state.attempt = st.session_state.get("attempt", 0) + 1
    if origin == "course":
        seen = st.session_state.setdefault("seen", set())
        found = bank.nearest(topic, kind, level)
        fresh = [q for q in found if q["id"] not in seen] or found
        if not fresh:
            st.session_state.problem = "The course has no question of this type on this topic. Try another type."
            return
        st.session_state.exercise = random.choice(fresh)
        seen.add(st.session_state.exercise["id"])
        given = st.session_state.exercise["difficulty"]
        if given != level:
            st.session_state.problem = (
                f"No {LEVELS[level].lower()} question here, so this one is {LEVELS[given].lower()}."
            )
        return
    try:
        with st.spinner("Writing the exercise. This can take a minute or two without a GPU."):
            st.session_state.exercise = api.exercises(topic, level, kind)[0]
    except (api.ServiceError, IndexError) as exc:
        st.session_state.problem = f"No exercise: {exc}"


def show_result(item: dict, result: dict) -> None:
    question.show_marks(item, result)
    if result.get("feedback_md"):
        with st.expander("Full feedback"):
            st.markdown(render.markdown(result["feedback_md"]))
    with st.expander("Reference answer and marking grid", expanded="unmarked" in result):
        question.show_reference(item)
    if api.connected("moe") and st.button(
        "Ask the AI for comments", help="Written by the feedback expert. It does not change your mark."
    ):
        request = f"Grade my submission.\nQuestion: {item['question_md']}\nMy answer: {result['answer']}"
        try:
            with st.spinner("Writing comments"):
                reply = api.chat("moe", request, [], "feedback", "intermediate")
            st.info(render.markdown(reply["answer_md"]))
            st.caption(f"Unofficial comments by: {reply.get('expert', 'moe')}. They can be wrong.")
        except api.ServiceError as exc:
            st.error(f"No comments: {exc}")


def page() -> None:
    st.title("Exercises")
    student = question.student()
    advice = gradebook.suggestion(student) if student else None
    if advice:
        topic, level = advice
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.markdown(f"Suggested next, from your marks: **{bank.TOPICS.get(topic, topic)}**, {LEVELS[level].lower()}.")
        if right.button("Use it", disabled=topic not in bank.TOPICS):
            st.session_state.topic, st.session_state.difficulty = topic, level

    origins = [o for o in ORIGINS if o == "course" or api.connected("moe")]
    origin = st.segmented_control("Source", origins, format_func=ORIGINS.get, default="course", key="origin")
    topic = st.selectbox("Topic", bank.TOPICS, format_func=bank.TOPICS.get, key="topic")
    left, right = st.columns(2)
    kind = left.selectbox("Type", KINDS, format_func=KINDS.get, key="kind")
    level = right.selectbox("Difficulty", LEVELS, format_func=LEVELS.get, key="difficulty")
    if st.button("Get a question", type="primary"):
        new_question(origin or "course", topic, kind, level)

    if problem := st.session_state.pop("problem", None):
        st.warning(problem)
    item = st.session_state.get("exercise")
    if not item:
        return
    st.divider()
    question.show(item)
    with st.form(f"answer{st.session_state.attempt}"):
        answer = question.answer_field(item, f"field{st.session_state.attempt}")
        sent = st.form_submit_button("Submit")
    if sent and not student:
        st.error("Write your name first, at the top of the page.")
    elif sent and not answer.strip():
        st.error("Your answer is empty.")
    elif sent:
        with st.spinner("Marking your answer"):
            st.session_state.result = question.mark(item, student, answer)
        question.save(item, student, st.session_state.result)
    if result := st.session_state.get("result"):
        show_result(item, result)
    if visit := st.session_state.get("visit"):
        st.caption(f"Answers marked in this visit: {len(visit)}. Average mark: {sum(visit) / len(visit):.0%}.")
