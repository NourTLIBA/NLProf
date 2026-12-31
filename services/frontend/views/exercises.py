"""Exercises page: choose or generate a question, answer it, get marks and feedback."""

import random

import streamlit as st

from services.frontend import api, bank, gradebook, render

ORIGINS = {"course": "Course questions", "generated": "New question written by the AI"}
KINDS = {"mcq": "Multiple choice", "theory": "Theory", "code": "Code"}
LEVELS = {1: "Easy", 2: "Medium", 3: "Hard"}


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


def grade(item: dict, student: str, answer: str, is_code: bool) -> None:
    try:
        with st.spinner("Marking your answer"):
            result = api.grade(bank.submission(item, student, answer, is_code))
    except api.ServiceError as exc:
        # 503: no language model judge or no code sandbox. The student can still compare with the reference.
        st.session_state.result = {"unmarked": str(exc), "answer": answer}
        return
    gradebook.add(student, item, result)
    st.session_state.result = {**result, "answer": answer}


def show_result(item: dict, result: dict) -> None:
    if "unmarked" in result:
        st.warning(f"This answer was not marked. {result['unmarked']}")
        st.markdown("Compare it with the reference answer and the marking grid. No mark was saved.")
    else:
        st.subheader(f"{result['score']:g} out of {result['max_score']:g}")
        for c in result["criteria"]:
            st.markdown(f"- **{c['name']}**: {c['awarded']:g}/{c['points']:g}. {render.markdown(c['comment'])}")
        if result["feedback_md"]:
            with st.expander("Full feedback"):
                st.markdown(render.markdown(result["feedback_md"]))
        if result["plagiarism"]["flag"]:
            st.warning("Your answer is very close to another submission. An instructor will look at it.")
    with st.expander("Reference answer and marking grid", expanded="unmarked" in result):
        st.markdown(render.markdown(item["reference_answer_md"]))
        lines = item["rubric"]["criteria"] if "rubric" in item else item.get("criteria", [])
        for c in lines:
            st.markdown(f"- {render.markdown(str(c['name']))} ({c['points']:g})")
    if api.connected("moe") and st.button(
        "Ask the AI for comments", help="Written by the feedback expert. It does not change your mark."
    ):
        question = f"Grade my submission.\nQuestion: {item['question_md']}\nMy answer: {result['answer']}"
        try:
            with st.spinner("Writing comments"):
                reply = api.chat("moe", question, [], "feedback", "intermediate")
            st.info(render.markdown(reply["answer_md"]))
            st.caption(f"Unofficial comments by: {reply.get('expert', 'moe')}. They can be wrong.")
        except api.ServiceError as exc:
            st.error(f"No comments: {exc}")


def page() -> None:
    st.title("Exercises")
    student = st.session_state.get("student", "").strip()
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
    if item.get("source") == "generated":
        st.caption("Written by a language model and not checked by a person. It can contain mistakes.")
    choices = bank.options(item) if bank.key_letter(item) or "rubric" in item else {}
    st.markdown(render.markdown(bank.stem(item) if choices else item["question_md"]))
    if item.get("code"):
        st.code(item["code"], language="python")

    is_code = item["type"] == "code_debug"
    with st.form(f"answer{st.session_state.attempt}"):
        if choices:
            label = {letter: render.markdown(f"{letter}. {text}") for letter, text in choices.items()}
            answer = st.radio("Your answer", choices, index=None, format_func=label.get)
        else:
            answer = st.text_area(
                "Your code" if is_code else "Your answer", item.get("code", "") if is_code else "", height=200
            )
        sent = st.form_submit_button("Submit")
    if sent and not student:
        st.error("Write your name in the sidebar first.")
    elif sent and not (answer or "").strip():
        st.error("Your answer is empty.")
    elif sent:
        grade(item, student, answer, is_code)
    if result := st.session_state.get("result"):
        show_result(item, result)
