"""Parts shared by the exercise and the quiz: a question, the field for its answer, and its marks."""

import os

import streamlit as st

from services.frontend import api, bank, gradebook, render

KINDS = {"mcq": "Multiple choice", "theory": "Theory", "code": "Code"}
LEVELS = {1: "Easy", 2: "Medium", 3: "Hard"}


def is_code(item: dict) -> bool:
    return item["type"] == "code_debug"


def show(item: dict, with_options: bool = False) -> None:
    if item.get("source") == "generated":
        st.caption("Written by a language model and not checked by a person. It can contain mistakes.")
    choices = bank.options(item) if with_options else bank.choices(item)
    st.markdown(render.markdown(bank.stem(item) if choices else item["question_md"]))
    if with_options and choices:
        st.markdown("\n".join(f"- {render.markdown(f'{letter}. {text}')}" for letter, text in choices.items()))
    if item.get("code") and item["code"].strip() not in item["question_md"]:
        st.code(item["code"], language="python")


def answer_field(item: dict, key: str) -> str:
    """The answer given in the form, or an empty text."""
    if choices := bank.choices(item):
        label = {letter: render.markdown(f"{letter}. {text}") for letter, text in choices.items()}
        return st.radio("Your answer", choices, index=None, format_func=label.get, key=key) or ""
    start = item.get("code", "") if is_code(item) else ""
    return st.text_area("Your code" if is_code(item) else "Your answer", start, height=200, key=key)


def mark(item: dict, student: str, answer: str) -> dict:
    """The grader's result, or the reason why there is none under `unmarked`. Nothing is saved here."""
    try:
        return {**api.grade(bank.submission(item, student, answer, is_code(item))), "answer": answer}
    except api.ServiceError as exc:
        # 503: no language model judge or no code sandbox. The student can still compare with the reference.
        return {"unmarked": str(exc), "answer": answer}


def save(item: dict, student: str, result: dict) -> None:
    if "unmarked" not in result:
        gradebook.add(student, item, result)
        st.session_state.setdefault("visit", []).append(result["score"] / result["max_score"])


def show_marks(item: dict, result: dict) -> None:
    if "unmarked" in result:
        st.warning(f"This answer was not marked. {result['unmarked']}")
        st.markdown("Compare it with the reference answer and the marking grid. No mark was saved.")
    else:
        st.markdown(f"**{result['score']:g} out of {result['max_score']:g}**")
        for c in result["criteria"]:
            st.markdown(f"- **{c['name']}**: {c['awarded']:g}/{c['points']:g}. {render.markdown(c['comment'])}")
        if result["plagiarism"]["flag"]:
            st.warning("Your answer is very close to another submission. An instructor will look at it.")


def show_reference(item: dict) -> None:
    st.markdown(render.markdown(item["reference_answer_md"]))
    for c in item["rubric"]["criteria"] if "rubric" in item else item.get("criteria", []):
        st.markdown(f"- {render.markdown(str(c['name']))} ({c['points']:g})")


def student() -> str:
    """The name of the sidebar. When it is missing, it is asked on the page, because a phone hides the sidebar."""
    name = st.session_state.get("student", "").strip()
    if not name:
        label = "Your nickname" if os.environ.get("NLPROF_PUBLIC") else "Your name or student number"
        st.text_input(f"{label}, to save your marks", key="name_on_page", max_chars=60, on_change=_keep_name)
    return name


def _keep_name() -> None:
    st.session_state.student = st.session_state.name_on_page
