"""Chat page: questions to one tutor, or to both at the same time to compare them."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st

from services.frontend import api, bank, render
from services.frontend.views import question

APPROACHES = {"rag": "RAG: searches the course", "moe": "MoE: chooses an expert"}
SAVED = Path(
    os.environ.get("NLPROF_SAVED_ANSWERS", Path(__file__).resolve().parents[3] / "results/final/dev_answers.jsonl")
)
NAMES = {"rag": "RAG", "moe": "MoE"}
BOTH = "both"
TASKS = {
    None: "Detect automatically",
    "explain": "Explain",
    "summarize": "Summarise",
    "exercise": "Give me an exercise",
    "feedback": "Check my answer",
}
EXAMPLES = (
    "Why are attention scores divided by the square root of the key dimension?",
    "Explain Laplace smoothing with a small example.",
    "Write a Python function that counts bigrams.",
)


def check_code(answer: str) -> dict | None:
    """Result of the grader's safety check on the Python code of an answer, or None when there is no code."""
    blocks = render.python_blocks(answer)
    if not blocks:
        return None
    try:
        issues = [i for block in blocks for i in api.verify_code(block)["issues"]]
    except api.ServiceError:
        return {"checked": False, "issues": []}
    return {"checked": True, "issues": issues}


def ask(approach: str, question: str, history: list[dict], task: str | None, level: str) -> dict:
    """One tutor's answer, or the reason why there is none under `error`."""
    try:
        reply = api.chat(approach, question, history, task, level)
    except api.ServiceError as exc:
        return {"approach": approach, "error": str(exc)}
    return {
        "approach": approach,
        "content": reply["answer_md"],
        "sources": reply.get("sources", []),
        "expert": reply.get("expert", approach),
        "latency_ms": reply.get("latency_ms"),
        "safety": check_code(reply["answer_md"]),
    }


def history_for(approach: str, messages: list[dict]) -> list[dict]:
    """The conversation as this tutor knows it: its own answers, or the other tutor's when it gave none."""
    turns = []
    for m in messages:
        if m["role"] == "user":
            turns.append({"role": "user", "content": m["content"]})
            continue
        given = [a for a in m["answers"] if "error" not in a]
        best = next((a for a in given if a["approach"] == approach), given[0])
        turns.append({"role": "assistant", "content": best["content"]})
    return turns


def origin(answer: dict) -> str:
    """Who wrote the answer, in one line."""
    name, expert = NAMES[answer["approach"]], answer["expert"]
    if expert == "request check":
        return f"{name}: refused by the safety rules, before any model was asked"
    text = name if expert == answer["approach"] else f"{name}, expert: {expert}"
    return text + (f", {answer['latency_ms'] / 1000:.1f} s" if answer.get("latency_ms") else "")


def source_lines(sources: list[dict]) -> list[str]:
    """One line for each source, with the number that the answer uses for it, such as [S1]."""
    lines = []
    for s in sources:
        pages = s.get("page_numbers") or ([s["page"]] if s.get("page") else [])
        # A passage is a continuous part of a document.
        where = f", pages {min(pages)} to {max(pages)}" if len(pages) > 1 else f", page {pages[0]}" if pages else ""
        lines.append((f"**{s['citation_id']}** " if s.get("citation_id") else "") + s["doc"] + where)
    return list(dict.fromkeys(lines))


def show_answer(answer: dict) -> None:
    if "error" in answer:
        st.error(f"No answer from the {api.TITLES[answer['approach']]}: {answer['error']}")
        return
    st.markdown(render.markdown(answer["content"]))
    safety = answer["safety"]
    serious = [i for i in safety["issues"] if i["severity"] == "high"] if safety else []
    if serious:
        st.warning("Safety check: do not run this code as it is. " + "; ".join(i["rule"] for i in serious))
    elif safety and not safety["checked"]:
        st.caption("The code in this answer was not checked: the grader is offline.")
    elif safety:
        st.caption("The code in this answer passed the safety check.")
    sources = source_lines(answer["sources"])
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            st.markdown("\n".join(f"- {line}" for line in sources))
            st.caption("Statements without a citation can come from the model and not from the course.")
    st.caption(origin(answer))


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(render.markdown(message["content"]))
            return
        answers = message["answers"]
        if len(answers) == 1:
            show_answer(answers[0])
            return
        for column, answer in zip(st.columns(len(answers), gap="medium"), answers, strict=True):
            with column:
                st.markdown(f"**{NAMES[answer['approach']]}**")
                show_answer(answer)


def saved_answers() -> dict[str, dict]:
    """Answers that both tutors gave to practice questions (written by eval/final_results.py), by question."""
    try:
        rows = [json.loads(line) for line in SAVED.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return {}
    known = {q["id"] for q in bank.questions()}  # never a test question
    return {r["id"]: r for r in rows if r["id"] in known}


def show_saved(saved: dict[str, dict]) -> None:
    st.set_page_config(layout="wide")
    st.info(
        "No tutor is running for this site at the moment, because they need a GPU. "
        "These are answers that both tutors gave earlier to practice questions of the course."
    )
    items = {q["id"]: q for q in bank.questions() if q["id"] in saved}
    topics = [t for t in bank.TOPICS if any(t in q["topic_ids"] for q in items.values())]
    topic = st.selectbox("Topic", topics, format_func=bank.TOPICS.get)
    found = [i for i, q in items.items() if topic in q["topic_ids"]]
    chosen = st.selectbox("Question", found, format_func=lambda i: " ".join(bank.stem(items[i]).split())[:140])
    with st.container(border=True):
        question.show(items[chosen], with_options=True)
    for column, name in zip(st.columns(2, gap="medium"), ("rag", "moe"), strict=True):
        answer = saved[chosen][name]
        with column:
            st.markdown(f"**{NAMES[name]}** · {'marked right' if answer['correct'] else 'marked wrong'}")
            content = {"approach": name, "content": answer["answer_md"], "safety": None}
            show_answer({**content, **{k: answer[k] for k in ("sources", "expert", "latency_ms")}})
    with st.expander("Reference answer"):
        st.markdown(render.markdown(items[chosen]["reference_answer_md"]))
    st.caption("Marked by the automatic grader, which can be wrong.")


def page() -> None:
    st.title("Ask NLProf")
    offered = [name for name in APPROACHES if api.connected(name)]
    if not offered and (saved := saved_answers()):
        show_saved(saved)
        return
    if not offered:
        st.info("No tutor is connected to this site at the moment. The course exercises work without it.")
        return
    messages = st.session_state.setdefault("messages", [])
    if len(offered) > 1:
        names = {BOTH: "Both, side by side", **APPROACHES}
        choice = st.segmented_control("Tutor", names, format_func=names.get, default=BOTH, key="approach") or BOTH
    else:
        choice = offered[0]
        st.caption(f"Tutor: {APPROACHES[choice]}")
    asked = offered if choice == BOTH else [choice]
    if len(asked) > 1 or any(len(m.get("answers", ())) > 1 for m in messages):
        st.set_page_config(layout="wide")  # two answers next to each other need the room
    with st.sidebar:
        level = st.select_slider("Level", ("beginner", "intermediate", "advanced"), "intermediate", key="level")
        task = st.selectbox("What do you need?", TASKS, format_func=TASKS.get, key="task")
        if st.button("New conversation", disabled=not messages):
            st.session_state.messages = []
            st.session_state.pop("unanswered", None)
            st.rerun()

    for message in messages:
        show(message)
    text = None
    if unanswered := st.session_state.get("unanswered"):  # the question is kept and need not be typed again
        show({"role": "user", "content": unanswered["question"]})
        for answer in unanswered["answers"]:
            show_answer(answer)
        if st.button("Try again"):
            text = unanswered["question"]
    elif not messages:
        st.markdown("Questions about the NLP course, in your own words. Formulas and code are welcome.")
        for i, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example{i}", type="tertiary"):
                text = example
    text = st.chat_input("Your question") or text
    if not text or not text.strip():
        return
    st.session_state.pop("unanswered", None)
    show({"role": "user", "content": text})
    with st.spinner("Writing the answer. This can take a minute or two."), ThreadPoolExecutor() as pool:
        jobs = [pool.submit(ask, a, text, history_for(a, messages), task, level) for a in asked]
        answers = [job.result() for job in jobs]
    if all("error" in a for a in answers):
        st.session_state.unanswered = {"question": text, "answers": answers}
    else:
        messages += [{"role": "user", "content": text}, {"role": "assistant", "answers": answers}]
    st.rerun()
