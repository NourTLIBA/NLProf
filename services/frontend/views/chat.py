"""Chat page: questions to the tutor, with the choice between the two approaches."""

import streamlit as st

from services.frontend import api, render

APPROACHES = {"rag": "RAG: searches the course", "moe": "MoE: trained experts"}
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


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(render.markdown(message["content"]))
        if message["role"] == "user":
            return
        safety = message["safety"]
        serious = [i for i in safety["issues"] if i["severity"] == "high"] if safety else []
        if serious:
            st.warning("Safety check: do not run this code as it is. " + "; ".join(i["rule"] for i in serious))
        elif safety and not safety["checked"]:
            st.caption("The code in this answer was not checked: the grader is offline.")
        elif safety:
            st.caption("The code in this answer passed the safety check.")
        sources = {(s["doc"], s.get("page")) for s in message["sources"]}
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for doc, page in sorted(sources, key=str):
                    st.markdown(f"- {doc}" + (f", page {page}" if page else ""))
                st.caption("Statements without a citation can come from the model and not from the course.")
        seconds = f", {message['latency_ms'] / 1000:.1f} s" if message.get("latency_ms") else ""
        st.caption(f"{message['approach'].upper()}, answered by: {message['expert']}{seconds}")


def page() -> None:
    st.title("Ask NLProf")
    offered = [name for name in APPROACHES if api.connected(name)]
    if not offered:
        st.info("No tutor is connected to this site at the moment. The course exercises work without it.")
        return
    st.session_state.setdefault("messages", [])
    messages = st.session_state.messages
    with st.sidebar:
        approach = st.radio("Tutor", offered, format_func=APPROACHES.get, key="approach")
        level = st.select_slider("Level", ("beginner", "intermediate", "advanced"), "intermediate", key="level")
        task = st.selectbox("What do you need?", TASKS, format_func=TASKS.get, key="task")
        if st.button("New conversation", disabled=not messages):
            st.session_state.messages = []
            st.rerun()

    for message in messages:
        show(message)
    question = None
    if not messages:
        st.markdown("Questions about the NLP course, in your own words. Formulas and code are welcome.")
        for i, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example{i}", type="tertiary"):
                question = example
    question = st.chat_input("Your question") or question
    if not question or not question.strip():
        return
    show({"role": "user", "content": question})
    history = [{"role": m["role"], "content": m["content"]} for m in messages]
    try:
        with st.spinner("Writing the answer. This can take a minute or two without a GPU."):
            reply = api.chat(approach, question, history, task, level)
            safety = check_code(reply["answer_md"])
    except api.ServiceError as exc:
        st.error(f"No answer: {exc}")
        return
    answer = {
        "role": "assistant",
        "content": reply["answer_md"],
        "sources": reply.get("sources", []),
        "expert": reply.get("expert", approach),
        "latency_ms": reply.get("latency_ms"),
        "approach": approach,
        "safety": safety,
    }
    messages += [{"role": "user", "content": question}, answer]
    st.rerun()
