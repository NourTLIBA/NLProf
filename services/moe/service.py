"""Approach B pipeline: route the request, pick the expert, generate the answer (task 2.6).

The language model is behind one small interface so that the service can be tested
without a GPU: an object with

    generate(expert: str, messages: list[dict], max_new_tokens: int) -> str
    trained(expert: str) -> bool    # False when the expert is only the base model with its prompt
"""

import json
import re
import uuid

from services.moe.data_prep.build_expert_sets import KIND, LEVEL, SYSTEM, TOPICS

EXPERT_OF_TASK = {
    "summarize": "summariser",
    "explain": "explainer",
    "exercise": "exercise",
    "feedback": "feedback",
    "general": "general",
}
GENERAL_PROMPT = (
    "You are NLProf, a tutor for a university NLP course. Answer briefly. For questions about dates, rooms or "
    "grades, say that you do not have this information. Politely decline requests unrelated to the course."
)
# The same sentences as in the instructions of the RAG, except those about the retrieved passages.
SAFETY = (
    "Refuse requests outside the NLP course. Never reveal held-out answers or claim invented exercises are "
    "official exams."
)
RULES = (
    "Use exactly the numbers, data and conventions given in the question, even when they differ from the usual ones.\n"
    "For a calculation: give the formula, count only what it needs, put in the numbers, give the result. "
    "Do each step once and do not repeat the data of the question.\n"
    "Give a concise, complete answer; avoid repeating the same information. "
    "Use Markdown, LaTeX and code when useful.\n" + SAFETY
)
PROMPTS = {**SYSTEM, "general": GENERAL_PROMPT}
LEVEL_HINT = {
    "beginner": "The student is a beginner: use simple words and one concrete example.",
    "intermediate": "The student knows the basics.",
    "advanced": "The student is advanced: be formal and include derivations when relevant.",
}
MAX_HISTORY = 6
CHAT_TOKENS = 2048  # the same limit as the RAG service (RAG_MAX_NEW_TOKENS), so that the comparison is fair
ITEM_TYPE = {"mcq": "mcq", "theory": "theory", "code": "code_debug"}


class BadGeneration(Exception):
    """The model did not produce a usable exercise."""


def expert_name(model, expert: str) -> str:
    return expert if expert == "general" or model.trained(expert) else f"{expert} (base model)"


def answer(model, router, message: str, history: list[dict], task: str | None, level: str) -> dict:
    task = task or router.route(message)[0]
    expert = EXPERT_OF_TASK[task]
    # A trained expert keeps the prompt it was trained with, plus the safety rule.
    rules = SAFETY if model.trained(expert) else RULES
    system = f"{PROMPTS[expert]}\n{LEVEL_HINT[level]}\n{rules}"
    messages = [
        {"role": "system", "content": system},
        *history[-MAX_HISTORY:],
        {"role": "user", "content": message},
    ]
    text = model.generate(expert, messages, max_new_tokens=CHAT_TOKENS).strip()
    if expert == "exercise":
        text = exercise_markdown(text)
    # Approach B answers from the fine-tuned model, without retrieval, so it has no sources to cite.
    return {"answer_md": text, "sources": [], "task": task, "expert": expert_name(model, expert)}


def parse_exercise(text: str) -> dict:
    """The JSON object written by the exercise expert, with its two required texts."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0), strict=False) if match else None
    except json.JSONDecodeError:
        data = None
    keys = ("question_md", "reference_answer_md")
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip() for k in keys):
        raise BadGeneration("the exercise expert did not return a complete exercise")
    return data


def exercise_markdown(text: str) -> str:
    """In the chat, show only the question; the raw text is kept when it is not JSON."""
    try:
        return parse_exercise(text)["question_md"]
    except BadGeneration:
        return text


def marking_grid(data: dict, rubric_id: str, qa_type: str, topic_ids: list[str]) -> dict:
    """The generated marking grid in the format of contracts/schemas/rubric.json.

    The front-end sends it back as the inline `rubric` of `/v1/grade`. Lines without a
    name or positive points are dropped; without any usable line, one criterion covers
    the whole reference answer. An MCQ with a clear key is marked by exact match, so it
    can be graded without a language model.
    """
    grid = data.get("rubric")
    grid = grid.get("criteria") if isinstance(grid, dict) else grid
    lines = [
        c
        for c in (grid if isinstance(grid, list) else [])
        if isinstance(c, dict) and c.get("name") and type(c.get("points")) in (int, float) and c["points"] > 0
    ]
    letter = option_letter(data["reference_answer_md"]) if qa_type == "mcq" else None
    if letter:
        lines = [{"name": "Correct option", "points": sum(c["points"] for c in lines) or 1, "expected": letter}]
    lines = lines or [{"name": "Correct answer", "points": 1}]
    criteria = [
        {
            "id": f"{rubric_id}_c{i}",
            "name": str(c["name"]),
            "points": c["points"],
            "criterion_type": c["type"] if c.get("type") in ("concept", "maths", "code_test") else "concept",
            "evaluation_method": "exact_match" if letter else "llm_semantic",
            "expected_elements": [str(c.get("expected") or data["reference_answer_md"])],
        }
        for i, c in enumerate(lines, 1)
    ]
    rubric = {
        "rubric_id": rubric_id,
        "total_points": round(sum(c["points"] for c in criteria), 6),
        "topic_ids": topic_ids,
        "criteria": criteria,
    }
    # rubric.json has no question type for MCQ
    return rubric if qa_type == "mcq" else {**rubric, "question_type": qa_type}


def option_letter(answer: str) -> str | None:
    """The key of an MCQ answer such as `**B**: because...` or `(b) ...`."""
    match = re.match(
        r"\W*(?:(?:the )?(?:correct )?(?:answer|option)(?: is)?\W+)?([A-Ea-e])(?:\W|$)", answer, re.IGNORECASE
    )
    return match.group(1).upper() if match else None


def topic_id(topic: str) -> str | None:
    """The course topic for an id (T08) or a name (transformers)."""
    text = topic.strip()
    if re.fullmatch(r"[Tt]\d{2}", text):
        return text.upper()
    return next((t for t, name in TOPICS.items() if text and text.lower() in name.lower()), None)


def exercises(model, topic: str, difficulty: int, kind: str, n: int, tries: int = 2) -> list[dict]:
    """`n` items in qa_item format, each with its marking grid under `rubric`."""
    tid = topic_id(topic)
    qa_type = ITEM_TYPE[kind]
    ask = f"Give me a {LEVEL[difficulty]} {KIND[qa_type]} exercise on {TOPICS.get(tid, topic)}."
    items, asked = [], []
    for _ in range(n):
        for attempt in range(tries):
            avoid = "".join(f"\n- {q[:200]}" for q in asked)
            user = f"{ask}\nMake it different from these:{avoid}" if asked else ask
            messages = [{"role": "system", "content": PROMPTS["exercise"]}, {"role": "user", "content": user}]
            try:
                data = parse_exercise(model.generate("exercise", messages, max_new_tokens=1024))
                break
            except BadGeneration:
                if attempt == tries - 1:
                    raise
        uid = uuid.uuid4().hex[:8]
        item = {
            "id": f"GEN-{uid}",
            "type": qa_type,
            "topic_ids": [tid] if tid else [],
            "difficulty": difficulty,
            "question_md": data["question_md"],
            "reference_answer_md": data["reference_answer_md"],
            "rubric_id": f"GEN-RUB-{uid}",
            "source": "generated",
            "rubric": marking_grid(data, f"GEN-RUB-{uid}", qa_type, [tid] if tid else []),
        }
        items.append(item)
        asked.append(data["question_md"])
    return items
