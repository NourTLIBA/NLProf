"""Build the four expert training sets and the router set (task 2.2, first version).

Inputs (all optional, whatever exists is used):
    data/qa/*.jsonl            Q&A items (contracts/schemas/qa_item.json), from Abderraouf (5.1-5.3)
    data/corpus/*.jsonl        course chunks (contracts/schemas/chunk.json), from Massa (3.2-3.3)
    data/submissions/*.jsonl   graded student submissions, from Abderraouf (5.5):
                               {"item_id", "answer_text"|"answer_code", "criteria": [...], "feedback_md"}

Outputs in services/moe/data/experts/:
    explainer.jsonl, exercise.jsonl, feedback.jsonl, summariser.jsonl   chat-format SFT examples
    summariser_todo.jsonl      chunks that still need a teacher-written summary (synthetic step)
    router.jsonl               {"text", "label"} for the task router (2.3)
    stats.json                 counts per file, used in the dataset card

Every SFT line: {"messages": [{"role": "system"|"user"|"assistant", "content": ...}],
                 "expert": ..., "source": ..., "topic_ids": [...], "split": "train"|"dev"|"test"}

The split of a Q&A item is copied from the item when present (5.4); items in the
frozen test split are never written to the training sets.

    python services/moe/data_prep/build_expert_sets.py [--root .] [--seed 0]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SYSTEM = {
    "explainer": "You are NLProf, a tutor for a university NLP course. Explain precisely, with LaTeX for maths "
    "($...$, $$...$$) and fenced Python code when useful. Adapt depth to the student's level.",
    "summariser": "You are NLProf. Summarise course material faithfully as structured Markdown: key ideas, "
    "formulas in LaTeX, and one-line takeaways. Do not add facts that are not in the source.",
    "exercise": "You are NLProf. Write exam-style NLP exercises with a reference answer and a marking grid. "
    "Answer with one JSON object with fields question_md, reference_answer_md, rubric.",
    "feedback": "You are NLProf, grading against an instructor marking grid. For each criterion give the points "
    "awarded and a short justification, then constructive feedback in Markdown.",
}

ASK_EXPLAIN = [
    "{q}",
    "Can you explain this? {q}",
    "I don't get this question from the course: {q}",
    "Help me understand: {q}",
    "Explain step by step: {q}",
]
ASK_SUMMARY = [
    "Summarise this part of the course:\n\n{t}",
    "Give me the key points of this passage:\n\n{t}",
    "TL;DR of these slides please:\n\n{t}",
    "Make revision notes from:\n\n{t}",
]
ASK_EXERCISE = [
    "Give me a {lvl} {kind} exercise on {topic}.",
    "Generate a difficulty {d} question about {topic} with its answer.",
    "I want to practise {topic}: make me a {kind} exercise.",
    "Quiz me on {topic} (level {d}).",
]
ASK_FEEDBACK = [
    "Here is my answer to '{q}':\n\n{a}\n\nHow many points would I get?",
    "Grade my submission.\nQuestion: {q}\nMy answer: {a}",
    "Check my answer and give feedback: {a}",
]
GENERAL = [
    "Hi, who are you?",
    "What can you help me with?",
    "When is the exam?",
    "Thanks, that was useful!",
    "Which lectures cover transformers?",
    "How should I organise my revision for the NLP course?",
]
LEVEL = {1: "easy", 2: "medium", 3: "hard"}
KIND = {"theory": "theory", "derivation": "derivation", "code_debug": "code", "code_output": "code", "mcq": "MCQ"}


def read_jsonl(paths):
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def chat(expert, user, assistant, **meta):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM[expert]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "expert": expert,
        **meta,
    }


def build(root: Path, seed: int = 0) -> dict:
    rng = random.Random(seed)
    data = root / "data"
    items = [it for it in read_jsonl(sorted((data / "qa").glob("*.jsonl"))) if it.get("split", "train") != "test"]
    by_id = {it["id"]: it for it in items}
    chunks = list(read_jsonl(sorted((data / "corpus").glob("*.jsonl"))))
    subs = list(read_jsonl(sorted((data / "submissions").glob("*.jsonl"))))

    out = {k: [] for k in ("explainer", "exercise", "feedback", "summariser", "summariser_todo", "router")}

    for it in items:
        meta = {"source": it["source"], "topic_ids": it["topic_ids"], "split": it.get("split", "train")}
        q = it["question_md"] + (f"\n\n```python\n{it['code']}\n```" if it.get("code") else "")
        user = rng.choice(ASK_EXPLAIN).format(q=q)
        out["explainer"].append(chat("explainer", user, it["reference_answer_md"], **meta))
        out["router"].append({"text": user, "label": "explain"})

        topic = ", ".join(it["topic_ids"])
        ask = rng.choice(ASK_EXERCISE).format(
            lvl=LEVEL[it["difficulty"]], kind=KIND[it["type"]], topic=topic, d=it["difficulty"]
        )
        target = {
            "question_md": it["question_md"],
            "reference_answer_md": it["reference_answer_md"],
            "rubric": it.get("rubric_id"),
        }
        out["exercise"].append(chat("exercise", ask, json.dumps(target, ensure_ascii=False), **meta))
        out["router"].append({"text": ask, "label": "exercise"})

    for s in subs:
        it = by_id.get(s.get("item_id"))
        if not it:
            continue
        answer = s.get("answer_text") or f"```python\n{s.get('answer_code', '')}\n```"
        user = rng.choice(ASK_FEEDBACK).format(q=it["question_md"], a=answer)
        grid = "\n".join(
            f"- **{c['name']}**: {c['awarded']}/{c['points']}. {c.get('comment', '')}" for c in s["criteria"]
        )
        total = sum(c["awarded"] for c in s["criteria"]), sum(c["points"] for c in s["criteria"])
        target = f"{grid}\n\n**Total: {total[0]}/{total[1]}**\n\n{s.get('feedback_md', '')}".strip()
        out["feedback"].append(chat("feedback", user, target, source=it["source"], topic_ids=it["topic_ids"]))
        out["router"].append({"text": user, "label": "feedback"})

    for c in chunks:
        user = rng.choice(ASK_SUMMARY).format(t=c["text"])
        rec = {
            "chunk_id": c["id"],
            "source": c["source"],
            "page": c.get("page"),
            "topic_ids": c["topic_ids"],
            "user": user,
        }
        if c.get("summary_md"):  # filled in by the teacher step
            out["summariser"].append(
                chat("summariser", user, c["summary_md"], source=c["source"], topic_ids=c["topic_ids"])
            )
        else:
            out["summariser_todo"].append(rec)
        out["router"].append({"text": user[:400], "label": "summarize"})

    out["router"] += [{"text": g, "label": "general"} for g in GENERAL]
    rng.shuffle(out["router"])
    return out


def write(out: dict, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, rows in out.items():
        with open(dest / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = len(rows)
    stats["router_labels"] = dict(Counter(r["label"] for r in out["router"]))
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    stats = write(build(root, a.seed), root / "services/moe/data/experts")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
