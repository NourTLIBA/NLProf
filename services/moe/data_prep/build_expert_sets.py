"""Build the four expert training sets and the router set (task 2.2, first version).

Inputs (all optional, whatever exists is used):
    data/qa/*.jsonl            Q&A items (contracts/schemas/qa_item.json), from Abderraouf (5.1-5.3)
    data/corpus/*.jsonl        course chunks (contracts/schemas/chunk.json), from Massa (3.2-3.3)
    data/summaries/*.jsonl     {"chunk_id", "summary_md", "split"}: written summaries, joined to the chunks by id
    data/split_v1/split.json   {"split": {item id: "train"|"dev"|"test"|...}}, the frozen split (5.4)
    data/rubrics/*.jsonl       marking grids (contracts/schemas/rubric.json), linked by rubric_id
    data/submissions/*.jsonl and eval/simulated_submissions.jsonl
                               graded student submissions (5.5), either flat
                               {"item_id", "answer_text"|"answer_code", "criteria": [...], "feedback_md"}
                               or nested as {"request": {item_id, answers}, "expected": {criteria, feedback_md}}

Outputs in services/moe/data/experts/:
    explainer.jsonl, exercise.jsonl, feedback.jsonl, summariser.jsonl   chat-format SFT examples
    summariser_todo.jsonl      chunks that still need a teacher-written summary (synthetic step)
    <expert>_dev.jsonl         the dev-split rows of the same expert, never mixed with the training rows
    router.jsonl               {"text", "label", "split"} for the task router (2.3)
    stats.json                 counts per file, used in the dataset card

Every SFT line: {"messages": [{"role": "system"|"user"|"assistant", "content": ...}],
                 "expert": ..., "source": ..., "topic_ids": [...], "split": "train"|"dev"|"test"}

The split of a Q&A item comes from split.json, or from the item itself when split.json
does not list it. Only train and dev items are used: test items, items kept apart and
items without any split are dropped, and repeated items are used once.

The feedback set also gets one synthetic graded answer per train item, built from the
marking grid and marked "synthetic" (see synthetic_feedback.py).

    python services/moe/data_prep/build_expert_sets.py [--root .] [--seed 0]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

if __package__:
    from .synthetic_feedback import synthetic_submissions
else:  # run as a script
    from synthetic_feedback import synthetic_submissions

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
    "Check my answer and give feedback.\n\n{q}\n\nMy answer: {a}",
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


TOPICS = {
    "T01": "an introduction to NLP",
    "T02": "regular expressions, tokenization and edit distance",
    "T03": "n-gram language models",
    "T04": "text classification",
    "T05": "vector semantics and embeddings",
    "T06": "neural networks",
    "T07": "RNNs and LSTMs",
    "T08": "transformers",
    "T09": "large language models",
    "T10": "masked language models",
    "T11": "question answering, information retrieval and RAG",
    "T12": "parsing",
    "T13": "fine-tuning",
    "T14": "evaluation",
}
EXPERTS = ("explainer", "exercise", "feedback", "summariser")


def load_items(root: Path) -> list[dict]:
    """Train and dev Q&A items, each with its split, without duplicates."""
    split_file = root / "data/split_v1/split.json"
    split = json.loads(split_file.read_text(encoding="utf-8"))["split"] if split_file.exists() else None
    items, ids, questions = [], set(), set()
    for it in read_jsonl(sorted((root / "data/qa").glob("*.jsonl"))):
        part = it.get("split", "train") if split is None else split.get(it["id"], it.get("split"))
        question = (it["question_md"].strip(), it.get("code"))
        if part not in ("train", "dev") or it["id"] in ids or question in questions:
            continue
        ids.add(it["id"])
        questions.add(question)
        items.append({**it, "split": part})
    return items


def load_submissions(root: Path) -> list[dict]:
    """Graded submissions in one flat format."""
    files = [*sorted((root / "data/submissions").glob("*.jsonl")), root / "eval/simulated_submissions.jsonl"]
    return [{**s, **s.get("request", {}), **s.get("expected", {})} for s in read_jsonl(f for f in files if f.exists())]


def load_chunks(root: Path) -> list[dict]:
    """Course chunks, with their written summary and its split when there is one."""
    written = {s["chunk_id"]: s for s in read_jsonl(sorted((root / "data/summaries").glob("*.jsonl")))}
    return [{**c, **written.get(c["id"], {})} for c in read_jsonl(sorted((root / "data/corpus").glob("*.jsonl")))]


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
    items = load_items(root)
    by_id = {it["id"]: it for it in items}
    chunks = load_chunks(root)
    subs = load_submissions(root)
    rubrics = {r["id"]: r["criteria"] for r in read_jsonl(sorted((data / "rubrics").glob("*.jsonl")))}

    out = {k: [] for k in ("explainer", "exercise", "feedback", "summariser", "summariser_todo", "router")}

    for it in items:
        meta = {"source": it["source"], "topic_ids": it["topic_ids"], "split": it["split"]}
        q = it["question_md"] + (f"\n\n```python\n{it['code']}\n```" if it.get("code") else "")
        user = rng.choice(ASK_EXPLAIN).format(q=q)
        out["explainer"].append(chat("explainer", user, it["reference_answer_md"], **meta))
        out["router"].append({"text": user, "label": "explain", "split": it["split"]})

        topic = " and ".join(TOPICS.get(t, t) for t in it["topic_ids"])
        ask = rng.choice(ASK_EXERCISE).format(
            lvl=LEVEL[it["difficulty"]], kind=KIND[it["type"]], topic=topic, d=it["difficulty"]
        )
        target = {
            "question_md": it["question_md"],
            "reference_answer_md": it["reference_answer_md"],
            "rubric": rubrics.get(it.get("rubric_id"), it.get("rubric_id")),
        }
        out["exercise"].append(chat("exercise", ask, json.dumps(target, ensure_ascii=False), **meta))
        out["router"].append({"text": ask, "label": "exercise", "split": it["split"]})

    for s in subs + synthetic_submissions(items, rubrics, random.Random(seed)):
        it = by_id.get(s.get("item_id"))
        if not it:
            continue
        code = f"```python\n{s['answer_code']}\n```" if s.get("answer_code") else ""
        answer = "\n\n".join(part for part in (s.get("answer_text"), code) if part)
        user = rng.choice(ASK_FEEDBACK).format(q=it["question_md"], a=answer)
        grid = "\n".join(
            f"- **{c['name']}**: {c['awarded']}/{c['points']}. {c.get('comment', '')}" for c in s["criteria"]
        )
        total = sum(c["awarded"] for c in s["criteria"]), sum(c["points"] for c in s["criteria"])
        target = f"{grid}\n\n**Total: {total[0]}/{total[1]}**\n\n{s.get('feedback_md', '')}".strip()
        meta = {"source": it["source"], "topic_ids": it["topic_ids"], "split": it["split"]}
        if s.get("synthetic"):
            meta["synthetic"] = True
        out["feedback"].append(chat("feedback", user, target, **meta))
        out["router"].append({"text": user, "label": "feedback", "split": it["split"]})

    for c in chunks:
        part = c.get("split", "train")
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
                chat("summariser", user, c["summary_md"], source=c["source"], topic_ids=c["topic_ids"], split=part)
            )
        else:
            out["summariser_todo"].append(rec)
        out["router"].append({"text": user[:400], "label": "summarize", "split": part})

    out["router"] += [{"text": g, "label": "general", "split": "train"} for g in GENERAL]
    rng.shuffle(out["router"])
    return out


def write(out: dict, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    files = dict(out)
    for name in EXPERTS:
        files[name] = [r for r in out[name] if r["split"] == "train"]
        files[f"{name}_dev"] = [r for r in out[name] if r["split"] == "dev"]
    stats = {}
    for name, rows in files.items():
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
