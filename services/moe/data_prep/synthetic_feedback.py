"""Synthetic graded answers for the feedback expert (task 2.2, step N11).

No language model is used: each answer is built from the item's own marking grid, so
the marks are correct by construction.

- MCQ: the student picks the right option or one of the wrong ones.
- Several criteria: the answer covers some of the criteria and leaves the others out.
- One criterion: the answer is the reference answer, or the reference answer of another
  item (an answer to a different question).

Only train items are used, and every row is marked `synthetic`.
"""

import random
import re

OPTION = re.compile(r"^([A-E])[.)]\s+(.+)$", re.MULTILINE)
KEY = re.compile(r"\W*([A-E])[.):*]")


def synthetic_submissions(items: list[dict], rubrics: dict[str, list[dict]], rng: random.Random) -> list[dict]:
    """One graded answer per train item, in the flat submission format."""
    train = [it for it in items if it["split"] == "train" and rubrics.get(it.get("rubric_id"))]
    rows = []
    for it in train:
        grid = rubrics[it["rubric_id"]]
        if it["type"] == "mcq":
            row = _mcq(it, grid, rng)
        elif len(grid) > 1:
            row = _partial(grid, rng)
        else:
            others = [o for o in train if not set(o["topic_ids"]) & set(it["topic_ids"]) and o["type"] != "mcq"]
            row = _whole(it, grid, others, rng)
        if row:
            rows.append({"item_id": it["id"], "synthetic": True, **row})
    return rows


def _line(criterion: dict, correct: bool, comment: str) -> dict:
    points = criterion["points"]
    return {"name": criterion["name"], "points": points, "awarded": points if correct else 0, "comment": comment}


def _mcq(it: dict, grid: list[dict], rng: random.Random) -> dict | None:
    options = dict(OPTION.findall(it["question_md"]))
    key = KEY.match(it["reference_answer_md"])
    if not key or key.group(1) not in options or len(options) < 2:
        return None
    key = key.group(1)
    correct = rng.random() < 0.4
    choice = key if correct else rng.choice([o for o in options if o != key])
    why = it["reference_answer_md"].partition("\n\n")[2].strip()
    comment = "Correct option." if correct else f"{choice} is not correct. The correct option is {key}."
    return {
        "answer_text": f"{choice}. {options[choice]}" if rng.random() < 0.5 else choice,
        "criteria": [_line(c, correct, comment) for c in grid],
        "feedback_md": f"{'Well done.' if correct else 'Review this point.'} {why}".strip(),
    }


def _partial(grid: list[dict], rng: random.Random) -> dict:
    kept = rng.sample(range(len(grid)), rng.randint(0, len(grid)))
    if not kept:
        answer, advice = "I am not sure how to answer this.", "Start from the first criterion of the grid."
    else:
        answer = " ".join(grid[i]["expected"] for i in sorted(kept))
        advice = "All the expected elements are there."
    missing = [c["expected"] for i, c in enumerate(grid) if i not in kept]
    if missing:
        advice = "To get full marks, add: " + " ".join(missing)
    lines = [
        _line(c, i in kept, "Covered." if i in kept else f"Missing. Expected: {c['expected']}")
        for i, c in enumerate(grid)
    ]
    return {"answer_text": answer, "criteria": lines, "feedback_md": advice}


def _whole(it: dict, grid: list[dict], others: list[dict], rng: random.Random) -> dict:
    if not others or rng.random() < 0.5:
        return {
            "answer_text": it["reference_answer_md"],
            "criteria": [_line(c, True, "Covered.") for c in grid],
            "feedback_md": "All the expected elements are there.",
        }
    return {
        "answer_text": rng.choice(others)["reference_answer_md"],
        "criteria": [_line(c, False, f"Not answered. Expected: {c.get('expected', '')}".strip()) for c in grid],
        "feedback_md": "This text answers a different question. Read the question again and start from what it asks.",
    }
