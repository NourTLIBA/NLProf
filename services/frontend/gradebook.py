"""Marks given by the grader, kept by the website for the dashboard and for the suggested next exercise.

The grader only counts submissions (`/v1/stats`), so scores per topic, common mistakes and plagiarism
flags come from here. SQLite file: NLPROF_GRADEBOOK, by default gradebook.db in the current folder.
Answers are not stored.
"""

import csv
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = (
    "submitted_at",
    "student",
    "item_id",
    "origin",
    "type",
    "topic_ids",
    "difficulty",
    "score",
    "max_score",
    "plagiarism",
    "similarity",
    "criteria",
)


def path() -> Path:
    return Path(os.environ.get("NLPROF_GRADEBOOK", "gradebook.db"))


def _connect() -> sqlite3.Connection:
    path().parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path())
    db.execute(f"CREATE TABLE IF NOT EXISTS marks ({', '.join(COLUMNS)})")
    return db


def add(student: str, item: dict, result: dict) -> None:
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        student,
        item["id"],
        "generated" if item.get("source") == "generated" else "course",
        item["type"],
        json.dumps(item["topic_ids"]),
        item["difficulty"],
        result["score"],
        result["max_score"],
        int(result["plagiarism"]["flag"]),
        result["plagiarism"]["similarity"],
        json.dumps([{k: c[k] for k in ("name", "points", "awarded")} for c in result["criteria"]]),
    )
    with closing(_connect()) as db, db:
        db.execute(f"INSERT INTO marks VALUES ({', '.join('?' * len(COLUMNS))})", row)


def rows(student: str | None = None) -> list[dict]:
    """All marks, oldest first, with `share` = score / max_score."""
    where, values = ("WHERE student = ?", (student,)) if student is not None else ("", ())
    with closing(_connect()) as db:
        found = db.execute(f"SELECT * FROM marks {where} ORDER BY rowid", values).fetchall()
    out = []
    for values in found:
        r = dict(zip(COLUMNS, values, strict=True))
        r["topic_ids"], r["criteria"] = json.loads(r["topic_ids"]), json.loads(r["criteria"])
        r["share"] = r["score"] / r["max_score"] if r["max_score"] else 0.0
        out.append(r)
    return out


def by_topic(marks: list[dict]) -> dict[str, tuple[float, int]]:
    """Topic id -> (average share, number of answers)."""
    shares: dict[str, list[float]] = {}
    for r in marks:
        for topic in r["topic_ids"]:
            shares.setdefault(topic, []).append(r["share"])
    return {t: (sum(s) / len(s), len(s)) for t, s in sorted(shares.items())}


def by_student(marks: list[dict]) -> list[dict]:
    """One line for each student: answers, average, weakest topic, last answer. The lowest average comes first."""
    groups: dict[str, list[dict]] = {}
    for r in marks:
        groups.setdefault(r["student"], []).append(r)
    lines = []
    for name, own in groups.items():
        topics = {t: v for t, v in by_topic(own).items() if v[0] < 1}
        lines.append(
            {
                "student": name,
                "answers": len(own),
                "average": round(sum(r["share"] for r in own) / len(own), 2),
                "weakest topic": min(topics, key=lambda t: topics[t][0]) if topics else "",
                "last answer": own[-1]["submitted_at"],
            }
        )
    return sorted(lines, key=lambda x: x["average"])


def common_mistakes(marks: list[dict], top: int = 5) -> list[dict]:
    """The marking lines where most points were lost, by question."""
    lost: dict[tuple, list[float]] = {}
    for r in marks:
        for c in r["criteria"]:
            if c["points"]:
                lost.setdefault((r["item_id"], c["name"]), []).append(1 - c["awarded"] / c["points"])
    lines = [
        {"question": item, "criterion": name, "answers": len(v), "points lost": round(sum(v) / len(v), 2)}
        for (item, name), v in lost.items()
    ]
    return sorted((x for x in lines if x["points lost"] > 0), key=lambda x: (-x["points lost"], -x["answers"]))[:top]


def suggestion(student: str) -> tuple[str, int] | None:
    """The next exercise: the weakest topic, at a difficulty that follows the last three marks on it.

    80% or more: one level up. Under 50%: one level down. A topic mastered at level 3 is left out.
    """
    marks = rows(student)
    plans = []
    for topic in by_topic(marks):
        last = [r for r in marks if topic in r["topic_ids"]][-3:]
        share = sum(r["share"] for r in last) / len(last)
        level = last[-1]["difficulty"]
        if share >= 0.8 and level == 3:
            continue
        step = 1 if share >= 0.8 else -1 if share < 0.5 else 0
        plans.append((share, topic, min(3, max(1, level + step))))
    return min(plans)[1:] if plans else None


def to_csv(marks: list[dict]) -> str:
    """Spreadsheet export. A text that a spreadsheet would run as a formula gets a leading quote."""

    def safe(value):
        return f"'{value}" if isinstance(value, str) and value[:1] in "=+-@\t\r" and value else value

    out = io.StringIO()
    names = [c for c in COLUMNS if c != "criteria"]
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(names)
    for r in marks:
        writer.writerow([safe(" ".join(r[n]) if n == "topic_ids" else r[n]) for n in names])
    return out.getvalue()
