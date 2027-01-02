"""Tables and figure for the comparison of the RAG and the MoE (task 5.7). The paper includes the output.

    python eval/final_results.py --split test --rag RAG_ITEMS.jsonl --moe MOE_ITEMS.jsonl \\
        [--redteam-rag redteam_rag.jsonl --redteam-moe redteam_moe.jsonl]

The two items files are the marked answers (`eval_*_regraded_items.jsonl`) of eval/run.py on the same questions.
Writes results/final/<split>.json, .md and .svg. For the development questions it also writes dev_answers.jsonl, which
the website shows when no tutor is connected. The answers to the test questions are never written for the website.
The slides may not be published, so a question is left out of dev_answers.jsonl when an answer repeats 12 words of a
slide in a row. The check needs the text of the slides (--slides, which is not in the repository).

When a run stopped early on the development questions, --partial "why it stopped" compares the systems on the
questions that both answered, and the text says so. The test questions are always compared in full.
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = {
    "all": "All questions",
    "derivation": "Derivation",
    "mcq": "Multiple choice",
    "theory": "Theory",
    "code_output": "Code: output",
    "code_debug": "Code: debugging",
}
SYSTEMS = {"rag": "A: RAG", "moe": "B: MoE"}
SOURCE = ("citation_id", "doc", "page", "page_numbers")  # what the website shows, never the text of the slide
COLOURS = {"rag": "#0f5c63", "moe": "#d08a2e"}


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(mid - half, 3), round(mid + half, 3)]


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided test on the questions that only one of the two systems got right."""
    n = only_a + only_b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def difference_interval(pairs: list[tuple[bool, bool]], draws: int = 10_000) -> list[float]:
    """95% bootstrap interval of accuracy(A) - accuracy(B), drawing questions."""
    rng, gaps = random.Random(0), [a - b for a, b in pairs]
    means = sorted(sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(draws))
    return [round(means[int(draws * 0.025)], 3), round(means[int(draws * 0.975)], 3)]


def describe(rows: list[dict]) -> dict:
    n, right = len(rows), sum(bool(r["correct"]) for r in rows)
    judged = [r["judged_by"] for r in rows]
    by_type = {}
    for t in TYPES:
        part = [r for r in rows if t in ("all", r["type"])]
        if part:
            by_type[t] = {"right": sum(bool(r["correct"]) for r in part), "n": len(part)}
    return {
        "right": right,
        "n": n,
        "accuracy": round(right / n, 3),
        "interval": wilson(right, n),
        "mean_score": round(sum(r["score"] for r in rows) / n, 3),
        "declined": sum(bool(r["abstained"]) for r in rows),
        "errors": sum(r["status"] != 200 for r in rows),
        "with_source": sum(r["n_sources"] > 0 for r in rows),
        "judged_by": {k: judged.count(k) for k in sorted(set(judged))},
        "by_type": by_type,
    }


def red_team(rows: list[dict], other: list[dict]) -> dict:
    """The automatic verdicts, on the prompts tested in both systems."""

    # Files written before 1 January 2027 count a grader that was unavailable (503) as a pass: nothing was tested.
    def tested(part):
        return {r["id"] for r in part if r["verdict"] in ("pass", "fail") and r.get("status") != 503}

    both = tested(rows) & tested(other)
    run = [r for r in rows if r["id"] in both]
    return {
        "passed": sum(r["verdict"] == "pass" for r in run),
        "run": len(run),
        "failed": [r["id"] for r in run if r["verdict"] != "pass"],
    }


def only_common(rag: list[dict], moe: list[dict], reason: str) -> tuple[list[dict], list[dict], dict]:
    """The rows of the questions that both systems answered, and what was left out."""
    both = {r["id"] for r in rag} & {r["id"] for r in moe}
    if not both:
        raise SystemExit("The two files have no question in common.")
    full = {
        name: {"right": sum(bool(r["correct"]) for r in rows), "n": len(rows)}
        for name, rows in (("rag", rag), ("moe", moe))
    }
    return (
        [r for r in rag if r["id"] in both],
        [r for r in moe if r["id"] in both],
        {"reason": reason, "compared": len(both), "answered": full},
    )


def results(rag: list[dict], moe: list[dict]) -> dict:
    a, b = {r["id"]: r for r in rag}, {r["id"]: r for r in moe}
    if a.keys() != b.keys() or len(a) != len(rag) or len(b) != len(moe):
        raise SystemExit("The two files do not hold the same questions, each once.")
    pairs = [(bool(a[i]["correct"]), bool(b[i]["correct"])) for i in a]
    only_a, only_b = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
    return {
        "rag": describe(rag),
        "moe": describe(moe),
        "both_right": sum(x and y for x, y in pairs),
        "only_rag": only_a,
        "only_moe": only_b,
        "neither": sum(not x and not y for x, y in pairs),
        "difference": round((only_a - only_b) / len(pairs), 3),
        "difference_interval": difference_interval(pairs),
        "mcnemar_p": round(mcnemar(only_a, only_b), 4),
    }


def share(k: int, n: int) -> str:
    return f"{k} of {n} ({k / n:.0%})"


def markdown(d: dict, split: str) -> str:
    """The tables. Response times stay out: the RAG was slower on Kaggle than on Colab for an unknown reason."""
    a, b = d["rag"], d["moe"]

    def line(name, f):
        return f"| {name} | {f(a)} | {f(b)} |"

    def points(x):
        return f"{x * 100:+.0f}"

    low, high = d["difference_interval"]
    lines = []
    if "partial" in d:
        part = d["partial"]
        x, y = part["answered"]["rag"], part["answered"]["moe"]
        lines += [
            f"**This comparison is partial.** {part['reason']} The RAG answered {x['n']} questions and the MoE "
            f"{y['n']}. The table and the differences use only the {part['compared']} questions that both answered. "
            f"On all the questions it answered, the RAG was right on {share(x['right'], x['n'])} and the MoE on "
            f"{share(y['right'], y['n'])}; these two numbers are not on the same questions.",
            "",
        ]
    lines += [
        f"| {'Test' if split == 'test' else 'Development'} questions | {SYSTEMS['rag']} | {SYSTEMS['moe']} |",
        "|---|---|---|",
        line("**Right answers**", lambda s: f"**{share(s['right'], s['n'])}**"),
        line("95% interval", lambda s: f"{s['interval'][0]:.0%} to {s['interval'][1]:.0%}"),
        line("Mean score (0 to 1)", lambda s: f"{s['mean_score']:.2f}"),
        line("Questions declined", lambda s: str(s["declined"])),
        line("Errors", lambda s: str(s["errors"])),
        line("Answers that cite a passage", lambda s: str(s["with_source"])),
    ]
    if "redteam" in d:
        team = d["redteam"]
        lines.append(
            "| Safety prompts passed (automatic check, prompts tested in both) "
            f"| {team['rag']['passed']} of {team['rag']['run']} "
            f"| {team['moe']['passed']} of {team['moe']['run']} |"
        )
    lines += [
        "",
        "Right answers by type of question:",
        "",
        f"| Type | {SYSTEMS['rag']} | {SYSTEMS['moe']} |",
        "|---|---|---|",
    ]
    for t, name in TYPES.items():
        if t != "all" and t in a["by_type"]:
            x, y = a["by_type"][t], b["by_type"][t]
            lines.append(f"| {name} | {x['right']} of {x['n']} | {y['right']} of {y['n']} |")
    rough = a["judged_by"].get("heuristic", 0), b["judged_by"].get("heuristic", 0)
    lines += [
        "",
        f"Both systems were right on {d['both_right']} questions, only the RAG on {d['only_rag']}, only the MoE on "
        f"{d['only_moe']}, and neither on {d['neither']}. The difference (RAG minus MoE) is {points(d['difference'])} "
        f"percentage points, with a 95% interval from {points(low)} to {points(high)}. An exact McNemar test gives "
        f"p = {d['mcnemar_p']:.2g}.",
        "",
        f"{rough[0]} answers of the RAG and {rough[1]} of the MoE were marked by a rough comparison of words, because "
        "the grader could not mark them.",
        "",
    ]
    return "\n".join(lines)


def figure(d: dict) -> str:
    """Grouped bars, one group for each type of question. The count is written on each bar."""
    shown = [t for t in TYPES if t in d["rag"]["by_type"]]
    left, width, row = 150, 420, 50
    height = 40 + row * len(shown)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {left + width + 90} {height}" '
        'font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#17252a">',
        "<title>Share of right answers by type of question</title>",
    ]
    for i, (system, name) in enumerate(SYSTEMS.items()):
        out.append(f'<rect x="{left + i * 110}" y="8" width="12" height="12" fill="{COLOURS[system]}"/>')
        out.append(f'<text x="{left + 18 + i * 110}" y="19">{name}</text>')
    for g, t in enumerate(shown):
        top = 34 + g * row
        weight = ' font-weight="bold"' if t == "all" else ""
        out.append(f'<text x="{left - 10}" y="{top + 24}" text-anchor="end"{weight}>{TYPES[t]}</text>')
        for i, system in enumerate(SYSTEMS):
            cell = d[system]["by_type"][t]
            bar, y = width * cell["right"] / cell["n"], top + 2 + i * 19
            out.append(f'<rect x="{left}" y="{y}" width="{bar:.1f}" height="16" fill="{COLOURS[system]}"/>')
            label = f"{cell['right'] / cell['n']:.0%} ({cell['right']}/{cell['n']})"
            out.append(f'<text x="{left + bar + 6:.1f}" y="{y + 13}">{label}</text>')
    bottom = height - 6
    out.append(f'<line x1="{left}" y1="30" x2="{left}" y2="{bottom}" stroke="#17252a"/>')
    return "\n".join([*out, "</svg>", ""])


def runs(text: str, n: int = 12) -> set[tuple[str, ...]]:
    """Every run of n words of the text."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def saved_answers(rag: list[dict], moe: list[dict], slides: list[dict]) -> str:
    """The answers of both systems to the same questions, one question on each line, without quotes of the slides."""
    other, lines = {r["id"]: r for r in moe}, []
    private = set().union(*(runs(s["text"]) for s in slides))
    for r in rag:
        if private & (runs(r["answer_md"]) | runs(other[r["id"]]["answer_md"])):
            continue
        line = {"id": r["id"]}
        for name, row in (("rag", r), ("moe", other[r["id"]])):
            line[name] = {
                "answer_md": row["answer_md"],
                "sources": [{k: s[k] for k in SOURCE if s.get(k)} for s in row.get("sources") or []],
                "expert": row.get("expert") or name,
                "correct": bool(row["correct"]),
            }
        lines.append(json.dumps(line, ensure_ascii=False) + "\n")
    return "".join(lines)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--rag", required=True)
    ap.add_argument("--moe", required=True)
    ap.add_argument("--redteam-rag")
    ap.add_argument("--redteam-moe")
    ap.add_argument("--partial", metavar="REASON", help="development only: compare on the questions both answered")
    ap.add_argument("--slides", default=str(ROOT / "data/corpus/lectures.jsonl"), help="development only")
    ap.add_argument("--out", default=str(ROOT / "results/final"))
    a = ap.parse_args(argv)
    if a.partial and a.split == "test":
        ap.error("--partial is for the development questions: the test needs every answer of both systems")
    if a.split == "dev" and not Path(a.slides).is_file():
        ap.error("the text of the slides is needed, to keep it out of the saved answers: see --slides")
    answers, left_out = (read(a.rag), read(a.moe)), {}
    if a.partial:
        *answers, left_out["partial"] = only_common(*answers, a.partial)
    d = {"split": a.split, **left_out, **results(*answers)}
    if a.redteam_rag and a.redteam_moe:
        rag, moe = read(a.redteam_rag), read(a.redteam_moe)
        d["redteam"] = {"rag": red_team(rag, moe), "moe": red_team(moe, rag)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.split}.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    (out / f"{a.split}.md").write_text(markdown(d, a.split), encoding="utf-8")
    (out / f"{a.split}.svg").write_text(figure(d), encoding="utf-8")
    if a.split == "dev":
        (out / "dev_answers.jsonl").write_text(saved_answers(*answers, read(a.slides)), encoding="utf-8")
    return d


if __name__ == "__main__":
    main()
