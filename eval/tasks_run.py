"""Small rating-based evaluation of summaries and explanations (tutor tasks 'summarize' and 'explain').

Step 1  ask the system:   python eval/tasks_run.py --system rag --url https://YOUR-LINK --out results/tasks_rag
Step 2  open results/tasks_rag/tasks_rag_rating.csv in Excel and fill the three score columns (1-5):
          correct  = facts and maths are right (5 = fully right, 3 = some errors or gaps, 1 = wrong or useless)
          clear    = a student at the stated level can follow it
          grounded = it uses the course material and matches the lectures
        Leave the three columns EMPTY for rows where abstained = yes (the system refused).
Step 3  average the scores:  python eval/tasks_run.py --score results/tasks_rag/tasks_rag_rating.csv
Same files and commands work for --system moe, so both systems get the same 20 prompts.
"""

import argparse
import csv
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REFUSAL = re.compile(
    r"couldn.t find|could not find|insufficient|sufficient course evidence|can.t help|cannot help|unable to", re.I
)
COLS = [
    "id",
    "task",
    "level",
    "topic",
    "prompt",
    "answer",
    "n_sources",
    "abstained",
    "latency_s",
    "correct",
    "clear",
    "grounded",
    "notes",
]


def post(url, payload, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "ngrok-skip-browser-warning": "1"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:200]}, time.time() - t0
    except Exception as e:  # network drop, timeout
        return None, {"error": f"{type(e).__name__}: {e}"[:200]}, time.time() - t0


def ask(args):
    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / f"tasks_{args.system}.jsonl"
    jl.write_text("", encoding="utf-8")
    if not args.selftest:
        print("Warm-up request (not saved)...", file=sys.stderr)
        post(args.url, {"message": "What is a language model?"}, max(args.timeout, 900))
    rows = []
    for n, p in enumerate(prompts, 1):
        status, data, sec = post(
            args.url, {"message": p["message"], "task": p["task"], "level": p["level"]}, args.timeout
        )
        ans = data.get("answer_md") or ""
        srcs = data.get("sources") or []
        row = {
            "id": p["id"],
            "task": p["task"],
            "level": p["level"],
            "topic": p["topic"],
            "prompt": p["message"],
            "answer": ans if status == 200 else f"[ERROR {status}] {data.get('error', '')}",
            "n_sources": len(srcs),
            "abstained": "yes" if status == 200 and not srcs and REFUSAL.search(ans[:300]) else "no",
            "latency_s": round(sec, 1),
            "status": status,
        }
        rows.append(row)
        with open(jl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")  # saved as we go
        print(
            f"[{n}/{len(prompts)}] {p['id']} {p['task']:9} status={status} sources={len(srcs)} {sec:.0f}s",
            file=sys.stderr,
        )
    sheet = out / f"tasks_{args.system}_rating.csv"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore", delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "correct": "", "clear": "", "grounded": "", "notes": ""})
    errs = sum(r["status"] != 200 for r in rows)
    ab = {t: sum(r["abstained"] == "yes" for r in rows if r["task"] == t) for t in ("summarize", "explain")}
    print(
        f"\nDone: {len(rows)} prompts, {errs} errors. "
        f"Refusals: summarize {ab['summarize']}/10, explain {ab['explain']}/10."
    )
    print(f"Now open and rate: {sheet}")


def score(path):
    with open(path, newline="", encoding="utf-8-sig") as f:  # newline="" keeps multi-line answers inside their cell
        text = f.read()
    header = text.split("\n")[0]
    delim = max(";,\t", key=header.count)  # Excel in some countries saves with ';'
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delim))

    def num(v):
        try:
            return float(str(v).replace(",", "."))
        except ValueError:
            return None

    print(f"{'task':10} {'n':>3} {'refused':>8} {'rated':>6} {'correct':>8} {'clear':>6} {'grounded':>9}")
    for t in ("summarize", "explain"):
        g = [r for r in rows if r["task"] == t]
        rated = [
            r
            for r in g
            if r["abstained"] != "yes" and all(num(r[c]) is not None for c in ("correct", "clear", "grounded"))
        ]
        m = {
            c: (sum(num(r[c]) for r in rated) / len(rated)) if rated else float("nan")
            for c in ("correct", "clear", "grounded")
        }
        print(
            f"{t:10} {len(g):>3} {sum(r['abstained'] == 'yes' for r in g):>8} {len(rated):>6} "
            f"{m['correct']:>8.2f} {m['clear']:>6.2f} {m['grounded']:>9.2f}"
        )
    missing = [
        r["id"]
        for r in rows
        if r["abstained"] != "yes" and any(num(r[c]) is None for c in ("correct", "clear", "grounded"))
    ]
    if missing:
        print("Not rated yet:", missing)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["rag", "moe"], default="rag")
    ap.add_argument("--url")
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("tasks_prompts.jsonl")))
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default="results/tasks")
    ap.add_argument("--score", metavar="RATING_CSV")
    ap.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.score:
        return score(a.score)
    if not a.url:
        ap.error("--url is required")
    ask(a)


if __name__ == "__main__":
    main()
