"""Run the MoE on the evaluation questions on a free GPU (Colab or Kaggle), task 5.7.

    python eval/moe_run.py                      # the 55 development questions, to check that all works
    python eval/moe_run.py --split test         # the 68 frozen test questions: once, at the end

The answers are saved first and marked afterwards, by the grader with the judge model qwen2.5:3b. The RAG
answers (of rag_run.py when they exist, else of the first run) are marked again by the same grader, so that the
two approaches can be compared.
Same limits as the RAG: 2048 tokens for an answer, 300 seconds for a request.
No task is sent with the questions: the router chooses the expert, as for a student.

Try it on a small computer, without a judge: --model Qwen/Qwen3-0.6B --limit 2 --no-judge --max-new-tokens 40
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGE = "qwen2.5:3b"
SAVED_RAG = "results/rag_{split}_graded/eval_rag_regraded_items.jsonl"
NEW_RAG = "results/rag_{split}_v2/answers/eval_rag_items.jsonl"  # written by rag_run.py: the corrected RAG
# The harness stops when a question type cannot be graded. Code needs Docker, which Colab and Kaggle lack:
# those answers get the rough heuristic, visible as judged_by = "heuristic".
MARK = "import sys; sys.path.insert(0, 'eval'); import run; run.preflight = lambda *a: None; run.main()"


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def start(name: str, command: list, url: str, out: Path, minutes: float, **env) -> subprocess.Popen:
    """Start a service and wait until it answers. The MoE answers only after its model is loaded."""
    with open(out / f"{name}.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + minutes * 60
    while time.time() < deadline and process.poll() is None:
        try:
            urllib.request.urlopen(url, timeout=2)
            print(f"{name} is ready", flush=True)
            return process
        except OSError:
            time.sleep(2)
    process.terminate()
    raise SystemExit(f"{name} did not start:\n" + (out / f"{name}.log").read_text(encoding="utf-8")[-3000:])


def compare(moe: list[dict], rag: list[dict]) -> dict:
    """Right answers of both approaches on the same questions, in total and for each question type."""
    old = {r["id"]: r for r in rag}
    pairs = [(m, old[m["id"]]) for m in moe if m["id"] in old]
    table = {}
    for m, r in pairs:
        for key in ("all", m["type"]):
            row = table.setdefault(key, dict.fromkeys(("n", "moe", "rag", "both", "moe_declined", "rag_declined"), 0))
            row["n"] += 1
            row["moe"] += bool(m["correct"])
            row["rag"] += bool(r["correct"])
            row["both"] += bool(m["correct"] and r["correct"])
            row["moe_declined"] += bool(m["abstained"])
            row["rag_declined"] += bool(r["abstained"])
    counts = {}
    for name, rows in (("experts", [m.get("expert") for m in moe]), ("moe_judged_by", [m["judged_by"] for m in moe])):
        counts[name] = {str(k): rows.count(k) for k in sorted(set(rows), key=str)}
    return {"right_answers": table, **counts, "errors": sum(bool(m["error"]) for m in moe)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument(
        "--adapters", default=None, help="folder with the trained experts; without it, the base model alone"
    )
    ap.add_argument("--out", default=None, help="default: results/moe_<split>")
    ap.add_argument("--copy-to", default=None, help="folder that keeps a copy after each step, such as Google Drive")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out or ROOT / f"results/moe_{a.split}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    adapters = Path(a.adapters).resolve() if a.adapters else None
    if adapters and not adapters.is_dir():
        raise SystemExit(f"no such folder: {adapters}")
    answers = out / "answers/eval_moe_items.jsonl"
    if answers.exists() and a.split == "test":
        print("The test answers exist already. They are marked again, not generated again.")
    base = ["--system", "moe", "--split", a.split, "--task", "auto", "--timeout", "300", "--skip-grading"]
    base += ["--final"] if a.split == "test" else []
    base += ["--limit", str(a.limit)] if a.limit else []

    def keep():
        if a.copy_to:
            shutil.copytree(out, Path(a.copy_to) / out.name, dirs_exist_ok=True)

    if not (answers.exists() and a.split == "test"):
        moe = start(
            "moe",
            [sys.executable, "-m", "uvicorn", "services.moe.app:app", "--port", "8002"],
            "http://127.0.0.1:8002/health",
            out,
            30,
            NLPROF_MOE_MODEL=a.model,
            NLPROF_MOE_ADAPTERS=str(adapters or ""),
            NLPROF_MOE_MAX_NEW_TOKENS=str(a.max_new_tokens),
        )
        try:
            command = [sys.executable, "eval/run.py", *base, "--no-grader", "--out", str(out / "answers")]
            command += ["--url", "http://127.0.0.1:8002"]
            subprocess.run(command, cwd=ROOT, check=True)
        finally:
            moe.terminate()  # frees the GPU for the judge
            moe.wait()
            keep()

    running = []
    try:
        if not a.no_judge:
            running.append(start("ollama", ["ollama", "serve"], "http://127.0.0.1:11434/", out, 2))
            subprocess.run(["ollama", "pull", JUDGE], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        grader = [sys.executable, "services/grader/app.py"]
        env = {"NLPROF_GRADER_HOST": "127.0.0.1", "NLPROF_GRADER_PORT": "8013", "NLPROF_LLM_MODEL": JUDGE}
        env["NLPROF_LLM_PROVIDER"] = "none" if a.no_judge else "ollama"
        running.append(start("grader", grader, "http://127.0.0.1:8013/health", out, 2, **env))
        mark = [sys.executable, "-c", MARK, *base[2:], "--grader-url", "http://127.0.0.1:8013"]
        rag = NEW_RAG.format(split=a.split)
        if not (ROOT / rag).is_file():
            rag = SAVED_RAG.format(split=a.split)
        for system, saved in (("moe", str(answers)), ("rag", rag)):
            command = [*mark, "--system", system, "--regrade", saved, "--out", str(out / system)]
            subprocess.run(command, cwd=ROOT, check=True)
    finally:
        for process in running:
            process.terminate()
        keep()

    result = {"split": a.split, "model": a.model, "trained_experts_available": bool(adapters)}
    result["rag_answers"] = rag
    result["judge"] = None if a.no_judge else JUDGE
    result["max_new_tokens"] = a.max_new_tokens
    result |= compare(*(read(out / s / f"eval_{s}_regraded_items.jsonl") for s in ("moe", "rag")))
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    keep()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
