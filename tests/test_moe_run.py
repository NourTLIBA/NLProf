"""Tests for eval/moe_run.py and for the task sent by eval/run.py."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ROOT / f"eval/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(i, kind, correct, abstained=False, expert="explainer (base model)"):
    fields = {"id": i, "type": kind, "correct": correct, "abstained": abstained}
    return {**fields, "expert": expert, "judged_by": "grader", "error": None}


def test_compare_uses_the_questions_that_both_answered():
    moe = [row("Q1", "mcq", True), row("Q2", "theory", True), row("Q3", "theory", False)]
    rag = [row("Q1", "mcq", True), row("Q2", "theory", False, abstained=True), row("Q9", "mcq", True)]
    result = load("moe_run").compare(moe, rag)
    total = result["right_answers"]["all"]
    assert (total["n"], total["moe"], total["rag"], total["both"], total["rag_declined"]) == (2, 2, 1, 1, 1)
    assert result["right_answers"]["mcq"]["n"] == 1
    assert result["experts"] == {"explainer (base model)": 3} and result["errors"] == 0


@pytest.mark.parametrize(("task", "sent"), [("auto", None), ("general", "general")])
def test_task_sent_with_a_question(monkeypatch, tmp_path, task, sent):
    run, payloads = load("run"), []
    reply = {"answer_md": "**A**", "sources": [], "expert": "x"}
    monkeypatch.setattr(run, "post_json", lambda url, path, body, t: payloads.append(body) or (200, reply, 1.0))
    args = run.parse_args(["--system", "moe", "--task", task, "--no-grader", "--out", str(tmp_path)])
    item = json.loads((ROOT / "data/split_v1/dev.jsonl").read_text(encoding="utf-8").splitlines()[0])
    run.run_chat(args, [item], None)
    assert payloads[-1].get("task") == sent  # the first request is the warm-up
