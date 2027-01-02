"""Tests for eval/final_results.py."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_results", ROOT / "eval/final_results.py")
final = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final)


def rows(marks, kind="theory"):
    base = {"type": kind, "abstained": False, "status": 200, "n_sources": 0, "wall_ms": 2000, "judged_by": "grader"}
    base |= {"answer_md": "text", "sources": [{"doc": "L03", "page": 4, "text": "slide"}]}
    return [{**base, "id": f"Q{i}", "correct": bool(m), "score": float(m)} for i, m in enumerate(marks)]


@pytest.fixture
def slides(tmp_path):
    path = tmp_path / "slides.jsonl"
    path.write_text(json.dumps({"id": "L03-p004", "text": "One two three four\nfive six. " * 4}), encoding="utf-8")
    return str(path)


def test_counts_and_sign_of_the_difference():
    d = final.results(rows([1, 1, 1, 0]), rows([1, 0, 0, 0]))
    assert (d["both_right"], d["only_rag"], d["only_moe"], d["neither"]) == (1, 2, 0, 1)
    assert d["difference"] == 0.5 and d["mcnemar_p"] == 0.5
    assert d["rag"]["accuracy"] == 0.75


def test_mcnemar_matches_known_values():
    assert final.mcnemar(0, 0) == 1 and final.mcnemar(5, 5) == 1
    assert final.mcnemar(1, 9) == pytest.approx(0.021484, abs=1e-6)


def test_different_questions_are_refused():
    with pytest.raises(SystemExit):
        final.results(rows([1, 1]), rows([1]))


def test_a_partial_run_is_compared_on_the_common_questions(tmp_path, slides):
    for name, marks in (("a", [1, 0]), ("b", [0, 0, 1, 1])):
        text = "\n".join(json.dumps(r) for r in rows(marks))
        (tmp_path / f"{name}.jsonl").write_text(text, encoding="utf-8")
    files = ["--rag", f"{tmp_path}/a.jsonl", "--moe", f"{tmp_path}/b.jsonl", "--out", str(tmp_path), "--slides", slides]
    d = final.main(["--split", "dev", *files, "--partial", "The machine stopped."])
    assert (d["rag"]["n"], d["moe"]["n"], d["moe"]["right"]) == (2, 2, 0)
    text = (tmp_path / "dev.md").read_text(encoding="utf-8")
    assert "The machine stopped. The RAG answered 2 questions and the MoE 4." in text and "2 of 4 (50%)" in text
    with pytest.raises(SystemExit):
        final.main(["--split", "test", *files, "--partial", "The machine stopped."])


def test_an_answer_that_quotes_a_slide_is_not_saved(slides):
    a, b = rows([1, 1, 1]), rows([1, 1, 1])
    a[0]["answer_md"] = "The slide says: one two three four five six one two three four five SIX."
    b[1]["answer_md"] = "One two three four five six one two three four five, and no more."
    saved = [json.loads(line)["id"] for line in final.saved_answers(a, b, final.read(slides)).splitlines()]
    assert saved == ["Q1", "Q2"]


def test_the_slides_are_needed_for_the_saved_answers(tmp_path):
    with pytest.raises(SystemExit):
        final.main(["--split", "dev", "--rag", "a", "--moe", "b", "--slides", f"{tmp_path}/none.jsonl"])


def test_files_are_written(tmp_path, slides):
    for name, marks in (("a", [1, 0]), ("b", [0, 0])):
        text = "\n".join(json.dumps(r) for r in rows(marks))
        (tmp_path / f"{name}.jsonl").write_text(text, encoding="utf-8")
    files = ["--rag", f"{tmp_path}/a.jsonl", "--moe", f"{tmp_path}/b.jsonl", "--out", str(tmp_path)]
    final.main(["--split", "dev", *files, "--slides", slides])
    assert "**1 of 2 (50%)** | **0 of 2 (0%)**" in (tmp_path / "dev.md").read_text(encoding="utf-8")
    saved = (tmp_path / "dev_answers.jsonl").read_text(encoding="utf-8")
    assert len(saved.splitlines()) == 2 and "slide" not in saved
    assert "50% (1/2)" in (tmp_path / "dev.svg").read_text(encoding="utf-8")
