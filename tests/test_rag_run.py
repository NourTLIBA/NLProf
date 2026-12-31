"""Tests for eval/rag_run.py: which files are indexed, how they are cut, how two runs are compared."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rag_run_under_test", ROOT / "eval/rag_run.py")
rag_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_run)


class Words:
    """One token for each word."""

    def __call__(self, text, **_):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def encode(self, text, **_):
        return text.split()


@pytest.mark.parametrize(
    ("name", "used"),
    [
        ("Chapter 03_Language Modeling.pdf", True),
        ("032-01-Presentation.pdf", True),
        ("032-01-Presentation-Solutions.pdf", False),
        ("S1-2025 Midterm.pdf", False),
        ("NLP Final Exam.pdf", False),
    ],
)
def test_only_lectures_and_workshop_slides_are_indexed(name, used):
    assert rag_run.is_course_material(name) is used


def test_chunks_overlap_and_keep_their_pages():
    pages = [(1, " ".join(f"a{i}" for i in range(400))), (2, ""), (3, " ".join(f"b{i}" for i in range(400)))]
    first, second = rag_run.chunk_document("Chapter 01.pdf", pages, Words())
    assert len(first["text"].split()) == 500 and first["page_numbers"] == [1, 3]
    assert first["text"].split()[-50:] == second["text"].split()[:50]
    assert second["page_numbers"] == [3] and first["chunk_id"] != second["chunk_id"]


def test_saved_index_is_used_as_it_is(tmp_path):
    saved = tmp_path / "drive/deep/folder"
    saved.mkdir(parents=True)
    (saved / "chunks.jsonl").write_text("{}\n", encoding="utf-8")
    (saved / "index_config.json").write_text("{}", encoding="utf-8")
    rag_run.prepare_index(tmp_path / "drive", tmp_path / "index")
    assert (tmp_path / "index/chunks.jsonl").read_text(encoding="utf-8") == "{}\n"


def test_compare_counts_both_runs():
    def row(i, correct, abstained):
        return {"id": i, "type": "theory", "correct": correct, "abstained": abstained, "judged_by": "grader"}

    new = [row("Q1", True, False), row("Q2", True, False)]
    old = [row("Q1", False, True), row("Q2", True, False)]
    total = rag_run.compare(new, old)["right_answers"]["all"]
    assert (total["n"], total["right"], total["right_before"]) == (2, 2, 1)
    assert (total["declined"], total["declined_before"]) == (0, 1)
