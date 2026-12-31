"""Multiple choice answers are marked from the option letters."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

GRADER = Path(__file__).resolve().parents[1]
ROOT = GRADER.parents[1]
if str(GRADER) not in sys.path:
    sys.path.insert(0, str(GRADER))

from option_marking import chosen_letters, mark_options  # noqa: E402


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


class OptionMarkingTests(unittest.TestCase):
    def test_letters_are_read_only_when_clear(self) -> None:
        cases = {
            "B": "B",
            "b": "B",
            "B. 0.006": "B",
            "**A, B**\n\nBecause": "AB",
            "A and C": "AC",
            "(D) because it is linear": "D",
            "The answer is C.": "C",
            "A model with more layers": "",
            "a language model": "",
            "I think it is the second one": "",
            "Because B": "",
            "": "",
        }
        for text, expected in cases.items():
            self.assertEqual("".join(sorted(chosen_letters(text))), expected, text)

    def test_points(self) -> None:
        question = "Pick.\n\nA. a\nB. b\nC. c\nD. d"
        one = {"type": "mcq", "question_md": question, "reference_answer_md": "**B. b**"}
        two = {**one, "reference_answer_md": "**A, B**"}
        shares = [mark_options(i, a) for i, a in ((one, "B"), (one, "A"), (one, "A, B"), (two, "A"), (two, "A, C"))]
        self.assertEqual([s[0] for s in shares if s], [1.0, 0.0, 0.0, 0.5, 0.0])
        self.assertIsNone(mark_options(one, "G"))
        self.assertIsNone(mark_options(one, "the second"))
        self.assertIsNone(mark_options({**one, "type": "theory"}, "B"))

    def test_simulated_multiple_choice_submissions_get_the_instructor_mark(self) -> None:
        items = {i["id"]: i for part in ("train", "dev") for i in _read(f"data/split_v1/{part}.jsonl")}
        subs = [s for s in _read("eval/simulated_submissions.jsonl") if s["question_type"] == "mcq"]
        self.assertEqual(len(subs), 4)
        for sub in subs:
            marked = mark_options(items[sub["request"]["item_id"]], sub["request"]["answer_text"])
            expected = sub["expected"]["score"] / sub["expected"]["max_score"]
            self.assertIsNotNone(marked, sub["submission_id"])
            self.assertAlmostEqual(marked[0], expected, msg=sub["submission_id"])

    def test_every_reference_answer_gets_full_marks(self) -> None:
        items = [i for part in ("train", "dev") for i in _read(f"data/split_v1/{part}.jsonl") if i["type"] == "mcq"]
        self.assertGreater(len(items), 100)
        for item in items:
            marked = mark_options(item, item["reference_answer_md"])
            self.assertTrue(marked is not None and marked[0] == 1.0, item["id"])


if __name__ == "__main__":
    unittest.main()
