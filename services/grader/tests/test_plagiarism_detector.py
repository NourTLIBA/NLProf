"""Unit tests for services/grader/plagiarism_detector.py (Task 4.5)."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from plagiarism_detector import (  # noqa: E402
    PlagiarismConfig,
    PlagiarismDetector,
    ReviewStatus,
    SubmissionKind,
    SubmissionRecord,
    build_student_safe_status,
    to_grade_response_plagiarism,
)

_FACTORIAL_ITER = """\
def factorial(n):
    if n < 0:
        raise ValueError("negative")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
"""

_FACTORIAL_RECURSIVE = """\
def factorial(n):
    if n < 0:
        raise ValueError("negative")
    if n <= 1:
        return 1
    return n * factorial(n - 1)
"""


class TestPlagiarismDetectorUnit(unittest.TestCase):
    """Deterministic unit tests for AST + normalized-token and text similarity detection."""

    def setUp(self) -> None:
        self.detector = PlagiarismDetector(PlagiarismConfig(review_threshold=0.70, high_similarity_threshold=0.85))

    def test_identical_submissions(self) -> None:
        s1 = SubmissionRecord("stu_alice", "hw1", _FACTORIAL_ITER, question_id="q1")
        s2 = SubmissionRecord("stu_bob", "hw1", _FACTORIAL_ITER, question_id="q1")
        report = self.detector.check_submissions([s1, s2])

        self.assertEqual(report.pairs_evaluated, 1)
        self.assertEqual(len(report.flagged_pairs), 1)
        pair = report.flagged_pairs[0]
        self.assertEqual(pair.similarity, 1.0)
        self.assertTrue(pair.flagged)
        self.assertEqual(pair.review_status, ReviewStatus.HIGH_SIMILARITY_REVIEW)
        self.assertEqual(pair.component_scores["token_ngram_jaccard"], 1.0)
        self.assertEqual(pair.component_scores["ast_subtree_jaccard"], 1.0)

    def test_whitespace_differences_only(self) -> None:
        reformatted = (
            "def   factorial( n ):\n\n"
            "    if n < 0:\n"
            '        raise ValueError("negative")\n\n'
            "    result=1\n"
            "    for i in range( 2,n+1 ):\n"
            "        result*=i\n"
            "    return   result\n"
        )
        s1 = SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_2", "hw1", reformatted)
        res = self.detector.compare_pair(s1, s2)

        self.assertEqual(res.similarity, 1.0)
        self.assertTrue(res.flagged)

    def test_comment_and_docstring_differences_only(self) -> None:
        commented = '''\
def factorial(n):
    """Compute n factorial iteratively."""
    # Reject negative numbers
    if n < 0:
        raise ValueError("negative")  # invalid input
    result = 1  # accumulator
    for i in range(2, n + 1):
        result *= i
    return result
'''
        s1 = SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_2", "hw1", commented)
        res = self.detector.compare_pair(s1, s2)

        self.assertEqual(res.similarity, 1.0)
        self.assertTrue(res.flagged)

    def test_renamed_variables_and_function_names(self) -> None:
        renamed = """\
def compute_fact(num):
    if num < 0:
        raise ValueError("negative")
    acc = 1
    for idx in range(2, num + 1):
        acc *= idx
    return acc
"""
        s1 = SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_2", "hw1", renamed)
        res = self.detector.compare_pair(s1, s2)

        self.assertEqual(res.similarity, 1.0)
        self.assertTrue(res.flagged)
        self.assertGreater(len(res.evidence.shared_ast_constructs), 0)

    def test_reordered_independent_statements(self) -> None:
        prog_a = """\
def summarize(items):
    count = len(items)
    first_val = items[0] if items else 0
    total = sum(x * 2 for x in items)
    average = total / count if count else 0
    return (first_val, average)
"""
        prog_b = """\
def summarize(items):
    total = sum(x * 2 for x in items)
    first_val = items[0] if items else 0
    count = len(items)
    average = total / count if count else 0
    return (first_val, average)
"""
        s1 = SubmissionRecord("stu_1", "hw2", prog_a)
        s2 = SubmissionRecord("stu_2", "hw2", prog_b)
        res = self.detector.compare_pair(s1, s2)

        self.assertGreaterEqual(res.component_scores["ast_subtree_jaccard"], 0.70)
        self.assertTrue(res.flagged)

    def test_similar_structure_with_different_logic_not_flagged(self) -> None:
        # Both are simple 1-loop functions, but operators, bounds, conditions, and return differ.
        sum_evens = """\
def process_numbers(values):
    total = 0
    for item in values:
        if item % 2 == 0:
            total += item
    return total
"""
        count_negatives = """\
def analyze_scores(scores):
    matches = 1
    for entry in scores:
        if entry < 0:
            matches *= abs(entry)
    return matches - 1
"""
        s1 = SubmissionRecord("stu_1", "hw1", sum_evens)
        s2 = SubmissionRecord("stu_2", "hw1", count_negatives)
        res = self.detector.compare_pair(s1, s2)

        self.assertLess(res.similarity, self.detector.config.review_threshold)
        self.assertFalse(res.flagged)
        self.assertEqual(res.review_status, ReviewStatus.NO_FLAG)

    def test_different_solutions_to_same_problem_not_flagged(self) -> None:
        s1 = SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_2", "hw1", _FACTORIAL_RECURSIVE)
        res = self.detector.compare_pair(s1, s2)

        self.assertLess(res.similarity, self.detector.config.review_threshold)
        self.assertFalse(res.flagged)

    def test_empty_and_short_boilerplate_submissions(self) -> None:
        s1 = SubmissionRecord("stu_1", "hw1", "   \n\t ")
        s2 = SubmissionRecord("stu_2", "hw1", _FACTORIAL_ITER)
        report = self.detector.check_submissions([s1, s2])

        self.assertEqual(report.pairs_evaluated, 1)
        self.assertEqual(len(report.flagged_pairs), 0)
        self.assertEqual(report.all_pairs[0].review_status, ReviewStatus.INSUFFICIENT_CONTENT)

        # Tiny identical stub below min_code_tokens should not trigger false positive
        stub1 = SubmissionRecord("stu_a", "hw1", "def f(x):\n    pass\n")
        stub2 = SubmissionRecord("stu_b", "hw1", "def f(x):\n    pass\n")
        stub_res = self.detector.compare_pair(stub1, stub2)
        self.assertFalse(stub_res.flagged)
        self.assertEqual(stub_res.review_status, ReviewStatus.INSUFFICIENT_CONTENT)

    def test_malformed_python_syntax_fallback(self) -> None:
        broken_a = "def factorial(n):\n    res = 1\n    for i in range(2, n + 1)\n        res *= i\n    return res\n"
        broken_b = "def fact(x):\n    ans = 1\n    for k in range(2, x + 1)\n        ans *= k\n    return ans\n"
        res = self.detector.compare_pair(
            SubmissionRecord("stu_1", "hw1", broken_a),
            SubmissionRecord("stu_2", "hw1", broken_b),
        )
        self.assertEqual(res.detection_method, "python_normalized_tokens_fallback")
        self.assertGreater(res.similarity, 0.8)
        self.assertTrue(res.flagged)

    def test_invalid_input_types(self) -> None:
        with self.assertRaises(TypeError):
            SubmissionRecord("", "hw1", "print(1)")
        with self.assertRaises(TypeError):
            SubmissionRecord("stu_1", "hw1", 123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SubmissionRecord("stu_1", "hw1", "print(1)", kind="binary")
        with self.assertRaises(TypeError):
            self.detector.check_submissions(["not a submission record"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            PlagiarismConfig(review_threshold=0.9, high_similarity_threshold=0.5)

    def test_single_submission(self) -> None:
        report = self.detector.check_submissions([SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER)])
        self.assertEqual(report.unique_submissions_evaluated, 1)
        self.assertEqual(report.pairs_evaluated, 0)
        self.assertEqual(report.flagged_pairs, ())

    def test_multiple_submissions_and_no_duplicate_pairs(self) -> None:
        s1 = SubmissionRecord("stu_a", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_b", "hw1", _FACTORIAL_ITER)
        s3 = SubmissionRecord("stu_c", "hw1", _FACTORIAL_RECURSIVE)
        report = self.detector.check_submissions([s1, s2, s3])

        self.assertEqual(report.pairs_evaluated, 3)
        self.assertEqual(len(report.flagged_pairs), 1)
        pair_ids = {
            (min(p.student_id_a, p.student_id_b), max(p.student_id_a, p.student_id_b)) for p in report.all_pairs
        }
        self.assertEqual(len(pair_ids), 3)

    def test_submissions_from_different_assignments_not_compared(self) -> None:
        s1 = SubmissionRecord("stu_a", "hw1", _FACTORIAL_ITER, question_id="q1")
        s2 = SubmissionRecord("stu_b", "hw2", _FACTORIAL_ITER, question_id="q1")
        s3 = SubmissionRecord("stu_c", "hw1", _FACTORIAL_ITER, question_id="q2")
        report = self.detector.check_submissions([s1, s2, s3])

        self.assertEqual(report.pairs_evaluated, 0)
        self.assertEqual(report.flagged_pairs, ())

        with self.assertRaises(ValueError):
            self.detector.compare_pair(s1, s2)

    def test_duplicate_student_ids_and_duplicate_input_submissions(self) -> None:
        # stu_a submitted twice (latest replaces earlier); exact duplicate of stu_b also passed
        s_a_old = SubmissionRecord("stu_a", "hw1", _FACTORIAL_RECURSIVE, submission_id="sub1")
        s_a_new = SubmissionRecord("stu_a", "hw1", _FACTORIAL_ITER, submission_id="sub2")
        s_b_1 = SubmissionRecord("stu_b", "hw1", _FACTORIAL_ITER, submission_id="sub3")
        s_b_2 = SubmissionRecord("stu_b", "hw1", _FACTORIAL_ITER, submission_id="sub3")

        report = self.detector.check_submissions([s_a_old, s_a_new, s_b_1, s_b_2])
        self.assertEqual(report.total_submissions_received, 4)
        self.assertEqual(report.unique_submissions_evaluated, 2)
        self.assertEqual(report.duplicate_student_submissions_skipped, 2)
        self.assertEqual(report.pairs_evaluated, 1)
        self.assertEqual(len(report.flagged_pairs), 1)
        self.assertEqual(report.flagged_pairs[0].submission_id_a, "sub2")

        with self.assertRaises(ValueError):
            self.detector.compare_pair(s_a_old, s_a_new)

    def test_threshold_boundary_cases(self) -> None:
        # Exact review_threshold boundary (inclusive) vs just below
        flagged, status_at_review = self.detector._classify_review_status(0.70, False)
        self.assertTrue(flagged)
        self.assertEqual(status_at_review, ReviewStatus.NEEDS_REVIEW)

        flagged_below, status_below = self.detector._classify_review_status(0.6999, False)
        self.assertFalse(flagged_below)
        self.assertEqual(status_below, ReviewStatus.NO_FLAG)

        flagged_high, status_high = self.detector._classify_review_status(0.85, False)
        self.assertTrue(flagged_high)
        self.assertEqual(status_high, ReviewStatus.HIGH_SIMILARITY_REVIEW)

    def test_no_suspicious_pairs(self) -> None:
        builtin_sol = """\
import math
def factorial(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError("invalid")
    return math.factorial(n)
"""
        report = self.detector.check_submissions(
            [
                SubmissionRecord("stu_1", "hw1", _FACTORIAL_ITER),
                SubmissionRecord("stu_2", "hw1", _FACTORIAL_RECURSIVE),
                SubmissionRecord("stu_3", "hw1", builtin_sol),
            ]
        )
        self.assertEqual(report.pairs_evaluated, 3)
        self.assertEqual(report.flagged_pairs, ())

    def test_student_ids_never_appear_in_public_feedback(self) -> None:
        s1 = SubmissionRecord("secret_student_alice", "hw1", _FACTORIAL_ITER)
        s2 = SubmissionRecord("secret_student_bob", "hw1", _FACTORIAL_ITER)
        report = self.detector.check_submissions([s1, s2])

        student_status = build_student_safe_status("secret_student_alice", report)
        grade_payload_student = to_grade_response_plagiarism(
            "secret_student_alice", report, include_match_for_instructor=False
        )

        serialized_status = json.dumps(asdict(student_status))
        serialized_grade = json.dumps(grade_payload_student)

        self.assertTrue(student_status.flagged_for_review)
        self.assertNotIn("secret_student_alice", serialized_status)
        self.assertNotIn("secret_student_bob", serialized_status)
        self.assertNotIn("secret_student_bob", serialized_grade)
        self.assertIsNone(grade_payload_student["match"])
        self.assertTrue(grade_payload_student["flag"])

        # Instructor-enabled adapter includes matched peer ID
        grade_payload_instructor = to_grade_response_plagiarism(
            "secret_student_alice", report, include_match_for_instructor=True
        )
        self.assertEqual(grade_payload_instructor["match"], "secret_student_bob")

    def test_starter_code_exclusion_reduces_boilerplate_false_positives(self) -> None:
        starter = """\
def solve(data):
    if not data:
        return []
    cleaned = [x.strip().lower() for x in data if x]
    # TODO: student implementation
    return cleaned
"""
        sol_a_valid = """\
def solve(data):
    if not data:
        return []
    cleaned = [x.strip().lower() for x in data if x]
    return sorted(set(cleaned))
"""
        sol_b_valid = """\
def solve(data):
    if not data:
        return []
    cleaned = [x.strip().lower() for x in data if x]
    counts = {}
    for w in cleaned:
        counts[w] = counts.get(w, 0) + 1
    return list(counts.items())
"""
        s1 = SubmissionRecord("stu_1", "hw3", sol_a_valid)
        s2 = SubmissionRecord("stu_2", "hw3", sol_b_valid)

        without_starter = self.detector.compare_pair(s1, s2)
        with_starter = self.detector.compare_pair(s1, s2, starter_code=starter)
        self.assertLess(with_starter.similarity, without_starter.similarity)
        self.assertFalse(with_starter.flagged)

    def test_starter_code_shared_template_prevents_false_flag_and_preserves_copied_fix_detection(
        self,
    ) -> None:
        starter = """\
def normalize_records(records, min_len=2, drop_digits=True):
    cleaned = []
    if not records:
        return cleaned
    for entry in records:
        if not isinstance(entry, str):
            continue
        token = entry.strip().lower()
        if not token:
            continue
        if drop_digits and token.isdigit():
            continue
        if len(token) >= min_len:
            cleaned.append(token)
    return cleaned
"""
        student_a_distinct = """\
def normalize_records(records, min_len=2, drop_digits=True):
    cleaned = []
    if not records:
        return cleaned
    for entry in records:
        if not isinstance(entry, str):
            continue
        token = entry.strip().lower()
        if not token:
            continue
        if drop_digits and token.isdigit():
            continue
        if len(token) >= min_len:
            cleaned.append(token)
    return sorted(set(cleaned))
"""
        student_b_distinct = """\
def normalize_records(records, min_len=2, drop_digits=True):
    cleaned = []
    if not records:
        return cleaned
    for entry in records:
        if not isinstance(entry, str):
            continue
        token = entry.strip().lower()
        if not token:
            continue
        if drop_digits and token.isdigit():
            continue
        if len(token) >= min_len:
            cleaned.append(token)
    unique_items = list(dict.fromkeys(cleaned))
    unique_items.sort()
    return unique_items
"""
        s_a = SubmissionRecord("stu_a", "dbg_hw", student_a_distinct, question_id="q_dbg")
        s_b = SubmissionRecord("stu_b", "dbg_hw", student_b_distinct, question_id="q_dbg")

        # Without starter code, shared boilerplate pushes similarity above threshold.
        without_starter = self.detector.compare_pair(s_a, s_b)
        self.assertTrue(without_starter.flagged)

        # With starter code excluded, distinct student solutions are not flagged.
        with_starter = self.detector.compare_pair(s_a, s_b, starter_code=starter)
        self.assertFalse(with_starter.flagged)
        self.assertLess(with_starter.similarity, self.detector.config.review_threshold)

        # Substantially similar student-added code (even with renamed identifiers) is still flagged.
        student_c_copied = """\
def normalize_records(items, min_len=2, drop_digits=True):
    out = []
    if not items:
        return out
    for raw in items:
        if not isinstance(raw, str):
            continue
        tok = raw.strip().lower()
        if not tok:
            continue
        if drop_digits and tok.isdigit():
            continue
        if len(tok) >= min_len:
            out.append(tok)
    deduped = list(dict.fromkeys(out))
    deduped.sort()
    return deduped
"""
        s_c = SubmissionRecord("stu_c", "dbg_hw", student_c_copied, question_id="q_dbg")
        copied_res = self.detector.compare_pair(s_b, s_c, starter_code=starter)
        self.assertTrue(copied_res.flagged)
        self.assertGreaterEqual(copied_res.similarity, self.detector.config.high_similarity_threshold)

    def test_empty_starter_code_and_shorter_student_submissions_handled_safely(self) -> None:
        s1 = SubmissionRecord("stu_1", "hw_empty", _FACTORIAL_ITER)
        s2 = SubmissionRecord("stu_2", "hw_empty", _FACTORIAL_RECURSIVE)

        baseline = self.detector.compare_pair(s1, s2, starter_code=None)
        with_empty = self.detector.compare_pair(s1, s2, starter_code="")
        with_ws = self.detector.compare_pair(s1, s2, starter_code="   \n\t  ")
        self.assertEqual(with_empty.similarity, baseline.similarity)
        self.assertEqual(with_ws.similarity, baseline.similarity)
        self.assertEqual(with_empty.flagged, baseline.flagged)

        long_starter = """\
def analyze_tokens(tokens, threshold=2):
    counts = {}
    if not tokens:
        return []
    for tok in tokens:
        if not isinstance(tok, str):
            continue
        norm = tok.strip().lower()
        if len(norm) >= threshold:
            counts[norm] = counts.get(norm, 0) + 1
    return sorted(counts.items())
"""
        # Student submissions shorter than the starter code (both valid and subset-only).
        short_a = SubmissionRecord(
            "stu_short_a",
            "hw_short",
            "def analyze_tokens(tokens):\n    return [t.lower() for t in tokens if t]\n",
        )
        short_b = SubmissionRecord(
            "stu_short_b",
            "hw_short",
            "def analyze_tokens(tokens):\n    return {t.strip() for t in tokens if len(t) > 1}\n",
        )
        short_res = self.detector.compare_pair(short_a, short_b, starter_code=long_starter)
        self.assertFalse(short_res.flagged)
        self.assertGreaterEqual(short_res.similarity, 0.0)
        self.assertLessEqual(short_res.similarity, 1.0)

        # Identical unmodified starter submissions should not be flagged when starter is excluded.
        unmod_a = SubmissionRecord("stu_u1", "hw_unmod", long_starter)
        unmod_b = SubmissionRecord("stu_u2", "hw_unmod", long_starter)
        unmod_res = self.detector.compare_pair(unmod_a, unmod_b, starter_code=long_starter)
        self.assertEqual(unmod_res.similarity, 0.0)
        self.assertFalse(unmod_res.flagged)

    def test_starter_code_preserves_scope_and_submission_kind_isolation(self) -> None:
        starter = "def helper(x):\n    y = x + 1\n    return y\n"
        code_q1_a = SubmissionRecord("stu_a", "a1", _FACTORIAL_ITER, kind=SubmissionKind.CODE, question_id="q1")
        code_q2_b = SubmissionRecord("stu_b", "a1", _FACTORIAL_ITER, kind=SubmissionKind.CODE, question_id="q2")
        text_q1_a = SubmissionRecord(
            "stu_a",
            "a1",
            "Bias measures underfitting error while variance measures sensitivity to training data.",
            kind=SubmissionKind.TEXT,
            question_id="q1",
        )
        text_q1_b = SubmissionRecord(
            "stu_b",
            "a1",
            "Bias measures underfitting error while variance measures sensitivity to training data.",
            kind=SubmissionKind.TEXT,
            question_id="q1",
        )
        report = self.detector.check_submissions(
            [code_q1_a, code_q2_b, text_q1_a, text_q1_b],
            starter_code=starter,
        )
        # Only the TEXT pair in q1 is compared; CODE submissions in q1 vs q2 are isolated.
        self.assertEqual(report.pairs_evaluated, 1)
        self.assertEqual(len(report.flagged_pairs), 1)
        self.assertEqual(report.flagged_pairs[0].kind, SubmissionKind.TEXT)

    def test_text_submission_similarity(self) -> None:
        t1 = SubmissionRecord(
            "stu_1",
            "quiz1",
            (
                "Bias is the systematic error from overly simple model assumptions "
                "while variance measures sensitivity to training data fluctuations."
            ),
            kind=SubmissionKind.TEXT,
        )
        t2 = SubmissionRecord(
            "stu_2",
            "quiz1",
            (
                "Bias is the systematic error from overly simple model assumptions, "
                "whereas variance measures sensitivity to training data fluctuations."
            ),
            kind=SubmissionKind.TEXT,
        )
        t3 = SubmissionRecord(
            "stu_3",
            "quiz1",
            (
                "Gradient descent updates model parameters iteratively "
                "in the opposite direction of the loss function gradient."
            ),
            kind=SubmissionKind.TEXT,
        )
        report = self.detector.check_submissions([t1, t2, t3])
        self.assertEqual(report.pairs_evaluated, 3)
        self.assertEqual(len(report.flagged_pairs), 1)
        self.assertEqual(
            {report.flagged_pairs[0].student_id_a, report.flagged_pairs[0].student_id_b},
            {"stu_1", "stu_2"},
        )

    def test_targeted_peer_check_equivalent_to_full_batch_for_code_and_text(self) -> None:
        starter = "def factorial(n):\n    if n < 0:\n        raise ValueError('negative')\n"
        code_subs = [
            SubmissionRecord("stu_a", "hw1", _FACTORIAL_ITER, kind=SubmissionKind.CODE, question_id="q1"),
            SubmissionRecord("stu_b", "hw1", _FACTORIAL_RECURSIVE, kind=SubmissionKind.CODE, question_id="q1"),
            SubmissionRecord(
                "stu_c",
                "hw1",
                _FACTORIAL_ITER.replace("result", "acc").replace("i", "k"),
                kind=SubmissionKind.CODE,
                question_id="q1",
            ),
            SubmissionRecord("stu_d", "hw1", "x = 1", kind=SubmissionKind.CODE, question_id="q1"),
            # Unrelated question must be ignored
            SubmissionRecord("stu_other", "hw1", _FACTORIAL_ITER, kind=SubmissionKind.CODE, question_id="q2"),
        ]

        full_report = self.detector.check_submissions(code_subs, starter_code=starter)
        for target in code_subs[:4]:
            peers = [s for s in code_subs if s is not target]
            targeted_report = self.detector.check_submission_against_peers(target, peers, starter_code=starter)
            self.assertEqual(
                to_grade_response_plagiarism(target.student_id, targeted_report, include_match_for_instructor=True),
                to_grade_response_plagiarism(target.student_id, full_report, include_match_for_instructor=True),
            )
            self.assertEqual(
                build_student_safe_status(target.student_id, targeted_report),
                build_student_safe_status(target.student_id, full_report),
            )
            expected_pairs = tuple(
                p for p in full_report.all_pairs if target.student_id in (p.student_id_a, p.student_id_b)
            )
            self.assertEqual(targeted_report.all_pairs, expected_pairs)

        # Text equivalence
        text_subs = [
            SubmissionRecord(
                "stu_1",
                "q_txt",
                "Bias is systematic underfitting error and variance is sensitivity to training samples.",
                kind=SubmissionKind.TEXT,
                question_id="t1",
            ),
            SubmissionRecord(
                "stu_2",
                "q_txt",
                "Bias is systematic underfitting error while variance is sensitivity to training samples.",
                kind=SubmissionKind.TEXT,
                question_id="t1",
            ),
            SubmissionRecord(
                "stu_3",
                "q_txt",
                "Stochastic gradient descent updates neural network weights using mini-batch gradients.",
                kind=SubmissionKind.TEXT,
                question_id="t1",
            ),
        ]
        full_text = self.detector.check_submissions(text_subs)
        for target in text_subs:
            peers = [s for s in text_subs if s is not target]
            targeted_text = self.detector.check_submission_against_peers(target, peers)
            self.assertEqual(
                to_grade_response_plagiarism(target.student_id, targeted_text, include_match_for_instructor=True),
                to_grade_response_plagiarism(target.student_id, full_text, include_match_for_instructor=True),
            )

    def test_feature_cache_is_bounded_and_thread_safe(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        detector = PlagiarismDetector(PlagiarismConfig(feature_cache_size=8))
        subs = [
            SubmissionRecord(
                f"stu_{i}",
                "hw_cache",
                (
                    f"def fn_{i}(x):\n"
                    f"    total = {i}\n"
                    "    for k in range(x):\n"
                    f"        total += k * {i + 1}\n"
                    "    return total\n"
                ),
                kind=SubmissionKind.CODE,
                question_id="q1",
            )
            for i in range(20)
        ]

        def _run_one(idx: int) -> float:
            rep = detector.check_submission_against_peers(subs[idx], subs)
            return float(to_grade_response_plagiarism(subs[idx].student_id, rep)["similarity"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            sims = list(pool.map(_run_one, range(20)))

        self.assertEqual(len(sims), 20)
        self.assertLessEqual(len(detector._feature_cache), 8)

    def test_indexed_submission_repository_save_delete_rollback_consistency(self) -> None:
        from submission_repository import InMemorySubmissionRepository, make_stored_submission

        repo = InMemorySubmissionRepository()
        s1 = make_stored_submission("stu_1", "scope_a", SubmissionKind.CODE, "x = 1")
        s2 = make_stored_submission("stu_2", "scope_a", SubmissionKind.CODE, "x = 2")
        s3 = make_stored_submission("stu_1", "scope_b", SubmissionKind.TEXT, "hello")
        repo.save_many([s1, s2, s3])

        self.assertEqual(len(repo.list_by_scope("scope_a", SubmissionKind.CODE)), 2)
        self.assertEqual(len(repo.list_by_scope("scope_b", SubmissionKind.TEXT)), 1)
        self.assertEqual(len(repo.list_by_scope("scope_a", SubmissionKind.TEXT)), 0)

        repo.delete("scope_a", SubmissionKind.CODE, "stu_1")
        remaining = repo.list_by_scope("scope_a", SubmissionKind.CODE)
        self.assertEqual([r.student_id for r in remaining], ["stu_2"])
        self.assertEqual(repo.count(), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
