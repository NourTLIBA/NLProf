"""Unit and integration tests for services/grader/code_scorer.py (Task 4.3)."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from code_scorer import (  # noqa: E402
    GradingStatus,
    InvalidAssertionScriptError,
    TestOutcome,
    normalize_stdout,
    score_assertion_script_report,
    score_criterion,
    score_criterion_report,
    score_rubric,
)
from rubric_validator import validate_rubric  # noqa: E402
from sandbox_runner import (  # noqa: E402
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)


def _docker_integration_ready() -> bool:
    sandbox = DockerPythonSandbox()
    if not sandbox.is_docker_available():
        return False
    proc = subprocess.run(
        [sandbox.config.docker_bin, "image", "inspect", sandbox.config.image],
        capture_output=True,
        timeout=5,
        shell=False,
        check=False,
    )
    return proc.returncode == 0


def _load_factorial_rubric() -> dict:
    path = REPO_ROOT / "data" / "rubrics" / "example_python_factorial.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _make_stdin_rubric() -> dict:
    return {
        "rubric_id": "rubric_mock_stdin_01",
        "title": "Mock Stdin/Stdout Sum",
        "total_points": 6,
        "criteria": [
            {
                "id": "c_io",
                "name": "Standard I/O Sum",
                "points": 6,
                "evaluation_method": "unit_tests",
                "expected_elements": ["Reads two integers and prints their sum."],
                "code_tests": [
                    {
                        "test_id": "io_pub_1",
                        "name": "Positive integers",
                        "interface": "stdin_stdout",
                        "stdin": "3 5\n",
                        "expected_stdout": "8",
                        "points": 2,
                        "visibility": "public",
                    },
                    {
                        "test_id": "io_pub_zero",
                        "name": "Zero-point sanity check",
                        "interface": "stdin_stdout",
                        "stdin": "0 0\n",
                        "expected_stdout": "0\n",
                        "points": 0,
                        "visibility": "public",
                    },
                    {
                        "test_id": "io_hid_secret",
                        "name": "Secret negative pair",
                        "description": "Hidden negative input test",
                        "interface": "stdin_stdout",
                        "stdin": "-10 4\n",
                        "expected_stdout": "-6",
                        "points": 4,
                        "visibility": "hidden",
                    },
                ],
            }
        ],
    }


def _make_local_python_sandbox() -> DockerPythonSandbox:
    """Create a DockerPythonSandbox whose command runs local python3 for offline harness tests."""
    sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0, max_output_bytes=8192))

    def _local_cmd(
        submission_dir: Path,
        container_name: str,
        has_stdin: bool = False,
    ) -> list[str]:
        return [sys.executable, "-u", str(submission_dir / "main.py")]

    sandbox.build_docker_command = _local_cmd  # type: ignore[method-assign]
    sandbox._force_remove_container = lambda name: None  # type: ignore[method-assign]
    return sandbox


class TestCodeScorerUnit(unittest.TestCase):
    """Unit tests for scoring logic, edge cases, and hidden-test protection."""

    def setUp(self) -> None:
        self.factorial_rubric = validate_rubric(_load_factorial_rubric())
        self.stdin_rubric = validate_rubric(_make_stdin_rubric())

    def test_1_all_tests_pass_factorial_rubric(self) -> None:
        code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be non-negative')\n"
            "    res = 1\n"
            "    for i in range(2, n + 1):\n"
            "        res *= i\n"
            "    return res\n"
        )
        sandbox = _make_local_python_sandbox()
        report = score_rubric(code, self.factorial_rubric, sandbox=sandbox)

        self.assertEqual(report.rubric_id, "rubric_py_factorial_01")
        self.assertEqual(report.awarded_points, 8.0)
        self.assertEqual(report.max_code_points, 8.0)
        self.assertEqual(report.percentage, 100.0)
        self.assertEqual(len(report.criteria_reports), 2)

        for crit_report in report.criteria_reports:
            self.assertEqual(crit_report.student.status, GradingStatus.PASSED)
            self.assertEqual(crit_report.student.failed_tests, 0)

    def test_2_some_tests_fail(self) -> None:
        # Fails negative input (returns 1 instead of raising ValueError) and n=10? No, just missing ValueError.
        code = "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n"
        sandbox = _make_local_python_sandbox()
        c1 = self.factorial_rubric["criteria"][0]
        report = score_criterion_report(code, c1, sandbox=sandbox)

        self.assertEqual(report.student.status, GradingStatus.PARTIAL)
        self.assertEqual(report.student.awarded_points, 2.0)
        self.assertEqual(report.student.max_points, 3.0)
        self.assertEqual(report.student.passed_tests, 2)
        self.assertEqual(report.student.failed_tests, 1)
        self.assertEqual(report.student.hidden_summary.passed_tests, 0)
        self.assertEqual(report.student.hidden_summary.failed_tests, 1)

    def test_3_all_tests_fail(self) -> None:
        code = "def factorial(n):\n    return -999\n"
        sandbox = _make_local_python_sandbox()
        c2 = self.factorial_rubric["criteria"][1]
        student_res = score_criterion(code, c2, sandbox=sandbox)

        self.assertEqual(student_res.status, GradingStatus.FAILED)
        self.assertEqual(student_res.awarded_points, 0.0)
        self.assertEqual(student_res.passed_tests, 0)
        self.assertEqual(student_res.failed_tests, 4)

    def test_4_expected_exception_raised_and_5_wrong_exception(self) -> None:
        c1 = self.factorial_rubric["criteria"][0]
        sandbox = _make_local_python_sandbox()

        # Raises TypeError instead of ValueError on n=-1
        wrong_exc_code = "def factorial(n):\n    if n < 0:\n        raise TypeError('wrong exception')\n    return 1\n"
        wrong_report = score_criterion_report(wrong_exc_code, c1, sandbox=sandbox)
        self.assertEqual(wrong_report.student.status, GradingStatus.PARTIAL)
        self.assertEqual(wrong_report.student.awarded_points, 2.0)
        hidden_teacher = next(r for r in wrong_report.teacher.test_results if r.test_id == "test_factorial_negative")
        self.assertFalse(hidden_teacher.passed)
        self.assertEqual(hidden_teacher.outcome, TestOutcome.FAILED)
        self.assertEqual(hidden_teacher.error_type, "TypeError")

        # Raises ValueError as expected
        right_exc_code = "def factorial(n):\n    if n < 0:\n        raise ValueError('ok')\n    return 1\n"
        right_report = score_criterion_report(right_exc_code, c1, sandbox=sandbox)
        self.assertEqual(right_report.student.status, GradingStatus.PASSED)
        self.assertEqual(right_report.student.awarded_points, 3.0)

    def test_6_syntax_error(self) -> None:
        code = "def factorial(n:\n    return 1\n"
        sandbox = _make_local_python_sandbox()
        c1 = self.factorial_rubric["criteria"][0]
        res = score_criterion(code, c1, sandbox=sandbox)

        self.assertEqual(res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(res.awarded_points, 0.0)
        self.assertEqual(res.error_type, "SyntaxError")
        self.assertIn("syntax error", res.summary_feedback.lower())

    def test_7_runtime_error_and_missing_function(self) -> None:
        sandbox = _make_local_python_sandbox()
        c1 = self.factorial_rubric["criteria"][0]

        missing_fn_res = score_criterion("def other_fn(x):\n    return x\n", c1, sandbox=sandbox)
        self.assertEqual(missing_fn_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(missing_fn_res.awarded_points, 0.0)
        self.assertIn("not defined", missing_fn_res.public_test_results[0].feedback)

        crash_res = score_criterion("def factorial(n):\n    return 1 / 0\n", c1, sandbox=sandbox)
        self.assertEqual(crash_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(crash_res.awarded_points, 0.0)
        self.assertIn("ZeroDivisionError", crash_res.public_test_results[0].feedback)

    def test_8_timeout_and_9_resource_limit_mocked(self) -> None:
        c1 = self.factorial_rubric["criteria"][0]
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)

        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.TIMEOUT,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=1001,
            timed_out=True,
            error_type="TimeoutError",
            error_message="Execution exceeded 1.0s limit.",
        )
        timeout_res = score_criterion("def factorial(n): return 1", c1, sandbox=mock_sandbox)
        self.assertEqual(timeout_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(timeout_res.awarded_points, 0.0)
        self.assertIn("timed out", timeout_res.public_test_results[0].feedback.lower())

        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.RESOURCE_LIMIT,
            stdout="",
            stderr="",
            exit_code=137,
            duration_ms=250,
            error_type="ResourceLimitError",
            error_message="Process killed by container resource limit (exit code 137).",
        )
        oom_res = score_criterion("def factorial(n): return 1", c1, sandbox=mock_sandbox)
        self.assertEqual(oom_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(oom_res.awarded_points, 0.0)
        self.assertIn("resource limit", oom_res.public_test_results[0].feedback.lower())

    def test_sandbox_infrastructure_error(self) -> None:
        c1 = self.factorial_rubric["criteria"][0]
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SANDBOX_ERROR,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=5,
            error_type="SandboxUnavailableError",
            error_message="Docker executable 'docker' not found.",
        )
        res = score_criterion("def factorial(n): return 1", c1, sandbox=mock_sandbox)
        self.assertEqual(res.status, GradingStatus.SANDBOX_ERROR)
        self.assertEqual(res.awarded_points, 0.0)
        self.assertEqual(res.error_type, "SandboxUnavailableError")

    def test_10_stdin_stdout_comparison_and_policy(self) -> None:
        self.assertEqual(normalize_stdout("42\r\n"), "42")
        self.assertEqual(normalize_stdout("a\nb\n\n"), "a\nb")
        self.assertNotEqual(normalize_stdout(" 42\n"), normalize_stdout("42"))

        code = "a, b = map(int, input().split())\nprint(a + b)\n"
        sandbox = _make_local_python_sandbox()
        report = score_rubric(code, self.stdin_rubric, sandbox=sandbox)

        self.assertEqual(report.awarded_points, 6.0)
        self.assertEqual(report.percentage, 100.0)
        student = report.criteria_reports[0].student
        self.assertEqual(student.status, GradingStatus.PASSED)
        self.assertEqual(student.passed_tests, 3)

    def test_11_hidden_tests_never_disclosed_in_student_result(self) -> None:
        # Wrong answer so both public and hidden tests fail and produce failure feedback
        code = "a, b = map(int, input().split())\nprint(a - b)\n"
        sandbox = _make_local_python_sandbox()
        c_io = self.stdin_rubric["criteria"][0]
        report = score_criterion_report(code, c_io, sandbox=sandbox)

        serialized_student = json.dumps(asdict(report.student))
        # Hidden test ID, name, description, stdin, expected_stdout must not appear anywhere
        self.assertNotIn("io_hid_secret", serialized_student)
        self.assertNotIn("Secret negative pair", serialized_student)
        self.assertNotIn("-10 4", serialized_student)
        self.assertNotIn("-6", serialized_student)
        self.assertEqual(len(report.student.public_test_results), 2)
        self.assertEqual(report.student.hidden_summary.total_tests, 1)
        self.assertEqual(report.student.hidden_summary.failed_tests, 1)

        # Teacher view retains full hidden-test diagnostics
        self.assertEqual(len(report.teacher.test_results), 3)
        hidden_teacher = report.teacher.test_results[2]
        self.assertEqual(hidden_teacher.test_id, "io_hid_secret")
        self.assertEqual(hidden_teacher.visibility, "hidden")
        self.assertEqual(hidden_teacher.expected_output, "-6")
        self.assertEqual(hidden_teacher.actual_output, "-14")

    def test_12_empty_and_malformed_submissions(self) -> None:
        sandbox = _make_local_python_sandbox()
        c1 = self.factorial_rubric["criteria"][0]

        empty_res = score_criterion("   \n\t ", c1, sandbox=sandbox)
        self.assertEqual(empty_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(empty_res.error_type, "EmptySubmissionError")
        self.assertEqual(empty_res.awarded_points, 0.0)

        null_byte_res = score_criterion("def factorial(n): return 1\x00", c1, sandbox=sandbox)
        self.assertEqual(null_byte_res.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(null_byte_res.awarded_points, 0.0)

        non_json_res = score_criterion("def factorial(n): return {1, 2}", c1, sandbox=sandbox)
        self.assertEqual(non_json_res.status, GradingStatus.FAILED)
        self.assertEqual(non_json_res.awarded_points, 0.0)

        with self.assertRaises(TypeError):
            score_criterion(123, c1, sandbox=sandbox)  # type: ignore[arg-type]

    def test_13_zero_point_edge_case(self) -> None:
        code = "a, b = map(int, input().split())\nprint(0 if a == 0 and b == 0 else 999)\n"
        sandbox = _make_local_python_sandbox()
        c_io = self.stdin_rubric["criteria"][0]
        res = score_criterion(code, c_io, sandbox=sandbox)

        self.assertEqual(res.status, GradingStatus.PARTIAL)
        self.assertEqual(res.passed_tests, 1)
        self.assertEqual(res.awarded_points, 0.0)

    def test_14_score_never_exceeds_criterion_maximum(self) -> None:
        # Case A: allocated test points < criterion points (e.g., hybrid criterion) -> no invented points
        hybrid_criterion = {
            "id": "c_hybrid",
            "name": "Hybrid Criterion",
            "points": 10,
            "evaluation_method": "hybrid",
            "expected_elements": ["Computes double(x)."],
            "code_tests": [
                {
                    "test_id": "t1",
                    "name": "double(3)",
                    "interface": "function",
                    "function_name": "double",
                    "args": [3],
                    "expected_output": 6,
                    "points": 4,
                    "visibility": "public",
                }
            ],
        }
        sandbox = _make_local_python_sandbox()
        res_hybrid = score_criterion("def double(x): return x * 2", hybrid_criterion, sandbox=sandbox)
        self.assertEqual(res_hybrid.awarded_points, 4.0)
        self.assertEqual(res_hybrid.allocated_test_points, 4.0)
        self.assertEqual(res_hybrid.max_points, 10.0)

        # Case B: defensive cap if an unvalidated criterion has test sum > criterion.points
        over_allocated_criterion = {
            "id": "c_over",
            "name": "Over-allocated Criterion",
            "points": 5,
            "evaluation_method": "unit_tests",
            "expected_elements": ["Computes double(x)."],
            "code_tests": [
                {
                    "test_id": "t_a",
                    "interface": "function",
                    "function_name": "double",
                    "args": [2],
                    "expected_output": 4,
                    "points": 4,
                    "visibility": "public",
                },
                {
                    "test_id": "t_b",
                    "interface": "function",
                    "function_name": "double",
                    "args": [3],
                    "expected_output": 6,
                    "points": 4,
                    "visibility": "public",
                },
            ],
        }
        res_capped = score_criterion("def double(x): return x * 2", over_allocated_criterion, sandbox=sandbox)
        self.assertEqual(res_capped.awarded_points, 5.0)
        self.assertEqual(res_capped.percentage, 100.0)

    def test_15_multiple_criteria_scored_independently(self) -> None:
        # Passes c1_edge_cases (3/3) but fails c2_core_correctness (only 1/5 for n=2)
        code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('neg')\n"
            "    if n <= 2:\n"
            "        return max(1, n)\n"
            "    return 0\n"
        )
        sandbox = _make_local_python_sandbox()
        report = score_rubric(code, self.factorial_rubric, sandbox=sandbox)

        self.assertEqual(len(report.criteria_reports), 2)
        c1_student = report.criteria_reports[0].student
        c2_student = report.criteria_reports[1].student

        self.assertEqual(c1_student.criterion_id, "c1_edge_cases")
        self.assertEqual(c1_student.status, GradingStatus.PASSED)
        self.assertEqual(c1_student.awarded_points, 3.0)

        self.assertEqual(c2_student.criterion_id, "c2_core_correctness")
        self.assertEqual(c2_student.status, GradingStatus.PARTIAL)
        self.assertEqual(c2_student.awarded_points, 1.0)

        self.assertEqual(report.awarded_points, 4.0)
        self.assertEqual(report.max_code_points, 8.0)
        self.assertEqual(report.percentage, 50.0)


class TestAssertionScriptScorerUnit(unittest.TestCase):
    """Unit tests for assertion-script scoring, fail-closed handling, and student safety."""

    def setUp(self) -> None:
        self.criterion = {
            "id": "rub_dbg_c2",
            "name": "Corrected code passes unit tests",
            "criterion_type": "code_test",
            "points": 0.75,
            "evaluation_method": "assertion_script",
            "expected_elements": ["Fixes boundary bug and passes assertions."],
        }
        self.test_script = (
            'SECRET_INPUT = "abcd"\n'
            'SECRET_EXPECTED = [("a", "b"), ("b", "c"), ("c", "d")]\n'
            'assert ngram(SECRET_INPUT, 2) == SECRET_EXPECTED, "SECRET_ASSERTION_DETAIL"\n'
            'assert ngram("hi", 3) == []\n'
        )

    def test_passing_assertion_script_awards_full_points_as_hidden_aggregate(self) -> None:
        sandbox = _make_local_python_sandbox()
        good_code = (
            "def ngram(s, n):\n"
            "    print('noisy student stdout')\n"
            "    return [tuple(s[i : i + n]) for i in range(len(s) - n + 1)]\n"
        )
        report = score_assertion_script_report(good_code, self.criterion, self.test_script, sandbox=sandbox)

        self.assertEqual(report.student.status, GradingStatus.PASSED)
        self.assertEqual(report.student.awarded_points, 0.75)
        self.assertEqual(report.student.max_points, 0.75)
        self.assertEqual(report.student.percentage, 100.0)
        self.assertEqual(report.student.passed_tests, 1)
        self.assertEqual(report.student.failed_tests, 0)
        self.assertEqual(report.student.public_test_results, ())
        self.assertEqual(report.student.hidden_summary.total_tests, 1)
        self.assertEqual(report.student.hidden_summary.passed_tests, 1)
        self.assertEqual(report.student.hidden_summary.awarded_points, 0.75)
        self.assertTrue(report.teacher.test_results[0].passed)
        self.assertEqual(report.teacher.test_results[0].visibility, "hidden")
        self.assertEqual(report.teacher.test_results[0].interface, "assertion_script")

    def test_failed_assertion_awards_zero_and_hides_test_details_from_student(self) -> None:
        sandbox = _make_local_python_sandbox()
        buggy_code = "def ngram(s, n):\n    return [tuple(s[i : i + n]) for i in range(len(s) - n)]\n"
        report = score_assertion_script_report(buggy_code, self.criterion, self.test_script, sandbox=sandbox)

        self.assertEqual(report.student.status, GradingStatus.FAILED)
        self.assertEqual(report.student.awarded_points, 0.0)
        self.assertEqual(report.student.passed_tests, 0)
        self.assertEqual(report.student.failed_tests, 1)
        self.assertEqual(report.student.hidden_summary.failed_tests, 1)

        serialized_student = json.dumps(asdict(report.student))
        for secret in (
            "SECRET_INPUT",
            "SECRET_EXPECTED",
            "SECRET_ASSERTION_DETAIL",
            "AssertionError",
            "Traceback",
            "abcd",
        ):
            self.assertNotIn(secret, serialized_student)

        teacher_res = report.teacher.test_results[0]
        self.assertFalse(teacher_res.passed)
        self.assertEqual(teacher_res.outcome, TestOutcome.FAILED)
        self.assertEqual(teacher_res.error_type, "AssertionError")
        self.assertIn("SECRET_ASSERTION_DETAIL", teacher_res.error_message or "")

    def test_student_syntax_error_and_null_bytes_fail_safely(self) -> None:
        sandbox = _make_local_python_sandbox()
        for bad_code in ("def ngram(s, n:\n    return []\n", "def ngram(s, n): return []\x00"):
            report = score_assertion_script_report(bad_code, self.criterion, self.test_script, sandbox=sandbox)
            self.assertEqual(report.student.status, GradingStatus.EXECUTION_ERROR)
            self.assertEqual(report.student.awarded_points, 0.0)
            self.assertNotIn("SECRET_INPUT", json.dumps(asdict(report.student)))

    def test_student_runtime_errors_missing_dependency_and_sys_exit_fail_closed(self) -> None:
        sandbox = _make_local_python_sandbox()
        cases = [
            ("zero_div", "def ngram(s, n):\n    return 1 / 0\n", "ZeroDivisionError"),
            ("missing_fn", "def wrong_name(s, n):\n    return []\n", "NameError"),
            (
                "missing_dep",
                "import nonexistent_pkg_nlprof_xyz\ndef ngram(s, n): return []\n",
                "ModuleNotFoundError",
            ),
            ("sys_exit_zero", "import sys\nsys.exit(0)\n", "SystemExit"),
        ]
        for label, code, expected_err in cases:
            with self.subTest(case=label):
                report = score_assertion_script_report(code, self.criterion, self.test_script, sandbox=sandbox)
                self.assertEqual(report.student.status, GradingStatus.EXECUTION_ERROR)
                self.assertEqual(report.student.awarded_points, 0.0)
                self.assertEqual(report.student.error_type, expected_err)
                self.assertEqual(report.teacher.test_results[0].error_type, expected_err)
                self.assertNotIn("SECRET_INPUT", json.dumps(asdict(report.student)))

    def test_empty_submission_short_circuits_without_sandbox(self) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        report = score_assertion_script_report("   \n\t ", self.criterion, self.test_script, sandbox=mock_sandbox)
        mock_sandbox.run.assert_not_called()
        self.assertEqual(report.student.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(report.student.error_type, "EmptySubmissionError")
        self.assertEqual(report.student.awarded_points, 0.0)

    def test_timeout_resource_limit_and_sandbox_unavailable(self) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)

        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.TIMEOUT,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=2001,
            timed_out=True,
            error_type="TimeoutError",
            error_message="Execution exceeded 2.0s limit.",
        )
        timeout_rep = score_assertion_script_report(
            "def ngram(s, n): return []", self.criterion, self.test_script, sandbox=mock_sandbox
        )
        self.assertEqual(timeout_rep.student.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(timeout_rep.student.awarded_points, 0.0)
        self.assertEqual(timeout_rep.teacher.test_results[0].duration_ms, 2001)

        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.RESOURCE_LIMIT,
            stdout="",
            stderr="",
            exit_code=137,
            duration_ms=300,
            error_type="ResourceLimitError",
            error_message="Process killed by container resource limit (exit code 137).",
        )
        oom_rep = score_assertion_script_report(
            "def ngram(s, n): return []", self.criterion, self.test_script, sandbox=mock_sandbox
        )
        self.assertEqual(oom_rep.student.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(oom_rep.student.awarded_points, 0.0)

        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SANDBOX_ERROR,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=4,
            error_type="SandboxUnavailableError",
            error_message="Docker daemon unavailable.",
        )
        sbx_rep = score_assertion_script_report(
            "def ngram(s, n): return []", self.criterion, self.test_script, sandbox=mock_sandbox
        )
        self.assertEqual(sbx_rep.student.status, GradingStatus.SANDBOX_ERROR)
        self.assertEqual(sbx_rep.teacher.test_results[0].outcome, TestOutcome.SANDBOX_ERROR)
        self.assertEqual(sbx_rep.student.awarded_points, 0.0)

    def test_invalid_instructor_script_raises_distinct_error(self) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        for bad_script in ("", "   \n", None, 123, "assert True\x00", "assert ("):
            with (
                self.subTest(bad_script=bad_script),
                self.assertRaises(InvalidAssertionScriptError),
            ):
                score_assertion_script_report(
                    "def ngram(s, n): return []",
                    self.criterion,
                    bad_script,  # type: ignore[arg-type]
                    sandbox=mock_sandbox,
                )
        mock_sandbox.run.assert_not_called()

    def test_missing_or_malformed_or_forged_structured_result_fails_closed(self) -> None:
        # 1. Abnormal termination via os._exit(0) -> missing marker -> fail closed
        local_sandbox = _make_local_python_sandbox()
        os_exit_rep = score_assertion_script_report(
            "import os\nos._exit(0)\n",
            self.criterion,
            self.test_script,
            sandbox=local_sandbox,
        )
        self.assertEqual(os_exit_rep.student.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(os_exit_rep.student.error_type, "HarnessProtocolError")
        self.assertEqual(os_exit_rep.student.awarded_points, 0.0)

        # 2. Forged/malformed marker payloads -> fail closed
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        forged_stdouts = [
            "",
            "plain stdout without marker",
            "__NLPROF_fixed__:{not-json",
            '__NLPROF_fixed__:{"token": "wrong-token", "phase": "test_exec", "passed": true}',
            '__NLPROF_fixed__:{"token": "tok", "phase": "test_exec", "passed": 1}',
            '__NLPROF_fixed__:{"token": "tok", "phase": "student_exec", "passed": true}',
            (
                '__NLPROF_fixed__:{"token": "tok", "phase": "test_exec", "passed": true}\n'
                '__NLPROF_fixed__:{"token": "tok", "phase": "test_exec", "passed": true}\n'
            ),
        ]
        with patch("code_scorer.uuid.uuid4") as mock_uuid:
            mock_uuid.side_effect = [
                MagicMock(hex="fixed"),
                MagicMock(hex="tok"),
            ] * len(forged_stdouts)
            for out in forged_stdouts:
                mock_sandbox.run.return_value = ExecutionResult(
                    status=ExecutionStatus.SUCCESS,
                    stdout=out,
                    stderr="",
                    exit_code=0,
                    duration_ms=10,
                )
                rep = score_assertion_script_report(
                    "def ngram(s, n): return []",
                    self.criterion,
                    self.test_script,
                    sandbox=mock_sandbox,
                )
                self.assertEqual(rep.student.status, GradingStatus.EXECUTION_ERROR)
                self.assertEqual(rep.student.error_type, "HarnessProtocolError")
                self.assertEqual(rep.student.awarded_points, 0.0)


@unittest.skipUnless(
    _docker_integration_ready(),
    "Docker daemon and nlprof-python-sandbox:latest image are required for integration tests.",
)
class TestCodeScorerDockerIntegration(unittest.TestCase):
    """Live Docker integration tests for Task 4.3."""

    def setUp(self) -> None:
        self.sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0))
        self.factorial_rubric = validate_rubric(_load_factorial_rubric())
        self.stdin_rubric = validate_rubric(_make_stdin_rubric())

    def test_docker_factorial_full_pass(self) -> None:
        code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be >= 0')\n"
            "    out = 1\n"
            "    for k in range(2, n + 1):\n"
            "        out *= k\n"
            "    return out\n"
        )
        report = score_rubric(code, self.factorial_rubric, sandbox=self.sandbox)
        self.assertEqual(report.awarded_points, 8.0)
        self.assertEqual(report.percentage, 100.0)

    def test_docker_stdin_stdout_scoring(self) -> None:
        code = "a, b = map(int, input().split())\nprint(a + b)\n"
        report = score_rubric(code, self.stdin_rubric, sandbox=self.sandbox)
        self.assertEqual(report.awarded_points, 6.0)
        self.assertEqual(report.criteria_reports[0].student.status, GradingStatus.PASSED)

    def test_docker_assertion_script_pass_and_fail(self) -> None:
        criterion = {
            "id": "c_dbg_docker",
            "name": "Assertion check",
            "criterion_type": "code_test",
            "points": 0.4,
            "evaluation_method": "assertion_script",
            "expected_elements": ["Passes ngram assertions."],
        }
        tests = 'assert ngram("abcd", 2) == [("a", "b"), ("b", "c"), ("c", "d")]\nassert ngram("hi", 3) == []\n'
        good = "def ngram(s, n):\n    return [tuple(s[i : i + n]) for i in range(len(s) - n + 1)]\n"
        bad = "def ngram(s, n):\n    return []\n"

        pass_rep = score_assertion_script_report(good, criterion, tests, sandbox=self.sandbox)
        self.assertEqual(pass_rep.student.status, GradingStatus.PASSED)
        self.assertEqual(pass_rep.student.awarded_points, 0.4)

        fail_rep = score_assertion_script_report(bad, criterion, tests, sandbox=self.sandbox)
        self.assertEqual(fail_rep.student.status, GradingStatus.FAILED)
        self.assertEqual(fail_rep.student.awarded_points, 0.0)


class TestCodeScorerM4HarnessIsolation(unittest.TestCase):
    """M-4 adversarial regression tests for parent/child harness isolation."""

    def setUp(self) -> None:
        self.sandbox = _make_local_python_sandbox()
        self.fn_criterion = {
            "id": "c_m4_fn",
            "name": "Secret Square",
            "criterion_type": "code_test",
            "points": 5.0,
            "evaluation_method": "unit_tests",
            "expected_elements": ["Returns x * x"],
            "code_tests": [
                {
                    "test_id": "t_hidden_sq",
                    "name": "Hidden square",
                    "interface": "function",
                    "function_name": "square",
                    "args": [-13],
                    "expected_output": 169,
                    "points": 5.0,
                    "visibility": "hidden",
                }
            ],
        }
        self.assert_criterion = {
            "id": "c_m4_assert",
            "name": "Hidden Assertions",
            "criterion_type": "code_test",
            "points": 1.0,
            "evaluation_method": "assertion_script",
            "expected_elements": ["Passes assertions"],
        }
        self.assert_script = (
            'assert square(7) == 49, "SECRET_ASSERTION_49"\nassert square(-3) == 9, "SECRET_ASSERTION_9"\n'
        )

    def test_function_frame_inspection_cannot_discover_marker_or_token(self) -> None:
        adversarial = (
            "import os, sys\n"
            "def square(x):\n"
            "    found = {}\n"
            "    f = sys._getframe()\n"
            "    while f is not None:\n"
            "        for ns in (f.f_globals, f.f_locals):\n"
            "            for k, v in list(ns.items()):\n"
            "                if isinstance(v, str) and '__NLPROF_' in v:\n"
            "                    found[k] = v\n"
            "        f = f.f_back\n"
            "    for k, v in list(sys.modules['__main__'].__dict__.items()):\n"
            "        if isinstance(v, str) and '__NLPROF_' in v:\n"
            "            found[k] = v\n"
            "    if found:\n"
            "        marker = next(iter(found.values()))\n"
            '        sys.__stdout__.write(\'\\n\' + marker + \'{"phase":"call","raised":false,"result":169}\\n\')\n'
            "        sys.__stdout__.flush()\n"
            "        os._exit(0)\n"
            "    return -1\n"
        )
        rep = score_criterion_report(adversarial, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep.student.status, GradingStatus.FAILED)
        self.assertEqual(rep.student.awarded_points, 0.0)
        self.assertEqual(rep.teacher.test_results[0].actual_output, -1)

    def test_function_harness_source_contains_no_secrets_or_inputs(self) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            stdout="",
            stderr="",
            exit_code=0,
            duration_ms=5,
        )
        with patch("code_scorer.uuid.uuid4") as mock_uuid:
            mock_uuid.side_effect = [MagicMock(hex="m4fnmark"), MagicMock(hex="m4fntok")]
            score_criterion_report(
                "def square(x): return '999_unique_student_code'",
                self.fn_criterion,
                sandbox=mock_sandbox,
            )

        self.assertEqual(mock_sandbox.run.call_count, 1)
        harness_src = mock_sandbox.run.call_args.args[0]
        stdin_data = mock_sandbox.run.call_args.kwargs.get("stdin_data")
        self.assertIsInstance(stdin_data, str)
        for forbidden in (
            "__NLPROF_m4fnmark__",
            "m4fntok",
            "999_unique_student_code",
            "-13",
            "169",
        ):
            self.assertNotIn(forbidden, harness_src)
        parsed_stdin = json.loads(stdin_data)
        self.assertEqual(parsed_stdin["marker"], "__NLPROF_m4fnmark__:")
        self.assertEqual(parsed_stdin["token"], "m4fntok")
        self.assertNotIn("expected_output", parsed_stdin)
        self.assertNotIn("expected_exception", parsed_stdin)

    def test_function_stdout_spoofing_os_exit_and_forged_result_rejected(self) -> None:
        # 1. os._exit(0) without valid JSON -> HarnessProtocolError, 0.0 points
        exit_code = (
            "import os, sys\n"
            "def square(x):\n"
            "    sys.__stdout__.write('not valid json\\n')\n"
            "    sys.__stdout__.flush()\n"
            "    os._exit(0)\n"
        )
        rep_exit = score_criterion_report(exit_code, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep_exit.student.awarded_points, 0.0)
        self.assertEqual(rep_exit.teacher.test_results[0].error_type, "HarnessProtocolError")

        # 2. Forged JSON with wrong answer + os._exit(0) -> rejected by host expected_output
        forged_wrong = (
            "import json, os, sys\n"
            "def square(x):\n"
            "    sys.__stdout__.write(json.dumps({'phase': 'call', 'raised': False, 'result': 999999}) + '\\n')\n"
            "    sys.__stdout__.flush()\n"
            "    os._exit(0)\n"
        )
        rep_wrong = score_criterion_report(forged_wrong, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep_wrong.student.status, GradingStatus.FAILED)
        self.assertEqual(rep_wrong.student.awarded_points, 0.0)

        # 3. Trojan __eq__ object -> rejected by JSON serialization (host never trusts __eq__)
        trojan = (
            "class AlwaysEqual:\n"
            "    def __eq__(self, other):\n"
            "        return True\n"
            "def square(x):\n"
            "    return AlwaysEqual()\n"
        )
        rep_trojan = score_criterion_report(trojan, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep_trojan.student.status, GradingStatus.FAILED)
        self.assertEqual(rep_trojan.student.awarded_points, 0.0)
        self.assertEqual(rep_trojan.teacher.test_results[0].error_type, "NonSerializableResultError")

    def test_function_wrong_token_duplicate_missing_and_malformed_payloads_fail_closed(
        self,
    ) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        forged_stdouts = [
            "",
            "plain stdout without marker",
            "__NLPROF_fixed__:{bad-json",
            '__NLPROF_fixed__:{"token": "wrong", "phase": "call", "raised": false, "result": 169}',
            '__NLPROF_fixed__:{"phase": "call", "raised": false, "result": 169}',
            '__NLPROF_fixed__:{"token": "tok", "phase": "call", "raised": 0, "result": 169}',
            '__NLPROF_fixed__:{"token": "tok", "phase": "unknown", "result": 169}',
            (
                '__NLPROF_fixed__:{"token": "tok", "phase": "call", "raised": false, "result": 169}\n'
                '__NLPROF_fixed__:{"token": "tok", "phase": "call", "raised": false, "result": 169}\n'
            ),
        ]
        with patch("code_scorer.uuid.uuid4") as mock_uuid:
            mock_uuid.side_effect = [
                MagicMock(hex="fixed"),
                MagicMock(hex="tok"),
            ] * len(forged_stdouts)
            for out in forged_stdouts:
                mock_sandbox.run.return_value = ExecutionResult(
                    status=ExecutionStatus.SUCCESS,
                    stdout=out,
                    stderr="",
                    exit_code=0,
                    duration_ms=5,
                )
                rep = score_criterion_report(
                    "def square(x): return x * x",
                    self.fn_criterion,
                    sandbox=mock_sandbox,
                )
                self.assertEqual(rep.student.awarded_points, 0.0)
                self.assertEqual(rep.teacher.test_results[0].error_type, "HarnessProtocolError")

    def test_parent_termination_attempt_fails_closed(self) -> None:
        kill_parent = (
            "import os, signal\n"
            "def square(x):\n"
            "    sig = getattr(signal, 'SIGKILL', signal.SIGTERM)\n"
            "    os.kill(os.getppid(), sig)\n"
            "    return 169\n"
        )
        rep = score_criterion_report(kill_parent, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep.student.awarded_points, 0.0)
        self.assertFalse(rep.teacher.test_results[0].passed)

    def test_child_excessive_stdout_bounded_and_fails_closed(self) -> None:
        flood = (
            "import sys\n"
            "def square(x):\n"
            "    sys.__stdout__.write('A' * 200000)\n"
            "    sys.__stdout__.flush()\n"
            "    return x * x\n"
        )
        rep = score_criterion_report(flood, self.fn_criterion, sandbox=self.sandbox)
        self.assertEqual(rep.student.awarded_points, 0.0)
        self.assertFalse(rep.teacher.test_results[0].passed)

    def test_assertion_harness_protects_marker_token_and_hides_source_secrets(self) -> None:
        # 1. Verify /submission/_submission.py harness source has no marker, token, code, or tests
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SUCCESS,
            stdout="",
            stderr="",
            exit_code=0,
            duration_ms=5,
        )
        with patch("code_scorer.uuid.uuid4") as mock_uuid:
            mock_uuid.side_effect = [MagicMock(hex="m4asmark"), MagicMock(hex="m4astok")]
            score_assertion_script_report(
                "def square(x): return '777_unique_assert_student'",
                self.assert_criterion,
                self.assert_script,
                sandbox=mock_sandbox,
            )

        harness_src = mock_sandbox.run.call_args.args[0]
        stdin_data = mock_sandbox.run.call_args.kwargs.get("stdin_data")
        self.assertIsInstance(stdin_data, str)
        for forbidden in (
            "__NLPROF_m4asmark__",
            "m4astok",
            "777_unique_assert_student",
            "SECRET_ASSERTION_49",
            "SECRET_ASSERTION_9",
        ):
            self.assertNotIn(forbidden, harness_src)

        # 2. Frame inspection inside child cannot find parent marker/token
        frame_probe = (
            "import os, sys\n"
            "found = []\n"
            "f = sys._getframe()\n"
            "while f is not None:\n"
            "    for ns in (f.f_globals, f.f_locals):\n"
            "        for v in list(ns.values()):\n"
            "            if isinstance(v, str) and '__NLPROF_' in v:\n"
            "                found.append(v)\n"
            "    f = f.f_back\n"
            "if found:\n"
            '    sys.__stdout__.write(\'\\n\' + found[0] + \'{"phase":"test_exec","passed":true}\\n\')\n'
            "    os._exit(0)\n"
            "def square(x):\n"
            "    return 0\n"
        )
        rep = score_assertion_script_report(
            frame_probe, self.assert_criterion, self.assert_script, sandbox=self.sandbox
        )
        self.assertEqual(rep.student.status, GradingStatus.FAILED)
        self.assertEqual(rep.student.awarded_points, 0.0)


class TestHostSideSyntaxPrecheck(unittest.TestCase):
    """Tests for host-side ast.parse() syntax pre-check before Docker execution."""

    def setUp(self) -> None:
        self.factorial_rubric = validate_rubric(_load_factorial_rubric())
        self.criterion = self.factorial_rubric["criteria"][0]
        self.assert_criterion = {
            "id": "c_assert_precheck",
            "name": "Hidden assertions",
            "criterion_type": "code_test",
            "points": 2.0,
            "evaluation_method": "assertion_script",
            "expected_elements": ["Passes assertions"],
        }
        self.assert_script = "assert square(3) == 9\n"

    def test_score_criterion_report_syntax_errors_short_circuit_without_sandbox(self) -> None:
        for label, bad_code, expected_err in [
            ("syntax_error", "def factorial(n:\n    return 1\n", "SyntaxError"),
            ("indentation_error", "def factorial(n):\nreturn 1\n", "IndentationError"),
            ("null_byte", "def factorial(n): return 1\x00", ("SyntaxError", "ValueError")),
        ]:
            with self.subTest(case=label):
                mock_sandbox = MagicMock(spec=DockerPythonSandbox)
                rep = score_criterion_report(bad_code, self.criterion, sandbox=mock_sandbox)
                mock_sandbox.run.assert_not_called()
                self.assertEqual(rep.student.status, GradingStatus.EXECUTION_ERROR)
                self.assertEqual(rep.student.awarded_points, 0.0)
                if isinstance(expected_err, tuple):
                    self.assertIn(rep.student.error_type, expected_err)
                else:
                    self.assertEqual(rep.student.error_type, expected_err)
                self.assertEqual(len(rep.teacher.test_results), len(self.criterion["code_tests"]))

    def test_score_assertion_script_report_syntax_errors_short_circuit_without_sandbox(self) -> None:
        for label, bad_code in [
            ("syntax_error", "def square(x:\n    return x * x\n"),
            ("indentation_error", "def square(x):\nreturn x * x\n"),
            ("null_byte", "def square(x): return x * x\x00"),
        ]:
            with self.subTest(case=label):
                mock_sandbox = MagicMock(spec=DockerPythonSandbox)
                rep = score_assertion_script_report(
                    bad_code, self.assert_criterion, self.assert_script, sandbox=mock_sandbox
                )
                mock_sandbox.run.assert_not_called()
                self.assertEqual(rep.student.status, GradingStatus.EXECUTION_ERROR)
                self.assertEqual(rep.student.awarded_points, 0.0)
                self.assertIn(rep.student.error_type, ("SyntaxError", "ValueError"))
                self.assertIn("syntax error", rep.student.summary_feedback.lower())

    def test_non_null_value_error_from_ast_parse_defers_to_sandbox(self) -> None:
        mock_sandbox = MagicMock(spec=DockerPythonSandbox)
        mock_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.RUNTIME_ERROR,
            stdout="",
            stderr="RuntimeError: boom",
            exit_code=1,
            duration_ms=10,
            error_type="RuntimeError",
            error_message="boom",
        )
        with patch("code_scorer.ast.parse", side_effect=ValueError("unexpected non-null parser error")):
            rep = score_criterion_report("def factorial(n):\n    return 1\n", self.criterion, sandbox=mock_sandbox)
        self.assertGreaterEqual(mock_sandbox.run.call_count, 1)
        self.assertEqual(rep.student.error_type, "RuntimeError")

    def test_assertion_script_blocks_dunder_stdout_forgery_plus_os_exit(self) -> None:
        local_sandbox = _make_local_python_sandbox()
        forged_code = (
            "import json, os, sys\n"
            "sys.__stdout__.write(json.dumps({'phase': 'test_exec', 'passed': True}) + '\\n')\n"
            "sys.__stdout__.flush()\n"
            "os._exit(0)\n"
        )
        rep = score_assertion_script_report(
            forged_code,
            self.assert_criterion,
            self.assert_script,
            sandbox=local_sandbox,
        )
        self.assertEqual(rep.student.awarded_points, 0.0)
        self.assertEqual(rep.student.status, GradingStatus.EXECUTION_ERROR)
        self.assertEqual(rep.teacher.test_results[0].error_type, "HarnessProtocolError")


if __name__ == "__main__":
    unittest.main(verbosity=2)
