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
    TestOutcome,
    normalize_stdout,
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
        code = (
            "def factorial(n):\n"
            "    if n <= 1:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)\n"
        )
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
        wrong_exc_code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise TypeError('wrong exception')\n"
            "    return 1\n"
        )
        wrong_report = score_criterion_report(wrong_exc_code, c1, sandbox=sandbox)
        self.assertEqual(wrong_report.student.status, GradingStatus.PARTIAL)
        self.assertEqual(wrong_report.student.awarded_points, 2.0)
        hidden_teacher = next(
            r for r in wrong_report.teacher.test_results if r.test_id == "test_factorial_negative"
        )
        self.assertFalse(hidden_teacher.passed)
        self.assertEqual(hidden_teacher.outcome, TestOutcome.FAILED)
        self.assertEqual(hidden_teacher.error_type, "TypeError")

        # Raises ValueError as expected
        right_exc_code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('ok')\n"
            "    return 1\n"
        )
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
        res_capped = score_criterion(
            "def double(x): return x * 2", over_allocated_criterion, sandbox=sandbox
        )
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
