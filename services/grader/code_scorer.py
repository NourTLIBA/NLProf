"""Unit-test-based Python code scoring engine for NLProf (Task 4.3).

Orchestrates execution of untrusted student submissions against rubric ``code_tests``
inside ``DockerPythonSandbox``, compares function outputs/exceptions and stdin/stdout
results, computes bounded criterion scores, and separates student-safe feedback from
teacher/internal diagnostic details so hidden tests are never exposed to students.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from rubric_validator import validate_rubric
from sandbox_runner import DockerPythonSandbox, ExecutionResult, ExecutionStatus


class GradingStatus(str, Enum):
    """High-level outcome classification for a code-scoring evaluation."""

    PASSED = "passed"
    PARTIAL = "partial"
    FAILED = "failed"
    EXECUTION_ERROR = "execution_error"
    SANDBOX_ERROR = "sandbox_error"


class TestOutcome(str, Enum):
    """Outcome classification for an individual rubric test case."""

    PASSED = "passed"
    FAILED = "failed"
    EXECUTION_ERROR = "execution_error"
    SANDBOX_ERROR = "sandbox_error"


@dataclass(frozen=True)
class PublicTestResult:
    """Student-safe result for a single public test case."""

    test_id: str
    name: str
    passed: bool
    outcome: TestOutcome
    awarded_points: float
    max_points: float
    feedback: str
    is_edge_case: bool = False


@dataclass(frozen=True)
class HiddenTestsSummary:
    """Aggregate-only summary of hidden tests (never reveals test details)."""

    total_tests: int
    passed_tests: int
    failed_tests: int
    awarded_points: float
    max_points: float


@dataclass(frozen=True)
class StudentCodeScoreResult:
    """Student-safe scoring result for a single code criterion."""

    criterion_id: str
    criterion_name: str
    status: GradingStatus
    awarded_points: float
    max_points: float
    allocated_test_points: float
    percentage: float
    passed_tests: int
    failed_tests: int
    total_tests: int
    public_test_results: tuple[PublicTestResult, ...]
    hidden_summary: HiddenTestsSummary
    summary_feedback: str
    error_type: str | None = None


@dataclass(frozen=True)
class TeacherTestResult:
    """Internal/teacher-only result for a test case, including hidden tests."""

    test_id: str
    name: str
    visibility: str
    interface: str
    passed: bool
    outcome: TestOutcome
    awarded_points: float
    max_points: float
    feedback: str
    execution_status: ExecutionStatus | None = None
    duration_ms: int = 0
    actual_output: Any = None
    expected_output: Any = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class TeacherCodeScoreResult:
    """Internal/teacher-only scoring result for a single code criterion."""

    criterion_id: str
    criterion_name: str
    status: GradingStatus
    awarded_points: float
    max_points: float
    allocated_test_points: float
    percentage: float
    passed_tests: int
    failed_tests: int
    total_tests: int
    test_results: tuple[TeacherTestResult, ...]
    error_type: str | None = None


@dataclass(frozen=True)
class CodeScoringReport:
    """Combined scoring report separating student-safe and teacher-internal views."""

    student: StudentCodeScoreResult
    teacher: TeacherCodeScoreResult


@dataclass(frozen=True)
class RubricCodeScoringReport:
    """Aggregated code-scoring report across all code criteria in a rubric."""

    rubric_id: str
    awarded_points: float
    max_code_points: float
    percentage: float
    criteria_reports: tuple[CodeScoringReport, ...] = field(default_factory=tuple)


_FLOAT_TOL = 1e-9

# Stdin/stdout comparison policy:
# Line endings are normalized (\r\n -> \n) and trailing newline characters are stripped
# so standard print() output matches expected strings without trailing '\n', while
# preserving leading whitespace, internal spacing, blank lines, and case sensitivity.
def normalize_stdout(text: str) -> str:
    """Normalize stdout for deterministic comparison without hiding meaningful diffs."""
    return text.replace("\r\n", "\n").rstrip("\n")


def _values_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON-deserialized values with strict bool vs int/float separation."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected

    if isinstance(expected, float):
        if isinstance(actual, (int, float)):
            return math.isclose(float(actual), expected, rel_tol=_FLOAT_TOL, abs_tol=_FLOAT_TOL)
        return False

    if isinstance(expected, int):
        return isinstance(actual, int) and actual == expected

    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(_values_equal(a, e) for a, e in zip(actual, expected))

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)

    return actual == expected


def _build_function_harness(
    student_code: str,
    function_name: str,
    args: list[Any],
    kwargs: dict[str, Any],
    marker: str,
) -> str:
    """Build an isolated Python harness that executes inside the Docker container."""
    code_lit = json.dumps(student_code)
    fn_lit = json.dumps(function_name)
    args_lit = json.dumps(args)
    kwargs_lit = json.dumps(kwargs)
    marker_lit = json.dumps(marker)

    return (
        "import contextlib, io, json, sys, types\n"
        f"_CODE = {code_lit}\n"
        f"_FN_NAME = {fn_lit}\n"
        f"_ARGS = json.loads({json.dumps(args_lit)})\n"
        f"_KWARGS = json.loads({json.dumps(kwargs_lit)})\n"
        f"_MARKER = {marker_lit}\n"
        "_mod = types.ModuleType('student_submission')\n"
        "_buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(_buf):\n"
        "    _compiled = compile(_CODE, '/submission/main.py', 'exec')\n"
        "    exec(_compiled, _mod.__dict__)\n"
        "_fn = getattr(_mod, _FN_NAME, None)\n"
        "if not callable(_fn):\n"
        "    _payload = {'phase': 'lookup', 'error_type': 'MissingFunctionError', 'error_message': f'Function {_FN_NAME!r} not found or not callable.'}\n"
        "else:\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(_buf):\n"
        "            _res = _fn(*_ARGS, **_KWARGS)\n"
        "    except BaseException as _exc:\n"
        "        _payload = {'phase': 'call', 'raised': True, 'exc_type': type(_exc).__name__, 'exc_message': str(_exc)}\n"
        "    else:\n"
        "        try:\n"
        "            json.dumps(_res)\n"
        "            _payload = {'phase': 'call', 'raised': False, 'result': _res}\n"
        "        except TypeError:\n"
        "            _payload = {'phase': 'serialize', 'raised': False, 'error_type': 'NonSerializableResultError', 'actual_repr': repr(_res)[:200]}\n"
        "sys.stdout.write('\\n' + _MARKER + json.dumps(_payload) + '\\n')\n"
        "sys.stdout.flush()\n"
    )


def _extract_harness_payload(stdout: str, marker: str) -> dict[str, Any] | None:
    """Extract the structured JSON payload emitted by the container harness."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(marker):
            raw_json = line[len(marker) :]
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict):
                return parsed
            return None
    return None


def _safe_execution_feedback(exec_result: ExecutionResult) -> str:
    """Convert a sandbox ExecutionResult into student-safe feedback without stack traces."""
    if exec_result.status == ExecutionStatus.SYNTAX_ERROR:
        return "Submission contains a syntax error."
    if exec_result.status == ExecutionStatus.TIMEOUT:
        return "Execution timed out."
    if exec_result.status == ExecutionStatus.RESOURCE_LIMIT:
        if exec_result.error_type == "OutputLimitError":
            return "Execution exceeded the maximum output limit."
        return "Execution exceeded container memory or resource limits."
    if exec_result.status == ExecutionStatus.SANDBOX_ERROR:
        return "Grading sandbox is temporarily unavailable."
    if exec_result.error_type:
        return f"Submission raised {exec_result.error_type} during execution."
    return "Submission failed during execution."


def _classify_execution_outcome(exec_result: ExecutionResult) -> TestOutcome:
    """Map a non-zero ExecutionStatus to TestOutcome."""
    if exec_result.status == ExecutionStatus.SANDBOX_ERROR:
        return TestOutcome.SANDBOX_ERROR
    return TestOutcome.EXECUTION_ERROR


def _evaluate_function_test(
    code: str,
    test: dict[str, Any],
    sandbox: DockerPythonSandbox,
) -> tuple[TeacherTestResult, bool]:
    """Run a single function-interface test inside the sandbox.

    Returns ``(teacher_result, fatal_for_remaining_tests)``.
    """
    test_id = str(test["test_id"])
    name = str(test.get("name") or test_id)
    visibility = str(test["visibility"])
    points = max(0.0, float(test["points"]))
    function_name = str(test["function_name"])
    args = list(test.get("args") or [])
    kwargs = dict(test.get("kwargs") or {})
    expected_exception = test.get("expected_exception")
    has_expected_output = "expected_output" in test
    expected_output = test.get("expected_output")
    timeout = test.get("timeout_seconds")

    marker = f"__NLPROF_{uuid.uuid4().hex}__:"
    harness = _build_function_harness(code, function_name, args, kwargs, marker)
    exec_result = sandbox.run(harness, timeout_seconds=timeout)

    if exec_result.status != ExecutionStatus.SUCCESS:
        outcome = _classify_execution_outcome(exec_result)
        fatal = exec_result.status in (ExecutionStatus.SYNTAX_ERROR, ExecutionStatus.SANDBOX_ERROR)
        feedback = _safe_execution_feedback(exec_result)
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=outcome,
                awarded_points=0.0,
                max_points=points,
                feedback=feedback,
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                error_type=exec_result.error_type,
                error_message=exec_result.error_message,
            ),
            fatal,
        )

    payload = _extract_harness_payload(exec_result.stdout, marker)
    if payload is None:
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=TestOutcome.EXECUTION_ERROR,
                awarded_points=0.0,
                max_points=points,
                feedback="Submission terminated before returning a test result.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                error_type="HarnessProtocolError",
                error_message="Missing structured result marker from sandbox stdout.",
            ),
            False,
        )

    phase = payload.get("phase")
    if phase == "lookup":
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=TestOutcome.EXECUTION_ERROR,
                awarded_points=0.0,
                max_points=points,
                feedback=f"Required function '{function_name}' is not defined.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                error_type=payload.get("error_type"),
                error_message=payload.get("error_message"),
            ),
            False,
        )

    if phase == "serialize":
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=TestOutcome.FAILED,
                awarded_points=0.0,
                max_points=points,
                feedback="Returned value could not be compared to expected JSON output.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                actual_output=payload.get("actual_repr"),
                expected_output=expected_output,
                error_type=payload.get("error_type"),
            ),
            False,
        )

    raised = bool(payload.get("raised"))
    if expected_exception is not None:
        if not raised:
            actual_val = payload.get("result")
            return (
                TeacherTestResult(
                    test_id=test_id,
                    name=name,
                    visibility=visibility,
                    interface="function",
                    passed=False,
                    outcome=TestOutcome.FAILED,
                    awarded_points=0.0,
                    max_points=points,
                    feedback=f"Expected {expected_exception} to be raised, but function returned normally.",
                    execution_status=exec_result.status,
                    duration_ms=exec_result.duration_ms,
                    actual_output=actual_val,
                    expected_output=f"raises {expected_exception}",
                ),
                False,
            )

        exc_type = str(payload.get("exc_type") or "")
        exc_msg = str(payload.get("exc_message") or "")
        if exc_type == expected_exception:
            return (
                TeacherTestResult(
                    test_id=test_id,
                    name=name,
                    visibility=visibility,
                    interface="function",
                    passed=True,
                    outcome=TestOutcome.PASSED,
                    awarded_points=points,
                    max_points=points,
                    feedback="Passed.",
                    execution_status=exec_result.status,
                    duration_ms=exec_result.duration_ms,
                    actual_output=f"{exc_type}: {exc_msg}" if exc_msg else exc_type,
                    expected_output=f"raises {expected_exception}",
                ),
                False,
            )

        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=TestOutcome.FAILED,
                awarded_points=0.0,
                max_points=points,
                feedback=f"Expected {expected_exception}, but raised {exc_type}.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                actual_output=exc_type,
                expected_output=f"raises {expected_exception}",
                error_type=exc_type,
                error_message=exc_msg,
            ),
            False,
        )

    if raised:
        exc_type = str(payload.get("exc_type") or "Exception")
        exc_msg = str(payload.get("exc_message") or "")
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=False,
                outcome=TestOutcome.EXECUTION_ERROR,
                awarded_points=0.0,
                max_points=points,
                feedback=f"Function raised unexpected {exc_type}.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                error_type=exc_type,
                error_message=exc_msg,
            ),
            False,
        )

    actual_val = payload.get("result")
    if has_expected_output and _values_equal(actual_val, expected_output):
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="function",
                passed=True,
                outcome=TestOutcome.PASSED,
                awarded_points=points,
                max_points=points,
                feedback="Passed.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                actual_output=actual_val,
                expected_output=expected_output,
            ),
            False,
        )

    return (
        TeacherTestResult(
            test_id=test_id,
            name=name,
            visibility=visibility,
            interface="function",
            passed=False,
            outcome=TestOutcome.FAILED,
            awarded_points=0.0,
            max_points=points,
            feedback=f"Expected {expected_output!r}, got {actual_val!r}.",
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
            actual_output=actual_val,
            expected_output=expected_output,
        ),
        False,
    )


def _evaluate_stdin_stdout_test(
    code: str,
    test: dict[str, Any],
    sandbox: DockerPythonSandbox,
) -> tuple[TeacherTestResult, bool]:
    """Run a single stdin/stdout-interface test inside the sandbox."""
    test_id = str(test["test_id"])
    name = str(test.get("name") or test_id)
    visibility = str(test["visibility"])
    points = max(0.0, float(test["points"]))
    stdin_data = str(test.get("stdin", ""))
    expected_stdout = str(test.get("expected_stdout", ""))
    timeout = test.get("timeout_seconds")

    exec_result = sandbox.run(code, stdin_data=stdin_data, timeout_seconds=timeout)
    if exec_result.status != ExecutionStatus.SUCCESS:
        outcome = _classify_execution_outcome(exec_result)
        fatal = exec_result.status in (ExecutionStatus.SYNTAX_ERROR, ExecutionStatus.SANDBOX_ERROR)
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="stdin_stdout",
                passed=False,
                outcome=outcome,
                awarded_points=0.0,
                max_points=points,
                feedback=_safe_execution_feedback(exec_result),
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                error_type=exec_result.error_type,
                error_message=exec_result.error_message,
            ),
            fatal,
        )

    actual_norm = normalize_stdout(exec_result.stdout)
    expected_norm = normalize_stdout(expected_stdout)
    if actual_norm == expected_norm:
        return (
            TeacherTestResult(
                test_id=test_id,
                name=name,
                visibility=visibility,
                interface="stdin_stdout",
                passed=True,
                outcome=TestOutcome.PASSED,
                awarded_points=points,
                max_points=points,
                feedback="Passed.",
                execution_status=exec_result.status,
                duration_ms=exec_result.duration_ms,
                actual_output=actual_norm,
                expected_output=expected_norm,
            ),
            False,
        )

    return (
        TeacherTestResult(
            test_id=test_id,
            name=name,
            visibility=visibility,
            interface="stdin_stdout",
            passed=False,
            outcome=TestOutcome.FAILED,
            awarded_points=0.0,
            max_points=points,
            feedback=f"Expected stdout {expected_norm!r}, got {actual_norm!r}.",
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
            actual_output=actual_norm,
            expected_output=expected_norm,
        ),
        False,
    )


def _derive_grading_status(results: list[TeacherTestResult]) -> tuple[GradingStatus, str | None]:
    """Classify overall criterion status and primary error_type from test results."""
    if not results:
        return GradingStatus.FAILED, None

    if any(r.outcome == TestOutcome.SANDBOX_ERROR for r in results):
        err = next((r.error_type for r in results if r.outcome == TestOutcome.SANDBOX_ERROR), None)
        return GradingStatus.SANDBOX_ERROR, err

    passed_count = sum(1 for r in results if r.passed)
    if passed_count == len(results):
        return GradingStatus.PASSED, None
    if passed_count > 0:
        return GradingStatus.PARTIAL, None

    if any(r.outcome == TestOutcome.EXECUTION_ERROR for r in results):
        err = next(
            (
                r.error_type
                for r in results
                if r.outcome == TestOutcome.EXECUTION_ERROR and r.error_type
            ),
            None,
        )
        return GradingStatus.EXECUTION_ERROR, err

    return GradingStatus.FAILED, None


def _build_summary_feedback(
    status: GradingStatus,
    passed_tests: int,
    total_tests: int,
    error_type: str | None,
) -> str:
    """Generate concise, student-safe summary feedback for a criterion."""
    if status == GradingStatus.SANDBOX_ERROR:
        return "Code execution could not be completed due to a grading sandbox error."
    if status == GradingStatus.EXECUTION_ERROR:
        if error_type == "EmptySubmissionError":
            return "Submission is empty. Provide valid Python code."
        if error_type == "SyntaxError":
            return "Submission contains a syntax error and could not be executed."
        return f"Submission could not complete execution ({passed_tests}/{total_tests} tests passed)."
    if status == GradingStatus.PASSED:
        return f"All {total_tests} tests passed."
    if status == GradingStatus.PARTIAL:
        return f"{passed_tests} of {total_tests} tests passed."
    return f"0 of {total_tests} tests passed."


def score_criterion_report(
    code: str,
    criterion: dict[str, Any],
    sandbox: DockerPythonSandbox | None = None,
) -> CodeScoringReport:
    """Score student Python code against a single code-testing rubric criterion.

    Returns a ``CodeScoringReport`` containing both ``student`` (hidden-safe) and
    ``teacher`` (full internal details) views.
    """
    if not isinstance(code, str):
        raise TypeError("code must be a string")

    method = criterion.get("evaluation_method")
    if method not in ("unit_tests", "hybrid"):
        raise ValueError(
            f"Criterion '{criterion.get('id')}' uses evaluation_method={method!r}, "
            "which is not a code-test criterion."
        )

    code_tests = list(criterion.get("code_tests") or [])
    if not code_tests:
        raise ValueError(f"Criterion '{criterion.get('id')}' has no code_tests.")

    criterion_id = str(criterion["id"])
    criterion_name = str(criterion["name"])
    max_points = max(0.0, float(criterion["points"]))
    allocated_test_points = sum(max(0.0, float(t.get("points", 0.0))) for t in code_tests)
    runner = sandbox or DockerPythonSandbox()

    teacher_results: list[TeacherTestResult] = []

    if not code.strip():
        for test in code_tests:
            teacher_results.append(
                TeacherTestResult(
                    test_id=str(test["test_id"]),
                    name=str(test.get("name") or test["test_id"]),
                    visibility=str(test["visibility"]),
                    interface=str(test.get("interface", "function")),
                    passed=False,
                    outcome=TestOutcome.EXECUTION_ERROR,
                    awarded_points=0.0,
                    max_points=max(0.0, float(test["points"])),
                    feedback="Submission is empty.",
                    error_type="EmptySubmissionError",
                    error_message="Submitted code is empty or whitespace-only.",
                )
            )
    else:
        fatal_result: TeacherTestResult | None = None
        for test in code_tests:
            if fatal_result is not None:
                teacher_results.append(
                    TeacherTestResult(
                        test_id=str(test["test_id"]),
                        name=str(test.get("name") or test["test_id"]),
                        visibility=str(test["visibility"]),
                        interface=str(test.get("interface", "function")),
                        passed=False,
                        outcome=fatal_result.outcome,
                        awarded_points=0.0,
                        max_points=max(0.0, float(test["points"])),
                        feedback=fatal_result.feedback,
                        execution_status=fatal_result.execution_status,
                        error_type=fatal_result.error_type,
                        error_message=fatal_result.error_message,
                    )
                )
                continue

            interface = str(test.get("interface", "function"))
            if interface == "stdin_stdout":
                result, is_fatal = _evaluate_stdin_stdout_test(code, test, runner)
            elif interface == "function":
                result, is_fatal = _evaluate_function_test(code, test, runner)
            else:
                raise ValueError(f"Unsupported test interface: {interface!r}")

            teacher_results.append(result)
            if is_fatal:
                fatal_result = result

    raw_awarded = sum(r.awarded_points for r in teacher_results if r.passed)
    awarded_points = min(max_points, max(0.0, round(raw_awarded, 6)))
    percentage = round((awarded_points / max_points) * 100.0, 2) if max_points > 0 else 0.0

    passed_tests = sum(1 for r in teacher_results if r.passed)
    total_tests = len(teacher_results)
    failed_tests = total_tests - passed_tests

    status, error_type = _derive_grading_status(teacher_results)
    summary_feedback = _build_summary_feedback(status, passed_tests, total_tests, error_type)

    public_results: list[PublicTestResult] = []
    hidden_total = 0
    hidden_passed = 0
    hidden_awarded = 0.0
    hidden_max = 0.0

    test_by_id = {str(t["test_id"]): t for t in code_tests}
    for r in teacher_results:
        if r.visibility == "hidden":
            hidden_total += 1
            if r.passed:
                hidden_passed += 1
            hidden_awarded += r.awarded_points
            hidden_max += r.max_points
        else:
            raw_test = test_by_id.get(r.test_id, {})
            public_results.append(
                PublicTestResult(
                    test_id=r.test_id,
                    name=r.name,
                    passed=r.passed,
                    outcome=r.outcome,
                    awarded_points=r.awarded_points,
                    max_points=r.max_points,
                    feedback=r.feedback,
                    is_edge_case=bool(raw_test.get("is_edge_case", False)),
                )
            )

    hidden_summary = HiddenTestsSummary(
        total_tests=hidden_total,
        passed_tests=hidden_passed,
        failed_tests=hidden_total - hidden_passed,
        awarded_points=min(max_points, round(hidden_awarded, 6)),
        max_points=round(hidden_max, 6),
    )

    student_view = StudentCodeScoreResult(
        criterion_id=criterion_id,
        criterion_name=criterion_name,
        status=status,
        awarded_points=awarded_points,
        max_points=max_points,
        allocated_test_points=round(allocated_test_points, 6),
        percentage=percentage,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        total_tests=total_tests,
        public_test_results=tuple(public_results),
        hidden_summary=hidden_summary,
        summary_feedback=summary_feedback,
        error_type=error_type,
    )

    teacher_view = TeacherCodeScoreResult(
        criterion_id=criterion_id,
        criterion_name=criterion_name,
        status=status,
        awarded_points=awarded_points,
        max_points=max_points,
        allocated_test_points=round(allocated_test_points, 6),
        percentage=percentage,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        total_tests=total_tests,
        test_results=tuple(teacher_results),
        error_type=error_type,
    )

    return CodeScoringReport(student=student_view, teacher=teacher_view)


def score_criterion(
    code: str,
    criterion: dict[str, Any],
    sandbox: DockerPythonSandbox | None = None,
) -> StudentCodeScoreResult:
    """Score student code against a criterion and return only the student-safe result."""
    return score_criterion_report(code, criterion, sandbox=sandbox).student


def score_rubric(
    code: str,
    rubric: dict[str, Any],
    sandbox: DockerPythonSandbox | None = None,
    validate: bool = True,
) -> RubricCodeScoringReport:
    """Score student Python code against all code-test criteria in a rubric.

    Non-code criteria (e.g., ``llm_semantic`` or ``exact_match``) are skipped so
    they can be handled by their respective graders.
    """
    if validate:
        validate_rubric(rubric)

    runner = sandbox or DockerPythonSandbox()
    reports: list[CodeScoringReport] = []

    for criterion in rubric.get("criteria", []):
        if criterion.get("evaluation_method") in ("unit_tests", "hybrid") and criterion.get(
            "code_tests"
        ):
            reports.append(score_criterion_report(code, criterion, sandbox=runner))

    awarded = round(sum(r.student.awarded_points for r in reports), 6)
    max_code_points = round(sum(r.student.max_points for r in reports), 6)
    percentage = round((awarded / max_code_points) * 100.0, 2) if max_code_points > 0 else 0.0

    return RubricCodeScoringReport(
        rubric_id=str(rubric["rubric_id"]),
        awarded_points=awarded,
        max_code_points=max_code_points,
        percentage=percentage,
        criteria_reports=tuple(reports),
    )
