"""Unit-test-based Python code scoring engine for NLProf (Task 4.3).

Orchestrates execution of untrusted student submissions against rubric ``code_tests``
inside ``DockerPythonSandbox``, compares function outputs/exceptions and stdin/stdout
results, computes bounded criterion scores, and separates student-safe feedback from
teacher/internal diagnostic details so hidden tests are never exposed to students.
"""

from __future__ import annotations

import ast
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


class InvalidAssertionScriptError(ValueError):
    """Raised when an instructor-provided assertion script is missing or invalid."""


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
        return all(_values_equal(a, e) for a, e in zip(actual, expected, strict=True))

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)

    return actual == expected


_MAX_CHILD_OUTPUT_BYTES = 65536
_CHILD_READ_CHUNK_BYTES = 4096

_PARENT_SUBPROCESS_HELPER = (
    "import json, subprocess, sys, threading\n"
    f"_MAX_BYTES = {_MAX_CHILD_OUTPUT_BYTES}\n"
    f"_CHUNK = {_CHILD_READ_CHUNK_BYTES}\n"
    "def _read_bounded(stream, proc, buf, exceeded):\n"
    "    try:\n"
    "        while True:\n"
    "            chunk = stream.read1(_CHUNK) if hasattr(stream, 'read1') else stream.read(_CHUNK)\n"
    "            if not chunk:\n"
    "                break\n"
    "            rem = _MAX_BYTES - len(buf)\n"
    "            if len(chunk) > rem:\n"
    "                if rem > 0:\n"
    "                    buf.extend(chunk[:rem])\n"
    "                exceeded[0] = True\n"
    "                try:\n"
    "                    proc.kill()\n"
    "                except OSError:\n"
    "                    pass\n"
    "                break\n"
    "            buf.extend(chunk)\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "def _run_child(worker_code, child_payload):\n"
    "    proc = subprocess.Popen(\n"
    "        [sys.executable, '-I', '-B', '-c', worker_code],\n"
    "        stdin=subprocess.PIPE,\n"
    "        stdout=subprocess.PIPE,\n"
    "        stderr=subprocess.PIPE,\n"
    "        close_fds=True,\n"
    "    )\n"
    "    out_buf, err_buf = bytearray(), bytearray()\n"
    "    exceeded = [False]\n"
    "    t_out = threading.Thread(target=_read_bounded, args=(proc.stdout, proc, out_buf, exceeded), daemon=True)\n"
    "    t_err = threading.Thread(target=_read_bounded, args=(proc.stderr, proc, err_buf, exceeded), daemon=True)\n"
    "    t_out.start()\n"
    "    t_err.start()\n"
    "    try:\n"
    "        try:\n"
    "            assert proc.stdin is not None\n"
    "            proc.stdin.write(json.dumps(child_payload).encode('utf-8'))\n"
    "            proc.stdin.flush()\n"
    "        except (BrokenPipeError, OSError, ValueError):\n"
    "            pass\n"
    "        finally:\n"
    "            if proc.stdin is not None:\n"
    "                try:\n"
    "                    proc.stdin.close()\n"
    "                except (OSError, ValueError):\n"
    "                    pass\n"
    "        rc = proc.wait()\n"
    "        t_out.join(timeout=2.0)\n"
    "        t_err.join(timeout=2.0)\n"
    "        return rc, bytes(out_buf), bytes(err_buf), exceeded[0]\n"
    "    finally:\n"
    "        if proc.poll() is None:\n"
    "            try:\n"
    "                proc.kill()\n"
    "            except OSError:\n"
    "                pass\n"
    "            try:\n"
    "                proc.wait(timeout=2.0)\n"
    "            except Exception:\n"
    "                pass\n"
    "        for pipe in (proc.stdin, proc.stdout, proc.stderr):\n"
    "            if pipe is not None:\n"
    "                try:\n"
    "                    pipe.close()\n"
    "                except (OSError, ValueError):\n"
    "                    pass\n"
    "        t_out.join(timeout=1.0)\n"
    "        t_err.join(timeout=1.0)\n"
)

_FUNCTION_WORKER_CODE = (
    "import contextlib, io, json, sys, types\n"
    "_orig_stdout = sys.stdout\n"
    "_req = json.loads(sys.stdin.read())\n"
    "try:\n"
    "    sys.stdin.close()\n"
    "except Exception:\n"
    "    pass\n"
    "_mod = types.ModuleType('student_submission')\n"
    "_buf = io.StringIO()\n"
    "with contextlib.redirect_stdout(_buf):\n"
    "    _compiled = compile(_req['code'], '<student_submission>', 'exec')\n"
    "    exec(_compiled, _mod.__dict__)\n"
    "_fn_name = _req['function_name']\n"
    "_fn = getattr(_mod, _fn_name, None)\n"
    "if not callable(_fn):\n"
    "    _payload = {'phase': 'lookup', 'error_type': 'MissingFunctionError', "
    "'error_message': f'Function {_fn_name!r} not found or not callable.'}\n"
    "else:\n"
    "    try:\n"
    "        with contextlib.redirect_stdout(_buf):\n"
    "            _res = _fn(*_req['args'], **_req['kwargs'])\n"
    "    except BaseException as _exc:\n"
    "        _payload = {'phase': 'call', 'raised': True, 'exc_type': type(_exc).__name__, 'exc_message': str(_exc)}\n"
    "    else:\n"
    "        try:\n"
    "            json.dumps(_res)\n"
    "            _payload = {'phase': 'call', 'raised': False, 'result': _res}\n"
    "        except TypeError:\n"
    "            _payload = {'phase': 'serialize', 'raised': False, "
    "'error_type': 'NonSerializableResultError', 'actual_repr': repr(_res)[:200]}\n"
    "_orig_stdout.write(json.dumps(_payload) + '\\n')\n"
    "_orig_stdout.flush()\n"
)

_ASSERTION_WORKER_CODE = (
    "import contextlib, io, json, sys, traceback, types\n"
    "_orig_stdout = sys.stdout\n"
    "_orig_dunder_out = sys.__stdout__\n"
    "_orig_dunder_err = sys.__stderr__\n"
    "_req = json.loads(sys.stdin.read())\n"
    "_student_src = _req['code']\n"
    "_tests_src = _req['tests']\n"
    "del _req\n"
    "try:\n"
    "    sys.stdin.close()\n"
    "except Exception:\n"
    "    pass\n"
    "_buf_out = io.StringIO()\n"
    "_buf_err = io.StringIO()\n"
    "_payload = None\n"
    "_mod = types.ModuleType('student_submission')\n"
    "try:\n"
    "    _compiled_student = compile(_student_src, '<student_submission>', 'exec')\n"
    "except BaseException as _exc:\n"
    "    _payload = {\n"
    "        'phase': 'student_compile',\n"
    "        'passed': False,\n"
    "        'error_type': type(_exc).__name__,\n"
    "        'error_message': str(_exc)[:500],\n"
    "    }\n"
    "else:\n"
    "    del _student_src\n"
    "    try:\n"
    "        sys.__stdout__ = _buf_out\n"
    "        sys.__stderr__ = _buf_err\n"
    "        with contextlib.redirect_stdout(_buf_out), contextlib.redirect_stderr(_buf_err):\n"
    "            exec(_compiled_student, _mod.__dict__)\n"
    "    except BaseException as _exc:\n"
    "        _payload = {\n"
    "            'phase': 'student_exec',\n"
    "            'passed': False,\n"
    "            'error_type': type(_exc).__name__,\n"
    "            'error_message': traceback.format_exc()[-2000:],\n"
    "        }\n"
    "    finally:\n"
    "        sys.__stdout__ = _orig_dunder_out\n"
    "        sys.__stderr__ = _orig_dunder_err\n"
    "if _payload is None:\n"
    "    _test_ns = {\n"
    "        '__name__': '__main__',\n"
    "        '__builtins__': __builtins__,\n"
    "    }\n"
    "    for _k, _v in _mod.__dict__.items():\n"
    "        if not (_k.startswith('__') and _k.endswith('__')):\n"
    "            _test_ns[_k] = _v\n"
    "    try:\n"
    "        _compiled_tests = compile(_tests_src, '<instructor_tests>', 'exec')\n"
    "    except BaseException as _exc:\n"
    "        _payload = {\n"
    "            'phase': 'test_compile',\n"
    "            'passed': False,\n"
    "            'error_type': type(_exc).__name__,\n"
    "            'error_message': str(_exc)[:500],\n"
    "        }\n"
    "    else:\n"
    "        try:\n"
    "            sys.__stdout__ = _buf_out\n"
    "            sys.__stderr__ = _buf_err\n"
    "            with contextlib.redirect_stdout(_buf_out), contextlib.redirect_stderr(_buf_err):\n"
    "                exec(_compiled_tests, _test_ns)\n"
    "        except AssertionError:\n"
    "            _payload = {\n"
    "                'phase': 'test_exec',\n"
    "                'passed': False,\n"
    "                'error_type': 'AssertionError',\n"
    "                'error_message': traceback.format_exc()[-2000:],\n"
    "            }\n"
    "        except BaseException as _exc:\n"
    "            _payload = {\n"
    "                'phase': 'test_exec',\n"
    "                'passed': False,\n"
    "                'error_type': type(_exc).__name__,\n"
    "                'error_message': traceback.format_exc()[-2000:],\n"
    "            }\n"
    "        else:\n"
    "            _payload = {\n"
    "                'phase': 'test_exec',\n"
    "                'passed': True,\n"
    "            }\n"
    "        finally:\n"
    "            sys.__stdout__ = _orig_dunder_out\n"
    "            sys.__stderr__ = _orig_dunder_err\n"
    "_orig_stdout.write(json.dumps(_payload) + '\\n')\n"
    "_orig_stdout.flush()\n"
)


def _build_function_harness() -> str:
    """Build a static parent/child harness for function-interface tests.

    Neither ``marker``, ``run_token``, ``student_code``, ``args``, ``kwargs``,
    nor ``expected_output``/``expected_exception`` are embedded in the harness
    source file (``/submission/_submission.py``). The parent reads ``marker``
    and ``token`` from stdin, keeps them exclusively in parent memory, runs
    student code in a child interpreter with bounded stream capture, and alone
    emits the marked/tokenized JSON result for host-side verification.
    """
    worker_lit = json.dumps(_FUNCTION_WORKER_CODE)
    return (
        _PARENT_SUBPROCESS_HELPER
        + f"_WORKER = {worker_lit}\n"
        + "def _main():\n"
        + "    _orig_stdout = sys.stdout\n"
        + "    _req = json.loads(sys.stdin.read())\n"
        + "    try:\n"
        + "        sys.stdin.close()\n"
        + "    except Exception:\n"
        + "        pass\n"
        + "    _marker = _req['marker']\n"
        + "    _token = _req['token']\n"
        + "    _child_req = {\n"
        + "        'code': _req['code'],\n"
        + "        'function_name': _req['function_name'],\n"
        + "        'args': _req['args'],\n"
        + "        'kwargs': _req['kwargs'],\n"
        + "    }\n"
        + "    _rc, _out, _err, _exceeded = _run_child(_WORKER, _child_req)\n"
        + "    if _exceeded:\n"
        + "        sys.stderr.write('Child process exceeded output limit.\\n')\n"
        + "        sys.stderr.flush()\n"
        + "        sys.exit(1)\n"
        + "    if _rc != 0:\n"
        + "        if _err:\n"
        + "            sys.stderr.write(_err.decode('utf-8', errors='replace'))\n"
        + "            sys.stderr.flush()\n"
        + "        sys.exit(_rc if _rc > 0 else 1)\n"
        + "    try:\n"
        + "        _parsed = json.loads(_out.decode('utf-8').strip())\n"
        + "    except Exception:\n"
        + "        return\n"
        + "    if not isinstance(_parsed, dict):\n"
        + "        return\n"
        + "    _phase = _parsed.get('phase')\n"
        + "    if _phase not in ('lookup', 'call', 'serialize'):\n"
        + "        return\n"
        + "    _out_payload = dict(_parsed)\n"
        + "    _out_payload['token'] = _token\n"
        + "    _orig_stdout.write('\\n' + _marker + json.dumps(_out_payload) + '\\n')\n"
        + "    _orig_stdout.flush()\n"
        + "_main()\n"
    )


def _extract_harness_payload(
    stdout: str,
    marker: str,
    run_token: str,
) -> dict[str, Any] | None:
    """Strictly extract and verify a single structured function-harness payload."""
    matches = [line for line in stdout.splitlines() if line.startswith(marker)]
    if len(matches) != 1:
        return None

    raw_json = matches[0][len(marker) :]
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None
    if parsed.get("token") != run_token:
        return None
    phase = parsed.get("phase")
    if phase not in ("lookup", "call", "serialize"):
        return None
    if phase == "call" and type(parsed.get("raised")) is not bool:
        return None
    return parsed


def _build_assertion_harness() -> str:
    """Build a static parent/child container harness for assertion-script tests.

    Defense-in-depth note:
    - Neither ``marker``, ``run_token``, ``student_code``, nor ``test_script``
      are embedded in ``/submission/_submission.py``; all inputs arrive via
      stdin, and ``marker``/``run_token`` remain exclusively in the parent
      process while student code runs in a child process.
    - However, because student code and instructor assertions still share the
      child Python interpreter, this is **defense-in-depth only**: adversarial
      student code can still compromise assertion outcomes via monkeypatching
      (e.g., ``np.allclose``, ``re.findall``, ``builtins``), Trojan ``__eq__``
      objects, or child-side output forgery + ``os._exit(0)``.
    - ``DockerPythonSandbox`` remains the host isolation boundary, and
      host-verified structured ``unit_tests`` are required for unforgeable
      pass/fail verification.
    """
    worker_lit = json.dumps(_ASSERTION_WORKER_CODE)
    return (
        _PARENT_SUBPROCESS_HELPER
        + f"_WORKER = {worker_lit}\n"
        + "def _main():\n"
        + "    _orig_stdout = sys.stdout\n"
        + "    _req = json.loads(sys.stdin.read())\n"
        + "    try:\n"
        + "        sys.stdin.close()\n"
        + "    except Exception:\n"
        + "        pass\n"
        + "    _marker = _req['marker']\n"
        + "    _token = _req['token']\n"
        + "    _child_req = {\n"
        + "        'code': _req['code'],\n"
        + "        'tests': _req['tests'],\n"
        + "    }\n"
        + "    _rc, _out, _err, _exceeded = _run_child(_WORKER, _child_req)\n"
        + "    if _exceeded:\n"
        + "        sys.stderr.write('Child process exceeded output limit.\\n')\n"
        + "        sys.stderr.flush()\n"
        + "        sys.exit(1)\n"
        + "    if _rc != 0:\n"
        + "        if _err:\n"
        + "            sys.stderr.write(_err.decode('utf-8', errors='replace'))\n"
        + "            sys.stderr.flush()\n"
        + "        sys.exit(_rc if _rc > 0 else 1)\n"
        + "    try:\n"
        + "        _parsed = json.loads(_out.decode('utf-8').strip())\n"
        + "    except Exception:\n"
        + "        return\n"
        + "    if not isinstance(_parsed, dict):\n"
        + "        return\n"
        + "    _phase = _parsed.get('phase')\n"
        + "    _passed = _parsed.get('passed')\n"
        + "    if _phase not in ('student_compile', 'student_exec', 'test_compile', 'test_exec'):\n"
        + "        return\n"
        + "    if type(_passed) is not bool:\n"
        + "        return\n"
        + "    if _passed and (_phase != 'test_exec' or _parsed.get('error_type') is not None):\n"
        + "        return\n"
        + "    _out_payload = dict(_parsed)\n"
        + "    _out_payload['token'] = _token\n"
        + "    _orig_stdout.write('\\n' + _marker + json.dumps(_out_payload) + '\\n')\n"
        + "    _orig_stdout.flush()\n"
        + "_main()\n"
    )


def _extract_verified_assertion_payload(
    stdout: str,
    marker: str,
    run_token: str,
) -> dict[str, Any] | None:
    """Strictly extract and verify a single structured assertion harness payload."""
    matches = [line for line in stdout.splitlines() if line.startswith(marker)]
    if len(matches) != 1:
        return None

    raw_json = matches[0][len(marker) :]
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None
    if parsed.get("token") != run_token:
        return None
    phase = parsed.get("phase")
    if phase not in ("student_compile", "student_exec", "test_compile", "test_exec"):
        return None
    passed = parsed.get("passed")
    if type(passed) is not bool:
        return None
    if passed and (phase != "test_exec" or parsed.get("error_type") is not None):
        return None
    return parsed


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
    run_token = uuid.uuid4().hex
    harness = _build_function_harness()
    stdin_payload = json.dumps(
        {
            "marker": marker,
            "token": run_token,
            "code": code,
            "function_name": function_name,
            "args": args,
            "kwargs": kwargs,
        }
    )
    exec_result = sandbox.run(harness, stdin_data=stdin_payload, timeout_seconds=timeout)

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

    payload = _extract_harness_payload(exec_result.stdout, marker, run_token)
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
            (r.error_type for r in results if r.outcome == TestOutcome.EXECUTION_ERROR and r.error_type),
            None,
        )
        return GradingStatus.EXECUTION_ERROR, err

    return GradingStatus.FAILED, None


def _precheck_student_syntax(code: str) -> tuple[str, str, ExecutionStatus] | None:
    """Perform a static host-side syntax pre-check using ``ast.parse()`` only.

    Never executes student code. Returns ``(error_type, error_message, execution_status)``
    when the source fails syntax parsing (or contains null bytes), or ``None`` if
    parsing succeeds (or raises a non-null-byte ``ValueError``, which is deferred
    to Docker execution rather than being misclassified as a syntax error).
    """
    try:
        ast.parse(code, filename="<student_submission>")
    except SyntaxError as exc:
        return type(exc).__name__, str(exc)[:500], ExecutionStatus.SYNTAX_ERROR
    except ValueError as exc:
        if "\x00" in code:
            return "ValueError", str(exc)[:500], ExecutionStatus.RUNTIME_ERROR
        return None
    return None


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
            f"Criterion '{criterion.get('id')}' uses evaluation_method={method!r}, which is not a code-test criterion."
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
    elif (syntax_err := _precheck_student_syntax(code)) is not None:
        err_type, err_msg, exec_status = syntax_err
        feedback = (
            "Submission contains a syntax error."
            if exec_status == ExecutionStatus.SYNTAX_ERROR
            else f"Submission raised {err_type} during execution."
        )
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
                    feedback=feedback,
                    execution_status=exec_status,
                    error_type=err_type,
                    error_message=err_msg,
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


def _validate_assertion_script(test_script: str) -> None:
    """Validate that an instructor assertion script is non-empty and syntactically valid."""
    if not isinstance(test_script, str) or not test_script.strip():
        raise InvalidAssertionScriptError("Instructor assertion test script must be a non-empty string.")
    if "\x00" in test_script:
        raise InvalidAssertionScriptError("Instructor assertion test script contains null bytes.")
    try:
        ast.parse(test_script)
    except SyntaxError as exc:
        raise InvalidAssertionScriptError(
            f"Instructor assertion test script contains invalid Python syntax: {exc}"
        ) from exc


def _build_single_hidden_report(
    *,
    criterion_id: str,
    criterion_name: str,
    max_points: float,
    teacher_result: TeacherTestResult,
    status: GradingStatus,
    summary_feedback: str,
    error_type: str | None = None,
) -> CodeScoringReport:
    """Assemble student-safe and teacher-internal views for a single hidden assertion check."""
    awarded_points = min(max_points, max(0.0, round(teacher_result.awarded_points, 6)))
    percentage = round((awarded_points / max_points) * 100.0, 2) if max_points > 0 else 0.0
    passed_tests = 1 if teacher_result.passed else 0
    failed_tests = 1 - passed_tests

    hidden_summary = HiddenTestsSummary(
        total_tests=1,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        awarded_points=awarded_points,
        max_points=round(max_points, 6),
    )

    student_view = StudentCodeScoreResult(
        criterion_id=criterion_id,
        criterion_name=criterion_name,
        status=status,
        awarded_points=awarded_points,
        max_points=max_points,
        allocated_test_points=round(max_points, 6),
        percentage=percentage,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        total_tests=1,
        public_test_results=(),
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
        allocated_test_points=round(max_points, 6),
        percentage=percentage,
        passed_tests=passed_tests,
        failed_tests=failed_tests,
        total_tests=1,
        test_results=(teacher_result,),
        error_type=error_type,
    )
    return CodeScoringReport(student=student_view, teacher=teacher_view)


def score_assertion_script_report(
    code: str,
    criterion: dict[str, Any],
    test_script: str,
    sandbox: DockerPythonSandbox | None = None,
) -> CodeScoringReport:
    """Score student Python code against an instructor assertion script in Docker.

    Executes student code and instructor assertions inside ``DockerPythonSandbox``
    (the real security boundary). Treats the assertion script as a single hidden
    aggregate test: awards full ``criterion["points"]`` if all assertions pass,
    and ``0.0`` otherwise, while keeping all assertion code, tracebacks, and
    expected values strictly in ``CodeScoringReport.teacher``.
    """
    if not isinstance(code, str):
        raise TypeError("code must be a string")

    method = criterion.get("evaluation_method")
    if method != "assertion_script":
        raise ValueError(
            f"Criterion '{criterion.get('id')}' uses evaluation_method={method!r}, expected 'assertion_script'."
        )

    _validate_assertion_script(test_script)

    criterion_id = str(criterion["id"])
    criterion_name = str(criterion["name"])
    max_points = max(0.0, float(criterion["points"]))
    test_id = f"{criterion_id}_assertions"

    if not code.strip():
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=False,
            outcome=TestOutcome.EXECUTION_ERROR,
            awarded_points=0.0,
            max_points=max_points,
            feedback="Submission is empty.",
            error_type="EmptySubmissionError",
            error_message="Submitted code is empty or whitespace-only.",
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=GradingStatus.EXECUTION_ERROR,
            summary_feedback="Submission is empty. Provide valid Python code.",
            error_type="EmptySubmissionError",
        )

    syntax_err = _precheck_student_syntax(code)
    if syntax_err is not None:
        err_type, err_msg, exec_status = syntax_err
        reported_err = "SyntaxError" if err_type in ("SyntaxError", "IndentationError", "TabError") else err_type
        student_feedback = "Submission contains a syntax error and could not be executed."
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=False,
            outcome=TestOutcome.EXECUTION_ERROR,
            awarded_points=0.0,
            max_points=max_points,
            feedback=student_feedback,
            execution_status=exec_status,
            error_type=reported_err,
            error_message=err_msg,
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=GradingStatus.EXECUTION_ERROR,
            summary_feedback=student_feedback,
            error_type=reported_err,
        )

    runner = sandbox or DockerPythonSandbox()
    marker = f"__NLPROF_{uuid.uuid4().hex}__:"
    run_token = uuid.uuid4().hex
    harness = _build_assertion_harness()
    stdin_payload = json.dumps(
        {
            "marker": marker,
            "token": run_token,
            "code": code,
            "tests": test_script,
        }
    )
    exec_result = runner.run(harness, stdin_data=stdin_payload)

    if exec_result.status != ExecutionStatus.SUCCESS:
        outcome = _classify_execution_outcome(exec_result)
        status = (
            GradingStatus.SANDBOX_ERROR
            if exec_result.status == ExecutionStatus.SANDBOX_ERROR
            else GradingStatus.EXECUTION_ERROR
        )
        student_msg = (
            "Code execution could not be completed due to a grading sandbox error."
            if status == GradingStatus.SANDBOX_ERROR
            else _safe_execution_feedback(exec_result)
        )
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=False,
            outcome=outcome,
            awarded_points=0.0,
            max_points=max_points,
            feedback=student_msg,
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
            error_type=exec_result.error_type,
            error_message=exec_result.error_message,
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=status,
            summary_feedback=student_msg,
            error_type=exec_result.error_type,
        )

    payload = _extract_verified_assertion_payload(exec_result.stdout, marker, run_token)
    if payload is None:
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=False,
            outcome=TestOutcome.EXECUTION_ERROR,
            awarded_points=0.0,
            max_points=max_points,
            feedback="Submission terminated before returning a verified test result.",
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
            error_type="HarnessProtocolError",
            error_message="Missing, duplicate, or invalid structured result marker from sandbox stdout.",
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=GradingStatus.EXECUTION_ERROR,
            summary_feedback="Submission terminated before completing functional checks.",
            error_type="HarnessProtocolError",
        )

    phase = str(payload["phase"])
    if phase == "test_compile":
        raise InvalidAssertionScriptError(
            f"Instructor assertion test script failed compilation: "
            f"{payload.get('error_type')}: {payload.get('error_message')}"
        )

    if bool(payload["passed"]):
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=True,
            outcome=TestOutcome.PASSED,
            awarded_points=max_points,
            max_points=max_points,
            feedback="All hidden assertions passed.",
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=GradingStatus.PASSED,
            summary_feedback="All hidden functional checks passed.",
        )

    err_type = str(payload.get("error_type") or "ExecutionError")
    err_msg = str(payload.get("error_message") or "")

    if phase == "test_exec" and err_type == "AssertionError":
        teacher_res = TeacherTestResult(
            test_id=test_id,
            name=criterion_name,
            visibility="hidden",
            interface="assertion_script",
            passed=False,
            outcome=TestOutcome.FAILED,
            awarded_points=0.0,
            max_points=max_points,
            feedback="Hidden assertion failed.",
            execution_status=exec_result.status,
            duration_ms=exec_result.duration_ms,
            error_type="AssertionError",
            error_message=err_msg,
        )
        return _build_single_hidden_report(
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            max_points=max_points,
            teacher_result=teacher_res,
            status=GradingStatus.FAILED,
            summary_feedback="Code did not pass the hidden functional checks.",
            error_type=None,
        )

    if phase == "student_compile" and err_type in ("SyntaxError", "IndentationError", "TabError", "ValueError"):
        student_feedback = "Submission contains a syntax error and could not be executed."
        reported_err = "SyntaxError" if err_type in ("SyntaxError", "IndentationError", "TabError") else err_type
    else:
        student_feedback = f"Submission raised {err_type} during execution."
        reported_err = err_type

    teacher_res = TeacherTestResult(
        test_id=test_id,
        name=criterion_name,
        visibility="hidden",
        interface="assertion_script",
        passed=False,
        outcome=TestOutcome.EXECUTION_ERROR,
        awarded_points=0.0,
        max_points=max_points,
        feedback=student_feedback,
        execution_status=exec_result.status,
        duration_ms=exec_result.duration_ms,
        error_type=reported_err,
        error_message=err_msg,
    )
    return _build_single_hidden_report(
        criterion_id=criterion_id,
        criterion_name=criterion_name,
        max_points=max_points,
        teacher_result=teacher_res,
        status=GradingStatus.EXECUTION_ERROR,
        summary_feedback=student_feedback,
        error_type=reported_err,
    )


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
        if criterion.get("evaluation_method") in ("unit_tests", "hybrid") and criterion.get("code_tests"):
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
