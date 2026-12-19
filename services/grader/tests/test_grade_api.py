"""API, concurrency, and OpenAPI contract tests for POST /v1/grade (Task 4.6)."""

from __future__ import annotations

import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (  # noqa: E402
    build_dependencies,
    create_http_handler,
    create_http_server,
    handle_grade_payload,
)
from sandbox_runner import (  # noqa: E402
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)
from theory_scorer import MockLLMClient  # noqa: E402


def _load_openapi_grade_response_schema() -> dict[str, Any]:
    spec_path = REPO_ROOT / "contracts" / "openapi.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    return spec["components"]["schemas"]["GradeResponse"]


def _make_local_python_sandbox() -> DockerPythonSandbox:
    sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0, max_output_bytes=8192))
    sandbox.build_docker_command = (  # type: ignore[method-assign]
        lambda submission_dir, container_name, has_stdin=False: [
            sys.executable,
            "-u",
            str(submission_dir / "main.py"),
        ]
    )
    sandbox._force_remove_container = lambda name: None  # type: ignore[method-assign]
    return sandbox


def _make_theory_item() -> dict[str, Any]:
    return {
        "id": "qa_ml_theory_01",
        "type": "theory",
        "topic_ids": ["T01"],
        "difficulty": 2,
        "question_md": "Explain the bias-variance tradeoff and L2 regularization.",
        "reference_answer_md": "Bias is systematic underfitting error; variance is sensitivity to training samples.",
        "rubric_id": "rubric_ml_bias_variance_01",
        "source": "E01",
    }


def _make_pure_code_rubric() -> dict[str, Any]:
    return {
        "rubric_id": "rubric_pure_square_01",
        "title": "Square Function",
        "question_type": "code",
        "total_points": 5,
        "criteria": [
            {
                "id": "c_square",
                "name": "Square Computation",
                "criterion_type": "code_test",
                "points": 5,
                "evaluation_method": "unit_tests",
                "expected_elements": ["Returns x * x for integers."],
                "code_tests": [
                    {
                        "test_id": "sq_pub_3",
                        "name": "Positive input",
                        "interface": "function",
                        "function_name": "square",
                        "args": [3],
                        "expected_output": 9,
                        "points": 2,
                        "visibility": "public",
                    },
                    {
                        "test_id": "sq_hid_neg",
                        "name": "Secret negative input",
                        "description": "Hidden negative check",
                        "interface": "function",
                        "function_name": "square",
                        "args": [-7],
                        "expected_output": 49,
                        "points": 3,
                        "visibility": "hidden",
                    },
                ],
            }
        ],
    }


def _make_pure_code_item() -> dict[str, Any]:
    return {
        "id": "qa_code_square_01",
        "type": "code_output",
        "topic_ids": ["T02"],
        "difficulty": 1,
        "question_md": "Write a Python function square(x) returning x * x.",
        "reference_answer_md": "def square(x): return x * x",
        "rubric_id": "rubric_pure_square_01",
        "source": "E02",
    }


def _make_factorial_item() -> dict[str, Any]:
    return {
        "id": "qa_code_factorial_01",
        "type": "code_output",
        "topic_ids": ["T02"],
        "difficulty": 2,
        "question_md": "Implement factorial(n) raising ValueError for negative integers.",
        "reference_answer_md": "Iterative or recursive factorial with ValueError on n < 0.",
        "rubric_id": "rubric_py_factorial_01",
        "source": "E03",
    }


def _make_hybrid_rubric() -> dict[str, Any]:
    return {
        "rubric_id": "rubric_hybrid_sum_01",
        "title": "Hybrid Sum List",
        "question_type": "mixed",
        "total_points": 10,
        "criteria": [
            {
                "id": "c_hybrid_main",
                "name": "Correctness and Explanation",
                "criterion_type": "code_test",
                "points": 10,
                "evaluation_method": "hybrid",
                "expected_elements": [
                    "Computes sum of positive values.",
                    "Explains O(n) loop clarity.",
                ],
                "code_tests": [
                    {
                        "test_id": "hyb_1",
                        "name": "Positive list",
                        "interface": "function",
                        "function_name": "sum_pos",
                        "args": [[1, -2, 3]],
                        "expected_output": 4,
                        "points": 6,
                        "visibility": "public",
                    }
                ],
            }
        ],
    }


def _ml_judge_json(c1: float, c2: float, c3: float) -> str:
    def _status(v: float, m: float) -> str:
        if v == m:
            return "correct"
        if v > 0:
            return "partial"
        return "incorrect"

    return json.dumps(
        {
            "criteria": [
                {
                    "criterion_id": "c1_definitions",
                    "awarded_points": c1,
                    "status": _status(c1, 4.0),
                    "explanation": "Internal note c1",
                    "correct_elements": ["Bias", "Variance"] if c1 > 0 else [],
                    "missing_elements": [] if c1 == 4.0 else ["Noise"],
                    "misconceptions": [],
                    "student_feedback": f"Awarded {c1}/4 for definitions.",
                },
                {
                    "criterion_id": "c2_tradeoff_complexity",
                    "awarded_points": c2,
                    "status": _status(c2, 3.0),
                    "explanation": "Internal note c2",
                    "correct_elements": ["U-shaped curve"] if c2 > 0 else [],
                    "missing_elements": [] if c2 == 3.0 else ["U-shape"],
                    "misconceptions": [],
                    "student_feedback": f"Awarded {c2}/3 for tradeoff.",
                },
                {
                    "criterion_id": "c3_regularization",
                    "awarded_points": c3,
                    "status": _status(c3, 3.0),
                    "explanation": "Internal note c3",
                    "correct_elements": ["Weight shrinkage"] if c3 > 0 else [],
                    "missing_elements": [] if c3 == 3.0 else ["Shrinkage"],
                    "misconceptions": [],
                    "student_feedback": f"Awarded {c3}/3 for regularization.",
                },
            ],
            "overall_feedback": "Evaluated against bias-variance rubric.",
        }
    )


class TestGradeAPIEndpoints(unittest.TestCase):
    """Tests for POST /v1/grade orchestration, validation, OpenAPI schema, and HTTP server."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())
        self.theory_item = _make_theory_item()
        self.code_item = _make_pure_code_item()
        self.factorial_item = _make_factorial_item()
        self.pure_code_rubric = _make_pure_code_rubric()
        self.hybrid_rubric = _make_hybrid_rubric()

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")

    def _call_grade(self, deps: Any, body: dict[str, Any] | bytes) -> tuple[int, dict[str, Any]]:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        return handle_grade_payload(raw, deps)

    def test_valid_theory_submission_correct_partial_incorrect_and_empty(self) -> None:
        llm = MockLLMClient(
            [
                _ml_judge_json(4.0, 3.0, 3.0),
                _ml_judge_json(2.0, 2.0, 1.5),
                _ml_judge_json(0.0, 0.0, 0.0),
            ]
        )
        deps = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            sandbox=_make_local_python_sandbox(),
            llm_client=llm,
        )

        # Correct
        status, res_ok = self._call_grade(
            deps,
            {
                "student_id": "stu_1",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias is systematic underfitting error, variance is sensitivity...",
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res_ok)
        self.assertEqual(res_ok["score"], 10.0)
        self.assertEqual(res_ok["max_score"], 10.0)
        self.assertEqual(len(res_ok["criteria"]), 3)
        self.assertFalse(res_ok["plagiarism"]["flag"])
        self.assertNotIn("match", res_ok["plagiarism"])

        # Partial credit
        status, res_part = self._call_grade(
            deps,
            {
                "student_id": "stu_2",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias relates to underfitting and L2 prevents overfitting.",
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res_part)
        self.assertEqual(res_part["score"], 5.5)

        # Incorrect
        status, res_bad = self._call_grade(
            deps,
            {
                "student_id": "stu_3",
                "item_id": self.theory_item["id"],
                "answer_text": "Random unrelated sentences about HTTP cookies.",
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res_bad)
        self.assertEqual(res_bad["score"], 0.0)

        # Empty answer -> 0.0 without calling LLM
        calls_before = len(llm.calls)
        status, res_empty = self._call_grade(
            deps,
            {
                "student_id": "stu_4",
                "item_id": self.theory_item["id"],
                "answer_text": "   ",
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res_empty)
        self.assertEqual(res_empty["score"], 0.0)
        self.assertEqual(len(llm.calls), calls_before)

    def test_valid_code_submission_and_hidden_tests_not_exposed(self) -> None:
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )

        # Passes public (2 pts), fails hidden (3 pts)
        partial_code = "def square(x):\n    return x * 3 if x > 0 else 0\n"
        status, res = self._call_grade(
            deps,
            {
                "student_id": "stu_code_1",
                "item_id": self.code_item["id"],
                "answer_code": partial_code,
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res)
        self.assertEqual(res["score"], 2.0)
        self.assertEqual(res["max_score"], 5.0)

        serialized = json.dumps(res)
        self.assertNotIn("sq_hid_neg", serialized)
        self.assertNotIn("Secret negative input", serialized)
        self.assertNotIn("49", serialized)
        self.assertNotIn("-7", serialized)

        # Correct code -> 5/5
        status2, res2 = self._call_grade(
            deps,
            {
                "student_id": "stu_code_2",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x):\n    return x * x\n",
            },
        )
        self.assertEqual(status2, 200)
        self._assert_matches_openapi(res2)
        self.assertEqual(res2["score"], 5.0)

        # Empty code -> 0/5
        status3, res3 = self._call_grade(
            deps,
            {
                "student_id": "stu_code_3",
                "item_id": self.code_item["id"],
                "answer_code": "",
            },
        )
        self.assertEqual(status3, 200)
        self._assert_matches_openapi(res3)
        self.assertEqual(res3["score"], 0.0)

    def test_request_validation_and_error_responses(self) -> None:
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )

        # Malformed JSON
        status, body = self._call_grade(deps, b"{bad json")
        self.assertEqual(status, 400)
        self.assertIn("error", body)

        # Missing / blank student_id
        status, _ = self._call_grade(deps, {"item_id": self.code_item["id"], "answer_code": "x=1"})
        self.assertEqual(status, 400)
        status, _ = self._call_grade(
            deps, {"student_id": "  ", "item_id": self.code_item["id"], "answer_code": "x=1"}
        )
        self.assertEqual(status, 400)

        # Missing both item and item_id
        status, _ = self._call_grade(deps, {"student_id": "stu_1", "answer_code": "x=1"})
        self.assertEqual(status, 400)

        # Unknown item_id -> 404
        status, _ = self._call_grade(
            deps, {"student_id": "stu_1", "item_id": "nonexistent_item", "answer_code": "x=1"}
        )
        self.assertEqual(status, 404)

        # Invalid rubric -> 422
        bad_rubric = {"rubric_id": "bad_r", "total_points": 5, "criteria": []}
        status, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_1",
                "item_id": "q_inline",
                "answer_code": "x=1",
                "rubric": bad_rubric,
            },
        )
        self.assertEqual(status, 422)

    def test_sandbox_execution_error_returns_503_not_fabricated_zero(self) -> None:
        failing_sandbox = MagicMock(spec=DockerPythonSandbox)
        failing_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SANDBOX_ERROR,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=2,
            error_type="SandboxUnavailableError",
            error_message="Docker not found",
        )
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=failing_sandbox,
        )
        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_1",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x): return x * x",
            },
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "provider_unavailable")
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_llm_provider_error_and_missing_provider_return_503(self) -> None:
        # Missing LLM client on theory item
        deps_no_llm = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            llm_client=None,
        )
        status, body = self._call_grade(
            deps_no_llm,
            {
                "student_id": "stu_1",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias is underfitting.",
            },
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "provider_unavailable")

        # LLM provider timeout
        timeout_llm = MockLLMClient([TimeoutError("timed out")])
        deps_timeout = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            llm_client=timeout_llm,
        )
        status2, body2 = self._call_grade(
            deps_timeout,
            {
                "student_id": "stu_1",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias is underfitting.",
            },
        )
        self.assertEqual(status2, 503)
        self.assertEqual(body2["error"]["code"], "provider_unavailable")

        # Malformed LLM JSON -> 502 upstream_model_error
        bad_json_llm = MockLLMClient(["not json", "still not json", "bad"])
        deps_bad_json = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            llm_client=bad_json_llm,
        )
        status3, body3 = self._call_grade(
            deps_bad_json,
            {
                "student_id": "stu_1",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias is underfitting.",
            },
        )
        self.assertEqual(status3, 502)
        self.assertEqual(body3["error"]["code"], "upstream_model_error")

    def test_plagiarism_detection_scoping_and_peer_privacy(self) -> None:
        item_q2 = {
            "id": "qa_code_square_02",
            "type": "code_output",
            "topic_ids": ["T02"],
            "difficulty": 1,
            "question_md": "Write square(x) for question 2.",
            "reference_answer_md": "def square(x): return x * x",
            "rubric_id": "rubric_pure_square_01",
            "source": "E02",
        }
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item, item_q2["id"]: item_q2},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )

        copied_code = (
            "def square(x):\n"
            "    if not isinstance(x, (int, float)):\n"
            "        raise TypeError('number required')\n"
            "    total = 0\n"
            "    total += x * x\n"
            "    return total\n"
        )

        # First student on Q1 -> no prior submissions
        s1_status, r1 = self._call_grade(
            deps,
            {"student_id": "secret_peer_alice", "item_id": self.code_item["id"], "answer_code": copied_code},
        )
        self.assertEqual(s1_status, 200)
        self.assertFalse(r1["plagiarism"]["flag"])
        self.assertEqual(r1["plagiarism"]["similarity"], 0.0)

        # Second student on DIFFERENT question Q2 with identical code -> NOT compared across questions!
        s2_status, r2 = self._call_grade(
            deps,
            {"student_id": "stu_q2", "item_id": item_q2["id"], "answer_code": copied_code},
        )
        self.assertEqual(s2_status, 200)
        self.assertFalse(r2["plagiarism"]["flag"])
        self.assertEqual(r2["plagiarism"]["similarity"], 0.0)

        # Third student on SAME question Q1 with renamed-variable copy -> flagged, NO peer ID exposed!
        renamed_copy = (
            "def square(val):\n"
            "    if not isinstance(val, (int, float)):\n"
            "        raise TypeError('number required')\n"
            "    acc = 0\n"
            "    acc += val * val\n"
            "    return acc\n"
        )
        s3_status, r3 = self._call_grade(
            deps,
            {"student_id": "stu_bob", "item_id": self.code_item["id"], "answer_code": renamed_copy},
        )
        self.assertEqual(s3_status, 200)
        self._assert_matches_openapi(r3)
        self.assertTrue(r3["plagiarism"]["flag"])
        self.assertEqual(r3["plagiarism"]["similarity"], 1.0)
        self.assertNotIn("match", r3["plagiarism"])
        self.assertNotIn("secret_peer_alice", json.dumps(r3))

    def test_hybrid_and_mixed_rubric_no_double_counting_and_max_cap(self) -> None:
        # 1. Mixed rubric (example_python_factorial.json: 8 unit_tests + 2 llm_semantic = 10)
        factorial_llm = MockLLMClient(
            [
                json.dumps(
                    {
                        "criteria": [
                            {
                                "criterion_id": "c3_code_quality",
                                "awarded_points": 2.0,
                                "status": "correct",
                                "explanation": "Clean O(n) loop.",
                                "correct_elements": ["O(n) loop"],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Clean O(n) iterative implementation.",
                            }
                        ],
                        "overall_feedback": "Clean code.",
                    }
                )
            ]
        )
        deps_fact = build_dependencies(
            items={self.factorial_item["id"]: self.factorial_item},
            sandbox=_make_local_python_sandbox(),
            llm_client=factorial_llm,
        )
        fact_code = (
            "def factorial(n):\n"
            "    if n < 0:\n"
            "        raise ValueError('neg')\n"
            "    res = 1\n"
            "    for i in range(2, n + 1):\n"
            "        res *= i\n"
            "    return res\n"
        )
        status, res_fact = self._call_grade(
            deps_fact,
            {
                "student_id": "stu_fact",
                "item_id": self.factorial_item["id"],
                "answer_code": fact_code,
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(res_fact)
        self.assertEqual(res_fact["score"], 10.0)
        self.assertEqual(res_fact["max_score"], 10.0)
        self.assertEqual(len(res_fact["criteria"]), 3)

        # 2. Hybrid single criterion (10 max: 6 from code_tests + up to 4 remaining for LLM)
        hybrid_llm = MockLLMClient(
            [
                json.dumps(
                    {
                        "criteria": [
                            {
                                "criterion_id": "c_hybrid_main",
                                "awarded_points": 4.0,
                                "status": "correct",
                                "explanation": "Clear O(n) loop.",
                                "correct_elements": ["O(n) clarity"],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Clear explanation.",
                            }
                        ],
                        "overall_feedback": "Great.",
                    }
                )
            ]
        )
        deps_hyb = build_dependencies(
            rubrics={self.hybrid_rubric["rubric_id"]: self.hybrid_rubric},
            sandbox=_make_local_python_sandbox(),
            llm_client=hybrid_llm,
        )
        status_h, res_hyb = self._call_grade(
            deps_hyb,
            {
                "student_id": "stu_hyb",
                "item": {
                    "id": "qa_hyb_1",
                    "type": "code_output",
                    "topic_ids": ["T02"],
                    "difficulty": 1,
                    "question_md": "Implement sum_pos(xs).",
                    "reference_answer_md": "Sum positive numbers.",
                    "rubric_id": self.hybrid_rubric["rubric_id"],
                    "source": "E04",
                },
                "answer_code": "def sum_pos(xs):\n    return sum(x for x in xs if x > 0)\n",
            },
        )
        self.assertEqual(status_h, 200)
        self._assert_matches_openapi(res_hyb)
        self.assertEqual(res_hyb["score"], 10.0)
        self.assertLessEqual(res_hyb["score"], res_hyb["max_score"])
        # Verify LLM was scoped to max_points = 4.0 (remaining budget), NOT 10.0!
        self.assertIn('"max_points": 4.0', hybrid_llm.calls[0]["user_prompt"])

    def test_concurrent_and_repeated_requests_repository_integrity(self) -> None:
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )

        def _invoke(idx: int) -> tuple[int, dict[str, Any]]:
            # Repeated student IDs (stu_0..stu_4 repeated twice)
            student_id = f"stu_{idx % 5}"
            payload = json.dumps(
                {
                    "student_id": student_id,
                    "item_id": self.code_item["id"],
                    "answer_code": "def square(x):\n    return x * x\n",
                }
            ).encode("utf-8")
            return handle_grade_payload(payload, deps)

        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(_invoke, range(10)))

        for status_code, data in outcomes:
            self.assertEqual(status_code, 200)
            self._assert_matches_openapi(data)
            self.assertEqual(data["score"], 5.0)

        # Deduplicated to 5 unique students in repository
        self.assertEqual(deps.submission_repository.count(), 5)

    def test_http_handler_routing_and_headers(self) -> None:
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )
        handler_cls = create_http_handler(deps)

        def _dispatch(
            method: str,
            path: str,
            body: bytes = b"",
            headers: dict[str, str] | None = None,
        ) -> tuple[int, dict[str, Any]]:
            handler = handler_cls.__new__(handler_cls)
            handler.path = path
            handler.command = method
            handler.request_version = "HTTP/1.1"
            handler.rfile = io.BytesIO(body)
            handler.wfile = io.BytesIO()
            msg = Message()
            for k, v in (headers or {}).items():
                msg[k] = v
            handler.headers = msg
            recorded: dict[str, Any] = {"status": None}

            def _send_response(code: int, message: str | None = None) -> None:
                recorded["status"] = code

            handler.send_response = _send_response  # type: ignore[method-assign]
            handler.send_header = lambda k, v: None  # type: ignore[method-assign]
            handler.end_headers = lambda: None  # type: ignore[method-assign]

            if method == "GET":
                handler.do_GET()
            else:
                handler.do_POST()
            return recorded["status"], json.loads(handler.wfile.getvalue().decode("utf-8"))

        status_h, body_h = _dispatch("GET", "/health")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")

        status_404, _ = _dispatch("POST", "/v1/unknown", b"{}", {"Content-Length": "2"})
        self.assertEqual(status_404, 404)

        status_no_len, _ = _dispatch("POST", "/v1/grade", b"{}")
        self.assertEqual(status_no_len, 400)

        req_bytes = json.dumps(
            {
                "student_id": "stu_http",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x):\n    return x * x\n",
            }
        ).encode("utf-8")
        status_ok, body_ok = _dispatch(
            "POST",
            "/v1/grade",
            req_bytes,
            {"Content-Length": str(len(req_bytes))},
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertEqual(body_ok["score"], 5.0)

    def test_live_http_server_tcp_roundtrip(self) -> None:
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )
        try:
            server = create_http_server(deps, host="127.0.0.1", port=0)
        except PermissionError as exc:
            self.skipTest(f"Local TCP socket bind blocked by environment: {exc}")

        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest(f"Local TCP loopback blocked by environment: {exc.reason}")
                raise

            payload = json.dumps(
                {
                    "student_id": "stu_tcp",
                    "item_id": self.code_item["id"],
                    "answer_code": "def square(x):\n    return x * x\n",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/grade",
                data=payload,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self._assert_matches_openapi(data)
                self.assertEqual(data["score"], 5.0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
