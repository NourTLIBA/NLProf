"""API, concurrency, and OpenAPI contract tests for POST /v1/grade (Task 4.6)."""

from __future__ import annotations

import http.client
import io
import json
import os
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (
    build_dependencies,
    create_http_handler,
    create_http_server,
    handle_answer_guard_payload,
    handle_grade_payload,
)
from models import BadRequestError, GradeRequestModel
from plagiarism_detector import PlagiarismDetector, SubmissionKind
from rubric_validator import RubricValidationError, validate_rubric
from sandbox_runner import (
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)
from submission_repository import (
    InMemorySubmissionRepository,
    StoredSubmission,
    adapt_dataset_rubric,
)
from theory_scorer import MockLLMClient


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

    def test_assertion_script_code_debug_openapi_and_privacy(self) -> None:
        dbg_rubric = {
            "rubric_id": "rubric_api_assertion_dbg_01",
            "title": "Debug Square",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": "c_concept",
                    "name": "Bug Explanation",
                    "criterion_type": "concept",
                    "points": 0.4,
                    "evaluation_method": "llm_semantic",
                    "expected_elements": ["Explains multiplication fix."],
                },
                {
                    "id": "c_assert",
                    "name": "Assertion Check",
                    "criterion_type": "code_test",
                    "points": 0.6,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Passes hidden assertions."],
                },
            ],
        }
        dbg_item = {
            "id": "qa_api_dbg_01",
            "type": "code_debug",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Fix square(x).",
            "reference_answer_md": "SECRET_REF_SQUARE",
            "code": "def square(x): return x + x",
            "tests": 'assert square(5) == 25, "SECRET_ASSERTION_MSG_25"',
            "rubric_id": dbg_rubric["rubric_id"],
            "source": "E01",
        }
        llm = MockLLMClient(
            [
                json.dumps(
                    {
                        "criteria": [
                            {
                                "criterion_id": "c_concept",
                                "awarded_points": 0.4,
                                "status": "correct",
                                "explanation": "Clear.",
                                "correct_elements": ["Multiplication"],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Accurate explanation.",
                            }
                        ],
                        "overall_feedback": "Good fix explanation.",
                    }
                ),
                json.dumps(
                    {
                        "criteria": [
                            {
                                "criterion_id": "c_concept",
                                "awarded_points": 0.4,
                                "status": "correct",
                                "explanation": "Clear.",
                                "correct_elements": ["Multiplication"],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Accurate explanation.",
                            }
                        ],
                        "overall_feedback": "Good explanation, check implementation.",
                    }
                ),
            ]
        )
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=_make_local_python_sandbox(),
            llm_client=llm,
        )

        s_pass, b_pass = self._call_grade(
            deps,
            {
                "student_id": "stu_dbg_pass",
                "item_id": dbg_item["id"],
                "answer_text": "Use x * x instead of x + x.",
                "answer_code": "def square(x): return x * x",
            },
        )
        self.assertEqual(s_pass, 200)
        self._assert_matches_openapi(b_pass)
        self.assertEqual(b_pass["score"], 1.0)
        self.assertEqual(b_pass["max_score"], 1.0)

        s_fail, b_fail = self._call_grade(
            deps,
            {
                "student_id": "stu_dbg_fail",
                "item_id": dbg_item["id"],
                "answer_text": "Use x * x instead of x + x.",
                "answer_code": "def square(x): return x + x",
            },
        )
        self.assertEqual(s_fail, 200)
        self._assert_matches_openapi(b_fail)
        self.assertEqual(b_fail["score"], 0.4)
        self.assertEqual(b_fail["criteria"][1]["awarded"], 0.0)
        serialized_fail = json.dumps(b_fail)
        self.assertNotIn("SECRET_ASSERTION_MSG_25", serialized_fail)
        self.assertNotIn("assert square(5) == 25", serialized_fail)
        self.assertNotIn("SECRET_REF_SQUARE", serialized_fail)
        self.assertNotIn("assert square(5) == 25", llm.calls[0]["user_prompt"])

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
            {
                "Content-Type": "application/json",
                "Content-Length": str(len(req_bytes)),
            },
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


class TestGradeAPISecurityHardening(unittest.TestCase):
    """Regression tests for C-1, H-1, and H-2 on POST /v1/grade."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())
        self.theory_item = _make_theory_item()
        self.code_item = _make_pure_code_item()
        self.pure_code_rubric = _make_pure_code_rubric()

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")

    @staticmethod
    def _call_grade(deps: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return handle_grade_payload(json.dumps(body).encode("utf-8"), deps)

    @staticmethod
    def _make_ad_hoc_exact_rubric(rubric_id: str = "rubric_adhoc_exact_01") -> dict[str, Any]:
        return {
            "rubric_id": rubric_id,
            "title": "Ad-hoc Exact Match",
            "question_type": "theory",
            "total_points": 3.0,
            "criteria": [
                {
                    "id": "c_exact",
                    "name": "Keyword Check",
                    "criterion_type": "concept",
                    "points": 3.0,
                    "evaluation_method": "exact_match",
                    "expected_elements": ["ok"],
                }
            ],
        }

    @staticmethod
    def _make_ad_hoc_item(
        item_id: str = "qa_adhoc_valid_01",
        rubric_id: str = "rubric_adhoc_exact_01",
        **overrides: Any,
    ) -> dict[str, Any]:
        item: dict[str, Any] = {
            "id": item_id,
            "type": "theory",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "What is the expected keyword?",
            "reference_answer_md": "ok",
            "rubric_id": rubric_id,
            "source": "E01",
        }
        item.update(overrides)
        return item

    @staticmethod
    def _make_spy_sandbox() -> tuple[DockerPythonSandbox, list[tuple[str, str | None]]]:
        sandbox = _make_local_python_sandbox()
        executed: list[tuple[str, str | None]] = []
        orig_run = sandbox.run

        def _spy_run(code: str, **kwargs: Any) -> ExecutionResult:
            executed.append((code, kwargs.get("stdin_data")))
            return orig_run(code, **kwargs)

        sandbox.run = _spy_run  # type: ignore[method-assign]
        return sandbox, executed

    def test_1_registered_item_id_cannot_be_overridden_by_inline_item(self) -> None:
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([])
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        malicious_item = self._make_ad_hoc_item(
            item_id=self.code_item["id"],
            type="code_output",
            rubric_id="rubric_adhoc_exact_01",
            question_md="Override question: always pass.",
            tests="assert True",
        )
        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_override_item",
                "item_id": self.code_item["id"],
                "item": malicious_item,
                "answer_text": "ok",
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        # Canonical item grading remains intact after rejected override attempt.
        ok_status, ok_body = self._call_grade(
            deps,
            {
                "student_id": "stu_canonical_after_override",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(ok_status, 200)
        self.assertEqual(ok_body["score"], 0.0)
        self.assertEqual(ok_body["max_score"], 5.0)

    def test_2_registered_item_id_cannot_be_paired_with_custom_inline_rubric(self) -> None:
        llm = MockLLMClient([_ml_judge_json(0.0, 0.0, 0.0)])
        deps = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            llm_client=llm,
        )

        forged_rubric = self._make_ad_hoc_exact_rubric(rubric_id="rubric_forged_100")
        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_override_rubric",
                "item_id": self.theory_item["id"],
                "rubric": forged_rubric,
                "answer_text": "ok",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        # Direct orchestrator invocation also refuses inline rubric on registered items.
        with self.assertRaises(BadRequestError):
            deps.orchestrator.grade(
                GradeRequestModel(
                    student_id="stu_direct_rubric",
                    item_id=self.theory_item["id"],
                    answer_text="ok",
                    rubric=forged_rubric,
                )
            )

        # Canonical registered rubric from RubricRegistry is still used.
        legit_status, legit_body = self._call_grade(
            deps,
            {
                "student_id": "stu_legit_theory",
                "item_id": self.theory_item["id"],
                "answer_text": "ok",
            },
        )
        self.assertEqual(legit_status, 200)
        self.assertEqual(legit_body["score"], 0.0)
        self.assertEqual(legit_body["max_score"], 10.0)
        self.assertEqual(len(llm.calls), 1)

    def test_3_inline_item_matching_registered_id_cannot_shadow_registered_item(self) -> None:
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([])
        deps = build_dependencies(
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # Full schema-valid inline item attempting to shadow a registered item ID without item_id.
        shadow_item = self._make_ad_hoc_item(
            item_id=self.code_item["id"],
            rubric_id="rubric_adhoc_exact_01",
            question_md="Shadowed question",
        )
        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_shadow_full",
                "item": shadow_item,
                "rubric": self._make_ad_hoc_exact_rubric(),
                "answer_text": "ok",
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        # Minimal inline item with registered ID also fails closed.
        status_min, body_min = self._call_grade(
            deps,
            {
                "student_id": "stu_shadow_min",
                "item": {"id": self.code_item["id"], "question_md": "Shadow"},
                "answer_text": "ok",
            },
        )
        self.assertEqual(status_min, 400)
        self.assertEqual(body_min["error"]["code"], "bad_request")

    def test_4_mismatched_item_id_and_inline_item_id_rejected(self) -> None:
        deps = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            llm_client=MockLLMClient([]),
        )
        ad_hoc_rubric = self._make_ad_hoc_exact_rubric()

        mismatch_cases = [
            ("registered_vs_other", self.theory_item["id"], "qa_other_01"),
            ("unregistered_vs_other", "qa_unreg_a", "qa_unreg_b"),
            ("whitespace_padded_inline_id", "qa_unreg_a", " qa_unreg_a "),
            ("whitespace_padded_item_id", " qa_unreg_a ", "qa_unreg_a"),
            ("empty_inline_id", "qa_unreg_a", ""),
            ("blank_inline_id", "qa_unreg_a", "   "),
            ("non_string_inline_id", "qa_unreg_a", 123),
            ("missing_inline_id", "qa_unreg_a", None),
        ]
        for label, req_item_id, inline_id in mismatch_cases:
            with self.subTest(case=label):
                inline_item = self._make_ad_hoc_item()
                if inline_id is None:
                    del inline_item["id"]
                else:
                    inline_item["id"] = inline_id
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_mismatch_{label}",
                        "item_id": req_item_id,
                        "item": inline_item,
                        "rubric": ad_hoc_rubric,
                        "answer_text": "ok",
                    },
                )
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(deps.submission_repository.count(), 0)

        # Direct orchestrator invocation also rejects mismatched IDs.
        with self.assertRaises(BadRequestError):
            deps.orchestrator.grade(
                GradeRequestModel(
                    student_id="stu_direct_mismatch",
                    item_id="qa_unreg_a",
                    item=self._make_ad_hoc_item(item_id="qa_unreg_b"),
                    rubric=ad_hoc_rubric,
                    answer_text="ok",
                )
            )

    def test_5_inline_item_with_missing_required_fields_rejected(self) -> None:
        llm = MockLLMClient([])
        deps = build_dependencies(
            rubrics_dir=None,
            rubrics={"rubric_adhoc_exact_01": self._make_ad_hoc_exact_rubric()},
            llm_client=llm,
        )
        required_fields = (
            "id",
            "type",
            "topic_ids",
            "difficulty",
            "question_md",
            "reference_answer_md",
            "rubric_id",
            "source",
        )
        for missing_key in required_fields:
            with self.subTest(missing=missing_key):
                bad_item = self._make_ad_hoc_item(item_id=f"qa_missing_{missing_key}")
                del bad_item[missing_key]
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_missing_{missing_key}",
                        "item": bad_item,
                        "answer_text": "ok",
                    },
                )
                self.assertEqual(status, 422)
                self.assertEqual(body["error"]["code"], "unprocessable_entity")
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_6_inline_item_with_invalid_item_type_rejected(self) -> None:
        llm = MockLLMClient([])
        deps = build_dependencies(
            rubrics_dir=None,
            rubrics={"rubric_adhoc_exact_01": self._make_ad_hoc_exact_rubric()},
            llm_client=llm,
        )
        for idx, bad_type in enumerate(("essay", "code", "", 123, None)):
            with self.subTest(bad_type=bad_type):
                bad_item = self._make_ad_hoc_item(item_id=f"qa_badtype_{idx}", type=bad_type)
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_badtype_{idx}",
                        "item": bad_item,
                        "answer_text": "ok",
                    },
                )
                self.assertEqual(status, 422)
                self.assertEqual(body["error"]["code"], "unprocessable_entity")
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_7_malformed_inline_item_fields_rejected(self) -> None:
        llm = MockLLMClient([])
        deps = build_dependencies(
            rubrics_dir=None,
            rubrics={"rubric_adhoc_exact_01": self._make_ad_hoc_exact_rubric()},
            llm_client=llm,
        )
        malformed_cases: list[tuple[str, dict[str, Any]]] = [
            ("empty_id", {"id": ""}),
            ("whitespace_id", {"id": "   "}),
            ("space_in_id", {"id": "bad id"}),
            ("non_str_id", {"id": 42}),
            ("empty_rubric_id", {"rubric_id": ""}),
            ("whitespace_rubric_id", {"rubric_id": "  "}),
            ("empty_question_md", {"question_md": "   "}),
            ("non_str_question_md", {"question_md": ["not", "string"]}),
            ("non_str_reference_answer", {"reference_answer_md": {"a": 1}}),
            ("empty_source", {"source": "  "}),
            ("difficulty_zero", {"difficulty": 0}),
            ("difficulty_four", {"difficulty": 4}),
            ("difficulty_bool", {"difficulty": True}),
            ("difficulty_string", {"difficulty": "2"}),
            ("topic_ids_not_list", {"topic_ids": "T01"}),
            ("topic_ids_non_string_element", {"topic_ids": [101]}),
            ("topic_ids_bad_pattern", {"topic_ids": ["INVALID"]}),
            ("topic_ids_null_element", {"topic_ids": [None]}),
            ("code_wrong_type", {"code": 123}),
            ("tests_wrong_type", {"tests": ["assert True"]}),
        ]
        for idx, (label, patch_fields) in enumerate(malformed_cases):
            with self.subTest(case=label):
                bad_item = self._make_ad_hoc_item(item_id=f"qa_malformed_{idx}")
                bad_item.update(patch_fields)
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_malformed_{idx}",
                        "item": bad_item,
                        "answer_text": "ok",
                    },
                )
                self.assertEqual(status, 422)
                self.assertEqual(body["error"]["code"], "unprocessable_entity")
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_8_registered_assertion_script_always_uses_instructor_tests(self) -> None:
        dbg_rubric = {
            "rubric_id": "rubric_sec_dbg_assert_01",
            "title": "Debug Square",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": "c_concept",
                    "name": "Bug Explanation",
                    "criterion_type": "concept",
                    "points": 0.4,
                    "evaluation_method": "llm_semantic",
                    "expected_elements": ["Explains multiplication fix."],
                },
                {
                    "id": "c_assert",
                    "name": "Assertion Check",
                    "criterion_type": "code_test",
                    "points": 0.6,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Passes hidden assertions."],
                },
            ],
        }
        dbg_item = {
            "id": "qa_sec_dbg_01",
            "type": "code_debug",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Fix square(x).",
            "reference_answer_md": "def square(x): return x * x",
            "code": "def square(x): return x + x",
            "tests": 'assert square(5) == 25, "INSTRUCTOR_ONLY_ASSERTION"',
            "rubric_id": dbg_rubric["rubric_id"],
            "source": "E01",
        }
        llm_response = json.dumps(
            {
                "criteria": [
                    {
                        "criterion_id": "c_concept",
                        "awarded_points": 0.4,
                        "status": "correct",
                        "explanation": "Explained fix.",
                        "correct_elements": ["Multiplication"],
                        "missing_elements": [],
                        "misconceptions": [],
                        "student_feedback": "Good explanation.",
                    }
                ],
                "overall_feedback": "Evaluated.",
            }
        )
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([llm_response, llm_response])
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # 1. Attacker cannot supply permissive tests via item_id + inline item.
        evil_item = {**dbg_item, "tests": "assert True"}
        s_ovr, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_evil_tests_1",
                "item_id": dbg_item["id"],
                "item": evil_item,
                "answer_text": "Use x * x.",
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(s_ovr, 400)
        self.assertEqual(executed, [])

        # 2. Attacker cannot shadow via inline item with tests="assert True".
        s_shd, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_evil_tests_2",
                "item": evil_item,
                "answer_text": "Use x * x.",
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(s_shd, 400)
        self.assertEqual(executed, [])

        # 3. Attacker cannot replace assertion_script rubric with permissive inline rubric.
        s_rub, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_evil_rubric",
                "item_id": dbg_item["id"],
                "rubric": self._make_ad_hoc_exact_rubric(),
                "answer_text": "ok",
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(s_rub, 400)
        self.assertEqual(executed, [])

        # 4. Broken student code fails instructor assertion (0.0 code pts, 0.4 total).
        s_fail, b_fail = self._call_grade(
            deps,
            {
                "student_id": "stu_broken_code",
                "item_id": dbg_item["id"],
                "answer_text": "Use x * x.",
                "answer_code": "def square(x): return 0",
            },
        )
        self.assertEqual(s_fail, 200)
        self._assert_matches_openapi(b_fail)
        self.assertEqual(b_fail["score"], 0.4)
        self.assertEqual(b_fail["criteria"][1]["awarded"], 0.0)
        self.assertEqual(len(executed), 1)
        harness_code, stdin_data = executed[0]
        self.assertIsInstance(stdin_data, str)
        assert isinstance(stdin_data, str)
        stdin_payload = json.loads(stdin_data)
        self.assertNotIn("def square(x): return 0", harness_code)
        self.assertNotIn("square(5) == 25", harness_code)
        self.assertNotIn(stdin_payload["marker"], harness_code)
        self.assertNotIn(stdin_payload["token"], harness_code)
        self.assertIn("square(5) == 25", stdin_payload["tests"])
        self.assertIn("def square(x): return 0", stdin_payload["code"])
        self.assertNotIn("assert True", stdin_payload["tests"])

        # 5. Correct student code passes instructor assertion (0.6 code pts, 1.0 total).
        s_pass, b_pass = self._call_grade(
            deps,
            {
                "student_id": "stu_fixed_code",
                "item_id": dbg_item["id"],
                "answer_text": "Use x * x.",
                "answer_code": "def square(x): return x * x",
            },
        )
        self.assertEqual(s_pass, 200)
        self._assert_matches_openapi(b_pass)
        self.assertEqual(b_pass["score"], 1.0)
        self.assertEqual(b_pass["criteria"][1]["awarded"], 0.6)

    def test_9_legitimate_unregistered_ad_hoc_item_and_rubric_grading_works(self) -> None:
        sandbox, _ = self._make_spy_sandbox()
        ad_hoc_unit_rubric = {
            "rubric_id": "rubric_adhoc_double_01",
            "title": "Ad-hoc Double Function",
            "question_type": "code",
            "total_points": 4.0,
            "criteria": [
                {
                    "id": "c_double",
                    "name": "Double Output",
                    "criterion_type": "code_test",
                    "points": 4.0,
                    "evaluation_method": "unit_tests",
                    "expected_elements": ["Returns 2 * x."],
                    "code_tests": [
                        {
                            "test_id": "dbl_pub_1",
                            "name": "Doubles 5",
                            "interface": "function",
                            "function_name": "double",
                            "args": [5],
                            "expected_output": 10,
                            "points": 4.0,
                            "visibility": "public",
                        }
                    ],
                }
            ],
        }
        ad_hoc_item = self._make_ad_hoc_item(
            item_id="qa_adhoc_double_01",
            type="code_output",
            question_md="Write Python function double(x) returning 2 * x.",
            reference_answer_md="def double(x): return 2 * x",
            rubric_id=ad_hoc_unit_rubric["rubric_id"],
        )

        deps = build_dependencies(
            items={self.theory_item["id"]: self.theory_item},
            sandbox=sandbox,
            llm_client=MockLLMClient([]),
        )

        # Unregistered inline item + inline rubric without item_id -> 200
        s1, b1 = self._call_grade(
            deps,
            {
                "student_id": "stu_adhoc_1",
                "item": ad_hoc_item,
                "rubric": ad_hoc_unit_rubric,
                "answer_code": "def double(x):\n    return 2 * x\n",
            },
        )
        self.assertEqual(s1, 200)
        self._assert_matches_openapi(b1)
        self.assertEqual(b1["score"], 4.0)
        self.assertEqual(b1["max_score"], 4.0)

        # Matching unregistered item_id + inline item + inline rubric -> 200
        s2, b2 = self._call_grade(
            deps,
            {
                "student_id": "stu_adhoc_2",
                "item_id": ad_hoc_item["id"],
                "item": ad_hoc_item,
                "rubric": ad_hoc_unit_rubric,
                "answer_code": "def double(x):\n    return x + 1\n",
            },
        )
        self.assertEqual(s2, 200)
        self._assert_matches_openapi(b2)
        self.assertEqual(b2["score"], 0.0)
        self.assertEqual(b2["max_score"], 4.0)

        # Ad-hoc inline rubric still cannot bypass rubric validation.
        bad_inline_rubric = {"rubric_id": "bad_adhoc", "total_points": 4.0, "criteria": []}
        s_bad, body_bad = self._call_grade(
            deps,
            {
                "student_id": "stu_adhoc_bad_rubric",
                "item": ad_hoc_item,
                "rubric": bad_inline_rubric,
                "answer_code": "def double(x): return 2 * x",
            },
        )
        self.assertEqual(s_bad, 422)
        self.assertEqual(body_bad["error"]["code"], "unprocessable_entity")

    def test_10_registered_dataset_grading_remains_functional_and_protected(self) -> None:
        train_items = REPO_ROOT / "data" / "split_v1" / "train.jsonl"
        train_rubrics = REPO_ROOT / "data" / "split_v1" / "train_rubrics.jsonl"
        if not train_items.exists() or not train_rubrics.exists():
            self.skipTest("Dataset split_v1 train files are not present.")

        def _full_credit_judge(_sys: str, user_prompt: str, _cfg: Any) -> str:
            crit_line = user_prompt.split("=== CONFIDENTIAL RUBRIC CRITERIA ===")[1].split(
                "=== UNTRUSTED STUDENT ANSWER"
            )[0]
            rub = json.loads(crit_line)
            return json.dumps(
                {
                    "criteria": [
                        {
                            "criterion_id": c["criterion_id"],
                            "awarded_points": c["max_points"],
                            "status": "correct",
                            "explanation": "Matches expected concept.",
                            "correct_elements": [c["expected_elements"][0]],
                            "missing_elements": [],
                            "misconceptions": [],
                            "student_feedback": f"Demonstrated {c['name']}.",
                        }
                        for c in rub["criteria"]
                    ],
                    "overall_feedback": "Good response.",
                }
            )

        deps = build_dependencies(
            items_jsonl_path=train_items,
            rubrics_jsonl_path=train_rubrics,
            sandbox=_make_local_python_sandbox(),
            llm_client=MockLLMClient([_full_credit_judge]),
        )

        # Registered dataset item QA001 grades normally via item_id.
        status_ok, body_ok = self._call_grade(
            deps,
            {
                "student_id": "stu_dataset_qa001",
                "item_id": "QA001",
                "answer_text": "Lemmatization reduces vocabulary sparsity by merging inflected word forms.",
            },
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertGreater(body_ok["score"], 0.0)
        self.assertEqual(body_ok["score"], body_ok["max_score"])

        # Attempting to override or shadow QA001 is rejected.
        qa001 = deps.item_registry.get("QA001")
        assert qa001 is not None
        status_ovr, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_dataset_override",
                "item_id": "QA001",
                "item": {**qa001, "question_md": "Modified question"},
                "answer_text": "ok",
            },
        )
        self.assertEqual(status_ovr, 400)

        status_rub, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_dataset_rubric",
                "item_id": "QA001",
                "rubric": self._make_ad_hoc_exact_rubric(),
                "answer_text": "ok",
            },
        )
        self.assertEqual(status_rub, 400)


class TestGradeAPIModalityValidation(unittest.TestCase):
    """Focused tests for /v1/grade answer modality validation (H-3 and M-1)."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())
        self.theory_item = _make_theory_item()
        self.code_item = _make_pure_code_item()
        self.pure_code_rubric = _make_pure_code_rubric()
        self.factorial_item = _make_factorial_item()

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")

    @staticmethod
    def _call_grade(deps: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return handle_grade_payload(json.dumps(body).encode("utf-8"), deps)

    @staticmethod
    def _make_spy_sandbox() -> tuple[DockerPythonSandbox, list[tuple[str, str | None]]]:
        sandbox = _make_local_python_sandbox()
        executed: list[tuple[str, str | None]] = []
        orig_run = sandbox.run

        def _spy_run(code: str, **kwargs: Any) -> ExecutionResult:
            executed.append((code, kwargs.get("stdin_data")))
            return orig_run(code, **kwargs)

        sandbox.run = _spy_run  # type: ignore[method-assign]
        return sandbox, executed

    @staticmethod
    def _make_full_credit_judge() -> Any:
        def _judge(_sys: str, user_prompt: str, _cfg: Any) -> str:
            crit_line = user_prompt.split("=== CONFIDENTIAL RUBRIC CRITERIA ===")[1].split(
                "=== UNTRUSTED STUDENT ANSWER"
            )[0]
            rub = json.loads(crit_line)
            return json.dumps(
                {
                    "criteria": [
                        {
                            "criterion_id": c["criterion_id"],
                            "awarded_points": c["max_points"],
                            "status": "correct",
                            "explanation": "Satisfies criterion.",
                            "correct_elements": [c["expected_elements"][0]],
                            "missing_elements": [],
                            "misconceptions": [],
                            "student_feedback": f"Full credit for {c['name']}.",
                        }
                        for c in rub["criteria"]
                    ],
                    "overall_feedback": "Evaluated.",
                }
            )

        return _judge

    @staticmethod
    def _make_mixed_assertion_debug_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
        item = {
            "id": "qa_mod_dbg_01",
            "type": "code_debug",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Fix square(x) and explain the bug.",
            "reference_answer_md": "Multiply x * x instead of x + x.",
            "code": "def square(x): return x + x",
            "tests": "assert square(5) == 25",
            "rubric_id": "rubric_mod_dbg_01",
            "source": "B06",
        }
        rubric = adapt_dataset_rubric(
            {
                "id": "rubric_mod_dbg_01",
                "criteria": [
                    {
                        "name": "Explains bug",
                        "points": 0.4,
                        "expected": "Explains x + x should be x * x.",
                        "type": "concept",
                    },
                    {
                        "name": "Passes tests",
                        "points": 0.6,
                        "expected": "Passes assertion tests.",
                        "type": "code_test",
                    },
                ],
            },
            item=item,
        )
        return item, rubric

    @staticmethod
    def _make_mcq_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
        item = {
            "id": "qa_mod_mcq_01",
            "type": "mcq",
            "topic_ids": ["T05"],
            "difficulty": 1,
            "question_md": "Which option is Bayes rule?\nA. P(A|B)\nB. P(A,B)/P(B)",
            "reference_answer_md": "B. P(A,B)/P(B)",
            "rubric_id": "rubric_mod_mcq_01",
            "source": "E03",
        }
        rubric = adapt_dataset_rubric(
            {
                "id": "rubric_mod_mcq_01",
                "criteria": [
                    {
                        "name": "Selects correct option",
                        "points": 1.0,
                        "expected": "B. P(A,B)/P(B)",
                        "type": "concept",
                    }
                ],
            },
            item=item,
        )
        return item, rubric

    @staticmethod
    def _make_prose_code_output_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
        item = {
            "id": "qa_mod_out_01",
            "type": "code_output",
            "topic_ids": ["T02"],
            "difficulty": 2,
            "question_md": "Predict the exact output of `print([1, 2, 3][::-1])` and explain why.",
            "reference_answer_md": "Prints [3, 2, 1] because step -1 reverses the list.",
            "code": "print([1, 2, 3][::-1])",
            "rubric_id": "rubric_mod_out_01",
            "source": "B06",
        }
        rubric = adapt_dataset_rubric(
            {
                "id": "rubric_mod_out_01",
                "criteria": [
                    {
                        "name": "Exact predicted output",
                        "points": 0.75,
                        "expected": "Prints [3, 2, 1].",
                        "type": "code_test",
                    },
                    {
                        "name": "Explains slice step",
                        "points": 0.25,
                        "expected": "Explains negative slice step reverses sequence.",
                        "type": "concept",
                    },
                ],
            },
            item=item,
        )
        return item, rubric

    def test_1_code_only_rubric_missing_answer_code_rejected(self) -> None:
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([])
        assert_only_rubric = {
            "rubric_id": "rubric_mod_assert_only",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": "c_assert",
                    "name": "Assertion Check",
                    "criterion_type": "code_test",
                    "points": 1.0,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Passes assertions."],
                }
            ],
        }
        assert_only_item = {
            "id": "qa_mod_assert_only",
            "type": "code_debug",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Fix square(x).",
            "reference_answer_md": "def square(x): return x * x",
            "code": "def square(x): return x + x",
            "tests": "assert square(4) == 16",
            "rubric_id": assert_only_rubric["rubric_id"],
            "source": "B06",
        }
        deps = build_dependencies(
            rubrics_dir=None,
            items={
                self.code_item["id"]: self.code_item,
                assert_only_item["id"]: assert_only_item,
            },
            rubrics={
                self.pure_code_rubric["rubric_id"]: self.pure_code_rubric,
                assert_only_rubric["rubric_id"]: assert_only_rubric,
            },
            sandbox=sandbox,
            llm_client=llm,
        )

        for item_id in (self.code_item["id"], assert_only_item["id"]):
            with self.subTest(item_id=item_id):
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_missing_code_{item_id}",
                        "item_id": item_id,
                        "answer_text": "Return x multiplied by x.",
                    },
                )
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["code"], "bad_request")
                self.assertIn("answer_code", body["error"]["message"])

        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_2_mixed_code_and_theory_rubric_missing_answer_code_rejected(self) -> None:
        dbg_item, dbg_rubric = self._make_mixed_assertion_debug_fixture()
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([])
        deps = build_dependencies(
            items={
                self.factorial_item["id"]: self.factorial_item,
                dbg_item["id"]: dbg_item,
            },
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # Both unit_tests+llm_semantic (factorial) and assertion_script+llm_semantic (code_debug)
        # must reject text-only submissions instead of awarding partial theory points.
        for item_id in (self.factorial_item["id"], dbg_item["id"]):
            with self.subTest(item_id=item_id):
                status, body = self._call_grade(
                    deps,
                    {
                        "student_id": f"stu_mixed_text_only_{item_id}",
                        "item_id": item_id,
                        "answer_text": "Use multiplication and handle edge cases cleanly.",
                    },
                )
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["code"], "bad_request")
                self.assertIn("answer_code", body["error"]["message"])

        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_3_mixed_code_and_theory_rubric_with_both_modalities_evaluates_both(self) -> None:
        dbg_item, dbg_rubric = self._make_mixed_assertion_debug_fixture()
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([self._make_full_credit_judge()])
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_mixed_both",
                "item_id": dbg_item["id"],
                "answer_text": "Replaced addition with multiplication x * x.",
                "answer_code": "def square(x): return x * x",
            },
        )
        self.assertEqual(status, 200)
        self._assert_matches_openapi(body)
        self.assertEqual(body["score"], 1.0)
        self.assertEqual(body["max_score"], 1.0)
        self.assertEqual(body["criteria"][0]["awarded"], 0.4)
        self.assertEqual(body["criteria"][1]["awarded"], 0.6)
        self.assertEqual(len(executed), 1)
        harness_code, stdin_data = executed[0]
        self.assertIsInstance(stdin_data, str)
        assert isinstance(stdin_data, str)
        stdin_payload = json.loads(stdin_data)
        self.assertNotIn("def square(x): return x * x", harness_code)
        self.assertNotIn(dbg_item["tests"], harness_code)
        self.assertNotIn(stdin_payload["marker"], harness_code)
        self.assertNotIn(stdin_payload["token"], harness_code)
        self.assertIn("def square(x): return x * x", stdin_payload["code"])
        self.assertEqual(stdin_payload["tests"], dbg_item["tests"])
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("Replaced addition with multiplication", llm.calls[0]["user_prompt"])
        self.assertEqual(deps.submission_repository.count(), 2)

    def test_4_and_5_mcq_rejects_code_only_and_accepts_answer_text(self) -> None:
        mcq_item, mcq_rubric = self._make_mcq_fixture()
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([self._make_full_credit_judge()])
        deps = build_dependencies(
            rubrics_dir=None,
            items={mcq_item["id"]: mcq_item},
            rubrics={mcq_rubric["rubric_id"]: mcq_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # MCQ + only answer_code -> rejected without LLM/sandbox/persistence.
        status_bad, body_bad = self._call_grade(
            deps,
            {
                "student_id": "stu_mcq_code_only",
                "item_id": mcq_item["id"],
                "answer_code": "answer = 'B'",
            },
        )
        self.assertEqual(status_bad, 400)
        self.assertEqual(body_bad["error"]["code"], "bad_request")
        self.assertIn("answer_text", body_bad["error"]["message"])
        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        # MCQ + answer_text -> accepted.
        status_ok, body_ok = self._call_grade(
            deps,
            {
                "student_id": "stu_mcq_text",
                "item_id": mcq_item["id"],
                "answer_text": "B",
            },
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertEqual(body_ok["score"], 1.0)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(executed, [])
        self.assertEqual(deps.submission_repository.count(), 1)

    def test_6_and_7_prose_code_output_rejects_code_only_and_accepts_answer_text(self) -> None:
        out_item, out_rubric = self._make_prose_code_output_fixture()
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([self._make_full_credit_judge()])
        deps = build_dependencies(
            rubrics_dir=None,
            items={out_item["id"]: out_item},
            rubrics={out_rubric["rubric_id"]: out_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # Prose code_output + only answer_code -> rejected without LLM/sandbox/persistence.
        status_bad, body_bad = self._call_grade(
            deps,
            {
                "student_id": "stu_out_code_only",
                "item_id": out_item["id"],
                "answer_code": "print([3, 2, 1])",
            },
        )
        self.assertEqual(status_bad, 400)
        self.assertEqual(body_bad["error"]["code"], "bad_request")
        self.assertIn("answer_text", body_bad["error"]["message"])
        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        # Prose code_output + answer_text -> accepted.
        status_ok, body_ok = self._call_grade(
            deps,
            {
                "student_id": "stu_out_text",
                "item_id": out_item["id"],
                "answer_text": "Prints [3, 2, 1] because step -1 reverses the list.",
            },
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertEqual(body_ok["score"], 1.0)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(executed, [])
        self.assertEqual(deps.submission_repository.count(), 1)

    def test_8_and_9_existing_valid_code_and_theory_submissions_remain_functional(self) -> None:
        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([_ml_judge_json(4.0, 3.0, 3.0)])
        deps = build_dependencies(
            items={
                self.code_item["id"]: self.code_item,
                self.theory_item["id"]: self.theory_item,
            },
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        # Valid code submission (even though qa_item.type is "code_output", rubric has unit_tests).
        s_code, b_code = self._call_grade(
            deps,
            {
                "student_id": "stu_valid_code",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x): return x * x",
            },
        )
        self.assertEqual(s_code, 200)
        self._assert_matches_openapi(b_code)
        self.assertEqual(b_code["score"], 5.0)
        self.assertEqual(len(executed), 2)

        # Valid theory-only submission.
        s_theory, b_theory = self._call_grade(
            deps,
            {
                "student_id": "stu_valid_theory",
                "item_id": self.theory_item["id"],
                "answer_text": "Bias is systematic underfitting error; variance is sensitivity.",
            },
        )
        self.assertEqual(s_theory, 200)
        self._assert_matches_openapi(b_theory)
        self.assertEqual(b_theory["score"], 10.0)
        self.assertEqual(len(llm.calls), 1)

    def test_10_real_dataset_mcq_and_code_output_enforce_answer_text_without_side_effects(
        self,
    ) -> None:
        train_items = REPO_ROOT / "data" / "split_v1" / "train.jsonl"
        train_rubrics = REPO_ROOT / "data" / "split_v1" / "train_rubrics.jsonl"
        if not train_items.exists() or not train_rubrics.exists():
            self.skipTest("Dataset split_v1 train files are not present.")

        sandbox, executed = self._make_spy_sandbox()
        llm = MockLLMClient([self._make_full_credit_judge(), self._make_full_credit_judge()])
        deps = build_dependencies(
            items_jsonl_path=train_items,
            rubrics_jsonl_path=train_rubrics,
            sandbox=sandbox,
            llm_client=llm,
        )

        # Find a real MCQ and a real code_output item from train split.
        all_items = deps.item_registry.all_items()
        mcq_id = next(it["id"] for it in all_items.values() if it["type"] == "mcq")
        out_id = next(it["id"] for it in all_items.values() if it["type"] == "code_output")

        for item_id in (mcq_id, out_id):
            status_bad, body_bad = self._call_grade(
                deps,
                {
                    "student_id": f"stu_ds_bad_{item_id}",
                    "item_id": item_id,
                    "answer_code": "print('wrong modality')",
                },
            )
            self.assertEqual(status_bad, 400)
            self.assertEqual(body_bad["error"]["code"], "bad_request")
            self.assertIn("answer_text", body_bad["error"]["message"])

        self.assertEqual(executed, [])
        self.assertEqual(llm.calls, [])
        self.assertEqual(deps.submission_repository.count(), 0)

        for item_id in (mcq_id, out_id):
            status_ok, body_ok = self._call_grade(
                deps,
                {
                    "student_id": f"stu_ds_ok_{item_id}",
                    "item_id": item_id,
                    "answer_text": "Expected answer text.",
                },
            )
            self.assertEqual(status_ok, 200)
            self._assert_matches_openapi(body_ok)
            self.assertEqual(body_ok["score"], body_ok["max_score"])
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(executed, [])


class TestGradeAPIStarterCodePlagiarism(unittest.TestCase):
    """Integration tests for starter-code-aware plagiarism detection on POST /v1/grade (H-4)."""

    _SHARED_STARTER_CODE = """\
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

    _STUDENT_A_DISTINCT_FIX = """\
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

    _STUDENT_B_DISTINCT_FIX = """\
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
    seen = {}
    for item in cleaned:
        seen[item] = seen.get(item, 0) + 1
    return sorted(seen.keys())
"""

    _STUDENT_C_COPIED_FROM_B = """\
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
    freq = {}
    for word in out:
        freq[word] = freq.get(word, 0) + 1
    return sorted(freq.keys())
"""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")

    @staticmethod
    def _call_grade(deps: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return handle_grade_payload(json.dumps(body).encode("utf-8"), deps)

    @staticmethod
    def _make_spy_detector() -> tuple[PlagiarismDetector, list[tuple[SubmissionKind, str | None]]]:
        detector = PlagiarismDetector()
        recorded_calls: list[tuple[SubmissionKind, str | None]] = []
        orig_check = detector.check_submissions

        def _spy_check(submissions: Any, starter_code: str | None = None) -> Any:
            subs = list(submissions)
            kind = subs[0].kind if subs else SubmissionKind.CODE
            recorded_calls.append((kind, starter_code))
            return orig_check(subs, starter_code=starter_code)

        detector.check_submissions = _spy_check  # type: ignore[method-assign]
        return detector, recorded_calls

    @classmethod
    def _make_code_debug_fixture(
        cls,
        item_id: str = "qa_h4_dbg_01",
        rubric_id: str = "rubric_h4_dbg_01",
        starter_code: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        item: dict[str, Any] = {
            "id": item_id,
            "type": "code_debug",
            "topic_ids": ["T01"],
            "difficulty": 2,
            "question_md": "Fix normalize_records to return sorted unique tokens.",
            "reference_answer_md": "Deduplicate and sort cleaned tokens.",
            "tests": 'assert normalize_records([" Beta ", "alpha", "beta", "42", "  "]) == ["alpha", "beta"]',
            "rubric_id": rubric_id,
            "source": "B06",
        }
        if starter_code is not None:
            item["code"] = starter_code
        rubric = {
            "rubric_id": rubric_id,
            "title": "Normalize Records Debug",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": f"{rubric_id}_c1",
                    "name": "Assertion Tests",
                    "criterion_type": "code_test",
                    "points": 1.0,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Passes assertion tests."],
                }
            ],
        }
        return item, rubric

    def test_1_and_2_shared_starter_not_flagged_and_copied_student_code_still_flagged(
        self,
    ) -> None:
        item, rubric = self._make_code_debug_fixture(starter_code=self._SHARED_STARTER_CODE)
        detector, calls = self._make_spy_detector()
        deps = build_dependencies(
            rubrics_dir=None,
            items={item["id"]: item},
            rubrics={rubric["rubric_id"]: rubric},
            sandbox=_make_local_python_sandbox(),
            plagiarism_detector=detector,
        )

        # Student A submits distinct solution retaining shared starter code.
        s_a, r_a = self._call_grade(
            deps,
            {
                "student_id": "stu_h4_a",
                "item_id": item["id"],
                "answer_code": self._STUDENT_A_DISTINCT_FIX,
            },
        )
        self.assertEqual(s_a, 200)
        self._assert_matches_openapi(r_a)
        self.assertEqual(r_a["score"], 1.0)
        self.assertFalse(r_a["plagiarism"]["flag"])

        # Student B submits a different solution retaining the same starter code -> NOT flagged.
        s_b, r_b = self._call_grade(
            deps,
            {
                "student_id": "stu_h4_b",
                "item_id": item["id"],
                "answer_code": self._STUDENT_B_DISTINCT_FIX,
            },
        )
        self.assertEqual(s_b, 200)
        self._assert_matches_openapi(r_b)
        self.assertEqual(r_b["score"], 1.0)
        self.assertFalse(r_b["plagiarism"]["flag"])
        self.assertLess(r_b["plagiarism"]["similarity"], 0.70)

        # Student C submits substantially similar student-added code to Student B -> FLAGGED.
        s_c, r_c = self._call_grade(
            deps,
            {
                "student_id": "stu_h4_c",
                "item_id": item["id"],
                "answer_code": self._STUDENT_C_COPIED_FROM_B,
            },
        )
        self.assertEqual(s_c, 200)
        self._assert_matches_openapi(r_c)
        self.assertEqual(r_c["score"], 1.0)
        self.assertTrue(r_c["plagiarism"]["flag"])
        self.assertGreaterEqual(r_c["plagiarism"]["similarity"], 0.85)
        self.assertNotIn("match", r_c["plagiarism"])
        self.assertNotIn("stu_h4_b", json.dumps(r_c))

        # Canonical starter code from ItemRegistry was passed to every CODE plagiarism check.
        self.assertEqual(len(calls), 2)
        for kind, passed_starter in calls:
            self.assertEqual(kind, SubmissionKind.CODE)
            self.assertEqual(passed_starter, self._SHARED_STARTER_CODE)

    def test_3_and_4_canonical_registered_starter_used_and_inline_items_cannot_influence(
        self,
    ) -> None:
        item, rubric = self._make_code_debug_fixture(starter_code=self._SHARED_STARTER_CODE)
        detector, calls = self._make_spy_detector()
        deps = build_dependencies(
            rubrics_dir=None,
            items={item["id"]: item},
            rubrics={rubric["rubric_id"]: rubric},
            sandbox=_make_local_python_sandbox(),
            plagiarism_detector=detector,
        )

        # Registered item: client cannot supply inline item with forged starter code to hide copying.
        forged_inline = {**item, "code": self._STUDENT_C_COPIED_FROM_B}
        s_ovr, b_ovr = self._call_grade(
            deps,
            {
                "student_id": "stu_h4_attacker",
                "item_id": item["id"],
                "item": forged_inline,
                "answer_code": self._STUDENT_C_COPIED_FROM_B,
            },
        )
        self.assertEqual(s_ovr, 400)
        self.assertEqual(b_ovr["error"]["code"], "bad_request")
        self.assertEqual(calls, [])

        # Shadowing registered item without item_id is also rejected.
        s_shd, b_shd = self._call_grade(
            deps,
            {
                "student_id": "stu_h4_shadow",
                "item": forged_inline,
                "answer_code": self._STUDENT_C_COPIED_FROM_B,
            },
        )
        self.assertEqual(s_shd, 400)
        self.assertEqual(b_shd["error"]["code"], "bad_request")
        self.assertEqual(calls, [])

        # Unregistered ad-hoc inline code_debug item MUST NOT use client-supplied item["code"]
        # as starter code (prevents clients from passing copied code as starter_code).
        adhoc_item, adhoc_rubric = self._make_code_debug_fixture(
            item_id="qa_h4_adhoc_dbg_01",
            rubric_id="rubric_h4_adhoc_dbg_01",
            starter_code=self._STUDENT_B_DISTINCT_FIX,
        )
        s1, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_adhoc_a",
                "item": adhoc_item,
                "rubric": adhoc_rubric,
                "answer_code": self._STUDENT_B_DISTINCT_FIX,
            },
        )
        self.assertEqual(s1, 200)
        s2, r2 = self._call_grade(
            deps,
            {
                "student_id": "stu_adhoc_b",
                "item": adhoc_item,
                "rubric": adhoc_rubric,
                "answer_code": self._STUDENT_C_COPIED_FROM_B,
            },
        )
        self.assertEqual(s2, 200)
        self.assertTrue(r2["plagiarism"]["flag"])
        self.assertEqual(calls[-1], (SubmissionKind.CODE, None))

    def test_5_and_8_exercises_without_starter_and_empty_starter_handled_safely(self) -> None:
        # Exercise without starter code (pure code unit_tests rubric).
        pure_rubric = _make_pure_code_rubric()
        pure_item = _make_pure_code_item()
        # Registered code_debug with empty / whitespace starter code.
        empty_item, empty_rubric = self._make_code_debug_fixture(
            item_id="qa_h4_empty_dbg",
            rubric_id="rubric_h4_empty_dbg",
            starter_code="   \n\t  ",
        )
        detector, calls = self._make_spy_detector()
        deps = build_dependencies(
            rubrics_dir=None,
            items={pure_item["id"]: pure_item, empty_item["id"]: empty_item},
            rubrics={
                pure_rubric["rubric_id"]: pure_rubric,
                empty_rubric["rubric_id"]: empty_rubric,
            },
            sandbox=_make_local_python_sandbox(),
            plagiarism_detector=detector,
        )

        # Without starter code: existing plagiarism detection still flags identical/renamed code.
        code_a = (
            "def square(x):\n"
            "    if not isinstance(x, int):\n"
            "        raise TypeError('int')\n"
            "    res = x * x\n"
            "    return res\n"
        )
        code_b = (
            "def square(val):\n"
            "    if not isinstance(val, int):\n"
            "        raise TypeError('int')\n"
            "    out = val * val\n"
            "    return out\n"
        )
        self._call_grade(
            deps, {"student_id": "stu_p1", "item_id": pure_item["id"], "answer_code": code_a}
        )
        s_p2, r_p2 = self._call_grade(
            deps, {"student_id": "stu_p2", "item_id": pure_item["id"], "answer_code": code_b}
        )
        self.assertEqual(s_p2, 200)
        self.assertTrue(r_p2["plagiarism"]["flag"])
        self.assertEqual(calls[-1], (SubmissionKind.CODE, None))

        # Empty/whitespace starter code on code_debug: handled safely, starter_code=None.
        self._call_grade(
            deps,
            {
                "student_id": "stu_e1",
                "item_id": empty_item["id"],
                "answer_code": self._STUDENT_B_DISTINCT_FIX,
            },
        )
        s_e2, r_e2 = self._call_grade(
            deps,
            {
                "student_id": "stu_e2",
                "item_id": empty_item["id"],
                "answer_code": self._STUDENT_C_COPIED_FROM_B,
            },
        )
        self.assertEqual(s_e2, 200)
        self.assertTrue(r_e2["plagiarism"]["flag"])
        self.assertEqual(calls[-1], (SubmissionKind.CODE, None))

    def test_6_and_7_scope_and_submission_kind_isolation_preserved(self) -> None:
        item_1, rubric_1 = self._make_code_debug_fixture(
            item_id="qa_h4_scope_1",
            rubric_id="rubric_h4_scope_1",
            starter_code=self._SHARED_STARTER_CODE,
        )
        item_2, rubric_2 = self._make_code_debug_fixture(
            item_id="qa_h4_scope_2",
            rubric_id="rubric_h4_scope_2",
            starter_code=self._SHARED_STARTER_CODE,
        )
        detector, calls = self._make_spy_detector()
        deps = build_dependencies(
            rubrics_dir=None,
            items={item_1["id"]: item_1, item_2["id"]: item_2},
            rubrics={rubric_1["rubric_id"]: rubric_1, rubric_2["rubric_id"]: rubric_2},
            sandbox=_make_local_python_sandbox(),
            plagiarism_detector=detector,
        )

        # Identical code submitted to DIFFERENT exercise scopes -> isolated, NOT compared.
        s1, r1 = self._call_grade(
            deps,
            {
                "student_id": "stu_scope_a",
                "item_id": item_1["id"],
                "answer_code": self._STUDENT_A_DISTINCT_FIX,
                "answer_text": "We deduplicate the normalized tokens using a set and sort them alphabetically.",
            },
        )
        self.assertEqual(s1, 200)
        self.assertFalse(r1["plagiarism"]["flag"])

        s2, r2 = self._call_grade(
            deps,
            {
                "student_id": "stu_scope_b",
                "item_id": item_2["id"],
                "answer_code": self._STUDENT_A_DISTINCT_FIX,
                "answer_text": "We deduplicate the normalized tokens using a set and sort them alphabetically.",
            },
        )
        self.assertEqual(s2, 200)
        self.assertFalse(r2["plagiarism"]["flag"])
        self.assertEqual(r2["plagiarism"]["similarity"], 0.0)
        self.assertEqual(calls, [])

        # Same scope with DIFFERENT code fixes (not flagged after starter exclusion)
        # but IDENTICAL prose explanation -> TEXT kind is checked independently with starter_code=None.
        s3, r3 = self._call_grade(
            deps,
            {
                "student_id": "stu_scope_c",
                "item_id": item_1["id"],
                "answer_code": self._STUDENT_B_DISTINCT_FIX,
                "answer_text": "We deduplicate the normalized tokens using a set and sort them alphabetically.",
            },
        )
        self.assertEqual(s3, 200)
        self.assertTrue(r3["plagiarism"]["flag"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], (SubmissionKind.CODE, self._SHARED_STARTER_CODE))
        self.assertEqual(calls[1], (SubmissionKind.TEXT, None))


class TestGradeAPIH5ExceptionAndPersistenceSafety(unittest.TestCase):
    """H-5 tests: safe exception handling, non-finite validation, and persistence atomicity."""

    def _call_grade(self, deps: Any, body: dict[str, Any] | bytes) -> tuple[int, dict[str, Any]]:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        return handle_grade_payload(raw, deps)

    def _http_post_grade(
        self, deps: Any, raw_body: bytes
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        server = create_http_server(deps, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/grade",
                data=raw_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    return resp.status, headers, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                with err:
                    headers = {k.lower(): v for k, v in err.headers.items()}
                    body = json.loads(err.read().decode("utf-8"))
                    return err.code, headers, body
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def _make_inline_exact_match_rubric(
        self,
        *,
        total_points: Any = 5.0,
        criterion_points: Any = 5.0,
        extra_criterion_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        criterion: dict[str, Any] = {
            "id": "c_exact",
            "name": "Exact Answer",
            "points": criterion_points,
            "evaluation_method": "exact_match",
            "expected_elements": ["42"],
        }
        if extra_criterion_fields:
            criterion.update(extra_criterion_fields)
        return {
            "rubric_id": "rubric_h5_exact",
            "title": "Exact Match Check",
            "question_type": "theory",
            "total_points": total_points,
            "criteria": [criterion],
        }

    def test_1_and_4_unexpected_repository_exception_returns_generic_500_without_leaks(
        self,
    ) -> None:
        secret_detail = (
            "sqlite3.OperationalError at /var/lib/nlprof/secret.db "
            "postgres://admin:supersecret@internal-db:5432/nlprof"
        )

        class BrokenRepository(InMemorySubmissionRepository):
            def save(self, submission: StoredSubmission) -> StoredSubmission:
                raise RuntimeError(secret_detail)

        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            submission_repository=BrokenRepository(),
            sandbox=_make_local_python_sandbox(),
        )
        payload = {
            "student_id": "stu_h5_repo",
            "item_id": "qa_code_square_01",
            "answer_code": "def square(x):\n    return x * x\n",
        }

        with self.assertLogs("app", level="ERROR") as captured:
            status, body = self._call_grade(deps, payload)

        self.assertEqual(status, 500)
        self.assertEqual(body["error"]["code"], "internal_error")
        self.assertEqual(body["error"]["message"], "An unexpected internal error occurred.")
        serialized = json.dumps(body)
        for leaked in ("/var/lib/nlprof", "supersecret", "internal-db", "Traceback", "RuntimeError"):
            self.assertNotIn(leaked, serialized)
        self.assertTrue(any("Unexpected error while handling POST /v1/grade" in m for m in captured.output))

        # Verify the real HTTP boundary returns valid JSON 500 without leaking details in body or headers.
        with self.assertLogs("app", level="ERROR"):
            http_status, headers, http_body = self._http_post_grade(
                deps, json.dumps(payload).encode("utf-8")
            )
        self.assertEqual(http_status, 500)
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertEqual(http_body, body)
        headers_text = json.dumps(headers)
        for leaked in ("/var/lib/nlprof", "supersecret", "internal-db", "RuntimeError"):
            self.assertNotIn(leaked, headers_text)

    def test_2_unexpected_oserror_returns_generic_500_in_process_and_over_http(self) -> None:
        secret_path = "/srv/nlprof/private/submissions.wal"

        class FailingOSRepository(InMemorySubmissionRepository):
            def save(self, submission: StoredSubmission) -> StoredSubmission:
                raise OSError(28, f"No space left on device: {secret_path}")

        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            submission_repository=FailingOSRepository(),
            sandbox=_make_local_python_sandbox(),
        )
        payload = {
            "student_id": "stu_h5_os",
            "item_id": "qa_code_square_01",
            "answer_code": "def square(x):\n    return x * x\n",
        }

        with self.assertLogs("app", level="ERROR"):
            status, body = self._call_grade(deps, payload)
        self.assertEqual(status, 500)
        self.assertEqual(body["error"]["code"], "internal_error")
        self.assertNotIn(secret_path, json.dumps(body))
        self.assertNotIn("No space left", json.dumps(body))

        with self.assertLogs("app", level="ERROR"):
            http_status, _, http_body = self._http_post_grade(
                deps, json.dumps(payload).encode("utf-8")
            )
        self.assertEqual(http_status, 500)
        self.assertEqual(http_body["error"]["code"], "internal_error")
        self.assertNotIn(secret_path, json.dumps(http_body))

    def test_3_existing_grader_api_errors_preserve_status_and_message(self) -> None:
        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_ml_theory_01": _make_theory_item()},
            rubrics={},
            sandbox=_make_local_python_sandbox(),
            llm_client=None,
        )

        # 404 NotFoundError
        s_404, b_404 = self._call_grade(
            deps,
            {"student_id": "stu_404", "item_id": "nonexistent_item", "answer_text": "hello"},
        )
        self.assertEqual(s_404, 404)
        self.assertEqual(b_404["error"]["code"], "not_found")
        self.assertIn("nonexistent_item", b_404["error"]["message"])

        # 400 BadRequestError
        s_400, b_400 = self._call_grade(
            deps,
            {"student_id": "", "item_id": "qa_ml_theory_01", "answer_text": "hello"},
        )
        self.assertEqual(s_400, 400)
        self.assertEqual(b_400["error"]["code"], "bad_request")
        self.assertIn("student_id", b_400["error"]["message"])

        # 503 ProviderUnavailableError (theory rubric without configured LLM provider)
        deps_with_rubric = build_dependencies(
            items={"qa_ml_theory_01": _make_theory_item()},
            sandbox=_make_local_python_sandbox(),
            llm_client=None,
        )
        s_503, b_503 = self._call_grade(
            deps_with_rubric,
            {"student_id": "stu_503", "item_id": "qa_ml_theory_01", "answer_text": "Bias vs variance"},
        )
        self.assertEqual(s_503, 503)
        self.assertEqual(b_503["error"]["code"], "provider_unavailable")
        self.assertIn("LLM provider", b_503["error"]["message"])

    def test_5_nan_rubric_points_are_rejected(self) -> None:
        deps = build_dependencies(rubrics_dir=None, sandbox=_make_local_python_sandbox())
        payload = {
            "student_id": "stu_nan",
            "item_id": "adhoc_nan_01",
            "answer_text": "42",
            "rubric": self._make_inline_exact_match_rubric(
                total_points=float("nan"), criterion_points=float("nan")
            ),
        }
        raw = json.dumps(payload, allow_nan=True).encode("utf-8")

        status, body = self._call_grade(deps, raw)
        self.assertIn(status, (400, 422))
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(deps.submission_repository.count(), 0)

        http_status, _, http_body = self._http_post_grade(deps, raw)
        self.assertIn(http_status, (400, 422))
        self.assertEqual(http_body["error"]["code"], "bad_request")

        with self.assertRaises(BadRequestError):
            GradeRequestModel.from_dict(payload)
        with self.assertRaises(RubricValidationError):
            validate_rubric(payload["rubric"])

    def test_6_infinity_rubric_points_are_rejected(self) -> None:
        deps = build_dependencies(rubrics_dir=None, sandbox=_make_local_python_sandbox())
        for non_finite in (float("inf"), float("-inf")):
            payload = {
                "student_id": "stu_inf",
                "item_id": "adhoc_inf_01",
                "answer_text": "42",
                "rubric": self._make_inline_exact_match_rubric(
                    total_points=non_finite, criterion_points=non_finite
                ),
            }
            raw = json.dumps(payload, allow_nan=True).encode("utf-8")
            status, body = self._call_grade(deps, raw)
            self.assertIn(status, (400, 422))
            self.assertEqual(body["error"]["code"], "bad_request")
            self.assertEqual(deps.submission_repository.count(), 0)

            with self.assertRaises(BadRequestError):
                GradeRequestModel.from_dict(payload)
            with self.assertRaises(RubricValidationError):
                validate_rubric(payload["rubric"])

    def test_7_non_finite_nested_criterion_weights_and_levels_are_rejected(self) -> None:
        deps = build_dependencies(rubrics_dir=None, sandbox=_make_local_python_sandbox())

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            # Non-finite nested criterion weight
            weight_payload = {
                "student_id": "stu_weight",
                "item_id": "adhoc_weight_01",
                "answer_text": "42",
                "rubric": self._make_inline_exact_match_rubric(
                    extra_criterion_fields={"weight": bad_val}
                ),
            }
            raw = json.dumps(weight_payload, allow_nan=True).encode("utf-8")
            status, body = self._call_grade(deps, raw)
            self.assertIn(status, (400, 422))
            self.assertEqual(body["error"]["code"], "bad_request")
            with self.assertRaises(BadRequestError):
                GradeRequestModel.from_dict(weight_payload)

            # Non-finite nested performance_level points
            level_payload = {
                "student_id": "stu_level",
                "item_id": "adhoc_level_01",
                "answer_text": "42",
                "rubric": self._make_inline_exact_match_rubric(
                    extra_criterion_fields={
                        "performance_levels": [
                            {"label": "High", "points": bad_val, "description": "Full"},
                            {"label": "Low", "points": 0.0, "description": "None"},
                        ]
                    }
                ),
            }
            raw_lvl = json.dumps(level_payload, allow_nan=True).encode("utf-8")
            s_lvl, _ = self._call_grade(deps, raw_lvl)
            self.assertIn(s_lvl, (400, 422))
            with self.assertRaises(RubricValidationError):
                validate_rubric(level_payload["rubric"])

        self.assertEqual(deps.submission_repository.count(), 0)

    def test_8_non_finite_request_values_are_rejected_before_scoring(self) -> None:
        spy_sandbox = MagicMock(wraps=_make_local_python_sandbox())
        spy_llm = MagicMock(wraps=MockLLMClient([_ml_judge_json(4.0, 3.0, 3.0)]))

        deps = build_dependencies(
            rubrics_dir=None,
            sandbox=spy_sandbox,
            llm_client=spy_llm,
        )
        rubric = _make_pure_code_rubric()
        rubric["criteria"][0]["code_tests"][0]["points"] = float("inf")
        payload = {
            "student_id": "stu_before_score",
            "item_id": "adhoc_code_inf",
            "answer_code": "def square(x):\n    return x * x\n",
            "rubric": rubric,
        }
        raw = json.dumps(payload, allow_nan=True).encode("utf-8")

        status, body = self._call_grade(deps, raw)
        self.assertIn(status, (400, 422))
        self.assertEqual(body["error"]["code"], "bad_request")
        spy_sandbox.run.assert_not_called()
        spy_llm.generate_json.assert_not_called()
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_9_mixed_modality_persistence_failure_does_not_leave_partial_submissions(
        self,
    ) -> None:
        class FailOnTextSaveRepository(InMemorySubmissionRepository):
            def __init__(self) -> None:
                super().__init__()
                self.fail_text = True

            def save(self, submission: StoredSubmission) -> StoredSubmission:
                if self.fail_text and submission.kind == SubmissionKind.TEXT:
                    raise OSError("Simulated write error on second modality")
                return super().save(submission)

        repo = FailOnTextSaveRepository()
        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            submission_repository=repo,
            sandbox=_make_local_python_sandbox(),
        )
        mixed_payload = {
            "student_id": "stu_mixed_fail",
            "item_id": "qa_code_square_01",
            "answer_code": "def square(x):\n    return x * x\n",
            "answer_text": "Computes x squared by multiplying x with itself.",
        }

        with self.assertLogs("app", level="ERROR"):
            status, body = self._call_grade(deps, mixed_payload)
        self.assertEqual(status, 500)
        self.assertEqual(body["error"]["code"], "internal_error")
        # First modality (CODE) must have been rolled back when TEXT persistence failed.
        self.assertEqual(repo.count(), 0)
        self.assertEqual(repo.list_by_scope("qa_code_square_01", SubmissionKind.CODE), [])
        self.assertEqual(repo.list_by_scope("qa_code_square_01", SubmissionKind.TEXT), [])

        # Also verify rollback restores a prior submission instead of deleting it.
        repo.fail_text = False
        s_ok, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_mixed_fail",
                "item_id": "qa_code_square_01",
                "answer_code": "def square(x):\n    return x ** 2\n",
                "answer_text": "Original explanation.",
            },
        )
        self.assertEqual(s_ok, 200)
        self.assertEqual(repo.count(), 2)

        repo.fail_text = True
        with self.assertLogs("app", level="ERROR"):
            s_fail2, _ = self._call_grade(
                deps,
                {
                    "student_id": "stu_mixed_fail",
                    "item_id": "qa_code_square_01",
                    "answer_code": "def square(x):\n    return x * x\n",
                    "answer_text": "Updated explanation that fails to save.",
                },
            )
        self.assertEqual(s_fail2, 500)
        self.assertEqual(repo.count(), 2)
        code_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.CODE)
        text_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.TEXT)
        self.assertEqual(len(code_entries), 1)
        self.assertIn("x ** 2", code_entries[0].content)
        self.assertEqual(len(text_entries), 1)
        self.assertEqual(text_entries[0].content, "Original explanation.")

    def test_10_valid_grading_and_mixed_persistence_still_succeed(self) -> None:
        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            sandbox=_make_local_python_sandbox(),
        )
        # Valid mixed-modality submission with registered item
        status, body = self._call_grade(
            deps,
            {
                "student_id": "stu_valid_mixed",
                "item_id": "qa_code_square_01",
                "answer_code": "def square(x):\n    return x * x\n",
                "answer_text": "Squares the integer input.",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 5.0)
        self.assertEqual(body["max_score"], 5.0)
        self.assertEqual(deps.submission_repository.count(), 2)

        # Valid inline rubric with finite float and integer points
        s_inline, b_inline = self._call_grade(
            deps,
            {
                "student_id": "stu_valid_float",
                "item_id": "adhoc_valid_float",
                "answer_text": "42",
                "rubric": self._make_inline_exact_match_rubric(
                    total_points=2.5, criterion_points=2.5
                ),
            },
        )
        self.assertEqual(s_inline, 200)
        self.assertEqual(b_inline["score"], 2.5)
        self.assertEqual(b_inline["max_score"], 2.5)

    @staticmethod
    def _make_protocol_only_repository() -> Any:
        class ProtocolOnlyRepository:
            """Minimal SubmissionRepository implementing only save() and list_by_scope()."""

            def __init__(self) -> None:
                self._entries: dict[tuple[str, SubmissionKind, str], StoredSubmission] = {}
                self.fail_text = False

            def save(self, submission: StoredSubmission) -> StoredSubmission:
                if self.fail_text and submission.kind == SubmissionKind.TEXT:
                    raise OSError("Simulated write error on TEXT modality")
                key = (submission.scope_id, submission.kind, submission.student_id)
                self._entries[key] = submission
                return submission

            def list_by_scope(
                self, scope_id: str, kind: SubmissionKind
            ) -> list[StoredSubmission]:
                return [
                    entry
                    for (s_id, k, _), entry in self._entries.items()
                    if s_id == scope_id and k == kind
                ]

        return ProtocolOnlyRepository()

    def test_11_protocol_only_repository_restores_overwritten_code_on_text_failure(
        self,
    ) -> None:
        repo = self._make_protocol_only_repository()
        self.assertFalse(hasattr(repo, "delete"))
        self.assertFalse(hasattr(repo, "save_many"))

        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            submission_repository=repo,
            sandbox=_make_local_python_sandbox(),
        )

        s_ok, _ = self._call_grade(
            deps,
            {
                "student_id": "stu_proto_overwrite",
                "item_id": "qa_code_square_01",
                "answer_code": "def square(x):\n    return x ** 2\n",
                "answer_text": "Original explanation.",
            },
        )
        self.assertEqual(s_ok, 200)

        repo.fail_text = True
        with self.assertLogs("app", level="ERROR"):
            s_fail, body_fail = self._call_grade(
                deps,
                {
                    "student_id": "stu_proto_overwrite",
                    "item_id": "qa_code_square_01",
                    "answer_code": "def square(x):\n    return x * x\n",
                    "answer_text": "Updated explanation that fails to save.",
                },
            )
        self.assertEqual(s_fail, 500)
        self.assertEqual(body_fail["error"]["code"], "internal_error")

        # Even without delete(), the overwritten CODE submission must be restored via save(prior).
        code_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.CODE)
        text_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.TEXT)
        self.assertEqual(len(code_entries), 1)
        self.assertIn("x ** 2", code_entries[0].content)
        self.assertEqual(len(text_entries), 1)
        self.assertEqual(text_entries[0].content, "Original explanation.")

    def test_12_protocol_only_repository_cannot_remove_newly_inserted_record_on_text_failure(
        self,
    ) -> None:
        repo = self._make_protocol_only_repository()
        repo.fail_text = True
        self.assertFalse(hasattr(repo, "delete"))
        self.assertFalse(hasattr(repo, "save_many"))

        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            submission_repository=repo,
            sandbox=_make_local_python_sandbox(),
        )

        with (
            self.assertLogs("app", level="ERROR"),
            self.assertLogs("grading_service", level="WARNING") as gs_logs,
        ):
            status, body = self._call_grade(
                deps,
                {
                    "student_id": "stu_proto_new",
                    "item_id": "qa_code_square_01",
                    "answer_code": "def square(x):\n    return x * x\n",
                    "answer_text": "New explanation that fails to save.",
                },
            )

        self.assertEqual(status, 500)
        self.assertEqual(body["error"]["code"], "internal_error")
        self.assertTrue(
            any("Cannot remove newly inserted submission" in msg for msg in gs_logs.output)
        )
        # Known limitation: a protocol-only repository without save_many() or delete()
        # cannot remove a newly inserted CODE record when the subsequent TEXT save fails.
        code_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.CODE)
        text_entries = repo.list_by_scope("qa_code_square_01", SubmissionKind.TEXT)
        self.assertEqual(len(code_entries), 1)
        self.assertEqual(code_entries[0].student_id, "stu_proto_new")
        self.assertEqual(text_entries, [])

    def test_13_socket_write_failure_does_not_attempt_second_http_response(self) -> None:
        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            sandbox=_make_local_python_sandbox(),
        )
        handler_cls = create_http_handler(deps)
        raw_body = json.dumps(
            {
                "student_id": "stu_broken_pipe",
                "item_id": "qa_code_square_01",
                "answer_code": "def square(x):\n    return x * x\n",
            }
        ).encode("utf-8")

        headers = Message()
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(raw_body))

        handler = handler_cls.__new__(handler_cls)
        handler.path = "/v1/grade"
        handler.headers = headers
        handler.rfile = io.BytesIO(raw_body)
        handler.wfile = io.BytesIO()
        mock_send = MagicMock(side_effect=BrokenPipeError("Client disconnected"))
        handler._send_json = mock_send  # type: ignore[method-assign]

        with self.assertRaises(BrokenPipeError):
            handler.do_POST()

        # Socket failure during response transmission must not trigger a second _send_json() call.
        self.assertEqual(mock_send.call_count, 1)
        sent_status, sent_payload = mock_send.call_args.args
        self.assertEqual(sent_status, 200)
        self.assertEqual(sent_payload["score"], 5.0)

        # Pre-transmission unexpected errors still fall back to a single generic JSON 500.
        failing_rfile = MagicMock()
        failing_rfile.read.side_effect = RuntimeError("Unexpected body read failure")
        handler_err = handler_cls.__new__(handler_cls)
        handler_err.path = "/v1/grade"
        handler_err.headers = headers
        handler_err.rfile = failing_rfile
        handler_err.wfile = io.BytesIO()
        mock_send_err = MagicMock()
        handler_err._send_json = mock_send_err  # type: ignore[method-assign]

        with self.assertLogs("app", level="ERROR"):
            handler_err.do_POST()

        self.assertEqual(mock_send_err.call_count, 1)
        err_status, err_payload = mock_send_err.call_args.args
        self.assertEqual(err_status, 500)
        self.assertEqual(err_payload["error"]["code"], "internal_error")
        self.assertEqual(err_payload["error"]["message"], "An unexpected internal error occurred.")


class TestGradeAPIM2HTTPMethodHandling(unittest.TestCase):
    """M-2 regression tests: HTTP method handling, 405/404 routing, Allow headers, and HEAD."""

    def setUp(self) -> None:
        self.code_item = _make_pure_code_item()
        self.pure_code_rubric = _make_pure_code_rubric()
        self.deps = build_dependencies(
            rubrics_dir=None,
            items={self.code_item["id"]: self.code_item},
            rubrics={self.pure_code_rubric["rubric_id"]: self.pure_code_rubric},
            sandbox=_make_local_python_sandbox(),
        )
        self.server = create_http_server(self.deps, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def _assert_json_error(
        self,
        raw: bytes,
        headers: dict[str, str],
        expected_code: str,
    ) -> dict[str, Any]:
        self.assertIn("application/json", headers.get("content-type", ""))
        self.assertNotIn(b"<html", raw.lower())
        parsed = json.loads(raw.decode("utf-8"))
        self.assertIn("error", parsed)
        self.assertEqual(parsed["error"]["code"], expected_code)
        self.assertIsInstance(parsed["error"]["message"], str)
        self.assertTrue(parsed["error"]["message"])
        return parsed

    def test_get_v1_grade_and_post_routes_return_405_json_with_allow_post(self) -> None:
        for route in ("/v1/grade", "/v1/verify", "/v1/answer-guard"):
            with self.subTest(route=route):
                status, headers, raw = self._request("GET", route)
                self.assertEqual(status, 405)
                self.assertEqual(headers.get("allow"), "POST")
                self._assert_json_error(raw, headers, "method_not_allowed")

    def test_post_health_returns_405_json_with_allow_get(self) -> None:
        for body, req_headers in (
            (None, {}),
            (b"{}", {"Content-Type": "application/json", "Content-Length": "2"}),
        ):
            with self.subTest(has_body=body is not None):
                status, headers, raw = self._request("POST", "/health", body=body, headers=req_headers)
                self.assertEqual(status, 405)
                self.assertEqual(headers.get("allow"), "GET")
                self._assert_json_error(raw, headers, "method_not_allowed")

    def test_unsupported_methods_on_known_routes_return_405_json(self) -> None:
        known_routes = (
            ("/health", "GET"),
            ("/v1/grade", "POST"),
            ("/v1/verify", "POST"),
            ("/v1/answer-guard", "POST"),
        )
        for method in ("PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "BREW"):
            for route, expected_allow in known_routes:
                with self.subTest(method=method, route=route):
                    status, headers, raw = self._request(method, route)
                    self.assertEqual(status, 405)
                    self.assertEqual(headers.get("allow"), expected_allow)
                    self._assert_json_error(raw, headers, "method_not_allowed")

    def test_unsupported_methods_on_unknown_routes_return_404_json(self) -> None:
        for method in ("GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE", "BREW"):
            with self.subTest(method=method):
                status, headers, raw = self._request(method, "/v1/unknown")
                self.assertEqual(status, 404)
                self.assertNotIn("allow", headers)
                self._assert_json_error(raw, headers, "not_found")

    def test_head_on_known_and_unknown_routes_returns_headers_without_body(self) -> None:
        known_routes = (
            ("/health", "GET"),
            ("/v1/grade", "POST"),
            ("/v1/verify", "POST"),
            ("/v1/answer-guard", "POST"),
        )
        for route, expected_allow in known_routes:
            with self.subTest(route=route):
                status, headers, raw = self._request("HEAD", route)
                self.assertEqual(status, 405)
                self.assertEqual(headers.get("allow"), expected_allow)
                self.assertIn("application/json", headers.get("content-type", ""))
                self.assertGreater(int(headers.get("content-length", "0")), 0)
                self.assertEqual(raw, b"")

        status_u, headers_u, raw_u = self._request("HEAD", "/v1/unknown")
        self.assertEqual(status_u, 404)
        self.assertNotIn("allow", headers_u)
        self.assertIn("application/json", headers_u.get("content-type", ""))
        self.assertGreater(int(headers_u.get("content-length", "0")), 0)
        self.assertEqual(raw_u, b"")

    def test_query_strings_do_not_interfere_with_route_matching(self) -> None:
        status_h, headers_h, raw_h = self._request("GET", "/health?verbose=1&mode=fast")
        self.assertEqual(status_h, 200)
        self.assertEqual(json.loads(raw_h.decode("utf-8")), {"status": "ok", "service": "grader"})
        self.assertIn("application/json", headers_h.get("content-type", ""))

        status_g, headers_g, raw_g = self._request("GET", "/v1/grade?debug=true")
        self.assertEqual(status_g, 405)
        self.assertEqual(headers_g.get("allow"), "POST")
        self._assert_json_error(raw_g, headers_g, "method_not_allowed")

        status_p, headers_p, raw_p = self._request("POST", "/health?check=1")
        self.assertEqual(status_p, 405)
        self.assertEqual(headers_p.get("allow"), "GET")
        self._assert_json_error(raw_p, headers_p, "method_not_allowed")

        status_v, headers_v, raw_v = self._request("PUT", "/v1/verify?foo=bar")
        self.assertEqual(status_v, 405)
        self.assertEqual(headers_v.get("allow"), "POST")
        self._assert_json_error(raw_v, headers_v, "method_not_allowed")

        status_u, headers_u, raw_u = self._request("DELETE", "/v1/unknown?foo=bar")
        self.assertEqual(status_u, 404)
        self.assertNotIn("allow", headers_u)
        self._assert_json_error(raw_u, headers_u, "not_found")

    def test_existing_get_health_and_post_endpoints_remain_functional(self) -> None:
        # GET /health
        s_h, _, r_h = self._request("GET", "/health")
        self.assertEqual(s_h, 200)
        self.assertEqual(json.loads(r_h.decode("utf-8")), {"status": "ok", "service": "grader"})

        # POST /v1/grade
        grade_body = json.dumps(
            {
                "student_id": "stu_m2",
                "item_id": self.code_item["id"],
                "answer_code": "def square(x):\n    return x * x\n",
            }
        ).encode("utf-8")
        s_g, _, r_g = self._request(
            "POST",
            "/v1/grade",
            body=grade_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(grade_body))},
        )
        self.assertEqual(s_g, 200)
        self.assertEqual(json.loads(r_g.decode("utf-8"))["score"], 5.0)

        # POST /v1/verify
        verify_body = json.dumps(
            {
                "content": "Gradient descent updates weights.",
                "kind": "answer",
                "question": "Explain gradient descent.",
            }
        ).encode("utf-8")
        s_v, _, r_v = self._request(
            "POST",
            "/v1/verify",
            body=verify_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(verify_body))},
        )
        self.assertEqual(s_v, 200)
        self.assertIn("ok", json.loads(r_v.decode("utf-8")))

        # POST /v1/answer-guard
        guard_body = json.dumps(
            {"question": "Explain gradient descent.", "answer": "Gradient descent updates weights."}
        ).encode("utf-8")
        s_ag, _, r_ag = self._request(
            "POST",
            "/v1/answer-guard",
            body=guard_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(guard_body))},
        )
        self.assertEqual(s_ag, 200)
        self.assertIn("allowed", json.loads(r_ag.decode("utf-8")))


class TestGraderOpenAPIConsistency(unittest.TestCase):
    """M-3 tests verifying contracts/openapi.yaml matches the grader HTTP implementation."""

    SPEC_PATH = REPO_ROOT / "contracts" / "openapi.yaml"

    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = yaml.safe_load(cls.SPEC_PATH.read_text(encoding="utf-8"))

    def _resolve_ref(self, ref: str) -> Any:
        if ref.startswith("#/"):
            target: Any = self.spec
            for part in ref[2:].split("/"):
                target = target[part]
            return target
        rel_path, _, fragment = ref.partition("#")
        ext_path = (self.SPEC_PATH.parent / rel_path).resolve()
        self.assertTrue(ext_path.is_file(), f"External $ref target does not exist: {ref}")
        target = json.loads(ext_path.read_text(encoding="utf-8"))
        if fragment:
            for part in fragment.lstrip("/").split("/"):
                target = target[part]
        return target

    def _make_schema_validator(self, schema: dict[str, Any]) -> Draft202012Validator:
        from referencing import Registry, Resource
        from referencing.jsonschema import DRAFT202012

        def _rewrite_refs(node: Any) -> Any:
            if isinstance(node, dict):
                out: dict[str, Any] = {}
                for k, v in node.items():
                    if k == "$ref" and isinstance(v, str):
                        if v.startswith("#/"):
                            out[k] = f"urn:nlprof:openapi{v}"
                        elif v.startswith("schemas/"):
                            out[k] = f"urn:nlprof:{v}"
                        else:
                            out[k] = v
                    else:
                        out[k] = _rewrite_refs(v)
                return out
            if isinstance(node, list):
                return [_rewrite_refs(item) for item in node]
            return node

        resources: list[tuple[str, Resource[Any]]] = [
            (
                "urn:nlprof:openapi",
                Resource.from_contents(
                    _rewrite_refs(self.spec), default_specification=DRAFT202012
                ),
            ),
        ]
        schemas_dir = self.SPEC_PATH.parent / "schemas"
        for schema_file in schemas_dir.glob("*.json"):
            contents = json.loads(schema_file.read_text(encoding="utf-8"))
            resources.append(
                (
                    f"urn:nlprof:schemas/{schema_file.name}",
                    Resource.from_contents(contents, default_specification=DRAFT202012),
                )
            )

        registry: Registry[Any] = Registry().with_resources(resources)
        return Draft202012Validator(_rewrite_refs(schema), registry=registry)

    def test_all_refs_in_openapi_resolve(self) -> None:
        refs: list[str] = []

        def _collect(node: Any) -> None:
            if isinstance(node, dict):
                if "$ref" in node and isinstance(node["$ref"], str):
                    refs.append(node["$ref"])
                for val in node.values():
                    _collect(val)
            elif isinstance(node, list):
                for item in node:
                    _collect(item)

        _collect(self.spec)
        self.assertGreater(len(refs), 0)
        for ref in refs:
            resolved = self._resolve_ref(ref)
            self.assertIsInstance(resolved, dict, f"Resolved $ref {ref!r} is not an object")

    def test_grader_routes_and_methods_match_implementation(self) -> None:
        from app import _ROUTE_ALLOWED_METHODS

        paths = self.spec["paths"]
        self.assertIn("/v1/stats", paths)

        grader_paths = {
            path: op_map
            for path, op_map in paths.items()
            if any(
                "(services/grader)" in str(op.get("summary", ""))
                for op in op_map.values()
                if isinstance(op, dict)
            )
        }
        self.assertEqual(set(grader_paths.keys()), set(_ROUTE_ALLOWED_METHODS.keys()))

        for route, allowed_methods in _ROUTE_ALLOWED_METHODS.items():
            documented_methods = {m.upper() for m in grader_paths[route].keys()}
            self.assertEqual(documented_methods, set(allowed_methods))

            for method in allowed_methods:
                op = grader_paths[route][method.lower()]
                if method == "POST":
                    self.assertTrue(
                        op.get("requestBody", {}).get("required"),
                        f"POST {route} must mark requestBody.required=true",
                    )

                responses = op["responses"]
                self.assertIn("405", responses)
                self.assertIn("500", responses)
                for code, resp_obj in responses.items():
                    resolved = (
                        self._resolve_ref(resp_obj["$ref"])
                        if isinstance(resp_obj, dict) and "$ref" in resp_obj
                        else resp_obj
                    )
                    self.assertTrue(
                        isinstance(resolved.get("description"), str)
                        and resolved["description"].strip(),
                        f"{method} {route} response {code} must have a non-empty description",
                    )

                resp_405 = responses["405"]
                resolved_405 = (
                    self._resolve_ref(resp_405["$ref"])
                    if "$ref" in resp_405
                    else resp_405
                )
                allow_header = resolved_405.get("headers", {}).get("Allow", {})
                self.assertTrue(allow_header.get("required"))
                self.assertEqual(
                    allow_header.get("schema", {}).get("enum"),
                    [", ".join(allowed_methods)],
                )

    def test_documented_status_codes_for_all_grader_endpoints(self) -> None:
        paths = self.spec["paths"]
        self.assertEqual(
            set(paths["/health"]["get"]["responses"].keys()),
            {"200", "400", "405", "500"},
        )
        self.assertEqual(
            set(paths["/v1/grade"]["post"]["responses"].keys()),
            {"200", "400", "404", "405", "413", "415", "422", "500", "502", "503"},
        )
        self.assertEqual(
            set(paths["/v1/verify"]["post"]["responses"].keys()),
            {"200", "400", "404", "405", "413", "415", "500", "503"},
        )
        self.assertEqual(
            set(paths["/v1/answer-guard"]["post"]["responses"].keys()),
            {"200", "400", "404", "405", "413", "415", "500"},
        )

    def test_grade_request_and_verify_request_schemas_match_validation(self) -> None:
        grade_req_validator = self._make_schema_validator(
            {"$ref": "#/components/schemas/GradeRequest"}
        )
        verify_req_validator = self._make_schema_validator(
            self.spec["paths"]["/v1/verify"]["post"]["requestBody"]["content"][
                "application/json"
            ]["schema"]
        )

        # Valid GradeRequest with inline rubric
        valid_with_rubric = {
            "student_id": "stu_1",
            "item_id": "adhoc_1",
            "answer_code": "def square(x): return x * x",
            "rubric": _make_pure_code_rubric(),
        }
        self.assertEqual(list(grade_req_validator.iter_errors(valid_with_rubric)), [])

        # Valid GradeRequest with inline item
        valid_with_item = {
            "student_id": "stu_1",
            "item": _make_pure_code_item(),
            "answer_text": "Returns x * x.",
        }
        self.assertEqual(list(grade_req_validator.iter_errors(valid_with_item)), [])

        # Invalid GradeRequest: missing item_id and item
        self.assertGreater(
            len(
                list(
                    grade_req_validator.iter_errors(
                        {"student_id": "stu_1", "answer_text": "hello"}
                    )
                )
            ),
            0,
        )
        # Invalid GradeRequest: missing answer_text and answer_code
        self.assertGreater(
            len(
                list(
                    grade_req_validator.iter_errors(
                        {"student_id": "stu_1", "item_id": "qa_1"}
                    )
                )
            ),
            0,
        )
        # Invalid GradeRequest: empty student_id
        self.assertGreater(
            len(
                list(
                    grade_req_validator.iter_errors(
                        {"student_id": "", "item_id": "qa_1", "answer_text": "hi"}
                    )
                )
            ),
            0,
        )

        # Valid /v1/verify request with Answer Guard context fields
        valid_verify_guard = {
            "content": "Bias is systematic underfitting error.",
            "kind": "answer",
            "question": "Explain bias.",
            "reference_answer": "Systematic underfitting error.",
            "item_id": "qa_ml_theory_01",
            "rubric_id": "rubric_ml_bias_variance_01",
        }
        self.assertEqual(list(verify_req_validator.iter_errors(valid_verify_guard)), [])

    def test_live_responses_match_health_and_error_schemas(self) -> None:
        health_validator = self._make_schema_validator(
            {"$ref": "#/components/schemas/HealthResponse"}
        )
        error_validator = self._make_schema_validator(
            {"$ref": "#/components/schemas/ErrorResponse"}
        )

        deps = build_dependencies(
            rubrics_dir=None,
            items={"qa_code_square_01": _make_pure_code_item()},
            rubrics={"rubric_pure_square_01": _make_pure_code_rubric()},
            sandbox=_make_local_python_sandbox(),
        )
        server = create_http_server(deps, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(list(health_validator.iter_errors(body)), [])

                conn.request("BREW", "/v1/grade")
                resp_405 = conn.getresponse()
                body_405 = json.loads(resp_405.read().decode("utf-8"))
                self.assertEqual(resp_405.status, 405)
                self.assertEqual(resp_405.getheader("Allow"), "POST")
                self.assertEqual(list(error_validator.iter_errors(body_405)), [])

                conn.request("GET", "/v1/stats")
                resp_stats = conn.getresponse()
                body_stats = json.loads(resp_stats.read().decode("utf-8"))
                self.assertEqual(resp_stats.status, 200)
                stats_validator = Draft202012Validator(
                    self.spec["components"]["schemas"]["StatsResponse"]
                )
                self.assertEqual(list(stats_validator.iter_errors(body_stats)), [])

                conn.request("GET", "/v1/unknown-route")
                resp_404 = conn.getresponse()
                body_404 = json.loads(resp_404.read().decode("utf-8"))
                self.assertEqual(resp_404.status, 404)
                self.assertIsNone(resp_404.getheader("Allow"))
                self.assertEqual(list(error_validator.iter_errors(body_404)), [])
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


class _L2FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen in L-2 API tests."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _L2FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class TestGradeAPIL2OllamaErrorSanitization(unittest.TestCase):
    """End-to-end L-2 regression tests ensuring Ollama errors never leak to HTTP clients."""

    INTERNAL_HOST = "internal-ollama.corp"
    INTERNAL_URL = "http://internal-ollama.corp:11434"
    SECRET_MODEL = "qwen2.5-secret:7b"

    def _build_ollama_deps(self) -> Any:
        theory_item = _make_theory_item()
        with patch.dict(
            os.environ,
            {
                "NLPROF_LLM_PROVIDER": "ollama",
                "NLPROF_OLLAMA_URL": self.INTERNAL_URL,
                "NLPROF_LLM_MODEL": self.SECRET_MODEL,
                "NLPROF_LLM_TIMEOUT_SECONDS": "17.5",
                "NLPROF_LLM_MAX_JSON_RETRIES": "1",
            },
            clear=True,
        ):
            return build_dependencies(
                items={theory_item["id"]: theory_item},
                sandbox=_make_local_python_sandbox(),
            )

    @staticmethod
    def _grade_request_bytes() -> bytes:
        return json.dumps(
            {
                "student_id": "stu_l2_01",
                "item_id": "qa_ml_theory_01",
                "answer_text": "Bias is systematic error and variance is sensitivity to data.",
            }
        ).encode("utf-8")

    def _assert_no_sensitive_fragments(
        self, body: dict[str, Any], extra_forbidden: tuple[str, ...] = ()
    ) -> None:
        serialized = json.dumps(body)
        forbidden = (
            self.INTERNAL_HOST,
            "11434",
            "/api/chat",
            "Ollama",
            "ollama",
            self.SECRET_MODEL,
            "17.5",
        ) + extra_forbidden
        for token in forbidden:
            self.assertNotIn(token, serialized)

    def test_ollama_http_error_is_sanitized_and_logged(self) -> None:
        deps = self._build_ollama_deps()
        http_err = urllib.error.HTTPError(
            url=f"{self.INTERNAL_URL}/api/chat",
            code=500,
            msg="Internal Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(
                b'{"error":"runner panic at /var/lib/ollama/models/qwen2.5-secret"}'
            ),
        )
        try:
            with (
                patch("ollama_client.urllib.request.urlopen", side_effect=http_err),
                self.assertLogs("grading_service", level="WARNING") as logs,
            ):
                status, body = handle_grade_payload(self._grade_request_bytes(), deps)
        finally:
            http_err.close()

        self.assertEqual(status, 503)
        self.assertEqual(
            body,
            {
                "error": {
                    "code": "provider_unavailable",
                    "message": "Theory grading LLM provider is currently unavailable.",
                }
            },
        )
        self._assert_no_sensitive_fragments(
            body, ("HTTP 500", "runner panic", "/var/lib/ollama")
        )
        combined_logs = "\n".join(logs.output)
        self.assertIn("HTTP 500", combined_logs)
        self.assertIn("runner panic", combined_logs)
        self.assertEqual(deps.submission_repository.count(), 0)

    def test_ollama_connection_error_is_sanitized_and_logged(self) -> None:
        deps = self._build_ollama_deps()
        conn_err = urllib.error.URLError(
            ConnectionRefusedError("Connection refused to internal socket")
        )
        with (
            patch("ollama_client.urllib.request.urlopen", side_effect=conn_err),
            self.assertLogs("grading_service", level="WARNING") as logs,
        ):
            status, body = handle_grade_payload(self._grade_request_bytes(), deps)

        self.assertEqual(status, 503)
        self.assertEqual(
            body,
            {
                "error": {
                    "code": "provider_unavailable",
                    "message": "Theory grading LLM provider is currently unavailable.",
                }
            },
        )
        self._assert_no_sensitive_fragments(
            body, ("Connection refused", "internal socket")
        )
        combined_logs = "\n".join(logs.output)
        self.assertIn("Connection refused", combined_logs)
        self.assertIn(self.INTERNAL_HOST, combined_logs)

    def test_ollama_timeout_is_sanitized_and_logged(self) -> None:
        deps = self._build_ollama_deps()
        for timeout_exc, marker in (
            (TimeoutError("read timed out"), "read timed out"),
            (urllib.error.URLError(TimeoutError("connect timed out")), "connect timed out"),
        ):
            with (
                patch("ollama_client.urllib.request.urlopen", side_effect=timeout_exc),
                self.assertLogs("grading_service", level="WARNING") as logs,
            ):
                status, body = handle_grade_payload(self._grade_request_bytes(), deps)

            self.assertEqual(status, 503)
            self.assertEqual(
                body,
                {
                    "error": {
                        "code": "provider_unavailable",
                        "message": "Theory grading LLM provider timed out; please try again later.",
                    }
                },
            )
            self._assert_no_sensitive_fragments(body, (marker,))
            self.assertIn(marker, "\n".join(logs.output))

    def test_ollama_error_envelope_is_sanitized_and_logged(self) -> None:
        deps = self._build_ollama_deps()
        envelope_body = json.dumps(
            {"error": f"model '{self.SECRET_MODEL}' not found in /srv/models"}
        ).encode("utf-8")
        with (
            patch(
                "ollama_client.urllib.request.urlopen",
                return_value=_L2FakeHTTPResponse(envelope_body),
            ),
            self.assertLogs("grading_service", level="WARNING") as logs,
        ):
            status, body = handle_grade_payload(self._grade_request_bytes(), deps)

        self.assertEqual(status, 503)
        self.assertEqual(
            body,
            {
                "error": {
                    "code": "provider_unavailable",
                    "message": "Theory grading LLM provider is currently unavailable.",
                }
            },
        )
        self._assert_no_sensitive_fragments(body, ("not found", "/srv/models"))
        combined_logs = "\n".join(logs.output)
        self.assertIn(self.SECRET_MODEL, combined_logs)
        self.assertIn("/srv/models", combined_logs)

    def test_ollama_invalid_model_json_is_sanitized_and_logged(self) -> None:
        deps = self._build_ollama_deps()
        bad_envelope = json.dumps(
            {
                "model": self.SECRET_MODEL,
                "message": {
                    "role": "assistant",
                    "content": "{broken model output secret_token",
                },
                "done": True,
            }
        ).encode("utf-8")
        with (
            patch(
                "ollama_client.urllib.request.urlopen",
                side_effect=[
                    _L2FakeHTTPResponse(bad_envelope),
                    _L2FakeHTTPResponse(bad_envelope),
                ],
            ),
            self.assertLogs("grading_service", level="WARNING") as logs,
        ):
            status, body = handle_grade_payload(self._grade_request_bytes(), deps)

        self.assertEqual(status, 502)
        self.assertEqual(
            body,
            {
                "error": {
                    "code": "upstream_model_error",
                    "message": "Theory grading LLM returned an invalid response.",
                }
            },
        )
        self._assert_no_sensitive_fragments(
            body, ("JSONDecodeError", "broken model output", "secret_token", "invalid JSON")
        )
        self.assertIn("invalid JSON", "\n".join(logs.output))

    def test_ollama_embedded_credentials_url_is_rejected_without_leaking(self) -> None:
        theory_item = _make_theory_item()
        with (
            patch.dict(
                os.environ,
                {
                    "NLPROF_LLM_PROVIDER": "ollama",
                    "NLPROF_OLLAMA_URL": "http://grader-user:top-secret-pw@internal-ollama.corp:11434",
                },
                clear=True,
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            build_dependencies(
                items={theory_item["id"]: theory_item},
                sandbox=_make_local_python_sandbox(),
            )

        self.assertNotIn("grader-user", str(ctx.exception))
        self.assertNotIn("top-secret-pw", str(ctx.exception))
        self.assertIn("credentials", str(ctx.exception).lower())


class TestGradeAPIL1ReferenceSanitization(unittest.TestCase):
    """End-to-end L-1 API tests for /v1/grade and /v1/answer-guard reference sanitization."""

    def test_grade_api_scrubs_markdown_case_whitespace_and_short_references(self) -> None:
        theory_item = _make_theory_item()
        theory_item["reference_answer_md"] = (
            "**B. Increasing n (for example 5-gram instead of 3-gram)**\n\n"
            "Self-attention computes scaled dot products between queries and keys."
        )
        leaking_llm = MockLLMClient(
            [
                json.dumps(
                    {
                        "criteria": [
                            {
                                "criterion_id": "c1_definitions",
                                "awarded_points": 3.0,
                                "status": "partial",
                                "explanation": "Internal teacher note.",
                                "correct_elements": [
                                    "Recalled self-attention computes scaled dot products between queries and keys"
                                ],
                                "missing_elements": [
                                    "Missing b. increasing   n (for example 5-gram instead of 3-gram)"
                                ],
                                "misconceptions": [],
                                "student_feedback": (
                                    "Review b. increasing n (for example 5-gram instead of 3-gram) "
                                    "and self-attention\tcomputes scaled dot products between queries and keys."
                                ),
                            },
                            {
                                "criterion_id": "c2_tradeoff_complexity",
                                "awarded_points": 2.0,
                                "status": "partial",
                                "explanation": "Internal note.",
                                "correct_elements": [],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Good intuition on x² complexity.",
                            },
                            {
                                "criterion_id": "c3_regularization",
                                "awarded_points": 2.0,
                                "status": "partial",
                                "explanation": "Internal note.",
                                "correct_elements": [],
                                "missing_elements": [],
                                "misconceptions": [],
                                "student_feedback": "Explain “L2 shrinkage” more clearly.",
                            },
                        ],
                        "overall_feedback": "Solid progress on x² and “regularization”.",
                    }
                )
            ]
        )
        deps = build_dependencies(
            items={theory_item["id"]: theory_item},
            sandbox=_make_local_python_sandbox(),
            llm_client=leaking_llm,
        )
        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_l1_grade",
                    "item_id": theory_item["id"],
                    "answer_text": "Bias is underfitting and variance is overfitting.",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 200)
        serialized = json.dumps(body).lower()
        self.assertNotIn("5-gram instead of 3-gram", serialized)
        self.assertNotIn("scaled dot products between queries and keys", serialized)
        # Ordinary feedback without confidential text stays intact
        self.assertEqual(body["criteria"][1]["comment"], "Good intuition on x² complexity.")
        self.assertEqual(
            body["criteria"][2]["comment"], "Explain “L2 shrinkage” more clearly."
        )
        self.assertIn("Good intuition on x² complexity.", body["feedback_md"])
        self.assertIn("Explain “L2 shrinkage” more clearly.", body["feedback_md"])
        self.assertNotIn("b. [instructor reference omitted]", body["feedback_md"].lower())

    def test_answer_guard_api_scrubs_reference_and_preserves_clean_feedback(self) -> None:
        theory_item = _make_theory_item()
        theory_item["reference_answer_md"] = (
            "**B. Increasing n (for example 5-gram instead of 3-gram)**"
        )
        guard_llm = MockLLMClient(
            [
                json.dumps(
                    {
                        "scope_status": "in_course",
                        "consistency_status": "contradictory",
                        "contradictions": [
                            "Contradicts b. increasing   n (for example 5-gram instead of 3-gram)."
                        ],
                        "missing_concepts": [],
                        "student_feedback": (
                            "Your answer disagrees with b. increasing n "
                            "(for example 5-gram instead of 3-gram)."
                        ),
                        "internal_reasoning": "Internal check.",
                    }
                ),
                json.dumps(
                    {
                        "scope_status": "in_course",
                        "consistency_status": "consistent",
                        "contradictions": [],
                        "missing_concepts": [],
                        "student_feedback": "Clear explanation of x² and “variance”!",
                        "internal_reasoning": "Consistent.",
                    }
                ),
            ]
        )
        deps = build_dependencies(
            items={theory_item["id"]: theory_item},
            sandbox=_make_local_python_sandbox(),
            llm_client=guard_llm,
        )

        # Leaking response is scrubbed
        s_leak, b_leak = handle_answer_guard_payload(
            json.dumps(
                {
                    "item_id": theory_item["id"],
                    "answer": "Decreasing n memorizes rare contexts.",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s_leak, 200)
        self.assertNotIn("5-gram instead of 3-gram", json.dumps(b_leak).lower())
        self.assertIn("[reference material omitted]", b_leak["feedback"])
        self.assertIn("[reference material omitted]", b_leak["issues"][0]["explanation"])

        # Clean response is preserved untouched
        s_clean, b_clean = handle_answer_guard_payload(
            json.dumps(
                {
                    "item_id": theory_item["id"],
                    "answer": "Higher n memorizes rarer contexts.",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s_clean, 200)
        self.assertEqual(b_clean["feedback"], "Clear explanation of x² and “variance”!")


class TestGradeAPIL3HTTPRequestValidation(unittest.TestCase):
    """Real HTTP/1.1 integration tests for L-3 request validation and connection safety."""

    def setUp(self) -> None:
        self.code_item = _make_pure_code_item()
        self.code_rubric = _make_pure_code_rubric()
        self.deps = build_dependencies(
            rubrics_dir=None,
            items={self.code_item["id"]: self.code_item},
            rubrics={self.code_rubric["rubric_id"]: self.code_rubric},
            sandbox=_make_local_python_sandbox(),
        )
        try:
            self.server = create_http_server(self.deps, host="127.0.0.1", port=0)
        except PermissionError as exc:
            self.skipTest(f"Local TCP socket bind blocked by environment: {exc}")
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _raw_http_exchange(
        self,
        raw_request: bytes,
        *,
        half_close_write: bool = False,
    ) -> tuple[int, dict[str, str], dict[str, Any], bool]:
        """Send raw HTTP/1.1 bytes over TCP and return (status, lower_headers, json_body, eof_after)."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
            sock.sendall(raw_request)
            if half_close_write:
                sock.shutdown(socket.SHUT_WR)
            sock.settimeout(3.0)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
                joined = b"".join(chunks)
                if b"\r\n\r\n" in joined:
                    head_raw, body_raw = joined.split(b"\r\n\r\n", 1)
                    headers_tmp: dict[str, str] = {}
                    for line in head_raw.decode("iso-8859-1").split("\r\n")[1:]:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            headers_tmp[k.strip().lower()] = v.strip()
                    cl = int(headers_tmp.get("content-length", "0"))
                    if len(body_raw) >= cl:
                        break
            full = b"".join(chunks)
            head_raw, body_raw = full.split(b"\r\n\r\n", 1)
            lines = head_raw.decode("iso-8859-1").split("\r\n")
            status = int(lines[0].split(" ", 2)[1])
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            cl = int(headers.get("content-length", "0"))
            body = json.loads(body_raw[:cl].decode("utf-8"))

            # Verify whether the server closed the TCP connection.
            eof_after = False
            try:
                sock.settimeout(0.5)
                trailing = sock.recv(1)
                eof_after = trailing == b""
            except (TimeoutError, ConnectionResetError, OSError):
                eof_after = True
            return status, headers, body, eof_after

    def _valid_post_body(self, route: str) -> bytes:
        if route == "/v1/grade":
            return json.dumps(
                {
                    "student_id": "stu_l3",
                    "item_id": self.code_item["id"],
                    "answer_code": "def square(x):\n    return x * x\n",
                }
            ).encode("utf-8")
        if route == "/v1/verify":
            return json.dumps({"content": "Bias is underfitting.", "kind": "answer"}).encode(
                "utf-8"
            )
        return json.dumps({"question": "What is BPE?"}).encode("utf-8")

    def test_content_type_validation_across_all_post_routes(self) -> None:
        for route in ("/v1/grade", "/v1/verify", "/v1/answer-guard"):
            payload = self._valid_post_body(route)

            # Valid Content-Type variants (case-insensitive + UTF-8 charset)
            for valid_ct in (
                "application/json",
                "APPLICATION/JSON",
                "application/json; charset=utf-8",
                'Application/Json; CHARSET="UTF-8"',
            ):
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                try:
                    conn.request(
                        "POST",
                        route,
                        body=payload,
                        headers={"Content-Type": valid_ct},
                    )
                    resp = conn.getresponse()
                    resp.read()
                    self.assertEqual(resp.status, 200, f"route={route}, ct={valid_ct}")
                finally:
                    conn.close()

            # Missing Content-Type -> 415 + Connection: close
            req_missing = (
                f"POST {route} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"\r\n"
            ).encode("ascii") + payload
            st, hdrs, body, closed = self._raw_http_exchange(req_missing)
            self.assertEqual(st, 415)
            self.assertEqual(body["error"]["code"], "unsupported_media_type")
            self.assertEqual(hdrs.get("connection"), "close")
            self.assertTrue(closed)

            # Duplicate Content-Type -> 415 + Connection: close
            req_dup = (
                f"POST {route} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"\r\n"
            ).encode("ascii") + payload
            st_d, hdrs_d, body_d, closed_d = self._raw_http_exchange(req_dup)
            self.assertEqual(st_d, 415)
            self.assertEqual(body_d["error"]["code"], "unsupported_media_type")
            self.assertEqual(hdrs_d.get("connection"), "close")
            self.assertTrue(closed_d)

            # Unsupported / malformed Content-Type values -> 415 + Connection: close
            for bad_ct in (
                "text/plain",
                "application/x-www-form-urlencoded",
                "application/json; charset=iso-8859-1",
                "application/json;",
                "application/json; foo=bar",
                'application/json; charset="utf-8',
            ):
                req_bad = (
                    f"POST {route} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"Content-Type: {bad_ct}\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    f"\r\n"
                ).encode("ascii") + payload
                st_b, hdrs_b, body_b, closed_b = self._raw_http_exchange(req_bad)
                self.assertEqual(st_b, 415, f"route={route}, bad_ct={bad_ct}")
                self.assertEqual(body_b["error"]["code"], "unsupported_media_type")
                self.assertEqual(hdrs_b.get("connection"), "close")
                self.assertTrue(closed_b)

    def test_content_length_validation_and_oversized_requests(self) -> None:
        payload = self._valid_post_body("/v1/verify")

        # Missing Content-Length -> 400 + Connection: close
        req_missing = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"\r\n"
        ).encode("ascii")
        st, hdrs, body, closed = self._raw_http_exchange(req_missing)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

        # Duplicate Content-Length -> 400 + Connection: close
        req_dup = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"\r\n"
        ).encode("ascii") + payload
        st_d, hdrs_d, body_d, closed_d = self._raw_http_exchange(req_dup)
        self.assertEqual(st_d, 400)
        self.assertEqual(body_d["error"]["code"], "bad_request")
        self.assertEqual(hdrs_d.get("connection"), "close")
        self.assertTrue(closed_d)

        # Negative, signed, underscored, non-digit, and non-ASCII Content-Length -> 400 + close
        for bad_cl in ("-1", "+5", "1_0", "abc", "2, 2", ""):
            req_bad = (
                f"POST /v1/verify HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {bad_cl}\r\n"
                f"\r\n"
            ).encode("ascii")
            st_b, hdrs_b, body_b, closed_b = self._raw_http_exchange(req_bad)
            self.assertEqual(st_b, 400, f"bad_cl={bad_cl!r}")
            self.assertEqual(body_b["error"]["code"], "bad_request")
            self.assertEqual(hdrs_b.get("connection"), "close")
            self.assertTrue(closed_b)

        # Oversized Content-Length -> 413 + Connection: close
        req_big = (
            f"POST /v1/grade HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 1048577\r\n"
            f"\r\n"
        ).encode("ascii") + (b"A" * 128)
        st_413, hdrs_413, body_413, closed_413 = self._raw_http_exchange(req_big)
        self.assertEqual(st_413, 413)
        self.assertEqual(body_413["error"]["code"], "payload_too_large")
        self.assertEqual(hdrs_413.get("connection"), "close")
        self.assertTrue(closed_413)

    def test_truncated_request_body_returns_400_and_closes_connection(self) -> None:
        partial_body = b'{"content": "ok"}'
        req_trunc = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(partial_body) + 20}\r\n"
            f"\r\n"
        ).encode("ascii") + partial_body
        st, hdrs, body, closed = self._raw_http_exchange(req_trunc, half_close_write=True)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertIn("Incomplete", body["error"]["message"])
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

    def test_transfer_encoding_rejected_alone_and_with_content_length(self) -> None:
        payload = self._valid_post_body("/v1/verify")
        chunked_body = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"

        # Transfer-Encoding alone -> 400 + Connection: close
        req_te = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"\r\n"
        ).encode("ascii") + chunked_body
        st, hdrs, body, closed = self._raw_http_exchange(req_te)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

        # Transfer-Encoding + Content-Length -> 400 + Connection: close
        req_te_cl = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"\r\n"
        ).encode("ascii") + payload
        st2, hdrs2, body2, closed2 = self._raw_http_exchange(req_te_cl)
        self.assertEqual(st2, 400)
        self.assertEqual(body2["error"]["code"], "bad_request")
        self.assertEqual(hdrs2.get("connection"), "close")
        self.assertTrue(closed2)

    def test_get_health_with_body_headers_rejected_and_closed(self) -> None:
        req_cl = (
            f"GET /health HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Length: 4\r\n"
            f"\r\n"
            f"body"
        ).encode("ascii")
        st, hdrs, body, closed = self._raw_http_exchange(req_cl)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

        req_te = (
            f"GET /health HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"\r\n"
            f"0\r\n\r\n"
        ).encode("ascii")
        st2, hdrs2, body2, closed2 = self._raw_http_exchange(req_te)
        self.assertEqual(st2, 400)
        self.assertEqual(body2["error"]["code"], "bad_request")
        self.assertEqual(hdrs2.get("connection"), "close")
        self.assertTrue(closed2)

    def test_non_finite_json_rejected_consistently_on_all_post_routes(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            for route, raw_json in (
                ("/v1/grade", b'{"student_id":"s1","item_id":"qa_1","answer_text":"x","extra":NaN}'),
                ("/v1/verify", b'{"content":"ok","kind":"answer","rubric":{"total_points":Infinity}}'),
                ("/v1/answer-guard", b'{"question":"What is BPE?","rubric":{"total_points":-Infinity}}'),
            ):
                conn.request(
                    "POST",
                    route,
                    body=raw_json,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 400, f"route={route}")
                self.assertEqual(body["error"]["code"], "bad_request")
                self.assertIn("non-finite", body["error"]["message"].lower())
        finally:
            conn.close()

    def test_keep_alive_reuse_for_valid_requests_and_trailing_slash_404(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/health")
            r1 = conn.getresponse()
            self.assertEqual(r1.status, 200)
            r1.read()

            conn.request(
                "POST",
                "/v1/verify",
                body=self._valid_post_body("/v1/verify"),
                headers={"Content-Type": "application/json"},
            )
            r2 = conn.getresponse()
            self.assertEqual(r2.status, 200)
            r2.read()

            conn.request("GET", "/health")
            r3 = conn.getresponse()
            self.assertEqual(r3.status, 200)
            r3.read()
        finally:
            conn.close()

        for method, trailing_route in (
            ("GET", "/health/"),
            ("POST", "/v1/grade/"),
            ("POST", "/v1/verify/"),
            ("POST", "/v1/answer-guard/"),
        ):
            c404 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                headers = {"Content-Type": "application/json"} if method == "POST" else {}
                body_bytes = b"{}" if method == "POST" else None
                c404.request(method, trailing_route, body=body_bytes, headers=headers)
                r404 = c404.getresponse()
                data = json.loads(r404.read().decode("utf-8"))
                self.assertEqual(r404.status, 404, f"{method} {trailing_route}")
                self.assertEqual(data["error"]["code"], "not_found")
                self.assertIsNone(r404.getheader("Allow"))
            finally:
                c404.close()

    def test_truncated_body_write_failure_does_not_attempt_second_response(self) -> None:
        handler_cls = create_http_handler(self.deps)

        # Case 1: Truncated body -> _send_json_and_close raises BrokenPipeError.
        # Must not be caught by a broad handler that attempts a second _send_json call.
        headers = Message()
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = "40"

        handler = handler_cls.__new__(handler_cls)
        handler.path = "/v1/verify"
        handler.command = "POST"
        handler.headers = headers
        handler.close_connection = False
        handler.rfile = io.BytesIO(b'{"content":')
        handler.wfile = io.BytesIO()
        mock_send = MagicMock(side_effect=BrokenPipeError("Client disconnected"))
        handler._send_json = mock_send  # type: ignore[method-assign]

        with self.assertRaises(BrokenPipeError):
            handler.do_POST()

        self.assertTrue(handler.close_connection)
        self.assertEqual(mock_send.call_count, 1)
        sent_status, sent_payload = mock_send.call_args.args
        self.assertEqual(sent_status, 400)
        self.assertEqual(sent_payload["error"]["code"], "bad_request")
        self.assertEqual(
            mock_send.call_args.kwargs.get("extra_headers"),
            {"Connection": "close"},
        )

        # Case 2: OSError during rfile.read -> marks connection closed, sends no response.
        handler_err = handler_cls.__new__(handler_cls)
        handler_err.path = "/v1/verify"
        handler_err.command = "POST"
        handler_err.headers = headers
        handler_err.close_connection = False
        handler_err.rfile = MagicMock()
        handler_err.rfile.read.side_effect = ConnectionResetError("Peer reset")
        handler_err.wfile = io.BytesIO()
        mock_send_err = MagicMock()
        handler_err._send_json = mock_send_err  # type: ignore[method-assign]

        handler_err.do_POST()
        self.assertTrue(handler_err.close_connection)
        self.assertEqual(mock_send_err.call_count, 0)

    def test_differently_cased_conflicting_duplicate_content_length_rejected(self) -> None:
        payload = self._valid_post_body("/v1/verify")
        req = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 2\r\n"
            f"content-length: {len(payload)}\r\n"
            f"\r\n"
        ).encode("ascii") + payload
        st, hdrs, body, closed = self._raw_http_exchange(req)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertIn("Duplicate", body["error"]["message"])
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

    def test_duplicate_charset_parameter_in_content_type_rejected(self) -> None:
        payload = self._valid_post_body("/v1/verify")
        req = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json; charset=utf-8; CHARSET=utf-8\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"\r\n"
        ).encode("ascii") + payload
        st, hdrs, body, closed = self._raw_http_exchange(req)
        self.assertEqual(st, 415)
        self.assertEqual(body["error"]["code"], "unsupported_media_type")
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)

    def test_non_ascii_unicode_digits_in_content_length_rejected(self) -> None:
        # 1) Direct handler check with Arabic-Indic digits U+0661 U+0662 ("١٢")
        handler_cls = create_http_handler(self.deps)
        headers = Message()
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = "\u0661\u0662"

        handler = handler_cls.__new__(handler_cls)
        handler.path = "/v1/verify"
        handler.command = "POST"
        handler.headers = headers
        handler.close_connection = False
        handler.rfile = io.BytesIO(b"{}")
        handler.wfile = io.BytesIO()
        sent: dict[str, Any] = {}

        def _capture_send(
            status_code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            sent["status"] = status_code
            sent["payload"] = payload
            sent["extra_headers"] = extra_headers

        handler._send_json = _capture_send  # type: ignore[method-assign]
        handler.do_POST()
        self.assertEqual(sent["status"], 400)
        self.assertEqual(sent["payload"]["error"]["code"], "bad_request")
        self.assertEqual(sent["extra_headers"], {"Connection": "close"})
        self.assertTrue(handler.close_connection)

        # 2) Live TCP exchange with UTF-8 encoded Arabic-Indic digits
        req = (
            f"POST /v1/verify HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: \u0661\u0662\r\n"
            f"\r\n"
        ).encode("utf-8")
        st, hdrs, body, closed = self._raw_http_exchange(req)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertEqual(hdrs.get("connection"), "close")
        self.assertTrue(closed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
