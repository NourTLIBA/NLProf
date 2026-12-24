"""Unit and opt-in live integration tests for services/grader/ollama_client.py."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from answer_guard import AnswerGuard, ConsistencyStatus, ScopeStatus  # noqa: E402
from app import build_dependencies, handle_grade_payload  # noqa: E402
from ollama_client import (  # noqa: E402
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaLLMClient,
    build_ollama_llm_config_from_env,
    resolve_ollama_base_url,
)
from rubric_validator import validate_rubric  # noqa: E402
from theory_scorer import (  # noqa: E402
    LLMConfig,
    LLMProviderError,
    LLMResponseValidationError,
    LLMTimeoutError,
    MockLLMClient,
    TheoryScorer,
)


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return False


def _ollama_chat_envelope(content: str) -> bytes:
    return json.dumps(
        {
            "model": "qwen2.5:3b",
            "message": {"role": "assistant", "content": content},
            "done": True,
        }
    ).encode("utf-8")


def _sample_ml_rubric() -> dict[str, Any]:
    path = REPO_ROOT / "data" / "rubrics" / "example_ml_theory.json"
    return validate_rubric(json.loads(path.read_text(encoding="utf-8")))


def _valid_ml_judge_payload() -> dict[str, Any]:
    return {
        "criteria": [
            {
                "criterion_id": "c1_definitions",
                "awarded_points": 4.0,
                "status": "correct",
                "explanation": "Defined bias, variance, and noise.",
                "correct_elements": ["Bias", "Variance", "Irreducible noise"],
                "missing_elements": [],
                "misconceptions": [],
                "student_feedback": "Clear definitions of bias, variance, and noise.",
            },
            {
                "criterion_id": "c2_tradeoff_complexity",
                "awarded_points": 3.0,
                "status": "correct",
                "explanation": "Explained complexity tradeoff.",
                "correct_elements": ["U-shaped curve"],
                "missing_elements": [],
                "misconceptions": [],
                "student_feedback": "Accurately explained the complexity tradeoff.",
            },
            {
                "criterion_id": "c3_regularization",
                "awarded_points": 3.0,
                "status": "correct",
                "explanation": "Explained L2 shrinkage.",
                "correct_elements": ["L2 shrinkage"],
                "missing_elements": [],
                "misconceptions": [],
                "student_feedback": "Correctly explained L2 regularization.",
            },
        ],
        "overall_feedback": "Complete and accurate explanation.",
    }


class TestOllamaLLMClientUnit(unittest.TestCase):
    """Offline unit tests for OllamaLLMClient, error mapping, and app wiring."""

    def test_successful_json_generation_and_payload_transmission(self) -> None:
        captured: dict[str, Any] = {}
        expected_json = {"scope_status": "in_course", "student_feedback": "Valid NLP topic."}

        def _fake_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
            captured["url"] = request.full_url
            captured["method"] = request.get_method()
            captured["headers"] = dict(request.header_items())
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(_ollama_chat_envelope(json.dumps(expected_json)))

        client = OllamaLLMClient(base_url="http://example-ollama:11434/")
        config = LLMConfig(
            model="qwen2.5:3b",
            temperature=0.25,
            max_tokens=512,
            timeout_seconds=17.5,
        )

        with patch("ollama_client.urllib.request.urlopen", side_effect=_fake_urlopen):
            result = client.generate_json(
                system_prompt="System judge instructions.",
                user_prompt="User grading payload.",
                config=config,
            )

        self.assertEqual(result, expected_json)
        self.assertEqual(captured["url"], "http://example-ollama:11434/api/chat")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["timeout"], 17.5)
        self.assertEqual(captured["headers"].get("Content-type"), "application/json")
        self.assertEqual(
            captured["body"],
            {
                "model": "qwen2.5:3b",
                "messages": [
                    {"role": "system", "content": "System judge instructions."},
                    {"role": "user", "content": "User grading payload."},
                ],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": 0.25,
                    "num_predict": 512,
                },
            },
        )

    def test_base_url_resolution_precedence_and_validation(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_ollama_base_url(), DEFAULT_OLLAMA_URL)

        with patch.dict(
            os.environ,
            {
                "NLPROF_OLLAMA_URL": "http://10.0.0.5:11434/",
                "OLLAMA_BASE_URL": "http://10.0.0.6:11434",
                "OLLAMA_HOST": "10.0.0.7:11434",
            },
            clear=True,
        ):
            self.assertEqual(resolve_ollama_base_url(), "http://10.0.0.5:11434")
            self.assertEqual(
                resolve_ollama_base_url("https://custom.local:8443/"),
                "https://custom.local:8443",
            )

        with patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:11434"}, clear=True):
            self.assertEqual(resolve_ollama_base_url(), "http://127.0.0.1:11434")

        with self.assertRaises(ValueError):
            OllamaLLMClient(base_url="ftp://invalid-scheme:11434")

    def test_embedded_credentials_in_ollama_url_are_rejected_without_leaking(self) -> None:
        credential_urls = [
            "http://alice:s3cr3t@internal-ollama.corp:11434",
            "https://alice@internal-ollama.corp:11434",
            "http://:s3cr3t@internal-ollama.corp:11434",
            "ftp://alice:s3cr3t@internal-ollama.corp:11434",
        ]
        for bad_url in credential_urls:
            with self.assertRaises(ValueError) as ctx:
                OllamaLLMClient(base_url=bad_url)
            msg = str(ctx.exception)
            self.assertIn("credentials", msg.lower())
            self.assertNotIn("alice", msg)
            self.assertNotIn("s3cr3t", msg)
            self.assertNotIn("internal-ollama.corp", msg)

        for env_key, env_val in (
            ("NLPROF_OLLAMA_URL", "http://alice:s3cr3t@internal-ollama.corp:11434"),
            ("OLLAMA_BASE_URL", "http://alice:s3cr3t@internal-ollama.corp:11434"),
            ("OLLAMA_HOST", "alice:s3cr3t@internal-ollama.corp:11434"),
        ):
            with (
                patch.dict(os.environ, {env_key: env_val}, clear=True),
                self.assertRaises(ValueError) as ctx,
            ):
                resolve_ollama_base_url()
            msg = str(ctx.exception)
            self.assertIn("credentials", msg.lower())
            self.assertNotIn("alice", msg)
            self.assertNotIn("s3cr3t", msg)

        with (
            patch.dict(
                os.environ,
                {
                    "NLPROF_LLM_PROVIDER": "ollama",
                    "NLPROF_OLLAMA_URL": "http://alice:s3cr3t@internal-ollama.corp:11434",
                },
                clear=True,
            ),
            self.assertRaises(ValueError) as ctx,
        ):
            build_dependencies(rubrics_dir=None)
        self.assertNotIn("alice", str(ctx.exception))
        self.assertNotIn("s3cr3t", str(ctx.exception))

        # Normal URLs without credentials remain valid (including IPv6).
        self.assertEqual(
            resolve_ollama_base_url("http://[::1]:11434/"),
            "http://[::1]:11434",
        )

    def test_invalid_json_or_non_object_content_raises_validation_error(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b")

        for bad_content in ("not valid json", "[]", '"just a string"', "42"):
            with (
                patch(
                    "ollama_client.urllib.request.urlopen",
                    return_value=_FakeHTTPResponse(_ollama_chat_envelope(bad_content)),
                ),
                self.assertRaises(LLMResponseValidationError),
            ):
                client.generate_json("sys", "usr", config)

    def test_http_error_maps_to_llm_provider_error(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b")

        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:11434/api/chat",
            code=500,
            msg="Internal Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"model runner crashed"}'),
        )
        try:
            with (
                patch("ollama_client.urllib.request.urlopen", side_effect=http_err),
                self.assertRaises(LLMProviderError) as ctx,
            ):
                client.generate_json("sys", "usr", config)
        finally:
            http_err.close()
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertIn("model runner crashed", str(ctx.exception))

    def test_connection_error_maps_to_llm_provider_error(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b")

        url_err = urllib.error.URLError(ConnectionRefusedError("Connection refused"))
        with (
            patch("ollama_client.urllib.request.urlopen", side_effect=url_err),
            self.assertRaises(LLMProviderError) as ctx,
        ):
            client.generate_json("sys", "usr", config)
        self.assertNotIsInstance(ctx.exception, LLMTimeoutError)
        self.assertIn("Failed to connect", str(ctx.exception))

    def test_timeout_errors_map_to_llm_timeout_error(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b", timeout_seconds=2.5)

        for timeout_exc in (
            TimeoutError("timed out"),
            urllib.error.URLError(TimeoutError("timed out")),
        ):
            with (
                patch("ollama_client.urllib.request.urlopen", side_effect=timeout_exc),
                self.assertRaises(LLMTimeoutError) as ctx,
            ):
                client.generate_json("sys", "usr", config)
            self.assertIsInstance(ctx.exception, LLMProviderError)
            self.assertIsInstance(ctx.exception, TimeoutError)

    def test_empty_and_malformed_ollama_responses_raise_provider_error(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b")

        malformed_bodies = [
            b"",
            b"   \n  ",
            b"\xff\xfe",
            b"{not-json",
            b"[]",
            json.dumps({"error": "model 'missing' not found"}).encode("utf-8"),
            json.dumps({"done": True}).encode("utf-8"),
            json.dumps({"message": "not-a-dict"}).encode("utf-8"),
            json.dumps({"message": {"role": "assistant", "content": ""}}).encode("utf-8"),
            json.dumps({"message": {"role": "assistant", "content": None}}).encode("utf-8"),
        ]

        for body in malformed_bodies:
            with (
                patch(
                    "ollama_client.urllib.request.urlopen",
                    return_value=_FakeHTTPResponse(body),
                ),
                self.assertRaises(LLMProviderError),
            ):
                client.generate_json("sys", "usr", config)

    def test_theory_scorer_retries_and_recovers_with_ollama_client(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        config = LLMConfig(model="qwen2.5:3b", temperature=0.0, max_json_retries=1)
        scorer = TheoryScorer(client, config=config)
        rubric = _sample_ml_rubric()

        responses = [
            _FakeHTTPResponse(_ollama_chat_envelope("{bad json")),
            _FakeHTTPResponse(_ollama_chat_envelope(json.dumps(_valid_ml_judge_payload()))),
        ]
        with patch("ollama_client.urllib.request.urlopen", side_effect=responses) as mock_open:
            report = scorer.score_report(
                question="Explain the bias-variance tradeoff.",
                student_answer="Bias is systematic error and variance is sensitivity to data.",
                rubric=rubric,
            )

        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(report.teacher.attempts_used, 2)
        self.assertEqual(report.student.awarded_points, 10.0)

    def test_answer_guard_retries_and_fails_safely_with_ollama_client(self) -> None:
        client = OllamaLLMClient(base_url="http://127.0.0.1:11434")
        guard = AnswerGuard(client, config=LLMConfig(model="qwen2.5:3b", max_json_retries=1))

        recover_responses = [
            _FakeHTTPResponse(_ollama_chat_envelope("not json")),
            _FakeHTTPResponse(
                _ollama_chat_envelope(
                    json.dumps(
                        {
                            "scope_status": "in_course",
                            "consistency_status": "uncertain",
                            "contradictions": [],
                            "missing_concepts": [],
                            "student_feedback": "Valid NLP course question.",
                            "internal_reasoning": "Matches T08.",
                        }
                    )
                )
            ),
        ]
        with patch("ollama_client.urllib.request.urlopen", side_effect=recover_responses):
            res = guard.check_scope("How does self-attention work in Transformers?")
        self.assertTrue(res.allowed)
        self.assertEqual(res.scope_status, ScopeStatus.IN_COURSE)

        # Exhausted invalid JSON -> GUARD_INVALID_RESPONSE
        fail_responses = [
            _FakeHTTPResponse(_ollama_chat_envelope("bad1")),
            _FakeHTTPResponse(_ollama_chat_envelope("bad2")),
        ]
        with patch("ollama_client.urllib.request.urlopen", side_effect=fail_responses):
            fail_res = guard.check_scope("Explain BPE.")
        self.assertFalse(fail_res.allowed)
        self.assertEqual(fail_res.scope_status, ScopeStatus.UNAVAILABLE)
        self.assertEqual(fail_res.consistency_status, ConsistencyStatus.UNCERTAIN)
        self.assertEqual(fail_res.issues[0].rule, "GUARD_INVALID_RESPONSE")

    def test_build_dependencies_preserves_default_and_explicit_client_precedence(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            deps_default = build_dependencies(rubrics_dir=None)
        self.assertIsNone(deps_default.theory_scorer)
        self.assertIsNone(deps_default.answer_guard)

        # Explicit MockLLMClient overrides NLPROF_LLM_PROVIDER=ollama
        mock_client = MockLLMClient([])
        with patch.dict(os.environ, {"NLPROF_LLM_PROVIDER": "ollama"}, clear=True):
            deps_mock = build_dependencies(rubrics_dir=None, llm_client=mock_client)
        self.assertIsNotNone(deps_mock.theory_scorer)
        self.assertIs(deps_mock.theory_scorer.llm_client, mock_client)  # type: ignore[union-attr]
        self.assertIs(deps_mock.answer_guard.llm_client, mock_client)  # type: ignore[union-attr]

        # Env provider selects OllamaLLMClient and config from env
        with patch.dict(
            os.environ,
            {
                "NLPROF_LLM_PROVIDER": "ollama",
                "NLPROF_OLLAMA_URL": "http://172.29.176.1:11434",
                "NLPROF_LLM_MODEL": "qwen2.5:3b",
                "NLPROF_LLM_TEMPERATURE": "0.0",
                "NLPROF_LLM_MAX_TOKENS": "1024",
                "NLPROF_LLM_TIMEOUT_SECONDS": "45",
                "NLPROF_LLM_MAX_JSON_RETRIES": "1",
            },
            clear=True,
        ):
            deps_ollama = build_dependencies(rubrics_dir=None)
            cfg = build_ollama_llm_config_from_env()

        self.assertIsNotNone(deps_ollama.theory_scorer)
        self.assertIsNotNone(deps_ollama.answer_guard)
        self.assertIsInstance(deps_ollama.theory_scorer.llm_client, OllamaLLMClient)  # type: ignore[union-attr]
        self.assertEqual(
            deps_ollama.theory_scorer.llm_client.base_url,  # type: ignore[union-attr]
            "http://172.29.176.1:11434",
        )
        self.assertEqual(cfg.model, DEFAULT_OLLAMA_MODEL)
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertEqual(cfg.timeout_seconds, 45.0)
        self.assertEqual(cfg.max_json_retries, 1)

        with self.assertRaises(ValueError):
            build_dependencies(rubrics_dir=None, llm_provider="unknown-provider")

    def test_grade_api_end_to_end_with_mocked_ollama_http(self) -> None:
        rubric = _sample_ml_rubric()
        item = {
            "id": "qa_ollama_e2e_01",
            "type": "theory",
            "topic_ids": ["T06"],
            "difficulty": 2,
            "question_md": "Explain the bias-variance tradeoff and L2 regularization.",
            "reference_answer_md": (
                "Bias is systematic underfitting error; variance is sensitivity to training samples."
            ),
            "rubric_id": rubric["rubric_id"],
            "source": "E01",
        }
        with patch.dict(
            os.environ,
            {
                "NLPROF_LLM_PROVIDER": "ollama",
                "NLPROF_OLLAMA_URL": "http://127.0.0.1:11434",
                "NLPROF_LLM_MODEL": "qwen2.5:3b",
            },
            clear=True,
        ):
            deps = build_dependencies(
                rubrics_dir=None,
                items={item["id"]: item},
                rubrics={rubric["rubric_id"]: rubric},
            )

        req_bytes = json.dumps(
            {
                "student_id": "stu_ollama_1",
                "item_id": item["id"],
                "answer_text": "Bias is underfitting error and variance is sensitivity to data; L2 shrinks weights.",
            }
        ).encode("utf-8")

        with patch(
            "ollama_client.urllib.request.urlopen",
            return_value=_FakeHTTPResponse(_ollama_chat_envelope(json.dumps(_valid_ml_judge_payload()))),
        ):
            status, body = handle_grade_payload(req_bytes, deps)

        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 10.0)
        self.assertEqual(body["max_score"], 10.0)

    def test_concurrency_limit_queue_timeout_and_permit_release(self) -> None:
        import threading
        import time

        from ollama_client import (
            ENV_OLLAMA_MAX_CONCURRENCY,
            ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS,
            resolve_ollama_max_concurrency,
            resolve_ollama_queue_timeout,
        )

        # Validation of env and constructor args
        with patch.dict(
            os.environ,
            {
                ENV_OLLAMA_MAX_CONCURRENCY: "2",
                ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS: "5.5",
            },
            clear=True,
        ):
            self.assertEqual(resolve_ollama_max_concurrency(), 2)
            self.assertEqual(resolve_ollama_queue_timeout(), 5.5)

        with self.assertRaises(ValueError):
            OllamaLLMClient(base_url="http://127.0.0.1:11434", max_concurrent_requests=0)
        with self.assertRaises(ValueError):
            OllamaLLMClient(base_url="http://127.0.0.1:11434", queue_timeout_seconds=-1.0)

        # Concurrency limit = 1 blocks second caller until queue_timeout_seconds expires
        started = threading.Event()
        release = threading.Event()
        in_flight = 0
        peak_in_flight = 0
        lock = threading.Lock()

        def _slow_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
            nonlocal in_flight, peak_in_flight
            with lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
            try:
                started.set()
                release.wait(timeout=2.0)
                return _FakeHTTPResponse(_ollama_chat_envelope('{"ok": true}'))
            finally:
                with lock:
                    in_flight -= 1

        client = OllamaLLMClient(
            base_url="http://127.0.0.1:11434",
            max_concurrent_requests=1,
            queue_timeout_seconds=0.05,
        )
        cfg = LLMConfig(model="qwen2.5:3b", timeout_seconds=5.0)
        results: list[dict[str, Any]] = []

        with patch("ollama_client.urllib.request.urlopen", side_effect=_slow_urlopen):
            t = threading.Thread(target=lambda: results.append(client.generate_json("s", "u", cfg)))
            t.start()
            self.assertTrue(started.wait(timeout=1.0))
            self.assertEqual(client.active_requests, 1)

            with self.assertRaises(LLMTimeoutError) as ctx:
                client.generate_json("s", "u2", cfg)
            self.assertIn("concurrency limit", str(ctx.exception).lower())

            release.set()
            t.join(timeout=2.0)

        self.assertEqual(peak_in_flight, 1)
        self.assertEqual(client.active_requests, 0)
        self.assertEqual(results, [{"ok": True}])

        # Permit is released after provider error so subsequent request succeeds
        with (
            patch(
                "ollama_client.urllib.request.urlopen",
                side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
            ),
            self.assertRaises(LLMProviderError),
        ):
            client.generate_json("s", "u3", cfg)
        self.assertEqual(client.active_requests, 0)

        # Shared timeout deducts queue wait when queue_timeout_seconds is None
        captured_timeouts: list[float] = []
        client_shared = OllamaLLMClient(
            base_url="http://127.0.0.1:11434",
            max_concurrent_requests=1,
            queue_timeout_seconds=None,
        )
        started2 = threading.Event()

        def _timed_urlopen(request: Any, timeout: float) -> _FakeHTTPResponse:
            captured_timeouts.append(timeout)
            if len(captured_timeouts) == 1:
                started2.set()
                time.sleep(0.12)
            return _FakeHTTPResponse(_ollama_chat_envelope('{"ok": true}'))

        with patch("ollama_client.urllib.request.urlopen", side_effect=_timed_urlopen):
            t1 = threading.Thread(target=lambda: client_shared.generate_json("s", "u1", cfg))
            t1.start()
            self.assertTrue(started2.wait(timeout=1.0))
            client_shared.generate_json("s", "u2", cfg)
            t1.join(timeout=2.0)

        self.assertEqual(len(captured_timeouts), 2)
        self.assertEqual(captured_timeouts[0], 5.0)
        self.assertLess(captured_timeouts[1], 4.95)
        self.assertEqual(client_shared.active_requests, 0)


def _live_smoke_rubric() -> dict[str, Any]:
    """Build a compact 1-criterion rubric suitable for CPU-bound live model tests."""
    return validate_rubric(
        {
            "rubric_id": "rubric_live_ollama_smoke_01",
            "title": "Bias and Variance Definitions",
            "version": "1.0",
            "question_type": "theory",
            "topic_ids": ["T01"],
            "total_points": 4,
            "criteria": [
                {
                    "id": "c1_definitions",
                    "name": "Bias and Variance Definitions",
                    "description": "Defines bias and variance in generalization error.",
                    "criterion_type": "concept",
                    "points": 4,
                    "evaluation_method": "llm_semantic",
                    "expected_elements": [
                        "Bias is systematic error from overly simple assumptions (underfitting).",
                        "Variance is sensitivity to fluctuations in the training set (overfitting).",
                    ],
                }
            ],
        }
    )


@unittest.skipUnless(
    os.environ.get("NLPROF_RUN_OLLAMA_INTEGRATION") == "1",
    "Opt-in live Ollama integration test; set NLPROF_RUN_OLLAMA_INTEGRATION=1 to run.",
)
class TestOllamaLiveIntegration(unittest.TestCase):
    """Optional live integration tests against a running Ollama server."""

    def test_live_ollama_theory_scorer_and_answer_guard(self) -> None:
        client = OllamaLLMClient()
        env_config = build_ollama_llm_config_from_env()
        raw_timeout = os.environ.get("NLPROF_OLLAMA_INTEGRATION_TIMEOUT_SECONDS", "").strip()
        integration_timeout = float(raw_timeout) if raw_timeout else max(env_config.timeout_seconds, 120.0)
        config = LLMConfig(
            model=env_config.model,
            temperature=env_config.temperature,
            max_tokens=min(env_config.max_tokens, 768),
            timeout_seconds=integration_timeout,
            max_json_retries=env_config.max_json_retries,
        )
        rubric = _live_smoke_rubric()

        scorer = TheoryScorer(client, config=config)
        report = scorer.score_report(
            question="Explain bias and variance in machine learning.",
            student_answer=(
                "Bias is systematic error from overly simple assumptions (underfitting), "
                "and variance is sensitivity to fluctuations in the training set (overfitting)."
            ),
            rubric=rubric,
        )
        self.assertGreater(report.student.awarded_points, 0.0)
        self.assertLessEqual(report.student.awarded_points, report.student.max_points)

        guard = AnswerGuard(client, config=config)
        guard_res = guard.check_scope("How does scaled dot-product attention work in Transformers?")
        self.assertTrue(guard_res.allowed)
        self.assertEqual(guard_res.scope_status, ScopeStatus.IN_COURSE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
