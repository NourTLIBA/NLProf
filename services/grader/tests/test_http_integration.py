"""True end-to-end HTTP integration tests for the NLProf Grader Service (H-6).

Exercises the real ``ThreadingHTTPServer`` bound to ``127.0.0.1:0`` over TCP
with the real train/dev dataset registries:
- Real HTTP + real dataset/rubric (`QA016`) + real Docker sandbox execution
  (skips cleanly when Docker or the sandbox image is unavailable).
- Opt-in real HTTP + real dataset/rubric (`QA001`) + real Ollama provider
  (enabled only when ``NLPROF_RUN_OLLAMA_HTTP_INTEGRATION=1``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (  # noqa: E402
    DEFAULT_RUBRICS_DIR,
    DEFAULT_RUNTIME_ITEMS_JSONL_PATHS,
    DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS,
    GraderDependencies,
    build_dependencies,
    create_http_server,
)
from ollama_client import (  # noqa: E402
    OllamaLLMClient,
    build_ollama_llm_config_from_env,
)
from sandbox_runner import (  # noqa: E402
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)
from submission_repository import is_stdlib_code_debug_item  # noqa: E402
from theory_scorer import LLMConfig, MockLLMClient  # noqa: E402

ENV_RUN_OLLAMA_HTTP_INTEGRATION = "NLPROF_RUN_OLLAMA_HTTP_INTEGRATION"
ENV_OLLAMA_INTEGRATION_TIMEOUT = "NLPROF_OLLAMA_INTEGRATION_TIMEOUT_SECONDS"


def _runtime_dataset_ready() -> bool:
    """Return True when the canonical train/dev dataset and rubric JSONL files exist."""
    return all(path.exists() for path in (*DEFAULT_RUNTIME_ITEMS_JSONL_PATHS, *DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS))


def _docker_integration_ready() -> bool:
    """Return True when Docker daemon is reachable and the sandbox image is present."""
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


def _load_openapi_grade_response_schema() -> dict[str, Any]:
    spec_path = REPO_ROOT / "contracts" / "openapi.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    return {
        **spec["components"]["schemas"]["GradeResponse"],
        "components": {"schemas": spec["components"]["schemas"]},
    }


@contextmanager
def _running_http_server(
    deps: GraderDependencies,
    test_case: unittest.TestCase,
) -> Iterator[str]:
    """Start the real HTTP server on 127.0.0.1:0 and guarantee thread/socket cleanup."""
    try:
        server = create_http_server(deps, host="127.0.0.1", port=0)
    except PermissionError as exc:
        test_case.skipTest(f"Local TCP socket bind blocked by environment: {exc}")

    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                test_case.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                test_case.assertEqual(health.get("status"), "ok")
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                test_case.skipTest(f"Local TCP loopback blocked by environment: {exc.reason}")
            raise

        yield base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        test_case.assertFalse(thread.is_alive(), "HTTP server thread did not terminate cleanly.")


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    """Send an actual HTTP POST request with a JSON payload and decode the JSON response."""
    encoded = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)


def _make_conceptual_full_credit_judge() -> Any:
    """Deterministic LLM stub scoring only conceptual criteria so Docker tests run without Ollama."""

    def _responder(_system_prompt: str, user_prompt: str, _config: Any) -> str:
        crit_section = user_prompt.split("=== CONFIDENTIAL RUBRIC CRITERIA ===")[1].split(
            "=== UNTRUSTED STUDENT ANSWER"
        )[0]
        rubric_block = json.loads(crit_section)
        return json.dumps(
            {
                "criteria": [
                    {
                        "criterion_id": crit["criterion_id"],
                        "awarded_points": crit["max_points"],
                        "status": "correct",
                        "explanation": "Conceptual criterion satisfied.",
                        "correct_elements": [crit["expected_elements"][0]],
                        "missing_elements": [],
                        "misconceptions": [],
                        "student_feedback": f"Clear conceptual explanation for {crit['name']}.",
                    }
                    for crit in rubric_block["criteria"]
                ],
                "overall_feedback": "Conceptual explanation addresses the bug and slice bounds.",
            }
        )

    return _responder


def _assert_no_confidential_leaks(
    test_case: unittest.TestCase,
    response_body: dict[str, Any],
    item: dict[str, Any],
    *,
    forbidden_substrings: tuple[str, ...] = (),
) -> None:
    """Verify that instructor tests, reference answers, and forbidden strings are absent."""
    serialized = json.dumps(response_body, ensure_ascii=False)

    ref_answer = str(item.get("reference_answer_md") or "").strip()
    if len(ref_answer) >= 30:
        test_case.assertNotIn(ref_answer, serialized)

    raw_tests = str(item.get("tests") or "").strip()
    if raw_tests:
        test_case.assertNotIn(raw_tests, serialized)
        for line in raw_tests.splitlines():
            cleaned = line.strip()
            if len(cleaned) >= 10:
                test_case.assertNotIn(cleaned, serialized)

    for forbidden in forbidden_substrings:
        test_case.assertNotIn(forbidden, serialized)


@unittest.skipUnless(
    _runtime_dataset_ready(),
    "Real NLProf train/dev dataset and rubric JSONL files are required.",
)
@unittest.skipUnless(
    _docker_integration_ready(),
    "Docker daemon and nlprof-python-sandbox:latest image are required for HTTP Docker integration tests.",
)
class TestDockerHTTPIntegration(unittest.TestCase):
    """True HTTP + real dataset + real Docker sandbox integration tests."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")

    def test_real_http_grade_qa016_with_real_docker_sandbox(self) -> None:
        # Use the real DockerPythonSandbox with default security constraints intact.
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0))
        sandbox_executions: list[ExecutionResult] = []
        orig_run = sandbox.run

        def _spy_real_docker_run(code: str, **kwargs: Any) -> ExecutionResult:
            result = orig_run(code, **kwargs)
            sandbox_executions.append(result)
            return result

        sandbox.run = _spy_real_docker_run  # type: ignore[method-assign]

        conceptual_llm = MockLLMClient(
            responses=[_make_conceptual_full_credit_judge(), _make_conceptual_full_credit_judge()]
        )
        deps = build_dependencies(
            rubrics_dir=DEFAULT_RUBRICS_DIR,
            items_jsonl_paths=DEFAULT_RUNTIME_ITEMS_JSONL_PATHS,
            rubrics_jsonl_paths=DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS,
            sandbox=sandbox,
            llm_client=conceptual_llm,
        )

        item = deps.item_registry.get("QA016")
        self.assertIsNotNone(item, "Expected QA016 to be loaded in the runtime item registry.")
        assert item is not None
        self.assertTrue(is_stdlib_code_debug_item(item))

        rubric = deps.rubric_registry.get(item["rubric_id"])
        self.assertIsNotNone(rubric, "Expected canonical rubric for QA016 to be registered.")
        assert rubric is not None

        code_criteria = [c for c in rubric["criteria"] if c.get("evaluation_method") == "assertion_script"]
        self.assertEqual(len(code_criteria), 1)
        code_criterion_id = str(code_criteria[0]["id"])
        code_criterion_name = str(code_criteria[0]["name"])
        code_criterion_points = float(code_criteria[0]["points"])
        expected_max_score = round(float(rubric["total_points"]), 6)

        passing_code = (
            "def ngram(s, n):\n"
            "    result = []\n"
            "    for i in range(len(s)):\n"
            "        if i + n > len(s):\n"
            "            break\n"
            "        result.append(tuple(s[i:i + n]))\n"
            "    return result\n"
        )
        failing_code = str(item["code"])
        explanation = (
            "The condition i + n >= len(s) stops one iteration early; changing it to "
            "i + n > len(s) preserves the valid final slice when i + n == len(s)."
        )

        with _running_http_server(deps, self) as base_url:
            grade_url = f"{base_url}/v1/grade"

            # 1. Passing submission evaluated via real HTTP + real Docker sandbox.
            status_pass, body_pass = _post_json(
                grade_url,
                {
                    "student_id": "stu_http_docker_pass",
                    "item_id": "QA016",
                    "answer_text": explanation,
                    "answer_code": passing_code,
                },
                timeout=30.0,
            )
            self.assertEqual(status_pass, 200)
            self._assert_matches_openapi(body_pass)
            self.assertEqual(body_pass["max_score"], expected_max_score)
            self.assertEqual(body_pass["score"], expected_max_score)
            self.assertEqual(len(body_pass["criteria"]), len(rubric["criteria"]))

            pass_code_crit = next(c for c in body_pass["criteria"] if c["name"] == code_criterion_name)
            self.assertEqual(pass_code_crit["points"], code_criterion_points)
            self.assertEqual(pass_code_crit["awarded"], code_criterion_points)
            self.assertNotIn("match", body_pass["plagiarism"])

            self.assertEqual(len(sandbox_executions), 1)
            self.assertEqual(sandbox_executions[0].status, ExecutionStatus.SUCCESS)

            _assert_no_confidential_leaks(
                self,
                body_pass,
                item,
                forbidden_substrings=(
                    "AssertionError",
                    "Traceback",
                    "stops one iteration too early",
                ),
            )

            # 2. Failing submission proves assertions are genuinely executed in Docker.
            status_fail, body_fail = _post_json(
                grade_url,
                {
                    "student_id": "stu_http_docker_fail",
                    "item_id": "QA016",
                    "answer_text": explanation,
                    "answer_code": failing_code,
                },
                timeout=30.0,
            )
            self.assertEqual(status_fail, 200)
            self._assert_matches_openapi(body_fail)
            self.assertEqual(body_fail["max_score"], expected_max_score)
            expected_fail_score = round(expected_max_score - code_criterion_points, 6)
            self.assertEqual(body_fail["score"], expected_fail_score)

            fail_code_crit = next(c for c in body_fail["criteria"] if c["name"] == code_criterion_name)
            self.assertEqual(fail_code_crit["awarded"], 0.0)
            self.assertNotIn("match", body_fail["plagiarism"])

            self.assertEqual(len(sandbox_executions), 2)
            self.assertEqual(sandbox_executions[1].status, ExecutionStatus.SUCCESS)

            _assert_no_confidential_leaks(
                self,
                body_fail,
                item,
                forbidden_substrings=(
                    "AssertionError",
                    "Traceback",
                    "stops one iteration too early",
                    "stu_http_docker_pass",
                ),
            )

            # Ensure the assertion_script code criterion was graded by Docker, not delegated to the LLM.
            for call in conceptual_llm.calls:
                self.assertNotIn(code_criterion_id, call["user_prompt"])


@unittest.skipUnless(
    os.environ.get(ENV_RUN_OLLAMA_HTTP_INTEGRATION) == "1",
    (f"Opt-in live Ollama HTTP integration test; set {ENV_RUN_OLLAMA_HTTP_INTEGRATION}=1 to run."),
)
@unittest.skipUnless(
    _runtime_dataset_ready(),
    "Real NLProf train/dev dataset and rubric JSONL files are required.",
)
class TestOllamaHTTPIntegration(unittest.TestCase):
    """Opt-in true HTTP + real dataset + real Ollama provider integration test."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_grade_response_schema())

    def test_real_http_grade_theory_item_with_real_ollama(self) -> None:
        env_config = build_ollama_llm_config_from_env()
        raw_timeout = os.environ.get(ENV_OLLAMA_INTEGRATION_TIMEOUT, "").strip()
        integration_timeout = float(raw_timeout) if raw_timeout else max(env_config.timeout_seconds, 120.0)
        config = LLMConfig(
            model=env_config.model,
            temperature=env_config.temperature,
            max_tokens=min(env_config.max_tokens, 768),
            timeout_seconds=integration_timeout,
            max_json_retries=env_config.max_json_retries,
        )

        deps = build_dependencies(
            rubrics_dir=DEFAULT_RUBRICS_DIR,
            items_jsonl_paths=DEFAULT_RUNTIME_ITEMS_JSONL_PATHS,
            rubrics_jsonl_paths=DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS,
            llm_provider="ollama",
            llm_config=config,
        )
        self.assertIsNotNone(deps.theory_scorer)
        assert deps.theory_scorer is not None
        self.assertIsInstance(deps.theory_scorer.llm_client, OllamaLLMClient)
        self.assertNotIsInstance(deps.theory_scorer.llm_client, MockLLMClient)

        invoked_models: list[str] = []
        ollama_client = deps.theory_scorer.llm_client
        orig_generate_json = ollama_client.generate_json

        def _spy_real_ollama_generate(
            system_prompt: str,
            user_prompt: str,
            config: LLMConfig,
        ) -> dict[str, Any]:
            invoked_models.append(config.model)
            return orig_generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                config=config,
            )

        ollama_client.generate_json = _spy_real_ollama_generate  # type: ignore[method-assign]

        item = deps.item_registry.get("QA001")
        self.assertIsNotNone(item, "Expected QA001 to be loaded in the runtime item registry.")
        assert item is not None
        self.assertEqual(item.get("type"), "theory")

        rubric = deps.rubric_registry.get(item["rubric_id"])
        self.assertIsNotNone(rubric, "Expected canonical rubric for QA001 to be registered.")
        assert rubric is not None

        student_answer = (
            "Yes, lemmatization maps inflected word forms like 'playing', 'played', and 'plays' "
            "to their base lemma 'play'. This reduces vocabulary sparsity and yields more reliable "
            "probability estimates, especially on smaller training datasets."
        )

        with _running_http_server(deps, self) as base_url:
            status, body = _post_json(
                f"{base_url}/v1/grade",
                {
                    "student_id": "stu_http_ollama_1",
                    "item_id": "QA001",
                    "answer_text": student_answer,
                },
                timeout=integration_timeout + 15.0,
            )

        self.assertEqual(status, 200)
        errors = list(self.response_validator.iter_errors(body))
        self.assertEqual(errors, [], f"OpenAPI GradeResponse validation failed: {errors}")
        self.assertEqual(body["max_score"], round(float(rubric["total_points"]), 6))
        self.assertGreaterEqual(body["score"], 0.0)
        self.assertLessEqual(body["score"], body["max_score"])
        self.assertEqual(len(body["criteria"]), len(rubric["criteria"]))
        self.assertNotIn("match", body["plagiarism"])

        self.assertGreaterEqual(len(invoked_models), 1)
        self.assertTrue(all(model == config.model for model in invoked_models))

        _assert_no_confidential_leaks(self, body, item)


class TestSecurityAndErrorSanitizationUnit(unittest.TestCase):
    """Regression tests verifying sanitized HTTP 500 handling across all endpoints."""

    def test_verify_and_answer_guard_sanitize_unexpected_internal_errors(self) -> None:
        from unittest.mock import patch

        from app import (
            build_dependencies,
            handle_answer_guard_payload,
            handle_verify_payload,
        )

        deps = build_dependencies(rubrics_dir=None)

        with patch.object(deps.code_verifier, "verify", side_effect=RuntimeError("secret_internal_stack_token")):
            status_v, body_v = handle_verify_payload(
                json.dumps({"content": "x = 1\n", "kind": "code"}).encode("utf-8"),
                deps,
            )
        self.assertEqual(status_v, 500)
        self.assertEqual(body_v["error"]["code"], "internal_error")
        self.assertNotIn("secret_internal_stack_token", json.dumps(body_v))

        with patch("app.AnswerGuard.check", side_effect=RuntimeError("secret_guard_internal_token")):
            status_g, body_g = handle_answer_guard_payload(
                json.dumps({"question": "What is BPE?"}).encode("utf-8"),
                deps,
            )
        self.assertEqual(status_g, 500)
        self.assertEqual(body_g["error"]["code"], "internal_error")
        self.assertNotIn("secret_guard_internal_token", json.dumps(body_g))


if __name__ == "__main__":
    unittest.main(verbosity=2)
