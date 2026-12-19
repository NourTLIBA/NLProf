"""HTTP API entrypoint and dependency wiring for the NLProf Grader Service (Tasks 4.6, 6.1, 6.2).

Implements ``POST /v1/grade``, ``POST /v1/verify``, ``POST /v1/answer-guard``,
and ``GET /health`` using Python's standard library ``http.server.ThreadingHTTPServer``
with zero external web-framework dependencies. Requests and responses for
``/v1/grade`` and ``/v1/verify`` conform strictly to ``contracts/openapi.yaml``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

GRADER_DIR = Path(__file__).resolve().parent
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from answer_guard import AnswerGuard  # noqa: E402
from code_verifier import (  # noqa: E402
    CodeVerifier,
    VerifierError,
    VerifyKind,
)
from grading_service import GradingOrchestrator  # noqa: E402
from models import (  # noqa: E402
    BadRequestError,
    GraderAPIError,
    GradeRequestModel,
    NotFoundError,
    ProviderUnavailableError,
)
from plagiarism_detector import PlagiarismDetector  # noqa: E402
from sandbox_runner import DockerPythonSandbox  # noqa: E402
from submission_repository import (  # noqa: E402
    InMemorySubmissionRepository,
    ItemRegistry,
    RubricRegistry,
    SubmissionRepository,
)
from theory_scorer import LLMClient, LLMConfig, TheoryScorer  # noqa: E402


DEFAULT_RUBRICS_DIR = GRADER_DIR.parents[1] / "data" / "rubrics"


@dataclass
class GraderDependencies:
    """Injectable dependency container for the Grader HTTP service."""

    rubric_registry: RubricRegistry
    item_registry: ItemRegistry
    submission_repository: SubmissionRepository
    sandbox: DockerPythonSandbox
    theory_scorer: TheoryScorer | None
    plagiarism_detector: PlagiarismDetector
    orchestrator: GradingOrchestrator
    code_verifier: CodeVerifier = field(default_factory=CodeVerifier)
    answer_guard: AnswerGuard | None = None


def build_dependencies(
    rubrics_dir: Path | None = DEFAULT_RUBRICS_DIR,
    items: dict[str, dict[str, Any]] | None = None,
    rubrics: dict[str, dict[str, Any]] | None = None,
    submission_repository: SubmissionRepository | None = None,
    sandbox: DockerPythonSandbox | None = None,
    llm_client: LLMClient | None = None,
    llm_config: LLMConfig | None = None,
    plagiarism_detector: PlagiarismDetector | None = None,
    code_verifier: CodeVerifier | None = None,
    answer_guard: AnswerGuard | None = None,
) -> GraderDependencies:
    """Create a configured ``GraderDependencies`` bundle for production or tests."""
    if rubrics_dir is not None and rubrics_dir.exists():
        rubric_reg = RubricRegistry.from_directory(rubrics_dir)
    else:
        rubric_reg = RubricRegistry()
    if rubrics:
        for rubric in rubrics.values():
            rubric_reg.register(rubric)

    item_reg = ItemRegistry(items)
    repo = submission_repository or InMemorySubmissionRepository()
    runner = sandbox or DockerPythonSandbox()
    scorer = TheoryScorer(llm_client, config=llm_config) if llm_client is not None else None
    detector = plagiarism_detector or PlagiarismDetector()
    verifier = code_verifier or CodeVerifier()
    guard = (
        answer_guard
        if answer_guard is not None
        else (AnswerGuard(llm_client=llm_client, config=llm_config) if llm_client is not None else None)
    )

    orchestrator = GradingOrchestrator(
        rubric_registry=rubric_reg,
        item_registry=item_reg,
        submission_repository=repo,
        sandbox=runner,
        theory_scorer=scorer,
        plagiarism_detector=detector,
    )
    return GraderDependencies(
        rubric_registry=rubric_reg,
        item_registry=item_reg,
        submission_repository=repo,
        sandbox=runner,
        theory_scorer=scorer,
        plagiarism_detector=detector,
        orchestrator=orchestrator,
        code_verifier=verifier,
        answer_guard=guard,
    )


def handle_grade_payload(
    raw_body: bytes,
    deps: GraderDependencies,
) -> tuple[int, dict[str, Any]]:
    """Route and execute ``POST /v1/grade`` in-process, returning ``(status_code, json_dict)``."""
    try:
        try:
            decoded = raw_body.decode("utf-8")
            payload = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        request_model = GradeRequestModel.from_dict(payload)
        response_model = deps.orchestrator.grade(request_model)
        return HTTPStatus.OK, response_model.to_dict()
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()


def _resolve_guard_context(
    payload: dict[str, Any],
    deps: GraderDependencies,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Resolve optional question, reference_answer, and rubric from payload/registries."""
    question = payload.get("question")
    if question is not None and not isinstance(question, str):
        raise BadRequestError("'question' must be a string when provided.")

    reference_answer = payload.get("reference_answer")
    if reference_answer is not None and not isinstance(reference_answer, str):
        raise BadRequestError("'reference_answer' must be a string when provided.")

    item = payload.get("item")
    if item is not None and not isinstance(item, dict):
        raise BadRequestError("'item' must be a JSON object when provided.")

    item_id = payload.get("item_id")
    if item_id is not None:
        if not isinstance(item_id, str) or not item_id.strip():
            raise BadRequestError("'item_id' must be a non-empty string when provided.")
        if item is None:
            item = deps.item_registry.get(item_id.strip())
            if item is None:
                raise NotFoundError(f"Exercise item '{item_id}' was not found.")

    if item is not None:
        if question is None and isinstance(item.get("question_md"), str):
            question = item["question_md"]
        if reference_answer is None and isinstance(item.get("reference_answer_md"), str):
            reference_answer = item["reference_answer_md"]

    rubric = payload.get("rubric")
    if rubric is not None and not isinstance(rubric, dict):
        raise BadRequestError("'rubric' must be a JSON object when provided.")

    rubric_id = payload.get("rubric_id")
    if rubric_id is None and item is not None:
        rubric_id = item.get("rubric_id")

    if rubric is None and rubric_id is not None:
        if not isinstance(rubric_id, str) or not rubric_id.strip():
            raise BadRequestError("'rubric_id' must be a non-empty string when provided.")
        rubric = deps.rubric_registry.get(rubric_id.strip())
        if rubric is None:
            raise NotFoundError(f"Rubric '{rubric_id}' was not found.")

    return question, reference_answer, rubric


def handle_verify_payload(
    raw_body: bytes,
    deps: GraderDependencies,
) -> tuple[int, dict[str, Any]]:
    """Route and execute ``POST /v1/verify`` in-process, returning ``(status_code, json_dict)``."""
    try:
        try:
            decoded = raw_body.decode("utf-8")
            payload = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")

        if "content" not in payload or not isinstance(payload.get("content"), str):
            raise BadRequestError("'content' is required and must be a string.")

        raw_kind = payload.get("kind")
        if not isinstance(raw_kind, str):
            raise BadRequestError("'kind' is required and must be 'code' or 'answer'.")
        try:
            kind = VerifyKind(raw_kind)
        except ValueError as exc:
            raise BadRequestError("'kind' must be 'code' or 'answer'.") from exc

        if kind == VerifyKind.ANSWER:
            has_context = any(
                k in payload
                for k in ("question", "reference_answer", "rubric", "rubric_id", "item_id", "item")
            )
            if deps.answer_guard is not None or has_context:
                question, reference_answer, rubric = _resolve_guard_context(payload, deps)
                guard = deps.answer_guard or AnswerGuard(llm_client=None)
                guard_res = guard.check(
                    question=question,
                    answer=payload["content"],
                    reference_answer=reference_answer,
                    rubric=rubric,
                )
                return HTTPStatus.OK, guard_res.to_verify_dict()

        try:
            result = deps.code_verifier.verify(payload["content"], kind)
        except VerifierError as exc:
            raise ProviderUnavailableError(str(exc)) from exc

        return HTTPStatus.OK, result.to_dict()
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()


def handle_answer_guard_payload(
    raw_body: bytes,
    deps: GraderDependencies,
) -> tuple[int, dict[str, Any]]:
    """Route and execute ``POST /v1/answer-guard`` in-process."""
    try:
        try:
            decoded = raw_body.decode("utf-8")
            payload = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")

        answer = payload.get("answer")
        if answer is not None and not isinstance(answer, str):
            raise BadRequestError("'answer' must be a string when provided.")

        question, reference_answer, rubric = _resolve_guard_context(payload, deps)
        if question is None and answer is None:
            raise BadRequestError("At least one of 'question' or 'answer' must be provided.")

        guard = deps.answer_guard or AnswerGuard(llm_client=None)
        guard_res = guard.check(
            question=question,
            answer=answer,
            reference_answer=reference_answer,
            rubric=rubric,
        )
        return HTTPStatus.OK, guard_res.to_student_dict()
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()


def create_http_handler(deps: GraderDependencies) -> type[BaseHTTPRequestHandler]:
    """Build a ``BaseHTTPRequestHandler`` class bound to ``deps``."""

    class GraderRequestHandler(BaseHTTPRequestHandler):
        """HTTP handler exposing ``POST /v1/grade``, ``POST /v1/verify``, ``POST /v1/answer-guard``, and ``GET /health``."""

        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "service": "grader"})
                return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": {"code": "not_found", "message": f"Route '{path}' not found."}},
            )

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/grade", "/v1/verify", "/v1/answer-guard"):
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": {"code": "not_found", "message": f"Route '{path}' not found."}},
                )
                return

            content_length_raw = self.headers.get("Content-Length")
            if content_length_raw is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Missing Content-Length header.",
                        }
                    },
                )
                return

            try:
                content_length = int(content_length_raw)
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Invalid Content-Length header.",
                        }
                    },
                )
                return

            if content_length < 0 or content_length > 1_048_576:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {
                        "error": {
                            "code": "payload_too_large",
                            "message": "Request body exceeds 1 MiB limit.",
                        }
                    },
                )
                return

            raw_body = self.rfile.read(content_length)
            if path == "/v1/grade":
                status_code, body = handle_grade_payload(raw_body, deps)
            elif path == "/v1/verify":
                status_code, body = handle_verify_payload(raw_body, deps)
            else:
                status_code, body = handle_answer_guard_payload(raw_body, deps)
            self._send_json(status_code, body)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr access logs during test runs; override if needed.
            return

    return GraderRequestHandler


def create_http_server(
    deps: GraderDependencies,
    host: str = "127.0.0.1",
    port: int = 8003,
) -> ThreadingHTTPServer:
    """Instantiate a multithreaded HTTP server for the Grader service."""
    handler_cls = create_http_handler(deps)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(host: str = "0.0.0.0", port: int = 8003) -> None:
    """Start the Grader HTTP service."""
    deps = build_dependencies()
    server = create_http_server(deps, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
