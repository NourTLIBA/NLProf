"""HTTP API entrypoint and dependency wiring for the NLProf Grader Service (Tasks 4.6, 6.1, 6.2).

Implements ``POST /v1/grade``, ``POST /v1/verify``, ``POST /v1/answer-guard``,
``GET /v1/stats``, and ``GET /health`` using Python's standard library
``http.server.ThreadingHTTPServer`` with zero external web-framework dependencies.
Requests and responses conform strictly to ``contracts/openapi.yaml``.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
from collections.abc import Sequence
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
    validate_finite_numbers,
)
from ollama_client import (  # noqa: E402
    ENV_LLM_PROVIDER,
    OllamaLLMClient,
    build_ollama_llm_config_from_env,
)
from plagiarism_detector import PlagiarismDetector  # noqa: E402
from sandbox_runner import DockerPythonSandbox, build_sandbox_config_from_env  # noqa: E402
from submission_repository import (  # noqa: E402
    InMemorySubmissionRepository,
    ItemRegistry,
    RubricRegistry,
    SubmissionRepository,
)
from theory_scorer import LLMClient, LLMConfig, TheoryScorer  # noqa: E402

REPO_ROOT = GRADER_DIR.parents[1]
DEFAULT_RUBRICS_DIR = REPO_ROOT / "data" / "rubrics"
DEFAULT_SPLIT_DIR = REPO_ROOT / "data" / "split_v1"
DEFAULT_RUNTIME_ITEMS_JSONL_PATHS: tuple[Path, ...] = (
    DEFAULT_SPLIT_DIR / "train.jsonl",
    DEFAULT_SPLIT_DIR / "dev.jsonl",
)
DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS: tuple[Path, ...] = (
    DEFAULT_SPLIT_DIR / "train_rubrics.jsonl",
    DEFAULT_SPLIT_DIR / "dev_rubrics.jsonl",
)

DEFAULT_GRADER_HOST = "0.0.0.0"
DEFAULT_GRADER_PORT = 8003

ENV_ITEMS_JSONL_PATH = "NLPROF_ITEMS_JSONL_PATH"
ENV_RUBRICS_JSONL_PATH = "NLPROF_RUBRICS_JSONL_PATH"
ENV_GRADER_HOST = "NLPROF_GRADER_HOST"
ENV_GRADER_PORT = "NLPROF_GRADER_PORT"

logger = logging.getLogger(__name__)
_GENERIC_INTERNAL_ERROR_MESSAGE = "An unexpected internal error occurred."
_ROUTE_ALLOWED_METHODS: dict[str, tuple[str, ...]] = {
    "/health": ("GET",),
    "/v1/grade": ("POST",),
    "/v1/verify": ("POST",),
    "/v1/answer-guard": ("POST",),
    "/v1/stats": ("GET",),
}


def _internal_error_payload() -> dict[str, Any]:
    """Return a non-sensitive JSON error payload for HTTP 500 responses."""
    return {
        "error": {
            "code": "internal_error",
            "message": _GENERIC_INTERNAL_ERROR_MESSAGE,
        }
    }


def _reject_non_finite_json_constant(token: str) -> Any:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise BadRequestError(f"Request body contains non-finite numeric value '{token}'.")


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


def _validate_non_test_split_path(path: Path) -> None:
    """Prevent accidental loading of the frozen held-out test split into runtime deps."""
    resolved = path.resolve()
    name = resolved.name.lower()
    parent_name = resolved.parent.name.lower()
    if parent_name.startswith("split") and name in {"test.jsonl", "test_rubrics.jsonl"}:
        raise ValueError(
            f"Refusing to load frozen test split '{path}' into runtime grader dependencies. "
            "Use 'train.jsonl'/'dev.jsonl' for tutoring and reserve 'split_v1/test*' for offline evaluation."
        )


def _resolve_llm_wiring(
    llm_client: LLMClient | None,
    llm_config: LLMConfig | None,
    llm_provider: str | None,
) -> tuple[LLMClient | None, LLMConfig | None]:
    """Resolve optional LLM client/config, giving injected clients precedence."""
    if llm_client is not None:
        return llm_client, llm_config

    raw_provider = llm_provider if llm_provider is not None else os.environ.get(ENV_LLM_PROVIDER, "none")
    provider = raw_provider.strip().lower() or "none"
    if provider == "none":
        return None, llm_config
    if provider == "ollama":
        resolved_client = OllamaLLMClient()
        resolved_config = llm_config if llm_config is not None else build_ollama_llm_config_from_env()
        return resolved_client, resolved_config
    raise ValueError(f"Unsupported LLM provider {raw_provider!r}. Expected 'none' or 'ollama'.")


def _normalize_jsonl_paths(
    single_or_many: Path | str | Sequence[Path | str] | None,
    many: Sequence[Path | str] | None,
    *,
    name: str,
) -> tuple[Path, ...]:
    """Normalize optional single or sequence JSONL path arguments into a tuple of Paths."""
    if single_or_many is not None and many is not None:
        raise ValueError(f"Specify either '{name}_path' or '{name}_paths', not both.")

    target = single_or_many if single_or_many is not None else many
    if target is None:
        return ()

    if isinstance(target, Path):
        return (target,)
    if isinstance(target, str):
        if not target.strip():
            raise ValueError(f"'{name}_path' must be a non-empty path.")
        return (Path(target.strip()),)
    if isinstance(target, Sequence) and not isinstance(target, (bytes, bytearray)):
        normalized: list[Path] = []
        for entry in target:
            if isinstance(entry, Path):
                normalized.append(entry)
            elif isinstance(entry, str) and entry.strip():
                normalized.append(Path(entry.strip()))
            else:
                raise TypeError(f"Each entry in '{name}' must be a Path or non-empty string, got {entry!r}.")
        return tuple(normalized)
    raise TypeError(f"'{name}' must be a Path or sequence of Paths, got {type(target).__name__}.")


def _parse_jsonl_paths_env(
    env_name: str,
    default_paths: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Parse one or more JSONL paths from an environment variable or return defaults."""
    raw = os.environ.get(env_name)
    if raw is None:
        return default_paths

    parts = [token.strip() for chunk in raw.split(os.pathsep) for token in chunk.split(",") if token.strip()]
    if not parts:
        raise ValueError(f"{env_name} was set to {raw!r}, which does not contain any valid file paths.")
    return tuple(Path(part) for part in parts)


def _resolve_grader_host(host: str | None = None) -> str:
    """Resolve HTTP bind host from explicit argument, environment, or default."""
    if host is not None:
        cleaned = host.strip()
        if not cleaned:
            raise ValueError("Grader host must be a non-empty string.")
        return cleaned

    raw = os.environ.get(ENV_GRADER_HOST)
    if raw is None:
        return DEFAULT_GRADER_HOST
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(f"{ENV_GRADER_HOST} must be a non-empty string when set.")
    return cleaned


def _resolve_grader_port(port: int | None = None) -> int:
    """Resolve HTTP listen port from explicit argument, environment, or default."""
    if port is not None:
        if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
            raise ValueError(f"Grader port must be an integer between 0 and 65535, got {port!r}.")
        return port

    raw = os.environ.get(ENV_GRADER_PORT)
    if raw is None:
        return DEFAULT_GRADER_PORT
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{ENV_GRADER_PORT} must be an integer between 1 and 65535 when set.")
    try:
        parsed = int(stripped)
    except ValueError as exc:
        raise ValueError(f"{ENV_GRADER_PORT} must be an integer between 1 and 65535, got {raw!r}.") from exc
    if not (1 <= parsed <= 65535):
        raise ValueError(f"{ENV_GRADER_PORT} must be between 1 and 65535, got {parsed}.")
    return parsed


def resolve_runtime_dataset_paths() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Resolve item and rubric JSONL paths for live startup from env vars or train+dev defaults."""
    items_paths = _parse_jsonl_paths_env(ENV_ITEMS_JSONL_PATH, DEFAULT_RUNTIME_ITEMS_JSONL_PATHS)
    rubrics_paths = _parse_jsonl_paths_env(ENV_RUBRICS_JSONL_PATH, DEFAULT_RUNTIME_RUBRICS_JSONL_PATHS)
    for path in (*items_paths, *rubrics_paths):
        _validate_non_test_split_path(path)
    return items_paths, rubrics_paths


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
    items_jsonl_path: Path | Sequence[Path] | None = None,
    rubrics_jsonl_path: Path | Sequence[Path] | None = None,
    llm_provider: str | None = None,
    items_jsonl_paths: Sequence[Path] | None = None,
    rubrics_jsonl_paths: Sequence[Path] | None = None,
) -> GraderDependencies:
    """Create a configured ``GraderDependencies`` bundle for production or tests."""
    resolved_item_paths = _normalize_jsonl_paths(items_jsonl_path, items_jsonl_paths, name="items_jsonl")
    resolved_rubric_paths = _normalize_jsonl_paths(rubrics_jsonl_path, rubrics_jsonl_paths, name="rubrics_jsonl")

    item_reg = ItemRegistry()
    for item_path in resolved_item_paths:
        _validate_non_test_split_path(item_path)
        loaded_items = ItemRegistry.from_jsonl(item_path).all_items()
        if not loaded_items:
            raise ValueError(f"Configured item JSONL file '{item_path}' contains no item records.")
        for item in loaded_items.values():
            item_reg.register(item, allow_overwrite=False)

    if items:
        for item in items.values():
            item_reg.register(item)

    if rubrics_dir is not None and rubrics_dir.exists():
        rubric_reg = RubricRegistry.from_directory(rubrics_dir)
    else:
        rubric_reg = RubricRegistry()

    for rubric_path in resolved_rubric_paths:
        _validate_non_test_split_path(rubric_path)
        jsonl_registry = RubricRegistry.from_jsonl(rubric_path, items=item_reg, validate=True)
        if not jsonl_registry.all_rubrics():
            raise ValueError(f"Configured rubric JSONL file '{rubric_path}' contains no rubric records.")
        rubric_reg.merge_from(jsonl_registry, allow_overwrite=False)

    if rubrics:
        for rubric in rubrics.values():
            rubric_reg.register(rubric)
    repo = submission_repository or InMemorySubmissionRepository()
    runner = sandbox or DockerPythonSandbox(build_sandbox_config_from_env())
    resolved_llm_client, resolved_llm_config = _resolve_llm_wiring(
        llm_client=llm_client,
        llm_config=llm_config,
        llm_provider=llm_provider,
    )
    scorer = TheoryScorer(resolved_llm_client, config=resolved_llm_config) if resolved_llm_client is not None else None
    detector = plagiarism_detector or PlagiarismDetector()
    verifier = code_verifier or CodeVerifier()
    guard = (
        answer_guard
        if answer_guard is not None
        else (
            AnswerGuard(llm_client=resolved_llm_client, config=resolved_llm_config)
            if resolved_llm_client is not None
            else None
        )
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
            payload = json.loads(
                decoded,
                parse_constant=_reject_non_finite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        request_model = GradeRequestModel.from_dict(payload)
        response_model = deps.orchestrator.grade(request_model)
        response_body = response_model.to_dict()
        json.dumps(response_body, ensure_ascii=False, allow_nan=False)
        return HTTPStatus.OK, response_body
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()
    except Exception:
        logger.exception("Unexpected error while handling POST /v1/grade")
        return HTTPStatus.INTERNAL_SERVER_ERROR, _internal_error_payload()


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
            payload = json.loads(
                decoded,
                parse_constant=_reject_non_finite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")
        validate_finite_numbers(payload, "$")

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
                k in payload for k in ("question", "reference_answer", "rubric", "rubric_id", "item_id", "item")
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
                response_body = guard_res.to_verify_dict()
                json.dumps(response_body, ensure_ascii=False, allow_nan=False)
                return HTTPStatus.OK, response_body

        try:
            result = deps.code_verifier.verify(payload["content"], kind)
        except VerifierError as exc:
            raise ProviderUnavailableError(str(exc)) from exc

        response_body = result.to_dict()
        json.dumps(response_body, ensure_ascii=False, allow_nan=False)
        return HTTPStatus.OK, response_body
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()
    except Exception:
        logger.exception("Unexpected error while handling POST /v1/verify")
        return HTTPStatus.INTERNAL_SERVER_ERROR, _internal_error_payload()


def handle_answer_guard_payload(
    raw_body: bytes,
    deps: GraderDependencies,
) -> tuple[int, dict[str, Any]]:
    """Route and execute ``POST /v1/answer-guard`` in-process."""
    try:
        try:
            decoded = raw_body.decode("utf-8")
            payload = json.loads(
                decoded,
                parse_constant=_reject_non_finite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc

        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")
        validate_finite_numbers(payload, "$")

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
        response_body = guard_res.to_student_dict()
        json.dumps(response_body, ensure_ascii=False, allow_nan=False)
        return HTTPStatus.OK, response_body
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()
    except Exception:
        logger.exception("Unexpected error while handling POST /v1/answer-guard")
        return HTTPStatus.INTERNAL_SERVER_ERROR, _internal_error_payload()


def handle_stats_request(
    deps: GraderDependencies,
) -> tuple[int, dict[str, Any]]:
    """Route and execute ``GET /v1/stats`` in-process, returning ``(status_code, json_dict)``."""
    try:
        response_model = deps.orchestrator.get_stats()
        response_body = response_model.to_dict()
        json.dumps(response_body, ensure_ascii=False, allow_nan=False)
        return HTTPStatus.OK, response_body
    except GraderAPIError as exc:
        return exc.status_code, exc.to_dict()
    except Exception:
        logger.exception("Unexpected error while handling GET /v1/stats")
        return HTTPStatus.INTERNAL_SERVER_ERROR, _internal_error_payload()


def create_http_handler(deps: GraderDependencies) -> type[BaseHTTPRequestHandler]:
    """Build a ``BaseHTTPRequestHandler`` class bound to ``deps``."""

    class GraderRequestHandler(BaseHTTPRequestHandler):
        """HTTP handler exposing the grader service endpoints.

        Exposes ``POST /v1/grade``, ``POST /v1/verify``, ``POST /v1/answer-guard``,
        ``GET /v1/stats``, and ``GET /health``.
        """

        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def _resolve_route_or_send_error(self, method: str) -> str | None:
            """Return normalized path if ``method`` is allowed, else send 404/405 JSON."""
            path = self.path.split("?", 1)[0]
            allowed = _ROUTE_ALLOWED_METHODS.get(path)
            if allowed is None or method not in allowed:
                extra_headers: dict[str, str] = {}
                if self.headers and (
                    self.headers.get("Content-Length") is not None or self.headers.get("Transfer-Encoding") is not None
                ):
                    self.close_connection = True
                    extra_headers["Connection"] = "close"
                if allowed is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": {"code": "not_found", "message": f"Route '{path}' not found."}},
                        extra_headers=extra_headers or None,
                    )
                else:
                    extra_headers["Allow"] = ", ".join(allowed)
                    self._send_json(
                        HTTPStatus.METHOD_NOT_ALLOWED,
                        {
                            "error": {
                                "code": "method_not_allowed",
                                "message": f"Method '{method}' is not allowed for route '{path}'.",
                            }
                        },
                        extra_headers=extra_headers,
                    )
                return None
            return path

        def _handle_unsupported_method(self) -> None:
            method = getattr(self, "command", None) or "UNKNOWN"
            self._resolve_route_or_send_error(method)

        def __getattr__(self, name: str) -> Any:
            if name.startswith("do_"):
                return self._handle_unsupported_method
            raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")

        def _send_json_and_close(
            self,
            status_code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.close_connection = True
            headers = dict(extra_headers) if extra_headers else {}
            headers["Connection"] = "close"
            self._send_json(status_code, payload, extra_headers=headers)

        def _validate_content_type(self) -> tuple[int, dict[str, Any]] | None:
            ct_headers = self.headers.get_all("Content-Type") if self.headers else None
            if not ct_headers:
                return (
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {
                        "error": {
                            "code": "unsupported_media_type",
                            "message": "Missing Content-Type header; expected 'application/json'.",
                        }
                    },
                )
            if len(ct_headers) > 1:
                return (
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {
                        "error": {
                            "code": "unsupported_media_type",
                            "message": "Duplicate Content-Type header.",
                        }
                    },
                )

            raw_ct = ct_headers[0].strip()
            if not raw_ct:
                return (
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {
                        "error": {
                            "code": "unsupported_media_type",
                            "message": "Invalid Content-Type header; expected 'application/json'.",
                        }
                    },
                )

            parts = [part.strip() for part in raw_ct.split(";")]
            if parts[0].lower() != "application/json":
                return (
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {
                        "error": {
                            "code": "unsupported_media_type",
                            "message": "Unsupported Content-Type; expected 'application/json'.",
                        }
                    },
                )

            seen_params: set[str] = set()
            for param in parts[1:]:
                if not param:
                    return (
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {
                            "error": {
                                "code": "unsupported_media_type",
                                "message": "Malformed Content-Type header parameter.",
                            }
                        },
                    )
                name, sep, value = param.partition("=")
                name = name.strip().lower()
                value = value.strip()
                if not sep or not name or not value or name in seen_params:
                    return (
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {
                            "error": {
                                "code": "unsupported_media_type",
                                "message": "Malformed Content-Type header parameter.",
                            }
                        },
                    )
                seen_params.add(name)
                if value.startswith('"') or value.endswith('"'):
                    if len(value) < 2 or not (value.startswith('"') and value.endswith('"')):
                        return (
                            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                            {
                                "error": {
                                    "code": "unsupported_media_type",
                                    "message": "Malformed Content-Type header parameter.",
                                }
                            },
                        )
                    value = value[1:-1].strip()
                if '"' in value:
                    return (
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {
                            "error": {
                                "code": "unsupported_media_type",
                                "message": "Malformed Content-Type header parameter.",
                            }
                        },
                    )
                if name != "charset" or value.lower() != "utf-8":
                    return (
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {
                            "error": {
                                "code": "unsupported_media_type",
                                "message": "Unsupported Content-Type parameter; only UTF-8 JSON is accepted.",
                            }
                        },
                    )

            return None

        def do_GET(self) -> None:
            path = self._resolve_route_or_send_error("GET")
            if path is None:
                return
            if self.headers and (self.headers.get_all("Content-Length") or self.headers.get_all("Transfer-Encoding")):
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "GET requests must not include Content-Length or Transfer-Encoding headers.",
                        }
                    },
                )
                return
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "service": "grader"})
            elif path == "/v1/stats":
                status_code, body = handle_stats_request(deps)
                self._send_json(status_code, body)

        def do_POST(self) -> None:
            path = self._resolve_route_or_send_error("POST")
            if path is None:
                return

            te_headers = self.headers.get_all("Transfer-Encoding") if self.headers else None
            cl_headers = self.headers.get_all("Content-Length") if self.headers else None
            if te_headers:
                msg = (
                    "Conflicting Transfer-Encoding and Content-Length headers."
                    if cl_headers
                    else "Transfer-Encoding header is not supported."
                )
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"code": "bad_request", "message": msg}},
                )
                return

            if not cl_headers:
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Missing Content-Length header.",
                        }
                    },
                )
                return

            if len(cl_headers) > 1:
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Duplicate Content-Length header.",
                        }
                    },
                )
                return

            content_length_raw = cl_headers[0].strip()
            if not content_length_raw or not content_length_raw.isascii() or not content_length_raw.isdigit():
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Invalid Content-Length header.",
                        }
                    },
                )
                return

            content_length = int(content_length_raw)
            if content_length > 1_048_576:
                self._send_json_and_close(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {
                        "error": {
                            "code": "payload_too_large",
                            "message": "Request body exceeds 1 MiB limit.",
                        }
                    },
                )
                return

            ct_error = self._validate_content_type()
            if ct_error is not None:
                ct_status, ct_payload = ct_error
                self._send_json_and_close(ct_status, ct_payload)
                return

            try:
                raw_body = self.rfile.read(content_length)
            except OSError:
                self.close_connection = True
                return
            except Exception:
                logger.exception("Unexpected error while reading HTTP POST body '%s'", path)
                self._send_json_and_close(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    _internal_error_payload(),
                )
                return

            if len(raw_body) != content_length:
                self._send_json_and_close(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": {
                            "code": "bad_request",
                            "message": "Incomplete request body.",
                        }
                    },
                )
                return

            try:
                if path == "/v1/grade":
                    status_code, body = handle_grade_payload(raw_body, deps)
                elif path == "/v1/verify":
                    status_code, body = handle_verify_payload(raw_body, deps)
                else:
                    status_code, body = handle_answer_guard_payload(raw_body, deps)
            except Exception:
                logger.exception("Unexpected error while processing HTTP POST '%s'", path)
                status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                body = _internal_error_payload()

            self._send_json(status_code, body)

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            try:
                encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (TypeError, ValueError):
                logger.exception("Failed to serialize JSON response payload")
                status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                encoded = json.dumps(_internal_error_payload(), ensure_ascii=False, allow_nan=False).encode("utf-8")
                extra_headers = {"Connection": "close"} if getattr(self, "close_connection", False) else None
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            if extra_headers:
                for header_name, header_value in extra_headers.items():
                    self.send_header(header_name, header_value)
            self.end_headers()
            if getattr(self, "command", None) != "HEAD":
                self.wfile.write(encoded)
            if getattr(self, "close_connection", False) and getattr(self, "connection", None) is not None:
                try:
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        def log_message(self, format: str, *args: Any) -> None:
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


def build_runtime_dependencies(
    *,
    rubrics_dir: Path | None = DEFAULT_RUBRICS_DIR,
    sandbox: DockerPythonSandbox | None = None,
    llm_client: LLMClient | None = None,
    llm_config: LLMConfig | None = None,
    llm_provider: str | None = None,
) -> GraderDependencies:
    """Build live grader dependencies from environment overrides or train+dev split defaults."""
    items_paths, rubrics_paths = resolve_runtime_dataset_paths()
    return build_dependencies(
        rubrics_dir=rubrics_dir,
        sandbox=sandbox,
        llm_client=llm_client,
        llm_config=llm_config,
        llm_provider=llm_provider,
        items_jsonl_paths=items_paths,
        rubrics_jsonl_paths=rubrics_paths,
    )


def main(host: str | None = None, port: int | None = None) -> None:
    """Start the Grader HTTP service."""
    resolved_host = _resolve_grader_host(host)
    resolved_port = _resolve_grader_port(port)
    deps = build_runtime_dependencies()
    server = create_http_server(deps, host=resolved_host, port=resolved_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
