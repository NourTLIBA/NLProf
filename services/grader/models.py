"""Request, response, and error models for the NLProf Grader API (Task 4.6).

Models follow ``contracts/openapi.yaml`` (``GradeRequest`` and ``GradeResponse``).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any


def validate_finite_numbers(value: Any, path: str = "$") -> None:
    """Reject non-finite floats (NaN, +Inf, -Inf) anywhere in a request payload."""
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BadRequestError(
                f"Non-finite numeric value at '{path}' is not allowed."
            )
        return
    if isinstance(value, dict):
        for key, item in value.items():
            validate_finite_numbers(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            validate_finite_numbers(item, f"{path}[{idx}]")


class GraderAPIError(Exception):
    """Base HTTP-mapped error raised by the grader service."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.error_code,
                "message": self.message,
            }
        }


class BadRequestError(GraderAPIError):
    """400 Bad Request for malformed payloads or missing required request fields."""

    status_code = 400
    error_code = "bad_request"


class NotFoundError(GraderAPIError):
    """404 Not Found when a referenced item_id or rubric_id does not exist."""

    status_code = 404
    error_code = "not_found"


class UnprocessableEntityError(GraderAPIError):
    """422 Unprocessable Entity for invalid rubrics or semantic request errors."""

    status_code = 422
    error_code = "unprocessable_entity"


class ProviderUnavailableError(GraderAPIError):
    """503 Service Unavailable when Docker sandbox or LLM provider fails."""

    status_code = 503
    error_code = "provider_unavailable"


class UpstreamModelError(GraderAPIError):
    """502 Bad Gateway when the LLM judge returns invalid/malformed output."""

    status_code = 502
    error_code = "upstream_model_error"


@dataclass(frozen=True)
class GradeRequestModel:
    """Validated payload corresponding to OpenAPI ``GradeRequest``."""

    student_id: str
    item_id: str | None = None
    item: dict[str, Any] | None = None
    answer_text: str | None = None
    answer_code: str | None = None
    rubric: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> GradeRequestModel:
        """Parse and validate a JSON request body into ``GradeRequestModel``."""
        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")

        validate_finite_numbers(payload)

        student_id = payload.get("student_id")
        if not isinstance(student_id, str) or not student_id.strip():
            raise BadRequestError("'student_id' is required and must be a non-empty string.")

        raw_item_id = payload.get("item_id")
        if raw_item_id is not None and (not isinstance(raw_item_id, str) or not raw_item_id.strip()):
            raise BadRequestError("'item_id' must be a non-empty string when provided.")

        item = payload.get("item")
        if item is not None and not isinstance(item, dict):
            raise BadRequestError("'item' must be a JSON object when provided.")

        if raw_item_id is None and item is None:
            raise BadRequestError("Either 'item_id' or 'item' must be provided.")

        normalized_item_id = raw_item_id.strip() if raw_item_id is not None else None
        if raw_item_id is not None and item is not None:
            inline_id = item.get("id")
            if not isinstance(inline_id, str) or not inline_id.strip():
                raise BadRequestError(
                    "'item.id' must be a non-empty string when both 'item_id' and 'item' are provided."
                )
            if inline_id != raw_item_id or inline_id != normalized_item_id:
                raise BadRequestError(
                    "'item_id' and 'item.id' must be identical non-empty strings when both are provided."
                )

        answer_text = payload.get("answer_text")
        if answer_text is not None and not isinstance(answer_text, str):
            raise BadRequestError("'answer_text' must be a string when provided.")

        answer_code = payload.get("answer_code")
        if answer_code is not None and not isinstance(answer_code, str):
            raise BadRequestError("'answer_code' must be a string when provided.")

        if answer_text is None and answer_code is None:
            raise BadRequestError("At least one of 'answer_text' or 'answer_code' must be provided.")

        rubric = payload.get("rubric")
        if rubric is not None and not isinstance(rubric, dict):
            raise BadRequestError("'rubric' must be a JSON object when provided.")

        return cls(
            student_id=student_id.strip(),
            item_id=normalized_item_id,
            item=copy.deepcopy(item) if item is not None else None,
            answer_text=answer_text,
            answer_code=answer_code,
            rubric=copy.deepcopy(rubric) if rubric is not None else None,
        )


@dataclass(frozen=True)
class CriterionScoreItem:
    """Single criterion entry in ``GradeResponse.criteria``."""

    name: str
    points: float
    awarded: float
    comment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "points": self.points,
            "awarded": self.awarded,
            "comment": self.comment,
        }


@dataclass(frozen=True)
class PlagiarismSummary:
    """OpenAPI ``GradeResponse.plagiarism`` representation.

    ``match`` is omitted unless explicitly populated for instructor-only use.
    """

    flag: bool
    similarity: float
    match: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "flag": self.flag,
            "similarity": self.similarity,
        }
        if self.match is not None:
            data["match"] = self.match
        return data


@dataclass(frozen=True)
class GradeResponseModel:
    """Validated response matching OpenAPI ``GradeResponse``."""

    score: float
    max_score: float
    criteria: tuple[CriterionScoreItem, ...]
    feedback_md: str
    plagiarism: PlagiarismSummary = field(
        default_factory=lambda: PlagiarismSummary(flag=False, similarity=0.0)
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "max_score": self.max_score,
            "criteria": [c.to_dict() for c in self.criteria],
            "feedback_md": self.feedback_md,
            "plagiarism": self.plagiarism.to_dict(),
        }


@dataclass(frozen=True)
class StatsResponseModel:
    """Validated response matching OpenAPI ``StatsResponse``."""

    total_submissions: int
    code_submissions: int
    text_submissions: int
    unique_students: int
    unique_scopes: int
    latest_submission_at: str | None
    persistence: str = "in_memory"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_submissions": self.total_submissions,
            "by_modality": {
                "code": self.code_submissions,
                "text": self.text_submissions,
            },
            "unique_students": self.unique_students,
            "unique_scopes": self.unique_scopes,
            "latest_submission_at": self.latest_submission_at,
            "persistence": self.persistence,
        }
