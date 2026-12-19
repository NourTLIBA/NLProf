"""Request, response, and error models for the NLProf Grader API (Task 4.6).

Models follow ``contracts/openapi.yaml`` (``GradeRequest`` and ``GradeResponse``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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

        student_id = payload.get("student_id")
        if not isinstance(student_id, str) or not student_id.strip():
            raise BadRequestError("'student_id' is required and must be a non-empty string.")

        item_id = payload.get("item_id")
        if item_id is not None and (not isinstance(item_id, str) or not item_id.strip()):
            raise BadRequestError("'item_id' must be a non-empty string when provided.")

        item = payload.get("item")
        if item is not None and not isinstance(item, dict):
            raise BadRequestError("'item' must be a JSON object when provided.")

        if item_id is None and item is None:
            raise BadRequestError("Either 'item_id' or 'item' must be provided.")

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
            item_id=item_id.strip() if item_id is not None else None,
            item=item,
            answer_text=answer_text,
            answer_code=answer_code,
            rubric=rubric,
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
