"""Grading orchestration service for POST /v1/grade (Task 4.6).

Coordinates rubric validation, code scoring, theory LLM scoring, hybrid
non-double-counting, thread-safe submission storage, and scoped plagiarism
checking into an OpenAPI-compliant ``GradeResponseModel``.
"""

from __future__ import annotations

import copy
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from code_scorer import (
    GradingStatus,
    InvalidAssertionScriptError,
    StudentCodeScoreResult,
    score_assertion_script_report,
    score_criterion_report,
)
from jsonschema import Draft202012Validator
from models import (
    BadRequestError,
    CriterionScoreItem,
    GradeRequestModel,
    GradeResponseModel,
    NotFoundError,
    PlagiarismSummary,
    ProviderUnavailableError,
    StatsResponseModel,
    UnprocessableEntityError,
    UpstreamModelError,
    validate_finite_numbers,
)
from option_marking import mark_options
from plagiarism_detector import (
    PlagiarismDetector,
    SubmissionKind,
    SubmissionRecord,
    build_student_safe_status,
    to_grade_response_plagiarism,
)
from rubric_validator import RubricValidationError, validate_rubric
from sandbox_runner import DockerPythonSandbox
from submission_repository import (
    ItemRegistry,
    RubricRegistry,
    StoredSubmission,
    SubmissionRepository,
    make_stored_submission,
)
from theory_scorer import (
    InvalidGradingInputError,
    LLMProviderError,
    LLMResponseValidationError,
    LLMTimeoutError,
    StudentTheoryScoreResult,
    TheoryScorer,
)

DEFAULT_QA_ITEM_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "contracts" / "schemas" / "qa_item.json"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_qa_item_validator() -> Draft202012Validator:
    """Load and cache the canonical ``qa_item`` JSON Schema validator."""
    with DEFAULT_QA_ITEM_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    return Draft202012Validator(schema)


def _has_invalid_identifier_chars(value: str) -> bool:
    """Return True if an identifier is empty or contains whitespace/control chars."""
    return not value or value != value.strip() or any(ch.isspace() or ord(ch) < 32 for ch in value)


def validate_inline_item(item: dict[str, Any]) -> dict[str, Any]:
    """Validate an ad-hoc inline item against ``contracts/schemas/qa_item.json``."""
    if not isinstance(item, dict):
        raise UnprocessableEntityError("Invalid inline item: must be a JSON object.")

    validator = _get_qa_item_validator()
    errors = [
        f"{err.json_path}: {err.message}" for err in sorted(validator.iter_errors(item), key=lambda e: e.json_path)
    ]

    if isinstance(item.get("id"), str) and _has_invalid_identifier_chars(item["id"]):
        errors.append("$.id: must be a non-empty identifier without whitespace.")
    if isinstance(item.get("rubric_id"), str) and _has_invalid_identifier_chars(item["rubric_id"]):
        errors.append("$.rubric_id: must be a non-empty identifier without whitespace.")
    if isinstance(item.get("question_md"), str) and not item["question_md"].strip():
        errors.append("$.question_md: must be a non-empty string.")
    if isinstance(item.get("source"), str) and not item["source"].strip():
        errors.append("$.source: must be a non-empty string.")

    if errors:
        raise UnprocessableEntityError(f"Invalid inline item: {'; '.join(errors)}")

    return copy.deepcopy(item)


def _format_code_criterion_comment(student_res: StudentCodeScoreResult) -> str:
    """Build concise, student-safe feedback for a code-test criterion."""
    parts = [student_res.summary_feedback]
    failed_public = [t for t in student_res.public_test_results if not t.passed]
    if failed_public:
        details = "; ".join(f"{t.name}: {t.feedback}" for t in failed_public[:3])
        parts.append(f"Public test notes: {details}")
    if student_res.hidden_summary.total_tests > 0:
        parts.append(
            f"Hidden tests: {student_res.hidden_summary.passed_tests}/{student_res.hidden_summary.total_tests} passed."
        )
    return " ".join(parts)


def _build_hybrid_llm_subcriterion(
    criterion: dict[str, Any],
    remaining_points: float,
) -> dict[str, Any]:
    """Create a scoped LLM sub-criterion for unallocated hybrid points."""
    sub = copy.deepcopy(criterion)
    sub["points"] = remaining_points
    sub["evaluation_method"] = "llm_semantic"
    sub.pop("code_tests", None)

    # Filter performance levels that exceed the remaining qualitative budget.
    if "performance_levels" in sub:
        valid_levels = [lvl for lvl in sub["performance_levels"] if float(lvl.get("points", 0)) <= remaining_points]
        if len(valid_levels) >= 2:
            sub["performance_levels"] = valid_levels
        else:
            sub.pop("performance_levels", None)

    if "partial_credit_rules" in sub:
        sub["partial_credit_rules"] = [
            r for r in sub["partial_credit_rules"] if float(r.get("points", 0)) <= remaining_points
        ]

    existing_note = str(sub.get("grading_guidelines") or "").strip()
    scope_note = (
        f"Score ONLY the qualitative/conceptual portion worth up to {remaining_points:g} points. "
        "Do not re-score automated unit test points."
    )
    sub["grading_guidelines"] = f"{existing_note} {scope_note}".strip()
    return sub


_CODE_EVALUATION_METHODS = frozenset({"unit_tests", "hybrid", "assertion_script"})


def _is_code_based_derivation(
    rubric: dict[str, Any],
    item: dict[str, Any] | None,
) -> bool:
    """Return True when a derivation exercise has code-test rubric/item metadata."""
    is_derivation = rubric.get("question_type") == "derivation" or (
        isinstance(item, dict) and item.get("type") == "derivation"
    )
    if not is_derivation:
        return False
    criteria = rubric.get("criteria", [])
    has_code_test_criterion = any(isinstance(c, dict) and c.get("criterion_type") == "code_test" for c in criteria)
    has_item_tests = bool(item and isinstance(item.get("tests"), str) and item["tests"].strip())
    return has_code_test_criterion or has_item_tests


def _validate_answer_modalities(
    request: GradeRequestModel,
    rubric: dict[str, Any],
    item: dict[str, Any] | None,
) -> None:
    """Enforce required answer modalities (H-3 and M-1) before grading or persistence."""
    criteria_list = list(rubric["criteria"])
    methods = {str(c.get("evaluation_method")) for c in criteria_list}
    has_code_criteria = bool(methods & _CODE_EVALUATION_METHODS)

    if has_code_criteria and request.answer_code is None:
        raise BadRequestError("'answer_code' is required for exercises with code-test criteria.")

    item_type = item.get("type") if isinstance(item, dict) else None
    rubric_type = rubric.get("question_type")

    if item_type == "mcq" and request.answer_text is None:
        raise BadRequestError("'answer_text' is required for multiple-choice exercises.")

    if has_code_criteria:
        return

    is_prose_code_output = rubric_type == "code_output" or (
        item_type == "code_output" and rubric_type not in ("code", "code_debug", "mixed")
    )
    if is_prose_code_output and request.answer_text is None:
        raise BadRequestError("'answer_text' is required for code-output exercises.")

    is_theory_or_derivation = rubric_type in ("theory", "derivation") or (
        rubric_type is None and item_type in ("theory", "derivation")
    )
    if is_theory_or_derivation and not _is_code_based_derivation(rubric, item) and request.answer_text is None:
        raise BadRequestError("'answer_text' is required for theory exercises.")


def _build_semantic_input(
    answer_text: str | None,
    answer_code: str | None,
) -> str:
    """Build semantic-grader input, combining explanation and code when both exist."""
    text_clean = answer_text.strip() if isinstance(answer_text, str) else ""
    code_clean = answer_code.strip() if isinstance(answer_code, str) else ""
    if text_clean and code_clean:
        return f"Student Explanation:\n{text_clean}\n\nStudent Code:\n```python\n{code_clean}\n```"
    if text_clean and answer_text is not None:
        return answer_text
    if code_clean and answer_code is not None:
        return answer_code
    if answer_text is not None:
        return answer_text
    return answer_code if answer_code is not None else ""


def _render_combined_feedback_md(
    score: float,
    max_score: float,
    criteria: list[CriterionScoreItem],
    plagiarism_note: str,
) -> str:
    """Render student-safe Markdown feedback for ``GradeResponse.feedback_md``."""
    lines = [f"**Score:** {score:g} / {max_score:g}", ""]
    for item in criteria:
        lines.append(f"### {item.name} ({item.awarded:g} / {item.points:g})")
        lines.append(item.comment)
        lines.append("")
    lines.append(f"**Integrity Check:** {plagiarism_note}")
    return "\n".join(lines).strip()


class GradingOrchestrator:
    """Orchestrates end-to-end grading for POST /v1/grade."""

    def __init__(
        self,
        rubric_registry: RubricRegistry,
        item_registry: ItemRegistry,
        submission_repository: SubmissionRepository,
        sandbox: DockerPythonSandbox | None = None,
        theory_scorer: TheoryScorer | None = None,
        plagiarism_detector: PlagiarismDetector | None = None,
    ) -> None:
        self.rubric_registry = rubric_registry
        self.item_registry = item_registry
        self.submission_repository = submission_repository
        self.sandbox = sandbox or DockerPythonSandbox()
        self.theory_scorer = theory_scorer
        self.plagiarism_detector = plagiarism_detector or PlagiarismDetector()

    def get_stats(self) -> StatsResponseModel:
        """Compute aggregate submission statistics from the backing repository."""
        get_stats_fn = getattr(self.submission_repository, "get_stats", None)
        if not callable(get_stats_fn):
            raise ProviderUnavailableError("Submission statistics are not supported by the configured repository.")
        stats = get_stats_fn()
        if not isinstance(stats, StatsResponseModel):
            raise TypeError(f"Expected StatsResponseModel from repository.get_stats(), got {type(stats).__name__}.")
        return stats

    def grade(self, request: GradeRequestModel) -> GradeResponseModel:
        """Validate, route, score, check plagiarism, and build ``GradeResponseModel``."""
        if request.item is not None:
            validate_finite_numbers(request.item, "$.item")
        if request.rubric is not None:
            validate_finite_numbers(request.rubric, "$.rubric")

        item, scope_id, is_registered_item = self._resolve_item_and_scope(request)
        rubric = self._resolve_and_validate_rubric(request, item, is_registered_item=is_registered_item)

        _validate_answer_modalities(request, rubric, item)
        criteria_list = list(rubric["criteria"])

        question_text = self._resolve_question_text(item, rubric, scope_id)
        reference_answer = (
            str(item["reference_answer_md"]) if item and isinstance(item.get("reference_answer_md"), str) else None
        )

        code_input = request.answer_code if request.answer_code is not None else ""
        semantic_input = _build_semantic_input(request.answer_text, request.answer_code)
        exact_match_input = request.answer_text if request.answer_text is not None else code_input

        # 1. Score code-only (`unit_tests`, `assertion_script`) and `hybrid` criteria.
        results_by_id: dict[str, CriterionScoreItem] = {}
        hybrid_llm_tasks: list[tuple[dict[str, Any], float, float, str]] = []

        for criterion in criteria_list:
            cid = str(criterion["id"])
            cname = str(criterion["name"])
            cmax = float(criterion["points"])
            method = str(criterion["evaluation_method"])

            if method == "unit_tests":
                code_report = score_criterion_report(code_input, criterion, sandbox=self.sandbox)
                if code_report.student.status == GradingStatus.SANDBOX_ERROR:
                    if code_report.student.error_type == "SandboxCapacityError":
                        raise ProviderUnavailableError(
                            "Code execution sandbox is currently at capacity; please try again later."
                        )
                    raise ProviderUnavailableError("Code execution sandbox is unavailable; cannot grade submission.")
                awarded = min(cmax, max(0.0, code_report.student.awarded_points))
                results_by_id[cid] = CriterionScoreItem(
                    name=cname,
                    points=cmax,
                    awarded=awarded,
                    comment=_format_code_criterion_comment(code_report.student),
                )
            elif method == "assertion_script":
                if item is None:
                    raise UnprocessableEntityError(
                        "Exercise item metadata is required to evaluate 'assertion_script' criteria."
                    )
                raw_test_script = item.get("tests")
                if not isinstance(raw_test_script, str) or not raw_test_script.strip():
                    raise UnprocessableEntityError("Exercise item is missing a valid instructor assertion test script.")
                try:
                    code_report = score_assertion_script_report(
                        code_input,
                        criterion,
                        raw_test_script,
                        sandbox=self.sandbox,
                    )
                except InvalidAssertionScriptError as exc:
                    raise UnprocessableEntityError(
                        "Exercise item contains an invalid instructor assertion test script."
                    ) from exc
                if code_report.student.status == GradingStatus.SANDBOX_ERROR:
                    if code_report.student.error_type == "SandboxCapacityError":
                        raise ProviderUnavailableError(
                            "Code execution sandbox is currently at capacity; please try again later."
                        )
                    raise ProviderUnavailableError("Code execution sandbox is unavailable; cannot grade submission.")
                awarded = min(cmax, max(0.0, code_report.student.awarded_points))
                results_by_id[cid] = CriterionScoreItem(
                    name=cname,
                    points=cmax,
                    awarded=awarded,
                    comment=_format_code_criterion_comment(code_report.student),
                )
            elif method == "hybrid":
                code_report = score_criterion_report(code_input, criterion, sandbox=self.sandbox)
                if code_report.student.status == GradingStatus.SANDBOX_ERROR:
                    if code_report.student.error_type == "SandboxCapacityError":
                        raise ProviderUnavailableError(
                            "Code execution sandbox is currently at capacity; please try again later."
                        )
                    raise ProviderUnavailableError("Code execution sandbox is unavailable; cannot grade submission.")
                code_awarded = min(cmax, max(0.0, code_report.student.awarded_points))
                allocated_tests = code_report.student.allocated_test_points
                remaining_llm_max = max(0.0, round(cmax - allocated_tests, 6))
                if remaining_llm_max > 0:
                    sub_crit = _build_hybrid_llm_subcriterion(criterion, remaining_llm_max)
                    hybrid_llm_tasks.append(
                        (
                            sub_crit,
                            code_awarded,
                            allocated_tests,
                            _format_code_criterion_comment(code_report.student),
                        )
                    )
                else:
                    results_by_id[cid] = CriterionScoreItem(
                        name=cname,
                        points=cmax,
                        awarded=code_awarded,
                        comment=_format_code_criterion_comment(code_report.student),
                    )
            elif method == "exact_match":
                awarded, comment = self._score_exact_match(criterion, exact_match_input)
                results_by_id[cid] = CriterionScoreItem(
                    name=cname,
                    points=cmax,
                    awarded=awarded,
                    comment=comment,
                )

        # 2. Score `llm_semantic` criteria (in a single batched call) and any `hybrid` LLM sub-criteria.
        llm_criteria = [c for c in criteria_list if c.get("evaluation_method") == "llm_semantic"]
        # A multiple choice answer with clear option letters needs no judge.
        options = mark_options(item, request.answer_text or "") if item and len(criteria_list) == 1 else None
        if llm_criteria and options:
            only = llm_criteria.pop()
            cmax = float(only["points"])
            results_by_id[str(only["id"])] = CriterionScoreItem(
                name=str(only["name"]), points=cmax, awarded=round(cmax * options[0], 6), comment=options[1]
            )
        if llm_criteria:
            theory_res = self._invoke_theory_scorer(
                question_text=question_text,
                student_answer=semantic_input,
                rubric=rubric,
                target_criteria=llm_criteria,
                reference_answer=reference_answer,
            )
            for crit_fb in theory_res.criteria:
                results_by_id[crit_fb.criterion_id] = CriterionScoreItem(
                    name=crit_fb.criterion_name,
                    points=crit_fb.max_points,
                    awarded=min(crit_fb.max_points, max(0.0, crit_fb.awarded_points)),
                    comment=crit_fb.feedback,
                )

        for sub_crit, code_awarded, allocated_tests, code_comment in hybrid_llm_tasks:
            cid = str(sub_crit["id"])
            orig_crit = next(c for c in criteria_list if str(c["id"]) == cid)
            orig_max = float(orig_crit["points"])
            theory_sub = self._invoke_theory_scorer(
                question_text=question_text,
                student_answer=semantic_input,
                rubric=rubric,
                target_criteria=[sub_crit],
                reference_answer=reference_answer,
            )
            llm_fb = theory_sub.criteria[0]
            combined_awarded = min(
                orig_max,
                max(0.0, round(code_awarded + llm_fb.awarded_points, 6)),
            )
            combined_comment = (
                f"Automated tests ({code_awarded:g}/{allocated_tests:g}): {code_comment} "
                f"Qualitative review ({llm_fb.awarded_points:g}/{sub_crit['points']:g}): "
                f"{llm_fb.feedback}"
            )
            results_by_id[cid] = CriterionScoreItem(
                name=str(orig_crit["name"]),
                points=orig_max,
                awarded=combined_awarded,
                comment=combined_comment,
            )

        ordered_items = [results_by_id[str(c["id"])] for c in criteria_list]
        max_score = round(float(rubric["total_points"]), 6)
        raw_total = round(sum(item.awarded for item in ordered_items), 6)
        final_score = min(max_score, max(0.0, raw_total))

        # 3. Store submission(s) and run scoped plagiarism detection.
        starter_code = self._resolve_starter_code(
            item,
            is_registered_item=is_registered_item,
        )
        plagiarism_summary, plagiarism_note = self._store_and_check_plagiarism(
            request=request,
            scope_id=scope_id,
            starter_code=starter_code,
        )

        feedback_md = _render_combined_feedback_md(
            score=final_score,
            max_score=max_score,
            criteria=ordered_items,
            plagiarism_note=plagiarism_note,
        )

        return GradeResponseModel(
            score=final_score,
            max_score=max_score,
            criteria=tuple(ordered_items),
            feedback_md=feedback_md,
            plagiarism=plagiarism_summary,
        )

    def _resolve_item_and_scope(self, request: GradeRequestModel) -> tuple[dict[str, Any] | None, str, bool]:
        if request.item_id is None and request.item is None:
            raise BadRequestError("Either 'item_id' or 'item' must be provided.")

        if request.item_id is not None and request.item is not None:
            inline_id = request.item.get("id")
            if not isinstance(inline_id, str) or not inline_id.strip():
                raise BadRequestError(
                    "'item.id' must be a non-empty string when both 'item_id' and 'item' are provided."
                )
            if inline_id != request.item_id:
                raise BadRequestError(
                    "'item_id' and 'item.id' must be identical non-empty strings when both are provided."
                )

        if request.item_id is not None:
            registered = self.item_registry.get(request.item_id)
            if registered is not None:
                if request.item is not None:
                    raise BadRequestError(
                        f"Registered exercise '{request.item_id}' cannot be overridden with an inline 'item'."
                    )
                if request.rubric is not None:
                    raise BadRequestError(
                        f"Registered exercise '{request.item_id}' cannot be overridden with an inline 'rubric'."
                    )
                return registered, request.item_id, True

        if request.item is not None:
            raw_inline_id = request.item.get("id")
            if (
                isinstance(raw_inline_id, str)
                and raw_inline_id.strip()
                and self.item_registry.get(raw_inline_id) is not None
            ):
                raise BadRequestError(
                    f"Inline item id '{raw_inline_id}' matches a registered exercise and cannot shadow it."
                )
            validated_item = validate_inline_item(request.item)
            inline_id = str(validated_item["id"])
            if self.item_registry.get(inline_id) is not None:
                raise BadRequestError(
                    f"Inline item id '{inline_id}' matches a registered exercise and cannot shadow it."
                )
            return validated_item, inline_id, False

        assert request.item_id is not None
        if request.rubric is None:
            raise NotFoundError(f"Exercise item '{request.item_id}' was not found.")
        return None, request.item_id, False

    def _resolve_and_validate_rubric(
        self,
        request: GradeRequestModel,
        item: dict[str, Any] | None,
        *,
        is_registered_item: bool = False,
    ) -> dict[str, Any]:
        if is_registered_item and request.rubric is not None:
            raise BadRequestError("Registered exercise cannot be graded with a request-provided 'rubric'.")

        if not is_registered_item and request.rubric is not None:
            rubric = copy.deepcopy(request.rubric)
            skip_validation = False
        else:
            assert item is not None
            rubric_id = item.get("rubric_id")
            if not isinstance(rubric_id, str) or not rubric_id.strip():
                raise UnprocessableEntityError("Item does not specify a valid 'rubric_id'.")
            get_with_status = getattr(self.rubric_registry, "get_with_validation_status", None)
            if callable(get_with_status):
                found, is_validated = get_with_status(rubric_id)
            else:
                found = self.rubric_registry.get(rubric_id)
                is_validated = False
            if found is None:
                raise NotFoundError(f"Rubric '{rubric_id}' was not found.")
            rubric = found
            skip_validation = bool(is_validated)

        if skip_validation:
            return rubric

        try:
            return validate_rubric(rubric)
        except RubricValidationError as exc:
            raise UnprocessableEntityError(f"Invalid rubric: {exc}") from exc

    @staticmethod
    def _resolve_question_text(item: dict[str, Any] | None, rubric: dict[str, Any], scope_id: str) -> str:
        if item and isinstance(item.get("question_md"), str) and item["question_md"].strip():
            return item["question_md"].strip()
        for key in ("description", "title"):
            val = rubric.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return f"Exercise {scope_id}"

    def _invoke_theory_scorer(
        self,
        question_text: str,
        student_answer: str,
        rubric: dict[str, Any],
        target_criteria: list[dict[str, Any]],
        reference_answer: str | None,
    ) -> StudentTheoryScoreResult:
        if self.theory_scorer is None:
            raise ProviderUnavailableError(
                "Theory grading LLM provider is not configured; cannot grade theory criteria."
            )

        scoped_rubric = copy.deepcopy(rubric)
        scoped_rubric["criteria"] = target_criteria
        scoped_rubric["total_points"] = sum(float(c["points"]) for c in target_criteria)

        try:
            return self.theory_scorer.score(
                question=question_text,
                student_answer=student_answer,
                rubric=scoped_rubric,
                reference_answer=reference_answer,
                validate=False,
            )
        except LLMTimeoutError as exc:
            logger.warning("Theory grading LLM provider timed out: %s", exc)
            raise ProviderUnavailableError("Theory grading LLM provider timed out; please try again later.") from exc
        except LLMProviderError as exc:
            logger.warning("Theory grading LLM provider error: %s", exc)
            raise ProviderUnavailableError("Theory grading LLM provider is currently unavailable.") from exc
        except LLMResponseValidationError as exc:
            logger.warning("Theory grading LLM returned invalid structured output: %s", exc)
            raise UpstreamModelError("Theory grading LLM returned an invalid response.") from exc
        except InvalidGradingInputError as exc:
            raise UnprocessableEntityError(str(exc)) from exc

    @staticmethod
    def _score_exact_match(criterion: dict[str, Any], answer: str) -> tuple[float, str]:
        cmax = float(criterion["points"])
        normalized_ans = answer.strip().lower()
        if not normalized_ans:
            return 0.0, "No answer was submitted."

        candidates = list(criterion.get("accepted_alternatives") or []) + list(criterion.get("expected_elements") or [])
        for expected in candidates:
            if isinstance(expected, str) and normalized_ans == expected.strip().lower():
                return cmax, "Exact match."
        return 0.0, "Answer did not match the expected response."

    @staticmethod
    def _resolve_starter_code(
        item: dict[str, Any] | None,
        *,
        is_registered_item: bool,
    ) -> str | None:
        """Return canonical instructor starter code for registered ``code_debug`` items."""
        if not is_registered_item or not isinstance(item, dict):
            return None
        if item.get("type") != "code_debug":
            return None
        raw_code = item.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            return raw_code
        return None

    def _save_submissions_atomically(self, submissions: list[StoredSubmission]) -> None:
        """Persist modality submissions and roll back prior state on failure.

        Uses ``save_many()`` when supported by the repository. Otherwise saves
        sequentially, restoring any overwritten prior submission via ``save()``
        and deleting newly inserted records via ``delete()`` when available.
        Protocol-only repositories (implementing only ``save()`` and
        ``list_by_scope()``) can restore overwritten records but cannot remove
        newly inserted records on rollback.
        """
        if not submissions:
            return

        save_many = getattr(self.submission_repository, "save_many", None)
        if callable(save_many):
            save_many(submissions)
            return

        saved: list[tuple[StoredSubmission, StoredSubmission | None]] = []
        delete_fn = getattr(self.submission_repository, "delete", None)
        try:
            for submission in submissions:
                existing = self.submission_repository.list_by_scope(submission.scope_id, submission.kind)
                prior = next(
                    (entry for entry in existing if entry.student_id == submission.student_id),
                    None,
                )
                self.submission_repository.save(submission)
                saved.append((submission, prior))
        except Exception:
            for submission, prior in reversed(saved):
                try:
                    if prior is not None:
                        self.submission_repository.save(prior)
                    elif callable(delete_fn):
                        delete_fn(
                            submission.scope_id,
                            submission.kind,
                            submission.student_id,
                        )
                    else:
                        logger.warning(
                            "Cannot remove newly inserted submission '%s' during rollback "
                            "because repository does not implement delete() or save_many()",
                            submission.submission_id,
                        )
                except Exception:
                    logger.exception(
                        "Failed to roll back submission '%s' after persistence failure",
                        submission.submission_id,
                    )
            raise

    def _store_and_check_plagiarism(
        self,
        request: GradeRequestModel,
        scope_id: str,
        starter_code: str | None = None,
    ) -> tuple[PlagiarismSummary, str]:
        checks: list[tuple[SubmissionKind, str]] = []
        if request.answer_code is not None:
            checks.append((SubmissionKind.CODE, request.answer_code))
        if request.answer_text is not None:
            checks.append((SubmissionKind.TEXT, request.answer_text))

        pending = [
            make_stored_submission(
                student_id=request.student_id,
                scope_id=scope_id,
                kind=kind,
                content=content,
            )
            for kind, content in checks
        ]
        self._save_submissions_atomically(pending)

        best_flag = False
        best_similarity = 0.0
        any_peer_compared = False
        safe_message = "Submission recorded; no prior peer submissions to compare."

        for kind, _ in checks:
            peers_and_self = self.submission_repository.list_by_scope(scope_id, kind)

            if len(peers_and_self) < 2:
                continue

            any_peer_compared = True
            records = [
                SubmissionRecord(
                    student_id=entry.student_id,
                    assignment_id=scope_id,
                    question_id=scope_id,
                    kind=entry.kind,
                    content=entry.content,
                    submission_id=entry.submission_id,
                )
                for entry in peers_and_self
            ]
            effective_starter = starter_code if kind == SubmissionKind.CODE else None
            targeted_check = getattr(self.plagiarism_detector, "check_submission_against_peers", None)
            detector_cls = type(self.plagiarism_detector)
            instance_dict = getattr(self.plagiarism_detector, "__dict__", {})
            overrides_only_batch = (
                isinstance(self.plagiarism_detector, PlagiarismDetector)
                and (
                    "check_submissions" in instance_dict
                    or detector_cls.check_submissions is not PlagiarismDetector.check_submissions
                )
                and "check_submission_against_peers" not in instance_dict
                and detector_cls.check_submission_against_peers is PlagiarismDetector.check_submission_against_peers
            )
            target_record = next((r for r in records if r.student_id == request.student_id), None)
            if callable(targeted_check) and not overrides_only_batch and target_record is not None:
                peer_records = [r for r in records if r.student_id != request.student_id]
                report = targeted_check(
                    target_record,
                    peer_records,
                    starter_code=effective_starter,
                )
            else:
                report = self.plagiarism_detector.check_submissions(
                    records,
                    starter_code=effective_starter,
                )
            payload = to_grade_response_plagiarism(
                request.student_id,
                report,
                include_match_for_instructor=False,
            )
            student_status = build_student_safe_status(request.student_id, report)

            sim = float(payload["similarity"])
            if bool(payload["flag"]):
                best_flag = True
                safe_message = student_status.message
            if sim > best_similarity:
                best_similarity = sim
                if not best_flag:
                    safe_message = student_status.message

        if any_peer_compared and not best_flag:
            safe_message = "Submission similarity check completed."

        return (
            PlagiarismSummary(
                flag=best_flag,
                similarity=round(best_similarity, 4),
                match=None,
            ),
            safe_message,
        )
