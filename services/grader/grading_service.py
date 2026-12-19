"""Grading orchestration service for POST /v1/grade (Task 4.6).

Coordinates rubric validation, code scoring, theory LLM scoring, hybrid
non-double-counting, thread-safe submission storage, and scoped plagiarism
checking into an OpenAPI-compliant ``GradeResponseModel``.
"""

from __future__ import annotations

import copy
from typing import Any

from code_scorer import GradingStatus, StudentCodeScoreResult, score_criterion_report
from models import (
    BadRequestError,
    CriterionScoreItem,
    GradeRequestModel,
    GradeResponseModel,
    NotFoundError,
    PlagiarismSummary,
    ProviderUnavailableError,
    UnprocessableEntityError,
    UpstreamModelError,
)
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


def _format_code_criterion_comment(student_res: StudentCodeScoreResult) -> str:
    """Build concise, student-safe feedback for a code-test criterion."""
    parts = [student_res.summary_feedback]
    failed_public = [t for t in student_res.public_test_results if not t.passed]
    if failed_public:
        details = "; ".join(f"{t.name}: {t.feedback}" for t in failed_public[:3])
        parts.append(f"Public test notes: {details}")
    if student_res.hidden_summary.total_tests > 0:
        parts.append(
            f"Hidden tests: {student_res.hidden_summary.passed_tests}/"
            f"{student_res.hidden_summary.total_tests} passed."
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
        valid_levels = [
            lvl
            for lvl in sub["performance_levels"]
            if float(lvl.get("points", 0)) <= remaining_points
        ]
        if len(valid_levels) >= 2:
            sub["performance_levels"] = valid_levels
        else:
            sub.pop("performance_levels", None)

    if "partial_credit_rules" in sub:
        sub["partial_credit_rules"] = [
            r
            for r in sub["partial_credit_rules"]
            if float(r.get("points", 0)) <= remaining_points
        ]

    existing_note = str(sub.get("grading_guidelines") or "").strip()
    scope_note = (
        f"Score ONLY the qualitative/conceptual portion worth up to {remaining_points:g} points. "
        "Do not re-score automated unit test points."
    )
    sub["grading_guidelines"] = f"{existing_note} {scope_note}".strip()
    return sub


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

    def grade(self, request: GradeRequestModel) -> GradeResponseModel:
        """Validate, route, score, check plagiarism, and build ``GradeResponseModel``."""
        item, scope_id = self._resolve_item_and_scope(request)
        rubric = self._resolve_and_validate_rubric(request, item)

        criteria_list = list(rubric["criteria"])
        methods = {str(c.get("evaluation_method")) for c in criteria_list}
        has_code_criteria = bool(methods & {"unit_tests", "hybrid"})
        has_theory_criteria = bool(methods & {"llm_semantic", "exact_match"})

        if has_code_criteria and not has_theory_criteria and request.answer_code is None:
            raise BadRequestError("'answer_code' is required for code-test exercises.")
        if (
            not has_code_criteria
            and rubric.get("question_type") in ("theory", "derivation")
            and request.answer_text is None
        ):
            raise BadRequestError("'answer_text' is required for theory exercises.")

        question_text = self._resolve_question_text(item, rubric, scope_id)
        reference_answer = (
            str(item["reference_answer_md"])
            if item and isinstance(item.get("reference_answer_md"), str)
            else None
        )

        code_input = request.answer_code if request.answer_code is not None else ""
        semantic_input = (
            request.answer_text
            if request.answer_text is not None
            else (request.answer_code if request.answer_code is not None else "")
        )

        # 1. Score code-only (`unit_tests`) and `hybrid` criteria.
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
                    raise ProviderUnavailableError(
                        "Code execution sandbox is unavailable; cannot grade submission."
                    )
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
                    raise ProviderUnavailableError(
                        "Code execution sandbox is unavailable; cannot grade submission."
                    )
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
                awarded, comment = self._score_exact_match(criterion, semantic_input)
                results_by_id[cid] = CriterionScoreItem(
                    name=cname,
                    points=cmax,
                    awarded=awarded,
                    comment=comment,
                )

        # 2. Score `llm_semantic` criteria (in a single batched call) and any `hybrid` LLM sub-criteria.
        llm_criteria = [c for c in criteria_list if c.get("evaluation_method") == "llm_semantic"]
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
        plagiarism_summary, plagiarism_note = self._store_and_check_plagiarism(
            request=request,
            scope_id=scope_id,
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

    def _resolve_item_and_scope(
        self, request: GradeRequestModel
    ) -> tuple[dict[str, Any] | None, str]:
        if request.item is not None:
            scope = request.item.get("id") or request.item_id
            if not isinstance(scope, str) or not scope.strip():
                raise BadRequestError("'item.id' or 'item_id' is required to scope grading.")
            return request.item, scope.strip()

        assert request.item_id is not None
        found = self.item_registry.get(request.item_id)
        if found is None and request.rubric is None:
            raise NotFoundError(f"Exercise item '{request.item_id}' was not found.")
        return found, request.item_id

    def _resolve_and_validate_rubric(
        self, request: GradeRequestModel, item: dict[str, Any] | None
    ) -> dict[str, Any]:
        if request.rubric is not None:
            rubric = request.rubric
        else:
            assert item is not None
            rubric_id = item.get("rubric_id")
            if not isinstance(rubric_id, str) or not rubric_id.strip():
                raise UnprocessableEntityError("Item does not specify a valid 'rubric_id'.")
            found = self.rubric_registry.get(rubric_id)
            if found is None:
                raise NotFoundError(f"Rubric '{rubric_id}' was not found.")
            rubric = found

        try:
            return validate_rubric(rubric)
        except RubricValidationError as exc:
            raise UnprocessableEntityError(f"Invalid rubric: {exc}") from exc

    @staticmethod
    def _resolve_question_text(
        item: dict[str, Any] | None, rubric: dict[str, Any], scope_id: str
    ) -> str:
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
        except (LLMTimeoutError, LLMProviderError) as exc:
            raise ProviderUnavailableError(str(exc)) from exc
        except LLMResponseValidationError as exc:
            raise UpstreamModelError(str(exc)) from exc
        except InvalidGradingInputError as exc:
            raise UnprocessableEntityError(str(exc)) from exc

    @staticmethod
    def _score_exact_match(criterion: dict[str, Any], answer: str) -> tuple[float, str]:
        cmax = float(criterion["points"])
        normalized_ans = answer.strip().lower()
        if not normalized_ans:
            return 0.0, "No answer was submitted."

        candidates = list(criterion.get("accepted_alternatives") or []) + list(
            criterion.get("expected_elements") or []
        )
        for expected in candidates:
            if isinstance(expected, str) and normalized_ans == expected.strip().lower():
                return cmax, "Exact match."
        return 0.0, "Answer did not match the expected response."

    def _store_and_check_plagiarism(
        self,
        request: GradeRequestModel,
        scope_id: str,
    ) -> tuple[PlagiarismSummary, str]:
        checks: list[tuple[SubmissionKind, str]] = []
        if request.answer_code is not None:
            checks.append((SubmissionKind.CODE, request.answer_code))
        if request.answer_text is not None:
            checks.append((SubmissionKind.TEXT, request.answer_text))

        best_flag = False
        best_similarity = 0.0
        any_peer_compared = False
        safe_message = "Submission recorded; no prior peer submissions to compare."

        for kind, content in checks:
            stored = make_stored_submission(
                student_id=request.student_id,
                scope_id=scope_id,
                kind=kind,
                content=content,
            )
            self.submission_repository.save(stored)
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
            report = self.plagiarism_detector.check_submissions(records)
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
