"""Submission storage and item/rubric registries for the NLProf Grader API (Task 4.6).

Provides a thread-safe in-memory ``SubmissionRepository`` suitable for local
development and deterministic testing. Note: in-memory storage is ephemeral and
does NOT persist across process restarts; a database-backed implementation can
drop in via the ``SubmissionRepository`` protocol later.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import sys
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from models import StatsResponseModel
from plagiarism_detector import SubmissionKind
from rubric_validator import validate_rubric

_ADAPTED_QUESTION_TYPES = frozenset({"theory", "derivation", "code_debug", "code_output", "code", "mixed"})
_VALID_RAW_CRITERION_TYPES = frozenset({"concept", "maths", "code_test"})
_DYNAMIC_EXEC_OR_IMPORT_NAMES = frozenset({"__import__", "eval", "exec", "compile"})
_DYNAMIC_IMPORT_ATTRS = frozenset({"import_module", "__import__"})
_TOPIC_ID_RE = re.compile(r"^T[0-9]{2}$")

_CODE_OUTPUT_GUIDELINES = (
    "Semantic output-prediction evaluation: expected_elements describes the "
    "expected printed program output rather than an executable student code test."
)
_PHASE1_DEFERRED_CODE_TEST_GUIDELINES = (
    "Phase 1 semantic evaluation ONLY: automated Docker sandbox execution of "
    "item assertion tests is not enabled in Phase 1. Evaluate the submitted code "
    "or reasoning semantically against the expected behavior; do NOT state or "
    "imply that automated execution tests passed."
)
_MCQ_GENERAL_GUIDELINES = (
    "Adapted from an MCQ item (rubric question_type omitted for schema "
    "compatibility; source item preserves type='mcq'). Accept an unambiguous "
    "matching option letter or equivalent option text matching expected_elements."
)


@dataclass(frozen=True)
class StoredSubmission:
    """Stored submission record scoped to an exercise/question and modality."""

    student_id: str
    scope_id: str
    kind: SubmissionKind
    content: str
    submission_id: str
    created_at: str


class SubmissionRepository(Protocol):
    """Persistence abstraction for student submissions used by plagiarism detection."""

    def save(self, submission: StoredSubmission) -> StoredSubmission:
        """Store or update a student's submission for a given scope and modality."""
        ...

    def list_by_scope(self, scope_id: str, kind: SubmissionKind) -> list[StoredSubmission]:
        """Return all submissions matching ``scope_id`` and ``kind``."""
        ...


class InMemorySubmissionRepository:
    """Thread-safe in-memory repository (ephemeral; non-persistent across restarts).

    Deduplicates entries by ``(scope_id, kind, student_id)`` so repeated requests
    from the same student update their latest submission instead of creating
    duplicate comparisons or self-plagiarism pairs.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, SubmissionKind, str], StoredSubmission] = {}
        self._by_scope: dict[tuple[str, SubmissionKind], dict[str, StoredSubmission]] = {}

    def save(self, submission: StoredSubmission) -> StoredSubmission:
        with self._lock:
            key = (submission.scope_id, submission.kind, submission.student_id)
            self._entries[key] = submission
            scope_key = (submission.scope_id, submission.kind)
            self._by_scope.setdefault(scope_key, {})[submission.student_id] = submission
            return submission

    def delete(self, scope_id: str, kind: SubmissionKind, student_id: str) -> StoredSubmission | None:
        with self._lock:
            key = (scope_id, kind, student_id)
            removed = self._entries.pop(key, None)
            scope_key = (scope_id, kind)
            bucket = self._by_scope.get(scope_key)
            if bucket is not None:
                bucket.pop(student_id, None)
                if not bucket:
                    self._by_scope.pop(scope_key, None)
            return removed

    def save_many(self, submissions: Sequence[StoredSubmission]) -> list[StoredSubmission]:
        """Atomically persist multiple submissions, rolling back on failure."""
        with self._lock:
            previous: dict[tuple[str, SubmissionKind, str], StoredSubmission | None] = {}
            saved: list[StoredSubmission] = []
            try:
                for submission in submissions:
                    key = (submission.scope_id, submission.kind, submission.student_id)
                    if key not in previous:
                        previous[key] = self._entries.get(key)
                    saved.append(self.save(submission))
            except Exception:
                for key, prior in previous.items():
                    scope_id, kind, student_id = key
                    scope_key = (scope_id, kind)
                    if prior is None:
                        self._entries.pop(key, None)
                        bucket = self._by_scope.get(scope_key)
                        if bucket is not None:
                            bucket.pop(student_id, None)
                            if not bucket:
                                self._by_scope.pop(scope_key, None)
                    else:
                        self._entries[key] = prior
                        self._by_scope.setdefault(scope_key, {})[student_id] = prior
                raise
            return saved

    def list_by_scope(self, scope_id: str, kind: SubmissionKind) -> list[StoredSubmission]:
        with self._lock:
            bucket = self._by_scope.get((scope_id, kind))
            return list(bucket.values()) if bucket else []

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_stats(self) -> StatsResponseModel:
        """Compute thread-safe aggregate statistics from stored submissions."""
        with self._lock:
            entries = list(self._entries.values())

        code_count = 0
        text_count = 0
        students: set[str] = set()
        scopes: set[str] = set()
        latest_dt: datetime | None = None
        latest_raw: str | None = None

        for entry in entries:
            if entry.kind == SubmissionKind.CODE:
                code_count += 1
            elif entry.kind == SubmissionKind.TEXT:
                text_count += 1
            students.add(entry.student_id)
            scopes.add(entry.scope_id)
            parsed_dt = _parse_submission_timestamp(entry.created_at)
            if parsed_dt is not None and (latest_dt is None or parsed_dt > latest_dt):
                latest_dt = parsed_dt
                latest_raw = entry.created_at

        return StatsResponseModel(
            total_submissions=len(entries),
            code_submissions=code_count,
            text_submissions=text_count,
            unique_students=len(students),
            unique_scopes=len(scopes),
            latest_submission_at=latest_raw,
            persistence="in_memory",
        )


def _parse_submission_timestamp(raw: str) -> datetime | None:
    """Parse an ISO-8601 timestamp into UTC for chronological comparison."""
    try:
        parsed = datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def make_stored_submission(
    student_id: str,
    scope_id: str,
    kind: SubmissionKind,
    content: str,
) -> StoredSubmission:
    """Construct a timestamped ``StoredSubmission`` with a unique ID."""
    return StoredSubmission(
        student_id=student_id,
        scope_id=scope_id,
        kind=kind,
        content=content,
        submission_id=f"sub_{uuid.uuid4().hex[:12]}",
        created_at=datetime.now(UTC).isoformat(),
    )


def _iter_jsonl_objects(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Read non-empty JSON object rows from a UTF-8 JSONL file."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path} at line {lineno}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise TypeError(f"Expected a JSON object in {path} at line {lineno}.")
            rows.append((lineno, parsed))
    return rows


def _require_non_empty_str(mapping: dict[str, Any], key: str, *, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: field '{key}' must be a non-empty string.")
    return value


def _is_stdlib_python_source(source: str) -> bool:
    """Return True if Python source parses cleanly and uses only static stdlib imports."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_module = alias.name.split(".", 1)[0]
                if top_module == "importlib" or top_module not in sys.stdlib_module_names:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False
            top_module = node.module.split(".", 1)[0]
            if top_module == "importlib" or top_module not in sys.stdlib_module_names:
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_EXEC_OR_IMPORT_NAMES:
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr in _DYNAMIC_IMPORT_ATTRS:
                return False
    return True


def is_stdlib_code_debug_item(item: dict[str, Any] | None) -> bool:
    """Return True when a ``code_debug`` item is eligible for stdlib assertion execution.

    Conservatively inspects both ``item["code"]`` and ``item["tests"]`` via AST
    and excludes items with syntax errors, relative/non-stdlib imports, or
    dynamic import/execution calls.
    """
    if not isinstance(item, dict) or item.get("type") != "code_debug":
        return False

    tests = item.get("tests")
    if not isinstance(tests, str) or not tests.strip():
        return False
    if not _is_stdlib_python_source(tests):
        return False

    code = item.get("code")
    if code is not None:
        if not isinstance(code, str):
            return False
        if code.strip() and not _is_stdlib_python_source(code):
            return False

    return True


def _build_adapted_criterion(
    raw_criterion: Any,
    *,
    rubric_id: str,
    index: int,
    item_type: str | None,
    eligible_assertion_debug: bool = False,
) -> dict[str, Any]:
    """Convert one dataset rubric criterion into the Grader rubric Criterion shape."""
    ctx = f"Rubric '{rubric_id}' criterion #{index}"
    if not isinstance(raw_criterion, dict):
        raise TypeError(f"{ctx}: criterion must be a JSON object.")

    name = _require_non_empty_str(raw_criterion, "name", context=ctx)
    expected = _require_non_empty_str(raw_criterion, "expected", context=ctx)
    raw_type = _require_non_empty_str(raw_criterion, "type", context=ctx)
    if raw_type not in _VALID_RAW_CRITERION_TYPES:
        raise ValueError(
            f"{ctx}: unsupported criterion type '{raw_type}'; expected one of {sorted(_VALID_RAW_CRITERION_TYPES)}."
        )

    raw_points = raw_criterion.get("points")
    if (
        isinstance(raw_points, bool)
        or not isinstance(raw_points, (int, float))
        or not math.isfinite(float(raw_points))
        or float(raw_points) <= 0
    ):
        raise ValueError(f"{ctx}: field 'points' must be a finite number > 0.")

    evaluation_method = "llm_semantic"
    grading_guidelines: str | None = None
    if raw_type == "code_test":
        if item_type == "code_output":
            grading_guidelines = _CODE_OUTPUT_GUIDELINES
        elif eligible_assertion_debug:
            evaluation_method = "assertion_script"
        else:
            grading_guidelines = _PHASE1_DEFERRED_CODE_TEST_GUIDELINES

    criterion: dict[str, Any] = {
        "id": f"{rubric_id}_c{index}",
        "name": name,
        "criterion_type": raw_type,
        "points": round(float(raw_points), 6),
        "evaluation_method": evaluation_method,
        "expected_elements": [expected],
    }
    if grading_guidelines is not None:
        criterion["grading_guidelines"] = grading_guidelines

    return criterion


def adapt_dataset_rubric(
    raw_rubric: dict[str, Any],
    item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt a team dataset JSONL rubric record into ``contracts/schemas/rubric.json`` format.

    Mapping rules:
    - ``id`` -> ``rubric_id``
    - ``total_points`` computed as ``round(sum(criterion.points), 6)``
    - deterministic criterion IDs generated as ``f"{rubric_id}_c{index}"``
    - ``expected`` string -> ``expected_elements`` single-item list
    - original ``type`` preserved as ``criterion_type``
    - ``code_test`` criteria on eligible stdlib-only ``code_debug`` items use
      ``evaluation_method = "assertion_script"`` (executed via ``item["tests"]``);
    - all other criteria (including third-party-dependent ``code_debug`` items,
      ``derivation``, ``code_output``, ``theory``, and ``mcq``) use
      ``evaluation_method = "llm_semantic"``;
    - ``mcq`` omits ``question_type`` (absent from ``rubric.json`` enum) while keeping
      MCQ instructions in ``general_guidelines`` and ``type="mcq"`` on the paired item.
    """
    if not isinstance(raw_rubric, dict):
        raise TypeError("Dataset rubric entry must be a JSON object.")

    rubric_id = _require_non_empty_str(raw_rubric, "id", context="Dataset rubric")
    raw_criteria = raw_rubric.get("criteria")
    if not isinstance(raw_criteria, list) or not raw_criteria:
        raise ValueError(f"Rubric '{rubric_id}': field 'criteria' must be a non-empty list.")

    item_type: str | None = None
    if isinstance(item, dict) and isinstance(item.get("type"), str):
        item_type = item["type"].strip() or None
    eligible_assertion_debug = is_stdlib_code_debug_item(item)

    adapted_criteria = [
        _build_adapted_criterion(
            raw_crit,
            rubric_id=rubric_id,
            index=idx,
            item_type=item_type,
            eligible_assertion_debug=eligible_assertion_debug,
        )
        for idx, raw_crit in enumerate(raw_criteria, start=1)
    ]
    total_points = round(sum(float(c["points"]) for c in adapted_criteria), 6)

    adapted: dict[str, Any] = {
        "rubric_id": rubric_id,
        "total_points": total_points,
        "criteria": adapted_criteria,
    }
    if item_type in _ADAPTED_QUESTION_TYPES:
        adapted["question_type"] = item_type
    elif item_type == "mcq":
        adapted["general_guidelines"] = _MCQ_GENERAL_GUIDELINES

    if isinstance(item, dict):
        topic_ids = item.get("topic_ids")
        if (
            isinstance(topic_ids, list)
            and topic_ids
            and all(isinstance(t, str) and _TOPIC_ID_RE.fullmatch(t) for t in topic_ids)
            and len(set(topic_ids)) == len(topic_ids)
        ):
            adapted["topic_ids"] = list(topic_ids)

    return adapted


class RubricRegistry:
    """Lookup registry for grading rubrics keyed by ``rubric_id``."""

    def __init__(self, rubrics: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.RLock()
        self._rubrics: dict[str, dict[str, Any]] = {}
        self._validated_ids: set[str] = set()
        if rubrics:
            for rid, rubric in rubrics.items():
                self._rubrics[rid] = copy.deepcopy(rubric)

    @classmethod
    def from_directory(cls, directory: Path) -> RubricRegistry:
        """Load all ``*.json`` rubric files from ``directory``."""
        loaded: dict[str, dict[str, Any]] = {}
        if directory.exists() and directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                data = json.loads(path.read_text(encoding="utf-8"))
                rid = data.get("rubric_id")
                if isinstance(rid, str) and rid:
                    if rid in loaded:
                        raise ValueError(f"Duplicate rubric_id '{rid}' in {path}.")
                    loaded[rid] = data
        return cls(loaded)

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        items: ItemRegistry | dict[str, dict[str, Any]] | None = None,
        *,
        validate: bool = True,
    ) -> RubricRegistry:
        """Load and adapt dataset JSONL rubrics into validated Grader rubrics."""
        items_by_rubric_id: dict[str, dict[str, Any]] = {}
        if isinstance(items, ItemRegistry):
            for item in items.all_items().values():
                rid = item.get("rubric_id")
                if isinstance(rid, str) and rid:
                    items_by_rubric_id[rid] = item
        elif isinstance(items, dict):
            for item in items.values():
                if isinstance(item, dict):
                    rid = item.get("rubric_id")
                    if isinstance(rid, str) and rid:
                        items_by_rubric_id[rid] = item

        loaded: dict[str, dict[str, Any]] = {}
        for lineno, raw_rubric in _iter_jsonl_objects(path):
            rid = _require_non_empty_str(raw_rubric, "id", context=f"{path}:{lineno}")
            if rid in loaded:
                raise ValueError(f"Duplicate rubric id '{rid}' in {path} at line {lineno}.")
            adapted = adapt_dataset_rubric(raw_rubric, item=items_by_rubric_id.get(rid))
            if validate:
                validate_rubric(adapted)
            loaded[rid] = adapted
        registry = cls(loaded)
        if validate:
            registry._validated_ids.update(loaded.keys())
        return registry

    def register(
        self,
        rubric: dict[str, Any],
        *,
        allow_overwrite: bool = True,
        validate: bool = False,
    ) -> None:
        rid = rubric.get("rubric_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError("Rubric must contain a non-empty 'rubric_id'.")
        rubric_copy = copy.deepcopy(rubric)
        if validate:
            validate_rubric(rubric_copy)
        with self._lock:
            if not allow_overwrite and rid in self._rubrics:
                raise ValueError(f"Duplicate rubric_id '{rid}'.")
            self._rubrics[rid] = rubric_copy
            if validate:
                self._validated_ids.add(rid)
            else:
                self._validated_ids.discard(rid)

    def merge_from(
        self,
        other: RubricRegistry,
        *,
        allow_overwrite: bool = False,
    ) -> None:
        """Atomically copy rubrics and verified validation status from ``other``."""
        if not isinstance(other, RubricRegistry):
            raise TypeError(f"Expected RubricRegistry instance, got {type(other).__name__}.")
        if other is self:
            return
        with other._lock:
            snapshot = {rid: copy.deepcopy(r) for rid, r in other._rubrics.items()}
            validated_snapshot = set(other._validated_ids)

        with self._lock:
            if not allow_overwrite:
                for rid in snapshot:
                    if rid in self._rubrics:
                        raise ValueError(f"Duplicate rubric_id '{rid}'.")
            for rid, rubric_copy in snapshot.items():
                self._rubrics[rid] = rubric_copy
                if rid in validated_snapshot:
                    self._validated_ids.add(rid)
                else:
                    self._validated_ids.discard(rid)

    def is_validated(self, rubric_id: str) -> bool:
        """Return True if ``rubric_id`` is registered and known to have passed validation."""
        with self._lock:
            return rubric_id in self._rubrics and rubric_id in self._validated_ids

    def get_with_validation_status(self, rubric_id: str) -> tuple[dict[str, Any] | None, bool]:
        """Atomically retrieve a rubric copy together with its validation status."""
        with self._lock:
            found = self._rubrics.get(rubric_id)
            if found is None:
                return None, False
            return copy.deepcopy(found), rubric_id in self._validated_ids

    def all_rubrics(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {rid: copy.deepcopy(r) for rid, r in self._rubrics.items()}

    def get(self, rubric_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = self._rubrics.get(rubric_id)
            return copy.deepcopy(found) if found is not None else None


class ItemRegistry:
    """Lookup registry for ``qa_item`` definitions keyed by ``item_id``."""

    def __init__(self, items: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, dict[str, Any]] = {}
        if items:
            for iid, item in items.items():
                self._items[iid] = copy.deepcopy(item)

    @classmethod
    def from_jsonl(cls, path: Path) -> ItemRegistry:
        """Load dataset ``qa_item`` records from a JSONL file."""
        loaded: dict[str, dict[str, Any]] = {}
        for lineno, row in _iter_jsonl_objects(path):
            ctx = f"{path}:{lineno}"
            iid = _require_non_empty_str(row, "id", context=ctx)
            _require_non_empty_str(row, "type", context=ctx)
            _require_non_empty_str(row, "question_md", context=ctx)
            _require_non_empty_str(row, "rubric_id", context=ctx)
            if iid in loaded:
                raise ValueError(f"Duplicate item id '{iid}' in {path} at line {lineno}.")
            loaded[iid] = row
        return cls(loaded)

    def register(
        self,
        item: dict[str, Any],
        *,
        allow_overwrite: bool = True,
    ) -> None:
        iid = item.get("id")
        if not isinstance(iid, str) or not iid:
            raise ValueError("Item must contain a non-empty 'id'.")
        with self._lock:
            if not allow_overwrite and iid in self._items:
                raise ValueError(f"Duplicate item id '{iid}'.")
            self._items[iid] = copy.deepcopy(item)

    def all_items(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {iid: copy.deepcopy(item) for iid, item in self._items.items()}

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = self._items.get(item_id)
            return copy.deepcopy(found) if found is not None else None
