"""Submission storage and item/rubric registries for the NLProf Grader API (Task 4.6).

Provides a thread-safe in-memory ``SubmissionRepository`` suitable for local
development and deterministic testing. Note: in-memory storage is ephemeral and
does NOT persist across process restarts; a database-backed implementation can
drop in via the ``SubmissionRepository`` protocol later.
"""

from __future__ import annotations

import copy
import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from plagiarism_detector import SubmissionKind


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

    def save(self, submission: StoredSubmission) -> StoredSubmission:
        with self._lock:
            key = (submission.scope_id, submission.kind, submission.student_id)
            self._entries[key] = submission
            return submission

    def list_by_scope(self, scope_id: str, kind: SubmissionKind) -> list[StoredSubmission]:
        with self._lock:
            return [
                sub
                for (s_id, s_kind, _), sub in self._entries.items()
                if s_id == scope_id and s_kind == kind
            ]

    def count(self) -> int:
        with self._lock:
            return len(self._entries)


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
        created_at=datetime.now(timezone.utc).isoformat(),
    )


class RubricRegistry:
    """Lookup registry for grading rubrics keyed by ``rubric_id``."""

    def __init__(self, rubrics: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.RLock()
        self._rubrics: dict[str, dict[str, Any]] = {}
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
                    loaded[rid] = data
        return cls(loaded)

    def register(self, rubric: dict[str, Any]) -> None:
        rid = rubric.get("rubric_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError("Rubric must contain a non-empty 'rubric_id'.")
        with self._lock:
            self._rubrics[rid] = copy.deepcopy(rubric)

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

    def register(self, item: dict[str, Any]) -> None:
        iid = item.get("id")
        if not isinstance(iid, str) or not iid:
            raise ValueError("Item must contain a non-empty 'id'.")
        with self._lock:
            self._items[iid] = copy.deepcopy(item)

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._lock:
            found = self._items.get(item_id)
            return copy.deepcopy(found) if found is not None else None
