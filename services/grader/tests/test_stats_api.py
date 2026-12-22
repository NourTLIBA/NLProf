"""Tests for GET /v1/stats endpoint, repository aggregation, thread safety, privacy, and OpenAPI consistency."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (
    GraderDependencies,
    build_dependencies,
    create_http_server,
    handle_grade_payload,
    handle_stats_request,
)
from plagiarism_detector import SubmissionKind
from submission_repository import (
    InMemorySubmissionRepository,
    StoredSubmission,
    make_stored_submission,
)

OPENAPI_PATH = REPO_ROOT / "contracts" / "openapi.yaml"

_EXACT_MATCH_RUBRIC: dict[str, Any] = {
    "rubric_id": "rub_stats_exact",
    "total_points": 5.0,
    "question_type": "theory",
    "criteria": [
        {
            "id": "c1",
            "name": "Exact answer",
            "points": 5.0,
            "evaluation_method": "exact_match",
            "expected_elements": ["tokenization"],
        }
    ],
}

_EXACT_MATCH_ITEM: dict[str, Any] = {
    "id": "qa_stats_text_1",
    "type": "theory",
    "question_md": "What is the process of splitting text into tokens?",
    "reference_answer_md": "CONFIDENTIAL_REFERENCE_ANSWER_TOKENIZATION_XYZ",
    "rubric_id": "rub_stats_exact",
}

_MIXED_EXACT_RUBRIC: dict[str, Any] = {
    "rubric_id": "rub_stats_mixed",
    "total_points": 5.0,
    "question_type": "mixed",
    "criteria": [
        {
            "id": "c1",
            "name": "Exact keyword",
            "points": 5.0,
            "evaluation_method": "exact_match",
            "expected_elements": ["ok"],
        }
    ],
}

_MIXED_EXACT_ITEM: dict[str, Any] = {
    "id": "qa_stats_mixed_1",
    "type": "code_output",
    "question_md": "Provide code and text explanation.",
    "reference_answer_md": "CONFIDENTIAL_REFERENCE_MIXED_SECRET_999",
    "rubric_id": "rub_stats_mixed",
}


def _load_openapi_spec() -> dict[str, Any]:
    return yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))


def _make_deps(
    submission_repository: Any = None,
) -> GraderDependencies:
    return build_dependencies(
        rubrics_dir=None,
        items={
            _EXACT_MATCH_ITEM["id"]: _EXACT_MATCH_ITEM,
            _MIXED_EXACT_ITEM["id"]: _MIXED_EXACT_ITEM,
        },
        rubrics={
            _EXACT_MATCH_RUBRIC["rubric_id"]: _EXACT_MATCH_RUBRIC,
            _MIXED_EXACT_RUBRIC["rubric_id"]: _MIXED_EXACT_RUBRIC,
        },
        submission_repository=submission_repository,
    )


class TestStatsAggregationInProcess(unittest.TestCase):
    """Unit and in-process tests for GET /v1/stats aggregation and error handling."""

    def setUp(self) -> None:
        self.spec = _load_openapi_spec()
        self.stats_validator = Draft202012Validator(
            self.spec["components"]["schemas"]["StatsResponse"]
        )
        self.error_validator = Draft202012Validator(
            self.spec["components"]["schemas"]["ErrorResponse"]
        )

    def _assert_valid_stats(self, body: dict[str, Any]) -> None:
        errors = list(self.stats_validator.iter_errors(body))
        self.assertEqual(errors, [], f"StatsResponse schema mismatch: {errors}")

    def _assert_valid_error(self, body: dict[str, Any]) -> None:
        errors = list(self.error_validator.iter_errors(body))
        self.assertEqual(errors, [], f"ErrorResponse schema mismatch: {errors}")

    def test_empty_repository_returns_zero_aggregates(self) -> None:
        deps = _make_deps()
        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        self._assert_valid_stats(body)
        self.assertEqual(
            body,
            {
                "total_submissions": 0,
                "by_modality": {"code": 0, "text": 0},
                "unique_students": 0,
                "unique_scopes": 0,
                "latest_submission_at": None,
                "persistence": "in_memory",
            },
        )

    def test_single_submission_via_grade_endpoint(self) -> None:
        deps = _make_deps()
        grade_payload = json.dumps(
            {
                "student_id": "stu_alice_secret",
                "item_id": _EXACT_MATCH_ITEM["id"],
                "answer_text": "tokenization",
            }
        ).encode("utf-8")
        g_status, _ = handle_grade_payload(grade_payload, deps)
        self.assertEqual(g_status, 200)

        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        self._assert_valid_stats(body)
        self.assertEqual(body["total_submissions"], 1)
        self.assertEqual(body["by_modality"], {"code": 0, "text": 1})
        self.assertEqual(body["unique_students"], 1)
        self.assertEqual(body["unique_scopes"], 1)
        self.assertIsInstance(body["latest_submission_at"], str)
        self.assertEqual(body["persistence"], "in_memory")

    def test_multiple_submissions_modalities_and_deduplication(self) -> None:
        deps = _make_deps()

        # Student 1 submits text for scope 1.
        s1, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_1",
                    "item_id": _EXACT_MATCH_ITEM["id"],
                    "answer_text": "tokenization",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s1, 200)

        # Student 1 resubmits text for scope 1 -> deduplicated in place.
        s1_retry, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_1",
                    "item_id": _EXACT_MATCH_ITEM["id"],
                    "answer_text": "tokenization",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s1_retry, 200)

        # Student 2 submits both code and text for scope 2 -> 2 modality records.
        s2, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_2",
                    "item_id": _MIXED_EXACT_ITEM["id"],
                    "answer_text": "ok",
                    "answer_code": "print('ok')",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s2, 200)

        # Student 3 submits code only for scope 2 via repository directly.
        deps.submission_repository.save(
            make_stored_submission(
                student_id="stu_3",
                scope_id=_MIXED_EXACT_ITEM["id"],
                kind=SubmissionKind.CODE,
                content="x = 42",
            )
        )

        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        self._assert_valid_stats(body)
        self.assertEqual(body["total_submissions"], 4)
        self.assertEqual(body["by_modality"], {"code": 2, "text": 2})
        self.assertEqual(body["unique_students"], 3)
        self.assertEqual(body["unique_scopes"], 2)
        self.assertIsNotNone(body["latest_submission_at"])

    def test_latest_submission_at_uses_chronological_order(self) -> None:
        repo = InMemorySubmissionRepository()
        repo.save(
            StoredSubmission(
                student_id="stu_old",
                scope_id="scope_1",
                kind=SubmissionKind.TEXT,
                content="older",
                submission_id="sub_1",
                created_at="2026-01-01T10:00:00+00:00",
            )
        )
        repo.save(
            StoredSubmission(
                student_id="stu_newest",
                scope_id="scope_1",
                kind=SubmissionKind.CODE,
                content="newest",
                submission_id="sub_2",
                created_at="2026-01-01T12:30:00+00:00",
            )
        )
        repo.save(
            StoredSubmission(
                student_id="stu_mid",
                scope_id="scope_2",
                kind=SubmissionKind.TEXT,
                content="middle",
                submission_id="sub_3",
                created_at="2026-01-01T11:00:00+00:00",
            )
        )

        deps = _make_deps(submission_repository=repo)
        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        self._assert_valid_stats(body)
        self.assertEqual(body["latest_submission_at"], "2026-01-01T12:30:00+00:00")

    def test_unparseable_timestamp_falls_back_to_null(self) -> None:
        repo = InMemorySubmissionRepository()
        repo.save(
            StoredSubmission(
                student_id="stu_1",
                scope_id="scope_1",
                kind=SubmissionKind.TEXT,
                content="answer",
                submission_id="sub_1",
                created_at="not-a-timestamp",
            )
        )
        deps = _make_deps(submission_repository=repo)
        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        self._assert_valid_stats(body)
        self.assertEqual(body["total_submissions"], 1)
        self.assertIsNone(body["latest_submission_at"])

    def test_no_leakage_of_private_submission_content(self) -> None:
        deps = _make_deps()
        secret_student = "PRIVATE_STUDENT_ID_88421"
        secret_text = "PRIVATE_STUDENT_ESSAY_TEXT_99310"
        secret_code = "def private_solution_77412(): return 1"

        s_status, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": secret_student,
                    "item_id": _MIXED_EXACT_ITEM["id"],
                    "answer_text": secret_text,
                    "answer_code": secret_code,
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(s_status, 200)

        status, body = handle_stats_request(deps)
        self.assertEqual(status, 200)
        serialized = json.dumps(body, ensure_ascii=False)
        for forbidden in (
            secret_student,
            secret_text,
            secret_code,
            _MIXED_EXACT_ITEM["id"],
            _MIXED_EXACT_ITEM["reference_answer_md"],
            "sub_",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_unsupported_repository_returns_503(self) -> None:
        class MinimalRepo:
            def save(self, submission: StoredSubmission) -> StoredSubmission:
                return submission

            def list_by_scope(
                self, scope_id: str, kind: SubmissionKind
            ) -> list[StoredSubmission]:
                return []

        deps = _make_deps(submission_repository=MinimalRepo())
        status, body = handle_stats_request(deps)
        self.assertEqual(status, 503)
        self._assert_valid_error(body)
        self.assertEqual(body["error"]["code"], "provider_unavailable")

    def test_repository_exception_returns_sanitized_500(self) -> None:
        class ExplodingRepo(InMemorySubmissionRepository):
            def get_stats(self) -> Any:
                raise RuntimeError("SECRET_DB_DSN=postgres://admin:pw@internal/db")

        deps = _make_deps(submission_repository=ExplodingRepo())
        with self.assertLogs("app", level="ERROR"):
            status, body = handle_stats_request(deps)
        self.assertEqual(status, 500)
        self._assert_valid_error(body)
        self.assertEqual(body["error"]["code"], "internal_error")
        serialized = json.dumps(body)
        self.assertNotIn("SECRET_DB_DSN", serialized)
        self.assertNotIn("postgres://", serialized)

    def test_concurrent_writes_and_stats_reads_preserve_invariants(self) -> None:
        repo = InMemorySubmissionRepository()
        deps = _make_deps(submission_repository=repo)
        errors: list[BaseException] = []
        stop_event = threading.Event()

        def _writer(worker_id: int) -> None:
            try:
                for idx in range(50):
                    kind = SubmissionKind.CODE if idx % 2 == 0 else SubmissionKind.TEXT
                    repo.save(
                        make_stored_submission(
                            student_id=f"stu_{worker_id}_{idx % 10}",
                            scope_id=f"scope_{idx % 5}",
                            kind=kind,
                            content=f"content_{worker_id}_{idx}",
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def _reader() -> None:
            try:
                while not stop_event.is_set():
                    status, body = handle_stats_request(deps)
                    self.assertEqual(status, 200)
                    total = body["total_submissions"]
                    by_mod = body["by_modality"]
                    self.assertEqual(by_mod["code"] + by_mod["text"], total)
                    self.assertLessEqual(body["unique_students"], total)
                    self.assertLessEqual(body["unique_scopes"], total)
                    if total == 0:
                        self.assertIsNone(body["latest_submission_at"])
                    else:
                        self.assertIsInstance(body["latest_submission_at"], str)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        readers = [threading.Thread(target=_reader) for _ in range(3)]
        writers = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]

        for t in readers:
            t.start()
        for t in writers:
            t.start()
        for t in writers:
            t.join(timeout=10)
        stop_event.set()
        for t in readers:
            t.join(timeout=10)

        self.assertEqual(errors, [])

        final_status, final_body = handle_stats_request(deps)
        self.assertEqual(final_status, 200)
        self._assert_valid_stats(final_body)
        # 4 writers * 10 unique students each = 40 unique students;
        # each student writes to 5 scopes with a single fixed kind (idx%2 aligns with idx%10 parity).
        self.assertEqual(final_body["unique_students"], 40)
        self.assertEqual(final_body["unique_scopes"], 5)
        self.assertEqual(
            final_body["by_modality"]["code"] + final_body["by_modality"]["text"],
            final_body["total_submissions"],
        )


class TestStatsHTTPTransport(unittest.TestCase):
    """End-to-end HTTP transport tests for GET /v1/stats."""

    def setUp(self) -> None:
        self.spec = _load_openapi_spec()
        self.stats_validator = Draft202012Validator(
            self.spec["components"]["schemas"]["StatsResponse"]
        )
        self.error_validator = Draft202012Validator(
            self.spec["components"]["schemas"]["ErrorResponse"]
        )

    def _start_server(self, deps: GraderDependencies) -> tuple[Any, threading.Thread, int]:
        try:
            server = create_http_server(deps, host="127.0.0.1", port=0)
        except PermissionError as exc:
            self.skipTest(f"Local TCP socket bind blocked by environment: {exc}")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, port

    def test_http_get_stats_and_error_semantics(self) -> None:
        deps = _make_deps()
        server, thread, port = self._start_server(deps)
        try:
            # 1. Empty GET /v1/stats -> 200 with UTF-8 JSON.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/v1/stats")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(
                    resp.getheader("Content-Type"),
                    "application/json; charset=utf-8",
                )
                self.assertEqual(list(self.stats_validator.iter_errors(body)), [])
                self.assertEqual(body["total_submissions"], 0)

                # 2. POST /v1/grade updates stats visible via GET /v1/stats.
                grade_bytes = json.dumps(
                    {
                        "student_id": "stu_http_1",
                        "item_id": _EXACT_MATCH_ITEM["id"],
                        "answer_text": "tokenization",
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/grade",
                    body=grade_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(grade_bytes)),
                    },
                )
                g_resp = conn.getresponse()
                g_resp.read()
                self.assertEqual(g_resp.status, 200)

                conn.request("GET", "/v1/stats?ignored=1")
                resp2 = conn.getresponse()
                body2 = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(resp2.status, 200)
                self.assertEqual(list(self.stats_validator.iter_errors(body2)), [])
                self.assertEqual(body2["total_submissions"], 1)
                self.assertEqual(body2["by_modality"], {"code": 0, "text": 1})
                self.assertEqual(body2["unique_students"], 1)
                self.assertEqual(body2["unique_scopes"], 1)

                # 3. Unsupported methods return 405 with Allow: GET.
                conn.request("POST", "/v1/stats", body=b"{}", headers={"Content-Length": "2"})
                resp_405 = conn.getresponse()
                body_405 = json.loads(resp_405.read().decode("utf-8"))
                self.assertEqual(resp_405.status, 405)
                self.assertEqual(resp_405.getheader("Allow"), "GET")
                self.assertEqual(list(self.error_validator.iter_errors(body_405)), [])
            finally:
                conn.close()

            # 4. HEAD /v1/stats returns 405 with Allow: GET and empty body.
            conn_head = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn_head.request("HEAD", "/v1/stats")
                resp_head = conn_head.getresponse()
                raw_head = resp_head.read()
                self.assertEqual(resp_head.status, 405)
                self.assertEqual(resp_head.getheader("Allow"), "GET")
                self.assertEqual(raw_head, b"")
            finally:
                conn_head.close()

            # 5. GET /v1/stats with Content-Length returns 400 and Connection: close.
            conn_bad = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn_bad.request("GET", "/v1/stats", headers={"Content-Length": "0"})
                resp_400 = conn_bad.getresponse()
                body_400 = json.loads(resp_400.read().decode("utf-8"))
                self.assertEqual(resp_400.status, 400)
                self.assertEqual(resp_400.getheader("Connection"), "close")
                self.assertEqual(list(self.error_validator.iter_errors(body_400)), [])
            finally:
                conn_bad.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_openapi_stats_contract_completeness(self) -> None:
        paths = self.spec["paths"]
        self.assertIn("/v1/stats", paths)
        stats_path = paths["/v1/stats"]
        self.assertEqual(set(stats_path.keys()), {"get"})
        get_op = stats_path["get"]
        self.assertIn("(services/grader)", get_op["summary"])
        responses = get_op["responses"]
        for expected_code in ("200", "400", "405", "500", "503"):
            self.assertIn(expected_code, responses)


if __name__ == "__main__":
    unittest.main(verbosity=2)
