import importlib
import os

import pytest
from fastapi.testclient import TestClient

from tests.contract import response_validator

CASES = [
    ("get", "/health", None),
    ("post", "/v1/chat", {"message": "What is attention?", "task": "explain"}),
    ("post", "/v1/retrieve", {"query": "attention", "k": 3}),
    ("post", "/v1/exercises", {"topic": "T05", "difficulty": 2, "type": "code", "n": 2}),
    ("post", "/v1/grade", {"student_id": "s1", "item_id": "MOCK-001", "answer_text": "..."}),
    ("post", "/v1/verify", {"content": "x = eval(input())", "kind": "code"}),
    ("post", "/v1/answer-guard", {"question": "What is attention?", "answer": "Scaled dot-product attention."}),
    ("get", "/v1/stats", None),
]


def make_client(service: str) -> TestClient:
    os.environ["SERVICE"] = service
    import services.mock.app as mod

    return TestClient(importlib.reload(mod).app)


@pytest.fixture(scope="module")
def client():
    return make_client("all")


@pytest.mark.parametrize("method,path,body", CASES, ids=[c[1] for c in CASES])
def test_mock_responses_match_contract(client, method, path, body):
    r = client.request(method.upper(), path, json=body)
    assert r.status_code == 200, r.text
    assert response_validator(path, method, r.json()) == []


def test_verify_flags_banned_code(client):
    out = client.post("/v1/verify", json={"content": "import os\nos.system('rm -rf /')", "kind": "code"}).json()
    assert out["ok"] is False and out["issues"][0]["line"] == 2


def test_missing_required_field_is_422(client):
    assert client.post("/v1/chat", json={}).status_code == 422


def test_grader_mock_errors_use_structured_error_format(client):
    r_grade = client.post("/v1/grade", json={})
    assert r_grade.status_code == 400
    assert r_grade.json()["error"]["code"] == "bad_request"
    r_guard = client.post("/v1/answer-guard", json={})
    assert r_guard.status_code == 400
    assert r_guard.json()["error"]["code"] == "bad_request"


@pytest.mark.parametrize(
    "service,present,absent",
    [
        ("rag", "/v1/retrieve", "/v1/grade"),
        ("moe", "/v1/exercises", "/v1/retrieve"),
        ("grader", "/v1/grade", "/v1/chat"),
    ],
)
def test_roles_mount_only_their_endpoints(service, present, absent):
    c = make_client(service)
    paths = {r.path for r in c.app.routes}
    assert present in paths and absent not in paths


def test_validator_catches_bad_responses():
    assert response_validator("/v1/chat", "post", {"answer_md": "x"}) != []  # task missing
    assert response_validator("/v1/retrieve", "post", {"chunks": [{"id": "c"}]}) != []  # chunk.json fields
    assert response_validator("/v1/stats", "get", {"total_submissions": 1}) != []
    assert response_validator("/v1/stats", "get", {"n_submissions": 1}) != []
