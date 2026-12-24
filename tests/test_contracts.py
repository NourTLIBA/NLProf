import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from tests.contract import CONTRACTS, openapi, request_validator, schema_file_validator


def test_openapi_is_v1_and_lists_all_endpoints():
    spec = openapi()
    assert spec["openapi"].startswith("3.1")
    assert spec["info"]["version"].startswith("1.")
    assert set(spec["paths"]) == {
        "/health",
        "/v1/chat",
        "/v1/retrieve",
        "/v1/exercises",
        "/v1/grade",
        "/v1/verify",
        "/v1/answer-guard",
        "/v1/stats",
    }


@pytest.mark.parametrize("path", sorted((CONTRACTS / "schemas").glob("*.json")), ids=lambda p: p.name)
def test_json_schemas_are_valid(path: Path):
    Draft202012Validator.check_schema(json.loads(path.read_text()))


def test_components_are_valid_schemas():
    for name, schema in openapi()["components"]["schemas"].items():
        Draft202012Validator.check_schema(schema), name


def test_every_operation_has_a_200_json_schema():
    for path, ops in openapi()["paths"].items():
        for method, op in ops.items():
            assert "application/json" in op["responses"]["200"]["content"], (path, method)


def test_request_examples():
    assert request_validator("/v1/chat", "post", {"message": "hi", "task": "explain"}) == []
    assert request_validator("/v1/chat", "post", {"task": "explain"}) != []
    assert request_validator("/v1/exercises", "post", {"topic": "T05", "difficulty": 4, "type": "code"}) != []


def test_qa_item_schema_rejects_bad_topic():
    good = {
        "id": "x",
        "type": "theory",
        "topic_ids": ["T05"],
        "difficulty": 1,
        "question_md": "q",
        "reference_answer_md": "a",
        "rubric_id": "r",
        "source": "E05",
    }
    assert schema_file_validator("qa_item", good) == []
    assert schema_file_validator("qa_item", {**good, "topic_ids": ["attention"]}) != []
