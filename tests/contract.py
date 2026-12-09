"""Helpers to validate JSON payloads against contracts/openapi.yaml v1.

Usable by every service's tests:

    from tests.contract import response_validator
    assert response_validator("/v1/chat", "post", payload) == []
"""

import json
from functools import lru_cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
BASE = "https://nlprof.local/contracts/"


@lru_cache
def openapi() -> dict:
    return yaml.safe_load((CONTRACTS / "openapi.yaml").read_text())


@lru_cache
def registry() -> Registry:
    resources = [(BASE + "openapi.yaml", Resource(openapi(), specification=DRAFT202012))]
    for p in sorted((CONTRACTS / "schemas").glob("*.json")):
        resources.append((BASE + f"schemas/{p.name}", Resource.from_contents(json.loads(p.read_text()))))
    return Registry().with_resources(resources)


def _validate(schema: dict, payload) -> list[str]:
    # Top-level "#/..." refs point into openapi.yaml; nested refs resolve inside it.
    def fix(node):
        if isinstance(node, dict):
            return {k: ("openapi.yaml" + v if k == "$ref" and v.startswith("#") else fix(v)) for k, v in node.items()}
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    wrapped = {"$id": BASE + "_check.json", "allOf": [fix(schema)]}
    v = Draft202012Validator(wrapped, registry=registry())
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in v.iter_errors(payload)]


def component(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def response_validator(path: str, method: str, payload) -> list[str]:
    op = openapi()["paths"][path][method.lower()]
    schema = op["responses"]["200"]["content"]["application/json"]["schema"]
    return _validate(schema, payload)


def request_validator(path: str, method: str, payload) -> list[str]:
    op = openapi()["paths"][path][method.lower()]
    schema = op["requestBody"]["content"]["application/json"]["schema"]
    return _validate(schema, payload)


def schema_file_validator(name: str, payload) -> list[str]:
    return _validate({"$ref": f"schemas/{name}.json"}, payload)
