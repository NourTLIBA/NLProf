"""Schema and business-rule validation utilities for NLProf grading rubrics."""

from __future__ import annotations

import copy
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "contracts" / "schemas" / "rubric.json"
_FLOAT_TOL = 1e-6


class RubricValidationError(ValueError):
    """Raised when a rubric fails JSON Schema or business-rule validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@lru_cache(maxsize=1)
def _load_default_rubric_schema() -> dict[str, Any]:
    """Load and cache the canonical rubric JSON Schema from disk (internal use only)."""
    with DEFAULT_SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _get_default_rubric_validator() -> Draft202012Validator:
    """Build and cache the Draft 2020-12 validator for the canonical rubric schema."""
    return Draft202012Validator(_load_default_rubric_schema())


def load_rubric_schema(schema_path: Path | None = None) -> dict[str, Any]:
    """Load the rubric JSON Schema from disk.

    Returns a deep copy of the cached schema when ``schema_path`` is omitted so
    callers cannot mutate cached validator state.
    """
    if schema_path is None:
        return copy.deepcopy(_load_default_rubric_schema())
    with schema_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_rubric_schema(rubric: dict[str, Any], schema: dict[str, Any] | None = None) -> list[str]:
    """Return a list of JSON Schema validation error messages (empty if valid)."""
    validator = _get_default_rubric_validator() if schema is None else Draft202012Validator(schema)
    return [
        f"{err.json_path}: {err.message}" for err in sorted(validator.iter_errors(rubric), key=lambda e: e.json_path)
    ]


def _find_non_finite_number_errors(value: Any, path: str = "$") -> list[str]:
    """Return validation errors for any NaN or +/-Infinity float in ``value``."""
    if isinstance(value, bool):
        return []
    if isinstance(value, float):
        if not math.isfinite(value):
            return [f"{path}: numeric value must be finite (got {value})."]
        return []
    errors: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_find_non_finite_number_errors(item, f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            errors.extend(_find_non_finite_number_errors(item, f"{path}[{idx}]"))
    return errors


def validate_rubric_rules(rubric: dict[str, Any]) -> list[str]:
    """Validate application-level invariants that JSON Schema cannot express."""
    non_finite_errors = _find_non_finite_number_errors(rubric)
    if non_finite_errors:
        return non_finite_errors

    errors: list[str] = []
    criteria = rubric.get("criteria", [])
    total_points = rubric.get("total_points")

    if isinstance(total_points, (int, float)) and criteria:
        criteria_sum = sum(c["points"] for c in criteria if isinstance(c.get("points"), (int, float)))
        if not math.isclose(criteria_sum, total_points, rel_tol=1e-9, abs_tol=_FLOAT_TOL):
            errors.append(f"Sum of criterion points ({criteria_sum}) must equal total_points ({total_points}).")

    seen_criterion_ids: set[str] = set()
    seen_test_ids: set[str] = set()

    for criterion in criteria:
        cid = criterion.get("id")
        if cid in seen_criterion_ids:
            errors.append(f"Duplicate criterion id: '{cid}'.")
        elif cid is not None:
            seen_criterion_ids.add(cid)

        c_points = criterion.get("points", 0)

        for level in criterion.get("performance_levels", []):
            if level.get("points", 0) > c_points + _FLOAT_TOL:
                errors.append(
                    f"Criterion '{cid}': performance level '{level.get('label')}' "
                    f"points ({level.get('points')}) exceed criterion points ({c_points})."
                )

        for rule in criterion.get("partial_credit_rules", []):
            if rule.get("points", 0) > c_points + _FLOAT_TOL:
                errors.append(
                    f"Criterion '{cid}': partial credit rule points ({rule.get('points')}) "
                    f"exceed criterion points ({c_points})."
                )

        code_tests = criterion.get("code_tests", [])
        if code_tests:
            test_sum = sum(t["points"] for t in code_tests if isinstance(t.get("points"), (int, float)))
            if test_sum > c_points + _FLOAT_TOL:
                errors.append(
                    f"Criterion '{cid}': sum of code_tests points ({test_sum}) exceeds criterion points ({c_points})."
                )

            for test in code_tests:
                tid = test.get("test_id")
                if tid in seen_test_ids:
                    errors.append(f"Duplicate test_id across rubric: '{tid}'.")
                elif tid is not None:
                    seen_test_ids.add(tid)

    return errors


def validate_rubric(rubric: dict[str, Any], schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate a rubric against both JSON Schema and business rules.

    Returns the rubric unchanged if valid; raises RubricValidationError otherwise.
    """
    schema_errors = validate_rubric_schema(rubric, schema=schema)
    if schema_errors:
        raise RubricValidationError(schema_errors)

    rule_errors = validate_rubric_rules(rubric)
    if rule_errors:
        raise RubricValidationError(rule_errors)

    return rubric


def redact_hidden_tests(rubric: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of the rubric with hidden code tests removed for student views."""
    sanitized = copy.deepcopy(rubric)
    for criterion in sanitized.get("criteria", []):
        if "code_tests" in criterion:
            criterion["code_tests"] = [t for t in criterion["code_tests"] if t.get("visibility") != "hidden"]
    return sanitized
