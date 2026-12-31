"""Unit tests for contracts/schemas/rubric.json and services/grader/rubric_validator.py."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from rubric_validator import (  # noqa: E402
    RubricValidationError,
    load_rubric_schema,
    redact_hidden_tests,
    validate_rubric,
    validate_rubric_rules,
    validate_rubric_schema,
)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class TestRubricSchemaAndValidator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = load_rubric_schema()
        cls.ml_theory = _load_json(REPO_ROOT / "data" / "rubrics" / "example_ml_theory.json")
        cls.py_factorial = _load_json(REPO_ROOT / "data" / "rubrics" / "example_python_factorial.json")

    def test_valid_theoretical_example(self) -> None:
        result = validate_rubric(self.ml_theory, schema=self.schema)
        self.assertEqual(result["rubric_id"], "rubric_ml_bias_variance_01")

    def test_valid_programming_example(self) -> None:
        result = validate_rubric(self.py_factorial, schema=self.schema)
        self.assertEqual(result["rubric_id"], "rubric_py_factorial_01")

    def test_valid_stdin_stdout_interface(self) -> None:
        rubric = {
            "rubric_id": "rubric_cli_echo_01",
            "total_points": 5,
            "criteria": [
                {
                    "id": "c1_io",
                    "name": "Standard I/O",
                    "points": 5,
                    "evaluation_method": "unit_tests",
                    "expected_elements": ["Reads a line from stdin and prints uppercase."],
                    "code_tests": [
                        {
                            "test_id": "t_io_1",
                            "interface": "stdin_stdout",
                            "stdin": "nlp\n",
                            "expected_stdout": "NLP\n",
                            "points": 5,
                            "visibility": "public",
                        }
                    ],
                }
            ],
        }
        validate_rubric(rubric, schema=self.schema)

    def test_valid_assertion_script_evaluation_method(self) -> None:
        rubric = {
            "rubric_id": "rubric_code_debug_assertion_01",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": "c1_concept",
                    "name": "Identifies bug",
                    "criterion_type": "concept",
                    "points": 0.4,
                    "evaluation_method": "llm_semantic",
                    "expected_elements": ["Identifies off-by-one boundary condition."],
                },
                {
                    "id": "c2_tests",
                    "name": "Corrected code passes unit tests",
                    "criterion_type": "code_test",
                    "points": 0.6,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Fixes loop condition and passes hidden assertions."],
                },
            ],
        }
        validated = validate_rubric(rubric, schema=self.schema)
        self.assertEqual(validated["criteria"][1]["evaluation_method"], "assertion_script")

    def test_invalid_missing_required_properties(self) -> None:
        for key in ("rubric_id", "total_points", "criteria"):
            broken = copy.deepcopy(self.ml_theory)
            del broken[key]
            errors = validate_rubric_schema(broken, schema=self.schema)
            self.assertTrue(errors, f"Expected schema error when '{key}' is missing")

        broken_crit = copy.deepcopy(self.ml_theory)
        del broken_crit["criteria"][0]["expected_elements"]
        errors = validate_rubric_schema(broken_crit, schema=self.schema)
        self.assertTrue(errors)

    def test_invalid_negative_points(self) -> None:
        broken_total = copy.deepcopy(self.ml_theory)
        broken_total["total_points"] = -10
        self.assertTrue(validate_rubric_schema(broken_total, schema=self.schema))

        broken_crit = copy.deepcopy(self.ml_theory)
        broken_crit["criteria"][0]["points"] = -2
        self.assertTrue(validate_rubric_schema(broken_crit, schema=self.schema))

        broken_test = copy.deepcopy(self.py_factorial)
        broken_test["criteria"][0]["code_tests"][0]["points"] = -1
        self.assertTrue(validate_rubric_schema(broken_test, schema=self.schema))

    def test_invalid_evaluation_method(self) -> None:
        broken = copy.deepcopy(self.ml_theory)
        broken["criteria"][0]["evaluation_method"] = "magic_judge"
        errors = validate_rubric_schema(broken, schema=self.schema)
        self.assertTrue(errors)

    def test_invalid_data_types(self) -> None:
        broken_points = copy.deepcopy(self.ml_theory)
        broken_points["total_points"] = "10"
        self.assertTrue(validate_rubric_schema(broken_points, schema=self.schema))

        broken_elements = copy.deepcopy(self.ml_theory)
        broken_elements["criteria"][0]["expected_elements"] = "Bias and variance"
        self.assertTrue(validate_rubric_schema(broken_elements, schema=self.schema))

        broken_edge = copy.deepcopy(self.py_factorial)
        broken_edge["criteria"][0]["code_tests"][0]["is_edge_case"] = "yes"
        self.assertTrue(validate_rubric_schema(broken_edge, schema=self.schema))

    def test_invalid_unexpected_property(self) -> None:
        broken = copy.deepcopy(self.ml_theory)
        broken["unexpected_field"] = 123
        self.assertTrue(validate_rubric_schema(broken, schema=self.schema))

    def test_invalid_code_test_structures(self) -> None:
        # unit_tests criterion without code_tests
        missing_tests = copy.deepcopy(self.py_factorial)
        del missing_tests["criteria"][0]["code_tests"]
        self.assertTrue(validate_rubric_schema(missing_tests, schema=self.schema))

        # function interface missing function_name
        missing_fn = copy.deepcopy(self.py_factorial)
        del missing_fn["criteria"][0]["code_tests"][0]["function_name"]
        self.assertTrue(validate_rubric_schema(missing_fn, schema=self.schema))

        # function interface missing both expected_output and expected_exception
        missing_expected = copy.deepcopy(self.py_factorial)
        del missing_expected["criteria"][0]["code_tests"][0]["expected_output"]
        self.assertTrue(validate_rubric_schema(missing_expected, schema=self.schema))

        # stdin_stdout interface missing expected_stdout
        bad_stdin = {
            "rubric_id": "rubric_bad_io",
            "total_points": 5,
            "criteria": [
                {
                    "id": "c1",
                    "name": "I/O",
                    "points": 5,
                    "evaluation_method": "unit_tests",
                    "expected_elements": ["Reads stdin"],
                    "code_tests": [
                        {
                            "test_id": "t1",
                            "interface": "stdin_stdout",
                            "stdin": "abc",
                            "points": 5,
                            "visibility": "public",
                        }
                    ],
                }
            ],
        }
        self.assertTrue(validate_rubric_schema(bad_stdin, schema=self.schema))

    def test_business_rule_points_sum_mismatch(self) -> None:
        bad = copy.deepcopy(self.ml_theory)
        bad["total_points"] = 15
        self.assertEqual(validate_rubric_schema(bad, schema=self.schema), [])
        self.assertTrue(validate_rubric_rules(bad))
        with self.assertRaises(RubricValidationError):
            validate_rubric(bad, schema=self.schema)

    def test_business_rule_test_points_exceed_criterion(self) -> None:
        bad = copy.deepcopy(self.py_factorial)
        bad["criteria"][0]["code_tests"][0]["points"] = 5
        self.assertEqual(validate_rubric_schema(bad, schema=self.schema), [])
        self.assertTrue(validate_rubric_rules(bad))

    def test_business_rule_duplicate_ids(self) -> None:
        dup_crit = copy.deepcopy(self.ml_theory)
        dup_crit["criteria"][1]["id"] = dup_crit["criteria"][0]["id"]
        self.assertTrue(validate_rubric_rules(dup_crit))

        dup_test = copy.deepcopy(self.py_factorial)
        dup_test["criteria"][1]["code_tests"][0]["test_id"] = dup_test["criteria"][0]["code_tests"][0]["test_id"]
        self.assertTrue(validate_rubric_rules(dup_test))

    def test_business_rule_level_and_partial_credit_exceed_criterion(self) -> None:
        bad_level = copy.deepcopy(self.ml_theory)
        bad_level["criteria"][0]["performance_levels"][0]["points"] = 99
        self.assertTrue(validate_rubric_rules(bad_level))

        bad_partial = copy.deepcopy(self.ml_theory)
        bad_partial["criteria"][0]["partial_credit_rules"][0]["points"] = 99
        self.assertTrue(validate_rubric_rules(bad_partial))

    def test_redact_hidden_tests(self) -> None:
        redacted = redact_hidden_tests(self.py_factorial)
        c1_tests = redacted["criteria"][0]["code_tests"]
        c2_tests = redacted["criteria"][1]["code_tests"]
        self.assertTrue(all(t["visibility"] == "public" for t in c1_tests))
        self.assertTrue(all(t["visibility"] == "public" for t in c2_tests))
        self.assertEqual(len(c1_tests), 2)
        self.assertEqual(len(c2_tests), 2)
        # Original must remain untouched
        self.assertEqual(len(self.py_factorial["criteria"][0]["code_tests"]), 3)

    def test_cached_schema_is_protected_against_external_mutation(self) -> None:
        schema_a = load_rubric_schema()
        schema_a["required"] = ["nonexistent_required_field"]
        schema_a["properties"] = {}

        schema_b = load_rubric_schema()
        self.assertIn("rubric_id", schema_b["required"])
        self.assertNotIn("nonexistent_required_field", schema_b["required"])
        # Default cached validator must remain unaffected by mutation of schema_a
        self.assertEqual(validate_rubric_schema(self.ml_theory), [])

    def test_registry_validated_flag_overwrite_and_orchestrator_skip_safety(self) -> None:
        from unittest.mock import patch

        from grading_service import GradingOrchestrator
        from models import GradeRequestModel, UnprocessableEntityError
        from submission_repository import InMemorySubmissionRepository, ItemRegistry, RubricRegistry
        from theory_scorer import MockLLMClient, TheoryScorer

        rubric = copy.deepcopy(self.ml_theory)
        rid = rubric["rubric_id"]
        item = {
            "id": "qa_cache_01",
            "type": "theory",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Explain bias and variance.",
            "reference_answer_md": "Bias is underfitting; variance is overfitting.",
            "rubric_id": rid,
            "source": "E01",
        }

        reg = RubricRegistry()
        reg.register(rubric, validate=True)
        self.assertTrue(reg.is_validated(rid))

        # Validated registry rubric skips redundant validate_rubric() on hot path
        orch = GradingOrchestrator(
            rubric_registry=reg,
            item_registry=ItemRegistry({item["id"]: item}),
            submission_repository=InMemorySubmissionRepository(),
            theory_scorer=TheoryScorer(MockLLMClient([])),
        )
        req = GradeRequestModel(student_id="s1", item_id=item["id"], answer_text="   ")
        with patch("grading_service.validate_rubric", side_effect=AssertionError("should not re-validate")):
            resp = orch.grade(req)
        self.assertEqual(resp.score, 0.0)

        # Registering an invalid rubric with validate=True is rejected immediately (cannot bypass validation)
        broken = copy.deepcopy(rubric)
        broken["total_points"] = 999
        with self.assertRaises(RubricValidationError):
            reg.register(broken, allow_overwrite=True, validate=True)
        # Prior valid entry remains intact and validated after failed register(validate=True)
        self.assertTrue(reg.is_validated(rid))

        # Unvalidated overwrite clears validated status and forces full validation
        reg.register(broken, allow_overwrite=True, validate=False)
        self.assertFalse(reg.is_validated(rid))
        with self.assertRaises(UnprocessableEntityError):
            orch.grade(req)

        # Valid transfer via merge_from preserves validated status; unvalidated transfer stays unvalidated
        src_valid = RubricRegistry()
        src_valid.register(rubric, validate=True)
        dst = RubricRegistry()
        dst.merge_from(src_valid, allow_overwrite=False)
        self.assertTrue(dst.is_validated(rid))

        src_unvalidated = RubricRegistry({rid: broken})
        self.assertFalse(src_unvalidated.is_validated(rid))
        dst.merge_from(src_unvalidated, allow_overwrite=True)
        self.assertFalse(dst.is_validated(rid))

        # External inline rubric always undergoes full validation
        inline_req = GradeRequestModel(
            student_id="s2",
            item_id="unregistered_item_1",
            rubric=broken,
            answer_text="   ",
        )
        with self.assertRaises(UnprocessableEntityError):
            orch.grade(inline_req)

    def test_orchestrator_uses_atomic_get_with_validation_status_preventing_toctou(self) -> None:
        from grading_service import GradingOrchestrator
        from models import GradeRequestModel, UnprocessableEntityError
        from submission_repository import InMemorySubmissionRepository, ItemRegistry, RubricRegistry
        from theory_scorer import MockLLMClient, TheoryScorer

        valid_rubric = copy.deepcopy(self.ml_theory)
        rid = valid_rubric["rubric_id"]
        broken_rubric = copy.deepcopy(self.ml_theory)
        broken_rubric["total_points"] = 999
        item = {
            "id": "qa_toctou_01",
            "type": "theory",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Explain bias and variance.",
            "reference_answer_md": "Bias is underfitting; variance is overfitting.",
            "rubric_id": rid,
            "source": "E01",
        }

        class _RacingRegistry(RubricRegistry):
            """Simulates a concurrent validated overwrite right after an unvalidated read."""

            def get(self, rubric_id: str) -> dict[str, object] | None:
                res = super().get(rubric_id)
                # If orchestrator had called get() then is_validated(), this would trick it
                self.register(valid_rubric, allow_overwrite=True, validate=True)
                return res

        reg = _RacingRegistry({rid: broken_rubric})
        orch = GradingOrchestrator(
            rubric_registry=reg,
            item_registry=ItemRegistry({item["id"]: item}),
            submission_repository=InMemorySubmissionRepository(),
            theory_scorer=TheoryScorer(MockLLMClient([])),
        )
        req = GradeRequestModel(student_id="s_race", item_id=item["id"], answer_text="   ")
        # Atomic get_with_validation_status() returns (broken_rubric, False) -> validation catches it
        with self.assertRaises(UnprocessableEntityError):
            orch.grade(req)


if __name__ == "__main__":
    unittest.main(verbosity=2)
