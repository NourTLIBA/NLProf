"""Unit and real-dataset integration tests for Phase 1 dataset loading and adaptation."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (
    ENV_GRADER_HOST,
    ENV_GRADER_PORT,
    ENV_ITEMS_JSONL_PATH,
    ENV_RUBRICS_JSONL_PATH,
    build_dependencies,
    build_runtime_dependencies,
    handle_grade_payload,
)
from app import (
    main as app_main,
)
from rubric_validator import validate_rubric
from sandbox_runner import (
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)
from submission_repository import (
    ItemRegistry,
    RubricRegistry,
    adapt_dataset_rubric,
    is_stdlib_code_debug_item,
)
from theory_scorer import MockLLMClient

DATASET_QA_PATH = REPO_ROOT / "data" / "qa" / "dataset_v1.jsonl"
DATASET_RUBRICS_PATH = REPO_ROOT / "data" / "rubrics" / "rubrics_v1.jsonl"
TRAIN_QA_PATH = REPO_ROOT / "data" / "split_v1" / "train.jsonl"
TRAIN_RUBRICS_PATH = REPO_ROOT / "data" / "split_v1" / "train_rubrics.jsonl"
DEV_QA_PATH = REPO_ROOT / "data" / "split_v1" / "dev.jsonl"
DEV_RUBRICS_PATH = REPO_ROOT / "data" / "split_v1" / "dev_rubrics.jsonl"
TEST_QA_PATH = REPO_ROOT / "data" / "split_v1" / "test.jsonl"
TEST_RUBRICS_PATH = REPO_ROOT / "data" / "split_v1" / "test_rubrics.jsonl"
EXAMPLE_RUBRICS_DIR = REPO_ROOT / "data" / "rubrics"


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    lines = [
        row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_items() -> list[dict[str, Any]]:
    return [
        {
            "id": "QA_TH",
            "type": "theory",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "Explain subword tokenization.",
            "reference_answer_md": "UNIQUE_SECRET_THEORY_REF_991 splits rare words into frequent units.",
            "rubric_id": "RUB_TH",
            "source": "E01",
        },
        {
            "id": "QA_DER",
            "type": "derivation",
            "topic_ids": ["T02"],
            "difficulty": 2,
            "question_md": "Write regex and justify boundary anchor.",
            "reference_answer_md": "UNIQUE_SECRET_DERIV_REF_992 uses word boundaries.",
            "rubric_id": "RUB_DER",
            "source": "E02",
            "code": "import re\npat = r'\\bcat\\b'",
            "tests": "assert re.findall(pat, 'cat scatter') == ['cat']",
        },
        {
            "id": "QA_OUT",
            "type": "code_output",
            "topic_ids": ["T01"],
            "difficulty": 1,
            "question_md": "What does `print(len('nlp'))` output?",
            "reference_answer_md": "UNIQUE_SECRET_OUT_REF_993 prints 3.",
            "rubric_id": "RUB_OUT",
            "source": "B06",
            "code": "print(len('nlp'))",
        },
        {
            "id": "QA_DBG",
            "type": "code_debug",
            "topic_ids": ["T03"],
            "difficulty": 2,
            "question_md": "Fix the off-by-one bug in `ngram`.",
            "reference_answer_md": "UNIQUE_SECRET_DBG_REF_994 changes >= to >.",
            "rubric_id": "RUB_DBG",
            "source": "B06",
            "code": "def ngram(s, n):\n    return []",
            "tests": "assert ngram('ab', 2) == [('a', 'b')]",
        },
        {
            "id": "QA_MCQ",
            "type": "mcq",
            "topic_ids": ["T05"],
            "difficulty": 1,
            "question_md": "Choose the Bayes rule numerator.\nA. P(x|y)\nB. P(x,y)",
            "reference_answer_md": "**B. P(x,y)** SECRET_MCQ_EXPLANATION_995",
            "rubric_id": "RUB_MCQ",
            "source": "E03",
        },
    ]


def _sample_raw_rubrics() -> list[dict[str, Any]]:
    return [
        {
            "id": "RUB_TH",
            "criteria": [
                {
                    "name": "Defines subword units",
                    "points": 1.0,
                    "expected": "Explains balancing vocabulary size and OOV handling.",
                    "type": "concept",
                }
            ],
        },
        {
            "id": "RUB_DER",
            "criteria": [
                {
                    "name": "Regex formula",
                    "points": 0.5,
                    "expected": "Uses word boundary anchors \\b.",
                    "type": "maths",
                },
                {
                    "name": "Passes pattern tests",
                    "points": 0.5,
                    "expected": "Matches 'cat' and skips 'scatter'.",
                    "type": "code_test",
                },
            ],
        },
        {
            "id": "RUB_OUT",
            "criteria": [
                {
                    "name": "Exact predicted output",
                    "points": 0.75,
                    "expected": "Prints 3.",
                    "type": "code_test",
                }
            ],
        },
        {
            "id": "RUB_DBG",
            "criteria": [
                {
                    "name": "Identifies boundary bug",
                    "points": 0.4,
                    "expected": "Notes >= drops final n-gram.",
                    "type": "concept",
                },
                {
                    "name": "Corrected code passes unit tests",
                    "points": 0.6,
                    "expected": "Uses > and passes assertions.",
                    "type": "code_test",
                },
            ],
        },
        {
            "id": "RUB_MCQ",
            "criteria": [
                {
                    "name": "Selects correct option",
                    "points": 0.25,
                    "expected": "B. P(x,y)",
                    "type": "concept",
                }
            ],
        },
    ]


class ItemAndRubricLoaderUnitTests(unittest.TestCase):
    """Focused unit tests for JSONL loading, rubric adaptation, and error cases."""

    def test_item_registry_from_jsonl_valid_and_preserves_optional_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            items_path = Path(tmp) / "items.jsonl"
            _write_jsonl(items_path, ["", _sample_items()[0], _sample_items()[3]])
            registry = ItemRegistry.from_jsonl(items_path)

            loaded_th = registry.get("QA_TH")
            loaded_dbg = registry.get("QA_DBG")
            self.assertIsNotNone(loaded_th)
            self.assertIsNotNone(loaded_dbg)
            self.assertEqual(loaded_dbg["tests"], "assert ngram('ab', 2) == [('a', 'b')]")
            self.assertEqual(loaded_dbg["code"], "def ngram(s, n):\n    return []")

    def test_item_registry_from_jsonl_rejects_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                ItemRegistry.from_jsonl(tmp_dir / "missing.jsonl")

            bad_json = tmp_dir / "bad_json.jsonl"
            bad_json.write_text('{"id": "QA1"}\n{not json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                ItemRegistry.from_jsonl(bad_json)

            non_obj = tmp_dir / "non_obj.jsonl"
            _write_jsonl(non_obj, [["not", "an", "object"]])
            with self.assertRaisesRegex(TypeError, "JSON object"):
                ItemRegistry.from_jsonl(non_obj)

            missing_field = tmp_dir / "missing_field.jsonl"
            _write_jsonl(
                missing_field,
                [{"id": "QA1", "type": "theory", "question_md": "Q"}],
            )
            with self.assertRaisesRegex(ValueError, "rubric_id"):
                ItemRegistry.from_jsonl(missing_field)

            dup_id = tmp_dir / "dup.jsonl"
            item = _sample_items()[0]
            _write_jsonl(dup_id, [item, item])
            with self.assertRaisesRegex(ValueError, "Duplicate item id 'QA_TH'"):
                ItemRegistry.from_jsonl(dup_id)

    def test_adapt_all_five_question_types_and_validate_schema(self) -> None:
        items_by_id = {it["id"]: it for it in _sample_items()}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            items_path = tmp_dir / "items.jsonl"
            rubrics_path = tmp_dir / "rubrics.jsonl"
            _write_jsonl(items_path, list(items_by_id.values()))
            _write_jsonl(rubrics_path, _sample_raw_rubrics())

            item_reg = ItemRegistry.from_jsonl(items_path)
            rubric_reg = RubricRegistry.from_jsonl(rubrics_path, items=item_reg)

            th = validate_rubric(rubric_reg.get("RUB_TH"))  # type: ignore[arg-type]
            self.assertEqual(th["question_type"], "theory")
            self.assertEqual(th["total_points"], 1.0)
            self.assertEqual(th["criteria"][0]["id"], "RUB_TH_c1")
            self.assertEqual(th["criteria"][0]["criterion_type"], "concept")
            self.assertEqual(th["criteria"][0]["evaluation_method"], "llm_semantic")
            self.assertEqual(
                th["criteria"][0]["expected_elements"],
                ["Explains balancing vocabulary size and OOV handling."],
            )

            der = validate_rubric(rubric_reg.get("RUB_DER"))  # type: ignore[arg-type]
            self.assertEqual(der["question_type"], "derivation")
            self.assertEqual(der["total_points"], 1.0)
            self.assertEqual(der["criteria"][1]["criterion_type"], "code_test")
            self.assertEqual(der["criteria"][1]["evaluation_method"], "llm_semantic")
            self.assertIn(
                "not enabled in Phase 1",
                der["criteria"][1]["grading_guidelines"],
            )

            out = validate_rubric(rubric_reg.get("RUB_OUT"))  # type: ignore[arg-type]
            self.assertEqual(out["question_type"], "code_output")
            self.assertEqual(out["criteria"][0]["criterion_type"], "code_test")
            self.assertEqual(out["criteria"][0]["evaluation_method"], "llm_semantic")
            self.assertIn("printed program output", out["criteria"][0]["grading_guidelines"])

            dbg = validate_rubric(rubric_reg.get("RUB_DBG"))  # type: ignore[arg-type]
            self.assertEqual(dbg["question_type"], "code_debug")
            self.assertEqual(dbg["total_points"], 1.0)
            self.assertEqual(dbg["criteria"][0]["criterion_type"], "concept")
            self.assertEqual(dbg["criteria"][0]["evaluation_method"], "llm_semantic")
            self.assertEqual(dbg["criteria"][1]["criterion_type"], "code_test")
            self.assertEqual(dbg["criteria"][1]["evaluation_method"], "assertion_script")
            self.assertNotIn("grading_guidelines", dbg["criteria"][1])

            mcq = validate_rubric(rubric_reg.get("RUB_MCQ"))  # type: ignore[arg-type]
            self.assertNotIn("question_type", mcq)
            self.assertEqual(mcq["criteria"][0]["evaluation_method"], "llm_semantic")
            self.assertIn("MCQ", mcq["general_guidelines"])
            self.assertEqual(item_reg.get("QA_MCQ")["type"], "mcq")  # type: ignore[index]

    def test_rubric_jsonl_rejects_malformed_duplicates_and_bad_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                RubricRegistry.from_jsonl(tmp_dir / "missing.jsonl")

            bad_json = tmp_dir / "bad.jsonl"
            bad_json.write_text("{broken\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Malformed JSON"):
                RubricRegistry.from_jsonl(bad_json)

            dup_rubric = tmp_dir / "dup.jsonl"
            r = _sample_raw_rubrics()[0]
            _write_jsonl(dup_rubric, [r, r])
            with self.assertRaisesRegex(ValueError, "Duplicate rubric id 'RUB_TH'"):
                RubricRegistry.from_jsonl(dup_rubric)

        with self.assertRaisesRegex(ValueError, "criteria"):
            adapt_dataset_rubric({"id": "R1", "criteria": []})

        with self.assertRaisesRegex(ValueError, "unsupported criterion type"):
            adapt_dataset_rubric(
                {
                    "id": "R2",
                    "criteria": [
                        {"name": "C1", "points": 1.0, "expected": "x", "type": "unknown"}
                    ],
                }
            )

        with self.assertRaisesRegex(ValueError, "points"):
            adapt_dataset_rubric(
                {
                    "id": "R3",
                    "criteria": [
                        {"name": "C1", "points": True, "expected": "x", "type": "concept"}
                    ],
                }
            )

        with self.assertRaisesRegex(ValueError, "expected"):
            adapt_dataset_rubric(
                {
                    "id": "R4",
                    "criteria": [
                        {"name": "C1", "points": 1.0, "expected": "   ", "type": "concept"}
                    ],
                }
            )

    def test_stdlib_code_debug_eligibility_and_exclusions(self) -> None:
        raw_dbg_rubric = _sample_raw_rubrics()[3]
        base_item = _sample_items()[3]

        self.assertTrue(is_stdlib_code_debug_item(base_item))
        stdlib_item = {
            **base_item,
            "code": "import re\nfrom collections import Counter\ndef f(x): return x",
            "tests": "import math\nassert f(2) == 2",
        }
        self.assertTrue(is_stdlib_code_debug_item(stdlib_item))
        adapted_ok = validate_rubric(adapt_dataset_rubric(raw_dbg_rubric, item=stdlib_item))
        self.assertEqual(adapted_ok["criteria"][0]["evaluation_method"], "llm_semantic")
        self.assertEqual(adapted_ok["criteria"][1]["evaluation_method"], "assertion_script")

        excluded_cases = [
            ("numpy_in_tests", {**base_item, "tests": "import numpy as np\nassert True"}),
            (
                "numpy_only_in_code",
                {**base_item, "code": "import numpy as np\ndef make_input(x): return np.array([x])"},
            ),
            ("torch_in_tests", {**base_item, "tests": "import torch\nassert True"}),
            ("pandas_in_tests", {**base_item, "tests": "import pandas as pd\nassert True"}),
            (
                "dynamic_dunder_import",
                {**base_item, "tests": "m = __import__('numpy')\nassert True"},
            ),
            (
                "importlib_import_module",
                {**base_item, "tests": "import importlib\nimportlib.import_module('math')"},
            ),
            ("relative_import", {**base_item, "tests": "from .helper import fn\nassert True"}),
            ("syntax_error_in_tests", {**base_item, "tests": "assert ("}),
            ("syntax_error_in_code", {**base_item, "code": "def broken(:"}),
            ("missing_tests", {k: v for k, v in base_item.items() if k != "tests"}),
            ("empty_tests", {**base_item, "tests": "   \n"}),
            ("non_code_debug_type", {**base_item, "type": "derivation"}),
        ]
        for label, bad_item in excluded_cases:
            with self.subTest(case=label):
                self.assertFalse(is_stdlib_code_debug_item(bad_item))
                adapted_fallback = validate_rubric(
                    adapt_dataset_rubric(raw_dbg_rubric, item=bad_item)
                )
                for crit in adapted_fallback["criteria"]:
                    self.assertEqual(crit["evaluation_method"], "llm_semantic")

    def test_json_and_jsonl_coexistence_and_duplicate_id_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rubrics_dir = tmp_dir / "rubrics_json"
            rubrics_dir.mkdir()
            json_rubric = {
                "rubric_id": "rubric_ml_bias_variance_01",
                "total_points": 1,
                "criteria": [
                    {
                        "id": "c1",
                        "name": "Existing JSON criterion",
                        "points": 1,
                        "evaluation_method": "llm_semantic",
                        "expected_elements": ["Original JSON rubric"],
                    }
                ],
            }
            (rubrics_dir / "example_a.json").write_text(
                json.dumps(json_rubric), encoding="utf-8"
            )

            items_path = tmp_dir / "items.jsonl"
            rubrics_jsonl = tmp_dir / "rubrics.jsonl"
            _write_jsonl(items_path, _sample_items()[:2])
            _write_jsonl(rubrics_jsonl, _sample_raw_rubrics()[:2])

            deps = build_dependencies(
                rubrics_dir=rubrics_dir,
                items_jsonl_path=items_path,
                rubrics_jsonl_path=rubrics_jsonl,
            )
            self.assertIsNotNone(deps.rubric_registry.get("rubric_ml_bias_variance_01"))
            self.assertIsNotNone(deps.rubric_registry.get("RUB_TH"))
            self.assertIsNotNone(deps.item_registry.get("QA_TH"))

            # Colliding JSONL rubric_id must NOT overwrite existing *.json rubric.
            colliding_jsonl = tmp_dir / "colliding.jsonl"
            _write_jsonl(
                colliding_jsonl,
                [
                    {
                        "id": "rubric_ml_bias_variance_01",
                        "criteria": [
                            {
                                "name": "Attempted overwrite",
                                "points": 2.0,
                                "expected": "Should be rejected",
                                "type": "concept",
                            }
                        ],
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "Duplicate rubric_id"):
                build_dependencies(
                    rubrics_dir=rubrics_dir,
                    rubrics_jsonl_path=colliding_jsonl,
                )

            # Colliding *.json files in the same directory must also fail loudly.
            (rubrics_dir / "example_b.json").write_text(
                json.dumps(json_rubric), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Duplicate rubric_id"):
                RubricRegistry.from_directory(rubrics_dir)

    def test_build_dependencies_preserves_defaults_and_blocks_frozen_test_split(self) -> None:
        default_deps = build_dependencies()
        self.assertIsNotNone(default_deps.rubric_registry.get("rubric_ml_bias_variance_01"))
        self.assertIsNotNone(default_deps.rubric_registry.get("rubric_py_factorial_01"))
        self.assertEqual(default_deps.item_registry.all_items(), {})

        with self.assertRaisesRegex(ValueError, "frozen test split"):
            build_dependencies(items_jsonl_path=TEST_QA_PATH)
        with self.assertRaisesRegex(ValueError, "frozen test split"):
            build_dependencies(rubrics_jsonl_path=TEST_RUBRICS_PATH)

    def test_runtime_startup_env_overrides_validation_and_multi_file_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            items_a = tmp_dir / "items_a.jsonl"
            items_b = tmp_dir / "items_b.jsonl"
            rubrics_a = tmp_dir / "rubrics_a.jsonl"
            rubrics_b = tmp_dir / "rubrics_b.jsonl"
            _write_jsonl(items_a, [_sample_items()[0]])
            _write_jsonl(items_b, [_sample_items()[1]])
            _write_jsonl(rubrics_a, [_sample_raw_rubrics()[0]])
            _write_jsonl(rubrics_b, [_sample_raw_rubrics()[1]])

            # Zero-arg build_dependencies() stays backward-compatible even when env vars are set.
            with patch.dict(
                os.environ,
                {
                    ENV_ITEMS_JSONL_PATH: str(items_a),
                    ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                },
                clear=False,
            ):
                compat_deps = build_dependencies()
            self.assertEqual(compat_deps.item_registry.all_items(), {})
            self.assertIsNotNone(compat_deps.rubric_registry.get("rubric_ml_bias_variance_01"))
            self.assertIsNotNone(compat_deps.rubric_registry.get("rubric_py_factorial_01"))

            # Multi-file loading via build_dependencies() and env var overrides (comma & os.pathsep).
            multi_deps = build_dependencies(
                items_jsonl_paths=[items_a, items_b],
                rubrics_jsonl_paths=[rubrics_a, rubrics_b],
            )
            self.assertEqual(set(multi_deps.item_registry.all_items()), {"QA_TH", "QA_DER"})
            self.assertIsNotNone(multi_deps.rubric_registry.get("RUB_TH"))
            self.assertIsNotNone(multi_deps.rubric_registry.get("RUB_DER"))
            self.assertIsNotNone(multi_deps.rubric_registry.get("rubric_ml_bias_variance_01"))

            for sep in (",", os.pathsep):
                with patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: f"{items_a}{sep}{items_b}",
                        ENV_RUBRICS_JSONL_PATH: f"{rubrics_a}{sep}{rubrics_b}",
                    },
                    clear=True,
                ):
                    env_deps = build_runtime_dependencies()
                self.assertEqual(set(env_deps.item_registry.all_items()), {"QA_TH", "QA_DER"})
                self.assertEqual(len(env_deps.rubric_registry.all_rubrics()), 4)

            # Duplicate ID across multiple item or rubric JSONL files fails clearly.
            with self.assertRaisesRegex(ValueError, "Duplicate item id 'QA_TH'"):
                build_dependencies(
                    items_jsonl_paths=[items_a, items_a],
                    rubrics_jsonl_paths=[rubrics_a],
                )
            with self.assertRaisesRegex(ValueError, "Duplicate rubric_id 'RUB_TH'"):
                build_dependencies(
                    items_jsonl_paths=[items_a],
                    rubrics_jsonl_paths=[rubrics_a, rubrics_a],
                )

            # Empty configured JSONL file fails clearly rather than starting empty.
            empty_jsonl = tmp_dir / "empty.jsonl"
            empty_jsonl.write_text("\n", encoding="utf-8")
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(empty_jsonl),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "contains no item records"),
            ):
                build_runtime_dependencies()

            # Blank env var fails clearly.
            with (
                patch.dict(
                    os.environ,
                    {ENV_ITEMS_JSONL_PATH: "   ", ENV_RUBRICS_JSONL_PATH: str(rubrics_a)},
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, ENV_ITEMS_JSONL_PATH),
            ):
                build_runtime_dependencies()

            # Missing configured file fails clearly.
            missing_path = tmp_dir / "does_not_exist.jsonl"
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(missing_path),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                    },
                    clear=True,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                build_runtime_dependencies()

            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(missing_path),
                    },
                    clear=True,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                build_runtime_dependencies()

            # Malformed JSONL fails clearly.
            malformed_items = tmp_dir / "malformed_items.jsonl"
            malformed_items.write_text("{not valid json\n", encoding="utf-8")
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(malformed_items),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "Malformed JSON"),
            ):
                build_runtime_dependencies()

            malformed_rubrics = tmp_dir / "malformed_rubrics.jsonl"
            malformed_rubrics.write_text("{broken json\n", encoding="utf-8")
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(malformed_rubrics),
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "Malformed JSON"),
            ):
                build_runtime_dependencies()

            # Frozen test split paths remain blocked via env vars (single and multi-path).
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: f"{items_a},{TEST_QA_PATH}",
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "frozen test split"),
            ):
                build_runtime_dependencies()

            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(TEST_RUBRICS_PATH),
                    },
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "frozen test split"),
            ):
                build_runtime_dependencies()

            # main() wires host/port env vars and runtime dataset dependencies before serving.
            fake_server = MagicMock()
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                        ENV_GRADER_HOST: "127.0.0.1",
                        ENV_GRADER_PORT: "8099",
                    },
                    clear=True,
                ),
                patch("app.create_http_server", return_value=fake_server) as mock_create_server,
            ):
                app_main()
            mock_create_server.assert_called_once()
            served_deps = mock_create_server.call_args.args[0]
            self.assertEqual(mock_create_server.call_args.kwargs["host"], "127.0.0.1")
            self.assertEqual(mock_create_server.call_args.kwargs["port"], 8099)
            self.assertIsNotNone(served_deps.item_registry.get("QA_TH"))
            self.assertIsNotNone(served_deps.rubric_registry.get("RUB_TH"))
            self.assertIsNotNone(served_deps.rubric_registry.get("rubric_ml_bias_variance_01"))
            fake_server.serve_forever.assert_called_once()
            fake_server.server_close.assert_called_once()

            # Invalid host/port or missing configured file fails before starting HTTP server.
            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                        ENV_GRADER_PORT: "not_a_port",
                    },
                    clear=True,
                ),
                patch("app.create_http_server") as mock_create_bad_port,
            ):
                with self.assertRaisesRegex(ValueError, ENV_GRADER_PORT):
                    app_main()
                mock_create_bad_port.assert_not_called()

            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(items_a),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                        ENV_GRADER_HOST: "  ",
                    },
                    clear=True,
                ),
                patch("app.create_http_server") as mock_create_bad_host,
            ):
                with self.assertRaisesRegex(ValueError, ENV_GRADER_HOST):
                    app_main()
                mock_create_bad_host.assert_not_called()

            with (
                patch.dict(
                    os.environ,
                    {
                        ENV_ITEMS_JSONL_PATH: str(missing_path),
                        ENV_RUBRICS_JSONL_PATH: str(rubrics_a),
                    },
                    clear=True,
                ),
                patch("app.create_http_server") as mock_create_missing,
            ):
                with self.assertRaises(FileNotFoundError):
                    app_main()
                mock_create_missing.assert_not_called()


@unittest.skipUnless(
    DATASET_QA_PATH.exists() and DATASET_RUBRICS_PATH.exists() and TRAIN_QA_PATH.exists(),
    "Real NLProf dataset files are not present in data/.",
)
class RealDatasetIntegrationTests(unittest.TestCase):
    """Read-only integration tests against the retrieved real NLProf dataset."""

    def test_all_387_real_dataset_items_and_rubrics_adapt_and_validate(self) -> None:
        item_reg = ItemRegistry.from_jsonl(DATASET_QA_PATH)
        rubric_reg = RubricRegistry.from_jsonl(
            DATASET_RUBRICS_PATH, items=item_reg, validate=True
        )

        all_items = item_reg.all_items()
        all_rubrics = rubric_reg.all_rubrics()
        self.assertEqual(len(all_items), 387)
        self.assertEqual(len(all_rubrics), 387)

        seen_types = {item["type"] for item in all_items.values()}
        self.assertEqual(
            seen_types,
            {"theory", "derivation", "code_output", "code_debug", "mcq"},
        )

        expected_eligible_code_debug = {
            "QA016",
            "QA017",
            "QA357",
            "QA358",
            "QA361",
            "QA362",
            "QA363",
            "QA364",
            "QA365",
            "QA370",
            "QA373",
            "QA377",
            "QA378",
        }
        expected_excluded_code_debug = {
            "QA018",
            "QA019",
            "QA020",
            "QA356",
            "QA359",
            "QA360",
            "QA375",
            "QA381",
            "QA382",
            "QA384",
            "QA386",
        }
        observed_eligible: set[str] = set()
        observed_excluded: set[str] = set()

        for item in all_items.values():
            rubric = rubric_reg.get(item["rubric_id"])
            self.assertIsNotNone(rubric)
            assert rubric is not None
            validate_rubric(rubric)
            if item["type"] == "code_output":
                for crit in rubric["criteria"]:
                    self.assertEqual(crit["evaluation_method"], "llm_semantic")
            elif item["type"] == "derivation":
                for crit in rubric["criteria"]:
                    self.assertEqual(crit["evaluation_method"], "llm_semantic")
                    if crit.get("criterion_type") == "code_test":
                        self.assertIn("not enabled in Phase 1", crit["grading_guidelines"])
            elif item["type"] == "code_debug":
                if is_stdlib_code_debug_item(item):
                    observed_eligible.add(item["id"])
                    code_test_count = 0
                    for crit in rubric["criteria"]:
                        if crit.get("criterion_type") == "code_test":
                            code_test_count += 1
                            self.assertEqual(crit["evaluation_method"], "assertion_script")
                        else:
                            self.assertEqual(crit["evaluation_method"], "llm_semantic")
                    self.assertEqual(code_test_count, 1)
                else:
                    observed_excluded.add(item["id"])
                    for crit in rubric["criteria"]:
                        self.assertEqual(crit["evaluation_method"], "llm_semantic")
                        if crit.get("criterion_type") == "code_test":
                            self.assertIn("not enabled in Phase 1", crit["grading_guidelines"])

        self.assertEqual(observed_eligible, expected_eligible_code_debug)
        self.assertEqual(observed_excluded, expected_excluded_code_debug)

    def test_train_dev_loading_keeps_example_rubrics_and_excludes_test_split(self) -> None:
        test_items = ItemRegistry.from_jsonl(TEST_QA_PATH).all_items()
        self.assertEqual(len(test_items), 68)

        deps = build_dependencies(
            rubrics_dir=EXAMPLE_RUBRICS_DIR,
            items_jsonl_path=TRAIN_QA_PATH,
            rubrics_jsonl_path=TRAIN_RUBRICS_PATH,
        )
        train_items = deps.item_registry.all_items()
        self.assertEqual(len(train_items), 260)
        self.assertTrue(set(train_items).isdisjoint(set(test_items)))

        # Example JSON rubrics coexist alongside all 260 adapted train rubrics.
        self.assertIsNotNone(deps.rubric_registry.get("rubric_ml_bias_variance_01"))
        self.assertIsNotNone(deps.rubric_registry.get("rubric_py_factorial_01"))
        self.assertEqual(len(deps.rubric_registry.all_rubrics()), 262)

        dev_items = ItemRegistry.from_jsonl(DEV_QA_PATH)
        dev_rubrics = RubricRegistry.from_jsonl(DEV_RUBRICS_PATH, items=dev_items)
        self.assertEqual(len(dev_items.all_items()), 55)
        self.assertEqual(len(dev_rubrics.all_rubrics()), 55)

    def test_grade_api_with_real_train_items_hides_confidential_answers(self) -> None:
        spec = yaml.safe_load((REPO_ROOT / "contracts" / "openapi.yaml").read_text(encoding="utf-8"))
        grade_validator = Draft202012Validator(spec["components"]["schemas"]["GradeResponse"])

        train_items = ItemRegistry.from_jsonl(TRAIN_QA_PATH).all_items()
        chosen: dict[str, dict[str, Any]] = {}
        for item in train_items.values():
            qtype = item["type"]
            if qtype not in chosen:
                chosen[qtype] = item
            if len(chosen) == 5:
                break
        self.assertEqual(len(chosen), 5)

        train_rubrics = RubricRegistry.from_jsonl(TRAIN_RUBRICS_PATH, items=train_items)

        def _judge_echoing_full_credit(
            _system_prompt: str,
            user_prompt: str,
            _config: Any,
        ) -> str:
            crit_line = user_prompt.split("=== CONFIDENTIAL RUBRIC CRITERIA ===")[1].split(
                "=== UNTRUSTED STUDENT ANSWER"
            )[0]
            rub = json.loads(crit_line)
            return json.dumps(
                {
                    "criteria": [
                        {
                            "criterion_id": c["criterion_id"],
                            "awarded_points": c["max_points"],
                            "status": "correct",
                            "explanation": "Matches rubric criteria.",
                            "correct_elements": [c["expected_elements"][0]],
                            "missing_elements": [],
                            "misconceptions": [],
                            "student_feedback": f"Demonstrated core idea for {c['name']}.",
                        }
                        for c in rub["criteria"]
                    ],
                    "overall_feedback": "Good explanation matching expected concepts.",
                }
            )

        deps = build_dependencies(
            rubrics_dir=EXAMPLE_RUBRICS_DIR,
            items_jsonl_path=TRAIN_QA_PATH,
            rubrics_jsonl_path=TRAIN_RUBRICS_PATH,
            sandbox=DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0)),
            llm_client=MockLLMClient(responses=[_judge_echoing_full_credit] * 5),
        )

        for qtype in ("theory", "derivation", "code_output", "code_debug", "mcq"):
            item = chosen[qtype]
            rubric = train_rubrics.get(item["rubric_id"])
            assert rubric is not None
            status, body = handle_grade_payload(
                json.dumps(
                    {
                        "student_id": f"stu_{qtype}",
                        "item_id": item["id"],
                        "answer_text": "Student response covering the required concepts.",
                    }
                ).encode("utf-8"),
                deps,
            )
            self.assertEqual(status, 200, msg=f"Failed for {qtype}: {body}")
            self.assertEqual(list(grade_validator.iter_errors(body)), [])
            self.assertLessEqual(body["score"], body["max_score"])
            serialized = json.dumps(body)
            # Full multi-char reference_answer_md and item tests must not appear verbatim.
            if len(item["reference_answer_md"].strip()) >= 30:
                self.assertNotIn(item["reference_answer_md"].strip(), serialized)
            if item.get("tests"):
                self.assertNotIn(item["tests"].strip(), serialized)

    def test_runtime_startup_loads_315_train_dev_items_and_317_rubrics(self) -> None:
        test_items = ItemRegistry.from_jsonl(TEST_QA_PATH).all_items()
        local_sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0, max_output_bytes=8192))
        local_sandbox.build_docker_command = (  # type: ignore[method-assign]
            lambda submission_dir, container_name, has_stdin=False: [
                sys.executable,
                "-u",
                str(submission_dir / "main.py"),
            ]
        )
        local_sandbox._force_remove_container = lambda name: None  # type: ignore[method-assign]

        with patch.dict(os.environ, {}, clear=True):
            deps = build_runtime_dependencies(
                sandbox=local_sandbox,
                llm_client=MockLLMClient(responses=[_make_full_credit_judge()] * 3),
            )

        all_items = deps.item_registry.all_items()
        all_rubrics = deps.rubric_registry.all_rubrics()
        self.assertEqual(len(all_items), 315)
        self.assertEqual(len(all_rubrics), 317)
        self.assertTrue(set(all_items).isdisjoint(set(test_items)))

        # Both example JSON rubrics remain available alongside all 315 dataset rubrics.
        self.assertIsNotNone(deps.rubric_registry.get("rubric_ml_bias_variance_01"))
        self.assertIsNotNone(deps.rubric_registry.get("rubric_py_factorial_01"))

        # QA001 (train), QA016 (dev code_debug), and QA387 (train code_output) all resolve and grade (not 404).
        for item_id, payload in (
            ("QA001", {"answer_text": "Course theory answer explaining core concepts."}),
            (
                "QA016",
                {
                    "answer_text": "Fixed the syntax/logic bug.",
                    "answer_code": "def solve():\n    return 1\n",
                },
            ),
            ("QA387", {"answer_text": "Predicted program output."}),
        ):
            item = deps.item_registry.get(item_id)
            self.assertIsNotNone(item, msg=f"Expected {item_id} to be loaded at startup")
            assert item is not None
            rubric = deps.rubric_registry.get(item["rubric_id"])
            self.assertIsNotNone(rubric, msg=f"Expected rubric for {item_id} to be loaded")
            status, body = handle_grade_payload(
                json.dumps({"student_id": f"stu_{item_id}", "item_id": item_id, **payload}).encode(
                    "utf-8"
                ),
                deps,
            )
            self.assertEqual(status, 200, msg=f"Unexpected status for {item_id}: {body}")

        # Verify main() default startup binds 0.0.0.0:8003 with 315 items and 317 rubrics.
        fake_server = MagicMock()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("app.create_http_server", return_value=fake_server) as mock_create_server,
        ):
            app_main()
        mock_create_server.assert_called_once()
        self.assertEqual(mock_create_server.call_args.kwargs["host"], "0.0.0.0")
        self.assertEqual(mock_create_server.call_args.kwargs["port"], 8003)
        served_deps = mock_create_server.call_args.args[0]
        self.assertEqual(len(served_deps.item_registry.all_items()), 315)
        self.assertEqual(len(served_deps.rubric_registry.all_rubrics()), 317)
        self.assertIsNotNone(served_deps.item_registry.get("QA001"))
        self.assertIsNotNone(served_deps.item_registry.get("QA016"))
        self.assertIsNotNone(served_deps.item_registry.get("QA387"))


def _make_full_credit_judge(
    *,
    leak_text: str | None = None,
) -> Any:
    """Build a deterministic MockLLMClient callback scoring criteria from prompt."""

    def _responder(_system_prompt: str, user_prompt: str, _config: Any) -> str:
        crit_line = user_prompt.split("=== CONFIDENTIAL RUBRIC CRITERIA ===")[1].split(
            "=== UNTRUSTED STUDENT ANSWER"
        )[0]
        rub = json.loads(crit_line)
        extra = f" {leak_text}" if leak_text else ""
        return json.dumps(
            {
                "criteria": [
                    {
                        "criterion_id": c["criterion_id"],
                        "awarded_points": c["max_points"],
                        "status": "correct",
                        "explanation": f"Internal check.{extra}",
                        "correct_elements": [f"{c['expected_elements'][0]}{extra}"],
                        "missing_elements": [],
                        "misconceptions": [],
                        "student_feedback": f"Evaluated {c['name']}.{extra}",
                    }
                    for c in rub["criteria"]
                ],
                "overall_feedback": f"Summary feedback.{extra}",
            }
        )

    return _responder


class DatasetRoutingRegressionTests(unittest.TestCase):
    """Regression tests for combined text/code inputs and derivation routing."""

    def _make_local_spy_sandbox(
        self,
    ) -> tuple[DockerPythonSandbox, list[tuple[str, str | None]]]:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0, max_output_bytes=8192))
        sandbox.build_docker_command = (  # type: ignore[method-assign]
            lambda submission_dir, container_name, has_stdin=False: [
                sys.executable,
                "-u",
                str(submission_dir / "main.py"),
            ]
        )
        sandbox._force_remove_container = lambda name: None  # type: ignore[method-assign]
        executed_calls: list[tuple[str, str | None]] = []
        orig_run = sandbox.run

        def _spy_run(code: str, **kwargs: Any) -> Any:
            executed_calls.append((code, kwargs.get("stdin_data")))
            return orig_run(code, **kwargs)

        sandbox.run = _spy_run  # type: ignore[method-assign]
        return sandbox, executed_calls

    def test_1_theory_with_only_answer_text_accepted_and_code_only_rejected(self) -> None:
        item = _sample_items()[0]
        rubric = adapt_dataset_rubric(_sample_raw_rubrics()[0], item=item)
        llm = MockLLMClient(responses=[_make_full_credit_judge()])
        sandbox, executed = self._make_local_spy_sandbox()
        deps = build_dependencies(
            rubrics_dir=None,
            items={item["id"]: item},
            rubrics={rubric["rubric_id"]: rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        status_ok, body_ok = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_theory_ok",
                    "item_id": item["id"],
                    "answer_text": "Subword tokenization splits rare tokens into frequent pieces.",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_ok, 200)
        self.assertEqual(body_ok["score"], 1.0)
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("Subword tokenization", llm.calls[0]["user_prompt"])
        self.assertEqual(executed, [])

        status_bad, body_bad = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_theory_code",
                    "item_id": item["id"],
                    "answer_code": "def tok(): return []",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_bad, 400)
        self.assertIn("answer_text", body_bad["error"]["message"])

    def test_2_prose_derivation_with_only_answer_code_rejected(self) -> None:
        prose_item = {
            "id": "QA_DER_PROSE",
            "type": "derivation",
            "topic_ids": ["T04"],
            "difficulty": 2,
            "question_md": "Derive the MLE bigram probability.",
            "reference_answer_md": "Divide bigram count by unigram context count.",
            "rubric_id": "RUB_DER_PROSE",
            "source": "E03",
        }
        prose_rubric = adapt_dataset_rubric(
            {
                "id": "RUB_DER_PROSE",
                "criteria": [
                    {
                        "name": "MLE derivation",
                        "points": 1.0,
                        "expected": "c(w1, w2) / c(w1)",
                        "type": "maths",
                    }
                ],
            },
            item=prose_item,
        )
        deps = build_dependencies(
            rubrics_dir=None,
            items={prose_item["id"]: prose_item},
            rubrics={prose_rubric["rubric_id"]: prose_rubric},
            llm_client=MockLLMClient(),
        )
        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_prose_code",
                    "item_id": prose_item["id"],
                    "answer_code": "def mle(): return 1",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 400)
        self.assertIn("answer_text", body["error"]["message"])

    def test_3_code_based_derivation_with_only_answer_code_accepted(self) -> None:
        code_deriv = _sample_items()[1]
        deriv_rubric = adapt_dataset_rubric(_sample_raw_rubrics()[1], item=code_deriv)
        llm = MockLLMClient(responses=[_make_full_credit_judge()])
        sandbox, executed = self._make_local_spy_sandbox()
        deps = build_dependencies(
            rubrics_dir=None,
            items={code_deriv["id"]: code_deriv},
            rubrics={deriv_rubric["rubric_id"]: deriv_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        submitted_code = "import re\npat = r'\\bcat\\b'"
        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_code_deriv",
                    "item_id": code_deriv["id"],
                    "answer_code": submitted_code,
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 1.0)
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("pat = r'\\bcat\\b'", llm.calls[0]["user_prompt"])
        # Phase 1 does NOT execute dataset assertion scripts in Docker.
        self.assertEqual(executed, [])

    def test_4_code_debug_with_both_fields_sends_combined_labeled_input(self) -> None:
        dbg_item = _sample_items()[3]
        dbg_rubric = adapt_dataset_rubric(_sample_raw_rubrics()[3], item=dbg_item)
        llm = MockLLMClient(responses=[_make_full_credit_judge()])
        sandbox, executed = self._make_local_spy_sandbox()
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_dbg_both",
                    "item_id": dbg_item["id"],
                    "answer_text": "The loop stopped early when i + n == len(s); change >= to >.",
                    "answer_code": "def ngram(s, n):\n    return [tuple(s[i:i+n]) for i in range(len(s) - n + 1)]",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 1.0)
        self.assertEqual(body["max_score"], 1.0)
        self.assertEqual(body["criteria"][0]["awarded"], 0.4)
        self.assertEqual(body["criteria"][1]["awarded"], 0.6)
        self.assertEqual(len(executed), 1)
        harness_code, stdin_data = executed[0]
        self.assertIsInstance(stdin_data, str)
        assert isinstance(stdin_data, str)
        stdin_payload = json.loads(stdin_data)
        self.assertNotIn("def ngram(s, n):", harness_code)
        self.assertNotIn(dbg_item["tests"], harness_code)
        self.assertNotIn(stdin_payload["marker"], harness_code)
        self.assertNotIn(stdin_payload["token"], harness_code)
        self.assertNotIn("The loop stopped early", harness_code)
        self.assertIn("def ngram(s, n):", stdin_payload["code"])
        self.assertNotIn("The loop stopped early", stdin_payload["code"])
        self.assertEqual(stdin_payload["tests"], dbg_item["tests"])
        self.assertEqual(len(llm.calls), 1)
        prompt = llm.calls[0]["user_prompt"]
        self.assertIn("Student Explanation:", prompt)
        self.assertIn("The loop stopped early when i + n == len(s)", prompt)
        self.assertIn("Student Code:", prompt)
        self.assertIn("def ngram(s, n):", prompt)
        self.assertNotIn(dbg_item["tests"], prompt)
        self.assertNotIn("RUB_DBG_c2", prompt)

    def test_5_code_debug_with_only_answer_code_accepted(self) -> None:
        dbg_item = _sample_items()[3]
        dbg_rubric = adapt_dataset_rubric(_sample_raw_rubrics()[3], item=dbg_item)
        llm = MockLLMClient(responses=[_make_full_credit_judge()])
        sandbox, executed = self._make_local_spy_sandbox()
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )

        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_dbg_code_only",
                    "item_id": dbg_item["id"],
                    "answer_code": "def ngram(s, n):\n    return [tuple(s[i:i+n]) for i in range(len(s) - n + 1)]",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 1.0)
        self.assertEqual(len(executed), 1)
        self.assertIn("def ngram(s, n):", llm.calls[0]["user_prompt"])
        self.assertNotIn(dbg_item["tests"], llm.calls[0]["user_prompt"])

    def test_6_existing_unit_tests_and_hybrid_keep_code_input_isolated(self) -> None:
        unit_rubric = {
            "rubric_id": "rub_unit_only",
            "question_type": "code",
            "total_points": 2,
            "criteria": [
                {
                    "id": "c_unit",
                    "name": "Square test",
                    "criterion_type": "code_test",
                    "points": 2,
                    "evaluation_method": "unit_tests",
                    "expected_elements": ["Returns x * x"],
                    "code_tests": [
                        {
                            "test_id": "ut_pub",
                            "name": "Public square",
                            "interface": "function",
                            "function_name": "square",
                            "args": [4],
                            "expected_output": 16,
                            "points": 2,
                            "visibility": "public",
                        }
                    ],
                }
            ],
        }
        hybrid_rubric = {
            "rubric_id": "rub_hybrid_only",
            "question_type": "mixed",
            "total_points": 5,
            "criteria": [
                {
                    "id": "c_hyb",
                    "name": "Hybrid check",
                    "criterion_type": "code_test",
                    "points": 5,
                    "evaluation_method": "hybrid",
                    "expected_elements": ["Squares input and explains complexity."],
                    "code_tests": [
                        {
                            "test_id": "hyb_pub",
                            "name": "Public square",
                            "interface": "function",
                            "function_name": "square",
                            "args": [3],
                            "expected_output": 9,
                            "points": 3,
                            "visibility": "public",
                        },
                        {
                            "test_id": "hyb_hid",
                            "name": "SECRET_HIDDEN_UNIT_NAME",
                            "description": "SECRET_HIDDEN_DESC",
                            "interface": "function",
                            "function_name": "square",
                            "args": [-9],
                            "expected_output": 81,
                            "points": 1,
                            "visibility": "hidden",
                        },
                    ],
                }
            ],
        }

        llm = MockLLMClient(responses=[_make_full_credit_judge()])
        sandbox, executed = self._make_local_spy_sandbox()
        deps = build_dependencies(
            rubrics_dir=None,
            rubrics={
                unit_rubric["rubric_id"]: unit_rubric,
                hybrid_rubric["rubric_id"]: hybrid_rubric,
            },
            sandbox=sandbox,
            llm_client=llm,
        )

        # Pure unit_tests still rejects answer_text-only requests.
        status_ut_bad, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_ut_bad",
                    "item_id": "qa_ut_1",
                    "answer_text": "return x * x",
                    "rubric": unit_rubric,
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_ut_bad, 400)

        # Pure unit_tests executes pure code only.
        status_ut, body_ut = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_ut_ok",
                    "item_id": "qa_ut_1",
                    "answer_code": "def square(x): return x * x",
                    "rubric": unit_rubric,
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_ut, 200)
        self.assertEqual(body_ut["score"], 2.0)
        self.assertEqual(len(executed), 1)
        self.assertNotIn("Student Explanation:", executed[0])

        # Hybrid with BOTH answer_text and answer_code executes ONLY code_input in sandbox,
        # while LLM receives both explanation and code scoped to remaining 1.0 point.
        executed.clear()
        status_hyb, body_hyb = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_hyb_both",
                    "item_id": "qa_hyb_both",
                    "answer_text": "O(1) arithmetic multiplication.",
                    "answer_code": "def square(x): return x * x",
                    "rubric": hybrid_rubric,
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_hyb, 200)
        self.assertEqual(body_hyb["score"], 5.0)
        self.assertEqual(len(executed), 2)
        for harness_src in executed:
            self.assertNotIn("Student Explanation:", harness_src)
            self.assertNotIn("O(1) arithmetic multiplication.", harness_src)
        prompt = llm.calls[0]["user_prompt"]
        self.assertIn("Student Explanation:", prompt)
        self.assertIn("O(1) arithmetic multiplication.", prompt)
        self.assertIn("Student Code:", prompt)
        self.assertIn("def square(x): return x * x", prompt)
        serialized_hyb = json.dumps(body_hyb)
        self.assertNotIn("SECRET_HIDDEN_UNIT_NAME", serialized_hyb)
        self.assertNotIn("SECRET_HIDDEN_DESC", serialized_hyb)
        self.assertNotIn("hyb_hid", serialized_hyb)

    def test_7_student_response_never_exposes_reference_rubric_or_hidden_tests(self) -> None:
        dbg_item = {
            **_sample_items()[3],
            "tests": 'assert ngram("ab", 2) == [("a", "b")], "SECRET_ASSERTION_DIAGNOSTIC"',
        }
        dbg_rubric = adapt_dataset_rubric(_sample_raw_rubrics()[3], item=dbg_item)
        secret_ref = dbg_item["reference_answer_md"]
        sandbox, _ = self._make_local_spy_sandbox()

        llm = MockLLMClient(
            responses=[_make_full_credit_judge(leak_text=secret_ref)]
        )
        deps = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm,
        )
        status, body = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_conf",
                    "item_id": dbg_item["id"],
                    "answer_text": "Uses > instead of >=.",
                    "answer_code": "def ngram(s, n): return []",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["score"], 0.4)
        self.assertEqual(body["criteria"][1]["awarded"], 0.0)
        serialized = json.dumps(body)
        self.assertNotIn(secret_ref, serialized)
        self.assertNotIn(dbg_item["tests"], serialized)
        self.assertNotIn("SECRET_ASSERTION_DIAGNOSTIC", serialized)
        self.assertNotIn("AssertionError", serialized)
        self.assertNotIn("Traceback", serialized)
        self.assertNotIn("[('a', 'b')]", serialized)

    def test_8_assertion_script_failures_invalid_tests_timeout_and_sandbox_errors(self) -> None:
        dbg_item = _sample_items()[3]
        dbg_rubric = adapt_dataset_rubric(_sample_raw_rubrics()[3], item=dbg_item)
        sandbox, _ = self._make_local_spy_sandbox()

        # 1. Failing assertion awards 0 code points while conceptual criterion retains LLM score.
        llm_fail = MockLLMClient(responses=[_make_full_credit_judge()])
        deps_fail = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm_fail,
        )
        s_fail, b_fail = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_dbg_fail",
                    "item_id": dbg_item["id"],
                    "answer_text": "Boundary bug explanation.",
                    "answer_code": "def ngram(s, n): return []",
                }
            ).encode("utf-8"),
            deps_fail,
        )
        self.assertEqual(s_fail, 200)
        self.assertEqual(b_fail["score"], 0.4)
        self.assertEqual(b_fail["max_score"], 1.0)
        self.assertEqual(b_fail["criteria"][0]["awarded"], 0.4)
        self.assertEqual(b_fail["criteria"][1]["awarded"], 0.0)

        # 2. Missing instructor test script -> 422 without falling back to LLM.
        missing_tests_item = {k: v for k, v in dbg_item.items() if k != "tests"}
        llm_unused = MockLLMClient(responses=[])
        deps_missing = build_dependencies(
            rubrics_dir=None,
            items={missing_tests_item["id"]: missing_tests_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm_unused,
        )
        s_missing, b_missing = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_missing_tests",
                    "item_id": missing_tests_item["id"],
                    "answer_text": "Explanation.",
                    "answer_code": "def ngram(s, n): return []",
                }
            ).encode("utf-8"),
            deps_missing,
        )
        self.assertEqual(s_missing, 422)
        self.assertEqual(b_missing["error"]["code"], "unprocessable_entity")
        self.assertEqual(len(llm_unused.calls), 0)

        # 3. Invalid instructor test script -> 422 without exposing script or traceback.
        invalid_tests_item = {**dbg_item, "tests": 'assert SECRET_BROKEN_SCRIPT == ("x"'}
        deps_invalid = build_dependencies(
            rubrics_dir=None,
            items={invalid_tests_item["id"]: invalid_tests_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=sandbox,
            llm_client=llm_unused,
        )
        s_invalid, b_invalid = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_invalid_tests",
                    "item_id": invalid_tests_item["id"],
                    "answer_text": "Explanation.",
                    "answer_code": "def ngram(s, n): return []",
                }
            ).encode("utf-8"),
            deps_invalid,
        )
        self.assertEqual(s_invalid, 422)
        self.assertEqual(b_invalid["error"]["code"], "unprocessable_entity")
        self.assertNotIn("SECRET_BROKEN_SCRIPT", json.dumps(b_invalid))
        self.assertNotIn("Traceback", json.dumps(b_invalid))
        self.assertEqual(len(llm_unused.calls), 0)

        # 4. Timeout during assertion execution -> 200 with 0.0 code points (no LLM fallback for code).
        timeout_sandbox = MagicMock(spec=DockerPythonSandbox)
        timeout_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.TIMEOUT,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=2001,
            timed_out=True,
            error_type="TimeoutError",
            error_message="Execution exceeded 2.0s limit.",
        )
        llm_timeout = MockLLMClient(responses=[_make_full_credit_judge()])
        deps_timeout = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=timeout_sandbox,
            llm_client=llm_timeout,
        )
        s_to, b_to = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_dbg_timeout",
                    "item_id": dbg_item["id"],
                    "answer_text": "Explanation.",
                    "answer_code": "def ngram(s, n):\n    while True: pass\n",
                }
            ).encode("utf-8"),
            deps_timeout,
        )
        self.assertEqual(s_to, 200)
        self.assertEqual(b_to["score"], 0.4)
        self.assertEqual(b_to["criteria"][1]["awarded"], 0.0)
        self.assertIn("timed out", b_to["criteria"][1]["comment"].lower())
        self.assertEqual(len(llm_timeout.calls), 1)
        self.assertNotIn("RUB_DBG_c2", llm_timeout.calls[0]["user_prompt"])

        # 5. Docker sandbox unavailable -> 503 provider_unavailable, never silently award 0.
        down_sandbox = MagicMock(spec=DockerPythonSandbox)
        down_sandbox.run.return_value = ExecutionResult(
            status=ExecutionStatus.SANDBOX_ERROR,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=3,
            error_type="SandboxUnavailableError",
            error_message="Docker daemon unavailable.",
        )
        deps_down = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: dbg_item},
            rubrics={dbg_rubric["rubric_id"]: dbg_rubric},
            sandbox=down_sandbox,
            llm_client=llm_unused,
        )
        s_down, b_down = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_dbg_down",
                    "item_id": dbg_item["id"],
                    "answer_text": "Explanation.",
                    "answer_code": "def ngram(s, n): return []",
                }
            ).encode("utf-8"),
            deps_down,
        )
        self.assertEqual(s_down, 503)
        self.assertEqual(b_down["error"]["code"], "provider_unavailable")
        self.assertEqual(deps_down.submission_repository.count(), 0)
        self.assertEqual(len(llm_unused.calls), 0)

        # 6. Pure assertion_script rubric requires answer_code.
        pure_assertion_rubric = {
            "rubric_id": "rub_pure_assertion",
            "question_type": "code_debug",
            "total_points": 1.0,
            "criteria": [
                {
                    "id": "c_assert_only",
                    "name": "Assertions",
                    "criterion_type": "code_test",
                    "points": 1.0,
                    "evaluation_method": "assertion_script",
                    "expected_elements": ["Passes assertions."],
                }
            ],
        }
        deps_pure = build_dependencies(
            rubrics_dir=None,
            items={dbg_item["id"]: {**dbg_item, "rubric_id": "rub_pure_assertion"}},
            rubrics={"rub_pure_assertion": pure_assertion_rubric},
            sandbox=sandbox,
        )
        s_pure_bad, _ = handle_grade_payload(
            json.dumps(
                {
                    "student_id": "stu_pure_text",
                    "item_id": dbg_item["id"],
                    "answer_text": "Only prose",
                }
            ).encode("utf-8"),
            deps_pure,
        )
        self.assertEqual(s_pure_bad, 400)


if __name__ == "__main__":
    unittest.main()
