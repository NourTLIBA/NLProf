"""Unit, mocked-tool, and OpenAPI contract tests for Task 6.1 (/v1/verify)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from app import (  # noqa: E402
    build_dependencies,
    create_http_handler,
    create_http_server,
    handle_verify_payload,
)
from code_verifier import (  # noqa: E402
    CodeVerifier,
    Severity,
    VerifierConfig,
    VerifierToolExecutionError,
    VerifierToolTimeoutError,
    VerifierToolUnavailableError,
    detect_banned_patterns,
)


def _load_openapi_verify_response_schema() -> dict[str, Any]:
    spec_path = REPO_ROOT / "contracts" / "openapi.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    schema = spec["paths"]["/v1/verify"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
        return spec["components"]["schemas"][ref.split("/")[-1]]
    return schema


def _mock_clean_tools(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    executable = Path(cmd[0]).name.lower()
    if "ruff" in executable:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="[]", stderr="")
    if "bandit" in executable:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout='{"results": [], "errors": []}', stderr="")
    raise AssertionError(f"Unexpected tool command: {cmd}")


class TestBannedPatternDetection(unittest.TestCase):
    """AST-based banned-pattern detection tests."""

    def test_eval_and_exec_detected_with_accurate_lines(self) -> None:
        code = "x = 1\ny = eval('1 + 1')\nexec('z = 2')\n"
        issues = detect_banned_patterns(code)
        rules_lines = [(i.rule, i.severity, i.line) for i in issues]
        self.assertIn(("BANNED_PATTERN_EVAL", Severity.HIGH, 2), rules_lines)
        self.assertIn(("BANNED_PATTERN_EXEC", Severity.HIGH, 3), rules_lines)

    def test_os_system_and_aliased_imports_detected(self) -> None:
        code = (
            "import os as operating_system\n"
            "from os import system as run_cmd\n"
            "operating_system.system('echo hi')\n"
            "run_cmd('ls')\n"
        )
        issues = detect_banned_patterns(code)
        system_issues = [i for i in issues if i.rule == "BANNED_PATTERN_OS_SYSTEM"]
        lines = sorted(i.line for i in system_issues if i.line is not None)
        self.assertEqual(lines, [2, 3, 4])

    def test_network_imports_and_calls_detected(self) -> None:
        code = (
            "import socket as sock\n"
            "import requests\n"
            "import urllib.request\n"
            "from http.client import HTTPConnection\n"
            "import httpx\n"
            "s = sock.socket()\n"
            "s.connect(('1.1.1.1', 80))\n"
            "requests.get('https://example.com')\n"
            "urllib.request.urlopen('https://example.com')\n"
            "conn = HTTPConnection('example.com')\n"
            "conn.request('GET', '/')\n"
            "httpx.get('https://example.com')\n"
        )
        issues = detect_banned_patterns(code)
        self.assertTrue(all(i.rule == "BANNED_PATTERN_NETWORK" for i in issues))
        lines = {i.line for i in issues}
        for expected_line in range(1, 13):
            self.assertIn(expected_line, lines)

    def test_harmless_names_comments_and_strings_not_flagged(self) -> None:
        code = (
            "# eval('x') and os.system('ls') and import socket\n"
            "eval_score = 0.95\n"
            "network_loss = 0.05\n"
            'msg = "Never call eval() or os.system() or requests.get()"\n'
            "def evaluate_network(values):\n"
            "    return sum(values) / len(values)\n"
        )
        issues = detect_banned_patterns(code)
        self.assertEqual(issues, [])

    def test_dynamic_import_pty_and_asyncio_subprocess_detected(self) -> None:
        code = (
            "import importlib\n"
            "import pty as pseudo_tty\n"
            "import asyncio\n"
            "from importlib import import_module\n"
            "mod = importlib.import_module('os')\n"
            "mod2 = import_module('socket')\n"
            "pseudo_tty.spawn('/bin/sh')\n"
            "asyncio.create_subprocess_shell('id')\n"
            "asyncio.create_subprocess_exec('/bin/id')\n"
        )
        issues = detect_banned_patterns(code)
        rules_by_line = {(i.line, i.rule, i.severity) for i in issues}
        self.assertIn((4, "BANNED_PATTERN_DYNAMIC_IMPORT", Severity.HIGH), rules_by_line)
        self.assertIn((5, "BANNED_PATTERN_DYNAMIC_IMPORT", Severity.HIGH), rules_by_line)
        self.assertIn((6, "BANNED_PATTERN_DYNAMIC_IMPORT", Severity.HIGH), rules_by_line)
        self.assertIn((7, "BANNED_PATTERN_SUBPROCESS", Severity.HIGH), rules_by_line)
        self.assertIn((8, "BANNED_PATTERN_SUBPROCESS", Severity.HIGH), rules_by_line)
        self.assertIn((9, "BANNED_PATTERN_SUBPROCESS", Severity.HIGH), rules_by_line)


class TestRuffAndBanditIntegration(unittest.TestCase):
    """Tests for Ruff and Bandit subprocess execution, parsing, and failure handling."""

    def setUp(self) -> None:
        self.verifier = CodeVerifier(VerifierConfig(ruff_bin="ruff", bandit_bin="bandit", timeout_seconds=5.0))

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch("code_verifier.subprocess.run", side_effect=_mock_clean_tools)
    def test_clean_code_passes(self, mock_run: Any, mock_resolve: Any) -> None:
        result = self.verifier.verify("def add(a: int, b: int) -> int:\n    return a + b\n", "code")
        self.assertTrue(result.ok)
        self.assertEqual(result.issues, ())
        self.assertEqual(mock_run.call_count, 2)

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch("code_verifier.subprocess.run")
    def test_ruff_and_bandit_findings_converted_without_temp_paths(self, mock_run: Any, mock_resolve: Any) -> None:
        ruff_json = json.dumps(
            [
                {
                    "code": "F401",
                    "message": "`unused` imported but unused",
                    "filename": "/tmp/nlprof_verify_secret.py",
                    "location": {"row": 1, "column": 8},
                }
            ]
        )
        bandit_json = json.dumps(
            {
                "results": [
                    {
                        "test_id": "B105",
                        "issue_severity": "MEDIUM",
                        "line_number": 2,
                        "filename": "/tmp/nlprof_verify_secret.py",
                        "issue_text": "Possible hardcoded password.",
                    }
                ],
                "errors": [],
            }
        )
        mock_run.side_effect = [
            subprocess.CompletedProcess(args=["ruff"], returncode=1, stdout=ruff_json, stderr=""),
            subprocess.CompletedProcess(args=["bandit"], returncode=1, stdout=bandit_json, stderr=""),
        ]

        result = self.verifier.verify("import math\ntoken = 'abc'\n", "code")
        self.assertFalse(result.ok)
        payload = result.to_dict()
        self.assertEqual(
            payload["issues"],
            [
                {"rule": "RUFF_F401", "severity": "medium", "line": 1},
                {"rule": "BANDIT_B105", "severity": "medium", "line": 2},
            ],
        )
        self.assertNotIn("nlprof_verify", json.dumps(payload))

    @patch("code_verifier.shutil.which", return_value=None)
    def test_missing_executables_raise_unavailable_error(self, mock_which: Any) -> None:
        with patch("code_verifier.Path.is_file", return_value=False):
            with self.assertRaises(VerifierToolUnavailableError):
                self.verifier.verify("x = 1\n", "code")

    def test_tool_resolution_activated_and_unactivated_symlinked_venv(self) -> None:
        import os
        import tempfile

        from code_verifier import _resolve_tool_executable

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            real_bin = tmp_path / "sys_bin"
            venv_bin = tmp_path / "venv" / "bin"
            real_bin.mkdir(parents=True)
            venv_bin.mkdir(parents=True)

            real_py = real_bin / "python3.12"
            real_py.write_text("#!/bin/sh\n", encoding="utf-8")
            venv_py = venv_bin / "python"
            try:
                venv_py.symlink_to(real_py)
            except OSError:
                # On Windows without symlink privileges, fall back to a regular file
                venv_py.write_text("#!/bin/sh\n", encoding="utf-8")

            venv_ruff = venv_bin / "ruff"
            venv_ruff.write_text("#!/bin/sh\n", encoding="utf-8")
            venv_ruff.chmod(0o755)

            sys_ruff = real_bin / "ruff"
            sys_ruff.write_text("#!/bin/sh\n", encoding="utf-8")
            sys_ruff.chmod(0o755)

            sys_bandit = real_bin / "bandit"
            sys_bandit.write_text("#!/bin/sh\n", encoding="utf-8")
            sys_bandit.chmod(0o755)

            # 1. Unactivated venv with completely clean PATH finds tool next to symlinked sys.executable
            with (
                patch.dict(os.environ, {"PATH": ""}, clear=False),
                patch("code_verifier.sys.executable", str(venv_py)),
                patch("code_verifier.shutil.which", return_value=None),
            ):
                resolved = _resolve_tool_executable("ruff")
                self.assertEqual(Path(resolved), venv_ruff)

            # 2. Unactivated venv prefers its own executable over an unrelated system executable on PATH
            with (
                patch("code_verifier.sys.executable", str(venv_py)),
                patch("code_verifier.shutil.which", return_value=str(sys_ruff)),
            ):
                resolved = _resolve_tool_executable("ruff")
                self.assertEqual(Path(resolved), venv_ruff)

            # 3. Activated/PATH tool is used when tool is not in the active interpreter directory
            with (
                patch("code_verifier.sys.executable", str(venv_py)),
                patch("code_verifier.shutil.which", return_value=str(sys_bandit)),
            ):
                self.assertEqual(_resolve_tool_executable("bandit"), str(sys_bandit))

            # 4. Resolved-interpreter fallback finds tool next to symlink target when absent from venv & PATH
            if venv_py.is_symlink():
                with (
                    patch.dict(os.environ, {"PATH": ""}, clear=False),
                    patch("code_verifier.sys.executable", str(venv_py)),
                    patch("code_verifier.shutil.which", return_value=None),
                ):
                    self.assertEqual(Path(_resolve_tool_executable("bandit")), sys_bandit)

            # 5. Missing tool in clean PATH still raises VerifierToolUnavailableError
            with (
                patch.dict(os.environ, {"PATH": ""}, clear=False),
                patch("code_verifier.sys.executable", str(venv_py)),
                patch("code_verifier.shutil.which", return_value=None),
                self.assertRaises(VerifierToolUnavailableError),
            ):
                _resolve_tool_executable("nonexistent_tool_xyz")

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch(
        "code_verifier.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["ruff"], timeout=5.0),
    )
    def test_tool_timeout_raises_timeout_error(self, mock_run: Any, mock_resolve: Any) -> None:
        with self.assertRaises(VerifierToolTimeoutError):
            self.verifier.verify("x = 1\n", "code")

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch("code_verifier.subprocess.run")
    def test_malformed_source_and_tool_failure(self, mock_run: Any, mock_resolve: Any) -> None:
        # Malformed source with valid Ruff/Bandit JSON error reports -> SYNTAX_ERROR returned cleanly
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                args=["ruff"],
                returncode=1,
                stdout=json.dumps([{"code": None, "message": "SyntaxError", "location": {"row": 1}}]),
                stderr="",
            ),
            subprocess.CompletedProcess(
                args=["bandit"],
                returncode=0,
                stdout=json.dumps({"results": [], "errors": [{"reason": "syntax error"}]}),
                stderr="",
            ),
        ]
        res = self.verifier.verify("def broken(:\n", "code")
        self.assertFalse(res.ok)
        self.assertTrue(any(i.rule == "SYNTAX_ERROR" and i.line == 1 for i in res.issues))

        # Invalid JSON from tool -> VerifierToolExecutionError
        mock_run.side_effect = [
            subprocess.CompletedProcess(args=["ruff"], returncode=2, stdout="not-json", stderr="boom")
        ]
        with self.assertRaises(VerifierToolExecutionError):
            self.verifier.verify("x = 1\n", "code")


class TestVerifyAPIEndpoint(unittest.TestCase):
    """Contract and HTTP API tests for POST /v1/verify."""

    def setUp(self) -> None:
        self.response_validator = Draft202012Validator(_load_openapi_verify_response_schema())

    def _assert_matches_openapi(self, payload: dict[str, Any]) -> None:
        errors = list(self.response_validator.iter_errors(payload))
        self.assertEqual(errors, [], f"OpenAPI /v1/verify response validation failed: {errors}")

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch("code_verifier.subprocess.run", side_effect=_mock_clean_tools)
    def test_valid_code_clean_and_flagged(self, mock_run: Any, mock_resolve: Any) -> None:
        deps = build_dependencies(rubrics_dir=None)

        status_ok, body_ok = handle_verify_payload(
            json.dumps({"content": "def sq(x):\n    return x * x\n", "kind": "code"}).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertTrue(body_ok["ok"])
        self.assertEqual(body_ok["issues"], [])

        status_bad, body_bad = handle_verify_payload(
            json.dumps(
                {
                    "content": "import os\nx = eval('1')\nos.system('id')\n",
                    "kind": "code",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_bad, 200)
        self._assert_matches_openapi(body_bad)
        self.assertFalse(body_bad["ok"])
        self.assertEqual(
            [i["rule"] for i in body_bad["issues"]],
            ["BANNED_PATTERN_EVAL", "BANNED_PATTERN_OS_SYSTEM"],
        )

    def test_valid_answer_and_empty_answer_do_not_invoke_code_tools(self) -> None:
        deps = build_dependencies(rubrics_dir=None)

        # Even if prose mentions eval() or os.system(), prose is not Python AST/Ruff/Bandit checked
        status_ok, body_ok = handle_verify_payload(
            json.dumps(
                {
                    "content": "In Python, avoid eval() and os.system() for untrusted input.",
                    "kind": "answer",
                }
            ).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_ok, 200)
        self._assert_matches_openapi(body_ok)
        self.assertTrue(body_ok["ok"])
        self.assertEqual(body_ok["issues"], [])

        status_empty, body_empty = handle_verify_payload(
            json.dumps({"content": "   ", "kind": "answer"}).encode("utf-8"),
            deps,
        )
        self.assertEqual(status_empty, 200)
        self._assert_matches_openapi(body_empty)
        self.assertFalse(body_empty["ok"])
        self.assertEqual(body_empty["issues"][0]["rule"], "EMPTY_ANSWER")

    def test_missing_tools_return_503_not_false_clean(self) -> None:
        deps = build_dependencies(
            rubrics_dir=None,
            code_verifier=CodeVerifier(VerifierConfig(ruff_bin="nonexistent-ruff", bandit_bin="nonexistent-bandit")),
        )
        status, body = handle_verify_payload(
            json.dumps({"content": "x = 1\n", "kind": "code"}).encode("utf-8"),
            deps,
        )
        self.assertEqual(status, 503)
        self.assertEqual(body["error"]["code"], "provider_unavailable")

    def test_request_validation_errors(self) -> None:
        deps = build_dependencies(rubrics_dir=None)

        cases: list[bytes] = [
            b"{invalid json",
            json.dumps(["not", "an", "object"]).encode("utf-8"),
            json.dumps({"kind": "code"}).encode("utf-8"),
            json.dumps({"content": "x = 1"}).encode("utf-8"),
            json.dumps({"content": "x = 1", "kind": "sql"}).encode("utf-8"),
            json.dumps({"content": 123, "kind": "code"}).encode("utf-8"),
            json.dumps({"content": "x = 1", "kind": 42}).encode("utf-8"),
        ]
        for raw in cases:
            status, body = handle_verify_payload(raw, deps)
            self.assertEqual(status, 400)
            self.assertEqual(body["error"]["code"], "bad_request")

    def test_http_handler_oversized_body_and_unknown_route(self) -> None:
        deps = build_dependencies(rubrics_dir=None)
        handler_cls = create_http_handler(deps)

        def _dispatch(path: str, body: bytes, headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
            handler = handler_cls.__new__(handler_cls)
            handler.path = path
            handler.command = "POST"
            handler.request_version = "HTTP/1.1"
            handler.rfile = io.BytesIO(body)
            handler.wfile = io.BytesIO()
            msg = Message()
            for k, v in headers.items():
                msg[k] = v
            handler.headers = msg
            recorded: dict[str, Any] = {"status": None}
            handler.send_response = lambda code, message=None: recorded.__setitem__("status", code)  # type: ignore[method-assign]
            handler.send_header = lambda k, v: None  # type: ignore[method-assign]
            handler.end_headers = lambda: None  # type: ignore[method-assign]
            handler.do_POST()
            return recorded["status"], json.loads(handler.wfile.getvalue().decode("utf-8"))

        status_413, body_413 = _dispatch("/v1/verify", b"{}", {"Content-Length": "2000000"})
        self.assertEqual(status_413, 413)
        self.assertEqual(body_413["error"]["code"], "payload_too_large")

        status_404, _ = _dispatch("/v1/nonexistent", b"{}", {"Content-Length": "2"})
        self.assertEqual(status_404, 404)

    @patch("code_verifier._resolve_tool_executable", side_effect=lambda b: b)
    @patch("code_verifier.subprocess.run", side_effect=_mock_clean_tools)
    def test_live_http_server_verify_roundtrip(self, mock_run: Any, mock_resolve: Any) -> None:
        deps = build_dependencies(rubrics_dir=None)
        try:
            server = create_http_server(deps, host="127.0.0.1", port=0)
        except PermissionError as exc:
            self.skipTest(f"Local TCP socket bind blocked by environment: {exc}")

        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            payload = json.dumps({"content": "eval('1+1')\n", "kind": "code"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/verify",
                data=payload,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    self._assert_matches_openapi(body)
                    self.assertFalse(body["ok"])
                    self.assertEqual(body["issues"][0]["rule"], "BANNED_PATTERN_EVAL")
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest(f"Local TCP loopback blocked by environment: {exc.reason}")
                raise
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
