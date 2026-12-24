"""Static code verification and banned-pattern analysis for NLProf (Task 6.1).

Provides AST-based banned-pattern detection (dynamic evaluation, shell
execution, and network access) plus Ruff and Bandit subprocess integration for
``POST /v1/verify``.

Static analysis never executes submitted code and is only a first-line defense;
untrusted code execution still requires ``DockerPythonSandbox``.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Severity(str, Enum):
    """Severity levels defined by contracts/openapi.yaml for /v1/verify."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VerifyKind(str, Enum):
    """Supported content kinds for /v1/verify."""

    CODE = "code"
    ANSWER = "answer"


class VerifierError(Exception):
    """Base error for static verification failures."""


class VerifierToolUnavailableError(VerifierError):
    """Raised when a required static-analysis binary (Ruff or Bandit) is missing."""


class VerifierToolTimeoutError(VerifierError, TimeoutError):
    """Raised when Ruff or Bandit exceeds the configured subprocess timeout."""


class VerifierToolExecutionError(VerifierError):
    """Raised when Ruff or Bandit fails unexpectedly or emits unparseable output."""


@dataclass(frozen=True)
class VerifierConfig:
    """Configuration for static analysis subprocess execution."""

    ruff_bin: str = "ruff"
    bandit_bin: str = "bandit"
    timeout_seconds: float = 10.0
    require_tools: bool = True

    def __post_init__(self) -> None:
        if not self.ruff_bin or not self.ruff_bin.strip():
            raise ValueError("ruff_bin must be a non-empty string")
        if not self.bandit_bin or not self.bandit_bin.strip():
            raise ValueError("bandit_bin must be a non-empty string")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


@dataclass(frozen=True)
class VerificationIssue:
    """Single verification issue conforming to OpenAPI /v1/verify issue schema."""

    rule: str
    severity: Severity
    line: int | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rule": self.rule,
            "severity": self.severity.value,
        }
        if self.line is not None:
            payload["line"] = self.line
        return payload


@dataclass(frozen=True)
class VerificationResult:
    """Response payload for /v1/verify."""

    ok: bool
    issues: tuple[VerificationIssue, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "issues": [issue.to_dict() for issue in self.issues],
        }


_BANNED_NETWORK_MODULES = frozenset(
    {
        "socket",
        "requests",
        "urllib",
        "urllib3",
        "http",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "paramiko",
        "websockets",
    }
)

_BANNED_BUILTIN_CALLS: dict[str, tuple[str, Severity]] = {
    "eval": ("BANNED_PATTERN_EVAL", Severity.HIGH),
    "exec": ("BANNED_PATTERN_EXEC", Severity.HIGH),
    "compile": ("BANNED_PATTERN_COMPILE", Severity.MEDIUM),
    "__import__": ("BANNED_PATTERN_DYNAMIC_IMPORT", Severity.HIGH),
}

_BANNED_QUALIFIED_CALLS: dict[str, tuple[str, Severity]] = {
    "os.system": ("BANNED_PATTERN_OS_SYSTEM", Severity.HIGH),
    "os.popen": ("BANNED_PATTERN_OS_POPEN", Severity.HIGH),
    "os.spawnl": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnle": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnlp": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnlpe": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnv": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnve": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnvp": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.spawnvpe": ("BANNED_PATTERN_OS_SPAWN", Severity.HIGH),
    "os.execl": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execle": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execlp": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execlpe": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execv": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execve": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execvp": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "os.execvpe": ("BANNED_PATTERN_OS_EXEC", Severity.HIGH),
    "subprocess.run": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.Popen": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.call": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.check_call": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.check_output": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.getoutput": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "subprocess.getstatusoutput": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "importlib.import_module": ("BANNED_PATTERN_DYNAMIC_IMPORT", Severity.HIGH),
    "pty.spawn": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "asyncio.create_subprocess_shell": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "asyncio.create_subprocess_exec": ("BANNED_PATTERN_SUBPROCESS", Severity.HIGH),
    "socket.socket": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "socket.create_connection": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "socket.create_server": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "requests.get": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "requests.post": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "requests.put": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "requests.delete": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "requests.request": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "urllib.request.urlopen": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "http.client.HTTPConnection": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "http.client.HTTPSConnection": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "httpx.get": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "httpx.post": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "httpx.Client": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
    "httpx.AsyncClient": ("BANNED_PATTERN_NETWORK", Severity.HIGH),
}

_NETWORK_METHOD_NAMES = frozenset({"connect", "connect_ex", "sendall", "sendto", "urlopen", "request", "getresponse"})


def _resolve_attribute_chain(node: ast.AST) -> list[str] | None:
    """Resolve nested Attribute/Name AST nodes into a dotted name part list."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        parent = _resolve_attribute_chain(node.value)
        if parent is not None:
            return [*parent, node.attr]
    return None


def _is_banned_network_module(module_path: str) -> bool:
    """Return True if a module path targets a banned networking package."""
    root = module_path.split(".", 1)[0]
    if root == "http":
        return module_path == "http" or module_path.startswith("http.client") or module_path.startswith("http.server")
    return root in _BANNED_NETWORK_MODULES


class _BannedPatternVisitor(ast.NodeVisitor):
    """AST visitor detecting banned evaluation, shell execution, and network patterns."""

    def __init__(self) -> None:
        self.issues: list[VerificationIssue] = []
        self._module_aliases: dict[str, str] = {}
        self._symbol_aliases: dict[str, str] = {}
        self._network_vars: set[str] = set()

    def _add(self, rule: str, severity: Severity, line: int, message: str) -> None:
        self.issues.append(VerificationIssue(rule=rule, severity=severity, line=line, message=message))

    def _resolve_qualified_name(self, parts: list[str]) -> str:
        head = parts[0]
        if len(parts) == 1 and head in self._symbol_aliases:
            return self._symbol_aliases[head]
        if head in self._module_aliases:
            mapped_head = self._module_aliases[head]
            if len(parts) == 1:
                return mapped_head
            return f"{mapped_head}.{'.'.join(parts[1:])}"
        return ".".join(parts)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            mod_name = alias.name
            bound_name = alias.asname or mod_name.split(".", 1)[0]
            if alias.asname:
                self._module_aliases[bound_name] = mod_name
            else:
                # `import urllib.request` binds `urllib` in scope
                self._module_aliases[bound_name] = mod_name.split(".", 1)[0]

            if _is_banned_network_module(mod_name):
                self._add(
                    "BANNED_PATTERN_NETWORK",
                    Severity.HIGH,
                    node.lineno,
                    f"Banned network module import '{mod_name}'.",
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod_name = node.module or ""
        if mod_name and _is_banned_network_module(mod_name):
            self._add(
                "BANNED_PATTERN_NETWORK",
                Severity.HIGH,
                node.lineno,
                f"Banned network module import from '{mod_name}'.",
            )

        for alias in node.names:
            bound_name = alias.asname or alias.name
            full_target = f"{mod_name}.{alias.name}" if mod_name else alias.name
            self._symbol_aliases[bound_name] = full_target

            if _is_banned_network_module(full_target):
                self._add(
                    "BANNED_PATTERN_NETWORK",
                    Severity.HIGH,
                    node.lineno,
                    f"Banned network import '{full_target}'.",
                )
            elif full_target in _BANNED_QUALIFIED_CALLS:
                rule, severity = _BANNED_QUALIFIED_CALLS[full_target]
                self._add(rule, severity, node.lineno, f"Banned import '{full_target}'.")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Call):
            parts = _resolve_attribute_chain(node.value.func)
            if parts is not None:
                qualified = self._resolve_qualified_name(parts)
                if _is_banned_network_module(qualified):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self._network_vars.add(target.id)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        parts = _resolve_attribute_chain(node.func)
        if parts is not None:
            qualified = self._resolve_qualified_name(parts)
            # Handle `builtins.eval(...)` / `from builtins import eval as e`
            if qualified.startswith("builtins."):
                builtin_name = qualified.split(".", 1)[1]
                if builtin_name in _BANNED_BUILTIN_CALLS:
                    rule, severity = _BANNED_BUILTIN_CALLS[builtin_name]
                    self._add(rule, severity, node.lineno, f"Banned call '{qualified}()'.")
            elif len(parts) == 1 and qualified in _BANNED_BUILTIN_CALLS:
                rule, severity = _BANNED_BUILTIN_CALLS[qualified]
                self._add(rule, severity, node.lineno, f"Banned call '{qualified}()'.")
            elif qualified in _BANNED_QUALIFIED_CALLS:
                rule, severity = _BANNED_QUALIFIED_CALLS[qualified]
                self._add(rule, severity, node.lineno, f"Banned call '{qualified}()'.")
            elif len(parts) >= 2 and (parts[0] in self._network_vars or _is_banned_network_module(qualified)):
                if parts[-1] in _NETWORK_METHOD_NAMES or _is_banned_network_module(qualified):
                    self._add(
                        "BANNED_PATTERN_NETWORK",
                        Severity.HIGH,
                        node.lineno,
                        f"Banned network operation '{qualified}()'.",
                    )

        self.generic_visit(node)


def detect_banned_patterns(source: str) -> list[VerificationIssue]:
    """Run static AST analysis to detect eval, os.system, and network patterns."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [
            VerificationIssue(
                rule="SYNTAX_ERROR",
                severity=Severity.HIGH,
                line=exc.lineno or 1,
                message=f"Invalid Python syntax: {exc.msg}",
            )
        ]

    visitor = _BannedPatternVisitor()
    visitor.visit(tree)
    return visitor.issues


def _resolve_tool_executable(configured_bin: str) -> str:
    """Locate a CLI executable next to the active Python interpreter or on PATH.

    For bare executable names (no path separator), checks the active
    interpreter's un-resolved environment directory (and Windows ``Scripts``)
    before ``shutil.which()`` so an unactivated virtual environment uses its own
    pinned tools rather than an unrelated system binary on ``PATH``, then falls
    back to ``PATH`` and the resolved interpreter directory.
    """
    has_sep = os.sep in configured_bin or (os.altsep is not None and os.altsep in configured_bin)
    if has_sep:
        if Path(configured_bin).is_file():
            return configured_bin
        found = shutil.which(configured_bin)
        if found:
            return found
        raise VerifierToolUnavailableError(
            f"Required static analysis tool '{configured_bin}' is not installed or not on PATH."
        )

    raw_py_dir = Path(sys.executable).parent
    for search_dir in (raw_py_dir, raw_py_dir / "Scripts"):
        for suffix in ("", ".exe"):
            candidate = search_dir / f"{configured_bin}{suffix}"
            if candidate.is_file():
                return str(candidate)

    found = shutil.which(configured_bin)
    if found:
        return found

    if Path(configured_bin).is_file():
        return configured_bin

    resolved_py_dir = Path(sys.executable).resolve().parent
    if resolved_py_dir != raw_py_dir:
        for search_dir in (resolved_py_dir, resolved_py_dir / "Scripts"):
            for suffix in ("", ".exe"):
                candidate = search_dir / f"{configured_bin}{suffix}"
                if candidate.is_file():
                    return str(candidate)

    raise VerifierToolUnavailableError(
        f"Required static analysis tool '{configured_bin}' is not installed or not on PATH."
    )


def _map_ruff_severity(code: str) -> Severity:
    """Map Ruff rule prefixes to OpenAPI severity levels."""
    upper = code.upper()
    if upper.startswith(("S", "E9", "F82", "BLE")):
        return Severity.HIGH
    if upper.startswith(("F", "B", "ASYNC")):
        return Severity.MEDIUM
    return Severity.LOW


def _map_bandit_severity(raw_severity: Any) -> Severity:
    """Map Bandit issue_severity strings to OpenAPI Severity."""
    val = str(raw_severity or "").strip().lower()
    if val == "high":
        return Severity.HIGH
    if val == "medium":
        return Severity.MEDIUM
    return Severity.LOW


def run_ruff_check(file_path: Path, config: VerifierConfig) -> list[VerificationIssue]:
    """Execute Ruff on ``file_path`` with ``shell=False`` and parse JSON findings."""
    executable = _resolve_tool_executable(config.ruff_bin)
    cmd = [executable, "check", "--output-format", "json", "--no-cache", str(file_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VerifierToolUnavailableError(f"Ruff executable '{executable}' could not be executed.") from exc
    except subprocess.TimeoutExpired as exc:
        raise VerifierToolTimeoutError(f"Ruff timed out after {config.timeout_seconds}s.") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise VerifierToolExecutionError(f"Ruff execution failed: {exc}") from exc

    stdout = (proc.stdout or "").strip()
    if proc.returncode == 0 and not stdout:
        return []

    if not stdout:
        raise VerifierToolExecutionError(f"Ruff failed with exit code {proc.returncode} and produced no JSON output.")

    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VerifierToolExecutionError(f"Ruff returned invalid JSON output: {exc}") from exc

    if not isinstance(parsed, list):
        raise VerifierToolExecutionError("Ruff JSON output must be a list of findings.")

    issues: list[VerificationIssue] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "SYNTAX")
        loc = item.get("location") if isinstance(item.get("location"), dict) else {}
        row = loc.get("row")
        line = int(row) if isinstance(row, int) and row > 0 else 1
        msg = str(item.get("message") or "")
        issues.append(
            VerificationIssue(
                rule=f"RUFF_{code}",
                severity=_map_ruff_severity(code),
                line=line,
                message=msg,
            )
        )
    return issues


def run_bandit_check(file_path: Path, config: VerifierConfig) -> list[VerificationIssue]:
    """Execute Bandit on ``file_path`` with ``shell=False`` and parse JSON findings."""
    executable = _resolve_tool_executable(config.bandit_bin)
    cmd = [executable, "-f", "json", "-q", str(file_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds,
            shell=False,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VerifierToolUnavailableError(f"Bandit executable '{executable}' could not be executed.") from exc
    except subprocess.TimeoutExpired as exc:
        raise VerifierToolTimeoutError(f"Bandit timed out after {config.timeout_seconds}s.") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise VerifierToolExecutionError(f"Bandit execution failed: {exc}") from exc

    stdout = (proc.stdout or "").strip()
    if not stdout:
        if proc.returncode == 0:
            return []
        raise VerifierToolExecutionError(f"Bandit failed with exit code {proc.returncode} and produced no JSON output.")

    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VerifierToolExecutionError(f"Bandit returned invalid JSON output: {exc}") from exc

    if not isinstance(parsed, dict) or not isinstance(parsed.get("results"), list):
        raise VerifierToolExecutionError("Bandit JSON output must contain a 'results' list.")

    issues: list[VerificationIssue] = []
    for item in parsed["results"]:
        if not isinstance(item, dict):
            continue
        test_id = str(item.get("test_id") or "UNKNOWN")
        line_raw = item.get("line_number")
        line = int(line_raw) if isinstance(line_raw, int) and line_raw > 0 else 1
        issues.append(
            VerificationIssue(
                rule=f"BANDIT_{test_id}",
                severity=_map_bandit_severity(item.get("issue_severity")),
                line=line,
                message=str(item.get("issue_text") or ""),
            )
        )
    return issues


class CodeVerifier:
    """Coordinates static code verification (banned patterns, Ruff, Bandit)."""

    def __init__(self, config: VerifierConfig | None = None) -> None:
        self.config = config or VerifierConfig()

    def verify(self, content: str, kind: VerifyKind | str) -> VerificationResult:
        """Verify submitted ``code`` or ``answer`` content without executing it."""
        if not isinstance(content, str):
            raise TypeError("content must be a string")

        resolved_kind = kind if isinstance(kind, VerifyKind) else VerifyKind(kind)

        if resolved_kind == VerifyKind.ANSWER:
            # Task 6.1 performs only structural non-empty validation for `kind="answer"`.
            # Semantic answer guarding (off-course refusal / rubric alignment) belongs to Task 6.2.
            if not content.strip():
                return VerificationResult(
                    ok=False,
                    issues=(
                        VerificationIssue(
                            rule="EMPTY_ANSWER",
                            severity=Severity.LOW,
                            line=1,
                            message="Answer content must not be empty.",
                        ),
                    ),
                )
            return VerificationResult(ok=True, issues=())

        if not content.strip():
            return VerificationResult(
                ok=False,
                issues=(
                    VerificationIssue(
                        rule="EMPTY_CODE",
                        severity=Severity.LOW,
                        line=1,
                        message="Code content must not be empty.",
                    ),
                ),
            )

        issues: list[VerificationIssue] = []
        issues.extend(detect_banned_patterns(content))

        fd, raw_path = tempfile.mkstemp(prefix="nlprof_verify_", suffix=".py")
        tmp_path = Path(raw_path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)

            for runner in (run_ruff_check, run_bandit_check):
                try:
                    issues.extend(runner(tmp_path, self.config))
                except VerifierToolUnavailableError:
                    if self.config.require_tools:
                        raise
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

        deduped: list[VerificationIssue] = []
        seen: set[tuple[str, Severity, int | None]] = set()
        for issue in issues:
            key = (issue.rule, issue.severity, issue.line)
            if key not in seen:
                seen.add(key)
                deduped.append(issue)

        return VerificationResult(ok=len(deduped) == 0, issues=tuple(deduped))
