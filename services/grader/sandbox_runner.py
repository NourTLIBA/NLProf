"""Sandboxed Python code execution runner using hardened Docker containers."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

DEFAULT_MAX_CONCURRENT_CONTAINERS = 4
DEFAULT_QUEUE_TIMEOUT_SECONDS = 15.0

ENV_SANDBOX_MAX_CONCURRENCY = "NLPROF_SANDBOX_MAX_CONCURRENCY"
ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS = "NLPROF_SANDBOX_QUEUE_TIMEOUT_SECONDS"


class ExecutionStatus(str, Enum):
    """High-level outcome classification for a sandboxed Python execution."""

    SUCCESS = "success"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    TIMEOUT = "timeout"
    RESOURCE_LIMIT = "resource_limit"
    SANDBOX_ERROR = "sandbox_error"


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration for Docker-based Python code execution."""

    image: str = "nlprof-python-sandbox:latest"
    timeout_seconds: float = 3.0
    startup_grace_seconds: float = 5.0
    memory_limit: str = "128m"
    cpus: str = "0.5"
    pids_limit: int = 32
    max_output_bytes: int = 65536
    tmpfs_size: str = "16m"
    docker_bin: str = "docker"
    max_concurrent_containers: int = DEFAULT_MAX_CONCURRENT_CONTAINERS
    queue_timeout_seconds: float = DEFAULT_QUEUE_TIMEOUT_SECONDS


def build_sandbox_config_from_env() -> SandboxConfig:
    """Build a ``SandboxConfig`` honoring concurrency environment variables."""
    raw_max = os.environ.get(ENV_SANDBOX_MAX_CONCURRENCY)
    if raw_max is None or not raw_max.strip():
        max_concurrent = DEFAULT_MAX_CONCURRENT_CONTAINERS
    else:
        try:
            max_concurrent = int(raw_max.strip())
        except ValueError as exc:
            raise ValueError(f"{ENV_SANDBOX_MAX_CONCURRENCY} must be a positive integer, got {raw_max!r}.") from exc
        if max_concurrent < 1:
            raise ValueError(f"{ENV_SANDBOX_MAX_CONCURRENCY} must be >= 1, got {max_concurrent}.")

    raw_queue_timeout = os.environ.get(ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS)
    if raw_queue_timeout is None or not raw_queue_timeout.strip():
        queue_timeout = DEFAULT_QUEUE_TIMEOUT_SECONDS
    else:
        try:
            queue_timeout = float(raw_queue_timeout.strip())
        except ValueError as exc:
            raise ValueError(
                f"{ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS} must be a non-negative finite number, got {raw_queue_timeout!r}."
            ) from exc
        if not math.isfinite(queue_timeout) or queue_timeout < 0:
            raise ValueError(
                f"{ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS} must be non-negative and finite, got {queue_timeout}."
            )

    return SandboxConfig(
        max_concurrent_containers=max_concurrent,
        queue_timeout_seconds=queue_timeout,
    )


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result returned by the sandboxed Python runner."""

    status: ExecutionStatus
    stdout: str
    stderr: str
    exit_code: int | None
    duration_ms: int
    timed_out: bool = False
    truncated: bool = False
    error_type: str | None = None
    error_message: str | None = None
    queue_wait_ms: int = 0


_SYNTAX_ERROR_RE = re.compile(r"^(SyntaxError|IndentationError|TabError):", re.MULTILINE)
_EXCEPTION_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Exit|Interrupt)):\s*(.*)$")
_STREAM_CHUNK_SIZE = 4096
_SUBMISSION_FILENAME = "_submission.py"
_IN_CONTAINER_TIMEOUT_EXIT_CODE = 124


def _build_timeout_wrapper(
    timeout_seconds: float,
    timeout_marker: str,
    script_filename: str = _SUBMISSION_FILENAME,
) -> str:
    """Build a minimal in-container supervisor enforcing the student execution budget.

    The supervisor runs inside the container (after Docker container creation,
    mount/cgroup setup, and interpreter startup), executes the student script in
    a dedicated process group, and forcefully kills that process group with
    SIGKILL if ``timeout_seconds`` is exceeded.
    """
    marker_lit = json.dumps(timeout_marker)
    script_lit = json.dumps(script_filename)
    return (
        "import os, signal, subprocess, sys\n"
        f"_TIMEOUT = {timeout_seconds!r}\n"
        f"_MARKER = {marker_lit}\n"
        f"_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), {script_lit})\n"
        "_CMD = [sys.executable, '-I', '-B', _SCRIPT]\n"
        "_KWARGS = {'start_new_session': True} if os.name == 'posix' else {}\n"
        "def _kill_group(proc):\n"
        "    if os.name == 'posix':\n"
        "        try:\n"
        "            os.killpg(proc.pid, signal.SIGKILL)\n"
        "            return\n"
        "        except ProcessLookupError:\n"
        "            return\n"
        "        except OSError:\n"
        "            pass\n"
        "    try:\n"
        "        proc.kill()\n"
        "    except OSError:\n"
        "        pass\n"
        "_proc = subprocess.Popen(_CMD, **_KWARGS)\n"
        "try:\n"
        "    _rc = _proc.wait(timeout=_TIMEOUT)\n"
        "except subprocess.TimeoutExpired:\n"
        "    _kill_group(_proc)\n"
        "    try:\n"
        "        _proc.wait(timeout=1.0)\n"
        "    except Exception:\n"
        "        pass\n"
        "    sys.stderr.write('\\n' + _MARKER + '\\n')\n"
        "    sys.stderr.flush()\n"
        f"    sys.exit({_IN_CONTAINER_TIMEOUT_EXIT_CODE})\n"
        "_kill_group(_proc)\n"
        "if _rc < 0:\n"
        "    sys.exit(128 + (-_rc))\n"
        "sys.exit(_rc)\n"
    )


def _strip_timeout_marker(stderr: str, marker: str) -> tuple[str, bool]:
    """Remove the internal in-container timeout sentinel from stderr if present."""
    token_with_leading = f"\n{marker}\n"
    if token_with_leading in stderr:
        return stderr.replace(token_with_leading, "", 1), True
    token_plain = f"{marker}\n"
    if token_plain in stderr:
        return stderr.replace(token_plain, "", 1), True
    if marker in stderr:
        return stderr.replace(marker, "", 1), True
    return stderr, False


@dataclass
class _StreamCapture:
    """Bounded in-memory buffer for a single process output stream."""

    buffer: bytearray = field(default_factory=bytearray)
    exceeded: bool = False


def _read_chunk(stream: Any, chunk_size: int = _STREAM_CHUNK_SIZE) -> bytes:
    """Read a single available chunk from a process stream without over-buffering."""
    try:
        if hasattr(stream, "read1"):
            data = stream.read1(chunk_size)
        else:
            data = stream.read(chunk_size)
    except (OSError, ValueError):
        return b""

    if not data:
        return b""
    if isinstance(data, str):
        return data.encode("utf-8", errors="replace")
    return bytes(data)


def _consume_stream(
    stream: Any,
    capture: _StreamCapture,
    max_bytes: int,
    stop_event: threading.Event,
    output_exceeded_event: threading.Event,
    streams_done_event: threading.Event,
    wakeup_event: threading.Event,
    lock: threading.Lock,
    remaining_readers: list[int],
) -> None:
    """Read a stream incrementally, enforcing max_bytes in host memory."""
    try:
        while not stop_event.is_set():
            chunk = _read_chunk(stream)
            if not chunk:
                break

            remaining = max_bytes - len(capture.buffer)
            if len(chunk) > remaining:
                if remaining > 0:
                    capture.buffer.extend(chunk[:remaining])
                capture.exceeded = True
                output_exceeded_event.set()
                stop_event.set()
                wakeup_event.set()
                break

            capture.buffer.extend(chunk)
    finally:
        with lock:
            remaining_readers[0] -= 1
            if remaining_readers[0] == 0:
                streams_done_event.set()
                wakeup_event.set()


def _write_stdin(stream: Any, stdin_bytes: bytes) -> None:
    """Write stdin payload to the child process and close the pipe safely."""
    try:
        stream.write(stdin_bytes)
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
    """Best-effort closure of subprocess pipes after reader threads exit."""
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                if not getattr(pipe, "closed", False):
                    pipe.close()
            except (OSError, ValueError):
                pass


def _format_captured_output(capture: _StreamCapture, max_bytes: int) -> tuple[str, bool]:
    """Decode bounded stream capture and append truncation notice if exceeded."""
    text = bytes(capture.buffer).decode("utf-8", errors="replace")
    if not capture.exceeded:
        return text, False
    return f"{text}\n[output truncated to {max_bytes} bytes]", True


def _truncate_output(raw: bytes | str | None, max_bytes: int) -> tuple[str, bool]:
    """Decode process output and cap it at max_bytes."""
    if raw is None:
        return "", False
    if isinstance(raw, str):
        data = raw.encode("utf-8", errors="replace")
    else:
        data = raw

    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False

    clipped = data[:max_bytes].decode("utf-8", errors="replace")
    return f"{clipped}\n[output truncated to {max_bytes} bytes]", True


def _extract_python_error(stderr: str) -> tuple[str | None, str | None]:
    """Extract the final Python exception type and message from stderr, if present."""
    for line in reversed(stderr.splitlines()):
        match = _EXCEPTION_RE.match(line.strip())
        if match:
            return match.group(1), match.group(2)
    return None, None


class DockerPythonSandbox:
    """Executes untrusted Python source code inside an isolated Docker container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        if isinstance(self.config.max_concurrent_containers, bool) or not isinstance(
            self.config.max_concurrent_containers, int
        ):
            raise ValueError("max_concurrent_containers must be a positive integer")
        if self.config.max_concurrent_containers < 1:
            raise ValueError("max_concurrent_containers must be >= 1")
        if not math.isfinite(self.config.queue_timeout_seconds) or self.config.queue_timeout_seconds < 0:
            raise ValueError("queue_timeout_seconds must be non-negative and finite")
        self._semaphore = threading.BoundedSemaphore(self.config.max_concurrent_containers)
        self._state_lock = threading.Lock()
        self._active_containers = 0

    @property
    def active_containers(self) -> int:
        """Return the number of containers currently holding an execution permit."""
        with self._state_lock:
            return self._active_containers

    def is_docker_available(self) -> bool:
        """Return True if the Docker CLI is installed and the daemon responds."""
        if shutil.which(self.config.docker_bin) is None:
            return False
        try:
            proc = subprocess.run(
                [self.config.docker_bin, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
                shell=False,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def build_docker_command(
        self,
        submission_dir: Path,
        container_name: str,
        has_stdin: bool = False,
    ) -> list[str]:
        """Build the hardened `docker run` argument list (never uses a shell)."""
        cmd = [
            self.config.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--memory",
            self.config.memory_limit,
            "--memory-swap",
            self.config.memory_limit,
            "--cpus",
            self.config.cpus,
            "--pids-limit",
            str(self.config.pids_limit),
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_size}",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--user",
            "10001:10001",
            "-v",
            f"{submission_dir.resolve()}:/submission:ro",
        ]
        if has_stdin:
            cmd.append("-i")
        cmd.extend([self.config.image, "/submission/main.py"])
        return cmd

    def _force_remove_container(self, container_name: str) -> None:
        """Best-effort cleanup if a container is still running after timeout or output limit."""
        try:
            subprocess.run(
                [self.config.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                timeout=5,
                shell=False,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def _terminate_and_cleanup(
        self,
        proc: subprocess.Popen[bytes],
        container_name: str,
        reader_threads: list[threading.Thread],
        stdin_thread: threading.Thread | None,
    ) -> None:
        """Terminate the host docker process, remove the container, and join I/O threads."""
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass

        self._force_remove_container(container_name)

        for thread in reader_threads:
            thread.join(timeout=1.0)
        if stdin_thread is not None:
            stdin_thread.join(timeout=0.5)

        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            _close_pipes(proc)

    def run(
        self,
        code: str,
        stdin_data: str | None = None,
        timeout_seconds: float | None = None,
        queue_timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Execute Python source code inside a fresh, restricted Docker container.

        Enforces the configured concurrency cap via a ``BoundedSemaphore``.
        Stdout and stderr are streamed concurrently and each stream is bounded to
        ``config.max_output_bytes`` in host memory. If either stream exceeds the limit,
        the container is terminated and removed immediately.
        """
        if not isinstance(code, str):
            raise TypeError("code must be a string")

        effective_timeout = timeout_seconds if timeout_seconds is not None else self.config.timeout_seconds
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        if not math.isfinite(self.config.startup_grace_seconds) or self.config.startup_grace_seconds < 0:
            raise ValueError("startup_grace_seconds must be non-negative and finite")
        if self.config.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be positive")

        effective_queue_timeout = (
            queue_timeout_seconds if queue_timeout_seconds is not None else self.config.queue_timeout_seconds
        )
        if not math.isfinite(effective_queue_timeout) or effective_queue_timeout < 0:
            raise ValueError("queue_timeout_seconds must be non-negative and finite")

        queue_start = time.monotonic()
        acquired = self._semaphore.acquire(timeout=effective_queue_timeout)
        queue_wait_ms = int((time.monotonic() - queue_start) * 1000)

        if not acquired:
            return ExecutionResult(
                status=ExecutionStatus.SANDBOX_ERROR,
                stdout="",
                stderr="",
                exit_code=None,
                duration_ms=0,
                queue_wait_ms=queue_wait_ms,
                timed_out=False,
                truncated=False,
                error_type="SandboxCapacityError",
                error_message=(
                    f"Sandbox concurrency limit ({self.config.max_concurrent_containers}) reached; "
                    f"timed out waiting {effective_queue_timeout}s for an available container slot."
                ),
            )

        with self._state_lock:
            self._active_containers += 1
        try:
            return self._run_with_permit(
                code=code,
                stdin_data=stdin_data,
                effective_timeout=effective_timeout,
                queue_wait_ms=queue_wait_ms,
            )
        finally:
            with self._state_lock:
                self._active_containers -= 1
            self._semaphore.release()

    def _run_with_permit(
        self,
        *,
        code: str,
        stdin_data: str | None,
        effective_timeout: float,
        queue_wait_ms: int,
    ) -> ExecutionResult:
        """Execute a single container run while holding a concurrency permit."""
        host_timeout_seconds = effective_timeout + self.config.startup_grace_seconds
        container_name = f"nlprof-sandbox-{uuid.uuid4().hex[:12]}"
        timeout_marker = f"__NLPROF_TO_{uuid.uuid4().hex[:16]}__"
        start = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="nlprof_sub_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_path.chmod(0o755)
            submission_path = tmp_path / _SUBMISSION_FILENAME
            submission_path.write_text(code, encoding="utf-8")
            submission_path.chmod(0o644)

            script_path = tmp_path / "main.py"
            script_path.write_text(
                _build_timeout_wrapper(
                    timeout_seconds=effective_timeout,
                    timeout_marker=timeout_marker,
                    script_filename=_SUBMISSION_FILENAME,
                ),
                encoding="utf-8",
            )
            script_path.chmod(0o644)

            cmd = self.build_docker_command(
                submission_dir=tmp_path,
                container_name=container_name,
                has_stdin=stdin_data is not None,
            )
            stdin_bytes = stdin_data.encode("utf-8") if stdin_data is not None else None

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE if stdin_bytes is not None else None,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                )
            except FileNotFoundError:
                duration_ms = int((time.monotonic() - start) * 1000)
                return ExecutionResult(
                    status=ExecutionStatus.SANDBOX_ERROR,
                    stdout="",
                    stderr="",
                    exit_code=None,
                    duration_ms=duration_ms,
                    queue_wait_ms=queue_wait_ms,
                    error_type="SandboxUnavailableError",
                    error_message=f"Docker executable '{self.config.docker_bin}' not found.",
                )
            except (OSError, subprocess.SubprocessError) as exc:
                duration_ms = int((time.monotonic() - start) * 1000)
                return ExecutionResult(
                    status=ExecutionStatus.SANDBOX_ERROR,
                    stdout="",
                    stderr="",
                    exit_code=None,
                    duration_ms=duration_ms,
                    queue_wait_ms=queue_wait_ms,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )

            stdout_capture = _StreamCapture()
            stderr_capture = _StreamCapture()
            stop_event = threading.Event()
            output_exceeded_event = threading.Event()
            streams_done_event = threading.Event()
            wakeup_event = threading.Event()
            lock = threading.Lock()

            streams: list[tuple[Any, _StreamCapture, str]] = []
            if proc.stdout is not None:
                streams.append((proc.stdout, stdout_capture, "stdout"))
            if proc.stderr is not None:
                streams.append((proc.stderr, stderr_capture, "stderr"))

            remaining_readers = [len(streams)]
            reader_threads: list[threading.Thread] = []
            stdin_thread: threading.Thread | None = None

            try:
                if remaining_readers[0] == 0:
                    streams_done_event.set()
                else:
                    for stream, capture, name in streams:
                        thread = threading.Thread(
                            target=_consume_stream,
                            args=(
                                stream,
                                capture,
                                self.config.max_output_bytes,
                                stop_event,
                                output_exceeded_event,
                                streams_done_event,
                                wakeup_event,
                                lock,
                                remaining_readers,
                            ),
                            name=f"sandbox-{name}-{container_name}",
                            daemon=True,
                        )
                        reader_threads.append(thread)
                        thread.start()

                if stdin_bytes is not None and proc.stdin is not None:
                    stdin_thread = threading.Thread(
                        target=_write_stdin,
                        args=(proc.stdin, stdin_bytes),
                        name=f"sandbox-stdin-{container_name}",
                        daemon=True,
                    )
                    stdin_thread.start()

                deadline = start + host_timeout_seconds
                while not streams_done_event.is_set() and not output_exceeded_event.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    wakeup_event.wait(timeout=remaining)

                if output_exceeded_event.is_set():
                    stop_event.set()
                    self._terminate_and_cleanup(proc, container_name, reader_threads, stdin_thread)
                    duration_ms = int((time.monotonic() - start) * 1000)
                    stdout, _ = _format_captured_output(stdout_capture, self.config.max_output_bytes)
                    stderr, _ = _format_captured_output(stderr_capture, self.config.max_output_bytes)
                    return ExecutionResult(
                        status=ExecutionStatus.RESOURCE_LIMIT,
                        stdout=stdout,
                        stderr=stderr,
                        exit_code=None,
                        duration_ms=duration_ms,
                        queue_wait_ms=queue_wait_ms,
                        timed_out=False,
                        truncated=True,
                        error_type="OutputLimitError",
                        error_message=f"Output exceeded {self.config.max_output_bytes} bytes limit.",
                    )

                if not streams_done_event.is_set():
                    stop_event.set()
                    self._terminate_and_cleanup(proc, container_name, reader_threads, stdin_thread)
                    duration_ms = int((time.monotonic() - start) * 1000)
                    stdout, trunc_out = _format_captured_output(stdout_capture, self.config.max_output_bytes)
                    stderr, trunc_err = _format_captured_output(stderr_capture, self.config.max_output_bytes)
                    stderr, _ = _strip_timeout_marker(stderr, timeout_marker)
                    return ExecutionResult(
                        status=ExecutionStatus.TIMEOUT,
                        stdout=stdout,
                        stderr=stderr,
                        exit_code=None,
                        duration_ms=duration_ms,
                        queue_wait_ms=queue_wait_ms,
                        timed_out=True,
                        truncated=trunc_out or trunc_err,
                        error_type="TimeoutError",
                        error_message=(
                            f"Execution exceeded {effective_timeout}s limit (host ceiling {host_timeout_seconds}s)."
                        ),
                    )

                for thread in reader_threads:
                    thread.join(timeout=1.0)
                if stdin_thread is not None:
                    stdin_thread.join(timeout=0.5)

                remaining = max(0.0, deadline - time.monotonic())
                try:
                    returncode = proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    stop_event.set()
                    self._terminate_and_cleanup(proc, container_name, reader_threads, stdin_thread)
                    duration_ms = int((time.monotonic() - start) * 1000)
                    stdout, trunc_out = _format_captured_output(stdout_capture, self.config.max_output_bytes)
                    stderr, trunc_err = _format_captured_output(stderr_capture, self.config.max_output_bytes)
                    stderr, _ = _strip_timeout_marker(stderr, timeout_marker)
                    return ExecutionResult(
                        status=ExecutionStatus.TIMEOUT,
                        stdout=stdout,
                        stderr=stderr,
                        exit_code=None,
                        duration_ms=duration_ms,
                        queue_wait_ms=queue_wait_ms,
                        timed_out=True,
                        truncated=trunc_out or trunc_err,
                        error_type="TimeoutError",
                        error_message=(
                            f"Execution exceeded {effective_timeout}s limit (host ceiling {host_timeout_seconds}s)."
                        ),
                    )
                finally:
                    _close_pipes(proc)
            except BaseException:
                stop_event.set()
                self._terminate_and_cleanup(proc, container_name, reader_threads, stdin_thread)
                raise

        duration_ms = int((time.monotonic() - start) * 1000)
        stdout, trunc_out = _format_captured_output(stdout_capture, self.config.max_output_bytes)
        stderr, trunc_err = _format_captured_output(stderr_capture, self.config.max_output_bytes)
        truncated = trunc_out or trunc_err
        cleaned_stderr, in_container_timed_out = _strip_timeout_marker(stderr, timeout_marker)

        if returncode == _IN_CONTAINER_TIMEOUT_EXIT_CODE and in_container_timed_out:
            self._force_remove_container(container_name)
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                stdout=stdout,
                stderr=cleaned_stderr,
                exit_code=None,
                duration_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
                timed_out=True,
                truncated=truncated,
                error_type="TimeoutError",
                error_message=f"Execution exceeded {effective_timeout}s limit.",
            )

        if returncode == 0:
            return ExecutionResult(
                status=ExecutionStatus.SUCCESS,
                stdout=stdout,
                stderr=cleaned_stderr,
                exit_code=0,
                duration_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
                truncated=truncated,
            )

        stderr = cleaned_stderr

        error_type, error_message = _extract_python_error(stderr)

        # Docker CLI itself uses 125/126/127 for daemon/container launch failures.
        if returncode in (125, 126, 127) and not error_type:
            return ExecutionResult(
                status=ExecutionStatus.SANDBOX_ERROR,
                stdout=stdout,
                stderr=stderr,
                exit_code=returncode,
                duration_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
                truncated=truncated,
                error_type="DockerLaunchError",
                error_message=stderr.strip() or f"Docker exited with code {returncode}.",
            )

        # SIGKILL (137) typically indicates cgroup OOM kill or forceful termination.
        if returncode == 137:
            return ExecutionResult(
                status=ExecutionStatus.RESOURCE_LIMIT,
                stdout=stdout,
                stderr=stderr,
                exit_code=returncode,
                duration_ms=duration_ms,
                queue_wait_ms=queue_wait_ms,
                truncated=truncated,
                error_type="ResourceLimitError",
                error_message="Process killed by container resource limit (exit code 137).",
            )

        if error_type in ("SyntaxError", "IndentationError", "TabError") or (
            error_type is None and _SYNTAX_ERROR_RE.search(stderr)
        ):
            status = ExecutionStatus.SYNTAX_ERROR
        elif error_type in ("MemoryError", "RecursionError"):
            status = ExecutionStatus.RESOURCE_LIMIT
        else:
            status = ExecutionStatus.RUNTIME_ERROR

        return ExecutionResult(
            status=status,
            stdout=stdout,
            stderr=stderr,
            exit_code=returncode,
            duration_ms=duration_ms,
            queue_wait_ms=queue_wait_ms,
            truncated=truncated,
            error_type=error_type,
            error_message=error_message,
        )
