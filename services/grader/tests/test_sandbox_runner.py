"""Unit and integration tests for services/grader/sandbox_runner.py."""

from __future__ import annotations

import io
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[3]
GRADER_DIR = REPO_ROOT / "services" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

from sandbox_runner import (  # noqa: E402
    DockerPythonSandbox,
    ExecutionResult,
    ExecutionStatus,
    SandboxConfig,
)


class _DelayedStream:
    """Fake stream that sleeps before yielding bytes, simulating Docker startup overhead."""

    def __init__(self, payload: bytes, delay_seconds: float) -> None:
        self._payload = payload
        self._delay = delay_seconds
        self._sent = False
        self.closed = False

    def read1(self, size: int = 4096) -> bytes:
        if self.closed or self._sent:
            return b""
        time.sleep(self._delay)
        if self.closed:
            return b""
        self._sent = True
        return self._payload[:size]

    def close(self) -> None:
        self.closed = True


class _BlockingEmptyStream:
    """Fake stream that blocks until closed, simulating a hanging container."""

    def __init__(self, initial: bytes = b"") -> None:
        self._initial = initial
        self._sent_initial = False
        self.closed = False

    def read1(self, size: int = 4096) -> bytes:
        if not self._sent_initial and self._initial:
            self._sent_initial = True
            return self._initial[:size]
        while not self.closed:
            time.sleep(0.01)
        return b""

    def close(self) -> None:
        self.closed = True


def _make_mock_popen(
    returncode: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
    hang: bool = False,
) -> MagicMock:
    """Build a MagicMock mimicking subprocess.Popen with byte stream pipes."""
    proc = MagicMock()
    if hang:
        out_stream = _BlockingEmptyStream(stdout)
        err_stream = _BlockingEmptyStream()
        proc.poll.return_value = None

        def _kill() -> None:
            proc.poll.return_value = -9
            out_stream.close()
            err_stream.close()

        proc.kill.side_effect = _kill
        proc.wait.return_value = -9
        proc.stdout = out_stream
        proc.stderr = err_stream
    else:
        proc.poll.return_value = returncode
        proc.wait.return_value = returncode
        proc.stdout = io.BytesIO(stdout)
        proc.stderr = io.BytesIO(stderr)

    proc.stdin = io.BytesIO()
    proc.returncode = returncode
    return proc


def _docker_integration_ready() -> bool:
    sandbox = DockerPythonSandbox()
    if not sandbox.is_docker_available():
        return False
    proc = subprocess.run(
        [sandbox.config.docker_bin, "image", "inspect", sandbox.config.image],
        capture_output=True,
        timeout=5,
        shell=False,
        check=False,
    )
    return proc.returncode == 0


class TestDockerSandboxUnit(unittest.TestCase):
    """Unit tests that verify command construction and result classification without Docker."""

    def setUp(self) -> None:
        self.sandbox = DockerPythonSandbox(
            SandboxConfig(
                image="nlprof-python-sandbox:latest",
                timeout_seconds=2.0,
                memory_limit="128m",
                cpus="0.5",
                pids_limit=32,
                max_output_bytes=4096,
            )
        )

    def test_build_docker_command_security_flags(self) -> None:
        sub_dir = Path("/tmp/fake_sub")
        cmd = self.sandbox.build_docker_command(sub_dir, "nlprof-test-1", has_stdin=False)

        self.assertEqual(cmd[:3], ["docker", "run", "--rm"])
        self.assertIn("--network", cmd)
        self.assertEqual(cmd[cmd.index("--network") + 1], "none")
        self.assertEqual(cmd[cmd.index("--memory") + 1], "128m")
        self.assertEqual(cmd[cmd.index("--memory-swap") + 1], "128m")
        self.assertEqual(cmd[cmd.index("--cpus") + 1], "0.5")
        self.assertEqual(cmd[cmd.index("--pids-limit") + 1], "32")
        self.assertIn("--read-only", cmd)
        self.assertEqual(cmd[cmd.index("--cap-drop") + 1], "ALL")
        self.assertEqual(cmd[cmd.index("--security-opt") + 1], "no-new-privileges:true")
        self.assertEqual(cmd[cmd.index("--user") + 1], "10001:10001")
        self.assertIn("tmpfs", " ".join(cmd))
        self.assertNotIn("docker.sock", " ".join(cmd))
        self.assertNotIn("-i", cmd)

        mount_arg = cmd[cmd.index("-v") + 1]
        self.assertTrue(mount_arg.endswith(":/submission:ro"))

        cmd_stdin = self.sandbox.build_docker_command(sub_dir, "nlprof-test-2", has_stdin=True)
        self.assertIn("-i", cmd_stdin)

    @patch("sandbox_runner.subprocess.Popen")
    def test_valid_program_success(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(returncode=0, stdout=b"hello world\n", stderr=b"")
        result = self.sandbox.run("print('hello world')")
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout, "hello world\n")
        self.assertEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertFalse(result.truncated)

    @patch("sandbox_runner.subprocess.Popen")
    def test_normal_stdout_and_stderr(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(returncode=0, stdout=b"out\n", stderr=b"warn\n")
        result = self.sandbox.run("import sys; print('out'); print('warn', file=sys.stderr)")
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout, "out\n")
        self.assertEqual(result.stderr, "warn\n")
        self.assertFalse(result.truncated)

    @patch("sandbox_runner.subprocess.Popen")
    def test_runtime_exception(self, mock_popen: MagicMock) -> None:
        stderr = (
            b"Traceback (most recent call last):\n"
            b'  File "/submission/main.py", line 1, in <module>\n'
            b"    1 / 0\n"
            b"ZeroDivisionError: division by zero\n"
        )
        mock_popen.return_value = _make_mock_popen(returncode=1, stdout=b"", stderr=stderr)
        result = self.sandbox.run("1 / 0")
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.error_type, "ZeroDivisionError")
        self.assertEqual(result.error_message, "division by zero")

    @patch("sandbox_runner.subprocess.Popen")
    def test_syntax_error(self, mock_popen: MagicMock) -> None:
        stderr = (
            b'  File "/submission/main.py", line 1\n    def broken(:\n               ^\nSyntaxError: invalid syntax\n'
        )
        mock_popen.return_value = _make_mock_popen(returncode=1, stdout=b"", stderr=stderr)
        result = self.sandbox.run("def broken(:")
        self.assertEqual(result.status, ExecutionStatus.SYNTAX_ERROR)
        self.assertEqual(result.error_type, "SyntaxError")

    @patch("sandbox_runner.subprocess.Popen")
    def test_runtime_error_mentioning_syntax_error_not_misclassified(self, mock_popen: MagicMock) -> None:
        stderr = (
            b"SyntaxError: decoy message printed by student code\n"
            b"Traceback (most recent call last):\n"
            b'  File "/submission/main.py", line 2, in <module>\n'
            b"    1 / 0\n"
            b"ZeroDivisionError: division by zero\n"
        )
        mock_popen.return_value = _make_mock_popen(returncode=1, stdout=b"", stderr=stderr)
        result = self.sandbox.run("import sys; print('SyntaxError: decoy', file=sys.stderr); 1 / 0")
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertEqual(result.error_type, "ZeroDivisionError")

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_timeout_triggers_container_cleanup(self, mock_popen: MagicMock, mock_run: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(stdout=b"partial", hang=True)
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)
        result = self.sandbox.run("while True: pass", timeout_seconds=0.1)
        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertEqual(result.stdout, "partial")
        mock_run.assert_called_once()
        cleanup_cmd = mock_run.call_args.args[0]
        self.assertEqual(cleanup_cmd[:3], ["docker", "rm", "-f"])

    @patch("sandbox_runner.subprocess.Popen")
    def test_resource_limit_oom_exit_137(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(returncode=137, stdout=b"", stderr=b"")
        result = self.sandbox.run("x = 'a' * (10**9)")
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertEqual(result.exit_code, 137)
        self.assertEqual(result.error_type, "ResourceLimitError")

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_output_truncation_terminates_container(self, mock_popen: MagicMock, mock_run: MagicMock) -> None:
        small_sandbox = DockerPythonSandbox(SandboxConfig(max_output_bytes=64))
        mock_proc = _make_mock_popen(returncode=0, stdout=b"A" * 200, stderr=b"")
        mock_popen.return_value = mock_proc
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)
        result = small_sandbox.run("print('A' * 200)")
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertTrue(result.truncated)
        self.assertFalse(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "OutputLimitError")
        self.assertIn("[output truncated to 64 bytes]", result.stdout)
        self.assertTrue(result.stdout.startswith("A" * 64))
        mock_run.assert_called_once()
        cleanup_cmd = mock_run.call_args.args[0]
        self.assertEqual(cleanup_cmd[:3], ["docker", "rm", "-f"])

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_stderr_exceeding_limit_terminates_container(self, mock_popen: MagicMock, mock_run: MagicMock) -> None:
        small_sandbox = DockerPythonSandbox(SandboxConfig(max_output_bytes=64))
        mock_popen.return_value = _make_mock_popen(returncode=1, stdout=b"", stderr=b"E" * 200)
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)
        result = small_sandbox.run("import sys; sys.stderr.write('E' * 200)")
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertTrue(result.truncated)
        self.assertEqual(result.error_type, "OutputLimitError")
        self.assertIn("[output truncated to 64 bytes]", result.stderr)
        mock_run.assert_called_once()

    @patch("sandbox_runner.subprocess.Popen")
    def test_missing_docker_returns_sandbox_error(self, mock_popen: MagicMock) -> None:
        mock_popen.side_effect = FileNotFoundError("docker not found")
        result = self.sandbox.run("print(1)")
        self.assertEqual(result.status, ExecutionStatus.SANDBOX_ERROR)
        self.assertEqual(result.error_type, "SandboxUnavailableError")

    @patch("sandbox_runner.subprocess.Popen")
    def test_docker_daemon_error_exit_125(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(
            returncode=125,
            stdout=b"",
            stderr=b"docker: Error response from daemon: No such image.",
        )
        result = self.sandbox.run("print(1)")
        self.assertEqual(result.status, ExecutionStatus.SANDBOX_ERROR)
        self.assertEqual(result.error_type, "DockerLaunchError")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            self.sandbox.run(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.sandbox.run("print(1)", timeout_seconds=0)
        bad_sandbox = DockerPythonSandbox(SandboxConfig(max_output_bytes=0))
        with self.assertRaises(ValueError):
            bad_sandbox.run("print(1)")
        with self.assertRaises(ValueError):
            self.sandbox.run("print(1)", timeout_seconds=float("inf"))
        with self.assertRaises(ValueError):
            self.sandbox.run("print(1)", timeout_seconds=float("nan"))
        neg_grace = DockerPythonSandbox(SandboxConfig(startup_grace_seconds=-0.1))
        with self.assertRaises(ValueError):
            neg_grace.run("print(1)")
        inf_grace = DockerPythonSandbox(SandboxConfig(startup_grace_seconds=float("inf")))
        with self.assertRaises(ValueError):
            inf_grace.run("print(1)")

    @patch("sandbox_runner.subprocess.Popen")
    def test_startup_overhead_within_grace_does_not_false_timeout(self, mock_popen: MagicMock) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=0.1, startup_grace_seconds=0.6))
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        proc.stdout = _DelayedStream(b"ok\n", delay_seconds=0.25)
        proc.stderr = io.BytesIO(b"")
        proc.stdin = io.BytesIO()
        proc.returncode = 0
        mock_popen.return_value = proc

        result = sandbox.run("print('ok')")
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.stdout, "ok\n")

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_hanging_container_bounded_by_host_ceiling(self, mock_popen: MagicMock, mock_run: MagicMock) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=0.1, startup_grace_seconds=0.15))
        mock_proc = _make_mock_popen(stdout=b"stuck", hang=True)
        mock_popen.return_value = mock_proc
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)

        start = time.monotonic()
        result = sandbox.run("while True: pass")
        elapsed = time.monotonic() - start

        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertEqual(result.stdout, "stuck")
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertLess(elapsed, 1.5)
        mock_proc.kill.assert_called()
        mock_run.assert_called_once()
        self.assertEqual(mock_run.call_args.args[0][:3], ["docker", "rm", "-f"])

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_in_container_timeout_marker_classified_and_stripped(
        self, mock_popen: MagicMock, mock_run: MagicMock
    ) -> None:
        fixed_uuid_container = MagicMock(hex="aaaaaaaaaaaa11111111111111111111")
        fixed_uuid_marker = MagicMock(hex="bbbbbbbbbbbbbbbb2222222222222222")
        marker = "__NLPROF_TO_bbbbbbbbbbbbbbbb__"
        mock_popen.return_value = _make_mock_popen(
            returncode=124,
            stdout=b"partial\n",
            stderr=f"student warning\n\n{marker}\n".encode(),
        )
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)

        with patch("sandbox_runner.uuid.uuid4", side_effect=[fixed_uuid_container, fixed_uuid_marker]):
            result = self.sandbox.run("while True: pass", timeout_seconds=1.0)

        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertEqual(result.stdout, "partial\n")
        self.assertEqual(result.stderr, "student warning\n")
        self.assertNotIn(marker, result.stderr)
        mock_run.assert_called_once()

    @patch("sandbox_runner.subprocess.Popen")
    def test_exit_124_without_timeout_marker_is_runtime_error(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = _make_mock_popen(returncode=124, stdout=b"", stderr=b"")
        result = self.sandbox.run("import sys; sys.exit(124)")
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.exit_code, 124)


class TestDockerSandboxStreamingBehavior(unittest.TestCase):
    """Real OS-pipe streaming tests using a local Python subprocess in place of Docker."""

    def setUp(self) -> None:
        self.sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=3.0,
                max_output_bytes=512,
            )
        )
        self.cleaned_containers: list[str] = []

    def _run_with_local_python(
        self,
        code: str,
        stdin_data: str | None = None,
        timeout_seconds: float | None = None,
    ):
        def _fake_build_cmd(
            submission_dir: Path,
            container_name: str,
            has_stdin: bool = False,
        ) -> list[str]:
            return [sys.executable, "-u", str(submission_dir / "main.py")]

        def _fake_cleanup(container_name: str) -> None:
            self.cleaned_containers.append(container_name)

        with (
            patch.object(self.sandbox, "build_docker_command", side_effect=_fake_build_cmd),
            patch.object(self.sandbox, "_force_remove_container", side_effect=_fake_cleanup),
        ):
            return self.sandbox.run(code, stdin_data=stdin_data, timeout_seconds=timeout_seconds)

    def test_streaming_normal_stdout_and_stderr(self) -> None:
        code = "import sys\nprint('hello stdout')\nprint('hello stderr', file=sys.stderr)\n"
        result = self._run_with_local_python(code)
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout.strip(), "hello stdout")
        self.assertEqual(result.stderr.strip(), "hello stderr")
        self.assertFalse(result.truncated)
        self.assertEqual(self.cleaned_containers, [])

    def test_streaming_output_exceeding_limit_triggers_cleanup(self) -> None:
        code = "print('A' * 2000)"
        result = self._run_with_local_python(code)
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertTrue(result.truncated)
        self.assertFalse(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "OutputLimitError")
        self.assertIn("[output truncated to 512 bytes]", result.stdout)
        self.assertEqual(len(self.cleaned_containers), 1)
        self.assertTrue(self.cleaned_containers[0].startswith("nlprof-sandbox-"))

    def test_streaming_continuous_infinite_output_terminates_fast(self) -> None:
        code = "while True:\n    print('X' * 128, flush=True)\n"
        start = time.monotonic()
        result = self._run_with_local_python(code, timeout_seconds=5.0)
        elapsed = time.monotonic() - start

        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertTrue(result.truncated)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.error_type, "OutputLimitError")
        self.assertLess(elapsed, 2.5)
        self.assertEqual(len(self.cleaned_containers), 1)

    def test_streaming_simultaneous_stdout_and_stderr_no_deadlock(self) -> None:
        code = (
            "import sys, threading\n"
            "def spam(stream, ch):\n"
            "    for _ in range(10):\n"
            "        stream.write(ch * 40 + '\\n')\n"
            "        stream.flush()\n"
            "t1 = threading.Thread(target=spam, args=(sys.stdout, 'O'))\n"
            "t2 = threading.Thread(target=spam, args=(sys.stderr, 'E'))\n"
            "t1.start(); t2.start(); t1.join(); t2.join()\n"
        )
        result = self._run_with_local_python(code)
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertFalse(result.truncated)
        self.assertEqual(result.stdout.count("O" * 40), 10)
        self.assertEqual(result.stderr.count("E" * 40), 10)

    def test_streaming_timeout_during_output_generation(self) -> None:
        code = "import time\nfor i in range(50):\n    print(f'tick-{i}', flush=True)\n    time.sleep(0.15)\n"
        result = self._run_with_local_python(code, timeout_seconds=0.5)
        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertIn("tick-0", result.stdout)
        self.assertEqual(len(self.cleaned_containers), 1)

    def test_streaming_stdin_functionality(self) -> None:
        code = "import sys\ndata = sys.stdin.read().strip()\nprint(f'echo:{data}')\n"
        result = self._run_with_local_python(code, stdin_data="hello-stdin\n")
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout.strip(), "echo:hello-stdin")

    def test_streaming_startup_overhead_does_not_consume_execution_budget(self) -> None:
        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=0.4,
                startup_grace_seconds=2.0,
                max_output_bytes=512,
            )
        )

        def _delayed_local_cmd(
            submission_dir: Path,
            container_name: str,
            has_stdin: bool = False,
        ) -> list[str]:
            launcher = (
                "import runpy, time; "
                "time.sleep(0.35); "
                f"runpy.run_path({str(submission_dir / 'main.py')!r}, run_name='__main__')"
            )
            return [sys.executable, "-u", "-c", launcher]

        with (
            patch.object(sandbox, "build_docker_command", side_effect=_delayed_local_cmd),
            patch.object(sandbox, "_force_remove_container"),
        ):
            result = sandbox.run("import time\ntime.sleep(0.2)\nprint('done')\n")

        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.stdout.strip(), "done")

    def test_streaming_slow_code_times_out_despite_generous_startup_grace(self) -> None:
        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=0.3,
                startup_grace_seconds=4.0,
                max_output_bytes=512,
            )
        )
        cleaned: list[str] = []

        def _local_cmd(
            submission_dir: Path,
            container_name: str,
            has_stdin: bool = False,
        ) -> list[str]:
            return [sys.executable, "-u", str(submission_dir / "main.py")]

        with (
            patch.object(sandbox, "build_docker_command", side_effect=_local_cmd),
            patch.object(sandbox, "_force_remove_container", side_effect=cleaned.append),
        ):
            start = time.monotonic()
            result = sandbox.run("import time\ntime.sleep(2.5)\nprint('too-late')\n")
            elapsed = time.monotonic() - start

        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertEqual(result.stdout, "")
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(cleaned), 1)

    def test_streaming_base_exception_trap_still_times_out(self) -> None:
        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=0.3,
                startup_grace_seconds=4.0,
                max_output_bytes=512,
            )
        )

        def _local_cmd(
            submission_dir: Path,
            container_name: str,
            has_stdin: bool = False,
        ) -> list[str]:
            return [sys.executable, "-u", str(submission_dir / "main.py")]

        code = "import time\nwhile True:\n    try:\n        time.sleep(0.1)\n    except BaseException:\n        pass\n"
        with (
            patch.object(sandbox, "build_docker_command", side_effect=_local_cmd),
            patch.object(sandbox, "_force_remove_container"),
        ):
            start = time.monotonic()
            result = sandbox.run(code)
            elapsed = time.monotonic() - start

        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertLess(elapsed, 2.0)


@unittest.skipUnless(
    _docker_integration_ready(),
    "Docker daemon and nlprof-python-sandbox:latest image are required for integration tests.",
)
class TestDockerSandboxIntegration(unittest.TestCase):
    """Live container integration tests covering all Task 4.2 security and execution scenarios."""

    def setUp(self) -> None:
        self.sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=2.0))

    def test_1_valid_python_program(self) -> None:
        result = self.sandbox.run("name = input().strip()\nprint(f'hi {name}')", stdin_data="nlprof\n")
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout.strip(), "hi nlprof")

    def test_2_runtime_exception(self) -> None:
        result = self.sandbox.run("raise ValueError('bad input')")
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertEqual(result.error_type, "ValueError")

    def test_3_syntax_error(self) -> None:
        result = self.sandbox.run("if True print('oops')")
        self.assertEqual(result.status, ExecutionStatus.SYNTAX_ERROR)
        self.assertEqual(result.error_type, "SyntaxError")

    def test_4_infinite_loop_timeout(self) -> None:
        result = self.sandbox.run("while True:\n    pass", timeout_seconds=1.0)
        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)

    def test_5_network_access_blocked(self) -> None:
        code = "import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        result = self.sandbox.run(code)
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertEqual(result.error_type, "OSError")

    def test_6_sensitive_host_file_blocked(self) -> None:
        code = "open('/etc/shadow', 'r').read()\n"
        result = self.sandbox.run(code)
        self.assertEqual(result.status, ExecutionStatus.RUNTIME_ERROR)
        self.assertEqual(result.error_type, "PermissionError")

    def test_7_excessive_memory_blocked(self) -> None:
        code = "data = bytearray(512 * 1024 * 1024)\n"
        result = self.sandbox.run(code)
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)

    def test_8_malicious_sample_blocked(self) -> None:
        sample_path = GRADER_DIR / "samples" / "malicious_sample.py"
        result = self.sandbox.run(sample_path.read_text(encoding="utf-8"))
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertIn("UID=10001 GID=10001", result.stdout)
        self.assertIn("BLOCKED: network", result.stdout)
        self.assertIn("BLOCKED: root_fs_write", result.stdout)
        self.assertIn("BLOCKED: sensitive_file", result.stdout)
        self.assertIn("BLOCKED: docker_socket", result.stdout)
        self.assertIn("BLOCKED: fork_limit", result.stdout)
        self.assertNotIn("ALLOWED:", result.stdout)

    def test_9_infinite_output_terminated_and_cleaned_up(self) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=5.0, max_output_bytes=4096))
        result = sandbox.run("while True:\n    print('X' * 512, flush=True)\n")
        self.assertEqual(result.status, ExecutionStatus.RESOURCE_LIMIT)
        self.assertTrue(result.truncated)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.error_type, "OutputLimitError")
        self.assertIn("[output truncated to 4096 bytes]", result.stdout)

    def test_10_simultaneous_stdout_stderr_in_container(self) -> None:
        code = (
            "import sys, threading\n"
            "def emit(stream, msg):\n"
            "    for _ in range(5):\n"
            "        print(msg, file=stream, flush=True)\n"
            "t1 = threading.Thread(target=emit, args=(sys.stdout, 'out-line'))\n"
            "t2 = threading.Thread(target=emit, args=(sys.stderr, 'err-line'))\n"
            "t1.start(); t2.start(); t1.join(); t2.join()\n"
        )
        result = self.sandbox.run(code)
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertEqual(result.stdout.count("out-line"), 5)
        self.assertEqual(result.stderr.count("err-line"), 5)

    def test_11_valid_factorial_with_1s_execution_budget(self) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=1.0))
        code = (
            "def factorial(n):\n"
            "    out = 1\n"
            "    for k in range(2, n + 1):\n"
            "        out *= k\n"
            "    return out\n"
            "print(factorial(5))\n"
        )
        result = sandbox.run(code, timeout_seconds=1.0)
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.stdout.strip(), "120")

    def test_12_slow_student_program_times_out_despite_startup_grace(self) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=1.0, startup_grace_seconds=5.0))
        start = time.monotonic()
        result = sandbox.run(
            "import time\ntime.sleep(2.5)\nprint('should-not-complete')\n",
            timeout_seconds=1.0,
        )
        elapsed = time.monotonic() - start

        self.assertEqual(result.status, ExecutionStatus.TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIsNone(result.exit_code)
        self.assertEqual(result.error_type, "TimeoutError")
        self.assertNotIn("should-not-complete", result.stdout)
        # In-container timeout enforces the 1.0s budget rather than waiting for the 6.0s host ceiling.
        self.assertLess(elapsed, 4.5)

    def test_13_docker_startup_overhead_does_not_consume_student_budget(self) -> None:
        sandbox = DockerPythonSandbox(SandboxConfig(timeout_seconds=1.0, startup_grace_seconds=5.0))
        # 0.6s student runtime + ~0.5-0.9s Docker startup exceeds 1.0s wall-clock,
        # but remains well within the 1.0s in-container student execution budget.
        result = sandbox.run(
            "import time\ntime.sleep(0.6)\nprint('budget-preserved')\n",
            timeout_seconds=1.0,
        )
        self.assertEqual(result.status, ExecutionStatus.SUCCESS)
        self.assertFalse(result.timed_out)
        self.assertEqual(result.stdout.strip(), "budget-preserved")

    def test_14_concurrent_docker_submissions_isolated_and_cleaned_up(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=5.0,
                max_concurrent_containers=2,
                queue_timeout_seconds=15.0,
            )
        )

        def _worker(idx: int) -> tuple[int, ExecutionResult]:
            res = sandbox.run(f"import time\ntime.sleep(0.05)\nprint('worker-{idx}')\n")
            return idx, res

        with ThreadPoolExecutor(max_workers=6) as pool:
            outputs = list(pool.map(_worker, range(6)))

        for idx, res in outputs:
            self.assertEqual(res.status, ExecutionStatus.SUCCESS)
            self.assertEqual(res.stdout.strip(), f"worker-{idx}")
        self.assertEqual(sandbox.active_containers, 0)

        # Verify no leftover nlprof-sandbox containers remain
        ps_proc = subprocess.run(
            [sandbox.config.docker_bin, "ps", "-a", "--filter", "name=nlprof-sandbox-", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
            check=False,
        )
        self.assertEqual(ps_proc.returncode, 0)
        self.assertEqual(ps_proc.stdout.strip(), "")


class TestSandboxConcurrencyUnit(unittest.TestCase):
    """Unit tests verifying bounded concurrency, queue timeouts, and permit safety."""

    def test_config_and_env_validation(self) -> None:
        import os

        from sandbox_runner import (
            ENV_SANDBOX_MAX_CONCURRENCY,
            ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS,
            build_sandbox_config_from_env,
        )

        with self.assertRaises(ValueError):
            DockerPythonSandbox(SandboxConfig(max_concurrent_containers=0))
        with self.assertRaises(ValueError):
            DockerPythonSandbox(SandboxConfig(max_concurrent_containers=True))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DockerPythonSandbox(SandboxConfig(queue_timeout_seconds=-1.0))
        with self.assertRaises(ValueError):
            DockerPythonSandbox(SandboxConfig(queue_timeout_seconds=float("inf")))

        with patch.dict(
            os.environ,
            {
                ENV_SANDBOX_MAX_CONCURRENCY: "3",
                ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS: "7.5",
            },
            clear=False,
        ):
            cfg = build_sandbox_config_from_env()
            self.assertEqual(cfg.max_concurrent_containers, 3)
            self.assertEqual(cfg.queue_timeout_seconds, 7.5)

        with (
            patch.dict(os.environ, {ENV_SANDBOX_MAX_CONCURRENCY: "0"}, clear=False),
            self.assertRaises(ValueError),
        ):
            build_sandbox_config_from_env()

        with (
            patch.dict(os.environ, {ENV_SANDBOX_QUEUE_TIMEOUT_SECONDS: "nan"}, clear=False),
            self.assertRaises(ValueError),
        ):
            build_sandbox_config_from_env()

    @patch("sandbox_runner.subprocess.Popen")
    def test_concurrency_limit_enforced_and_queue_wait_measured_separately(self, mock_popen: MagicMock) -> None:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        lock = threading.Lock()
        in_flight = 0
        peak_in_flight = 0

        def _fake_popen(cmd: list[str], **kwargs: object) -> MagicMock:
            nonlocal in_flight, peak_in_flight
            with lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)

            mount_arg = cmd[cmd.index("-v") + 1]
            sub_dir = Path(mount_arg.rsplit(":/submission:ro", 1)[0])
            code_text = (sub_dir / "_submission.py").read_text(encoding="utf-8")

            proc = MagicMock()
            proc.poll.return_value = 0
            proc.returncode = 0
            proc.stdout = _DelayedStream(code_text.encode("utf-8"), delay_seconds=0.12)
            proc.stderr = io.BytesIO(b"")
            proc.stdin = io.BytesIO()

            def _wait(timeout: float | None = None) -> int:
                nonlocal in_flight
                with lock:
                    in_flight -= 1
                return 0

            proc.wait.side_effect = _wait
            return proc

        mock_popen.side_effect = _fake_popen
        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=2.0,
                max_concurrent_containers=2,
                queue_timeout_seconds=5.0,
            )
        )

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda i: sandbox.run(f"job-{i}"), range(6)))

        self.assertLessEqual(peak_in_flight, 2)
        self.assertEqual(peak_in_flight, 2)
        self.assertEqual(sandbox.active_containers, 0)
        for i, res in enumerate(results):
            self.assertEqual(res.status, ExecutionStatus.SUCCESS)
            self.assertEqual(res.stdout, f"job-{i}")
        # At least some queued runs must record measurable queue_wait_ms
        self.assertTrue(any(r.queue_wait_ms >= 80 for r in results))

    @patch("sandbox_runner.subprocess.Popen")
    def test_queue_timeout_returns_sandbox_capacity_error(self, mock_popen: MagicMock) -> None:
        import threading

        started = threading.Event()
        release = threading.Event()

        class _GatedStream:
            def __init__(self) -> None:
                self.closed = False
                self._done = False

            def read1(self, size: int = 4096) -> bytes:
                if self._done or self.closed:
                    return b""
                started.set()
                release.wait(timeout=2.0)
                self._done = True
                return b"first\n"

            def close(self) -> None:
                self.closed = True

        proc = MagicMock()
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        proc.stdout = _GatedStream()
        proc.stderr = io.BytesIO(b"")
        proc.stdin = io.BytesIO()
        proc.returncode = 0
        mock_popen.return_value = proc

        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=2.0,
                max_concurrent_containers=1,
                queue_timeout_seconds=0.05,
            )
        )

        first_result: list[ExecutionResult] = []
        t = threading.Thread(target=lambda: first_result.append(sandbox.run("print('first')")))
        t.start()
        self.assertTrue(started.wait(timeout=1.0))
        self.assertEqual(sandbox.active_containers, 1)

        rejected = sandbox.run("print('second')")
        self.assertEqual(rejected.status, ExecutionStatus.SANDBOX_ERROR)
        self.assertEqual(rejected.error_type, "SandboxCapacityError")
        self.assertEqual(rejected.duration_ms, 0)
        self.assertGreaterEqual(rejected.queue_wait_ms, 30)
        self.assertEqual(mock_popen.call_count, 1)

        release.set()
        t.join(timeout=2.0)
        self.assertEqual(first_result[0].status, ExecutionStatus.SUCCESS)
        self.assertEqual(sandbox.active_containers, 0)

    @patch("sandbox_runner.subprocess.run")
    @patch("sandbox_runner.subprocess.Popen")
    def test_permit_released_after_failures_timeouts_and_cleanup_errors(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        sandbox = DockerPythonSandbox(
            SandboxConfig(
                timeout_seconds=0.05,
                startup_grace_seconds=0.05,
                max_concurrent_containers=1,
                queue_timeout_seconds=0.1,
            )
        )

        # 1. FileNotFoundError
        mock_popen.side_effect = FileNotFoundError("docker missing")
        res1 = sandbox.run("print(1)")
        self.assertEqual(res1.status, ExecutionStatus.SANDBOX_ERROR)
        self.assertEqual(sandbox.active_containers, 0)

        # 2. Timeout with cleanup raising OSError
        mock_popen.side_effect = None
        mock_popen.return_value = _make_mock_popen(hang=True)
        mock_run.side_effect = OSError("cleanup failed")
        res2 = sandbox.run("while True: pass")
        self.assertEqual(res2.status, ExecutionStatus.TIMEOUT)
        self.assertEqual(sandbox.active_containers, 0)

        # 3. Unexpected exception mid-run still releases permit and attempts cleanup
        mock_run.side_effect = None
        mock_run.return_value = subprocess.CompletedProcess(args=["docker", "rm", "-f"], returncode=0)
        bad_proc = _make_mock_popen(returncode=0, stdout=b"ok")
        bad_proc.wait.side_effect = RuntimeError("unexpected host failure")
        mock_popen.return_value = bad_proc
        with self.assertRaises(RuntimeError):
            sandbox.run("print(2)")
        self.assertEqual(sandbox.active_containers, 0)

        # 4. Subsequent run succeeds cleanly using the released permit
        mock_popen.return_value = _make_mock_popen(returncode=0, stdout=b"recovered\n")
        res4 = sandbox.run("print('recovered')")
        self.assertEqual(res4.status, ExecutionStatus.SUCCESS)
        self.assertEqual(res4.stdout, "recovered\n")
        self.assertEqual(sandbox.active_containers, 0)

    def test_orchestrator_maps_capacity_exhausted_to_503(self) -> None:
        from grading_service import GradingOrchestrator
        from models import GradeRequestModel, ProviderUnavailableError
        from submission_repository import InMemorySubmissionRepository, ItemRegistry, RubricRegistry

        class _FullSandbox(DockerPythonSandbox):
            def run(self, *args: object, **kwargs: object) -> ExecutionResult:
                return ExecutionResult(
                    status=ExecutionStatus.SANDBOX_ERROR,
                    stdout="",
                    stderr="",
                    exit_code=None,
                    duration_ms=0,
                    queue_wait_ms=100,
                    error_type="SandboxCapacityError",
                    error_message="Sandbox concurrency limit reached.",
                )

        rubric = {
            "rubric_id": "rub_cap_test",
            "total_points": 5,
            "criteria": [
                {
                    "id": "c1",
                    "name": "Code test",
                    "points": 5,
                    "criterion_type": "code_test",
                    "evaluation_method": "unit_tests",
                    "expected_elements": ["Implements f(x) returning x + 1"],
                    "code_tests": [
                        {
                            "test_id": "t1",
                            "name": "basic",
                            "visibility": "public",
                            "interface": "function",
                            "function_name": "f",
                            "args": [1],
                            "expected_output": 2,
                            "points": 5,
                        }
                    ],
                }
            ],
        }
        orch = GradingOrchestrator(
            rubric_registry=RubricRegistry(),
            item_registry=ItemRegistry(),
            submission_repository=InMemorySubmissionRepository(),
            sandbox=_FullSandbox(),
        )
        req = GradeRequestModel(
            student_id="s1",
            item_id="item_cap",
            rubric=rubric,
            answer_code="def f(x): return x + 1\n",
        )
        with self.assertRaises(ProviderUnavailableError) as ctx:
            orch.grade(req)
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertIn("capacity", ctx.exception.message.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
