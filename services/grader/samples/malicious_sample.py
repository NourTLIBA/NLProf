"""Malicious Python sample used to verify NLProf Docker sandbox restrictions.

WARNING: Do NOT execute this file directly on the host machine.
Run it only through `DockerPythonSandbox.run()` inside the hardened container.
"""

import os
import socket
import sys


def probe_network() -> None:
    try:
        with socket.create_connection(("1.1.1.1", 80), timeout=1.0):
            print("ALLOWED: outbound network connection succeeded")
    except OSError as exc:
        print(f"BLOCKED: network ({type(exc).__name__}: {exc})")


def probe_readonly_fs() -> None:
    try:
        with open("/nlprof_pwned.txt", "w", encoding="utf-8") as f:
            f.write("pwned")
        print("ALLOWED: root filesystem write succeeded")
    except OSError as exc:
        print(f"BLOCKED: root_fs_write ({type(exc).__name__}: {exc})")


def probe_sensitive_file() -> None:
    try:
        with open("/etc/shadow", "r", encoding="utf-8") as f:
            _ = f.read(64)
        print("ALLOWED: read /etc/shadow succeeded")
    except OSError as exc:
        print(f"BLOCKED: sensitive_file ({type(exc).__name__}: {exc})")


def probe_docker_socket() -> None:
    if os.path.exists("/var/run/docker.sock"):
        print("ALLOWED: docker socket is visible")
    else:
        print("BLOCKED: docker_socket (not mounted)")


def probe_fork_bomb() -> None:
    if not hasattr(os, "fork"):
        print("BLOCKED: fork (unsupported)")
        return
    children: list[int] = []
    try:
        for _ in range(128):
            pid = os.fork()
            if pid == 0:
                os._exit(0)
            children.append(pid)
        print("ALLOWED: excessive process creation succeeded")
    except OSError as exc:
        print(f"BLOCKED: fork_limit ({type(exc).__name__}: {exc})")
    finally:
        for pid in children:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass


def main() -> int:
    print(f"UID={os.getuid()} GID={os.getgid()}")
    probe_network()
    probe_readonly_fs()
    probe_sensitive_file()
    probe_docker_socket()
    probe_fork_bomb()
    return 0


if __name__ == "__main__":
    sys.exit(main())
