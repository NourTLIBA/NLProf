"""Calls to the three services (contracts/openapi.yaml). Every failure becomes a ServiceError with a clear message."""

import os

import httpx

URLS = {
    "rag": os.environ.get("NLPROF_RAG_URL", "http://127.0.0.1:8001"),
    "moe": os.environ.get("NLPROF_MOE_URL", "http://127.0.0.1:8002"),
    "grader": os.environ.get("NLPROF_GRADER_URL", "http://127.0.0.1:8003"),
}
TITLES = {"rag": "RAG tutor", "moe": "MoE tutor", "grader": "Grader"}
TIMEOUT = float(os.environ.get("NLPROF_TIMEOUT_SECONDS", "300"))  # a small CPU needs a minute or two per answer


class ServiceError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def connected(service: str) -> bool:
    """Whether the site has an address for this service. An empty address means that it is not offered."""
    return bool(URLS[service].strip())


def _reason(response: httpx.Response) -> str:
    """The message inside an error response: `{"error": {"message"}}` (grader) or `{"detail"}` (FastAPI)."""
    try:
        body = response.json()
        error = body.get("error")
        text = error.get("message") if isinstance(error, dict) else body.get("detail")
    except (ValueError, AttributeError):
        text = None
    return text if isinstance(text, str) else f"HTTP {response.status_code}"


def _call(service: str, method: str, path: str, body: dict | None = None, timeout: float = TIMEOUT) -> dict:
    if not connected(service):
        raise ServiceError(f"The {TITLES[service]} is not connected to this site.")
    try:
        response = httpx.request(method, URLS[service].rstrip("/") + path, json=body, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ServiceError(f"The {TITLES[service]} took too long to answer. Please try again.") from exc
    except httpx.HTTPError as exc:
        raise ServiceError(f"The {TITLES[service]} cannot be reached.") from exc
    if response.status_code != 200:
        raise ServiceError(_reason(response), response.status_code)
    try:
        return response.json()
    except ValueError as exc:
        raise ServiceError(f"The {TITLES[service]} sent an unreadable answer.") from exc


def health(service: str) -> str | None:
    """The version of a running service, or None when it is offline."""
    try:
        return str(_call(service, "GET", "/health", timeout=3).get("version", ""))
    except ServiceError:
        return None


def chat(approach: str, message: str, history: list[dict], task: str | None, level: str) -> dict:
    body = {"message": message, "history": history, "level": level}
    return _call(approach, "POST", "/v1/chat", {**body, "task": task} if task else body)


def exercises(topic: str, difficulty: int, kind: str, n: int = 1) -> list[dict]:
    body = {"topic": topic, "difficulty": difficulty, "type": kind, "n": n}
    return _call("moe", "POST", "/v1/exercises", body)["items"]


def grade(body: dict) -> dict:
    return _call("grader", "POST", "/v1/grade", body)


def verify_code(code: str) -> dict:
    return _call("grader", "POST", "/v1/verify", {"content": code, "kind": "code"}, timeout=30)


def stats() -> dict:
    return _call("grader", "GET", "/v1/stats", timeout=10)
