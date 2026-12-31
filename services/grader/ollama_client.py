"""Ollama HTTP client and environment configuration for the NLProf Grader Service.

Implements ``LLMClient`` using Python's standard library ``urllib`` to call
Ollama's ``/api/chat`` endpoint with structured JSON mode enabled, keeping
``TheoryScorer`` and ``AnswerGuard`` completely provider-independent.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from theory_scorer import (
    LLMConfig,
    LLMProviderError,
    LLMResponseValidationError,
    LLMTimeoutError,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA_MAX_TOKENS = 1024
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 90.0
DEFAULT_OLLAMA_MAX_JSON_RETRIES = 1
DEFAULT_OLLAMA_MAX_CONCURRENCY = 1

ENV_LLM_PROVIDER = "NLPROF_LLM_PROVIDER"
ENV_OLLAMA_URL = "NLPROF_OLLAMA_URL"
ENV_LLM_MODEL = "NLPROF_LLM_MODEL"
ENV_LLM_TEMPERATURE = "NLPROF_LLM_TEMPERATURE"
ENV_LLM_MAX_TOKENS = "NLPROF_LLM_MAX_TOKENS"
ENV_LLM_TIMEOUT_SECONDS = "NLPROF_LLM_TIMEOUT_SECONDS"
ENV_LLM_MAX_JSON_RETRIES = "NLPROF_LLM_MAX_JSON_RETRIES"
ENV_OLLAMA_MAX_CONCURRENCY = "NLPROF_OLLAMA_MAX_CONCURRENCY"
ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS = "NLPROF_OLLAMA_QUEUE_TIMEOUT_SECONDS"


def _validate_http_url(raw_url: str, source_name: str) -> str:
    """Validate and normalize an HTTP(S) base URL without embedded credentials."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{source_name} must not contain embedded credentials.")
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{source_name} must be a valid http:// or https:// URL, got {raw_url!r}.")
    return cleaned


def resolve_ollama_base_url(base_url: str | None = None) -> str:
    """Resolve the Ollama base URL from an explicit value or environment variables.

    Precedence:
    1. Explicit ``base_url`` argument
    2. ``NLPROF_OLLAMA_URL``
    3. ``OLLAMA_BASE_URL``
    4. ``OLLAMA_HOST`` (prepending ``http://`` if no scheme is included)
    5. ``http://127.0.0.1:11434``
    """
    if base_url is not None:
        return _validate_http_url(base_url, "base_url")

    for env_name in (ENV_OLLAMA_URL, "OLLAMA_BASE_URL"):
        env_val = os.environ.get(env_name)
        if env_val is not None and env_val.strip():
            return _validate_http_url(env_val, env_name)

    ollama_host = os.environ.get("OLLAMA_HOST")
    if ollama_host is not None and ollama_host.strip():
        candidate = ollama_host.strip()
        if "://" not in candidate:
            candidate = f"http://{candidate}"
        return _validate_http_url(candidate, "OLLAMA_HOST")

    return DEFAULT_OLLAMA_URL


def _parse_env_float(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a valid float, got {raw!r}.") from exc


def _parse_env_int(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a valid integer, got {raw!r}.") from exc


def build_ollama_llm_config_from_env() -> LLMConfig:
    """Build an ``LLMConfig`` for Ollama from environment variables."""
    model = (
        os.environ.get(ENV_LLM_MODEL, "").strip() or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL
    )
    temperature = _parse_env_float(ENV_LLM_TEMPERATURE, 0.0)
    max_tokens = _parse_env_int(ENV_LLM_MAX_TOKENS, DEFAULT_OLLAMA_MAX_TOKENS)
    timeout_seconds = _parse_env_float(ENV_LLM_TIMEOUT_SECONDS, DEFAULT_OLLAMA_TIMEOUT_SECONDS)
    max_json_retries = _parse_env_int(ENV_LLM_MAX_JSON_RETRIES, DEFAULT_OLLAMA_MAX_JSON_RETRIES)
    return LLMConfig(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_json_retries=max_json_retries,
    )


def resolve_ollama_max_concurrency(max_concurrent_requests: int | None = None) -> int:
    """Resolve and validate the max concurrent Ollama HTTP requests limit."""
    if max_concurrent_requests is not None:
        if isinstance(max_concurrent_requests, bool) or not isinstance(max_concurrent_requests, int):
            raise ValueError("max_concurrent_requests must be a positive integer.")
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be >= 1.")
        return max_concurrent_requests

    value = _parse_env_int(ENV_OLLAMA_MAX_CONCURRENCY, DEFAULT_OLLAMA_MAX_CONCURRENCY)
    if value < 1:
        raise ValueError(f"{ENV_OLLAMA_MAX_CONCURRENCY} must be >= 1, got {value}.")
    return value


def resolve_ollama_queue_timeout(queue_timeout_seconds: float | None = None) -> float | None:
    """Resolve optional queue timeout for waiting on an Ollama concurrency slot."""
    if queue_timeout_seconds is not None:
        if isinstance(queue_timeout_seconds, bool) or not isinstance(queue_timeout_seconds, (int, float)):
            raise ValueError("queue_timeout_seconds must be a non-negative finite number.")
        val = float(queue_timeout_seconds)
        if not math.isfinite(val) or val < 0:
            raise ValueError("queue_timeout_seconds must be non-negative and finite.")
        return val

    raw = os.environ.get(ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS)
    if raw is None or not raw.strip():
        return None
    val = _parse_env_float(ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS, 0.0)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"{ENV_OLLAMA_QUEUE_TIMEOUT_SECONDS} must be non-negative and finite, got {val}.")
    return val


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    """Read a bounded snippet from an HTTP error response body for diagnostics."""
    try:
        raw = exc.read(512)
    except (OSError, ValueError):
        return str(exc.reason)
    if not raw:
        return str(exc.reason)
    text = raw.decode("utf-8", errors="replace").strip()
    return text or str(exc.reason)


class OllamaLLMClient:
    """Real ``LLMClient`` implementation backed by Ollama's ``/api/chat`` endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        max_concurrent_requests: int | None = None,
        queue_timeout_seconds: float | None = None,
    ) -> None:
        self.base_url = resolve_ollama_base_url(base_url)
        self.chat_url = f"{self.base_url}/api/chat"
        self.max_concurrent_requests = resolve_ollama_max_concurrency(max_concurrent_requests)
        self.queue_timeout_seconds = resolve_ollama_queue_timeout(queue_timeout_seconds)
        self._semaphore = threading.BoundedSemaphore(self.max_concurrent_requests)
        self._state_lock = threading.Lock()
        self._active_requests = 0

    @property
    def active_requests(self) -> int:
        """Return the number of in-flight requests currently holding an Ollama permit."""
        with self._state_lock:
            return self._active_requests

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        config: LLMConfig,
    ) -> dict[str, Any]:
        """Send a non-streaming JSON-mode chat request to Ollama and parse the JSON object."""
        if self._semaphore.acquire(blocking=False):
            queue_wait_s = 0.0
        else:
            wait_limit = (
                self.queue_timeout_seconds if self.queue_timeout_seconds is not None else config.timeout_seconds
            )
            queue_start = time.monotonic()
            acquired = self._semaphore.acquire(timeout=wait_limit)
            queue_wait_s = time.monotonic() - queue_start
            if not acquired:
                raise LLMTimeoutError(
                    f"Ollama concurrency limit ({self.max_concurrent_requests}) reached; "
                    f"timed out waiting {wait_limit}s for an available slot."
                )

        with self._state_lock:
            self._active_requests += 1
        try:
            # When using the shared request timeout as queue budget, deduct queue wait
            # so a queued request does not silently double its total timeout.
            if self.queue_timeout_seconds is None and queue_wait_s > 0.0:
                http_timeout = config.timeout_seconds - queue_wait_s
                if http_timeout <= 0.0:
                    raise LLMTimeoutError(
                        f"Ollama request timed out after waiting {queue_wait_s:.2f}s in queue "
                        f"(timeout budget {config.timeout_seconds}s)."
                    )
            else:
                http_timeout = config.timeout_seconds
            return self._send_chat_request(system_prompt, user_prompt, config, http_timeout)
        finally:
            with self._state_lock:
                self._active_requests -= 1
            self._semaphore.release()

    def _send_chat_request(
        self,
        system_prompt: str,
        user_prompt: str,
        config: LLMConfig,
        http_timeout: float,
    ) -> dict[str, Any]:
        """Perform the HTTP POST to Ollama while holding a concurrency permit."""
        response_format: str | dict[str, Any] = config.response_schema if config.response_schema is not None else "json"
        payload = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": response_format,
            "options": {
                "temperature": config.temperature,
                "num_predict": config.max_tokens,
            },
        }
        encoded_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.chat_url,
            data=encoded_body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=http_timeout) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise LLMProviderError(f"Ollama returned HTTP {exc.code} from '{self.chat_url}': {detail}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LLMTimeoutError(f"Ollama request timed out after {http_timeout:.2f}s: {exc.reason}") from exc
            raise LLMProviderError(f"Failed to connect to Ollama at '{self.chat_url}': {exc.reason}") from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(f"Ollama request timed out after {http_timeout:.2f}s: {exc}") from exc
        except OSError as exc:
            raise LLMProviderError(f"Network error communicating with Ollama at '{self.chat_url}': {exc}") from exc

        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LLMProviderError(f"Ollama returned non-UTF-8 response bytes: {exc}") from exc

        if not raw_text.strip():
            raise LLMProviderError("Ollama returned an empty HTTP response body.")

        try:
            envelope = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(f"Ollama returned malformed JSON envelope: {exc}") from exc

        if not isinstance(envelope, dict):
            raise LLMProviderError("Ollama response envelope must be a JSON object.")

        if envelope.get("error"):
            err_detail = str(envelope["error"]).strip()[:512]
            raise LLMProviderError(f"Ollama error: {err_detail}")

        message = envelope.get("message")
        if not isinstance(message, dict):
            raise LLMProviderError("Ollama response envelope is missing a 'message' object.")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError("Ollama response message is missing non-empty 'content'.")

        try:
            parsed_content = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMResponseValidationError(f"Ollama model returned invalid JSON content: {exc}") from exc

        if not isinstance(parsed_content, dict):
            raise LLMResponseValidationError("Ollama model JSON output root must be a JSON object.")

        return parsed_content
