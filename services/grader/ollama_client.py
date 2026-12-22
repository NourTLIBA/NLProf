"""Ollama HTTP client and environment configuration for the NLProf Grader Service.

Implements ``LLMClient`` using Python's standard library ``urllib`` to call
Ollama's ``/api/chat`` endpoint with structured JSON mode enabled, keeping
``TheoryScorer`` and ``AnswerGuard`` completely provider-independent.
"""

from __future__ import annotations

import json
import os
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

ENV_LLM_PROVIDER = "NLPROF_LLM_PROVIDER"
ENV_OLLAMA_URL = "NLPROF_OLLAMA_URL"
ENV_LLM_MODEL = "NLPROF_LLM_MODEL"
ENV_LLM_TEMPERATURE = "NLPROF_LLM_TEMPERATURE"
ENV_LLM_MAX_TOKENS = "NLPROF_LLM_MAX_TOKENS"
ENV_LLM_TIMEOUT_SECONDS = "NLPROF_LLM_TIMEOUT_SECONDS"
ENV_LLM_MAX_JSON_RETRIES = "NLPROF_LLM_MAX_JSON_RETRIES"


def _validate_http_url(raw_url: str, source_name: str) -> str:
    """Validate and normalize an HTTP(S) base URL without embedded credentials."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{source_name} must not contain embedded credentials.")
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(
            f"{source_name} must be a valid http:// or https:// URL, got {raw_url!r}."
        )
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
        os.environ.get(ENV_LLM_MODEL, "").strip()
        or os.environ.get("OLLAMA_MODEL", "").strip()
        or DEFAULT_OLLAMA_MODEL
    )
    temperature = _parse_env_float(ENV_LLM_TEMPERATURE, 0.0)
    max_tokens = _parse_env_int(ENV_LLM_MAX_TOKENS, 2048)
    timeout_seconds = _parse_env_float(ENV_LLM_TIMEOUT_SECONDS, 30.0)
    max_json_retries = _parse_env_int(ENV_LLM_MAX_JSON_RETRIES, 2)
    return LLMConfig(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        max_json_retries=max_json_retries,
    )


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

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = resolve_ollama_base_url(base_url)
        self.chat_url = f"{self.base_url}/api/chat"

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        config: LLMConfig,
    ) -> dict[str, Any]:
        """Send a non-streaming JSON-mode chat request to Ollama and parse the JSON object."""
        payload = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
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
            with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise LLMProviderError(
                f"Ollama returned HTTP {exc.code} from '{self.chat_url}': {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LLMTimeoutError(
                    f"Ollama request timed out after {config.timeout_seconds}s: {exc.reason}"
                ) from exc
            raise LLMProviderError(
                f"Failed to connect to Ollama at '{self.chat_url}': {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Ollama request timed out after {config.timeout_seconds}s: {exc}"
            ) from exc
        except OSError as exc:
            raise LLMProviderError(
                f"Network error communicating with Ollama at '{self.chat_url}': {exc}"
            ) from exc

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
            raise LLMResponseValidationError(
                f"Ollama model returned invalid JSON content: {exc}"
            ) from exc

        if not isinstance(parsed_content, dict):
            raise LLMResponseValidationError(
                "Ollama model JSON output root must be a JSON object."
            )

        return parsed_content
