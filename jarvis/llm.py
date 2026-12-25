"""Lightweight LLM client interfaces, .env loading, and rate-limit retry handling for JARVIS."""

from __future__ import annotations

import inspect
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

DEFAULT_LLM_TIMEOUT = 180.0
_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
_DAILY_QUOTA_MARKERS = (
    "per day",
    "per_day",
    "requestsperday",
    "generate_requests_per_model_per_day",
    "daily",
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
)


class LLMError(RuntimeError):
    """Base error raised for LLM client request failures."""

    def __init__(self, message: str = "", *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRateLimitError(LLMError):
    """Raised when rate-limit retries are exhausted."""


class LLMDailyQuotaError(LLMRateLimitError):
    """Raised immediately when an upstream or configured daily quota is exhausted."""


class LLMOutputTruncatedError(LLMError):
    """Raised when an LLM stops early because of output token limits."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str | None = None,
        partial_content: str = "",
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.partial_content = partial_content


def is_truncated_finish_reason(reason: str | None) -> bool:
    """Return True if finish_reason indicates output token truncation."""
    return bool(reason and reason.strip().lower() in _TRUNCATED_FINISH_REASONS)


@dataclass(frozen=True)
class LLMResponse:
    """Structured completion response including finish_reason and token usage."""

    content: str
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def load_dotenv(
    dotenv_path: str | Path = ".env",
    override: bool = False,
) -> dict[str, str]:
    """Load KEY=VALUE pairs from a .env file into os.environ without printing secrets."""
    path = Path(dotenv_path)
    if not path.exists() or not path.is_file():
        return {}

    loaded: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, raw_val = line.partition("=")
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()

        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return loaded


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for any text-completion LLM backend used alongside JARVIS."""

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        """Generate a completion string for the given prompt."""
        ...


class CallableLLMClient:
    """Adapter wrapping a Python callable as an LLMClient."""

    def __init__(self, fn: Callable[..., str]) -> None:
        self._fn = fn
        sig = inspect.signature(fn)
        self._accepts_system = len(sig.parameters) >= 2

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        if self._accepts_system:
            return self._fn(prompt, system_prompt)
        combined = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        return self._fn(combined)


@dataclass
class OpenAICompatibleClient:
    """Zero-dependency HTTP client for OpenAI-compatible chat APIs with retries."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = field(default="", repr=False)
    model: str = "gpt-4o-mini"
    timeout: float = DEFAULT_LLM_TIMEOUT
    temperature: float = 0.0
    max_retries: int = 8
    retry_statuses: frozenset[int] = _RETRYABLE_HTTP_STATUS
    retry_base_delay: float = 2.0
    retry_max_delay: float = 60.0
    max_total_calls: int | None = None
    on_http_attempt: Callable[[], None] | None = field(default=None, repr=False)
    min_request_interval: float = 0.0
    initial_last_request_ts: float | None = field(default=None, repr=False)
    sleep_fn: Callable[[float], None] = field(default=time.sleep, repr=False)
    time_fn: Callable[[], float] = field(default=time.time, repr=False)

    call_count: int = field(default=0, init=False, repr=False)
    retry_count: int = field(default=0, init=False, repr=False)
    total_prompt_tokens: int = field(default=0, init=False, repr=False)
    total_completion_tokens: int = field(default=0, init=False, repr=False)
    last_usage: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    last_finish_reason: str | None = field(default=None, init=False, repr=False)
    last_response: LLMResponse | None = field(default=None, init=False, repr=False)
    _last_request_ts: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._last_request_ts = self.initial_last_request_ts

    def _compute_retry_delay(self, attempt: int, retry_after_header: str | None) -> float:
        backoff = self.retry_base_delay * (2**attempt)
        if retry_after_header:
            try:
                backoff = max(backoff, float(retry_after_header.strip()))
            except ValueError:
                pass
        jitter = random.uniform(0.0, 0.5)
        return min(self.retry_max_delay, backoff + jitter)

    def _redact_secret(self, text: str) -> str:
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "<REDACTED>")
        return text

    def complete_with_metadata(
        self,
        prompt: str,
        system_prompt: str = "",
        *,
        raise_on_truncated: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request and return content with finish_reason & usage."""
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "jarvis-llm/0.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.max_total_calls is not None and self.call_count >= self.max_total_calls:
                raise LLMDailyQuotaError(
                    f"Configured HTTP attempt quota reached ({self.call_count}/{self.max_total_calls})"
                )

            if self.min_request_interval > 0.0 and self._last_request_ts is not None:
                elapsed = self.time_fn() - self._last_request_ts
                wait_sec = self.min_request_interval - elapsed
                if wait_sec > 0.0:
                    self.sleep_fn(wait_sec)

            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            self._last_request_ts = self.time_fn()
            self.call_count += 1
            if self.on_http_attempt is not None:
                self.on_http_attempt()

            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                status = getattr(exc, "code", 0)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    body = ""
                safe_msg = self._redact_secret(f"LLM HTTP {status}: {body or exc.reason}")
                if status == 429 and any(m in body.lower() for m in _DAILY_QUOTA_MARKERS):
                    raise LLMDailyQuotaError(f"Daily quota exhausted: {safe_msg}", status_code=status) from exc
                if status in self.retry_statuses and attempt < self.max_retries:
                    delay = self._compute_retry_delay(attempt, retry_after)
                    self.retry_count += 1
                    self.sleep_fn(delay)
                    last_error = (
                        LLMRateLimitError(safe_msg, status_code=status)
                        if status == 429
                        else LLMError(safe_msg, status_code=status)
                    )
                    continue
                if status == 429:
                    raise LLMRateLimitError(safe_msg, status_code=status) from exc
                raise LLMError(safe_msg, status_code=status) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                safe_msg = self._redact_secret(f"LLM HTTP request failed: {exc}")
                if attempt < self.max_retries:
                    delay = self._compute_retry_delay(attempt, None)
                    self.retry_count += 1
                    self.sleep_fn(delay)
                    last_error = LLMError(safe_msg)
                    continue
                raise LLMError(safe_msg) from exc
            except json.JSONDecodeError as exc:
                raise LLMError(f"LLM response was not valid JSON: {exc}") from exc
        else:
            raise last_error or LLMError("LLM request failed after retries")

        pt = 0
        ct = 0
        usage = data.get("usage")
        if isinstance(usage, dict):
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            self.total_prompt_tokens += pt
            self.total_completion_tokens += ct
            self.last_usage = {"prompt_tokens": pt, "completion_tokens": ct}

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("LLM response contained no choices")
        choice = choices[0]
        raw_reason = choice.get("finish_reason")
        finish_reason = str(raw_reason) if raw_reason is not None else None
        self.last_finish_reason = finish_reason

        message = choice.get("message") or {}
        content = message.get("content")
        content_str = content if isinstance(content, str) else ""
        response = LLMResponse(
            content=content_str,
            finish_reason=finish_reason,
            prompt_tokens=pt,
            completion_tokens=ct,
        )
        self.last_response = response

        if is_truncated_finish_reason(finish_reason):
            if raise_on_truncated:
                raise LLMOutputTruncatedError(
                    f"LLM output truncated (finish_reason={finish_reason!r})",
                    finish_reason=finish_reason,
                    partial_content=content_str,
                )
        elif finish_reason is not None and finish_reason.strip().lower() not in {"", "stop"}:
            raise LLMError(f"LLM completion stopped early with finish_reason={finish_reason!r}")

        if not isinstance(content, str):
            raise LLMError("LLM response choice had no text content")
        return response

    def complete(self, prompt: str, system_prompt: str = "") -> str:
        return self.complete_with_metadata(
            prompt, system_prompt=system_prompt, raise_on_truncated=False
        ).content


def auto_detect_llm_client(
    dotenv_path: str | Path | None = ".env",
    timeout: float | None = None,
    max_retries: int | None = None,
    retry_statuses: frozenset[int] | None = None,
    max_total_calls: int | None = None,
    on_http_attempt: Callable[[], None] | None = None,
    model: str | None = None,
    min_request_interval: float = 0.0,
    initial_last_request_ts: float | None = None,
) -> LLMClient | None:
    """Load optional .env and return an OpenAICompatibleClient if configured, else None."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)

    base_url = os.environ.get("JARVIS_LLM_BASE_URL", "").strip()
    api_key = os.environ.get("JARVIS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    resolved_model = (model or os.environ.get("JARVIS_LLM_MODEL") or "gpt-4o-mini").strip()

    eff_timeout = timeout
    if eff_timeout is None:
        raw_timeout = os.environ.get("JARVIS_LLM_TIMEOUT", "").strip()
        if raw_timeout:
            try:
                eff_timeout = float(raw_timeout)
            except ValueError:
                eff_timeout = DEFAULT_LLM_TIMEOUT
        else:
            eff_timeout = DEFAULT_LLM_TIMEOUT

    if base_url or api_key:
        kwargs: dict[str, Any] = {
            "base_url": base_url or "https://api.openai.com/v1",
            "api_key": api_key.strip(),
            "model": resolved_model or "gpt-4o-mini",
            "timeout": eff_timeout,
            "max_total_calls": max_total_calls,
            "on_http_attempt": on_http_attempt,
            "min_request_interval": min_request_interval,
            "initial_last_request_ts": initial_last_request_ts,
        }
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        if retry_statuses is not None:
            kwargs["retry_statuses"] = retry_statuses
        return OpenAICompatibleClient(**kwargs)
    return None
