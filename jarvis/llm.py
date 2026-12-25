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


class LLMRateLimitError(LLMError):
    """Raised when rate-limit retries are exhausted."""


class LLMDailyQuotaError(LLMRateLimitError):
    """Raised immediately when an upstream daily or billing quota is exhausted."""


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
    retry_base_delay: float = 2.0
    retry_max_delay: float = 60.0
    sleep_fn: Callable[[float], None] = field(default=time.sleep, repr=False)

    call_count: int = field(default=0, init=False, repr=False)
    retry_count: int = field(default=0, init=False, repr=False)
    total_prompt_tokens: int = field(default=0, init=False, repr=False)
    total_completion_tokens: int = field(default=0, init=False, repr=False)
    last_usage: dict[str, int] = field(default_factory=dict, init=False, repr=False)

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

    def complete(self, prompt: str, system_prompt: str = "") -> str:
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

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            self.call_count += 1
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
                    raise LLMDailyQuotaError(f"Daily quota exhausted: {safe_msg}") from exc
                if status in _RETRYABLE_HTTP_STATUS and attempt < self.max_retries:
                    delay = self._compute_retry_delay(attempt, retry_after)
                    self.retry_count += 1
                    self.sleep_fn(delay)
                    last_error = LLMRateLimitError(safe_msg) if status == 429 else LLMError(safe_msg)
                    continue
                if status == 429:
                    raise LLMRateLimitError(safe_msg) from exc
                raise LLMError(safe_msg) from exc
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
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMError("LLM response choice had no text content")
        return content


def auto_detect_llm_client(
    dotenv_path: str | Path | None = ".env",
    timeout: float | None = None,
) -> LLMClient | None:
    """Load optional .env and return an OpenAICompatibleClient if configured, else None."""
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)

    base_url = os.environ.get("JARVIS_LLM_BASE_URL", "").strip()
    api_key = os.environ.get("JARVIS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("JARVIS_LLM_MODEL", "gpt-4o-mini").strip()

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
        return OpenAICompatibleClient(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key.strip(),
            model=model or "gpt-4o-mini",
            timeout=eff_timeout,
        )
    return None
