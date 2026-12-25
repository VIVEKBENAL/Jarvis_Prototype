"""Lightweight LLM client interfaces for JARVIS."""

from __future__ import annotations

import inspect
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable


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
    """Zero-dependency HTTP client for OpenAI-compatible chat completion APIs."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout: float = 30.0
    temperature: float = 0.0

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

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM HTTP request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response contained no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("LLM response choice had no text content")
        return content


def auto_detect_llm_client() -> LLMClient | None:
    """Return an OpenAICompatibleClient when environment config is present, else None."""
    base_url = os.environ.get("JARVIS_LLM_BASE_URL", "").strip()
    api_key = os.environ.get("JARVIS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("JARVIS_LLM_MODEL", "gpt-4o-mini").strip()

    if base_url or api_key:
        return OpenAICompatibleClient(
            base_url=base_url or "https://api.openai.com/v1",
            api_key=api_key.strip(),
            model=model or "gpt-4o-mini",
        )
    return None
