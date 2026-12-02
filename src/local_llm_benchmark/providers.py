from __future__ import annotations

import json
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from local_llm_benchmark.models import ProviderResponse


class ProviderError(RuntimeError):
    """Raised when an LLM provider request fails or returns invalid data."""


class LLMProvider(Protocol):
    """Interface that all local LLM provider adapters must implement."""

    name: str

    def list_models(self) -> list[str]:
        """Return available model identifiers without downloading any models."""
        ...

    def generate(self, model: str, prompt: str) -> ProviderResponse:
        """Run a single non-streaming completion for the given model and prompt."""
        ...


class OllamaProvider:
    """HTTP adapter for a locally running Ollama server."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request_json(
        self, path: str, payload: dict[str, object] | None = None
    ) -> dict[str, object]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Ollama request to {url} failed: {exc}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Invalid JSON from Ollama at {url}: {exc}") from exc

        if not isinstance(parsed, dict):
            raise ProviderError(f"Unexpected JSON payload type from Ollama: {type(parsed).__name__}")
        return parsed

    def list_models(self) -> list[str]:
        data = self._request_json("/api/tags")
        models = data.get("models", [])
        if not isinstance(models, list):
            return []
        return [
            str(item["name"])
            for item in models
            if isinstance(item, dict) and "name" in item
        ]

    def generate(self, model: str, prompt: str) -> ProviderResponse:
        data = self._request_json(
            "/api/generate",
            payload={"model": model, "prompt": prompt, "stream": False},
        )
        text = str(data.get("response", ""))
        raw_tokens = data.get("eval_count")
        tokens_generated = int(raw_tokens) if isinstance(raw_tokens, int) else None
        raw_eval_ns = data.get("eval_duration")
        eval_duration_ns = int(raw_eval_ns) if isinstance(raw_eval_ns, int) else None
        return ProviderResponse(
            text=text,
            tokens_generated=tokens_generated,
            eval_duration_ns=eval_duration_ns,
        )
