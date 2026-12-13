from __future__ import annotations

import json
import time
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


def _request_json(
    url: str,
    payload: dict[str, object] | None = None,
    *,
    timeout: float = 60.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, object]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"Request to {url} failed: {exc}") from exc

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(f"Invalid JSON from {url}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ProviderError(f"Unexpected JSON payload type from {url}: {type(parsed).__name__}")
    return parsed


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
        return _request_json(f"{self.base_url}{path}", payload=payload, timeout=self.timeout)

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

    def generate_stream(self, model: str, prompt: str) -> ProviderResponse:
        """Run a streaming completion and measure Time to First Token (TTFT)."""
        url = f"{self.base_url}/api/generate"
        data = json.dumps({"model": model, "prompt": prompt, "stream": True}).encode("utf-8")
        req = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        chunks: list[str] = []
        ttft_ms: float | None = None
        tokens_generated: int | None = None
        eval_duration_ns: int | None = None
        start = time.perf_counter()

        try:
            with urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"Invalid NDJSON chunk from Ollama at {url}: {exc}"
                        ) from exc
                    if not isinstance(chunk, dict):
                        raise ProviderError(
                            f"Unexpected chunk type from Ollama: {type(chunk).__name__}"
                        )
                    token = str(chunk.get("response", ""))
                    if token:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - start) * 1_000.0
                        chunks.append(token)
                    if chunk.get("done"):
                        raw_tokens = chunk.get("eval_count")
                        if isinstance(raw_tokens, int):
                            tokens_generated = raw_tokens
                        raw_eval_ns = chunk.get("eval_duration")
                        if isinstance(raw_eval_ns, int):
                            eval_duration_ns = raw_eval_ns
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Ollama stream request to {url} failed: {exc}") from exc

        return ProviderResponse(
            text="".join(chunks),
            tokens_generated=tokens_generated,
            eval_duration_ns=eval_duration_ns,
            ttft_ms=ttft_ms,
        )


class OpenAICompatibleProvider:
    """HTTP adapter for OpenAI-compatible local servers (LM Studio, vLLM, llama.cpp)."""

    name = "openai"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def list_models(self) -> list[str]:
        data = _request_json(
            f"{self.base_url}/models",
            timeout=self.timeout,
            extra_headers=self._headers(),
        )
        items = data.get("data", [])
        if not isinstance(items, list):
            return []
        return [
            str(item["id"])
            for item in items
            if isinstance(item, dict) and "id" in item
        ]

    def generate(self, model: str, prompt: str) -> ProviderResponse:
        data = _request_json(
            f"{self.base_url}/chat/completions",
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=self.timeout,
            extra_headers=self._headers(),
        )
        choices = data.get("choices", [])
        text = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message", {})
            if isinstance(msg, dict):
                text = str(msg.get("content") or "")

        usage = data.get("usage")
        tokens_generated: int | None = None
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            tokens_generated = int(usage["completion_tokens"])

        return ProviderResponse(text=text, tokens_generated=tokens_generated)

    def generate_stream(self, model: str, prompt: str) -> ProviderResponse:
        """Run a streaming chat completion (SSE) and measure Time to First Token."""
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {"Content-Type": "application/json", **self._headers()}
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        chunks: list[str] = []
        ttft_ms: float | None = None
        tokens_generated: int | None = None
        start = time.perf_counter()

        try:
            with urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"Invalid SSE JSON chunk from {url}: {exc}"
                        ) from exc
                    if not isinstance(chunk, dict):
                        continue
                    choices = chunk.get("choices", [])
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta", {})
                        if isinstance(delta, dict):
                            token = str(delta.get("content") or "")
                            if token:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - start) * 1_000.0
                                chunks.append(token)
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                        tokens_generated = int(usage["completion_tokens"])
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"OpenAI-compatible stream request to {url} failed: {exc}") from exc

        return ProviderResponse(
            text="".join(chunks),
            tokens_generated=tokens_generated,
            ttft_ms=ttft_ms,
        )
