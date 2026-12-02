from __future__ import annotations

import json
from io import BytesIO
from typing import Self
from unittest.mock import patch
from urllib.error import URLError

import pytest
from typer.testing import CliRunner

from local_llm_benchmark.cli import app
from local_llm_benchmark.models import ProviderResponse
from local_llm_benchmark.providers import OllamaProvider, ProviderError
from local_llm_benchmark.runner import run_benchmark


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._buf = BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _MockProvider:
    name = "mock"

    def __init__(self, response: ProviderResponse | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error

    def list_models(self) -> list[str]:
        return ["llama3.2:latest", "qwen2.5:7b"]

    def generate(self, model: str, prompt: str) -> ProviderResponse:
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def test_ollama_list_models_parses_tags() -> None:
    payload = {"models": [{"name": "llama3.2:latest"}, {"name": "mistral:7b"}]}
    provider = OllamaProvider(base_url="http://localhost:11434")
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeHTTPResponse(payload)):
        models = provider.list_models()
    assert models == ["llama3.2:latest", "mistral:7b"]


def test_ollama_generate_preserves_missing_token_counts() -> None:
    payload = {"response": "hello world"}
    provider = OllamaProvider()
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeHTTPResponse(payload)):
        resp = provider.generate("llama3.2:latest", "hi")
    assert resp.text == "hello world"
    assert resp.tokens_generated is None
    assert resp.eval_duration_ns is None


def test_ollama_connection_error_raises_provider_error() -> None:
    provider = OllamaProvider()
    with (
        patch("local_llm_benchmark.providers.urlopen", side_effect=URLError("connection refused")),
        pytest.raises(ProviderError, match="failed"),
    ):
        provider.list_models()


def test_run_benchmark_computes_tps_from_eval_duration() -> None:
    provider = _MockProvider(
        ProviderResponse(text="ok", tokens_generated=50, eval_duration_ns=2_000_000_000)
    )
    result = run_benchmark(provider, model="llama3.2:latest", prompt="test")
    assert result.error is None
    assert result.latency_ms >= 0.0
    assert result.tokens_generated == 50
    assert result.tokens_per_second == pytest.approx(25.0)


def test_run_benchmark_distinguishes_zero_tokens_from_unavailable() -> None:
    zero_provider = _MockProvider(ProviderResponse(text="", tokens_generated=0, eval_duration_ns=1_000_000_000))
    zero_res = run_benchmark(zero_provider, model="m", prompt="p")
    assert zero_res.tokens_generated == 0
    assert zero_res.tokens_per_second == 0.0

    none_provider = _MockProvider(ProviderResponse(text="hi", tokens_generated=None))
    none_res = run_benchmark(none_provider, model="m", prompt="p")
    assert none_res.tokens_generated is None
    assert none_res.tokens_per_second is None


def test_run_benchmark_captures_provider_error() -> None:
    provider = _MockProvider(error=ProviderError("server down"))
    result = run_benchmark(provider, model="m", prompt="p")
    assert result.error == "server down"
    assert result.tokens_generated is None
    assert result.tokens_per_second is None


def test_cli_list_models_and_run() -> None:
    runner = CliRunner()
    with patch("local_llm_benchmark.cli.OllamaProvider", return_value=_MockProvider(
        ProviderResponse(text="hi", tokens_generated=10, eval_duration_ns=500_000_000)
    )):
        list_res = runner.invoke(app, ["list-models"])
        assert list_res.exit_code == 0
        assert "llama3.2:latest" in list_res.stdout

        run_res = runner.invoke(app, ["run", "--model", "llama3.2:latest", "--prompt", "hi"])
        assert run_res.exit_code == 0
        assert "20.00" in run_res.stdout
