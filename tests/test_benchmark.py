from __future__ import annotations

import csv
import io
import json
from io import BytesIO
from pathlib import Path
from typing import Self
from unittest.mock import patch
from urllib.error import URLError

import pytest
from typer.testing import CliRunner

from local_llm_benchmark.cli import app
from local_llm_benchmark.models import ProviderResponse
from local_llm_benchmark.providers import (
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
)
from local_llm_benchmark.reports import summary_to_csv, summary_to_json
from local_llm_benchmark.runner import run_benchmark, run_repeated_benchmark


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

        rep_res = runner.invoke(
            app,
            ["run", "--model", "llama3.2:latest", "--prompt", "hi", "--runs", "3", "--warmup", "1"],
        )
        assert rep_res.exit_code == 0
        assert "3 / 3" in rep_res.stdout
        assert "P95 Latency" in rep_res.stdout


class _CountingProvider:
    name = "counting"

    def __init__(self, fail_on_calls: set[int] | None = None) -> None:
        self.calls = 0
        self.fail_on_calls = fail_on_calls or set()

    def list_models(self) -> list[str]:
        return ["m"]

    def generate(self, model: str, prompt: str) -> ProviderResponse:
        self.calls += 1
        if self.calls in self.fail_on_calls:
            raise ProviderError(f"boom on {self.calls}")
        return ProviderResponse(text="ok", tokens_generated=20, eval_duration_ns=1_000_000_000)


def test_run_repeated_benchmark_executes_warmup_and_aggregates() -> None:
    provider = _CountingProvider()
    summary = run_repeated_benchmark(provider, model="m", prompt="p", runs=3, warmup=2)

    assert provider.calls == 5
    assert summary.warmup_runs == 2
    assert summary.runs == 3
    assert summary.success_count == 3
    assert summary.error_count == 0
    assert summary.min_latency_ms is not None
    assert summary.mean_latency_ms is not None
    assert summary.p95_latency_ms is not None
    assert summary.max_latency_ms is not None
    assert summary.min_latency_ms <= summary.mean_latency_ms <= summary.max_latency_ms
    assert summary.mean_tokens_per_second == pytest.approx(20.0)


def test_run_repeated_benchmark_handles_partial_and_total_failures() -> None:
    partial = _CountingProvider(fail_on_calls={2})
    summary = run_repeated_benchmark(partial, model="m", prompt="p", runs=3, warmup=0)
    assert summary.success_count == 2
    assert summary.error_count == 1
    assert summary.mean_tokens_per_second == pytest.approx(20.0)

    total_fail = _CountingProvider(fail_on_calls={1, 2})
    failed_summary = run_repeated_benchmark(total_fail, model="m", prompt="p", runs=2, warmup=0)
    assert failed_summary.success_count == 0
    assert failed_summary.error_count == 2
    assert failed_summary.min_latency_ms is None
    assert failed_summary.mean_latency_ms is None
    assert failed_summary.p95_latency_ms is None
    assert failed_summary.mean_tokens_per_second is None


class _FakeStreamResponse:
    def __init__(self, lines: list[dict[str, object]]) -> None:
        self._lines = [
            (json.dumps(item) + "\n").encode("utf-8") for item in lines
        ]

    def __iter__(self) -> _FakeStreamResponse:
        return self

    def __next__(self) -> bytes:
        if not self._lines:
            raise StopIteration
        return self._lines.pop(0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_ollama_generate_stream_measures_ttft_and_aggregates_chunks() -> None:
    lines = [
        {"response": "", "done": False},
        {"response": "Hello", "done": False},
        {"response": " world", "done": False},
        {"response": "", "done": True, "eval_count": 2, "eval_duration": 100_000_000},
    ]
    provider = OllamaProvider()
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeStreamResponse(lines)):
        resp = provider.generate_stream("llama3.2:latest", "hi")

    assert resp.text == "Hello world"
    assert resp.ttft_ms is not None
    assert resp.ttft_ms >= 0.0
    assert resp.tokens_generated == 2
    assert resp.eval_duration_ns == 100_000_000


def test_ollama_generate_stream_without_tokens_keeps_ttft_none() -> None:
    lines = [{"response": "", "done": True}]
    provider = OllamaProvider()
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeStreamResponse(lines)):
        resp = provider.generate_stream("llama3.2:latest", "hi")

    assert resp.text == ""
    assert resp.ttft_ms is None
    assert resp.tokens_generated is None


def test_run_benchmark_stream_requires_streaming_support() -> None:
    provider = _MockProvider(ProviderResponse(text="hi"))
    result = run_benchmark(provider, model="m", prompt="p", stream=True)
    assert result.error is not None
    assert "does not support streaming" in result.error


class _StreamingMockProvider(_MockProvider):
    def generate_stream(self, model: str, prompt: str) -> ProviderResponse:
        return ProviderResponse(
            text="streamed",
            tokens_generated=10,
            eval_duration_ns=500_000_000,
            ttft_ms=12.5,
        )


def test_run_repeated_benchmark_stream_and_cli() -> None:
    provider = _StreamingMockProvider()
    summary = run_repeated_benchmark(provider, model="m", prompt="p", runs=2, warmup=0, stream=True)
    assert summary.mean_ttft_ms == pytest.approx(12.5)

    runner = CliRunner()
    with patch("local_llm_benchmark.cli.OllamaProvider", return_value=provider):
        res = runner.invoke(app, ["run", "--model", "m", "--stream"])
        assert res.exit_code == 0
        assert "TTFT (ms)" in res.stdout
        assert "12.50" in res.stdout


def test_run_repeated_benchmark_validates_counts() -> None:
    provider = _CountingProvider()
    with pytest.raises(ValueError, match="runs"):
        run_repeated_benchmark(provider, model="m", prompt="p", runs=0)
    with pytest.raises(ValueError, match="warmup"):
        run_repeated_benchmark(provider, model="m", prompt="p", runs=1, warmup=-1)


class _FakeSSEResponse:
    def __init__(self, events: list[str]) -> None:
        self._lines = [(f"data: {evt}\n\n").encode() for evt in events]

    def __iter__(self) -> _FakeSSEResponse:
        return self

    def __next__(self) -> bytes:
        if not self._lines:
            raise StopIteration
        return self._lines.pop(0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_openai_compatible_provider_list_generate_and_stream() -> None:
    provider = OpenAICompatibleProvider(base_url="http://localhost:1234/v1", api_key="secret")

    models_payload = {"data": [{"id": "qwen2.5-7b-instruct"}, {"id": "mistral-7b"}]}
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeHTTPResponse(models_payload)):
        assert provider.list_models() == ["qwen2.5-7b-instruct", "mistral-7b"]

    chat_payload = {
        "choices": [{"message": {"content": "Latency is response delay."}}],
        "usage": {"completion_tokens": 6},
    }
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeHTTPResponse(chat_payload)):
        resp = provider.generate("qwen2.5-7b-instruct", "define latency")
    assert resp.text == "Latency is response delay."
    assert resp.tokens_generated == 6

    sse_events = [
        json.dumps({"choices": [{"delta": {"content": "Hi"}}]}),
        json.dumps({"choices": [{"delta": {"content": " there"}}]}),
        json.dumps({"choices": [], "usage": {"completion_tokens": 2}}),
        "[DONE]",
    ]
    with patch("local_llm_benchmark.providers.urlopen", return_value=_FakeSSEResponse(sse_events)):
        stream_resp = provider.generate_stream("qwen2.5-7b-instruct", "hi")
    assert stream_resp.text == "Hi there"
    assert stream_resp.tokens_generated == 2
    assert stream_resp.ttft_ms is not None
    assert stream_resp.ttft_ms >= 0.0


def test_cli_provider_selection_and_unknown_provider() -> None:
    runner = CliRunner()
    bad = runner.invoke(app, ["list-models", "--provider", "unknown"])
    assert bad.exit_code == 1
    assert "Unknown provider" in bad.stdout

    with patch(
        "local_llm_benchmark.cli.OpenAICompatibleProvider",
        return_value=_MockProvider(ProviderResponse(text="ok", tokens_generated=5)),
    ):
        ok = runner.invoke(app, ["list-models", "--provider", "openai"])
        assert ok.exit_code == 0
        assert "llama3.2:latest" in ok.stdout


def test_reports_json_csv_and_cli_export(tmp_path: Path) -> None:
    provider = _StreamingMockProvider()
    summary = run_repeated_benchmark(provider, model="m", prompt="p", runs=2, warmup=0, stream=True)

    parsed = json.loads(summary_to_json(summary))
    assert parsed["model"] == "m"
    assert parsed["runs"] == 2
    assert len(parsed["results"]) == 2

    csv_text = summary_to_csv(summary)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0]["run_index"] == "1"
    assert rows[0]["tokens_generated"] == "10"

    none_summary = run_repeated_benchmark(
        _MockProvider(ProviderResponse(text="hi", tokens_generated=None)),
        model="m",
        prompt="p",
        runs=1,
        warmup=0,
    )
    none_rows = list(csv.DictReader(io.StringIO(summary_to_csv(none_summary))))
    assert none_rows[0]["tokens_generated"] == ""
    assert none_rows[0]["ttft_ms"] == ""

    json_out = tmp_path / "out" / "bench.json"
    csv_out = tmp_path / "out" / "bench.csv"
    runner = CliRunner()
    with patch("local_llm_benchmark.cli.OllamaProvider", return_value=provider):
        res = runner.invoke(
            app,
            [
                "run",
                "--model",
                "m",
                "--stream",
                "--json-out",
                str(json_out),
                "--csv-out",
                str(csv_out),
            ],
        )
        assert res.exit_code == 0
        assert json_out.exists()
        assert csv_out.exists()
