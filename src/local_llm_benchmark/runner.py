from __future__ import annotations

import time

from local_llm_benchmark.models import BenchmarkResult
from local_llm_benchmark.providers import LLMProvider, ProviderError


def _compute_tokens_per_second(
    tokens_generated: int | None,
    eval_duration_ns: int | None,
    latency_ms: float,
) -> float | None:
    if tokens_generated is None:
        return None
    if eval_duration_ns is not None and eval_duration_ns > 0:
        return tokens_generated / (eval_duration_ns / 1_000_000_000)
    if latency_ms > 0:
        return tokens_generated / (latency_ms / 1_000.0)
    return None


def run_benchmark(provider: LLMProvider, model: str, prompt: str) -> BenchmarkResult:
    """Execute a single benchmark prompt against a provider and measure latency."""
    start = time.perf_counter()
    try:
        response = provider.generate(model=model, prompt=prompt)
    except ProviderError as exc:
        latency_ms = (time.perf_counter() - start) * 1_000.0
        return BenchmarkResult(
            model=model,
            prompt=prompt,
            latency_ms=latency_ms,
            tokens_generated=None,
            tokens_per_second=None,
            response_text="",
            error=str(exc),
        )

    latency_ms = (time.perf_counter() - start) * 1_000.0
    tps = _compute_tokens_per_second(
        tokens_generated=response.tokens_generated,
        eval_duration_ns=response.eval_duration_ns,
        latency_ms=latency_ms,
    )
    return BenchmarkResult(
        model=model,
        prompt=prompt,
        latency_ms=latency_ms,
        tokens_generated=response.tokens_generated,
        tokens_per_second=tps,
        response_text=response.text,
    )
