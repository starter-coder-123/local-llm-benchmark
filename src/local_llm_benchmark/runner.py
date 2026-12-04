from __future__ import annotations

import statistics
import time

from local_llm_benchmark.models import BenchmarkResult, BenchmarkSummary
from local_llm_benchmark.providers import LLMProvider, ProviderError


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) from a non-empty sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + frac * (sorted_values[high] - sorted_values[low])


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


def run_benchmark(
    provider: LLMProvider,
    model: str,
    prompt: str,
    *,
    stream: bool = False,
) -> BenchmarkResult:
    """Execute a single benchmark prompt against a provider and measure latency."""
    start = time.perf_counter()
    try:
        if stream:
            stream_fn = getattr(provider, "generate_stream", None)
            if stream_fn is None:
                raise ProviderError(
                    f"Provider '{provider.name}' does not support streaming."
                )
            response = stream_fn(model=model, prompt=prompt)
        else:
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
            ttft_ms=None,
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
        ttft_ms=response.ttft_ms,
    )


def run_repeated_benchmark(
    provider: LLMProvider,
    model: str,
    prompt: str,
    runs: int = 3,
    warmup: int = 1,
    *,
    stream: bool = False,
) -> BenchmarkSummary:
    """Run optional warm-up iterations followed by repeated measured benchmark runs."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be 0 or greater")

    for _ in range(warmup):
        run_benchmark(provider=provider, model=model, prompt=prompt, stream=stream)

    results = [
        run_benchmark(provider=provider, model=model, prompt=prompt, stream=stream)
        for _ in range(runs)
    ]

    latencies = sorted(r.latency_ms for r in results if r.error is None)
    tps_values = [
        r.tokens_per_second
        for r in results
        if r.error is None and r.tokens_per_second is not None
    ]
    ttft_values = [
        r.ttft_ms
        for r in results
        if r.error is None and r.ttft_ms is not None
    ]
    success_count = len(latencies)
    error_count = runs - success_count

    return BenchmarkSummary(
        model=model,
        prompt=prompt,
        runs=runs,
        warmup_runs=warmup,
        success_count=success_count,
        error_count=error_count,
        min_latency_ms=latencies[0] if latencies else None,
        mean_latency_ms=statistics.fmean(latencies) if latencies else None,
        max_latency_ms=latencies[-1] if latencies else None,
        p95_latency_ms=_percentile(latencies, 95.0) if latencies else None,
        mean_tokens_per_second=statistics.fmean(tps_values) if tps_values else None,
        results=results,
        mean_ttft_ms=statistics.fmean(ttft_values) if ttft_values else None,
    )
