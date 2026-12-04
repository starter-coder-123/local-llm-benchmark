from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(slots=True)
class ProviderResponse:
    """Normalized response returned by an LLM provider."""

    text: str
    tokens_generated: int | None = None
    eval_duration_ns: int | None = None
    ttft_ms: float | None = None


@dataclass(slots=True)
class BenchmarkResult:
    """Measured outcome of a single benchmark prompt execution."""

    model: str
    prompt: str
    latency_ms: float
    tokens_generated: int | None
    tokens_per_second: float | None
    response_text: str
    ttft_ms: float | None = None
    error: str | None = None
    timestamp: str = field(default_factory=_utc_now_iso)


@dataclass(slots=True)
class BenchmarkSummary:
    """Aggregated statistics across repeated benchmark runs."""

    model: str
    prompt: str
    runs: int
    warmup_runs: int
    success_count: int
    error_count: int
    min_latency_ms: float | None
    mean_latency_ms: float | None
    max_latency_ms: float | None
    p95_latency_ms: float | None
    mean_tokens_per_second: float | None
    results: list[BenchmarkResult]
    mean_ttft_ms: float | None = None
