from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from pathlib import Path

from local_llm_benchmark.models import BenchmarkSummary

CSV_FIELDS = (
    "model",
    "run_index",
    "latency_ms",
    "ttft_ms",
    "tokens_generated",
    "tokens_per_second",
    "error",
    "timestamp",
)


def summary_to_json(summary: BenchmarkSummary) -> str:
    """Serialize a BenchmarkSummary and its individual runs to formatted JSON."""
    return json.dumps(asdict(summary), indent=2)


def summary_to_csv(summary: BenchmarkSummary) -> str:
    """Serialize individual benchmark run results to CSV, preserving None as empty."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for idx, res in enumerate(summary.results, start=1):
        writer.writerow(
            {
                "model": res.model,
                "run_index": idx,
                "latency_ms": f"{res.latency_ms:.4f}",
                "ttft_ms": f"{res.ttft_ms:.4f}" if res.ttft_ms is not None else "",
                "tokens_generated": (
                    res.tokens_generated if res.tokens_generated is not None else ""
                ),
                "tokens_per_second": (
                    f"{res.tokens_per_second:.4f}"
                    if res.tokens_per_second is not None
                    else ""
                ),
                "error": res.error or "",
                "timestamp": res.timestamp,
            }
        )
    return buf.getvalue()


def write_report(content: str, output_path: str | Path) -> Path:
    """Write a generated report string to disk as UTF-8."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest
