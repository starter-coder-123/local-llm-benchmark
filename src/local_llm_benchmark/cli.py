from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from local_llm_benchmark.providers import (
    LLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
)
from local_llm_benchmark.reports import summary_to_csv, summary_to_json, write_report
from local_llm_benchmark.runner import run_repeated_benchmark

app = typer.Typer(help="Benchmark locally running Large Language Models.")
console = Console()


def _build_provider(
    provider_name: str,
    base_url: str | None,
    api_key: str | None,
) -> LLMProvider:
    normalized = provider_name.strip().lower()
    if normalized == "ollama":
        return OllamaProvider(base_url=base_url or "http://localhost:11434")
    if normalized == "openai":
        return OpenAICompatibleProvider(
            base_url=base_url or "http://localhost:1234/v1",
            api_key=api_key,
        )
    console.print(f"[red]Unknown provider:[/red] {provider_name} (expected 'ollama' or 'openai')")
    raise typer.Exit(code=1)


@app.command("list-models")
def list_models(
    provider_name: str = typer.Option(
        "ollama", "--provider", help="Provider adapter ('ollama' or 'openai')."
    ),
    base_url: str | None = typer.Option(
        None, help="Base URL of the local LLM server (defaults per provider)."
    ),
    api_key: str | None = typer.Option(
        None, help="Optional API key for OpenAI-compatible servers."
    ),
) -> None:
    """List models currently available on the local LLM server."""
    provider = _build_provider(provider_name, base_url, api_key)
    try:
        models = provider.list_models()
    except ProviderError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not models:
        console.print("No local models found.")
        return

    table = Table(title=f"Available Local Models ({provider.name})")
    table.add_column("Model", style="cyan")
    for name in models:
        table.add_row(name)
    console.print(table)


@app.command("run")
def run(
    model: str = typer.Option(..., "--model", "-m", help="Model name to benchmark."),
    prompt: str = typer.Option(
        "Explain what latency means in LLM inference in two sentences.",
        "--prompt",
        "-p",
        help="Prompt to send to the model.",
    ),
    runs: int = typer.Option(1, "--runs", "-n", min=1, help="Number of measured benchmark runs."),
    warmup: int = typer.Option(0, "--warmup", "-w", min=0, help="Warm-up runs before measuring."),
    stream: bool = typer.Option(
        False, "--stream", "-s", help="Use streaming mode to measure Time to First Token (TTFT)."
    ),
    provider_name: str = typer.Option(
        "ollama", "--provider", help="Provider adapter ('ollama' or 'openai')."
    ),
    base_url: str | None = typer.Option(
        None, help="Base URL of the local LLM server (defaults per provider)."
    ),
    api_key: str | None = typer.Option(
        None, help="Optional API key for OpenAI-compatible servers."
    ),
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional path to export benchmark results as JSON."),
    ] = None,
    csv_out: Annotated[
        Path | None,
        typer.Option("--csv-out", help="Optional path to export benchmark runs as CSV."),
    ] = None,
) -> None:
    """Run one or more benchmark iterations against a local model."""
    provider = _build_provider(provider_name, base_url, api_key)
    summary = run_repeated_benchmark(
        provider=provider, model=model, prompt=prompt, runs=runs, warmup=warmup, stream=stream
    )

    if json_out is not None:
        dest = write_report(summary_to_json(summary), json_out)
        console.print(f"[green]JSON report written to:[/green] {dest}")
    if csv_out is not None:
        dest = write_report(summary_to_csv(summary), csv_out)
        console.print(f"[green]CSV report written to:[/green] {dest}")

    if summary.success_count == 0:
        first_err = summary.results[0].error if summary.results else "Unknown error"
        console.print(f"[red]Benchmark failed:[/red] {first_err}")
        raise typer.Exit(code=1)

    table = Table(title=f"Benchmark Result: {summary.model}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    if runs == 1:
        result = summary.results[0]
        table.add_row("Latency (ms)", f"{result.latency_ms:.2f}")
        if stream or result.ttft_ms is not None:
            table.add_row(
                "TTFT (ms)",
                f"{result.ttft_ms:.2f}" if result.ttft_ms is not None else "N/A",
            )
        table.add_row(
            "Tokens Generated",
            str(result.tokens_generated) if result.tokens_generated is not None else "N/A",
        )
        table.add_row(
            "Tokens / sec",
            f"{result.tokens_per_second:.2f}" if result.tokens_per_second is not None else "N/A",
        )
    else:
        table.add_row("Runs (ok / total)", f"{summary.success_count} / {summary.runs}")
        table.add_row("Warm-up runs", str(summary.warmup_runs))
        table.add_row("Min Latency (ms)", f"{summary.min_latency_ms:.2f}")
        table.add_row("Mean Latency (ms)", f"{summary.mean_latency_ms:.2f}")
        table.add_row("P95 Latency (ms)", f"{summary.p95_latency_ms:.2f}")
        table.add_row("Max Latency (ms)", f"{summary.max_latency_ms:.2f}")
        if stream or summary.mean_ttft_ms is not None:
            table.add_row(
                "Mean TTFT (ms)",
                f"{summary.mean_ttft_ms:.2f}" if summary.mean_ttft_ms is not None else "N/A",
            )
        table.add_row(
            "Mean Tokens / sec",
            (
                f"{summary.mean_tokens_per_second:.2f}"
                if summary.mean_tokens_per_second is not None
                else "N/A"
            ),
        )
    console.print(table)
