from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from local_llm_benchmark.providers import OllamaProvider, ProviderError
from local_llm_benchmark.runner import run_benchmark

app = typer.Typer(help="Benchmark locally running Large Language Models.")
console = Console()


@app.command("list-models")
def list_models(
    base_url: str = typer.Option(
        "http://localhost:11434", help="Base URL of the local Ollama server."
    ),
) -> None:
    """List models currently available on the local Ollama server."""
    provider = OllamaProvider(base_url=base_url)
    try:
        models = provider.list_models()
    except ProviderError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if not models:
        console.print("No local models found.")
        return

    table = Table(title="Available Local Models (Ollama)")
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
    base_url: str = typer.Option(
        "http://localhost:11434", help="Base URL of the local Ollama server."
    ),
) -> None:
    """Run a single benchmark prompt against a local model."""
    provider = OllamaProvider(base_url=base_url)
    result = run_benchmark(provider=provider, model=model, prompt=prompt)

    if result.error:
        console.print(f"[red]Benchmark failed:[/red] {result.error}")
        raise typer.Exit(code=1)

    table = Table(title=f"Benchmark Result: {result.model}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Latency (ms)", f"{result.latency_ms:.2f}")
    table.add_row(
        "Tokens Generated",
        str(result.tokens_generated) if result.tokens_generated is not None else "N/A",
    )
    table.add_row(
        "Tokens / sec",
        f"{result.tokens_per_second:.2f}" if result.tokens_per_second is not None else "N/A",
    )
    console.print(table)
