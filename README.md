# Local LLM Benchmark

A benchmarking toolkit for locally running Large Language Models.

## Features (Implemented)
- Provider adapter interface (`LLMProvider`) with `OllamaProvider` (uses Python stdlib HTTP, no automatic model downloads)
- Local model discovery (`list-models`)
- Single and repeated benchmark execution with configurable warm-up iterations (`--runs`, `--warmup`)
- Streaming mode (`--stream`) with Time to First Token (TTFT) measurement
- Wall-clock latency summary (`min`, `mean`, `p95`, `max` ms) and tokens/sec measurement
- Distinguishes unavailable metrics (`None` / `N/A`) from `0`
- Typer + Rich CLI interface

## Installation

```bash
uv sync
```

## Usage

List locally available Ollama models:

```bash
uv run local-llm-benchmark list-models
```

Run a benchmark prompt (optionally with warm-up and repeated runs):

```bash
uv run local-llm-benchmark run --model llama3.2:latest --prompt "Explain latency in two sentences."
uv run local-llm-benchmark run --model llama3.2:latest --runs 5 --warmup 1 --stream
```

## Running Tests

```bash
uv run pytest
uv run ruff check .
```
