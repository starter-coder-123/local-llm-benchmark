# Local LLM Benchmark

A benchmarking toolkit for locally running Large Language Models.

## Features (Implemented)
- Provider adapter interface (`LLMProvider`) with `OllamaProvider` (uses Python stdlib HTTP, no automatic model downloads)
- Local model discovery (`list-models`)
- Single-prompt benchmark execution with wall-clock latency (`ms`) and tokens/sec measurement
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

Run a benchmark prompt:

```bash
uv run local-llm-benchmark run --model llama3.2:latest --prompt "Explain latency in two sentences."
```

## Running Tests

```bash
uv run pytest
uv run ruff check .
```
