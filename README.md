# Local LLM Benchmark

A benchmarking toolkit for locally running Large Language Models.

## Features (Implemented)
- Provider adapter interface (`LLMProvider`) with `OllamaProvider` and `OpenAICompatibleProvider` (LM Studio, vLLM, llama.cpp, `/v1` endpoints; Python stdlib HTTP, no automatic model downloads)
- Local model discovery (`list-models`)
- Single and repeated benchmark execution with configurable warm-up iterations (`--runs`, `--warmup`)
- Streaming mode (`--stream`) with Time to First Token (TTFT) measurement
- Wall-clock latency summary (`min`, `mean`, `p95`, `max` ms) and tokens/sec measurement
- JSON and CSV report export (`--json-out`, `--csv-out`)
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
uv run local-llm-benchmark list-models --provider openai --base-url http://localhost:1234/v1
```

Run a benchmark prompt (optionally with warm-up, repeated runs, or OpenAI-compatible provider):

```bash
uv run local-llm-benchmark run --model llama3.2:latest --prompt "Explain latency in two sentences."
uv run local-llm-benchmark run --model llama3.2:latest --runs 5 --warmup 1 --stream
uv run local-llm-benchmark run --provider openai --model qwen2.5-7b-instruct --stream
uv run local-llm-benchmark run --model llama3.2:latest --runs 3 --json-out bench.json --csv-out bench.csv
```

## Running Tests

```bash
uv run pytest
uv run ruff check .
```
