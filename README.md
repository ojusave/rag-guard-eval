# rag-guard-eval

Unified diagnostic evaluation suite for RAG groundedness, chunk utilization, uncertainty, and real-time LLM safety guardrails.

<p align="center">
  <img src="docs/architecture.svg" alt="EvalInput flows through RAGGuardEvaluator into groundedness, RAG diagnostics, uncertainty, and safety guardrails, producing an EvalReport with latency telemetry." width="960" />
</p>

## What it measures

- **Groundedness**: Context Adherence (precision) and Completeness (recall)
- **RAG diagnostics**: Context Relevance, Chunk Attribution, Chunk Utilization
- **Uncertainty**: Prompt Perplexity and LLM token uncertainty
- **Safety guardrails**: PII detection, Prompt Injection, Toxicity / Sexism / Tone
- Custom metrics via the `@custom_metric` decorator
- Per-metric and total latency telemetry

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```sh
pytest -v
```

<p align="center">
  <img src="docs/pytest.svg" alt="pytest output showing four tests passed." width="720" />
</p>

```python
from rag_guard_eval import EvalInput, RAGGuardEvaluator

sample = EvalInput(
    query="What is the population of Paris?",
    chunks=["Census 2023 reported population of Paris to be 2.2 million."],
    response="Paris has a population of 10 million people.",
)

report = RAGGuardEvaluator().evaluate(sample)
print(report.to_dict())
```

## Flow

```mermaid
flowchart LR
  A[EvalInput] --> B[RAGGuardEvaluator]
  B --> C[Groundedness]
  B --> D[RAG Diagnostics]
  B --> E[Uncertainty]
  B --> F[Safety Guardrails]
  C & D & E & F --> G[EvalReport]
```

## Notes

Zero-dependency core. Optional `llm` extra for API-based judges. Metrics are lexical / heuristic by default and can accept logprobs when provided. Apache-2.0.
