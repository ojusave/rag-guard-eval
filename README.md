# rag-guard-eval

Unified diagnostic evaluation suite for RAG groundedness, chunk utilization, uncertainty, and real-time LLM safety guardrails.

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

## Notes

Zero-dependency core. Optional `llm` extra for API-based judges. Metrics are lexical / heuristic by default and can accept logprobs when provided. Apache-2.0.
