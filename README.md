# rag-guard-eval

Unified diagnostic evaluation suite for RAG groundedness, chunk utilization, uncertainty, and real-time LLM safety guardrails.

## Features

- **Groundedness**: Context Adherence (precision) and Completeness (recall)
- **RAG Diagnostics**: Context Relevance, Chunk Attribution, Chunk Utilization
- **Uncertainty**: Prompt Perplexity and LLM token uncertainty
- **Safety Guardrails**: PII detection, Prompt Injection, Toxicity/Sexism/Tone
- Custom metric SDK via `@custom_metric`
- Latency telemetry on every metric

## Quick Start

```bash
pip install -e ".[dev]"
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

## License

Apache-2.0
