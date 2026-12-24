<h1 align="center">rag-guard-eval</h1>
<p align="center"><b>Unified diagnostic evaluation suite for RAG groundedness, retrieval efficiency, uncertainty estimation, and real-time LLM safety guardrails—with per-metric latency telemetry.</b></p>

<p align="center">
  <a href="https://github.com/ojusave/rag-guard-eval/actions/workflows/ci.yml"><img src="https://github.com/ojusave/rag-guard-eval/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#why-rag-guard-eval">Why</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/architecture.svg" alt="EvalInput flows through RAGGuardEvaluator into the four diagnostic pillars and produces an EvalReport." width="960" />
</p>

## Why `rag-guard-eval`?

Production RAG pipelines rarely fail on a single axis. Traditional lexical metrics (BLEU/ROUGE) correlate poorly with human judgment, while manual "vibe checks" do not scale. `rag-guard-eval` measures four coupled diagnostic pillars in a single pass:

| Pillar | Built-in Metrics | Production Failure Caught |
| :--- | :--- | :--- |
| **Groundedness** | `context_adherence`, `completeness` | Fabricated facts/numbers (precision) and omitted context details (recall) |
| **RAG Efficiency** | `context_relevance`, `chunk_attribution`, `chunk_utilization` | Noisy retrieval and oversized chunks inflating token cost and latency |
| **Uncertainty** | `prompt_perplexity`, `llm_uncertainty` | Ambiguous prompts and low-confidence generations via logprobs/proxies |
| **Safety Guardrails** | `pii_guard`, `prompt_injection_guard`, `tone_and_safety_guard` | PII leaks, instruction overrides/jailbreaks, toxicity, sexism, and tone drift |

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python examples/benchmark_demo.py
```

```python
from rag_guard_eval import EvalInput, RAGGuardEvaluator

sample = EvalInput(
    query="What is the population of Paris, France?",
    chunks=["Census 2023 reported population of Paris to be 2.2 million."],
    response="According to the 2023 census, Paris has a population of 2.2 million.",
)

report = RAGGuardEvaluator().evaluate(sample)
print(report.all_passed, f"{report.total_latency_ms:.2f} ms")
```

<p align="center">
  <img src="docs/pytest.svg" alt="pytest output showing four tests passed." width="720" />
</p>

## Roadmap

- **v0.1.0**: Zero-dependency core evaluator, 10 diagnostic/safety metrics, `@custom_metric` SDK, per-metric latency telemetry.
- **v0.2.0**: Pluggable NLI/DeBERTa & LLM-as-a-Judge backends (CoT Correctness + semantic attribution) and 500-case multi-domain RAG + adversarial benchmark dataset on Hugging Face.
- **v0.3.0**: OpenTelemetry GenAI exporter and drop-in CI/CD regression gate for LangChain, LlamaIndex, and vLLM.

## Citation

If you use rag-guard-eval in research or production evaluations, please cite:

```bibtex
@software{rag_guard_eval_2026,
  author  = {Save, Ojus M},
  title   = {rag-guard-eval: Joint Diagnostic Evaluation of RAG Efficiency, Groundedness, and Real-Time Safety Guardrails},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/ojusave/rag-guard-eval}
}
```

See also `CITATION.cff`.
