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
  <a href="#prior-art">Prior Art</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="docs/architecture.jpg" alt="rag-guard-eval architecture: EvalInput → RAGGuardEvaluator (Groundedness, RAG Efficiency, Uncertainty, Safety Guardrails, Custom SDK) with pluggable ScoringBackends (Lexical / NLI / LLM-as-a-Judge) → Policy Gate & Telemetry / EvalReport." width="960" />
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
python benchmarks/run_eval.py   # multi-domain seed
```

```python
from rag_guard_eval import EvalInput, RAGGuardEvaluator
from rag_guard_eval.backends.lexical import LexicalBackend

sample = EvalInput(
    query="What is the population of Paris, France?",
    chunks=["Census 2023 reported population of Paris to be 2.2 million."],
    response="According to the 2023 census, Paris has a population of 2.2 million.",
)

report = RAGGuardEvaluator(backend=LexicalBackend()).evaluate(sample)
print(report.all_passed, f"{report.total_latency_ms:.2f} ms")
```

## Prior Art

This work builds on and distinguishes itself from prior RAG evaluation literature:

- Galileo's ChainPoll (arXiv:2310.18344) introduced chain-of-thought polling for hallucination detection. `rag-guard-eval` cites this as prior art while focusing on a unified diagnostic suite (groundedness + RAG efficiency + uncertainty + inline safety) with per-metric latency telemetry suitable for production firewalls.
- Traditional lexical metrics (BLEU, ROUGE) and existing RAG eval toolkits often treat axes independently. The contribution here is the joint, low-latency, extensible evaluator with optional semantic backends.

The Paris/Tokyo examples in early demos were illustrative only; `datasets/rag_guard_bench_v1.jsonl` contains original multi-domain cases.

## Roadmap

- **v0.1.0**: Zero-dependency core evaluator, 10 diagnostic/safety metrics, `@custom_metric` SDK, per-metric latency telemetry.
- **v0.2.0** (current): Pluggable `ScoringBackend` protocol (`LexicalBackend` default, optional `NLIBackend` and `LLMJudgeBackend`), multi-domain dataset seed, benchmark harness, PyPI Trusted Publishing workflow.
- **v0.3.0**: OpenTelemetry GenAI exporter and drop-in CI/CD regression gate for LangChain, LlamaIndex, and vLLM. Expand dataset to 500 cases.

## Citation

If you use rag-guard-eval in research or production evaluations, please cite:

```bibtex
@software{rag_guard_eval_2026,
  author  = {Save, Ojus M},
  title   = {rag-guard-eval: Joint Diagnostic Evaluation of RAG Efficiency, Groundedness, and Real-Time Safety Guardrails},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ojusave/rag-guard-eval}
}
```

See also `CITATION.cff`.
