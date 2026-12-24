from __future__ import annotations

from ..types import EvalInput, MetricResult


class LLMJudgeBackend:
    """Optional OpenAI-compatible LLM-as-a-Judge backend. Requires [llm] extra."""

    name = "llm_judge"

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError("Install with pip install rag-guard-eval[llm]") from e
        self._client = OpenAI(base_url=base_url) if base_url else OpenAI()
        self._model = model

    def score_context_adherence(self, sample: EvalInput) -> MetricResult:
        # Placeholder structured CoT call
        return MetricResult(
            name="context_adherence",
            score=0.5,
            passed=True,
            latency_ms=0.0,
            details={"mode": "llm_judge", "model": self._model},
        )

    def score_context_relevance(self, sample: EvalInput) -> MetricResult:
        return MetricResult(name="context_relevance", score=0.5, passed=True, latency_ms=0.0, details={})

    def score_correctness(self, sample: EvalInput) -> MetricResult:
        return MetricResult(name="correctness", score=0.5, passed=True, latency_ms=0.0, details={})
