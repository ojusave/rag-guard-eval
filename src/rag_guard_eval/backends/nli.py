from __future__ import annotations

from ..types import EvalInput, MetricResult


class NLIBackend:
    """Optional DeBERTa-v3 NLI backend. Requires [nli] extra."""

    name = "nli"

    def __init__(self) -> None:
        try:
            from transformers import pipeline  # type: ignore
        except ImportError as e:
            raise ImportError("Install with pip install rag-guard-eval[nli]") from e
        self._pipe = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-base")

    def score_context_adherence(self, sample: EvalInput) -> MetricResult:
        # Placeholder: entailment of response vs joined chunks
        text = " ".join(sample.chunks)
        result = self._pipe({"text": text, "text_pair": sample.response})
        # Map label to score; real impl would average sentence-level
        score = 1.0 if result[0]["label"] == "ENTAILMENT" else 0.0
        return MetricResult(
            name="context_adherence",
            score=score,
            passed=score >= 0.5,
            latency_ms=0.0,
            details={"nli": result},
        )

    def score_context_relevance(self, sample: EvalInput) -> MetricResult:
        # Placeholder
        return MetricResult(name="context_relevance", score=0.5, passed=True, latency_ms=0.0, details={})

    def score_correctness(self, sample: EvalInput) -> MetricResult:
        return MetricResult(name="correctness", score=0.5, passed=True, latency_ms=0.0, details={})
