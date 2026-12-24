from __future__ import annotations

import time

from ..metrics.groundedness import evaluate_completeness, evaluate_context_adherence
from ..metrics.rag_diagnostics import evaluate_context_relevance
from ..types import EvalInput, MetricResult


class LexicalBackend:
    """Zero-dependency lexical backend wrapping the v0.1.0 heuristics. Default."""

    name = "lexical"

    def score_context_adherence(self, sample: EvalInput) -> MetricResult:
        t0 = time.perf_counter()
        score, passed, details = evaluate_context_adherence(sample.response, sample.chunks)
        return MetricResult(
            name="context_adherence",
            score=score,
            passed=passed,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            details=details,
        )

    def score_context_relevance(self, sample: EvalInput) -> MetricResult:
        t0 = time.perf_counter()
        score, passed, details = evaluate_context_relevance(sample.query, sample.chunks)
        return MetricResult(
            name="context_relevance",
            score=score,
            passed=passed,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            details=details,
        )

    def score_correctness(self, sample: EvalInput) -> MetricResult:
        t0 = time.perf_counter()
        score, passed, details = evaluate_completeness(sample.query, sample.response, sample.chunks)
        return MetricResult(
            name="correctness",
            score=score,
            passed=passed,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            details=details,
        )
