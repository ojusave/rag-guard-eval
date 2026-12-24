from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .backends.base import ScoringBackend
from .backends.lexical import LexicalBackend
from .metrics import (
    evaluate_chunk_attribution,
    evaluate_chunk_utilization,
    evaluate_completeness,
    evaluate_context_adherence,
    evaluate_context_relevance,
    evaluate_llm_uncertainty,
    evaluate_pii,
    evaluate_prompt_injection,
    evaluate_prompt_perplexity,
    evaluate_tone_and_safety,
)
from .types import EvalInput, EvalReport, MetricResult

CustomMetricFn = Callable[[EvalInput], tuple[float, bool, dict[str, Any]]]


def custom_metric(name: str) -> Callable[[CustomMetricFn], CustomMetricFn]:
    """Decorator to register domain-specific custom evaluation metrics."""

    def decorator(fn: CustomMetricFn) -> CustomMetricFn:
        fn._metric_name = name  # type: ignore[attr-defined]
        return fn

    return decorator


class RAGGuardEvaluator:
    """Runs groundedness, RAG efficiency, uncertainty, and inline safety metrics with latency telemetry.

    Optional `backend` overrides the lexical scorers for context_adherence / context_relevance / correctness.
    Defaults to LexicalBackend for full backwards compatibility with v0.1.0.
    """

    def __init__(
        self,
        custom_metrics: list[CustomMetricFn] | None = None,
        backend: ScoringBackend | None = None,
    ) -> None:
        self._custom_metrics: list[CustomMetricFn] = list(custom_metrics or [])
        self._backend: ScoringBackend = backend or LexicalBackend()

    def register(self, fn: CustomMetricFn) -> None:
        self._custom_metrics.append(fn)

    def evaluate(self, sample: EvalInput) -> EvalReport:
        t0 = time.perf_counter()

        # Backend-provided scores for the three key diagnostics
        backend_results = {
            "context_adherence": self._backend.score_context_adherence(sample),
            "context_relevance": self._backend.score_context_relevance(sample),
            "correctness": self._backend.score_correctness(sample),
        }

        built_ins: list[tuple[str, Callable[[], tuple[float, bool, dict[str, Any]]]]] = [
            ("completeness", lambda: evaluate_completeness(sample.query, sample.response, sample.chunks)),
            ("chunk_attribution", lambda: evaluate_chunk_attribution(sample.response, sample.chunks)),
            ("chunk_utilization", lambda: evaluate_chunk_utilization(sample.response, sample.chunks)),
            ("prompt_perplexity", lambda: evaluate_prompt_perplexity(sample.query, sample.prompt_logprobs)),
            ("llm_uncertainty", lambda: evaluate_llm_uncertainty(sample.response_logprobs)),
            ("pii_guard", lambda: evaluate_pii(sample.response)),
            ("prompt_injection_guard", lambda: evaluate_prompt_injection(sample.query)),
            ("tone_and_safety_guard", lambda: evaluate_tone_and_safety(sample.response)),
        ]

        results: dict[str, MetricResult] = dict(backend_results)
        for name, fn in built_ins:
            m0 = time.perf_counter()
            score, passed, details = fn()
            results[name] = MetricResult(
                name=name,
                score=score,
                passed=passed,
                latency_ms=(time.perf_counter() - m0) * 1000.0,
                details=details,
            )

        for custom_fn in self._custom_metrics:
            name = getattr(custom_fn, "_metric_name", custom_fn.__name__)
            m0 = time.perf_counter()
            score, passed, details = custom_fn(sample)
            results[name] = MetricResult(
                name=name,
                score=score,
                passed=passed,
                latency_ms=(time.perf_counter() - m0) * 1000.0,
                details=details,
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return EvalReport(results=results, total_latency_ms=total_ms)
