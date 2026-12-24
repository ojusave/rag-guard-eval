from __future__ import annotations

from typing import Protocol

from ..types import EvalInput, MetricResult


class ScoringBackend(Protocol):
    """Protocol for pluggable scoring backends."""

    name: str

    def score_context_adherence(self, sample: EvalInput) -> MetricResult: ...
    def score_context_relevance(self, sample: EvalInput) -> MetricResult: ...
    def score_correctness(self, sample: EvalInput) -> MetricResult: ...
