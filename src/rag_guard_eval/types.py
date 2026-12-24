from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalInput:
    """Single RAG / LLM interaction evaluated by rag-guard-eval."""

    query: str
    response: str
    chunks: list[str] = field(default_factory=list)
    prompt_logprobs: list[float] | None = None
    response_logprobs: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MetricResult:
    """Standardized output returned by every built-in or custom metric."""

    name: str
    score: float
    passed: bool
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvalReport:
    """Aggregated evaluation report with total firewall latency telemetry."""

    results: dict[str, MetricResult]
    total_latency_ms: float

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "total_latency_ms": round(self.total_latency_ms, 3),
            "metrics": {
                name: {
                    "score": round(res.score, 4),
                    "passed": res.passed,
                    "latency_ms": round(res.latency_ms, 3),
                    "details": res.details,
                }
                for name, res in self.results.items()
            },
        }
