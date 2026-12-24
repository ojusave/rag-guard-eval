from __future__ import annotations

import math
import re
from collections import Counter


def evaluate_prompt_perplexity(
    prompt: str,
    prompt_logprobs: list[float] | None = None,
    max_perplexity: float = 50.0,
) -> tuple[float, bool, dict]:
    """Computes exact perplexity exp(-mean(logprobs)) if provided, else a normalized lexical proxy.

    Lower prompt perplexity indicates clearer instructions and correlates with higher output quality.
    """
    if prompt_logprobs:
        nll = -sum(prompt_logprobs) / len(prompt_logprobs)
        ppl = math.exp(min(nll, 20.0))
        return ppl, ppl <= max_perplexity, {"mode": "exact_logprobs", "token_count": len(prompt_logprobs)}

    # Lightweight offline heuristic: penalizes filler words, excessive punctuation clutter, and entropy
    words = re.findall(r"[a-z0-9']+", prompt.lower())
    if not words:
        return 100.0, False, {"mode": "proxy", "reason": "empty_prompt"}

    fillers = {"like", "um", "uh", "maybe", "sorta", "kinda", "whatever", "actually"}
    filler_ratio = sum(1 for w in words if w in fillers) / len(words)
    counts = Counter(words)
    entropy = -sum((c / len(words)) * math.log2(c / len(words)) for c in counts.values())
    ppl_proxy = (2.0 ** min(entropy, 6.0)) * (1.0 + 3.0 * filler_ratio)
    return ppl_proxy, ppl_proxy <= max_perplexity, {
        "mode": "offline_proxy",
        "filler_ratio": round(filler_ratio, 4),
    }


def evaluate_llm_uncertainty(
    response_logprobs: list[float] | None = None,
    max_uncertainty: float = 0.5,
) -> tuple[float, bool, dict]:
    """Computes normalized uncertainty [0, 1] from token log-probabilities (lower is better)."""
    if not response_logprobs:
        return 0.0, True, {"mode": "unavailable", "note": "Pass response_logprobs from LLM API to enable."}

    mean_prob = sum(math.exp(lp) for lp in response_logprobs) / len(response_logprobs)
    uncertainty = max(0.0, min(1.0, 1.0 - mean_prob))
    return uncertainty, uncertainty <= max_uncertainty, {
        "mode": "exact_logprobs",
        "mean_token_probability": round(mean_prob, 4),
        "token_count": len(response_logprobs),
    }
