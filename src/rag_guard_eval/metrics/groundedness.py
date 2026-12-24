from __future__ import annotations

import re

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "he", "in", "is", "it", "its", "of", "on", "or", "she", "that",
        "the", "their", "they", "this", "to", "was", "were", "will", "with",
        "who", "what", "when", "where", "why", "how", "about", "into", "over",
    }
)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and (len(t) > 2 or any(c.isdigit() for c in t))}


def _extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text))


def evaluate_context_adherence(response: str, chunks: list[str], threshold: float = 0.7) -> tuple[float, bool, dict]:
    """Precision metric: fraction of response claims/tokens grounded in retrieved chunks.

    Penalizes numeric hallucinations strictly (e.g., fabricated population figures).
    """
    resp_tokens = _content_tokens(response)
    if not resp_tokens:
        return 1.0, True, {"supported_tokens": 0, "total_tokens": 0, "ungrounded_numbers": []}

    context_text = " ".join(chunks)
    ctx_tokens = _content_tokens(context_text)
    supported = resp_tokens & ctx_tokens
    lexical_precision = len(supported) / len(resp_tokens)

    resp_nums = _extract_numbers(response)
    ctx_nums = _extract_numbers(context_text)
    ungrounded_nums = sorted(resp_nums - ctx_nums)

    # Numeric fabrication is a high-severity hallucination signal
    penalty = 0.5 * (len(ungrounded_nums) / len(resp_nums)) if resp_nums else 0.0
    score = max(0.0, lexical_precision - penalty)
    return score, score >= threshold, {
        "supported_tokens": len(supported),
        "total_tokens": len(resp_tokens),
        "ungrounded_numbers": ungrounded_nums,
    }


def evaluate_completeness(query: str, response: str, chunks: list[str], threshold: float = 0.6) -> tuple[float, bool, dict]:
    """Recall metric: fraction of query-relevant context information covered in the response."""
    query_tokens = _content_tokens(query)
    resp_tokens = _content_tokens(response)

    # Identify sentences in chunks relevant to the query
    relevant_sentences: list[str] = []
    for chunk in chunks:
        for sent in re.split(r"(?<=[.!?])\s+", chunk.strip()):
            sent_tokens = _content_tokens(sent)
            if not query_tokens or (sent_tokens & query_tokens):
                relevant_sentences.append(sent)

    relevant_tokens = _content_tokens(" ".join(relevant_sentences)) - query_tokens
    if not relevant_tokens:
        return 1.0, True, {"covered_tokens": 0, "relevant_context_tokens": 0}

    covered = relevant_tokens & resp_tokens
    score = len(covered) / len(relevant_tokens)
    return score, score >= threshold, {
        "covered_tokens": len(covered),
        "relevant_context_tokens": len(relevant_tokens),
        "missed_sample": sorted(relevant_tokens - covered)[:10],
    }
