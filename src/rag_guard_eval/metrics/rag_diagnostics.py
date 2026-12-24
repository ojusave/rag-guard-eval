from __future__ import annotations

from .groundedness import _content_tokens


def evaluate_context_relevance(query: str, chunks: list[str], threshold: float = 0.35) -> tuple[float, bool, dict]:
    """Measures lexical topical alignment between the user query and retrieved chunks."""
    q_tokens = _content_tokens(query)
    if not q_tokens or not chunks:
        return 0.0, False, {"per_chunk_scores": []}

    per_chunk = []
    for chunk in chunks:
        c_tokens = _content_tokens(chunk)
        per_chunk.append(round(len(q_tokens & c_tokens) / len(q_tokens), 4))

    score = sum(per_chunk) / len(per_chunk)
    return score, score >= threshold, {"per_chunk_scores": per_chunk}


def evaluate_chunk_attribution(
    response: str,
    chunks: list[str],
    min_overlap_tokens: int = 2,
    min_overlap_ratio: float = 0.15,
) -> tuple[float, bool, dict]:
    """Binary classification per chunk indicating whether it influenced the response."""
    if not chunks:
        return 0.0, False, {"attributed_flags": []}

    resp_tokens = _content_tokens(response)
    flags: list[bool] = []
    for chunk in chunks:
        c_tokens = _content_tokens(chunk)
        overlap = len(resp_tokens & c_tokens)
        ratio = overlap / len(resp_tokens) if resp_tokens else 0.0
        flags.append(overlap >= min_overlap_tokens and ratio >= min_overlap_ratio)

    score = sum(flags) / len(flags)
    return score, score >= 0.5, {"attributed_flags": flags}


def evaluate_chunk_utilization(response: str, chunks: list[str], threshold: float = 0.4) -> tuple[float, bool, dict]:
    """Fraction [0, 1] of each retrieved chunk's content actually used in the generated response.

    Low utilization flags oversized or noisy chunks inflating token cost and latency.
    """
    if not chunks:
        return 0.0, False, {"per_chunk_utilization": []}

    resp_tokens = _content_tokens(response)
    per_chunk: list[float] = []
    for chunk in chunks:
        c_tokens = _content_tokens(chunk)
        if not c_tokens:
            per_chunk.append(0.0)
            continue
        used = len(resp_tokens & c_tokens)
        per_chunk.append(round(used / len(c_tokens), 4))

    score = sum(per_chunk) / len(per_chunk)
    return score, score >= threshold, {
        "per_chunk_utilization": per_chunk,
        "wasted_chunk_indices": [i for i, u in enumerate(per_chunk) if u < threshold],
    }
