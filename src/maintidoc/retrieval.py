from __future__ import annotations

import re

from .models import ElementType, SearchHit


def prioritize_document_evidence(question: str, hits: list[SearchHit]) -> list[SearchHit]:
    """Promote exact phrases in passages and tables while preserving other ranks."""
    words = re.findall(r"[^\W\d_]+", question.casefold())
    generic = {"quel", "quelle", "quels", "quelles", "sont", "dans", "pour", "avec", "cette"}
    phrases = {
        (left, right)
        for left, right in zip(words, words[1:], strict=False)
        if len(left) >= 4 and len(right) >= 4 and not {left, right} & generic
    }

    def matches(hit: SearchHit) -> int:
        if hit.element.element_type == ElementType.IMAGE:
            return 0
        terms = re.findall(r"[^\W\d_]+", hit.element.content.casefold())
        return len(phrases.intersection(zip(terms, terms[1:], strict=False)))

    trailing_headings = {
        (hit.element.document_id, hit.element.page + 1)
        for hit in hits
        if hit.element.element_type == ElementType.TEXT
        and matches(hit)
        and set(
            zip(
                (tail := re.findall(r"[^\W\d_]+", hit.element.content[-90:].casefold())),
                tail[1:],
                strict=False,
            )
        ) & phrases
    }

    def rank(hit: SearchHit) -> tuple[bool, int]:
        element = hit.element
        continuation = (
            element.element_type == ElementType.TEXT
            and (element.document_id, element.page) in trailing_headings
            and element.element_id == f"p{element.page}-text-1"
        )
        return continuation, matches(hit)

    return sorted(hits, key=rank, reverse=True)


def reciprocal_rank_fusion(result_sets: list[list[SearchHit]], k: int = 60) -> list[SearchHit]:
    """Fusionne recherche textuelle et visuelle sans comparer leurs scores bruts."""
    scores: dict[tuple[str, str], float] = {}
    hits: dict[tuple[str, str], SearchHit] = {}
    for result_set in result_sets:
        for rank, hit in enumerate(result_set, start=1):
            element_id = (hit.element.document_id, hit.element.element_id)
            scores[element_id] = scores.get(element_id, 0.0) + 1.0 / (k + rank)
            hits[element_id] = hit
    return [
        hits[element_id].model_copy(update={"score": score, "channel": "fusion"})
        for element_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]

