from __future__ import annotations

from .models import Citation, SearchHit


def citations_from_hits(hits: list[SearchHit], max_excerpt: int = 280) -> list[Citation]:
    """Construit uniquement des citations issues d'elements effectivement recuperes."""
    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []
    for hit in hits:
        element = hit.element
        key = (element.document_id, element.element_id)
        if key in seen:
            continue
        seen.add(key)
        excerpt = " ".join(element.content.split())[:max_excerpt]
        citations.append(
            Citation(
                document_id=element.document_id,
                document_name=element.document_name,
                page=element.page,
                element_id=element.element_id,
                element_type=element.element_type,
                excerpt=excerpt,
            )
        )
    return citations


def render_reference(citation: Citation) -> str:
    return (
        f"{citation.document_name}, p. {citation.page}, "
        f"{citation.element_type.value} {citation.element_id}"
    )


def validate_citation_ids(cited_ids: list[str], hits: list[SearchHit]) -> list[str]:
    valid = {hit.element.element_id for hit in hits}
    return [citation_id for citation_id in cited_ids if citation_id in valid]

