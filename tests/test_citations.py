from maintidoc.citations import citations_from_hits, validate_citation_ids
from maintidoc.models import DocumentElement, ElementType, SearchHit


def hit(element_id: str, page: int = 2):
    return SearchHit(
        element=DocumentElement(
            document_id="doc-1",
            document_name="manuel.pdf",
            page=page,
            element_id=element_id,
            element_type=ElementType.TEXT,
            content="Procedure de consignation avant intervention.",
        ),
        score=0.9,
        channel="text",
    )


def test_citations_are_deduplicated_and_grounded():
    citations = citations_from_hits([hit("p2-text-1"), hit("p2-text-1")])
    assert len(citations) == 1
    assert citations[0].page == 2
    assert citations[0].element_id == "p2-text-1"


def test_invalid_model_citation_is_removed():
    assert validate_citation_ids(["p2-text-1", "invented"], [hit("p2-text-1")]) == [
        "p2-text-1"
    ]

