from maintidoc.models import DocumentElement, ElementType, SearchHit
from maintidoc.retrieval import prioritize_document_evidence, reciprocal_rank_fusion


def test_exact_section_heading_promotes_document_passage():
    diagram = make_hit("diagramme", "image")
    section = make_hit("page-3", "text")
    section.element.content = "4. Livrables attendus\nCode source documenté"
    assert prioritize_document_evidence(
        "Quels sont les livrables attendus ?", [diagram, section]
    )[0] == section


def make_hit(element_id: str, channel: str):
    return SearchHit(
        element=DocumentElement(
            document_id="doc",
            document_name="source.pdf",
            page=1,
            element_id=element_id,
            element_type=ElementType.TEXT,
            content=element_id,
        ),
        score=0.5,
        channel=channel,
    )


def test_rrf_rewards_elements_found_by_both_channels():
    fused = reciprocal_rank_fusion(
        [[make_hit("shared", "text"), make_hit("text-only", "text")],
         [make_hit("shared", "image"), make_hit("image-only", "image")]]
    )
    assert fused[0].element.element_id == "shared"
    assert fused[0].channel == "fusion"

