from types import SimpleNamespace

from maintidoc.models import DocumentElement, ElementType, SearchHit
from maintidoc.rag import RAGPipeline


def test_rag_abstains_without_evidence():
    pipeline = object.__new__(RAGPipeline)
    answer = pipeline.answer("Que signifie ce voyant ?", [])
    assert answer.status == "needs_clarification"
    assert answer.citations == []
    assert answer.clarification_question


def test_answer_keeps_only_selected_retrieved_sources():
    pipeline = object.__new__(RAGPipeline)
    pipeline.llm = SimpleNamespace(
        invoke=lambda _: SimpleNamespace(
            content='{"status":"answered","answer":"Réponse","source_ids":["S2","S99"]}'
        )
    )
    hits = [
        SearchHit(
            element=DocumentElement(
                document_id="demo", document_name="manuel.pdf", page=i,
                element_id=f"page-{i}", element_type=ElementType.TEXT, content=f"Source {i}",
            ),
            score=0.8, channel="text",
        )
        for i in (1, 2)
    ]
    answer = pipeline.answer("Quelle source ?", hits)
    assert [citation.page for citation in answer.citations] == [2]

