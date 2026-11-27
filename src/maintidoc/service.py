from __future__ import annotations

from pathlib import Path

import httpx

from .agent import build_agent
from .config import Settings
from .embeddings import CLIPEmbedder, TextEmbedder
from .ingestion import PDFIngestor
from .models import ElementType, RAGAnswer
from .rag import RAGPipeline
from .retrieval import prioritize_document_evidence, reciprocal_rank_fusion
from .vector_store import PGVectorStore
from .vision import OllamaVisionDescriber


class MaintiDocService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.text_embedder = TextEmbedder(self.settings.text_embed_model)
        self.clip_embedder = CLIPEmbedder(self.settings.clip_model)
        self.store = PGVectorStore(self.settings.postgres_dsn, self.text_embedder.dimension)

    def ingest(self, pdf_path: Path) -> int:
        self.store.initialize()
        ingestor = PDFIngestor(self.settings.extracted_dir)
        elements = ingestor.ingest(pdf_path)
        describer = OllamaVisionDescriber(
            self.settings.ollama_base_url, self.settings.ollama_vision_model
        )
        for element in elements:
            clip_vector = None
            if element.element_type == ElementType.IMAGE and element.image_path:
                try:
                    element.content = describer.describe(element.image_path)
                except httpx.HTTPError:
                    if self.settings.vision_required:
                        raise
                    element.content = ""
                if not element.content:
                    if self.settings.vision_required:
                        raise ValueError("Ollama a renvoyé une description vide.")
                    element.content = self.clip_embedder.describe(element.image_path)
                clip_vector = self.clip_embedder.encode_images([str(element.image_path)])[0]
            text_vector = self.text_embedder.encode([element.content])[0]
            self.store.upsert(element, text_vector, clip_vector)
        return len(elements)

    def ask(self, question: str) -> RAGAnswer:
        self.store.initialize()
        pipeline = RAGPipeline(self.settings.ollama_model, self.settings.ollama_base_url)
        agent = build_agent(
            self.search_text, self.search_images,
            lambda groups: self.fuse(question, groups), pipeline.answer
        )
        return agent.invoke(question)

    def search_text(self, question: str):
        query = self.text_embedder.encode([question])[0]
        return self.store.search_text(query, self.settings.top_k_text * 3)

    def search_images(self, question: str):
        query = self.clip_embedder.encode_text([question])[0]
        return self.store.search_clip(query, self.settings.top_k_image)

    def fuse(self, question: str, result_sets):
        hits = reciprocal_rank_fusion(result_sets)
        return prioritize_document_evidence(question, hits)[: self.settings.top_k_text]

