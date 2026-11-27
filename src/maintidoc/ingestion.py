from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf as fitz
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from .models import DocumentElement, ElementType


class PDFIngestor:
    """Extrait texte, tableaux detectes et images en conservant page et identifiants."""

    def __init__(self, output_dir: Path, chunk_size: int = 700, chunk_overlap: int = 80):
        self.output_dir = output_dir
        self.splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def ingest(self, pdf_path: Path) -> list[DocumentElement]:
        pdf_path = pdf_path.resolve()
        document_id = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
        target = self.output_dir / document_id
        target.mkdir(parents=True, exist_ok=True)
        elements: list[DocumentElement] = []

        with fitz.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                elements.extend(self._extract_text(page, pdf_path.name, document_id, page_number))
                elements.extend(self._extract_tables(page, pdf_path.name, document_id, page_number))
                elements.extend(
                    self._extract_images(page, pdf_path.name, document_id, page_number, target)
                )

        manifest = target / "manifest.json"
        manifest.write_text(
            json.dumps(
                [item.model_dump(mode="json") for item in elements],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return elements

    def _extract_text(self, page, name: str, doc_id: str, page_number: int):
        text = page.get_text("text").strip()
        if not text:
            return []
        nodes = self.splitter.get_nodes_from_documents([Document(text=text)])
        return [
            DocumentElement(
                document_id=doc_id,
                document_name=name,
                page=page_number,
                element_id=f"p{page_number}-text-{index}",
                element_type=ElementType.TEXT,
                content=node.get_content(),
            )
            for index, node in enumerate(nodes, start=1)
        ]

    def _extract_tables(self, page, name: str, doc_id: str, page_number: int):
        try:
            tables = page.find_tables().tables
        except AttributeError:
            return []
        results = []
        for index, table in enumerate(tables, start=1):
            rows = table.extract()
            content = "\n".join(" | ".join(cell or "" for cell in row) for row in rows)
            if content.strip(" |\n"):
                results.append(
                    DocumentElement(
                        document_id=doc_id,
                        document_name=name,
                        page=page_number,
                        element_id=f"p{page_number}-table-{index}",
                        element_type=ElementType.TABLE,
                        content=content,
                        bbox=tuple(table.bbox),
                    )
                )
        return results

    def _extract_images(self, page, name: str, doc_id: str, page_number: int, target: Path):
        results = []
        for index, image in enumerate(page.get_images(full=True), start=1):
            xref = image[0]
            pixmap = fitz.Pixmap(page.parent, xref)
            if pixmap.width < 80 or pixmap.height < 80:
                continue
            if pixmap.alpha or pixmap.colorspace.n > 3:
                pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
            image_path = target / f"p{page_number}-image-{index}.png"
            pixmap.save(image_path)
            results.append(
                DocumentElement(
                    document_id=doc_id,
                    document_name=name,
                    page=page_number,
                    element_id=f"p{page_number}-image-{index}",
                    element_type=ElementType.IMAGE,
                    content="Description visuelle en attente",
                    image_path=image_path,
                )
            )
        return results

