from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class ElementType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


class DocumentElement(BaseModel):
    document_id: str
    document_name: str
    page: int = Field(ge=1)
    element_id: str
    element_type: ElementType
    content: str
    image_path: Path | None = None
    bbox: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def image_has_path(self) -> DocumentElement:
        if self.element_type == ElementType.IMAGE and self.image_path is None:
            raise ValueError("Un element image doit conserver son fichier source")
        return self


class SearchHit(BaseModel):
    element: DocumentElement
    score: float
    channel: str


class Citation(BaseModel):
    document_id: str
    document_name: str
    page: int
    element_id: str
    element_type: ElementType
    excerpt: str


class RAGAnswer(BaseModel):
    status: str = Field(pattern="^(answered|needs_clarification)$")
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None

