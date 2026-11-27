from __future__ import annotations

import json

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .models import DocumentElement, SearchHit


class PGVectorStore:
    def __init__(self, dsn: str, text_dimension: int, clip_dimension: int = 512):
        self.dsn = dsn
        self.text_dimension = int(text_dimension)
        self.clip_dimension = int(clip_dimension)
        self.table = f"document_elements_{self.text_dimension}_{self.clip_dimension}"

    def initialize(self) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    element_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    page INTEGER NOT NULL CHECK (page > 0),
                    element_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    image_path TEXT,
                    metadata JSONB NOT NULL DEFAULT '{{}}',
                    text_embedding vector({self.text_dimension}),
                    clip_embedding vector({self.clip_dimension}),
                    PRIMARY KEY (document_id, element_id)
                )
                """
            )

    def upsert(
        self,
        element: DocumentElement,
        text_embedding: np.ndarray | None,
        clip_embedding: np.ndarray | None = None,
    ) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            register_vector(conn)
            conn.execute(
                f"""
                INSERT INTO {self.table}
                  (element_id, document_id, document_name, page, element_type, content,
                   image_path, metadata, text_embedding, clip_embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id, element_id) DO UPDATE SET
                  content = EXCLUDED.content, image_path = EXCLUDED.image_path,
                  metadata = EXCLUDED.metadata, text_embedding = EXCLUDED.text_embedding,
                  clip_embedding = EXCLUDED.clip_embedding
                """,
                (
                    element.element_id,
                    element.document_id,
                    element.document_name,
                    element.page,
                    element.element_type.value,
                    element.content,
                    str(element.image_path) if element.image_path else None,
                    json.dumps({"bbox": element.bbox}),
                    text_embedding,
                    clip_embedding,
                ),
            )

    def search_text(self, query: np.ndarray, limit: int = 5) -> list[SearchHit]:
        return self._search("text_embedding", query, limit, "text")

    def search_clip(self, query: np.ndarray, limit: int = 3) -> list[SearchHit]:
        return self._search("clip_embedding", query, limit, "image")

    def _search(self, column: str, query: np.ndarray, limit: int, channel: str):
        if column not in {"text_embedding", "clip_embedding"}:
            raise ValueError("Colonne vectorielle non autorisee")
        with psycopg.connect(self.dsn) as conn:
            register_vector(conn)
            rows = conn.execute(
                f"""SELECT document_id, document_name, page, element_id, element_type,
                           content, image_path, 1 - ({column} <=> %s) AS score
                    FROM {self.table} WHERE {column} IS NOT NULL
                    ORDER BY {column} <=> %s LIMIT %s""",
                (query, query, limit),
            ).fetchall()
        return [
            SearchHit(
                element=DocumentElement(
                    document_id=row[0], document_name=row[1], page=row[2], element_id=row[3],
                    element_type=row[4], content=row[5], image_path=row[6]
                ),
                score=float(row[7]),
                channel=channel,
            )
            for row in rows
        ]

