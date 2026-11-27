from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image


class TextEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class CLIPEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name

    @cached_property
    def components(self):
        from transformers import CLIPModel, CLIPProcessor

        return CLIPModel.from_pretrained(self.model_name), CLIPProcessor.from_pretrained(
            self.model_name
        )

    @staticmethod
    def _normalize(vector):
        array = vector.detach().cpu().numpy()
        return array / np.linalg.norm(array, axis=-1, keepdims=True)

    def encode_images(self, paths: list[str]) -> np.ndarray:
        model, processor = self.components
        images = [Image.open(path).convert("RGB") for path in paths]
        inputs = processor(images=images, return_tensors="pt")
        return self._normalize(model.get_image_features(**inputs))

    def encode_text(self, texts: list[str]) -> np.ndarray:
        model, processor = self.components
        inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        return self._normalize(model.get_text_features(**inputs))

    def describe(self, path: Path) -> str:
        labels = {
            "a technical schematic or flowchart": "un schéma technique",
            "a photograph of industrial equipment": "une photographie d’équipement",
            "a technical control panel": "un panneau de commande",
            "a plot with axes and curves": "un graphique",
            "a table of rows and columns": "un tableau",
            "a page of printed text": "une page de texte",
        }
        image = self.encode_images([str(path)])[0]
        scores = self.encode_text(list(labels)) @ image
        label = list(labels.values())[int(scores.argmax())]
        return f"Catégorie visuelle proposée par CLIP : {label}. À confirmer sur la figure."

