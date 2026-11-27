from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image


class OllamaVisionDescriber:
    def __init__(
        self, base_url: str, model: str, timeout: float = 45, max_image_size: int = 640
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_image_size = max_image_size

    def _optimized_image(self, image_path: Path) -> str:
        """Reduit la copie envoyee au VLM sans modifier l'image source citee."""
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.thumbnail((self.max_image_size, self.max_image_size))
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=85, optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def describe(self, image_path: Path) -> str:
        prompt = (
            "Decris factuellement cette figure technique en francais. Identifie les composants, "
            "libelles, axes, symboles et relations visibles. N'invente rien et signale tout texte "
            "illisible. Reponds en un paragraphe concis."
        )
        image = self._optimized_image(image_path)
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt, "images": [image]}],
                "stream": False,
                "think": False,
                "options": {"num_predict": 96, "temperature": 0},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

