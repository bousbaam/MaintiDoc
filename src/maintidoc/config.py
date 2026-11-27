from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_db: str = "maintidoc"
    postgres_user: str = "maintidoc"
    postgres_password: str = "change-me"
    postgres_host: str = "localhost"
    postgres_port: int = 55432
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_vision_model: str = "qwen3-vl:2b"
    text_embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    clip_model: str = "openai/clip-vit-base-patch32"
    vision_required: bool = False
    top_k_text: int = 5
    top_k_image: int = 3
    extracted_dir: Path = Path("data/extracted")

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

