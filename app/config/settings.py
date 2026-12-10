"""Configuration centralisée (chargée depuis l'environnement / .env)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _get_int(name: str, default: int) -> int:
    raw = _clean(os.getenv(name))
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} doit être un entier (reçu: {raw!r})") from exc
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Paramètres applicatifs.

    Les secrets (clés API) sont lus depuis l'environnement et ne doivent jamais
    être hardcodés ni commités.
    """

    # OpenRouter (API compatible OpenAI)
    openrouter_api_key: str | None
    openrouter_base_url: str
    openrouter_chat_model: str
    openrouter_embedding_model: str

    # ChromaDB
    chroma_persist_dir: Path
    chroma_collection_name: str

    # Chunking
    chunk_size: int
    chunk_overlap: int

    # RAG
    retrieval_top_k: int
    request_timeout: int

    def validate_for_embeddings(self) -> None:
        if not self.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY manquant. Définissez-le dans l'environnement ou dans un fichier .env."
            )

    def validate_for_chat(self) -> None:
        self.validate_for_embeddings()
        if not self.openrouter_chat_model:
            raise ValueError("OPENROUTER_CHAT_MODEL manquant.")


def get_settings(env_file: str | Path | None = ".env") -> Settings:
    """Charge les paramètres depuis un fichier .env (optionnel) puis l'environnement."""
    load_dotenv(dotenv_path=env_file, override=False)

    persist_dir = Path(_clean(os.getenv("CHROMA_PERSIST_DIR")) or "./data/chroma")

    settings = Settings(
        openrouter_api_key=_clean(os.getenv("OPENROUTER_API_KEY")),
        openrouter_base_url=_clean(os.getenv("OPENROUTER_BASE_URL"))
        or "https://openrouter.ai/api/v1",
        openrouter_chat_model=_clean(os.getenv("OPENROUTER_CHAT_MODEL"))
        or "openai/gpt-4o-mini",
        openrouter_embedding_model=_clean(os.getenv("OPENROUTER_EMBEDDING_MODEL"))
        or "openai/text-embedding-3-small",
        chroma_persist_dir=persist_dir,
        chroma_collection_name=_clean(os.getenv("CHROMA_COLLECTION_NAME")) or "documents",
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 150),
        retrieval_top_k=_get_int("RETRIEVAL_TOP_K", 4),
        request_timeout=_get_int("REQUEST_TIMEOUT", 60),
    )

    if settings.chunk_size <= 0:
        raise ValueError("CHUNK_SIZE doit être > 0")
    if settings.chunk_overlap < 0:
        raise ValueError("CHUNK_OVERLAP doit être >= 0")
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP doit être inférieur à CHUNK_SIZE")
    if settings.retrieval_top_k <= 0:
        raise ValueError("RETRIEVAL_TOP_K doit être > 0")

    return settings
