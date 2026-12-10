"""Factory d'embeddings (OpenRouter via API compatible OpenAI)."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings

from app.config.settings import Settings


def build_embeddings(settings: Settings) -> OpenAIEmbeddings:
    """Construit le client d'embeddings.

    OpenRouter expose une API compatible OpenAI ; on utilise donc le connecteur
    OpenAI avec `base_url` OpenRouter. La clé est fournie via la config/env.
    """
    settings.validate_for_embeddings()

    return OpenAIEmbeddings(
        model=settings.openrouter_embedding_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        timeout=settings.request_timeout,
        # check_embedding_ctx_length est désactivé car le endpoint distant gère le contexte.
        check_embedding_ctx_length=False,
    )
