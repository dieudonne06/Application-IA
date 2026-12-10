"""Récupération des passages pertinents (retrieval)."""

from __future__ import annotations

from langchain_core.documents import Document

from app.vectorstore.chroma_store import ChromaVectorStore


def retrieve_documents(
    store: ChromaVectorStore,
    query: str,
    *,
    k: int = 4,
) -> list[Document]:
    """Retourne les k chunks les plus pertinents pour la question."""
    if not query or not query.strip():
        raise ValueError("La question est vide.")
    if k <= 0:
        raise ValueError("k doit être > 0")
    return store.similarity_search(query.strip(), k=k)
