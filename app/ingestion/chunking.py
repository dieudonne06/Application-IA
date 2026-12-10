"""Découpage des documents en chunks, en conservant les métadonnées (titre/page)."""

from __future__ import annotations

from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logging import get_logger

logger = get_logger(__name__)


def build_chunks(
    documents: Sequence[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Découpe des documents en chunks.

    - Découpage récursif (paragraphes/lignes/phrases/espaces/caractères).
    - Conserve les métadonnées d'origine (source, file_name, title, page, doc_id).
    - Ajoute `chunk_index` et `start_index` pour traçabilité.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap doit être >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap doit être inférieur à chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks = splitter.split_documents(list(documents))

    # Index par document pour une numérotation stable/lisible.
    counters: dict[str, int] = {}
    for chunk in chunks:
        metadata = dict(chunk.metadata or {})
        doc_id = str(metadata.get("doc_id") or "unknown")
        index = counters.get(doc_id, 0)
        counters[doc_id] = index + 1

        metadata["chunk_index"] = index
        # Normalise start_index (peut être absent selon splitter)
        if "start_index" in metadata:
            try:
                metadata["start_index"] = int(metadata["start_index"])
            except (TypeError, ValueError):
                metadata.pop("start_index", None)

        # Garantit les champs de référence.
        metadata.setdefault("title", "Document sans titre")
        metadata.setdefault("page", 1)
        metadata.setdefault("source", "")
        metadata.setdefault("file_name", "")

        chunk.metadata = metadata

    logger.info("Chunks créés: %d (à partir de %d documents/pages)", len(chunks), len(documents))
    return chunks
