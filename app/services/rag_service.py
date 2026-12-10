"""API haut niveau (point d'entrée pour une future interface graphique).

Fonctions principales:
- ingest_documents(...) : charger -> chunker -> embedder -> stocker dans Chroma
- build_chunks(...)     : chunker des documents déjà chargés
- index_chunks(...)     : embedder + stocker des chunks
- delete_document(...)  : supprimer un document indexé
- ask(...)              : RAG (retrieval + LLM OpenRouter), réponse basée sur les docs
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document

from app.config.settings import Settings, get_settings
from app.core.logging import get_logger, setup_logging
from app.ingestion.chunking import build_chunks as split_documents
from app.ingestion.embeddings import build_embeddings
from app.ingestion.loaders import load_documents
from app.models.document import make_doc_id
from app.rag.chain import ask_question
from app.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)


def get_vector_store(settings: Settings | None = None, *, require_embeddings: bool = True) -> ChromaVectorStore:
    """Initialise le vector store Chroma avec la config courante.

    Args:
        require_embeddings: si True, construit le client d'embeddings (requis pour indexation/recherche).
            Mettre False pour les opérations locales de gestion (ex: suppression) sans appel API.
    """
    settings = settings or get_settings()
    embeddings = build_embeddings(settings) if require_embeddings else None
    return ChromaVectorStore(
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
    )


def ingest_documents(
    paths: Sequence[str | Path],
    *,
    title: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Pipeline complet d'ingestion: charge -> chunk -> embed -> stocke.

    Args:
        paths: chemins des fichiers PDF à ingérer.
        title: titre explicite (optionnel). Priorité: title > métadonnée PDF > nom fichier.
               Si plusieurs fichiers sont passés, le titre s'applique à chaque fichier.
        settings: configuration optionnelle (sinon chargée depuis .env).

    Returns:
        Résumé d'ingestion (nb docs/pages, nb chunks, ids).
    """
    settings = settings or get_settings()
    setup_logging()

    file_paths = [Path(p) for p in paths]
    if not file_paths:
        raise ValueError("Aucun fichier fourni.")

    documents = load_documents(file_paths, title=title)
    chunks = split_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    store = get_vector_store(settings)
    # Regroupe par doc_id pour mise à jour idempotente par document.
    chunks_by_doc: dict[str, list[Document]] = {}
    for chunk in chunks:
        doc_id = str((chunk.metadata or {}).get("doc_id") or "unknown")
        chunks_by_doc.setdefault(doc_id, []).append(chunk)

    results = []
    for doc_id, doc_chunks in chunks_by_doc.items():
        result = store.index_chunks(doc_chunks, doc_id=doc_id)
        results.append(result)

    total_indexed = sum(r.get("indexed", 0) for r in results)
    total_deleted = sum(r.get("deleted", 0) for r in results)

    logger.info("Ingestion terminée: %d chunks indexés", total_indexed)
    return {
        "files": [str(Path(p).expanduser().resolve()) for p in file_paths],
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_indexed": total_indexed,
        "chunks_deleted_before_reindex": total_deleted,
        "doc_ids": sorted(chunks_by_doc.keys()),
    }


def build_chunks(
    documents: Sequence[Document],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Crée des chunks à partir de documents déjà chargés.

    Fonction pratique pour l'UI: permet de charger puis chunker séparément.
    """
    settings = settings or get_settings()
    return split_documents(
        documents,
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
    )


def index_chunks(
    chunks: Sequence[Document],
    *,
    doc_id: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Indexe des chunks déjà construits dans ChromaDB.

    Fonction pratique pour l'UI: permet de chunker puis indexer séparément.
    """
    settings = settings or get_settings()
    store = get_vector_store(settings)
    return store.index_chunks(chunks, doc_id=doc_id)


def delete_document(
    *,
    doc_id: str | None = None,
    source: str | Path | None = None,
    title: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Supprime un document indexé (par doc_id, source ou titre)."""
    settings = settings or get_settings()
    # La suppression est locale (Chroma persistant) et ne nécessite pas d'embeddings/API.
    store = get_vector_store(settings, require_embeddings=False)

    deleted = 0
    criteria: dict[str, Any] = {}

    if doc_id:
        deleted = store.delete_by_doc_id(doc_id)
        criteria["doc_id"] = doc_id
    elif source:
        deleted = store.delete_by_source(source)
        criteria["source"] = str(Path(source).expanduser().resolve())
        criteria["doc_id"] = make_doc_id(source)
    elif title:
        deleted = store.delete_by_title(title)
        criteria["title"] = title
    else:
        raise ValueError("Fournir doc_id, source ou title pour la suppression.")

    return {"deleted_chunks": deleted, "criteria": criteria}


def ask(
    question: str,
    *,
    k: int | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Pose une question en RAG.

    Le modèle est instruit de répondre uniquement à partir des documents indexés.
    La réponse inclut les sources (titre + page).
    """
    settings = settings or get_settings()
    setup_logging()
    store = get_vector_store(settings)
    return ask_question(question=question, store=store, settings=settings, k=k)
