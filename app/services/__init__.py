"""Services haut niveau (API simple pour intégration UI)."""

from .rag_service import (
    ask,
    build_chunks,
    delete_document,
    get_vector_store,
    index_chunks,
    ingest_documents,
)

__all__ = [
    "ask",
    "build_chunks",
    "delete_document",
    "get_vector_store",
    "index_chunks",
    "ingest_documents",
]
