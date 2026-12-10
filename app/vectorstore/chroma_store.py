"""Gestion du vector store ChromaDB (persistance locale)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.logging import get_logger

logger = get_logger(__name__)


class ChromaVectorStore:
    """Wrapper mince autour de Chroma pour centraliser la config et les opérations."""

    def __init__(
        self,
        *,
        persist_directory: str | Path,
        collection_name: str,
        embedding_function: Embeddings | None = None,
    ) -> None:
        self.persist_directory = str(Path(persist_directory).expanduser().resolve())
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # embedding_function peut être None pour des opérations de gestion locale (suppression/listing).
        # Elle est requise pour indexer/rechercher.
        self._store = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_function,
        )

    @property
    def store(self) -> Chroma:
        return self._store

    def _make_chunk_id(self, chunk: Document, fallback_index: int) -> str:
        metadata = chunk.metadata or {}
        doc_id = str(metadata.get("doc_id") or "doc")
        page = metadata.get("page", "p")
        chunk_index = metadata.get("chunk_index", fallback_index)
        start_index = metadata.get("start_index", "na")
        # ID déterministe pour faciliter la réindexation/idempotence.
        return f"{doc_id}:p{page}:c{chunk_index}:s{start_index}"

    def index_chunks(self, chunks: Sequence[Document], *, doc_id: str | None = None) -> dict[str, Any]:
        """Indexe des chunks.

        Si `doc_id` est fourni (ou présent dans les métadonnées), les anciens chunks
        du même document sont supprimés avant insertion (mise à jour idempotente).
        """
        chunk_list = list(chunks)
        if not chunk_list:
            return {"indexed": 0, "deleted": 0, "doc_ids": []}

        resolved_doc_ids = {
            str((chunk.metadata or {}).get("doc_id"))
            for chunk in chunk_list
            if (chunk.metadata or {}).get("doc_id")
        }
        if doc_id:
            resolved_doc_ids.add(doc_id)

        deleted = 0
        for current_doc_id in sorted(resolved_doc_ids):
            deleted += self.delete_by_doc_id(current_doc_id)

        ids = [self._make_chunk_id(chunk, i) for i, chunk in enumerate(chunk_list)]
        # add_documents côté LangChain gère l'ajout; ids explicites => upsert-like.
        self._store.add_documents(documents=chunk_list, ids=ids)

        logger.info(
            "Indexation terminée: %d chunks ajoutés, %d anciens supprimés (docs=%s)",
            len(chunk_list),
            deleted,
            sorted(resolved_doc_ids),
        )
        return {
            "indexed": len(chunk_list),
            "deleted": deleted,
            "doc_ids": sorted(resolved_doc_ids),
            "ids": ids,
        }

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Supprime tous les chunks d'un document (via métadonnée doc_id)."""
        if not doc_id:
            raise ValueError("doc_id est requis")
        existing = self._get_ids_by_where({"doc_id": doc_id})
        if not existing:
            return 0
        self._store.delete(ids=existing)
        logger.info("Suppression doc_id=%s: %d chunks supprimés", doc_id, len(existing))
        return len(existing)

    def delete_by_source(self, source: str | Path) -> int:
        """Supprime tous les chunks associés à un chemin source."""
        normalized = str(Path(source).expanduser().resolve())
        existing = self._get_ids_by_where({"source": normalized})
        if not existing:
            return 0
        self._store.delete(ids=existing)
        logger.info("Suppression source=%s: %d chunks supprimés", normalized, len(existing))
        return len(existing)

    def delete_by_title(self, title: str) -> int:
        """Supprime tous les chunks associés à un titre exact."""
        if not title.strip():
            raise ValueError("title est requis")
        existing = self._get_ids_by_where({"title": title.strip()})
        if not existing:
            return 0
        self._store.delete(ids=existing)
        logger.info("Suppression title=%s: %d chunks supprimés", title, len(existing))
        return len(existing)

    def _get_ids_by_where(self, where: dict[str, Any]) -> list[str]:
        """Récupère les IDs de la collection correspondant au filtre."""
        collection = self._store._collection  # API Chroma sous-jacente
        result = collection.get(where=where, include=[])
        ids = result.get("ids") or []
        return list(ids)

    def similarity_search(self, query: str, *, k: int = 4) -> list[Document]:
        return self._store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, *, k: int = 4) -> list[tuple[Document, float]]:
        return self._store.similarity_search_with_score(query, k=k)

    def as_retriever(self, *, k: int = 4):
        return self._store.as_retriever(search_kwargs={"k": k})
