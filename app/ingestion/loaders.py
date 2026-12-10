"""Chargement de documents (PDF uniquement)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from app.core.logging import get_logger
from app.models.document import clean_text, make_doc_id, normalize_page, resolve_title

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf"}


def load_pdf(
    path: str | Path,
    *,
    title: str | None = None,
) -> list[Document]:
    """Charge un PDF en Documents LangChain (un par page) avec métadonnées normalisées.

    Métadonnées garanties sur chaque document:
    - source: chemin absolu
    - file_name: nom du fichier
    - title: titre de référence (appelant > metadata PDF > nom fichier)
    - page: numéro de page 1-based
    - doc_id: identifiant stable du document
    """
    source_path = Path(path).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Fichier introuvable: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Le chemin n'est pas un fichier: {source_path}")
    if source_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format non supporté: {source_path.suffix}. Formats supportés: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    loader = PyPDFLoader(str(source_path))
    pages = loader.load()
    if not pages:
        raise ValueError(f"Aucun contenu extrait du PDF: {source_path}")

    pdf_metadata: dict[str, Any] = {}
    # PyPDFLoader place parfois des métadonnées dans metadata; on tente de lire via pypdf aussi.
    try:
        from pypdf import PdfReader  # import local pour éviter coût inutile si non utilisé

        reader = PdfReader(str(source_path))
        if reader.metadata:
            pdf_metadata = dict(reader.metadata)
    except Exception as exc:  # noqa: BLE001 - fallback non bloquant
        logger.debug("Métadonnées PDF non lues pour %s: %s", source_path, exc)

    resolved_title = resolve_title(source_path, explicit_title=title, pdf_metadata=pdf_metadata)
    doc_id = make_doc_id(source_path)

    documents: list[Document] = []
    for index, page_doc in enumerate(pages):
        raw_page = page_doc.metadata.get("page", index)
        page_number = normalize_page(raw_page)
        content = clean_text(page_doc.page_content or "")
        if not content:
            continue

        metadata = {
            "source": str(source_path),
            "file_name": source_path.name,
            "title": resolved_title,
            "page": page_number,
            "doc_id": doc_id,
        }
        documents.append(Document(page_content=content, metadata=metadata))

    if not documents:
        raise ValueError(f"Le PDF ne contient aucun texte exploitable: {source_path}")

    logger.info("PDF chargé: %s (%d pages exploitables)", source_path.name, len(documents))
    return documents


def load_documents(paths: list[str | Path], *, title: str | None = None) -> list[Document]:
    """Charge plusieurs PDF. Si `title` est fourni, il s'applique à tous les fichiers passés."""
    all_docs: list[Document] = []
    for path in paths:
        all_docs.extend(load_pdf(path, title=title))
    return all_docs
