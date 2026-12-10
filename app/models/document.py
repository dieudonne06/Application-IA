"""Modèles de données et utilitaires métadonnées."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
import hashlib
import re


@dataclass(slots=True)
class SourceDocument:
    """Document source chargé (avant chunking)."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Nettoyage léger (préserve le contenu, réduit le bruit)."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def make_doc_id(source_path: str | Path) -> str:
    """ID stable pour un document (basé sur le chemin absolu)."""
    normalized = str(Path(source_path).expanduser().resolve())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def resolve_title(
    source_path: str | Path,
    *,
    explicit_title: str | None = None,
    pdf_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Résout le titre selon la priorité: appelant > métadonnée PDF > nom de fichier."""
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()

    if pdf_metadata:
        raw_title = pdf_metadata.get("/Title") or pdf_metadata.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            return raw_title.strip()

    return Path(source_path).stem


def normalize_page(value: Any) -> int:
    """Normalise un numéro de page en entier >= 1.

    PyPDF/LangChain utilisent généralement des pages 0-based en métadonnée.
    On convertit en 1-based pour l'affichage/référence utilisateur.
    """
    if value is None:
        return 1
    try:
        page = int(value)
    except (TypeError, ValueError):
        return 1
    # Heuristique: 0 -> 1, sinon on suppose déjà 1-based ou on borne à 1.
    if page == 0:
        return 1
    return page if page >= 1 else 1
