"""Exemple d'utilisation (sans interface graphique).

Avant d'exécuter:
1) Créer/activer un venv
2) pip install -r requirements.txt
3) Copier .env.example vers .env et renseigner OPENROUTER_API_KEY

Exemples:
  python main.py ingest ./roman.pdf --title "Roman"
  python main.py ask "Quel est le personnage principal ?"
  python main.py delete --source ./roman.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config.settings import get_settings
from app.core.logging import setup_logging
from app.services import ask, delete_document, ingest_documents


def _cmd_ingest(args: argparse.Namespace) -> None:
    result = ingest_documents(args.paths, title=args.title)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_ask(args: argparse.Namespace) -> None:
    result = ask(args.question, k=args.k)
    print("\n=== RÉPONSE ===\n")
    print(result["answer"])
    print("\n=== SOURCES ===")
    for src in result["sources"]:
        print(f"- {src.get('title')} | page {src.get('page')} ({src.get('source')})")


def _cmd_delete(args: argparse.Namespace) -> None:
    result = delete_document(doc_id=args.doc_id, source=args.source, title=args.title)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pipeline RAG PDF (Chroma + OpenRouter)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingestion de PDF (load->chunk->embed->store)")
    p_ingest.add_argument("paths", nargs="+", help="Chemin(s) vers des PDF")
    p_ingest.add_argument("--title", help="Titre explicite à appliquer aux documents")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_ask = sub.add_parser("ask", help="Poser une question au RAG")
    p_ask.add_argument("question", help="Question utilisateur")
    p_ask.add_argument("-k", type=int, default=None, help="Nombre de chunks récupérés")
    p_ask.set_defaults(func=_cmd_ask)

    p_delete = sub.add_parser("delete", help="Supprimer un document indexé")
    p_delete.add_argument("--doc-id", help="ID de document")
    p_delete.add_argument("--source", help="Chemin source du document")
    p_delete.add_argument("--title", help="Titre exact du document")
    p_delete.set_defaults(func=_cmd_delete)

    return parser


def main() -> None:
    setup_logging()
    # Valide la config tôt (utile pour erreurs claires). La clé peut être absente
    # si l'utilisateur veut seulement tester le parsing, mais les appels API échoueront.
    settings = get_settings()
    # On ne valide pas la clé ici pour permettre `delete` local sans appel API;
    # les fonctions qui en ont besoin lèvent une erreur explicite.
    _ = settings

    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
