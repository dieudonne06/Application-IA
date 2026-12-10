"""Chaîne RAG (retrieval + LLM OpenRouter) avec réponse strictement grounded."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config.settings import Settings
from app.core.logging import get_logger
from app.rag.retriever import retrieve_documents
from app.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)


SYSTEM_PROMPT = """Tu es un assistant RAG.
Règles STRICTES:
- Réponds uniquement avec les informations présentes dans le CONTEXTE.
- N'utilise aucune connaissance externe.
- Si l'information n'est pas dans le contexte, réponds exactement:
  "Je ne trouve pas cette information dans les documents fournis."
- Quand tu donnes une information, cite la source sous la forme: [Titre | page X].
- Réponds en français, de manière claire et concise."""


def format_context(documents: list[Document]) -> str:
    """Formate les chunks récupérés pour injection dans le prompt."""
    if not documents:
        return "(Aucun contexte pertinent trouvé)"

    parts: list[str] = []
    for i, doc in enumerate(documents, start=1):
        title = str((doc.metadata or {}).get("title") or "Document sans titre")
        page = (doc.metadata or {}).get("page", "?")
        source = str((doc.metadata or {}).get("source") or "")
        parts.append(
            f"[Source {i}] Titre: {title} | Page: {page} | Fichier: {source}\n{doc.page_content}"
        )
    return "\n\n".join(parts)


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """Construit le client LLM via OpenRouter (API OpenAI-compatible)."""
    settings.validate_for_chat()
    return ChatOpenAI(
        model=settings.openrouter_chat_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
        timeout=settings.request_timeout,
    )


def build_rag_chain(settings: Settings):
    """Construit une chaîne LCEL simple: prompt -> llm -> texte."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Question:\n{question}\n\nCONTEXTE:\n{context}\n\n"
                "Réponds uniquement à partir du contexte et cite les sources [Titre | page X].",
            ),
        ]
    )
    llm = build_chat_model(settings)
    return prompt | llm | StrOutputParser()


def ask_question(
    *,
    question: str,
    store: ChromaVectorStore,
    settings: Settings,
    k: int | None = None,
) -> dict[str, Any]:
    """Exécute le flux RAG complet et retourne la réponse + sources utilisées."""
    top_k = k or settings.retrieval_top_k
    retrieved = retrieve_documents(store, question, k=top_k)
    context = format_context(retrieved)

    chain = build_rag_chain(settings)
    answer = chain.invoke({"question": question.strip(), "context": context})

    sources = []
    for doc in retrieved:
        md = doc.metadata or {}
        sources.append(
            {
                "title": md.get("title"),
                "page": md.get("page"),
                "source": md.get("source"),
                "doc_id": md.get("doc_id"),
                "chunk_index": md.get("chunk_index"),
            }
        )

    logger.info("RAG terminé: question traitée avec %d sources", len(sources))
    return {
        "question": question.strip(),
        "answer": answer,
        "sources": sources,
        "context": context,
    }
