# RAG PDF (modules, sans UI)

Base modulaire pour ingestion PDF + RAG avec LangChain, ChromaDB et OpenRouter.

## Fonctionnalités
- Ingestion : `charger -> chunker -> embedder -> stocker dans Chroma`
- RAG : retrieval + LLM OpenRouter, réponse basée uniquement sur les documents indexés
- Références sources : **titre + page** sur chaque chunk/source
- Mise à jour/suppression d'un document indexé (par `doc_id`, `source`, ou `title`)
- API Python simple (réutilisable plus tard par une interface graphique)

## Structure
```text
app/
  config/settings.py            # configuration (.env / env vars)
  core/logging.py               # logging
  models/document.py            # normalisation métadonnées (titre/page/doc_id)
  ingestion/loaders.py          # chargement PDF (PyPDFLoader)
  ingestion/chunking.py         # chunking récursif
  ingestion/embeddings.py       # embeddings OpenRouter (OpenAI-compatible)
  vectorstore/chroma_store.py   # persistance Chroma + indexation/suppression
  rag/retriever.py              # retrieval
  rag/chain.py                  # prompt RAG grounded + LLM OpenRouter
  services/rag_service.py       # API haut niveau
main.py                         # exemple CLI
```

## Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# puis renseigner OPENROUTER_API_KEY dans .env
```

## Configuration (OpenRouter)
La clé API est lue depuis l'environnement (`.env` supporté) :
- `OPENROUTER_API_KEY` (placeholder prévu, à renseigner plus tard)
- `OPENROUTER_BASE_URL` (défaut: `https://openrouter.ai/api/v1`)
- `OPENROUTER_CHAT_MODEL`
- `OPENROUTER_EMBEDDING_MODEL`

## API Python (pour future GUI)
```python
from app.services import ingest_documents, build_chunks, index_chunks, ask, delete_document

# Ingestion complète (charge + chunk + embed + index)
result = ingest_documents(["./roman.pdf"], title="Roman")

# Ou en étapes (utile pour une GUI)
from app.ingestion.loaders import load_documents
docs = load_documents(["./roman.pdf"], title="Roman")
chunks = build_chunks(docs)
index_chunks(chunks)

# Question/Réponse (RAG, réponse basée sur les documents)
response = ask("Quel est le personnage principal ?")
print(response["answer"])
print(response["sources"])  # contient title + page + source

# Suppression / mise à jour
delete_document(source="./roman.pdf")
```

## CLI d'exemple
```bash
python main.py ingest ./roman.pdf --title "Roman"
python main.py ask "Résume le début de l'histoire"
python main.py delete --source ./roman.pdf
```

## Notes
- Le titre est résolu avec la priorité : `title` fourni par l'appelant > métadonnée PDF > nom de fichier.
- Les chunks conservent les métadonnées `title`, `page`, `source`, `doc_id`, `chunk_index`.
- L'indexation est idempotente par `doc_id` (les anciens chunks du document sont supprimés avant réindexation).
- Le prompt RAG impose de répondre uniquement à partir du contexte récupéré.
