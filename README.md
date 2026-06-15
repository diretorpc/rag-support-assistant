# RAG Support Assistant

AI-powered customer support assistant that answers questions using **your company's own documents** — with source citations on every answer.

Upload PDFs (manuals, FAQs, policies), ask questions in natural language, and get accurate answers grounded in the uploaded content. Built with Retrieval-Augmented Generation (RAG) to minimize hallucinations: the assistant only answers from retrieved document chunks and cites exactly where each answer came from.

## How it works

```
PDF upload → text extraction → sentence-aware chunking → embeddings → ChromaDB
                                                                         │
User question → vector search (top 15 candidates) ───────────────────────┤
                          │                                              ▼
                          └─→ cross-encoder re-ranking → top 5 chunks
                                                            │
                                              Claude (Anthropic API)
                                                            │
                                          answer + source citations
```

Retrieval is two-stage: a fast vector search favours **recall** (pull many
candidates), then a cross-encoder re-ranker favours **precision** (keep only the
chunks most relevant to the question). This keeps answers grounded in the right
context instead of whatever merely looked similar in vector space.

## Stack

- **Backend:** Python 3.12 + FastAPI
- **Vector database:** ChromaDB (persistent, local — swappable for Pinecone)
- **Embeddings:** all-MiniLM-L6-v2 (ChromaDB default, runs locally)
- **Re-ranker:** cross-encoder/ms-marco-MiniLM-L-6-v2 (sentence-transformers)
- **LLM:** Claude (Anthropic API) — provider-agnostic design, one-line swap to GPT-4o
- **PDF parsing:** pypdf

## Features

- ✅ PDF ingestion with page-level metadata
- ✅ Sentence-aware chunking — chunks never break mid-sentence
- ✅ Two-stage retrieval: vector search + cross-encoder re-ranking
- ✅ Answers grounded ONLY in uploaded content — refuses to invent
- ✅ Source citations (document + page) on every answer
- ✅ REST API with interactive docs (`/docs`)

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # then fill in your ANTHROPIC_API_KEY

uvicorn backend.main:app --reload
```

Open `http://localhost:8000/docs` to try it:

1. `POST /upload` — upload a PDF
2. `POST /ask` — ask a question about it
3. Get an answer with citations

## Environment variables

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `CLAUDE_MODEL` | Model ID (default: `claude-opus-4-8`) |

## Project structure

```
backend/
├── main.py     # FastAPI app — endpoints
├── ingest.py   # PDF → sentence-aware chunks → ChromaDB
└── rag.py      # vector search → cross-encoder re-rank → Claude → cited answer
```

---

Built by [Matheus Dib Mouro](https://www.linkedin.com/in/matheus-dib-26b458160/) — AI Automation Developer.
