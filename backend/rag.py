"""Retrieval + answer generation.

Two-stage retrieval: a fast vector search in ChromaDB pulls candidate chunks,
then a cross-encoder re-ranks them by true relevance to the question before the
top results are sent to Claude for a cited answer.
"""

import os

import anthropic
from sentence_transformers import CrossEncoder

from backend.ingest import get_collection

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-4-8")
RETRIEVE_K = 15  # candidates pulled from vector search (recall)
TOP_K = 5  # chunks kept after re-ranking (precision)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SYSTEM_PROMPT = """You are a customer support assistant. Answer questions using ONLY the \
document excerpts provided in <context>. Rules:
- If the answer is not in the context, say you don't have that information in the \
knowledge base — never invent an answer.
- Cite your sources: after each claim, add the excerpt number in brackets, e.g. [1] or [2][3].
- Answer in the same language the question was asked in.
- Be concise and direct."""

_client = anthropic.Anthropic()

# Lazy-load the cross-encoder so app startup and unrelated tests stay fast.
_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def ask(question: str) -> dict:
    """Retrieve, re-rank, and generate a cited answer for a question."""
    collection = get_collection()

    if collection.count() == 0:
        return {"answer": "The knowledge base is empty. Upload a document first.", "sources": []}

    # Stage 1 — vector search for candidate chunks (favours recall).
    n_candidates = min(RETRIEVE_K, collection.count())
    results = collection.query(query_texts=[question], n_results=n_candidates)
    candidate_chunks = results["documents"][0]
    candidate_metas = results["metadatas"][0]

    # Stage 2 — cross-encoder re-ranks candidates by relevance (favours precision).
    scores = get_reranker().predict([(question, chunk) for chunk in candidate_chunks])
    ranked = sorted(
        zip(scores, candidate_chunks, candidate_metas),
        key=lambda item: item[0],
        reverse=True,
    )[:TOP_K]

    context_parts = []
    sources = []
    for i, (_score, chunk, meta) in enumerate(ranked, start=1):
        context_parts.append(f"[{i}] (source: {meta['source']}, page {meta['page']})\n{chunk}")
        sources.append({"id": i, "source": meta["source"], "page": meta["page"]})

    context = "\n\n---\n\n".join(context_parts)

    response = _client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"<context>\n{context}\n</context>\n\nQuestion: {question}",
            }
        ],
    )

    answer = next((b.text for b in response.content if b.type == "text"), "")
    return {"answer": answer, "sources": sources}
