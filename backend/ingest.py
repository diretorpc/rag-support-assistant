"""PDF ingestion: extract text, split into coherent chunks, store in ChromaDB."""

import re
from pathlib import Path

import chromadb
from pypdf import PdfReader

CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
CHUNK_SIZE = 900  # target characters per chunk
CHUNK_OVERLAP = 150  # characters carried between chunks for context continuity

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# Split on sentence boundaries (after . ! ?) so chunks never break mid-sentence.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def get_collection() -> chromadb.Collection:
    # ChromaDB's default embedding function (all-MiniLM-L6-v2) runs locally — no API key needed
    return _client.get_or_create_collection(name="documents")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into coherent, sentence-aware chunks.

    Whole sentences are packed up to `size` characters so a chunk never cuts a
    sentence in half. A trailing `overlap` of characters is carried into the next
    chunk so context isn't lost at boundaries. Sentences longer than `size` are
    hard-split as a fallback.
    """
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than size ({size})")

    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > size:  # oversized single sentence: hard-split it
            if current:
                chunks.append(current.strip())
                current = ""
            for start in range(0, len(sentence), size - overlap):
                piece = sentence[start : start + size].strip()
                if piece:
                    chunks.append(piece)
            continue

        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap else ""
            current = f"{tail} {sentence}".strip()
        else:
            current = f"{current} {sentence}".strip() if current else sentence

    if current.strip():
        chunks.append(current.strip())
    return chunks


def ingest_pdf(file_path: str) -> dict:
    """Extract a PDF page by page, chunk it, and store chunks with source metadata."""
    path = Path(file_path)
    reader = PdfReader(file_path)
    collection = get_collection()

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for chunk_index, chunk in enumerate(chunk_text(text)):
            ids.append(f"{path.stem}-p{page_number}-c{chunk_index}")
            documents.append(chunk)
            metadatas.append({"source": path.name, "page": page_number})

    if not documents:
        return {"file": path.name, "pages": len(reader.pages), "chunks": 0,
                "warning": "No extractable text found (scanned PDF without OCR?)"}

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return {"file": path.name, "pages": len(reader.pages), "chunks": len(documents)}
