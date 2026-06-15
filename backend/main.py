"""RAG Support Assistant — FastAPI app."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # must run before importing rag (reads ANTHROPIC_API_KEY)

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.ingest import get_collection, ingest_pdf
from backend.rag import ask

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="RAG Support Assistant",
    description="Upload company documents, ask questions, get answers with source citations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Question(BaseModel):
    question: str


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "documents_indexed": get_collection().count()}


@app.post("/upload")
async def upload(file: UploadFile) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    destination = DATA_DIR / Path(file.filename).name
    destination.write_bytes(await file.read())

    return ingest_pdf(str(destination))


@app.post("/ask")
def ask_question(payload: Question) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return ask(question)
