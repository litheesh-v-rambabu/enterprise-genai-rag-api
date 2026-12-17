"""FastAPI service: ingest documents, query with hybrid RAG.

Run locally:  uvicorn app.main:app --reload
Run in Docker: docker build -t enterprise-genai-rag-api . && \
               docker run -p 8000:8000 enterprise-genai-rag-api
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.guardrails import flag_prompt_injection, redact_pii
from app.ingest import chunk_documents
from app.prompts import build_prompt
from app.providers import get_provider
from app.retrieval import HybridRetriever

app = FastAPI(title="Enterprise GenAI RAG API", version="1.0.0")
retriever = HybridRetriever(alpha=float(os.environ.get("HYBRID_ALPHA", "0.6")))


class DocumentIn(BaseModel):
    source: str = Field(..., examples=["vpn.md"])
    text: str


class IngestIn(BaseModel):
    documents: list[DocumentIn]


class QueryIn(BaseModel):
    question: str
    top_k: int = 4


def _load_sample_docs() -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "sample_docs"
    docs = [
        {"source": p.name, "text": p.read_text(encoding="utf-8")}
        for p in sorted(sample_dir.glob("*.md"))
    ]
    if docs:
        chunks, _ = chunk_documents(docs)
        retriever.index(chunks)


@app.on_event("startup")
def startup() -> None:
    _load_sample_docs()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed_chunks": len(retriever.chunks),
        "provider": get_provider().name,
    }


@app.post("/ingest")
def ingest(payload: IngestIn) -> dict:
    if not payload.documents:
        raise HTTPException(status_code=422, detail="No documents supplied")
    docs = [d.model_dump() for d in payload.documents]
    chunks, pii_found = chunk_documents(docs)
    indexed = retriever.index(chunks)
    return {"indexed_chunks": indexed, "pii_redacted": pii_found}


@app.post("/query")
def query(payload: QueryIn) -> dict:
    question, pii_found = redact_pii(payload.question)
    if flag_prompt_injection(question):
        raise HTTPException(
            status_code=400, detail="Question flagged by prompt-injection guardrail"
        )
    hits = retriever.search(question, top_k=payload.top_k)
    prompt = build_prompt(question, hits)
    provider = get_provider()
    answer = provider.generate(prompt, hits)
    return {
        "answer": answer,
        "provider": provider.name,
        "pii_redacted": pii_found,
        "sources": [
            {
                "source": h.chunk.source,
                "chunk_id": h.chunk.chunk_id,
                "score": round(h.score, 4),
                "tfidf_score": round(h.tfidf_score, 4),
                "bm25_score": round(h.bm25_score, 4),
            }
            for h in hits
        ],
    }
