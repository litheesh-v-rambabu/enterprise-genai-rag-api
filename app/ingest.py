"""Document ingestion and chunking with LlamaIndex.

Documents are PII-redacted first, then split with LlamaIndex's
TokenTextSplitter so chunks respect sentence boundaries instead of
cutting mid-thought at a fixed character count.
"""
from llama_index.core import Document
from llama_index.core.node_parser import TokenTextSplitter

from app.guardrails import redact_pii
from app.retrieval import Chunk


def chunk_documents(
    documents: list[dict], chunk_size: int = 256, chunk_overlap: int = 32
) -> tuple[list[Chunk], list[str]]:
    """documents: [{"source": str, "text": str}]. Returns (chunks, pii_kinds)."""
    splitter = TokenTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    pii_found: list[str] = []
    for doc in documents:
        clean, found = redact_pii(doc["text"])
        pii_found.extend(found)
        llama_doc = Document(text=clean, metadata={"source": doc["source"]})
        for i, node in enumerate(splitter.get_nodes_from_documents([llama_doc])):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc['source']}#{i}",
                    source=doc["source"],
                    text=node.get_content(),
                )
            )
    return chunks, sorted(set(pii_found))
