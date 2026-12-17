# Enterprise GenAI RAG API

A production-shaped retrieval-augmented generation service for enterprise
support knowledge: hybrid search, provider-agnostic LLM backends, and
responsible-AI guardrails, behind a FastAPI service with Docker and CI.

## Why this design

- **Hybrid retrieval** — TF-IDF cosine (scikit-learn) fused with BM25.
  Vector-style search catches paraphrases; BM25 catches exact terms,
  error codes and IDs that embeddings miss. Fusion weight is configurable
  (`HYBRID_ALPHA`, default 0.6).
- **LlamaIndex ingestion** — documents are chunked with LlamaIndex's
  `TokenTextSplitter` (token-aware chunking with overlap, no runtime downloads).
- **Provider-agnostic LLM layer** — one `generate(prompt, hits)` interface
  with backends for a local offline extractive answerer (default, used in
  CI), OpenAI, Azure OpenAI and Google Gemini, selected by
  `LLM_PROVIDER`. AWS Bedrock / Vertex AI slot in as further classes
  without touching the API or retrieval layers.
- **Hybrid prompting** — system instruction, retrieved context, a few-shot
  example and explicit grounding/citation rules assembled in one auditable
  module (`app/prompts.py`).
- **Responsible AI / data privacy** — PII (email, phone, SSN, card) is
  redacted before indexing and before any query reaches a provider;
  prompt-injection attempts are flagged and rejected.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# or
docker build -t enterprise-genai-rag-api .
docker run -p 8000:8000 enterprise-genai-rag-api
```

Sample documents in `sample_docs/` are indexed on startup.

```bash
curl localhost:8000/health
curl -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I fix a stale VPN session?"}'
curl -X POST localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"source": "policy.md", "text": "..."}]}'
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `local` | `local` \| `openai` \| `azure` \| `gemini` |
| `LLM_API_KEY` | — | API key for the chosen provider |
| `LLM_MODEL` | provider default | Model / deployment name |
| `AZURE_OPENAI_ENDPOINT` | — | Azure OpenAI resource endpoint |
| `HYBRID_ALPHA` | `0.6` | TF-IDF weight in hybrid fusion |

## Tests

```bash
pytest -q
```

Tests run fully offline against the local provider: API behaviour, PII
redaction, prompt-injection blocking, hybrid ranking and LlamaIndex
chunking. GitHub Actions runs the same suite on every push.

## Layout

```
app/main.py        FastAPI service (/health, /ingest, /query)
app/retrieval.py   Hybrid TF-IDF + BM25 retriever
app/ingest.py      LlamaIndex chunking + redaction
app/providers.py   Local / OpenAI / Azure OpenAI / Gemini backends
app/prompts.py     Hybrid prompt assembly
app/guardrails.py  PII redaction, prompt-injection flags
tests/             Offline pytest suite
sample_docs/       Demo knowledge base, indexed on startup
```
