# TravelSathi

A closed-domain question-answering assistant for **Indian Railways rules and passenger policies** (refunds and TDR,
cancellation charges, passenger rights, amenities, the Railways Act). It answers *only* from a small set of official
documents, cites the document and page for every claim, and refuses when the documents do not contain the answer.

Built as a Retrieval-Augmented Generation (RAG) system with free-tier infrastructure only.

> **Not official advice.** Answers come from a limited document set whose currency has not been verified
> (every document's `status` is `uncertain`). Check IRCTC / indianrailways.gov.in before acting on an answer.

## How it works

```
 Streamlit UI ──HTTPS+SSE──▶ FastAPI backend ───────────────▶ Supabase (Postgres + Auth + RLS)
 (login, chat, citations)     │  verify JWT -> user_id          conversations, messages, profiles
                              │  intent router (LLM tool call, closed enum)
                              │  follow-up rewrite  ->  hybrid retrieval (FAISS vectors + BM25, RRF)
                              │  relevance gate  ->  grounded generation ([S#] citations or abstain)
                              ▼
                     Gemini / Groq (free quota; bounded retry, fallback between the two)
```

Every request is authenticated with a Supabase JWT; the backend takes `user_id` from the verified token only, and
row-level security in the database is a second, independent barrier.

## Repository layout

| Path | What |
|---|---|
| `backend/app/` | FastAPI app: `api/`, `agents/` (router), `rag/` (ingest, chunk, embed, retrieve, generate), `memory/`, `providers/` (Gemini, Groq, fallback), `database/`, `evaluation/` |
| `backend/data/` | `manifest.json`, source PDFs with OCR sidecars, `eval/questions.jsonl` |
| `backend/scripts/` | `build_index`, `evaluate`, `list_models`, `ocr_pdf` |
| `frontend/` | Streamlit app (no RAG logic; talks to the backend over HTTP) |
| `supabase/` | SQL migration and the row-level-security self-test |
| `docs/` | `architecture`, `setup`, `database`, `api`, `evaluation`, `deployment`, `interview` |

## Quick start

See [docs/setup.md](docs/setup.md). Short version: create a Supabase project and apply
`supabase/migrations/*.sql`, copy `.env.example` to `.env`, `pip install -r backend/requirements.txt`,
`python -m scripts.build_index`, `uvicorn app.main:app`, then `streamlit run frontend/app.py`.

## Tests

```
cd backend  && python -m pytest        # 325 tests
cd frontend && python -m pytest        # 28 tests (includes a real-socket integration test)
```
Run on Python 3.11 (the deployed version) and 3.13. No test needs a network, a paid API or an API key.

## Honest status

* The index in development was built with a deterministic **stand-in embedder** because the build sandbox could not reach
  Hugging Face. Production uses `sentence-transformers/all-MiniLM-L6-v2`; retrieval numbers in
  [docs/evaluation.md](docs/evaluation.md) are for the stand-in and **must be re-run** with the real model, including
  re-calibrating the relevance threshold.
* Answer quality with a live LLM has not been measured (`python -m scripts.evaluate --generate` does it).
* Scanned documents were OCR'd; margin clause numbers are unreliable, so citations are by page, not clause.
* See [docs/deployment.md](docs/deployment.md) for free-tier behaviour (cold starts, 512 MB memory risk, Supabase pausing).
