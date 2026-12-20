# TravelSathi — Architecture and Implementation Plan (Phase 1)

Status: **plan only, no application code written yet.**

## 1. Request flow

```
Streamlit (or other UI)  --HTTP/SSE-->  FastAPI
                                          |
        JWT verify (Supabase) -> intent router
                                          |
      greeting / out-of-domain  -> hardcoded reply (no embeddings, no FAISS, no LLM)
      railway question -> history window -> query rewrite -> embed -> FAISS + BM25
                          -> hybrid fuse -> rerank -> threshold check
                              |-- below threshold -> abstention reply (no LLM answer)
                              '-- above -> context builder -> LLM (Gemini/Groq) -> SSE tokens
                                          -> sources event -> persist message -> done event
```

Conversation memory (Supabase) and knowledge retrieval (FAISS) are separate stores and separate code paths.

## 2. Key design decisions

| Decision | Choice | Reason (interview answer) |
|---|---|---|
| Vector store | FAISS `IndexFlatIP` over L2-normalised vectors | Corpus is small (a few thousand chunks), exact search is fast, inner product on normalised vectors = cosine similarity, so thresholds are interpretable. No ANN approximation error. |
| Embeddings | `all-MiniLM-L6-v2` (384-d), configurable | Free, local, small. Index stores model name + dimension; loading refuses a mismatch. |
| Hybrid | BM25 (`rank_bm25`) + FAISS, fused with Reciprocal Rank Fusion (weighted option) | RRF avoids comparing incompatible score scales. Keyword search helps with exact terms such as "Tatkal", "TDR", "RAC". |
| Reranker | Start with a lightweight local cross-encoder (`ms-marco-MiniLM-L-6-v2`) behind an interface, with a no-op fallback | Free, swappable, evaluated on the test set before enabling. |
| Relevance gate | Threshold on top reranked/cosine score, calibrated on the eval set | Prevents the LLM from seeing weak context, which is the main hallucination cause. |
| Router | Deterministic greeting regex first, then LLM tool-calling with a closed enum of 4 tools, args validated by Pydantic | Saves quota, no arbitrary function execution. Router can never produce a railway answer. Uncertain result falls back to the RAG path, where the relevance gate still protects. |
| Provider layer | `LLMProvider` ABC with `generate`, `stream`, `call_tool`; Gemini and Groq implementations; factory + fallback chain | Env-configured; fallback only between the two configured providers, bounded retries with exponential backoff. |
| Auth | Supabase Auth issues JWTs; FastAPI verifies signature and claims (JWKS for asymmetric keys, or the JWT secret for HS256 projects); `user_id` always comes from the token | Never trusts the request body. |
| DB access | Backend uses the user's JWT against PostgREST so RLS applies; service-role key is used only for narrow server tasks and is never sent to the frontend | Defence in depth: backend checks plus RLS. |
| Memory | Last N messages (default 10) trimmed to a token budget; separate budgets for system, history, context and output | Never sends unbounded history. |
| Streaming | SSE events: `token`, `sources`, `error`, `done`; assistant message persisted after successful completion | Evaluation is offline and never blocks the stream. |
| Evaluation | Offline script with labelled JSON dataset: P@K, R@K, MRR, doc-hit accuracy, citation validity, abstention correctness; no paid API by default | Deterministic and reproducible. |

## 3. Knowledge base policy

- Sources are only the official sites listed in the brief. Every document gets a manifest entry (id, title, category, organisation, URL, publication date, effective date, verification date, circular/version, status).
- Status values: `current_verified`, `historical`, `uncertain`. The generator is told each source's status/date and must disclose them.
- Titles, URLs and dates are recorded only after the document is actually opened. Nothing is filled from memory.
- Scanned PDFs are detected (near-empty text layer) and reported as needing OCR rather than silently skipped.

## 4. Deployment constraints

- **Vercel does not run a Streamlit server.** Options: (a) keep Streamlit and host it on Streamlit Community Cloud (free) or a Render/Hugging Face Space; (b) build a Next.js frontend for Vercel. Option (b) is the better fit for the Vercel requirement and for SSE streaming, but it is a stack change, so **I need your approval** before doing it. Recommendation: build Streamlit first (Phase 10) and decide then.
- **Render free tier**: filesystem is ephemeral, the service sleeps after inactivity (cold start tens of seconds), and RAM is limited (512 MB). `torch` + sentence-transformers is heavy. Plan: commit the *built* FAISS index and metadata (non-sensitive, small) to the repo, and lazy-load the embedding model; keep `build_index` as the rebuild path. If memory is too tight, document it as a blocker and consider a smaller runtime (e.g. ONNX/CPU-only torch).
- Free-tier quotas for Gemini/Groq and available model names change; model names go in env vars and are checked against the provider's model list at setup time.

## 5. Phases

1. Plan and inspection (this document).
2. Backend foundation: config, logging, exceptions, `/health`, tests.
3. Knowledge base and ingestion, `python -m scripts.build_index`.
4. Intent router and tool calling.
5. Retrieval (vector, BM25, hybrid, rerank, threshold).
6. LLM providers, fallback, grounded generation, citations.
7. Memory and Supabase persistence.
8. SSE streaming.
9. Auth, migrations, RLS, cross-user tests.
10. Frontend.
11. Evaluation and report.
12. GitHub push.
13. Deployment.
14. Interview preparation.

Each phase ends with a summary, files changed, and real test output.

## 6. Phase 3 notes (ingestion)

- **Sources**: PDFs listed in `backend/data/manifest.json` (metadata is never guessed; an unlisted PDF is skipped and reported) and pasted-text files (`.txt`/`.md`) using the `=== SOURCE START ===` block format, which carries its own metadata. Pasted text has no pages, so its citation locator is the section heading. Status defaults to `uncertain` unless explicitly set.
- **Cleaning**: Unicode NFKC, zero-width removal, de-hyphenation, hard-wrap joining (list items kept on their own lines), and removal of running headers/footers only from page edges and only when repeated on >= 60% of pages. Digits count as variable only on "Page N of M" style lines.
- **Chunking**: sentence-aware, per-page/section, overlap, qualifier sentences ("Provided that", "However", "Except"...) glued to the previous sentence, abbreviations such as "Rs." not split.
- **Embeddings**: `all-MiniLM-L6-v2` by default. `local-hash-v1` is a download-free development stand-in. The index records model + dimension and refuses to load/search under a different one.
- **Index**: `IndexFlatIP` on normalised vectors, atomic rebuild (temp dir then swap), duplicate detection by content hash, version id derived from chunk hashes.
- **Command**: `cd backend && python -m scripts.build_index` (add `--embedding-model local-hash-v1` for the stand-in).

## 7. Phase 4 notes (intent router and function calling)

Order of decisions in `agents/intent_router.py`:
1. empty / over 2000 chars -> fixed message.
2. **Whole-message greeting** (regex on the normalised text) -> fixed reply, no LLM. "hi, what is the refund rule?" is *not* a greeting and continues.
3. **PNR number + the word "pnr"** -> fixed "live data unsupported" reply; the number is never sent to an LLM (personal data) and we cannot look up live status anyway.
4. **LLM function calling** over exactly four tools (`handle_greeting`, `handle_out_of_domain`, `handle_railway_question`, `handle_unsupported_railway_question`), forced selection, last 4 turns of history for follow-ups.
5. Anything else (provider error, timeout 8 s, unknown tool, bad arguments, implausible greeting verdict) -> keyword + context fallback. Fallback sends off-topic text to the canned out-of-domain reply, not to RAG.

Why this is safe:
- Tool arguments are **closed enums** (`extra="forbid"`), so the model cannot smuggle free text into a reply, a retrieval query or code.
- The handler table is a fixed dict; model-supplied names never select code dynamically.
- The retrieval query is always the user's own message, never model output.
- User text is wrapped in `<user_message>` tags with the closing tag neutralised, and the prompt says it is data.
- Even a successfully injected "railway" verdict only reaches RAG, which has its own relevance threshold and grounding rules.
- `app/agents` imports no retrieval code (checked by an AST test), so canned replies cannot trigger embeddings or FAISS.
- `handle_railway_question` is chosen for *any* railway rule/policy question; whether the KB can answer is decided by retrieval (abstention), not by the router.

## 8. Phase 5 notes (retrieval)

Pipeline in `rag/retriever.py`:
`normalize_query` -> embed (same model as index; mismatch raises) -> FAISS top-N (filtered) + BM25 top-N (filtered) -> fuse -> near-duplicate removal -> rerank -> top-K -> relevance gate.

- **Scores.** `IndexFlatIP` on normalised vectors returns cosine similarity (higher is better), not a distance. The exact cosine of every candidate is computed (`FaissStore.cosine`), even for BM25-only hits, so the threshold always compares like with like.
- **Fusion.** Default Reciprocal Rank Fusion `sum 1/(k + rank)`, k=60: no score scales to reconcile. Optional `weighted`: `alpha * minmax(cosine) + (1-alpha) * minmax(bm25)`. BM25 raw scores are never added to cosine.
- **BM25.** Own implementation (Okapi, k1=1.5, b=0.75) with stop-words and a small stemmer so cancel/cancelled/cancellation match.
- **Filters.** category, doc id, and status; `historical` documents are excluded unless `INCLUDE_HISTORICAL=true`.
- **Reranker.** Lexical, local, deterministic: `0.5*coverage + 0.3*phrase + 0.2*fused_norm`. Behind a `Reranker` protocol so a cross-encoder can replace it later.
- **Relevance gate.** Sufficient only if best cosine >= `SIMILARITY_THRESHOLD` AND best IDF-weighted query-term coverage >= `MIN_COVERAGE`. Terms absent from the whole corpus carry maximum weight, so out-of-KB questions score low coverage. Failure returns a reason string and the caller abstains.
- **Citations** are built only from stored chunk metadata (`rag/citations.py`).

Known limits (to be measured in Phase 11): thresholds are placeholders; with the stand-in embedder, questions that share vocabulary with the corpus but are not answered by it (e.g. "Tatkal booking timings", "pet dog on a train") can pass the gate. The generator's "say it is unavailable" rule is the second line of defence.

## 9. Phase 6 notes (LLM providers and grounded generation)

**Providers** (`providers/`): one `LLMProvider` interface (`generate`, `stream`, `select_tool`) with Gemini (google-genai) and Groq adapters. SDK errors are mapped to our own: rate limit (429), transient (5xx/timeout/connection), auth, other. `FallbackProvider` applies the retry policy in its docstring: bounded exponential backoff with jitter for transient errors, immediate failover on rate limits when a second provider exists, no retry for auth/bad-request errors, and streams can only fail over before the first token. Only the providers you configure are used (`LLM_PROVIDER`/`LLM_MODEL` plus optional `LLM_FALLBACK_MODEL` for the other provider).

**No default model.** Model ids change and get retired (the Groq docs we checked disagree about the Llama 3.x deprecation date), so `LLM_MODEL` is required and `python -m scripts.list_models` lists the ids your key can actually use.

**Generation** (`rag/context_builder.py`, `rag/generator.py`):
1. Retrieval insufficient -> fixed abstention, **no LLM call**.
2. Otherwise the chunks become sources `[S1]..[Sn]` with title, page/section, status and dates, inside `<retrieved_context>` (declared untrusted; forged markers/closing tags in document text are neutralised). Chunks are added best-first until the token budget is used.
3. The model must cite with `[S#]` and reply `INSUFFICIENT_CONTEXT` if the context is not enough; that sentinel is replaced by the same fixed abstention text (also when it arrives split across stream chunks).
4. Citations returned to the user are built from stored metadata, only for markers that map to a real source. Unknown markers are reported (`invalid_markers`) and removed from non-streamed text; an answer with no valid citation is flagged `uncited`.
5. If all providers fail, the user gets a generic "temporarily unavailable" error (HTTP 503); provider error details stay in the logs.

## 10. Phase 7 notes (conversation memory)

**Storage** (`database/repositories.py`): one `ConversationRepository` interface, an in-memory implementation for tests and a `SupabaseRepository` that calls PostgREST over HTTP with the *user's* JWT (so Row Level Security applies on top of explicit `user_id=eq.` filters). Plain `httpx` was chosen over supabase-py because only six simple calls are needed and the HTTP surface is explicit and testable. A conversation owned by someone else looks exactly like one that does not exist (404), IDs are validated as UUIDs before use in a query, and database error bodies are never returned to clients. The same contract tests run against both implementations; the Supabase one runs against a fake PostgREST that enforces RLS by JWT.

**Database contract for the Phase 9 migration** (the repository already assumes it):
- `conversations(id uuid pk, user_id uuid, title text, created_at, updated_at)`, `messages(id, conversation_id fk on delete cascade, user_id, role in ('user','assistant'), content, created_at, metadata jsonb)`.
- A trigger on `messages` insert sets `conversations.updated_at = now()` so ordering never depends on the app server's clock.
- RLS: `user_id = auth.uid()` for select/insert/update/delete, and message inserts must reference a conversation owned by the same user.

**Budgets** (`memory/token_manager.py`): input = system prompt + question + history (<= 25% of the input budget) + retrieved context (the rest, with a protected minimum). `MAX_OUTPUT_TOKENS` is reserved separately and `MAX_CONTEXT_TOKENS + MAX_OUTPUT_TOKENS <= MODEL_CONTEXT_WINDOW` is validated at startup. History = last `MAX_HISTORY_MESSAGES` messages, then oldest dropped until it fits, old long messages truncated, an unanswered user message dropped, never starting with an assistant message. The full history stays in the database; only the window is sent.

**Follow-ups** (`rag/query_rewriter.py`): a standalone question is left alone (no LLM call). A follow-up ("What if I cancel it just before departure?") is rewritten by the LLM into a standalone search query, accepted only if it is one line, bounded, and adds no new numbers or unsupported content words; otherwise the previous user question is concatenated with the new one. The rewrite is used for retrieval only; the answer is generated from the user's own words plus history. The router also receives the previous turn's intent, so a keyword-free follow-up still counts as railway.

**Turn orchestration** (`services/chat_service.py`): route -> rewrite -> retrieve -> generate -> persist, emitting events (`start`, `token`, `sources`, `done`, `error`) that Phase 8 turns into SSE. The user's message is saved once accepted; the assistant message only after a complete successful generation, so an outage or interrupted stream leaves no partial reply.

## 11. Phase 8 notes (API + streaming)

**Endpoints** (all under `/api`, all require `Authorization: Bearer <jwt>`): `GET/POST /conversations`, `GET/DELETE /conversations/{id}`, `GET /conversations/{id}/messages`, `POST /chat/stream`; `GET /health` stays public. `POST /api/auth/profile` and the optional admin reindex belong with Phase 9 (they need the `profiles` table and role checks).

**Auth seam** (`app/auth.py`): routes depend on `get_current_user`, which asks a `TokenVerifier` held in `app.state`. The default verifier rejects everything (fail closed) until Phase 9 installs the Supabase JWT verifier. Request bodies use `extra="forbid"`, so a client-sent `user_id` is a 422.

**SSE protocol** (`event: <type>` + one-line JSON `data:`): `start{conversation_id,intent}` -> `token{text}`* -> `sources{sources,consulted,abstained}` -> `done{status,message_id}`; or a terminal `error{code,message}` (`provider_unavailable`, `stream_interrupted`, `internal_error`). `: ping` comment lines every 15 s keep proxies from closing idle connections; `X-Accel-Buffering: no` stops proxy buffering.

**Errors before vs after the stream opens:** the first event is pulled before the response is returned, so an unknown/foreign conversation id (404) or a database outage (503) is a real HTTP error. Failures after that point can only be `error` events because the 200 status is already sent. Unexpected exceptions become a generic message; details go only to server logs.

**Disconnects:** if the client leaves, the generator is cancelled and closed; since the assistant message is saved only after a complete answer, nothing partial is stored.

**Lazy loading:** the index, embedder and LLM load on the first API call (in a thread, under a lock) and a missing index gives a 503 telling the operator to run the build script. In production, if Supabase is not configured the API refuses instead of silently using in-memory storage.

## 12. Phase 9 notes (auth, RLS, migrations)

**Database** (`supabase/migrations/20261220000001_init.sql`, applied to the free-tier project in ap-south-1): `profiles`, `conversations`, `messages`, indexes on (user, updated_at) and (conversation, created_at), a `security definer` trigger with a fixed `search_path` that bumps `conversations.updated_at` from the database clock, and RLS on every table. Policies use `(select auth.uid())` so it is evaluated once per statement. A message insert must reference a conversation owned by the same user; messages have no update policy (immutable history); `role` and length limits are CHECK constraints. Only plain Postgres features are used.

**Verified against the real database** (`supabase/tests/rls_check.sql`, rolled back after running): user B sees 0 of A's rows and cannot update, delete or write into A's conversation; spoofed `user_id` inserts are refused; an anonymous visitor sees nothing; deleting a conversation cascades to its messages; the trigger fires. The Supabase security advisor reported no issues.

**JWT verification** (`app/auth_supabase.py`): HS256 tokens are checked only against `SUPABASE_JWT_SECRET`; ES256/RS256/EdDSA only against the project's JWKS (by `kid`); everything else, including `alg: none`, is rejected, so a token cannot choose its own verification method. `exp`, `sub` (UUID), `aud=authenticated` and `iss=<SUPABASE_URL>/auth/v1` are required. The public anon key is a JWT too, but has no `sub` and role `anon`, so it is refused as a user credential. If `SUPABASE_URL` is unset the server fails closed.

**What could not be tested here:** a live login. The build sandbox cannot reach `*.supabase.co`, so the verifier is tested with locally generated HS256/ES256 keys and a fake JWKS client, and RLS was tested by SQL impersonation. The first real sign-in happens after deployment.

## 13. Phase 10 notes (frontend)

**Why Streamlit, and where it is hosted:** Vercel cannot run a Streamlit server (it hosts static assets and short-lived serverless functions, while Streamlit needs a long-running Python process with websockets). Streamlit Community Cloud is free and runs it unchanged, so the UI is hosted there; Vercel is not used. If a Next.js UI is wanted later it only has to speak the same HTTP/SSE API.

**Separation:** `frontend/` imports nothing from `backend/`. `api_client.py` (no Streamlit imports, fully unit-tested) holds the Supabase Auth client (password sign-in/sign-up/refresh with the PUBLIC anon key), an SSE parser and the backend client; `app.py` only renders. It never sees the LLM keys, the service-role key or the retrieval code.

**Behaviour:** sign in / create account (a project that requires email confirmation shows a "confirm your email" message); the access token is refreshed one minute before expiry and a failed refresh or a 401 returns the user to the login page with a notice; the sidebar lists, opens and deletes conversations; answers stream token by token (redraws throttled to ~20/s); sources render as an expander with title, page or section, organisation, verification status, dates and a link when one is known; an error event keeps any partial text and shows the message; the disclaimer is always visible; a missing configuration value produces a readable message instead of a crash. Conversation history is read back from the database, so a reload loses nothing.

**Tested:** 28 tests: SSE parser (CRLF, multi-line data, cut streams, malformed JSON), auth and backend clients against mock transports (error mapping, no internals leaked), the Streamlit UI headlessly with Streamlit's AppTest (login, wrong password, sign-up, history with sources, streaming, error events, expired session, sign-out, delete), and an integration test against the real FastAPI server on a real socket confirming tokens arrive incrementally (not buffered), the full conversation lifecycle, cross-user isolation and forged-token handling. Deliberately breaking citation rendering or session handling makes the tests fail. A real browser was not used.
