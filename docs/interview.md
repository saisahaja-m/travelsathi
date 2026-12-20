# Interview preparation

## 30-second pitch
"TravelSathi answers questions about Indian Railways refund, cancellation and passenger rules, and only from a small set of official
documents. Every answer cites the document and page, and if the documents don't contain the answer it says so instead of guessing.
It's a RAG system: FastAPI backend, FAISS plus BM25 hybrid retrieval, Gemini or Groq for generation, Supabase for login and per-user
history with row-level security, and a Streamlit front end. Everything runs on free tiers, and I built a labelled evaluation set so I could
measure retrieval and tune the refusal threshold instead of guessing."

## Questions you should expect, with true answers

**Why RAG and not just an LLM?** Rules change and an LLM will confidently invent charges and time limits. RAG ties every claim to a
retrievable source, lets me show citations, and lets the system refuse.

**Walk me through one request.** Token verified (user id comes from the JWT) -> input checks -> router decides greeting / railway question /
live-data request / off-topic (LLM function calling over a closed list of four tools, with keyword fallback) -> follow-up rewritten to a
standalone question using history -> retrieval (query normalised, vector search and BM25, fused with reciprocal-rank fusion, near-duplicates
removed, lexically reranked) -> relevance gate -> if weak, a fixed refusal and **no LLM call**; else the model gets numbered sources and must cite
`[S#]` or reply `INSUFFICIENT_CONTEXT` -> citations are built from stored metadata for markers that really exist -> streamed over SSE -> saved only after
a complete answer.

**Why hybrid retrieval?** Embeddings match meaning ("train got cancelled" ~ "cancellation of train") but blur exact terms and numbers; BM25 matches
exact words ("TDR", "forty eight hours") but misses paraphrase. RRF combines ranks, so I don't have to normalise two incomparable score scales.
On my 42 questions hybrid was marginally best on MRR, but the dataset is too small to separate the modes with confidence, and I say so.

**Why FAISS `IndexFlatIP` and not an approximate index?** 507 chunks: exact search takes microseconds, approximation would only add recall risk.
Vectors are L2-normalised so inner product equals cosine. I'd move to HNSW or IVF at roughly 10^5 to 10^6 chunks.

**Chunking?** Sentence-aware, 800 characters with 120 overlap, per page so a citation can point to a real page. Qualifier sentences ("Provided that...",
"However...") are glued to the previous sentence, because splitting a rule from its exception produces wrong answers.

**How do you stop hallucination?** Four layers: (1) a relevance gate that skips the LLM when evidence is weak; (2) a prompt that allows only the supplied
sources and requires citations or a fixed refusal token; (3) citations shown to users come from stored chunk metadata, never from model text, and invalid
markers are reported (and removed from non-streamed text); (4) evaluation that measures false answers on questions I proved are not in the documents. None of this makes it impossible,
and I measure rather than claim it.

**Prompt injection?** Retrieved text and user text are wrapped in delimited, explicitly untrusted blocks; forged `[S#]` markers and closing tags in
documents are neutralised; the router's output is an enum choice that selects a hard-coded handler, so a model can never put text in front of the user or
change the search query; tests cover these.

**How is user data isolated?** Two layers. The backend filters by the user id from the verified JWT on every query (and returns 404, not 403, for other
users' ids so existence doesn't leak). Independently, Postgres RLS enforces `user_id = auth.uid()`, because the repository calls Supabase with the *user's*
token, never the service-role key. I tested the RLS directly in the database by impersonating two users and an anonymous visitor.

**JWT verification?** Signature, expiry, audience `authenticated`, issuer, and a UUID subject are required. The algorithm decides the key source (HS256 only with the
configured secret, ES256/RS256 only with the project's JWKS), so a token cannot choose its own verification; `alg: none` and the public anon key are rejected.
I tested forged, expired, wrong-audience and algorithm-confusion tokens.

**Why Streamlit, and why not Vercel?** Streamlit needs a long-running Python server with websockets; Vercel hosts static files and short serverless functions.
Streamlit Community Cloud is free and runs it unchanged. The frontend has no RAG logic, so replacing it with Next.js later only means speaking the same HTTP/SSE API.

**Why SSE and not WebSockets?** One-directional token stream over plain HTTP, simple auth header, works through proxies, automatic framing. I disabled proxy
buffering and send keep-alive pings; errors before the stream opens are real HTTP errors.

**What happens if Gemini is down or rate-limited?** Bounded exponential backoff with jitter for transient errors; a 429 fails over immediately to the other
configured provider; auth and bad-request errors are never retried; a stream can fail over only before the first token (after that I can't splice two models'
text), and then the user gets an explicit error and nothing partial is saved.

**How did you evaluate?** 52 questions (42 answerable, 10 not), with labels that are machine-checked against the index: relevant chunks are defined by an evidence
pattern, and "unanswerable" questions carry a pattern that must match nothing. Metrics: P@k, R@k, hit@k, MRR, plus gate pass/abstention rates. The gate is evaluated
offline so threshold sweeps are free.

**What did the evaluation tell you?** Using the stand-in embedder: the right document was in the top 5 for 98 to 100% of questions, the right chunk for 76 to 81%; the
shipped threshold refused every unanswerable question but also blocked half the answerable ones; the sweep found a better setting for that embedder. The misses
were mostly "48 hours" versus "forty eight hours", paraphrase, and very short queries. These numbers are not for MiniLM, which I could not download in my build environment.

## Weaknesses to volunteer (it shows judgment)
* Retrieval metrics were measured with a stand-in embedder; the real MiniLM numbers and threshold are still to be measured.
* Answer-level quality with a live LLM is unmeasured; citation presence is checked automatically but sentence-level faithfulness needs human review.
* 52 self-written questions, no confidence intervals; real users will phrase things differently.
* A word-overlap gate cannot tell "mentions Vande Bharat" from "states its speed"; the model's refusal is the second line of defence.
* Documents are marked `uncertain` and have no recorded URLs; scanned pages were OCR'd, so clause numbers are unreliable and citations are page-level.
* Free tiers: cold starts of about a minute, and the 512 MB memory fit on Render is unproven until measured.
* Rules change: the knowledge base is a snapshot with no automatic update process.

## What I would do next
Measure with MiniLM and calibrate the threshold; test number-word normalisation; add a cross-encoder reranker if latency allows; collect real questions
for the dataset; human-review a sample of generated answers; add per-user rate limiting; a re-ingestion pipeline with document versioning.
