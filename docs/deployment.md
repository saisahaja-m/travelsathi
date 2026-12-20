# Deployment (free tiers only)

| Part | Where | Why |
|---|---|---|
| Backend (FastAPI, FAISS, embedding model) | Render, Free web service, Docker | needs a long-running Python process |
| Frontend (Streamlit) | Streamlit Community Cloud | Vercel cannot run a Streamlit server (serverless functions and static files only) |
| Database and auth | Supabase Free | Postgres, Auth, RLS |
| LLM | Gemini or Groq free quota | key held only by the backend |

## Free-tier behaviour you should expect
* **Render Free** gives 512 MB RAM and 0.1 CPU, spins down after 15 minutes without traffic, and takes about a minute to wake up.
  The first message after a quiet period is slow; the Streamlit client waits up to two minutes and says the server may be waking up.
* **Memory is the main risk.** PyTorch plus MiniLM plus FAISS, BM25 and the app is close to 512 MB, and 0.1 CPU makes the model load
  slow. This has **not been measured on Render yet** (the build sandbox has no Docker). After the first deploy, check Render's memory
  graph and logs. If the service is killed for memory, the options are: a lighter ONNX build of the same model (e.g. `fastembed`), or a
  host with more free RAM. Do not guess; look at the graph.
* **Supabase Free** pauses a project after about a week of low activity (restorable from the dashboard) and caps the database at 500 MB.

## 1. Backend on Render
1. Push the repository to GitHub.
2. Render, New, Blueprint (reads `backend/render.yaml`), or New Web Service: Docker, root directory `backend`, instance type **Free**.
3. Environment variables (secrets only in Render, never in git):
   `LLM_MODEL`, `GEMINI_API_KEY` (and optionally `GROQ_API_KEY` + `LLM_FALLBACK_MODEL`), `SUPABASE_ANON_KEY`,
   and `SUPABASE_JWT_SECRET` only if your project uses HS256. `ENVIRONMENT=production` and `SUPABASE_URL` come from `render.yaml`.
4. The Docker build installs CPU-only PyTorch, then runs `python -m scripts.build_index`, which downloads MiniLM and bakes the index
   and model into the image. The first build is slow (several minutes). Nothing is downloaded at runtime.
5. After deploy: open `https://<service>.onrender.com/health` (should say ok), then `/docs`.
   The model loads in the background; until it finishes, API calls return 503 "not available" rather than hanging.

## 2. Frontend on Streamlit Community Cloud
1. share.streamlit.io, New app, pick the repository, branch `main`, main file `frontend/app.py`.
2. Advanced settings, Secrets:
   ```
   BACKEND_URL = "https://<service>.onrender.com"
   SUPABASE_URL = "https://<project>.supabase.co"
   SUPABASE_ANON_KEY = "<anon or publishable key>"
   ```
3. Dependencies come from `frontend/requirements.txt` (kept separate from the backend's).

## 3. After deploying, verify (do not assume)
* `/health` returns ok.
* Sign up and sign in through the UI; ask a question from the documents; confirm a streamed answer with sources.
* Ask something off topic and something railway-related but not in the documents; confirm refusal.
* Sign in as a second user; confirm the first user's conversations are invisible.
* Render: check memory usage and that cold start completes.

## Rotating or removing access
Deleting the Render service, the Streamlit app and the Supabase project removes everything. API keys can be revoked in the Gemini or Groq
console. Nothing in the repository contains a secret; the Supabase project URL and anon key are public by design.
