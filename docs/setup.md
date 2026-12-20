# Local setup

Requirements: Python 3.11 or newer, Git. Internet access to Hugging Face is needed once to download the embedding model.

## 1. Supabase (free plan)
1. Create a project at supabase.com (Free plan). Note the **Project URL** and the **anon / publishable key**
   (Project Settings, API). The anon key is public by design. Never use the `service_role` key in this project.
2. Apply `supabase/migrations/20261220000001_init.sql` (SQL editor, paste, run).
3. Optional check: run `supabase/tests/rls_check.sql`; it ends with an error whose message is the result and rolls back.
4. If the project signs tokens with the legacy shared secret, copy it from Project Settings, JWT Keys into
   `SUPABASE_JWT_SECRET`. If `https://<project>.supabase.co/auth/v1/.well-known/jwks.json` lists keys, no secret is needed.
5. Auth, Providers, Email: if "Confirm email" is on, new users must click the emailed link before signing in
   (the free built-in mailer is rate-limited). Turning it off is convenient for a demo.

## 2. Backend
```
cd backend
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy ..\.env.example ..\.env       # then edit it (macOS/Linux: cp)
```
Fill at least: `GEMINI_API_KEY` (or `GROQ_API_KEY` with `LLM_PROVIDER=groq`), `LLM_MODEL`, `SUPABASE_URL`,
`SUPABASE_ANON_KEY`. There is deliberately **no default `LLM_MODEL`**; list what your key can use with
`python -m scripts.list_models`. Never paste keys into chat or commit `.env`.

```
python -m scripts.build_index          # downloads MiniLM once, builds backend/data/index
python -m scripts.evaluate             # optional: retrieval metrics and gate calibration
uvicorn app.main:app --reload          # http://localhost:8000/docs
```
Without Supabase settings the API runs with an in-memory repository in development only (and still requires a valid token).

## 3. Frontend
```
cd frontend
pip install -r requirements.txt
set BACKEND_URL=http://localhost:8000
set SUPABASE_URL=https://<project>.supabase.co
set SUPABASE_ANON_KEY=<anon key>          (macOS/Linux: export ...)
streamlit run app.py
```
Or copy `frontend/.streamlit/secrets.toml.example` to `secrets.toml`.

## 4. Tests
`cd backend && python -m pytest` and `cd frontend && python -m pytest`.

## Troubleshooting
* `LLM is not configured`: set `LLM_MODEL` and the matching API key.
* `The knowledge index is not available`: run `python -m scripts.build_index`; if you change `EMBEDDING_MODEL`, rebuild.
* `Authentication is not configured`: `SUPABASE_URL` is empty.
* 401 after a long idle: the access token expired; sign in again.
