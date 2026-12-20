# Web frontend (`web/`)

A static site: `index.html`, `styles.css`, `app.js` and `config.js`. No framework and no build step. It replaces the
Streamlit app as the main UI; `frontend/` (Streamlit) still works and talks to the same backend.

## What it does
- Signs the user in with Supabase Auth over HTTPS, using only the public **anon** key.
- Calls the FastAPI backend with the user's access token. All retrieval, generation and memory stay in the backend.
- Streams answers over SSE with `fetch` and a stream reader, and shows each answer's sources as small source cards.
- Refreshes the access token a minute before it expires. A rejected token returns the user to sign-in.

## Safety choices (worth explaining in an interview)
- Everything from the server is **HTML-escaped before display**. Only bold, bullets and paragraphs are re-created
  afterwards by a small renderer, so a model answer cannot inject markup or script. A browser test checks this.
- `[S1]`-style markers are removed from the text. The sources list below each answer comes from the backend's stored
  citation metadata, never from text the model wrote.
- No secrets live here. `config.js` holds the backend URL, the Supabase URL and the public anon key.

## Configure
Edit `config.js` (three values). The backend must allow the site's origin:
set `CORS_ORIGINS` on the backend to the site's address (comma-separated for several).

## Test
```
pip install playwright && playwright install chromium     # once
python tests/fake_server.py &                              # fake Supabase Auth + API, on a different port
python tests/e2e.py                                        # 39 checks, screenshots in tests/shots/
```
The fake API runs on another port from the site, so CORS and the `Authorization` header are exercised for real.
Set `CHROME_PATH` to use an installed Chrome instead of Playwright's Chromium.
The checks cover sign-in errors, sign-up needing confirmation, streaming, bullets and bold, sources, a mid-stream error,
HTML escaping, history reload, delete, token refresh, sign-out, the online/offline status pill and the mobile layout (slide-over sidebar).

## Deploy (Render static site, free)
Root directory `web`, publish directory `.`, no build command.

## Design
Navy sidebar and rose accents, Playfair Display for headings and Inter for text, with an illustrated train banner.
There is no "Continue with Google" button because Google sign-in is not enabled in this Supabase project.
