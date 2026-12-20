"""TravelSathi - Streamlit UI. All RAG logic lives in the FastAPI backend; this file only renders.

Config (environment variables or Streamlit secrets):  BACKEND_URL, SUPABASE_URL, SUPABASE_ANON_KEY
Only the PUBLIC anon key belongs here. Never put the service-role key in the frontend.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # works however Streamlit is launched
import api_client as api  # noqa: E402

DISCLAIMER = ("TravelSathi answers from a small set of Indian Railways documents. It can be wrong or out of date. "
              "Check official sources (IRCTC / indianrailways.gov.in) before acting on an answer.")
STATUS_LABEL = {"current_verified": "verified current", "historical": "historical", "uncertain": "status unverified"}
EXAMPLES = ["What is the refund for a cancelled confirmed ticket?", "What are the rules for TDR filing?",
            "What is the free luggage allowance?"]


def cfg(name: str) -> str:
    v = os.environ.get(name, "")
    if not v:
        try:
            v = str(st.secrets.get(name, ""))
        except Exception:  # no secrets file
            v = ""
    return v.strip()


def settings() -> tuple[str, str, str]:
    return cfg("BACKEND_URL"), cfg("SUPABASE_URL"), cfg("SUPABASE_ANON_KEY")


# ------------------------------------------------------------------ session handling
def logout() -> None:
    for k in ("session", "conversation_id", "pending", "profile_done"):
        st.session_state.pop(k, None)


def current_session(auth: "api.SupabaseAuth") -> "api.Session | None":
    s: api.Session | None = st.session_state.get("session")
    if s and s.needs_refresh():
        try:
            s = auth.refresh(s.refresh_token)
            st.session_state["session"] = s
        except api.SessionExpired:
            logout()
            st.session_state["notice"] = "Your session expired. Please sign in again."
            return None
    return s


def login_view(auth: "api.SupabaseAuth") -> None:
    st.title("TravelSathi")
    st.caption("Ask about Indian Railways rules: refunds, TDR, luggage and passenger rights.")
    if note := st.session_state.pop("notice", None):
        st.warning(note)
    tab_in, tab_up = st.tabs(["Sign in", "Create account"])
    with tab_in:
        with st.form("signin"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in"):
                try:
                    st.session_state["session"] = auth.sign_in(email.strip(), password)
                    st.rerun()
                except api.AuthError as exc:
                    st.error(str(exc))
    with tab_up:
        with st.form("signup"):
            email = st.text_input("Email", key="su_email")
            password = st.text_input("Password (min 6 characters)", type="password", key="su_pw")
            if st.form_submit_button("Create account"):
                try:
                    s = auth.sign_up(email.strip(), password)
                except api.AuthError as exc:
                    st.error(str(exc))
                else:
                    if s:
                        st.session_state["session"] = s
                        st.rerun()
                    else:
                        st.success("Account created. Check your email to confirm it, then sign in.")
    st.caption(DISCLAIMER)


# ------------------------------------------------------------------ chat rendering
def render_sources(sources: list[dict], abstained: bool = False) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            where = s.get("locator") or (f"Page {s['page']}" if s.get("page") else "")
            line = f"**[S{i}] {s.get('title', 'Document')}**, {where}"
            meta = [s.get("organization"), STATUS_LABEL.get(s.get("status", ""), s.get("status"))]
            line += "  \n" + " | ".join(m for m in meta if m)
            dates = ", ".join(f"{label}: {s[k]}" for k, label in (("publication_date", "published"),
                                                                  ("effective_date", "effective")) if s.get(k) and s[k] != "not provided")
            if dates:
                line += "  \n" + dates
            if s.get("url") and s["url"] != "not provided":
                line += f"  \n[Open source]({s['url']})"
            st.markdown(line)


def render_history(messages: list[dict]) -> None:
    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources((m.get("metadata") or {}).get("sources") or [])


def stream_answer(backend: "api.BackendClient", text: str) -> bool:
    """Render one streamed turn. Returns True if it completed without an error event."""
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        box, acc, sources, failed = st.empty(), "", [], False
        last = 0.0
        box.markdown("Searching the documents...")
        for event, data in backend.stream_chat(text, st.session_state.get("conversation_id")):
            if event == "start":
                st.session_state["conversation_id"] = data["conversation_id"]
            elif event == "token":
                acc += data["text"]
                if time.monotonic() - last > 0.05:  # throttle redraws
                    box.markdown(acc + " ▌")
                    last = time.monotonic()
            elif event == "sources":
                sources = data.get("sources", [])
            elif event == "error":
                failed = True
                if acc:
                    box.markdown(acc)
                else:
                    box.empty()
                st.error(data.get("message", "Something went wrong."))
        if not failed:
            box.markdown(acc)
            render_sources(sources)
    return not failed


def chat_view(auth: "api.SupabaseAuth", session: "api.Session", backend_url: str) -> None:
    backend = api.BackendClient(backend_url, session.access_token)
    try:
        if not st.session_state.get("profile_done"):
            backend.ensure_profile()
            st.session_state["profile_done"] = True
        convs = backend.list_conversations()
    except api.SessionExpired:
        logout()
        st.session_state["notice"] = "Your session expired. Please sign in again."
        st.rerun()
        return
    except api.BackendError as exc:
        st.error(exc.message)
        return

    with st.sidebar:
        st.markdown(f"Signed in as **{session.email}**")
        if st.button("New chat", use_container_width=True):
            st.session_state.pop("conversation_id", None)
            st.rerun()
        st.divider()
        for c in convs:
            col1, col2 = st.columns([5, 1])
            if col1.button(c["title"][:40], key=f"open_{c['id']}", use_container_width=True):
                st.session_state["conversation_id"] = c["id"]
                st.rerun()
            if col2.button("✕", key=f"del_{c['id']}", help="Delete this conversation"):
                try:
                    backend.delete_conversation(c["id"])
                except api.BackendError as exc:
                    st.error(exc.message)
                if st.session_state.get("conversation_id") == c["id"]:
                    st.session_state.pop("conversation_id", None)
                st.rerun()
        st.divider()
        if st.button("Sign out", use_container_width=True):
            logout()
            st.rerun()
        st.caption(DISCLAIMER)

    st.title("TravelSathi")
    cid = st.session_state.get("conversation_id")
    if cid:
        try:
            render_history(backend.messages(cid))
        except api.BackendError as exc:
            st.session_state.pop("conversation_id", None)
            st.error(exc.message)
    else:
        st.info("Ask a question about Indian Railways rules. For example:\n\n" + "\n".join(f"- {e}" for e in EXAMPLES))

    prompt = st.chat_input("Ask about refunds, TDR, luggage...", max_chars=4000)
    if prompt:
        was_new = not st.session_state.get("conversation_id")
        try:
            ok = stream_answer(backend, prompt)
        except api.SessionExpired:
            logout()
            st.session_state["notice"] = "Your session expired. Please sign in again."
            st.rerun()
        except api.BackendError as exc:
            st.error(exc.message)
        else:
            if ok and was_new:
                st.rerun()  # refresh the sidebar so the new conversation (and its title) appears


def main() -> None:
    st.set_page_config(page_title="TravelSathi", page_icon="🚆", layout="centered")
    backend_url, supa_url, anon = settings()
    missing = [n for n, v in (("BACKEND_URL", backend_url), ("SUPABASE_URL", supa_url), ("SUPABASE_ANON_KEY", anon)) if not v]
    if missing:
        st.error("This app is not configured. Missing: " + ", ".join(missing))
        return
    auth = api.SupabaseAuth(supa_url, anon)
    session = current_session(auth)
    if session is None:
        login_view(auth)
    else:
        chat_view(auth, session, backend_url)


main()
