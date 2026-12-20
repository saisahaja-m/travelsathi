"""Fake Supabase Auth + TravelSathi API for the browser tests in e2e.py.
The static site is served on a different port from the API on purpose, so CORS is exercised for real.
Run:  python tests/fake_server.py   then   python tests/e2e.py   (needs: pip install playwright, and Chrome)."""
import json, time, threading, uuid, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

API_PORT, WEB_PORT = 8765, 8766
STATE = {"convs": {}, "msgs": {}, "calls": []}
CITE = {"doc_id": "d1", "title": "Refund of Tickets Rules", "page": 4, "locator": "Page 4", "organization": "Ministry of Railways",
        "url": "https://example.org/rules.pdf", "status": "uncertain"}

class API(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", f"http://127.0.0.1:{WEB_PORT}")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, apikey")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self._cors()
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")
    def _authed(self):
        if self.headers.get("Authorization") != "Bearer tok":
            self._json(401, {"error": {"code": "unauthenticated", "message": "Missing or malformed Authorization header."}}); return False
        return True
    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.send_header("Content-Length", "0"); self.end_headers()
    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/health": return self._json(200, {"status": "ok"})
        if not self._authed(): return
        if p == "/api/conversations":
            return self._json(200, sorted(STATE["convs"].values(), key=lambda c: c["updated_at"], reverse=True))
        if p.startswith("/api/conversations/") and p.endswith("/messages"):
            cid = p.split("/")[3]
            if cid not in STATE["convs"]: return self._json(404, {"error": {"code": "not_found", "message": "Conversation not found."}})
            return self._json(200, STATE["msgs"].get(cid, []))
        self._json(404, {"error": {"code": "nf", "message": "no"}})
    def do_DELETE(self):
        if not self._authed(): return
        cid = urlparse(self.path).path.split("/")[3]
        STATE["convs"].pop(cid, None); STATE["msgs"].pop(cid, None)
        self.send_response(204); self._cors(); self.send_header("Content-Length", "0"); self.end_headers()
    def do_POST(self):
        u = urlparse(self.path); p = u.path; q = parse_qs(u.query); body = self._body()
        if p == "/auth/v1/token":
            if q.get("grant_type") == ["password"]:
                if body["email"].startswith("bad"):
                    return self._json(400, {"error_code": "invalid_credentials", "msg": "Invalid login credentials"})
                return self._json(200, self._tokens(body["email"]))
            return self._json(200, self._tokens("a@b.com"))
        if p == "/auth/v1/signup":
            if body["email"].startswith("confirm"): return self._json(200, {"user": {"id": "u1"}})
            return self._json(200, self._tokens(body["email"]))
        if not self._authed(): return
        if p == "/api/auth/profile": return self._json(200, {"id": "u1", "display_name": None, "created_at": "now"})
        if p == "/api/chat/stream": return self._chat(body)
        self._json(404, {"error": {"code": "nf", "message": "no"}})
    def _tokens(self, email):
        return {"access_token": "tok", "refresh_token": "ref", "expires_in": 3600, "expires_at": int(time.time()) + 3600,
                "user": {"id": "11111111-1111-1111-1111-111111111111", "email": email}}
    def _sse(self, ev, data):
        self.wfile.write(f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()); self.wfile.flush()
    def _chat(self, body):
        msg = body["message"]; cid = body.get("conversation_id")
        if cid and cid not in STATE["convs"]:
            return self._json(404, {"error": {"code": "not_found", "message": "Conversation not found."}})
        if not cid:
            cid = str(uuid.uuid4()); STATE["convs"][cid] = {"id": cid, "title": msg[:40], "created_at": "t", "updated_at": str(time.time())}
        STATE["convs"][cid]["updated_at"] = str(time.time())
        self.send_response(200); self._cors()
        self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        def chunked(raw):  # emulate chunked framing manually
            pass
        # simple approach: Connection close framing
        self.close_connection = True
        w = self.wfile
        class W:  # chunked writer
            def write(s, b): w.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            def flush(s): w.flush()
        self.wfile = W()
        self._sse("start", {"type": "start", "conversation_id": cid, "intent": "railway"})
        if "xss" in msg:
            text = '<img src=x onerror="window.__pwned=1"> **bold** <script>window.__pwned=1</script>'
        elif "error" in msg:
            text = "Partial answer before failure"
        else:
            text = ("You get a refund depending on how early you cancel [S1].\n\n- **48 hours or more** before departure: a flat deduction applies [S1].\n"
                    "- **Less than 12 hours**: no refund on a confirmed ticket [S2].\n\nCheck the rule text for your class.")
        for i in range(0, len(text), 9):
            self._sse("token", {"type": "token", "text": text[i:i+9]}); time.sleep(0.03 if "slow" not in msg else 0.4)
        if "error" in msg:
            self._sse("error", {"type": "error", "code": "provider_unavailable", "message": "The answer service is busy. Try again in a moment."})
        else:
            self._sse("sources", {"type": "sources", "sources": [CITE], "abstained": False})
            STATE["msgs"].setdefault(cid, []).extend([
                {"id": str(uuid.uuid4()), "role": "user", "content": msg, "created_at": "t", "metadata": {}},
                {"id": str(uuid.uuid4()), "role": "assistant", "content": text, "created_at": "t", "metadata": {"sources": [CITE]}}])
            self._sse("done", {"type": "done", "status": "completed", "conversation_id": cid})
        w.write(b"0\r\n\r\n"); w.flush()

class Web(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        name = urlparse(self.path).path.lstrip("/") or "index.html"
        if name == "config.js":
            data = (f'window.TRAVELSATHI_CONFIG={{BACKEND_URL:"http://127.0.0.1:{API_PORT}",SUPABASE_URL:"http://127.0.0.1:{API_PORT}",SUPABASE_ANON_KEY:"anon"}};').encode()
            ctype = "text/javascript"
        else:
            f = root / name
            if not f.is_file(): self.send_response(404); self.end_headers(); return
            data = f.read_bytes(); ctype = {"html": "text/html", "css": "text/css", "js": "text/javascript"}.get(f.suffix[1:], "text/plain")
        self.send_response(200); self.send_header("Content-Type", ctype + "; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

if __name__ == "__main__":
    for port, h in ((API_PORT, API), (WEB_PORT, Web)):
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", port), h).serve_forever, daemon=True).start()
    print("up", flush=True)
    while True: time.sleep(3600)
