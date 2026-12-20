/* TravelSathi web client.
 * No RAG logic lives here. It signs the user in with Supabase Auth (public anon key only), then calls the
 * FastAPI backend with the user's access token. All text from the server is escaped before it is shown. */
(function () {
  "use strict";

  var CFG = window.TRAVELSATHI_CONFIG || {};
  var BACKEND = (CFG.BACKEND_URL || "").replace(/\/+$/, "");
  var SUPA = (CFG.SUPABASE_URL || "").replace(/\/+$/, "");
  var ANON = CFG.SUPABASE_ANON_KEY || "";
  var STORE_KEY = "travelsathi.session";
  var REFRESH_MARGIN_S = 60;

  var $ = function (id) { return document.getElementById(id); };
  var state = { session: null, convs: [], currentId: null, streaming: false, mode: "signin", profileDone: false };

  // ------------------------------------------------------------------ small helpers
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function nowS() { return Date.now() / 1000; }
  function saveSession(s) { try { s ? localStorage.setItem(STORE_KEY, JSON.stringify(s)) : localStorage.removeItem(STORE_KEY); } catch (e) { /* storage blocked */ } }
  function loadSession() { try { return JSON.parse(localStorage.getItem(STORE_KEY) || "null"); } catch (e) { return null; } }
  function show(el, on) { el.hidden = !on; }
  function setNotice(el, msg, kind) {
    el.textContent = msg || "";
    el.classList.toggle("info", kind === "info");
    show(el, !!msg);
  }

  // ------------------------------------------------------------------ Supabase Auth
  function authMessage(status, body) {
    var text = String((body && (body.error_description || body.msg || body.message)) || "").toLowerCase();
    var code = String((body && body.error_code) || "");
    if (text.indexOf("email not confirmed") >= 0 || code === "email_not_confirmed") return "Confirm your email first (check your inbox), then sign in.";
    if (text.indexOf("invalid login") >= 0 || code === "invalid_credentials") return "Invalid email or password.";
    if ((text.indexOf("already") >= 0 && text.indexOf("registered") >= 0) || code === "user_already_exists") return "This email is already registered. Sign in instead.";
    if (status === 429 || code.indexOf("rate_limit") >= 0) return "Too many attempts. Wait a few minutes and try again.";
    if (status === 422 || text.indexOf("password") >= 0) return "Use a valid email and a password of at least 6 characters.";
    return "Sign-in failed. Try again.";
  }

  async function authCall(path, body, query) {
    var url = SUPA + "/auth/v1/" + path + (query ? "?" + query : "");
    var res;
    try {
      res = await fetch(url, { method: "POST", headers: { apikey: ANON, "Content-Type": "application/json" }, body: JSON.stringify(body) });
    } catch (e) {
      throw new Error("Could not reach the sign-in service. Check your connection and try again.");
    }
    var data = {};
    try { data = await res.json(); } catch (e) { /* empty body */ }
    if (!res.ok) throw new Error(authMessage(res.status, data));
    return data;
  }

  function toSession(d) {
    var user = d.user || {};
    return {
      access_token: d.access_token,
      refresh_token: d.refresh_token,
      expires_at: Number(d.expires_at) || nowS() + Number(d.expires_in || 3600),
      user_id: user.id || "",
      email: user.email || "",
    };
  }

  async function ensureFreshToken() {
    var s = state.session;
    if (!s) throw new SessionExpired();
    if (nowS() < s.expires_at - REFRESH_MARGIN_S) return s.access_token;
    try {
      var d = await authCall("token", { refresh_token: s.refresh_token }, "grant_type=refresh_token");
      var ns = toSession(d);
      if (!ns.email) ns.email = s.email;
      state.session = ns;
      saveSession(ns);
      return ns.access_token;
    } catch (e) {
      throw new SessionExpired();
    }
  }

  function SessionExpired() { this.name = "SessionExpired"; this.message = "Your session expired. Sign in again."; }
  SessionExpired.prototype = Object.create(Error.prototype);

  // ------------------------------------------------------------------ backend calls
  async function backendError(res) {
    if (res.status === 401) return new SessionExpired();
    var msg = "The server returned an error (" + res.status + ").";
    try { var j = await res.json(); if (j && j.error && j.error.message) msg = j.error.message; } catch (e) { /* not json */ }
    var err = new Error(msg);
    err.status = res.status;
    return err;
  }

  async function api(method, path, body) {
    var token = await ensureFreshToken();
    var res;
    try {
      res = await fetch(BACKEND + path, {
        method: method,
        headers: Object.assign({ Authorization: "Bearer " + token }, body ? { "Content-Type": "application/json" } : {}),
        body: body ? JSON.stringify(body) : undefined,
      });
    } catch (e) {
      throw new Error("Could not reach the server. It may be waking up. Try again in a minute.");
    }
    if (!res.ok) throw await backendError(res);
    return res.status === 204 ? null : res.json();
  }

  // ------------------------------------------------------------------ SSE
  function parseSSEBlock(block) {
    var event = "message", data = [];
    block.split("\n").forEach(function (raw) {
      var line = raw.replace(/\r$/, "");
      if (!line || line.charAt(0) === ":") return;
      if (line.indexOf("event:") === 0) event = line.slice(6).trim();
      else if (line.indexOf("data:") === 0) data.push(line.slice(5).replace(/^ /, ""));
    });
    if (!data.length) return null;
    try { return { event: event, data: JSON.parse(data.join("\n")) }; } catch (e) { return null; }
  }

  async function streamChat(message, conversationId, onEvent) {
    var token = await ensureFreshToken();
    var body = { message: message };
    if (conversationId) body.conversation_id = conversationId;
    var res;
    try {
      res = await fetch(BACKEND + "/api/chat/stream", {
        method: "POST",
        headers: { Authorization: "Bearer " + token, "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (e) {
      throw new Error("Could not reach the server. It may be waking up. Try again in a minute.");
    }
    if (!res.ok) throw await backendError(res);
    var reader = res.body.getReader();
    var decoder = new TextDecoder();
    var buf = "";
    for (;;) {
      var chunk = await reader.read();
      if (chunk.done) break;
      buf += decoder.decode(chunk.value, { stream: true }).replace(/\r\n/g, "\n");
      var cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        var ev = parseSSEBlock(buf.slice(0, cut));
        buf = buf.slice(cut + 2);
        if (ev) onEvent(ev.event, ev.data);
      }
    }
    var tail = parseSSEBlock(buf);
    if (tail) onEvent(tail.event, tail.data);
  }

  // ------------------------------------------------------------------ rendering of answers
  // Escape first, then apply a tiny, safe markdown subset (bold, bullet and numbered lists, paragraphs).
  // [S1]-style markers are removed: sources are listed under the answer instead.
  function renderAnswer(text) {
    var clean = String(text).replace(/\s*\[S\d+(?:\s*[,;]\s*S?\d+)*\]/g, "");
    var lines = esc(clean).split("\n");
    var html = "", list = null, para = [];
    function inline(s) { return s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>"); }
    function flushPara() { if (para.length) { html += "<p>" + inline(para.join(" ")) + "</p>"; para = []; } }
    function closeList() { if (list) { html += "</" + list + ">"; list = null; } }
    lines.forEach(function (line) {
      var bullet = /^\s*[-*\u2022]\s+(.*)$/.exec(line);
      var num = /^\s*\d+[.)]\s+(.*)$/.exec(line);
      if (bullet || num) {
        flushPara();
        var kind = bullet ? "ul" : "ol";
        if (list !== kind) { closeList(); html += "<" + kind + ">"; list = kind; }
        html += "<li>" + inline((bullet || num)[1]) + "</li>";
      } else if (!line.trim()) {
        flushPara(); closeList();
      } else {
        closeList(); para.push(line.trim());
      }
    });
    flushPara(); closeList();
    return html;
  }

  var STATUS = {
    current_verified: { label: "Verified as current", cls: "ok" },
    historical: { label: "Historical document", cls: "unsure" },
    uncertain: { label: "Status not verified", cls: "unsure" },
  };

  function sourcesHTML(sources) {
    if (!sources || !sources.length) return "";
    var items = sources.map(function (s) {
      var st = STATUS[s.status] || STATUS.uncertain;
      var where = [s.locator, s.organization].filter(Boolean).join(", ");
      var link = s.url && /^https?:\/\//i.test(s.url) ? '<div class="stub-link"><a href="' + esc(s.url) + '" target="_blank" rel="noopener noreferrer">Open document</a></div>' : "";
      return '<li class="stub stub--' + st.cls + '"><div class="stub-body"><div class="stub-title">' + esc(s.title || "Document") + "</div>" +
        '<div class="stub-where">' + esc(where) + "</div>" +
        '<div class="stub-status ' + st.cls + '">' + st.label + "</div>" + link + "</div></li>";
    }).join("");
    return '<section class="sources" aria-label="Sources"><h3><svg class="i" aria-hidden="true"><use href="#i-file"/></svg>Sources</h3><ul>' + items + "</ul></section>";
  }

  // ------------------------------------------------------------------ thread UI
  var thread = $("thread");

  function clearThread() {
    Array.prototype.slice.call(thread.querySelectorAll(".turn")).forEach(function (n) { n.remove(); });
  }
  function scrollDown() { thread.scrollTop = thread.scrollHeight; }

  function fmtTime(v) {
    var d = v ? new Date(v) : new Date();
    if (isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }

  function addTurn(question, when) {
    show($("empty"), false);
    var turn = document.createElement("article");
    turn.className = "turn";
    turn.innerHTML =
      '<div class="msg msg--user"><div class="bubble turn-q"></div>' +
      '<span class="avatar avatar--user" aria-hidden="true"><svg class="i"><use href="#i-user"/></svg></span></div>' +
      '<div class="time user-time"></div>' +
      '<div class="msg msg--bot"><span class="avatar avatar--bot" aria-hidden="true"><svg class="logo-in"><use href="#logo"/></svg></span>' +
      '<div class="bubble"><div class="turn-a"></div><div class="time bot-time"></div></div></div>';
    turn.querySelector(".turn-q").textContent = question;
    turn.querySelector(".user-time").textContent = fmtTime(when);
    thread.appendChild(turn);
    scrollDown();
    return { turn: turn, answer: turn.querySelector(".turn-a"), bubble: turn.querySelector(".msg--bot .bubble"), botTime: turn.querySelector(".bot-time") };
  }

  function addStoredTurns(messages) {
    var pendingQ = null;
    messages.forEach(function (m) {
      if (m.role === "user") { pendingQ = addTurn(m.content, m.created_at); }
      else if (m.role === "assistant") {
        if (!pendingQ) pendingQ = addTurn("", m.created_at);
        pendingQ.answer.innerHTML = renderAnswer(m.content) + sourcesHTML((m.metadata || {}).sources);
        pendingQ.botTime.textContent = fmtTime(m.created_at);
        pendingQ = null;
      }
    });
    scrollDown();
  }

  // ------------------------------------------------------------------ conversations
  function renderConvs() {
    var list = $("conv-list");
    list.innerHTML = "";
    state.convs.forEach(function (c) {
      var li = document.createElement("li");
      if (c.id === state.currentId) li.setAttribute("aria-current", "true");
      var open = document.createElement("button");
      open.type = "button"; open.className = "conv-open";
      open.innerHTML = '<svg class="i" aria-hidden="true"><use href="#i-chat"/></svg><span></span>';
      open.querySelector("span").textContent = c.title || "New chat";
      open.title = c.title || "New chat";
      open.addEventListener("click", function () { openConversation(c.id); closeMenu(); });
      var del = document.createElement("button");
      del.type = "button"; del.className = "conv-del"; del.innerHTML = '<svg class="i" aria-hidden="true"><use href="#i-trash"/></svg>';
      del.setAttribute("aria-label", "Delete conversation: " + (c.title || "New chat"));
      del.addEventListener("click", function () { removeConversation(c); });
      li.appendChild(open); li.appendChild(del); list.appendChild(li);
    });
    show($("conv-empty"), state.convs.length === 0);
  }

  async function refreshConvs() {
    state.convs = await api("GET", "/api/conversations");
    renderConvs();
  }

  async function openConversation(id) {
    if (state.streaming) return;
    state.currentId = id;
    clearThread(); setNotice($("chat-banner"), "");
    renderConvs();
    try {
      addStoredTurns(await api("GET", "/api/conversations/" + encodeURIComponent(id) + "/messages"));
    } catch (e) { handleError(e); }
  }

  function newChat() {
    if (state.streaming) return;
    state.currentId = null;
    clearThread(); show($("empty"), true); setNotice($("chat-banner"), "");
    renderConvs();
    $("question").focus();
  }

  async function removeConversation(c) {
    if (state.streaming) return;
    if (!window.confirm('Delete "' + (c.title || "this conversation") + '"? This cannot be undone.')) return;
    try {
      await api("DELETE", "/api/conversations/" + encodeURIComponent(c.id));
      if (state.currentId === c.id) newChat();
      await refreshConvs();
    } catch (e) { handleError(e); }
  }

  // ------------------------------------------------------------------ asking
  function handleError(e) {
    if (e && e.name === "SessionExpired") { signOut("Your session expired. Sign in again."); return; }
    setNotice($("chat-banner"), (e && e.message) || "Something went wrong. Try again.");
  }

  async function ask(text) {
    text = text.trim();
    if (!text || state.streaming) return;
    state.streaming = true;
    $("send").disabled = true;
    setNotice($("chat-banner"), "");
    var t = addTurn(text);
    t.answer.innerHTML = '<p class="waiting">Searching the documents...</p>';
    var wake = setTimeout(function () {
      if (t.answer.querySelector(".waiting")) t.answer.querySelector(".waiting").textContent = "Waking the server. The first question can take up to a minute...";
    }, 6000);
    var acc = "", sources = [], failed = false, newId = null, pending = false;

    function paint() {
      pending = false;
      t.answer.innerHTML = '<div class="caret">' + renderAnswer(acc) + "</div>";
      scrollDown();
    }
    try {
      await streamChat(text, state.currentId, function (event, data) {
        if (event === "start") { newId = data.conversation_id; }
        else if (event === "token") {
          acc += data.text;
          if (!pending) { pending = true; requestAnimationFrame(paint); }
        } else if (event === "sources") { sources = data.sources || []; }
        else if (event === "error") {
          failed = true;
          var p = document.createElement("p");
          p.className = "turn-err"; p.setAttribute("role", "alert"); p.textContent = data.message || "Something went wrong. Try again.";
          t.bubble.insertBefore(p, t.botTime);
        }
      });
      if (!failed && !acc) { failed = true; setNotice($("chat-banner"), "The server sent no answer. Try again."); }
    } catch (e) {
      failed = true;
      t.turn.remove();
      if (!state.currentId) show($("empty"), true);
      handleError(e);
    } finally {
      clearTimeout(wake);
    }
    if (!t.turn.isConnected) { state.streaming = false; $("send").disabled = false; return; }
    t.answer.innerHTML = acc ? renderAnswer(acc) + (failed ? "" : sourcesHTML(sources)) : "";
    t.botTime.textContent = fmtTime();
    if (newId) state.currentId = newId;
    state.streaming = false;
    $("send").disabled = false;
    try { await refreshConvs(); } catch (e) { /* list refresh is best effort */ }
    scrollDown();
    $("question").focus();
  }

  // ------------------------------------------------------------------ backend status
  // Reflects the real /health check. The free server sleeps when idle, so "Waking up" is shown after 4 seconds.
  async function checkStatus() {
    var el = $("status"), txt = $("status-text");
    function set(st, label) { el.setAttribute("data-state", st); txt.textContent = label; }
    set("checking", "Checking");
    var wake = setTimeout(function () { set("waking", "Waking up"); }, 4000);
    var ctl = new AbortController(), kill = setTimeout(function () { ctl.abort(); }, 90000);
    try {
      var res = await fetch(BACKEND + "/health", { signal: ctl.signal });
      set(res.ok ? "online" : "offline", res.ok ? "Online" : "Offline");
    } catch (e) { set("offline", "Offline"); }
    clearTimeout(wake); clearTimeout(kill);
  }

  // ------------------------------------------------------------------ session views
  function showAuth(notice) {
    show($("chat-view"), false); show($("auth-view"), true);
    setNotice($("auth-notice"), notice || "", notice ? "info" : "");
    $("email").focus();
  }

  async function showChat() {
    show($("auth-view"), false); show($("chat-view"), true);
    var email = state.session.email || "";
    var nm = email.split("@")[0].replace(/[._-]+/g, " ").trim() || "Traveller";
    nm = nm.charAt(0).toUpperCase() + nm.slice(1);
    $("who").textContent = email; $("me-name").textContent = nm; $("me-avatar").textContent = nm.charAt(0).toUpperCase();
    checkStatus();
    clearThread(); show($("empty"), true); state.currentId = null;
    try {
      if (!state.profileDone) { await api("POST", "/api/auth/profile", {}); state.profileDone = true; }
      await refreshConvs();
    } catch (e) { handleError(e); }
    $("question").focus();
  }

  function signOut(notice) {
    state.session = null; state.convs = []; state.currentId = null; state.profileDone = false; state.streaming = false;
    saveSession(null);
    $("password").value = ""; $("password").type = "password";
    setMode("signin");
    showAuth(typeof notice === "string" ? notice : "");
  }

  function setMode(mode) {
    state.mode = mode;
    var up = mode === "signup";
    $("auth-title").textContent = up ? "Create your account" : "Welcome back!";
    $("auth-sub").textContent = up ? "Start your journey with TravelSathi" : "Sign in to continue your journey";
    $("auth-submit-label").textContent = up ? "Create account" : "Sign in";
    $("switch-text").textContent = up ? "Already have an account?" : "Don't have an account?";
    $("switch-mode").textContent = up ? "Sign in" : "Sign up";
    $("password").autocomplete = up ? "new-password" : "current-password";
    show($("password-hint"), up);
    setNotice($("auth-notice"), "");
  }

  async function submitAuth(ev) {
    ev.preventDefault();
    var email = $("email").value.trim(), password = $("password").value;
    if (!email || !password) { setNotice($("auth-notice"), "Enter your email and password."); return; }
    var btn = $("auth-submit"), lab = $("auth-submit-label"), label = lab.textContent;
    btn.disabled = true; lab.textContent = "Please wait...";
    setNotice($("auth-notice"), "");
    try {
      var d;
      if (state.mode === "signup") {
        d = await authCall("signup", { email: email, password: password });
        if (!d.access_token) {
          setNotice($("auth-notice"), "Account created. Confirm your email, then sign in.", "info");
          setMode("signin"); setNotice($("auth-notice"), "Account created. Confirm your email, then sign in.", "info");
          return;
        }
      } else {
        d = await authCall("token", { email: email, password: password }, "grant_type=password");
      }
      state.session = toSession(d);
      if (!state.session.email) state.session.email = email;
      saveSession(state.session);
      $("password").value = "";
      await showChat();
    } catch (e) {
      setNotice($("auth-notice"), e.message);
    } finally {
      btn.disabled = false; lab.textContent = lab.textContent === "Please wait..." ? label : lab.textContent;
    }
  }

  // ------------------------------------------------------------------ mobile menu
  function openMenu() { $("sidebar").classList.add("open"); show($("scrim"), true); $("menu-btn").setAttribute("aria-expanded", "true"); }
  function closeMenu() { $("sidebar").classList.remove("open"); show($("scrim"), false); $("menu-btn").setAttribute("aria-expanded", "false"); }

  // ------------------------------------------------------------------ wiring
  function autosize() {
    var q = $("question");
    q.style.height = "auto";
    q.style.height = Math.min(q.scrollHeight, 144) + "px";
  }

  function init() {
    if (!BACKEND || !SUPA || !ANON) { show($("config-error"), true); return; }
    $("switch-mode").addEventListener("click", function () { setMode(state.mode === "signin" ? "signup" : "signin"); });
    $("toggle-pw").addEventListener("click", function () {
      var pw = $("password"), reveal = pw.type === "password";
      pw.type = reveal ? "text" : "password";
      this.setAttribute("aria-pressed", String(reveal));
      this.setAttribute("aria-label", reveal ? "Hide password" : "Show password");
      this.querySelector("use").setAttribute("href", reveal ? "#i-eye-off" : "#i-eye");
    });
    $("auth-form").addEventListener("submit", submitAuth);
    $("new-chat").addEventListener("click", function () { newChat(); closeMenu(); });
    $("sign-out").addEventListener("click", function () { signOut(); });
    $("menu-btn").addEventListener("click", openMenu);
    $("scrim").addEventListener("click", closeMenu);
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeMenu(); });
    $("composer").addEventListener("submit", function (e) {
      e.preventDefault();
      var q = $("question"), text = q.value;
      if (!text.trim() || state.streaming) return;
      q.value = ""; autosize();
      ask(text);
    });
    $("question").addEventListener("input", autosize);
    $("question").addEventListener("keydown", function (e) {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
    });
    Array.prototype.forEach.call(document.querySelectorAll(".starters button"), function (b) {
      b.addEventListener("click", function () { ask(b.getAttribute("data-q")); });
    });

    var saved = loadSession();
    if (saved && saved.access_token && saved.refresh_token) { state.session = saved; showChat(); }
    else showAuth();
  }

  init();
})();
