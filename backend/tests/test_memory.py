import asyncio
import itertools
import uuid

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.core.exceptions import AuthenticationError, DatabaseError, NotFoundError
from app.database.repositories import InMemoryRepository, SupabaseRepository, valid_uuid
from app.memory.conversation_manager import DEFAULT_TITLE, ConversationManager, title_from_message
from app.memory.token_manager import (
    REQUEST_OVERHEAD_TOKENS, estimate_tokens, plan_budget, trim_history, truncate_text,
)
from app.providers.base import ChatMessage

run = asyncio.run
U = ChatMessage


# ============================================================ token management
def test_estimate_tokens_is_conservative_and_monotonic():
    assert estimate_tokens("") == 0 and estimate_tokens("a" * 35) == 10
    assert estimate_tokens("a" * 400) > 100  # more than the typical 4 chars/token => headroom


def test_trim_history_keeps_most_recent_messages_only():
    msgs = [U("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(20)]
    out = trim_history(msgs, max_messages=6, max_tokens=10_000)
    assert [m.content for m in out] == [f"m{i}" for i in range(14, 20)]


def test_trim_history_drops_oldest_to_fit_token_budget():
    msgs = [U("user", "a" * 350), U("assistant", "b" * 350), U("user", "c" * 350), U("assistant", "d" * 350)]
    out = trim_history(msgs, 10, max_tokens=250)  # ~100 tokens each -> room for 2
    assert [m.content[0] for m in out] == ["c", "d"]
    assert trim_history(msgs, 10, max_tokens=0) == [] and trim_history(msgs, 0, 1000) == []


def test_trim_history_never_starts_with_assistant_and_drops_unanswered_user():
    msgs = [U("assistant", "stray"), U("user", "q1"), U("user", "q1 again"), U("assistant", "a1"), U("user", "q2")]
    out = trim_history(msgs, 10, 10_000)
    assert [m.content for m in out] == ["q1 again", "a1", "q2"]


def test_trim_history_truncates_long_messages():
    out = trim_history([U("user", "q"), U("assistant", "x" * 5000)], 10, 10_000, max_chars_per_message=200)
    assert len(out[1].content) <= 200 and out[1].content.endswith("[truncated]")
    assert truncate_text("short", 200) == "short"


def test_budget_plan_never_exceeds_input_budget_and_reserves_context():
    for system, question in [(700, 50), (700, 600), (1500, 600)]:
        p = plan_budget(6000, 1024, system, question)
        assert p.history_tokens + p.context_tokens + system + question + REQUEST_OVERHEAD_TOKENS <= 6000
        assert p.history_tokens <= 1500                      # <= 25% of the input budget
        assert p.context_tokens >= 1500 or p.history_tokens == 0  # context protected before history grows
    assert plan_budget(6000, 1024, 700, 50).output_tokens == 1024


def test_budget_plan_tiny_window_gives_history_nothing():
    p = plan_budget(2000, 512, 1200, 300)
    assert p.history_tokens == 0 and p.context_tokens >= 0


def test_settings_reject_budgets_larger_than_model_window():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_context_tokens=30000, max_output_tokens=4000, model_context_window=32768)
    Settings(_env_file=None, max_context_tokens=6000, max_output_tokens=1024)  # defaults fit


# ============================================================ repository contract (both implementations)
class FakePostgrest:
    """Emulates PostgREST + RLS: rows are visible/writable only to the user whose JWT is sent."""

    def __init__(self, tokens: dict[str, str]):
        self.tokens, self.tables, self.requests = tokens, {"conversations": [], "messages": []}, []
        self._tick = itertools.count()
        self.fail_with: int | None = None

    def _ts(self):
        from datetime import datetime, timedelta, timezone
        base = datetime.now(timezone.utc)
        self._last = max(base, getattr(self, "_last", base) + timedelta(microseconds=1))  # strictly increasing
        return self._last.isoformat()

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if self.fail_with:
            return httpx.Response(self.fail_with, text="boom")
        uid = self.tokens.get(req.headers.get("authorization", "").removeprefix("Bearer "))
        if uid is None or not req.headers.get("apikey"):
            return httpx.Response(401, json={"message": "JWT invalid"})
        table = req.url.path.rsplit("/", 1)[-1]
        rows = self.tables[table]
        q = dict(req.url.params)
        match = lambda r: r["user_id"] == uid and all(  # noqa: E731  (RLS + eq filters)
            str(r[k]) == v[3:] for k, v in q.items() if v.startswith("eq."))
        body = req.read()
        import json as _json
        payload = _json.loads(body) if body else None
        if req.method == "GET":
            out = [r for r in rows if match(r)]
            if "order" in q:
                col, _, direction = q["order"].partition(".")
                out.sort(key=lambda r: r[col], reverse=direction == "desc")
            return httpx.Response(200, json=out[: int(q.get("limit", 10_000))])
        if req.method == "POST":
            if payload["user_id"] != uid:
                return httpx.Response(403, json={"message": "violates row-level security policy"})
            if table == "messages" and not any(
                    c["id"] == payload["conversation_id"] and c["user_id"] == uid for c in self.tables["conversations"]):
                return httpx.Response(403, json={"message": "violates row-level security policy"})
            row = {"id": str(uuid.uuid4()), "created_at": self._ts(), **payload}
            if table == "conversations":
                row["updated_at"] = row["created_at"]
            rows.append(row)
            if table == "messages":  # emulates the DB trigger that bumps conversations.updated_at
                for c in self.tables["conversations"]:
                    if c["id"] == row["conversation_id"]:
                        c["updated_at"] = row["created_at"]
            return httpx.Response(201, json=[row])
        if req.method == "PATCH":
            hit = [r for r in rows if match(r)]
            for r in hit:
                r.update(payload)
            return httpx.Response(200, json=hit)
        if req.method == "DELETE":
            hit = [r for r in rows if match(r)]
            for r in hit:
                rows.remove(r)
                if table == "conversations":
                    self.tables["messages"][:] = [m for m in self.tables["messages"] if m["conversation_id"] != r["id"]]
            return httpx.Response(200, json=hit)
        return httpx.Response(405)


UA, UB = str(uuid.uuid4()), str(uuid.uuid4())


@pytest.fixture(params=["memory", "supabase"])
def repos(request):
    """Returns (repo_for_A, repo_for_B, fake_or_None)."""
    if request.param == "memory":
        r = InMemoryRepository()
        return r, r, None
    fake = FakePostgrest({"jwt-A": UA, "jwt-B": UB})
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    mk = lambda jwt: SupabaseRepository("https://proj.supabase.co", "anon-key", jwt, client=client)  # noqa: E731
    return mk("jwt-A"), mk("jwt-B"), fake


def test_conversation_and_message_persistence_roundtrip(repos):
    a, _, _ = repos

    async def go():
        c = await a.create_conversation(UA, "Refunds")
        await a.add_message(UA, c.id, "user", "q1")
        await a.add_message(UA, c.id, "assistant", "a1", {"intent": "railway", "sources": [{"doc_id": "d1"}]})
        msgs = await a.list_messages(UA, c.id)
        assert [(m.role, m.content) for m in msgs] == [("user", "q1"), ("assistant", "a1")]
        assert msgs[1].metadata["sources"][0]["doc_id"] == "d1" and msgs[0].metadata == {}
        assert (await a.get_conversation(UA, c.id)).title == "Refunds"
        assert [x.id for x in await a.list_conversations(UA)] == [c.id]
    run(go())


def test_recent_window_returns_newest_n_oldest_first(repos):
    a, _, _ = repos

    async def go():
        c = await a.create_conversation(UA, "t")
        for i in range(8):
            await a.add_message(UA, c.id, "user" if i % 2 == 0 else "assistant", f"m{i}")
        return [m.content for m in await a.list_messages(UA, c.id, limit=3)]
    assert run(go()) == ["m5", "m6", "m7"]


def test_conversations_listed_most_recently_active_first(repos):
    a, _, _ = repos

    async def go():
        c1, c2 = await a.create_conversation(UA, "one"), await a.create_conversation(UA, "two")
        await a.add_message(UA, c1.id, "user", "bumps c1 to the top")
        return [c.title for c in await a.list_conversations(UA)]
    assert run(go()) == ["one", "two"]


def test_cross_user_isolation_every_operation(repos):
    a, b, _ = repos

    async def go():
        c = await a.create_conversation(UA, "private")
        await a.add_message(UA, c.id, "user", "secret question")
        with pytest.raises(NotFoundError):
            await b.get_conversation(UB, c.id)
        with pytest.raises(NotFoundError):
            await b.list_messages(UB, c.id)
        with pytest.raises(NotFoundError):
            await b.add_message(UB, c.id, "user", "injected")
        with pytest.raises(NotFoundError):
            await b.delete_conversation(UB, c.id)
        with pytest.raises(NotFoundError):
            await b.set_title(UB, c.id, "hijacked")
        assert await b.list_conversations(UB) == []
        # owner's data is untouched
        assert [m.content for m in await a.list_messages(UA, c.id)] == ["secret question"]
        assert (await a.get_conversation(UA, c.id)).title == "private"
    run(go())


def test_delete_removes_conversation_and_its_messages(repos):
    a, _, _ = repos

    async def go():
        c = await a.create_conversation(UA, "x")
        await a.add_message(UA, c.id, "user", "q")
        await a.delete_conversation(UA, c.id)
        with pytest.raises(NotFoundError):
            await a.get_conversation(UA, c.id)
        with pytest.raises(NotFoundError):
            await a.delete_conversation(UA, c.id)
    run(go())


def test_malformed_ids_are_not_found_and_never_reach_the_database(repos):
    a, _, fake = repos

    async def go():
        for bad in ["not-a-uuid", "abc&user_id=neq.x", "1; drop table", "", "*"]:
            with pytest.raises(NotFoundError):
                await a.get_conversation(UA, bad)
    run(go())
    if fake:
        assert fake.requests == []


def test_invalid_role_rejected(repos):
    a, _, _ = repos

    async def go():
        c = await a.create_conversation(UA, "x")
        with pytest.raises(ValueError):
            await a.add_message(UA, c.id, "system", "nope")
    run(go())


# ============================================================ Supabase-specific behaviour
def test_supabase_requests_use_users_jwt_and_anon_key_never_service_role():
    fake = FakePostgrest({"jwt-A": UA})
    repo = SupabaseRepository("https://proj.supabase.co/", "ANON", "jwt-A",
                              client=httpx.AsyncClient(transport=httpx.MockTransport(fake)))
    run(repo.create_conversation(UA, "t"))
    req = fake.requests[0]
    assert req.headers["authorization"] == "Bearer jwt-A" and req.headers["apikey"] == "ANON"
    assert str(req.url).startswith("https://proj.supabase.co/rest/v1/conversations")
    assert req.headers["prefer"] == "return=representation"


def test_supabase_queries_always_filter_by_user_id():
    fake = FakePostgrest({"jwt-A": UA})
    repo = SupabaseRepository("https://p.supabase.co", "ANON", "jwt-A",
                              client=httpx.AsyncClient(transport=httpx.MockTransport(fake)))

    async def go():
        c = await repo.create_conversation(UA, "t")
        await repo.get_conversation(UA, c.id)
        await repo.list_conversations(UA)
        await repo.list_messages(UA, c.id)
        await repo.delete_conversation(UA, c.id)
    run(go())
    for r in fake.requests:
        if r.method in ("GET", "DELETE", "PATCH"):
            assert dict(r.url.params)["user_id"] == f"eq.{UA}", (r.method, r.url)


def test_supabase_error_mapping():
    def repo_with(handler):
        return SupabaseRepository("https://p.supabase.co", "A", "j", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(AuthenticationError):
        run(repo_with(lambda r: httpx.Response(401, json={})).list_conversations(UA))
    with pytest.raises(AuthenticationError):
        run(repo_with(lambda r: httpx.Response(403, json={})).list_conversations(UA))
    with pytest.raises(DatabaseError) as ei:
        run(repo_with(lambda r: httpx.Response(500, text="pg internals: password=hunter2")).list_conversations(UA))
    assert "hunter2" not in ei.value.message

    def boom(r):
        raise httpx.ConnectTimeout("t")
    with pytest.raises(DatabaseError):
        run(repo_with(boom).list_conversations(UA))


def test_valid_uuid_normalises_and_rejects():
    u = str(uuid.uuid4())
    assert valid_uuid(u.upper()) == u
    with pytest.raises(NotFoundError):
        valid_uuid("../../etc")


# ============================================================ conversation manager
def test_manager_titles_from_first_message_and_windows_history():
    async def go():
        m = ConversationManager(InMemoryRepository(), max_history_messages=4)
        c = await m.create(UA)
        assert c.title == DEFAULT_TITLE
        await m.add_user_message(UA, c.id, "  What are   the rules for cancelling a confirmed ticket? " + "x" * 80)
        t1 = (await m.get(UA, c.id)).title
        await m.add_user_message(UA, c.id, "second message")
        assert (await m.get(UA, c.id)).title == t1 and len(t1) <= 60 and t1.startswith("What are the rules")
        for i in range(6):
            await m.add_assistant_message(UA, c.id, f"a{i}")
        recent = await m.recent_history(UA, c.id)
        assert [r.content for r in recent] == ["a2", "a3", "a4", "a5"]
        assert len(await m.messages(UA, c.id)) == 8  # full history stays stored
        assert [(x.role, x.content) for x in m.to_chat_messages(recent[:1])] == [("assistant", "a2")]
    run(go())


def test_title_helper():
    assert title_from_message("   ") == DEFAULT_TITLE
    assert title_from_message("short") == "short"
    assert len(title_from_message("x " * 100)) <= 60


def test_empty_conversation_returns_empty_list_for_owner_but_404_for_others(repos):
    a, b, _ = repos

    async def go():
        c = await a.create_conversation(UA, "empty")
        assert await a.list_messages(UA, c.id) == []
        with pytest.raises(NotFoundError):
            await b.list_messages(UB, c.id)
        with pytest.raises(NotFoundError):
            await a.list_messages(UA, str(uuid.uuid4()))  # nonexistent
    run(go())
