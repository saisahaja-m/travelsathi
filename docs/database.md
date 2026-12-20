# Database

Supabase Postgres (free plan). Schema: `supabase/migrations/20261220000001_init.sql`. Only plain tables, one trigger and RLS are used.

| Table | Columns (main) | Notes |
|---|---|---|
| `profiles` | `id` (= auth user id), `display_name`, `created_at` | created on first login by `POST /api/auth/profile` |
| `conversations` | `id`, `user_id`, `title`, `created_at`, `updated_at` | index on `(user_id, updated_at desc)` |
| `messages` | `id`, `conversation_id`, `user_id`, `role` (user/assistant), `content`, `metadata jsonb`, `created_at` | index on `(conversation_id, created_at)`; deleting a conversation cascades |

`metadata` on assistant messages stores intent, rewrite method, abstention reason, provider/model and the **citations
actually shown**, so history can be re-rendered exactly.

**Trigger.** `touch_conversation` (security definer, fixed `search_path`) sets `conversations.updated_at = now()` after each message
insert, so ordering uses the database clock.

**Row-level security** is on for all three tables. Policies: owners may select/insert/update/delete their own rows;
a message insert must reference a conversation owned by the same user; messages cannot be updated (immutable history);
anonymous visitors get nothing. `(select auth.uid())` is used so it is evaluated once per statement.

**Verified** against the live project by `supabase/tests/rls_check.sql` (impersonates two users and an anonymous visitor in one
rolled-back transaction): user B sees 0 of A's rows and cannot update, delete or write into A's conversation; spoofed
`user_id` inserts are refused; invalid roles are refused; cascade delete works. The Supabase security advisor reported no issues.

**Keys.** The backend uses only the *anon* key plus the caller's own JWT, so RLS always applies. The `service_role` key is never used
and must never be shipped to the browser or the frontend.

**Free-plan notes** (checked against Supabase docs): 500 MB database per project (this app stores text only); projects with low
activity for about a week are paused, and can be restored from the dashboard (for up to 90 days). Opening the dashboard or using
the app counts as activity.

**Changing the schema:** add a new numbered file under `supabase/migrations/`; never edit an applied one.
