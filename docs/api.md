# API

Base URL: your backend. Interactive docs at `/docs`. Everything under `/api` needs `Authorization: Bearer <supabase access token>`.
Request bodies reject unknown fields, so a client cannot send a `user_id`.

| Method and path | Purpose | Success |
|---|---|---|
| `GET /health` | liveness (public, no external calls) | 200 `{status, app, environment}` |
| `POST /api/auth/profile` | create or update the caller's profile (idempotent); body `{display_name?}` | 200 profile |
| `GET /api/conversations` | caller's conversations, most recently active first | 200 list |
| `POST /api/conversations` | create; body `{title?}` | 201 |
| `GET /api/conversations/{id}` | one conversation | 200 |
| `DELETE /api/conversations/{id}` | delete with its messages | 204 |
| `GET /api/conversations/{id}/messages` | messages, oldest first; assistant `metadata.sources` holds citations | 200 list |
| `POST /api/chat/stream` | ask a question; body `{message (1-4000 chars), conversation_id?}`; response is `text/event-stream` | 200 stream |

## Streaming events
Each event is `event: <type>` and one line of JSON `data:`. A `: ping` comment line is sent every 15 s.

| Event | Data |
|---|---|
| `start` | `{conversation_id, intent}` |
| `token` | `{text}` (many) |
| `sources` | `{sources: [citation], consulted: [citation], abstained}` |
| `done` | `{status: completed\|abstained\|rejected, message_id, conversation_id}` |
| `error` | `{code: provider_unavailable\|stream_interrupted\|internal_error, message}`; terminal, nothing is saved for that answer |

A citation: `{doc_id, title, page, locator, organization, url, publication_date, effective_date, version, status}`.

## Errors
Problems before the stream opens are normal HTTP errors: `{"error": {"code", "message", "request_id"}}`.

| Status | code | Cause |
|---|---|---|
| 401 | `unauthenticated` | missing, malformed, expired or forged token |
| 404 | `not_found` | unknown conversation, **or one that belongs to someone else** (indistinguishable on purpose) |
| 422 | `validation_error` | bad body, unknown field, message too long |
| 503 | `service_unavailable`, `database_unavailable`, `provider_unavailable` | index/LLM/database not ready |

Every response carries `X-Request-ID` (also in logs).
