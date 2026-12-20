"""Server-Sent Events framing.

    event: <type>\\n
    data: <json>\\n\\n

Events: start, token, sources, done, error (+ ': ping' comment lines as keep-alives).
JSON is single-line, so no payload can break the framing.
"""
from __future__ import annotations

import json
from typing import Any

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # stop nginx-style proxies (Render) from buffering the stream
}


def format_sse(event: dict[str, Any]) -> str:
    payload = {k: v for k, v in event.items() if k != "type"}
    return f"event: {event['type']}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


PING = ": ping\n\n"
