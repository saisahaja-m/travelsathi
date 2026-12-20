"""Token estimation. Providers don't expose a local tokenizer, so we use a conservative estimate
(about 3.5 characters per token for English; real text is usually ~4) and keep headroom."""
from __future__ import annotations

import math


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 3.5) if text else 0
