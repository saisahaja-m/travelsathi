"""List the model ids your configured API keys can use, so LLM_MODEL is never a guess.

    cd backend && python -m scripts.list_models
"""
import asyncio
import sys

from app.config import get_settings
from app.providers.factory import build_provider
from app.providers.base import LLMConfigError, ProviderError


async def main() -> int:
    s = get_settings()
    shown = 0
    for name in ("gemini", "groq"):
        try:
            provider = build_provider(name, s, "unused")
        except LLMConfigError as exc:
            print(f"[{name}] skipped: {exc}")
            continue
        try:
            models = await provider.list_models()  # type: ignore[attr-defined]
        except ProviderError as exc:
            print(f"[{name}] could not list models: {exc}")
            continue
        shown += 1
        print(f"[{name}] {len(models)} models:")
        for m in models:
            print("   ", m)
    print("\nSet LLM_MODEL (and optionally LLM_FALLBACK_MODEL for the other provider) in .env.")
    return 0 if shown else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
