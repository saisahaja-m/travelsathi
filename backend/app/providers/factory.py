from __future__ import annotations

from app.config import Settings
from app.providers.base import LLMConfigError, LLMProvider
from app.providers.fallback import FallbackProvider

_KEY_ATTR = {"gemini": "gemini_api_key", "groq": "groq_api_key"}


def _key(settings: Settings, name: str) -> str:
    return getattr(settings, _KEY_ATTR[name]).get_secret_value()


def build_provider(name: str, settings: Settings, model: str) -> LLMProvider:
    if not _key(settings, name):
        raise LLMConfigError(f"{name.upper()}_API_KEY is not set")
    if name == "gemini":
        from app.providers.gemini import GeminiProvider
        return GeminiProvider(_key(settings, name), model, settings.llm_timeout_s, settings.llm_temperature)
    from app.providers.groq import GroqProvider
    return GroqProvider(_key(settings, name), model, settings.llm_timeout_s, settings.llm_temperature)


def build_llm(settings: Settings) -> FallbackProvider:
    """Primary provider from LLM_PROVIDER/LLM_MODEL, plus the OTHER provider as fallback only if
    its key and LLM_FALLBACK_MODEL are both configured. Never switches to anything else."""
    if not settings.llm_model:
        raise LLMConfigError(
            "LLM_MODEL is not set. Model names change often, so there is no default. "
            "Run `python -m scripts.list_models` to see what your key can use.")
    providers = [build_provider(settings.llm_provider, settings, settings.llm_model)]
    other = "groq" if settings.llm_provider == "gemini" else "gemini"
    if settings.llm_fallback_model and _key(settings, other):
        providers.append(build_provider(other, settings, settings.llm_fallback_model))
    return FallbackProvider(providers, max_retries=settings.llm_max_retries)
