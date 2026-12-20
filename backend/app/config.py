"""Central, typed configuration loaded from environment variables / .env.

Secrets use SecretStr so they never appear in repr(), logs or error messages.
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- App ---
    app_name: str = "TravelSathi"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    backend_url: str = ""
    frontend_url: str = ""
    cors_origins: str = ""  # comma-separated; falls back to frontend_url

    # --- LLM providers ---
    llm_provider: Literal["gemini", "groq"] = "gemini"
    llm_model: str = ""  # required: model names change, so there is deliberately no default
    llm_fallback_model: str = ""  # model for the secondary provider (the other one), optional
    llm_timeout_s: float = Field(30.0, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=5)
    llm_temperature: float = Field(0.1, ge=0.0, le=1.0)
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")

    # --- Supabase ---
    supabase_url: str = ""
    supabase_anon_key: SecretStr = SecretStr("")
    supabase_service_role_key: SecretStr = SecretStr("")
    supabase_jwt_secret: SecretStr = SecretStr("")  # only for HS256 projects

    # --- RAG ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(5, ge=1, le=50)
    chunk_size: int = Field(800, ge=100)  # characters; tuned in Phase 11
    chunk_overlap: int = Field(120, ge=0)
    similarity_threshold: float = Field(0.35, ge=-1.0, le=1.0)  # calibrated in Phase 11

    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    fusion_method: Literal["rrf", "weighted"] = "rrf"
    hybrid_alpha: float = Field(0.6, ge=0.0, le=1.0)  # vector weight for 'weighted' fusion
    rrf_k: int = Field(60, ge=1)
    candidate_pool: int = Field(20, ge=1, le=200)  # candidates fetched per retriever before fusion
    min_coverage: float = Field(0.25, ge=0.0, le=1.0)  # min IDF-weighted query-term coverage
    include_historical: bool = False  # historical documents are excluded from retrieval by default

    # --- Memory / token budgets ---
    max_history_messages: int = Field(10, ge=0, le=50)
    max_context_tokens: int = Field(6000, ge=2000)  # INPUT budget: system + history + context + question
    max_output_tokens: int = Field(1024, ge=64)
    model_context_window: int = Field(32768, ge=4096)  # conservative; set to your model's real window

    # --- Paths ---
    data_dir: Path = BACKEND_DIR / "data"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size")
        if size is not None and v >= size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return v

    @model_validator(mode="after")
    def _budgets_fit_model_window(self) -> "Settings":
        if self.max_context_tokens + self.max_output_tokens > self.model_context_window:
            raise ValueError("MAX_CONTEXT_TOKENS + MAX_OUTPUT_TOKENS must not exceed MODEL_CONTEXT_WINDOW")
        return self

    @property
    def allowed_origins(self) -> list[str]:
        raw = self.cors_origins or self.frontend_url
        return [o.strip() for o in raw.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
