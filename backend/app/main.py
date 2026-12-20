import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health, routes
from app.auth import FailClosedVerifier, TokenVerifier
from app.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.core.middleware import RequestContextMiddleware
from app.services.container import Services

logger = logging.getLogger(__name__)


def _default_verifier(settings: Settings) -> TokenVerifier:
    """Real Supabase JWT verification when configured; otherwise fail closed (never an open door)."""
    if settings.supabase_url:
        from app.auth_supabase import SupabaseJWTVerifier
        return SupabaseJWTVerifier(settings)
    return FailClosedVerifier()


def create_app(settings: Settings | None = None, *, services: Services | None = None,
               verifier: TokenVerifier | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        description="Closed-domain RAG assistant for Indian Railway rules and policies.",
        version="0.1.0",
    )

    app.state.settings = settings
    app.state.services = services  # None => built lazily on first API call (index + LLM load)
    app.state.verifier = verifier or _default_verifier(settings)

    origins = settings.allowed_origins
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )
    app.add_middleware(RequestContextMiddleware)  # outermost: wraps CORS and errors

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(routes.router)

    logger.info("%s started (env=%s)", settings.app_name, settings.environment)
    return app


app = create_app()
