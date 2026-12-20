import logging
import threading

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


def _preload(app: FastAPI) -> None:
    from app.api.routes import _build_lock
    from app.services.container import build_services
    try:
        with _build_lock:
            if app.state.services is None:
                app.state.services = build_services(app.state.settings)
        logger.info("Services preloaded")
    except Exception as exc:  # noqa: BLE001 - never take the server down because warm-up failed
        logger.error("Preload failed (%s); will retry on first request", getattr(exc, "message", type(exc).__name__))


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

    if settings.environment == "production" and services is None:
        # Load the model and index in the background so the first user does not wait for it, while /health
        # still answers immediately (Render needs that to mark the deploy healthy). Failures are logged and
        # retried lazily on the first API call, which returns a clear 503 instead of crashing the server.
        threading.Thread(target=_preload, args=(app,), name="preload-services", daemon=True).start()

    logger.info("%s started (env=%s)", settings.app_name, settings.environment)
    return app


app = create_app()
