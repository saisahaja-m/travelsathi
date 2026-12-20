"""Shared FastAPI dependencies. Auth dependencies are added in Phase 9."""
from fastapi import Request

from app.config import Settings


def get_app_settings(request: Request) -> Settings:
    """Settings the app was created with (makes the app testable with custom settings)."""
    return request.app.state.settings
