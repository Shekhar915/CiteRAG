import secrets
from functools import lru_cache

from fastapi import Header, HTTPException

from citerag.agent.pipeline import QAPipeline, build_pipeline
from citerag.core.config import get_settings


@lru_cache
def _default_pipeline() -> QAPipeline:
    return build_pipeline()


def get_pipeline() -> QAPipeline:
    """FastAPI dependency; replaced with a fake pipeline in tests."""
    try:
        return _default_pipeline()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Reject requests without the configured key. Disabled when API_KEY is empty."""
    expected = get_settings().api_key
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="invalid or missing API key")
