"""FastAPI application. Only /health exists in milestone 1."""

from fastapi import FastAPI

from screener import __version__
from screener.config import get_settings
from screener.schemas import HealthResponse

app = FastAPI(title="Resume Screener", version=__version__)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_model=settings.gemini_model,
        # Report only whether a key exists, never the key itself.
        llm_key_configured=bool(settings.gemini_api_key),
    )
