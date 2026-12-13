"""Settings loaded from environment variables and the .env file.

pydantic-settings reads .env once at startup, so the model name and API key
never appear in code. Every field has a safe default except the API key, which
is optional here so that tests (which use a fake LLM) run without one.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    database_path: str = "screener.db"
    llm_cache_enabled: bool = True
    # Free tier allows 15 a minute; stay just under it. 0 disables pacing.
    llm_requests_per_minute: int = 14

    # Scoring constants from the brief, kept here so they are visible in one place.
    weight_must: int = 3
    weight_nice: int = 1
    retrieve_top_k: int = 5
    # Off by default: on these short resumes, judging the whole resume ranked
    # better than judging the top lines (see eval/results/results.md).
    use_retrieval: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
