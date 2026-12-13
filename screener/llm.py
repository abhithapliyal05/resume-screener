"""The only module that talks to a language model.

Everything else depends on the small `LLMClient` interface, so tests swap in
`FakeLLM` and run offline. `CachedLLM` wraps any client: a response is stored
under a hash of model + system prompt + user prompt + output schema, so
re-running an evaluation costs no API calls and gives the same answers.
The noise-floor test turns the cache off.
"""

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, prompt: str, schema: type[BaseModel]) -> str:
        """Return the raw JSON text of the model's answer. Callers validate it."""
        ...


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_attempts: int = 6,
        sleep: Callable[[float], None] = time.sleep,
        requests_per_minute: int = 0,
    ):
        from google import genai

        self.model = model
        self._client = genai.Client(api_key=api_key)
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._min_interval = 60 / requests_per_minute if requests_per_minute else 0.0
        self._next_call = 0.0
        self._pace_lock = threading.Lock()

    def _pace(self) -> None:
        """Space calls evenly, so the per-minute limit is not hit in the first place."""
        with self._pace_lock:
            wait = self._next_call - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._next_call = time.monotonic() + self._min_interval

    def generate(self, system: str, prompt: str, schema: type[BaseModel]) -> str:
        import httpx
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )
        for attempt in range(1, self._max_attempts + 1):
            self._pace()
            try:
                response = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
                return response.text or ""
            except errors.APIError as exc:
                if exc.code not in RETRYABLE_STATUS or attempt == self._max_attempts:
                    raise
            except httpx.TransportError:
                if attempt == self._max_attempts:
                    raise
            # Exponential backoff: 2, 4, 8, 16, 32 seconds. Rate limits are per
            # minute, so the later waits are long enough for the window to reset.
            self._sleep(2**attempt)
        raise AssertionError("unreachable")


class CachedLLM:
    def __init__(self, inner: LLMClient, db_path: str, namespace: str = ""):
        """A namespace gives a separate set of answers: the noise test uses one per run."""
        self.namespace = namespace
        self.inner = inner
        self.model = inner.model
        self._db_path = db_path
        self.hits = 0
        self.misses = 0
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, response TEXT NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _key(self, system: str, prompt: str, schema: type[BaseModel]) -> str:
        parts = [self.model, system, prompt, schema.model_json_schema()]
        if self.namespace:
            parts.append(self.namespace)
        blob = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def generate(self, system: str, prompt: str, schema: type[BaseModel]) -> str:
        key = self._key(system, prompt, schema)
        db = self._connect()
        try:
            row = db.execute("SELECT response FROM llm_cache WHERE key = ?", (key,)).fetchone()
            if row:
                self.hits += 1
                return row[0]
            self.misses += 1
            response = self.inner.generate(system, prompt, schema)
            # Only cache answers that validate, so one bad reply is not replayed forever.
            try:
                schema.model_validate_json(response)
            except ValueError:
                return response
            with db:
                db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?)", (key, response))
            return response
        finally:
            db.close()


class FakeLLM:
    """Test double: answers come from a function, and every call is recorded."""

    model = "fake-llm"

    def __init__(self, respond: Callable[[str, str, type[BaseModel]], str]):
        self._respond = respond
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str, schema: type[BaseModel]) -> str:
        self.calls.append((system, prompt))
        return self._respond(system, prompt, schema)


@lru_cache
def _gemini(api_key: str, model: str, requests_per_minute: int) -> GeminiClient:
    # One shared client, so pacing applies across all API requests.
    return GeminiClient(api_key, model, requests_per_minute=requests_per_minute)


def build_llm(settings) -> LLMClient:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env (see .env.example).")
    client: LLMClient = _gemini(settings.gemini_api_key, settings.gemini_model, settings.llm_requests_per_minute)
    if settings.llm_cache_enabled:
        client = CachedLLM(client, settings.database_path)
    return client
