"""Optional step 4: for each requirement, pick the resume lines most likely to be evidence.

Off by default (Settings.use_retrieval): the evaluation measured better ranking
without it on one-page resumes. It is kept for comparison and for longer input.

A single resume line ("Python, SQL") carries little context, so each line is
embedded together with its neighbours. The result is still individual line IDs,
which keeps citations precise.
"""

from functools import lru_cache
from typing import Protocol

import numpy as np

from screener.schemas import ResumeLine

# BGE models recommend this prefix on the query side only, for short queries
# searching longer passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text."""
        ...


class SentenceTransformerEmbedder:
    """Loads the model on first use, so nothing is loaded while retrieval is off."""

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


@lru_cache
def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name)


def windows(lines: list[ResumeLine], radius: int = 1) -> list[str]:
    return [" ".join(ln.text for ln in lines[max(0, i - radius) : i + radius + 1]) for i in range(len(lines))]


class LineIndex:
    """Embeds one resume once, then answers a query per requirement."""

    def __init__(self, lines: list[ResumeLine], embedder: Embedder):
        self.lines = lines
        self._embedder = embedder
        self._vectors = embedder.encode(windows(lines))

    def top_k(self, query: str, k: int = 5) -> list[ResumeLine]:
        q = self._embedder.encode([QUERY_PREFIX + query])[0]
        scores = self._vectors @ q  # cosine similarity, since vectors are unit length
        best = np.argsort(-scores, kind="stable")[:k]
        # Return in document order, which reads more naturally in the prompt.
        return [self.lines[i] for i in sorted(best)]
