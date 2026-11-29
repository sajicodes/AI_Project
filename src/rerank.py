"""Cross-encoder re-ranking: score (question, passage) pairs jointly.

Bi-encoder retrieval (MiniLM + FAISS) compares independent vectors; a
cross-encoder reads the question and passage together, which is much better at
deciding which of several similar catalog pages actually answers the question.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from src.chunking import Chunk

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load(model_name: str, max_length: int):
    from sentence_transformers import CrossEncoder

    logger.info("Loading re-ranker: %s", model_name)
    return CrossEncoder(model_name, max_length=max_length)


def rerank_scores(
    query: str, chunks: list[Chunk], *, model_name: str, max_length: int = 512
) -> list[float]:
    """Relevance logits (higher = more relevant), aligned with ``chunks``."""
    if not chunks:
        return []
    model = _load(model_name, max_length)
    pairs = [(query, c.text or "") for c in chunks]
    return [float(s) for s in model.predict(pairs, batch_size=32, show_progress_bar=False)]
