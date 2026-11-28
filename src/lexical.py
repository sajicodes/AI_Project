"""BM25 keyword search over chunk text (hybrid retrieval companion to FAISS).

Dense embeddings miss exact catalog wording ("Time Limitation", course codes,
policy names); BM25 catches it. Candidates found here are merged into the dense
pool and ordered by the re-ranker.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.chunking import Chunk
from src.vector_store import VectorStore

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its
    me my of on or our than that the their there these this to was what when where
    which who will with you your am been being did get got into may not so such
    then they them would should could about after before also any each other""".split()
)


def _stem(token: str) -> str:
    """Very light plural/possessive folding: 'hours' -> 'hour', 'exams' -> 'exam'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall((text or "").lower()) if t not in _STOPWORDS]


@dataclass
class BM25Index:
    chunks: list[Chunk]
    doc_freq: dict[str, int]
    term_freqs: list[Counter]
    doc_lens: np.ndarray
    avg_len: float
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(cls, chunks: list[Chunk]) -> BM25Index:
        term_freqs = [Counter(tokenize(c.text)) for c in chunks]
        doc_freq: Counter = Counter()
        for tf in term_freqs:
            doc_freq.update(tf.keys())
        lens = np.array([sum(tf.values()) for tf in term_freqs], dtype=np.float32)
        avg = float(lens.mean()) if len(lens) else 0.0
        return cls(chunks, dict(doc_freq), term_freqs, lens, avg)

    def scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        out = np.zeros(n, dtype=np.float32)
        if not n:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_lens / max(self.avg_len, 1e-6))
        for term in set(tokenize(query)):
            df = self.doc_freq.get(term)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = np.array([d.get(term, 0) for d in self.term_freqs], dtype=np.float32)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


_CACHE: dict[int, tuple[BM25Index, dict[str, int]]] = {}


def _index_for(store: VectorStore) -> tuple[BM25Index, dict[str, int]]:
    key = id(store)
    cached = _CACHE.get(key)
    if cached is None or cached[0].chunks is not store.chunks:
        positions = {c.chunk_id: i for i, c in enumerate(store.chunks)}
        cached = (BM25Index.build(store.chunks), positions)
        _CACHE[key] = cached
    return cached


def bm25_search(
    query: str,
    store: VectorStore,
    *,
    top_n: int = 15,
    level: str | None = None,
    year: str | None = None,
) -> list[tuple[Chunk, float]]:
    """Top-n chunks by BM25, honouring the same level/year filters as dense search."""
    index, _ = _index_for(store)
    scores = index.scores(query)
    level_l = (level or "").lower()
    year_l = (year or "").lower()
    hits: list[tuple[Chunk, float]] = []
    for i in np.argsort(-scores):
        if scores[i] <= 0 or len(hits) >= top_n:
            break
        chunk = store.chunks[i]
        if level_l and level_l != "all":
            if (chunk.level or "all").lower() not in {level_l, "all", "unknown"}:
                continue
        if year_l and year_l not in {"all", "unknown"}:
            if (chunk.year or "").lower() != year_l:
                continue
        hits.append((chunk, float(scores[i])))
    return hits


def dense_score(store: VectorStore, chunk: Chunk, query_vector: np.ndarray) -> float:
    """Cosine similarity of an arbitrary indexed chunk to the query (IndexFlatIP)."""
    _, positions = _index_for(store)
    pos = positions.get(chunk.chunk_id)
    if pos is None:
        return 0.0
    vec = store.index.reconstruct(pos)
    return float(np.dot(np.asarray(query_vector, dtype=np.float32).reshape(-1), vec))
