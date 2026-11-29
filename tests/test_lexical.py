"""BM25 keyword search used for hybrid retrieval."""

import numpy as np

from src.chunking import Chunk
from src.lexical import bm25_search, dense_score, tokenize
from src.vector_store import build_index


def _chunk(cid: str, text: str, level: str = "all") -> Chunk:
    return Chunk(
        chunk_id=cid, text=text, source_id="s", title="t", url="u", year="2026-2027",
        level=level, content_type="pdf", page=1, section=None, token_estimate=10,
    )


def _store():
    chunks = [
        _chunk("a", "Time Limitation: courses must be completed within an eight-year period.", "graduate"),
        _chunk("b", "Dean's List requires 12 gradable hours and a 3.50 GPA.", "undergraduate"),
        _chunk("c", "Commencement ceremonies are held in May and December."),
    ]
    vecs = np.eye(3, 4, dtype=np.float32)
    return build_index(vecs, chunks)


def test_tokenize_drops_stopwords_and_folds_plurals():
    assert tokenize("What are the hours for exams?") == ["hour", "exam"]


def test_bm25_finds_exact_catalog_wording():
    hits = bm25_search("time limitation eight-year", _store(), top_n=2)
    assert hits[0][0].chunk_id == "a"


def test_bm25_honours_level_filter():
    hits = bm25_search("time limitation dean's list", _store(), top_n=3, level="undergraduate")
    assert [c.chunk_id for c, _ in hits] == ["b"]


def test_dense_score_matches_index_vectors():
    store = _store()
    q = np.array([0, 1, 0, 0], dtype=np.float32)
    assert dense_score(store, store.chunks[1], q) == 1.0
    assert dense_score(store, store.chunks[0], q) == 0.0
