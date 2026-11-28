#!/usr/bin/env python3
"""Page-level retrieval evaluation for CampusAsk (no LLM calls).

Compares three retrievers on a benchmark with gold catalog pages:
  * campusask  - production retrieve() (query expansion, level hints, boosts)
  * dense_only - raw MiniLM + FAISS nearest neighbours, no CampusAsk logic
  * keyword    - term-count baseline from src.evaluation.keyword_search

Metrics: Hit@k (any gold page in top-k), MRR@10, and the evidence-gate
abstention behaviour (top score < EVIDENCE_MIN_SCORE -> abstain).

Usage:
  python scripts/run_retrieval_eval.py --benchmark data/benchmark/questions.draft_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.embeddings import embed_query  # noqa: E402
from src.evaluation import keyword_search  # noqa: E402
from src.retrieval import is_dev_fixture, retrieve  # noqa: E402
from src.vector_store import load_store  # noqa: E402

K_VALUES = [1, 3, 5, 10]
MAX_K = 10


def page_key(chunk) -> str:
    return f"{chunk.source_id}:{chunk.page}"


def first_rank(ranked_keys: list[str], gold: set[str]) -> int | None:
    for i, key in enumerate(ranked_keys, start=1):
        if key in gold:
            return i
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in K_VALUES}
    out["mrr@10"] = sum(1 / r for r in ranks if r) / n
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "retrieval_eval.json")
    args = parser.parse_args()

    settings = get_settings()
    store = load_store(settings.faiss_index_path, settings.metadata_path)
    real_chunks = [c for c in store.chunks if not is_dev_fixture(c)]
    questions = json.loads(args.benchmark.read_text(encoding="utf-8"))["questions"]
    gate = settings.evidence_min_score

    embed_query("warm up", model_name=settings.embedding_model)

    rows = []
    for q in questions:
        level = None if q["academic_level"] == "all" else q["academic_level"]
        gold = set(q["gold_pages"])

        t0 = time.perf_counter()
        passages = retrieve(q["question"], store, settings=settings, top_k=MAX_K, level=level)
        latency_ms = (time.perf_counter() - t0) * 1000

        vec = embed_query(q["question"], model_name=settings.embedding_model)
        dense = [c for c, _ in store.search(vec, top_k=MAX_K * 3) if not is_dev_fixture(c)][:MAX_K]
        kw = [c for c, _ in keyword_search(q["question"], real_chunks, top_k=MAX_K)]

        # The app gates on the top-k it actually sends to the LLM (settings.top_k).
        app_passages = passages[: settings.top_k]
        top_score = max((p.score for p in app_passages), default=0.0)
        # rerank_score only exists when the cross-encoder re-ranker is enabled.
        reranked = [
            p.rerank_score for p in app_passages if getattr(p, "rerank_score", None) is not None
        ]
        top_rerank = max(reranked) if reranked else None
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_abstain": q["expected_abstain"],
                "gold_pages": sorted(gold),
                "campusask_rank": first_rank([page_key(p.chunk) for p in passages], gold) if gold else None,
                "dense_rank": first_rank([page_key(c) for c in dense], gold) if gold else None,
                "keyword_rank": first_rank([page_key(c) for c in kw], gold) if gold else None,
                "campusask_top_pages": [page_key(p.chunk) for p in passages[:5]],
                "top_score": round(float(top_score), 4),
                "top_rerank": None if top_rerank is None else round(top_rerank, 4),
                "gate_abstain": bool(
                    top_score < gate
                    or (
                        top_rerank is not None
                        and top_rerank < getattr(settings, "rerank_min_score", float("-inf"))
                    )
                ),
                "latency_ms": round(latency_ms, 1),
            }
        )

    answerable = [r for r in rows if not r["expected_abstain"]]
    unanswerable = [r for r in rows if r["expected_abstain"]]
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in answerable}):
        sub = [r for r in answerable if r["category"] == cat]
        by_cat[cat] = {"n": len(sub), **summarize([r["campusask_rank"] for r in sub])}

    lat = [r["latency_ms"] for r in rows]
    summary = {
        "benchmark": str(args.benchmark),
        "benchmark_status": "draft_unverified",
        "config": {
            "embedding_model": settings.embedding_model,
            "chunk_size": settings.chunk_size,
            "app_top_k": settings.top_k,
            "evidence_min_score": gate,
            "n_chunks": len(real_chunks),
        },
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "retrieval": {
            "campusask": summarize([r["campusask_rank"] for r in answerable]),
            "dense_only": summarize([r["dense_rank"] for r in answerable]),
            "keyword": summarize([r["keyword_rank"] for r in answerable]),
        },
        "by_category_campusask": by_cat,
        "abstention": {
            "unanswerable_correctly_abstained": sum(r["gate_abstain"] for r in unanswerable) / max(1, len(unanswerable)),
            "answerable_false_abstain": sum(r["gate_abstain"] for r in answerable) / max(1, len(answerable)),
            "top_score_answerable": [r["top_score"] for r in answerable],
            "top_score_unanswerable": [r["top_score"] for r in unanswerable],
        },
        "latency_ms": {"median": round(median(lat), 1), "mean": round(mean(lat), 1), "max": round(max(lat), 1)},
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("retrieval", "by_category_campusask", "latency_ms")}, indent=2))
    ab = summary["abstention"]
    print("abstain on unanswerable:", ab["unanswerable_correctly_abstained"], "| false abstain:", ab["answerable_false_abstain"])
    print("scores answerable:", sorted(ab["top_score_answerable"]))
    print("scores unanswerable:", sorted(ab["top_score_unanswerable"]))
    for r in answerable:
        if not r["campusask_rank"] or r["campusask_rank"] > 5:
            print("MISS@5", r["id"], r["question"], "gold", r["gold_pages"], "got", r["campusask_top_pages"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
