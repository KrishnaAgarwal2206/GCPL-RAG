"""
reranking.py
Cross-encoder reranking — Layer 3 improvement.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2
Strategy: retrieve top-20 → rerank → pass top-3 to LLM

Why this model:
- Trained on MS MARCO query-passage relevance judgements
- Same task as ours: does this passage answer this query?
- Free, local, fast enough for 20 candidates on CPU
- L-6 (6 layers) chosen over L-12 for latency — acceptable precision tradeoff

Why not Cohere Rerank API:
- Adds API cost and internet dependency
- Inconsistent with local-first embedding strategy
- Makes cost analysis across configs incomparable
"""

import time
from typing import List, Tuple

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL, RERANK_TOP_K, RERANK_FINAL_K

# module-level cache
_reranker = None


def get_reranker() -> CrossEncoder:
    """Load and cache the cross-encoder model."""
    global _reranker
    if _reranker is None:
        print(f"Loading reranker: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL)
        print(f"  Reranker loaded")
    return _reranker


def rerank(
    query: str,
    candidates: List[Tuple[Document, float]],
    final_k: int = RERANK_FINAL_K
) -> Tuple[List[Tuple[Document, float]], float]:
    """
    Rerank retrieval candidates using cross-encoder.
    Returns (reranked_top_k, latency_ms).

    The cross-encoder scores each (query, chunk) pair jointly —
    unlike bi-encoders which score query and chunk independently.
    This captures relevance relationships the embedding model misses.
    """
    reranker = get_reranker()
    start = time.time()

    if not candidates:
        return [], 0.0

    # prepare pairs for cross-encoder
    pairs = [(query, doc.page_content) for doc, _ in candidates]

    # score all pairs
    scores = reranker.predict(pairs)

    # combine with original documents and sort by reranker score
    reranked = sorted(
        zip([doc for doc, _ in candidates], scores),
        key=lambda x: x[1],
        reverse=True
    )

    latency_ms = (time.time() - start) * 1000

    # return top-k with reranker scores
    top_k = [(doc, float(score)) for doc, score in reranked[:final_k]]
    return top_k, latency_ms


def rerank_results(
    query: str,
    retrieval_results: List[Tuple[Document, float]],
    top_k: int = RERANK_FINAL_K
) -> Tuple[List[Document], List[float], float]:
    """
    Convenience wrapper — returns (docs, scores, latency_ms).
    """
    reranked, latency = rerank(query, retrieval_results, final_k=top_k)
    docs = [doc for doc, _ in reranked]
    scores = [score for _, score in reranked]
    return docs, scores, latency
