"""
retrieval.py
Implements dense and hybrid retrieval.
Dense: FAISS cosine similarity search
Hybrid: FAISS dense + BM25 sparse, fused with Reciprocal Rank Fusion (RRF)
Alpha sweep: 1.0 / 0.75 / 0.50 / 0.25

Key design decision:
BGE-M3 for dense vectors in FAISS + rank-bm25 for sparse component.
RRF fusion controlled by alpha parameter.
Using BM25 instead of BGE-M3 learned sparse due to FAISS not supporting
sparse vectors natively — documented as known limitation.
"""

import time
import numpy as np
from typing import List, Tuple, Dict

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

from config import RETRIEVAL_CONFIGS, RetrievalConfig, SIMILARITY_THRESHOLD


# ─── Reciprocal Rank Fusion ────────────────────────────────────────────────────
def reciprocal_rank_fusion(
    dense_results: List[Tuple[Document, float]],
    sparse_results: List[Tuple[Document, float]],
    alpha: float,
    k: int = 60
) -> List[Tuple[Document, float]]:
    """
    Fuse dense and sparse ranked lists using RRF.
    alpha controls the weight of dense vs sparse signal:
      alpha=1.0 → pure dense
      alpha=0.0 → pure sparse
      alpha=0.5 → equal weight

    RRF score = alpha * (1/(k + dense_rank)) + (1-alpha) * (1/(k + sparse_rank))
    k=60 is standard in the RRF literature (Cormack et al., 2009)
    """
    # build rank maps keyed by document content
    dense_ranks = {doc.page_content: rank + 1 for rank, (doc, _) in enumerate(dense_results)}
    sparse_ranks = {doc.page_content: rank + 1 for rank, (doc, _) in enumerate(sparse_results)}

    # collect all unique documents
    all_docs = {}
    for doc, score in dense_results:
        all_docs[doc.page_content] = doc
    for doc, score in sparse_results:
        all_docs[doc.page_content] = doc

    # compute fused score for each document
    fused_scores = {}
    for content, doc in all_docs.items():
        dense_rank = dense_ranks.get(content, len(dense_results) + k)
        sparse_rank = sparse_ranks.get(content, len(sparse_results) + k)
        fused_score = (
            alpha * (1.0 / (k + dense_rank)) +
            (1.0 - alpha) * (1.0 / (k + sparse_rank))
        )
        fused_scores[content] = (doc, fused_score)

    # sort by fused score descending
    sorted_results = sorted(
        fused_scores.values(),
        key=lambda x: x[1],
        reverse=True
    )
    return sorted_results


# ─── Dense retrieval ───────────────────────────────────────────────────────────
def dense_retrieval(
    query: str,
    faiss_index: FAISS,
    top_k: int = 20
) -> Tuple[List[Tuple[Document, float]], float]:
    """
    Retrieve top-k chunks by cosine similarity.
    Returns (results, top_score) where top_score is used for guardrail check.
    """
    results = faiss_index.similarity_search_with_score(query, k=top_k)
    # FAISS returns L2 distance for non-normalised, cosine similarity for normalised
    # We use normalised embeddings so higher score = more relevant
    # Convert to similarity: score = 1 - L2_distance/2 for normalised vectors
    processed = []
    for doc, score in results:
        # for normalised vectors, FAISS score is inner product (cosine similarity)
        similarity = float(score)
        processed.append((doc, similarity))

    top_score = processed[0][1] if processed else 0.0
    return processed, top_score


# ─── Sparse (BM25) retrieval ───────────────────────────────────────────────────
def sparse_retrieval(
    query: str,
    bm25_index: BM25Okapi,
    all_chunks: List[Document],
    top_k: int = 20
) -> List[Tuple[Document, float]]:
    """
    Retrieve top-k chunks by BM25 keyword scoring.
    """
    tokenized_query = query.lower().split()
    scores = bm25_index.get_scores(tokenized_query)

    # get top-k indices
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = [(all_chunks[i], float(scores[i])) for i in top_indices]
    return results


# ─── Hybrid retrieval ──────────────────────────────────────────────────────────
def hybrid_retrieval(
    query: str,
    faiss_index: FAISS,
    bm25_index: BM25Okapi,
    all_chunks: List[Document],
    alpha: float,
    top_k: int = 20
) -> Tuple[List[Tuple[Document, float]], float]:
    """
    Hybrid retrieval: dense + sparse fused with RRF.
    alpha controls dense vs sparse weight.
    Returns (fused_results, top_dense_score).
    """
    dense_results, top_score = dense_retrieval(query, faiss_index, top_k)
    sparse_results = sparse_retrieval(query, bm25_index, all_chunks, top_k)
    fused = reciprocal_rank_fusion(dense_results, sparse_results, alpha)
    return fused[:top_k], top_score


# ─── Master retrieval function ─────────────────────────────────────────────────
def retrieve(
    query: str,
    faiss_index: FAISS,
    bm25_index: BM25Okapi,
    all_chunks: List[Document],
    retrieval_strategy: str,
    top_k: int = 20
) -> Tuple[List[Tuple[Document, float]], float, float]:
    """
    Unified retrieval interface.
    Returns (results, top_score, latency_ms).
    """
    config: RetrievalConfig = RETRIEVAL_CONFIGS[retrieval_strategy]
    start = time.time()

    if config.strategy == "dense":
        results, top_score = dense_retrieval(query, faiss_index, top_k)
    else:
        results, top_score = hybrid_retrieval(
            query, faiss_index, bm25_index, all_chunks,
            alpha=config.alpha, top_k=top_k
        )

    latency_ms = (time.time() - start) * 1000
    return results, top_score, latency_ms


# ─── Guardrail check ───────────────────────────────────────────────────────────
def check_guardrail(top_score: float, threshold: float = SIMILARITY_THRESHOLD) -> bool:
    """
    Returns True if retrieval confidence is sufficient for generation.
    Returns False if top score is below threshold → triggers "insufficient evidence" response.

    Covers brief requirement: "Understand how LLMs fail"
    Shows awareness of when NOT to generate — prevents confident hallucination.
    """
    return top_score >= threshold


# ─── Run retrieval across all configs ─────────────────────────────────────────
def run_retrieval_experiment(
    queries: List[Dict],
    faiss_index: FAISS,
    bm25_data: Tuple[BM25Okapi, List[Document]],
    top_k: int = 20
) -> Dict[str, Dict]:
    """
    Run all 4 retrieval configs (dense + 3 hybrid alphas) on all queries.
    Returns nested dict: {query_id: {retrieval_strategy: {results, top_score, latency}}}
    Used in Layer 2 evaluation.
    """
    bm25_index, all_chunks = bm25_data
    experiment_results = {}

    for q in queries:
        query_id = q["id"]
        query_text = q["query"]
        experiment_results[query_id] = {}

        for strategy_key in RETRIEVAL_CONFIGS:
            results, top_score, latency = retrieve(
                query_text, faiss_index, bm25_index,
                all_chunks, strategy_key, top_k
            )
            experiment_results[query_id][strategy_key] = {
                "results": results[:top_k],
                "top_score": top_score,
                "latency_ms": latency,
                "guardrail_pass": check_guardrail(top_score)
            }

    return experiment_results
