"""
pipeline.py
Full end-to-end pipeline.
Ties together: agent → retrieval → reranking → generation → evaluation.
This is what runs during the demo.
"""

import time
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

from config import (
    EVAL_QUERIES, RETRIEVAL_CONFIGS,
    RERANK_TOP_K, RERANK_FINAL_K,
    SIMILARITY_THRESHOLD, LLM_MODEL
)
from src.agent import classify_and_rewrite, AgentDecision
from src.retrieval import retrieve, check_guardrail
from src.reranking import rerank_results
from src.generation import generate_answer, calculate_cost
from src.evaluation import (
    ExperimentLogger, RetrievalResult,
    GenerationResult, precision_at_k,
    recall_at_k, ndcg_at_k
)


@dataclass
class PipelineConfig:
    """Configuration for a single pipeline run."""
    chunking_strategy: str
    embedding_model: str
    retrieval_strategy: str         # overridden by agent if use_agent=True
    use_agent: bool = True          # use Query Understanding Agent
    use_reranking: bool = True      # use cross-encoder reranking
    top_k: int = RERANK_TOP_K
    final_k: int = RERANK_FINAL_K


@dataclass
class PipelineOutput:
    """Complete output from one pipeline run on one query."""
    query_id: str
    original_query: str
    query_type: str
    agent_decision: Optional[AgentDecision]
    retrieved_docs: list
    reranked_docs: list
    answer: str
    guardrail_triggered: bool
    total_latency_ms: float
    tokens_used: int
    cost_usd: float


def run_pipeline(
    query: str,
    query_id: str,
    query_type: str,
    faiss_index: FAISS,
    bm25_data: Tuple,
    config: PipelineConfig,
    ground_truth: Optional[Dict] = None
) -> PipelineOutput:
    """
    Run the full pipeline for a single query.
    """
    total_start = time.time()
    bm25_index, all_chunks = bm25_data

    # ── Step 1: Query Understanding Agent ──────────────────────────────────────
    if config.use_agent:
        agent_decision = classify_and_rewrite(query)
        retrieval_query = agent_decision.rewritten_query
        retrieval_strategy = agent_decision.retrieval_strategy
    else:
        agent_decision = None
        retrieval_query = query
        retrieval_strategy = config.retrieval_strategy

    # ── Step 2: Retrieval ───────────────────────────────────────────────────────
    results, top_score, retrieval_latency = retrieve(
        retrieval_query, faiss_index,
        bm25_index, all_chunks,
        retrieval_strategy, config.top_k
    )

    # ── Step 3: Guardrail check ─────────────────────────────────────────────────
    guardrail_pass = check_guardrail(top_score)

    if not guardrail_pass:
        total_latency = (time.time() - total_start) * 1000
        return PipelineOutput(
            query_id=query_id,
            original_query=query,
            query_type=query_type,
            agent_decision=agent_decision,
            retrieved_docs=[doc for doc, _ in results[:config.final_k]],
            reranked_docs=[],
            answer=(
                f"Insufficient evidence: top similarity score {top_score:.3f} "
                f"below threshold {SIMILARITY_THRESHOLD}."
            ),
            guardrail_triggered=True,
            total_latency_ms=total_latency,
            tokens_used=0,
            cost_usd=0.0
        )

    # ── Step 4: Reranking ───────────────────────────────────────────────────────
    if config.use_reranking:
        reranked_docs, reranker_scores, rerank_latency = rerank_results(
            retrieval_query, results, config.final_k
        )
    else:
        reranked_docs = [doc for doc, _ in results[:config.final_k]]
        rerank_latency = 0.0

    # ── Step 5: Generation ──────────────────────────────────────────────────────
    answer, guardrail_triggered, gen_latency, tokens = generate_answer(
        retrieval_query, reranked_docs, top_score
    )

    total_latency = (time.time() - total_start) * 1000
    cost = calculate_cost(tokens)

    return PipelineOutput(
        query_id=query_id,
        original_query=query,
        query_type=query_type,
        agent_decision=agent_decision,
        retrieved_docs=[doc for doc, _ in results[:config.final_k]],
        reranked_docs=reranked_docs,
        answer=answer,
        guardrail_triggered=guardrail_triggered,
        total_latency_ms=total_latency,
        tokens_used=tokens,
        cost_usd=cost
    )


def run_full_evaluation(
    faiss_index: FAISS,
    bm25_data: Tuple,
    pipeline_config: PipelineConfig,
    ground_truth: Optional[Dict] = None,
    experiment_name: str = "experiment"
) -> ExperimentLogger:
    """
    Run full evaluation across all 10 queries.
    Logs all results. Returns logger for summary analysis.
    """
    logger = ExperimentLogger(experiment_name)

    print(f"\n{'='*60}")
    print(f"RUNNING EVALUATION: {experiment_name}")
    print(f"Config: {pipeline_config.chunking_strategy} × "
          f"{pipeline_config.embedding_model} × "
          f"{pipeline_config.retrieval_strategy}")
    print(f"Agent: {pipeline_config.use_agent} | "
          f"Reranking: {pipeline_config.use_reranking}")
    print(f"{'='*60}\n")

    for q in EVAL_QUERIES:
        print(f"[{q['id']}] {q['query'][:70]}...")

        output = run_pipeline(
            query=q["query"],
            query_id=q["id"],
            query_type=q["type"],
            faiss_index=faiss_index,
            bm25_data=bm25_data,
            config=pipeline_config,
            ground_truth=ground_truth
        )

        # get ground truth for metrics
        gt_chunk_ids = []
        if ground_truth and q["id"] in ground_truth:
            gt_chunk_ids = ground_truth[q["id"]].get("relevant_chunk_ids", [])

        # get retrieved chunk ids
        retrieved_ids = [
            doc.metadata.get("chunk_id", f"chunk_{i}")
            for i, doc in enumerate(output.retrieved_docs)
        ]

        # compute retrieval metrics
        p3 = precision_at_k(retrieved_ids, gt_chunk_ids, k=3) if gt_chunk_ids else -1
        r3 = recall_at_k(retrieved_ids, gt_chunk_ids, k=3) if gt_chunk_ids else -1
        n3 = ndcg_at_k(retrieved_ids, gt_chunk_ids, k=3) if gt_chunk_ids else -1

        # log generation result
        logger.log_generation(GenerationResult(
            query_id=q["id"],
            query_text=q["query"],
            query_type=q["type"],
            answer=output.answer,
            groundedness_score=-1,   # filled in manually during evaluation
            guardrail_triggered=output.guardrail_triggered,
            reranking_used=pipeline_config.use_reranking,
            query_rewriting_used=pipeline_config.use_agent,
            rewritten_query=(
                output.agent_decision.rewritten_query
                if output.agent_decision else q["query"]
            ),
            total_latency_ms=output.total_latency_ms,
            tokens_used=output.tokens_used,
            cost_usd=output.cost_usd
        ))

        print(f"  Answer: {output.answer[:100]}...")
        print(f"  Guardrail: {output.guardrail_triggered} | "
              f"Latency: {output.total_latency_ms:.0f}ms | "
              f"Tokens: {output.tokens_used} | "
              f"Cost: ${output.cost_usd:.5f}")
        if output.agent_decision:
            print(f"  Agent classified as: {output.agent_decision.query_type} → "
                  f"{output.agent_decision.retrieval_strategy}")
        print()

    logger.save()
    return logger
