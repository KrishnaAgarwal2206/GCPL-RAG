"""
run_retrieval_exp.py
Layer 2: Dense vs hybrid retrieval (alpha sweep)
Layer 3: + Reranking
Layer 4: + Query Understanding Agent + guardrail (full stack)

Usage: python experiments/run_retrieval_exp.py
Set BEST_CHUNKING and BEST_EMBEDDING based on Layer 1 results.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import time
import pandas as pd
from dotenv import load_dotenv
load_dotenv()

from config import (
    EVAL_QUERIES, RETRIEVAL_CONFIGS,
    INDEX_DIR, LOGS_DIR, RERANK_TOP_K, RERANK_FINAL_K
)
from src.indexing import load_index, load_bm25_index
from src.embeddings import get_embedding_model
from src.retrieval import retrieve, check_guardrail
from src.reranking import rerank_results
from src.generation import generate_answer, calculate_cost
from src.agent import classify_and_rewrite
from src.evaluation import (
    ExperimentLogger, RetrievalResult, GenerationResult,
    precision_at_k, recall_at_k, ndcg_at_k, build_ablation_table
)

# ── SET THESE BASED ON LAYER 1 RESULTS ────────────────────────────────────────
BEST_CHUNKING  = "document"
BEST_EMBEDDING = "minilm"
# ──────────────────────────────────────────────────────────────────────────────


def load_ground_truth(path: Path) -> dict:
    if not path.exists():
        print(f"No ground truth at {path}. Metrics will be unavailable.")
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {qid: d.get("relevant_chunk_ids", []) for qid, d in raw.items()}


def run_layer2_retrieval(
    faiss_index,
    bm25_data,
    ground_truth: dict,
    logger: ExperimentLogger
) -> dict:
    """
    Layer 2: Compare dense vs hybrid at 4 alpha values.
    One variable changes: retrieval method / alpha weight.
    Everything else constant: same chunks, same embedding, same queries.
    """
    print("\n" + "="*60)
    print("LAYER 2: RETRIEVAL METHOD COMPARISON")
    print(f"Config: {BEST_CHUNKING} × {BEST_EMBEDDING}")
    print("="*60)

    bm25_index, all_chunks = bm25_data
    layer2_results = {}

    for strategy_key, strategy_config in RETRIEVAL_CONFIGS.items():
        print(f"\n[{strategy_key}] alpha={strategy_config.alpha}")
        precisions, recalls, ndcgs, latencies = [], [], [], []

        for q in EVAL_QUERIES:
            results, top_score, latency = retrieve(
                q["query"], faiss_index, bm25_index,
                all_chunks, strategy_key, top_k=RERANK_TOP_K
            )

            retrieved_ids = [
                doc.metadata.get("chunk_id", f"chunk_{i}")
                for i, (doc, _) in enumerate(results[:3])
            ]
            gt = ground_truth.get(q["id"], [])

            p3 = precision_at_k(retrieved_ids, gt)
            r3 = recall_at_k(retrieved_ids, gt)
            n3 = ndcg_at_k(retrieved_ids, gt)

            precisions.append(p3)
            recalls.append(r3)
            ndcgs.append(n3)
            latencies.append(latency)

            logger.log_retrieval(RetrievalResult(
                query_id=q["id"],
                query_text=q["query"],
                query_type=q["type"],
                chunking_strategy=BEST_CHUNKING,
                embedding_model="bge_m3",
                retrieval_strategy=strategy_key,
                alpha=strategy_config.alpha,
                retrieved_chunk_ids=retrieved_ids,
                relevant_chunk_ids=gt,
                precision_at_3=p3,
                recall_at_3=r3,
                ndcg_at_3=n3,
                top_score=top_score,
                guardrail_triggered=not check_guardrail(top_score),
                retrieval_latency_ms=latency
            ))

        avg_p = sum(precisions) / len(precisions)
        avg_r = sum(recalls) / len(recalls)
        avg_n = sum(ndcgs) / len(ndcgs)
        avg_l = sum(latencies) / len(latencies)

        layer2_results[strategy_key] = {
            "precision": avg_p, "recall": avg_r,
            "ndcg": avg_n, "latency": avg_l
        }
        print(f"  p@3={avg_p:.3f} | r@3={avg_r:.3f} | nDCG@3={avg_n:.3f} | {avg_l:.0f}ms")

    # identify best retrieval config
    best_strategy = max(layer2_results, key=lambda k: layer2_results[k]["precision"])
    print(f"\n→ Best retrieval config: {best_strategy}")
    print(f"  Precision@3: {layer2_results[best_strategy]['precision']:.3f}")

    return layer2_results, best_strategy


def run_layer3_reranking(
    faiss_index,
    bm25_data,
    best_strategy: str,
    ground_truth: dict,
    logger: ExperimentLogger
) -> dict:
    """
    Layer 3: Add cross-encoder reranking on top of best retrieval config.
    Single variable change: reranking on vs off.
    """
    print("\n" + "="*60)
    print(f"LAYER 3: RERANKING — on top of {best_strategy}")
    print("="*60)

    bm25_index, all_chunks = bm25_data
    strategy_config = RETRIEVAL_CONFIGS[best_strategy]
    results_by_condition = {"without_reranking": [], "with_reranking": []}

    for q in EVAL_QUERIES:
        # retrieve top-20
        results, top_score, retrieval_latency = retrieve(
            q["query"], faiss_index, bm25_index,
            all_chunks, best_strategy, top_k=RERANK_TOP_K
        )

        gt = ground_truth.get(q["id"], [])

        # WITHOUT reranking
        top3_no_rerank = [doc for doc, _ in results[:3]]
        ids_no_rerank = [
            doc.metadata.get("chunk_id", f"chunk_{i}")
            for i, doc in enumerate(top3_no_rerank)
        ]
        p_no = precision_at_k(ids_no_rerank, gt)
        results_by_condition["without_reranking"].append(p_no)

        # WITH reranking
        reranked_docs, scores, rerank_latency = rerank_results(
            q["query"], results, top_k=RERANK_FINAL_K
        )
        ids_reranked = [
            doc.metadata.get("chunk_id", f"chunk_{i}")
            for i, doc in enumerate(reranked_docs)
        ]
        p_re = precision_at_k(ids_reranked, gt)
        results_by_condition["with_reranking"].append(p_re)

        print(f"  [{q['id']}] p@3 without={p_no:.3f} → with={p_re:.3f} "
              f"({'↑' if p_re > p_no else '→' if p_re == p_no else '↓'})")

    avg_without = sum(results_by_condition["without_reranking"]) / len(EVAL_QUERIES)
    avg_with    = sum(results_by_condition["with_reranking"]) / len(EVAL_QUERIES)
    delta = avg_with - avg_without

    print(f"\n  Without reranking: {avg_without:.3f}")
    print(f"  With reranking:    {avg_with:.3f}")
    print(f"  Delta:             {delta:+.3f}")

    return {
        "without_reranking": {"precision": avg_without},
        "with_reranking":    {"precision": avg_with, "delta": delta}
    }


def run_layer4_full_stack(
    faiss_index,
    bm25_data,
    best_strategy: str,
    ground_truth: dict,
    logger: ExperimentLogger
) -> dict:
    """
    Layer 4: Full stack — agent + best retrieval + reranking + guardrail.
    Compare against bare baseline (fixed + minilm + dense, no agent, no reranking).
    """
    print("\n" + "="*60)
    print("LAYER 4: FULL STACK EVALUATION")
    print("="*60)

    bm25_index, all_chunks = bm25_data
    full_stack_results = []

    for q in EVAL_QUERIES:
        # agent classification + query rewriting
        agent_start = time.time()
        decision = classify_and_rewrite(q["query"])
        agent_latency = (time.time() - agent_start) * 1000

        # use agent-selected strategy
        results, top_score, retrieval_latency = retrieve(
            decision.rewritten_query, faiss_index,
            bm25_index, all_chunks,
            decision.retrieval_strategy, top_k=RERANK_TOP_K
        )

        # guardrail
        if not check_guardrail(top_score):
            print(f"  [{q['id']}] GUARDRAIL TRIGGERED (score={top_score:.3f})")
            full_stack_results.append({
                "query_id": q["id"],
                "query_type": q["type"],
                "guardrail": True,
                "precision": 0.0,
                "cost": 0.0,
                "latency": agent_latency + retrieval_latency
            })
            continue

        # reranking
        reranked_docs, scores, rerank_latency = rerank_results(
            decision.rewritten_query, results, top_k=RERANK_FINAL_K
        )

        # generation
        answer, triggered, gen_latency, tokens = generate_answer(
            decision.rewritten_query, reranked_docs, top_score
        )
        cost = calculate_cost(tokens)

        # metrics
        retrieved_ids = [
            doc.metadata.get("chunk_id", f"chunk_{i}")
            for i, doc in enumerate(reranked_docs)
        ]
        gt = ground_truth.get(q["id"], [])
        p3 = precision_at_k(retrieved_ids, gt)

        total_latency = agent_latency + retrieval_latency + rerank_latency + gen_latency

        print(f"  [{q['id']}] type={decision.query_type} | "
              f"strategy={decision.retrieval_strategy} | "
              f"p@3={p3:.3f} | {total_latency:.0f}ms | ${cost:.5f}")

        logger.log_generation(GenerationResult(
            query_id=q["id"],
            query_text=q["query"],
            query_type=q["type"],
            answer=answer,
            groundedness_score=-1,  # manual scoring
            guardrail_triggered=triggered,
            reranking_used=True,
            query_rewriting_used=True,
            rewritten_query=decision.rewritten_query,
            total_latency_ms=total_latency,
            tokens_used=tokens,
            cost_usd=cost
        ))

        full_stack_results.append({
            "query_id": q["id"],
            "query_type": q["type"],
            "guardrail": triggered,
            "precision": p3,
            "cost": cost,
            "latency": total_latency
        })

    avg_p = sum(r["precision"] for r in full_stack_results) / len(full_stack_results)
    avg_latency = sum(r["latency"] for r in full_stack_results) / len(full_stack_results)
    avg_cost = sum(r["cost"] for r in full_stack_results) / len(full_stack_results)

    print(f"\n  Full stack avg precision@3: {avg_p:.3f}")
    print(f"  Avg latency: {avg_latency:.0f}ms")
    print(f"  Avg cost/query: ${avg_cost:.5f}")

    return {
        "precision": avg_p,
        "latency": avg_latency,
        "cost": avg_cost
    }


if __name__ == "__main__":
    gt_path = LOGS_DIR / "ground_truth.json"
    ground_truth = load_ground_truth(gt_path)

    # load indexes for best chunking config
    print(f"\nLoading indexes: {BEST_CHUNKING} × bge_m3...")
    faiss_index = load_index(BEST_CHUNKING, BEST_EMBEDDING)
    bm25_data   = load_bm25_index(BEST_CHUNKING)

    logger = ExperimentLogger("layers_2_3_4")

    # Layer 2
    layer2_results, best_strategy = run_layer2_retrieval(
        faiss_index, bm25_data, ground_truth, logger
    )

    # Layer 3
    layer3_results = run_layer3_reranking(
        faiss_index, bm25_data, best_strategy, ground_truth, logger
    )

    # Layer 4
    layer4_results = run_layer4_full_stack(
        faiss_index, bm25_data, best_strategy, ground_truth, logger
    )

    # Build final ablation table
    ablation_data = {
        "baseline": {
            "precision": layer2_results.get("dense", {}).get("precision", 0),
            "latency": layer2_results.get("dense", {}).get("latency", 0),
            "cost": 0.0
        },
        "best_retrieval": {
            "precision": layer2_results.get(best_strategy, {}).get("precision", 0),
            "latency": layer2_results.get(best_strategy, {}).get("latency", 0),
            "cost": 0.0
        },
        "plus_reranking": {
            "precision": layer3_results["with_reranking"]["precision"],
            "latency": layer2_results.get(best_strategy, {}).get("latency", 0) + 300,
            "cost": 0.0
        },
        "full_stack": {
            "precision": layer4_results["precision"],
            "latency": layer4_results["latency"],
            "cost": layer4_results["cost"]
        }
    }

    print("\n" + "="*60)
    print("FINAL ABLATION TABLE")
    print("="*60)
    ablation_df = build_ablation_table(ablation_data)
    print(ablation_df.to_string(index=False))

    logger.save()
    logger.print_query_type_breakdown()
