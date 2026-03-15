"""
run_chunking_exp.py
Layer 1 experiment: chunking strategy × embedding model comparison.
Tests: fixed-size vs semantic vs document-based × MiniLM vs BGE-base
Metric: precision@3, recall@3 on all 10 evaluation queries.

Run this first — results determine best chunking + embedding config
which feeds into Layer 2 (retrieval experiment).

Usage: python experiments/run_chunking_exp.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import json
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

from config import EVAL_QUERIES, EMBEDDING_CONFIGS, INDEX_DIR, LOGS_DIR
from src.ingestion import run_all_chunking_strategies
from src.indexing import build_all_indexes, load_index, load_bm25_index
from src.embeddings import get_embedding_model
from src.retrieval import dense_retrieval
from src.evaluation import (
    ExperimentLogger, RetrievalResult,
    precision_at_k, recall_at_k, ndcg_at_k,
    create_ground_truth_template
)


def run_layer1_experiment(
    ground_truth_path: Path = LOGS_DIR / "ground_truth.json",
    force_rebuild: bool = False
):
    print("\n" + "="*60)
    print("LAYER 1 EXPERIMENT: CHUNKING × EMBEDDING COMPARISON")
    print("="*60)

    # ── Step 1: Build all chunks and indexes ───────────────────────────────────
    print("\n[1] Running chunking strategies...")
    chunked_data = run_all_chunking_strategies()

    print("\n[2] Building indexes...")
    all_indexes = build_all_indexes(chunked_data, force_rebuild=force_rebuild)

    # ── Step 2: Create ground truth template if needed ─────────────────────────
    if not ground_truth_path.exists():
        create_ground_truth_template(EVAL_QUERIES, ground_truth_path)
        print(f"\n⚠ Ground truth template created at {ground_truth_path}")
        print("Fill in relevant_chunk_ids for each query before running metrics.")
        print("For now, running retrieval only — metrics will be 0 without ground truth.")

    # load ground truth (empty dict if not annotated yet)
    ground_truth = {}
    if ground_truth_path.exists():
        with open(ground_truth_path) as f:
            raw_gt = json.load(f)
            ground_truth = {
                qid: data.get("relevant_chunk_ids", [])
                for qid, data in raw_gt.items()
            }

    # ── Step 3: Run retrieval for each chunking × embedding combination ────────
    logger = ExperimentLogger("layer1_chunking_embedding")
    results_summary = []

    chunking_strategies = ["fixed", "semantic", "document"]
    embedding_keys = ["minilm", "bge_base"]  # bge_m3 used in layer 2

    for chunking in chunking_strategies:
        if chunking not in all_indexes:
            print(f"Skipping {chunking} — not in indexes")
            continue

        bm25_data = all_indexes[chunking]["bm25"]
        chunks = all_indexes[chunking]["chunks"]

        for emb_key in embedding_keys:
            faiss_index = all_indexes[chunking]["faiss"].get(emb_key)
            if faiss_index is None:
                continue

            print(f"\n[{chunking} × {emb_key}] Running {len(EVAL_QUERIES)} queries...")

            config_results = {"chunking": chunking, "embedding": emb_key}
            precisions, recalls, ndcgs = [], [], []

            for q in EVAL_QUERIES:
                results, top_score, latency = dense_retrieval.__wrapped__(
                    q["query"], faiss_index, top_k=20
                ) if hasattr(dense_retrieval, '__wrapped__') else (
                    faiss_index.similarity_search_with_score(q["query"], k=20), 0.0, 0.0
                )

                # simple dense retrieval for layer 1
                retrieved_docs = faiss_index.similarity_search_with_score(q["query"], k=3)
                retrieved_ids = [
                    doc.metadata.get("chunk_id", f"{chunking}_{i}")
                    for i, (doc, _) in enumerate(retrieved_docs)
                ]
                gt = ground_truth.get(q["id"], [])

                p3 = precision_at_k(retrieved_ids, gt, k=3)
                r3 = recall_at_k(retrieved_ids, gt, k=3)
                n3 = ndcg_at_k(retrieved_ids, gt, k=3)

                precisions.append(p3)
                recalls.append(r3)
                ndcgs.append(n3)

                logger.log_retrieval(RetrievalResult(
                    query_id=q["id"],
                    query_text=q["query"],
                    query_type=q["type"],
                    chunking_strategy=chunking,
                    embedding_model=emb_key,
                    retrieval_strategy="dense",
                    alpha=1.0,
                    retrieved_chunk_ids=retrieved_ids,
                    relevant_chunk_ids=gt,
                    precision_at_3=p3,
                    recall_at_3=r3,
                    ndcg_at_3=n3,
                    top_score=float(retrieved_docs[0][1]) if retrieved_docs else 0.0,
                    guardrail_triggered=False,
                    retrieval_latency_ms=0.0
                ))

            avg_p = sum(precisions) / len(precisions)
            avg_r = sum(recalls) / len(recalls)
            avg_n = sum(ndcgs) / len(ndcgs)

            print(f"  precision@3: {avg_p:.3f} | recall@3: {avg_r:.3f} | nDCG@3: {avg_n:.3f}")
            results_summary.append({
                "chunking": chunking,
                "embedding": emb_key,
                "precision@3": round(avg_p, 3),
                "recall@3": round(avg_r, 3),
                "nDCG@3": round(avg_n, 3)
            })

    # ── Step 4: Print summary ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("LAYER 1 RESULTS SUMMARY")
    print("="*60)
    df = pd.DataFrame(results_summary)
    print(df.to_string(index=False))

    # identify best config for layer 2
    if results_summary:
        best = max(results_summary, key=lambda x: x["precision@3"])
        print(f"\n→ Best config: {best['chunking']} × {best['embedding']}")
        print(f"  Precision@3: {best['precision@3']}")
        print(f"  Use this config for Layer 2 retrieval experiment.")

    logger.save()
    logger.print_query_type_breakdown()
    return results_summary


if __name__ == "__main__":
    run_layer1_experiment()
