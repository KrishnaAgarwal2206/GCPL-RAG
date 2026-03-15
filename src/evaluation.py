"""
evaluation.py
Evaluation metrics and logging for all 4 layers.
Metrics: precision@3, recall@3, nDCG@3, groundedness score, latency, cost
"""

import json
import csv
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from langchain_core.documents import Document
from config import LOGS_DIR, EVAL_QUERIES


@dataclass
class RetrievalResult:
    query_id: str
    query_text: str
    query_type: str
    chunking_strategy: str
    embedding_model: str
    retrieval_strategy: str
    alpha: float
    retrieved_chunk_ids: List[str]
    relevant_chunk_ids: List[str]   # manually annotated ground truth
    precision_at_3: float
    recall_at_3: float
    ndcg_at_3: float
    top_score: float
    guardrail_triggered: bool
    retrieval_latency_ms: float


@dataclass
class GenerationResult:
    query_id: str
    query_text: str
    query_type: str
    answer: str
    groundedness_score: int     # 1=hallucinated, 2=partial, 3=grounded
    guardrail_triggered: bool
    reranking_used: bool
    query_rewriting_used: bool
    rewritten_query: str
    total_latency_ms: float
    tokens_used: int
    cost_usd: float


# ─── Metrics ───────────────────────────────────────────────────────────────────
def precision_at_k(retrieved: List[str], relevant: List[str], k: int = 3) -> float:
    """Fraction of retrieved@k that are relevant."""
    if not retrieved or not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for r in retrieved_k if r in relevant)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int = 3) -> float:
    """Fraction of relevant items retrieved in top-k."""
    if not retrieved or not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for r in retrieved_k if r in relevant)
    return hits / len(relevant)


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int = 3) -> float:
    """
    Normalised Discounted Cumulative Gain at k.
    Rewards relevant items appearing earlier in the ranking.
    """
    if not retrieved or not relevant:
        return 0.0

    def dcg(results, rel_set, k):
        score = 0.0
        for i, r in enumerate(results[:k]):
            if r in rel_set:
                score += 1.0 / np.log2(i + 2)
        return score

    actual_dcg = dcg(retrieved, set(relevant), k)
    # ideal DCG: all relevant items at top positions
    ideal = sorted([1 if r in set(relevant) else 0 for r in retrieved[:k]], reverse=True)
    ideal_dcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal) if v > 0)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


# ─── Cost calculation ──────────────────────────────────────────────────────────
def calculate_cost(tokens: int, model: str = "gpt-4o-mini") -> float:
    """
    Calculate API cost in USD.
    GPT-4o-mini: $0.15 per 1M input tokens, $0.60 per 1M output tokens
    Using blended rate of ~$0.30 per 1M tokens as approximation.
    """
    rates = {
        "gpt-4o-mini": 0.30 / 1_000_000,
        "gpt-4o": 5.00 / 1_000_000,
    }
    rate = rates.get(model, 0.30 / 1_000_000)
    return tokens * rate


# ─── Ground truth annotation ──────────────────────────────────────────────────
def load_ground_truth(gt_path: Path) -> Dict[str, List[str]]:
    """
    Load manually annotated ground truth.
    Format: {query_id: [chunk_id_1, chunk_id_2, ...]}
    Created after corpus collection — you manually review which chunks
    answer each query and record their chunk_ids.
    """
    if not gt_path.exists():
        print(f"Ground truth file not found at {gt_path}. Run annotation step first.")
        return {}
    with open(gt_path) as f:
        return json.load(f)


def create_ground_truth_template(
    eval_queries: List[Dict],
    output_path: Path
) -> None:
    """
    Create a template JSON file for manual ground truth annotation.
    Fill in chunk_ids after reviewing corpus and running initial retrieval.
    """
    template = {
        q["id"]: {
            "query": q["query"],
            "type": q["type"],
            "relevant_chunk_ids": [],    # fill these in manually
            "notes": ""
        }
        for q in eval_queries
    }
    with open(output_path, "w") as f:
        json.dump(template, f, indent=2)
    print(f"Ground truth template created: {output_path}")
    print("Fill in 'relevant_chunk_ids' for each query after reviewing corpus.")


# ─── Results logging ───────────────────────────────────────────────────────────
class ExperimentLogger:
    """Logs all experiment results to CSV and JSON for analysis."""

    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.retrieval_results: List[RetrievalResult] = []
        self.generation_results: List[GenerationResult] = []
        self.log_path = LOGS_DIR / f"{experiment_name}_{int(time.time())}"
        self.log_path.mkdir(parents=True, exist_ok=True)

    def log_retrieval(self, result: RetrievalResult):
        self.retrieval_results.append(result)

    def log_generation(self, result: GenerationResult):
        self.generation_results.append(result)

    def save(self):
        """Save all results to CSV and JSON."""
        if self.retrieval_results:
            df = pd.DataFrame([asdict(r) for r in self.retrieval_results])
            df.to_csv(self.log_path / "retrieval_results.csv", index=False)

        if self.generation_results:
            df = pd.DataFrame([asdict(r) for r in self.generation_results])
            df.to_csv(self.log_path / "generation_results.csv", index=False)

        print(f"Results saved to {self.log_path}")

    def print_summary_table(self):
        """Print a formatted summary table for each config."""
        if not self.retrieval_results:
            print("No results to display.")
            return

        df = pd.DataFrame([asdict(r) for r in self.retrieval_results])

        print("\n" + "="*80)
        print(f"EXPERIMENT: {self.experiment_name}")
        print("="*80)

        # group by chunking + embedding + retrieval strategy
        group_cols = ["chunking_strategy", "embedding_model", "retrieval_strategy"]
        summary = df.groupby(group_cols).agg(
            precision_at_3=("precision_at_3", "mean"),
            recall_at_3=("recall_at_3", "mean"),
            ndcg_at_3=("ndcg_at_3", "mean"),
            avg_latency_ms=("retrieval_latency_ms", "mean"),
            n_queries=("query_id", "count")
        ).round(3)

        print(summary.to_string())
        print("="*80)

    def print_query_type_breakdown(self):
        """Show performance broken down by query type — key failure analysis."""
        if not self.retrieval_results:
            return

        df = pd.DataFrame([asdict(r) for r in self.retrieval_results])

        print("\n" + "="*80)
        print("PERFORMANCE BY QUERY TYPE — LLM FAILURE ANALYSIS")
        print("="*80)

        breakdown = df.groupby(["query_type", "retrieval_strategy"]).agg(
            precision_at_3=("precision_at_3", "mean"),
            recall_at_3=("recall_at_3", "mean"),
        ).round(3)

        print(breakdown.to_string())
        print("="*80)
        print("\nInterpretation guide:")
        print("  factual    → high precision expected → if low, retrieval is broken")
        print("  comparative → medium precision expected → tests cross-chunk synthesis")
        print("  multi_hop  → low precision expected → primary hallucination risk zone")
        print("  ambiguous  → improves with query rewriting → shows agent value")


# ─── Ablation table ────────────────────────────────────────────────────────────
def build_ablation_table(layer_results: Dict) -> pd.DataFrame:
    """
    Build the 4-layer progressive ablation table.
    Shows contribution of each component to precision@3.

    layer_results format:
    {
        "baseline":       {"precision": X, "latency": Y, "cost": Z},
        "best_retrieval": {"precision": X, "latency": Y, "cost": Z},
        "plus_reranking": {"precision": X, "latency": Y, "cost": Z},
        "full_stack":     {"precision": X, "latency": Y, "cost": Z},
    }
    """
    rows = []
    prev_precision = None

    labels = {
        "baseline":       "Layer 1 — Baseline (fixed-size + MiniLM + dense)",
        "best_chunking":  "Layer 1b — Best chunking + embedding config",
        "best_retrieval": "Layer 2 — + Best retrieval method",
        "plus_reranking": "Layer 3 — + Reranking",
        "full_stack":     "Layer 4 — + Query agent + guardrail",
    }

    for key, data in layer_results.items():
        precision = data.get("precision", 0)
        delta = (
            f"+{(precision - prev_precision):.3f}"
            if prev_precision is not None
            else "—"
        )
        rows.append({
            "Configuration": labels.get(key, key),
            "Precision@3": f"{precision:.3f}",
            "Δ vs previous": delta,
            "Avg latency (ms)": f"{data.get('latency', 0):.0f}",
            "Avg cost/query ($)": f"{data.get('cost', 0):.5f}",
        })
        prev_precision = precision

    return pd.DataFrame(rows)
