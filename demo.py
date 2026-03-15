"""
demo.py
Live demo walkthrough script.
Shows the full pipeline end-to-end for 5-10 minute demo video.

Run after all experiments are complete.
Usage: python demo.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from config import LOGS_DIR
from src.indexing import load_index, load_bm25_index
from src.agent import classify_and_rewrite
from src.retrieval import retrieve, check_guardrail
from src.reranking import rerank_results
from src.generation import generate_answer

# ── SET BASED ON EXPERIMENT RESULTS ───────────────────────────────────────────
BEST_CHUNKING  = "document"
BEST_EMBEDDING = "minilm"
BEST_STRATEGY  = "dense"
# ──────────────────────────────────────────────────────────────────────────────

DEMO_QUERIES = [
    # factual — expected to work well
    "What percentage reduction in forecast error can FMCG companies achieve using AI?",
    # company-specific — tests sparse retrieval + query rewriting
    "How is GCPL using technology?",
    # ambiguous — tests query rewriting rescue
    "What are the risks?",
    # multi-hop — expected hallucination case
    "If AI improves demand forecasting, what happens to supplier costs downstream?",
]


def run_demo():
    print("\n" + "="*70)
    print("AGENTIC RAG RESEARCH ASSISTANT — GenAI in FMCG Supply Chains")
    print("="*70)

    print(f"\nLoading indexes ({BEST_CHUNKING} × {BEST_EMBEDDING})...")
    faiss_index = load_index(BEST_CHUNKING, BEST_EMBEDDING)
    bm25_index, all_chunks = load_bm25_index(BEST_CHUNKING)
    print("Indexes loaded.\n")

    for i, query in enumerate(DEMO_QUERIES, 1):
        print("\n" + "─"*70)
        print(f"QUERY {i}: {query}")
        print("─"*70)

        # Step 1: Agent
        print("\n[Agent] Classifying and rewriting query...")
        decision = classify_and_rewrite(query)
        print(f"  Query type:      {decision.query_type}")
        print(f"  Rewritten query: {decision.rewritten_query}")
        print(f"  Retrieval route: {decision.retrieval_strategy} (α={decision.alpha})")
        print(f"  Reasoning:       {decision.reasoning}")

        # Step 2: Retrieval
        print(f"\n[Retrieval] Running {decision.retrieval_strategy}...")
        results, top_score, latency = retrieve(
            decision.rewritten_query,
            faiss_index, bm25_index, all_chunks,
            decision.retrieval_strategy, top_k=20
        )
        print(f"  Top similarity score: {top_score:.3f}")
        print(f"  Retrieval latency:    {latency:.0f}ms")

        # Step 3: Guardrail
        if not check_guardrail(top_score):
            print("\n[Guardrail] ⚠ TRIGGERED — insufficient evidence")
            print("  Response: Insufficient evidence. Please refine your query.")
            continue
        print(f"\n[Guardrail] ✓ Passed (score {top_score:.3f} ≥ threshold)")

        # Step 4: Show top-3 retrieved chunks
        print("\n[Retrieved chunks — before reranking]")
        for j, (doc, score) in enumerate(results[:3]):
            source = doc.metadata.get("source", "unknown")
            print(f"  [{j+1}] {source} | score={score:.3f}")
            print(f"       {doc.page_content[:120]}...")

        # Step 5: Reranking
        print("\n[Reranking] Cross-encoder reranking top-20 → top-3...")
        reranked_docs, scores, rerank_latency = rerank_results(
            decision.rewritten_query, results, top_k=3
        )
        print(f"  Reranking latency: {rerank_latency:.0f}ms")
        print("\n[Retrieved chunks — after reranking]")
        for j, (doc, score) in enumerate(zip(reranked_docs, scores)):
            source = doc.metadata.get("source", "unknown")
            print(f"  [{j+1}] {source} | reranker score={score:.3f}")
            print(f"       {doc.page_content[:120]}...")

        # Step 6: Generation
        print("\n[Generation] Generating grounded answer...")
        answer, triggered, gen_latency, tokens = generate_answer(
            decision.rewritten_query, reranked_docs, top_score
        )
        print(f"  Generation latency: {gen_latency:.0f}ms | Tokens: {tokens}")
        print(f"\n[Answer]\n{answer}")

        input("\n  Press Enter for next query...")


if __name__ == "__main__":
    run_demo()
