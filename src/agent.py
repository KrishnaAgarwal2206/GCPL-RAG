"""
agent.py
Query Understanding Agent — the agentic layer of the pipeline.
Three responsibilities:
  1. Classify query type: factual | comparative | multi_hop | ambiguous
  2. Rewrite query for retrieval optimisation
  3. Route to retrieval strategy based on query complexity

This covers:
  - Brief requirement: "Understand agentic AI patterns"
  - Bonus requirement: "Query rewriting"
  - Enables query-type failure analysis in evaluation
"""

import json
import time
from typing import Dict, Tuple
from dataclasses import dataclass

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

from config import LLM_MODEL, QUERY_TYPES, RETRIEVAL_CONFIGS

client = OpenAI()


@dataclass
class AgentDecision:
    original_query: str
    query_type: str          # factual | comparative | multi_hop | ambiguous
    rewritten_query: str     # optimised for retrieval
    retrieval_strategy: str  # key into RETRIEVAL_CONFIGS
    alpha: float             # fusion weight for hybrid search
    reasoning: str           # agent's explanation — logged for analysis
    latency_ms: float        # time taken by agent


# ─── Classification + rewriting prompt ────────────────────────────────────────
AGENT_PROMPT = """You are a query understanding agent for a RAG system over FMCG supply chain documents.

Given a user query, you must:
1. Classify it into one of: factual, comparative, multi_hop, ambiguous
2. Rewrite it to be more specific and retrieval-friendly
3. Select a retrieval strategy

Query type definitions:
- factual: single specific answer exists in one document chunk
- comparative: requires synthesising information from multiple chunks
- multi_hop: requires connecting information across chunks where the link is not obvious
- ambiguous: underspecified, multiple valid interpretations exist

Retrieval strategy rules:
- factual → "dense" (semantic similarity sufficient for specific facts)
- comparative → "hybrid_075" (slight keyword boost helps find domain terms)
- multi_hop → "hybrid_050" (balanced — needs both semantic and keyword signal)
- ambiguous → "hybrid_025" (sparse-dominant — rewritten query needs keyword grounding)

Return ONLY a JSON object with these exact keys:
{{
  "query_type": "factual|comparative|multi_hop|ambiguous",
  "rewritten_query": "the optimised retrieval query",
  "retrieval_strategy": "dense|hybrid_075|hybrid_050|hybrid_025",
  "alpha": 1.0|0.75|0.50|0.25,
  "reasoning": "brief explanation of classification and rewriting decision"
}}

User query: {query}"""


def classify_and_rewrite(query: str) -> AgentDecision:
    """
    Core agent function.
    Classifies query type, rewrites for retrieval, selects strategy.
    """
    start = time.time()

    prompt = AGENT_PROMPT.format(query=query)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300
    )

    raw = response.choices[0].message.content.strip()
    # clean JSON fences if present
    raw = raw.replace("```json", "").replace("```", "").strip()

    latency_ms = (time.time() - start) * 1000

    try:
        parsed = json.loads(raw)
        return AgentDecision(
            original_query=query,
            query_type=parsed["query_type"],
            rewritten_query=parsed["rewritten_query"],
            retrieval_strategy=parsed["retrieval_strategy"],
            alpha=float(parsed["alpha"]),
            reasoning=parsed["reasoning"],
            latency_ms=latency_ms
        )
    except (json.JSONDecodeError, KeyError) as e:
        # fallback: treat as factual, use original query, dense retrieval
        print(f"  Agent parsing failed: {e}. Falling back to dense retrieval.")
        return AgentDecision(
            original_query=query,
            query_type="factual",
            rewritten_query=query,
            retrieval_strategy="dense",
            alpha=1.0,
            reasoning=f"Fallback due to parsing error: {e}",
            latency_ms=latency_ms
        )


def run_agent_on_eval_queries(eval_queries: list) -> Dict[str, AgentDecision]:
    """
    Run the agent on all evaluation queries.
    Returns dict keyed by query ID.
    Used to pre-compute agent decisions before running retrieval experiments.
    """
    print("\n" + "="*60)
    print("QUERY UNDERSTANDING AGENT — PROCESSING EVAL QUERIES")
    print("="*60)

    decisions = {}
    for q in eval_queries:
        print(f"\n[{q['id']}] {q['query'][:60]}...")
        decision = classify_and_rewrite(q["query"])
        decisions[q["id"]] = decision

        print(f"  Type:      {decision.query_type} (expected: {q['type']})")
        print(f"  Rewritten: {decision.rewritten_query[:80]}")
        print(f"  Strategy:  {decision.retrieval_strategy} (alpha={decision.alpha})")
        print(f"  Reasoning: {decision.reasoning[:100]}")
        print(f"  Latency:   {decision.latency_ms:.0f}ms")

        # flag if agent classification differs from pre-defined type
        if decision.query_type != q["type"]:
            print(f"  ⚠ Classification mismatch — expected {q['type']}, got {decision.query_type}")

    return decisions
