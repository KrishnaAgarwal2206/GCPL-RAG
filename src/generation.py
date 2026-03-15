"""
generation.py
LLM answer generation with hallucination guardrail.
Model: GPT-4o-mini
Guardrail: if top retrieval score below threshold → return "insufficient evidence"

Covers brief requirement: "Understand how LLMs fail"
"""

import time
from typing import List, Tuple, Optional

from langchain_core.documents import Document
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, SIMILARITY_THRESHOLD

client = OpenAI()

GENERATION_PROMPT = """You are a research assistant specialising in GenAI applications in FMCG supply chains.
Answer the question using ONLY the provided context chunks.
If the context does not contain sufficient information to answer, say "The provided documents do not contain sufficient information to answer this question."
Do not use any knowledge outside the provided context.
Be specific and cite which part of the context supports your answer.

Context:
{context}

Question: {question}

Answer:"""


def format_context(docs: List[Document]) -> str:
    """Format retrieved documents into a context string for the LLM."""
    context_parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[Source {i+1}: {source}, p.{page}]\n{doc.page_content}"
        )
    return "\n\n".join(context_parts)


def generate_answer(
    query: str,
    docs: List[Document],
    top_score: float,
    guardrail_threshold: float = SIMILARITY_THRESHOLD
) -> Tuple[str, bool, float, int]:
    """
    Generate an answer from retrieved context.
    Returns (answer, guardrail_triggered, latency_ms, tokens_used).

    guardrail_triggered=True means the guardrail fired and
    we returned "insufficient evidence" instead of generating.
    This is a key finding for LLM failure analysis.
    """
    # guardrail check
    if top_score < guardrail_threshold:
        return (
            "Insufficient evidence: retrieved context confidence below threshold. "
            f"Top similarity score: {top_score:.3f} (threshold: {guardrail_threshold}). "
            "Please refine your query or check if this topic is covered in the corpus.",
            True,  # guardrail triggered
            0.0,
            0
        )

    context = format_context(docs)
    prompt = GENERATION_PROMPT.format(context=context, question=query)

    start = time.time()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS
    )
    latency_ms = (time.time() - start) * 1000

    answer = response.choices[0].message.content.strip()
    tokens_used = response.usage.total_tokens

    return answer, False, latency_ms, tokens_used


def score_groundedness(answer: str, docs: List[Document]) -> int:
    """
    Score answer groundedness on a 1-3 scale.
    1 = hallucinated (answer not supported by context)
    2 = partially grounded (some claims from context, some hallucinated)
    3 = fully grounded (all claims traceable to context)

    This is a manual evaluation step — returns -1 as placeholder.
    Actual scores are filled in during evaluation.
    """
    # placeholder — manual scoring done in evaluation.py
    return -1

def calculate_cost(tokens: int, model: str = "gpt-4o-mini") -> float:
    rates = {
        "gpt-4o-mini": 0.30 / 1_000_000,
        "gpt-4o": 5.00 / 1_000_000,
    }
    rate = rates.get(model, 0.30 / 1_000_000)
    return tokens * rate