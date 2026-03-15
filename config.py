from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "data" / "raw"
INDEX_DIR   = BASE_DIR / "indexes"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR    = RESULTS_DIR / "logs"

for d in [DATA_DIR, INDEX_DIR, RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── LLM ──────────────────────────────────────────────────────────────────────
LLM_MODEL       = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0          # deterministic for reproducibility
LLM_MAX_TOKENS  = 512

# ─── Chunking configs ─────────────────────────────────────────────────────────
@dataclass
class ChunkingConfig:
    strategy: str           # "fixed" | "semantic" | "document" | "agentic"
    chunk_size: int = 512   # tokens, used by fixed-size only
    chunk_overlap: int = 50 # tokens, used by fixed-size only
    breakpoint_type: str = "percentile"    # used by semantic only
    breakpoint_amount: float = 95.0        # used by semantic only

CHUNKING_CONFIGS = {
    "fixed":    ChunkingConfig(strategy="fixed",    chunk_size=512, chunk_overlap=50),
    "semantic": ChunkingConfig(strategy="semantic", breakpoint_type="percentile", breakpoint_amount=95.0),
    "document": ChunkingConfig(strategy="document"),   # partial — clean PDFs only
    "agentic":  ChunkingConfig(strategy="agentic"),    # qualitative — 3 docs only
}

# ─── Embedding models ─────────────────────────────────────────────────────────
@dataclass
class EmbeddingConfig:
    name: str           # human-readable label
    model_id: str       # sentence-transformers model id
    dimensions: int
    role: str           # "baseline" | "primary" | "retrieval_experiment"

EMBEDDING_CONFIGS = {
    "minilm": EmbeddingConfig(
        name="MiniLM-L6-v2",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        role="baseline"
    ),
    "bge_base": EmbeddingConfig(
        name="BGE-base-en-v1.5",
        model_id="BAAI/bge-base-en-v1.5",
        dimensions=768,
        role="primary"
    ),
    # "bge_m3": EmbeddingConfig(
    #     name="BGE-M3",
    #     model_id="BAAI/bge-m3",
    #     dimensions=1024,
    #     role="retrieval_experiment"
    # ),
}

# ─── Retrieval configs ────────────────────────────────────────────────────────
@dataclass
class RetrievalConfig:
    strategy: str       # "dense" | "hybrid"
    alpha: float        # 1.0 = pure dense, 0.0 = pure sparse
    top_k: int = 20     # candidates before reranking
    final_k: int = 3    # passed to LLM after reranking

RETRIEVAL_CONFIGS = {
    "dense":         RetrievalConfig(strategy="dense",  alpha=1.00),
    "hybrid_075":    RetrievalConfig(strategy="hybrid", alpha=0.75),
    "hybrid_050":    RetrievalConfig(strategy="hybrid", alpha=0.50),
    "hybrid_025":    RetrievalConfig(strategy="hybrid", alpha=0.25),
}

# ─── Reranking ────────────────────────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_K   = 20     # retrieve this many before reranking
RERANK_FINAL_K = 3      # pass this many to LLM

# ─── Guardrail ────────────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.30   # below this → "insufficient evidence"

# ─── Query types ──────────────────────────────────────────────────────────────
QUERY_TYPES = ["factual", "comparative", "multi_hop", "ambiguous"]

# ─── Evaluation queries ───────────────────────────────────────────────────────
EVAL_QUERIES = [
    {
        "id": "Q1",
        "query": "What percentage reduction in forecast error can FMCG companies achieve using AI-based demand forecasting?",
        "type": "factual",
        "tests": "basic retrieval precision"
    },
    {
        "id": "Q2",
        "query": "Which FMCG companies have implemented generative AI in their supply chain operations?",
        "type": "factual",
        "tests": "proper noun retrieval — sparse signal"
    },
    {
        "id": "Q3",
        "query": "What is the average ROI reported for AI implementations in FMCG procurement?",
        "type": "factual",
        "tests": "numerical figure retrieval"
    },
    {
        "id": "Q4",
        "query": "What are the differences between AI applications in demand forecasting versus inventory management in FMCG?",
        "type": "comparative",
        "tests": "cross-chunk synthesis"
    },
    {
        "id": "Q5",
        "query": "How do the risks of implementing AI in FMCG supply chains differ from the benefits?",
        "type": "comparative",
        "tests": "multi-document synthesis"
    },
    {
        "id": "Q6",
        "query": "Compare the maturity levels of GenAI adoption in logistics versus procurement in consumer goods companies.",
        "type": "comparative",
        "tests": "maturity data across functions"
    },
    {
        "id": "Q7",
        "query": "If AI improves demand forecasting accuracy in FMCG, what is the downstream impact on supplier relationships and procurement costs?",
        "type": "multi_hop",
        "tests": "primary hallucination test"
    },
    {
        "id": "Q8",
        "query": "How does GenAI in warehouse management affect last-mile delivery performance in FMCG supply chains?",
        "type": "multi_hop",
        "tests": "cross-document reasoning"
    },
    {
        "id": "Q9",
        "query": "What are the risks?",
        "type": "ambiguous",
        "tests": "query rewriting rescue test"
    },
    {
        "id": "Q10",
        "query": "How is GCPL using technology?",
        "type": "ambiguous",
        "tests": "company-specific + sparse retrieval + query rewriting"
    },
]
