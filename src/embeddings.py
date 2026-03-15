"""
embeddings.py
Manages all three embedding models.
Enforces the self-consistency rule:
same model for chunking, indexing, and retrieval within each config.
"""

from typing import Dict
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import EMBEDDING_CONFIGS, EmbeddingConfig

# module-level cache — load once, reuse
_embedding_cache: Dict[str, HuggingFaceEmbeddings] = {}


def get_embedding_model(model_key: str) -> HuggingFaceEmbeddings:
    """
    Load and cache an embedding model by key.
    Keys: "minilm" | "bge_base" | "bge_m3"
    """
    if model_key not in EMBEDDING_CONFIGS:
        raise ValueError(
            f"Unknown embedding model key: '{model_key}'. "
            f"Valid keys: {list(EMBEDDING_CONFIGS.keys())}"
        )

    if model_key not in _embedding_cache:
        config: EmbeddingConfig = EMBEDDING_CONFIGS[model_key]
        print(f"Loading embedding model: {config.name} ({config.model_id})")

        # BGE models benefit from normalisation
        encode_kwargs = {"normalize_embeddings": True}

        _embedding_cache[model_key] = HuggingFaceEmbeddings(
            model_name=config.model_id,
            model_kwargs={"device": "cpu"},
            encode_kwargs=encode_kwargs
        )
        print(f"  Loaded: {config.name} | {config.dimensions} dims | role: {config.role}")

    return _embedding_cache[model_key]


def get_all_embedding_models() -> Dict[str, HuggingFaceEmbeddings]:
    """Load all three embedding models. Used for batch indexing."""
    return {key: get_embedding_model(key) for key in EMBEDDING_CONFIGS}


def describe_embedding_choice(model_key: str) -> str:
    """
    Returns the documented reasoning for each embedding model choice.
    Used in documentation generation.
    """
    descriptions = {
        "minilm": (
            "Baseline — all-MiniLM-L6-v2. General semantic similarity training. "
            "Industry default in RAG tutorials and production systems. "
            "Null hypothesis: does retrieval-specific training outperform general similarity training?"
        ),
        "bge_base": (
            "Primary comparison — BGE-base-en-v1.5. Retrieval-optimised via contrastive training "
            "on query-document pairs. Same 768 dimensions as MiniLM variants for clean comparison. "
            "Consistently ranks top on MTEB retrieval subtask. "
            "Single variable tested: training objective only."
        ),
        "bge_m3": (
            "Retrieval experiment model — BGE-M3. Generates dense embeddings (1024 dims) "
            "for semantic retrieval. Used with rank-bm25 for hybrid search. "
            "Powers both sides of the dense vs hybrid comparison from a unified architecture."
        ),
    }
    return descriptions.get(model_key, "No description available.")
