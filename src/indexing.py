"""
indexing.py
Builds and saves FAISS indexes for all experiment configurations.
One index per chunking_strategy × embedding_model combination.
Also builds BM25 index for hybrid retrieval.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from config import INDEX_DIR, EMBEDDING_CONFIGS
from src.embeddings import get_embedding_model


def get_index_path(chunking_strategy: str, embedding_key: str) -> Path:
    """Consistent naming for saved indexes."""
    return INDEX_DIR / f"{chunking_strategy}_{embedding_key}"


def get_bm25_path(chunking_strategy: str) -> Path:
    """Path for saved BM25 index."""
    return INDEX_DIR / f"{chunking_strategy}_bm25.pkl"


def build_faiss_index(
    chunks: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    chunking_strategy: str,
    embedding_key: str,
    force_rebuild: bool = False
) -> FAISS:
    """
    Build and save a FAISS index for a given chunking × embedding config.
    Loads from disk if already built (unless force_rebuild=True).
    """
    index_path = get_index_path(chunking_strategy, embedding_key)

    if index_path.exists() and not force_rebuild:
        print(f"Loading existing index: {index_path.name}")
        return FAISS.load_local(
            str(index_path),
            embedding_model,
            allow_dangerous_deserialization=True
        )

    print(f"Building FAISS index: {chunking_strategy} × {embedding_key} ({len(chunks)} chunks)...")
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    vectorstore.save_local(str(index_path))
    print(f"  Saved to {index_path}")
    return vectorstore


def build_bm25_index(
    chunks: List[Document],
    chunking_strategy: str,
    force_rebuild: bool = False
) -> Tuple[BM25Okapi, List[Document]]:
    """
    Build and save a BM25 index for keyword/sparse retrieval.
    Used as the sparse component in hybrid search.
    Returns (bm25_index, chunks) — chunks needed to map scores back to documents.
    """
    bm25_path = get_bm25_path(chunking_strategy)

    if bm25_path.exists() and not force_rebuild:
        print(f"Loading existing BM25 index: {bm25_path.name}")
        with open(bm25_path, "rb") as f:
            return pickle.load(f)

    print(f"Building BM25 index for: {chunking_strategy} ({len(chunks)} chunks)...")
    tokenized = [doc.page_content.lower().split() for doc in chunks]
    bm25 = BM25Okapi(tokenized)

    with open(bm25_path, "wb") as f:
        pickle.dump((bm25, chunks), f)
    print(f"  BM25 index saved to {bm25_path}")
    return bm25, chunks


def build_all_indexes(
    chunked_data: Dict[str, List[Document]],
    force_rebuild: bool = False
) -> Dict[str, Dict]:
    """
    Build all FAISS + BM25 indexes for every chunking × embedding combination.

    Returns nested dict:
    {
        "fixed": {
            "faiss": {"minilm": FAISS, "bge_base": FAISS, "bge_m3": FAISS},
            "bm25": (BM25Okapi, chunks),
            "chunks": List[Document]
        },
        ...
    }
    """
    print("\n" + "="*60)
    print("BUILDING ALL INDEXES")
    print("="*60)

    all_indexes = {}

    for chunking_strategy, chunks in chunked_data.items():
        if chunking_strategy == "agentic":
            # agentic is qualitative only — skip indexing
            print(f"\nSkipping indexing for agentic chunks (qualitative only)")
            continue

        print(f"\n[Chunking: {chunking_strategy}] {len(chunks)} chunks")
        all_indexes[chunking_strategy] = {
            "faiss": {},
            "bm25": None,
            "chunks": chunks
        }

        # build FAISS index for each embedding model
        for emb_key in EMBEDDING_CONFIGS:
            emb_model = get_embedding_model(emb_key)
            faiss_index = build_faiss_index(
                chunks, emb_model,
                chunking_strategy, emb_key,
                force_rebuild=force_rebuild
            )
            all_indexes[chunking_strategy]["faiss"][emb_key] = faiss_index

        # build BM25 index (shared across embedding models for same chunking)
        bm25_data = build_bm25_index(
            chunks, chunking_strategy,
            force_rebuild=force_rebuild
        )
        all_indexes[chunking_strategy]["bm25"] = bm25_data

    print("\n" + "="*60)
    print("INDEXING COMPLETE")
    print("="*60)
    for strategy in all_indexes:
        n_chunks = len(all_indexes[strategy]["chunks"])
        n_indexes = len(all_indexes[strategy]["faiss"])
        print(f"  {strategy:12s}: {n_chunks} chunks | {n_indexes} FAISS indexes | 1 BM25 index")

    return all_indexes


def load_index(
    chunking_strategy: str,
    embedding_key: str
) -> FAISS:
    """Load a previously saved FAISS index."""
    index_path = get_index_path(chunking_strategy, embedding_key)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index not found: {index_path}. Run build_all_indexes first."
        )
    emb_model = get_embedding_model(embedding_key)
    return FAISS.load_local(
        str(index_path),
        emb_model,
        allow_dangerous_deserialization=True
    )


def load_bm25_index(chunking_strategy: str) -> Tuple[BM25Okapi, List[Document]]:
    """Load a previously saved BM25 index."""
    bm25_path = get_bm25_path(chunking_strategy)
    if not bm25_path.exists():
        raise FileNotFoundError(
            f"BM25 index not found: {bm25_path}. Run build_all_indexes first."
        )
    with open(bm25_path, "rb") as f:
        return pickle.load(f)
