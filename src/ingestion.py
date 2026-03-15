"""
ingestion.py
Handles PDF loading and all chunking strategies:
  - fixed-size (baseline)
  - semantic (primary experiment)
  - document-based (partial — clean PDFs + table extraction for all)
  - agentic (qualitative — 3 docs only)
"""

import os
import json
import time
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

import tiktoken
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

from config import CHUNKING_CONFIGS, ChunkingConfig, DATA_DIR, LLM_MODEL

# ─── Token counting ────────────────────────────────────────────────────────────
def tiktoken_len(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


# ─── PDF Loading ───────────────────────────────────────────────────────────────
def load_pdf_text(pdf_path: Path) -> str:
    """Extract full text from PDF using PyMuPDF."""
    doc = fitz.open(str(pdf_path))
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def load_pdf_pages(pdf_path: Path) -> List[Document]:
    """Load PDF as list of LangChain Documents, one per page."""
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append(Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "page": i + 1,
                    "total_pages": len(doc)
                }
            ))
    doc.close()
    return pages


def load_all_pdfs(data_dir: Path = DATA_DIR) -> List[Document]:
    """Load all PDFs from data directory as page-level Documents."""
    all_docs = []
    pdf_files = list(data_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")
    for pdf_path in tqdm(pdf_files, desc="Loading PDFs"):
        pages = load_pdf_pages(pdf_path)
        all_docs.extend(pages)
        print(f"  {pdf_path.name}: {len(pages)} pages")
    print(f"Total pages loaded: {len(all_docs)}")
    return all_docs


# ─── Strategy 1: Fixed-size chunking ──────────────────────────────────────────
def fixed_size_chunking(
    documents: List[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 50
) -> List[Document]:
    """
    Baseline chunking strategy.
    Splits uniformly by token count with overlap.
    No assumption about meaning or structure.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=tiktoken_len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    # tag each chunk with strategy metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_strategy"] = "fixed"
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_size_tokens"] = tiktoken_len(chunk.page_content)
    print(f"Fixed-size chunking: {len(documents)} pages → {len(chunks)} chunks")
    return chunks


# ─── Strategy 2: Semantic chunking ────────────────────────────────────────────
def semantic_chunking(
    documents: List[Document],
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    breakpoint_type: str = "percentile",
    breakpoint_amount: float = 95.0
) -> List[Document]:
    """
    Primary experiment chunking strategy.
    Splits where embedding similarity drops sharply between adjacent sentences.
    Tests the hypothesis: meaning-aware splits outperform token-based splits.

    Note: Uses same embedding model as the retrieval experiment config
    to avoid introducing a hidden confound.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_id,
        model_kwargs={"device": "cpu"}
    )
    splitter = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=breakpoint_type,
        breakpoint_threshold_amount=breakpoint_amount
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_strategy"] = "semantic"
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_size_tokens"] = tiktoken_len(chunk.page_content)
    print(f"Semantic chunking: {len(documents)} pages → {len(chunks)} chunks")
    return chunks


# ─── Strategy 3: Document-based chunking ──────────────────────────────────────
def extract_tables_from_pdf(pdf_path: Path) -> List[Document]:
    """
    Extract tables as atomic chunks using PyMuPDF.
    Tables are preserved as single units regardless of size.
    Applied to ALL documents across all chunking strategies.
    """
    tables = []
    doc = fitz.open(str(pdf_path))
    for page_num, page in enumerate(doc):
        # find table-like regions using PyMuPDF's table detection
        try:
            page_tables = page.find_tables()
            for table in page_tables.tables:
                table_text = ""
                for row in table.extract():
                    row_text = " | ".join([str(cell) if cell else "" for cell in row])
                    table_text += row_text + "\n"
                if table_text.strip():
                    tables.append(Document(
                        page_content=table_text.strip(),
                        metadata={
                            "source": pdf_path.name,
                            "page": page_num + 1,
                            "chunk_strategy": "document",
                            "element_type": "table",
                            "chunk_id": f"table_{pdf_path.stem}_{page_num}"
                        }
                    ))
        except Exception:
            # not all PDFs have detectable tables — skip silently
            pass
    doc.close()
    return tables


def document_based_chunking(
    data_dir: Path = DATA_DIR,
    also_extract_tables: bool = True
) -> List[Document]:
    """
    Structure-aware chunking.
    Splits at section/page boundaries for clean-layout PDFs.
    Tables extracted as atomic chunks for all documents.

    Limitation: Applied only to PDFs where extraction quality is reliable.
    Consulting reports with complex layouts may produce malformed chunks —
    this is itself a finding documented in the evaluation.
    """
    chunks = []
    pdf_files = list(data_dir.glob("*.pdf"))

    for pdf_path in tqdm(pdf_files, desc="Document-based chunking"):
        doc = fitz.open(str(pdf_path))
        current_section = ""
        current_section_title = "introduction"

        for page_num, page in enumerate(doc):
            blocks = page.get_text("blocks")  # returns (x0, y0, x1, y1, text, block_no, block_type)
            for block in blocks:
                text = block[4].strip()
                if not text:
                    continue

                # heuristic: short lines in larger font = section heading
                # use block size as proxy for heading detection
                is_likely_heading = (
                    len(text) < 100 and
                    text.endswith(("\n", ":")) or
                    text.isupper() and len(text) < 80
                )

                if is_likely_heading and current_section.strip():
                    # save current section as a chunk
                    chunks.append(Document(
                        page_content=current_section.strip(),
                        metadata={
                            "source": pdf_path.name,
                            "page": page_num + 1,
                            "chunk_strategy": "document",
                            "element_type": "section",
                            "section_title": current_section_title,
                            "chunk_id": f"section_{pdf_path.stem}_{page_num}_{len(chunks)}"
                        }
                    ))
                    current_section = ""
                    current_section_title = text[:50]
                else:
                    current_section += text + " "

        # save final section
        if current_section.strip():
            chunks.append(Document(
                page_content=current_section.strip(),
                metadata={
                    "source": pdf_path.name,
                    "chunk_strategy": "document",
                    "element_type": "section",
                    "section_title": current_section_title,
                    "chunk_id": f"section_{pdf_path.stem}_final"
                }
            ))

        # extract tables for all documents
        if also_extract_tables:
            tables = extract_tables_from_pdf(pdf_path)
            chunks.extend(tables)

        doc.close()

    print(f"Document-based chunking: {len(pdf_files)} files → {len(chunks)} chunks")
    return chunks


# ─── Strategy 4: Agentic chunking ─────────────────────────────────────────────
def agentic_chunking(
    pdf_paths: List[Path],
    max_docs: int = 3
) -> List[Document]:
    """
    Qualitative showcase only — not benchmarked.
    LLM reads document and decides chunk boundaries + generates
    a proposition-level summary for each chunk.

    Why not fully benchmarked:
    - Non-deterministic: same doc produces different chunks across runs
    - Fair comparison requires temperature=0 + multiple runs + cost normalisation
    - Documented as theoretical upper bound, not experimental variable

    Applied to max_docs=3 for qualitative demonstration only.
    """
    client = OpenAI()
    chunks = []
    docs_to_process = pdf_paths[:max_docs]

    for pdf_path in tqdm(docs_to_process, desc="Agentic chunking"):
        full_text = load_pdf_text(pdf_path)
        # truncate to first 3000 tokens to keep cost manageable
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(full_text)
        truncated = enc.decode(tokens[:3000])

        prompt = f"""You are an expert document analyst. Read the following text and split it into 
self-contained propositions. Each proposition should:
1. Be independently understandable without surrounding context
2. Contain exactly one complete idea or claim
3. Be 1-3 sentences maximum

Return ONLY a JSON array of strings. No preamble, no explanation.
Example format: ["proposition 1", "proposition 2", "proposition 3"]

Text to split:
{truncated}"""

        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=2000
            )
            raw = response.choices[0].message.content.strip()
            # clean json fences if present
            raw = raw.replace("```json", "").replace("```", "").strip()
            propositions = json.loads(raw)

            for i, prop in enumerate(propositions):
                chunks.append(Document(
                    page_content=prop,
                    metadata={
                        "source": pdf_path.name,
                        "chunk_strategy": "agentic",
                        "chunk_id": f"agentic_{pdf_path.stem}_{i}",
                        "chunk_size_tokens": tiktoken_len(prop)
                    }
                ))
        except Exception as e:
            print(f"  Agentic chunking failed for {pdf_path.name}: {e}")

    print(f"Agentic chunking: {len(docs_to_process)} docs → {len(chunks)} proposition chunks")
    return chunks


# ─── Master ingestion function ─────────────────────────────────────────────────
def run_all_chunking_strategies(
    data_dir: Path = DATA_DIR,
    embedding_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Dict[str, List[Document]]:
    """
    Run all chunking strategies and return a dict keyed by strategy name.
    Each strategy produces a list of LangChain Documents with metadata.
    """
    print("\n" + "="*60)
    print("RUNNING ALL CHUNKING STRATEGIES")
    print("="*60)

    # load raw documents
    documents = load_all_pdfs(data_dir)
    pdf_paths = list(data_dir.glob("*.pdf"))

    results = {}

    # Strategy 1: Fixed-size
    print("\n[1/4] Fixed-size chunking (baseline)...")
    results["fixed"] = fixed_size_chunking(documents)

    # Strategy 2: Semantic
    print("\n[2/4] Semantic chunking (primary experiment)...")
    results["semantic"] = semantic_chunking(
        documents,
        embedding_model_id=embedding_model_id
    )

    # Strategy 3: Document-based
    print("\n[3/4] Document-based chunking (partial)...")
    results["document"] = document_based_chunking(data_dir)

    # Strategy 4: Agentic (3 docs only)
    print("\n[4/4] Agentic chunking (qualitative — 3 docs)...")
    results["agentic"] = agentic_chunking(pdf_paths, max_docs=3)

    # summary
    print("\n" + "="*60)
    print("CHUNKING SUMMARY")
    print("="*60)
    for strategy, chunks in results.items():
        avg_tokens = sum(
            tiktoken_len(c.page_content) for c in chunks
        ) / max(len(chunks), 1)
        print(f"  {strategy:12s}: {len(chunks):4d} chunks | avg {avg_tokens:.0f} tokens/chunk")

    return results
