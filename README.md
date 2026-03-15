# Agentic RAG Research Assistant
## GenAI Applications in FMCG Supply Chains

GCPL BT AI Hackathon — Option B: RAG System with Retrieval Benchmarking

---

## What This System Does

A retrieval-augmented generation system with an agentic query understanding layer,
benchmarked across chunking strategies, embedding models, and retrieval methods
on a domain-specific FMCG corpus.

**Research question:**
For dense domain-specific documents combining narrative prose and tabular data,
which combination of chunking strategy, embedding model, and retrieval method
produces the best grounded answers — and why?

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API key
Create a `.env` file:
```
OPENAI_API_KEY=your_key_here
```

### 3. Add documents
Place PDF files in `data/raw/`. Update `data/corpus_manifest.csv`.

---

## Run Order

### Step 1 — Collect documents
Follow the sourcing guide. Place PDFs in `data/raw/`.

### Step 2 — Run Layer 1 (chunking + embedding experiment)
```bash
python experiments/run_chunking_exp.py
```
This builds all indexes and runs evaluation.
Update `BEST_CHUNKING` and `BEST_EMBEDDING` in `run_retrieval_exp.py` based on results.

### Step 3 — Annotate ground truth
Fill in `results/logs/ground_truth.json` — add relevant chunk IDs for each query.
Run a quick retrieval first to see chunk IDs, then annotate.

### Step 4 — Run Layers 2, 3, 4 (retrieval + reranking + full stack)
```bash
python experiments/run_retrieval_exp.py
```

### Step 5 — Run demo
```bash
python demo.py
```

---

## Architecture

```
User query
    ↓
Query Understanding Agent (GPT-4o-mini)
  ├── Classifies: factual | comparative | multi_hop | ambiguous
  ├── Rewrites query for retrieval
  └── Routes: dense | hybrid_075 | hybrid_050 | hybrid_025
    ↓
Retrieval (FAISS dense + BM25 sparse → RRF fusion)
    ↓
Guardrail (similarity threshold check)
    ↓
Reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
    ↓
Generation (GPT-4o-mini, grounded in context)
    ↓
Structured answer + evaluation logging
```

---

## Experiment Design

### Layer 1 — Chunking × Embedding
| Strategy | Description |
|---|---|
| Fixed-size (512 + 50 overlap) | Baseline — uniform token splitting |
| Semantic (percentile breakpoints) | Primary — meaning-aware splitting |
| Document-based (unstructured.io) | Partial — structure-aware, clean PDFs only |

| Embedding | Role |
|---|---|
| all-MiniLM-L6-v2 (384d) | Baseline — general similarity |
| BGE-base-en-v1.5 (768d) | Primary — retrieval-optimised |
| BGE-M3 (1024d) | Retrieval experiment |

### Layer 2 — Retrieval Method
BGE-M3 dense (α=1.0) vs hybrid at α=0.75 / 0.50 / 0.25

### Layer 3 — Reranking
Best retrieval config ± cross-encoder reranking

### Layer 4 — Full Stack
Agent + best retrieval + reranking + guardrail

---

## Tech Stack

| Component | Choice | Reason |
|---|---|---|
| LLM | GPT-4o-mini | Cost-efficient, strong enough for classification + RAG |
| Vector store | FAISS (local) | No infrastructure, Windows-compatible |
| Sparse retrieval | rank-bm25 | Standard keyword retrieval for hybrid search |
| Framework | LangChain | Native support for all components |
| PDF parsing | PyMuPDF + unstructured | PyMuPDF for text, unstructured for tables |
| Embeddings | sentence-transformers | Free, local, all three models available |
| Reranker | ms-marco-MiniLM-L-6-v2 | Trained for passage relevance, fast on CPU |

---

## Evaluation Queries

| ID | Type | Query |
|---|---|---|
| Q1 | factual | AI forecast error reduction in FMCG |
| Q2 | factual | FMCG companies using GenAI in supply chain |
| Q3 | factual | ROI of AI in FMCG procurement |
| Q4 | comparative | Demand forecasting vs inventory management AI |
| Q5 | comparative | Risks vs benefits of AI in FMCG supply chain |
| Q6 | comparative | GenAI maturity: logistics vs procurement |
| Q7 | multi_hop | Forecasting → supplier relationships → costs |
| Q8 | multi_hop | Warehouse AI → last-mile delivery |
| Q9 | ambiguous | "What are the risks?" |
| Q10 | ambiguous | "How is GCPL using technology?" |
