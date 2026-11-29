# Hybrid RAG: BM25 + Dense Retrieval + Re-ranking

A Retrieval-Augmented Generation system built **from scratch in Python** (no LangChain) that answers questions about a collection of PDF research papers. It combines **keyword search (BM25)** and **semantic vector search**, merges them with **Reciprocal Rank Fusion (RRF)**, re-orders the candidates with a **cross-encoder re-ranker**, and generates a cited answer with a **local LLM via Ollama**.

> Course: Tools and Techniques for Data Science (MS Data Science, ITU Lahore)
> Author: Muhammad Hamza Khalid (MSDS26008)

## Why hybrid search?

| Retriever | Good at | Weak at |
|---|---|---|
| BM25 (sparse) | Exact terms: names, codes, numbers ("WMT 2014", "ERR-4021") | Synonyms and paraphrases |
| Dense embeddings | Meaning ("scaling attention scores" ≈ "divide by √dₖ") | Rare exact tokens |
| **Hybrid + re-ranker** | Both, then a precise final ordering | Slightly more compute |

Hybrid search with a re-ranker is the most common retrieval setup in production RAG systems.

## Architecture

```mermaid
flowchart TD
    subgraph Indexing["Indexing (ingest.py, run once)"]
        A[PDF / TXT / MD files] --> B[Load pages<br/>pypdf]
        B --> C[Clean + recursive chunking<br/>800 chars, 150 overlap]
        C --> D[BM25 index<br/>rank_bm25]
        C --> E[Embeddings<br/>BAAI/bge-small-en-v1.5]
        E --> F[(index/<br/>chunks.jsonl + embeddings.npy)]
        D --> F
    end
    subgraph Query["Question answering (ask.py)"]
        Q[Question] --> S1[BM25 top-20]
        Q --> S2[Dense top-20<br/>cosine similarity]
        S1 --> R["Reciprocal Rank Fusion<br/>score = Σ 1 / (60 + rank)"]
        S2 --> R
        R --> X["Cross-encoder re-ranker<br/>ms-marco-MiniLM-L-6-v2 → top 5"]
        X --> P[Prompt with numbered passages]
        P --> L[Local LLM via Ollama<br/>llama3.2]
        L --> O["Answer with citations [1][2]"]
    end
    F -.-> S1
    F -.-> S2
```

### How each stage works

1. **Load** (`hybrid_rag/loader.py`): reads every page of each PDF with `pypdf`, keeping the file name and page number for citations.
2. **Chunk** (`hybrid_rag/chunker.py`): cleans text (re-joins hyphenated words, removes extra whitespace), then splits recursively by paragraph → line → sentence → word into ~800-character chunks with 150 characters of overlap, so sentences at a boundary keep their context.
3. **Index** (`hybrid_rag/index.py`):
   - **Sparse:** chunks are tokenised (lower-case, stop words removed) into a BM25Okapi index.
   - **Dense:** chunks are embedded with `BAAI/bge-small-en-v1.5` (384-dim, L2-normalised) and stored as a NumPy matrix.
4. **Retrieve** (`hybrid_rag/retriever.py`): the question goes to both retrievers (top 20 each). Rankings are fused with RRF, `score(d) = Σ 1 / (k + rank)` with `k = 60`, which needs no score normalisation between BM25 and cosine scores.
5. **Re-rank:** a cross-encoder reads (question, passage) pairs together and keeps the best 5.
6. **Generate** (`hybrid_rag/generator.py`): passages are numbered `[1] (file, p.N)` in the prompt; the LLM is told to answer only from them, cite them, and say when the answer isn't there.

## Project structure

```
hybrid-rag/
├── hybrid_rag/
│   ├── loader.py       # PDF/TXT/MD → pages
│   ├── chunker.py      # cleaning + recursive chunking with overlap
│   ├── embedder.py     # bi-encoder embeddings + cross-encoder re-ranker
│   ├── index.py        # BM25 + dense index, save/load
│   ├── retriever.py    # BM25, dense, RRF fusion, re-ranking
│   ├── generator.py    # cited prompt + Ollama client
│   └── pipeline.py     # ingest() and answer()
├── data/download_papers.py   # downloads 11 RAG papers from arXiv
├── ingest.py           # step 1: build the index
├── ask.py              # step 2: ask questions
├── tests/test_pipeline.py    # offline tests (no models needed)
└── requirements.txt
```

## Setup

**Requirements:** Python 3.10+, about 2 GB of disk for models, and [Ollama](https://ollama.com) for the LLM.

```bash
git clone https://github.com/mhamzakhalid2279/hybrid-rag.git
cd hybrid-rag
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Local LLM (free, runs offline)
ollama pull llama3.2
```

The embedding and re-ranker models (about 200 MB together) download automatically from Hugging Face on first run.

## Usage

**1. Get documents.** Download the sample collection of 11 RAG/retrieval papers, or put your own PDFs in `data/papers/`:

```bash
python data/download_papers.py
```

**2. Build the index:**

```bash
python ingest.py --docs data/papers --index index
```

**3. Ask questions:**

```bash
python ask.py "Why does the Transformer scale dot products by the square root of d_k?" --show-context
python ask.py "What is the difference between RAG-Sequence and RAG-Token?"
python ask.py            # interactive mode
```

**4. Compare retrievers** (no LLM call): shows the top passages from BM25 only, dense only, and hybrid + re-ranking side by side, with each passage's BM25 and dense rank:

```bash
python ask.py "BLEU score on WMT 2014 English-to-German" --compare
```

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--mode` | `hybrid` | `hybrid`, `bm25` or `dense` |
| `--top-k` | `5` | passages given to the LLM |
| `--no-rerank` | off | skip the cross-encoder |
| `--model` | `llama3.2` | any model pulled in Ollama, e.g. `qwen2.5:3b`, `mistral` |
| `--show-context` | off | print retrieved passages with scores |
| `--compare` | off | compare the three retrieval modes |

`ingest.py` also accepts `--embed-model`, `--chunk-size` and `--overlap`.

## Tests

The tests use a small hashing embedder and a fake LLM, so they run in under a second with no downloads:

```bash
pytest -q
```

They check the RRF formula, chunk overlap and page citations, saving/loading the index, that BM25 finds exact codes, that hybrid search ranks the right passage first, and that prompts contain numbered citations.

## Dependencies

| Package | Used for |
|---|---|
| `pypdf` | PDF text extraction |
| `rank_bm25` | BM25 keyword index |
| `sentence-transformers` | BGE embeddings and the cross-encoder re-ranker |
| `numpy` | vector storage and cosine similarity |
| `requests` | calling the Ollama API |
| Ollama | running the LLM locally |

## Limitations and possible extensions

- Scanned PDFs need OCR first (e.g. `pytesseract`); tables are extracted as plain text.
- The dense index is an in-memory NumPy matrix: fine for thousands of chunks; use FAISS, Qdrant or pgvector for millions.
- Possible extensions: query rewriting, metadata filters, evaluation with RAGAS, a Streamlit interface.

## References

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*.
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods*, SIGIR.
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS.
- Xiao et al. (2023), *C-Pack: Packaged Resources to Advance General Chinese Embedding* (BGE models).
- Nogueira & Cho (2019), *Passage Re-ranking with BERT*.
