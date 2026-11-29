"""Offline tests: a hashing embedder and an echo LLM stand in for the real models."""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybrid_rag.chunker import chunk_pages
from hybrid_rag.generator import build_prompt
from hybrid_rag.index import HybridIndex, tokenize
from hybrid_rag.loader import Page, load_documents
from hybrid_rag.pipeline import answer, ingest
from hybrid_rag.retriever import HybridRetriever, reciprocal_rank_fusion

DOCS = {
    "bm25.txt": "BM25 is a sparse keyword ranking function. It scores documents using term frequency, "
                "inverse document frequency and document length normalisation. Error code ERR-4021 is rare.",
    "dense.txt": "Dense retrieval embeds questions and passages as vectors. A bi-encoder such as DPR is "
                 "trained with a contrastive loss using in-batch negatives.",
    "rerank.txt": "A cross-encoder re-ranker reads the query and passage together and gives an accurate "
                  "relevance score, but it is slower than a bi-encoder.",
}


class HashEmbedder:
    """Bag-of-words hashed into 256 dims: similar words -> similar vectors. Good enough for tests."""
    model_name = "hash-test"

    def encode(self, texts, is_query=False):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out


class KeywordReranker:
    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) for p in passages]


class EchoLLM:
    def generate(self, prompt, system=""):
        return "ANSWER based on " + prompt.split("\n")[2][:40]


def make_corpus(tmp_path):
    for name, text in DOCS.items():
        (tmp_path / name).write_text(text)
    return tmp_path


def test_rrf_formula():
    s = reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)
    assert abs(s[1] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(s[3] - (1 / 63 + 1 / 61)) < 1e-12
    assert max(s, key=s.get) == 1


def test_chunking_overlap_and_citations():
    text = " ".join(f"Sentence number {i} about retrieval." for i in range(200))
    chunks = chunk_pages([Page(text, "doc.pdf", 3)], chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 + 60 + 1 for c in chunks)
    assert all(c.page == 3 and c.source == "doc.pdf" for c in chunks)
    assert chunks[1].text.split()[0] in chunks[0].text      # overlap carried over


def test_ingest_save_load_and_hybrid_search(tmp_path):
    (tmp_path / "docs").mkdir()
    corpus = make_corpus(tmp_path / "docs")
    idx = ingest(str(corpus), str(tmp_path / "index"), HashEmbedder(), chunk_size=400, overlap=50)
    loaded = HybridIndex.load(str(tmp_path / "index"))
    assert len(loaded.chunks) == len(idx.chunks) == 3
    r = HybridRetriever(loaded, HashEmbedder(), KeywordReranker())
    assert r.search("ERR-4021", top_k=1, mode="bm25")[0].chunk.source == "bm25.txt"
    top = r.search("cross-encoder re-ranker relevance score", top_k=2)
    assert top[0].chunk.source == "rerank.txt"
    assert top[0].bm25_rank is not None and top[0].dense_rank is not None


def test_prompt_and_answer(tmp_path):
    (tmp_path / "docs").mkdir()
    corpus = make_corpus(tmp_path / "docs")
    idx = ingest(str(corpus), str(tmp_path / "index"), HashEmbedder(), 400, 50)
    r = HybridRetriever(idx, HashEmbedder(), None)
    text, hits = answer("How is a bi-encoder trained?", r, EchoLLM(), top_k=2)
    prompt = build_prompt("How is a bi-encoder trained?", hits)
    assert "[1] (" in prompt and "Question: How is a bi-encoder trained?" in prompt
    assert hits[0].chunk.source == "dense.txt" and text.startswith("ANSWER")


def test_pdf_loader_reads_pages(tmp_path):
    pdf = Path(__file__).parent / "sample.pdf"
    if not pdf.exists():
        return
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "s.pdf").write_bytes(pdf.read_bytes())
    pages = load_documents(str(tmp_path / "p"))
    assert len(pages) >= 1 and pages[0].page == 1
