"""Step 2: ask a question. Retrieves with BM25 + dense search, fuses with RRF, re-ranks, then generates."""
import argparse
import textwrap

from hybrid_rag.embedder import Embedder, Reranker
from hybrid_rag.generator import OllamaLLM
from hybrid_rag.index import HybridIndex
from hybrid_rag.pipeline import answer
from hybrid_rag.retriever import HybridRetriever

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("question", nargs="?", help="question (omit for interactive mode)")
p.add_argument("--index", default="index")
p.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
p.add_argument("--top-k", type=int, default=5)
p.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder re-ranker")
p.add_argument("--model", default="llama3.2", help="Ollama model name")
p.add_argument("--show-context", action="store_true", help="print the retrieved passages")
p.add_argument("--compare", action="store_true", help="show BM25 vs dense vs hybrid rankings, no LLM call")
a = p.parse_args()

index = HybridIndex.load(a.index)
retriever = HybridRetriever(index, Embedder(index.embed_model), None if a.no_rerank else Reranker())
llm = OllamaLLM(a.model)


def show(hits):
    for i, h in enumerate(hits, 1):
        ranks = f"bm25 #{h.bm25_rank or '-'}, dense #{h.dense_rank or '-'}"
        print(f"  [{i}] {h.chunk.source} p.{h.chunk.page}  score={h.score:.3f}  ({ranks})")
        print(textwrap.indent(textwrap.shorten(h.chunk.text, 220), "      "))


def run(q):
    if a.compare:
        for mode in ("bm25", "dense", "hybrid"):
            print(f"\n== {mode.upper()}{' + rerank' if mode == 'hybrid' and not a.no_rerank else ''} ==")
            show(retriever.search(q, top_k=a.top_k, mode=mode, rerank=(mode == "hybrid" and not a.no_rerank)))
        return
    text, hits = answer(q, retriever, llm, a.top_k, a.mode, not a.no_rerank)
    if a.show_context:
        print("\nRetrieved passages:")
        show(hits)
    print("\nAnswer:\n" + text)
    print("\nSources: " + "; ".join(f"[{i}] {h.chunk.source} p.{h.chunk.page}" for i, h in enumerate(hits, 1)))


if a.question:
    run(a.question)
else:
    while (q := input("\nQuestion (blank to quit): ").strip()):
        run(q)
