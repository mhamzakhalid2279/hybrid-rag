"""End-to-end helpers used by the command-line scripts."""
from .chunker import chunk_pages
from .generator import build_prompt
from .index import HybridIndex
from .loader import load_documents


def ingest(docs_folder: str, index_folder: str, embedder, chunk_size: int = 800, overlap: int = 150) -> HybridIndex:
    pages = load_documents(docs_folder)
    if not pages:
        raise SystemExit(f"No .pdf/.txt/.md files with text found in {docs_folder}")
    chunks = chunk_pages(pages, chunk_size, overlap)
    index = HybridIndex.build(chunks, embedder)
    index.save(index_folder)
    print(f"Indexed {len(pages)} pages -> {len(chunks)} chunks from "
          f"{len({p.source for p in pages})} files into {index_folder}/")
    return index


def answer(question: str, retriever, llm, top_k: int = 5, mode: str = "hybrid", rerank: bool = True):
    hits = retriever.search(question, top_k=top_k, mode=mode, rerank=rerank)
    if not hits:
        return "No relevant passages were retrieved.", hits
    return llm.generate(build_prompt(question, hits)), hits
