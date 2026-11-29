"""Step 1: load documents, chunk them, embed them, and save the hybrid index."""
import argparse

from hybrid_rag.embedder import DEFAULT_EMBED_MODEL, Embedder
from hybrid_rag.pipeline import ingest

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--docs", default="data/papers", help="folder with .pdf / .txt / .md files")
p.add_argument("--index", default="index", help="where to save the index")
p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
p.add_argument("--chunk-size", type=int, default=800)
p.add_argument("--overlap", type=int, default=150)
a = p.parse_args()
ingest(a.docs, a.index, Embedder(a.embed_model), a.chunk_size, a.overlap)
