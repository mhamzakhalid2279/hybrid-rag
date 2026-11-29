"""Build, save and load the two indexes: BM25 (sparse) and an embedding matrix (dense)."""
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import Chunk

STOPWORDS = set("""a an the and or of to in on for with by is are was were be been it this that these those
as at from which what who how when where why do does did can could would should will not no but if then than
so such we our you your they their its into about over also more most other some any each""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embed_model: str):
        self.chunks = chunks
        self.embeddings = embeddings            # shape (n_chunks, dim), L2-normalised
        self.embed_model = embed_model
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "HybridIndex":
        embeddings = embedder.encode([c.text for c in chunks])
        return cls(chunks, embeddings, getattr(embedder, "model_name", "unknown"))

    def save(self, folder: str) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        np.save(out / "embeddings.npy", self.embeddings)
        (out / "meta.json").write_text(json.dumps(
            {"embed_model": self.embed_model, "n_chunks": len(self.chunks),
             "dim": int(self.embeddings.shape[1])}, indent=2))

    @classmethod
    def load(cls, folder: str) -> "HybridIndex":
        src = Path(folder)
        with open(src / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        meta = json.loads((src / "meta.json").read_text())
        return cls(chunks, np.load(src / "embeddings.npy"), meta["embed_model"])
