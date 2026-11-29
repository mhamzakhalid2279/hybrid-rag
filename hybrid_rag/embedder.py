"""Dense embeddings and cross-encoder re-ranking with sentence-transformers."""
import numpy as np

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Embedder:
    """Bi-encoder: embeds queries and passages separately (fast, pre-computable)."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.model_name.lower():
            # BGE models retrieve better with this instruction prefix on queries
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 64)
        return np.asarray(vecs, dtype=np.float32)


class Reranker:
    """Cross-encoder: reads (query, passage) together and scores relevance (slow, accurate)."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, p) for p in passages])]
