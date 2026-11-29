"""Sparse, dense and hybrid retrieval with Reciprocal Rank Fusion and optional cross-encoder re-ranking."""
from dataclasses import dataclass

import numpy as np

from .chunker import Chunk
from .index import HybridIndex, tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF score(d) = sum over lists of 1 / (k + rank), rank starting at 1 (Cormack et al., 2009)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, index: HybridIndex, embedder, reranker=None):
        self.index, self.embedder, self.reranker = index, embedder, reranker

    def bm25_search(self, query: str, k: int) -> list[int]:
        scores = self.index.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if scores[i] > 0]

    def dense_search(self, query: str, k: int) -> list[int]:
        q = self.embedder.encode([query], is_query=True)[0]
        sims = self.index.embeddings @ q                     # cosine similarity (vectors are normalised)
        return [int(i) for i in np.argsort(-sims)[:k]]

    def search(self, query: str, top_k: int = 5, candidates: int = 20,
               mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        bm25_ids = self.bm25_search(query, candidates) if mode in ("hybrid", "bm25") else []
        dense_ids = self.dense_search(query, candidates) if mode in ("hybrid", "dense") else []
        lists = [x for x in (bm25_ids, dense_ids) if x]
        fused = reciprocal_rank_fusion(lists)
        ordered = sorted(fused, key=fused.get, reverse=True)[:candidates]
        bm25_rank = {d: r for r, d in enumerate(bm25_ids, 1)}
        dense_rank = {d: r for r, d in enumerate(dense_ids, 1)}
        hits = [Hit(self.index.chunks[d], fused[d], bm25_rank.get(d), dense_rank.get(d)) for d in ordered]
        if rerank and self.reranker is not None and hits:
            scores = self.reranker.score(query, [h.chunk.text for h in hits])
            for h, s in zip(hits, scores):
                h.score = s
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
