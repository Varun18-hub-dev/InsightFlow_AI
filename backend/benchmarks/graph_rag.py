"""GraphRAG-style retrieval for the offline benchmark. Benchmark-only: not wired into the app.

Idea: paragraphs that share rare named entities are linked in a graph. A query first gets
normal BM25 scores over paragraphs, then each paragraph's score is boosted by the scores of its
graph neighbours. A paragraph that does not contain the query words but is strongly connected to
one that does can then rise in the ranking.

Ranking is at paragraph level (chunks collapsed to paragraphs, best chunk score kept), the same
unit the existing benchmark uses.

Graph construction (no models, no API):
  - entities: capitalised words of length >= 3 that are not stopwords and not sentence-initial
  - rare entities only: appears in >= 2 and <= MAX_DF paragraphs (very common names carry no signal)
  - edge weight between paragraphs i and j: sum of IDF of the entities they share
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np

from .retrievers import BM25Index, _STOP

MAX_DF = 30
_CAP = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")
_SENT_START = re.compile(r"(?:^|[.!?]\s+)([A-Z][A-Za-z]+)")


def extract_entities(text: str) -> set[str]:
    sentence_initial = set(_SENT_START.findall(text))
    out = set()
    for w in _CAP.findall(text):
        lw = w.lower()
        if lw in _STOP or w in sentence_initial:
            continue
        out.add(lw)
    return out


class ParagraphGraph:
    """Adjacency between paragraphs, built from shared rare entities."""

    def __init__(self, corpus: dict):
        self.doc_ids = list(corpus.keys())
        self.index = {d: i for i, d in enumerate(self.doc_ids)}
        n = len(self.doc_ids)

        ents = [extract_entities(corpus[d]["text"]) for d in self.doc_ids]
        postings = defaultdict(list)
        for i, es in enumerate(ents):
            for e in es:
                postings[e].append(i)

        W = np.zeros((n, n), dtype=np.float32)
        for e, members in postings.items():
            df = len(members)
            if df < 2 or df > MAX_DF:
                continue
            idf = math.log(n / df)
            for a in members:
                for b in members:
                    if a != b:
                        W[a, b] += idf

        self.n_edges = int((W > 0).sum() // 2)
        deg = W.sum(axis=1, keepdims=True)
        # Row-normalise so a paragraph with many neighbours does not dominate.
        self.P = np.divide(W, deg, out=np.zeros_like(W), where=deg > 0)


class GraphBM25:
    """BM25 over chunks, collapsed to paragraphs, then boosted by graph neighbours."""

    def __init__(self, chunks, corpus: dict, lam: float = 0.0):
        self.bm25 = BM25Index(chunks)
        self.chunks = chunks
        self.graph = ParagraphGraph(corpus)
        self.lam = lam
        self.name = f"graph_bm25(lam={lam})"

    def paragraph_scores(self, query: str) -> np.ndarray:
        from .retrievers import tokenize

        chunk_scores = self.bm25.bm25.get_scores(tokenize(query))
        g = self.graph
        doc_scores = np.zeros(len(g.doc_ids), dtype=np.float32)
        for c, s in zip(self.chunks, chunk_scores):
            i = g.index[c.metadata["doc_id"]]
            if s > doc_scores[i]:
                doc_scores[i] = s
        top = doc_scores.max()
        if top > 0:
            doc_scores = doc_scores / top
        return doc_scores

    def rank(self, query: str, k: int = 10, lam: float | None = None) -> list[str]:
        lam = self.lam if lam is None else lam
        s = self.paragraph_scores(query)
        if lam > 0:
            s = s + lam * (self.graph.P @ s)
        order = np.argsort(-s)[:k]
        return [self.graph.doc_ids[i] for i in order]


class GraphHybrid:
    """Graph expansion on top of a hybrid (BM25 + dense) paragraph score.

    Needs a DenseIndex (local embedding model). Each component is min-max scaled per query
    before being mixed, so the weight alpha means the same thing for every query.
    """

    def __init__(self, chunks, corpus: dict, dense):
        self.chunks = chunks
        self.dense = dense
        self.bm25 = BM25Index(chunks)
        self.graph = ParagraphGraph(corpus)
        self.doc_index = np.array([self.graph.index[c.metadata["doc_id"]] for c in chunks])
        self.n_docs = len(self.graph.doc_ids)

    def _doc_max(self, chunk_scores: np.ndarray) -> np.ndarray:
        out = np.full(self.n_docs, -np.inf, dtype=np.float32)
        np.maximum.at(out, self.doc_index, chunk_scores.astype(np.float32))
        return out

    @staticmethod
    def _minmax(x: np.ndarray) -> np.ndarray:
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-9)

    def components(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        from .retrievers import tokenize

        b = self._doc_max(self.bm25.bm25.get_scores(tokenize(query)))
        q = self.dense.model.encode([self.dense.query_prefix + query], normalize_embeddings=True)[0]
        d = self._doc_max(self.dense.emb @ q)
        return self._minmax(b), self._minmax(d)

    def combine(self, b: np.ndarray, d: np.ndarray, alpha: float, lam: float) -> np.ndarray:
        s = alpha * d + (1.0 - alpha) * b
        if lam > 0:
            s = s + lam * (self.graph.P @ s)
        return s
