"""Multi-hop test: plain BM25 RAG vs graph-boosted BM25 on HotpotQA (distractor dev).

A question is answered by TWO paragraphs (the supporting facts). Retrieval only succeeds if
both are in the top k, so a bridge link between them can help.

Run from backend/:
    python -m benchmarks.run_hotpot_graph --data benchmarks/data/hotpot_dev_distractor_v1.json --n 2000

Tune lambda on the first half of questions, report on the second half.
"""
import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from rank_bm25 import BM25Okapi

from . import metrics
from .retrievers import tokenize

HERE = Path(__file__).resolve().parent
LAMS = [0.0, 0.1, 0.2, 0.3, 0.5]
MAX_DF = 50


def entities(text):
    import re
    stop = {"the", "and", "for", "was", "that", "this", "with", "from", "his", "her", "their", "are", "were", "which", "who", "also", "its", "has", "had", "not", "but", "one", "two"}
    out = set()
    for w in re.findall(r"\b[A-Z][A-Za-z]{2,}\b", text):
        if w.lower() not in stop:
            out.add(w.lower())
    return out


def load(path, n, seed=42):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(data)
    data = data[:n]
    corpus, index = [], {}
    queries = []
    for ex in data:
        gold_titles = {t for t, _ in ex["supporting_facts"]}
        rel = set()
        for title, sents in ex["context"]:
            text = " ".join(sents).strip()
            key = hashlib.sha1((title + "\n" + text).encode()).hexdigest()
            if key not in index:
                index[key] = len(corpus)
                corpus.append({"key": key, "title": title, "text": text})
            if title in gold_titles:
                rel.add(index[key])
        if len(rel) == 2:  # keep the clean two-hop questions
            queries.append({"text": ex["question"], "relevant": rel})
    return corpus, queries


def build_graph(corpus):
    ents = [entities(d["text"]) for d in corpus]
    postings = defaultdict(list)
    for i, es in enumerate(ents):
        for e in es:
            postings[e].append(i)
    n = len(corpus)
    rows, cols, vals = [], [], []
    for e, mem in postings.items():
        df = len(mem)
        if df < 2 or df > MAX_DF:
            continue
        w = np.log(n / df)
        for a in mem:
            for b in mem:
                if a != b:
                    rows.append(a); cols.append(b); vals.append(w)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    P = sp.diags(1.0 / deg) @ W
    return P.tocsr(), int(W.nnz // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    corpus, queries = load(args.data, args.n)
    print(f"paragraphs={len(corpus)} two-hop queries={len(queries)}", flush=True)
    bm25 = BM25Okapi([tokenize(d["title"] + " " + d["text"]) for d in corpus])
    P, n_edges = build_graph(corpus)
    print(f"graph edges={n_edges}", flush=True)

    scores = []
    for q in queries:
        s = bm25.get_scores(tokenize(q["text"])).astype(np.float32)
        s = s / (s.max() + 1e-9)
        scores.append(s)

    def rank_for(i, lam):
        s = scores[i]
        if lam > 0:
            s = s + lam * (P @ s)
        return np.argsort(-s)[:10]

    def both_at(i, lam, k):
        top = set(rank_for(i, lam)[:k].tolist())
        return 1.0 if queries[i]["relevant"] <= top else 0.0

    half = len(queries) // 2
    tune, test = range(half), range(half, len(queries))

    tune_score = {lam: statistics.mean(both_at(i, lam, 10) for i in tune) for lam in LAMS}
    best = max(tune_score, key=tune_score.get)
    print("tune both@10:", {k: round(v, 4) for k, v in tune_score.items()}, flush=True)
    print(f"best lambda on tune half: {best}", flush=True)

    out = {"best_lambda": best, "test_n": len(test), "tune_both10": tune_score, "systems": {}}
    base5 = [both_at(i, 0.0, 5) for i in test]
    base10 = [both_at(i, 0.0, 10) for i in test]
    gr5 = [both_at(i, best, 5) for i in test]
    gr10 = [both_at(i, best, 10) for i in test]
    for name, v5, v10 in (("plain_bm25", base5, base10), ("graph_bm25", gr5, gr10)):
        out["systems"][name] = {"both@5": metrics.bootstrap_ci(v5), "both@10": metrics.bootstrap_ci(v10)}
        print(f"{name:12s} both@5={statistics.mean(v5):.3f} both@10={statistics.mean(v10):.3f}", flush=True)
    for k, a, b in (("both@5", base5, gr5), ("both@10", base10, gr10)):
        pt = metrics.paired_bootstrap(a, b)
        out.setdefault("paired_graph_minus_plain", {})[k] = pt
        print(f"graph - plain [{k}]: delta={pt['delta']:+.4f} p={pt['p_value']:.4f}", flush=True)

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "hotpot_graph.json").write_text(json.dumps(out, indent=2, default=float))
    print("saved benchmarks/results/hotpot_graph.json", flush=True)


if __name__ == "__main__":
    main()
