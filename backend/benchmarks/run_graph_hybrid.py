"""GraphRAG on the hybrid retriever, SQuAD v1.1 dev. Run from backend/:

    python -m benchmarks.run_graph_hybrid --embedding-model "C:/models/bge-small-en-v1.5"

Uses the same cached embeddings as run_retrieval_benchmark (benchmarks/.cache).
Weights (alpha, lambda) are tuned on the first half of questions; results are on the second half.
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from . import datasets, metrics, retrievers
from .graph_rag import GraphHybrid

HERE = Path(__file__).resolve().parent
ALPHAS = [0.3, 0.5, 0.7]
LAMS = [0.0, 0.1, 0.2, 0.3]


def rank_scores(s: np.ndarray, doc_ids: list, k: int = 10) -> list:
    return [doc_ids[i] for i in np.argsort(-s)[:k]]


def score_table(r1, r5, mrr):
    return {"R@1": r1, "R@5": r5, "MRR@10": mrr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-model", required=True)
    args = ap.parse_args()

    path = datasets.download_squad_dev(HERE / ".cache" / "squad-dev-v1.1.json")
    corpus, queries = datasets.load_squad(path, n_queries=None)
    chunks = retrievers.build_chunks(corpus)
    dense = retrievers.DenseIndex(chunks, args.embedding_model, cache_dir=HERE / ".cache")
    bm25 = retrievers.BM25Index(chunks)
    hybrid_rrf = retrievers.HybridIndex(bm25, dense)
    gh = GraphHybrid(chunks, corpus, dense)
    print(f"paragraphs={len(corpus)} chunks={len(chunks)} queries={len(queries)} edges={gh.graph.n_edges}", flush=True)

    # Precompute per-query components once (encoding is the slow part).
    comps = [gh.components(q["text"]) for q in queries]
    relevant = [q["relevant"] for q in queries]
    half = len(queries) // 2
    tune_idx, test_idx = range(half), range(half, len(queries))

    def eval_idx(idx, fn):
        r1, r5, mrr = [], [], []
        for i in idx:
            ranked = fn(i)
            r1.append(metrics.recall_at_k(ranked, relevant[i], 1))
            r5.append(metrics.recall_at_k(ranked, relevant[i], 5))
            mrr.append(metrics.mrr_at_k(ranked, relevant[i], 10))
        return score_table(r1, r5, mrr)

    # Tune alpha and lambda on the tune half.
    tune_mrr = {}
    for a in ALPHAS:
        for lam in LAMS:
            res = eval_idx(tune_idx, lambda i: rank_scores(gh.combine(*comps[i], a, lam), gh.graph.doc_ids))
            tune_mrr[(a, lam)] = statistics.mean(res["MRR@10"])
    best_a, best_lam = max(tune_mrr, key=tune_mrr.get)
    print(f"best on tune half: alpha={best_a} lambda={best_lam} MRR@10={tune_mrr[(best_a, best_lam)]:.4f}", flush=True)

    # Test half: three systems on the same questions.
    systems = {
        "hybrid_rrf (production fusion)": lambda i: retrievers.collapse_to_docs(hybrid_rrf.search(queries[i]["text"], 50))[:10],
        "hybrid_linear (no graph)": lambda i: rank_scores(gh.combine(*comps[i], best_a, 0.0), gh.graph.doc_ids),
        "graph_hybrid": lambda i: rank_scores(gh.combine(*comps[i], best_a, best_lam), gh.graph.doc_ids),
    }
    per = {name: eval_idx(test_idx, fn) for name, fn in systems.items()}
    out = {"best_alpha": best_a, "best_lambda": best_lam, "tune_mrr": {f"{a}|{l}": v for (a, l), v in tune_mrr.items()},
           "test_n": len(list(test_idx)), "systems": {}}
    for name, res in per.items():
        out["systems"][name] = {k: metrics.bootstrap_ci(v) for k, v in res.items()}
        print(f"{name:32s} R@1={statistics.mean(res['R@1']):.3f} R@5={statistics.mean(res['R@5']):.3f} MRR@10={statistics.mean(res['MRR@10']):.3f}", flush=True)
    for base in ("hybrid_rrf (production fusion)", "hybrid_linear (no graph)"):
        for k in ("R@5", "MRR@10"):
            pt = metrics.paired_bootstrap(per[base][k], per["graph_hybrid"][k])
            out.setdefault("paired_graph_minus", {}).setdefault(base, {})[k] = pt
            print(f"graph - {base} [{k}]: delta={pt['delta']:+.4f} p={pt['p_value']:.4f}", flush=True)

    (HERE / "results" / "graph_hybrid_squad.json").write_text(json.dumps(out, indent=2, default=float))
    print("saved benchmarks/results/graph_hybrid_squad.json", flush=True)


if __name__ == "__main__":
    main()
