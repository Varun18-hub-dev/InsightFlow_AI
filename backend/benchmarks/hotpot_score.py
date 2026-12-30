"""Recompute paired metrics from recorded ranks, generations and answer audits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

MODES = ("vector", "hybrid", "graph")


def metrics(gold, ranked):
    gold = set(gold)
    if not gold or len(ranked) != 6 or len(set(ranked)) != 6:
        raise ValueError("Expected annotated support and six distinct retrieved documents")
    recall = {f"recall@{k}": len(gold.intersection(ranked[:k])) / len(gold) for k in (1, 3, 5, 6)}
    rr = next((1 / i for i, doc in enumerate(ranked, 1) if doc in gold), 0.0)
    return {**recall, "mrr@6": rr, "complete@6": int(gold.issubset(ranked))}


def read(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["id"], r["mode"]): r for r in rows}
    ids = list(dict.fromkeys(r["id"] for r in rows))
    if not rows or len(index) != len(rows) or set(index) != {(i, m) for i in ids for m in MODES}:
        raise ValueError(f"Incomplete or duplicate pairs in {path}")
    return index, ids


def fingerprint(rank, answer):
    data = [rank["id"], rank["mode"], rank["ranked"], answer["answer"]]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]


def latency(values):
    return dict(
        zip(("p50_ms", "p95_ms"), np.percentile(values, [50, 95]).round(3).tolist(), strict=True)
    )


def summarize(out):
    ranks, ids = read(out / "retrieval.csv")
    answers, subset = read(out / "answers.csv")
    audit_path = out / "audit.csv"
    audit = read(audit_path)[0] if audit_path.exists() else None
    if subset != ids[: len(subset)] or (audit is not None and audit.keys() != answers.keys()):
        raise ValueError("Mismatched generation or audit sample")
    for i in ids:
        if len({(ranks[i, m]["gold"], ranks[i, m]["type"]) for m in MODES}) != 1:
            raise ValueError("Inconsistent labels across modes")
    scores = {key: metrics(r["gold"].split(), r["ranked"].split()) for key, r in ranks.items()}
    result = {"retrieval_n": len(ids), "generation_n": len(subset)}
    for mode in MODES:
        retrieval = {k: mean(scores[i, mode][k] for i in ids) for k in scores[ids[0], mode]}
        retrieval.update(latency([float(ranks[i, mode]["ms"]) for i in ids]))
        retrieval["mean_cpu_ms"] = mean(float(ranks[i, mode]["cpu_ms"]) for i in ids)
        for kind in ("bridge", "comparison"):
            values = [scores[i, mode]["complete@6"] for i in ids if ranks[i, mode]["type"] == kind]
            retrieval[kind] = {"n": len(values), "complete": sum(values)}
        keys = [(i, mode) for i in subset]
        gen = {
            name: sum(int(answers[k][name]) for k in keys)
            for name in ("input_tokens", "output_tokens")
        }
        gen.update(latency([float(answers[k]["ms"]) for k in keys]))
        gen["paired_total"] = latency(
            [float(answers[k]["ms"]) + float(ranks[k]["ms"]) for k in keys]
        )
        gen["paired_cpu_seconds"] = (
            sum(float(answers[k]["cpu_ms"]) + float(ranks[k]["cpu_ms"]) for k in keys) / 1000
        )
        gen["api_usd"] = 0
        if audit is not None:
            for k in keys:
                if audit[k]["fingerprint"] != fingerprint(ranks[k], answers[k]):
                    raise ValueError("Audit does not match recorded generation")
            labels = [audit[k]["label"] for k in keys]
            if set(labels) - {"supported", "unsupported", "abstain", "invalid"}:
                raise ValueError("Unknown audit label")
            counts = {
                k: labels.count(k) for k in ("supported", "unsupported", "abstain", "invalid")
            }
            attempts = counts["supported"] + counts["unsupported"]
            gen.update(counts)
            gen["hallucination_rate"] = counts["unsupported"] / attempts if attempts else None
            gen["unsupported_per_query"] = counts["unsupported"] / len(keys)
        result[mode] = {"retrieval": retrieval, "reader": gen}
    # Resample question pairs together. The modes share the same index and queries.
    rng = np.random.default_rng(42)
    differences = np.array(
        [scores[i, "graph"]["complete@6"] - scores[i, "hybrid"]["complete@6"] for i in ids]
    )
    samples = rng.choice(differences, (10000, len(ids))).mean(axis=1)
    result["graph_minus_hybrid_complete"] = {
        "gains": int(sum(differences > 0)),
        "losses": int(sum(differences < 0)),
        "delta": differences.mean().item(),
        "paired_bootstrap_95": np.percentile(samples, [2.5, 97.5]).tolist(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    print(json.dumps(summarize(parser.parse_args().out), indent=2))
