"""Compare document-level evidence coverage on an already indexed corpus.

Example: python -m benchmarks.compare_modes cases.jsonl --user-id <uuid>
Each line: {"query": "...", "support_ids": ["doc-uuid", ...]}
All modes search the user's entire corpus. Gold document IDs never filter retrieval.
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.config import settings
from app.db.base import AsyncSessionLocal
from app.retrieval.pipeline import retrieve_context


class Case(BaseModel):
    query: str = Field(min_length=1)
    support_ids: set[UUID] = Field(min_length=1)


async def compare(db, user_id: str, cases: list[Case]) -> dict:
    if not cases:
        raise ValueError("Supply at least one labeled question")
    modes = ["vector", "hybrid", "graph"]
    runs = {mode: [] for mode in modes}
    for i, case in enumerate(cases):
        gold = {str(doc) for doc in case.support_ids}
        # Rotate execution order so the same mode doesn't always warm up the stack.
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            start = perf_counter()
            _, context = await retrieve_context(db, case.query, user_id, [], mode)
            elapsed = (perf_counter() - start) * 1000
            found = {c.metadata.get("document_id") for c in context}
            runs[mode].append(
                {
                    "case": i + 1,
                    "recall": len(gold & found) / len(gold),
                    "complete": gold <= found,
                    "empty": not context,
                    "links": sum("graph_link" in c.metadata for c in context),
                    "ms": round(elapsed, 2),
                }
            )
    return {
        "questions": len(cases),
        "context_limit": settings.TOP_K_RERANK,
        "candidate_limit": settings.TOP_K_RETRIEVAL,
        "reranker": settings.RERANKER_TYPE,
        "summary": {
            mode: {
                "mean_support_recall": mean(r["recall"] for r in rows),
                "complete_evidence_rate": mean(r["complete"] for r in rows),
                "empty_results": sum(r["empty"] for r in rows),
                "median_ms": median(r["ms"] for r in rows),
            }
            for mode, rows in runs.items()
        },
        "runs": runs,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--user-id", required=True, type=UUID)
    parser.add_argument("--output", type=Path, default=Path("mode_results.json"))
    args = parser.parse_args()
    lines = args.cases.read_text(encoding="utf-8").splitlines()
    cases = [Case.model_validate_json(line) for line in lines if line.strip()]
    async with AsyncSessionLocal() as db:
        report = await compare(db, str(args.user_id), cases)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    asyncio.run(main())
