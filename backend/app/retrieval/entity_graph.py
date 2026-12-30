"""Local GraphRAG: traverse a query-time chunk → entity → chunk graph."""

import re
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import replace

from .base_retriever import RetrievedChunk

# A conservative, inspectable mention extractor. IDs, acronyms, proper names,
# and mixed-case brands are useful bridges across business documents.
_MENTION = re.compile(
    r"(?<![\w-])(?:[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|"
    r"[A-Z][a-zA-Z0-9]+(?: [A-Z][a-zA-Z0-9]+){0,3})(?![\w-])"
)
_COMMON = set(
    "A An The This That These Those From For By In On At Of To As With And Or "
    "It He She They We Our Newest Note Section Page Chapter Table Figure "
    "What Who Which When Why How Where Document Source Introduction Overview "
    "Summary Appendix Report Policy Version".split()
)
_STOP = set("a an the of to for from in is was who what which where does how when and by".split())
MAX_ENTITIES = 24
MAX_BRANCHES = 8
MAX_HOPS = 2
Lookup = Callable[[list[str]], Awaitable[list[RetrievedChunk]]]


def mentions(text: str) -> dict[str, str]:
    """Map normalized entity keys to labels, preserving first mention order."""
    entities = {}
    for match in _MENTION.finditer(text):
        words = match.group().split()
        while words and words[0] in _COMMON:
            words.pop(0)
        label = " ".join(words)
        if len(label) < 3 or len(label) > 80 or label.isdigit():
            continue
        if "-" in label and label.islower() and not any(c.isdigit() for c in label):
            continue
        entities.setdefault(label.lower(), label)
        if len(entities) == MAX_ENTITIES:
            break
    return entities


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[\w-]+", text.lower())) - _STOP


async def expand_graph(
    query: str, ranked: list[RetrievedChunk], lookup: Lookup, top_k: int
) -> list[RetrievedChunk]:
    """Keep the strongest seed, add one connected path, fill from hybrid.

    Only expand newly encountered entities. Edges are undirected mentions,
    never assertions. Bounded breadth-first search keeps a full parent chain
    for each candidate so that a cited passage never loses its bridge.
    """
    if not ranked or top_k < 2:
        return ranked[:top_k]
    seed = ranked[0]
    wanted = _terms(query) - _terms(seed.content)
    visited = {seed.id}
    expanded = set()
    frontier = [[seed]]
    paths = []
    for _ in range(min(MAX_HOPS, top_k - 1)):
        parents = {}
        for path in frontier:
            for key, label in mentions(path[-1].content).items():
                if key not in expanded and len(parents) < MAX_ENTITIES:
                    parents.setdefault(key, (path, label))
        if not parents:
            break
        expanded.update(parents)
        adjacency = defaultdict(list)
        for chunk in await lookup(list(parents)):
            if chunk.id in visited:
                continue
            for key in mentions(chunk.content):
                if key in parents:
                    adjacency[key].append(chunk)
                    visited.add(chunk.id)

        candidates = {}
        for key, neighbors in adjacency.items():
            path, label = parents[key]
            for chunk in neighbors:
                # Prefer unseen question terms, then rarer bridges and other documents.
                overlap = len(wanted & _terms(chunk.content))
                distinct = chunk.metadata.get("document_id") != path[-1].metadata.get("document_id")
                priority = (overlap, distinct, 1 / len(neighbors), -len(path))
                if chunk.id in candidates and candidates[chunk.id][0] >= priority:
                    continue
                link = {"entity": label, "parent_chunk_id": path[-1].id, "hop": len(path)}
                linked = replace(chunk, metadata={**chunk.metadata, "graph_link": link})
                candidates[chunk.id] = (priority, [*path, linked])
        best = sorted(candidates.values(), key=lambda item: item[0], reverse=True)[:MAX_BRANCHES]
        if not best:
            break
        paths.extend(best)
        frontier = [path for _, path in best]

    if not paths:
        return ranked[:top_k]
    _, selected = max(paths, key=lambda item: item[0])
    used = {chunk.id for chunk in selected}
    combined = selected + [c for c in ranked if c.id not in used]
    return [replace(c, rank=i) for i, c in enumerate(combined[:top_k])]
