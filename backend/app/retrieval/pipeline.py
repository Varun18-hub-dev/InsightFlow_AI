"""One retrieval path for LangGraph document QA and streaming chat."""

from time import perf_counter

import structlog
from sqlalchemy import Text, any_, select
from sqlalchemy.dialects.postgresql import array
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import DocumentChunk
from app.reranking.factory import get_reranker

from .base_retriever import RetrievalMode, RetrievedChunk
from .entity_graph import expand_graph
from .hybrid_retriever import HybridRetriever
from .semantic_retriever import SemanticRetriever

logger = structlog.get_logger()


async def graph_neighbors(
    db: AsyncSession, user_id: str, document_ids: list[str], keys: list[str]
) -> list[RetrievedChunk]:
    """Fetch a bounded neighborhood. Exact mention matches are checked in Python."""
    if not keys:
        return []
    # Extracted keys contain only letters, digits, spaces and hyphens.
    patterns = array([f"%{key}%" for key in keys], type_=Text)
    stmt = select(DocumentChunk).where(
        DocumentChunk.user_id == user_id, DocumentChunk.content.ilike(any_(patterns))
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    rows = await db.scalars(stmt.order_by(DocumentChunk.id).limit(100))
    return [
        RetrievedChunk(
            id=row.embedding_id,
            content=row.content,
            score=0.0,  # An edge has no vector similarity.
            metadata={**row.chunk_metadata, "document_id": str(row.document_id)},
        )
        for row in rows
    ]


async def retrieve_context(
    db: AsyncSession,
    query: str,
    user_id: str,
    document_ids: list[str],
    mode: RetrievalMode,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    if not user_id:
        raise ValueError("Retrieval requires a user")
    filters: dict = {"user_id": user_id}
    if document_ids:
        filters["document_id"] = {"$in": document_ids}
    limit = settings.TOP_K_RETRIEVAL
    start = perf_counter()
    if mode == "vector":
        hits = await SemanticRetriever().retrieve(query, top_k=limit, filters=filters)
    elif mode in ("hybrid", "graph"):
        hits = await HybridRetriever(db).retrieve(
            query, top_k_semantic=limit, top_k_keyword=limit, filters=filters, final_top_k=limit
        )
    else:
        raise ValueError("Unknown retrieval mode")

    retrieved_at = perf_counter()
    top_k = settings.TOP_K_RERANK
    ranked = await get_reranker().rerank(query, hits, top_k=top_k)
    reranked_at = perf_counter()
    if mode == "graph":

        async def lookup(keys: list[str]) -> list[RetrievedChunk]:
            return await graph_neighbors(db, user_id, document_ids, keys)

        ranked = await expand_graph(query, ranked, lookup, top_k)
        original = {hit.id for hit in hits}
        hits = [*hits, *(chunk for chunk in ranked if chunk.id not in original)]
    logger.info(
        "retrieval_completed",
        mode=mode,
        retrieved_count=len(hits),
        context_count=len(ranked),
        retrieval_seconds=round(retrieved_at - start, 4),
        rerank_seconds=round(reranked_at - retrieved_at, 4),
        graph_seconds=round(perf_counter() - reranked_at, 4) if mode == "graph" else 0,
    )
    return hits, ranked


def build_context(chunks: list[RetrievedChunk]) -> tuple[str, list[dict]]:
    context_parts = []
    sources = []
    seen_ids = set()

    for chunk in chunks:
        if chunk.id in seen_ids:
            continue
        seen_ids.add(chunk.id)

        meta = chunk.metadata
        doc_name = meta.get("filename", meta.get("source", "Unknown Document"))
        page = meta.get("page_number", "N/A")

        context_parts.append(f"[Source: {doc_name}, Page {page}]\n{chunk.content}")
        sources.append(
            {
                "document": doc_name,
                "page": page,
                "chunk_id": chunk.id,
                "snippet": chunk.content.strip(),
                **(
                    {"graph_link": meta["graph_link"]}
                    if "graph_link" in meta
                    else {"score": round(chunk.score, 4)}
                ),
                "document_id": meta.get("document_id", ""),
            }
        )

    return "\n\n---\n\n".join(context_parts), sources
