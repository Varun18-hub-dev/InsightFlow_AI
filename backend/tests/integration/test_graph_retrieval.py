"""Run the SQL retrieval path against isolated session-local PostgreSQL rows."""

import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.db.base import _get_async_database_url_and_args
from app.retrieval.keyword_retriever import KeywordRetriever
from app.retrieval.pipeline import graph_neighbors, retrieve_context
from app.services.pinecone_service import InMemoryVectorStore


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="Requires PostgreSQL")
async def test_graph_scope_and_fusion(monkeypatch):
    user, other = str(uuid4()), str(uuid4())
    docs = [str(uuid4()) for _ in range(4)]
    url, args = _get_async_database_url_and_args(os.environ["DATABASE_URL"])
    engine = create_async_engine(url, connect_args=args)
    store = InMemoryVectorStore()
    provider = AsyncMock()
    provider.embed_query.return_value = [1.0, 0.0]
    monkeypatch.setattr("app.retrieval.semantic_retriever.get_vector_store", lambda: store)
    monkeypatch.setattr(
        "app.retrieval.semantic_retriever.EmbeddingProviderFactory.get_provider", lambda: provider
    )
    try:
        async with AsyncSession(engine) as db:
            await db.execute(
                text("""
                CREATE TEMP TABLE document_chunks (
                    id uuid, document_id uuid, user_id uuid, chunk_index int, content text,
                    page_number int, chunk_metadata json, embedding_id text, created_at timestamp
                ) ON COMMIT DROP
            """)
            )
            for key, owner, doc, content in [
                ("seed", user, docs[0], "Orchid uses merchant M-482."),
                ("middle", user, docs[1], "M-482 is operated by Aspen Group."),
                ("end", user, docs[2], "Aspen Group has headquarters in Hyderabad."),
                ("outside", user, docs[3], "Orchid uses M-482. Headquarters in Goa."),
                ("foreign", other, docs[0], "Orchid uses M-482. Headquarters in Pune."),
            ]:
                await db.execute(
                    text("""
                    INSERT INTO document_chunks (id, document_id, user_id, content, chunk_metadata, embedding_id)
                    VALUES (:id, :doc, :owner, :content, '{}', :key)
                """),
                    dict(id=uuid4(), doc=doc, owner=owner, content=content, key=key),
                )
                if key not in {"middle", "end"}:
                    await store.upsert_vectors(
                        [
                            {
                                "id": key,
                                "values": [1.0, 0.0],
                                "metadata": {
                                    "user_id": owner,
                                    "document_id": doc,
                                    "content": content,
                                },
                            }
                        ]
                    )
            allowed = docs[:3]
            filters = {"user_id": user, "document_id": {"$in": allowed}}
            keywords = await KeywordRetriever(db).retrieve("Orchid", filters=filters)
            assert [hit.id for hit in keywords] == ["seed"]
            _, hybrid = await retrieve_context(db, "Orchid", user, allowed, "hybrid")
            assert [c.id for c in hybrid] == ["seed"]
            neighbors = await graph_neighbors(db, user, allowed, ["m-482"])
            assert {c.id for c in neighbors} == {"seed", "middle"}
            for mode in ("vector", "hybrid", "graph"):
                _, result = await retrieve_context(
                    db, "Where are the headquarters for Orchid?", user, allowed, mode
                )
                assert [c.id for c in result] == (
                    ["seed", "middle", "end"] if mode == "graph" else ["seed"]
                )
    finally:
        await engine.dispose()
