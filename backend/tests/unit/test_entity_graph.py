from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agents.nodes.response_generator import run_response_generator
from app.db.schemas import ChatRequest
from app.retrieval.base_retriever import RetrievedChunk
from app.retrieval.entity_graph import expand_graph, mentions
from app.retrieval.pipeline import build_context


def hit(key, content):
    return RetrievedChunk(
        key, content, 0.7, {"document_id": key, "filename": "report", "page_number": 1}
    )


def test_mode_validation():
    assert ChatRequest(query="hello").retrieval_mode == "hybrid"
    with pytest.raises(ValidationError):
        ChatRequest(query="hello", retrieval_mode="typo")


def test_mentions():
    assert mentions("The Aspen Group uses TX-772 and PayPal.") == {
        "aspen group": "Aspen Group",
        "tx-772": "TX-772",
        "paypal": "PayPal",
    }
    assert not mentions("the note costs 100 dollars in a short-term loan.")


@pytest.mark.asyncio
async def test_two_links_preserve_bridge_even_with_same_filename_and_page():
    a = hit("a", "Orchid uses M-482.")
    b = hit("b", "M-482 is operated by Aspen Group.")
    c = hit("c", "Aspen Group has headquarters in Bengaluru.")
    d = hit("d", "M-4820 has headquarters in Delhi.")
    lookup = AsyncMock(return_value=[a, d, b, c, b])
    ranked = await expand_graph("Orchid headquarters", [a, d, c], lookup, 3)
    assert [chunk.id for chunk in ranked] == ["a", "b", "c"]
    assert lookup.await_count == 2
    assert "m-482" not in lookup.await_args.args[0]
    context, sources = build_context(ranked)
    assert "Bengaluru" in context and "Delhi" not in context
    assert sources[1]["graph_link"] == {"entity": "M-482", "parent_chunk_id": "a", "hop": 1}
    assert sources[2]["graph_link"] == {"entity": "Aspen Group", "parent_chunk_id": "b", "hop": 2}
    assert "score" not in sources[1]
    assert "graph_link" not in b.metadata
    assert (
        len(run_response_generator({"sources": sources, "retrieval_mode": "graph"})["sources"]) == 3
    )


@pytest.mark.asyncio
async def test_empty_single_and_unlinked_preserve_hybrid():
    lookup = AsyncMock(return_value=[])
    a = hit("a", "no names or identifiers")
    b = hit("b", "Project Orange")
    assert await expand_graph("x", [], lookup, 2) == []
    assert await expand_graph("x", [b, a], lookup, 1) == [b]
    assert await expand_graph("x", [a, b], lookup, 2) == [a, b]
    lookup.assert_not_awaited()
    assert await expand_graph("x", [b, a], lookup, 2) == [b, a]
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_cycles_and_budget():
    a, b = hit("a", "M-482"), hit("b", "M-482 and TX-123")
    lookup = AsyncMock(return_value=[a, b, b])
    assert [c.id for c in await expand_graph("M-482", [a], lookup, 6)] == ["a", "b"]
    assert lookup.await_count == 2
    lookup.reset_mock()
    assert len(await expand_graph("M-482", [a, b], lookup, 2)) == 2
    lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_comparison_measures_unique_document_support_without_leaking_labels(monkeypatch):
    from uuid import uuid4

    from benchmarks.compare_modes import Case, compare

    a, b = str(uuid4()), str(uuid4())
    first, second = hit(a, "seed"), hit(b, "answer")
    search = AsyncMock(side_effect=[([], []), ([], [first, first]), ([], [first, second])])
    monkeypatch.setattr("benchmarks.compare_modes.retrieve_context", search)
    result = await compare(None, "user", [Case(query="q", support_ids={a, b})])
    assert all(call.args[3] == [] for call in search.await_args_list)
    summary = result["summary"]
    assert summary["vector"]["empty_results"] == 1
    assert summary["hybrid"]["mean_support_recall"] == 0.5
    assert summary["graph"]["complete_evidence_rate"] == 1.0


@pytest.mark.asyncio
async def test_document_qa_uses_graph_and_supplies_evidence_to_model(
    monkeypatch, mock_llm_provider
):
    from app.agents.graph import run_graph

    a, b = hit("a", "Orchid uses M-482."), hit("b", "M-482 is in Chennai.")
    mock_llm_provider.chat.side_effect = ["DOCUMENT_QA", "Chennai"]
    monkeypatch.setattr(
        "app.llm.factory.LLMProviderFactory.get_provider", lambda: mock_llm_provider
    )
    monkeypatch.setattr(
        "app.retrieval.pipeline.HybridRetriever.retrieve", AsyncMock(return_value=[a])
    )
    lookup = AsyncMock(return_value=[b])
    monkeypatch.setattr("app.retrieval.pipeline.graph_neighbors", lookup)
    result = await run_graph(
        "Where is Orchid?", "u", None, document_ids=["a", "b"], retrieval_mode="graph"
    )
    assert result["answer"] == "Chennai"
    assert result["metadata"]["graph_hops"] == 1
    assert result["sources"][1]["graph_link"]["parent_chunk_id"] == "a"
    assert "Chennai" in mock_llm_provider.chat.await_args.args[0][1]["content"]
    assert lookup.await_args.args[1:3] == ("u", ["a", "b"])
