"""
RAG Agent node: configurable retrieval → reranking → LLM → citations.
"""
import time

import structlog

from app.agents.state import AgentState
from app.core.prompt_manager import prompt_manager
from app.llm.factory import LLMProviderFactory
from app.retrieval.pipeline import build_context, retrieve_context

logger = structlog.get_logger()

async def run_rag_agent(state: AgentState) -> AgentState:
    start_time = time.time()
    db = state.get("db")
    user_id = state["user_id"]
    query = state["query"]

    try:
        mode = state.get("retrieval_mode", "hybrid")
        retrieved, reranked = await retrieve_context(
            db, query, user_id, state.get("document_ids") or [], mode
        )

        if not reranked:
            return {
                **state,
                "retrieved_chunks": retrieved,
                "reranked_chunks": [],
                "answer": "I could not find relevant information in your documents to answer this question.",
                "sources": [],
                "confidence": 0.0,
                "metadata": {"latency": time.time() - start_time, "retrieval_mode": mode, "graph_hops": 0}
            }

        # Build context
        context, sources = build_context(reranked)

        # Load prompts
        system_prompt = prompt_manager.get_prompt("rag", "system")
        answer_prompt = prompt_manager.render("rag", "answer", context=context, question=query)

        # Call LLM
        provider = LLMProviderFactory.get_provider()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": answer_prompt}
        ]

        answer = await provider.chat(messages)
        latency = time.time() - start_time

        # Confidence based on top chunk score
        confidence = min(reranked[0].score if reranked else 0.0, 1.0)

        logger.info("rag_agent_complete", latency=latency, sources=len(sources), chunks=len(reranked))

        return {
            **state,
            "retrieved_chunks": retrieved,
            "reranked_chunks": reranked,
            "context": context,
            "answer": answer,
            "sources": sources,
            "confidence": round(confidence, 4),
            "metadata": {
                "retrieval_mode": mode,
                "graph_hops": sum("graph_link" in s for s in sources),
                "latency": round(latency, 3),
                "retrieved_count": len(retrieved),
                "reranked_count": len(reranked),
                "model": provider.get_model_name()
            }
        }
    except Exception as e:
        logger.error("rag_agent_failed", error=str(e))
        return {
            **state,
            "answer": "An error occurred while processing your question.",
            "sources": [],
            "confidence": 0.0,
            "error": str(e),
            "metadata": {"latency": time.time() - start_time}
        }
