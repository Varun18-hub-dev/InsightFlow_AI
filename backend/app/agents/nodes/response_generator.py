from app.agents.state import AgentState


def run_response_generator(state: AgentState) -> AgentState:
    """Assemble and format the final response."""
    answer = state.get("answer", "I was unable to generate a response.")
    sources = state.get("sources", [])

    # Preserve every source in graph paths, including same-page bridges.
    seen = set()
    deduped = []
    for s in sources:
        key = (s.get("document", ""), s.get("page", ""))
        if state.get("retrieval_mode") == "graph" and s.get("chunk_id"):
            key = s["chunk_id"]
        if key not in seen:
            seen.add(key)
            deduped.append(s)

    # Clean answer
    answer = answer.strip() if answer else "No response generated."

    return {**state, "answer": answer, "sources": deduped}
