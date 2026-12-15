"""Expand acronyms in a question before retrieval.

Documents often spell a term out ("small language models") while users, and
especially speech-to-text, produce the acronym ("SLM"). The keyword half of
hybrid search cannot match the two, and a strict prompt then refuses. Adding
the long form to the query fixes both.
"""

import re

from app.core.config import settings

DEFAULT_ACRONYMS = {
    "SLM": "small language model",
    "LLM": "large language model",
    "RAG": "retrieval augmented generation",
    "KD": "knowledge distillation",
    "LoRA": "low-rank adaptation",
    "ASR": "automatic speech recognition",
    "STT": "speech to text",
    "TTS": "text to speech",
    "NLP": "natural language processing",
}


def acronym_map() -> dict[str, str]:
    """Defaults plus QUERY_ACRONYMS from settings ("SLM=small language model; KD=...")."""
    mapping = dict(DEFAULT_ACRONYMS)
    for pair in settings.QUERY_ACRONYMS.split(";"):
        if "=" in pair:
            short, long = pair.split("=", 1)
            if short.strip() and long.strip():
                mapping[short.strip()] = long.strip()
    return mapping


def expand_query(text: str) -> tuple[str, dict[str, str]]:
    """Return (query with long forms appended, {acronym: long form} that were found).

    Matches whole words, case-sensitively for the acronym, with an optional plural "s"
    ("SLMs"). Skips an acronym whose long form is already in the question.
    """
    found: dict[str, str] = {}
    lower = text.lower()
    for short, long in acronym_map().items():
        if long.lower() in lower:
            continue
        if re.search(rf"\b{re.escape(short)}s?\b", text):
            found[short] = long
    if not found:
        return text, {}
    extra = " ".join(f"({short} = {long})" for short, long in found.items())
    return f"{text} {extra}", found
