"""Voice turn pipeline: audio -> STT -> retrieval -> rerank -> LLM -> TTS.

Every stage is timed and its key signals recorded in a VoiceTurnRecord, which
is saved to the voice_turns table whether the turn succeeds or not. A failure
in one stage is caught and tagged with that stage name, so a bad call can be
traced to the exact component instead of a generic 500.
"""

import asyncio
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import structlog

from app.core.config import settings
from app.core.prompt_manager import prompt_manager
from app.retrieval.query_expansion import expand_query
from app.voice import faults
from app.voice.stt import BaseSTT, decode_audio
from app.voice.tts import BaseTTS

logger = structlog.get_logger()

NOT_FOUND_PREFIX = "NOT FOUND:"

# Appended to the shared RAG prompt for voice only, so text-chat benchmarks are unaffected.
VOICE_ANSWER_INSTRUCTIONS = (
    "\n\nThe question was spoken aloud and transcribed, so it may be informal or use an "
    "acronym the documents spell out in full. If the context covers the topic, answer from it "
    "even when the wording differs from the question. Reply NOT FOUND only when the context "
    "has nothing relevant. When asked what a term means, explain what it refers to in these "
    "documents rather than looking for a textbook definition. Reply in the same language as "
    "the question, in plain sentences."
)
STAGES = ("decode", "stt", "retrieval", "rerank", "llm", "tts")


@dataclass
class VoiceTurnRecord:
    """One row of voice_turns. Field names match the table columns."""

    user_id: str
    conversation_id: str | None = None
    status: str = "ok"  # ok | degraded (answered, no audio) | failed
    failed_stage: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    injected_fault: str | None = None

    # STT
    stt_provider: str | None = None
    audio_duration_s: float | None = None
    transcript: str | None = None
    stt_language: str | None = None
    stt_language_prob: float | None = None
    stt_avg_logprob: float | None = None
    stt_no_speech_prob: float | None = None

    # Retrieval
    retrieved_count: int | None = None
    reranked_count: int | None = None
    top_score: float | None = None

    # LLM
    llm_model: str | None = None
    answer: str | None = None
    answer_type: str | None = None  # answered | not_found | empty

    # TTS
    tts_provider: str | None = None
    tts_chars: int | None = None
    tts_audio_bytes: int | None = None

    # Latency per stage, milliseconds
    decode_ms: int | None = None
    stt_ms: int | None = None
    retrieval_ms: int | None = None
    rerank_ms: int | None = None
    llm_ms: int | None = None
    tts_ms: int | None = None
    total_ms: int | None = None

    def to_row(self) -> dict:
        return asdict(self)


@dataclass
class VoiceTurnResult:
    record: VoiceTurnRecord
    sources: list[dict] = field(default_factory=list)
    context_characters: int = 0
    audio: bytes | None = None
    audio_mime: str | None = None


class StageError(Exception):
    def __init__(self, stage: str, original: BaseException):
        super().__init__(str(original))
        self.stage = stage
        self.original = original


_DOC_REF = r"\.(?:pdf|docx?|txt|md|csv|pptx?|xlsx?)\b"


def speakable(answer: str) -> str:
    """Turn the RAG answer into something worth saying out loud.

    Drops citations in any form the LLM uses: (Source: a.pdf, Page 2), [Source: ...],
    (*a.pdf*, Page 3 and Page 6), (a.pdf, p. 4), plus leftover markdown symbols.
    """
    text = re.sub(r"[\(\[][^\)\]]*?(?:Source:|" + _DOC_REF + r")[^\)\]]*[\)\]]", "", answer,
                  flags=re.IGNORECASE)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    if text.strip().upper().startswith(NOT_FOUND_PREFIX):
        text = "Sorry, I couldn't find that in your documents. " + text.strip()[len(NOT_FOUND_PREFIX):]
    return re.sub(r"\s+", " ", text).strip()


# Refusals the LLM writes in its own words instead of the "NOT FOUND:" prefix.
_SOFT_REFUSAL = re.compile(
    r"\b(could ?n[o']t|cannot|can't|unable to) (find|locate|determine)\b"
    r"|\b(do|does) not (contain|mention|provide|define)\b"
    r"|\bnot enough information\b|\binsufficient information\b",
    re.IGNORECASE,
)


def classify_answer(answer: str) -> str:
    text = answer.strip()
    if not text:
        return "empty"
    if text.upper().startswith(NOT_FOUND_PREFIX):
        return "not_found"
    # Only look at the opening sentence: a real answer may say "the paper does not define X"
    # later on while still answering.
    first_sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    if _SOFT_REFUSAL.search(first_sentence):
        return "not_found"
    return "answered"


class VoicePipeline:
    def __init__(
        self,
        stt: BaseSTT,
        tts: BaseTTS,
        retriever_factory: Callable,
        reranker,
        llm,
        decoder: Callable[[bytes], np.ndarray] = decode_audio,
    ):
        self.stt = stt
        self.tts = tts
        self.retriever_factory = retriever_factory
        self.reranker = reranker
        self.llm = llm
        self.decoder = decoder

    async def _timed(self, rec: VoiceTurnRecord, stage: str, coro):
        start = time.perf_counter()
        try:
            return await coro
        except Exception as e:  # noqa: BLE001 - re-raised with the stage attached
            raise StageError(stage, e) from e
        finally:
            elapsed = int((time.perf_counter() - start) * 1000)
            setattr(rec, f"{stage}_ms", elapsed)
            logger.info("voice_stage", stage=stage, elapsed_ms=elapsed, user_id=rec.user_id)

    async def run(
        self,
        audio_bytes: bytes,
        user_id: str,
        db=None,
        conversation_id: str | None = None,
        fault: str | None = None,
    ) -> VoiceTurnResult:
        rec = VoiceTurnRecord(
            user_id=user_id,
            conversation_id=conversation_id,
            injected_fault=fault,
            stt_provider=self.stt.name,
            tts_provider=self.tts.name,
        )
        result = VoiceTurnResult(record=rec)
        t0 = time.perf_counter()

        try:
            await self._answer(rec, result, audio_bytes, user_id, db, fault)
        except StageError as e:
            rec.status = "failed"
            rec.failed_stage = e.stage
            rec.error_type = type(e.original).__name__
            rec.error_message = str(e.original)[:1000] or rec.error_type
            logger.error("voice_turn_failed", stage=e.stage, error_type=rec.error_type, error=rec.error_message)

        # TTS runs only if we have an answer. Its failure degrades the turn, it doesn't fail it.
        if rec.status == "ok" and rec.answer:
            try:
                await self._speak(rec, result, fault)
            except StageError as e:
                rec.status = "degraded"
                rec.failed_stage = e.stage
                rec.error_type = type(e.original).__name__
                rec.error_message = str(e.original)[:1000] or rec.error_type
                logger.warning("voice_tts_failed", error_type=rec.error_type, error=rec.error_message)

        rec.total_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "voice_turn_complete",
            status=rec.status,
            failed_stage=rec.failed_stage,
            answer_type=rec.answer_type,
            total_ms=rec.total_ms,
            fault=fault,
        )
        return result

    async def _answer(self, rec, result, audio_bytes, user_id, db, fault):
        # 1. Decode container (webm/ogg/wav) -> 16 kHz float32
        async def _decode():
            return await asyncio.to_thread(self.decoder, audio_bytes)

        audio = await self._timed(rec, "decode", _decode())
        if fault == "stt_noise":
            audio = faults.add_noise(audio, snr_db=0.0)

        # 2. Speech to text
        tr = await self._timed(rec, "stt", self.stt.transcribe(audio))
        text = tr.text
        if fault == "stt_mishear":
            text = faults.garble_key_term(text)
        rec.transcript = text
        rec.audio_duration_s = tr.audio_duration_s
        rec.stt_language = tr.language
        rec.stt_language_prob = tr.language_probability
        rec.stt_avg_logprob = tr.avg_logprob
        rec.stt_no_speech_prob = tr.no_speech_prob
        if not text.strip():
            raise StageError("stt", ValueError("Empty transcript (silence, noise, or unsupported language)"))

        # 3. Retrieval (acronyms expanded: documents spell out what speech abbreviates)
        query, expansions = expand_query(text)
        if expansions:
            logger.info("voice_query_expanded", expansions=expansions)
        filters = {"user_id": user_id}
        if fault == "retrieval_empty":
            filters = {"user_id": "00000000-0000-0000-0000-000000000000"}
        retriever = self.retriever_factory(db)
        retrieved = await self._timed(
            rec, "retrieval",
            retriever.retrieve(query=query, filters=filters, final_top_k=settings.TOP_K_RETRIEVAL),
        )
        rec.retrieved_count = len(retrieved)
        rec.top_score = round(float(max(c.score for c in retrieved)), 4) if retrieved else None

        # 4. Rerank
        reranked = await self._timed(
            rec, "rerank", self.reranker.rerank(query, retrieved, top_k=settings.TOP_K_RERANK)
        )
        rec.reranked_count = len(reranked)

        context_parts = []
        for chunk in reranked:
            meta = chunk.metadata or {}
            fname = meta.get("filename", "doc")
            page = meta.get("page_number", "?")
            context_parts.append(f"[Source: {fname}, Page {page}]\n{chunk.content}")
            result.sources.append({
                "document": fname,
                "page": page,
                "chunk_id": chunk.id,
                "score": round(chunk.score, 4),
                "snippet": (chunk.content or "").strip(),
            })

        # 5. LLM
        result.context_characters = sum(len(p) for p in context_parts)
        context = "\n\n---\n\n".join(context_parts) if context_parts else "No context available."
        system_prompt = prompt_manager.get_prompt("rag", "system")
        answer_prompt = prompt_manager.render("rag", "answer", context=context, question=query)
        answer_prompt += VOICE_ANSWER_INSTRUCTIONS
        rec.llm_model = self.llm.get_model_name() if hasattr(self.llm, "get_model_name") else None
        timeout = faults.LLM_TIMEOUT_FAULT_SECONDS if fault == "llm_timeout" else settings.VOICE_LLM_TIMEOUT_SECONDS
        answer = await self._timed(
            rec, "llm",
            asyncio.wait_for(
                self.llm.chat(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": answer_prompt},
                    ],
                    temperature=settings.VOICE_LLM_TEMPERATURE,
                ),
                timeout=timeout,
            ),
        )
        answer = (answer or "").strip()
        rec.answer = answer
        rec.answer_type = classify_answer(answer)
        if rec.answer_type == "empty":
            raise StageError("llm", ValueError("LLM returned an empty answer"))

    async def _speak(self, rec, result, fault):
        spoken = speakable(rec.answer)
        rec.tts_chars = len(spoken)

        async def _synth():
            if fault == "slow_tts":
                await asyncio.sleep(faults.SLOW_TTS_DELAY_SECONDS)
            if fault == "tts_fail":
                raise ConnectionError("TTS provider unreachable (injected fault)")
            return await self.tts.synthesize(spoken, rec.stt_language)

        audio = await self._timed(rec, "tts", _synth())
        if audio:
            result.audio = audio
            result.audio_mime = self.tts.mime_type
            rec.tts_audio_bytes = len(audio)
