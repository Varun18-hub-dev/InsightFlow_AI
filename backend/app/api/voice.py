"""Voice endpoints: ask a question by voice, inspect logged voice turns."""

import base64
import uuid
from datetime import datetime

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.config import settings
from app.db.base import get_db
from app.db.models import Conversation, Message, User, VoiceTurn
from app.services.redis_service import get_redis_service
from app.voice import faults
from app.voice.pipeline import VoicePipeline
from app.voice.stt import get_stt
from app.voice.tts import get_tts

router = APIRouter()
logger = structlog.get_logger()


def build_pipeline() -> VoicePipeline:
    from app.llm.factory import LLMProviderFactory
    from app.reranking.factory import get_reranker
    from app.retrieval.hybrid_retriever import HybridRetriever

    return VoicePipeline(
        stt=get_stt(),
        tts=get_tts(),
        retriever_factory=HybridRetriever,
        reranker=get_reranker(),
        llm=LLMProviderFactory.get_provider(),
    )


async def _get_or_create_conversation(db: AsyncSession, user: User, conversation_id: str | None, title: str):
    if conversation_id:
        try:
            conv_uuid = uuid.UUID(conversation_id)
        except ValueError:
            conv_uuid = None
        if conv_uuid:
            res = await db.execute(
                select(Conversation).where(Conversation.id == conv_uuid, Conversation.user_id == user.id)
            )
            conv = res.scalar_one_or_none()
            if conv:
                return conv
    conv = Conversation(user_id=user.id, title=(title or "Voice question")[:50])
    db.add(conv)
    await db.flush()
    return conv


@router.get("/voice/faults")
async def list_faults(current_user: User = Depends(get_current_user)):
    return {"enabled": settings.VOICE_FAULT_INJECTION_ENABLED, "faults": faults.FAULTS}


@router.post("/voice/turn")
async def voice_turn(
    audio: UploadFile = File(...),
    conversation_id: str | None = Form(None),
    fault: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """One spoken question in, one answer out (text + optional speech)."""
    user_id = str(current_user.id)

    if not await get_redis_service().rate_limit_check(user_id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")

    if fault:
        if not settings.VOICE_FAULT_INJECTION_ENABLED:
            raise HTTPException(status_code=403, detail="Fault injection is disabled on this server.")
        try:
            fault = faults.validate_fault(fault)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    if len(audio_bytes) > settings.VOICE_MAX_AUDIO_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Audio larger than {settings.VOICE_MAX_AUDIO_MB} MB.")

    result = await build_pipeline().run(
        audio_bytes=audio_bytes,
        user_id=user_id,
        db=db,
        conversation_id=conversation_id,
        fault=fault,
    )
    rec = result.record

    # Put the exchange in the normal chat history (only if we got a transcript).
    conv = None
    message_id = None
    if rec.transcript:
        conv = await _get_or_create_conversation(db, current_user, conversation_id, rec.transcript)
        rec.conversation_id = str(conv.id)
        db.add(Message(
            conversation_id=conv.id, user_id=current_user.id, role="user",
            content=rec.transcript, msg_metadata={"voice": True},
        ))
        if rec.answer:
            asst = Message(
                conversation_id=conv.id, user_id=current_user.id, role="assistant",
                content=rec.answer, sources=result.sources,
                msg_metadata=_voice_metadata(rec, len(result.sources), result.context_characters),
            )
            db.add(asst)
            await db.flush()
            message_id = str(asst.id)
        conv.updated_at = datetime.utcnow()

    row = rec.to_row()
    row["user_id"] = current_user.id
    row["conversation_id"] = conv.id if conv else None
    turn = VoiceTurn(**row)
    db.add(turn)
    await db.commit()

    timings = {f"{s}_ms": getattr(rec, f"{s}_ms") for s in STAGE_KEYS}
    return {
        "turn_id": str(turn.id),
        "conversation_id": str(conv.id) if conv else None,
        "message_id": message_id,
        "status": rec.status,
        "failed_stage": rec.failed_stage,
        "error": rec.error_message,
        "injected_fault": rec.injected_fault,
        "transcript": rec.transcript,
        "answer": rec.answer,
        "answer_type": rec.answer_type,
        "sources": result.sources,
        "retrieval": {
            "retrieved_count": rec.retrieved_count,
            "reranked_count": rec.reranked_count,
            "top_score": rec.top_score,
            "context_characters": result.context_characters or None,
        },
        "stt": {
            "provider": rec.stt_provider,
            "language": rec.stt_language,
            "language_prob": rec.stt_language_prob,
            "avg_logprob": rec.stt_avg_logprob,
            "no_speech_prob": rec.stt_no_speech_prob,
        },
        "timings": timings,
        "audio_base64": base64.b64encode(result.audio).decode() if result.audio else None,
        "audio_mime": result.audio_mime,
    }


@router.get("/voice/turns")
async def list_voice_turns(
    limit: int = Query(50, ge=1, le=500),
    status: str | None = Query(None),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    stmt = select(VoiceTurn).where(VoiceTurn.user_id == current_user.id)
    if status:
        stmt = stmt.where(VoiceTurn.status == status)
    stmt = stmt.order_by(VoiceTurn.created_at.desc()).limit(limit)
    rows = (await db.execute(stmt)).scalars().all()
    return [_turn_dict(t) for t in rows]


@router.get("/voice/turns/{turn_id}")
async def get_voice_turn(
    turn_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    try:
        tid = uuid.UUID(turn_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid turn ID") from None
    turn = (await db.execute(
        select(VoiceTurn).where(VoiceTurn.id == tid, VoiceTurn.user_id == current_user.id)
    )).scalar_one_or_none()
    if not turn:
        raise HTTPException(status_code=404, detail="Voice turn not found")
    return _turn_dict(turn)


STAGE_KEYS = ("decode", "stt", "retrieval", "rerank", "llm", "tts", "total")


def _voice_metadata(rec, sources_count: int, context_characters: int = 0) -> dict:
    """Metadata stored on the assistant message so the chat UI can show the stage breakdown."""
    return {
        "voice": True,
        "intent": "Voice QA",
        "model": rec.llm_model,
        "retrieved_count": rec.retrieved_count,
        "reranked_count": rec.reranked_count,
        "sources_count": sources_count,
        "context_characters": context_characters or None,
        "response_time_seconds": round(rec.total_ms / 1000, 2) if rec.total_ms else None,
        "stt_language": rec.stt_language,
        "stt_avg_logprob": rec.stt_avg_logprob,
        "voice_status": rec.status,
        "voice_failed_stage": rec.failed_stage,
        "voice_timings": {f"{s}_ms": getattr(rec, f"{s}_ms") for s in STAGE_KEYS},
    }


def _turn_dict(t: VoiceTurn) -> dict:
    d = {c.name: getattr(t, c.name) for c in VoiceTurn.__table__.columns}
    for k in ("id", "user_id", "conversation_id"):
        d[k] = str(d[k]) if d[k] else None
    return d
