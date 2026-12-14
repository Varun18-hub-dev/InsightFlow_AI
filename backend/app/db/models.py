import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from app.db.base import Base


class User(Base):
    __tablename__ = "users"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String, unique=True, index=True, nullable=False)
    full_name = Column(String, nullable=False)
    hashed_password = Column(String, nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    documents = relationship("Document", back_populates="user")
    conversations = relationship("Conversation", back_populates="user")

class Document(Base):
    __tablename__ = "documents"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), index=True)
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    document_type = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    status = Column(String, default="pending")
    page_count = Column(Integer, nullable=True)
    chunk_count = Column(Integer, nullable=True)
    error_message = Column(String, nullable=True)
    doc_metadata = Column("metadata", JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("User", back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document")

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"), index=True)
    user_id = Column(UUID(as_uuid=True), index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)
    chunk_metadata = Column(JSON, nullable=False)
    embedding_id = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")

class Conversation(Base):
    __tablename__ = "conversations"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), index=True)
    title = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation")

class Message(Base):
    __tablename__ = "messages"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(UUID(as_uuid=True), ForeignKey("conversations.id"), index=True)
    user_id = Column(UUID(as_uuid=True), index=True)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    sources = Column(JSON, nullable=True)
    msg_metadata = Column("metadata", JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    conversation = relationship("Conversation", back_populates="messages")
    feedback = relationship("UserFeedback", back_populates="message")

class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True)
    name = Column(String, nullable=False)
    status = Column(String, default="pending")
    config = Column(JSON, nullable=False)
    results = Column(JSON, nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True)
    name = Column(String, nullable=False)
    status = Column(String, default="pending")  # pending, running, completed, failed
    config = Column(JSON, nullable=False)
    results = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

class UserFeedback(Base):
    __tablename__ = "user_feedback"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    message_id = Column(UUID(as_uuid=True), ForeignKey("messages.id"), index=True)
    user_id = Column(UUID(as_uuid=True), index=True)
    rating = Column(String, nullable=False)
    feedback_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    message = relationship("Message", back_populates="feedback")

class VoiceTurn(Base):
    """One spoken question and its answer, with per-stage signals for root-cause analysis."""
    __tablename__ = "voice_turns"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), index=True, nullable=False)
    conversation_id = Column(UUID(as_uuid=True), index=True, nullable=True)
    status = Column(String(16), nullable=False, index=True)  # ok | degraded | failed
    failed_stage = Column(String(16), nullable=True, index=True)
    error_type = Column(String(100), nullable=True)
    error_message = Column(Text, nullable=True)
    injected_fault = Column(String(32), nullable=True, index=True)

    stt_provider = Column(String(32), nullable=True)
    audio_duration_s = Column(Float, nullable=True)
    transcript = Column(Text, nullable=True)
    stt_language = Column(String(8), nullable=True)
    stt_language_prob = Column(Float, nullable=True)
    stt_avg_logprob = Column(Float, nullable=True)
    stt_no_speech_prob = Column(Float, nullable=True)

    retrieved_count = Column(Integer, nullable=True)
    reranked_count = Column(Integer, nullable=True)
    top_score = Column(Float, nullable=True)

    llm_model = Column(String(100), nullable=True)
    answer = Column(Text, nullable=True)
    answer_type = Column(String(16), nullable=True)  # answered | not_found | empty

    tts_provider = Column(String(32), nullable=True)
    tts_chars = Column(Integer, nullable=True)
    tts_audio_bytes = Column(Integer, nullable=True)

    decode_ms = Column(Integer, nullable=True)
    stt_ms = Column(Integer, nullable=True)
    retrieval_ms = Column(Integer, nullable=True)
    rerank_ms = Column(Integer, nullable=True)
    llm_ms = Column(Integer, nullable=True)
    tts_ms = Column(Integer, nullable=True)
    total_ms = Column(Integer, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)
