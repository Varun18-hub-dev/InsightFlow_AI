"""Add voice_turns table for the voice pipeline

Revision ID: 002
Revises: 001
Create Date: 2026-12-15 00:00:00.000000

"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = '002'
down_revision = '001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'voice_turns',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('conversation_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('failed_stage', sa.String(16)),
        sa.Column('error_type', sa.String(100)),
        sa.Column('error_message', sa.Text()),
        sa.Column('injected_fault', sa.String(32)),
        sa.Column('stt_provider', sa.String(32)),
        sa.Column('audio_duration_s', sa.Float()),
        sa.Column('transcript', sa.Text()),
        sa.Column('stt_language', sa.String(8)),
        sa.Column('stt_language_prob', sa.Float()),
        sa.Column('stt_avg_logprob', sa.Float()),
        sa.Column('stt_no_speech_prob', sa.Float()),
        sa.Column('retrieved_count', sa.Integer()),
        sa.Column('reranked_count', sa.Integer()),
        sa.Column('top_score', sa.Float()),
        sa.Column('llm_model', sa.String(100)),
        sa.Column('answer', sa.Text()),
        sa.Column('answer_type', sa.String(16)),
        sa.Column('tts_provider', sa.String(32)),
        sa.Column('tts_chars', sa.Integer()),
        sa.Column('tts_audio_bytes', sa.Integer()),
        sa.Column('decode_ms', sa.Integer()),
        sa.Column('stt_ms', sa.Integer()),
        sa.Column('retrieval_ms', sa.Integer()),
        sa.Column('rerank_ms', sa.Integer()),
        sa.Column('llm_ms', sa.Integer()),
        sa.Column('tts_ms', sa.Integer()),
        sa.Column('total_ms', sa.Integer()),
        sa.Column('created_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_voice_turns_user_id', 'voice_turns', ['user_id'])
    op.create_index('ix_voice_turns_conversation_id', 'voice_turns', ['conversation_id'])
    op.create_index('ix_voice_turns_status', 'voice_turns', ['status'])
    op.create_index('ix_voice_turns_failed_stage', 'voice_turns', ['failed_stage'])
    op.create_index('ix_voice_turns_injected_fault', 'voice_turns', ['injected_fault'])
    op.create_index('ix_voice_turns_created_at', 'voice_turns', ['created_at'])


def downgrade() -> None:
    op.drop_table('voice_turns')
