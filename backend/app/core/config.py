import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "InsightFlow AI"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    ENVIRONMENT: str = "development"
    FRONTEND_URL: str = ""
    UPLOAD_DIR: str = "uploads"

    DATABASE_URL: str = "postgresql+asyncpg://user:password@localhost/dbname"
    REDIS_URL: str = "redis://localhost:6379/0"

    PINECONE_API_KEY: str = ""
    PINECONE_INDEX: str = "insightflow"
    PINECONE_INDEX_NAME: str = ""
    PINECONE_ENVIRONMENT: str = "us-east-1"

    OPENAI_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-flash-lite-latest"
    GEMINI_MODEL_NAME: str = "gemini-flash-lite-latest"
    LLM_PROVIDER: str = "gemini"
    EMBEDDING_PROVIDER: str = "gemini"

    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_TRACING_V2: str = "false"
    LANGCHAIN_PROJECT: str = "insightflow-ai"

    MLFLOW_TRACKING_URI: str = ""

    SECRET_KEY: str = "supersecretkey"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    MAX_FILE_SIZE_MB: int = 50
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANK: int = 6
    RERANKER_TYPE: str = "lightweight"
    CACHE_TTL_SECONDS: int = 3600

    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000"]

    # Voice pipeline (STT -> RAG -> LLM -> TTS)
    VOICE_STT_PROVIDER: str = "faster_whisper"  # faster_whisper | gemini
    WHISPER_MODEL_SIZE: str = "base"  # tiny | base | small (bigger = better Hindi, slower)
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    # Load Whisper at server startup instead of on the first voice request (avoids a cold start).
    VOICE_PRELOAD_STT: bool = True
    # Comma-separated domain terms Whisper tends to mishear, e.g. "SLM, LLM, RAG, episodic"
    VOICE_STT_VOCAB: str = ""
    # Languages users actually speak, best first. Whisper's detection is restricted to these,
    # so a short English question in an Indian accent isn't tagged as Hindi. Empty = any.
    VOICE_LANGUAGES: str = "en,hi"
    VOICE_LLM_TEMPERATURE: float = 0.0
    # Extra acronyms to expand before retrieval, e.g. "KD=knowledge distillation; TCS=Tata Consultancy"
    QUERY_ACRONYMS: str = ""
    VOICE_TTS_PROVIDER: str = "edge"  # edge | none
    VOICE_MAX_AUDIO_MB: int = 10
    VOICE_LLM_TIMEOUT_SECONDS: float = 30.0
    # Lets a request pass ?fault=... to break one stage on purpose. Keep off in production.
    VOICE_FAULT_INJECTION_ENABLED: bool = False

    def get_allowed_origins(self) -> list[str]:
        origins = list(self.ALLOWED_ORIGINS) if isinstance(self.ALLOWED_ORIGINS, list) else [str(self.ALLOWED_ORIGINS)]
        if self.FRONTEND_URL and self.FRONTEND_URL not in origins:
            origins.append(self.FRONTEND_URL.rstrip("/"))
        return origins

    def get_pinecone_index(self) -> str:
        return self.PINECONE_INDEX_NAME or self.PINECONE_INDEX or "insightflow"

    def get_gemini_api_key(self) -> str:
        return (
            os.environ.get("GOOGLE_API_KEY", "")
            or self.GOOGLE_API_KEY
            or self.GEMINI_API_KEY
            or os.environ.get("GEMINI_API_KEY", "")
        )

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
