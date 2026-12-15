"""Speech-to-text providers.

Each provider returns a TranscriptResult that carries not just the text but the
signals needed for root-cause analysis later: detected language, how sure the
model was about it, and how confident it was in the words themselves.
"""

import asyncio
import io
import json
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import structlog

from app.core.config import settings

logger = structlog.get_logger()

SAMPLE_RATE = 16000


@dataclass
class TranscriptResult:
    text: str
    language: str | None = None
    language_probability: float | None = None
    # Mean segment avg_logprob from Whisper. Closer to 0 = more confident.
    # Roughly: > -0.5 clean, -0.5..-1.0 shaky, < -1.0 likely misheard.
    avg_logprob: float | None = None
    # Highest no_speech_prob across segments (silence / noise detector).
    no_speech_prob: float | None = None
    audio_duration_s: float | None = None
    provider: str = ""


class BaseSTT(ABC):
    name: str = "base"

    @abstractmethod
    async def transcribe(self, audio: np.ndarray, mime_type: str = "audio/webm") -> TranscriptResult:
        """Transcribe 16 kHz mono float32 audio."""


def decode_audio(audio_bytes: bytes) -> np.ndarray:
    """Decode any browser/container format (webm, ogg, wav, mp3) to 16 kHz mono float32."""
    from faster_whisper.audio import decode_audio as fw_decode

    return fw_decode(io.BytesIO(audio_bytes), sampling_rate=SAMPLE_RATE)


class FasterWhisperSTT(BaseSTT):
    """Local Whisper (CTranslate2). Free, works offline, exposes confidence scores."""

    name = "faster_whisper"
    _model = None
    _lock = threading.Lock()  # startup preload and a first request must not load it twice

    def _get_model(self):
        if FasterWhisperSTT._model is None:
            with FasterWhisperSTT._lock:
                if FasterWhisperSTT._model is None:
                    import time

                    from faster_whisper import WhisperModel

                    t0 = time.perf_counter()
                    logger.info("whisper_model_loading", size=settings.WHISPER_MODEL_SIZE)
                    FasterWhisperSTT._model = WhisperModel(
                        settings.WHISPER_MODEL_SIZE,
                        device=settings.WHISPER_DEVICE,
                        compute_type=settings.WHISPER_COMPUTE_TYPE,
                    )
                    logger.info("whisper_model_loaded",
                                seconds=round(time.perf_counter() - t0, 1))
        return FasterWhisperSTT._model

    @staticmethod
    def vocabulary() -> list[str]:
        return [w.strip() for w in settings.VOICE_STT_VOCAB.split(",") if w.strip()]

    @staticmethod
    def allowed_languages() -> list[str]:
        return [x.strip().lower() for x in settings.VOICE_LANGUAGES.split(",") if x.strip()]

    def _pick_language(self, model, audio: np.ndarray) -> tuple[str | None, float | None]:
        """Choose the most likely language among the allowed ones.

        Returns (language, its probability), or (None, None) to let Whisper decide freely.
        """
        allowed = self.allowed_languages()
        if not allowed:
            return None, None
        if len(allowed) == 1:
            return allowed[0], None
        detected, detected_prob, all_probs = model.detect_language(audio, vad_filter=True)
        probs = dict(all_probs)
        best = max(allowed, key=lambda lang: probs.get(lang, 0.0))
        if best != detected:
            logger.info("stt_language_restricted", detected=detected,
                        detected_prob=round(float(detected_prob), 3), chosen=best,
                        chosen_prob=round(float(probs.get(best, 0.0)), 3))
        return best, float(probs.get(best, 0.0))

    def _transcribe_sync(self, audio: np.ndarray) -> TranscriptResult:
        model = self._get_model()
        language, language_prob = self._pick_language(model, audio)
        vocab = self.vocabulary()
        hint = ", ".join(vocab) if vocab else None
        # initial_prompt nudges Whisper toward these spellings; hotwords boosts them in decoding.
        segments, info = model.transcribe(
            audio,
            language=language,
            beam_size=1,
            vad_filter=True,
            initial_prompt=f"Terms that may come up: {hint}." if hint else None,
            hotwords=hint,
        )
        segments = list(segments)  # generator: the work happens here
        text = " ".join(s.text.strip() for s in segments).strip()
        logprobs = [s.avg_logprob for s in segments]
        no_speech = [s.no_speech_prob for s in segments]
        return TranscriptResult(
            text=text,
            language=info.language,
            language_probability=round(
                float(language_prob if language_prob is not None else info.language_probability), 4
            ),
            avg_logprob=round(float(np.mean(logprobs)), 4) if logprobs else None,
            no_speech_prob=round(float(max(no_speech)), 4) if no_speech else None,
            audio_duration_s=round(len(audio) / SAMPLE_RATE, 2),
            provider=self.name,
        )

    async def transcribe(self, audio: np.ndarray, mime_type: str = "audio/webm") -> TranscriptResult:
        return await asyncio.to_thread(self._transcribe_sync, audio)


class GeminiSTT(BaseSTT):
    """Cloud STT through Gemini. No confidence scores, so RCA has less to go on."""

    name = "gemini"

    def _transcribe_sync(self, audio: np.ndarray) -> TranscriptResult:
        import google.generativeai as genai

        genai.configure(api_key=settings.get_gemini_api_key())
        model = genai.GenerativeModel(settings.GEMINI_MODEL)
        wav = _to_wav_bytes(audio)
        prompt = (
            "Transcribe this audio verbatim in the language spoken. "
            'Reply with JSON only: {"text": "...", "language": "<ISO 639-1 code>"}'
        )
        resp = model.generate_content(
            [prompt, {"mime_type": "audio/wav", "data": wav}],
            generation_config={"response_mime_type": "application/json"},
        )
        data = json.loads(resp.text)
        return TranscriptResult(
            text=(data.get("text") or "").strip(),
            language=data.get("language"),
            audio_duration_s=round(len(audio) / SAMPLE_RATE, 2),
            provider=self.name,
        )

    async def transcribe(self, audio: np.ndarray, mime_type: str = "audio/webm") -> TranscriptResult:
        return await asyncio.to_thread(self._transcribe_sync, audio)


def _to_wav_bytes(audio: np.ndarray) -> bytes:
    import wave

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def preload_stt() -> None:
    """Load the local Whisper model ahead of the first request (blocking; run in a thread)."""
    if settings.VOICE_STT_PROVIDER.lower() == "faster_whisper":
        FasterWhisperSTT()._get_model()


def get_stt(name: str | None = None) -> BaseSTT:
    name = (name or settings.VOICE_STT_PROVIDER).lower()
    if name == "gemini":
        return GeminiSTT()
    return FasterWhisperSTT()
