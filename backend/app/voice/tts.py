"""Text-to-speech providers."""

from abc import ABC, abstractmethod

from app.core.config import settings

# Indian-English and Indian-language neural voices from Microsoft Edge TTS.
EDGE_VOICES = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "kn": "kn-IN-SapnaNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
}


class BaseTTS(ABC):
    name: str = "base"
    mime_type: str = "audio/mpeg"

    @abstractmethod
    async def synthesize(self, text: str, language: str | None = None) -> bytes | None:
        pass


class EdgeTTS(BaseTTS):
    """Free neural TTS (needs internet). Picks a voice from the detected language."""

    name = "edge"

    @staticmethod
    def voice_for(language: str | None) -> str:
        return EDGE_VOICES.get((language or "en").lower(), EDGE_VOICES["en"])

    async def synthesize(self, text: str, language: str | None = None) -> bytes | None:
        import edge_tts

        communicate = edge_tts.Communicate(text, self.voice_for(language))
        chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)


class NoTTS(BaseTTS):
    """Text-only replies (the browser can still read the answer)."""

    name = "none"

    async def synthesize(self, text: str, language: str | None = None) -> bytes | None:
        return None


def get_tts(name: str | None = None) -> BaseTTS:
    name = (name or settings.VOICE_TTS_PROVIDER).lower()
    if name == "none":
        return NoTTS()
    return EdgeTTS()
