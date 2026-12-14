"""Faults you can switch on per request to break one stage on purpose.

Each one mimics a real production failure so the logs and SQL queries in
sql/voice_rca.sql can be used to trace it back to the stage that caused it.
Only honoured when settings.VOICE_FAULT_INJECTION_ENABLED is true.
"""

import re

import numpy as np

FAULTS = {
    "stt_noise": "Mix loud white noise into the audio before STT (bad phone line).",
    "stt_mishear": "Garble the longest word in the transcript (ASR mishears a key term).",
    "retrieval_empty": "Search with a filter that matches no documents (wrong tenant / index).",
    "llm_timeout": "Give the LLM a 10 ms timeout (provider overloaded).",
    "slow_tts": "Add 4 s before TTS starts (slow TTS vendor).",
    "tts_fail": "Make TTS raise (TTS vendor down). Text answer still returned.",
}

LLM_TIMEOUT_FAULT_SECONDS = 0.01
SLOW_TTS_DELAY_SECONDS = 4.0


def validate_fault(fault: str | None) -> str | None:
    if not fault:
        return None
    if fault not in FAULTS:
        raise ValueError(f"Unknown fault '{fault}'. Choose one of: {', '.join(FAULTS)}")
    return fault


def add_noise(audio: np.ndarray, snr_db: float = 0.0, seed: int = 0) -> np.ndarray:
    """Add white noise at the given signal-to-noise ratio (0 dB = noise as loud as speech)."""
    rng = np.random.default_rng(seed)
    signal_power = float(np.mean(audio**2)) or 1e-8
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)


def garble_key_term(text: str) -> str:
    """Replace the longest word with a vowel-dropped version, e.g. 'refund' -> 'rfnd'."""
    words = re.findall(r"\w+", text)
    if not words:
        return text
    target = max(words, key=len)
    garbled = target[0] + re.sub(r"[aeiouAEIOU]", "", target[1:])
    if garbled == target:
        garbled = target[::-1]
    return re.sub(rf"\b{re.escape(target)}\b", garbled, text, count=1)
