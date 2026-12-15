"""Voice pipeline tests with fake components: each fault must land on the right stage."""

import asyncio

import numpy as np
import pytest

from app.retrieval.base_retriever import RetrievedChunk
from app.voice import faults
from app.voice.pipeline import VoicePipeline, classify_answer, speakable
from app.voice.stt import BaseSTT, TranscriptResult
from app.voice.tts import BaseTTS

QUESTION = "What is the refund period for annual plans?"
ANSWER = "Annual plans can be refunded within 30 days. (Source: policy.pdf, Page 2)"


class FakeSTT(BaseSTT):
    name = "fake_stt"

    def __init__(self, text=QUESTION):
        self.text = text
        self.seen_audio = None

    async def transcribe(self, audio, mime_type="audio/webm"):
        self.seen_audio = audio
        return TranscriptResult(text=self.text, language="en", language_probability=0.99,
                                avg_logprob=-0.3, no_speech_prob=0.01,
                                audio_duration_s=len(audio) / 16000, provider=self.name)


class FakeTTS(BaseTTS):
    name = "fake_tts"

    def __init__(self):
        self.spoken = None

    async def synthesize(self, text, language=None):
        self.spoken = text
        return b"ID3fake-mp3"


class FakeRetriever:
    def __init__(self, db):
        pass

    async def retrieve(self, query, filters=None, final_top_k=20):
        if filters["user_id"].startswith("00000000"):
            return []
        return [RetrievedChunk(id=f"c{i}", content=f"refund text {i}", score=0.9 - i * 0.1,
                               metadata={"filename": "policy.pdf", "page_number": 2}) for i in range(3)]


class FakeReranker:
    async def rerank(self, query, chunks, top_k=6):
        return chunks[:top_k]


class FakeLLM:
    def __init__(self, answer=ANSWER, delay=0.0):
        self.answer = answer
        self.delay = delay
        self.prompts = None

    async def chat(self, messages, **kw):
        self.prompts = messages
        await asyncio.sleep(self.delay)
        # Mimic the real prompt: no context -> NOT FOUND
        if "No context available." in messages[-1]["content"]:
            return "NOT FOUND: the documents do not mention a refund period."
        return self.answer

    def get_model_name(self):
        return "fake-llm"


def make_pipeline(stt=None, tts=None, llm=None):
    return VoicePipeline(
        stt=stt or FakeSTT(),
        tts=tts or FakeTTS(),
        retriever_factory=FakeRetriever,
        reranker=FakeReranker(),
        llm=llm or FakeLLM(),
        decoder=lambda b: np.sin(np.linspace(0, 2000, 16000)).astype(np.float32) * 0.3,
    )


async def run(pipeline, fault=None):
    return await pipeline.run(b"audio-bytes", user_id="user-1", fault=fault)


async def test_happy_path_records_every_stage():
    tts = FakeTTS()
    res = await run(make_pipeline(tts=tts))
    rec = res.record
    assert rec.status == "ok" and rec.failed_stage is None
    assert rec.transcript == QUESTION
    assert rec.answer_type == "answered"
    assert rec.retrieved_count == 3 and rec.top_score == 0.9
    for stage in ("decode", "stt", "retrieval", "rerank", "llm", "tts", "total"):
        assert getattr(rec, f"{stage}_ms") is not None, stage
    assert res.audio == b"ID3fake-mp3"
    assert "Source:" not in tts.spoken  # citations are not read aloud
    assert res.sources[0]["document"] == "policy.pdf"


async def test_stt_noise_changes_audio_given_to_stt():
    stt = FakeSTT()
    await run(make_pipeline(stt=stt), fault="stt_noise")
    clean = np.sin(np.linspace(0, 2000, 16000)).astype(np.float32) * 0.3
    assert not np.allclose(stt.seen_audio, clean)


async def test_stt_mishear_garbles_transcript_sent_to_retrieval():
    llm = FakeLLM()
    res = await run(make_pipeline(llm=llm), fault="stt_mishear")
    assert res.record.transcript != QUESTION
    assert "nnl" in res.record.transcript or "rfnd" in res.record.transcript or "prd" in res.record.transcript
    assert res.record.transcript in llm.prompts[-1]["content"]


async def test_empty_transcript_fails_at_stt():
    res = await run(make_pipeline(stt=FakeSTT(text="  ")))
    assert res.record.status == "failed" and res.record.failed_stage == "stt"
    assert res.audio is None


async def test_retrieval_empty_leads_to_not_found_answer():
    res = await run(make_pipeline(), fault="retrieval_empty")
    rec = res.record
    assert rec.status == "ok"
    assert rec.retrieved_count == 0 and rec.top_score is None
    assert rec.answer_type == "not_found"


async def test_llm_timeout_fails_at_llm_stage():
    res = await run(make_pipeline(llm=FakeLLM(delay=0.2)), fault="llm_timeout")
    rec = res.record
    assert rec.status == "failed" and rec.failed_stage == "llm"
    assert rec.error_type == "TimeoutError"
    assert rec.tts_ms is None


async def test_tts_fail_degrades_but_keeps_answer():
    res = await run(make_pipeline(), fault="tts_fail")
    rec = res.record
    assert rec.status == "degraded" and rec.failed_stage == "tts"
    assert rec.answer == ANSWER
    assert res.audio is None


async def test_slow_tts_shows_up_in_tts_latency(monkeypatch):
    monkeypatch.setattr(faults, "SLOW_TTS_DELAY_SECONDS", 0.3)
    res = await run(make_pipeline(), fault="slow_tts")
    assert res.record.tts_ms >= 300
    assert res.record.tts_ms > res.record.llm_ms


def test_record_has_a_column_for_every_field():
    from app.db.models import VoiceTurn

    cols = {c.name for c in VoiceTurn.__table__.columns}
    from app.voice.pipeline import VoiceTurnRecord

    missing = set(VoiceTurnRecord(user_id="u").to_row()) - cols
    assert not missing


@pytest.mark.parametrize("text,expected", [
    ("Refunds take 30 days. (Source: a.pdf, Page 3)", "answered"),
    ("NOT FOUND: the plan name does not match.", "not_found"),
    ("   ", "empty"),
])
def test_classify_answer(text, expected):
    assert classify_answer(text) == expected


def test_speakable_strips_citation_and_rephrases_not_found():
    assert speakable("Yes. (Source: a.pdf, Page 1)") == "Yes."
    assert speakable("NOT FOUND: no such plan.").startswith("Sorry, I couldn't find that")


def test_garble_key_term_and_validate_fault():
    assert faults.garble_key_term("check the refund policy") == "check the rfnd policy"
    assert faults.validate_fault(None) is None
    with pytest.raises(ValueError):
        faults.validate_fault("bogus")


@pytest.mark.parametrize("answer,expected", [
    ("Yes. (Source: a.pdf, Page 1)", "Yes."),
    ("It shifts budget (*Adaptive_Memory.pdf*, Page 3 and Page 6).", "It shifts budget."),
    ("Refunds take **30 days** [Source: policy.pdf, Page 2].", "Refunds take 30 days."),
    ("See the table (notes.docx, p. 4) for details.", "See the table for details."),
    ("Budgets are split (roughly 50/50) by default.", "Budgets are split (roughly 50/50) by default."),
])
def test_speakable_strips_all_citation_styles(answer, expected):
    assert speakable(answer) == expected


async def test_context_characters_reported():
    res = await run(make_pipeline())
    assert res.context_characters > 0


def test_stt_vocabulary_parsing(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    monkeypatch.setattr(settings, "VOICE_STT_VOCAB", " SLM, LLM ,, RAG ")
    assert FasterWhisperSTT.vocabulary() == ["SLM", "LLM", "RAG"]
    monkeypatch.setattr(settings, "VOICE_STT_VOCAB", "")
    assert FasterWhisperSTT.vocabulary() == []


def test_whisper_receives_vocabulary_hint(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    seen = {}

    class FakeInfo:
        language, language_probability, all_language_probs = "en", 0.98, [("en", 0.98)]

    class FakeSeg:
        text, avg_logprob, no_speech_prob = " what is an SLM", -0.2, 0.01

    class FakeModel:
        def transcribe(self, audio, **kw):
            seen.update(kw)
            return iter([FakeSeg()]), FakeInfo()

    monkeypatch.setattr(settings, "VOICE_STT_VOCAB", "SLM, LLM")
    monkeypatch.setattr(settings, "VOICE_LANGUAGES", "en")
    monkeypatch.setattr(FasterWhisperSTT, "_model", FakeModel())
    tr = FasterWhisperSTT()._transcribe_sync(np.zeros(16000, dtype=np.float32))
    assert seen["hotwords"] == "SLM, LLM"
    assert "initial_prompt" not in seen  # it leaked into transcripts; hotwords only now
    assert tr.text == "what is an SLM"


# --- acronym expansion, language restriction, deterministic answers ---

def test_expand_query_adds_long_form():
    from app.retrieval.query_expansion import expand_query

    q, found = expand_query("What is SLM?")
    assert found == {"SLM": "small language model"}
    assert "small language model" in q
    q, found = expand_query("Why do SLMs need memory?")
    assert "SLM" in found
    # long form already present, lowercase word, unknown acronym: no change
    assert expand_query("What is a small language model (SLM)?")[1] == {}
    assert expand_query("a slim model")[1] == {}
    assert expand_query("What is XYZ?") == ("What is XYZ?", {})


def test_expand_query_reads_custom_acronyms(monkeypatch):
    from app.core.config import settings
    from app.retrieval.query_expansion import expand_query

    monkeypatch.setattr(settings, "QUERY_ACRONYMS", "TCS=Tata Consultancy Services; bad")
    assert expand_query("Where is TCS?")[1] == {"TCS": "Tata Consultancy Services"}


class RecordingRetriever(FakeRetriever):
    queries: list = []

    async def retrieve(self, query, filters=None, final_top_k=20):
        RecordingRetriever.queries.append(query)
        return await super().retrieve(query, filters, final_top_k)


class RecordingLLM(FakeLLM):
    async def chat(self, messages, **kw):
        self.kwargs = kw
        return await super().chat(messages, **kw)


async def test_pipeline_expands_acronym_and_answers_deterministically():
    llm = RecordingLLM()
    RecordingRetriever.queries = []
    p = make_pipeline(stt=FakeSTT(text="What is SLM?"), llm=llm)
    p.retriever_factory = RecordingRetriever
    res = await run(p)
    assert "small language model" in RecordingRetriever.queries[0]
    assert res.record.transcript == "What is SLM?"  # stored transcript stays what was heard
    assert llm.kwargs["temperature"] == 0.0
    assert "wording differs" in llm.prompts[-1]["content"]


def _fake_whisper(detected, probs, seen, text=" what is adaptive memory", leak_text=None):
    calls = []

    class FakeSeg:
        def __init__(self, t):
            self.text, self.avg_logprob, self.no_speech_prob = t, -0.4, 0.01

    class FakeModel:
        def transcribe(self, audio, **kw):
            calls.append(kw)
            seen.update(kw)
            lang = kw.get("language") or detected
            info = type("Info", (), {
                "language": lang,
                "language_probability": probs.get(lang, 1.0) if kw.get("language") is None else 1.0,
                "all_language_probs": list(probs.items()),
            })()
            out = leak_text if (leak_text and kw.get("hotwords")) else text
            return iter([FakeSeg(out)]), info

    m = FakeModel()
    m.calls = calls
    return m


def test_language_restricted_to_allowed_list(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    seen = {}
    monkeypatch.setattr(settings, "VOICE_LANGUAGES", "en,kn")
    model = _fake_whisper("hi", {"hi": 0.55, "en": 0.40, "kn": 0.01}, seen)
    monkeypatch.setattr(FasterWhisperSTT, "_model", model)
    tr = FasterWhisperSTT()._transcribe_sync(np.zeros(16000, dtype=np.float32))
    assert [c["language"] for c in model.calls] == [None, "en"]  # rerun only because hi not allowed
    assert tr.language == "en" and tr.language_probability == 0.4


def test_allowed_language_costs_one_pass(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    seen = {}
    monkeypatch.setattr(settings, "VOICE_LANGUAGES", "en,hi")
    model = _fake_whisper("hi", {"hi": 0.9, "en": 0.08}, seen)
    monkeypatch.setattr(FasterWhisperSTT, "_model", model)
    tr = FasterWhisperSTT()._transcribe_sync(np.zeros(16000, dtype=np.float32))
    assert len(model.calls) == 1 and tr.language == "hi"


def test_single_language_is_forced(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    seen = {}
    monkeypatch.setattr(settings, "VOICE_LANGUAGES", "en")
    model = _fake_whisper("hi", {"hi": 0.9, "en": 0.1}, seen)
    monkeypatch.setattr(FasterWhisperSTT, "_model", model)
    FasterWhisperSTT()._transcribe_sync(np.zeros(16000, dtype=np.float32))
    assert [c["language"] for c in model.calls] == ["en"]


def test_prompt_leak_is_detected_and_retried_without_hints(monkeypatch):
    from app.core.config import settings
    from app.voice.stt import FasterWhisperSTT

    seen = {}
    monkeypatch.setattr(settings, "VOICE_LANGUAGES", "en")
    monkeypatch.setattr(settings, "VOICE_STT_VOCAB", "SLM, SLMs, LLM, RAG")
    model = _fake_whisper("en", {"en": 0.99}, seen, text=" what is SLM",
                          leak_text=" SLM, SLMs, LLM, SLMs, SLMs, LLM, SLMs, SLMs,")
    monkeypatch.setattr(FasterWhisperSTT, "_model", model)
    tr = FasterWhisperSTT()._transcribe_sync(np.zeros(16000, dtype=np.float32))
    assert [c["hotwords"] for c in model.calls] == ["SLM, SLMs, LLM, RAG", None]
    assert tr.text == "what is SLM"


@pytest.mark.parametrize("text,leak", [
    ("SLM, SLMs, LLM, SLMs, SLMs, LLM, SLMs, SLMs,", True),
    ("what is SLM", False),
    ("why do SLMs and LLMs differ in memory use", False),
    ("the the the the the the the", True),
    ("ok", False),
])
def test_looks_like_prompt_leak(text, leak):
    from app.voice.stt import FasterWhisperSTT

    assert FasterWhisperSTT.looks_like_prompt_leak(text, ["SLM", "SLMs", "LLM", "RAG"]) is leak


@pytest.mark.parametrize("answer,expected", [
    ("I could not find sufficient information in the provided documents to define it.", "not_found"),
    ("The documents do not mention a refund period.", "not_found"),
    ("Adaptive memory here means moving budget between memories. The paper does not define it "
     "formally.", "answered"),
])
def test_classify_soft_refusals(answer, expected):
    assert classify_answer(answer) == expected
