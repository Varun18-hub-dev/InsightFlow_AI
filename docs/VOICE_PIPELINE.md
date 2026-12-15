# Voice Pipeline and Root-Cause Analysis

## What happens in one voice turn

```
browser mic (webm/opus)
  └─► POST /api/voice/turn
        decode     PyAV → 16 kHz mono float32
        stt        faster-whisper (local) or Gemini → text + language + confidence
        retrieval  HybridRetriever (BM25 + dense, RRF)       ── same as text chat
        rerank     lightweight / cross-encoder reranker       ── same as text chat
        llm        RAG prompt (answers or replies "NOT FOUND: ...")
        tts        Edge TTS, voice picked from detected language (en / hi / kn / ta / te)
  ◄── JSON: transcript, answer, sources, per-stage timings, base64 mp3
  └─► one row in voice_turns + user/assistant messages in the conversation
```

Code: `backend/app/voice/` (pipeline, STT, TTS, faults) and `backend/app/api/voice.py`.

### How failures are recorded

| `status`   | Meaning                                              |
|------------|------------------------------------------------------|
| `ok`       | Answer produced and spoken                           |
| `degraded` | Answer produced, TTS failed (text still returned)    |
| `failed`   | A stage before the answer broke; see `failed_stage`  |

`answer_type` is `answered`, `not_found` (the LLM refused because the context didn't contain the
answer) or `empty`. A `not_found` turn has status `ok`, because nothing crashed, but it is often the
most interesting case to investigate.

STT signals saved per turn (faster-whisper only):

- `stt_avg_logprob`: mean segment log-probability. Above -0.5 is clean, -0.5 to -1.0 is shaky,
  and below -1.0 the audio was probably misheard.
- `stt_no_speech_prob`: how likely the audio was silence or noise.
- `stt_language` / `stt_language_prob`: detected language and how sure Whisper was.

## Setup

```bash
cd backend
pip install -r requirements.txt -r requirements-voice.txt
# in .env
VOICE_STT_PROVIDER=faster_whisper
WHISPER_MODEL_SIZE=base          # 'small' is noticeably better for Hindi, slower on CPU
VOICE_TTS_PROVIDER=edge
VOICE_FAULT_INJECTION_ENABLED=true   # local only
```

The `voice_turns` table is created on startup (`init_db`), or with `alembic upgrade head`
(migration `002`). The first request downloads the Whisper model from Hugging Face.

Open the chat page, click the mic, ask a question about an uploaded document, click again to send.
When fault injection is on, a dropdown next to the mic picks a fault for the next turn. The
"Transparency" panel on each voice answer shows a per-stage latency bar.

## Tuning

- `VOICE_PRELOAD_STT=true` loads Whisper in the background at startup, so the first voice
  question doesn't pay the model download and load time.
- `VOICE_STT_VOCAB` lists a few domain terms Whisper tends to mishear (keep it short).
  They are passed as `hotwords` only. Passing them as `initial_prompt` made Whisper sometimes
  return the hint list itself as the transcript ("SLM, SLMs, LLM, SLMs..."), so transcripts made
  mostly of hint words, or of one word repeated, are now retried without hints. Compare `stt_avg_logprob` and
  `answer_type` for the same question before and after setting it.
- `VOICE_LANGUAGES=en,hi` restricts language detection to the languages your users speak.
  Short English questions in an Indian accent were otherwise sometimes tagged as Hindi,
  which also made TTS read an English answer with a Hindi voice.
- Acronyms in the question are expanded before retrieval (`app/retrieval/query_expansion.py`,
  extra ones via `QUERY_ACRONYMS`), because documents usually spell terms out.
- Voice answers use `VOICE_LLM_TEMPERATURE=0` and a voice-only prompt addition, so the same
  question gets the same answer. The shared RAG prompt used by text chat is unchanged.

## Faults

| Fault             | What it simulates                    | Where it should show up                        |
|-------------------|--------------------------------------|------------------------------------------------|
| `stt_noise`       | Bad phone line (0 dB white noise)    | Lower `stt_avg_logprob`, wrong transcript, more `not_found` |
| `stt_mishear`     | ASR gets the key term wrong          | Transcript differs from what was said, `not_found` or wrong answer |
| `retrieval_empty` | Wrong tenant / index filter          | `retrieved_count = 0`, `not_found`             |
| `llm_timeout`     | LLM provider overloaded              | `failed` at `llm`, `TimeoutError`              |
| `slow_tts`        | Slow TTS vendor (+4 s)               | High `tts_ms`, slowest stage = tts             |
| `tts_fail`        | TTS vendor down                      | `degraded` at `tts`, no audio                  |

## Generating enough traffic to analyse

```bash
# questions.txt: one question per line about your uploaded docs; prefix "hi:" for Hindi
python scripts/voice_traffic.py --email you@example.com --password '...' \
    --questions questions.txt --rounds 5 --fault-rate 0.3
```

The script speaks each question with Edge TTS (Indian English or Hindi voice), sends it through
`/api/voice/turn` with a random fault on about 30% of turns, and prints a summary.

## Investigating with SQL

Run `backend/sql/voice_rca.sql` (or individual queries) with `psql`:

| Query | Question it answers |
|-------|---------------------|
| Q1 | Is it one call or a pattern? (failure rate per day) |
| Q2 | Which stage breaks, with which error, since when? |
| Q3 | p50 / p95 latency per stage |
| Q4 | Slowest turns and the stage that dominated each |
| Q5 | Does low STT confidence lead to "NOT FOUND" answers? |
| Q6 | Same, by detected language (Hindi vs English) |
| Q7 | For each "NOT FOUND": retrieval miss, mishearing, or real content gap? |
| Q8 | Sanity check: each injected fault lands on the expected stage |

The API also exposes `GET /api/voice/turns?status=failed` and `GET /api/voice/turns/{id}`.

## Writing it up

Use [`rca/RCA_TEMPLATE.md`](rca/RCA_TEMPLATE.md). Write RCAs from turns you actually ran,
with the real numbers from the queries above.
