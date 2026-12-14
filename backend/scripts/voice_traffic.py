"""Generate voice traffic so voice_turns has enough rows to analyse with SQL.

It turns text questions into speech with Edge TTS (English + Hindi voices),
then sends each clip to POST /api/voice/turn, optionally with a fault.

Usage (server running with VOICE_FAULT_INJECTION_ENABLED=true):

    python scripts/voice_traffic.py --email you@x.com --password ... \
        --questions questions.txt --rounds 3 --fault-rate 0.3

questions.txt: one question per line about documents you have uploaded.
Prefix a line with "hi:" to have it spoken with a Hindi voice.
"""

import argparse
import asyncio
import random
import sys
from collections import Counter

import edge_tts
import httpx

VOICES = {"en": "en-IN-PrabhatNeural", "hi": "hi-IN-MadhurNeural"}
FAULTS = ["stt_noise", "stt_mishear", "retrieval_empty", "llm_timeout", "slow_tts", "tts_fail"]


async def speak(text: str, lang: str) -> bytes:
    out = bytearray()
    async for chunk in edge_tts.Communicate(text, VOICES[lang]).stream():
        if chunk["type"] == "audio":
            out += chunk["data"]
    return bytes(out)


def load_questions(path: str) -> list[tuple[str, str]]:
    items = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("hi:"):
            items.append(("hi", line[3:].strip()))
        else:
            items.append(("en", line))
    return items


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--rounds", type=int, default=1, help="times to ask every question")
    ap.add_argument("--fault-rate", type=float, default=0.0, help="share of turns with a random fault")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    questions = load_questions(args.questions)
    if not questions:
        sys.exit("No questions found.")

    print(f"Synthesising {len(questions)} questions...", flush=True)
    clips = [(lang, q, await speak(q, lang)) for lang, q in questions]

    async with httpx.AsyncClient(base_url=args.base_url, timeout=120) as client:
        r = await client.post("/api/auth/login", data={"username": args.email, "password": args.password})
        r.raise_for_status()
        headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

        counts = Counter()
        total = len(clips) * args.rounds
        n = 0
        for _ in range(args.rounds):
            for lang, _q, audio in clips:
                n += 1
                fault = random.choice(FAULTS) if random.random() < args.fault_rate else None
                data = {"fault": fault} if fault else {}
                r = await client.post(
                    "/api/voice/turn", headers=headers, data=data,
                    files={"audio": ("q.mp3", audio, "audio/mpeg")},
                )
                if r.status_code != 200:
                    print(f"[{n}/{total}] HTTP {r.status_code}: {r.text[:200]}", flush=True)
                    counts["http_error"] += 1
                    continue
                body = r.json()
                key = f"{body['status']}/{body['failed_stage'] or '-'}/{body['answer_type'] or '-'}"
                counts[key] += 1
                print(
                    f"[{n}/{total}] {lang} fault={fault or '-':15} {key:28} "
                    f"total={body['timings']['total_ms']}ms  heard: {(body['transcript'] or '')[:60]}",
                    flush=True,
                )

    print("\nSummary (status/failed_stage/answer_type):")
    for k, v in counts.most_common():
        print(f"  {k:40} {v}")


if __name__ == "__main__":
    asyncio.run(main())
