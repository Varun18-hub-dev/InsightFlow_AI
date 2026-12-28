"""GraphRAG-lite on HotpotQA (distractor): plain BM25 RAG vs entity-graph RAG, with LLM answers.

Per question, the 10 paragraphs of the distractor setting form the corpus.
1. Gemini extracts (head, relation, tail) triples from each paragraph (cached to disk).
2. Triples and paragraph titles become an entity graph for that question.
3. Graph retrieval boosts paragraphs that mention the question's entities or their neighbours.
4. Plain RAG and graph RAG each send their top-5 paragraphs to Gemini; the graph version also
   gets the triples from those paragraphs. Answers are scored with EM and F1.

Run from backend/ (GEMINI_API_KEY in backend/.env or the environment):
    python -m benchmarks.run_graphrag_hotpot --data benchmarks/data/hotpot_dev_distractor_v1.json --n 100
Add --dry-run to test the plumbing without calling Gemini.
"""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from . import metrics
from .retrievers import tokenize

HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / ".cache" / "graphrag_triples.json"
EXTRACT_MODEL = "gemini-flash-lite-latest"
ANSWER_MODEL = "gemini-flash-latest"
K = 5
BATCH = 5          # paragraphs per extraction call
MAX_TRIPLES = 6    # per paragraph
BETA = 0.5         # boost for paragraphs mentioning a question entity
GAMMA = 0.3        # boost for paragraphs mentioning a neighbour of a question entity
SLEEP = 4.0        # seconds between calls, to stay under free-tier rate limits

EXTRACT_PROMPT = """Extract factual relations from each numbered paragraph below.
Return JSON in this form: {{"1": [["head entity", "relation", "tail entity"]], "2": [...]}}
Use entity names as written in the text. At most {max_t} triples per paragraph. Use an empty list if none.

{paras}"""

ANSWER_PROMPT = """Answer the question using only the context. Reply with the shortest answer span
(a name, date, number, or yes/no). No explanation.

{context}

Question: {question}
Answer:"""


def load_env():
    env = HERE.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")  # .env wins over stale Windows values


class Gemini:
    def __init__(self):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY not found in backend/.env or the environment")
        os.environ.pop("GOOGLE_API_KEY", None)  # use only the Gemini key so the SDK doesn't pick a different one
        self.client = genai.Client(api_key=key)

    def ask(self, model, prompt, json_out=False):
        from google.genai import types
        cfg = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json" if json_out else "text/plain",
        )
        for attempt in range(6):
            try:
                r = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
                time.sleep(SLEEP)
                return r.text or ""
            except Exception as e:  # rate limits, 503s, transient errors
                code = getattr(e, "code", None)
                if code in (400, 401, 403, 404):
                    raise SystemExit(f"Gemini rejected the request (HTTP {code}) for model {model!r}: {str(e)[:400]}")
                wait = 10 * 2 ** attempt
                print(f"  API error (HTTP {code}): {str(e)[:200]}; retrying in {wait}s", flush=True)
                time.sleep(wait)
        raise RuntimeError("Gemini failed after retries")


OLLAMA_URL = "http://localhost:11434/api/generate"


class Ollama:
    """Local model via Ollama (no API key). Ollama must be running and the model pulled."""

    def __init__(self, model):
        self.model = model

    def ask(self, model, prompt, json_out=False):
        import urllib.request
        body = {"model": self.model, "prompt": prompt, "stream": False,
                "options": {"temperature": 0, "num_predict": 1024}}
        if json_out:
            body["format"] = "json"
        req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return json.loads(r.read().decode("utf-8")).get("response", "")
            except Exception as e:
                if attempt == 2:
                    raise SystemExit(f"Ollama call failed: {e}. Is Ollama running and is the model pulled?")
                print(f"  Ollama error: {e}; retrying in 5s", flush=True)
                time.sleep(5)


class DeepSeek:
    """DeepSeek API (OpenAI-compatible). Needs DEEPSEEK_API_KEY in backend/.env."""

    URL = "https://api.deepseek.com/chat/completions"

    def __init__(self, model):
        self.model = model
        self.key = os.environ.get("DEEPSEEK_API_KEY")
        if not self.key:
            raise SystemExit("DEEPSEEK_API_KEY not found in backend/.env or the environment")

    def ask(self, model, prompt, json_out=False):
        import urllib.request
        import urllib.error
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        if json_out:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            self.URL, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                time.sleep(0.5)
                return data["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (400, 401, 402, 403, 404):  # bad key, no balance, bad model: retrying won't help
                    raise SystemExit(f"DeepSeek rejected the request (HTTP {e.code}): {detail}")
                wait = 10 * 2 ** attempt
                print(f"  DeepSeek HTTP {e.code}: {detail[:120]}; retrying in {wait}s", flush=True)
                time.sleep(wait)
            except Exception as e:
                wait = 10 * 2 ** attempt
                print(f"  DeepSeek error: {e}; retrying in {wait}s", flush=True)
                time.sleep(wait)
        raise SystemExit("DeepSeek failed after retries")


class Stub:
    """Offline stand-in for --dry-run: returns empty extractions and placeholder answers."""

    def ask(self, model, prompt, json_out=False):
        return "{}" if json_out else "unknown"


def para_key(title, text):
    return hashlib.sha1((title + "\n" + text).encode("utf-8")).hexdigest()


def parse_json(s):
    try:
        out = json.loads(s)
        return out if isinstance(out, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}


def clean_triples(items):
    out = []
    for t in items if isinstance(items, list) else []:
        if isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) and x.strip() for x in t):
            out.append([x.strip() for x in t])
    return out[:MAX_TRIPLES]


def norm(s):
    return " ".join(s.lower().split())


def graph_scores(question, paras, triples, bm25_scores):
    """Boost BM25 scores of paragraphs that mention question entities or their neighbours."""
    node_paras = defaultdict(set)   # entity -> paragraph indices
    adj = defaultdict(set)          # entity -> neighbouring entities
    for i, p in enumerate(paras):
        node_paras[norm(p["title"])].add(i)  # the title is an entity
        for h, _, t in triples.get(p["key"], []):
            h, t = norm(h), norm(t)
            node_paras[h].add(i)
            node_paras[t].add(i)
            if h != t:
                adj[h].add(t)
                adj[t].add(h)
    texts = [norm(p["title"] + " " + p["text"]) for p in paras]
    q = norm(question)
    for node in list(node_paras):
        if len(node) >= 3:  # catch entities the extractor missed by substring match
            for i, t in enumerate(texts):
                if node in t:
                    node_paras[node].add(i)

    q_ents = {n for n in node_paras if len(n) >= 3 and n in q}
    neighbours = set().union(*[adj[e] for e in q_ents]) - q_ents if q_ents else set()
    direct = set().union(*[node_paras[e] for e in q_ents]) if q_ents else set()
    near = set().union(*[node_paras[e] for e in neighbours]) if neighbours else set()

    top = bm25_scores.max() + 1e-9
    base = bm25_scores / top
    boost = np.zeros(len(paras))
    for i in direct:
        boost[i] += BETA
    for i in near - direct:
        boost[i] += GAMMA
    return base + boost


def render_paras(paras):
    return "\n\n".join(f"[{p['title']}] {p['text']}" for p in paras)


def render_relations(paras, triples):
    seen, lines = set(), []
    for p in paras:
        for h, r, t in triples.get(p["key"], []):
            line = f"- {h} | {r} | {t}"
            if line not in seen:
                seen.add(line)
                lines.append(line)
    return "Known relations:\n" + "\n".join(lines[:30]) if lines else ""


def normalize(s):
    return metrics.normalize_answer(s)


def em(pred, gold):
    return float(normalize(pred) == normalize(gold))


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def main():
    global CACHE_PATH, EXTRACT_MODEL, ANSWER_MODEL, SLEEP
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--provider", choices=["gemini", "ollama", "deepseek"], default="gemini")
    ap.add_argument("--ollama-model", default="qwen2.5:3b")
    ap.add_argument("--deepseek-model", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    provider = "dry" if args.dry_run else args.provider

    load_env()
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    random.Random(42).shuffle(data)
    data = data[: args.n]

    if args.dry_run:
        llm = Stub()
    elif args.provider == "ollama":
        EXTRACT_MODEL = ANSWER_MODEL = args.ollama_model
        SLEEP = 0  # local model, no rate limit
        CACHE_PATH = HERE / ".cache" / "graphrag_triples_ollama.json"
        llm = Ollama(args.ollama_model)
    elif args.provider == "deepseek":
        model_name = args.deepseek_model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat"
        EXTRACT_MODEL = ANSWER_MODEL = model_name
        SLEEP = 0
        CACHE_PATH = HERE / ".cache" / "graphrag_triples_deepseek.json"
        llm = DeepSeek(model_name)
    else:
        llm = Gemini()
    cache = {}
    if not args.dry_run and CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"loaded {len(cache)} cached paragraph extractions", flush=True)

    rows = []
    for qi, ex in enumerate(data):
        paras = [
            {"key": para_key(t, " ".join(s)), "title": t, "text": " ".join(s).strip()}
            for t, s in ex["context"]
        ]
        gold_titles = {t for t, _ in ex["supporting_facts"]}
        gold_idx = {i for i, p in enumerate(paras) if p["title"] in gold_titles}

        todo = [p for p in paras if p["key"] not in cache]
        for b in range(0, len(todo), BATCH):
            batch = todo[b : b + BATCH]
            block = "\n\n".join(f"{j + 1}. [{p['title']}] {p['text']}" for j, p in enumerate(batch))
            out = parse_json(llm.ask(EXTRACT_MODEL, EXTRACT_PROMPT.format(max_t=MAX_TRIPLES, paras=block), json_out=True))
            for j, p in enumerate(batch):
                cache[p["key"]] = clean_triples(out.get(str(j + 1), []))
            if not args.dry_run:
                CACHE_PATH.parent.mkdir(exist_ok=True)
                CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        triples = {p["key"]: cache.get(p["key"], []) for p in paras}

        bm = BM25Okapi([tokenize(p["title"] + " " + p["text"]) for p in paras])
        s = bm.get_scores(tokenize(ex["question"])).astype(float)
        plain_top = np.argsort(-s)[:K].tolist()
        gs = graph_scores(ex["question"], paras, triples, s)
        graph_top = np.argsort(-gs)[:K].tolist()

        plain_ctx = render_paras([paras[i] for i in plain_top])
        graph_top_paras = [paras[i] for i in graph_top]
        graph_ctx = render_paras(graph_top_paras)
        rel = render_relations(graph_top_paras, triples)
        if rel:
            graph_ctx += "\n\n" + rel

        pa = llm.ask(ANSWER_MODEL, ANSWER_PROMPT.format(context=plain_ctx, question=ex["question"]))
        ga = llm.ask(ANSWER_MODEL, ANSWER_PROMPT.format(context=graph_ctx, question=ex["question"]))
        gold = ex["answer"]
        rows.append({
            "id": ex.get("_id", str(qi)),
            "gold": gold,
            "plain_pred": pa.strip(), "graph_pred": ga.strip(),
            "plain_em": em(pa, gold), "graph_em": em(ga, gold),
            "plain_f1": f1(pa, gold), "graph_f1": f1(ga, gold),
            "plain_both5": float(gold_idx <= set(plain_top)),
            "graph_both5": float(gold_idx <= set(graph_top)),
        })
        print(f"[{qi + 1}/{len(data)}] gold={gold!r} plain={pa.strip()!r} graph={ga.strip()!r}", flush=True)

    def col(name):
        return [r[name] for r in rows]

    print(f"\nn={len(rows)}", flush=True)
    for system in ("plain", "graph"):
        print(f"{system:6s} EM={statistics.mean(col(system + '_em')):.3f} "
              f"F1={statistics.mean(col(system + '_f1')):.3f} "
              f"both@5={statistics.mean(col(system + '_both5')):.3f}", flush=True)

    summary = {"n": len(rows), "k": K, "beta": BETA, "gamma": GAMMA, "paired": {}}
    for metric in ("f1", "em", "both5"):
        pt = metrics.paired_bootstrap(col("plain_" + metric), col("graph_" + metric))
        summary["paired"][metric] = pt
        print(f"graph - plain [{metric}]: delta={pt['delta']:+.4f} p={pt['p_value']:.4f}", flush=True)

    if not args.dry_run:
        out_dir = HERE / "results"
        out_dir.mkdir(exist_ok=True)
        (out_dir / f"graphrag_hotpot_{provider}.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2, default=float), encoding="utf-8"
        )
        print("saved benchmarks/results/graphrag_hotpot.json", flush=True)


if __name__ == "__main__":
    main()
