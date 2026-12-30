"""Matched multi-hop retrieval and answer generation. See hotpot/README.md."""

import argparse
import asyncio
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from app.reranking.lightweight_reranker import LightweightReranker
from app.retrieval.base_retriever import RetrievedChunk
from app.retrieval.entity_graph import expand_graph
from app.retrieval.rrf_fusion import rrf_fusion
from benchmarks.retrievers import BM25Index

MODES = ("vector", "hybrid", "graph")
LIMIT, K = 20, 6
N, ANSWERS = 200, 30
PREFIX = "Represent this sentence for searching relevant passages: "


def dataset(root):
    rows = pq.read_table(root / "hotpot.parquet").slice(0, N).to_pylist()
    passages = {}
    for r in rows:
        ctx = r["context"]
        for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True):
            body = "".join(sentences)
            if passages.setdefault(title, body) != body:
                raise ValueError(f"Conflicting passages for {title}")
    # Stable IDs independent of question order, no relevance labels in the index.
    docs = [
        RetrievedChunk(
            str(i), title + "\n" + passages[title], 0.0, {"document_id": str(i), "source": title}
        )
        for i, title in enumerate(sorted(passages))
    ]
    ids = {d.metadata["source"]: d.id for d in docs}
    gold = [sorted({ids[t] for t in r["supporting_facts"]["title"]}) for r in rows]
    if len(rows) != N or any(len(g) < 2 for g in gold):
        raise ValueError("Expected multi-document validation cases")
    return rows, docs, gold


class Encoder:
    def __init__(self, root):
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=512)
        config = ort.SessionOptions()
        config.intra_op_num_threads = 4
        self.model = ort.InferenceSession(
            str(root / "bge.onnx"), config, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        batch = {
            field: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
            for field, attr in (
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            )
        }
        cls = self.model.run(None, batch)[0][:, 0, :]
        return cls / np.linalg.norm(cls, axis=1, keepdims=True)


class Index:
    def __init__(self, root, docs):
        self.docs = docs
        self.lower = [d.content.lower() for d in docs]
        self.bm25 = BM25Index(docs)
        self.encoder = Encoder(root)
        self.reranker = LightweightReranker()
        order = sorted(range(len(docs)), key=lambda i: len(docs[i].content))
        self.matrix = np.empty((len(docs), 384), dtype=np.float32)
        for start in range(0, len(order), 16):
            idx = order[start : start + 16]
            self.matrix[idx] = self.encoder.encode([docs[i].content for i in idx])

    async def lookup(self, keys):
        hits = []
        for d, body in zip(self.docs, self.lower, strict=True):
            if any(k in body for k in keys):
                hits.append(d)
                if len(hits) == 100:
                    break
        return hits

    async def search(self, query, mode):
        scores = self.matrix @ self.encoder.encode([PREFIX + query])[0]
        hits = [
            replace(self.docs[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(np.argsort(-scores, kind="stable")[:LIMIT])
        ]
        if mode != "vector":
            hits = rrf_fusion([hits, self.bm25.search(query, LIMIT)])[:LIMIT]
        ranked = await self.reranker.rerank(query, hits, top_k=K)
        if mode == "graph":
            ranked = await expand_graph(query, ranked, self.lookup, K)
        return ranked


def rotated(i):
    n = i % len(MODES)
    return MODES[n:] + MODES[:n]


async def retrieve(root, out):
    rows, docs, gold = dataset(root)
    start = perf_counter()
    cpu = process_time()
    index = Index(root, docs)
    print(
        "Index", len(docs), "passages", perf_counter() - start, "s", process_time() - cpu, "CPU s"
    )
    for mode in MODES:
        await index.search("Who published the first edition of this book?", mode)
    with (out / "retrieval.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "type", "mode", "gold", "ranked", "links", "ms", "cpu_ms"])
        for i, row in enumerate(rows):
            for mode in rotated(i):
                start, cpu = perf_counter(), process_time()
                hits = await index.search(row["question"], mode)
                ms, cpu_ms = (perf_counter() - start) * 1000, (process_time() - cpu) * 1000
                writer.writerow(
                    [
                        row["id"],
                        row["type"],
                        mode,
                        " ".join(gold[i]),
                        " ".join(d.id for d in hits),
                        sum("graph_link" in d.metadata for d in hits),
                        round(ms, 4),
                        round(cpu_ms, 4),
                    ]
                )
            if i % 20 == 19:
                print(i + 1, "queries per mode")
                f.flush()


class Reader:
    """Greedy FLAN-T5 decoding, with fresh encoder and KV state for each call."""

    def __init__(self, root):
        base = root / "flan"
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        self.encoder, self.decoder = (
            ort.InferenceSession(str(base / name), config, providers=["CPUExecutionProvider"])
            for name in ("encoder_model_quantized.onnx", "decoder_model_merged_quantized.onnx")
        )

    def tokens(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def prompt(self, question, passages):
        header = self.tokens(
            "Answer using only these passages. If the evidence is insufficient, "
            "answer unknown. Give a short answer."
        )
        end = self.tokens("Question: " + question + " Answer:") + [1]
        budget = (512 - len(header) - len(end)) // K
        if budget <= 0 or len(passages) != K:
            raise ValueError("Invalid input for the reader context window")
        parts = [self.tokens(f"Passage {i}: " + p)[:budget] for i, p in enumerate(passages, 1)]
        return header + [t for part in parts for t in part] + end

    def answer(self, question, passages):
        ids = np.array([self.prompt(question, passages)], dtype=np.int64)
        mask = np.ones_like(ids)
        (states,) = self.encoder.run(None, {"input_ids": ids, "attention_mask": mask})
        cache = {
            s.name: np.zeros((1, 12, 0, 64), dtype=np.float32)
            for s in self.decoder.get_inputs()
            if s.name.startswith("past_key_values.")
        }
        generated = []
        token = 0
        for step in range(24):
            logits, *values = self.decoder.run(
                None,
                {
                    "input_ids": np.array([[token]], dtype=np.int64),
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": states,
                    "use_cache_branch": np.array([step > 0]),
                    **cache,
                },
            )
            token = int(logits[0, -1].argmax())
            generated.append(token)
            if token == 1:
                break
            for name, value in zip(cache, values, strict=True):
                if not step or ".decoder." in name:
                    cache[name] = value
        return self.tok.decode(generated).strip(), ids.size, len(generated)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def generate(root, out):
    rows, docs, _ = dataset(root)
    ranks = {(r["id"], r["mode"]): r["ranked"].split() for r in read_csv(out / "retrieval.csv")}
    reader = Reader(root)
    reader.answer("What color is the sky?", ["The sky is blue."] * K)
    with (out / "answers.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "mode", "answer", "input_tokens", "output_tokens", "ms", "cpu_ms"])
        for i, r in enumerate(rows[:ANSWERS]):
            for mode in rotated(i):
                passages = [docs[int(j)].content for j in ranks[r["id"], mode]]
                start, cpu = perf_counter(), process_time()
                answer, n_in, n_out = reader.answer(r["question"], passages)
                ms, cpu_ms = (perf_counter() - start) * 1000, (process_time() - cpu) * 1000
                writer.writerow(
                    [r["id"], mode, answer, n_in, n_out, round(ms, 4), round(cpu_ms, 4)]
                )
                f.flush()
            print(i + 1, "answers per mode")


def assets(root):
    from shutil import copyfileobj
    from urllib.request import urlopen

    manifest = Path(__file__).with_name("hotpot") / "assets.json"
    for name, (url, expected) in json.loads(manifest.read_text()).items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            temporary = dest.with_suffix(".part")
            with (
                urlopen("https://huggingface.co/" + url, timeout=180) as response,
                temporary.open("wb") as file,
            ):
                copyfileobj(response, file)
            temporary.replace(dest)
        with dest.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Unexpected bytes for {dest}. Check the download or upstream revision."
                )


def inspect_prompts(root, out):
    """Show the precise evidence available to the reader without re-running inference."""
    rows, docs, _ = dataset(root)
    questions = {r["id"]: r["question"] for r in rows}
    ranks = {(r["id"], r["mode"]): r["ranked"].split() for r in read_csv(out / "retrieval.csv")}
    reader = Reader(root)
    for r in read_csv(out / "answers.csv"):
        key = (r["id"], r["mode"])
        passages = [docs[int(j)].content for j in ranks[key]]
        print(*key, reader.tok.decode(reader.prompt(questions[r["id"]], passages)), r["answer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("benchmarks/.cache/hotpot"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/.cache/run"))
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    assets(args.cache)
    if args.inspect:
        inspect_prompts(args.cache, args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        asyncio.run(retrieve(args.cache, args.out))
        generate(args.cache, args.out)
