# InsightFlow multi-hop benchmark

**Vector retrieved complete evidence most often and had the lowest median retrieval latency.** GraphRAG recovered 11 questions Hybrid missed and lost 15 that Hybrid had covered. The difference in complete evidence was −2 percentage points, with a paired 95% bootstrap interval of −7 to +3 points. This sample gives no clear evidence of a gain from always expanding the graph.

## Retrieval on 200 questions per mode

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@6 | MRR@6 | Complete@6 | Median | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector | 41.25% | 72.50% | 82.75% | 85.00% | 0.889 | 141/200 (70.5%) | 51.8 ms | 83.4 ms |
| Hybrid | 37.25% | 64.50% | 77.00% | 81.75% | 0.833 | 131/200 (65.5%) | 68.4 ms | 113.4 ms |
| GraphRAG | 37.25% | 57.25% | 75.50% | 80.00% | 0.815 | 127/200 (63.5%) | 127.3 ms | 184.6 ms |

| Question type | Vector complete | Hybrid complete | GraphRAG complete |
|---|---:|---:|---:|
| Bridge | 107/166 | 99/166 | 96/166 |
| Comparison | 34/34 | 32/34 | 31/34 |

GraphRAG added at least one linked passage on 199 of 200 questions. Its median retrieval time was 1.86× Hybrid's. The paired interval resamples 200 question pairs with replacement 10,000 times, using seed 42 and percentile endpoints. It describes sampling variability conditional on this fixed corpus.

## Answer quality and compute on 30 matched questions per mode

**The local reader struggled even when retrieval succeeded.** Of 58 outputs with all gold passages retrieved across the three modes, 32 were fully supported, 25 were unsupported and one was invalid. The reader sees only the start of each passage. Some answers require facts beyond that cutoff.

| Mode | Supported | Unsupported | Abstained | Invalid | Hallucination rate among factual answers | Unsupported per question |
|---|---:|---:|---:|---:|---:|---:|
| Vector | 11 | 19 | 0 | 0 | 19/30 (63.3%) | 63.3% |
| Hybrid | 10 | 20 | 0 | 0 | 20/30 (66.7%) | 66.7% |
| GraphRAG | 11 | 17 | 1 | 1 | 17/28 (60.7%) | 56.7% |

The denominators matter. GraphRAG and Vector produced the same number of supported answers. Treat the differences as exploratory. A single AI review of 30 questions per mode cannot establish a reliable ranking of hallucination rates for a deployed assistant.

| Mode | Median retrieval + reader | p95 retrieval + reader | CPU seconds for 30 queries | Reader input / output tokens | API fees |
|---|---:|---:|---:|---:|---:|
| Vector | 1.008 s | 1.346 s | 36.56 | 14,764 / 136 | $0 |
| Hybrid | 0.996 s | 1.321 s | 37.88 | 14,746 / 133 | $0 |
| GraphRAG | 1.072 s | 1.478 s | 46.06 | 14,762 / 151 | $0 |

Shared index construction, including local BGE loading and embedding, took 246.82 seconds wall time and 918.45 process CPU seconds. Mean retrieval CPU time over all 200 questions was 224, 293 and 519 ms respectively. API fees are zero by construction. These timings do not price a hosted deployment.

## What changed on individual questions

- **Recovered evidence** for `5a8e3ea95542995a26add48d`. All readers returned New York City. Only GraphRAG joined the film entry to director Adriana Trigiani's biography, grounding the location.
- **Displaced evidence** for `5ae22b8d554299234fd0440f`. GraphRAG inserted two passages and dropped the biography connecting Kasper Schmeichel to his father. The model named the right award without evidence for that link.
- **Reader error** for `5a8a3e745542996c9b8d5e70`. GraphRAG retrieved the game and its adventure. The reader returned the game title instead of Arena of Khazan.

The next experiment should retain the original candidates, rerank graph neighbors alongside them and measure whether fewer good passages get displaced. Test on a fresh split. Separately, compare longer or sentence-selected evidence with the current passage prefixes using the same reader.

## What was measured

The first 200 rows of the [HotpotQA](https://hotpotqa.github.io/) distractor validation split supply 166 bridge and 34 comparison questions. We pooled their candidate passages, deduplicated by title, and assigned zero-based IDs in sorted title order. All three modes searched the same 1,991 passages. Every distinct supporting title is required. Gold titles and answers never enter the search, graph, reranker or prompt. A title is part of each searchable passage.

This is a custom pooled subset. It differs from both the official per-question distractor task and the full Wikipedia task. The first 200 rows are a convenience sample. No parameters were tuned against these labels.

1. Vector uses BGE-small-en-v1.5, 512-token truncation, normalized CLS embeddings and exact cosine search.
2. Hybrid fuses the top 20 dense and top 20 BM25 results using InsightFlow's reciprocal rank fusion with constant 60. It keeps 20 candidates.
3. All modes use the app's lightweight reranker and keep six passages. GraphRAG runs the app's two-hop entity expansion on Hybrid's ranking with a bounded in-memory substring lookup. It retains Hybrid's top seed. The other five slots can change.

The offline substitutes for cloud embedding search and PostgreSQL are shared across modes where applicable. The query order is fixed and the mode order rotates. Each search recomputes the query embedding. Each generation starts with empty model state. Warm-up and shared indexing are excluded. BGE and FLAN ran on CPU with four and one ONNX Runtime threads respectively. The virtual host reported Intel Xeon Platinum 8573C. Timing reflects this shared environment and can vary on reruns.

### How to read the scores

- **Recall@K** averages the fraction of distinct gold passages in the first K results per question. Retrieving one of two required passages scores 0.5.
- **MRR@6** averages the reciprocal rank of the first gold passage, with zero for misses. It cannot measure a missing second hop.
- **Complete@6** requires every gold passage in the top six. It measures passage retrieval. A reader can still miss a sentence in a long passage.
- **Latency** uses wall time. Retrieval includes embedding, search, reranking and any traversal. Paired total latency adds the retrieval and reader durations for the same question and mode before taking percentiles. This excludes transport, UI, authentication and service overhead.
- **Compute** uses process CPU time and actual reader token counts including the decoder end token when emitted. Local inference used no billable API calls. Provider pricing, infrastructure allocation, electricity and storage costs are outside the run.

### Answer review

The first 30 of the same 200 questions were fixed for answer review before retrieval results were available. The reader is quantized FLAN-T5-base with greedy decoding capped at 24 output tokens. Each passage receives an equal share of the remaining 512 input tokens after the prompt and question. Unused space from short passages is left empty. All six passage prefixes are supplied in rank order. This uses a short-answer prompt with an explicit unknown option. The deployed chat model and citation prompt were outside this run.

The hallucination estimate is the fraction of substantive responses whose implied answer lacks sufficient support or contradicts the supplied excerpts. A correct guess with a missing link counts as unsupported. The review accepts alternate names and straightforward inference. An explicit refusal is an abstention. Repetition with no interpretable answer is invalid. Neither enters the factual-answer denominator. The per-question column uses all 30 queries. Some questions and reference answers are ambiguous. See the reasoning for each judgment in [audit.csv](audit.csv). The AI reviewer could see the gold answer and mode, and no independent human reviewer validated the judgments.

## Reproduce and inspect

Use Python 3.12 in a clean environment from the backend directory. Rescoring the saved results and running the scoring tests only require NumPy. The full run downloads the validation data, tokenizers and models into the cache, verifies [SHA-256 hashes](assets.json), then writes results to a new directory. Choose a new output path for each rerun.

```bash
python -m pip install -r benchmarks/hotpot/requirements.txt
python -m benchmarks.hotpot_score benchmarks/hotpot
python -m unittest discover -s benchmarks/hotpot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m benchmarks.hotpot --out benchmarks/.cache/run1
python -m benchmarks.hotpot_score benchmarks/.cache/run1
python -m benchmarks.hotpot --inspect --out benchmarks/hotpot
```

[Raw retrieval ranks](retrieval.csv) and [reader outputs](answers.csv) join on question ID and mode. The [summary](summary.json) is computed by [the scorer](../hotpot_score.py). [The runner](../hotpot.py) reconstructs the sorted passage IDs and reader input. The inspect command prints decoded reader prompts for review. Machine timings will vary and model runtimes may change near-tied ranks or decoded answers.

A fresh run produces no audit labels. Review the new prompts and answers before reporting a new hallucination rate. Use the same audit columns and per-row fingerprint from the scorer. A changed ranking or answer invalidates the saved fingerprint. The scorer rejects missing pairs, duplicate results and mismatched audits.
