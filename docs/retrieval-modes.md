# Comparing three retrieval modes in InsightFlow

Select a mode above the chat input. Each mode uses the configured reranker, answer model, grounding
prompt and maximum number of context passages. The difference is how passages reach the model.

| Chat option | API value | Retrieval |
|---|---|---|
| Vector | `vector` | Embedding similarity supplies candidates. |
| Hybrid (default) | `hybrid` | Fuse vector and PostgreSQL full-text ranks with reciprocal rank fusion, then rerank. |
| GraphRAG | `graph` | Start with Hybrid and follow shared entity mentions to passages beyond the initial candidates. |

## Trace a two-hop question

Upload these three fictional records as separate text files. Ask **Where is the company operating
Orchid's merchant account headquartered?** Inspect the source chips and expand each passage.

| File | Text |
|---|---|
| account.txt | Orchid uses merchant account M-482. |
| registry.txt | M-482 is operated by Aspen Group. |
| profile.txt | Aspen Group is headquartered in Hyderabad. |

If the account is the top seed, the expected path runs from account to registry through **M-482**,
then to profile through **Aspen Group**. A link establishes a shared mention only. Read the supporting
sentences to verify the relationship. The actual seed depends on the embedding model and corpus.

## API

Send an authenticated POST to `/api/chat/stream` for document QA. The same field applies to the
document QA route in `POST /api/chat`. Its intent classifier can still route other tasks to the
existing summary, comparison or database agents. Browser EventSource uses the `retrieval_mode`
query parameter on `GET /api/chat/stream`.

```json
{"query":"Where is the company operating Orchid's merchant account headquartered?","retrieval_mode":"graph"}
```

Optional `document_ids` restrict the search to selected documents (repeat the parameter for GET).
An omitted or empty list searches all of the authenticated user's documents. The SSE `sources` event
and ordinary document QA response include `metadata.retrieval_mode` and `metadata.graph_hops`.
A linked source carries `graph_link.entity`, `graph_link.parent_chunk_id` and `graph_link.hop`.
The transcript retains these fields. Linked sources have no similarity percentage.

## Graph construction and limits

[Traversal](../backend/app/retrieval/entity_graph.py) builds a local bipartite graph of passages
and names, acronyms and hyphenated identifiers. A hop goes from one passage through a shared
mention to another passage. [Lookup](../backend/app/retrieval/pipeline.py) scopes every database
query to the current user and any document filter, then verifies exact extracted mentions in Python.
The search expands up to 24 keys per round, examines up to 100 matching rows ordered by ID and
keeps up to eight paths for the next round. It stops after two hops or earlier if the context
budget runs out. It favors terms in the question missing from the seed, different documents,
rare links and shorter paths, in that order. The best complete path goes first. Remaining slots
use the original reranked results. With no link the Hybrid context stays unchanged.

This is a query-time mention graph. It does not resolve aliases, infer typed relations or maintain
global communities. English capitalization, ambiguous names and popular entities can cause misses
or false links. A wrong seed can displace good results. Substring filtering can scan many rows
even with the output cap. Measure latency before scaling, and consider an indexed entity table.

## Measure the trade-off

See the [matched offline HotpotQA benchmark](../backend/benchmarks/hotpot/README.md) for the three-mode results, model outputs and scoring rules. The following procedure measures retrieval against a connected deployment.

From `backend/`, use a test account with a populated vector index and PostgreSQL store. Create
`cases.jsonl` with one question and the IDs of **all** required supporting documents per line.
Replace the example UUIDs with your own. Include unrelated distractors in the index.

```json
{"query":"Who operates Orchid's merchant account?","support_ids":["00000000-0000-4000-8000-000000000001","00000000-0000-4000-8000-000000000002"]}
```

```bash
python -m benchmarks.compare_modes cases.jsonl --user-id "$TEST_USER_ID" --output mode_results.json
```

The command uses the configured embedding provider and may incur charges. It runs all three
modes on the same corpus, rotates the order, and saves per-question results without question text.
Gold IDs are used only for scoring. Mean support recall measures the fraction of required
documents retrieved. Complete evidence rate measures how often every required document was found.
Check empty results, provider logs and median retrieval latency alongside both metrics. Run separate
files for single-hop and multi-hop questions. Document coverage alone does not establish that the
passages or generated answers are correct.

For a functional check, run `python -m pytest tests/unit/test_entity_graph.py tests/integration/test_graph_retrieval.py`.
The integration test needs a PostgreSQL `DATABASE_URL`. It uses temporary rows and controlled vector
results to exercise traversal, isolation and fusion. It does not estimate real-model quality.
