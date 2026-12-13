# Decision Log

One entry per decision: what was decided, what else was considered, and why. Newest at the bottom.

## 2026-12-12: Name the project Kura

- **Decision:** Rename CacheBench to Kura (蔵, a traditional Japanese storehouse).
- **Alternatives:** Deja, Encore, Kodama.
- **Why:** Short, accurate meaning, works as a CLI (`kura tune`). Eclipse Kura (an IoT gateway framework) shares the name; accepted the overlap.

## 2026-12-12: FAISS flat inner-product index with ID map

- **Decision:** One flat inner-product index per namespace, wrapped in an ID map, with normalized embeddings (cosine similarity).
- **Alternatives:** HNSW (approximate, faster at scale, but no removal); a vector database (out of scope).
- **Why:** Exact search and removal by ID, so expired and evicted entries are removed directly. Removal cost grows with index size and is benchmarked at full capacity.

## 2026-12-12: Coalesce on exact keys only in v1

- **Decision:** Coalesce concurrent identical misses on the exact key. If the leading request fails, waiters make their own backend calls.
- **Alternatives:** Semantic coalescing of in-flight requests.
- **Why:** Semantic coalescing needs a similarity check on requests with no answer yet. Too much complexity for v1.

## 2026-12-12: Report local inference as resource use

- **Decision:** Dollar savings are reported only for the paid API (actual tokens × documented pricing).
- **Why:** Local inference has no per-request price, so a dollar figure would be made up.

## 2026-12-12: Defer the automated answer grader to v1.5

- **Decision:** v1 uses QQP labels plus a hand-checked sample of about 100 pairs.
- **Why:** A grader needs its own validation against human labels; that work fits v1.5.

## 2026-12-12: Tooling: uv, ruff, mypy --strict, pytest, Python 3.13

- **Decision:**
  - uv for dependencies and the Python version.
  - ruff for lint and format.
  - mypy --strict with the pydantic plugin.
  - pytest with anyio's plugin.
  - httpx for the backend client and test transports.
  - Stdlib logging with a JSON formatter.
  - A hand-written asyncio load generator.
- **Alternatives:**
  - Poetry (slower, would add a tool).
  - flake8 + black + isort (three tools instead of one).
  - pyright (weaker pydantic support).
  - pytest-asyncio (an extra dependency).
  - structlog.
  - locust or k6.
- **Why:** The fewest tools and dependencies. Python 3.13 rather than 3.12, because torch, onnxruntime and faiss-cpu all ship 3.13 wheels.

## 2026-12-12: QQP from the GLUE mirror, sha256-pinned

- **Decision:** Use `dl.fbaipublicfiles.com/glue/data/QQP-clean.zip`, with labeled pairs from train and dev (404,276 pairs). Read straight from the zip and verify the checksum before every use.
- **Alternatives:** The original Quora TSV (URL dead). Hugging Face `datasets` (an extra dependency).
- **Why:** It is the only working source of the original data, and pinning it makes every result reproducible. The license is still unresolved; see docs/qqp.md.

## 2026-12-12: Request boundary details (approved in the week 1 plan review)

- **Decision:**
  - Temperature must be explicitly 0. Omitted means bypass, because OpenAI's default is 1.
  - Any unrecognized field, top-level or per message, bypasses.
  - A request is cacheable only as at most one leading system/developer message plus one user message.
  - Models without a pinned identity in config bypass (`unpinned_model`).
  - The prompt key is byte-exact, with no normalization.
  - The system role is part of the namespace digest (system ≠ developer).
- **Alternatives:**
  - Treating omitted temperature as 0.
  - Dropping unknown fields.
  - Trimming or case-folding prompts.
  - Trusting model aliases.
- **Why:** Each alternative can make two requests that need different answers share a key. Bypassing costs some hit rate, and every bypass reason is logged.

## 2026-12-12: Multi-part content bypasses (implementation choice, for review)

- **Decision:** A content list is cacheable only as exactly one `{"type": "text"}` part. More than one text part bypasses (`multi_part_content`).
- **Alternative:** Joining the parts into one prompt.
- **Why:** Whether a model reads `["a", "b"]` as `"ab"` or `"a b"` depends on the provider. Guessing wrong would make different requests share a key.

## 2026-12-12: Every request field needs an explicit cacheability decision

- **Decision:** Each modeled request field is listed as generation (goes in the namespace), gated (decides cacheability) or structural. A test fails if a new field is added to the schema without being listed.
- **Why:** Otherwise someone could add a field the backend sees but the key ignores, which would serve wrong answers silently.

## 2026-12-12: One OpenAI-compatible backend class for local, and maybe paid

- **Decision:** `OpenAICompatibleBackend` forwards the request body unchanged. The local backend (Ollama, llama.cpp or vLLM) is one configured instance of it. One backend is active per gateway, chosen by config.
- **Alternatives:** Separate classes per provider. Choosing the backend per request.
- **Why:** Local servers all speak this API, so one class covers them. Choosing per request would be routing, which is v2. A non-OpenAI paid API would get its own class that translates.

## 2026-12-12: Caches raise; the pipeline fails open

- **Decision:** Cache implementations raise CacheError. One guarded call in the pipeline puts a time limit on every cache operation and turns any `Exception` into "no result" plus a log entry. `CancelledError` still propagates.
- **Alternative:** Each cache swallows its own errors.
- **Why:** The fail-open policy lives in one place, which the fault-injection tests can target. Catching all of `Exception` means a bug in a cache can't fail requests either.

## 2026-12-12: Single TTL stamped by the pipeline

- **Decision:** The pipeline sets `expires_at = created_at + cache_ttl_s` on each entry, and caches only enforce it.
- **Alternative:** Each cache applies its own TTL.
- **Why:** An answer written to both caches expires at the same moment in both.

## 2026-12-12: Cache writes after the response, bounded (approved in plan review)

- **Decision:** On a miss, the response returns first and the cache write runs as a background task. Past `max_pending_writes` in flight, a write is dropped and logged.
- **Alternative:** Write before returning.
- **Why:** Keeps the write out of miss latency. The cost is that an identical request arriving in that short gap also misses; coalescing (week 2) covers the concurrent case.

## 2026-12-12: Cache-hit response shape (approved in plan review)

- **Decision:**
  - A hit gets a fresh `id` (`kura-…`) and `created`.
  - The rest of the body, including the original `usage`, is unchanged.
  - Headers: `x-kura-cache` (outcome), `x-kura-request-id`, and `x-kura-similarity` (semantic hits only).
  - Logs record `billed=false` for hits.
- **Alternative:** Zeroing `usage` on hits.
- **Why:** OpenAI clients see a normal response, and savings accounting uses the log rather than the response body.

## 2026-12-12: Reject stream=true in v1 (implementation choice, for review)

- **Decision:** Return a 400 `invalid_request_error` for `stream: true`.
- **Alternative:** Proxy streams through uncached.
- **Why:** Streaming is v1.5 scope. Half-supporting it now would mean building and testing a streaming proxy early. A clear 400 is honest about what v1 does.

## 2026-12-12: Overhead definition and where it is measured

- **Decision:** Overhead = per-request in-app gateway time minus time inside the backend call. Report its percentiles. `RequestLogMiddleware` times from request entry to the last response byte handed to the server. The client-side difference of percentiles (gateway vs direct) is reported only as a cross-check.
- **Alternative:** p95(gateway) − p95(direct). Rejected because a difference of percentiles isn't the percentile of differences, and in practice it is noisy (it went negative at c=16).
- **Why / history:** The first implementation timed only the pipeline, and the cross-check exposed the gap. The fix widened the measurement; it did not loosen it. The superseded run is kept with a note.

## 2026-12-12: Embedding runtimes stay bench-only until chosen

- **Decision:** sentence-transformers (torch) and fastembed (ONNX) live in the `embed-bench` dependency group. numpy joined the dev group early; it becomes a runtime dependency with FAISS in week 2.
- **Why:** Avoids shipping about 630 MB of torch before the data picks a runtime. The data favors ONNX; see docs/baseline.md.

## 2026-12-12: Seeded `random` allowed by lint

- **Decision:** Disable ruff S311 project-wide.
- **Why:** Seeded RNGs exist for reproducible splits and benchmarks and are never used for anything security-related.
