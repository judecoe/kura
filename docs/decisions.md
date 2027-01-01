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

## 2026-12-20: Embedding model: bge-small-en-v1.5, MiniLM as the fallback

- **Decision:** Use bge-small-en-v1.5. Switch to all-MiniLM-L6-v2 only if the real gateway misses the overhead budget with bge-small.
- **Alternative:** MiniLM now, as the week 1 numbers suggested.
- **Why:**
  - The week 1 test had 16 callers that only embedded. The budget is about 16 concurrent requests, which also wait on a backend. With the overhead benchmark's 50 ms backend wait, embedding p95 on the PC was about 20 ms for bge-small and 16 ms for MiniLM (embedding only: 42-45 ms and 20-21 ms).
  - MiniLM's model card lists 103,663 Quora question triplets as training data, so a false-hit rate measured on QQP could look better than it is. bge-small's card doesn't mention QQP training, which doesn't rule it out. The write-up must say so.
- **Status of the numbers:** Exploratory, embedding alone, not kept as raw results. The committed step 2 benchmark decides whether the fallback applies.

## 2026-12-20: Embedding runtime: onnxruntime directly

- **Decision:** Run the ONNX model with onnxruntime and tokenizers, and download it with huggingface-hub. We own the tokenizing and pooling code.
- **Alternatives:** fastembed (Windows Application Control blocks its mmh3 DLL on the dev PC, so it would only run in Docker). torch (about 633 MB installed, and 2-4x slower in week 1).
- **Why:** It runs natively and in Docker. Pair similarities match torch to within 0.0008 on 300 QQP pairs.

## 2026-12-20: Correctness target confirmed

- **Decision:** The upper bound of the 95% confidence interval on the held-out false-hit rate is at most 5%. Fixed from here on.
- **Alternative:** 2%, a stronger claim that might leave almost no semantic hits.
- **Why:** The QQP inspection gave no reason to change it, and it was confirmed before any threshold results existed.

## 2026-12-20: Overhead budget confirmed, and where it is judged

- **Decision:** p95 overhead on a miss is at most 30 ms at 16 concurrent requests. It is judged with the gateway running natively on the dev PC (Ryzen 5 5600X), Redis in Docker, and the 50 ms fake backend. A full Docker Compose run is reported alongside it.
- **Also required:** Report how many semantic lookups timed out next to the overhead figure. A skipped lookup is fast, so timeouts would otherwise make overhead look better.
- **Alternative:** Judging it inside Docker Compose, which is closer to what ships but had not been measured.
- **Why:** The number is unchanged from the proposal. The setup is fixed before the semantic cache exists.

## 2026-12-20: Paid API: Gemini 2.5 Flash-Lite

- **Decision:** Use `gemini-2.5-flash-lite` through Google's OpenAI-compatible endpoint for the final runs. Make one test call first to confirm it accepts temperature 0. The fallback is `gpt-6-luna`.
- **Alternatives:** `gpt-6-luna` accepts temperature only with `reasoning_effort: "none"`, a field the boundary doesn't recognize, so it would need a schema and cache key change. `gpt-4.1-mini` shuts down on January 14, 2027.
- **Why:** Thinking is off by default, so requests should be cacheable without changing the boundary. It is also the cheapest of the three: $0.10 input and $0.40 output per 1M tokens (checked December 20, 2026; recheck before the final runs).
- **Tradeoff:** The endpoint is in beta, and Google points new projects to newer models.

## 2026-12-20: Redis exact-match cache

- **Decision:**
  - `KURA_REDIS_URL` turns Redis on. Without it, the exact cache stays in memory.
  - The gateway starts even if Redis is down.
  - No client retries, and no optional handshake messages (RESP3 `HELLO`, client info).
  - Redis bounds memory itself (`maxmemory` with `allkeys-lru`) and deletes entries at their TTL. `get` also checks `expires_at`, so the gateway's clock decides.
  - A stored value that can't be read raises CacheError instead of counting as a miss, so it is logged. The next write replaces it.
- **Alternatives:** redis-py's default retries and handshake. Evicting from the client.
- **Why:** Everything has to fit in the 10 ms cache limit. On the dev PC, 16 first connections at once took up to 16 ms with the default handshake and 7 ms without it. A retry would spend the limit on a server that just failed.
- **Windows:** Use `127.0.0.1`, not `localhost`. `localhost` tries IPv6 first and took about 2 s to connect, so every lookup would time out.

## 2026-12-20: Tests need a real Redis

- **Decision:** The suite runs against the Redis in compose.yaml (`make redis`) and fails if it isn't running. Each test uses a random key prefix, so nothing is flushed.
- **Alternatives:** fakeredis. Skipping when Redis is missing.
- **Why:** The bugs that matter here are in timeouts, cancellation and connection reuse, which an imitation wouldn't show. One test cancels a lookup partway through and checks that the late reply never reaches the next request. A skip could pass unnoticed.

## 2026-12-20: Depend on sniffio

- **Decision:** Add sniffio as a runtime dependency, although Kura never imports it.
- **Alternative:** Marking the module as missing in `sys.modules` ourselves. That needs no dependency, but it is a hack that could confuse other libraries.
- **Why:** httpcore (inside httpx) tries `import sniffio` several times per request and carries on without it. Python doesn't cache failed imports, so each try searched the disk again. That cost about 5 ms of CPU per request on the dev PC and kept the event loop about 97% busy. A test checks that a warm backend call looks for no modules at all.

## 2026-12-20: One thread owns the semantic index

- **Decision:** A single thread does every index search, insert and removal.
- **Alternative:** Searches on several threads and one writer, kept apart by a lock (the approved plan).
- **Why:** FAISS can't be read while it is being changed. With one owner that can't happen, so there is no lock to get wrong. Searching is far quicker than embedding, so this thread isn't the bottleneck. Step 4 measures that at full capacity.

## 2026-12-20: Prompts the model can't fully read skip the semantic cache

- **Decision:** A prompt never hits and is never stored if it is longer than the model reads (256 tokens for MiniLM, 512 for bge-small) or has a character the model doesn't know.
- **Alternative:** Cutting off long prompts, as sentence-transformers and fastembed do.
- **Why:** The model turns everything it can't read into nothing, or into one shared token. Two long prompts that differ only at the end scored 1.000000, and so did two prompts that differed only by emoji. No threshold can separate those.
- **Known gap:** Prompts that differ only in case, accents or spacing also score 1.0 ("polish" and "Polish", "resume" and "résumé", differently indented Python). Most such pairs do mean the same thing, so these still hit. This belongs in the write-up's limitations.

## 2026-12-20: Semantic cache behavior

- **Decision:**
  - The threshold has no default. Semantic mode won't start without one.
  - Capacity counts entries across all namespaces, and a namespace's index is deleted when it becomes empty. Until eviction arrives in step 4, a full index skips new entries.
  - An expired entry never hides a live one behind it, and never blocks a near-duplicate from being stored.
  - Semantic hits are not copied to the exact cache.
  - Semantic lookups have their own 100 ms limit. If a lookup fails, the write after it is skipped too.
  - The embedding model is loaded at startup, and the gateway won't start if it can't be. Redis being down doesn't stop startup.
- **Alternatives:** A default threshold. Copying semantic hits to the exact cache, which would turn a possibly wrong match into an exact hit with no similarity score in the log.
- **Why:** A guessed threshold silently serves wrong answers. A write after a failed lookup would need the same broken or overloaded embedder. A missing model is a setup mistake that won't fix itself, while Redis can come back.

## 2026-12-20: Drop torch and fastembed

- **Decision:** Remove the `embed-bench` dependency group. Tests compare our similarity scores with reference values computed once from the original PyTorch models.
- **Why:** The runtime comparison is settled, and the group installed more than 600 MB. The week 1 results and the script that produced them are still in git history.

## 2026-12-20: The fallback applies: MiniLM becomes the default model

- **Decision:** Switch the default to all-MiniLM-L6-v2. bge-small stays available through `KURA_EMBED_MODEL`.
- **How it was decided:** The rule was set before these runs: three runs per model at 16 concurrent requests, pooled, same setup, and the pooled p95 has to be at most 30 ms.

  | Model | p95 of each run | Pooled p95 | Semantic timeouts |
  |---|---|---|---|
  | bge-small-en-v1.5 | 50.6, 37.1, 31.0 ms | 38.5 ms (missed) | 12 of 6,000 |
  | all-MiniLM-L6-v2 | 28.3, 28.9, 29.3 ms | 28.8 ms (met) | 0 of 6,000 |

- **Why the earlier estimate was wrong:** It measured embedding alone at about 20 ms p95 for bge-small. In the real gateway, embedding shares the CPU with the event loop, the benchmark client and the fake backend.
- **Cost, for the write-up:** MiniLM was trained on Quora question pairs, so its false-hit rate on QQP may look better than it would on other traffic. The hand-checked sample is also drawn from QQP, so it doesn't fix this. The adversarial pairs are the only check that doesn't come from QQP.
- **Thin margin:** 1.2 ms under the budget, with a nearly empty index. Coalescing, eviction and a full index still have to fit.

## 2026-12-20: Embedding threads sized to physical cores

- **Decision:** 2 workers with 3 threads each (6 physical cores), and idle threads sleep instead of spinning.
- **Alternatives:** 4 workers with onnxruntime's default of one thread per core each: p95 overhead was 83.8 ms with bge-small. One worker: requests queued behind each other (64 ms or more). 4 or 8 workers with one thread each: 42-44 ms. The last three figures come from exploratory runs that were not kept.
- **Why:** With more busy threads than cores, embeddings slow down each other and the event loop.
- **Caveat:** The setup was tuned with bge-small, then used unchanged for both models.

## 2026-12-21: Pin faiss-cpu to 1.15

- **Decision:** `faiss-cpu>=1.15.1,<1.16` on every machine.
- **Alternatives:** Upgrading the Mac to macOS 15. A different version per platform.
- **Why:** 1.16 has no wheel for macOS 14, so the project didn't install on the Mac. One version everywhere means both machines run the same index code.

## 2026-12-21: How coalescing behaves

- **Decision:**
  - The first request (the leader) does the semantic lookup and the backend call. Identical requests that arrive meanwhile wait for its answer.
  - If the leader fails or is cancelled, each waiter calls the backend itself, without a semantic lookup.
  - Waiters log `leader_outcome`, and the similarity if the shared answer was a semantic hit.
  - A request that waited logs no `overhead_ms`.
- **Alternatives:** Electing a new leader after a failure, which would make waiters queue behind one failing call after another. Coalescing after the semantic lookup, which would embed the same prompt once per request.
- **Why:** A waiter on a semantic hit was served a possibly wrong match too, so false-hit rates have to count it. Its wait mixes the leader's gateway and backend time, so an overhead figure would mean nothing. The budget covers misses, so leaving waiters out doesn't change it.
- **Tradeoff:** If the leader times out, a waiter can wait up to twice the backend limit.

## 2026-12-21: LRU eviction, 1% at a time

- **Decision:** A full index drops all expired entries. If that frees less than 1% of capacity, it also evicts the least recently used entries, across all namespaces, until 1% is free.
- **Alternative:** Evicting exactly one entry per insert.
- **Why:** Every FAISS removal call shifts the vectors it keeps. With 10,000 entries on the Mac, an insert into a full index averaged 0.48 ms evicting 1% at a time and 8.5 ms evicting one at a time (`bench/results/index-20261221T185101Z`). At about 250 misses a second, one at a time would need more than the index thread's whole capacity.
- **Tradeoffs:**
  - Up to 99 entries (at the default capacity) leave slightly early.
  - Exact hits don't count as use, because telling the index thread about each one would slow the fastest path. A prompt served mostly from Redis can age out of the index, and its paraphrases then miss.
  - Capacity is shared, so a busy namespace can push out a quiet one's entries.

## 2026-12-21: A failed index change empties its namespace

- **Decision:** If FAISS fails during an insert or removal, drop that namespace's index and start it empty.
- **Alternatives:** Undoing the change, which needs the FAISS call that just failed. Ignoring the mismatch.
- **Why:** After a partial failure, the index and our records of it disagree. Fault injection showed that every later search near the mismatch then failed, or that an entry was still served after being invalidated. Losing some cached answers is the safe direction.

## 2026-12-21: Shutdown could hang in drain

- **What happened:** `drain()` waited with `gather` in a loop until finished writes removed themselves through callbacks. If every write was already done, `gather` returned without letting those callbacks run, and the loop spun forever. Running the new fault tests in parallel exposed it.
- **Fix:** `drain()` removes the writes it waited for itself.

## 2026-12-21: Bound the work queued on embedding and index threads

- **Decision:** The embedder and the index thread run their work through `BoundedPool` (`src/kura/threads.py`). It counts jobs that are waiting or running and refuses new ones past 256, which makes the lookup fail open at once. A job whose caller has given up is skipped when a thread reaches it.
- **Why:** A plain `ThreadPoolExecutor` keeps a cancelled job in its queue until a thread is free to discard it. With one stuck thread, 1,000 timed-out lookups left 1,000 jobs queued, and the queue would keep growing, which breaks "nothing grows unbounded". 256 is far more than 16 to 64 concurrent requests need at once.
- **Alternatives:**
  - Leaving it for the v1.5 circuit breaker. The bound is a v1 hard rule.
  - Reading the executor's private queue size. That is cheaper but relies on CPython internals.
  - `asyncio.shield` around `wrap_future`, the first version. An overhead A/B on the Mac, alternating old and new code, showed it slower: pooled p95 13.3 ms against 11.3 ms over three pairs, and p50 slower in 6 of 7 pairs. shield adds an event loop step to every call. The pool now fills its own future, which takes no more steps than `run_in_executor`. Over four new pairs it matched the old code: pooled p95 11.1 ms against 11.8 ms, and p50 no slower in any pair.
- **Runs:** `bench/results/overhead-20261221T2255*` to `T2306*`. Commit `2f4ed9e` is the code before the pool, `800f7d4` uses shield, and `31e3225` is the final version. Some runs from about 23:01 to 23:03 reached about 40 ms p95 under both versions; the machine was busy then.

## 2026-12-22: How `kura tune` works

- **Decision:**
  - Input is JSONL `{"id", "a", "b", "acceptable"}` or the pinned QQP zip.
  - Pairs are split 50/50, with seed 20261212, by connected component of prompts. Prompts are linked by case- and whitespace-folded text, so none is on both sides.
  - Scores use the gateway's own embedding code, and an unreadable prompt counts as a miss.
  - The sweep runs from 0.500 to 1.000 in steps of 0.001. A pair hits if its score is at least the threshold, as in the cache.
  - The false-hit rate is judged by the upper end of a two-sided 95% Clopper-Pearson interval.
  - The near-miss pairs are a hard rule: the threshold must be above every near-miss score.
  - The held-out set is measured once and never used to choose again. `kura.env` is written only if the threshold is verified, and the command exits 1 otherwise.
- **Alternatives:**
  - Wilson's interval, which can claim slightly more confidence than the data supports.
  - scipy for the beta function, which would add a dependency. Our own version is tested against closed forms and direct binomial sums.
  - A random pair-level split, which leaks: 111,774 QQP questions appear in more than one pair.
  - A 70/30 split.
- **Why:** Each choice keeps the result something we can defend: the same scores the gateway computes, no shared prompts across the split, and an interval that never overstates confidence.

## 2026-12-22: Choose on the tuning set with one point of headroom

- **Decision:** For a 5% target, the tuning set's upper bound must be at most 4%. The held-out check still uses 5%.
- **Alternatives:** Choosing at the target, as first approved. Choosing with a 99% interval. A 4.5% headroom.
- **Why:** The loosest threshold that only just passes tends to be one where the tuning half was lucky, and the held-out half then misses the target. The end-to-end test hit this twice on generated data. In 300 simulated splits at QQP's size (made-up score distributions, Wilson interval for speed), the verification rates were:
  - choosing at the target: 62%;
  - choosing with a 99% interval: 75%;
  - 4.5% headroom: 99%;
  - 4% headroom: 100%, giving up about 1.6 points of hit share.

  Decided before any QQP result existed. It is stricter than the target, never looser. At 5,000 pairs per half, no rule verified more than 27% of the time, so small datasets mostly won't verify.

## 2026-12-22: First QQP run: no threshold meets the target

- **Result:** `bench/results/tune-20261222T054047Z`, commit `732d87b`, MiniLM, 202,158 tuning and 202,118 held-out pairs, 415 unreadable pairs.

  | Threshold | Tuning: false hits / hits | Upper bound | Held-out: false hits / hits | Upper bound |
  |---|---|---|---|---|
  | 0.90 | 8,185 / 39,751 | 21.0% | 8,601 / 40,554 | 21.6% |
  | 0.95 | 2,263 / 17,641 | 13.3% | 2,567 / 18,225 | 14.6% |
  | 0.99 | 216 / 3,138 | 7.8% | 246 / 3,239 | 8.6% |
  | 0.999 (near-miss floor) | 8 / 132 | 11.6% | 23 / 168 | 19.8% |

- **What this means:** On QQP labels, MiniLM can't reach a 5% false-hit rate at any threshold. That answers design question 1, and it holds although MiniLM was trained on QQP, which should have flattered it. Per the hard rules, the target is not loosened and no threshold ships.
- **Open for Jude:** what to do next. Every option is new scope or new data, so none was started.

## 2026-12-23: Hand-checked sample: QQP overstates false hits at the top, but the sample can't verify a threshold

- **Result:** Jude labeled all 100 pairs blind. Two checks support that: the labels file is in the tool's presentation order, and no single score cutoff explains more than 79 of the 100 judgments.

  | Score band | QQP "not duplicate" judged acceptable | QQP "duplicate" judged acceptable |
  |---|---|---|
  | 0.99-1.00 | 9 of 15 (95% interval 32-84%) | 10 of 10 (69-100%) |
  | 0.98-0.99 | 8 of 15 (27-79%) | 10 of 10 (69-100%) |
  | 0.95-0.98 | 5 of 10 | 5 of 10 |
  | 0.90-0.95 | 0 of 5 | 2 of 5 |
  | 0.80-0.90 | 0 of 5 | 1 of 5 |
  | below 0.80 | 0 of 5 | 0 of 5 |

- **What this means:**
  - Most of the false-hit floor near the top is label noise: more than half of QQP's top-scoring "not duplicate" pairs would have been acceptable hits.
  - Weighting each cell by its band's tuning-set counts, the corrected false-hit rate at 0.99 and above is about 2.8%, against 6.9% on QQP labels. That is a point estimate only. The duplicate side's interval (0 errors in 10, upper bound 31%) is too wide to verify anything.
  - Lower down, QQP's "duplicate" often isn't an acceptable answer. That matters for any threshold below 0.95.
  - None of this changes the near-miss floor of 0.999, which doesn't depend on QQP labels. At 0.999, 0.07% of tuning pairs hit.
- **Not done:** tuning on corrected labels. That would change the method and need much more labeling (368 checked pairs with no errors to bound one cell at 1%). It goes to Jude as an option, not into the code.

## 2026-12-23: v1 ships without a semantic threshold

- **Decision:** v1 ships the exact-match cache and coalescing. The semantic cache and `kura tune` ship as tooling, but semantic mode stays off by default and no threshold is committed. The near-miss regression test is meant to run "at the shipped threshold", and there isn't one, so it waits until a threshold exists.
- **Why:**
  - With MiniLM, no threshold meets the correctness target on QQP labels (lowest upper bound 7.8%).
  - The hand-checked sample shows QQP overstates false hits near the top, but it is too small to verify any threshold.
  - Above all, the near-miss rule needs a threshold of 0.999 whatever the labels say. At 0.999, 0.07% of tuning pairs hit, so a verified semantic cache would add almost nothing over exact matching.
  - Per the hard rules, neither the target nor the near-miss rule is loosened.
- **For the write-up:**
  - Design question 1: no threshold meets the target.
  - Design question 4: semantic caching doesn't justify its overhead under these rules.
  - Design question 3: negation and swapped comparisons (up to 0.999) set the floor, and QQP's label noise sets the 6-9% false-hit floor near the top.
  - All three are acceptable outcomes under the design.
- **Alternatives (later-stage proposals, not v1):**
  - Correcting labels at scale. Verifying one cell at 1% takes 368 checked pairs with no errors.
  - A check that blocks hits when numbers or negation differ.
  - A second-stage model to confirm matches.
  - A different embedding model. bge-small already missed the overhead budget.
- **Still in v1:** the workload generator and the benchmarks, which measure the exact cache against no cache, and the semantic cache's overhead as resource use.

## 2026-12-30: How workloads are generated

- **Decision:**
  - A stream draws from a catalog of 10,000 intents. Each intent is one QQP duplicate pair: a usual wording and one paraphrase.
  - Each connected component of QQP prompts gives at most one intent.
  - Popularity is Zipf with exponent 0.6 (low), 0.9 (medium) or 1.2 (high). All levels share the catalog and seed, so only the skew differs.
  - 30% of requests use the paraphrase. Each stream has 10,000 requests.
  - The streams contain question text, so they stay in `data/`. The repo gets aggregate numbers and a sha256 of each stream.
- **Alternatives:**
  - Several paraphrases per intent, by following chains of duplicates. A duplicate of a duplicate isn't labeled as a duplicate, so the ground truth would be a guess. 81% of the usable components offer only one paraphrase anyway.
  - Setting the repeat share directly. Simpler to read, but the design asks for skewed popularity, and skew also decides what LRU eviction keeps.
  - Synthetic prompts. They have no labeled paraphrases.
- **Why:** Every repeat has a known label, and each stream's ceilings are known before a cache sees it: the exact-repeat share bounds exact matching, and the intent-repeat share bounds a perfect semantic cache.
- **Limits, for the write-up:**
  - The exponents and the 30% are assumptions, not measured traffic. They were set before any cache ran on the streams.
  - "Low" still repeats 36.6% of prompts exactly, so these streams don't cover traffic that rarely repeats.
  - Unlinked intents can still mean the same thing, because QQP labels only the pairs it contains.

## 2026-12-30: How the replay benchmark works

- **Decision:**
  - Each stream is sent straight to the fake backend, through the gateway without a cache, and through the gateway with the Redis exact cache.
  - Every arm starts new processes and has its own namespace, so it starts cold.
  - The run fails if the cache serves more requests than the stream repeats.
  - Raw results name QQP pair IDs, never question text.
- **Alternatives:** Flushing Redis between arms, which would delete whatever else is in it. A semantic arm, which would need a threshold, and v1 has none.
- **Why:** A leftover entry would look like a better hit rate. The stream's repeat share is known in advance, so impossible results can be caught.

## 2026-12-30: One HTTP client per load generator worker

- **Decision:** Each benchmark worker has its own httpx client. The shared benchmark code moved to `src/kura/testing/harness.py`, so it can be tested.
- **Alternative:** One shared client, as before.
- **Why:** httpx's pool scans every connection on every request. With 64 connections the shared client managed 105 requests/s against 911, so the benchmark was measuring itself.
- **Effect on the budget setup (16 concurrent, Mac):** none visible. p95 overhead was 13.8 and 11.8 ms with the shared client, and 14.0 and 14.1 ms with one each.

## 2026-12-30: Stop running out of ports at 64 concurrent

- **What happened:** In the first replay run, 1,189 of 10,000 requests failed at 64 concurrent with the exact cache on. The backend client kept 20 idle connections (httpx's default) and opened a new one for most requests above that. Every timed-out Redis lookup also dropped its connection. Each closed connection holds a port for about 30 s, and the machine ran out. Opening them also blocked the event loop for about 0.7 ms each, which caused more timeouts.
- **Decision:**
  - The backend uses 8 httpx clients with 16 connections each, all kept open, and sends each call to the least busy one. Past 128 calls, requests wait.
  - A Redis command whose caller gave up runs to its end in the background, so its connection goes back to the pool clean. At most 256 commands wait or run at once; past that, lookups fail open immediately.
  - A Redis connection may take 1 s to connect or reply before it is dropped. The 10 ms limit on a lookup is unchanged.
- **Alternatives:**
  - One httpx client with 100 idle connections. Its pool checks every connection on every request, and it fell to about 125 requests/s.
  - Round-robin over the clients. LLM calls vary a lot in length, so one client could fill up while others sit idle.
  - aiohttp, a new dependency.
  - Raising the 10 ms limit. That would hide the problem and slow down requests when Redis is really down.
  - 16 Redis connections instead of 64. No benefit in the comparison, so it stays at 64.
- **Result:** No failures at 64, and about 360 ports held after a run instead of 14,450. The budget setup at 16 (Mac, three alternating pairs) has a pooled p95 of 13.6 ms, against 17.3 ms before.
- **Tradeoff:** At 64 with a 50 ms backend, the medium and high streams are served less from the cache than before the fix (30% against 54%, 61% against 76%). Likely reason: slow backend connections used to hold the gateway back, and now it reaches its CPU limit, where lookups time out.
- **Tests:** They count connections, because running out of ports takes about 10,000 requests. The old code opened 1,848 Redis connections for 1,500 requests.

## 2026-12-31: Docker packaging

- **Decision:**
  - `docker compose up` runs the gateway, Redis and a fake model server. A real model is two environment variables away.
  - The fake model runs in its own container, from the same image as the gateway.
  - The gateway runs as a non-root user, with one uvicorn process.
  - It starts without waiting for Redis to be healthy.
  - The embedding model isn't in the image. Semantic mode downloads it on first use into a volume.
  - `make smoke` checks the whole stack and stays out of `make check`.
- **Alternatives:**
  - Ollama in the stack. Its image alone is about 3.5 GB compressed, plus a model.
  - `KURA_BACKEND=fake` inside the gateway. That backend keeps every request it has seen, which suits tests but grows without bound in a service. It also skips the real HTTP client.
  - Several uvicorn workers. Each would have its own coalescing and semantic index, so identical requests could reach the backend more than once.
  - Baking the model into the image: 88 MB for a mode that is off by default.
- **Why:** A fresh clone should answer a request with one command, and waiting for Redis would contradict failing open.
- **Tradeoffs:** The default answers are fake, which the README says. The first semantic start needs internet access.

## 2026-12-31: Turn off onnxruntime telemetry

- **Decision:** Set `ORT_DISABLE_TELEMETRY=1` in the Dockerfile, and in `src/kura/embedding.py` before onnxruntime is imported. A value that is already set wins.
- **Alternative:** `onnxruntime.disable_telemetry_events()`. It can only be called after the import, when a first event may already have been sent.
- **Why:** onnxruntime's official builds send usage events to Microsoft by default (see `Privacy.md` in the package). The gateway loads onnxruntime at startup even when semantic mode is off. A gateway that handles other people's prompts shouldn't report anywhere without being asked.
- **Tests:** With reporting on, the import creates a device ID file and an event database in the home folder. One test checks that importing Kura creates neither. Another checks that only `embedding.py` imports onnxruntime.

## 2026-12-31: Flaky connection limit test

- **What happened:** The test for more than 128 backend calls opened 200 connections to the gateway in the same instant. macOS refuses connections once 128 wait to be accepted, so the test's own client failed in about half the runs. A server with no Kura code does the same.
- **Fix:** The 200 requests arrive over 60 ms, and a slower backend keeps them in progress together. The test now requires exactly 128 backend connections, which proves the limit was reached. Before, it only checked that there weren't more.
- **Limit, for the write-up:** A burst of more than 128 new connections in one instant can be refused by macOS before it reaches the gateway.

## 2027-01-01: Overhead in Docker Compose, and pooling runs

- **Decision:**
  - `bench/overhead.py --compose` starts the shipped stack as its own Compose project and reads overhead from the gateway's log. The client stays outside the containers.
  - One extra Compose file publishes the fake model's port, for the direct comparison.
  - `bench/pool.py` computes the p95 over all requests of several runs. It refuses runs whose metadata differs, except in fields listed as irrelevant.
- **Alternatives:**
  - The client in a container. It would compete with the gateway for Docker's CPU share.
  - Publishing the fake model's port in `compose.yaml`. Users don't need it.
  - Averaging each run's p95. An average of percentiles isn't a percentile of anything.
  - Listing the fields that must match. A field added later would then be ignored silently.
- **Check:** Pooling the December 20 runs gives the published 38.5 ms (bge-small) and 28.8 ms (MiniLM).
- **Limit:** With Compose on macOS or Windows, client requests cross into Docker's VM. That affects the client-side cross-check, not `overhead_ms`, which the gateway times itself.
