# Progress

Update at the end of every session. Check items off only when tests pass.

## Open decisions (week 1)

- [ ] Embedding model (proposed: bge-small-en-v1.5; fallback all-MiniLM-L6-v2). **Data is in** ([baseline.md](baseline.md)): at 16 concurrent misses, embedding alone has p95 45 ms for bge-small and 25 ms for MiniLM (ONNX, 4 workers). Under the design's own fallback rule this points to MiniLM. Jude decides.
- [ ] Embedding runtime. Recommend ONNX (fastembed): identical similarities to torch, 2–4× faster, about 94 MB vs about 633 MB installed.
- [ ] Correctness target (proposed: 95% CI upper bound on held-out false-hit rate ≤ 5%). QQP inspection ([qqp.md](qqp.md)) finds no reason to change it. Recommend confirming as written.
- [ ] Overhead budget (proposed: p95 miss overhead ≤ 30 ms at 16 concurrent requests). Gateway skeleton is about 1 ms; embedding dominates. Confirm before week 2 benchmarks, and decide the measurement environment (host vs Docker).
- [ ] Paid API and model for final runs. **Blocks step 9 (paid backend).**
- [ ] Confirm QQP license. **Unresolved**: Quora's page refuses automated fetches. Jude to check in a browser before publishing any question text.

## Week 1

- [x] Repo layout and tooling; fill in Commands in CLAUDE.md
- [x] Inspect QQP ([qqp.md](qqp.md))
- [x] Adversarial near-miss pairs written (43 pairs, 6 categories; Jude to review)
- [x] API skeleton (OpenAI-compatible chat completions)
- [x] Boundary rules and namespace keys, with tests
- [ ] Backend abstraction (local and paid API), with tests. Protocol, FakeBackend and the OpenAI-compatible local backend are done; **paid API waits on its decision**.
- [x] Cache interface (get, put, invalidate), with a contract suite and an in-memory reference implementation
- [x] First baseline latency measurement ([baseline.md](baseline.md)), plus embedding latency

## Week 2 (check the cut line at the end of the week)

- [ ] Exact-match cache (Redis) end to end
- [ ] Semantic cache (FAISS) end to end
- [ ] Request coalescing
- [ ] Bounded index with LRU eviction and TTL
- [ ] Fail-open behavior with fault-injection tests (pipeline-level tests exist; Redis/embedding/FAISS faults come with those components)

## Week 3

- [ ] `kura tune`
- [ ] Hand-checked sample (~100 pairs)
- [ ] Workload generator

## Week 4

- [ ] Latency and load benchmarks
- [ ] Draft write-up

## January (v1.5)

- [ ] Streaming with caching
- [ ] Reliability features (timeouts, 429 and 5xx handling, retries with backoff, circuit breaker)
- [ ] Prometheus metrics
- [ ] Automated grader validated against human labels
- [ ] Publish repo and write-up

## Notes

- **State:** 199 tests pass (`make check`). Every step is one commit.
- **The paid backend may be tiny.** If the chosen paid API is OpenAI-compatible, step 9 is `OpenAICompatibleBackend` plus an API key in config. If it isn't, it needs a translation layer and tests.
- **FAISS on this Mac:** the latest faiss-cpu arm64 wheel needs macOS 15, and this machine runs 14.6. Week 2 options: pin an older faiss-cpu with a macOS 14 wheel, or run FAISS tests only in Docker. Decide when adding it.
- **Not yet implemented, though agreed in the plan:**
  - Global capacity across namespaces plus a namespace cap (semantic index, week 2).
  - No write-back of semantic hits (week 2).
  - Redis `maxmemory` + `allkeys-lru` (Compose, week 2).
  - Component-level QQP split (week 3).
- **Dependency groups:**
  - `make install` syncs only the dev group.
  - The embedding runtimes need `uv sync --group embed-bench`.
  - `make check` passes with or without that group.
- **Benchmarks:** commit before running so `meta.json` records a clean commit. Raw output is gzipped in `bench/results/`.
