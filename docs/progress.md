# Progress

Update at the end of every session. Check items off only when tests pass.

## Open decisions

The week 1 decisions were closed on December 20, 2026; see [decisions.md](decisions.md).

- [ ] Test call to Gemini 2.5 Flash-Lite to confirm it accepts temperature 0. Needs an API key. Blocks the final runs only.
- [ ] Should prompts that differ only in case, accents or spacing be allowed to hit? The model scores them 1.0, so no threshold can separate them. They hit today. **Jude decides**, ideally before `kura tune`.
- [ ] Confirm QQP license. **Unresolved**: Quora's page refuses automated fetches. Jude to check in a browser before publishing any question text.

## Week 1

- [x] Repo layout and tooling; fill in Commands in CLAUDE.md
- [x] Inspect QQP ([qqp.md](qqp.md))
- [x] Adversarial near-miss pairs written (43 pairs, 6 categories; Jude to review)
- [x] API skeleton (OpenAI-compatible chat completions)
- [x] Boundary rules and namespace keys, with tests
- [ ] Backend abstraction (local and paid API), with tests. Protocol, FakeBackend and the OpenAI-compatible local backend are done; the paid API (Gemini 2.5 Flash-Lite) should be another instance of the local backend plus an API key.
- [x] Cache interface (get, put, invalidate), with a contract suite and an in-memory reference implementation
- [x] First baseline latency measurement ([baseline.md](baseline.md)), plus embedding latency

## Week 2 (check the cut line at the end of the week)

- [x] Exact-match cache (Redis) end to end
- [x] Semantic cache (FAISS) end to end
- [x] Request coalescing
- [x] Bounded index with LRU eviction and TTL
- [x] Fail-open behavior with fault-injection tests (Redis, embedder and FAISS broken through the full gateway)
- [ ] Rerun the overhead budget with a full index **on the Windows PC**, where it is judged: three runs of `uv run python bench/overhead.py --semantic --redis-url redis://127.0.0.1:6379/0 --levels 16 --fill-index`, pooled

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

- **State:** 302 tests pass (`make check`) on the `week-2-finish` branch. Every step is one commit. Tests need `make redis` first.
- **Dev machines:** The Windows PC (Ryzen 5 5600X, 6 cores/12 threads, 16 GB) is where the budget is judged. Development also happens on a Mac (M1 Pro, macOS 14.6.1). Results from the two aren't comparable. Benchmark metadata now records the CPU model.
- **Schedule:** School starts January 11, 2027. Publishing v1 with its write-up comes before any v1.5 feature.
- **Overhead budget: met, narrowly.** Pooled p95 is 28.8 ms at 16 concurrent with MiniLM, against 30 ms, and the index was nearly empty. It hasn't been rerun on the PC since coalescing and eviction were added.
- **Full index on the Mac (informational, not the budget):** pooled p95 is 12.6 ms with a full index and 11.1 ms with an empty one, three runs each at 16 concurrent. No semantic lookup timed out while measuring.
- **MiniLM was trained on QQP.** False-hit rates measured on QQP may look too good. This has to be in the write-up's limitations.
- **Negation is the hard case.** "Should I use a mutex here?" and "Should I not use a mutex here?" score 0.99 with MiniLM, above a real paraphrase at 0.83. The correctness target may leave few semantic hits.
- **Known gap:** If a FAISS or embedding call never returned, lookups would keep failing open, but the cancelled work queued behind it would pile up in memory. No such hang has been seen. The v1.5 circuit breaker is the natural place to fix it.
- **Not yet implemented, though agreed in the plan:** component-level QQP split (week 3).
- **Models:** the first test run downloads both embedding models (about 150 MB).
- **Benchmarks:** commit before running so `meta.json` records a clean commit. Raw output is gzipped in `bench/results/`.
