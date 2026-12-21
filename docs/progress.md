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

- **State:** 273 tests pass (`make check`) on the `week-2` branch. Every step is one commit. Tests need `make redis` first.
- **Dev machine:** Windows PC (Ryzen 5 5600X, 6 cores/12 threads, 16 GB) since December 20, 2026. Week 1 baselines were measured on a Mac, so they aren't comparable. Benchmark metadata now records the CPU model.
- **Schedule:** School starts January 11, 2027. Publishing v1 with its write-up comes before any v1.5 feature.
- **Overhead budget: met, narrowly.** Pooled p95 is 28.8 ms at 16 concurrent with MiniLM, against 30 ms, and the index was nearly empty. Rerun after steps 3 and 4, and with a full index.
- **MiniLM was trained on QQP.** False-hit rates measured on QQP may look too good. This has to be in the write-up's limitations.
- **Negation is the hard case.** "Should I use a mutex here?" and "Should I not use a mutex here?" score 0.99 with MiniLM, above a real paraphrase at 0.83. The correctness target may leave few semantic hits.
- **Not yet implemented, though agreed in the plan:**
  - LRU eviction when the semantic index is full (step 4). Capacity is already global; new entries are skipped when it is reached.
  - Component-level QQP split (week 3).
- **Models:** the first test run downloads both embedding models (about 150 MB).
- **Benchmarks:** commit before running so `meta.json` records a clean commit. Raw output is gzipped in `bench/results/`.
