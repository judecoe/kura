# Progress

Update at the end of every session. Check items off only when tests pass.

## Open decisions

The week 1 decisions were closed on December 20, 2026; see [decisions.md](decisions.md).

- [ ] Add `sniffio`, or another fix for the repeated failed import in httpcore. Overhead p95 at 16 concurrent is 12.0 ms without it and 4.0 ms with it ([run note](../bench/results/overhead-20261221T012348Z/NOTE.md)). **Waiting on Jude, since it is a new dependency.**
- [ ] Test call to Gemini 2.5 Flash-Lite to confirm it accepts temperature 0. Needs an API key. Blocks the final runs only.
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

- **State:** 227 tests pass (`make check`) on the `week-2` branch. Every step is one commit. Tests need `make redis` first.
- **Dev machine:** Windows PC (Ryzen 5 5600X, 6 cores/12 threads, 16 GB) since December 20, 2026. Week 1 baselines were measured on a Mac, so they aren't comparable. Benchmark metadata now records the CPU model.
- **Schedule:** School starts January 11, 2027. Publishing v1 with its write-up comes before any v1.5 feature.
- **Semantic lookups need their own time limit.** The 10 ms cache limit is shorter than one bge-small embedding under load (p95 about 20 ms).
- **bge-small's training data may include QQP.** Its model card doesn't say. Mention it in the write-up's limitations.
- **fastembed doesn't load on this PC** (Windows Application Control blocks its mmh3 DLL), so `bench/embedding.py` can't run its ONNX arm here. Step 2 moves it to onnxruntime.
- **Not yet implemented, though agreed in the plan:**
  - Global capacity across namespaces plus a namespace cap (semantic index, week 2).
  - No write-back of semantic hits (week 2).
  - Component-level QQP split (week 3).
- **Dependency groups:**
  - `make install` syncs only the dev group.
  - The embedding runtimes need `uv sync --group embed-bench`.
  - `make check` passes with or without that group.
- **Benchmarks:** commit before running so `meta.json` records a clean commit. Raw output is gzipped in `bench/results/`.
