# Progress

Update at the end of every session. Check items off only when tests pass.

## Open decisions

The week 1 decisions were closed on December 20, 2026; see [decisions.md](decisions.md).

- [ ] Test call to Gemini 2.5 Flash-Lite to confirm it accepts temperature 0. Needs an API key. Blocks the final runs only.
- [ ] Should prompts that differ only in case, accents or spacing be allowed to hit? The model scores them 1.0, so no threshold can separate them. **No longer urgent:** v1 ships no semantic threshold, so nothing hits semantically. Revisit if the semantic cache comes back.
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

- [x] `kura tune` (first QQP run: **no threshold meets the target**; see Notes)
- [x] Decided what follows from the QQP result: v1 ships without a semantic threshold (December 23, 2026; see decisions.md)
- [x] Hand-checked sample (100 pairs, labeled blind by Jude on December 23, 2026; `docs/hand_check_labels.jsonl`, report in `docs/hand_check_report.json`). Result in Notes.
- [x] Workload generator (`src/kura/workload.py`; repetition of each stream in [workload_stats.json](workload_stats.json))

## Week 4

- [x] Workload replay benchmark (`bench/replay.py`; first Mac results in Notes)
- [ ] **Fix the gateway at 64 concurrent: requests fail** (see Notes; needs Jude's decision)
- [ ] Final latency and load benchmarks, after that fix
- [ ] Dockerfile and the gateway service in `compose.yaml`
- [ ] Draft write-up

## January (v1.5)

- [ ] Streaming with caching
- [ ] Reliability features (timeouts, 429 and 5xx handling, retries with backoff, circuit breaker)
- [ ] Prometheus metrics
- [ ] Automated grader validated against human labels
- [ ] Publish repo and write-up

## Notes

- **v1 decision (December 23, 2026):** v1 ships the exact cache and coalescing. The semantic cache and `kura tune` ship as tooling, with semantic mode off by default (`KURA_CACHE_MODE=exact`), because no threshold was verified. The write-up answers design questions 1 and 4 with "no" and explains why. Ways to change that are later-stage proposals.
- **State:** 412 tests pass (`make check`) on branch `replay-benchmark`. Every step is one commit. Tests need `make redis` first.
- **Dev machines:** The Windows PC (Ryzen 5 5600X, 6 cores/12 threads, 16 GB) is where the budget is judged. Development also happens on a Mac (M1 Pro, macOS 14.6.1 for the December 13 runs, 27.3.1 by December 30). Results from the two aren't comparable. Benchmark metadata now records the CPU model.
- **Schedule:** School starts January 11, 2027. Publishing v1 with its write-up comes before any v1.5 feature.
- **Overhead budget: met, narrowly.** Pooled p95 is 28.8 ms at 16 concurrent with MiniLM, against 30 ms, and the index was nearly empty. It hasn't been rerun on the PC since coalescing and eviction were added.
- **Full index on the Mac (informational, not the budget):** pooled p95 is 12.6 ms with a full index and 11.1 ms with an empty one, three runs each at 16 concurrent. No semantic lookup timed out while measuring.
- **QQP tune result (`bench/results/tune-20261222T054047Z`): target not met.** No threshold from 0.500 to 1.000 meets it on the tuning half. The lowest upper bound anywhere is 7.8% (0.987: 284 false hits in 4,086). The false-hit rate stays at 6-9% even at 0.995 and above. The near-miss rule would need 0.999, where held-out has 23 false hits in 168 (upper bound 19.8%). No `kura.env` was written, so the semantic cache has no shipped threshold.
- **Why it bottoms out:** of the 31 tuning pairs labeled non-duplicate that score at least 0.999, several differ only in spacing before a question mark or in capitalization. Others are context-dependent questions (ones that refer to a program or picture the text doesn't include), which really can't share an answer. So part of the floor is QQP label noise and part is real. The hand-checked sample is what measures this.
- **Hand-checked sample result:** At 0.98 and above, Jude judged 17 of the 30 pairs QQP calls "not duplicate" acceptable (9 of 15 at 0.99-1.00, 8 of 15 at 0.98-0.99), and all 20 QQP duplicates acceptable. So QQP overstates false hits near the top. At 0.99 and above the corrected point estimate is about 2.8% instead of 6.9%. But with only 10 duplicates checked per band, the interval on QQP's duplicate labels runs up to 31%, so the sample can't verify any threshold. Showing a 1% error rate on those labels would take 368 checked pairs with no errors. Lower down, QQP's "duplicate" is a poor stand-in for "acceptable": only 3 of 15 duplicates below 0.95 were judged acceptable.
- **Workload ceilings (not cache results):** requests repeating an earlier prompt exactly / repeating its intent in either wording: low 36.6% / 48.1%, medium 57.4% / 65.2%, high 81.1% / 84.6%. The gap (11.6, 7.8 and 3.6 points) is the most a perfect semantic cache could add. It depends on the assumed Zipf exponents and 30% paraphrase share.
- **Replay at 16 concurrent (`bench/results/replay-20261230T183620Z`, Mac, one run):** the exact cache served every repeat it could, to within one request in 10,000. Share served: 36.6% (low), 57.4% (medium), 81.1% (high). Throughput with the cache / without: 445 / 293, 642 / 291 and 1,135 / 295 requests/s. Exact hits took about 2-4 ms at p50. Latency and throughput gains depend on the fake 50 ms backend.
- **Open problem at 64 concurrent:** with the exact cache, 1,189 of 10,000 requests failed with a 502 on the low stream (1,367 in a repeat run). Two causes add up:
  - The backend client keeps 20 idle connections (httpx's default). Above that, most requests open a new one, and each closed connection holds a port for about 30 s. About 14,450 of macOS's 16,384 were held after the repeat run. When they run out, new backend connections fail.
  - Redis lookups pass the 10 ms limit under this load. Each timeout drops its connection, which uses up ports too and causes more timeouts.
  - The run without a cache had no failures, so Redis trouble does help fail requests here. That breaks the "cache failures never fail a request" rule at this load.
  - Tried, not kept: keeping 100 idle connections fell to about 125 requests/s. Eight smaller clients had no failures and p50 of 61 ms instead of 93 ms without a cache, but 6,067 Redis lookups still timed out.
- **`overhead_ms` misses connection costs:** time spent in the gateway's own HTTP client counts as backend time. At 16 concurrent the client-side cross-check shows no gap without the semantic cache, but at 64 it hid about 35 ms.
- **QQP text in git history:** the docs quoted a few QQP questions until December 30, 2026, and the repo is public. They are gone from the files but still in the history. Whether that matters depends on the license.
- **MiniLM was trained on QQP.** False-hit rates measured on QQP may look too good. This has to be in the write-up's limitations.
- **Negation is the hard case.** "Should I use a mutex here?" and "Should I not use a mutex here?" score 0.99 with MiniLM, above a real paraphrase at 0.83. The correctness target may leave few semantic hits.
- **Models:** the first test run downloads both embedding models (about 150 MB).
- **Benchmarks:** commit before running so `meta.json` records a clean commit. Raw output is gzipped in `bench/results/`.
