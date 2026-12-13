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
