# Kura

An LLM gateway with a semantic cache, and a tool for choosing a similarity threshold you can defend.

**Status:** In development. Results and the write-up will be added when v1 ships.

- **Exact-match cache (on by default):** identical requests are answered from Redis. Identical requests that arrive at the same moment share one call to the model.
- **Semantic cache (off by default):** reuses an answer when a stored prompt is similar enough. No threshold met the 5% false-hit target on the data I tested, so Kura doesn't ship one.
- **`kura tune`:** tests similarity thresholds on labeled prompt pairs, and recommends one only if it holds up on pairs it hasn't seen.

If Redis, the embedding model or the index fails, requests still go to the model.

See [docs/design.md](docs/design.md) for the design and [docs/decisions.md](docs/decisions.md) for the reasoning behind it.

## Run it

You need Docker with Compose.

```sh
docker compose up --build
```

This starts the gateway on port 8000, Redis, and a **fake model server whose answers only repeat the prompt**. It needs no API key or model download. Send the same request twice:

```sh
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "fake-model", "temperature": 0, "messages": [{"role": "user", "content": "What is a mutex?"}]}'
```

The `x-kura-cache` header says `miss` the first time and `exact_hit` the second. Only single-turn requests with `temperature` set to 0 are cached.

### Use a real model

Point the gateway at any server with an OpenAI-compatible API. For Ollama running on your machine:

```sh
export KURA_LOCAL_BASE_URL=http://host.docker.internal:11434/v1
export KURA_MODELS='{"qwen2.5:7b": "ollama:qwen2.5:7b@sha256:<digest>"}'
docker compose up --build
```

`KURA_MODELS` maps each model name to an identity that goes into the cache key. Include the digest (`ollama list` shows a short one), so updating the model doesn't serve old answers. Models not listed still work, but aren't cached.

`KURA_PORT` and `KURA_REDIS_PORT` change the published ports. `compose.yaml` lists the other settings it passes on, and [src/kura/config.py](src/kura/config.py) explains them. The ports accept connections only from your own machine, because the gateway has no authentication.

## Tune a threshold on your own data

You need [uv](https://docs.astral.sh/uv/). The first run downloads the embedding model.

Label pairs of prompts by whether one answer would do for both, one JSON object per line:

```json
{"id": "1", "a": "How do I reset my password?", "b": "I forgot my password, what now?", "acceptable": true}
```

```sh
uv run kura tune --pairs pairs.jsonl
```

It picks the loosest threshold that meets the target on half of the pairs, then checks it once on the other half. The threshold must also be above the score of every pair in [near_miss.jsonl](tests/adversarial/near_miss.jsonl), which must never share an answer. `--near-miss` swaps in your own list. Expect to need many thousands of pairs: small datasets mostly can't prove a 5% target.

If a threshold passes, the run writes its settings to `kura.env`. To use them, also set `KURA_CACHE_MODE=semantic`. If none passes, the command exits with status 1 and writes no settings.

## Development

```sh
make install   # dependencies
make redis     # the tests need a real Redis
make check     # lint, type check and tests
make smoke     # build the image and check the whole Docker stack
```
