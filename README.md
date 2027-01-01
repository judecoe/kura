# Kura

An LLM gateway with a semantic cache, and a tool for choosing a similarity threshold you can defend.

**Status:** In development. Results and the write-up will be added when v1 ships.

See [docs/design.md](docs/design.md) for the design.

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
