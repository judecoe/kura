# One image for the gateway and the fake upstream; compose.yaml picks the command.
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

FROM python:3.13.18-slim-trixie AS build
COPY --from=uv /uv /usr/local/bin/uv
# Use the image's Python, and copy packages instead of linking to the build cache.
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
# Dependencies first: this slow layer is reused until the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.13.18-slim-trixie
# The cache directory must belong to kura before a volume is mounted on it.
RUN useradd --create-home --uid 10001 kura \
    && install -d -o kura -g kura /home/kura/.cache /home/kura/.cache/huggingface
COPY --from=build /app/.venv /app/.venv
# onnxruntime reports usage to Microsoft by default. This turns it off.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 ORT_DISABLE_TELEMETRY=1
USER kura
WORKDIR /home/kura
EXPOSE 8000
# One process on purpose: coalescing and the semantic index live in its memory.
# Exec form, so uvicorn gets SIGTERM and finishes the requests in progress.
CMD ["uvicorn", "kura.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
