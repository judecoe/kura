import os
import socket

import pytest
import redis


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only (the gateway runs on uvicorn/asyncio)."""
    return "asyncio"


@pytest.fixture(scope="session")
def redis_url() -> str:
    """URL of a real Redis. Fails rather than skips when it isn't running, so a
    passing suite always means the Redis tests ran."""
    url = os.environ.get("KURA_TEST_REDIS_URL", "redis://127.0.0.1:6379/0")
    client = redis.Redis.from_url(url, socket_connect_timeout=2)
    try:
        client.ping()
    except redis.RedisError as exc:
        pytest.fail(f"Redis isn't reachable at {url} ({exc!r}). Start it with `make redis`.")
    finally:
        client.close()
    return url


@pytest.fixture
def unused_tcp_port() -> int:
    """A local port with nothing listening on it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port
