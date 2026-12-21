"""BoundedPool: thread work that can't pile up behind a stuck thread."""

import asyncio
import gc
import logging
import threading
from collections.abc import AsyncIterator

import pytest

from kura.threads import BoundedPool, PoolBusyError

pytestmark = pytest.mark.anyio


@pytest.fixture
async def stuck() -> AsyncIterator[tuple[BoundedPool, threading.Event]]:
    """A one-thread pool whose thread is blocked until the event is set."""
    pool, release = BoundedPool(1, name="test", max_backlog=4), threading.Event()
    blocker = asyncio.create_task(pool.run(release.wait))
    await asyncio.sleep(0.01)
    yield pool, release
    release.set()
    await blocker
    pool.shutdown()


async def test_runs_off_the_event_loop_and_returns_the_result() -> None:
    pool = BoundedPool(2, name="test")
    assert await pool.run(threading.get_ident) != threading.get_ident()
    assert pool.backlog == 0
    pool.shutdown()


async def test_errors_reach_the_caller() -> None:
    pool = BoundedPool(1, name="test")

    def fail() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await pool.run(fail)
    assert pool.backlog == 0
    pool.shutdown()


async def test_a_stuck_thread_never_grows_the_backlog(
    stuck: tuple[BoundedPool, threading.Event],
) -> None:
    pool, release = stuck
    ran: list[int] = []
    busy = 0

    def record() -> None:
        ran.append(1)

    for _ in range(1000):
        try:
            async with asyncio.timeout(0.001):
                await pool.run(record)
        except TimeoutError:
            pass
        except PoolBusyError:
            busy += 1
        assert pool.backlog <= 4
    assert busy >= 990  # refused at once, without waiting for the time limit
    release.set()
    await asyncio.sleep(0.05)
    assert ran == []  # the callers had given up, so the work was skipped
    assert pool.backlog == 0


async def test_takes_work_again_once_the_thread_is_free(
    stuck: tuple[BoundedPool, threading.Event],
) -> None:
    pool, release = stuck
    waiting = [asyncio.create_task(pool.run(lambda: 1)) for _ in range(3)]
    await asyncio.sleep(0)
    with pytest.raises(PoolBusyError):
        await pool.run(lambda: 1)
    release.set()
    assert await asyncio.gather(*waiting) == [1, 1, 1]
    assert await pool.run(lambda: 2) == 2


async def test_late_failure_after_the_caller_left_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool, started, release = BoundedPool(1, name="test"), threading.Event(), threading.Event()

    def fail_later() -> None:
        started.set()
        release.wait()
        raise RuntimeError("nobody is listening")

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.02):
            await pool.run(fail_later)
    assert started.is_set()
    release.set()
    await asyncio.sleep(0.05)
    gc.collect()
    with caplog.at_level(logging.ERROR, logger="asyncio"):
        await asyncio.sleep(0)
        gc.collect()
    assert "never retrieved" not in caplog.text
    assert pool.backlog == 0
    pool.shutdown()


def test_rejects_a_zero_backlog() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        BoundedPool(1, name="test", max_backlog=0)
