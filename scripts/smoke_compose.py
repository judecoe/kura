"""Build the Docker image and check that the whole Compose stack works.

Usage: make smoke   (or: uv run python scripts/smoke_compose.py)

Runs as its own Compose project on free ports, so it leaves a running stack and the
Redis used by the tests alone. Exits 1 at the first check that fails.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

from kura.testing.harness import MODEL, free_port, wait_healthy

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "kura-smoke"
ATTEMPTS = 20


class Stack:
    """The Compose project under test."""

    def __init__(self) -> None:
        self.port = free_port()
        # Ignore the caller's KURA_* settings: this checks what a fresh clone does.
        self._env = {k: v for k, v in os.environ.items() if not k.startswith("KURA_")}
        self._env |= {"KURA_PORT": str(self.port), "KURA_REDIS_PORT": str(free_port())}

    def compose(self, *args: str, capture: bool = False) -> str:
        # os.devnull as the env file, so a local .env isn't read either.
        cmd = ["docker", "compose", "--env-file", os.devnull, "-p", PROJECT, *args]
        done = subprocess.run(  # noqa: S603 - fixed commands
            cmd, cwd=ROOT, env=self._env, check=True, text=True, capture_output=capture
        )
        return done.stdout if capture else ""

    def ask(self, prompt: str) -> tuple[int, str | None]:
        """Send one cacheable request. Returns the status and the cache outcome."""
        response = httpx.post(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json={
                "model": MODEL,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        return response.status_code, response.headers.get("x-kura-cache")

    def ask_until_hit(self, prompt: str) -> bool:
        """Retry for a moment: the cache write runs after the response, and a lookup
        over its 10 ms limit counts as a miss."""
        for _ in range(ATTEMPTS):
            if self.ask(prompt) == (200, "exact_hit"):
                return True
            time.sleep(0.1)
        return False


def check(name: str, ok: bool, detail: object = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{f'  ({detail})' if not ok else ''}", flush=True)
    if not ok:
        raise SystemExit(1)


def run_checks(stack: Stack) -> None:
    prompt = f"smoke {uuid.uuid4().hex}"

    first = stack.ask(prompt)
    check("a new prompt is a miss", first == (200, "miss"), first)
    check("the same prompt then hits", stack.ask_until_hit(prompt))

    uid = stack.compose("exec", "-T", "gateway", "id", "-u", capture=True).strip()
    check("the gateway isn't root", uid != "0", f"uid {uid}")

    # With no backend, only Redis can answer. So a hit here has to be the old entry,
    # not one that a retry just wrote.
    stack.compose("stop", "fake-upstream")
    stack.compose("restart", "--no-deps", "gateway")
    wait_healthy(stack.port)
    check("the hit survives a gateway restart", stack.ask_until_hit(prompt))

    stack.compose("start", "fake-upstream")
    stack.compose("up", "-d", "--wait", "--no-recreate", "fake-upstream")
    stack.compose("stop", "redis")
    answers = [stack.ask(f"{prompt} without redis {i}") for i in range(ATTEMPTS)]
    check("requests succeed without Redis", set(answers) == {(200, "miss")}, answers)

    stack.compose("stop", "gateway")
    container = stack.compose("ps", "-a", "-q", "gateway", capture=True).strip()
    code = subprocess.run(  # noqa: S603 - fixed command
        ["docker", "inspect", "--format", "{{.State.ExitCode}}", container],  # noqa: S607
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    check("the gateway shuts down cleanly", code == "0", f"exit code {code}")


def main() -> int:
    stack = Stack()
    try:
        stack.compose("up", "--build", "-d", "--wait")
        run_checks(stack)
    except BaseException:
        stack.compose("logs", "--tail", "30")
        raise
    finally:
        stack.compose("down", "--volumes")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
