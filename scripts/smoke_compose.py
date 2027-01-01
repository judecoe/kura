"""Build the Docker image and check that the whole Compose stack works.

Usage: make smoke   (or: uv run python scripts/smoke_compose.py)

Runs as its own Compose project on free ports, so it leaves a running stack and the
Redis used by the tests alone. Exits 1 at the first check that fails.
"""

from __future__ import annotations

import subprocess
import sys
import time
import uuid

import httpx

from kura.testing.compose import ComposeProject
from kura.testing.harness import MODEL, wait_healthy

PROJECT = "kura-smoke"
ATTEMPTS = 20


class Stack(ComposeProject):
    """The Compose project under test."""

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

    uid = stack.output("exec", "-T", "gateway", "id", "-u").strip()
    check("the gateway isn't root", uid != "0", f"uid {uid}")

    # With no backend, only Redis can answer. So a hit here has to be the old entry,
    # not one that a retry just wrote.
    stack.run("stop", "fake-upstream")
    stack.run("restart", "--no-deps", "gateway")
    wait_healthy(stack.port)
    check("the hit survives a gateway restart", stack.ask_until_hit(prompt))

    stack.run("start", "fake-upstream")
    stack.run("up", "-d", "--wait", "--no-recreate", "fake-upstream")
    stack.run("stop", "redis")
    answers = [stack.ask(f"{prompt} without redis {i}") for i in range(ATTEMPTS)]
    check("requests succeed without Redis", set(answers) == {(200, "miss")}, answers)

    stack.run("stop", "gateway")
    container = stack.output("ps", "-a", "-q", "gateway").strip()
    code = subprocess.run(  # noqa: S603 - fixed command
        ["docker", "inspect", "--format", "{{.State.ExitCode}}", container],  # noqa: S607
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    check("the gateway shuts down cleanly", code == "0", f"exit code {code}")


def main() -> int:
    stack = Stack(PROJECT)
    try:
        stack.run("up", "--build", "-d", "--wait")
        run_checks(stack)
    except BaseException:
        stack.run("logs", "--tail", "30")
        raise
    finally:
        stack.run("down", "--volumes")
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
