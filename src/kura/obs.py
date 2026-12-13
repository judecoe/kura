"""Structured logging: one JSON object per line.

Events are passed as `extra={"kura": {...}}` and merged into the top level, so
every request log line can be parsed with a plain json.loads.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, TextIO

EVENT_ATTR = "kura"


class JsonFormatter(logging.Formatter):
    """Format records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": record.created,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        event = getattr(record, EVENT_ATTR, None)
        if isinstance(event, dict):
            payload.update(event)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Send the `kura` logger tree to `stream` (default stderr) as JSON lines."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("kura")
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
