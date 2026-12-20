"""Structured logging and the audit trail.

* Operational logs: JSON lines on stderr (stdout is reserved for the MCP stdio transport).
* Audit log: one JSON line per tool call, denial, timeout and rate-limit event, with the
  caller's identity, so every AI access to data can be reconstructed later.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_audit_lock = threading.Lock()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            entry[key] = value
        return json.dumps(entry, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


class AuditLog:
    """Append-only JSON-lines audit trail. Thread-safe; never raises into the caller."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._log = logging.getLogger("portfolio_mcp.audit")

    def write(
        self,
        event: str,
        args: dict[str, Any] | None = None,
        status: str = "ok",
        *,
        principal: str | None = None,
        rows: int | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
        request_id: str | None = None,
    ) -> None:
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "request_id": request_id or uuid.uuid4().hex[:16],
            "event": event,
            "principal": principal,
            "args": args or {},
            "status": status,
            "rows": rows,
            "error": error,
            "duration_ms": None if duration_ms is None else round(duration_ms, 1),
        }
        try:
            with _audit_lock, self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except OSError:
            # An audit failure must be visible, but must not crash the request.
            self._log.exception("audit write failed")


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.ms = (time.perf_counter() - self.start) * 1000
