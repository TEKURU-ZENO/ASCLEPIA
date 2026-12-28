"""Structured logging utilities with optional JSON output and run correlation IDs."""

from __future__ import annotations

import json
import logging
import os
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

_run_id_var: ContextVar[str | None] = ContextVar("asclepia_run_id", default=None)


def set_run_id(run_id: str | None) -> None:
    """Bind a correlation run_id to the current execution context."""
    _run_id_var.set(run_id)


def get_run_id() -> str | None:
    """Retrieve the active correlation run_id."""
    return _run_id_var.get()


class JsonFormatter(logging.Formatter):
    """Emit structured single-line JSON log records."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        run_id = get_run_id()
        if run_id:
            payload["run_id"] = run_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    """Emit human-readable console logs."""

    def format(self, record: logging.LogRecord) -> str:
        run_id = get_run_id()
        rid = f" [run={run_id}]" if run_id else ""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        base = f"{ts} | {record.levelname:<7} | {record.name}{rid} | {record.getMessage()}"
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def get_logger(name: str, level: str | None = None, fmt: str | None = None) -> logging.Logger:
    """Create or retrieve a configured ASCLEPIA logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        log_fmt = (fmt or os.getenv("ASCLEPIA_LOG_FORMAT", "text")).lower()
        handler.setFormatter(JsonFormatter() if log_fmt == "json" else TextFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    resolved_level = (level or os.getenv("ASCLEPIA_LOG_LEVEL", "INFO")).upper()
    logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    return logger
