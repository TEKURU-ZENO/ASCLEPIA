"""Pytest global environment defaults for clean offline execution."""

from __future__ import annotations

import os

# Prevent transformers background auto-conversion threads from attempting network calls during tests.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
