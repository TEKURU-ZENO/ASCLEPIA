"""Canonical runtime validation helpers for ASCLEPIA scientific contracts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from core.exceptions.errors import DataValidationError


def assert_finite_array(arr: np.ndarray, name: str = "array") -> None:
    if not np.all(np.isfinite(arr)):
        raise DataValidationError(f"Non-finite values (NaN/Inf) detected in {name}.")


def assert_disjoint_ids(train_ids: list[str] | set[str], test_ids: list[str] | set[str], label: str = "entity") -> None:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise DataValidationError(f"Leakage detected: {len(overlap)} overlapping {label} IDs across train/test.")


def assert_probability_bounds(scores: np.ndarray, name: str = "scores") -> None:
    if scores.size == 0:
        return
    if float(np.min(scores)) < -1e-6 or float(np.max(scores)) > 1.0 + 1e-6:
        raise DataValidationError(f"{name} out of [0, 1] probability range.")


def validate_manifest_entry(entry: dict[str, Any], required: tuple[str, ...]) -> list[str]:
    return [f"Missing required field '{k}'" for k in required if k not in entry or entry[k] is None]
