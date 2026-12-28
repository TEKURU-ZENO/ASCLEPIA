"""Structured exception hierarchy for ASCLEPIA."""

from __future__ import annotations

from typing import Any


class AsclepiaError(Exception):
    """Base exception for all ASCLEPIA errors."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigurationError(AsclepiaError):
    """Raised when configuration loading or validation fails."""


class DataValidationError(AsclepiaError):
    """Raised when biological input data fails quality or schema checks."""


class EngineNotFoundError(AsclepiaError):
    """Raised when a requested engine is not registered."""


class UnsupportedTransitionError(AsclepiaError):
    """Raised when a cross-scale biological mapping is scientifically unsupported."""


class InsufficientEvidenceError(AsclepiaError):
    """Raised when available evidence does not support downstream propagation."""


class ProvenanceError(AsclepiaError):
    """Raised when provenance recording or verification fails."""


class RegistryError(AsclepiaError):
    """Raised when dataset or model registration encounters a conflict or error."""
