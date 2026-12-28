"""Core infrastructure package for ASCLEPIA."""

from core.config.loader import AsclepiaConfig, load_config
from core.exceptions.errors import (
    AsclepiaError,
    ConfigurationError,
    DataValidationError,
    EngineNotFoundError,
    InsufficientEvidenceError,
    ProvenanceError,
    RegistryError,
    UnsupportedTransitionError,
)
from core.interfaces import BaseBiologicalEngine, EngineRegistry
from core.logging.logger import get_logger
from core.monitoring.tracker import ExperimentTracker
from core.provenance.tracker import ProvenanceTracker
from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry
from core.registry.model_registry import ModelCard, ModelRegistry

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AsclepiaConfig",
    "load_config",
    "AsclepiaError",
    "ConfigurationError",
    "DataValidationError",
    "EngineNotFoundError",
    "InsufficientEvidenceError",
    "ProvenanceError",
    "RegistryError",
    "UnsupportedTransitionError",
    "BaseBiologicalEngine",
    "EngineRegistry",
    "get_logger",
    "ExperimentTracker",
    "ProvenanceTracker",
    "DatasetMetadata",
    "DatasetRegistry",
    "ModelCard",
    "ModelRegistry",
]
