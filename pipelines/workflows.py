"""Reusable high-level ASCLEPIA biological pipelines wrapping deterministic engines."""

from __future__ import annotations

from typing import Any

from core.schemas.contracts import EngineInput, EngineOutput
from engines.cellular_engine import CellularSimulationEngine
from engines.design_engine import BiologicalDesignEngine
from engines.integration_engine import IntegrationEngine
from engines.multiomics_engine import MultiOmicsEngine
from engines.tissue_engine import SpatialTissueEngine


def run_mutation_pipeline(
    gene: str = "KRAS",
    *,
    cds_pos: int | None = None,
    ref: str | None = None,
    alt: str | None = None,
    include_multiomics: bool = False,
    include_tissue: bool = False,
    seed: int = 42,
) -> EngineOutput:
    eng = IntegrationEngine()
    payload: dict[str, Any] = {
        "gene": gene,
        "include_multiomics": include_multiomics,
        "include_tissue": include_tissue,
    }
    if cds_pos is not None:
        payload["cds_pos"] = cds_pos
    if ref is not None:
        payload["ref"] = ref
    if alt is not None:
        payload["alt"] = alt
    return eng.run(EngineInput(task="mutation_to_phenotype", payload=payload, seed=seed))


def run_drug_response_pipeline(drug: str = "trametinib", *, seed: int = 42) -> EngineOutput:
    return IntegrationEngine().run(EngineInput(task="drug_simulation", payload={"drug": drug}, seed=seed))


def run_multiomics_pipeline(**kwargs: Any) -> EngineOutput:
    seed = int(kwargs.pop("seed", 42))
    return MultiOmicsEngine().run(EngineInput(task="integrate", payload=kwargs, seed=seed))


def run_tissue_pipeline(**kwargs: Any) -> EngineOutput:
    seed = int(kwargs.pop("seed", 42))
    return SpatialTissueEngine().run(EngineInput(task="analyze", payload=kwargs, seed=seed))


def run_cellular_perturbation_pipeline(
    knockout_genes: list[str] | None = None,
    ras_constitutive_boost: float = 0.0,
    seed: int = 42,
) -> EngineOutput:
    return CellularSimulationEngine().run(
        EngineInput(
            task="simulate",
            payload={"knockout_genes": knockout_genes or [], "ras_constitutive_boost": ras_constitutive_boost},
            seed=seed,
        )
    )


def run_design_pipeline(seed_sequence: str, preserved_motif: str | None = None, seed: int = 42) -> EngineOutput:
    return BiologicalDesignEngine().run(
        EngineInput(
            task="generate_candidates",
            payload={"seed_sequence": seed_sequence, "preserved_motif": preserved_motif},
            seed=seed,
        )
    )
