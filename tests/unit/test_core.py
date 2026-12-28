"""Unit tests for ASCLEPIA Phase 0 core infrastructure."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config.loader import load_config
from core.exceptions.errors import ConfigurationError, EngineNotFoundError, RegistryError
from core.ingestion import run_sample_ingestion
from core.interfaces import BaseBiologicalEngine, EngineRegistry
from core.monitoring.tracker import ExperimentTracker
from core.provenance.tracker import ProvenanceTracker, stable_hash
from core.registry.dataset_registry import DatasetMetadata, DatasetRegistry
from core.registry.model_registry import ModelCard, ModelRegistry
from core.schemas.contracts import BiologicalScale, EngineInput, EngineOutput, GenomicVariant

ROOT = Path(__file__).resolve().parents[2]


class DummyEngine(BaseBiologicalEngine):
    name = "dummy_engine"
    version = "0.1.0"
    scale = BiologicalScale.GENOME
    supported_tasks = ("echo",)

    def run(self, request: EngineInput) -> EngineOutput:
        return EngineOutput(
            engine_name=self.name,
            engine_version=self.version,
            scale=self.scale,
            task=request.task,
            results={"echo": request.payload},
            provenance=self.make_provenance(request),
        )


def test_load_default_config():
    cfg = load_config("configs/default.yaml", base_dir=ROOT)
    assert cfg.project.name == "ASCLEPIA"
    assert "protein" in cfg.engine_configs
    assert "genome" in cfg.engine_configs
    assert "integration" in cfg.engine_configs


def test_missing_config_raises():
    with pytest.raises(ConfigurationError):
        load_config("configs/does_not_exist.yaml", base_dir=ROOT)


def test_engine_registry_and_contract():
    reg = EngineRegistry()
    eng = DummyEngine()
    reg.register(eng)
    fetched = reg.get("dummy_engine")
    out = fetched.run(EngineInput(task="echo", payload={"gene": "TP53"}, seed=7))
    assert out.results["echo"] == {"gene": "TP53"}
    assert out.provenance.seed == 7
    assert out.in_silico_only is True
    assert out.experimentally_validated is False
    with pytest.raises(EngineNotFoundError):
        reg.get("missing_engine")


def test_genomic_variant_canonical_id():
    v = GenomicVariant(chrom="17", pos=7675088, ref="c", alt="t", gene="TP53")
    assert v.canonical_id == "chr17:7675088:C>T"


def test_dataset_and_model_registry(tmp_path: Path):
    data_file = tmp_path / "sample.csv"
    data_file.write_text("id,val\n1,2\n", encoding="utf-8")

    dreg = DatasetRegistry(tmp_path / "datasets.json")
    meta = dreg.register(
        DatasetMetadata(
            dataset_id="ds1",
            name="Test DS",
            version="1.0",
            source="unit_test",
            license="Apache-2.0",
            scale="genome",
            format="csv",
            path=str(data_file),
            is_synthetic_or_fixture=True,
        )
    )
    assert meta.checksum_sha256 is not None
    assert dreg.verify_checksum("ds1") is True
    with pytest.raises(RegistryError):
        dreg.get("unknown")

    mreg = ModelRegistry(tmp_path / "models.json")
    mreg.register(
        ModelCard(
            model_id="m1",
            name="Test Model",
            version="0.1",
            engine="protein_engine",
            category="task_specific",
            architecture="GraphSAGE",
            metrics={"roc_auc": 0.85},
        )
    )
    assert mreg.get("m1").metrics["roc_auc"] == 0.85


def test_provenance_lineage_and_experiment_tracker(tmp_path: Path):
    pt = ProvenanceTracker(tmp_path / "prov.json")
    r1 = pt.record(
        step_name="step1",
        engine_name="genome_engine",
        engine_version="0.1.0",
        input_data={"a": 1},
    )
    r2 = pt.record(
        step_name="step2",
        engine_name="protein_engine",
        engine_version="0.1.0",
        input_data={"b": 2},
        parent_run_ids=[r1.run_id],
    )
    lineage = pt.lineage(r2.run_id)
    assert [r.run_id for r in lineage] == [r1.run_id, r2.run_id]
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})

    tracker = ExperimentTracker(tmp_path / "exp")
    run = tracker.start_run("unit_exp", "run_1", params={"lr": 0.01})
    tracker.log_metrics(run.run_id, {"auc": 0.9})
    tracker.finish_run(run.run_id)
    assert tracker.list_runs("unit_exp")[0].metrics["auc"] == 0.9


def test_sample_ingestion(tmp_path: Path):
    cfg = load_config(
        "configs/default.yaml",
        base_dir=ROOT,
        overrides={
            "paths": {
                "data_dir": str(tmp_path),
                "registry_dir": str(tmp_path / "registry"),
                "external_dir": str(tmp_path / "external"),
            }
        },
    )
    res = run_sample_ingestion(cfg)
    assert res["records"] == 2
