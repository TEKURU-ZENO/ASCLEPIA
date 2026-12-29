"""FastAPI REST router exposing all seven ASCLEPIA engines, KG, agents, and registries."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.services.platform import get_service
from core.exceptions.errors import AsclepiaError
from core.schemas.contracts import EngineInput

router = APIRouter(prefix="/api")


class EngineRequest(BaseModel):
    task: str = "analyze"
    payload: dict[str, Any] = Field(default_factory=dict)
    seed: int = 42
    use_cache: bool = True


class AgentQueryRequest(BaseModel):
    query: str = Field(min_length=3)
    seed: int = 42


def _exec(engine_name: str, body: EngineRequest, default_task: str) -> dict[str, Any]:
    svc = get_service()
    task = body.task or default_task
    ck = svc.cache_key(f"{engine_name}.{task}", {"payload": body.payload, "seed": body.seed})
    if body.use_cache:
        hit = svc.get_cached(ck)
        if hit is not None:
            return {**hit, "cached": True}
    try:
        eng = svc.registry.get(engine_name)
        out = eng.run(EngineInput(task=task, payload=body.payload, seed=body.seed)).model_dump()
        svc.set_cached(ck, out)
        return {**out, "cached": False}
    except AsclepiaError as exc:
        raise HTTPException(status_code=400, detail={"error": exc.message, "details": exc.details}) from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail={"error": f"Missing required payload field: {exc}"}) from exc


@router.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "service": "ASCLEPIA",
        "version": "1.0.0",
        "engines_loaded": len(svc.registry.names()),
        "kg_summary": svc.kg.summary(),
    }


@router.get("/engines")
def list_engines() -> dict[str, Any]:
    return {"engines": get_service().registry.list()}


@router.post("/genome/analyze")
def genome_analyze(body: EngineRequest) -> dict[str, Any]:
    return _exec("genome_engine", body, "annotate_variant")


@router.post("/protein/analyze")
def protein_analyze(body: EngineRequest) -> dict[str, Any]:
    return _exec("protein_engine", body, "analyze")


@router.post("/cellular/simulate")
def cellular_simulate(body: EngineRequest) -> dict[str, Any]:
    return _exec("cellular_engine", body, "simulate")


@router.post("/omics/integrate")
def omics_integrate(body: EngineRequest) -> dict[str, Any]:
    task = "integrate" if body.task == "analyze" else body.task
    return _exec("multiomics_engine", body.model_copy(update={"task": task}), "integrate")


@router.post("/tissue/analyze")
def tissue_analyze(body: EngineRequest) -> dict[str, Any]:
    return _exec("tissue_engine", body, "analyze")


@router.post("/design/evaluate")
def design_evaluate(body: EngineRequest) -> dict[str, Any]:
    task = "generate_candidates" if body.task == "analyze" else body.task
    return _exec("design_engine", body.model_copy(update={"task": task}), "generate_candidates")


@router.post("/simulation/run")
def simulation_run(body: EngineRequest) -> dict[str, Any]:
    task = "mutation_to_phenotype" if body.task == "analyze" else body.task
    return _exec("integration_engine", body.model_copy(update={"task": task}), "mutation_to_phenotype")


@router.post("/simulation/ogtt")
def simulation_ogtt(body: EngineRequest) -> dict[str, Any]:
    return _exec("integration_engine", body.model_copy(update={"task": "organism_ogtt"}), "organism_ogtt")


@router.post("/simulation/flagship/variant-to-cell")
def simulation_flagship_variant_to_cell(body: EngineRequest) -> dict[str, Any]:
    return _exec("integration_engine", body.model_copy(update={"task": "flagship_variant_to_cell"}), "flagship_variant_to_cell")


@router.post("/agents/query")
def agents_query(body: AgentQueryRequest) -> dict[str, Any]:
    svc = get_service()
    try:
        return svc.orchestrator.run_query(body.query, seed=body.seed)
    except AsclepiaError as exc:
        raise HTTPException(status_code=400, detail={"error": exc.message}) from exc


@router.get("/kg/summary")
def kg_summary() -> dict[str, Any]:
    return get_service().kg.summary()


@router.get("/kg/subgraph")
def kg_subgraph(center_id: str = "GENE:KRAS", depth: int = 1) -> dict[str, Any]:
    d = max(1, min(depth, 3))
    return get_service().kg.subgraph(center_id, depth=d)


@router.get("/kg/neighbors/{entity_id}")
def kg_neighbors(entity_id: str) -> dict[str, Any]:
    return {"entity_id": entity_id, "neighbors": get_service().kg.neighbors(entity_id)}


@router.get("/registry/datasets")
def list_datasets() -> dict[str, Any]:
    return {"datasets": [d.model_dump() for d in get_service().dataset_registry.list()]}


@router.get("/registry/models")
def list_models() -> dict[str, Any]:
    return {"models": [m.model_dump() for m in get_service().model_registry.list()]}


@router.get("/experiments")
def list_experiments() -> dict[str, Any]:
    return {"runs": [r.model_dump() for r in get_service().tracker.list_runs()]}


@router.post("/jobs/simulation")
def submit_simulation_job(body: EngineRequest) -> dict[str, Any]:
    svc = get_service()
    task = "mutation_to_phenotype" if body.task == "analyze" else body.task
    return svc.submit_job(
        "cross_scale_simulation",
        lambda: svc.integration_engine.run(EngineInput(task=task, payload=body.payload, seed=body.seed)).model_dump(),
    )


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = get_service().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"error": f"Job '{job_id}' not found."})
    return job


@router.get("/jobs")
def list_jobs(limit: int = 25) -> dict[str, Any]:
    return {"jobs": get_service().job_store.list_recent(limit=limit)}


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    ok = get_service().cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail={"error": f"Job '{job_id}' not cancellable or not found."})
    return {"job_id": job_id, "status": "cancelled"}


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str) -> dict[str, Any]:
    retried = get_service().retry_job(job_id)
    if retried is None:
        raise HTTPException(status_code=404, detail={"error": f"Job '{job_id}' cannot be retried (callable unavailable)."})
    return retried


@router.get("/kg/manifest")
def kg_manifest() -> dict[str, Any]:
    svc = get_service()
    return {"kg_mode": svc.kg_mode, **svc.kg.summary()}


@router.get("/kg/contradictions")
def kg_contradictions() -> dict[str, Any]:
    conflicts = get_service().kg.detect_contradictions()
    return {"n_contradictions": len(conflicts), "contradictions": conflicts[:50]}


@router.get("/v1/health")
def v1_health() -> dict[str, Any]:
    return health()
