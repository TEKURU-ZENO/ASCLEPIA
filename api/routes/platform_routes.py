"""ASCLEPIA v4.2.0 — Application Platform & Unified Research Workspace API Routes (/api/v1/*)."""

from __future__ import annotations

import json
import re
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from agents.critic import ScientificCriticAgent
from api.services.platform import get_service
from core.platform.store import AsclepiaPlatformStore

router = APIRouter(prefix="/api/v1")

_platform_store: AsclepiaPlatformStore | None = None


def get_platform_store() -> AsclepiaPlatformStore:
    global _platform_store
    if _platform_store is None:
        svc = get_service()
        exp_dir = svc.config.resolve_path(svc.config.paths.experiments_dir)
        _platform_store = AsclepiaPlatformStore(db_path=exp_dir / "platform.sqlite")
    return _platform_store


def _current_owner(authorization: str | None) -> str:
    """Resolve authenticated user_id from Bearer token, or default to 'local_researcher' for local dev."""
    if authorization and authorization.lower().startswith("bearer "):
        tok = authorization.split(" ", 1)[1].strip()
        user = get_platform_store().get_user_by_token(tok)
        if not user:
            raise HTTPException(status_code=401, detail={"error": "Invalid session token."})
        return str(user["user_id"])
    return "local_researcher"


class AuthRegisterBody(BaseModel):
    email: str
    password: str = Field(min_length=6)
    display_name: str = ""


class AuthLoginBody(BaseModel):
    email: str
    password: str


class ProjectBody(BaseModel):
    name: str = Field(min_length=2)
    description: str = ""
    tags: list[str] = Field(default_factory=list)


class ResearchPlanBody(BaseModel):
    question: str = Field(min_length=3)
    project_id: str | None = None


class ResearchExecuteBody(BaseModel):
    question: str = Field(min_length=3)
    project_id: str
    approved: bool = False
    workflow_type: str | None = None
    gene: str = "KRAS"
    cohort: str = "tcga_brca"
    seed: int = 42


def _build_plan(question: str) -> dict[str, Any]:
    ql = question.lower()
    m_gene = re.search(r"\b(KRAS|TP53|BRAF|EGFR|PIK3CA|PTEN|AKT1|MAP2K1)\b", question.upper())
    gene = m_gene.group(1) if m_gene else "KRAS"
    if any(k in ql for k in ("glucose", "insulin", "ogtt", "metabolic", "diabetes")):
        wf = "organism_ogtt"
        scales = ["organism"]
        engines = ["organism_engine.ogtt_four_state_ode", "scientific_critic"]
        datasets = ["ADA_75g_OGTT_reference_curves"]
    elif any(k in ql for k in ("tme", "microenvironment", "brca", "luad", "multi-omics", "multiomics", "cohort")):
        wf = "flagship_2_tme"
        scales = ["genome", "transcriptome", "proteome"]
        engines = ["multiomics_engine.lomo_fusion", "scientific_critic"]
        datasets = ["tcga_brca_expanded_multiomics" if "luad" not in ql else "tcga_luad_expanded_multiomics"]
    else:
        wf = "flagship_1_variant_to_cell"
        scales = ["genome", "transcript", "protein", "structure", "interactome", "pathway", "cell"]
        engines = ["genome_engine", "protein_engine", "knowledge_graph_v2.1", "cellular_engine.mapk_ode", "scientific_critic"]
        datasets = ["ensembl_human_cds_grch38", "uniprot_human_ppi4", f"{gene}_crystal_pdb"]
    return {
        "question": question,
        "workflow_type": wf,
        "detected_gene": gene,
        "cohort": "tcga_luad" if "luad" in ql else "tcga_brca",
        "scales_spanned": scales,
        "engines_selected": engines,
        "datasets": datasets,
        "assumptions": [
            "Strictly in-silico execution; no wet-lab or clinical diagnostic validity.",
            "Unsupported biological scale hops must halt with INSUFFICIENT_EVIDENCE (no fabricated values).",
        ],
        "requires_user_approval": True,
    }


@router.post("/auth/register")
def auth_register(body: AuthRegisterBody) -> dict[str, Any]:
    try:
        return get_platform_store().register_user(body.email, body.password, body.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": str(exc)}) from exc


@router.post("/auth/login")
def auth_login(body: AuthLoginBody) -> dict[str, Any]:
    try:
        return get_platform_store().login_user(body.email, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail={"error": str(exc)}) from exc


@router.get("/auth/me")
def auth_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        return {"user_id": "local_researcher", "mode": "local_dev_anonymous"}
    tok = authorization.split(" ", 1)[1].strip()
    user = get_platform_store().get_user_by_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail={"error": "Invalid session token."})
    return user


@router.get("/projects")
def list_projects(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    return {"projects": get_platform_store().list_projects(owner)}


@router.post("/projects")
def create_project(body: ProjectBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    return get_platform_store().create_project(owner, body.name, body.description, body.tags)


@router.get("/projects/{project_id}")
def get_project(project_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    prj = get_platform_store().get_project(project_id, owner)
    if not prj:
        raise HTTPException(status_code=404, detail={"error": f"Project '{project_id}' not found."})
    return prj


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    ok = get_platform_store().delete_project(project_id, owner)
    if not ok:
        raise HTTPException(status_code=404, detail={"error": f"Project '{project_id}' not found."})
    return {"deleted": True, "project_id": project_id}


@router.get("/projects/{project_id}/experiments")
def list_project_experiments(project_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    return {"experiments": get_platform_store().list_experiments(project_id, owner)}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    exp = get_platform_store().get_experiment(experiment_id, owner)
    if not exp:
        raise HTTPException(status_code=404, detail={"error": f"Experiment '{experiment_id}' not found."})
    return exp


@router.get("/projects/{project_id}/artifacts")
def list_project_artifacts(project_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    return {"artifacts": get_platform_store().list_artifacts(project_id, owner)}


@router.post("/projects/{project_id}/artifacts")
def upload_project_artifact(project_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    name = str(payload.get("name", "artifact.json"))
    raw = json.dumps(payload.get("data", payload), indent=2).encode("utf-8")
    return get_platform_store().save_artifact(project_id, owner, name, raw, "application/json")


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    owner = _current_owner(authorization)
    art = get_platform_store().get_artifact(artifact_id, owner)
    if not art:
        raise HTTPException(status_code=404, detail={"error": f"Artifact '{artifact_id}' not found."})
    return art


@router.post("/research/plan")
def research_plan(body: ResearchPlanBody) -> dict[str, Any]:
    return _build_plan(body.question)


@router.post("/research/execute")
def research_execute(body: ResearchExecuteBody, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not body.approved:
        raise HTTPException(status_code=400, detail={"error": "Research plan execution requires explicit approved=true."})
    owner = _current_owner(authorization)
    store = get_platform_store()
    if not store.get_project(body.project_id, owner):
        raise HTTPException(status_code=404, detail={"error": f"Project '{body.project_id}' not found for current user."})

    plan = _build_plan(body.question)
    wf = body.workflow_type or plan["workflow_type"]
    svc = get_service()
    if wf == "flagship_2_tme":
        from pipelines.flagship_tme import run_flagship_tme

        res = run_flagship_tme(cohort=body.cohort or plan["cohort"], seed=body.seed)
    elif wf == "organism_ogtt":
        from engines.organism_engine.physiology import simulate_ogtt_four_state

        res = simulate_ogtt_four_state(oral_glucose_dose_mg_dl=120.0, cytokine_level=0.0)
        res["workflow_id"] = "organism_ogtt_four_state_v42"
    else:
        from pipelines.flagship_variant_to_cell import run_flagship_variant_to_cell

        gene = body.gene or plan["detected_gene"]
        res = run_flagship_variant_to_cell(gene=gene, seed=body.seed, kg=svc.kg, genome_engine=svc.genome_engine, protein_engine=svc.protein_engine, cellular_engine=svc.cellular_engine).model_dump()

    critique = ScientificCriticAgent().critique(res).model_dump()
    exp = store.save_experiment(
        project_id=body.project_id,
        owner_id=owner,
        workflow_type=wf,
        title=body.question[:80],
        params={"gene": body.gene or plan["detected_gene"], "cohort": body.cohort, "seed": body.seed},
        result=res,
        critic=critique,
        status="completed" if critique["passed"] else "blocked_by_critic",
    )
    svc.hypothesis_store.save(
        {
            "hypothesis_id": f"hyp_{exp['experiment_id']}",
            "statement": body.question,
            "status": "supported_in_silico" if critique["passed"] else "insufficient_evidence",
            "experiment_id": exp["experiment_id"],
            "project_id": body.project_id,
        }
    )
    return {"plan": plan, "experiment": exp, "critic": critique}


@router.post("/literature/search")
def literature_search(payload: dict[str, Any]) -> dict[str, Any]:
    from agents.literature import LiteratureIntelligenceClient

    return LiteratureIntelligenceClient().search(
        str(payload.get("query", "")),
        source=str(payload.get("source", "openalex")),
        limit=int(payload.get("limit", 5)),
        allow_network=bool(payload.get("allow_network", False)),
    )


@router.post("/experiments/design")
def experiments_design(payload: dict[str, Any]) -> dict[str, Any]:
    from agents.experiment_designer import design_computational_experiment

    return design_computational_experiment(
        objective=str(payload.get("objective", "Evaluate biological hypothesis")),
        task_type=str(payload.get("task_type", "variant_effect")),
        expected_effect_size_d=float(payload.get("expected_effect_size_d", 0.5)),
        alpha=float(payload.get("alpha", 0.05)),
        power=float(payload.get("power", 0.80)),
        seed=int(payload.get("seed", 42)),
    )


@router.get("/memory/summary")
def memory_summary() -> dict[str, Any]:
    from core.memory.scientific_memory import ScientificMemory

    svc = get_service()
    exp_dir = svc.config.resolve_path(svc.config.paths.experiments_dir)
    return ScientificMemory(exp_dir / "scientific_memory.sqlite").summary()


@router.post("/memory/claims")
def memory_record_claim(payload: dict[str, Any]) -> dict[str, Any]:
    from core.memory.scientific_memory import ScientificMemory

    if "claim_id" not in payload or "entity" not in payload or "statement" not in payload:
        raise HTTPException(status_code=422, detail={"error": "claim_id, entity, and statement are required."})
    svc = get_service()
    exp_dir = svc.config.resolve_path(svc.config.paths.experiments_dir)
    return ScientificMemory(exp_dir / "scientific_memory.sqlite").record(
        claim_id=str(payload["claim_id"]),
        entity=str(payload["entity"]),
        statement=str(payload["statement"]),
        memory_type=str(payload.get("memory_type", "semantic")),
        polarity=str(payload.get("polarity", "positive")),
        provenance=dict(payload.get("provenance", {})),
    )


@router.get("/compute/status")
def compute_status(task_kind: str = "general", required_vram_gb: float = 0.0) -> dict[str, Any]:
    from core.execution.scheduler import route_task

    return route_task(task_kind, required_vram_gb=required_vram_gb)


@router.get("/experiments/{experiment_id}/report")
def export_experiment_report(experiment_id: str, fmt: str = "md", authorization: str | None = Header(default=None)) -> dict[str, Any]:
    from core.reports.exporter import export_experiment_html, export_experiment_markdown

    owner = _current_owner(authorization)
    exp = get_platform_store().get_experiment(experiment_id, owner)
    if not exp:
        raise HTTPException(status_code=404, detail={"error": f"Experiment '{experiment_id}' not found."})
    f = fmt.lower()
    if f == "html":
        return {"format": "html", "content": export_experiment_html(exp)}
    if f == "json":
        return {"format": "json", "content": exp}
    return {"format": "md", "content": export_experiment_markdown(exp)}


@router.get("/protein/structure/{gene}")
def get_protein_structure_ca(gene: str) -> dict[str, Any]:
    """Return real C-alpha 3D coordinates from cached RCSB crystal PDBs for the interactive 3D viewer."""
    from pathlib import Path

    g = gene.strip().upper()
    pdb_dir = Path(__file__).resolve().parents[2] / "data" / "raw" / "real_world" / "pdb"
    pdb_map = {
        "KRAS": "KRAS_4OBE.pdb",
        "TP53": "TP53_1TUP.pdb",
        "BRAF": "BRAF_4MNF.pdb",
        "EGFR": "EGFR_1M17.pdb",
    }
    fname = pdb_map.get(g)
    if not fname or not (pdb_dir / fname).exists():
        raise HTTPException(status_code=404, detail={"error": f"No cached crystal PDB for '{g}'. Available: {sorted(pdb_map)}"})

    atoms: list[dict[str, Any]] = []
    for line in (pdb_dir / fname).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                atoms.append(
                    {
                        "chain": line[21].strip() or "A",
                        "resseq": int(line[22:26].strip()),
                        "resname": line[17:20].strip(),
                        "x": round(float(line[30:38]), 3),
                        "y": round(float(line[38:46]), 3),
                        "z": round(float(line[46:54]), 3),
                        "bfactor": round(float(line[60:66]), 2),
                    }
                )
            except ValueError:
                continue
    return {
        "gene": g,
        "pdb_id": fname.split("_")[1].replace(".pdb", ""),
        "source": f"RCSB_PDB:{fname}",
        "n_residues": len(atoms),
        "ca_atoms": atoms,
        "in_silico_only": True,
    }
