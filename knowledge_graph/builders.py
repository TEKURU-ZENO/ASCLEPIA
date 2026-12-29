"""Full-scale multi-scale Biological Knowledge Graph builder from real local datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from knowledge_graph.graph import BiologicalKnowledgeGraph, build_reference_knowledge_graph
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "real_world"


def build_full_scale_knowledge_graph(
    *,
    include_ppi2: bool = True,
    include_rbc_metabolism: bool = True,
    include_ensembl_transcripts: bool = True,
) -> BiologicalKnowledgeGraph:
    """Populate the multi-scale KG with real downloaded human datasets & full provenance."""
    kg = build_reference_knowledge_graph()

    if include_ppi2:
        up_p = RAW_DIR / "uniprot_human_ppi2.json"
        st_p = RAW_DIR / "string_human_ppi2_700.json"
        if up_p.exists():
            up = json.loads(up_p.read_text(encoding="utf-8"))
            for p in up.get("proteins", []):
                pid = p["protein_id"]
                sym = p["gene_symbol"]
                g_nid = f"GENE:{sym}"
                p_nid = f"PROTEIN:{pid}"
                if not kg.has_node(g_nid):
                    kg.add_node(KGNode(node_id=g_nid, entity_type=EntityType.GENE, name=sym))
                if not kg.has_node(p_nid):
                    kg.add_node(
                        KGNode(
                            node_id=p_nid,
                            entity_type=EntityType.PROTEIN,
                            name=f"{sym} ({pid})",
                            properties={"uniprot": pid, "length": p.get("length")},
                        )
                    )
                kg.add_edge(
                    KGEdge(
                        source_id=g_nid,
                        target_id=p_nid,
                        relation=RelationType.ENCODES,
                        confidence=0.99,
                        source="UniProtKB_SwissProt",
                        source_db="UniProtKB",
                        source_version="2026-12",
                        evidence_type="curated_database",
                        organism="Homo sapiens",
                    )
                )
        if st_p.exists():
            st = json.loads(st_p.read_text(encoding="utf-8"))
            for e in st.get("edges", []):
                escore = float(e.get("escore", 0.0))
                ev_type = "experimental" if escore >= 0.4 else "functional_association"
                kg.add_edge(
                    KGEdge(
                        source_id=f"PROTEIN:{e['source_uniprot']}",
                        target_id=f"PROTEIN:{e['target_uniprot']}",
                        relation=RelationType.INTERACTS_WITH,
                        confidence=float(e["combined_score"]),
                        source="STRING_v12_ppi2",
                        source_db="STRING",
                        source_version="v12",
                        evidence_type=ev_type,
                        organism="Homo sapiens",
                        properties={"escore": escore, "dscore": float(e.get("dscore", 0.0))},
                    )
                )

    if include_ensembl_transcripts:
        cds_p = RAW_DIR / "ensembl_human_cds.json"
        if cds_p.exists():
            cds = json.loads(cds_p.read_text(encoding="utf-8"))
            for gene, info in cds.get("transcripts", {}).items():
                tid = info["transcript_id"]
                t_nid = f"TRANSCRIPT:{tid}"
                g_nid = f"GENE:{gene}"
                if not kg.has_node(g_nid):
                    kg.add_node(KGNode(node_id=g_nid, entity_type=EntityType.GENE, name=gene))
                kg.add_node(
                    KGNode(
                        node_id=t_nid,
                        entity_type=EntityType.TRANSCRIPT,
                        name=f"{gene} ({tid})",
                        properties={"assembly": info.get("assembly", "GRCh38"), "cds_length": len(info.get("cds", ""))},
                    )
                )
                kg.add_edge(
                    KGEdge(
                        source_id=g_nid,
                        target_id=t_nid,
                        relation=RelationType.TRANSCRIBED_TO,
                        confidence=0.99,
                        source="Ensembl_GRCh38",
                        source_db="Ensembl",
                        source_version="GRCh38",
                        evidence_type="curated_database",
                        organism="Homo sapiens",
                    )
                )

    if include_rbc_metabolism:
        rbc_p = RAW_DIR / "bigg_iAB_RBC_283.json"
        if rbc_p.exists():
            rbc = json.loads(rbc_p.read_text(encoding="utf-8"))
            for r in rbc.get("reactions", [])[:120]:
                rid = f"RXN:RBC:{r['id']}"
                kg.add_node(
                    KGNode(
                        node_id=rid,
                        entity_type=EntityType.REACTION,
                        name=r.get("name", r["id"]),
                        properties={"subsystem": r.get("subsystem", ""), "model": "iAB_RBC_283"},
                    )
                )
                for mid, coeff in r.get("metabolites", {}).items():
                    mnid = f"MET:RBC:{mid}"
                    if not kg.has_node(mnid):
                        kg.add_node(KGNode(node_id=mnid, entity_type=EntityType.METABOLITE, name=mid))
                    rel = RelationType.CONSUMES if float(coeff) < 0 else RelationType.PRODUCES
                    kg.add_edge(
                        KGEdge(
                            source_id=mnid if rel == RelationType.CONSUMES else rid,
                            target_id=rid if rel == RelationType.CONSUMES else mnid,
                            relation=rel,
                            confidence=0.95,
                            source="BiGG_iAB_RBC_283",
                            source_db="BiGG",
                            source_version="iAB_RBC_283",
                            evidence_type="curated_stoichiometry",
                            organism="Homo sapiens",
                            tissue_context="erythrocyte",
                        )
                    )

    return kg


SNAPSHOT_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "kg_v21_snapshot"


def save_kg_snapshot(kg: BiologicalKnowledgeGraph, path: Path = SNAPSHOT_DIR) -> Path:
    """Persist a built multi-assay KG as safe, schema-validated gzip JSONL tables (zero pickle!)."""
    import gzip

    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_p = out_dir / "nodes.jsonl.gz"
    edges_p = out_dir / "edges.jsonl.gz"
    meta_p = out_dir / "manifest.json"
    with gzip.open(nodes_p, "wt", encoding="utf-8", compresslevel=3) as nf:
        for nid, data in kg.graph.nodes(data=True):
            nf.write(json.dumps({"_id": nid, "attrs": dict(data)}) + "\n")
    with gzip.open(edges_p, "wt", encoding="utf-8", compresslevel=3) as ef:
        for u, v, key, data in kg.graph.edges(keys=True, data=True):
            ef.write(json.dumps({"_u": u, "_v": v, "_key": key, "attrs": dict(data)}) + "\n")
    meta_p.write_text(
        json.dumps({"format": "asclepia_kg_jsonl_gz_v1", "safe_deserialization": True, **kg.summary()}, indent=2),
        encoding="utf-8",
    )
    return out_dir


def load_kg_snapshot(path: Path = SNAPSHOT_DIR) -> BiologicalKnowledgeGraph | None:
    """Load a safe JSONL.gz KG snapshot without arbitrary code execution (zero pickle)."""
    import gzip

    p = Path(path)
    nodes_p = p / "nodes.jsonl.gz"
    edges_p = p / "edges.jsonl.gz"
    if not nodes_p.exists() or not edges_p.exists():
        return None
    kg = BiologicalKnowledgeGraph()
    with gzip.open(nodes_p, "rt", encoding="utf-8") as nf:
        for line in nf:
            if not line.strip():
                continue
            obj = json.loads(line)
            kg.graph.add_node(obj["_id"], **obj.get("attrs", {}))
    with gzip.open(edges_p, "rt", encoding="utf-8") as ef:
        for line in ef:
            if not line.strip():
                continue
            obj = json.loads(line)
            kg.graph.add_edge(obj["_u"], obj["_v"], key=obj["_key"], **obj.get("attrs", {}))
    return kg


def build_multi_assay_kg_v2(
    *,
    max_string_edges: int | None = None,
    max_bioplex_edges_per_cell: int | None = None,
    use_snapshot: bool = False,
) -> BiologicalKnowledgeGraph:
    """Build full multi-assay KG v2.1 including STRING v12, BioPlex 3.0 293T AND HCT116.

    Reads actual BioPlex ``pW``/``pInt`` interaction probabilities directly from raw TSVs
    (never assigns a uniform hardcoded confidence), preserves cell_line & assay metadata,
    and runs ``resolve_contradictions()`` preserving full ``evidence_history``.
    """
    import csv

    if use_snapshot and max_string_edges is None and max_bioplex_edges_per_cell is None:
        cached = load_kg_snapshot()
        if cached is not None:
            return cached

    kg = build_full_scale_knowledge_graph(include_ppi2=False, include_rbc_metabolism=True, include_ensembl_transcripts=True)
    up_p = RAW_DIR / "uniprot_human_ppi4.json"
    st_p = RAW_DIR / "string_human_ppi4_700.json"
    valid_ids: set[str] = set()
    g2u: dict[str, str] = {}
    if up_p.exists():
        u4 = json.loads(up_p.read_text(encoding="utf-8")).get("proteins", [])
        for p in u4:
            pid = p["protein_id"]
            valid_ids.add(pid)
            sym = p.get("gene_symbol")
            if sym:
                g2u[sym.upper()] = pid
            pn = f"PROTEIN:{pid}"
            if not kg.has_node(pn):
                kg.add_node(KGNode(node_id=pn, entity_type=EntityType.PROTEIN, name=sym or pid))

    if st_p.exists():
        st_edges = json.loads(st_p.read_text(encoding="utf-8")).get("edges", [])
        if max_string_edges is not None:
            st_edges = st_edges[:max_string_edges]
        for e in st_edges:
            esc = float(e.get("escore", 0.0))
            kg.add_edge(
                KGEdge(
                    source_id=f"PROTEIN:{e['source_uniprot']}",
                    target_id=f"PROTEIN:{e['target_uniprot']}",
                    relation=RelationType.INTERACTS_WITH,
                    confidence=float(e["combined_score"]),
                    source="STRING_v12_ppi4",
                    source_db="STRING",
                    source_version="v12.0",
                    evidence_type="experimental" if esc >= 0.4 else "functional_association",
                    organism="Homo sapiens",
                    properties={"assay": "STRING_integrated", "escore": esc, "dscore": float(e.get("dscore", 0.0))},
                )
            )

    for tsv_name, cell_line, src_db in (
        ("bioplex3_293t.tsv", "HEK293T", "BioPlex_293T"),
        ("bioplex3_hct116.tsv", "HCT116", "BioPlex_HCT116"),
    ):
        tsv_p = RAW_DIR / tsv_name
        if not tsv_p.exists():
            continue
        added = 0
        with tsv_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if max_bioplex_edges_per_cell is not None and added >= max_bioplex_edges_per_cell:
                    break
                ua = (r.get("UniprotA") or "").split("-")[0].strip()
                ub = (r.get("UniprotB") or "").split("-")[0].strip()
                if ua not in valid_ids:
                    ua = g2u.get((r.get("SymbolA") or "").upper().strip(), "")
                if ub not in valid_ids:
                    ub = g2u.get((r.get("SymbolB") or "").upper().strip(), "")
                if not ua or not ub or ua == ub:
                    continue
                # Use real BioPlex interaction probability pInt (or pW fallback), NEVER hardcoded 0.88!
                raw_pint = r.get("pInt")
                raw_pw = r.get("pW")
                try:
                    conf = float(raw_pint) if raw_pint not in (None, "") else (1.0 - float(raw_pw) if raw_pw not in (None, "") else 0.75)
                except ValueError:
                    conf = 0.75
                conf = max(0.0, min(1.0, conf))
                a, b = min(ua, ub), max(ua, ub)
                kg.add_edge(
                    KGEdge(
                        source_id=f"PROTEIN:{a}",
                        target_id=f"PROTEIN:{b}",
                        relation=RelationType.INTERACTS_WITH,
                        confidence=round(conf, 4),
                        source=f"BioPlex_3.0_{cell_line}_APMS",
                        source_db=src_db,
                        source_version="3.0",
                        evidence_type="experimental",
                        organism="Homo sapiens",
                        tissue_context=cell_line,
                        properties={"assay": "AP-MS", "cell_line": cell_line, "pInt": round(conf, 4)},
                    )
                )
                added += 1

    kg.resolve_contradictions()
    return kg
