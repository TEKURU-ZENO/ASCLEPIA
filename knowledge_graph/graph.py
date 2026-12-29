"""In-memory NetworkX Knowledge Graph with Cypher export and optional Neo4j adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import networkx as nx

from engines.protein_engine.engine import load_reference_protein_fixture
from knowledge_graph.schemas.kg_schema import EntityType, KGEdge, KGNode, RelationType


class BiologicalKnowledgeGraph:
    """Multi-scale biological knowledge graph supporting fast local traversal and Neo4j export."""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_node(self, node: KGNode) -> None:
        self.graph.add_node(
            node.node_id,
            entity_type=node.entity_type.value,
            name=node.name,
            **node.properties,
        )

    def add_edge(self, edge: KGEdge) -> None:
        src_key = edge.source_db or edge.source
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=f"{edge.relation.value}:{src_key}",
            relation=edge.relation.value,
            confidence=edge.confidence,
            source=edge.source,
            source_db=src_key,
            source_version=edge.source_version,
            evidence_type=edge.evidence_type,
            organism=edge.organism,
            tissue_context=edge.tissue_context,
            condition=edge.condition,
            publication=edge.publication,
            retrieved_at=edge.retrieved_at,
            is_synthetic=edge.is_synthetic,
            **edge.properties,
        )

    def detect_contradictions(self) -> list[dict[str, Any]]:
        """Detect edges sharing (source, target, relation) with conflicting polarity/evidence."""
        by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for u, v, d in self.graph.edges(data=True):
            by_pair.setdefault((u, v, str(d.get("relation", ""))), []).append(dict(d))
        conflicts: list[dict[str, Any]] = []
        for (u, v, rel), elist in by_pair.items():
            if len(elist) > 1:
                confs = [float(e.get("confidence", 0.0)) for e in elist]
                pols = {e.get("evidence_type") for e in elist}
                if (max(confs) - min(confs) > 0.4) or len(pols) > 1:
                    conflicts.append(
                        {"source": u, "target": v, "relation": rel, "n_records": len(elist), "evidence_types": sorted(str(p) for p in pols), "confidence_span": [min(confs), max(confs)]}
                    )
        return conflicts

    DEFAULT_EVIDENCE_PRIORITY = (
        "experimental",
        "curated_stoichiometry",
        "curated_database",
        "functional_association",
        "computational_prediction",
        "synthetic",
    )

    def resolve_contradictions(
        self,
        priority_order: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve multi-source edge conflicts using explicit evidence-priority ordering.

        Never destroys raw provenance: all original records are preserved inside
        ``resolved_edge["evidence_history"]``.
        """
        order = priority_order or self.DEFAULT_EVIDENCE_PRIORITY
        rank_map = {ev: i for i, ev in enumerate(order)}
        by_pair: dict[tuple[str, str, str], list[tuple[str, dict[str, Any]]]] = {}
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            by_pair.setdefault((u, v, str(data.get("relation", ""))), []).append((str(key), dict(data)))

        resolved: list[dict[str, Any]] = []
        for (u, v, rel), items in by_pair.items():
            if len(items) < 2:
                continue
            ranked = sorted(
                items,
                key=lambda kv: (
                    rank_map.get(str(kv[1].get("evidence_type", "")), len(rank_map)),
                    -float(kv[1].get("confidence", 0.0)),
                ),
            )
            win_key, win_data = ranked[0]
            history = [
                {
                    "source_db": d.get("source_db", d.get("source")),
                    "evidence_type": d.get("evidence_type"),
                    "confidence": float(d.get("confidence", 0.0)),
                    "tissue_context": d.get("tissue_context"),
                    "is_synthetic": bool(d.get("is_synthetic", False)),
                }
                for _, d in ranked
            ]
            if self.graph.has_edge(u, v, key=win_key):
                self.graph.edges[u, v, win_key]["is_resolved_primary"] = True
                self.graph.edges[u, v, win_key]["evidence_history"] = history
            for lose_key, _ in ranked[1:]:
                if self.graph.has_edge(u, v, key=lose_key):
                    self.graph.edges[u, v, lose_key]["is_resolved_primary"] = False
            resolved.append(
                {
                    "source": u,
                    "target": v,
                    "relation": rel,
                    "winning_source": win_data.get("source_db", win_data.get("source")),
                    "winning_evidence_type": win_data.get("evidence_type"),
                    "winning_confidence": float(win_data.get("confidence", 0.0)),
                    "n_records_merged": len(ranked),
                    "evidence_history": history,
                }
            )
        return resolved

    def has_node(self, node_id: str) -> bool:
        return self.graph.has_node(node_id)

    def neighbors(self, node_id: str, *, relation: RelationType | None = None) -> list[dict[str, Any]]:
        if not self.graph.has_node(node_id):
            return []
        out: list[dict[str, Any]] = []
        for _, dst, data in self.graph.out_edges(node_id, data=True):
            if relation and data.get("relation") != relation.value:
                continue
            out.append({"node_id": dst, "direction": "out", **data, "node": dict(self.graph.nodes[dst])})
        for src, _, data in self.graph.in_edges(node_id, data=True):
            if relation and data.get("relation") != relation.value:
                continue
            out.append({"node_id": src, "direction": "in", **data, "node": dict(self.graph.nodes[src])})
        return out

    def query_physical_interactions(self, protein_node_id: str, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
        """Return ONLY direct experimental/physical interactions (excludes functional STRING associations)."""
        out = []
        for nb in self.neighbors(protein_node_id, relation=RelationType.INTERACTS_WITH):
            if nb.get("evidence_type") == "experimental" and float(nb.get("confidence", 0.0)) >= min_confidence:
                out.append(nb)
        return sorted(out, key=lambda d: -float(d.get("confidence", 0.0)))

    def query_functional_associations(self, protein_node_id: str, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
        """Return functional-association edges separately so they never masquerade as physical interactions."""
        out = []
        for nb in self.neighbors(protein_node_id, relation=RelationType.INTERACTS_WITH):
            if nb.get("evidence_type") != "experimental" and float(nb.get("confidence", 0.0)) >= min_confidence:
                out.append(nb)
        return sorted(out, key=lambda d: -float(d.get("confidence", 0.0)))

    def validate_evidence_records(self) -> dict[str, Any]:
        """Audit edge provenance completeness across the KG (v3.0 evidence contract)."""
        required = ("relation", "source", "evidence_type", "confidence")
        n_total = self.graph.number_of_edges()
        n_missing = 0
        n_experimental = 0
        n_functional = 0
        for _, _, d in self.graph.edges(data=True):
            if any(d.get(k) in (None, "") for k in required):
                n_missing += 1
            if d.get("evidence_type") == "experimental":
                n_experimental += 1
            elif d.get("evidence_type") == "functional_association":
                n_functional += 1
        return {
            "n_edges": n_total,
            "n_missing_required_fields": n_missing,
            "completeness_fraction": round(1.0 - (n_missing / max(n_total, 1)), 5),
            "n_experimental_edges": n_experimental,
            "n_functional_association_edges": n_functional,
        }

    def subgraph(self, center_id: str, *, depth: int = 1) -> dict[str, Any]:
        if not self.graph.has_node(center_id):
            return {"nodes": [], "edges": []}
        visited = {center_id}
        frontier = {center_id}
        for _ in range(depth):
            nxt: set[str] = set()
            for nid in frontier:
                nxt.update(self.graph.successors(nid))
                nxt.update(self.graph.predecessors(nid))
            nxt -= visited
            visited |= nxt
            frontier = nxt
        sub = self.graph.subgraph(visited)
        nodes = [{"id": n, **dict(d)} for n, d in sub.nodes(data=True)]
        edges = [
            {"source": u, "target": v, **dict(d)} for u, v, d in sub.edges(data=True)
        ]
        return {"nodes": nodes, "edges": edges}

    def find_path(self, source_id: str, target_id: str) -> list[str]:
        if not (self.graph.has_node(source_id) and self.graph.has_node(target_id)):
            return []
        try:
            return nx.shortest_path(self.graph.to_undirected(), source_id, target_id)
        except nx.NetworkXNoPath:
            return []

    def summary(self) -> dict[str, Any]:
        by_type: dict[str, int] = {}
        for _, d in self.graph.nodes(data=True):
            t = d.get("entity_type", "Unknown")
            by_type[t] = by_type.get(t, 0) + 1
        return {
            "n_nodes": self.graph.number_of_nodes(),
            "n_edges": self.graph.number_of_edges(),
            "nodes_by_type": by_type,
        }

    def to_cypher(self) -> list[str]:
        """Generate Neo4j Cypher MERGE statements for full graph persistence."""
        stmts: list[str] = []
        for nid, d in self.graph.nodes(data=True):
            lbl = d.get("entity_type", "Entity")
            name = str(d.get("name", nid)).replace("'", "\\'")
            stmts.append(f"MERGE (n:{lbl} {{id: '{nid}'}}) SET n.name = '{name}';")
        for u, v, d in self.graph.edges(data=True):
            rel = d.get("relation", "RELATED_TO")
            conf = float(d.get("confidence", 0.8))
            stmts.append(
                f"MATCH (a {{id: '{u}'}}), (b {{id: '{v}'}}) "
                f"MERGE (a)-[r:{rel}]->(b) SET r.confidence = {conf};"
            )
        return stmts

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [{"id": n, **dict(d)} for n, d in self.graph.nodes(data=True)],
            "edges": [{"source": u, "target": v, **dict(d)} for u, v, d in self.graph.edges(data=True)],
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p


class Neo4jKnowledgeGraphAdapter:
    """Optional live Neo4j driver wrapper activated only when NEO4J_URI is set."""

    def __init__(self, uri: str | None = None, user: str | None = None, password: str | None = None) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "")

    @property
    def is_configured(self) -> bool:
        return bool(self.uri and self.password)

    def sync_from_memory(self, kg: BiologicalKnowledgeGraph) -> int:
        if not self.is_configured:
            return 0
        from neo4j import GraphDatabase

        stmts = kg.to_cypher()
        with GraphDatabase.driver(self.uri, auth=(self.user, self.password)) as driver:
            with driver.session() as session:
                for q in stmts:
                    session.run(q)
        return len(stmts)


def build_reference_knowledge_graph() -> BiologicalKnowledgeGraph:
    """Populate the reference multi-scale Biological Knowledge Graph from curated fixtures."""
    kg = BiologicalKnowledgeGraph()
    fixture = load_reference_protein_fixture()

    pathways = {
        "p53": ("PATHWAY:p53", "p53 Signaling & Cell Cycle Arrest"),
        "MAPK": ("PATHWAY:MAPK", "MAPK/RAS/RAF/MEK/ERK Cascade"),
        "PI3K_AKT": ("PATHWAY:PI3K_AKT", "PI3K/AKT/mTOR Survival Pathway"),
        "DDR": ("PATHWAY:DDR", "DNA Damage Response & HR Repair"),
    }
    for pid, name in pathways.values():
        kg.add_node(KGNode(node_id=pid, entity_type=EntityType.PATHWAY, name=name))

    # Add tissues & cell types
    tissues = [
        ("TISSUE:lung_adenocarcinoma", "Lung Adenocarcinoma Microenvironment"),
        ("TISSUE:colorectal_epithelium", "Colorectal Epithelium"),
        ("TISSUE:pancreatic_ductal", "Pancreatic Ductal Tissue"),
    ]
    for tid, tname in tissues:
        kg.add_node(KGNode(node_id=tid, entity_type=EntityType.TISSUE, name=tname))

    cells = [
        ("CELL:epithelial_tumor", "Epithelial Tumor Cell", "TISSUE:lung_adenocarcinoma"),
        ("CELL:t_cell", "Cytotoxic T Cell", "TISSUE:lung_adenocarcinoma"),
        ("CELL:fibroblast", "Cancer-Associated Fibroblast", "TISSUE:pancreatic_ductal"),
    ]
    for cid, cname, tid in cells:
        kg.add_node(KGNode(node_id=cid, entity_type=EntityType.CELL_TYPE, name=cname))
        kg.add_edge(KGEdge(source_id=cid, target_id=tid, relation=RelationType.BELONGS_TO, confidence=0.85))

    # Add genes, proteins & pathway membership
    for p in fixture["proteins"]:
        gene = p["gene_symbol"]
        prot_id = p["protein_id"]
        g_nid = f"GENE:{gene}"
        p_nid = f"PROTEIN:{prot_id}"
        kg.add_node(KGNode(node_id=g_nid, entity_type=EntityType.GENE, name=gene))
        kg.add_node(KGNode(node_id=p_nid, entity_type=EntityType.PROTEIN, name=f"{gene} ({prot_id})", properties={"uniprot": prot_id}))
        kg.add_edge(KGEdge(source_id=g_nid, target_id=p_nid, relation=RelationType.ENCODES, confidence=0.99, source="UniProt"))
        pw_key = p.get("pathway")
        if pw_key in pathways:
            kg.add_edge(KGEdge(source_id=p_nid, target_id=pathways[pw_key][0], relation=RelationType.PARTICIPATES_IN, confidence=0.95, source="Reactome_curated"))
            kg.add_edge(KGEdge(source_id=g_nid, target_id="CELL:epithelial_tumor", relation=RelationType.EXPRESSED_IN, confidence=0.8))

    # Add PPI edges
    for a, b, score in fixture["interactions"]:
        kg.add_edge(
            KGEdge(
                source_id=f"PROTEIN:{a}",
                target_id=f"PROTEIN:{b}",
                relation=RelationType.INTERACTS_WITH,
                confidence=float(score),
                source="STRING_fixture",
            )
        )

    # Add canonical drugs & targets
    drugs = [
        ("DRUG:sotorasib", "Sotorasib (KRAS G12C inhibitor)", "PROTEIN:P01116"),
        ("DRUG:osimertinib", "Osimertinib (EGFR inhibitor)", "PROTEIN:P00533"),
        ("DRUG:trametinib", "Trametinib (MEK1/2 inhibitor)", "PROTEIN:Q02750"),
        ("DRUG:vemurafenib", "Vemurafenib (BRAF V600E inhibitor)", "PROTEIN:P15056"),
        ("DRUG:everolimus", "Everolimus (mTOR inhibitor)", "PROTEIN:P42345"),
    ]
    for did, dname, target in drugs:
        kg.add_node(KGNode(node_id=did, entity_type=EntityType.DRUG, name=dname))
        kg.add_edge(KGEdge(source_id=did, target_id=target, relation=RelationType.TARGETS, confidence=0.95, source="ChEMBL_curated"))

    # Add key metabolites & reactions linked to glycolysis / proliferation
    kg.add_node(KGNode(node_id="MET:glucose", entity_type=EntityType.METABOLITE, name="D-Glucose"))
    kg.add_node(KGNode(node_id="MET:lactate", entity_type=EntityType.METABOLITE, name="L-Lactate"))
    kg.add_node(KGNode(node_id="RXN:BIOMASS", entity_type=EntityType.REACTION, name="Biomass Synthesis"))
    kg.add_edge(KGEdge(source_id="PROTEIN:P01116", target_id="RXN:BIOMASS", relation=RelationType.CATALYZES, confidence=0.75, source="asclepia_human_core"))
    kg.add_edge(KGEdge(source_id="MET:glucose", target_id="RXN:BIOMASS", relation=RelationType.CONSUMES, confidence=0.9))

    # Add disease associations (clearly tagged as associations, NOT deterministic causation)
    diseases = [
        ("DISEASE:luad", "Lung Adenocarcinoma", ["GENE:KRAS", "GENE:EGFR", "GENE:TP53"]),
        ("DISEASE:melanoma", "Cutaneous Melanoma", ["GENE:BRAF", "GENE:PTEN"]),
        ("DISEASE:brca_cancer", "Breast Cancer", ["GENE:BRCA1", "GENE:PIK3CA", "GENE:TP53"]),
    ]
    for did, dname, genes in diseases:
        kg.add_node(KGNode(node_id=did, entity_type=EntityType.DISEASE, name=dname))
        for g in genes:
            kg.add_edge(KGEdge(source_id=g, target_id=did, relation=RelationType.ASSOCIATED_WITH, confidence=0.88, source="OpenTargets_curated"))

    return kg
