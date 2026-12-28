"""Download curated, open-access real-world biological datasets for ASCLEPIA benchmarking.

Sources (all public, no API keys required):
1. UniProtKB REST API  — Reviewed human Swiss-Prot protein sequences (Engine 02)
2. STRING v12 API      — Human protein-protein interactions, score >= 700 (Engine 02)
3. BiGG Models API     — e_coli_core stoichiometric model (Engine 03)
4. Ensembl REST API    — Canonical CDS transcripts & vertebrate orthologs (Engine 01)
5. NCBI ClinVar API    — Real germline/somatic variant classifications (Engine 01)
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "real_world"

# 70+ well-known human genes spanning 6 core biological modules for rich node-disjoint PPI benchmarking
HUMAN_GENES = [
    # MAPK / RTK signaling
    "EGFR", "ERBB2", "EGF", "GRB2", "SOS1", "KRAS", "HRAS", "NRAS", "BRAF", "RAF1",
    "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "DUSP6", "SPRY2", "MYC", "FOS", "JUN", "ELK1",
    # PI3K / AKT / mTOR
    "PIK3CA", "PIK3R1", "PTEN", "PDK1", "AKT1", "AKT2", "MTOR", "RPTOR", "RICTOR", "TSC1",
    "TSC2", "RHEB", "RPS6KB1", "EIF4EBP1", "FOXO1", "FOXO3", "GSK3B",
    # p53 / Cell cycle / Apoptosis
    "TP53", "MDM2", "MDM4", "ATM", "ATR", "CHEK1", "CHEK2", "CDKN1A", "CDKN2A", "RB1",
    "CDK2", "CDK4", "CDK6", "CCND1", "CCNE1", "E2F1", "BAX", "BCL2", "CASP3", "CASP9", "APAF1",
    # DNA damage response / HR
    "BRCA1", "BRCA2", "RAD51", "PALB2", "PARP1", "XRCC1", "MRE11", "RAD50", "NBN",
    # Central metabolism
    "HK1", "HK2", "PFKM", "GAPDH", "PKM", "LDHA", "PDHA1", "CS", "IDH1", "OGDH",
]

ENSEMBL_ORTHOLOG_SPECIES = ["human", "mouse", "rat", "zebrafish"]


def _get_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def download_uniprot_and_string() -> dict[str, Any]:
    """Fetch reviewed human Swiss-Prot sequences and STRING v12 PPI edges."""
    print("[1/5] Downloading UniProtKB reviewed human protein sequences...")
    query_terms = " OR ".join(f"gene_exact:{g}" for g in HUMAN_GENES)
    params = urllib.parse.urlencode(
        {
            "query": f"({query_terms}) AND organism_id:9606 AND reviewed:true",
            "format": "json",
            "size": 200,
            "fields": "accession,gene_primary,protein_name,sequence,length",
        }
    )
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    data = _get_json(url, timeout=45)
    proteins: list[dict[str, Any]] = []
    seen_genes: set[str] = set()
    for entry in data.get("results", []):
        genes = entry.get("genes", [])
        gene_sym = genes[0].get("geneName", {}).get("value") if genes else None
        if not gene_sym or gene_sym in seen_genes:
            continue
        seen_genes.add(gene_sym)
        seq = entry.get("sequence", {}).get("value", "")
        if len(seq) < 30:
            continue
        proteins.append(
            {
                "protein_id": entry["primaryAccession"],
                "gene_symbol": gene_sym,
                "length": len(seq),
                "sequence": seq,
                "protein_name": (
                    entry.get("proteinDescription", {})
                    .get("recommendedName", {})
                    .get("fullName", {})
                    .get("value", gene_sym)
                ),
            }
        )

    out_uniprot = RAW_DIR / "uniprot_human_signaling.json"
    out_uniprot.write_text(json.dumps({"source": "UniProtKB Swiss-Prot REST API", "proteins": proteins}, indent=2), encoding="utf-8")
    print(f"      Saved {len(proteins)} UniProtKB proteins -> {out_uniprot.name}")

    print("[2/5] Downloading STRING v12 human PPI network (score >= 700)...")
    gene_to_uniprot = {p["gene_symbol"]: p["protein_id"] for p in proteins}
    identifiers = "%0d".join(sorted(gene_to_uniprot.keys()))
    string_url = (
        f"https://string-db.org/api/json/network?identifiers={identifiers}"
        f"&species=9606&required_score=700&caller_identity=asclepia_research"
    )
    raw_edges = _get_json(string_url, timeout=45)
    edges: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for e in raw_edges:
        ga = e.get("preferredName_A", "")
        gb = e.get("preferredName_B", "")
        if ga in gene_to_uniprot and gb in gene_to_uniprot and ga != gb:
            ua, ub = gene_to_uniprot[ga], gene_to_uniprot[gb]
            pair = (min(ua, ub), max(ua, ub))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                edges.append(
                    {
                        "source_uniprot": ua,
                        "target_uniprot": ub,
                        "source_gene": ga,
                        "target_gene": gb,
                        "combined_score": float(e.get("score", 0.7)),
                        "escore": float(e.get("escore", 0.0)),
                        "dscore": float(e.get("dscore", 0.0)),
                    }
                )
    out_string = RAW_DIR / "string_human_ppi_700.json"
    out_string.write_text(
        json.dumps({"source": "STRING v12 API (species=9606, score>=700)", "edges": edges}, indent=2),
        encoding="utf-8",
    )
    print(f"      Saved {len(edges)} unique STRING PPI edges -> {out_string.name}")
    return {"n_proteins": len(proteins), "n_edges": len(edges)}


def download_bigg_ecoli_core() -> dict[str, Any]:
    """Download the real BiGG Models e_coli_core stoichiometric model (JSON)."""
    print("[3/5] Downloading BiGG Models e_coli_core stoichiometric model...")
    url = "http://bigg.ucsd.edu/api/v2/models/e_coli_core/download"
    data = _get_json(url, timeout=45)
    out = RAW_DIR / "bigg_e_coli_core.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    n_rxn = len(data.get("reactions", []))
    n_met = len(data.get("metabolites", []))
    n_gene = len(data.get("genes", []))
    print(f"      Saved e_coli_core ({n_rxn} rxns, {n_met} mets, {n_gene} genes) -> {out.name}")
    return {"n_reactions": n_rxn, "n_metabolites": n_met, "n_genes": n_gene}


def download_ensembl_cds_and_orthologs() -> dict[str, Any]:
    """Download real canonical human CDS sequences & TP53 orthologs from Ensembl REST API."""
    print("[4/5] Downloading Ensembl canonical CDS transcripts & orthologs...")
    target_genes = ["KRAS", "TP53", "BRAF", "EGFR", "PIK3CA", "PTEN", "MAP2K1", "AKT1"]
    transcripts: dict[str, Any] = {}
    for g in target_genes:
        try:
            lookup = _get_json(f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{g}?expand=1", timeout=30)
            canon_tx = next(
                (t for t in lookup.get("Transcript", []) if t.get("is_canonical") == 1),
                None,
            )
            if not canon_tx:
                continue
            tx_id = canon_tx["id"]
            seq_obj = _get_json(f"https://rest.ensembl.org/sequence/id/{tx_id}?type=cds", timeout=30)
            transcripts[g] = {
                "ensembl_gene_id": lookup["id"],
                "transcript_id": tx_id,
                "assembly": lookup.get("assembly_name", "GRCh38"),
                "cds_length": len(seq_obj["seq"]),
                "cds": seq_obj["seq"],
            }
        except Exception as exc:
            print(f"      [warn] Ensembl CDS failed for {g}: {exc}")

    # Fetch real TP53 coding orthologs across vertebrates for conservation & phylogeny
    orthologs: dict[str, str] = {}
    if "TP53" in transcripts:
        try:
            hom = _get_json(
                f"https://rest.ensembl.org/homology/id/human/{transcripts['TP53']['ensembl_gene_id']}?type=orthologues;sequence=cdna",
                timeout=45,
            )
            wanted = {"mus_musculus": "mouse", "rattus_norvegicus": "rat", "danio_rerio": "zebrafish", "bos_taurus": "cow", "gallus_gallus": "chicken"}
            orthologs["human"] = transcripts["TP53"]["cds"][:300]
            for h in hom.get("data", [{}])[0].get("homologies", []):
                sp = h.get("target", {}).get("species", "")
                if sp in wanted and wanted[sp] not in orthologs:
                    seq = h.get("target", {}).get("seq", "")
                    if len(seq) >= 300:
                        orthologs[wanted[sp]] = seq[:300]
        except Exception as exc:
            print(f"      [warn] Ensembl TP53 orthologs failed: {exc}")

    out = RAW_DIR / "ensembl_human_cds.json"
    out.write_text(
        json.dumps({"source": "Ensembl REST API (GRCh38)", "transcripts": transcripts, "tp53_orthologs_300bp": orthologs}, indent=2),
        encoding="utf-8",
    )
    print(f"      Saved {len(transcripts)} canonical CDS + {len(orthologs)} TP53 orthologs -> {out.name}")
    return {"n_transcripts": len(transcripts), "n_orthologs": len(orthologs)}


def download_clinvar_variants() -> dict[str, Any]:
    """Fetch real ClinVar germline/pathogenic/benign variant summaries via NCBI E-utilities."""
    print("[5/5] Downloading NCBI ClinVar variant records (KRAS, TP53, BRAF, BRCA1, PTEN)...")
    records: list[dict[str, Any]] = []
    for gene in ("KRAS", "TP53", "BRAF", "BRCA1", "PTEN"):
        try:
            term = urllib.parse.quote(
                f'{gene}[gene] AND "single nucleotide variant"[mol_type] AND '
                f'("pathogenic"[clinsig] OR "likely benign"[clinsig] OR "benign"[clinsig])'
            )
            esearch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&term={term}&retmax=25&retmode=json"
            s = _get_json(esearch_url, timeout=30)
            ids = s.get("esearchresult", {}).get("idlist", [])
            if not ids:
                continue
            esum_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=clinvar&id={','.join(ids)}&retmode=json"
            res = _get_json(esum_url, timeout=30).get("result", {})
            for uid in ids:
                item = res.get(uid)
                if not isinstance(item, dict):
                    continue
                germline = item.get("germline_classification", {})
                sig = germline.get("description") or item.get("clinical_significance", {}).get("description", "")
                title = item.get("title", "")
                if not sig or not title:
                    continue
                mol_cons = item.get("molecular_consequence_list", [])
                records.append(
                    {
                        "clinvar_uid": uid,
                        "gene": gene,
                        "title": title,
                        "clinical_significance": sig,
                        "molecular_consequences": mol_cons,
                    }
                )
        except Exception as exc:
            print(f"      [warn] ClinVar failed for {gene}: {exc}")

    out = RAW_DIR / "clinvar_variants_sample.json"
    out.write_text(
        json.dumps(
            {
                "source": "NCBI ClinVar E-utilities (NOTE: clinical significance != general biological impact)",
                "variants": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"      Saved {len(records)} ClinVar records -> {out.name}")
    return {"n_clinvar": len(records)}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name, fn in (
        ("uniprot_string", download_uniprot_and_string),
        ("bigg_ecoli_core", download_bigg_ecoli_core),
        ("ensembl", download_ensembl_cds_and_orthologs),
        ("clinvar", download_clinvar_variants),
    ):
        try:
            summary[name] = fn()
        except Exception as exc:
            print(f"[ERROR] {name}: {exc}")
            summary[name] = {"error": str(exc)}
    (RAW_DIR / "download_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
