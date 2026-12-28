"""Expand ASCLEPIA real-world benchmark datasets across all scales (open-access public APIs).

1. UniProtKB + STRING v12: ~220 reviewed human Swiss-Prot proteins across 10 pathway modules + PPIs.
2. RCSB PDB: Real X-ray crystal structures (KRAS 4OBE, TP53 1TUP, BRAF 4MNF, EGFR 1M17).
3. BiGG Models: Human genome-scale metabolic model RECON1 (3,741 rxns, 1,905 genes) or iJO1366.
4. NCBI ClinVar: Expanded real SNVs across 12 canonical genes (balanced pathogenic/benign).
5. cBioPortal TCGA-BRCA: Expanded real matched 3-omics cohort (up to 600 matched tumors, 80+ genes).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "real_world"
PDB_DIR = RAW_DIR / "pdb"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PDB_DIR.mkdir(parents=True, exist_ok=True)

# 220+ canonical human genes spanning 10 functional modules for rich PPI & multi-omics training
EXPANDED_HUMAN_GENES = [
    # 1. RTK / MAPK / RAS
    "EGFR", "ERBB2", "ERBB3", "MET", "FGFR1", "FGFR2", "PDGFRA", "KIT", "ALK", "RET",
    "EGF", "GRB2", "SHC1", "SOS1", "KRAS", "HRAS", "NRAS", "ARAF", "BRAF", "RAF1",
    "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "MAPK8", "MAPK14", "DUSP6", "DUSP1", "SPRY2", "NF1",
    "MYC", "FOS", "JUN", "ELK1", "ETS1", "ATF2",
    # 2. PI3K / AKT / mTOR
    "PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1", "PIK3R2", "PTEN", "INPP4B", "PDPK1", "AKT1", "AKT2",
    "AKT3", "MTOR", "RPTOR", "RICTOR", "MLST8", "TSC1", "TSC2", "RHEB", "RPS6KB1", "RPS6",
    "EIF4EBP1", "EIF4E", "FOXO1", "FOXO3", "GSK3B", "GSK3A", "BAD", "ULK1",
    # 3. p53 / Cell cycle / Checkpoints
    "TP53", "TP63", "TP73", "MDM2", "MDM4", "ATM", "ATR", "ATRIP", "CHEK1", "CHEK2",
    "CDKN1A", "CDKN1B", "CDKN2A", "CDKN2B", "RB1", "RBL1", "RBL2",
    "CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "CDK9", "CCNA2", "CCNB1", "CCND1", "CCND2", "CCNE1",
    "E2F1", "E2F2", "E2F3", "PLK1", "AURKA", "AURKB", "BUB1", "MAD2L1", "CDC20",
    # 4. Apoptosis
    "BAX", "BAK1", "BCL2", "BCL2L1", "MCL1", "BID", "BIM", "BCL2L11", "PUMA", "BBC3", "PMAIP1",
    "CASP3", "CASP7", "CASP8", "CASP9", "APAF1", "CYCS", "XIAP", "BIRC5", "FAS", "FASLG", "FADD",
    # 5. DNA damage response / HR / NHEJ / MMR
    "BRCA1", "BRCA2", "RAD51", "RAD51C", "RAD51D", "PALB2", "BARD1", "PARP1", "PARP2", "XRCC1",
    "XRCC4", "XRCC5", "XRCC6", "PRKDC", "LIG4", "MRE11", "RAD50", "NBN", "MLH1", "MSH2", "MSH6",
    "PMS2", "ERCC1", "XPA", "FANCA", "FANCD2",
    # 6. JAK / STAT / Immune signaling
    "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT2", "STAT3", "STAT4", "STAT5A", "STAT5B", "STAT6",
    "SOCS1", "SOCS3", "IL6", "IL6R", "IFNG", "IFNGR1", "TNF", "TNFRSF1A", "NFKB1", "RELA", "IKBKB",
    "IKBKG", "NFKBIA", "PDCD1", "CD274", "CTLA4", "CD80", "CD86", "LCK", "ZAP70", "SYK",
    # 7. Wnt / Notch / TGF-beta
    "CTNNB1", "APC", "AXIN1", "AXIN2", "DVL1", "LRP6", "WNT3A", "NOTCH1", "NOTCH2", "DLL1",
    "TGFB1", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "SMAD7",
    # 8. Central metabolism / Hypoxia
    "HK1", "HK2", "GPI", "PFKM", "PFKP", "ALDOA", "GAPDH", "PGK1", "ENO1", "PKM", "LDHA", "LDHB",
    "PDHA1", "PDHB", "DLAT", "CS", "ACO2", "IDH1", "IDH2", "OGDH", "SDHA", "SDHB", "FH", "MDH2",
    "G6PD", "GLS", "FASN", "ACLY", "HIF1A", "VHL", "EPAS1", "VEGFA", "KDR",
    # 9. Chromatin / Transcription
    "EP300", "CREBBP", "SMARCA4", "ARID1A", "KMT2D", "EZH2", "SUZ12", "HDAC1", "HDAC2", "DNMT1",
    "DNMT3A", "DNMT3B", "BRD4", "CTCF", "SETD2", "SP1",
]


def _get_json(url: str, timeout: int = 45) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_expanded_uniprot_string() -> dict[str, Any]:
    print("[1/5] Expanding UniProtKB Swiss-Prot + STRING v12 human panel...", flush=True)
    # Query in two batches to keep URL length safe
    genes = sorted(set(EXPANDED_HUMAN_GENES))
    proteins: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i in range(0, len(genes), 70):
        chunk = genes[i : i + 70]
        q = " OR ".join(f"gene_exact:{g}" for g in chunk)
        params = urllib.parse.urlencode(
            {
                "query": f"({q}) AND organism_id:9606 AND reviewed:true",
                "format": "json",
                "size": 150,
                "fields": "accession,gene_primary,protein_name,sequence,length,cc_pathway",
            }
        )
        data = _get_json(f"https://rest.uniprot.org/uniprotkb/search?{params}", timeout=60)
        for entry in data.get("results", []):
            gs = entry.get("genes", [])
            sym = gs[0].get("geneName", {}).get("value") if gs else None
            if not sym or sym in seen:
                continue
            seq = entry.get("sequence", {}).get("value", "")
            if len(seq) < 30:
                continue
            seen.add(sym)
            proteins.append(
                {
                    "protein_id": entry["primaryAccession"],
                    "gene_symbol": sym,
                    "length": len(seq),
                    "sequence": seq,
                    "protein_name": entry.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", sym),
                }
            )
    out_up = RAW_DIR / "uniprot_human_expanded.json"
    out_up.write_text(json.dumps({"source": "UniProtKB Swiss-Prot", "proteins": proteins}), encoding="utf-8")

    gene_to_up = {p["gene_symbol"]: p["protein_id"] for p in proteins}
    # Fetch STRING v12 via POST to avoid URL length cap
    body = urllib.parse.urlencode(
        {
            "identifiers": "\r".join(sorted(gene_to_up.keys())),
            "species": 9606,
            "required_score": 700,
            "caller_identity": "asclepia_research",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://string-db.org/api/json/network",
        data=body,
        headers={"User-Agent": "ASCLEPIA-Research/1.0", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw_edges = json.loads(resp.read().decode("utf-8"))
    edges: list[dict[str, Any]] = []
    seen_e: set[tuple[str, str]] = set()
    for e in raw_edges:
        ga, gb = e.get("preferredName_A", ""), e.get("preferredName_B", "")
        if ga in gene_to_up and gb in gene_to_up and ga != gb:
            ua, ub = gene_to_up[ga], gene_to_up[gb]
            pair = (min(ua, ub), max(ua, ub))
            if pair not in seen_e:
                seen_e.add(pair)
                edges.append(
                    {
                        "source_uniprot": ua,
                        "target_uniprot": ub,
                        "source_gene": ga,
                        "target_gene": gb,
                        "combined_score": float(e.get("score", 0.7)),
                        "escore": float(e.get("escore", 0.0)),
                    }
                )
    out_st = RAW_DIR / "string_human_expanded_700.json"
    out_st.write_text(json.dumps({"source": "STRING v12 (score>=700)", "edges": edges}), encoding="utf-8")
    print(f"      Saved {len(proteins)} proteins & {len(edges)} unique PPI edges!", flush=True)
    return {"n_proteins": len(proteins), "n_edges": len(edges)}


def download_pdb_structures() -> dict[str, Any]:
    print("[2/5] Downloading real X-ray crystal structures from RCSB PDB...", flush=True)
    pdbs = {"KRAS": "4OBE", "TP53": "1TUP", "BRAF": "4MNF", "EGFR": "1M17"}
    saved: dict[str, int] = {}
    for gene, pdb_id in pdbs.items():
        try:
            url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
            req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            dest = PDB_DIR / f"{gene}_{pdb_id}.pdb"
            dest.write_bytes(data)
            saved[f"{gene}_{pdb_id}"] = len(data)
        except Exception as exc:
            print(f"      [warn] {pdb_id}: {exc}", flush=True)
    print(f"      Saved {len(saved)} real PDB structures!", flush=True)
    return saved


def download_bigg_recon1() -> dict[str, Any]:
    print("[3/5] Downloading human genome-scale metabolic model RECON1 from BiGG...", flush=True)
    url = "http://bigg.ucsd.edu/api/v2/models/RECON1/download"
    data = _get_json(url, timeout=90)
    out = RAW_DIR / "bigg_RECON1.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    info = {"n_reactions": len(data.get("reactions", [])), "n_metabolites": len(data.get("metabolites", [])), "n_genes": len(data.get("genes", []))}
    print(f"      Saved RECON1: {info}", flush=True)
    return info


def download_expanded_clinvar() -> dict[str, Any]:
    print("[4/5] Expanding NCBI ClinVar SNV dataset across 12 genes...", flush=True)
    genes = ["KRAS", "TP53", "BRAF", "BRCA1", "BRCA2", "PTEN", "PIK3CA", "EGFR", "APC", "MLH1", "MSH2", "RB1"]
    records: list[dict[str, Any]] = []
    for g in genes:
        for sig_group in ("pathogenic", "benign"):
            try:
                term = urllib.parse.quote(
                    f'{g}[gene] AND "single nucleotide variant"[mol_type] AND "{sig_group}"[clinsig]'
                )
                es = _get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&term={term}&retmax=40&retmode=json", timeout=30)
                ids = es.get("esearchresult", {}).get("idlist", [])
                if not ids:
                    continue
                esum = _get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=clinvar&id={','.join(ids)}&retmode=json", timeout=30).get("result", {})
                for uid in ids:
                    item = esum.get(uid)
                    if not isinstance(item, dict):
                        continue
                    sig = item.get("germline_classification", {}).get("description") or item.get("clinical_significance", {}).get("description", "")
                    title = item.get("title", "")
                    if sig and title:
                        records.append(
                            {
                                "clinvar_uid": uid,
                                "gene": g,
                                "title": title,
                                "clinical_significance": sig,
                                "molecular_consequences": item.get("molecular_consequence_list", []),
                            }
                        )
            except Exception as exc:
                print(f"      [warn] ClinVar {g}/{sig_group}: {exc}", flush=True)
    out = RAW_DIR / "clinvar_expanded.json"
    out.write_text(json.dumps({"source": "NCBI ClinVar E-utilities (balanced pathogenic/benign query)", "variants": records}), encoding="utf-8")
    print(f"      Saved {len(records)} ClinVar records!", flush=True)
    return {"n_clinvar": len(records)}


def download_expanded_tcga_brca() -> dict[str, Any]:
    print("[5/5] Expanding matched TCGA-BRCA PanCancer Atlas 3-omics cohort...", flush=True)
    base = "https://www.cbioportal.org/api"
    study = "brca_tcga_pan_can_atlas_2018"
    mrna_pid = f"{study}_rna_seq_v2_mrna_median_all_sample_Zscores"
    rppa_pid = f"{study}_rppa_Zscores"
    cna_pid = f"{study}_gistic"
    genes = sorted(set(EXPANDED_HUMAN_GENES[:120]))

    entrez_map: dict[int, str] = {}
    req_g = urllib.request.Request(
        f"{base}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
        data=json.dumps(genes).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ASCLEPIA-Research/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req_g, timeout=30) as resp:
        for r in json.loads(resp.read().decode("utf-8")):
            entrez_map[int(r["entrezGeneId"])] = r["hugoGeneSymbol"]
    entrez_ids = sorted(entrez_map.keys())

    sample_lists = _get_json(f"{base}/studies/{study}/sample-lists", timeout=30)
    sl_3way = next((s["sampleListId"] for s in sample_lists if s["sampleListId"].endswith("_3way_complete")), f"{study}_all")
    sample_ids = _get_json(f"{base}/sample-lists/{sl_3way}", timeout=30).get("sampleIds", [])[:600]

    def _fetch(pid: str) -> dict[str, dict[str, float]]:
        req = urllib.request.Request(
            f"{base}/molecular-profiles/{pid}/molecular-data/fetch",
            data=json.dumps({"entrezGeneIds": entrez_ids, "sampleIds": sample_ids}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ASCLEPIA-Research/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        mat: dict[str, dict[str, float]] = {}
        for r in rows:
            sid, gid, val = r.get("sampleId"), int(r.get("entrezGeneId", -1)), r.get("value")
            if sid and gid in entrez_map and val is not None:
                mat.setdefault(sid, {})[entrez_map[gid]] = float(val)
        return mat

    mrna, rppa, cna = _fetch(mrna_pid), _fetch(rppa_pid), _fetch(cna_pid)
    clin = _get_json(f"{base}/studies/{study}/clinical-data?clinicalDataType=PATIENT&attributeId=SUBTYPE&projection=SUMMARY", timeout=30)
    sub_map = {c["patientId"]: c["value"] for c in clin}
    matched = sorted(set(mrna) & set(rppa) & set(cna))
    mg = sorted(g for g in entrez_map.values() if sum(g in mrna[s] for s in matched) >= 0.7 * len(matched))
    rg = sorted(g for g in entrez_map.values() if sum(g in rppa[s] for s in matched) >= 0.7 * len(matched))
    cg = sorted(g for g in entrez_map.values() if sum(g in cna[s] for s in matched) >= 0.7 * len(matched))

    def _build(dm: dict[str, dict[str, float]], cols: list[str]) -> list[list[float | None]]:
        return [[dm[s].get(g) for g in cols] for s in matched]

    out = RAW_DIR / "tcga_brca_expanded_multiomics.json"
    out.write_text(
        json.dumps(
            {
                "source": f"cBioPortal TCGA PanCancer Atlas ({study})",
                "n_samples": len(matched),
                "sample_ids": matched,
                "subtypes": [sub_map.get(s[:12], "Unknown") for s in matched],
                "feature_names": {"transcriptomics": mg, "proteomics": rg, "genomics": cg},
                "matrices": {"transcriptomics": _build(mrna, mg), "proteomics": _build(rppa, rg), "genomics": _build(cna, cg)},
            }
        ),
        encoding="utf-8",
    )
    info = {"n_samples": len(matched), "mrna": len(mg), "rppa": len(rg), "cna": len(cg)}
    print(f"      Saved expanded TCGA-BRCA: {info}", flush=True)
    return info


def main() -> None:
    summary: dict[str, Any] = {}
    for k, fn in (
        ("uniprot_string_expanded", download_expanded_uniprot_string),
        ("rcsb_pdb", download_pdb_structures),
        ("bigg_recon1", download_bigg_recon1),
        ("clinvar_expanded", download_expanded_clinvar),
        ("tcga_brca_expanded", download_expanded_tcga_brca),
    ):
        try:
            summary[k] = fn()
        except Exception as exc:
            print(f"[ERROR] {k}: {exc}", flush=True)
            summary[k] = {"error": str(exc)}
    (RAW_DIR / "expanded_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFINAL SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
