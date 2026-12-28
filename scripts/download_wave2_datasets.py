"""Download Wave 2 real-world validation datasets:
1. PPI-2: ~1,000 reviewed human UniProtKB Swiss-Prot proteins + STRING v12 (physical escore & functional score).
2. Independent Cohort (P6): TCGA-LUAD PanCancer Atlas matched 3-omics (cBioPortal).
3. Human Metabolic Reference (P5): BiGG iAB_RBC_283 (curated human erythrocyte model).
4. ClinVar with review_status (star rating) metadata (P4).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "real_world"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _get_json(url: str, timeout: int = 60) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_ppi2_1000() -> dict[str, Any]:
    """Fetch 1,000 reviewed human proteins (annotation score 5) & STRING v12 edges."""
    print("[1/4] Fetching PPI-2 (~1,000 reviewed human Swiss-Prot proteins)...", flush=True)
    # Query reviewed human proteins with highest annotation score (5/5) & length 80..1200
    params = urllib.parse.urlencode(
        {
            "query": "organism_id:9606 AND reviewed:true AND annotation_score:5 AND length:[80 TO 1200]",
            "format": "json",
            "size": 500,
            "fields": "accession,gene_primary,sequence,length",
        }
    )
    proteins: list[dict[str, Any]] = []
    seen_genes: set[str] = set()
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    for page in range(2):
        req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            link_hdr = resp.headers.get("Link", "")
            data = json.loads(resp.read().decode("utf-8"))
        for entry in data.get("results", []):
            gs = entry.get("genes", [])
            sym = gs[0].get("geneName", {}).get("value") if gs else None
            if not sym or sym in seen_genes:
                continue
            seq = entry.get("sequence", {}).get("value", "")
            if len(seq) < 80:
                continue
            seen_genes.add(sym)
            proteins.append({"protein_id": entry["primaryAccession"], "gene_symbol": sym, "length": len(seq), "sequence": seq})
        # Extract next cursor link
        if 'rel="next"' in link_hdr:
            url = link_hdr.split("<", 1)[1].split(">", 1)[0]
        else:
            break

    out_up = RAW_DIR / "uniprot_human_ppi2.json"
    out_up.write_text(json.dumps({"source": "UniProtKB Swiss-Prot (annotation_score:5, len 80-1200)", "proteins": proteins}), encoding="utf-8")

    # Fetch STRING v12 network via POST (in 2 chunks if needed)
    gene_to_up = {p["gene_symbol"]: p["protein_id"] for p in proteins}
    glist = sorted(gene_to_up.keys())
    body = urllib.parse.urlencode(
        {"identifiers": "\r".join(glist), "species": 9606, "required_score": 700, "caller_identity": "asclepia_ppi2"}
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://string-db.org/api/json/network",
        data=body,
        headers={"User-Agent": "ASCLEPIA-Research/1.0", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw_edges = json.loads(resp.read().decode("utf-8"))
    edges, seen_e = [], set()
    phys_count = 0
    for e in raw_edges:
        ga, gb = e.get("preferredName_A", ""), e.get("preferredName_B", "")
        if ga in gene_to_up and gb in gene_to_up and ga != gb:
            ua, ub = gene_to_up[ga], gene_to_up[gb]
            pair = (min(ua, ub), max(ua, ub))
            if pair not in seen_e:
                seen_e.add(pair)
                escore = float(e.get("escore", 0.0))
                if escore >= 0.4:
                    phys_count += 1
                edges.append(
                    {
                        "source_uniprot": ua,
                        "target_uniprot": ub,
                        "source_gene": ga,
                        "target_gene": gb,
                        "combined_score": float(e.get("score", 0.7)),
                        "escore": escore,
                        "dscore": float(e.get("dscore", 0.0)),
                    }
                )
    out_st = RAW_DIR / "string_human_ppi2_700.json"
    out_st.write_text(json.dumps({"source": "STRING v12 (species=9606, combined_score>=700)", "edges": edges}), encoding="utf-8")
    print(f"      PPI-2 saved: {len(proteins)} proteins, {len(edges)} functional edges ({phys_count} escore>=0.4 physical)", flush=True)
    return {"n_proteins": len(proteins), "n_edges": len(edges), "n_physical_escore_04": phys_count}


def download_tcga_luad() -> dict[str, Any]:
    print("[2/4] Downloading independent TCGA-LUAD PanCancer Atlas 3-omics cohort...", flush=True)
    base = "https://www.cbioportal.org/api"
    study = "luad_tcga_pan_can_atlas_2018"
    mrna_pid = f"{study}_rna_seq_v2_mrna_median_all_sample_Zscores"
    rppa_pid = f"{study}_rppa_Zscores"
    cna_pid = f"{study}_gistic"
    # Shared cancer/signaling genes overlapping BRCA panel
    brca = json.loads((RAW_DIR / "tcga_brca_expanded_multiomics.json").read_text(encoding="utf-8"))
    genes = sorted(set(brca["feature_names"]["transcriptomics"]) | set(brca["feature_names"]["proteomics"]))

    req_g = urllib.request.Request(
        f"{base}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
        data=json.dumps(genes).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ASCLEPIA-Research/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req_g, timeout=30) as resp:
        entrez_map = {int(r["entrezGeneId"]): r["hugoGeneSymbol"] for r in json.loads(resp.read().decode("utf-8"))}
    entrez_ids = sorted(entrez_map.keys())
    sls = _get_json(f"{base}/studies/{study}/sample-lists", timeout=30)
    sl_id = next((s["sampleListId"] for s in sls if s["sampleListId"].endswith("_3way_complete")), f"{study}_all")
    sample_ids = _get_json(f"{base}/sample-lists/{sl_id}", timeout=30).get("sampleIds", [])[:450]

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
    matched = sorted(set(mrna) & set(rppa) & set(cna))
    mg = sorted(g for g in entrez_map.values() if sum(g in mrna[s] for s in matched) >= 0.7 * len(matched))
    rg = sorted(g for g in entrez_map.values() if sum(g in rppa[s] for s in matched) >= 0.7 * len(matched))
    cg = sorted(g for g in entrez_map.values() if sum(g in cna[s] for s in matched) >= 0.7 * len(matched))
    out = RAW_DIR / "tcga_luad_expanded_multiomics.json"
    out.write_text(
        json.dumps(
            {
                "source": f"cBioPortal TCGA PanCancer Atlas ({study})",
                "n_samples": len(matched),
                "sample_ids": matched,
                "feature_names": {"transcriptomics": mg, "proteomics": rg, "genomics": cg},
                "matrices": {
                    "transcriptomics": [[mrna[s].get(g) for g in mg] for s in matched],
                    "proteomics": [[rppa[s].get(g) for g in rg] for s in matched],
                    "genomics": [[cna[s].get(g) for g in cg] for s in matched],
                },
            }
        ),
        encoding="utf-8",
    )
    print(f"      TCGA-LUAD saved: {len(matched)} samples (mRNA={len(mg)}, RPPA={len(rg)}, CNA={len(cg)})", flush=True)
    return {"n_samples": len(matched), "mrna": len(mg), "rppa": len(rg), "cna": len(cg)}


def download_human_rbc_model() -> dict[str, Any]:
    print("[3/4] Downloading curated human erythrocyte model iAB_RBC_283 from BiGG...", flush=True)
    data = _get_json("http://bigg.ucsd.edu/api/v2/models/iAB_RBC_283/download", timeout=45)
    out = RAW_DIR / "bigg_iAB_RBC_283.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    info = {"n_reactions": len(data.get("reactions", [])), "n_metabolites": len(data.get("metabolites", [])), "n_genes": len(data.get("genes", []))}
    print(f"      iAB_RBC_283 saved: {info}", flush=True)
    return info


def download_clinvar_reviewed() -> dict[str, Any]:
    print("[4/4] Fetching ClinVar SNVs with review_status filtering metadata...", flush=True)
    genes = ["KRAS", "TP53", "BRAF", "BRCA1", "BRCA2", "PTEN", "PIK3CA", "APC", "MLH1", "MSH2"]
    records = []
    for g in genes:
        for sig in ("pathogenic", "benign"):
            term = urllib.parse.quote(f'{g}[gene] AND "single nucleotide variant"[mol_type] AND "{sig}"[clinsig]')
            es = _get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=clinvar&term={term}&retmax=30&retmode=json", timeout=30)
            ids = es.get("esearchresult", {}).get("idlist", [])
            if not ids:
                continue
            esum = _get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=clinvar&id={','.join(ids)}&retmode=json", timeout=30).get("result", {})
            for uid in ids:
                item = esum.get(uid)
                if not isinstance(item, dict):
                    continue
                gc = item.get("germline_classification", {})
                records.append(
                    {
                        "clinvar_uid": uid,
                        "gene": g,
                        "title": item.get("title", ""),
                        "clinical_significance": gc.get("description", ""),
                        "review_status": gc.get("review_status", "unknown"),
                        "molecular_consequences": item.get("molecular_consequence_list", []),
                    }
                )
    out = RAW_DIR / "clinvar_reviewed.json"
    out.write_text(json.dumps({"source": "NCBI ClinVar with germline review_status", "variants": records}), encoding="utf-8")
    print(f"      ClinVar reviewed saved: {len(records)} records", flush=True)
    return {"n_clinvar": len(records)}


def main() -> None:
    summary = {}
    for k, fn in (
        ("ppi2", download_ppi2_1000),
        ("tcga_luad", download_tcga_luad),
        ("iab_rbc_283", download_human_rbc_model),
        ("clinvar_reviewed", download_clinvar_reviewed),
    ):
        try:
            summary[k] = fn()
        except Exception as exc:
            print(f"[ERROR] {k}: {exc}", flush=True)
            summary[k] = {"error": str(exc)}
    (RAW_DIR / "wave2_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nWAVE 2 SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
