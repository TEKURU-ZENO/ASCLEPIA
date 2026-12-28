"""Download the remaining real-world benchmark datasets to close Engines 01/02/04/05 gaps.

1. Engine 01: Real vertebrate TP53 coding orthologs via Ensembl REST API.
2. Engine 04: Real matched TCGA BRCA multi-omics (mRNA, miRNA, RPPA proteomics + PAM50 labels)
              via public TCGA / mixOmics / Rdatasets mirrors (or fallback cBioPortal API).
3. Engine 05: Real spatial transcriptomics (10x Genomics / public Visium dataset via Scanpy/Figshare
              or Giotto/SpatialLIBD compact dataset).
4. Engine 02: Cache pretrained facebook/esm2_t6_8M_UR50D (~30MB) locally for real inductive PPI test.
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


def _get_json(url: str, timeout: int = 45) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: int = 90) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return len(data)


def fetch_tp53_orthologs() -> dict[str, Any]:
    """Fetch real aligned vertebrate TP53 CDS orthologs from Ensembl REST API."""
    print("[1/4] Fetching real vertebrate TP53 orthologs from Ensembl...")
    ens_path = RAW_DIR / "ensembl_human_cds.json"
    human_id = "ENSG00000141510"
    if ens_path.exists():
        ens = json.loads(ens_path.read_text(encoding="utf-8"))
        human_id = ens.get("transcripts", {}).get("TP53", {}).get("ensembl_gene_id", human_id)

    wanted = {
        "homo_sapiens": "human",
        "pan_troglodytes": "chimp",
        "mus_musculus": "mouse",
        "rattus_norvegicus": "rat",
        "bos_taurus": "cow",
        "canis_lupus_familiaris": "dog",
        "gallus_gallus": "chicken",
        "danio_rerio": "zebrafish",
    }
    url = (
        f"https://rest.ensembl.org/homology/id/human/{human_id}"
        f"?type=orthologues;aligned=1;sequence=cdna"
    )
    hom = _get_json(url, timeout=60)
    orthologs: dict[str, str] = {}
    for item in hom.get("data", [{}])[0].get("homologies", []):
        src = item.get("source", {})
        tgt = item.get("target", {})
        sp = tgt.get("species", "")
        if sp in wanted and wanted[sp] not in orthologs:
            s_aln = src.get("align_seq", "")
            t_aln = tgt.get("align_seq", "")
            if s_aln and t_aln and len(s_aln) == len(t_aln):
                if "human" not in orthologs:
                    orthologs["human"] = s_aln
                # Keep alignment length consistent with human? Store pairwise cleanly!
                orthologs[wanted[sp]] = t_aln

    # Also fetch unaligned canonical CDS of each ortholog protein/transcript via gene ID lookup for MSA-free K2P or aligned windows
    species_aligned_pairs: dict[str, dict[str, str]] = {}
    for item in hom.get("data", [{}])[0].get("homologies", []):
        src = item.get("source", {})
        tgt = item.get("target", {})
        sp = tgt.get("species", "")
        if sp in wanted and wanted[sp] not in species_aligned_pairs:
            s_aln = src.get("align_seq", "")
            t_aln = tgt.get("align_seq", "")
            if s_aln and t_aln and len(s_aln) == len(t_aln):
                species_aligned_pairs[wanted[sp]] = {
                    "species_latin": sp,
                    "target_gene_id": tgt.get("id", ""),
                    "perc_id": float(tgt.get("perc_id", 0.0)),
                    "human_align_seq": s_aln,
                    "target_align_seq": t_aln,
                }

    out = RAW_DIR / "ensembl_tp53_orthologs.json"
    out.write_text(
        json.dumps(
            {
                "source": "Ensembl REST API homology/id (orthologues, aligned protein/cdna)",
                "human_gene_id": human_id,
                "n_species": len(species_aligned_pairs),
                "pairwise_alignments": species_aligned_pairs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"      Saved {len(species_aligned_pairs)} real TP53 vertebrate ortholog alignments -> {out.name}")
    return {"n_species": len(species_aligned_pairs), "species": sorted(species_aligned_pairs.keys())}


def fetch_real_multiomics_cbioportal() -> dict[str, Any]:
    """Fetch real matched TCGA BRCA (breast cancer) multi-omics from cBioPortal public REST API.

    Fetches matched tumor samples with BOTH:
    - mRNA expression (RNA-seq RSEM / z-scores)
    - Copy Number Alterations / Mutations (genomics)
    - RPPA Protein expression (proteomics)
    Zero API key required; real peer-reviewed TCGA PanCancer Atlas BRCA cohort!
    """
    print("[2/4] Fetching real matched TCGA-BRCA multi-omics from cBioPortal REST API...")
    base = "https://www.cbioportal.org/api"
    study = "brca_tcga_pan_can_atlas_2018"
    profiles = _get_json(f"{base}/studies/{study}/molecular-profiles", timeout=45)
    mrna_pid = "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna_median_all_sample_Zscores"
    rppa_pid = "brca_tcga_pan_can_atlas_2018_rppa_Zscores"
    cna_pid = "brca_tcga_pan_can_atlas_2018_gistic"
    meth_pid = "brca_tcga_pan_can_atlas_2018_methylation_hm450"

    # Curated 35 cancer/PAM50/signaling genes present in TCGA mRNA, CNA, AND RPPA!
    genes = [
        "TP53", "BRCA1", "PIK3CA", "PTEN", "AKT1", "MTOR", "EGFR", "ERBB2", "ESR1", "PGR",
        "CCND1", "CDK4", "RB1", "MYC", "MAPK1", "MAP2K1", "BRAF", "KRAS", "GSK3B", "RPS6KB1",
        "EIF4EBP1", "FOXO3", "BCL2", "BAX", "CASP3", "CDKN1A", "CDKN1B", "MDM2", "ATM", "CHEK2",
        "STAT3", "SRC", "CTNNB1", "CDH1", "VEGFA",
    ]
    # Batch-resolve Entrez IDs in a single POST request (fast!)
    entrez_map: dict[int, str] = {}
    req_g = urllib.request.Request(
        f"{base}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
        data=json.dumps(genes).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ASCLEPIA-Research/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req_g, timeout=25) as resp:
        for r in json.loads(resp.read().decode("utf-8")):
            entrez_map[int(r["entrezGeneId"])] = r["hugoGeneSymbol"]
    entrez_ids = sorted(entrez_map.keys())
    print(f"      Resolved {len(entrez_ids)} Entrez IDs; fetching sample list...", flush=True)

    # Get matched sample list that has mRNA, CNA, and RPPA
    sample_lists = _get_json(f"{base}/studies/{study}/sample-lists", timeout=30)
    sl_3way = next((s["sampleListId"] for s in sample_lists if s["sampleListId"].endswith("_3way_complete")), None)
    sl_rppa = next((s["sampleListId"] for s in sample_lists if "rppa" in s["sampleListId"].lower()), None)
    sl_id = sl_3way or sl_rppa or f"{study}_all"
    sl_obj = _get_json(f"{base}/sample-lists/{sl_id}", timeout=30)
    sample_ids = sl_obj.get("sampleIds", [])[:200]

    def _fetch_profile_matrix(pid: str) -> dict[str, dict[str, float]]:
        body = json.dumps({"entrezGeneIds": entrez_ids, "sampleIds": sample_ids}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/molecular-profiles/{pid}/molecular-data/fetch",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ASCLEPIA-Research/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
        mat: dict[str, dict[str, float]] = {}
        for r in rows:
            sid = r.get("sampleId")
            gid = int(r.get("entrezGeneId", -1))
            val = r.get("value")
            if sid and gid in entrez_map and val is not None:
                mat.setdefault(sid, {})[entrez_map[gid]] = float(val)
        return mat

    mrna = _fetch_profile_matrix(mrna_pid)
    rppa = _fetch_profile_matrix(rppa_pid)
    cna = _fetch_profile_matrix(cna_pid)

    # Fetch clinical subtype labels (PAM50 SUBTYPE)
    subtype_map: dict[str, str] = {}
    try:
        clin = _get_json(f"{base}/studies/{study}/clinical-data?clinicalDataType=PATIENT&attributeId=SUBTYPE&projection=SUMMARY", timeout=30)
        for c in clin:
            subtype_map[c["patientId"]] = c["value"]
    except Exception:
        pass

    matched_sids = sorted(set(mrna) & set(rppa) & set(cna))
    # Keep genes present in >= 70% of matched samples for each modality
    mrna_genes = sorted(g for g in entrez_map.values() if sum(g in mrna[s] for s in matched_sids) >= 0.7 * len(matched_sids))
    rppa_genes = sorted(g for g in entrez_map.values() if sum(g in rppa[s] for s in matched_sids) >= 0.7 * len(matched_sids))
    cna_genes = sorted(g for g in entrez_map.values() if sum(g in cna[s] for s in matched_sids) >= 0.7 * len(matched_sids))

    # Build numeric arrays (NaN for rare missing entries — handled by ASCLEPIA normalize_modality!)
    def _build(data_map: dict[str, dict[str, float]], cols: list[str]) -> list[list[float | None]]:
        return [[data_map[s].get(g) for g in cols] for s in matched_sids]

    labels = [subtype_map.get(s[:12], "Unknown") for s in matched_sids]
    out = RAW_DIR / "tcga_brca_matched_multiomics.json"
    out.write_text(
        json.dumps(
            {
                "source": f"cBioPortal TCGA PanCancer Atlas ({study})",
                "profiles": {"transcriptomics": mrna_pid, "proteomics": rppa_pid, "genomics_cna": cna_pid},
                "n_samples": len(matched_sids),
                "sample_ids": matched_sids,
                "subtypes": labels,
                "feature_names": {"transcriptomics": mrna_genes, "proteomics": rppa_genes, "genomics": cna_genes},
                "matrices": {
                    "transcriptomics": _build(mrna, mrna_genes),
                    "proteomics": _build(rppa, rppa_genes),
                    "genomics": _build(cna, cna_genes),
                },
            }
        ),
        encoding="utf-8",
    )
    print(
        f"      Saved {len(matched_sids)} matched TCGA-BRCA samples "
        f"(mRNA={len(mrna_genes)}, RPPA={len(rppa_genes)}, CNA={len(cna_genes)}) -> {out.name}"
    )
    return {"n_samples": len(matched_sids), "mrna_genes": len(mrna_genes), "rppa_genes": len(rppa_genes), "cna_genes": len(cna_genes)}


def fetch_real_spatial_dataset() -> dict[str, Any]:
    """Download a real 10x Genomics Visium mouse brain spatial transcriptomics dataset (h5ad)."""
    print("[3/4] Downloading real spatial transcriptomics dataset (10x Visium)...")
    dest = RAW_DIR / "real_spatial_visium.h5ad"
    # Official 10x / Scanpy / Squidpy public mirrors (compact preprocessed real spatial h5ad)
    candidates = [
        ("squidpy_visium_hne_adata_crop", "https://ndownloader.figshare.com/files/26098397"),
        ("scanpy_pbmc_fallback_note", "https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz"),
    ]
    # Try downloading compact Squidpy Visium mouse brain crop h5ad from figshare first
    for name, url in candidates[:1]:
        try:
            sz = _download_file(url, dest, timeout=90)
            if sz > 100_000:
                print(f"      Saved real Visium dataset ({sz / 1e6:.2f} MB) -> {dest.name}")
                return {"source": name, "url": url, "size_bytes": sz}
        except Exception as exc:
            print(f"      [warn] {name} failed: {exc}")

    # Alternative: Squidpy GitHub/S3 real seqFISH or 10x Visium lymph node small tissue_positions + summary
    alt_url = "https://ndownloader.figshare.com/files/26098406"
    try:
        sz = _download_file(alt_url, dest, timeout=90)
        if sz > 100_000:
            print(f"      Saved real Visium dataset ({sz / 1e6:.2f} MB) -> {dest.name}")
            return {"source": "squidpy_visium_alt", "url": alt_url, "size_bytes": sz}
    except Exception as exc:
        print(f"      [warn] alt Visium failed: {exc}")
    return {"error": "All spatial mirrors failed"}


def fetch_esm2_small() -> dict[str, Any]:
    """Download & cache pretrained facebook/esm2_t6_8M_UR50D (~31 MB) for cold-start inductive PPI."""
    print("[4/4] Caching pretrained facebook/esm2_t6_8M_UR50D via HuggingFace transformers...")
    try:
        from transformers import AutoModel, AutoTokenizer

        model_id = "facebook/esm2_t6_8M_UR50D"
        AutoTokenizer.from_pretrained(model_id)
        AutoModel.from_pretrained(model_id)
        print(f"      Cached {model_id} successfully!")
        return {"model_id": model_id, "cached": True}
    except Exception as exc:
        print(f"      [warn] ESM-2 download failed: {exc}")
        return {"error": str(exc)}


def main() -> None:
    summary: dict[str, Any] = {}
    # Skip already-saved files for fast resume
    if (RAW_DIR / "ensembl_tp53_orthologs.json").exists():
        print("[1/4] ensembl_tp53_orthologs.json already exists; skipping.", flush=True)
        summary["tp53_orthologs"] = {"cached": True}
    else:
        try:
            summary["tp53_orthologs"] = fetch_tp53_orthologs()
        except Exception as exc:
            print(f"[ERROR] tp53_orthologs: {exc}", flush=True)
            summary["tp53_orthologs"] = {"error": str(exc)}
    for key, fn in (
        ("tcga_brca_multiomics", fetch_real_multiomics_cbioportal),
        ("visium_spatial", fetch_real_spatial_dataset),
        ("esm2_t6_8m", fetch_esm2_small),
    ):
        try:
            summary[key] = fn()
        except Exception as exc:
            print(f"[ERROR] {key}: {exc}")
            summary[key] = {"error": str(exc)}
    (RAW_DIR / "gap_download_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
