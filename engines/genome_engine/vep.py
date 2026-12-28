"""Ensembl VEP REST API client with local caching and offline-safe structured fallback.

Supports reference-grade GRCh38 transcript consequence, SIFT, PolyPhen, canonical
transcript selection, and splice-region annotation via https://rest.ensembl.org.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "real_world" / "vep_cache"


class EnsemblVEPClient:
    """Query Ensembl VEP REST API for HGVS or genomic variants with disk caching."""

    BASE_URL = "https://rest.ensembl.org/vep/human"

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR, timeout: int = 25) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout

    def _cache_file(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        return self.cache_dir / f"vep_{h}.json"

    def annotate_hgvs(self, hgvs: str, *, use_cache: bool = True, allow_network: bool = True) -> dict[str, Any]:
        """Annotate an HGVS expression (e.g. ``KRAS:c.35G>A`` or ``9:g.133257521G>A``)."""
        cfile = self._cache_file(hgvs)
        if use_cache and cfile.exists():
            data = json.loads(cfile.read_text(encoding="utf-8"))
            return {"source": "ensembl_vep_rest_cached", "hgvs": hgvs, "offline_fallback": False, **data}

        if not allow_network:
            return {"source": "offline_no_cache", "hgvs": hgvs, "offline_fallback": True, "transcript_consequences": []}

        encoded = urllib.parse.quote(hgvs, safe="")
        url = f"{self.BASE_URL}/hgvs/{encoded}?content-type=application/json"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ASCLEPIA-Research/3.1", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_list = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {
                "source": "ensembl_vep_rest_error",
                "hgvs": hgvs,
                "offline_fallback": True,
                "error": str(exc),
                "transcript_consequences": [],
            }

        parsed = self._parse_response(raw_list)
        if use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        return {"source": "ensembl_vep_rest_live", "hgvs": hgvs, "offline_fallback": False, **parsed}

    @staticmethod
    def _parse_response(raw_list: list[dict[str, Any]]) -> dict[str, Any]:
        if not raw_list:
            return {"most_severe_consequence": None, "assembly_name": "GRCh38", "transcript_consequences": []}
        entry = raw_list[0]
        tcs: list[dict[str, Any]] = []
        for tc in entry.get("transcript_consequences", []):
            tcs.append(
                {
                    "gene_symbol": tc.get("gene_symbol"),
                    "gene_id": tc.get("gene_id"),
                    "transcript_id": tc.get("transcript_id"),
                    "biotype": tc.get("biotype"),
                    "consequence_terms": tc.get("consequence_terms", []),
                    "impact": tc.get("impact"),
                    "amino_acids": tc.get("amino_acids"),
                    "codons": tc.get("codons"),
                    "protein_start": tc.get("protein_start"),
                    "sift_prediction": tc.get("sift_prediction"),
                    "sift_score": tc.get("sift_score"),
                    "polyphen_prediction": tc.get("polyphen_prediction"),
                    "polyphen_score": tc.get("polyphen_score"),
                    "is_mane_select": bool(tc.get("mane_select")),
                    "is_canonical": bool(tc.get("canonical")),
                }
            )
        # Prefer MANE Select or protein_coding canonical first
        tcs.sort(
            key=lambda x: (
                not x["is_mane_select"],
                not x["is_canonical"],
                x.get("biotype") != "protein_coding",
            )
        )
        return {
            "id": entry.get("id"),
            "assembly_name": entry.get("assembly_name", "GRCh38"),
            "seq_region_name": entry.get("seq_region_name"),
            "start": entry.get("start"),
            "end": entry.get("end"),
            "allele_string": entry.get("allele_string"),
            "most_severe_consequence": entry.get("most_severe_consequence"),
            "n_transcripts": len(tcs),
            "top_transcript": tcs[0] if tcs else None,
            "transcript_consequences": tcs[:12],
        }
