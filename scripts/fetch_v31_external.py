"""Fast fetcher with strict per-request timeouts for Ensembl VEP canonical variants & EBI IntAct."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.genome_engine.vep import EnsemblVEPClient

RAW = ROOT / "data" / "raw" / "real_world"


def main() -> None:
    print("[1/2] Querying live Ensembl VEP REST (timeout=12s)...", flush=True)
    client = EnsemblVEPClient(timeout=12)
    cds_map = json.loads((RAW / "ensembl_human_cds.json").read_text(encoding="utf-8"))["transcripts"]
    queries = {
        "KRAS_G12D": f"{cds_map['KRAS']['transcript_id']}:c.35G>A",
        "TP53_R175H": f"{cds_map['TP53']['transcript_id']}:c.524G>A",
        "BRAF_V600E": f"{cds_map['BRAF']['transcript_id']}:c.1799T>A",
        "EGFR_L858R": f"{cds_map['EGFR']['transcript_id']}:c.2573T>G",
        "PIK3CA_H1047R": f"{cds_map['PIK3CA']['transcript_id']}:c.3140A>G",
        "PTEN_R130*": f"{cds_map['PTEN']['transcript_id']}:c.388C>T",
    }
    vep_out = {}
    for label, hgvs in queries.items():
        res = client.annotate_hgvs(hgvs)
        vep_out[label] = res
        top = res.get("top_transcript") or {}
        print(f"  {label} ({hgvs}): {res.get('source')} | {res.get('most_severe_consequence')} | SIFT={top.get('sift_prediction')} | PolyPhen={top.get('polyphen_prediction')}", flush=True)
    (RAW / "vep_canonical_verified.json").write_text(json.dumps(vep_out, indent=2), encoding="utf-8")

    print("[2/2] Querying EBI IntAct REST for external non-STRING physical PPIs (timeout=12s)...", flush=True)
    up = json.loads((RAW / "uniprot_human_ppi2.json").read_text(encoding="utf-8"))["proteins"]
    valid = {p["protein_id"] for p in up}
    # Sample first 20 well-studied proteins from PPI-2 + key cancer hubs
    seeds = list(dict.fromkeys(["P01116", "P04637", "P15056", "P00533", "P42336", "P60484", "P31749", "P42345"] + [p["protein_id"] for p in up[:25]]))
    edges, seen = [], set()
    for s in seeds:
        url = f"https://www.ebi.ac.uk/intact/ws/interaction/findInteractions/{s}?page=0&pageSize=100"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ASCLEPIA/3.1", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for r in data.get("data", []):
                a = str(r.get("idA", "")).split(":")[-1].split("-")[0]
                b = str(r.get("idB", "")).split(":")[-1].split("-")[0]
                pair = (min(a, b), max(a, b))
                if a in valid and b in valid and a != b and pair not in seen:
                    seen.add(pair)
                    edges.append({"source_uniprot": pair[0], "target_uniprot": pair[1], "source": "EBI_IntAct_physical"})
        except Exception as exc:
            print(f"  skip {s}: {exc}", flush=True)
    (RAW / "intact_external_ppi.json").write_text(json.dumps({"source": "EBI IntAct WS", "edges": edges}, indent=2), encoding="utf-8")
    print(f"  Saved {len(edges)} external IntAct physical edges overlapping PPI-2.", flush=True)


if __name__ == "__main__":
    main()
