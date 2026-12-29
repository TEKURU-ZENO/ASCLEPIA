"""Fetch independent non-STRING HuRI HI-union physical Y2H human PPIs + UniProt ENSG map."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "real_world"


def main() -> None:
    # 1. Try HuRI HI-union (Luck et al. 2020, ~53k direct Y2H human physical interactions)
    print("[1/2] Downloading HuRI HI-union.tsv (Luck et al. 2020)...", flush=True)
    huri_bytes = None
    for url in (
        "http://www.interactome-atlas.org/data/HI-union.tsv",
        "https://www.interactome-atlas.org/data/HI-union.tsv",
        "http://www.interactome-atlas.org/data/HuRI.tsv",
    ):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ASCLEPIA/3.4"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                huri_bytes = resp.read()
            if len(huri_bytes) > 10000:
                print(f"  Downloaded {len(huri_bytes):,} bytes from {url}", flush=True)
                break
        except Exception as exc:
            print(f"  Failed {url}: {exc}", flush=True)
            huri_bytes = None

    if not huri_bytes:
        print("  HuRI unreachable from this network; exiting cleanly.", flush=True)
        return

    (RAW / "HI-union.tsv").write_bytes(huri_bytes)
    pairs = [
        ln.strip().split("\t")[:2]
        for ln in huri_bytes.decode("utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    print(f"  Parsed {len(pairs)} HuRI ENSG pairs.", flush=True)

    # 2. Map ENSG -> UniProt Swiss-Prot accession using UniProt stream TSV
    print("[2/2] Downloading UniProtKB human ENSG->Accession map...", flush=True)
    u_url = "https://rest.uniprot.org/uniprotkb/stream?format=tsv&fields=accession,xref_ensembl&query=organism_id:9606+AND+reviewed:true"
    req_u = urllib.request.Request(u_url, headers={"User-Agent": "ASCLEPIA/3.4"})
    with urllib.request.urlopen(req_u, timeout=60) as resp:
        txt = resp.read().decode("utf-8", errors="ignore")
    ensg_to_up: dict[str, str] = {}
    for ln in txt.splitlines()[1:]:
        cols = ln.split("\t")
        if len(cols) >= 2:
            acc = cols[0].strip()
            for tok in cols[1].replace(";", " ").split():
                if tok.startswith("ENSG"):
                    ensg_to_up[tok.split(".")[0]] = acc
    print(f"  Mapped {len(ensg_to_up)} ENSG IDs -> UniProtKB Swiss-Prot.", flush=True)

    edges, seen = [], set()
    for p in pairs:
        if len(p) < 2:
            continue
        ua, ub = ensg_to_up.get(p[0].split(".")[0]), ensg_to_up.get(p[1].split(".")[0])
        if ua and ub and ua != ub:
            pr = (min(ua, ub), max(ua, ub))
            if pr not in seen:
                seen.add(pr)
                edges.append({"source_uniprot": pr[0], "target_uniprot": pr[1], "source": "HuRI_HI_union_Y2H"})
    out = RAW / "huri_uniprot_edges.json"
    out.write_text(json.dumps({"source": "HuRI HI-union (Luck et al. 2020, direct Y2H, non-STRING)", "edges": edges}), encoding="utf-8")
    print(f"  Saved {len(edges)} unique UniProt HuRI physical pairs -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
