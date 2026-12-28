"""FASTA parsing, UniProt normalization, and protein sequence QC."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from Bio import SeqIO

from core.exceptions.errors import DataValidationError
from core.schemas.contracts import ProteinRecord

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
AMBIGUOUS_AA = set("BJOUXZ")

# Kyte-Doolittle hydropathy scale
KD_HYDROPATHY: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_CHARGE_PH74: dict[str, float] = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
AA_MASS: dict[str, float] = {
    "A": 71.08, "R": 156.19, "N": 114.10, "D": 115.09, "C": 103.14,
    "E": 129.12, "Q": 128.13, "G": 57.05, "H": 137.14, "I": 113.16,
    "L": 113.16, "K": 128.17, "M": 131.19, "F": 147.18, "P": 97.12,
    "S": 87.08, "T": 101.11, "W": 186.21, "Y": 163.18, "V": 99.13,
}
UNIPROT_RE = re.compile(r"\|([A-Z0-9]{6,10}(?:-\d+)?)\|")


def normalize_protein_id(raw_id: str) -> str:
    """Normalize UniProt headers (e.g. 'sp|P04637|P53_HUMAN') to accession ID."""
    match = UNIPROT_RE.search(raw_id)
    if match:
        return match.group(1)
    return raw_id.strip().split()[0].upper()


def sequence_checksum(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()[:16]


def validate_sequence(seq: str, *, min_len: int = 5, max_len: int = 50000) -> dict[str, Any]:
    """Perform quality checks on a protein amino acid sequence."""
    clean = re.sub(r"\s+", "", seq).upper()
    if len(clean) < min_len or len(clean) > max_len:
        raise DataValidationError(
            f"Protein sequence length {len(clean)} outside [{min_len}, {max_len}]"
        )
    invalid = sorted(set(clean) - CANONICAL_AA - AMBIGUOUS_AA)
    if invalid:
        raise DataValidationError(f"Invalid amino acid characters found: {invalid}")
    ambiguous_count = sum(1 for ch in clean if ch in AMBIGUOUS_AA)
    n = len(clean)
    gravy = sum(KD_HYDROPATHY.get(ch, 0.0) for ch in clean) / n
    net_charge = sum(AA_CHARGE_PH74.get(ch, 0.0) for ch in clean)
    mw_kda = (sum(AA_MASS.get(ch, 110.0) for ch in clean) + 18.015) / 1000.0
    aromatic_frac = sum(1 for ch in clean if ch in "FWY") / n
    return {
        "length": n,
        "sequence": clean,
        "checksum": sequence_checksum(clean),
        "ambiguous_fraction": ambiguous_count / n,
        "gravy": round(gravy, 4),
        "net_charge_ph74": round(net_charge, 3),
        "molecular_weight_kda": round(mw_kda, 3),
        "aromatic_fraction": round(aromatic_frac, 4),
    }


def parse_fasta(path: str | Path, *, source: str = "fasta") -> list[ProteinRecord]:
    """Parse a FASTA file into validated ProteinRecord instances."""
    records: list[ProteinRecord] = []
    for rec in SeqIO.parse(str(path), "fasta"):
        pid = normalize_protein_id(rec.id)
        seq = str(rec.seq).upper()
        qc = validate_sequence(seq)
        records.append(
            ProteinRecord(
                protein_id=pid,
                sequence=qc["sequence"],
                source=source,
                metadata={"header": rec.description, "qc": {k: v for k, v in qc.items() if k != "sequence"}},
            )
        )
    return records


def compute_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Fast k-mer Jaccard similarity proxy for sequence-similarity-aware checks."""
    a = seq_a.upper()
    b = seq_b.upper()
    if a == b:
        return 1.0
    k = 3
    if len(a) < k or len(b) < k:
        return 0.0
    sa = {a[i : i + k] for i in range(len(a) - k + 1)}
    sb = {b[i : i + k] for i in range(len(b) - k + 1)}
    return len(sa & sb) / max(len(sa | sb), 1)
