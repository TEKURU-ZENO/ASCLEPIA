"""VCF parsing, variant normalization, codon translation, and consequence annotation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from Bio.Seq import Seq

from core.exceptions.errors import DataValidationError
from core.schemas.contracts import GenomicVariant

VALID_DNA = set("ACGTN")

# Classic Grantham physicochemical distance matrix (symmetric, subset covering all 20 AAs)
_GRANTHAM_COMPOSITION = {
    "A": 0.0, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75,
    "Q": 0.89, "E": 0.92, "G": 0.74, "H": 0.58, "I": 0.0,
    "L": 0.0, "K": 0.33, "M": 0.0, "F": 0.0, "P": 0.39,
    "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.0,
}
_GRANTHAM_POLARITY = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5,
    "Q": 10.5, "E": 12.3, "G": 9.0, "H": 10.4, "I": 5.2,
    "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2, "P": 8.0,
    "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
_GRANTHAM_VOLUME = {
    "A": 31.0, "R": 124.0, "N": 56.0, "D": 54.0, "C": 55.0,
    "Q": 85.0, "E": 83.0, "G": 3.0, "H": 96.0, "I": 111.0,
    "L": 111.0, "K": 119.0, "M": 105.0, "F": 132.0, "P": 32.5,
    "S": 32.0, "T": 61.0, "W": 170.0, "Y": 136.0, "V": 84.0,
}


def grantham_distance(ref_aa: str, alt_aa: str) -> float:
    """Compute Grantham (1974) amino acid substitution distance (0 to 215)."""
    a = ref_aa.upper()
    b = alt_aa.upper()
    if a == b:
        return 0.0
    if a == "*" or b == "*":
        return 215.0
    if a not in _GRANTHAM_COMPOSITION or b not in _GRANTHAM_COMPOSITION:
        return 100.0
    dc = _GRANTHAM_COMPOSITION[a] - _GRANTHAM_COMPOSITION[b]
    dp = _GRANTHAM_POLARITY[a] - _GRANTHAM_POLARITY[b]
    dv = _GRANTHAM_VOLUME[a] - _GRANTHAM_VOLUME[b]
    return float(round((1.833 * dc**2 + 0.1018 * dp**2 + 0.000399 * dv**2) ** 0.5 * 50.723, 2))


def validate_dna(seq: str) -> str:
    clean = seq.strip().upper().replace("U", "T")
    invalid = sorted(set(clean) - VALID_DNA)
    if invalid:
        raise DataValidationError(f"Invalid DNA bases: {invalid}")
    if not clean:
        raise DataValidationError("DNA sequence cannot be empty.")
    return clean


def normalize_variant(variant: GenomicVariant) -> GenomicVariant:
    """Trim redundant shared suffix/prefix bases following parsimony rules."""
    pos = variant.pos
    ref = validate_dna(variant.ref)
    alt = validate_dna(variant.alt)
    # Trim shared suffix while keeping at least 1 base in each allele
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref = ref[:-1]
        alt = alt[:-1]
    # Trim shared prefix while keeping at least 1 base in each allele
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref = ref[1:]
        alt = alt[1:]
        pos += 1
    chrom = variant.chrom if variant.chrom.startswith("chr") else f"chr{variant.chrom}"
    return variant.model_copy(update={"chrom": chrom, "pos": pos, "ref": ref, "alt": alt})


def parse_vcf_text(vcf_text: str) -> list[GenomicVariant]:
    """Parse minimal VCF v4.x records into normalized GenomicVariant models."""
    variants: list[GenomicVariant] = []
    for line in vcf_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split("\t")
        if len(cols) < 5:
            cols = s.split()
        if len(cols) < 5:
            raise DataValidationError(f"Malformed VCF line: {s}")
        chrom, pos_s, vid, ref, alts = cols[:5]
        info_gene = None
        if len(cols) >= 8:
            for item in cols[7].split(";"):
                if item.startswith("GENE="):
                    info_gene = item.split("=", 1)[1]
        for alt in alts.split(","):
            v = GenomicVariant(
                chrom=chrom,
                pos=int(pos_s),
                ref=ref,
                alt=alt,
                gene=info_gene,
                variant_id=None if vid in {".", ""} else vid,
            )
            variants.append(normalize_variant(v))
    return variants


def parse_vcf_file(path: str | Path) -> list[GenomicVariant]:
    return parse_vcf_text(Path(path).read_text(encoding="utf-8"))


def apply_cds_mutation(cds_seq: str, cds_pos_1idx: int, ref: str, alt: str) -> dict[str, Any]:
    """Apply a nucleotide variant (SNV or indel) to a coding sequence and annotate consequence."""
    cds = validate_dna(cds_seq)
    ref_u = validate_dna(ref)
    alt_u = validate_dna(alt)
    idx = cds_pos_1idx - 1
    if idx < 0 or idx + len(ref_u) > len(cds):
        raise DataValidationError(
            f"Variant {cds_pos_1idx}:{ref_u}>{alt_u} out of bounds for CDS length {len(cds)}"
        )
    observed = cds[idx : idx + len(ref_u)]
    if observed != ref_u:
        raise DataValidationError(
            f"Reference allele mismatch at CDS pos {cds_pos_1idx}: expected {ref_u}, found {observed}"
        )
    alt_cds = cds[:idx] + alt_u + cds[idx + len(ref_u) :]

    # Pad trailing incomplete codon cleanly for translation
    def _translate(seq: str) -> str:
        usable = len(seq) - (len(seq) % 3)
        return str(Seq(seq[:usable]).translate()) if usable >= 3 else ""

    wt_prot = _translate(cds)
    alt_prot = _translate(alt_cds)

    delta_len = len(alt_u) - len(ref_u)
    codon_idx = idx // 3
    codon_pos_1idx = codon_idx + 1
    ref_codon = cds[codon_idx * 3 : (codon_idx + 1) * 3]
    alt_codon = alt_cds[codon_idx * 3 : (codon_idx + 1) * 3]

    ref_aa = wt_prot[codon_idx] if codon_idx < len(wt_prot) else ""
    alt_aa = alt_prot[codon_idx] if codon_idx < len(alt_prot) else ""

    if delta_len != 0:
        if delta_len % 3 != 0:
            consequence = "frameshift_variant" if (len(ref_u) == 1 or len(alt_u) == 1) else "complex_frameshift_indel"
        else:
            if len(ref_u) > 1 and len(alt_u) > 1:
                consequence = "complex_inframe_indel"
            else:
                consequence = "inframe_insertion" if delta_len > 0 else "inframe_deletion"
        grantham = 150.0 if "frameshift" in consequence else 80.0
    elif len(ref_u) > 1:
        # Multi-nucleotide variant (MNV)
        if wt_prot == alt_prot:
            consequence = "mnv_synonymous"
        elif "*" in alt_prot and "*" not in wt_prot:
            consequence = "mnv_stop_gained"
        else:
            consequence = "mnv_missense"
        grantham = grantham_distance(ref_aa, alt_aa)
    else:
        if ref_aa == alt_aa:
            consequence = "synonymous_variant"
        elif alt_aa == "*":
            consequence = "stop_gained"
        elif ref_aa == "*":
            consequence = "stop_lost"
        elif codon_pos_1idx == 1:
            consequence = "start_lost"
        else:
            consequence = "missense_variant"
        grantham = grantham_distance(ref_aa, alt_aa)

    hgvs_p = (
        f"p.{ref_aa}{codon_pos_1idx}="
        if consequence == "synonymous_variant"
        else f"p.{ref_aa}{codon_pos_1idx}fs"
        if consequence == "frameshift_variant"
        else f"p.{ref_aa}{codon_pos_1idx}{alt_aa}"
    )

    return {
        "cds_pos": cds_pos_1idx,
        "ref": ref_u,
        "alt": alt_u,
        "hgvs_c": f"c.{cds_pos_1idx}{ref_u}>{alt_u}" if delta_len == 0 else f"c.{cds_pos_1idx}del{ref_u}ins{alt_u}",
        "hgvs_p": hgvs_p,
        "consequence": consequence,
        "codon_position": codon_pos_1idx,
        "ref_codon": ref_codon,
        "alt_codon": alt_codon,
        "ref_aa": ref_aa,
        "alt_aa": alt_aa,
        "grantham_distance": grantham,
        "wt_cds_length": len(cds),
        "alt_cds_length": len(alt_cds),
        "wt_protein_seq": wt_prot,
        "alt_protein_seq": alt_prot,
        "mutated_cds": alt_cds,
    }
