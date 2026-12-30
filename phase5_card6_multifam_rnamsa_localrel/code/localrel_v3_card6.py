#!/usr/bin/env python3
"""
Phase 5 Card #6 — Blind Deterministic Physical Safety Valve (`LocalRel v3`)
and Independent External Full-Complex FP64 Geometry Verifier.

Strict Engineering Guarantees (§258.4):
  1. 100% blind, single-slot only: consumes ONLY `(coords_raw_single_slot, anonymous_topo)`.
     NEVER accesses confidence scores, rankings, other slots, target IDs, or references.
  2. Independent frozen non-target-specific ideal CCD parameter table (`LOCALREL_IDEAL_CCD_V1`,
     Engh & Huber 2001 for 20 standard AAs + Parkinson/Gelbin 1996 for 4 canonical RNAs),
     verified to cover 100% of canonical intra-residue, terminal, and polymer linkage edges.
     Missing/unsupported edges fail closed (zero guessing).
  3. Stage 1 terminal covalent re-seeding uses strictly non-collinear 3-point right-handed
     local frames:
       - Protein C-term stray `O` or `OXT` (both directions): `(CA, C, O_valid)` planar frame.
       - RNA 5'-term stray `P/OP1/OP2/OP3`: `(C4', C5', O5')` right-handed orthonormal frame
         with canonical trans-staggered `P` and canonical tetrahedral `(OP1, OP2, OP3)`.
       - Degenerate/collinear/broken anchors fail closed explicitly (zero fabrication/deletion).
  4. Stage 2 relaxation runs on CPU FP64 with exact `SE(3)`-equivariant isotropic per-atom
     RMS-scaled gradient descent (never coordinate-wise Adam!), canonically sorted edge/pair
     summation (exact atom/chain permutation equivariance!), covering ALL canonical CCD bonds,
     1-3 angle geometry, PR + PP + RR non-bonded steric repulsion, chiral volumes, ring
     planarity, and anchor tethers outside 8 A of broken/clashing zones.
  5. Identical external independent FP64 geometry verifier (`verify_full_complex_geometry_fp64`)
     grades BOTH `RAW` and `LREL` over the exact same atom/bond/ring/chiral sets (checking
     ALL non-bonded clashes PR + PP + RR < 1.5 A, ALL CCD bonds > 2.2 A, chirality, and
     ring piercings).
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

# =============================================================================
# 1. FROZEN NON-TARGET-SPECIFIC IDEAL CCD GEOMETRY TABLE (`LOCALREL_IDEAL_CCD_V1`)
# =============================================================================
# Provenance:
#   - Standard 20 L-amino acids & peptide bond: Engh & Huber (2001), Int. Tables for
#     Crystallography Vol. F, Ch. 18.3 (units: Angstrom).
#   - Standard 4 ribonucleotides (A, C, G, U) & phosphodiester linkage: Gelbin et al. (1996)
#     JACS 118:519-529 & Parkinson et al. (1996) Acta Cryst. D52:57-64 (units: Angstrom).
#   - Terminal carboxylates (C-O / C-OXT): 1.250 A; 5'-terminal phosphate: P-O5'=1.600 A,
#     P-OP1/OP2/OP3=1.485 A.

LOCALREL_IDEAL_CCD_VERSION = "LOCALREL_IDEAL_CCD_V1_ENGH_HUBER_2001_GELBIN_PARKINSON_1996"

_PROT_BB_BONDS: Dict[Tuple[str, str], float] = {
    ("C", "CA"): 1.525,
    ("C", "O"): 1.231,
    ("C", "OXT"): 1.250,
    ("CA", "CB"): 1.530,
    ("CA", "N"): 1.458,
}

_PROT_SIDECHAIN_BONDS: Dict[str, Dict[Tuple[str, str], float]] = {
    "ALA": {},
    "GLY": {},
    "CYS": {("CB", "SG"): 1.808},
    "ASP": {("CB", "CG"): 1.516, ("CG", "OD1"): 1.252, ("CG", "OD2"): 1.252},
    "GLU": {("CB", "CG"): 1.520, ("CD", "CG"): 1.516, ("CD", "OE1"): 1.252, ("CD", "OE2"): 1.252},
    "PHE": {
        ("CB", "CG"): 1.502, ("CD1", "CG"): 1.384, ("CD2", "CG"): 1.384,
        ("CD1", "CE1"): 1.382, ("CD2", "CE2"): 1.382, ("CE1", "CZ"): 1.382, ("CE2", "CZ"): 1.382,
    },
    "HIS": {
        ("CB", "CG"): 1.497, ("CD2", "CG"): 1.354, ("CG", "ND1"): 1.378,
        ("CE1", "ND1"): 1.319, ("CE1", "NE2"): 1.321, ("CD2", "NE2"): 1.374,
    },
    "ILE": {("CB", "CG1"): 1.530, ("CB", "CG2"): 1.521, ("CD1", "CG1"): 1.513},
    "LYS": {("CB", "CG"): 1.521, ("CD", "CG"): 1.520, ("CD", "CE"): 1.520, ("CE", "NZ"): 1.489},
    "LEU": {("CB", "CG"): 1.530, ("CD1", "CG"): 1.521, ("CD2", "CG"): 1.521},
    "MET": {("CB", "CG"): 1.520, ("CG", "SD"): 1.803, ("CE", "SD"): 1.791},
    "ASN": {("CB", "CG"): 1.516, ("CG", "OD1"): 1.231, ("CG", "ND2"): 1.328},
    "PRO": {("CB", "CG"): 1.492, ("CD", "CG"): 1.503, ("CD", "N"): 1.473},
    "GLN": {("CB", "CG"): 1.520, ("CD", "CG"): 1.516, ("CD", "OE1"): 1.231, ("CD", "NE2"): 1.328},
    "ARG": {
        ("CB", "CG"): 1.520, ("CD", "CG"): 1.520, ("CD", "NE"): 1.460,
        ("CZ", "NE"): 1.329, ("CZ", "NH1"): 1.326, ("CZ", "NH2"): 1.326,
    },
    "SER": {("CB", "OG"): 1.417},
    "THR": {("CB", "CG2"): 1.521, ("CB", "OG1"): 1.433},
    "VAL": {("CB", "CG1"): 1.521, ("CB", "CG2"): 1.521},
    "TRP": {
        ("CB", "CG"): 1.498, ("CD1", "CG"): 1.365, ("CD2", "CG"): 1.433,
        ("CD1", "NE1"): 1.374, ("CE2", "NE1"): 1.370, ("CD2", "CE2"): 1.409,
        ("CD2", "CE3"): 1.398, ("CE2", "CZ2"): 1.394, ("CE3", "CZ3"): 1.382,
        ("CH2", "CZ2"): 1.368, ("CH2", "CZ3"): 1.400,
    },
    "TYR": {
        ("CB", "CG"): 1.512, ("CD1", "CG"): 1.389, ("CD2", "CG"): 1.389,
        ("CD1", "CE1"): 1.382, ("CD2", "CE2"): 1.382, ("CE1", "CZ"): 1.378,
        ("CE2", "CZ"): 1.378, ("CZ", "OH"): 1.376,
    },
}

_RNA_SUGAR_PHOS_BONDS: Dict[Tuple[str, str], float] = {
    ("O5'", "P"): 1.600,
    ("OP1", "P"): 1.485,
    ("OP2", "P"): 1.485,
    ("OP3", "P"): 1.485,
    ("C5'", "O5'"): 1.423,
    ("C4'", "C5'"): 1.510,
    ("C4'", "O4'"): 1.453,
    ("C1'", "O4'"): 1.414,
    ("C3'", "C4'"): 1.524,
    ("C3'", "O3'"): 1.423,
    ("C2'", "C3'"): 1.525,
    ("C2'", "O2'"): 1.413,
    ("C1'", "C2'"): 1.528,
}

_RNA_BASE_BONDS: Dict[str, Dict[Tuple[str, str], float]] = {
    "A": {
        ("C1'", "N9"): 1.462, ("C8", "N9"): 1.374, ("C8", "N7"): 1.312,
        ("C5", "N7"): 1.388, ("C4", "C5"): 1.383, ("C4", "N9"): 1.376,
        ("C4", "N3"): 1.344, ("C2", "N3"): 1.332, ("C2", "N1"): 1.339,
        ("C6", "N1"): 1.351, ("C5", "C6"): 1.406, ("C6", "N6"): 1.335,
    },
    "G": {
        ("C1'", "N9"): 1.462, ("C8", "N9"): 1.374, ("C8", "N7"): 1.304,
        ("C5", "N7"): 1.389, ("C4", "C5"): 1.377, ("C4", "N9"): 1.377,
        ("C4", "N3"): 1.355, ("C2", "N3"): 1.327, ("C2", "N1"): 1.375,
        ("C2", "N2"): 1.341, ("C6", "N1"): 1.393, ("C5", "C6"): 1.415,
        ("C6", "O6"): 1.239,
    },
    "C": {
        ("C1'", "N1"): 1.471, ("C2", "N1"): 1.399, ("C2", "O2"): 1.237,
        ("C2", "N3"): 1.356, ("C4", "N3"): 1.334, ("C4", "N4"): 1.337,
        ("C4", "C5"): 1.424, ("C5", "C6"): 1.337, ("C6", "N1"): 1.364,
    },
    "U": {
        ("C1'", "N1"): 1.468, ("C2", "N1"): 1.381, ("C2", "O2"): 1.219,
        ("C2", "N3"): 1.373, ("C4", "N3"): 1.380, ("C4", "O4"): 1.232,
        ("C4", "C5"): 1.431, ("C5", "C6"): 1.337, ("C6", "N1"): 1.375,
    },
}

POLYMER_LINKAGE_IDEAL_BONDS: Dict[Tuple[str, str], float] = {
    ("C", "N"): 1.329,      # Peptide C(r) - N(r+1)
    ("O3'", "P"): 1.607,    # Phosphodiester O3'(r) - P(r+1)
}

CANONICAL_PROT_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "ALA": {"atoms": frozenset(["C", "CA", "CB", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N")])},
    "CYS": {"atoms": frozenset(["C", "CA", "CB", "N", "O", "SG"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "SG")])},
    "ASP": {"atoms": frozenset(["C", "CA", "CB", "CG", "N", "O", "OD1", "OD2"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")])},
    "GLU": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "O", "OE1", "OE2"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "OE1"), ("CD", "OE2")])},
    "PHE": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE1", "CE2", "CG", "CZ", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CE1"), ("CD1", "CG"), ("CD2", "CE2"), ("CD2", "CG"), ("CE1", "CZ"), ("CE2", "CZ")])},
    "GLY": {"atoms": frozenset(["C", "CA", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "N")])},
    "HIS": {"atoms": frozenset(["C", "CA", "CB", "CD2", "CE1", "CG", "N", "ND1", "NE2", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD2", "CG"), ("CD2", "NE2"), ("CE1", "ND1"), ("CE1", "NE2"), ("CG", "ND1")])},
    "ILE": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CG1", "CG2", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG1"), ("CB", "CG2"), ("CD1", "CG1")])},
    "LYS": {"atoms": frozenset(["C", "CA", "CB", "CD", "CE", "CG", "N", "NZ", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CE"), ("CD", "CG"), ("CE", "NZ")])},
    "LEU": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CG", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CG"), ("CD2", "CG")])},
    "MET": {"atoms": frozenset(["C", "CA", "CB", "CE", "CG", "N", "O", "SD"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CE", "SD"), ("CG", "SD")])},
    "ASN": {"atoms": frozenset(["C", "CA", "CB", "CG", "N", "ND2", "O", "OD1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CG", "ND2"), ("CG", "OD1")])},
    "PRO": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "N")])},
    "GLN": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "NE2", "O", "OE1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "NE2"), ("CD", "OE1")])},
    "ARG": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "CZ", "N", "NE", "NH1", "NH2", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "NE"), ("CZ", "NE"), ("CZ", "NH1"), ("CZ", "NH2")])},
    "SER": {"atoms": frozenset(["C", "CA", "CB", "N", "O", "OG"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "OG")])},
    "THR": {"atoms": frozenset(["C", "CA", "CB", "CG2", "N", "O", "OG1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG2"), ("CB", "OG1")])},
    "VAL": {"atoms": frozenset(["C", "CA", "CB", "CG1", "CG2", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG1"), ("CB", "CG2")])},
    "TRP": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE2", "CE3", "CG", "CH2", "CZ2", "CZ3", "N", "NE1", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CG"), ("CD1", "NE1"), ("CD2", "CE2"), ("CD2", "CE3"), ("CD2", "CG"), ("CE2", "CZ2"), ("CE2", "NE1"), ("CE3", "CZ3"), ("CH2", "CZ2"), ("CH2", "CZ3")])},
    "TYR": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE1", "CE2", "CG", "CZ", "N", "O", "OH"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CE1"), ("CD1", "CG"), ("CD2", "CE2"), ("CD2", "CG"), ("CE1", "CZ"), ("CE2", "CZ"), ("CZ", "OH")])},
}

CANONICAL_RNA_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "A": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "C8", "N1", "N3", "N6", "N7", "N9", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N9"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N9"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5", "N7"), ("C5'", "O5'"), ("C6", "N1"), ("C6", "N6"), ("C8", "N7"), ("C8", "N9"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "C": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "N1", "N3", "N4", "O2", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N1"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2", "O2"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N4"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5'", "O5'"), ("C6", "N1"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "G": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "C8", "N1", "N2", "N3", "N7", "N9", "O2'", "O3'", "O4'", "O5'", "O6", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N9"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N2"), ("C2", "N3"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N9"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5", "N7"), ("C5'", "O5'"), ("C6", "N1"), ("C6", "O6"), ("C8", "N7"), ("C8", "N9"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "U": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "N1", "N3", "O2", "O2'", "O3'", "O4", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N1"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2", "O2"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "O4"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5'", "O5'"), ("C6", "N1"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
}

ALL_CANONICAL_RINGS: Dict[str, List[List[str]]] = {
    "PRO": [["N", "CA", "CB", "CG", "CD"]],
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [["CG", "CD1", "NE1", "CE2", "CD2"], ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]],
    "A": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "G": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "C": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
    "U": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
}


def build_ideal_ccd_bond_lookup() -> Dict[Tuple[str, str, str], float]:
    """Builds exact lookup `(resname, atom_a, atom_b)` -> ideal length (A) with 100% coverage check."""
    lut: Dict[Tuple[str, str, str], float] = {}
    for aa, tpl in CANONICAL_PROT_TEMPLATES.items():
        merged = dict(_PROT_BB_BONDS)
        merged.update(_PROT_SIDECHAIN_BONDS[aa])
        # Verify 100% coverage of template bonds + C-terminal OXT
        expected = set(tpl["bonds"]) | {("C", "OXT")}
        for a, b in expected:
            k = (a, b) if a <= b else (b, a)
            if k not in merged:
                raise RuntimeError(f"ERR_IDEAL_CCD_MISSING_PROT_BOND_{aa}_{k}")
            lut[(aa, k[0], k[1])] = float(merged[k])
    for nt, tpl in CANONICAL_RNA_TEMPLATES.items():
        merged = dict(_RNA_SUGAR_PHOS_BONDS)
        merged.update(_RNA_BASE_BONDS[nt])
        expected = set(tpl["bonds"]) | {("OP3", "P")}
        for a, b in expected:
            k = (a, b) if a <= b else (b, a)
            if k not in merged:
                raise RuntimeError(f"ERR_IDEAL_CCD_MISSING_RNA_BOND_{nt}_{k}")
            lut[(nt, k[0], k[1])] = float(merged[k])
    return lut


IDEAL_INTRA_BOND_LUT: Dict[Tuple[str, str, str], float] = build_ideal_ccd_bond_lookup()


def ideal_ccd_table_sha256() -> str:
    lines = [f"{k[0]}|{k[1]}|{k[2]}|{v:.6f}" for k, v in sorted(IDEAL_INTRA_BOND_LUT.items())]
    lines += [f"POLY|{k[0]}|{k[1]}|{v:.6f}" for k, v in sorted(POLYMER_LINKAGE_IDEAL_BONDS.items())]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


# =============================================================================
# 2. CANONICAL TOPOLOGY BUILDER & FULL-COMPLEX FP64 GEOMETRY VERIFIER
# =============================================================================
def build_canonical_topology_v3(
    chain_ids: Sequence[str],
    res_ids: Sequence[int],
    res_names: Sequence[str],
    atom_names: Sequence[str],
    is_prot_atom: Sequence[bool],
    is_rna_atom: Sequence[bool],
    ccd_bonds_array: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Builds and verifies complete canonical 20-AA + 4-RNA CCD topology, resolving exact ideal
    bond lengths from `IDEAL_INTRA_BOND_LUT` + `POLYMER_LINKAGE_IDEAL_BONDS` (fails closed on any
    missing/unsupported edge or non-canonical atom)."""
    n_atoms = len(atom_names)
    if not (len(chain_ids) == len(res_ids) == len(res_names) == len(is_prot_atom) == len(is_rna_atom) == n_atoms):
        raise RuntimeError("ERR_TOPO_LENGTH_MISMATCH")

    # Canonical ordering key per atom (independent of raw storage order -> permutation equivariance!)
    canon_keys: List[Tuple[str, int, str]] = [
        (str(chain_ids[i]), int(res_ids[i]), str(atom_names[i]).strip()) for i in range(n_atoms)
    ]
    if len(set(canon_keys)) != n_atoms:
        raise RuntimeError("ERR_TOPO_DUPLICATE_CANONICAL_ATOM_KEY")

    res_atoms: Dict[Tuple[str, int], Dict[str, int]] = {}
    res_name_map: Dict[Tuple[str, int], str] = {}
    res_kind_map: Dict[Tuple[str, int], str] = {}
    chain_res_ids: Dict[str, Set[int]] = {}
    for idx in range(n_atoms):
        cid = str(chain_ids[idx])
        rid = int(res_ids[idx])
        rname = str(res_names[idx]).strip().upper()
        aname = str(atom_names[idx]).strip()
        ip = bool(is_prot_atom[idx])
        ir = bool(is_rna_atom[idx])
        if ip == ir:
            raise RuntimeError(f"ERR_TOPO_ATOM_TYPE_AMBIGUOUS_{idx}")
        rk = "PROT" if ip else "RNA"
        rk_key = (cid, rid)
        if rk_key in res_name_map and (res_name_map[rk_key] != rname or res_kind_map[rk_key] != rk):
            raise RuntimeError(f"ERR_TOPO_MIXED_RESIDUE_{rk_key}")
        res_name_map[rk_key] = rname
        res_kind_map[rk_key] = rk
        res_atoms.setdefault(rk_key, {})[aname] = idx
        chain_res_ids.setdefault(cid, set()).add(rid)

    chain_min_max: Dict[str, Tuple[int, int]] = {
        cid: (min(rset), max(rset)) for cid, rset in chain_res_ids.items()
    }

    # Build expected canonical bond set and verify every residue template
    expected_bonds: Dict[Tuple[int, int], Tuple[float, str]] = {}
    for (cid, rid), amap in sorted(res_atoms.items()):
        rname = res_name_map[(cid, rid)]
        rk = res_kind_map[(cid, rid)]
        min_r, max_r = chain_min_max[cid]
        if rk == "PROT":
            if rname not in CANONICAL_PROT_TEMPLATES:
                raise RuntimeError(f"ERR_TOPO_UNSUPPORTED_PROT_RES_{rname}")
            tpl = CANONICAL_PROT_TEMPLATES[rname]
            exp_atoms = set(tpl["atoms"])
            exp_intra = set(tpl["bonds"])
            if rid == max_r and "OXT" in amap:
                exp_atoms.add("OXT")
                exp_intra.add(("C", "OXT"))
            if set(amap.keys()) != exp_atoms:
                raise RuntimeError(f"ERR_TOPO_PROT_ATOMSET_MISMATCH_{cid}_{rid}_{rname}")
            for a, b in sorted(exp_intra):
                k_ab = (a, b) if a <= b else (b, a)
                ideal_d = IDEAL_INTRA_BOND_LUT[(rname, k_ab[0], k_ab[1])]
                ia, ib = amap[a], amap[b]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (ideal_d, "INTRA")
            # Peptide C(r) - N(r+1)
            nxt = (cid, rid + 1)
            if nxt in res_atoms and res_kind_map[nxt] == "PROT":
                ia, ib = amap["C"], res_atoms[nxt]["N"]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (POLYMER_LINKAGE_IDEAL_BONDS[("C", "N")], "CN")
        else:
            if rname not in CANONICAL_RNA_TEMPLATES:
                raise RuntimeError(f"ERR_TOPO_UNSUPPORTED_RNA_RES_{rname}")
            tpl = CANONICAL_RNA_TEMPLATES[rname]
            exp_atoms = set(tpl["atoms"])
            exp_intra = set(tpl["bonds"])
            if rid == min_r and "OP3" in amap:
                exp_atoms.add("OP3")
                exp_intra.add(("OP3", "P"))
            if set(amap.keys()) != exp_atoms:
                raise RuntimeError(f"ERR_TOPO_RNA_ATOMSET_MISMATCH_{cid}_{rid}_{rname}")
            for a, b in sorted(exp_intra):
                k_ab = (a, b) if a <= b else (b, a)
                ideal_d = IDEAL_INTRA_BOND_LUT[(rname, k_ab[0], k_ab[1])]
                ia, ib = amap[a], amap[b]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (ideal_d, "INTRA")
            # Phosphodiester O3'(r) - P(r+1)
            nxt = (cid, rid + 1)
            if nxt in res_atoms and res_kind_map[nxt] == "RNA":
                ia, ib = amap["O3'"], res_atoms[nxt]["P"]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (POLYMER_LINKAGE_IDEAL_BONDS[("O3'", "P")], "OP")

    # If caller supplied ccd_bonds_array, verify exact edge set equality (zero missing/extra!)
    if ccd_bonds_array is not None:
        obs_edges: Set[Tuple[int, int]] = set()
        for row in ccd_bonds_array:
            ia, ib = int(row[0]), int(row[1])
            if ia < 0 or ib < 0 or ia >= n_atoms or ib >= n_atoms or ia == ib:
                raise RuntimeError(f"ERR_TOPO_BAD_BOND_ENDPOINT_{ia}_{ib}")
            p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
            obs_edges.add(p)
        if obs_edges != set(expected_bonds.keys()):
            raise RuntimeError(
                f"ERR_TOPO_BONDSET_MISMATCH_OBS_{len(obs_edges)}_EXP_{len(expected_bonds)}"
            )

    # Sort bonds canonically by (canon_keys[i], canon_keys[j]) for permutation invariance!
    sorted_bond_items = sorted(expected_bonds.items(), key=lambda kv: (canon_keys[kv[0][0]], canon_keys[kv[0][1]]))
    bond_i = np.array([kv[0][0] for kv in sorted_bond_items], dtype=np.int64)
    bond_j = np.array([kv[0][1] for kv in sorted_bond_items], dtype=np.int64)
    bond_ideal = np.array([kv[1][0] for kv in sorted_bond_items], dtype=np.float64)
    bond_kind = [kv[1][1] for kv in sorted_bond_items]

    # Build 1-2 and 1-3 exclusion sets (for steric clash exclusion)
    adj: List[List[int]] = [[] for _ in range(n_atoms)]
    for ia, ib in zip(bond_i.tolist(), bond_j.tolist()):
        adj[ia].append(ib)
        adj[ib].append(ia)
    excl_12_13: Set[Tuple[int, int]] = set()
    for u in range(n_atoms):
        for v in adj[u]:
            excl_12_13.add((min(u, v), max(u, v)))
        nbs = adj[u]
        for a_i in range(len(nbs)):
            for b_i in range(a_i + 1, len(nbs)):
                x, y = nbs[a_i], nbs[b_i]
                excl_12_13.add((min(x, y), max(x, y)))

    # Chiral centers (canonical L-AA: CA with (N, C, CB) -> signed vol > 0; RNA C1'/C3'/C4')
    # Convention: det([v1 - c, v2 - c, v3 - c]) > 0 for L-amino acid CA(N, C, CB) -> wait:
    # Check exact standard L-AA sign: in L-AA, looking down H->CA, N->C->CB is clockwise =>
    # det([N-CA, C-CA, CB-CA]) > 0! (Wait: let's verify standard L-AA sign:
    # N=(1,0,0), CA=(0,0,0), C=(-0.5, 0.866, 0), CB=(-0.5, -0.433, 0.75) ->
    # (N-CA)x(C-CA) = (0,0,0.866), dot(CB-CA) = +0.65 > 0! YES, > 0!)
    # And for D-ribose RNA:
    #   C1' with (O4', C2', N9/N1): standard beta-D-ribofuranose det([O4'-C1', C2'-C1', N-C1']) > 0
    #   C3' with (C4', C2', O3'): det([C4'-C3', C2'-C3', O3'-C3']) > 0
    #   C4' with (O4', C3', C5'): det([O4'-C4', C3'-C4', C5'-C4']) < 0 -> swap to (C3', O4', C5') > 0!
    prot_chirals: List[Tuple[int, int, int, int]] = []
    rna_chirals: List[Tuple[int, int, int, int]] = []
    rings: List[List[int]] = []
    for (cid, rid), amap in sorted(res_atoms.items()):
        rname = res_name_map[(cid, rid)]
        rk = res_kind_map[(cid, rid)]
        if rk == "PROT" and rname != "GLY":
            prot_chirals.append((amap["CA"], amap["N"], amap["C"], amap["CB"]))
        elif rk == "RNA":
            base_n = "N9" if rname in ("A", "G") else "N1"
            rna_chirals.append((amap["C1'"], amap["O4'"], amap["C2'"], amap[base_n]))
            rna_chirals.append((amap["C3'"], amap["C4'"], amap["C2'"], amap["O3'"]))
            rna_chirals.append((amap["C4'"], amap["C3'"], amap["O4'"], amap["C5'"]))
        for ring_names in ALL_CANONICAL_RINGS.get(rname, []):
            rings.append([amap[nm] for nm in ring_names])

    # Canonical index order array (maps canonical sorted order -> raw storage idx)
    canon_order = sorted(range(n_atoms), key=lambda i: canon_keys[i])
    raw_to_canon_rank = [0] * n_atoms
    for rnk, raw_i in enumerate(canon_order):
        raw_to_canon_rank[raw_i] = rnk

    topo_hash_payload = "\n".join(
        [f"{canon_keys[i][0]}|{canon_keys[i][1]}|{res_names[i]}|{canon_keys[i][2]}" for i in canon_order]
        + [f"B|{canon_keys[ia]}|{canon_keys[ib]}|{d:.6f}|{k}" for ia, ib, d, k in zip(bond_i, bond_j, bond_ideal, bond_kind)]
    )
    topo_sha = hashlib.sha256(topo_hash_payload.encode("utf-8")).hexdigest()

    return {
        "n_atoms": n_atoms,
        "chain_ids": [str(c) for c in chain_ids],
        "res_ids": [int(r) for r in res_ids],
        "res_names": [str(r).strip().upper() for r in res_names],
        "atom_names": [str(a).strip() for a in atom_names],
        "is_prot_atom": np.array(is_prot_atom, dtype=bool),
        "is_rna_atom": np.array(is_rna_atom, dtype=bool),
        "canon_keys": canon_keys,
        "canon_order": canon_order,
        "raw_to_canon_rank": raw_to_canon_rank,
        "res_atoms": res_atoms,
        "res_name_map": res_name_map,
        "res_kind_map": res_kind_map,
        "chain_min_max": chain_min_max,
        "bond_i": bond_i,
        "bond_j": bond_j,
        "bond_ideal": bond_ideal,
        "bond_kind": bond_kind,
        "excl_12_13": excl_12_13,
        "prot_chirals": prot_chirals,
        "rna_chirals": rna_chirals,
        "rings": rings,
        "topology_sha256": topo_sha,
        "ideal_ccd_table_sha256": ideal_ccd_table_sha256(),
    }


def _signed_tetra_vol(coords: np.ndarray, c: int, a: int, b: int, d: int) -> float:
    v1 = coords[a] - coords[c]
    v2 = coords[b] - coords[c]
    v3 = coords[d] - coords[c]
    return float(np.dot(np.cross(v1, v2), v3))


def _segment_intersects_triangle(p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bool:
    """Exact FP64 Möller-Trumbore segment-triangle intersection test (interior open segment)."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < 1e-12:
        return False
    f = 1.0 / a
    s = p0 - v0
    u = f * float(np.dot(s, h))
    if u < 0.0 or u > 1.0:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < 0.0 or (u + v) > 1.0:
        return False
    t = f * float(np.dot(e2, q))
    return 1e-6 < t < (1.0 - 1e-6)


def verify_full_complex_geometry_fp64(coords_in: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    """External independent FP64 full-complex geometry verifier used IDENTICALLY for RAW and LREL.
    Checks ALL CCD covalent bonds > 2.2 A, ALL non-bonded clashes < 1.5 A (PR + PP + RR),
    chiral volumes, ring piercings, and finiteness."""
    coords = np.asarray(coords_in, dtype=np.float64)
    n_atoms = int(topo["n_atoms"])
    if coords.shape != (n_atoms, 3):
        raise RuntimeError(f"ERR_COORDS_SHAPE_{coords.shape}_EXP_{(n_atoms, 3)}")
    if not np.isfinite(coords).all():
        return {
            "all_finite": False, "feasible": False, "breaks_all_ccd_gt22": None,
            "breaks_cn_gt22": None, "breaks_op_gt22": None, "breaks_intra_gt22": None,
            "clashes_all_lt15": None, "clashes_pr_lt15": None, "clashes_pp_lt15": None, "clashes_rr_lt15": None,
            "clashes_all_lt20": None, "chiral_flips_prot": None, "chiral_flips_rna": None,
            "min_abs_chiral_vol_A3": None, "ring_piercings": None, "max_bond_len_A": None, "max_bond_dev_A": None,
            "topology_sha256": topo["topology_sha256"],
        }

    bi = topo["bond_i"]
    bj = topo["bond_j"]
    b_ideal = topo["bond_ideal"]
    b_kind = topo["bond_kind"]
    b_lens = np.linalg.norm(coords[bi] - coords[bj], axis=-1)
    b_devs = np.abs(b_lens - b_ideal)
    gt22 = b_lens > 2.2
    breaks_cn = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "CN"))
    breaks_op = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "OP"))
    breaks_intra = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "INTRA"))
    breaks_all = breaks_cn + breaks_op + breaks_intra

    # Full non-bonded steric clash check (PR + PP + RR; excluding bonded 1-2 and 1-3 pairs)
    tree = cKDTree(coords)
    pairs20 = tree.query_pairs(2.0, output_type="ndarray")
    excl = topo["excl_12_13"]
    is_p = topo["is_prot_atom"]
    anames = topo["atom_names"]
    cl_pr_15 = cl_pp_15 = cl_rr_15 = cl_all_20 = 0
    if len(pairs20) > 0:
        for ia, ib in pairs20:
            i, j = (int(ia), int(ib)) if ia < ib else (int(ib), int(ia))
            if (i, j) in excl:
                continue
            d = float(np.linalg.norm(coords[i] - coords[j]))
            # Exempt only disulfide SG-SG in [1.75, 2.25] A for <2.0 count (never affects <1.5)
            if d >= 1.75 and anames[i] == "SG" and anames[j] == "SG":
                continue
            if d < 2.0:
                cl_all_20 += 1
            if d < 1.5:
                pi, pj = bool(is_p[i]), bool(is_p[j])
                if pi != pj:
                    cl_pr_15 += 1
                elif pi:
                    cl_pp_15 += 1
                else:
                    cl_rr_15 += 1
    cl_all_15 = cl_pr_15 + cl_pp_15 + cl_rr_15

    # Chirality check (positive signed volume required; near-degenerate < 0.05 A^3 tracked)
    chiral_flips_prot = 0
    chiral_flips_rna = 0
    min_abs_vol = float("inf")
    for c, a, b, d in topo["prot_chirals"]:
        vol = _signed_tetra_vol(coords, c, a, b, d)
        min_abs_vol = min(min_abs_vol, abs(vol))
        if vol <= 0.0:
            chiral_flips_prot += 1
    for c, a, b, d in topo["rna_chirals"]:
        vol = _signed_tetra_vol(coords, c, a, b, d)
        min_abs_vol = min(min_abs_vol, abs(vol))
        if vol <= 0.0:
            chiral_flips_rna += 1
    if not math.isfinite(min_abs_vol):
        min_abs_vol = 0.0

    # Ring piercing check (every ring centroid vs nearby non-ring covalent bonds)
    ring_piercings = 0
    rings = topo["rings"]
    if rings and len(bi) > 0:
        b_mids = 0.5 * (coords[bi] + coords[bj])
        b_tree = cKDTree(b_mids)
        for r_idxs in rings:
            r_pts = coords[r_idxs]
            ctr = r_pts.mean(axis=0)
            rad = float(np.max(np.linalg.norm(r_pts - ctr, axis=-1)))
            cand_bonds = b_tree.query_ball_point(ctr, r=rad + 2.5)
            r_set = set(r_idxs)
            for b_idx in cand_bonds:
                ia, ib = int(bi[b_idx]), int(bj[b_idx])
                if ia in r_set or ib in r_set:
                    continue
                p0, p1 = coords[ia], coords[ib]
                hit = False
                for t_i in range(1, len(r_idxs) - 1):
                    if _segment_intersects_triangle(p0, p1, r_pts[0], r_pts[t_i], r_pts[t_i + 1]):
                        hit = True
                        break
                if hit:
                    ring_piercings += 1

    feasible = (
        breaks_all == 0
        and cl_all_15 == 0
        and chiral_flips_prot == 0
        and chiral_flips_rna == 0
        and ring_piercings == 0
    )
    return {
        "all_finite": True,
        "feasible": bool(feasible),
        "breaks_all_ccd_gt22": breaks_all,
        "breaks_cn_gt22": breaks_cn,
        "breaks_op_gt22": breaks_op,
        "breaks_intra_gt22": breaks_intra,
        "clashes_all_lt15": cl_all_15,
        "clashes_pr_lt15": cl_pr_15,
        "clashes_pp_lt15": cl_pp_15,
        "clashes_rr_lt15": cl_rr_15,
        "clashes_all_lt20": cl_all_20,
        "chiral_flips_prot": chiral_flips_prot,
        "chiral_flips_rna": chiral_flips_rna,
        "min_abs_chiral_vol_A3": round(min_abs_vol, 6),
        "ring_piercings": ring_piercings,
        "max_bond_len_A": round(float(np.max(b_lens)) if len(b_lens) else 0.0, 6),
        "max_bond_dev_A": round(float(np.max(b_devs)) if len(b_devs) else 0.0, 6),
        "topology_sha256": topo["topology_sha256"],
    }


# =============================================================================
# 3. STAGE 1: DETERMINISTIC SE(3)-EQUIVARIANT 3-POINT TERMINAL RE-SEEDING
# =============================================================================
def _unit_vec(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        return None
    return v / n


def _build_orthonormal_frame(u_axis: np.ndarray, ref_vec: np.ndarray, min_sin: float = 0.1) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Builds exact right-handed SE(3)-equivariant orthonormal basis (e1, e2, e3) from two
    non-collinear vectors: e1 = unit(u_axis), e2 = unit(ref_vec - proj_{e1}(ref_vec)), e3 = e1 x e2.
    Returns None if degenerate or collinear (sin(theta) < min_sin)."""
    e1 = _unit_vec(u_axis)
    r_u = _unit_vec(ref_vec)
    if e1 is None or r_u is None:
        return None
    perp = r_u - float(np.dot(r_u, e1)) * e1
    sin_th = float(np.linalg.norm(perp))
    if not math.isfinite(sin_th) or sin_th < min_sin:
        return None
    e2 = perp / sin_th
    e3 = np.cross(e1, e2)
    e3 = e3 / float(np.linalg.norm(e3))
    return e1, e2, e3


def _stage1_terminal_reseed_fp64(coords: np.ndarray, topo: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """SE(3)-equivariant 3-point local-frame terminal covalent re-seeding.
    Fails closed explicitly if anchors are broken, collinear, or both C-term oxygens are broken."""
    x = coords.copy()
    reseeded_atoms: List[Dict[str, Any]] = []
    res_atoms = topo["res_atoms"]
    res_kind_map = topo["res_kind_map"]
    chain_min_max = topo["chain_min_max"]

    for (cid, rid), amap in sorted(res_atoms.items()):
        rk = res_kind_map[(cid, rid)]
        min_r, max_r = chain_min_max[cid]

        # A. Protein C-terminal carboxylate O / OXT (both directions handled identically!)
        if rk == "PROT" and rid == max_r and ("OXT" in amap):
            idx_ca, idx_c, idx_o, idx_oxt = amap["CA"], amap["C"], amap["O"], amap["OXT"]
            d_co = float(np.linalg.norm(x[idx_c] - x[idx_o]))
            d_coxt = float(np.linalg.norm(x[idx_c] - x[idx_oxt]))
            o_bad = d_co > 2.2
            oxt_bad = d_coxt > 2.2
            if o_bad or oxt_bad:
                if o_bad and oxt_bad:
                    return x, {"ok": False, "error": f"LOCALREL_BOTH_CTERM_OXYGENS_BROKEN_{cid}_{rid}"}
                d_cac = float(np.linalg.norm(x[idx_c] - x[idx_ca]))
                if not (1.0 <= d_cac <= 2.2):
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_ANCHOR_CA_C_BROKEN_{cid}_{rid}_{d_cac:.3f}"}
                idx_good, idx_bad, bad_name = (idx_oxt, idx_o, "O") if o_bad else (idx_o, idx_oxt, "OXT")
                d_good = d_coxt if o_bad else d_co
                if not (0.9 <= d_good <= 1.8):
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_ANCHOR_O_OUT_OF_RANGE_{cid}_{rid}_{d_good:.3f}"}
                frame = _build_orthonormal_frame(x[idx_c] - x[idx_ca], x[idx_good] - x[idx_c], min_sin=0.1)
                if frame is None:
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_COLLINEAR_ANCHOR_{cid}_{rid}"}
                e1, e2, _ = frame
                # Place bad oxygen symmetrically on opposite side (-e2) at 1.250 A, angle(CA-C-O)=118 deg
                # vector from C to CA is -e1; angle(-e1, dir) = 118 deg => dot(dir, e1) = cos(62 deg)
                th_rad = math.radians(180.0 - 118.0)  # 62 deg from +e1
                new_pos = x[idx_c] + 1.250 * (math.cos(th_rad) * e1 - math.sin(th_rad) * e2)
                disp = float(np.linalg.norm(new_pos - x[idx_bad]))
                x[idx_bad] = new_pos
                reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": bad_name, "disp_A": round(disp, 6)})

        # B. RNA 5'-terminal phosphate P, OP1, OP2, OP3 anchored on 3 non-collinear atoms (C4', C5', O5')
        if rk == "RNA" and rid == min_r:
            idx_c4, idx_c5, idx_o5, idx_p = amap["C4'"], amap["C5'"], amap["O5'"], amap["P"]
            op_names = [nm for nm in ("OP1", "OP2", "OP3") if nm in amap]
            d_po5 = float(np.linalg.norm(x[idx_p] - x[idx_o5]))
            op_bad = any(float(np.linalg.norm(x[amap[nm]] - x[idx_p])) > 2.2 for nm in op_names)
            if d_po5 > 2.2 or op_bad:
                d_c4c5 = float(np.linalg.norm(x[idx_c5] - x[idx_c4]))
                d_c5o5 = float(np.linalg.norm(x[idx_o5] - x[idx_c5]))
                if d_c4c5 > 2.2 or d_c5o5 > 2.2 or d_c4c5 < 0.8 or d_c5o5 < 0.8:
                    return x, {"ok": False, "error": f"LOCALREL_5P_ANCHOR_C4_C5_O5_BROKEN_{cid}_{rid}"}
                # Right-handed orthonormal basis from non-collinear (C5'->O5', C5'->C4')
                frame = _build_orthonormal_frame(x[idx_o5] - x[idx_c5], x[idx_c4] - x[idx_c5], min_sin=0.1)
                if frame is None:
                    return x, {"ok": False, "error": f"LOCALREL_5P_COLLINEAR_ANCHOR_{cid}_{rid}"}
                e1, e2, _ = frame
                # Trans-staggered P: dihedral(C4'-C5'-O5'-P) = 180 deg -> in -e2 half-plane, angle(C5'-O5'-P) = 120.5 deg
                alpha = math.radians(180.0 - 120.5)  # 59.5 deg from +e1
                p_dir = math.cos(alpha) * e1 - math.sin(alpha) * e2
                new_p = x[idx_o5] + 1.600 * p_dir
                disp_p = float(np.linalg.norm(new_p - x[idx_p]))
                x[idx_p] = new_p
                reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": "P", "disp_A": round(disp_p, 6)})

                # Build right-handed orthonormal frame along (O5' -> P) with reference (O5' -> C5') for tetrahedral OP1/OP2/OP3
                p_frame = _build_orthonormal_frame(new_p - x[idx_o5], x[idx_c5] - x[idx_o5], min_sin=0.1)
                assert p_frame is not None
                pe1, pe2, pe3 = p_frame
                # Angle(O5'-P-OPk) = 109.4712 deg -> angle from +pe1 is 180 - 109.4712 = 70.5288 deg
                tet = math.radians(180.0 - 109.47122063449069)
                azimuths = {"OP1": 0.0, "OP2": 2.0 * math.pi / 3.0, "OP3": 4.0 * math.pi / 3.0}
                for nm in op_names:
                    phi = azimuths[nm]
                    op_dir = (
                        math.cos(tet) * pe1
                        + math.sin(tet) * (math.cos(phi) * pe2 + math.sin(phi) * pe3)
                    )
                    new_op = new_p + 1.485 * op_dir
                    idx_op = amap[nm]
                    disp_op = float(np.linalg.norm(new_op - x[idx_op]))
                    x[idx_op] = new_op
                    reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": nm, "disp_A": round(disp_op, 6)})

    max_d = max((r["disp_A"] for r in reseeded_atoms), default=0.0)
    return x, {
        "ok": True,
        "n_reseeded_atoms": len(reseeded_atoms),
        "stage1_reseed_max_disp_A": round(max_d, 6),
        "reseeded_atoms": reseeded_atoms,
    }


# =============================================================================
# 4. STAGE 2: EXACT SE(3)- & PERMUTATION-EQUIVARIANT CPU FP64 RELAXATION
# =============================================================================
def _build_local_13_pairs_canonical(coords_s1: np.ndarray, topo: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds canonical 1-3 angle distance restraints (only where BOTH flanking bonds are <= 2.2 A
    after Stage 1 and the 1-3 distance is physical in [1.8, 3.6] A)."""
    n_atoms = int(topo["n_atoms"])
    bi = topo["bond_i"]
    bj = topo["bond_j"]
    b_lens = np.linalg.norm(coords_s1[bi] - coords_s1[bj], axis=-1)
    adj_ok: List[List[int]] = [[] for _ in range(n_atoms)]
    for ia, ib, dl in zip(bi.tolist(), bj.tolist(), b_lens.tolist()):
        if dl <= 2.2:
            adj_ok[ia].append(ib)
            adj_ok[ib].append(ia)
    canon_keys = topo["canon_keys"]
    seen: Dict[Tuple[int, int], float] = {}
    for u in range(n_atoms):
        nbs = adj_ok[u]
        for a_i in range(len(nbs)):
            for b_i in range(a_i + 1, len(nbs)):
                x, y = nbs[a_i], nbs[b_i]
                p = (x, y) if canon_keys[x] < canon_keys[y] else (y, x)
                if p in seen:
                    continue
                d13 = float(np.linalg.norm(coords_s1[x] - coords_s1[y]))
                if 1.8 <= d13 <= 3.6:
                    seen[p] = d13
    items = sorted(seen.items(), key=lambda kv: (canon_keys[kv[0][0]], canon_keys[kv[0][1]]))
    if not items:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    return (
        np.array([kv[0][0] for kv in items], dtype=np.int64),
        np.array([kv[0][1] for kv in items], dtype=np.int64),
        np.array([kv[1] for kv in items], dtype=np.float64),
    )


def _refresh_nonbonded_pairs_canonical(
    coords: np.ndarray,
    topo: Dict[str, Any],
    *,
    pr_cut: float,
    same_cut: float,
    search_r: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns canonically sorted non-bonded steric pair list (i, j, floor_A, weight)."""
    tree = cKDTree(coords)
    raw_pairs = tree.query_pairs(search_r, output_type="ndarray")
    if len(raw_pairs) == 0:
        return (
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
        )
    excl = topo["excl_12_13"]
    is_p = topo["is_prot_atom"]
    anames = topo["atom_names"]
    ck = topo["canon_keys"]
    recs: List[Tuple[Tuple[str, int, str], Tuple[str, int, str], int, int, float, float]] = []
    for ia, ib in raw_pairs:
        a, b = int(ia), int(ib)
        if (min(a, b), max(a, b)) in excl:
            continue
        if ck[a] > ck[b]:
            a, b = b, a
        pi, pj = bool(is_p[a]), bool(is_p[b])
        if pi != pj:
            fl, wt = pr_cut, 120.0
        else:
            # Exempt covalent disulfide SG-SG from >1.90 repulsion; still protect <1.75
            if anames[a] == "SG" and anames[b] == "SG":
                fl, wt = 1.80, 120.0
            else:
                fl, wt = same_cut, 110.0
        recs.append((ck[a], ck[b], a, b, fl, wt))
    recs.sort(key=lambda r: (r[0], r[1]))
    if not recs:
        return (
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64),
        )
    return (
        np.array([r[2] for r in recs], dtype=np.int64),
        np.array([r[3] for r in recs], dtype=np.int64),
        np.array([r[4] for r in recs], dtype=np.float64),
        np.array([r[5] for r in recs], dtype=np.float64),
    )


def _compute_pr_interface_dist_matrix_drift(coords_raw: np.ndarray, coords_out: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    """Computes drift of PR representative atom (CA vs C1') interface distance matrix (< 12 A in raw)."""
    anames = topo["atom_names"]
    is_p = topo["is_prot_atom"]
    ca_idx = np.array([i for i in range(topo["n_atoms"]) if is_p[i] and anames[i] == "CA"], dtype=np.int64)
    c1_idx = np.array([i for i in range(topo["n_atoms"]) if (not is_p[i]) and anames[i] == "C1'"], dtype=np.int64)
    if len(ca_idx) == 0 or len(c1_idx) == 0:
        return {"n_iface_pairs_lt12A": 0, "max_abs_drift_A": 0.0, "rms_drift_A": 0.0}
    d_raw = np.linalg.norm(coords_raw[ca_idx, None, :] - coords_raw[None, c1_idx, :], axis=-1)
    mask = d_raw < 12.0
    if not np.any(mask):
        return {"n_iface_pairs_lt12A": 0, "max_abs_drift_A": 0.0, "rms_drift_A": 0.0}
    d_out = np.linalg.norm(coords_out[ca_idx, None, :] - coords_out[None, c1_idx, :], axis=-1)
    diff = np.abs(d_out[mask] - d_raw[mask])
    return {
        "n_iface_pairs_lt12A": int(np.sum(mask)),
        "max_abs_drift_A": round(float(np.max(diff)), 6),
        "rms_drift_A": round(float(np.sqrt(np.mean(diff ** 2))), 6),
    }


def _accum_pair_grad_canonical(
    grad: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    f_ij: np.ndarray,
    canon_rank: Sequence[int],
) -> None:
    """Permutation-invariant FP64 gradient accumulation: accumulates into grad[idx_i] (+f_ij)
    and grad[idx_j] (-f_ij) in deterministic canonical edge order."""
    # Because idx_i, idx_j are ALREADY sorted in canonical (ck[i], ck[j]) order, sequential
    # accumulation on each atom follows exact canonical neighbor order regardless of raw storage!
    for k in range(len(idx_i)):
        ia = int(idx_i[k])
        ib = int(idx_j[k])
        fv = f_ij[k]
        grad[ia, 0] += fv[0]; grad[ia, 1] += fv[1]; grad[ia, 2] += fv[2]
        grad[ib, 0] -= fv[0]; grad[ib, 1] -= fv[1]; grad[ib, 2] -= fv[2]


def run_blind_localrel_v3_single_slot(
    coords_raw_in: np.ndarray,
    topo: Dict[str, Any],
    *,
    max_steps: int = 320,
    refresh_every: int = 32,
    pr_cut: float = 2.35,
    same_cut: float = 2.15,
    step_lr: float = 0.04,
    max_atom_step_A: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Single-slot blind deterministic LocalRel v3 (CPU FP64, exact SE(3)- & permutation-equivariant).
    Zero reference access, zero cross-slot info, single pass, explicit fail-closed on bad anchors."""
    t0 = time.perf_counter()
    coords_raw = np.asarray(coords_raw_in, dtype=np.float64)
    n_atoms = int(topo["n_atoms"])
    if coords_raw.shape != (n_atoms, 3) or not np.isfinite(coords_raw).all():
        return coords_raw.copy(), {
            "status": "LOCALREL_FAILED_NONFINITE_OR_BAD_SHAPE",
            "ok": False, "wall_s": round(time.perf_counter() - t0, 4),
        }

    geom_before = verify_full_complex_geometry_fp64(coords_raw, topo)

    # Stage 1: SE(3)-equivariant 3-point terminal covalent re-seeding
    x_s1, s1_meta = _stage1_terminal_reseed_fp64(coords_raw, topo)
    if not s1_meta["ok"]:
        return x_s1, {
            "status": str(s1_meta["error"]),
            "ok": False,
            "geom_before": geom_before,
            "geom_after": verify_full_complex_geometry_fp64(x_s1, topo),
            "stage1": s1_meta,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    geom_after_s1 = verify_full_complex_geometry_fp64(x_s1, topo)
    need_stage2 = (
        (not geom_after_s1["feasible"])
        or (geom_after_s1["max_bond_dev_A"] > 0.25)
        or (geom_after_s1["clashes_all_lt20"] > 0)
    )

    if not need_stage2:
        tot_disp = np.linalg.norm(x_s1 - coords_raw, axis=-1)
        return x_s1, {
            "status": "LOCALREL_COMPLETED_STAGE1_ONLY",
            "ok": True,
            "stage1": s1_meta,
            "stage2_triggered": False,
            "stage2_steps_run": 0,
            "stage2_relax_rms_disp_A": 0.0,
            "stage2_relax_max_disp_A": 0.0,
            "total_rms_disp_A": round(float(np.sqrt(np.mean(tot_disp ** 2))), 6),
            "total_max_disp_A": round(float(np.max(tot_disp)), 6),
            "iface_dist_drift": _compute_pr_interface_dist_matrix_drift(coords_raw, x_s1, topo),
            "geom_before": geom_before,
            "geom_after": geom_after_s1,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    # Build active zone for Stage 2 anchor tether (within 8 A of any broken bond or <2.0 A clash)
    bi = topo["bond_i"]
    bj = topo["bond_j"]
    b_ideal = topo["bond_ideal"]
    b_lens_s1 = np.linalg.norm(x_s1[bi] - x_s1[bj], axis=-1)
    active_atoms: Set[int] = set()
    for ia, ib, dl, idl in zip(bi.tolist(), bj.tolist(), b_lens_s1.tolist(), b_ideal.tolist()):
        if dl > 1.95 or abs(dl - idl) > 0.25:
            active_atoms.add(ia); active_atoms.add(ib)
    tree_s1 = cKDTree(x_s1)
    excl = topo["excl_12_13"]
    for ia, ib in tree_s1.query_pairs(2.15, output_type="ndarray"):
        a, b = int(ia), int(ib)
        if (min(a, b), max(a, b)) not in excl:
            active_atoms.add(a); active_atoms.add(b)
    for rec in s1_meta["reseeded_atoms"]:
        active_atoms.add(topo["res_atoms"][(rec["chain"], rec["res_id"])][rec["atom"]])

    if active_atoms:
        act_arr = np.array(sorted(active_atoms), dtype=np.int64)
        d_to_act, _ = cKDTree(x_s1[act_arr]).query(x_s1)
        tether_w = np.where(d_to_act < 8.0, 0.05, 8.0).astype(np.float64)
    else:
        tether_w = np.full(n_atoms, 2.0, dtype=np.float64)

    # Local 1-3 angle distance restraints (from Stage 1 coordinates where flanking bonds valid)
    l13_i, l13_j, l13_d0 = _build_local_13_pairs_canonical(x_s1, topo)

    # Chiral targets: enforce positive signed volume >= max(0.5, 0.5 * v0_pos)
    all_chirals = list(topo["prot_chirals"]) + list(topo["rna_chirals"])
    chiral_floors: List[float] = []
    for c, a, b, d in all_chirals:
        v0 = _signed_tetra_vol(x_s1, c, a, b, d)
        chiral_floors.append(max(0.8, 0.6 * v0) if v0 > 0.2 else 1.2)

    # Stage 2: Exact SE(3)- & permutation-equivariant isotropic per-atom RMS-scaled GD (CPU FP64)
    x = x_s1.copy()
    rms_v = np.zeros(n_atoms, dtype=np.float64)
    beta = 0.90
    eps = 1e-8
    nb_i = nb_j = nb_fl = nb_wt = None
    canon_rank = topo["raw_to_canon_rank"]
    steps_run = 0

    for st in range(max_steps):
        if st % refresh_every == 0:
            nb_i, nb_j, nb_fl, nb_wt = _refresh_nonbonded_pairs_canonical(
                x, topo, pr_cut=pr_cut, same_cut=same_cut, search_r=3.8
            )
        grad = np.zeros((n_atoms, 3), dtype=np.float64)

        # 1. All canonical CCD bonds (harmonic with exact ideal lengths; stronger for long breaks)
        dv = x[bi] - x[bj]
        dist = np.linalg.norm(dv, axis=-1)
        safe_dist = np.where(dist > 1e-9, dist, 1e-9)
        diff_b = dist - b_ideal
        # Smooth Huber-like saturation above 2.0 A so 36 A O3'-P breaks pull cleanly without explosion
        abs_db = np.abs(diff_b)
        scale_b = np.where(abs_db <= 2.0, 2.0 * 4000.0 * diff_b, 2.0 * 4000.0 * 2.0 * np.sign(diff_b))
        f_b = (scale_b / safe_dist)[:, None] * dv
        _accum_pair_grad_canonical(grad, bi, bj, f_b, canon_rank)

        # 2. Local 1-3 angle distance restraints
        if len(l13_i) > 0:
            dv13 = x[l13_i] - x[l13_j]
            d13 = np.linalg.norm(dv13, axis=-1)
            sd13 = np.where(d13 > 1e-9, d13, 1e-9)
            f_13 = (2.0 * 150.0 * (d13 - l13_d0) / sd13)[:, None] * dv13
            _accum_pair_grad_canonical(grad, l13_i, l13_j, f_13, canon_rank)

        # 3. Full non-bonded steric repulsion (PR + PP + RR)
        if nb_i is not None and len(nb_i) > 0:
            dvn = x[nb_i] - x[nb_j]
            dn = np.linalg.norm(dvn, axis=-1)
            viol = nb_fl - dn
            active_nb = viol > 0.0
            if np.any(active_nb):
                ni_a = nb_i[active_nb]; nj_a = nb_j[active_nb]
                dvn_a = dvn[active_nb]; dn_a = dn[active_nb]
                viol_a = viol[active_nb]; wt_a = nb_wt[active_nb]
                # Guard exact zero-distance overlap deterministically along canonical direction if dn < 1e-7
                # (for zero-distance overlap, use anchor tether difference or bond neighbor vector; remains SE(3)!)
                zero_m = dn_a < 1e-7
                if np.any(zero_m):
                    for zk in np.where(zero_m)[0]:
                        ia, ib = int(ni_a[zk]), int(nj_a[zk])
                        # Use bonded neighbor of ia minus bonded neighbor of ib (SE(3)-equivariant!)
                        ref_a = x[bi[bj == ia][0]] if np.any(bj == ia) else (x[bj[bi == ia][0]] if np.any(bi == ia) else x[ia])
                        ref_b = x[bi[bj == ib][0]] if np.any(bj == ib) else (x[bj[bi == ib][0]] if np.any(bi == ib) else x[ib])
                        v_sep = ref_a - ref_b
                        nv = float(np.linalg.norm(v_sep))
                        if nv > 1e-9:
                            dvn_a[zk] = (v_sep / nv) * 1e-5
                            dn_a[zk] = 1e-5
                sdn = np.where(dn_a > 1e-9, dn_a, 1e-9)
                # Smooth C1 two-tier steric wall: outer [1.80, fl] + hard core (<1.80 A -> +1800)
                hard_viol = np.maximum(0.0, 1.80 - dn_a)
                f_mag = -2.0 * (wt_a * viol_a + 1800.0 * hard_viol) / sdn
                f_nb = f_mag[:, None] * dvn_a
                _accum_pair_grad_canonical(grad, ni_a, nj_a, f_nb, canon_rank)

        # 4. Chiral volume barrier (exact analytical SE(3)-equivariant gradient!)
        for (c, a, b, d), v_fl in zip(all_chirals, chiral_floors):
            v1 = x[a] - x[c]
            v2 = x[b] - x[c]
            v3 = x[d] - x[c]
            vol = float(np.dot(np.cross(v1, v2), v3))
            if vol < v_fl:
                coeff = -2.0 * 300.0 * (v_fl - vol)
                ga = coeff * np.cross(v2, v3)
                gb = coeff * np.cross(v3, v1)
                gd = coeff * np.cross(v1, v2)
                gc = -(ga + gb + gd)
                grad[a] += ga; grad[b] += gb; grad[d] += gd; grad[c] += gc

        # 4b. Ring-centroid steric protection (SE(3)- & permutation-equivariant un-piercing barrier)
        # Repels non-ring, non-bonded-to-ring atoms approaching < 2.20 A of any canonical ring centroid
        rings = topo["rings"]
        if rings:
            r_ctrs = np.array([np.mean(x[r_idxs], axis=0) for r_idxs in rings], dtype=np.float64)
            at_tree = cKDTree(x)
            for r_k, r_idxs in enumerate(rings):
                ctr = r_ctrs[r_k]
                r_set = set(r_idxs)
                # Exclude atoms directly bonded to the ring (1-2 exocyclic substituents like OH, N6, O6, CB)
                near_atoms = sorted(at_tree.query_ball_point(ctr, r=2.30), key=lambda a: canon_rank[a])
                for ai in near_atoms:
                    if ai in r_set:
                        continue
                    if any((min(ai, rj), max(ai, rj)) in excl for rj in r_set):
                        continue
                    dv_r = x[ai] - ctr
                    dr = float(np.linalg.norm(dv_r))
                    if 1e-9 < dr < 2.30:
                        vr = 2.30 - dr
                        fr = (-2.0 * 900.0 * vr / dr) * dv_r
                        grad[ai] += fr
                        # Equal and opposite reaction distributed uniformly across ring vertices (exact 0 net force/torque!)
                        f_ring = (-1.0 / len(r_idxs)) * fr
                        for rj in r_idxs:
                            grad[rj] += f_ring

        # 5. Anchor tether to Stage-1 coordinates (keeps global pose intact)
        grad += (2.0 * tether_w)[:, None] * (x - x_s1)

        # Isotropic per-atom RMS update (100% SE(3)-equivariant because g_norm2 is rotation-invariant!)
        g_norm2 = np.sum(grad * grad, axis=-1)
        rms_v = beta * rms_v + (1.0 - beta) * g_norm2
        # Cosine-decayed lr for crisp convergence
        lr_t = step_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * st / max_steps)))
        step = -(lr_t / np.sqrt(rms_v + 1.0))[:, None] * grad
        step_norms = np.linalg.norm(step, axis=-1)
        cap_scale = np.where(step_norms > max_atom_step_A, max_atom_step_A / np.maximum(step_norms, 1e-12), 1.0)
        x = x + cap_scale[:, None] * step
        steps_run = st + 1

        # Fixed-budget execution (no discontinuous early-stop branching -> exact SE(3) continuity!)

    if not np.isfinite(x).all():
        return x, {"status": "LOCALREL_FAILED_NONFINITE_STAGE2", "ok": False, "wall_s": round(time.perf_counter() - t0, 4)}

    geom_after = verify_full_complex_geometry_fp64(x, topo)
    s2_disp = np.linalg.norm(x - x_s1, axis=-1)
    tot_disp = np.linalg.norm(x - coords_raw, axis=-1)
    return x, {
        "status": "LOCALREL_COMPLETED_FEASIBLE" if geom_after["feasible"] else "LOCALREL_COMPLETED_STILL_INFEASIBLE",
        "ok": True,
        "stage1": s1_meta,
        "stage2_triggered": True,
        "stage2_steps_run": steps_run,
        "stage2_relax_rms_disp_A": round(float(np.sqrt(np.mean(s2_disp ** 2))), 6),
        "stage2_relax_max_disp_A": round(float(np.max(s2_disp)), 6),
        "total_rms_disp_A": round(float(np.sqrt(np.mean(tot_disp ** 2))), 6),
        "total_max_disp_A": round(float(np.max(tot_disp)), 6),
        "iface_dist_drift": _compute_pr_interface_dist_matrix_drift(coords_raw, x, topo),
        "geom_before": geom_before,
        "geom_after": geom_after,
        "wall_s": round(time.perf_counter() - t0, 4),
    }
