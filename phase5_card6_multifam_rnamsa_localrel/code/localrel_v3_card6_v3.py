#!/usr/bin/env python3
"""
Phase 5 Card #6 — Blind Deterministic Physical Safety Valve (`LocalRel v3 v3`)
and External Independent Full-Complex FP64 Geometry Verifier (`v3`).

Aligned 1-to-1 with `PHASE5_CARD6_PRELOCK_v1.0.md` + `ERRATA v1.1–v1.4` (closing Codex #1 §262):
  1. Strict canonical topology validation (`build_canonical_topology_v3`):
       - Rejects whitespace-padded / empty / non-str `chain_ids`, `res_names`, `atom_names`, and
         non-bool `is_prot_atom`/`is_rna_atom`;
       - Consecutive 1..L residue IDs per chain, single polymer type/chain, mandatory `ccd_bonds_array`,
         `require_terminal_caps=True` enforcing C-term OXT & 5'-term OP3, allowed bond codes {1,2,5,6},
         zero duplicate normalized edges, exact edge-set match, plus optional `expected_chain_specs`
         AND exact per-residue `expected_chain_sequences`;
       - Symmetric C-terminal carboxylate ideal bond length: BOTH C-O and C-OXT = 1.250 A on
         C-terminal residues carrying OXT (internal peptide C=O = 1.231 A).
  2. External independent FP64 geometry verifier (`verify_full_complex_geometry_v3_fp64`,
     shared identically by RAW and LREL):
       - Both upper (`> 2.20 A`) AND lower (`< 0.85 A`) CCD covalent bond checks;
       - 1-3 angle-neighbor non-collapse guard (`< 1.50 A`);
       - Full non-bonded steric clash check `< 1.50 A` across PR + PP + RR (zero SG-SG exemption < 1.5 A);
       - Expanded canonical chiral centers (non-GLY CA, ILE CB(CA,CG1,CG2), THR CB(CA,OG1,CG2),
         RNA C1'/C2'/C3'/C4') with non-degenerate signed volume floor `vol > 0.05 A^3`;
       - Conservative-radius ring piercing screening (`ring_rad + 0.5 * max_bond_len + 0.5`) with
         closed-tolerance Möller-Trumbore (`t in [-1e-6, 1+1e-6]`).
  3. Stage 1 (`SE(3)`-equivariant 3-point local-frame terminal re-seeding, aligned with E13):
       - Triggers on `> 2.20 A`, `< 0.85 A`, OR oxygen-oxygen collapse `< 1.50 A` (with deterministic
         convention re-seeding OXT on (CA,C,O) when both C-O and C-OXT lie in [0.85, 2.20] A);
       - Reports both `stage1_reseed_max_disp_A` and `stage1_reseed_rms_disp_A`.
  4. Stage 2 (Fixed-budget 320-step CPU FP64 isotropic RMS-scaled GD, aligned with E13):
       - Exact Verlet-skin neighbor-list coverage: rebuilds whenever `st == 0`, `(st - last_nb_step) >= 32`,
         OR `top2_disp_sum >= (search_r - max(pr_cut, same_cut) - 1e-9)` (`1.85 A`) -> mathematically
         guaranteed ZERO missed non-excluded pairs `<= 2.35 A` at every step `0..319` (`0.0 A` diff
         vs `refresh_every=1`!);
       - Split 1-3 restraints: universal all-1-3 non-collapse hard wall (`< 1.85 A` across 100% of
         canonical 1-3 pairs, regardless of initial distance!) PLUS harmonic preservation strictly
         on initial physical `[1.85, 3.60] A` pairs;
       - Unrounded FP64 trigger decision, ring-centroid + ring-planarity penalties, expanded chiral
         volume barrier, `null` empty-interface drift, non-boundary `SE(3)` equivariance `< 1e-8 A`
         and exact permutation equivariance.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

LOCALREL_V3_VERSION = "LOCALREL_V3_V3_CARD6"
LOCALREL_IDEAL_CCD_VERSION = "LOCALREL_IDEAL_CCD_V2_ENGH_HUBER_2001_GELBIN_PARKINSON_1996"
ALLOWED_CCD_BOND_TYPE_CODES = frozenset({1, 2, 5, 6})

_PROT_BB_BONDS: Dict[Tuple[str, str], float] = {
    ("C", "CA"): 1.525,
    ("C", "O"): 1.231,
    ("C", "OXT"): 1.250,
    ("CA", "CB"): 1.530,
    ("CA", "N"): 1.458,
}

_PROT_SIDECHAIN_BONDS: Dict[str, Dict[Tuple[str, str], float]] = {
    "ALA": {}, "GLY": {},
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
    ("O5'", "P"): 1.600, ("OP1", "P"): 1.485, ("OP2", "P"): 1.485, ("OP3", "P"): 1.485,
    ("C5'", "O5'"): 1.423, ("C4'", "C5'"): 1.510, ("C4'", "O4'"): 1.453, ("C1'", "O4'"): 1.414,
    ("C3'", "C4'"): 1.524, ("C3'", "O3'"): 1.423, ("C2'", "C3'"): 1.525, ("C2'", "O2'"): 1.413,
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
        ("C2", "N2"): 1.341, ("C6", "N1"): 1.393, ("C5", "C6"): 1.415, ("C6", "O6"): 1.239,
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
    ("C", "N"): 1.329,
    ("O3'", "P"): 1.607,
}
CTERM_CARBOXYLATE_CO_IDEAL_A = 1.250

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

PLANAR_AROMATIC_RINGS: Dict[str, List[List[str]]] = {
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [["CG", "CD1", "NE1", "CE2", "CD2"], ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]],
    "A": [["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "G": [["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "C": [["N1", "C2", "N3", "C4", "C5", "C6"]],
    "U": [["N1", "C2", "N3", "C4", "C5", "C6"]],
}


def build_ideal_ccd_bond_lookup() -> Dict[Tuple[str, str, str], float]:
    lut: Dict[Tuple[str, str, str], float] = {}
    for aa, tpl in CANONICAL_PROT_TEMPLATES.items():
        merged = dict(_PROT_BB_BONDS)
        merged.update(_PROT_SIDECHAIN_BONDS[aa])
        for a, b in set(tpl["bonds"]) | {("C", "OXT")}:
            k = (a, b) if a <= b else (b, a)
            if k not in merged:
                raise RuntimeError(f"ERR_IDEAL_CCD_MISSING_PROT_BOND_{aa}_{k}")
            lut[(aa, k[0], k[1])] = float(merged[k])
    for nt, tpl in CANONICAL_RNA_TEMPLATES.items():
        merged = dict(_RNA_SUGAR_PHOS_BONDS)
        merged.update(_RNA_BASE_BONDS[nt])
        for a, b in set(tpl["bonds"]) | {("OP3", "P")}:
            k = (a, b) if a <= b else (b, a)
            if k not in merged:
                raise RuntimeError(f"ERR_IDEAL_CCD_MISSING_RNA_BOND_{nt}_{k}")
            lut[(nt, k[0], k[1])] = float(merged[k])
    return lut


IDEAL_INTRA_BOND_LUT: Dict[Tuple[str, str, str], float] = build_ideal_ccd_bond_lookup()


def ideal_ccd_table_sha256() -> str:
    lines = [f"{k[0]}|{k[1]}|{k[2]}|{v:.6f}" for k, v in sorted(IDEAL_INTRA_BOND_LUT.items())]
    lines += [f"POLY|{k[0]}|{k[1]}|{v:.6f}" for k, v in sorted(POLYMER_LINKAGE_IDEAL_BONDS.items())]
    lines.append(f"CTERM_CO|{CTERM_CARBOXYLATE_CO_IDEAL_A:.6f}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _strict_int(val: Any, label: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise RuntimeError(f"ERR_NON_INT_{label}_{type(val).__name__}")
    return int(val)


def _strict_bool(val: Any, label: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise RuntimeError(f"ERR_NON_BOOL_{label}_{type(val).__name__}")
    return bool(val)


def _strict_clean_token(val: Any, label: str, *, require_upper: bool = False) -> str:
    if type(val) is not str or len(val) == 0 or val != val.strip() or any(ch.isspace() for ch in val):
        raise RuntimeError(f"ERR_TOPO_BAD_TOKEN_{label}_{val!r}")
    if require_upper and val != val.upper():
        raise RuntimeError(f"ERR_TOPO_NON_UPPER_TOKEN_{label}_{val!r}")
    return val


def build_canonical_topology_v3(
    chain_ids: Sequence[str],
    res_ids: Sequence[int],
    res_names: Sequence[str],
    atom_names: Sequence[str],
    is_prot_atom: Sequence[bool],
    is_rna_atom: Sequence[bool],
    *,
    ccd_bonds_array: Sequence[Sequence[Any]],
    require_terminal_caps: bool = True,
    expected_chain_specs: Optional[Dict[str, Tuple[str, int]]] = None,
    expected_chain_sequences: Optional[Dict[str, Tuple[str, Sequence[str]]]] = None,
) -> Dict[str, Any]:
    """Strict canonical 20-AA + 4-RNA topology validator & descriptor (E9 + E13)."""
    n_atoms = len(atom_names)
    if n_atoms == 0 or not (len(chain_ids) == len(res_ids) == len(res_names) == len(is_prot_atom) == len(is_rna_atom) == n_atoms):
        raise RuntimeError("ERR_TOPO_LENGTH_MISMATCH")

    canon_keys: List[Tuple[str, int, str]] = []
    clean_cids: List[str] = []
    clean_rids: List[int] = []
    clean_rnames: List[str] = []
    clean_anames: List[str] = []
    clean_is_p: List[bool] = []
    clean_is_r: List[bool] = []
    res_atoms: Dict[Tuple[str, int], Dict[str, int]] = {}
    res_name_map: Dict[Tuple[str, int], str] = {}
    res_kind_map: Dict[Tuple[str, int], str] = {}
    chain_res_ids: Dict[str, Set[int]] = {}
    chain_kinds: Dict[str, Set[str]] = {}

    for idx in range(n_atoms):
        cid = _strict_clean_token(chain_ids[idx], "chain_id")
        rid = _strict_int(res_ids[idx], "res_id")
        if rid < 1:
            raise RuntimeError(f"ERR_TOPO_NONPOSITIVE_RES_ID_{cid}_{rid}")
        rname = _strict_clean_token(res_names[idx], "res_name", require_upper=True)
        aname = _strict_clean_token(atom_names[idx], "atom_name")
        ip = _strict_bool(is_prot_atom[idx], "is_prot_atom")
        ir = _strict_bool(is_rna_atom[idx], "is_rna_atom")
        if ip == ir:
            raise RuntimeError(f"ERR_TOPO_ATOM_TYPE_AMBIGUOUS_{idx}")
        rk = "PROT" if ip else "RNA"
        ck = (cid, rid, aname)
        canon_keys.append(ck)
        clean_cids.append(cid); clean_rids.append(rid)
        clean_rnames.append(rname); clean_anames.append(aname)
        clean_is_p.append(ip); clean_is_r.append(ir)
        rk_key = (cid, rid)
        if rk_key in res_name_map and (res_name_map[rk_key] != rname or res_kind_map[rk_key] != rk):
            raise RuntimeError(f"ERR_TOPO_MIXED_RESIDUE_{rk_key}")
        res_name_map[rk_key] = rname
        res_kind_map[rk_key] = rk
        res_atoms.setdefault(rk_key, {})[aname] = idx
        chain_res_ids.setdefault(cid, set()).add(rid)
        chain_kinds.setdefault(cid, set()).add(rk)

    if len(set(canon_keys)) != n_atoms:
        raise RuntimeError("ERR_TOPO_DUPLICATE_CANONICAL_ATOM_KEY")

    # Enforce single polymer type per chain, consecutive 1..L_chain numbering, and optional specs/sequences!
    chain_min_max: Dict[str, Tuple[int, int]] = {}
    for cid, rset in sorted(chain_res_ids.items()):
        if len(chain_kinds[cid]) != 1:
            raise RuntimeError(f"ERR_TOPO_MIXED_POLYMER_TYPE_IN_CHAIN_{cid}")
        exp_rset = set(range(1, len(rset) + 1))
        if rset != exp_rset:
            raise RuntimeError(f"ERR_TOPO_NONCONSECUTIVE_RES_IDS_{cid}_OBS_{sorted(rset)[:5]}_LEN_{len(rset)}")
        ckind = next(iter(chain_kinds[cid]))
        chain_min_max[cid] = (1, len(rset))
        if expected_chain_specs is not None:
            if cid not in expected_chain_specs:
                raise RuntimeError(f"ERR_TOPO_UNEXPECTED_CHAIN_{cid}")
            exp_k, exp_l = expected_chain_specs[cid]
            if ckind != exp_k or len(rset) != exp_l:
                raise RuntimeError(f"ERR_TOPO_CHAIN_SPEC_MISMATCH_{cid}")
        if expected_chain_sequences is not None:
            if cid not in expected_chain_sequences:
                raise RuntimeError(f"ERR_TOPO_UNEXPECTED_CHAIN_SEQ_{cid}")
            exp_k, exp_seq = expected_chain_sequences[cid]
            obs_seq = [res_name_map[(cid, r)] for r in range(1, len(rset) + 1)]
            if ckind != exp_k or obs_seq != list(exp_seq):
                raise RuntimeError(f"ERR_TOPO_CHAIN_SEQUENCE_MISMATCH_{cid}")
    if expected_chain_specs is not None and set(chain_res_ids.keys()) != set(expected_chain_specs.keys()):
        raise RuntimeError("ERR_TOPO_MISSING_EXPECTED_CHAIN")
    if expected_chain_sequences is not None and set(chain_res_ids.keys()) != set(expected_chain_sequences.keys()):
        raise RuntimeError("ERR_TOPO_MISSING_EXPECTED_CHAIN_SEQ")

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
            is_cterm_oxt = False
            if rid == max_r:
                if require_terminal_caps or ("OXT" in amap):
                    exp_atoms.add("OXT")
                    exp_intra.add(("C", "OXT"))
                    is_cterm_oxt = True
            if set(amap.keys()) != exp_atoms:
                raise RuntimeError(f"ERR_TOPO_PROT_ATOMSET_MISMATCH_{cid}_{rid}_{rname}")
            for a, b in sorted(exp_intra):
                k_ab = (a, b) if a <= b else (b, a)
                if is_cterm_oxt and k_ab in (("C", "O"), ("C", "OXT")):
                    ideal_d = CTERM_CARBOXYLATE_CO_IDEAL_A
                else:
                    ideal_d = IDEAL_INTRA_BOND_LUT[(rname, k_ab[0], k_ab[1])]
                ia, ib = amap[a], amap[b]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (ideal_d, "INTRA")
            nxt = (cid, rid + 1)
            if nxt in res_atoms:
                ia, ib = amap["C"], res_atoms[nxt]["N"]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (POLYMER_LINKAGE_IDEAL_BONDS[("C", "N")], "CN")
        else:
            if rname not in CANONICAL_RNA_TEMPLATES:
                raise RuntimeError(f"ERR_TOPO_UNSUPPORTED_RNA_RES_{rname}")
            tpl = CANONICAL_RNA_TEMPLATES[rname]
            exp_atoms = set(tpl["atoms"])
            exp_intra = set(tpl["bonds"])
            if rid == min_r:
                if require_terminal_caps or ("OP3" in amap):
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
            nxt = (cid, rid + 1)
            if nxt in res_atoms:
                ia, ib = amap["O3'"], res_atoms[nxt]["P"]
                p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
                expected_bonds[p] = (POLYMER_LINKAGE_IDEAL_BONDS[("O3'", "P")], "OP")

    if ccd_bonds_array is None:
        raise RuntimeError("ERR_TOPO_MISSING_CCD_BONDS_ARRAY")
    obs_edges: Dict[Tuple[int, int], int] = {}
    for row in ccd_bonds_array:
        if len(row) != 3:
            raise RuntimeError(f"ERR_TOPO_BAD_BOND_ROW_LEN_{len(row)}")
        ia = _strict_int(row[0], "bond_i")
        ib = _strict_int(row[1], "bond_j")
        bcode = _strict_int(row[2], "bond_type_code")
        if ia < 0 or ib < 0 or ia >= n_atoms or ib >= n_atoms or ia == ib:
            raise RuntimeError(f"ERR_TOPO_BAD_BOND_ENDPOINT_{ia}_{ib}")
        if bcode not in ALLOWED_CCD_BOND_TYPE_CODES:
            raise RuntimeError(f"ERR_TOPO_UNSUPPORTED_BOND_CODE_{bcode}")
        p = (ia, ib) if canon_keys[ia] < canon_keys[ib] else (ib, ia)
        if p in obs_edges:
            raise RuntimeError(f"ERR_TOPO_DUPLICATE_BOND_EDGE_{p}")
        obs_edges[p] = bcode
    if set(obs_edges.keys()) != set(expected_bonds.keys()):
        raise RuntimeError(
            f"ERR_TOPO_BONDSET_MISMATCH_OBS_{len(obs_edges)}_EXP_{len(expected_bonds)}"
        )

    sorted_bond_items = sorted(expected_bonds.items(), key=lambda kv: (canon_keys[kv[0][0]], canon_keys[kv[0][1]]))
    bond_i = np.array([kv[0][0] for kv in sorted_bond_items], dtype=np.int64)
    bond_j = np.array([kv[0][1] for kv in sorted_bond_items], dtype=np.int64)
    bond_ideal = np.array([kv[1][0] for kv in sorted_bond_items], dtype=np.float64)
    bond_kind = [kv[1][1] for kv in sorted_bond_items]
    bond_code = [obs_edges[kv[0]] for kv in sorted_bond_items]

    adj: List[List[int]] = [[] for _ in range(n_atoms)]
    for ia, ib in zip(bond_i.tolist(), bond_j.tolist()):
        adj[ia].append(ib); adj[ib].append(ia)
    excl_12_13: Set[Tuple[int, int]] = set()
    pairs_13_set: Set[Tuple[int, int]] = set()
    for u in range(n_atoms):
        for v in adj[u]:
            excl_12_13.add((min(u, v), max(u, v)))
        nbs = adj[u]
        for a_i in range(len(nbs)):
            for b_i in range(a_i + 1, len(nbs)):
                x, y = nbs[a_i], nbs[b_i]
                excl_12_13.add((min(x, y), max(x, y)))
                p13 = (x, y) if canon_keys[x] < canon_keys[y] else (y, x)
                pairs_13_set.add(p13)
    sorted_13 = sorted(pairs_13_set, key=lambda p: (canon_keys[p[0]], canon_keys[p[1]]))
    p13_i = np.array([p[0] for p in sorted_13], dtype=np.int64)
    p13_j = np.array([p[1] for p in sorted_13], dtype=np.int64)

    prot_chirals: List[Tuple[int, int, int, int]] = []
    rna_chirals: List[Tuple[int, int, int, int]] = []
    rings: List[List[int]] = []
    planar_rings: List[List[int]] = []
    for (cid, rid), amap in sorted(res_atoms.items()):
        rname = res_name_map[(cid, rid)]
        rk = res_kind_map[(cid, rid)]
        if rk == "PROT":
            if rname != "GLY":
                prot_chirals.append((amap["CA"], amap["N"], amap["C"], amap["CB"]))
            if rname == "ILE":
                prot_chirals.append((amap["CB"], amap["CA"], amap["CG1"], amap["CG2"]))
            elif rname == "THR":
                prot_chirals.append((amap["CB"], amap["CA"], amap["OG1"], amap["CG2"]))
        else:
            base_n = "N9" if rname in ("A", "G") else "N1"
            rna_chirals.append((amap["C1'"], amap["O4'"], amap["C2'"], amap[base_n]))
            rna_chirals.append((amap["C2'"], amap["C1'"], amap["O2'"], amap["C3'"]))
            rna_chirals.append((amap["C3'"], amap["C4'"], amap["C2'"], amap["O3'"]))
            rna_chirals.append((amap["C4'"], amap["C3'"], amap["O4'"], amap["C5'"]))
        for ring_names in ALL_CANONICAL_RINGS.get(rname, []):
            rings.append([amap[nm] for nm in ring_names])
        for ring_names in PLANAR_AROMATIC_RINGS.get(rname, []):
            planar_rings.append([amap[nm] for nm in ring_names])

    canon_order = sorted(range(n_atoms), key=lambda i: canon_keys[i])
    raw_to_canon_rank = [0] * n_atoms
    for rnk, raw_i in enumerate(canon_order):
        raw_to_canon_rank[raw_i] = rnk

    topo_hash_payload = "\n".join(
        [f"{canon_keys[i][0]}|{canon_keys[i][1]}|{clean_rnames[i]}|{canon_keys[i][2]}" for i in canon_order]
        + [f"B|{canon_keys[ia]}|{canon_keys[ib]}|{d:.6f}|{k}|{bc}" for ia, ib, d, k, bc in zip(bond_i, bond_j, bond_ideal, bond_kind, bond_code)]
    )
    topo_sha = hashlib.sha256(topo_hash_payload.encode("utf-8")).hexdigest()

    return {
        "n_atoms": n_atoms,
        "chain_ids": clean_cids,
        "res_ids": clean_rids,
        "res_names": clean_rnames,
        "atom_names": clean_anames,
        "is_prot_atom": np.array(clean_is_p, dtype=bool),
        "is_rna_atom": np.array(clean_is_r, dtype=bool),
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
        "bond_code": bond_code,
        "p13_i": p13_i,
        "p13_j": p13_j,
        "excl_12_13": excl_12_13,
        "prot_chirals": prot_chirals,
        "rna_chirals": rna_chirals,
        "rings": rings,
        "planar_rings": planar_rings,
        "topology_sha256": topo_sha,
        "ideal_ccd_table_sha256": ideal_ccd_table_sha256(),
    }


def _signed_tetra_vol(coords: np.ndarray, c: int, a: int, b: int, d: int) -> float:
    return float(np.dot(np.cross(coords[a] - coords[c], coords[b] - coords[c]), coords[d] - coords[c]))


def _segment_intersects_triangle_closed(
    p0: np.ndarray, p1: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, tol: float = 1e-6
) -> bool:
    """Closed-tolerance FP64 Möller-Trumbore segment-triangle intersection."""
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
    if u < -tol or u > 1.0 + tol:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < -tol or (u + v) > 1.0 + tol:
        return False
    t = f * float(np.dot(e2, q))
    return -tol <= t <= 1.0 + tol


def verify_full_complex_geometry_v3_fp64(coords_in: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    """External independent FP64 full-complex geometry verifier v3 (shared identically by RAW and LREL; E9)."""
    coords = np.asarray(coords_in, dtype=np.float64)
    n_atoms = int(topo["n_atoms"])
    if coords.shape != (n_atoms, 3):
        raise RuntimeError(f"ERR_COORDS_SHAPE_{coords.shape}_EXP_{(n_atoms, 3)}")
    if not np.isfinite(coords).all():
        return {
            "all_finite": False, "feasible": False,
            "breaks_all_ccd_gt22": None, "breaks_cn_gt22": None, "breaks_op_gt22": None, "breaks_intra_gt22": None,
            "too_short_ccd_bonds_lt085": None, "collapsed_13_pairs_lt15": None,
            "clashes_all_lt15": None, "clashes_pr_lt15": None, "clashes_pp_lt15": None, "clashes_rr_lt15": None,
            "clashes_all_lt20": None, "chiral_flips_or_degen_prot": None, "chiral_flips_or_degen_rna": None,
            "min_chiral_vol_A3": None, "ring_piercings": None,
            "max_bond_len_A": None, "min_bond_len_A": None, "max_bond_dev_A_unrounded": None,
            "topology_sha256": topo["topology_sha256"],
        }

    bi, bj, b_ideal, b_kind = topo["bond_i"], topo["bond_j"], topo["bond_ideal"], topo["bond_kind"]
    b_lens = np.linalg.norm(coords[bi] - coords[bj], axis=-1)
    b_devs = np.abs(b_lens - b_ideal)
    gt22 = b_lens > 2.2
    lt085 = b_lens < 0.85
    breaks_cn = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "CN"))
    breaks_op = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "OP"))
    breaks_intra = int(sum(1 for flag, k in zip(gt22, b_kind) if flag and k == "INTRA"))
    breaks_all = breaks_cn + breaks_op + breaks_intra
    too_short_all = int(np.sum(lt085))

    p13_i, p13_j = topo["p13_i"], topo["p13_j"]
    if len(p13_i) > 0:
        d13 = np.linalg.norm(coords[p13_i] - coords[p13_j], axis=-1)
        collapsed_13 = int(np.sum(d13 < 1.50))
    else:
        collapsed_13 = 0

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
            if d < 1.50:
                pi, pj = bool(is_p[i]), bool(is_p[j])
                if pi != pj:
                    cl_pr_15 += 1
                elif pi:
                    cl_pp_15 += 1
                else:
                    cl_rr_15 += 1
                cl_all_20 += 1
            elif d < 2.0:
                if not (d >= 1.75 and anames[i] == "SG" and anames[j] == "SG"):
                    cl_all_20 += 1
    cl_all_15 = cl_pr_15 + cl_pp_15 + cl_rr_15

    chiral_bad_prot = 0
    chiral_bad_rna = 0
    min_vol = float("inf")
    for c, a, b, d in topo["prot_chirals"]:
        vol = _signed_tetra_vol(coords, c, a, b, d)
        min_vol = min(min_vol, vol)
        if vol <= 0.05:
            chiral_bad_prot += 1
    for c, a, b, d in topo["rna_chirals"]:
        vol = _signed_tetra_vol(coords, c, a, b, d)
        min_vol = min(min_vol, vol)
        if vol <= 0.05:
            chiral_bad_rna += 1
    if not math.isfinite(min_vol):
        min_vol = 0.0

    ring_piercings = 0
    rings = topo["rings"]
    max_blen = float(np.max(b_lens)) if len(b_lens) else 0.0
    if rings and len(bi) > 0:
        b_mids = 0.5 * (coords[bi] + coords[bj])
        b_tree = cKDTree(b_mids)
        for r_idxs in rings:
            r_pts = coords[r_idxs]
            ctr = r_pts.mean(axis=0)
            rad = float(np.max(np.linalg.norm(r_pts - ctr, axis=-1)))
            cand_bonds = b_tree.query_ball_point(ctr, r=rad + 0.5 * max_blen + 0.5)
            r_set = set(r_idxs)
            for b_idx in cand_bonds:
                ia, ib = int(bi[b_idx]), int(bj[b_idx])
                if ia in r_set or ib in r_set:
                    continue
                p0, p1 = coords[ia], coords[ib]
                hit = False
                for t_i in range(1, len(r_idxs) - 1):
                    if _segment_intersects_triangle_closed(p0, p1, r_pts[0], r_pts[t_i], r_pts[t_i + 1]):
                        hit = True
                        break
                if hit:
                    ring_piercings += 1

    feasible = (
        breaks_all == 0
        and too_short_all == 0
        and collapsed_13 == 0
        and cl_all_15 == 0
        and chiral_bad_prot == 0
        and chiral_bad_rna == 0
        and ring_piercings == 0
    )
    return {
        "all_finite": True,
        "feasible": bool(feasible),
        "breaks_all_ccd_gt22": breaks_all,
        "breaks_cn_gt22": breaks_cn,
        "breaks_op_gt22": breaks_op,
        "breaks_intra_gt22": breaks_intra,
        "too_short_ccd_bonds_lt085": too_short_all,
        "collapsed_13_pairs_lt15": collapsed_13,
        "clashes_all_lt15": cl_all_15,
        "clashes_pr_lt15": cl_pr_15,
        "clashes_pp_lt15": cl_pp_15,
        "clashes_rr_lt15": cl_rr_15,
        "clashes_all_lt20": cl_all_20,
        "chiral_flips_or_degen_prot": chiral_bad_prot,
        "chiral_flips_or_degen_rna": chiral_bad_rna,
        "min_chiral_vol_A3": float(min_vol),
        "ring_piercings": ring_piercings,
        "max_bond_len_A": float(max_blen),
        "min_bond_len_A": float(np.min(b_lens)) if len(b_lens) else 0.0,
        "max_bond_dev_A_unrounded": float(np.max(b_devs)) if len(b_devs) else 0.0,
        "topology_sha256": topo["topology_sha256"],
    }


def _unit_vec(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        return None
    return v / n


def _build_orthonormal_frame(u_axis: np.ndarray, ref_vec: np.ndarray, min_sin: float = 0.10) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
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
    """SE(3)-equivariant 3-point local-frame terminal covalent re-seeding (aligned 1-to-1 with E13)."""
    x = coords.copy()
    reseeded_atoms: List[Dict[str, Any]] = []
    res_atoms = topo["res_atoms"]
    res_kind_map = topo["res_kind_map"]
    chain_min_max = topo["chain_min_max"]

    for (cid, rid), amap in sorted(res_atoms.items()):
        rk = res_kind_map[(cid, rid)]
        min_r, max_r = chain_min_max[cid]

        if rk == "PROT" and rid == max_r and ("OXT" in amap):
            idx_ca, idx_c, idx_o, idx_oxt = amap["CA"], amap["C"], amap["O"], amap["OXT"]
            d_co = float(np.linalg.norm(x[idx_c] - x[idx_o]))
            d_coxt = float(np.linalg.norm(x[idx_c] - x[idx_oxt]))
            o_bad = d_co > 2.2 or d_co < 0.85
            oxt_bad = d_coxt > 2.2 or d_coxt < 0.85
            d_o_oxt = float(np.linalg.norm(x[idx_o] - x[idx_oxt]))
            # Deterministic E13 convention: when both C-O and C-OXT lie in [0.85, 2.20] A yet O-OXT < 1.50 A, re-seed OXT on (CA,C,O)!
            if (not o_bad) and (not oxt_bad) and d_o_oxt < 1.50:
                oxt_bad = True
            if o_bad or oxt_bad:
                if o_bad and oxt_bad:
                    return x, {"ok": False, "error": f"LOCALREL_BOTH_CTERM_OXYGENS_BROKEN_{cid}_{rid}"}
                d_cac = float(np.linalg.norm(x[idx_c] - x[idx_ca]))
                if not (1.0 <= d_cac <= 2.2):
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_ANCHOR_CA_C_BROKEN_{cid}_{rid}_{d_cac:.3f}"}
                idx_good, idx_bad, bad_name = (idx_oxt, idx_o, "O") if o_bad else (idx_o, idx_oxt, "OXT")
                d_good = d_coxt if o_bad else d_co
                if not (1.0 <= d_good <= 1.6):
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_ANCHOR_O_OUT_OF_RANGE_{cid}_{rid}_{d_good:.3f}"}
                frame = _build_orthonormal_frame(x[idx_c] - x[idx_ca], x[idx_good] - x[idx_c], min_sin=0.10)
                if frame is None:
                    return x, {"ok": False, "error": f"LOCALREL_CTERM_COLLINEAR_ANCHOR_{cid}_{rid}"}
                e1, e2, _ = frame
                th_rad = math.radians(180.0 - 118.0)
                new_pos = x[idx_c] + CTERM_CARBOXYLATE_CO_IDEAL_A * (math.cos(th_rad) * e1 - math.sin(th_rad) * e2)
                disp = float(np.linalg.norm(new_pos - x[idx_bad]))
                x[idx_bad] = new_pos
                reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": bad_name, "disp_A": float(disp)})

        if rk == "RNA" and rid == min_r:
            idx_c4, idx_c5, idx_o5, idx_p = amap["C4'"], amap["C5'"], amap["O5'"], amap["P"]
            op_names = [nm for nm in ("OP1", "OP2", "OP3") if nm in amap]
            d_po5 = float(np.linalg.norm(x[idx_p] - x[idx_o5]))
            op_bad = any(
                (float(np.linalg.norm(x[amap[nm]] - x[idx_p])) > 2.2 or float(np.linalg.norm(x[amap[nm]] - x[idx_p])) < 0.85)
                for nm in op_names
            )
            op_collapsed = False
            for a_i in range(len(op_names)):
                for b_i in range(a_i + 1, len(op_names)):
                    if float(np.linalg.norm(x[amap[op_names[a_i]]] - x[amap[op_names[b_i]]])) < 1.50:
                        op_collapsed = True
            if d_po5 > 2.2 or d_po5 < 0.85 or op_bad or op_collapsed:
                d_c4c5 = float(np.linalg.norm(x[idx_c5] - x[idx_c4]))
                d_c5o5 = float(np.linalg.norm(x[idx_o5] - x[idx_c5]))
                if not (1.0 <= d_c4c5 <= 2.2 and 1.0 <= d_c5o5 <= 2.2):
                    return x, {"ok": False, "error": f"LOCALREL_5P_ANCHOR_C4_C5_O5_BROKEN_{cid}_{rid}"}
                frame = _build_orthonormal_frame(x[idx_o5] - x[idx_c5], x[idx_c4] - x[idx_c5], min_sin=0.10)
                if frame is None:
                    return x, {"ok": False, "error": f"LOCALREL_5P_COLLINEAR_ANCHOR_{cid}_{rid}"}
                e1, e2, _ = frame
                alpha = math.radians(180.0 - 120.5)
                new_p = x[idx_o5] + 1.600 * (math.cos(alpha) * e1 - math.sin(alpha) * e2)
                disp_p = float(np.linalg.norm(new_p - x[idx_p]))
                x[idx_p] = new_p
                reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": "P", "disp_A": float(disp_p)})
                p_frame = _build_orthonormal_frame(new_p - x[idx_o5], x[idx_c5] - x[idx_o5], min_sin=0.10)
                assert p_frame is not None
                pe1, pe2, pe3 = p_frame
                tet = math.radians(180.0 - 109.47122063449069)
                azimuths = {"OP1": 0.0, "OP2": 2.0 * math.pi / 3.0, "OP3": 4.0 * math.pi / 3.0}
                for nm in op_names:
                    phi = azimuths[nm]
                    op_dir = math.cos(tet) * pe1 + math.sin(tet) * (math.cos(phi) * pe2 + math.sin(phi) * pe3)
                    new_op = new_p + 1.485 * op_dir
                    idx_op = amap[nm]
                    disp_op = float(np.linalg.norm(new_op - x[idx_op]))
                    x[idx_op] = new_op
                    reseeded_atoms.append({"chain": cid, "res_id": rid, "atom": nm, "disp_A": float(disp_op)})

    s1_all_disp = np.linalg.norm(x - coords, axis=-1)
    max_d = max((r["disp_A"] for r in reseeded_atoms), default=0.0)
    return x, {
        "ok": True,
        "n_reseeded_atoms": len(reseeded_atoms),
        "stage1_reseed_max_disp_A": float(max_d),
        "stage1_reseed_rms_disp_A": float(np.sqrt(np.mean(s1_all_disp ** 2))),
        "reseeded_atoms": reseeded_atoms,
    }


def _build_physical_13_targets_canonical(coords_s1: np.ndarray, topo: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserves exact initial physical 1-3 distances strictly within [1.85, 3.60] A.
    (ALL 1-3 pairs — including initial < 1.85 A and > 3.60 A — are unconditionally protected
    against collapse by the separate universal all-1-3 hard wall < 1.85 A in Stage 2; E13 #4!)"""
    p13_i, p13_j = topo["p13_i"], topo["p13_j"]
    if len(p13_i) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    d13 = np.linalg.norm(coords_s1[p13_i] - coords_s1[p13_j], axis=-1)
    keep = (d13 >= 1.85) & (d13 <= 3.60)
    return p13_i[keep], p13_j[keep], d13[keep]


def _refresh_nonbonded_pairs_canonical(
    coords: np.ndarray, topo: Dict[str, Any], *, pr_cut: float, same_cut: float, search_r: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree = cKDTree(coords)
    raw_pairs = tree.query_pairs(search_r, output_type="ndarray")
    if len(raw_pairs) == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))
    excl, is_p, anames, ck = topo["excl_12_13"], topo["is_prot_atom"], topo["atom_names"], topo["canon_keys"]
    recs = []
    for ia, ib in raw_pairs:
        a, b = int(ia), int(ib)
        if (min(a, b), max(a, b)) in excl:
            continue
        if ck[a] > ck[b]:
            a, b = b, a
        pi, pj = bool(is_p[a]), bool(is_p[b])
        if pi != pj:
            fl, wt = pr_cut, 120.0
        elif anames[a] == "SG" and anames[b] == "SG":
            fl, wt = 1.80, 120.0
        else:
            fl, wt = same_cut, 110.0
        recs.append((ck[a], ck[b], a, b, fl, wt))
    recs.sort(key=lambda r: (r[0], r[1]))
    if not recs:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64))
    return (
        np.array([r[2] for r in recs], dtype=np.int64),
        np.array([r[3] for r in recs], dtype=np.int64),
        np.array([r[4] for r in recs], dtype=np.float64),
        np.array([r[5] for r in recs], dtype=np.float64),
    )


def _compute_pr_interface_dist_matrix_drift(coords_raw: np.ndarray, coords_out: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    anames, is_p = topo["atom_names"], topo["is_prot_atom"]
    ca_idx = np.array([i for i in range(topo["n_atoms"]) if is_p[i] and anames[i] == "CA"], dtype=np.int64)
    c1_idx = np.array([i for i in range(topo["n_atoms"]) if (not is_p[i]) and anames[i] == "C1'"], dtype=np.int64)
    if len(ca_idx) == 0 or len(c1_idx) == 0:
        return {"n_iface_pairs_lt12A": 0, "max_abs_drift_A": None, "rms_drift_A": None}
    d_raw = np.linalg.norm(coords_raw[ca_idx, None, :] - coords_raw[None, c1_idx, :], axis=-1)
    mask = d_raw < 12.0
    if not np.any(mask):
        return {"n_iface_pairs_lt12A": 0, "max_abs_drift_A": None, "rms_drift_A": None}
    d_out = np.linalg.norm(coords_out[ca_idx, None, :] - coords_out[None, c1_idx, :], axis=-1)
    diff = np.abs(d_out[mask] - d_raw[mask])
    return {
        "n_iface_pairs_lt12A": int(np.sum(mask)),
        "max_abs_drift_A": float(np.max(diff)),
        "rms_drift_A": float(np.sqrt(np.mean(diff ** 2))),
    }


def _accum_pair_grad_canonical(grad: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray, f_ij: np.ndarray) -> None:
    for k in range(len(idx_i)):
        ia, ib = int(idx_i[k]), int(idx_j[k])
        fv = f_ij[k]
        grad[ia, 0] += fv[0]; grad[ia, 1] += fv[1]; grad[ia, 2] += fv[2]
        grad[ib, 0] -= fv[0]; grad[ib, 1] -= fv[1]; grad[ib, 2] -= fv[2]


def run_blind_localrel_v3_v3_single_slot(
    coords_raw_in: np.ndarray,
    topo: Dict[str, Any],
    *,
    max_steps: int = 320,
    refresh_every: int = 32,
    pr_cut: float = 2.35,
    same_cut: float = 2.15,
    search_r: float = 4.20,
    step_lr: float = 0.04,
    max_atom_step_A: float = 0.25,
    step_observer: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Single-slot blind deterministic LocalRel v3 v3 (CPU FP64, aligned 1-to-1 with Errata v1.4 §E13)."""
    t0 = time.perf_counter()
    skin_margin = float(search_r - max(pr_cut, same_cut))
    if skin_margin <= 0.0:
        raise RuntimeError(f"ERR_LOCALREL_SEARCH_R_LE_CUTOFF_{search_r}_{max(pr_cut, same_cut)}")
    coords_raw = np.asarray(coords_raw_in, dtype=np.float64)
    n_atoms = int(topo["n_atoms"])
    if coords_raw.shape != (n_atoms, 3) or not np.isfinite(coords_raw).all():
        return coords_raw.copy(), {
            "version": LOCALREL_V3_VERSION,
            "status": "LOCALREL_FAILED_NONFINITE_OR_BAD_SHAPE",
            "ok": False, "wall_s": round(time.perf_counter() - t0, 4),
        }

    geom_before = verify_full_complex_geometry_v3_fp64(coords_raw, topo)
    x_s1, s1_meta = _stage1_terminal_reseed_fp64(coords_raw, topo)
    if not s1_meta["ok"]:
        return x_s1, {
            "version": LOCALREL_V3_VERSION,
            "status": str(s1_meta["error"]),
            "ok": False,
            "geom_before": geom_before,
            "geom_after": verify_full_complex_geometry_v3_fp64(x_s1, topo),
            "stage1": s1_meta,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    geom_after_s1 = verify_full_complex_geometry_v3_fp64(x_s1, topo)
    need_stage2 = (
        (not geom_after_s1["feasible"])
        or (geom_after_s1["max_bond_dev_A_unrounded"] > 0.25)
        or (geom_after_s1["clashes_all_lt20"] > 0)
    )
    if not need_stage2:
        tot_disp = np.linalg.norm(x_s1 - coords_raw, axis=-1)
        return x_s1, {
            "version": LOCALREL_V3_VERSION,
            "status": "LOCALREL_COMPLETED_STAGE1_ONLY",
            "ok": True,
            "stage1": s1_meta,
            "stage2_triggered": False,
            "stage2_steps_run": 0,
            "stage2_nb_rebuilds": 0,
            "stage2_relax_rms_disp_A": 0.0,
            "stage2_relax_max_disp_A": 0.0,
            "total_rms_disp_A": float(np.sqrt(np.mean(tot_disp ** 2))),
            "total_max_disp_A": float(np.max(tot_disp)),
            "iface_dist_drift": _compute_pr_interface_dist_matrix_drift(coords_raw, x_s1, topo),
            "geom_before": geom_before,
            "geom_after": geom_after_s1,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    bi, bj, b_ideal = topo["bond_i"], topo["bond_j"], topo["bond_ideal"]
    b_lens_s1 = np.linalg.norm(x_s1[bi] - x_s1[bj], axis=-1)
    active_atoms: Set[int] = set()
    for ia, ib, dl, idl in zip(bi.tolist(), bj.tolist(), b_lens_s1.tolist(), b_ideal.tolist()):
        if dl > 1.95 or dl < 0.90 or abs(dl - idl) > 0.25:
            active_atoms.add(ia); active_atoms.add(ib)
    p13_i, p13_j = topo["p13_i"], topo["p13_j"]
    if len(p13_i) > 0:
        for ia, ib, d13 in zip(p13_i.tolist(), p13_j.tolist(), np.linalg.norm(x_s1[p13_i] - x_s1[p13_j], axis=-1).tolist()):
            if d13 < 1.65:
                active_atoms.add(ia); active_atoms.add(ib)
    tree_s1 = cKDTree(x_s1)
    excl = topo["excl_12_13"]
    for ia, ib in tree_s1.query_pairs(pr_cut, output_type="ndarray"):
        a, b = int(ia), int(ib)
        if (min(a, b), max(a, b)) not in excl:
            active_atoms.add(a); active_atoms.add(b)
    for rec in s1_meta["reseeded_atoms"]:
        active_atoms.add(topo["res_atoms"][(rec["chain"], rec["res_id"])][rec["atom"]])
    all_chirals = list(topo["prot_chirals"]) + list(topo["rna_chirals"])
    for c, a, b, d in all_chirals:
        if _signed_tetra_vol(x_s1, c, a, b, d) <= 0.2:
            active_atoms.update((c, a, b, d))

    if active_atoms:
        act_arr = np.array(sorted(active_atoms), dtype=np.int64)
        d_to_act, _ = cKDTree(x_s1[act_arr]).query(x_s1)
        tether_w = np.where(d_to_act < 8.0, 0.05, 8.0).astype(np.float64)
    else:
        tether_w = np.full(n_atoms, 2.0, dtype=np.float64)

    l13_i, l13_j, l13_d0 = _build_physical_13_targets_canonical(x_s1, topo)
    chiral_floors = [
        max(0.8, 0.6 * _signed_tetra_vol(x_s1, c, a, b, d)) if _signed_tetra_vol(x_s1, c, a, b, d) > 0.2 else 1.5
        for c, a, b, d in all_chirals
    ]

    x = x_s1.copy()
    rms_v = np.zeros(n_atoms, dtype=np.float64)
    beta = 0.90
    nb_i = np.zeros(0, dtype=np.int64)
    nb_j = np.zeros(0, dtype=np.int64)
    nb_fl = np.zeros(0, dtype=np.float64)
    nb_wt = np.zeros(0, dtype=np.float64)
    x_nb_ref: Optional[np.ndarray] = None
    last_nb_step = -1
    n_nb_rebuilds = 0
    canon_rank = topo["raw_to_canon_rank"]

    for st in range(max_steps):
        # Exact Verlet-skin guard: guarantees 100% coverage of all pairs <= 2.35 A at EVERY step! (E13 #3)
        need_rebuild = (st == 0) or ((st - last_nb_step) >= refresh_every)
        if (not need_rebuild) and (x_nb_ref is not None):
            disp_ref = np.linalg.norm(x - x_nb_ref, axis=-1)
            if n_atoms >= 2:
                top2 = np.partition(disp_ref, n_atoms - 2)[-2:]
                a_d, b_d = float(top2[0]), float(top2[1])
                top2_sum = (a_d + b_d) if a_d <= b_d else (b_d + a_d)
            else:
                top2_sum = 0.0
            if top2_sum >= (skin_margin - 1e-9):
                need_rebuild = True
        if need_rebuild:
            nb_i, nb_j, nb_fl, nb_wt = _refresh_nonbonded_pairs_canonical(
                x, topo, pr_cut=pr_cut, same_cut=same_cut, search_r=search_r
            )
            x_nb_ref = x.copy()
            last_nb_step = st
            n_nb_rebuilds += 1

        if step_observer is not None:
            step_observer(st, x, nb_i, nb_j)

        grad = np.zeros((n_atoms, 3), dtype=np.float64)

        # 1. All canonical CCD bonds (exact ideal lengths, smooth Huber saturation above 2.0 A)
        dv = x[bi] - x[bj]
        dist = np.linalg.norm(dv, axis=-1)
        safe_dist = np.where(dist > 1e-9, dist, 1e-9)
        diff_b = dist - b_ideal
        scale_b = np.where(np.abs(diff_b) <= 2.0, 2.0 * 4000.0 * diff_b, 2.0 * 4000.0 * 2.0 * np.sign(diff_b))
        _accum_pair_grad_canonical(grad, bi, bj, (scale_b / safe_dist)[:, None] * dv)

        # 2a. Universal ALL-1-3 non-collapse hard wall (< 1.85 A across 100% of canonical 1-3 pairs; E13 #4!)
        if len(p13_i) > 0:
            dv13_all = x[p13_i] - x[p13_j]
            d13_all = np.linalg.norm(dv13_all, axis=-1)
            hard_m = d13_all < 1.85
            if np.any(hard_m):
                hi, hj = p13_i[hard_m], p13_j[hard_m]
                dvh, dh = dv13_all[hard_m], d13_all[hard_m]
                sdh = np.where(dh > 1e-9, dh, 1e-9)
                f_13_hard = (-2.0 * 1200.0 * (1.85 - dh) / sdh)[:, None] * dvh
                _accum_pair_grad_canonical(grad, hi, hj, f_13_hard)

        # 2b. Local physical 1-3 angle-preservation harmonic restraint strictly on [1.85, 3.60] A initial pairs
        if len(l13_i) > 0:
            dv13 = x[l13_i] - x[l13_j]
            d13 = np.linalg.norm(dv13, axis=-1)
            sd13 = np.where(d13 > 1e-9, d13, 1e-9)
            f_13 = ((2.0 * 150.0 * (d13 - l13_d0)) / sd13)[:, None] * dv13
            _accum_pair_grad_canonical(grad, l13_i, l13_j, f_13)

        # 3. Full non-bonded steric repulsion (PR + PP + RR; smooth C1 two-tier wall)
        if len(nb_i) > 0:
            dvn = x[nb_i] - x[nb_j]
            dn = np.linalg.norm(dvn, axis=-1)
            viol = nb_fl - dn
            active_nb = viol > 0.0
            if np.any(active_nb):
                ni_a, nj_a = nb_i[active_nb], nb_j[active_nb]
                dvn_a, dn_a = dvn[active_nb], dn[active_nb]
                viol_a, wt_a = viol[active_nb], nb_wt[active_nb]
                zero_m = dn_a < 1e-7
                if np.any(zero_m):
                    for zk in np.where(zero_m)[0]:
                        ia, ib = int(ni_a[zk]), int(nj_a[zk])
                        ref_a = x[bi[bj == ia][0]] if np.any(bj == ia) else (x[bj[bi == ia][0]] if np.any(bi == ia) else x[ia])
                        ref_b = x[bi[bj == ib][0]] if np.any(bj == ib) else (x[bj[bi == ib][0]] if np.any(bi == ib) else x[ib])
                        v_sep = ref_a - ref_b
                        nv = float(np.linalg.norm(v_sep))
                        if nv > 1e-9:
                            dvn_a[zk] = (v_sep / nv) * 1e-5
                            dn_a[zk] = 1e-5
                sdn = np.where(dn_a > 1e-9, dn_a, 1e-9)
                hard_viol = np.maximum(0.0, 1.80 - dn_a)
                f_nb = (-2.0 * (wt_a * viol_a + 1800.0 * hard_viol) / sdn)[:, None] * dvn_a
                _accum_pair_grad_canonical(grad, ni_a, nj_a, f_nb)

        # 4. Expanded chiral volume barrier (exact SE(3)-equivariant analytical gradient)
        for (c, a, b, d), v_fl in zip(all_chirals, chiral_floors):
            v1 = x[a] - x[c]; v2 = x[b] - x[c]; v3 = x[d] - x[c]
            vol = float(np.dot(np.cross(v1, v2), v3))
            if vol < v_fl:
                coeff = -2.0 * 400.0 * (v_fl - vol)
                ga = coeff * np.cross(v2, v3)
                gb = coeff * np.cross(v3, v1)
                gd = coeff * np.cross(v1, v2)
                grad[a] += ga; grad[b] += gb; grad[d] += gd; grad[c] -= (ga + gb + gd)

        # 4b. Ring-centroid steric barrier (SE(3)- & permutation-equivariant)
        rings = topo["rings"]
        if rings:
            r_ctrs = np.array([np.mean(x[r_idxs], axis=0) for r_idxs in rings], dtype=np.float64)
            at_tree = cKDTree(x)
            for r_k, r_idxs in enumerate(rings):
                ctr = r_ctrs[r_k]
                r_set = set(r_idxs)
                near_atoms = sorted(at_tree.query_ball_point(ctr, r=2.30), key=lambda a: canon_rank[a])
                for ai in near_atoms:
                    if ai in r_set or any((min(ai, rj), max(ai, rj)) in excl for rj in r_set):
                        continue
                    dv_r = x[ai] - ctr
                    dr = float(np.linalg.norm(dv_r))
                    if 1e-9 < dr < 2.30:
                        fr = (-2.0 * 900.0 * (2.30 - dr) / dr) * dv_r
                        grad[ai] += fr
                        f_ring = (-1.0 / len(r_idxs)) * fr
                        for rj in r_idxs:
                            grad[rj] += f_ring

        # 4c. Aromatic ring planarity penalty (SE(3)-equivariant improper signed volume = 0)
        for r_idxs in topo["planar_rings"]:
            m = len(r_idxs)
            for k in range(m):
                i0, i1, i2, i3 = r_idxs[k], r_idxs[(k + 1) % m], r_idxs[(k + 2) % m], r_idxs[(k + 3) % m]
                v1 = x[i1] - x[i0]; v2 = x[i2] - x[i0]; v3 = x[i3] - x[i0]
                vol = float(np.dot(np.cross(v1, v2), v3))
                if abs(vol) > 1e-6:
                    coeff = 2.0 * 80.0 * vol
                    g1 = coeff * np.cross(v2, v3)
                    g2 = coeff * np.cross(v3, v1)
                    g3 = coeff * np.cross(v1, v2)
                    grad[i1] += g1; grad[i2] += g2; grad[i3] += g3; grad[i0] -= (g1 + g2 + g3)

        # 5. Anchor tether to Stage-1 coordinates
        grad += (2.0 * tether_w)[:, None] * (x - x_s1)

        # Isotropic per-atom RMS update (100% SE(3)-equivariant!)
        g_norm2 = np.sum(grad * grad, axis=-1)
        rms_v = beta * rms_v + (1.0 - beta) * g_norm2
        lr_t = step_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * st / max_steps)))
        step = -(lr_t / np.sqrt(rms_v + 1.0))[:, None] * grad
        step_norms = np.linalg.norm(step, axis=-1)
        cap_scale = np.where(step_norms > max_atom_step_A, max_atom_step_A / np.maximum(step_norms, 1e-12), 1.0)
        x = x + cap_scale[:, None] * step

    if not np.isfinite(x).all():
        return x, {"version": LOCALREL_V3_VERSION, "status": "LOCALREL_FAILED_NONFINITE_STAGE2", "ok": False, "wall_s": round(time.perf_counter() - t0, 4)}

    geom_after = verify_full_complex_geometry_v3_fp64(x, topo)
    s2_disp = np.linalg.norm(x - x_s1, axis=-1)
    tot_disp = np.linalg.norm(x - coords_raw, axis=-1)
    return x, {
        "version": LOCALREL_V3_VERSION,
        "status": "LOCALREL_COMPLETED_FEASIBLE" if geom_after["feasible"] else "LOCALREL_COMPLETED_STILL_INFEASIBLE",
        "ok": True,
        "stage1": s1_meta,
        "stage2_triggered": True,
        "stage2_steps_run": max_steps,
        "stage2_nb_rebuilds": int(n_nb_rebuilds),
        "stage2_relax_rms_disp_A": float(np.sqrt(np.mean(s2_disp ** 2))),
        "stage2_relax_max_disp_A": float(np.max(s2_disp)),
        "total_rms_disp_A": float(np.sqrt(np.mean(tot_disp ** 2))),
        "total_max_disp_A": float(np.max(tot_disp)),
        "iface_dist_drift": _compute_pr_interface_dist_matrix_drift(coords_raw, x, topo),
        "geom_before": geom_before,
        "geom_after": geom_after,
        "wall_s": round(time.perf_counter() - t0, 4),
    }
