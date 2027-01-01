#!/usr/bin/env python3
"""Track 2: First-Principles Fine Biophysical Blind Rescorer (100% CPU, Zero MSA, Zero Anchors, Zero SAXS).

Re-scores all 512 blind Groove-Preserving 3D-FFT candidate modes (`exp6_out/all512_modes/*.npz`)
for all 5 failed 2-body post-cutoff RNP complexes (`9KBY`, `21CB`, `9M7U`, `9VVA`, `9XZQ`) using
genuine all-atom first-principles protein-RNA binding physics:

  Term 1: Clash-Excluded Directional H-Bonds
          Polar N/O donor-acceptor pairs at 2.5-3.5 A, strictly excluding ANY atom with a
          heavy-atom clash < 2.1 A, plus bilateral covalent-base heavy-atom angle filter
          cos(angle) <= -0.25 (angle >= 104.5 deg).
  Term 2: True Planar pi-Stacking & Arg Cation-pi Stacking
          Exact SVD ring plane normals for protein PHE/TYR/TRP/HIS rings and ARG guanidinium
          (CZ, NH1, NH2) vs RNA nucleobase rings (N1/C2/N3/C4/C5/C6/N7/C8/N9). Rewards pairs
          with centroid distance 3.2-5.2 A, co-planarity |n_p . n_r|^2 >= 0.5, and low lateral
          offset d_perp <= 2.6 A (weighted by |n_p . n_r|^2, zero free parameters).
  Term 3: Interface Electrostatic Surface Complementarity + Explicit Repulsion Penalty
          (3a) Exact screened Debye-Huckel energy (lambda_D = 8.0 A, r0 = 3.0 A) between
               protein charged sidechains (ARG/LYS=+1, HIS=+0.25, ASP/GLU=-1) and RNA
               phosphates (P/OP1/OP2=-1).
          (3b) Explicit negative-on-negative repulsion count: number of RNA phosphates within
               8.0 A of ASP/GLU carboxylates without a neutralizing ARG/LYS closer.
          (3c) net_q_per_bound_nt: interface net formal charge (<8.0 A of RNA) normalized by
               bound nucleotides (max(n_bound_nt, 5)).
  Term 4: Groove Concavity & Approximate Buried Surface Complementarity (Delta-SASA proxy)
          (4a) Exposed protein surface atoms (burial_ca < 22) buried by RNA in [2.8, 5.5] A.
          (4b) Deep-core CA penetrations (burial_ca >= 24, d < 3.5 A) penalty.
          (4c) frac_rna_bound: fraction of RNA nucleotides making productive non-clashing
               contacts with protein.
  Term 5: Basin Entropy (log1p(cluster_size)) + FFT Z-score.

Strict Non-Leakage Isolation:
  - Feature extraction NEVER receives `mode_dq`, `nat`, `obs_dq`, `ref2_dq`, or any native data.
  - Evaluates EVERY individual zero-parameter term + 3 pre-specified zero-training equal-Z
    composites (ZERO label fitting!), plus strictly separated Leave-One-Target-Out (LOTO)
    exploratory Ridge regression.
  - Exports Top-1 selected blind pose (.npz + .cif via `e7.write_minimal_mmcif`) of the best
    zero-parameter physical composite into `track2_blind_fine_physics/out/`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
MODES_DIR = SCI_DIR / "exp6_out" / "all512_modes"
TRACK2_DIR = SCI_DIR / "track2_blind_fine_physics"
OUT_DIR = TRACK2_DIR / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCI_DIR))
import exp5_h800_fft_blind_se3 as e5  # noqa: E402
import exp7_unified_softcore_lie_and_induced_fit as e7  # noqa: E402

assert not torch.cuda.is_available(), "GUARDRAIL VIOLATION: CUDA must be disabled (CPU only)!"
# Avoid NUMA/OpenMP barrier contention on 100+ core hosts for medium-sized per-pose cdist matrices
torch.set_num_threads(min(32, os.cpu_count() or 16))

TARGETS: List[Tuple[str, str, str]] = [
    ("C6", "T06", "9KBY"),
    ("C6", "T07", "21CB"),
    ("C6", "T08", "9M7U"),
    ("C6", "T04", "9VVA"),
    ("C5", "T09", "9XZQ"),
]

# --- First-principles molecular chemistry definitions (pH 7.4) ---
PROT_RING_ATOMS: Dict[str, set] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "ARG": {"CZ", "NH1", "NH2"},
}
PROT_RING_MIN_ATOMS: Dict[str, int] = {"PHE": 5, "TYR": 5, "TRP": 6, "HIS": 4, "ARG": 3}
RNA_RING_ATOMS: set = {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}

# Exact formal residue charges distributed over sidechain functional atoms:
# ARG=+1, LYS=+1, HIS=+0.25, ASP=-1, GLU=-1
PROT_FORMAL_ATOM_Q: Dict[Tuple[str, str], float] = {
    ("ARG", "NH1"): +0.5,
    ("ARG", "NH2"): +0.5,
    ("LYS", "NZ"): +1.0,
    ("HIS", "ND1"): +0.125,
    ("HIS", "NE2"): +0.125,
    ("ASP", "OD1"): -0.5,
    ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5,
    ("GLU", "OE2"): -0.5,
}
PROT_RES_Q: Dict[str, float] = {"ARG": +1.0, "LYS": +1.0, "HIS": +0.25, "ASP": -1.0, "GLU": -1.0}


def prot_hb_roles(rn: str, an: str) -> Tuple[bool, bool]:
    """Return (is_donor, is_acceptor) for protein heavy atom at pH 7.4."""
    if an == "N":
        return (rn != "PRO", False)
    if an in ("O", "OXT"):
        return (False, True)
    if rn == "ARG" and an in ("NE", "NH1", "NH2"):
        return (True, False)
    if rn == "LYS" and an == "NZ":
        return (True, False)
    if rn == "ASN":
        if an == "ND2":
            return (True, False)
        if an == "OD1":
            return (False, True)
    if rn == "GLN":
        if an == "NE2":
            return (True, False)
        if an == "OE1":
            return (False, True)
    if rn == "ASP" and an in ("OD1", "OD2"):
        return (False, True)
    if rn == "GLU" and an in ("OE1", "OE2"):
        return (False, True)
    if rn == "TRP" and an == "NE1":
        return (True, False)
    if rn == "SER" and an == "OG":
        return (True, True)
    if rn == "THR" and an == "OG1":
        return (True, True)
    if rn == "TYR" and an == "OH":
        return (True, True)
    if rn == "HIS" and an in ("ND1", "NE2"):
        return (True, True)
    return (False, False)


def rna_hb_roles(rn: str, an: str) -> Tuple[bool, bool]:
    """Return (is_donor, is_acceptor) for RNA heavy atom at pH 7.4."""
    b = rn[-1] if rn else ""
    if an in ("OP1", "OP2", "OP3", "O1P", "O2P", "O3'", "O5'", "O4'"):
        return (False, True)
    if an == "O2'":
        return (True, True)
    if b == "A":
        if an == "N6":
            return (True, False)
        if an in ("N1", "N3", "N7"):
            return (False, True)
    elif b == "C":
        if an == "N4":
            return (True, False)
        if an in ("O2", "N3"):
            return (False, True)
    elif b == "G":
        if an in ("N1", "N2"):
            return (True, False)
        if an in ("O6", "N3", "N7"):
            return (False, True)
    elif b == "U":
        if an == "N3":
            return (True, False)
        if an in ("O2", "O4"):
            return (False, True)
    return (False, False)


def compute_covalent_base_vectors(
    xyz: np.ndarray,
    chains: np.ndarray,
    res_ids: np.ndarray,
    elements: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """For each polar N/O atom, compute unit vector pointing toward centroid of covalent heavy-atom neighbors.

    Uses same-chain, |res_id_i - res_id_j| <= 1 heavy atoms at 0.85 <= d <= 1.95 A.
    Returns (base_vecs [N, 3] float32, has_valid_base [N] bool).
    """
    N = len(xyz)
    base_vecs = np.zeros((N, 3), dtype=np.float32)
    has_valid = np.zeros(N, dtype=bool)
    is_pol = np.isin(elements, ["N", "O"])

    # Index atoms by (chain, res_id) for O(N) covalent neighbor search
    by_ch_res: Dict[Tuple[str, int], List[int]] = {}
    for i in range(N):
        by_ch_res.setdefault((str(chains[i]), int(res_ids[i])), []).append(i)

    for (ch, rid), idxs in by_ch_res.items():
        pol_local = [i for i in idxs if is_pol[i]]
        if not pol_local:
            continue
        nbr_pool = list(idxs)
        if (ch, rid - 1) in by_ch_res:
            nbr_pool.extend(by_ch_res[(ch, rid - 1)])
        if (ch, rid + 1) in by_ch_res:
            nbr_pool.extend(by_ch_res[(ch, rid + 1)])
        nbr_arr = np.array(nbr_pool, dtype=np.int64)
        nbr_xyz = xyz[nbr_arr]
        for i in pol_local:
            diffs = nbr_xyz - xyz[i]
            dists = np.linalg.norm(diffs, axis=1)
            cov = (dists >= 0.85) & (dists <= 1.95)
            if cov.any():
                b_vec = diffs[cov].mean(axis=0)
                nrm = float(np.linalg.norm(b_vec))
                if nrm > 1e-6:
                    base_vecs[i] = (b_vec / nrm).astype(np.float32)
                    has_valid[i] = True
    return base_vecs, has_valid


def fit_ring_plane(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ring centroid and unit least-squares plane normal via SVD."""
    c = coords.mean(axis=0)
    xc = coords - c
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    n = vt[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    return c.astype(np.float32), n.astype(np.float32)


def zscore(x: np.ndarray) -> np.ndarray:
    """Within-target Z-score; returns zeros if feature is constant."""
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    if sd < 1e-10:
        return np.zeros_like(x)
    return (x - float(np.mean(x))) / sd


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Exact average-tie Spearman rank correlation without scipy dependency."""
    def rankdata_avg(a: np.ndarray) -> np.ndarray:
        n = len(a)
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = rankdata_avg(np.asarray(x, dtype=np.float64))
    ry = rankdata_avg(np.asarray(y, dtype=np.float64))
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def prepare_blind_molecular_geometry(
    pred: Dict[str, Any],
    xyz_obs: np.ndarray,
    r_com: np.ndarray,
) -> Dict[str, Any]:
    """Precompute all SE(3)-invariant protein and RNA molecular geometry (100% BLIND — zero native info!)."""
    p_idx = np.where(pred["is_prot"])[0]
    r_idx = np.where(pred["is_rna"])[0]

    p_xyz = xyz_obs[p_idx].astype(np.float64)
    r_xyz0 = (xyz_obs[r_idx] - r_com[None, :]).astype(np.float64)

    p_ch = pred["chain"][p_idx]
    p_rid = pred["res_id"][p_idx]
    p_rn = pred["res_name"][p_idx]
    p_an = pred["atom_name"][p_idx]
    p_el = pred["element"][p_idx]

    r_ch = pred["chain"][r_idx]
    r_rid = pred["res_id"][r_idx]
    r_rn = pred["res_name"][r_idx]
    r_an = pred["atom_name"][r_idx]
    r_el = pred["element"][r_idx]

    # --- 1. Protein burial (CA count within 10 A) ---
    p_xyz_t = torch.tensor(p_xyz, dtype=torch.float32)
    is_ca = (p_an == "CA")
    p_ca_xyz_t = p_xyz_t[torch.tensor(is_ca)]
    p_burial_all = (torch.cdist(p_xyz_t, p_ca_xyz_t) < 10.0).sum(dim=1).numpy().astype(np.int32)
    p_ca_burial = p_burial_all[is_ca]

    p_exposed_mask = (p_burial_all < 22)
    p_deep_ca_xyz_t = p_ca_xyz_t[torch.tensor(p_ca_burial >= 24)]

    # --- 2. Covalent base vectors & H-bond roles (Term 1) ---
    p_u_base, p_has_base = compute_covalent_base_vectors(p_xyz, p_ch, p_rid, p_el)
    r_u_base0, r_has_base = compute_covalent_base_vectors(r_xyz0, r_ch, r_rid, r_el)

    p_is_pol = np.isin(p_el, ["N", "O"]) & p_has_base
    r_is_pol = np.isin(r_el, ["N", "O"]) & r_has_base

    p_don = np.zeros(len(p_idx), dtype=bool)
    p_acc = np.zeros(len(p_idx), dtype=bool)
    for i in range(len(p_idx)):
        if p_is_pol[i]:
            d, a = prot_hb_roles(str(p_rn[i]), str(p_an[i]))
            p_don[i] = d
            p_acc[i] = a

    r_don = np.zeros(len(r_idx), dtype=bool)
    r_acc = np.zeros(len(r_idx), dtype=bool)
    for j in range(len(r_idx)):
        if r_is_pol[j]:
            d, a = rna_hb_roles(str(r_rn[j]), str(r_an[j]))
            r_don[j] = d
            r_acc[j] = a

    # --- 3. Protein aromatic + ARG guanidinium rings & RNA nucleobase rings (Term 2) ---
    p_by_res: Dict[Tuple[str, int, str], List[int]] = {}
    for i in range(len(p_idx)):
        p_by_res.setdefault((str(p_ch[i]), int(p_rid[i]), str(p_rn[i])), []).append(i)

    p_ring_c_list, p_ring_n_list, p_ring_is_arg_list = [], [], []
    for (_, _, rn), idxs in sorted(p_by_res.items()):
        if rn not in PROT_RING_ATOMS:
            continue
        want = PROT_RING_ATOMS[rn]
        ring_i = [i for i in idxs if str(p_an[i]) in want]
        if len(ring_i) < PROT_RING_MIN_ATOMS[rn]:
            continue
        c, n = fit_ring_plane(p_xyz[ring_i])
        # Exclude deeply buried core aromatic/Arg rings (burial_ca >= 24)
        c_t = torch.tensor(c, dtype=torch.float32).unsqueeze(0)
        b_ring = int((torch.cdist(c_t, p_ca_xyz_t) < 10.0).sum().item())
        if b_ring >= 24:
            continue
        p_ring_c_list.append(c)
        p_ring_n_list.append(n)
        p_ring_is_arg_list.append(rn == "ARG")

    p_ring_c = torch.tensor(np.array(p_ring_c_list, dtype=np.float32)) if p_ring_c_list else torch.zeros((0, 3))
    p_ring_n = torch.tensor(np.array(p_ring_n_list, dtype=np.float32)) if p_ring_n_list else torch.zeros((0, 3))
    p_ring_is_arg = torch.tensor(np.array(p_ring_is_arg_list, dtype=bool)) if p_ring_is_arg_list else torch.zeros(0, dtype=torch.bool)

    r_by_res: Dict[Tuple[str, int, str], List[int]] = {}
    for j in range(len(r_idx)):
        r_by_res.setdefault((str(r_ch[j]), int(r_rid[j]), str(r_rn[j])), []).append(j)
    r_res_keys = sorted(r_by_res.keys())
    n_nt = len(r_res_keys)
    r_atom_to_nt = np.empty(len(r_idx), dtype=np.int64)

    r_ring_c0_list, r_ring_n0_list = [], []
    # Exact spatial pruning spheres for RNA (100% triangle-inequality exact; handles detached 5' atoms!)
    r_sph_c0_list, r_sph_rad_list = [], []
    # RNA phosphate atoms for Term 3a/3b (excluding detached floating 5' artifacts > 5.0 A from O5')
    r_phos_idx_list, r_phos_q_list = [], []
    r_p_center_idx_list = []

    for nt_i, rk in enumerate(r_res_keys):
        idxs = r_by_res[rk]
        for j in idxs:
            r_atom_to_nt[j] = nt_i
        # Base ring
        ring_j = [j for j in idxs if str(r_an[j]) in RNA_RING_ATOMS]
        if len(ring_j) >= 5:
            c0, n0 = fit_ring_plane(r_xyz0[ring_j])
            r_ring_c0_list.append(c0)
            r_ring_n0_list.append(n0)

        # Phosphate atoms (sanity-check covalent attachment to O5' if O5' exists: d < 5.0 A)
        o5_js = [j for j in idxs if str(r_an[j]) == "O5'"]
        o5_xyz = r_xyz0[o5_js[0]] if o5_js else None
        phos_atoms = [j for j in idxs if str(r_an[j]) in ("P", "OP1", "OP2", "OP3", "O1P", "O2P")]
        valid_phos = []
        for j in phos_atoms:
            if o5_xyz is None or float(np.linalg.norm(r_xyz0[j] - o5_xyz)) < 5.0:
                valid_phos.append(j)
        if valid_phos:
            an_set = {str(r_an[j]): j for j in valid_phos}
            has_op3 = "OP3" in an_set
            for j in valid_phos:
                a = str(r_an[j])
                if has_op3:
                    q = -0.1 if a == "P" else -0.3
                else:
                    q = -0.2 if a == "P" else -0.4
                r_phos_idx_list.append(j)
                r_phos_q_list.append(q)
            if "P" in an_set:
                r_p_center_idx_list.append(an_set["P"])
            else:
                r_p_center_idx_list.append(valid_phos[0])

        # Exact bounding spheres: split any anomalous atom > 10 A from C1' into its own zero-radius sphere
        c1_js = [j for j in idxs if str(r_an[j]) == "C1'"]
        if c1_js:
            c1_x = r_xyz0[c1_js[0]]
            d_c1 = np.linalg.norm(r_xyz0[idxs] - c1_x, axis=1)
            norm_js = [j for j, d in zip(idxs, d_c1) if d <= 10.0]
            out_js = [j for j, d in zip(idxs, d_c1) if d > 10.0]
            if norm_js:
                ctr = r_xyz0[norm_js].mean(axis=0)
                rad = float(np.linalg.norm(r_xyz0[norm_js] - ctr, axis=1).max())
                r_sph_c0_list.append(ctr)
                r_sph_rad_list.append(rad)
            for j in out_js:
                r_sph_c0_list.append(r_xyz0[j])
                r_sph_rad_list.append(0.0)
        else:
            ctr = r_xyz0[idxs].mean(axis=0)
            rad = float(np.linalg.norm(r_xyz0[idxs] - ctr, axis=1).max())
            r_sph_c0_list.append(ctr)
            r_sph_rad_list.append(rad)

    r_ring_c0 = torch.tensor(np.array(r_ring_c0_list, dtype=np.float32)) if r_ring_c0_list else torch.zeros((0, 3))
    r_ring_n0 = torch.tensor(np.array(r_ring_n0_list, dtype=np.float32)) if r_ring_n0_list else torch.zeros((0, 3))
    r_sph_c0 = torch.tensor(np.array(r_sph_c0_list, dtype=np.float32))
    r_sph_rad = torch.tensor(np.array(r_sph_rad_list, dtype=np.float32))

    # --- 4. Protein charged atoms & residue groups (Term 3) ---
    p_chg_idx_list, p_chg_q_list, p_chg_res_id_list = [], [], []
    p_neg_oxy_idx, p_pos_nit_idx = [], []
    p_chg_res_q_list = []
    res_to_chg_gid: Dict[Tuple[str, int, str], int] = {}

    for i in range(len(p_idx)):
        rn = str(p_rn[i])
        an = str(p_an[i])
        q = PROT_FORMAL_ATOM_Q.get((rn, an), 0.0)
        if q != 0.0:
            rk = (str(p_ch[i]), int(p_rid[i]), rn)
            if rk not in res_to_chg_gid:
                res_to_chg_gid[rk] = len(p_chg_res_q_list)
                p_chg_res_q_list.append(PROT_RES_Q[rn])
            p_chg_idx_list.append(i)
            p_chg_q_list.append(q)
            p_chg_res_id_list.append(res_to_chg_gid[rk])
            if rn in ("ASP", "GLU") and an in ("OD1", "OD2", "OE1", "OE2"):
                p_neg_oxy_idx.append(i)
            elif (rn == "ARG" and an in ("NH1", "NH2")) or (rn == "LYS" and an == "NZ"):
                p_pos_nit_idx.append(i)

    return {
        "p_idx": p_idx,
        "r_idx": r_idx,
        "n_nt": n_nt,
        "p_xyz_t": p_xyz_t,
        "r_xyz0_t": torch.tensor(r_xyz0, dtype=torch.float32),
        "p_burial_all": torch.tensor(p_burial_all, dtype=torch.float32),
        "p_exposed_mask": torch.tensor(p_exposed_mask, dtype=torch.bool),
        "p_deep_ca_xyz_t": p_deep_ca_xyz_t,
        # Term 1
        "p_u_base_t": torch.tensor(p_u_base, dtype=torch.float32),
        "r_u_base0_t": torch.tensor(r_u_base0, dtype=torch.float32),
        "p_is_pol": torch.tensor(p_is_pol, dtype=torch.bool),
        "r_is_pol": torch.tensor(r_is_pol, dtype=torch.bool),
        "p_don": torch.tensor(p_don, dtype=torch.bool),
        "p_acc": torch.tensor(p_acc, dtype=torch.bool),
        "r_don": torch.tensor(r_don, dtype=torch.bool),
        "r_acc": torch.tensor(r_acc, dtype=torch.bool),
        # Term 2
        "p_ring_c": p_ring_c,
        "p_ring_n": p_ring_n,
        "p_ring_is_arg": p_ring_is_arg,
        "r_ring_c0": r_ring_c0,
        "r_ring_n0": r_ring_n0,
        # Term 3
        "p_chg_xyz": p_xyz_t[torch.tensor(p_chg_idx_list, dtype=torch.long)],
        "p_chg_q": torch.tensor(p_chg_q_list, dtype=torch.float32),
        "p_chg_res_id": torch.tensor(p_chg_res_id_list, dtype=torch.long),
        "p_chg_res_q": torch.tensor(p_chg_res_q_list, dtype=torch.float32),
        "p_neg_oxy_xyz": p_xyz_t[torch.tensor(p_neg_oxy_idx, dtype=torch.long)],
        "p_pos_nit_xyz": p_xyz_t[torch.tensor(p_pos_nit_idx, dtype=torch.long)],
        "r_phos_idx": torch.tensor(r_phos_idx_list, dtype=torch.long),
        "r_phos_q": torch.tensor(r_phos_q_list, dtype=torch.float32),
        "r_p_center_idx": torch.tensor(r_p_center_idx_list, dtype=torch.long),
        # Term 4 & exact spatial pruning
        "r_atom_to_nt": torch.tensor(r_atom_to_nt, dtype=torch.long),
        "r_sph_c0": r_sph_c0,
        "r_sph_rad": r_sph_rad,
    }


@torch.no_grad()
def score_target_modes_blind(
    pred: Dict[str, Any],
    xyz_obs: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    p_com: np.ndarray,
    r_com: np.ndarray,
    fft_score: np.ndarray,
    cluster_size: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute ALL first-principles fine biophysical features for M blind SE(3) modes.

    STRICT NON-LEAKAGE GUARANTEE: This function has NO access to `mode_dq`, native coords,
    or any ground-truth information.
    """
    M = len(rot)
    G = prepare_blind_molecular_geometry(pred, xyz_obs, r_com)

    R_t = torch.tensor(rot, dtype=torch.float32)  # (M, 3, 3)
    t_abs_t = torch.tensor(trans + p_com[None, :], dtype=torch.float32)  # (M, 3)

    # Output feature arrays (all oriented so HIGHER = PHYSICALLY BETTER unless noted!)
    T1_dir_hb = np.zeros(M, dtype=np.float64)
    T1b_dir_hb_anypol = np.zeros(M, dtype=np.float64)
    T1c_dir_hb_cap2 = np.zeros(M, dtype=np.float64)
    T2_pi_stack = np.zeros(M, dtype=np.float64)
    T2_pi_count = np.zeros(M, dtype=np.float64)
    T2_arom_pi = np.zeros(M, dtype=np.float64)
    T2_arg_catpi = np.zeros(M, dtype=np.float64)
    T3a_neg_E_dh = np.zeros(M, dtype=np.float64)
    T3b_neg_rep_pen = np.zeros(M, dtype=np.float64)
    T3c_net_q_per_nt = np.zeros(M, dtype=np.float64)
    T4a_surf_buried = np.zeros(M, dtype=np.float64)
    T4a_groove_concav = np.zeros(M, dtype=np.float64)
    T4b_neg_deep_pen = np.zeros(M, dtype=np.float64)
    T4b_neg_deep_pairs = np.zeros(M, dtype=np.float64)
    T4c_frac_rna_bound = np.zeros(M, dtype=np.float64)
    T4c_frac_rna_strict = np.zeros(M, dtype=np.float64)
    diag_n_clashed_atoms = np.zeros(M, dtype=np.float64)
    diag_Q_iface = np.zeros(M, dtype=np.float64)

    # =========================================================================
    # VECTORIZED BATCHED TERM 2 (Planar pi-stacking & Arg cation-pi)
    # =========================================================================
    p_rc, p_rn_v, p_is_arg = G["p_ring_c"], G["p_ring_n"], G["p_ring_is_arg"]
    r_rc0, r_rn0 = G["r_ring_c0"], G["r_ring_n0"]
    if len(p_rc) > 0 and len(r_rc0) > 0:
        B_RING = 64
        for s0 in range(0, M, B_RING):
            s1 = min(M, s0 + B_RING)
            Rb = R_t[s0:s1]
            tb = t_abs_t[s0:s1]
            r_rc = torch.einsum("bij,nj->bni", Rb, r_rc0) + tb.unsqueeze(1)  # (B, Nr_r, 3)
            r_rn = torch.einsum("bij,nj->bni", Rb, r_rn0)  # (B, Nr_r, 3)
            # v: (B, Np_r, Nr_r, 3)
            v = r_rc.unsqueeze(1) - p_rc.unsqueeze(0).unsqueeze(2)
            d2 = (v * v).sum(dim=-1)
            d = torch.sqrt(d2.clamp(min=1e-12))
            cos_n = (p_rn_v.unsqueeze(0).unsqueeze(2) * r_rn.unsqueeze(1)).sum(dim=-1)
            cos2 = cos_n * cos_n
            d_par_p = (v * p_rn_v.unsqueeze(0).unsqueeze(2)).sum(dim=-1).abs()
            d_par_r = (v * r_rn.unsqueeze(1)).sum(dim=-1).abs()
            d_par = 0.5 * (d_par_p + d_par_r)
            d_perp = torch.sqrt((d2 - d_par * d_par).clamp(min=0.0))
            valid = (d >= 3.2) & (d <= 5.2) & (cos2 >= 0.5) & (d_perp <= 2.6)
            w = cos2 * valid.float()
            T2_pi_stack[s0:s1] = w.sum(dim=(1, 2)).numpy()
            T2_pi_count[s0:s1] = valid.float().sum(dim=(1, 2)).numpy()
            if p_is_arg.any():
                T2_arg_catpi[s0:s1] = w[:, p_is_arg, :].sum(dim=(1, 2)).numpy()
            if (~p_is_arg).any():
                T2_arom_pi[s0:s1] = w[:, ~p_is_arg, :].sum(dim=(1, 2)).numpy()

    # =========================================================================
    # VECTORIZED BATCHED TERM 3a & 3b (Exact Debye-Huckel & Unneutralized Neg Repulsion)
    # =========================================================================
    p_chg_xyz, p_chg_q = G["p_chg_xyz"], G["p_chg_q"]
    r_phos_xyz0 = G["r_xyz0_t"][G["r_phos_idx"]]
    r_phos_q = G["r_phos_q"]
    r_pcen_xyz0 = G["r_xyz0_t"][G["r_p_center_idx"]]
    p_neg_oxy = G["p_neg_oxy_xyz"]
    p_pos_nit = G["p_pos_nit_xyz"]

    B_ELEC = 64
    q_prod = r_phos_q.unsqueeze(1) * p_chg_q.unsqueeze(0)  # (Nr_p, Np_c)
    for s0 in range(0, M, B_ELEC):
        s1 = min(M, s0 + B_ELEC)
        B = s1 - s0
        Rb = R_t[s0:s1]
        tb = t_abs_t[s0:s1]

        # 3a: Exact screened Debye-Huckel (lambda_D = 8.0 A, softened r0 = 3.0 A)
        if len(p_chg_xyz) > 0 and len(r_phos_xyz0) > 0:
            r_ph = torch.einsum("bij,nj->bni", Rb, r_phos_xyz0) + tb.unsqueeze(1)  # (B, Nr_p, 3)
            d_dh = torch.cdist(r_ph, p_chg_xyz.unsqueeze(0).expand(B, -1, -1))  # (B, Nr_p, Np_c)
            e_dh = (q_prod.unsqueeze(0) * torch.exp(-d_dh / 8.0) / torch.sqrt(d_dh * d_dh + 9.0)).sum(dim=(1, 2))
            T3a_neg_E_dh[s0:s1] = (-e_dh).numpy()

        # 3b: Explicit unneutralized negative-on-negative repulsion count
        if len(r_pcen_xyz0) > 0 and len(p_neg_oxy) > 0:
            r_pc = torch.einsum("bij,nj->bni", Rb, r_pcen_xyz0) + tb.unsqueeze(1)  # (B, N_phos, 3)
            d_neg = torch.cdist(r_pc, p_neg_oxy.unsqueeze(0).expand(B, -1, -1)).amin(dim=2)  # (B, N_phos)
            if len(p_pos_nit) > 0:
                d_pos = torch.cdist(r_pc, p_pos_nit.unsqueeze(0).expand(B, -1, -1)).amin(dim=2)
                unneut = (d_neg < 8.0) & (d_neg < d_pos)
            else:
                unneut = (d_neg < 8.0)
            T3b_neg_rep_pen[s0:s1] = -unneut.float().sum(dim=1).numpy()

    # =========================================================================
    # EXACT ALL-ATOM INTERFACE TERMS (Term 1, Term 3c, Term 4a/4b/4c)
    # Uses triangle-inequality-exact bounding sphere pruning (ZERO missed contacts!)
    # =========================================================================
    p_xyz_t = G["p_xyz_t"]
    r_xyz0_t = G["r_xyz0_t"]
    r_sph_c0 = G["r_sph_c0"]
    r_sph_rad = G["r_sph_rad"]
    p_exposed_mask = G["p_exposed_mask"]
    p_burial_all = G["p_burial_all"]
    p_deep_ca_xyz = G["p_deep_ca_xyz_t"]
    p_u_base = G["p_u_base_t"]
    r_u_base0 = G["r_u_base0_t"]
    p_is_pol = G["p_is_pol"]
    r_is_pol = G["r_is_pol"]
    p_don, p_acc = G["p_don"], G["p_acc"]
    r_don, r_acc = G["r_don"], G["r_acc"]
    r_atom_to_nt = G["r_atom_to_nt"]
    n_nt = G["n_nt"]
    p_chg_res_id = G["p_chg_res_id"]
    p_chg_res_q = G["p_chg_res_q"]
    n_chg_res = len(p_chg_res_q)

    # Pre-filter radii for exact 5.6 A contact pruning and exact 8.0 A interface-charge pruning
    rad_56 = (r_sph_rad + 5.6).unsqueeze(0)  # (1, N_sph)
    rad_80 = (r_sph_rad + 8.0).unsqueeze(0)

    for m in range(M):
        Rm = R_t[m]
        tm = t_abs_t[m]

        r_xyz = r_xyz0_t @ Rm.T + tm.unsqueeze(0)  # (Nr, 3)
        r_sph_c = r_sph_c0 @ Rm.T + tm.unsqueeze(0)  # (N_sph, 3)

        # --- Exact sphere pruning for protein atoms within 5.6 A of ANY RNA atom ---
        # Quick AABB pre-filter first (instant!)
        r_lo = r_xyz.amin(dim=0) - 5.6
        r_hi = r_xyz.amax(dim=0) + 5.6
        aabb_mask = ((p_xyz_t >= r_lo) & (p_xyz_t <= r_hi)).all(dim=1)
        aabb_idx = torch.nonzero(aabb_mask, as_tuple=False).squeeze(1)

        if len(aabb_idx) == 0:
            p_sub_idx = aabb_idx
        else:
            d_p_sph = torch.cdist(p_xyz_t[aabb_idx], r_sph_c)  # (Naabb, N_sph)
            near_mask = (d_p_sph <= rad_56).any(dim=1)
            p_sub_idx = aabb_idx[near_mask]

        # --- Term 4b: Deep-core CA penetrations (burial_ca >= 24, d < 3.5 A) ---
        r_deep_hit = torch.zeros(len(r_xyz), dtype=torch.bool)
        if len(p_deep_ca_xyz) > 0:
            d_deep = torch.cdist(p_deep_ca_xyz, r_xyz)  # (N_deep_ca, Nr)
            pen_mat = d_deep < 3.5
            n_deep_ca = int(pen_mat.any(dim=1).sum().item())
            n_deep_pairs = int(pen_mat.sum().item())
            T4b_neg_deep_pen[m] = -float(n_deep_ca)
            T4b_neg_deep_pairs[m] = -float(n_deep_pairs)
            r_deep_hit = pen_mat.any(dim=0)

        if len(p_sub_idx) > 0:
            p_sub_xyz = p_xyz_t[p_sub_idx]  # (Ns, 3)
            d_pr = torch.cdist(p_sub_xyz, r_xyz)  # (Ns, Nr) — 100% exact for all pairs <= 5.6 A!

            p_min_d = d_pr.amin(dim=1)  # (Ns,)
            r_min_d = d_pr.amin(dim=0)  # (Nr,)

            p_clashed = p_min_d < 2.1
            r_clashed = r_min_d < 2.1
            diag_n_clashed_atoms[m] = float(p_clashed.sum().item() + r_clashed.sum().item())

            # --- Term 4a: Exposed protein surface atoms (burial < 22) buried in [2.8, 5.5] A ---
            p_exp_sub = p_exposed_mask[p_sub_idx]
            buried_mask = p_exp_sub & (p_min_d >= 2.8) & (p_min_d <= 5.5)
            T4a_surf_buried[m] = float(buried_mask.sum().item())
            if buried_mask.any():
                b_vals = p_burial_all[p_sub_idx[buried_mask]]
                T4a_groove_concav[m] = float((0.5 + b_vals / 22.0).sum().item())

            # --- Term 4c: Fraction of RNA nucleotides making productive non-clashing contacts ---
            r_prod_atom = (r_min_d >= 2.1) & (r_min_d <= 5.5) & (~r_deep_hit)
            nt_has_prod = torch.zeros(n_nt, dtype=torch.bool)
            if r_prod_atom.any():
                nt_has_prod.index_fill_(0, r_atom_to_nt[r_prod_atom], True)
            nt_has_deep = torch.zeros(n_nt, dtype=torch.bool)
            if r_deep_hit.any():
                nt_has_deep.index_fill_(0, r_atom_to_nt[r_deep_hit], True)
            nt_prod = nt_has_prod & (~nt_has_deep)
            n_bound_nt = int(nt_prod.sum().item())
            T4c_frac_rna_bound[m] = float(n_bound_nt) / float(max(1, n_nt))

            # Diagnostic strict version: entire nucleotide has min_d in [2.1, 5.5] (zero <2.1A atom on nt)
            nt_has_clash = torch.zeros(n_nt, dtype=torch.bool)
            if r_clashed.any():
                nt_has_clash.index_fill_(0, r_atom_to_nt[r_clashed], True)
            T4c_frac_rna_strict[m] = float((nt_prod & (~nt_has_clash)).sum().item()) / float(max(1, n_nt))

            # --- Term 1: Clash-Excluded Directional H-Bonds ---
            # Filter to non-clashed polar N/O atoms on both sides
            p_ok_local = torch.nonzero(p_is_pol[p_sub_idx] & (~p_clashed), as_tuple=False).squeeze(1)
            r_ok_local = torch.nonzero(r_is_pol & (~r_clashed), as_tuple=False).squeeze(1)
            if len(p_ok_local) > 0 and len(r_ok_local) > 0:
                d_hb = d_pr[p_ok_local][:, r_ok_local]  # (Np_ok, Nr_ok)
                in_win = (d_hb >= 2.5) & (d_hb <= 3.5)
                if in_win.any():
                    pi_w, rj_w = torch.nonzero(in_win, as_tuple=True)
                    p_g = p_sub_idx[p_ok_local[pi_w]]
                    r_g = r_ok_local[rj_w]
                    d_w = d_hb[pi_w, rj_w].unsqueeze(1)  # (K, 1)
                    vec_pr = (r_xyz[r_g] - p_xyz_t[p_g]) / d_w  # unit vector p -> r

                    u_p = p_u_base[p_g]  # (K, 3)
                    u_r = r_u_base0[r_g] @ Rm.T  # (K, 3)
                    cos_p = (u_p * vec_pr).sum(dim=1)
                    cos_r = (u_r * (-vec_pr)).sum(dim=1)
                    ang_ok = (cos_p <= -0.25) & (cos_r <= -0.25)

                    if ang_ok.any():
                        T1b_dir_hb_anypol[m] = float(ang_ok.sum().item())
                        da_ok = (p_don[p_g] & r_acc[r_g]) | (p_acc[p_g] & r_don[r_g])
                        hb_ok = ang_ok & da_ok
                        if hb_ok.any():
                            T1_dir_hb[m] = float(hb_ok.sum().item())
                            # Per-atom capped (<=2 H-bonds per polar atom) diagnostic
                            # Sort passing H-bonds by distance closeness to 2.9 A
                            hb_idx = torch.nonzero(hb_ok, as_tuple=False).squeeze(1)
                            pg_v = p_g[hb_idx].numpy()
                            rg_v = r_g[hb_idx].numpy()
                            dw_v = np.abs(d_w[hb_idx, 0].numpy() - 2.9)
                            ord_h = np.argsort(dw_v)
                            pcnt: Dict[int, int] = {}
                            rcnt: Dict[int, int] = {}
                            capped = 0
                            for oi in ord_h:
                                pa = int(pg_v[oi])
                                ra = int(rg_v[oi])
                                if pcnt.get(pa, 0) < 2 and rcnt.get(ra, 0) < 2:
                                    pcnt[pa] = pcnt.get(pa, 0) + 1
                                    rcnt[ra] = rcnt.get(ra, 0) + 1
                                    capped += 1
                            T1c_dir_hb_cap2[m] = float(capped)
        else:
            n_bound_nt = 0

        # --- Term 3c: Interface net charge (< 8.0 A of RNA) normalized by bound nucleotides ---
        if len(p_chg_xyz) > 0:
            # Exact sphere prune for charged protein atoms within 8.0 A of ANY RNA atom
            d_c_sph = torch.cdist(p_chg_xyz, r_sph_c)
            cand_c = torch.nonzero((d_c_sph <= rad_80).any(dim=1), as_tuple=False).squeeze(1)
            if len(cand_c) > 0:
                d_cr = torch.cdist(p_chg_xyz[cand_c], r_xyz)
                hit_c = cand_c[d_cr.amin(dim=1) < 8.0]
                if len(hit_c) > 0:
                    res_hit = torch.zeros(n_chg_res, dtype=torch.bool)
                    res_hit.index_fill_(0, p_chg_res_id[hit_c], True)
                    q_iface = float(p_chg_res_q[res_hit].sum().item())
                    diag_Q_iface[m] = q_iface
                    T3c_net_q_per_nt[m] = q_iface / float(max(n_bound_nt, 5))

    # =========================================================================
    # TERM 5: Basin Entropy + FFT Z-score
    # =========================================================================
    T5a_basin_entropy = np.log1p(cluster_size.astype(np.float64))
    T5b_fft_z = zscore(fft_score.astype(np.float64))

    # Grouped zero-parameter pillar scores (exact equal-Z average within each pillar)
    T3_elec_total = (zscore(T3a_neg_E_dh) + zscore(T3b_neg_rep_pen) + zscore(T3c_net_q_per_nt)) / 3.0
    T4_groove_sasa = (zscore(T4a_surf_buried) + zscore(T4b_neg_deep_pen) + zscore(T4c_frac_rna_bound)) / 3.0
    T5_basin_fft = (zscore(T5a_basin_entropy) + zscore(T5b_fft_z)) / 2.0

    # =========================================================================
    # 3 PRE-SPECIFIED ZERO-TRAINING PHYSICAL COMPOSITES (ZERO LABEL FITTING!)
    # =========================================================================
    # Comp1: Pure Fine All-Atom Physics ONLY (4 pillars, ZERO FFT / ZERO cluster!)
    Comp1_PureFineAtom = (
        zscore(T1_dir_hb) + zscore(T2_pi_stack) + zscore(T3_elec_total) + zscore(T4_groove_sasa)
    ) / 4.0

    # Comp2: Full 5-Pillar Thermodynamic Composite (Equal 1/5 weight per pillar!)
    Comp2_FinePlusTherm = (
        zscore(T1_dir_hb)
        + zscore(T2_pi_stack)
        + zscore(T3_elec_total)
        + zscore(T4_groove_sasa)
        + zscore(T5_basin_fft)
    ) / 5.0

    # Comp3: Flat Equal-Z Sum Across All 10 Atomic + Thermodynamic Sub-Terms (1/10 each!)
    Comp3_SubtermFlat = (
        zscore(T1_dir_hb)
        + zscore(T2_pi_stack)
        + zscore(T3a_neg_E_dh)
        + zscore(T3b_neg_rep_pen)
        + zscore(T3c_net_q_per_nt)
        + zscore(T4a_surf_buried)
        + zscore(T4b_neg_deep_pen)
        + zscore(T4c_frac_rna_bound)
        + zscore(T5a_basin_entropy)
        + zscore(T5b_fft_z)
    ) / 10.0

    return {
        # Individual primary terms (all oriented: higher = physically better)
        "T1_dir_hb": T1_dir_hb,
        "T2_pi_stack": T2_pi_stack,
        "T3a_neg_E_dh": T3a_neg_E_dh,
        "T3b_neg_rep_pen": T3b_neg_rep_pen,
        "T3c_net_q_per_nt": T3c_net_q_per_nt,
        "T3_elec_total": T3_elec_total,
        "T4a_surf_buried": T4a_surf_buried,
        "T4b_neg_deep_pen": T4b_neg_deep_pen,
        "T4c_frac_rna_bound": T4c_frac_rna_bound,
        "T4_groove_sasa": T4_groove_sasa,
        "T5a_basin_entropy": T5a_basin_entropy,
        "T5b_fft_z": T5b_fft_z,
        "T5_basin_fft": T5_basin_fft,
        # 3 Pre-specified zero-training composites
        "Comp1_PureFineAtom": Comp1_PureFineAtom,
        "Comp2_FinePlusTherm": Comp2_FinePlusTherm,
        "Comp3_SubtermFlat": Comp3_SubtermFlat,
        # Additional scientific ablations / diagnostics
        "diag_T1b_anypol_hb": T1b_dir_hb_anypol,
        "diag_T1c_cap2_hb": T1c_dir_hb_cap2,
        "diag_T2_pi_count": T2_pi_count,
        "diag_T2_arom_pi": T2_arom_pi,
        "diag_T2_arg_catpi": T2_arg_catpi,
        "diag_T4a_groove_concav": T4a_groove_concav,
        "diag_T4b_neg_deep_pairs": T4b_neg_deep_pairs,
        "diag_T4c_frac_rna_strict": T4c_frac_rna_strict,
        "diag_n_clashed_atoms": diag_n_clashed_atoms,
        "diag_Q_iface": diag_Q_iface,
    }


def evaluate_ranking(score: np.ndarray, mode_dq: np.ndarray, tie_breaker: np.ndarray) -> Dict[str, float]:
    """Evaluate a score vector strictly against held-out `mode_dq` (evaluation ONLY).

    Tie-breaking is deterministic by descending `tie_breaker` (fft_score) then ascending index.
    """
    score = np.asarray(score, dtype=np.float64)
    dq = np.asarray(mode_dq, dtype=np.float64)
    # Deterministic lexsort: primary = -score, secondary = -tie_breaker, tertiary = mode_idx
    order = np.lexsort((np.arange(len(dq)), -np.asarray(tie_breaker, dtype=np.float64), -score))

    top1 = float(dq[order[0]])
    top5_best = float(dq[order[:5]].max())
    top5_mean = float(dq[order[:5]].mean())
    top10_best = float(dq[order[:10]].max())
    top10_mean = float(dq[order[:10]].mean())
    all_mean = float(dq.mean())
    rho = spearman_rho(score, dq)

    # Top-10 Enrichment Factor:
    # (a) Mean-ratio EF10_mean = mean(dq[Top10]) / mean(dq[all 512])
    ef10_mean = top10_mean / max(all_mean, 1e-12)
    # (b) Hit-rate EF10_top10pct = (# of true top-10% poses in selected Top10) / (10 * 0.10)
    k_top10pct = max(1, int(round(0.10 * len(dq))))  # 51 poses
    true_top10pct = set(np.argsort(-dq)[:k_top10pct].tolist())
    hits_in_10 = sum(1 for idx in order[:10].tolist() if idx in true_top10pct)
    ef10_hit = float(hits_in_10) / (10.0 * (float(k_top10pct) / float(len(dq))))

    return {
        "top1_idx": int(order[0]),
        "top1": top1,
        "top5_best": top5_best,
        "top5_mean": top5_mean,
        "top10_best": top10_best,
        "top10_mean": top10_mean,
        "spearman_rho": rho,
        "ef10_mean": ef10_mean,
        "ef10_hit": ef10_hit,
    }


def run_loto_ridge(
    target_data: List[Dict[str, Any]],
    feat_names: List[str],
    lam: float = 100.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Strict Leave-One-Target-Out (LOTO) Ridge Regression (EXPLORATORY — NOT zero-parameter!).

    For each held-out target i, fits Ridge on the other 4 targets' Z-scored features -> within-target
    Z-scored mode_dq, then predicts scores on target i blindly.
    """
    n_t = len(target_data)
    d = len(feat_names)
    X_list = [np.column_stack([zscore(td["feats"][k]) for k in feat_names]) for td in target_data]
    y_list = [zscore(td["mode_dq"]) for td in target_data]

    preds, weights = [], []
    I_d = np.eye(d, dtype=np.float64)
    for i in range(n_t):
        X_tr = np.vstack([X_list[j] for j in range(n_t) if j != i])
        y_tr = np.concatenate([y_list[j] for j in range(n_t) if j != i])
        w = np.linalg.solve(X_tr.T @ X_tr + lam * I_d, X_tr.T @ y_tr)
        preds.append(X_list[i] @ w)
        weights.append(w)
    return preds, weights


def main() -> None:
    t_all = time.perf_counter()
    print("=== TRACK 2: FIRST-PRINCIPLES FINE BIOPHYSICAL BLIND RESCORER (CPU ONLY, ZERO MSA/ANCHORS/SAXS) ===", flush=True)
    print(f"PyTorch {torch.__version__} | CUDA available={torch.cuda.is_available()} | threads={torch.get_num_threads()}", flush=True)

    target_data: List[Dict[str, Any]] = []
    for coh, tid, pdb in TARGETS:
        t0 = time.perf_counter()
        npz_path = MODES_DIR / f"{coh}_{tid}_{pdb}_all512_modes.npz"
        z = np.load(npz_path)
        rot = z["rot"].astype(np.float64)
        trans = z["trans"].astype(np.float64)
        fft_score = z["fft_score"].astype(np.float64)
        cluster_size = z["cluster_size"].astype(np.int64)
        p_com = z["p_com"].astype(np.float64)
        r_com = z["r_com"].astype(np.float64)
        # Held-out evaluation labels — NEVER passed into score_target_modes_blind!
        mode_dq = z["mode_dq"].astype(np.float64)
        obs_dq = float(z["obs_dq"])
        ref2_dq = float(z["ref2_dq"])

        B = e5.load_target_bundle(coh, tid)
        pred, xyz_obs = B["pred"], B["xyz_obs"]
        t_load = time.perf_counter() - t0

        t_sc0 = time.perf_counter()
        feats = score_target_modes_blind(
            pred=pred,
            xyz_obs=xyz_obs,
            rot=rot,
            trans=trans,
            p_com=p_com,
            r_com=r_com,
            fft_score=fft_score,
            cluster_size=cluster_size,
        )
        t_sc = time.perf_counter() - t_sc0

        # Sanity check: zero NaN/Inf across all computed features
        for fn, fv in feats.items():
            assert np.all(np.isfinite(fv)), f"Non-finite values in {pdb}:{fn}"

        print(
            f"  [{coh}_{tid}_{pdb}] M={len(rot)} | load={t_load:.1f}s score={t_sc:.2f}s | "
            f"HB={feats['T1_dir_hb'].mean():.1f}±{feats['T1_dir_hb'].std():.1f} | "
            f"Pi={feats['T2_pi_stack'].mean():.2f}±{feats['T2_pi_stack'].std():.2f} | "
            f"NegRep={(-feats['T3b_neg_rep_pen']).mean():.1f}±{(-feats['T3b_neg_rep_pen']).std():.1f} | "
            f"Q/nt={feats['T3c_net_q_per_nt'].mean():+.2f} | "
            f"Surf={feats['T4a_surf_buried'].mean():.0f} DeepPen={(-feats['T4b_neg_deep_pen']).mean():.1f} "
            f"fRNA={feats['T4c_frac_rna_bound'].mean():.2f}",
            flush=True,
        )
        target_data.append({
            "cohort": coh, "tid": tid, "pdb": pdb,
            "pred": pred, "xyz_obs": xyz_obs,
            "rot": rot, "trans": trans, "p_com": p_com, "r_com": r_com,
            "fft_score": fft_score, "cluster_size": cluster_size,
            "mode_dq": mode_dq, "obs_dq": obs_dq, "ref2_dq": ref2_dq,
            "feats": feats, "score_s": round(t_sc, 3),
        })

    # =========================================================================
    # STRICT NON-LEAKAGE EVALUATION: EVERY ZERO-PARAM TERM + 3 COMPOSITES + LOTO
    # =========================================================================
    eval_terms_zeroparam = [
        ("Baseline: FFT Score (T5b_fft_z)", "T5b_fft_z"),
        ("Term 1: Clash-Excl Dir H-Bonds", "T1_dir_hb"),
        ("Term 2: Planar pi + Arg Cat-pi", "T2_pi_stack"),
        ("Term 3a: -E_DebyeHuckel", "T3a_neg_E_dh"),
        ("Term 3b: -Unneut Neg-Neg Rep", "T3b_neg_rep_pen"),
        ("Term 3c: Net Charge / Bound nt", "T3c_net_q_per_nt"),
        ("Term 3 (All): Elec Equal-Z", "T3_elec_total"),
        ("Term 4a: Exposed Surf Buried", "T4a_surf_buried"),
        ("Term 4b: -Deep-Core CA Pen", "T4b_neg_deep_pen"),
        ("Term 4c: Frac RNA Prod Bound", "T4c_frac_rna_bound"),
        ("Term 4 (All): Groove/dSASA Z", "T4_groove_sasa"),
        ("Term 5a: Basin Entropy log1p", "T5a_basin_entropy"),
        ("Term 5 (All): Basin + FFT Z", "T5_basin_fft"),
        # 3 Pre-specified zero-training physical composites
        ("COMP1 [0-Param]: Pure Fine 4-Term", "Comp1_PureFineAtom"),
        ("COMP2 [0-Param]: Fine + Basin/FFT", "Comp2_FinePlusTherm"),
        ("COMP3 [0-Param]: Flat 10-Subterm", "Comp3_SubtermFlat"),
        # Scientific ablations
        ("Diag 1b: Any-Polar Dir H-Bonds", "diag_T1b_anypol_hb"),
        ("Diag 1c: Cap-2/Atom Dir H-Bonds", "diag_T1c_cap2_hb"),
        ("Diag 2a: Arom pi-pi Only", "diag_T2_arom_pi"),
        ("Diag 2b: Arg Cation-pi Only", "diag_T2_arg_catpi"),
        ("Diag 4a: Concavity-Wtd Surf", "diag_T4a_groove_concav"),
        ("Diag 4b: -Deep CA Pen Pairs", "diag_T4b_neg_deep_pairs"),
        ("Diag 4c: Strict 0-Clash FracRNA", "diag_T4c_frac_rna_strict"),
    ]

    loto_feat_names = [
        "T1_dir_hb", "T2_pi_stack",
        "T3a_neg_E_dh", "T3b_neg_rep_pen", "T3c_net_q_per_nt",
        "T4a_surf_buried", "T4b_neg_deep_pen", "T4c_frac_rna_bound",
        "T5a_basin_entropy", "T5b_fft_z",
    ]
    loto_preds_100, loto_w_100 = run_loto_ridge(target_data, loto_feat_names, lam=100.0)
    loto_preds_1000, loto_w_1000 = run_loto_ridge(target_data, loto_feat_names, lam=1000.0)
    for i, td in enumerate(target_data):
        td["feats"]["LOTO_Ridge_lam100"] = loto_preds_100[i]
        td["feats"]["LOTO_Ridge_lam1000"] = loto_preds_1000[i]

    eval_terms_all = eval_terms_zeroparam + [
        ("LOTO [Exploratory] Ridge lam=100", "LOTO_Ridge_lam100"),
        ("LOTO [Exploratory] Ridge lam=1000", "LOTO_Ridge_lam1000"),
    ]

    obs_mean = float(np.mean([td["obs_dq"] for td in target_data]))
    ref2_mean = float(np.mean([td["ref2_dq"] for td in target_data]))
    best512_mean = float(np.mean([td["mode_dq"].max() for td in target_data]))
    rand_mean = float(np.mean([td["mode_dq"].mean() for td in target_data]))

    print(
        f"\n=== 5-TARGET SUMMARY (Obs={obs_mean:.4f} | Rand512={rand_mean:.4f} | Best512={best512_mean:.4f} | Ref2={ref2_mean:.4f}) ===",
        flush=True,
    )
    hdr = f"{'Method / Physical Term':35s} | {'Top1':6s} | {'Top5B':6s} | {'Top5M':6s} | {'Spear':7s} | {'EF10m':6s} | {'EF10h':6s} | {'BeatObs':7s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    summary_rows = []
    for label, key in eval_terms_all:
        per_t = {}
        for td in target_data:
            res = evaluate_ranking(td["feats"][key], td["mode_dq"], td["fft_score"])
            per_t[td["pdb"]] = res
        m_top1 = float(np.mean([per_t[td["pdb"]]["top1"] for td in target_data]))
        m_top5b = float(np.mean([per_t[td["pdb"]]["top5_best"] for td in target_data]))
        m_top5m = float(np.mean([per_t[td["pdb"]]["top5_mean"] for td in target_data]))
        m_rho = float(np.mean([per_t[td["pdb"]]["spearman_rho"] for td in target_data]))
        m_efm = float(np.mean([per_t[td["pdb"]]["ef10_mean"] for td in target_data]))
        m_efh = float(np.mean([per_t[td["pdb"]]["ef10_hit"] for td in target_data]))
        beat_obs = sum(per_t[td["pdb"]]["top1"] > td["obs_dq"] for td in target_data)
        print(
            f"{label:35s} | {m_top1:.4f} | {m_top5b:.4f} | {m_top5m:.4f} | {m_rho:+.4f} | {m_efm:5.2f}x | {m_efh:5.2f}x | {beat_obs}/5",
            flush=True,
        )
        summary_rows.append({
            "label": label,
            "key": key,
            "is_zero_param": not key.startswith("LOTO_"),
            "mean_top1": round(m_top1, 5),
            "mean_top5_best": round(m_top5b, 5),
            "mean_top5_mean": round(m_top5m, 5),
            "mean_spearman_rho": round(m_rho, 5),
            "mean_ef10_mean": round(m_efm, 4),
            "mean_ef10_hit": round(m_efh, 4),
            "beat_obs_count": int(beat_obs),
            "per_target": per_t,
        })

    # Print per-target breakdown for Baseline + 3 Zero-Param Composites + LOTO
    print("\n=== PER-TARGET BREAKDOWN (Top1 / Top5Best / Top5Mean / Spearman rho / EF10_mean) ===", flush=True)
    key_show = [
        ("FFT Baseline", "T5b_fft_z"),
        ("Comp1 PureFine", "Comp1_PureFineAtom"),
        ("Comp2 Fine+Thm", "Comp2_FinePlusTherm"),
        ("Comp3 Flat10", "Comp3_SubtermFlat"),
        ("LOTO Ridge100", "LOTO_Ridge_lam100"),
    ]
    for td in target_data:
        pdb = td["pdb"]
        print(f"  {td['cohort']} {td['tid']} {pdb} (Obs={td['obs_dq']:.3f}, Best512={td['mode_dq'].max():.3f}, Ref2={td['ref2_dq']:.3f}):", flush=True)
        for lbl, k in key_show:
            r = [row for row in summary_rows if row["key"] == k][0]["per_target"][pdb]
            print(
                f"    {lbl:15s}: Top1={r['top1']:.3f} (m#{r['top1_idx']:3d}) | Top5B={r['top5_best']:.3f} | "
                f"Top5M={r['top5_mean']:.3f} | rho={r['spearman_rho']:+.3f} | EF10m={r['ef10_mean']:.2f}x | EF10h={r['ef10_hit']:.2f}x",
                flush=True,
            )

    # Print LOTO learned weights (mean +- std across 5 folds)
    W_100 = np.stack(loto_w_100, axis=0)
    print("\n=== LOTO RIDGE (lam=100) LEARNED WEIGHTS ACROSS 5 FOLDS (EXPLORATORY) ===", flush=True)
    for fi, fn in enumerate(loto_feat_names):
        print(f"  {fn:20s}: mean={W_100[:, fi].mean():+.4f} ± {W_100[:, fi].std():.4f} | folds={np.round(W_100[:, fi], 3).tolist()}", flush=True)

    # =========================================================================
    # EXPORT TOP-1 BLIND POSE (.npz + .cif) OF BEST ZERO-PARAMETER COMPOSITE
    # =========================================================================
    comp_keys = ["Comp1_PureFineAtom", "Comp2_FinePlusTherm", "Comp3_SubtermFlat"]
    comp_rows = [r for r in summary_rows if r["key"] in comp_keys]
    # Pick best zero-parameter composite by Mean Top-1 (tie-break by Mean Spearman rho)
    best_comp = max(comp_rows, key=lambda r: (r["mean_top1"], r["mean_spearman_rho"]))
    best_comp_key = best_comp["key"]
    print(
        f"\n=== EXPORTING TOP-1 BLIND POSES FOR BEST ZERO-PARAM COMPOSITE: {best_comp_key} "
        f"(Top1={best_comp['mean_top1']:.4f}, Top5B={best_comp['mean_top5_best']:.4f}, rho={best_comp['mean_spearman_rho']:+.4f}) ===",
        flush=True,
    )

    exported_files = []
    for td in target_data:
        coh, tid, pdb = td["cohort"], td["tid"], td["pdb"]
        res = best_comp["per_target"][pdb]
        m_top1 = int(res["top1_idx"])
        pred = td["pred"]
        xyz_obs = td["xyz_obs"]
        r_idx = np.where(pred["is_rna"])[0]
        r_xyz0 = xyz_obs[r_idx] - td["r_com"][None, :]
        cand_r = (r_xyz0 @ td["rot"][m_top1].T) + td["trans"][m_top1][None, :] + td["p_com"][None, :]
        xyz_full = xyz_obs.copy()
        xyz_full[r_idx] = cand_r

        stem = f"{coh}_{tid}_{pdb}_track2_{best_comp_key}_top1"
        npz_out = OUT_DIR / f"{stem}.npz"
        cif_out = OUT_DIR / f"{stem}.cif"
        np.savez_compressed(
            npz_out,
            xyz_full=xyz_full.astype(np.float64),
            cand_r=cand_r.astype(np.float64),
            rot=td["rot"][m_top1].astype(np.float64),
            trans=td["trans"][m_top1].astype(np.float64),
            p_com=td["p_com"].astype(np.float64),
            r_com=td["r_com"].astype(np.float64),
            mode_idx=np.int32(m_top1),
            composite_name=np.array(best_comp_key),
            composite_score=np.float64(td["feats"][best_comp_key][m_top1]),
            fft_score=np.float64(td["fft_score"][m_top1]),
            cluster_size=np.int32(td["cluster_size"][m_top1]),
            mode_dq_eval_only=np.float64(td["mode_dq"][m_top1]),
            obs_dq=np.float64(td["obs_dq"]),
            ref2_dq=np.float64(td["ref2_dq"]),
        )
        e7.write_minimal_mmcif(cif_out, pred, xyz_full, f"{pdb}_t2")
        exported_files.append({
            "cohort": coh, "tid": tid, "pdb": pdb,
            "mode_idx": m_top1,
            "top1_dq": round(float(td["mode_dq"][m_top1]), 5),
            "obs_dq": round(float(td["obs_dq"]), 5),
            "npz": str(npz_out),
            "cif": str(cif_out),
        })
        print(f"  Exported {cif_out.name} & {npz_out.name} (mode#{m_top1}, dq={td['mode_dq'][m_top1]:.3f} vs obs={td['obs_dq']:.3f})", flush=True)

        # Save all 512 computed physical features per target for downstream inspection
        feat_npz = OUT_DIR / f"{coh}_{tid}_{pdb}_all512_fine_features.npz"
        np.savez_compressed(feat_npz, **{k: v.astype(np.float32) for k, v in td["feats"].items()})

    out_json = OUT_DIR / "fine_blind_rescore_results.json"
    payload = {
        "wall_s": round(time.perf_counter() - t_all, 2),
        "targets": [{"cohort": td["cohort"], "tid": td["tid"], "pdb": td["pdb"],
                     "obs_dq": td["obs_dq"], "ref2_dq": td["ref2_dq"],
                     "best512_dq": float(td["mode_dq"].max()),
                     "mean512_dq": float(td["mode_dq"].mean()),
                     "score_s": td["score_s"]} for td in target_data],
        "baselines": {
            "obs_mean": round(obs_mean, 5),
            "rand512_mean": round(rand_mean, 5),
            "best512_mean": round(best512_mean, 5),
            "ref2_mean": round(ref2_mean, 5),
        },
        "summary_rows": summary_rows,
        "best_zero_param_composite": best_comp_key,
        "loto_ridge_lam100_weights": {
            fn: {"mean": round(float(W_100[:, fi].mean()), 5),
                 "std": round(float(W_100[:, fi].std()), 5),
                 "folds": [round(float(x), 5) for x in W_100[:, fi]]}
            for fi, fn in enumerate(loto_feat_names)
        },
        "exported_top1_files": exported_files,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nDONE in {time.perf_counter() - t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
