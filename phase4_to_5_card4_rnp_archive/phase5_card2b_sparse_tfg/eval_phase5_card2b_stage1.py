#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1 Root Evaluator — Complete Hardened End-to-End Pipeline (v5).

Hardened per Codex #1 (§59/§61/§63/§65/§67) and Codex #2 (§57/§59/§61/§63/§65):
  1. Unconditional Pre-Unblinding Barrier (`verify_blind_lock_before_unblinding` + `--pre_unblind_check`):
     - Explicitly rejects `python -O` (`not __debug__`) and uses `_require(...)` raising `ValueError`
       (never strippable `assert`) for EVERY security, integrity, and schema check.
     - Re-hashes on-disk dependencies (`run_phase5_card2b_stage1.py`, `sparse_dist_ops.py`,
       `local_em_ops.py`), `stage1_public_packet_summary.json`, optional `--expected_blind_lock_sha256`,
       and actual on-disk `blind_packets/<pdb>_blind_packets.json` files vs public summary & lock.
     - Validates top-level lock == all 3 per-target locks, target seed IDs, per-set `base_seed`,
       flags (`run_mid_window=True`, `max_eqcost_chunks=4`), all 32 packets × 2 sets × all arms & 4
       prefixes, exact tensor shapes/SHAs, exact prefix bit-identity `Base_U_EqCost_raw[:5]==Base_U_raw`
       & `Base_U_EqCost_RelV2[:5]==Base_U_RelV2`, 200-step `TFG_Zero` parity <= 1e-5.
     - Directly RECOMPUTES every `native_top1_idx`, `fixedpool_base_huber`, all 4 `eqcost_prefix_picks`
       (`k=1..4`), and `eqcost_calibration` (`k_eq_chunks`, `k_overspend_sens_chunks`, flags, budgets)
       using the exact locked runner selectors (`select_huber_rerank_idx`, `select_non_overspending_eqcost_k`,
       `select_blind_top1_strict`), enforcing strict non-bool integer bounds and distinguishing missing
       keys from legal all-invalid `None`.
  2. Anchored Sealed Manifest Verification (on first read, single byte buffer):
     - Reads `sealed_manifest_path` bytes ONCE, verifies SHA-256 == `pub["sealed_manifest_sha256"]`
       (locked `4cd5ed2c...`) BEFORE parsing JSON; verifies exact 3 targets, per-target blind-packet SHA,
       exact opaque ID set, and 1-to-1 non-overlapping `(packet_id, arm_name)` bijections (zero overwrites).
  3. Complete Unified Full-BA1 Chain Map Requirement (`resolve_unified_ba1_chain_map`):
     - Primary comparison (`DockQ`, `Fnat_unrestrained`, `chirality`) REQUIRES a valid complete within-entity
       bijection from DockQ worker (`complete_dockq_exact_match` or `complete_dockq_copy_swap_vs_contact`).
     - Any missing PR interface, partial/incomplete map, cross-entity map, or non-bijective map marks primary
       metrics missing/invalid (preserving true `risk_set_member_digest16`); contact-bijection fallback is
       strictly diagnostic-only and never feeds primary metrics or the Dev Gate!
  4. Exact Rational (`fractions.Fraction`) Arithmetic for `Fnat_unrestrained` & Zero-Tolerance Sign Tests:
     - Computes exact `Fraction(rec_a - rec_b, kept)` per packet -> exact packet-equal `(P1, P2)` ->
       exact set-equal `(u, v)` -> exact target-equal `(3 targets)` macro deltas.
     - Every strict `> 0` gate criterion uses EXACT `Fraction > 0` (eliminating IEEE-754 ~1e-19 false positives).
  5. Unified & Explicitly Separated Complete vs Observed Denominators + Exact 2x2 Risk-Set Enforcement:
     - Both `Fnat_unrestrained` and `DockQ` report identical hierarchical completeness accounting
       (`n_complete_targets`, `n_targets_with_any_observed`, `n_valid_cells` out of 12, explicit `missing_cells`,
       `complete_macro`, `complete_targets_subset_macro`, and `hierarchical_observed_macro`).
     - 2x2 RNA 2D proxy interaction checks applicability across ALL 4 `(set, packet)` slots and enforces exact
       4-cell `risk_set_member_digest16` equality per `(set, packet)` BEFORE computing exact `Fraction` interaction.
     - Stage-1 Dev Gate checks completeness across ALL FIVE primary contrasts (`Base_U`, `PermNull`,
       `Terminal_Opt`, `Rerank_FixedPool`, `Rerank_EqualCost`) on BOTH `Fnat_unrestrained` and `DockQ`, plus
       primary `W_early_Clean_fixedTop1` `v2` gate (`added >= 1, lost == 0, missing == 0`), while separately
       reporting `auxiliary_v2_missing_counts` and `v1_gates_vs_Base_U` across all arms.
  6. Report Completeness:
     - Saves `Base_U` all-5 per-sample `dockq`, `pr_interfaces`, per-packet same-mask `unres_pm2`, same-index
       `si=0..4` paired deltas (`Fnat_unrestrained` & `DockQ`) with complete/observed counts, `pr_interfaces` on
       every Top-1, input restraint satisfaction rates, `PermNull` accidental Clean-restraint satisfaction rate,
       and dual-set `v1` & `v2` pass ledgers.
  7. Full Zero-Reference `--smoke_test` as `nobody` (UID 65534):
     - Runs unit tests, REAL local `BOUND_WORKER` subprocess check on distinguishable multi-atom CIFs (`X->A, Y->B, Z->C`),
       full synthetic 3-target end-to-end locked run, exact `Fraction` zero-cancellation test (`1/25 + (2/25 - 3/25) == 0`),
       non-zero 2x2 interaction & mismatched-digest rejection, incomplete-chain-map rejection, tampered-manifest rejection,
       and all 6 tampered-lock/index/budget rejection checks!
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import math
import os
import string
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
for p in (str(P3D), str(P4D), str(P5D), str(C2A), str(C2B)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_packets import LOCKED_STAGE1_TARGETS, parse_cif_label_atoms
from eval_stage_a_gate_only import write_clean_native_ba1_cif, write_pred_cif_from_ucache
from local_em_ops import same_type_nonlocal_pair_set
from phase4_regression_tests import select_blind_top1_strict
from run_phase5_card2b_stage1 import (
    TARGET_SEED_ID,
    resolve_opaque_packet_to_potential,
    select_huber_rerank_idx,
    select_non_overspending_eqcost_k,
)

EXPECTED_LOCKED_SHAS = {
    "runner_sha256": "334a8266d1cdb0727021f814c9f36cffd7b29fefceae5d86684455308dc61952",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "base_ckpt_sha256": "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "sealed_manifest_sha256": "4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b",
}

EXPECTED_ARMS_BY_TARGET = {
    "9N9C": {"Clean", "Drop1", "Contam20", "PermNull", "RNA_BP_Only", "Clean_Plus_RNA_BP"},
    "8ZQ9": {"Clean", "Drop1", "Contam20", "PermNull", "RNA_BP_Only", "Clean_Plus_RNA_BP"},
    "8CBO": {"Clean", "Drop1", "Contam20", "PermNull"},
}

PRIMARY_5_CONTRASTS = (
    "W_early_Clean_vs_Base_U",
    "W_early_Clean_vs_PermNull",
    "W_early_Clean_vs_Terminal_Opt",
    "W_early_Clean_Huber_vs_Rerank_FixedPool",
    "W_early_Clean_Huber_vs_Rerank_EqualCost",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is forbidden for Stage-1 verification/evaluation.")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _frac_to_str(f: Optional[Fraction]) -> Optional[str]:
    return None if f is None else f"{f.numerator}/{f.denominator}"


def _frac_to_float(f: Optional[Fraction]) -> Optional[float]:
    return None if f is None else float(f)


def _parse_frac(s: Optional[str]) -> Optional[Fraction]:
    return None if s is None else Fraction(s)


def _check_opt_int_in_range(val: Any, upper_excl: int, name: str) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"`{name}` must be non-bool int or None, got {type(val).__name__}: {val!r}")
    if not (0 <= val < upper_excl):
        raise ValueError(f"`{name}` out of range [0, {upper_excl}): {val}")
    return val


def _check_bool_list(val: Any, length: int, name: str) -> List[bool]:
    _require(isinstance(val, list) and len(val) == length, f"`{name}` must be list of len {length}")
    for i, x in enumerate(val):
        _require(isinstance(x, bool), f"`{name}[{i}]` must be bool, got {type(x).__name__}")
    return list(val)


def _check_opt_float_list(val: Any, length: int, name: str) -> List[Optional[float]]:
    _require(isinstance(val, list) and len(val) == length, f"`{name}` must be list of len {length}")
    out: List[Optional[float]] = []
    for i, x in enumerate(val):
        if x is None:
            out.append(None)
        else:
            _require((not isinstance(x, bool)) and isinstance(x, (int, float)) and math.isfinite(float(x)),
                     f"`{name}[{i}]` must be finite float or None, got {x!r}")
            out.append(float(x))
    return out


def _recompute_native_top1(r_scores: Sequence[Optional[float]], fin_raw: Optional[Sequence[bool]] = None) -> Optional[int]:
    n = len(r_scores)
    cands = []
    for i in range(n):
        sc = r_scores[i]
        ok_raw = True if fin_raw is None else bool(fin_raw[i])
        feas = ok_raw and (sc is not None) and math.isfinite(float(sc))
        cands.append({"s": (float(sc) if feas else -float("inf")), "feasible": feas})
    if any(c["feasible"] for c in cands):
        idx, _ = select_blind_top1_strict(cands, key="s")
        return int(idx) if idx is not None else None
    return None


def _recompute_huber_rerank(
    stored_losses: Sequence[Optional[float]],
    r_scores: Sequence[Optional[float]],
    fin_flags: Sequence[bool],
) -> Tuple[Optional[int], int]:
    raw_losses = [float("nan") if (lv is None or not fin_flags[i]) else float(lv) for i, lv in enumerate(stored_losses)]
    tie_sc = [(-float("inf") if s is None else float(s)) for s in r_scores]
    pick, _, n_inv = select_huber_rerank_idx(raw_losses, tie_sc, finite_mask=fin_flags)
    return pick, int(n_inv)


def _member_digest16(pairs: Set[Tuple[int, int]]) -> str:
    h = hashlib.sha256()
    for p, r in sorted(pairs):
        h.update(f"{p}:{r};".encode())
    return h.hexdigest()[:16]


def dockq_3terms_from_ifaces(pr_interfaces: Dict[str, Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not pr_interfaces:
        return {"fnat_term": None, "irmsd_term": None, "lrmsd_term": None, "sum_q": None}
    fn_t, ir_t, lr_t = [], [], []
    for d in pr_interfaces.values():
        fn = float(d["fnat"])
        ir = float(d["iRMSD"])
        lr = float(d["LRMSD"])
        fn_t.append(fn / 3.0)
        ir_t.append((1.0 / (1.0 + (ir / 1.5) ** 2)) / 3.0)
        lr_t.append((1.0 / (1.0 + (lr / 8.5) ** 2)) / 3.0)
    m_fn, m_ir, m_lr = float(np.mean(fn_t)), float(np.mean(ir_t)), float(np.mean(lr_t))
    return {"fnat_term": m_fn, "irmsd_term": m_ir, "lrmsd_term": m_lr, "sum_q": m_fn + m_ir + m_lr}


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray, allow_reflection: bool = False) -> float:
    _require(P.shape == Q.shape and P.ndim == 2 and P.shape[1] == 3, f"Bad shapes {P.shape} vs {Q.shape}")
    if P.shape[0] < 3:
        return float("nan")
    p = P.astype(np.float64) - P.astype(np.float64).mean(axis=0, keepdims=True)
    q = Q.astype(np.float64) - Q.astype(np.float64).mean(axis=0, keepdims=True)
    H = p.T @ q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.eye(3)
    if (not allow_reflection) and (d < 0):
        D[2, 2] = -1.0
    elif allow_reflection and (d > 0):
        D[2, 2] = -1.0
    R = Vt.T @ D @ U.T
    diff = (p @ R.T) - q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def chirality_mirror_diagnostic(P: np.ndarray, Q: np.ndarray) -> Dict[str, Any]:
    rmsd_pos = kabsch_rmsd(P, Q, allow_reflection=False)
    rmsd_neg = kabsch_rmsd(P, Q, allow_reflection=True)
    mirror_preferred = bool(np.isfinite(rmsd_pos) and np.isfinite(rmsd_neg) and (rmsd_neg + 0.5 < rmsd_pos))
    return {
        "rmsd_det_pos1_A": float(rmsd_pos) if np.isfinite(rmsd_pos) else None,
        "rmsd_det_neg1_A": float(rmsd_neg) if np.isfinite(rmsd_neg) else None,
        "mirror_preferred": mirror_preferred,
    }


def make_sequence_mask_fn(masked_prot_res: Sequence[int], masked_rna_res: Sequence[int], radius: int):
    mp = tuple(sorted(set(int(x) for x in masked_prot_res)))
    mr = tuple(sorted(set(int(x) for x in masked_rna_res)))
    spec_hash = hashlib.sha256(f"seq|r={radius}|p={mp}|rn={mr}".encode()).hexdigest()[:16]

    def _keep(p: int, r: int) -> Tuple[bool, bool]:
        ok = all(abs(p - ep) > radius for ep in mp) and all(abs(r - er) > radius for er in mr)
        return ok, False

    return _keep, spec_hash


def make_spatial_mask_fn(
    ca_coords_chain: Dict[int, np.ndarray],
    c1_coords_chain: Dict[int, np.ndarray],
    masked_prot_xyz_all_copies: List[np.ndarray],
    masked_rna_xyz_all_copies: List[np.ndarray],
    radius_A: float = 8.0,
):
    h = hashlib.sha256(f"sp|r={radius_A}|np={len(masked_prot_xyz_all_copies)}|nr={len(masked_rna_xyz_all_copies)}".encode())
    for q in masked_prot_xyz_all_copies + masked_rna_xyz_all_copies:
        h.update(np.round(q, 3).tobytes())
    spec_hash = h.hexdigest()[:16]

    def _keep(p: int, r: int) -> Tuple[bool, bool]:
        px = ca_coords_chain.get(p)
        rx = c1_coords_chain.get(r)
        if px is None or rx is None:
            return False, True
        ok_p = all(float(np.linalg.norm(px - q)) > radius_A for q in masked_prot_xyz_all_copies)
        ok_r = all(float(np.linalg.norm(rx - q)) > radius_A for q in masked_rna_xyz_all_copies)
        return (ok_p and ok_r), False

    return _keep, spec_hash


def compute_unrestrained_fnat_single_iface(
    native_contacts: Set[Tuple[int, int]],
    pred_contacts: Optional[Set[Tuple[int, int]]],
    keep_mask_fn,
    mask_spec_hash: str,
    *,
    pred_chains_present: bool = True,
) -> Dict[str, Any]:
    n_tot = len(native_contacts)
    kept_nat: Set[Tuple[int, int]] = set()
    n_spatial_missing_nat = 0
    for pr in native_contacts:
        ok, is_miss = keep_mask_fn(pr[0], pr[1])
        if is_miss:
            n_spatial_missing_nat += 1
        elif ok:
            kept_nat.add(pr)
    n_kept = len(kept_nat)
    excluded_frac = (1.0 - (n_kept / float(n_tot))) if n_tot > 0 else None

    if (not pred_chains_present) or (pred_contacts is None):
        return {
            "pred_status": "chain_absent",
            "total_native": n_tot,
            "kept_denominator": n_kept,
            "spatial_missing_native_excluded": n_spatial_missing_nat,
            "excluded_frac": excluded_frac,
            "recovered": None,
            "false_contacts": None,
            "fnat_unrestrained": None,
            "fnat_unrestrained_exact": None,
            "precision_unrestrained": None,
            "defined": False,
            "kept_nat_member_digest16": _member_digest16(kept_nat),
            "mask_spec_digest16": mask_spec_hash,
        }

    kept_pred = {pr for pr in pred_contacts if keep_mask_fn(pr[0], pr[1])[0]}
    recovered = kept_nat & kept_pred
    false_c = kept_pred - kept_nat
    n_rec = len(recovered)
    n_fp = len(false_c)

    fnat_exact = None if n_kept == 0 else Fraction(n_rec, n_kept)
    prec_u = (n_rec / float(n_rec + n_fp)) if (n_rec + n_fp) > 0 else None
    pstat = "valid_empty_contacts" if len(pred_contacts) == 0 else "valid_contacts"
    return {
        "pred_status": pstat,
        "total_native": n_tot,
        "kept_denominator": n_kept,
        "spatial_missing_native_excluded": n_spatial_missing_nat,
        "excluded_frac": excluded_frac,
        "recovered": n_rec,
        "false_contacts": n_fp,
        "fnat_unrestrained": _frac_to_float(fnat_exact),
        "fnat_unrestrained_exact": _frac_to_str(fnat_exact),
        "precision_unrestrained": prec_u,
        "defined": (n_kept > 0),
        "kept_nat_member_digest16": _member_digest16(kept_nat),
        "mask_spec_digest16": mask_spec_hash,
    }


def aggregate_interfaces_dual(per_iface: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    all_keys = sorted(per_iface.keys())
    absent_keys = [k for k in all_keys if per_iface[k]["pred_status"] == "chain_absent"]
    defined_keys = [k for k in all_keys if per_iface[k]["defined"]]
    undef_keys = [k for k in all_keys if (not per_iface[k]["defined"]) and k not in absent_keys]

    if len(all_keys) == 0:
        status = "no_interfaces"
    elif len(absent_keys) > 0:
        status = "missing_pred_chain"
    elif len(defined_keys) == 0:
        status = "all_undefined"
    elif len(defined_keys) < len(all_keys):
        status = "partial_defined"
    else:
        status = "all_defined"

    if status in ("no_interfaces", "missing_pred_chain", "all_undefined"):
        pooled_f: Optional[Fraction] = None
        ieq_f: Optional[Fraction] = None
        tot_kept = sum(int(per_iface[k]["kept_denominator"]) for k in all_keys)
        tot_rec = None if status == "missing_pred_chain" else 0
        tot_fp = None if status == "missing_pred_chain" else sum(int(per_iface[k]["false_contacts"]) for k in all_keys)
    else:
        tot_kept = sum(int(per_iface[k]["kept_denominator"]) for k in all_keys)
        tot_rec = sum(int(per_iface[k]["recovered"]) for k in all_keys)
        tot_fp = sum(int(per_iface[k]["false_contacts"]) for k in all_keys)
        pooled_f = Fraction(tot_rec, tot_kept) if tot_kept > 0 else None
        ieq_f = sum(Fraction(int(per_iface[k]["recovered"]), int(per_iface[k]["kept_denominator"])) for k in defined_keys) / Fraction(len(defined_keys), 1)

    risk_sig = [
        (k, int(per_iface[k]["kept_denominator"]), per_iface[k]["kept_nat_member_digest16"], per_iface[k]["mask_spec_digest16"])
        for k in all_keys
    ]
    digest16 = hashlib.sha256(json.dumps(risk_sig).encode()).hexdigest()[:16]
    return {
        "status": status,
        "defined_interfaces": defined_keys,
        "undefined_interfaces": undef_keys,
        "absent_pred_interfaces": absent_keys,
        "n_defined": len(defined_keys),
        "n_total_ifaces": len(all_keys),
        "pooled_contact_weighted_fnat": _frac_to_float(pooled_f),
        "pooled_contact_weighted_fnat_exact": _frac_to_str(pooled_f),
        "interface_equal_fnat": _frac_to_float(ieq_f),
        "interface_equal_fnat_exact": _frac_to_str(ieq_f),
        "pooled_counts": {"kept": tot_kept, "recovered": tot_rec, "false_contacts": tot_fp},
        "risk_set_signature": risk_sig,
        "risk_set_member_digest16": digest16,
    }


def _exact_pooled_fraction(rec: Dict[str, Any]) -> Optional[Fraction]:
    pc = rec.get("pooled_counts")
    if isinstance(pc, dict) and pc.get("recovered") is not None and pc.get("kept") is not None and int(pc["kept"]) > 0:
        if rec.get("pooled_contact_weighted_fnat") is None:
            return None
        return Fraction(int(pc["recovered"]), int(pc["kept"]))
    ex = rec.get("pooled_contact_weighted_fnat_exact")
    if ex is not None:
        return Fraction(ex)
    return None


def _exact_iface_fraction(iface_rec: Dict[str, Any]) -> Optional[Fraction]:
    if not iface_rec or not iface_rec.get("defined"):
        return None
    if iface_rec.get("recovered") is not None and int(iface_rec.get("kept_denominator", 0)) > 0:
        return Fraction(int(iface_rec["recovered"]), int(iface_rec["kept_denominator"]))
    ex = iface_rec.get("fnat_unrestrained_exact")
    return Fraction(ex) if ex is not None else None


def aggregate_p1_p2_paired_delta(
    arm_p1: Optional[Dict[str, Any]],
    ref_p1: Optional[Dict[str, Any]],
    arm_p2: Optional[Dict[str, Any]],
    ref_p2: Optional[Dict[str, Any]],
    primary_iface: Optional[str] = None,
) -> Dict[str, Any]:
    """Within-packet risk-set-checked EXACT-RATIONAL paired delta -> packet-equal (`P1, P2`) summary."""
    def _pkt_diff(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if a is None or b is None:
            return {
                "valid": False, "reason": "missing_packet",
                "d_pooled": None, "d_pooled_exact": None,
                "d_iface_equal": None, "d_iface_equal_exact": None,
                "d_primary_iface": None, "d_primary_iface_exact": None,
            }
        if a["risk_set_member_digest16"] != b["risk_set_member_digest16"]:
            return {
                "valid": False, "reason": "risk_set_mismatch",
                "d_pooled": None, "d_pooled_exact": None,
                "d_iface_equal": None, "d_iface_equal_exact": None,
                "d_primary_iface": None, "d_primary_iface_exact": None,
            }
        fa, fb = _exact_pooled_fraction(a), _exact_pooled_fraction(b)
        if fa is None or fb is None:
            return {
                "valid": False, "reason": f"undefined_{a['status']}_{b['status']}",
                "d_pooled": None, "d_pooled_exact": None,
                "d_iface_equal": None, "d_iface_equal_exact": None,
                "d_primary_iface": None, "d_primary_iface_exact": None,
            }
        # Exact rational pooled diff on identical risk set!
        if a["pooled_counts"]["kept"] != b["pooled_counts"]["kept"]:
            return {
                "valid": False, "reason": "kept_denominator_mismatch",
                "d_pooled": None, "d_pooled_exact": None,
                "d_iface_equal": None, "d_iface_equal_exact": None,
                "d_primary_iface": None, "d_primary_iface_exact": None,
            }
        d_pool_f = fa - fb

        # Exact interface-equal diff (exact if per_interface or exact strings exist, else fallback float)
        ia_ex = _parse_frac(a.get("interface_equal_fnat_exact"))
        ib_ex = _parse_frac(b.get("interface_equal_fnat_exact"))
        d_ieq_f = (ia_ex - ib_ex) if (ia_ex is not None and ib_ex is not None) else None
        d_ieq_fl = (
            _frac_to_float(d_ieq_f)
            if d_ieq_f is not None
            else (float(a["interface_equal_fnat"] - b["interface_equal_fnat"])
                  if (a.get("interface_equal_fnat") is not None and b.get("interface_equal_fnat") is not None) else None)
        )

        d_prim_f: Optional[Fraction] = None
        if primary_iface and "per_interface" in a and "per_interface" in b:
            pa_f = _exact_iface_fraction(a["per_interface"].get(primary_iface))
            pb_f = _exact_iface_fraction(b["per_interface"].get(primary_iface))
            if pa_f is not None and pb_f is not None:
                d_prim_f = pa_f - pb_f

        return {
            "valid": True,
            "reason": None,
            "d_pooled": _frac_to_float(d_pool_f),
            "d_pooled_exact": _frac_to_str(d_pool_f),
            "d_iface_equal": d_ieq_fl,
            "d_iface_equal_exact": _frac_to_str(d_ieq_f),
            "d_primary_iface": _frac_to_float(d_prim_f),
            "d_primary_iface_exact": _frac_to_str(d_prim_f),
        }

    d1 = _pkt_diff(arm_p1, ref_p1)
    d2 = _pkt_diff(arm_p2, ref_p2)
    both_ok = d1["valid"] and d2["valid"]
    f1 = _parse_frac(d1["d_pooled_exact"])
    f2 = _parse_frac(d2["d_pooled_exact"])
    complete_pooled_f = (f1 + f2) / Fraction(2, 1) if (both_ok and f1 is not None and f2 is not None) else None

    i1, i2 = _parse_frac(d1["d_iface_equal_exact"]), _parse_frac(d2["d_iface_equal_exact"])
    complete_ieq_f = (i1 + i2) / Fraction(2, 1) if (both_ok and i1 is not None and i2 is not None) else None
    complete_ieq_fl = (
        _frac_to_float(complete_ieq_f)
        if complete_ieq_f is not None
        else (0.5 * (d1["d_iface_equal"] + d2["d_iface_equal"]) if (both_ok and d1["d_iface_equal"] is not None and d2["d_iface_equal"] is not None) else None)
    )

    p1_f, p2_f = _parse_frac(d1["d_primary_iface_exact"]), _parse_frac(d2["d_primary_iface_exact"])
    complete_prim_f = (p1_f + p2_f) / Fraction(2, 1) if (both_ok and p1_f is not None and p2_f is not None) else None

    common_if_keys: List[str] = []
    common_if_d_f: Optional[Fraction] = None
    if both_ok and "per_interface" in arm_p1 and "per_interface" in ref_p1 and "per_interface" in arm_p2 and "per_interface" in ref_p2:
        common_if_keys = sorted(set(arm_p1["defined_interfaces"]) & set(arm_p2["defined_interfaces"]))
        if common_if_keys:
            dp1_f = sum(_exact_iface_fraction(arm_p1["per_interface"][k]) - _exact_iface_fraction(ref_p1["per_interface"][k]) for k in common_if_keys) / Fraction(len(common_if_keys), 1)
            dp2_f = sum(_exact_iface_fraction(arm_p2["per_interface"][k]) - _exact_iface_fraction(ref_p2["per_interface"][k]) for k in common_if_keys) / Fraction(len(common_if_keys), 1)
            common_if_d_f = (dp1_f + dp2_f) / Fraction(2, 1)

    obs_fracs = [f for f in (f1, f2) if f is not None]
    obs_mean_f = (sum(obs_fracs, Fraction(0, 1)) / Fraction(len(obs_fracs), 1)) if obs_fracs else None
    return {
        "P1": d1,
        "P2": d2,
        "both_packets_valid": both_ok,
        "complete_mean_d_pooled": _frac_to_float(complete_pooled_f),
        "complete_mean_d_pooled_exact": _frac_to_str(complete_pooled_f),
        "complete_mean_d_iface_equal": complete_ieq_fl,
        "complete_mean_d_iface_equal_exact": _frac_to_str(complete_ieq_f),
        "complete_mean_d_primary_iface": _frac_to_float(complete_prim_f),
        "complete_mean_d_primary_iface_exact": _frac_to_str(complete_prim_f),
        "common_defined_ifaces_across_P1_P2": common_if_keys,
        "common_defined_iface_equal_d": _frac_to_float(common_if_d_f),
        "common_defined_iface_equal_d_exact": _frac_to_str(common_if_d_f),
        "observed_subset_mean_d_pooled": _frac_to_float(obs_mean_f),
        "observed_subset_mean_d_pooled_exact": _frac_to_str(obs_mean_f),
        "n_valid_packets": len(obs_fracs),
    }


def _check_opt_bool(val: Any, name: str) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    raise TypeError(f"Gate input `{name}` must be bool or None, got {type(val).__name__}: {val!r}")


def evaluate_target_dual_v2_gate(
    base_u_pass: Optional[bool],
    base_v_pass: Optional[bool],
    arm_p1_u_pass: Optional[bool],
    arm_p1_v_pass: Optional[bool],
    arm_p2_u_pass: Optional[bool],
    arm_p2_v_pass: Optional[bool],
    *,
    missing: bool = False,
) -> Dict[str, Any]:
    if not isinstance(missing, bool):
        raise TypeError(f"`missing` must be bool, got {type(missing).__name__}")
    vals = [
        _check_opt_bool(base_u_pass, "base_u_pass"),
        _check_opt_bool(base_v_pass, "base_v_pass"),
        _check_opt_bool(arm_p1_u_pass, "arm_p1_u_pass"),
        _check_opt_bool(arm_p1_v_pass, "arm_p1_v_pass"),
        _check_opt_bool(arm_p2_u_pass, "arm_p2_u_pass"),
        _check_opt_bool(arm_p2_v_pass, "arm_p2_v_pass"),
    ]
    if missing or any(v is None for v in vals):
        return {
            "cell": "missing",
            "missing_reason": "explicit_missing" if missing else "none_gate_value",
            "base_dual": None, "arm_p1_dual": None, "arm_p2_dual": None, "arm_target_dual": None,
        }
    bu, bv, p1u, p1v, p2u, p2v = vals
    b_dual = bool(bu and bv)
    p1_dual = bool(p1u and p1v)
    p2_dual = bool(p2u and p2v)
    a_dual = bool(p1_dual and p2_dual)
    cell = ("both_pass" if b_dual else "added") if a_dual else ("lost" if b_dual else "both_fail")
    return {
        "cell": cell, "missing_reason": None,
        "base_dual": b_dual, "arm_p1_dual": p1_dual, "arm_p2_dual": p2_dual, "arm_target_dual": a_dual,
    }


def best_within_entity_copy_bijection(
    native_contacts_by_asym: Dict[str, Set[Tuple[int, int]]],
    pred_contacts_by_cid: Dict[str, Set[Tuple[int, int]]],
    native_entity_asyms: Dict[int, List[str]],
    pred_entity_cids: Dict[int, List[str]],
    iface_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, str]:
    ents = sorted(native_entity_asyms.keys())
    per_ent_perms = []
    for e in ents:
        na, pc = list(native_entity_asyms[e]), list(pred_entity_cids[e])
        _require(len(na) == len(pc), f"Entity {e} copy mismatch native={na} vs pred={pc}")
        per_ent_perms.append([(na, list(perm)) for perm in itertools.permutations(pc)])

    best_map: Dict[str, str] = {}
    best_hits = -1
    for combo in itertools.product(*per_ent_perms):
        cmap: Dict[str, str] = {}
        for na, pc_perm in combo:
            for a, c in zip(na, pc_perm):
                cmap[a] = c
        hits = 0
        for ik, nc in native_contacts_by_asym.items():
            im = iface_meta[ik]
            pc_key = f"{cmap[im['prot_asym']]}:{cmap[im['rna_asym']]}"
            hits += len(nc & pred_contacts_by_cid.get(pc_key, set()))
        if hits > best_hits:
            best_hits = hits
            best_map = cmap
    return best_map


def canonical_pred_chain_ids_from_topo(topo: Dict[str, Any]) -> Tuple[np.ndarray, Dict[int, str]]:
    """EXACT same asym_id -> chain_id mapping used by `write_pred_cif_from_ucache`, guaranteeing
    1-to-1 chain ID alignment between contact extraction, chirality, pred CIFs, and DockQ worker!"""
    a2t = topo["atom_to_token_idx"].numpy()
    asym_tok = topo["asym_id"].numpy()
    uniq_a = sorted(set(int(x) for x in asym_tok.tolist()))
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    cid_map = {u: alphabet[k % len(alphabet)] for k, u in enumerate(uniq_a)}
    ch_a = np.array([cid_map[int(asym_tok[int(a2t[ai])])] for ai in range(len(a2t))])
    return ch_a, cid_map


def extract_pred_heavy_contacts_by_cid(
    xyz_np: np.ndarray,
    topo: Dict[str, Any],
    cutoff_A: float = 5.0,
) -> Tuple[Dict[str, Set[Tuple[int, int]]], Set[str], Dict[int, List[str]]]:
    is_p = topo["is_prot_atom"].numpy().astype(bool)
    is_r = topo["is_rna_atom"].numpy().astype(bool)
    a2t = topo["atom_to_token_idx"].numpy()
    res_a = topo["residue_index"].numpy()[a2t]
    ent_a = topo["entity_id"].numpy()[a2t]
    ch_a, _ = canonical_pred_chain_ids_from_topo(topo)
    elem_a = np.array(topo["elements"])

    fin_atom = np.isfinite(xyz_np).all(axis=-1)
    present_chains = set(str(c) for c in ch_a[fin_atom].tolist())
    entity_cids: Dict[int, List[str]] = {}
    for ei in sorted(set(int(x) for x in ent_a.tolist())):
        entity_cids[ei] = sorted(set(str(c) for c in ch_a[ent_a == ei].tolist()))

    heavy = (elem_a != "H") & fin_atom
    p_idx = np.nonzero(is_p & heavy)[0]
    r_idx = np.nonzero(is_r & heavy)[0]
    if p_idx.size == 0 or r_idx.size == 0:
        return {}, present_chains, entity_cids

    tree_p = cKDTree(xyz_np[p_idx])
    tree_r = cKDTree(xyz_np[r_idx])
    pairs = tree_p.query_ball_tree(tree_r, r=cutoff_A)
    out: Dict[str, Set[Tuple[int, int]]] = {}
    for li, r_list in enumerate(pairs):
        if not r_list:
            continue
        pi = p_idx[li]
        pc, pr = str(ch_a[pi]), int(res_a[pi])
        for lj in r_list:
            ri = r_idx[lj]
            rc, rr = str(ch_a[ri]), int(res_a[ri])
            out.setdefault(f"{pc}:{rc}", set()).add((pr, rr))
    return out, present_chains, entity_cids


def resolve_unified_ba1_chain_map(
    dq_cmap: Dict[str, str],
    contact_cmap: Dict[str, str],
    native_entity_asyms: Dict[int, List[str]],
    pred_entity_cids: Dict[int, List[str]],
    asym_to_auth: Dict[str, str],
) -> Dict[str, Any]:
    """STRICT full-BA1 within-entity chain map resolver (Codex #1 §67 + Codex #2 §65).

    Primary metrics REQUIRE a valid complete within-entity bijection from DockQ worker:
      - `complete_dockq_exact_match`: valid complete within-entity DockQ BA1 bijection == contact_cmap
      - `complete_dockq_copy_swap_vs_contact`: valid complete within-entity DockQ BA1 bijection != contact_cmap
    Any incomplete, missing, cross-entity, or non-bijective DockQ map fails closed (`primary_map_valid=False`,
    `active_map=None`); `contact_cmap` is preserved STRICTLY as a diagnostic-only map!
    """
    all_auth_keys = set(asym_to_auth.values())
    all_pred_cids = {c for cl in pred_entity_cids.values() for c in cl}
    if not dq_cmap:
        return {
            "primary_map_valid": False,
            "active_map": None,
            "chain_map_status": "invalid_dockq_missing_map",
            "chain_map_match_vs_dockq": False,
            "coverage_native_chains": 0,
            "expected_native_chains": len(asym_to_auth),
        }
    if len(all_auth_keys) != len(asym_to_auth):
        return {
            "primary_map_valid": False,
            "active_map": None,
            "chain_map_status": "invalid_ambiguous_native_auth_ids",
            "chain_map_match_vs_dockq": False,
            "coverage_native_chains": len(set(dq_cmap.keys()) & all_auth_keys),
            "expected_native_chains": len(asym_to_auth),
        }

    covered_native = set(dq_cmap.keys()) & all_auth_keys
    extra_native = set(dq_cmap.keys()) - all_auth_keys
    if len(covered_native) != len(all_auth_keys) or len(extra_native) > 0:
        return {
            "primary_map_valid": False,
            "active_map": None,
            "chain_map_status": "invalid_dockq_partial_or_incomplete",
            "chain_map_match_vs_dockq": False,
            "coverage_native_chains": len(covered_native),
            "expected_native_chains": len(asym_to_auth),
        }

    cand: Dict[str, str] = {}
    used_global_pc: Set[str] = set()
    for e, na_list in native_entity_asyms.items():
        allowed_pc = set(pred_entity_cids.get(e, []))
        for na in na_list:
            pc = dq_cmap.get(asym_to_auth[na])
            if (pc is None) or (pc not in all_pred_cids) or (pc not in allowed_pc) or (pc in used_global_pc):
                return {
                    "primary_map_valid": False,
                    "active_map": None,
                    "chain_map_status": "invalid_dockq_cross_entity_or_nonbijective",
                    "chain_map_match_vs_dockq": False,
                    "coverage_native_chains": len(covered_native),
                    "expected_native_chains": len(asym_to_auth),
                }
            cand[na] = pc
            used_global_pc.add(pc)

    exact_match = (cand == contact_cmap)
    return {
        "primary_map_valid": True,
        "active_map": cand,
        "chain_map_status": ("complete_dockq_exact_match" if exact_match else "complete_dockq_copy_swap_vs_contact"),
        "chain_map_match_vs_dockq": exact_match,
        "coverage_native_chains": len(covered_native),
        "expected_native_chains": len(asym_to_auth),
    }


def verify_blind_lock_before_unblinding(
    work_dir: Path,
    public_summary_path: Path,
    *,
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_blind_lock_sha256: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Dict[str, torch.Tensor]]], Dict[str, Any]]:
    """STRICT PRE-UNBLINDING BARRIER (Codex #1 §65/§67): validates ALL dependencies, on-disk inputs,
    3 target locks, 32 packets × 2 sets × 4 prefixes, tensor shapes/SHAs, prefix identities, finiteness,
    AND exact runner recomputation of EVERY budget & index BEFORE reading any sealed reference!"""
    _reject_optimized_mode()
    lock_p = work_dir / "stage1_blind_lock.json"
    _require(lock_p.exists(), f"Missing top-level blind lock: {lock_p}")
    lock_bytes = lock_p.read_bytes()
    lock_sha = sha256_bytes(lock_bytes)
    if expected_blind_lock_sha256 is not None:
        _require(lock_sha == expected_blind_lock_sha256, f"Top-level blind lock SHA mismatch: {lock_sha} != {expected_blind_lock_sha256}")
    lock = json.loads(lock_bytes)

    pub_bytes = public_summary_path.read_bytes()
    pub_sha = sha256_bytes(pub_bytes)
    pub_full = json.loads(pub_bytes)
    _require("sealed_manifest_sha256" in pub_full and isinstance(pub_full["sealed_manifest_sha256"], str) and len(pub_full["sealed_manifest_sha256"]) == 64,
             "Public summary missing 64-hex `sealed_manifest_sha256` commitment!")
    pub = pub_full["targets"]

    if enforce_locked_shas:
        _require(pub_sha == EXPECTED_LOCKED_SHAS["public_summary_sha256"], f"Public summary SHA mismatch: {pub_sha}")
        _require(pub_full["sealed_manifest_sha256"] == EXPECTED_LOCKED_SHAS["sealed_manifest_sha256"],
                 f"Public summary sealed_manifest_sha256 mismatch: {pub_full['sealed_manifest_sha256']}")
        # Re-hash live dependency files on disk too!
        _require(sha256_file(C2B / "run_phase5_card2b_stage1.py") == EXPECTED_LOCKED_SHAS["runner_sha256"], "On-disk runner SHA mismatch!")
        _require(sha256_file(C2B / "sparse_dist_ops.py") == EXPECTED_LOCKED_SHAS["ops_sha256"], "On-disk sparse_dist_ops SHA mismatch!")
        _require(sha256_file(C2A / "local_em_ops.py") == EXPECTED_LOCKED_SHAS["local_em_ops_sha256"], "On-disk local_em_ops SHA mismatch!")
        for k in ("runner_sha256", "ops_sha256", "local_em_ops_sha256", "base_ckpt_sha256", "public_summary_sha256"):
            _require(lock.get(k) == EXPECTED_LOCKED_SHAS[k], f"Top-level lock `{k}` mismatch: {lock.get(k)} != {EXPECTED_LOCKED_SHAS[k]}")

    _require(list(lock.get("locked_targets_order", [])) == list(LOCKED_STAGE1_TARGETS), "locked_targets_order mismatch!")
    _require(lock.get("run_mid_window") is True and lock.get("max_eqcost_chunks") == 4 and not isinstance(lock.get("max_eqcost_chunks"), bool),
             "Invalid top-level run_mid_window/max_eqcost_chunks!")

    topos: Dict[str, Dict[str, Any]] = {}
    coords_all: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    audit: Dict[str, Any] = {
        "blind_lock_sha256": lock_sha,
        "public_summary_sha256": pub_sha,
        "committed_sealed_manifest_sha256": pub_full["sealed_manifest_sha256"],
        "targets": {},
    }

    for pdb in LOCKED_STAGE1_TARGETS:
        sub_p = work_dir / pdb / f"{pdb}_blind_lock.json"
        _require(sub_p.exists(), f"Missing per-target lock: {sub_p}")
        sub = json.loads(sub_p.read_text())
        top_t = lock["targets"][pdb]
        _require(sub == top_t, f"{pdb}: per-target lock diverges from top-level lock!")
        _require(sub.get("pdb") == pdb, f"{pdb}: lock pdb field mismatch!")
        _require(sub.get("target_seed_id") == TARGET_SEED_ID[pdb] and not isinstance(sub.get("target_seed_id"), bool), f"{pdb}: target_seed_id mismatch!")
        _require(sub.get("run_mid_window") is True and sub.get("max_eqcost_chunks") == 4 and not isinstance(sub.get("max_eqcost_chunks"), bool),
                 f"{pdb}: per-target run_mid_window/max_eqcost_chunks mismatch!")
        if enforce_locked_shas:
            for k in ("runner_sha256", "ops_sha256", "local_em_ops_sha256", "base_ckpt_sha256", "public_summary_sha256"):
                _require(sub.get(k) == EXPECTED_LOCKED_SHAS[k], f"{pdb}: per-target lock `{k}` mismatch!")

        # Verify ACTUAL on-disk blind packet file SHA & opaque IDs against public summary AND lock!
        bp_disk = blind_packets_dir / f"{pdb}_blind_packets.json"
        _require(bp_disk.exists(), f"{pdb}: missing on-disk blind packets {bp_disk}")
        bp_disk_sha = sha256_file(bp_disk)
        _require(bp_disk_sha == pub[pdb]["blind_packets_sha256"], f"{pdb}: on-disk blind packets SHA mismatch vs public summary!")
        _require(sub["blind_packets_sha256"] == bp_disk_sha, f"{pdb}: lock blind packet SHA mismatch vs on-disk file!")
        bp_disk_obj = json.loads(bp_disk.read_text())
        expected_oids = set(bp_disk_obj["packets"].keys())
        n_pkts_exp = int(pub[pdb]["n_opaque_packets"])
        _require(len(expected_oids) == n_pkts_exp, f"{pdb}: on-disk packet count {len(expected_oids)} != {n_pkts_exp}")

        topo_p = work_dir / pdb / f"{pdb}_topology.pt"
        _require(topo_p.exists() and sha256_file(topo_p) == sub["topology_sha256"], f"{pdb}: topology missing or SHA mismatch!")
        topo = torch.load(topo_p, map_location="cpu", weights_only=True)
        for req_k in ("atom_to_token_idx", "asym_id", "entity_id", "residue_index", "restype", "elec_weights", "is_prot_atom", "is_rna_atom", "atom_names", "chain_ids", "elements"):
            _require(req_k in topo, f"{pdb}: topology missing required key `{req_k}`!")
        n_atoms = int(sub["n_atoms"])
        _require(len(topo["atom_names"]) == n_atoms, f"{pdb}: topology n_atoms mismatch!")
        topos[pdb] = topo
        coords_all[pdb] = {}

        _require(set(sub["sets"].keys()) == {"u", "v"}, f"{pdb}: sets keys must be u, v!")
        t_aud = {"n_opaque_packets": n_pkts_exp, "on_disk_blind_packets_sha256": bp_disk_sha, "sets": {}}

        for st, s_off in (("u", 1), ("v", 2)):
            sd = sub["sets"][st]
            exp_seed = 202628000 + TARGET_SEED_ID[pdb] * 1000 + s_off * 100
            _require(sd.get("base_seed") == exp_seed and not isinstance(sd.get("base_seed"), bool), f"{pdb} {st}: base_seed {sd.get('base_seed')} != {exp_seed}")
            parity = sd.get("tfg_zero_max_step_parity_all_200")
            _require((not isinstance(parity, bool)) and isinstance(parity, (int, float)) and math.isfinite(float(parity)) and 0.0 <= float(parity) <= 1e-5,
                     f"{pdb} {st}: TFG_Zero parity invalid: {parity!r}")
            _require(set(sd["packets"].keys()) == expected_oids, f"{pdb} {st}: packet IDs mismatch vs on-disk blind packets!")

            pt_p = work_dir / pdb / f"{pdb}_{st}_coords.pt"
            _require(Path(sd["coords_pt"]).resolve() == pt_p.resolve(), f"{pdb} {st}: coords_pt path mismatch!")
            _require(pt_p.exists() and sha256_file(pt_p) == sd["coords_pt_sha256"], f"{pdb} {st}: coords.pt SHA mismatch!")
            pt = torch.load(pt_p, map_location="cpu", weights_only=True)

            # Verify exact shapes & exact chunk-0 prefix identity!
            for k5 in ("Base_U_raw", "Base_U_RelV2"):
                _require(k5 in pt and tuple(pt[k5].shape) == (5, n_atoms, 3), f"{pdb} {st} {k5} missing/bad shape!")
            for k20 in ("Base_U_EqCost_raw", "Base_U_EqCost_RelV2"):
                _require(k20 in pt and tuple(pt[k20].shape) == (20, n_atoms, 3), f"{pdb} {st} {k20} missing/bad shape!")
            _require(torch.equal(pt["Base_U_EqCost_raw"][:5], pt["Base_U_raw"]), f"{pdb} {st}: EqCost_raw[:5] != Base_U_raw!")
            _require(torch.equal(pt["Base_U_EqCost_RelV2"][:5], pt["Base_U_RelV2"]), f"{pdb} {st}: EqCost_RelV2[:5] != Base_U_RelV2!")

            # Recompute & verify Base_U + EqCost finiteness, scores, timings, and native_top1_idx!
            base5_fin_raw_t = [bool(torch.isfinite(pt["Base_U_raw"][i]).all().item()) for i in range(5)]
            base5_fin_rel_t = [bool(torch.isfinite(pt["Base_U_RelV2"][i]).all().item()) for i in range(5)]
            eq20_fin_rel_t = [bool(torch.isfinite(pt["Base_U_EqCost_RelV2"][i]).all().item()) for i in range(20)]
            base5_fin_rel = _check_bool_list(sd.get("base5_finite_rel"), 5, f"{pdb}.{st}.base5_finite_rel")
            eq20_fin_rel = _check_bool_list(sd.get("eqcost_finite_rel"), 20, f"{pdb}.{st}.eqcost_finite_rel")
            _require(base5_fin_rel == base5_fin_rel_t, f"{pdb} {st}: base5_finite_rel diverges from Base_U_RelV2 tensor!")
            _require(eq20_fin_rel == eq20_fin_rel_t, f"{pdb} {st}: eqcost_finite_rel diverges from Base_U_EqCost_RelV2 tensor!")
            _require(eq20_fin_rel[:5] == base5_fin_rel, f"{pdb} {st}: eqcost_finite_rel[:5] != base5_finite_rel!")

            base5_rscores = _check_opt_float_list(sd.get("base5_ranking_scores"), 5, f"{pdb}.{st}.base5_ranking_scores")
            eq20_rscores = _check_opt_float_list(sd.get("eqcost_ranking_scores"), 20, f"{pdb}.{st}.eqcost_ranking_scores")
            _require(eq20_rscores[:5] == base5_rscores, f"{pdb} {st}: eqcost_ranking_scores[:5] != base5_ranking_scores!")
            base5_t1 = _check_opt_int_in_range(sd["base5_native_top1_idx"], 5, f"{pdb}.{st}.base5_native_top1_idx") if "base5_native_top1_idx" in sd else (_require(False, f"{pdb} {st}: missing base5_native_top1_idx"))
            exp_base5_t1 = _recompute_native_top1(base5_rscores, base5_fin_raw_t)
            _require(base5_t1 == exp_base5_t1, f"{pdb} {st}: base5_native_top1_idx {base5_t1} != recomputed {exp_base5_t1}!")

            eq_cum_s = _check_opt_float_list(sd.get("eqcost_cum_marginal_s"), 4, f"{pdb}.{st}.eqcost_cum_marginal_s")
            _require(all(t is not None and t > 0.0 for t in eq_cum_s), f"{pdb} {st}: invalid eqcost_cum_marginal_s!")
            _require(all(eq_cum_s[i] <= eq_cum_s[i + 1] for i in range(3)), f"{pdb} {st}: non-monotone eqcost_cum_marginal_s!")

            n_nonfin_base = sum(not f for f in base5_fin_raw_t) + sum(not f for f in base5_fin_rel_t)
            n_nonfin_eq = int((~torch.isfinite(pt["Base_U_EqCost_raw"]).flatten(1).all(1)).sum().item()) + sum(not f for f in eq20_fin_rel_t)

            n_nonfin_total = 0
            n_keq_none = 0
            for oid in sorted(expected_oids):
                pm = sd["packets"][oid]
                for req_pk in ("fixedpool_base_huber", "eqcost_calibration", "eqcost_prefix_picks", "W_early", "W_mid", "Terminal_Opt"):
                    _require(req_pk in pm and isinstance(pm[req_pk], dict), f"{pdb} {st} {oid}: missing required key `{req_pk}`!")

                # 1. Recompute fixedpool_base_huber!
                fp = pm["fixedpool_base_huber"]
                _require("huber_rerank_idx" in fp and "huber_losses" in fp and "n_invalid" in fp, f"{pdb} {st} {oid}: incomplete fixedpool_base_huber!")
                fp_losses = _check_opt_float_list(fp["huber_losses"], 5, f"{pdb}.{st}.{oid}.fixedpool.huber_losses")
                fp_idx = _check_opt_int_in_range(fp["huber_rerank_idx"], 5, f"{pdb}.{st}.{oid}.fixedpool.huber_rerank_idx")
                exp_fp_idx, exp_fp_inv = _recompute_huber_rerank(fp_losses, base5_rscores, base5_fin_rel)
                _require(fp_idx == exp_fp_idx and fp["n_invalid"] == exp_fp_inv and not isinstance(fp["n_invalid"], bool),
                         f"{pdb} {st} {oid}: fixedpool pick ({fp_idx},{fp['n_invalid']}) != recomputed ({exp_fp_idx},{exp_fp_inv})!")

                # 2. Recompute ALL 4 eqcost_prefix_picks (k=1..4) AND eqcost_calibration!
                picks = pm["eqcost_prefix_picks"]
                _require(set(picks.keys()) == {"1", "2", "3", "4"}, f"{pdb} {st} {oid}: eqcost_prefix_picks keys != 1..4!")
                cum_with_rr: List[float] = []
                for k_int in (1, 2, 3, 4):
                    pk = picks[str(k_int)]
                    n_k = 5 * k_int
                    _require(pk.get("n_samples") == n_k and not isinstance(pk.get("n_samples"), bool), f"{pdb} {st} {oid} k={k_int}: bad n_samples!")
                    _require("huber_rerank_idx" in pk and "huber_losses" in pk and "n_invalid" in pk and "cum_marginal_s" in pk,
                             f"{pdb} {st} {oid} k={k_int}: missing prefix pick fields!")
                    pk_s = pk["cum_marginal_s"]
                    _require((not isinstance(pk_s, bool)) and isinstance(pk_s, (int, float)) and math.isfinite(float(pk_s)) and float(pk_s) > 0.0,
                             f"{pdb} {st} {oid} k={k_int}: invalid cum_marginal_s!")
                    cum_with_rr.append(float(pk_s))
                    pk_losses = _check_opt_float_list(pk["huber_losses"], n_k, f"{pdb}.{st}.{oid}.k{k_int}.huber_losses")
                    pk_idx = _check_opt_int_in_range(pk["huber_rerank_idx"], n_k, f"{pdb}.{st}.{oid}.k{k_int}.huber_rerank_idx")
                    exp_pk_idx, exp_pk_inv = _recompute_huber_rerank(pk_losses, eq20_rscores[:n_k], eq20_fin_rel[:n_k])
                    _require(pk_idx == exp_pk_idx and pk["n_invalid"] == exp_pk_inv and not isinstance(pk["n_invalid"], bool),
                             f"{pdb} {st} {oid} k={k_int}: prefix pick ({pk_idx},{pk['n_invalid']}) != recomputed ({exp_pk_idx},{exp_pk_inv})!")

                we_marg_s = pm["W_early"].get("marginal_s")
                _require((not isinstance(we_marg_s, bool)) and isinstance(we_marg_s, (int, float)) and math.isfinite(float(we_marg_s)) and float(we_marg_s) > 0.0,
                         f"{pdb} {st} {oid}: invalid W_early.marginal_s!")
                exp_eq_cal = select_non_overspending_eqcost_k(cum_with_rr, float(we_marg_s))
                got_eq_cal = pm["eqcost_calibration"]
                for cal_k, exp_v in exp_eq_cal.items():
                    _require(cal_k in got_eq_cal, f"{pdb} {st} {oid}: eqcost_calibration missing `{cal_k}`!")
                    got_v = got_eq_cal[cal_k]
                    if isinstance(exp_v, bool):
                        _require(isinstance(got_v, bool) and got_v == exp_v, f"{pdb} {st} {oid}: eqcost_calibration.{cal_k} {got_v!r} != {exp_v!r}!")
                    elif exp_v is None:
                        _require(got_v is None, f"{pdb} {st} {oid}: eqcost_calibration.{cal_k} {got_v!r} != None!")
                    elif isinstance(exp_v, int):
                        _require((not isinstance(got_v, bool)) and isinstance(got_v, int) and got_v == exp_v,
                                 f"{pdb} {st} {oid}: eqcost_calibration.{cal_k} {got_v!r} != {exp_v!r}!")
                    else:
                        _require((not isinstance(got_v, bool)) and isinstance(got_v, (int, float)) and math.isclose(float(got_v), float(exp_v), rel_tol=1e-12, abs_tol=1e-12),
                                 f"{pdb} {st} {oid}: eqcost_calibration.{cal_k} {got_v!r} != {exp_v!r}!")
                if exp_eq_cal["k_eq_chunks"] is None:
                    n_keq_none += 1

                # 3. Verify all 5 mode tensors + recompute native_top1_idx & huber_rerank_idx for W_early, W_mid, Terminal_Opt!
                for suf in ("W_early_raw", "W_early_RelV2", "W_mid_raw", "W_mid_RelV2", "Terminal_Opt_RelV2"):
                    tk = f"{oid}__{suf}"
                    _require(tk in pt and tuple(pt[tk].shape) == (5, n_atoms, 3), f"{pdb} {st} missing/bad tensor {tk}")
                    n_nonfin_total += int((~torch.isfinite(pt[tk]).flatten(1).all(1)).sum().item())

                for m_k, raw_suf, rel_suf in (
                    ("W_early", "W_early_raw", "W_early_RelV2"),
                    ("W_mid", "W_mid_raw", "W_mid_RelV2"),
                    ("Terminal_Opt", None, "Terminal_Opt_RelV2"),
                ):
                    md = pm[m_k]
                    for req_mk in ("finite_rel", "ranking_scores", "native_top1_idx", "huber_rerank_idx", "huber_losses_rel"):
                        _require(req_mk in md, f"{pdb} {st} {oid} {m_k}: missing `{req_mk}`!")
                    m_fin_rel = _check_bool_list(md["finite_rel"], 5, f"{pdb}.{st}.{oid}.{m_k}.finite_rel")
                    t_rel_fin = [bool(torch.isfinite(pt[f"{oid}__{rel_suf}"][i]).all().item()) for i in range(5)]
                    _require(m_fin_rel == t_rel_fin, f"{pdb} {st} {oid} {m_k}: finite_rel diverges from coord tensor!")
                    m_fin_raw = None
                    if raw_suf is not None:
                        _require("finite_raw" in md, f"{pdb} {st} {oid} {m_k}: missing `finite_raw`!")
                        m_fin_raw = _check_bool_list(md["finite_raw"], 5, f"{pdb}.{st}.{oid}.{m_k}.finite_raw")
                        t_raw_fin = [bool(torch.isfinite(pt[f"{oid}__{raw_suf}"][i]).all().item()) for i in range(5)]
                        _require(m_fin_raw == t_raw_fin, f"{pdb} {st} {oid} {m_k}: finite_raw diverges from raw coord tensor!")

                    m_rscores = _check_opt_float_list(md["ranking_scores"], 5, f"{pdb}.{st}.{oid}.{m_k}.ranking_scores")
                    m_hlosses = _check_opt_float_list(md["huber_losses_rel"], 5, f"{pdb}.{st}.{oid}.{m_k}.huber_losses_rel")
                    m_nat_i = _check_opt_int_in_range(md["native_top1_idx"], 5, f"{pdb}.{st}.{oid}.{m_k}.native_top1_idx")
                    m_hub_i = _check_opt_int_in_range(md["huber_rerank_idx"], 5, f"{pdb}.{st}.{oid}.{m_k}.huber_rerank_idx")
                    exp_nat_i = _recompute_native_top1(m_rscores, m_fin_raw)
                    exp_hub_i, exp_hub_inv = _recompute_huber_rerank(m_hlosses, m_rscores, m_fin_rel)
                    _require(m_nat_i == exp_nat_i, f"{pdb} {st} {oid} {m_k}: native_top1_idx {m_nat_i} != recomputed {exp_nat_i}!")
                    _require(m_hub_i == exp_hub_i, f"{pdb} {st} {oid} {m_k}: huber_rerank_idx {m_hub_i} != recomputed {exp_hub_i}!")
                    if "huber_invalid" in md:
                        _require((not isinstance(md["huber_invalid"], bool)) and md["huber_invalid"] == exp_hub_inv,
                                 f"{pdb} {st} {oid} {m_k}: huber_invalid {md['huber_invalid']} != {exp_hub_inv}!")

            coords_all[pdb][st] = pt
            t_aud["sets"][st] = {
                "coords_pt_sha256": sd["coords_pt_sha256"],
                "tfg_zero_max_step_parity_all_200": float(parity),
                "prefix_raw_and_rel_exact_equal": True,
                "runner_budgets_and_indices_reverified": True,
                "n_packets_verified": len(expected_oids),
                "n_packets_keq_none": n_keq_none,
                "n_nonfinite_base_samples": n_nonfin_base,
                "n_nonfinite_eqcost_samples": n_nonfin_eq,
                "n_nonfinite_packet_samples": n_nonfin_total,
            }
        audit["targets"][pdb] = t_aud

    return lock, pub_full, topos, coords_all, audit


def _summarize_endpoint_hierarchy(
    targets: Sequence[str],
    cell_values: Dict[Tuple[str, str, str], Optional[Any]],
    *,
    is_fraction: bool,
) -> Dict[str, Any]:
    """Identical hierarchical completeness & observed-subset accounting for BOTH Fnat (Fraction) and DockQ (float)."""
    missing_cells: List[str] = []
    n_valid_cells = 0
    complete_target_vals: List[Any] = []
    hier_target_vals: List[Any] = []

    for pdb in targets:
        set_complete: List[Any] = []
        set_obs: List[Any] = []
        for st in ("u", "v"):
            p1 = cell_values[(pdb, st, "P1")]
            p2 = cell_values[(pdb, st, "P2")]
            if p1 is None:
                missing_cells.append(f"{pdb}:{st}:P1")
            else:
                n_valid_cells += 1
            if p2 is None:
                missing_cells.append(f"{pdb}:{st}:P2")
            else:
                n_valid_cells += 1
            if p1 is not None and p2 is not None:
                m_st = (p1 + p2) / Fraction(2, 1) if is_fraction else 0.5 * (p1 + p2)
                set_complete.append(m_st)
                set_obs.append(m_st)
            elif p1 is not None or p2 is not None:
                v_only = p1 if p1 is not None else p2
                set_obs.append(v_only)
        if len(set_complete) == 2:
            m_t = (set_complete[0] + set_complete[1]) / Fraction(2, 1) if is_fraction else 0.5 * (set_complete[0] + set_complete[1])
            complete_target_vals.append(m_t)
        if set_obs:
            m_h = (sum(set_obs, Fraction(0, 1)) / Fraction(len(set_obs), 1)) if is_fraction else float(np.mean(set_obs))
            hier_target_vals.append(m_h)

    n_exp = len(targets)
    all_complete = (len(complete_target_vals) == n_exp)
    if is_fraction:
        comp_macro = (sum(complete_target_vals, Fraction(0, 1)) / Fraction(n_exp, 1)) if all_complete else None
        comp_sub_macro = (sum(complete_target_vals, Fraction(0, 1)) / Fraction(len(complete_target_vals), 1)) if complete_target_vals else None
        hier_obs_macro = (sum(hier_target_vals, Fraction(0, 1)) / Fraction(len(hier_target_vals), 1)) if hier_target_vals else None
        return {
            "n_complete_targets": len(complete_target_vals),
            "n_observed_targets": len(hier_target_vals),
            "n_expected_targets": n_exp,
            "n_valid_cells": n_valid_cells,
            "n_expected_cells": n_exp * 4,
            "missing_cells": missing_cells,
            "complete_macro": _frac_to_float(comp_macro),
            "complete_macro_exact": _frac_to_str(comp_macro),
            "complete_targets_subset_macro": _frac_to_float(comp_sub_macro),
            "complete_targets_subset_macro_exact": _frac_to_str(comp_sub_macro),
            "hierarchical_observed_macro": _frac_to_float(hier_obs_macro),
            "hierarchical_observed_macro_exact": _frac_to_str(hier_obs_macro),
        }
    else:
        comp_macro = float(np.mean(complete_target_vals)) if all_complete else None
        comp_sub_macro = float(np.mean(complete_target_vals)) if complete_target_vals else None
        hier_obs_macro = float(np.mean(hier_target_vals)) if hier_target_vals else None
        return {
            "n_complete_targets": len(complete_target_vals),
            "n_observed_targets": len(hier_target_vals),
            "n_expected_targets": n_exp,
            "n_valid_cells": n_valid_cells,
            "n_expected_cells": n_exp * 4,
            "missing_cells": missing_cells,
            "complete_macro": comp_macro,
            "complete_targets_subset_macro": comp_sub_macro,
            "hierarchical_observed_macro": hier_obs_macro,
        }


def build_stage1_summary(targets_out: Dict[str, Any]) -> Dict[str, Any]:
    """Build complete pre-locked Stage-1 summary with EXACT Fraction sign logic, unified Fnat & DockQ
    denominators, strict 2x2 risk-set verification, v1+v2 dual-set ledgers, and full 5-contrast Dev Gate."""
    by_target: Dict[str, Any] = {}
    targets = list(LOCKED_STAGE1_TARGETS)

    def _get_blk(pkt_dict: Dict[str, Any], arm: str, mode: Optional[str], sel: str) -> Optional[Dict[str, Any]]:
        if arm not in pkt_dict:
            return None
        ar = pkt_dict[arm]
        blk = ar.get(sel) if mode is None else (ar.get("modes", {}).get(mode, {}).get(sel))
        return blk if isinstance(blk, dict) else None

    def _get_unres(pkt_dict: Dict[str, Any], arm: str, mode: Optional[str], sel: str, mask_key: str) -> Optional[Dict[str, Any]]:
        blk = _get_blk(pkt_dict, arm, mode, sel)
        return blk.get(mask_key) if blk else None

    def _get_q(pkt_dict: Dict[str, Any], arm: str, mode: Optional[str], sel: str) -> Optional[float]:
        blk = _get_blk(pkt_dict, arm, mode, sel)
        return blk.get("dockq") if blk else None

    def _get_pass(pkt_dict: Dict[str, Any], arm: str, mode: Optional[str], sel: str, key: str) -> Optional[bool]:
        blk = _get_blk(pkt_dict, arm, mode, sel)
        return blk.get(key) if blk else None

    CONTRASTS = [
        ("W_early_Clean_vs_Base_U", "Clean", "W_early", "fixed_top1", "Clean", None, "Base_U_fixedTop1"),
        ("W_early_Clean_vs_PermNull", "Clean", "W_early", "fixed_top1", "PermNull", "W_early", "fixed_top1"),
        ("W_early_Clean_vs_Terminal_Opt", "Clean", "W_early", "fixed_top1", "Clean", "Terminal_Opt", "fixed_top1"),
        ("W_early_Clean_Huber_vs_Rerank_FixedPool", "Clean", "W_early", "huber_rerank_top1", "Clean", None, "Rerank_FixedPool"),
        ("W_early_Clean_Huber_vs_Rerank_EqualCost", "Clean", "W_early", "huber_rerank_top1", "Clean", None, "Rerank_EqualCost"),
        ("W_early_Clean_Huber_vs_Rerank_OverspendSens", "Clean", "W_early", "huber_rerank_top1", "Clean", None, "Rerank_OverspendSens"),
        ("W_early_Clean_NativeTop1_vs_Base_U", "Clean", "W_early", "native_top1", "Clean", None, "Base_U_fixedTop1"),
        ("W_mid_Clean_vs_Base_U", "Clean", "W_mid", "fixed_top1", "Clean", None, "Base_U_fixedTop1"),
        ("W_mid_Clean_vs_W_early_Clean", "Clean", "W_mid", "fixed_top1", "Clean", "W_early", "fixed_top1"),
        ("W_early_Clean_vs_Drop1", "Clean", "W_early", "fixed_top1", "Drop1", "W_early", "fixed_top1"),
        ("W_early_Contam20_vs_Drop1", "Contam20", "W_early", "fixed_top1", "Drop1", "W_early", "fixed_top1"),
        ("W_early_Contam20_vs_Base_U", "Contam20", "W_early", "fixed_top1", "Contam20", None, "Base_U_fixedTop1"),
        ("W_early_Contam20_vs_PermNull", "Contam20", "W_early", "fixed_top1", "PermNull", "W_early", "fixed_top1"),
    ]

    # Collect per-(pdb, st, pid) exact Fractions & float DockQ deltas for uniform hierarchical macro summaries
    fnat_cells_by_contrast: Dict[str, Dict[Tuple[str, str, str], Optional[Fraction]]] = {c[0]: {} for c in CONTRASTS}
    dockq_cells_by_contrast: Dict[str, Dict[Tuple[str, str, str], Optional[float]]] = {c[0]: {} for c in CONTRASTS}

    for pdb in targets:
        td = targets_out[pdb]
        p_iface = td["primary_iface"]

        # Verify P1 and P2 share identical Base_U_fixedTop1 within each set (Codex #2 §65 Item 1)!
        shared_base_ok: Dict[str, bool] = {}
        for st in ("u", "v"):
            b1 = _get_blk(td["sets"][st]["packets"]["P1"], "Clean", None, "Base_U_fixedTop1") or {}
            b2 = _get_blk(td["sets"][st]["packets"]["P2"], "Clean", None, "Base_U_fixedTop1") or {}
            shared_base_ok[st] = (
                b1.get("idx") == b2.get("idx")
                and b1.get("dockq") == b2.get("dockq")
                and b1.get("joint_pass_v1") == b2.get("joint_pass_v1")
                and b1.get("joint_pass_v2") == b2.get("joint_pass_v2")
            )

        c_out: Dict[str, Any] = {}
        for cname, aA, mA, sA, aB, mB, sB in CONTRASTS:
            st_res: Dict[str, Any] = {}
            for st in ("u", "v"):
                p1 = td["sets"][st]["packets"]["P1"]
                p2 = td["sets"][st]["packets"]["P2"]
                pm2_agg = aggregate_p1_p2_paired_delta(
                    _get_unres(p1, aA, mA, sA, "unres_common_pm2"), _get_unres(p1, aB, mB, sB, "unres_common_pm2"),
                    _get_unres(p2, aA, mA, sA, "unres_common_pm2"), _get_unres(p2, aB, mB, sB, "unres_common_pm2"),
                    primary_iface=p_iface,
                )
                st_res[st] = {
                    "common_pm2": pm2_agg,
                    "common_pm4": aggregate_p1_p2_paired_delta(
                        _get_unres(p1, aA, mA, sA, "unres_common_pm4"), _get_unres(p1, aB, mB, sB, "unres_common_pm4"),
                        _get_unres(p2, aA, mA, sA, "unres_common_pm4"), _get_unres(p2, aB, mB, sB, "unres_common_pm4"),
                        primary_iface=p_iface,
                    ),
                    "spatial_8A": aggregate_p1_p2_paired_delta(
                        _get_unres(p1, aA, mA, sA, "unres_spatial_8A"), _get_unres(p1, aB, mB, sB, "unres_spatial_8A"),
                        _get_unres(p2, aA, mA, sA, "unres_spatial_8A"), _get_unres(p2, aB, mB, sB, "unres_spatial_8A"),
                        primary_iface=p_iface,
                    ),
                    "clean_only_pm2_posthoc_diag": aggregate_p1_p2_paired_delta(
                        _get_unres(p1, aA, mA, sA, "unres_clean_only_pm2"), _get_unres(p1, aB, mB, sB, "unres_clean_only_pm2"),
                        _get_unres(p2, aA, mA, sA, "unres_clean_only_pm2"), _get_unres(p2, aB, mB, sB, "unres_clean_only_pm2"),
                        primary_iface=p_iface,
                    ),
                }
                fnat_cells_by_contrast[cname][(pdb, st, "P1")] = _parse_frac(pm2_agg["P1"]["d_pooled_exact"])
                fnat_cells_by_contrast[cname][(pdb, st, "P2")] = _parse_frac(pm2_agg["P2"]["d_pooled_exact"])

                q1a, q1b = _get_q(p1, aA, mA, sA), _get_q(p1, aB, mB, sB)
                q2a, q2b = _get_q(p2, aA, mA, sA), _get_q(p2, aB, mB, sB)
                dq1 = (q1a - q1b) if (q1a is not None and q1b is not None) else None
                dq2 = (q2a - q2b) if (q2a is not None and q2b is not None) else None
                dockq_cells_by_contrast[cname][(pdb, st, "P1")] = dq1
                dockq_cells_by_contrast[cname][(pdb, st, "P2")] = dq2
                dq_obs = [v for v in (dq1, dq2) if v is not None]
                st_res[st]["d_dockq_P1"] = dq1
                st_res[st]["d_dockq_P2"] = dq2
                st_res[st]["d_dockq_complete"] = 0.5 * (dq1 + dq2) if (dq1 is not None and dq2 is not None) else None
                st_res[st]["d_dockq_observed_subset"] = float(np.mean(dq_obs)) if dq_obs else None
                st_res[st]["d_dockq_n_valid_packets"] = len(dq_obs)

            u_pf = _parse_frac(st_res["u"]["common_pm2"]["complete_mean_d_pooled_exact"])
            v_pf = _parse_frac(st_res["v"]["common_pm2"]["complete_mean_d_pooled_exact"])
            uv_pf = (u_pf + v_pf) / Fraction(2, 1) if (u_pf is not None and v_pf is not None) else None
            u_pm4, v_pm4 = _parse_frac(st_res["u"]["common_pm4"]["complete_mean_d_pooled_exact"]), _parse_frac(st_res["v"]["common_pm4"]["complete_mean_d_pooled_exact"])
            u_sp8, v_sp8 = _parse_frac(st_res["u"]["spatial_8A"]["complete_mean_d_pooled_exact"]), _parse_frac(st_res["v"]["spatial_8A"]["complete_mean_d_pooled_exact"])
            u_pr, v_pr = _parse_frac(st_res["u"]["common_pm2"]["complete_mean_d_primary_iface_exact"]), _parse_frac(st_res["v"]["common_pm2"]["complete_mean_d_primary_iface_exact"])
            u_dq, v_dq = st_res["u"]["d_dockq_complete"], st_res["v"]["d_dockq_complete"]
            uv_dq_obs = [x for x in (st_res["u"]["d_dockq_observed_subset"], st_res["v"]["d_dockq_observed_subset"]) if x is not None]
            uv_fn_obs = [x for x in (_parse_frac(st_res["u"]["common_pm2"]["observed_subset_mean_d_pooled_exact"]),
                                     _parse_frac(st_res["v"]["common_pm2"]["observed_subset_mean_d_pooled_exact"])) if x is not None]
            st_res["uv_complete_mean_d_pooled"] = _frac_to_float(uv_pf)
            st_res["uv_complete_mean_d_pooled_exact"] = _frac_to_str(uv_pf)
            st_res["uv_hierarchical_observed_d_pooled"] = _frac_to_float(sum(uv_fn_obs, Fraction(0, 1)) / Fraction(len(uv_fn_obs), 1)) if uv_fn_obs else None
            st_res["uv_complete_mean_d_common_pm4"] = _frac_to_float((u_pm4 + v_pm4) / Fraction(2, 1)) if (u_pm4 is not None and v_pm4 is not None) else None
            st_res["uv_complete_mean_d_spatial_8A"] = _frac_to_float((u_sp8 + v_sp8) / Fraction(2, 1)) if (u_sp8 is not None and v_sp8 is not None) else None
            st_res["uv_complete_mean_d_primary_iface"] = _frac_to_float((u_pr + v_pr) / Fraction(2, 1)) if (u_pr is not None and v_pr is not None) else None
            st_res["uv_complete_mean_d_dockq"] = 0.5 * (u_dq + v_dq) if (u_dq is not None and v_dq is not None) else None
            st_res["uv_hierarchical_observed_d_dockq"] = float(np.mean(uv_dq_obs)) if uv_dq_obs else None
            # EXACT Fraction > 0 check (ZERO IEEE-754 ~1e-19 drift)!
            st_res["uv_both_strict_pos"] = bool(u_pf is not None and v_pf is not None and (u_pf > 0) and (v_pf > 0))
            c_out[cname] = st_res

        # Strict target-level P1 ∧ P2 dual-set v1 & v2 pass ledgers vs Base_U_RelV2
        v1_gates: Dict[str, Any] = {}
        v2_gates: Dict[str, Any] = {}
        pu1, pu2 = td["sets"]["u"]["packets"]["P1"], td["sets"]["u"]["packets"]["P2"]
        pv1, pv2 = td["sets"]["v"]["packets"]["P1"], td["sets"]["v"]["packets"]["P2"]
        base_mismatch = not (shared_base_ok["u"] and shared_base_ok["v"])
        for gname, arm, mode, sel in [
            ("W_early_Clean_fixedTop1", "Clean", "W_early", "fixed_top1"),
            ("W_early_Clean_huberTop1", "Clean", "W_early", "huber_rerank_top1"),
            ("W_early_Clean_nativeTop1", "Clean", "W_early", "native_top1"),
            ("W_mid_Clean_fixedTop1", "Clean", "W_mid", "fixed_top1"),
            ("Terminal_Opt_Clean_fixedTop1", "Clean", "Terminal_Opt", "fixed_top1"),
            ("Rerank_FixedPool_Clean", "Clean", None, "Rerank_FixedPool"),
            ("Rerank_EqualCost_Clean", "Clean", None, "Rerank_EqualCost"),
            ("W_early_Drop1_fixedTop1", "Drop1", "W_early", "fixed_top1"),
            ("W_early_Contam20_fixedTop1", "Contam20", "W_early", "fixed_top1"),
            ("W_early_PermNull_fixedTop1", "PermNull", "W_early", "fixed_top1"),
        ]:
            v1_gates[gname] = evaluate_target_dual_v2_gate(
                _get_pass(pu1, "Clean", None, "Base_U_fixedTop1", "joint_pass_v1"),
                _get_pass(pv1, "Clean", None, "Base_U_fixedTop1", "joint_pass_v1"),
                _get_pass(pu1, arm, mode, sel, "joint_pass_v1"),
                _get_pass(pv1, arm, mode, sel, "joint_pass_v1"),
                _get_pass(pu2, arm, mode, sel, "joint_pass_v1"),
                _get_pass(pv2, arm, mode, sel, "joint_pass_v1"),
                missing=base_mismatch,
            )
            v2_gates[gname] = evaluate_target_dual_v2_gate(
                _get_pass(pu1, "Clean", None, "Base_U_fixedTop1", "joint_pass_v2"),
                _get_pass(pv1, "Clean", None, "Base_U_fixedTop1", "joint_pass_v2"),
                _get_pass(pu1, arm, mode, sel, "joint_pass_v2"),
                _get_pass(pv1, arm, mode, sel, "joint_pass_v2"),
                _get_pass(pu2, arm, mode, sel, "joint_pass_v2"),
                _get_pass(pv2, arm, mode, sel, "joint_pass_v2"),
                missing=base_mismatch,
            )

        # 2x2 extra-2D-proxy interaction table: checks ALL 4 (set, packet) slots AND enforces EXACT same 4-cell risk_set_member_digest16!
        slot_flags = [
            (("RNA_BP_Only" in td["sets"][st]["packets"][pid]) and ("Clean_Plus_RNA_BP" in td["sets"][st]["packets"][pid]))
            for st in ("u", "v") for pid in ("P1", "P2")
        ]
        if not any(slot_flags):
            inter_2x2: Dict[str, Any] = {"status": "not_applicable", "applicable": False}
        elif not all(slot_flags):
            inter_2x2 = {"status": "incomplete_2x2_arm_presence", "applicable": True, "slot_flags": slot_flags}
        else:
            inter_2x2 = {"status": "ok", "applicable": True, "sets": {}}
            for st in ("u", "v"):
                p1, p2 = td["sets"][st]["packets"]["P1"], td["sets"][st]["packets"]["P2"]
                pkt_inters: Dict[str, Dict[str, Any]] = {}
                for pid, p_obj in (("P1", p1), ("P2", p2)):
                    cells_p: Dict[str, Any] = {}
                    digests_p: List[Optional[str]] = []
                    fracs_p: Dict[str, Optional[Fraction]] = {}
                    for cell_name, arm_k, mode_k, sel_k in [
                        ("None_Base", "Clean", None, "Base_U_fixedTop1"),
                        ("Crosslink_Clean", "Clean", "W_early", "fixed_top1"),
                        ("RNA_BP_Proxy", "RNA_BP_Only", "W_early", "fixed_top1"),
                        ("Both", "Clean_Plus_RNA_BP", "W_early", "fixed_top1"),
                    ]:
                        u_rec = _get_unres(p_obj, arm_k, mode_k, sel_k, "unres_union_2x2_pm2")
                        f_val = _exact_pooled_fraction(u_rec) if isinstance(u_rec, dict) else None
                        dig = u_rec.get("risk_set_member_digest16") if isinstance(u_rec, dict) else None
                        digests_p.append(dig)
                        fracs_p[cell_name] = f_val
                        cells_p[cell_name] = {
                            "pooled": _frac_to_float(f_val),
                            "pooled_exact": _frac_to_str(f_val),
                            "risk_digest": dig,
                        }
                    if any(d is None for d in digests_p) or any(v is None for v in fracs_p.values()):
                        p_stat = "missing_cell"
                        p_int_f = None
                    elif len(set(digests_p)) != 1:
                        p_stat = "risk_set_mismatch"
                        p_int_f = None
                    else:
                        p_stat = "ok"
                        p_int_f = (fracs_p["Both"] - fracs_p["Crosslink_Clean"]) - (fracs_p["RNA_BP_Proxy"] - fracs_p["None_Base"])
                    pkt_inters[pid] = {
                        "status": p_stat,
                        "same_risk_set_all_4_cells": (p_stat == "ok"),
                        "common_risk_digest": digests_p[0] if (p_stat == "ok") else None,
                        "cells": cells_p,
                        "interaction_term": _frac_to_float(p_int_f),
                        "interaction_term_exact": _frac_to_str(p_int_f),
                    }
                f_p1 = _parse_frac(pkt_inters["P1"]["interaction_term_exact"])
                f_p2 = _parse_frac(pkt_inters["P2"]["interaction_term_exact"])
                both_p_ok = (pkt_inters["P1"]["status"] == "ok" and pkt_inters["P2"]["status"] == "ok" and f_p1 is not None and f_p2 is not None)
                set_int_f = (f_p1 + f_p2) / Fraction(2, 1) if both_p_ok else None
                set_stat = "ok" if both_p_ok else f"P1:{pkt_inters['P1']['status']}|P2:{pkt_inters['P2']['status']}"
                if not both_p_ok:
                    inter_2x2["status"] = "incomplete_or_mismatch"
                inter_2x2["sets"][st] = {
                    "status": set_stat,
                    "packets": pkt_inters,
                    "interaction_term": _frac_to_float(set_int_f),
                    "interaction_term_exact": _frac_to_str(set_int_f),
                }

        by_target[pdb] = {
            "shared_base_P1_P2_verified": shared_base_ok,
            "contrasts": c_out,
            "v1_gates_vs_Base_U": v1_gates,
            "v2_gates_vs_Base_U": v2_gates,
            "extra_2x2_rna_proxy": inter_2x2,
        }

    # Macro target-equal summary with IDENTICAL hierarchical completeness/observed accounting for Fnat & DockQ!
    macro: Dict[str, Any] = {}
    for cname, *_ in CONTRASTS:
        f_sum = _summarize_endpoint_hierarchy(targets, fnat_cells_by_contrast[cname], is_fraction=True)
        q_sum = _summarize_endpoint_hierarchy(targets, dockq_cells_by_contrast[cname], is_fraction=False)
        macro[cname] = {
            "fnat_unrestrained": f_sum,
            "dockq": q_sum,
            "n_targets_uv_both_strict_pos": sum(by_target[p]["contrasts"][cname]["uv_both_strict_pos"] for p in targets),
            # Back-compat explicit flat aliases strictly tied to Fnat (never conflated with DockQ!)
            "n_complete_targets_fnat": f_sum["n_complete_targets"],
            "n_complete_targets_dockq": q_sum["n_complete_targets"],
            "complete_macro_d_pooled": f_sum["complete_macro"],
            "complete_macro_d_pooled_exact": f_sum["complete_macro_exact"],
            "complete_macro_d_dockq": q_sum["complete_macro"],
        }

    # Pre-Locked Stage-1 Dev Gate (Codex #1 §61/§63/§67 + Codex #2 §65):
    # (1) ALL FIVE primary contrasts (`Base_U`, `PermNull`, `Terminal_Opt`, `Rerank_FixedPool`, `Rerank_EqualCost`)
    #     must be 3/3 complete on BOTH `Fnat_unrestrained` and `DockQ`!
    # (2) >=2/3 targets have BOTH u & v strictly > 0 (EXACT Fraction > 0) vs BOTH Base_U and PermNull on same targets!
    # (3) EXACT macro Fraction > 0 vs BOTH Rerank_EqualCost (Huber vs Huber) and Terminal_Opt!
    # (4) Primary arm `W_early_Clean_fixedTop1` target-level P1 ∧ P2 v2 pass: added >= 1 AND lost == 0 AND missing == 0!
    #     (Auxiliary arm v2 missing counts reported explicitly alongside without altering locked primary v2 scope!)
    both_base_and_perm_pos = [
        p for p in targets
        if by_target[p]["contrasts"]["W_early_Clean_vs_Base_U"]["uv_both_strict_pos"]
        and by_target[p]["contrasts"]["W_early_Clean_vs_PermNull"]["uv_both_strict_pos"]
    ]
    v2_primary_cells = [by_target[p]["v2_gates_vs_Base_U"]["W_early_Clean_fixedTop1"]["cell"] for p in targets]
    v2_added = sum(c == "added" for c in v2_primary_cells)
    v2_lost = sum(c == "lost" for c in v2_primary_cells)
    v2_missing = sum(c == "missing" for c in v2_primary_cells)

    aux_v2_missing_counts = {
        gname: sum(by_target[p]["v2_gates_vs_Base_U"][gname]["cell"] == "missing" for p in targets)
        for gname in by_target[targets[0]]["v2_gates_vs_Base_U"].keys()
    }
    v1_primary_cells = [by_target[p]["v1_gates_vs_Base_U"]["W_early_Clean_fixedTop1"]["cell"] for p in targets]

    m_eq_f = _parse_frac(macro["W_early_Clean_Huber_vs_Rerank_EqualCost"]["complete_macro_d_pooled_exact"])
    m_tm_f = _parse_frac(macro["W_early_Clean_vs_Terminal_Opt"]["complete_macro_d_pooled_exact"])

    all5_fnat_complete = all(macro[c]["n_complete_targets_fnat"] == len(targets) for c in PRIMARY_5_CONTRASTS)
    all5_dockq_complete = all(macro[c]["n_complete_targets_dockq"] == len(targets) for c in PRIMARY_5_CONTRASTS)
    all3_complete = bool(all5_fnat_complete and all5_dockq_complete and (v2_missing == 0))

    gate_pass = bool(
        all3_complete
        and len(both_base_and_perm_pos) >= 2
        and (m_eq_f is not None and m_eq_f > 0)
        and (m_tm_f is not None and m_tm_f > 0)
        and (v2_added >= 1 and v2_lost == 0)
    )

    return {
        "by_target": by_target,
        "macro": macro,
        "stage1_dev_gate": {
            "gate_scope_note": (
                "Requires 3/3 completeness across ALL 5 primary contrasts (Base_U, PermNull, Terminal_Opt, "
                "Rerank_FixedPool, Rerank_EqualCost) on BOTH Fnat_unrestrained and DockQ, plus primary "
                "W_early_Clean_fixedTop1 P1^P2 v2 gate missing==0; strict >0 signs evaluated in exact Fraction."
            ),
            "primary_5_contrasts_checked": list(PRIMARY_5_CONTRASTS),
            "all_5_primary_contrasts_complete_fnat": all5_fnat_complete,
            "all_5_primary_contrasts_complete_dockq": all5_dockq_complete,
            "all_3_targets_complete": all3_complete,
            "targets_uv_pos_vs_base_and_permnull": both_base_and_perm_pos,
            "macro_d_pooled_vs_eqcost_complete": _frac_to_float(m_eq_f),
            "macro_d_pooled_vs_eqcost_complete_exact": _frac_to_str(m_eq_f),
            "macro_d_pooled_vs_terminal_complete": _frac_to_float(m_tm_f),
            "macro_d_pooled_vs_terminal_complete_exact": _frac_to_str(m_tm_f),
            "primary_v2_gate_arm": "W_early_Clean_fixedTop1",
            "v2_added": v2_added,
            "v2_lost": v2_lost,
            "v2_missing": v2_missing,
            "v1_primary_added": sum(c == "added" for c in v1_primary_cells),
            "v1_primary_lost": sum(c == "lost" for c in v1_primary_cells),
            "v1_primary_missing": sum(c == "missing" for c in v1_primary_cells),
            "auxiliary_v2_missing_counts": aux_v2_missing_counts,
            "gate_passed": gate_pass,
        },
    }


def _restraint_satisfaction_eval(
    xyz_np: np.ndarray,
    pot: Any,
) -> Optional[Dict[str, Any]]:
    if pot is None or not np.isfinite(xyz_np).all():
        return None
    n_r = len(pot.restraints)
    if n_r == 0:
        return {"n_restraints": 0, "n_satisfied": 0, "satisfaction_rate": None, "huber_loss": 0.0}
    with torch.no_grad():
        ev = pot.evaluate(torch.from_numpy(xyz_np).to(torch.float32))
    n_act = int(ev["n_active"].item())
    n_sat = n_r - n_act
    return {
        "n_restraints": n_r,
        "n_satisfied": n_sat,
        "satisfaction_rate": float(n_sat) / float(n_r),
        "huber_loss": float(ev["loss_per_sample"].item()),
    }


def evaluate_stage1_locked_run(
    work_dir: Path,
    sealed_manifest_path: Path,
    *,
    public_summary_path: Path = C2B / "stage1_public_packet_summary.json",
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_blind_lock_sha256: Optional[str] = None,
    dockq_runner: Optional[Callable[[Path, List[Dict[str, Any]]], Dict[str, Any]]] = None,
    geom_auditor: Optional[Callable[[Path, float], Dict[str, Any]]] = None,
    sequences_override: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Complete root-only locked evaluation entry point (injectable dockq/geom hooks for full E2E smoke test!)."""
    _reject_optimized_mode()
    t0 = time.perf_counter()

    # 1. STRICT PRE-UNBLINDING BARRIER BEFORE READING ANY SEALED FILE!
    lock, pub_full, topos, coords_all, pre_audit = verify_blind_lock_before_unblinding(
        work_dir,
        public_summary_path,
        blind_packets_dir=blind_packets_dir,
        enforce_locked_shas=enforce_locked_shas,
        expected_blind_lock_sha256=expected_blind_lock_sha256,
    )

    # 2. ANCHORED SEALED MANIFEST READ (single byte buffer -> verify public SHA commitment -> parse!)
    _require(sealed_manifest_path.exists(), f"Missing sealed manifest: {sealed_manifest_path}")
    sealed_bytes = sealed_manifest_path.read_bytes()
    sealed_sha = sha256_bytes(sealed_bytes)
    _require(sealed_sha == pub_full["sealed_manifest_sha256"],
             f"Sealed manifest SHA mismatch vs public summary commitment: {sealed_sha} != {pub_full['sealed_manifest_sha256']}")
    if enforce_locked_shas:
        _require(sealed_sha == EXPECTED_LOCKED_SHAS["sealed_manifest_sha256"],
                 f"Sealed manifest SHA mismatch vs locked expected SHA: {sealed_sha}")
    sealed = json.loads(sealed_bytes)
    _require(set(sealed.get("targets", {}).keys()) == set(LOCKED_STAGE1_TARGETS),
             f"Sealed manifest targets mismatch: {sorted(sealed.get('targets', {}).keys())}")

    # Load blind packet JSONs (already SHA-verified in step 1!) for restraint satisfaction diagnostics
    blind_pkts_by_pdb: Dict[str, Dict[str, Any]] = {}
    for pdb in LOCKED_STAGE1_TARGETS:
        bp_obj = json.loads((blind_packets_dir / f"{pdb}_blind_packets.json").read_text())
        blind_pkts_by_pdb[pdb] = bp_obj["packets"]
        t_seal = sealed["targets"][pdb]
        _require(t_seal["blind_packets_sha256"] == pub_full["targets"][pdb]["blind_packets_sha256"],
                 f"{pdb}: sealed manifest blind_packets_sha256 mismatch vs public summary!")
        o2a = t_seal["opaque_to_arm"]
        _require(set(o2a.keys()) == set(bp_obj["packets"].keys()),
                 f"{pdb}: sealed opaque_to_arm keys mismatch vs on-disk blind packets!")
        # Verify 1-to-1 bijection onto expected `(P1/P2, arm_name)` with ZERO duplicate/overwrite!
        seen_pairs: Set[Tuple[str, str]] = set()
        exp_pairs = {(pid, arm) for pid in ("P1", "P2") for arm in EXPECTED_ARMS_BY_TARGET[pdb]}
        for oid, mm in o2a.items():
            pair = (mm["packet_id"], mm["arm_name"])
            _require(pair not in seen_pairs, f"{pdb}: duplicate sealed mapping for {pair} (oid={oid})!")
            seen_pairs.add(pair)
        _require(seen_pairs == exp_pairs, f"{pdb}: sealed (packet_id, arm_name) set {seen_pairs} != expected {exp_pairs}!")

    if sequences_override is None:
        m_d0 = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
        m_p5 = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())["targets"]
        all_seqs = {k: v["sequences"] for k, v in {**m_d0, **m_p5}.items()}
    else:
        all_seqs = sequences_override

    if dockq_runner is None:
        from eval_phase5_card1_multifam import BOUND_WORKER, DOCKQ_PY

        def dockq_runner(nat_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
            r = subprocess.run(
                [DOCKQ_PY, str(BOUND_WORKER)],
                input=json.dumps({"native_cif": str(nat_cif), "pred_cifs": pred_items}),
                text=True, capture_output=True, check=True,
            )
            return json.loads(r.stdout)["results"]

    if geom_auditor is None:
        from eval_cond4c_9zif import audit_geometry as _real_geom_audit

        def geom_auditor(cif_p: Path, rna_sign: float) -> Dict[str, Any]:
            return _real_geom_audit(cif_p, rna_c1_expected_sign=rna_sign)

    from eval_cond4c_9zif import _rna_c1_sign

    report: Dict[str, Any] = {
        "schema": "phase5_card2b_stage1_eval_report_v5",
        "evidentiary_label": sealed["evidentiary_label"],
        "pre_unblind_audit": pre_audit,
        "sealed_manifest_sha256": sealed_sha,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "targets_order": list(LOCKED_STAGE1_TARGETS),
        "targets": {},
    }

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for pdb in LOCKED_STAGE1_TARGETS:
            t_lock = lock["targets"][pdb]
            t_seal = sealed["targets"][pdb]
            topo = topos[pdb]
            cif_src = Path(t_seal["cif_path"])
            _require(cif_src.exists() and sha256_file(cif_src) == t_seal["cif_sha256"], f"{pdb}: native CIF missing or SHA mismatch!")
            parsed_nat = parse_cif_label_atoms(cif_src, all_seqs[pdb])
            nat_contacts = {ik: {(int(a), int(b)) for a, b in cs} for ik, cs in parsed_nat["native_contacts"].items()}
            if_meta = parsed_nat["iface_meta"]

            nat_cif = tmp / f"{pdb}_nat_ba1.cif"
            if str(cif_src).endswith(".cif.gz"):
                write_clean_native_ba1_cif(cif_src, nat_cif)
            else:
                nat_cif = cif_src
            nat_st = gemmi.read_structure(str(nat_cif))
            signs = [
                _rna_c1_sign({a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}, r.name.strip())
                for ch in nat_st[0] for r in ch if r.name.strip() in {"A", "C", "G", "U"}
            ]
            rna_c1_exp = 1.0 if sum(s for s in signs if s is not None) >= 0 else -1.0

            is_p = topo["is_prot_atom"].numpy().astype(bool)
            is_r = topo["is_rna_atom"].numpy().astype(bool)
            a2t = topo["atom_to_token_idx"].numpy()
            ent_tok = topo["entity_id"].numpy()
            asym_a = topo["asym_id"].numpy()[a2t]
            res_tok = topo["residue_index"].numpy()
            res_a = res_tok[a2t]
            anames = topo["atom_names"]
            copy_counts = {i: int(s["count"]) for i, s in enumerate(all_seqs[pdb])}
            opaque_to_arm = t_seal["opaque_to_arm"]

            # Build per-oid potentials (for restraint satisfaction & PermNull accidental Clean satisfaction!)
            pots_by_oid: Dict[str, Any] = {
                oid: resolve_opaque_packet_to_potential(pkt, ent_tok, res_tok, a2t, anames, copy_counts)
                for oid, pkt in blind_pkts_by_pdb[pdb].items()
            }
            clean_oid_by_pid = {mm["packet_id"]: oid for oid, mm in opaque_to_arm.items() if mm["arm_name"] == "Clean"}

            # Precompute SAME-INDEX raw same-type non-local sets across ALL 20 EqCost samples (None if non-finite!)
            base_eq_sn_sets: Dict[Tuple[str, int], Optional[set]] = {}
            pred_items = []
            cif_map: Dict[str, Path] = {}

            for st in ("u", "v"):
                sd = t_lock["sets"][st]
                pt = coords_all[pdb][st]
                for ei in range(20):
                    x_raw = pt["Base_U_EqCost_raw"][ei].numpy()
                    base_eq_sn_sets[(st, ei)] = (
                        same_type_nonlocal_pair_set(x_raw, is_p, is_r, asym_a, res_a, anames, 1.5)
                        if np.isfinite(x_raw).all()
                        else None
                    )

                def _queue_cif(tag: str, xyz_arr: np.ndarray) -> None:
                    if not np.isfinite(xyz_arr).all():
                        return
                    cp = tmp / f"{pdb}_{tag}.cif"
                    write_pred_cif_from_ucache(xyz_arr, topo, cp)
                    pred_items.append({"tag": tag, "path": str(cp), "compute_bound": False})
                    cif_map[tag] = cp

                for si in range(5):
                    _queue_cif(f"Base_U_RelV2__{st}__{si}", pt["Base_U_RelV2"][si].numpy())
                eq_needed: Set[int] = set()
                for oid, pm in sd["packets"].items():
                    eq_cal = pm["eqcost_calibration"]
                    for k_key in ("k_eq_chunks", "k_overspend_sens_chunks"):
                        kv = eq_cal.get(k_key)
                        if kv is not None:
                            pk = pm["eqcost_prefix_picks"][str(kv)]["huber_rerank_idx"]
                            if pk is not None:
                                eq_needed.add(int(pk))
                for ei in sorted(eq_needed):
                    _queue_cif(f"Base_U_EqCost_RelV2__{st}__{ei}", pt["Base_U_EqCost_RelV2"][ei].numpy())

                for oid in sorted(opaque_to_arm.keys()):
                    for suf in ("W_early_RelV2", "W_mid_RelV2", "Terminal_Opt_RelV2"):
                        k_c = f"{oid}__{suf}"
                        for si in range(5):
                            _queue_cif(f"{k_c}__{st}__{si}", pt[k_c][si].numpy())

            dq_res = dockq_runner(nat_cif, pred_items)

            def _eval_one_struct(
                tag: str,
                xyz_np: np.ndarray,
                st: str,
                raw_sample_idx: int,
                do_geom: bool,
                mode_raw_xyz: Optional[np.ndarray] = None,
            ) -> Dict[str, Any]:
                if (not np.isfinite(xyz_np).all()) or (tag not in dq_res):
                    return {
                        "valid": False, "primary_invalid_reason": "nonfinite_or_missing_dockq_entry",
                        "dockq": None, "fnat": None, "dockq_3terms": dockq_3terms_from_ifaces({}),
                        "pr_interfaces": {}, "chirality": None, "geometry": None,
                        "joint_pass_v1": None, "joint_pass_v2": None,
                        "copy_map": None, "contact_bijection_map": {}, "dockq_chain_map": {},
                        "chain_map_status": "invalid_nonfinite_or_missing", "chain_map_match_vs_dockq": False,
                        "pred_contacts": None, "present_chains": set(), "xyz_np": xyz_np,
                    }
                dq = dq_res[tag]
                has_pr = int(dq.get("n_pr_ifaces", 0)) > 0 and math.isfinite(dq.get("pr_dockq", float("nan")))
                pr_ifs = dq.get("pr_interfaces") or {}
                dq_cmap = dq.get("chain_map") or {}
                pred_c, pres_ch, pred_ecids = extract_pred_heavy_contacts_by_cid(xyz_np, topo, cutoff_A=5.0)
                contact_cmap = best_within_entity_copy_bijection(nat_contacts, pred_c, parsed_nat["entity_asyms"], pred_ecids, if_meta)
                cm_res = resolve_unified_ba1_chain_map(
                    dq_cmap, contact_cmap, parsed_nat["entity_asyms"], pred_ecids, parsed_nat["asym_to_auth"]
                )

                # STRICT PRIMARY VALIDITY: requires BOTH valid PR interfaces AND valid complete within-entity DockQ BA1 map!
                if (not has_pr) or (not cm_res["primary_map_valid"]):
                    reason = ("no_pr_interfaces" if not has_pr else cm_res["chain_map_status"])
                    return {
                        "valid": False, "primary_invalid_reason": reason,
                        "dockq": None, "fnat": None, "dockq_3terms": dockq_3terms_from_ifaces({}),
                        "pr_interfaces": pr_ifs, "chirality": None, "geometry": None,
                        "joint_pass_v1": None, "joint_pass_v2": None,
                        "copy_map": None, "contact_bijection_map": contact_cmap, "dockq_chain_map": dq_cmap,
                        "chain_map_status": cm_res["chain_map_status"],
                        "chain_map_match_vs_dockq": cm_res["chain_map_match_vs_dockq"],
                        "pred_contacts": pred_c, "present_chains": pres_ch, "xyz_np": xyz_np,
                    }

                q_val = float(dq["pr_dockq"])
                fn_val = float(dq["pr_fnat"])
                cmap = cm_res["active_map"]

                # Chirality check on matched CA/C1' under same unified full-BA1 map `cmap`
                P_pts, Q_pts = [], []
                ch_a_np, _ = canonical_pred_chain_ids_from_topo(topo)
                pred_rep_lookup: Dict[Tuple[str, int, str], np.ndarray] = {}
                for ai, an in enumerate(anames):
                    if an in ("CA", "C1'"):
                        pred_rep_lookup[(str(ch_a_np[ai]), int(res_tok[a2t[ai]]), an)] = xyz_np[ai]
                for (ei, na), rmap in parsed_nat["coords"].items():
                    pcid = cmap[na]
                    an = "CA" if all_seqs[pdb][ei]["entity_type"] == "proteinChain" else "C1'"
                    for r1, qxyz in rmap.items():
                        pxyz = pred_rep_lookup.get((pcid, r1, an))
                        if pxyz is not None:
                            P_pts.append(pxyz)
                            Q_pts.append(qxyz)
                chir = chirality_mirror_diagnostic(np.array(P_pts), np.array(Q_pts)) if len(P_pts) >= 3 else {"rmsd_det_pos1_A": None, "rmsd_det_neg1_A": None, "mirror_preferred": None}

                geom = None
                jp1 = jp2 = None
                if do_geom:
                    geom = geom_auditor(cif_map[tag], rna_c1_exp)
                    sn_cur = same_type_nonlocal_pair_set(xyz_np, is_p, is_r, asym_a, res_a, anames, 1.5)
                    raw_base_sn = base_eq_sn_sets[(st, int(raw_sample_idx))]
                    geom["same_nonlocal_lt15_total"] = len(sn_cur)
                    if raw_base_sn is None:
                        geom["new_same_nonlocal_lt15"] = None
                        geom["raw_base_missing_or_nonfinite"] = True
                    else:
                        geom["new_same_nonlocal_lt15"] = len(sn_cur - raw_base_sn)
                        geom["raw_base_missing_or_nonfinite"] = False
                    if mode_raw_xyz is not None:
                        if np.isfinite(mode_raw_xyz).all():
                            sn_mraw = same_type_nonlocal_pair_set(mode_raw_xyz, is_p, is_r, asym_a, res_a, anames, 1.5)
                            geom["new_same_nonlocal_lt15_vs_mode_raw"] = len(sn_cur - sn_mraw)
                        else:
                            geom["new_same_nonlocal_lt15_vs_mode_raw"] = None
                    v1 = bool(
                        (q_val >= 0.23)
                        and bool(geom.get("clash_gate_bounded_lt2_zero_lt15", False))
                        and (geom.get("breaks_cn", 1) == 0 and geom.get("breaks_op", 1) == 0)
                        and (geom.get("chiral_flips_prot", 1) == 0 and geom.get("chiral_flips_rna", 1) == 0)
                        and (geom.get("ring_piercings", 1) == 0)
                    )
                    jp1 = v1
                    jp2 = None if geom["new_same_nonlocal_lt15"] is None else bool(v1 and (geom["new_same_nonlocal_lt15"] == 0))

                return {
                    "valid": True, "primary_invalid_reason": None,
                    "dockq": q_val, "fnat": fn_val,
                    "dockq_3terms": dockq_3terms_from_ifaces(pr_ifs),
                    "pr_interfaces": pr_ifs, "chirality": chir, "geometry": geom,
                    "joint_pass_v1": jp1, "joint_pass_v2": jp2,
                    "copy_map": cmap, "contact_bijection_map": contact_cmap, "dockq_chain_map": dq_cmap,
                    "chain_map_status": cm_res["chain_map_status"],
                    "chain_map_match_vs_dockq": cm_res["chain_map_match_vs_dockq"],
                    "pred_contacts": pred_c, "present_chains": pres_ch, "xyz_np": xyz_np,
                }

            t_out: Dict[str, Any] = {"pdb": pdb, "primary_iface": t_seal["primary_iface"], "coverage": t_seal["coverage"], "sets": {}}
            for st in ("u", "v"):
                sd = t_lock["sets"][st]
                pt = coords_all[pdb][st]
                fix_idx = sd["base5_native_top1_idx"]
                base_s = [_eval_one_struct(f"Base_U_RelV2__{st}__{si}", pt["Base_U_RelV2"][si].numpy(), st, si, do_geom=(si == fix_idx)) for si in range(5)]

                unblind_packets: Dict[str, Dict[str, Any]] = {"P1": {}, "P2": {}}
                for oid, meta_map in opaque_to_arm.items():
                    pid, arm_name = meta_map["packet_id"], meta_map["arm_name"]
                    pm = sd["packets"][oid]
                    p_seal = t_seal["packets"][pid]
                    cm_p = p_seal["common_mask_endpoints_by_entity"]["prot"]
                    cm_r = p_seal["common_mask_endpoints_by_entity"]["rna"]
                    cl_p = p_seal["clean_only_endpoints_by_entity"]["prot"]
                    cl_r = p_seal["clean_only_endpoints_by_entity"]["rna"]
                    u22 = p_seal.get("union_2x2_endpoints_by_entity")
                    own_pot = pots_by_oid[oid]
                    clean_pot = pots_by_oid[clean_oid_by_pid[pid]]

                    def _unres_eval(
                        ev_struct: Dict[str, Any],
                        ep_p: Dict[str, List[int]],
                        ep_r: Dict[str, List[int]],
                        mode: str,
                        *,
                        use_contact_fallback_diag: bool = False,
                    ) -> Dict[str, Any]:
                        if use_contact_fallback_diag:
                            cmap = ev_struct.get("contact_bijection_map") or {}
                            can_eval = bool(cmap and ev_struct.get("pred_contacts") is not None)
                        else:
                            cmap = ev_struct.get("copy_map") or {}
                            can_eval = bool(ev_struct.get("valid", False) and cmap)
                        per_if = {}
                        for ik, nc in nat_contacts.items():
                            im = if_meta[ik]
                            if can_eval and (im["prot_asym"] in cmap) and (im["rna_asym"] in cmap):
                                pc_ch, rc_ch = cmap[im["prot_asym"]], cmap[im["rna_asym"]]
                                present = (pc_ch in ev_struct["present_chains"]) and (rc_ch in ev_struct["present_chains"])
                                p_cset = ev_struct["pred_contacts"].get(f"{pc_ch}:{rc_ch}", set()) if present else None
                            else:
                                present = False
                                p_cset = None
                            ep_p_list = ep_p.get(str(im["prot_entity"]), [])
                            ep_r_list = ep_r.get(str(im["rna_entity"]), [])
                            if mode == "pm2":
                                fn, mh = make_sequence_mask_fn(ep_p_list, ep_r_list, 2)
                            elif mode == "pm4":
                                fn, mh = make_sequence_mask_fn(ep_p_list, ep_r_list, 4)
                            else:
                                ca_ch = parsed_nat["coords"][(im["prot_entity"], im["prot_asym"])]
                                c1_ch = parsed_nat["coords"][(im["rna_entity"], im["rna_asym"])]
                                m_px = [parsed_nat["coords"][(im["prot_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["prot_entity"]] for r in ep_p_list if r in parsed_nat["coords"][(im["prot_entity"], a)]]
                                m_rx = [parsed_nat["coords"][(im["rna_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["rna_entity"]] for r in ep_r_list if r in parsed_nat["coords"][(im["rna_entity"], a)]]
                                fn, mh = make_spatial_mask_fn(ca_ch, c1_ch, m_px, m_rx, radius_A=8.0)
                            per_if[ik] = compute_unrestrained_fnat_single_iface(nc, p_cset, fn, mh, pred_chains_present=present)
                        agg = aggregate_interfaces_dual(per_if)
                        agg["per_interface"] = per_if
                        return agg

                    def _pack_sel(ev_struct: Dict[str, Any], idx_val: Optional[int], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
                        xyz_s = ev_struct.get("xyz_np")
                        blk = {
                            "idx": idx_val,
                            "valid": bool(ev_struct.get("valid", False)),
                            "primary_invalid_reason": ev_struct.get("primary_invalid_reason"),
                            "dockq": ev_struct.get("dockq"),
                            "fnat": ev_struct.get("fnat"),
                            "dockq_3terms": ev_struct.get("dockq_3terms"),
                            "pr_interfaces": ev_struct.get("pr_interfaces"),
                            "chirality": ev_struct.get("chirality"),
                            "geometry": ev_struct.get("geometry"),
                            "joint_pass_v1": ev_struct.get("joint_pass_v1"),
                            "joint_pass_v2": ev_struct.get("joint_pass_v2"),
                            "copy_map": ev_struct.get("copy_map"),
                            "contact_bijection_map": ev_struct.get("contact_bijection_map"),
                            "dockq_chain_map": ev_struct.get("dockq_chain_map"),
                            "chain_map_status": ev_struct.get("chain_map_status"),
                            "chain_map_match_vs_dockq": ev_struct.get("chain_map_match_vs_dockq"),
                            "own_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, own_pot) if xyz_s is not None else None),
                            "clean_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, clean_pot) if xyz_s is not None else None),
                            "unres_common_pm2": _unres_eval(ev_struct, cm_p, cm_r, "pm2"),
                            "unres_common_pm4": _unres_eval(ev_struct, cm_p, cm_r, "pm4"),
                            "unres_spatial_8A": _unres_eval(ev_struct, cm_p, cm_r, "sp8"),
                            "unres_clean_only_pm2": _unres_eval(ev_struct, cl_p, cl_r, "pm2"),
                            "diag_contact_fallback_unres_common_pm2": (
                                _unres_eval(ev_struct, cm_p, cm_r, "pm2", use_contact_fallback_diag=True)["pooled_contact_weighted_fnat"]
                                if not ev_struct.get("valid", False) else None
                            ),
                        }
                        if u22 is not None:
                            blk["unres_union_2x2_pm2"] = _unres_eval(ev_struct, u22["prot"], u22["rna"], "pm2")
                        if extra:
                            blk.update(extra)
                        return blk

                    arm_rec: Dict[str, Any] = {"opaque_id": oid, "modes": {}}
                    b_fix = base_s[fix_idx] if fix_idx is not None else {"valid": False}
                    arm_rec["Base_U_fixedTop1"] = _pack_sel(b_fix, fix_idx)

                    # Store FULL S=5 Base_U per-sample DockQ & same-mask unres_pm2 for exact same-index pairing!
                    base_pm2_5 = [_unres_eval(x, cm_p, cm_r, "pm2") for x in base_s]
                    base_q_5 = [x["dockq"] for x in base_s]
                    base_f_5 = [_exact_pooled_fraction(u) for u in base_pm2_5]
                    arm_rec["Base_U_per_sample_5"] = {
                        "per_sample_dockq": base_q_5,
                        "per_sample_pr_interfaces": [x["pr_interfaces"] for x in base_s],
                        "per_sample_unres_pm2_pooled": [_frac_to_float(f) for f in base_f_5],
                        "per_sample_unres_pm2_pooled_exact": [_frac_to_str(f) for f in base_f_5],
                        "n_valid_5_dockq": sum(v is not None for v in base_q_5),
                        "n_valid_5_fnat": sum(v is not None for v in base_f_5),
                    }

                    # Estimand A: Fixed-pool S=5 Huber rerank
                    fp_idx = pm["fixedpool_base_huber"]["huber_rerank_idx"]
                    if fp_idx is not None:
                        fp_ev = _eval_one_struct(f"Base_U_RelV2__{st}__{fp_idx}", pt["Base_U_RelV2"][fp_idx].numpy(), st, fp_idx, do_geom=True)
                        arm_rec["Rerank_FixedPool"] = _pack_sel(fp_ev, fp_idx, {"status": "ok", "n_samples": 5})
                    else:
                        arm_rec["Rerank_FixedPool"] = {"status": "na_no_valid_candidate", "idx": None, "dockq": None, "joint_pass_v1": None, "joint_pass_v2": None}

                    # Estimand B: Per-packet non-overspending Equal-Cost Rerank + Overspend Sensitivity
                    eq_cal = pm["eqcost_calibration"]
                    for tag_eq, k_key, na_reason in [
                        ("Rerank_EqualCost", "k_eq_chunks", "na_first_chunk_over_budget"),
                        ("Rerank_OverspendSens", "k_overspend_sens_chunks", "na_no_next_chunk"),
                    ]:
                        k_c = eq_cal.get(k_key)
                        if k_c is None:
                            arm_rec[tag_eq] = {
                                "status": na_reason, "k_chunks": None, "n_samples": None,
                                "first_chunk_over_budget": bool(eq_cal.get("first_chunk_over_budget", False)),
                                "cap_below_budget": bool(eq_cal.get("cap_below_budget", False)),
                                "idx": None, "dockq": None, "joint_pass_v1": None, "joint_pass_v2": None,
                            }
                        else:
                            ep_info = pm["eqcost_prefix_picks"][str(k_c)]
                            ei = ep_info["huber_rerank_idx"]
                            if ei is None:
                                arm_rec[tag_eq] = {
                                    "status": "na_no_valid_candidate", "k_chunks": int(k_c), "n_samples": ep_info["n_samples"],
                                    "idx": None, "dockq": None, "joint_pass_v1": None, "joint_pass_v2": None,
                                }
                            else:
                                eq_ev = _eval_one_struct(f"Base_U_EqCost_RelV2__{st}__{ei}", pt["Base_U_EqCost_RelV2"][ei].numpy(), st, ei, do_geom=True)
                                arm_rec[tag_eq] = _pack_sel(
                                    eq_ev, ei,
                                    {
                                        "status": "ok", "k_chunks": int(k_c), "n_samples": ep_info["n_samples"],
                                        "cum_marginal_s": ep_info["cum_marginal_s"],
                                        "cap_below_budget": bool(eq_cal.get("cap_below_budget", False)),
                                    },
                                )

                    # Modes: W_early, W_mid, Terminal_Opt
                    for m_name, c_suf, raw_suf, meta_k in [
                        ("W_early", "W_early_RelV2", "W_early_raw", "W_early"),
                        ("W_mid", "W_mid_RelV2", "W_mid_raw", "W_mid"),
                        ("Terminal_Opt", "Terminal_Opt_RelV2", None, "Terminal_Opt"),
                    ]:
                        full_k = f"{oid}__{c_suf}"
                        raw_k = f"{oid}__{raw_suf}" if raw_suf is not None else None
                        rr_idx = pm[meta_k]["huber_rerank_idx"]
                        nat_idx = pm[meta_k]["native_top1_idx"]
                        s_evs = [
                            _eval_one_struct(
                                f"{full_k}__{st}__{si}",
                                pt[full_k][si].numpy(),
                                st,
                                si,
                                do_geom=(si in (fix_idx, rr_idx, nat_idx)),
                                mode_raw_xyz=(pt[raw_k][si].numpy() if raw_k is not None else None),
                            )
                            for si in range(5)
                        ]
                        fix_ev = s_evs[fix_idx] if fix_idx is not None else {"valid": False}
                        nat_ev = s_evs[nat_idx] if nat_idx is not None else {"valid": False}
                        rr_ev = s_evs[rr_idx] if rr_idx is not None else {"valid": False}
                        q_list = [x["dockq"] for x in s_evs]
                        q_valid = [v for v in q_list if v is not None]
                        f_evals = [_unres_eval(x, cm_p, cm_r, "pm2") for x in s_evs]
                        f_fracs = [_exact_pooled_fraction(u) for u in f_evals]
                        # Same-index paired deltas vs Base_U_per_sample_5 (separating complete vs observed!)
                        dq_pair = [(q_list[i] - base_q_5[i]) if (q_list[i] is not None and base_q_5[i] is not None) else None for i in range(5)]
                        df_pair = [(f_fracs[i] - base_f_5[i]) if (f_fracs[i] is not None and base_f_5[i] is not None and f_evals[i]["risk_set_member_digest16"] == base_pm2_5[i]["risk_set_member_digest16"]) else None for i in range(5)]
                        dq_obs_p = [v for v in dq_pair if v is not None]
                        df_obs_p = [v for v in df_pair if v is not None]

                        arm_rec["modes"][m_name] = {
                            "marginal_s": pm[meta_k].get("marginal_s", pm[meta_k].get("wall_s")),
                            "fixed_top1": _pack_sel(fix_ev, fix_idx),
                            "native_top1": _pack_sel(nat_ev, nat_idx),
                            "huber_rerank_top1": _pack_sel(rr_ev, rr_idx),
                            "mean5_dockq_complete": (float(np.mean(q_valid)) if len(q_valid) == 5 else None),
                            "mean5_dockq_observed": (float(np.mean(q_valid)) if q_valid else None),
                            "n_valid_5_dockq": len(q_valid),
                            "per_sample_dockq": q_list,
                            "per_sample_unres_pm2_pooled": [_frac_to_float(f) for f in f_fracs],
                            "per_sample_unres_pm2_pooled_exact": [_frac_to_str(f) for f in f_fracs],
                            "same_idx_paired_vs_base5": {
                                "per_sample_d_dockq": dq_pair,
                                "n_valid_pairs_dockq": len(dq_obs_p),
                                "mean_d_dockq_complete": (float(np.mean(dq_obs_p)) if len(dq_obs_p) == 5 else None),
                                "mean_d_dockq_observed": (float(np.mean(dq_obs_p)) if dq_obs_p else None),
                                "per_sample_d_fnat_exact": [_frac_to_str(f) for f in df_pair],
                                "n_valid_pairs_fnat": len(df_obs_p),
                                "mean_d_fnat_complete": (_frac_to_float(sum(df_obs_p, Fraction(0, 1)) / Fraction(5, 1)) if len(df_obs_p) == 5 else None),
                                "mean_d_fnat_observed": (_frac_to_float(sum(df_obs_p, Fraction(0, 1)) / Fraction(len(df_obs_p), 1)) if df_obs_p else None),
                            },
                        }
                    unblind_packets[pid][arm_name] = arm_rec

                t_out["sets"][st] = {
                    "fixed_base_top1_idx": fix_idx,
                    "tfg_zero_max_step_parity_all_200": float(sd["tfg_zero_max_step_parity_all_200"]),
                    "packets": unblind_packets,
                }
            report["targets"][pdb] = t_out

    report["prelocked_summary"] = build_stage1_summary(report["targets"])
    report["eval_wall_s"] = round(time.perf_counter() - t0, 2)
    out_p = work_dir / "stage1_eval_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    return report


def _run_real_bound_worker_smoke() -> Dict[str, Any]:
    """Verify REAL local `BOUND_WORKER` subprocess on distinguishable multi-atom CIFs with renamed chains
    (`X, Y, Z` native -> `A, B, C` pred), confirming exit code 0, exact chain_map `X->A, Y->B, Z->C`, Q~1, 3-term sum~1!"""
    from eval_phase5_card1_multifam import BOUND_WORKER, DOCKQ_PY

    # Build minimal valid 3-chain (2 distinguishable proteins + 1 poly-U/G/C RNA) full-backbone CIF via gemmi
    def _write_3chain_cif(path: Path, cids: Tuple[str, str, str]) -> None:
        p1_seq = ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE"]
        p2_seq = ["LYS", "LEU", "MET", "ASN", "PRO", "GLN", "ARG", "SER"]
        r_seq = ["U", "G", "C", "U", "G", "C", "U", "G"]
        st = gemmi.Structure()
        st.name = f"TEST_{''.join(cids)}"
        mod = gemmi.Model("1")
        for cn, seq, is_rna, y0, z0 in [
            (cids[0], p1_seq, False, 0.0, 0.0),
            (cids[1], p2_seq, False, 6.0, 0.0),
            (cids[2], r_seq, True, 2.5, 1.8),
        ]:
            ch = gemmi.Chain(cn)
            for r1, comp in enumerate(seq, 1):
                res = gemmi.Residue()
                res.name = comp
                res.seqid = gemmi.SeqId(r1, " ")
                res.subchain = cn
                res.label_seq = r1
                res.entity_type = gemmi.EntityType.Polymer
                x0 = r1 * 3.8
                if not is_rna:
                    atoms = [("N", "N", x0 - 1.2, y0, z0), ("CA", "C", x0, y0, z0), ("C", "C", x0 + 1.2, y0, z0), ("O", "O", x0 + 1.2, y0 + 1.2, z0)]
                else:
                    atoms = [("P", "P", x0 - 1.5, y0, z0), ("O5'", "O", x0 - 0.8, y0, z0), ("C5'", "C", x0 - 0.2, y0, z0),
                             ("C4'", "C", x0 + 0.4, y0, z0), ("C3'", "C", x0 + 0.9, y0, z0), ("O3'", "O", x0 + 1.5, y0, z0),
                             ("C1'", "C", x0 + 0.4, y0 - 0.8, z0)]
                for an, el, ax, ay, az in atoms:
                    at = gemmi.Atom()
                    at.name = an
                    at.element = gemmi.Element(el)
                    at.pos = gemmi.Position(ax, ay, az)
                    at.occ = 1.0
                    at.b_iso = 20.0
                    res.add_atom(at)
                ch.add_residue(res)
            mod.add_chain(ch)
        st.add_model(mod)
        st.setup_entities()
        st.assign_serial_numbers()
        st.make_mmcif_document().write_file(str(path))

    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        nat_p = td / "nat_xyz.cif"
        pred_p = td / "pred_abc.cif"
        _write_3chain_cif(nat_p, ("X", "Y", "Z"))
        _write_3chain_cif(pred_p, ("A", "B", "C"))
        r = subprocess.run(
            [DOCKQ_PY, str(BOUND_WORKER)],
            input=json.dumps({"native_cif": str(nat_p), "pred_cifs": [{"tag": "self_renamed", "path": str(pred_p), "compute_bound": False}]}),
            text=True, capture_output=True, check=False,
        )
        _require(r.returncode == 0, f"Real BOUND_WORKER failed rc={r.returncode}: {r.stderr}")
        res = json.loads(r.stdout)["results"]["self_renamed"]
        cm = res["chain_map"]
        _require(cm == {"X": "A", "Y": "B", "Z": "C"}, f"Unexpected real worker chain_map: {cm}")
        q = float(res["pr_dockq"])
        t3 = dockq_3terms_from_ifaces(res["pr_interfaces"])
        _require(q > 0.99 and abs(t3["sum_q"] - q) < 1e-4, f"Real worker Q={q} 3terms={t3}")
        return {"returncode": r.returncode, "chain_map": cm, "pr_dockq": round(q, 6), "sum_3terms": round(t3["sum_q"], 6), "n_pr_ifaces": res["n_pr_ifaces"]}


def run_full_e2e_synthetic_smoke_test() -> Dict[str, Any]:
    """Zero-ref end-to-end smoke test driving REAL `verify_blind_lock_before_unblinding` AND
    REAL `evaluate_stage1_locked_run` on synthetic 3-target (`9N9C, 8ZQ9, 8CBO`) + ALL Codex #1/#2 counterexamples!"""
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        work = td / "work"
        work.mkdir()
        bp_dir = td / "blind_packets"
        bp_dir.mkdir()

        synth_defs = {
            "9N9C": ([{"entity_type": "proteinChain", "sequence": "ACDEFG", "length": 6, "count": 2},
                      {"entity_type": "rnaSequence", "sequence": "AUGCAU", "length": 6, "count": 1}], True),
            "8ZQ9": ([{"entity_type": "rnaSequence", "sequence": "AUGCAU", "length": 6, "count": 1},
                      {"entity_type": "proteinChain", "sequence": "ACDEFG", "length": 6, "count": 1}], True),
            "8CBO": ([{"entity_type": "proteinChain", "sequence": "AAAA", "length": 4, "count": 4},
                      {"entity_type": "proteinChain", "sequence": "ACDE", "length": 4, "count": 1},
                      {"entity_type": "rnaSequence", "sequence": "AUGC", "length": 4, "count": 1}], False),
        }
        AA1_TO_3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY"}
        pub_targets: Dict[str, Any] = {}
        sealed_targets: Dict[str, Any] = {}
        lock_targets: Dict[str, Any] = {}
        seq_override: Dict[str, Any] = {}

        for tidx, pdb in enumerate(LOCKED_STAGE1_TARGETS):
            seqs, has_2x2 = synth_defs[pdb]
            seq_override[pdb] = seqs
            t_dir = work / pdb
            t_dir.mkdir()

            alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            ch_i = 0
            ent_tok_l, asym_tok_l, res_tok_l, is_p_l, is_r_l, aname_l, cid_l, elem_l = [], [], [], [], [], [], [], []
            nat_xyz = []
            cif_lines = [f"data_{pdb}", "loop_", "_entity.id", "_entity.type"]
            for ei in range(len(seqs)):
                cif_lines.append(f"{ei + 1} polymer")
            cif_lines += ["loop_", "_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_seq_one_letter_code_can"]
            for ei, s in enumerate(seqs):
                ptype = "polypeptide(L)" if s["entity_type"] == "proteinChain" else "polyribonucleotide"
                cif_lines.append(f"{ei + 1} {ptype} {s['sequence']}")
            cif_lines += ["loop_", "_struct_asym.id", "_struct_asym.entity_id"]
            tmp_ci = 0
            for ei, s in enumerate(seqs):
                for _ in range(s["count"]):
                    cif_lines.append(f"{alpha[tmp_ci]} {ei + 1}")
                    tmp_ci += 1
            cif_lines += [
                "loop_",
                "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
                "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id",
                "_atom_site.label_entity_id", "_atom_site.label_seq_id",
                "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
                "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
                "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
                "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
            ]
            atom_id = 0
            for ei, s in enumerate(seqs):
                is_prot = s["entity_type"] == "proteinChain"
                for ci in range(s["count"]):
                    cn = alpha[ch_i]; ch_i += 1
                    for r1 in range(1, s["length"] + 1):
                        atom_id += 1
                        ch1 = s["sequence"][r1 - 1]
                        comp = AA1_TO_3[ch1] if is_prot else ch1
                        aname = "CA" if is_prot else "C1'"
                        px = float(r1 * 2.0) + (0.0 if is_prot else 2.0)
                        py = float((ci + 1) * 12.0) if (pdb == "8CBO" and ei == 0) else (float(ci * 12.0) if is_prot else 0.0)
                        pz = 0.0 if is_prot else 1.5
                        cif_lines.append(
                            f'ATOM {atom_id} C "{aname}" . {comp} {cn} {ei + 1} {r1} {px:.3f} {py:.3f} {pz:.3f} 1.00 20.00 {r1} {comp} {cn} "{aname}" 1'
                        )
                        ent_tok_l.append(ei); asym_tok_l.append(ch_i); res_tok_l.append(r1)
                        is_p_l.append(is_prot); is_r_l.append(not is_prot)
                        aname_l.append(aname); cid_l.append(f"{cn}0"); elem_l.append("C")
                        nat_xyz.append([px, py, pz])
            cif_p = td / f"{pdb}_synth_nat.cif.gz"
            with gzip.open(cif_p, "wt") as gz:
                gz.write("\n".join(cif_lines) + "\n")

            n_atoms = len(nat_xyz)
            nat_arr = np.array(nat_xyz, dtype=np.float32)
            rt = torch.zeros((n_atoms, 32), dtype=torch.float32)
            for i in range(n_atoms):
                rt[i, 0 if is_p_l[i] else 21] = 1.0
            topo_p = t_dir / f"{pdb}_topology.pt"
            torch.save(
                {
                    "atom_to_token_idx": torch.arange(n_atoms, dtype=torch.long),
                    "asym_id": torch.tensor(asym_tok_l, dtype=torch.long),
                    "entity_id": torch.tensor(ent_tok_l, dtype=torch.long),
                    "residue_index": torch.tensor(res_tok_l, dtype=torch.long),
                    "restype": rt, "elec_weights": torch.full((n_atoms,), 6.0, dtype=torch.float32),
                    "is_prot_atom": torch.tensor(is_p_l, dtype=torch.bool),
                    "is_rna_atom": torch.tensor(is_r_l, dtype=torch.bool),
                    "atom_names": aname_l, "chain_ids": cid_l, "elements": elem_l,
                },
                topo_p,
            )

            prot_ent_i = 0 if seqs[0]["entity_type"] == "proteinChain" else 1
            rna_ent_i = 1 if seqs[0]["entity_type"] == "proteinChain" else 0
            if pdb == "8CBO":
                prot_ent_i, rna_ent_i = 1, 2
            arm_names = ["Clean", "Drop1", "Contam20", "PermNull"] + (["RNA_BP_Only", "Clean_Plus_RNA_BP"] if has_2x2 else [])
            opaque_to_arm: Dict[str, Any] = {}
            pkts_blind: Dict[str, Any] = {}
            oid_i = 0
            for pid in ("P1", "P2"):
                for an in arm_names:
                    oid = f"pkt_{oid_i:02d}"; oid_i += 1
                    opaque_to_arm[oid] = {"packet_id": pid, "arm_name": an}
                    pkts_blind[oid] = {
                        "opaque_id": oid, "denom_k": 5.0,
                        "restraints": [
                            {"entity_a": prot_ent_i, "res_a": 1, "atom_a": "CA", "entity_b": rna_ent_i, "res_b": 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0}
                        ],
                    }
            bp_p = bp_dir / f"{pdb}_blind_packets.json"
            bp_p.write_text(json.dumps({"pdb": pdb, "n_opaque_packets": len(pkts_blind), "packets": pkts_blind}))

            pkts_seal = {}
            for pid in ("P1", "P2"):
                ps_d = {
                    "packet_id": pid,
                    "common_mask_endpoints_by_entity": {"prot": {str(prot_ent_i): [1]}, "rna": {str(rna_ent_i): [1]}},
                    "clean_only_endpoints_by_entity": {"prot": {str(prot_ent_i): [1]}, "rna": {str(rna_ent_i): [1]}},
                }
                if has_2x2:
                    ps_d["union_2x2_endpoints_by_entity"] = {"prot": {str(prot_ent_i): [1]}, "rna": {str(rna_ent_i): [1]}}
                pkts_seal[pid] = ps_d

            prim_if = "A:C" if pdb == "9N9C" else ("B:A" if pdb == "8ZQ9" else "E:F")
            sealed_targets[pdb] = {
                "pdb": pdb, "cif_path": str(cif_p), "cif_sha256": sha256_file(cif_p),
                "blind_packets_path": str(bp_p), "blind_packets_sha256": sha256_file(bp_p),
                "primary_iface": prim_if, "coverage": {}, "opaque_to_arm": opaque_to_arm, "packets": pkts_seal,
            }
            pub_targets[pdb] = {"n_opaque_packets": len(pkts_blind), "blind_packets_sha256": sha256_file(bp_p)}

            sets_rec = {}
            for st, s_off in (("u", 1), ("v", 2)):
                base_seed = 202628000 + tidx * 1000 + s_off * 100
                x_far = nat_arr.copy()
                x_far[np.array(is_r_l)] += np.array([30.0, 0.0, 0.0], dtype=np.float32)
                # Half-contact pose for Clean on 9N9C so 2x2 interaction is NON-ZERO (Clean=+0.5, RNA_BP=0, Both=+1.0 -> interaction=+0.5)!
                x_half = nat_arr.copy()
                if pdb == "9N9C":
                    # Move RNA res 5,6 away so only half of unrestrained contacts hit!
                    r_indices = [i for i, fl in enumerate(is_r_l) if fl]
                    for ri_pos in r_indices[-2:]:
                        x_half[ri_pos] += np.array([30.0, 0.0, 0.0], dtype=np.float32)

                base5 = torch.from_numpy(np.stack([x_far] * 5))
                eq20_raw = torch.from_numpy(np.stack([x_far] * 20))
                if pdb == "8CBO" and st == "u":
                    eq20_raw[7, 0, 0] = float("nan")
                eq20_rel = torch.from_numpy(np.stack([x_far] * 20))
                saved = {
                    "Base_U_raw": base5.clone(), "Base_U_RelV2": base5.clone(),
                    "Base_U_EqCost_raw": eq20_raw, "Base_U_EqCost_RelV2": eq20_rel,
                }
                base5_rscores = [0.9, 0.8, 0.7, 0.6, 0.5]
                eq20_rscores = base5_rscores + [0.45 - 0.02 * i for i in range(15)]
                base5_fin = [True] * 5
                eq20_fin = [True] * 20
                cum_s = [100.0, 200.0, 300.0, 400.0]

                pkt_meta = {}
                for oid, mm in opaque_to_arm.items():
                    an = mm["arm_name"]
                    if an == "Clean_Plus_RNA_BP":
                        arr_we = nat_arr
                    elif an == "Clean":
                        arr_we = x_half if pdb == "9N9C" else nat_arr
                    else:
                        arr_we = x_far
                    saved[f"{oid}__W_early_raw"] = torch.from_numpy(np.stack([arr_we] * 5))
                    saved[f"{oid}__W_early_RelV2"] = torch.from_numpy(np.stack([arr_we] * 5))
                    saved[f"{oid}__W_mid_raw"] = torch.from_numpy(np.stack([x_far] * 5))
                    saved[f"{oid}__W_mid_RelV2"] = torch.from_numpy(np.stack([x_far] * 5))
                    saved[f"{oid}__Terminal_Opt_RelV2"] = torch.from_numpy(np.stack([x_far] * 5))

                    # CONSISTENT budgets matching exact `select_non_overspending_eqcost_k`!
                    # 8CBO u PermNull: budget=90 -> k_eq=None, k_over=1; 8ZQ9 u Clean: budget=410 -> k_eq=4, k_over=None; others: budget=210 -> (2, 3)!
                    if pdb == "8CBO" and st == "u" and an == "PermNull":
                        we_budget = 90.0
                    elif pdb == "8ZQ9" and st == "u" and an == "Clean":
                        we_budget = 410.0
                    else:
                        we_budget = 210.0

                    # Consistent Huber losses so 8CBO u Clean picks ei=7 for k>=2 and others pick ei=6 for k>=2!
                    pick_ei = 7 if (pdb == "8CBO" and st == "u" and an == "Clean") else 6
                    eq_losses20 = [5.0 + 0.1 * i for i in range(20)]
                    eq_losses20[pick_ei] = 1.0  # unique minimum at pick_ei!
                    fp_losses5 = eq_losses20[:5]
                    fp_idx, fp_cl, fp_inv = select_huber_rerank_idx(fp_losses5, base5_rscores, finite_mask=base5_fin)

                    prefix_picks = {}
                    for k_int in (1, 2, 3, 4):
                        nk = 5 * k_int
                        p_i, p_cl, p_inv = select_huber_rerank_idx(eq_losses20[:nk], eq20_rscores[:nk], finite_mask=eq20_fin[:nk])
                        prefix_picks[str(k_int)] = {
                            "n_samples": nk, "huber_rerank_idx": p_i, "n_invalid": p_inv,
                            "cum_marginal_s": cum_s[k_int - 1], "huber_losses": p_cl,
                        }
                    eq_cal = select_non_overspending_eqcost_k(cum_s, we_budget)

                    m_losses5 = [1.0, 2.0, 3.0, 4.0, 5.0]
                    pkt_meta[oid] = {
                        "fixedpool_base_huber": {"huber_rerank_idx": fp_idx, "n_invalid": fp_inv, "huber_losses": fp_cl},
                        "eqcost_calibration": eq_cal,
                        "eqcost_prefix_picks": prefix_picks,
                        "W_early": {"marginal_s": we_budget, "finite_raw": [True]*5, "finite_rel": [True]*5, "ranking_scores": base5_rscores, "native_top1_idx": 0, "huber_rerank_idx": 0, "huber_invalid": 0, "huber_losses_rel": m_losses5},
                        "W_mid": {"marginal_s": we_budget, "finite_raw": [True]*5, "finite_rel": [True]*5, "ranking_scores": base5_rscores, "native_top1_idx": 0, "huber_rerank_idx": 0, "huber_invalid": 0, "huber_losses_rel": m_losses5},
                        "Terminal_Opt": {"wall_s": 50.0, "finite_rel": [True]*5, "ranking_scores": base5_rscores, "native_top1_idx": 0, "huber_rerank_idx": 0, "huber_invalid": 0, "huber_losses_rel": m_losses5},
                    }
                pt_p = t_dir / f"{pdb}_{st}_coords.pt"
                torch.save(saved, pt_p)
                sets_rec[st] = {
                    "base_seed": base_seed,
                    "tfg_zero_max_step_parity_all_200": 0.0,
                    "base5_finite_rel": base5_fin, "base5_ranking_scores": base5_rscores, "base5_native_top1_idx": 0,
                    "eqcost_cum_marginal_s": cum_s, "eqcost_finite_rel": eq20_fin, "eqcost_ranking_scores": eq20_rscores,
                    "packets": pkt_meta, "coords_pt": str(pt_p), "coords_pt_sha256": sha256_file(pt_p),
                }
            t_lock = {
                "pdb": pdb, "target_seed_id": tidx, "run_mid_window": True, "max_eqcost_chunks": 4,
                "blind_packets_sha256": sha256_file(bp_p), "topology_sha256": sha256_file(topo_p),
                "n_atoms": n_atoms, "sets": sets_rec,
            }
            (t_dir / f"{pdb}_blind_lock.json").write_text(json.dumps(t_lock))
            lock_targets[pdb] = t_lock

        seal_p = td / "sealed.json"
        seal_p.write_text(json.dumps({"evidentiary_label": "SMOKE", "targets": sealed_targets}))
        pub_p = td / "pub.json"
        pub_p.write_text(json.dumps({"sealed_manifest_sha256": sha256_file(seal_p), "targets": pub_targets}))
        (work / "stage1_blind_lock.json").write_text(json.dumps({"locked_targets_order": list(LOCKED_STAGE1_TARGETS), "run_mid_window": True, "max_eqcost_chunks": 4, "targets": lock_targets}))

        def fake_dockq(nat_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
            st_n = gemmi.read_structure(str(nat_cif))
            cids = [ch.name for ch in st_n[0]]
            full_cm = {c: c for c in cids}
            res = {}
            for item in pred_items:
                tag = item["tag"]
                is_hi = ("W_early_RelV2" in tag) and any(
                    f"{oid}__" in tag for pdb_k in LOCKED_STAGE1_TARGETS
                    for oid, m in sealed_targets[pdb_k]["opaque_to_arm"].items()
                    if m["arm_name"] in ("Clean", "Clean_Plus_RNA_BP")
                )
                q = 0.45 if is_hi else 0.02
                cm_use = dict(full_cm)
                if ("9N9C_nat" in nat_cif.name) and tag.startswith("Base_U_RelV2__u__0"):
                    cm_use["A"], cm_use["B"] = "B", "A"
                res[tag] = {
                    "n_pr_ifaces": 1, "pr_dockq": q, "pr_fnat": (0.8 if is_hi else 0.0),
                    "pr_interfaces": {"P:R": {"DockQ": q, "fnat": (0.8 if is_hi else 0.0), "iRMSD": (1.5 if is_hi else 25.0), "LRMSD": (3.0 if is_hi else 40.0)}},
                    "chain_map": cm_use,
                }
            return res

        def fake_geom(cif_p: Path, rna_sign: float) -> Dict[str, Any]:
            return {"clash_gate_bounded_lt2_zero_lt15": True, "breaks_cn": 0, "breaks_op": 0, "chiral_flips_prot": 0, "chiral_flips_rna": 0, "ring_piercings": 0}

        rep = evaluate_stage1_locked_run(
            work, seal_p, public_summary_path=pub_p, blind_packets_dir=bp_dir, enforce_locked_shas=False,
            dockq_runner=fake_dockq, geom_auditor=fake_geom, sequences_override=seq_override,
        )
        summ = rep["prelocked_summary"]
        # 1) Non-finite Base_U_EqCost_raw[7] -> EqualCost v2 is None (auxiliary_v2_missing_counts['Rerank_EqualCost_Clean']==1), while primary W_early_Clean_fixedTop1 v2_missing==0!
        cbo_u_eq = rep["targets"]["8CBO"]["sets"]["u"]["packets"]["P1"]["Clean"]["Rerank_EqualCost"]
        _require(cbo_u_eq["idx"] == 7 and cbo_u_eq["joint_pass_v2"] is None and cbo_u_eq["geometry"]["raw_base_missing_or_nonfinite"] is True, "idx7 check failed")
        _require(summ["stage1_dev_gate"]["auxiliary_v2_missing_counts"]["Rerank_EqualCost_Clean"] == 1 and summ["stage1_dev_gate"]["v2_missing"] == 0, "aux v2 missing count failed")
        # 2) Budget edge branches k_eq=None (budget=90) and k_over=None (budget=410) both recomputed & handled!
        cbo_u_pn = rep["targets"]["8CBO"]["sets"]["u"]["packets"]["P1"]["PermNull"]["Rerank_EqualCost"]
        zq9_u_ov = rep["targets"]["8ZQ9"]["sets"]["u"]["packets"]["P1"]["Clean"]["Rerank_OverspendSens"]
        _require(cbo_u_pn["status"] == "na_first_chunk_over_budget" and zq9_u_ov["status"] == "na_no_next_chunk", "budget edge status failed")
        # 3) Non-zero 2x2 interaction verified on 9N9C (+0.5 / non-zero) & not_applicable on 8CBO!
        int_9n9c_u = summ["by_target"]["9N9C"]["extra_2x2_rna_proxy"]["sets"]["u"]["interaction_term"]
        _require(int_9n9c_u is not None and int_9n9c_u > 0.0, f"Expected non-zero 9N9C 2x2 interaction, got {int_9n9c_u}")
        _require(summ["by_target"]["8CBO"]["extra_2x2_rna_proxy"]["status"] == "not_applicable", "8CBO 2x2 status wrong")
        # 4) Unified BA1 chain map precedence + homodimer swap + restraint satisfaction + Base_U_per_sample_5!
        cbo_we = rep["targets"]["8CBO"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early"]["fixed_top1"]
        n9_base = rep["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["Base_U_fixedTop1"]
        _require(cbo_we["chain_map_status"] == "complete_dockq_exact_match" and cbo_we["own_restraint_satisfaction"]["satisfaction_rate"] == 1.0, "cbo we check failed")
        _require(n9_base["chain_map_status"] == "complete_dockq_copy_swap_vs_contact" and n9_base["copy_map"]["A"] == "B", "9n9c swap check failed")
        _require(len(rep["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["Base_U_per_sample_5"]["per_sample_dockq"]) == 5, "base5 per-sample missing")
        _require(summ["stage1_dev_gate"]["gate_passed"] is True and summ["stage1_dev_gate"]["v2_added"] == 3, "stage1 dev gate failed")

        # 5) Negative test A: incomplete DockQ chain_map (`{"A": "A"}`) MUST mark primary invalid & fail gate!
        def incomplete_dockq(nat_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
            d = fake_dockq(nat_cif, pred_items)
            for v in d.values():
                v["chain_map"] = {"A": "A"}
            return d
        rep_inc = evaluate_stage1_locked_run(
            work, seal_p, public_summary_path=pub_p, blind_packets_dir=bp_dir, enforce_locked_shas=False,
            dockq_runner=incomplete_dockq, geom_auditor=fake_geom, sequences_override=seq_override,
        )
        _require(rep_inc["prelocked_summary"]["stage1_dev_gate"]["gate_passed"] is False, "Incomplete chain_map must fail Dev Gate!")
        _require(rep_inc["targets"]["8CBO"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early"]["fixed_top1"]["chain_map_status"] == "invalid_dockq_partial_or_incomplete",
                 "Incomplete chain_map status wrong!")

        # 6) Negative test B: tampered sealed manifest (Clean <-> PermNull swap) rejected via public SHA commitment!
        orig_seal_bytes = seal_p.read_bytes()
        try:
            sw = json.loads(orig_seal_bytes)
            for oid, mm in sw["targets"]["9N9C"]["opaque_to_arm"].items():
                if mm["arm_name"] == "Clean":
                    mm["arm_name"] = "PermNull"
                elif mm["arm_name"] == "PermNull":
                    mm["arm_name"] = "Clean"
            seal_p.write_text(json.dumps(sw))
            try:
                evaluate_stage1_locked_run(work, seal_p, public_summary_path=pub_p, blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=fake_dockq, geom_auditor=fake_geom, sequences_override=seq_override)
                raise AssertionError("Tampered sealed manifest must fail!")
            except ValueError as exc:
                _require("Sealed manifest SHA mismatch" in str(exc), f"Unexpected error: {exc}")
        finally:
            seal_p.write_bytes(orig_seal_bytes)

        # 7) Negative test C (ALL 6 Codex #1 §67 lock/index/budget tamperings rejected pre-unblinding!):
        tamper_cases = ["k1_idx19", "missing_fixedpool", "native_neg1", "bad_k9", "bool_idx", "conflict_budget"]
        orig_top = (work / "stage1_blind_lock.json").read_bytes()
        orig_sub = (work / "9N9C" / "9N9C_blind_lock.json").read_bytes()
        tamper_rejected: Dict[str, bool] = {}
        for tc in tamper_cases:
            try:
                t_top = json.loads(orig_top)
                t_sub = json.loads(orig_sub)
                for obj in (t_top["targets"]["9N9C"], t_sub):
                    pm0 = obj["sets"]["u"]["packets"]["pkt_00"]
                    if tc == "k1_idx19":
                        pm0["eqcost_prefix_picks"]["1"]["huber_rerank_idx"] = 19
                    elif tc == "missing_fixedpool":
                        del pm0["fixedpool_base_huber"]
                    elif tc == "native_neg1":
                        pm0["W_early"]["native_top1_idx"] = -1
                    elif tc == "bad_k9":
                        pm0["eqcost_calibration"]["k_eq_chunks"] = 9
                    elif tc == "bool_idx":
                        pm0["W_early"]["native_top1_idx"] = True
                    elif tc == "conflict_budget":
                        pm0["eqcost_calibration"]["k_eq_chunks"] = 4
                        pm0["eqcost_calibration"]["k_overspend_sens_chunks"] = None
                (work / "stage1_blind_lock.json").write_text(json.dumps(t_top))
                (work / "9N9C" / "9N9C_blind_lock.json").write_text(json.dumps(t_sub))
                try:
                    verify_blind_lock_before_unblinding(work, pub_p, blind_packets_dir=bp_dir, enforce_locked_shas=False)
                    raise AssertionError(f"Tamper case {tc} should have failed!")
                except ValueError:
                    tamper_rejected[tc] = True
            finally:
                (work / "stage1_blind_lock.json").write_bytes(orig_top)
                (work / "9N9C" / "9N9C_blind_lock.json").write_bytes(orig_sub)

        # 8) Negative test D: tampered 2x2 single-cell digest MUST fail closed to interaction_term=None (`risk_set_mismatch`)!
        rep_bad22 = json.loads(json.dumps(rep["targets"]))
        rep_bad22["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early"]["fixed_top1"]["unres_union_2x2_pm2"]["risk_set_member_digest16"] = "deadbeef00000000"
        s_bad22 = build_stage1_summary(rep_bad22)
        _require(s_bad22["by_target"]["9N9C"]["extra_2x2_rna_proxy"]["sets"]["u"]["interaction_term"] is None, "Tampered 2x2 digest must null interaction!")
        _require(s_bad22["by_target"]["9N9C"]["extra_2x2_rna_proxy"]["sets"]["u"]["packets"]["P1"]["status"] == "risk_set_mismatch", "Tampered 2x2 status wrong!")

        # 9) Negative test E: missing FixedPool on one packet MUST fail Dev Gate (`all_5_primary_contrasts_complete_fnat=False`)!
        rep_nofp = json.loads(json.dumps(rep["targets"]))
        rep_nofp["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["Rerank_FixedPool"] = {"status": "na_no_valid_candidate", "idx": None, "dockq": None}
        s_nofp = build_stage1_summary(rep_nofp)
        _require(s_nofp["stage1_dev_gate"]["all_5_primary_contrasts_complete_fnat"] is False and s_nofp["stage1_dev_gate"]["gate_passed"] is False,
                 "Missing FixedPool must fail Dev Gate!")

        return {
            "e2e_uid": os.getuid(),
            "e2e_nonfinite_eqcost_raw_idx7_v2_is_none": True,
            "e2e_aux_v2_missing_equalcost_count": summ["stage1_dev_gate"]["auxiliary_v2_missing_counts"]["Rerank_EqualCost_Clean"],
            "e2e_keq_none_status": cbo_u_pn["status"],
            "e2e_kover_none_status": zq9_u_ov["status"],
            "e2e_9N9C_2x2_nonzero_interaction_u": int_9n9c_u,
            "e2e_incomplete_dockq_map_rejected_and_fails_gate": True,
            "e2e_tampered_sealed_manifest_rejected": True,
            "e2e_tampered_2x2_digest_rejected": True,
            "e2e_missing_fixedpool_fails_gate": True,
            "e2e_6_lock_index_budget_tampers_rejected": tamper_rejected,
            "e2e_stage1_dev_gate": summ["stage1_dev_gate"],
            "E2E_ALL_PASS": True,
        }


def run_smoke_test() -> Dict[str, Any]:
    """Full zero-ref `--smoke_test` (unit + Codex #1/#2 counterexamples + REAL BOUND_WORKER + full 3-target E2E) as `nobody`."""
    _reject_optimized_mode()
    out: Dict[str, Any] = {"uid": os.getuid()}

    # Unit 1: Spatial missing native excluded
    ca_c = {1: np.array([0.0, 0.0, 0.0]), 2: np.array([20.0, 0.0, 0.0])}
    c1_c = {10: np.array([25.0, 0.0, 0.0])}
    sp_fn, sp_h = make_spatial_mask_fn(ca_c, c1_c, [np.array([0.0, 0.0, 0.0])], [np.array([0.0, 0.0, 0.0])], radius_A=8.0)
    res_sp = compute_unrestrained_fnat_single_iface({(1, 10), (2, 10), (3, 10)}, {(2, 10)}, sp_fn, sp_h)
    _require(res_sp["kept_denominator"] == 1 and res_sp["spatial_missing_native_excluded"] == 1, "spatial missing failed")
    out["unit_spatial_missing_excluded"] = True

    # Unit 2: Disjoint risk-set member digest & strict bool gate
    keep_all = lambda p, r: (True, False)
    s1 = aggregate_interfaces_dual({"X": compute_unrestrained_fnat_single_iface({(1, 1), (2, 2)}, {(1, 1)}, keep_all, "all")})
    s2 = aggregate_interfaces_dual({"X": compute_unrestrained_fnat_single_iface({(3, 3), (4, 4)}, {(1, 1)}, keep_all, "all")})
    _require(s1["risk_set_member_digest16"] != s2["risk_set_member_digest16"], "disjoint digest collision")
    _require(evaluate_target_dual_v2_gate(None, True, True, True, True, True)["cell"] == "missing", "none gate failed")
    for bad in (float("nan"), "False", 1):
        try:
            evaluate_target_dual_v2_gate(bad, True, True, True, True, True)
            raise AssertionError("Should have raised TypeError")
        except TypeError:
            pass
    out["unit_disjoint_and_strict_bool_pass"] = True

    # Unit 3: EXACT Fraction zero-cancellation counterexample from Codex #1 §67!
    # u: 1/25 - 0/25 = +1/25; v: 2/25 - 3/25 = -1/25 -> exact mean == 0/1 (NOT +5.78e-19!)
    def _mk_agg(rec: int, kept: int = 25) -> Dict[str, Any]:
        nat = {(i, i) for i in range(1, kept + 1)}
        prd = {(i, i) for i in range(1, rec + 1)}
        return aggregate_interfaces_dual({"X": compute_unrestrained_fnat_single_iface(nat, prd, keep_all, "all")})
    du = aggregate_p1_p2_paired_delta(_mk_agg(1), _mk_agg(0), _mk_agg(0), _mk_agg(0))
    dv = aggregate_p1_p2_paired_delta(_mk_agg(2), _mk_agg(3), _mk_agg(0), _mk_agg(0))
    exact_uv = (_parse_frac(du["complete_mean_d_pooled_exact"]) + _parse_frac(dv["complete_mean_d_pooled_exact"])) / Fraction(2, 1)
    _require(exact_uv == Fraction(0, 1) and not (exact_uv > 0), f"Exact cancellation failed: {exact_uv}")
    out["unit_exact_fraction_zero_cancellation"] = {"exact": _frac_to_str(exact_uv), "strict_pos": bool(exact_uv > 0)}

    # Unit 4: Identical Fnat & DockQ hierarchical observed denominators (Codex #2 §65 counterexample!)
    # X misses 1 cell (3 cells=0), Y & Z complete (+0.5 each) -> BOTH endpoints have complete=None, complete_subset=0.5 (2 targets), hier_obs=1/3 (3 targets)!
    f_cells = {(t, st, p): (None if (t == "9N9C" and st == "u" and p == "P1") else (Fraction(0, 1) if t == "9N9C" else Fraction(1, 2)))
               for t in LOCKED_STAGE1_TARGETS for st in ("u", "v") for p in ("P1", "P2")}
    q_cells = {k: (None if v is None else float(v)) for k, v in f_cells.items()}
    hf = _summarize_endpoint_hierarchy(LOCKED_STAGE1_TARGETS, f_cells, is_fraction=True)
    hq = _summarize_endpoint_hierarchy(LOCKED_STAGE1_TARGETS, q_cells, is_fraction=False)
    _require(hf["n_complete_targets"] == hq["n_complete_targets"] == 2 and hf["n_observed_targets"] == hq["n_observed_targets"] == 3, "hierarchy counts diverged")
    _require(hf["complete_macro"] is None and hq["complete_macro"] is None, "complete must be None")
    _require(abs(hf["complete_targets_subset_macro"] - 0.5) < 1e-12 and abs(hq["complete_targets_subset_macro"] - 0.5) < 1e-12, "complete subset wrong")
    _require(abs(hf["hierarchical_observed_macro"] - (1.0 / 3.0)) < 1e-12 and abs(hq["hierarchical_observed_macro"] - (1.0 / 3.0)) < 1e-12, "hier obs wrong")
    out["unit_unified_fnat_dockq_denominators"] = {"n_complete": hf["n_complete_targets"], "n_observed": hf["n_observed_targets"], "missing_cells": hf["missing_cells"]}

    # Unit 5: REAL local BOUND_WORKER subprocess check (`X,Y,Z -> A,B,C`)!
    out["real_bound_worker_smoke"] = _run_real_bound_worker_smoke()

    # Unit 6: Full 3-target synthetic E2E pipeline + all tamper/counterexample tests!
    out["e2e_synthetic_pipeline"] = run_full_e2e_synthetic_smoke_test()
    out["ALL_PASS"] = True
    return out


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--pre_unblind_check", action="store_true", help="Run ONLY strict pre-unblinding barrier (ZERO sealed file reads; executable as nobody!).")
    ap.add_argument("--work_dir", default="")
    ap.add_argument("--sealed_manifest", default=str(C2B / "eval_sealed_2b" / "stage1_sealed_manifest.json"))
    ap.add_argument("--public_summary", default=str(C2B / "stage1_public_packet_summary.json"))
    ap.add_argument("--expected_blind_lock_sha256", default="")
    args = ap.parse_args()

    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return

    _require(bool(args.work_dir), "Pass --smoke_test, --pre_unblind_check --work_dir ..., or --work_dir <stage1_run_dir>")
    exp_lsha = args.expected_blind_lock_sha256.strip() or None
    if args.pre_unblind_check:
        _, _, _, _, audit = verify_blind_lock_before_unblinding(
            Path(args.work_dir),
            Path(args.public_summary),
            enforce_locked_shas=True,
            expected_blind_lock_sha256=exp_lsha,
        )
        print(json.dumps({"uid": os.getuid(), "PRE_UNBLIND_PASS": True, "audit": audit}, indent=2))
        return

    rep = evaluate_stage1_locked_run(
        Path(args.work_dir),
        Path(args.sealed_manifest),
        public_summary_path=Path(args.public_summary),
        expected_blind_lock_sha256=exp_lsha,
    )
    print(f"[STAGE 1 EVAL DONE] wall={rep['eval_wall_s']}s -> {Path(args.work_dir) / 'stage1_eval_report.json'}")


if __name__ == "__main__":
    main()
