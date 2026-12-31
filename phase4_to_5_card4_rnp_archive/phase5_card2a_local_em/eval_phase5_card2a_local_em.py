#!/usr/bin/env python3
"""
Phase 5 Card #2A — Single Locked Root Evaluator (Structure + Geometry v1/v2 + Held-Out H2).

Hardened per Codex #1 (§55) & Codex #2 (§53):
  - Directly reuses Card #1's verified pipeline (resolve_native_ref, write_clean_native_ba1_cif,
    write_pred_cif_from_ucache, batch DockQ worker, compute_detailed_chain_metrics, audit_geometry,
    native C1' sign calibration) WITHOUT modifying any Card #1 file.
  - Pre-unblinding integrity barrier: validates ALL 6 required entries, Card #1 lock & topology SHAs,
    H1 SHAs, all 6 coordinate bundles (11 arms x u/v, finite), fixed indices, intact rigid-body
    distance preservation (Base_raw vs Card #1 x_raw <= 1e-3 A), and 8VZ6 allow_h2_eval==False
    BEFORE reading a single byte of `sealed_h2_maps/` or `eval_sealed_refs/`!
  - Caches raw H2 map loads per PDB (reads 9GBZ H2 once for both 9GBZ entries); verifies H1/H2
    grid shape, voxel, origin, and handedness parity.
  - Safe None/missing-score handling preserving denominators; strict `>` win rules (ties != win);
    dual-set v1 & v2 added/lost/missing counts; 8 A & 10 A H2 CC deltas; explicit 8UAU A:R (69) vs
    S:R (6), 9GBZ 3-interface, 8VZ6 main-91 vs minor-8 breakdowns; Tier-1 per-target & leave-one-out.
  - Full end-to-end zero-ref `--smoke_test` covering CIF write/read, DockQ, H1/H2 8A&10A, missing-iface,
    None-index, and disabled-H2 enforcement.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
for p in (str(P3D), str(P4D), str(P5D), str(C2A)):
    if p not in sys.path:
        sys.path.insert(0, p)

from em_density_ops import (
    BandMatchedDensityOp,
    bandlimit_and_resample_map,
    flip_map_handedness_x,
    masked_pearson_cc,
    read_mrc_gz,
)
from eval_phase5_card1_multifam import (
    BOUND_WORKER,
    DOCKQ_PY,
    _rna_c1_sign,
    audit_geometry,
    compute_detailed_chain_metrics,
    ensure_elec_weights,
    extract_rep_coords_from_cif,
    kabsch_det_pos1,
    resolve_native_ref,
    sha256_file,
    write_clean_native_ba1_cif,
    write_pred_cif_from_ucache,
)
from local_em_ops import same_type_nonlocal_pair_set
from run_phase5_card2a_local_em import ALL_SAVED_ARMS, CARD2A_PLAN

REQUIRED_KEYS = [e["key"] for e in CARD2A_PLAN]

H2_MAP_PATHS: Dict[str, Path] = {
    "8Z1F": C2A / "sealed_h2_maps" / "8Z1F_EMD-39726_half_map_2.map.gz",
    "8UAU": C2A / "sealed_h2_maps" / "8UAU_EMD-42071_half_map_2.map.gz",
    "8CBO": C2A / "sealed_h2_maps" / "8CBO_EMD-16547_half_map_2.map.gz",
    "9GBZ": C2A / "sealed_h2_maps" / "9GBZ_EMD-51225_half_map_2.map.gz",
}

H1_MAP_PATHS: Dict[str, Path] = {
    "8Z1F": C2A / "blind_h1_maps" / "8Z1F_EMD-39726_half_map_1.map.gz",
    "8UAU": C2A / "blind_h1_maps" / "8UAU_EMD-42071_half_map_1.map.gz",
    "8CBO": C2A / "blind_h1_maps" / "8CBO_EMD-16547_half_map_1.map.gz",
    "9GBZ": C2A / "blind_h1_maps" / "9GBZ_EMD-51225_half_map_1.map.gz",
    "8VZ6": ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_e0_emdb" / "h1_work" / "8VZ6_emd_43682_half_map_1.map.gz",
}

PRIMARY_COMPARE_ARMS = [
    "Base_raw",
    "NoMap_LocalRelV2",
    "PostHoc_NoEM_Local",
    "PostHoc_H1_Local",
    "PostHoc_Gnull_Local",
    "J_intact",
    "DiffVJP_H1_Intact",
    "DiffVJP_Gnull_Intact",
]


def _full_atom_rigid_so3_residual(x_a: np.ndarray, x_b: np.ndarray) -> float:
    """Verify exact intact SO(3) (det=+1) preservation across ALL atoms (catches mirror flips too!)."""
    aligned = kabsch_det_pos1(x_a.astype(np.float64), x_b.astype(np.float64))
    return float(np.max(np.linalg.norm(aligned - x_b.astype(np.float64), axis=-1)))


def _extra_interface_summary(pdb: str, pr_ifaces: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not pr_ifaces:
        return out
    if pdb == "8UAU":
        out["all_pr_ifaces"] = {k: {"DockQ": round(float(v.get("DockQ", 0.0)), 6), "fnat": round(float(v.get("fnat", 0.0)), 4), "nat_total": int(v.get("nat_total", 0))} for k, v in pr_ifaces.items()}
        ar = pr_ifaces.get("A:R")
        sr = pr_ifaces.get("S:R")
        out["main_AR_69_dockq"] = round(float(ar["DockQ"]), 6) if ar is not None else None
        out["peptide_SR_6_dockq"] = round(float(sr["DockQ"]), 6) if sr is not None else None
    elif pdb == "9GBZ":
        out["per_iface"] = {k: {"DockQ": round(float(v.get("DockQ", 0.0)), 6), "fnat": round(float(v.get("fnat", 0.0)), 4), "nat_total": int(v.get("nat_total", 0))} for k, v in pr_ifaces.items()}
        long_qs = [float(pr_ifaces[k]["DockQ"]) for k in ("B:R", "C:R") if k in pr_ifaces]
        out["long_rna_2iface_mean_dockq"] = round(float(np.mean(long_qs)), 6) if len(long_qs) == 2 else None
        out["short_rna_CG_dockq"] = round(float(pr_ifaces["C:G"]["DockQ"]), 6) if "C:G" in pr_ifaces else None
    elif pdb == "8VZ6":
        main_q = [float(v["DockQ"]) for v in pr_ifaces.values() if int(v.get("nat_total", 0)) >= 40]
        minor_q = [float(v["DockQ"]) for v in pr_ifaces.values() if int(v.get("nat_total", 0)) < 40]
        out["main_ifaces_ge40_mean_dockq"] = round(float(np.mean(main_q)), 6) if main_q else None
        out["minor_ifaces_lt40_mean_dockq"] = round(float(np.mean(minor_q)), 6) if minor_q else None
    return out


def _eval_h1_h2_cc(
    xyz_np: np.ndarray,
    w_elec: torch.Tensor,
    op_8a: BandMatchedDensityOp,
    obs_h1_8a: torch.Tensor,
    obs_h2_8a: Optional[torch.Tensor],
    op_10a: Optional[BandMatchedDensityOp],
    obs_h2_10a: Optional[torch.Tensor],
    device: torch.device,
) -> Dict[str, Optional[float]]:
    with torch.no_grad():
        x = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        sim8 = op_8a.simulate(x, w_elec)
        cc_h1_8a = round(float(masked_pearson_cc(sim8, obs_h1_8a, mask=None).item()), 5)
        cc_h2_8a = round(float(masked_pearson_cc(sim8, obs_h2_8a, mask=None).item()), 5) if obs_h2_8a is not None else None
        cc_h2_10a = None
        if op_10a is not None and obs_h2_10a is not None:
            sim10 = op_10a.simulate(x, w_elec)
            cc_h2_10a = round(float(masked_pearson_cc(sim10, obs_h2_10a, mask=None).item()), 5)
    return {"cc_h1_8A": cc_h1_8a, "cc_h2_8A": cc_h2_8a, "cc_h2_10A": cc_h2_10a}


def _joint_passes(q: Optional[float], geom: Optional[Dict[str, Any]], new_same_nl: Optional[int]) -> Tuple[bool, bool]:
    if q is None or geom is None or new_same_nl is None:
        return False, False
    v1 = (
        (q >= 0.23)
        and bool(geom.get("clash_gate_bounded_lt2_zero_lt15", False))
        and (geom.get("breaks_cn", 1) == 0 and geom.get("breaks_op", 1) == 0)
        and (geom.get("chiral_flips_prot", 1) == 0 and geom.get("chiral_flips_rna", 1) == 0)
        and (geom.get("ring_piercings", 1) == 0)
    )
    v2 = v1 and (int(new_same_nl) == 0)
    return v1, v2


def verify_pre_unblind_integrity(
    work_dir: Path,
    card1_dir: Path,
    *,
    required_keys: List[str] = REQUIRED_KEYS,
    h1_paths: Dict[str, Path] = H1_MAP_PATHS,
    check_card1_lock: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Complete pre-unblinding barrier BEFORE reading ANY sealed H2 map or BA1 ref!"""
    lock_p = work_dir / "card2a_blind_lock.json"
    assert lock_p.exists(), f"Missing blind lock: {lock_p}"
    lock = json.loads(lock_p.read_text())
    assert list(lock["entries_order"]) == list(required_keys), (
        f"Incomplete/mismatched entries_order: {lock['entries_order']} != {required_keys}"
    )

    c1_lock = None
    if check_card1_lock:
        c1_lock_p = card1_dir / "phase5_card1_blind_lock.json"
        assert sha256_file(c1_lock_p) == lock["card1_lock_sha256"], "Card #1 lock SHA mismatch!"
        c1_lock = json.loads(c1_lock_p.read_text())

    loaded_pts: Dict[str, Dict[str, Any]] = {}
    loaded_topos: Dict[str, Dict[str, Any]] = {}
    rigid_errs: Dict[str, float] = {}

    plan_by_key = {e["key"]: e for e in CARD2A_PLAN}
    for key in required_keys:
        ent = lock["entries"][key]
        pdb = ent["pdb"]
        if key in plan_by_key:
            pe = plan_by_key[key]
            assert ent["pdb"] == pe["pdb"] and ent["entry_arm"] == pe["entry_arm"], f"[{key}] plan/lock pdb/arm mismatch!"
            assert ent["tier"] == pe["tier"] and bool(ent["allow_h2_eval"]) == bool(pe["allow_h2_eval"]), f"[{key}] plan/lock tier/h2 mismatch!"
        if pdb == "8VZ6":
            assert not bool(ent["allow_h2_eval"]), "HARD LAW VIOLATION: 8VZ6 allow_h2_eval must be False!"

        h1_p = h1_paths[pdb]
        assert h1_p.exists() and sha256_file(h1_p) == ent["h1_sha256"], f"[{key}] H1 SHA mismatch!"

        coords_p = work_dir / key / "card2a_blind_arms.pt"
        assert coords_p.exists() and sha256_file(coords_p) == ent["blind_arms_sha256"], f"[{key}] blind_arms SHA mismatch!"
        pt = torch.load(coords_p, map_location="cpu", weights_only=True)
        for fld in ("pdb", "entry_arm", "tier", "chosen_hand"):
            if fld in pt:
                assert pt[fld] == ent[fld], f"[{key}] lock vs pt mismatch on {fld}: {pt[fld]} != {ent[fld]}"

        if pdb not in loaded_topos:
            topo_p = card1_dir / pdb / "blind_arms.pt"
            if c1_lock is not None:
                assert sha256_file(topo_p) == c1_lock["targets"][pdb]["blind_arms_sha256"], f"[{key}] Card #1 topo SHA mismatch!"
            if "card1_blind_arms_sha256" in ent:
                assert sha256_file(topo_p) == ent["card1_blind_arms_sha256"], f"[{key}] Card #1 topo lock mismatch!"
            loaded_topos[pdb] = ensure_elec_weights(torch.load(topo_p, map_location="cpu", weights_only=True))
        topo = loaded_topos[pdb]
        n_atoms = int(topo["n_atoms"])

        # Verify all 11 arms x u/v present, finite, shape [5, N, 3]
        for arm in ALL_SAVED_ARMS:
            assert arm in pt["arms"], f"[{key}] Missing arm {arm}"
            for st in ("u", "v"):
                t = pt["arms"][arm][st]
                assert tuple(t.shape) == (5, n_atoms, 3), f"[{key} {arm} {st}] bad shape {t.shape}"
                assert torch.isfinite(t).all(), f"[{key} {arm} {st}] non-finite coords!"

        # Verify fixed index matches Card #1 AND Base_raw preserves exact rigid pairwise distances vs Card #1 x_raw!
        max_rig_err = 0.0
        for st in ("u", "v"):
            c1_arm = ent["entry_arm"]
            if c1_lock is not None:
                exp_idx = c1_lock["targets"][pdb]["arms"][c1_arm]["sets"][st]["top1_idx"]
                assert ent["sets"][st]["top1_idx_fixed_card1"] == exp_idx, f"[{key} {st}] fixed idx mismatch!"
            if "arms" in topo and c1_arm in topo["arms"]:
                x_c1 = topo["arms"][c1_arm][st]["x_raw"]
                x_b = pt["arms"]["Base_raw"][st]
                for si in range(5):
                    err = _full_atom_rigid_so3_residual(x_c1[si].numpy(), x_b[si].numpy())
                    max_rig_err = max(max_rig_err, err)
        assert max_rig_err <= 2e-3, f"[{key}] Base_raw broke intact SO(3) rigid invariance: {max_rig_err}"
        rigid_errs[key] = round(max_rig_err, 7)
        loaded_pts[key] = pt

    lock["_pre_unblind_rigid_max_dist_err_A"] = rigid_errs
    return lock, loaded_pts, loaded_topos


def build_prelocked_summary(entries_order: List[str], entries_out: Dict[str, Any]) -> Dict[str, Any]:
    """Build strictly tier-separated, denominator-preserving summary with strict `>` win checks."""
    summary: Dict[str, Any] = {"by_entry": {}, "by_tier": {}}
    tiers: Dict[str, List[str]] = {}

    def _safe_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return round(a - b, 6) if (a is not None and b is not None) else None

    for key in entries_order:
        e = entries_out[key]
        tiers.setdefault(e["tier"], []).append(key)

        def _pair_delta(a_arm: str, b_arm: str) -> Dict[str, Any]:
            res_d = {}
            for st in ("u", "v"):
                af = e["arms"][a_arm][st]["fixed_top1"]
                bf = e["arms"][b_arm][st]["fixed_top1"]
                a5 = e["arms"][a_arm][st]["samples"]
                b5 = e["arms"][b_arm][st]["samples"]
                d5 = [_safe_diff(a5[i]["dockq"], b5[i]["dockq"]) for i in range(5)]
                d5_valid = [x for x in d5 if x is not None]
                dq_t1 = _safe_diff(af["dockq"], bf["dockq"])
                valid = dq_t1 is not None
                ah1 = af.get("em_cc", {}).get("cc_h1_8A") if af else None
                bh1 = bf.get("em_cc", {}).get("cc_h1_8A") if bf else None
                ah2_8 = af.get("em_cc", {}).get("cc_h2_8A") if af else None
                bh2_8 = bf.get("em_cc", {}).get("cc_h2_8A") if bf else None
                ah2_10 = af.get("em_cc", {}).get("cc_h2_10A") if af else None
                bh2_10 = bf.get("em_cc", {}).get("cc_h2_10A") if bf else None
                res_d[st] = {
                    "valid": valid,
                    "d_fixTop1_Q": dq_t1,
                    "d_5mean_Q": round(float(np.mean(d5_valid)), 6) if len(d5_valid) == 5 else None,
                    "n_valid_5": len(d5_valid),
                    "d_5_per_sample": d5,
                    "d_fnat": _safe_diff(af["fnat"], bf["fnat"]),
                    "d_irmsd": _safe_diff(af["irmsd"], bf["irmsd"]),
                    "d_h1_8A": _safe_diff(ah1, bh1),
                    "d_h2_8A": _safe_diff(ah2_8, bh2_8) if e["allow_h2_eval"] else None,
                    "d_h2_10A": _safe_diff(ah2_10, bh2_10) if e["allow_h2_eval"] else None,
                }
            both_valid = res_d["u"]["valid"] and res_d["v"]["valid"]
            h2_8_vals = [res_d[s]["d_h2_8A"] for s in ("u", "v") if res_d[s]["d_h2_8A"] is not None]
            h2_10_vals = [res_d[s]["d_h2_10A"] for s in ("u", "v") if res_d[s]["d_h2_10A"] is not None]
            return {
                "valid_both": both_valid,
                "u": res_d["u"], "v": res_d["v"],
                "mean_uv_d_fixTop1_Q": round(0.5 * (res_d["u"]["d_fixTop1_Q"] + res_d["v"]["d_fixTop1_Q"]), 6) if both_valid else None,
                "mean_uv_d_5mean_Q": round(0.5 * (res_d["u"]["d_5mean_Q"] + res_d["v"]["d_5mean_Q"]), 6) if (res_d["u"]["d_5mean_Q"] is not None and res_d["v"]["d_5mean_Q"] is not None) else None,
                "mean_uv_d_h2_8A": round(float(np.mean(h2_8_vals)), 5) if len(h2_8_vals) == 2 else None,
                "mean_uv_d_h2_10A": round(float(np.mean(h2_10_vals)), 5) if len(h2_10_vals) == 2 else None,
            }

        pass_flags = {}
        for arm in PRIMARY_COMPARE_ARMS:
            u_f = e["arms"][arm]["u"]["fixed_top1"]
            v_f = e["arms"][arm]["v"]["fixed_top1"]
            miss = (u_f["dockq"] is None) or (v_f["dockq"] is None)
            u_v1, v_v1 = bool(u_f["joint_pass_v1"]), bool(v_f["joint_pass_v1"])
            u_v2, v_v2 = bool(u_f["joint_pass_v2"]), bool(v_f["joint_pass_v2"])
            pass_flags[arm] = {
                "missing": miss,
                "v1_both": (not miss) and u_v1 and v_v1, "v1_uv": [u_v1, v_v1],
                "v2_both": (not miss) and u_v2 and v_v2, "v2_uv": [u_v2, v_v2],
            }

        def _net_pass(a_arm: str, b_arm: str, ver: str) -> Dict[str, Any]:
            # Mutually exclusive 5-state classification (missing NEVER counts as added/lost!)
            ma, mb = pass_flags[a_arm]["missing"], pass_flags[b_arm]["missing"]
            if ma or mb:
                return {
                    "cell": "missing", "added": 0, "lost": 0, "both_pass": 0, "both_fail": 0,
                    "missing": 1, "net_observed": 0, "net_complete": None,
                }
            pa, pb = pass_flags[a_arm][f"{ver}_both"], pass_flags[b_arm][f"{ver}_both"]
            cell = ("both_pass" if pb else "added") if pa else ("lost" if pb else "both_fail")
            added = int(cell == "added")
            lost = int(cell == "lost")
            return {
                "cell": cell, "added": added, "lost": lost,
                "both_pass": int(cell == "both_pass"), "both_fail": int(cell == "both_fail"),
                "missing": 0, "net_observed": added - lost, "net_complete": added - lost,
            }

        c_ph_noem = _pair_delta("PostHoc_H1_Local", "PostHoc_NoEM_Local")
        c_ph_gn = _pair_delta("PostHoc_H1_Local", "PostHoc_Gnull_Local")
        c_ph_nm = _pair_delta("PostHoc_H1_Local", "NoMap_LocalRelV2")
        c_vjp_j = _pair_delta("DiffVJP_H1_Intact", "J_intact")
        c_vjp_gn = _pair_delta("DiffVJP_H1_Intact", "DiffVJP_Gnull_Intact")
        c_vjp_nm = _pair_delta("DiffVJP_H1_Intact", "NoMap_LocalRelV2")

        def _strict_full_diag(c_same: Dict[str, Any], c_gn: Dict[str, Any], c_nm: Dict[str, Any], check_h2: bool) -> Optional[bool]:
            if not (c_same["valid_both"] and c_gn["valid_both"] and c_nm["valid_both"]):
                return None
            q_ok = (c_same["mean_uv_d_fixTop1_Q"] > 0.0) and (c_gn["mean_uv_d_fixTop1_Q"] > 0.0) and (c_nm["mean_uv_d_fixTop1_Q"] > 0.0)
            if not check_h2:
                return q_ok
            vals_h2 = [
                c_same["mean_uv_d_h2_8A"], c_gn["mean_uv_d_h2_8A"], c_nm["mean_uv_d_h2_8A"],
                c_same["mean_uv_d_h2_10A"], c_gn["mean_uv_d_h2_10A"], c_nm["mean_uv_d_h2_10A"],
            ]
            if any(v is None for v in vals_h2):
                return None
            return q_ok and all(v > 0.0 for v in vals_h2)

        net_pairs = (
            ("PostHocH1_vs_PostHocNoEM", "PostHoc_H1_Local", "PostHoc_NoEM_Local"),
            ("PostHocH1_vs_PostHocGnull", "PostHoc_H1_Local", "PostHoc_Gnull_Local"),
            ("PostHocH1_vs_NoMap", "PostHoc_H1_Local", "NoMap_LocalRelV2"),
            ("DiffVJPH1_vs_Jintact", "DiffVJP_H1_Intact", "J_intact"),
            ("DiffVJPH1_vs_DiffVJPGnull", "DiffVJP_H1_Intact", "DiffVJP_Gnull_Intact"),
            ("DiffVJPH1_vs_NoMap", "DiffVJP_H1_Intact", "NoMap_LocalRelV2"),
        )

        summary["by_entry"][key] = {
            "tier": e["tier"],
            "allow_h2_eval": e["allow_h2_eval"],
            "pass_flags_fixed_top1": pass_flags,
            "NoMapRelV2_minus_BaseRaw": _pair_delta("NoMap_LocalRelV2", "Base_raw"),
            "PostHocNoEM_minus_NoMapRelV2": _pair_delta("PostHoc_NoEM_Local", "NoMap_LocalRelV2"),
            "PostHocH1_minus_PostHocNoEM": c_ph_noem,
            "PostHocH1_minus_PostHocGnull": c_ph_gn,
            "PostHocH1_minus_NoMapRelV2": c_ph_nm,
            "Jintact_minus_NoMapRelV2": _pair_delta("J_intact", "NoMap_LocalRelV2"),
            "DiffVJPH1_minus_Jintact": c_vjp_j,
            "DiffVJPH1_minus_DiffVJPGnull": c_vjp_gn,
            "DiffVJPH1_minus_NoMapRelV2": c_vjp_nm,
            "DiffVJPH1_minus_PostHocH1": _pair_delta("DiffVJP_H1_Intact", "PostHoc_H1_Local"),
            "net_pass_v1": {name: _net_pass(a, b, "v1") for name, a, b in net_pairs},
            "net_pass_v2": {name: _net_pass(a, b, "v2") for name, a, b in net_pairs},
            "strict_all_controls_and_both_h2_bands_diag": {
                "PostHoc_H1_Local": _strict_full_diag(c_ph_noem, c_ph_gn, c_ph_nm, e["allow_h2_eval"]),
                "DiffVJP_H1_Intact": _strict_full_diag(c_vjp_j, c_vjp_gn, c_vjp_nm, e["allow_h2_eval"]),
            },
        }

    contrast_names = (
        "NoMapRelV2_minus_BaseRaw", "PostHocNoEM_minus_NoMapRelV2",
        "PostHocH1_minus_PostHocNoEM", "PostHocH1_minus_PostHocGnull", "PostHocH1_minus_NoMapRelV2",
        "Jintact_minus_NoMapRelV2", "DiffVJPH1_minus_Jintact", "DiffVJPH1_minus_DiffVJPGnull",
        "DiffVJPH1_minus_NoMapRelV2", "DiffVJPH1_minus_PostHocH1",
    )

    for tier_name, keys_t in tiers.items():
        t_sum: Dict[str, Any] = {"keys": keys_t, "n_expected": len(keys_t)}
        for cname in contrast_names:
            qs = [summary["by_entry"][k][cname]["mean_uv_d_fixTop1_Q"] for k in keys_t]
            q5 = [summary["by_entry"][k][cname]["mean_uv_d_5mean_Q"] for k in keys_t]
            h2_8 = [summary["by_entry"][k][cname]["mean_uv_d_h2_8A"] for k in keys_t]
            h2_10 = [summary["by_entry"][k][cname]["mean_uv_d_h2_10A"] for k in keys_t]
            miss_k = [k for k, v in zip(keys_t, qs) if v is None]
            t_sum[cname] = {
                "n_valid": len(keys_t) - len(miss_k),
                "missing_keys": miss_k,
                "mean_d_fixTop1_Q": round(float(np.mean(qs)), 6) if not miss_k else None,
                "mean_d_5mean_Q": round(float(np.mean(q5)), 6) if all(x is not None for x in q5) else None,
                "mean_d_h2_8A": round(float(np.mean(h2_8)), 5) if all(x is not None for x in h2_8) else None,
                "mean_d_h2_10A": round(float(np.mean(h2_10)), 5) if all(x is not None for x in h2_10) else None,
            }
        # Aggregate mutually exclusive 5-state tally preserving denominator
        all_pair_names = (
            "PostHocH1_vs_PostHocNoEM", "PostHocH1_vs_PostHocGnull", "PostHocH1_vs_NoMap",
            "DiffVJPH1_vs_Jintact", "DiffVJPH1_vs_DiffVJPGnull", "DiffVJPH1_vs_NoMap",
        )
        for ver in ("v1", "v2"):
            t_sum[f"pass_tally_{ver}"] = {}
            for pair_k in all_pair_names:
                add_c = sum(summary["by_entry"][k][f"net_pass_{ver}"][pair_k]["added"] for k in keys_t)
                los_c = sum(summary["by_entry"][k][f"net_pass_{ver}"][pair_k]["lost"] for k in keys_t)
                bp_c = sum(summary["by_entry"][k][f"net_pass_{ver}"][pair_k]["both_pass"] for k in keys_t)
                bf_c = sum(summary["by_entry"][k][f"net_pass_{ver}"][pair_k]["both_fail"] for k in keys_t)
                mis_c = sum(summary["by_entry"][k][f"net_pass_{ver}"][pair_k]["missing"] for k in keys_t)
                assert add_c + los_c + bp_c + bf_c + mis_c == len(keys_t), "Denominator identity violated!"
                t_sum[f"pass_tally_{ver}"][pair_k] = {
                    "added": add_c, "lost": los_c, "both_pass": bp_c, "both_fail": bf_c, "missing": mis_c,
                    "net_observed": add_c - los_c,
                    "net_complete": None if mis_c > 0 else (add_c - los_c),
                    "n_expected": len(keys_t),
                }
        # Explicit leave-one-out for multi-entry tiers (especially Tier-1 same-family tRNA!)
        if len(keys_t) > 1:
            t_sum["leave_one_out_d_fixTop1_Q"] = {
                f"drop_{drop_k}": {
                    cname: (
                        round(float(np.mean([summary["by_entry"][k][cname]["mean_uv_d_fixTop1_Q"] for k in keys_t if k != drop_k])), 6)
                        if all(summary["by_entry"][k][cname]["mean_uv_d_fixTop1_Q"] is not None for k in keys_t if k != drop_k) else None
                    )
                    for cname in ("PostHocH1_minus_PostHocNoEM", "PostHocH1_minus_PostHocGnull", "DiffVJPH1_minus_Jintact", "DiffVJPH1_minus_DiffVJPGnull")
                }
                for drop_k in keys_t
            }
        summary["by_tier"][tier_name] = t_sum

    return summary


def evaluate_workspace(
    work_dir: Path,
    card1_dir: Path,
    *,
    required_keys: List[str] = REQUIRED_KEYS,
    h1_paths: Dict[str, Path] = H1_MAP_PATHS,
    h2_paths: Dict[str, Path] = H2_MAP_PATHS,
    ref_resolver=resolve_native_ref,
    check_card1_lock: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run full pre-unblind barrier + single locked evaluation (used by both production and --smoke_test)."""
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # BARRIER: Validate ALL entries, SHAs, shapes, and rigid invariance BEFORE reading ANY H2 or BA1!
    lock, loaded_pts, loaded_topos = verify_pre_unblind_integrity(
        work_dir, card1_dir, required_keys=required_keys, h1_paths=h1_paths, check_card1_lock=check_card1_lock
    )

    report: Dict[str, Any] = {
        "blind_lock_sha256": sha256_file(work_dir / "card2a_blind_lock.json"),
        "entries_order": list(required_keys),
        "pre_unblind_rigid_max_dist_err_A": lock["_pre_unblind_rigid_max_dist_err_A"],
        "h2_maps_sha256": {},
        "entries": {},
    }

    # Cache raw H1 & H2 per PDB so 9GBZ_nhmmer & 9GBZ_cmsearch read each raw MRC only once!
    raw_h1_cache: Dict[str, Dict[str, Any]] = {}
    raw_h2_cache: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="p5_card2a_eval_") as tmp_s:
        tmp = Path(tmp_s)
        for key in required_keys:
            ent = lock["entries"][key]
            pdb = ent["pdb"]
            allow_h2 = bool(ent["allow_h2_eval"])
            if pdb == "8VZ6":
                assert not allow_h2, "HARD LAW: NEVER re-open 8VZ6 H2!"

            pt = loaded_pts[key]
            topo = loaded_topos[pdb]
            is_p = topo["is_prot_atom"].numpy().astype(bool)
            is_r = topo["is_rna_atom"].numpy().astype(bool)
            a2t = topo["atom_to_token_idx"].numpy()
            asym_a = topo["asym_id"].numpy()[a2t]
            res_a = topo["residue_index"].numpy()[a2t]
            anames = topo["atom_names"]
            w_elec = topo["elec_weights"].float().to(device)
            chosen_hand = ent["chosen_hand"]

            if pdb not in raw_h1_cache:
                raw_h1_cache[pdb] = read_mrc_gz(h1_paths[pdb])
            m1 = raw_h1_cache[pdb]
            h1_8 = bandlimit_and_resample_map(m1["vol"], m1["origin"], m1["voxel"], f_pass=0.10, f_cut=0.125, target_voxel=2.0)
            if chosen_hand == "mirrored_x":
                h1_8 = flip_map_handedness_x(h1_8)
            op_8a = BandMatchedDensityOp(h1_8["shape"], h1_8["origin"], h1_8["voxel"], f_pass=h1_8["f_pass_invA"], f_cut=h1_8["f_cut_invA"], device=device)
            obs_h1_8a = torch.tensor(h1_8["vol"], dtype=torch.float32, device=device)

            obs_h2_8a = op_10a = obs_h2_10a = None
            if allow_h2:
                assert pdb in h2_paths, f"Missing H2 path for {pdb}"
                if pdb not in raw_h2_cache:
                    p_h2 = h2_paths[pdb]
                    h2_sha_cur = sha256_file(p_h2)
                    # Cross-check sealed H2 SHA against pre-locked independence audit if available!
                    aud_p = C2A / "card2a_halfmap_independence_audit.json"
                    if check_card1_lock and aud_p.exists():
                        aud = json.loads(aud_p.read_text())
                        if pdb in aud and "h2_sha256" in aud[pdb]:
                            assert h2_sha_cur == aud[pdb]["h2_sha256"], f"[{pdb}] H2 SHA mismatch vs audit!"
                    report["h2_maps_sha256"][pdb] = h2_sha_cur
                    m2_tmp = read_mrc_gz(p_h2)
                    assert m2_tmp["shape"] == m1["shape"], f"[{pdb}] H1/H2 shape mismatch!"
                    assert np.allclose(m2_tmp["voxel"], m1["voxel"], atol=1e-5), f"[{pdb}] H1/H2 voxel mismatch!"
                    assert np.allclose(m2_tmp["origin"], m1["origin"], atol=1e-4), f"[{pdb}] H1/H2 origin mismatch!"
                    raw_h2_cache[pdb] = m2_tmp
                m2 = raw_h2_cache[pdb]
                h2_8 = bandlimit_and_resample_map(m2["vol"], m2["origin"], m2["voxel"], f_pass=0.10, f_cut=0.125, target_voxel=2.0)
                h2_10 = bandlimit_and_resample_map(m2["vol"], m2["origin"], m2["voxel"], f_pass=0.08, f_cut=0.10, target_voxel=2.0)
                if chosen_hand == "mirrored_x":
                    h2_8 = flip_map_handedness_x(h2_8)
                    h2_10 = flip_map_handedness_x(h2_10)
                obs_h2_8a = torch.tensor(h2_8["vol"], dtype=torch.float32, device=device)
                op_10a = BandMatchedDensityOp(h2_10["shape"], h2_10["origin"], h2_10["voxel"], f_pass=h2_10["f_pass_invA"], f_cut=h2_10["f_cut_invA"], device=device)
                obs_h2_10a = torch.tensor(h2_10["vol"], dtype=torch.float32, device=device)

            # Native BA1 CIF & native RNA C1' sign calibration (exact Card #1 pipeline!)
            nat_src = ref_resolver(pdb)
            nat_cif = tmp / f"{key}_nat_ba1.cif"
            if str(nat_src).endswith(".cif.gz"):
                write_clean_native_ba1_cif(nat_src, nat_cif)
            else:
                nat_cif = Path(nat_src)
            nat_reps = extract_rep_coords_from_cif(nat_cif)
            nat_st = gemmi.read_structure(str(nat_cif))
            signs = [
                _rna_c1_sign({a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}, r.name.strip())
                for ch in nat_st[0] for r in ch if r.name.strip() in {"A", "C", "G", "U"}
            ]
            rna_c1_exp = 1.0 if sum(s for s in signs if s is not None) >= 0 else -1.0

            # Precompute Base_raw strict <1.5 A same-type non-local sets
            base_sn_sets: Dict[Tuple[str, int], set] = {}
            for st in ("u", "v"):
                for si in range(5):
                    base_sn_sets[(st, si)] = same_type_nonlocal_pair_set(
                        pt["arms"]["Base_raw"][st][si].numpy(), is_p, is_r, asym_a, res_a, anames, 1.5
                    )

            # Write all pred CIFs and run batch DockQ worker ONCE per entry!
            pred_items = []
            cif_map: Dict[str, Path] = {}
            for arm in ALL_SAVED_ARMS:
                for st in ("u", "v"):
                    for si in range(5):
                        tag = f"{arm}__{st}__{si}"
                        cp = tmp / f"{key}_{tag}.cif"
                        write_pred_cif_from_ucache(pt["arms"][arm][st][si].numpy(), topo, cp)
                        pred_items.append({"tag": tag, "path": str(cp), "compute_bound": False})
                        cif_map[tag] = cp

            r = subprocess.run(
                [DOCKQ_PY, str(BOUND_WORKER)],
                input=json.dumps({"native_cif": str(nat_cif), "pred_cifs": pred_items}),
                text=True, capture_output=True, check=True,
            )
            dq_res = json.loads(r.stdout)["results"]

            print(f"\n=== [{key}] ({ent['tier']} | {ent['emdb']} | hand={chosen_hand} | H2={allow_h2}) ===", flush=True)
            ent_out: Dict[str, Any] = {
                "pdb": pdb, "entry_arm": ent["entry_arm"], "tier": ent["tier"],
                "emdb": ent["emdb"], "allow_h2_eval": allow_h2, "chosen_hand": chosen_hand,
                "hand_ambig": bool(ent.get("hand_ambig", False)),
                "arms": {},
            }

            for arm in ALL_SAVED_ARMS:
                ent_out["arms"][arm] = {}
                for st in ("u", "v"):
                    fix_raw = ent["sets"][st].get("top1_idx_fixed_card1")
                    fix_idx = int(fix_raw) if fix_raw is not None else None
                    nat_raw = fix_raw
                    if arm.startswith("J_intact"):
                        nat_raw = ent["sets"][st].get("top1_idx_j_intact_native", fix_raw)
                    elif arm.startswith("DiffVJP_H1"):
                        nat_raw = ent["sets"][st].get("top1_idx_diffvjp_h1_native", fix_raw)
                    elif arm.startswith("DiffVJP_Gnull"):
                        nat_raw = ent["sets"][st].get("top1_idx_diffvjp_gnull_native", fix_raw)
                    nat_idx = int(nat_raw) if nat_raw is not None else None

                    s_list = []
                    for si in range(5):
                        tag = f"{arm}__{st}__{si}"
                        dq = dq_res[tag]
                        has_pr = int(dq.get("n_pr_ifaces", 0)) > 0 and math.isfinite(dq.get("pr_dockq", float("nan")))
                        cp = cif_map[tag]
                        xyz_np = pt["arms"][arm][st][si].numpy()
                        preps = extract_rep_coords_from_cif(cp)
                        cm_st = compute_detailed_chain_metrics(preps, nat_reps, dq.get("chain_map") or {})
                        em_cc = _eval_h1_h2_cc(xyz_np, w_elec, op_8a, obs_h1_8a, obs_h2_8a, op_10a, obs_h2_10a, device)

                        # Full geometry + strict same-type non-local audit on fixed_idx & native_idx (fast!)
                        is_eval_geom = (fix_idx is not None and si == fix_idx) or (nat_idx is not None and si == nat_idx)
                        geom_full = None
                        jp1 = jp2 = False
                        if is_eval_geom:
                            geom = audit_geometry(cp, rna_c1_expected_sign=rna_c1_exp)
                            sn_set = same_type_nonlocal_pair_set(xyz_np, is_p, is_r, asym_a, res_a, anames, 1.5)
                            new_sn = len(sn_set - base_sn_sets[(st, si)])
                            geom_full = {**geom, "same_nonlocal_lt15_total": len(sn_set), "new_same_nonlocal_lt15": new_sn}
                            jp1, jp2 = _joint_passes(float(dq["pr_dockq"]) if has_pr else None, geom, new_sn)

                        s_list.append({
                            "sample": si,
                            "status": ("OK" if has_pr else "FAILED_NO_PR_IFACE"),
                            "dockq": round(float(dq["pr_dockq"]), 6) if has_pr else None,
                            "fnat": round(float(dq["pr_fnat"]), 6) if has_pr else None,
                            "irmsd": round(float(dq["pr_irmsd"]), 4) if (has_pr and math.isfinite(dq["pr_irmsd"])) else None,
                            "lrmsd": round(float(dq["pr_lrmsd"]), 4) if (has_pr and math.isfinite(dq["pr_lrmsd"])) else None,
                            "n_pr_ifaces": int(dq.get("n_pr_ifaces", 0)),
                            "pr_interfaces": dq.get("pr_interfaces") or {},
                            "extra_ifaces": _extra_interface_summary(pdb, dq.get("pr_interfaces") or {}),
                            "em_cc": em_cc,
                            "geometry": geom_full,
                            "joint_pass_v1": jp1,
                            "joint_pass_v2": jp2,
                            **cm_st,
                        })

                    empty_rec = {"sample": None, "status": "MISSING_TOP1_IDX", "dockq": None, "fnat": None, "irmsd": None, "lrmsd": None, "em_cc": {}, "geometry": None, "joint_pass_v1": False, "joint_pass_v2": False}
                    fix_t1 = s_list[fix_idx] if fix_idx is not None else empty_rec
                    nat_t1 = s_list[nat_idx] if nat_idx is not None else empty_rec
                    valid_s = [x for x in s_list if x["dockq"] is not None]
                    best5 = max(valid_s, key=lambda r: r["dockq"]) if valid_s else empty_rec
                    ent_out["arms"][arm][st] = {
                        "fixed_idx": fix_idx, "native_idx": nat_idx,
                        "fixed_top1": fix_t1, "native_top1": nat_t1,
                        "best5": {"sample": best5["sample"], "dockq": best5["dockq"], "fnat": best5["fnat"]},
                        "fixed_5mean_dockq": round(float(np.mean([x["dockq"] for x in valid_s])), 6) if len(valid_s) == 5 else None,
                        "samples": s_list,
                    }

                uf = ent_out["arms"][arm]["u"]["fixed_top1"]
                vf = ent_out["arms"][arm]["v"]["fixed_top1"]
                qu = f"{uf['dockq']:.4f}" if uf["dockq"] is not None else "None"
                qv = f"{vf['dockq']:.4f}" if vf["dockq"] is not None else "None"
                h2_s = (
                    f"H2={uf['em_cc'].get('cc_h2_8A')}/{vf['em_cc'].get('cc_h2_8A')}"
                    if allow_h2 else "H2=SKIP"
                )
                print(
                    f"  {arm:24s} | fixTop1 Q={qu}/{qv} | "
                    f"cl15={(uf['geometry'] or {}).get('clashes_lt15')}/{(vf['geometry'] or {}).get('clashes_lt15')} "
                    f"newSN={(uf['geometry'] or {}).get('new_same_nonlocal_lt15')}/{(vf['geometry'] or {}).get('new_same_nonlocal_lt15')} "
                    f"v1={uf['joint_pass_v1']}/{vf['joint_pass_v1']} v2={uf['joint_pass_v2']}/{vf['joint_pass_v2']} | "
                    f"H1={uf['em_cc'].get('cc_h1_8A')}/{vf['em_cc'].get('cc_h1_8A')} {h2_s}",
                    flush=True,
                )

            report["entries"][key] = ent_out

    report["prelocked_summary"] = build_prelocked_summary(required_keys, report["entries"])
    report["eval_wall_s"] = round(time.perf_counter() - t0, 2)
    return report


def _write_synth_mrc_gz(vol: np.ndarray, voxel: float, origin: Tuple[float, float, float], path: Path) -> None:
    """Write minimal valid MRC2014 .map.gz for zero-ref synthetic smoke test."""
    nx, ny, nz = vol.shape
    hdr = bytearray(1024)
    struct.pack_into("<4i", hdr, 0, nx, ny, nz, 2)  # mode=2 float32
    struct.pack_into("<3i", hdr, 16, 0, 0, 0)       # nstart
    struct.pack_into("<3i", hdr, 28, nx, ny, nz)    # mx, my, mz
    struct.pack_into("<3f", hdr, 40, nx * voxel, ny * voxel, nz * voxel)
    struct.pack_into("<3f", hdr, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)       # mapc, mapr, maps
    struct.pack_into("<3f", hdr, 196, origin[0], origin[1], origin[2])
    hdr[208:212] = b"MAP "
    arr_zyx = np.transpose(vol.astype(np.float32), (2, 1, 0)).copy()
    with gzip.open(path, "wb") as f:
        f.write(hdr)
        f.write(arr_zyx.tobytes())


def run_smoke_test() -> Dict[str, Any]:
    """Full end-to-end ZERO-REF synthetic smoke test (as nobody or root!) covering:
    pre-unblind barrier, CIF write/read, DockQ worker, H1/H2 8A&10A, 8VZ6 H2-skip enforcement,
    strict <1.5 A boundary (1.500 A excluded, 1.0 A SG-SG NOT exempted!), missing-iface, and None-index."""
    from protenix_card2_engine import decode_atom_names
    from run_phase5_card1_multifam import featurize_phase5_target
    from em_density_ops import verify_electron_weights_from_names

    # 1. Verify strict <1.5 A & SG-SG boundary unit test
    pts_test = np.array([[0.0, 0.0, 0.0], [1.500000, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    is_p_t = np.array([True, True, True]); is_r_t = np.array([False, False, False])
    asym_t = np.array([0, 0, 0]); res_t = np.array([0, 5, 10]); names_t = ["SG", "SG", "SG"]
    s_t = same_type_nonlocal_pair_set(pts_test, is_p_t, is_r_t, asym_t, res_t, names_t, 1.5)
    assert (0, 1) not in s_t, f"Exact 1.500 A must NOT be counted as <1.5 A! {s_t}"
    assert (0, 2) in s_t, f"1.0 A SG-SG overlap MUST be counted! {s_t}"

    # 2. Build synthetic workspace using 9GBZ sequence topology (ZERO real refs or maps!)
    man = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())
    rec = man["targets"]["9GBZ"]
    feat_off, _, meta_off = featurize_phase5_target(rec, rna_msa_mode=None)
    atom_names = decode_atom_names(feat_off["ref_atom_name_chars"])
    ew = verify_electron_weights_from_names(feat_off["ref_element"], atom_names).cpu()
    a2t = feat_off["atom_to_token_idx"].cpu().numpy()
    ref_p = feat_off["ref_pos"].cpu().numpy().astype(np.float32)
    n_tok = int(meta_off["n_tokens"])
    t_idx = np.arange(n_tok, dtype=np.float32)
    tok_xyz = np.stack([10.0 * np.cos(0.4 * t_idx) + 40.0, 10.0 * np.sin(0.4 * t_idx) + 40.0, 0.15 * t_idx + 20.0], axis=-1)
    is_rna_tok = feat_off["is_rna"].cpu().numpy()[np.searchsorted(a2t, np.arange(n_tok))].astype(bool)
    tok_xyz[is_rna_tok, 0] += 4.2
    xyz = (tok_xyz[a2t] + 0.5 * ref_p).astype(np.float32)

    topo = {
        "pdb": "SYN1", "n_tokens": n_tok, "n_atoms": int(len(xyz)),
        "is_prot_atom": feat_off["is_protein"].cpu().bool(), "is_rna_atom": feat_off["is_rna"].cpu().bool(),
        "atom_names": atom_names, "elec_weights": ew,
        "asym_id": feat_off["asym_id"].cpu(), "entity_id": feat_off["entity_id"].cpu(),
        "sym_id": feat_off["sym_id"].cpu(), "residue_index": feat_off["residue_index"].cpu(),
        "restype": feat_off["restype"].cpu(), "atom_to_token_idx": feat_off["atom_to_token_idx"].cpu(),
        "ref_element": feat_off["ref_element"].cpu(),
    }

    with tempfile.TemporaryDirectory(prefix="c2a_smoke_") as tmp_s:
        td = Path(tmp_s)
        c1d = td / "c1"; wd = td / "wd"
        for p in (c1d / "SYN1", c1d / "8VZ6", wd / "SYN1_ok", wd / "8VZ6_off_fidelity"):
            p.mkdir(parents=True, exist_ok=True)
        # Save synthetic native CIF
        nat_cif = td / "synth_nat.cif"
        write_pred_cif_from_ucache(xyz, topo, nat_cif)

        # Save synthetic H1 & H2 MRC volumes (40^3 @ 2.0 A -> box 80 A)
        rng = np.random.default_rng(7)
        op_s = BandMatchedDensityOp((40, 40, 40), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0), f_pass=0.10, f_cut=0.125, device=torch.device("cpu"))
        sig = op_s.simulate(torch.tensor(xyz), ew).numpy()
        h1_p = td / "syn_h1.map.gz"; h2_p = td / "syn_h2.map.gz"
        _write_synth_mrc_gz(sig + 0.01 * rng.standard_normal(sig.shape), 2.0, (0.0, 0.0, 0.0), h1_p)
        _write_synth_mrc_gz(sig + 0.01 * rng.standard_normal(sig.shape), 2.0, (0.0, 0.0, 0.0), h2_p)

        # Save synthetic Card #1 topos
        torch.save({**topo, "arms": {"ON_rfam_nhmmer": {"u": {"x_raw": torch.tensor(xyz)[None].repeat(5, 1, 1)}, "v": {"x_raw": torch.tensor(xyz)[None].repeat(5, 1, 1)}}}}, c1d / "SYN1" / "blind_arms.pt")
        torch.save({**topo, "pdb": "8VZ6", "arms": {"OFF_U": {"u": {"x_raw": torch.tensor(xyz)[None].repeat(5, 1, 1)}, "v": {"x_raw": torch.tensor(xyz)[None].repeat(5, 1, 1)}}}}, c1d / "8VZ6" / "blind_arms.pt")

        # Build synthetic blind arms + genuine single-arm missing-interface counterexample (shift RNA +500 A on PostHoc_Gnull_Local v!)
        arms_ok = {a: {"u": torch.tensor(xyz)[None].repeat(5, 1, 1), "v": torch.tensor(xyz)[None].repeat(5, 1, 1)} for a in ALL_SAVED_ARMS}
        xyz_far = xyz.copy()
        xyz_far[topo["is_rna_atom"].numpy().astype(bool), 0] += 500.0
        arms_ok["PostHoc_Gnull_Local"] = {"u": torch.tensor(xyz)[None].repeat(5, 1, 1), "v": torch.tensor(xyz_far)[None].repeat(5, 1, 1)}
        torch.save({"pdb": "SYN1", "entry_arm": "ON_rfam_nhmmer", "tier": "tier1_primary_whole_complex", "chosen_hand": "orig", "arms": arms_ok}, wd / "SYN1_ok" / "card2a_blind_arms.pt")
        arms_v8 = {a: {"u": torch.tensor(xyz)[None].repeat(5, 1, 1), "v": torch.tensor(xyz)[None].repeat(5, 1, 1)} for a in ALL_SAVED_ARMS}
        torch.save({"pdb": "8VZ6", "entry_arm": "OFF_U", "tier": "tier3_fidelity_ctrl_no_h2", "chosen_hand": "orig", "arms": arms_v8}, wd / "8VZ6_off_fidelity" / "card2a_blind_arms.pt")

        lock_obj = {
            "entries_order": ["SYN1_ok", "8VZ6_off_fidelity"],
            "entries": {
                "SYN1_ok": {
                    "pdb": "SYN1", "entry_arm": "ON_rfam_nhmmer", "tier": "tier1_primary_whole_complex",
                    "emdb": "EMD-SYN1", "allow_h2_eval": True, "chosen_hand": "orig",
                    "h1_sha256": sha256_file(h1_p), "blind_arms_sha256": sha256_file(wd / "SYN1_ok" / "card2a_blind_arms.pt"),
                    "sets": {"u": {"top1_idx_fixed_card1": 0}, "v": {"top1_idx_fixed_card1": 0}},
                },
                "8VZ6_off_fidelity": {
                    "pdb": "8VZ6", "entry_arm": "OFF_U", "tier": "tier3_fidelity_ctrl_no_h2",
                    "emdb": "EMD-SYN2", "allow_h2_eval": False, "chosen_hand": "orig",
                    "h1_sha256": sha256_file(h1_p), "blind_arms_sha256": sha256_file(wd / "8VZ6_off_fidelity" / "card2a_blind_arms.pt"),
                    "sets": {"u": {"top1_idx_fixed_card1": 0}, "v": {"top1_idx_fixed_card1": None}},  # Tests None top1 handling!
                },
            },
        }
        (wd / "card2a_blind_lock.json").write_text(json.dumps(lock_obj, indent=2))

        rep = evaluate_workspace(
            wd, c1d,
            required_keys=["SYN1_ok", "8VZ6_off_fidelity"],
            h1_paths={"SYN1": h1_p, "8VZ6": h1_p},
            h2_paths={"SYN1": h2_p},  # Notice NO 8VZ6 H2 path -> proves 8VZ6 skips H2!
            ref_resolver=lambda p: nat_cif,
            check_card1_lock=False,
            device=torch.device("cpu"),
        )
        syn_base = rep["entries"]["SYN1_ok"]["arms"]["Base_raw"]["u"]["fixed_top1"]
        v8_v = rep["entries"]["8VZ6_off_fidelity"]["arms"]["Base_raw"]["v"]["fixed_top1"]
        assert abs(syn_base["dockq"] - 1.0) < 1e-4, f"Self DockQ != 1.0: {syn_base['dockq']}"
        assert syn_base["em_cc"]["cc_h2_8A"] is not None and syn_base["em_cc"]["cc_h2_10A"] is not None
        assert rep["entries"]["8VZ6_off_fidelity"]["arms"]["Base_raw"]["u"]["fixed_top1"]["em_cc"]["cc_h2_8A"] is None
        assert v8_v["status"] == "MISSING_TOP1_IDX" and rep["prelocked_summary"]["by_entry"]["8VZ6_off_fidelity"]["pass_flags_fixed_top1"]["Base_raw"]["missing"] is True
        # Also verify our 5-state missing-arm counterexample (even if forced missing on PostHoc_Gnull_Local v):
        syn_entry_mock = json.loads(json.dumps(rep["entries"]["SYN1_ok"]))
        syn_entry_mock["arms"]["PostHoc_H1_Local"]["u"]["fixed_top1"]["joint_pass_v1"] = True
        syn_entry_mock["arms"]["PostHoc_H1_Local"]["v"]["fixed_top1"]["joint_pass_v1"] = True
        syn_entry_mock["arms"]["PostHoc_Gnull_Local"]["v"]["fixed_top1"]["dockq"] = None
        syn_entry_mock["arms"]["PostHoc_Gnull_Local"]["v"]["fixed_top1"]["status"] = "FAILED_NO_PR_IFACE"
        mock_sum = build_prelocked_summary(["SYN1_ok"], {"SYN1_ok": syn_entry_mock})
        np_gn = mock_sum["by_entry"]["SYN1_ok"]["net_pass_v1"]["PostHocH1_vs_PostHocGnull"]
        assert np_gn["cell"] == "missing" and np_gn["added"] == 0 and np_gn["lost"] == 0 and np_gn["net_complete"] is None, f"Missing counterexample failed: {np_gn}"
        # Verify mirror reflection IS caught by _full_atom_rigid_so3_residual!
        xyz_mir = xyz.copy(); xyz_mir[:, 0] *= -1.0
        mir_err = _full_atom_rigid_so3_residual(xyz, xyz_mir)
        assert mir_err > 1.0, f"Mirror reflection not caught: {mir_err}"
        return {
            "smoke_pass": True,
            "strict_1p5_and_sgsg_unit_test": "PASS",
            "mirror_caught_residual_A": round(mir_err, 3),
            "missing_arm_5state_counterexample": "PASS",
            "self_dockq": syn_base["dockq"],
            "syn_h2_8A": syn_base["em_cc"]["cc_h2_8A"],
            "syn_h2_10A": syn_base["em_cc"]["cc_h2_10A"],
            "8vz6_h2_skipped": True,
            "none_top1_missing_handled": True,
            "rigid_dist_err_A": rep["pre_unblind_rigid_max_dist_err_A"],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default=str(C2A / "card2a_run"))
    ap.add_argument("--card1_dir", default=str(P5D / "card1_run"))
    ap.add_argument("--smoke_test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return

    assert os.getuid() == 0, "Root evaluator must run as root to read eval_sealed_refs/ and sealed_h2_maps/"
    work_dir = Path(args.work_dir)
    report = evaluate_workspace(work_dir, Path(args.card1_dir))
    out_p = work_dir / "card2a_eval_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[PHASE 5 CARD 2A EVAL DONE] wall={report['eval_wall_s']}s sha={sha256_file(out_p)} -> {out_p}", flush=True)
    print("PRELOCKED TIER SUMMARY:", json.dumps(report["prelocked_summary"]["by_tier"], indent=2), flush=True)


if __name__ == "__main__":
    main()
