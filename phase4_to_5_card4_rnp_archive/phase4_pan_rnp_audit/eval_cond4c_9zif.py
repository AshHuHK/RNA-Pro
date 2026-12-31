#!/usr/bin/env python3
"""
Phase 4 — Conditional 4C Post-Lock Root Evaluator (9ZIF Single-Switch RNA MSA Mechanistic Case).

Reads frozen `cond4c_blind_lock.json` + `cond4c_blind_coords.pt` ONCE as root (never modifies blind files).
Hardened per Codex #1 (§41) & Codex #2 (§39):
  - Correct SEALED_MANIFEST lookup: sm["asm1_refs"]["9zif_asm1"]["path"].
  - Exact extract_rep_coords_from_cif dict handling + gemmi alignment + explicit Kabsch RMSD.
  - Full geometry audit: intergroup clashes (<2.0 / <1.5 A), backbone breaks (C-N / O3'-P),
    protein CA chirality, RNA ribose C1' chirality (reference-sign checked against native!),
    and intra-/cross-residue covalent bonds (including C(t)-N(t+1) & O3'(t)-P(t+1)) ring piercing.
  - Pre-registered 4C criteria: bounded <2.0 A clashes (<= max(50, floor(0.03*min_group))) AND ZERO severe <1.5 A
    PR clashes wired directly into interface recovery; missing geometry NEVER counts as improvement!
  - Full contrast decomposition: ON-OFF (U), R-U (OFF & ON separately), interaction, fixed-index paired,
    selector-shift, and joint_change_only (ON_R vs OFF_U).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
SEALED_MANIFEST = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "eval_sealed" / "sealed_evaluator_manifest.json"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
BOUND_WORKER = P4D / "phase4b_bound_worker.py"

for p in (str(P3D), str(P4D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_final_locked_once import compute_lddt_pair, extract_rep_coords_from_cif, kabsch_det_pos1
from eval_stage_a_gate_only import sha256_file, write_clean_native_ba1_cif, write_pred_cif_from_ucache
from phase4_regression_tests import segment_intersects_convex_ring, signed_tetrahedral_volume

AROM_RINGS = {
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [["CG", "CD1", "NE1", "CE2", "CD2"], ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]],
    "A": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "G": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "C": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
    "U": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
}


def compute_matched_chain_metrics(pred_reps: dict, nat_reps: dict, chain_map: Dict[str, str]) -> Dict[str, Optional[float]]:
    """Compute per-group lDDT and Kabsch RMSD using exact gemmi sequence alignment (fixes dict/tuple/RMSD bugs)."""
    p_lddts, r_lddts, p_rmsds, r_rmsds = [], [], [], []
    for k, v in chain_map.items():
        if k in nat_reps and v in pred_reps:
            nc, pc = nat_reps[k], pred_reps[v]
        elif v in nat_reps and k in pred_reps:
            nc, pc = nat_reps[v], pred_reps[k]
        else:
            continue
        if nc["type"] != pc["type"]:
            continue
        ns, ps = nc["rnames"], pc["rnames"]
        aln = gemmi.align_string_sequences(ns, ps, [])
        ni = pi = 0
        n_idx, p_idx = [], []
        for num_s, op in re.findall(r"(\d+)([MID])", aln.cigar_str()):
            ln = int(num_s)
            if op == "M":
                for _ in range(ln):
                    if ni < len(ns) and pi < len(ps):
                        n_idx.append(ni)
                        p_idx.append(pi)
                    ni += 1
                    pi += 1
            elif op == "I":
                ni += ln
            elif op == "D":
                pi += ln
        if len(n_idx) < 4:
            continue
        npts = nc["pts"][n_idx]
        ppts = pc["pts"][p_idx]
        ld = float(compute_lddt_pair(ppts, npts))
        aligned = kabsch_det_pos1(ppts, npts)
        rm = float(np.sqrt(np.mean(np.sum((aligned - npts) ** 2, axis=-1))))
        if nc["type"] == "PROT":
            p_lddts.append(ld)
            p_rmsds.append(rm)
        else:
            r_lddts.append(ld)
            r_rmsds.append(rm)
    return {
        "prot_lddt": round(float(np.mean(p_lddts)), 4) if p_lddts else None,
        "prot_rmsd_A": round(float(np.mean(p_rmsds)), 3) if p_rmsds else None,
        "rna_lddt": round(float(np.mean(r_lddts)), 4) if r_lddts else None,
        "rna_rmsd_A": round(float(np.mean(r_rmsds)), 3) if r_rmsds else None,
    }


def _rna_c1_sign(amap: Dict[str, np.ndarray], rname: str) -> Optional[float]:
    n_atom = "N9" if rname in ("A", "G") else "N1"
    if all(k in amap for k in ("C1'", "O4'", "C2'", n_atom)):
        v = signed_tetrahedral_volume(amap["C1'"], amap["O4'"], amap["C2'"], amap[n_atom])
        if abs(v) > 1e-4:
            return 1.0 if v > 0.0 else -1.0
    return None


def audit_geometry(cif_path: Path, rna_c1_expected_sign: Optional[float] = None) -> Dict[str, Any]:
    st = gemmi.read_structure(str(cif_path))
    m = st[0]
    prot_atoms, rna_atoms = [], []
    breaks_cn = breaks_op = 0
    prot_chiral_flips = rna_chiral_flips = 0
    rings: List[Tuple[str, int, str, np.ndarray]] = []
    bonds: List[Tuple[str, Tuple[int, int], np.ndarray, np.ndarray]] = []

    for ch in m:
        res_list = list(ch)
        is_rna = any(r.name.strip() in {"A", "C", "G", "U"} for r in res_list)
        prev_c = prev_o3 = None
        prev_seq = None
        for r in res_list:
            rn = r.name.strip()
            rseq = int(r.seqid.num)
            amap = {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) for a in r}
            if is_rna:
                rna_atoms.extend(amap.values())
                if prev_o3 is not None and "P" in amap:
                    dist = float(np.linalg.norm(amap["P"] - prev_o3))
                    if dist > 2.2:
                        breaks_op += 1
                    elif 0.8 <= dist <= 2.2:
                        bonds.append((ch.name, (prev_seq, rseq), prev_o3, amap["P"]))
                prev_o3 = amap.get("O3'")
                if rna_c1_expected_sign is not None:
                    sgn = _rna_c1_sign(amap, rn)
                    if sgn is not None and sgn != rna_c1_expected_sign:
                        rna_chiral_flips += 1
            else:
                prot_atoms.extend(amap.values())
                if prev_c is not None and "N" in amap:
                    dist = float(np.linalg.norm(amap["N"] - prev_c))
                    if dist > 2.0:
                        breaks_cn += 1
                    elif 0.8 <= dist <= 2.0:
                        bonds.append((ch.name, (prev_seq, rseq), prev_c, amap["N"]))
                prev_c = amap.get("C")
                if rn != "GLY" and all(k in amap for k in ("N", "CA", "C", "CB")):
                    vol = signed_tetrahedral_volume(amap["CA"], amap["N"], amap["C"], amap["CB"])
                    if vol <= 0.0:
                        prot_chiral_flips += 1
            prev_seq = rseq
            for rnames in AROM_RINGS.get(rn, []):
                if all(k in amap for k in rnames):
                    rings.append((ch.name, rseq, rn, np.asarray([amap[k] for k in rnames])))
            for k1, k2 in (("CA", "CB"), ("C1'", "N9"), ("C1'", "N1"), ("C", "N"), ("O3'", "P")):
                if k1 in amap and k2 in amap:
                    p0, p1 = amap[k1], amap[k2]
                    if 0.8 <= float(np.linalg.norm(p1 - p0)) <= 1.9:
                        bonds.append((ch.name, (rseq, rseq), p0, p1))

    if prot_atoms and rna_atoms:
        p_arr = np.asarray(prot_atoms, dtype=np.float64)
        r_arr = np.asarray(rna_atoms, dtype=np.float64)
        tp, tr = cKDTree(p_arr), cKDTree(r_arr)
        clashes_20 = int(sum(len(x) for x in tp.query_ball_tree(tr, r=2.0)))
        clashes_15 = int(sum(len(x) for x in tp.query_ball_tree(tr, r=1.5)))
        clash_cap_lt2 = max(50, int(0.03 * min(len(p_arr), len(r_arr))))
    else:
        clashes_20 = clashes_15 = 0
        clash_cap_lt2 = 50

    piercings = 0
    for rc, rseq, _, rpts in rings:
        rmn, rmx = rpts.min(axis=0) - 0.1, rpts.max(axis=0) + 0.1
        for bc, bseqs, p0, p1 in bonds:
            if bc == rc and (rseq in bseqs):
                continue
            bmn, bmx = np.minimum(p0, p1), np.maximum(p0, p1)
            if np.any(bmx < rmn) or np.any(bmn > rmx):
                continue
            if segment_intersects_convex_ring(p0, p1, rpts):
                piercings += 1

    return {
        "clashes_lt2": clashes_20,
        "clashes_lt15": clashes_15,
        "clash_cap_lt2": clash_cap_lt2,
        "breaks_cn": breaks_cn,
        "breaks_op": breaks_op,
        "chiral_flips_prot": prot_chiral_flips,
        "chiral_flips_rna": rna_chiral_flips,
        "ring_piercings": piercings,
        "clash_gate_bounded_lt2_zero_lt15": bool(clashes_20 <= clash_cap_lt2 and clashes_15 == 0),
    }


def compute_criteria_and_contrasts(arms: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Pure function (unit-testable!) computing all contrasts and strict pre-registered 4C criteria."""
    u_off, u_on = arms["OFF_U"], arms["ON_U"]
    r_off, r_on = arms["OFF_Rsplit_hard"], arms["ON_Rsplit_hard"]

    contrasts: Dict[str, Any] = {}
    fold_checks: Dict[str, Any] = {}
    iface_checks: Dict[str, bool] = {}

    for s in ("u", "v"):
        off_u_s, on_u_s = u_off[s]["samples"], u_on[s]["samples"]
        t_ou, t_or, t_nu, t_nr = u_off[s]["top1"], r_off[s]["top1"], u_on[s]["top1"], r_on[s]["top1"]
        g0, g1 = t_ou.get("geometry"), t_nu.get("geometry")

        # Fold-improvement check (missing geometry NEVER counts as improvement!)
        if g0 is None or g1 is None or t_ou["rna_lddt"] is None or t_nu["rna_lddt"] is None or t_ou["prot_lddt"] is None or t_nu["prot_lddt"] is None:
            fold_checks[s] = {"pass": False, "reason": "missing_metrics_or_geometry"}
        else:
            dr = t_nu["rna_lddt"] - t_ou["rna_lddt"]
            dp = t_nu["prot_lddt"] - t_ou["prot_lddt"]
            r_drop = (t_nu["rna_rmsd_A"] is not None and t_ou["rna_rmsd_A"] is not None and t_nu["rna_rmsd_A"] < t_ou["rna_rmsd_A"])
            no_new_defects = (
                g1["breaks_cn"] <= g0["breaks_cn"]
                and g1["breaks_op"] <= g0["breaks_op"]
                and g1["chiral_flips_prot"] <= g0["chiral_flips_prot"]
                and g1["chiral_flips_rna"] <= g0["chiral_flips_rna"]
                and g1["ring_piercings"] <= g0["ring_piercings"]
            )
            fold_checks[s] = {
                "d_rna_lddt": round(dr, 4),
                "d_prot_lddt": round(dp, 4),
                "rna_rmsd_dropped": bool(r_drop),
                "no_new_defects": bool(no_new_defects),
                "pass": bool(dr >= 0.05 and r_drop and dp >= -0.02 and no_new_defects),
            }

        # Interface recovery check: requires Q>=0.23, Fnat strictly up, iRMSD down, AND bounded <2A + ZERO severe <1.5A clashes!
        for nm, a in (("ON_U", t_nu), ("ON_Rsplit_hard", t_nr)):
            ga = a.get("geometry")
            clash_ok = (ga is not None) and bool(ga.get("clash_gate_bounded_lt2_zero_lt15", False))
            ok = (
                a["status"] == "OK"
                and clash_ok
                and a["dockq"] >= 0.23
                and a["fnat"] > t_ou["fnat"]
                and (a["irmsd"] is not None and t_ou["irmsd"] is not None and a["irmsd"] < t_ou["irmsd"])
            )
            iface_checks[f"{nm}_{s}"] = bool(ok)

        fixed_on_minus_off_U = [round(on_u_s[i]["dockq"] - off_u_s[i]["dockq"], 6) for i in range(5)]
        fixed_on_rna_lddt_diff = [
            round(on_u_s[i]["rna_lddt"] - off_u_s[i]["rna_lddt"], 4)
            if (on_u_s[i]["rna_lddt"] is not None and off_u_s[i]["rna_lddt"] is not None) else None
            for i in range(5)
        ]
        off_idx, on_idx = t_ou["sample"], t_nu["sample"]
        on_U_at_off_idx = on_u_s[off_idx]["dockq"] if off_idx is not None else None
        contrasts[s] = {
            "ON_minus_OFF_U_top1": round(t_nu["dockq"] - t_ou["dockq"], 6),
            "R_minus_U_OFF_top1": round(t_or["dockq"] - t_ou["dockq"], 6),
            "R_minus_U_ON_top1": round(t_nr["dockq"] - t_nu["dockq"], 6),
            "interaction_diff_top1": round((t_nr["dockq"] - t_nu["dockq"]) - (t_or["dockq"] - t_ou["dockq"]), 6),
            "joint_change_only_ON_R_minus_OFF_U": round(t_nr["dockq"] - t_ou["dockq"], 6),
            "fixed_idx_ON_minus_OFF_U": fixed_on_minus_off_U,
            "fixed_idx_ON_minus_OFF_U_mean": round(float(np.mean(fixed_on_minus_off_U)), 6),
            "fixed_idx_d_rna_lddt": fixed_on_rna_lddt_diff,
            "off_top1_idx": off_idx,
            "on_top1_idx": on_idx,
            "selector_shift_on_U": round(t_nu["dockq"] - on_U_at_off_idx, 6) if on_U_at_off_idx is not None else None,
        }

    criteria = {
        "rna_fold_improved_both_sets": bool(fold_checks["u"]["pass"] and fold_checks["v"]["pass"]),
        "fold_checks": fold_checks,
        "interface_recovery_on_U_both": bool(iface_checks["ON_U_u"] and iface_checks["ON_U_v"]),
        "interface_recovery_on_Rsplit_hard_both": bool(iface_checks["ON_Rsplit_hard_u"] and iface_checks["ON_Rsplit_hard_v"]),
        "interface_checks": iface_checks,
    }
    return contrasts, criteria


def run_self_test() -> Dict[str, Any]:
    """Pure CPU self-test covering 4-cell identical delta=0, FAILED_ALL_INFEASIBLE, and severe <1.5A clash rejection."""
    def mk_cell(dockq, fnat, irmsd, rna_lddt, prot_lddt, rna_rmsd, cl15, status="OK", sample=0, no_geom=False):
        geom = None if no_geom else {
            "clashes_lt2": cl15, "clashes_lt15": cl15, "clash_cap_lt2": 50,
            "breaks_cn": 0, "breaks_op": 0, "chiral_flips_prot": 0, "chiral_flips_rna": 0,
            "ring_piercings": 0, "clash_gate_bounded_lt2_zero_lt15": (cl15 == 0),
        }
        t = {"sample": sample, "status": status, "dockq": dockq, "fnat": fnat, "irmsd": irmsd,
             "rna_lddt": rna_lddt, "prot_lddt": prot_lddt, "rna_rmsd_A": rna_rmsd, "geometry": geom}
        return {"top1": t, "best5": t, "samples": [dict(t, sample=i) for i in range(5)]}

    # Case A: 4 identical cells -> all deltas == 0.0
    c_id = {nm: {s: mk_cell(0.05, 0.02, 20.0, 0.5, 0.9, 30.0, 0) for s in ("u", "v")}
            for nm in ("OFF_U", "OFF_Rsplit_hard", "ON_U", "ON_Rsplit_hard")}
    ct_a, cr_a = compute_criteria_and_contrasts(c_id)
    assert ct_a["u"]["ON_minus_OFF_U_top1"] == 0.0 and ct_a["u"]["interaction_diff_top1"] == 0.0
    assert not cr_a["rna_fold_improved_both_sets"] and not cr_a["interface_recovery_on_Rsplit_hard_both"]

    # Case B: All-infeasible ON_Rsplit_hard -> FAILED_ALL_INFEASIBLE score=0.0, NOT passing
    c_bad = {nm: {s: mk_cell(0.05, 0.02, 20.0, 0.5, 0.9, 30.0, 0) for s in ("u", "v")}
             for nm in ("OFF_U", "OFF_Rsplit_hard", "ON_U")}
    c_bad["ON_Rsplit_hard"] = {s: mk_cell(0.0, 0.0, None, None, None, None, 0, status="FAILED_ALL_INFEASIBLE", sample=None, no_geom=True) for s in ("u", "v")}
    _, cr_b = compute_criteria_and_contrasts(c_bad)
    assert not cr_b["interface_recovery_on_Rsplit_hard_both"]

    # Case C: High DockQ (0.50) BUT 1 severe <1.5 A clash -> REJECTED!
    c_cl = {nm: {s: mk_cell(0.05, 0.02, 20.0, 0.5, 0.9, 30.0, 0) for s in ("u", "v")}
            for nm in ("OFF_U", "OFF_Rsplit_hard", "ON_U")}
    c_cl["ON_Rsplit_hard"] = {s: mk_cell(0.50, 0.60, 2.0, 0.85, 0.92, 5.0, 1) for s in ("u", "v")}
    _, cr_c = compute_criteria_and_contrasts(c_cl)
    assert not cr_c["interface_recovery_on_Rsplit_hard_both"]

    # Case D: High DockQ (0.50) AND 0 severe <1.5 A clashes -> PASSES!
    c_ok = {nm: {s: mk_cell(0.05, 0.02, 20.0, 0.5, 0.9, 30.0, 0) for s in ("u", "v")}
            for nm in ("OFF_U", "OFF_Rsplit_hard", "ON_U")}
    c_ok["ON_Rsplit_hard"] = {s: mk_cell(0.50, 0.60, 2.0, 0.85, 0.92, 5.0, 0) for s in ("u", "v")}
    _, cr_d = compute_criteria_and_contrasts(c_ok)
    assert cr_d["interface_recovery_on_Rsplit_hard_both"]

    # Verify SEALED_MANIFEST path resolves cleanly
    sm = json.loads(SEALED_MANIFEST.read_text())
    nat_src = Path(sm["asm1_refs"]["9zif_asm1"]["path"])
    assert nat_src.exists(), f"Missing native ref: {nat_src}"

    return {"case_a_identical_zero_delta": "PASS", "case_b_all_infeasible_rejected": "PASS",
            "case_c_severe_lt15_clash_rejected": "PASS", "case_d_clean_pass": "PASS",
            "sealed_manifest_9zif_path_ok": True, "sealed_9zif_path": str(nat_src)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=False)
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return

    assert args.work_dir, "--work_dir is required"
    wdir = Path(args.work_dir)
    lock_p = wdir / "cond4c_blind_lock.json"
    coords_p = wdir / "cond4c_blind_coords.pt"
    lock = json.loads(lock_p.read_text())
    assert sha256_file(coords_p) == lock["blind_coords_sha256"], "cond4c_blind_coords.pt SHA mismatch!"

    bundle = torch.load(coords_p, weights_only=False, map_location="cpu")
    off_ucache = torch.load(bundle["off_U_cache_ref"], weights_only=False, map_location="cpu")

    sm = json.loads(SEALED_MANIFEST.read_text())
    nat_src = Path(sm["asm1_refs"]["9zif_asm1"]["path"])
    assert nat_src.exists(), f"Missing native asm1 ref: {nat_src}"

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        nat_cif = td / "9ZIF_nat_ba1.cif"
        write_clean_native_ba1_cif(nat_src, nat_cif)
        nat_reps = extract_rep_coords_from_cif(nat_cif)

        # Infer canonical RNA C1' chirality sign directly from native 9ZIF (D-ribose reference!)
        nat_st = gemmi.read_structure(str(nat_cif))
        signs = []
        for ch in nat_st[0]:
            for r in ch:
                rn = r.name.strip()
                if rn in {"A", "C", "G", "U"}:
                    am = {a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) for a in r}
                    sg = _rna_c1_sign(am, rn)
                    if sg is not None:
                        signs.append(sg)
        rna_c1_exp = 1.0 if sum(signs) >= 0 else -1.0

        pred_items = []
        meta_map = {}

        def add_arm(arm_name: str, set_tag: str, x_tensor: torch.Tensor, top1_idx: Optional[int], status: str):
            for si in range(5):
                tag = f"{arm_name}_{set_tag}_{si}"
                cpath = td / f"{tag}.cif"
                write_pred_cif_from_ucache(x_tensor[si].numpy(), off_ucache, cpath)
                pred_items.append({"tag": tag, "path": str(cpath), "compute_bound": (top1_idx == si)})
                meta_map[tag] = {"arm": arm_name, "set": set_tag, "sample": si, "is_top1": (top1_idx == si), "status": status, "cif": cpath}

        add_arm("OFF_U", "u", off_ucache["u"]["x_final"], int(off_ucache["u"]["top1_idx"]), "OK")
        add_arm("OFF_U", "v", off_ucache["v"]["x_final"], int(off_ucache["v"]["top1_idx"]), "OK")
        for s in ("u", "v"):
            add_arm("OFF_Rsplit_hard", s, bundle["off_hard_rsplit"][s]["coords"], bundle["off_hard_rsplit"][s]["top1_idx"], bundle["off_hard_rsplit"][s]["status"])
            add_arm("ON_U", s, bundle["on_U"][s]["x_final"], bundle["on_U"][s]["top1_idx"], bundle["on_U"][s]["status"])
            add_arm("ON_Rsplit_hard", s, bundle["on_hard_rsplit"][s]["coords"], bundle["on_hard_rsplit"][s]["top1_idx"], bundle["on_hard_rsplit"][s]["status"])

        r = subprocess.run(
            [DOCKQ_PY, str(BOUND_WORKER)],
            input=json.dumps({"native_cif": str(nat_cif), "pred_cifs": pred_items}),
            text=True, capture_output=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"bound_worker failed:\n{r.stderr[:2000]}")
        dq_res = json.loads(r.stdout)["results"]

        arms: Dict[str, Any] = {}
        for arm_name in ("OFF_U", "OFF_Rsplit_hard", "ON_U", "ON_Rsplit_hard"):
            arms[arm_name] = {}
            for s in ("u", "v"):
                s_items = []
                top1_entry = None
                for si in range(5):
                    tag = f"{arm_name}_{s}_{si}"
                    mm = meta_map[tag]
                    dq = dq_res[tag]
                    pred_reps = extract_rep_coords_from_cif(mm["cif"])
                    cm_stats = compute_matched_chain_metrics(pred_reps, nat_reps, dq.get("chain_map") or {})
                    ent = {
                        "sample": si,
                        "is_top1": mm["is_top1"],
                        "dockq": round(float(dq["pr_dockq"]), 6) if math.isfinite(dq["pr_dockq"]) else 0.0,
                        "fnat": round(float(dq["pr_fnat"]), 6) if math.isfinite(dq["pr_fnat"]) else 0.0,
                        "irmsd": round(float(dq["pr_irmsd"]), 4) if math.isfinite(dq["pr_irmsd"]) else None,
                        "lrmsd": round(float(dq["pr_lrmsd"]), 4) if math.isfinite(dq["pr_lrmsd"]) else None,
                        **cm_stats,
                    }
                    if mm["is_top1"]:
                        ent["rigid_bound"] = dq.get("rigid_bound")
                        ent["geometry"] = audit_geometry(mm["cif"], rna_c1_expected_sign=rna_c1_exp)
                        top1_entry = ent
                    s_items.append(ent)
                st_str = meta_map[f"{arm_name}_{s}_0"]["status"]
                if top1_entry is None:
                    top1_entry = {"sample": None, "status": st_str, "dockq": 0.0, "fnat": 0.0, "irmsd": None,
                                  "lrmsd": None, "prot_lddt": None, "prot_rmsd_A": None, "rna_lddt": None,
                                  "rna_rmsd_A": None, "geometry": None}
                else:
                    top1_entry["status"] = st_str
                best5 = max(s_items, key=lambda x: x["dockq"])
                arms[arm_name][s] = {"top1": top1_entry, "best5": best5, "samples": s_items}

    contrasts, criteria = compute_criteria_and_contrasts(arms)
    report = {
        "label": lock["label"],
        "post_hoc_mechanistic_case": True,
        "prospective_blind_claim": False,
        "blind_lock_sha256": sha256_file(lock_p),
        "single_switch_diff": lock["single_switch_diff"],
        "timings_s": lock["timings_s"],
        "arms": arms,
        "contrasts": contrasts,
        "criteria": criteria,
    }
    out_p = wdir / "cond4c_eval_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[Cond4C EVAL DONE] sha={sha256_file(out_p)} -> {out_p}")
    for nm in ("OFF_U", "OFF_Rsplit_hard", "ON_U", "ON_Rsplit_hard"):
        for s in ("u", "v"):
            t = report["arms"][nm][s]["top1"]
            b = report["arms"][nm][s]["best5"]
            print(f"  {nm:15s} {s}: status={t['status']} Q={t['dockq']:.4f} fnat={t['fnat']:.3f} iRMSD={t['irmsd']} pL={t.get('prot_lddt')} rL={t.get('rna_lddt')} rRMSD={t.get('rna_rmsd_A')} best5={b['dockq']:.4f}")
    print("  CONTRASTS:", json.dumps(report["contrasts"], indent=2))
    print("  CRITERIA:", json.dumps(report["criteria"], indent=2))


if __name__ == "__main__":
    main()
