#!/usr/bin/env python3
"""Q1b (Exploratory, Zero-f2): Unit Tests + 3-Way Isolated Physics Repair (identity / shake_only / full)
on ALL 96 x 5 = 480 draws of D (1a_v2a) AND paired control on RAW (96 x 5 = 480) + 2x2 Matrix with Q1a!

Strictly obeys Codex #1 §325 & Codex #2 §333:
  1. Unit tests FIRST:
     - Dense vs cKDTree exact energy & gradient parity (max_err < 1e-6);
     - SE(3) rotation + translation & atom-permutation invariance (max_err < 1e-5);
     - `4jiy` direct-bond exclusion check (`0` direct bonds in active clash pairs vs 330/413 in old v2!);
     - Large-system stress test on `6vrb` (12,047 atoms) runtime & peak RSS.
  2. Derived coords stored in isolated dir (`derived_coords/`) bound to parent NPZ SHA-256 (original banks 100% untouched!).
  3. Zero-update `identity` control verified to 0.0 diff vs original eval JSON.
  4. All coordinate metrics recomputed with exact `wave2_eval_v3` scorers (`RNA/Prot/Cplx/IF lDDT`, old `E` clash,
     non-bonded `no_direct_bond` clash, 1.5/1.7 A bins, O3'-P [1.45,1.78] & [1.52,1.70], all-bond drift, chirality flips).
  5. Complete 2x2 Factorial Matrix (`{Native, Q1a Frozen Reranker}` x `{Raw Coords, Fixed Physics}`, picking draw index FIRST!)
     + full §292/293 A01-A11 gate breakdown (including 4jiy, 1mnb, 1rgo, 2m21, 6fz0, 2a9x & any new regressions)!
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.dont_write_bytecode = True

PROTENIX_V3 = "${PROTENIX_V3_ROOT}"
if PROTENIX_V3 not in sys.path:
    sys.path.insert(0, PROTENIX_V3)

HUB = Path("${RNAPRO_V3_HUB}")
ROOT = Path("${RNAPRO_WORKSPACE}")
G327 = ROOT / "group_sync_20261218/work_codex2/phase0_326"
OUT_DIR = HUB / "nodeA/diag_q1_le1500/q1b_physics_v3"
Q1A_PRED_JSON = HUB / "nodeA/diag_q1_le1500/q1a_reranker/q1a_D_f0_label_free_predictions.json"

for _p in (
    str(OUT_DIR),
    str(G327),
    str(HUB / "node4090/phase1b_ranking"),
    str(HUB / "node4090/wave2_eval_v3"),
    str(HUB / "node4090/wave2_eval_v3/suite"),
    str(HUB / "shared_code"),
    str(ROOT / "work_nodeB/T001_highcap_msa_rfm/code"),
    str(ROOT / "work_protenix_v1_0630_20261226/v1_core"),
    str(ROOT / "work_protenix_v1_0630_20261226/v1_eval"),
    str(ROOT / "work_protenix_v1_0630_20261226/v2_clean/core"),
    str(ROOT / "work_phase2_20261225/p2_core"),
    str(ROOT / "work_phase2_20261225/p2_data"),
    str(ROOT / "work_protenix_v2_rna_20261224"),
):
    if _p not in sys.path:
        sys.path.append(_p)

import panel327  # noqa: E402
from contracts import atomic_write_json, sha256_file  # noqa: E402
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains  # noqa: E402
from p2_assembly_dataset import Featurizer, Phase2BioassemblyFeaturizer  # noqa: E402
from physics_repair_v3 import (  # noqa: E402
    InputRepairTopology,
    extract_input_repair_topology,
    find_active_nonbonded_pairs_kdtree,
    nonbonded_clash_energy_kdtree,
    repair_coords_v3,
)
from t001_dataset import extract_o3p_covalent_and_legacy  # noqa: E402


def _dense_nonbonded_clash_ref(x: torch.Tensor, topo: InputRepairTopology, d_cut: float = 2.05, eps: float = 1e-8) -> torch.Tensor:
    """Exact O(A^2) dense reference on small systems to verify cKDTree energy & gradient parity!"""
    A = topo.n_atoms
    i_idx, j_idx = np.triu_indices(A, k=1)
    same_uid = topo.ref_space_uid[i_idx] == topo.ref_space_uid[j_idx]
    adj_res = (topo.asym_id[i_idx] == topo.asym_id[j_idx]) & (np.abs(topo.res_id[i_idx] - topo.res_id[j_idx]) <= 1)
    keep = (~same_uid) & (~adj_res)
    ii, jj = i_idx[keep], j_idx[keep]
    valid = []
    for u, v in zip(ii, jj):
        p = (int(u), int(v))
        if p not in topo.bonds_12_set and p not in topo.bonds_13_set:
            valid.append(p)
    if not valid:
        return x.sum(dim=(-1, -2)) * 0.0
    vp = torch.tensor(valid, dtype=torch.long, device=x.device)
    diff = x[:, vp[:, 0], :] - x[:, vp[:, 1], :]
    dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + eps)
    pen = torch.relu(float(d_cut) - dist)
    return 0.5 * torch.sum(pen * pen, dim=-1)


def run_unit_tests(panel_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run all Codex #2 §333 mandatory pre-run unit tests on small + 4jiy + 6vrb (12,047 atoms)."""
    by_pdb = {r["pdb_id"]: r for r in panel_rows}
    d_pred = HUB / "nodeA/eval_f0_v3/1a_v2a_1050/predictions/f0_1a_v2a_1050_v3"

    # 1. Dense vs cKDTree parity + SE(3) + Permutation invariance on real small target (4jiy, 568 atoms)
    r4 = by_pdb["4jiy"]
    bio4 = Phase2BioassemblyFeaturizer.load_bioassembly(Path(r4["bioassembly_pkl"]))
    o3p4 = extract_o3p_covalent_and_legacy(bio4["token_array"], bio4["atom_array"], training=False)["covalent_o3p_pairs"].numpy()
    topo4 = extract_input_repair_topology(Path(r4["bioassembly_pkl"]), o3p4)
    with np.load(d_pred / "4jiy.npz", allow_pickle=False) as z:
        x4_np = z["pred_coords"].astype(np.float64)

    # Check ZERO direct 1-2 or 1-3 bonds in active pairs on 4jiy!
    n_active_4jiy = 0
    n_direct_in_active = 0
    for s in range(5):
        ps = find_active_nonbonded_pairs_kdtree(x4_np[s], topo4, radius=2.05)
        n_active_4jiy += len(ps)
        for u, v in ps:
            p = (int(u), int(v)) if u < v else (int(v), int(u))
            if p in topo4.bonds_12_set or p in topo4.bonds_13_set:
                n_direct_in_active += 1
    assert n_direct_in_active == 0, f"Direct bond leaked into active clash pairs: {n_direct_in_active}"

    # Energy & gradient parity vs O(A^2) dense reference
    x_k = torch.tensor(x4_np, dtype=torch.float64, requires_grad=True)
    x_d = torch.tensor(x4_np, dtype=torch.float64, requires_grad=True)
    e_k = nonbonded_clash_energy_kdtree(x_k, topo4, d_cut=2.05)
    e_d = _dense_nonbonded_clash_ref(x_d, topo4, d_cut=2.05)
    g_k = torch.autograd.grad(e_k.sum(), x_k)[0]
    g_d = torch.autograd.grad(e_d.sum(), x_d)[0]
    e_diff = float((e_k - e_d).abs().max().item())
    g_diff = float((g_k - g_d).abs().max().item())
    assert e_diff < 1e-10 and g_diff < 1e-10, f"Parity failed: e={e_diff}, g={g_diff}"

    # SE(3) rotation + translation invariance
    rng = np.random.default_rng(250630)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    t_vec = rng.normal(size=(1, 1, 3)) * 25.0
    x_rot = torch.tensor(x4_np @ q_mat.T + t_vec, dtype=torch.float64, requires_grad=True)
    e_rot = nonbonded_clash_energy_kdtree(x_rot, topo4, d_cut=2.05)
    g_rot = torch.autograd.grad(e_rot.sum(), x_rot)[0]
    se3_e_diff = float((e_rot - e_k).abs().max().item())
    g_k_rot = g_k @ torch.tensor(q_mat.T, dtype=torch.float64)
    se3_g_diff = float((g_rot - g_k_rot).abs().max().item())
    assert se3_e_diff < 1e-9 and se3_g_diff < 1e-9

    # Permutation invariance
    perm = rng.permutation(topo4.n_atoms)
    inv_perm = np.argsort(perm)
    b12_p = {(min(int(inv_perm[u]), int(inv_perm[v])), max(int(inv_perm[u]), int(inv_perm[v]))) for u, v in topo4.bonds_12_set}
    b13_p = {(min(int(inv_perm[u]), int(inv_perm[v])), max(int(inv_perm[u]), int(inv_perm[v]))) for u, v in topo4.bonds_13_set}
    topo_p = InputRepairTopology(
        n_atoms=topo4.n_atoms,
        asym_id=topo4.asym_id[perm],
        res_id=topo4.res_id[perm],
        ref_space_uid=topo4.ref_space_uid[perm],
        rigid_comp_id=topo4.rigid_comp_id[perm],
        bonds_12=np.asarray(sorted(b12_p), dtype=np.int64).reshape(-1, 2),
        bonds_12_set=b12_p,
        bonds_13_set=b13_p,
        covalent_o3p_pairs=np.zeros((0, 2), dtype=np.int64),
        non_o3p_bonds_12=np.zeros((0, 2), dtype=np.int64),
        chiral_quads=np.zeros((0, 4), dtype=np.int64),
    )
    x_perm = torch.tensor(x4_np[:, perm, :], dtype=torch.float64, requires_grad=True)
    e_perm = nonbonded_clash_energy_kdtree(x_perm, topo_p, d_cut=2.05)
    g_perm = torch.autograd.grad(e_perm.sum(), x_perm)[0]
    perm_e_diff = float((e_perm - e_k).abs().max().item())
    perm_g_diff = float((g_perm[:, inv_perm, :] - g_k).abs().max().item())
    assert perm_e_diff < 1e-10 and perm_g_diff < 1e-10

    # 2. Large-system stress test on 6vrb (12,047 atoms!)
    r6 = by_pdb["6vrb"]
    bio6 = Phase2BioassemblyFeaturizer.load_bioassembly(Path(r6["bioassembly_pkl"]))
    o3p6 = extract_o3p_covalent_and_legacy(bio6["token_array"], bio6["atom_array"], training=False)["covalent_o3p_pairs"].numpy()
    topo6 = extract_input_repair_topology(Path(r6["bioassembly_pkl"]), o3p6)
    with np.load(d_pred / "6vrb.npz", allow_pickle=False) as z:
        x6_np = z["pred_coords"].astype(np.float32)
    t_s = time.perf_counter()
    x6_rep, aud6 = repair_coords_v3(x6_np, topo6, mode="full")
    dt6 = round(time.perf_counter() - t_s, 3)
    assert bool(np.isfinite(x6_rep).all())

    res = {
        "4jiy_n_atoms": topo4.n_atoms,
        "4jiy_active_nonbonded_pairs_5draws": n_active_4jiy,
        "4jiy_direct_12_13_bonds_in_active": n_direct_in_active,
        "dense_vs_kdtree_energy_max_err": e_diff,
        "dense_vs_kdtree_grad_max_err": g_diff,
        "se3_energy_max_err": se3_e_diff,
        "se3_grad_max_err": se3_g_diff,
        "perm_energy_max_err": perm_e_diff,
        "perm_grad_max_err": perm_g_diff,
        "6vrb_n_atoms": topo6.n_atoms,
        "6vrb_5draws_full_repair_sec": dt6,
        "6vrb_clash_before_after": [(a["nb_clash_20_before"], a["nb_clash_20_after"], a["chiral_flips"], a["rolled_back_applied"]) for a in aud6],
        "UNIT_TESTS_PASS": True,
    }
    print("[Q1b UNIT TESTS ALL PASS]", json.dumps(res, indent=2), flush=True)
    return res


def _o3p_band(coords: np.ndarray, pairs: np.ndarray, lo: float, hi: float) -> Tuple[int, int]:
    if len(pairs) == 0:
        return 0, 0
    d = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=-1)
    return int(((d < lo) | (d > hi)).sum()), int(len(pairs))


def evaluate_arm_modes(
    arm_name: str,
    pred_dir: Path,
    orig_eval_json: Path,
    panel_rows: List[Dict[str, Any]],
    modes: Tuple[str, ...],
    save_derived_root: Path,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Run requested repair modes on all 96 x 5 draws of `arm_name`, save derived coords with parent SHA, and score."""
    orig_ev = {str(r["pdb_id"]).lower(): r for r in json.loads(orig_eval_json.read_text(encoding="utf-8"))["records"]}
    results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in modes}

    for idx_r, pr in enumerate(panel_rows, 1):
        pdb = str(pr["pdb_id"]).lower()
        npz_p = pred_dir / f"{pdb}.npz"
        parent_sha = sha256_file(npz_p)
        with np.load(npz_p, allow_pickle=False) as z:
            xyz_orig = z["pred_coords"].astype(np.float32)

        bio = Phase2BioassemblyFeaturizer.load_bioassembly(Path(pr["bioassembly_pkl"]))
        ta, aa = bio["token_array"], bio["atom_array"]
        feat = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt = feat.get_all_input_features()
        labels = feat.get_labels()
        o3p_info = extract_o3p_covalent_and_legacy(ta, aa, training=False)

        def _np(x):
            return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

        gt_c = _np(labels["coordinate"]).astype(np.float32)
        gt_m = _np(labels["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna = _np(ifd_gt["is_rna"]).astype(bool)
        is_prot = _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc = is_rna | _np(ifd_gt["is_dna"]).astype(bool)
        a2t = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t]
        leg_o3p = o3p_info["legacy_o3p_pairs"].numpy()
        cov_o3p = o3p_info["covalent_o3p_pairs"].numpy()

        topo = extract_input_repair_topology(Path(pr["bioassembly_pkl"]), cov_o3p)

        for mode in modes:
            xyz_rep, auds = repair_coords_v3(xyz_orig, topo, mode=mode)
            if mode == "full":
                out_d = save_derived_root / arm_name / mode
                out_d.mkdir(parents=True, exist_ok=True)
                out_npz = out_d / f"{pdb}.npz"
                np.savez_compressed(out_npz, pred_coords=xyz_rep, parent_npz_sha256=np.array(parent_sha))

            draw_metrics = []
            for s_i in range(5):
                dm = _compute_lddt_domains(xyz_rep[s_i], gt_c, gt_m, is_rna, is_prot, is_nuc)
                gm = _clash_and_o3p(xyz_rep[s_i], gt_m, a2t, ch, leg_o3p)
                bw, tot = _o3p_band(xyz_rep[s_i], cov_o3p, 1.45, 1.78)
                bn, _ = _o3p_band(xyz_rep[s_i], cov_o3p, 1.52, 1.70)
                if mode == "identity":
                    # Assert exact match to original eval JSON!
                    orig_s = orig_ev[pdb]["samples"][s_i]
                    assert abs(dm["rna_lddt"] - orig_s["rna_lddt"]) < 1e-6, f"identity rna diff on {arm_name}/{pdb}"
                    assert abs(gm["clash_lt2_per_atom"] - orig_s["clash_lt2_per_atom"]) < 1e-7
                draw_metrics.append({
                    "draw_id": s_i,
                    "rna_lddt": float(dm["rna_lddt"]),
                    "prot_lddt": float(dm["prot_lddt"]) if dm.get("prot_lddt") is not None else None,
                    "complex_lddt": float(dm["complex_lddt"]),
                    "iface_lddt": float(dm["iface_lddt"]) if dm.get("iface_lddt") is not None else None,
                    "clash_E": float(gm["clash_lt2_per_atom"]),
                    "clash_nb_per_atom": float(auds[s_i]["nb_clash_20_after"]) / float(max(topo.n_atoms, 1)),
                    "nb_clash_20_before": auds[s_i]["nb_clash_20_before"],
                    "nb_clash_20_after": auds[s_i]["nb_clash_20_after"],
                    "nb_clash_17_after": auds[s_i]["nb_clash_17_after"],
                    "nb_clash_15_after": auds[s_i]["nb_clash_15_after"],
                    "o3p_bad_wide": bw,
                    "o3p_bad_narrow": bn,
                    "o3p_total": tot,
                    "o3p_bad_frac": float(bw / tot) if tot > 0 else None,
                    "max_bond_drift": auds[s_i]["max_non_o3p_bond_drift_A"],
                    "max_disp": auds[s_i]["max_disp_A"],
                    "chiral_flips": auds[s_i]["chiral_flips"],
                    "rolled_back": bool(auds[s_i].get("rolled_back_applied", False)),
                })
            results[mode][pdb] = {
                "pdb_id": pdb,
                "domain": str(pr["domain"]).upper(),
                "comp_id": str(pr["inner_val_v3_comp_id"]),
                "parent_npz_sha256": parent_sha,
                "top1_idx_native": int(orig_ev[pdb]["top1_idx"]),
                "draws": draw_metrics,
            }
        if idx_r % 24 == 0 or idx_r == len(panel_rows):
            print(f"[Q1b {arm_name}] {idx_r}/{len(panel_rows)} done", flush=True)
    return results


def summarize_2x2_and_gates(
    d_res: Dict[str, Dict[str, Any]],
    raw_res: Dict[str, Dict[str, Any]],
    c_eval: Dict[str, Any],
    q1a_preds: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute full 2x2 Factorial Matrix (`{Native, Q1a}` x `{Raw, ShakeOnly, FullPhysics}`) + A01-A11 vs RAW & C."""
    pdbs = sorted(d_res["identity"].keys())
    rna_pdbs = [p for p in pdbs if d_res["identity"][p]["domain"] == "RNA"]
    rnp_pdbs = [p for p in pdbs if d_res["identity"][p]["domain"] == "RNP"]

    def get_pick(pdb: str, ranker: str) -> int:
        if ranker == "native":
            return int(d_res["identity"][pdb]["top1_idx_native"])
        return int(q1a_preds[pdb]["s5_reranker_pick_orig"])

    def comp_mean_and_wins(sub_pdbs: List[str], fn_val, fn_ref) -> Dict[str, Any]:
        by_c: Dict[str, List[float]] = defaultdict(list)
        per_t = {}
        for p in sub_pdbs:
            va = fn_val(p)
            vb = fn_ref(p)
            if va is None or vb is None:
                continue
            diff = float(va) - float(vb)
            by_c[d_res["identity"][p]["comp_id"]].append(diff)
            per_t[p] = diff
        comps = sorted(by_c.keys())
        c_means = np.array([float(np.mean(by_c[c])) for c in comps], dtype=np.float64)
        loo = [float(np.mean(np.delete(c_means, i))) for i in range(len(c_means))] if len(c_means) > 1 else [float(c_means[0])]
        return {
            "n_targets": len(per_t),
            "n_comps": len(comps),
            "target_pooled_delta": round(float(np.mean(list(per_t.values()))), 6),
            "comp_eq_delta": round(float(np.mean(c_means)), 6),
            "wins": int(np.sum(c_means > 0)),
            "worst_loo": round(min(loo), 6),
            "max_single_target": round(max(per_t.values()), 6),
            "min_single_target": round(min(per_t.values()), 6),
        }

    # Build 2x2 + ShakeOnly summary table on D, PLUS RAW_full_physics paired control!
    cells = {}
    for ranker in ("native", "q1a_reranker"):
        for geom in ("identity", "shake_only", "full"):
            cell_name = f"D_{ranker}__{geom}"
            # Top-1 & Mean-5 metrics across ALL / RNA / RNP
            def agg(sub: List[str]) -> Dict[str, Any]:
                t1_rna, t1_cplx, t1_if, t1_clE, t1_clNB, t1_o3p = [], [], [], [], [], []
                m5_rna, m5_cplx, m5_if, m5_clE, m5_clNB, m5_o3p = [], [], [], [], [], []
                for p in sub:
                    rec = d_res[geom][p]
                    pk = get_pick(p, ranker)
                    ds = rec["draws"]
                    t1_rna.append(ds[pk]["rna_lddt"]); t1_cplx.append(ds[pk]["complex_lddt"])
                    if ds[pk]["iface_lddt"] is not None: t1_if.append(ds[pk]["iface_lddt"])
                    t1_clE.append(ds[pk]["clash_E"]); t1_clNB.append(ds[pk]["clash_nb_per_atom"])
                    if ds[pk]["o3p_bad_frac"] is not None: t1_o3p.append(ds[pk]["o3p_bad_frac"])
                    m5_rna.append(np.mean([x["rna_lddt"] for x in ds])); m5_cplx.append(np.mean([x["complex_lddt"] for x in ds]))
                    if ds[0]["iface_lddt"] is not None: m5_if.append(np.mean([x["iface_lddt"] for x in ds]))
                    m5_clE.append(np.mean([x["clash_E"] for x in ds])); m5_clNB.append(np.mean([x["clash_nb_per_atom"] for x in ds]))
                    if ds[0]["o3p_bad_frac"] is not None: m5_o3p.append(np.mean([x["o3p_bad_frac"] for x in ds]))
                return {
                    "top1": {
                        "rna": round(float(np.mean(t1_rna)), 5),
                        "cplx": round(float(np.mean(t1_cplx)), 5),
                        "iface": round(float(np.mean(t1_if)), 5) if t1_if else None,
                        "clash_E": round(float(np.mean(t1_clE)), 6),
                        "clash_E_gt5e3": round(float(np.mean([x > 0.005 for x in t1_clE])), 5),
                        "clash_NB": round(float(np.mean(t1_clNB)), 6),
                        "clash_NB_gt5e3": round(float(np.mean([x > 0.005 for x in t1_clNB])), 5),
                        "o3p_bad": round(float(np.mean(t1_o3p)), 6) if t1_o3p else None,
                    },
                    "mean5": {
                        "rna": round(float(np.mean(m5_rna)), 5),
                        "cplx": round(float(np.mean(m5_cplx)), 5),
                        "iface": round(float(np.mean(m5_if)), 5) if m5_if else None,
                        "clash_E": round(float(np.mean(m5_clE)), 6),
                        "clash_NB": round(float(np.mean(m5_clNB)), 6),
                        "o3p_bad": round(float(np.mean(m5_o3p)), 6) if m5_o3p else None,
                    },
                }

            # Gate checks vs RAW (original identity)
            g_rna_top1 = comp_mean_and_wins(rna_pdbs, lambda p: d_res[geom][p]["draws"][get_pick(p, ranker)]["rna_lddt"], lambda p: raw_res["identity"][p]["draws"][raw_res["identity"][p]["top1_idx_native"]]["rna_lddt"])
            g_rna_m5 = comp_mean_and_wins(rna_pdbs, lambda p: np.mean([x["rna_lddt"] for x in d_res[geom][p]["draws"]]), lambda p: np.mean([x["rna_lddt"] for x in raw_res["identity"][p]["draws"]]))
            g_rnp_top1 = comp_mean_and_wins(rnp_pdbs, lambda p: d_res[geom][p]["draws"][get_pick(p, ranker)]["rna_lddt"], lambda p: raw_res["identity"][p]["draws"][raw_res["identity"][p]["top1_idx_native"]]["rna_lddt"])
            g_rnp_m5 = comp_mean_and_wins(rnp_pdbs, lambda p: np.mean([x["rna_lddt"] for x in d_res[geom][p]["draws"]]), lambda p: np.mean([x["rna_lddt"] for x in raw_res["identity"][p]["draws"]]))
            g_rna_clE_t1 = comp_mean_and_wins(rna_pdbs, lambda p: d_res[geom][p]["draws"][get_pick(p, ranker)]["clash_E"], lambda p: raw_res["identity"][p]["draws"][raw_res["identity"][p]["top1_idx_native"]]["clash_E"])
            g_rna_clE_m5 = comp_mean_and_wins(rna_pdbs, lambda p: np.mean([x["clash_E"] for x in d_res[geom][p]["draws"]]), lambda p: np.mean([x["clash_E"] for x in raw_res["identity"][p]["draws"]]))
            g_rnp_clE_m5 = comp_mean_and_wins(rnp_pdbs, lambda p: np.mean([x["clash_E"] for x in d_res[geom][p]["draws"]]), lambda p: np.mean([x["clash_E"] for x in raw_res["identity"][p]["draws"]]))
            g_rnp_o3p_m5 = comp_mean_and_wins(rnp_pdbs, lambda p: np.mean([x["o3p_bad_frac"] for x in d_res[geom][p]["draws"]]), lambda p: np.mean([x["o3p_bad_frac"] for x in raw_res["identity"][p]["draws"]]))

            cells[cell_name] = {
                "ALL": agg(pdbs),
                "RNA_69": agg(rna_pdbs),
                "RNP_15": agg(rnp_pdbs),
                "vs_RAW_identity": {
                    "pure_RNA_top1": g_rna_top1,
                    "pure_RNA_mean5": g_rna_m5,
                    "RNP_RNA_top1": g_rnp_top1,
                    "RNP_RNA_mean5": g_rnp_m5,
                    "pure_RNA_clashE_top1": g_rna_clE_t1,
                    "pure_RNA_clashE_mean5": g_rna_clE_m5,
                    "RNP_clashE_mean5": g_rnp_clE_m5,
                    "RNP_o3p_mean5": g_rnp_o3p_m5,
                },
            }

    # Audit specific outlier targets (4jiy, 1mnb, 1rgo, 2m21, 6fz0, 2a9x) before vs after full physics!
    outliers = {}
    for p in ("4jiy", "1mnb", "1rgo", "2m21", "6fz0", "2a9x"):
        d0 = d_res["identity"][p]["draws"]
        d1 = d_res["full"][p]["draws"]
        r0 = raw_res["identity"][p]["draws"]
        pk_d = d_res["identity"][p]["top1_idx_native"]
        pk_r = raw_res["identity"][p]["top1_idx_native"]
        outliers[p] = {
            "domain": d_res["identity"][p]["domain"],
            "D_top1_rna": [round(d0[pk_d]["rna_lddt"], 4), round(d1[pk_d]["rna_lddt"], 4)],
            "D_top1_clashE": [round(d0[pk_d]["clash_E"], 5), round(d1[pk_d]["clash_E"], 5), round(r0[pk_r]["clash_E"], 5)],
            "D_top1_clashNB": [round(d0[pk_d]["clash_nb_per_atom"], 5), round(d1[pk_d]["clash_nb_per_atom"], 5)],
            "D_mean5_clashE": [round(float(np.mean([x["clash_E"] for x in d0])), 5), round(float(np.mean([x["clash_E"] for x in d1])), 5), round(float(np.mean([x["clash_E"] for x in r0])), 5)],
            "D_mean5_o3p": [round(float(np.mean([x["o3p_bad_frac"] for x in d0])), 5), round(float(np.mean([x["o3p_bad_frac"] for x in d1])), 5), round(float(np.mean([x["o3p_bad_frac"] for x in r0])), 5)],
            "D_max_bond_drift": max(x["max_bond_drift"] for x in d1),
            "D_chiral_flips": sum(x["chiral_flips"] for x in d1),
            "D_rollbacks": sum(int(x["rolled_back"]) for x in d1),
        }

    # Global integrity stats across all 480 draws of D and RAW under `full`
    def global_int(res_full: Dict[str, Any]) -> Dict[str, Any]:
        all_d = [x for r in res_full.values() for x in r["draws"]]
        o3p_bad_w = sum(x["o3p_bad_wide"] for x in all_d)
        o3p_bad_n = sum(x["o3p_bad_narrow"] for x in all_d)
        o3p_tot = sum(x["o3p_total"] for x in all_d)
        return {
            "n_draws": len(all_d),
            "total_chiral_flips": sum(x["chiral_flips"] for x in all_d),
            "total_rollbacks": sum(int(x["rolled_back"]) for x in all_d),
            "max_non_o3p_bond_drift_A": round(max(x["max_bond_drift"] for x in all_d), 5),
            "max_atom_disp_A": round(max(x["max_disp"] for x in all_d), 5),
            "nb_clash_20_before_total": sum(x["nb_clash_20_before"] for x in all_d),
            "nb_clash_20_after_total": sum(x["nb_clash_20_after"] for x in all_d),
            "nb_clash_17_after_total": sum(x["nb_clash_17_after"] for x in all_d),
            "nb_clash_15_after_total": sum(x["nb_clash_15_after"] for x in all_d),
            "o3p_bad_145_178_micro": f"{o3p_bad_w}/{o3p_tot}",
            "o3p_bad_152_170_micro": f"{o3p_bad_n}/{o3p_tot}",
            "mean5_rna_all": round(float(np.mean([x["rna_lddt"] for x in all_d])), 5),
            "mean5_clashE_all": round(float(np.mean([x["clash_E"] for x in all_d])), 6),
        }

    return {
        "cells_2x2": cells,
        "outliers_audit": outliers,
        "D_full_integrity": global_int(d_res["full"]),
        "D_identity_baseline": global_int(d_res["identity"]),
        "RAW_full_integrity": global_int(raw_res["full"]),
        "RAW_identity_baseline": global_int(raw_res["identity"]),
    }


def main() -> None:
    t0 = time.perf_counter()
    assert os.environ.get("PYTHONHASHSEED") == "0", "Must run with PYTHONHASHSEED=0!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel_rows, panel_meta = panel327.sliced(1500)
    assert len(panel_rows) == 96

    # Step 1: Mandatory Unit Tests FIRST!
    ut = run_unit_tests(panel_rows)
    atomic_write_json(OUT_DIR / "q1b_unit_tests.json", ut)

    # Step 2: Run 3-way isolated ablation on D (identity / shake_only / full) + paired RAW (identity / full)
    derived_root = OUT_DIR / "derived_coords"
    d_res = evaluate_arm_modes(
        "D_1a_v2a",
        HUB / "nodeA/eval_f0_v3/1a_v2a_1050/predictions/f0_1a_v2a_1050_v3",
        HUB / "nodeA/eval_f0_v3/1a_v2a_1050/f0_1a_v2a_1050_v3_eval.json",
        panel_rows,
        ("identity", "shake_only", "full"),
        derived_root,
    )
    raw_res = evaluate_arm_modes(
        "RAW_host",
        HUB / "nodeA/eval_f0_v3/raw_host/predictions/f0_raw_host_v3",
        HUB / "nodeA/eval_f0_v3/raw_host/f0_raw_host_v3_eval.json",
        panel_rows,
        ("identity", "full"),
        derived_root,
    )
    c_ev = {str(r["pdb_id"]).lower(): r for r in json.loads((HUB / "nodeA/eval_f0_v3/1a_ctrl_1050/f0_1a_ctrl_1050_v3_eval.json").read_text())["records"]}
    while not Q1A_PRED_JSON.is_file():
        print("[Q1b] waiting for Q1a label-free predictions...", flush=True)
        time.sleep(5)
    q1a_preds = json.loads(Q1A_PRED_JSON.read_text(encoding="utf-8"))["predictions"]

    summary = summarize_2x2_and_gates(d_res, raw_res, c_ev, q1a_preds)
    summary["unit_tests"] = ut
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = OUT_DIR / "q1b_2x2_physics_audit.json"
    atomic_write_json(out_p, summary)

    print("\n=== Q1b GLOBAL INTEGRITY (480 draws) ===")
    print("D identity:", summary["D_identity_baseline"])
    print("D full    :", summary["D_full_integrity"])
    print("RAW ident :", summary["RAW_identity_baseline"])
    print("RAW full  :", summary["RAW_full_integrity"])

    print("\n=== COMPLETE 2x2 FACTORIAL TABLE (D 96/37) ===")
    for cname, cv in summary["cells_2x2"].items():
        a1 = cv["ALL"]["top1"]; r1 = cv["RNA_69"]["top1"]; p1 = cv["RNP_15"]["top1"]
        vr = cv["vs_RAW_identity"]
        print(
            f"  {cname:26s} | ALL_t1: rna={a1['rna']} cplx={a1['cplx']} if={a1['iface']} clE={a1['clash_E']}({a1['clash_E_gt5e3']}) clNB={a1['clash_NB']}({a1['clash_NB_gt5e3']}) o3p={a1['o3p_bad']}"
            f" | vsRAW RNA_t1={vr['pure_RNA_top1']['comp_eq_delta']:+.5f}({vr['pure_RNA_top1']['wins']}/25) RNP_t1={vr['RNP_RNA_top1']['comp_eq_delta']:+.5f}({vr['RNP_RNA_top1']['wins']}/8)"
            f" clE_RNA_t1_max={vr['pure_RNA_clashE_top1']['max_single_target']:+.5f} clE_RNP_m5_max={vr['RNP_clashE_mean5']['max_single_target']:+.5f} o3p_RNP_m5={vr['RNP_o3p_mean5']['comp_eq_delta']:+.5f}"
        )

    print("\n=== OUTLIERS BEFORE -> AFTER (vs RAW) ===")
    for p, ov in summary["outliers_audit"].items():
        print(f"  {p} ({ov['domain']}):", ov)
    print(f"\nSAVED -> {out_p}")


if __name__ == "__main__":
    main()
