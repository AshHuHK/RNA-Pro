#!/usr/bin/env python3
"""Q1b Follow-up (Exploratory, Zero-f2): Interface-Preserving `local_uid` Physics Repair
(`inter_rigid_steps=0, uid_rigid_steps=12, atomic_steps=50`) across ALL 96 x 5 = 480 draws
of D (1a_v2a) AND paired control on RAW (96 x 5 = 480) + Complete 2x2 Matrix with Q1a!

Uses untouched `physics_repair_v3.py` (`323ca95d...`) with `inter_rigid_steps=0` to eliminate
Stage-1 whole-chain translation (`-0.0275` Interface lDDT side-effect) while keeping Stage-2
per-residue (`ref_space_uid`) rigid pre-relaxation + Stage-3 all-bond-SHAKE atomic polish.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
import run_q1b_unit_and_f0_audit as rq  # noqa: E402
from contracts import atomic_write_json, sha256_file  # noqa: E402
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains  # noqa: E402
from p2_assembly_dataset import Featurizer, Phase2BioassemblyFeaturizer  # noqa: E402
from physics_repair_v3 import extract_input_repair_topology, repair_coords_v3  # noqa: E402
from t001_dataset import extract_o3p_covalent_and_legacy  # noqa: E402


def _worker_one_target(args: Tuple[str, str, str, Dict[str, Any], Dict[str, Any], str, Tuple[str, ...]]) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    torch.set_num_threads(2)
    arm_name, pred_dir_s, save_root_s, pr, orig_rec, _, modes = args
    pdb = str(pr["pdb_id"]).lower()
    npz_p = Path(pred_dir_s) / f"{pdb}.npz"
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

    out_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in modes:
        if mode == "full":
            # local_uid: Stage-1 inter_rigid_steps=0, Stage-2 uid_rigid_steps=12, Stage-3 atomic_steps=50
            xyz_rep, auds = repair_coords_v3(
                xyz_orig, topo, mode="full", inter_rigid_steps=0, uid_rigid_steps=12, atomic_steps=50
            )
            out_d = Path(save_root_s) / arm_name / "local_uid"
            out_d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_d / f"{pdb}.npz", pred_coords=xyz_rep, parent_npz_sha256=np.array(parent_sha))
        else:
            xyz_rep, auds = repair_coords_v3(xyz_orig, topo, mode=mode)

        draw_metrics = []
        for s_i in range(5):
            dm = _compute_lddt_domains(xyz_rep[s_i], gt_c, gt_m, is_rna, is_prot, is_nuc)
            gm = _clash_and_o3p(xyz_rep[s_i], gt_m, a2t, ch, leg_o3p)
            bw, tot = rq._o3p_band(xyz_rep[s_i], cov_o3p, 1.45, 1.78)
            bn, _ = rq._o3p_band(xyz_rep[s_i], cov_o3p, 1.52, 1.70)
            if mode == "identity":
                orig_s = orig_rec["samples"][s_i]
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
                "rollback_reason": auds[s_i].get("orig_rollback_reason"),
            })
        out_by_mode[mode] = {
            "pdb_id": pdb,
            "domain": str(pr["domain"]).upper(),
            "comp_id": str(pr["inner_val_v3_comp_id"]),
            "parent_npz_sha256": parent_sha,
            "top1_idx_native": int(orig_rec["top1_idx"]),
            "draws": draw_metrics,
        }
    return pdb, out_by_mode


def run_arm_parallel(
    arm_name: str,
    pred_dir: Path,
    orig_eval_json: Path,
    panel_rows: List[Dict[str, Any]],
    modes: Tuple[str, ...],
    save_derived_root: Path,
    workers: int = 8,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    orig_ev = {str(r["pdb_id"]).lower(): r for r in json.loads(orig_eval_json.read_text(encoding="utf-8"))["records"]}
    tasks = [
        (arm_name, str(pred_dir), str(save_derived_root), pr, orig_ev[str(pr["pdb_id"]).lower()], "", modes)
        for pr in panel_rows
    ]
    results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in modes}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (pdb, by_m) in enumerate(ex.map(_worker_one_target, tasks), 1):
            for m in modes:
                results[m][pdb] = by_m[m]
            if idx % 24 == 0 or idx == len(tasks):
                print(f"[Q1b-local_uid {arm_name}] {idx}/{len(tasks)} done", flush=True)
    return results


def main() -> None:
    t0 = time.perf_counter()
    assert os.environ.get("PYTHONHASHSEED") == "0", "Must run with PYTHONHASHSEED=0!"
    panel_rows, _ = panel327.sliced(1500)
    assert len(panel_rows) == 96
    derived_root = OUT_DIR / "derived_coords"

    d_res = run_arm_parallel(
        "D_1a_v2a",
        HUB / "nodeA/eval_f0_v3/1a_v2a_1050/predictions/f0_1a_v2a_1050_v3",
        HUB / "nodeA/eval_f0_v3/1a_v2a_1050/f0_1a_v2a_1050_v3_eval.json",
        panel_rows,
        ("identity", "shake_only", "full"),
        derived_root,
        workers=8,
    )
    raw_res = run_arm_parallel(
        "RAW_host",
        HUB / "nodeA/eval_f0_v3/raw_host/predictions/f0_raw_host_v3",
        HUB / "nodeA/eval_f0_v3/raw_host/f0_raw_host_v3_eval.json",
        panel_rows,
        ("identity", "full"),
        derived_root,
        workers=8,
    )
    c_ev = {str(r["pdb_id"]).lower(): r for r in json.loads((HUB / "nodeA/eval_f0_v3/1a_ctrl_1050/f0_1a_ctrl_1050_v3_eval.json").read_text())["records"]}
    q1a_preds = json.loads(Q1A_PRED_JSON.read_text(encoding="utf-8"))["predictions"]

    summary = rq.summarize_2x2_and_gates(d_res, raw_res, c_ev, q1a_preds)
    summary["repair_config"] = {
        "mode": "local_uid",
        "inter_rigid_steps": 0,
        "uid_rigid_steps": 12,
        "atomic_steps": 50,
        "physics_repair_v3_sha256": sha256_file(OUT_DIR / "physics_repair_v3.py"),
    }
    # Add worst single-target regression check on D_native__local_uid vs D_native__identity!
    reg_rna, reg_if, reg_cplx = [], [], []
    d_rb_details, raw_rb_details = [], []
    for pdb in sorted(d_res["identity"]):
        pk = d_res["identity"][pdb]["top1_idx_native"]
        b = d_res["identity"][pdb]["draws"][pk]
        a = d_res["full"][pdb]["draws"][pk]
        reg_rna.append((a["rna_lddt"] - b["rna_lddt"], pdb))
        reg_cplx.append((a["complex_lddt"] - b["complex_lddt"], pdb))
        if b["iface_lddt"] is not None:
            reg_if.append((a["iface_lddt"] - b["iface_lddt"], pdb))
        for si, x in enumerate(d_res["full"][pdb]["draws"]):
            if x["rolled_back"]:
                d_rb_details.append({"pdb": pdb, "draw": si, "reason": x["rollback_reason"], "nb20_after": x["nb_clash_20_after"]})
        for si, x in enumerate(raw_res["full"][pdb]["draws"]):
            if x["rolled_back"]:
                raw_rb_details.append({"pdb": pdb, "draw": si, "reason": x["rollback_reason"], "nb20_after": x["nb_clash_20_after"]})
    summary["local_uid_regression_check"] = {
        "worst3_top1_rna_delta": sorted(reg_rna)[:3],
        "best3_top1_rna_delta": sorted(reg_rna)[-3:][::-1],
        "worst3_top1_iface_delta": sorted(reg_if)[:3],
        "best3_top1_iface_delta": sorted(reg_if)[-3:][::-1],
        "worst3_top1_cplx_delta": sorted(reg_cplx)[:3],
        "D_rollbacks_detail": d_rb_details,
        "RAW_rollbacks_detail": raw_rb_details,
    }
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    out_p = OUT_DIR / "q1b_local_uid_2x2_audit.json"
    atomic_write_json(out_p, summary)
    print(f"\n=== LOCAL_UID GLOBAL INTEGRITY (480 draws, elapsed {summary['elapsed_sec']}s) ===", flush=True)
    print("D local_uid  :", summary["D_full_integrity"])
    print("RAW local_uid:", summary["RAW_full_integrity"])
    print("Regressions  :", summary["local_uid_regression_check"])
    print("\n=== COMPLETE 2x2 FACTORIAL TABLE (local_uid, D 96/37) ===", flush=True)
    for cname, cv in summary["cells_2x2"].items():
        a1 = cv["ALL"]["top1"]
        vr = cv["vs_RAW_identity"]
        print(
            f"  {cname:26s} | ALL_t1: rna={a1['rna']} cplx={a1['cplx']} if={a1['iface']} clE={a1['clash_E']}({a1['clash_E_gt5e3']}) clNB={a1['clash_NB']}({a1['clash_NB_gt5e3']}) o3p={a1['o3p_bad']}"
            f" | vsRAW RNA_t1={vr['pure_RNA_top1']['comp_eq_delta']:+.5f}({vr['pure_RNA_top1']['wins']}/25) RNP_t1={vr['RNP_RNA_top1']['comp_eq_delta']:+.5f}({vr['RNP_RNA_top1']['wins']}/8)"
            f" clE_RNA_t1_max={vr['pure_RNA_clashE_top1']['max_single_target']:+.5f} clE_RNP_m5_max={vr['RNP_clashE_mean5']['max_single_target']:+.5f} o3p_RNP_m5={vr['RNP_o3p_mean5']['comp_eq_delta']:+.5f}"
        )
    print(f"SAVED -> {out_p} | SHA256={sha256_file(out_p)}", flush=True)


if __name__ == "__main__":
    main()
