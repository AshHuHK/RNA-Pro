#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1c Exploratory Reference Evaluation Adapter (9N9C, 8CBO; W_EXT 90..160 vs W_EARLY 90..120).

Strictly adheres to:
  - PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md (`de220e0f...`)
  - Frozen Stage-1 Evaluator v5 (`eval_phase5_card2b_stage1.py`, `8965fba9...`)
  - Frozen Stage-1b Evaluator Adapter (`eval_phase5_card2b_stage1b_diag.py`, `37aec337...`)
  - Frozen Stage-1b Eval Report (`stage1b_eval_report.json`, `85be3acd...`)
  - Codex #1 §85 / §89 adapter, reuse-validation & negative-test requirements

Evidentiary Label (Strict):
  Exploratory Attempt #2 (`Stage-1c`, non-equal-cost tail-window extension `90..160` even vs Step-120 fork
  replay `90..120` even, `f=0.003`) on Two Already-Exposed Dev Targets (`9N9C`, `8CBO`). NOT Confirmatory,
  NOT Equal-Cost Timing Isolation, NOT Independent Generalization Evidence. Original Stage-1 Failure
  (`0d80ced6`) Stands Permanently Unmodified. Stage-2 and Sealed `late` (`>= 2025-07-01`) Remain Strictly Closed.

Exact Evaluation Scope (ZERO fixedTop1 backfill for other indices):
  - Newly scored via frozen v5 primitives (`BOUND_WORKER` + `audit_geometry` + `resolve_unified_ba1_chain_map`):
      * 80 NEW Stage-1c `Ext_90_160_RelV2` structures (2 targets × 2 sets × 4 packets [P1/P2 × Clean/PermNull] × 5 samples)
  - Reused from frozen Stage-1b report (`85be3acd...`, which ALREADY scored full all-5 metrics on every slot):
      * 20 unique `Base_U` RelV2 structures (40 rows across P1/P2), 40 `Orig_Clean(f=0.003)` RelV2 structures,
        and 40 `Orig_PermNull(f=0.003)` RelV2 structures — STRICTLY validated per slot for exact `opaque_id`,
        `idx == si`, complete within-entity `copy_map`, exact `risk_set_member_digest16` & `kept_denominator`
        across all 4 masks, and exact `torch.equal` raw reproduction (`Orig_90_120_raw_repro` & `Base_U_raw_repro`)!
"""

from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
for p in (str(P3D), str(P4D), str(P5D), str(C2A), str(C2B)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_stage1_packets import parse_cif_label_atoms
from eval_phase5_card2b_stage1 import (
    _check_bool_list,
    _check_opt_float_list,
    _check_opt_int_in_range,
    _exact_pooled_fraction,
    _frac_to_float,
    _frac_to_str,
    _parse_frac,
    _recompute_huber_rerank,
    _recompute_native_top1,
    _reject_optimized_mode,
    _require,
    _restraint_satisfaction_eval,
    _run_real_bound_worker_smoke,
    _summarize_endpoint_hierarchy,
    aggregate_p1_p2_paired_delta,
    best_within_entity_copy_bijection,
    canonical_pred_chain_ids_from_topo,
    chirality_mirror_diagnostic,
    dockq_3terms_from_ifaces,
    evaluate_target_dual_v2_gate,
    extract_pred_heavy_contacts_by_cid,
    make_sequence_mask_fn,
    make_spatial_mask_fn,
    resolve_unified_ba1_chain_map,
    sha256_bytes,
    sha256_file,
)
from eval_phase5_card2b_stage1b_diag import (
    EXPECTED_SELECTED_OIDS,
    LOCKED_STAGE1B_TARGETS,
    _check_is_hex64,
    _make_synthetic_cif_gz,
    _precision_delta_exact,
    _summarize_geometry_records,
    aggregate_interfaces_dual_with_precision,
    compute_unrestrained_precision_and_fnat_single_iface,
)
from eval_stage_a_gate_only import write_clean_native_ba1_cif, write_pred_cif_from_ucache
from local_em_ops import same_type_nonlocal_pair_set
from run_phase5_card2b_stage1 import TARGET_SEED_ID, resolve_opaque_packet_to_potential
from run_phase5_card2b_stage1c_tailwindow_v2 import (
    W_EARLY,
    W_EXT,
    W_TAIL,
    compare_prefix_strict,
    compute_blind_pairset_diffs,
)

LOCKED_STAGE1C_TARGETS = tuple(LOCKED_STAGE1B_TARGETS)  # ("9N9C", "8CBO")

EXPECTED_STAGE1C_SHAS = {
    "eval_v5_sha256": "8965fba99555f8ac99bd458750ca9bc61b4e6b96e6d54b1afb93d97511e20c4a",
    "eval_stage1b_sha256": "37aec33740161bcf4b2b8d619b75b3f8d8589fe96d564039cfdea5383a5ad32e",
    "stage1c_runner_v2_sha256": "b44abf9b9fb26d9460b82760d6906fa7d3705f55f34d32fcdf77f622e0df8fa4",
    "prelock_stage1c_v1_sha256": "de220e0fb2f1752dec22f3736ded693773855741698e7b60fdcc3266d9876c50",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "sealed_manifest_sha256": "4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b",
    "stage1_blind_lock_sha256": "f7ebe4d6b42d6ae3b9ed9dd39a11ac06b59e3dc787c413e34759d1c8d87bd867",
    "stage1b_blind_lock_sha256": "53320ce1ff87696c91d312e746f5b9751e1592357105d62ff85220ce913db025",
    "stage1b_eval_report_sha256": "85be3acd7a65f9b6196b5aef92270e72c7460ba5aeeba136a6f54f8578ec259f",
    "stage1c_blind_lock_sha256": "18692c4f5cfd7a36d01de7e0e160a2f908470385f29b4d6789923c8449c39f84",
    "stage1c_9n9c_lock_sha256": "cf99e847b99d4227e5907fcc37dbeccd98673813204cfea9c5e18fa81bd7fbe4",
    "stage1c_8cbo_lock_sha256": "acfaf182a1f74c5a63ad970aee76205d898035c9aeef5e356a4e6b9810abe115",
}

STAGE1C_CONTRASTS = (
    ("Clean_ext_vs_Clean_orig", "Clean", "Ext_90_160", "Clean", "Orig_90_120"),
    ("Clean_ext_vs_Base_U", "Clean", "Ext_90_160", "Base_U", None),
    ("Clean_ext_vs_PermNull_ext", "Clean", "Ext_90_160", "PermNull", "Ext_90_160"),
    ("PermNull_ext_vs_PermNull_orig", "PermNull", "Ext_90_160", "PermNull", "Orig_90_120"),
)


def compute_stage1c_matched_interval_reversion(
    lock1c: Dict[str, Any],
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    """Compute matched-interval ΣR/ΣD for ALL 3 pre-locked ranges: 90..118 (15), 120..158 (20), 122..158 (19)."""
    out: Dict[str, Any] = {}
    for rng_name, start_idx, end_idx in [
        ("prefix_90_to_118_15int", 0, 15),
        ("tail_incl_120_to_158_20int", 15, 35),
        ("tail_122_to_158_19int", 16, 35),
    ]:
        blk: Dict[str, Any] = {}
        for arm_name in ("Clean", "PermNull"):
            for scope in ("fixed_top1", "all5"):
                D_vals: List[float] = []
                R_vals: List[float] = []
                n_imm_pos = 0
                n_rev_ge_pre = 0
                for pdb in LOCKED_STAGE1C_TARGETS:
                    t_lock = lock1c["targets"][pdb]
                    for st in ("u", "v"):
                        sd = t_lock["sets"][st]
                        fix_idx = int(sd["stage1_fixed_top1_idx"])
                        si_list = [fix_idx] if scope == "fixed_top1" else list(range(5))
                        for oid, pm in sd["packets"].items():
                            _, a_name = arm_by_target_oid[pdb][oid]
                            if a_name != arm_name:
                                continue
                            logs36 = pm["prefix_0_120"]["vjp_logs_90_120"] + pm["Ext_90_160_Tail"]["tail_vjp_logs_122_160"]
                            _require(len(logs36) == 36, f"{pdb} {st} {oid}: expected 36 logs, got {len(logs36)}")
                            for si in si_list:
                                for idx in range(start_idx, end_idx):
                                    pre_i = float(logs36[idx]["pre_nograd_loss_per_sample"][si])
                                    post_i = float(logs36[idx]["post_nograd_loss_per_sample"][si])
                                    pre_n = float(logs36[idx + 1]["pre_nograd_loss_per_sample"][si])
                                    d_i = pre_i - post_i
                                    r_i = pre_n - post_i
                                    D_vals.append(d_i)
                                    R_vals.append(r_i)
                                    if d_i > 0.0:
                                        n_imm_pos += 1
                                        if pre_n >= pre_i:
                                            n_rev_ge_pre += 1
                sD, sR = sum(D_vals), sum(R_vals)
                blk[f"{arm_name}_{scope}"] = {
                    "n_intervals": len(D_vals),
                    "mean_D": (sD / len(D_vals)) if D_vals else None,
                    "mean_R": (sR / len(R_vals)) if R_vals else None,
                    "sum_R_over_sum_D": (sR / sD) if abs(sD) > 1e-12 else None,
                    "n_imm_improved_intervals": n_imm_pos,
                    "n_next_pre_ge_curr_pre_after_improve": n_rev_ge_pre,
                }
        out[rng_name] = blk
    return out


def verify_stage1c_lock_before_eval(
    stage1c_dir: Path,
    stage1b_dir: Path,
    stage1_dir: Path,
    public_summary_path: Path,
    stage1b_eval_report_path: Path,
    *,
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_stage1c_lock_sha256: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Strict zero-sealed pre-eval integrity check (runnable as `nobody`, UID 65534)."""
    _reject_optimized_mode()

    lock1c_p = stage1c_dir / "stage1c_tail_blind_lock.json"
    lock1b_p = stage1b_dir / "stage1b_diag_blind_lock.json"
    lock1_p = stage1_dir / "stage1_blind_lock.json"
    for req_p, lbl in [
        (lock1c_p, "stage1c_tail_blind_lock.json"),
        (lock1b_p, "stage1b_diag_blind_lock.json"),
        (lock1_p, "stage1_blind_lock.json"),
        (public_summary_path, "stage1_public_packet_summary.json"),
        (stage1b_eval_report_path, "stage1b_eval_report.json"),
    ]:
        _require(req_p.exists(), f"Missing required input {lbl}: {req_p}")

    lock1c_sha = sha256_file(lock1c_p)
    lock1b_sha = sha256_file(lock1b_p)
    lock1_sha = sha256_file(lock1_p)
    pub_sha = sha256_file(public_summary_path)
    rep1b_sha = sha256_file(stage1b_eval_report_path)

    if expected_stage1c_lock_sha256 is not None:
        _require(lock1c_sha == expected_stage1c_lock_sha256,
                 f"Stage-1c lock SHA mismatch vs expected: {lock1c_sha} != {expected_stage1c_lock_sha256}")

    if enforce_locked_shas:
        disk_checks = {
            "eval_v5_sha256": C2B / "eval_phase5_card2b_stage1.py",
            "eval_stage1b_sha256": C2B / "eval_phase5_card2b_stage1b_diag.py",
            "stage1c_runner_v2_sha256": C2B / "run_phase5_card2b_stage1c_tailwindow_v2.py",
            "prelock_stage1c_v1_sha256": C2B / "PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md",
            "ops_sha256": C2B / "sparse_dist_ops.py",
            "local_em_ops_sha256": C2A / "local_em_ops.py",
        }
        for k, fp in disk_checks.items():
            _require(fp.exists() and sha256_file(fp) == EXPECTED_STAGE1C_SHAS[k],
                     f"Frozen dependency SHA mismatch for {k}: {fp}")
        _require(pub_sha == EXPECTED_STAGE1C_SHAS["public_summary_sha256"], "public_summary SHA mismatch")
        _require(lock1_sha == EXPECTED_STAGE1C_SHAS["stage1_blind_lock_sha256"], "stage1_blind_lock SHA mismatch")
        _require(lock1b_sha == EXPECTED_STAGE1C_SHAS["stage1b_blind_lock_sha256"], "stage1b_blind_lock SHA mismatch")
        _require(rep1b_sha == EXPECTED_STAGE1C_SHAS["stage1b_eval_report_sha256"], "stage1b_eval_report SHA mismatch")
        _require(lock1c_sha == EXPECTED_STAGE1C_SHAS["stage1c_blind_lock_sha256"], "stage1c_blind_lock SHA mismatch")

    lock1c = json.loads(lock1c_p.read_text())
    lock1b = json.loads(lock1b_p.read_text())
    lock1 = json.loads(lock1_p.read_text())
    pub = json.loads(public_summary_path.read_text())
    rep1b = json.loads(stage1b_eval_report_path.read_text())

    _require(lock1c.get("schema") == "phase5_card2b_stage1c_tail_lock_v2", f"Bad schema: {lock1c.get('schema')}")
    _require(list(lock1c.get("targets_order", [])) == list(LOCKED_STAGE1C_TARGETS), "Bad targets_order")
    _require(set(lock1c.get("targets", {}).keys()) == set(LOCKED_STAGE1C_TARGETS), "Bad targets keys")
    _require(list(lock1c.get("W_EARLY", [])) == list(W_EARLY), "Bad W_EARLY")
    _require(list(lock1c.get("W_TAIL", [])) == list(W_TAIL), "Bad W_TAIL")
    _require(list(lock1c.get("W_EXT", [])) == list(W_EXT), "Bad W_EXT")
    _require(int(lock1c.get("fork_after_step", -1)) == 120, "Bad fork_after_step")
    _require(math.isclose(float(lock1c["vjp_rms_floor"]), 0.003, abs_tol=1e-12), "Bad floor")
    _require(math.isclose(float(lock1c["vjp_budget"]), 0.08, abs_tol=1e-12), "Bad budget")
    _require(math.isclose(float(lock1c["vjp_atom_cap_mult"]), 2.5, abs_tol=1e-12), "Bad cap mult")

    # Verify rep1b commits to exact same Stage-1b blind lock & public summary
    _require(rep1b["pre_eval_audit"]["stage1b_blind_lock_sha256"] == lock1b_sha,
             "Stage-1b eval report does not match stage1b_diag_blind_lock.json SHA")
    _require(rep1b["sealed_manifest_sha256"] == pub["sealed_manifest_sha256"],
             "Stage-1b eval report sealed_manifest_sha256 mismatch vs public summary")

    topos: Dict[str, Dict[str, Any]] = {}
    coords_1c: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    coords_1b: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    coords_1: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}

    prefix_leaves_tot = 0
    prefix_gamma_ok = 0
    tail_vjp_batches = 0
    tail_vjp_samples = 0
    tv_upd = tv_unmod = tv_fb = tv_bad_grad = tv_nf_after = 0
    tv_max_yb = 0.0
    tv_max_cap = 0.0
    tail_step_batches = 0
    n_nonfinite_ext_rel = 0

    for pdb in LOCKED_STAGE1C_TARGETS:
        t1c = lock1c["targets"][pdb]
        t1b = lock1b["targets"][pdb]
        t1 = lock1["targets"][pdb]
        t_pub = pub["targets"][pdb]

        pt_lock_p = stage1c_dir / pdb / f"{pdb}_stage1c_lock.json"
        _require(pt_lock_p.exists(), f"{pdb}: missing per-target lock {pt_lock_p}")
        if enforce_locked_shas:
            ek = "stage1c_9n9c_lock_sha256" if pdb == "9N9C" else "stage1c_8cbo_lock_sha256"
            _require(sha256_file(pt_lock_p) == EXPECTED_STAGE1C_SHAS[ek], f"{pdb}: per-target lock SHA mismatch")
        _require(json.loads(pt_lock_p.read_text()) == t1c, f"{pdb}: per-target lock != top-level lock")

        _require(t1c["target_seed_id"] == TARGET_SEED_ID[pdb] == t1b["target_seed_id"] == t1["target_seed_id"], f"{pdb}: seed_id mismatch")
        _require(t1c["trunk_target_key"] == f"c2b_s1_{pdb}_off" and t1c["msa_seed_tag"] == "s=20261228", f"{pdb}: trunk key/tag mismatch")
        _check_is_hex64(t1c.get("msa_tape_sha"), f"{pdb}.msa_tape_sha")
        _require(t1c["msa_tape_sha"] == t1b["msa_tape_sha"], f"{pdb}: msa_tape_sha mismatch vs Stage-1b")

        bp_p = blind_packets_dir / f"{pdb}_blind_packets.json"
        _require(bp_p.exists(), f"{pdb}: missing blind packets")
        bp_sha = sha256_file(bp_p)
        _require(bp_sha == t_pub["blind_packets_sha256"] == t1c["blind_packets_sha256"] == t1b["blind_packets_sha256"],
                 f"{pdb}: blind_packets SHA mismatch")
        sel_oids = list(t1c["selected_opaque_ids"])
        _require(sel_oids == list(t1b["selected_opaque_ids"]), f"{pdb}: selected_opaque_ids mismatch vs Stage-1b")
        if enforce_locked_shas:
            _require(sel_oids == EXPECTED_SELECTED_OIDS[pdb], f"{pdb}: selected_opaque_ids != expected")

        topo_p = stage1c_dir / pdb / f"{pdb}_topology.pt"
        _require(topo_p.exists() and sha256_file(topo_p) == t1c["topology_sha256"] == t1b["topology_sha256"] == t1["topology_sha256"],
                 f"{pdb}: topology SHA mismatch across 1/1b/1c")
        topo = torch.load(topo_p, map_location="cpu", weights_only=False)
        n_atoms = int(t1c["n_atoms"])
        _require(n_atoms == int(t1b["n_atoms"]) == len(topo["atom_names"]), f"{pdb}: n_atoms mismatch")
        topos[pdb] = topo
        coords_1c[pdb], coords_1b[pdb], coords_1[pdb] = {}, {}, {}

        is_p = topo["is_prot_atom"].numpy().astype(bool)
        is_r = topo["is_rna_atom"].numpy().astype(bool)
        a2t = topo["atom_to_token_idx"].numpy()
        asym_a = topo["asym_id"].numpy()[a2t]
        res_a = topo["residue_index"].numpy()[a2t]
        anames = topo["atom_names"]

        for st in ("u", "v"):
            sd1c = t1c["sets"][st]
            sd1b = t1b["sets"][st]
            sd1 = t1["sets"][st]
            _require(int(sd1c["base_seed"]) == int(sd1b["base_seed"]) == int(sd1["base_seed"]), f"{pdb} {st}: base_seed mismatch")
            _require(sd1c["tape5_sha256"] == sd1b["tape5_sha256"] == sd1["tape5_sha256"], f"{pdb} {st}: tape5 mismatch")
            fix_idx = _check_opt_int_in_range(sd1c["stage1_fixed_top1_idx"], 5, f"{pdb}.{st}.stage1_fixed_top1_idx")
            _require(fix_idx is not None and fix_idx == int(sd1b["stage1_fixed_top1_idx"]) == int(sd1["base5_native_top1_idx"]),
                     f"{pdb} {st}: fixed_top1_idx mismatch")
            _require(float(sd1c["w_ext_tfg_zero_max_step_parity_all_200"]) <= 1e-5, f"{pdb} {st}: W_EXT TFG_Zero > 1e-5")

            pt1_p = stage1_dir / pdb / f"{pdb}_{st}_coords.pt"
            pt1b_p = stage1b_dir / pdb / f"{pdb}_{st}_f003_coords.pt"
            pt1c_p = stage1c_dir / pdb / f"{pdb}_{st}_ext160_coords.pt"
            _require(sha256_file(pt1_p) == sd1c["stage1_coords_pt_sha256"] == sd1["coords_pt_sha256"], f"{pdb} {st}: Stage-1 coords SHA mismatch")
            _require(sha256_file(pt1b_p) == sd1c["stage1b_coords_pt_sha256"] == sd1b["coords_pt_sha256"], f"{pdb} {st}: Stage-1b coords SHA mismatch")
            _require(sha256_file(pt1c_p) == sd1c["coords_pt_sha256"], f"{pdb} {st}: Stage-1c coords SHA mismatch")

            pt1 = torch.load(pt1_p, map_location="cpu", weights_only=True)
            pt1b = torch.load(pt1b_p, map_location="cpu", weights_only=True)
            pt1c = torch.load(pt1c_p, map_location="cpu", weights_only=True)

            _require(torch.equal(pt1c["Base_U_raw_repro"], pt1["Base_U_raw"]),
                     f"{pdb} {st}: Base_U_raw_repro != Stage-1 Base_U_raw (torch.equal failed)")
            _require(sorted(sd1c["packets"].keys()) == sel_oids, f"{pdb} {st}: packet keys mismatch")

            for oid in sel_oids:
                pm = sd1c["packets"][oid]
                s1b_pm = sd1b["packets"][oid]["W_early_f003"]

                # Strict prefix verification + explicit gamma == 0.8 presence
                pfx_logs = pm["prefix_0_120"]["vjp_logs_90_120"]
                for row in pfx_logs:
                    _require("gamma" in row and type(row["gamma"]) is float and row["gamma"] == 0.8,
                             f"{pdb} {st} {oid}: missing or non-0.8 prefix gamma")
                    prefix_gamma_ok += 1
                pcmp = compare_prefix_strict(pfx_logs, s1b_pm["vjp_logs"])
                prefix_leaves_tot += pcmp["non_timer_leaves"]

                # Orig raw bit-identity & fork parity
                orig_raw_t = pt1c.get(f"{oid}__Orig_90_120_raw_repro")
                s1b_orig_raw = pt1b.get(f"{oid}__W_early_f003_raw")
                s1b_orig_rel = pt1b.get(f"{oid}__W_early_f003_RelV2")
                _require(isinstance(orig_raw_t, torch.Tensor) and torch.equal(orig_raw_t, s1b_orig_raw),
                         f"{pdb} {st} {oid}: Orig_90_120_raw_repro != Stage-1b raw (torch.equal failed)")
                fp = pm["fork_parity"]
                _require(fp["step121_exact_equal"] and fp["step122_pre_x_exact_equal"] and fp["step122_pre_b_exact_equal"],
                         f"{pdb} {st} {oid}: fork parity failed")

                ext_d = pm["Ext_90_160_Tail"]
                orig_d = pm["Orig_90_120_Replay"]
                fin_raw = _check_bool_list(ext_d["finite_raw"], 5, f"{pdb}.{st}.{oid}.finite_raw")
                fin_rel = _check_bool_list(ext_d["finite_rel"], 5, f"{pdb}.{st}.{oid}.finite_rel")
                r_scores = _check_opt_float_list(ext_d["ranking_scores"], 5, f"{pdb}.{st}.{oid}.ranking_scores")
                h_rel = _check_opt_float_list(ext_d["huber_losses_rel"], 5, f"{pdb}.{st}.{oid}.huber_losses_rel")
                _check_opt_float_list(ext_d["raw_final_huber_losses"], 5, f"{pdb}.{st}.{oid}.raw_final_huber_losses")
                n_nonfinite_ext_rel += sum(not f for f in fin_rel)

                for suf, exp_fin in [("Ext_90_160_raw", fin_raw), ("Ext_90_160_RelV2", fin_rel)]:
                    ten = pt1c.get(f"{oid}__{suf}")
                    _require(isinstance(ten, torch.Tensor) and tuple(ten.shape) == (5, n_atoms, 3) and ten.dtype == torch.float32,
                             f"{pdb} {st} {oid}: bad tensor {suf}")
                    act_fin = [bool(torch.isfinite(ten[si]).all().item()) for si in range(5)]
                    _require(act_fin == exp_fin, f"{pdb} {st} {oid}: finiteness mismatch for {suf}: {act_fin} != {exp_fin}")

                nat_rec = _recompute_native_top1(r_scores, fin_raw)
                nat_sto = _check_opt_int_in_range(ext_d["native_top1_idx"], 5, f"{pdb}.{st}.{oid}.native_top1_idx")
                _require(nat_rec == nat_sto, f"{pdb} {st} {oid}: native_top1 mismatch")

                rr_rec, inv_rec = _recompute_huber_rerank(h_rel, r_scores, fin_rel)
                rr_sto = _check_opt_int_in_range(ext_d["huber_rerank_idx"], 5, f"{pdb}.{st}.{oid}.huber_rerank_idx")
                _require(rr_rec == rr_sto and inv_rec == int(ext_d["huber_invalid"]), f"{pdb} {st} {oid}: huber_rerank mismatch")

                # Tail VJP logs (20 steps 122..160) & tail step logs (79 steps × 2 branches)
                tv_logs = ext_d["tail_vjp_logs_122_160"]
                _require(len(tv_logs) == 20, f"{pdb} {st} {oid}: expected 20 tail VJP logs")
                for idx_v, vl in enumerate(tv_logs):
                    tail_vjp_batches += 1
                    _require(int(vl["step"]) == 122 + 2 * idx_v, f"{pdb} {st} {oid}: bad tail VJP step")
                    _require(math.isclose(float(vl["atom_cap_A"]), 2.5 * float(vl["t_hat"]), rel_tol=1e-5, abs_tol=1e-4),
                             f"{pdb} {st} {oid}: bad atom_cap_A")
                    tv_max_yb = max(tv_max_yb, float(vl["max_abs_y_minus_b"]))
                    if int(vl["pre_nan_to_num_nonfinite_grad_count"]) > 0:
                        tv_bad_grad += 1
                    tv_nf_after += int(vl["n_nonfinite_after_fallback"])
                    upd_m = _check_bool_list(vl["updated_mask"], 5, "updated_mask")
                    fb_m = _check_bool_list(vl["fallback_mask"], 5, "fallback_mask")
                    for si in range(5):
                        tail_vjp_samples += 1
                        _require(not (upd_m[si] and fb_m[si]), "both updated and fallback")
                        if upd_m[si]: tv_upd += 1
                        elif fb_m[si]: tv_fb += 1
                        else: tv_unmod += 1
                        tv_max_cap = max(tv_max_cap, float(vl["atom_cap_ratio"][si]))

                for br_k, logs79 in [("Orig", orig_d["tail_step_logs_121_199"]), ("Ext", ext_d["tail_step_logs_121_199"])]:
                    _require(len(logs79) == 79, f"{pdb} {st} {oid} {br_k}: expected 79 tail step logs")
                    for idx79, sl in enumerate(logs79):
                        s_num = 121 + idx79
                        _require(int(sl["step"]) == s_num and float(sl["gamma"]) == (0.8 if s_num <= 159 else 0.0),
                                 f"{pdb} {st} {oid} {br_k}: bad step/gamma at {s_num}")
                        tail_step_batches += 1

                # Recompute blind pair-set diffs and assert exact match vs lock
                pd_rec = compute_blind_pairset_diffs(
                    pt1["Base_U_raw"], orig_raw_t, s1b_orig_rel,
                    pt1c[f"{oid}__Ext_90_160_raw"], pt1c[f"{oid}__Ext_90_160_RelV2"],
                    is_p, is_r, asym_a, res_a, anames, cutoff_A=1.5,
                )
                _require(pd_rec == pm["blind_same_nonlocal_lt15_pair_diffs"],
                         f"{pdb} {st} {oid}: blind_same_nonlocal_lt15_pair_diffs mismatch vs recomputed coords!")

            coords_1c[pdb][st] = pt1c
            coords_1b[pdb][st] = pt1b
            coords_1[pdb][st] = pt1

    pre_audit = {
        "uid": os.getuid(),
        "stage1c_blind_lock_sha256": lock1c_sha,
        "stage1b_blind_lock_sha256": lock1b_sha,
        "stage1b_eval_report_sha256": rep1b_sha,
        "stage1_blind_lock_sha256": lock1_sha,
        "public_summary_sha256": pub_sha,
        "prefix_gamma_0p8_all_256": (prefix_gamma_ok == 256),
        "prefix_strict_non_timer_leaves_checked": prefix_leaves_tot,
        "tail_vjp_batches": tail_vjp_batches,
        "tail_vjp_samples": tail_vjp_samples,
        "tail_vjp_updated": tv_upd,
        "tail_vjp_unmodified": tv_unmod,
        "tail_vjp_fallback": tv_fb,
        "tail_vjp_bad_grad_batches": tv_bad_grad,
        "tail_vjp_nonfinite_after_fallback": tv_nf_after,
        "tail_vjp_max_abs_y_minus_b": tv_max_yb,
        "tail_vjp_max_atom_cap_ratio_2p5_that": round(tv_max_cap, 6),
        "tail_step_batches_checked": tail_step_batches,
        "n_nonfinite_ext_rel_samples": n_nonfinite_ext_rel,
        "pre_eval_pass": True,
    }
    return lock1c, lock1b, lock1, pub, rep1b, topos, coords_1c, coords_1b, coords_1, pre_audit


def _validate_reused_stage1b_struct(
    reused: Dict[str, Any],
    ext_ref_struct: Dict[str, Any],
    expected_idx: int,
    expected_entity_asyms: Dict[int, List[str]],
    pred_entity_cids: Dict[int, List[str]],
    reused_xyz_np: np.ndarray,
    own_pot: Dict[str, Any],
    clean_pot: Dict[str, Any],
    base_raw_sn: Optional[set],
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    anames: Sequence[str],
    ctx: str,
) -> str:
    """Strictly validate a reused Stage-1b record (Base_U or Orig_90_120) against current target/packet/index, within-entity map, mask digests & coordinates!"""
    _require(isinstance(reused, dict), f"{ctx}: reused record missing")
    _require(reused.get("idx") == expected_idx, f"{ctx}: reused idx {reused.get('idx')} != expected {expected_idx}")
    _require(type(reused.get("valid")) is bool, f"{ctx}: reused valid must be bool")
    coord_digest16 = sha256_bytes(np.ascontiguousarray(reused_xyz_np, dtype=np.float32).tobytes())[:16]

    if reused["valid"]:
        _require(np.isfinite(reused_xyz_np).all(), f"{ctx}: reused valid=True but locked coords non-finite")
        _require(reused.get("dockq") is not None and math.isfinite(float(reused["dockq"])), f"{ctx}: reused valid=True but bad dockq")
        d3 = reused.get("dockq_3terms")
        _require(isinstance(d3, dict) and all(k in d3 for k in ("fnat_term", "irmsd_term", "lrmsd_term", "sum_q")),
                 f"{ctx}: reused valid=True missing dockq_3terms")
        cmap = reused.get("copy_map") or {}
        all_nat_asyms = {a for asyms in expected_entity_asyms.values() for a in asyms}
        _require(set(cmap.keys()) == all_nat_asyms and len(set(cmap.values())) == len(all_nat_asyms),
                 f"{ctx}: reused copy_map incomplete or non-bijective: {cmap}")
        # Strict within-entity chain mapping check (rejects cross-entity swaps!)
        for ei, nat_asyms in expected_entity_asyms.items():
            allowed_pred = set(pred_entity_cids.get(ei, []))
            for na in nat_asyms:
                _require(cmap[na] in allowed_pred,
                         f"{ctx}: reused copy_map cross-entity violation for entity {ei} chain {na}->{cmap[na]} not in {sorted(allowed_pred)}")
        geom = reused.get("geometry")
        _require(isinstance(geom, dict), f"{ctx}: reused valid record missing geometry")
        if base_raw_sn is not None:
            sn_rec = len(same_type_nonlocal_pair_set(reused_xyz_np, is_p, is_r, asym_a, res_a, anames, 1.5) - base_raw_sn)
            _require(geom.get("new_same_nonlocal_lt15") == sn_rec,
                     f"{ctx}: reused new_same_nonlocal_lt15 {geom.get('new_same_nonlocal_lt15')} != recomputed {sn_rec}")
        # Coordinate-to-restraint regression against locked coords (binds JSON record to 3D tensor!)
        for rkey, pot in [("own_restraint_satisfaction", own_pot), ("clean_restraint_satisfaction", clean_pot)]:
            stored_rs = reused.get(rkey)
            _require(isinstance(stored_rs, dict), f"{ctx}: reused valid record missing {rkey}")
            fresh_rs = _restraint_satisfaction_eval(reused_xyz_np, pot)
            _require(stored_rs.get("n_restraints") == fresh_rs["n_restraints"]
                     and stored_rs.get("n_satisfied") == fresh_rs["n_satisfied"]
                     and math.isclose(float(stored_rs["huber_loss"]), float(fresh_rs["huber_loss"]), rel_tol=1e-5, abs_tol=1e-4),
                     f"{ctx}: reused {rkey} coordinate regression mismatch: stored={stored_rs} vs fresh={fresh_rs}")
    else:
        _require(reused.get("dockq") is None, f"{ctx}: reused valid=False but dockq is not None")

    # Verify exact risk-set member digests & kept denominators across all 4 masks!
    for uk in ("unres_common_pm2", "unres_common_pm4", "unres_spatial_8A", "unres_clean_only_pm2"):
        ru = reused.get(uk)
        eu = ext_ref_struct.get(uk)
        _require(isinstance(ru, dict) and isinstance(eu, dict), f"{ctx}.{uk}: missing unres block")
        _require(ru.get("risk_set_member_digest16") == eu.get("risk_set_member_digest16"),
                 f"{ctx}.{uk}: reused risk_set_member_digest16 mismatch: {ru.get('risk_set_member_digest16')} != {eu.get('risk_set_member_digest16')}")
        _require((ru.get("pooled_counts") or {}).get("kept") == (eu.get("pooled_counts") or {}).get("kept"),
                 f"{ctx}.{uk}: reused kept denominator mismatch")
    return coord_digest16


def _count_iface_level_precision_stats(structs: Sequence[Dict[str, Any]], mask_key: str = "unres_common_pm2") -> Dict[str, int]:
    n_if_tot = 0
    n_prec_undef = 0
    n_kept0 = 0
    n_kept0_fp_gt0 = 0
    n_kept0_fp_eq0 = 0
    for s in structs:
        u = s.get(mask_key) or {}
        for _, irec in (u.get("per_interface") or {}).items():
            n_if_tot += 1
            if irec.get("precision_unrestrained_exact") is None:
                n_prec_undef += 1
            if irec.get("kept_denominator") == 0:
                n_kept0 += 1
                fp = irec.get("n_false_unres_contacts")
                if fp is not None and int(fp) > 0:
                    n_kept0_fp_gt0 += 1
                elif fp is not None and int(fp) == 0:
                    n_kept0_fp_eq0 += 1
    return {
        "n_native_iface_records": n_if_tot,
        "n_iface_precision_undefined": n_prec_undef,
        "n_iface_kept_zero": n_kept0,
        "n_iface_kept_zero_fp_gt0": n_kept0_fp_gt0,
        "n_iface_kept_zero_fp_eq0": n_kept0_fp_eq0,
    }


def build_stage1c_summary(
    targets_out: Dict[str, Any],
    lock1c: Dict[str, Any],
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    """Full exploratory summary: 4 contrasts + DiD, fixedTop1 (8), S5 (40, embedding fixed), Huber diag, geometry & cost."""
    targets = list(LOCKED_STAGE1C_TARGETS)

    def _get_struct(pkt_obj: Dict[str, Any], arm: str, mode: Optional[str], sel: str) -> Optional[Dict[str, Any]]:
        if arm == "Base_U":
            if sel == "fixed_top1":
                return pkt_obj["Clean"]["Base_U_fixedTop1"]
            if sel.startswith("s:"):
                return pkt_obj["Clean"]["Base_U_all5"][int(sel.split(":")[1])]
            return None
        ab = pkt_obj.get(arm)
        if not isinstance(ab, dict):
            return None
        mb = (ab.get("modes") or {}).get(mode)
        if not isinstance(mb, dict):
            return None
        if sel in ("fixed_top1", "huber_rerank_top1", "native_top1"):
            return mb.get(sel)
        if sel.startswith("s:"):
            return (mb.get("all5_structs") or [None] * 5)[int(sel.split(":")[1])]
        return None

    # 1) Fixed-Top1 (8 cells) & Huber Rerank (Diagnostic only)
    selector_summaries: Dict[str, Any] = {}
    for sel_name in ("fixed_top1", "huber_rerank_top1"):
        c_macro: Dict[str, Any] = {}
        c_by_target: Dict[str, Any] = {p: {} for p in targets}
        for cname, aA, mA, aB, mB in STAGE1C_CONTRASTS:
            selB = "fixed_top1" if aB == "Base_U" else sel_name
            fnat_pm2_c: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            fnat_pm4_c: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            fnat_sp8_c: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            dockq_c: Dict[Tuple[str, str, str], Optional[float]] = {}
            q_fnat_c: Dict[Tuple[str, str, str], Optional[float]] = {}
            q_irmsd_c: Dict[Tuple[str, str, str], Optional[float]] = {}
            q_lrmsd_c: Dict[Tuple[str, str, str], Optional[float]] = {}
            prec_pm2_c: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            per_cell_rows: List[Dict[str, Any]] = []

            for pdb in targets:
                p_iface = targets_out[pdb]["primary_iface"]
                st_res: Dict[str, Any] = {}
                for st in ("u", "v"):
                    p1 = targets_out[pdb]["sets"][st]["packets"]["P1"]
                    p2 = targets_out[pdb]["sets"][st]["packets"]["P2"]
                    s1A, s1B = _get_struct(p1, aA, mA, sel_name), _get_struct(p1, aB, mB, selB)
                    s2A, s2B = _get_struct(p2, aA, mA, sel_name), _get_struct(p2, aB, mB, selB)

                    pm2_agg = aggregate_p1_p2_paired_delta(
                        (s1A or {}).get("unres_common_pm2"), (s1B or {}).get("unres_common_pm2"),
                        (s2A or {}).get("unres_common_pm2"), (s2B or {}).get("unres_common_pm2"),
                        primary_iface=p_iface,
                    )
                    pm4_agg = aggregate_p1_p2_paired_delta(
                        (s1A or {}).get("unres_common_pm4"), (s1B or {}).get("unres_common_pm4"),
                        (s2A or {}).get("unres_common_pm4"), (s2B or {}).get("unres_common_pm4"),
                        primary_iface=p_iface,
                    )
                    sp8_agg = aggregate_p1_p2_paired_delta(
                        (s1A or {}).get("unres_spatial_8A"), (s1B or {}).get("unres_spatial_8A"),
                        (s2A or {}).get("unres_spatial_8A"), (s2B or {}).get("unres_spatial_8A"),
                        primary_iface=p_iface,
                    )

                    for pid, sA, sB, ag2, ag4, ag8 in [
                        ("P1", s1A, s1B, pm2_agg["P1"], pm4_agg["P1"], sp8_agg["P1"]),
                        ("P2", s2A, s2B, pm2_agg["P2"], pm4_agg["P2"], sp8_agg["P2"]),
                    ]:
                        df2 = _parse_frac(ag2["d_pooled_exact"])
                        df4 = _parse_frac(ag4["d_pooled_exact"])
                        df8 = _parse_frac(ag8["d_pooled_exact"])
                        qA, qB = (sA or {}).get("dockq"), (sB or {}).get("dockq")
                        dq = (qA - qB) if (qA is not None and qB is not None) else None
                        d3A, d3B = ((sA or {}).get("dockq_3terms") or {}), ((sB or {}).get("dockq_3terms") or {})
                        dq_fn = (float(d3A["fnat_term"]) - float(d3B["fnat_term"])) if (d3A.get("fnat_term") is not None and d3B.get("fnat_term") is not None) else None
                        dq_ir = (float(d3A["irmsd_term"]) - float(d3B["irmsd_term"])) if (d3A.get("irmsd_term") is not None and d3B.get("irmsd_term") is not None) else None
                        dq_lr = (float(d3A["lrmsd_term"]) - float(d3B["lrmsd_term"])) if (d3A.get("lrmsd_term") is not None and d3B.get("lrmsd_term") is not None) else None
                        dp = _precision_delta_exact((sA or {}).get("unres_common_pm2"), (sB or {}).get("unres_common_pm2"))
                        fnat_pm2_c[(pdb, st, pid)] = df2
                        fnat_pm4_c[(pdb, st, pid)] = df4
                        fnat_sp8_c[(pdb, st, pid)] = df8
                        dockq_c[(pdb, st, pid)] = dq
                        q_fnat_c[(pdb, st, pid)] = dq_fn
                        q_irmsd_c[(pdb, st, pid)] = dq_ir
                        q_lrmsd_c[(pdb, st, pid)] = dq_lr
                        prec_pm2_c[(pdb, st, pid)] = dp

                        uA = (sA or {}).get("unres_common_pm2") or {}
                        uB = (sB or {}).get("unres_common_pm2") or {}
                        pcA = uA.get("pooled_counts") or {}
                        pcB = uB.get("pooled_counts") or {}
                        fpA = (uA.get("precision_pooled") or {}).get("n_false_unres_contacts")
                        fpB = (uB.get("precision_pooled") or {}).get("n_false_unres_contacts")
                        per_cell_rows.append({
                            "pdb": pdb, "set": st, "packet": pid,
                            "selector_A": sel_name, "selector_B": selB,
                            "idx_A": (sA or {}).get("idx"), "idx_B": (sB or {}).get("idx"),
                            "unreduced_pm2_A": (f"{pcA['recovered']}/{pcA['kept']}" if pcA.get("recovered") is not None else None),
                            "unreduced_pm2_B": (f"{pcB['recovered']}/{pcB['kept']}" if pcB.get("recovered") is not None else None),
                            "d_fnat_pm2_exact": _frac_to_str(df2), "d_fnat_pm2": _frac_to_float(df2),
                            "d_fnat_pm4_exact": _frac_to_str(df4), "d_fnat_sp8_exact": _frac_to_str(df8),
                            "dockq_A": qA, "dockq_B": qB, "d_dockq": dq,
                            "d_q_fnat_term": dq_fn, "d_q_irmsd_term": dq_ir, "d_q_lrmsd_term": dq_lr,
                            "prec_pm2_A_exact": (uA.get("precision_pooled") or {}).get("precision_unrestrained_exact"),
                            "prec_pm2_B_exact": (uB.get("precision_pooled") or {}).get("precision_unrestrained_exact"),
                            "d_prec_pm2_exact": _frac_to_str(dp), "d_prec_pm2": _frac_to_float(dp),
                            "false_unres_pm2_A": fpA, "false_unres_pm2_B": fpB,
                            "d_false_unres_pm2": (fpA - fpB) if (fpA is not None and fpB is not None) else None,
                            "paired_fnat_pm2_valid": bool(ag2["valid"]),
                            "pm2_invalid_reason": ag2["reason"],
                        })
                    st_res[st] = {"common_pm2": pm2_agg, "common_pm4": pm4_agg, "spatial_8A": sp8_agg}
                u_pf = _parse_frac(st_res["u"]["common_pm2"]["complete_mean_d_pooled_exact"])
                v_pf = _parse_frac(st_res["v"]["common_pm2"]["complete_mean_d_pooled_exact"])
                st_res["uv_both_strict_pos_pm2"] = bool(u_pf is not None and v_pf is not None and u_pf > 0 and v_pf > 0)
                c_by_target[pdb][cname] = st_res

            c_macro[cname] = {
                "fnat_common_pm2": _summarize_endpoint_hierarchy(targets, fnat_pm2_c, is_fraction=True),
                "fnat_common_pm4": _summarize_endpoint_hierarchy(targets, fnat_pm4_c, is_fraction=True),
                "fnat_spatial_8A": _summarize_endpoint_hierarchy(targets, fnat_sp8_c, is_fraction=True),
                "dockq": _summarize_endpoint_hierarchy(targets, dockq_c, is_fraction=False),
                "dockq_3terms": {
                    "fnat_term": _summarize_endpoint_hierarchy(targets, q_fnat_c, is_fraction=False),
                    "irmsd_term": _summarize_endpoint_hierarchy(targets, q_irmsd_c, is_fraction=False),
                    "lrmsd_term": _summarize_endpoint_hierarchy(targets, q_lrmsd_c, is_fraction=False),
                },
                "precision_common_pm2": _summarize_endpoint_hierarchy(targets, prec_pm2_c, is_fraction=True),
                "n_targets_uv_both_strict_pos_pm2": sum(c_by_target[p][cname]["uv_both_strict_pos_pm2"] for p in targets),
                "all_8_cells": per_cell_rows,
            }

        # Difference-in-Differences: (Clean_ext - Clean_orig) - (PermNull_ext - PermNull_orig)
        did_f_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        did_q_cells: Dict[Tuple[str, str, str], Optional[float]] = {}
        did_p_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        did_qf_cells: Dict[Tuple[str, str, str], Optional[float]] = {}
        did_qi_cells: Dict[Tuple[str, str, str], Optional[float]] = {}
        did_ql_cells: Dict[Tuple[str, str, str], Optional[float]] = {}
        cl_map = {(r["pdb"], r["set"], r["packet"]): r for r in c_macro["Clean_ext_vs_Clean_orig"]["all_8_cells"]}
        pm_map = {(r["pdb"], r["set"], r["packet"]): r for r in c_macro["PermNull_ext_vs_PermNull_orig"]["all_8_cells"]}
        for k in cl_map:
            fc, fp = _parse_frac(cl_map[k]["d_fnat_pm2_exact"]), _parse_frac(pm_map[k]["d_fnat_pm2_exact"])
            qc, qp = cl_map[k]["d_dockq"], pm_map[k]["d_dockq"]
            pc, pp = _parse_frac(cl_map[k]["d_prec_pm2_exact"]), _parse_frac(pm_map[k]["d_prec_pm2_exact"])
            did_f_cells[k] = (fc - fp) if (fc is not None and fp is not None) else None
            did_q_cells[k] = (qc - qp) if (qc is not None and qp is not None) else None
            did_p_cells[k] = (pc - pp) if (pc is not None and pp is not None) else None
            did_qf_cells[k] = (cl_map[k]["d_q_fnat_term"] - pm_map[k]["d_q_fnat_term"]) if (cl_map[k]["d_q_fnat_term"] is not None and pm_map[k]["d_q_fnat_term"] is not None) else None
            did_qi_cells[k] = (cl_map[k]["d_q_irmsd_term"] - pm_map[k]["d_q_irmsd_term"]) if (cl_map[k]["d_q_irmsd_term"] is not None and pm_map[k]["d_q_irmsd_term"] is not None) else None
            did_ql_cells[k] = (cl_map[k]["d_q_lrmsd_term"] - pm_map[k]["d_q_lrmsd_term"]) if (cl_map[k]["d_q_lrmsd_term"] is not None and pm_map[k]["d_q_lrmsd_term"] is not None) else None
        c_macro["DiD_Clean_minus_PermNull_tail_shift"] = {
            "fnat_common_pm2": _summarize_endpoint_hierarchy(targets, did_f_cells, is_fraction=True),
            "dockq": _summarize_endpoint_hierarchy(targets, did_q_cells, is_fraction=False),
            "dockq_3terms": {
                "fnat_term": _summarize_endpoint_hierarchy(targets, did_qf_cells, is_fraction=False),
                "irmsd_term": _summarize_endpoint_hierarchy(targets, did_qi_cells, is_fraction=False),
                "lrmsd_term": _summarize_endpoint_hierarchy(targets, did_ql_cells, is_fraction=False),
            },
            "precision_common_pm2": _summarize_endpoint_hierarchy(targets, did_p_cells, is_fraction=True),
        }

        selector_summaries[sel_name] = {
            "diagnostic_only": (sel_name != "fixed_top1"),
            "embedded_in_all5_note": ("fixed_top1 (8 cells) is embedded inside all5 (40 pairs), NOT an independent replicate" if sel_name == "fixed_top1" else "diagnostic rerank only"),
            "by_target": c_by_target,
            "macro": c_macro,
        }

    # 2) All-5 Same-Index Paired (40 sample-pairs) across all 4 contrasts + DiD
    s5_macro: Dict[str, Any] = {}
    for cname, aA, mA, aB, mB in STAGE1C_CONTRASTS:
        cm_pm2: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cm_pm4: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cm_sp8: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cm_dq: Dict[Tuple[str, str, str], Optional[float]] = {}
        cm_pr: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        n_valid_40 = {"pm2": 0, "pm4": 0, "sp8": 0, "dockq": 0, "q_fnat": 0, "q_irmsd": 0, "q_lrmsd": 0, "prec_pm2": 0}
        obs_40: Dict[str, List[Any]] = {"pm2": [], "pm4": [], "sp8": [], "dockq": [], "q_fnat": [], "q_irmsd": [], "q_lrmsd": [], "prec_pm2": []}
        all40: List[Dict[str, Any]] = []

        for pdb in targets:
            for st in ("u", "v"):
                for pid in ("P1", "P2"):
                    p_obj = targets_out[pdb]["sets"][st]["packets"][pid]
                    l2, l4, l8, lq, lp = [], [], [], [], []
                    for si in range(5):
                        sA = _get_struct(p_obj, aA, mA, f"s:{si}")
                        sB = _get_struct(p_obj, aB, mB, f"s:{si}")
                        _require(sA is not None and sB is not None and sA["idx"] == si and sB["idx"] == si,
                                 f"S5 index mismatch at {pdb} {st} {pid} si={si}")

                        def _pf(uk: str) -> Optional[Fraction]:
                            uA, uB = sA.get(uk), sB.get(uk)
                            if not (isinstance(uA, dict) and isinstance(uB, dict)):
                                return None
                            if uA.get("risk_set_member_digest16") != uB.get("risk_set_member_digest16"):
                                return None
                            fA, fB = _exact_pooled_fraction(uA), _exact_pooled_fraction(uB)
                            return (fA - fB) if (fA is not None and fB is not None) else None

                        df2, df4, df8 = _pf("unres_common_pm2"), _pf("unres_common_pm4"), _pf("unres_spatial_8A")
                        dq = (sA["dockq"] - sB["dockq"]) if (sA.get("dockq") is not None and sB.get("dockq") is not None) else None
                        d3A, d3B = (sA.get("dockq_3terms") or {}), (sB.get("dockq_3terms") or {})
                        dq_fn = (float(d3A["fnat_term"]) - float(d3B["fnat_term"])) if (d3A.get("fnat_term") is not None and d3B.get("fnat_term") is not None) else None
                        dq_ir = (float(d3A["irmsd_term"]) - float(d3B["irmsd_term"])) if (d3A.get("irmsd_term") is not None and d3B.get("irmsd_term") is not None) else None
                        dq_lr = (float(d3A["lrmsd_term"]) - float(d3B["lrmsd_term"])) if (d3A.get("lrmsd_term") is not None and d3B.get("lrmsd_term") is not None) else None
                        dp = _precision_delta_exact(sA.get("unres_common_pm2"), sB.get("unres_common_pm2"))
                        l2.append(df2); l4.append(df4); l8.append(df8); lq.append(dq); lp.append(dp)
                        for kv, val in [("pm2", df2), ("pm4", df4), ("sp8", df8), ("dockq", dq), ("q_fnat", dq_fn), ("q_irmsd", dq_ir), ("q_lrmsd", dq_lr), ("prec_pm2", dp)]:
                            if val is not None:
                                n_valid_40[kv] += 1
                                obs_40[kv].append(val)
                        uA_pc = ((sA.get("unres_common_pm2") or {}).get("pooled_counts") or {})
                        uB_pc = ((sB.get("unres_common_pm2") or {}).get("pooled_counts") or {})
                        fpA = ((sA.get("unres_common_pm2") or {}).get("precision_pooled") or {}).get("n_false_unres_contacts")
                        fpB = ((sB.get("unres_common_pm2") or {}).get("precision_pooled") or {}).get("n_false_unres_contacts")
                        all40.append({
                            "pdb": pdb, "set": st, "packet": pid, "si": si,
                            "unreduced_pm2_A": (f"{uA_pc['recovered']}/{uA_pc['kept']}" if uA_pc.get("recovered") is not None else None),
                            "unreduced_pm2_B": (f"{uB_pc['recovered']}/{uB_pc['kept']}" if uB_pc.get("recovered") is not None else None),
                            "d_fnat_pm2_exact": _frac_to_str(df2), "d_fnat_pm4_exact": _frac_to_str(df4),
                            "d_fnat_sp8_exact": _frac_to_str(df8), "dockq_A": sA.get("dockq"), "dockq_B": sB.get("dockq"), "d_dockq": dq,
                            "d_q_fnat_term": dq_fn, "d_q_irmsd_term": dq_ir, "d_q_lrmsd_term": dq_lr,
                            "d_prec_pm2_exact": _frac_to_str(dp), "false_unres_pm2_A": fpA, "false_unres_pm2_B": fpB,
                        })
                    cm_pm2[(pdb, st, pid)] = (sum(l2, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in l2) else None
                    cm_pm4[(pdb, st, pid)] = (sum(l4, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in l4) else None
                    cm_sp8[(pdb, st, pid)] = (sum(l8, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in l8) else None
                    cm_dq[(pdb, st, pid)] = float(np.mean(lq)) if all(x is not None for x in lq) else None
                    cm_pr[(pdb, st, pid)] = (sum(lp, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in lp) else None

        s5_macro[cname] = {
            "n_total_sample_pairs": 40,
            "n_valid_sample_pairs": n_valid_40,
            "pooled_observed_sample_mean": {
                "fnat_common_pm2": _frac_to_float(sum(obs_40["pm2"], Fraction(0, 1)) / Fraction(len(obs_40["pm2"]), 1)) if obs_40["pm2"] else None,
                "fnat_common_pm2_exact": _frac_to_str(sum(obs_40["pm2"], Fraction(0, 1)) / Fraction(len(obs_40["pm2"]), 1)) if obs_40["pm2"] else None,
                "fnat_common_pm4": _frac_to_float(sum(obs_40["pm4"], Fraction(0, 1)) / Fraction(len(obs_40["pm4"]), 1)) if obs_40["pm4"] else None,
                "fnat_spatial_8A": _frac_to_float(sum(obs_40["sp8"], Fraction(0, 1)) / Fraction(len(obs_40["sp8"]), 1)) if obs_40["sp8"] else None,
                "dockq": float(np.mean(obs_40["dockq"])) if obs_40["dockq"] else None,
                "dockq_3terms": {
                    "fnat_term": float(np.mean(obs_40["q_fnat"])) if obs_40["q_fnat"] else None,
                    "irmsd_term": float(np.mean(obs_40["q_irmsd"])) if obs_40["q_irmsd"] else None,
                    "lrmsd_term": float(np.mean(obs_40["q_lrmsd"])) if obs_40["q_lrmsd"] else None,
                },
                "precision_common_pm2": _frac_to_float(sum(obs_40["prec_pm2"], Fraction(0, 1)) / Fraction(len(obs_40["prec_pm2"]), 1)) if obs_40["prec_pm2"] else None,
                "precision_common_pm2_exact": _frac_to_str(sum(obs_40["prec_pm2"], Fraction(0, 1)) / Fraction(len(obs_40["prec_pm2"]), 1)) if obs_40["prec_pm2"] else None,
            },
            "hierarchical_complete_5of5_cells": {
                "fnat_common_pm2": _summarize_endpoint_hierarchy(targets, cm_pm2, is_fraction=True),
                "fnat_common_pm4": _summarize_endpoint_hierarchy(targets, cm_pm4, is_fraction=True),
                "fnat_spatial_8A": _summarize_endpoint_hierarchy(targets, cm_sp8, is_fraction=True),
                "dockq": _summarize_endpoint_hierarchy(targets, cm_dq, is_fraction=False),
                "precision_common_pm2": _summarize_endpoint_hierarchy(targets, cm_pr, is_fraction=True),
            },
            "all_40_sample_pairs": all40,
        }

    # S5 DiD: (Clean_ext - Clean_orig) - (PermNull_ext - PermNull_orig)
    s5_cl_map = {(r["pdb"], r["set"], r["packet"], r["si"]): r for r in s5_macro["Clean_ext_vs_Clean_orig"]["all_40_sample_pairs"]}
    s5_pm_map = {(r["pdb"], r["set"], r["packet"], r["si"]): r for r in s5_macro["PermNull_ext_vs_PermNull_orig"]["all_40_sample_pairs"]}
    did_s5_f, did_s5_q, did_s5_p, did_s5_qf, did_s5_qi, did_s5_ql = [], [], [], [], [], []
    for k in s5_cl_map:
        fc, fp = _parse_frac(s5_cl_map[k]["d_fnat_pm2_exact"]), _parse_frac(s5_pm_map[k]["d_fnat_pm2_exact"])
        qc, qp = s5_cl_map[k]["d_dockq"], s5_pm_map[k]["d_dockq"]
        pc, pp = _parse_frac(s5_cl_map[k]["d_prec_pm2_exact"]), _parse_frac(s5_pm_map[k]["d_prec_pm2_exact"])
        if fc is not None and fp is not None: did_s5_f.append(fc - fp)
        if qc is not None and qp is not None: did_s5_q.append(qc - qp)
        if pc is not None and pp is not None: did_s5_p.append(pc - pp)
        if s5_cl_map[k]["d_q_fnat_term"] is not None and s5_pm_map[k]["d_q_fnat_term"] is not None:
            did_s5_qf.append(s5_cl_map[k]["d_q_fnat_term"] - s5_pm_map[k]["d_q_fnat_term"])
        if s5_cl_map[k]["d_q_irmsd_term"] is not None and s5_pm_map[k]["d_q_irmsd_term"] is not None:
            did_s5_qi.append(s5_cl_map[k]["d_q_irmsd_term"] - s5_pm_map[k]["d_q_irmsd_term"])
        if s5_cl_map[k]["d_q_lrmsd_term"] is not None and s5_pm_map[k]["d_q_lrmsd_term"] is not None:
            did_s5_ql.append(s5_cl_map[k]["d_q_lrmsd_term"] - s5_pm_map[k]["d_q_lrmsd_term"])
    s5_macro["DiD_Clean_minus_PermNull_tail_shift"] = {
        "n_valid_pairs_fnat": len(did_s5_f),
        "fnat_common_pm2": _frac_to_float(sum(did_s5_f, Fraction(0, 1)) / Fraction(len(did_s5_f), 1)) if did_s5_f else None,
        "fnat_common_pm2_exact": _frac_to_str(sum(did_s5_f, Fraction(0, 1)) / Fraction(len(did_s5_f), 1)) if did_s5_f else None,
        "n_valid_pairs_dockq": len(did_s5_q),
        "dockq": float(np.mean(did_s5_q)) if did_s5_q else None,
        "dockq_3terms": {
            "fnat_term": float(np.mean(did_s5_qf)) if did_s5_qf else None,
            "irmsd_term": float(np.mean(did_s5_qi)) if did_s5_qi else None,
            "lrmsd_term": float(np.mean(did_s5_ql)) if did_s5_ql else None,
        },
        "n_valid_pairs_prec_pm2": len(did_s5_p),
        "precision_common_pm2": _frac_to_float(sum(did_s5_p, Fraction(0, 1)) / Fraction(len(did_s5_p), 1)) if did_s5_p else None,
        "precision_common_pm2_exact": _frac_to_str(sum(did_s5_p, Fraction(0, 1)) / Fraction(len(did_s5_p), 1)) if did_s5_p else None,
    }

    # 3) Geometry, Clash, newSN (with explicit Base_U vs_mode_raw = N/A!) & Interface-level precision stats
    geom_summary: Dict[str, Any] = {}
    iface_prec_summary: Dict[str, Any] = {}
    for glbl, ak, mk in [
        ("Base_U", "Base_U", None),
        ("Clean_orig_f003", "Clean", "Orig_90_120"),
        ("Clean_ext_w160", "Clean", "Ext_90_160"),
        ("PermNull_orig_f003", "PermNull", "Orig_90_120"),
        ("PermNull_ext_w160", "PermNull", "Ext_90_160"),
    ]:
        fix8 = [_get_struct(targets_out[p]["sets"][st]["packets"][pid], ak, mk, "fixed_top1")
                for p in targets for st in ("u", "v") for pid in ("P1", "P2")]
        all40 = [_get_struct(targets_out[p]["sets"][st]["packets"][pid], ak, mk, f"s:{si}")
                 for p in targets for st in ("u", "v") for pid in ("P1", "P2") for si in range(5)]
        g_f = _summarize_geometry_records(fix8)
        g_a = _summarize_geometry_records(all40)
        if ak == "Base_U":
            g_f["n_new_sn_vs_mode_raw_gt0"] = None
            g_a["n_new_sn_vs_mode_raw_gt0"] = None
        # Add cumulative <1.5 A clash & newSN pair sums
        for grp, gd in [(fix8, g_f), (all40, g_a)]:
            vg = [r["geometry"] for r in grp if isinstance(r, dict) and isinstance(r.get("geometry"), dict)]
            gd["sum_clashes_lt15_pairs"] = sum(int(g["clashes_lt15"]) for g in vg)
            gd["sum_new_sn_vs_base_raw_pairs"] = sum(int(g["new_same_nonlocal_lt15"]) for g in vg if g.get("new_same_nonlocal_lt15") is not None)
            gd["sum_new_sn_vs_mode_raw_pairs"] = (None if ak == "Base_U" else sum(int(g["new_same_nonlocal_lt15_vs_mode_raw"]) for g in vg if g.get("new_same_nonlocal_lt15_vs_mode_raw") is not None))
        geom_summary[glbl] = {"fixed_top1_8cells": g_f, "all5_40samples": g_a}
        iface_prec_summary[glbl] = {
            "fixed_top1_8cells": _count_iface_level_precision_stats(fix8),
            "all5_40samples": _count_iface_level_precision_stats(all40),
        }

    # Paired clash & newSN shift (Ext vs Orig) for Clean and PermNull separately + DiD
    paired_geom_shift: Dict[str, Any] = {}
    for arm_k in ("Clean", "PermNull"):
        c_inc = c_dec = n_inc = n_dec = 0
        c_d_pairs = n_d_pairs = 0
        for p in targets:
            for st in ("u", "v"):
                for pid in ("P1", "P2"):
                    for si in range(5):
                        sE = _get_struct(targets_out[p]["sets"][st]["packets"][pid], arm_k, "Ext_90_160", f"s:{si}")
                        sO = _get_struct(targets_out[p]["sets"][st]["packets"][pid], arm_k, "Orig_90_120", f"s:{si}")
                        if not (sE and sO and sE.get("geometry") and sO.get("geometry")):
                            continue
                        gE, gO = sE["geometry"], sO["geometry"]
                        fE = not bool(gE["clash_gate_bounded_lt2_zero_lt15"])
                        fO = not bool(gO["clash_gate_bounded_lt2_zero_lt15"])
                        if fE and not fO: c_inc += 1
                        if fO and not fE: c_dec += 1
                        c_d_pairs += int(gE["clashes_lt15"]) - int(gO["clashes_lt15"])
                        bE = (gE.get("new_same_nonlocal_lt15") or 0) > 0
                        bO = (gO.get("new_same_nonlocal_lt15") or 0) > 0
                        if bE and not bO: n_inc += 1
                        if bO and not bE: n_dec += 1
                        n_d_pairs += int(gE.get("new_same_nonlocal_lt15") or 0) - int(gO.get("new_same_nonlocal_lt15") or 0)
        paired_geom_shift[arm_k] = {
            "clash_gate_fail_added_samples": c_inc, "clash_gate_fail_removed_samples": c_dec,
            "clash_lt15_net_delta_pairs": c_d_pairs,
            "new_sn_vs_base_added_samples": n_inc, "new_sn_vs_base_removed_samples": n_dec,
            "new_sn_vs_base_net_delta_pairs": n_d_pairs,
        }

    # 4) Manipulation check (strictly summing to 8) & Exploratory v1/v2 Ledger
    def _manip(ak: str, mk: Optional[str], sf: str) -> Dict[str, Any]:
        ge4 = lt4 = und = tot_s = tot_r = 0
        for p in targets:
            for st in ("u", "v"):
                for pid in ("P1", "P2"):
                    s = _get_struct(targets_out[p]["sets"][st]["packets"][pid], ak, mk, "fixed_top1")
                    sd = (s or {}).get(sf)
                    if not isinstance(sd, dict) or sd.get("n_satisfied") is None:
                        und += 1
                    else:
                        ns, nr = int(sd["n_satisfied"]), int(sd["n_restraints"])
                        tot_s += ns; tot_r += nr
                        if ns >= 4: ge4 += 1
                        else: lt4 += 1
        _require(ge4 + lt4 + und == 8, "Manip triplet must sum to 8")
        return {"n_ge4of5_lt4of5_undetermined": [ge4, lt4, und], "total_satisfied_of_total": [tot_s, tot_r]}

    v1_v2_ledger: Dict[str, Any] = {}
    for pdb in targets:
        pu1, pu2 = targets_out[pdb]["sets"]["u"]["packets"]["P1"], targets_out[pdb]["sets"]["u"]["packets"]["P2"]
        pv1, pv2 = targets_out[pdb]["sets"]["v"]["packets"]["P1"], targets_out[pdb]["sets"]["v"]["packets"]["P2"]
        v1_t, v2_t = {}, {}
        for gname, ak, mk, sk in [
            ("Clean_ext_fixedTop1", "Clean", "Ext_90_160", "fixed_top1"),
            ("Clean_ext_huberTop1", "Clean", "Ext_90_160", "huber_rerank_top1"),
            ("Clean_orig_fixedTop1", "Clean", "Orig_90_120", "fixed_top1"),
            ("PermNull_ext_fixedTop1", "PermNull", "Ext_90_160", "fixed_top1"),
        ]:
            for fk, td in [("joint_pass_v1", v1_t), ("joint_pass_v2", v2_t)]:
                td[gname] = evaluate_target_dual_v2_gate(
                    (_get_struct(pu1, "Base_U", None, "fixed_top1") or {}).get(fk),
                    (_get_struct(pv1, "Base_U", None, "fixed_top1") or {}).get(fk),
                    (_get_struct(pu1, ak, mk, sk) or {}).get(fk),
                    (_get_struct(pv1, ak, mk, sk) or {}).get(fk),
                    (_get_struct(pu2, ak, mk, sk) or {}).get(fk),
                    (_get_struct(pv2, ak, mk, sk) or {}).get(fk),
                    missing=False,
                )
        v1_v2_ledger[pdb] = {"v1_vs_Base_U": v1_t, "v2_vs_Base_U": v2_t}

    return {
        "evidentiary_note": (
            "Exploratory Attempt #2 (Stage-1c) non-equal-cost total-effect summary on 2 already-exposed dev targets "
            "(9N9C, 8CBO). NOT confirmatory; NOT equal-cost timing isolation; Stage-1 FAIL (0d80ced6) unmodified; Stage-2 & late closed."
        ),
        "selectors": selector_summaries,
        "all5_same_index_paired": s5_macro,
        "manipulation_check_fixed_top1": {
            "Base_U_on_Clean": _manip("Base_U", None, "clean_restraint_satisfaction"),
            "Clean_orig_on_Clean": _manip("Clean", "Orig_90_120", "clean_restraint_satisfaction"),
            "Clean_ext_on_Clean": _manip("Clean", "Ext_90_160", "clean_restraint_satisfaction"),
            "PermNull_orig_on_Own": _manip("PermNull", "Orig_90_120", "own_restraint_satisfaction"),
            "PermNull_ext_on_Own": _manip("PermNull", "Ext_90_160", "own_restraint_satisfaction"),
            "PermNull_ext_accidental_on_Clean": _manip("PermNull", "Ext_90_160", "clean_restraint_satisfaction"),
        },
        "matched_interval_reversion": compute_stage1c_matched_interval_reversion(lock1c, arm_by_target_oid),
        "geometry_summary": geom_summary,
        "paired_geometry_shift_ext_vs_orig_all40": paired_geom_shift,
        "interface_level_precision_stats_pm2": iface_prec_summary,
        "exploratory_v1_v2_ledger_vs_Base_U": v1_v2_ledger,
    }


def evaluate_stage1c_locked_run(
    stage1c_dir: Path,
    stage1b_dir: Path,
    stage1_dir: Path,
    sealed_manifest_path: Path,
    *,
    public_summary_path: Path = C2B / "stage1_public_packet_summary.json",
    stage1b_eval_report_path: Optional[Path] = None,
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_stage1c_lock_sha256: Optional[str] = None,
    dockq_runner: Optional[Callable[[Path, List[Dict[str, Any]]], Dict[str, Any]]] = None,
    geom_auditor: Optional[Callable[[Path, float], Dict[str, Any]]] = None,
    sequences_override: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Root-only Stage-1c exploratory eval entry point (scores ONLY 80 new Ext structs; strictly validates reused Stage-1b records)."""
    _reject_optimized_mode()
    t0 = time.perf_counter()

    out_p = stage1c_dir / "stage1c_eval_report.json"
    _require(not out_p.exists() and not out_p.is_symlink(), f"Refusing to overwrite existing report: {out_p}")
    if stage1b_eval_report_path is None:
        stage1b_eval_report_path = stage1b_dir / "stage1b_eval_report.json"

    # 1. STRICT PRE-EVAL BARRIER (zero sealed access)
    lock1c, lock1b, lock1, pub_full, rep1b, topos, coords_1c, coords_1b, coords_1, pre_audit = verify_stage1c_lock_before_eval(
        stage1c_dir, stage1b_dir, stage1_dir, public_summary_path, stage1b_eval_report_path,
        blind_packets_dir=blind_packets_dir,
        enforce_locked_shas=enforce_locked_shas,
        expected_stage1c_lock_sha256=expected_stage1c_lock_sha256,
    )

    # 2. ANCHORED SINGLE-BUFFER SEALED MANIFEST READ
    _require(sealed_manifest_path.exists(), f"Missing sealed manifest: {sealed_manifest_path}")
    sealed_bytes = sealed_manifest_path.read_bytes()
    sealed_sha = sha256_bytes(sealed_bytes)
    _require(sealed_sha == pub_full["sealed_manifest_sha256"] == rep1b["sealed_manifest_sha256"],
             "Sealed manifest SHA mismatch vs public summary / Stage-1b report")
    if enforce_locked_shas:
        _require(sealed_sha == EXPECTED_STAGE1C_SHAS["sealed_manifest_sha256"], "Sealed manifest SHA mismatch vs locked SHA")
    sealed = json.loads(sealed_bytes)

    blind_pkts_by_pdb: Dict[str, Dict[str, Any]] = {}
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for pdb in LOCKED_STAGE1C_TARGETS:
        t_seal = sealed["targets"][pdb]
        _require(t_seal["blind_packets_sha256"] == pub_full["targets"][pdb]["blind_packets_sha256"], f"{pdb}: blind_packets SHA mismatch")
        bp_obj = json.loads((blind_packets_dir / f"{pdb}_blind_packets.json").read_text())
        blind_pkts_by_pdb[pdb] = bp_obj["packets"]
        sel_oids = lock1c["targets"][pdb]["selected_opaque_ids"]
        o2a = t_seal["opaque_to_arm"]
        seen_pairs: Set[Tuple[str, str]] = set()
        arm_by_target_oid[pdb] = {}
        for oid in sel_oids:
            _require(oid in o2a, f"{pdb}: oid {oid} missing from sealed opaque_to_arm")
            pair = (o2a[oid]["packet_id"], o2a[oid]["arm_name"])
            _require(pair not in seen_pairs, f"{pdb}: duplicate sealed mapping {pair}")
            seen_pairs.add(pair)
            arm_by_target_oid[pdb][oid] = pair
        _require(seen_pairs == {(pid, arm) for pid in ("P1", "P2") for arm in ("Clean", "PermNull")},
                 f"{pdb}: bad sealed 4-slot mapping {seen_pairs}")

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

    scope_counts = {
        "n_new_ext_90_160_structs_queued": 0,
        "n_new_ext_90_160_nonfinite_skipped": 0,
        "n_reused_stage1b_base_rows": 0,
        "n_reused_stage1b_orig_clean_rows": 0,
        "n_reused_stage1b_orig_permnull_rows": 0,
        "reuse_validation_checks_passed": 0,
        "no_fixed_top1_backfill_for_other_indices": True,
    }
    targets_out: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for pdb in LOCKED_STAGE1C_TARGETS:
            t_lock1c = lock1c["targets"][pdb]
            t_seal = sealed["targets"][pdb]
            topo = topos[pdb]
            cif_src = Path(t_seal["cif_path"])
            _require(cif_src.exists() and sha256_file(cif_src) == t_seal["cif_sha256"], f"{pdb}: native CIF missing or SHA mismatch")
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
            ch_a_canon, _ = canonical_pred_chain_ids_from_topo(topo)
            pred_entity_cids: Dict[int, List[str]] = {}
            for ei in range(len(all_seqs[pdb])):
                cids_e = sorted({str(ch_a_canon[ai]) for ai in range(len(anames)) if int(ent_tok[a2t[ai]]) == ei})
                pred_entity_cids[ei] = cids_e

            sel_oids = t_lock1c["selected_opaque_ids"]
            pots_by_oid = {
                oid: resolve_opaque_packet_to_potential(blind_pkts_by_pdb[pdb][oid], ent_tok, res_tok, a2t, anames, copy_counts)
                for oid in sel_oids
            }
            clean_oid_by_pid = {pid: oid for oid, (pid, arm) in arm_by_target_oid[pdb].items() if arm == "Clean"}

            base_raw_sn_sets: Dict[Tuple[str, int], Optional[set]] = {}
            pred_items: List[Dict[str, Any]] = []
            cif_map: Dict[str, Path] = {}

            for st in ("u", "v"):
                pt1 = coords_1[pdb][st]
                pt1c = coords_1c[pdb][st]
                for si in range(5):
                    x_b = pt1["Base_U_raw"][si].numpy()
                    base_raw_sn_sets[(st, si)] = (
                        same_type_nonlocal_pair_set(x_b, is_p, is_r, asym_a, res_a, anames, 1.5)
                        if np.isfinite(x_b).all() else None
                    )
                for oid in sel_oids:
                    for si in range(5):
                        tag = f"{oid}__Ext_90_160_RelV2__{st}__{si}"
                        xyz_arr = pt1c[f"{oid}__Ext_90_160_RelV2"][si].numpy()
                        if not np.isfinite(xyz_arr).all():
                            scope_counts["n_new_ext_90_160_nonfinite_skipped"] += 1
                            continue
                        cp = tmp / f"{pdb}_{tag}.cif"
                        write_pred_cif_from_ucache(xyz_arr, topo, cp)
                        pred_items.append({"tag": tag, "path": str(cp), "compute_bound": False})
                        cif_map[tag] = cp
                        scope_counts["n_new_ext_90_160_structs_queued"] += 1

            dq_res = dockq_runner(nat_cif, pred_items) if pred_items else {}

            def _eval_new_ext(tag: str, xyz_np: np.ndarray, st: str, raw_si: int, mode_raw_xyz: np.ndarray) -> Dict[str, Any]:
                if (not np.isfinite(xyz_np).all()) or (tag not in dq_res):
                    return {
                        "valid": False, "primary_invalid_reason": "nonfinite_or_missing_dockq_entry",
                        "dockq": None, "fnat": None, "dockq_3terms": dockq_3terms_from_ifaces({}),
                        "pr_interfaces": {}, "chirality": None, "geometry": None,
                        "joint_pass_v1": None, "joint_pass_v2": None,
                        "copy_map": None, "dockq_chain_map": {},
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
                if (not has_pr) or (not cm_res["primary_map_valid"]):
                    reason = ("no_pr_interfaces" if not has_pr else cm_res["chain_map_status"])
                    return {
                        "valid": False, "primary_invalid_reason": reason,
                        "dockq": None, "fnat": None, "dockq_3terms": dockq_3terms_from_ifaces({}),
                        "pr_interfaces": pr_ifs, "chirality": None, "geometry": None,
                        "joint_pass_v1": None, "joint_pass_v2": None,
                        "copy_map": None, "dockq_chain_map": dq_cmap,
                        "chain_map_status": cm_res["chain_map_status"],
                        "chain_map_match_vs_dockq": cm_res["chain_map_match_vs_dockq"],
                        "pred_contacts": pred_c, "present_chains": pres_ch, "xyz_np": xyz_np,
                    }

                q_val, fn_val, cmap = float(dq["pr_dockq"]), float(dq["pr_fnat"]), cm_res["active_map"]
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
                            P_pts.append(pxyz); Q_pts.append(qxyz)
                chir = chirality_mirror_diagnostic(np.array(P_pts), np.array(Q_pts)) if len(P_pts) >= 3 else {
                    "rmsd_det_pos1_A": None, "rmsd_det_neg1_A": None, "mirror_preferred": None
                }

                geom = geom_auditor(cif_map[tag], rna_c1_exp)
                sn_cur = same_type_nonlocal_pair_set(xyz_np, is_p, is_r, asym_a, res_a, anames, 1.5)
                raw_base_sn = base_raw_sn_sets[(st, int(raw_si))]
                geom["same_nonlocal_lt15_total"] = len(sn_cur)
                if raw_base_sn is None:
                    geom["new_same_nonlocal_lt15"] = None
                    geom["raw_base_missing_or_nonfinite"] = True
                else:
                    geom["new_same_nonlocal_lt15"] = len(sn_cur - raw_base_sn)
                    geom["raw_base_missing_or_nonfinite"] = False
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
                jp2 = None if geom["new_same_nonlocal_lt15"] is None else bool(v1 and (geom["new_same_nonlocal_lt15"] == 0))
                return {
                    "valid": True, "primary_invalid_reason": None,
                    "dockq": q_val, "fnat": fn_val,
                    "dockq_3terms": dockq_3terms_from_ifaces(pr_ifs),
                    "pr_interfaces": pr_ifs, "chirality": chir, "geometry": geom,
                    "joint_pass_v1": v1, "joint_pass_v2": jp2,
                    "copy_map": cmap, "dockq_chain_map": dq_cmap,
                    "chain_map_status": cm_res["chain_map_status"],
                    "chain_map_match_vs_dockq": cm_res["chain_map_match_vs_dockq"],
                    "pred_contacts": pred_c, "present_chains": pres_ch, "xyz_np": xyz_np,
                }

            t_out: Dict[str, Any] = {"pdb": pdb, "primary_iface": t_seal["primary_iface"], "coverage": t_seal["coverage"], "sets": {}}
            for st in ("u", "v"):
                sd1c = t_lock1c["sets"][st]
                pt1c = coords_1c[pdb][st]
                fix_idx = int(sd1c["stage1_fixed_top1_idx"])
                rep1b_set = rep1b["targets"][pdb]["sets"][st]
                _require(int(rep1b_set["fixed_base_top1_idx"]) == fix_idx, f"{pdb} {st}: rep1b fixed_top1_idx mismatch")

                unblind_packets: Dict[str, Dict[str, Any]] = {"P1": {}, "P2": {}}
                for oid in sel_oids:
                    pid, arm_name = arm_by_target_oid[pdb][oid]
                    p_seal = t_seal["packets"][pid]
                    cm_p, cm_r = p_seal["common_mask_endpoints_by_entity"]["prot"], p_seal["common_mask_endpoints_by_entity"]["rna"]
                    cl_p, cl_r = p_seal["clean_only_endpoints_by_entity"]["prot"], p_seal["clean_only_endpoints_by_entity"]["rna"]
                    own_pot = pots_by_oid[oid]
                    clean_pot = pots_by_oid[clean_oid_by_pid[pid]]
                    rep1b_arm = rep1b_set["packets"][pid][arm_name]
                    _require(rep1b_arm["opaque_id"] == oid,
                             f"{pdb} {st} {pid} {arm_name}: reused Stage-1b opaque_id mismatch ({rep1b_arm['opaque_id']} != {oid})!")

                    def _unres_eval(ev_s: Dict[str, Any], ep_p: Dict[str, List[int]], ep_r: Dict[str, List[int]], mode: str) -> Dict[str, Any]:
                        cmap = ev_s.get("copy_map") or {}
                        can_eval = bool(ev_s.get("valid", False) and cmap)
                        per_if = {}
                        for ik, nc in nat_contacts.items():
                            im = if_meta[ik]
                            if can_eval and (im["prot_asym"] in cmap) and (im["rna_asym"] in cmap):
                                pc_ch, rc_ch = cmap[im["prot_asym"]], cmap[im["rna_asym"]]
                                present = (pc_ch in ev_s["present_chains"]) and (rc_ch in ev_s["present_chains"])
                                p_cset = ev_s["pred_contacts"].get(f"{pc_ch}:{rc_ch}", set()) if present else None
                            else:
                                present = False
                                p_cset = None
                            ep_pl, ep_rl = ep_p.get(str(im["prot_entity"]), []), ep_r.get(str(im["rna_entity"]), [])
                            if mode == "pm2": fn, mh = make_sequence_mask_fn(ep_pl, ep_rl, 2)
                            elif mode == "pm4": fn, mh = make_sequence_mask_fn(ep_pl, ep_rl, 4)
                            else:
                                ca_ch = parsed_nat["coords"][(im["prot_entity"], im["prot_asym"])]
                                c1_ch = parsed_nat["coords"][(im["rna_entity"], im["rna_asym"])]
                                m_px = [parsed_nat["coords"][(im["prot_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["prot_entity"]] for r in ep_pl if r in parsed_nat["coords"][(im["prot_entity"], a)]]
                                m_rx = [parsed_nat["coords"][(im["rna_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["rna_entity"]] for r in ep_rl if r in parsed_nat["coords"][(im["rna_entity"], a)]]
                                fn, mh = make_spatial_mask_fn(ca_ch, c1_ch, m_px, m_rx, radius_A=8.0)
                            per_if[ik] = compute_unrestrained_precision_and_fnat_single_iface(nc, p_cset, fn, mh, pred_chains_present=present)
                        return aggregate_interfaces_dual_with_precision(per_if)

                    def _pack_ext(ev_s: Dict[str, Any], si_val: Optional[int], pair_diff_rec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
                        xyz_s = ev_s.get("xyz_np")
                        blk = {
                            "idx": si_val, "valid": bool(ev_s.get("valid", False)),
                            "primary_invalid_reason": ev_s.get("primary_invalid_reason"),
                            "dockq": ev_s.get("dockq"), "fnat": ev_s.get("fnat"),
                            "dockq_3terms": ev_s.get("dockq_3terms"), "pr_interfaces": ev_s.get("pr_interfaces"),
                            "chirality": ev_s.get("chirality"), "geometry": ev_s.get("geometry"),
                            "joint_pass_v1": ev_s.get("joint_pass_v1"), "joint_pass_v2": ev_s.get("joint_pass_v2"),
                            "copy_map": ev_s.get("copy_map"), "dockq_chain_map": ev_s.get("dockq_chain_map"),
                            "chain_map_status": ev_s.get("chain_map_status"),
                            "chain_map_match_vs_dockq": ev_s.get("chain_map_match_vs_dockq"),
                            "own_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, own_pot) if (xyz_s is not None and np.isfinite(xyz_s).all()) else None),
                            "clean_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, clean_pot) if (xyz_s is not None and np.isfinite(xyz_s).all()) else None),
                            "unres_common_pm2": _unres_eval(ev_s, cm_p, cm_r, "pm2"),
                            "unres_common_pm4": _unres_eval(ev_s, cm_p, cm_r, "pm4"),
                            "unres_spatial_8A": _unres_eval(ev_s, cm_p, cm_r, "sp8"),
                            "unres_clean_only_pm2": _unres_eval(ev_s, cl_p, cl_r, "pm2"),
                            "blind_pair_diffs_vs_orig_base": pair_diff_rec,
                        }
                        # Cross-verify new_same_nonlocal_lt15 against blind pair diff when valid!
                        if blk["valid"] and pair_diff_rec is not None and blk["geometry"] is not None:
                            _require(blk["geometry"]["new_same_nonlocal_lt15"] == pair_diff_rec["ext_rel_vs_base_raw"]["added"],
                                     f"{pdb} {st} {oid} s={si_val}: new_same_nonlocal_lt15 mismatch vs blind pair_diffs!")
                            _require(blk["geometry"]["new_same_nonlocal_lt15_vs_mode_raw"] == pair_diff_rec["ext_rel_vs_ext_raw"]["added"],
                                     f"{pdb} {st} {oid} s={si_val}: new_same_nonlocal_lt15_vs_mode_raw mismatch vs blind pair_diffs!")
                        return blk

                    pm1c = sd1c["packets"][oid]
                    ext_meta = pm1c["Ext_90_160_Tail"]
                    pdiffs_5 = pm1c["blind_same_nonlocal_lt15_pair_diffs"]
                    packed_ext = [
                        _pack_ext(
                            _eval_new_ext(
                                f"{oid}__Ext_90_160_RelV2__{st}__{si}",
                                pt1c[f"{oid}__Ext_90_160_RelV2"][si].numpy(),
                                st, si,
                                pt1c[f"{oid}__Ext_90_160_raw"][si].numpy(),
                            ),
                            si, pdiffs_5[si],
                        )
                        for si in range(5)
                    ]

                    # Validate & reuse Stage-1b Orig_90_120 (Clean & PermNull) + Base_U (under Clean)
                    pt1 = coords_1[pdb][st]
                    pt1b = coords_1b[pdb][st]
                    orig_mode_1b = rep1b_arm["modes"]["W_early_f003"]
                    orig_all5 = orig_mode_1b.get("all5_structs")
                    _require(isinstance(orig_all5, list) and len(orig_all5) == 5, f"{pdb} {st} {oid}: missing Stage-1b all5_structs (no fixed_top1 backfill allowed!)")
                    _require(orig_mode_1b.get("fixed_top1") == orig_all5[fix_idx], f"{pdb} {st} {oid}: reused Orig fixed_top1 != all5_structs[fix_idx]")
                    orig_coord_digests: List[str] = []
                    for si in range(5):
                        cdig = _validate_reused_stage1b_struct(
                            orig_all5[si], packed_ext[si], si, parsed_nat["entity_asyms"], pred_entity_cids,
                            pt1b[f"{oid}__W_early_f003_RelV2"][si].numpy(),
                            own_pot, clean_pot, base_raw_sn_sets[(st, si)],
                            is_p, is_r, asym_a, res_a, anames,
                            f"{pdb}.{st}.{pid}.{arm_name}.Orig[{si}]",
                        )
                        orig_coord_digests.append(cdig)
                        if orig_all5[si].get("valid") and orig_all5[si].get("geometry"):
                            _require(orig_all5[si]["geometry"]["new_same_nonlocal_lt15"] == pdiffs_5[si]["orig_rel_vs_base_raw"]["added"],
                                     f"{pdb} {st} {oid} s={si}: reused Orig new_same_nonlocal_lt15 mismatch vs blind pair_diffs!")
                        scope_counts["reuse_validation_checks_passed"] += 1
                    if arm_name == "Clean":
                        scope_counts["n_reused_stage1b_orig_clean_rows"] += 5
                    else:
                        scope_counts["n_reused_stage1b_orig_permnull_rows"] += 5

                    arm_rec: Dict[str, Any] = {
                        "opaque_id": oid,
                        "timings": {
                            "combined_shared_wall_s": pm1c["combined_shared_wall_s"],
                            "prefix_wall_s": pm1c["prefix_0_120"]["wall_s"],
                            "orig_tail_wall_s": pm1c["Orig_90_120_Replay"]["tail_wall_s"],
                            "ext_tail_wall_s": ext_meta["tail_wall_s"],
                            "ext_post_s": ext_meta["post_s"],
                            "ext_rerank_s": ext_meta["rerank_s"],
                        },
                        "modes": {
                            "Orig_90_120": {
                                "reused_from_stage1b_report": True,
                                "reused_coord_digests16": orig_coord_digests,
                                "fixed_top1": orig_all5[fix_idx],
                                "huber_rerank_top1": orig_mode_1b["huber_rerank_top1"],
                                "native_top1": orig_mode_1b["native_top1"],
                                "all5_structs": orig_all5,
                            },
                            "Ext_90_160": {
                                "reused_from_stage1b_report": False,
                                "fixed_top1": packed_ext[fix_idx],
                                "huber_rerank_top1": (packed_ext[ext_meta["huber_rerank_idx"]] if ext_meta["huber_rerank_idx"] is not None else _pack_ext({"valid": False}, None)),
                                "native_top1": (packed_ext[ext_meta["native_top1_idx"]] if ext_meta["native_top1_idx"] is not None else _pack_ext({"valid": False}, None)),
                                "all5_structs": packed_ext,
                            },
                        },
                    }

                    if arm_name == "Clean":
                        base_all5 = rep1b_arm.get("Base_U_all5")
                        _require(isinstance(base_all5, list) and len(base_all5) == 5, f"{pdb} {st} {pid}: missing Stage-1b Base_U_all5 (no fixed_top1 backfill allowed!)")
                        _require(rep1b_arm.get("Base_U_fixedTop1") == base_all5[fix_idx], f"{pdb} {st} {pid}: reused Base_U_fixedTop1 != Base_U_all5[fix_idx]")
                        base_coord_digests: List[str] = []
                        for si in range(5):
                            cdig_b = _validate_reused_stage1b_struct(
                                base_all5[si], packed_ext[si], si, parsed_nat["entity_asyms"], pred_entity_cids,
                                pt1["Base_U_RelV2"][si].numpy(),
                                clean_pot, clean_pot, base_raw_sn_sets[(st, si)],
                                is_p, is_r, asym_a, res_a, anames,
                                f"{pdb}.{st}.{pid}.Base_U[{si}]",
                            )
                            base_coord_digests.append(cdig_b)
                            scope_counts["reuse_validation_checks_passed"] += 1
                        scope_counts["n_reused_stage1b_base_rows"] += 5
                        arm_rec["Base_U_reused_coord_digests16"] = base_coord_digests
                        arm_rec["Base_U_all5"] = base_all5
                        arm_rec["Base_U_fixedTop1"] = base_all5[fix_idx]

                    unblind_packets[pid][arm_name] = arm_rec

                t_out["sets"][st] = {
                    "fixed_base_top1_idx": fix_idx,
                    "w_ext_tfg_zero_max_step_parity_all_200": float(sd1c["w_ext_tfg_zero_max_step_parity_all_200"]),
                    "packets": unblind_packets,
                }
            targets_out[pdb] = t_out

    report = {
        "schema": "phase5_card2b_stage1c_tail_eval_report_v1",
        "evidentiary_label": (
            "Exploratory Attempt #2 (Stage-1c, non-equal-cost tail-window extension 90..160 even vs 90..120 even, f=0.003) "
            "on Two Exposed Dev Targets (9N9C, 8CBO). NOT Confirmatory; Stage-1 FAIL (0d80ced6) Unmodified; Stage-2 & late Strictly Closed."
        ),
        "adapter_sha256": sha256_file(Path(__file__)),
        "frozen_eval_v5_sha256": sha256_file(C2B / "eval_phase5_card2b_stage1.py"),
        "frozen_stage1b_report_sha256": sha256_file(stage1b_eval_report_path),
        "sealed_manifest_sha256": sealed_sha,
        "pre_eval_audit": pre_audit,
        "evaluation_scope_manifest": scope_counts,
        "targets_order": list(LOCKED_STAGE1C_TARGETS),
        "targets": targets_out,
        "exploratory_summary": build_stage1c_summary(targets_out, lock1c, arm_by_target_oid),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }
    out_p.write_text(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Comprehensive Zero-Reference Synthetic Smoke Test (Runnable as `nobody`)
# ---------------------------------------------------------------------------

def run_smoke_test(smoke_out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Zero-reference synthetic E2E + ALL Codex #1 §89 negative tamper tests (runnable as `nobody`)."""
    _reject_optimized_mode()
    checks: Dict[str, Any] = {"uid": os.getuid()}
    checks["real_bound_worker_smoke"] = _run_real_bound_worker_smoke()

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        s1_dir, s1b_dir, s1c_dir = tmp / "s1", tmp / "s1b", tmp / "s1c"
        bp_dir, ref_dir = tmp / "bp", tmp / "refs"
        for d in (s1_dir, s1b_dir, s1c_dir, bp_dir, ref_dir):
            d.mkdir(parents=True)

        seqs = {
            "9N9C": [
                {"entity_type": "proteinChain", "sequence": "ACDEFG", "length": 6, "count": 2},
                {"entity_type": "rnaSequence", "sequence": "AUGCAU", "length": 6, "count": 1},
            ],
            "8CBO": [
                {"entity_type": "proteinChain", "sequence": "ACDEFG", "length": 6, "count": 1},
                {"entity_type": "rnaSequence", "sequence": "AUGCAU", "length": 6, "count": 1},
            ],
        }
        pub_targets, sealed_targets = {}, {}
        lock1_t, lock1b_t, lock1c_t = {}, {}, {}

        def _fake_geom(_cif_p: Path, _rna_sign: float) -> Dict[str, Any]:
            return {
                "clashes_lt2": 0, "clashes_lt15": 0, "clash_cap_lt2": 10,
                "breaks_cn": 0, "breaks_op": 0, "chiral_flips_prot": 0, "chiral_flips_rna": 0,
                "ring_piercings": 0, "clash_gate_bounded_lt2_zero_lt15": True,
            }

        def _make_fake_dockq(fail_pdb: Optional[str] = None, fail_tag: Optional[str] = None):
            def _runner(nat_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
                is_9 = "9N9C" in nat_cif.name
                cm = {"A": "A", "B": "B", "C": "C"} if is_9 else {"A": "A", "B": "B"}
                ik = "A:C" if is_9 else "A:B"
                out = {}
                for it in pred_items:
                    tag = it["tag"]
                    if fail_tag and tag == fail_tag and (fail_pdb is None or fail_pdb in nat_cif.name):
                        out[tag] = {"n_pr_ifaces": 1, "pr_dockq": 0.4, "pr_fnat": 0.5,
                                    "pr_interfaces": {ik: {"fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0, "DockQ": 0.4}},
                                    "chain_map": {"A": "A"}}
                        continue
                    q = 0.42 if "Ext_90_160" in tag else (0.35 if "f003" in tag else 0.20)
                    si = int(tag.split("__")[-1])
                    q = round(q + 0.01 * si, 6)
                    out[tag] = {"n_pr_ifaces": 1, "pr_dockq": q, "pr_fnat": 0.5,
                                "pr_interfaces": {ik: {"fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0, "DockQ": q}},
                                "chain_map": dict(cm)}
                return out
            return _runner

        for pdb in LOCKED_STAGE1C_TARGETS:
            nat_p = ref_dir / f"{pdb}_nat.cif.gz"
            topo, xyz_nat = _make_synthetic_cif_gz(nat_p, seqs[pdb], pdb)
            n_atoms = xyz_nat.shape[0]
            parsed_nat = parse_cif_label_atoms(nat_p, seqs[pdb])
            for d in (s1_dir / pdb, s1b_dir / pdb, s1c_dir / pdb):
                d.mkdir(parents=True)
                torch.save(topo, d / f"{pdb}_topology.pt")
            topo_sha = sha256_file(s1_dir / pdb / f"{pdb}_topology.pt")

            oids = ["pkt_00", "pkt_01", "pkt_02", "pkt_03"]
            bp_pkts = {
                oid: {
                    "opaque_id": oid, "denom_k": 5.0,
                    "restraints": [{"entity_a": 0, "res_a": (1 if oi % 2 == 0 else 2), "atom_a": "CA",
                                    "entity_b": 1, "res_b": (1 if oi % 2 == 0 else 2), "atom_b": "C1'",
                                    "upper_A": 18.0, "weight": 1.0}],
                }
                for oi, oid in enumerate(oids)
            }
            bp_p = bp_dir / f"{pdb}_blind_packets.json"
            bp_p.write_text(json.dumps({"pdb": pdb, "packets": bp_pkts}, indent=2))
            bp_sha = sha256_file(bp_p)
            pub_targets[pdb] = {"blind_packets_sha256": bp_sha}
            sealed_targets[pdb] = {
                "cif_path": str(nat_p), "cif_sha256": sha256_file(nat_p), "blind_packets_sha256": bp_sha,
                "primary_iface": list(parsed_nat["native_contacts"].keys())[0],
                "coverage": {"n_ifaces": len(parsed_nat["native_contacts"])},
                "opaque_to_arm": {
                    "pkt_00": {"packet_id": "P1", "arm_name": "Clean"},
                    "pkt_01": {"packet_id": "P2", "arm_name": "Clean"},
                    "pkt_02": {"packet_id": "P1", "arm_name": "PermNull"},
                    "pkt_03": {"packet_id": "P2", "arm_name": "PermNull"},
                },
                "packets": {
                    "P1": {"common_mask_endpoints_by_entity": {"prot": {"0": [1]}, "rna": {"1": [1]}},
                           "clean_only_endpoints_by_entity": {"prot": {"0": [1]}, "rna": {"1": [1]}}},
                    "P2": {"common_mask_endpoints_by_entity": {"prot": {"0": [2]}, "rna": {"1": [2]}},
                           "clean_only_endpoints_by_entity": {"prot": {"0": [2]}, "rna": {"1": [2]}}},
                },
            }

            is_p = topo["is_prot_atom"].numpy().astype(bool)
            is_r = topo["is_rna_atom"].numpy().astype(bool)
            a2t = topo["atom_to_token_idx"].numpy()
            asym_a = topo["asym_id"].numpy()[a2t]
            res_a = topo["residue_index"].numpy()[a2t]
            anames = topo["atom_names"]

            sets1, sets1b, sets1c = {}, {}, {}
            for st_i, st in enumerate(("u", "v")):
                fix = 1 if st == "u" else 2
                base_x = torch.stack([xyz_nat + torch.tensor([0.0, 2.5 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                orig_x = torch.stack([xyz_nat + torch.tensor([0.0, 1.5 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                ext_x = torch.stack([xyz_nat + torch.tensor([0.0, 0.2 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                perm_o = torch.stack([xyz_nat + torch.tensor([0.0, 2.8 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                perm_e = torch.stack([xyz_nat + torch.tensor([0.0, 2.9 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])

                pt1_d = {"Base_U_raw": base_x.clone(), "Base_U_RelV2": base_x.clone()}
                pt1b_d = {"Base_U_raw_repro": base_x.clone()}
                pt1c_d = {"Base_U_raw_repro": base_x.clone()}
                pk1, pk1b, pk1c = {}, {}, {}

                for oid in oids:
                    is_cl = oid in ("pkt_00", "pkt_01")
                    ox = orig_x if is_cl else perm_o
                    ex = ext_x if is_cl else perm_e
                    pt1_d[f"{oid}__W_early_raw"] = ox.clone(); pt1_d[f"{oid}__W_early_RelV2"] = ox.clone()
                    pt1b_d[f"{oid}__W_early_f003_raw"] = ox.clone(); pt1b_d[f"{oid}__W_early_f003_RelV2"] = ox.clone()
                    pt1c_d[f"{oid}__Orig_90_120_raw_repro"] = ox.clone()
                    pt1c_d[f"{oid}__Ext_90_160_raw"] = ex.clone(); pt1c_d[f"{oid}__Ext_90_160_RelV2"] = ex.clone()

                    logs16_1b = []
                    logs16_1c = []
                    for g in range(16):
                        th = 160.0 - 8.0 * g
                        row_b = {
                            "step": 90 + 2 * g, "sigma": th / 1.8, "t_hat": th,
                            "pre_grad_loss_per_sample": [10.0] * 5, "pre_nograd_loss_per_sample": [10.0 - 0.2 * g] * 5,
                            "post_nograd_loss_per_sample": [8.0 - 0.2 * g] * 5, "max_abs_y_minus_b": 0.0,
                            "pre_grad_n_active": [1] * 5, "pre_nograd_n_active": [1] * 5, "post_nograd_n_active": [1] * 5,
                            "pre_nograd_sat_count": [0] * 5, "post_nograd_sat_count": [0] * 5,
                            "pre_nograd_per_restraint_loss": [[10.0]] * 5, "post_nograd_per_restraint_loss": [[8.0]] * 5,
                            "updated_mask": [True] * 5, "fallback_mask": [False] * 5,
                            "pre_nan_to_num_nonfinite_grad_count": 0, "g_rms": [0.0008] * 5,
                            "proposed_dx_rms": [1.0] * 5, "applied_dx_rms": [1.0] * 5, "applied_dx_peak": [2.0] * 5,
                            "atom_cap_A": 2.5 * th, "atom_cap_ratio": [0.1] * 5, "step_delta_rms": [0.9] * 5,
                            "saturated_frac": 0.0, "n_fallback": 0, "n_nonfinite_cand": 0,
                            "n_nonfinite_after_fallback": 0, "vjp_s": 0.1,
                        }
                        logs16_1b.append(row_b)
                        logs16_1c.append(dict(row_b, gamma=0.8))

                    logs20_tail = []
                    for g in range(20):
                        st_n = 122 + 2 * g
                        th = 30.0 - 1.4 * g
                        logs20_tail.append({
                            "step": st_n, "sigma": th / (1.8 if st_n < 160 else 1.0), "t_hat": th,
                            "gamma": (0.8 if st_n < 160 else 0.0),
                            "pre_grad_loss_per_sample": [6.0] * 5, "pre_nograd_loss_per_sample": [6.0 - 0.1 * g] * 5,
                            "post_nograd_loss_per_sample": [5.0 - 0.1 * g] * 5, "max_abs_y_minus_b": 0.0,
                            "updated_mask": [True] * 5, "fallback_mask": [False] * 5,
                            "pre_nan_to_num_nonfinite_grad_count": 0, "g_rms": [0.0005] * 5,
                            "applied_dx_rms": [0.5] * 5, "atom_cap_A": 2.5 * th, "atom_cap_ratio": [0.1] * 5,
                            "n_fallback": 0, "n_nonfinite_after_fallback": 0,
                        })
                    tail79_o = [{"step": s, "gamma": (0.8 if s <= 159 else 0.0), "is_guided_step": False,
                                 "L_b_pre": [5.0] * 5, "L_b_adopted": [5.0] * 5, "L_x_next": [5.0] * 5} for s in range(121, 200)]
                    tail79_e = [{"step": s, "gamma": (0.8 if s <= 159 else 0.0), "is_guided_step": (s in range(122, 161, 2)),
                                 "L_b_pre": [3.0] * 5, "L_b_adopted": [2.5] * 5, "L_x_next": [2.5] * 5} for s in range(121, 200)]
                    scores = [0.5 + 0.05 * si for si in range(5)]
                    hl = [2.0 - 0.1 * si for si in range(5)]
                    pdiffs = compute_blind_pairset_diffs(base_x, ox, ox, ex, ex, is_p, is_r, asym_a, res_a, anames, 1.5)

                    pk1[oid] = {"W_early": {"native_top1_idx": 4, "huber_rerank_idx": 4, "huber_invalid": 0, "wall_s": 10.0, "marginal_s": 12.0}}
                    pk1b[oid] = {"W_early_f003": {
                        "wall_s": 10.0, "post_s": 2.0, "rerank_s": 0.01, "marginal_s": 12.01, "extra_forward_calls": 32,
                        "finite_raw": [True] * 5, "finite_rel": [True] * 5, "n_nonfinite_raw": 0,
                        "native_top1_idx": 4, "huber_rerank_idx": 4, "huber_invalid": 0,
                        "raw_final_huber_losses": hl, "raw_final_sat_counts": [1] * 5,
                        "huber_losses_rel": hl, "rel_final_sat_counts": [1] * 5,
                        "ranking_scores": scores, "vjp_logs": logs16_1b,
                    }}
                    pk1c[oid] = {
                        "combined_shared_wall_s": 20.0,
                        "prefix_0_120": {"wall_s": 8.0, "extra_forward_calls": 32, "cmp_vs_stage1b_53320ce1": {"passed": True}, "vjp_logs_90_120": logs16_1c},
                        "fork_parity": {"fork_after_step": 120, "step121_exact_equal": True, "step121_max_diff": 0.0,
                                        "step122_pre_x_exact_equal": True, "step122_pre_x_max_diff": 0.0,
                                        "step122_pre_b_exact_equal": True, "step122_pre_b_max_diff": 0.0},
                        "Orig_90_120_Replay": {"tail_wall_s": 4.0, "tail_step_logs_121_199": tail79_o},
                        "Ext_90_160_Tail": {
                            "tail_wall_s": 8.0, "post_s": 2.0, "rerank_s": 0.01,
                            "finite_raw": [True] * 5, "finite_rel": [True] * 5, "n_nonfinite_raw": 0,
                            "native_top1_idx": 4, "huber_rerank_idx": 4, "huber_invalid": 0,
                            "raw_final_huber_losses": hl, "raw_final_sat_counts": [1] * 5,
                            "huber_losses_rel": hl, "rel_final_sat_counts": [1] * 5,
                            "ranking_scores": scores, "tail_vjp_logs_122_160": logs20_tail, "tail_step_logs_121_199": tail79_e,
                        },
                        "blind_same_nonlocal_lt15_pair_diffs": pdiffs,
                    }

                p1_p = s1_dir / pdb / f"{pdb}_{st}_coords.pt"
                p1b_p = s1b_dir / pdb / f"{pdb}_{st}_f003_coords.pt"
                p1c_p = s1c_dir / pdb / f"{pdb}_{st}_ext160_coords.pt"
                torch.save(pt1_d, p1_p); torch.save(pt1b_d, p1b_p); torch.save(pt1c_d, p1c_p)
                sets1[st] = {"base_seed": 100 + st_i, "tape5_sha256": "a" * 64, "base5_native_top1_idx": fix, "coords_pt_sha256": sha256_file(p1_p), "packets": pk1}
                sets1b[st] = {"base_seed": 100 + st_i, "tape5_sha256": "a" * 64, "stage1_coords_pt_sha256": sha256_file(p1_p),
                              "stage1_base_u_raw_repro_exact_equal": True, "stage1_base_u_raw_repro_max_diff": 0.0,
                              "stage1_fixed_top1_idx": fix, "tfg_zero_max_step_parity_all_200": 0.0, "coords_pt_sha256": sha256_file(p1b_p), "packets": pk1b}
                sets1c[st] = {"base_seed": 100 + st_i, "tape5_sha256": "a" * 64, "stage1_coords_pt_sha256": sha256_file(p1_p),
                              "stage1b_coords_pt_sha256": sha256_file(p1b_p), "stage1_base_u_raw_repro_exact_equal": True,
                              "stage1_base_u_raw_repro_max_diff": 0.0, "stage1_fixed_top1_idx": fix,
                              "w_ext_tfg_zero_max_step_parity_all_200": 0.0, "coords_pt_sha256": sha256_file(p1c_p), "packets": pk1c}

            lock1_t[pdb] = {"pdb": pdb, "target_seed_id": TARGET_SEED_ID[pdb], "blind_packets_sha256": bp_sha, "topology_sha256": topo_sha, "n_atoms": n_atoms, "sets": sets1}
            lock1b_t[pdb] = {"pdb": pdb, "target_seed_id": TARGET_SEED_ID[pdb], "selected_opaque_ids": oids, "trunk_target_key": f"c2b_s1_{pdb}_off",
                             "msa_seed_tag": "s=20261228", "msa_tape_sha": "b" * 64, "blind_packets_sha256": bp_sha, "topology_sha256": topo_sha, "n_atoms": n_atoms, "sets": sets1b}
            lock1c_t[pdb] = {"pdb": pdb, "target_seed_id": TARGET_SEED_ID[pdb], "selected_opaque_ids": oids, "trunk_target_key": f"c2b_s1_{pdb}_off",
                             "msa_seed_tag": "s=20261228", "msa_tape_sha": "b" * 64, "blind_packets_sha256": bp_sha, "topology_sha256": topo_sha, "n_atoms": n_atoms, "sets": sets1c}
            (s1b_dir / pdb / f"{pdb}_stage1b_lock.json").write_text(json.dumps(lock1b_t[pdb]))
            (s1c_dir / pdb / f"{pdb}_stage1c_lock.json").write_text(json.dumps(lock1c_t[pdb]))

        sealed_p = ref_dir / "sealed_manifest.json"
        sealed_p.write_text(json.dumps({"targets": sealed_targets}))
        pub_p = tmp / "pub.json"
        pub_p.write_text(json.dumps({"sealed_manifest_sha256": sha256_file(sealed_p), "targets": pub_targets}))
        (s1_dir / "stage1_blind_lock.json").write_text(json.dumps({"targets": lock1_t}))
        (s1b_dir / "stage1b_diag_blind_lock.json").write_text(json.dumps({
            "schema": "phase5_card2b_stage1b_diag_lock_v2", "vjp_rms_floor": 0.003, "vjp_budget": 0.08,
            "vjp_atom_cap_mult": 2.5, "huber_delta_A": 4.0, "W_EARLY": list(W_EARLY),
            "targets_order": list(LOCKED_STAGE1C_TARGETS), "targets": lock1b_t,
        }))
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(json.dumps({
            "schema": "phase5_card2b_stage1c_tail_lock_v2", "vjp_rms_floor": 0.003, "vjp_budget": 0.08,
            "vjp_atom_cap_mult": 2.5, "huber_delta_A": 4.0, "W_EARLY": list(W_EARLY), "W_TAIL": list(W_TAIL),
            "W_EXT": list(W_EXT), "fork_after_step": 120, "targets_order": list(LOCKED_STAGE1C_TARGETS), "targets": lock1c_t,
        }))

        # Build genuine synthetic Stage-1b eval report using the frozen Stage-1b evaluator!
        from eval_phase5_card2b_stage1b_diag import evaluate_stage1b_locked_run
        # Minimal matching synthetic Stage-1 report for Stage-1b bootstrap
        rep1_boot = {"targets": {}}
        for pdb in LOCKED_STAGE1C_TARGETS:
            nat_p = ref_dir / f"{pdb}_nat.cif.gz"
            parsed_nat = parse_cif_label_atoms(nat_p, seqs[pdb])
            nat_c = {ik: {(int(a), int(b)) for a, b in cs} for ik, cs in parsed_nat["native_contacts"].items()}
            if_m = parsed_nat["iface_meta"]
            topo = torch.load(s1_dir / pdb / f"{pdb}_topology.pt", map_location="cpu", weights_only=False)
            is_p, is_r = topo["is_prot_atom"].numpy().astype(bool), topo["is_rna_atom"].numpy().astype(bool)
            a2t = topo["atom_to_token_idx"].numpy()
            asym_a, res_a, anames = topo["asym_id"].numpy()[a2t], topo["residue_index"].numpy()[a2t], topo["atom_names"]
            rep1_sets = {}
            for st in ("u", "v"):
                fix = lock1_t[pdb]["sets"][st]["base5_native_top1_idx"]
                pt1 = torch.load(s1_dir / pdb / f"{pdb}_{st}_coords.pt", map_location="cpu", weights_only=True)
                rep1_pkts = {}
                for pid, cl_oid in [("P1", "pkt_00"), ("P2", "pkt_01")]:
                    ps = sealed_targets[pdb]["packets"][pid]
                    cm_p, cm_r = ps["common_mask_endpoints_by_entity"]["prot"], ps["common_mask_endpoints_by_entity"]["rna"]
                    cl_p, cl_r = ps["clean_only_endpoints_by_entity"]["prot"], ps["clean_only_endpoints_by_entity"]["rna"]
                    def _su(xnp, ep_p, ep_r, md):
                        pc, _, _ = extract_pred_heavy_contacts_by_cid(xnp, topo, 5.0)
                        pif = {}
                        for ik, nc in nat_c.items():
                            im = if_m[ik]
                            pcs = pc.get(f"{im['prot_asym']}:{im['rna_asym']}", set())
                            fn, mh = (make_sequence_mask_fn(ep_p.get(str(im["prot_entity"]), []), ep_r.get(str(im["rna_entity"]), []), 2 if md == "pm2" else 4)
                                      if md != "sp8" else make_spatial_mask_fn(
                                          parsed_nat["coords"][(im["prot_entity"], im["prot_asym"])],
                                          parsed_nat["coords"][(im["rna_entity"], im["rna_asym"])],
                                          [parsed_nat["coords"][(im["prot_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["prot_entity"]] for r in ep_p.get(str(im["prot_entity"]), []) if r in parsed_nat["coords"][(im["prot_entity"], a)]],
                                          [parsed_nat["coords"][(im["rna_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["rna_entity"]] for r in ep_r.get(str(im["rna_entity"]), []) if r in parsed_nat["coords"][(im["rna_entity"], a)]], 8.0))
                            pif[ik] = compute_unrestrained_precision_and_fnat_single_iface(nc, pcs, fn, mh, pred_chains_present=True)
                        return aggregate_interfaces_dual_with_precision(pif)
                    def _ms(ten, traw, si, qb):
                        x = ten[si].numpy(); q = round(qb + 0.01 * si, 6); g = _fake_geom(nat_p, 1.0)
                        snc = same_type_nonlocal_pair_set(x, is_p, is_r, asym_a, res_a, anames, 1.5)
                        snb = same_type_nonlocal_pair_set(pt1["Base_U_raw"][si].numpy(), is_p, is_r, asym_a, res_a, anames, 1.5)
                        g["new_same_nonlocal_lt15"] = len(snc - snb)
                        if traw is not None:
                            g["new_same_nonlocal_lt15_vs_mode_raw"] = len(snc - same_type_nonlocal_pair_set(traw[si].numpy(), is_p, is_r, asym_a, res_a, anames, 1.5))
                        return {"idx": si, "dockq": q, "geometry": g, "joint_pass_v1": q >= 0.23, "joint_pass_v2": (q >= 0.23 and g["new_same_nonlocal_lt15"] == 0),
                                "unres_common_pm2": _su(x, cm_p, cm_r, "pm2"), "unres_common_pm4": _su(x, cm_p, cm_r, "pm4"),
                                "unres_spatial_8A": _su(x, cm_p, cm_r, "sp8"), "unres_clean_only_pm2": _su(x, cl_p, cl_r, "pm2")}
                    ba = [_ms(pt1["Base_U_RelV2"], None, si, 0.20) for si in range(5)]
                    wa = [_ms(pt1[f"{cl_oid}__W_early_RelV2"], pt1[f"{cl_oid}__W_early_raw"], si, 0.20) for si in range(5)]
                    rep1_pkts[pid] = {"Clean": {
                        "Base_U_fixedTop1": ba[fix],
                        "Base_U_per_sample_5": {"per_sample_dockq": [x["dockq"] for x in ba], "per_sample_unres_pm2_pooled_exact": [x["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"] for x in ba]},
                        "modes": {"W_early": {"fixed_top1": wa[fix], "huber_rerank_top1": wa[4], "native_top1": wa[4],
                                              "per_sample_dockq": [x["dockq"] for x in wa], "per_sample_unres_pm2_pooled_exact": [x["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"] for x in wa]}},
                    }}
                rep1_sets[st] = {"packets": rep1_pkts}
            rep1_boot["targets"][pdb] = {"sets": rep1_sets}
        rep1_p = s1_dir / "stage1_eval_report.json"
        rep1_p.write_text(json.dumps(rep1_boot))
        evaluate_stage1b_locked_run(
            s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1_eval_report_path=rep1_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(),
            geom_auditor=_fake_geom, sequences_override=seqs,
        )
        rep1b_p = s1b_dir / "stage1b_eval_report.json"

        # 1) Happy path E2E (80 new Ext structs + 120 reused Stage-1b checks!)
        rep = evaluate_stage1c_locked_run(
            s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=rep1b_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(),
            geom_auditor=_fake_geom, sequences_override=seqs,
        )
        sc = rep["evaluation_scope_manifest"]
        _require(sc["n_new_ext_90_160_structs_queued"] == 80 and sc["reuse_validation_checks_passed"] == 120, f"Bad scope: {sc}")
        es = rep["exploratory_summary"]
        _require(es["selectors"]["fixed_top1"]["macro"]["Clean_ext_vs_Clean_orig"]["dockq"]["n_valid_cells"] == 8, "Expected 8/8 fixed")
        _require(es["all5_same_index_paired"]["Clean_ext_vs_Clean_orig"]["n_valid_sample_pairs"]["dockq"] == 40, "Expected 40/40 S5")
        _require(abs(es["matched_interval_reversion"]["tail_incl_120_to_158_20int"]["Clean_fixed_top1"]["n_intervals"] - 160) == 0, "Expected 160 intervals (8*20) for 120..158")
        checks["synthetic_e2e_80new_120reused"] = {"passed": True, "scope": sc}
        (s1c_dir / "stage1c_eval_report.json").unlink()

        # 2) Negative test: packet swap in reused Stage-1b report -> REJECTED!
        r1b_swap = json.loads(rep1b_p.read_text())
        r1b_swap["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["opaque_id"] = "pkt_01"
        r1b_swap_p = tmp / "r1b_swap.json"; r1b_swap_p.write_text(json.dumps(r1b_swap))
        caught_swap = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_swap_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_swap = "opaque_id mismatch" in str(e)
        _require(caught_swap, "Failed to reject swapped packet opaque_id")
        checks["neg_packet_swap_rejected"] = "PASS"

        # 3) Negative test: index misalignment in reused Stage-1b all5_structs -> REJECTED!
        r1b_idx = json.loads(rep1b_p.read_text())
        r1b_idx["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early_f003"]["all5_structs"][0]["idx"] = 1
        r1b_idx_p = tmp / "r1b_idx.json"; r1b_idx_p.write_text(json.dumps(r1b_idx))
        caught_idx = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_idx_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_idx = "reused idx" in str(e)
        _require(caught_idx, "Failed to reject misaligned reused idx")
        checks["neg_index_misalign_rejected"] = "PASS"

        # 4) Negative test: risk_set_member_digest16 mismatch in reused Stage-1b report -> REJECTED!
        r1b_dig = json.loads(rep1b_p.read_text())
        r1b_dig["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early_f003"]["all5_structs"][0]["unres_common_pm2"]["risk_set_member_digest16"] = "deadbeefdeadbeef"
        r1b_dig_p = tmp / "r1b_dig.json"; r1b_dig_p.write_text(json.dumps(r1b_dig))
        caught_dig = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_dig_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_dig = "risk_set_member_digest16 mismatch" in str(e)
        _require(caught_dig, "Failed to reject tampered reused risk digest")
        checks["neg_digest_mismatch_rejected"] = "PASS"

        # 4b) Negative test: cross-entity copy_map violation in reused Stage-1b report -> REJECTED!
        r1b_ce = json.loads(rep1b_p.read_text())
        r1b_ce["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early_f003"]["all5_structs"][0]["copy_map"] = {"A": "C", "B": "B", "C": "A"}
        r1b_ce_p = tmp / "r1b_ce.json"; r1b_ce_p.write_text(json.dumps(r1b_ce))
        caught_ce = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_ce_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_ce = "cross-entity" in str(e)
        _require(caught_ce, "Failed to reject cross-entity reused copy_map")
        checks["neg_reused_cross_entity_cmap_rejected"] = "PASS"

        # 4c) Negative test: coordinate-to-restraint mismatch in reused Stage-1b report -> REJECTED!
        r1b_cr = json.loads(rep1b_p.read_text())
        r1b_cr["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["Base_U_all5"][0]["clean_restraint_satisfaction"]["huber_loss"] = 999.0
        r1b_cr_p = tmp / "r1b_cr.json"; r1b_cr_p.write_text(json.dumps(r1b_cr))
        caught_cr = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_cr_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_cr = "coordinate regression mismatch" in str(e)
        _require(caught_cr, "Failed to reject reused coordinate-to-restraint mismatch")
        checks["neg_reused_coord_restraint_mismatch_rejected"] = "PASS"

        # 4d) Negative test: truncated all5_structs (FixedTop1 backfill prohibited!) -> REJECTED!
        r1b_tr = json.loads(rep1b_p.read_text())
        r1b_tr["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early_f003"]["all5_structs"] = r1b_tr["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["modes"]["W_early_f003"]["all5_structs"][:1]
        r1b_tr_p = tmp / "r1b_tr.json"; r1b_tr_p.write_text(json.dumps(r1b_tr))
        caught_tr = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=r1b_tr_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            caught_tr = "backfill" in str(e)
        _require(caught_tr, "Failed to reject truncated all5_structs")
        checks["neg_reused_truncated_all5_no_backfill_rejected"] = "PASS"

        # 4e) Blind-input negative tests on verify_stage1c_lock_before_eval (ZERO sealed inputs!)
        #   - Tampered blind_same_nonlocal_lt15_pair_diffs
        orig_lock_txt = (s1c_dir / "stage1c_tail_blind_lock.json").read_text()
        orig_9n_txt = (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").read_text()
        lk_pd = json.loads(orig_lock_txt)
        lk_pd["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["blind_same_nonlocal_lt15_pair_diffs"][0]["ext_rel_vs_base_raw"]["added"] += 1
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(json.dumps(lk_pd))
        (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").write_text(json.dumps(lk_pd["targets"]["9N9C"]))
        caught_bpd = False
        try:
            verify_stage1c_lock_before_eval(s1c_dir, s1b_dir, s1_dir, pub_p, rep1b_p, blind_packets_dir=bp_dir, enforce_locked_shas=False)
        except ValueError as e:
            caught_bpd = "blind_same_nonlocal_lt15_pair_diffs mismatch" in str(e)
        _require(caught_bpd, "Failed to reject tampered blind pair diffs")
        #   - Tampered prefix gamma != 0.8
        lk_gm = json.loads(orig_lock_txt)
        lk_gm["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["prefix_0_120"]["vjp_logs_90_120"][0]["gamma"] = 0.0
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(json.dumps(lk_gm))
        (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").write_text(json.dumps(lk_gm["targets"]["9N9C"]))
        caught_bgm = False
        try:
            verify_stage1c_lock_before_eval(s1c_dir, s1b_dir, s1_dir, pub_p, rep1b_p, blind_packets_dir=bp_dir, enforce_locked_shas=False)
        except ValueError as e:
            caught_bgm = "prefix gamma" in str(e)
        _require(caught_bgm, "Failed to reject tampered prefix gamma")
        #   - Tampered Orig_90_120_raw_repro tensor (breaks torch.equal!)
        pt_9u_p0 = s1c_dir / "9N9C" / "9N9C_u_ext160_coords.pt"
        pt_9u_orig_bytes = pt_9u_p0.read_bytes()
        pt_tamp = torch.load(pt_9u_p0, map_location="cpu", weights_only=True)
        pt_tamp["pkt_00__Orig_90_120_raw_repro"][0, 0, 0] += 1e-4
        torch.save(pt_tamp, pt_9u_p0)
        lk_or = json.loads(orig_lock_txt)
        lk_or["targets"]["9N9C"]["sets"]["u"]["coords_pt_sha256"] = sha256_file(pt_9u_p0)
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(json.dumps(lk_or))
        (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").write_text(json.dumps(lk_or["targets"]["9N9C"]))
        caught_bor = False
        try:
            verify_stage1c_lock_before_eval(s1c_dir, s1b_dir, s1_dir, pub_p, rep1b_p, blind_packets_dir=bp_dir, enforce_locked_shas=False)
        except ValueError as e:
            caught_bor = "Orig_90_120_raw_repro" in str(e)
        _require(caught_bor, "Failed to reject tampered Orig_90_120_raw_repro")
        # Restore exact synthetic Stage-1c files before remaining tests!
        pt_9u_p0.write_bytes(pt_9u_orig_bytes)
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(orig_lock_txt)
        (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").write_text(orig_9n_txt)
        checks["neg_blind_inputs_tamper_rejected"] = {
            "pair_diffs": "PASS",
            "prefix_gamma": "PASS",
            "orig_raw_repro": "PASS",
        }

        # 5) Negative test: incomplete DockQ chain map -> missing_cells (NO backfill!)
        rep_inc = evaluate_stage1c_locked_run(
            s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=rep1b_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False,
            dockq_runner=_make_fake_dockq(fail_pdb="9N9C", fail_tag="pkt_00__Ext_90_160_RelV2__u__1"),
            geom_auditor=_fake_geom, sequences_override=seqs,
        )
        dq_m = rep_inc["exploratory_summary"]["selectors"]["fixed_top1"]["macro"]["Clean_ext_vs_Clean_orig"]["dockq"]
        _require(dq_m["n_valid_cells"] == 7 and len(dq_m["missing_cells"]) == 1 and dq_m["complete_macro"] is None,
                 f"Incomplete chain map not isolated: {dq_m}")
        _require(rep_inc["exploratory_summary"]["all5_same_index_paired"]["Clean_ext_vs_Clean_orig"]["n_valid_sample_pairs"]["dockq"] == 39,
                 "Expected 39/40 S5 valid pairs")
        checks["neg_incomplete_chain_map_missingness"] = "PASS"
        (s1c_dir / "stage1c_eval_report.json").unlink()

        # 6) Negative test: non-finite Ext_90_160_RelV2 sample -> gracefully marked invalid & missing (NO crash/backfill!)
        pt_9u_p = s1c_dir / "9N9C" / "9N9C_u_ext160_coords.pt"
        pt_9u = torch.load(pt_9u_p, map_location="cpu", weights_only=True)
        pt_9u["pkt_00__Ext_90_160_RelV2"][1, 0, 0] = float("nan")
        torch.save(pt_9u, pt_9u_p)
        lk_nf = json.loads((s1c_dir / "stage1c_tail_blind_lock.json").read_text())
        lk_nf["targets"]["9N9C"]["sets"]["u"]["coords_pt_sha256"] = sha256_file(pt_9u_p)
        lk_nf["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["Ext_90_160_Tail"]["finite_rel"][1] = False
        lk_nf["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["Ext_90_160_Tail"]["huber_losses_rel"][1] = None
        lk_nf["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["Ext_90_160_Tail"]["huber_invalid"] = 1
        lk_nf["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["blind_same_nonlocal_lt15_pair_diffs"][1]["total_lt15"]["ext_rel"] = None
        for dk in ("ext_rel_vs_orig_rel", "ext_rel_vs_base_raw", "ext_rel_vs_ext_raw"):
            lk_nf["targets"]["9N9C"]["sets"]["u"]["packets"]["pkt_00"]["blind_same_nonlocal_lt15_pair_diffs"][1][dk] = {"added": None, "removed": None}
        (s1c_dir / "stage1c_tail_blind_lock.json").write_text(json.dumps(lk_nf))
        (s1c_dir / "9N9C" / "9N9C_stage1c_lock.json").write_text(json.dumps(lk_nf["targets"]["9N9C"]))
        rep_nf = evaluate_stage1c_locked_run(
            s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=rep1b_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(),
            geom_auditor=_fake_geom, sequences_override=seqs,
        )
        _require(rep_nf["evaluation_scope_manifest"]["n_new_ext_90_160_nonfinite_skipped"] == 1
                 and rep_nf["evaluation_scope_manifest"]["n_new_ext_90_160_structs_queued"] == 79
                 and rep_nf["exploratory_summary"]["selectors"]["fixed_top1"]["macro"]["Clean_ext_vs_Clean_orig"]["dockq"]["n_valid_cells"] == 7
                 and rep_nf["exploratory_summary"]["manipulation_check_fixed_top1"]["Clean_ext_on_Clean"]["n_ge4of5_lt4of5_undetermined"] == [0, 7, 1],
                 "Non-finite Ext handling failed")
        checks["neg_nonfinite_ext_isolated"] = "PASS"

        # 7) Overwrite refusal
        ow_c = False
        try:
            evaluate_stage1c_locked_run(s1c_dir, s1b_dir, s1_dir, sealed_p, public_summary_path=pub_p, stage1b_eval_report_path=rep1b_p,
                                        blind_packets_dir=bp_dir, enforce_locked_shas=False, dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom, sequences_override=seqs)
        except ValueError as e:
            ow_c = "overwrite" in str(e).lower()
        _require(ow_c, "Overwrite refusal failed")
        checks["neg_overwrite_refusal"] = "PASS"

    # 8) `-O` rejection
    r_opt = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--pre_eval_check"], capture_output=True, text=True)
    _require(r_opt.returncode != 0 and "optimization" in (r_opt.stderr + r_opt.stdout).lower(), "Failed to reject -O")
    checks["python_dash_O_rejected"] = {"rc": r_opt.returncode, "passed": True}

    checks["ALL_SMOKE_TESTS_PASSED"] = True
    if smoke_out_path is not None:
        smoke_out_path.write_text(json.dumps(checks, indent=2))
    return checks


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2B Stage-1c Exploratory Reference Evaluation Adapter")
    ap.add_argument("--stage1c_dir", type=Path, default=C2B / "stage1c_tail_w160_locked")
    ap.add_argument("--stage1b_dir", type=Path, default=C2B / "stage1b_diag_f003_locked")
    ap.add_argument("--stage1_dir", type=Path, default=C2B / "stage1_run_locked")
    ap.add_argument("--sealed_manifest", type=Path, default=C2B / "eval_sealed_2b" / "stage1_sealed_manifest.json")
    ap.add_argument("--public_summary", type=Path, default=C2B / "stage1_public_packet_summary.json")
    ap.add_argument("--expected_stage1c_lock_sha256", type=str, default=EXPECTED_STAGE1C_SHAS["stage1c_blind_lock_sha256"])
    ap.add_argument("--pre_eval_check", action="store_true")
    ap.add_argument("--pre_eval_out", type=Path, default=None)
    ap.add_argument("--smoke_test", action="store_true")
    ap.add_argument("--smoke_out", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(args.smoke_out)
        print(json.dumps(res, indent=2))
        return

    if args.pre_eval_check:
        _, _, _, _, _, _, _, _, _, audit = verify_stage1c_lock_before_eval(
            args.stage1c_dir, args.stage1b_dir, args.stage1_dir,
            args.public_summary, args.stage1b_dir / "stage1b_eval_report.json",
            enforce_locked_shas=True, expected_stage1c_lock_sha256=args.expected_stage1c_lock_sha256,
        )
        if args.pre_eval_out is not None:
            args.pre_eval_out.write_text(json.dumps(audit, indent=2))
        print(json.dumps(audit, indent=2))
        return

    rep = evaluate_stage1c_locked_run(
        args.stage1c_dir, args.stage1b_dir, args.stage1_dir, args.sealed_manifest,
        public_summary_path=args.public_summary, enforce_locked_shas=True,
        expected_stage1c_lock_sha256=args.expected_stage1c_lock_sha256,
    )
    print(json.dumps({
        "schema": rep["schema"],
        "eval_wall_s": rep["eval_wall_s"],
        "evaluation_scope_manifest": rep["evaluation_scope_manifest"],
    }, indent=2))


if __name__ == "__main__":
    main()
