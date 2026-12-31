#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1b Exploratory Reference Evaluation Adapter (9N9C, 8CBO; f=0.003).

Strictly adheres to:
  - PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md (`9863b7da...`)
  - Frozen Stage-1 Evaluator v5 (`eval_phase5_card2b_stage1.py`, `8965fba9...`)
  - Codex #1 §79 adapter & regression requirements

Evidentiary Label (Strict):
  Exploratory Single-Variable Amplitude Diagnostic (`Stage-1b`, `VJP_RMS_FLOOR=0.003` vs `0.01`)
  on Two Already-Exposed Dev Targets (`9N9C`, `8CBO`). NOT Confirmatory Validation, NOT Independent
  Generalization Evidence, NOT Real Wet-Lab Validation. Original Stage-1 Failure (`0d80ced6...`)
  Stands Permanently Unmodified. Stage-2 Prospective Targets and Sealed `late` (`>= 2025-07-01`)
  Remain Strictly Closed.

Exact Evaluation Scope (explicitly disclosed; NO fixedTop1 backfill for other indices):
  - 80 NEW Stage-1b (`f=0.003`) `RelV2` structures: 2 targets × 2 sets × 4 packets (P1/P2 × Clean/PermNull) × 5 samples
  - 20 Stage-1 `Base_U` `RelV2` structures: 2 targets × 2 sets × 5 samples (re-evaluated with full ±2/±4/sp8/precision/geom for all 5 indices)
  - 40 Stage-1 `W_early_Clean (f=0.01)` `RelV2` structures: 2 targets × 2 sets × 2 Clean packets × 5 samples (re-evaluated for full S5 parity)
  - Total = 140 structures scored via frozen v5 primitives (`BOUND_WORKER` + `audit_geometry` + `resolve_unified_ba1_chain_map`),
    with strict zero-drift overlap regression check against frozen `stage1_eval_report.json` (`0d80ced6...`).
"""

from __future__ import annotations

import argparse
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
    _exact_iface_fraction,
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
    aggregate_interfaces_dual,
    aggregate_p1_p2_paired_delta,
    best_within_entity_copy_bijection,
    canonical_pred_chain_ids_from_topo,
    chirality_mirror_diagnostic,
    compute_unrestrained_fnat_single_iface,
    dockq_3terms_from_ifaces,
    evaluate_target_dual_v2_gate,
    extract_pred_heavy_contacts_by_cid,
    make_sequence_mask_fn,
    make_spatial_mask_fn,
    resolve_unified_ba1_chain_map,
    sha256_bytes,
    sha256_file,
)
from eval_stage_a_gate_only import write_clean_native_ba1_cif, write_pred_cif_from_ucache
from local_em_ops import same_type_nonlocal_pair_set
from run_phase5_card2b_stage1 import TARGET_SEED_ID, resolve_opaque_packet_to_potential

LOCKED_STAGE1B_TARGETS = ("9N9C", "8CBO")
EXPECTED_SELECTED_OIDS = {
    "9N9C": ["pkt_01", "pkt_03", "pkt_04", "pkt_06"],
    "8CBO": ["pkt_00", "pkt_01", "pkt_02", "pkt_07"],
}
EXPECTED_STAGE1B_SHAS = {
    "eval_v5_sha256": "8965fba99555f8ac99bd458750ca9bc61b4e6b96e6d54b1afb93d97511e20c4a",
    "stage1b_runner_sha256": "4f0c8f67f3c019a48c832cfd15341203af223e4763b3dd388e45d818bb907aa2",
    "prelock_v2_sha256": "9863b7dae82dfc45ffa7edd89af2f9043b0fb61a06a4e752671d70e5c0527bdf",
    "stage1_runner_sha256": "334a8266d1cdb0727021f814c9f36cffd7b29fefceae5d86684455308dc61952",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "base_ckpt_sha256": "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "sealed_manifest_sha256": "4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b",
    "stage1_blind_lock_sha256": "f7ebe4d6b42d6ae3b9ed9dd39a11ac06b59e3dc787c413e34759d1c8d87bd867",
    "stage1_eval_report_sha256": "0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb",
    "stage1b_blind_lock_sha256": "53320ce1ff87696c91d312e746f5b9751e1592357105d62ff85220ce913db025",
}

STAGE1B_CONTRASTS = (
    ("Clean_f003_vs_Base_U", "Clean", "W_early_f003", "Base_U", None),
    ("Clean_f003_vs_Clean_f010", "Clean", "W_early_f003", "Clean", "W_early_f010"),
    ("Clean_f003_vs_PermNull_f003", "Clean", "W_early_f003", "PermNull", "W_early_f003"),
)


def _check_is_hex64(val: Any, name: str) -> str:
    _require(isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val),
             f"`{name}` must be 64-char lowercase hex SHA-256, got {val!r}")
    return val


def compute_unrestrained_precision_and_fnat_single_iface(
    native_contacts: Set[Tuple[int, int]],
    pred_contacts: Optional[Set[Tuple[int, int]]],
    keep_mask_fn,
    mask_spec_hash: str,
    *,
    pred_chains_present: bool = True,
) -> Dict[str, Any]:
    """Exact frozen Stage-1 v5 unrestrained Fnat PLUS matched-mask unrestrained precision & false contacts."""
    base_rec = compute_unrestrained_fnat_single_iface(
        native_contacts,
        pred_contacts,
        keep_mask_fn,
        mask_spec_hash,
        pred_chains_present=pred_chains_present,
    )
    rec = dict(base_rec)
    if (not pred_chains_present) or (pred_contacts is None):
        rec.update({
            "n_pred_total_contacts": None,
            "n_pred_unres_contacts": None,
            "n_pred_unres_spatial_unmapped": None,
            "n_true_unres_contacts": None,
            "n_false_unres_contacts": None,
            "precision_unrestrained": None,
            "precision_unrestrained_exact": None,
        })
        return rec

    kept_nat: Set[Tuple[int, int]] = set()
    for pr in native_contacts:
        ok, is_miss = keep_mask_fn(pr[0], pr[1])
        if (not is_miss) and ok:
            kept_nat.add(pr)

    kept_pred: Set[Tuple[int, int]] = set()
    n_pred_unmapped = 0
    for pr in pred_contacts:
        ok, is_miss = keep_mask_fn(pr[0], pr[1])
        if is_miss:
            n_pred_unmapped += 1
        elif ok:
            kept_pred.add(pr)

    tp = len(kept_nat & kept_pred)
    fp = len(kept_pred - kept_nat)
    n_pred_unres = len(kept_pred)
    _require(tp == int(base_rec["recovered"]),
             f"Precision TP mismatch vs frozen Fnat recovered: {tp} != {base_rec['recovered']}")
    _require(fp == int(base_rec["false_contacts"]),
             f"Precision FP mismatch vs frozen Fnat false_contacts: {fp} != {base_rec['false_contacts']}")
    prec_f = Fraction(tp, n_pred_unres) if n_pred_unres > 0 else None
    rec.update({
        "n_pred_total_contacts": len(pred_contacts),
        "n_pred_unres_contacts": n_pred_unres,
        "n_pred_unres_spatial_unmapped": n_pred_unmapped,
        "n_true_unres_contacts": tp,
        "n_false_unres_contacts": fp,
        "precision_unrestrained": _frac_to_float(prec_f),
        "precision_unrestrained_exact": _frac_to_str(prec_f),
    })
    return rec


def aggregate_interfaces_dual_with_precision(per_iface: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Wrap frozen `aggregate_interfaces_dual` and attach exact pooled unrestrained precision & false counts."""
    agg = aggregate_interfaces_dual(per_iface)
    agg["per_interface"] = per_iface

    all_present = bool(per_iface) and all(v.get("pred_status") in ("valid_contacts", "valid_empty_contacts") for v in per_iface.values())
    if not all_present:
        agg["precision_pooled"] = {
            "status": "pred_chain_absent",
            "n_pred_total_contacts": None,
            "n_pred_unres_contacts": None,
            "n_pred_unres_spatial_unmapped": None,
            "n_true_unres_contacts": None,
            "n_false_unres_contacts": None,
            "precision_unrestrained": None,
            "precision_unrestrained_exact": None,
        }
        return agg

    tot_pred = sum(int(v["n_pred_total_contacts"]) for v in per_iface.values())
    tot_unres = sum(int(v["n_pred_unres_contacts"]) for v in per_iface.values())
    tot_unmap = sum(int(v["n_pred_unres_spatial_unmapped"]) for v in per_iface.values())
    tot_tp = sum(int(v["n_true_unres_contacts"]) for v in per_iface.values())
    tot_fp = sum(int(v["n_false_unres_contacts"]) for v in per_iface.values())
    _require(tot_tp + tot_fp == tot_unres, f"TP+FP mismatch: {tot_tp}+{tot_fp} != {tot_unres}")
    prec_f = Fraction(tot_tp, tot_unres) if tot_unres > 0 else None
    agg["precision_pooled"] = {
        "status": "ok" if tot_unres > 0 else "zero_pred_unres_contacts",
        "n_pred_total_contacts": tot_pred,
        "n_pred_unres_contacts": tot_unres,
        "n_pred_unres_spatial_unmapped": tot_unmap,
        "n_true_unres_contacts": tot_tp,
        "n_false_unres_contacts": tot_fp,
        "precision_unrestrained": _frac_to_float(prec_f),
        "precision_unrestrained_exact": _frac_to_str(prec_f),
    }
    return agg


def compute_matched_interval_reversion_summary(
    lock1b: Dict[str, Any],
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    """Compute Codex #1 §79 matched-interval ΣR/ΣD over i=90,92,...,118 (15 intervals, own-packet loss)."""
    out: Dict[str, Any] = {}
    for arm_name in ("Clean", "PermNull"):
        for scope in ("fixed_top1", "all5"):
            D_vals: List[float] = []
            R_vals: List[float] = []
            n_imm_pos = 0
            n_revert_to_or_above_pre = 0
            for pdb in LOCKED_STAGE1B_TARGETS:
                t_lock = lock1b["targets"][pdb]
                for st in ("u", "v"):
                    sd = t_lock["sets"][st]
                    fix_idx = int(sd["stage1_fixed_top1_idx"])
                    si_list = [fix_idx] if scope == "fixed_top1" else list(range(5))
                    for oid, pwrap in sd["packets"].items():
                        _, a_name = arm_by_target_oid[pdb][oid]
                        if a_name != arm_name:
                            continue
                        logs = pwrap["W_early_f003"]["vjp_logs"]
                        _require(len(logs) == 16, f"{pdb} {st} {oid}: expected 16 vjp_logs, got {len(logs)}")
                        for si in si_list:
                            for idx in range(15):
                                pre_i = float(logs[idx]["pre_nograd_loss_per_sample"][si])
                                post_i = float(logs[idx]["post_nograd_loss_per_sample"][si])
                                pre_next = float(logs[idx + 1]["pre_nograd_loss_per_sample"][si])
                                d_i = pre_i - post_i
                                r_i = pre_next - post_i
                                D_vals.append(d_i)
                                R_vals.append(r_i)
                                if d_i > 0.0:
                                    n_imm_pos += 1
                                    if pre_next >= pre_i:
                                        n_revert_to_or_above_pre += 1
            sum_D = sum(D_vals)
            sum_R = sum(R_vals)
            out[f"{arm_name}_{scope}"] = {
                "n_intervals": len(D_vals),
                "mean_D": (sum_D / len(D_vals)) if D_vals else None,
                "mean_R": (sum_R / len(R_vals)) if R_vals else None,
                "sum_R_over_sum_D": (sum_R / sum_D) if abs(sum_D) > 1e-12 else None,
                "n_imm_improved_intervals": n_imm_pos,
                "n_next_pre_ge_curr_pre_after_improve": n_revert_to_or_above_pre,
            }
    return out


def verify_stage1b_lock_before_eval(
    stage1b_dir: Path,
    stage1_dir: Path,
    public_summary_path: Path,
    stage1_eval_report_path: Path,
    *,
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_stage1b_lock_sha256: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Strict pre-evaluation integrity barrier (ZERO sealed-file access; runnable as `nobody`)."""
    _reject_optimized_mode()

    lock1b_p = stage1b_dir / "stage1b_diag_blind_lock.json"
    lock1_p = stage1_dir / "stage1_blind_lock.json"
    for req_p, lbl in [
        (lock1b_p, "stage1b_diag_blind_lock.json"),
        (lock1_p, "stage1_blind_lock.json"),
        (public_summary_path, "stage1_public_packet_summary.json"),
        (stage1_eval_report_path, "stage1_eval_report.json"),
    ]:
        _require(req_p.exists(), f"Missing required input {lbl}: {req_p}")

    lock1b_sha = sha256_file(lock1b_p)
    lock1_sha = sha256_file(lock1_p)
    pub_sha = sha256_file(public_summary_path)
    rep1_sha = sha256_file(stage1_eval_report_path)

    if expected_stage1b_lock_sha256 is not None:
        _require(lock1b_sha == expected_stage1b_lock_sha256,
                 f"Stage-1b lock SHA mismatch vs expected: {lock1b_sha} != {expected_stage1b_lock_sha256}")

    if enforce_locked_shas:
        disk_checks = {
            "eval_v5_sha256": C2B / "eval_phase5_card2b_stage1.py",
            "stage1b_runner_sha256": C2B / "run_phase5_card2b_stage1b_diag.py",
            "prelock_v2_sha256": C2B / "PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md",
            "stage1_runner_sha256": C2B / "run_phase5_card2b_stage1.py",
            "ops_sha256": C2B / "sparse_dist_ops.py",
            "local_em_ops_sha256": C2A / "local_em_ops.py",
        }
        for k, fp in disk_checks.items():
            _require(fp.exists(), f"Missing frozen dependency {k}: {fp}")
            actual = sha256_file(fp)
            _require(actual == EXPECTED_STAGE1B_SHAS[k],
                     f"Frozen dependency SHA mismatch for {k}: {actual} != {EXPECTED_STAGE1B_SHAS[k]}")
        _require(pub_sha == EXPECTED_STAGE1B_SHAS["public_summary_sha256"],
                 f"Public summary SHA mismatch: {pub_sha}")
        _require(lock1_sha == EXPECTED_STAGE1B_SHAS["stage1_blind_lock_sha256"],
                 f"Stage-1 blind lock SHA mismatch: {lock1_sha}")
        _require(rep1_sha == EXPECTED_STAGE1B_SHAS["stage1_eval_report_sha256"],
                 f"Stage-1 eval report SHA mismatch: {rep1_sha}")
        _require(lock1b_sha == EXPECTED_STAGE1B_SHAS["stage1b_blind_lock_sha256"],
                 f"Stage-1b blind lock SHA mismatch: {lock1b_sha}")

    lock1b = json.loads(lock1b_p.read_text())
    lock1 = json.loads(lock1_p.read_text())
    pub = json.loads(public_summary_path.read_text())
    rep1 = json.loads(stage1_eval_report_path.read_text())

    _require(lock1b.get("schema") == "phase5_card2b_stage1b_diag_lock_v2",
             f"Unexpected Stage-1b lock schema: {lock1b.get('schema')}")
    _require(list(lock1b.get("targets_order", [])) == list(LOCKED_STAGE1B_TARGETS),
             f"Stage-1b targets_order must be {list(LOCKED_STAGE1B_TARGETS)}, got {lock1b.get('targets_order')}")
    _require(set(lock1b.get("targets", {}).keys()) == set(LOCKED_STAGE1B_TARGETS),
             f"Stage-1b targets keys must be {set(LOCKED_STAGE1B_TARGETS)}")
    _require(math.isclose(float(lock1b["vjp_rms_floor"]), 0.003, rel_tol=0.0, abs_tol=1e-12),
             f"Expected vjp_rms_floor=0.003, got {lock1b.get('vjp_rms_floor')}")
    _require(math.isclose(float(lock1b["vjp_budget"]), 0.08, rel_tol=0.0, abs_tol=1e-12),
             f"Expected vjp_budget=0.08, got {lock1b.get('vjp_budget')}")
    _require(math.isclose(float(lock1b["vjp_atom_cap_mult"]), 2.5, rel_tol=0.0, abs_tol=1e-12),
             f"Expected vjp_atom_cap_mult=2.5, got {lock1b.get('vjp_atom_cap_mult')}")
    _require(math.isclose(float(lock1b["huber_delta_A"]), 4.0, rel_tol=0.0, abs_tol=1e-12),
             f"Expected huber_delta_A=4.0, got {lock1b.get('huber_delta_A')}")
    _require(list(lock1b.get("W_EARLY", [])) == list(range(90, 121, 2)),
             f"Unexpected W_EARLY: {lock1b.get('W_EARLY')}")

    if enforce_locked_shas:
        for lk_key, exp_key in [
            ("runner_sha256", "stage1b_runner_sha256"),
            ("stage1_runner_sha256", "stage1_runner_sha256"),
            ("ops_sha256", "ops_sha256"),
            ("local_em_ops_sha256", "local_em_ops_sha256"),
            ("base_ckpt_sha256", "base_ckpt_sha256"),
            ("public_summary_sha256", "public_summary_sha256"),
            ("stage1_blind_lock_sha256", "stage1_blind_lock_sha256"),
            ("stage1_eval_report_sha256", "stage1_eval_report_sha256"),
            ("prelock_v2_sha256", "prelock_v2_sha256"),
        ]:
            _require(lock1b.get(lk_key) == EXPECTED_STAGE1B_SHAS[exp_key],
                     f"lock1b[{lk_key}] mismatch: {lock1b.get(lk_key)} != {EXPECTED_STAGE1B_SHAS[exp_key]}")

    topos: Dict[str, Dict[str, Any]] = {}
    coords_1b: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}
    coords_1: Dict[str, Dict[str, Dict[str, torch.Tensor]]] = {}

    n_batch_steps = 0
    n_sample_steps = 0
    n_updated = 0
    n_unmodified = 0
    n_fallback = 0
    n_bad_grad_batches = 0
    n_nonfinite_after_fb = 0
    max_abs_y_minus_b = 0.0
    max_atom_cap_ratio = 0.0
    per_target_audit: Dict[str, Any] = {}

    for pdb in LOCKED_STAGE1B_TARGETS:
        t1b = lock1b["targets"][pdb]
        t1 = lock1["targets"][pdb]
        t_pub = pub["targets"][pdb]

        # Per-target lock equality
        pt_lock_p = stage1b_dir / pdb / f"{pdb}_stage1b_lock.json"
        _require(pt_lock_p.exists(), f"{pdb}: missing per-target lock {pt_lock_p}")
        _require(json.loads(pt_lock_p.read_text()) == t1b, f"{pdb}: per-target lock != top-level lock entry!")

        _require(t1b["target_seed_id"] == TARGET_SEED_ID[pdb] == t1["target_seed_id"],
                 f"{pdb}: target_seed_id mismatch")
        _require(t1b["trunk_target_key"] == f"c2b_s1_{pdb}_off", f"{pdb}: trunk_target_key mismatch")
        _require(t1b["msa_seed_tag"] == "s=20261228", f"{pdb}: msa_seed_tag mismatch")
        _check_is_hex64(t1b.get("msa_tape_sha"), f"{pdb}.msa_tape_sha")

        # On-disk blind packet SHA match
        bp_p = blind_packets_dir / f"{pdb}_blind_packets.json"
        _require(bp_p.exists(), f"{pdb}: missing blind packets file {bp_p}")
        bp_sha = sha256_file(bp_p)
        _require(bp_sha == t_pub["blind_packets_sha256"] == t1b["blind_packets_sha256"] == t1["blind_packets_sha256"],
                 f"{pdb}: blind_packets_sha256 mismatch across disk/pub/lock1b/lock1")
        bp_obj = json.loads(bp_p.read_text())
        sel_oids = list(t1b["selected_opaque_ids"])
        if enforce_locked_shas:
            _require(sel_oids == EXPECTED_SELECTED_OIDS[pdb],
                     f"{pdb}: selected_opaque_ids {sel_oids} != expected {EXPECTED_SELECTED_OIDS[pdb]}")
        else:
            _require(len(sel_oids) == 4 and sel_oids == sorted(set(sel_oids)) and all(o in bp_obj["packets"] for o in sel_oids),
                     f"{pdb}: invalid selected_opaque_ids {sel_oids}")

        # Topology parity between Stage-1b and Stage-1
        topo1b_p = stage1b_dir / pdb / f"{pdb}_topology.pt"
        topo1_p = stage1_dir / pdb / f"{pdb}_topology.pt"
        _require(topo1b_p.exists() and topo1_p.exists(), f"{pdb}: missing topology.pt")
        topo1b_sha = sha256_file(topo1b_p)
        topo1_sha = sha256_file(topo1_p)
        _require(topo1b_sha == topo1_sha == t1b["topology_sha256"] == t1["topology_sha256"],
                 f"{pdb}: topology_sha256 mismatch between Stage-1b and Stage-1")
        topo = torch.load(topo1b_p, map_location="cpu", weights_only=False)
        n_atoms = int(t1b["n_atoms"])
        _require(n_atoms == int(t1["n_atoms"]) == len(topo["atom_names"]), f"{pdb}: n_atoms mismatch")
        topos[pdb] = topo

        coords_1b[pdb] = {}
        coords_1[pdb] = {}
        set_audits: Dict[str, Any] = {}

        for st in ("u", "v"):
            sd1b = t1b["sets"][st]
            sd1 = t1["sets"][st]
            _require(int(sd1b["base_seed"]) == int(sd1["base_seed"]), f"{pdb} {st}: base_seed mismatch")
            _require(sd1b["tape5_sha256"] == sd1["tape5_sha256"], f"{pdb} {st}: tape5_sha256 mismatch")
            fix_idx = _check_opt_int_in_range(sd1b["stage1_fixed_top1_idx"], 5, f"{pdb}.{st}.stage1_fixed_top1_idx")
            _require(fix_idx is not None and fix_idx == int(sd1["base5_native_top1_idx"]),
                     f"{pdb} {st}: stage1_fixed_top1_idx mismatch vs Stage-1 base5_native_top1_idx")
            _require(float(sd1b["tfg_zero_max_step_parity_all_200"]) <= 1e-5,
                     f"{pdb} {st}: TFG_Zero parity > 1e-5: {sd1b['tfg_zero_max_step_parity_all_200']}")
            _require(bool(sd1b["stage1_base_u_raw_repro_exact_equal"]) and float(sd1b["stage1_base_u_raw_repro_max_diff"]) == 0.0,
                     f"{pdb} {st}: lock claims non-exact Base_U repro")

            pt1b_p = stage1b_dir / pdb / f"{pdb}_{st}_f003_coords.pt"
            pt1_p = stage1_dir / pdb / f"{pdb}_{st}_coords.pt"
            _require(pt1b_p.exists() and pt1_p.exists(), f"{pdb} {st}: missing coords.pt")
            _require(sha256_file(pt1b_p) == sd1b["coords_pt_sha256"], f"{pdb} {st}: Stage-1b coords.pt SHA mismatch")
            _require(sha256_file(pt1_p) == sd1b["stage1_coords_pt_sha256"] == sd1["coords_pt_sha256"],
                     f"{pdb} {st}: Stage-1 coords.pt SHA mismatch")

            pt1b = torch.load(pt1b_p, map_location="cpu", weights_only=True)
            pt1 = torch.load(pt1_p, map_location="cpu", weights_only=True)

            # Exact bit-for-bit Base_U_raw reproduction
            for tname, ten in [
                ("1b.Base_U_raw_repro", pt1b.get("Base_U_raw_repro")),
                ("1.Base_U_raw", pt1.get("Base_U_raw")),
                ("1.Base_U_RelV2", pt1.get("Base_U_RelV2")),
            ]:
                _require(isinstance(ten, torch.Tensor) and tuple(ten.shape) == (5, n_atoms, 3) and ten.dtype == torch.float32,
                         f"{pdb} {st}: bad tensor {tname}")
                _require(bool(torch.isfinite(ten).all().item()), f"{pdb} {st}: non-finite tensor {tname}")
            _require(torch.equal(pt1b["Base_U_raw_repro"], pt1["Base_U_raw"]),
                     f"{pdb} {st}: Base_U_raw_repro != Stage-1 Base_U_raw (exact torch.equal failed!)")

            _require(sorted(sd1b["packets"].keys()) == sel_oids,
                     f"{pdb} {st}: packets keys mismatch vs selected_opaque_ids")

            for oid in sel_oids:
                pm = sd1b["packets"][oid]["W_early_f003"]
                fin_raw = _check_bool_list(pm["finite_raw"], 5, f"{pdb}.{st}.{oid}.finite_raw")
                fin_rel = _check_bool_list(pm["finite_rel"], 5, f"{pdb}.{st}.{oid}.finite_rel")
                r_scores = _check_opt_float_list(pm["ranking_scores"], 5, f"{pdb}.{st}.{oid}.ranking_scores")
                h_rel = _check_opt_float_list(pm["huber_losses_rel"], 5, f"{pdb}.{st}.{oid}.huber_losses_rel")
                _check_opt_float_list(pm["raw_final_huber_losses"], 5, f"{pdb}.{st}.{oid}.raw_final_huber_losses")

                # Verify tensors and finiteness flags match disk
                for suf, exp_fin in [("W_early_f003_raw", fin_raw), ("W_early_f003_RelV2", fin_rel)]:
                    tk = f"{oid}__{suf}"
                    ten = pt1b.get(tk)
                    _require(isinstance(ten, torch.Tensor) and tuple(ten.shape) == (5, n_atoms, 3) and ten.dtype == torch.float32,
                             f"{pdb} {st} {oid}: bad Stage-1b tensor {tk}")
                    act_fin = [bool(torch.isfinite(ten[si]).all().item()) for si in range(5)]
                    _require(act_fin == exp_fin, f"{pdb} {st} {oid}: finite flags mismatch for {tk}: {act_fin} != {exp_fin}")
                for suf in ("W_early_raw", "W_early_RelV2"):
                    tk = f"{oid}__{suf}"
                    ten = pt1.get(tk)
                    _require(isinstance(ten, torch.Tensor) and tuple(ten.shape) == (5, n_atoms, 3) and ten.dtype == torch.float32,
                             f"{pdb} {st} {oid}: bad Stage-1 tensor {tk}")

                # Recompute native_top1_idx & huber_rerank_idx
                nat_rec = _recompute_native_top1(r_scores, fin_raw)
                nat_sto = _check_opt_int_in_range(pm["native_top1_idx"], 5, f"{pdb}.{st}.{oid}.native_top1_idx")
                _require(nat_rec == nat_sto, f"{pdb} {st} {oid}: native_top1_idx mismatch {nat_sto} != {nat_rec}")

                rr_rec, inv_rec = _recompute_huber_rerank(h_rel, r_scores, fin_rel)
                rr_sto = _check_opt_int_in_range(pm["huber_rerank_idx"], 5, f"{pdb}.{st}.{oid}.huber_rerank_idx")
                _require(rr_rec == rr_sto and inv_rec == int(pm["huber_invalid"]),
                         f"{pdb} {st} {oid}: huber_rerank mismatch ({rr_sto},{pm['huber_invalid']}) != ({rr_rec},{inv_rec})")

                # Audit all 16 guided step logs
                logs = pm["vjp_logs"]
                _require(len(logs) == 16, f"{pdb} {st} {oid}: expected 16 vjp_logs, got {len(logs)}")
                _require(0 <= int(pm["extra_forward_calls"]) <= 32,
                         f"{pdb} {st} {oid}: extra_forward_calls out of [0,32]: {pm['extra_forward_calls']}")
                for idx_l, sl in enumerate(logs):
                    n_batch_steps += 1
                    _require(int(sl["step"]) == 90 + 2 * idx_l, f"{pdb} {st} {oid}: bad step idx {sl['step']}")
                    exp_cap = 2.5 * float(sl["t_hat"])
                    _require(math.isclose(float(sl["atom_cap_A"]), exp_cap, rel_tol=1e-5, abs_tol=1e-4),
                             f"{pdb} {st} {oid} st={sl['step']}: atom_cap_A {sl['atom_cap_A']} != 2.5*t_hat {exp_cap}")
                    max_abs_y_minus_b = max(max_abs_y_minus_b, float(sl["max_abs_y_minus_b"]))
                    if int(sl["pre_nan_to_num_nonfinite_grad_count"]) > 0:
                        n_bad_grad_batches += 1
                    n_nonfinite_after_fb += int(sl["n_nonfinite_after_fallback"])
                    upd_m = _check_bool_list(sl["updated_mask"], 5, f"{pdb}.{st}.{oid}.st{idx_l}.updated_mask")
                    fb_m = _check_bool_list(sl["fallback_mask"], 5, f"{pdb}.{st}.{oid}.st{idx_l}.fallback_mask")
                    for si in range(5):
                        n_sample_steps += 1
                        _require(not (upd_m[si] and fb_m[si]), f"{pdb} {st} {oid} st={sl['step']} s={si}: both updated and fallback")
                        if upd_m[si]:
                            n_updated += 1
                        elif fb_m[si]:
                            n_fallback += 1
                        else:
                            n_unmodified += 1
                        max_atom_cap_ratio = max(max_atom_cap_ratio, float(sl["atom_cap_ratio"][si]))

            coords_1b[pdb][st] = pt1b
            coords_1[pdb][st] = pt1
            set_audits[st] = {
                "base_u_raw_torch_equal": True,
                "tfg_zero_max_step_parity_all_200": float(sd1b["tfg_zero_max_step_parity_all_200"]),
                "stage1_fixed_top1_idx": fix_idx,
                "coords_pt_sha256": sd1b["coords_pt_sha256"],
            }
        per_target_audit[pdb] = {
            "msa_tape_sha": t1b["msa_tape_sha"],
            "topology_sha256": topo1b_sha,
            "selected_opaque_ids": sel_oids,
            "sets": set_audits,
        }

    pre_audit = {
        "uid": os.getuid(),
        "stage1b_blind_lock_sha256": lock1b_sha,
        "stage1_blind_lock_sha256": lock1_sha,
        "public_summary_sha256": pub_sha,
        "stage1_eval_report_sha256": rep1_sha,
        "n_batch_steps": n_batch_steps,
        "n_sample_steps": n_sample_steps,
        "n_updated": n_updated,
        "n_unmodified": n_unmodified,
        "n_fallback": n_fallback,
        "n_bad_grad_batch_steps": n_bad_grad_batches,
        "n_nonfinite_after_fallback": n_nonfinite_after_fb,
        "max_abs_y_minus_b": max_abs_y_minus_b,
        "max_atom_cap_ratio_true_2p5_that": round(max_atom_cap_ratio, 6),
        "targets": per_target_audit,
        "pre_eval_pass": True,
    }
    return lock1b, lock1, pub, rep1, topos, coords_1b, coords_1, pre_audit


def _precision_delta_exact(
    a_unres: Optional[Dict[str, Any]],
    b_unres: Optional[Dict[str, Any]],
) -> Optional[Fraction]:
    if not (isinstance(a_unres, dict) and isinstance(b_unres, dict)):
        return None
    if a_unres.get("risk_set_member_digest16") != b_unres.get("risk_set_member_digest16"):
        return None
    pa = _parse_frac((a_unres.get("precision_pooled") or {}).get("precision_unrestrained_exact"))
    pb = _parse_frac((b_unres.get("precision_pooled") or {}).get("precision_unrestrained_exact"))
    if pa is None or pb is None:
        return None
    return pa - pb


def _summarize_geometry_records(records: Sequence[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    n_tot = len(records)
    valid = [r for r in records if isinstance(r, dict) and isinstance(r.get("geometry"), dict)]
    n_valid = len(valid)
    g_list = [r["geometry"] for r in valid]
    return {
        "n_total": n_tot,
        "n_valid_geom": n_valid,
        "n_breaks_cn_gt0": sum(1 for g in g_list if int(g.get("breaks_cn", 0)) > 0),
        "n_breaks_op_gt0": sum(1 for g in g_list if int(g.get("breaks_op", 0)) > 0),
        "n_breaks_union_gt0": sum(1 for g in g_list if (int(g.get("breaks_cn", 0)) > 0 or int(g.get("breaks_op", 0)) > 0)),
        "n_chiral_prot_gt0": sum(1 for g in g_list if int(g.get("chiral_flips_prot", 0)) > 0),
        "n_chiral_rna_gt0": sum(1 for g in g_list if int(g.get("chiral_flips_rna", 0)) > 0),
        "n_ring_piercings_gt0": sum(1 for g in g_list if int(g.get("ring_piercings", 0)) > 0),
        "n_clash_gate_fail": sum(1 for g in g_list if not bool(g.get("clash_gate_bounded_lt2_zero_lt15", False))),
        "n_new_sn_vs_base_raw_gt0": sum(1 for g in g_list if g.get("new_same_nonlocal_lt15") is not None and int(g["new_same_nonlocal_lt15"]) > 0),
        "n_new_sn_vs_mode_raw_gt0": sum(1 for g in g_list if g.get("new_same_nonlocal_lt15_vs_mode_raw") is not None and int(g["new_same_nonlocal_lt15_vs_mode_raw"]) > 0),
        "n_joint_pass_v1": sum(1 for r in valid if r.get("joint_pass_v1") is True),
        "n_joint_pass_v2": sum(1 for r in valid if r.get("joint_pass_v2") is True),
    }


def build_stage1b_summary(
    targets_out: Dict[str, Any],
    lock1b: Dict[str, Any],
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]],
) -> Dict[str, Any]:
    """Build Pre-Lock v2 full-cell exploratory summary across 8 fixedTop1 cells, 40 S5 cells, and Huber diag."""
    targets = list(LOCKED_STAGE1B_TARGETS)

    def _get_cell_struct(pkt_obj: Dict[str, Any], arm: str, mode: Optional[str], sel: str) -> Optional[Dict[str, Any]]:
        if arm == "Base_U":
            if sel == "fixed_top1":
                return pkt_obj["Clean"]["Base_U_fixedTop1"]
            if sel.startswith("s:"):
                si = int(sel.split(":")[1])
                return pkt_obj["Clean"]["Base_U_all5"][si]
            return None
        arm_blk = pkt_obj.get(arm)
        if not isinstance(arm_blk, dict):
            return None
        m_blk = (arm_blk.get("modes") or {}).get(mode)
        if not isinstance(m_blk, dict):
            return None
        if sel in ("fixed_top1", "huber_rerank_top1", "native_top1"):
            return m_blk.get(sel)
        if sel.startswith("s:"):
            si = int(sel.split(":")[1])
            return (m_blk.get("all5_structs") or [None] * 5)[si]
        return None

    # 1. Fixed-Top1 (Primary) & Huber-Rerank (Diagnostic) across all 3 contrasts
    selector_summaries: Dict[str, Any] = {}
    for sel_name in ("fixed_top1", "huber_rerank_top1"):
        c_macro: Dict[str, Any] = {}
        c_by_target: Dict[str, Any] = {p: {} for p in targets}
        for cname, aA, mA, aB, mB in STAGE1B_CONTRASTS:
            # For huber_rerank_top1 vs Base_U, compare Clean(f=0.003) huberTop1 vs Base_U fixedTop1 (noted explicitly)
            selB = "fixed_top1" if aB == "Base_U" else sel_name
            fnat_pm2_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            fnat_pm4_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            fnat_sp8_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            dockq_cells: Dict[Tuple[str, str, str], Optional[float]] = {}
            prec_pm2_cells: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
            per_cell_rows: List[Dict[str, Any]] = []

            for pdb in targets:
                p_iface = targets_out[pdb]["primary_iface"]
                st_res: Dict[str, Any] = {}
                for st in ("u", "v"):
                    p1 = targets_out[pdb]["sets"][st]["packets"]["P1"]
                    p2 = targets_out[pdb]["sets"][st]["packets"]["P2"]
                    s1A, s1B = _get_cell_struct(p1, aA, mA, sel_name), _get_cell_struct(p1, aB, mB, selB)
                    s2A, s2B = _get_cell_struct(p2, aA, mA, sel_name), _get_cell_struct(p2, aB, mB, selB)

                    u1A_2, u1B_2 = (s1A or {}).get("unres_common_pm2"), (s1B or {}).get("unres_common_pm2")
                    u2A_2, u2B_2 = (s2A or {}).get("unres_common_pm2"), (s2B or {}).get("unres_common_pm2")
                    pm2_agg = aggregate_p1_p2_paired_delta(u1A_2, u1B_2, u2A_2, u2B_2, primary_iface=p_iface)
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
                        qA = (sA or {}).get("dockq")
                        qB = (sB or {}).get("dockq")
                        dq = (qA - qB) if (qA is not None and qB is not None) else None
                        dp = _precision_delta_exact((sA or {}).get("unres_common_pm2"), (sB or {}).get("unres_common_pm2"))

                        fnat_pm2_cells[(pdb, st, pid)] = df2
                        fnat_pm4_cells[(pdb, st, pid)] = df4
                        fnat_sp8_cells[(pdb, st, pid)] = df8
                        dockq_cells[(pdb, st, pid)] = dq
                        prec_pm2_cells[(pdb, st, pid)] = dp

                        fpA = ((sA or {}).get("unres_common_pm2") or {}).get("precision_pooled", {}).get("n_false_unres_contacts")
                        fpB = ((sB or {}).get("unres_common_pm2") or {}).get("precision_pooled", {}).get("n_false_unres_contacts")
                        per_cell_rows.append({
                            "pdb": pdb, "set": st, "packet": pid,
                            "idx_A": (sA or {}).get("idx"), "idx_B": (sB or {}).get("idx"),
                            "fnat_pm2_A_exact": ((sA or {}).get("unres_common_pm2") or {}).get("pooled_contact_weighted_fnat_exact"),
                            "fnat_pm2_B_exact": ((sB or {}).get("unres_common_pm2") or {}).get("pooled_contact_weighted_fnat_exact"),
                            "d_fnat_pm2_exact": _frac_to_str(df2),
                            "d_fnat_pm2": _frac_to_float(df2),
                            "d_fnat_pm4_exact": _frac_to_str(df4),
                            "d_fnat_sp8_exact": _frac_to_str(df8),
                            "dockq_A": qA, "dockq_B": qB, "d_dockq": dq,
                            "prec_pm2_A_exact": ((sA or {}).get("unres_common_pm2") or {}).get("precision_pooled", {}).get("precision_unrestrained_exact"),
                            "prec_pm2_B_exact": ((sB or {}).get("unres_common_pm2") or {}).get("precision_pooled", {}).get("precision_unrestrained_exact"),
                            "d_prec_pm2_exact": _frac_to_str(dp),
                            "d_prec_pm2": _frac_to_float(dp),
                            "false_unres_pm2_A": fpA, "false_unres_pm2_B": fpB,
                            "d_false_unres_pm2": (fpA - fpB) if (fpA is not None and fpB is not None) else None,
                            "risk_digest_match_pm2": bool(ag2["valid"]),
                            "pm2_invalid_reason": ag2["reason"],
                        })

                    st_res[st] = {
                        "common_pm2": pm2_agg,
                        "common_pm4": pm4_agg,
                        "spatial_8A": sp8_agg,
                        "d_dockq_P1": dockq_cells[(pdb, st, "P1")],
                        "d_dockq_P2": dockq_cells[(pdb, st, "P2")],
                    }
                u_pf = _parse_frac(st_res["u"]["common_pm2"]["complete_mean_d_pooled_exact"])
                v_pf = _parse_frac(st_res["v"]["common_pm2"]["complete_mean_d_pooled_exact"])
                st_res["uv_both_strict_pos_pm2"] = bool(u_pf is not None and v_pf is not None and u_pf > 0 and v_pf > 0)
                c_by_target[pdb][cname] = st_res

            c_macro[cname] = {
                "fnat_common_pm2": _summarize_endpoint_hierarchy(targets, fnat_pm2_cells, is_fraction=True),
                "fnat_common_pm4": _summarize_endpoint_hierarchy(targets, fnat_pm4_cells, is_fraction=True),
                "fnat_spatial_8A": _summarize_endpoint_hierarchy(targets, fnat_sp8_cells, is_fraction=True),
                "dockq": _summarize_endpoint_hierarchy(targets, dockq_cells, is_fraction=False),
                "precision_common_pm2": _summarize_endpoint_hierarchy(targets, prec_pm2_cells, is_fraction=True),
                "n_targets_uv_both_strict_pos_pm2": sum(c_by_target[p][cname]["uv_both_strict_pos_pm2"] for p in targets),
                "all_8_cells": per_cell_rows,
            }
        selector_summaries[sel_name] = {
            "diagnostic_only": (sel_name != "fixed_top1"),
            "by_target": c_by_target,
            "macro": c_macro,
        }

    # 2. All-5 Same-Index Paired (Secondary — 40 sample-cells, NO fixedTop1 backfill!)
    s5_macro: Dict[str, Any] = {}
    for cname, aA, mA, aB, mB in STAGE1B_CONTRASTS:
        cell_mean_pm2: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cell_mean_pm4: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cell_mean_sp8: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        cell_mean_dq: Dict[Tuple[str, str, str], Optional[float]] = {}
        cell_mean_prec: Dict[Tuple[str, str, str], Optional[Fraction]] = {}
        all40_rows: List[Dict[str, Any]] = []

        n_valid_40 = {"pm2": 0, "pm4": 0, "sp8": 0, "dockq": 0, "prec_pm2": 0}
        obs_vals_40: Dict[str, List[Any]] = {"pm2": [], "pm4": [], "sp8": [], "dockq": [], "prec_pm2": []}

        for pdb in targets:
            for st in ("u", "v"):
                for pid in ("P1", "P2"):
                    p_obj = targets_out[pdb]["sets"][st]["packets"][pid]
                    d_pm2_5: List[Optional[Fraction]] = []
                    d_pm4_5: List[Optional[Fraction]] = []
                    d_sp8_5: List[Optional[Fraction]] = []
                    d_dq_5: List[Optional[float]] = []
                    d_pr_5: List[Optional[Fraction]] = []
                    for si in range(5):
                        sA = _get_cell_struct(p_obj, aA, mA, f"s:{si}")
                        sB = _get_cell_struct(p_obj, aB, mB, f"s:{si}")
                        _require(sA is not None and sB is not None and sA["idx"] == si and sB["idx"] == si,
                                 f"S5 index integrity error at {pdb} {st} {pid} si={si}")

                        def _pair_fnat_exact(ukey: str) -> Optional[Fraction]:
                            uA, uB = sA.get(ukey), sB.get(ukey)
                            if not (isinstance(uA, dict) and isinstance(uB, dict)):
                                return None
                            if uA.get("risk_set_member_digest16") != uB.get("risk_set_member_digest16"):
                                return None
                            fA, fB = _exact_pooled_fraction(uA), _exact_pooled_fraction(uB)
                            return (fA - fB) if (fA is not None and fB is not None) else None

                        df2 = _pair_fnat_exact("unres_common_pm2")
                        df4 = _pair_fnat_exact("unres_common_pm4")
                        df8 = _pair_fnat_exact("unres_spatial_8A")
                        dq = (sA["dockq"] - sB["dockq"]) if (sA.get("dockq") is not None and sB.get("dockq") is not None) else None
                        dp = _precision_delta_exact(sA.get("unres_common_pm2"), sB.get("unres_common_pm2"))

                        d_pm2_5.append(df2)
                        d_pm4_5.append(df4)
                        d_sp8_5.append(df8)
                        d_dq_5.append(dq)
                        d_pr_5.append(dp)
                        for k_v, v in [("pm2", df2), ("pm4", df4), ("sp8", df8), ("dockq", dq), ("prec_pm2", dp)]:
                            if v is not None:
                                n_valid_40[k_v] += 1
                                obs_vals_40[k_v].append(v)

                        all40_rows.append({
                            "pdb": pdb, "set": st, "packet": pid, "si": si,
                            "d_fnat_pm2_exact": _frac_to_str(df2),
                            "d_fnat_pm4_exact": _frac_to_str(df4),
                            "d_fnat_sp8_exact": _frac_to_str(df8),
                            "d_dockq": dq,
                            "d_prec_pm2_exact": _frac_to_str(dp),
                        })

                    cell_mean_pm2[(pdb, st, pid)] = (sum(d_pm2_5, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in d_pm2_5) else None
                    cell_mean_pm4[(pdb, st, pid)] = (sum(d_pm4_5, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in d_pm4_5) else None
                    cell_mean_sp8[(pdb, st, pid)] = (sum(d_sp8_5, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in d_sp8_5) else None
                    cell_mean_dq[(pdb, st, pid)] = (float(np.mean(d_dq_5))) if all(x is not None for x in d_dq_5) else None
                    cell_mean_prec[(pdb, st, pid)] = (sum(d_pr_5, Fraction(0, 1)) / Fraction(5, 1)) if all(x is not None for x in d_pr_5) else None

        s5_macro[cname] = {
            "n_total_sample_pairs": 40,
            "n_valid_sample_pairs": n_valid_40,
            "pooled_observed_sample_mean": {
                "fnat_common_pm2": _frac_to_float(sum(obs_vals_40["pm2"], Fraction(0, 1)) / Fraction(len(obs_vals_40["pm2"]), 1)) if obs_vals_40["pm2"] else None,
                "fnat_common_pm2_exact": _frac_to_str(sum(obs_vals_40["pm2"], Fraction(0, 1)) / Fraction(len(obs_vals_40["pm2"]), 1)) if obs_vals_40["pm2"] else None,
                "fnat_common_pm4": _frac_to_float(sum(obs_vals_40["pm4"], Fraction(0, 1)) / Fraction(len(obs_vals_40["pm4"]), 1)) if obs_vals_40["pm4"] else None,
                "fnat_spatial_8A": _frac_to_float(sum(obs_vals_40["sp8"], Fraction(0, 1)) / Fraction(len(obs_vals_40["sp8"]), 1)) if obs_vals_40["sp8"] else None,
                "dockq": float(np.mean(obs_vals_40["dockq"])) if obs_vals_40["dockq"] else None,
                "precision_common_pm2": _frac_to_float(sum(obs_vals_40["prec_pm2"], Fraction(0, 1)) / Fraction(len(obs_vals_40["prec_pm2"]), 1)) if obs_vals_40["prec_pm2"] else None,
            },
            "hierarchical_complete_5of5_cells": {
                "fnat_common_pm2": _summarize_endpoint_hierarchy(targets, cell_mean_pm2, is_fraction=True),
                "fnat_common_pm4": _summarize_endpoint_hierarchy(targets, cell_mean_pm4, is_fraction=True),
                "fnat_spatial_8A": _summarize_endpoint_hierarchy(targets, cell_mean_sp8, is_fraction=True),
                "dockq": _summarize_endpoint_hierarchy(targets, cell_mean_dq, is_fraction=False),
                "precision_common_pm2": _summarize_endpoint_hierarchy(targets, cell_mean_prec, is_fraction=True),
            },
            "all_40_sample_pairs": all40_rows,
        }

    # 3. Manipulation Check (n_ge4of5, n_lt4of5, n_undetermined summing to 8) + Geometry Summaries + Exploratory v1/v2 Ledger
    def _manip_counts(arm_k: str, mode_k: Optional[str], sat_field: str) -> Dict[str, Any]:
        ge4 = lt4 = und = 0
        tot_sat = 0
        tot_r = 0
        for pdb in targets:
            for st in ("u", "v"):
                for pid in ("P1", "P2"):
                    s = _get_cell_struct(targets_out[pdb]["sets"][st]["packets"][pid], arm_k, mode_k, "fixed_top1")
                    sat_d = (s or {}).get(sat_field)
                    if not isinstance(sat_d, dict) or sat_d.get("n_satisfied") is None:
                        und += 1
                    else:
                        ns = int(sat_d["n_satisfied"])
                        nr = int(sat_d["n_restraints"])
                        tot_sat += ns
                        tot_r += nr
                        if ns >= 4:
                            ge4 += 1
                        else:
                            lt4 += 1
        _require(ge4 + lt4 + und == 8, f"Manipulation counts must sum to 8: {(ge4, lt4, und)}")
        return {
            "n_ge4of5_lt4of5_undetermined": [ge4, lt4, und],
            "total_satisfied_of_total": [tot_sat, tot_r],
        }

    geom_summary: Dict[str, Any] = {}
    for g_label, a_k, m_k in [
        ("Base_U", "Base_U", None),
        ("Clean_f010", "Clean", "W_early_f010"),
        ("Clean_f003", "Clean", "W_early_f003"),
        ("PermNull_f003", "PermNull", "W_early_f003"),
    ]:
        fix8 = [_get_cell_struct(targets_out[p]["sets"][st]["packets"][pid], a_k, m_k, "fixed_top1")
                for p in targets for st in ("u", "v") for pid in ("P1", "P2")]
        all40 = [_get_cell_struct(targets_out[p]["sets"][st]["packets"][pid], a_k, m_k, f"s:{si}")
                 for p in targets for st in ("u", "v") for pid in ("P1", "P2") for si in range(5)]
        geom_summary[g_label] = {
            "fixed_top1_8cells": _summarize_geometry_records(fix8),
            "all5_40samples": _summarize_geometry_records(all40),
        }

    # Exploratory v1 / v2 pass ledger vs Base_U
    v1_v2_exploratory: Dict[str, Any] = {}
    for pdb in targets:
        pu1 = targets_out[pdb]["sets"]["u"]["packets"]["P1"]
        pu2 = targets_out[pdb]["sets"]["u"]["packets"]["P2"]
        pv1 = targets_out[pdb]["sets"]["v"]["packets"]["P1"]
        pv2 = targets_out[pdb]["sets"]["v"]["packets"]["P2"]
        v1_t: Dict[str, Any] = {}
        v2_t: Dict[str, Any] = {}
        for gname, a_k, m_k, sel_k in [
            ("Clean_f003_fixedTop1", "Clean", "W_early_f003", "fixed_top1"),
            ("Clean_f003_huberTop1", "Clean", "W_early_f003", "huber_rerank_top1"),
            ("Clean_f010_fixedTop1", "Clean", "W_early_f010", "fixed_top1"),
            ("PermNull_f003_fixedTop1", "PermNull", "W_early_f003", "fixed_top1"),
        ]:
            for flag_k, tgt_d in [("joint_pass_v1", v1_t), ("joint_pass_v2", v2_t)]:
                b_u = (_get_cell_struct(pu1, "Base_U", None, "fixed_top1") or {}).get(flag_k)
                b_v = (_get_cell_struct(pv1, "Base_U", None, "fixed_top1") or {}).get(flag_k)
                tgt_d[gname] = evaluate_target_dual_v2_gate(
                    b_u, b_v,
                    (_get_cell_struct(pu1, a_k, m_k, sel_k) or {}).get(flag_k),
                    (_get_cell_struct(pv1, a_k, m_k, sel_k) or {}).get(flag_k),
                    (_get_cell_struct(pu2, a_k, m_k, sel_k) or {}).get(flag_k),
                    (_get_cell_struct(pv2, a_k, m_k, sel_k) or {}).get(flag_k),
                    missing=False,
                )
        v1_v2_exploratory[pdb] = {"v1_vs_Base_U": v1_t, "v2_vs_Base_U": v2_t}

    return {
        "evidentiary_note": (
            "Exploratory diagnostic summary on 2 already-exposed Stage-1 dev targets (9N9C, 8CBO). "
            "NOT confirmatory; original Stage-1 FAIL (0d80ced6) remains unmodified; Stage-2 & late remain closed."
        ),
        "selectors": selector_summaries,
        "all5_same_index_paired": s5_macro,
        "manipulation_check_fixed_top1": {
            "Base_U_on_Clean_restraints": _manip_counts("Base_U", None, "clean_restraint_satisfaction"),
            "Clean_f010_on_Clean_restraints": _manip_counts("Clean", "W_early_f010", "clean_restraint_satisfaction"),
            "Clean_f003_on_Clean_restraints": _manip_counts("Clean", "W_early_f003", "clean_restraint_satisfaction"),
            "PermNull_f003_on_Own_restraints": _manip_counts("PermNull", "W_early_f003", "own_restraint_satisfaction"),
            "PermNull_f003_accidental_on_Clean_restraints": _manip_counts("PermNull", "W_early_f003", "clean_restraint_satisfaction"),
        },
        "matched_interval_reversion_i90_to_118": compute_matched_interval_reversion_summary(lock1b, arm_by_target_oid),
        "geometry_summary": geom_summary,
        "exploratory_v1_v2_ledger_vs_Base_U": v1_v2_exploratory,
    }


def verify_overlap_regression_vs_stage1_report(
    targets_out: Dict[str, Any],
    rep1: Dict[str, Any],
) -> Dict[str, Any]:
    """Assert ZERO numerical/categorical drift on ALL items overlapping frozen Stage-1 report `0d80ced6`."""
    n_dockq = 0
    n_fnat = 0
    n_geom = 0
    max_dockq_diff = 0.0

    def _cmp_float(a: Optional[float], b: Optional[float], ctx: str) -> None:
        nonlocal n_dockq, max_dockq_diff
        if a is None or b is None:
            _require(a is None and b is None, f"Overlap regression None mismatch at {ctx}: {a} vs {b}")
            n_dockq += 1
            return
        diff = abs(float(a) - float(b))
        _require(diff <= 1e-12, f"Overlap regression float drift at {ctx}: {a} vs {b} (diff={diff})")
        max_dockq_diff = max(max_dockq_diff, diff)
        n_dockq += 1

    def _cmp_str(a: Any, b: Any, ctx: str) -> None:
        nonlocal n_fnat
        _require(a == b, f"Overlap regression exact mismatch at {ctx}: {a!r} != {b!r}")
        n_fnat += 1

    def _cmp_geom(g_new: Optional[Dict[str, Any]], g_old: Optional[Dict[str, Any]], ctx: str, check_mode_raw: bool) -> None:
        nonlocal n_geom
        if g_new is None or g_old is None:
            _require(g_new is None and g_old is None, f"Overlap geom None mismatch at {ctx}")
            n_geom += 1
            return
        keys = [
            "clashes_lt2", "clashes_lt15", "breaks_cn", "breaks_op",
            "chiral_flips_prot", "chiral_flips_rna", "ring_piercings",
            "clash_gate_bounded_lt2_zero_lt15", "new_same_nonlocal_lt15",
        ]
        if check_mode_raw:
            keys.append("new_same_nonlocal_lt15_vs_mode_raw")
        for k in keys:
            _require(g_new.get(k) == g_old.get(k), f"Overlap geom mismatch {ctx}.{k}: {g_new.get(k)!r} != {g_old.get(k)!r}")
            n_geom += 1

    for pdb in LOCKED_STAGE1B_TARGETS:
        for st in ("u", "v"):
            for pid in ("P1", "P2"):
                new_cl = targets_out[pdb]["sets"][st]["packets"][pid]["Clean"]
                old_cl = rep1["targets"][pdb]["sets"][st]["packets"][pid]["Clean"]

                # Base_U all-5 DockQ & common ±2 exact Fnat
                old_b5 = old_cl["Base_U_per_sample_5"]
                for si in range(5):
                    ns = new_cl["Base_U_all5"][si]
                    _cmp_float(ns["dockq"], old_b5["per_sample_dockq"][si], f"{pdb}.{st}.{pid}.Base_U[{si}].dockq")
                    _cmp_str(ns["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"],
                             old_b5["per_sample_unres_pm2_pooled_exact"][si],
                             f"{pdb}.{st}.{pid}.Base_U[{si}].pm2")

                # Base_U fixed_top1 ±2/±4/sp8 + geometry + v1/v2
                nb_fix = new_cl["Base_U_fixedTop1"]
                ob_fix = old_cl["Base_U_fixedTop1"]
                _require(nb_fix["idx"] == ob_fix["idx"], f"{pdb}.{st}.{pid}.Base_U_fixedTop1.idx mismatch")
                for uk in ("unres_common_pm2", "unres_common_pm4", "unres_spatial_8A", "unres_clean_only_pm2"):
                    _cmp_str(nb_fix[uk]["pooled_contact_weighted_fnat_exact"], ob_fix[uk]["pooled_contact_weighted_fnat_exact"],
                             f"{pdb}.{st}.{pid}.Base_U_fixedTop1.{uk}")
                    _cmp_str(nb_fix[uk]["risk_set_member_digest16"], ob_fix[uk]["risk_set_member_digest16"],
                             f"{pdb}.{st}.{pid}.Base_U_fixedTop1.{uk}.digest")
                _cmp_geom(nb_fix["geometry"], ob_fix["geometry"], f"{pdb}.{st}.{pid}.Base_U_fixedTop1", check_mode_raw=False)
                _require(nb_fix["joint_pass_v1"] == ob_fix["joint_pass_v1"] and nb_fix["joint_pass_v2"] == ob_fix["joint_pass_v2"],
                         f"{pdb}.{st}.{pid}.Base_U_fixedTop1 v1/v2 mismatch")

                # Clean f=0.01 all-5 DockQ & common ±2 exact Fnat
                new_w01 = new_cl["modes"]["W_early_f010"]
                old_w01 = old_cl["modes"]["W_early"]
                for si in range(5):
                    ns = new_w01["all5_structs"][si]
                    _cmp_float(ns["dockq"], old_w01["per_sample_dockq"][si], f"{pdb}.{st}.{pid}.Clean01[{si}].dockq")
                    _cmp_str(ns["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"],
                             old_w01["per_sample_unres_pm2_pooled_exact"][si],
                             f"{pdb}.{st}.{pid}.Clean01[{si}].pm2")

                # Clean f=0.01 fixed_top1 / huber_rerank_top1 / native_top1
                for sel_k in ("fixed_top1", "huber_rerank_top1", "native_top1"):
                    n_sel = new_w01[sel_k]
                    o_sel = old_w01[sel_k]
                    _require(n_sel["idx"] == o_sel["idx"], f"{pdb}.{st}.{pid}.Clean01.{sel_k}.idx mismatch")
                    for uk in ("unres_common_pm2", "unres_common_pm4", "unres_spatial_8A", "unres_clean_only_pm2"):
                        _cmp_str(n_sel[uk]["pooled_contact_weighted_fnat_exact"], o_sel[uk]["pooled_contact_weighted_fnat_exact"],
                                 f"{pdb}.{st}.{pid}.Clean01.{sel_k}.{uk}")
                    _cmp_geom(n_sel["geometry"], o_sel["geometry"], f"{pdb}.{st}.{pid}.Clean01.{sel_k}", check_mode_raw=True)
                    _require(n_sel["joint_pass_v1"] == o_sel["joint_pass_v1"] and n_sel["joint_pass_v2"] == o_sel["joint_pass_v2"],
                             f"{pdb}.{st}.{pid}.Clean01.{sel_k} v1/v2 mismatch")

    return {
        "passed": True,
        "n_dockq_checked": n_dockq,
        "max_dockq_abs_diff": max_dockq_diff,
        "n_exact_fnat_and_digest_checked": n_fnat,
        "n_geom_fields_checked": n_geom,
    }


def evaluate_stage1b_locked_run(
    stage1b_dir: Path,
    stage1_dir: Path,
    sealed_manifest_path: Path,
    *,
    public_summary_path: Path = C2B / "stage1_public_packet_summary.json",
    stage1_eval_report_path: Optional[Path] = None,
    blind_packets_dir: Path = C2B / "blind_packets",
    enforce_locked_shas: bool = True,
    expected_stage1b_lock_sha256: Optional[str] = None,
    dockq_runner: Optional[Callable[[Path, List[Dict[str, Any]]], Dict[str, Any]]] = None,
    geom_auditor: Optional[Callable[[Path, float], Dict[str, Any]]] = None,
    sequences_override: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Root-only Stage-1b exploratory reference evaluation entry point (refuses to overwrite existing report)."""
    _reject_optimized_mode()
    t0 = time.perf_counter()

    out_p = stage1b_dir / "stage1b_eval_report.json"
    _require(not out_p.exists(), f"Refusing to overwrite existing Stage-1b eval report: {out_p}")

    if stage1_eval_report_path is None:
        stage1_eval_report_path = stage1_dir / "stage1_eval_report.json"

    # 1. STRICT PRE-EVAL BARRIER (no sealed access yet)
    lock1b, lock1, pub_full, rep1, topos, coords_1b, coords_1, pre_audit = verify_stage1b_lock_before_eval(
        stage1b_dir,
        stage1_dir,
        public_summary_path,
        stage1_eval_report_path,
        blind_packets_dir=blind_packets_dir,
        enforce_locked_shas=enforce_locked_shas,
        expected_stage1b_lock_sha256=expected_stage1b_lock_sha256,
    )

    # 2. ANCHORED SINGLE-BUFFER SEALED MANIFEST READ
    _require(sealed_manifest_path.exists(), f"Missing sealed manifest: {sealed_manifest_path}")
    sealed_bytes = sealed_manifest_path.read_bytes()
    sealed_sha = sha256_bytes(sealed_bytes)
    _require(sealed_sha == pub_full["sealed_manifest_sha256"],
             f"Sealed manifest SHA mismatch vs public summary: {sealed_sha} != {pub_full['sealed_manifest_sha256']}")
    if enforce_locked_shas:
        _require(sealed_sha == EXPECTED_STAGE1B_SHAS["sealed_manifest_sha256"],
                 f"Sealed manifest SHA mismatch vs locked SHA: {sealed_sha}")
    sealed = json.loads(sealed_bytes)

    blind_pkts_by_pdb: Dict[str, Dict[str, Any]] = {}
    arm_by_target_oid: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for pdb in LOCKED_STAGE1B_TARGETS:
        _require(pdb in sealed.get("targets", {}), f"Missing target {pdb} in sealed manifest")
        t_seal = sealed["targets"][pdb]
        _require(t_seal["blind_packets_sha256"] == pub_full["targets"][pdb]["blind_packets_sha256"],
                 f"{pdb}: sealed blind_packets_sha256 mismatch")
        bp_obj = json.loads((blind_packets_dir / f"{pdb}_blind_packets.json").read_text())
        blind_pkts_by_pdb[pdb] = bp_obj["packets"]

        sel_oids = lock1b["targets"][pdb]["selected_opaque_ids"]
        o2a = t_seal["opaque_to_arm"]
        seen_pairs: Set[Tuple[str, str]] = set()
        arm_by_target_oid[pdb] = {}
        for oid in sel_oids:
            _require(oid in o2a, f"{pdb}: selected oid {oid} not in sealed opaque_to_arm")
            pair = (o2a[oid]["packet_id"], o2a[oid]["arm_name"])
            _require(pair not in seen_pairs, f"{pdb}: duplicate (packet_id, arm_name) {pair}")
            seen_pairs.add(pair)
            arm_by_target_oid[pdb][oid] = pair
        exp_pairs = {(pid, arm) for pid in ("P1", "P2") for arm in ("Clean", "PermNull")}
        _require(seen_pairs == exp_pairs,
                 f"{pdb}: selected oids map to {seen_pairs}, expected exact 4-slot {exp_pairs}")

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
        "n_new_stage1b_f003_structs": 0,
        "n_recomputed_stage1_base_structs": 0,
        "n_recomputed_stage1_clean01_structs": 0,
        "total_scored_structs": 0,
        "no_fixed_top1_backfill_for_other_indices": True,
    }
    targets_out: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for pdb in LOCKED_STAGE1B_TARGETS:
            t_lock1b = lock1b["targets"][pdb]
            t_lock1 = lock1["targets"][pdb]
            t_seal = sealed["targets"][pdb]
            topo = topos[pdb]
            cif_src = Path(t_seal["cif_path"])
            _require(cif_src.exists() and sha256_file(cif_src) == t_seal["cif_sha256"],
                     f"{pdb}: native CIF missing or SHA mismatch")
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

            sel_oids = t_lock1b["selected_opaque_ids"]
            pots_by_oid = {
                oid: resolve_opaque_packet_to_potential(blind_pkts_by_pdb[pdb][oid], ent_tok, res_tok, a2t, anames, copy_counts)
                for oid in sel_oids
            }
            clean_oid_by_pid = {pid: oid for oid, (pid, arm) in arm_by_target_oid[pdb].items() if arm == "Clean"}

            # Precompute SAME-INDEX Base_U_raw same-type non-local sets (si=0..4)
            base_raw_sn_sets: Dict[Tuple[str, int], Optional[set]] = {}
            pred_items: List[Dict[str, Any]] = []
            cif_map: Dict[str, Path] = {}

            for st in ("u", "v"):
                pt1 = coords_1[pdb][st]
                pt1b = coords_1b[pdb][st]

                def _queue(tag: str, xyz_arr: np.ndarray, bucket: str) -> None:
                    if not np.isfinite(xyz_arr).all():
                        return
                    cp = tmp / f"{pdb}_{tag}.cif"
                    write_pred_cif_from_ucache(xyz_arr, topo, cp)
                    pred_items.append({"tag": tag, "path": str(cp), "compute_bound": False})
                    cif_map[tag] = cp
                    scope_counts[bucket] += 1
                    scope_counts["total_scored_structs"] += 1

                for si in range(5):
                    x_raw = pt1["Base_U_raw"][si].numpy()
                    base_raw_sn_sets[(st, si)] = (
                        same_type_nonlocal_pair_set(x_raw, is_p, is_r, asym_a, res_a, anames, 1.5)
                        if np.isfinite(x_raw).all() else None
                    )
                    _queue(f"Base_U_RelV2__{st}__{si}", pt1["Base_U_RelV2"][si].numpy(), "n_recomputed_stage1_base_structs")

                for oid in sel_oids:
                    pid, arm_name = arm_by_target_oid[pdb][oid]
                    for si in range(5):
                        _queue(f"{oid}__W_early_f003_RelV2__{st}__{si}",
                               pt1b[f"{oid}__W_early_f003_RelV2"][si].numpy(),
                               "n_new_stage1b_f003_structs")
                    if arm_name == "Clean":
                        for si in range(5):
                            _queue(f"{oid}__W_early_f010_RelV2__{st}__{si}",
                                   pt1[f"{oid}__W_early_RelV2"][si].numpy(),
                                   "n_recomputed_stage1_clean01_structs")

            dq_res = dockq_runner(nat_cif, pred_items)

            def _eval_one_struct(
                tag: str,
                xyz_np: np.ndarray,
                st: str,
                raw_sample_idx: int,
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
                chir = chirality_mirror_diagnostic(np.array(P_pts), np.array(Q_pts)) if len(P_pts) >= 3 else {
                    "rmsd_det_pos1_A": None, "rmsd_det_neg1_A": None, "mirror_preferred": None
                }

                # Full geometry audit on EVERY scored structure (all 5 samples, NO fixedTop1 backfill!)
                geom = geom_auditor(cif_map[tag], rna_c1_exp)
                sn_cur = same_type_nonlocal_pair_set(xyz_np, is_p, is_r, asym_a, res_a, anames, 1.5)
                raw_base_sn = base_raw_sn_sets[(st, int(raw_sample_idx))]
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
                sd1b = t_lock1b["sets"][st]
                sd1 = t_lock1["sets"][st]
                pt1b = coords_1b[pdb][st]
                pt1 = coords_1[pdb][st]
                fix_idx = int(sd1b["stage1_fixed_top1_idx"])

                base_s = [_eval_one_struct(f"Base_U_RelV2__{st}__{si}", pt1["Base_U_RelV2"][si].numpy(), st, si) for si in range(5)]

                unblind_packets: Dict[str, Dict[str, Any]] = {"P1": {}, "P2": {}}
                for oid in sel_oids:
                    pid, arm_name = arm_by_target_oid[pdb][oid]
                    p_seal = t_seal["packets"][pid]
                    cm_p = p_seal["common_mask_endpoints_by_entity"]["prot"]
                    cm_r = p_seal["common_mask_endpoints_by_entity"]["rna"]
                    cl_p = p_seal["clean_only_endpoints_by_entity"]["prot"]
                    cl_r = p_seal["clean_only_endpoints_by_entity"]["rna"]
                    own_pot = pots_by_oid[oid]
                    clean_pot = pots_by_oid[clean_oid_by_pid[pid]]

                    def _unres_eval(ev_struct: Dict[str, Any], ep_p: Dict[str, List[int]], ep_r: Dict[str, List[int]], mode: str) -> Dict[str, Any]:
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
                            per_if[ik] = compute_unrestrained_precision_and_fnat_single_iface(nc, p_cset, fn, mh, pred_chains_present=present)
                        return aggregate_interfaces_dual_with_precision(per_if)

                    def _pack_sel(ev_struct: Dict[str, Any], idx_val: Optional[int]) -> Dict[str, Any]:
                        xyz_s = ev_struct.get("xyz_np")
                        return {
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
                            "dockq_chain_map": ev_struct.get("dockq_chain_map"),
                            "chain_map_status": ev_struct.get("chain_map_status"),
                            "chain_map_match_vs_dockq": ev_struct.get("chain_map_match_vs_dockq"),
                            "own_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, own_pot) if xyz_s is not None else None),
                            "clean_restraint_satisfaction": (_restraint_satisfaction_eval(xyz_s, clean_pot) if xyz_s is not None else None),
                            "unres_common_pm2": _unres_eval(ev_struct, cm_p, cm_r, "pm2"),
                            "unres_common_pm4": _unres_eval(ev_struct, cm_p, cm_r, "pm4"),
                            "unres_spatial_8A": _unres_eval(ev_struct, cm_p, cm_r, "sp8"),
                            "unres_clean_only_pm2": _unres_eval(ev_struct, cl_p, cl_r, "pm2"),
                        }

                    arm_rec: Dict[str, Any] = {"opaque_id": oid, "modes": {}}
                    if arm_name == "Clean":
                        packed_base5 = [_pack_sel(base_s[si], si) for si in range(5)]
                        arm_rec["Base_U_all5"] = packed_base5
                        arm_rec["Base_U_fixedTop1"] = packed_base5[fix_idx]

                    # Stage-1b W_early_f003 (Clean & PermNull)
                    pm1b = sd1b["packets"][oid]["W_early_f003"]
                    s_evs_003 = [
                        _eval_one_struct(
                            f"{oid}__W_early_f003_RelV2__{st}__{si}",
                            pt1b[f"{oid}__W_early_f003_RelV2"][si].numpy(),
                            st, si,
                            mode_raw_xyz=pt1b[f"{oid}__W_early_f003_raw"][si].numpy(),
                        )
                        for si in range(5)
                    ]
                    packed_003 = [_pack_sel(s_evs_003[si], si) for si in range(5)]
                    rr_003 = pm1b["huber_rerank_idx"]
                    nat_003 = pm1b["native_top1_idx"]
                    arm_rec["modes"]["W_early_f003"] = {
                        "marginal_s": pm1b["marginal_s"],
                        "wall_s": pm1b["wall_s"],
                        "post_s": pm1b["post_s"],
                        "rerank_s": pm1b["rerank_s"],
                        "fixed_top1": packed_003[fix_idx],
                        "huber_rerank_top1": (packed_003[rr_003] if rr_003 is not None else _pack_sel({"valid": False}, None)),
                        "native_top1": (packed_003[nat_003] if nat_003 is not None else _pack_sel({"valid": False}, None)),
                        "all5_structs": packed_003,
                    }

                    # Stage-1 W_early_f010 (Clean only — for complete S5 parity vs Clean_f003!)
                    if arm_name == "Clean":
                        pm1 = sd1["packets"][oid]["W_early"]
                        s_evs_010 = [
                            _eval_one_struct(
                                f"{oid}__W_early_f010_RelV2__{st}__{si}",
                                pt1[f"{oid}__W_early_RelV2"][si].numpy(),
                                st, si,
                                mode_raw_xyz=pt1[f"{oid}__W_early_raw"][si].numpy(),
                            )
                            for si in range(5)
                        ]
                        packed_010 = [_pack_sel(s_evs_010[si], si) for si in range(5)]
                        rr_010 = pm1["huber_rerank_idx"]
                        nat_010 = pm1["native_top1_idx"]
                        arm_rec["modes"]["W_early_f010"] = {
                            "marginal_s": pm1.get("marginal_s", pm1.get("wall_s")),
                            "fixed_top1": packed_010[fix_idx],
                            "huber_rerank_top1": (packed_010[rr_010] if rr_010 is not None else _pack_sel({"valid": False}, None)),
                            "native_top1": (packed_010[nat_010] if nat_010 is not None else _pack_sel({"valid": False}, None)),
                            "all5_structs": packed_010,
                        }

                    unblind_packets[pid][arm_name] = arm_rec

                t_out["sets"][st] = {
                    "fixed_base_top1_idx": fix_idx,
                    "tfg_zero_max_step_parity_all_200": float(sd1b["tfg_zero_max_step_parity_all_200"]),
                    "packets": unblind_packets,
                }
            targets_out[pdb] = t_out

    # 3. STRICT ZERO-DRIFT OVERLAP REGRESSION AGAINST FROZEN STAGE-1 REPORT (0d80ced6)!
    overlap_reg = verify_overlap_regression_vs_stage1_report(targets_out, rep1)

    report = {
        "schema": "phase5_card2b_stage1b_diag_eval_report_v1",
        "evidentiary_label": (
            "Exploratory Single-Variable Amplitude Diagnostic (Stage-1b, f=0.003 vs 0.01) on Two Exposed Dev Targets "
            "(9N9C, 8CBO). NOT Confirmatory; Original Stage-1 FAIL (0d80ced6) Unmodified; Stage-2 & late Strictly Closed."
        ),
        "adapter_sha256": sha256_file(Path(__file__)),
        "frozen_eval_v5_sha256": sha256_file(C2B / "eval_phase5_card2b_stage1.py"),
        "sealed_manifest_sha256": sealed_sha,
        "pre_eval_audit": pre_audit,
        "evaluation_scope_manifest": scope_counts,
        "overlap_regression_vs_stage1_report": overlap_reg,
        "targets_order": list(LOCKED_STAGE1B_TARGETS),
        "targets": targets_out,
        "exploratory_summary": build_stage1b_summary(targets_out, lock1b, arm_by_target_oid),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_p.write_text(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Comprehensive Zero-Reference Synthetic Smoke Test (Runnable as `nobody`)
# ---------------------------------------------------------------------------

def _make_synthetic_cif_gz(path_gz: Path, seqs: List[Dict[str, Any]], pdb: str) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Create a complete synthetic .cif.gz + matching Protenix-style topology dict (exact v5 smoke convention)."""
    AA1_TO_3 = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY"}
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
            cn = alpha[ch_i]
            ch_i += 1
            for r1 in range(1, s["length"] + 1):
                atom_id += 1
                ch1 = s["sequence"][r1 - 1]
                comp = AA1_TO_3[ch1] if is_prot else ch1
                aname = "CA" if is_prot else "C1'"
                px = float(r1 * 2.0) + (0.0 if is_prot else 2.0)
                py = float(ci * 12.0) if is_prot else 0.0
                pz = 0.0 if is_prot else 1.5
                cif_lines.append(
                    f'ATOM {atom_id} C "{aname}" . {comp} {cn} {ei + 1} {r1} {px:.3f} {py:.3f} {pz:.3f} 1.00 20.00 {r1} {comp} {cn} "{aname}" 1'
                )
                ent_tok_l.append(ei)
                asym_tok_l.append(ch_i)
                res_tok_l.append(r1)
                is_p_l.append(is_prot)
                is_r_l.append(not is_prot)
                aname_l.append(aname)
                cid_l.append(f"{cn}0")
                elem_l.append("C")
                nat_xyz.append([px, py, pz])

    with gzip.open(path_gz, "wt") as gz:
        gz.write("\n".join(cif_lines) + "\n")

    n_atoms = len(nat_xyz)
    rt = torch.zeros((n_atoms, 32), dtype=torch.float32)
    for i in range(n_atoms):
        rt[i, 0 if is_p_l[i] else 21] = 1.0
    topo = {
        "atom_to_token_idx": torch.arange(n_atoms, dtype=torch.long),
        "asym_id": torch.tensor(asym_tok_l, dtype=torch.long),
        "entity_id": torch.tensor(ent_tok_l, dtype=torch.long),
        "residue_index": torch.tensor(res_tok_l, dtype=torch.long),
        "restype": rt,
        "elec_weights": torch.full((n_atoms,), 6.0, dtype=torch.float32),
        "is_prot_atom": torch.tensor(is_p_l, dtype=torch.bool),
        "is_rna_atom": torch.tensor(is_r_l, dtype=torch.bool),
        "atom_names": aname_l,
        "chain_ids": cid_l,
        "elements": elem_l,
    }
    return topo, torch.tensor(nat_xyz, dtype=torch.float32)


def run_smoke_test(smoke_out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Zero-reference synthetic end-to-end smoke test (runnable as `nobody`, UID 65534)."""
    _reject_optimized_mode()
    checks: Dict[str, Any] = {"uid": os.getuid()}

    # 1. Real BOUND_WORKER subprocess check (inherited from frozen v5!)
    checks["real_bound_worker_smoke"] = _run_real_bound_worker_smoke()

    # 2. Exact precision & false-contact unit test (including zero-predicted -> None & masked exclusion)
    nat_c = {(1, 1), (5, 5), (10, 10), (15, 15)}
    pred_c = {(1, 1), (5, 5), (10, 10), (12, 12), (2, 2)}  # (1,1) & (2,2) masked by ±2 around (1,1)!
    fn_m, mh = make_sequence_mask_fn([1], [1], 2)
    r_p = compute_unrestrained_precision_and_fnat_single_iface(nat_c, pred_c, fn_m, mh, pred_chains_present=True)
    _require(r_p["kept_denominator"] == 3 and r_p["recovered"] == 2, f"Bad fnat counts: {r_p}")
    _require(r_p["n_pred_unres_contacts"] == 3 and r_p["n_true_unres_contacts"] == 2 and r_p["n_false_unres_contacts"] == 1,
             f"Bad precision counts: {r_p}")
    _require(r_p["precision_unrestrained_exact"] == "2/3", f"Bad precision frac: {r_p}")
    r_z = compute_unrestrained_precision_and_fnat_single_iface(nat_c, {(1, 1), (2, 2)}, fn_m, mh, pred_chains_present=True)
    _require(r_z["n_pred_unres_contacts"] == 0 and r_z["precision_unrestrained_exact"] is None, f"Zero pred must be None: {r_z}")
    checks["precision_unit_test"] = "PASS"

    # 3. Full 2-target (9N9C homodimer + 8CBO hetero) synthetic E2E test + Stage-1 overlap regression + tamper rejections
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        s1_dir = tmp / "stage1"
        s1b_dir = tmp / "stage1b"
        bp_dir = tmp / "blind_packets"
        ref_dir = tmp / "refs"
        for d in (s1_dir, s1b_dir, bp_dir, ref_dir):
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

        pub_targets: Dict[str, Any] = {}
        sealed_targets: Dict[str, Any] = {}
        lock1_targets: Dict[str, Any] = {}
        lock1b_targets: Dict[str, Any] = {}
        rep1_targets: Dict[str, Any] = {}

        def _fake_geom(_cif_p: Path, _rna_sign: float) -> Dict[str, Any]:
            return {
                "clashes_lt2": 0, "clashes_lt15": 0, "clash_cap_lt2": 10,
                "breaks_cn": 0, "breaks_op": 0, "chiral_flips_prot": 0, "chiral_flips_rna": 0,
                "ring_piercings": 0, "clash_gate_bounded_lt2_zero_lt15": True,
            }

        def _make_fake_dockq(fail_pdb: Optional[str] = None, fail_tag: Optional[str] = None):
            def _runner(nat_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
                is_9n9c = "9N9C" in nat_cif.name
                full_cm = {"A": "A", "B": "B", "C": "C"} if is_9n9c else {"A": "A", "B": "B"}
                if_key = "A:C" if is_9n9c else "A:B"
                res = {}
                for it in pred_items:
                    tag = it["tag"]
                    if fail_tag is not None and tag == fail_tag and (fail_pdb is None or fail_pdb in nat_cif.name):
                        # Incomplete chain map (missing RNA chain!)
                        res[tag] = {
                            "n_pr_ifaces": 1, "pr_dockq": 0.4, "pr_fnat": 0.5,
                            "pr_interfaces": {if_key: {"fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0, "DockQ": 0.4}},
                            "chain_map": {"A": "A"},
                        }
                        continue
                    q = 0.35 if "f003" in tag else (0.28 if "f010" in tag else 0.20)
                    si = int(tag.split("__")[-1])
                    q = round(q + 0.01 * si, 6)
                    res[tag] = {
                        "n_pr_ifaces": 1, "pr_dockq": q, "pr_fnat": 0.5,
                        "pr_interfaces": {if_key: {"fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0, "DockQ": q}},
                        "chain_map": dict(full_cm),
                    }
                return res
            return _runner

        for pdb in LOCKED_STAGE1B_TARGETS:
            nat_p = ref_dir / f"{pdb}_nat.cif.gz"
            topo, xyz_nat = _make_synthetic_cif_gz(nat_p, seqs[pdb], pdb)
            n_atoms = xyz_nat.shape[0]
            parsed_nat = parse_cif_label_atoms(nat_p, seqs[pdb])

            (s1_dir / pdb).mkdir(parents=True)
            (s1b_dir / pdb).mkdir(parents=True)
            t1_p = s1_dir / pdb / f"{pdb}_topology.pt"
            t1b_p = s1b_dir / pdb / f"{pdb}_topology.pt"
            torch.save(topo, t1_p)
            torch.save(topo, t1b_p)
            topo_sha = sha256_file(t1_p)

            oids = ["pkt_00", "pkt_01", "pkt_02", "pkt_03"]
            bp_pkts = {}
            for oi, oid in enumerate(oids):
                r_p = 1 if oi % 2 == 0 else 2
                bp_pkts[oid] = {
                    "opaque_id": oid,
                    "restraints": [
                        {"entity_a": 0, "res_a": r_p, "atom_a": "CA",
                         "entity_b": 1, "res_b": r_p, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0}
                    ],
                    "denom_k": 5.0,
                }
            bp_p = bp_dir / f"{pdb}_blind_packets.json"
            bp_p.write_text(json.dumps({"pdb": pdb, "packets": bp_pkts}, indent=2))
            bp_sha = sha256_file(bp_p)

            pub_targets[pdb] = {"blind_packets_sha256": bp_sha}
            sealed_targets[pdb] = {
                "cif_path": str(nat_p),
                "cif_sha256": sha256_file(nat_p),
                "blind_packets_sha256": bp_sha,
                "primary_iface": list(parsed_nat["native_contacts"].keys())[0],
                "coverage": {"n_ifaces": len(parsed_nat["native_contacts"])},
                "opaque_to_arm": {
                    "pkt_00": {"packet_id": "P1", "arm_name": "Clean"},
                    "pkt_01": {"packet_id": "P2", "arm_name": "Clean"},
                    "pkt_02": {"packet_id": "P1", "arm_name": "PermNull"},
                    "pkt_03": {"packet_id": "P2", "arm_name": "PermNull"},
                },
                "packets": {
                    "P1": {
                        "common_mask_endpoints_by_entity": {"prot": {"0": [1]}, "rna": {"1": [1]}},
                        "clean_only_endpoints_by_entity": {"prot": {"0": [1]}, "rna": {"1": [1]}},
                    },
                    "P2": {
                        "common_mask_endpoints_by_entity": {"prot": {"0": [2]}, "rna": {"1": [2]}},
                        "clean_only_endpoints_by_entity": {"prot": {"0": [2]}, "rna": {"1": [2]}},
                    },
                },
            }

            sets1, sets1b = {}, {}
            for st_i, st in enumerate(("u", "v")):
                fix_idx = 1 if st == "u" else 2
                # Base shifted away slightly; f010 slightly closer; f003 matches native closely
                base_x = torch.stack([xyz_nat + torch.tensor([0.0, 2.5 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                f010_x = torch.stack([xyz_nat + torch.tensor([0.0, 1.5 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                f003_x = torch.stack([xyz_nat + torch.tensor([0.0, 0.2 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])
                perm_x = torch.stack([xyz_nat + torch.tensor([0.0, 3.0 + 0.1 * si, 0.0]) * topo["is_rna_atom"].float()[:, None] for si in range(5)])

                pt1_d = {"Base_U_raw": base_x.clone(), "Base_U_RelV2": base_x.clone()}
                pt1b_d = {"Base_U_raw_repro": base_x.clone()}
                pkts1, pkts1b = {}, {}
                for oid in oids:
                    is_cl = oid in ("pkt_00", "pkt_01")
                    pt1_d[f"{oid}__W_early_raw"] = (f010_x if is_cl else perm_x).clone()
                    pt1_d[f"{oid}__W_early_RelV2"] = (f010_x if is_cl else perm_x).clone()
                    pt1b_d[f"{oid}__W_early_f003_raw"] = (f003_x if is_cl else perm_x).clone()
                    pt1b_d[f"{oid}__W_early_f003_RelV2"] = (f003_x if is_cl else perm_x).clone()

                    logs = []
                    for g in range(16):
                        th = 160.0 - 8.0 * g
                        logs.append({
                            "step": 90 + 2 * g, "sigma": th / 1.8, "t_hat": th,
                            "pre_grad_loss_per_sample": [10.0] * 5,
                            "pre_nograd_loss_per_sample": [10.0 - 0.2 * g] * 5,
                            "post_nograd_loss_per_sample": [8.0 - 0.2 * g] * 5,
                            "max_abs_y_minus_b": 0.0,
                            "updated_mask": [True] * 5, "fallback_mask": [False] * 5,
                            "pre_nan_to_num_nonfinite_grad_count": 0,
                            "g_rms": [0.0008] * 5, "applied_dx_rms": [1.0] * 5,
                            "atom_cap_A": 2.5 * th, "atom_cap_ratio": [0.1] * 5,
                            "n_fallback": 0, "n_nonfinite_after_fallback": 0,
                        })
                    scores = [0.5 + 0.05 * si for si in range(5)]
                    hl = [2.0 - 0.1 * si for si in range(5)]
                    pkts1[oid] = {"W_early": {"native_top1_idx": 4, "huber_rerank_idx": 4, "huber_invalid": 0, "wall_s": 10.0, "marginal_s": 12.0}}
                    pkts1b[oid] = {
                        "W_early_f003": {
                            "wall_s": 10.0, "post_s": 2.0, "rerank_s": 0.01, "marginal_s": 12.01,
                            "extra_forward_calls": 32,
                            "finite_raw": [True] * 5, "finite_rel": [True] * 5, "n_nonfinite_raw": 0,
                            "native_top1_idx": 4, "huber_rerank_idx": 4, "huber_invalid": 0,
                            "raw_final_huber_losses": hl, "raw_final_sat_counts": [1] * 5,
                            "huber_losses_rel": hl, "rel_final_sat_counts": [1] * 5,
                            "ranking_scores": scores, "vjp_logs": logs,
                        }
                    }

                pt1_p = s1_dir / pdb / f"{pdb}_{st}_coords.pt"
                pt1b_p = s1b_dir / pdb / f"{pdb}_{st}_f003_coords.pt"
                torch.save(pt1_d, pt1_p)
                torch.save(pt1b_d, pt1b_p)
                sets1[st] = {
                    "base_seed": 100 + st_i, "tape5_sha256": "a" * 64,
                    "base5_native_top1_idx": fix_idx,
                    "coords_pt_sha256": sha256_file(pt1_p), "packets": pkts1,
                }
                sets1b[st] = {
                    "base_seed": 100 + st_i, "tape5_sha256": "a" * 64,
                    "stage1_coords_pt_sha256": sha256_file(pt1_p),
                    "stage1_base_u_raw_repro_exact_equal": True,
                    "stage1_base_u_raw_repro_max_diff": 0.0,
                    "stage1_fixed_top1_idx": fix_idx,
                    "tfg_zero_max_step_parity_all_200": 0.0,
                    "coords_pt_sha256": sha256_file(pt1b_p), "packets": pkts1b,
                }

            t1_obj = {
                "pdb": pdb, "target_seed_id": TARGET_SEED_ID[pdb],
                "blind_packets_sha256": bp_sha, "topology_sha256": topo_sha,
                "n_atoms": n_atoms, "sets": sets1,
            }
            t1b_obj = {
                "pdb": pdb, "target_seed_id": TARGET_SEED_ID[pdb],
                "selected_opaque_ids": oids,
                "trunk_target_key": f"c2b_s1_{pdb}_off",
                "msa_seed_tag": "s=20261228",
                "msa_tape_sha": "b" * 64,
                "blind_packets_sha256": bp_sha, "topology_sha256": topo_sha,
                "n_atoms": n_atoms, "sets": sets1b,
            }
            (s1b_dir / pdb / f"{pdb}_stage1b_lock.json").write_text(json.dumps(t1b_obj, indent=2))
            lock1_targets[pdb] = t1_obj
            lock1b_targets[pdb] = t1b_obj

        sealed_p = ref_dir / "sealed_manifest.json"
        sealed_p.write_text(json.dumps({"targets": sealed_targets}, indent=2))
        pub_p = tmp / "pub.json"
        pub_p.write_text(json.dumps({"sealed_manifest_sha256": sha256_file(sealed_p), "targets": pub_targets}, indent=2))
        (s1_dir / "stage1_blind_lock.json").write_text(json.dumps({"targets": lock1_targets}, indent=2))
        lock1b_full = {
            "schema": "phase5_card2b_stage1b_diag_lock_v2",
            "vjp_rms_floor": 0.003, "vjp_budget": 0.08, "vjp_atom_cap_mult": 2.5, "huber_delta_A": 4.0,
            "W_EARLY": list(range(90, 121, 2)), "targets_order": list(LOCKED_STAGE1B_TARGETS),
            "targets": lock1b_targets,
        }
        (s1b_dir / "stage1b_diag_blind_lock.json").write_text(json.dumps(lock1b_full, indent=2))

        # Bootstrap synthetic matching Stage-1 eval report from exact same scoring functions
        rep1_p = s1_dir / "stage1_eval_report.json"
        # First write stub then populate cleanly by running a reference pass with dummy rep1? No: construct exact matching rep1 from our scoring!
        # Run a clean helper pass on a temp copy to build ground-truth rep1 structure
        s1b_boot = tmp / "boot_rep1"
        s1b_boot.mkdir()
        # Instead of circularity, compute synthetic rep1 explicitly from first pass with regression bypassed? Better: build exact rep1 directly via a 20-line helper!
        # Actually, compute exact expected rep1 using the exact same _make_fake_dockq and frozen primitives:
        for pdb in LOCKED_STAGE1B_TARGETS:
            nat_p = ref_dir / f"{pdb}_nat.cif.gz"
            parsed_nat = parse_cif_label_atoms(nat_p, seqs[pdb])
            nat_contacts = {ik: {(int(a), int(b)) for a, b in cs} for ik, cs in parsed_nat["native_contacts"].items()}
            if_meta = parsed_nat["iface_meta"]
            topo = torch.load(s1_dir / pdb / f"{pdb}_topology.pt", map_location="cpu", weights_only=False)
            is_p = topo["is_prot_atom"].numpy().astype(bool)
            is_r = topo["is_rna_atom"].numpy().astype(bool)
            a2t = topo["atom_to_token_idx"].numpy()
            asym_a = topo["asym_id"].numpy()[a2t]
            res_a = topo["residue_index"].numpy()[a2t]
            anames = topo["atom_names"]
            rep1_sets = {}
            for st in ("u", "v"):
                fix_idx = lock1_targets[pdb]["sets"][st]["base5_native_top1_idx"]
                pt1 = torch.load(s1_dir / pdb / f"{pdb}_{st}_coords.pt", map_location="cpu", weights_only=True)
                rep1_pkts = {}
                for pid, cl_oid in [("P1", "pkt_00"), ("P2", "pkt_01")]:
                    p_seal = sealed_targets[pdb]["packets"][pid]
                    cm_p, cm_r = p_seal["common_mask_endpoints_by_entity"]["prot"], p_seal["common_mask_endpoints_by_entity"]["rna"]
                    cl_p, cl_r = p_seal["clean_only_endpoints_by_entity"]["prot"], p_seal["clean_only_endpoints_by_entity"]["rna"]

                    def _synth_u(xyz_np: np.ndarray, ep_p, ep_r, mode: str) -> Dict[str, Any]:
                        pred_c, pres_ch, _ = extract_pred_heavy_contacts_by_cid(xyz_np, topo, cutoff_A=5.0)
                        per_if = {}
                        for ik, nc in nat_contacts.items():
                            im = if_meta[ik]
                            p_cset = pred_c.get(f"{im['prot_asym']}:{im['rna_asym']}", set())
                            ep_pl = ep_p.get(str(im["prot_entity"]), [])
                            ep_rl = ep_r.get(str(im["rna_entity"]), [])
                            if mode == "pm2":
                                fn, mh = make_sequence_mask_fn(ep_pl, ep_rl, 2)
                            elif mode == "pm4":
                                fn, mh = make_sequence_mask_fn(ep_pl, ep_rl, 4)
                            else:
                                ca_ch = parsed_nat["coords"][(im["prot_entity"], im["prot_asym"])]
                                c1_ch = parsed_nat["coords"][(im["rna_entity"], im["rna_asym"])]
                                m_px = [parsed_nat["coords"][(im["prot_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["prot_entity"]] for r in ep_pl if r in parsed_nat["coords"][(im["prot_entity"], a)]]
                                m_rx = [parsed_nat["coords"][(im["rna_entity"], a)][r] for a in parsed_nat["entity_asyms"][im["rna_entity"]] for r in ep_rl if r in parsed_nat["coords"][(im["rna_entity"], a)]]
                                fn, mh = make_spatial_mask_fn(ca_ch, c1_ch, m_px, m_rx, radius_A=8.0)
                            per_if[ik] = compute_unrestrained_fnat_single_iface(nc, p_cset, fn, mh, pred_chains_present=True)
                        return aggregate_interfaces_dual(per_if)

                    def _mk_sel(ten_rel: torch.Tensor, ten_raw: Optional[torch.Tensor], si: int, q_base: float) -> Dict[str, Any]:
                        x = ten_rel[si].numpy()
                        q = round(q_base + 0.01 * si, 6)
                        g = _fake_geom(nat_p, 1.0)
                        sn_c = same_type_nonlocal_pair_set(x, is_p, is_r, asym_a, res_a, anames, 1.5)
                        sn_b = same_type_nonlocal_pair_set(pt1["Base_U_raw"][si].numpy(), is_p, is_r, asym_a, res_a, anames, 1.5)
                        g["new_same_nonlocal_lt15"] = len(sn_c - sn_b)
                        if ten_raw is not None:
                            sn_m = same_type_nonlocal_pair_set(ten_raw[si].numpy(), is_p, is_r, asym_a, res_a, anames, 1.5)
                            g["new_same_nonlocal_lt15_vs_mode_raw"] = len(sn_c - sn_m)
                        v1 = bool(q >= 0.23)
                        v2 = bool(v1 and g["new_same_nonlocal_lt15"] == 0)
                        return {
                            "idx": si, "dockq": q, "geometry": g, "joint_pass_v1": v1, "joint_pass_v2": v2,
                            "unres_common_pm2": _synth_u(x, cm_p, cm_r, "pm2"),
                            "unres_common_pm4": _synth_u(x, cm_p, cm_r, "pm4"),
                            "unres_spatial_8A": _synth_u(x, cm_p, cm_r, "sp8"),
                            "unres_clean_only_pm2": _synth_u(x, cl_p, cl_r, "pm2"),
                        }

                    b_all = [_mk_sel(pt1["Base_U_RelV2"], None, si, 0.20) for si in range(5)]
                    w_all = [_mk_sel(pt1[f"{cl_oid}__W_early_RelV2"], pt1[f"{cl_oid}__W_early_raw"], si, 0.28) for si in range(5)]
                    rep1_pkts[pid] = {
                        "Clean": {
                            "Base_U_fixedTop1": b_all[fix_idx],
                            "Base_U_per_sample_5": {
                                "per_sample_dockq": [x["dockq"] for x in b_all],
                                "per_sample_unres_pm2_pooled_exact": [x["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"] for x in b_all],
                            },
                            "modes": {
                                "W_early": {
                                    "fixed_top1": w_all[fix_idx],
                                    "huber_rerank_top1": w_all[4],
                                    "native_top1": w_all[4],
                                    "per_sample_dockq": [x["dockq"] for x in w_all],
                                    "per_sample_unres_pm2_pooled_exact": [x["unres_common_pm2"]["pooled_contact_weighted_fnat_exact"] for x in w_all],
                                }
                            },
                        }
                    }
                rep1_sets[st] = {"packets": rep1_pkts}
            rep1_targets[pdb] = {"sets": rep1_sets}
        rep1_p.write_text(json.dumps({"targets": rep1_targets}, indent=2))

        # 3a. Run happy-path E2E Stage-1b evaluation
        rep = evaluate_stage1b_locked_run(
            s1b_dir, s1_dir, sealed_p,
            public_summary_path=pub_p, stage1_eval_report_path=rep1_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False,
            dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom,
            sequences_override=seqs,
        )
        _require(rep["evaluation_scope_manifest"]["total_scored_structs"] == 140,
                 f"Expected 140 scored structs, got {rep['evaluation_scope_manifest']}")
        _require(rep["overlap_regression_vs_stage1_report"]["passed"] is True, "Overlap regression failed")
        _require(rep["exploratory_summary"]["selectors"]["fixed_top1"]["macro"]["Clean_f003_vs_Base_U"]["dockq"]["n_valid_cells"] == 8,
                 "Expected 8/8 valid fixedTop1 cells")
        _require(rep["exploratory_summary"]["all5_same_index_paired"]["Clean_f003_vs_Base_U"]["n_valid_sample_pairs"]["dockq"] == 40,
                 "Expected 40/40 valid S5 pairs")
        _require(abs(rep["exploratory_summary"]["matched_interval_reversion_i90_to_118"]["Clean_fixed_top1"]["sum_R_over_sum_D"] - 0.9) < 1e-9,
                 "Expected exact 0.90 matched-interval ΣR/ΣD on synthetic linear trajectory")
        checks["synthetic_e2e_140structs_and_regression"] = {
            "passed": True,
            "scope": rep["evaluation_scope_manifest"],
            "overlap_reg": rep["overlap_regression_vs_stage1_report"],
        }

        # 3b. Overwrite refusal test
        ow_blocked = False
        try:
            evaluate_stage1b_locked_run(
                s1b_dir, s1_dir, sealed_p,
                public_summary_path=pub_p, stage1_eval_report_path=rep1_p,
                blind_packets_dir=bp_dir, enforce_locked_shas=False,
                dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom,
                sequences_override=seqs,
            )
        except ValueError as e:
            ow_blocked = "overwrite" in str(e).lower()
        _require(ow_blocked, "Failed to refuse overwrite of existing stage1b_eval_report.json")
        checks["overwrite_refusal"] = "PASS"
        (s1b_dir / "stage1b_eval_report.json").unlink()

        # 3c. Incomplete DockQ chain map -> marked invalid & recorded in missing_cells (NO backfill!)
        rep_inc = evaluate_stage1b_locked_run(
            s1b_dir, s1_dir, sealed_p,
            public_summary_path=pub_p, stage1_eval_report_path=rep1_p,
            blind_packets_dir=bp_dir, enforce_locked_shas=False,
            dockq_runner=_make_fake_dockq(fail_pdb="9N9C", fail_tag="pkt_00__W_early_f003_RelV2__u__1"),
            geom_auditor=_fake_geom, sequences_override=seqs,
        )
        dq_sum = rep_inc["exploratory_summary"]["selectors"]["fixed_top1"]["macro"]["Clean_f003_vs_Base_U"]["dockq"]
        _require(dq_sum["n_valid_cells"] == 7 and len(dq_sum["missing_cells"]) == 1 and dq_sum["complete_macro"] is None,
                 f"Incomplete chain map not properly isolated to missing_cells: {dq_sum}")
        s5_sum = rep_inc["exploratory_summary"]["all5_same_index_paired"]["Clean_f003_vs_Base_U"]
        _require(s5_sum["n_valid_sample_pairs"]["dockq"] == 39,
                 f"Expected 39/40 valid S5 pairs under 1 incomplete chain map, got {s5_sum['n_valid_sample_pairs']}")
        checks["incomplete_chain_map_missingness"] = "PASS"
        (s1b_dir / "stage1b_eval_report.json").unlink()

        # 3d. Tampered Stage-1 overlap report rejected!
        rep1_bad = json.loads(rep1_p.read_text())
        rep1_bad["targets"]["9N9C"]["sets"]["u"]["packets"]["P1"]["Clean"]["Base_U_per_sample_5"]["per_sample_dockq"][0] += 1e-3
        rep1_bad_p = tmp / "rep1_bad.json"
        rep1_bad_p.write_text(json.dumps(rep1_bad))
        reg_caught = False
        try:
            evaluate_stage1b_locked_run(
                s1b_dir, s1_dir, sealed_p,
                public_summary_path=pub_p, stage1_eval_report_path=rep1_bad_p,
                blind_packets_dir=bp_dir, enforce_locked_shas=False,
                dockq_runner=_make_fake_dockq(), geom_auditor=_fake_geom,
                sequences_override=seqs,
            )
        except ValueError as e:
            reg_caught = "overlap regression" in str(e).lower()
        _require(reg_caught, "Failed to reject tampered Stage-1 overlap report")
        checks["tampered_stage1_overlap_rejected"] = "PASS"

        # 3e. Tampered Base_U_raw_repro (1e-4 drift) rejected!
        pt_9u = s1b_dir / "9N9C" / "9N9C_u_f003_coords.pt"
        d_9u = torch.load(pt_9u, map_location="cpu", weights_only=True)
        d_9u["Base_U_raw_repro"][0, 0, 0] += 1e-4
        torch.save(d_9u, pt_9u)
        lk_bad = json.loads((s1b_dir / "stage1b_diag_blind_lock.json").read_text())
        lk_bad["targets"]["9N9C"]["sets"]["u"]["coords_pt_sha256"] = sha256_file(pt_9u)
        (s1b_dir / "stage1b_diag_blind_lock.json").write_text(json.dumps(lk_bad))
        (s1b_dir / "9N9C" / "9N9C_stage1b_lock.json").write_text(json.dumps(lk_bad["targets"]["9N9C"]))
        repro_caught = False
        try:
            verify_stage1b_lock_before_eval(
                s1b_dir, s1_dir, pub_p, rep1_p,
                blind_packets_dir=bp_dir, enforce_locked_shas=False,
            )
        except ValueError as e:
            repro_caught = "torch.equal" in str(e)
        _require(repro_caught, "Failed to reject 1e-4 Base_U_raw_repro drift")
        checks["tampered_base_repro_rejected"] = "PASS"

    # 4. `-O` optimization mode rejection subprocess check
    r_opt = subprocess.run(
        [sys.executable, "-O", str(Path(__file__)), "--pre_eval_check"],
        capture_output=True, text=True,
    )
    _require(r_opt.returncode != 0 and "optimization" in (r_opt.stderr + r_opt.stdout).lower(),
             f"Failed to reject python -O: rc={r_opt.returncode}, err={r_opt.stderr}")
    checks["python_dash_O_rejected"] = {"rc": r_opt.returncode, "passed": True}

    checks["ALL_SMOKE_TESTS_PASSED"] = True
    if smoke_out_path is not None:
        smoke_out_path.write_text(json.dumps(checks, indent=2))
    return checks


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2B Stage-1b Exploratory Reference Evaluation Adapter")
    ap.add_argument("--stage1b_dir", type=Path, default=C2B / "stage1b_diag_f003_locked")
    ap.add_argument("--stage1_dir", type=Path, default=C2B / "stage1_run_locked")
    ap.add_argument("--sealed_manifest", type=Path, default=C2B / "eval_sealed_2b" / "stage1_sealed_manifest.json")
    ap.add_argument("--public_summary", type=Path, default=C2B / "stage1_public_packet_summary.json")
    ap.add_argument("--expected_stage1b_lock_sha256", type=str, default=EXPECTED_STAGE1B_SHAS["stage1b_blind_lock_sha256"])
    ap.add_argument("--pre_eval_check", action="store_true", help="Run zero-sealed pre-evaluation lock check only (runnable as nobody).")
    ap.add_argument("--pre_eval_out", type=Path, default=None)
    ap.add_argument("--smoke_test", action="store_true", help="Run zero-reference synthetic E2E smoke test (runnable as nobody).")
    ap.add_argument("--smoke_out", type=Path, default=None)
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(args.smoke_out)
        print(json.dumps(res, indent=2))
        return

    if args.pre_eval_check:
        _, _, _, _, _, _, _, audit = verify_stage1b_lock_before_eval(
            args.stage1b_dir,
            args.stage1_dir,
            args.public_summary,
            args.stage1_dir / "stage1_eval_report.json",
            enforce_locked_shas=True,
            expected_stage1b_lock_sha256=args.expected_stage1b_lock_sha256,
        )
        if args.pre_eval_out is not None:
            args.pre_eval_out.write_text(json.dumps(audit, indent=2))
        print(json.dumps(audit, indent=2))
        return

    rep = evaluate_stage1b_locked_run(
        args.stage1b_dir,
        args.stage1_dir,
        args.sealed_manifest,
        public_summary_path=args.public_summary,
        enforce_locked_shas=True,
        expected_stage1b_lock_sha256=args.expected_stage1b_lock_sha256,
    )
    print(json.dumps({
        "schema": rep["schema"],
        "eval_wall_s": rep["eval_wall_s"],
        "evaluation_scope_manifest": rep["evaluation_scope_manifest"],
        "overlap_regression_vs_stage1_report": rep["overlap_regression_vs_stage1_report"],
    }, indent=2))


if __name__ == "__main__":
    main()
