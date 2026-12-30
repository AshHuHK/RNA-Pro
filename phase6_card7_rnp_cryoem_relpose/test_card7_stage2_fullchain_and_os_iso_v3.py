#!/usr/bin/env python3
"""
Phase 6 Card #7 — Complete Stage II Offline Synthetic Full-Chain Integration Suite (`v3`)
(Closes BOTH remaining Codex #1 §302 blockers cleanly:
  1. **Technical Failure Priority Tested Directly on Selected Fixed Slot (`§302.2`)**:
     * Tests `s*=4` (`ABSTAIN_GRID_TOO_LARGE`) AND solver-exception slot on BOTH `A3` and `A4`:
       verifies `tech_failure=True`, `fallback_to_a1=False`, `linked_fallback_eligible=False`,
       and `J_set="INDETERMINATE", Y_set=None` (NEVER `FAIL/0` or `PASS/1`!), while normal
       scientific abstention/ambiguity still inherits `A1` byte-identically!
     * Verifies `ERR_ONE_SIDED_UNKNOWN_LINKED_FLAG` rejection!
  2. **ALL 5 Arms (`A1, A2, A3, A3_mismap, A4`) Run Identical Real `run_postgen_working_map_eval_registration`
     Strictly After Freeze Using Each Target's Own Working Half-Map (`§302.3`)**:
     * Executed inside OS-isolated `nobody (65534:65534)` vs `root 0500` sealed `half2` vault,
       comparing raw output file bytes (`cmp`) across bundles A and B, verifying exact
       `frozen_coords_sha256` linkage across all 5 arms, `eval_role` distinction (`u` primary
       fixed-slot vs `v` diagnostic-only undefined `s*`), chain-disjoint grouping (`52` groups),
       and committed local RNA-mask source + undefined-denominator policy!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnp_cryoem_relpose_v3 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402
import card7_edm_5arm_runner_core_v3 as core  # noqa: E402
import test_card7_gate0b_synthetic_v3 as t0b  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"STAGE2_V3_CHECK_FAILED: {msg}")


def expect_raises(fn, exc_substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if exc_substr not in str(exc):
            raise RuntimeError(f"Expected {exc_substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {exc_substr!r}, succeeded instead!")


def build_protenix_noise_schedule_200() -> torch.Tensor:
    n_step = 200
    s_max, s_min, rho, sigma_data = 160.0, 4e-4, 7.0, 16.0
    step_size = 1.0 / n_step
    step_indices = torch.arange(n_step + 1, dtype=torch.float32)
    t_step_list = sigma_data * (
        s_max ** (1.0 / rho)
        + step_indices * step_size * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))
    ) ** rho
    t_step_list[..., -1] = 0.0
    return t_step_list


def _kabsch_align_np(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    sc = src_pts.mean(axis=0, keepdims=True)
    dc = dst_pts.mean(axis=0, keepdims=True)
    H = (src_pts - sc).T @ (dst_pts - dc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return (src_pts - sc) @ R.T + dc


def make_synthetic_mock_denoiser(prot_target_c: np.ndarray, rna_bad_c: np.ndarray, p_mask: np.ndarray, r_mask: np.ndarray):
    p_ref_np = np.asarray(prot_target_c, dtype=np.float64)
    r_bad_np = np.asarray(rna_bad_c, dtype=np.float64)
    p_ref = torch.as_tensor(p_ref_np, dtype=torch.float32)
    r_bad = torch.as_tensor(r_bad_np, dtype=torch.float32)

    def denoise_fn(x_noisy: torch.Tensor, t_hat: torch.Tensor, step_i: int) -> torch.Tensor:
        out = torch.empty_like(x_noisy)
        for s in range(x_noisy.shape[0]):
            if step_i <= 125:
                out[s, p_mask, :] = p_ref
                out[s, r_mask, :] = r_bad
            else:
                xn = x_noisy[s].detach().cpu().to(torch.float64).numpy()
                out[s, p_mask, :] = torch.as_tensor(_kabsch_align_np(p_ref_np, xn[p_mask]), device=x_noisy.device, dtype=x_noisy.dtype)
                out[s, r_mask, :] = torch.as_tensor(_kabsch_align_np(r_bad_np, xn[r_mask]), device=x_noisy.device, dtype=x_noisy.dtype)
        return out

    return denoise_fn


def synthetic_localrel_stub(coords_f32: np.ndarray, p_mask: np.ndarray, r_mask: np.ndarray, *, force_fail: bool = False) -> Tuple[np.ndarray, str]:
    out = np.asarray(coords_f32, dtype=np.float32).copy()
    if force_fail or (not np.isfinite(out).all()):
        return out, "FAIL"
    cf = rel.steric_clash_fraction(out[p_mask].astype(np.float64), out[r_mask].astype(np.float64), clash_dist=1.5)
    return out, ("FAIL" if cf > 0.15 else "PASS")


def run_nobody_fullchain_uv_worker(
    bundle_dir: Path,
    sealed_vault_dir: Path,
    work_mrc_name: str,
    wrong_mrc_name: str,
    out_json: Path,
) -> None:
    """
    Full `u/v + tech-fail set w × S=5 × ALL 5 ARMS (A1/A2/A3/A3_mismap/A4) × Real 5-Arm Post-Gen
    Working-Map Eval Registration` worker executed strictly under unprivileged `nobody` (`65534:65534`)!
    """
    vault_blocked = False
    try:
        list(sealed_vault_dir.iterdir())
    except PermissionError:
        vault_blocked = True
    check(vault_blocked, "CRITICAL_OS_ISOLATION_FAIL: worker accessed sealed half2 vault!")

    work_mrc = bundle_dir / work_mrc_name
    wrong_mrc = bundle_dir / wrong_mrc_name

    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
    n_p, n_r = len(prot_c), len(rna_c)
    p_els = ["C"] * n_p; p_rids = list(range(1, n_p + 1))
    r_els = ["P"] * n_r; r_rids = list(range(1, n_r + 1))
    all_els = p_els + r_els
    all_chains = (["A"] * n_p) + (["B"] * n_r)
    all_rids = p_rids + r_rids
    p_mask = np.zeros(n_p + n_r, dtype=bool); p_mask[:n_p] = True; r_mask = ~p_mask

    R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_init = prot_c @ R_P.T + t_P
    rna_wrong = rna_c @ R_wrong.T + t_wrong

    # Precomputed template solves for lightweight branch-coverage router (explicitly disclosed!)
    real_sol_true = mrc.solve_real_mrc_relative_pose_working_only(prot_init, p_els, p_rids, rna_wrong, r_els, r_rids, work_mrc)
    check(real_sol_true["status"] == "DELIVERED_UNIQUE_POSE", "Precomputed template true solve failed")
    real_sol_wrong = mrc.solve_real_mrc_relative_pose_working_only(prot_init, p_els, p_rids, rna_wrong, r_els, r_rids, wrong_mrc)
    check(real_sol_wrong["status"] == "ABSTAIN_WRONG_OR_UNMATCHED_MAP", "Precomputed template wrong solve failed")

    sched = build_protenix_noise_schedule_200()
    denoise_fn = make_synthetic_mock_denoiser(prot_init, rna_wrong, p_mask, r_mask)
    centre_fn = lambda x: x - x.mean(dim=-2, keepdim=True)

    # On `set u` (`real_slot0=True`), slot 0 of A3, A4, and A3_mismap invokes the REAL UN-STUBBED
    # `mrc.solve_real_mrc_relative_pose_working_only(p_c, ..., mrc_p)` on the live EDM coordinates & path!
    # Slots 1..4 (and non-`u` branch probes) use the explicitly disclosed routed test double:
    #   slot 1: near-tied ambiguity; slot 2: scientific RNA abstention;
    #   slot 3: solver exception (`RuntimeError` -> tech_failure=True!); slot 4: `ABSTAIN_GRID_TOO_LARGE` (`tech_failure=True`!)
    def make_routed_stub_solver(is_wrong: bool, *, real_slot0: bool = False):
        call_i = {"k": 0}

        def _stub(p_c, p_e, p_r, r_c, r_e, r_r, mrc_p, *, origin_policy="strict_declared"):
            slot = call_i["k"] % 5
            call_i["k"] += 1
            if real_slot0 and slot == 0:
                return mrc.solve_real_mrc_relative_pose_working_only(
                    p_c, p_e, p_r, r_c, r_e, r_r, mrc_p, origin_policy=origin_policy
                )
            if is_wrong:
                if slot == 0:
                    return real_sol_wrong
                if slot == 1:
                    return {"status": "ABSTAIN_GRID_TOO_LARGE", "abstained": True, "ambiguity_detected": False, "selected_candidate": None}
                if slot == 2:
                    return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                            "selected_candidate": None, "top_rejected_candidate": None,
                            "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
                return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                        "selected_candidate": None, "top_rejected_candidate": real_sol_true["selected_candidate"],
                        "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
            if slot == 0:
                return real_sol_true
            if slot == 1:
                return {**real_sol_true, "status": "DELIVERED_NEAR_TIED_MULTI_POSE", "ambiguity_detected": True}
            if slot == 2:
                return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                        "selected_candidate": None, "top_rejected_candidate": real_sol_true["selected_candidate"],
                        "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
            if slot == 3:
                raise RuntimeError("SYNTHETIC_SOLVER_CRASH_BRANCH")
            return {"status": "ABSTAIN_GRID_TOO_LARGE", "abstained": True, "ambiguity_detected": False, "selected_candidate": None}

        return _stub

    sets_report: Dict[str, Any] = {}
    work_mrc_sha = hashlib.sha256(work_mrc.read_bytes()).hexdigest()
    # Four synthetic test sets inside the OS-isolated worker:
    #   "u": valid s*=0 (runs ALL 5 ARMS through real `run_postgen_working_map_eval_registration` on `work_mrc`!)
    #   "v": partial NaN -> s*=None (undefined -> J=INDETERMINATE, Y=?; diagnostic-only eval reg!)
    #   "w_techfail_grid": s*=4 (`ABSTAIN_GRID_TOO_LARGE` selected while A1=FAIL/0 -> A3 & A4 MUST yield INDETERMINATE/?)
    #   "w_techfail_exc":  s*=3 (`RuntimeError` solver crash selected while A1=PASS/1 -> A3 & A4 MUST yield INDETERMINATE/?; A3_mismap normal fallback inherits PASS/1!)
    for set_name, set_role, base_seed, a1_scores_raw, force_lr_fail_slot, run_full_5arm_eval in [
        ("u", "primary_u_defined_s_star", 202607, [0.91, 0.72, 0.85, 0.88, 0.64], 4, True),
        ("v", "primary_v_undefined_s_star", 202699, [0.82, float("nan"), 0.79, 0.90, 0.61], -1, False),
        ("w_techfail_grid", "techfail_probe_s_star_grid_too_large_a1_fail", 202607, [0.50, 0.51, 0.52, 0.53, 0.99], 4, False),
        ("w_techfail_exc", "techfail_probe_s_star_solver_exception_a1_pass", 202607, [0.50, 0.51, 0.52, 0.99, 0.53], -1, False),
    ]:
        s_star = core.select_fixed_slot_a1(a1_scores_raw)
        torch.manual_seed(base_seed)
        x_a1, _ = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=5, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids, arm="A1",
        )
        torch.manual_seed(base_seed)
        x_a2, logs_a2 = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=5, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A2", a2_seed_base=base_seed + 500,
        )
        use_real_s0 = (set_name == "u")
        torch.manual_seed(base_seed)
        x_a4, logs_a4 = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=5, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A4", work_mrc_path=work_mrc, solver_fn=make_routed_stub_solver(is_wrong=False, real_slot0=use_real_s0),
        )

        a3_stub = make_routed_stub_solver(is_wrong=False, real_slot0=use_real_s0)
        mis_stub = make_routed_stub_solver(is_wrong=True, real_slot0=use_real_s0)
        frc_stub = make_routed_stub_solver(is_wrong=True, real_slot0=False)

        arm_final_coords: Dict[str, List[np.ndarray]] = {"A1": [], "A2": [], "A3": [], "A3_mismap": [], "A4": []}
        arm_j_raw: Dict[str, List[str]] = {"A1": [], "A2": [], "A3": [], "A3_mismap": [], "A4": []}
        arm_tech_fail: Dict[str, List[bool]] = {"A1": [], "A2": [], "A3": [], "A3_mismap": [], "A4": []}
        a3_recs: List[Dict[str, Any]] = []
        mis_recs: List[Dict[str, Any]] = []
        frc_recs: List[Dict[str, Any]] = []

        for s in range(5):
            raw_s_f32 = x_a1[s].numpy().astype(np.float32)
            p1, j1 = synthetic_localrel_stub(raw_s_f32, p_mask, r_mask, force_fail=(s == force_lr_fail_slot))
            p2, j2 = synthetic_localrel_stub(x_a2[s].numpy().astype(np.float32), p_mask, r_mask)
            p4, j4 = synthetic_localrel_stub(x_a4[s].numpy().astype(np.float32), p_mask, r_mask)

            a3_raw, r3 = core.run_arm3_final_state_slot(raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, work_mrc, solver_fn=a3_stub)
            if r3["tech_failure"]:
                # Technical failure NEVER inherits A1's J/Y!
                p3, j3 = a3_raw.copy(), "INDETERMINATE"
            elif r3["fallback_to_a1"]:
                check(r3["fallback_byte_identical_to_raw"] and r3["linked_fallback_eligible"] and a3_raw.dtype == np.float32, "Normal FP32 fallback broken")
                p3, j3 = p1.copy(), j1
            else:
                p3, j3 = synthetic_localrel_stub(a3_raw, p_mask, r_mask)

            mis_raw, rm = core.run_arm3_final_state_slot(raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, wrong_mrc, solver_fn=mis_stub)
            if rm["tech_failure"]:
                pm, jm = mis_raw.copy(), "INDETERMINATE"
            else:
                check(rm["fallback_to_a1"] and rm["fallback_byte_identical_to_raw"] and mis_raw.dtype == np.float32, "Mismap fallback broken")
                pm, jm = p1.copy(), j1

            _, rf = core.run_arm3_mismap_forced_diagnostic(raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, wrong_mrc, solver_fn=frc_stub)

            arm_final_coords["A1"].append(p1); arm_j_raw["A1"].append(j1); arm_tech_fail["A1"].append(False)
            arm_final_coords["A2"].append(p2); arm_j_raw["A2"].append(j2); arm_tech_fail["A2"].append(bool(logs_a2[s]["tech_failure"]))
            arm_final_coords["A3"].append(p3); arm_j_raw["A3"].append(j3); arm_tech_fail["A3"].append(bool(r3["tech_failure"]))
            arm_final_coords["A3_mismap"].append(pm); arm_j_raw["A3_mismap"].append(jm); arm_tech_fail["A3_mismap"].append(bool(rm["tech_failure"]))
            arm_final_coords["A4"].append(p4); arm_j_raw["A4"].append(j4); arm_tech_fail["A4"].append(bool(logs_a4[s]["tech_failure"]))
            a3_recs.append(r3); mis_recs.append(rm); frc_recs.append(rf)

        # ALL 5 ARMS run identical real `run_postgen_working_map_eval_registration` on frozen final coords using `work_mrc`!
        eval_regs: Dict[str, Any] = {}
        if run_full_5arm_eval:
            check(s_star is not None, "Expected defined s* on primary set u")
            for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4"):
                reg = core.run_postgen_working_map_eval_registration(
                    arm_final_coords[arm_name][s_star], all_els, all_chains, all_rids, work_mrc,
                    rna_atom_mask=r_mask, eval_role="primary_fixed_slot",
                )
                exp_sha = hashlib.sha256(arm_final_coords[arm_name][s_star].tobytes()).hexdigest()
                check(
                    reg["ok"]
                    and reg["frozen_coords_sha256"] == exp_sha
                    and reg["work_mrc_sha256"] == work_mrc_sha
                    and reg["n_chain_disjoint_groups"] == n_p + n_r
                    and reg["work_half1_local_rna_eval"]["status"] == "OK",
                    f"5-arm eval reg failed for {arm_name}",
                )
                eval_regs[arm_name] = reg
        elif s_star is None:
            for arm_diag in ("A1", "A3"):
                reg_d = core.run_postgen_working_map_eval_registration(
                    arm_final_coords[arm_diag][0], all_els, all_chains, all_rids, work_mrc,
                    rna_atom_mask=r_mask, eval_role="diagnostic_only_undefined_s_star",
                )
                check(reg_d["ok"] and reg_d["work_mrc_sha256"] == work_mrc_sha, f"Diagnostic eval reg failed for {arm_diag}")
                eval_regs[f"diagnostic_slot0_{arm_diag}"] = reg_d

        # Fixed-slot J/Y adjudication with technical failure priority!
        jy_commit = {}
        for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4"):
            if s_star is None:
                j_set, y_set = core.eval_set_j_and_y(False, "INDETERMINATE", None, tech_failure=False)
            else:
                # Pass a synthetic 0.50 DockQ probe ONLY to prove tech_failure STILL forces ("INDETERMINATE", None)!
                probe_dq = 0.50 if set_name.startswith("w_techfail") else None
                j_set, y_set = core.eval_set_j_and_y(
                    True, arm_j_raw[arm_name][s_star], probe_dq, tech_failure=arm_tech_fail[arm_name][s_star]
                )
            jy_commit[arm_name] = {
                "J_set": j_set,
                "Y_set": y_set,
                "tech_failure": (False if s_star is None else arm_tech_fail[arm_name][s_star]),
            }

        sets_report[set_name] = {
            "set_role": set_role,
            "fixed_slot_s_star": s_star,
            "a3_recs": a3_recs,
            "a3_mismap_recs": mis_recs,
            "a3_mismap_forced_statuses": [r["status"] for r in frc_recs],
            "a4_logs": logs_a4,
            "jy_commit_fixed_slot": jy_commit,
            "postgen_eval_regs": eval_regs,
            "final_coords_sha256": {
                arm_name: [hashlib.sha256(arr.tobytes()).hexdigest() for arr in arm_final_coords[arm_name]]
                for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4")
            },
        }

    # Assert Codex #1 §302.2 directly inside worker (both A1=FAIL/0 AND A1=PASS/1 cases!)
    check(sets_report["w_techfail_grid"]["jy_commit_fixed_slot"]["A1"] == {"J_set": "FAIL", "Y_set": 0, "tech_failure": False}, "w_techfail_grid A1 mismatch")
    check(sets_report["w_techfail_exc"]["jy_commit_fixed_slot"]["A1"] == {"J_set": "PASS", "Y_set": 1, "tech_failure": False}, "w_techfail_exc A1 mismatch")
    check(sets_report["w_techfail_exc"]["jy_commit_fixed_slot"]["A3_mismap"] == {"J_set": "PASS", "Y_set": 1, "tech_failure": False}, "w_techfail_exc A3_mismap normal fallback mismatch")
    for tf_set in ("w_techfail_grid", "w_techfail_exc"):
        for arm_chk in ("A3", "A4"):
            c_rec = sets_report[tf_set]["jy_commit_fixed_slot"][arm_chk]
            check(c_rec["tech_failure"] is True and c_rec["J_set"] == "INDETERMINATE" and c_rec["Y_set"] is None, f"Tech failure leaked on {tf_set}/{arm_chk}: {c_rec}")
        s_tf = sets_report[tf_set]["fixed_slot_s_star"]
        check(sets_report[tf_set]["a3_recs"][s_tf]["linked_fallback_eligible"] is False, f"Tech failure falsely linked on {tf_set}")
        check(sets_report[tf_set]["a4_logs"][s_tf]["linked_fallback_eligible"] is False, f"A4 tech failure falsely linked on {tf_set}")

    # Assert A4 normal scientific fallback slots (1, 2) are byte-identical to A1!
    for s_fb in (1, 2):
        check(sets_report["u"]["final_coords_sha256"]["A4"][s_fb] == sets_report["u"]["final_coords_sha256"]["A1"][s_fb], f"A4 normal bypass slot {s_fb} != A1")
        check(sets_report["u"]["a4_logs"][s_fb]["linked_fallback_eligible"] is True, f"A4 normal bypass slot {s_fb} not linked eligible")

    # Assert ALL 5 arms ran identical real postgen eval registration on set u (and A1==A3_mismap since slot 0 fell back to A1!)
    u_regs = sets_report["u"]["postgen_eval_regs"]
    check(set(u_regs.keys()) == {"A1", "A2", "A3", "A3_mismap", "A4"}, "Not all 5 arms registered!")
    check(u_regs["A3_mismap"]["frozen_coords_sha256"] == u_regs["A1"]["frozen_coords_sha256"], "A3_mismap fallback sha != A1")
    check(u_regs["A3_mismap"]["work_half1_cc"] == u_regs["A1"]["work_half1_cc"], "A3_mismap eval CC != A1 on identical coords")
    check(u_regs["A3_mismap"]["work_half1_local_rna_eval"] == u_regs["A1"]["work_half1_local_rna_eval"], "A3_mismap local RNA CC != A1")
    check(u_regs["A3"]["work_half1_cc"] > u_regs["A1"]["work_half1_cc"], "Expected A3 working-map CC > wrong-pocket A1")
    check(u_regs["A3"]["work_half1_local_rna_eval"]["cc"] > u_regs["A1"]["work_half1_local_rna_eval"]["cc"], "Expected A3 local RNA CC > wrong-pocket A1")

    payload = {
        "schema": "phase6_card7_stage2_nobody_fullchain_uv_worker_v3",
        "uid": os.getuid(),
        "gid": os.getgid(),
        "vault_permission_denied": vault_blocked,
        "coverage_disclosure": {
            "real_code_bridge": [
                "TEST 1 un-stubbed realmap_v3 FP32 bridge on synthetic work_mrc & wrong_mrc (624 B -> 624 B)",
                "Set u slot 0 (s*=0) un-stubbed REAL realmap_v3 solves on live EDM states & paths for A3, A4 (step 125), AND A3_mismap (wrong_mrc abstention)",
                "ALL 5 arms (A1, A2, A3, A3_mismap, A4) real run_postgen_working_map_eval_registration on set u using own work_mrc + masked local RNA CC",
                "card7_edm_5arm_runner_core_v3 200-step FP32 EDM loop + fixed-slot J/Y tech-failure priority",
            ],
            "explicit_test_doubles": [
                "Kabsch algebraic mock denoiser (zero checkpoint weights)",
                "lightweight synthetic_localrel_stub (zero OpenMM)",
                "precomputed-template slot-routed solver stub ONLY on slots 1..4 / forced-diagnostic / v / techfail probes (branch routing ONLY, NOT wrong-map specificity!)",
            ],
        },
        "sets": sets_report,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "stage2_fullchain_os_iso_v3_out"))
    ap.add_argument("--nobody_worker", action="store_true")
    ap.add_argument("--bundle_dir", type=str, default="")
    ap.add_argument("--sealed_vault_dir", type=str, default="")
    ap.add_argument("--work_mrc_name", type=str, default="")
    ap.add_argument("--wrong_mrc_name", type=str, default="")
    ap.add_argument("--worker_out_json", type=str, default="")
    args = ap.parse_args()

    if args.nobody_worker:
        run_nobody_fullchain_uv_worker(
            Path(args.bundle_dir), Path(args.sealed_vault_dir), args.work_mrc_name, args.wrong_mrc_name, Path(args.worker_out_json)
        )
        return

    t0 = time.perf_counter()
    sched = build_protenix_noise_schedule_200()
    t_hat_125 = float(sched[125].item()) * (0.8 + 1.0)
    check(abs(t_hat_125 - 24.767868) < 1e-4, f"t_hat@125 mismatch: {t_hat_125}")

    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
    n_p, n_r = len(prot_c), len(rna_c)
    p_els = ["C"] * n_p; p_rids = list(range(1, n_p + 1))
    r_els = ["P"] * n_r; r_rids = list(range(1, n_r + 1))
    p_mask = np.zeros(n_p + n_r, dtype=bool); p_mask[:n_p] = True; r_mask = ~p_mask

    R_P_true = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P_true = np.array([-4.0, 1.0, -0.5])
    R_R_true = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R_true = np.array([8.5, -3.0, 2.0])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_world = prot_c @ R_P_true.T + t_P_true
    rna_world = rna_c @ R_R_true.T + t_R_true
    rna_wrong = rna_c @ R_wrong.T + t_wrong

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gx_s = -40.5 + np.arange(59, dtype=np.float64) * 1.5
        gy_s = -39.0 + np.arange(56, dtype=np.float64) * 1.5
        gz_s = -45.0 + np.arange(57, dtype=np.float64) * 1.5
        orig_s = np.array([-40.5, -39.0, -45.0], dtype=np.float64)
        A_s, Ai_s = mrc.build_grid_affines(orig_s, np.array([1.5, 1.5, 1.5]))

        h1_true, h2_true = t0b.heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx_s, gy_s, gz_s, rna_amp=1.0, noise_sigma=0.06, seed=88)
        decoy_rod1 = np.column_stack([np.linspace(-18.0, 18.0, 18), np.full(18, -14.0), np.full(18, 12.0)])
        decoy_rod2 = np.column_stack([np.full(16, 15.0), np.linspace(-16.0, 16.0, 16), np.full(16, -13.0)])
        decoy_pts = np.vstack([decoy_rod1, decoy_rod2])
        h1_wrong, _ = t0b.heterogeneous_forward_halfmaps(decoy_pts, np.ones(len(decoy_pts)), None, None, gx_s, gy_s, gz_s, rna_amp=0.0, noise_sigma=0.12, seed=700)

        p_work_true = td_p / "work_true.map.gz"
        p_work_wrong = td_p / "work_wrong.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_true, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), p_work_true)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_wrong, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), p_work_wrong)

        # TEST 1: Un-stubbed realmap_v3 FP32 bridge (624B==624B fallback + 0.08A recovery)
        raw_f32 = np.vstack([prot_world, rna_wrong]).astype(np.float32)
        out_fb, rec_fb = core.run_arm3_final_state_slot(raw_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_wrong)
        check(rec_fb["fallback_to_a1"] and rec_fb["fallback_byte_identical_to_raw"] and (not rec_fb["tech_failure"]) and rec_fb["linked_fallback_eligible"], "Real FP32 fallback bad")
        check(out_fb.dtype == np.float32 and out_fb.nbytes == 624 and out_fb.tobytes() == raw_f32.tobytes(), "FP32 bytes drifted")
        out_ok, rec_ok = core.run_arm3_final_state_slot(raw_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_true)
        check(rec_ok["applied_pose"] and out_ok.dtype == np.float32 and out_ok[p_mask].tobytes() == raw_f32[p_mask].tobytes(), "FP32 apply bad")
        a3_rmsd = float(np.sqrt(np.mean(np.sum((out_ok[r_mask].astype(np.float64) - rna_world) ** 2, axis=1))))
        check(a3_rmsd < 1.5, f"FP32 A3 RMSD={a3_rmsd}")
        print(f"[STAGE2-V3 TEST 1 PASS] Real un-stubbed FP32 fallback 624B==624B & A3 RMSD={a3_rmsd:.3f}A!", flush=True)

        # TEST 2: OS-Isolated Full `u/v + tech-fail` × ALL 5 ARMS Real Post-Gen Eval Registration Dual-Bundle Raw-Byte `cmp`!
        os.chmod(td_p, 0o755)
        exec_mode = "cross_uid_root_to_nobody" if os.geteuid() == 0 else "same_uid_chmod000_replay"
        raw_out_bytes: Dict[str, bytes] = {}; raw_out_sha: Dict[str, str] = {}; parsed_out: Dict[str, Dict[str, Any]] = {}; vault_meta: Dict[str, Dict[str, Any]] = {}

        for tag, tid, h2_arr in [("A", "T01", h2_true), ("B", "T99", -77.0 * h2_true + 123.4)]:
            b_dir = td_p / f"blind_{tag}"; v_dir = td_p / f"sealed_vault_{tag}"; out_dir_w = td_p / f"out_{tag}"
            b_dir.mkdir(); v_dir.mkdir(); out_dir_w.mkdir()
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_true, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b_dir / f"{tid}_work_half1.map.gz")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_wrong, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b_dir / f"{tid}_wrong_half1.map.gz")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2_arr, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), v_dir / f"{tid}_heldout_half2.map.gz")

            for f in b_dir.iterdir(): os.chmod(f, 0o444)
            os.chmod(b_dir, 0o555)
            for f in v_dir.iterdir(): os.chmod(f, 0o400)
            os.chmod(v_dir, 0o500 if os.geteuid() == 0 else 0o000)
            if os.geteuid() == 0: os.chown(out_dir_w, 65534, 65534)

            st_v = os.stat(v_dir)
            vault_meta[tag] = {"owner_uid": st_v.st_uid, "owner_gid": st_v.st_gid, "mode_oct": oct(stat.S_IMODE(st_v.st_mode))}
            w_out = out_dir_w / "worker_out.json"
            this_script = Path(__file__).resolve()
            try:
                if os.geteuid() == 0:
                    subprocess.run([
                        "su", "-s", "/bin/bash", "nobody", "-c",
                        f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 {sys.executable} -I -B {this_script} "
                        f"--nobody_worker --bundle_dir {b_dir} --sealed_vault_dir {v_dir} "
                        f"--work_mrc_name {tid}_work_half1.map.gz --wrong_mrc_name {tid}_wrong_half1.map.gz "
                        f"--worker_out_json {w_out}",
                    ], check=True)
                else:
                    run_nobody_fullchain_uv_worker(b_dir, v_dir, f"{tid}_work_half1.map.gz", f"{tid}_wrong_half1.map.gz", w_out)
            finally:
                os.chmod(v_dir, 0o700); os.chmod(b_dir, 0o755)

            rb = w_out.read_bytes()
            raw_out_bytes[tag] = rb; raw_out_sha[tag] = hashlib.sha256(rb).hexdigest(); parsed_out[tag] = json.loads(rb.decode("utf-8"))

        check(raw_out_bytes["A"] == raw_out_bytes["B"], "Raw worker output bytes differed across bundles A vs B!")
        u_eval_ccs = {arm: parsed_out["A"]["sets"]["u"]["postgen_eval_regs"][arm]["work_half1_cc"] for arm in ("A1", "A2", "A3", "A3_mismap", "A4")}
        u_local_rna_ccs = {arm: parsed_out["A"]["sets"]["u"]["postgen_eval_regs"][arm]["work_half1_local_rna_eval"]["cc"] for arm in ("A1", "A2", "A3", "A3_mismap", "A4")}
        print(f"[STAGE2-V3 TEST 2 PASS] ALL 5 arms real eval-reg ({exec_mode}, uid={parsed_out['A']['uid']}): raw bytes A==B ({raw_out_sha['A'][:16]}), 5-arm CCs={u_eval_ccs}, local_rna_CCs={u_local_rna_ccs}!", flush=True)

    # TEST 3: Strict Domain Guards + One-Sided Unknown Linked Rejection + Undefined Local-Mask Denom + Statistical Impact of Tech-Failure Non-Inheritance (§302.2!)
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(float("nan"), 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(2, 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [("?", 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)], linked_identical_flags=[True]), "ERR_CONTRADICTORY_LINKED_IDENTICAL_PAIR")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(1, None)], linked_identical_flags=[True]), "ERR_ONE_SIDED_UNKNOWN_LINKED_FLAG")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(None, 0)], linked_identical_flags=[True]), "ERR_ONE_SIDED_UNKNOWN_LINKED_FLAG")
    expect_raises(lambda: core.eval_set_j_and_y(True, "PASS", True), "ERR_INVALID_DOCKQ_TYPE")
    expect_raises(lambda: core.eval_set_j_and_y(True, "PASS", 1.2), "ERR_DOCKQ_OUT_OF_RANGE_0_1")
    check(core.eval_set_j_and_y(True, "PASS", 0.90, tech_failure=True) == ("INDETERMINATE", None), "tech_failure override failed")
    check(core.adjudicate_primary_sign_test_all_completions([])["status"] == "EMPTY_ESTIMAND", "Empty estimand failed")
    # Confirm Codex #1 §302.2 example: 6 wins + (1, ?) -> worst p=0.125 (NOT confirmed), vs erroneously inheriting (1, 1) -> p=0.03125!
    adj_unk = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(1, None)])
    adj_tie = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(1, 1)])
    check(abs(adj_unk["primary_conservative_independent_completions"]["p_max"] - 0.125) < 1e-12 and (not adj_unk["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"]), "6w+(1,?) bound wrong")
    check(abs(adj_tie["primary_conservative_independent_completions"]["p_max"] - 0.03125) < 1e-12 and adj_tie["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"], "6w+(1,1) bound wrong")
    # Confirm undefined local-mask denominator returns INDETERMINATE_UNDEFINED_DENOM, cc=None (NEVER 0.0!)
    z_vol = np.zeros((6, 6, 6), dtype=np.float64)
    c_vol = np.ones((6, 6, 6), dtype=np.float64)
    r_tiny = z_vol.copy(); r_tiny[0, 0, 0] = 1.0
    check(core.compute_masked_local_cc(c_vol, c_vol, z_vol)["status"] == "INDETERMINATE_UNDEFINED_DENOM", "Zero mask source not indeterminate")
    check(core.compute_masked_local_cc(c_vol, c_vol, r_tiny)["status"] == "INDETERMINATE_UNDEFINED_DENOM", "Tiny mask (<8 vox) not indeterminate")
    check(core.compute_masked_local_cc(c_vol, c_vol, c_vol)["status"] == "INDETERMINATE_UNDEFINED_DENOM", "Zero-std in mask not indeterminate")
    check(core.compute_masked_local_cc(c_vol, c_vol, c_vol)["cc"] is None, "Undefined denom returned non-None!")
    print("[STAGE2-V3 TEST 3 PASS] All illegal/one-sided-linked guards + tech_failure 6w+(1,?) bound + undefined local-mask denom + EMPTY_ESTIMAND passed!", flush=True)

    # TEST 4: Derangement Stress (`N=11, 12, 13, 54`) + Duplicate ID Rejection
    expect_raises(
        lambda: core.plan_cross_family_mismap_derangement([
            {"target_id": "T000", "family_id": "F1", "emdb_id": "EMD-1", "total_tokens": 500},
            {"target_id": "T000", "family_id": "F2", "emdb_id": "EMD-2", "total_tokens": 500},
        ]),
        "ERR_DUPLICATE_TARGET_ID",
    )
    for n_eq in (11, 12, 13, 54):
        d_res = core.plan_cross_family_mismap_derangement([{"target_id": f"T{i:02d}", "family_id": f"F{i:02d}", "emdb_id": f"EMD-{i:04d}", "total_tokens": 600} for i in range(n_eq)])
        check(d_res["status"] == "OK" and d_res["assignment"]["T00"] == "T01" and d_res["assignment"]["T01"] == "T00", f"N={n_eq} derangement bad")
    print("[STAGE2-V3 TEST 4 PASS] Duplicate-ID rejected & exact derangement passed for N=[11, 12, 13, 54]!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_stage2_fullchain_os_iso_v3",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "t_hat_step_125": round(t_hat_125, 6),
        "fp32_fallback_624B_exact": True,
        "fp32_a3_recovery_rmsd_A": round(a3_rmsd, 4),
        "os_isolation_exec_mode": exec_mode,
        "os_isolation_worker_uid": parsed_out["A"]["uid"],
        "os_isolation_worker_gid": parsed_out["A"]["gid"],
        "os_isolation_vault_meta": vault_meta,
        "os_isolation_dual_bundle_raw_bytes_equal": True,
        "os_isolation_worker_output_sha256": raw_out_sha["A"],
        "all_5_arms_real_postgen_eval_reg_u_work_ccs": u_eval_ccs,
        "all_5_arms_real_postgen_eval_reg_u_local_rna_ccs": u_local_rna_ccs,
        "tech_failure_grid_and_exc_forced_indeterminate_verified": True,
        "one_sided_unknown_linked_flag_rejected": True,
        "undefined_local_rna_denom_indeterminate_verified": True,
        "polynomial_derangement_all_equal_N_11_12_13_54_passed": True,
        "coverage_disclosure": parsed_out["A"]["coverage_disclosure"],
        "ALL_CARD7_STAGE2_FULLCHAIN_OS_ISO_V3_PASS": True,
    }
    rec_p = out_dir / "card7_stage2_fullchain_os_iso_v3.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 4 STAGE II v3 FULL-CHAIN + 5-ARM EVAL-REG + OS-ISOLATION TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
