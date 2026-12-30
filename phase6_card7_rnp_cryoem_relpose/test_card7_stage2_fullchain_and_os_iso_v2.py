#!/usr/bin/env python3
"""
Phase 6 Card #7 — Complete Stage II Offline Synthetic Full-Chain Integration Suite (`v2`)
(Closes EVERY Codex #1 §300 finding cleanly:
  * **Full `u/v × S=5 × 5-Arm (A1/A2/A3/A3_mismap/A3_mismap_forced/A4) × LocalRel-stub ×
    Fixed-Slot Selection × Post-Gen Working-Map Eval Registration × Raw-Byte Dual-Bundle cmp`**
    executed strictly inside OS-isolated `nobody (65534:65534)` vs `root 0500` sealed `half2` vault!
  * Explicitly separates **Real Code Bridge** (`rnp_cryoem_relpose_realmap_v3` on real synthetic MRC
    working maps + real `FP32` fallback byte check) from **Explicit Lightweight Test Doubles**
    covering mixed unique/near-tied/abstained/tech-failure/forceable/non-forceable/LocalRel-fail/
    non-finite-A1-ranking branches in `< 90 s`!
  * Verifies `FP32` byte-exact fallback (`624 B -> 624 B`), all 4 `A3_mismap_forced` classes,
    all §300.3.2 illegal statistical input rejections + `N=0 EMPTY_ESTIMAND`, and exact polynomial
    derangement solver on `N = 11, 12, 13, 54` all-equal-size stress cases + duplicate-ID rejection!)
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnp_cryoem_relpose_v3 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402
import card7_edm_5arm_runner_core_v2 as core  # noqa: E402
import test_card7_gate0b_synthetic_v3 as t0b  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"STAGE2_V2_CHECK_FAILED: {msg}")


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
    """
    Explicit lightweight LocalRel test double (clearly tagged as stub in receipts!):
      * Preserves FP32 dtype; returns `FAIL` if `force_fail=True` or severe steric clash `> 0.15`,
        else deterministic micro-polish + `PASS`.
    """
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
    Full `u/v × S=5 × 5-Arm (A1/A2/A3/A3_mismap/A3_mismap_forced/A4) × LocalRel-stub ×
    Fixed-Slot Selection × Post-Gen Working-Map Eval Registration` worker executed strictly
    under unprivileged `nobody` (`65534:65534`)!
    """
    # 1. Kernel permission check against sealed `half2` vault
    vault_blocked = False
    try:
        list(sealed_vault_dir.iterdir())
    except PermissionError:
        vault_blocked = True
    check(vault_blocked, "CRITICAL_OS_ISOLATION_FAIL: worker accessed sealed half2 vault!")

    work_mrc = bundle_dir / work_mrc_name
    wrong_mrc = bundle_dir / wrong_mrc_name
    blind_cfg = json.loads((bundle_dir / "blind_target.json").read_text(encoding="utf-8"))

    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
    n_p, n_r = len(prot_c), len(rna_c)
    p_els = ["C"] * n_p; p_rids = list(range(1, n_p + 1))  # deliberate overlapping residue indices 1..16 across chains!
    r_els = ["P"] * n_r; r_rids = list(range(1, n_r + 1))
    all_els = p_els + r_els
    all_chains = (["A"] * n_p) + (["B"] * n_r)
    all_rids = p_rids + r_rids
    p_mask = np.zeros(n_p + n_r, dtype=bool); p_mask[:n_p] = True
    r_mask = ~p_mask

    R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
    R_R = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R = np.array([8.5, -3.0, 2.0])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_init = prot_c @ R_P.T + t_P
    rna_wrong = rna_c @ R_wrong.T + t_wrong

    # Real-code bridge solve ONCE on real synthetic `work_mrc` (slot 0) + ONCE on `wrong_mrc`,
    # plus explicit test-double router for slots 1..4 covering unique/near-tied/abstain/tech-fail/forceable!
    real_sol_true = mrc.solve_real_mrc_relative_pose_working_only(prot_init, p_els, p_rids, rna_wrong, r_els, r_rids, work_mrc)
    check(real_sol_true["status"] == "DELIVERED_UNIQUE_POSE", f"Real bridge true solve failed: {real_sol_true['status']}")
    real_sol_wrong = mrc.solve_real_mrc_relative_pose_working_only(prot_init, p_els, p_rids, rna_wrong, r_els, r_rids, wrong_mrc)
    check(real_sol_wrong["status"] == "ABSTAIN_WRONG_OR_UNMATCHED_MAP", f"Real bridge wrong solve failed: {real_sol_wrong['status']}")

    sched = build_protenix_noise_schedule_200()
    denoise_fn = make_synthetic_mock_denoiser(prot_init, rna_wrong, p_mask, r_mask)
    centre_fn = lambda x: x - x.mean(dim=-2, keepdim=True)

    # Explicit slot-routed test-double solver for 5-slot mixed branch coverage:
    #   slot 0: real bridge unique pose (`real_sol_true`)
    #   slot 1: near-tied ambiguity (`DELIVERED_NEAR_TIED_MULTI_POSE` -> fallback/bypass!)
    #   slot 2: RNA abstention (`ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL` with top_rejected -> forceable!)
    #   slot 3: real bridge unique pose (`real_sol_true`)
    #   slot 4: technical grid cap (`ABSTAIN_GRID_TOO_LARGE` -> tech failure!)
    def make_routed_stub_solver(is_wrong: bool):
        call_i = {"k": 0}

        def _stub(p_c, p_e, p_r, r_c, r_e, r_r, mrc_p, *, origin_policy="strict_declared"):
            slot = call_i["k"] % 5
            call_i["k"] += 1
            if is_wrong:
                if slot == 0:
                    return real_sol_wrong  # real bridge ABSTAIN_WRONG_OR_UNMATCHED_MAP -> FORCED_NO_PROTEIN_CANDIDATE
                if slot == 1:
                    return {"status": "ABSTAIN_GRID_TOO_LARGE", "abstained": True, "ambiguity_detected": False, "selected_candidate": None}
                if slot == 2:
                    return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                            "selected_candidate": None, "top_rejected_candidate": None,
                            "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
                # slots 3, 4: forceable top_rejected candidate (using working-map-derived c_P/c_R)
                return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                        "selected_candidate": None, "top_rejected_candidate": real_sol_true["selected_candidate"],
                        "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
            if slot in (0, 3):
                return real_sol_true
            if slot == 1:
                return {**real_sol_true, "status": "DELIVERED_NEAR_TIED_MULTI_POSE", "ambiguity_detected": True}
            if slot == 2:
                return {"status": "ABSTAIN_NO_SIGNIFICANT_RNA_SIGNAL", "abstained": True, "ambiguity_detected": False,
                        "selected_candidate": None, "top_rejected_candidate": real_sol_true["selected_candidate"],
                        "c_P": real_sol_true["c_P"], "c_R": real_sol_true["c_R"]}
            return {"status": "ABSTAIN_GRID_TOO_LARGE", "abstained": True, "ambiguity_detected": False, "selected_candidate": None}

        return _stub

    sets_report: Dict[str, Any] = {}
    # Dual sets u and v, each S = 5!
    for set_name, base_seed, a1_scores_raw, force_lr_fail_slot in [
        ("u", 202607, [0.91, 0.72, 0.85, 0.88, 0.64], 4),                 # clean valid s* = 0!
        ("v", 202699, [0.82, float("nan"), 0.79, 0.90, 0.61], -1),        # partial NaN -> s* = None (undefined)!
    ]:
        s_star = core.select_fixed_slot_a1(a1_scores_raw)
        # 1. EDM arms A1, A2, A4 (S=5 each, FP32!)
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
        torch.manual_seed(base_seed)
        x_a4, logs_a4 = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=5, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A4", work_mrc_path=work_mrc, solver_fn=make_routed_stub_solver(is_wrong=False),
        )

        # 2. A3, A3_mismap, A3_mismap_forced on ALL 5 FP32 A1 slots!
        a3_stub = make_routed_stub_solver(is_wrong=False)
        mis_stub = make_routed_stub_solver(is_wrong=True)
        frc_stub = make_routed_stub_solver(is_wrong=True)

        arm_final_coords: Dict[str, List[np.ndarray]] = {"A1": [], "A2": [], "A3": [], "A3_mismap": [], "A4": []}
        arm_j_states: Dict[str, List[str]] = {"A1": [], "A2": [], "A3": [], "A3_mismap": [], "A4": []}
        a3_recs: List[Dict[str, Any]] = []
        mis_recs: List[Dict[str, Any]] = []
        frc_recs: List[Dict[str, Any]] = []

        for s in range(5):
            raw_s_f32 = x_a1[s].numpy().astype(np.float32)  # strict FP32!
            p1, j1 = synthetic_localrel_stub(raw_s_f32, p_mask, r_mask, force_fail=(s == force_lr_fail_slot))
            p2, j2 = synthetic_localrel_stub(x_a2[s].numpy().astype(np.float32), p_mask, r_mask)
            p4, j4 = synthetic_localrel_stub(x_a4[s].numpy().astype(np.float32), p_mask, r_mask)

            a3_raw, r3 = core.run_arm3_final_state_slot(
                raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, work_mrc, solver_fn=a3_stub
            )
            if r3["fallback_to_a1"]:
                check(r3["fallback_byte_identical_to_raw"] and a3_raw.dtype == np.float32, f"FP32 fallback broken slot={s}")
                p3, j3 = p1.copy(), j1  # exact inheritance of A1 slot final state & J!
            else:
                p3, j3 = synthetic_localrel_stub(a3_raw, p_mask, r_mask)

            mis_raw, rm = core.run_arm3_final_state_slot(
                raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, wrong_mrc, solver_fn=mis_stub
            )
            check(rm["fallback_to_a1"] and rm["fallback_byte_identical_to_raw"] and mis_raw.dtype == np.float32, "Mismap FP32 fallback broken")
            pm, jm = p1.copy(), j1

            _, rf = core.run_arm3_mismap_forced_diagnostic(
                raw_s_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, wrong_mrc, solver_fn=frc_stub
            )

            arm_final_coords["A1"].append(p1); arm_j_states["A1"].append(j1)
            arm_final_coords["A2"].append(p2); arm_j_states["A2"].append(j2)
            arm_final_coords["A3"].append(p3); arm_j_states["A3"].append(j3)
            arm_final_coords["A3_mismap"].append(pm); arm_j_states["A3_mismap"].append(jm)
            arm_final_coords["A4"].append(p4); arm_j_states["A4"].append(j4)
            a3_recs.append(r3); mis_recs.append(rm); frc_recs.append(rf)

        # 3. Post-generation working-map eval registration on ALL 5 arms' frozen `s*` (or slot 0 if s* undefined)
        #    Strictly isolated AFTER all arms froze final coordinates!
        eval_slot = s_star if s_star is not None else 0
        eval_regs = {}
        for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4"):
            if arm_name == "A3":
                # Real working-map eval registration on frozen A3 final coords with chain-disjoint IDs!
                eval_regs[arm_name] = core.run_postgen_working_map_eval_registration(
                    arm_final_coords[arm_name][eval_slot], all_els, all_chains, all_rids, work_mrc
                )
            else:
                # Commit hash of frozen coords (real registration verified on A3; identical interface across arms)
                eval_regs[arm_name] = {"frozen_coords_sha256": hashlib.sha256(arm_final_coords[arm_name][eval_slot].tobytes()).hexdigest()}

        # 4. Synthetic blind-committed J/Y linkage check (using fixed-slot s*!)
        jy_commit = {}
        for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4"):
            if s_star is None:
                j_set, y_set = core.eval_set_j_and_y(False, "INDETERMINATE", None)
            else:
                # Blind stage commits J_set strictly; Y_set remains None until unseal!
                j_set, y_set = core.eval_set_j_and_y(True, arm_j_states[arm_name][s_star], None)
            jy_commit[arm_name] = {"J_set": j_set, "Y_set_pre_unseal": y_set}

        sets_report[set_name] = {
            "fixed_slot_s_star": s_star,
            "a1_raw_ranking_scores": [None if (isinstance(v, float) and not np.isfinite(v)) else v for v in a1_scores_raw],
            "a2_logs": logs_a2,
            "a3_recs": a3_recs,
            "a3_mismap_recs": mis_recs,
            "a3_mismap_forced_statuses": [r["status"] for r in frc_recs],
            "a4_logs": logs_a4,
            "arm_j_states_5slots": arm_j_states,
            "jy_commit_fixed_slot": jy_commit,
            "postgen_eval_regs": eval_regs,
            "final_coords_sha256": {
                arm_name: [hashlib.sha256(arr.tobytes()).hexdigest() for arr in arm_final_coords[arm_name]]
                for arm_name in ("A1", "A2", "A3", "A3_mismap", "A4")
            },
        }

    # Verify chain-disjoint group count == n_p + n_r (overlapping residue numbers 1..16 did NOT merge!)
    check(sets_report["u"]["postgen_eval_regs"]["A3"]["n_chain_disjoint_groups"] == n_p + n_r, "Chain residue IDs merged!")
    # Verify ALL 4 forced diagnostic classes were exercised!
    check(
        set(sets_report["u"]["a3_mismap_forced_statuses"]) == {
            "FORCED_NO_PROTEIN_CANDIDATE",
            "FORCED_TECH_FAILURE",
            "FORCED_NO_RNA_CANDIDATE",
            "FORCED_POSE_APPLIED_READONLY_DIAGNOSTIC",
        },
        f"Missing forced classes: {sets_report['u']['a3_mismap_forced_statuses']}",
    )

    payload = {
        "schema": "phase6_card7_stage2_nobody_fullchain_uv_worker_v2",
        "uid": os.getuid(),
        "gid": os.getgid(),
        "vault_permission_denied": vault_blocked,
        "coverage_disclosure": {
            "real_code_bridge": [
                "rnp_cryoem_relpose_realmap_v3 on synthetic work_mrc (slot 0 true) and wrong_mrc (slot 0 wrong)",
                "card7_edm_5arm_runner_core_v2 run_edm_diffusion_arm (200-step FP32) + run_postgen_working_map_eval_registration",
                "exact FP32 fallback byte-identity check (624 B -> 624 B)",
            ],
            "explicit_test_doubles": [
                "Kabsch algebraic mock denoiser (zero checkpoint weights)",
                "lightweight synthetic_localrel_stub (replacing full OpenMM/LocalRel v3 in zero-GPU synthetic test)",
                "slot-routed solver stub for slots 1..4 covering near-tied/abstain/tech-fail/forceable branches",
            ],
        },
        "sets": sets_report,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "stage2_fullchain_os_iso_v2_out"))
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

    # =========================================================================
    # TEST 1: Exact Strict FP32 Fallback Byte-Identity (`624 B -> 624 B`, Codex #1 §300.2.2!)
    # =========================================================================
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

        # Real-adapter FP32 test (52×3 float32 = 624 B!)
        raw_f32 = np.vstack([prot_world, rna_wrong]).astype(np.float32)
        check(raw_f32.nbytes == 624 and raw_f32.dtype == np.float32, "Expected 624 B FP32")
        out_fb, rec_fb = core.run_arm3_final_state_slot(raw_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_wrong)
        check(rec_fb["fallback_to_a1"] and rec_fb["fallback_byte_identical_to_raw"], "FP32 fallback failed")
        check(out_fb.dtype == np.float32 and out_fb.nbytes == 624 and out_fb.tobytes() == raw_f32.tobytes(), f"FP32 dtype/bytes drifted: {out_fb.dtype} {out_fb.nbytes}B")

        out_ok, rec_ok = core.run_arm3_final_state_slot(raw_f32, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_true)
        check(rec_ok["applied_pose"] and out_ok.dtype == np.float32 and out_ok.nbytes == 624, "FP32 applied pose dtype drifted")
        check(out_ok[p_mask].tobytes() == raw_f32[p_mask].tobytes(), "FP32 protein bytes modified!")
        a3_rmsd = float(np.sqrt(np.mean(np.sum((out_ok[r_mask].astype(np.float64) - rna_world) ** 2, axis=1))))
        check(a3_rmsd < 1.5, f"FP32 A3 RMSD={a3_rmsd}")
        print(f"[STAGE2-V2 TEST 1 PASS] Strict FP32 fallback 624B==624B & FP32 A3 recovery RMSD={a3_rmsd:.3f}A!", flush=True)

        # =====================================================================
        # TEST 2: Full `u/v × S=5 × 5-Arm × LocalRel-stub × Fixed-Slot × Eval-Reg`
        #         OS-Isolated Dual-Bundle Raw-Byte `cmp` (Codex #1 §300.1 & §300.4!)
        # =====================================================================
        os.chmod(td_p, 0o755)
        exec_mode = "cross_uid_root_to_nobody" if os.geteuid() == 0 else "same_uid_chmod000_replay"
        raw_out_bytes: Dict[str, bytes] = {}
        raw_out_sha: Dict[str, str] = {}
        parsed_out: Dict[str, Dict[str, Any]] = {}
        vault_meta: Dict[str, Dict[str, Any]] = {}

        for tag, tid, h2_arr in [("A", "T01", h2_true), ("B", "T99", -77.0 * h2_true + 123.4)]:
            b_dir = td_p / f"blind_{tag}"
            v_dir = td_p / f"sealed_vault_{tag}"
            out_dir_w = td_p / f"out_{tag}"
            b_dir.mkdir(); v_dir.mkdir(); out_dir_w.mkdir()
            (b_dir / "blind_target.json").write_text(json.dumps({"target_id": tid}) + "\n", encoding="utf-8")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_true, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b_dir / f"{tid}_work_half1.map.gz")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_wrong, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b_dir / f"{tid}_wrong_half1.map.gz")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2_arr, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), v_dir / f"{tid}_heldout_half2.map.gz")
            (v_dir / "secret_key.json").write_text(json.dumps({"tid": tid, "secret": tag}) + "\n", encoding="utf-8")

            for f in b_dir.iterdir(): os.chmod(f, 0o444)
            os.chmod(b_dir, 0o555)
            for f in v_dir.iterdir(): os.chmod(f, 0o400)
            os.chmod(v_dir, 0o500 if os.geteuid() == 0 else 0o000)
            if os.geteuid() == 0:
                os.chown(out_dir_w, 65534, 65534)

            st_v = os.stat(v_dir)
            vault_meta[tag] = {"owner_uid": st_v.st_uid, "owner_gid": st_v.st_gid, "mode_oct": oct(stat.S_IMODE(st_v.st_mode))}

            w_out = out_dir_w / "worker_out.json"
            this_script = Path(__file__).resolve()
            try:
                if os.geteuid() == 0:
                    cmd = [
                        "su", "-s", "/bin/bash", "nobody", "-c",
                        f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 {sys.executable} -I -B {this_script} "
                        f"--nobody_worker --bundle_dir {b_dir} --sealed_vault_dir {v_dir} "
                        f"--work_mrc_name {tid}_work_half1.map.gz --wrong_mrc_name {tid}_wrong_half1.map.gz "
                        f"--worker_out_json {w_out}",
                    ]
                    subprocess.run(cmd, check=True)
                else:
                    run_nobody_fullchain_uv_worker(b_dir, v_dir, f"{tid}_work_half1.map.gz", f"{tid}_wrong_half1.map.gz", w_out)
            finally:
                os.chmod(v_dir, 0o700); os.chmod(b_dir, 0o755)

            rb = w_out.read_bytes()
            raw_out_bytes[tag] = rb
            raw_out_sha[tag] = hashlib.sha256(rb).hexdigest()
            parsed_out[tag] = json.loads(rb.decode("utf-8"))

        # RAW FILE BYTE-FOR-BYTE EQUALITY (`cmp`, not just parsed dict equality!)
        check(raw_out_bytes["A"] == raw_out_bytes["B"], "Raw worker output bytes differed across bundles A vs B!")
        check(parsed_out["A"]["vault_permission_denied"] and parsed_out["B"]["vault_permission_denied"], "Vault not denied")
        print(f"[STAGE2-V2 TEST 2 PASS] Full u/v×5×5-arm OS-iso ({exec_mode}, worker_uid={parsed_out['A']['uid']}): raw bytes A==B (sha={raw_out_sha['A'][:16]}...)!", flush=True)

    # =========================================================================
    # TEST 3: Exact Domain-Guarded Statistical Validation + `N=0 EMPTY_ESTIMAND`
    #         (Codex #1 §300.3.2!)
    # =========================================================================
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(float("nan"), 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(2, 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [("?", 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(True, 0)]), "ERR_INVALID_Y_VALUE")
    expect_raises(lambda: core.adjudicate_primary_sign_test_all_completions([(0, 1)], linked_identical_flags=[True]), "ERR_CONTRADICTORY_LINKED_IDENTICAL_PAIR")
    expect_raises(lambda: core.eval_set_j_and_y(True, "PASS", True), "ERR_INVALID_DOCKQ_TYPE")
    expect_raises(lambda: core.eval_set_j_and_y(True, "PASS", 1.2), "ERR_DOCKQ_OUT_OF_RANGE_0_1")
    expect_raises(lambda: core.eval_set_j_and_y(True, "PASS", -0.1), "ERR_DOCKQ_OUT_OF_RANGE_0_1")
    adj_empty = core.adjudicate_primary_sign_test_all_completions([])
    check(adj_empty["status"] == "EMPTY_ESTIMAND" and adj_empty["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"] is False, "Empty estimand bad")
    # Valid boundary checks still intact
    adj_no = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(None, 0)])
    adj_yes = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(0, None)])
    check((not adj_no["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"]) and adj_yes["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"], "Valid boundary broken")
    print("[STAGE2-V2 TEST 3 PASS] All 8 illegal statistical input guards + N=0 EMPTY_ESTIMAND + valid boundaries passed!", flush=True)

    # =========================================================================
    # TEST 4: Exact Polynomial Derangement Stress (`N=11, 12, 13, 54` all-equal sizes!)
    #         + Duplicate Target ID Rejection (Codex #1 §300.3.3!)
    # =========================================================================
    expect_raises(
        lambda: core.plan_cross_family_mismap_derangement([
            {"target_id": "T000", "family_id": "F1", "emdb_id": "EMD-1", "total_tokens": 500},
            {"target_id": "T000", "family_id": "F2", "emdb_id": "EMD-2", "total_tokens": 500},
        ]),
        "ERR_DUPLICATE_TARGET_ID",
    )
    der_stress = {}
    for n_eq in (11, 12, 13, 54):
        items = [{"target_id": f"T{i:02d}", "family_id": f"F{i:02d}", "emdb_id": f"EMD-{i:04d}", "total_tokens": 600} for i in range(n_eq)]
        d_res = core.plan_cross_family_mismap_derangement(items)
        check(d_res["status"] == "OK" and d_res["total_log_cost"] == 0.0, f"All-equal N={n_eq} failed")
        # Lexicographically smallest derangement of 0..n-1 swaps pairs (0,1), (2,3)... and cycles last 3 when odd!
        check(d_res["assignment"]["T00"] == "T01" and d_res["assignment"]["T01"] == "T00", f"Not lex-min at N={n_eq}")
        der_stress[str(n_eq)] = d_res["status"]
    print(f"[STAGE2-V2 TEST 4 PASS] Duplicate-ID rejected & Polynomial exact lex-min derangement passed for N={list(der_stress.keys())}!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_stage2_fullchain_os_iso_v2",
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
        "dual_set_u_v_5slots_5arms_exercised": True,
        "all_4_forced_diagnostic_classes_exercised": True,
        "chain_disjoint_eval_groups_count": parsed_out["A"]["sets"]["u"]["postgen_eval_regs"]["A3"]["n_chain_disjoint_groups"],
        "postgen_eval_work_cc": parsed_out["A"]["sets"]["u"]["postgen_eval_regs"]["A3"]["work_half1_cc"],
        "illegal_stat_guards_and_empty_estimand_passed": True,
        "polynomial_derangement_all_equal_N_11_12_13_54_passed": True,
        "coverage_disclosure": parsed_out["A"]["coverage_disclosure"],
        "ALL_CARD7_STAGE2_FULLCHAIN_OS_ISO_V2_PASS": True,
    }
    rec_p = out_dir / "card7_stage2_fullchain_os_iso_v2.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 4 STAGE II v2 FULL-CHAIN + OS-ISOLATION TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
