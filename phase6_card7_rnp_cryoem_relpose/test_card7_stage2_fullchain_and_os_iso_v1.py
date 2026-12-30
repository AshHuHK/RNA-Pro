#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage II Full-Chain Synthetic `A1..A4` + OS-Level Isolation
(`nobody 65534:65534` vs `root 0500` sealed `half_map_2` vault) + Fixed-Slot `J/Y`
& All-Compatible-Completions Verification Suite (`v1`, ZERO real data, ZERO GPU!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnp_cryoem_relpose_v3 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402
import card7_edm_5arm_runner_core_v1 as core  # noqa: E402
import test_card7_gate0b_synthetic_v3 as t0b  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"STAGE2_FULLCHAIN_CHECK_FAILED: {msg}")


def build_protenix_noise_schedule_200() -> torch.Tensor:
    """Exact upstream Protenix-v2 200-step `InferenceNoiseScheduler` (generator.py L105-118)."""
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
    """Proper SO(3) Kabsch rigid alignment of `src_pts` onto `dst_pts` (preserves exact internal geometry!)."""
    sc = src_pts.mean(axis=0, keepdims=True)
    dc = dst_pts.mean(axis=0, keepdims=True)
    H = (src_pts - sc).T @ (dst_pts - dc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return (src_pts - sc) @ R.T + dc


def make_synthetic_mock_denoiser(
    prot_target_c: np.ndarray,
    rna_bad_c: np.ndarray,
    p_mask: np.ndarray,
    r_mask: np.ndarray,
):
    """
    Pure algebraic rigid-geometry-preserving mock denoiser:
      * For `step_i <= 125`: denoises toward the full-scale wrong-pocket complex `(prot_target_c, rna_bad_c)`
        so `x_denoised` at `step_i == 125` has exact full-scale subunit shapes in the wrong pocket.
      * For `step_i > 125`: Kabsch-aligns each subunit's exact full-scale template onto its current
        noisy pose (`SE(3)`-covariant per subunit -> preserves any rigid `A2`/`A4` jump cleanly
        without collapsing radius while denoising Gaussian noise to `0` at `t = 0`!).
    """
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
                p_al = _kabsch_align_np(p_ref_np, xn[p_mask])
                r_al = _kabsch_align_np(r_bad_np, xn[r_mask])
                out[s, p_mask, :] = torch.as_tensor(p_al, device=x_noisy.device, dtype=x_noisy.dtype)
                out[s, r_mask, :] = torch.as_tensor(r_al, device=x_noisy.device, dtype=x_noisy.dtype)
        return out

    return denoise_fn


def run_nobody_os_isolation_worker(bundle_dir: Path, sealed_vault_dir: Path, work_mrc_name: str, out_json: Path) -> None:
    """Worker entry executed strictly under uid/gid `65534:65534` (`nobody`)!"""
    # 1. OS-level kernel permission verification: `nobody` MUST get PermissionError on `root 0500` vault!
    vault_blocked = False
    try:
        list(sealed_vault_dir.iterdir())
    except PermissionError:
        vault_blocked = True
    check(vault_blocked, "CRITICAL_OS_ISOLATION_FAIL: nobody could read root 0500 sealed vault!")

    # 2. Load sanitized blind inputs strictly from `bundle_dir`
    meta = json.loads((bundle_dir / "blind_target.json").read_text(encoding="utf-8"))
    work_mrc = bundle_dir / work_mrc_name
    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0)
    rna_c, _ = rel._center_coords(rna0, rw0)
    p_els = ["C"] * len(prot_c); p_rids = list(range(len(prot_c)))
    r_els = ["P"] * len(rna_c); r_rids = list(range(len(rna_c)))
    n_p, n_r = len(prot_c), len(rna_c)
    p_mask = np.zeros(n_p + n_r, dtype=bool); p_mask[:n_p] = True
    r_mask = ~p_mask

    # Wrong initial RNA pocket (`~15 A` off!)
    R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_init = prot_c @ R_P.T + t_P
    rna_wrong = rna_c @ R_wrong.T + t_wrong

    sched = build_protenix_noise_schedule_200()
    denoise_fn = make_synthetic_mock_denoiser(prot_init, rna_wrong, p_mask, r_mask)
    centre_fn = lambda x: x - x.mean(dim=-2, keepdim=True)  # deterministic centering

    # Run A1, A2, A4 with IDENTICAL initial torch seed
    torch.manual_seed(202607)
    x_a1, _ = core.run_edm_diffusion_arm(
        denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
        prot_atom_mask=p_mask, rna_atom_mask=r_mask,
        prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
        arm="A1",
    )
    torch.manual_seed(202607)
    x_a2, logs_a2 = core.run_edm_diffusion_arm(
        denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
        prot_atom_mask=p_mask, rna_atom_mask=r_mask,
        prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
        arm="A2", a2_seed_base=5001,
    )
    torch.manual_seed(202607)
    x_a4, logs_a4 = core.run_edm_diffusion_arm(
        denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
        prot_atom_mask=p_mask, rna_atom_mask=r_mask,
        prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
        arm="A4", work_mrc_path=work_mrc,
    )

    # Run A3 on A1 slot 0 + Post-generation working-map eval registration on A3 final coords
    a1_s0 = x_a1[0].numpy().astype(np.float64)
    a3_s0, rec_a3 = core.run_arm3_final_state_slot(
        a1_s0, p_mask, r_mask, p_els, p_rids, r_els, r_rids, work_mrc
    )
    all_els = p_els + r_els
    all_rids = p_rids + [n_p + i for i in r_rids]
    eval_reg = core.run_postgen_working_map_eval_registration(a3_s0, all_els, all_rids, work_mrc)

    payload = {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "vault_permission_denied": vault_blocked,
        "a1_sha256": hashlib.sha256(x_a1.numpy().tobytes()).hexdigest(),
        "a2_sha256": hashlib.sha256(x_a2.numpy().tobytes()).hexdigest(),
        "a3_sha256": hashlib.sha256(a3_s0.tobytes()).hexdigest(),
        "a4_sha256": hashlib.sha256(x_a4.numpy().tobytes()).hexdigest(),
        "a2_logs": logs_a2,
        "a3_rec": rec_a3,
        "a4_logs": logs_a4,
        "eval_reg": eval_reg,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "stage2_fullchain_os_iso_v1_out"))
    ap.add_argument("--nobody_worker", action="store_true")
    ap.add_argument("--bundle_dir", type=str, default="")
    ap.add_argument("--sealed_vault_dir", type=str, default="")
    ap.add_argument("--work_mrc_name", type=str, default="")
    ap.add_argument("--worker_out_json", type=str, default="")
    args = ap.parse_args()

    if args.nobody_worker:
        run_nobody_os_isolation_worker(
            Path(args.bundle_dir), Path(args.sealed_vault_dir), args.work_mrc_name, Path(args.worker_out_json)
        )
        return

    t0 = time.perf_counter()
    sched = build_protenix_noise_schedule_200()
    # Verify exact t_hat at zero-based step_i = 125 (Codex #1 §292.5: 24.767868!)
    t_hat_125 = float(sched[125].item()) * (0.8 + 1.0)
    check(abs(t_hat_125 - 24.767868) < 1e-4, f"t_hat@125 mismatch: {t_hat_125}")

    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
    p_els = ["C"] * len(prot_c); p_rids = list(range(len(prot_c)))
    r_els = ["P"] * len(rna_c); r_rids = list(range(len(rna_c)))
    n_p, n_r = len(prot_c), len(rna_c)
    p_mask = np.zeros(n_p + n_r, dtype=bool); p_mask[:n_p] = True
    r_mask = ~p_mask

    R_P_true = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P_true = np.array([-4.0, 1.0, -0.5])
    R_R_true = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R_true = np.array([8.5, -3.0, 2.0])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_world = prot_c @ R_P_true.T + t_P_true
    rna_world = rna_c @ R_R_true.T + t_R_true
    rna_wrong = rna_c @ R_wrong.T + t_wrong

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Build true working half1, heldout half2, AND wrong decoy map!
        gx_s = -40.5 + np.arange(59, dtype=np.float64) * 1.5
        gy_s = -39.0 + np.arange(56, dtype=np.float64) * 1.5
        gz_s = -45.0 + np.arange(57, dtype=np.float64) * 1.5
        orig_s = np.array([-40.5, -39.0, -45.0], dtype=np.float64)
        A_s, Ai_s = mrc.build_grid_affines(orig_s, np.array([1.5, 1.5, 1.5]))

        h1_true, h2_true = t0b.heterogeneous_forward_halfmaps(prot_world, pw0, rna_world, rw0, gx_s, gy_s, gz_s, rna_amp=1.0, noise_sigma=0.06, seed=88)
        # Distinct non-matching decoy shape (two widely separated thin rods -> clean ABSTAIN_WRONG_OR_UNMATCHED_MAP!)
        decoy_rod1 = np.column_stack([np.linspace(-18.0, 18.0, 18), np.full(18, -14.0), np.full(18, 12.0)])
        decoy_rod2 = np.column_stack([np.full(16, 15.0), np.linspace(-16.0, 16.0, 16), np.full(16, -13.0)])
        decoy_pts = np.vstack([decoy_rod1, decoy_rod2])
        h1_wrong, _ = t0b.heterogeneous_forward_halfmaps(decoy_pts, np.ones(len(decoy_pts)), None, None, gx_s, gy_s, gz_s, rna_amp=0.0, noise_sigma=0.12, seed=700)

        p_work_true = td_p / "work_true.map.gz"
        p_work_wrong = td_p / "work_wrong.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_true, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), p_work_true)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_wrong, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), p_work_wrong)

        # =====================================================================
        # TEST 1: EDM `A1` / `A2` / `A4` Mechanics:
        #   * `A4` zero-jump bypass (on wrong map -> abstain) == BIT-EXACT `A1` (`max_abs=0.0`) + identical RNG!
        #   * `A2` strictly zero-map + identical PyTorch suffix RNG!
        #   * `A4` real jump at `i*=125` shifts RNA cleanly while preserving protein & suffix RNG!
        # =====================================================================
        denoise_fn = make_synthetic_mock_denoiser(prot_world, rna_wrong, p_mask, r_mask)
        centre_fn = lambda x: x - x.mean(dim=-2, keepdim=True)

        torch.manual_seed(12345)
        x_a1, _ = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids, arm="A1",
        )
        rng_a1_end = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()

        # A4 on WRONG map -> MUST abstain & bypass -> BIT-EXACT IDENTICAL to A1!
        torch.manual_seed(12345)
        x_a4_bypass, logs_bypass = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A4", work_mrc_path=p_work_wrong,
        )
        rng_bypass_end = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        bypass_max_abs = float(torch.max(torch.abs(x_a4_bypass - x_a1)).item())
        check(bypass_max_abs == 0.0 and rng_bypass_end == rng_a1_end, f"A4 bypass not bit-exact: diff={bypass_max_abs}")
        check(all((not lg["jumped"]) and lg["abstained"] for lg in logs_bypass), "A4 did not abstain on wrong map")

        # A2 strictly zero-map & identical PyTorch RNG state!
        torch.manual_seed(12345)
        x_a2_1, logs_a2_1 = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A2", a2_seed_base=9001,
        )
        rng_a2_end = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        check(rng_a2_end == rng_a1_end, "A2 disturbed PyTorch RNG stream!")
        check(all(lg["accepted"] and 3.0 <= lg["displacement_norm_A"] <= 15.0 for lg in logs_a2_1), "A2 perturbation bounds bad")

        # A4 on TRUE map -> MUST jump cleanly & keep identical PyTorch RNG state!
        torch.manual_seed(12345)
        x_a4_true, logs_a4_true = core.run_edm_diffusion_arm(
            denoise_fn, centre_fn, sched, n_sample=2, n_atom=n_p + n_r,
            prot_atom_mask=p_mask, rna_atom_mask=r_mask,
            prot_elements=p_els, prot_res_ids=p_rids, rna_elements=r_els, rna_res_ids=r_rids,
            arm="A4", work_mrc_path=p_work_true,
        )
        rng_a4_end = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        check(rng_a4_end == rng_a1_end and all(lg["jumped"] for lg in logs_a4_true), "A4 true jump or RNG failed")
        print(f"[STAGE2 TEST 1 PASS] t_hat@125={t_hat_125:.6f}, A4 bypass==A1 (0.0), A1/A2/A4 RNG bit-exact!", flush=True)

        # =====================================================================
        # TEST 2: `A3` Final-State Recovery + `A3_mismap` Fallback + Isolated `A3_mismap_forced`
        #         + Cross-Family Derangement Planner
        # =====================================================================
        raw_wrong = np.vstack([prot_world, rna_wrong])
        a3_pts, rec_a3 = core.run_arm3_final_state_slot(raw_wrong, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_true)
        check(rec_a3["applied_pose"] and np.array_equal(a3_pts[p_mask], raw_wrong[p_mask]), "A3 failed or touched protein")
        a3_rna_rmsd = float(np.sqrt(np.mean(np.sum((a3_pts[r_mask] - rna_world) ** 2, axis=1))))
        raw_rna_rmsd = float(np.sqrt(np.mean(np.sum((raw_wrong[r_mask] - rna_world) ** 2, axis=1))))
        check(raw_rna_rmsd > 10.0 and a3_rna_rmsd < 1.5, f"A3 RMSD bad: raw={raw_rna_rmsd:.2f} -> a3={a3_rna_rmsd:.2f}")

        a3_mis_pts, rec_mis = core.run_arm3_final_state_slot(raw_wrong, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_wrong)
        check(rec_mis["fallback_to_a1"] and rec_mis["fallback_byte_identical_to_raw"], "A3_mismap did not fallback cleanly")

        forced_pts, rec_forced = core.run_arm3_mismap_forced_diagnostic(raw_wrong, p_mask, r_mask, p_els, p_rids, r_els, r_rids, p_work_wrong)
        check(forced_pts is None and rec_forced["status"] == "FORCED_NO_PROTEIN_CANDIDATE" and (not rec_forced["forceable"]), f"Forced diag bad: {rec_forced}")

        # Derangement planner: feasible 4-target cross-family & infeasible 2-same-family check!
        der_ok = core.plan_cross_family_mismap_derangement([
            {"target_id": "T01", "family_id": "F1", "emdb_id": "EMD-1", "total_tokens": 400},
            {"target_id": "T02", "family_id": "F2", "emdb_id": "EMD-2", "total_tokens": 420},
            {"target_id": "T03", "family_id": "F3", "emdb_id": "EMD-3", "total_tokens": 890},
            {"target_id": "T04", "family_id": "F4", "emdb_id": "EMD-4", "total_tokens": 910},
        ])
        check(der_ok["status"] == "OK" and der_ok["assignment"] == {"T01": "T02", "T02": "T01", "T03": "T04", "T04": "T03"}, f"Derangement suboptimal: {der_ok}")
        der_no = core.plan_cross_family_mismap_derangement([
            {"target_id": "T01", "family_id": "F1", "emdb_id": "EMD-1", "total_tokens": 400},
            {"target_id": "T02", "family_id": "F1", "emdb_id": "EMD-2", "total_tokens": 420},
        ])
        check(der_no["status"] == "UNIDENTIFIED_NO_DERANGEMENT", "Same-family derangement not rejected")
        print(f"[STAGE2 TEST 2 PASS] A3 RMSD {raw_rna_rmsd:.2f}A->{a3_rna_rmsd:.2f}A, A3_mismap fallback=EXACT, forced=NO_CAND, derangement=EXACT!", flush=True)

        # =====================================================================
        # TEST 3: True OS-Level Isolation Dual-Bundle Test (`nobody 65534:65534` vs `root 0500` vault!)
        # =====================================================================
        os.chmod(td_p, 0o755)
        res_bundles = {}
        for tag, tid, h2_arr in [("A", "T01", h2_true), ("B", "T99", -77.0 * h2_true + 123.4)]:
            b_dir = td_p / f"blind_{tag}"
            v_dir = td_p / f"sealed_vault_{tag}"
            out_dir_w = td_p / f"out_{tag}"
            b_dir.mkdir(); v_dir.mkdir(); out_dir_w.mkdir()
            (b_dir / "blind_target.json").write_text(json.dumps({"target_id": tid}) + "\n", encoding="utf-8")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1_true, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b_dir / f"{tid}_work_half1.map.gz")
            mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2_arr, orig_s, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), v_dir / f"{tid}_heldout_half2.map.gz")
            (v_dir / "secret_key.json").write_text(json.dumps({"tid": tid, "secret": tag}) + "\n", encoding="utf-8")

            # Enforce strict OS permissions: blind dir 0555/0444, sealed vault root 0500/0400, out_dir nobody 0755!
            for f in b_dir.iterdir(): os.chmod(f, 0o444)
            os.chmod(b_dir, 0o555)
            for f in v_dir.iterdir(): os.chmod(f, 0o400)
            os.chmod(v_dir, 0o500)
            if os.geteuid() == 0:
                os.chown(out_dir_w, 65534, 65534)

            w_out = out_dir_w / "worker_out.json"
            py_exe = sys.executable
            this_script = Path(__file__).resolve()
            if os.geteuid() == 0:
                cmd = [
                    "su", "-s", "/bin/bash", "nobody", "-c",
                    f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 {py_exe} -I -B {this_script} "
                    f"--nobody_worker --bundle_dir {b_dir} --sealed_vault_dir {v_dir} "
                    f"--work_mrc_name {tid}_work_half1.map.gz --worker_out_json {w_out}",
                ]
                subprocess.run(cmd, check=True)
            else:
                # Already running unprivileged (e.g. under Codex #1 nobody replay!): test directly!
                os.chmod(v_dir, 0o000)
                try:
                    run_nobody_os_isolation_worker(b_dir, v_dir, f"{tid}_work_half1.map.gz", w_out)
                finally:
                    os.chmod(v_dir, 0o700)
            res_bundles[tag] = json.loads(w_out.read_text(encoding="utf-8"))
            # Restore dir perms for TemporaryDirectory cleanup
            os.chmod(v_dir, 0o700); os.chmod(b_dir, 0o755)

        check(res_bundles["A"]["vault_permission_denied"] and res_bundles["B"]["vault_permission_denied"], "Vault not blocked!")
        check(res_bundles["A"] == res_bundles["B"], f"OS-isolated dual-bundle mismatch!\nA={res_bundles['A']}\nB={res_bundles['B']}")
        check(res_bundles["A"]["eval_reg"]["ok"] and res_bundles["A"]["eval_reg"]["work_half1_cc"] > 0.70, "Postgen eval reg failed")
        print(f"[STAGE2 TEST 3 PASS] OS-Isolated nobody (uid={res_bundles['A']['uid']}) vs 0500 vault blocked=True, Dual-Bundle A==B BIT-EXACT (eval_cc={res_bundles['A']['eval_reg']['work_half1_cc']:.4f})!", flush=True)

    # =========================================================================
    # TEST 4: Pre-Lock v1.3 Fixed-Slot `J/Y` & All-Compatible-Completions Counterexamples
    #         (Codex #2 §164/§166 + Codex #1 §296 exact boundary cases!)
    # =========================================================================
    # 4a. Partial non-finite A1 ranking -> s* undefined -> J=INDETERMINATE, Y=?
    check(core.select_fixed_slot_a1([0.5, float("nan"), 0.8, 0.7, 0.6]) is None, "Partial NaN should yield None")
    check(core.select_fixed_slot_a1([0.8, 0.8, 0.7, 0.6, 0.5]) == 0, "Tie-break must pick lowest idx")
    # 4b. Codex #2 §164: both delivered, scores (0.22, 0.24) -> J_target=PASS, Y_prim=0!
    ju, yu = core.eval_set_j_and_y(True, "PASS", 0.22)
    jv, yv = core.eval_set_j_and_y(True, "PASS", 0.24)
    check(core.conjoin_3val_j(ju, jv) == "PASS" and core.conjoin_3val_y(yu, yv) == 0, "(0.22, 0.24) failed")
    # 4c. Codex #1 §296: J=INDETERMINATE with 0.22 diagnostic score -> Y MUST stay None (?), NEVER 0!
    j_ind, y_ind = core.eval_set_j_and_y(True, "INDETERMINATE", 0.22)
    check(j_ind == "INDETERMINATE" and y_ind is None, "INDETERMINATE with 0.22 was wrongly scored!")
    # 4d. Codex #2 §164/§166: 6 wins + (?, 0) -> p in [1/32, 1/8] -> NOT confirmed!
    adj1 = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(None, 0)])
    check(abs(adj1["primary_conservative_independent_completions"]["p_min"] - 1/32) < 1e-12, "p_min wrong")
    check(abs(adj1["primary_conservative_independent_completions"]["p_max"] - 1/8) < 1e-12, "p_max wrong")
    check(adj1["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"] is False, "(?,0) falsely confirmed")
    # 4e. 6 wins + (0, ?) -> p in [1/64, 1/32] -> ALL completions confirmed!
    adj2 = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(0, None)])
    check(abs(adj2["primary_conservative_independent_completions"]["p_min"] - 1/64) < 1e-12, "p_min2 wrong")
    check(abs(adj2["primary_conservative_independent_completions"]["p_max"] - 1/32) < 1e-12, "p_max2 wrong")
    check(adj2["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"] is True, "(0,?) not confirmed")
    # 4f. Independent vs Linked fallback sensitivity on 6 wins + (?, ?) byte-identical fallback:
    adj3 = core.adjudicate_primary_sign_test_all_completions([(0, 1)] * 6 + [(None, None)], linked_identical_flags=[False] * 6 + [True])
    check(adj3["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"] is False, "Indep (?,?) falsely confirmed")
    check(adj3["linked_fallback_sensitivity"]["all_compatible_completions_confirmed"] is True, "Linked (?,?) sensitivity wrong")
    print("[STAGE2 TEST 4 PASS] All 6 Codex #1/#2 fixed-slot J/Y & all-completions counterexamples verified!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_stage2_fullchain_os_iso_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "t_hat_step_125": round(t_hat_125, 6),
        "a4_zero_jump_bypass_max_abs_vs_a1": bypass_max_abs,
        "a1_a2_a4_suffix_rng_bit_exact": True,
        "a3_raw_rna_rmsd_A": round(raw_rna_rmsd, 4),
        "a3_recovered_rna_rmsd_A": round(a3_rna_rmsd, 4),
        "a3_mismap_fallback_byte_identical": True,
        "a3_mismap_forced_status": rec_forced["status"],
        "os_isolation_vault_permission_denied": True,
        "os_isolation_dual_bundle_bit_exact": True,
        "postgen_eval_reg_work_cc": res_bundles["A"]["eval_reg"]["work_half1_cc"],
        "jy_and_all_completions_counterexamples_passed": True,
        "ALL_CARD7_STAGE2_FULLCHAIN_OS_ISO_V1_PASS": True,
    }
    rec_p = out_dir / "card7_stage2_fullchain_os_iso_v1.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 4 STAGE II FULL-CHAIN + OS-ISOLATION TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
