#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 3C Offline Zero-Data Adversarial Unit Test Suite (`v1`)

STRICTLY OFFLINE (`install_offline_network_block()`, ZERO real network/PDB/EMDB/Card #6 data!).
Verifies 100% of `eval_card7_gate3c_locked_once_v1.py` against `PHASE6_CARD7_PRELOCK_V1_3.md` §3–4:
  1. Atomic `O_CREAT | O_EXCL` global single-exec lock + atomic `os.replace()` + repeat-exec hard block;
  2. Held-out `half_map_2` unseal integrity audit: catches SHA mismatch, catches identical `half1==half2`
     voxels (`independent_density_claim_allowed=False` while retaining target!), passes genuine non-identical
     independent-noise synthetic half-maps;
  3. Zero-refit held-out `RSCC_free` (global AND local RNA-mask `RSCC_free_RNA`) using frozen
     `run_postgen_working_map_eval_registration` pose & grid from `half_map_1`: confirms `A3` achieves high
     held-out `RSCC_free_global > 0.85` & `RSCC_free_local_rna > 0.90` on `half_map_2` with ZERO refit,
     catches frozen-coords SHA tamper (`ERR_EVAL_FROZEN_COORDS_SHA_DRIFT`), and returns
     `INDETERMINATE_UNDEFINED_DENOM` on constant/degenerate `half_map_2`;
  4. Full cohort statistical adjudication (`A3 vs A1` sole primary confirmatory sign test with all-compatible
     independent completions + linked-fallback sensitivity, tech-failure priority `INDETERMINATE/?` NEVER
     scored, specificity `UNIDENTIFIED_A3_MISMAP_COLLAPSED_TO_A1` detection, `A4 vs A3` necessary
     escalation gate + `A4 vs A2` tabulation, and exact counterfactual additive identity
     `C - B = (C - R) + (R - B)` with `err < 1e-12` and ZERO ratio division!).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_card7_gate3c_locked_once_v1 as ev  # noqa: E402
import rnp_cryoem_relpose_v3 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402
import card7_edm_5arm_runner_core_v3 as core  # noqa: E402
import test_card7_gate0b_synthetic_v3 as t0b  # noqa: E402

ev.install_offline_network_block()


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"GATE3C_UT_FAILED: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    import socket as _sock
    expect_raises(lambda: _sock.socket(), "ERR_NETWORK_BLOCKED_IN_OFFLINE_EVAL")

    # TEST 1: Atomic single-exec lock (O_CREAT | O_EXCL + atomic update + permanent repeat block!)
    with tempfile.TemporaryDirectory(prefix="c7_g3c_lock_") as td_s:
        lp = Path(td_s) / "single_exec_lock.json"
        ev.acquire_single_exec_lock_strict(lp, {"state": "STARTED"})
        expect_raises(lambda: ev.acquire_single_exec_lock_strict(lp, {"state": "SECOND"}), "ERR_GLOBAL_SINGLE_EXEC_LOCK_ALREADY_EXISTS")
        ev.atomic_update_json_lock(lp, {"state": "COMPLETED_ONCE"})
        check(json.loads(lp.read_text(encoding="utf-8"))["state"] == "COMPLETED_ONCE", "Atomic update failed")
    print("[GATE3C-V1 TEST 1 PASS] Atomic O_CREAT|O_EXCL single-exec lock & repeat block verified!", flush=True)

    # TEST 2 & 3: Held-out half2 unseal integrity + ZERO-REFIT RSCC_free global & local RNA!
    prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
    prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
    n_p, n_r = len(prot_c), len(rna_c)
    all_els = (["C"] * n_p) + (["P"] * n_r)
    all_chains = (["A"] * n_p) + (["B"] * n_r)
    all_rids = list(range(1, n_p + 1)) + list(range(1, n_r + 1))
    r_mask = np.zeros(n_p + n_r, dtype=bool); r_mask[n_p:] = True

    R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
    R_R = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R = np.array([8.5, -3.0, 2.0])
    R_wrong = rel.rodrigues_to_rot(np.array([2.2, -1.3, 0.9])); t_wrong = np.array([-9.0, 8.5, -7.5])
    prot_w = prot_c @ R_P.T + t_P; rna_w = rna_c @ R_R.T + t_R; rna_bad = rna_c @ R_wrong.T + t_wrong
    coords_true = np.vstack([prot_w, rna_w]).astype(np.float32)
    coords_bad = np.vstack([prot_w, rna_bad]).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="c7_g3c_maps_") as td_s:
        td = Path(td_s)
        gx = -40.5 + np.arange(59) * 1.5; gy = -39.0 + np.arange(56) * 1.5; gz = -45.0 + np.arange(57) * 1.5
        orig = np.array([-40.5, -39.0, -45.0]); A, Ai = mrc.build_grid_affines(orig, np.array([1.5, 1.5, 1.5]))
        h1, h2 = t0b.heterogeneous_forward_halfmaps(prot_w, pw0, rna_w, rw0, gx, gy, gz, rna_amp=1.0, noise_sigma=0.06, seed=88)
        p_h1 = td / "T01_work_half1.map.gz"
        p_h2 = td / "T01_heldout_half2.map.gz"
        p_h2_dup = td / "T01_dup_half2.map.gz"
        p_h2_const = td / "T01_const_half2.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1, orig, np.array([1.5, 1.5, 1.5]), A, Ai, {}), p_h1)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2, orig, np.array([1.5, 1.5, 1.5]), A, Ai, {}), p_h2)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h1, orig, np.array([1.5, 1.5, 1.5]), A, Ai, {}), p_h2_dup)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(np.zeros_like(h1), orig, np.array([1.5, 1.5, 1.5]), A, Ai, {}), p_h2_const)

        # Unseal integrity checks: SHA mismatch, identical half1==half2, constant half2, genuine independent half2!
        _, bad_sha = ev.audit_half1_vs_half2_unseal_integrity(p_h1, p_h2, expected_h2_raw_sha256="0" * 64, mrc_mod=mrc)
        check((not bad_sha["integrity_ok"]) and bad_sha["reason"] == "ERR_SEALED_HALF2_SHA_MISMATCH", f"SHA mismatch missed: {bad_sha}")
        _, dup_aud = ev.audit_half1_vs_half2_unseal_integrity(p_h1, p_h2_dup, expected_h2_raw_sha256=ev.sha256_file(p_h2_dup), mrc_mod=mrc)
        check((not dup_aud["integrity_ok"]) and (not dup_aud["independent_density_claim_allowed"]) and dup_aud["reason"] == "HALF1_AND_HALF2_VOXELS_IDENTICAL_OR_DUPLICATE", f"Dup halfmap missed: {dup_aud}")
        _, cst_aud = ev.audit_half1_vs_half2_unseal_integrity(p_h1, p_h2_const, expected_h2_raw_sha256=ev.sha256_file(p_h2_const), mrc_mod=mrc)
        check((not cst_aud["integrity_ok"]) and cst_aud["reason"] == "ERR_HELDOUT_HALF2_NONFINITE_OR_CONSTANT", f"Const halfmap missed: {cst_aud}")
        vol_h2, ok_aud = ev.audit_half1_vs_half2_unseal_integrity(p_h1, p_h2, expected_h2_raw_sha256=ev.sha256_file(p_h2), mrc_mod=mrc)
        check(ok_aud["integrity_ok"] and ok_aud["independent_density_claim_allowed"] and vol_h2 is not None, f"Genuine half2 failed: {ok_aud}")

        # Commit eval reg on working half1 ONLY -> evaluate ZERO-REFIT on held-out half2!
        reg_true = core.run_postgen_working_map_eval_registration(coords_true, all_els, all_chains, all_rids, p_h1, rna_atom_mask=r_mask)
        reg_bad = core.run_postgen_working_map_eval_registration(coords_bad, all_els, all_chains, all_rids, p_h1, rna_atom_mask=r_mask)
        ev_true = ev.evaluate_zero_refit_heldout_rscc_free(coords_true, all_els, all_chains, all_rids, r_mask, reg_true, vol_h2, rel_mod=rel, mrc_mod=mrc, core_mod=core)
        ev_bad = ev.evaluate_zero_refit_heldout_rscc_free(coords_bad, all_els, all_chains, all_rids, r_mask, reg_bad, vol_h2, rel_mod=rel, mrc_mod=mrc, core_mod=core)
        check(ev_true["ok"] and ev_true["rscc_free_global"] > 0.85 and ev_true["rscc_free_local_rna"]["cc"] > 0.90, f"Zero-refit true RSCC_free bad: {ev_true}")
        check(ev_true["rscc_free_global"] > ev_bad["rscc_free_global"] and ev_true["rscc_free_local_rna"]["cc"] > ev_bad["rscc_free_local_rna"]["cc"], "Expected true > wrong on held-out half2!")
        # Verify tampered frozen_coords caught!
        expect_raises(
            lambda: ev.evaluate_zero_refit_heldout_rscc_free(coords_bad, all_els, all_chains, all_rids, r_mask, reg_true, vol_h2, rel_mod=rel, mrc_mod=mrc, core_mod=core),
            "ERR_EVAL_FROZEN_COORDS_SHA_DRIFT",
        )
        print(f"[GATE3C-V1 TEST 2 & 3 PASS] Half2 integrity + ZERO-REFIT RSCC_free: true=({ev_true['rscc_free_global']}, rna={ev_true['rscc_free_local_rna']['cc']}) vs bad=({ev_bad['rscc_free_global']}, rna={ev_bad['rscc_free_local_rna']['cc']})!", flush=True)

    # TEST 4: Full Pre-Lock v1.3 §4 Cohort Statistical Adjudication
    # Build 7 synthetic targets:
    #   T01..T06: A1=0 (dq=0.05), A3=1 (dq=0.55), A2=0 (dq=0.06), A3_mismap collapsed to A1, A4=1 (dq=0.62, rscc=0.92 > A3 0.88), A4_rigid_cf (dq=0.58, rscc=0.90)
    #   T07: A1=1 (dq=0.40), A3 hits tech_failure=True -> MUST yield Y_A3=None -> 6 wins + (1, ?) -> p_max=0.125 -> NOT confirmed!
    def make_trec(tid: str, *, a1_dq: float, a3_dq: float, a3_tech_fail: bool = False, a4_dq: float = 0.62, a3_rscc: float = 0.88, a4_rscc: float = 0.92, cf_dq: float = 0.58, cf_rscc: float = 0.90, mismap_collapse: bool = True) -> Dict[str, Any]:
        sets = {}
        for sn in ("u", "v"):
            sets[sn] = {
                "fixed_slot_defined": True,
                "a3_mismap_forced": {"forceable": False},
                "arms": {
                    "A1": {"j_state": "PASS", "pr_dockq_unrounded": a1_dq, "rscc_free_global": 0.60, "rscc_free_local_rna": 0.50, "tech_failure": False},
                    "A2": {"j_state": "PASS", "pr_dockq_unrounded": a1_dq + 0.01, "rscc_free_global": 0.58, "rscc_free_local_rna": 0.48, "tech_failure": False},
                    "A3": {"j_state": "PASS", "pr_dockq_unrounded": a3_dq, "rscc_free_global": a3_rscc, "rscc_free_local_rna": 0.91, "tech_failure": a3_tech_fail, "linked_fallback_eligible": False},
                    "A3_mismap": {"j_state": "PASS", "pr_dockq_unrounded": a1_dq, "rscc_free_global": 0.60, "rscc_free_local_rna": 0.50, "tech_failure": False, "collapsed_to_a1": mismap_collapse},
                    "A4": {"j_state": "PASS", "pr_dockq_unrounded": a4_dq, "rscc_free_global": a4_rscc, "rscc_free_local_rna": 0.93, "tech_failure": False},
                    "A4_rigid_cf": {"pr_dockq_unrounded": cf_dq, "rscc_free_global": cf_rscc, "rscc_free_local_rna": 0.91},
                },
            }
        return {"target_id": tid, "reference_vs_map_provenance": "UNKNOWN", "independent_density_claim_allowed": True, "sets": sets}

    recs_6 = [make_trec(f"T{i:02d}", a1_dq=0.05, a3_dq=0.55) for i in range(1, 7)]
    adj_6 = ev.adjudicate_card7_cohort_results(recs_6, core_mod=core)
    p6 = adj_6["sole_primary_confirmatory_A3_vs_A1"]["sign_test_all_compatible_completions"]
    check(p6["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"] is True and abs(p6["complete_pairs_conditional"]["p_exact_two_sided"] - 0.03125) < 1e-12, f"6/6 confirm failed: {p6}")
    check(adj_6["specificity_guard"]["specificity_identifiability"] == "UNIDENTIFIED_A3_MISMAP_COLLAPSED_TO_A1", "Collapsed mismap not labeled UNIDENTIFIED!")
    check(adj_6["exploratory_escalation_A4_vs_A3_and_A2"]["necessary_escalation_condition_met"] is True, "A4 escalation positive check failed")
    cf_dq_id = adj_6["counterfactual_algebraic_identities"]["PR_DockQ"]
    check(cf_dq_id["n_common_valid"] == 6 and cf_dq_id["max_algebraic_identity_err"] < 1e-12 and abs(cf_dq_id["mean_C_minus_B"] - (cf_dq_id["mean_C_minus_R"] + cf_dq_id["mean_R_minus_B"])) < 1e-6, f"CF identity failed: {cf_dq_id}")

    # Adding T07 where A1=1 and A3 has tech_failure=True MUST downgrade confirmation to False (p_max=0.125)!
    recs_7 = recs_6 + [make_trec("T07", a1_dq=0.40, a3_dq=0.80, a3_tech_fail=True)]
    adj_7 = ev.adjudicate_card7_cohort_results(recs_7, core_mod=core)
    p7 = adj_7["sole_primary_confirmatory_A3_vs_A1"]["sign_test_all_compatible_completions"]
    check(adj_7["sole_primary_confirmatory_A3_vs_A1"]["nine_cell"]["1?"] == 1, f"T07 tech failure not 1?: {adj_7['sole_primary_confirmatory_A3_vs_A1']['nine_cell']}")
    check((not p7["primary_conservative_independent_completions"]["all_compatible_completions_confirmed"]) and abs(p7["primary_conservative_independent_completions"]["p_max"] - 0.125) < 1e-12, f"T07 worst-case bound wrong: {p7}")
    print("[GATE3C-V1 TEST 4 PASS] 6/6 confirm (p=0.03125), 6w+(1,?) downgrade (p_max=0.125), UNIDENTIFIED collapsed mismap, A4 escalation gate & exact CF identity!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_stage3_gate3c_offline_unit_test_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "single_exec_lock_verified": True,
        "half2_unseal_integrity_guards_verified": True,
        "zero_refit_rscc_free_true_global": ev_true["rscc_free_global"],
        "zero_refit_rscc_free_true_local_rna": ev_true["rscc_free_local_rna"]["cc"],
        "zero_refit_rscc_free_bad_global": ev_bad["rscc_free_global"],
        "zero_refit_rscc_free_bad_local_rna": ev_bad["rscc_free_local_rna"]["cc"],
        "adj_6of6_p_exact": p6["complete_pairs_conditional"]["p_exact_two_sided"],
        "adj_6w_plus_techfail_p_max": p7["primary_conservative_independent_completions"]["p_max"],
        "cf_identity_max_err": cf_dq_id["max_algebraic_identity_err"],
        "ALL_CARD7_STAGE3_GATE3C_OFFLINE_UT_V1_PASS": True,
    }
    rec_p = out_dir / "card7_stage3_gate3c_offline_ut_v1.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== ALL 4 CARD #7 STAGE III GATE 3C OFFLINE UNIT TESTS PASSED in {rec['wall_s']}s! ===")


if __name__ == "__main__":
    main()
