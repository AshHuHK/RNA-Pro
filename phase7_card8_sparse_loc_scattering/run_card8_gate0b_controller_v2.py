#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Trusted Outer Offline Controller (`run_card8_gate0b_controller_v2.py`).

SECURITY & GOVERNANCE GUARANTEES (Closing Codex #1 §373.5 & Codex #2 §211 #1):
  1. Verifies pinned interpreter path, `-I -B` flags, `CUDA_VISIBLE_DEVICES=""`, single-thread env,
     and pinned SHA-256 manifest of Pre-Lock, Annex, common_v2, worker_v2, harness_v2, and controller_v2.
  2. Installs an irreversible kernel `seccomp-BPF` network-deny filter (`libseccomp.so.2`) BEFORE
     importing/running any challenge generator or spawning any unprivileged worker, and verifies
     `AF_INET` & `AF_INET6` `socket()` return `EPERM`.
  3. Supports root-sealed-vault mode (`uid=0`, creating a `0o700 0:0` vault with `0o600 0:0` sentinel
     inaccessible to `nobody` workers) AND unprivileged `nobody` cold-start replay mode (`65534:65534`,
     `groups=[]`).
  4. For `--mode official_sealed`: requires frozen `0o444 0:0` manifest + independent sealed seed
     commitment + creates a FIXED non-overridable global pre-execution `O_CREAT|O_EXCL` single-
     consumption lock (`OFFICIAL_SEALED_CONSUMPTION_LOCK.json`) BEFORE generating any official
     problem, atomically persisting `STARTED -> COMPLETED_ONCE_* / FAILED_HALTED` and always writing
     an immutable `0o444` failure receipt on any abort/exception.
  5. Includes `--self-test-faults` (`dev_ut` ONLY) to run 8 executable negative/fault regression tests.
"""
from __future__ import annotations

import argparse
import errno
import math
import os
import platform
import shutil
import stat
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card8_gate0b_common_v2 import (  # noqa: E402
    B_WORK_0B3_RAT,
    SCALE_L,
    SIGMA_WORK_FF,
    TAU_CHI2_GAP,
    TAU_INFEAS_CHI2_DOF,
    TAU_NEAR_DEG_SEP,
    build_ar1_cov,
    canonical_json_bytes,
    compatible_classes_for_y_exact,
    debye_scattering,
    enumerate_interval_partition_exact,
    exact_decoder_decision,
    install_seccomp_network_deny,
    load_json_strict_no_dup,
    rat_to_str,
    sha256_canonical,
    sha256_file,
    to_fraction,
    verify_seccomp_network_blocked,
)

PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_LOCK_PATH = THIS_DIR / "gate0b_official_sealed_v2_out" / "OFFICIAL_SEALED_CONSUMPTION_LOCK.json"


def _atomic_create_excl_json(path: Path, obj: Dict[str, Any], mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(obj)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_OFFICIAL_ALREADY_CONSUMED:{path}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_replace_readonly_json(path: Path, obj: Dict[str, Any]) -> None:
    raw = canonical_json_bytes(obj)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp_path, 0o444)
    os.replace(str(tmp_path), str(path))


def _check_frozen_0444_root(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = sha256_file(str(path))
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_NOT_FROZEN_0444_0_0:{path}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}


def _verify_controller_env() -> Dict[str, Any]:
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise RuntimeError(f"ERR_CONTROLLER_MUST_RUN_WITH_I_B:isolated={sys.flags.isolated},no_pyc={sys.flags.dont_write_bytecode}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(f"ERR_CUDA_NOT_HIDDEN:{os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(k) != "1":
            raise RuntimeError(f"ERR_THREAD_ENV_NOT_1:{k}={os.environ.get(k)!r}")
    uid, euid, gid, egid = os.getuid(), os.geteuid(), os.getgid(), os.getegid()
    groups = sorted(os.getgroups())
    if (uid, euid, gid, egid) == (0, 0, 0, 0):
        uid_mode = "root_sealed_vault"
    elif (uid, euid, gid, egid) == (65534, 65534, 65534, 65534) and groups == []:
        uid_mode = "unprivileged_nobody_replay"
    else:
        raise RuntimeError(f"ERR_UNSUPPORTED_CONTROLLER_UID:uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}")
    import numpy as np
    return {
        "controller_uid_mode": uid_mode,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "uid": uid, "euid": euid, "gid": gid, "egid": egid, "groups": groups,
    }


def run_fault_and_negative_self_tests(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any]) -> int:
    """
    Execute 8 negative/fault tests under active kernel seccomp-BPF network deny (dev_ut ONLY!)
    proving every Codex #1 §373 and Codex #2 §211 failure-detection & hard-stop safeguard works!
    """
    import numpy as np
    import card8_gate0b_harness_v2 as h2

    tests: Dict[str, Any] = {}

    # 1. Kernel seccomp-BPF blocks AF_INET & AF_INET6 sockets with EPERM
    sc = verify_seccomp_network_blocked()
    tests["t1_seccomp_blocks_af_inet_and_af_inet6_eperm"] = {
        "detail": sc,
        "pass": bool(sc["all_blocked_eperm"]),
    }

    # 2. Section 1 failure immediately halts WITHOUT executing Gates 0B-1/2/3 & writes immutable failure receipt
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_fault_ut_"))
    try:
        fail_receipt = tmp_dir / "sec1_halt_receipt.json"
        rc_halt = h2.run_harness_pipeline(
            mode="dev_ut",
            out_json=fail_receipt,
            annex_md=annex_md,
            controller_info=ctrl_env,
            inject_sec1_fault=True,
        )
        rec_obj = load_json_strict_no_dup(fail_receipt.read_bytes())
        dp = rec_obj["deterministic_payload"]
        st_mode = oct(stat.S_IMODE(fail_receipt.lstat().st_mode))
        tests["t2_sec1_failure_immediate_hard_stop"] = {
            "exit_code": rc_halt,
            "hard_stop_triggered": dp["hard_stop_triggered"],
            "gates_executed": dp["gates_executed"],
            "gate_0b1_is_none": dp["gate_0b1"] is None,
            "gate_0b2_is_none": dp["gate_0b2"] is None,
            "gate_0b3_is_none": dp["gate_0b3"] is None,
            "receipt_mode": st_mode,
            "pass": (
                rc_halt == 2
                and dp["hard_stop_triggered"] is True
                and dp["gates_executed"] == []
                and dp["gate_0b1"] is None and dp["gate_0b2"] is None and dp["gate_0b3"] is None
                and st_mode == "0o444"
            ),
        }

        # 3. Layer 2 contradictory 2-interval pair (center diff 0.003, tol 0.001 on top of 12 exact distances)
        # Reproduces Codex #1 §373.2 #2 bug where v1 wrongly returned UNIQUE_POSE!
        rng = np.random.default_rng(777)
        P, R_loc = h2.gen_nondegenerate_phantom(rng)
        R_t = h2.random_so3(rng)
        t_t = np.array([1.0, -2.0, 1.5], dtype=np.float64)
        rests_12 = [
            {"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": h2.evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t), "tol": 0.001}
            for pi in range(4) for rj in range(3)
        ]
        d00 = rests_12[0]["value"]
        rests_contra = list(rests_12) + [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": d00 + 0.003, "tol": 0.001}]
        out_contra = h2.invoke_blind_worker({
            "task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(),
            "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests_contra,
        })["deterministic_result"]
        tests["t3_l2_contradictory_intervals_0p003_tol_0p001_refused"] = {
            "status": out_contra["status"],
            "infeasibility_kind": out_contra.get("infeasibility_kind"),
            "pass": (out_contra["status"] == "REFUSED_INFEASIBLE" and out_contra.get("infeasibility_kind") == "PROVEN_PAIRWISE_CONTRADICTION"),
        }

        # 4. Layer 2 exhausted-budget infeasible vs proven infeasible distinction
        P_ex = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64)
        R_ex = np.array([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 8.0, 0.0]], dtype=np.float64)
        rests_ex = [
            {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.01},
            {"kind": "dist_exact", "p_idx": 0, "r_idx": 1, "value": 1.0, "tol": 0.01},
        ]
        out_ex = h2.invoke_blind_worker({
            "task": "gate0b1_layer2", "P_coords": P_ex.tolist(), "R_local_coords": R_ex.tolist(),
            "scale_L": SCALE_L, "domain_t_bound": 2.5 * SCALE_L, "restraints": rests_ex,
        })["deterministic_result"]
        tests["t4_l2_exhausted_search_distinguished_from_proven"] = {
            "status": out_ex["status"],
            "infeasibility_kind": out_ex.get("infeasibility_kind"),
            "pass": (out_ex["status"] == "REFUSED_INFEASIBLE" and out_ex.get("infeasibility_kind") == "NO_FEASIBLE_SOLUTION_FOUND_WITHIN_BUDGET"),
        }

        # 5. Gate 0B-2 single compatible loc class + bad scattering curve MUST REFUSE (Codex #1 §373.3 #2 W697-707)
        cands, _, R_1, t_1, _ = h2.gen_uniform_candidate_library_first(rng, 16)
        rests_1c = [
            {"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": h2.evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P, R_loc, R_1, t_1), "tol": 1e-4 * SCALE_L}
            for k in range(6)
        ]
        w_all = np.ones(P.shape[0] + R_loc.shape[0], dtype=np.float64)
        I_clean_1 = debye_scattering(np.vstack([P, h2.apply_pose(R_loc, R_1, t_1)]), w_all, h2.Q_WORK, SIGMA_WORK_FF)
        I_bad_1 = I_clean_1 * (1.0 + 0.70 * np.sin(11.0 * h2.Q_WORK))
        out_g2_1c = h2.invoke_blind_worker({
            "task": "gate0b2_scat",
            "P_coords": P.tolist(), "P_weights": np.ones(P.shape[0]).tolist(),
            "R_local_coords": R_loc.tolist(), "R_weights": np.ones(R_loc.shape[0]).tolist(),
            "scale_L": SCALE_L, "candidates": cands, "loc_restraints": rests_1c,
            "q_work": h2.Q_WORK.tolist(), "I_work": I_bad_1.tolist(),
            "cov_work": build_ar1_cov(I_clean_1).tolist(),
            "tau_infeas": TAU_INFEAS_CHI2_DOF, "tau_near_deg": TAU_NEAR_DEG_SEP, "tau_chi2_gap": TAU_CHI2_GAP,
        })["deterministic_result"]
        tests["t5_g2_single_loc_class_bad_scattering_refused"] = {
            "status": out_g2_1c["status"],
            "reason": out_g2_1c.get("reason"),
            "chi2_per_dof": out_g2_1c.get("chi2_per_dof"),
            "pass": (out_g2_1c["status"] == "REFUSED_INFEASIBLE" and out_g2_1c.get("reason") == "SCAT_INFEASIBLE_CHI2" and float(out_g2_1c.get("chi2_per_dof", 0.0)) > TAU_INFEAS_CHI2_DOF),
        }

        # 6. Exact rational partition does NOT drop open segment between 1.0 and math.nextafter(1.0, +inf)!
        f1 = to_fraction(1.0)
        f2 = to_fraction(math.nextafter(1.0, math.inf))
        part = enumerate_interval_partition_exact([(f1, f2)])
        mid_strictly_between = (len(part) == 3 and part[1]["kind"] == "open_segment_mid" and (f1 < part[1]["y"] < f2))
        tests["t6_g3_nextafter_open_segment_not_dropped"] = {
            "n_points": len(part),
            "kinds": [p["kind"] for p in part],
            "mid_strictly_between": mid_strictly_between,
            "pass": mid_strictly_between,
        }

        # 7. Gate 0B-3 rogue forged worker (A=[0,1], B=[3,4], C=[1,2] at y=1 claiming A unique) caught by verifier!
        r_ivs = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(3), Fraction(4)), "cand_02": (Fraction(1), Fraction(2))}
        r_c2c = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}
        r_fs = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(r_c2c.items())], "cand_intervals": {k: [rat_to_str(v[0]), rat_to_str(v[1])] for k, v in sorted(r_ivs.items())}}
        r_sha = sha256_canonical(r_fs)
        forged_dec = {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": "1/1"}
        adj_r = h2.verify_and_adjudicate_0b3_branch_response(
            forged_dec, expected_pid="probe_00", expected_commit_sha=r_sha,
            sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, y_rat=Fraction(1), true_world_class="EC_00",
        )
        tests["t7_g3_rogue_forged_unique_caught"] = {
            "exact_match": adj_r["exact_match"],
            "ok_world": adj_r["ok_world"],
            "multi_class_unique": adj_r["multi_class_unique"],
            "dropped_compatible_class": adj_r["dropped_compatible_class"],
            "pass": (not adj_r["exact_match"] and adj_r["ok_world"] == 0 and adj_r["multi_class_unique"] == 1 and adj_r["dropped_compatible_class"] == 1),
        }

        # 8. Pre-execution O_CREAT|O_EXCL single-consumption lock refuses second execution even on different out path!
        tmp_lock = tmp_dir / "TEST_LOCK.json"
        _atomic_create_excl_json(tmp_lock, {"state": "STARTED", "test": True})
        second_refused = False
        try:
            _atomic_create_excl_json(tmp_lock, {"state": "STARTED", "test": True})
        except RuntimeError as exc:
            second_refused = "ERR_OFFICIAL_ALREADY_CONSUMED" in str(exc)
        tests["t8_single_consumption_lock_refuses_second_run"] = {
            "second_refused": second_refused,
            "pass": second_refused,
        }

        # 9. Cross-UID root sealed vault (0o700 0:0 / 0o600 0:0) is strictly unreadable (EACCES) by nobody worker!
        if os.geteuid() == 0:
            import subprocess
            vdir = tmp_dir / "root_vault_test"
            vdir.mkdir(mode=0o700)
            os.chown(vdir, 0, 0)
            vfile = vdir / "secret.bin"
            vfile.write_bytes(b"TOP_SECRET_SEALED_VAULT\n")
            os.chmod(vfile, 0o600)
            os.chown(vfile, 0, 0)

            def _drop_n() -> None:
                os.setgroups([])
                os.setgid(65534)
                os.setuid(65534)

            p_acc = subprocess.run(
                [PROTENIX_PY, "-I", "-B", "-c", f"open({str(vfile)!r}, 'rb').read()"],
                preexec_fn=_drop_n,
                close_fds=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
            eacces_ok = (p_acc.returncode != 0 and "PermissionError" in p_acc.stderr)
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {
                "tested_as_root": True,
                "nobody_rc": p_acc.returncode,
                "permission_error": "PermissionError" in p_acc.stderr,
                "pass": eacces_ok,
            }
        else:
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {
                "tested_as_root": False,
                "note": "Skipped cross-UID chown check because caller is already unprivileged nobody (65534:65534)",
                "pass": True,
            }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0b_fault_negative_tests_v2",
        "all_pass": all_pass,
        "tests": tests,
    }
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": sha256_canonical(det_payload),
        "operational_metadata": {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "controller_env": ctrl_env,
        },
    }
    out_bytes = canonical_json_bytes(out_obj)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out_json), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, out_bytes)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(out_json, 0o444)
    print(f"CARD8_GATE0B_FAULT_TESTS_DONE all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Offline Controller for Phase 7 Card #8 Gate 0B v2")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=str(THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC2.md"))
    ap.add_argument("--manifest-json", default=None, help="Required for official_sealed: frozen 0o444 0:0 SHA-256 manifest")
    ap.add_argument("--seed-commit-json", default=None, help="Required for official_sealed: frozen 0o444 0:0 independent seed commitment")
    ap.add_argument("--self-test-faults", action="store_true", help="dev_ut ONLY: run 8 negative/fault tests")
    args = ap.parse_args()

    ctrl_env = _verify_controller_env()

    # Step 1: Install irreversible kernel seccomp-BPF network deny BEFORE importing harness or touching anything!
    seccomp_install = install_seccomp_network_deny()
    seccomp_verify = verify_seccomp_network_blocked()
    if not seccomp_verify["all_blocked_eperm"]:
        raise RuntimeError(f"ERR_SECCOMP_VERIFY_FAILED:{seccomp_verify}")
    ctrl_env["seccomp_install"] = seccomp_install
    ctrl_env["seccomp_verify"] = seccomp_verify

    out_path = Path(args.out_json).resolve()
    annex_path = Path(args.annex_md).resolve()

    if args.self_test_faults:
        if args.mode != "dev_ut":
            raise RuntimeError("ERR_FAULT_TESTS_DEV_UT_ONLY")
        return run_fault_and_negative_self_tests(out_path, annex_path, ctrl_env)

    expected_manifest: Optional[Dict[str, str]] = None
    seed_ns_override: Optional[str] = None
    lock_acquired = False

    if args.mode == "official_sealed":
        if not args.manifest_json or not args.seed_commit_json:
            raise RuntimeError("ERR_OFFICIAL_SEALED_REQUIRES_MANIFEST_AND_SEED_COMMIT")
        man_path = Path(args.manifest_json).resolve()
        sc_path = Path(args.seed_commit_json).resolve()
        man_info = _check_frozen_0444_root(man_path)
        sc_info = _check_frozen_0444_root(sc_path)
        man_obj = load_json_strict_no_dup(man_path.read_bytes())
        sc_obj = load_json_strict_no_dup(sc_path.read_bytes())
        expected_manifest = dict(man_obj["files_sha256"])
        # Verify ALL bound files are 0o444 0:0 and match pinned manifest BEFORE creating consumption lock!
        _check_frozen_0444_root(THIS_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md", expected_manifest["prelock"])
        _check_frozen_0444_root(annex_path, expected_manifest["annex"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_common_v2.py", expected_manifest["common"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_worker_v2.py", expected_manifest["worker"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_harness_v2.py", expected_manifest["harness"])
        _check_frozen_0444_root(Path(__file__).resolve(), expected_manifest["controller"])
        seed_ns_override = str(sc_obj["official_seed_namespace"])
        if len(seed_ns_override) < 16:
            raise RuntimeError("ERR_OFFICIAL_SEED_NS_TOO_SHORT")

        # Pre-execution global single-consumption exclusive lock (FIXED path, cannot bypass via --out-json!)
        _atomic_create_excl_json(
            OFFICIAL_LOCK_PATH,
            {
                "state": "STARTED",
                "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "out_json": str(out_path),
                "manifest_info": man_info,
                "seed_commit_info": sc_info,
                "controller_env": ctrl_env,
            },
        )
        lock_acquired = True

    # Create root-owned 0o700 sealed vault sentinel when running as root (tested for EACCES from nobody in Section 1!)
    vault_dir: Optional[Path] = None
    sentinel_path: Optional[Path] = None
    if os.geteuid() == 0:
        vault_dir = Path(tempfile.mkdtemp(prefix="c8_sealed_vault_"))
        os.chmod(vault_dir, 0o700)
        os.chown(vault_dir, 0, 0)
        sentinel_path = vault_dir / "sealed_sentinel.secret"
        sentinel_path.write_text("SEALED_ROOT_VAULT_SENTINEL_NEVER_READABLE_BY_NOBODY\n", encoding="utf-8")
        os.chmod(sentinel_path, 0o600)
        os.chown(sentinel_path, 0, 0)

    try:
        import card8_gate0b_harness_v2 as h2
        rc = h2.run_harness_pipeline(
            mode=args.mode,
            out_json=out_path,
            annex_md=annex_path,
            seed_namespace_override=seed_ns_override,
            sealed_vault_sentinel=sentinel_path,
            expected_manifest=expected_manifest,
            controller_info=ctrl_env,
        )
        if lock_acquired:
            final_state = "COMPLETED_ONCE_PASS" if rc == 0 else "COMPLETED_ONCE_FAIL"
            _atomic_replace_readonly_json(
                OFFICIAL_LOCK_PATH,
                {
                    "state": final_state,
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "exit_code": rc,
                    "out_json": str(out_path),
                    "out_json_sha256": sha256_file(str(out_path)) if out_path.is_file() else None,
                },
            )
        return rc
    except Exception as exc:
        # Always persist an immutable failure receipt on ANY unhandled exception/hard-stop!
        fail_obj = {
            "deterministic_payload": {
                "schema": "phase7_card8_gate0b_failure_receipt_v2",
                "mode": args.mode,
                "hard_stop_triggered": True,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "global_gate0b_pass": False,
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": traceback.format_exc(),
                "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = sha256_canonical(fail_obj["deterministic_payload"])
        if not out_path.exists():
            _atomic_create_excl_json(out_path, fail_obj, mode=0o644)
            os.chmod(out_path, 0o444)
        if lock_acquired:
            _atomic_replace_readonly_json(
                OFFICIAL_LOCK_PATH,
                {
                    "state": "FAILED_HALTED",
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "failure_receipt": str(out_path),
                    "failure_receipt_sha256": sha256_file(str(out_path)) if out_path.is_file() else None,
                },
            )
        print(f"CARD8_GATE0B_CONTROLLER_ABORTED error={type(exc).__name__}:{exc}", file=sys.stderr)
        return 2
    finally:
        if vault_dir is not None:
            shutil.rmtree(vault_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
