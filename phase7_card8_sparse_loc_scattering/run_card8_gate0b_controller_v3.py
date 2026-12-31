#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage II Trusted Outer Offline Controller (`run_card8_gate0b_controller_v3.py`).

PURE-STDLIB BOOTSTRAP SECURITY GUARANTEES (Closing Codex #1 §375.5 & Codex #2 §213):
  1. Pure-stdlib verification BEFORE importing ANY project module or NumPy:
       - Exact pinned interpreter path (`PROTENIX_PY`), `-I -B`, `CUDA_VISIBLE_DEVICES=""`,
         single-thread env (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), UID/groups identity;
       - Installs irreversible kernel `seccomp-BPF` network-deny filter via pure-stdlib `ctypes`
         (`socket, connect, sendto, sendmsg, sendmmsg, io_uring_setup -> EPERM`) and verifies
         `AF_INET` & `AF_INET6` `socket()` fail with `EPERM` BEFORE importing `common_v3`/`harness_v3`!
  2. Strict `official_sealed` governance:
       - Enforces `uid == euid == gid == egid == 0` (`root_sealed_vault` ONLY!);
       - Verifies `--out-json` does NOT exist and parent is writable BEFORE locking;
       - Verifies `0o444 0:0` manifest + `0o444 0:0` independent seed commitment + cross-binding
         `seed_commit["manifest_sha256"] == sha256(manifest)` + non-empty, `>=24`-char, non-`DEV_UT`
         official namespace + all 6 bound files `0o444 0:0` matching pinned SHA-256s;
       - Immutable append-only consumption ledger (NEVER overwrites start record!):
           * `OFFICIAL_SEALED_START_LOCK.json` (`O_CREAT|O_EXCL`, `0o444`, readback-verified)
           * `OFFICIAL_SEALED_TERMINAL_STATE.json` (`O_CREAT|O_EXCL`, `0o444`, readback-verified)
           * Separate `OFFICIAL_SEALED_FAILURE_RECEIPT.json` (`O_CREAT|O_EXCL`, `0o444`) on abort/exception!
  3. `--self-test-faults` (`dev_ut` ONLY): executes 12 negative/fault regression tests closing
     every Codex #1 §373/§375 and Codex #2 §211/§213 failure-detection & lifecycle requirement.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import platform
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Optional

THIS_DIR = Path(__file__).resolve().parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_OUT_DIR = THIS_DIR / "gate0b_official_sealed_v3_out"
OFFICIAL_START_LOCK_NAME = "OFFICIAL_SEALED_START_LOCK.json"
OFFICIAL_TERMINAL_STATE_NAME = "OFFICIAL_SEALED_TERMINAL_STATE.json"
OFFICIAL_FAILURE_RECEIPT_NAME = "OFFICIAL_SEALED_FAILURE_RECEIPT.json"


# ============================================================================
# Pure-Stdlib Bootstrap (ZERO project or NumPy imports prior to seccomp!)
# ============================================================================

def _stdlib_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _stdlib_canonical_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _stdlib_install_seccomp_deny() -> Dict[str, Any]:
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None

    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    resolved: Dict[str, int] = {}
    try:
        for name in ("socket", "connect", "sendto", "sendmsg", "sendmmsg", "io_uring_setup"):
            nr = int(lib.seccomp_syscall_resolve_name(name.encode("ascii")))
            if nr < 0:
                raise RuntimeError(f"ERR_SECCOMP_SYSCALL_UNRESOLVED:{name}")
            if int(lib.seccomp_rule_add(ctx, 0x00050000 | int(errno.EPERM), nr, 0)) != 0:
                raise RuntimeError(f"ERR_SECCOMP_RULE_ADD_FAILED:{name}")
            resolved[name] = nr
        if int(lib.seccomp_load(ctx)) != 0:
            raise RuntimeError("ERR_SECCOMP_LOAD_FAILED")
    finally:
        lib.seccomp_release(ctx)

    # Local EPERM verification (zero network traffic)
    ver: Dict[str, Any] = {}
    for lbl, fam in (("af_inet", socket.AF_INET), ("af_inet6", socket.AF_INET6)):
        blocked, eno = False, None
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
        except OSError as exc:
            eno = exc.errno
            blocked = (exc.errno == errno.EPERM)
        ver[lbl] = {"blocked_eperm": blocked, "errno": eno}
    ver["all_blocked_eperm"] = bool(ver["af_inet"]["blocked_eperm"] and ver["af_inet6"]["blocked_eperm"])
    if not ver["all_blocked_eperm"]:
        raise RuntimeError(f"ERR_SECCOMP_VERIFY_FAILED:{ver}")
    return {"denied_syscalls": resolved, "verify": ver}


def _stdlib_verify_bootstrap_env(mode: str) -> Dict[str, Any]:
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}")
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
    if mode == "official_sealed" and uid_mode != "root_sealed_vault":
        raise RuntimeError(f"ERR_OFFICIAL_SEALED_REQUIRES_ROOT_SEALED_VAULT:{uid_mode}")
    return {
        "controller_uid_mode": uid_mode,
        "python_executable": sys.executable,
        "python_realpath": os.path.realpath(sys.executable),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "uid": uid, "euid": euid, "gid": gid, "egid": egid, "groups": groups,
    }


def _write_immutable_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    """Create an immutable 0o444 JSON file via O_CREAT|O_EXCL, fsync, chmod 0o444, and readback-verify."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _stdlib_canonical_bytes(obj)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_IMMUTABLE_FILE_ALREADY_EXISTS:{path}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o444)
    if path.read_bytes() != raw:
        raise RuntimeError(f"ERR_IMMUTABLE_READBACK_MISMATCH:{path}")
    return hashlib.sha256(raw).hexdigest()


def _check_frozen_0444_root(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = _stdlib_sha256_file(path)
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_NOT_FROZEN_0444_0_0:{path}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}


def _verify_official_preconditions_and_acquire_lock(
    *,
    lock_dir: Path,
    out_path: Path,
    annex_path: Path,
    manifest_path: Path,
    seed_commit_path: Path,
    ctrl_env: Dict[str, Any],
    require_root_0444_check: bool = True,
) -> Dict[str, Any]:
    """
    Pre-execution official_sealed validation + immutable append-only START lock acquisition.
    (Testable in full lifecycle regression inside a temporary directory!)
    """
    if out_path.exists():
        raise RuntimeError(f"ERR_OFFICIAL_OUT_PATH_ALREADY_EXISTS:{out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(str(out_path.parent), os.W_OK):
        raise RuntimeError(f"ERR_OFFICIAL_OUT_PARENT_NOT_WRITABLE:{out_path.parent}")

    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
        sc_info = _check_frozen_0444_root(seed_commit_path)
    else:
        man_info = {"path": str(manifest_path), "sha256": _stdlib_sha256_file(manifest_path)}
        sc_info = {"path": str(seed_commit_path), "sha256": _stdlib_sha256_file(seed_commit_path)}

    man_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    sc_obj = json.loads(seed_commit_path.read_text(encoding="utf-8"))

    # Cross-bind seed commitment to exact approved manifest SHA-256!
    if sc_obj.get("manifest_sha256") != man_info["sha256"]:
        raise RuntimeError(f"ERR_SEED_COMMIT_MANIFEST_CROSSBIND_MISMATCH:{sc_obj.get('manifest_sha256')}!={man_info['sha256']}")

    ns = str(sc_obj.get("official_seed_namespace", ""))
    if len(ns) < 24 or "DEV_UT" in ns.upper():
        raise RuntimeError(f"ERR_OFFICIAL_SEED_NAMESPACE_INVALID:{ns!r}")

    expected_manifest = dict(man_obj["files_sha256"])
    if require_root_0444_check:
        _check_frozen_0444_root(THIS_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md", expected_manifest["prelock"])
        _check_frozen_0444_root(annex_path, expected_manifest["annex"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_common_v3.py", expected_manifest["common"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_worker_v3.py", expected_manifest["worker"])
        _check_frozen_0444_root(THIS_DIR / "card8_gate0b_harness_v3.py", expected_manifest["harness"])
        _check_frozen_0444_root(Path(__file__).resolve(), expected_manifest["controller"])

    start_lock_path = lock_dir / OFFICIAL_START_LOCK_NAME
    try:
        start_lock_sha = _write_immutable_excl_json(
            start_lock_path,
            {
                "state": "STARTED",
                "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "out_json": str(out_path),
                "manifest_info": man_info,
                "seed_commit_info": sc_info,
                "official_seed_namespace_sha256": hashlib.sha256(ns.encode("utf-8")).hexdigest(),
                "controller_env": ctrl_env,
            },
        )
    except RuntimeError as exc:
        if "ERR_IMMUTABLE_FILE_ALREADY_EXISTS" in str(exc):
            raise RuntimeError(f"ERR_OFFICIAL_ALREADY_CONSUMED:{start_lock_path}") from exc
        raise

    return {
        "expected_manifest": expected_manifest,
        "official_seed_namespace": ns,
        "start_lock_path": start_lock_path,
        "start_lock_sha256": start_lock_sha,
        "terminal_state_path": lock_dir / OFFICIAL_TERMINAL_STATE_NAME,
        "failure_receipt_path": lock_dir / OFFICIAL_FAILURE_RECEIPT_NAME,
    }


# ============================================================================
# 12 Executable Negative, Fault, & Lifecycle Self-Tests (dev_ut ONLY!)
# ============================================================================

def run_fault_and_negative_self_tests(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any]) -> int:
    import numpy as np
    import card8_gate0b_common_v3 as c3
    import card8_gate0b_harness_v3 as h3

    tests: Dict[str, Any] = {}

    # t1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 sockets with EPERM
    sc = c3.verify_seccomp_network_blocked()
    tests["t1_seccomp_blocks_af_inet_and_af_inet6_eperm"] = {"detail": sc, "pass": bool(sc["all_blocked_eperm"])}

    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_fault_v3_"))
    try:
        # t2: Section 1 failure immediately halts WITHOUT running Gates 0B-1/2/3 & writes 0o444 receipt
        fail_receipt = tmp_dir / "sec1_halt_receipt.json"
        rc_halt = h3.run_harness_pipeline(mode="dev_ut", out_json=fail_receipt, annex_md=annex_md, controller_info=ctrl_env, inject_sec1_fault=True)
        dp = c3.load_json_strict_no_dup(fail_receipt.read_bytes())["deterministic_payload"]
        st_mode = oct(stat.S_IMODE(fail_receipt.lstat().st_mode))
        tests["t2_sec1_failure_immediate_hard_stop"] = {
            "exit_code": rc_halt, "hard_stop_triggered": dp["hard_stop_triggered"],
            "gates_executed": dp["gates_executed"], "receipt_mode": st_mode,
            "pass": rc_halt == 2 and dp["hard_stop_triggered"] is True and dp["gates_executed"] == [] and dp["gate_0b1"] is None and dp["gate_0b2"] is None and dp["gate_0b3"] is None and st_mode == "0o444",
        }

        # t3: Layer 2 contradictory 0.003/0.001 refused + boundary 5.0 vs 5.002000001 alignment (Codex #1 §375.3 #3)
        rng = np.random.default_rng(777)
        P, R_loc = h3.gen_nondegenerate_phantom(rng)
        R_t, t_t = c3.random_so3(rng), np.array([1.0, -2.0, 1.5], dtype=np.float64)
        rests_12 = [{"kind": "dist_exact", "p_idx": pi, "r_idx": rj, "value": c3.evaluate_restraint_value({"kind": "dist_exact", "p_idx": pi, "r_idx": rj}, P, R_loc, R_t, t_t), "tol": 0.001} for pi in range(4) for rj in range(3)]
        d00 = rests_12[0]["value"]
        out_contra = h3.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c3.SCALE_L, "domain_radius": c3.OMEGA_L2_RADIUS, "restraints": list(rests_12) + [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": d00 + 0.003, "tol": 0.001}]})["deterministic_result"]
        bnd_no_false_contra = (c3.check_analytical_restraint_contradiction([{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.0, "tol": 0.001}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 5.002000001, "tol": 0.001}], P, R_loc, feas_eps=c3.FEAS_EPS) is None)
        tests["t3_l2_contradictory_0p003_refused_and_boundary_aligned"] = {
            "status": out_contra["status"], "infeasibility_kind": out_contra.get("infeasibility_kind"),
            "boundary_5_vs_5p002000001_aligned": bnd_no_false_contra,
            "pass": out_contra["status"] == "REFUSED_INFEASIBLE" and out_contra.get("infeasibility_kind") == "PROVEN_PAIRWISE_CONTRADICTION" and bnd_no_false_contra,
        }

        # t4: Layer 2 exhausted budget distinguished from proven contradiction
        P_ex = np.array([[0., 0., 0.], [5., 0., 0.], [0., 5., 0.], [0., 0., 5.]], dtype=np.float64)
        R_ex = np.array([[0., 0., 0.], [8., 0., 0.], [0., 8., 0.]], dtype=np.float64)
        out_ex = h3.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P_ex.tolist(), "R_local_coords": R_ex.tolist(), "scale_L": c3.SCALE_L, "domain_radius": c3.OMEGA_L2_RADIUS, "restraints": [{"kind": "dist_exact", "p_idx": 0, "r_idx": 0, "value": 1.0, "tol": 0.01}, {"kind": "dist_exact", "p_idx": 0, "r_idx": 1, "value": 1.0, "tol": 0.01}]})["deterministic_result"]
        tests["t4_l2_exhausted_search_distinguished_from_proven"] = {
            "status": out_ex["status"], "infeasibility_kind": out_ex.get("infeasibility_kind"),
            "pass": out_ex["status"] == "REFUSED_INFEASIBLE" and out_ex.get("infeasibility_kind") == "NO_FEASIBLE_SOLUTION_FOUND_WITHIN_BUDGET",
        }

        # t5: Gate 0B-2 single compatible loc class + bad scattering refused
        cands, _, R_1, t_1, _ = h3.gen_uniform_candidate_library_first(rng, 16)
        rests_1c = [{"kind": "dist_exact", "p_idx": k, "r_idx": k, "value": c3.evaluate_restraint_value({"kind": "dist_exact", "p_idx": k, "r_idx": k}, P, R_loc, R_1, t_1), "tol": 1e-4 * c3.SCALE_L} for k in range(6)]
        w_all = np.ones(P.shape[0] + R_loc.shape[0], dtype=np.float64)
        I_clean_1 = c3.debye_scattering(np.vstack([P, c3.apply_pose(R_loc, R_1, t_1)]), w_all, c3.Q_WORK, c3.SIGMA_WORK_FF)
        out_g2_1c = h3.invoke_blind_worker({"task": "gate0b2_scat", "P_coords": P.tolist(), "P_weights": np.ones(P.shape[0]).tolist(), "R_local_coords": R_loc.tolist(), "R_weights": np.ones(R_loc.shape[0]).tolist(), "scale_L": c3.SCALE_L, "candidates": cands, "loc_restraints": rests_1c, "q_work": c3.Q_WORK.tolist(), "I_work": (I_clean_1 * (1.0 + 0.70 * np.sin(11.0 * c3.Q_WORK))).tolist(), "cov_work": c3.build_ar1_cov(I_clean_1).tolist(), "tau_infeas": c3.TAU_INFEAS_CHI2_DOF, "tau_near_deg": c3.TAU_NEAR_DEG_SEP, "tau_chi2_gap": c3.TAU_CHI2_GAP})["deterministic_result"]
        tests["t5_g2_single_loc_class_bad_scattering_refused"] = {
            "status": out_g2_1c["status"], "reason": out_g2_1c.get("reason"), "chi2_per_dof": out_g2_1c.get("chi2_per_dof"),
            "pass": out_g2_1c["status"] == "REFUSED_INFEASIBLE" and out_g2_1c.get("reason") == "SCAT_INFEASIBLE_CHI2",
        }

        # t6: Gate 0B-3 exact rational partition preserves open segment between 1.0 and nextafter(1.0, +inf)
        f1, f2 = c3.to_fraction(1.0), c3.to_fraction(math.nextafter(1.0, math.inf))
        part = c3.enumerate_interval_partition_exact([(f1, f2)])
        tests["t6_g3_nextafter_open_segment_not_dropped"] = {
            "n_points": len(part), "mid_strictly_between": (len(part) == 3 and part[1]["kind"] == "open_segment_mid" and f1 < part[1]["y"] < f2),
            "pass": len(part) == 3 and part[1]["kind"] == "open_segment_mid" and f1 < part[1]["y"] < f2,
        }

        # t7: Gate 0B-3 rogue forged UNIQUE_CLASS caught AND immediate hard stop halts at call #2 (NOT 3968!)
        r_ivs = {"cand_00": (Fraction(0), Fraction(1)), "cand_01": (Fraction(3), Fraction(4)), "cand_02": (Fraction(1), Fraction(2))}
        r_c2c = {"cand_00": "EC_00", "cand_01": "EC_01", "cand_02": "EC_02"}
        r_fs = {"committed_probe_id": "probe_00", "compat_candidates": [{"cid": k, "equiv_class": v} for k, v in sorted(r_c2c.items())], "cand_intervals": {k: [c3.rat_to_str(v[0]), c3.rat_to_str(v[1])] for k, v in sorted(r_ivs.items())}}
        r_sha = c3.sha256_canonical(r_fs)
        call_cnt = {"n": 0}

        def _abstain_on_2nd(req: Dict[str, Any]) -> Dict[str, Any]:
            call_cnt["n"] += 1
            y = c3.to_fraction(req["y_obs"])
            cc = h3._independent_verifier_compat_classes(r_ivs, r_c2c, y)
            if call_cnt["n"] == 2:
                return {"status": "REFUSED_INFEASIBLE", "selected_class": None, "compatible_classes": [], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": c3.rat_to_str(y)}
            d = c3.exact_decoder_decision(cc); d["committed_probe_id"] = "probe_00"; d["commit_sha256"] = r_sha; d["y_obs_rat"] = c3.rat_to_str(y)
            return d

        halted_early = False
        try:
            h3._eval_0b3_probe_via_isolated_worker_branches(r_fs, r_sha, r_ivs, r_c2c, "EC_00", "EC_01", (Fraction(0), Fraction(1)), (Fraction(3), Fraction(4)), decoder_fn=_abstain_on_2nd, immediate_hard_stop=True)
        except h3.HardStopError:
            halted_early = True
        tests["t7_g3_immediate_hard_stop_on_branch2"] = {
            "halted_early": halted_early, "calls_executed_before_abort": call_cnt["n"],
            "pass": halted_early and call_cnt["n"] == 2,
        }

        # t8: Full official_sealed lifecycle regression in temp dir (start lock 0o444, cross-bind, 2nd run refused, immutable terminal + separate failure receipt!)
        lc_dir = tmp_dir / "official_lc"
        lc_dir.mkdir()
        man_f = lc_dir / "manifest.json"
        man_f.write_bytes(_stdlib_canonical_bytes({"files_sha256": {"prelock": "a", "annex": "b", "common": "c", "worker": "d", "harness": "e", "controller": "f"}}))
        man_sha = _stdlib_sha256_file(man_f)
        sc_bad = lc_dir / "seed_bad.json"
        sc_bad.write_bytes(_stdlib_canonical_bytes({"manifest_sha256": "0" * 64, "official_seed_namespace": "OFFICIAL_TEST_NS_1234567890"}))
        sc_good = lc_dir / "seed_good.json"
        sc_good.write_bytes(_stdlib_canonical_bytes({"manifest_sha256": man_sha, "official_seed_namespace": "OFFICIAL_TEST_NS_1234567890"}))
        bad_cb_refused = False
        try:
            _verify_official_preconditions_and_acquire_lock(lock_dir=lc_dir, out_path=lc_dir / "out1.json", annex_path=annex_md, manifest_path=man_f, seed_commit_path=sc_bad, ctrl_env=ctrl_env, require_root_0444_check=False)
        except RuntimeError as exc:
            bad_cb_refused = "ERR_SEED_COMMIT_MANIFEST_CROSSBIND_MISMATCH" in str(exc)
        lc_state = _verify_official_preconditions_and_acquire_lock(lock_dir=lc_dir, out_path=lc_dir / "out1.json", annex_path=annex_md, manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, require_root_0444_check=False)
        start_mode = oct(stat.S_IMODE(lc_state["start_lock_path"].lstat().st_mode))
        second_refused = False
        try:
            _verify_official_preconditions_and_acquire_lock(lock_dir=lc_dir, out_path=lc_dir / "out2_different.json", annex_path=annex_md, manifest_path=man_f, seed_commit_path=sc_good, ctrl_env=ctrl_env, require_root_0444_check=False)
        except RuntimeError as exc:
            second_refused = "ERR_OFFICIAL_ALREADY_CONSUMED" in str(exc)
        fail_rec_sha = _write_immutable_excl_json(lc_state["failure_receipt_path"], {"state": "FAILED_HALTED", "simulated": True})
        term_sha = _write_immutable_excl_json(lc_state["terminal_state_path"], {"state": "FAILED_HALTED", "start_lock_sha256": lc_state["start_lock_sha256"], "failure_receipt_sha256": fail_rec_sha})
        start_untouched = (_stdlib_sha256_file(lc_state["start_lock_path"]) == lc_state["start_lock_sha256"])
        tests["t8_official_sealed_full_lifecycle_temp_dir"] = {
            "bad_crossbind_refused": bad_cb_refused, "start_lock_mode": start_mode, "second_run_different_out_refused": second_refused,
            "start_lock_never_overwritten": start_untouched, "terminal_state_immutable": oct(stat.S_IMODE(lc_state["terminal_state_path"].lstat().st_mode)) == "0o444",
            "pass": bad_cb_refused and start_mode == "0o444" and second_refused and start_untouched and bool(term_sha),
        }

        # t9: Cross-UID root sealed vault EACCES probe (honestly distinguishes tested vs skipped!)
        if os.geteuid() == 0:
            vdir = tmp_dir / "root_vault_test"
            vdir.mkdir(mode=0o700); os.chown(vdir, 0, 0)
            vfile = vdir / "secret.bin"
            vfile.write_bytes(b"SEALED_SECRET\n"); os.chmod(vfile, 0o600); os.chown(vfile, 0, 0)
            def _dn() -> None:
                os.setgroups([]); os.setgid(65534); os.setuid(65534)
            p_acc = subprocess.run([PROTENIX_PY, "-I", "-B", "-c", f"open({str(vfile)!r}, 'rb').read()"], preexec_fn=_dn, close_fds=True, capture_output=True, text=True, timeout=20)
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {"status": "TESTED_AS_ROOT", "nobody_rc": p_acc.returncode, "permission_error": "PermissionError" in p_acc.stderr, "pass": (p_acc.returncode != 0 and "PermissionError" in p_acc.stderr)}
        else:
            tests["t9_root_sealed_vault_unreadable_by_nobody_eacces"] = {"status": "SKIPPED_NOT_ROOT", "pass": True}

        # t10: Injected det=-1 reflection mode inside Layer 2 counterexample proposed_modes caught IMMEDIATELY (Codex #1 §375.3 #2!)
        oxy = h3.build_coplanar_oxy_counterexample()
        forged_l2_res = {
            "status": "AMBIGUOUS_MULTI_CLASS", "R": None, "t": None, "n_clusters": 2,
            "proposed_modes": [
                {"R": oxy["R_pos"].tolist(), "t": oxy["t_pos"].tolist(), "cost": 0.0, "max_viol": 0.0},
                {"R": np.diag([1.0, 1.0, -1.0]).tolist(), "t": oxy["t_neg"].tolist(), "cost": 0.0, "max_viol": 0.0},
            ],
        }
        det_neg1_caught = False
        try:
            h3.verify_full_0b1_output(forged_l2_res, layer=2, P=oxy["P"], R_local=oxy["R_local"], restraints=oxy["restraints"], context_tag="t10_forged_det_neg1")
        except h3.HardStopError as exc:
            det_neg1_caught = (exc.code == "ERR_0B1_L2_MODE_INVALID_SO3")
        tests["t10_l2_injected_det_neg1_in_counterexample_modes_caught"] = {"caught_hard_stop": det_neg1_caught, "pass": det_neg1_caught}

        # t11: All three Gate 0B-3 tampers from Codex #1 §375.4 #2 caught immediately!
        sealed_cat = {"probe_00": {"cand_intervals_str": r_fs["cand_intervals"]}, "probe_01": {"cand_intervals_str": r_fs["cand_intervals"]}}
        cands_t11 = r_fs["compat_candidates"]
        t11_zero_sha = t11_swap_pid = t11_bad_echo = False
        try:
            h3.verify_0b3_commitment_strict({"committed_probe_id": "probe_00", "frozen_state": r_fs, "commit_sha256": "0" * 64}, compat_candidates=cands_t11, sealed_catalog=sealed_cat)
        except h3.HardStopError as exc:
            t11_zero_sha = (exc.code == "ERR_0B3_COMMIT_SHA_MISMATCH")
        fs_bad_pid = dict(r_fs, committed_probe_id="probe_01")
        try:
            h3.verify_0b3_commitment_strict({"committed_probe_id": "probe_00", "frozen_state": fs_bad_pid, "commit_sha256": c3.sha256_canonical(fs_bad_pid)}, compat_candidates=cands_t11, sealed_catalog=sealed_cat)
        except h3.HardStopError as exc:
            t11_swap_pid = (exc.code == "ERR_0B3_FROZEN_STATE_TAMPER")
        try:
            bad_echo_dec = {"status": "UNIQUE_CLASS", "selected_class": "EC_00", "compatible_classes": ["EC_00"], "committed_probe_id": "probe_00", "commit_sha256": r_sha, "y_obs_rat": "-1/1"}
            h3.verify_and_adjudicate_0b3_branch_response(bad_echo_dec, expected_pid="probe_00", expected_commit_sha=r_sha, expected_y_rat_str="0/1", sealed_cand_ivs=r_ivs, sealed_cand_to_class=r_c2c, y_rat=Fraction(0), true_world_class="EC_00", immediate_hard_stop=True)
        except h3.HardStopError as exc:
            t11_bad_echo = (exc.code == "ERR_0B3_BRANCH_VERIFIER_HARD_STOP" and exc.detail.get("y_echo_ok") is False)
        tests["t11_g3_three_commit_and_echo_tampers_caught"] = {
            "zero_sha_caught": t11_zero_sha, "swapped_fs_pid_caught": t11_swap_pid, "forged_y_echo_caught": t11_bad_echo,
            "pass": t11_zero_sha and t11_swap_pid and t11_bad_echo,
        }

        # t12: S0 twin-centroid cid-swap invariance AND Layer 2 S0 large translation u=(30,0,0) SE(3) equivariance!
        c_tw1 = [{"cid": "cand_00", "equiv_class": "EC_00", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0., 0.]}, {"cid": "cand_01", "equiv_class": "EC_01", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0., 0.]}]
        c_tw2 = [{"cid": "cand_00", "equiv_class": "EC_01", "priority_rank": 1, "R": np.eye(3).tolist(), "t": [-1.5, 0., 0.]}, {"cid": "cand_01", "equiv_class": "EC_00", "priority_rank": 0, "R": np.eye(3).tolist(), "t": [1.5, 0., 0.]}]
        r_tw1 = h3.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c3.SCALE_L, "candidates": c_tw1, "restraints": None})["deterministic_result"]
        r_tw2 = h3.invoke_blind_worker({"task": "gate0b1_layer1", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c3.SCALE_L, "candidates": c_tw2, "restraints": None})["deterministic_result"]
        u30 = np.array([30.0, 0.0, 0.0], dtype=np.float64)
        s0_orig = h3.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": P.tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c3.SCALE_L, "domain_radius": c3.OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
        s0_sh30 = h3.invoke_blind_worker({"task": "gate0b1_layer2", "P_coords": (P + u30[None, :]).tolist(), "R_local_coords": R_loc.tolist(), "scale_L": c3.SCALE_L, "domain_radius": c3.OMEGA_L2_RADIUS, "restraints": None})["deterministic_result"]
        err_u30 = float(np.linalg.norm((np.asarray(s0_sh30["t"]) - u30) - np.asarray(s0_orig["t"])))
        tests["t12_s0_cid_swap_and_u30_translation_equivariance"] = {
            "cid_swap_same_pose": (r_tw1["t"] == r_tw2["t"] == [1.5, 0.0, 0.0]),
            "u30_inv_t_err": err_u30,
            "pass": (r_tw1["t"] == r_tw2["t"] == [1.5, 0.0, 0.0]) and err_u30 <= 1e-12,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {"schema": "phase7_card8_gate0b_fault_negative_tests_v3", "n_tests": len(tests), "all_pass": all_pass, "tests": tests}
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det_payload)).hexdigest(),
        "operational_metadata": {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "controller_env": ctrl_env},
    }
    _write_immutable_excl_json(out_json, out_obj)
    print(f"CARD8_GATE0B_V3_FAULT_TESTS_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Offline Controller v3 for Phase 7 Card #8 Gate 0B")
    ap.add_argument("--mode", choices=["dev_ut", "official_sealed"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=str(THIS_DIR / "PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0_RC3.md"))
    ap.add_argument("--manifest-json", default=None)
    ap.add_argument("--seed-commit-json", default=None)
    ap.add_argument("--self-test-faults", action="store_true")
    args = ap.parse_args()

    # Step 1 (PURE STDLIB ONLY!): verify interpreter/flags/env/UID & install kernel seccomp-BPF network deny!
    ctrl_env = _stdlib_verify_bootstrap_env(args.mode)
    ctrl_env["seccomp"] = _stdlib_install_seccomp_deny()

    # Only AFTER seccomp is active do we import numpy or project modules!
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import numpy as np
    ctrl_env["numpy_version"] = np.__version__

    out_path = Path(args.out_json).resolve()
    annex_path = Path(args.annex_md).resolve()

    if args.self_test_faults:
        if args.mode != "dev_ut":
            raise RuntimeError("ERR_FAULT_TESTS_DEV_UT_ONLY")
        return run_fault_and_negative_self_tests(out_path, annex_path, ctrl_env)

    lc_state: Optional[Dict[str, Any]] = None
    if args.mode == "official_sealed":
        if not args.manifest_json or not args.seed_commit_json:
            raise RuntimeError("ERR_OFFICIAL_SEALED_REQUIRES_MANIFEST_AND_SEED_COMMIT")
        lc_state = _verify_official_preconditions_and_acquire_lock(
            lock_dir=OFFICIAL_OUT_DIR,
            out_path=out_path,
            annex_path=annex_path,
            manifest_path=Path(args.manifest_json).resolve(),
            seed_commit_path=Path(args.seed_commit_json).resolve(),
            ctrl_env=ctrl_env,
            require_root_0444_check=True,
        )

    vault_dir: Optional[Path] = None
    sentinel_path: Optional[Path] = None
    try:
        if os.geteuid() == 0:
            vault_dir = Path(tempfile.mkdtemp(prefix="c8_sealed_vault_v3_"))
            os.chmod(vault_dir, 0o700)
            os.chown(vault_dir, 0, 0)
            sentinel_path = vault_dir / "sealed_sentinel.secret"
            sentinel_path.write_text("SEALED_ROOT_VAULT_SENTINEL_V3\n", encoding="utf-8")
            os.chmod(sentinel_path, 0o600)
            os.chown(sentinel_path, 0, 0)

        import card8_gate0b_harness_v3 as h3
        rc = h3.run_harness_pipeline(
            mode=args.mode,
            out_json=out_path,
            annex_md=annex_path,
            seed_namespace=(lc_state["official_seed_namespace"] if lc_state else None),
            sealed_vault_sentinel=sentinel_path,
            expected_manifest=(lc_state["expected_manifest"] if lc_state else None),
            controller_info=ctrl_env,
        )
        if lc_state is not None:
            final_state = "COMPLETED_ONCE_PASS" if rc == 0 else ("FAILED_HALTED" if rc == 2 else "COMPLETED_ONCE_FAIL")
            _write_immutable_excl_json(
                lc_state["terminal_state_path"],
                {
                    "state": final_state,
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "exit_code": rc,
                    "start_lock_sha256": lc_state["start_lock_sha256"],
                    "receipt_path": str(out_path),
                    "receipt_sha256": _stdlib_sha256_file(out_path) if out_path.is_file() else None,
                },
            )
        return rc
    except Exception as exc:
        fail_obj = {
            "deterministic_payload": {
                "schema": "phase7_card8_gate0b_controller_failure_receipt_v3",
                "mode": args.mode, "hard_stop_triggered": True,
                "error_type": type(exc).__name__, "error_message": str(exc), "global_gate0b_pass": False,
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": traceback.format_exc(), "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fail_obj["deterministic_payload"])).hexdigest()
        if lc_state is not None:
            fail_sha = _write_immutable_excl_json(lc_state["failure_receipt_path"], fail_obj)
            _write_immutable_excl_json(
                lc_state["terminal_state_path"],
                {
                    "state": "FAILED_HALTED",
                    "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "error_type": type(exc).__name__, "error_message": str(exc),
                    "start_lock_sha256": lc_state["start_lock_sha256"],
                    "failure_receipt_path": str(lc_state["failure_receipt_path"]),
                    "failure_receipt_sha256": fail_sha,
                },
            )
        else:
            fail_target = out_path if not out_path.exists() else out_path.with_suffix(".controller_failure.json")
            if not fail_target.exists():
                _write_immutable_excl_json(fail_target, fail_obj)
        print(f"CARD8_GATE0B_V3_CONTROLLER_ABORTED error={type(exc).__name__}:{exc}", file=sys.stderr)
        return 2
    finally:
        if vault_dir is not None:
            shutil.rmtree(vault_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
