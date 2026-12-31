#!/usr/bin/env python3
"""
Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Evaluator-Bugfix Addendum (`eval_v7_addendum`)
(Closes 100% of Codex #1 `§321.3`, `§321.4`, `§325.2–§325.4` and Codex #2 `§175`, `§177`; retains frozen `v5` `2d8d6773`
and `worker_v3` `13f65261` untouched.)

Upgrades over `v5` (`2d8d6773`):
  1. Kernel `seccomp-BPF` Network Isolation Across Entire Process Tree (`§321.4 #4`):
     - Installs Linux x86_64 `PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER` blocking `socket(AF_INET|AF_INET6|AF_PACKET)`
       with `EPERM` (inherited irreversibly by ALL child interpreters including `alphalink2_t22` `dockq_worker_v3`
       and `protenix` `nobody` export/reducer via `os.setgroups([]) / setgid(65534) / setuid(65534)` — ZERO proxy
       env mutation, 100% `AGENTS.md` compliant!).
  2. Lock-First Before ANY Reference Contact + Bound Canonical Paths & Ownership (`§321.4 #1, #3`):
     - Verifies exact canonical paths (rejects symlinks & wrong paths), ownership, and non-ref anchors first;
     - Acquires `FIXED_GLOBAL_ADDENDUM_V6_LOCK` (`O_CREAT | O_EXCL`) BEFORE touching `refs_v4_dir` or `tmp_work`
       so ANY pre-existing lock (`IN_PROGRESS`/`HALTED`/`COMPLETED_ONCE`) halts with zero ref contact and ANY
       subsequent ref/native-self/scoring/reduction/reconciliation error persists `HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT`.
     - Runs native-only self-check (`pred_cifs = []`) across ALL 12 targets BEFORE any prediction scoring (`§321.4 #2`),
       and computes `finished_utc` & `total_addendum_wall_s` AFTER reduction AND reconciliation complete!
  3. Narrow, Full-Log `PP` Reconciliation + Strict 480-Slot 1-to-1 Type & IEEE-754 Bit Equality (`§321.3 #1–#2`):
     - Verifies exact 40 unique exported & returned tags per target (NEVER silently coerces missing tag to `SLOT_EXEC_FAILED`!),
       exact 12×4×2×5 = 480 slots, `slot_idx == i`, `expected_perm_budget_prod_cq_fact`, `n_valid_intraclass_bijections_evaluated`;
     - Enforces exact Python type (`True != 1`) & IEEE-754 64-bit float representation (`+0.0 != -0.0`) on ALL PR,
       mapping, fold, selection, `J`, and endpoint fields across all 8 originally valid targets (320 slots) and all
       12 targets' blind selections & `J` (480 slots);
     - Enforces strict `PP` undirected-pair audit with ZERO truncation (`pp_diagnostic_key_diffs` records every slot):
       identical undirected chain-pair set (zero add/del/rename), exact `n_chains` direction in `v3`, strict bit-exact
       equality on every non-reversed `PP` pair, and on expected unequal-length reversed `PP` pairs (`cls(b) < cls(a)`,
       `len(a) != len(b)`): exact bit-identical `fnat` + `|ΔDockQ| <= 1e-6` (explicitly pre-specified in Protocol `v2`
       for `~1e-9` Kabsch superposition order rounding; any `> 1e-6` or equal-length shift halts closed!).
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import errno
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)

import gemmi

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"

# HARD-CODED NON-OVERRIDABLE production path STRINGS (ZERO import-time filesystem stat/resolve on refs_v4_dir! §325.4 #2)
FIXED_GLOBAL_ADDENDUM_V7_LOCK = CARD6_DIR / "card6_gate3c_c6_1_global_addendum_v7_ledger.json"
PINNED_BLIND_DIR_STR = str(CARD6_DIR / "live_gate3b_c6_1_blind_v4_out")
PINNED_BLIND_AUDIT_JSON_STR = str(CARD6_DIR / "live_gate3b_blind_audit_v3_out" / "card6_gate3b_blind_lock_audit_v2_nobody.json")
PINNED_REFS_V4_DIR_STR = str(CARD6_DIR / "live_gate3c_c6_1_refs_v4_root")
PINNED_OUT_DIR_STR = str(CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out")
PINNED_PROTOCOL_V2_STR = str(CARD6_DIR / "PHASE5_CARD6_OPTION_B_ADDENDUM_PROTOCOL_V2.md")
PINNED_PROTOCOL_V2_SHA256 = "3da08c39ce08b3f4e7ce73264da5b5ef85c1d0ecb922242d8f435687b7b71f70"
DEFAULT_BATCH_ID = "PHASE5_CARD6_C6_1_POST_HOC_ADDENDUM_V7_20261231"
REPORT_FILENAME = "card6_gate3c_c6_1_post_hoc_addendum_v7_root.json"

# Cryptographically pinned upstream & prior execution anchors with exact (uid, gid, mode) expectations (§325.4 #3)
PINNED_ANCHORS: Dict[str, Tuple[Path, str, int, int, int]] = {
    "eval_v3_py": (CARD6_DIR / "eval_phase5_card6_c6_1_locked_once_v3.py", "187ee09f8497bfed332c8ca7d24e059846d3e70904d1586b9eb22775e1fd0a5f", 0, 0, 0o444),
    "eval_v3_preflight_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v3_external_ledger.json", "92d2e24361e757a4a8c3dc2ff5ab45a1d6929430eeb486991827a24d9b02aa4f", 0, 0, 0o444),
    "eval_v3_run_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v3_run_external_ledger.json", "2c14d0b31be85202285d2a62af1625ad5ae56b192b736ca850308733ff673327", 0, 0, 0o444),
    "eval_v3_lock": (CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v3.json", "c2e245bd292af714c6936b6a2a6e6fb2391a76c371fa0b66c3f0f768d388dc6e", 0, 0, 0o444),
    "eval_v4_py": (CARD6_DIR / "eval_phase5_card6_c6_1_locked_once_v4.py", "6d1a9f7a2935b173815394352b63e540facb921dfc0e004b6c4705ff1f94518c", 0, 0, 0o444),
    "eval_v4_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v4_external_ledger.json", "206314d116842ae4f193434b8341733655bbfddaf20c22802cd23c72438a2cbe", 0, 0, 0o444),
    "eval_v4_lock": (CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v4.json", "a8c76c1ccdcf7e8e44d35dbf3a5d0568226ec7d8cb9c513e46ec1f2c47d416f4", 0, 0, 0o444),
    "eval_v4_report": (CARD6_DIR / "live_gate3c_c6_1_eval_v4_out" / "card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json", "14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58", 0, 0, 0o444),
    "eval_v4_erratum_v2": (CARD6_DIR / "PHASE5_CARD6_C6_1_EVAL_V4_ERRATUM_AND_GOV_V2.md", "8c1ab2f61546312cdc3d374184f269d3e341320237009e6505ae666a59020f5c", 0, 0, 0o444),
    "blind_v4_master": (CARD6_DIR / "live_gate3b_c6_1_blind_v4_out" / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json", "4d5c6c795822074339725b3c30091657812ae3ecf4da765a54eb9079d37f4e1e", 65534, 65534, 0o444),
    "blind_audit_v3_json": (CARD6_DIR / "live_gate3b_blind_audit_v3_out" / "card6_gate3b_blind_lock_audit_v2_nobody.json", "c2cf1f90b13cbb97b92bf4987717984e80bce223bf0e83b531dab97370c2a7ae", 65534, 65534, 0o444),
    "blind_auditor_v3_py": (CARD6_DIR / "audit_phase5_card6_gate3b_blind_lock_v3.py", "dcef34059e9e3238ef1dd8969fa0497b69c231d2072aee3b09e7e39d9084a3f4", 0, 0, 0o444),
    "gate3_engine_v4_py": (CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v4.py", "3755cf0f0ef00cc5766d5a3711e6e74e4e4760875348b7d6a775c1ce768fa544", 0, 0, 0o444),
    "pilot_T09_receipt": (CARD6_DIR / "live_gate3_v4_h800_parity_pilot_T09_out" / "card6_gate3_h800_parity_pilot_T09_v3_nobody.json", "cd3f4a02d26ea32a41f14910f26e35165a26456d13e4e7ebdee2594ce811d270", 65534, 65534, 0o444),
    "dockq_worker_v2_py": (CARD6_DIR / "dockq_card6_full_iface_worker_v2.py", "5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7", 0, 0, 0o444),
    "dockq_worker_v3_py": (CARD6_DIR / "dockq_card6_full_iface_worker_v3.py", "13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2", 0, 0, 0o444),
    "dockq_library_py": (Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/lib/python3.10/site-packages/DockQ/DockQ.py"), "7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887", 0, 0, 0o644),
}

ORIG_VALID_8_TIDS: Tuple[str, ...] = ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T10")
ALL_12_TIDS: Tuple[str, ...] = tuple(f"T{i:02d}" for i in range(1, 13))
LOCKED_ARMS_4: Tuple[str, ...] = ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL")
LOCKED_SETS_2: Tuple[str, ...] = ("u", "v")
PP_REVERSED_UNEQUAL_LEN_DOCKQ_TOL = 1e-6
_RE_PP_KEY = re.compile(r"^([A-Za-z0-9]):([A-Za-z0-9])$")

_SECCOMP_INSTALLED = False


def install_kernel_seccomp_no_network() -> None:
    """
    Installs an irreversible x86_64 Linux `seccomp-BPF` filter returning `EPERM` on ANY
    `socket(AF_INET | AF_INET6 | AF_PACKET, ...)` syscall in THIS process AND EVERY child
    process across `fork`/`execve` (`§321.4 #4`), WITHOUT modifying proxy env vars!
    Also blocks Python-level `urllib.request.urlopen` / `socket.create_connection` defensively.
    """
    global _SECCOMP_INSTALLED
    if _SECCOMP_INSTALLED:
        return
    if platform.machine() != "x86_64":
        raise RuntimeError(f"ERR_UNSUPPORTED_ARCH_FOR_SECCOMP:{platform.machine()}")
    AUDIT_ARCH_X86_64 = 0xC000003E
    SYS_SOCKET = 41
    AF_INET, AF_INET6, AF_PACKET = 2, 10, 17
    SECCOMP_RET_ALLOW = 0x7FFF0000
    SECCOMP_RET_ERRNO = 0x00050000

    def _stmt(code: int, k: int, jt: int = 0, jf: int = 0) -> bytes:
        return struct.pack("HBBI", code, jt, jf, k)

    prog = b"".join([
        _stmt(0x20, 4),
        _stmt(0x15, AUDIT_ARCH_X86_64, 1, 0),
        _stmt(0x06, SECCOMP_RET_ERRNO | errno.EPERM),
        _stmt(0x20, 0),
        _stmt(0x15, SYS_SOCKET, 0, 4),
        _stmt(0x20, 16),
        _stmt(0x15, AF_INET, 3, 0),
        _stmt(0x15, AF_INET6, 2, 0),
        _stmt(0x15, AF_PACKET, 1, 0),
        _stmt(0x06, SECCOMP_RET_ALLOW),
        _stmt(0x06, SECCOMP_RET_ERRNO | errno.EPERM),
    ])
    buf = ctypes.create_string_buffer(prog)

    class _SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise RuntimeError(f"ERR_PRCTL_NO_NEW_PRIVS_FAILED:{ctypes.get_errno()}")
    fprog = _SockFprog(len(prog) // 8, ctypes.addressof(buf))
    if libc.prctl(22, 2, ctypes.byref(fprog)) != 0:  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise RuntimeError(f"ERR_PRCTL_SECCOMP_FAILED:{ctypes.get_errno()}")

    # Immediate self-verification: both IPv4 & IPv6 socket creation MUST raise PermissionError
    for fam in (socket.AF_INET, socket.AF_INET6):
        blocked = False
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
        except PermissionError:
            blocked = True
        if not blocked:
            raise RuntimeError(f"ERR_SECCOMP_SELF_CHECK_FAILED:{fam}")

    def _blocked_py(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("ERR_ADDENDUM_NETWORK_FORBIDDEN")

    socket.create_connection = _blocked_py  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_py  # type: ignore[assignment]
    _SECCOMP_INSTALLED = True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _drop_to_nobody_preexec() -> None:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)


def _assert_not_symlink_and_owner_mode(p: Path, *, exp_uid: Optional[int] = None, exp_gid: Optional[int] = None, exp_mode: Optional[int] = None) -> None:
    if p.is_symlink():
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN:{p}")
    st = os.lstat(str(p))
    if exp_uid is not None and st.st_uid != exp_uid:
        raise RuntimeError(f"ERR_OWNER_UID_MISMATCH:{p}:{st.st_uid}!={exp_uid}")
    if exp_gid is not None and st.st_gid != exp_gid:
        raise RuntimeError(f"ERR_OWNER_GID_MISMATCH:{p}:{st.st_gid}!={exp_gid}")
    if exp_mode is not None and stat.S_IMODE(st.st_mode) != exp_mode:
        raise RuntimeError(f"ERR_MODE_MISMATCH:{p}:{oct(stat.S_IMODE(st.st_mode))}!={oct(exp_mode)}")


def strict_type_and_bit_equal(a: Any, b: Any) -> bool:
    """
    Exact recursive Python type + IEEE-754 64-bit float bit equality (`§321.3 #2`):
    rejects `True == 1`, `int == float`, AND `+0.0 == -0.0`!
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return False
        return struct.pack("!d", a) == struct.pack("!d", b)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_type_and_bit_equal(a[k], b[k]) for k in a.keys())
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_type_and_bit_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def load_verified_eval_v4_helpers() -> Any:
    p, exp_sha = PINNED_ANCHORS["eval_v4_py"][:2]
    if sha256_file(p) != exp_sha:
        raise RuntimeError("ERR_EVAL_V4_HELPER_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("c6_eval_v4_helpers_frozen_v6", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_EVAL_V4_HELPER_LOAD")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c6_eval_v4_helpers_frozen_v6"] = mod
    spec.loader.exec_module(mod)

    def _blocked_fetch(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("ERR_ADDENDUM_NETWORK_FORBIDDEN")

    mod.fetch_via_clash_proxy = _blocked_fetch
    return mod


def run_dockq_worker_v3_offline(
    native_cif: Path,
    native_equiv_class: Dict[str, str],
    pred_items: Sequence[Dict[str, Any]],
    *,
    worker_path: Optional[Path] = None,
    expected_worker_sha: Optional[str] = None,
) -> Dict[str, Any]:
    wp = worker_path if worker_path is not None else PINNED_ANCHORS["dockq_worker_v3_py"][0]
    exp_wsha = expected_worker_sha if expected_worker_sha is not None else PINNED_ANCHORS["dockq_worker_v3_py"][1]
    if sha256_file(wp) != exp_wsha:
        raise RuntimeError(f"ERR_DOCKQ_WORKER_SHA_MISMATCH_{wp.name}")
    dq_lib, dq_sha = PINNED_ANCHORS["dockq_library_py"][:2]
    if sha256_file(dq_lib) != dq_sha:
        raise RuntimeError("ERR_DOCKQ_LIBRARY_SHA_MISMATCH")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    req = {
        "native_cif": str(native_cif),
        "native_chain_equiv_class": native_equiv_class,
        "pred_cifs": list(pred_items),
    }
    p = subprocess.run([DOCKQ_PY, "-I", "-B", str(wp)], input=json.dumps(req), text=True, capture_output=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"ERR_DOCKQ_WORKER_V3_FAILED_RC_{p.returncode}: {p.stderr[:300]}")
    return json.loads(p.stdout)


def _audit_pp_interfaces_strict(
    slot_label: str,
    old_pp: Any,
    new_pp: Any,
    *,
    nat_chain_order: Sequence[str],
    nat_equiv_class: Dict[str, str],
    nat_chain_lens: Dict[str, int],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Narrow, fully audited `PP` diagnostic reconciliation (`§321.3 #1` & Codex #2 `§175`):
      - Checks key format `C1:C2`, distinct chains, NO duplicate undirected pairs, IDENTICAL undirected pair set;
      - Checks every key in `new_pp` respects native `n_chains` order (`pos[c1] < pos[c2]`);
      - Same direction (`old_key == new_key`): STRICT type & IEEE-754 bit-exact equality on DockQ & fnat;
      - Reversed direction (`old_key == "b:a"`, `new_key == "a:b"`):
          * Allowed ONLY when `pos[a] < pos[b]` AND `nat_equiv_class[b] < nat_equiv_class[a]` (exact v2 class-order flip!);
          * Requires exact bit-identical `fnat`;
          * If `len(a) == len(b)`: requires exact bit-identical `DockQ` (0.0 diff);
          * If `len(a) != len(b)`: requires `|new_DockQ - old_DockQ| <= 1e-6` (pre-specified for ~1e-9 Kabsch order rounding!);
          * Records FULL un-truncated diff row (slot, keys, both values, deltas, verdict).
    """
    drifts: List[str] = []
    diffs: List[Dict[str, Any]] = []
    if not isinstance(old_pp, dict) or not isinstance(new_pp, dict):
        return [f"{slot_label}:pp_not_dict"], []

    pos = {c: idx for idx, c in enumerate(nat_chain_order)}

    def _parse(d: Dict[str, Any], side: str) -> Optional[Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]]]:
        out: Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]] = {}
        for k, v in d.items():
            if not isinstance(k, str) or not isinstance(v, dict):
                drifts.append(f"{slot_label}:pp_{side}_bad_entry:{k!r}")
                return None
            m = _RE_PP_KEY.fullmatch(k)
            if not m or m.group(1) == m.group(2):
                drifts.append(f"{slot_label}:pp_{side}_bad_key_format:{k!r}")
                return None
            c1, c2 = m.group(1), m.group(2)
            if c1 not in pos or c2 not in pos:
                drifts.append(f"{slot_label}:pp_{side}_unknown_chain:{k!r}")
                return None
            uk = (c1, c2) if pos[c1] < pos[c2] else (c2, c1)
            if uk in out:
                drifts.append(f"{slot_label}:pp_{side}_dup_undirected_pair:{uk}")
                return None
            out[uk] = (k, v)
        return out

    p_old = _parse(old_pp, "old")
    p_new = _parse(new_pp, "new")
    if p_old is None or p_new is None:
        return drifts, diffs

    if set(p_old.keys()) != set(p_new.keys()):
        drifts.append(f"{slot_label}:pp_undirected_pair_set_mismatch:old={sorted(p_old.keys())},new={sorted(p_new.keys())}")
        return drifts, diffs

    for uk in sorted(p_old.keys()):
        c_first, c_second = uk  # guaranteed pos[c_first] < pos[c_second]
        old_k, old_v = p_old[uk]
        new_k, new_v = p_new[uk]
        exp_new_k = f"{c_first}:{c_second}"
        if new_k != exp_new_k:
            drifts.append(f"{slot_label}:pp_new_key_not_native_order:{new_k}!={exp_new_k}")
            continue
        if set(old_v.keys()) != set(new_v.keys()):
            drifts.append(f"{slot_label}:pp_value_keyset_mismatch:{uk}")
            continue

        if old_k == new_k:
            if not strict_type_and_bit_equal(old_v, new_v):
                drifts.append(f"{slot_label}:pp_same_dir_value_drift:{old_k}:old={old_v},new={new_v}")
            continue

        # Reversed key: MUST be exact `c_second:c_first` AND predicted by v2 class order `cls[c_second] < cls[c_first]`!
        exp_rev_old_k = f"{c_second}:{c_first}"
        cls_flip_expected = (nat_equiv_class.get(c_second, "") < nat_equiv_class.get(c_first, ""))
        if old_k != exp_rev_old_k or not cls_flip_expected:
            drifts.append(f"{slot_label}:pp_unexpected_key_reversal:{old_k}->{new_k}:cls_flip={cls_flip_expected}")
            continue

        old_fnat, new_fnat = old_v.get("fnat"), new_v.get("fnat")
        old_dq, new_dq = old_v.get("DockQ"), new_v.get("DockQ")
        if not strict_type_and_bit_equal(old_fnat, new_fnat):
            drifts.append(f"{slot_label}:pp_reversed_fnat_drift:{old_k}->{new_k}:old={old_fnat},new={new_fnat}")
            continue
        if type(old_dq) is not float or type(new_dq) is not float or (not math.isfinite(old_dq)) or (not math.isfinite(new_dq)):
            drifts.append(f"{slot_label}:pp_reversed_nonfinite_dockq:{old_k}->{new_k}")
            continue

        delta_dq = new_dq - old_dq
        same_len = (nat_chain_lens.get(c_first) == nat_chain_lens.get(c_second))
        if same_len:
            if not strict_type_and_bit_equal(old_dq, new_dq):
                drifts.append(f"{slot_label}:pp_reversed_equal_len_dockq_drift:{old_k}->{new_k}:delta={delta_dq}")
                continue
            verdict = "EXACT_KEY_ORDER_FLIP_EQUAL_LEN_ZERO_DIFF"
        else:
            if abs(delta_dq) > PP_REVERSED_UNEQUAL_LEN_DOCKQ_TOL:
                drifts.append(f"{slot_label}:pp_reversed_unequal_len_dockq_drift_gt_tol:{old_k}->{new_k}:delta={delta_dq}")
                continue
            verdict = "EXPECTED_KEY_ORDER_FLIP_UNEQUAL_LEN_WITHIN_1E_MINUS_6" if delta_dq != 0.0 else "EXACT_KEY_ORDER_FLIP_ZERO_DIFF"

        diffs.append({
            "slot": slot_label,
            "undirected_pair": [c_first, c_second],
            "chain_lengths": [nat_chain_lens.get(c_first), nat_chain_lens.get(c_second)],
            "eval_v4_key": old_k,
            "addendum_v7_key": new_k,
            "eval_v4_DockQ": old_dq,
            "addendum_v7_DockQ": new_dq,
            "delta_DockQ": delta_dq,
            "eval_v4_fnat": old_fnat,
            "addendum_v7_fnat": new_fnat,
            "delta_fnat": (new_fnat - old_fnat) if (isinstance(old_fnat, float) and isinstance(new_fnat, float)) else None,
            "verdict": verdict,
        })

    return drifts, diffs


def reconcile_addendum_against_eval_v4(
    new_rep: Dict[str, Any],
    v4_rep: Dict[str, Any],
    *,
    nat_meta_by_tid: Dict[str, Dict[str, Any]],
    orig_valid_tids: Sequence[str] = ORIG_VALID_8_TIDS,
    all_tids: Sequence[str] = ALL_12_TIDS,
    slots_per_set: int = 5,
) -> Dict[str, Any]:
    """
    Exhaustive 480-slot 1-to-1 strict type & IEEE-754 bit-exact reconciliation (`§321.3 #1–#2`):
      - Checks exact target set, arm set, set keys (`u, v`), exact `slots_per_set` slots, `slot_idx == i`,
        `expected_perm_budget_prod_cq_fact`, `n_valid_intraclass_bijections_evaluated`;
      - Checks strict type & IEEE-754 bit equality on ALL 480 blind/J slots and ALL 320 original valid slots;
      - Applies strict narrow `_audit_pp_interfaces_strict` and retains FULL un-truncated `pp_diagnostic_key_diffs`!
    """
    drifts: List[str] = []
    pp_key_diffs_full: List[Dict[str, Any]] = []
    n_slots_reconciled_orig8 = 0
    n_slots_blind_reconciled_all12 = 0

    exp_tids = list(all_tids)
    if sorted(new_rep["per_target_evaluation"].keys()) != sorted(exp_tids):
        raise RuntimeError(f"ERR_ADDENDUM_RECONCILIATION_DRIFT:target_keys_mismatch")
    if sorted(v4_rep["per_target_evaluation"].keys()) != sorted(exp_tids):
        raise RuntimeError(f"ERR_ADDENDUM_RECONCILIATION_DRIFT:v4_target_keys_mismatch")

    orig_valid_set = set(orig_valid_tids)
    for tid in exp_tids:
        t_new = new_rep["per_target_evaluation"][tid]
        t_old = v4_rep["per_target_evaluation"][tid]
        nm = nat_meta_by_tid[tid]
        if set(t_new["arms"].keys()) != set(LOCKED_ARMS_4) or set(t_old["arms"].keys()) != set(LOCKED_ARMS_4):
            drifts.append(f"{tid}:arm_keys_mismatch")
            continue
        for ak in LOCKED_ARMS_4:
            a_new = t_new["arms"][ak]
            a_old = t_old["arms"][ak]
            if not strict_type_and_bit_equal(a_new["J_target"], a_old["J_target"]):
                drifts.append(f"{tid}:{ak}:J_target:{a_old['J_target']!r}->{a_new['J_target']!r}")
            if tid in orig_valid_set:
                for fld in ("Y_prim", "Y_raw"):
                    if not strict_type_and_bit_equal(a_new[fld], a_old[fld]):
                        drifts.append(f"{tid}:{ak}:{fld}:{a_old[fld]!r}->{a_new[fld]!r}")
            if set(a_new["sets"].keys()) != set(LOCKED_SETS_2) or set(a_old["sets"].keys()) != set(LOCKED_SETS_2):
                drifts.append(f"{tid}:{ak}:set_keys_mismatch")
                continue
            for sn in LOCKED_SETS_2:
                s_new = a_new["sets"][sn]
                s_old = a_old["sets"][sn]
                for bf in ("J", "selected_slot", "raw_unconstrained_top1_slot"):
                    if not strict_type_and_bit_equal(s_new[bf], s_old[bf]):
                        drifts.append(f"{tid}:{ak}:{sn}:{bf}:{s_old[bf]!r}->{s_new[bf]!r}")
                if tid in orig_valid_set:
                    for ef in ("Y_set", "Y_raw_set", "disposition"):
                        if not strict_type_and_bit_equal(s_new[ef], s_old[ef]):
                            drifts.append(f"{tid}:{ak}:{sn}:{ef}:{s_old[ef]!r}->{s_new[ef]!r}")
                samp_new = s_new.get("samples")
                samp_old = s_old.get("samples")
                if (not isinstance(samp_new, list)) or (not isinstance(samp_old, list)) or len(samp_new) != slots_per_set or len(samp_old) != slots_per_set:
                    drifts.append(f"{tid}:{ak}:{sn}:sample_len_mismatch:{len(samp_old) if isinstance(samp_old, list) else None}->{len(samp_new) if isinstance(samp_new, list) else None}")
                    continue
                for i in range(slots_per_set):
                    x_new = samp_new[i]
                    x_old = samp_old[i]
                    slot_lbl = f"{tid}:{ak}:{sn}:s{i}"
                    n_slots_blind_reconciled_all12 += 1
                    if not strict_type_and_bit_equal(x_new.get("slot_idx"), i) or not strict_type_and_bit_equal(x_old.get("slot_idx"), i):
                        drifts.append(f"{slot_lbl}:slot_idx_mismatch:{x_old.get('slot_idx')!r}/{x_new.get('slot_idx')!r}")
                    for bsf in ("exec_ok", "geom_feasible", "raw_rank_score", "expected_perm_budget_prod_cq_fact", "n_valid_intraclass_bijections_evaluated"):
                        if not strict_type_and_bit_equal(x_new.get(bsf), x_old.get(bsf)):
                            drifts.append(f"{slot_lbl}:{bsf}:{x_old.get(bsf)!r}->{x_new.get(bsf)!r}")
                    if tid in orig_valid_set:
                        n_slots_reconciled_orig8 += 1
                        for pf in (
                            "complete_pr_interfaces", "dockq_reason",
                            "pr_dockq_equal", "pr_fnat_equal", "pr_prec_equal",
                            "pr_irmsd_equal", "pr_lrmsd_equal",
                            "pr_interfaces", "native_to_pred_chain_map", "fold",
                        ):
                            if not strict_type_and_bit_equal(x_new.get(pf), x_old.get(pf)):
                                drifts.append(f"{slot_lbl}:{pf}_STRICT_MISMATCH")
                        pp_drifts, pp_diffs = _audit_pp_interfaces_strict(
                            slot_lbl, x_old.get("pp_interfaces"), x_new.get("pp_interfaces"),
                            nat_chain_order=nm["nat_chain_order"],
                            nat_equiv_class=nm["nat_equiv_class"],
                            nat_chain_lens=nm["nat_chain_lens"],
                        )
                        drifts.extend(pp_drifts)
                        pp_key_diffs_full.extend(pp_diffs)

    if drifts:
        raise RuntimeError(f"ERR_ADDENDUM_RECONCILIATION_DRIFT: n={len(drifts)} first={drifts[:12]}")

    return {
        "reconciliation_status": ("PR_AND_ENDPOINTS_ZERO_DRIFT_PP_WITHIN_PRESPECIFIED_1E_MINUS_6" if len(pp_key_diffs_full) > 0 else "PR_AND_ENDPOINTS_ZERO_DRIFT_ZERO_PP_DIFFS"),
        "equality_semantics": "STRICT_PYTHON_TYPE_AND_IEEE754_BIT_EXACT",
        "n_orig_valid_targets_reconciled": len(orig_valid_tids),
        "n_orig_valid_slots_reconciled": n_slots_reconciled_orig8,
        "n_total_slots_blind_and_J_reconciled": n_slots_blind_reconciled_all12,
        "n_pr_mapping_fold_selection_J_drifts": 0,
        "n_pp_diagnostic_key_diffs": len(pp_key_diffs_full),
        "pp_diagnostic_key_diffs": pp_key_diffs_full,
        "pp_reversed_unequal_len_dockq_tol": PP_REVERSED_UNEQUAL_LEN_DOCKQ_TOL,
        "pp_diagnostic_note": "Full un-truncated PP diagnostic audit (zero truncation). Pre-specified local diagnostic tolerance (|dDockQ|<=1e-6) applies ONLY to non-primary expected reversed unequal-length PP pairs with exact undirected pair set and 0-ULP fnat; same-direction PP, equal-length reversed PP, and ALL PR/mapping/fold/selection/J/endpoints require 0-ULP strict type and IEEE-754 bit equality (never claimed as all-fields zero drift when PP diffs exist).",
    }


def _verify_frozen_v4_refs_readonly(
    ev4: Any,
    refs_v4_dir: Path,
    v4_rep: Dict[str, Any],
    cohort: Dict[str, Any],
    *,
    require_root_owner: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _assert_not_symlink_and_owner_mode(
        refs_v4_dir, exp_uid=(0 if require_root_owner else None), exp_gid=(0 if require_root_owner else None), exp_mode=0o500,
    )
    v4_rfl = v4_rep["reference_fetch_ledger"]
    ref_audit: Dict[str, Any] = {}
    nat_info_by_tid: Dict[str, Any] = {}

    for tid in cohort["tids_sorted"]:
        tm = cohort["tid_to_meta"][tid]
        pdb_id = tm["pdb_id"]
        exp_rfl = v4_rfl[tid]
        if exp_rfl["pdb_id"] != pdb_id:
            raise RuntimeError(f"ERR_REF_LEDGER_PDB_MISMATCH_{tid}")

        entry_gz = refs_v4_dir / f"{pdb_id}.cif.gz"
        asm1_gz = refs_v4_dir / f"{pdb_id}-assembly1.cif.gz"
        clean_nat_cif = refs_v4_dir / f"{pdb_id}_ba1_clean.cif"
        for p in (entry_gz, asm1_gz, clean_nat_cif):
            _assert_not_symlink_and_owner_mode(
                p, exp_uid=(0 if require_root_owner else None), exp_gid=(0 if require_root_owner else None), exp_mode=0o400,
            )

        got_entry_sha = sha256_file(entry_gz)
        got_asm1_sha = sha256_file(asm1_gz)
        got_clean_sha = sha256_file(clean_nat_cif)
        if got_entry_sha != exp_rfl["entry_cif_fetch"]["sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_ENTRY_{tid}_{pdb_id}")
        if got_asm1_sha != exp_rfl["asm1_fetch"]["sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_ASM1_{tid}_{pdb_id}")
        if got_clean_sha != exp_rfl["clean_nat_cif_sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_CLEAN_{tid}_{pdb_id}")

        _epm, entry_rm = ev4.parse_cif_mod_parent_and_revisions_strict(entry_gz)
        _apm, asm1_rm = ev4.parse_cif_mod_parent_and_revisions_strict(asm1_gz)
        if asm1_rm != exp_rfl["nat_ba1_meta"]["cif_revision_meta"]:
            raise RuntimeError(f"ERR_FROZEN_REF_ASM1_REV_META_MISMATCH_{tid}_{pdb_id}")
        rev_chk = ev4.verify_cif_revision_binding_strict(
            entry_rm, expected_pdb_id=pdb_id, expected_revision_binding=tm["revision_binding"],
            asm1_rev_meta=asm1_rm,
        )
        nat_chains = ev4.extract_polymer_chains_from_cif(clean_nat_cif)
        st_nat = gemmi.read_structure(str(clean_nat_cif))
        nat_chain_order = [ch.name for ch in st_nat[0]]
        exp_chain_order = [c["clean_chain"] for c in exp_rfl["nat_ba1_meta"]["chains"]]
        if nat_chain_order != exp_chain_order:
            raise RuntimeError(f"ERR_FROZEN_REF_CHAIN_ORDER_MISMATCH_{tid}:{nat_chain_order}!={exp_chain_order}")

        bij_chk = ev4.verify_bijective_ba1_chain_assignment_strict(
            nat_chains, exp_rfl["nat_ba1_meta"]["chains"], cohort["mv_by_tid"][tid]["entities"],
        )
        if bij_chk["native_chain_equiv_class"] != exp_rfl["nat_ba1_meta"]["bijective_ba1_chain_check"]["native_chain_equiv_class"]:
            raise RuntimeError(f"ERR_FROZEN_REF_EQUIV_CLASS_MISMATCH_{tid}")

        nat_cpos: Dict[str, Optional[List[int]]] = {}
        cm_by_cid = {c["clean_chain"]: c for c in exp_rfl["nat_ba1_meta"]["chains"]}
        nat_chain_lens = {c["clean_chain"]: len(c["resolved_seq"]) for c in exp_rfl["nat_ba1_meta"]["chains"]}
        for cid, assign in bij_chk["assignments"].items():
            _, cp = ev4.resolve_exact_canonical_positions_from_label_seq(
                cm_by_cid[cid]["resolved_seq"], cm_by_cid[cid]["orig_label_seqs"], assign["canonical_seq"],
            )
            nat_cpos[cid] = cp

        ref_audit[tid] = {
            "pdb_id": pdb_id,
            "entry_cif_gz_sha256": got_entry_sha,
            "asm1_cif_gz_sha256": got_asm1_sha,
            "clean_nat_cif_sha256": got_clean_sha,
            "native_chain_order": nat_chain_order,
            "native_chain_lens": nat_chain_lens,
            "revision_binding_reverified": rev_chk["revision_binding_verified"],
            "bijective_equiv_class_reverified": True,
        }
        nat_info_by_tid[tid] = {
            "clean_nat_cif": clean_nat_cif,
            "nat_chains": nat_chains,
            "nat_chain_order": nat_chain_order,
            "nat_chain_lens": nat_chain_lens,
            "nat_equiv_class": bij_chk["native_chain_equiv_class"],
            "nat_cpos": nat_cpos,
        }

    return ref_audit, nat_info_by_tid


def verify_blind_tree_owner_mode_no_symlink(
    blind_dir: Path,
    blind_audit_json: Path,
    *,
    expected_tids: Sequence[str] = ALL_12_TIDS,
    exp_uid: Optional[int] = 65534,
    exp_gid: Optional[int] = 65534,
) -> Dict[str, Any]:
    """Verifies exact owner, permissions, and no-symlink on blind root, all 12 target subdirs, all blind files & audit JSON (§325.4 #3)."""
    _assert_not_symlink_and_owner_mode(blind_dir, exp_uid=exp_uid, exp_gid=exp_gid, exp_mode=0o555)
    _assert_not_symlink_and_owner_mode(blind_audit_json, exp_uid=exp_uid, exp_gid=exp_gid, exp_mode=0o444)
    n_dirs = 1
    n_files = 0
    seen_tids: List[str] = []
    for child in sorted(blind_dir.iterdir()):
        if child.is_symlink():
            raise RuntimeError(f"ERR_SYMLINK_IN_BLIND_TREE:{child}")
        if child.is_dir():
            _assert_not_symlink_and_owner_mode(child, exp_uid=exp_uid, exp_gid=exp_gid, exp_mode=0o555)
            seen_tids.append(child.name)
            n_dirs += 1
            for sub in sorted(child.iterdir()):
                if sub.is_symlink() or not sub.is_file():
                    raise RuntimeError(f"ERR_UNEXPECTED_NONFILE_OR_SYMLINK_IN_BLIND_TARGET:{sub}")
                _assert_not_symlink_and_owner_mode(sub, exp_uid=exp_uid, exp_gid=exp_gid, exp_mode=0o444)
                n_files += 1
        elif child.is_file():
            _assert_not_symlink_and_owner_mode(child, exp_uid=exp_uid, exp_gid=exp_gid, exp_mode=0o444)
            n_files += 1
        else:
            raise RuntimeError(f"ERR_UNEXPECTED_SPECIAL_IN_BLIND_TREE:{child}")
    if sorted(seen_tids) != sorted(expected_tids):
        raise RuntimeError(f"ERR_BLIND_TREE_TARGET_DIRS_MISMATCH:{sorted(seen_tids)}!={sorted(expected_tids)}")
    return {"blind_dirs_checked": n_dirs, "blind_files_checked": n_files, "blind_audit_checked": True}


def _copy_contrast_branch_strict(branch_name: str, cv: Any) -> Dict[str, Any]:
    """
    Losslessly validates and copies ANY contrast entry from `SOLE_PRIMARY_CONTRAST_Y_prim`,
    `secondary_binary_contrasts_Y_prim`, or `auxiliary_unconstrained_Y_raw_contrasts` across BOTH
    `cluster_equal` (CE) and `target_equal` (TE) without dropping LOCO, subgroup fields, or D_all4 (§325.2)!
    """
    if not isinstance(cv, dict):
        raise RuntimeError(f"ERR_SBS_BRANCH_NOT_DICT:{branch_name}")
    if "cluster_equal" not in cv or "target_equal" not in cv:
        raise RuntimeError(f"ERR_SBS_MISSING_CE_OR_TE:{branch_name}")
    out = json.loads(json.dumps(cv))  # deep copy guaranteeing JSON-clean immutability
    for wkey in ("cluster_equal", "target_equal"):
        wv = out[wkey]
        if not isinstance(wv, dict):
            raise RuntimeError(f"ERR_SBS_WEIGHT_BLOCK_NOT_DICT:{branch_name}:{wkey}")
        if branch_name == "standalone_2x2_interaction_D_all4":
            req = ("D_all4", "B_orig_contrib", "I_hat_cond_B_over_D4", "exact_full_cohort_range", "n_complete_4arm", "status")
        elif "subgroup" in branch_name:
            req = ("conditional_within_subgroup_renormalized", "original_cohort_unnormalized_contribution", "nine_cell_counts", "n_clusters", "n_targets")
        else:
            req = ("D", "A", "A_over_D", "exact_admissible_range", "nine_cell_counts", "leave_one_cluster_out", "status")
        missing = [k for k in req if k not in wv]
        if missing:
            raise RuntimeError(f"ERR_SBS_MISSING_REQUIRED_KEYS:{branch_name}:{wkey}:{missing}")
    return out


def extract_side_by_side_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standalone, directly testable lossless side-by-side summary extractor covering BOTH `cluster_equal` (CE)
    and `target_equal` (TE) across ALL primary, secondary `Y_prim`, auxiliary `Y_raw` (including
    `active_subgroup_G6_M1_LREL_vs_M0_LREL`, `inactive_subgroup_6_M1_LREL_vs_M0_LREL`, and
    `standalone_2x2_interaction_D_all4`), LOCO, 7-state dispositions, 5-state `J` transitions,
    slot-matched continuous deltas + valid denominators, and full `R1–R4` monitoring alarms (§325.2)!
    """
    for top_req in (
        "SOLE_PRIMARY_CONTRAST_Y_prim",
        "secondary_binary_contrasts_Y_prim",
        "auxiliary_unconstrained_Y_raw_contrasts",
        "arm_coverage_and_7state_dispositions",
        "delivery_J_transitions_5state",
        "slot_matched_paired_continuous_contrasts",
        "regression_monitoring_alarms_R1_to_R4",
    ):
        if top_req not in r or not isinstance(r[top_req], dict):
            raise RuntimeError(f"ERR_SBS_MISSING_TOP_SECTION:{top_req}")

    prim_blk = r["SOLE_PRIMARY_CONTRAST_Y_prim"]
    if "M1_LREL_vs_M0_LREL" not in prim_blk:
        raise RuntimeError("ERR_SBS_MISSING_PRIMARY_M1_LREL_VS_M0_LREL")

    sec_out = {
        ck: _copy_contrast_branch_strict(ck, cv)
        for ck, cv in sorted(r["secondary_binary_contrasts_Y_prim"].items())
    }
    aux_out = {
        ck: _copy_contrast_branch_strict(ck, cv)
        for ck, cv in sorted(r["auxiliary_unconstrained_Y_raw_contrasts"].items())
    }

    return {
        "SOLE_PRIMARY_CONTRAST_Y_prim": {
            "M1_LREL_vs_M0_LREL": _copy_contrast_branch_strict("M1_LREL_vs_M0_LREL", prim_blk["M1_LREL_vs_M0_LREL"]),
        },
        "secondary_binary_contrasts_Y_prim": sec_out,
        "auxiliary_unconstrained_Y_raw_contrasts": aux_out,
        "arm_coverage_and_7state_dispositions": json.loads(json.dumps(r["arm_coverage_and_7state_dispositions"])),
        "delivery_J_transitions_5state": json.loads(json.dumps(r["delivery_J_transitions_5state"])),
        "slot_matched_paired_continuous_contrasts": json.loads(json.dumps(r["slot_matched_paired_continuous_contrasts"])),
        "regression_monitoring_alarms_R1_to_R4": json.loads(json.dumps(r["regression_monitoring_alarms_R1_to_R4"])),
    }


def build_side_by_side_vs_eval_v4(v4_rep: Dict[str, Any], new_rep: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "eval_v4_primary_preserved": extract_side_by_side_summary(v4_rep),
        "addendum_v7_post_hoc": extract_side_by_side_summary(new_rep),
        "statistical_interpretation_disclosures": {
            "primary_receipt_hierarchy": "eval_v4 (14fc0ce3, D=2/3, admissible range [-1/3, +1/3]) remains the SOLE original locked primary receipt permanently; addendum_v7 is strictly a post-hoc evaluator-bugfix addendum proposed after observing eval_v4 and NEVER replaces or merges with eval_v4.",
            "sample_composition_caveat": "Any difference in conditional means or full-cohort R1-R4 alarm status/bounds between eval_v4 and addendum_v7 across differing valid target subsets reflects sample-composition change from newly recovered targets, NOT a change in model predictions.",
            "pp_diagnostic_tolerance_disclosure": "Strict 0-ULP type and IEEE-754 bit equality holds across all 480 blind selections/J and all 320 original valid PR/mapping/fold/endpoint slots; the <=1e-6 DockQ diagnostic tolerance applies solely to non-primary expected reversed unequal-length PP pairs (with exact undirected pair set and 0-ULP fnat) and is never claimed as all-fields zero drift.",
        },
    }


def finalize_addendum_report_and_lock(
    *,
    rep: Dict[str, Any],
    v4_rep: Dict[str, Any],
    nat_info_by_tid: Dict[str, Dict[str, Any]],
    out_dir: Path,
    lock_path: Path,
    exec_state: Dict[str, Any],
    t0: float,
    ev4: Any,
    refs_v4_dir: Optional[Path] = None,
    check_refs_post: bool = True,
    freeze_root_owner: bool = True,
    orig_valid_tids: Sequence[str] = ORIG_VALID_8_TIDS,
    all_tids: Sequence[str] = ALL_12_TIDS,
    slots_per_set: int = 5,
) -> Tuple[Dict[str, Any], str]:
    """
    Shared finalization routine executed identically by production `run_addendum_v7_locked_once` AND
    end-to-end synthetic lifecycle drills (`§325.2` & `§325.4 #3`):
      1. Full 480-slot strict reconciliation against `eval_v4`;
      2. Full lossless CE+TE side-by-side summary construction (`eval_v4` + `addendum_v7`);
      3. Record `finished_utc` and `total_addendum_wall_s` AFTER reconciliation & side-by-side succeed;
      4. Verify `refs_v4_dir` untouched (0500 0:0) if `check_refs_post`;
      5. Strict atomic write of report JSON, read-back verification (`batch_id` + exact SHA-256), freeze `0444` & `out_dir 0555`;
      6. Atomic update & freeze (`0444`) of global single-exec lock to `COMPLETED_ONCE`.
    """
    recon = reconcile_addendum_against_eval_v4(
        rep, v4_rep, nat_meta_by_tid=nat_info_by_tid,
        orig_valid_tids=orig_valid_tids, all_tids=all_tids, slots_per_set=slots_per_set,
    )
    rep["reconciliation_against_eval_v4"] = recon
    rep["side_by_side_vs_eval_v4"] = build_side_by_side_vs_eval_v4(v4_rep, rep)

    finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    wall_s = round(time.perf_counter() - t0, 3)
    rep["timestamps_utc"]["finished_utc"] = finished_utc
    rep["total_addendum_wall_s"] = wall_s

    if check_refs_post and refs_v4_dir is not None:
        _assert_not_symlink_and_owner_mode(
            refs_v4_dir,
            exp_uid=(0 if freeze_root_owner else None),
            exp_gid=(0 if freeze_root_owner else None),
            exp_mode=0o500,
        )

    out_p = out_dir / REPORT_FILENAME
    out_sha = ev4.write_json_strict_atomic(out_p, rep)
    # Mandatory strict read-back verification before freezing & marking lock COMPLETED_ONCE!
    readback_sha = sha256_file(out_p)
    if readback_sha != out_sha:
        raise RuntimeError(f"ERR_REPORT_READBACK_SHA_MISMATCH:{readback_sha}!={out_sha}")
    readback_obj = ev4.json_loads_strict(out_p.read_text(encoding="utf-8"))
    if readback_obj.get("batch_id") != exec_state["batch_id"]:
        raise RuntimeError("ERR_REPORT_READBACK_BATCH_MISMATCH")

    if freeze_root_owner and os.getuid() == 0:
        os.chown(out_p, 0, 0)
    os.chmod(out_p, 0o444)
    if freeze_root_owner and os.getuid() == 0:
        os.chown(out_dir, 0, 0)
    os.chmod(out_dir, 0o555)

    exec_state["state"] = "COMPLETED_ONCE"
    exec_state["finished_utc"] = finished_utc
    exec_state["total_addendum_wall_s"] = wall_s
    exec_state["report_sha256"] = out_sha
    exec_state["reconciliation_status"] = recon["reconciliation_status"]
    exec_state["n_pp_diagnostic_key_diffs"] = recon["n_pp_diagnostic_key_diffs"]
    ev4.atomic_replace_json_strict(lock_path, exec_state)
    if freeze_root_owner and os.getuid() == 0:
        os.chown(lock_path, 0, 0)
    os.chmod(lock_path, 0o444)
    return rep, out_sha


def run_addendum_v7_locked_once(
    blind_dir: Path,
    blind_audit_json: Path,
    refs_v4_dir: Path,
    out_dir: Path,
    batch_id: str,
    *,
    protocol_path: Path,
    expected_protocol_sha: str,
) -> Dict[str, Any]:
    if os.getuid() != 0:
        raise RuntimeError("ERR_ADDENDUM_V7_MUST_RUN_AS_ROOT")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ERR_ADDENDUM_V7_MUST_HIDE_CUDA")

    # 1. Install kernel seccomp-BPF network block BEFORE touching ANY file or spawning ANY child!
    install_kernel_seccomp_no_network()

    # 2. Pre-lock path binding: ZERO filesystem stat/lstat/resolve on `refs_v4_dir` before lock (§325.4 #2)!
    if str(refs_v4_dir) != PINNED_REFS_V4_DIR_STR:
        raise RuntimeError(f"ERR_UNBOUND_REFS_V4_DIR_STR:{refs_v4_dir}!={PINNED_REFS_V4_DIR_STR}")
    if str(protocol_path) != PINNED_PROTOCOL_V2_STR or expected_protocol_sha != PINNED_PROTOCOL_V2_SHA256:
        raise RuntimeError("ERR_UNBOUND_PROTOCOL_V2_PATH_OR_SHA")
    for p in (blind_dir, blind_audit_json, out_dir, protocol_path):
        if p.is_symlink():
            raise RuntimeError(f"ERR_SYMLINK_INPUT_FORBIDDEN:{p}")
    if str(blind_dir.resolve()) != PINNED_BLIND_DIR_STR:
        raise RuntimeError(f"ERR_UNBOUND_BLIND_DIR:{blind_dir.resolve()}!={PINNED_BLIND_DIR_STR}")
    if str(blind_audit_json.resolve()) != PINNED_BLIND_AUDIT_JSON_STR:
        raise RuntimeError(f"ERR_UNBOUND_BLIND_AUDIT:{blind_audit_json.resolve()}!={PINNED_BLIND_AUDIT_JSON_STR}")
    if str(out_dir.resolve()) != PINNED_OUT_DIR_STR:
        raise RuntimeError(f"ERR_UNBOUND_OUT_DIR:{out_dir.resolve()}!={PINNED_OUT_DIR_STR}")

    # Verify non-reference pinned anchors with exact owner & mode BEFORE lock (ZERO refs_v4_dir contact!)
    verified_shas: Dict[str, str] = {}
    for k, (p, exp, e_uid, e_gid, e_mode) in PINNED_ANCHORS.items():
        _assert_not_symlink_and_owner_mode(p, exp_uid=e_uid, exp_gid=e_gid, exp_mode=e_mode)
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"ERR_PINNED_ANCHOR_SHA_MISMATCH_{k}:{got}!={exp}")
        verified_shas[k] = got
    _assert_not_symlink_and_owner_mode(protocol_path, exp_uid=0, exp_gid=0, exp_mode=0o444)
    got_p = sha256_file(protocol_path)
    if got_p != PINNED_PROTOCOL_V2_SHA256:
        raise RuntimeError(f"ERR_PROTOCOL_SHA_MISMATCH:{got_p}!={PINNED_PROTOCOL_V2_SHA256}")
    verified_shas["protocol_v2_md"] = got_p

    # Verify complete blind tree owner/mode/no-symlink preflight (§325.4 #3)
    blind_tree_audit = verify_blind_tree_owner_mode_no_symlink(blind_dir, blind_audit_json)

    v4_lock = json.loads(PINNED_ANCHORS["eval_v4_lock"][0].read_text(encoding="utf-8"))
    if v4_lock.get("state") != "COMPLETED_ONCE" or v4_lock.get("report_sha256") != verified_shas["eval_v4_report"]:
        raise RuntimeError("ERR_EVAL_V4_LOCK_NOT_COMPLETED_ONCE")
    v4_rep = json.loads(PINNED_ANCHORS["eval_v4_report"][0].read_text(encoding="utf-8"))

    # Pre-lock structural verification of old-side side-by-side summary on real non-coord v4_rep (§325.2)!
    _ = extract_side_by_side_summary(v4_rep)

    ev4 = load_verified_eval_v4_helpers()
    cohort = ev4.load_frozen_card6_cohort_metadata_production()
    aud, _master = ev4.verify_all_pre_unseal_frozen_anchors(blind_dir, blind_audit_json, cohort)

    # 3. ACQUIRE EXCLUSIVE NON-OVERRIDABLE GLOBAL LOCK **BEFORE** ANY `refs_v4_dir` SYSCALL OR `tmp_work` (§325.4 #2)!
    this_script = Path(__file__).resolve()
    this_sha = sha256_file(this_script)
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = time.perf_counter()
    lock_path = FIXED_GLOBAL_ADDENDUM_V7_LOCK
    exec_state: Dict[str, Any] = {
        "schema": "phase5_card6_gate3c_global_addendum_v7_ledger",
        "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
        "seccomp_kernel_network_blocked": True,
        "batch_id": batch_id,
        "state": "IN_PROGRESS",
        "addendum_script_sha256": this_sha,
        "pinned_anchors_sha256": verified_shas,
        "blind_tree_preflight": blind_tree_audit,
        "paths": {"blind_dir": PINNED_BLIND_DIR_STR, "refs_v4_dir": PINNED_REFS_V4_DIR_STR, "out_dir": PINNED_OUT_DIR_STR},
        "started_utc": started_utc,
        "refs_verified_utc": None,
        "native_self_checks_verified_utc": None,
        "first_worker_call_before_utc": None,
        "first_worker_call_after_utc": None,
        "finished_utc": None,
        "completed_tids": [],
        "report_sha256": None,
    }
    ev4._acquire_and_flush_single_exec_lock(lock_path, exec_state)

    tmp_work: Optional[Path] = None
    try:
        # Step A: Lock-protected refs_v4_dir symlink/resolve/owner/mode & 36-file SHA audit!
        if refs_v4_dir.is_symlink() or str(refs_v4_dir.resolve()) != PINNED_REFS_V4_DIR_STR:
            raise RuntimeError(f"ERR_REFS_V4_DIR_SYMLINK_OR_UNBOUND:{refs_v4_dir}")
        ref_audit, nat_info_by_tid = _verify_frozen_v4_refs_readonly(ev4, refs_v4_dir, v4_rep, cohort, require_root_owner=True)
        exec_state["refs_verified_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ev4.atomic_replace_json_strict(lock_path, exec_state)

        # Step B: Native-only self-check across ALL 12 targets BEFORE any prediction scoring (§321.4 #2)!
        for tid in cohort["tids_sorted"]:
            ninf = nat_info_by_tid[tid]
            exp_t_v4 = v4_rep["per_target_evaluation"][tid]
            self_resp = run_dockq_worker_v3_offline(ninf["clean_nat_cif"], ninf["nat_equiv_class"], [])
            if (not strict_type_and_bit_equal(self_resp["native_self_check_ok"], exp_t_v4["native_self_check_ok"])) or (self_resp["expected_native_pr_interfaces"] != exp_t_v4["expected_native_pr_interfaces"]):
                raise RuntimeError(f"ERR_PRE_SCORE_NATIVE_SELF_OR_EXPECTED_PR_DRIFT_{tid}")
        exec_state["native_self_checks_verified_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ev4.atomic_replace_json_strict(lock_path, exec_state)

        # Step C: Export predictions via kernel-seccomp-inherited `nobody` child + score via `worker_v3`!
        tmp_work = Path(tempfile.mkdtemp(prefix=".c6_addv7_work_", dir="/tmp"))
        os.chmod(tmp_work, 0o755)
        ev4_script = PINNED_ANCHORS["eval_v4_py"][0]
        raw_eval_inputs_by_tid: Dict[str, Any] = {}
        expected_40_tags = {f"{ak}__{sn}__s{s_i}" for ak in LOCKED_ARMS_4 for sn in LOCKED_SETS_2 for s_i in range(5)}

        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            tm = cohort["tid_to_meta"][tid]; pdb_id = tm["pdb_id"]; cl_id = tm["cluster_id"]
            print(f"[Card6 Addendum v7 {idx:02d}/12] Score {tid} ({pdb_id}, active={tm['target_m1_ge25_active_status']})", flush=True)
            t_pred_dir = tmp_work / f"pred_{tid}"
            t_pred_dir.mkdir(mode=0o755); os.chown(t_pred_dir, 65534, 65534)
            child_env = os.environ.copy(); child_env["CUDA_VISIBLE_DEVICES"] = ""
            exp_p = subprocess.run(
                [PROTENIX_PY, "-I", "-B", str(ev4_script), "--mode", "_export_pred_cifs_nobody",
                 "--blind_dir", str(blind_dir), "--target_id", tid, "--out_dir", str(t_pred_dir)],
                preexec_fn=_drop_to_nobody_preexec, env=child_env, check=True, capture_output=True, text=True,
            )
            exp_meta = ev4.json_loads_strict(exp_p.stdout)
            pred_items = exp_meta["pred_items"]
            exported_tags = [it["tag"] for it in pred_items]
            if len(exported_tags) != 40 or len(set(exported_tags)) != 40 or set(exported_tags) != expected_40_tags:
                raise RuntimeError(f"ERR_EXPORTED_TAG_SET_MISMATCH_{tid}:n={len(exported_tags)}")
            tag_to_cif = {it["tag"]: Path(it["path"]) for it in pred_items}
            ninf = nat_info_by_tid[tid]

            if exec_state["first_worker_call_before_utc"] is None:
                exec_state["first_worker_call_before_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                ev4.atomic_replace_json_strict(lock_path, exec_state)

            dq_resp = run_dockq_worker_v3_offline(ninf["clean_nat_cif"], ninf["nat_equiv_class"], pred_items)

            if exec_state["first_worker_call_after_utc"] is None:
                exec_state["first_worker_call_after_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                ev4.atomic_replace_json_strict(lock_path, exec_state)

            exp_t_v4 = v4_rep["per_target_evaluation"][tid]
            if (not strict_type_and_bit_equal(dq_resp["native_self_check_ok"], exp_t_v4["native_self_check_ok"])) or (dq_resp["expected_native_pr_interfaces"] != exp_t_v4["expected_native_pr_interfaces"]):
                raise RuntimeError(f"ERR_NATIVE_SELF_OR_EXPECTED_PR_DRIFT_{tid}")

            dq_batch = dq_resp["results"]
            if set(dq_batch.keys()) != expected_40_tags:
                raise RuntimeError(f"ERR_WORKER_RETURNED_TAG_SET_MISMATCH_{tid}:n={len(dq_batch)}")

            trec = ev4.json_loads_strict((blind_dir / tid / f"{tid}_blind_lock_v3.json").read_text(encoding="utf-8"))
            v4_slots_map: Dict[str, Dict[str, Any]] = {}; samples_map: Dict[str, List[Dict[str, Any]]] = {}
            for ak in LOCKED_ARMS_4:
                m_tag, r_tag = ak.split("_")
                for sn in LOCKED_SETS_2:
                    grec = trec["arms"][m_tag]["sets"][sn]
                    v4_s: Dict[str, Any] = {}; s_out: List[Dict[str, Any]] = []
                    for s_i in range(5):
                        sa = grec["per_slot_audit"][s_i]
                        eok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                        geom_d = sa["raw_geom"] if r_tag == "RAW" else sa["lrel_geom"]
                        g_feas = (bool(geom_d["feasible"]) if (eok and geom_d is not None) else None)
                        tag = f"{ak}__{sn}__s{s_i}"
                        if not eok:
                            raise RuntimeError(f"ERR_UNEXPECTED_EXEC_FAIL_IN_480_BLIND_LOCK_{tid}_{tag}")
                        dq = dq_batch[tag]
                        comp = bool(dq["complete_pr_interfaces"])
                        pr_dq = ev4.safe_fp64_or_none(dq.get("pr_dockq_equal")) if comp else None
                        n2p = dq.get("native_to_pred_chain_map", {})
                        fold = ev4.compute_fold_metrics_per_chain_and_bp_v2(
                            ev4.extract_polymer_chains_from_cif(tag_to_cif[tag]), ninf["nat_chains"], n2p,
                            nat_canon_pos_by_chain=ninf["nat_cpos"],
                        ) if n2p else {
                            "prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None,
                            "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None,
                            "rna_native_3d_bp_intrachain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                            "rna_native_3d_bp_interchain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                            "per_chain": {},
                        }
                        v4_s[str(s_i)] = {"exec_ok": eok, "geom_feasible": g_feas, "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": pr_dq}
                        s_out.append({
                            "slot_idx": s_i, "exec_ok": eok, "raw_rank_score": sa["raw_rank_score"], "geom_feasible": g_feas,
                            "complete_pr_interfaces": comp, "dockq_reason": dq["reason"],
                            "expected_perm_budget_prod_cq_fact": dq.get("expected_perm_budget_prod_cq_fact"),
                            "n_valid_intraclass_bijections_evaluated": dq.get("n_valid_intraclass_bijections_evaluated"),
                            "pr_dockq_equal": pr_dq, "pr_fnat_equal": ev4.safe_fp64_or_none(dq.get("pr_fnat_equal")) if comp else None,
                            "pr_prec_equal": ev4.safe_fp64_or_none(dq.get("pr_prec_equal")) if comp else None,
                            "pr_irmsd_equal": ev4.safe_fp64_or_none(dq.get("pr_irmsd_equal")) if comp else None,
                            "pr_lrmsd_equal": ev4.safe_fp64_or_none(dq.get("pr_lrmsd_equal")) if comp else None,
                            "pr_interfaces": dq.get("pr_interfaces", {}), "pp_interfaces": dq.get("pp_interfaces", {}),
                            "native_to_pred_chain_map": dq.get("native_to_pred_chain_map", {}), "fold": fold,
                        })
                    v4_slots_map[f"{ak}_{sn}"] = v4_s; samples_map[f"{ak}_{sn}"] = s_out

            raw_eval_inputs_by_tid[tid] = {
                "target_header": {
                    "opaque_target_id": tid, "pdb_id": pdb_id, "cluster_id": cl_id,
                    "target_m1_ge25_active_status": tm["target_m1_ge25_active_status"], "total_ba1_len": tm["total_ba1_len"],
                    "weight_cluster_equal": ev4.frac_rec(ev4.Fraction(tm["weight_ce_exact"])),
                    "weight_target_equal": ev4.frac_rec(ev4.Fraction(tm["weight_te_exact"])),
                    "native_self_check_ok": dq_resp["native_self_check_ok"], "native_self_anomalies": dq_resp["native_self_anomalies"],
                    "expected_native_pr_interfaces": dq_resp["expected_native_pr_interfaces"],
                },
                "v4_slots": v4_slots_map, "samples": samples_map,
            }
            exec_state["completed_tids"].append(tid)
            ev4.atomic_replace_json_strict(lock_path, exec_state)
            shutil.rmtree(t_pred_dir, ignore_errors=True)

        # Step D: Run genuine `nobody` statistical reducer (`0a5247a7` & `0aa04420`, seccomp inherited!)
        meta_block = {
            "schema": "phase5_card6_gate3c_c6_1_post_hoc_addendum_v7",
            "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
            "seccomp_kernel_network_blocked": True,
            "original_locked_primary_receipt_preserved_untouched": verified_shas["eval_v4_report"],
            "batch_id": batch_id,
            "evaluation_state": "POST_HOC_ADDENDUM_COMPLETED_ONCE",
            "timestamps_utc": {
                "started_utc": started_utc,
                "refs_verified_utc": exec_state["refs_verified_utc"],
                "native_self_checks_verified_utc": exec_state["native_self_checks_verified_utc"],
                "first_worker_call_before_utc": exec_state["first_worker_call_before_utc"],
                "first_worker_call_after_utc": exec_state["first_worker_call_after_utc"],
                "finished_utc": None,
            },
            "total_addendum_wall_s": None,
            "gate3b_blind_audit_slot_accounting": aud["slot_accounting"],
            "permanent_disclosures": {
                **v4_rep["permanent_disclosures"],
                "post_hoc_addendum_disclosure": "Post-hoc technical addendum proposed AFTER observing partial eval_v4 (14fc0ce3, D=2/3) results & missingness pattern; fixes ONLY dockq_worker cm dict key order to native n_chains; kernel seccomp zero-network, zero GPU, zero prediction/reference changes; NEVER replaces eval_v4 primary receipt.",
            },
            "verified_frozen_anchors": {**verified_shas, "addendum_script_v7_sha256": this_sha, "global_addendum_lock_path": str(lock_path)},
            "frozen_refs_v4_readonly_audit": ref_audit,
        }
        red_dir = tmp_work / "reduce_stage"; red_dir.mkdir(mode=0o755); os.chown(red_dir, 65534, 65534)
        red_in = red_dir / "reduce_in.json"
        cohort_ser = {k: v for k, v in cohort.items() if k != "mv_by_tid"}
        red_in.write_text(ev4.json_dumps_strict({"cohort": cohort_ser, "raw_eval_inputs_by_tid": raw_eval_inputs_by_tid, "meta_block": meta_block}), encoding="utf-8")
        os.chmod(red_in, 0o444)
        red_out = red_dir / "addendum_v7_reduced.json"
        child_env = os.environ.copy(); child_env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [PROTENIX_PY, "-I", "-B", str(ev4_script), "--mode", "_reduce_stats_nobody", "--reduce_in", str(red_in), "--reduce_out", str(red_out)],
            preexec_fn=_drop_to_nobody_preexec, env=child_env, check=True, capture_output=True, text=True,
        )
        rep = ev4.json_loads_strict(red_out.read_text(encoding="utf-8"))

        # Step E-F: Shared reconciliation + lossless CE/TE side-by-side + post-recon timing + atomic read-back & freeze!
        rep, out_sha = finalize_addendum_report_and_lock(
            rep=rep,
            v4_rep=v4_rep,
            nat_info_by_tid=nat_info_by_tid,
            out_dir=out_dir,
            lock_path=lock_path,
            exec_state=exec_state,
            t0=t0,
            ev4=ev4,
            refs_v4_dir=refs_v4_dir,
            check_refs_post=True,
            freeze_root_owner=True,
        )
        print(
            f"CARD6_POST_HOC_ADDENDUM_V7_DONE sha={out_sha} wall={rep['total_addendum_wall_s']}s "
            f"recon={rep['reconciliation_against_eval_v4']['reconciliation_status']} "
            f"pp_diffs={rep['reconciliation_against_eval_v4']['n_pp_diagnostic_key_diffs']}",
            flush=True,
        )
        return rep
    except Exception as exc:
        exec_state["state"] = "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"
        exec_state["error"] = repr(exc)
        exec_state["halted_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ev4.atomic_replace_json_strict(lock_path, exec_state)
        os.chown(lock_path, 0, 0); os.chmod(lock_path, 0o444)
        raise
    finally:
        if tmp_work is not None:
            shutil.rmtree(tmp_work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("run_addendum_v7_locked_once",), required=True)
    ap.add_argument("--confirm_post_hoc_addendum_authorized", action="store_true")
    ap.add_argument("--blind_dir", required=True)
    ap.add_argument("--blind_audit_json", required=True)
    ap.add_argument("--refs_v4_dir", required=True)
    ap.add_argument("--protocol_md", required=True)
    ap.add_argument("--protocol_sha256", required=True)
    ap.add_argument("--batch_id", default=DEFAULT_BATCH_ID)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    if not args.confirm_post_hoc_addendum_authorized:
        raise RuntimeError("ERR_MISSING_CONFIRM_POST_HOC_ADDENDUM_AUTHORIZED_FLAG")
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    run_addendum_v7_locked_once(
        Path(args.blind_dir),
        Path(args.blind_audit_json),
        Path(args.refs_v4_dir),
        out_dir,
        str(args.batch_id),
        protocol_path=Path(args.protocol_md),
        expected_protocol_sha=str(args.protocol_sha256),
    )


if __name__ == "__main__":
    main()
