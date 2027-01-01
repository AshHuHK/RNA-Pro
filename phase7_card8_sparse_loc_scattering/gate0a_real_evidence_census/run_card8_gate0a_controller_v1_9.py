#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A V1.3`) Trusted Outer Controller & 27-Test
Offline Synthetic-Fixture Adversarial Self-Test Suite (`run_card8_gate0a_controller_v1_9.py`).

Closes 100% of Codex #1 (§389–§399) & Codex #2 (§227–§237):
  - Pure-stdlib bootstrap + irreversible kernel `seccomp-BPF EPERM` in `--mode offline_ut`;
  - `--mode live_metadata_only` fails closed BEFORE lock creation in `RC7`
    (`ERR_LIVE_GATE0A_RC7_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`);
  - Hardened once-only ledger verifying BOTH external manifests' FULL CONTENT CONSTRAINTS on disk
    BEFORE `START_LOCK` (`historical_80_manifest`: exact 80 unique canonical PDBs, zero `9U47`,
    non-empty entity maps; `local_assets_manifest`: all 5 pinned assets with valid 64-hex SHA-256),
    AND verifying FULL-PAYLOAD receipt conservation (5-source fetch counts/unique keys, 4 local step
    receipts, full census `4x4` registry/strata/primary-R2/worklist conservation, strict non-negative
    ints, and explicit distinction between `COMPLETED_PROVEN_SCIENTIFIC_STOP`, `COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD`, `COMPLETED_ELIGIBLE_PRELOCK`,
    and `FAILED_RETRIEVAL_OR_LOCAL_STEP`)!
  - 27 comprehensive pure-synthetic offline tests (`u1..u27`) covering EVERY Codex #1 `§393` &
    Codex #2 `§231` counterexample + positive path with 3x cold-start cross-UID bit-exactness!
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import errno
import hashlib
import http.client
import io
import json
import os
import platform
import shutil
import socket
import stat
import sys
import inspect
import subprocess
import time
import tempfile
import traceback
import urllib.error
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
PARENT_CARD8_DIR = THIS_DIR.parent
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
OFFICIAL_ANNEX_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_9.md").resolve()
DEV_ANNEX_DEFAULT_PATH = (THIS_DIR / "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_9.md").resolve()

LIVE_START_LOCK_NAME = "LIVE_GATE0A_START_LOCK.json"
LIVE_TERMINAL_STATE_NAME = "LIVE_GATE0A_TERMINAL_STATE.json"
LIVE_FAILURE_RECEIPT_NAME = "LIVE_GATE0A_FAILURE_RECEIPT.json"

LIVE_MANIFEST_SCHEMA = "phase7_card8_gate0a_live_manifest_v1_9"
LIVE_RECEIPT_SCHEMA = "phase7_card8_gate0a_live_receipt_v1_9"
SASBDB_REQUIRED_SCOPE = "RNA_MOLECULAR_TYPE_UNION_RCSB_RELATED"
HISTORICAL_80_MANIFEST_SCHEMA = "phase7_card8_gate0a_historical80_manifest_v1_0"
LOCAL_ASSETS_MANIFEST_SCHEMA = "phase7_card8_gate0a_local_assets_manifest_v1_0"
REQUIRED_BOUND_FILE_KEYS: Tuple[str, ...] = ("prelock", "stage2_report", "annex", "power", "registry", "census", "controller")
REQUIRED_LOCAL_ASSET_KEYS: Tuple[str, ...] = ("nodes_dmp", "mmseqs_bin", "cmscan_bin", "rfam_cm_14_9", "protenix_ccd")
REQUIRED_RFAM_INDEX_KEYS: Tuple[str, ...] = ("Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p")
REQUIRED_H80_LEDGER_KEYS: Tuple[str, ...] = (
    "exposed56_v4", "card5_gate1_v6", "card6_gate2_step2a_v5", "card7b_gate1_v7_historical80_accounting_only",
)
REQUIRED_FIVE_SOURCES: Tuple[str, ...] = ("RCSB_SEARCH", "RCSB_GRAPHQL", "SASBDB", "BMRB", "EuropePMC")
REQUIRED_LOCAL_STEPS: Tuple[str, ...] = ("taxonomy_nodes_dmp", "mmseqs_protein_graph", "cmscan_rfam_14_9", "ba1_ccd_accounting")
ALLOWED_SOURCE_STATUSES = frozenset({"COMPLETE", "COMPLETE_ZERO", "COMPLETE_HITS", "TRUNCATED_PAGE_CAP", "NOT_QUERIED", "FAILED"})
COMPLETE_SOURCE_STATUSES = frozenset({"COMPLETE", "COMPLETE_ZERO", "COMPLETE_HITS"})
ALLOWED_RUN_OUTCOMES = frozenset({
    "COMPLETED_PROVEN_SCIENTIFIC_STOP",
    "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD",
    "COMPLETED_ELIGIBLE_PRELOCK",
    "FAILED_RETRIEVAL_OR_LOCAL_STEP",
})
REQUIRED_FRAMEWORK_SOURCES: Tuple[str, ...] = ("RCSB_SEARCH", "RCSB_GRAPHQL")

# Pure-Stdlib Canonical JSON, Strict No-Dup Parser, & Seccomp-BPF Deny
# ============================================================================

def _stdlib_canonical_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _stdlib_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stdlib_load_json_strict_no_dup(raw: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_JSON_DUPLICATE_KEY:{k!r}")
            out[k] = v
        return out

    def _reject_const(s: str) -> Any:
        raise ValueError(f"ERR_JSON_NONFINITE_CONST:{s!r}")

    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_no_dup, parse_constant=_reject_const)


def _stdlib_verify_bootstrap_env(mode: str) -> Dict[str, Any]:
    real_exe = os.path.realpath(sys.executable)
    if real_exe != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(f"ERR_BAD_PYTHON_EXECUTABLE:actual={real_exe},expected={PROTENIX_PY}")
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        raise RuntimeError(f"ERR_BAD_PYTHON_FLAGS:isolated={sys.flags.isolated},dont_write_bytecode={sys.flags.dont_write_bytecode}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(f"ERR_CUDA_NOT_HIDDEN:CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(k) != "1":
            raise RuntimeError(f"ERR_THREAD_ENV_NOT_ONE:{k}={os.environ.get(k)!r}")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise RuntimeError("ERR_HF_HUB_OFFLINE_NOT_ONE")
    uid, euid, gid, egid = os.getuid(), os.geteuid(), os.getgid(), os.getegid()
    groups = sorted(os.getgroups())
    if (uid, euid, gid, egid) == (0, 0, 0, 0):
        role = "root_controller"
    elif (uid, euid, gid, egid) == (65534, 65534, 65534, 65534) and groups == []:
        role = "unprivileged_nobody"
    else:
        raise RuntimeError(f"ERR_UNEXPECTED_UID_IDENTITY:uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}")
    return {
        "mode": mode, "python_executable": real_exe, "python_version": sys.version.split()[0],
        "platform": platform.platform(), "role": role, "uid": uid, "euid": euid, "gid": gid, "egid": egid,
        "groups": groups, "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
    }


def _stdlib_install_seccomp_deny() -> Dict[str, Any]:
    lib = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int

    SCMP_ACT_ALLOW = 0x7FFF0000
    SCMP_ACT_ERRNO_EPERM = 0x00050000 | errno.EPERM
    ctx = lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:
        raise RuntimeError("ERR_SECCOMP_INIT_FAILED")
    denied: List[str] = []
    try:
        for name in ("socket", "connect", "sendto", "sendmsg", "sendmmsg", "io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr >= 0:
                rc = lib.seccomp_rule_add(ctx, SCMP_ACT_ERRNO_EPERM, nr, 0)
                if rc != 0:
                    raise RuntimeError(f"ERR_SECCOMP_RULE_ADD:{name}:rc={rc}")
                denied.append(name)
        rc = lib.seccomp_load(ctx)
        if rc != 0:
            raise RuntimeError(f"ERR_SECCOMP_LOAD_FAILED:rc={rc}")
    finally:
        lib.seccomp_release(ctx)

    probes: Dict[str, Any] = {}
    for label, fam in (("AF_INET", socket.AF_INET), ("AF_INET6", socket.AF_INET6)):
        try:
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.close()
            probes[label] = {"blocked_eperm": False, "errno": None}
        except OSError as exc:
            probes[label] = {"blocked_eperm": (exc.errno == errno.EPERM), "errno": exc.errno}
    if not all(v["blocked_eperm"] for v in probes.values()):
        raise RuntimeError(f"ERR_SECCOMP_PROBE_FAILED:{probes}")
    return {"installed": True, "denied_syscalls": denied, "probes": probes}


# ============================================================================
# Hardened Pre-Consumption Once-Only Live Ledger (`Codex #1 §391.6`)
# ============================================================================

def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(str(d), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_immutable_excl_json(path: Path, obj: Dict[str, Any]) -> str:
    raw = _stdlib_canonical_bytes(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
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
    _fsync_dir(path.parent)
    if path.read_bytes() != raw:
        raise RuntimeError(f"ERR_IMMUTABLE_READBACK_MISMATCH:{path}")
    return hashlib.sha256(raw).hexdigest()


def _check_raw_not_symlink(path: Path) -> None:
    try:
        st = path.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN:{path}")


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _check_frozen_0444_root(path: Path, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    _check_raw_not_symlink(path)
    if not path.is_file():
        raise RuntimeError(f"ERR_MISSING_FROZEN_FILE:{path}")
    st = path.lstat()
    mode = stat.S_IMODE(st.st_mode)
    sha = _stdlib_sha256_file(path)
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"ERR_SHA_MISMATCH:{path}:{sha}!={expected_sha}")
    if mode != 0o444 or (st.st_uid, st.st_gid) != (0, 0):
        raise RuntimeError(f"ERR_NOT_FROZEN_0444_0_0:{path}:mode={oct(mode)},uid={st.st_uid},gid={st.st_gid}")
    return {"path": str(path), "bytes": st.st_size, "mode": oct(mode), "uid": st.st_uid, "gid": st.st_gid, "sha256": sha}




def _stdlib_strict_nonneg_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise RuntimeError(f"ERR_LEDGER_NONNEG_INT_REQUIRED:{name}={val!r}")
    return val


def _stdlib_validate_asset_rec_v1_0(info: Any, label: str, *, verify_on_disk: bool = False) -> Dict[str, Any]:
    if not isinstance(info, dict):
        raise RuntimeError(f"ERR_LOCAL_ASSET_NOT_DICT:{label}")
    p = info.get("path")
    sha = info.get("sha256")
    ver = info.get("version")
    nb = info.get("bytes")
    if not isinstance(p, str) or not p.strip():
        raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_PATH:{label}")
    if not _is_sha256_hex(sha):
        raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_SHA:{label}")
    if not isinstance(ver, str) or not ver.strip():
        raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_VERSION:{label}")
    if not isinstance(nb, int) or isinstance(nb, bool) or nb <= 0:
        raise RuntimeError(f"ERR_LOCAL_ASSET_BAD_BYTES:{label}:{nb!r}")
    rec = {"path": p.strip(), "sha256": sha, "version": ver.strip(), "bytes": nb}
    if verify_on_disk:
        fp = Path(rec["path"])
        if not fp.is_file():
            raise RuntimeError(f"ERR_LOCAL_ASSET_DISK_MISSING:{label}:{fp}")
        st = fp.stat()
        if int(st.st_size) != nb:
            raise RuntimeError(f"ERR_LOCAL_ASSET_DISK_BYTES_MISMATCH:{label}:disk={st.st_size},expected={nb}")
        act = _stdlib_sha256_file(fp)
        if act != sha:
            raise RuntimeError(f"ERR_LOCAL_ASSET_DISK_SHA_MISMATCH:{label}:disk={act},expected={sha}")
    return rec


def _stdlib_validate_external_manifests_content(
    la_obj: Any,
    h80_obj: Any,
    *,
    verify_disk_assets: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Pure-stdlib content validation of BOTH external manifests BEFORE START_LOCK (`Codex #1 §393.6 & §403.3 #2`):
      - All 5 primary local assets + 4 Rfam index files + Rfam provenance ledger (`path`, `version`, `bytes`, `sha256`),
        plus optional full on-disk byte/SHA-256 verification before live `START_LOCK`;
      - Exact 80 unique canonical historical PDB IDs (zero `9U47`), 1:1 `entry_to_protein_entities` <->
        `entity_to_prot_seq_sha256`, and all 4 frozen source ledgers!
    """
    # 1. local_assets_manifest
    if not isinstance(la_obj, dict) or la_obj.get("schema") != LOCAL_ASSETS_MANIFEST_SCHEMA:
        raise RuntimeError("ERR_LOCAL_ASSETS_MANIFEST_BAD_SCHEMA")
    assets = la_obj.get("assets")
    if not isinstance(assets, dict):
        raise RuntimeError("ERR_LOCAL_ASSETS_MANIFEST_MISSING_ASSETS")
    validated_assets: Dict[str, Dict[str, Any]] = {
        k: _stdlib_validate_asset_rec_v1_0(assets.get(k), f"assets.{k}", verify_on_disk=verify_disk_assets)
        for k in REQUIRED_LOCAL_ASSET_KEYS
    }
    rfam_idx_raw = la_obj.get("rfam_cm_index_files")
    if not isinstance(rfam_idx_raw, dict):
        raise RuntimeError("ERR_LOCAL_ASSETS_MISSING_RFAM_INDEX_FILES")
    validated_rfam_idx = {
        k: _stdlib_validate_asset_rec_v1_0(rfam_idx_raw.get(k), f"rfam_cm_index_files.{k}", verify_on_disk=verify_disk_assets)
        for k in REQUIRED_RFAM_INDEX_KEYS
    }
    validated_rfam_ledger = _stdlib_validate_asset_rec_v1_0(
        la_obj.get("rfam_provenance_ledger"), "rfam_provenance_ledger", verify_on_disk=verify_disk_assets,
    )

    # 2. historical_80_manifest (EXACT 80 unique canonical IDs, zero 9U47, 1:1 entity<->seq_sha256, 4 source ledgers!)
    if not isinstance(h80_obj, dict) or h80_obj.get("schema") != HISTORICAL_80_MANIFEST_SCHEMA:
        raise RuntimeError("ERR_HISTORICAL80_MANIFEST_BAD_SCHEMA")
    raw_ids = h80_obj.get("historical_80_pdb_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) != 80:
        raise RuntimeError(f"ERR_HISTORICAL80_COUNT_NOT_80:{len(raw_ids) if isinstance(raw_ids, list) else None}")
    norm_ids = [str(x).strip().upper() for x in raw_ids if isinstance(x, str) and str(x).strip()]
    if len(norm_ids) != 80 or len(set(norm_ids)) != 80:
        raise RuntimeError("ERR_HISTORICAL80_NONUNIQUE_OR_BAD_IDS")
    if "9U47" in set(norm_ids):
        raise RuntimeError("ERR_HISTORICAL80_CONTAINS_9U47")
    ent_raw = h80_obj.get("entry_to_protein_entities")
    if not isinstance(ent_raw, dict):
        raise RuntimeError("ERR_HISTORICAL80_MISSING_ENTITY_MAP")
    canon_ent: Dict[str, List[str]] = {}
    for rk, rv in ent_raw.items():
        if not isinstance(rk, str) or not rk.strip():
            raise RuntimeError("ERR_HISTORICAL80_BAD_ENTITY_KEY")
        ck = rk.strip().upper()
        if ck in canon_ent:
            raise RuntimeError(f"ERR_HISTORICAL80_ALIAS_COLLISION:{ck}")
        if not isinstance(rv, list):
            raise RuntimeError(f"ERR_HISTORICAL80_ENTITY_VAL_NOT_LIST:{ck}")
        cleaned = sorted({str(x).strip().upper() for x in rv if isinstance(x, str) and x.strip()})
        canon_ent[ck] = cleaned
    if set(canon_ent.keys()) != set(norm_ids):
        raise RuntimeError("ERR_HISTORICAL80_ENTITY_MAP_DOMAIN_MISMATCH")
    for pid in norm_ids:
        if len(canon_ent.get(pid, [])) == 0:
            raise RuntimeError(f"ERR_HISTORICAL80_MISSING_OR_EMPTY_ENTITIES:{pid}")
    seq_shas_raw = h80_obj.get("entity_to_prot_seq_sha256")
    if not isinstance(seq_shas_raw, dict):
        raise RuntimeError("ERR_HISTORICAL80_MISSING_SEQ_SHA256_MAP")
    canon_seq_shas: Dict[str, str] = {}
    for rk, rv in seq_shas_raw.items():
        if not isinstance(rk, str) or not rk.strip():
            raise RuntimeError("ERR_HISTORICAL80_BAD_SEQ_KEY")
        ck = rk.strip().upper()
        if ck in canon_seq_shas:
            raise RuntimeError(f"ERR_HISTORICAL80_SEQ_KEY_COLLISION:{ck}")
        if not _is_sha256_hex(rv):
            raise RuntimeError(f"ERR_HISTORICAL80_BAD_SEQ_SHA256:{ck}")
        canon_seq_shas[ck] = rv
    expected_eks = sorted(ek for eks in canon_ent.values() for ek in eks)
    if sorted(canon_seq_shas.keys()) != expected_eks:
        raise RuntimeError("ERR_HISTORICAL80_SEQ_SHA256_DOMAIN_MISMATCH")
    ledgers_raw = h80_obj.get("source_ledgers")
    if not isinstance(ledgers_raw, dict):
        raise RuntimeError("ERR_HISTORICAL80_MISSING_SOURCE_LEDGERS")
    validated_ledgers = {
        k: _stdlib_validate_asset_rec_v1_0(ledgers_raw.get(k), f"source_ledgers.{k}", verify_on_disk=False)
        for k in REQUIRED_H80_LEDGER_KEYS
    }
    return validated_assets, {
        "n_historical": 80,
        "historical_ids": sorted(norm_ids),
        "entry_to_protein_entities": dict(sorted(canon_ent.items())),
        "entity_to_prot_seq_sha256": dict(sorted(canon_seq_shas.items())),
        "rfam_cm_index_files": validated_rfam_idx,
        "rfam_provenance_ledger": validated_rfam_ledger,
        "source_ledgers": validated_ledgers,
    }


def verify_live_preconditions_and_acquire_lock(
    *,
    lock_dir: Path,
    out_path: Path,
    annex_path: Path,
    manifest_path: Path,
    ctrl_env: Dict[str, Any],
    expected_bound_paths: Optional[Dict[str, Path]] = None,
    require_root_0444_check: bool = True,
    verify_disk_assets: bool = False,
    auth_record: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate ALL live preconditions — including ON-DISK existence, digest, strict JSON, AND full
    content constraints of BOTH external manifests (`local_assets_manifest` & `historical_80_manifest`) —
    BEFORE creating `START_LOCK` (`Codex #1 §393.6`).
    """
    res_lock = lock_dir.resolve()
    res_out = out_path.resolve()
    if not res_lock.is_dir():
        raise RuntimeError(f"ERR_LOCK_DIR_MISSING:{res_lock}")
    if res_out.exists() or res_out.is_symlink():
        raise RuntimeError(f"ERR_OUT_PATH_ALREADY_EXISTS:{res_out}")

    start_lock_path = res_lock / LIVE_START_LOCK_NAME
    terminal_state_path = res_lock / LIVE_TERMINAL_STATE_NAME
    failure_receipt_path = res_lock / LIVE_FAILURE_RECEIPT_NAME
    for p in (start_lock_path, terminal_state_path, failure_receipt_path):
        if p.exists() or p.is_symlink():
            raise RuntimeError(f"ERR_ONCE_ONLY_LOCK_ALREADY_CONSUMED:{p}")

    bound_paths = expected_bound_paths or {
        "prelock": PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md",
        "stage2_report": PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md",
        "annex": annex_path,
        "power": THIS_DIR / "card8_gate0a_power_v1_9.py",
        "registry": THIS_DIR / "card8_gate0a_registry_v1_9.py",
        "census": THIS_DIR / "card8_gate0a_census_v1_9.py",
        "controller": THIS_DIR / "run_card8_gate0a_controller_v1_9.py",
    }

    _check_raw_not_symlink(manifest_path)
    if require_root_0444_check:
        man_info = _check_frozen_0444_root(manifest_path)
    else:
        if not manifest_path.is_file():
            raise RuntimeError(f"ERR_MISSING_MANIFEST:{manifest_path}")
        man_info = {"path": str(manifest_path), "sha256": _stdlib_sha256_file(manifest_path)}

    man_obj = _stdlib_load_json_strict_no_dup(manifest_path.read_bytes())
    if not isinstance(man_obj, dict) or man_obj.get("schema") != LIVE_MANIFEST_SCHEMA:
        raise RuntimeError(f"ERR_BAD_LIVE_MANIFEST_SCHEMA:{man_obj.get('schema') if isinstance(man_obj, dict) else None}")
    if "manifest_sha256" in man_obj:
        raise RuntimeError("ERR_LIVE_MANIFEST_SELF_REFERENCE_FORBIDDEN")
    if man_obj.get("dedicated_lock_dir") is not None:
        if res_lock != Path(str(man_obj["dedicated_lock_dir"])).resolve():
            raise RuntimeError(f"ERR_LIVE_MANIFEST_LOCK_DIR_MISMATCH:{res_lock}!={man_obj['dedicated_lock_dir']}")
    if man_obj.get("dedicated_out_json") is not None:
        if res_out != Path(str(man_obj["dedicated_out_json"])).resolve():
            raise RuntimeError(f"ERR_LIVE_MANIFEST_OUT_JSON_MISMATCH:{res_out}!={man_obj['dedicated_out_json']}")

    for req_field in (
        "run_id", "snapshot_date_iso", "authorized_capture_date_iso", "approval_ref", "budgets",
        "local_assets_manifest_path", "local_assets_manifest_sha256",
        "historical_80_manifest_path", "historical_80_manifest_sha256",
    ):
        if not man_obj.get(req_field):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_MISSING_FIELD:{req_field}")

    buds = man_obj["budgets"]
    if not isinstance(buds, dict):
        raise RuntimeError("ERR_LIVE_MANIFEST_BUDGETS_NOT_DICT")
    for bk_b in ("max_total_requests", "max_wall_s"):
        bv = buds.get(bk_b)
        if not isinstance(bv, (int, float)) or isinstance(bv, bool) or bv <= 0:
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_BUDGET:{bk_b}={bv!r}")

    ref_manifests: Dict[str, Any] = {}
    parsed_refs: Dict[str, Any] = {}
    for label, p_key, sha_key in (
        ("local_assets", "local_assets_manifest_path", "local_assets_manifest_sha256"),
        ("historical_80", "historical_80_manifest_path", "historical_80_manifest_sha256"),
    ):
        exp_s = man_obj[sha_key]
        if not _is_sha256_hex(exp_s):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_REF_SHA:{sha_key}")
        rp = Path(str(man_obj[p_key]))
        _check_raw_not_symlink(rp)
        if require_root_0444_check:
            ref_manifests[label] = _check_frozen_0444_root(rp, exp_s)
        else:
            if not rp.is_file():
                raise RuntimeError(f"ERR_MISSING_REF_MANIFEST:{rp}")
            act = _stdlib_sha256_file(rp)
            if act != exp_s:
                raise RuntimeError(f"ERR_REF_MANIFEST_SHA_MISMATCH:{label}:{act}!={exp_s}")
            ref_manifests[label] = {"path": str(rp), "sha256": act}
        parsed_refs[label] = _stdlib_load_json_strict_no_dup(rp.read_bytes())

    validated_assets, validated_h80 = _stdlib_validate_external_manifests_content(
        parsed_refs["local_assets"], parsed_refs["historical_80"],
        verify_disk_assets=verify_disk_assets,
    )

    files_sha = man_obj.get("files_sha256")
    if not isinstance(files_sha, dict) or set(files_sha.keys()) != set(REQUIRED_BOUND_FILE_KEYS):
        raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_KEYS:{list(files_sha.keys()) if isinstance(files_sha, dict) else None}")

    bound_records: Dict[str, Any] = {}
    for bk in REQUIRED_BOUND_FILE_KEYS:
        val = files_sha[bk]
        if not _is_sha256_hex(val):
            raise RuntimeError(f"ERR_LIVE_MANIFEST_BAD_SHA_HEX:{bk}:{val!r}")
        if require_root_0444_check:
            bound_records[bk] = _check_frozen_0444_root(bound_paths[bk], val)
        else:
            actual = _stdlib_sha256_file(bound_paths[bk])
            if actual != val:
                raise RuntimeError(f"ERR_SHA_MISMATCH:{bound_paths[bk]}:{actual}!={val}")
            bound_records[bk] = {"path": str(bound_paths[bk]), "sha256": actual}

    start_lock_sha = _write_immutable_excl_json(
        start_lock_path,
        {
            "state": "STARTED",
            "run_id": man_obj["run_id"],
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "out_json": str(res_out),
            "snapshot_date_iso": man_obj["snapshot_date_iso"],
            "authorized_capture_date_iso": man_obj["authorized_capture_date_iso"],
            "approval_ref": man_obj["approval_ref"],
            "auth_record": auth_record,
            "budgets": buds,
            "manifest_info": man_info,
            "referenced_manifests": ref_manifests,
            "bound_files": bound_records,
            "controller_env": ctrl_env,
        },
    )
    return {
        "run_id": man_obj["run_id"],
        "start_lock_path": start_lock_path,
        "start_lock_sha256": start_lock_sha,
        "terminal_state_path": terminal_state_path,
        "failure_receipt_path": failure_receipt_path,
        "manifest_info": man_info,
        "referenced_manifests": ref_manifests,
        "validated_local_assets": validated_assets,
        "validated_h80": validated_h80,
        "bound_records": bound_records,
        "budgets": buds,
        "manifest_obj": man_obj,
        "auth_record": auth_record,
    }



def _verify_live_receipt_before_terminal_pass(
    out_path: Path,
    *,
    lc_state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    FULL-PAYLOAD itemized-recomputation conservation audit (`Codex #1 §395.4`, `Codex #2 §233 #1–#2`):
      - Recomputes `raw_entry_ids_sha256` from `in_frame_records ∪ out_of_frame_excluded` and enforces
        BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`) count/key conservation (`uc == rc == n_tot`,
        optional `unique_keys`/`unique_keys_sha256` equality — NEVER forcing auxiliary sources to equal `n_tot`);
      - Recomputes `4×4` matrix, `nested_verified_summary`, `R1..R4` unexposed/exposed/unknown counts,
        method counts, and worklist `counts_by_kind` directly from itemized records;
      - Enforces 4 mutually exclusive `run_outcome` classes:
          * `FAILED_RETRIEVAL_OR_LOCAL_STEP` -> `COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE`
          * `COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD` -> `COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN`
          * `COMPLETED_PROVEN_SCIENTIFIC_STOP` -> `COMPLETED_ONCE_VERIFIED`
          * `COMPLETED_ELIGIBLE_PRELOCK` -> `COMPLETED_ONCE_VERIFIED`
        NEVER conflating incomplete per-entry/aux/graph coverage or unproven holds with proven scientific stops!
    """
    if not out_path.is_file():
        raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_AFTER_RC0:{out_path}")
    st = out_path.lstat()
    if stat.S_IMODE(st.st_mode) != 0o444:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_NOT_0444:{oct(stat.S_IMODE(st.st_mode))}")
    raw = out_path.read_bytes()
    obj = _stdlib_load_json_strict_no_dup(raw)
    if not isinstance(obj, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_NOT_DICT")
    det = obj.get("deterministic_payload")
    if not isinstance(det, dict) or det.get("schema") != LIVE_RECEIPT_SCHEMA:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_SCHEMA:{det.get('schema') if isinstance(det, dict) else None}")
    recomputed = hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()
    if obj.get("det_payload_sha256") != recomputed:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_DET_SHA_MISMATCH:{obj.get('det_payload_sha256')}!={recomputed}")

    if det.get("run_id") != lc_state["run_id"] or det.get("manifest_sha256") != lc_state["manifest_info"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_RUN_ID_OR_MANIFEST_MISMATCH")
    if det.get("local_assets_manifest_sha256") != lc_state["referenced_manifests"]["local_assets"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_LOCAL_ASSETS_SHA_MISMATCH")
    if det.get("historical_80_manifest_sha256") != lc_state["referenced_manifests"]["historical_80"]["sha256"]:
        raise RuntimeError("ERR_LIVE_RECEIPT_HISTORICAL80_SHA_MISMATCH")

    # 1. Full census payload & itemized record recomputation (`#1 §395.4`)
    census = det.get("census_payload")
    if not isinstance(census, dict) or census.get("schema") != "phase7_card8_gate0a_census_v1_9":
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_OR_BAD_CENSUS_PAYLOAD")
    rcl = census.get("retrieval_completeness_ledger")
    reg = census.get("cartesian_registry")
    strata_r = census.get("stratified_by_deexposure_rule_R1_to_R4")
    strata_m = census.get("stratified_by_method")
    wl = census.get("bounded_unresolved_adjudication_worklist")
    if not all(isinstance(x, dict) for x in (rcl, reg, strata_r, strata_m, wl)):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_CORE_SECTIONS")

    n_tot = _stdlib_strict_nonneg_int(reg.get("n_total_entries_input"), "n_total_entries_input")
    n_in = _stdlib_strict_nonneg_int(reg.get("n_in_frame_entries"), "n_in_frame_entries")
    n_out = _stdlib_strict_nonneg_int(reg.get("n_out_of_frame_excluded"), "n_out_of_frame_excluded")
    if n_in + n_out != n_tot:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_ENTRY_CONSERVATION:{n_in}+{n_out}!={n_tot}")
    in_recs = reg.get("in_frame_records")
    out_recs = reg.get("out_of_frame_excluded")
    if not isinstance(in_recs, list) or len(in_recs) != n_in:
        raise RuntimeError("ERR_LIVE_RECEIPT_IN_FRAME_LIST_MISMATCH")
    if not isinstance(out_recs, list) or len(out_recs) != n_out:
        raise RuntimeError("ERR_LIVE_RECEIPT_OUT_OF_FRAME_LIST_MISMATCH")
    uniq_in_ids = {str(r.get("entry_id", "")).strip().upper() for r in in_recs if isinstance(r, dict) and r.get("entry_id")}
    uniq_out_ids = {str(r.get("entry_id", "")).strip().upper() for r in out_recs if isinstance(r, dict) and r.get("entry_id")}
    if len(uniq_in_ids) != n_in or len(uniq_out_ids) != n_out or (uniq_in_ids & uniq_out_ids):
        raise RuntimeError("ERR_LIVE_RECEIPT_UNIQUE_ENTRY_IDS_MISMATCH")
    all_raw_sorted = sorted(uniq_in_ids | uniq_out_ids)
    if len(all_raw_sorted) != n_tot:
        raise RuntimeError("ERR_LIVE_RECEIPT_ALL_RAW_IDS_LEN_MISMATCH")
    recomputed_raw_ids_sha = hashlib.sha256(_stdlib_canonical_bytes(all_raw_sorted)).hexdigest()
    if rcl.get("n_raw_entries_reconciled") != n_tot or rcl.get("raw_entry_ids_sha256") != recomputed_raw_ids_sha:
        raise RuntimeError("ERR_LIVE_RECEIPT_RAW_IDS_SHA_MISMATCH_LEDGER")

    # 1a. Mutually exclusive per-ID disposition & per-row OOF cross-verification (`Gate 0A V1.9`, `#1 §439.3 #3`, `#2 §269 #1`)
    disp_sum = census.get("per_id_mutually_exclusive_disposition_summary")
    if not isinstance(disp_sum, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_PER_ID_DISPOSITION_SUMMARY")
    recomp_oof_proto = 0
    recomp_oof_parse = 0
    recomp_outside_total = 0
    recomp_outside_by_m: Dict[str, int] = {}
    for orec in out_recs:
        if not isinstance(orec, dict):
            raise RuntimeError("ERR_LIVE_RECEIPT_BAD_OOF_RECORD")
        ek = orec.get("exclusion_kind")
        m_str = orec.get("method")
        if not isinstance(m_str, str) or not m_str.strip():
            raise RuntimeError(f"ERR_LIVE_RECEIPT_OOF_BAD_METHOD:{m_str!r}")
        ers = orec.get("exclusion_reasons")
        if not isinstance(ers, list) or len(ers) == 0 or not all(isinstance(rs, str) and bool(rs.strip()) for rs in ers):
            raise RuntimeError("ERR_LIVE_RECEIPT_OOF_BAD_OR_EMPTY_REASONS")
        m_tags = [
            rs.split("EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:", 1)[1]
            for rs in ers
            if rs.startswith("EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:")
        ]
        if len(m_tags) > 1 or any(mt not in ("integrative", "computational") for mt in m_tags):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_OUTSIDE_METHODOLOGY_TAG:{m_tags!r}")
        is_outside_m = m_str.startswith("OUTSIDE_SINGLE_METHOD:")
        if is_outside_m:
            m_meth = m_str.split("OUTSIDE_SINGLE_METHOD:", 1)[1]
            if m_meth not in ("integrative", "computational") or m_tags != [m_meth]:
                raise RuntimeError(f"ERR_LIVE_RECEIPT_OUTSIDE_METHOD_REASON_MISMATCH:method={m_str!r},tags={m_tags!r}")
        elif len(m_tags) > 0:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_OUTSIDE_TAG_WITHOUT_METHOD:method={m_str!r},tags={m_tags!r}")

        if ek == "PROTOCOL_EXCLUSION":
            if any(rs.startswith("PARSE_") for rs in ers) or not all(rs.startswith("EXCLUDED_") for rs in ers):
                raise RuntimeError("ERR_LIVE_RECEIPT_PARSE_ERROR_OR_NON_EXCLUDED_IN_PROTOCOL_EXCLUSION")
            recomp_oof_proto += 1
            if m_tags:
                recomp_outside_total += 1
                recomp_outside_by_m[m_tags[0]] = recomp_outside_by_m.get(m_tags[0], 0) + 1
        elif ek == "RETRIEVAL_OR_PARSE_FAILURE":
            if not any(rs.startswith("PARSE_") for rs in ers):
                raise RuntimeError("ERR_LIVE_RECEIPT_PARSE_FAILURE_WITHOUT_PARSE_REASON")
            recomp_oof_parse += 1
        else:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_UNKNOWN_OOF_EXCLUSION_KIND:{ek!r}")
    if (
        n_in + recomp_oof_proto + recomp_oof_parse != n_tot
        or disp_sum.get("delivered_subset_n_total") != n_tot
        or disp_sum.get("n_in_frame") != n_in
        or disp_sum.get("n_proven_out_of_frame_protocol") != recomp_oof_proto
        or disp_sum.get("n_delivered_parse_unresolved") != recomp_oof_parse
        or disp_sum.get("n_excluded_outside_single_method_strata") != recomp_outside_total
        or disp_sum.get("excluded_outside_single_method_by_methodology") != dict(sorted(recomp_outside_by_m.items()))
        or disp_sum.get("delivered_subset_conservation_verified") is not True
    ):
        raise RuntimeError("ERR_LIVE_RECEIPT_PER_ID_DISPOSITION_MISMATCH")
    if rcl.get("n_parse_failure_entries") != recomp_oof_parse:
        raise RuntimeError("ERR_LIVE_RECEIPT_PARSE_FAIL_COUNT_MISMATCH")
    if recomp_oof_parse > 0 and rcl.get("frame_complete") is not False:
        raise RuntimeError("ERR_LIVE_RECEIPT_PARSE_FAIL_WITH_FRAME_COMPLETE_TRUE")

    # Recompute 4x4 matrix & nested summary directly from `in_frame_records`!
    mat = reg.get("cartesian_4x4_counts")
    if not isinstance(mat, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_4X4_MATRIX")
    recomp_mat: Dict[str, Dict[str, int]] = {ls: {ss: 0 for ss in row.keys()} for ls, row in mat.items() if isinstance(row, dict)}
    recomp_e1_v = 0
    recomp_e2_v = 0
    recomp_meth_cnt: Dict[str, int] = {}
    recomp_rule_cnt: Dict[str, Dict[str, int]] = {r: {"UNEXPOSED": 0, "EXPOSED": 0, "UNKNOWN": 0} for r in ("R1", "R2", "R3", "R4")}
    for rec in in_recs:
        ls = rec.get("localization_status")
        ss = rec.get("scattering_status")
        if ls not in recomp_mat or ss not in recomp_mat[ls]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_RECORD_CELL:{ls},{ss}")
        recomp_mat[ls][ss] += 1
        if rec.get("e1_question_eligibility") == "VERIFIED":
            recomp_e1_v += 1
        if rec.get("e2_question_eligibility") == "VERIFIED":
            recomp_e2_v += 1
        m_name = str(rec.get("method", ""))
        recomp_meth_cnt[m_name] = recomp_meth_cnt.get(m_name, 0) + 1
        gexp = rec.get("graph_exposure_by_rule") or {}
        for rname in ("R1", "R2", "R3", "R4"):
            st_r = gexp.get(f"{rname}_status")
            if st_r == "UNEXPOSED":
                recomp_rule_cnt[rname]["UNEXPOSED"] += 1
            elif st_r == "EXPOSED":
                recomp_rule_cnt[rname]["EXPOSED"] += 1
            else:
                recomp_rule_cnt[rname]["UNKNOWN"] += 1
    if recomp_mat != mat:
        raise RuntimeError("ERR_LIVE_RECEIPT_4X4_MATRIX_RECOMP_MISMATCH")
    ns = reg.get("nested_verified_summary")
    if not isinstance(ns, dict) or ns.get("E1_verified_entries") != recomp_e1_v or ns.get("E2_verified_entries_subset_of_E1") != recomp_e2_v:
        raise RuntimeError("ERR_LIVE_RECEIPT_NESTED_SUMMARY_RECOMP_MISMATCH")
    for m_k, m_obj in strata_m.items():
        if not isinstance(m_obj, dict) or m_obj.get("n_in_frame_entries") != recomp_meth_cnt.get(m_k, 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_METHOD_COUNT_MISMATCH:{m_k}")

    # 2. 5-source fetch receipts conservation — BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`)!
    qs = rcl.get("queried_sources")
    s_rec = det.get("source_fetch_receipts")
    if not isinstance(qs, dict) or not isinstance(s_rec, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_SOURCE_RECEIPTS")
    any_source_failed = False
    reconciled_acc = rcl.get("source_accounting_reconciled") or {}
    both_framework_complete = all(
        isinstance(s_rec.get(fs), dict) and s_rec[fs].get("status") in COMPLETE_SOURCE_STATUSES
        for fs in REQUIRED_FRAMEWORK_SOURCES
    )
    for src in REQUIRED_FIVE_SOURCES:
        if src not in qs or src not in s_rec or not isinstance(s_rec[src], dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_SOURCE:{src}")
        sr = s_rec[src]
        sst = sr.get("status")
        if not isinstance(sst, str) or sst not in ALLOWED_SOURCE_STATUSES or sst != qs[src]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_STATUS_MISMATCH:{src}:{sst}!={qs.get(src)}")
        rc = _stdlib_strict_nonneg_int(sr.get("raw_count"), f"{src}.raw_count")
        uc = _stdlib_strict_nonneg_int(sr.get("unique_count"), f"{src}.unique_count")
        if uc > rc:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_UNIQUE_GT_RAW:{src}:{uc}>{rc}")
        psha = sr.get("payload_sha256")
        if psha is None:
            empty_list_sha = hashlib.sha256(_stdlib_canonical_bytes([])).hexdigest()
            is_valid_zero_epmc = (
                src == "EuropePMC" and sst == "COMPLETE_ZERO" and n_in == 0
                and sr.get("payload_sha256_kind") == "ZERO_IN_FRAME_NO_REQUESTS"
            )
            is_valid_empty_win_gql = (
                src == "RCSB_GRAPHQL" and sst == "COMPLETE_ZERO"
                and isinstance(s_rec.get("RCSB_SEARCH"), dict)
                and s_rec["RCSB_SEARCH"].get("status") == "COMPLETE_ZERO"
                and s_rec["RCSB_SEARCH"].get("raw_count") == 0
                and s_rec["RCSB_SEARCH"].get("unique_count") == 0
                and n_tot == 0 and rc == 0 and uc == 0
                and len(sr.get("response_body_sha256_list") or []) == 0
                and sr.get("unique_keys_sha256") == empty_list_sha
                and s_rec["RCSB_SEARCH"].get("unique_keys_sha256") == empty_list_sha
                and sr.get("payload_sha256_kind") == "EMPTY_WINDOW_NO_REQUESTS"
            )
            if sst in COMPLETE_SOURCE_STATUSES:
                if not (is_valid_zero_epmc or is_valid_empty_win_gql):
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_COMPLETE_SOURCE_MISSING_SHA:{src}")
            elif sr.get("payload_sha256_kind") not in ("NO_RESPONSE_BODY_RECEIVED", "ZERO_IN_FRAME_NO_REQUESTS", "EMPTY_WINDOW_NO_REQUESTS"):
                raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_NONE_SHA_BAD_KIND:{src}")
        elif not _is_sha256_hex(psha):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_BAD_SHA:{src}")
        if sst == "COMPLETE_ZERO" and (rc != 0 or uc != 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_COMPLETE_ZERO_NONZERO:{src}")
        if sst == "COMPLETE_HITS" and (rc == 0 or uc == 0):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_COMPLETE_HITS_ZERO:{src}")
        if sst not in COMPLETE_SOURCE_STATUSES:
            any_source_failed = True
        # Cross-check BOTH framework sources against pre-exclusion unique entries (`#1 §395.4`, `#1 §405.3 #4`, `#2 §233 #1`)!
        if src in REQUIRED_FRAMEWORK_SOURCES and sst in COMPLETE_SOURCE_STATUSES:
            if not _is_sha256_hex(sr.get("unique_keys_sha256")):
                raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_KEYS_SHA_MISSING:{src}")
            if both_framework_complete:
                if uc != n_tot or rc != n_tot:
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_SOURCE_COUNT_MISMATCH:{src}:raw={rc},unique={uc},n_tot={n_tot}")
                if sr["unique_keys_sha256"] != recomputed_raw_ids_sha:
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_KEYS_SHA_MISMATCH:{src}")
                if "unique_keys" in sr and sr["unique_keys"] is not None:
                    uk = sr["unique_keys"]
                    if not isinstance(uk, list) or sorted({str(x).strip().upper() for x in uk}) != all_raw_sorted or len(uk) != n_tot:
                        raise RuntimeError(f"ERR_LIVE_RECEIPT_FRAMEWORK_KEYS_LIST_MISMATCH:{src}")
            else:
                # Partial window failure (`RCSB_SEARCH` succeeded while `RCSB_GRAPHQL` failed): keep Search evidence intact & forbid COMPLETE_PROVEN/ELIGIBLE!
                if uc != rc:
                    raise RuntimeError(f"ERR_LIVE_RECEIPT_PARTIAL_FRAMEWORK_UC_NE_RC:{src}:raw={rc},unique={uc}")
        if src in reconciled_acc and isinstance(reconciled_acc[src], dict):
            if reconciled_acc[src].get("raw_count") != rc or reconciled_acc[src].get("unique_count") != uc:
                raise RuntimeError(f"ERR_LIVE_RECEIPT_SOURCE_ACC_CROSS_LAYER_MISMATCH:{src}")

    # 2a. Full-window 4-way RCSB_SEARCH reconciliation verification (`Gate 0A V1.9`, `Codex #2 §269 #1`)
    srch_sr = s_rec["RCSB_SEARCH"]
    gql_sr = s_rec["RCSB_GRAPHQL"]
    srch_st_v = srch_sr.get("status")
    gql_st_v = gql_sr.get("status")
    srch_uc_v = srch_sr.get("unique_count")
    srch_sha_v = srch_sr.get("unique_keys_sha256")
    fw_contras_v = list(rcl.get("framework_reconciliation_contradictions") or [])
    if srch_st_v == "COMPLETE_ZERO":
        if srch_uc_v == 0 and n_tot == 0 and gql_st_v == "COMPLETE_ZERO" and len(fw_contras_v) == 0:
            exp_fw_st, exp_S, exp_undeliv, exp_all_d, exp_4ok = "VERIFIED_EMPTY_WINDOW", 0, 0, True, True
        else:
            exp_fw_st, exp_S, exp_undeliv, exp_all_d, exp_4ok = "FRAMEWORK_CONTRADICTION_WITH_SEARCH", srch_uc_v, None, False, False
    elif srch_st_v == "COMPLETE_HITS" and isinstance(srch_uc_v, int) and srch_uc_v > 0:
        exp_S = srch_uc_v
        if gql_st_v in COMPLETE_SOURCE_STATUSES and n_tot == exp_S and len(fw_contras_v) == 0 and srch_sha_v == recomputed_raw_ids_sha:
            exp_fw_st, exp_undeliv, exp_all_d, exp_4ok = "FULL_WINDOW_ALL_DELIVERED", 0, True, True
        elif n_tot <= exp_S:
            exp_fw_st, exp_undeliv, exp_all_d, exp_4ok = "PARTIAL_OR_ZERO_DELIVERY_FROM_SEARCH", (exp_S - n_tot), False, True
        else:
            exp_fw_st, exp_undeliv, exp_all_d, exp_4ok = "FRAMEWORK_CONTRADICTION_DELIVERED_EXCEEDS_SEARCH", None, False, False
    else:
        exp_fw_st, exp_S, exp_undeliv, exp_all_d, exp_4ok = "SEARCH_INCOMPLETE_OR_UNACCOUNTED_WINDOW_TOTAL_UNKNOWN", None, None, False, False
    exp_tot_unres = (recomp_oof_parse + exp_undeliv) if exp_undeliv is not None else None
    if (
        disp_sum.get("full_window_search_reconciliation_status") != exp_fw_st
        or disp_sum.get("full_window_search_unique_ids_count") != exp_S
        or disp_sum.get("n_undelivered_from_search_unresolved") != exp_undeliv
        or disp_sum.get("n_total_window_unresolved") != exp_tot_unres
        or disp_sum.get("full_window_all_search_ids_delivered") is not exp_all_d
        or disp_sum.get("full_window_four_way_conservation_verified") is not exp_4ok
    ):
        raise RuntimeError(
            f"ERR_LIVE_RECEIPT_FULL_WINDOW_SEARCH_RECONCILIATION_MISMATCH:"
            f"got={disp_sum.get('full_window_search_reconciliation_status')}/{disp_sum.get('n_undelivered_from_search_unresolved')},"
            f"exp={exp_fw_st}/{exp_undeliv}"
        )

    # 2.0 SASBDB V1.5 cross-layer scope/disclosure parity & full stage-counter conservation (`#1 §425.2 #3`, `#2 §255 II #3 & III`)
    sas_disc = rcl.get("sasbdb_scope_disclosure")
    if (
        not isinstance(sas_disc, dict)
        or sas_disc.get("scope") != SASBDB_REQUIRED_SCOPE
        or sas_disc.get("exhaustive_all_sasbdb_claimed") is not False
        or sas_disc.get("zero_404_as_empty_heuristic") is not True
    ):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_OR_BAD_SASBDB_SCOPE_DISCLOSURE")
    sas_sr = s_rec["SASBDB"]
    sas_st = sas_sr.get("status")
    if sas_st != "NOT_QUERIED":
        if (
            sas_sr.get("sasbdb_retrieval_scope") != SASBDB_REQUIRED_SCOPE
            or sas_sr.get("exhaustive_all_sasbdb_claimed") is not False
            or sas_sr.get("zero_404_as_empty_heuristic") is not True
        ):
            raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_SOURCE_DISCLOSURE_MISMATCH")
        p2_st = sas_sr.get("sasbdb_phase2_summaries_status")
        n_rna_c = _stdlib_strict_nonneg_int(sas_sr.get("n_rna_codes"), "SASBDB.n_rna_codes")
        n_rel_c = _stdlib_strict_nonneg_int(sas_sr.get("n_rcsb_related_sas_codes"), "SASBDB.n_rcsb_related_sas_codes")
        n_uni_c = _stdlib_strict_nonneg_int(sas_sr.get("n_union_codes"), "SASBDB.n_union_codes")
        sp_plan = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_planned"), "SASBDB.n_summaries_planned")
        sp_att = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_attempted_codes"), "SASBDB.n_summaries_attempted_codes")
        sp_parsed = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_parsed_ok"), "SASBDB.n_summaries_parsed_ok")
        sp_fetch = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_fetched"), "SASBDB.n_summaries_fetched")
        if sp_fetch != sp_parsed:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SASBDB_FETCHED_NE_PARSED:{sp_fetch}!={sp_parsed}")
        if sp_parsed > sp_att or sp_att > sp_plan:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SASBDB_STAGE_ORDER_VIOLATION:parsed={sp_parsed},att={sp_att},plan={sp_plan}")
        http_known = (sas_sr.get("n_summaries_http_attempts_known") is True)
        sp_http: Optional[int] = None
        sp_stat: Optional[int] = None
        sp_body: Optional[int] = None
        sp_part: Optional[int] = None
        sp_interr: Optional[int] = None
        if http_known:
            sp_http = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_http_attempts"), "SASBDB.n_summaries_http_attempts")
            sp_stat = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_http_status_responses"), "SASBDB.n_summaries_http_status_responses")
            sp_body = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_bodies_read"), "SASBDB.n_summaries_bodies_read")
            sp_part = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_partial_body_reads"), "SASBDB.n_summaries_partial_body_reads")
            sp_interr = _stdlib_strict_nonneg_int(sas_sr.get("n_summaries_read_interrupted_no_prefix"), "SASBDB.n_summaries_read_interrupted_no_prefix")
            # Universal HTTP transport conservation (`#1 §427.2 #2`, `#1 §429.2`, `#2 §257`):
            #   attempted_codes <= http_attempts, parsed_ok <= complete_bodies_read,
            #   AND complete_bodies_read + partial_reads + interrupted_no_prefix <= http_status_responses <= http_attempts
            if not (sp_att <= sp_http and sp_parsed <= sp_body and (sp_body + sp_part + sp_interr) <= sp_stat <= sp_http):
                raise RuntimeError(
                    f"ERR_LIVE_RECEIPT_SASBDB_HTTP_CONSERVATION_VIOLATION:att={sp_att},http={sp_http},stat={sp_stat},body={sp_body},part={sp_part},interr={sp_interr},parsed={sp_parsed}"
                )
            p_recs = sas_sr.get("partial_read_prefix_receipts")
            if not isinstance(p_recs, list) or len(p_recs) != sp_part:
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_PARTIAL_PREFIX_RECEIPTS_MISMATCH")
            for pr in p_recs:
                if (
                    not isinstance(pr, dict)
                    or not isinstance(pr.get("raw_bytes"), int) or isinstance(pr.get("raw_bytes"), bool) or pr["raw_bytes"] <= 0
                    or not _is_sha256_hex(pr.get("raw_sha256"))
                ):
                    raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_BAD_PARTIAL_PREFIX_ITEM")
        elif sas_sr.get("n_summaries_http_attempts_known") is False:
            if any(sas_sr.get(k) is not None for k in (
                "n_summaries_http_attempts", "n_summaries_http_status_responses", "n_summaries_bodies_read",
                "n_summaries_partial_body_reads", "n_summaries_read_interrupted_no_prefix",
            )):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_UNKNOWN_HTTP_WITH_NONNONE_COUNTS")
        sas_rc = sas_sr["raw_count"]
        sas_uc = sas_sr["unique_count"]
        if p2_st == "COMPLETE_ALL_SUMMARIES":
            if (
                sas_st != "COMPLETE_HITS" or n_in <= 0 or n_uni_c <= 0
                or not (max(n_rna_c, n_rel_c) <= n_uni_c <= n_rna_c + n_rel_c <= sas_rc)
                or sas_uc != n_uni_c or sp_plan != n_uni_c or sp_att != n_uni_c or sp_parsed != n_uni_c
                or sas_sr.get("failed_code") is not None
                or sas_sr.get("failed_code_http_attempted") not in (None, False)
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_COMPLETE_ALL_INCONSISTENT")
            if http_known:
                rb_list = sas_sr.get("response_body_sha256_list")
                if not isinstance(rb_list, list) or len(rb_list) < 1 + sp_parsed:
                    raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_RESPONSE_SHAS_LT_SUMMARIES")
        elif p2_st == "COMPLETE_ZERO_CODES":
            if (
                sas_st != "COMPLETE_ZERO" or n_in <= 0
                or n_rna_c != 0 or n_rel_c != 0 or n_uni_c != 0
                or sas_rc != 0 or sas_uc != 0 or sp_plan != 0 or sp_att != 0 or sp_parsed != 0
                or (http_known and (sp_http != 0 or sp_stat != 0 or sp_body != 0))
                or sas_sr.get("failed_code") is not None
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_COMPLETE_ZERO_INCONSISTENT")
        elif p2_st == "SKIPPED_ZERO_IN_FRAME":
            exp_z_st = "COMPLETE_ZERO" if n_rna_c == 0 else "COMPLETE_HITS"
            if (
                n_in != 0 or sas_st != exp_z_st or n_rel_c != 0 or n_uni_c != n_rna_c
                or sas_uc != n_rna_c or sas_rc < n_rna_c or sp_plan != 0 or sp_att != 0 or sp_parsed != 0
                or (http_known and (sp_http != 0 or sp_stat != 0 or sp_body != 0))
                or sas_sr.get("failed_code") is not None
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_ZERO_IN_FRAME_INCONSISTENT")
        elif p2_st == "NOT_RUN_EARLY_ABORT":
            exp_e_st = "COMPLETE_ZERO" if n_rna_c == 0 else "COMPLETE_HITS"
            if (
                det.get("run_outcome") != "FAILED_RETRIEVAL_OR_LOCAL_STEP"
                or sas_st != exp_e_st or n_rel_c != 0 or n_uni_c != n_rna_c
                or sas_uc != n_rna_c or sas_rc < n_rna_c or sp_plan != 0 or sp_att != 0 or sp_parsed != 0
                or (http_known and (sp_http != 0 or sp_stat != 0 or sp_body != 0))
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_EARLY_ABORT_INCONSISTENT")
            if n_in > 0:
                any_source_failed = True
        elif p2_st == "FAILED_PHASE1_RNA_CODES":
            if (
                sas_st != "FAILED" or n_rna_c != 0 or n_uni_c != 0 or sp_plan != 0 or sp_att != 0 or sp_parsed != 0
                or (http_known and (sp_http != 0 or sp_stat != 0 or sp_body != 0))
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_FAILED_PHASE1_INCONSISTENT")
        elif p2_st in ("ABORTED_PRE_SEND_BEFORE_HTTP", "ABORTED_PRE_SEND_NETWORK_DISALLOWED"):
            if (
                sas_st != "FAILED" or sp_att != 0 or sp_parsed != 0
                or (http_known and (sp_http != 0 or sp_stat != 0 or sp_body != 0))
                or (not http_known and sas_sr.get("n_summaries_http_attempts") not in (0, None))
                or sas_sr.get("failed_code_http_attempted") is not False
                or not isinstance(sas_sr.get("failed_code"), str) or not sas_sr["failed_code"].strip()
                or not (max(n_rna_c, n_rel_c) <= n_uni_c <= n_rna_c + n_rel_c <= sas_rc)
                or sas_uc != n_uni_c or sp_plan != n_uni_c
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_ABORTED_PRESEND_INCONSISTENT")
        elif p2_st == "FAILED_AFTER_SEND_ZERO_PARSED":
            if (
                sas_st != "FAILED" or not http_known or sp_att < 1 or (sp_http is None or sp_http < sp_att) or sp_parsed != 0
                or sas_sr.get("failed_code_http_attempted") is not True
                or not isinstance(sas_sr.get("failed_code"), str) or not sas_sr["failed_code"].strip()
                or not (max(n_rna_c, n_rel_c) <= n_uni_c <= n_rna_c + n_rel_c <= sas_rc)
                or sas_uc != n_uni_c or sp_plan != n_uni_c
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_FAILED_ZERO_PARSED_INCONSISTENT")
        elif p2_st == "FAILED_ZERO_PARSED_HTTP_ATTEMPTS_UNKNOWN":
            if (
                sas_st != "FAILED" or http_known or sp_parsed != 0
                or not isinstance(sas_sr.get("failed_code"), str) or not sas_sr["failed_code"].strip()
                or not (max(n_rna_c, n_rel_c) <= n_uni_c <= n_rna_c + n_rel_c <= sas_rc)
                or sas_uc != n_uni_c or sp_plan != n_uni_c
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_FAILED_ZERO_UNKNOWN_INCONSISTENT")
        elif p2_st == "FAILED_PARTIAL":
            fc_att = sas_sr.get("failed_code_http_attempted")
            if (
                sas_st != "FAILED" or not (0 < sp_parsed < sp_plan)
                or not isinstance(sas_sr.get("failed_code"), str) or not sas_sr["failed_code"].strip()
                or (http_known and (not isinstance(fc_att, bool) or sp_att != sp_parsed + (1 if fc_att else 0)))
                or not (max(n_rna_c, n_rel_c) <= n_uni_c <= n_rna_c + n_rel_c <= sas_rc)
                or sas_uc != n_uni_c or sp_plan != n_uni_c
            ):
                raise RuntimeError("ERR_LIVE_RECEIPT_SASBDB_FAILED_PARTIAL_INCONSISTENT")
        else:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_SASBDB_BAD_PHASE2_STATUS:{p2_st!r}")

    # 2.0b BMRB same-unit count parity when unit_counts present (`#1 §425.2 #1`, `#2 §255 III`)
    bmrb_sr = s_rec["BMRB"]
    if bmrb_sr.get("status") in COMPLETE_SOURCE_STATUSES and isinstance(bmrb_sr.get("unit_counts"), dict):
        bu = bmrb_sr["unit_counts"]
        if (
            bu.get("n_raw_pdb_occurrences") != bmrb_sr["raw_count"]
            or bu.get("n_unique_row_pdb_ids") != bmrb_sr["unique_count"]
            or bu.get("n_unique_pdb_ids") != bu.get("n_unique_row_pdb_ids")
        ):
            raise RuntimeError("ERR_LIVE_RECEIPT_BMRB_UNIT_COUNTS_PARITY_MISMATCH")

    # 2a. Zero silent EuropePMC drop & exact (entry_id, stable_key) pair-set digest verification (`#2 §243 II #1 & §245 #3`)
    epmc_sr = s_rec["EuropePMC"]
    if "entry_abstract_associations_fetched" in epmc_sr and epmc_sr["entry_abstract_associations_fetched"] is not None:
        ep_fetched = _stdlib_strict_nonneg_int(epmc_sr["entry_abstract_associations_fetched"], "EuropePMC.entry_abstract_associations_fetched")
        ep_deliv_obj = (census.get("separate_rna_rfam_audit") or {}).get("epmc_delivery_to_extractor")
        if not isinstance(ep_deliv_obj, dict) or ep_deliv_obj.get("entry_abstract_associations_delivered") != ep_fetched:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_EPMC_SILENT_DROP:fetched={ep_fetched},delivered={ep_deliv_obj}")
        ep_pairs_sha = epmc_sr.get("entry_abstract_pairs_sha256")
        if not _is_sha256_hex(ep_pairs_sha) or ep_deliv_obj.get("entry_abstract_pairs_sha256") != ep_pairs_sha:
            raise RuntimeError("ERR_LIVE_RECEIPT_EPMC_PAIRS_SHA_MISMATCH")

    # 2b. Separate historical_80_fetch_receipt conservation & window-denominator isolation (`#1 §403.3 #3`, `#1 §405.3 #3`, `#2 §241`)
    h80_rec = det.get("historical_80_fetch_receipt")
    if not isinstance(h80_rec, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_HISTORICAL80_FETCH_RECEIPT")
    if h80_rec.get("isolated_from_window_denominator_n_tot") is not True:
        raise RuntimeError("ERR_LIVE_RECEIPT_H80_NOT_MARKED_ISOLATED")
    h80_st = h80_rec.get("status")
    if h80_st not in ("COMPLETE_80", "FAILED", "NOT_QUERIED"):
        raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_H80_STATUS:{h80_st!r}")
    if _stdlib_strict_nonneg_int(h80_rec.get("n_requested"), "h80.n_requested") != 80:
        raise RuntimeError("ERR_LIVE_RECEIPT_H80_N_REQUESTED_NOT_80")
    h80_fetched = _stdlib_strict_nonneg_int(h80_rec.get("n_fetched"), "h80.n_fetched")
    h80_reqs_raw = h80_rec.get("requests_used")
    if h80_reqs_raw is None:
        if not (h80_st == "FAILED" and h80_rec.get("n_http_attempts_known") is False):
            raise RuntimeError("ERR_LIVE_RECEIPT_H80_NONE_REQUESTS_USED_INVALID")
        h80_reqs: Optional[int] = None
    else:
        h80_reqs = _stdlib_strict_nonneg_int(h80_reqs_raw, "h80.requests_used")
    h80_ent_exp = _stdlib_strict_nonneg_int(h80_rec.get("n_entities_expected"), "h80.n_entities_expected")
    h80_ent_ver = _stdlib_strict_nonneg_int(h80_rec.get("n_entities_verified"), "h80.n_entities_verified")
    max_h80_reqs = lc_state.get("budgets", {}).get("max_historical80_requests", 10)
    if h80_reqs is not None and h80_reqs > max_h80_reqs:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_H80_REQUEST_BUDGET_EXCEEDED:{h80_reqs}>{max_h80_reqs}")
    h80_psha = h80_rec.get("payload_sha256")
    if h80_psha is None:
        if h80_st == "COMPLETE_80" or h80_rec.get("payload_sha256_kind") != "NO_RESPONSE_BODY_RECEIVED":
            raise RuntimeError("ERR_LIVE_RECEIPT_H80_NONE_PAYLOAD_SHA_INVALID")
    elif not _is_sha256_hex(h80_psha):
        raise RuntimeError("ERR_LIVE_RECEIPT_H80_BAD_PAYLOAD_SHA")
    h80_mism = h80_rec.get("seq_sha_mismatches")
    if not isinstance(h80_mism, list):
        raise RuntimeError("ERR_LIVE_RECEIPT_H80_BAD_MISMATCH_LIST")
    manifest_h80_ent_cnt = len(lc_state["validated_h80"]["entity_to_prot_seq_sha256"])
    if h80_ent_exp != manifest_h80_ent_cnt:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_H80_ENTITIES_EXPECTED_MISMATCH:{h80_ent_exp}!={manifest_h80_ent_cnt}")
    if h80_st == "COMPLETE_80":
        expected_h80_keys_sha = hashlib.sha256(_stdlib_canonical_bytes(lc_state["validated_h80"]["historical_ids"])).hexdigest()
        if (
            h80_fetched != 80
            or len(h80_mism) != 0
            or h80_ent_ver != manifest_h80_ent_cnt
            or h80_reqs is None
            or h80_reqs < 1
            or h80_rec.get("unique_keys_sha256") != expected_h80_keys_sha
        ):
            raise RuntimeError("ERR_LIVE_RECEIPT_H80_COMPLETE_80_INCONSISTENT")
    else:
        any_source_failed = True
        if rcl.get("protein_graph_complete") is True:
            raise RuntimeError("ERR_LIVE_RECEIPT_H80_INCOMPLETE_BUT_PROT_GRAPH_COMPLETE_TRUE")

    # 3. Local tool step receipts conservation vs frozen local_assets_manifest
    step_rec = det.get("local_step_receipts")
    if not isinstance(step_rec, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_MISSING_LOCAL_STEPS")
    step_asset_binding = {
        "taxonomy_nodes_dmp": "nodes_dmp",
        "mmseqs_protein_graph": "mmseqs_bin",
        "cmscan_rfam_14_9": "cmscan_bin",
        "ba1_ccd_accounting": "protenix_ccd",
    }
    any_local_step_failed = False
    for stp in REQUIRED_LOCAL_STEPS:
        sr = step_rec.get(stp)
        if not isinstance(sr, dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_LOCAL_STEP:{stp}")
        st_val = sr.get("status")
        if st_val not in ("COMPLETED", "FAILED"):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_STEP_STATUS:{stp}:{st_val!r}")
        rc_s = sr.get("returncode")
        if not isinstance(rc_s, int) or isinstance(rc_s, bool):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_STEP_RC:{stp}:{rc_s!r}")
        expected_asset_sha = lc_state["validated_local_assets"][step_asset_binding[stp]]["sha256"]
        if sr.get("asset_sha256") != expected_asset_sha:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STEP_ASSET_SHA_MISMATCH:{stp}")
        if not _is_sha256_hex(sr.get("output_sha256")):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STEP_BAD_OUT_SHA:{stp}")
        if st_val != "COMPLETED" or rc_s != 0:
            any_local_step_failed = True
    if step_rec["mmseqs_protein_graph"]["status"] != "COMPLETED" and rcl.get("protein_graph_complete") is True:
        raise RuntimeError("ERR_LIVE_RECEIPT_MMSEQS_FAILED_BUT_PROT_GRAPH_COMPLETE_TRUE")
    if step_rec["cmscan_rfam_14_9"]["status"] != "COMPLETED" and rcl.get("rna_rfam_complete") is True:
        raise RuntimeError("ERR_LIVE_RECEIPT_CMSCAN_FAILED_BUT_RFAM_COMPLETE_TRUE")

    # 4. Strata R1..R4 recomputation & primary R2 conservation + permanent UNEXECUTED check
    for rname in ("R1", "R2", "R3", "R4"):
        rd = strata_r.get(rname)
        if not isinstance(rd, dict):
            raise RuntimeError(f"ERR_LIVE_RECEIPT_MISSING_RULE_STRATUM:{rname}")
        nu = _stdlib_strict_nonneg_int(rd.get("n_in_frame_unexposed_entries"), f"{rname}.unexp")
        ne = _stdlib_strict_nonneg_int(rd.get("n_in_frame_exposed_entries"), f"{rname}.exp")
        nk = _stdlib_strict_nonneg_int(rd.get("n_in_frame_exposure_unknown_entries"), f"{rname}.unk")
        if nu != recomp_rule_cnt[rname]["UNEXPOSED"] or ne != recomp_rule_cnt[rname]["EXPOSED"] or nk != recomp_rule_cnt[rname]["UNKNOWN"]:
            raise RuntimeError(f"ERR_LIVE_RECEIPT_STRATUM_RECOMP_MISMATCH:{rname}")
        for rkey in ("unexposed_E1_routing", "unexposed_E2_routing"):
            rt = rd.get(rkey)
            if not isinstance(rt, dict) or rt.get("confirmatory_real_data_promoted") is not False or rt.get("downstream_status") != "UNEXECUTED":
                raise RuntimeError(f"ERR_LIVE_RECEIPT_PROMOTION_OR_DOWNSTREAM_VIOLATION:{rname}.{rkey}")

    r2_block = strata_r["R2"]
    if r2_block.get("decision_authority") != "PRIMARY_DECISION_LAYER":
        raise RuntimeError("ERR_LIVE_RECEIPT_R2_NOT_PRIMARY")
    r2_e1_rt = r2_block["unexposed_E1_routing"]
    r2_e2_rt = r2_block["unexposed_E2_routing"]
    r2_e1_dec = r2_e1_rt["routing_decision"]
    r2_e2_dec = r2_e2_rt["routing_decision"]
    r2_e1_cat = r2_e1_rt["stop_category"]
    r2_e2_cat = r2_e2_rt["stop_category"]
    if det.get("primary_r2_e1_routing") != r2_e1_dec or det.get("primary_r2_e2_routing") != r2_e2_dec:
        raise RuntimeError("ERR_LIVE_RECEIPT_PRIMARY_R2_SUMMARY_MISMATCH")

    # 5. Worklist recomputation & conservation
    wl_tot = _stdlib_strict_nonneg_int(wl.get("total_items"), "wl.total_items")
    wl_unem = _stdlib_strict_nonneg_int(wl.get("unemitted_item_count"), "wl.unemitted_item_count")
    wl_items = wl.get("items")
    wl_cbk = wl.get("counts_by_kind")
    if not isinstance(wl_items, list) or not isinstance(wl_cbk, dict):
        raise RuntimeError("ERR_LIVE_RECEIPT_BAD_WORKLIST")
    cbk_sum = sum(_stdlib_strict_nonneg_int(v, "wl.kind_cnt") for v in wl_cbk.values())
    if len(wl_items) + wl_unem != wl_tot or cbk_sum != wl_tot or wl.get("truncated") is not (wl_unem > 0):
        raise RuntimeError("ERR_LIVE_RECEIPT_WORKLIST_CONSERVATION_FAILED")
    emitted_by_kind: Dict[str, int] = {}
    for it in wl_items:
        if not isinstance(it, dict) or not isinstance(it.get("item_kind"), str):
            raise RuntimeError("ERR_LIVE_RECEIPT_BAD_WORKLIST_ITEM")
        emitted_by_kind[it["item_kind"]] = emitted_by_kind.get(it["item_kind"], 0) + 1
    if wl_unem == 0:
        if emitted_by_kind != wl_cbk:
            raise RuntimeError("ERR_LIVE_RECEIPT_WORKLIST_COUNTS_BY_KIND_MISMATCH")
    else:
        for k, v in emitted_by_kind.items():
            if v > wl_cbk.get(k, -1):
                raise RuntimeError(f"ERR_LIVE_RECEIPT_WORKLIST_TRUNC_KIND_EXCEEDED:{k}")

    # 6. Four-way outcome classification (`#1 §395.4`, `#2 §233 #2`):
    #    Explicitly separates retrieval/step failure, incomplete-coverage/unproven hold,
    #    proven scientific stop, and eligible-for-prelock!
    has_contras = bool(
        rcl.get("framework_reconciliation_contradictions")
        or rcl.get("auxiliary_loc_reconciliation_contradictions")
        or rcl.get("auxiliary_scat_reconciliation_contradictions")
        or rcl.get("n_rfam_contradictions", 0) > 0
    )
    retrieval_or_step_failed = (
        any_source_failed
        or any_local_step_failed
        or (rcl.get("frame_complete") is not True)
        or has_contras
        or bool(det.get("wall_time_exceeded"))
        or bool(det.get("proxy_hard_stopped"))
        or (det.get("transport_init_error") is not None)
    )
    miss_pe = list(rcl.get("missing_per_entry_completeness_ids") or [])
    coverage_or_graph_incomplete = (
        (rcl.get("all_in_frame_e1_aux_complete") is not True)
        or (rcl.get("all_in_frame_e2_aux_complete") is not True)
        or (rcl.get("conflict_graph_complete") is not True)
        or (len(miss_pe) > 0)
    )
    any_r2_elig = (
        r2_e1_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        or r2_e2_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
    )
    proven_stop_cats = frozenset({"PROVEN_EMPTY_WITHIN_QUERIED_SCOPE", "PROVEN_FAIL_EXACT_WITNESS"})
    both_r2_proven_stop = (r2_e1_cat in proven_stop_cats) and (r2_e2_cat in proven_stop_cats)

    declared_outcome = det.get("run_outcome")
    if declared_outcome not in ALLOWED_RUN_OUTCOMES:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_BAD_RUN_OUTCOME:{declared_outcome!r}")

    if retrieval_or_step_failed:
        expected_outcome = "FAILED_RETRIEVAL_OR_LOCAL_STEP"
    elif any_r2_elig and (not coverage_or_graph_incomplete):
        expected_outcome = "COMPLETED_ELIGIBLE_PRELOCK"
    elif (not coverage_or_graph_incomplete) and both_r2_proven_stop:
        expected_outcome = "COMPLETED_PROVEN_SCIENTIFIC_STOP"
    else:
        expected_outcome = "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD"

    if declared_outcome != expected_outcome:
        raise RuntimeError(f"ERR_LIVE_RECEIPT_RUN_OUTCOME_MISMATCH:declared={declared_outcome},expected={expected_outcome}")

    return {
        "receipt_file_sha256": hashlib.sha256(raw).hexdigest(),
        "receipt_det_payload_sha256": recomputed,
        "run_outcome": declared_outcome,
        "primary_r2_e1_routing": r2_e1_dec,
        "primary_r2_e1_stop_category": r2_e1_cat,
        "primary_r2_e2_routing": r2_e2_dec,
        "primary_r2_e2_stop_category": r2_e2_cat,
        "missing_per_entry_completeness_ids": miss_pe,
        "retrieval_or_step_failed": retrieval_or_step_failed,
        "coverage_or_graph_incomplete": coverage_or_graph_incomplete,
    }


def _execute_live_with_terminal_ledger(
    *,
    out_path: Path,
    ctrl_env: Dict[str, Any],
    lc_state: Dict[str, Any],
    run_fn: Any,
) -> int:
    def _record_failure(err_type: str, err_msg: str, rc_val: int, tb: Optional[str] = None) -> int:
        fail_obj = {
            "deterministic_payload": {
                "schema": "phase7_card8_gate0a_controller_failure_receipt_v1_9",
                "receipt_kind": "CONTROLLER_FAILURE_RECEIPT",
                "run_id": lc_state["run_id"],
                "error_type": err_type, "error_message": err_msg, "exit_code": rc_val,
            },
            "operational_metadata": {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "traceback": tb, "controller_env": ctrl_env,
            },
        }
        fail_obj["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fail_obj["deterministic_payload"])).hexdigest()
        fail_sha = _write_immutable_excl_json(lc_state["failure_receipt_path"], fail_obj)
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": "FAILED_HALTED",
                "run_id": lc_state["run_id"],
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_code": rc_val,
                "error_type": err_type, "error_message": err_msg,
                "start_lock_sha256": lc_state["start_lock_sha256"],
                "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "failure_receipt_path": str(lc_state["failure_receipt_path"]),
                "failure_receipt_sha256": fail_sha,
            },
        )
        return rc_val

    try:
        rc = int(run_fn(out_path=out_path, lc_state=lc_state))
        if rc != 0:
            return _record_failure("NONZERO_EXIT_CODE", f"run_fn returned rc={rc}", rc)
        ver = _verify_live_receipt_before_terminal_pass(out_path, lc_state=lc_state)
        if ver["run_outcome"] == "FAILED_RETRIEVAL_OR_LOCAL_STEP":
            term_state = "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
        elif ver["run_outcome"] == "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD":
            term_state = "COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN"
        else:
            term_state = "COMPLETED_ONCE_VERIFIED"
        _write_immutable_excl_json(
            lc_state["terminal_state_path"],
            {
                "state": term_state,
                "run_outcome": ver["run_outcome"],
                "primary_r2_e1_routing": ver["primary_r2_e1_routing"],
                "primary_r2_e1_stop_category": ver["primary_r2_e1_stop_category"],
                "primary_r2_e2_routing": ver["primary_r2_e2_routing"],
                "primary_r2_e2_stop_category": ver["primary_r2_e2_stop_category"],
                "missing_per_entry_completeness_ids": ver["missing_per_entry_completeness_ids"],
                "run_id": lc_state["run_id"],
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_code": 0,
                "start_lock_sha256": lc_state["start_lock_sha256"],
                "manifest_sha256": lc_state["manifest_info"]["sha256"],
                "receipt_path": str(out_path),
                "receipt_file_sha256": ver["receipt_file_sha256"],
                "receipt_det_payload_sha256": ver["receipt_det_payload_sha256"],
            },
        )
        return 0
    except BaseException as exc:
        return _record_failure(type(exc).__name__, str(exc), 2, traceback.format_exc())

def _mk_verified_adj(
    entry_id: str,
    modality: str,
    key: str,
    *,
    rec_id: Optional[str] = None,
    construct_ref: str = "BA1_CONSTRUCT_A",
    state_ref: str = "BUFFER_PH7_4",
    paired_loc_key: Optional[str] = None,
    e2_compat: Optional[bool] = True,
    e2_compat_ref: Optional[str] = "COMPAT_REF_SAME_SAMPLE",
    source_ts: str = "2026-01-15T00:00:00Z",
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "entry_id": entry_id,
        "modality": modality,
        "record_id": rec_id or f"ADJ_{key}",
        "stable_record_key": key,
        "source_db": "CURATED_LITERATURE",
        "source_timestamp": source_ts,
        "evidence_origin": ("xlms_curated" if modality == "localization" else "sasbdb_curated"),
        "adjudication_mode": "audited_adjudication_manifest",
        "forward_circular": False,
        "reverse_circular": False,
        "same_construct_verified": True,
        "same_state_verified": True,
        "correspondence_verified": True,
        "reviewer_id": "AUDIT_REVIEWER_SYNTH",
        "evidence_rationale": "Independent wet-lab experiment verified against primary methods.",
        "construct_identity_ref": construct_ref,
        "state_condition_ref": state_ref,
        "correspondence_ref": "ENTITY_1_RES_42_ENTITY_2_NT_10",
    }
    if modality == "scattering":
        rec["auditable_continuous_q_block"] = True
        rec["continuous_q_block_evidence_ref"] = "SAS_Q_0.015_0.28_INV_A_240PTS"
        rec["e2_paired_loc_record_key"] = paired_loc_key
        rec["e2_same_object_state_compatible"] = e2_compat
        rec["e2_compatibility_evidence_ref"] = e2_compat_ref
    return rec


def _mk_ci_att(strata: List[str]) -> Dict[str, Any]:
    return {"justified": True, "evidence_ref": "SYNTH_CI_AUDIT_REF_V7", "applicable_strata": strata}


def _full_comp(eids: List[str]) -> Dict[str, Any]:
    return {
        "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
        "queried_sources": {"RCSB_SEARCH": "COMPLETE_HITS", "RCSB_GRAPHQL": "COMPLETE", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
        "per_entry_modality_complete": {e: {"localization_complete": True, "scattering_complete": True} for e in eids},
    }


def run_offline_ut_suite(out_json: Path, annex_md: Path, ctrl_env: Dict[str, Any], seccomp_info: Dict[str, Any]) -> int:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_power_v1_9 as pw
    import card8_gate0a_registry_v1_9 as reg
    import card8_gate0a_census_v1_9 as cen

    pw.clear_power_caches()
    tests: Dict[str, Any] = {}
    syn_nodes = cen.parse_ncbi_nodes_lines(["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|", "10239\t|\t1\t|\tsuperkingdom\t|", "2697049\t|\t10239\t|\tspecies\t|"])

    # u1: Kernel seccomp-BPF blocks AF_INET & AF_INET6 with EPERM
    tests["u1_seccomp_blocks_network_eperm"] = {
        "installed": seccomp_info["installed"], "probes": seccomp_info["probes"],
        "pass": bool(seccomp_info["installed"] and all(v["blocked_eperm"] for v in seccomp_info["probes"].values())),
    }

    # u2: Exact Pre-Lock §5.3 power table & Bernstein reproduction (12, 182, 183, k=9/10)
    p183_10 = pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2)), 10)
    c182 = pw.certify_continuous_power_on_interval(182, k=0)
    c183 = pw.certify_continuous_power_on_interval(183, k=0)
    u2_ok = (
        pw.frac_to_pct_str(pw.exact_power_at_q(12, Fraction(1, 2)), 3) == "3.845%"
        and pw.frac_to_pct_str(pw.exact_power_at_q(182, Fraction(1, 2)), 3) == "79.760%"
        and p183_10 == "80.0025197645%"
        and pw.frac_to_pct_str(pw.exact_power_at_q(183, Fraction(1, 2), k=10), 5) == "31.98123%"
        and (c182["passes_continuous_interval"] is False) and (c183["passes_continuous_interval"] is True)
    )
    tests["u2_exact_prelock_5_3_power_and_bernstein_reproduction"] = {"G183_10dp": p183_10, "pass": u2_ok}

    # u3: 5% stress (479/480/481) + 4,401-digit Fraction serialization safety + post-item 1ms wall budget (`Codex #1 §391.5`)!
    c479 = pw.certify_continuous_power_on_interval(479, k=24)
    c480 = pw.certify_continuous_power_on_interval(480, k=24)
    c481 = pw.certify_continuous_power_on_interval(481, k=25)
    huge_frac = Fraction(10 ** 4400 + 7, 10 ** 4401 + 13)  # >4300 digits -> MUST NOT raise ValueError!
    hf_repr = pw.bounded_frac_repr(huge_frac)
    # Single G=120 under 1e-6s post-item wall budget -> MUST catch & mark evaluation_complete=False!
    pw.clear_power_caches()
    tiny_wall = pw.evaluate_G_range_confirmatory_power(120, 120, max_wall_s=1e-6, max_single_G_wall_s=1e-6, use_cache=False)
    u3_ok = (
        c479["passes_continuous_interval"] is False and c479["endpoint_q_hi_pct"] == "79.8631963116%"
        and c480["passes_continuous_interval"] is True and c480["exact_lower_bound_pct"] == "80.0671442563%"
        and c481["passes_continuous_interval"] is False and c481["endpoint_q_hi_pct"] == "77.9925936239%"
        and hf_repr["truncated"] is True and hf_repr["exact_fraction"] is None and hf_repr["decimal_20dp"].startswith("0.1000000000")
        and (not tiny_wall["evaluation_complete"]) and tiny_wall["any_G_in_range_unproven"]
    )
    tests["u3_5pct_stress_4401digit_safe_repr_and_post_item_wall_budget"] = {
        "G480_lb": c480["exact_lower_bound_pct"], "huge_frac_truncated": hf_repr["truncated"],
        "tiny_wall_caught": (not tiny_wall["evaluation_complete"]), "pass": u3_ok,
    }

    # u4: Full 16-cell 4x4 Cartesian matrix fill + E2 paired compatibility + double-verified cell split
    def _mk_m(eid: str, mod: str, kind: str) -> List[Dict[str, Any]]:
        if kind == "absent":
            return []
        if kind == "verified":
            return [_mk_verified_adj(eid, mod, f"KEY_{eid}_{mod}", paired_loc_key=f"KEY_{eid}_localization")]
        if kind == "unresolved":
            return [{"record_id": f"U_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "EPMC", "source_timestamp": "2026-01-01T00:00:00Z", "evidence_origin": "epmc", "adjudication_mode": "automated_metadata_only", "forward_circular": None, "reverse_circular": None, "same_construct_verified": None, "same_state_verified": None, "correspondence_verified": None, "auditable_continuous_q_block": None}]
        return [{"record_id": f"I_{eid}_{mod}", "stable_record_key": f"KEY_{eid}_{mod}", "source_db": "CURATED", "source_timestamp": "2026-01-01T00:00:00Z", "reviewer_id": "R1", "evidence_rationale": "Confirmed circular", "evidence_origin": "curated", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True}]

    kinds = ("verified", "unresolved", "confirmed_ineligible", "absent")
    syn_16 = []
    for i16, (lk, sk) in enumerate(((a, b) for a in kinds for b in kinds), 1):
        eid = f"C{i16:02d}"
        syn_16.append({
            "entry_id": eid, "in_frame": True, "method": "X-ray",
            "loc_retrieval_complete": True, "scat_retrieval_complete": True,
            "control_cluster_id": f"CL_{eid}", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
            "localization_records": _mk_m(eid, "localization", lk),
            "scattering_records": _mk_m(eid, "scattering", sk),
        })
    cart16 = reg.build_cartesian_registry(syn_16)
    ns16 = cart16["nested_verified_summary"]
    u4_ok = all(cart16["cartesian_4x4_counts"][ls][ss] == 1 for ls in reg.LOC_STATUSES for ss in reg.SCAT_STATUSES) and ns16["E1_verified_entries"] == 4 and ns16["E2_verified_entries_subset_of_E1"] == 1 and ns16["E1_only_verified_entries"] == 3
    tests["u4_cartesian_4x4_full_16_cell_fill_and_nesting"] = {"nested": ns16, "pass": u4_ok}

    # u5: Hard Track 2B bar & single-chain auto-pair bar
    t2b_ok = sc_ok = False
    try:
        reg.adjudicate_single_evidence_record({"record_id": "T2B", "evidence_origin": "track_2b"}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        t2b_ok = (exc.code == "ERR_TRACK_2B_FORBIDDEN_IN_GATE0A")
    try:
        reg.adjudicate_single_evidence_record({"record_id": "SC", "evidence_origin": "eclip", "is_separate_single_chain_marks_only": True, "claimed_pairwise_distance": True}, modality="localization")
    except reg.Gate0ARegistryError as exc:
        sc_ok = (exc.code == "ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN")
    tests["u5_track2b_and_single_chain_autopair_hard_rejected"] = {"pass": t2b_ok and sc_ok}

    # u6: Shared-feature 479 vs 480 + mixed-feature split (Codex #1 §389.3.1 preserved!)
    u6_recs = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "INELIGIBLE", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ] + [{"entry_id": f"I{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": f"CI{i:03d}", "representative_sort_key": f"I{i:03d}"} for i in range(478)]
    d_479 = reg.solve_four_denominators_for_question(u6_recs, question="E1", confirmed_feature_groups=[{"group_id": "SCC", "feature_kind": "protein_S_component", "members": ["A", "B", "C"]}])
    r_479 = reg.route_gate0a_question(d_479, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    d_mix = reg.solve_four_denominators_for_question(
        u6_recs[:3], question="E1",
        confirmed_feature_groups=[{"group_id": "F1", "feature_kind": "protein_S_component", "members": ["A", "B"]}, {"group_id": "F2", "feature_kind": "rfam_14_9_family", "members": ["B", "C"]}],
    )
    u6_ok = (d_479["G_min"] == 479 and r_479["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE" and d_mix["G_min"] == 2)
    tests["u6_shared_feature_479_not_480_and_mixed_feature_split"] = {"G_479": d_479["G_min"], "mix_G": d_mix["G_min"], "pass": u6_ok}

    # u7: Codex #1 §391.3.1 & #2 #1: u7 XOR routed end-to-end (`G_verified=3` vs `[2,2]`), cert.py (`G_verified=481` vs `[480,480]` -> ELIGIBLE!), AND stratum projection `{A,C}` -> `[1,2]`!
    u7_abc = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    xor_c = [{"kind": "xor_edge_group", "trigger_node": "C", "edges": [["A", "C"], ["B", "C"]]}]
    d_u7_all = reg.solve_four_denominators_for_question(u7_abc, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_u7_all = reg.route_gate0a_question(d_u7_all, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    # Projected onto stratum `{A, C}` (B outside stratum!) -> MUST be `[1, 2]` (NOT `[1, 1]`!)
    d_u7_ac = reg.solve_four_denominators_for_question(u7_abc, question="E1", stratum_entry_ids=["A", "C"], unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    # cert.py: add 478 independent verified -> G_verified=481 (unfeasible!), exact [480, 480], globally controllable -> ELIGIBLE (still UNEXECUTED)!
    u7_481 = list(u7_abc) + [{"entry_id": f"K{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "VERIFIED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": f"CK{i:03d}", "representative_sort_key": f"K{i:03d}"} for i in range(478)]
    d_cert = reg.solve_four_denominators_for_question(u7_481, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_cert = reg.route_gate0a_question(d_cert, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u7_ok = (
        d_u7_all["G_verified"] == 3 and (not d_u7_all["confirmed_baseline_scenario_feasible"])
        and d_u7_all["G_min"] == 2 and d_u7_all["G_max"] == 2
        and r_u7_all["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
        and d_u7_ac["G_min"] == 1 and d_u7_ac["G_max"] == 2
        and d_cert["G_verified"] == 481 and d_cert["G_min"] == 480 and d_cert["G_max"] == 480
        and r_cert["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and (not r_cert["confirmatory_real_data_promoted"]) and r_cert["downstream_status"] == "UNEXECUTED"
    )
    tests["u7_xor_end_to_end_routing_cert481_to_480_and_stratum_projection"] = {
        "u7_bounds": [d_u7_all["G_min"], d_u7_all["G_max"]], "u7_route": r_u7_all["routing_decision"],
        "ac_proj": [d_u7_ac["G_min"], d_u7_ac["G_max"]], "cert_route": r_cert["routing_decision"], "pass": u7_ok,
    }

    # u8: Codex #1 §391.3.2 (`core.py`): Cross-method `shared_decision_group` (X-ray + NMR) -> BOTH methods give `[0, 1]` (NOT `[0, 0] / EMPTY`!)
    one_xr = {"entry_id": "XR1", "release_date": "2025-10-01", "exptl_methods": ["X-RAY DIFFRACTION"], "epmc_abstracts": [{"stable_key": "PMX", "pmid": "1", "title": "XL-MS", "abstract": "XL-MS"}], "ba1_polymer_entities": [{"entity_id": "XR1_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDEFGHIKL", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "XR1_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    one_nm = {"entry_id": "NM1", "release_date": "2025-10-01", "exptl_methods": ["SOLUTION NMR"], "epmc_abstracts": [{"stable_key": "PMN", "pmid": "2", "title": "XL-MS", "abstract": "XL-MS"}], "ba1_polymer_entities": [{"entity_id": "NM1_1", "polymer_type": "polypeptide(L)", "raw_sequence": "MNPQRSTVWY", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": "NM1_2", "polymer_type": "polyribonucleotide", "raw_sequence": "GGGGCCCCAAAA", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
    c_core = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
        retrieval_completeness=_full_comp(["XR1", "NM1"]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["XR1", "NM1"]}],
    )
    xr_d = c_core["stratified_by_method"]["X-ray"]["E1_denominators"]
    nm_d = c_core["stratified_by_method"]["NMR"]["E1_denominators"]
    u8_ok = (xr_d["G_min"] == 0 and xr_d["G_max"] == 1 and nm_d["G_min"] == 0 and nm_d["G_max"] == 1 and c_core["stratified_by_method"]["X-ray"]["E1_routing"]["routing_decision"] != "EMPTY_REAL_ESTIMAND")
    tests["u8_codex1_core_cross_method_shared_decision_group_not_false_empty"] = {
        "xray_bounds": [xr_d["G_min"], xr_d["G_max"]], "nmr_bounds": [nm_d["G_min"], nm_d["G_max"]], "pass": u8_ok,
    }

    # u9: Codex #1 §391.3.3 (`cases.py`): active-induced edge endpoint enforcement + edge-to-edge implication + replayable witnesses & clique members!
    recs_c1 = [
        {"entry_id": "A", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    d_c1 = reg.solve_four_denominators_for_question(
        recs_c1, question="E1", confirmed_pairwise_edges=[("B", "C")], unresolved_pairwise_edges=[("A", "B")],
        scenario_constraints=[{"kind": "at_least_one_edge_group", "trigger_node": "A", "edges": [["A", "B"]]}],
    )
    recs_c2 = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C", "D")
    ]
    d_c2 = reg.solve_four_denominators_for_question(
        recs_c2, question="E1", unresolved_pairwise_edges=[("A", "B"), ("C", "D")],
        scenario_constraints=[
            {"kind": "at_least_one_edge_group", "edges": [["A", "B"]]},
            {"kind": "implication", "if_edge": ["A", "B"], "then_edge": ["C", "D"]},
        ],
    )
    # Also check star (1 center + 15 leaves -> exact [1,1]) & oversized clique cover has explicit `u_prime_clique_cover_members`!
    u9_big = [{"entry_id": "V0", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CV", "representative_sort_key": "V0"}] + [
        {"entry_id": f"Q{g}_{i:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{g}_{i:02d}", "representative_sort_key": f"Q{g}_{i:02d}"}
        for g in (1, 2) for i in range(13)
    ]
    d_big = reg.solve_four_denominators_for_question(
        u9_big, question="E1",
        confirmed_feature_groups=[{"group_id": "CLQ1", "feature_kind": "protein_S_component", "members": [f"Q1_{i:02d}" for i in range(13)]}, {"group_id": "CLQ2", "feature_kind": "protein_S_component", "members": [f"Q2_{i:02d}" for i in range(13)]}],
        unresolved_pairwise_edges=[("V0", "Q1_00"), ("Q1_00", "Q2_00")],
    )
    bad_c_caught = False
    try:
        reg._validate_and_normalize_constraints([{"kind": "implication", "if_node": "A", "bogus_field": 1}])
    except reg.Gate0ARegistryError:
        bad_c_caught = True
    u9_ok = (
        d_c1["G_min"] == 1 and d_c1["G_max"] == 1 and d_c1["enrolled_min_witness"]["projected_active_unresolved_edges"] == [["A", "B"]]
        and d_c2["G_min"] == 2 and d_c2["G_max"] == 2 and d_c2["n_scenario_constraints_in_coupled_scope"] == 2
        and d_big["G_min"] == 1 and d_big["G_max"] == 3 and len(d_big["component_audits"][0]["u_prime_clique_cover_members"]) == 2
        and bad_c_caught
    )
    tests["u9_codex1_cases_active_endpoints_edge_implication_and_clique_members"] = {
        "c1_G": [d_c1["G_min"], d_c1["G_max"]], "c2_G": [d_c2["G_min"], d_c2["G_max"]],
        "clique_members_len": len(d_big["component_audits"][0]["u_prime_clique_cover_members"]), "pass": u9_ok,
    }

    # u10: Codex #1 §391.3.4 & #2 #4: Exact closed derangeable subset (`A->B, B->C` => matching_edges=2, closed_subset=0!) + separate unknown vs proven-uncontrollable!
    tri = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C")
    ]
    ce_chain = reg.evaluate_global_family_derangement(tri, ctrl_state_key="loc_control_state", allowed_control_pairs={("A", "B"), ("B", "C")})
    ce_2cyc = reg.evaluate_global_family_derangement(tri, ctrl_state_key="loc_control_state", allowed_control_pairs={("A", "B"), ("B", "A"), ("B", "C")})
    # Scenario with BOTH one unknown-control scenario AND one proven-uncontrollable scenario -> BOTH witnesses recorded separately!
    u10_both = [
        {"entry_id": "V1", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "SAME", "representative_sort_key": "V1"},
        {"entry_id": "V2", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "SAME", "representative_sort_key": "V2"},
        {"entry_id": "U1", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "UNKNOWN", "scat_control_state": "UNKNOWN", "control_cluster_id": None, "representative_sort_key": "U1"},
    ]
    d_both_ctrl = reg.solve_four_denominators_for_question(u10_both, question="E1")
    u10_ok = (
        ce_chain["G_controlled"] == 0 and ce_chain["max_bipartite_directed_matching_edges"] == 2 and ce_chain["max_closed_derangeable_subset_size"] == 0
        and ce_2cyc["G_controlled"] == 0 and ce_2cyc["max_closed_derangeable_subset_size"] == 2
        and d_both_ctrl["proven_uncontrollable_witness"] is not None and d_both_ctrl["unknown_control_witness"] is not None
        and d_both_ctrl["controlled_bounds_kind"] == "UNPROVEN_UNKNOWN_CONTROL_STATUS_CONDITIONAL_ON_VERIFIED_EDGES"
    )
    tests["u10_exact_closed_derangeable_subset_and_separate_ctrl_witnesses"] = {
        "chain_edges_vs_closed": [ce_chain["max_bipartite_directed_matching_edges"], ce_chain["max_closed_derangeable_subset_size"]],
        "2cyc_closed": ce_2cyc["max_closed_derangeable_subset_size"], "pass": u10_ok,
    }

    # u11: Codex #1 §391.4.1 (`oracle.py`): 480 verified + 2 failed/missing RNA scans -> R2 MUST STOP (`STOP_CONFIRMATORY_UNPROVEN_CONFLICT_GRAPH_INCOMPLETE`), NEVER ELIGIBLE!
    # Also verify explicit clean scan -> R2 ELIGIBLE (still UNEXECUTED) and missing historical entity mapping -> EXPOSURE_UNKNOWN!
    raw_480 = [
        {"entry_id": f"P{i:03d}", "release_date": "2025-10-01", "exptl_methods": ["X-RAY DIFFRACTION"],
         "control_cluster_id": f"CL{i:03d}", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
         "ba1_polymer_entities": [{"entity_id": f"P{i:03d}_1", "polymer_type": "polypeptide(L)", "raw_sequence": "ACDEFGHIKL", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}, {"entity_id": f"P{i:03d}_2", "polymer_type": "polyribonucleotide", "raw_sequence": "ACGUACGUACGU", "ba1_copies": 1, "ncbi_taxonomy_ids": [9606]}]}
        for i in range(480)
    ]
    eids_480 = [r["entry_id"] for r in raw_480]
    adj_480 = {"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [_mk_verified_adj(e, "localization", f"K_{e}") for e in eids_480]}
    h80_ids = [f"H{i:03d}" for i in range(80)]
    ent_map_ok = {h: [f"{h}_1"] for h in h80_ids}
    for e in eids_480:
        ent_map_ok[e] = [f"{e}_1"]
    rfam_st_fail2 = {e: ("RFAM_NOT_RUN_OR_FAILED" if e in ("P000", "P001") else "RFAM_NO_HIT") for e in eids_480}
    c_ora_fail = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=_full_comp(eids_480), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry=rfam_st_fail2, adjudication_manifest=adj_480,
        conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    # Missing historical entity list (empty `[]` for H000) -> R2 exposure_unknown -> STOP_COVERAGE_INCOMPLETE_FRAME!
    ent_map_bad_h = dict(ent_map_ok); ent_map_bad_h["H000"] = []
    c_ora_badh = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_bad_h, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:10]},
    )
    r2_fail_dec = c_ora_fail["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"]
    r2_badh_unk = c_ora_badh["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["n_in_frame_exposure_unknown_entries"]
    u11_ok = (
        r2_fail_dec == "STOP_CONFIRMATORY_UNPROVEN_CONFLICT_GRAPH_INCOMPLETE"
        and c_ora_fail["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["decision_authority"] == "PRIMARY_DECISION_LAYER"
        and r2_badh_unk == 10 and (not c_ora_badh["exposure_audit_protein_only_R1_to_R4"]["protein_graph_complete"])
    )
    tests["u11_codex1_oracle480_failed_scan_blocks_and_empty_h_mapping_unknown"] = {
        "ora_fail_R2_route": r2_fail_dec, "badh_unknown_cnt": r2_badh_unk, "pass": u11_ok,
    }

    # u12: Codex #1 §391.4.2 & #2 #2: Parse failure downgrades frame (NEVER EMPTY!); BMRB FAILED or missing per-entry completeness overrides claimed True; string "false" rejected!
    gql_no_gen = {"rcsb_id": "8NG1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "rcsb_entry_info": {"polymer_entity_count": 1, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2}, "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDE"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]}
    raw_no_gen = cen.parse_rcsb_graphql_entry_to_raw(gql_no_gen)
    c_pf = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[raw_no_gen],
        retrieval_completeness=_full_comp([]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]}, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # BMRB FAILED despite claimed global_loc_sources_complete=True -> derived aux_e1_complete=False!
    comp_bmrb_fail = _full_comp(["XR1"]); comp_bmrb_fail["queried_sources"]["BMRB"] = "FAILED"; comp_bmrb_fail["queried_sources"]["SASBDB"] = "COMPLETE_HITS"
    comp_bmrb_fail["source_accounting"] = {"RCSB_SEARCH": {"raw_count": 1, "unique_count": 1, "unique_keys_sha256": cen.sha256_canonical(["XR1"])}}
    c_bf = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_bmrb_fail, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]}, s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    str_bool_rej = False
    try:
        cen.derive_retrieval_completeness_strict({"frame_complete": "false", "queried_sources": {}}, in_frame_ids=[], n_parse_failure_entries=0)
    except cen.Gate0AInputError:
        str_bool_rej = True
    u12_ok = (
        c_pf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and (not c_bf["retrieval_completeness_ledger"]["all_in_frame_e1_aux_complete"])
        and c_bf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6"
        and str_bool_rej
    )
    tests["u12_itemized_completeness_parse_fail_downgrade_and_bmrb_override"] = {
        "parse_fail_route": c_pf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "bmrb_fail_route": c_bf["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"], "pass": u12_ok,
    }

    # u13: Codex #1 §391.4.4: BA1 missing declared count / unaccounted asym_id rejected; Search dup `X,X,Y` rejected; EPMC drift `26->27` & `0 with rows` rejected; SASBDB/BMRB missing field rejected!
    def _t_err(fn: Any, needle: str) -> bool:
        try:
            fn()
            return False
        except cen.Gate0ATransportError as exc:
            return needle in str(exc)

    gql_no_decl = {"rcsb_id": "8ND1", "rcsb_accession_info": {"initial_release_date": "2025-10-01T00:00:00Z"}, "rcsb_entry_info": {"polymer_entity_count": 1, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "Z_UNK"], "oper_expression": "1"}], "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}}]}], "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1"}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDE"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}]}
    raw_nd = cen.parse_rcsb_graphql_entry_to_raw(gql_no_decl)
    s_dup_rej = _t_err(lambda: cen.fetch_rcsb_post_cutoff_rnp_ids(lambda u, p: {"total_count": 2, "result_set": [{"identifier": "X"}, {"identifier": "X"}, {"identifier": "Y"}]}, snapshot_date_iso="2026-12-31"), "ERR_RCSB_SEARCH_RAW_COUNT_MISMATCH")
    def _epmc_drift(u: str, p: Any = None) -> Any:
        if "cursorMark=%2A" in u:
            return {"hitCount": 26, "nextCursorMark": "C2", "resultList": {"result": [{"id": f"P{i}"} for i in range(25)]}}
        return {"hitCount": 27, "nextCursorMark": "C2", "resultList": {"result": [{"id": "P25"}]}}
    ep_drift_rej = _t_err(lambda: cen.fetch_epmc_mentions_for_pdb(_epmc_drift, "8SY1"), "ERR_EPMC_HITCOUNT_DRIFT")
    ep_zero_rows_rej = _t_err(lambda: cen.fetch_epmc_mentions_for_pdb(lambda u, p: {"hitCount": 0, "nextCursorMark": "*", "resultList": {"result": [{"id": "P0"}]}}, "8SY1"), "ERR_EPMC_ZERO_HITCOUNT_WITH_ROWS")
    sas_miss_rej = _t_err(
        lambda: cen.index_sasbdb_summaries_metadata(lambda u, p: (["SASD001"] if u == cen.SASBDB_RNA_CODES_URL else {"code": "SASD001", "pdb_ids": []})),
        "ERR_MISSING_REQUIRED_FIELD",
    )
    bmrb_miss_rej = _t_err(lambda: cen.fetch_bmrb_pdb_mapping(lambda u, p: [{"pdb_id": "8SY1"}]), "ERR_MISSING_REQUIRED_FIELD")
    u13_ok = (
        "PARSE_BA1_MISSING_DECLARED_INSTANCE_COUNT" in raw_nd["parse_errors"]
        and any("PARSE_BA1_UNACCOUNTED_GEN_ASYM_ID" in e for e in raw_nd["parse_errors"])
        and s_dup_rej and ep_drift_rej and ep_zero_rows_rej and sas_miss_rej and bmrb_miss_rej
    )
    tests["u13_codex1_ba1_declared_count_unaccounted_asym_search_dup_and_epmc_drift"] = {"pass": u13_ok}

    # u14: Codex #1 §391.5 & #2 #3 (`judge.py`): Permutation-invariant same-key semantic conflict quarantine, no field fallbacks, negative provenance required, & paired E2 compat!
    s_true = _mk_verified_adj("9J1", "scattering", "SAS:1", rec_id="ADJ_SAME", paired_loc_key="LOC:1", e2_compat=True)
    s_false = _mk_verified_adj("9J1", "scattering", "SAS:1", rec_id="ADJ_SAME", paired_loc_key="LOC:1", e2_compat=False)
    r_ord1 = reg.resolve_entry_modality_status([s_true, s_false], modality="scattering", retrieval_complete=True)
    r_ord2 = reg.resolve_entry_modality_status([s_false, s_true], modality="scattering", retrieval_complete=True)
    # Unsubstantiated negative ruling (missing reviewer_id/rationale) CANNOT shrink G_max -> stays unresolved!
    neg_unsub = reg.adjudicate_single_evidence_record({"record_id": "N1", "stable_record_key": "K1", "source_db": "BMRB", "source_timestamp": "2026-01-01", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True}, modality="localization")
    # Invalid/future timestamp or missing stable_record_key cannot verify!
    bad_ts = reg.adjudicate_single_evidence_record(_mk_verified_adj("9J1", "localization", "L1", source_ts="unknown"), modality="localization", authorized_capture_date_iso="2026-12-31")
    fut_ts = reg.adjudicate_single_evidence_record(_mk_verified_adj("9J1", "localization", "L1", source_ts="2027-01-05"), modality="localization", authorized_capture_date_iso="2026-12-31")
    # Scattering flag=True CANNOT override mismatched construct_identity_ref!
    cart_mism = reg.build_cartesian_registry([{
        "entry_id": "9MM", "in_frame": True, "method": "X-ray", "loc_retrieval_complete": True, "scat_retrieval_complete": True,
        "localization_records": [_mk_verified_adj("9MM", "localization", "LOC:1", construct_ref="C_A", state_ref="S_A")],
        "scattering_records": [_mk_verified_adj("9MM", "scattering", "SAS:1", construct_ref="C_B", state_ref="S_B", paired_loc_key="LOC:1", e2_compat=True)],
    }])
    u14_ok = (
        r_ord1["base_status"] == "unresolved" and r_ord2["base_status"] == "unresolved"
        and len(r_ord1["quarantined_conflicts"]) == 1 and len(r_ord2["quarantined_conflicts"]) == 1
        and reg.sha256_canonical(r_ord1) == reg.sha256_canonical(r_ord2)
        and neg_unsub["tier_status"] == "unresolved"
        and bad_ts["tier_status"] == "unresolved" and fut_ts["tier_status"] == "unresolved"
        and cart_mism["in_frame_records"][0]["e1_question_eligibility"] == "VERIFIED"
        and cart_mism["in_frame_records"][0]["e2_question_eligibility"] == "UNRESOLVED"
        and cart_mism["nested_verified_summary"]["double_verified_compat_unverified"] == 1
    )
    tests["u14_codex1_judge_permutation_invariant_neg_prov_and_paired_e2_compat"] = {
        "perm_invariant_sha_eq": (reg.sha256_canonical(r_ord1) == reg.sha256_canonical(r_ord2)),
        "neg_unsub": neg_unsub["tier_status"], "mism_e2": cart_mism["in_frame_records"][0]["e2_question_eligibility"], "pass": u14_ok,
    }

    # u15: Exact `#7B` R1 <= R2 <= R3 <= R4 + production H80 rejects <80, empty entity lists, & 9U47!
    exp15 = cen.compute_exact_card7b_r1_to_r4_exposure(
        target_entry_ids=["E1", "E2", "E3", "E4", "E5"],
        entry_prot_entities={"H1": ["pH"], "E1": ["p1"], "E2": ["p2"], "E3": ["p3"], "B1": ["p3", "pB"], "E4": ["p4"], "E5": []},
        historical_entry_ids=["H1"], s_entity_edges=[("pH", "p1"), ("pB", "p4")], p_entity_edges=[("p1", "p2"), ("p2", "p3")], protein_graph_complete=True,
    )
    pe15 = exp15["per_entry_exposure"]
    prod_lt80_rej = prod_empty_rej = False
    try:
        cen.validate_historical_80_manifest_production({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": ["H1"], "entry_to_protein_entities": {"H1": ["H1_1"]}})
    except cen.Gate0AInputError:
        prod_lt80_rej = True
    try:
        cen.validate_historical_80_manifest_production({"schema": cen.HISTORICAL_80_MANIFEST_SCHEMA, "historical_80_pdb_ids": [f"H{i:03d}" for i in range(80)], "entry_to_protein_entities": {f"H{i:03d}": [] for i in range(80)}})
    except cen.Gate0AInputError:
        prod_empty_rej = True
    u15_ok = (
        pe15["E1"]["R1_status"] == "EXPOSED" and pe15["E2"]["R1_status"] == "UNEXPOSED" and pe15["E2"]["R2_status"] == "EXPOSED"
        and pe15["E3"]["R2_status"] == "UNEXPOSED" and pe15["E3"]["R3_status"] == "EXPOSED"
        and pe15["E4"]["R3_status"] == "UNEXPOSED" and pe15["E4"]["R4_status"] == "EXPOSED"
        and pe15["E5"]["R2_status"] == "EXPOSURE_UNKNOWN"
        and prod_lt80_rej and prod_empty_rej
    )
    tests["u15_exact_card7b_r1_r4_empty_target_unknown_and_strict_prod_h80"] = {"pass": u15_ok}

    # u16: Hardened Clash transport preserves received `raw_sha256` & `body_read_status` EVEN on JSON parse failure!
    good_env = {"http_proxy": "http://127.0.0.1:7890", "HTTP_PROXY": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890", "HTTPS_PROXY": "http://127.0.0.1:7890", "no_proxy": "localhost,127.0.0.1,::1", "NO_PROXY": "localhost,127.0.0.1,::1"}
    parse_log: List[Dict[str, Any]] = []
    class _BadJsonResp:
        status = 200
        headers = {"Content-Type": "application/json"}
        def read(self, n: int = -1) -> bytes:
            return b'{"a":1,"a":2}'
        def __enter__(self) -> "_BadJsonResp":
            return self
        def __exit__(self, *a: Any) -> None:
            pass
    t_badj = cen.make_clash_metadata_transport(audit_log=parse_log, proxy_check_fn=lambda probe_tcp=True: good_env, sleep_fn=lambda s: None, opener_open_fn=lambda req, timeout=30: _BadJsonResp())
    badj_caught = _t_err(lambda: t_badj(cen.SASBDB_RNA_CODES_URL, batch_key="sas_rna_codes"), "ERR_JSON_PARSE_FAILED")
    u16_ok = (
        badj_caught and len(parse_log) == 1
        and parse_log[0]["body_read_status"] == "READ_NONEMPTY"
        and parse_log[0]["raw_bytes"] == 13
        and parse_log[0]["raw_sha256"] == hashlib.sha256(b'{"a":1,"a":2}').hexdigest()
        and _t_err(lambda: cen.validate_metadata_only_request("https://files.rcsb.org/download/9U47.cif", method="GET"), "ERR_RAW_DATA_DOWNLOAD_FORBIDDEN")
    )
    tests["u16_clash_transport_preserves_raw_sha_on_parse_error"] = {"log_status": parse_log[0]["body_read_status"], "pass": u16_ok}

    # u17: BOTH `mock_mmseqs.sh` AND `mock_cmscan.sh` subprocess substitutes + full-length diagonal self-hit check (`Codex #1 §391.4.3 & §391.6`)!
    tmp_t = Path(tempfile.mkdtemp(prefix="c8_g0a_tool3_"))
    try:
        os.chmod(tmp_t, 0o777)
        mock_mm = tmp_t / "mock_mmseqs.sh"
        mock_mm.write_text("#!/bin/sh\nprintf 'P1\\tP1\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP2\\tP2\\t1.0\\t100\\t1\\t100\\t100\\t1\\t100\\t100\\nP1\\tP2\\t0.45\\t60\\t1\\t60\\t100\\t1\\t60\\t100\\n' > \"$1\"\n", encoding="utf-8")
        mock_cm = tmp_t / "mock_cmscan.sh"
        mock_cm.write_text("#!/bin/sh\nprintf '# cmscan\\ntRNA RF00005 E001 - cm 1 70 1 70 + no 1 0.5 0.0 80.0 1.2e-18 !\\n' > \"$1\"\n", encoding="utf-8")
        os.chmod(mock_mm, 0o755); os.chmod(mock_cm, 0o755)
        mm_out = tmp_t / "mm.tsv"; cm_out = tmp_t / "cm.tblout"
        mm_rec = cen.run_isolated_local_tool_subprocess(tool_name="mock_mmseqs", binary_path=mock_mm, expected_binary_sha256=_stdlib_sha256_file(mock_mm), argv_args=[str(mm_out)], expected_output_path=mm_out, drop_to_nobody_if_root=True)
        cm_rec = cen.run_isolated_local_tool_subprocess(tool_name="mock_cmscan", binary_path=mock_cm, expected_binary_sha256=_stdlib_sha256_file(mock_cm), argv_args=[str(cm_out)], expected_output_path=cm_out, drop_to_nobody_if_root=True)
        mm_edges, mm_aud = cen.parse_mmseqs_bilateral_hits(mm_out.read_text(encoding="utf-8").splitlines(), valid_entity_ids={"P1", "P2"})
        # Truncated diagonal self-hit MUST fail `complete=False`!
        _, mm_trunc = cen.parse_mmseqs_bilateral_hits(["P1\tP1\t1.0\t50\t1\t50\t100\t1\t50\t100"], valid_entity_ids={"P1"})
        cm_hits, cm_aud = cen.parse_cmscan_rfam_tblout(cm_out.read_text(encoding="utf-8").splitlines())
        u17_ok = (mm_rec["returncode"] == 0 and cm_rec["returncode"] == 0 and mm_edges == [("P1", "P2")] and mm_aud["complete"] and (not mm_trunc["complete"]) and cm_hits == {"E001": ["RF00005"]})
        tests["u17_both_mmseqs_and_cmscan_subprocesses_and_full_self_hit"] = {"mm_ok": mm_aud["complete"], "trunc_rejected": (not mm_trunc["complete"]), "cm_hits": cm_hits, "pass": u17_ok}
    finally:
        shutil.rmtree(tmp_t, ignore_errors=True)

    # u18: Full end-to-end synthetic multi-method offline census + audited adjudication replay
    def _mk_gql(rid: str, rel: str, meth: str, doi: str, pmid: int, up: str, rel_dbs: List[Dict[str, Any]]) -> Dict[str, Any]:
        _em_u17 = ("X-ray" if "X-RAY" in meth.upper() else ("EM" if "ELECTRON" in meth.upper() else ("NMR" if "NMR" in meth.upper() else "Other")))
        return {
            "rcsb_id": rid, "rcsb_accession_info": {"initial_release_date": f"{rel}T00:00:00Z"},
            "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": _em_u17},
            "exptl": [{"method": meth}], "rcsb_primary_citation": {"pdbx_database_id_DOI": doi, "pdbx_database_id_PubMed": pmid, "title": rid},
            "pdbx_database_related": rel_dbs,
            "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                            "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B", "L1"], "oper_expression": "1"}],
                            "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                                                         {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}}],
                            "nonpolymer_entity_instances": [{"rcsb_nonpolymer_entity_instance_container_identifiers": {"asym_id": "L1"}}]}],
            "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": [up]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDEFGHIKL"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]},
                                 {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2"}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "ACGUACGUACGU"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]}],
        }
    gql_e2e = [
        _mk_gql("8SY1", "2025-10-01", "X-RAY DIFFRACTION", "10.1/sy1", 9001, "P11111", []),
        _mk_gql("8SY2", "2025-11-01", "ELECTRON MICROSCOPY", "10.1/sy2", 9002, "P22222", []),
        _mk_gql("8SY3", "2025-12-01", "SOLUTION NMR", "10.1/sy3", 9003, "P33333", [{"db_name": "BMRB", "db_id": "31000", "content_type": "unspecified"}]),
    ]
    def _mock_e2e(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        cen.validate_metadata_only_request(url, method=("POST" if payload is not None else "GET"))
        if url == cen.RCSB_SEARCH_URL:
            return {"total_count": 3, "result_set": [{"identifier": "8SY1"}, {"identifier": "8SY2"}, {"identifier": "8SY3"}]}
        if url == cen.RCSB_GRAPHQL_URL:
            return {"data": {"entries": gql_e2e}}
        if url == cen.SASBDB_RNA_CODES_URL:
            return [{"code": "SASDSY1"}]
        if url == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDSY1.json/":
            return {"code": "SASDSY1", "experiment_type": "SAXS", "pdb_ids": [], "uniprot_ids": ["P11111"], "dois": ["10.1/indep"], "pmids": [], "q_min": 0.01, "q_max": 0.35}
        if url == cen.BMRB_PDB_MAP_URL:
            return [{"pdb_id": "8SY3", "bmrb_ids": ["31000"]}]
        if url.startswith(cen.EPMC_SEARCH_BASE_URL):
            if "8SY1" in url:
                return {"hitCount": 1, "nextCursorMark": "*", "resultList": {"result": [{"id": "PM9999", "pmid": "9999", "doi": "10.1/xl1", "title": "XL-MS", "abstractText": "XL-MS and SAXS"}]}}
            return {"hitCount": 0, "nextCursorMark": "*", "resultList": {"result": []}}
        raise RuntimeError(f"UNEXPECTED:{url}")

    m_ids, m_smeta = cen.fetch_rcsb_post_cutoff_rnp_ids(_mock_e2e, snapshot_date_iso="2026-12-31")
    m_raw = cen.fetch_rcsb_entries_metadata(_mock_e2e, m_ids)
    m_sas = cen.index_sasbdb_summaries_metadata(_mock_e2e)
    m_bmrb = cen.fetch_bmrb_pdb_mapping(_mock_e2e)
    pe_c: Dict[str, Any] = {}
    for r in m_raw:
        r["bmrb_ids"] = m_bmrb.get(r["entry_id"], [])
        r["sasbdb_matches"] = cen.match_sasbdb_for_entry(r, m_sas)
        eps, ep_m = cen.fetch_epmc_mentions_for_pdb(_mock_e2e, r["entry_id"], r.get("primary_doi"))
        r["epmc_abstracts"] = eps
        pe_c[r["entry_id"]] = {"localization_complete": ep_m["complete"], "scattering_complete": ep_m["complete"]}
    syn_census = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=m_raw,
        retrieval_completeness={"frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True, "per_entry_modality_complete": pe_c, "queried_sources": {"RCSB_SEARCH": m_smeta["status"], "RCSB_GRAPHQL": "COMPLETE", "SASBDB": m_sas["status"], "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"}, "source_accounting": {"RCSB_SEARCH": {"raw_count": m_smeta["total_count"], "unique_count": m_smeta["total_count"], "unique_keys_sha256": m_smeta["unique_keys_sha256"]}}},
        ncbi_parents=syn_nodes, historical_entry_ids=["HIST1"],
        entry_prot_entities={"HIST1": ["HIST1_1"], "8SY1": ["8SY1_1"], "8SY2": ["8SY2_1"], "8SY3": ["8SY3_1"]},
        s_entity_edges=[("HIST1_1", "8SY2_1")], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"8SY1": "RFAM_NO_HIT", "8SY2": "RFAM_NO_HIT", "8SY3": "RFAM_NO_HIT"},
        adjudication_manifest={"schema": cen.ADJUDICATION_MANIFEST_SCHEMA, "records": [
            _mk_verified_adj("8SY1", "localization", "EPMC_LOC:PM9999"),
            _mk_verified_adj("8SY1", "scattering", "SASBDB:SASDSY1", paired_loc_key="EPMC_LOC:PM9999"),
            {"entry_id": "8SY3", "modality": "localization", "record_id": "ADJ_CIRC", "stable_record_key": "BMRB:31000", "source_db": "BMRB", "source_timestamp": "2026-01-01T00:00:00Z", "reviewer_id": "R1", "evidence_rationale": "Used in NMR solve", "adjudication_mode": "audited_adjudication_manifest", "forward_circular": True},
        ]},
    )
    r2_e1 = syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_denominators"]
    r2_e2 = syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E2_denominators"]
    u18_ok = (r2_e1["G_min"] == 1 and r2_e1["G_max"] == 1 and r2_e2["G_min"] == 1 and r2_e2["G_max"] == 1 and syn_census["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6")
    tests["u18_end_to_end_synthetic_census_and_nonpolymer_accounting"] = {"r2_e1_G": [r2_e1["G_min"], r2_e1["G_max"]], "r2_e2_G": [r2_e2["G_min"], r2_e2["G_max"]], "pass": u18_ok}


    # u19: Full-Payload Itemized-Recomputation Once-Only Ledger (`Codex #1 §395.4`, `Codex #2 §233 #1–#2`):
    #   - Validates BOTH framework sources (`RCSB_SEARCH` & `RCSB_GRAPHQL`) counts & raw ID digest;
    #   - Recomputes 4x4 matrix, R1..R4 strata, method counts, and worklist counts from itemized rows;
    #   - Verifies 4 distinct outcomes: COMPLETED_PROVEN_SCIENTIFIC_STOP, COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD
    #     (missing per-entry completeness!), FAILED_RETRIEVAL_OR_LOCAL_STEP, AND rejects GraphQL 479!=480 /
    #     tampered 4x4 matrix / conflated outcome (`FAILED_HALTED`)!
    tmp_dir = Path(tempfile.mkdtemp(prefix="c8_g0a_lc7_"))
    u19_full_root_0444_checked = (os.geteuid() == 0)
    try:
        is_root = u19_full_root_0444_checked
        bdir = tmp_dir / "bound"; bdir.mkdir()
        fake_bound: Dict[str, Path] = {}
        f_shas: Dict[str, str] = {}
        for bk, fn in (
            ("prelock", "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md"),
            ("stage2_report", "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md"),
            ("annex", "PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_9.md"),
            ("power", "card8_gate0a_power_v1_9.py"),
            ("registry", "card8_gate0a_registry_v1_9.py"),
            ("census", "card8_gate0a_census_v1_9.py"),
            ("controller", "run_card8_gate0a_controller_v1_9.py"),
        ):
            fp = bdir / fn
            fp.write_text(f"MOCK_G0A_V7_{bk}\n", encoding="utf-8")
            if is_root:
                os.chown(fp, 0, 0); os.chmod(fp, 0o444)
            fake_bound[bk] = fp; f_shas[bk] = _stdlib_sha256_file(fp)

        la_body = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {
                k: {"path": f"/synth/assets/{k}", "bytes": 1024, "sha256": hashlib.sha256(f"ASSET_{k}".encode()).hexdigest(), "version": "1.0-synth"}
                for k in REQUIRED_LOCAL_ASSET_KEYS
            },
            "rfam_cm_index_files": {
                k: {"path": f"/synth/rfam/{k}", "bytes": 512, "sha256": hashlib.sha256(f"RFIDX_{k}".encode()).hexdigest(), "version": "14.9-synth"}
                for k in REQUIRED_RFAM_INDEX_KEYS
            },
            "rfam_provenance_ledger": {"path": "/synth/rfam/ledger.json", "bytes": 256, "sha256": hashlib.sha256(b"RFLEDGER").hexdigest(), "version": "1.0-synth"},
        }
        la_f = tmp_dir / "local_assets.json"; la_f.write_bytes(_stdlib_canonical_bytes(la_body))
        h80_ids_ok = [f"H{i:03d}" for i in range(80)]
        h80_src_ledgers = {
            k: {"path": f"/synth/h80/{k}.json", "bytes": 2048, "sha256": hashlib.sha256(f"LED_{k}".encode()).hexdigest(), "version": "1.0-synth"}
            for k in REQUIRED_H80_LEDGER_KEYS
        }
        h80_body = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "source_ledgers": h80_src_ledgers,
            "historical_80_pdb_ids": h80_ids_ok,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_ids_ok},
            "entity_to_prot_seq_sha256": {f"{h}_1": hashlib.sha256(f"SEQ_{h}_1".encode()).hexdigest() for h in h80_ids_ok},
        }
        h80_f = tmp_dir / "h80.json"; h80_f.write_bytes(_stdlib_canonical_bytes(h80_body))
        h80_bad9u = tmp_dir / "h80_bad.json"
        h80_bad9u_ids = ["9U47"] + h80_ids_ok[1:]
        h80_bad9u.write_bytes(_stdlib_canonical_bytes({
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "source_ledgers": h80_src_ledgers,
            "historical_80_pdb_ids": h80_bad9u_ids,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_bad9u_ids},
            "entity_to_prot_seq_sha256": {f"{h}_1": hashlib.sha256(f"SEQ_{h}_1".encode()).hexdigest() for h in h80_bad9u_ids},
        }))
        if is_root:
            for rf in (la_f, h80_f, h80_bad9u):
                os.chown(rf, 0, 0); os.chmod(rf, 0o444)

        man_body = {
            "schema": LIVE_MANIFEST_SCHEMA, "run_id": "RUN_SYNTH_V7_001",
            "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_APPROVAL_ONLY", "budgets": {"max_total_requests": 100, "max_wall_s": 60},
            "local_assets_manifest_path": str(la_f), "local_assets_manifest_sha256": _stdlib_sha256_file(la_f),
            "historical_80_manifest_path": str(h80_f), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_f),
            "files_sha256": f_shas,
        }
        man_f = tmp_dir / "man.json"; man_f.write_bytes(_stdlib_canonical_bytes(man_body))
        man_bad9u = tmp_dir / "man_bad9u.json"
        man_bad9u.write_bytes(_stdlib_canonical_bytes(dict(man_body, historical_80_manifest_path=str(h80_bad9u), historical_80_manifest_sha256=_stdlib_sha256_file(h80_bad9u))))
        if is_root:
            for mf in (man_f, man_bad9u):
                os.chown(mf, 0, 0); os.chmod(mf, 0o444)

        # (a) Bad H80 manifest (9U47) rejected BEFORE START_LOCK
        ld0 = tmp_dir / "l0"; ld0.mkdir()
        bad9u_caught = False
        try:
            verify_live_preconditions_and_acquire_lock(lock_dir=ld0, out_path=ld0 / "o.json", annex_path=fake_bound["annex"], manifest_path=man_bad9u, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
        except RuntimeError as exc:
            bad9u_caught = ("ERR_HISTORICAL80_CONTAINS_9U47" in str(exc))
        zero_cons = not (ld0 / LIVE_START_LOCK_NAME).exists()

        # Synthetic census with 5 sources COMPLETE but missing one per_entry_modality_complete -> INCOMPLETE_OR_UNPROVEN!
        comp_miss_pe = _full_comp(["XR1"])  # NM1 missing from per_entry_modality_complete!
        comp_miss_pe["queried_sources"]["SASBDB"] = "COMPLETE_HITS"
        comp_miss_pe["source_accounting"] = {"RCSB_SEARCH": {"raw_count": 2, "unique_count": 2, "unique_keys_sha256": cen.sha256_canonical(["NM1", "XR1"])}}
        c_miss_pe = cen.run_gate0a_census_core(
            snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
            retrieval_completeness=comp_miss_pe, ncbi_parents=syn_nodes,
            historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
            s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
            rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        )

        def _mk_full_receipt(lc_s: Dict[str, Any], census_obj: Dict[str, Any], outcome: str, *, bad_gql_cnt: bool = False, tamper_mat: bool = False) -> Dict[str, Any]:
            c_copy = json.loads(json.dumps(census_obj))
            if tamper_mat:
                c_copy["cartesian_registry"]["cartesian_4x4_counts"]["E1_verified"]["E2_scat_verified"] += 99
            qs_c = c_copy["retrieval_completeness_ledger"]["queried_sources"]
            n_tot_c = c_copy["cartesian_registry"]["n_total_entries_input"]
            raw_sha_c = c_copy["retrieval_completeness_ledger"]["raw_entry_ids_sha256"]
            src_r = {}
            for sn in REQUIRED_FIVE_SOURCES:
                st_s = qs_c[sn]
                if sn in REQUIRED_FRAMEWORK_SOURCES:
                    cnt = (0 if st_s == "COMPLETE_ZERO" else (max(0, n_tot_c - 1) if (sn == "RCSB_GRAPHQL" and bad_gql_cnt) else n_tot_c))
                    src_r[sn] = {"status": st_s, "raw_count": cnt, "unique_count": cnt, "unique_keys_sha256": raw_sha_c, "payload_sha256": hashlib.sha256(f"SRC_{sn}".encode()).hexdigest()}
                else:
                    cnt = 0 if st_s == "COMPLETE_ZERO" else 1
                    rec_s = {"status": st_s, "raw_count": cnt, "unique_count": cnt, "payload_sha256": hashlib.sha256(f"SRC_{sn}".encode()).hexdigest()}
                    if sn == "SASBDB":
                        n_in_c = c_copy["cartesian_registry"]["n_in_frame_entries"]
                        p2_syn = ("SKIPPED_ZERO_IN_FRAME" if n_in_c == 0 else ("COMPLETE_ZERO_CODES" if cnt == 0 else "COMPLETE_ALL_SUMMARIES"))
                        sp_syn = 0 if n_in_c == 0 else cnt
                        rec_s.update({
                            "sasbdb_retrieval_scope": SASBDB_REQUIRED_SCOPE,
                            "exhaustive_all_sasbdb_claimed": False,
                            "zero_404_as_empty_heuristic": True,
                            "sasbdb_phase2_summaries_status": p2_syn,
                            "n_rna_codes": cnt, "n_rcsb_related_sas_codes": 0, "n_union_codes": cnt,
                            "n_summaries_planned": sp_syn, "n_summaries_attempted_codes": sp_syn,
                            "n_summaries_parsed_ok": sp_syn, "n_summaries_fetched": sp_syn,
                        })
                    src_r[sn] = rec_s
            step_bind = {"taxonomy_nodes_dmp": "nodes_dmp", "mmseqs_protein_graph": "mmseqs_bin", "cmscan_rfam_14_9": "cmscan_bin", "ba1_ccd_accounting": "protenix_ccd"}
            stp_r = {
                stp: {
                    "status": "COMPLETED", "returncode": 0,
                    "asset_sha256": lc_s["validated_local_assets"][ak]["sha256"],
                    "output_sha256": hashlib.sha256(f"OUT_{stp}".encode()).hexdigest(),
                }
                for stp, ak in step_bind.items()
            }
            r2_c = c_copy["stratified_by_deexposure_rule_R1_to_R4"]["R2"]
            det = {
                "schema": LIVE_RECEIPT_SCHEMA,
                "run_id": lc_s["run_id"],
                "manifest_sha256": lc_s["manifest_info"]["sha256"],
                "local_assets_manifest_sha256": lc_s["referenced_manifests"]["local_assets"]["sha256"],
                "historical_80_manifest_sha256": lc_s["referenced_manifests"]["historical_80"]["sha256"],
                "run_outcome": outcome,
                "primary_r2_e1_routing": r2_c["unexposed_E1_routing"]["routing_decision"],
                "primary_r2_e2_routing": r2_c["unexposed_E2_routing"]["routing_decision"],
                "source_fetch_receipts": src_r,
                "historical_80_fetch_receipt": {
                    "status": "COMPLETE_80",
                    "isolated_from_window_denominator_n_tot": True,
                    "n_requested": 80, "n_fetched": 80,
                    "unique_keys_sha256": hashlib.sha256(_stdlib_canonical_bytes(lc_s["validated_h80"]["historical_ids"])).hexdigest(),
                    "n_entities_expected": 80, "n_entities_verified": 80,
                    "seq_sha_mismatches": [], "requests_used": 2, "max_requests": 10,
                    "payload_sha256": hashlib.sha256(b"SYNTH_H80_PAYLOAD").hexdigest(),
                },
                "local_step_receipts": stp_r,
                "census_payload": c_copy,
            }
            return {"deterministic_payload": det, "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det)).hexdigest()}

        def _run_case(sub: str, census_obj: Dict[str, Any], outcome: str, **kw: Any) -> Tuple[int, Dict[str, Any]]:
            ld = tmp_dir / sub; ld.mkdir()
            lc = verify_live_preconditions_and_acquire_lock(lock_dir=ld, out_path=ld / "r.json", annex_path=fake_bound["annex"], manifest_path=man_f, ctrl_env=ctrl_env, expected_bound_paths=fake_bound, require_root_0444_check=is_root)
            rc = _execute_live_with_terminal_ledger(
                out_path=ld / "r.json", ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, _mk_full_receipt(lc_state, census_obj, outcome, **kw)) and 0),
            )
            return rc, json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))

        # (b) Complete clean proven scientific stop -> COMPLETED_ONCE_VERIFIED (`COMPLETED_PROVEN_SCIENTIFIC_STOP`)
        rc1, t1 = _run_case("l1", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP")
        # (c) Missing per_entry_modality_complete (5 sources COMPLETE!) -> COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN!
        rc2, t2 = _run_case("l2", c_miss_pe, "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD")
        # (d) Misclassifying missing per_entry_modality_complete as COMPLETED_PROVEN_SCIENTIFIC_STOP -> FAILED_HALTED!
        rc3, t3 = _run_case("l3", c_miss_pe, "COMPLETED_PROVEN_SCIENTIFIC_STOP")
        # (e) Clean retrieval failure (`c_bf` BMRB=FAILED) -> COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE
        rc4, t4 = _run_case("l4", c_bf, "FAILED_RETRIEVAL_OR_LOCAL_STEP")
        # (f) GraphQL count 2 != 3 mismatch -> FAILED_HALTED!
        rc5, t5 = _run_case("l5", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP", bad_gql_cnt=True)
        # (g) Tampered 4x4 matrix mismatch against itemized records -> FAILED_HALTED!
        rc6, t6 = _run_case("l6", syn_census, "COMPLETED_PROVEN_SCIENTIFIC_STOP", tamper_mat=True)

        u19_ok = (
            bad9u_caught and zero_cons
            and rc1 == 0 and t1["state"] == "COMPLETED_ONCE_VERIFIED" and t1["run_outcome"] == "COMPLETED_PROVEN_SCIENTIFIC_STOP"
            and rc2 == 0 and t2["state"] == "COMPLETED_ONCE_VERIFIED_INCOMPLETE_OR_UNPROVEN" and t2["missing_per_entry_completeness_ids"] == ["NM1"]
            and rc3 == 2 and t3["state"] == "FAILED_HALTED"
            and rc4 == 0 and t4["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rc5 == 2 and t5["state"] == "FAILED_HALTED"
            and rc6 == 2 and t6["state"] == "FAILED_HALTED"
        )
        tests["u19_full_payload_itemized_recomp_and_4way_outcome_ledger"] = {
            "proven_stop": t1["state"], "missing_pe_state": t2["state"],
            "conflate_pe_rej": t3["state"], "gql_mismatch_rej": t5["state"], "tamper_mat_rej": t6["state"], "pass": u19_ok,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # u20: Complete worklist truncation warning wording (`TRUNCATED_VIEW_ONLY`) + Stage I/II frozen SHA bindings
    pre_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_GATE0_PRELOCK_V1_0.md")
    s2_sha = _stdlib_sha256_file(PARENT_CARD8_DIR / "PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md")
    c_wl_cap = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr, one_nm],
        retrieval_completeness=_full_comp(["XR1", "NM1"]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"], "NM1": ["NM1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT", "NM1": "RFAM_NO_HIT"},
        max_worklist_items=1,
    )
    wl_s = c_wl_cap["bounded_unresolved_adjudication_worklist"]
    u20_ok = (
        pre_sha == cen.PRELOCK_V1_0_SHA256 and s2_sha == cen.STAGE2_REPORT_V1_0_SHA256
        and wl_s["truncated"] is True and wl_s["unemitted_item_count"] == (wl_s["total_items"] - 1)
        and wl_s["termination_criterion"].startswith("TRUNCATED_VIEW_ONLY:") and len(wl_s["counts_by_kind"]) >= 2
    )
    tests["u20_worklist_truncation_warning_and_stage12_sha_binding"] = {
        "wl_total": wl_s["total_items"], "wl_unemitted": wl_s["unemitted_item_count"],
        "trunc_warn_ok": wl_s["termination_criterion"].startswith("TRUNCATED_VIEW_ONLY:"), "pass": u20_ok,
    }

    # u21: Codex #1 §393.3 #1-2 (`logic.py`, `test.py`, `xor_off`) & Codex #2 §231 #1:
    #   - 15-bit (32768 > 16384) out-of-stratum contradiction (shared_decision_group + at_least_one + mutex) -> REJECTED!
    #   - 15-leaf D+xor+2 implications out-of-stratum contradiction -> REJECTED!
    #   - Feasible out-of-stratum `xor_off` (`{A}` stratum, out-of-stratum `B, C, D` XOR) & empty projection ->
    #     min/max global witnesses contain ALL mandatory verified nodes + chosen out-of-stratum edge!
    #   - Budget-exceeded out-of-stratum component (`exact_feasibility_step_cap=1`) -> UNPROVEN_BUDGET_EXCEEDED ->
    #     STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY (NEVER ELIGIBLE, NEVER EMPTY, NEVER PROVEN_FAIL_EXACT_WITNESS)!
    r480_in = [
        {"entry_id": f"S{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CS{i:03d}", "representative_sort_key": f"S{i:03d}"}
        for i in range(480)
    ]
    s480_ids = [r["entry_id"] for r in r480_in]
    out_logic = (
        [{"entry_id": "VOUT", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CVO", "representative_sort_key": "VOUT"}]
        + [{"entry_id": f"UOUT{j:02d}", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CUO{j:02d}", "representative_sort_key": f"UOUT{j:02d}"} for j in range(13)]
    )
    logic_infeas_caught = False
    try:
        reg.solve_four_denominators_for_question(
            r480_in + out_logic, question="E1", stratum_entry_ids=s480_ids,
            unresolved_pairwise_edges=[("VOUT", "UOUT00"), ("VOUT", "UOUT01")],
            scenario_constraints=[
                {"kind": "shared_decision_group", "nodes": ["VOUT"] + [f"UOUT{j:02d}" for j in range(13)]},
                {"kind": "at_least_one_edge_group", "edges": [["VOUT", "UOUT00"]]},
                {"kind": "at_least_one_edge_group", "edges": [["VOUT", "UOUT01"]]},
                {"kind": "mutex_edge_group", "edges": [["VOUT", "UOUT00"], ["VOUT", "UOUT01"]]},
            ],
        )
    except reg.Gate0ARegistryError as exc:
        logic_infeas_caught = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    out_c2 = (
        [{"entry_id": "DCEN", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CDC", "representative_sort_key": "DCEN"}]
        + [{"entry_id": f"DLF{j:02d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"CDL{j:02d}", "representative_sort_key": f"DLF{j:02d}"} for j in range(15)]
    )
    c2_15leaf_caught = False
    try:
        reg.solve_four_denominators_for_question(
            r480_in + out_c2, question="E1", stratum_entry_ids=s480_ids,
            unresolved_pairwise_edges=[("DCEN", f"DLF{j:02d}") for j in range(15)],
            scenario_constraints=[
                {"kind": "xor_edge_group", "trigger_node": "DCEN", "edges": [["DCEN", f"DLF{j:02d}"] for j in range(15)]},
                {"kind": "implication", "if_node": "DCEN", "then_edge": ["DCEN", "DLF00"]},
                {"kind": "implication", "if_node": "DCEN", "then_edge": ["DCEN", "DLF01"]},
            ],
        )
    except reg.Gate0ARegistryError as exc:
        c2_15leaf_caught = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    # Feasible `xor_off`: A,B,C,D all verified, stratum={A}, D XOR {B-D, C-D} -> global_active_nodes MUST contain A,B,C,D + 1 edge!
    abcd = [
        {"entry_id": x, "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": f"C{x}", "representative_sort_key": x}
        for x in ("A", "B", "C", "D")
    ]
    d_xoff = reg.solve_four_denominators_for_question(
        abcd, question="E1", stratum_entry_ids=["A"],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
    )
    d_empty_proj = reg.solve_four_denominators_for_question(
        abcd, question="E1", stratum_entry_ids=[],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
    )
    # Budget exceeded on ambiguous out-of-stratum component (`exact_feasibility_step_cap=1`) -> conservative hold!
    d_bud = reg.solve_four_denominators_for_question(
        r480_in + abcd[1:], question="E1", stratum_entry_ids=s480_ids,
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
        exact_feasibility_step_cap=1,
    )
    r_bud = reg.route_gate0a_question(d_bud, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    d_bud_empty = reg.solve_four_denominators_for_question(
        abcd[1:], question="E1", stratum_entry_ids=[],
        unresolved_pairwise_edges=[("B", "D"), ("C", "D")],
        scenario_constraints=[{"kind": "xor_edge_group", "trigger_node": "D", "edges": [["B", "D"], ["C", "D"]]}],
        exact_feasibility_step_cap=1,
    )
    r_bud_empty = reg.route_gate0a_question(d_bud_empty, stratum_name="R2_unexposed")
    u21_ok = (
        logic_infeas_caught and c2_15leaf_caught
        and d_xoff["G_min"] == 1 and d_xoff["enrolled_min_witness"]["global_active_nodes"] == ["A", "B", "C", "D"]
        and len(d_xoff["enrolled_min_witness"]["global_active_unresolved_edges"]) == 1
        and d_empty_proj["G_max"] == 0 and d_empty_proj["enrolled_min_witness"]["global_active_nodes"] == ["A", "B", "C", "D"]
        and len(d_empty_proj["enrolled_min_witness"]["global_active_unresolved_edges"]) == 1
        and d_bud["global_feasibility_status"] == "UNPROVEN_BUDGET_EXCEEDED"
        and r_bud["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
        and r_bud_empty["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
    )
    tests["u21_out_of_stratum_infeasibility_global_witnesses_and_budget_hold"] = {
        "logic_15bit_rej": logic_infeas_caught, "c2_15leaf_rej": c2_15leaf_caught,
        "xoff_g_nodes": len(d_xoff["enrolled_min_witness"]["global_active_nodes"]),
        "bud_route": r_bud["routing_decision"], "pass": u21_ok,
    }

    # u22: Codex #1 §393.3 #3 & Codex #2 §231 #1: Infeasible baseline with C=UNKNOWN (and C=VERIFIED_ILLEGAL)
    #   must NOT pollute compatible-scenario control flags when C never survives as representative in 481->480 XOR!
    u22_base_unk = [dict(r) for r in u7_481]
    u22_base_unk[2]["loc_control_state"] = "UNKNOWN"
    d_22_unk = reg.solve_four_denominators_for_question(u22_base_unk, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_22_unk = reg.route_gate0a_question(d_22_unk, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u22_base_ill = [dict(r) for r in u7_481]
    u22_base_ill[2]["loc_control_state"] = "VERIFIED_ILLEGAL"
    d_22_ill = reg.solve_four_denominators_for_question(u22_base_ill, question="E1", unresolved_pairwise_edges=[("A", "C"), ("B", "C")], scenario_constraints=xor_c)
    r_22_ill = reg.route_gate0a_question(d_22_ill, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    u22_ok = (
        d_22_unk["confirmed_baseline_control_diagnostic"]["has_unknown_control_status"] is True
        and d_22_unk["confirmed_baseline_control_diagnostic"]["confirmed_baseline_scenario_feasible"] is False
        and d_22_unk["any_scenario_has_unknown_control_status"] is False
        and d_22_unk["G_controlled_min"] == 480 and d_22_unk["G_controlled_max"] == 480
        and d_22_unk["all_compatible_scenarios_globally_controllable"] is True
        and r_22_unk["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and d_22_ill["any_scenario_has_verified_illegal_control"] is False
        and r_22_ill["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and d_both_ctrl["proven_uncontrollable_witness"]["scenario_index"] is not None
        and "global_active_nodes" in d_both_ctrl["proven_uncontrollable_witness"]
    )
    tests["u22_infeasible_baseline_control_isolation_and_replayable_ctrl_witnesses"] = {
        "unk_route": r_22_unk["routing_decision"], "ill_route": r_22_ill["routing_decision"],
        "unk_flag": d_22_unk["any_scenario_has_unknown_control_status"], "pass": u22_ok,
    }

    # u23: Codex #1 §393.4 (`oracle.py` 7 variants, `bounds.py` lowercase S/P, `core.py` COMPLETE_HITS+0 rows)
    #      & Codex #2 §231 #3 (per-entry loc_complete=True + non-empty incomplete_sources on 0 records,
    #      `protein_graph_complete="false"` rejected, `protein_graph_complete=None` conservative hold, alias collision rejected)!
    # (1) Lowercase Rfam keys share family -> [479, 479] PROVEN_FAIL (identical to uppercase!)
    rfam_lc = {e: ([] if e not in ("P000", "P001") else ["RF00001"]) for e in eids_480}
    rfam_lc_map = {(e.lower() if e in ("P000", "P001") else e): v for e, v in rfam_lc.items()}
    c_lc_rfam = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=_full_comp(eids_480), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, entry_rfam_families=rfam_lc_map, adjudication_manifest=adj_480,
        conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    # (2) Lowercase protein map keys in direct `build_conflict_feature_groups_and_edges` -> S/P conflict preserved (`[1,1]`)!
    fg_lc, cp_lc, _ = cen.build_conflict_feature_groups_and_edges(
        in_frame_entry_ids=["E1", "E2"], entry_prot_entities={"e1": ["p1"], "e2": ["p2"]},
        s_entity_edges=[("P1", "P2")], p_entity_edges=[],
    )
    # (3) Explicit RFAM_HIT missing family list -> conflict_graph_complete=False -> UNPROVEN stop + worklist >= 2!
    rfam_hit_empty_st = {e: ("RFAM_HIT" if e in ("P000", "P001") else "RFAM_NO_HIT") for e in eids_480}
    c_hit_nofam = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={k: v for k, v in rfam_hit_empty_st.items() if k in eids_480[:10]},
    )
    # (4) Unscreened short RNA + explicit RFAM_NO_HIT contradiction -> conflict_graph_complete=False!
    c_short_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:10],
        retrieval_completeness=_full_comp(eids_480[:10]), ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:10]},
        unscreened_short_rna_entries=["P000", "P001"],
    )
    # (5) Per-entry loc_complete=True + non-empty incomplete_sources=["BMRB"] -> aux_e1_complete=False!
    comp_contra_bmrb = _full_comp(["XR1"])
    comp_contra_bmrb["per_entry_modality_complete"]["XR1"]["localization_incomplete_sources"] = ["BMRB"]
    c_inc_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_contra_bmrb, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True, rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    # (6) 5 sources COMPLETE + per-entry loc_complete=True with incomplete_sources=["EuropePMC"] + 0 records -> STOP_COVERAGE_INCOMPLETE_AUXILIARY (NEVER EMPTY!)
    comp_zero_contra = {
        "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
        "queried_sources": {"RCSB_SEARCH": "COMPLETE_ZERO", "RCSB_GRAPHQL": "COMPLETE_ZERO", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
        "per_entry_modality_complete": {"GHOST": {"localization_complete": True, "scattering_complete": True, "localization_incomplete_sources": ["EuropePMC"]}},
    }
    c_z_contra = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness=comp_zero_contra, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # (7) RCSB_SEARCH COMPLETE_ZERO with 1 entry AND reverse COMPLETE_HITS with 0 entries -> STOP_COVERAGE_INCOMPLETE_FRAME!
    comp_cz_1 = _full_comp(["XR1"]); comp_cz_1["queried_sources"]["RCSB_SEARCH"] = "COMPLETE_ZERO"
    c_cz_1 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[one_xr],
        retrieval_completeness=comp_cz_1, ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"], "XR1": ["XR1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True, rna_rfam_status_by_entry={"XR1": "RFAM_NO_HIT"},
    )
    c_ch_0 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness=_full_comp([]), ncbi_parents=syn_nodes,
        historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # (8) protein_graph_complete="false" rejected; None -> conservative EXPOSURE_UNKNOWN; alias collision rejected!
    pg_str_rej = alias_rej = False
    try:
        cen.compute_exact_card7b_r1_to_r4_exposure(target_entry_ids=["E1"], entry_prot_entities={"H1": ["P0"], "E1": ["P1"]}, historical_entry_ids=["H1"], s_entity_edges=[], p_entity_edges=[], protein_graph_complete="false")  # type: ignore[arg-type]
    except cen.Gate0AInputError:
        pg_str_rej = True
    exp_none = cen.compute_exact_card7b_r1_to_r4_exposure(target_entry_ids=["E1"], entry_prot_entities={"H1": ["P0"], "E1": ["P1"]}, historical_entry_ids=["H1"], s_entity_edges=[], p_entity_edges=[])
    try:
        cen.canonicalize_entry_keyed_map({"1abc": ["P1"], "1ABC": ["P2"]}, map_name="test_alias")
    except cen.Gate0AInputError:
        alias_rej = True

    r2_lc_d = c_lc_rfam["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_denominators"]
    r2_lc_r = c_lc_rfam["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]
    u23_ok = (
        r2_lc_d["G_min"] == 479 and r2_lc_d["G_max"] == 479 and r2_lc_r["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
        and len(fg_lc) == 1 and fg_lc[0]["members"] == ["E1", "E2"]
        and (not c_hit_nofam["retrieval_completeness_ledger"]["conflict_graph_complete"]) and c_hit_nofam["separate_rna_rfam_audit"]["n_rfam_contradictions"] == 2
        and (not c_short_contra["retrieval_completeness_ledger"]["conflict_graph_complete"]) and c_short_contra["separate_rna_rfam_audit"]["n_rfam_contradictions"] == 2
        and (not c_inc_contra["retrieval_completeness_ledger"]["all_in_frame_e1_aux_complete"])
        and c_z_contra["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_AUXILIARY"
        and c_cz_1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_ch_0["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and pg_str_rej and (not exp_none["protein_graph_complete"]) and exp_none["per_entry_exposure"]["E1"]["R2_status"] == "EXPOSURE_UNKNOWN" and alias_rej
    )
    tests["u23_unified_canonical_maps_rfam_and_coverage_conservation"] = {
        "lc_rfam_G": [r2_lc_d["G_min"], r2_lc_d["G_max"]],
        "zero_contra_route": c_z_contra["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "ch0_route": c_ch_0["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"], "pass": u23_ok,
    }

    # u24: Codex #1 §393.5 (`date.py`) & Codex #2 §231 #2:
    #   - T25:00:00Z, T99:99:99Z, and TZ rollover > authorized_capture_date_iso rejected!
    #   - Unsubstantiated single-chain mark stays unresolved (never shrinks G_max); audited single-chain confirms ineligible!
    #   - E2 negative without paired key, with nonexistent key, or without evidence_ref stays UNRESOLVED ([0, 1], NEVER EMPTY)!
    #   - {L1, L2} verified + S1 verified with negative ONLY on L1 -> E2 UNRESOLVED ([0,1], worklist has L2), E1=VERIFIED;
    #     adding verified negative on L2 via `e2_pair_assessments` -> E2 INELIGIBLE (`E2_COMPAT_CONFIRMED_INCOMPATIBLE`), E1=VERIFIED!
    ts_25 = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-01-01T25:00:00Z"), modality="localization", authorized_capture_date_iso="2026-12-31")
    ts_99 = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-01-01T99:99:99Z"), modality="localization", authorized_capture_date_iso="2026-12-31")
    ts_tz_roll = reg.adjudicate_single_evidence_record(_mk_verified_adj("9D1", "localization", "L1", source_ts="2026-12-31T23:30:00-05:00"), modality="localization", authorized_capture_date_iso="2026-12-31")
    sc_unsub = reg.adjudicate_single_evidence_record({"record_id": "SC1", "is_separate_single_chain_marks_only": True}, modality="localization")
    sc_aud = reg.adjudicate_single_evidence_record({
        "record_id": "SC2", "stable_record_key": "K_SC2", "source_db": "CURATED", "source_timestamp": "2026-01-01T00:00:00Z",
        "reviewer_id": "R1", "evidence_rationale": "Only individual single-chain clips", "adjudication_mode": "audited_adjudication_manifest",
        "is_separate_single_chain_marks_only": True,
    }, modality="localization", authorized_capture_date_iso="2026-12-31")

    def _e2_check(locs: List[Dict[str, Any]], scats: List[Dict[str, Any]]) -> Dict[str, Any]:
        return reg.build_cartesian_registry([{
            "entry_id": "9E2", "in_frame": True, "method": "X-ray", "loc_retrieval_complete": True, "scat_retrieval_complete": True,
            "localization_records": locs, "scattering_records": scats,
        }])["in_frame_records"][0]

    l1 = _mk_verified_adj("9E2", "localization", "L1")
    l2 = _mk_verified_adj("9E2", "localization", "L2")
    e2_nokey = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key=None, e2_compat=False, e2_compat_ref="REF_NEG")])
    e2_badkey = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L_NOPE", e2_compat=False, e2_compat_ref="REF_NEG")])
    e2_noref = _e2_check([l1], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref=None)])
    e2_partial = _e2_check([l1, l2], [_mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref="REF_NEG_L1")])
    s_exh = _mk_verified_adj("9E2", "scattering", "S1", paired_loc_key="L1", e2_compat=False, e2_compat_ref="REF_NEG_L1")
    s_exh["e2_pair_assessments"] = [{"loc_record_key": "L2", "compatible": False, "evidence_ref": "REF_NEG_L2"}]
    e2_exh = _e2_check([l1, l2], [s_exh])
    u24_ok = (
        ts_25["tier_status"] == "unresolved" and ts_99["tier_status"] == "unresolved" and ts_tz_roll["tier_status"] == "unresolved"
        and sc_unsub["tier_status"] == "unresolved" and sc_aud["tier_status"] == "confirmed_ineligible"
        and e2_nokey["e2_question_eligibility"] == "UNRESOLVED"
        and e2_badkey["e2_question_eligibility"] == "UNRESOLVED"
        and e2_noref["e2_question_eligibility"] == "UNRESOLVED"
        and e2_partial["e1_question_eligibility"] == "VERIFIED" and e2_partial["e2_question_eligibility"] == "UNRESOLVED"
        and len(e2_partial["e2_unverified_candidate_pairs"]) == 1 and e2_partial["e2_unverified_candidate_pairs"][0]["loc_stable_record_key"] == "L2"
        and e2_exh["e1_question_eligibility"] == "VERIFIED" and e2_exh["e2_question_eligibility"] == "INELIGIBLE"
        and e2_exh["e2_compat_status"] == "E2_COMPAT_CONFIRMED_INCOMPATIBLE"
    )
    tests["u24_e2_pairwise_negative_coverage_single_chain_prov_and_full_iso_time"] = {
        "bad_times_unres": (ts_25["tier_status"] == ts_99["tier_status"] == ts_tz_roll["tier_status"] == "unresolved"),
        "partial_e2": e2_partial["e2_question_eligibility"], "exh_e2": e2_exh["e2_question_eligibility"], "pass": u24_ok,
    }


    # u25: Codex #1 §395.3 (`nest.py`, `scope.py`, `extra.py`):
    #   - Joint nested (`E2 ⊆ E1`) solver closes `nest.py` (`B, C` E1-verified E2-ineligible, `A` E1/E2-unr,
    #     confirmed `AB, BC`, `mutex([AB, BC])` -> E2 MUST be `[0, 0]`, `EMPTY_REAL_ESTIMAND`, invariant to order!);
    #   - Explicit constraint `scope`: `scope.py` (`A` E1/E2-unr, `B` E1-unr E2-inelig, `shared_decision_group([A,B])`):
    #     `scope="E1"`/`"SHARED_GRAPH"` -> `E2=[0,1]`; explicit `scope="BOTH_SEPARATE"` -> `E2=[0,0]`;
    #   - `extra.py`: constraint referencing unregistered ID -> `ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID`;
    #   - Embedded deterministic 216-case 3-node joint nested `(E1, E2)` brute-force cross-check (`0` errors)!
    nest_recs = [
        {"entry_id": "A", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "UNRESOLVED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
        {"entry_id": "C", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CC", "representative_sort_key": "C"},
    ]
    nest_c = [{"kind": "mutex_edge_group", "edges": [["A", "B"], ["B", "C"]]}]
    d_nest_e1 = reg.solve_four_denominators_for_question(nest_recs, question="E1", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    d_nest_e2 = reg.solve_four_denominators_for_question(nest_recs, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    d_nest_e2_rev = reg.solve_four_denominators_for_question(list(reversed(nest_recs)), question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    r_nest_e2 = reg.route_gate0a_question(d_nest_e2, stratum_name="R2_unexposed")
    d_nest_nomutex = reg.solve_four_denominators_for_question(nest_recs, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=[])
    nest_a_ver = [dict(nest_recs[0], e1_question_eligibility="VERIFIED"), nest_recs[1], nest_recs[2]]
    nest_infeas = False
    try:
        reg.solve_four_denominators_for_question(nest_a_ver, question="E2", confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=nest_c)
    except reg.Gate0ARegistryError as exc:
        nest_infeas = (exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS")

    scope_recs = [
        {"entry_id": "A", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "UNRESOLVED", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL", "control_cluster_id": "CA", "representative_sort_key": "A"},
        {"entry_id": "B", "e1_question_eligibility": "UNRESOLVED", "e2_question_eligibility": "INELIGIBLE", "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN", "control_cluster_id": "CB", "representative_sort_key": "B"},
    ]
    d_sc_e1 = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "scope": "E1", "nodes": ["A", "B"]}])
    d_sc_def = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "B"]}])
    d_sc_both = reg.solve_four_denominators_for_question(scope_recs, question="E2", scenario_constraints=[{"kind": "shared_decision_group", "scope": "BOTH_SEPARATE", "nodes": ["A", "B"]}])

    unreg_rej = False
    try:
        reg.solve_four_denominators_for_question(scope_recs, question="E1", scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "GHOST_999"]}])
    except reg.Gate0ARegistryError as exc:
        unreg_rej = (exc.code == "ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID")
    # Known protocol-excluded out-of-frame ID is NOT rejected as unregistered (treated cleanly as known ineligible False!)
    d_oof_ok = reg.solve_four_denominators_for_question(scope_recs, question="E1", known_out_of_frame_ids=["OOF_EXCL"], scenario_constraints=[{"kind": "shared_decision_group", "nodes": ["A", "OOF_EXCL"]}])

    # Embedded INDEPENDENT 8x8 bitmask brute-force cross-check across ALL 216 joint `(E1, E2)` cases
    # verifying exact infeasibility, exact `[G_min, G_max]`, AND bit-exact outcome-vector SHA-256 (`Codex #2 §235`)!
    import itertools as _it
    joint_states_per_node = [("VERIFIED", "INELIGIBLE"), ("UNRESOLVED", "UNRESOLVED"), ("UNRESOLVED", "INELIGIBLE")]
    joint_bf_checked = 0
    joint_bf_mismatches = 0
    u25_codes: List[str] = []
    u25_counts_by_code: Dict[str, int] = {"X": 0, "00": 0, "01": 0, "02": 0}
    for elig_3 in _it.product(joint_states_per_node, repeat=3):  # 27
        j_recs = [
            {"entry_id": nm, "e1_question_eligibility": e1s, "e2_question_eligibility": e2s,
             "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "VERIFIED_LEGAL",
             "control_cluster_id": f"C{nm}", "representative_sort_key": nm}
            for nm, (e1s, e2s) in zip(("A", "B", "C"), elig_3)
        ]
        for st_sub in ([], ["A"], ["A", "B"], ["A", "B", "C"]):  # 4
            st_set_bf = set(st_sub)
            for idx_sc, sc_c in enumerate((nest_c, [{"kind": "shared_decision_group", "scope": "E1", "nodes": ["A", "B"]}])):  # 2 -> 216
                # Independent 8x8 mask brute force on chain A--B--C
                bf_gs: List[int] = []
                for m1 in range(8):
                    for m2 in range(8):
                        if (m2 & ~m1) != 0:
                            continue  # E2 must be subset of E1!
                        ok_elig = True
                        for bit_i, (e1s, e2s) in enumerate(elig_3):
                            b1 = bool((m1 >> bit_i) & 1)
                            b2 = bool((m2 >> bit_i) & 1)
                            if (e1s == "VERIFIED" and not b1) or (e1s == "INELIGIBLE" and b1):
                                ok_elig = False; break
                            if (e2s == "VERIFIED" and not b2) or (e2s == "INELIGIBLE" and b2):
                                ok_elig = False; break
                        if not ok_elig:
                            continue
                        a1, b1_v, c1 = bool(m1 & 1), bool(m1 & 2), bool(m1 & 4)
                        if idx_sc == 0:  # mutex([AB, BC]) on E1
                            if (a1 and b1_v) and (b1_v and c1):
                                continue
                        else:  # shared_decision_group(scope="E1", nodes=["A", "B"])
                            if a1 != b1_v:
                                continue
                        proj2 = [nm for bi, nm in enumerate(("A", "B", "C")) if ((m2 >> bi) & 1) and nm in st_set_bf]
                        p2s = set(proj2)
                        internal_edges = int("A" in p2s and "B" in p2s) + int("B" in p2s and "C" in p2s)
                        bf_gs.append(len(proj2) - internal_edges)
                exp_code = "X" if not bf_gs else f"{min(bf_gs)}{max(bf_gs)}"
                try:
                    out_e2 = reg.solve_four_denominators_for_question(j_recs, question="E2", stratum_entry_ids=st_sub, confirmed_pairwise_edges=[("A", "B"), ("B", "C")], scenario_constraints=sc_c)
                    w_min = out_e2["enrolled_min_witness"]; w_max = out_e2["enrolled_max_witness"]
                    assert w_min is not None and w_max is not None
                    assert set(w_min["global_e2_active_nodes"]).issubset(set(w_min["global_e1_active_nodes"]))
                    assert set(w_max["global_e2_active_nodes"]).issubset(set(w_max["global_e1_active_nodes"]))
                    act_code = f"{out_e2['G_min']}{out_e2['G_max']}"
                except reg.Gate0ARegistryError as exc:
                    assert exc.code == "ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS"
                    act_code = "X"
                joint_bf_checked += 1
                if act_code != exp_code:
                    joint_bf_mismatches += 1
                u25_codes.append(act_code)
                u25_counts_by_code[act_code] = u25_counts_by_code.get(act_code, 0) + 1

    u25_vec_sha256 = hashlib.sha256(",".join(u25_codes).encode("ascii")).hexdigest()
    u25_ok = (
        d_nest_e1["G_min"] == 1 and d_nest_e1["G_max"] == 1
        and d_nest_e2["G_min"] == 0 and d_nest_e2["G_max"] == 0
        and d_nest_e2["enrolled_min_witness"]["global_e1_active_nodes"] == ["B", "C"]
        and d_nest_e2["enrolled_min_witness"]["global_e2_active_nodes"] == []
        and d_nest_e2_rev["G_min"] == 0 and d_nest_e2_rev["G_max"] == 0
        and r_nest_e2["routing_decision"] == "EMPTY_REAL_ESTIMAND"
        and d_nest_nomutex["G_min"] == 0 and d_nest_nomutex["G_max"] == 1
        and nest_infeas
        and d_sc_e1["G_min"] == 0 and d_sc_e1["G_max"] == 1
        and d_sc_def["G_min"] == 0 and d_sc_def["G_max"] == 1
        and d_sc_both["G_min"] == 0 and d_sc_both["G_max"] == 0
        and unreg_rej and d_oof_ok["G_min"] == 0 and d_oof_ok["G_max"] == 1
        and joint_bf_checked == 216 and joint_bf_mismatches == 0
        and u25_counts_by_code == {"X": 4, "00": 132, "01": 75, "02": 5}
        and u25_vec_sha256 == "863120a6a7da5618956a39c2d29b091e84a3cb149b6abba8ade8e9d95446ec42"
    )
    tests["u25_joint_nested_e2_subset_e1_scope_unreg_id_and_216_bf"] = {
        "nest_e2_bounds": [d_nest_e2["G_min"], d_nest_e2["G_max"]], "nest_e2_route": r_nest_e2["routing_decision"],
        "scope_e1_vs_both": [[d_sc_e1["G_min"], d_sc_e1["G_max"]], [d_sc_both["G_min"], d_sc_both["G_max"]]],
        "unreg_rej": unreg_rej, "joint_bf_checked": joint_bf_checked, "joint_bf_mismatches": joint_bf_mismatches,
        "u25_216_counts": u25_counts_by_code, "u25_216_vector_sha256": u25_vec_sha256, "pass": u25_ok,
    }

    # u26: Codex #1 §395.4 (`range.py`, `frame.py`) & Codex #2 §233 #1, #3:
    #   - GraphQL 479 != 480 WITHOUT `unique_keys` -> STOP_COVERAGE_INCOMPLETE_FRAME (NEVER ELIGIBLE!);
    #   - GraphQL COMPLETE with 0 != 480 -> STOP_COVERAGE_INCOMPLETE_FRAME;
    #   - Search=0, raw=[] while GraphQL=1 -> STOP_COVERAGE_INCOMPLETE_FRAME (NEVER EMPTY!);
    #   - `route_gate0a_question` rejects/holds hand-crafted `denom_report` missing `global_feasibility_status`
    #     or missing `global_feasible_witness` -> STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY;
    #   - Complete coverage + conservative outer bound -> `coverage_and_feasibility_complete=True`,
    #     `bounds_and_control_exact=False`, `observed_counts_conditional_only=True`!
    comp_gql479 = _full_comp(eids_480)
    comp_gql479["source_accounting"] = {
        "RCSB_SEARCH": {"raw_count": 480, "unique_count": 480},
        "RCSB_GRAPHQL": {"raw_count": 479, "unique_count": 479},
    }
    c_gql479 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480,
        retrieval_completeness=comp_gql479, ncbi_parents=syn_nodes,
        historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok, s_entity_edges=[], p_entity_edges=[],
        protein_graph_complete=True, rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480},
        adjudication_manifest=adj_480, conditional_independence_attestation_e1=_mk_ci_att(["R2_unexposed"]),
    )
    comp_gql0_480 = _full_comp(eids_480)
    comp_gql0_480["source_accounting"] = {"RCSB_GRAPHQL": {"raw_count": 0, "unique_count": 0}}
    c_gql0 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=raw_480[:5],
        retrieval_completeness={**_full_comp(eids_480[:5]), "source_accounting": {"RCSB_GRAPHQL": {"raw_count": 0, "unique_count": 0}}},
        ncbi_parents=syn_nodes, historical_entry_ids=h80_ids, entry_prot_entities=ent_map_ok,
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
        rna_rfam_status_by_entry={e: "RFAM_NO_HIT" for e in eids_480[:5]},
    )
    c_zero_gql1 = cen.run_gate0a_census_core(
        snapshot_date_iso="2026-12-31", retrieval_utc="2026-12-31T00:00:00Z", raw_entries=[],
        retrieval_completeness={
            "frame_complete": True, "global_loc_sources_complete": True, "global_scat_sources_complete": True,
            "queried_sources": {"RCSB_SEARCH": "COMPLETE", "RCSB_GRAPHQL": "COMPLETE", "SASBDB": "COMPLETE", "BMRB": "COMPLETE", "EuropePMC": "COMPLETE"},
            "source_accounting": {"RCSB_SEARCH": {"raw_count": 0, "unique_count": 0}, "RCSB_GRAPHQL": {"raw_count": 1, "unique_count": 1}},
        },
        ncbi_parents=syn_nodes, historical_entry_ids=["H1"], entry_prot_entities={"H1": ["H1_1"]},
        s_entity_edges=[], p_entity_edges=[], protein_graph_complete=True,
    )
    # Missing OR contradictory feasibility credentials (`Codex #2 §233 #3 & §235`) -> ALL STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY!
    stub_no_status = {"question": "E1", "G_min": 0, "G_max": 0, "G_controlled_min": 0, "G_controlled_max": 0, "all_compatible_scenarios_globally_controllable": True, "enrolled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA", "controlled_bounds_kind": "EXACT_COMPATIBLE_SCENARIO_EXTREMA"}
    stub_no_wit = {**stub_no_status, "G_min": 480, "G_max": 480, "G_controlled_min": 480, "G_controlled_max": 480, "global_feasibility_status": "PROVEN_FEASIBLE", "joint_nested_feasibility_verified": True, "global_feasible_witness": None}
    empty_wit = {"G_realized": 0, "global_e1_active_nodes": [], "global_e2_active_nodes": [], "projected_active_nodes": [], "family_partition": [], "representative_ids": []}
    # Contradiction 1: [480,480] with empty G_realized=0 witness from another empty stratum!
    stub_480_empty_wit = {**stub_no_wit, "global_feasible_witness": empty_wit, "enrolled_min_witness": empty_wit, "enrolled_max_witness": empty_wit, "proven_reachable_G_values": [480]}
    # Contradiction 2: [480,480] with G_realized=480 claimed but empty nodes/partition!
    fake_480_empty_nodes = {**empty_wit, "G_realized": 480}
    stub_480_fake_wit = {**stub_no_wit, "global_feasible_witness": fake_480_empty_nodes, "enrolled_min_witness": fake_480_empty_nodes, "enrolled_max_witness": fake_480_empty_nodes, "proven_reachable_G_values": [480]}
    # Contradiction 3: [0,0] paired with G_realized=1 witness (must NEVER claim EMPTY!)
    one_wit = {"G_realized": 1, "global_e1_active_nodes": ["A"], "global_e2_active_nodes": [], "projected_active_nodes": ["A"], "family_partition": [["A"]], "representative_ids": ["A"]}
    stub_0_wit1 = {**stub_no_status, "global_feasibility_status": "PROVEN_FEASIBLE", "joint_nested_feasibility_verified": True, "global_feasible_witness": one_wit, "enrolled_min_witness": one_wit, "enrolled_max_witness": one_wit, "proven_reachable_G_values": [0]}
    # Contradiction 4: valid witnesses for [480,480] + all_ctrl=True but G_ctrl_min=0 != 480!
    stub_480_bad_ctrl = dict(d_cert, G_controlled_min=0)

    r_stub0 = reg.route_gate0a_question(stub_no_status, stratum_name="R2_unexposed")
    r_stub480 = reg.route_gate0a_question(stub_no_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra1 = reg.route_gate0a_question(stub_480_empty_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra2 = reg.route_gate0a_question(stub_480_fake_wit, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_contra3 = reg.route_gate0a_question(stub_0_wit1, stratum_name="R2_unexposed")
    r_contra4 = reg.route_gate0a_question(stub_480_bad_ctrl, stratum_name="R2_unexposed", conditional_independence_attestation=_mk_ci_att(["R2_unexposed"]))
    r_outer_disc = reg.route_gate0a_question(d_big, stratum_name="R2_unexposed")
    all_contras_halted = all(
        rr["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY"
        for rr in (r_stub0, r_stub480, r_contra1, r_contra2, r_contra3, r_contra4)
    )
    u26_ok = (
        c_gql479["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_gql0["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and c_zero_gql1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        and all_contras_halted
        and r_outer_disc["coverage_and_feasibility_complete"] is True
        and r_outer_disc["bounds_and_control_exact"] is False
        and r_outer_disc["observed_counts_conditional_only"] is True
    )
    tests["u26_framework_graphql_conservation_and_feasibility_credentials"] = {
        "gql479_route": c_gql479["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"],
        "zero_gql1_route": c_zero_gql1["overall_in_frame_all_exposure_strata"]["E1_routing"]["routing_decision"],
        "all_6_bad_or_contradictory_credentials_halted": all_contras_halted,
        "outer_cond_only": r_outer_disc["observed_counts_conditional_only"], "pass": u26_ok,
    }


    # u27: Codex #1 §399.2 — ALL 7 control-witness / control-flag summary contradictions + 4 native controls + Priority 1 override!
    recs_480_leg = [
        {"entry_id": f"M{i:03d}", "e1_question_eligibility": "VERIFIED", "e2_question_eligibility": "INELIGIBLE",
         "loc_control_state": "VERIFIED_LEGAL", "scat_control_state": "UNKNOWN",
         "control_cluster_id": f"CM{i:03d}", "representative_sort_key": f"M{i:03d}"}
        for i in range(480)
    ]
    recs_480_ill = [dict(recs_480_leg[0], loc_control_state="VERIFIED_ILLEGAL")] + recs_480_leg[1:]
    recs_480_unk = [dict(recs_480_leg[0], loc_control_state="UNKNOWN")] + recs_480_leg[1:]

    d_480_leg = reg.solve_four_denominators_for_question(recs_480_leg, question="E1")
    d_480_ill = reg.solve_four_denominators_for_question(recs_480_ill, question="E1")
    d_480_unk = reg.solve_four_denominators_for_question(recs_480_unk, question="E1")
    d_empty_nat = reg.solve_four_denominators_for_question([], question="E1")

    ci_r2 = _mk_ci_att(["R2_unexposed"])
    # 4 native controls
    rt_nat_leg = reg.route_gate0a_question(d_480_leg, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_ill = reg.route_gate0a_question(d_480_ill, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_unk = reg.route_gate0a_question(d_480_unk, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    rt_nat_emp = reg.route_gate0a_question(d_empty_nat, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
    nat_4_ok = (
        rt_nat_leg["routing_decision"] == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        and rt_nat_ill["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE"
        and rt_nat_unk["routing_decision"] == "STOP_CONFIRMATORY_UNPROVEN_CONSERVATIVE_HOLD"
        and rt_nat_emp["routing_decision"] == "EMPTY_REAL_ESTIMAND"
    )

    # 7 single-field contradictions from Codex #1 §399.2
    contradictory_7 = [
        {**d_480_leg, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
        {**d_480_leg, "unknown_control_witness": d_480_unk["unknown_control_witness"]},
        {**d_480_leg, "any_scenario_has_unknown_control_status": True},
        {**d_480_leg, "any_scenario_has_verified_illegal_control": True},
        {**d_480_leg, "exact_ctrl_enumeration_completed": False},
        {**d_empty_nat, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
        {**d_480_unk, "proven_uncontrollable_witness": d_480_ill["proven_uncontrollable_witness"]},
    ]
    all_7_halted_p15 = True
    all_7_frame_p1_first = True
    for bad_d in contradictory_7:
        rr = reg.route_gate0a_question(bad_d, stratum_name="R2_unexposed", conditional_independence_attestation=ci_r2)
        if rr["routing_decision"] != "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY" or rr["power_audit"] is not None:
            all_7_halted_p15 = False
        rr_f = reg.route_gate0a_question(bad_d, stratum_name="R2_unexposed", frame_retrieval_complete=False, conditional_independence_attestation=ci_r2)
        if rr_f["routing_decision"] != "STOP_COVERAGE_INCOMPLETE_FRAME":
            all_7_frame_p1_first = False

    # Also confirm native legitimate simultaneous unknown + proven_uncontrollable (`u10`'s `d_both_ctrl`) still passes credentials cleanly!
    rt_both_nat = reg.route_gate0a_question(d_both_ctrl, stratum_name="R2_unexposed")
    u27_ok = nat_4_ok and all_7_halted_p15 and all_7_frame_p1_first and rt_both_nat["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
    tests["u27_codex1_399_control_witness_and_flag_self_consistency"] = {
        "nat_4_ok": nat_4_ok, "all_7_halted_p15_no_power": all_7_halted_p15,
        "all_7_frame_p1_first": all_7_frame_p1_first, "both_nat_route": rt_both_nat["routing_decision"], "pass": u27_ok,
    }


    # u28: V1.0 Live-Readiness Guards (§401.3 cap guard, 10-file local_assets + 1:1 H80 seq_sha256,
    #      pure-stdlib Protenix CCD counter, solvent-safe polymer-complete BA1 parser, mandatory
    #      unique_keys_sha256 & isolated historical_80_fetch_receipt, and mock live_worker end-to-end!)
    # (a) §401.3 exact_comp_state_cap < exact_ctrl_global_cap hard rejection
    cap_guard_ok = False
    try:
        reg.solve_four_denominators_for_question([], question="E1", exact_comp_state_cap=8, exact_ctrl_global_cap=16)
    except reg.Gate0ARegistryError as exc:
        cap_guard_ok = (exc.code == "ERR_COMPONENT_STATE_CAP_LT_CTRL_STATE_CAP")

    # (b) V1.0 local_assets & historical_80 strict validators reject missing bytes / Rfam index / mismatched seq_sha256
    u28_tmp = Path(tempfile.mkdtemp(prefix="c8_g0a_u28_"))
    try:
        la_v10_ok = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {k: {"path": f"/synth/{k}", "bytes": 128, "sha256": hashlib.sha256(f"V10_{k}".encode()).hexdigest(), "version": "1.0"} for k in REQUIRED_LOCAL_ASSET_KEYS},
            "rfam_cm_index_files": {k: {"path": f"/synth/{k}", "bytes": 64, "sha256": hashlib.sha256(f"V10_{k}".encode()).hexdigest(), "version": "14.9"} for k in REQUIRED_RFAM_INDEX_KEYS},
            "rfam_provenance_ledger": {"path": "/synth/ledger.json", "bytes": 64, "sha256": hashlib.sha256(b"V10_LED").hexdigest(), "version": "1.0"},
        }
        la_miss_idx = json.loads(json.dumps(la_v10_ok))
        del la_miss_idx["rfam_cm_index_files"]["Rfam.cm.i1p"]
        miss_rfidx_rej = False
        try:
            cen.validate_local_assets_manifest_v1_0_strict(la_miss_idx)
        except cen.Gate0AInputError:
            miss_rfidx_rej = True

        h80_ids_u28 = [f"H{i:03d}" for i in range(80)]
        h80_seqs_u28 = {f"{h}_1": "ACDEFGHIKLMNPQRSTVWY" for h in h80_ids_u28}
        h80_v10_ok = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "source_ledgers": {k: {"path": f"/synth/{k}.json", "bytes": 64, "sha256": hashlib.sha256(f"SL_{k}".encode()).hexdigest(), "version": "1.0"} for k in REQUIRED_H80_LEDGER_KEYS},
            "historical_80_pdb_ids": h80_ids_u28,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_ids_u28},
            "entity_to_prot_seq_sha256": {ek: hashlib.sha256(s.encode("utf-8")).hexdigest() for ek, s in h80_seqs_u28.items()},
        }
        h80_bad_dom = json.loads(json.dumps(h80_v10_ok))
        del h80_bad_dom["entity_to_prot_seq_sha256"]["H079_1"]
        bad_h80_dom_rej = False
        try:
            cen.validate_historical_80_manifest_v1_0_strict(h80_bad_dom)
        except cen.Gate0AInputError:
            bad_h80_dom_rej = True

        # (c) Pure-stdlib Protenix CCD heavy-atom counter on synthetic mini-CIF
        mini_cif = u28_tmp / "mini_components.cif"
        mini_cif.write_text(
            "data_MSE\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.pdbx_leaving_atom_flag\n"
            "N N N\nCA C N\nC C N\nO O N\nCB C N\nCG C N\nSE SE N\nCE C N\nOXT O Y\nH H N\n"
            "data_MG\n_chem_comp_atom.type_symbol MG\n_chem_comp_atom.pdbx_leaving_atom_flag N\n",
            encoding="utf-8",
        )
        ccd_res = cen.load_protenix_ccd_heavy_atom_counts(mini_cif, ["MSE", "MG"])
        ccd_ok = (ccd_res == {"MSE": 8, "MG": 1})

        # (d) Solvent-safe polymer-complete BA1 parser vs unaccounted polymer asym rejection
        gql_water_ok = {
            "rcsb_id": "8WAT",
            "rcsb_accession_info": {"initial_release_date": "2026-08-01T00:00:00Z"},
            "exptl": [{"method": "X-RAY DIFFRACTION"}],
            "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"},
            "rcsb_primary_citation": {"pdbx_database_id_DOI": "10.1000/wat", "pdbx_database_id_PubMed": 12345, "title": "Hydrated RNP"},
            "pdbx_database_related": [],
            "assemblies": [{
                "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B", "W1"], "oper_expression": "1"}],
                "polymer_entity_instances": [
                    {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                    {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}},
                ],
                "nonpolymer_entity_instances": [],
                "branched_entity_instances": [],
            }],
            "polymer_entities": [
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"], "uniprot_ids": ["P11111"]},
                 "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "ACDEFGHIKL", "pdbx_seq_one_letter_code_can": "ACDEFGHIKL"},
                 "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]},
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"], "uniprot_ids": []},
                 "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "AUGCAUGCAUGCAUG", "pdbx_seq_one_letter_code_can": "AUGCAUGCAUGCAUG"},
                 "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}]},
            ],
        }
        parsed_wat = cen.parse_rcsb_graphql_entry_to_raw(gql_water_ok)
        gql_unacc_poly = json.loads(json.dumps(gql_water_ok))
        gql_unacc_poly["polymer_entities"][0]["rcsb_polymer_entity_container_identifiers"]["asym_ids"] = ["A", "W1"]
        parsed_unacc_poly = cen.parse_rcsb_graphql_entry_to_raw(gql_unacc_poly)
        solvent_ba1_ok = (
            parsed_wat["parse_errors"] == []
            and parsed_wat["ba1_solvent_or_other_nonpoly_gen_asyms"] == ["W1"]
            and any("PARSE_BA1_UNACCOUNTED_GEN_ASYM_ID" in e for e in parsed_unacc_poly["parse_errors"])
        )

        # (e) End-to-end mock execute_live_worker_pipeline (1: clean pass verified by controller; 2: early SASBDB fail -> RCSB_SEARCH NOT_QUERIED!)
        bdir_u28 = u28_tmp / "bound"; bdir_u28.mkdir()
        fb_u28: Dict[str, Path] = {}
        fshas_u28: Dict[str, str] = {}
        for bk in REQUIRED_BOUND_FILE_KEYS:
            fp = bdir_u28 / f"{bk}.txt"
            fp.write_text(f"U28_{bk}\n", encoding="utf-8")
            fb_u28[bk] = fp; fshas_u28[bk] = _stdlib_sha256_file(fp)
        la_u28_p = u28_tmp / "la_u28.json"; la_u28_p.write_bytes(_stdlib_canonical_bytes(la_v10_ok))
        h80_u28_p = u28_tmp / "h80_u28.json"; h80_u28_p.write_bytes(_stdlib_canonical_bytes(h80_v10_ok))
        man_u28 = {
            "schema": LIVE_MANIFEST_SCHEMA, "run_id": "RUN_U28_MOCK_001",
            "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_U28_ONLY",
            "budgets": {"max_total_requests": 200, "max_wall_s": 60, "max_historical80_requests": 10},
            "local_assets_manifest_path": str(la_u28_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la_u28_p),
            "historical_80_manifest_path": str(h80_u28_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_u28_p),
            "files_sha256": fshas_u28,
        }
        man_u28_p = u28_tmp / "man_u28.json"; man_u28_p.write_bytes(_stdlib_canonical_bytes(man_u28))
        man_u28_sha = _stdlib_sha256_file(man_u28_p)

        def _mock_transport_ok(url: str, payload: Any) -> Any:
            if url == cen.SASBDB_RNA_CODES_URL:
                return [{"code": "SASD001"}]
            if url == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASD001.json/":
                return {"code": "SASD001", "experiment_type": "SAXS", "pdb_ids": [], "uniprot_ids": [], "dois": [], "pmids": []}
            if url == cen.BMRB_PDB_MAP_URL:
                return [{"pdb_id": "9ZZZ", "bmrb_ids": ["99999"]}]
            if url == cen.RCSB_SEARCH_URL:
                return {"total_count": 1, "result_set": [{"identifier": "8WAT"}]}
            if url == cen.RCSB_GRAPHQL_URL:
                req_ids = (payload.get("variables") or {}).get("ids") or []
                if req_ids == ["8WAT"]:
                    return {"data": {"entries": [gql_water_ok]}}
                return {"data": {"entries": [
                    {"rcsb_id": hid, "pdbx_database_PDB_obs_spr": [], "polymer_entities": [
                        {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": []},
                         "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": h80_seqs_u28[f"{hid}_1"]},
                         "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}
                    ]} for hid in req_ids
                ]}}
            if url.startswith(cen.EPMC_SEARCH_BASE_URL):
                return {"hitCount": 0, "resultList": {"result": []}}
            raise AssertionError(f"Unexpected mock URL: {url}")

        def _mock_mm(**kw: Any) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], bool, Dict[str, Any]]:
            return [], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MOCK_MM").hexdigest()}

        def _mock_cm(**kw: Any) -> Tuple[Dict[str, List[str]], Dict[str, str], List[str], Dict[str, Any]]:
            return {"8WAT": []}, {"8WAT": "RFAM_NO_HIT"}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"MOCK_CM").hexdigest()}

        ld_ok = u28_tmp / "ld_ok"; ld_ok.mkdir()
        lc_ok = verify_live_preconditions_and_acquire_lock(
            lock_dir=ld_ok, out_path=ld_ok / "live_ok.json", annex_path=fb_u28["annex"],
            manifest_path=man_u28_p, ctrl_env=ctrl_env, expected_bound_paths=fb_u28, require_root_0444_check=False,
        )
        rc_w_ok = _execute_live_with_terminal_ledger(
            out_path=ld_ok / "live_ok.json", ctrl_env=ctrl_env, lc_state=lc_ok,
            run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                manifest_obj=man_u28, manifest_sha256=man_u28_sha,
                local_assets_obj=la_v10_ok, local_assets_sha256=_stdlib_sha256_file(la_u28_p),
                h80_obj=h80_v10_ok, h80_sha256=_stdlib_sha256_file(h80_u28_p),
                out_path=out_path, work_dir=u28_tmp / "w_ok", ctrl_env=ctrl_env,
                transport_override=_mock_transport_ok, verify_disk_assets=False,
                mmseqs_runner_override=_mock_mm, cmscan_runner_override=_mock_cm,
                nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                ccd_counts_override={},
            ),
        )
        term_w_ok = json.loads(lc_ok["terminal_state_path"].read_text(encoding="utf-8"))

        # Early SASBDB failure -> zero RCSB_SEARCH sent & clean COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE!
        search_called_on_sas_fail = []
        def _mock_transport_sas_fail(url: str, payload: Any) -> Any:
            if url == cen.RCSB_SEARCH_URL:
                search_called_on_sas_fail.append(url)
            if url == cen.SASBDB_RNA_CODES_URL:
                return [{"code": "BAD_CODE_NOT_SASD"}]  # Malformed SASBDB code -> fails closed BEFORE BMRB & RCSB_SEARCH!
            raise AssertionError(f"Should not reach {url} (not even BMRB!) after SASBDB failure!")

        ld_sf = u28_tmp / "ld_sf"; ld_sf.mkdir()
        lc_sf = verify_live_preconditions_and_acquire_lock(
            lock_dir=ld_sf, out_path=ld_sf / "live_sf.json", annex_path=fb_u28["annex"],
            manifest_path=man_u28_p, ctrl_env=ctrl_env, expected_bound_paths=fb_u28, require_root_0444_check=False,
        )
        rc_w_sf = _execute_live_with_terminal_ledger(
            out_path=ld_sf / "live_sf.json", ctrl_env=ctrl_env, lc_state=lc_sf,
            run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                manifest_obj=man_u28, manifest_sha256=man_u28_sha,
                local_assets_obj=la_v10_ok, local_assets_sha256=_stdlib_sha256_file(la_u28_p),
                h80_obj=h80_v10_ok, h80_sha256=_stdlib_sha256_file(h80_u28_p),
                out_path=out_path, work_dir=u28_tmp / "w_sf", ctrl_env=ctrl_env,
                transport_override=_mock_transport_sas_fail, verify_disk_assets=False,
                mmseqs_runner_override=_mock_mm, cmscan_runner_override=_mock_cm,
                nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                ccd_counts_override={},
            ),
        )
        term_w_sf = json.loads(lc_sf["terminal_state_path"].read_text(encoding="utf-8"))
        sf_rec_obj = json.loads((ld_sf / "live_sf.json").read_text(encoding="utf-8"))["deterministic_payload"]

        # Mandatory unique_keys_sha256 missing on RCSB_GRAPHQL -> FAILED_HALTED!
        ld_baduk = u28_tmp / "ld_baduk"; ld_baduk.mkdir()
        lc_baduk = verify_live_preconditions_and_acquire_lock(
            lock_dir=ld_baduk, out_path=ld_baduk / "baduk.json", annex_path=fb_u28["annex"],
            manifest_path=man_u28_p, ctrl_env=ctrl_env, expected_bound_paths=fb_u28, require_root_0444_check=False,
        )
        good_rec_copy = json.loads((ld_ok / "live_ok.json").read_text(encoding="utf-8"))
        del good_rec_copy["deterministic_payload"]["source_fetch_receipts"]["RCSB_GRAPHQL"]["unique_keys_sha256"]
        good_rec_copy["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(good_rec_copy["deterministic_payload"])).hexdigest()
        rc_baduk = _execute_live_with_terminal_ledger(
            out_path=ld_baduk / "baduk.json", ctrl_env=ctrl_env, lc_state=lc_baduk,
            run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, good_rec_copy) and 0),
        )
        term_baduk = json.loads(lc_baduk["terminal_state_path"].read_text(encoding="utf-8"))

        u28_ok = (
            cap_guard_ok and miss_rfidx_rej and bad_h80_dom_rej and ccd_ok and solvent_ba1_ok
            and rc_w_ok == 0 and term_w_ok["state"] == "COMPLETED_ONCE_VERIFIED"
            and rc_w_sf == 0 and term_w_sf["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and len(search_called_on_sas_fail) == 0
            and sf_rec_obj["source_fetch_receipts"]["RCSB_SEARCH"]["status"] == "NOT_QUERIED"
            and rc_baduk == 2 and term_baduk["state"] == "FAILED_HALTED"
        )
        tests["u28_v1_0_live_readiness_guards_h80_ccd_and_mock_worker"] = {
            "cap_guard_ok": cap_guard_ok, "miss_rfidx_rej": miss_rfidx_rej, "bad_h80_dom_rej": bad_h80_dom_rej,
            "ccd_ok": ccd_ok, "solvent_ba1_ok": solvent_ba1_ok,
            "mock_live_ok_state": term_w_ok["state"], "mock_sas_fail_state": term_w_sf["state"],
            "zero_search_on_sas_fail": (len(search_called_on_sas_fail) == 0),
            "missing_gql_uk_sha_rej": term_baduk["state"], "pass": u28_ok,
        }
    finally:
        shutil.rmtree(u28_tmp, ignore_errors=True)


    # u29: Full offline closure of Codex #1 §405 & Codex #2 §243:
    #   (1) Production `make_clash_metadata_transport` factory signature & real execution via offline opener/clock/proxy
    #       (ok vs alt_aux raw_sha256 sensitivity, wall-clock deadline hit, request cap hit, proxy unreachable);
    #   (2) True first-error early-stop (SASBDB fail -> BMRB NOT_QUERIED & RCSB_SEARCH NOT_QUERIED);
    #   (3) Partial H80 batch-2 fail preserves batch-1 40 fetched & 2 attempts; forged COMPLETE_80 counts halted;
    #   (4) Partial window fail (RCSB_SEARCH COMPLETE_HITS + RCSB_GRAPHQL FAILED) -> clean COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE;
    #   (5) Codex #2 §243 II #1 EuropePMC epmc_abstracts delivery (dual-hit XL-MS+SAXS -> G_E1=[0,1], G_E2=[0,1], NOT EMPTY!;
    #       cross-entry shared publication; TRUNCATED_PAGE_CAP -> localization/scattering_incomplete_sources preserved!);
    #   (6) Codex #2 §243 II #2 H80 overlap preserves full H80 seeds (never falsely marks target R2 UNEXPOSED!);
    #   (7) Codex #2 §243 II #3 H80 Rfam NOT_ASSESSED + BMRB 3-row distinct units (3 rows, 1 PDB, 2 pairs);
    #   (8) Codex #1 §405.3 #5 repeated live call against sealed 0555 out_dir never mutates permissions!
    u29_tmp = Path(tempfile.mkdtemp(prefix="c8_g0a_u29_"))
    try:
        # (1a) inspect.signature bind check matching execute_live_worker_pipeline's exact call
        sig_tr = inspect.signature(cen.make_clash_metadata_transport)
        sig_tr.bind(audit_log=[], max_total_requests=10, max_total_wall_s=60.0, proxy_check_fn=lambda probe_tcp=True: {}, sleep_fn=lambda dt: None, clock_fn=lambda: 0.0, opener_open_fn=None)

        class _MockHTTPResp:
            def __init__(self, body: bytes, status: int = 200, ctype: str = "application/json") -> None:
                self._buf = io.BytesIO(body)
                self.status = status
                self.headers = {"Content-Type": ctype}
            def read(self, n: int = -1) -> bytes:
                return self._buf.read(n)
            def __enter__(self) -> "_MockHTTPResp":
                return self
            def __exit__(self, *a: Any) -> None:
                pass

        # Prepare full V1.1 synthetic manifests
        bdir29 = u29_tmp / "bound"; bdir29.mkdir()
        fb29: Dict[str, Path] = {}
        fshas29: Dict[str, str] = {}
        for bk in REQUIRED_BOUND_FILE_KEYS:
            fp = bdir29 / f"{bk}.txt"; fp.write_text(f"U29_{bk}\n", encoding="utf-8")
            fb29[bk] = fp; fshas29[bk] = _stdlib_sha256_file(fp)
        la29 = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {k: {"path": f"/s/{k}", "bytes": 128, "sha256": hashlib.sha256(f"U29_{k}".encode()).hexdigest(), "version": "1.1"} for k in REQUIRED_LOCAL_ASSET_KEYS},
            "rfam_cm_index_files": {k: {"path": f"/s/{k}", "bytes": 64, "sha256": hashlib.sha256(f"U29_{k}".encode()).hexdigest(), "version": "14.9"} for k in REQUIRED_RFAM_INDEX_KEYS},
            "rfam_provenance_ledger": {"path": "/s/led.json", "bytes": 64, "sha256": hashlib.sha256(b"U29_LED").hexdigest(), "version": "1.0"},
        }
        h80_ids29 = [f"H{i:03d}" for i in range(80)]
        h80_ent29 = {h: ([f"{h}_1", f"{h}_2"] if h == "H000" else [f"{h}_1"]) for h in h80_ids29}
        h80_seqs29 = {ek: ("MKTAYIAKQRQISFVK" if ek.endswith("_2") else "ACDEFGHIKLMNPQRSTVWY") for eks in h80_ent29.values() for ek in eks}
        h80_29 = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "source_ledgers": {k: {"path": f"/s/{k}.json", "bytes": 64, "sha256": hashlib.sha256(f"U29L_{k}".encode()).hexdigest(), "version": "1.0"} for k in REQUIRED_H80_LEDGER_KEYS},
            "historical_80_pdb_ids": h80_ids29,
            "entry_to_protein_entities": h80_ent29,
            "entity_to_prot_seq_sha256": {ek: hashlib.sha256(s.encode("utf-8")).hexdigest() for ek, s in h80_seqs29.items()},
        }
        la29_p = u29_tmp / "la29.json"; la29_p.write_bytes(_stdlib_canonical_bytes(la29))
        h80_29_p = u29_tmp / "h80_29.json"; h80_29_p.write_bytes(_stdlib_canonical_bytes(h80_29))

        def _mk_gql_entry(eid: str, prot_seq: str = "GGGGGGGGGGGGGG", extra_ent_id: str = "1") -> Dict[str, Any]:
            return {
                "rcsb_id": eid, "rcsb_accession_info": {"initial_release_date": "2026-08-01T00:00:00Z"},
                "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"},
                "rcsb_primary_citation": {"pdbx_database_id_DOI": f"10.1000/{eid.lower()}", "pdbx_database_id_PubMed": 1001, "title": f"RNP {eid}"},
                "pdbx_database_related": [],
                "assemblies": [{
                    "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                    "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                    "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                    "polymer_entity_instances": [
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": extra_ent_id, "asym_id": "A"}},
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "9", "asym_id": "B"}},
                    ],
                    "nonpolymer_entity_instances": [], "branched_entity_instances": [],
                }],
                "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": extra_ent_id, "asym_ids": ["A"], "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": prot_seq, "pdbx_seq_one_letter_code_can": prot_seq},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "9", "asym_ids": ["B"], "uniprot_ids": []},
                     "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "AUGCAUGCAUGCAUG", "pdbx_seq_one_letter_code_can": "AUGCAUGCAUGCAUG"},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                ],
            }

        def _mk_h80_gql_resp(ids_req: List[str]) -> Dict[str, Any]:
            return {"data": {"entries": [
                {"rcsb_id": hid, "pdbx_database_PDB_obs_spr": [], "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": ek.split("_", 1)[1], "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": h80_seqs29[ek]},
                     "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}
                    for ek in h80_ent29[hid]
                ]} for hid in ids_req
            ]}}

        def _run_factory_case(
            tag: str,
            *,
            opener_fn: Any,
            budgets: Optional[Dict[str, Any]] = None,
            clock_fn: Any = (lambda: 100.0),
            proxy_fn: Any = (lambda probe_tcp=True: {"ok": "1"}),
            mm_fn: Optional[Any] = None,
            cm_fn: Optional[Any] = None,
        ) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            buds_u = budgets or {"max_total_requests": 100, "max_wall_s": 60, "max_historical80_requests": 10}
            man_u = {
                "schema": LIVE_MANIFEST_SCHEMA, "run_id": f"RUN_U29_{tag}",
                "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
                "approval_ref": "SYNTH_U29", "budgets": buds_u,
                "local_assets_manifest_path": str(la29_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la29_p),
                "historical_80_manifest_path": str(h80_29_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_29_p),
                "files_sha256": fshas29,
            }
            mp = u29_tmp / f"man_{tag}.json"; mp.write_bytes(_stdlib_canonical_bytes(man_u))
            ld = u29_tmp / f"ld_{tag}"; ld.mkdir()
            op = ld / "out.json"
            lc = verify_live_preconditions_and_acquire_lock(
                lock_dir=ld, out_path=op, annex_path=fb29["annex"], manifest_path=mp,
                ctrl_env=ctrl_env, expected_bound_paths=fb29, require_root_0444_check=False,
            )
            mm_use = mm_fn or (lambda **kw: ([], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MM29").hexdigest()}))
            cm_use = cm_fn or (lambda **kw: ({k: [] for k in kw["in_frame_rnas"]}, {k: "RFAM_NO_HIT" for k in kw["in_frame_rnas"]}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"CM29").hexdigest()}))
            rc = _execute_live_with_terminal_ledger(
                out_path=op, ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                    manifest_obj=man_u, manifest_sha256=_stdlib_sha256_file(mp),
                    local_assets_obj=la29, local_assets_sha256=_stdlib_sha256_file(la29_p),
                    h80_obj=h80_29, h80_sha256=_stdlib_sha256_file(h80_29_p),
                    out_path=out_path, work_dir=u29_tmp / f"w_{tag}", ctrl_env=ctrl_env,
                    verify_disk_assets=False, mmseqs_runner_override=mm_use, cmscan_runner_override=cm_use,
                    nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                    ccd_counts_override={}, clock_fn=clock_fn, sleep_fn=lambda dt: None,
                    proxy_check_fn=proxy_fn, opener_open_fn=opener_fn,
                ),
            )
            term = json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))
            rec = json.loads(op.read_text(encoding="utf-8"))["deterministic_payload"] if op.is_file() else {}
            return rc, term, rec

        # Case A & B (`ok` vs `alt_aux`): REAL factory + Codex #2 §243 II #1 dual-hit XL-MS + SAXS -> G_E1=[0,1], G_E2=[0,1], NOT EMPTY!
        # Also tests BMRB 3-row distinct units (A-x, A-y, A-x -> 3 rows, 1 PDB, 2 pairs) & H80 Rfam NOT_ASSESSED!
        def _mk_opener_dual(sas_code: str, bmrb_tag: str) -> Any:
            def _open(req: Any, timeout: float = 30.0) -> _MockHTTPResp:
                u = req.full_url
                if u == cen.SASBDB_RNA_CODES_URL:
                    return _MockHTTPResp(json.dumps([{"code": sas_code}]).encode())
                if u == f"{cen.SASBDB_SUMMARY_URL_PREFIX}{sas_code}.json/":
                    return _MockHTTPResp(json.dumps({"code": sas_code, "experiment_type": "SAXS", "pdb_ids": [], "uniprot_ids": [], "dois": [], "pmids": []}).encode())
                if u == cen.BMRB_PDB_MAP_URL:
                    return _MockHTTPResp(json.dumps([
                        {"pdb_id": "9BBB", "bmrb_ids": [f"{bmrb_tag}1"]},
                        {"pdb_id": "9BBB", "bmrb_ids": [f"{bmrb_tag}2"]},
                        {"pdb_id": "9BBB", "bmrb_ids": [f"{bmrb_tag}1"]},
                    ]).encode())
                if u == cen.RCSB_SEARCH_URL:
                    return _MockHTTPResp(json.dumps({"total_count": 1, "result_set": [{"identifier": "8EPM"}]}).encode())
                if u == cen.RCSB_GRAPHQL_URL:
                    body = json.loads(req.data.decode("utf-8"))
                    ids_q = body["variables"]["ids"]
                    if ids_q == ["8EPM"]:
                        return _MockHTTPResp(json.dumps({"data": {"entries": [_mk_gql_entry("8EPM")]}}).encode())
                    return _MockHTTPResp(json.dumps(_mk_h80_gql_resp(ids_q)).encode())
                if u.startswith(cen.EPMC_SEARCH_BASE_URL):
                    return _MockHTTPResp(json.dumps({
                        "hitCount": 1,
                        "resultList": {"result": [{"id": "PUB_DUAL_1", "pmid": "999001", "doi": "10.1000/dual", "title": "XL-MS and SAXS study of 8EPM", "abstractText": "Measured by XL-MS and SAXS."}]},
                    }).encode())
                raise AssertionError(u)
            return _open

        rc_a, term_a, rec_a = _run_factory_case("ok", opener_fn=_mk_opener_dual("SASD001", "B"))
        rc_b, term_b, rec_b = _run_factory_case("alt", opener_fn=_mk_opener_dual("SASD999", "C"))
        r2_a = rec_a["census_payload"]["stratified_by_deexposure_rule_R1_to_R4"]["R2"]
        raw_sha_diff_ok = (
            rec_a["source_fetch_receipts"]["SASBDB"]["payload_sha256"] != rec_b["source_fetch_receipts"]["SASBDB"]["payload_sha256"]
            and rec_a["source_fetch_receipts"]["BMRB"]["payload_sha256"] != rec_b["source_fetch_receipts"]["BMRB"]["payload_sha256"]
        )
        bmrb_units_ok = (
            rec_a["source_fetch_receipts"]["BMRB"]["unit_counts"] == {
                "n_raw_rows": 3, "n_raw_pdb_occurrences": 3, "n_raw_pair_items": 3,
                "n_unique_row_pdb_ids": 1, "n_unique_mapped_pdb_ids": 1, "n_unique_pdb_ids": 1,
                "n_unique_pdb_bmrb_pairs": 2, "n_inverted_empty_pdb_rows": 0,
            }
            and rec_a["source_fetch_receipts"]["BMRB"]["raw_count"] == 3
            and rec_a["source_fetch_receipts"]["BMRB"]["unique_count"] == 1
        )
        epmc_dual_ok = (
            rc_a == 0 and term_a["state"] == "COMPLETED_ONCE_VERIFIED"
            and r2_a["unexposed_E1_denominators"]["G_min"] == 0 and r2_a["unexposed_E1_denominators"]["G_max"] == 1
            and r2_a["unexposed_E2_denominators"]["G_min"] == 0 and r2_a["unexposed_E2_denominators"]["G_max"] == 1
            and r2_a["unexposed_E1_routing"]["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
            and r2_a["unexposed_E2_routing"]["routing_decision"] == "STOP_CONFIRMATORY_PROVEN_G_LT_6"
            and rec_a["census_payload"]["separate_rna_rfam_audit"]["historical_80_rfam_coverage_status"] == "NOT_ASSESSED"
            and rec_a["census_payload"]["separate_rna_rfam_audit"]["epmc_delivery_to_extractor"]["entry_abstract_associations_delivered"] == 1
        )

        # Case C: Shared publication across 2 entries + EuropePMC TRUNCATED_PAGE_CAP preserves localization/scattering_incomplete_sources!
        ep2_pg = {"n": 0}
        def _open_shared_and_trunc(req: Any, timeout: float = 30.0) -> _MockHTTPResp:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL:
                return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.BMRB_PDB_MAP_URL:
                return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.RCSB_SEARCH_URL:
                return _MockHTTPResp(json.dumps({"total_count": 2, "result_set": [{"identifier": "8EP1"}, {"identifier": "8EP2"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                if ids_q == ["8EP1", "8EP2"]:
                    return _MockHTTPResp(json.dumps({"data": {"entries": [_mk_gql_entry("8EP1"), _mk_gql_entry("8EP2")]}}).encode())
                return _MockHTTPResp(json.dumps(_mk_h80_gql_resp(ids_q)).encode())
            if u.startswith(cen.EPMC_SEARCH_BASE_URL):
                if "8EP1" in u:
                    return _MockHTTPResp(json.dumps({"hitCount": 1, "resultList": {"result": [{"id": "SHARED_PUB", "pmid": "1", "doi": "", "title": "XL-MS", "abstractText": "XL-MS"}]}}).encode())
                # 8EP2 triggers cursor truncation (20 pages -> TRUNCATED_PAGE_CAP)
                ep2_pg["n"] += 1
                return _MockHTTPResp(json.dumps({"hitCount": 999, "nextCursorMark": f"CUR_{ep2_pg['n']}", "resultList": {"result": [{"id": "SHARED_PUB", "pmid": "1", "doi": "", "title": "XL-MS", "abstractText": "XL-MS"}]}}).encode())
            raise AssertionError(u)

        rc_tr, term_tr, rec_tr = _run_factory_case("trunc", opener_fn=_open_shared_and_trunc)
        in_recs_tr = {r["entry_id"]: r for r in rec_tr["census_payload"]["cartesian_registry"]["in_frame_records"]}
        pe_tr = in_recs_tr["8EP2"]
        loc_ev_tr = pe_tr["localization_adjudication"]["resolved_evidence_items"]
        scat_ev_tr = pe_tr["scattering_adjudication"]["resolved_evidence_items"]
        trunc_src_ok = (
            rc_tr == 0 and term_tr["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and any(it.get("record_id") == "RETRIEVAL_INCOMPLETE_LOCALIZATION" and it.get("source_db") == "EuropePMC" for it in loc_ev_tr)
            and any(it.get("record_id") == "RETRIEVAL_INCOMPLETE_SCATTERING" and it.get("source_db") == "EuropePMC" for it in scat_ev_tr)
            and rec_tr["source_fetch_receipts"]["EuropePMC"]["unique_count"] == 1
            and rec_tr["source_fetch_receipts"]["EuropePMC"]["entry_abstract_associations_fetched"] == 2
        )

        # Case D: Partial window failure (RCSB_SEARCH succeeds 1 entry, RCSB_GRAPHQL fails) -> clean COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE (§405.3 #4)!
        def _open_gql_fail(req: Any, timeout: float = 30.0) -> _MockHTTPResp:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.BMRB_PDB_MAP_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.RCSB_SEARCH_URL: return _MockHTTPResp(json.dumps({"total_count": 1, "result_set": [{"identifier": "8WIN"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL: return _MockHTTPResp(json.dumps({"errors": [{"message": "boom"}]}).encode())
            raise AssertionError(u)
        rc_gf, term_gf, rec_gf = _run_factory_case("gqlfail", opener_fn=_open_gql_fail)
        partial_win_ok = (
            rc_gf == 0 and term_gf["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_gf["source_fetch_receipts"]["RCSB_SEARCH"]["status"] == "COMPLETE_HITS"
            and rec_gf["source_fetch_receipts"]["RCSB_SEARCH"]["unique_count"] == 1
            and rec_gf["source_fetch_receipts"]["RCSB_GRAPHQL"]["status"] == "FAILED"
        )

        # Case E: Partial H80 batch-2 failure preserves batch-1 40 fetched & 2 attempts (§405.3 #3)!
        h80_call_cnt = {"n": 0}
        def _open_h80_b2_fail(req: Any, timeout: float = 30.0) -> _MockHTTPResp:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.BMRB_PDB_MAP_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.RCSB_SEARCH_URL: return _MockHTTPResp(json.dumps({"total_count": 1, "result_set": [{"identifier": "8H2F"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                if ids_q == ["8H2F"]:
                    return _MockHTTPResp(json.dumps({"data": {"entries": [_mk_gql_entry("8H2F")]}}).encode())
                h80_call_cnt["n"] += 1
                if h80_call_cnt["n"] == 1:
                    return _MockHTTPResp(json.dumps(_mk_h80_gql_resp(ids_q)).encode())
                raise OSError("simulated batch 2 disconnect")
            if u.startswith(cen.EPMC_SEARCH_BASE_URL):
                return _MockHTTPResp(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
            raise AssertionError(u)
        rc_hb, term_hb, rec_hb = _run_factory_case("h80b2", opener_fn=_open_h80_b2_fail)
        h80_b2_r = rec_hb["historical_80_fetch_receipt"]
        h80_partial_ok = (
            rc_hb == 0 and term_hb["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and h80_b2_r["status"] == "FAILED" and h80_b2_r["n_fetched"] == 40
            and h80_b2_r["n_batches_attempted"] == 2 and h80_b2_r["n_batches_succeeded"] == 1
            and h80_b2_r["requests_used"] == 2
        )

        # Case F: Forged COMPLETE_80 (n_entities_expected=1, n_entities_verified=0, requests_used=0) rejected (`FAILED_HALTED`)!
        forged_h80_halted = True
        for ftag, mut in (("exp1", {"n_entities_expected": 1}), ("ver0", {"n_entities_verified": 0}), ("req0", {"requests_used": 0})):
            ld_f = u29_tmp / f"ldf_{ftag}"; ld_f.mkdir()
            mp_a = u29_tmp / "man_ok.json"
            lc_f = verify_live_preconditions_and_acquire_lock(lock_dir=ld_f, out_path=ld_f / "o.json", annex_path=fb29["annex"], manifest_path=mp_a, ctrl_env=ctrl_env, expected_bound_paths=fb29, require_root_0444_check=False)
            bad_rec = json.loads((u29_tmp / "ld_ok" / "out.json").read_text(encoding="utf-8"))
            bad_rec["deterministic_payload"]["historical_80_fetch_receipt"].update(mut)
            bad_rec["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(bad_rec["deterministic_payload"])).hexdigest()
            rc_fx = _execute_live_with_terminal_ledger(out_path=ld_f / "o.json", ctrl_env=ctrl_env, lc_state=lc_f, run_fn=lambda out_path, lc_state, br=bad_rec: (_write_immutable_excl_json(out_path, br) and 0))
            tfx = json.loads(lc_f["terminal_state_path"].read_text(encoding="utf-8"))
            if rc_fx != 2 or tfx["state"] != "FAILED_HALTED":
                forged_h80_halted = False

        # Case G: Monotonic wall-clock deadline hit & Proxy unavailable immediate stop (§405.2 & §405.3 #1)!
        clk_box = {"t": 0.0}
        def _adv_clock() -> float:
            clk_box["t"] += 100.0
            return clk_box["t"]
        rc_wt, term_wt, rec_wt = _run_factory_case("wall", opener_fn=_mk_opener_dual("SASD001", "B"), budgets={"max_total_requests": 100, "max_wall_s": 50, "max_historical80_requests": 10}, clock_fn=_adv_clock)
        rc_px, term_px, rec_px = _run_factory_case("proxy", opener_fn=_mk_opener_dual("SASD001", "B"), proxy_fn=lambda probe_tcp=True: (_ for _ in ()).throw(cen.Gate0ATransportError("ERR_PROXY_DOWN")))
        wall_and_proxy_ok = (
            rc_wt == 0 and term_wt["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rc_px == 0 and term_px["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_px["source_fetch_receipts"]["SASBDB"]["status"] == "NOT_QUERIED"
            and rec_px["source_fetch_receipts"]["BMRB"]["status"] == "NOT_QUERIED"
        )

        # Case H: Codex #2 §243 II #2 H80 overlap preserves H000_2 seed (T1 linked to H000_2 NEVER becomes R2 UNEXPOSED!)
        def _open_h80_overlap(req: Any, timeout: float = 30.0) -> _MockHTTPResp:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.BMRB_PDB_MAP_URL: return _MockHTTPResp(json.dumps([]).encode())
            if u == cen.RCSB_SEARCH_URL: return _MockHTTPResp(json.dumps({"total_count": 2, "result_set": [{"identifier": "8TGT"}, {"identifier": "H000"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                if ids_q == ["8TGT", "H000"]:
                    # H000 BA1 only includes entity 1 (NOT H000_2!), while 8TGT has S-edge to H000_2!
                    return _MockHTTPResp(json.dumps({"data": {"entries": [_mk_gql_entry("8TGT", prot_seq="MKTAYIAKQRQISFVK"), _mk_gql_entry("H000", prot_seq="ACDEFGHIKLMNPQRSTVWY")]}}).encode())
                return _MockHTTPResp(json.dumps(_mk_h80_gql_resp(ids_q)).encode())
            if u.startswith(cen.EPMC_SEARCH_BASE_URL): return _MockHTTPResp(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
            raise AssertionError(u)
        rc_ov, term_ov, rec_ov = _run_factory_case(
            "ovlp", opener_fn=_open_h80_overlap,
            mm_fn=lambda **kw: ([("8TGT_1", "H000_2")], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MMOV").hexdigest()}),
        )
        in_recs_ov = {r["entry_id"]: r for r in rec_ov["census_payload"]["cartesian_registry"]["in_frame_records"]}
        r2_ov_exp = in_recs_ov["8TGT"]["graph_exposure_by_rule"]["R2_status"]
        h80_ov_ok = (
            rc_ov == 0
            and rec_ov["historical_80_overlap_audit"]["in_frame_vs_historical80_overlap_ids"] == ["H000"]
            and len(rec_ov["historical_80_overlap_audit"]["overlap_entity_conflicts"]) == 1
            and r2_ov_exp != "UNEXPOSED"
        )

        # Case I: Repeated live call against sealed 0555 out_dir + existing lock never mutates dir mode (§405.3 #5)!
        sealed_dir = u29_tmp / "sealed_out"; sealed_dir.mkdir()
        (sealed_dir / "existing.json").write_text("{}\n", encoding="utf-8")
        os.chmod(sealed_dir, 0o555)
        ld_rep = u29_tmp / "ld_rep"; ld_rep.mkdir()
        (ld_rep / LIVE_START_LOCK_NAME).write_text("{}\n", encoding="utf-8")
        rep_rejected_cleanly = False
        try:
            verify_live_preconditions_and_acquire_lock(lock_dir=ld_rep, out_path=sealed_dir / "existing.json", annex_path=fb29["annex"], manifest_path=u29_tmp / "man_ok.json", ctrl_env=ctrl_env, expected_bound_paths=fb29, require_root_0444_check=False)
        except RuntimeError:
            rep_rejected_cleanly = (stat.S_IMODE(sealed_dir.stat().st_mode) == 0o555)
        os.chmod(sealed_dir, 0o755)

        u29_ok = raw_sha_diff_ok and bmrb_units_ok and epmc_dual_ok and trunc_src_ok and partial_win_ok and h80_partial_ok and forged_h80_halted and wall_and_proxy_ok and h80_ov_ok and rep_rejected_cleanly
        tests["u29_v1_1_codex1_405_and_codex2_243_closures"] = {
            "raw_sha_diff_ok": raw_sha_diff_ok, "bmrb_units_ok": bmrb_units_ok, "epmc_dual_ok": epmc_dual_ok,
            "trunc_src_ok": trunc_src_ok, "partial_win_ok": partial_win_ok, "h80_partial_ok": h80_partial_ok,
            "forged_h80_halted": forged_h80_halted, "wall_and_proxy_ok": wall_and_proxy_ok,
            "h80_ov_ok": h80_ov_ok, "rep_rejected_cleanly": rep_rejected_cleanly, "pass": u29_ok,
        }
    finally:
        shutil.rmtree(u29_tmp, ignore_errors=True)


    # u30: Full offline closure of Codex #1 §407.2 (#1-#4) & Codex #2 §245 (#1-#3):
    #   (1) proxy_loss mid-run (H80 retry proxy fails -> 0 subsequent open_call calls, EuropePMC NOT_QUERIED);
    #   (2) short_init & last_late single absolute monotonic deadline (2s proxy pre-check trims first timeout <= 4s;
    #       last response returning after deadline -> COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE);
    #   (3) cap4 & before_hist pre-send H80 refusal -> n_http_attempts=0, requests_used=0, n_batches_aborted_pre_send=1;
    #       plus retry_ok -> n_http_attempts=3, requests_used=3, n_fetched=80, COMPLETE_80;
    #   (4) Legitimate empty window (Search COMPLETE_ZERO -> GraphQL EMPTY_WINDOW_NO_REQUESTS -> COMPLETED_ONCE_VERIFIED / EMPTY_REAL_ESTIMAND),
    #       plus forged EMPTY_WINDOW_NO_REQUESTS on non-empty Search -> FAILED_HALTED;
    #   (5) BMRB empty-list rows [A -> []] & [A -> [], B -> [y]] distinct row-PDB vs mapped-PDB units & consistent status;
    #   (6) Swapping EuropePMC (A-p, B-q) -> (A-q, B-p) rejected via entry_abstract_pairs_sha256 (`FAILED_HALTED`) +
    #       early-abort overlap_audit_status == NOT_EVALUATED_EARLY_ABORT!
    u30_tmp = Path(tempfile.mkdtemp(prefix="c8_g0a_u30_"))
    try:
        class _R30:
            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body); self.status = 200; self.headers = {"Content-Type": "application/json"}
            def read(self, n: int = -1) -> bytes: return self._buf.read(n)
            def __enter__(self) -> "_R30": return self
            def __exit__(self, *a: Any) -> None: pass

        bdir30 = u30_tmp / "bound"; bdir30.mkdir()
        fb30: Dict[str, Path] = {}; fshas30: Dict[str, str] = {}
        for bk in REQUIRED_BOUND_FILE_KEYS:
            fp = bdir30 / f"{bk}.txt"; fp.write_text(f"U30_{bk}\n", encoding="utf-8")
            fb30[bk] = fp; fshas30[bk] = _stdlib_sha256_file(fp)
        la30 = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {k: {"path": f"/s/{k}", "bytes": 128, "sha256": hashlib.sha256(f"U30_{k}".encode()).hexdigest(), "version": "1.2"} for k in REQUIRED_LOCAL_ASSET_KEYS},
            "rfam_cm_index_files": {k: {"path": f"/s/{k}", "bytes": 64, "sha256": hashlib.sha256(f"U30_{k}".encode()).hexdigest(), "version": "14.9"} for k in REQUIRED_RFAM_INDEX_KEYS},
            "rfam_provenance_ledger": {"path": "/s/led.json", "bytes": 64, "sha256": hashlib.sha256(b"U30_LED").hexdigest(), "version": "1.0"},
        }
        h80_ids30 = [f"H{i:03d}" for i in range(80)]
        h80_seqs30 = {f"{h}_1": "ACDEFGHIKLMNPQRSTVWY" for h in h80_ids30}
        h80_30 = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "source_ledgers": {k: {"path": f"/s/{k}.json", "bytes": 64, "sha256": hashlib.sha256(f"U30L_{k}".encode()).hexdigest(), "version": "1.0"} for k in REQUIRED_H80_LEDGER_KEYS},
            "historical_80_pdb_ids": h80_ids30,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_ids30},
            "entity_to_prot_seq_sha256": {ek: hashlib.sha256(s.encode("utf-8")).hexdigest() for ek, s in h80_seqs30.items()},
        }
        la30_p = u30_tmp / "la30.json"; la30_p.write_bytes(_stdlib_canonical_bytes(la30))
        h80_30_p = u30_tmp / "h80_30.json"; h80_30_p.write_bytes(_stdlib_canonical_bytes(h80_30))

        def _e30(eid: str) -> Dict[str, Any]:
            return {
                "rcsb_id": eid, "rcsb_accession_info": {"initial_release_date": "2026-08-01T00:00:00Z"},
                "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"},
                "rcsb_primary_citation": {"pdbx_database_id_DOI": f"10.1000/{eid.lower()}", "pdbx_database_id_PubMed": 1, "title": eid},
                "pdbx_database_related": [],
                "assemblies": [{
                    "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                    "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                    "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                    "polymer_entity_instances": [
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}},
                    ], "nonpolymer_entity_instances": [], "branched_entity_instances": [],
                }],
                "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"], "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "GGGGGGGGGG", "pdbx_seq_one_letter_code_can": "GGGGGGGGGG"},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"], "uniprot_ids": []},
                     "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "AUGCAUGCAUGCAUG", "pdbx_seq_one_letter_code_can": "AUGCAUGCAUGCAUG"},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                ],
            }

        def _h30(ids_req: List[str]) -> Dict[str, Any]:
            return {"data": {"entries": [
                {"rcsb_id": hid, "pdbx_database_PDB_obs_spr": [], "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": h80_seqs30[f"{hid}_1"]},
                     "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}
                ]} for hid in ids_req
            ]}}

        def _run30(tag: str, *, opener_fn: Any, budgets: Optional[Dict[str, Any]] = None, clock_fn: Any = (lambda: 0.0), proxy_fn: Any = (lambda probe_tcp=True: {"ok": "1"})) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            buds_u = budgets or {"max_total_requests": 100, "max_wall_s": 60, "max_historical80_requests": 10}
            man_u = {
                "schema": LIVE_MANIFEST_SCHEMA, "run_id": f"RUN_U30_{tag}",
                "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
                "approval_ref": "SYNTH_U30", "budgets": buds_u,
                "local_assets_manifest_path": str(la30_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la30_p),
                "historical_80_manifest_path": str(h80_30_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_30_p),
                "files_sha256": fshas30,
            }
            mp = u30_tmp / f"man_{tag}.json"; mp.write_bytes(_stdlib_canonical_bytes(man_u))
            ld = u30_tmp / f"ld_{tag}"; ld.mkdir()
            op = ld / "out.json"
            lc = verify_live_preconditions_and_acquire_lock(lock_dir=ld, out_path=op, annex_path=fb30["annex"], manifest_path=mp, ctrl_env=ctrl_env, expected_bound_paths=fb30, require_root_0444_check=False)
            rc = _execute_live_with_terminal_ledger(
                out_path=op, ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                    manifest_obj=man_u, manifest_sha256=_stdlib_sha256_file(mp),
                    local_assets_obj=la30, local_assets_sha256=_stdlib_sha256_file(la30_p),
                    h80_obj=h80_30, h80_sha256=_stdlib_sha256_file(h80_30_p),
                    out_path=out_path, work_dir=u30_tmp / f"w_{tag}", ctrl_env=ctrl_env,
                    verify_disk_assets=False,
                    mmseqs_runner_override=lambda **kw: ([], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MM30").hexdigest()}),
                    cmscan_runner_override=lambda **kw: ({k: [] for k in kw["in_frame_rnas"]}, {k: "RFAM_NO_HIT" for k in kw["in_frame_rnas"]}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"CM30").hexdigest()}),
                    nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                    ccd_counts_override={}, clock_fn=clock_fn, sleep_fn=lambda dt: None,
                    proxy_check_fn=proxy_fn, opener_open_fn=opener_fn,
                ),
            )
            term = json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))
            rec = json.loads(op.read_text(encoding="utf-8"))["deterministic_payload"] if op.is_file() else {}
            return rc, term, rec

        # (1) proxy_loss mid-run during H80 retry -> 0 subsequent open_call calls, EuropePMC NOT_QUERIED!
        pl_state = {"calls_after_drop": 0, "dropped": False, "h80_seen": 0, "px_calls": 0}
        def _px_loss(probe_tcp: bool = True) -> Dict[str, str]:
            pl_state["px_calls"] += 1
            if pl_state["px_calls"] >= 2:
                pl_state["dropped"] = True
                raise cen.Gate0ATransportError("ERR_CLASH_PROXY_UNREACHABLE")
            return {"ok": "1"}
        def _op_pl(req: Any, timeout: float = 30.0) -> _R30:
            if pl_state["dropped"]:
                pl_state["calls_after_drop"] += 1
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R30(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R30(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R30(json.dumps({"total_count": 1, "result_set": [{"identifier": "8PL1"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8PL1"]: return _R30(json.dumps({"data": {"entries": [_e30("8PL1")]}}).encode())
                pl_state["h80_seen"] += 1
                raise TimeoutError("timed out")
            raise AssertionError(f"Should not reach {u} after mid-run proxy loss!")
        rc_pl, term_pl, rec_pl = _run30("pl", opener_fn=_op_pl, proxy_fn=_px_loss)
        proxy_loss_ok = (
            rc_pl == 0 and term_pl["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and pl_state["calls_after_drop"] == 0
            and rec_pl["proxy_hard_stopped"] is True
            and rec_pl["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        # (2a) short_init: 2.0s spent in proxy_check_fn -> first HTTP call gets timeout <= 4.0s (single deadline!)
        # (2b) last_late: final EuropePMC response finishes at t=6.1 > 6.0 -> COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE!
        si_clk = {"t": 0.0}; si_first_to = {"v": None}
        def _px_2s(probe_tcp: bool = True) -> Dict[str, str]:
            si_clk["t"] += 2.0
            return {"ok": "1"}
        def _op_late(req: Any, timeout: float = 30.0) -> _R30:
            if si_first_to["v"] is None:
                si_first_to["v"] = timeout
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R30(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R30(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R30(json.dumps({"total_count": 1, "result_set": [{"identifier": "8LT1"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8LT1"]: return _R30(json.dumps({"data": {"entries": [_e30("8LT1")]}}).encode())
                return _R30(json.dumps(_h30(ids_q)).encode())
            # Final EuropePMC returns after 6.0s deadline (t=6.1)!
            si_clk["t"] = 6.1
            return _R30(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
        rc_lt, term_lt, rec_lt = _run30("late", opener_fn=_op_late, budgets={"max_total_requests": 100, "max_wall_s": 6.0, "max_historical80_requests": 10}, clock_fn=lambda: si_clk["t"], proxy_fn=_px_2s)
        single_deadline_ok = (
            si_first_to["v"] is not None and si_first_to["v"] <= 4.0 + 1e-9
            and rc_lt == 0 and term_lt["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_lt["wall_time_exceeded"] is True
        )

        # (3a) cap4: max_total_requests=4 -> H80 refused pre-send -> n_http_attempts=0, requests_used=0, n_batches_aborted_pre_send=1!
        # (3b) retry_ok: H80 batch 1 times out once then succeeds, batch 2 succeeds -> n_http_attempts=3, n_fetched=80, COMPLETE_80!
        def _op_std(req: Any, timeout: float = 30.0) -> _R30:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R30(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R30(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R30(json.dumps({"total_count": 1, "result_set": [{"identifier": "8C41"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8C41"]: return _R30(json.dumps({"data": {"entries": [_e30("8C41")]}}).encode())
                return _R30(json.dumps(_h30(ids_q)).encode())
            return _R30(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
        rc_c4, term_c4, rec_c4 = _run30("cap4", opener_fn=_op_std, budgets={"max_total_requests": 4, "max_wall_s": 60, "max_historical80_requests": 10})
        h80_c4 = rec_c4["historical_80_fetch_receipt"]
        rt_box = {"n": 0}
        def _op_retry(req: Any, timeout: float = 30.0) -> _R30:
            u = req.full_url
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q != ["8C41"]:
                    rt_box["n"] += 1
                    if rt_box["n"] == 1:
                        raise TimeoutError("timed out once")
                    return _R30(json.dumps(_h30(ids_q)).encode())
            return _op_std(req, timeout=timeout)
        rc_rt, term_rt, rec_rt = _run30("rtok", opener_fn=_op_retry)
        h80_rt = rec_rt["historical_80_fetch_receipt"]
        presend_and_retry_ok = (
            rc_c4 == 0 and term_c4["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and h80_c4["n_batches_attempted"] == 1 and h80_c4["n_batches_aborted_pre_send"] == 1
            and h80_c4["n_http_attempts"] == 0 and h80_c4["requests_used"] == 0
            and rc_rt == 0 and term_rt["state"] == "COMPLETED_ONCE_VERIFIED"
            and h80_rt["status"] == "COMPLETE_80" and h80_rt["n_http_attempts"] == 3 and h80_rt["n_fetched"] == 80
        )

        # (4) Legitimate empty window (Search COMPLETE_ZERO -> GraphQL EMPTY_WINDOW_NO_REQUESTS -> COMPLETED_ONCE_VERIFIED / EMPTY_REAL_ESTIMAND)
        #     + BMRB empty-list row [A -> []] yields raw=1, unique=1, mapped=0, COMPLETE_HITS (not contradictory COMPLETE_ZERO)!
        def _op_empty_and_bmrb_empty(req: Any, timeout: float = 30.0) -> _R30:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R30(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R30(json.dumps([{"pdb_id": "1AAA", "bmrb_ids": []}]).encode())
            if u == cen.RCSB_SEARCH_URL: return _R30(json.dumps({"total_count": 0, "result_set": []}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                return _R30(json.dumps(_h30(ids_q)).encode())
            raise AssertionError(u)
        rc_ew, term_ew, rec_ew = _run30("ewin", opener_fn=_op_empty_and_bmrb_empty)
        bmrb_e1 = rec_ew["source_fetch_receipts"]["BMRB"]
        empty_win_and_bmrb_ok = (
            rc_ew == 0 and term_ew["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_ew["primary_r2_e1_routing"] == "EMPTY_REAL_ESTIMAND"
            and rec_ew["source_fetch_receipts"]["RCSB_GRAPHQL"]["status"] == "COMPLETE_ZERO"
            and rec_ew["source_fetch_receipts"]["RCSB_GRAPHQL"]["payload_sha256"] is None
            and rec_ew["source_fetch_receipts"]["RCSB_GRAPHQL"]["payload_sha256_kind"] == "EMPTY_WINDOW_NO_REQUESTS"
            and bmrb_e1["status"] == "COMPLETE_HITS" and bmrb_e1["raw_count"] == 1 and bmrb_e1["unique_count"] == 1
            and bmrb_e1["unit_counts"]["n_unique_row_pdb_ids"] == 1 and bmrb_e1["unit_counts"]["n_unique_mapped_pdb_ids"] == 0
        )

        # (5) BMRB mixed [A -> [], B -> [y]] distinct counts + forged EMPTY_WINDOW_NO_REQUESTS on non-empty Search rejected
        #     + swapped EuropePMC pair-set digest rejected (`ERR_LIVE_RECEIPT_EPMC_PAIRS_SHA_MISMATCH`) + early-abort overlap status!
        bm_map2, bm_u2 = cen.fetch_bmrb_pdb_mapping_with_counts(lambda url, pl: [{"pdb_id": "1AAA", "bmrb_ids": []}, {"pdb_id": "1BBB", "bmrb_ids": ["9001"]}])
        bmrb_mix_ok = (bm_u2["n_raw_rows"] == 2 and bm_u2["n_unique_row_pdb_ids"] == 2 and bm_u2["n_unique_mapped_pdb_ids"] == 1 and bm_u2["n_unique_pdb_bmrb_pairs"] == 1 and bm_map2 == {"1BBB": ["9001"]})

        ld_sw = u30_tmp / "ld_sw"; ld_sw.mkdir()
        lc_sw = verify_live_preconditions_and_acquire_lock(lock_dir=ld_sw, out_path=ld_sw / "o.json", annex_path=fb30["annex"], manifest_path=u30_tmp / "man_rtok.json", ctrl_env=ctrl_env, expected_bound_paths=fb30, require_root_0444_check=False)
        sw_rec = json.loads((u30_tmp / "ld_rtok" / "out.json").read_text(encoding="utf-8"))
        sw_rec["deterministic_payload"]["source_fetch_receipts"]["EuropePMC"]["entry_abstract_pairs_sha256"] = hashlib.sha256(b"SWAPPED_PAIRS").hexdigest()
        sw_rec["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(sw_rec["deterministic_payload"])).hexdigest()
        rc_sw = _execute_live_with_terminal_ledger(out_path=ld_sw / "o.json", ctrl_env=ctrl_env, lc_state=lc_sw, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, sw_rec) and 0))
        term_sw = json.loads(lc_sw["terminal_state_path"].read_text(encoding="utf-8"))

        # Check early-abort overlap_audit_status
        rc_ea, _, rec_ea = _run30("ea", opener_fn=lambda req, timeout=30.0: _R30(b'[{"code":"BAD"}]'))
        overlap_early_ok = (rc_ea == 0 and rec_ea["historical_80_overlap_audit"]["overlap_audit_status"] == "NOT_EVALUATED_EARLY_ABORT" and rec_ew["historical_80_overlap_audit"]["overlap_audit_status"] == "EVALUATED")

        # (6) Additional exact boundaries from `#1 §407.2 #2-#4` & `#2 §245`:
        #   - cap5 `(1,0)` H80 batch 0 ok, batch 1 refused pre-send -> attempted=2, succeeded=1, aborted_pre_send=1, http=1, requests_used=1, fetched=40
        #   - before_hist wall-clock expired before H80 -> NOT_QUERIED, aborted_pre_send=2, http=0, requests_used=0, EuropePMC NOT_QUERIED
        #   - H80 no-audit-log failure -> n_http_attempts=None, requests_used=None, n_http_attempts_known=False, FAILED
        #   - forged EMPTY_WINDOW_NO_REQUESTS on non-empty Search -> FAILED_HALTED
        #   - local cmscan crossing deadline_mono -> wall_time_exceeded=True, COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE
        rc_c5, term_c5, rec_c5 = _run30("cap5", opener_fn=_op_std, budgets={"max_total_requests": 5, "max_wall_s": 60, "max_historical80_requests": 10})
        h80_c5 = rec_c5["historical_80_fetch_receipt"]
        cap5_batch1_presend_ok = (
            rc_c5 == 0 and term_c5["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and h80_c5["status"] == "FAILED" and h80_c5["n_batches_attempted"] == 2
            and h80_c5["n_batches_succeeded"] == 1 and h80_c5["n_batches_aborted_pre_send"] == 1
            and h80_c5["n_http_attempts"] == 1 and h80_c5["requests_used"] == 1 and h80_c5["n_fetched"] == 40
        )

        bh_clk = {"t": 0.0}
        def _op_bh(req: Any, timeout: float = 30.0) -> _R30:
            u = req.full_url
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8C41"]:
                    bh_clk["t"] = 6.0  # exactly exhausts budget right after window GraphQL (before H80)
                    return _R30(json.dumps({"data": {"entries": [_e30("8C41")]}}).encode())
                raise AssertionError("H80 must not be sent after wall budget exhausted!")
            return _op_std(req, timeout=timeout)
        rc_bh, term_bh, rec_bh = _run30("bhist", opener_fn=_op_bh, budgets={"max_total_requests": 100, "max_wall_s": 6, "max_historical80_requests": 10}, clock_fn=lambda: bh_clk["t"])
        h80_bh = rec_bh["historical_80_fetch_receipt"]
        before_hist_ok = (
            rc_bh == 0 and term_bh["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and h80_bh["status"] == "NOT_QUERIED" and h80_bh["n_batches_attempted"] == 0
            and h80_bh["n_batches_aborted_pre_send"] == 2 and h80_bh["n_http_attempts"] == 0
            and h80_bh["requests_used"] == 0 and rec_bh["wall_time_exceeded"] is True
            and rec_bh["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        val_h80_30 = cen.validate_historical_80_manifest_v1_0_strict(h80_30)
        nl_calls = {"n": 0}
        def _nolog_tr(url: str, payload: Any) -> Any:
            nl_calls["n"] += 1
            if nl_calls["n"] == 1:
                return _h30(payload["variables"]["ids"])
            raise cen.Gate0ATransportError("ERR_SIM_NO_LOG_FAIL")
        _, h80_nl = cen.fetch_rcsb_historical_80_metadata(_nolog_tr, historical_80_validated=val_h80_30, batch_size=40, max_requests=10, audit_log=None)
        h80_nolog_unknown_ok = (
            h80_nl["status"] == "FAILED" and h80_nl["n_batches_attempted"] == 2 and h80_nl["n_batches_succeeded"] == 1
            and h80_nl["n_http_attempts"] is None and h80_nl["requests_used"] is None
            and h80_nl["n_http_attempts_known"] is False and h80_nl["n_fetched"] == 40
        )

        ld_fe = u30_tmp / "ld_fe"; ld_fe.mkdir()
        lc_fe = verify_live_preconditions_and_acquire_lock(lock_dir=ld_fe, out_path=ld_fe / "o.json", annex_path=fb30["annex"], manifest_path=u30_tmp / "man_rtok.json", ctrl_env=ctrl_env, expected_bound_paths=fb30, require_root_0444_check=False)
        fe_rec = json.loads((u30_tmp / "ld_rtok" / "out.json").read_text(encoding="utf-8"))
        fe_rec["deterministic_payload"]["source_fetch_receipts"]["RCSB_GRAPHQL"]["status"] = "COMPLETE_ZERO"
        fe_rec["deterministic_payload"]["source_fetch_receipts"]["RCSB_GRAPHQL"]["payload_sha256"] = None
        fe_rec["deterministic_payload"]["source_fetch_receipts"]["RCSB_GRAPHQL"]["payload_sha256_kind"] = "EMPTY_WINDOW_NO_REQUESTS"
        fe_rec["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fe_rec["deterministic_payload"])).hexdigest()
        rc_fe = _execute_live_with_terminal_ledger(out_path=ld_fe / "o.json", ctrl_env=ctrl_env, lc_state=lc_fe, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, fe_rec) and 0))
        term_fe = json.loads(lc_fe["terminal_state_path"].read_text(encoding="utf-8"))

        loc_clk = {"t": 0.0}
        buds_loc = {"max_total_requests": 100, "max_wall_s": 6, "max_historical80_requests": 10}
        man_loc = {
            "schema": LIVE_MANIFEST_SCHEMA, "run_id": "RUN_U30_LOCOV",
            "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
            "approval_ref": "SYNTH_U30", "budgets": buds_loc,
            "local_assets_manifest_path": str(la30_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la30_p),
            "historical_80_manifest_path": str(h80_30_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_30_p),
            "files_sha256": fshas30,
        }
        mp_loc = u30_tmp / "man_loc.json"; mp_loc.write_bytes(_stdlib_canonical_bytes(man_loc))
        ld_loc = u30_tmp / "ld_loc"; ld_loc.mkdir()
        lc_loc = verify_live_preconditions_and_acquire_lock(lock_dir=ld_loc, out_path=ld_loc / "out.json", annex_path=fb30["annex"], manifest_path=mp_loc, ctrl_env=ctrl_env, expected_bound_paths=fb30, require_root_0444_check=False)
        def _cm_over(**kw: Any) -> Any:
            loc_clk["t"] = 6.5  # crosses 6.0s wall deadline during local cmscan
            return ({k: [] for k in kw["in_frame_rnas"]}, {k: "RFAM_NO_HIT" for k in kw["in_frame_rnas"]}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"CM30").hexdigest()})
        rc_loc = _execute_live_with_terminal_ledger(
            out_path=ld_loc / "out.json", ctrl_env=ctrl_env, lc_state=lc_loc,
            run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                manifest_obj=man_loc, manifest_sha256=_stdlib_sha256_file(mp_loc),
                local_assets_obj=la30, local_assets_sha256=_stdlib_sha256_file(la30_p),
                h80_obj=h80_30, h80_sha256=_stdlib_sha256_file(h80_30_p),
                out_path=out_path, work_dir=u30_tmp / "w_loc", ctrl_env=ctrl_env, verify_disk_assets=False,
                mmseqs_runner_override=lambda **kw: ([], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MM30").hexdigest()}),
                cmscan_runner_override=_cm_over,
                nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                ccd_counts_override={}, clock_fn=lambda: loc_clk["t"], sleep_fn=lambda dt: None,
                proxy_check_fn=lambda probe_tcp=True: {"ok": "1"}, opener_open_fn=_op_std,
            ),
        )
        term_loc = json.loads(lc_loc["terminal_state_path"].read_text(encoding="utf-8"))
        rec_loc = json.loads((ld_loc / "out.json").read_text(encoding="utf-8"))["deterministic_payload"]
        local_over_deadline_ok = (
            rc_loc == 0 and term_loc["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_loc["wall_time_exceeded"] is True
            and rec_loc["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        u30_ok = (
            proxy_loss_ok and single_deadline_ok and presend_and_retry_ok and empty_win_and_bmrb_ok
            and bmrb_mix_ok and (rc_sw == 2 and term_sw["state"] == "FAILED_HALTED") and overlap_early_ok
            and cap5_batch1_presend_ok and before_hist_ok and h80_nolog_unknown_ok
            and (rc_fe == 2 and term_fe["state"] == "FAILED_HALTED") and local_over_deadline_ok
        )
        tests["u30_v1_2_codex1_407_and_codex2_245_closures"] = {
            "proxy_loss_ok": proxy_loss_ok, "single_deadline_ok": single_deadline_ok,
            "presend_and_retry_ok": presend_and_retry_ok, "empty_win_and_bmrb_ok": empty_win_and_bmrb_ok,
            "bmrb_mix_ok": bmrb_mix_ok, "epmc_pair_swap_rej": term_sw["state"],
            "overlap_early_ok": overlap_early_ok, "cap5_batch1_presend_ok": cap5_batch1_presend_ok,
            "before_hist_ok": before_hist_ok, "h80_nolog_unknown_ok": h80_nolog_unknown_ok,
            "forged_empty_win_rej": term_fe["state"], "local_over_deadline_ok": local_over_deadline_ok,
            "pass": u30_ok,
        }
    finally:
        shutil.rmtree(u30_tmp, ignore_errors=True)

    # u31: Codex #1 §409.2 local Clash proxy connection refusal during normal attempt + ambiguous non-HTTP transport failure
    #      re-check + remote HTTP 404 separation + Codex #2 §247 #3 required EuropePMC pair-set digest & real (A-p,B-q) swap!
    u31_tmp = Path(tempfile.mkdtemp(prefix="c8_g0a_u31_"))
    try:
        import urllib.error as _ue31
        import io as _io31

        class _R31:
            def __init__(self, payload: bytes, status: int = 200) -> None:
                self._b = payload; self.status = status; self.headers = {"Content-Type": "application/json"}
            def read(self, n: int = -1) -> bytes:
                return self._b if n < 0 else self._b[:n]
            def __enter__(self) -> "_R31": return self
            def __exit__(self, *a: Any) -> None: pass

        bdir31 = u31_tmp / "bound"; bdir31.mkdir()
        fb31: Dict[str, Path] = {}; fshas31: Dict[str, str] = {}
        for bk in REQUIRED_BOUND_FILE_KEYS:
            fp = bdir31 / f"{bk}.txt"; fp.write_text(f"U31_{bk}\n", encoding="utf-8")
            fb31[bk] = fp; fshas31[bk] = _stdlib_sha256_file(fp)
        la31 = {
            "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
            "assets": {k: {"path": f"/a/{k}", "bytes": 128, "sha256": hashlib.sha256(f"U31A_{k}".encode()).hexdigest(), "version": "1.3"} for k in REQUIRED_LOCAL_ASSET_KEYS},
            "rfam_cm_index_files": {k: {"path": f"/a/{k}", "bytes": 64, "sha256": hashlib.sha256(f"U31I_{k}".encode()).hexdigest(), "version": "14.9"} for k in REQUIRED_RFAM_INDEX_KEYS},
            "rfam_provenance_ledger": {"path": "/a/led.json", "bytes": 64, "sha256": hashlib.sha256(b"U31_LED").hexdigest(), "version": "1.0"},
        }
        h80_ids31 = [f"G{i:03d}" for i in range(80)]
        h80_seqs31 = {f"{h}_1": "ACDEFGHIKLMNPQRSTVWY" for h in h80_ids31}
        h80_31 = {
            "schema": HISTORICAL_80_MANIFEST_SCHEMA,
            "excluded_not_in_historical_80": ["9U47"],
            "source_ledgers": {k: {"path": f"/s/{k}.json", "bytes": 64, "sha256": hashlib.sha256(f"U31L_{k}".encode()).hexdigest(), "version": "1.0"} for k in REQUIRED_H80_LEDGER_KEYS},
            "historical_80_pdb_ids": h80_ids31,
            "entry_to_protein_entities": {h: [f"{h}_1"] for h in h80_ids31},
            "entity_to_prot_seq_sha256": {ek: hashlib.sha256(s.encode("utf-8")).hexdigest() for ek, s in h80_seqs31.items()},
        }
        la31_p = u31_tmp / "la31.json"; la31_p.write_bytes(_stdlib_canonical_bytes(la31))
        h80_31_p = u31_tmp / "h80_31.json"; h80_31_p.write_bytes(_stdlib_canonical_bytes(h80_31))

        def _e31(eid: str) -> Dict[str, Any]:
            return {
                "rcsb_id": eid, "rcsb_accession_info": {"initial_release_date": "2026-08-01T00:00:00Z"},
                "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"},
                "rcsb_primary_citation": {"pdbx_database_id_DOI": f"10.1000/{eid.lower()}", "pdbx_database_id_PubMed": 1, "title": eid},
                "pdbx_database_related": [],
                "assemblies": [{
                    "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                    "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                    "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                    "polymer_entity_instances": [
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A"}},
                        {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B"}},
                    ], "nonpolymer_entity_instances": [], "branched_entity_instances": [],
                }],
                "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"], "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "GGGGGGGGGG", "pdbx_seq_one_letter_code_can": "GGGGGGGGGG"},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"], "uniprot_ids": []},
                     "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "AUGCAUGCAUGCAUG", "pdbx_seq_one_letter_code_can": "AUGCAUGCAUGCAUG"},
                     "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                ],
            }

        def _h31(ids_req: List[str]) -> Dict[str, Any]:
            return {"data": {"entries": [
                {"rcsb_id": hid, "pdbx_database_PDB_obs_spr": [], "polymer_entities": [
                    {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": []},
                     "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": h80_seqs31[f"{hid}_1"]},
                     "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}
                ]} for hid in ids_req
            ]}}

        def _run31(tag: str, *, opener_fn: Any, proxy_fn: Any = (lambda probe_tcp=True: {"ok": "1"})) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            man_u = {
                "schema": LIVE_MANIFEST_SCHEMA, "run_id": f"RUN_U31_{tag}",
                "snapshot_date_iso": "2026-12-31", "authorized_capture_date_iso": "2026-12-31",
                "approval_ref": "SYNTH_U31", "budgets": {"max_total_requests": 100, "max_wall_s": 60, "max_historical80_requests": 10},
                "local_assets_manifest_path": str(la31_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la31_p),
                "historical_80_manifest_path": str(h80_31_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_31_p),
                "files_sha256": fshas31,
            }
            mp = u31_tmp / f"man_{tag}.json"; mp.write_bytes(_stdlib_canonical_bytes(man_u))
            ld = u31_tmp / f"ld_{tag}"; ld.mkdir()
            op = ld / "out.json"
            lc = verify_live_preconditions_and_acquire_lock(lock_dir=ld, out_path=op, annex_path=fb31["annex"], manifest_path=mp, ctrl_env=ctrl_env, expected_bound_paths=fb31, require_root_0444_check=False)
            rc = _execute_live_with_terminal_ledger(
                out_path=op, ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                    manifest_obj=man_u, manifest_sha256=_stdlib_sha256_file(mp),
                    local_assets_obj=la31, local_assets_sha256=_stdlib_sha256_file(la31_p),
                    h80_obj=h80_31, h80_sha256=_stdlib_sha256_file(h80_31_p),
                    out_path=out_path, work_dir=u31_tmp / f"w_{tag}", ctrl_env=ctrl_env,
                    verify_disk_assets=False,
                    mmseqs_runner_override=lambda **kw: ([], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MM31").hexdigest()}),
                    cmscan_runner_override=lambda **kw: ({k: [] for k in kw["in_frame_rnas"]}, {k: "RFAM_NO_HIT" for k in kw["in_frame_rnas"]}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"CM31").hexdigest()}),
                    nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                    ccd_counts_override={}, clock_fn=lambda: 0.0, sleep_fn=lambda dt: None,
                    proxy_check_fn=proxy_fn, opener_open_fn=opener_fn,
                ),
            )
            term = json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))
            rec = json.loads(op.read_text(encoding="utf-8"))["deterministic_payload"] if op.is_file() else {}
            return rc, term, rec

        # (1) Startup proxy unavailable -> 0 open_call calls, all sources NOT_QUERIED, proxy_hard_stopped=True
        st_cnt = {"opens": 0}
        def _op_never(req: Any, timeout: float = 30.0) -> _R31:
            st_cnt["opens"] += 1
            raise AssertionError("open_call must not run when startup proxy fails")
        rc_s0, term_s0, rec_s0 = _run31("init_dead", opener_fn=_op_never, proxy_fn=lambda probe_tcp=True: (_ for _ in ()).throw(cen.Gate0ATransportError("ERR_CLASH_PROXY_UNREACHABLE")))
        startup_proxy_dead_ok = (
            rc_s0 == 0 and term_s0["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and st_cnt["opens"] == 0 and rec_s0["proxy_hard_stopped"] is True
            and all(rec_s0["source_fetch_receipts"][s]["status"] == "NOT_QUERIED" for s in REQUIRED_FIVE_SOURCES)
            and rec_s0["historical_80_fetch_receipt"]["status"] == "NOT_QUERIED"
        )

        # (2a) Normal attempt local Clash ConnectionRefusedError wrapped in URLError on H80 batch 0 (`§409.2`)
        c0_cnt = {"total": 0, "after": 0, "refused": False}
        def _op_refuse_b0(req: Any, timeout: float = 30.0) -> _R31:
            c0_cnt["total"] += 1
            if c0_cnt["refused"]:
                c0_cnt["after"] += 1
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R31(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R31(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R31(json.dumps({"total_count": 1, "result_set": [{"identifier": "8RF0"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8RF0"]: return _R31(json.dumps({"data": {"entries": [_e31("8RF0")]}}).encode())
                c0_cnt["refused"] = True
                raise _ue31.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"))
            raise AssertionError(f"Should not reach {u} after local Clash ConnectionRefusedError!")
        rc_r0, term_r0, rec_r0 = _run31("refuse_b0", opener_fn=_op_refuse_b0)
        h80_r0 = rec_r0["historical_80_fetch_receipt"]
        conn_refused_b0_ok = (
            rc_r0 == 0 and term_r0["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and c0_cnt["total"] == 5 and c0_cnt["after"] == 0
            and rec_r0["proxy_hard_stopped"] is True
            and h80_r0["status"] == "FAILED" and h80_r0["n_fetched"] == 0
            and h80_r0["n_http_attempts"] == 1 and h80_r0["requests_used"] == 1 and h80_r0["n_batches_aborted_pre_send"] == 0
            and rec_r0["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        # (2b) Normal attempt local Clash ConnectionRefusedError wrapped in URLError on H80 batch 1 (`§409.2`, 40 entries preserved!)
        c1_cnt = {"total": 0, "after": 0, "refused": False, "h80_n": 0}
        def _op_refuse_b1(req: Any, timeout: float = 30.0) -> _R31:
            c1_cnt["total"] += 1
            if c1_cnt["refused"]:
                c1_cnt["after"] += 1
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R31(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R31(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R31(json.dumps({"total_count": 1, "result_set": [{"identifier": "8RF1"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8RF1"]: return _R31(json.dumps({"data": {"entries": [_e31("8RF1")]}}).encode())
                c1_cnt["h80_n"] += 1
                if c1_cnt["h80_n"] == 1:
                    return _R31(json.dumps(_h31(ids_q)).encode())
                c1_cnt["refused"] = True
                raise _ue31.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"))
            raise AssertionError(f"Should not reach {u} after batch-1 ConnectionRefusedError!")
        rc_r1, term_r1, rec_r1 = _run31("refuse_b1", opener_fn=_op_refuse_b1)
        h80_r1 = rec_r1["historical_80_fetch_receipt"]
        conn_refused_b1_ok = (
            rc_r1 == 0 and term_r1["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and c1_cnt["total"] == 6 and c1_cnt["after"] == 0
            and rec_r1["proxy_hard_stopped"] is True
            and h80_r1["status"] == "FAILED" and h80_r1["n_fetched"] == 40 and h80_r1["n_batches_succeeded"] == 1
            and h80_r1["n_http_attempts"] == 2 and h80_r1["requests_used"] == 2 and h80_r1["n_batches_aborted_pre_send"] == 0
            and rec_r1["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        # (3) Ambiguous non-HTTP URLError("unexpected EOF") -> post-error proxy_check_fn catches dead Clash -> 0 subsequent calls!
        amb_cnt = {"total": 0, "after": 0, "dead": False, "px": 0}
        def _px_amb(probe_tcp: bool = True) -> Dict[str, str]:
            amb_cnt["px"] += 1
            if amb_cnt["dead"]:
                raise cen.Gate0ATransportError("ERR_CLASH_PROXY_UNREACHABLE")
            return {"ok": "1"}
        def _op_amb(req: Any, timeout: float = 30.0) -> _R31:
            amb_cnt["total"] += 1
            if amb_cnt["dead"]:
                amb_cnt["after"] += 1
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R31(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R31(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R31(json.dumps({"total_count": 1, "result_set": [{"identifier": "8AM1"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8AM1"]: return _R31(json.dumps({"data": {"entries": [_e31("8AM1")]}}).encode())
                amb_cnt["dead"] = True
                raise _ue31.URLError("unexpected EOF from proxy")
            raise AssertionError(f"Should not reach {u} after ambiguous error + proxy dead!")
        rc_am, term_am, rec_am = _run31("amb_dead", opener_fn=_op_amb, proxy_fn=_px_amb)
        ambig_proxy_recheck_ok = (
            rc_am == 0 and term_am["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and amb_cnt["total"] == 5 and amb_cnt["after"] == 0 and amb_cnt["px"] == 2
            and rec_am["proxy_hard_stopped"] is True
            and rec_am["source_fetch_receipts"]["EuropePMC"]["status"] == "NOT_QUERIED"
        )

        # (4) Remote HTTP 404 while Clash proxy is alive -> proxy_hard_stopped=False, EuropePMC STILL queried (distinguished from proxy death!)
        rem_cnt = {"epmc_called": 0}
        def _op_http404(req: Any, timeout: float = 30.0) -> _R31:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R31(b"[]")
            if u == cen.BMRB_PDB_MAP_URL: return _R31(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R31(json.dumps({"total_count": 1, "result_set": [{"identifier": "8HT4"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode())["variables"]["ids"]
                if ids_q == ["8HT4"]: return _R31(json.dumps({"data": {"entries": [_e31("8HT4")]}}).encode())
                raise _ue31.HTTPError(u, 404, "Not Found", {}, _io31.BytesIO(b"not found"))
            rem_cnt["epmc_called"] += 1
            return _R31(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
        rc_h4, term_h4, rec_h4 = _run31("http404", opener_fn=_op_http404)
        remote_http_distinguished_ok = (
            rc_h4 == 0 and term_h4["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_h4["proxy_hard_stopped"] is False
            and rec_h4["historical_80_fetch_receipt"]["status"] == "FAILED"
            and rem_cnt["epmc_called"] == 1
            and rec_h4["source_fetch_receipts"]["EuropePMC"]["status"] == "COMPLETE_ZERO"
        )

        # (5) Genuine (A-p, B-q) vs (A-q, B-p) pair digest inequality & missing entry_abstract_pairs_sha256 rejected (`#2 §247 #3`)
        sha_ab_pq = cen.sha256_canonical(sorted([["8AA1", "P1"], ["8BB1", "Q1"]]))
        sha_ab_qp = cen.sha256_canonical(sorted([["8AA1", "Q1"], ["8BB1", "P1"]]))
        ld_mp = u31_tmp / "ld_mp"; ld_mp.mkdir()
        lc_mp = verify_live_preconditions_and_acquire_lock(lock_dir=ld_mp, out_path=ld_mp / "o.json", annex_path=fb31["annex"], manifest_path=u31_tmp / "man_http404.json", ctrl_env=ctrl_env, expected_bound_paths=fb31, require_root_0444_check=False)
        mp_rec = json.loads((u31_tmp / "ld_http404" / "out.json").read_text(encoding="utf-8"))
        mp_rec["deterministic_payload"]["source_fetch_receipts"]["EuropePMC"].pop("entry_abstract_pairs_sha256", None)
        mp_rec["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(mp_rec["deterministic_payload"])).hexdigest()
        rc_mp = _execute_live_with_terminal_ledger(out_path=ld_mp / "o.json", ctrl_env=ctrl_env, lc_state=lc_mp, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, mp_rec) and 0))
        term_mp = json.loads(lc_mp["terminal_state_path"].read_text(encoding="utf-8"))
        epmc_required_pair_digest_ok = (sha_ab_pq != sha_ab_qp and rc_mp == 2 and term_mp["state"] == "FAILED_HALTED")

        u31_ok = (
            startup_proxy_dead_ok and conn_refused_b0_ok and conn_refused_b1_ok
            and ambig_proxy_recheck_ok and remote_http_distinguished_ok and epmc_required_pair_digest_ok
        )
        tests["u31_v1_3_codex1_409_local_proxy_conn_refused_and_ambiguity_closures"] = {
            "startup_proxy_dead_ok": startup_proxy_dead_ok,
            "conn_refused_b0_ok": conn_refused_b0_ok,
            "conn_refused_b1_ok": conn_refused_b1_ok,
            "ambig_proxy_recheck_ok": ambig_proxy_recheck_ok,
            "remote_http_distinguished_ok": remote_http_distinguished_ok,
            "epmc_required_pair_digest_ok": epmc_required_pair_digest_ok,
            "pass": u31_ok,
        }
    finally:
        shutil.rmtree(u31_tmp, ignore_errors=True)

    # u32: V1.4 live-verified two-phase SASBDB (RNA codes + RCSB-related union -> DRF v1 nested & flat summary parsers,
    #      mid-loop failure degradation, 0-in-frame skip, scope verifier enforcement), BMRB multi-format strict parser,
    #      & Card-#5-proven two-node RCSB_SEARCH half-open UTC date filter!
    u32_tmp = Path(tempfile.mkdtemp(prefix="c8_g0a_u32_"))
    try:
        # (a) SASBDB code-list parser: accepts list[str] & list[{"code":...}], rejects bad/dup/non-list
        c_str, m_str = cen.parse_sasbdb_code_list(["SASDA52", "SASDB11"])
        c_dic, m_dic = cen.parse_sasbdb_code_list([{"code": "sasda52"}, {"code": "SASDB11"}])
        c_dup_rej = _t_err(lambda: cen.parse_sasbdb_code_list(["SASDA52", "SASDA52"]), "ERR_SASBDB_DUPLICATE_CODE_IN_LIST")
        c_bad_rej = _t_err(lambda: cen.parse_sasbdb_code_list(["BAD1"]), "ERR_SASBDB_INVALID_CODE_FORMAT")
        code_list_ok = (c_str == ["SASDA52", "SASDB11"] == c_dic and m_str["observed_row_format"] == "list_of_str" and m_dic["observed_row_format"] == "list_of_dict_code" and c_dup_rej and c_bad_rej)

        # (b) SASBDB single-summary parser: DRF v1 nested schema + code mismatch rejection + unrecognized schema fail-closed
        drf_rec, drf_mode, drf_keys = cen.parse_sasbdb_single_summary(
            {
                "code": "SASDRF1",
                "experiment": {"radiation": "X-ray", "s_min": 0.012, "s_max": 0.45},
                "molecules": [{"name": "RBP", "uniprot": {"accession": "P12345"}}],
                "models": [{"code": "M1", "pdb": "8DRF"}],
                "publications": [{"doi": "https://doi.org/10.1000/drf1", "pubmed_id": 40001234}],
            },
            expected_code="SASDRF1",
        )
        mism_code_rej = _t_err(lambda: cen.parse_sasbdb_single_summary({"code": "SASDOTH", "experiment": {}}, expected_code="SASDRF1"), "ERR_SASBDB_SUMMARY_CODE_MISMATCH")
        unrec_schema_rej = _t_err(lambda: cen.parse_sasbdb_single_summary({"code": "SASDRF1", "foo": "bar"}, expected_code="SASDRF1"), "ERR_SASBDB_SUMMARY_NO_JOIN_SECTIONS")
        drf_parse_ok = (
            drf_mode == "drf_nested_v1"
            and drf_rec["pdb_ids"] == ["8DRF"]
            and drf_rec["uniprot_ids"] == ["P12345"]
            and drf_rec["dois"] == ["10.1000/drf1"]
            and drf_rec["pmids"] == ["40001234"]
            and drf_rec["experiment_type"] == "X-ray"
            and drf_rec["has_q_range_metadata"] is True
            and mism_code_rej and unrec_schema_rej
        )

        # (c) BMRB multi-format strict parser: int bmrb_ids, scalar bmrb_id, inverted bmrb_id+pdb_ids, bool rejected
        bm_int, bu_int = cen.fetch_bmrb_pdb_mapping_with_counts(lambda u, p: [{"pdb_id": "1BIV", "bmrb_ids": [4020, "4021"]}, {"pdb_id": "1AAA", "bmrb_ids": []}])
        bm_sc, bu_sc = cen.fetch_bmrb_pdb_mapping_with_counts(lambda u, p: [{"pdb_id": "1BIV", "bmrb_id": 4020}])
        bm_inv, bu_inv = cen.fetch_bmrb_pdb_mapping_with_counts(lambda u, p: [{"bmrb_id": 4020, "pdb_ids": ["1BIV", "2BIV"]}])
        bm_bool_rej = _t_err(lambda: cen.fetch_bmrb_pdb_mapping_with_counts(lambda u, p: [{"pdb_id": "1BIV", "bmrb_ids": [True]}]), "ERR_BAD_BMRB_ID_SCALAR")
        bmrb_multi_ok = (
            bm_int == {"1BIV": ["4020", "4021"]} and bu_int["n_raw_rows"] == 2 and bu_int["n_unique_row_pdb_ids"] == 2 and bu_int["n_unique_mapped_pdb_ids"] == 1 and bu_int["n_unique_pdb_bmrb_pairs"] == 2
            and bm_sc == {"1BIV": ["4020"]} and bu_sc["n_unique_pdb_bmrb_pairs"] == 1
            and bm_inv == {"1BIV": ["4020"], "2BIV": ["4020"]} and bu_inv["n_unique_pdb_bmrb_pairs"] == 2
            and bm_bool_rej
        )

        # (d) RCSB_SEARCH two-node Card-#5-proven half-open UTC date filter check
        captured_search_payloads: List[Dict[str, Any]] = []
        def _cap_srch(u: str, p: Any = None) -> Any:
            captured_search_payloads.append(p)
            return {"total_count": 0, "result_set": []}
        cen.fetch_rcsb_post_cutoff_rnp_ids(_cap_srch, snapshot_date_iso="2027-01-01", authorized_capture_date_iso="2027-01-01")
        s_nodes = captured_search_payloads[0]["query"]["nodes"]
        rcsb_two_node_ok = (
            len(s_nodes) == 4
            and s_nodes[0]["parameters"] == {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2025-07-01T00:00:00Z"}
            and s_nodes[1]["parameters"] == {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": "2027-01-02T00:00:00Z"}
        )

        # (e) Full worker + verifier tests: (1) RNA + RCSB-related union DRF nested match; (2) mid-loop SASBDB Phase-2 failure; (3) verifier rejects forged summary count
        class _R32:
            def __init__(self, body: bytes, status: int = 200) -> None:
                self._buf = io.BytesIO(body); self.status = status; self.headers = {"Content-Type": "application/json"}
            def read(self, n: int = -1) -> bytes: return self._buf.read(n)
            def __enter__(self) -> "_R32": return self
            def __exit__(self, *a: Any) -> None: pass

        fb32: Dict[str, Path] = {}
        for k in REQUIRED_BOUND_FILE_KEYS:
            fp = u32_tmp / f"{k}.txt"; fp.write_text(f"U32_{k}\n", encoding="utf-8"); fb32[k] = fp
        fshas32 = {k: _stdlib_sha256_file(p) for k, p in fb32.items()}
        la32_p = u32_tmp / "la32.json"; la32_p.write_bytes(_stdlib_canonical_bytes(la_v10_ok))
        h80_32_p = u32_tmp / "h80_32.json"; h80_32_p.write_bytes(_stdlib_canonical_bytes(h80_v10_ok))

        def _e32(eid: str, rel_sas: Optional[str] = None) -> Dict[str, Any]:
            rdbs = ([{"db_name": "SASBDB", "db_id": rel_sas, "content_type": "unspecified"}] if rel_sas else [])
            return {
                "rcsb_id": eid, "rcsb_accession_info": {"initial_release_date": "2025-11-01T00:00:00Z"},
                "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_entry_info": {"polymer_entity_count": 2, "structure_determination_methodology": "experimental", "experimental_method": "X-ray"},
                "rcsb_primary_citation": {"pdbx_database_id_DOI": f"10.1000/{eid.lower()}", "pdbx_database_id_PubMed": 88801, "title": eid},
                "pdbx_database_related": rdbs, "pdbx_database_PDB_obs_spr": [],
                "assemblies": [{"rcsb_assembly_container_identifiers": {"assembly_id": "1"}, "rcsb_assembly_info": {"polymer_entity_instance_count": 2},
                                "pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                                "polymer_entity_instances": [{"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "1", "asym_id": "A", "auth_asym_id": "A"}},
                                                             {"rcsb_polymer_entity_instance_container_identifiers": {"entity_id": "2", "asym_id": "B", "auth_asym_id": "B"}}],
                                "nonpolymer_entity_instances": [], "branched_entity_instances": []}],
                "polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"], "uniprot_ids": ["P99999"]}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code": "GGGGGGGGGGGGGG", "pdbx_seq_one_letter_code_can": "GGGGGGGGGGGGGG"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []},
                                     {"rcsb_polymer_entity_container_identifiers": {"entity_id": "2", "asym_ids": ["B"], "uniprot_ids": []}, "entity_poly": {"type": "polyribonucleotide", "pdbx_seq_one_letter_code": "ACGUACGUACGU", "pdbx_seq_one_letter_code_can": "ACGUACGUACGU"}, "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606}], "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}],
            }
        def _h32(ids_req: List[str]) -> Dict[str, Any]:
            return {"data": {"entries": [{"rcsb_id": hid, "pdbx_database_PDB_obs_spr": [], "polymer_entities": [
                {"rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "uniprot_ids": []}, "entity_poly": {"type": "polypeptide(L)", "pdbx_seq_one_letter_code_can": h80_seqs_u28[f"{hid}_1"]}, "rcsb_cluster_membership": [], "rcsb_polymer_entity_annotation": []}
            ]} for hid in ids_req]}}
        def _run32(tag: str, *, opener_fn: Any, max_total_requests: int = 100) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            ld = u32_tmp / f"ld_{tag}"; ld.mkdir()
            op = ld / "out.json"
            man = {
                "schema": LIVE_MANIFEST_SCHEMA, "run_id": f"u32_{tag}", "approval_ref": "U32",
                "snapshot_date_iso": "2027-01-01", "authorized_capture_date_iso": "2027-01-01",
                "dedicated_lock_dir": str(ld), "dedicated_out_json": str(op),
                "budgets": {"max_total_requests": max_total_requests, "max_wall_s": 60, "max_historical80_requests": 10, "max_mmseqs_wall_s": 30, "max_cmscan_wall_s": 30},
                "local_assets_manifest_path": str(la32_p), "local_assets_manifest_sha256": _stdlib_sha256_file(la32_p),
                "historical_80_manifest_path": str(h80_32_p), "historical_80_manifest_sha256": _stdlib_sha256_file(h80_32_p),
                "files_sha256": fshas32,
            }
            mp = u32_tmp / f"man_{tag}.json"; mp.write_bytes(_stdlib_canonical_bytes(man))
            lc = verify_live_preconditions_and_acquire_lock(lock_dir=ld, out_path=op, annex_path=fb32["annex"], manifest_path=mp, ctrl_env=ctrl_env, expected_bound_paths=fb32, require_root_0444_check=False)
            rc = _execute_live_with_terminal_ledger(
                out_path=op, ctrl_env=ctrl_env, lc_state=lc,
                run_fn=lambda out_path, lc_state: execute_live_worker_pipeline(
                    manifest_obj=man, manifest_sha256=_stdlib_sha256_file(mp),
                    local_assets_obj=la_v10_ok, local_assets_sha256=_stdlib_sha256_file(la32_p),
                    h80_obj=h80_v10_ok, h80_sha256=_stdlib_sha256_file(h80_32_p),
                    out_path=out_path, work_dir=u32_tmp / f"w_{tag}", ctrl_env=ctrl_env,
                    verify_disk_assets=False,
                    mmseqs_runner_override=lambda **kw: ([], [], True, {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["mmseqs_sha256"], "output_sha256": hashlib.sha256(b"MM32").hexdigest()}),
                    cmscan_runner_override=lambda **kw: ({k: [] for k in kw["in_frame_rnas"]}, {k: "RFAM_NO_HIT" for k in kw["in_frame_rnas"]}, [], {"status": "COMPLETED", "returncode": 0, "asset_sha256": kw["cmscan_sha256"], "output_sha256": hashlib.sha256(b"CM32").hexdigest()}),
                    nodes_lines_override=["1\t|\t1\t|\tno rank\t|", "9606\t|\t1\t|\tspecies\t|"],
                    ccd_counts_override={},
                    proxy_check_fn=lambda probe_tcp=True: {"http_proxy": "http://127.0.0.1:7890"},
                    opener_open_fn=opener_fn,
                    sleep_fn=lambda s: None,
                    clock_fn=lambda: 0.0,
                ),
            )
            term = json.loads(lc["terminal_state_path"].read_text(encoding="utf-8"))
            rec = json.loads(op.read_text(encoding="utf-8"))["deterministic_payload"] if op.is_file() else {}
            return rc, term, rec

        def _op_union_ok(req: Any, timeout: float = 30.0) -> _R32:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R32(json.dumps([{"code": "SASDRNA1"}]).encode())
            if u == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDRNA1.json/":
                return _R32(json.dumps({"code": "SASDRNA1", "experiment": {"radiation": "X-ray", "s_min": 0.01, "s_max": 0.4}, "molecules": [{"uniprot": "P99999"}], "publications": []}).encode())
            if u == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDREL2.json/":
                return _R32(json.dumps({"code": "SASDREL2", "experiment": {"radiation": "Neutron"}, "models": [{"pdb": "8U32"}], "publications": []}).encode())
            if u == cen.BMRB_PDB_MAP_URL: return _R32(json.dumps([{"pdb_id": "8U32", "bmrb_ids": [55001]}]).encode())
            if u == cen.RCSB_SEARCH_URL: return _R32(json.dumps({"total_count": 1, "result_set": [{"identifier": "8U32"}]}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                return _R32(json.dumps({"data": {"entries": [_e32("8U32", rel_sas="SASDREL2")]}} if ids_q == ["8U32"] else _h32(ids_q)).encode())
            return _R32(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
        rc_uok, term_uok, rec_uok = _run32("union_ok", opener_fn=_op_union_ok)
        sas_r_uok = rec_uok["source_fetch_receipts"]["SASBDB"]
        in_uok = rec_uok["census_payload"]["cartesian_registry"]["in_frame_records"][0]
        union_drf_ok = (
            rc_uok == 0 and term_uok["state"] == "COMPLETED_ONCE_VERIFIED"
            and sas_r_uok["status"] == "COMPLETE_HITS"
            and sas_r_uok["sasbdb_retrieval_scope"] == SASBDB_REQUIRED_SCOPE
            and sas_r_uok["sasbdb_phase2_summaries_status"] == "COMPLETE_ALL_SUMMARIES"
            and sas_r_uok["n_rna_codes"] == 1 and sas_r_uok["n_rcsb_related_sas_codes"] == 1
            and sas_r_uok["n_summaries_planned"] == 2 and sas_r_uok["n_summaries_fetched"] == 2
            and sas_r_uok["parser_schema_modes_seen"] == ["drf_nested_v1"]
            and in_uok["scattering_status"] == "E2_scat_unresolved"
            and in_uok["localization_status"] == "E1_unresolved"
        )

        # Zero-in-frame clean path: RNA codes fetched (1 code), 0 window entries -> SKIPPED_ZERO_IN_FRAME (0 summary calls!)
        sum_calls_on_zero: List[str] = []
        def _op_zero_inframe(req: Any, timeout: float = 30.0) -> _R32:
            u = req.full_url
            if u == cen.SASBDB_RNA_CODES_URL: return _R32(json.dumps(["SASDRNA1"]).encode())
            if u.startswith(cen.SASBDB_SUMMARY_URL_PREFIX):
                sum_calls_on_zero.append(u)
                raise AssertionError("Summary MUST NOT be fetched when n_in_frame == 0!")
            if u == cen.BMRB_PDB_MAP_URL: return _R32(b"[]")
            if u == cen.RCSB_SEARCH_URL: return _R32(json.dumps({"total_count": 0, "result_set": []}).encode())
            if u == cen.RCSB_GRAPHQL_URL:
                ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                return _R32(json.dumps(_h32(ids_q)).encode())
            raise AssertionError(u)
        rc_z0, term_z0, rec_z0 = _run32("zero_inframe", opener_fn=_op_zero_inframe)
        zero_inframe_sas_ok = (
            rc_z0 == 0 and term_z0["state"] == "COMPLETED_ONCE_VERIFIED"
            and len(sum_calls_on_zero) == 0
            and rec_z0["source_fetch_receipts"]["SASBDB"]["status"] == "COMPLETE_HITS"
            and rec_z0["source_fetch_receipts"]["SASBDB"]["sasbdb_phase2_summaries_status"] == "SKIPPED_ZERO_IN_FRAME"
            and rec_z0["source_fetch_receipts"]["SASBDB"]["n_summaries_fetched"] == 0
        )

        # Mid-loop Phase-2 SASBDB failure (sorted order: SASDREL2 succeeds [1/2], SASDRNA1 returns HTTP 404) -> FAILED + scattering_incomplete_sources includes SASBDB!
        def _op_p2_fail(req: Any, timeout: float = 30.0) -> _R32:
            u = req.full_url
            if u == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDRNA1.json/":
                raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            return _op_union_ok(req, timeout)
        rc_p2f, term_p2f, rec_p2f = _run32("p2_fail", opener_fn=_op_p2_fail)
        in_p2f = rec_p2f["census_payload"]["cartesian_registry"]["in_frame_records"][0]
        p2_fail_ok = (
            rc_p2f == 0 and term_p2f["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_p2f["source_fetch_receipts"]["SASBDB"]["status"] == "FAILED"
            and rec_p2f["source_fetch_receipts"]["SASBDB"]["n_summaries_planned"] == 2
            and rec_p2f["source_fetch_receipts"]["SASBDB"]["n_summaries_fetched"] == 1
            and rec_p2f["source_fetch_receipts"]["SASBDB"]["failed_code"] == "SASDRNA1"
            and any(it.get("source_db") == "SASBDB" and it.get("record_id") == "RETRIEVAL_INCOMPLETE_SCATTERING" for it in in_p2f["scattering_adjudication"]["resolved_evidence_items"])
        )

        # Verifier rejects forged n_summaries_fetched != n_summaries_planned on COMPLETE SASBDB!
        ld_fg = u32_tmp / "ld_fg"; ld_fg.mkdir()
        man_fg = json.loads((u32_tmp / "man_union_ok.json").read_text(encoding="utf-8"))
        man_fg["run_id"] = "u32_forged_sas"
        man_fg["dedicated_lock_dir"] = str(ld_fg)
        man_fg["dedicated_out_json"] = str(ld_fg / "o.json")
        mp_fg = u32_tmp / "man_fg.json"; mp_fg.write_bytes(_stdlib_canonical_bytes(man_fg))
        lc_fg = verify_live_preconditions_and_acquire_lock(lock_dir=ld_fg, out_path=ld_fg / "o.json", annex_path=fb32["annex"], manifest_path=mp_fg, ctrl_env=ctrl_env, expected_bound_paths=fb32, require_root_0444_check=False)
        fg_rec = json.loads((u32_tmp / "ld_union_ok" / "out.json").read_text(encoding="utf-8"))
        fg_rec["deterministic_payload"]["run_id"] = "u32_forged_sas"
        fg_rec["deterministic_payload"]["manifest_sha256"] = _stdlib_sha256_file(mp_fg)
        fg_rec["deterministic_payload"]["source_fetch_receipts"]["SASBDB"]["n_summaries_fetched"] = 1
        fg_rec["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(fg_rec["deterministic_payload"])).hexdigest()
        rc_fg = _execute_live_with_terminal_ledger(out_path=ld_fg / "o.json", ctrl_env=ctrl_env, lc_state=lc_fg, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, fg_rec) and 0))
        term_fg = json.loads(lc_fg["terminal_state_path"].read_text(encoding="utf-8"))
        forged_sas_rej_ok = (rc_fg == 2 and term_fg["state"] == "FAILED_HALTED")

        u32_ok = bool(code_list_ok and drf_parse_ok and bmrb_multi_ok and rcsb_two_node_ok and union_drf_ok and zero_inframe_sas_ok and p2_fail_ok and forged_sas_rej_ok)
        tests["u32_v1_4_live_verified_sasbdb_two_phase_bmrb_multiformat_and_rcsb_two_node"] = {
            "code_list_ok": code_list_ok, "drf_parse_ok": drf_parse_ok, "bmrb_multi_ok": bmrb_multi_ok,
            "rcsb_two_node_ok": rcsb_two_node_ok, "union_drf_ok": union_drf_ok, "zero_inframe_sas_ok": zero_inframe_sas_ok,
            "p2_fail_ok": p2_fail_ok, "forged_sas_rej_ok": forged_sas_rej_ok, "pass": u32_ok,
        }

        # u33: Closes 100% of Codex #1 §425.2 (#1-#3) & Codex #2 §255 (II #2-#3 & III) end-to-end through worker + verifier!
        # (1) End-to-end BMRB inverted 1-row 2-PDB (raw_pdb_occ=2, unique=2, raw_rows=1 -> PASS!) & inverted empty list (raw=0, unique=0, COMPLETE_ZERO, raw_rows=1 -> PASS!)
        def _op_bmrb_custom(bmrb_payload: Any, *, sas_codes: Any = None, sas_sum_map: Optional[Dict[str, Any]] = None, rel_sas_list: Optional[List[str]] = None) -> Any:
            s_codes = [] if sas_codes is None else sas_codes
            s_map = {} if sas_sum_map is None else sas_sum_map
            def _op(req: Any, timeout: float = 30.0) -> _R32:
                u = req.full_url
                if u == cen.SASBDB_RNA_CODES_URL:
                    return _R32(json.dumps(s_codes).encode())
                if u.startswith(cen.SASBDB_SUMMARY_URL_PREFIX):
                    code_k = u[len(cen.SASBDB_SUMMARY_URL_PREFIX):].replace(".json/", "")
                    val = s_map.get(code_k)
                    if isinstance(val, Exception):
                        raise val
                    return _R32(json.dumps(val).encode())
                if u == cen.BMRB_PDB_MAP_URL:
                    return _R32(json.dumps(bmrb_payload).encode())
                if u == cen.RCSB_SEARCH_URL:
                    return _R32(json.dumps({"total_count": 1, "result_set": [{"identifier": "8U33"}]}).encode())
                if u == cen.RCSB_GRAPHQL_URL:
                    ids_q = json.loads(req.data.decode("utf-8"))["variables"]["ids"]
                    if ids_q == ["8U33"]:
                        ent = _e32("8U33")
                        if rel_sas_list:
                            ent["pdbx_database_related"] = [{"db_name": "SASBDB", "db_id": rc, "content_type": "unspecified"} for rc in rel_sas_list]
                        return _R32(json.dumps({"data": {"entries": [ent]}}).encode())
                    return _R32(json.dumps(_h32(ids_q)).encode())
                return _R32(json.dumps({"hitCount": 0, "resultList": {"result": []}}).encode())
            return _op

        rc_bi2, term_bi2, rec_bi2 = _run32("u33_bmrb_inv2", opener_fn=_op_bmrb_custom([{"bmrb_id": 4020, "pdb_ids": ["1BIV", "2BIV"]}]))
        rc_bie, term_bie, rec_bie = _run32("u33_bmrb_inv_empty", opener_fn=_op_bmrb_custom([{"bmrb_id": 4020, "pdb_ids": []}]))
        rc_bmix, term_bmix, rec_bmix = _run32("u33_bmrb_mix", opener_fn=_op_bmrb_custom([{"pdb_id": "8U33", "bmrb_id": "4020", "bmrb_ids": []}]))
        rc_bblk, term_bblk, rec_bblk = _run32("u33_bmrb_blank", opener_fn=_op_bmrb_custom([{"bmrb_id": 4020, "pdb_ids": ["1BIV", "   "]}]))
        bmrb_e2e_ok = (
            rc_bi2 == 0 and term_bi2["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_bi2["source_fetch_receipts"]["BMRB"]["status"] == "COMPLETE_HITS"
            and rec_bi2["source_fetch_receipts"]["BMRB"]["raw_count"] == 2
            and rec_bi2["source_fetch_receipts"]["BMRB"]["unique_count"] == 2
            and rec_bi2["source_fetch_receipts"]["BMRB"]["unit_counts"]["n_raw_rows"] == 1
            and rc_bie == 0 and term_bie["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_bie["source_fetch_receipts"]["BMRB"]["status"] == "COMPLETE_ZERO"
            and rec_bie["source_fetch_receipts"]["BMRB"]["raw_count"] == 0
            and rec_bie["source_fetch_receipts"]["BMRB"]["unique_count"] == 0
            and rec_bie["source_fetch_receipts"]["BMRB"]["unit_counts"]["n_raw_rows"] == 1
            and rec_bie["source_fetch_receipts"]["BMRB"]["unit_counts"]["n_inverted_empty_pdb_rows"] == 1
            and rc_bmix == 0 and term_bmix["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_bmix["source_fetch_receipts"]["BMRB"]["status"] == "FAILED"
            and rec_bmix["source_fetch_receipts"]["RCSB_SEARCH"]["status"] == "NOT_QUERIED"
            and rc_bblk == 0 and term_bblk["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_bblk["source_fetch_receipts"]["BMRB"]["status"] == "FAILED"
            and rec_bblk["source_fetch_receipts"]["RCSB_SEARCH"]["status"] == "NOT_QUERIED"
        )

        # (2) All 13 malicious/malformed/incomplete-axis SASBDB summary payloads FAIL CLOSED end-to-end (NEVER E2_scat_absent / COMPLETED_PROVEN_SCIENTIFIC_STOP!)
        deep_node: Dict[str, Any] = {"pdb": "8U33"}
        for _ in range(12):
            deep_node = {"nest": deep_node}
        bad_sas_payloads = [
            ("exp_null", {"code": "SASDBAD1", "experiment": None}),
            ("corrupt_types", {"code": "SASDBAD1", "models": False, "molecules": 100, "experiment": "bad", "publications": 17}),
            ("err_env", {"code": "SASDBAD1", "error": "boom", "experiment": {}}),
            ("part_flat_mt", {"code": "SASDBAD1", "pdb_ids": [], "molecular_type": "rna"}),
            ("exp_null_pdb_false", {"code": "SASDBAD1", "experiment": None, "pdb_ids": False}),
            ("only_mt", {"code": "SASDBAD1", "molecular_type": "rna"}),
            ("bad_uniprot_int", {"code": "SASDBAD1", "molecules": [{"uniprot": 12345}], "publications": []}),
            ("deep_nest", {"code": "SASDBAD1", "models": [deep_node], "publications": []}),
            ("only_mol_no_pub", {"code": "SASDBAD1", "molecules": []}),
            ("only_pub_no_mol", {"code": "SASDBAD1", "publications": []}),
            ("null_mol_with_pub", {"code": "SASDBAD1", "molecules": None, "models": [], "publications": []}),
            ("mixed_flat_drf", {"code": "SASDBAD1", "molecules": [], "publications": [], "pdb_ids": []}),
            ("unrec_pdb_dict", {"code": "SASDBAD1", "molecules": [{"pdb": {"mystery": "8U33"}}], "publications": []}),
        ]
        bad_sas_all_rejected = True
        for btag, bobj in bad_sas_payloads:
            rc_bs, term_bs, rec_bs = _run32(
                f"u33_bad_{btag}",
                opener_fn=_op_bmrb_custom([], sas_codes=["SASDBAD1"], sas_sum_map={"SASDBAD1": bobj}),
            )
            in_bs = rec_bs["census_payload"]["cartesian_registry"]["in_frame_records"][0]
            if not (
                rc_bs == 0
                and term_bs["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
                and rec_bs["source_fetch_receipts"]["SASBDB"]["status"] == "FAILED"
                and rec_bs["source_fetch_receipts"]["SASBDB"]["sasbdb_phase2_summaries_status"] == "FAILED_AFTER_SEND_ZERO_PARSED"
                and rec_bs["source_fetch_receipts"]["SASBDB"]["n_summaries_attempted_codes"] == 1
                and rec_bs["source_fetch_receipts"]["SASBDB"]["n_summaries_http_status_responses"] == 1
                and rec_bs["source_fetch_receipts"]["SASBDB"]["n_summaries_bodies_read"] == 1
                and rec_bs["source_fetch_receipts"]["SASBDB"]["n_summaries_parsed_ok"] == 0
                and rec_bs["source_fetch_receipts"]["SASBDB"]["failed_code"] == "SASDBAD1"
                and "code" in rec_bs["source_fetch_receipts"]["SASBDB"]["failed_code_top_keys"]
                and in_bs["scattering_status"] != "E2_scat_absent"
            ):
                bad_sas_all_rejected = False

        # Valid explicit-empty DRF summary passes cleanly!
        rc_ve, term_ve, rec_ve = _run32(
            "u33_valid_empty_drf",
            opener_fn=_op_bmrb_custom([], sas_codes=["SASDVAC1"], sas_sum_map={"SASDVAC1": {"code": "SASDVAC1", "experiment": {"radiation": "X-ray"}, "molecules": [], "models": [], "publications": []}}),
        )
        valid_empty_drf_ok = (rc_ve == 0 and term_ve["state"] == "COMPLETED_ONCE_VERIFIED" and rec_ve["source_fetch_receipts"]["SASBDB"]["status"] == "COMPLETE_HITS")

        # (3) Partial Phase-2 failure on overlapping union A={SASDA1, SASDB2}, B={SASDB2, SASDC3} (raw=4, union=3):
        #     code 1 succeeds, code 2 returns 404 -> fixed denominator raw=4/unique=3 AND observed schema preserved!
        rc_pf3, term_pf3, rec_pf3 = _run32(
            "u33_part3",
            opener_fn=_op_bmrb_custom(
                [],
                sas_codes=["SASDA1", "SASDB2"],
                rel_sas_list=["SASDB2", "SASDC3"],
                sas_sum_map={
                    "SASDA1": {"code": "SASDA1", "experiment": {"radiation": "X-ray"}, "molecules": [], "publications": []},
                    "SASDB2": urllib.error.HTTPError(f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDB2.json/", 404, "Not Found", {}, None),
                    "SASDC3": {"code": "SASDC3", "experiment": {"radiation": "Neutron"}, "models": [], "publications": []},
                },
            ),
        )
        sr_pf3 = rec_pf3["source_fetch_receipts"]["SASBDB"]
        partial_fixed_denom_ok = (
            rc_pf3 == 0 and term_pf3["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and sr_pf3["status"] == "FAILED"
            and sr_pf3["sasbdb_phase2_summaries_status"] == "FAILED_PARTIAL"
            and sr_pf3["raw_count"] == 4 and sr_pf3["unique_count"] == 3
            and sr_pf3["n_rna_codes"] == 2 and sr_pf3["n_rcsb_related_sas_codes"] == 2 and sr_pf3["n_union_codes"] == 3
            and sr_pf3["n_summaries_planned"] == 3 and sr_pf3["n_summaries_attempted_codes"] == 2
            and sr_pf3["n_summaries_parsed_ok"] == 1 and sr_pf3["failed_code"] == "SASDB2"
            and sr_pf3["parser_schema_modes_seen"] == ["drf_nested_v1"]
            and "molecules" in sr_pf3["observed_summary_top_keys_union"]
        )

        # (4) Send-then-ConnectionRefused on summary #1 -> FAILED_AFTER_SEND_ZERO_PARSED (NOT ABORTED_PRE_SEND!)
        rc_rf1, term_rf1, rec_rf1 = _run32(
            "u33_ref1",
            opener_fn=_op_bmrb_custom([], sas_codes=["SASDRF1"], sas_sum_map={"SASDRF1": urllib.error.URLError(ConnectionRefusedError(111, "refused"))}),
        )
        sr_rf1 = rec_rf1["source_fetch_receipts"]["SASBDB"]
        send_then_refused_ok = (
            rc_rf1 == 0 and term_rf1["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and sr_rf1["sasbdb_phase2_summaries_status"] == "FAILED_AFTER_SEND_ZERO_PARSED"
            and sr_rf1["n_summaries_attempted_codes"] == 1 and sr_rf1["n_summaries_parsed_ok"] == 0
        )

        # (5) Verifier rejects ALL 4 Codex #1 §425.2 #3 tampering cases on COMPLETE SASBDB receipt!
        def _tamper_u33(tag_t: str, mut_fn: Any) -> bool:
            ld_t = u32_tmp / f"ld_t_{tag_t}"; ld_t.mkdir()
            man_t = json.loads((u32_tmp / "man_u33_valid_empty_drf.json").read_text(encoding="utf-8"))
            man_t["run_id"] = f"u33_t_{tag_t}"
            man_t["dedicated_lock_dir"] = str(ld_t)
            man_t["dedicated_out_json"] = str(ld_t / "o.json")
            mp_t = u32_tmp / f"man_t_{tag_t}.json"; mp_t.write_bytes(_stdlib_canonical_bytes(man_t))
            lc_t = verify_live_preconditions_and_acquire_lock(lock_dir=ld_t, out_path=ld_t / "o.json", annex_path=fb32["annex"], manifest_path=mp_t, ctrl_env=ctrl_env, expected_bound_paths=fb32, require_root_0444_check=False)
            rec_t = json.loads((u32_tmp / "ld_u33_valid_empty_drf" / "out.json").read_text(encoding="utf-8"))
            rec_t["deterministic_payload"]["run_id"] = f"u33_t_{tag_t}"
            rec_t["deterministic_payload"]["manifest_sha256"] = _stdlib_sha256_file(mp_t)
            mut_fn(rec_t["deterministic_payload"]["source_fetch_receipts"]["SASBDB"])
            rec_t["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(rec_t["deterministic_payload"])).hexdigest()
            rc_t = _execute_live_with_terminal_ledger(out_path=ld_t / "o.json", ctrl_env=ctrl_env, lc_state=lc_t, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, rec_t) and 0))
            term_t = json.loads(lc_t["terminal_state_path"].read_text(encoding="utf-8"))
            return rc_t == 2 and term_t["state"] == "FAILED_HALTED"

        tamper_4_rej_ok = (
            _tamper_u33("both_zero", lambda s: s.update({"n_summaries_planned": 0, "n_summaries_attempted_codes": 0, "n_summaries_parsed_ok": 0, "n_summaries_fetched": 0}))
            and _tamper_u33("zero_st", lambda s: s.update({"sasbdb_phase2_summaries_status": "COMPLETE_ZERO_CODES"}))
            and _tamper_u33("rna_gt_uniq", lambda s: s.update({"n_rna_codes": 2}))
            and _tamper_u33("exh_true", lambda s: s.update({"exhaustive_all_sasbdb_claimed": True}))
            and _tamper_u33("rb_empty", lambda s: s.update({"response_body_sha256_list": []}))
        )

        u33_ok = bool(bmrb_e2e_ok and bad_sas_all_rejected and valid_empty_drf_ok and partial_fixed_denom_ok and send_then_refused_ok and tamper_4_rej_ok)
        tests["u33_v1_5_codex1_425_and_codex2_255_bmrb_sameunit_sasbdb_strict_and_crosscheck"] = {
            "bmrb_e2e_ok": bmrb_e2e_ok, "bad_sas_all_rejected": bad_sas_all_rejected,
            "valid_empty_drf_ok": valid_empty_drf_ok, "partial_fixed_denom_ok": partial_fixed_denom_ok,
            "send_then_refused_ok": send_then_refused_ok, "tamper_4_rej_ok": tamper_4_rej_ok,
            "pass": u33_ok,
        }

        # u34: Closes 100% of Codex #1 §427.2 (#1-#2) & Codex #2 §257 end-to-end through worker + verifier!
        # (1) All 7 newly identified nested null/blank/singular-list/empty-join-dict bad payloads fail closed (NEVER E2_scat_absent!)
        bad_v16_payloads = [
            ("sing_lists", {"code": "SASDBAD6", "molecule": [12], "publication": [False]}),
            ("nested_null_sec", {"code": "SASDBAD6", "molecules": [{"models": None}], "publications": []}),
            ("null_blank_list", {"code": "SASDBAD6", "models": [{"pdb_ids": [None, " "]}], "publications": []}),
            ("pdbs_null_elem", {"code": "SASDBAD6", "pdbs": [None], "publications": []}),
            ("scalar_pdb_null", {"code": "SASDBAD6", "models": [{"pdb_id": None}], "publications": []}),
            ("sing_pub_int", {"code": "SASDBAD6", "models": [], "publication": [17]}),
            ("empty_pdb_dict", {"code": "SASDBAD6", "models": [{"pdb": {}}], "publications": []}),
        ]
        nested_null_sing_all_rej = True
        for btag6, bobj6 in bad_v16_payloads:
            rc_b6, term_b6, rec_b6 = _run32(
                f"u34_bad_{btag6}",
                opener_fn=_op_bmrb_custom([], sas_codes=["SASDBAD6"], sas_sum_map={"SASDBAD6": bobj6}),
            )
            in_b6 = rec_b6["census_payload"]["cartesian_registry"]["in_frame_records"][0]
            sr_b6 = rec_b6["source_fetch_receipts"]["SASBDB"]
            if not (
                rc_b6 == 0 and term_b6["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
                and sr_b6["status"] == "FAILED"
                and sr_b6["sasbdb_phase2_summaries_status"] == "FAILED_AFTER_SEND_ZERO_PARSED"
                and sr_b6["failed_code_http_attempted"] is True
                and sr_b6["n_summaries_http_status_responses"] == 1
                and sr_b6["n_summaries_bodies_read"] == 1
                and sr_b6["n_summaries_parsed_ok"] == 0
                and in_b6["scattering_status"] != "E2_scat_absent"
            ):
                nested_null_sing_all_rej = False

        # (2) Order invariance: models=[A,B], [B,A], [B] where A={pdb:"8U33"}, B={pdb:{pdb_code:"8U33"}} ALL pass with identical E2_scat_unresolved!
        m_a = {"pdb": "8U33"}
        m_b = {"pdb": {"pdb_code": "8U33"}}
        ord_res = []
        for otag, mlist in [("ab", [m_a, m_b]), ("ba", [m_b, m_a]), ("b", [m_b])]:
            rc_o, term_o, rec_o = _run32(
                f"u34_ord_{otag}",
                opener_fn=_op_bmrb_custom([], sas_codes=["SASDORD1"], sas_sum_map={"SASDORD1": {"code": "SASDORD1", "models": mlist, "publications": []}}),
            )
            ord_res.append((rc_o, term_o["state"], rec_o["census_payload"]["cartesian_registry"]["in_frame_records"][0]["scattering_status"]))
        order_invariance_ok = all(r == (0, "COMPLETED_ONCE_VERIFIED", "E2_scat_unresolved") for r in ord_res)

        # (3) Sibling uniprot inside pdb object is NEVER dropped (`pdb: {code: "8ZZZ", uniprot: "P99999"}` matches 8U33 via P99999!)
        rc_sib, term_sib, rec_sib = _run32(
            "u34_sib",
            opener_fn=_op_bmrb_custom(
                [], sas_codes=["SASDSIB1"],
                sas_sum_map={"SASDSIB1": {"code": "SASDSIB1", "models": [{"pdb": {"code": "8ZZZ", "uniprot": "P99999"}}], "publications": []}},
            ),
        )
        sibling_retained_ok = (
            rc_sib == 0 and term_sib["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_sib["census_payload"]["cartesian_registry"]["in_frame_records"][0]["scattering_status"] == "E2_scat_unresolved"
        )

        # (4) Flat-mode DOI normalization (`https://doi.org/10.1000/8u33` matches bare `10.1000/8u33`) + invalid flat DOI rejected!
        rc_fdoi, term_fdoi, rec_fdoi = _run32(
            "u34_fdoi",
            opener_fn=_op_bmrb_custom(
                [], sas_codes=["SASDFD1"],
                sas_sum_map={"SASDFD1": {"code": "SASDFD1", "pdb_ids": [], "uniprot_ids": [], "dois": ["https://doi.org/10.1000/8u33"], "pmids": []}},
            ),
        )
        rc_fbad, term_fbad, rec_fbad = _run32(
            "u34_fbad",
            opener_fn=_op_bmrb_custom(
                [], sas_codes=["SASDFB1"],
                sas_sum_map={"SASDFB1": {"code": "SASDFB1", "pdb_ids": [], "uniprot_ids": [], "dois": ["not-a-doi"], "pmids": []}},
            ),
        )
        flat_doi_norm_ok = (
            rc_fdoi == 0 and term_fdoi["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_fdoi["census_payload"]["cartesian_registry"]["in_frame_records"][0]["scattering_status"] == "E2_scat_unresolved"
            and rc_fbad == 0 and term_fbad["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_fbad["source_fetch_receipts"]["SASBDB"]["status"] == "FAILED"
        )

        # (5) Exact pre-send budget exhaustion (budget=6 exhausted before summary #1 -> ABORTED_PRE_SEND_BEFORE_HTTP, 0/0/0/0;
        #     budget=7 exhausted before summary #2 -> FAILED_PARTIAL, 1/1/1/1, failed_code_http_attempted=False;
        #     plus 200+404 partial -> http_attempts=2, http_status_responses=2, bodies_read=1, parsed_ok=1, failed_http_status=404!)
        two_ok_map = {
            "SASDP1": {"code": "SASDP1", "molecules": [], "publications": []},
            "SASDP2": {"code": "SASDP2", "molecules": [], "publications": []},
        }
        rc_b6, term_b6, rec_b6 = _run32("u34_bud6", opener_fn=_op_bmrb_custom([], sas_codes=["SASDP1", "SASDP2"], sas_sum_map=two_ok_map), max_total_requests=6)
        sr_b6 = rec_b6["source_fetch_receipts"]["SASBDB"]
        rc_b7, term_b7, rec_b7 = _run32("u34_bud7", opener_fn=_op_bmrb_custom([], sas_codes=["SASDP1", "SASDP2"], sas_sum_map=two_ok_map), max_total_requests=7)
        sr_b7 = rec_b7["source_fetch_receipts"]["SASBDB"]
        budget_and_404_units_ok = (
            rc_b6 == 0 and term_b6["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and sr_b6["sasbdb_phase2_summaries_status"] == "ABORTED_PRE_SEND_BEFORE_HTTP"
            and sr_b6["n_summaries_planned"] == 2 and sr_b6["n_summaries_attempted_codes"] == 0
            and sr_b6["n_summaries_http_attempts"] == 0 and sr_b6["n_summaries_http_status_responses"] == 0
            and sr_b6["n_summaries_bodies_read"] == 0 and sr_b6["n_summaries_parsed_ok"] == 0
            and sr_b6["failed_code"] == "SASDP1" and sr_b6["failed_code_http_attempted"] is False
            and rc_b7 == 0 and term_b7["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and sr_b7["sasbdb_phase2_summaries_status"] == "FAILED_PARTIAL"
            and sr_b7["n_summaries_planned"] == 2 and sr_b7["n_summaries_attempted_codes"] == 1
            and sr_b7["n_summaries_http_attempts"] == 1 and sr_b7["n_summaries_http_status_responses"] == 1
            and sr_b7["n_summaries_bodies_read"] == 1 and sr_b7["n_summaries_parsed_ok"] == 1
            and sr_b7["failed_code"] == "SASDP2" and sr_b7["failed_code_http_attempted"] is False
            and sr_pf3["n_summaries_http_attempts"] == 2 and sr_pf3["n_summaries_http_status_responses"] == 2
            and sr_pf3["n_summaries_bodies_read"] == 1 and sr_pf3["n_summaries_parsed_ok"] == 1
            and sr_pf3["failed_code_http_attempted"] is True and sr_pf3["failed_http_status"] == 404
        )

        # (6) Verifier rejects tampering known n_summaries_http_attempts=0 OR n_summaries_bodies_read=None on COMPLETE receipt!
        tamper_http_rej_ok = (
            _tamper_u33("http_zero", lambda s: s.update({"n_summaries_http_attempts": 0}))
            and _tamper_u33("body_none", lambda s: s.update({"n_summaries_bodies_read": None}))
            and _tamper_u33("stat_zero", lambda s: s.update({"n_summaries_http_status_responses": 0}))
        )

        u34_ok = bool(nested_null_sing_all_rej and order_invariance_ok and sibling_retained_ok and flat_doi_norm_ok and budget_and_404_units_ok and tamper_http_rej_ok)
        tests["u34_v1_6_codex1_427_and_codex2_257_order_invariance_nested_nulls_and_budget_accounting"] = {
            "nested_null_sing_all_rej": nested_null_sing_all_rej,
            "order_invariance_ok": order_invariance_ok,
            "sibling_retained_ok": sibling_retained_ok,
            "flat_doi_norm_ok": flat_doi_norm_ok,
            "budget_and_404_units_ok": budget_and_404_units_ok,
            "tamper_http_rej_ok": tamper_http_rej_ok,
            "pass": u34_ok,
        }

        # u35: Closes 100% of Codex #1 §429.2 end-to-end (preserving HTTP status & measurable partial prefix on read() exceptions)!
        class _R35ReadErr:
            def __init__(self, status: int, exc_to_raise: Exception) -> None:
                self.status = status
                self.headers = {"Content-Type": "application/json"}
                self._exc = exc_to_raise
            def read(self, n: int = -1) -> bytes:
                raise self._exc
            def __enter__(self) -> "_R35ReadErr":
                return self
            def __exit__(self, *a: Any) -> None:
                pass

        def _op_seq(code_actions: Dict[str, List[Any]], *, sas_codes: List[str]) -> Any:
            idx_map: Dict[str, int] = {c: 0 for c in sas_codes}
            base_op = _op_bmrb_custom([], sas_codes=sas_codes, sas_sum_map={})
            def _op(req: Any, timeout: float = 30.0) -> Any:
                u = req.full_url
                if u.startswith(cen.SASBDB_SUMMARY_URL_PREFIX):
                    ck = u[len(cen.SASBDB_SUMMARY_URL_PREFIX):].replace(".json/", "")
                    seq = code_actions[ck]
                    i_cur = idx_map[ck]
                    idx_map[ck] = i_cur + 1
                    act = seq[min(i_cur, len(seq) - 1)]
                    if isinstance(act, Exception):
                        raise act
                    if isinstance(act, _R35ReadErr):
                        return act
                    return _R32(json.dumps(act).encode())
                return base_op(req, timeout)
            return _op

        ok_s1 = {"code": "SASDT1", "molecules": [], "publications": []}
        ok_s2 = {"code": "SASDT2", "molecules": [], "publications": []}
        pref701 = (b'{"code":"SASDT1","partial":"' + b"X" * 673)
        assert len(pref701) == 701
        pref701_sha = hashlib.sha256(pref701).hexdigest()
        pref701_s2 = (b'{"code":"SASDT2","partial":"' + b"Y" * 673)
        assert len(pref701_s2) == 701
        pref701_s2_sha = hashlib.sha256(pref701_s2).hexdigest()

        # Row 1: pre-open timeout -> 200 OK => http=2, status=1, bodies=1, partial=0, interr=0, parsed=1
        rc_r1, tm_r1, rec_r1 = _run32("u35_r1", opener_fn=_op_seq({"SASDT1": [TimeoutError("open_to"), ok_s1]}, sas_codes=["SASDT1"]))
        sr_r1 = rec_r1["source_fetch_receipts"]["SASBDB"]
        r1_ok = (
            rc_r1 == 0 and tm_r1["state"] == "COMPLETED_ONCE_VERIFIED"
            and (sr_r1["n_summaries_http_attempts"], sr_r1["n_summaries_http_status_responses"], sr_r1["n_summaries_bodies_read"], sr_r1["n_summaries_partial_body_reads"], sr_r1["n_summaries_read_interrupted_no_prefix"], sr_r1["n_summaries_parsed_ok"]) == (2, 1, 1, 0, 0, 1)
        )

        # Row 2: 200 + read timeout -> 200 OK => http=2, status=2, bodies=1, partial=0, interr=1, parsed=1
        rc_r2, tm_r2, rec_r2 = _run32("u35_r2", opener_fn=_op_seq({"SASDT1": [_R35ReadErr(200, TimeoutError("read_to")), ok_s1]}, sas_codes=["SASDT1"]))
        sr_r2 = rec_r2["source_fetch_receipts"]["SASBDB"]
        r2_ok = (
            rc_r2 == 0 and tm_r2["state"] == "COMPLETED_ONCE_VERIFIED"
            and (sr_r2["n_summaries_http_attempts"], sr_r2["n_summaries_http_status_responses"], sr_r2["n_summaries_bodies_read"], sr_r2["n_summaries_partial_body_reads"], sr_r2["n_summaries_read_interrupted_no_prefix"], sr_r2["n_summaries_parsed_ok"]) == (2, 2, 1, 0, 1, 1)
        )

        # Row 3: 3x (200 + read timeout) => http=3, status=3, bodies=0, partial=0, interr=3, parsed=0, failed_http_status=200
        rc_r3, tm_r3, rec_r3 = _run32("u35_r3", opener_fn=_op_seq({"SASDT1": [_R35ReadErr(200, TimeoutError("rt1")), _R35ReadErr(200, TimeoutError("rt2")), _R35ReadErr(200, TimeoutError("rt3"))]}, sas_codes=["SASDT1"]))
        sr_r3 = rec_r3["source_fetch_receipts"]["SASBDB"]
        r3_ok = (
            rc_r3 == 0 and tm_r3["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and (sr_r3["n_summaries_http_attempts"], sr_r3["n_summaries_http_status_responses"], sr_r3["n_summaries_bodies_read"], sr_r3["n_summaries_partial_body_reads"], sr_r3["n_summaries_read_interrupted_no_prefix"], sr_r3["n_summaries_parsed_ok"]) == (3, 3, 0, 0, 3, 0)
            and sr_r3["failed_http_status"] == 200 and sr_r3["sasbdb_phase2_summaries_status"] == "FAILED_AFTER_SEND_ZERO_PARSED"
        )

        # Row 4: 503 -> 2x (200 + read timeout) => http=3, status=3, bodies=0, partial=0, interr=2, parsed=0, failed_http_status=200 (NEVER stale 503!)
        u_t1 = f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDT1.json/"
        rc_r4, tm_r4, rec_r4 = _run32("u35_r4", opener_fn=_op_seq({"SASDT1": [urllib.error.HTTPError(u_t1, 503, "Unavailable", {}, None), _R35ReadErr(200, TimeoutError("rt2")), _R35ReadErr(200, TimeoutError("rt3"))]}, sas_codes=["SASDT1"]))
        sr_r4 = rec_r4["source_fetch_receipts"]["SASBDB"]
        r4_ok = (
            rc_r4 == 0 and tm_r4["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and (sr_r4["n_summaries_http_attempts"], sr_r4["n_summaries_http_status_responses"], sr_r4["n_summaries_bodies_read"], sr_r4["n_summaries_partial_body_reads"], sr_r4["n_summaries_read_interrupted_no_prefix"], sr_r4["n_summaries_parsed_ok"]) == (3, 3, 0, 0, 2, 0)
            and sr_r4["failed_http_status"] == 200
        )

        # Row 5: 200 + IncompleteRead(701 B) => http=1, status=1, bodies=0, partial=1 (701 B + sha256, NO raw text!), interr=0, parsed=0, failed_http_status=200
        rc_r5, tm_r5, rec_r5 = _run32("u35_r5", opener_fn=_op_seq({"SASDT1": [_R35ReadErr(200, http.client.IncompleteRead(pref701, 200))]}, sas_codes=["SASDT1"]))
        sr_r5 = rec_r5["source_fetch_receipts"]["SASBDB"]
        r5_ok = (
            rc_r5 == 0 and tm_r5["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and (sr_r5["n_summaries_http_attempts"], sr_r5["n_summaries_http_status_responses"], sr_r5["n_summaries_bodies_read"], sr_r5["n_summaries_partial_body_reads"], sr_r5["n_summaries_read_interrupted_no_prefix"], sr_r5["n_summaries_parsed_ok"]) == (1, 1, 0, 1, 0, 0)
            and sr_r5["failed_http_status"] == 200
            and len(sr_r5["partial_read_prefix_receipts"]) == 1
            and sr_r5["partial_read_prefix_receipts"][0]["raw_bytes"] == 701
            and sr_r5["partial_read_prefix_receipts"][0]["raw_sha256"] == pref701_sha
            and pref701_sha in sr_r5["response_body_sha256_list"]
            and ("X" * 100) not in json.dumps(sr_r5)
        )

        # Row 6: Summary #1 200 OK, Summary #2 200 + IncompleteRead(701 B) => http=2, status=2, bodies=1, partial=1, interr=0, parsed=1, failed_code=SASDT2, failed_http_status=200
        rc_r6, tm_r6, rec_r6 = _run32("u35_r6", opener_fn=_op_seq({"SASDT1": [ok_s1], "SASDT2": [_R35ReadErr(200, http.client.IncompleteRead(pref701_s2, 200))]}, sas_codes=["SASDT1", "SASDT2"]))
        sr_r6 = rec_r6["source_fetch_receipts"]["SASBDB"]
        r6_ok = (
            rc_r6 == 0 and tm_r6["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and sr_r6["sasbdb_phase2_summaries_status"] == "FAILED_PARTIAL"
            and (sr_r6["n_summaries_http_attempts"], sr_r6["n_summaries_http_status_responses"], sr_r6["n_summaries_bodies_read"], sr_r6["n_summaries_partial_body_reads"], sr_r6["n_summaries_read_interrupted_no_prefix"], sr_r6["n_summaries_parsed_ok"]) == (2, 2, 1, 1, 0, 1)
            and sr_r6["failed_code"] == "SASDT2" and sr_r6["failed_http_status"] == 200
            and sr_r6["partial_read_prefix_receipts"][0]["raw_bytes"] == 701
            and sr_r6["partial_read_prefix_receipts"][0]["raw_sha256"] == pref701_s2_sha
            and ("Y" * 100) not in json.dumps(sr_r6)
        )

        # Verifier rejects tampering partial_read_prefix_receipts mismatch!
        tamper_part_rej_ok = _tamper_u33("part_mism", lambda s: s.update({"n_summaries_partial_body_reads": 1}))

        u35_ok = bool(r1_ok and r2_ok and r3_ok and r4_ok and r5_ok and r6_ok and tamper_part_rej_ok)
        tests["u35_v1_7_codex1_429_read_exception_status_and_partial_prefix_accounting"] = {
            "r1_open_to_ok": r1_ok, "r2_read_to_ok": r2_ok, "r3_3x_read_to_ok": r3_ok,
            "r4_503_2x_read_to_ok": r4_ok, "r5_inc_read_ok": r5_ok, "r6_part_inc_read_ok": r6_ok,
            "tamper_part_rej_ok": tamper_part_rej_ok, "pass": u35_ok,
        }

        # u36: Closes 100% of Codex #1 §433.3 & Codex #2 §265 III / §267 end-to-end!
        #   - Batch Pass-1 pre-parse check order (wrong ID + null exptl -> ID_SET_MISMATCH FIRST; malformed errors; dup ID; cross-batch failure);
        #   - Positive frozen methodology enum {"integrative", "computational"} with explicit `"exptl": None` & zero contradictions -> clean PROTOCOL_EXCLUSION without breaking frame_complete;
        #   - Fail-closed on missing `"exptl"` key (even for integrative!), experimental null `exptl`, unknown methodology enum, `9A..` ID prefix with experimental null, bad/missing methodology, empty/non-list/non-dict/blank `exptl`, contradictory `experimental_method`, bad date even on integrative;
        #   - End-to-end worker + verifier mutually exclusive per-ID reconciliation & tamper rejection!
        def _mk_u36_gql(
            eid: str, *, rel: Any = "2025-11-01T00:00:00Z",
            methodology: Any = "experimental", exp_method: Any = "X-ray",
            exptl: Any = "__DEFAULT__", include_exptl: bool = True,
            include_einfo: bool = True, include_meth_key: bool = True, include_em_key: bool = True,
            assemblies: Any = "__DEFAULT__",
        ) -> Dict[str, Any]:
            ent = _e32(eid)
            if rel == "__OMIT_ACC__":
                del ent["rcsb_accession_info"]
            else:
                ent["rcsb_accession_info"] = {"initial_release_date": rel}
            if not include_einfo:
                del ent["rcsb_entry_info"]
            else:
                ei: Dict[str, Any] = {"polymer_entity_count": 2}
                if include_meth_key:
                    ei["structure_determination_methodology"] = methodology
                if include_em_key:
                    ei["experimental_method"] = exp_method
                ent["rcsb_entry_info"] = ei
            if not include_exptl:
                del ent["exptl"]
            elif exptl != "__DEFAULT__":
                ent["exptl"] = exptl
            if assemblies != "__DEFAULT__":
                ent["assemblies"] = assemblies
            return ent

        # (1) Batch Pass-1 pre-parse check order: wrong ID merged with explicit null exptl MUST raise ID_SET_MISMATCH!
        wrong_id_bad_sub = _mk_u36_gql("9ZZZ", methodology="experimental", exptl=None)
        u36_id_first = _t_err(
            lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"data": {"entries": [wrong_id_bad_sub]}}, ["8EX1"]),
            "ERR_RCSB_GQL_ID_SET_MISMATCH",
        )
        u36_err_null = _t_err(
            lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"errors": None, "data": {"entries": [_mk_u36_gql("8EX1")]}}, ["8EX1"]),
            "ERR_RCSB_GQL_ERRORS_PRESENT",
        )
        u36_err_dict = _t_err(
            lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"errors": {}, "data": {"entries": [_mk_u36_gql("8EX1")]}}, ["8EX1"]),
            "ERR_RCSB_GQL_ERRORS_PRESENT",
        )
        u36_dup_id = _t_err(
            lambda: cen.fetch_rcsb_entries_metadata(lambda u, p: {"data": {"entries": [_mk_u36_gql("8EX1"), _mk_u36_gql("8EX1")]}}, ["8EX1", "8EX2"]),
            "ERR_RCSB_GQL_DUPLICATE_ID",
        )

        # (2) Exhaustive per-entry fail-closed counterexamples (missing key != null, unknown enum, 9A.. prefix, empty/malformed exptl, contradictions, bad date)
        u36_fc_cases = {
            "miss_exptl_key_integrative": (_mk_u36_gql("9MK1", methodology="integrative", exp_method="Integrative", include_exptl=False, assemblies=None), "PARSE_MISSING_EXPTL_KEY"),
            "exp_null_exptl": (_mk_u36_gql("8EN1", methodology="experimental", exp_method="X-ray", exptl=None), "PARSE_EXPERIMENTAL_EXPLICIT_NULL_EXPTL"),
            "prefix_9aa_exp_null": (_mk_u36_gql("9AA9", methodology="experimental", exp_method="X-ray", exptl=None), "PARSE_EXPERIMENTAL_EXPLICIT_NULL_EXPTL"),
            "unknown_enum": (_mk_u36_gql("9UK1", methodology="hybrid_unknown", exp_method=None, exptl=None, assemblies=None), "PARSE_UNKNOWN_METHODOLOGY:hybrid_unknown"),
            "missing_meth_key": (_mk_u36_gql("9MM0", include_meth_key=False, exptl=None), "PARSE_MISSING_METHODOLOGY_KEY"),
            "bad_type_meth": (_mk_u36_gql("9BT1", methodology=123, exptl=None), "PARSE_BAD_TYPE_METHODOLOGY:int"),
            "empty_exptl_list": (_mk_u36_gql("8EL1", exptl=[]), "PARSE_EXPTL_EMPTY_LIST"),
            "nonlist_exptl": (_mk_u36_gql("8NL1", exptl="X-RAY DIFFRACTION"), "PARSE_EXPTL_NOT_LIST:str"),
            "nondict_exptl_elem": (_mk_u36_gql("8ND9", exptl=[123]), "PARSE_EXPTL_NON_DICT_ELEMENT"),
            "blank_exptl_method": (_mk_u36_gql("8BM1", exptl=[{"method": "   "}]), "PARSE_EXPTL_BAD_OR_BLANK_METHOD"),
            "integrative_with_exptl": (_mk_u36_gql("9IC1", methodology="integrative", exp_method="Integrative", exptl=[{"method": "X-RAY DIFFRACTION"}]), "PARSE_OUTSIDE_METHODOLOGY_NONNULL_EXPTL:integrative"),
            "integrative_contradict_em": (_mk_u36_gql("9IC2", methodology="integrative", exp_method="X-ray", exptl=None, assemblies=None), "PARSE_METHODOLOGY_CONTRADICTION:integrative_vs_X-ray"),
            "exp_contradict_em": (_mk_u36_gql("8EC1", methodology="experimental", exp_method="EM", exptl=[{"method": "X-RAY DIFFRACTION"}]), "PARSE_EXPTL_VS_ENTRY_INFO_METHOD_CONTRADICTION:em"),
            "bad_date_integrative": (_mk_u36_gql("9BD1", rel="not-a-date", methodology="integrative", exp_method="Integrative", exptl=None, assemblies=None), "PARSE_MISSING_OR_INVALID_RELEASE_DATE"),
        }
        u36_fc_ok = True
        for _cname, (_cgql, _cneedle) in u36_fc_cases.items():
            _praw = cen.parse_rcsb_graphql_entry_to_raw(_cgql)
            _pel = cen.evaluate_entry_eligibility_frame(_praw, snapshot_date_iso="2027-01-01", ncbi_parents=syn_nodes, authorized_capture_date_iso="2027-01-01")
            if (_cneedle not in _praw["parse_errors"]) or (_pel["exclusion_kind"] != "RETRIEVAL_OR_PARSE_FAILURE") or (_pel["in_frame"] is not False):
                u36_fc_ok = False
                break

        # (3) End-to-end worker + verifier helper for custom RCSB Search/GraphQL cohorts
        def _run_u36_e2e(tag: str, entries_map: Dict[str, Dict[str, Any]], *, fail_batch2: bool = False) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            ids_sorted = sorted(entries_map.keys())
            gql_calls = {"n": 0}
            def _op_u36(req: Any, timeout: float = 15.0) -> Any:
                u = req.full_url
                if u == cen.SASBDB_RNA_CODES_URL:
                    return _R32(json.dumps(["SASDT1"]).encode())
                if u == f"{cen.SASBDB_SUMMARY_URL_PREFIX}SASDT1.json/":
                    return _R32(json.dumps({"code": "SASDT1", "pdb_ids": [], "uniprot_ids": [], "dois": [], "pmids": []}).encode())
                if u == cen.BMRB_PDB_MAP_URL:
                    return _R32(json.dumps([{"pdb_id": "9ZZ9", "bmrb_ids": ["11111"]}]).encode())
                if u == cen.RCSB_SEARCH_URL:
                    return _R32(json.dumps({"total_count": len(ids_sorted), "result_set": [{"identifier": x} for x in ids_sorted]}).encode())
                if u == cen.RCSB_GRAPHQL_URL:
                    body = json.loads(req.data.decode("utf-8"))
                    vids = body["variables"]["ids"]
                    if "pdbx_seq_one_letter_code_can" in body["query"] and "exptl" not in body["query"]:
                        return _R32(json.dumps(_h32(vids)).encode())
                    gql_calls["n"] += 1
                    if fail_batch2 and gql_calls["n"] == 2:
                        return _R32(json.dumps({"errors": [{"message": "batch2_err"}], "data": {"entries": []}}).encode())
                    return _R32(json.dumps({"data": {"entries": [entries_map[x] for x in vids]}}).encode())
                if u.startswith(cen.EPMC_SEARCH_BASE_URL):
                    return _R32(json.dumps({"hitCount": 0, "nextCursorMark": "*", "resultList": {"result": []}}).encode())
                raise AssertionError(f"UNEXPECTED_U36_URL:{u}")
            return _run32(tag, opener_fn=_op_u36)

        # (3a) Clean mixed cohort: 1 experimental in-frame + 1 integrative + 1 computational + 1 multi-method -> frame_complete = True!
        coh_clean = {
            "8EX1": _mk_u36_gql("8EX1"),
            "8MM1": _mk_u36_gql("8MM1", exp_method="Multiple methods", exptl=[{"method": "X-RAY DIFFRACTION"}, {"method": "SOLUTION SCATTERING"}]),
            "9CM1": _mk_u36_gql("9CM1", methodology="computational", exp_method=None, exptl=None, assemblies=None),
            "9IH1": _mk_u36_gql("9IH1", methodology="integrative", exp_method="Integrative", exptl=None, assemblies=None),
        }
        rc_c36, tm_c36, rec_c36 = _run_u36_e2e("u36_clean", coh_clean)
        cen_c36 = rec_c36["census_payload"]
        ds_c36 = cen_c36["per_id_mutually_exclusive_disposition_summary"]
        u36_clean_ok = (
            rc_c36 == 0 and tm_c36["state"] == "COMPLETED_ONCE_VERIFIED"
            and cen_c36["retrieval_completeness_ledger"]["frame_complete"] is True
            and ds_c36["delivered_subset_n_total"] == 4
            and ds_c36["n_in_frame"] == 1
            and ds_c36["n_proven_out_of_frame_protocol"] == 3
            and ds_c36["n_excluded_outside_single_method_strata"] == 2
            and ds_c36["excluded_outside_single_method_by_methodology"] == {"computational": 1, "integrative": 1}
            and ds_c36["n_delivered_parse_unresolved"] == 0
            and ds_c36["delivered_subset_conservation_verified"] is True
            and ds_c36["full_window_search_reconciliation_status"] == "FULL_WINDOW_ALL_DELIVERED"
            and ds_c36["full_window_search_unique_ids_count"] == 4
            and ds_c36["n_undelivered_from_search_unresolved"] == 0
            and ds_c36["n_total_window_unresolved"] == 0
            and ds_c36["full_window_all_search_ids_delivered"] is True
            and ds_c36["full_window_four_way_conservation_verified"] is True
        )

        # (3b) Cohort with 1 parse-unresolved entry (unknown methodology + null exptl) alongside valid & integrative entries -> frame_complete=False, per-ID conserved!
        coh_unres = {
            "8EX1": _mk_u36_gql("8EX1"),
            "9IH1": _mk_u36_gql("9IH1", methodology="integrative", exp_method="Integrative", exptl=None, assemblies=None),
            "9UNK": _mk_u36_gql("9UNK", methodology="unknown_method_x", exp_method=None, exptl=None, assemblies=None),
        }
        rc_u36, tm_u36, rec_u36 = _run_u36_e2e("u36_unres", coh_unres)
        cen_u36 = rec_u36["census_payload"]
        ds_u36 = cen_u36["per_id_mutually_exclusive_disposition_summary"]
        u36_unres_ok = (
            rc_u36 == 0 and tm_u36["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and cen_u36["retrieval_completeness_ledger"]["frame_complete"] is False
            and ds_u36["delivered_subset_n_total"] == 3
            and ds_u36["n_in_frame"] == 1
            and ds_u36["n_proven_out_of_frame_protocol"] == 1
            and ds_u36["n_delivered_parse_unresolved"] == 1
            and ds_u36["n_undelivered_from_search_unresolved"] == 0
            and ds_u36["n_total_window_unresolved"] == 1
            and cen_u36["stratified_by_deexposure_rule_R1_to_R4"]["R2"]["unexposed_E1_routing"]["routing_decision"] == "STOP_COVERAGE_INCOMPLETE_FRAME"
        )

        # (3c) Cross-batch GraphQL failure (51 entries -> batch 1 of 50 passes, batch 2 of 1 fails) -> clean 4-way full-window reconciliation (`Search=51, undelivered=51`)!
        coh_xb = {f"8X{idx:02d}": _mk_u36_gql(f"8X{idx:02d}") for idx in range(51)}
        rc_xb, tm_xb, rec_xb = _run_u36_e2e("u36_xbatch", coh_xb, fail_batch2=True)
        ds_xb = rec_xb["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
        u36_xbatch_ok = (
            rc_xb == 0 and tm_xb["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and rec_xb["source_fetch_receipts"]["RCSB_SEARCH"]["status"] == "COMPLETE_HITS"
            and rec_xb["source_fetch_receipts"]["RCSB_SEARCH"]["unique_count"] == 51
            and rec_xb["source_fetch_receipts"]["RCSB_GRAPHQL"]["status"] == "FAILED"
            and rec_xb["source_fetch_receipts"]["RCSB_GRAPHQL"]["raw_count"] == 0
            and len(rec_xb["source_fetch_receipts"]["RCSB_GRAPHQL"]["response_body_sha256_list"]) == 2
            and rec_xb["census_payload"]["retrieval_completeness_ledger"]["frame_complete"] is False
            and ds_xb["delivered_subset_n_total"] == 0
            and ds_xb["full_window_search_reconciliation_status"] == "PARTIAL_OR_ZERO_DELIVERY_FROM_SEARCH"
            and ds_xb["full_window_search_unique_ids_count"] == 51
            and ds_xb["n_delivered_parse_unresolved"] == 0
            and ds_xb["n_undelivered_from_search_unresolved"] == 51
            and ds_xb["n_total_window_unresolved"] == 51
            and ds_xb["full_window_all_search_ids_delivered"] is False
            and ds_xb["full_window_four_way_conservation_verified"] is True
        )

        # (3d) Verifier rejects tampering per_id_mutually_exclusive_disposition_summary, mislabeled PARSE_* as PROTOCOL_EXCLUSION, & unknown outside methodology tag!
        def _tamper_u36(tag_t: str, mut_fn: Any) -> bool:
            ld_t36 = u32_tmp / f"ld_t_u36_{tag_t}"; ld_t36.mkdir()
            man_t36 = json.loads((u32_tmp / "man_u36_clean.json").read_text(encoding="utf-8"))
            man_t36["run_id"] = f"u36_t_{tag_t}"
            man_t36["dedicated_lock_dir"] = str(ld_t36)
            man_t36["dedicated_out_json"] = str(ld_t36 / "o.json")
            mp_t36 = u32_tmp / f"man_t_u36_{tag_t}.json"; mp_t36.write_bytes(_stdlib_canonical_bytes(man_t36))
            lc_t36 = verify_live_preconditions_and_acquire_lock(lock_dir=ld_t36, out_path=ld_t36 / "o.json", annex_path=fb32["annex"], manifest_path=mp_t36, ctrl_env=ctrl_env, expected_bound_paths=fb32, require_root_0444_check=False)
            rec_t36 = json.loads((u32_tmp / "ld_u36_clean" / "out.json").read_text(encoding="utf-8"))
            rec_t36["deterministic_payload"]["run_id"] = f"u36_t_{tag_t}"
            rec_t36["deterministic_payload"]["manifest_sha256"] = _stdlib_sha256_file(mp_t36)
            mut_fn(rec_t36["deterministic_payload"]["census_payload"])
            rec_t36["det_payload_sha256"] = hashlib.sha256(_stdlib_canonical_bytes(rec_t36["deterministic_payload"])).hexdigest()
            rc_t36 = _execute_live_with_terminal_ledger(out_path=ld_t36 / "o.json", ctrl_env=ctrl_env, lc_state=lc_t36, run_fn=lambda out_path, lc_state: (_write_immutable_excl_json(out_path, rec_t36) and 0))
            term_t36 = json.loads(lc_t36["terminal_state_path"].read_text(encoding="utf-8"))
            return rc_t36 == 2 and term_t36["state"] == "FAILED_HALTED"

        u36_tamper_rej_ok = (
            _tamper_u36("disp", lambda cp: cp["per_id_mutually_exclusive_disposition_summary"].__setitem__("n_excluded_outside_single_method_strata", 0))
            and _tamper_u36("mislab_parse", lambda cp: cp["cartesian_registry"]["out_of_frame_excluded"][0]["exclusion_reasons"].append("PARSE_FAKE_HIDDEN"))
            and _tamper_u36("bad_tag", lambda cp: cp["cartesian_registry"]["out_of_frame_excluded"][0].__setitem__("exclusion_reasons", ["EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:unknown_xyz"]))
        )

        u36_ok = bool(
            u36_id_first and u36_err_null and u36_err_dict and u36_dup_id
            and u36_fc_ok and u36_clean_ok and u36_unres_ok and u36_xbatch_ok and u36_tamper_rej_ok
        )
        tests["u36_v1_8_codex1_433_codex2_265_rcsb_gql_methodology_and_prebatch_order"] = {
            "id_first_ok": u36_id_first, "err_null_ok": u36_err_null, "err_dict_ok": u36_err_dict,
            "dup_id_ok": u36_dup_id, "fail_closed_14_cases_ok": u36_fc_ok,
            "clean_mixed_cohort_ok": u36_clean_ok, "parse_unresolved_cohort_ok": u36_unres_ok,
            "cross_batch_fail_ok": u36_xbatch_ok, "tamper_disp_rej_ok": u36_tamper_rej_ok,
            "pass": u36_ok,
        }

        # u37: Closes 100% of Codex #1 §439.3 (#1-#3) & Codex #2 §269 (#1-#3) end-to-end!
        #   (1) Strict full-string date/RFC-3339 UTC timestamp validation & all 4 timezone-offset window boundaries;
        #   (2) Controlled method vocabulary & bidirectional full/short experimental_method contradiction rejection + "?" placeholder rejection;
        #   (3) Verified empty window vs Search-incomplete 4-way reconciliation separation;
        #   (4) All out_of_frame_excluded per-row method<->reason & non-empty-string tamper rejections!
        bad_date_cases = [
            ("8BD1", _mk_u36_gql("8BD1", rel="2026-02-29")),
            ("8BD2", _mk_u36_gql("8BD2", rel="2026-02-01T25:00:00Z")),
            ("8BD3", _mk_u36_gql("8BD3", rel="2025-07-01T24:70:00Z")),
            ("8BD4", _mk_u36_gql("8BD4", rel="2025-07-01bad")),
            ("8BD5", _mk_u36_gql("8BD5", rel="2025-07-01T12:00:00")),
            ("9BI1", _mk_u36_gql("9BI1", rel="2026-02-01T25:00:00Z", methodology="integrative", exp_method="Integrative", exptl=None, assemblies=None)),
            ("9BI2", _mk_u36_gql("9BI2", rel="2025-07-01bad", methodology="integrative", exp_method="Integrative", exptl=None, assemblies=None)),
        ]
        u37_bad_dates_ok = True
        for _eid_bd, _gql_bd in bad_date_cases:
            _rc_b, _tm_b, _rec_b = _run_u36_e2e(f"u37_bd_{_eid_bd}", {_eid_bd: _gql_bd})
            _ds_b = _rec_b["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
            if not (
                _rc_b == 0 and _tm_b["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
                and _rec_b["census_payload"]["retrieval_completeness_ledger"]["frame_complete"] is False
                and (_ds_b["n_in_frame"], _ds_b["n_proven_out_of_frame_protocol"], _ds_b["n_delivered_parse_unresolved"]) == (0, 0, 1)
            ):
                u37_bad_dates_ok = False
                break

        # Exact 4 timezone-offset boundary cases from Codex #1 §439.3 #1!
        tz_coh = {
            "8TZ1": _mk_u36_gql("8TZ1", rel="2025-07-01T00:10:00+01:00"),  # UTC 2025-06-30 -> out of window
            "8TZ2": _mk_u36_gql("8TZ2", rel="2025-06-30T23:10:00-01:00"),  # UTC 2025-07-01 -> in window
            "8TZ3": _mk_u36_gql("8TZ3", rel="2027-01-01T23:10:00-01:00"),  # UTC 2027-01-02 -> out of window
            "8TZ4": _mk_u36_gql("8TZ4", rel="2027-01-02T00:10:00+01:00"),  # UTC 2027-01-01 -> in window
        }
        rc_tz, tm_tz, rec_tz = _run_u36_e2e("u37_tz4", tz_coh)
        reg_tz = rec_tz["census_payload"]["cartesian_registry"]
        in_tz_ids = sorted(r["entry_id"] for r in reg_tz["in_frame_records"])
        oof_tz_map = {r["entry_id"]: r["exclusion_reasons"] for r in reg_tz["out_of_frame_excluded"]}
        u37_tz_bounds_ok = (
            rc_tz == 0 and tm_tz["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_tz["census_payload"]["retrieval_completeness_ledger"]["frame_complete"] is True
            and in_tz_ids == ["8TZ2", "8TZ4"]
            and "EXCLUDED_OUTSIDE_RELEASE_WINDOW:2025-06-30" in oof_tz_map.get("8TZ1", [])
            and "EXCLUDED_OUTSIDE_RELEASE_WINDOW:2027-01-02" in oof_tz_map.get("8TZ3", [])
        )

        # Method vocabulary & full/short contradiction cases (`#1 §439.3 #2` & `#2 §269 #2`)
        bad_meth_cases = [
            ("8MC1", _mk_u36_gql("8MC1", exp_method="ELECTRON MICROSCOPY", exptl=[{"method": "X-RAY DIFFRACTION"}])),
            ("8MC2", _mk_u36_gql("8MC2", exp_method="SOLUTION NMR", exptl=[{"method": "X-RAY DIFFRACTION"}])),
            ("8MC3", _mk_u36_gql("8MC3", exp_method="X-RAY DIFFRACTION", exptl=[{"method": "SOLUTION NMR"}])),
            ("8MC4", _mk_u36_gql("8MC4", exp_method="ELECTRON MICROSCOPY", exptl=[{"method": "SOLUTION NMR"}])),
            ("8MC5", _mk_u36_gql("8MC5", exp_method="UNRECOGNIZED_LABEL", exptl=[{"method": "X-RAY DIFFRACTION"}])),
            ("8MC6", _mk_u36_gql("8MC6", exp_method=None, exptl=[{"method": "?"}])),
            ("8MC7", _mk_u36_gql("8MC7", exp_method="SOLUTION NMR", exptl=[{"method": "SOLID-STATE NMR"}])),
        ]
        u37_bad_meth_ok = True
        for _eid_m, _gql_m in bad_meth_cases:
            _rc_m, _tm_m, _rec_m = _run_u36_e2e(f"u37_bm_{_eid_m}", {_eid_m: _gql_m})
            _ds_m = _rec_m["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
            if not (
                _rc_m == 0 and _tm_m["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
                and _rec_m["census_payload"]["retrieval_completeness_ledger"]["frame_complete"] is False
                and (_ds_m["n_in_frame"], _ds_m["n_proven_out_of_frame_protocol"], _ds_m["n_delivered_parse_unresolved"]) == (0, 0, 1)
            ):
                u37_bad_meth_ok = False
                break

        # Valid unsupported experimental method control (`NEUTRON DIFFRACTION` + `Neutron` -> PROTOCOL_EXCLUSION, frame_complete=True)
        rc_neu, tm_neu, rec_neu = _run_u36_e2e(
            "u37_neutron", {"8NEU": _mk_u36_gql("8NEU", exp_method="Neutron", exptl=[{"method": "NEUTRON DIFFRACTION"}])}
        )
        ds_neu = rec_neu["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
        u37_valid_unsup_ok = (
            rc_neu == 0 and tm_neu["state"] == "COMPLETED_ONCE_VERIFIED"
            and rec_neu["census_payload"]["retrieval_completeness_ledger"]["frame_complete"] is True
            and (ds_neu["n_in_frame"], ds_neu["n_proven_out_of_frame_protocol"], ds_neu["n_delivered_parse_unresolved"]) == (0, 1, 0)
            and rec_neu["census_payload"]["cartesian_registry"]["out_of_frame_excluded"][0]["exclusion_reasons"] == ["EXCLUDED_UNSUPPORTED_METHOD:NEUTRON DIFFRACTION"]
        )

        # Verified empty window (`VERIFIED_EMPTY_WINDOW`) vs Search-not-queried (`SEARCH_INCOMPLETE_OR_UNACCOUNTED_WINDOW_TOTAL_UNKNOWN`)
        rc_emp, tm_emp, rec_emp = _run_u36_e2e("u37_empty", {})
        ds_emp = rec_emp["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
        rc_nosrch, tm_nosrch, rec_nosrch = _run32("u37_nosrch", opener_fn=lambda req, timeout=15.0: (_ for _ in ()).throw(urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)))
        ds_nosrch = rec_nosrch["census_payload"]["per_id_mutually_exclusive_disposition_summary"]
        u37_4way_states_ok = (
            rc_emp == 0 and tm_emp["state"] == "COMPLETED_ONCE_VERIFIED"
            and ds_emp["full_window_search_reconciliation_status"] == "VERIFIED_EMPTY_WINDOW"
            and ds_emp["full_window_search_unique_ids_count"] == 0
            and ds_emp["n_undelivered_from_search_unresolved"] == 0
            and ds_emp["full_window_all_search_ids_delivered"] is True
            and ds_emp["full_window_four_way_conservation_verified"] is True
            and rc_nosrch == 0 and tm_nosrch["state"] == "COMPLETED_WITH_RETRIEVAL_OR_STEP_FAILURE"
            and ds_nosrch["full_window_search_reconciliation_status"] == "SEARCH_INCOMPLETE_OR_UNACCOUNTED_WINDOW_TOTAL_UNKNOWN"
            and ds_nosrch["full_window_search_unique_ids_count"] is None
            and ds_nosrch["n_undelivered_from_search_unresolved"] is None
            and ds_nosrch["full_window_four_way_conservation_verified"] is False
        )

        # All 5 per-row OOF tamper counterexamples from Codex #1 §439.3 #3 (MUST ALL BE REJECTED!)
        def _mut_swap_int_to_comp(cp: Dict[str, Any]) -> None:
            for r in cp["cartesian_registry"]["out_of_frame_excluded"]:
                if r["entry_id"] == "9IH1":
                    r["exclusion_reasons"] = ["EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:computational"]
            cp["per_id_mutually_exclusive_disposition_summary"]["excluded_outside_single_method_by_methodology"] = {"computational": 2}
        def _mut_drop_tag_keep_outside_method(cp: Dict[str, Any]) -> None:
            for r in cp["cartesian_registry"]["out_of_frame_excluded"]:
                if r["entry_id"] == "9IH1":
                    r["exclusion_reasons"] = ["EXCLUDED_CONTAINS_DNA"]
            cp["per_id_mutually_exclusive_disposition_summary"]["n_excluded_outside_single_method_strata"] = 1
            cp["per_id_mutually_exclusive_disposition_summary"]["excluded_outside_single_method_by_methodology"] = {"computational": 1}
        def _mut_blank_reason(cp: Dict[str, Any]) -> None:
            cp["cartesian_registry"]["out_of_frame_excluded"][0]["exclusion_reasons"] = ["   "]
        def _mut_null_reason(cp: Dict[str, Any]) -> None:
            cp["cartesian_registry"]["out_of_frame_excluded"][0]["exclusion_reasons"] = [None]
        def _mut_undeliv_count(cp: Dict[str, Any]) -> None:
            cp["per_id_mutually_exclusive_disposition_summary"]["n_undelivered_from_search_unresolved"] = 1
            cp["per_id_mutually_exclusive_disposition_summary"]["n_total_window_unresolved"] = 1

        u37_oof_tamper_ok = (
            _tamper_u36("swap_int_comp", _mut_swap_int_to_comp)
            and _tamper_u36("drop_tag_keep_m", _mut_drop_tag_keep_outside_method)
            and _tamper_u36("blank_rsn", _mut_blank_reason)
            and _tamper_u36("null_rsn", _mut_null_reason)
            and _tamper_u36("undeliv_fake", _mut_undeliv_count)
        )

        u37_ok = bool(u37_bad_dates_ok and u37_tz_bounds_ok and u37_bad_meth_ok and u37_valid_unsup_ok and u37_4way_states_ok and u37_oof_tamper_ok)
        tests["u37_v1_9_codex1_439_codex2_269_strict_dates_method_vocab_and_4way_reconciliation"] = {
            "bad_dates_7_cases_ok": u37_bad_dates_ok, "tz_4_bounds_ok": u37_tz_bounds_ok,
            "bad_methods_7_cases_ok": u37_bad_meth_ok, "valid_unsup_neutron_ok": u37_valid_unsup_ok,
            "four_way_search_states_ok": u37_4way_states_ok, "oof_row_5_tampers_rej_ok": u37_oof_tamper_ok,
            "pass": u37_ok,
        }
    finally:
        shutil.rmtree(u32_tmp, ignore_errors=True)

    all_pass = all(bool(v["pass"]) for v in tests.values())
    det_payload = {
        "schema": "phase7_card8_gate0a_offline_ut_v1_9",
        "mode": "offline_ut",
        "annex_sha256": _stdlib_sha256_file(annex_md),
        "n_tests": len(tests),
        "all_pass": all_pass,
        "tests": tests,
        "synthetic_census_digest_sha256": hashlib.sha256(_stdlib_canonical_bytes(syn_census)).hexdigest(),
    }
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det_payload)).hexdigest(),
        "operational_metadata": {
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "controller_env": ctrl_env,
            "seccomp": seccomp_info,
            "u19_full_root_0444_checked": u19_full_root_0444_checked,
        },
    }
    _write_immutable_excl_json(out_json, out_obj)
    print(f"CARD8_GATE0A_V1_9_OFFLINE_UT_DONE n={len(tests)} all_pass={all_pass} det_sha={out_obj['det_payload_sha256']}")
    return 0 if all_pass else 1




def execute_live_worker_pipeline(
    *,
    manifest_obj: Dict[str, Any],
    manifest_sha256: str,
    local_assets_obj: Dict[str, Any],
    local_assets_sha256: str,
    h80_obj: Dict[str, Any],
    h80_sha256: str,
    out_path: Path,
    work_dir: Path,
    ctrl_env: Dict[str, Any],
    transport_override: Optional[Any] = None,
    transport_log_override: Optional[List[Dict[str, Any]]] = None,
    verify_disk_assets: bool = True,
    mmseqs_runner_override: Optional[Any] = None,
    cmscan_runner_override: Optional[Any] = None,
    nodes_lines_override: Optional[List[str]] = None,
    ccd_counts_override: Optional[Dict[str, int]] = None,
    clock_fn: Any = time.monotonic,
    sleep_fn: Any = time.sleep,
    proxy_check_fn: Optional[Any] = None,
    opener_open_fn: Optional[Any] = None,
) -> int:
    """
    Single-shot metadata-only Gate 0A V1.3 worker closing 100% of Codex #1 `§405` & Codex #2 `§243`:
      1. Constructs transport via keyword-bound `cen.make_clash_metadata_transport(audit_log=..., max_total_requests=..., max_total_wall_s=...)`
         with a SINGLE unified monotonic deadline governing ALL HTTP attempts, retries, and local subprocesses (`§405.2`);
      2. First-error early-stop: `SASBDB` fails -> `BMRB` is NEVER called (`NOT_QUERIED`), `RCSB_SEARCH` is NEVER called (`NOT_QUERIED`);
         proxy unavailable -> halts immediately with 0 HTTP calls (`§405.3 #1`, `§243 III`);
      3. Binds actual HTTP response `raw_sha256` digests (`payload_sha256 = None` + `NO_RESPONSE_BODY_RECEIVED` when no bytes were read) (`§405.3 #2`);
      4. Preserves partial H80 batch attempts/fetched/verified counts on failure (`§405.3 #3`, `§243 III`);
      5. Uses exact `epmc_abstracts` and `localization_incomplete_sources`/`scattering_incomplete_sources` keys + verifies zero silent drops (`§243 II #1`);
      6. Preserves all frozen H80 protein seeds on any window/in-frame overlap with explicit conflict audit (`§243 II #2`);
      7. Reports distinct BMRB units (`n_raw_rows`, `n_unique_pdb_ids`, `n_unique_pdb_bmrb_pairs`) (`§243 III`).
    """
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import card8_gate0a_census_v1_9 as cen

    val_la = cen.validate_local_assets_manifest_v1_0_strict(local_assets_obj)
    val_h80 = cen.validate_historical_80_manifest_v1_0_strict(h80_obj)
    disk_audit = cen.verify_local_assets_on_disk_v1_0(val_la) if verify_disk_assets else {"skipped_synthetic_ut": True}

    buds = manifest_obj["budgets"]
    max_tot_req = int(buds["max_total_requests"])
    max_wall_s = float(buds["max_wall_s"])
    max_h80_req = int(buds.get("max_historical80_requests", 10))
    max_mm_s = float(buds.get("max_mmseqs_wall_s", 1200.0))
    max_cm_s = float(buds.get("max_cmscan_wall_s", 1200.0))
    snap_iso = str(manifest_obj["snapshot_date_iso"])
    cap_iso = str(manifest_obj["authorized_capture_date_iso"])
    run_id = str(manifest_obj["run_id"])
    retrieval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    start_mono = float(clock_fn())
    deadline_mono = start_mono + max_wall_s

    def _rem_wall() -> float:
        return deadline_mono - float(clock_fn())

    t_log: List[Dict[str, Any]] = transport_log_override if transport_log_override is not None else []
    transport: Optional[Any] = None
    transport_init_error: Optional[str] = None
    proxy_hard_stopped: bool = False
    wall_time_exceeded: bool = False
    if transport_override is not None:
        transport = transport_override
    else:
        try:
            transport = cen.make_clash_metadata_transport(
                audit_log=t_log,
                max_total_requests=max_tot_req,
                deadline_mono=deadline_mono,
                proxy_check_fn=(proxy_check_fn if proxy_check_fn is not None else cen.verify_clash_proxy_env),
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
                opener_open_fn=opener_open_fn,
            )
        except Exception as exc:
            transport_init_error = f"{type(exc).__name__}:{exc}"
            if "ERR_CLASH_PROXY" in transport_init_error:
                proxy_hard_stopped = True
            if "ERR_WALL_TIME" in transport_init_error:
                wall_time_exceeded = True

    def _sync_transport_flags() -> None:
        nonlocal proxy_hard_stopped, wall_time_exceeded
        st_tr = getattr(transport, "transport_state", None)
        if isinstance(st_tr, dict):
            if st_tr.get("proxy_failed_error") is not None:
                proxy_hard_stopped = True
            if st_tr.get("wall_exceeded_error") is not None:
                wall_time_exceeded = True
        if _rem_wall() < 0.0:
            wall_time_exceeded = True

    def _network_allowed() -> bool:
        _sync_transport_flags()
        return (transport is not None) and (not proxy_hard_stopped) and (not wall_time_exceeded) and (_rem_wall() > 0.0)

    def _collect_raw_shas(log_start: int) -> List[str]:
        return [
            ev["raw_sha256"]
            for ev in t_log[log_start:]
            if isinstance(ev.get("raw_sha256"), str) and _is_sha256_hex(ev["raw_sha256"])
        ]

    def _payload_sha_from_shas(shas: List[str], fallback_obj: Optional[Any] = None) -> Tuple[Optional[str], str]:
        if shas:
            return hashlib.sha256(_stdlib_canonical_bytes({"response_body_sha256_list": shas})).hexdigest(), "HTTP_RESPONSE_RAW_BYTES_SHA256_LIST"
        if fallback_obj is not None:
            return hashlib.sha256(_stdlib_canonical_bytes(fallback_obj)).hexdigest(), "MOCK_PARSED_CONTENT_DIGEST_NO_HTTP_LOG"
        return None, "NO_RESPONSE_BODY_RECEIVED"

    # Local Step 1: taxonomy_nodes_dmp (respecting single absolute wall deadline!)
    nodes_rec = val_la["assets"]["nodes_dmp"]
    if _rem_wall() <= 0.0:
        wall_time_exceeded = True
        ncbi_parents = {}
        step_nodes = {
            "status": "FAILED", "returncode": 124, "asset_sha256": nodes_rec["sha256"],
            "output_sha256": hashlib.sha256(b"ERR_WALL_TIME_BEFORE_NODES").hexdigest(),
            "error": "ERR_WALL_TIME_BUDGET_EXCEEDED_BEFORE_NODES",
        }
    else:
        try:
            if nodes_lines_override is not None:
                ncbi_parents = cen.parse_ncbi_nodes_lines(nodes_lines_override)
            else:
                with Path(nodes_rec["path"]).open("r", encoding="utf-8", errors="strict") as nf:
                    ncbi_parents = cen.parse_ncbi_nodes_lines(nf)
            step_nodes = {
                "status": "COMPLETED", "returncode": 0, "asset_sha256": nodes_rec["sha256"],
                "output_sha256": hashlib.sha256(_stdlib_canonical_bytes({"n_taxids": len(ncbi_parents), "nodes_sha": nodes_rec["sha256"]})).hexdigest(),
                "n_taxids": len(ncbi_parents),
            }
            _sync_transport_flags()
        except Exception as exc:
            ncbi_parents = {}
            step_nodes = {
                "status": "FAILED", "returncode": 1, "asset_sha256": nodes_rec["sha256"],
                "output_sha256": hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
                "error": str(exc)[:300],
            }

    # Initialize receipts with truthful NO_RESPONSE_BODY_RECEIVED (`payload_sha256 = None`)!
    src_receipts: Dict[str, Dict[str, Any]] = {
        sn: {
            "status": "NOT_QUERIED", "raw_count": 0, "unique_count": 0,
            "response_body_sha256_list": [], "payload_sha256": None,
            "payload_sha256_kind": "NO_RESPONSE_BODY_RECEIVED",
        }
        for sn in REQUIRED_FIVE_SOURCES
    }
    h80_fetch_receipt: Dict[str, Any] = {
        "status": "NOT_QUERIED", "isolated_from_window_denominator_n_tot": True,
        "n_requested": 80, "n_fetched": 0, "unique_keys_sha256": None,
        "n_batches_planned": 2, "n_batches_attempted": 0, "n_batches_aborted_pre_send": 0,
        "n_batches_succeeded": 0, "n_http_attempts": 0, "n_http_attempts_known": True,
        "requests_used": 0, "proxy_hard_stopped": False, "max_requests": max_h80_req,
        "n_entities_expected": val_h80["n_total_historical_protein_entities"],
        "n_entities_verified": 0, "seq_sha_mismatches": [],
        "response_body_sha256_list": [], "payload_sha256": None,
        "payload_sha256_kind": "NO_RESPONSE_BODY_RECEIVED",
    }
    step_ccd = {
        "status": "FAILED", "returncode": 1, "asset_sha256": val_la["assets"]["protenix_ccd"]["sha256"],
        "output_sha256": hashlib.sha256(b"NOT_RUN:CCD").hexdigest(), "error": "NOT_RUN",
    }
    step_mm = {
        "status": "FAILED", "returncode": 1, "asset_sha256": val_la["assets"]["mmseqs_bin"]["sha256"],
        "output_sha256": hashlib.sha256(b"NOT_RUN:MMSEQS").hexdigest(), "error": "NOT_RUN",
    }
    step_cm = {
        "status": "FAILED", "returncode": 1, "asset_sha256": val_la["assets"]["cmscan_bin"]["sha256"],
        "output_sha256": hashlib.sha256(b"NOT_RUN:CMSCAN").hexdigest(), "error": "NOT_RUN",
    }

    sas_index: Optional[Dict[str, Any]] = None
    bmrb_map: Optional[Dict[str, List[str]]] = None
    raw_entries: List[Dict[str, Any]] = []
    source_accounting: Dict[str, Dict[str, Any]] = {}
    per_entry_mod_comp: Dict[str, Dict[str, Any]] = {}
    nonstd_ccd_counts: Dict[str, int] = {}
    entry_prot_entities: Dict[str, List[str]] = {k: list(v) for k, v in val_h80["entry_to_protein_entities"].items()}
    s_edges: List[Tuple[str, str]] = []
    p_edges: List[Tuple[str, str]] = []
    prot_graph_complete: bool = False
    entry_rfams: Dict[str, List[str]] = {}
    rfam_status_by_entry: Dict[str, str] = {}
    short_rna_entries: List[str] = []
    h80_overlap_audit: Dict[str, Any] = {
        "overlap_audit_status": "NOT_EVALUATED_EARLY_ABORT",
        "window_vs_historical80_overlap_ids": [],
        "in_frame_vs_historical80_overlap_ids": [],
        "overlap_entity_conflicts": [],
        "historical80_seeds_preserved": True,
    }

    # Step 2: True first-error early-stop: SASBDB Phase 1 (`GET /codes/molecular_type/rna.json/`) FIRST;
    #         if SASBDB fails -> BMRB & RCSB_SEARCH are NEVER called (`NOT_QUERIED`, 0 window exposure)!
    sas_rna_codes: Optional[List[str]] = None
    sas_rna_meta: Optional[Dict[str, Any]] = None
    sas_shas_phase1: List[str] = []
    early_aux_ok = (step_nodes["status"] == "COMPLETED") and _network_allowed()
    if early_aux_ok:
        lb_sas = len(t_log)
        try:
            sas_rna_codes, sas_rna_meta = cen.fetch_sasbdb_rna_codes(transport)
            sas_shas_phase1 = _collect_raw_shas(lb_sas)
            psha_sas_p1, pkind_sas_p1 = _payload_sha_from_shas(sas_shas_phase1, fallback_obj={"rna_codes": sas_rna_codes, "meta": sas_rna_meta} if transport_override is not None else None)
            n_rna_raw = int(sas_rna_meta["n_raw_rows"])
            n_rna_uniq = int(sas_rna_meta["n_unique_codes"])
            st_sas_p1 = "COMPLETE_ZERO" if n_rna_uniq == 0 else "COMPLETE_HITS"
            src_receipts["SASBDB"] = {
                "status": st_sas_p1, "raw_count": n_rna_raw, "unique_count": n_rna_uniq,
                "sasbdb_retrieval_scope": SASBDB_REQUIRED_SCOPE,
                "exhaustive_all_sasbdb_claimed": False,
                "zero_404_as_empty_heuristic": True,
                "sasbdb_phase2_summaries_status": "NOT_RUN_EARLY_ABORT",
                "n_rna_codes": n_rna_uniq, "rna_codes_format": sas_rna_meta["observed_row_format"],
                "n_rcsb_related_sas_codes": 0, "n_union_codes": n_rna_uniq,
                "n_summaries_planned": 0, "n_summaries_attempted_codes": 0,
                "n_summaries_http_attempts": 0, "n_summaries_http_attempts_known": True,
                "n_summaries_http_status_responses": 0, "n_summaries_bodies_read": 0,
                "n_summaries_partial_body_reads": 0, "n_summaries_read_interrupted_no_prefix": 0,
                "partial_read_prefix_receipts": [],
                "n_summaries_parsed_ok": 0, "n_summaries_fetched": 0,
                "failed_code": None, "failed_code_http_attempted": None, "failed_http_status": None,
                "failed_code_top_keys": [],
                "observed_summary_top_keys_union": [], "parser_schema_modes_seen": [],
                "response_body_sha256_list": sas_shas_phase1, "payload_sha256": psha_sas_p1, "payload_sha256_kind": pkind_sas_p1,
            }
            source_accounting["SASBDB"] = {"raw_count": n_rna_raw, "unique_count": n_rna_uniq}
        except Exception as exc:
            _sync_transport_flags()
            if "ERR_CLASH_PROXY" in str(exc):
                proxy_hard_stopped = True
            if "ERR_WALL_TIME" in str(exc):
                wall_time_exceeded = True
            early_aux_ok = False
            sas_shas_phase1 = _collect_raw_shas(lb_sas)
            psha_sas_p1, pkind_sas_p1 = _payload_sha_from_shas(sas_shas_phase1, fallback_obj=None)
            src_receipts["SASBDB"] = {
                "status": "FAILED", "raw_count": 0, "unique_count": 0,
                "sasbdb_retrieval_scope": SASBDB_REQUIRED_SCOPE,
                "exhaustive_all_sasbdb_claimed": False,
                "zero_404_as_empty_heuristic": True,
                "sasbdb_phase2_summaries_status": "FAILED_PHASE1_RNA_CODES",
                "n_rna_codes": 0, "n_rcsb_related_sas_codes": 0, "n_union_codes": 0,
                "n_summaries_planned": 0, "n_summaries_attempted_codes": 0,
                "n_summaries_http_attempts": 0, "n_summaries_http_attempts_known": True,
                "n_summaries_http_status_responses": 0, "n_summaries_bodies_read": 0,
                "n_summaries_partial_body_reads": 0, "n_summaries_read_interrupted_no_prefix": 0,
                "partial_read_prefix_receipts": [],
                "n_summaries_parsed_ok": 0, "n_summaries_fetched": 0,
                "failed_code": None, "failed_code_http_attempted": None, "failed_http_status": None,
                "failed_code_top_keys": [],
                "observed_summary_top_keys_union": [], "parser_schema_modes_seen": [],
                "response_body_sha256_list": sas_shas_phase1, "payload_sha256": psha_sas_p1, "payload_sha256_kind": pkind_sas_p1,
                "error": str(exc)[:300],
            }
            source_accounting["SASBDB"] = {"raw_count": 0, "unique_count": 0}

    # Only call BMRB if SASBDB succeeded AND proxy/wall budget intact (`§405.3 #1`, `§407.2 #1-#2`)!
    if early_aux_ok and _network_allowed():
        lb_bmrb = len(t_log)
        try:
            bmrb_map, bmrb_units = cen.fetch_bmrb_pdb_mapping_with_counts(transport)
            bmrb_shas = _collect_raw_shas(lb_bmrb)
            psha_bmrb, pkind_bmrb = _payload_sha_from_shas(bmrb_shas, fallback_obj={"map": bmrb_map, "units": bmrb_units} if transport_override is not None else None)
            # Same-unit outer accounting (`#1 §425.2 #1`, `#2 §255 III`): PDB occurrences vs unique PDB IDs!
            n_bmrb_raw = int(bmrb_units["n_raw_pdb_occurrences"])
            n_bmrb_uniq = int(bmrb_units["n_unique_row_pdb_ids"])
            st_bmrb = "COMPLETE_ZERO" if n_bmrb_raw == 0 else "COMPLETE_HITS"
            src_receipts["BMRB"] = {
                "status": st_bmrb, "raw_count": n_bmrb_raw, "unique_count": n_bmrb_uniq,
                "unit_counts": bmrb_units,
                "response_body_sha256_list": bmrb_shas, "payload_sha256": psha_bmrb, "payload_sha256_kind": pkind_bmrb,
            }
            source_accounting["BMRB"] = {"raw_count": n_bmrb_raw, "unique_count": n_bmrb_uniq}
        except Exception as exc:
            _sync_transport_flags()
            if "ERR_CLASH_PROXY" in str(exc):
                proxy_hard_stopped = True
            if "ERR_WALL_TIME" in str(exc):
                wall_time_exceeded = True
            early_aux_ok = False
            bmrb_shas = _collect_raw_shas(lb_bmrb)
            psha_bmrb, pkind_bmrb = _payload_sha_from_shas(bmrb_shas, fallback_obj=None)
            src_receipts["BMRB"] = {
                "status": "FAILED", "raw_count": 0, "unique_count": 0,
                "response_body_sha256_list": bmrb_shas, "payload_sha256": psha_bmrb, "payload_sha256_kind": pkind_bmrb,
                "error": str(exc)[:300],
            }
            source_accounting["BMRB"] = {"raw_count": 0, "unique_count": 0}

    # Step 3: Window RCSB_SEARCH & RCSB_GRAPHQL + isolated H80 (only if local nodes + SASBDB + BMRB succeeded!)
    post_ids: List[str] = []
    search_ok = False
    gql_ok = False
    if early_aux_ok and _network_allowed():
        lb_srch = len(t_log)
        try:
            post_ids, s_meta = cen.fetch_rcsb_post_cutoff_rnp_ids(
                transport, snapshot_date_iso=snap_iso, authorized_capture_date_iso=cap_iso,
            )
            srch_shas = _collect_raw_shas(lb_srch)
            psha_srch, pkind_srch = _payload_sha_from_shas(srch_shas, fallback_obj={"ids": post_ids, "meta": s_meta} if transport_override is not None else None)
            n_post = len(post_ids)
            uk_sha = s_meta["unique_keys_sha256"]
            src_receipts["RCSB_SEARCH"] = {
                "status": s_meta["status"], "raw_count": n_post, "unique_count": n_post,
                "unique_keys_sha256": uk_sha, "pages": s_meta["pages"],
                "response_body_sha256_list": srch_shas, "payload_sha256": psha_srch, "payload_sha256_kind": pkind_srch,
            }
            source_accounting["RCSB_SEARCH"] = {"raw_count": n_post, "unique_count": n_post, "unique_keys_sha256": uk_sha}
            search_ok = True
        except Exception as exc:
            _sync_transport_flags()
            if "ERR_CLASH_PROXY" in str(exc):
                proxy_hard_stopped = True
            if "ERR_WALL_TIME" in str(exc):
                wall_time_exceeded = True
            srch_shas = _collect_raw_shas(lb_srch)
            psha_srch, pkind_srch = _payload_sha_from_shas(srch_shas, fallback_obj=None)
            src_receipts["RCSB_SEARCH"] = {
                "status": "FAILED", "raw_count": 0, "unique_count": 0,
                "response_body_sha256_list": srch_shas, "payload_sha256": psha_srch, "payload_sha256_kind": pkind_srch,
                "error": str(exc)[:300],
            }
            source_accounting["RCSB_SEARCH"] = {"raw_count": 0, "unique_count": 0}

    if search_ok and len(post_ids) == 0:
        # Legitimate empty window (`#1 §407.2 #4`): zero GraphQL calls needed; explicitly tagged EMPTY_WINDOW_NO_REQUESTS!
        raw_entries = []
        empty_uk_sha = cen.sha256_canonical([])
        src_receipts["RCSB_GRAPHQL"] = {
            "status": "COMPLETE_ZERO", "raw_count": 0, "unique_count": 0,
            "unique_keys_sha256": empty_uk_sha,
            "response_body_sha256_list": [], "payload_sha256": None,
            "payload_sha256_kind": "EMPTY_WINDOW_NO_REQUESTS",
        }
        source_accounting["RCSB_GRAPHQL"] = {"raw_count": 0, "unique_count": 0, "unique_keys_sha256": empty_uk_sha}
        gql_ok = True
    elif search_ok and _network_allowed():
        lb_gql = len(t_log)
        try:
            raw_entries = cen.fetch_rcsb_entries_metadata(transport, post_ids, batch_size=50)
            gql_shas = _collect_raw_shas(lb_gql)
            gql_ids = sorted({str(r["entry_id"]).upper() for r in raw_entries})
            gql_uk_sha = cen.sha256_canonical(gql_ids)
            psha_gql, pkind_gql = _payload_sha_from_shas(gql_shas, fallback_obj={"ids": gql_ids, "entries": raw_entries} if transport_override is not None else None)
            st_gql = "COMPLETE_ZERO" if len(gql_ids) == 0 else "COMPLETE_HITS"
            src_receipts["RCSB_GRAPHQL"] = {
                "status": st_gql, "raw_count": len(raw_entries), "unique_count": len(gql_ids),
                "unique_keys_sha256": gql_uk_sha,
                "response_body_sha256_list": gql_shas, "payload_sha256": psha_gql, "payload_sha256_kind": pkind_gql,
            }
            source_accounting["RCSB_GRAPHQL"] = {"raw_count": len(raw_entries), "unique_count": len(gql_ids), "unique_keys_sha256": gql_uk_sha}
            gql_ok = True
        except Exception as exc:
            _sync_transport_flags()
            if "ERR_CLASH_PROXY" in str(exc):
                proxy_hard_stopped = True
            if "ERR_WALL_TIME" in str(exc):
                wall_time_exceeded = True
            raw_entries = []
            gql_shas = _collect_raw_shas(lb_gql)
            psha_gql, pkind_gql = _payload_sha_from_shas(gql_shas, fallback_obj=None)
            src_receipts["RCSB_GRAPHQL"] = {
                "status": "FAILED", "raw_count": 0, "unique_count": 0,
                "response_body_sha256_list": gql_shas, "payload_sha256": psha_gql, "payload_sha256_kind": pkind_gql,
                "error": str(exc)[:300],
            }
            source_accounting["RCSB_GRAPHQL"] = {"raw_count": 0, "unique_count": 0}

    # Step 4: Isolated Historical-80 GraphQL fetch preserving partial/pre-send counts & stopping immediately on proxy/wall abort (`§405.3 #3`, `§407.2 #1-#3`)
    h80_data: Optional[Dict[str, Any]] = None
    if gql_ok and _network_allowed():
        h80_data, h80_fetch_receipt = cen.fetch_rcsb_historical_80_metadata(
            transport, historical_80_validated=val_h80, batch_size=40, max_requests=max_h80_req,
            audit_log=(t_log if transport_override is None else None),
        )
        _sync_transport_flags()
        if h80_fetch_receipt.get("proxy_hard_stopped"):
            proxy_hard_stopped = True
    elif gql_ok:
        _sync_transport_flags()
        if _rem_wall() <= 0.0:
            wall_time_exceeded = True
        h80_fetch_receipt["n_batches_aborted_pre_send"] = h80_fetch_receipt["n_batches_planned"]
        h80_fetch_receipt["proxy_hard_stopped"] = proxy_hard_stopped
        h80_fetch_receipt["batch_error"] = (
            "ABORTED_PRE_SEND_PROXY_HARD_STOPPED" if proxy_hard_stopped else "ABORTED_PRE_SEND_WALL_TIME_EXCEEDED"
        )

    # Step 5: Exact Protenix CCD non-standard monomer heavy-atom accounting (`ba1_ccd_accounting`, respecting single wall deadline!)
    if gql_ok:
        if _rem_wall() <= 0.0:
            wall_time_exceeded = True
            step_ccd = {
                "status": "FAILED", "returncode": 124,
                "asset_sha256": val_la["assets"]["protenix_ccd"]["sha256"],
                "output_sha256": hashlib.sha256(b"ERR_WALL_TIME_BEFORE_CCD").hexdigest(),
                "error": "ERR_WALL_TIME_BUDGET_EXCEEDED_BEFORE_CCD",
            }
        else:
            try:
                needed_ccd: Set[str] = set()
                for r in raw_entries:
                    for ent in (r.get("ba1_polymer_entities") or []):
                        pt = str(ent.get("polymer_type", "")).strip()
                        canon_set = cen.CANONICAL_AA_20 if pt == "polypeptide(L)" else (cen.CANONICAL_RNA_4 if pt == "polyribonucleotide" else frozenset())
                        toks = cen.tokenize_polymer_sequence_strict(ent.get("raw_sequence")) or []
                        for tk in toks:
                            if not (len(tk) == 1 and tk in canon_set):
                                needed_ccd.add(tk)
                if ccd_counts_override is not None:
                    nonstd_ccd_counts = dict(ccd_counts_override)
                else:
                    nonstd_ccd_counts = cen.load_protenix_ccd_heavy_atom_counts(
                        Path(val_la["assets"]["protenix_ccd"]["path"]), needed_ccd,
                    )
                step_ccd = {
                    "status": "COMPLETED", "returncode": 0,
                    "asset_sha256": val_la["assets"]["protenix_ccd"]["sha256"],
                    "output_sha256": hashlib.sha256(_stdlib_canonical_bytes({"needed": sorted(needed_ccd), "resolved": nonstd_ccd_counts})).hexdigest(),
                    "n_nonstd_monomers_needed": len(needed_ccd),
                    "n_nonstd_monomers_resolved": len(nonstd_ccd_counts),
                }
                _sync_transport_flags()
            except Exception as exc:
                step_ccd = {
                    "status": "FAILED", "returncode": 1,
                    "asset_sha256": val_la["assets"]["protenix_ccd"]["sha256"],
                    "output_sha256": hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
                    "error": str(exc)[:300],
                }

    # Step 6: Preliminary frame evaluation + explicit window/in-frame overlap audit against historical_80 (`§243 II #2`)
    h80_id_set = set(val_h80["historical_ids"])
    in_frame_entries: List[Dict[str, Any]] = []
    frame_evaluated: bool = False
    if gql_ok and step_nodes["status"] == "COMPLETED" and step_ccd["status"] == "COMPLETED":
        frame_evaluated = True
        win_ids = {str(r["entry_id"]).upper() for r in raw_entries}
        h80_overlap_audit["overlap_audit_status"] = "EVALUATED"
        h80_overlap_audit["window_vs_historical80_overlap_ids"] = sorted(win_ids & h80_id_set)
        for r in raw_entries:
            el = cen.evaluate_entry_eligibility_frame(
                r, snapshot_date_iso=snap_iso, ncbi_parents=ncbi_parents,
                nonstd_ccd_heavy_atom_counts=nonstd_ccd_counts,
                authorized_capture_date_iso=cap_iso,
            )
            if el["in_frame"]:
                in_frame_entries.append(r)
        h80_overlap_audit["in_frame_vs_historical80_overlap_ids"] = sorted(
            {str(r["entry_id"]).upper() for r in in_frame_entries} & h80_id_set
        )

    # Step 7: Protein S/P graph (`mmseqs_protein_graph`) preserving 100% of verified H80 seeds on overlap (`§243 II #2`)
    if gql_ok and h80_data is not None and h80_fetch_receipt["status"] == "COMPLETE_80":
        all_prot_seqs: Dict[str, str] = dict(h80_data["entity_prot_seq_can"])
        all_uniprots: Dict[str, List[str]] = {k: list(v) for k, v in h80_data["entity_uniprots"].items()}
        all_c30s: Dict[str, List[str]] = {k: list(v) for k, v in h80_data["entity_cluster30s"].items()}
        all_pfams: Dict[str, List[str]] = {k: list(v) for k, v in h80_data["entity_pfams"].items()}
        h80_ek_set = set(all_prot_seqs.keys())
        overlap_conflicts: List[Dict[str, Any]] = []

        for r in in_frame_entries:
            eid = str(r["entry_id"]).upper()
            p_eks: List[str] = []
            for ent in (r.get("ba1_polymer_entities") or []):
                if str(ent.get("polymer_type", "")).strip() == "polypeptide(L)":
                    ek = str(ent["entity_id"]).upper()
                    p_eks.append(ek)
                    seq_cand = (r.get("entity_prot_seq_can") or {}).get(ek) or (ent.get("raw_sequence").strip().upper() if isinstance(ent.get("raw_sequence"), str) else "")
                    if ek in h80_ek_set:
                        if seq_cand and seq_cand != all_prot_seqs[ek]:
                            overlap_conflicts.append({"entry_id": eid, "entity_key": ek, "kind": "H80_SEQ_CONFLICT"})
                    elif seq_cand:
                        all_prot_seqs[ek] = seq_cand
            p_eks_sorted = sorted(set(p_eks))
            if eid in h80_id_set:
                h80_eks = sorted(val_h80["entry_to_protein_entities"][eid])
                if p_eks_sorted != h80_eks:
                    overlap_conflicts.append({"entry_id": eid, "kind": "H80_BA1_ENTITY_SET_DIFF", "h80_entities": h80_eks, "window_ba1_entities": p_eks_sorted})
                # NEVER overwrite H80 seeds: retain union of verified H80 entities and BA1 entities!
                entry_prot_entities[eid] = sorted(set(h80_eks) | set(p_eks_sorted))
            else:
                entry_prot_entities[eid] = p_eks_sorted

            for ek, v in (r.get("entity_uniprots") or {}).items():
                eku = ek.upper()
                all_uniprots[eku] = sorted(set(all_uniprots.get(eku, [])) | set(v))
            for ek, v in (r.get("entity_cluster30s") or {}).items():
                eku = ek.upper()
                all_c30s[eku] = sorted(set(all_c30s.get(eku, [])) | set(v))
            for ek, v in (r.get("entity_pfams") or {}).items():
                eku = ek.upper()
                all_pfams[eku] = sorted(set(all_pfams.get(eku, [])) | set(v))

        h80_overlap_audit["overlap_entity_conflicts"] = overlap_conflicts
        rem_mm = min(max_mm_s, _rem_wall())
        if rem_mm <= 0.0:
            wall_time_exceeded = True
            s_edges, p_edges, prot_graph_complete = [], [], False
            step_mm = {
                "status": "FAILED", "returncode": 124,
                "asset_sha256": val_la["assets"]["mmseqs_bin"]["sha256"],
                "output_sha256": hashlib.sha256(b"ERR_WALL_TIME_BEFORE_MMSEQS").hexdigest(),
                "error": "ERR_WALL_TIME_BUDGET_EXCEEDED_BEFORE_MMSEQS",
            }
        elif mmseqs_runner_override is not None:
            s_edges, p_edges, prot_graph_complete, step_mm = mmseqs_runner_override(
                all_prot_seqs=all_prot_seqs, all_uniprots=all_uniprots,
                all_c30s=all_c30s, all_pfams=all_pfams,
                mmseqs_sha256=val_la["assets"]["mmseqs_bin"]["sha256"],
            )
            _sync_transport_flags()
        else:
            s_edges, p_edges, prot_graph_complete, step_mm = cen.build_protein_sp_edges_and_run_mmseqs(
                all_entity_prot_seqs=all_prot_seqs,
                all_entity_uniprots=all_uniprots,
                all_entity_cluster30s=all_c30s,
                all_entity_pfams=all_pfams,
                mmseqs_bin=Path(val_la["assets"]["mmseqs_bin"]["path"]),
                mmseqs_sha256=val_la["assets"]["mmseqs_bin"]["sha256"],
                work_dir=work_dir,
                timeout_s=rem_mm,
                drop_to_nobody_if_root=False,
            )
            _sync_transport_flags()
        # Any unresolved conflict on an overlapping H80 entry conservatively degrades protein_graph_complete to False!
        if overlap_conflicts:
            prot_graph_complete = False

    # Step 8: Separate RNA Rfam 14.9 (`cmscan_rfam_14_9`) over `in_frame` RNAs obeying remaining wall-time!
    if gql_ok and step_nodes["status"] == "COMPLETED" and step_ccd["status"] == "COMPLETED":
        in_frame_rnas: Dict[str, List[Tuple[str, str]]] = {}
        for r in in_frame_entries:
            eid = str(r["entry_id"]).upper()
            rlist: List[Tuple[str, str]] = []
            for ent in (r.get("ba1_polymer_entities") or []):
                if str(ent.get("polymer_type", "")).strip() == "polyribonucleotide":
                    ek = str(ent["entity_id"]).upper()
                    seq_r = (r.get("entity_rna_seq_can") or {}).get(ek) or str(ent.get("raw_sequence") or "")
                    rlist.append((ek, seq_r))
            in_frame_rnas[eid] = rlist
        rem_cm = min(max_cm_s, _rem_wall())
        if rem_cm <= 0.0:
            wall_time_exceeded = True
            entry_rfams, rfam_status_by_entry, short_rna_entries = {}, {k: "RFAM_NOT_RUN_OR_FAILED" for k in in_frame_rnas}, []
            step_cm = {
                "status": "FAILED", "returncode": 124,
                "asset_sha256": val_la["assets"]["cmscan_bin"]["sha256"],
                "output_sha256": hashlib.sha256(b"ERR_WALL_TIME_BEFORE_CMSCAN").hexdigest(),
                "error": "ERR_WALL_TIME_BUDGET_EXCEEDED_BEFORE_CMSCAN",
            }
        elif cmscan_runner_override is not None:
            entry_rfams, rfam_status_by_entry, short_rna_entries, step_cm = cmscan_runner_override(
                in_frame_rnas=in_frame_rnas, cmscan_sha256=val_la["assets"]["cmscan_bin"]["sha256"],
            )
            _sync_transport_flags()
        else:
            entry_rfams, rfam_status_by_entry, short_rna_entries, step_cm = cen.run_cmscan_rfam_for_in_frame_rnas(
                in_frame_entry_rna_seqs=in_frame_rnas,
                cmscan_bin=Path(val_la["assets"]["cmscan_bin"]["path"]),
                cmscan_sha256=val_la["assets"]["cmscan_bin"]["sha256"],
                rfam_cm_path=Path(val_la["assets"]["rfam_cm_14_9"]["path"]),
                work_dir=work_dir,
                timeout_s=rem_cm,
                drop_to_nobody_if_root=False,
            )
            _sync_transport_flags()

    # Step 9: Two-phase SASBDB summary hydration (Step 9a) + Auxiliary matching (SASBDB + BMRB) & per-`in_frame` EuropePMC
    #         mentions (Step 9b) using EXACT keys `epmc_abstracts` & `localization_incomplete_sources`/`scattering_incomplete_sources`!
    #         Only enter when Step 6 actually evaluated the frame (`frame_evaluated`), so early CCD/wall failure never
    #         falsely labels SASBDB Phase 2 or EuropePMC as complete!
    if frame_evaluated and sas_rna_codes is not None and sas_rna_meta is not None and bmrb_map is not None:
        # Step 9a: Hydrate SASBDB summaries for `{RNA codes} ∪ {valid RCSB pdbx_database_related SASBDB codes}`
        rcsb_related_sas_codes: Set[str] = set()
        sasbdb_unrecognized_related_by_entry: Dict[str, List[str]] = {}
        for r in in_frame_entries:
            eid_r = str(r["entry_id"]).upper()
            for rdb in (r.get("rcsb_related_dbs") or []):
                if isinstance(rdb, dict) and str(rdb.get("db_name") or "").strip().upper() == "SASBDB":
                    cand_c = str(rdb.get("db_id") or "").strip().upper()
                    if cen.SASBDB_CODE_RE.fullmatch(cand_c):
                        rcsb_related_sas_codes.add(cand_c)
                    else:
                        sasbdb_unrecognized_related_by_entry.setdefault(eid_r, []).append(cand_c)

        target_sas_codes = sorted(set(sas_rna_codes) | rcsb_related_sas_codes)
        n_rna_c = len(sas_rna_codes)
        n_rel_c = len(rcsb_related_sas_codes)
        n_uni_c = len(target_sas_codes)
        n_sas_raw_fixed = int(sas_rna_meta["n_raw_rows"]) + n_rel_c
        n_sas_uniq_fixed = n_uni_c
        sas_phase2_failed = False
        if len(in_frame_entries) == 0:
            sas_index = {"status": "COMPLETE", "n_sasbdb_entries": n_rna_c, "by_pdb": {}, "by_uniprot": {}, "by_doi": {}, "by_pmid": {}}
            src_receipts["SASBDB"]["sasbdb_phase2_summaries_status"] = "SKIPPED_ZERO_IN_FRAME"
            src_receipts["SASBDB"]["n_rcsb_related_sas_codes"] = 0
            src_receipts["SASBDB"]["n_union_codes"] = n_rna_c
            src_receipts["SASBDB"]["n_summaries_planned"] = 0
            src_receipts["SASBDB"]["n_summaries_attempted_codes"] = 0
            src_receipts["SASBDB"]["n_summaries_parsed_ok"] = 0
            src_receipts["SASBDB"]["n_summaries_fetched"] = 0
        elif n_uni_c == 0:
            sas_index = {"status": "COMPLETE_ZERO", "n_sasbdb_entries": 0, "by_pdb": {}, "by_uniprot": {}, "by_doi": {}, "by_pmid": {}}
            src_receipts["SASBDB"]["status"] = "COMPLETE_ZERO"
            src_receipts["SASBDB"]["raw_count"] = 0
            src_receipts["SASBDB"]["unique_count"] = 0
            src_receipts["SASBDB"]["sasbdb_phase2_summaries_status"] = "COMPLETE_ZERO_CODES"
            src_receipts["SASBDB"]["n_rcsb_related_sas_codes"] = 0
            src_receipts["SASBDB"]["n_union_codes"] = 0
            src_receipts["SASBDB"]["n_summaries_planned"] = 0
            src_receipts["SASBDB"]["n_summaries_attempted_codes"] = 0
            src_receipts["SASBDB"]["n_summaries_parsed_ok"] = 0
            src_receipts["SASBDB"]["n_summaries_fetched"] = 0
            source_accounting["SASBDB"] = {"raw_count": 0, "unique_count": 0}
        else:
            lb_sas_p2 = len(t_log)
            sas_p2_prog: Dict[str, Any] = {
                "n_summaries_planned": n_uni_c, "n_summaries_attempted_codes": 0,
                "n_summaries_parsed_ok": 0, "n_summaries_fetched": 0,
                "observed_summary_top_keys_union": [], "parser_schema_modes_seen": [],
                "failed_code": None, "failed_code_top_keys": [],
            }
            try:
                sas_index = cen.fetch_sasbdb_summaries_for_codes(
                    transport, target_sas_codes, network_allowed_fn=_network_allowed, progress_out=sas_p2_prog,
                )
                sas_p2_evs = t_log[lb_sas_p2:]
                sas_shas_p2 = _collect_raw_shas(lb_sas_p2)
                all_sas_shas = list(sas_shas_phase1) + list(sas_shas_p2)
                psha_sas_all, pkind_sas_all = _payload_sha_from_shas(
                    all_sas_shas, fallback_obj=sas_index if transport_override is not None else None,
                )
                n_http_att = (len(sas_p2_evs) if transport_override is None else None)
                n_http_stat = (sum(1 for e in sas_p2_evs if e.get("status") is not None) if transport_override is None else None)
                n_bodies_rd = (sum(1 for e in sas_p2_evs if e.get("body_read_status") in ("READ_NONEMPTY", "READ_EMPTY")) if transport_override is None else None)
                n_part_rd = (sum(1 for e in sas_p2_evs if e.get("body_read_status") == "PARTIAL_READ_INTERRUPTED") if transport_override is None else None)
                n_interr_np = (sum(1 for e in sas_p2_evs if e.get("body_read_status") == "HEADERS_RECEIVED_READ_INTERRUPTED") if transport_override is None else None)
                part_recs = (
                    [{"url": e.get("url"), "attempt": e.get("attempt"), "status": e.get("status"), "raw_bytes": e.get("raw_bytes"), "raw_sha256": e.get("raw_sha256")}
                     for e in sas_p2_evs if e.get("body_read_status") == "PARTIAL_READ_INTERRUPTED"]
                    if transport_override is None else []
                )
                n_att_actual = (len({e.get("url") for e in sas_p2_evs if e.get("url")}) if transport_override is None else n_uni_c)
                src_receipts["SASBDB"] = {
                    "status": "COMPLETE_HITS", "raw_count": n_sas_raw_fixed, "unique_count": n_sas_uniq_fixed,
                    "sasbdb_retrieval_scope": SASBDB_REQUIRED_SCOPE,
                    "exhaustive_all_sasbdb_claimed": False,
                    "zero_404_as_empty_heuristic": True,
                    "sasbdb_phase2_summaries_status": "COMPLETE_ALL_SUMMARIES",
                    "n_rna_codes": n_rna_c, "rna_codes_format": sas_rna_meta["observed_row_format"],
                    "n_rcsb_related_sas_codes": n_rel_c, "n_union_codes": n_uni_c,
                    "n_summaries_planned": n_uni_c,
                    "n_summaries_attempted_codes": n_att_actual,
                    "n_summaries_http_attempts": n_http_att,
                    "n_summaries_http_attempts_known": (transport_override is None),
                    "n_summaries_http_status_responses": n_http_stat,
                    "n_summaries_bodies_read": n_bodies_rd,
                    "n_summaries_partial_body_reads": n_part_rd,
                    "n_summaries_read_interrupted_no_prefix": n_interr_np,
                    "partial_read_prefix_receipts": part_recs,
                    "n_summaries_parsed_ok": n_uni_c, "n_summaries_fetched": n_uni_c,
                    "failed_code": None, "failed_code_http_attempted": None, "failed_http_status": None,
                    "failed_code_top_keys": [],
                    "observed_summary_top_keys_union": sas_index["observed_summary_top_keys_union"],
                    "parser_schema_modes_seen": sas_index["parser_schema_modes_seen"],
                    "unrecognized_rcsb_related_sasbdb_entries": sorted(sasbdb_unrecognized_related_by_entry.keys()),
                    "response_body_sha256_list": all_sas_shas, "payload_sha256": psha_sas_all, "payload_sha256_kind": pkind_sas_all,
                }
                source_accounting["SASBDB"] = {"raw_count": n_sas_raw_fixed, "unique_count": n_sas_uniq_fixed}
            except Exception as exc:
                _sync_transport_flags()
                if "ERR_CLASH_PROXY" in str(exc):
                    proxy_hard_stopped = True
                if "ERR_WALL_TIME" in str(exc):
                    wall_time_exceeded = True
                sas_phase2_failed = True
                sas_index = None
                sas_p2_evs = t_log[lb_sas_p2:]
                sas_shas_p2 = _collect_raw_shas(lb_sas_p2)
                all_sas_shas = list(sas_shas_phase1) + list(sas_shas_p2)
                psha_sas_all, pkind_sas_all = _payload_sha_from_shas(all_sas_shas, fallback_obj=None)
                http_known_f = (transport_override is None)
                n_http_att = (len(sas_p2_evs) if http_known_f else None)
                n_http_stat = (sum(1 for e in sas_p2_evs if e.get("status") is not None) if http_known_f else None)
                n_bodies_rd = (sum(1 for e in sas_p2_evs if e.get("body_read_status") in ("READ_NONEMPTY", "READ_EMPTY")) if http_known_f else None)
                n_part_rd = (sum(1 for e in sas_p2_evs if e.get("body_read_status") == "PARTIAL_READ_INTERRUPTED") if http_known_f else None)
                n_interr_np = (sum(1 for e in sas_p2_evs if e.get("body_read_status") == "HEADERS_RECEIVED_READ_INTERRUPTED") if http_known_f else None)
                part_recs = (
                    [{"url": e.get("url"), "attempt": e.get("attempt"), "status": e.get("status"), "raw_bytes": e.get("raw_bytes"), "raw_sha256": e.get("raw_sha256")}
                     for e in sas_p2_evs if e.get("body_read_status") == "PARTIAL_READ_INTERRUPTED"]
                    if http_known_f else []
                )
                att_urls = {e.get("url") for e in sas_p2_evs if e.get("url")} if http_known_f else set()
                n_parsed_c = int(sas_p2_prog["n_summaries_parsed_ok"])
                fc_str = sas_p2_prog["failed_code"]
                fc_url = (f"{cen.SASBDB_SUMMARY_URL_PREFIX}{fc_str}.json/" if isinstance(fc_str, str) and fc_str else None)
                if http_known_f:
                    n_att_c = len(att_urls)
                    fc_http_att: Optional[bool] = bool(fc_url and fc_url in att_urls)
                    fc_evs = [e for e in sas_p2_evs if fc_url and e.get("url") == fc_url]
                    fc_last_st = (fc_evs[-1].get("status") if fc_evs else None)
                    fc_http_st: Optional[int] = (int(fc_last_st) if fc_last_st is not None else None)
                    if n_http_att == 0:
                        p2_st_fail = "ABORTED_PRE_SEND_BEFORE_HTTP"
                    elif n_parsed_c == 0:
                        p2_st_fail = "FAILED_AFTER_SEND_ZERO_PARSED"
                    else:
                        p2_st_fail = "FAILED_PARTIAL"
                else:
                    n_att_c = int(sas_p2_prog["n_summaries_attempted_codes"])
                    fc_http_att = (False if n_att_c == 0 else None)
                    fc_http_st = None
                    if n_att_c == 0:
                        p2_st_fail = "ABORTED_PRE_SEND_NETWORK_DISALLOWED"
                    elif n_parsed_c == 0:
                        p2_st_fail = "FAILED_ZERO_PARSED_HTTP_ATTEMPTS_UNKNOWN"
                    else:
                        p2_st_fail = "FAILED_PARTIAL"
                # Fixed code-set denominator preserved on failure (`#1 §425.2 #3`, `#1 §427.2 #2`, `#1 §429.2`, `#2 §255/#257`)!
                src_receipts["SASBDB"] = {
                    "status": "FAILED", "raw_count": n_sas_raw_fixed, "unique_count": n_sas_uniq_fixed,
                    "sasbdb_retrieval_scope": SASBDB_REQUIRED_SCOPE,
                    "exhaustive_all_sasbdb_claimed": False,
                    "zero_404_as_empty_heuristic": True,
                    "sasbdb_phase2_summaries_status": p2_st_fail,
                    "n_rna_codes": n_rna_c, "rna_codes_format": sas_rna_meta["observed_row_format"],
                    "n_rcsb_related_sas_codes": n_rel_c, "n_union_codes": n_uni_c,
                    "n_summaries_planned": n_uni_c,
                    "n_summaries_attempted_codes": n_att_c,
                    "n_summaries_http_attempts": n_http_att,
                    "n_summaries_http_attempts_known": http_known_f,
                    "n_summaries_http_status_responses": n_http_stat,
                    "n_summaries_bodies_read": n_bodies_rd,
                    "n_summaries_partial_body_reads": n_part_rd,
                    "n_summaries_read_interrupted_no_prefix": n_interr_np,
                    "partial_read_prefix_receipts": part_recs,
                    "n_summaries_parsed_ok": n_parsed_c, "n_summaries_fetched": n_parsed_c,
                    "failed_code": fc_str,
                    "failed_code_http_attempted": fc_http_att,
                    "failed_http_status": fc_http_st,
                    "failed_code_top_keys": list(sas_p2_prog["failed_code_top_keys"]),
                    "observed_summary_top_keys_union": list(sas_p2_prog["observed_summary_top_keys_union"]),
                    "parser_schema_modes_seen": list(sas_p2_prog["parser_schema_modes_seen"]),
                    "unrecognized_rcsb_related_sasbdb_entries": sorted(sasbdb_unrecognized_related_by_entry.keys()),
                    "response_body_sha256_list": all_sas_shas, "payload_sha256": psha_sas_all, "payload_sha256_kind": pkind_sas_all,
                    "error": str(exc)[:300],
                }
                source_accounting["SASBDB"] = {"raw_count": n_sas_raw_fixed, "unique_count": n_sas_uniq_fixed}

        # Step 9b: Per-`in_frame` auxiliary matching & EuropePMC mentions
        lb_epmc = len(t_log)
        epmc_total_raw = 0
        epmc_entry_assoc_fetched = 0
        epmc_fetched_pair_keys: List[List[str]] = []
        epmc_unique_keys: Set[str] = set()
        epmc_any_failed = False
        epmc_any_trunc = False
        epmc_any_attempted = False
        for r in in_frame_entries:
            eid = str(r["entry_id"]).upper()
            r["sasbdb_matches"] = (cen.match_sasbdb_for_entry(r, sas_index) if (sas_index is not None and not sas_phase2_failed) else [])
            r["bmrb_ids"] = list(bmrb_map.get(eid, []))
            base_scat_incomp: List[str] = (["SASBDB"] if (sas_phase2_failed or eid in sasbdb_unrecognized_related_by_entry) else [])
            if not _network_allowed():
                r["epmc_abstracts"] = []
                per_entry_mod_comp[eid] = {
                    "localization_complete": False, "scattering_complete": False,
                    "localization_incomplete_sources": ["EuropePMC"],
                    "scattering_incomplete_sources": sorted(set(base_scat_incomp + ["EuropePMC"])),
                }
                continue
            epmc_any_attempted = True
            try:
                ep_rows, ep_meta = cen.fetch_epmc_mentions_for_pdb(transport, eid, primary_doi=r.get("primary_doi"))
                r["epmc_abstracts"] = ep_rows
                epmc_entry_assoc_fetched += len(ep_rows)
                epmc_total_raw += int(ep_meta["raw_rows_seen"])
                for er in ep_rows:
                    sk_e = str(er["stable_key"])
                    epmc_unique_keys.add(sk_e)
                    epmc_fetched_pair_keys.append([eid, sk_e])
                if ep_meta["complete"]:
                    per_entry_mod_comp[eid] = {
                        "localization_complete": True, "scattering_complete": (len(base_scat_incomp) == 0),
                        "localization_incomplete_sources": [], "scattering_incomplete_sources": sorted(base_scat_incomp),
                    }
                else:
                    epmc_any_trunc = True
                    per_entry_mod_comp[eid] = {
                        "localization_complete": False, "scattering_complete": False,
                        "localization_incomplete_sources": ["EuropePMC"],
                        "scattering_incomplete_sources": sorted(set(base_scat_incomp + ["EuropePMC"])),
                    }
            except Exception as exc:
                _sync_transport_flags()
                if "ERR_CLASH_PROXY" in str(exc):
                    proxy_hard_stopped = True
                epmc_any_failed = True
                r["epmc_abstracts"] = []
                per_entry_mod_comp[eid] = {
                    "localization_complete": False, "scattering_complete": False,
                    "localization_incomplete_sources": ["EuropePMC"],
                    "scattering_incomplete_sources": sorted(set(base_scat_incomp + ["EuropePMC"])),
                }

        epmc_shas = _collect_raw_shas(lb_epmc)
        if len(in_frame_entries) == 0:
            st_epmc = "COMPLETE_ZERO"
            psha_epmc, pkind_epmc = None, "ZERO_IN_FRAME_NO_REQUESTS"
        elif not epmc_any_attempted:
            # Stopped before any EuropePMC request due to mid-run proxy loss or wall deadline (`#1 §407.2 #1-#2`)!
            st_epmc = "NOT_QUERIED"
            psha_epmc, pkind_epmc = None, "NO_RESPONSE_BODY_RECEIVED"
        else:
            if epmc_any_failed or proxy_hard_stopped or wall_time_exceeded:
                st_epmc = "FAILED"
            elif epmc_any_trunc:
                st_epmc = "TRUNCATED_PAGE_CAP"
            else:
                st_epmc = "COMPLETE_ZERO" if len(epmc_unique_keys) == 0 else "COMPLETE_HITS"
            psha_epmc, pkind_epmc = _payload_sha_from_shas(
                epmc_shas, fallback_obj={"keys": sorted(epmc_unique_keys), "assoc": epmc_entry_assoc_fetched} if (transport_override is not None and not epmc_any_failed) else None,
            )
        rc_epmc = max(epmc_total_raw, len(epmc_unique_keys))
        src_receipts["EuropePMC"] = {
            "status": st_epmc, "raw_count": rc_epmc, "unique_count": len(epmc_unique_keys),
            "entry_abstract_associations_fetched": epmc_entry_assoc_fetched,
            "entry_abstract_pairs_sha256": cen.sha256_canonical(sorted(epmc_fetched_pair_keys)),
            "response_body_sha256_list": epmc_shas, "payload_sha256": psha_epmc, "payload_sha256_kind": pkind_epmc,
        }
        source_accounting["EuropePMC"] = {"raw_count": rc_epmc, "unique_count": len(epmc_unique_keys)}

    # Step 10: Deterministic Gate 0A census core
    retrieval_comp_input = {
        "queried_sources": {sn: src_receipts[sn]["status"] for sn in REQUIRED_FIVE_SOURCES},
        "source_accounting": source_accounting,
        "per_entry_modality_complete": per_entry_mod_comp,
    }
    census_payload = cen.run_gate0a_census_core(
        snapshot_date_iso=snap_iso,
        retrieval_utc=retrieval_utc,
        raw_entries=raw_entries,
        retrieval_completeness=retrieval_comp_input,
        ncbi_parents=ncbi_parents,
        historical_entry_ids=val_h80["historical_ids"],
        entry_prot_entities=entry_prot_entities,
        s_entity_edges=s_edges,
        p_entity_edges=p_edges,
        protein_graph_complete=prot_graph_complete,
        cmscan_step_completed=(step_cm["status"] == "COMPLETED"),
        entry_rfam_families=entry_rfams,
        rna_rfam_status_by_entry=rfam_status_by_entry,
        unscreened_short_rna_entries=short_rna_entries,
        nonstd_ccd_heavy_atom_counts=nonstd_ccd_counts,
        authorized_capture_date_iso=cap_iso,
    )

    # Determine exact 4-way run_outcome matching `_verify_live_receipt_before_terminal_pass`
    rcl = census_payload["retrieval_completeness_ledger"]
    r2_b = census_payload["stratified_by_deexposure_rule_R1_to_R4"]["R2"]
    r2_e1_dec = r2_b["unexposed_E1_routing"]["routing_decision"]
    r2_e2_dec = r2_b["unexposed_E2_routing"]["routing_decision"]
    r2_e1_cat = r2_b["unexposed_E1_routing"]["stop_category"]
    r2_e2_cat = r2_b["unexposed_E2_routing"]["stop_category"]
    local_steps = {
        "taxonomy_nodes_dmp": step_nodes,
        "mmseqs_protein_graph": step_mm,
        "cmscan_rfam_14_9": step_cm,
        "ba1_ccd_accounting": step_ccd,
    }
    _sync_transport_flags()
    any_src_fail = (
        any(src_receipts[s]["status"] not in COMPLETE_SOURCE_STATUSES for s in REQUIRED_FIVE_SOURCES)
        or (h80_fetch_receipt["status"] != "COMPLETE_80")
        or (transport_init_error is not None)
        or proxy_hard_stopped
        or wall_time_exceeded
    )
    any_stp_fail = any(local_steps[s]["status"] != "COMPLETED" or local_steps[s]["returncode"] != 0 for s in REQUIRED_LOCAL_STEPS)
    has_contras = bool(
        rcl.get("framework_reconciliation_contradictions")
        or rcl.get("auxiliary_loc_reconciliation_contradictions")
        or rcl.get("auxiliary_scat_reconciliation_contradictions")
        or rcl.get("n_rfam_contradictions", 0) > 0
    )
    ret_or_step_failed = any_src_fail or any_stp_fail or (rcl.get("frame_complete") is not True) or has_contras
    cov_or_graph_incomp = (
        (rcl.get("all_in_frame_e1_aux_complete") is not True)
        or (rcl.get("all_in_frame_e2_aux_complete") is not True)
        or (rcl.get("conflict_graph_complete") is not True)
        or len(rcl.get("missing_per_entry_completeness_ids") or []) > 0
    )
    any_r2_elig = (
        r2_e1_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
        or r2_e2_dec == "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION"
    )
    proven_cats = frozenset({"PROVEN_EMPTY_WITHIN_QUERIED_SCOPE", "PROVEN_FAIL_EXACT_WITNESS"})
    both_proven = (r2_e1_cat in proven_cats) and (r2_e2_cat in proven_cats)
    if ret_or_step_failed:
        run_outcome = "FAILED_RETRIEVAL_OR_LOCAL_STEP"
    elif any_r2_elig and (not cov_or_graph_incomp):
        run_outcome = "COMPLETED_ELIGIBLE_PRELOCK"
    elif (not cov_or_graph_incomp) and both_proven:
        run_outcome = "COMPLETED_PROVEN_SCIENTIFIC_STOP"
    else:
        run_outcome = "COMPLETED_INCOMPLETE_COVERAGE_OR_UNPROVEN_HOLD"

    det_payload = {
        "schema": LIVE_RECEIPT_SCHEMA,
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "local_assets_manifest_sha256": local_assets_sha256,
        "historical_80_manifest_sha256": h80_sha256,
        "snapshot_date_iso": snap_iso,
        "authorized_capture_date_iso": cap_iso,
        "run_outcome": run_outcome,
        "transport_init_error": transport_init_error,
        "proxy_hard_stopped": proxy_hard_stopped,
        "wall_time_exceeded": wall_time_exceeded,
        "primary_r2_e1_routing": r2_e1_dec,
        "primary_r2_e2_routing": r2_e2_dec,
        "source_fetch_receipts": src_receipts,
        "historical_80_fetch_receipt": h80_fetch_receipt,
        "historical_80_overlap_audit": h80_overlap_audit,
        "local_step_receipts": local_steps,
        "census_payload": census_payload,
    }
    out_obj = {
        "deterministic_payload": det_payload,
        "det_payload_sha256": hashlib.sha256(_stdlib_canonical_bytes(det_payload)).hexdigest(),
        "operational_metadata": {
            "utc": retrieval_utc,
            "worker_env": ctrl_env,
            "disk_assets_audit": disk_audit,
            "transport_requests_total": len(t_log),
            "transport_log": t_log,
        },
    }
    _write_immutable_excl_json(out_path, out_obj)
    return 0


def _stdlib_verify_clash_env_and_tcp(*, probe_tcp: bool = True) -> None:
    for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        if os.environ.get(pk) != "http://127.0.0.1:7890":
            raise RuntimeError(f"ERR_LIVE_GATE0A_CLASH_PROXY_REQUIRED:{pk}={os.environ.get(pk)!r}")
    for sk in ("all_proxy", "ALL_PROXY"):
        val = os.environ.get(sk)
        if val is not None and val != "socks5h://127.0.0.1:7891":
            raise RuntimeError(f"ERR_LIVE_GATE0A_BAD_SOCKS_PROXY:{sk}={val!r}")
    allowed_np = frozenset({"localhost", "127.0.0.1", "::1"})
    for nk in ("no_proxy", "NO_PROXY"):
        nv = os.environ.get(nk)
        if nv:
            toks = {t.strip().lower() for t in nv.split(",") if t.strip()}
            if not toks.issubset(allowed_np):
                raise RuntimeError(f"ERR_LIVE_GATE0A_FORBIDDEN_NO_PROXY:{nk}={nv!r}")
    if probe_tcp:
        try:
            with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
                pass
        except OSError as exc:
            raise RuntimeError(f"ERR_LIVE_GATE0A_CLASH_UNREACHABLE:127.0.0.1:7890:{exc}") from exc


def run_live_metadata_only_controller(
    *,
    manifest_path: Path,
    lock_dir: Path,
    out_path: Path,
    annex_path: Path,
    auth_record: str,
    ctrl_env: Dict[str, Any],
    probe_clash_tcp: bool = True,
) -> int:
    """
    Hardened root-to-`nobody` single-shot live metadata-only controller (`#1 §403.3 & §405.3 #5`):
      1. Verifies root `0:0`, non-empty `auth_record`, strict Clash env & local `127.0.0.1:7890` reachability,
         AND checks pre-existing locks / sealed output BEFORE touching any directory permissions (`§405.3 #5`);
      2. Verifies ALL 7 bound `0o444 0:0` files + 3 manifests `0o444 0:0` + dedicated `lock_dir`/`out_json` +
         ALL 10 on-disk local assets BEFORE acquiring `O_CREAT|O_EXCL` `START_LOCK`;
      3. Moves `out_dir` prep and `tmp_work` prep INSIDE `_execute_live_with_terminal_ledger` so even post-lock
         prep errors ALWAYS record `LIVE_GATE0A_FAILURE_RECEIPT.json` + `LIVE_GATE0A_TERMINAL_STATE.json = FAILED_HALTED`!
    """
    if ctrl_env["role"] != "root_controller":
        raise RuntimeError("ERR_LIVE_GATE0A_REQUIRES_ROOT_CONTROLLER")
    if not isinstance(auth_record, str) or len(auth_record.strip()) < 8:
        raise RuntimeError("ERR_LIVE_GATE0A_MISSING_EXPLICIT_AUTH_RECORD")
    _stdlib_verify_clash_env_and_tcp(probe_tcp=probe_clash_tcp)

    res_lock = lock_dir.resolve()
    res_out = out_path.resolve()
    # Check pre-existing locks / sealed out_path BEFORE touching out_dir permissions (`§405.3 #5`)!
    if res_out.exists() or res_out.is_symlink():
        raise RuntimeError(f"ERR_OUT_PATH_ALREADY_EXISTS:{res_out}")
    for lname in (LIVE_START_LOCK_NAME, LIVE_TERMINAL_STATE_NAME, LIVE_FAILURE_RECEIPT_NAME):
        lp = res_lock / lname
        if lp.exists() or lp.is_symlink():
            raise RuntimeError(f"ERR_ONCE_ONLY_LOCK_ALREADY_CONSUMED:{lp}")

    res_lock.mkdir(parents=True, exist_ok=True)
    lc_state = verify_live_preconditions_and_acquire_lock(
        lock_dir=res_lock, out_path=res_out, annex_path=annex_path,
        manifest_path=manifest_path, ctrl_env=ctrl_env,
        require_root_0444_check=True, verify_disk_assets=True, auth_record=auth_record.strip(),
    )

    run_log_path = res_lock / "LIVE_GATE0A_WORKER_RUN.log"
    out_dir = res_out.parent
    tmp_holder: Dict[str, Optional[Path]] = {"tmp_work": None}

    def _spawn_nobody_worker(*, out_path: Path, lc_state: Dict[str, Any]) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chown(out_dir, 65534, 65534)
        os.chmod(out_dir, 0o755)
        tw = Path(tempfile.mkdtemp(prefix="card8_g0a_v1_9_live_"))
        tmp_holder["tmp_work"] = tw
        os.chown(tw, 65534, 65534)
        os.chmod(tw, 0o700)
        worker_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(tw),
            "TMPDIR": str(tw),
            "LC_ALL": "C",
            "PYTHONHASHSEED": "0",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "http_proxy": "http://127.0.0.1:7890",
            "https_proxy": "http://127.0.0.1:7890",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "all_proxy": "socks5h://127.0.0.1:7891",
            "ALL_PROXY": "socks5h://127.0.0.1:7891",
            "no_proxy": "localhost,127.0.0.1,::1",
            "NO_PROXY": "localhost,127.0.0.1,::1",
        }
        cmd = [
            "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--",
            PROTENIX_PY, "-I", "-B", str(Path(__file__).resolve()),
            "--mode", "live_worker",
            "--manifest-json", str(manifest_path.resolve()),
            "--out-json", str(out_path.resolve()),
            "--work-dir", str(tw),
        ]
        # Worker enforces strict `deadline_mono = start_mono + max_wall_s` for ALL fetching & local steps;
        # parent supervisor adds +60s strictly for failure-receipt serialization & cleanup (never fetching, `#1 §407.2 #2`).
        timeout_s = float(lc_state["budgets"]["max_wall_s"]) + 60.0
        try:
            proc = subprocess.run(cmd, shell=False, env=worker_env, capture_output=True, timeout=timeout_s, close_fds=True, check=False)
            log_bytes = b"=== STDOUT ===\n" + proc.stdout + b"\n=== STDERR ===\n" + proc.stderr + b"\n"
            fd_l = os.open(str(run_log_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            try:
                os.write(fd_l, log_bytes)
                os.fsync(fd_l)
            finally:
                os.close(fd_l)
            os.chmod(run_log_path, 0o444)
            return int(proc.returncode)
        except subprocess.TimeoutExpired as exc:
            out_b = exc.stdout if isinstance(exc.stdout, bytes) else (exc.stdout or "").encode("utf-8", errors="replace")
            err_b = exc.stderr if isinstance(exc.stderr, bytes) else (exc.stderr or "").encode("utf-8", errors="replace")
            log_bytes = b"=== TIMEOUT ===\n=== STDOUT ===\n" + out_b + b"\n=== STDERR ===\n" + err_b + b"\n"
            fd_l = os.open(str(run_log_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            try:
                os.write(fd_l, log_bytes)
                os.fsync(fd_l)
            finally:
                os.close(fd_l)
            os.chmod(run_log_path, 0o444)
            return 124

    try:
        rc = _execute_live_with_terminal_ledger(
            out_path=res_out, ctrl_env=ctrl_env, lc_state=lc_state, run_fn=_spawn_nobody_worker,
        )
        return rc
    finally:
        if tmp_holder["tmp_work"] is not None:
            shutil.rmtree(tmp_holder["tmp_work"], ignore_errors=True)
        try:
            if out_dir.is_dir():
                os.chmod(out_dir, 0o555)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Trusted Outer Controller V1.3 for Phase 7 Card #8 Stage III Gate 0A")
    ap.add_argument("--mode", choices=["offline_ut", "live_metadata_only", "live_worker"], required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--annex-md", default=None)
    ap.add_argument("--manifest-json", default=None)
    ap.add_argument("--lock-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--auth-record", default=None)
    args = ap.parse_args()

    ctrl_env = _stdlib_verify_bootstrap_env(args.mode)
    out_path = Path(args.out_json).resolve()
    raw_annex_path = Path(args.annex_md) if args.annex_md is not None else OFFICIAL_ANNEX_PATH

    if args.mode == "offline_ut":
        seccomp_info = _stdlib_install_seccomp_deny()
        return run_offline_ut_suite(out_path, raw_annex_path.resolve(), ctrl_env, seccomp_info)

    if args.mode == "live_worker":
        if ctrl_env["role"] != "unprivileged_nobody":
            raise RuntimeError("ERR_LIVE_WORKER_REQUIRES_UNPRIVILEGED_NOBODY")
        if not args.manifest_json or not args.work_dir:
            raise RuntimeError("ERR_LIVE_WORKER_MISSING_ARGS")
        man_p = Path(args.manifest_json).resolve()
        man_obj = _stdlib_load_json_strict_no_dup(man_p.read_bytes())
        la_p = Path(str(man_obj["local_assets_manifest_path"])).resolve()
        h80_p = Path(str(man_obj["historical_80_manifest_path"])).resolve()
        la_obj = _stdlib_load_json_strict_no_dup(la_p.read_bytes())
        h80_obj = _stdlib_load_json_strict_no_dup(h80_p.read_bytes())
        return execute_live_worker_pipeline(
            manifest_obj=man_obj, manifest_sha256=_stdlib_sha256_file(man_p),
            local_assets_obj=la_obj, local_assets_sha256=_stdlib_sha256_file(la_p),
            h80_obj=h80_obj, h80_sha256=_stdlib_sha256_file(h80_p),
            out_path=out_path, work_dir=Path(args.work_dir).resolve(),
            ctrl_env=ctrl_env, verify_disk_assets=True,
        )

    if not args.manifest_json or not args.lock_dir or not args.auth_record:
        raise RuntimeError("ERR_LIVE_GATE0A_MISSING_MANIFEST_LOCKDIR_OR_AUTH_RECORD")
    return run_live_metadata_only_controller(
        manifest_path=Path(args.manifest_json),
        lock_dir=Path(args.lock_dir),
        out_path=out_path,
        annex_path=raw_annex_path,
        auth_record=args.auth_record,
        ctrl_env=ctrl_env,
    )


if __name__ == "__main__":
    raise SystemExit(main())

