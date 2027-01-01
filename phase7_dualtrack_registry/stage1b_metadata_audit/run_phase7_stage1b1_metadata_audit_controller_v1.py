#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Trusted Controller for Offline Pure-CPU Metadata Audit (`run_phase7_stage1b1_metadata_audit_controller_v1.py`).

Pure-stdlib trusted controller implementing the exact `Codex #1 s461.3` single-shot ledger contract:
- Parent-exclusive `--ledger-dir` (`0700 0:0` when root) with atomic `O_CREAT | O_EXCL` one-shot
  `claim_<run_id>.json` written BEFORE creating `--output-dir` or spawning any child process
  (repeat or concurrent identical `run_id` fails immediately with `ERR_RUN_ID_ALREADY_CLAIMED`,
  zero child spawned).
- Freshly created `--output-dir` (MUST NOT pre-exist; owned by `nobody:nobody (65534:65534)` when
  root; existing directories are NEVER mutated).
- Verifies frozen `dualtrack_registry_v3.py` SHA-256 (`577628c0...`) and pinned worker SHA-256.
- Spawns unprivileged `nobody (65534:65534, groups=[])` child under pinned `protenix` Python
  `-I -B` (plus `-O` when optimized), `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`,
  `close_fds=True`, `start_new_session=True`. Preserves proxy environment variables untouched.
- Performs DEEP parent-side independent verification of `worker_report.json` (recomputed
  `deterministic_payload_sha256`, exact 5-partition entry/component/enrolled conservation,
  exact `H80` protein & RNA-Rfam denominator conservation, `STOP_AT_ADAPTER` enforcement under
  incomplete `H80`, V3 SHA-256 binding, `eacces_confirmed == True`, zero contradictions/failures).
  NEVER accepts `rc=0` alone!
- On timeout: kills entire child process group (`SIGKILL`), records terminal `TIMEOUT_KILLED`
  ledger, zero auto-retry, non-zero exit (`124`).
- ZERO `ast.Assert` statements and ZERO banned network/GPU imports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REGISTRY_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(REGISTRY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROTENIX_PY = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/"
    "miniconda/envs/protenix/bin/python"
)
WORKER_PATH = THIS_DIR / "phase7_stage1b1_metadata_audit_worker_v1.py"
FROZEN_REGISTRY_V3_PATH = REGISTRY_DIR / "dualtrack_registry_v3.py"
EXPECTED_REGISTRY_V3_SHA256 = (
    "577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b"
)
VAULT_EACCES_PROBE_PATH = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase7_card8_sparse_loc_scattering/gate0b_official_private_vault_v7"
)

NOBODY_UID = 65534
NOBODY_GID = 65534
LOCKED_TOKEN_CAP = 1024
PARTITIONS_ORDER = ("A_DEV", "B_DEV", "B_TEST", "A_TEST", "QUARANTINED")

CLAIM_SCHEMA = "phase7_stage1b1_controller_claim_v1"
LEDGER_SCHEMA = "phase7_stage1b1_controller_terminal_ledger_v1"
WORKER_REPORT_SCHEMA = "phase7_stage1b1_metadata_audit_report_v1"
WORKER_REPORT_FILENAME = "worker_report.json"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{3,128}$")

FORBIDDEN_DETERMINISTIC_KEYS = frozenset(
    {
        "generated_at_utc",
        "timestamp",
        "pid",
        "hostname",
        "elapsed_ms",
        "wall_s",
        "cwd",
        "argv",
        "operational_metadata",
        "sys_flags",
        "python_hash_seed_env",
        "python_hash_seed_env_effective",
        "python_hash_seed_ignored_due_to_isolated_mode",
        "eacces_probe",
        "tool_execution_receipts",
    }
)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value) is not None


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _check_regular_non_symlink(path: Path, label: str) -> os.stat_result:
    try:
        st = os.lstat(str(path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_{label}:{path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN_{label}:{path}")
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_NOT_REGULAR_FILE_{label}:{path}")
    return st


def _write_excl_json(path: Path, obj: Dict[str, Any], mode: int = 0o600) -> str:
    raw = (
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        os.fchmod(fd, mode)
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    return hashlib.sha256(raw).hexdigest()


def _prepare_and_verify_ledger_dir(ledger_dir: Path, caller_euid: int) -> Path:
    """Create/verify parent-exclusive ledger directory (`0700 0:0` when root, non-symlink)."""
    if os.path.lexists(str(ledger_dir)):
        st = os.lstat(str(ledger_dir))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"ERR_LEDGER_DIR_INVALID_TYPE:{ledger_dir}")
    else:
        ledger_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(str(ledger_dir), 0o700)
        except FileExistsError:
            pass
        st = os.lstat(str(ledger_dir))
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"ERR_LEDGER_DIR_INVALID_TYPE:{ledger_dir}")

    os.chmod(str(ledger_dir), 0o700)
    st = os.lstat(str(ledger_dir))
    if (st.st_mode & 0o777) != 0o700:
        raise RuntimeError(
            f"ERR_LEDGER_DIR_INSECURE_MODE:{ledger_dir}:mode={oct(st.st_mode & 0o777)}"
        )
    if caller_euid == 0 and (st.st_uid != 0 or st.st_gid != 0):
        raise RuntimeError(
            f"ERR_LEDGER_DIR_NOT_ROOT_OWNED:{ledger_dir}:uid={st.st_uid},gid={st.st_gid}"
        )
    if caller_euid != 0 and st.st_uid != caller_euid:
        raise RuntimeError(
            f"ERR_LEDGER_DIR_NOT_CALLER_OWNED:{ledger_dir}:uid={st.st_uid},caller={caller_euid}"
        )
    return ledger_dir.resolve()


def _check_no_forbidden_keys(obj: Any, errors: List[str], path: str = "deterministic_payload") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in FORBIDDEN_DETERMINISTIC_KEYS:
                errors.append(f"FORBIDDEN_DETERMINISTIC_KEY:{path}.{k}")
            _check_no_forbidden_keys(v, errors, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_keys(item, errors, f"{path}[{idx}]")


def verify_worker_report_deep(
    report_path: Path,
    *,
    expected_mode: str,
    expected_run_id: str,
    expected_registry_v3_sha256: str,
    require_eacces_confirmed: bool,
    require_nobody_child_identity: bool,
) -> Tuple[bool, List[str], Optional[str], Optional[str]]:
    """
    Deep parent-side independent verification of `worker_report.json`.
    NEVER accepts child `rc=0` alone!

    Returns:
        (passed, errors, report_sha256, deterministic_payload_sha256)
    """
    errors: List[str] = []
    try:
        _check_regular_non_symlink(report_path, "WORKER_REPORT")
    except RuntimeError as exc:
        return False, [str(exc)], None, None

    report_sha = sha256_file(report_path)
    try:
        raw_text = report_path.read_text(encoding="utf-8")
        report = json.loads(raw_text)
    except Exception as exc:
        return False, [f"ERR_REPORT_JSON_PARSE:{exc}"], report_sha, None

    if not isinstance(report, Mapping):
        return False, ["ERR_REPORT_NOT_MAPPING"], report_sha, None

    expected_top_keys = {"deterministic_payload", "deterministic_payload_sha256", "operational_metadata"}
    if set(report.keys()) != expected_top_keys:
        errors.append(
            f"ERR_REPORT_TOP_KEYS_MISMATCH:actual={sorted(report.keys())}"
        )
        return False, errors, report_sha, None

    det = report["deterministic_payload"]
    claimed_sha = report["deterministic_payload_sha256"]
    op = report["operational_metadata"]

    if not isinstance(det, Mapping) or not isinstance(op, Mapping):
        errors.append("ERR_REPORT_SECTIONS_NOT_MAPPINGS")
        return False, errors, report_sha, None

    # 1. Independently recompute deterministic_payload_sha256
    try:
        recomputed_sha = canonical_json_sha256(det)
    except Exception as exc:
        errors.append(f"ERR_DETERMINISTIC_PAYLOAD_SERIALIZE:{exc}")
        return False, errors, report_sha, None

    if not is_sha256_hex(claimed_sha) or claimed_sha != recomputed_sha:
        errors.append(
            f"ERR_DETERMINISTIC_SHA_MISMATCH:claimed={claimed_sha!r},recomputed={recomputed_sha}"
        )

    # 2. Scan for forbidden operational keys inside deterministic_payload
    _check_no_forbidden_keys(det, errors)

    # 3. Core schema, mode, verdict, and V3 SHA binding
    if det.get("schema") != WORKER_REPORT_SCHEMA:
        errors.append(f"ERR_REPORT_SCHEMA_MISMATCH:{det.get('schema')!r}")
    if det.get("mode") != expected_mode:
        errors.append(f"ERR_REPORT_MODE_MISMATCH:actual={det.get('mode')!r},expected={expected_mode!r}")
    if det.get("audit_verdict") != "AUDIT_PASS_CLEAN":
        errors.append(f"ERR_AUDIT_VERDICT_NOT_CLEAN:{det.get('audit_verdict')!r}")
    if det.get("registry_v3_sha256") != expected_registry_v3_sha256:
        errors.append(
            f"ERR_REGISTRY_V3_SHA_MISMATCH:report={det.get('registry_v3_sha256')!r},"
            f"expected={expected_registry_v3_sha256!r}"
        )
    if not is_sha256_hex(det.get("registry_v3_deterministic_payload_sha256")):
        errors.append("ERR_INVALID_V3_DET_SHA")

    # 4. Exact 5-partition conservation at entry, component, and enrolled levels
    pc = det.get("partition_conservation")
    if not isinstance(pc, Mapping):
        errors.append("ERR_MISSING_PARTITION_CONSERVATION")
    else:
        entry_lvl = pc.get("entry_level")
        comp_lvl = pc.get("component_level")
        enr_lvl = pc.get("enrolled_representative_level")

        total_entries: Optional[int] = None
        total_components: Optional[int] = None

        if not isinstance(entry_lvl, Mapping) or not isinstance(entry_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_ENTRY_LEVEL_CONSERVATION")
        else:
            eb = entry_lvl["by_partition"]
            if set(eb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_ENTRY_PARTITIONS_SET:{sorted(eb.keys())}")
            elif not all(_is_nonneg_int(eb[p]) for p in PARTITIONS_ORDER):
                errors.append("ERR_ENTRY_PARTITION_NONINT")
            elif not _is_nonneg_int(entry_lvl.get("total_entries")):
                errors.append("ERR_TOTAL_ENTRIES_NONINT")
            else:
                total_entries = int(entry_lvl["total_entries"])
                if sum(int(eb[p]) for p in PARTITIONS_ORDER) != total_entries:
                    errors.append(
                        f"ERR_ENTRY_CONSERVATION_SUM_MISMATCH:sum={sum(int(eb[p]) for p in PARTITIONS_ORDER)},total={total_entries}"
                    )

        if not isinstance(comp_lvl, Mapping) or not isinstance(comp_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_COMPONENT_LEVEL_CONSERVATION")
        else:
            cb = comp_lvl["by_partition"]
            if set(cb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_COMPONENT_PARTITIONS_SET:{sorted(cb.keys())}")
            elif not all(_is_nonneg_int(cb[p]) for p in PARTITIONS_ORDER):
                errors.append("ERR_COMPONENT_PARTITION_NONINT")
            elif not _is_nonneg_int(comp_lvl.get("total_components")):
                errors.append("ERR_TOTAL_COMPONENTS_NONINT")
            else:
                total_components = int(comp_lvl["total_components"])
                if sum(int(cb[p]) for p in PARTITIONS_ORDER) != total_components:
                    errors.append(
                        f"ERR_COMPONENT_CONSERVATION_SUM_MISMATCH:sum={sum(int(cb[p]) for p in PARTITIONS_ORDER)},total={total_components}"
                    )

        if not isinstance(enr_lvl, Mapping) or not isinstance(enr_lvl.get("by_partition"), Mapping):
            errors.append("ERR_MISSING_ENROLLED_LEVEL_CONSERVATION")
        else:
            if enr_lvl.get("token_cap") != LOCKED_TOKEN_CAP:
                errors.append(f"ERR_TOKEN_CAP_MISMATCH:{enr_lvl.get('token_cap')!r}")
            enb = enr_lvl["by_partition"]
            if set(enb.keys()) != set(PARTITIONS_ORDER):
                errors.append(f"ERR_ENROLLED_PARTITIONS_SET:{sorted(enb.keys())}")
            else:
                enr_sum = 0
                ovc_sum = 0
                q_sum = 0
                for p in PARTITIONS_ORDER:
                    prow = enb.get(p)
                    if not isinstance(prow, Mapping):
                        errors.append(f"ERR_ENROLLED_PARTITION_NOT_MAPPING:{p}")
                        continue
                    ec = prow.get("enrolled_components_count")
                    oc = prow.get("not_enrolled_over_token_cap_components_count")
                    qc = prow.get("quarantined_components_count")
                    reps = prow.get("enrolled_representative_entry_ids")
                    if not (_is_nonneg_int(ec) and _is_nonneg_int(oc) and _is_nonneg_int(qc)):
                        errors.append(f"ERR_ENROLLED_COUNTS_NONINT:{p}")
                        continue
                    if not isinstance(reps, list) or len(reps) != ec:
                        errors.append(f"ERR_ENROLLED_REPS_LEN_MISMATCH:{p}")
                    if p == "QUARANTINED" and ec != 0:
                        errors.append("ERR_QUARANTINED_HAS_ENROLLED_COMPONENTS")
                    if isinstance(comp_lvl, Mapping) and isinstance(comp_lvl.get("by_partition"), Mapping):
                        if p in comp_lvl["by_partition"] and _is_nonneg_int(comp_lvl["by_partition"][p]):
                            if ec + oc + qc != int(comp_lvl["by_partition"][p]):
                                errors.append(f"ERR_PARTITION_ENROLLED_SPLIT_MISMATCH:{p}")
                    enr_sum += int(ec)
                    ovc_sum += int(oc)
                    q_sum += int(qc)
                if enr_lvl.get("total_enrolled_components") != enr_sum:
                    errors.append("ERR_TOTAL_ENROLLED_SUM_MISMATCH")
                if enr_lvl.get("total_over_cap_components") != ovc_sum:
                    errors.append("ERR_TOTAL_OVERCAP_SUM_MISMATCH")
                if enr_lvl.get("total_quarantined_components") != q_sum:
                    errors.append("ERR_TOTAL_QUARANTINED_SUM_MISMATCH")
                if total_components is not None and (enr_sum + ovc_sum + q_sum) != total_components:
                    errors.append(
                        f"ERR_ENROLLED_TOTAL_COMPONENT_CONSERVATION:{enr_sum}+{ovc_sum}+{q_sum}!={total_components}"
                    )

    # 5. Exact H80 Protein & RNA-Rfam denominator conservation + STOP_AT_ADAPTER rule check
    h80 = det.get("h80_reconciliation")
    gap_m = det.get("stage1b2_gap_manifest")
    tb_adm = det.get("track_b_pretest_admissibility")
    ta_disc = det.get("track_a_exposure_disclosure")
    cand_aud = det.get("candidate_screening_audit")

    if not isinstance(h80, Mapping):
        errors.append("ERR_MISSING_H80_RECONCILIATION")
    else:
        n_h80 = h80.get("total_h80_items")
        if not _is_nonneg_int(n_h80) or n_h80 == 0:
            errors.append(f"ERR_INVALID_H80_TOTAL:{n_h80!r}")
        if expected_mode == "live-offline" and n_h80 != 80:
            errors.append(f"ERR_LIVE_H80_TOTAL_NOT_80:{n_h80!r}")
        if h80.get("contradiction_count") != 0:
            errors.append(f"ERR_H80_CONTRADICTIONS_NONZERO:{h80.get('contradiction_count')!r}")
        if h80.get("tool_execution_failure_count") != 0:
            errors.append(f"ERR_H80_TOOL_FAILURES_NONZERO:{h80.get('tool_execution_failure_count')!r}")

        for mod_key in ("h80_protein", "h80_rna_rfam"):
            mblock = h80.get(mod_key)
            if not isinstance(mblock, Mapping):
                errors.append(f"ERR_MISSING_{mod_key.upper()}")
                continue
            ass = mblock.get("assessed_count")
            unr = mblock.get("unresolved_count")
            tot = mblock.get("total_count")
            sc = mblock.get("entry_status_counts")
            if not (_is_nonneg_int(ass) and _is_nonneg_int(unr) and _is_nonneg_int(tot)):
                errors.append(f"ERR_NONINT_COUNTS_{mod_key.upper()}")
                continue
            if tot != n_h80:
                errors.append(f"ERR_TOTAL_MISMATCH_{mod_key.upper()}:{tot}!={n_h80}")
            if ass + unr != tot:
                errors.append(f"ERR_DENOM_CONSERVATION_{mod_key.upper()}:{ass}+{unr}!={tot}")
            if not isinstance(sc, Mapping) or not all(_is_nonneg_int(v) for v in sc.values()):
                errors.append(f"ERR_STATUS_COUNTS_INVALID_{mod_key.upper()}")
            elif sum(int(v) for v in sc.values()) != tot:
                errors.append(
                    f"ERR_STATUS_COUNTS_SUM_{mod_key.upper()}:{sum(int(v) for v in sc.values())}!={tot}"
                )

        # Cross-check H80 RNA-Rfam gaps & Track B STOP_AT_ADAPTER & Track A disclosure
        rna_block = h80.get("h80_rna_rfam")
        if isinstance(rna_block, Mapping) and isinstance(gap_m, Mapping):
            rna_gaps = gap_m.get("h80_rna_rfam_gaps")
            if not isinstance(rna_gaps, Mapping) or not isinstance(
                rna_gaps.get("all_unresolved_h80_rna_ids"), list
            ):
                errors.append("ERR_MISSING_STAGE1B2_GAP_MANIFEST_RNA_IDS")
            elif len(rna_gaps["all_unresolved_h80_rna_ids"]) != rna_block.get("unresolved_count"):
                errors.append(
                    f"ERR_GAP_MANIFEST_RNA_COUNT_MISMATCH:"
                    f"{len(rna_gaps['all_unresolved_h80_rna_ids'])}!={rna_block.get('unresolved_count')}"
                )
            if rna_block.get("effective_coverage") != "COMPLETE":
                if not isinstance(tb_adm, Mapping):
                    errors.append("ERR_MISSING_TRACK_B_ADMISSIBILITY")
                else:
                    if tb_adm.get("pretest_adapter_status") != "STOP_AT_ADAPTER":
                        errors.append("ERR_INCOMPLETE_H80_MUST_STOP_AT_ADAPTER")
                    if tb_adm.get("b_dev_admissible_components_count") != 0:
                        errors.append("ERR_INCOMPLETE_H80_B_DEV_NONZERO")
                    if tb_adm.get("b_test_admissible_components_count") != 0:
                        errors.append("ERR_INCOMPLETE_H80_B_TEST_NONZERO")
                    if tb_adm.get("track_a_borrowing_permitted") is not False:
                        errors.append("ERR_TRACK_A_BORROWING_NOT_FALSE")
                if isinstance(pc, Mapping) and isinstance(pc.get("component_level"), Mapping):
                    cb = pc["component_level"].get("by_partition", {})
                    if cb.get("B_DEV", 0) != 0 or cb.get("B_TEST", 0) != 0:
                        errors.append("ERR_INCOMPLETE_H80_PARTITION_B_NONZERO")
                if not isinstance(ta_disc, Mapping) or ta_disc.get(
                    "confirmatory_rna_independence_claim_permitted"
                ) is not False:
                    errors.append("ERR_INCOMPLETE_H80_A_TEST_CONFIRMATORY_NOT_FALSE")

    if not isinstance(cand_aud, Mapping):
        errors.append("ERR_MISSING_CANDIDATE_SCREENING_AUDIT")
    else:
        if cand_aud.get("contradiction_count") != 0:
            errors.append(f"ERR_CANDIDATE_CONTRADICTIONS_NONZERO:{cand_aud.get('contradiction_count')!r}")
        if cand_aud.get("tool_execution_failure_count") != 0:
            errors.append(
                f"ERR_CANDIDATE_TOOL_FAILURES_NONZERO:{cand_aud.get('tool_execution_failure_count')!r}"
            )

    # 6. Operational checks: run_id, zero-GPU env, child nobody identity, kernel EACCES
    if op.get("run_id") != expected_run_id:
        errors.append(f"ERR_OP_RUN_ID_MISMATCH:actual={op.get('run_id')!r},expected={expected_run_id!r}")
    if op.get("cuda_visible_devices") != "":
        errors.append(f"ERR_OP_CUDA_VISIBLE_DEVICES_NOT_EMPTY:{op.get('cuda_visible_devices')!r}")

    if require_nobody_child_identity:
        ident = op.get("identity")
        if not isinstance(ident, Mapping):
            errors.append("ERR_OP_MISSING_IDENTITY")
        else:
            if (
                ident.get("uid") != NOBODY_UID
                or ident.get("euid") != NOBODY_UID
                or ident.get("gid") != NOBODY_GID
                or ident.get("egid") != NOBODY_GID
                or ident.get("groups") != []
            ):
                errors.append(f"ERR_OP_CHILD_NOT_NOBODY:{dict(ident)}")

    if require_eacces_confirmed:
        ep = op.get("eacces_probe")
        if not isinstance(ep, Mapping) or ep.get("eacces_confirmed") is not True:
            errors.append(
                f"ERR_OP_EACCES_NOT_CONFIRMED:{ep.get('reason') if isinstance(ep, Mapping) else None!r}"
            )

    return len(errors) == 0, errors, report_sha, recomputed_sha


def _build_child_env() -> Dict[str, str]:
    """Build deterministic pure-CPU offline env while preserving proxy variables untouched."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def run_controller(args: argparse.Namespace) -> Tuple[int, Dict[str, Any]]:
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable},expected={PROTENIX_PY}"
        )
    if not isinstance(args.run_id, str) or _RUN_ID_RE.fullmatch(args.run_id) is None:
        raise RuntimeError(f"ERR_INVALID_RUN_ID:{args.run_id!r}")

    _check_regular_non_symlink(Path(__file__), "CONTROLLER")
    _check_regular_non_symlink(FROZEN_REGISTRY_V3_PATH, "DUALTRACK_REGISTRY_V3")
    reg_v3_sha = sha256_file(FROZEN_REGISTRY_V3_PATH)
    if reg_v3_sha != args.expected_registry_v3_sha256:
        raise RuntimeError(
            f"ERR_REGISTRY_V3_SHA_MISMATCH:actual={reg_v3_sha},"
            f"expected={args.expected_registry_v3_sha256}"
        )

    if args.worker_script:
        if args.mode == "live-offline":
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_WORKER_SCRIPT")
        worker_path = Path(args.worker_script).resolve()
    else:
        worker_path = WORKER_PATH.resolve()

    _check_regular_non_symlink(worker_path, "WORKER")
    controller_sha = sha256_file(Path(__file__).resolve())
    worker_sha = sha256_file(worker_path)

    if args.expected_worker_sha256 is not None:
        if not is_sha256_hex(args.expected_worker_sha256):
            raise RuntimeError(
                f"ERR_INVALID_EXPECTED_WORKER_SHA:{args.expected_worker_sha256!r}"
            )
        if worker_sha != args.expected_worker_sha256:
            raise RuntimeError(
                f"ERR_WORKER_SHA_MISMATCH:actual={worker_sha},expected={args.expected_worker_sha256}"
            )

    if args.mode == "live-offline":
        if args.synthetic_bundle:
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_BUNDLE")
        if not args.authorization_receipt:
            raise RuntimeError("ERR_LIVE_MODE_MISSING_AUTHORIZATION_RECEIPT")
        if not args.whitelist_manifest or not args.tools_manifest:
            raise RuntimeError("ERR_LIVE_MODE_REQUIRES_WHITELIST_AND_TOOLS_MANIFESTS")
        _check_regular_non_symlink(Path(args.authorization_receipt), "AUTHORIZATION_RECEIPT")
        if Path(args.vault_probe_path).resolve() != VAULT_EACCES_PROBE_PATH.resolve():
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_VAULT_PROBE_PATH")

    caller_uid = os.getuid()
    caller_euid = os.geteuid()
    caller_gid = os.getgid()
    caller_egid = os.getegid()
    caller_groups = sorted(os.getgroups())

    use_nobody_drop = False
    child_is_nobody = False
    if caller_euid == 0:
        use_nobody_drop = True
        child_is_nobody = True
        privilege_mode = "root_dropped_to_nobody_65534"
    elif (
        (caller_uid, caller_euid, caller_gid, caller_egid)
        == (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID)
        and caller_groups == []
    ):
        child_is_nobody = True
        privilege_mode = "already_unprivileged_nobody_65534"
    elif args.mode == "synthetic-gate0":
        privilege_mode = "non_root_synthetic_gate0"
    else:
        raise RuntimeError(
            f"ERR_LIVE_MODE_REQUIRES_ROOT_OR_NOBODY:"
            f"uid={caller_uid},euid={caller_euid},gid={caller_gid},egid={caller_egid},groups={caller_groups}"
        )

    # Prepare parent-exclusive ledger directory (`0700 0:0` when root)
    ledger_dir = _prepare_and_verify_ledger_dir(Path(args.ledger_dir), caller_euid)
    out_dir_raw = Path(args.output_dir)
    out_dir_norm = Path(os.path.normpath(os.path.abspath(str(out_dir_raw))))

    # Enforce strict separation between ledger_dir and output_dir
    try:
        out_dir_norm.relative_to(ledger_dir)
        raise RuntimeError("ERR_OUTPUT_DIR_INSIDE_LEDGER_DIR")
    except ValueError:
        pass
    try:
        ledger_dir.relative_to(out_dir_norm)
        raise RuntimeError("ERR_LEDGER_DIR_INSIDE_OUTPUT_DIR")
    except ValueError:
        pass

    # STEP 1 (ATOMIC ONE-SHOT CLAIM BEFORE CREATING OUTPUT DIR OR SPAWNING CHILD!)
    claim_path = ledger_dir / f"claim_{args.run_id}.json"
    terminal_ledger_path = ledger_dir / f"ledger_{args.run_id}.json"
    claim_payload = {
        "schema": CLAIM_SCHEMA,
        "run_id": args.run_id,
        "mode": args.mode,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_pid": os.getpid(),
        "hostname": platform.node(),
        "controller_sha256": controller_sha,
        "worker_sha256": worker_sha,
        "registry_v3_sha256": reg_v3_sha,
        "output_dir": str(out_dir_norm),
        "ledger_dir": str(ledger_dir),
        "privilege_mode": privilege_mode,
        "zero_auto_retry": True,
    }
    try:
        claim_sha = _write_excl_json(claim_path, claim_payload, mode=0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"ERR_RUN_ID_ALREADY_CLAIMED:run_id={args.run_id}:claim={claim_path}"
        ) from exc

    # STEP 2 (FRESH OUTPUT DIR — MUST NOT PRE-EXIST, NEVER MUTATES EXISTING DIR!)
    if os.path.lexists(str(out_dir_norm)):
        fail_ledger = {
            "schema": LEDGER_SCHEMA,
            "run_id": args.run_id,
            "mode": args.mode,
            "terminal_status": "OUTPUT_DIR_ALREADY_EXISTS",
            "claim_sha256": claim_sha,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "child_spawned": False,
            "zero_auto_retry": True,
            "output_dir": str(out_dir_norm),
            "verification_errors": [f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir_norm}"],
        }
        _write_excl_json(terminal_ledger_path, fail_ledger, mode=0o600)
        return 2, fail_ledger

    out_dir_norm.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(str(out_dir_norm), 0o755)
    except FileExistsError:
        fail_ledger = {
            "schema": LEDGER_SCHEMA,
            "run_id": args.run_id,
            "mode": args.mode,
            "terminal_status": "OUTPUT_DIR_ALREADY_EXISTS",
            "claim_sha256": claim_sha,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "child_spawned": False,
            "zero_auto_retry": True,
            "output_dir": str(out_dir_norm),
            "verification_errors": [f"ERR_OUTPUT_DIR_ALREADY_EXISTS:{out_dir_norm}"],
        }
        _write_excl_json(terminal_ledger_path, fail_ledger, mode=0o600)
        return 2, fail_ledger

    if use_nobody_drop:
        os.chown(str(out_dir_norm), NOBODY_UID, NOBODY_GID)
        os.chmod(str(out_dir_norm), 0o755)

    worker_report_path = out_dir_norm / WORKER_REPORT_FILENAME

    # STEP 3 (SPAWN ISOLATED UNPRIVILEGED CHILD)
    opt_flags: List[str] = ["-O"] if not __debug__ else []
    cmd: List[str] = [
        PROTENIX_PY,
        "-I",
        "-B",
        *opt_flags,
        str(worker_path),
        "--mode",
        args.mode,
        "--run-id",
        args.run_id,
        "--output",
        str(worker_report_path),
        "--vault-probe-path",
        str(args.vault_probe_path),
        "--max-cmscan-wall-s",
        str(args.max_cmscan_wall_s),
        "--max-mmseqs-wall-s",
        str(args.max_mmseqs_wall_s),
        "--max-total-wall-s",
        str(args.max_total_wall_s),
        "--threads",
        str(args.threads),
        "--max-mem-mib",
        str(args.max_mem_mib),
    ]
    if args.synthetic_bundle:
        cmd.extend(["--synthetic-bundle", str(Path(args.synthetic_bundle).resolve())])
    if args.whitelist_manifest:
        cmd.extend(["--whitelist-manifest", str(Path(args.whitelist_manifest).resolve())])
    if args.tools_manifest:
        cmd.extend(["--tools-manifest", str(Path(args.tools_manifest).resolve())])
    if args.authorization_receipt:
        cmd.extend(["--authorization-receipt", str(Path(args.authorization_receipt).resolve())])
    if args.mode == "live-offline":
        cmd.extend(["--ledger-dir", str(ledger_dir)])
    if args.allow_synthetic_tool_stubs:
        cmd.append("--allow-synthetic-tool-stubs")
    if args.allow_non_80_h80_panel:
        cmd.append("--allow-non-80-h80-panel")

    child_env = _build_child_env()

    def _drop_to_nobody() -> None:
        os.setgroups([])
        os.setgid(NOBODY_GID)
        os.setuid(NOBODY_UID)

    started_at_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=child_env,
        preexec_fn=_drop_to_nobody if use_nobody_drop else None,
        close_fds=True,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    timed_out = False
    try:
        stdout_s, stderr_s = proc.communicate(timeout=int(args.timeout_s))
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout_s, stderr_s = proc.communicate(timeout=5)
        except Exception:
            stdout_s, stderr_s = "", "child process group killed on timeout"
        rc = -signal.SIGKILL

    elapsed_s = round(time.perf_counter() - t0, 4)
    finished_at_utc = datetime.now(timezone.utc).isoformat()

    if timed_out:
        timeout_ledger: Dict[str, Any] = {
            "schema": LEDGER_SCHEMA,
            "run_id": args.run_id,
            "mode": args.mode,
            "terminal_status": "TIMEOUT_KILLED",
            "claim_sha256": claim_sha,
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "external_wallclock_s": elapsed_s,
            "timeout_s": int(args.timeout_s),
            "child_spawned": True,
            "child_pid": proc.pid,
            "worker_returncode": rc,
            "timed_out": True,
            "process_group_killed": True,
            "zero_auto_retry": True,
            "privilege_mode": privilege_mode,
            "controller_sha256": controller_sha,
            "worker_sha256": worker_sha,
            "registry_v3_sha256": reg_v3_sha,
            "output_dir": str(out_dir_norm),
            "worker_report_path": str(worker_report_path),
            "worker_stdout_tail": stdout_s[-2000:],
            "worker_stderr_tail": stderr_s[-2000:],
            "verification_errors": [f"ERR_WORKER_TIMEOUT_KILLED:{args.timeout_s}s"],
        }
        _write_excl_json(terminal_ledger_path, timeout_ledger, mode=0o600)
        return 124, timeout_ledger

    # STEP 4 (DEEP PARENT-SIDE INDEPENDENT VERIFICATION — NEVER TRUSTS rc == 0 ALONE!)
    require_eacces = (args.mode == "live-offline") or bool(args.require_eacces_probe) or child_is_nobody
    verified_ok = False
    verification_errors: List[str] = []
    report_sha: Optional[str] = None
    det_sha: Optional[str] = None

    if rc == 0:
        verified_ok, verification_errors, report_sha, det_sha = verify_worker_report_deep(
            worker_report_path,
            expected_mode=args.mode,
            expected_run_id=args.run_id,
            expected_registry_v3_sha256=args.expected_registry_v3_sha256,
            require_eacces_confirmed=require_eacces,
            require_nobody_child_identity=(args.mode == "live-offline" or child_is_nobody),
        )
        if verified_ok:
            terminal_status = "VERIFIED_PASS"
            exit_code = 0
        else:
            terminal_status = "PARENT_VERIFICATION_FAILED"
            exit_code = 2
    else:
        terminal_status = "WORKER_NONZERO_EXIT"
        verification_errors = [f"ERR_WORKER_NONZERO_EXIT:rc={rc}"]
        if worker_report_path.is_file() and not worker_report_path.is_symlink():
            report_sha = sha256_file(worker_report_path)
        exit_code = rc if rc > 0 else 1

    ledger: Dict[str, Any] = {
        "schema": LEDGER_SCHEMA,
        "run_id": args.run_id,
        "mode": args.mode,
        "terminal_status": terminal_status,
        "claim_sha256": claim_sha,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "external_wallclock_s": elapsed_s,
        "timeout_s": int(args.timeout_s),
        "child_spawned": True,
        "child_pid": proc.pid,
        "worker_returncode": rc,
        "timed_out": False,
        "zero_auto_retry": True,
        "privilege_mode": privilege_mode,
        "caller_identity": {
            "uid": caller_uid,
            "euid": caller_euid,
            "gid": caller_gid,
            "egid": caller_egid,
            "groups": caller_groups,
        },
        "hostname": platform.node(),
        "controller_path": str(Path(__file__).resolve()),
        "controller_sha256": controller_sha,
        "worker_path": str(worker_path),
        "worker_sha256": worker_sha,
        "registry_v3_sha256": reg_v3_sha,
        "output_dir": str(out_dir_norm),
        "worker_report_path": str(worker_report_path),
        "worker_report_sha256": report_sha,
        "deterministic_payload_sha256": det_sha,
        "parent_deep_verification_passed": verified_ok,
        "verification_errors": verification_errors,
        "worker_stdout_tail": stdout_s[-2000:],
        "worker_stderr_tail": stderr_s[-2000:],
    }
    _write_excl_json(terminal_ledger_path, ledger, mode=0o600)
    return exit_code, ledger


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1B-1 Trusted Controller for Offline Pure-CPU Metadata Audit (V1)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("synthetic-gate0", "live-offline"),
        help="Execution mode forwarded to pinned metadata audit worker.",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        type=str,
        help="Unique one-shot run_id atomically claimed in --ledger-dir before spawning child.",
    )
    parser.add_argument(
        "--ledger-dir",
        required=True,
        type=str,
        help="Parent-exclusive ledger directory (`0700 0:0` when root).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Fresh non-existing output directory created by controller for worker_report.json.",
    )
    parser.add_argument("--synthetic-bundle", type=str, default=None)
    parser.add_argument("--whitelist-manifest", type=str, default=None)
    parser.add_argument("--tools-manifest", type=str, default=None)
    parser.add_argument("--authorization-receipt", type=str, default=None)
    parser.add_argument("--expected-worker-sha256", type=str, default=None)
    parser.add_argument(
        "--expected-registry-v3-sha256",
        type=str,
        default=EXPECTED_REGISTRY_V3_SHA256,
    )
    parser.add_argument(
        "--vault-probe-path",
        type=str,
        default=str(VAULT_EACCES_PROBE_PATH),
    )
    parser.add_argument(
        "--worker-script",
        type=str,
        default=None,
        help="Optional worker script override for Gate 0 negative tests (FORBIDDEN in live-offline).",
    )
    parser.add_argument("--allow-synthetic-tool-stubs", action="store_true")
    parser.add_argument("--allow-non-80-h80-panel", action="store_true")
    parser.add_argument("--require-eacces-probe", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--max-cmscan-wall-s", type=int, default=1800)
    parser.add_argument("--max-mmseqs-wall-s", type=int, default=900)
    parser.add_argument("--max-total-wall-s", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-mem-mib", type=int, default=16384)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        exit_code, ledger = run_controller(args)
    except Exception as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    if exit_code != 0:
        sys.stderr.write(
            f"ERR_CONTROLLER_TERMINAL_STATUS:{ledger['terminal_status']}:{ledger['verification_errors']}\n"
        )
        return int(exit_code)
    if ledger.get("deterministic_payload_sha256"):
        sys.stdout.write(ledger["deterministic_payload_sha256"] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
