#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Worker (V1).

Strict compliance with `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V1.md` (`Codex #1 s461.4`):
- Pure-CPU, zero-GPU (`CUDA_VISIBLE_DEVICES=""` mandatory), zero-network (`0` banned imports),
  zero `ast.Assert` (100% identical behavior under `-I -B` and `-O -I -B`).
- Verifies frozen `dualtrack_registry_v3.py` SHA-256 (`577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b`)
  BEFORE importing and invoking `build_dualtrack_registry(...)` directly. NEVER duplicates V3 logic.
- Enforces strict non-sealed metadata whitelist & anti-leakage firewall (rejects symlinks,
  forbidden extensions, forbidden sealed/protected paths, forbidden coordinate/map/label keys,
  SHA/byte mismatches, and undeclared fields).
- Verifies pinned local tools, databases, and pressed Infernal indexes (`cmscan`, `Rfam.cm` +
  4 `.i1{f,i,m,p}` indexes, `mmseqs`, `nodes.dmp`, `dualtrack_registry_v3.py`).
- Runs isolated subprocess wrappers for `mmseqs2` and `cmscan` (`Rfam 14.9`, `E <= 1e-5`, `--tblout`)
  with hard timeouts and explicit failure receipts (never treats timeout/failure as `NO_HIT`).
- Performs exact fixed-`H80` item-by-item identity reconciliation separating `H80` Protein
  (`X_prot / 80`) from `H80` RNA-Rfam (`X_rna / 80`) across disjoint screening states and emits
  a factual machine-readable `stage1b2_gap_manifest` (zero outcome-based back-selection).
- Supports TWO explicit modes:
    * `--mode synthetic-gate0`: anonymous `SYN_*` synthetic fixtures ONLY, zero real data access.
    * `--mode live-offline`: strictly FAIL-CLOSED without valid cryptographic authorization receipt,
      `nobody (65534:65534, groups=[])`, `CUDA_VISIBLE_DEVICES=""`, verified real local tools,
      and kernel `EACCES` self-probe on `gate0b_official_private_vault_v7`.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import enum
import errno
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
REGISTRY_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(REGISTRY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ============================================================================
# Locked Constants & Pinned Asset Digests
# ============================================================================

WORKER_REPORT_SCHEMA = "phase7_stage1b1_metadata_audit_report_v1"
WHITELIST_MANIFEST_SCHEMA = "phase7_stage1b1_input_whitelist_manifest_v1"
TOOLS_MANIFEST_SCHEMA = "phase7_stage1b1_pinned_tools_manifest_v1"
AUTH_RECEIPT_SCHEMA = "phase7_stage1b1_metadata_audit_authorization_v1"
AUTH_STATUS_REQUIRED = "AUTHORIZED_STAGE1B1_OFFLINE_METADATA_ONLY"
GAP_MANIFEST_SCHEMA = "phase7_stage1b2_gap_manifest_v1"

NOBODY_UID = 65534
NOBODY_GID = 65534
LOCKED_TOKEN_CAP = 1024
DEFAULT_CMSCAN_EVALUE = 1e-5
DEFAULT_MIN_SCREENABLE_RNA_NT = 15
DEFAULT_MMSEQS_MIN_SEQ_ID = 0.30
DEFAULT_MMSEQS_COVERAGE = 0.80
DEFAULT_MMSEQS_COV_MODE = 0

FROZEN_REGISTRY_V3_PATH = REGISTRY_DIR / "dualtrack_registry_v3.py"
EXPECTED_REGISTRY_V3_SHA256 = (
    "577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b"
)
EXPECTED_REGISTRY_V3_BYTES = 145543

DEFAULT_CONTROLLER_PATH = THIS_DIR / "run_phase7_stage1b1_metadata_audit_controller_v1.py"
DEFAULT_SPEC_PATH = THIS_DIR / "PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V1.md"

LOCAL_ASSETS_MANIFEST_PATH = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase7_card8_sparse_loc_scattering/gate0a_real_evidence_census/"
    "card8_gate0a_local_assets_manifest_v1_0.json"
)
VAULT_EACCES_PROBE_PATH = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase7_card8_sparse_loc_scattering/gate0b_official_private_vault_v7"
)

PINNED_REAL_LOCAL_ASSETS: Dict[str, Dict[str, Any]] = {
    "cmscan_bin": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/builds/infernal-1.1.3-native/bin/cmscan",
        "bytes": 2557008,
        "sha256": "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23",
    },
    "rfam_cm_14_9": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm",
        "bytes": 322801240,
        "sha256": "d924c56a9a1e60c02cd7146eb4bf47f43a7c72e93d6f4023347176a71cc2a4b2",
    },
    "Rfam.cm.i1f": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1f",
        "bytes": 39487695,
        "sha256": "7687aebd91a76e4dde848015fa2c06e5f67b43a91de29d71382b2a289ead5eb4",
    },
    "Rfam.cm.i1i": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1i",
        "bytes": 386374,
        "sha256": "1b3eafbc5ff03b7f13d4d2bcaf39dcbfda9db033b07cff29be08837857e9d72f",
    },
    "Rfam.cm.i1m": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1m",
        "bytes": 227184664,
        "sha256": "6d063bae394c460f162d43601a4cceae6e7487da1e38f6b4d0cdf0cf48c4a917",
    },
    "Rfam.cm.i1p": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_ref/Rfam.cm.i1p",
        "bytes": 79567234,
        "sha256": "fa4e16b767e532066306b0f7889e602fe57d5555923e149802dbbb784e48213a",
    },
    "mmseqs_bin": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/openfold3/bin/mmseqs",
        "bytes": 206201408,
        "sha256": "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773",
    },
    "nodes_dmp": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate1_ncbi_taxonomy_ref/nodes.dmp",
        "bytes": 268716389,
        "sha256": "8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96",
    },
    "dualtrack_registry_v3": {
        "path": str(FROZEN_REGISTRY_V3_PATH),
        "bytes": EXPECTED_REGISTRY_V3_BYTES,
        "sha256": EXPECTED_REGISTRY_V3_SHA256,
    },
}

REQUIRED_TOOL_ASSET_KEYS = tuple(sorted(PINNED_REAL_LOCAL_ASSETS.keys()))

ALLOWED_WHITELIST_ROLES = frozenset(
    {
        "H80_PANEL_MANIFEST",
        "CANDIDATE_METADATA_TABLE",
        "PREEXISTING_RFAM_TABLE",
        "PREEXISTING_PROTEIN_CLUSTER_TABLE",
        "CARD5_CARD6_AUDIT_TABLE",
        "PROTECTED_DEDUP_MANIFEST",
        "EXPLICIT_CONFLICT_EDGES_TABLE",
        "SEQUENCE_METADATA_JSON",
    }
)

FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".cif",
        ".mmcif",
        ".pdb",
        ".bcif",
        ".mrc",
        ".map",
        ".pt",
        ".pth",
        ".ckpt",
        ".h5",
        ".npz",
    }
)
COMPRESSED_WRAPPER_EXTENSIONS = frozenset({".gz", ".bz2", ".xz", ".zst"})

FORBIDDEN_SEALED_PATH_TOKENS = (
    "gate0b_official_private_vault_v7",
    "sealed71",
    "f1_locked_confirm",
    "d_2025h2_untouched70",
    "e=2026",
    "lockbox",
    "mc-blindtest",
    "mc_blindtest",
    "rfam 15.1",
    "rfam_15.1",
    "rfam15.1",
    "rfam_15_1",
    "rfam15_1",
    "stage1a_cache",
)

FORBIDDEN_RECORD_KEYS = frozenset(
    {
        "coords",
        "atom_coords",
        "gt_coords",
        "pred_coords",
        "coordinates",
        "xyz",
        "pr_dockq",
        "dockq",
        "ground_truth",
        "gt_structure",
        "density_map",
        "halfmap",
        "half_map",
        "em_map",
        "label_dict",
        "labels",
        "rmsd",
        "lddt",
        "tm_score",
        "interface_rmsd",
    }
)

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

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{3,128}$")
_RFAM_ACC_RE = re.compile(r"^RF\d{5}$")


# ============================================================================
# Disjoint Screening Status & Verdict Enums
# ============================================================================


class RnaChainScreeningStatus(str, enum.Enum):
    """Exact disjoint RNA chain screening statuses (Codex #1 s461.4)."""

    SCREENED_HIT = "SCREENED_HIT"
    SCREENED_NO_HIT = "SCREENED_NO_HIT"
    UNSCREENED_SHORT_RNA = "UNSCREENED_SHORT_RNA"
    UNASSIGNABLE = "UNASSIGNABLE"
    MISSING_SEQUENCE = "MISSING_SEQUENCE"
    DUPLICATE_OR_COLLISION = "DUPLICATE_OR_COLLISION"
    TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
    CONTRADICTION = "CONTRADICTION"


class ProteinChainScreeningStatus(str, enum.Enum):
    """Exact disjoint protein chain screening statuses."""

    SCREENED_CLUSTERED = "SCREENED_CLUSTERED"
    MISSING_SEQUENCE = "MISSING_SEQUENCE"
    DUPLICATE_OR_COLLISION = "DUPLICATE_OR_COLLISION"
    UNASSIGNABLE = "UNASSIGNABLE"
    TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
    CONTRADICTION = "CONTRADICTION"


class H80EntryReconcileStatus(str, enum.Enum):
    """Entry-level H80 reconciliation outcomes (strictly disjoint)."""

    COMPLETE_SCREENED_HIT = "COMPLETE_SCREENED_HIT"
    COMPLETE_SCREENED_NO_HIT = "COMPLETE_SCREENED_NO_HIT"
    COMPLETE_PROTEIN_CLUSTERED = "COMPLETE_PROTEIN_CLUSTERED"
    UNSCREENED_SHORT_RNA = "UNSCREENED_SHORT_RNA"
    UNASSIGNABLE = "UNASSIGNABLE"
    MISSING_SEQUENCE = "MISSING_SEQUENCE"
    DUPLICATE_OR_COLLISION = "DUPLICATE_OR_COLLISION"
    TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
    CONTRADICTION = "CONTRADICTION"


class AuditVerdict(str, enum.Enum):
    """Top-level factual integrity verdict of the Stage-1B-1 audit."""

    AUDIT_PASS_CLEAN = "AUDIT_PASS_CLEAN"
    AUDIT_FAIL_CONTRADICTION = "AUDIT_FAIL_CONTRADICTION"
    AUDIT_FAIL_TOOL_EXECUTION = "AUDIT_FAIL_TOOL_EXECUTION"


@dataclasses.dataclass(frozen=True)
class ToolResourceLimits:
    """Explicit bounded resource limits for local mmseqs2 & cmscan execution."""

    max_cmscan_wall_s: int = 1800
    max_mmseqs_wall_s: int = 900
    max_total_wall_s: int = 3600
    threads: int = 4
    max_mem_mib: int = 16384
    cmscan_evalue_threshold: float = DEFAULT_CMSCAN_EVALUE
    min_screenable_rna_nt: int = DEFAULT_MIN_SCREENABLE_RNA_NT
    mmseqs_min_seq_id: float = DEFAULT_MMSEQS_MIN_SEQ_ID
    mmseqs_coverage: float = DEFAULT_MMSEQS_COVERAGE
    mmseqs_cov_mode: int = DEFAULT_MMSEQS_COV_MODE

    def validate(self) -> None:
        _validate_int(self.max_cmscan_wall_s, "max_cmscan_wall_s", min_value=1, max_value=86400)
        _validate_int(self.max_mmseqs_wall_s, "max_mmseqs_wall_s", min_value=1, max_value=86400)
        _validate_int(self.max_total_wall_s, "max_total_wall_s", min_value=1, max_value=86400)
        _validate_int(self.threads, "threads", min_value=1, max_value=32)
        _validate_int(self.max_mem_mib, "max_mem_mib", min_value=256, max_value=524288)
        if (
            not isinstance(self.cmscan_evalue_threshold, (int, float))
            or isinstance(self.cmscan_evalue_threshold, bool)
            or not math.isfinite(float(self.cmscan_evalue_threshold))
            or float(self.cmscan_evalue_threshold) <= 0.0
        ):
            raise ValueError(
                f"Invalid cmscan_evalue_threshold: {self.cmscan_evalue_threshold!r}"
            )
        _validate_int(self.min_screenable_rna_nt, "min_screenable_rna_nt", min_value=1, max_value=500)
        if (
            not isinstance(self.mmseqs_min_seq_id, (int, float))
            or isinstance(self.mmseqs_min_seq_id, bool)
            or not (0.0 < float(self.mmseqs_min_seq_id) <= 1.0)
        ):
            raise ValueError(f"Invalid mmseqs_min_seq_id: {self.mmseqs_min_seq_id!r}")
        if (
            not isinstance(self.mmseqs_coverage, (int, float))
            or isinstance(self.mmseqs_coverage, bool)
            or not (0.0 < float(self.mmseqs_coverage) <= 1.0)
        ):
            raise ValueError(f"Invalid mmseqs_coverage: {self.mmseqs_coverage!r}")
        _validate_int(self.mmseqs_cov_mode, "mmseqs_cov_mode", min_value=0, max_value=5)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_cmscan_wall_s": self.max_cmscan_wall_s,
            "max_mmseqs_wall_s": self.max_mmseqs_wall_s,
            "max_total_wall_s": self.max_total_wall_s,
            "threads": self.threads,
            "max_mem_mib": self.max_mem_mib,
            "cmscan_evalue_threshold": float(self.cmscan_evalue_threshold),
            "min_screenable_rna_nt": self.min_screenable_rna_nt,
            "mmseqs_min_seq_id": float(self.mmseqs_min_seq_id),
            "mmseqs_coverage": float(self.mmseqs_coverage),
            "mmseqs_cov_mode": self.mmseqs_cov_mode,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToolResourceLimits":
        if not isinstance(data, Mapping):
            raise ValueError("resource_limits must be a mapping")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data.keys()) - known)
        if unknown:
            raise ValueError(f"Unknown ToolResourceLimits fields: {unknown}")
        obj = cls(**dict(data))
        obj.validate()
        return obj


# ============================================================================
# Generic Deterministic & Validation Helpers
# ============================================================================


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to canonical UTF-8 JSON bytes (fail-closed on NaN/Inf)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Compute lowercase hex SHA-256 of canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a regular file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value) is not None


def _validate_nonempty_clean_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty trimmed string, got {value!r}"
        )
    if _CONTROL_CHAR_RE.search(value) is not None:
        raise ValueError(f"{field_name} must not contain control characters: {value!r}")
    return value


def _validate_int(
    value: Any,
    field_name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}, got {value}")
    return value


def parse_strict_iso_date(value: Any, field_name: str = "source_date_iso") -> str:
    if not isinstance(value, str) or _ISO_DATE_RE.fullmatch(value) is None:
        raise ValueError(f"{field_name} must match strict YYYY-MM-DD, got {value!r}")
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid calendar date: {value!r}") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{field_name} did not round-trip canonically: {value!r}")
    return value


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


def _check_no_forbidden_deterministic_keys(obj: Any, path: str = "deterministic_payload") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in FORBIDDEN_DETERMINISTIC_KEYS:
                raise ValueError(
                    f"ERR_OPERATIONAL_KEY_LEAKED_INTO_DETERMINISTIC_PAYLOAD:{path}.{k}"
                )
            _check_no_forbidden_deterministic_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_deterministic_keys(item, f"{path}[{idx}]")


def enforce_zero_gpu_environment() -> None:
    """Strictly require CUDA_VISIBLE_DEVICES='' in all Stage-1B-1 executions."""
    cuda_val = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_val != "":
        raise RuntimeError(
            f"ERR_CUDA_VISIBLE_DEVICES_NOT_EMPTY:expected='',actual={cuda_val!r}"
        )


def probe_vault_eacces(vault_path: Path = VAULT_EACCES_PROBE_PATH) -> Dict[str, Any]:
    """Probe sealed private vault via os.listdir expecting genuine kernel EACCES."""
    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = sorted(os.getgroups())
    if euid == 0:
        return {
            "vault_path": str(vault_path),
            "probed": False,
            "eacces_confirmed": False,
            "errno_name": None,
            "reason": "SKIPPED_ROOT_CALLER_NEVER_LISTS_VAULT",
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
        }
    try:
        os.listdir(str(vault_path))
    except PermissionError as exc:
        en = exc.errno
        en_name = errno.errorcode.get(en, str(en)) if en is not None else None
        confirmed = en == errno.EACCES
        return {
            "vault_path": str(vault_path),
            "probed": True,
            "eacces_confirmed": confirmed,
            "errno_name": en_name,
            "reason": "KERNEL_EACCES_CONFIRMED" if confirmed else f"UNEXPECTED_PERMISSION_ERRNO_{en_name}",
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
        }
    except FileNotFoundError:
        return {
            "vault_path": str(vault_path),
            "probed": True,
            "eacces_confirmed": False,
            "errno_name": "ENOENT",
            "reason": "VAULT_PATH_NOT_FOUND",
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
        }
    except OSError as exc:
        en = exc.errno
        en_name = errno.errorcode.get(en, str(en)) if en is not None else None
        return {
            "vault_path": str(vault_path),
            "probed": True,
            "eacces_confirmed": False,
            "errno_name": en_name,
            "reason": f"UNEXPECTED_OSERROR_{en_name}",
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
        }
    return {
        "vault_path": str(vault_path),
        "probed": True,
        "eacces_confirmed": False,
        "errno_name": None,
        "reason": "ERR_SECURITY_BREACH_VAULT_LISTABLE",
        "uid": uid,
        "euid": euid,
        "gid": gid,
        "egid": egid,
        "groups": groups,
    }


# ============================================================================
# Frozen dualtrack_registry_v3.py Verified Importer
# ============================================================================

_CACHED_V3_MODULE: Any = None


def load_verified_dualtrack_registry_v3(
    registry_path: Path = FROZEN_REGISTRY_V3_PATH,
    expected_sha256: str = EXPECTED_REGISTRY_V3_SHA256,
) -> Tuple[Any, Dict[str, Any]]:
    """Verify frozen dualtrack_registry_v3.py SHA-256 BEFORE importing and returning it."""
    global _CACHED_V3_MODULE
    st = _check_regular_non_symlink(registry_path, "DUALTRACK_REGISTRY_V3")
    actual_sha = sha256_file(registry_path)
    if actual_sha != expected_sha256:
        raise RuntimeError(
            f"ERR_REGISTRY_V3_SHA_MISMATCH:actual={actual_sha},expected={expected_sha256}"
        )
    if st.st_size != EXPECTED_REGISTRY_V3_BYTES and expected_sha256 == EXPECTED_REGISTRY_V3_SHA256:
        raise RuntimeError(
            f"ERR_REGISTRY_V3_BYTES_MISMATCH:actual={st.st_size},expected={EXPECTED_REGISTRY_V3_BYTES}"
        )
    if _CACHED_V3_MODULE is None or Path(getattr(_CACHED_V3_MODULE, "__file__", "")).resolve() != registry_path.resolve():
        spec = importlib.util.spec_from_file_location(
            "dualtrack_registry_v3", str(registry_path.resolve())
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"ERR_REGISTRY_V3_IMPORT_SPEC_FAILED:{registry_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["dualtrack_registry_v3"] = mod
        spec.loader.exec_module(mod)
        if getattr(mod, "SCHEMA_VERSION", None) != "PHASE7_DUALTRACK_REGISTRY_V3":
            raise RuntimeError("ERR_REGISTRY_V3_SCHEMA_VERSION_MISMATCH")
        if not callable(getattr(mod, "build_dualtrack_registry", None)):
            raise RuntimeError("ERR_REGISTRY_V3_MISSING_BUILD_FUNCTION")
        _CACHED_V3_MODULE = mod
    meta = {
        "asset_key": "dualtrack_registry_v3",
        "path": str(registry_path.resolve()),
        "bytes": int(st.st_size),
        "sha256": actual_sha,
        "schema_version": str(_CACHED_V3_MODULE.SCHEMA_VERSION),
    }
    return _CACHED_V3_MODULE, meta


# ============================================================================
# Anti-Leakage Whitelist Firewall
# ============================================================================


def _check_path_against_anti_leakage(path_str: str, label: str) -> None:
    """Reject forbidden extensions and sealed/protected path segments on raw & resolved paths."""
    raw_clean = _validate_nonempty_clean_str(path_str, f"{label}.path")
    p_raw = Path(raw_clean)
    if not p_raw.is_absolute():
        raise ValueError(f"ERR_WHITELIST_NON_ABSOLUTE_PATH:{label}:{raw_clean}")

    # Check extension(s) including compressed wrappers like .cif.gz
    suffixes = [s.lower() for s in p_raw.suffixes]
    for idx, suf in enumerate(suffixes):
        if suf in FORBIDDEN_EXTENSIONS:
            raise ValueError(
                f"ERR_WHITELIST_FORBIDDEN_EXTENSION:{label}:ext={suf}:path={raw_clean}"
            )
        if suf in COMPRESSED_WRAPPER_EXTENSIONS and idx > 0:
            prev_suf = suffixes[idx - 1]
            if prev_suf in FORBIDDEN_EXTENSIONS:
                raise ValueError(
                    f"ERR_WHITELIST_FORBIDDEN_EXTENSION:{label}:ext={prev_suf}{suf}:path={raw_clean}"
                )

    # Check both raw path and resolved realpath against forbidden sealed/protected tokens
    candidates = [raw_clean]
    try:
        resolved = os.path.realpath(raw_clean)
        if resolved != raw_clean:
            candidates.append(resolved)
    except OSError:
        pass

    for cand in candidates:
        cand_lower = cand.lower()
        parts_lower = [part.lower() for part in Path(cand).parts]
        for token in FORBIDDEN_SEALED_PATH_TOKENS:
            if token in cand_lower or any(token in part for part in parts_lower):
                raise ValueError(
                    f"ERR_WHITELIST_FORBIDDEN_SEALED_PATH:{label}:token={token}:path={raw_clean}"
                )


def _scan_json_for_forbidden_keys(obj: Any, location: str) -> None:
    """Recursively reject coordinate, density-map, or accuracy/label keys inside JSON payloads."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"ERR_WHITELIST_NON_STRING_JSON_KEY:{location}:{k!r}")
            k_norm = k.strip().lower()
            if k_norm in FORBIDDEN_RECORD_KEYS:
                raise ValueError(
                    f"ERR_WHITELIST_FORBIDDEN_RECORD_KEY:{location}:key={k!r}"
                )
            _scan_json_for_forbidden_keys(v, f"{location}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_json_for_forbidden_keys(item, f"{location}[{idx}]")


def _enforce_allowed_fields_on_records(
    parsed_json: Any,
    allowed_fields: frozenset[str],
    source_id: str,
) -> None:
    """Enforce allowed_fields on every record object in a loaded JSON metadata table."""
    records_list: Optional[List[Any]] = None
    if isinstance(parsed_json, list):
        records_list = parsed_json
    elif isinstance(parsed_json, Mapping):
        allowed_wrapper_keys = frozenset(
            {"records", "items", "edges", "registry_config_overrides", "schema", "description"}
        )
        if "records" in parsed_json and isinstance(parsed_json["records"], list):
            extra_wrap = sorted(set(parsed_json.keys()) - allowed_wrapper_keys)
            if extra_wrap:
                raise ValueError(
                    f"ERR_WHITELIST_DISALLOWED_WRAPPER_FIELD:{source_id}:fields={extra_wrap}"
                )
            records_list = parsed_json["records"]
        elif "items" in parsed_json and isinstance(parsed_json["items"], list):
            extra_wrap = sorted(set(parsed_json.keys()) - allowed_wrapper_keys)
            if extra_wrap:
                raise ValueError(
                    f"ERR_WHITELIST_DISALLOWED_WRAPPER_FIELD:{source_id}:fields={extra_wrap}"
                )
            records_list = parsed_json["items"]
        elif "edges" in parsed_json and isinstance(parsed_json["edges"], list):
            extra_wrap = sorted(set(parsed_json.keys()) - allowed_wrapper_keys)
            if extra_wrap:
                raise ValueError(
                    f"ERR_WHITELIST_DISALLOWED_WRAPPER_FIELD:{source_id}:fields={extra_wrap}"
                )
            records_list = parsed_json["edges"]
        else:
            # Top-level single-record or keyed mapping check
            extra_top = sorted(set(parsed_json.keys()) - allowed_fields)
            if extra_top:
                raise ValueError(
                    f"ERR_WHITELIST_DISALLOWED_FIELD:{source_id}:fields={extra_top}"
                )
            return

    if records_list is None:
        raise ValueError(f"ERR_WHITELIST_UNSUPPORTED_JSON_ROOT:{source_id}")

    for idx, rec in enumerate(records_list):
        if not isinstance(rec, Mapping):
            raise ValueError(
                f"ERR_WHITELIST_RECORD_NOT_MAPPING:{source_id}[{idx}]:type={type(rec).__name__}"
            )
        extra_keys = sorted(set(rec.keys()) - allowed_fields)
        if extra_keys:
            raise ValueError(
                f"ERR_WHITELIST_DISALLOWED_FIELD:{source_id}[{idx}]:fields={extra_keys}"
            )


def validate_input_whitelist_manifest(
    manifest_path: Path,
    *,
    mode: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Validate frozen non-sealed input whitelist manifest & load all verified metadata JSONs.

    Returns:
        (deterministic_whitelist_audit, operational_whitelist_audit, loaded_by_source_id)
    """
    st_manifest = _check_regular_non_symlink(manifest_path, "WHITELIST_MANIFEST")
    _check_path_against_anti_leakage(str(manifest_path), "WHITELIST_MANIFEST")
    manifest_sha = sha256_file(manifest_path)

    with manifest_path.open("r", encoding="utf-8") as fh:
        raw_manifest = json.load(fh)
    if not isinstance(raw_manifest, Mapping):
        raise ValueError("ERR_WHITELIST_MANIFEST_NOT_MAPPING")
    if raw_manifest.get("schema") != WHITELIST_MANIFEST_SCHEMA:
        raise ValueError(
            f"ERR_WHITELIST_SCHEMA_MISMATCH:actual={raw_manifest.get('schema')!r},"
            f"expected={WHITELIST_MANIFEST_SCHEMA!r}"
        )
    manifest_id = _validate_nonempty_clean_str(
        raw_manifest.get("manifest_id"), "whitelist.manifest_id"
    )
    created_date_iso = parse_strict_iso_date(
        raw_manifest.get("created_date_iso"), "whitelist.created_date_iso"
    )
    raw_entries = raw_manifest.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) == 0:
        raise ValueError("ERR_WHITELIST_ENTRIES_EMPTY")

    required_entry_keys = {
        "source_id",
        "path",
        "source_date_iso",
        "sha256",
        "bytes",
        "role",
        "allowed_fields",
    }

    seen_source_ids: set[str] = set()
    det_entries: List[Dict[str, Any]] = []
    op_entries: List[Dict[str, Any]] = []
    loaded_by_source_id: Dict[str, Any] = {}

    for idx, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"ERR_WHITELIST_ENTRY_NOT_MAPPING:index={idx}")
        missing = sorted(required_entry_keys - set(entry.keys()))
        if missing:
            raise ValueError(f"ERR_WHITELIST_MISSING_FIELDS:index={idx}:missing={missing}")
        unknown = sorted(set(entry.keys()) - required_entry_keys)
        if unknown:
            raise ValueError(f"ERR_WHITELIST_UNKNOWN_FIELDS:index={idx}:unknown={unknown}")

        source_id = _validate_nonempty_clean_str(
            entry["source_id"], f"whitelist.entries[{idx}].source_id"
        )
        if source_id in seen_source_ids:
            raise ValueError(f"ERR_WHITELIST_DUPLICATE_SOURCE_ID:{source_id}")
        seen_source_ids.add(source_id)

        if mode == "synthetic-gate0" and not source_id.startswith("SYN_"):
            raise ValueError(
                f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_SOURCE_ID:{source_id}"
            )

        path_str = entry["path"]
        _check_path_against_anti_leakage(path_str, f"whitelist[{source_id}]")
        fpath = Path(path_str)
        st = _check_regular_non_symlink(fpath, f"WHITELIST_FILE_{source_id}")
        # Also verify resolved realpath is not escaping through a forbidden dir
        real_fpath = Path(os.path.realpath(str(fpath)))
        _check_path_against_anti_leakage(str(real_fpath), f"whitelist_real[{source_id}]")
        if fpath.is_symlink():
            raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN_WHITELIST_FILE:{source_id}")

        source_date_iso = parse_strict_iso_date(
            entry["source_date_iso"], f"whitelist[{source_id}].source_date_iso"
        )
        expected_sha = entry["sha256"]
        if not is_sha256_hex(expected_sha):
            raise ValueError(f"ERR_WHITELIST_INVALID_SHA256:{source_id}:{expected_sha!r}")
        expected_bytes = _validate_int(
            entry["bytes"], f"whitelist[{source_id}].bytes", min_value=1
        )
        role = _validate_nonempty_clean_str(entry["role"], f"whitelist[{source_id}].role")
        if role not in ALLOWED_WHITELIST_ROLES:
            raise ValueError(f"ERR_WHITELIST_INVALID_ROLE:{source_id}:{role!r}")

        raw_allowed = entry["allowed_fields"]
        if not isinstance(raw_allowed, list) or len(raw_allowed) == 0:
            raise ValueError(f"ERR_WHITELIST_EMPTY_ALLOWED_FIELDS:{source_id}")
        allowed_fields_list: List[str] = []
        for fidx, fname in enumerate(raw_allowed):
            cleaned_f = _validate_nonempty_clean_str(
                fname, f"whitelist[{source_id}].allowed_fields[{fidx}]"
            )
            if cleaned_f.lower() in FORBIDDEN_RECORD_KEYS:
                raise ValueError(
                    f"ERR_WHITELIST_FORBIDDEN_ALLOWED_FIELD:{source_id}:{cleaned_f!r}"
                )
            allowed_fields_list.append(cleaned_f)
        allowed_fields_set = frozenset(allowed_fields_list)

        if st.st_size != expected_bytes:
            raise RuntimeError(
                f"ERR_WHITELIST_BYTES_MISMATCH:{source_id}:"
                f"actual={st.st_size},expected={expected_bytes}"
            )
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"ERR_WHITELIST_SHA256_MISMATCH:{source_id}:"
                f"actual={actual_sha},expected={expected_sha}"
            )

        # Load JSON payload and inspect recursively for forbidden keys & disallowed fields
        try:
            with fpath.open("r", encoding="utf-8") as fh:
                parsed = json.load(fh)
        except Exception as exc:
            raise ValueError(
                f"ERR_WHITELIST_INVALID_JSON:{source_id}:{exc}"
            ) from exc

        _scan_json_for_forbidden_keys(parsed, f"source[{source_id}]")
        _enforce_allowed_fields_on_records(parsed, allowed_fields_set, source_id)

        loaded_by_source_id[source_id] = {
            "role": role,
            "source_date_iso": source_date_iso,
            "sha256": actual_sha,
            "bytes": int(st.st_size),
            "payload": parsed,
        }
        det_entries.append(
            {
                "source_id": source_id,
                "path_basename": fpath.name,
                "source_date_iso": source_date_iso,
                "sha256": actual_sha,
                "bytes": int(st.st_size),
                "role": role,
                "allowed_fields": sorted(allowed_fields_set),
            }
        )
        op_entries.append(
            {
                "source_id": source_id,
                "path": str(fpath),
                "realpath": str(real_fpath),
                "sha256": actual_sha,
                "bytes": int(st.st_size),
                "role": role,
            }
        )

    det_entries.sort(key=lambda r: r["source_id"])
    op_entries.sort(key=lambda r: r["source_id"])

    det_audit = {
        "schema": WHITELIST_MANIFEST_SCHEMA,
        "manifest_id": manifest_id,
        "created_date_iso": created_date_iso,
        "verified_entry_count": len(det_entries),
        "zero_symlinks_verified": True,
        "zero_forbidden_extensions_verified": True,
        "zero_forbidden_sealed_paths_verified": True,
        "zero_forbidden_coordinate_map_label_keys_verified": True,
        "entries": det_entries,
    }
    op_audit = {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_bytes": int(st_manifest.st_size),
        "manifest_sha256": manifest_sha,
        "entries": op_entries,
    }
    return det_audit, op_audit, loaded_by_source_id


# ============================================================================
# Pinned Local Tools & Index Verifier
# ============================================================================


def verify_real_pinned_local_assets(
    manifest_path: Path = LOCAL_ASSETS_MANIFEST_PATH,
    *,
    verify_on_disk_sha256: bool = True,
) -> Dict[str, Any]:
    """
    Verify all 9 pinned local tool/DB/index/V3 assets against `card8_gate0a_local_assets_manifest_v1_0.json`
    and on-disk regular files. Reads ZERO PDB/mmCIF or real metadata files!
    """
    st_m = _check_regular_non_symlink(manifest_path, "LOCAL_ASSETS_MANIFEST")
    manifest_sha = sha256_file(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if raw.get("schema") != "phase7_card8_gate0a_local_assets_manifest_v1_0":
        raise RuntimeError(
            f"ERR_LOCAL_ASSETS_MANIFEST_SCHEMA_MISMATCH:{raw.get('schema')!r}"
        )

    manifest_index: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.get("assets", {}).items():
        manifest_index[k] = v
    for k, v in raw.get("rfam_cm_index_files", {}).items():
        manifest_index[k] = v

    verified_assets: Dict[str, Dict[str, Any]] = {}
    for asset_key, expected in sorted(PINNED_REAL_LOCAL_ASSETS.items()):
        if asset_key != "dualtrack_registry_v3":
            if asset_key not in manifest_index:
                raise RuntimeError(f"ERR_LOCAL_ASSETS_MANIFEST_MISSING_KEY:{asset_key}")
            m_rec = manifest_index[asset_key]
            if m_rec.get("path") != expected["path"]:
                raise RuntimeError(
                    f"ERR_LOCAL_ASSET_MANIFEST_PATH_MISMATCH:{asset_key}:"
                    f"manifest={m_rec.get('path')},pinned={expected['path']}"
                )
            if m_rec.get("sha256") != expected["sha256"]:
                raise RuntimeError(
                    f"ERR_LOCAL_ASSET_MANIFEST_SHA_MISMATCH:{asset_key}:"
                    f"manifest={m_rec.get('sha256')},pinned={expected['sha256']}"
                )
            if m_rec.get("bytes") != expected["bytes"]:
                raise RuntimeError(
                    f"ERR_LOCAL_ASSET_MANIFEST_BYTES_MISMATCH:{asset_key}:"
                    f"manifest={m_rec.get('bytes')},pinned={expected['bytes']}"
                )

        fpath = Path(expected["path"])
        st = _check_regular_non_symlink(fpath, f"PINNED_ASSET_{asset_key}")
        if st.st_size != expected["bytes"]:
            raise RuntimeError(
                f"ERR_PINNED_ASSET_BYTES_MISMATCH:{asset_key}:"
                f"actual={st.st_size},expected={expected['bytes']}"
            )
        if verify_on_disk_sha256:
            actual_sha = sha256_file(fpath)
            if actual_sha != expected["sha256"]:
                raise RuntimeError(
                    f"ERR_PINNED_ASSET_SHA_MISMATCH:{asset_key}:"
                    f"actual={actual_sha},expected={expected['sha256']}"
                )
        else:
            actual_sha = expected["sha256"]

        verified_assets[asset_key] = {
            "asset_key": asset_key,
            "path": str(fpath),
            "bytes": int(st.st_size),
            "sha256": actual_sha,
            "verified_on_disk_sha256": bool(verify_on_disk_sha256),
            "is_synthetic_stub": False,
        }

    return {
        "manifest_path": str(manifest_path),
        "manifest_bytes": int(st_m.st_size),
        "manifest_sha256": manifest_sha,
        "verified_count": len(verified_assets),
        "all_pinned_real_assets_verified": True,
        "assets": verified_assets,
    }


def verify_pinned_local_tools_manifest(
    tools_manifest_path: Optional[Path],
    *,
    mode: str,
    allow_synthetic_tool_stubs: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Path]]:
    """
    Verify all required local tools/DBs/indexes + frozen dualtrack_registry_v3.py.
    Synthetic stubs are strictly allowed ONLY in `--mode synthetic-gate0`!
    """
    if mode == "live-offline" and allow_synthetic_tool_stubs:
        raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS")

    if not allow_synthetic_tool_stubs:
        if tools_manifest_path is None:
            raise RuntimeError("ERR_LIVE_MODE_REQUIRES_TOOLS_MANIFEST")
        _check_regular_non_symlink(tools_manifest_path, "TOOLS_MANIFEST")
        real_check = verify_real_pinned_local_assets(
            manifest_path=tools_manifest_path,
            verify_on_disk_sha256=True,
        )
        det_tools: Dict[str, Any] = {}
        op_tools: Dict[str, Any] = {}
        resolved_paths: Dict[str, Path] = {}
        for k, rec in sorted(real_check["assets"].items()):
            det_tools[k] = {
                "asset_key": k,
                "bytes": rec["bytes"],
                "sha256": rec["sha256"],
                "verified": True,
                "is_synthetic_stub": False,
            }
            op_tools[k] = {
                "asset_key": k,
                "path": rec["path"],
                "bytes": rec["bytes"],
                "sha256": rec["sha256"],
            }
            resolved_paths[k] = Path(rec["path"])
        return (
            {
                "mode": mode,
                "synthetic_stubs_used": False,
                "verified_asset_count": len(det_tools),
                "assets": det_tools,
            },
            {
                "tools_manifest_path": str(tools_manifest_path.resolve()),
                "tools_manifest_sha256": real_check["manifest_sha256"],
                "assets": op_tools,
            },
            resolved_paths,
        )

    # Synthetic Gate 0 stub verifier (strictly forbidden in live-offline!)
    if mode != "synthetic-gate0":
        raise RuntimeError(f"ERR_SYNTHETIC_STUBS_FORBIDDEN_IN_MODE:{mode}")
    if tools_manifest_path is None:
        raise RuntimeError("ERR_MISSING_SYNTHETIC_TOOLS_MANIFEST")
    _check_regular_non_symlink(tools_manifest_path, "SYNTHETIC_TOOLS_MANIFEST")
    tools_manifest_sha = sha256_file(tools_manifest_path)
    with tools_manifest_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, Mapping) or raw.get("schema") != TOOLS_MANIFEST_SCHEMA:
        raise ValueError(
            f"ERR_SYNTHETIC_TOOLS_SCHEMA_MISMATCH:{raw.get('schema') if isinstance(raw, Mapping) else None!r}"
        )
    if raw.get("synthetic_stub_manifest") is not True:
        raise ValueError("ERR_SYNTHETIC_TOOLS_MANIFEST_FLAG_MISSING")
    raw_assets = raw.get("assets")
    if not isinstance(raw_assets, Mapping):
        raise ValueError("ERR_SYNTHETIC_TOOLS_MISSING_ASSETS")

    missing_keys = sorted(set(REQUIRED_TOOL_ASSET_KEYS) - set(raw_assets.keys()))
    if missing_keys:
        raise ValueError(f"ERR_SYNTHETIC_TOOLS_MISSING_KEYS:{missing_keys}")

    det_tools = {}
    op_tools = {}
    resolved_paths = {}
    for k in REQUIRED_TOOL_ASSET_KEYS:
        entry = raw_assets[k]
        if not isinstance(entry, Mapping):
            raise ValueError(f"ERR_SYNTHETIC_TOOL_ENTRY_NOT_MAPPING:{k}")
        fpath = Path(_validate_nonempty_clean_str(entry.get("path"), f"tools.{k}.path"))
        st = _check_regular_non_symlink(fpath, f"SYNTHETIC_TOOL_{k}")
        exp_bytes = _validate_int(entry.get("bytes"), f"tools.{k}.bytes", min_value=1)
        exp_sha = entry.get("sha256")
        if not is_sha256_hex(exp_sha):
            raise ValueError(f"ERR_SYNTHETIC_TOOL_INVALID_SHA:{k}")
        if st.st_size != exp_bytes:
            raise RuntimeError(f"ERR_SYNTHETIC_TOOL_BYTES_MISMATCH:{k}")
        actual_sha = sha256_file(fpath)
        if actual_sha != exp_sha:
            raise RuntimeError(f"ERR_SYNTHETIC_TOOL_SHA_MISMATCH:{k}")
        # Always require real frozen dualtrack_registry_v3.py even in synthetic Gate 0!
        if k == "dualtrack_registry_v3":
            if actual_sha != EXPECTED_REGISTRY_V3_SHA256:
                raise RuntimeError(
                    f"ERR_REGISTRY_V3_SHA_MISMATCH:actual={actual_sha},expected={EXPECTED_REGISTRY_V3_SHA256}"
                )
        is_stub = k != "dualtrack_registry_v3"
        det_tools[k] = {
            "asset_key": k,
            "bytes": int(st.st_size),
            "sha256": actual_sha,
            "verified": True,
            "is_synthetic_stub": is_stub,
        }
        op_tools[k] = {
            "asset_key": k,
            "path": str(fpath),
            "bytes": int(st.st_size),
            "sha256": actual_sha,
        }
        resolved_paths[k] = fpath

    return (
        {
            "mode": mode,
            "synthetic_stubs_used": True,
            "verified_asset_count": len(det_tools),
            "assets": det_tools,
        },
        {
            "tools_manifest_path": str(tools_manifest_path.resolve()),
            "tools_manifest_sha256": tools_manifest_sha,
            "assets": op_tools,
        },
        resolved_paths,
    )


# ============================================================================
# Isolated Subprocess Wrappers & Strict Parsers (cmscan + mmseqs2)
# ============================================================================


def _run_isolated_tool_subprocess(
    cmd: List[str],
    *,
    timeout_s: int,
    cwd: Path,
    tool_name: str,
) -> Tuple[int, bool, float, str, str]:
    """Run local CPU tool in isolated session with hard process-group SIGKILL timeout."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        close_fds=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout_s, stderr_s = proc.communicate(timeout=timeout_s)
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
            stdout_s, stderr_s = "", f"{tool_name} killed after timeout"
        rc = -signal.SIGKILL
    wall_s = round(time.perf_counter() - t0, 4)
    return rc, timed_out, wall_s, stdout_s, stderr_s


def parse_cmscan_tblout(
    tblout_text: str,
    expected_query_ids: set[str],
    *,
    evalue_threshold: float = DEFAULT_CMSCAN_EVALUE,
) -> Tuple[Dict[str, List[str]], List[str], int]:
    """
    Strictly parse Infernal `cmscan --tblout` output.

    Returns:
        (hits_by_query_id, contradiction_errors, parsed_data_rows)
    """
    hits_map: Dict[str, set[str]] = {qid: set() for qid in expected_query_ids}
    errors: List[str] = []
    parsed_rows = 0

    for lineno, raw_line in enumerate(tblout_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed_rows += 1
        cols = stripped.split()
        if len(cols) < 17:
            errors.append(
                f"CMSCAN_TBLOUT_SHORT_ROW:line={lineno}:cols={len(cols)}"
            )
            continue
        target_acc = cols[1].strip()
        query_name = cols[2].strip()
        evalue_raw = cols[15].strip()

        if query_name not in expected_query_ids:
            errors.append(
                f"CMSCAN_TBLOUT_UNKNOWN_QUERY:line={lineno}:query={query_name!r}"
            )
            continue
        if _RFAM_ACC_RE.fullmatch(target_acc) is None:
            errors.append(
                f"CMSCAN_TBLOUT_INVALID_RFAM_ACC:line={lineno}:acc={target_acc!r}"
            )
            continue
        try:
            evalue = float(evalue_raw)
        except ValueError:
            errors.append(
                f"CMSCAN_TBLOUT_INVALID_EVALUE:line={lineno}:evalue={evalue_raw!r}"
            )
            continue
        if not math.isfinite(evalue) or evalue < 0.0:
            errors.append(
                f"CMSCAN_TBLOUT_NONFINITE_EVALUE:line={lineno}:evalue={evalue_raw!r}"
            )
            continue
        if evalue <= evalue_threshold:
            hits_map[query_name].add(target_acc)

    sorted_hits = {qid: sorted(fams) for qid, fams in sorted(hits_map.items())}
    return sorted_hits, errors, parsed_rows


def run_local_cmscan_rfam(
    rna_sequences_by_chain_key: Mapping[str, str],
    *,
    cmscan_bin: Path,
    rfam_cm_path: Path,
    limits: ToolResourceLimits,
    work_dir: Path,
    batch_label: str = "rna_rfam_scan",
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Execute local `cmscan --tblout` against Rfam 14.9 with hard timeout & failure receipt."""
    ordered_keys = sorted(rna_sequences_by_chain_key.keys())
    expected_set = set(ordered_keys)
    if not ordered_keys:
        return (
            {},
            {
                "tool": "cmscan",
                "batch_label": batch_label,
                "status": "COMPLETED_EMPTY_QUERY_SET",
                "completed": True,
                "returncode": 0,
                "timed_out": False,
                "wall_s": 0.0,
                "error_code": None,
                "query_count": 0,
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": "",
            },
        )

    batch_dir = work_dir / f"cmscan_{batch_label}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = batch_dir / "queries.fasta"
    tblout_path = batch_dir / "cmscan.tblout"

    with fasta_path.open("w", encoding="utf-8") as fh:
        for qid in ordered_keys:
            seq = rna_sequences_by_chain_key[qid].upper().replace("T", "U")
            fh.write(f">{qid}\n{seq}\n")

    cmd = [
        str(cmscan_bin),
        "--cpu",
        str(limits.threads),
        "-E",
        f"{limits.cmscan_evalue_threshold:g}",
        "--tblout",
        str(tblout_path),
        "--noali",
        str(rfam_cm_path),
        str(fasta_path),
    ]
    rc, timed_out, wall_s, _stdout_s, stderr_s = _run_isolated_tool_subprocess(
        cmd,
        timeout_s=limits.max_cmscan_wall_s,
        cwd=batch_dir,
        tool_name="cmscan",
    )

    if timed_out:
        return (
            {},
            {
                "tool": "cmscan",
                "batch_label": batch_label,
                "status": "TIMEOUT",
                "completed": False,
                "returncode": rc,
                "timed_out": True,
                "wall_s": wall_s,
                "error_code": "ERR_CMSCAN_TIMEOUT",
                "query_count": len(ordered_keys),
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if rc != 0:
        return (
            {},
            {
                "tool": "cmscan",
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_CMSCAN_NONZERO_RC",
                "query_count": len(ordered_keys),
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if not tblout_path.is_file():
        return (
            {},
            {
                "tool": "cmscan",
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_CMSCAN_MISSING_TBLOUT",
                "query_count": len(ordered_keys),
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )

    tblout_text = tblout_path.read_text(encoding="utf-8", errors="replace")
    hits_by_qid, parse_errors, parsed_rows = parse_cmscan_tblout(
        tblout_text,
        expected_set,
        evalue_threshold=limits.cmscan_evalue_threshold,
    )
    if parse_errors:
        return (
            {},
            {
                "tool": "cmscan",
                "batch_label": batch_label,
                "status": "PARSE_CONTRADICTION",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_CMSCAN_PARSE_CONTRADICTION",
                "query_count": len(ordered_keys),
                "parsed_hit_rows": parsed_rows,
                "parse_contradictions": parse_errors[:50],
                "stderr_tail": stderr_s[-1000:],
            },
        )

    return (
        hits_by_qid,
        {
            "tool": "cmscan",
            "batch_label": batch_label,
            "status": "COMPLETED",
            "completed": True,
            "returncode": 0,
            "timed_out": False,
            "wall_s": wall_s,
            "error_code": None,
            "query_count": len(ordered_keys),
            "parsed_hit_rows": parsed_rows,
            "parse_contradictions": [],
            "stderr_tail": stderr_s[-500:],
        },
    )


def parse_mmseqs_cluster_tsv(
    tsv_text: str,
    expected_query_ids: set[str],
) -> Tuple[Dict[str, str], List[str], int]:
    """
    Strictly parse mmseqs2 `easy-cluster` 2-column TSV into canonical deterministic cluster IDs.

    Returns:
        (chain_key_to_canonical_cluster_id, errors, parsed_rows)
    """
    rep_to_members: Dict[str, set[str]] = collections.defaultdict(set)
    seen_members: set[str] = set()
    errors: List[str] = []
    parsed_rows = 0

    for lineno, raw_line in enumerate(tsv_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed_rows += 1
        parts = stripped.split("\t")
        if len(parts) != 2:
            errors.append(f"MMSEQS_TSV_BAD_COLUMNS:line={lineno}:cols={len(parts)}")
            continue
        rep_id, mem_id = parts[0].strip(), parts[1].strip()
        if rep_id not in expected_query_ids or mem_id not in expected_query_ids:
            errors.append(
                f"MMSEQS_TSV_UNKNOWN_ID:line={lineno}:rep={rep_id!r}:mem={mem_id!r}"
            )
            continue
        rep_to_members[rep_id].add(rep_id)
        rep_to_members[rep_id].add(mem_id)
        seen_members.add(mem_id)

    missing = sorted(expected_query_ids - seen_members)
    if missing:
        errors.append(
            f"MMSEQS_TSV_MISSING_QUERIES:count={len(missing)}:sample={missing[:5]}"
        )
    if errors:
        return {}, errors, parsed_rows

    # Merge any overlapping representatives into exact connected components for determinism
    adj: Dict[str, set[str]] = {qid: set() for qid in expected_query_ids}
    for members in rep_to_members.values():
        ms = sorted(members)
        anchor = ms[0]
        for other in ms[1:]:
            adj[anchor].add(other)
            adj[other].add(anchor)

    visited: set[str] = set()
    chain_to_cluster: Dict[str, str] = {}
    for start in sorted(expected_query_ids):
        if start in visited:
            continue
        queue: collections.deque[str] = collections.deque([start])
        visited.add(start)
        comp: List[str] = []
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nxt in sorted(adj[curr]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comp.sort()
        cid = "PROT_CLUST_" + hashlib.sha256(
            canonical_json_bytes(comp)
        ).hexdigest()[:16]
        for mid in comp:
            chain_to_cluster[mid] = cid

    return chain_to_cluster, [], parsed_rows


def run_local_mmseqs_protein_clustering(
    protein_sequences_by_chain_key: Mapping[str, str],
    *,
    mmseqs_bin: Path,
    limits: ToolResourceLimits,
    work_dir: Path,
    batch_label: str = "protein_homology",
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Execute local `mmseqs easy-cluster` with hard timeout & failure receipt."""
    ordered_keys = sorted(protein_sequences_by_chain_key.keys())
    expected_set = set(ordered_keys)
    if not ordered_keys:
        return (
            {},
            {
                "tool": "mmseqs",
                "batch_label": batch_label,
                "status": "COMPLETED_EMPTY_QUERY_SET",
                "completed": True,
                "returncode": 0,
                "timed_out": False,
                "wall_s": 0.0,
                "error_code": None,
                "query_count": 0,
                "parsed_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": "",
            },
        )

    batch_dir = work_dir / f"mmseqs_{batch_label}"
    tmp_dir = batch_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = batch_dir / "proteins.fasta"
    out_prefix = batch_dir / "clusters"
    cluster_tsv_path = batch_dir / "clusters_cluster.tsv"

    with fasta_path.open("w", encoding="utf-8") as fh:
        for qid in ordered_keys:
            seq = protein_sequences_by_chain_key[qid].upper()
            fh.write(f">{qid}\n{seq}\n")

    cmd = [
        str(mmseqs_bin),
        "easy-cluster",
        str(fasta_path),
        str(out_prefix),
        str(tmp_dir),
        "--min-seq-id",
        f"{limits.mmseqs_min_seq_id:.4f}",
        "-c",
        f"{limits.mmseqs_coverage:.4f}",
        "--cov-mode",
        str(limits.mmseqs_cov_mode),
        "--threads",
        str(limits.threads),
    ]
    rc, timed_out, wall_s, _stdout_s, stderr_s = _run_isolated_tool_subprocess(
        cmd,
        timeout_s=limits.max_mmseqs_wall_s,
        cwd=batch_dir,
        tool_name="mmseqs",
    )

    if timed_out:
        return (
            {},
            {
                "tool": "mmseqs",
                "batch_label": batch_label,
                "status": "TIMEOUT",
                "completed": False,
                "returncode": rc,
                "timed_out": True,
                "wall_s": wall_s,
                "error_code": "ERR_MMSEQS_TIMEOUT",
                "query_count": len(ordered_keys),
                "parsed_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if rc != 0:
        return (
            {},
            {
                "tool": "mmseqs",
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_MMSEQS_NONZERO_RC",
                "query_count": len(ordered_keys),
                "parsed_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if not cluster_tsv_path.is_file():
        return (
            {},
            {
                "tool": "mmseqs",
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_MMSEQS_MISSING_CLUSTER_TSV",
                "query_count": len(ordered_keys),
                "parsed_rows": 0,
                "parse_contradictions": [],
                "stderr_tail": stderr_s[-1000:],
            },
        )

    tsv_text = cluster_tsv_path.read_text(encoding="utf-8", errors="replace")
    chain_to_cluster, parse_errors, parsed_rows = parse_mmseqs_cluster_tsv(
        tsv_text, expected_set
    )
    if parse_errors:
        return (
            {},
            {
                "tool": "mmseqs",
                "batch_label": batch_label,
                "status": "PARSE_CONTRADICTION",
                "completed": False,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_MMSEQS_PARSE_CONTRADICTION",
                "query_count": len(ordered_keys),
                "parsed_rows": parsed_rows,
                "parse_contradictions": parse_errors[:50],
                "stderr_tail": stderr_s[-1000:],
            },
        )

    return (
        chain_to_cluster,
        {
            "tool": "mmseqs",
            "batch_label": batch_label,
            "status": "COMPLETED",
            "completed": True,
            "returncode": 0,
            "timed_out": False,
            "wall_s": wall_s,
            "error_code": None,
            "query_count": len(ordered_keys),
            "parsed_rows": parsed_rows,
            "parse_contradictions": [],
            "stderr_tail": stderr_s[-500:],
        },
    )


# ============================================================================
# Disjoint Chain Evaluation & Fixed-H80 Identity Reconciliation
# ============================================================================


def evaluate_rna_chain_record(
    chain_record: Mapping[str, Any],
    *,
    local_cmscan_hits: Optional[Mapping[str, List[str]]],
    local_cmscan_receipt: Optional[Mapping[str, Any]],
    min_screenable_rna_nt: int = DEFAULT_MIN_SCREENABLE_RNA_NT,
) -> Dict[str, Any]:
    """
    Evaluate a single RNA chain into one exact disjoint `RnaChainScreeningStatus`.

    Crucial anti-inflation rule:
      - Bare "no hit" WITHOUT `cmscan_completed == True` NEVER becomes `SCREENED_NO_HIT`;
        it becomes `CONTRADICTION` (if explicitly claiming SCREENED_NO_HIT without completed cmscan)
        or `UNASSIGNABLE` / `TOOL_EXECUTION_FAILED`.
    """
    chain_key = str(chain_record.get("chain_key", ""))
    canonical_id = chain_record.get("canonical_chain_id")
    seq = chain_record.get("sequence")
    duplicate_flag = bool(chain_record.get("duplicate_or_collision", False))
    unassignable_flag = bool(chain_record.get("unassignable", False))
    claimed_status = chain_record.get("preexisting_status")
    claimed_families = chain_record.get("preexisting_rfam_families")
    preexisting_cmscan_completed = chain_record.get("preexisting_cmscan_completed")

    # 1. Duplicate / collision takes precedence
    if duplicate_flag:
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "DUPLICATE_OR_COLLISION_IDENTITY",
        }

    # 2. Check explicit preexisting logical contradictions FIRST (fail-closed!)
    if claimed_status is not None:
        if claimed_status == RnaChainScreeningStatus.SCREENED_HIT.value:
            if (
                not isinstance(claimed_families, list)
                or len(claimed_families) == 0
                or preexisting_cmscan_completed is not True
            ):
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_SCREENED_HIT_EMPTY_OR_UNCOMPLETED",
                }
        elif claimed_status == RnaChainScreeningStatus.SCREENED_NO_HIT.value:
            if isinstance(claimed_families, list) and len(claimed_families) > 0:
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_SCREENED_NO_HIT_WITH_NONEMPTY_FAMILIES",
                }
            if preexisting_cmscan_completed is not True:
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_BARE_NO_HIT_WITHOUT_COMPLETED_CMSCAN",
                }

    # 3. Canonical identity check
    if unassignable_flag or not isinstance(canonical_id, str) or not canonical_id.strip():
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "UNASSIGNABLE_CANONICAL_IDENTITY",
        }

    # 4. Sequence availability & length check
    if seq is None or not isinstance(seq, str) or len(seq.strip()) == 0:
        # If preexisting audited complete screening already exists, check whether it's valid
        if (
            claimed_status == RnaChainScreeningStatus.SCREENED_HIT.value
            and isinstance(claimed_families, list)
            and len(claimed_families) > 0
            and preexisting_cmscan_completed is True
        ):
            clean_fams = sorted({str(f).strip() for f in claimed_families if str(f).strip()})
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.SCREENED_HIT.value,
                "rfam_families": clean_fams,
                "cmscan_completed": True,
                "reason": "PREEXISTING_AUDITED_CMSCAN_HIT",
            }
        if (
            claimed_status == RnaChainScreeningStatus.SCREENED_NO_HIT.value
            and preexisting_cmscan_completed is True
            and (claimed_families is None or len(claimed_families) == 0)
        ):
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.SCREENED_NO_HIT.value,
                "rfam_families": [],
                "cmscan_completed": True,
                "reason": "PREEXISTING_AUDITED_CMSCAN_NO_HIT",
            }
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.MISSING_SEQUENCE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "MISSING_RNA_SEQUENCE",
        }

    clean_seq = seq.strip().upper()
    if len(clean_seq) < min_screenable_rna_nt:
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": f"SHORT_RNA_LT_{min_screenable_rna_nt}NT",
        }

    # 5. Local cmscan result resolution (strictly checks receipt completion!)
    if local_cmscan_receipt is not None:
        if not local_cmscan_receipt.get("completed", False):
            err_code = local_cmscan_receipt.get("error_code") or "ERR_CMSCAN_FAILED"
            if local_cmscan_receipt.get("status") == "PARSE_CONTRADICTION":
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": err_code,
                }
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
                "rfam_families": [],
                "cmscan_completed": False,
                "reason": err_code,
            }
        if local_cmscan_hits is not None and chain_key in local_cmscan_hits:
            fams = sorted({str(f).strip() for f in local_cmscan_hits[chain_key] if str(f).strip()})
            if fams:
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.SCREENED_HIT.value,
                    "rfam_families": fams,
                    "cmscan_completed": True,
                    "reason": "LOCAL_CMSCAN_VERIFIED_HIT",
                }
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.SCREENED_NO_HIT.value,
                "rfam_families": [],
                "cmscan_completed": True,
                "reason": "LOCAL_CMSCAN_VERIFIED_NO_HIT",
            }

    # 6. Fallback to preexisting audited complete screening if local scan was not invoked on this chain
    if (
        claimed_status == RnaChainScreeningStatus.SCREENED_HIT.value
        and isinstance(claimed_families, list)
        and len(claimed_families) > 0
        and preexisting_cmscan_completed is True
    ):
        clean_fams = sorted({str(f).strip() for f in claimed_families if str(f).strip()})
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.SCREENED_HIT.value,
            "rfam_families": clean_fams,
            "cmscan_completed": True,
            "reason": "PREEXISTING_AUDITED_CMSCAN_HIT",
        }
    if (
        claimed_status == RnaChainScreeningStatus.SCREENED_NO_HIT.value
        and preexisting_cmscan_completed is True
        and (claimed_families is None or len(claimed_families) == 0)
    ):
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.SCREENED_NO_HIT.value,
            "rfam_families": [],
            "cmscan_completed": True,
            "reason": "PREEXISTING_AUDITED_CMSCAN_NO_HIT",
        }

    return {
        "chain_key": chain_key,
        "canonical_chain_id": canonical_id,
        "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
        "rfam_families": [],
        "cmscan_completed": False,
        "reason": "NO_AUDITED_CMSCAN_RECORD",
    }


def evaluate_protein_chain_record(
    chain_record: Mapping[str, Any],
    *,
    local_mmseqs_clusters: Optional[Mapping[str, str]],
    local_mmseqs_receipt: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a single protein chain into one exact disjoint `ProteinChainScreeningStatus`."""
    chain_key = str(chain_record.get("chain_key", ""))
    canonical_id = chain_record.get("canonical_chain_id")
    seq = chain_record.get("sequence")
    duplicate_flag = bool(chain_record.get("duplicate_or_collision", False))
    unassignable_flag = bool(chain_record.get("unassignable", False))
    pre_cluster = chain_record.get("preexisting_protein_cluster_id")
    pre_completed = chain_record.get("preexisting_mmseqs_completed")

    if duplicate_flag:
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "DUPLICATE_OR_COLLISION_IDENTITY",
        }
    if pre_cluster is not None and pre_completed is not True:
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.CONTRADICTION.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "CONTRADICTION_PROTEIN_CLUSTER_WITHOUT_COMPLETED_MMSEQS",
        }
    if unassignable_flag or not isinstance(canonical_id, str) or not canonical_id.strip():
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "UNASSIGNABLE_CANONICAL_IDENTITY",
        }
    if seq is None or not isinstance(seq, str) or len(seq.strip()) == 0:
        if isinstance(pre_cluster, str) and pre_cluster.strip() and pre_completed is True:
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.SCREENED_CLUSTERED.value,
                "protein_cluster_id": pre_cluster.strip(),
                "mmseqs_completed": True,
                "reason": "PREEXISTING_AUDITED_MMSEQS_CLUSTER",
            }
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.MISSING_SEQUENCE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "MISSING_PROTEIN_SEQUENCE",
        }

    if local_mmseqs_receipt is not None:
        if not local_mmseqs_receipt.get("completed", False):
            err_code = local_mmseqs_receipt.get("error_code") or "ERR_MMSEQS_FAILED"
            if local_mmseqs_receipt.get("status") == "PARSE_CONTRADICTION":
                return {
                    "chain_key": chain_key,
                    "canonical_chain_id": canonical_id,
                    "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                    "protein_cluster_id": None,
                    "mmseqs_completed": False,
                    "reason": err_code,
                }
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": err_code,
            }
        if local_mmseqs_clusters is not None and chain_key in local_mmseqs_clusters:
            return {
                "chain_key": chain_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.SCREENED_CLUSTERED.value,
                "protein_cluster_id": local_mmseqs_clusters[chain_key],
                "mmseqs_completed": True,
                "reason": "LOCAL_MMSEQS_VERIFIED_CLUSTER",
            }

    if isinstance(pre_cluster, str) and pre_cluster.strip() and pre_completed is True:
        return {
            "chain_key": chain_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.SCREENED_CLUSTERED.value,
            "protein_cluster_id": pre_cluster.strip(),
            "mmseqs_completed": True,
            "reason": "PREEXISTING_AUDITED_MMSEQS_CLUSTER",
        }

    return {
        "chain_key": chain_key,
        "canonical_chain_id": canonical_id,
        "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
        "protein_cluster_id": None,
        "mmseqs_completed": False,
        "reason": "NO_AUDITED_MMSEQS_RECORD",
    }


def _aggregate_rna_entry_status(chain_results: Sequence[Mapping[str, Any]]) -> str:
    """Collapse per-chain disjoint RNA statuses into one worst-case entry-level status."""
    if not chain_results:
        return H80EntryReconcileStatus.UNASSIGNABLE.value
    statuses = {c["status"] for c in chain_results}
    # Priority order: CONTRADICTION > TOOL_EXECUTION_FAILED > DUPLICATE_OR_COLLISION >
    #                 MISSING_SEQUENCE > UNASSIGNABLE > UNSCREENED_SHORT_RNA > COMPLETE
    for fatal_status in (
        RnaChainScreeningStatus.CONTRADICTION.value,
        RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
        RnaChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
        RnaChainScreeningStatus.MISSING_SEQUENCE.value,
        RnaChainScreeningStatus.UNASSIGNABLE.value,
        RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value,
    ):
        if fatal_status in statuses:
            return fatal_status
    # Every chain is SCREENED_HIT or SCREENED_NO_HIT with cmscan_completed == True
    if not all(c.get("cmscan_completed") is True for c in chain_results):
        return H80EntryReconcileStatus.CONTRADICTION.value
    if RnaChainScreeningStatus.SCREENED_HIT.value in statuses:
        return H80EntryReconcileStatus.COMPLETE_SCREENED_HIT.value
    return H80EntryReconcileStatus.COMPLETE_SCREENED_NO_HIT.value


def _aggregate_protein_entry_status(chain_results: Sequence[Mapping[str, Any]]) -> str:
    """Collapse per-chain disjoint protein statuses into one worst-case entry-level status."""
    if not chain_results:
        return H80EntryReconcileStatus.UNASSIGNABLE.value
    statuses = {c["status"] for c in chain_results}
    for fatal_status in (
        ProteinChainScreeningStatus.CONTRADICTION.value,
        ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
        ProteinChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
        ProteinChainScreeningStatus.MISSING_SEQUENCE.value,
        ProteinChainScreeningStatus.UNASSIGNABLE.value,
    ):
        if fatal_status in statuses:
            return fatal_status
    if not all(c.get("mmseqs_completed") is True for c in chain_results):
        return H80EntryReconcileStatus.CONTRADICTION.value
    return H80EntryReconcileStatus.COMPLETE_PROTEIN_CLUSTERED.value


def _coverage_label_from_counts(assessed: int, total: int, has_fatal: bool) -> str:
    if total <= 0 or assessed == 0:
        return "UNKNOWN"
    if assessed == total and not has_fatal:
        return "COMPLETE"
    return "PARTIAL"


def reconcile_h80_panel(
    h80_items: Sequence[Mapping[str, Any]],
    *,
    local_cmscan_hits: Optional[Mapping[str, List[str]]],
    local_cmscan_receipt: Optional[Mapping[str, Any]],
    local_mmseqs_clusters: Optional[Mapping[str, str]],
    local_mmseqs_receipt: Optional[Mapping[str, Any]],
    min_screenable_rna_nt: int = DEFAULT_MIN_SCREENABLE_RNA_NT,
    require_exact_80: bool = True,
) -> Tuple[Dict[str, Any], set[str], set[str]]:
    """
    Fixed-H80 item-by-item identity reconciliation separating H80 Protein vs H80 RNA-Rfam.

    Returns:
        (h80_reconciliation_dict, h80_verified_rfam_families, h80_verified_protein_clusters)
    """
    if isinstance(h80_items, (str, bytes)) or not isinstance(h80_items, Sequence):
        raise ValueError("h80_items must be a sequence of H80 item records")
    n_total = len(h80_items)
    if require_exact_80 and n_total != 80:
        raise ValueError(
            f"ERR_H80_PANEL_SIZE_MISMATCH:expected=80,actual={n_total}"
        )
    if n_total == 0:
        raise ValueError("ERR_H80_PANEL_EMPTY")

    # Detect duplicate H80 entry IDs
    id_counts = collections.Counter(str(item.get("h80_id", "")).strip() for item in h80_items)

    prot_entry_status_counts: Dict[str, int] = {
        H80EntryReconcileStatus.COMPLETE_PROTEIN_CLUSTERED.value: 0,
        H80EntryReconcileStatus.MISSING_SEQUENCE.value: 0,
        H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value: 0,
        H80EntryReconcileStatus.UNASSIGNABLE.value: 0,
        H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value: 0,
        H80EntryReconcileStatus.CONTRADICTION.value: 0,
    }
    rna_entry_status_counts_after: Dict[str, int] = {
        H80EntryReconcileStatus.COMPLETE_SCREENED_HIT.value: 0,
        H80EntryReconcileStatus.COMPLETE_SCREENED_NO_HIT.value: 0,
        H80EntryReconcileStatus.UNSCREENED_SHORT_RNA.value: 0,
        H80EntryReconcileStatus.UNASSIGNABLE.value: 0,
        H80EntryReconcileStatus.MISSING_SEQUENCE.value: 0,
        H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value: 0,
        H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value: 0,
        H80EntryReconcileStatus.CONTRADICTION.value: 0,
    }
    rna_entry_status_counts_before: Dict[str, int] = dict(rna_entry_status_counts_after)

    rna_chain_status_counts: Dict[str, int] = {s.value: 0 for s in RnaChainScreeningStatus}
    prot_chain_status_counts: Dict[str, int] = {s.value: 0 for s in ProteinChainScreeningStatus}

    h80_verified_rfam_families: set[str] = set()
    h80_verified_protein_clusters: set[str] = set()

    rna_gap_buckets: Dict[str, List[str]] = {
        "missing_h80_rna_ids": [],
        "unscreened_short_h80_rna_ids": [],
        "unassignable_h80_rna_ids": [],
        "duplicate_or_collision_h80_rna_ids": [],
        "failed_h80_rna_ids": [],
        "contradiction_h80_rna_ids": [],
    }
    prot_gap_buckets: Dict[str, List[str]] = {
        "missing_h80_protein_ids": [],
        "unassignable_h80_protein_ids": [],
        "duplicate_or_collision_h80_protein_ids": [],
        "failed_h80_protein_ids": [],
        "contradiction_h80_protein_ids": [],
    }

    before_complete_ids: List[str] = []
    after_complete_ids: List[str] = []
    prot_complete_ids: List[str] = []
    per_item_records: List[Dict[str, Any]] = []

    sorted_items = sorted(
        enumerate(h80_items),
        key=lambda pair: (str(pair[1].get("h80_id", "")), pair[0]),
    )

    for _orig_idx, item in sorted_items:
        h80_id = str(item.get("h80_id", "")).strip()
        item_dup = (not h80_id) or (id_counts[h80_id] > 1) or bool(item.get("duplicate_or_collision", False))

        raw_prot_chains = item.get("protein_chains", [])
        raw_rna_chains = item.get("rna_chains", [])
        if not isinstance(raw_prot_chains, list) or not isinstance(raw_rna_chains, list):
            raise ValueError(f"ERR_H80_CHAINS_NOT_LIST:{h80_id}")

        # Check duplicate canonical chain IDs within entry
        prot_canon_counts = collections.Counter(
            str(c.get("canonical_chain_id", "")).strip()
            for c in raw_prot_chains
            if isinstance(c, Mapping) and str(c.get("canonical_chain_id", "")).strip()
        )
        rna_canon_counts = collections.Counter(
            str(c.get("canonical_chain_id", "")).strip()
            for c in raw_rna_chains
            if isinstance(c, Mapping) and str(c.get("canonical_chain_id", "")).strip()
        )

        # Evaluate protein chains
        prot_evals: List[Dict[str, Any]] = []
        for c in raw_prot_chains:
            c_copy = dict(c)
            cid = str(c_copy.get("canonical_chain_id", "")).strip()
            if item_dup or (cid and prot_canon_counts[cid] > 1):
                c_copy["duplicate_or_collision"] = True
            ev = evaluate_protein_chain_record(
                c_copy,
                local_mmseqs_clusters=local_mmseqs_clusters,
                local_mmseqs_receipt=local_mmseqs_receipt,
            )
            prot_evals.append(ev)
            prot_chain_status_counts[ev["status"]] += 1
            if ev["protein_cluster_id"]:
                h80_verified_protein_clusters.add(ev["protein_cluster_id"])

        if item_dup:
            prot_entry_status = H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value
        else:
            prot_entry_status = _aggregate_protein_entry_status(prot_evals)
        prot_entry_status_counts[prot_entry_status] += 1

        if prot_entry_status == H80EntryReconcileStatus.COMPLETE_PROTEIN_CLUSTERED.value:
            prot_complete_ids.append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.MISSING_SEQUENCE.value:
            prot_gap_buckets["missing_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value:
            prot_gap_buckets["duplicate_or_collision_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value:
            prot_gap_buckets["failed_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.CONTRADICTION.value:
            prot_gap_buckets["contradiction_h80_protein_ids"].append(h80_id)
        else:
            prot_gap_buckets["unassignable_h80_protein_ids"].append(h80_id)

        # Evaluate RNA chains BEFORE local cmscan (preexisting only) and AFTER local cmscan
        rna_evals_before: List[Dict[str, Any]] = []
        rna_evals_after: List[Dict[str, Any]] = []
        item_rfam_fams: set[str] = set()
        for c in raw_rna_chains:
            c_copy = dict(c)
            cid = str(c_copy.get("canonical_chain_id", "")).strip()
            if item_dup or (cid and rna_canon_counts[cid] > 1):
                c_copy["duplicate_or_collision"] = True

            ev_before = evaluate_rna_chain_record(
                c_copy,
                local_cmscan_hits=None,
                local_cmscan_receipt=None,
                min_screenable_rna_nt=min_screenable_rna_nt,
            )
            ev_after = evaluate_rna_chain_record(
                c_copy,
                local_cmscan_hits=local_cmscan_hits,
                local_cmscan_receipt=local_cmscan_receipt,
                min_screenable_rna_nt=min_screenable_rna_nt,
            )
            rna_evals_before.append(ev_before)
            rna_evals_after.append(ev_after)
            rna_chain_status_counts[ev_after["status"]] += 1
            for fam in ev_after["rfam_families"]:
                item_rfam_fams.add(fam)
                h80_verified_rfam_families.add(fam)

        if item_dup:
            rna_status_before = H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value
            rna_status_after = H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value
        else:
            rna_status_before = _aggregate_rna_entry_status(rna_evals_before)
            rna_status_after = _aggregate_rna_entry_status(rna_evals_after)

        rna_entry_status_counts_before[rna_status_before] += 1
        rna_entry_status_counts_after[rna_status_after] += 1

        complete_rna_statuses = (
            H80EntryReconcileStatus.COMPLETE_SCREENED_HIT.value,
            H80EntryReconcileStatus.COMPLETE_SCREENED_NO_HIT.value,
        )
        if rna_status_before in complete_rna_statuses:
            before_complete_ids.append(h80_id)
        if rna_status_after in complete_rna_statuses:
            after_complete_ids.append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.MISSING_SEQUENCE.value:
            rna_gap_buckets["missing_h80_rna_ids"].append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.UNSCREENED_SHORT_RNA.value:
            rna_gap_buckets["unscreened_short_h80_rna_ids"].append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value:
            rna_gap_buckets["duplicate_or_collision_h80_rna_ids"].append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value:
            rna_gap_buckets["failed_h80_rna_ids"].append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.CONTRADICTION.value:
            rna_gap_buckets["contradiction_h80_rna_ids"].append(h80_id)
        else:
            rna_gap_buckets["unassignable_h80_rna_ids"].append(h80_id)

        per_item_records.append(
            {
                "h80_id": h80_id,
                "protein_status": prot_entry_status,
                "rna_rfam_status_before_local_cmscan": rna_status_before,
                "rna_rfam_status_after_local_cmscan": rna_status_after,
                "protein_chain_count": len(prot_evals),
                "rna_chain_count": len(rna_evals_after),
                "verified_rfam_families": sorted(item_rfam_fams),
                "verified_protein_clusters": sorted(
                    {e["protein_cluster_id"] for e in prot_evals if e["protein_cluster_id"]}
                ),
            }
        )

    for b in rna_gap_buckets.values():
        b.sort()
    for b in prot_gap_buckets.values():
        b.sort()

    x_prot = len(prot_complete_ids)
    x_rna_before = len(before_complete_ids)
    x_rna_after = len(after_complete_ids)

    prot_contradictions = prot_entry_status_counts[H80EntryReconcileStatus.CONTRADICTION.value]
    prot_tool_fails = prot_entry_status_counts[H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value]
    rna_contradictions = rna_entry_status_counts_after[H80EntryReconcileStatus.CONTRADICTION.value]
    rna_tool_fails = rna_entry_status_counts_after[H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value]

    prot_cov = _coverage_label_from_counts(
        x_prot, n_total, has_fatal=(prot_contradictions > 0 or prot_tool_fails > 0)
    )
    rna_cov_before = _coverage_label_from_counts(x_rna_before, n_total, has_fatal=False)
    rna_cov_after = _coverage_label_from_counts(
        x_rna_after, n_total, has_fatal=(rna_contradictions > 0 or rna_tool_fails > 0)
    )

    all_unresolved_rna = sorted(
        hid for bucket in rna_gap_buckets.values() for hid in bucket
    )
    all_unresolved_prot = sorted(
        hid for bucket in prot_gap_buckets.values() for hid in bucket
    )
    newly_resolved_rna = sorted(set(after_complete_ids) - set(before_complete_ids))

    # Explicit conservation checks (zero ast.Assert)
    if sum(prot_entry_status_counts.values()) != n_total:
        raise RuntimeError("ERR_H80_PROTEIN_DENOMINATOR_CONSERVATION_BROKEN")
    if sum(rna_entry_status_counts_after.values()) != n_total:
        raise RuntimeError("ERR_H80_RNA_DENOMINATOR_CONSERVATION_BROKEN")
    if x_prot + len(all_unresolved_prot) != n_total:
        raise RuntimeError("ERR_H80_PROTEIN_GAP_CONSERVATION_BROKEN")
    if x_rna_after + len(all_unresolved_rna) != n_total:
        raise RuntimeError("ERR_H80_RNA_GAP_CONSERVATION_BROKEN")

    reconciliation = {
        "total_h80_items": n_total,
        "require_exact_80": require_exact_80,
        "zero_protein_substitution_for_rna_confirmed": True,
        "contradiction_count": prot_contradictions + rna_contradictions,
        "tool_execution_failure_count": prot_tool_fails + rna_tool_fails,
        "h80_protein": {
            "modality": "H80_PROTEIN",
            "assessed_count": x_prot,
            "unresolved_count": n_total - x_prot,
            "total_count": n_total,
            "effective_coverage": prot_cov,
            "entry_status_counts": prot_entry_status_counts,
            "chain_status_counts": prot_chain_status_counts,
            "verified_protein_cluster_count": len(h80_verified_protein_clusters),
            "never_substitutes_for_rna_rfam": True,
            "gaps": {
                **prot_gap_buckets,
                "all_unresolved_h80_protein_ids": all_unresolved_prot,
            },
        },
        "h80_rna_rfam": {
            "modality": "H80_RNA_RFAM",
            "assessed_count": x_rna_after,
            "unresolved_count": n_total - x_rna_after,
            "total_count": n_total,
            "effective_coverage": rna_cov_after,
            "entry_status_counts": rna_entry_status_counts_after,
            "chain_status_counts": rna_chain_status_counts,
            "verified_rfam_family_count": len(h80_verified_rfam_families),
            "verified_rfam_families": sorted(h80_verified_rfam_families),
            "bare_no_hit_prohibited_without_completed_cmscan": True,
            "coverage_transition": {
                "before_local_cmscan": {
                    "assessed_count": x_rna_before,
                    "unresolved_count": n_total - x_rna_before,
                    "total_count": n_total,
                    "effective_coverage": rna_cov_before,
                    "entry_status_counts": rna_entry_status_counts_before,
                },
                "after_local_cmscan": {
                    "assessed_count": x_rna_after,
                    "unresolved_count": n_total - x_rna_after,
                    "total_count": n_total,
                    "effective_coverage": rna_cov_after,
                    "entry_status_counts": rna_entry_status_counts_after,
                },
                "newly_resolved_count": len(newly_resolved_rna),
                "newly_resolved_h80_ids": newly_resolved_rna,
            },
            "gaps": {
                **rna_gap_buckets,
                "all_unresolved_h80_rna_ids": all_unresolved_rna,
            },
        },
        "items": per_item_records,
    }
    return reconciliation, h80_verified_rfam_families, h80_verified_protein_clusters


# ============================================================================
# Live-Offline Cryptographic Authorization Receipt Gate
# ============================================================================


def verify_live_offline_authorization_receipt(
    receipt_path: Path,
    *,
    run_id: str,
    worker_path: Path,
    controller_path: Path,
    spec_path: Path,
    registry_v3_sha256: str,
    whitelist_manifest_sha256: str,
    tools_manifest_sha256: str,
    output_dir: Path,
    ledger_dir: Path,
    limits: ToolResourceLimits,
) -> Dict[str, Any]:
    """Strictly validate cryptographic authorization receipt for `--mode live-offline`."""
    _check_regular_non_symlink(receipt_path, "AUTHORIZATION_RECEIPT")
    receipt_sha = sha256_file(receipt_path)
    with receipt_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, Mapping):
        raise RuntimeError("ERR_AUTH_RECEIPT_NOT_MAPPING")

    if raw.get("schema") != AUTH_RECEIPT_SCHEMA:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_SCHEMA_MISMATCH:actual={raw.get('schema')!r},"
            f"expected={AUTH_RECEIPT_SCHEMA!r}"
        )
    if raw.get("authorization_status") != AUTH_STATUS_REQUIRED:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_STATUS_DENIED:actual={raw.get('authorization_status')!r}"
        )
    if raw.get("zero_coordinates_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_ZERO_COORDINATES_NOT_CONFIRMED")
    if raw.get("zero_network_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_ZERO_NETWORK_NOT_CONFIRMED")
    if raw.get("zero_gpu_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_ZERO_GPU_NOT_CONFIRMED")

    if raw.get("run_id") != run_id:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_RUN_ID_MISMATCH:receipt={raw.get('run_id')!r},actual={run_id!r}"
        )

    _check_regular_non_symlink(worker_path, "LIVE_WORKER")
    _check_regular_non_symlink(controller_path, "LIVE_CONTROLLER")
    _check_regular_non_symlink(spec_path, "LIVE_SPEC")

    live_worker_sha = sha256_file(worker_path)
    live_controller_sha = sha256_file(controller_path)
    live_spec_sha = sha256_file(spec_path)

    bindings = [
        ("worker_sha256", live_worker_sha),
        ("controller_sha256", live_controller_sha),
        ("spec_sha256", live_spec_sha),
        ("registry_v3_sha256", registry_v3_sha256),
        ("whitelist_manifest_sha256", whitelist_manifest_sha256),
        ("tools_manifest_sha256", tools_manifest_sha256),
    ]
    for key, expected_val in bindings:
        actual_val = raw.get(key)
        if not is_sha256_hex(actual_val) or actual_val != expected_val:
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_BINDING_MISMATCH:{key}:"
                f"receipt={actual_val!r},expected={expected_val!r}"
            )

    rec_out_dir = raw.get("output_dir")
    rec_ledger_dir = raw.get("ledger_dir")
    if not isinstance(rec_out_dir, str) or os.path.normpath(os.path.abspath(rec_out_dir)) != os.path.normpath(os.path.abspath(str(output_dir))):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_OUTPUT_DIR_MISMATCH:receipt={rec_out_dir!r},actual={str(output_dir)!r}"
        )
    if not isinstance(rec_ledger_dir, str) or os.path.normpath(os.path.abspath(rec_ledger_dir)) != os.path.normpath(os.path.abspath(str(ledger_dir))):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_LEDGER_DIR_MISMATCH:receipt={rec_ledger_dir!r},actual={str(ledger_dir)!r}"
        )

    rec_max_wall = _validate_int(
        raw.get("max_wall_s"), "receipt.max_wall_s", min_value=1, max_value=86400
    )
    if limits.max_total_wall_s > rec_max_wall:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_MAX_WALL_EXCEEDED:requested={limits.max_total_wall_s},receipt={rec_max_wall}"
        )

    return {
        "required": True,
        "verified": True,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": receipt_sha,
        "run_id": run_id,
        "authorization_status": AUTH_STATUS_REQUIRED,
        "max_wall_s": rec_max_wall,
    }


# ============================================================================
# Core End-to-End Stage-1B-1 Audit Orchestrator
# ============================================================================


def _extract_bundle_tables(
    loaded_by_source_id: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect H80 items, candidate records, explicit conflict edges, and optional config from verified whitelist sources."""
    h80_items: List[Dict[str, Any]] = []
    candidate_items: List[Dict[str, Any]] = []
    explicit_edges: List[Dict[str, Any]] = []
    registry_config_overrides: Dict[str, Any] = {}

    for source_id, info in sorted(loaded_by_source_id.items()):
        role = info["role"]
        payload = info["payload"]
        if role == "H80_PANEL_MANIFEST":
            items = payload.get("items") if isinstance(payload, Mapping) else payload
            if not isinstance(items, list):
                raise ValueError(f"ERR_H80_SOURCE_MISSING_ITEMS:{source_id}")
            h80_items.extend(items)
        elif role == "CANDIDATE_METADATA_TABLE":
            recs = payload.get("records") if isinstance(payload, Mapping) else payload
            if not isinstance(recs, list):
                raise ValueError(f"ERR_CANDIDATE_SOURCE_MISSING_RECORDS:{source_id}")
            candidate_items.extend(recs)
            if isinstance(payload, Mapping) and isinstance(payload.get("registry_config_overrides"), Mapping):
                registry_config_overrides.update(dict(payload["registry_config_overrides"]))
        elif role == "EXPLICIT_CONFLICT_EDGES_TABLE":
            edges = payload.get("edges") if isinstance(payload, Mapping) else payload
            if not isinstance(edges, list):
                raise ValueError(f"ERR_EDGES_SOURCE_MISSING_EDGES:{source_id}")
            explicit_edges.extend(edges)
        elif role in (
            "PREEXISTING_RFAM_TABLE",
            "PREEXISTING_PROTEIN_CLUSTER_TABLE",
            "CARD5_CARD6_AUDIT_TABLE",
            "PROTECTED_DEDUP_MANIFEST",
            "SEQUENCE_METADATA_JSON",
        ):
            # Auxiliary validated tables remain verified in whitelist_audit
            continue
        else:
            raise ValueError(f"ERR_UNHANDLED_WHITELIST_ROLE:{role}")

    if not h80_items:
        raise ValueError("ERR_NO_H80_PANEL_ITEMS_IN_WHITELIST")
    if not candidate_items:
        raise ValueError("ERR_NO_CANDIDATE_RECORDS_IN_WHITELIST")
    return h80_items, candidate_items, explicit_edges, registry_config_overrides


def _classify_date_window_for_gaps(
    release_date: Optional[str],
    v3_mod: Any,
    v3_cfg: Any,
) -> str:
    if not isinstance(release_date, str):
        return "INVALID_OR_MISSING_DATE"
    try:
        d = v3_mod.parse_strict_iso_date(release_date)
    except ValueError:
        return "INVALID_OR_MISSING_DATE"
    pre_max = v3_mod.parse_strict_iso_date(v3_cfg.pre_cutoff_max_date)
    b_start = v3_mod.parse_strict_iso_date(v3_cfg.b_test_start_date)
    b_end = v3_mod.parse_strict_iso_date(v3_cfg.b_test_end_date)
    a_start = v3_mod.parse_strict_iso_date(v3_cfg.a_test_start_date)
    a_end = v3_mod.parse_strict_iso_date(v3_cfg.a_test_end_date)
    if d <= pre_max:
        return "PRE_CUTOFF"
    if b_start <= d <= b_end:
        return "B_TEST_WINDOW"
    if a_start <= d <= a_end:
        return "A_TEST_WINDOW"
    return "POST_A_TEST_WINDOW"


def execute_stage1b1_metadata_audit(
    *,
    mode: str,
    whitelist_manifest_path: Path,
    tools_manifest_path: Path,
    output_path: Path,
    run_id: str,
    limits: ToolResourceLimits,
    require_exact_80: bool = True,
    allow_synthetic_tool_stubs: bool = False,
    authorization_receipt_path: Optional[Path] = None,
    ledger_dir: Optional[Path] = None,
    vault_probe_path: Path = VAULT_EACCES_PROBE_PATH,
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
) -> Dict[str, Any]:
    """Run complete offline pure-CPU Stage-1B-1 metadata audit and return full report envelope."""
    t0_ns = time.perf_counter_ns()
    enforce_zero_gpu_environment()
    limits.validate()

    if mode not in ("synthetic-gate0", "live-offline"):
        raise ValueError(f"ERR_INVALID_MODE:{mode!r}")
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        raise ValueError(f"ERR_INVALID_RUN_ID:{run_id!r}")

    # Step 1: Verify frozen dualtrack_registry_v3.py SHA-256 BEFORE importing!
    v3_mod, v3_meta = load_verified_dualtrack_registry_v3()

    # Step 2: Enforce live-offline security boundaries BEFORE touching any input data!
    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = sorted(os.getgroups())
    eacces_probe = probe_vault_eacces(vault_probe_path)

    if mode == "live-offline":
        if allow_synthetic_tool_stubs:
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS")
        if not require_exact_80:
            raise RuntimeError("ERR_LIVE_MODE_REQUIRES_EXACT_H80")
        if (uid, euid, gid, egid) != (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID) or groups != []:
            raise RuntimeError(
                f"ERR_LIVE_MODE_REQUIRES_NOBODY:"
                f"uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}"
            )
        if vault_probe_path.resolve() != VAULT_EACCES_PROBE_PATH.resolve():
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_VAULT_PROBE_PATH")
        if not eacces_probe["eacces_confirmed"]:
            raise RuntimeError(
                f"ERR_LIVE_MODE_EACCES_NOT_CONFIRMED:{eacces_probe['reason']}"
            )
        if authorization_receipt_path is None:
            raise RuntimeError("ERR_LIVE_MODE_MISSING_AUTHORIZATION_RECEIPT")
        if ledger_dir is None:
            raise RuntimeError("ERR_LIVE_MODE_MISSING_LEDGER_DIR")

    # Step 3: Validate pinned local tools & indexes
    det_tools_audit, op_tools_audit, resolved_tool_paths = verify_pinned_local_tools_manifest(
        tools_manifest_path,
        mode=mode,
        allow_synthetic_tool_stubs=allow_synthetic_tool_stubs,
    )

    # Step 4: Validate input whitelist manifest (anti-leakage firewall)
    det_whitelist_audit, op_whitelist_audit, loaded_by_source_id = (
        validate_input_whitelist_manifest(whitelist_manifest_path, mode=mode)
    )

    # Step 5: Verify cryptographic authorization receipt in live-offline
    if mode == "live-offline":
        if authorization_receipt_path is None or ledger_dir is None:
            raise RuntimeError("ERR_LIVE_MODE_MISSING_RECEIPT_OR_LEDGER_DIR")
        auth_verification = verify_live_offline_authorization_receipt(
            authorization_receipt_path,
            run_id=run_id,
            worker_path=Path(__file__).resolve(),
            controller_path=controller_path,
            spec_path=spec_path,
            registry_v3_sha256=v3_meta["sha256"],
            whitelist_manifest_sha256=op_whitelist_audit["manifest_sha256"],
            tools_manifest_sha256=op_tools_audit["tools_manifest_sha256"],
            output_dir=output_path.resolve().parent,
            ledger_dir=ledger_dir,
            limits=limits,
        )
    else:
        auth_verification = {"required": False, "mode": mode}

    # Step 6: Extract validated tables
    h80_items, candidate_items, explicit_edges_raw, cfg_overrides = _extract_bundle_tables(
        loaded_by_source_id
    )

    if mode == "synthetic-gate0":
        for item in h80_items:
            hid = str(item.get("h80_id", ""))
            if not hid.startswith("SYN_"):
                raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_H80_ID:{hid!r}")
        for rec in candidate_items:
            eid = str(rec.get("entry_id", ""))
            if not eid.startswith("SYN_"):
                raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_ENTRY_ID:{eid!r}")

    # Step 7: Collect screenable protein & RNA sequences across BOTH H80 and all candidates
    all_protein_seqs: Dict[str, str] = {}
    all_rna_seqs: Dict[str, str] = {}

    def _register_chain_sequences(records_list: Sequence[Mapping[str, Any]], id_field: str) -> None:
        for item in records_list:
            if item.get("duplicate_or_collision"):
                continue
            for pc in item.get("protein_chains", []):
                if not isinstance(pc, Mapping) or pc.get("duplicate_or_collision") or pc.get("unassignable"):
                    continue
                ck = str(pc.get("chain_key", "")).strip()
                seq = pc.get("sequence")
                if ck and isinstance(seq, str) and len(seq.strip()) > 0:
                    if ck in all_protein_seqs and all_protein_seqs[ck] != seq.strip().upper():
                        raise ValueError(
                            f"ERR_CONFLICTING_SEQUENCE_FOR_CHAIN_KEY:{id_field}:{ck}"
                        )
                    all_protein_seqs[ck] = seq.strip().upper()
            for rc in item.get("rna_chains", []):
                if not isinstance(rc, Mapping) or rc.get("duplicate_or_collision") or rc.get("unassignable"):
                    continue
                ck = str(rc.get("chain_key", "")).strip()
                seq = rc.get("sequence")
                if ck and isinstance(seq, str) and len(seq.strip()) >= limits.min_screenable_rna_nt:
                    norm_seq = seq.strip().upper().replace("T", "U")
                    if ck in all_rna_seqs and all_rna_seqs[ck] != norm_seq:
                        raise ValueError(
                            f"ERR_CONFLICTING_SEQUENCE_FOR_CHAIN_KEY:{id_field}:{ck}"
                        )
                    all_rna_seqs[ck] = norm_seq

    _register_chain_sequences(h80_items, "h80_id")
    _register_chain_sequences(candidate_items, "entry_id")

    # Step 8: Execute isolated local mmseqs2 & cmscan subprocesses in temporary scratch dir
    tool_receipts: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="stage1b1_tools_") as tmp_work_str:
        tmp_work_dir = Path(tmp_work_str)
        mmseqs_clusters, mmseqs_receipt = run_local_mmseqs_protein_clustering(
            all_protein_seqs,
            mmseqs_bin=resolved_tool_paths["mmseqs_bin"],
            limits=limits,
            work_dir=tmp_work_dir,
            batch_label="global_protein_homology",
        )
        tool_receipts.append(mmseqs_receipt)

        cmscan_hits, cmscan_receipt = run_local_cmscan_rfam(
            all_rna_seqs,
            cmscan_bin=resolved_tool_paths["cmscan_bin"],
            rfam_cm_path=resolved_tool_paths["rfam_cm_14_9"],
            limits=limits,
            work_dir=tmp_work_dir,
            batch_label="global_rna_rfam14_9",
        )
        tool_receipts.append(cmscan_receipt)

    # Step 9: Fixed-H80 item-by-item reconciliation
    h80_reconciliation, h80_rfam_set, h80_prot_cluster_set = reconcile_h80_panel(
        h80_items,
        local_cmscan_hits=cmscan_hits,
        local_cmscan_receipt=cmscan_receipt,
        local_mmseqs_clusters=mmseqs_clusters,
        local_mmseqs_receipt=mmseqs_receipt,
        min_screenable_rna_nt=limits.min_screenable_rna_nt,
        require_exact_80=require_exact_80,
    )

    h80_rna_cov_enum = v3_mod.ReferenceSideCoverage(
        h80_reconciliation["h80_rna_rfam"]["effective_coverage"]
    )
    h80_prot_cov_enum = v3_mod.ReferenceSideCoverage(
        h80_reconciliation["h80_protein"]["effective_coverage"]
    )

    # Step 10: Build V3 RegistryConfig (strictly separating H80 Protein vs H80 RNA-Rfam!)
    allowed_cfg_overrides = {
        "date_policy",
        "token_count_policy",
        "conflict_graph_edge_audit",
        "a_test_strict_rna_unseen_mode",
    }
    unknown_cfg = sorted(set(cfg_overrides.keys()) - allowed_cfg_overrides)
    if unknown_cfg:
        raise ValueError(f"ERR_DISALLOWED_REGISTRY_CONFIG_OVERRIDES:{unknown_cfg}")

    v3_cfg_dict: Dict[str, Any] = {
        "token_cap": LOCKED_TOKEN_CAP,
        "global_reference_coverage": h80_rna_cov_enum.value,
        "h80_assessed_count": h80_reconciliation["h80_rna_rfam"]["assessed_count"],
        "h80_total_count": h80_reconciliation["h80_rna_rfam"]["total_count"],
        "h80_protein_reference_coverage": h80_prot_cov_enum.value,
        "h80_protein_assessed_count": h80_reconciliation["h80_protein"]["assessed_count"],
        "h80_protein_total_count": h80_reconciliation["h80_protein"]["total_count"],
    }
    v3_cfg_dict.update(cfg_overrides)
    v3_config = v3_mod.RegistryConfig.from_dict(v3_cfg_dict)

    # Step 11: Evaluate EVERY candidate entry across all windows & build V3 RegistryRecords
    cand_rna_chain_counts_before: Dict[str, int] = {s.value: 0 for s in RnaChainScreeningStatus}
    cand_rna_chain_counts_after: Dict[str, int] = {s.value: 0 for s in RnaChainScreeningStatus}
    cand_prot_chain_counts: Dict[str, int] = {s.value: 0 for s in ProteinChainScreeningStatus}
    cand_contradictions = 0
    cand_tool_failures = 0

    window_gaps: Dict[str, Dict[str, List[str]]] = {
        w: {
            "unscreened_short_rna_entry_ids": [],
            "unassignable_entry_ids": [],
            "missing_sequence_entry_ids": [],
            "tool_failed_entry_ids": [],
            "contradiction_entry_ids": [],
            "unaudited_protected_entry_ids": [],
            "unaudited_card5_card6_entry_ids": [],
        }
        for w in ("PRE_CUTOFF", "B_TEST_WINDOW", "A_TEST_WINDOW", "OTHER")
    }

    v3_records: List[Any] = []
    sorted_candidates = sorted(
        candidate_items, key=lambda r: str(r.get("entry_id", ""))
    )

    for rec in sorted_candidates:
        entry_id = _validate_nonempty_clean_str(rec.get("entry_id"), "candidate.entry_id")
        release_date = rec.get("release_date")
        token_count = rec.get("token_count")
        win = _classify_date_window_for_gaps(release_date, v3_mod, v3_config)
        gap_win = win if win in ("PRE_CUTOFF", "B_TEST_WINDOW", "A_TEST_WINDOW") else "OTHER"

        raw_prot_chains = rec.get("protein_chains", [])
        raw_rna_chains = rec.get("rna_chains", [])

        prot_clusters_for_entry: set[str] = set(rec.get("preexisting_protein_cluster_ids", []))
        for pc in raw_prot_chains:
            ev = evaluate_protein_chain_record(
                pc,
                local_mmseqs_clusters=mmseqs_clusters,
                local_mmseqs_receipt=mmseqs_receipt,
            )
            cand_prot_chain_counts[ev["status"]] += 1
            if ev["status"] == ProteinChainScreeningStatus.CONTRADICTION.value:
                cand_contradictions += 1
            elif ev["status"] == ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value:
                cand_tool_failures += 1
            if ev["protein_cluster_id"]:
                prot_clusters_for_entry.add(ev["protein_cluster_id"])

        rna_fams_for_entry: set[str] = set()
        has_general_hit = False
        has_no_hit = False
        has_unassignable = False
        has_short_rna = False
        entry_has_missing_seq = False
        entry_has_tool_fail = False
        entry_has_contradiction = False

        for rc in raw_rna_chains:
            ev_before = evaluate_rna_chain_record(
                rc,
                local_cmscan_hits=None,
                local_cmscan_receipt=None,
                min_screenable_rna_nt=limits.min_screenable_rna_nt,
            )
            ev_after = evaluate_rna_chain_record(
                rc,
                local_cmscan_hits=cmscan_hits,
                local_cmscan_receipt=cmscan_receipt,
                min_screenable_rna_nt=limits.min_screenable_rna_nt,
            )
            cand_rna_chain_counts_before[ev_before["status"]] += 1
            cand_rna_chain_counts_after[ev_after["status"]] += 1

            st = ev_after["status"]
            if st == RnaChainScreeningStatus.SCREENED_HIT.value:
                has_general_hit = True
                rna_fams_for_entry.update(ev_after["rfam_families"])
            elif st == RnaChainScreeningStatus.SCREENED_NO_HIT.value:
                has_no_hit = True
            elif st == RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value:
                has_short_rna = True
            elif st == RnaChainScreeningStatus.MISSING_SEQUENCE.value:
                has_unassignable = True
                entry_has_missing_seq = True
            elif st == RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value:
                has_unassignable = True
                entry_has_tool_fail = True
                cand_tool_failures += 1
            elif st == RnaChainScreeningStatus.CONTRADICTION.value:
                has_unassignable = True
                entry_has_contradiction = True
                cand_contradictions += 1
            else:
                has_unassignable = True

        if not raw_rna_chains:
            has_unassignable = True

        if has_short_rna:
            window_gaps[gap_win]["unscreened_short_rna_entry_ids"].append(entry_id)
        if has_unassignable and not entry_has_missing_seq and not entry_has_tool_fail and not entry_has_contradiction:
            window_gaps[gap_win]["unassignable_entry_ids"].append(entry_id)
        if entry_has_missing_seq:
            window_gaps[gap_win]["missing_sequence_entry_ids"].append(entry_id)
        if entry_has_tool_fail:
            window_gaps[gap_win]["tool_failed_entry_ids"].append(entry_id)
        if entry_has_contradiction:
            window_gaps[gap_win]["contradiction_entry_ids"].append(entry_id)

        prot_audit_status = rec.get("protected_and_cross_track_audit", "UNKNOWN_UNPROVEN")
        prot_audit_obs = rec.get("protected_audit_observation", "UNAUDITED")
        if prot_audit_obs in ("UNAUDITED", "MISSING_EDGE") or prot_audit_status == "UNKNOWN_UNPROVEN":
            window_gaps[gap_win]["unaudited_protected_entry_ids"].append(entry_id)

        c56_conflict = bool(rec.get("card5_card6_conflict", False))
        c56_obs = rec.get("card5_card6_audit_status", "UNAUDITED")
        if c56_obs in ("UNAUDITED", "MISSING_EDGE"):
            window_gaps[gap_win]["unaudited_card5_card6_entry_ids"].append(entry_id)

        known_h80_shared = (
            bool(rec.get("known_h80_shared", False))
            or bool(rna_fams_for_entry & h80_rfam_set)
            or bool(prot_clusters_for_entry & h80_prot_cluster_set)
        )

        # Conservative merge of per-entry reference coverage with reconciled H80 RNA-Rfam coverage
        raw_entry_ref = rec.get("reference_side_coverage")
        if raw_entry_ref is not None:
            entry_ref_cov = v3_mod.worst_reference_coverage(
                h80_rna_cov_enum, v3_mod.ReferenceSideCoverage(raw_entry_ref)
            )
        else:
            entry_ref_cov = h80_rna_cov_enum

        v3_rec = v3_mod.RegistryRecord.from_dict(
            {
                "entry_id": entry_id,
                "release_date": release_date,
                "token_count": token_count,
                "known_h80_shared": known_h80_shared,
                "has_general_screened_hit": has_general_hit,
                "has_screened_no_hit": has_no_hit,
                "has_unassignable": has_unassignable,
                "has_unscreened_short_rna": has_short_rna,
                "reference_side_coverage": entry_ref_cov.value,
                "protected_and_cross_track_audit": prot_audit_status,
                "protected_audit_observation": prot_audit_obs,
                "provenance_manifest_sha256": rec.get("provenance_manifest_sha256"),
                "dedup_evidence_id": rec.get("dedup_evidence_id"),
                "card5_card6_conflict": c56_conflict,
                "card5_card6_audit_status": c56_obs,
                "protein_cluster_ids": sorted(prot_clusters_for_entry),
                "rna_cluster_ids": sorted(rna_fams_for_entry),
                "complex_group_ids": sorted(set(rec.get("complex_group_ids", []))),
                "source_group_ids": sorted(set(rec.get("source_group_ids", []))),
                "protected_bridge_ids": sorted(set(rec.get("protected_bridge_ids", []))),
            }
        )
        v3_records.append(v3_rec)

    for wdict in window_gaps.values():
        for lst in wdict.values():
            lst.sort()

    v3_edges = [v3_mod.ConflictEdge.from_dict(e) for e in explicit_edges_raw]

    # Step 12: Invoke FROZEN dualtrack_registry_v3.build_dualtrack_registry directly!
    v3_result = v3_mod.build_dualtrack_registry(
        records=v3_records,
        edges=v3_edges,
        config=v3_config,
    )
    v3_det = v3_result["deterministic_payload"]
    v3_det_sha = v3_result["deterministic_payload_sha256"]
    v3_summary = v3_det["summary"]
    v3_partitions = v3_summary["partitions"]

    # Step 13: Build exact 5-partition conservation accounting tables
    partition_names = ["A_DEV", "B_DEV", "B_TEST", "A_TEST", "QUARANTINED"]
    entry_by_part = {p: int(v3_partitions[p]["entry_count"]) for p in partition_names}
    comp_by_part = {p: int(v3_partitions[p]["component_count"]) for p in partition_names}
    enrolled_by_part: Dict[str, Dict[str, Any]] = {}
    enrolled_sum = 0
    over_cap_sum = 0
    quarantined_comp_sum = 0
    for p in partition_names:
        ew = v3_partitions[p]["enrollment_and_weighting"]
        enr = int(ew["enrolled_components_count"])
        ovc = int(ew["not_enrolled_over_token_cap_components_count"])
        q_c = int(v3_partitions[p]["component_count"]) if p == "QUARANTINED" else 0
        enrolled_sum += enr
        over_cap_sum += ovc
        quarantined_comp_sum += q_c
        enrolled_by_part[p] = {
            "enrolled_components_count": enr,
            "not_enrolled_over_token_cap_components_count": ovc,
            "quarantined_components_count": q_c,
            "enrolled_representative_entry_ids": list(
                v3_partitions[p]["enrolled_representative_entry_ids"]
            ),
        }

    total_entries = int(v3_summary["totals"]["total_entries"])
    total_components = int(v3_summary["totals"]["total_components"])
    if sum(entry_by_part.values()) != total_entries:
        raise RuntimeError("ERR_ENTRY_CONSERVATION_BROKEN")
    if sum(comp_by_part.values()) != total_components:
        raise RuntimeError("ERR_COMPONENT_CONSERVATION_BROKEN")
    if enrolled_sum + over_cap_sum + quarantined_comp_sum != total_components:
        raise RuntimeError("ERR_ENROLLED_CONSERVATION_BROKEN")

    partition_conservation = {
        "partitions_order": partition_names,
        "entry_level": {
            "by_partition": entry_by_part,
            "total_entries": total_entries,
            "sum_verified": True,
        },
        "component_level": {
            "by_partition": comp_by_part,
            "total_components": total_components,
            "sum_verified": True,
        },
        "enrolled_representative_level": {
            "token_cap": LOCKED_TOKEN_CAP,
            "by_partition": enrolled_by_part,
            "total_enrolled_components": enrolled_sum,
            "total_over_cap_components": over_cap_sum,
            "total_quarantined_components": quarantined_comp_sum,
            "total_components": total_components,
            "sum_verified": True,
        },
    }

    # Step 14: Build machine-readable Stage-1B-2 factual gap manifest
    stage1b2_gap_manifest = {
        "schema": GAP_MANIFEST_SCHEMA,
        "selection_policy": "FACTUAL_MISSINGNESS_ONLY_ZERO_OUTCOME_BACKSELECTION",
        "zero_outcome_based_selection_confirmed": True,
        "h80_rna_rfam_gaps": h80_reconciliation["h80_rna_rfam"]["gaps"],
        "h80_protein_gaps": h80_reconciliation["h80_protein"]["gaps"],
        "candidate_window_coverage_gaps": window_gaps,
    }

    # Step 15: Compute top-level factual audit verdict
    total_contradictions = (
        h80_reconciliation["contradiction_count"] + cand_contradictions
    )
    total_tool_failures = (
        h80_reconciliation["tool_execution_failure_count"] + cand_tool_failures
    )
    if total_contradictions > 0:
        audit_verdict = AuditVerdict.AUDIT_FAIL_CONTRADICTION.value
    elif total_tool_failures > 0 or not all(r["completed"] for r in tool_receipts):
        audit_verdict = AuditVerdict.AUDIT_FAIL_TOOL_EXECUTION.value
    else:
        audit_verdict = AuditVerdict.AUDIT_PASS_CLEAN.value

    track_b_adm = dict(v3_summary["track_b_pretest_admissibility"])
    track_b_adm["zero_transfer_to_track_a_verified"] = bool(
        v3_summary["invariants_verified"]["quarantined_b_never_transferred_to_a"]
    )

    candidate_screening_audit = {
        "total_candidate_entries": len(sorted_candidates),
        "contradiction_count": cand_contradictions,
        "tool_execution_failure_count": cand_tool_failures,
        "rna_chain_status_transition": {
            "before_local_cmscan": cand_rna_chain_counts_before,
            "after_local_cmscan": cand_rna_chain_counts_after,
        },
        "protein_chain_status_counts": cand_prot_chain_counts,
        "tool_completion_status": {
            "mmseqs_completed": bool(mmseqs_receipt["completed"]),
            "cmscan_completed": bool(cmscan_receipt["completed"]),
        },
    }

    deterministic_payload: Dict[str, Any] = {
        "schema": WORKER_REPORT_SCHEMA,
        "mode": mode,
        "audit_verdict": audit_verdict,
        "registry_v3_schema_version": v3_meta["schema_version"],
        "registry_v3_sha256": v3_meta["sha256"],
        "registry_v3_deterministic_payload_sha256": v3_det_sha,
        "whitelist_audit": det_whitelist_audit,
        "pinned_tools_audit": det_tools_audit,
        "resource_limits": limits.to_dict(),
        "h80_reconciliation": h80_reconciliation,
        "candidate_screening_audit": candidate_screening_audit,
        "partition_conservation": partition_conservation,
        "quarantine_reason_counts": v3_summary["quarantine_reason_breakdown"],
        "track_b_pretest_admissibility": track_b_adm,
        "track_a_exposure_disclosure": v3_summary["a_test_disclosure_and_caveat_audit"],
        "stage1b2_gap_manifest": stage1b2_gap_manifest,
        "v3_summary_excerpt": {
            "totals": v3_summary["totals"],
            "strict_rna_unseen_subsets": v3_summary["strict_rna_unseen_subsets"],
            "three_count_denominator_manifest": v3_summary["three_count_denominator_manifest"],
            "invariants_verified": v3_summary["invariants_verified"],
        },
    }

    _check_no_forbidden_deterministic_keys(deterministic_payload)
    det_payload_sha256 = canonical_json_sha256(deterministic_payload)

    elapsed_ms = round((time.perf_counter_ns() - t0_ns) / 1_000_000.0, 3)
    worker_sha = sha256_file(Path(__file__).resolve())
    hash_seed_env = os.environ.get("PYTHONHASHSEED")
    ignored_due_to_isolated = (
        int(sys.flags.isolated) == 1 or int(sys.flags.ignore_environment) == 1
    )

    operational_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_ms": elapsed_ms,
        "pid": os.getpid(),
        "hostname": os.uname().nodename,
        "identity": {
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python_version": platform.python_version(),
        "sys_flags": {
            "isolated": int(sys.flags.isolated),
            "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
            "optimize": int(sys.flags.optimize),
            "ignore_environment": int(sys.flags.ignore_environment),
            "hash_randomization": int(sys.flags.hash_randomization),
        },
        "python_hash_seed_env": hash_seed_env,
        "python_hash_seed_env_effective": (hash_seed_env is not None) and (not ignored_due_to_isolated),
        "python_hash_seed_ignored_due_to_isolated_mode": ignored_due_to_isolated,
        "worker_sha256": worker_sha,
        "registry_v3_path": v3_meta["path"],
        "whitelist_operational": op_whitelist_audit,
        "pinned_tools_operational": op_tools_audit,
        "eacces_probe": eacces_probe,
        "authorization_receipt_verification": auth_verification,
        "tool_execution_receipts": tool_receipts,
    }

    report = {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_payload_sha256,
        "operational_metadata": operational_metadata,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd = os.open(str(output_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, raw_bytes)
        os.fsync(fd)
    finally:
        os.close(fd)

    return report


# ============================================================================
# CLI Entrypoint
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Worker (V1)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("synthetic-gate0", "live-offline"),
        help="Execution mode ('synthetic-gate0' for anonymous SYN_* tests; 'live-offline' fail-closed).",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        type=str,
        help="Unique audit run_id matching controller claim ledger.",
    )
    parser.add_argument(
        "--whitelist-manifest",
        type=str,
        default=None,
        help="Path to frozen input whitelist manifest JSON.",
    )
    parser.add_argument(
        "--tools-manifest",
        type=str,
        default=None,
        help="Path to pinned tools/DB manifest JSON.",
    )
    parser.add_argument(
        "--synthetic-bundle",
        type=str,
        default=None,
        help="Optional synthetic Gate 0 bundle descriptor JSON containing whitelist_manifest & tools_manifest paths.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        help="Single-shot non-overwrite output path for worker_report.json.",
    )
    parser.add_argument(
        "--authorization-receipt",
        type=str,
        default=None,
        help="Cryptographic authorization receipt JSON (mandatory in --mode live-offline).",
    )
    parser.add_argument(
        "--ledger-dir",
        type=str,
        default=None,
        help="Controller ledger directory path bound into authorization receipt (mandatory in --mode live-offline).",
    )
    parser.add_argument(
        "--vault-probe-path",
        type=str,
        default=str(VAULT_EACCES_PROBE_PATH),
        help="Vault path for kernel EACCES self-probe (locked in live-offline).",
    )
    parser.add_argument(
        "--allow-synthetic-tool-stubs",
        action="store_true",
        help="Permit synthetic stub mmseqs/cmscan binaries (STRICTLY forbidden in --mode live-offline).",
    )
    parser.add_argument(
        "--allow-non-80-h80-panel",
        action="store_true",
        help="Permit non-80 synthetic H80 panel sizes (STRICTLY forbidden in --mode live-offline).",
    )
    parser.add_argument("--max-cmscan-wall-s", type=int, default=1800)
    parser.add_argument("--max-mmseqs-wall-s", type=int, default=900)
    parser.add_argument("--max-total-wall-s", type=int, default=3600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-mem-mib", type=int, default=16384)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    whitelist_path: Optional[Path] = (
        Path(args.whitelist_manifest) if args.whitelist_manifest else None
    )
    tools_path: Optional[Path] = Path(args.tools_manifest) if args.tools_manifest else None
    allow_stubs = bool(args.allow_synthetic_tool_stubs)
    require_exact_80 = not bool(args.allow_non_80_h80_panel)

    if args.synthetic_bundle:
        if args.mode != "synthetic-gate0":
            raise RuntimeError("ERR_SYNTHETIC_BUNDLE_FORBIDDEN_IN_LIVE_MODE")
        bundle_p = Path(args.synthetic_bundle)
        _check_regular_non_symlink(bundle_p, "SYNTHETIC_BUNDLE")
        with bundle_p.open("r", encoding="utf-8") as fh:
            bundle = json.load(fh)
        if not isinstance(bundle, Mapping):
            raise ValueError("ERR_SYNTHETIC_BUNDLE_NOT_MAPPING")
        whitelist_path = Path(bundle["whitelist_manifest"])
        tools_path = Path(bundle["tools_manifest"])
        allow_stubs = bool(bundle.get("allow_synthetic_tool_stubs", True))
        require_exact_80 = bool(bundle.get("require_exact_80", True))

    if whitelist_path is None:
        raise RuntimeError("ERR_MISSING_WHITELIST_MANIFEST_ARG")
    if tools_path is None:
        raise RuntimeError("ERR_MISSING_TOOLS_MANIFEST_ARG")

    limits = ToolResourceLimits(
        max_cmscan_wall_s=args.max_cmscan_wall_s,
        max_mmseqs_wall_s=args.max_mmseqs_wall_s,
        max_total_wall_s=args.max_total_wall_s,
        threads=args.threads,
        max_mem_mib=args.max_mem_mib,
    )

    report = execute_stage1b1_metadata_audit(
        mode=args.mode,
        whitelist_manifest_path=whitelist_path,
        tools_manifest_path=tools_path,
        output_path=Path(args.output),
        run_id=args.run_id,
        limits=limits,
        require_exact_80=require_exact_80,
        allow_synthetic_tool_stubs=allow_stubs,
        authorization_receipt_path=(
            Path(args.authorization_receipt) if args.authorization_receipt else None
        ),
        ledger_dir=Path(args.ledger_dir) if args.ledger_dir else None,
        vault_probe_path=Path(args.vault_probe_path),
    )

    verdict = report["deterministic_payload"]["audit_verdict"]
    sys.stdout.write(report["deterministic_payload_sha256"] + "\n")
    if verdict != AuditVerdict.AUDIT_PASS_CLEAN.value:
        sys.stderr.write(f"ERR_STAGE1B1_AUDIT_VERDICT:{verdict}\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
