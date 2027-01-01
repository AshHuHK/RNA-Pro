#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Worker (V3).

Strict compliance with `PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3.md` (`Codex #1 s461.4`,
`Codex #1 s463.3 #1-#3`, and `Codex #1 s465.3 #1-#2`):
- Pure-CPU, zero-GPU (`CUDA_VISIBLE_DEVICES=""` mandatory), zero-network (`0` banned imports),
  zero cross-version `_v1`/`_v2` imports, zero `ast.Assert` (100% identical under `-I -B`,
  `-O -I -B`, and `nobody -I -B`).
- Verifies frozen `dualtrack_registry_v3.py` SHA-256
  (`577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b`, 145543 bytes)
  BEFORE directly importing and invoking `build_dualtrack_registry(...)`. NEVER edits or duplicates V3.
- V3 Closure #1 (`s465.3 #1` — Closing `Akeys.py` global identity & query-key collisions):
  Runs `audit_global_identity_and_query_key_uniqueness(...)` across ALL H80 entries AND ALL
  candidate entries (protein + RNA) BEFORE entering ANY screening tool (`cmscan`/`mmseqs`) or
  constructing the conflict graph. Explicitly distinguishes identical sequence content (`seq_sha256`
  identical on distinct canonical chains with distinct unique `query_key`s — 100% legal) from
  duplicate `canonical_chain_id`, duplicate `query_key` (even with identical `seq_sha256`!),
  duplicate `entry_id`/`h80_id`, cross-domain H80-vs-candidate collisions, cross-modality
  protein-vs-RNA collisions, and contradictory aliases (`chain_key != query_key`). Any violation
  halts screening tools pre-tool, records exact offending IDs/keys/collision kinds, propagates
  `UNAUDITED` (or `MISSING_EDGE`) into frozen `dualtrack_registry_v3.py` to quarantine ALL
  components (`B_DEV=0, B_TEST=0, STOP_AT_ADAPTER`), and sets
  `audit_verdict = "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION"`.
- V3 Closure #2 (`s465.3 #2` — Mandatory external frozen `--approval-manifest` + Zero-TOCTOU
  Pre-Member-Access 3-Manifest Raw-Byte Verification):
  Validates `--authorization-receipt` + mandatory external frozen `--approval-manifest` FIRST,
  enforces `nobody` + `CUDA_VISIBLE_DEVICES=""` + `seccomp-bpf` + vault `EACCES`, then reads ONLY
  the 3 manifest files' raw bytes (`lstat` + `O_NOFOLLOW` + `fstat` dev/ino match) and verifies ALL
  THREE digests BEFORE touching ANY tool asset or whitelist payload member. Any mismatch raises
  `ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS` with `tool_asset_reads == 0` AND
  `payload_member_reads == 0`. Subsequent JSON parsing runs strictly from those verified in-memory
  raw bytes without re-opening the 3 manifest files from disk.
- Preserves ALL V2 passing behavior (`Amore.py` 6/6 closures, candidate required-chain & 5-channel
  bridge completeness gate, `/proc` descendant PGID reap, unified wall-clock deadline, exact integer
  `getrusage` RSS accounting, and kernel `seccomp-bpf` network isolation verification).
"""
from __future__ import annotations

import argparse
import collections
import ctypes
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
import resource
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
# Locked V3 Constants, Schemas, & Pinned Real Asset Digests
# ============================================================================

WORKER_REPORT_SCHEMA = "phase7_stage1b1_metadata_audit_report_v3"
WHITELIST_MANIFEST_SCHEMA = "phase7_stage1b1_input_whitelist_manifest_v3"
TOOLS_MANIFEST_SCHEMA = "phase7_stage1b1_pinned_tools_manifest_v3"
EXPECTED_H80_ROSTER_SCHEMA = "phase7_stage1b1_expected_h80_roster_v3"
PREEXISTING_RECEIPTS_SCHEMA = "phase7_stage1b1_preexisting_tool_receipts_v3"
AUTH_RECEIPT_SCHEMA = "phase7_stage1b1_metadata_audit_authorization_v3"
AUTH_STATUS_REQUIRED = "AUTHORIZED_STAGE1B1_OFFLINE_METADATA_V3_ONLY"
APPROVAL_MANIFEST_SCHEMA = "phase7_stage1b1_metadata_audit_approval_manifest_v3"
APPROVAL_STATUS_REQUIRED = "APPROVED_STAGE1B1_OFFLINE_METADATA_V3_ONLY"
GAP_MANIFEST_SCHEMA = "phase7_stage1b2_gap_manifest_v3"

NOBODY_UID = 65534
NOBODY_GID = 65534
LOCKED_TOKEN_CAP = 1024
DEFAULT_CMSCAN_EVALUE = 1e-5
DEFAULT_MIN_SCREENABLE_RNA_NT = 15
DEFAULT_MMSEQS_MIN_SEQ_ID = 0.30
DEFAULT_MMSEQS_COVERAGE = 0.80
DEFAULT_MMSEQS_COV_MODE = 0
MAX_JSON_MANIFEST_BYTES = 64 * 1024 * 1024

DEFAULT_CMSCAN_TOOL_VERSION = "infernal-1.1.3"
DEFAULT_RFAM_DB_VERSION = "Rfam-14.9"
DEFAULT_MMSEQS_TOOL_VERSION = "mmseqs2-pinned"
DEFAULT_MMSEQS_DB_VERSION = "self-easy-cluster-id0.30-cov0.80"

FROZEN_REGISTRY_V3_PATH = REGISTRY_DIR / "dualtrack_registry_v3.py"
EXPECTED_REGISTRY_V3_SHA256 = (
    "577628c068fa5fb46abe2cd52b93723c5401d26d74ba35ddbb963a81a9be4e8b"
)
EXPECTED_REGISTRY_V3_BYTES = 145543

DEFAULT_WORKER_PATH = THIS_DIR / "phase7_stage1b1_metadata_audit_worker_v3.py"
DEFAULT_CONTROLLER_PATH = THIS_DIR / "run_phase7_stage1b1_metadata_audit_controller_v3.py"
DEFAULT_SPEC_PATH = THIS_DIR / "PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3.md"
DEFAULT_GATE0_TEST_PATH = THIS_DIR / "test_phase7_stage1b1_metadata_audit_gate0_v3.py"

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

REQUIRED_BRIDGE_CHANNELS = (
    "PROTEIN_HOMOLOGY",
    "RNA_HOMOLOGY",
    "COMPLEX_BRIDGE",
    "SOURCE_BRIDGE",
    "PROTECTED_BRIDGE",
)
STRUCTURAL_BRIDGE_CHANNELS = (
    "COMPLEX_BRIDGE",
    "SOURCE_BRIDGE",
    "PROTECTED_BRIDGE",
)
ALLOWED_BRIDGE_AUDIT_STATUSES = frozenset(
    {
        "AUDITED_NO_CONFLICT",
        "AUDITED_CONFLICT",
        "UNAUDITED",
        "MISSING_EDGE",
    }
)

ALLOWED_WHITELIST_ROLES = frozenset(
    {
        "H80_PANEL_MANIFEST",
        "CANDIDATE_METADATA_TABLE",
        "PREEXISTING_TOOL_RECEIPTS_MANIFEST",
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
        "network_isolation",
        "resource_accounting",
        "peak_rss_kib",
        "peak_rss_bytes",
        "wall_clock_deadline",
        "tool_execution_receipts",
        "preauthorized_manifest_verification",
        "member_read_counters",
        "authorization_receipt_verification",
    }
)

# Linux socket family constants (used ONLY with ctypes libc.socket probe; ZERO Python socket import)
_AF_UNIX = 1
_AF_INET = 2
_AF_INET6 = 10
_AF_PACKET = 17
_AF_VSOCK = 40
_SOCK_STREAM = 1
_SOCK_RAW = 3

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_40HEX_RE = re.compile(r"^[0-9a-f]{40}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{3,128}$")
_RFAM_ACC_REAL_RE = re.compile(r"^RF\d{5}$")
_RFAM_ACC_SYN_RE = re.compile(r"^(?:RF\d{5}|SYN_RF\d{5})$")
_PROTEIN_CLUSTER_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_PROTEIN_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYXBZUO]+$")
_RNA_SEQ_RE = re.compile(r"^[ACGUNRYSWKMBDHV]+$")
_CMSCAN_STDOUT_QUERY_RE = re.compile(r"^Query:\s+(\S+)\s+\[L=\d+\]")


# ============================================================================
# Disjoint Screening Status, Verdict, Read-Counter, & Limit Types
# ============================================================================


class RnaChainScreeningStatus(str, enum.Enum):
    """Exact disjoint RNA chain screening statuses (Codex #1 s461.4 + s463.3 + s465.3)."""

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
    MISSING_REQUIRED_CHAIN = "MISSING_REQUIRED_CHAIN"
    UNEXPECTED_ROSTER_MISMATCH = "UNEXPECTED_ROSTER_MISMATCH"
    UNSCREENED_SHORT_RNA = "UNSCREENED_SHORT_RNA"
    UNASSIGNABLE = "UNASSIGNABLE"
    MISSING_SEQUENCE = "MISSING_SEQUENCE"
    DUPLICATE_OR_COLLISION = "DUPLICATE_OR_COLLISION"
    TOOL_EXECUTION_FAILED = "TOOL_EXECUTION_FAILED"
    CONTRADICTION = "CONTRADICTION"


class AuditVerdict(str, enum.Enum):
    """Top-level factual integrity verdict of the Stage-1B-1 V3 audit."""

    AUDIT_PASS_CLEAN = "AUDIT_PASS_CLEAN"
    AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION = (
        "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION"
    )
    AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH = "AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH"
    AUDIT_FAIL_CONTRADICTION = "AUDIT_FAIL_CONTRADICTION"
    AUDIT_FAIL_TOOL_EXECUTION = "AUDIT_FAIL_TOOL_EXECUTION"
    AUDIT_FAIL_RESOURCE_LIMIT = "AUDIT_FAIL_RESOURCE_LIMIT"


@dataclasses.dataclass
class MemberReadCounters:
    """
    Observable read counters proving zero-TOCTOU pre-member-access manifest digest
    enforcement (`Codex #1 s465.3 #2`): when any of the 3 manifests mismatches its
    expected digest, `tool_asset_reads == 0` AND `payload_member_reads == 0`.
    """

    manifest_raw_reads: int = 0
    tool_asset_reads: int = 0
    payload_member_reads: int = 0
    read_events: List[Dict[str, str]] = dataclasses.field(default_factory=list)

    def record_manifest_read(self, manifest_key: str, path: Path) -> None:
        self.manifest_raw_reads += 1
        self.read_events.append(
            {"kind": "manifest", "key": manifest_key, "path": str(path)}
        )

    def record_tool_asset_read(self, asset_key: str, path: Path) -> None:
        self.tool_asset_reads += 1
        self.read_events.append(
            {"kind": "tool_asset", "key": asset_key, "path": str(path)}
        )

    def record_payload_member_read(self, source_id: str, path: Path) -> None:
        self.payload_member_reads += 1
        self.read_events.append(
            {"kind": "payload_member", "key": source_id, "path": str(path)}
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "manifest_raw_reads": int(self.manifest_raw_reads),
            "tool_asset_reads": int(self.tool_asset_reads),
            "payload_member_reads": int(self.payload_member_reads),
        }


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
        _validate_int(
            self.min_screenable_rna_nt, "min_screenable_rna_nt", min_value=1, max_value=500
        )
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
# Deterministic JSON, Zero-TOCTOU O_NOFOLLOW Readers, Hashing, & Validation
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


def sha256_bytes(raw: bytes) -> str:
    """Compute lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a regular non-symlink file via O_NOFOLLOW."""
    _check_regular_non_symlink(path, "FILE_FOR_SHA256")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN_FILE_FOR_SHA256:{path}") from exc
        raise
    h = hashlib.sha256()
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"ERR_NOT_REGULAR_FILE_FILE_FOR_SHA256:{path}")
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            h.update(chunk)
    finally:
        os.close(fd)
    return h.hexdigest()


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


def read_regular_file_bytes_nofollow(
    path: Path,
    label: str,
    *,
    max_bytes: Optional[int] = MAX_JSON_MANIFEST_BYTES,
) -> Tuple[bytes, int, str]:
    """
    Zero-TOCTOU single-read helper:
      1. `os.lstat` verifies regular non-symlink.
      2. `os.open(..., O_RDONLY | O_NOFOLLOW)` refuses symlinks atomically.
      3. `os.fstat(fd)` verifies regular file & `(st_dev, st_ino)` identity with `lstat`.
      4. Reads exact raw bytes once and returns `(raw_bytes, len(raw_bytes), sha256_bytes(raw))`.
    """
    lst = _check_regular_non_symlink(path, label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_MISSING_{label}:{path}") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise RuntimeError(f"ERR_SYMLINK_FORBIDDEN_{label}:{path}") from exc
        raise RuntimeError(f"ERR_OPEN_FAILED_{label}:{path}:{exc}") from exc

    chunks: List[bytes] = []
    total = 0
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"ERR_NOT_REGULAR_FILE_{label}:{path}")
        if (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            raise RuntimeError(f"ERR_TOCTOU_INODE_MISMATCH_{label}:{path}")
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise RuntimeError(
                    f"ERR_FILE_TOO_LARGE_{label}:{path}:bytes={total},max={max_bytes}"
                )
            chunks.append(chunk)
    finally:
        os.close(fd)

    raw = b"".join(chunks)
    return raw, len(raw), sha256_bytes(raw)


def load_json_strict_bytes(raw: bytes, label: str = "json") -> Any:
    """Parse UTF-8 JSON STRICTLY from verified in-memory bytes (rejects dup keys & NaN/Inf)."""

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_JSON_DUPLICATE_KEY:{label}:{k}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"ERR_JSON_NONFINITE_CONSTANT:{label}:{tok}")

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_dup,
        parse_constant=_reject_const,
    )


def load_json_strict(path: Path) -> Any:
    """Load UTF-8 JSON via O_NOFOLLOW rejecting duplicate keys and non-finite constants."""
    raw, _nbytes, _sha = read_regular_file_bytes_nofollow(path, "JSON_FILE")
    return load_json_strict_bytes(raw, label=path.name)


def is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_HEX_RE.fullmatch(value) is not None


def is_git_commit_40hex(value: Any) -> bool:
    return isinstance(value, str) and _GIT_COMMIT_40HEX_RE.fullmatch(value) is not None


def _is_clean_nonempty_str(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.strip()
        and _CONTROL_CHAR_RE.search(value) is None
    )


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


def compute_seq_sha256(normalized_seq: str) -> str:
    """Compute canonical SHA-256 hex digest of a normalized sequence string."""
    return hashlib.sha256(normalized_seq.encode("utf-8")).hexdigest()


def normalize_protein_sequence(raw_seq: Any) -> Optional[str]:
    """Normalize a protein AA sequence; return None if invalid alphabet or empty."""
    if not isinstance(raw_seq, str):
        return None
    norm = raw_seq.strip().upper()
    if not norm or _PROTEIN_SEQ_RE.fullmatch(norm) is None:
        return None
    return norm


def normalize_rna_sequence(raw_seq: Any) -> Optional[str]:
    """Normalize an RNA sequence (T->U); return None if invalid alphabet or empty."""
    if not isinstance(raw_seq, str):
        return None
    norm = raw_seq.strip().upper().replace("T", "U")
    if not norm or _RNA_SEQ_RE.fullmatch(norm) is None:
        return None
    return norm


def normalize_rfam_family_id(raw: Any, *, allow_synthetic: bool = False) -> Optional[str]:
    """Normalize and strictly validate an Rfam accession (`RF\\d{5}` or `SYN_RF\\d{5}` in synthetic mode)."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().upper()
    if not norm:
        return None
    pattern = _RFAM_ACC_SYN_RE if allow_synthetic else _RFAM_ACC_REAL_RE
    if pattern.fullmatch(norm) is None:
        return None
    return norm


def normalize_protein_cluster_id(raw: Any) -> Optional[str]:
    """Normalize and strictly validate a protein cluster token."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip()
    if not norm or _PROTEIN_CLUSTER_RE.fullmatch(norm) is None:
        return None
    return norm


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


# ============================================================================
# Kernel Isolation Probes (Vault EACCES + seccomp-bpf Network Filter)
# ============================================================================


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


def probe_network_isolation() -> Dict[str, Any]:
    """
    Verify kernel-level network isolation (`PR_SET_NO_NEW_PRIVS` + `SECCOMP_MODE_FILTER`)
    using ONLY `/proc/self/status` and `ctypes` `libc.socket` (ZERO Python `socket` import!).
    """
    no_new_privs = 0
    seccomp_mode = 0
    seccomp_filters = 0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("NoNewPrivs:"):
                no_new_privs = int(line.split(":", 1)[1].strip())
            elif line.startswith("Seccomp:"):
                seccomp_mode = int(line.split(":", 1)[1].strip())
            elif line.startswith("Seccomp_filters:"):
                seccomp_filters = int(line.split(":", 1)[1].strip())
    except OSError:
        pass

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.socket.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    libc.socket.restype = ctypes.c_int

    def _probe_family(domain: int, sock_type: int) -> Tuple[bool, int]:
        ctypes.set_errno(0)
        fd = int(libc.socket(domain, sock_type, 0))
        err = int(ctypes.get_errno())
        if fd >= 0:
            os.close(fd)
            return False, 0
        blocked = err in (errno.EACCES, errno.EPERM)
        return blocked, err

    inet_blocked, inet_err = _probe_family(_AF_INET, _SOCK_STREAM)
    inet6_blocked, inet6_err = _probe_family(_AF_INET6, _SOCK_STREAM)
    packet_blocked, packet_err = _probe_family(_AF_PACKET, _SOCK_RAW)
    vsock_blocked, vsock_err = _probe_family(_AF_VSOCK, _SOCK_STREAM)

    ctypes.set_errno(0)
    unix_fd = int(libc.socket(_AF_UNIX, _SOCK_STREAM, 0))
    unix_err = int(ctypes.get_errno())
    unix_allowed = unix_fd >= 0
    if unix_fd >= 0:
        os.close(unix_fd)

    verified = (
        no_new_privs == 1
        and seccomp_mode == 2
        and seccomp_filters >= 1
        and inet_blocked
        and inet6_blocked
        and packet_blocked
        and vsock_blocked
    )
    return {
        "network_isolation_mechanism": (
            "prctl_no_new_privs_seccomp_bpf_block_af_inet_af_inet6_af_packet_af_vsock"
        ),
        "no_new_privs": no_new_privs,
        "seccomp_mode": seccomp_mode,
        "seccomp_filters": seccomp_filters,
        "af_inet_blocked": inet_blocked,
        "af_inet_errno": inet_err,
        "af_inet6_blocked": inet6_blocked,
        "af_inet6_errno": inet6_err,
        "af_packet_blocked": packet_blocked,
        "af_packet_errno": packet_err,
        "af_vsock_blocked": vsock_blocked,
        "af_vsock_errno": vsock_err,
        "af_unix_allowed": unix_allowed,
        "af_unix_errno": 0 if unix_allowed else unix_err,
        "network_isolation_verified": verified,
    }


# ============================================================================
# Unified Memory & Process-Tree Cleanup Helpers (Codex #1 s463.3 #3)
# ============================================================================


def measure_and_check_memory_accounting(
    max_mem_mib: int,
    *,
    _override_rss_kib: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Measure peak RSS via `resource.getrusage(RUSAGE_SELF)` + `resource.getrusage(RUSAGE_CHILDREN)`
    in exact integer KiB and bytes (Linux ru_maxrss is KiB) and compare against `max_mem_mib * 1024 * 1024`.
    """
    _validate_int(max_mem_mib, "max_mem_mib", min_value=1, max_value=524288)
    if _override_rss_kib is not None:
        self_kib = _validate_int(_override_rss_kib[0], "override_self_rss_kib", min_value=0)
        child_kib = _validate_int(_override_rss_kib[1], "override_children_rss_kib", min_value=0)
    else:
        self_ru = resource.getrusage(resource.RUSAGE_SELF)
        child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        self_kib = max(0, int(self_ru.ru_maxrss))
        child_kib = max(0, int(child_ru.ru_maxrss))

    combined_kib = self_kib + child_kib
    self_bytes = self_kib * 1024
    child_bytes = child_kib * 1024
    combined_bytes = combined_kib * 1024
    max_mem_bytes = int(max_mem_mib) * 1024 * 1024
    exceeded = combined_bytes > max_mem_bytes
    return {
        "self_peak_rss_kib": self_kib,
        "children_peak_rss_kib": child_kib,
        "combined_peak_rss_kib": combined_kib,
        "self_peak_rss_bytes": self_bytes,
        "children_peak_rss_bytes": child_bytes,
        "combined_peak_rss_bytes": combined_bytes,
        "max_mem_mib": int(max_mem_mib),
        "max_mem_bytes": max_mem_bytes,
        "memory_ceiling_exceeded": exceeded,
        "error_code": "MEMORY_CEILING_EXCEEDED" if exceeded else None,
    }


def _read_proc_stat_entry(pid: int) -> Optional[Tuple[str, int, int]]:
    """Return `(state, ppid, pgrp)` from `/proc/<pid>/stat`, or None if vanished."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    rest = raw[rparen + 2 :].split()
    if len(rest) < 3:
        return None
    try:
        return rest[0], int(rest[1]), int(rest[2])
    except ValueError:
        return None


def _is_pid_alive_nonzombie(pid: int) -> bool:
    info = _read_proc_stat_entry(pid)
    if info is None:
        return False
    state, _ppid, _pgrp = info
    return state not in ("Z", "X", "x")


def collect_descendant_pids_from_proc(root_pid: int) -> List[int]:
    """Walk `/proc` and return all live non-zombie descendant PIDs whose ancestor is `root_pid`."""
    children_map: Dict[int, List[int]] = collections.defaultdict(list)
    live_pids: set[int] = set()
    try:
        proc_entries = os.listdir("/proc")
    except OSError:
        return []
    for name in proc_entries:
        if not name.isdigit():
            continue
        pid = int(name)
        info = _read_proc_stat_entry(pid)
        if info is None:
            continue
        state, ppid, _pgrp = info
        if state in ("Z", "X", "x"):
            continue
        live_pids.add(pid)
        children_map[ppid].append(pid)

    descendants: List[int] = []
    visited: set[int] = {root_pid}
    queue: collections.deque[int] = collections.deque([root_pid])
    while queue:
        curr = queue.popleft()
        for child in sorted(children_map.get(curr, ())):
            if child not in visited and child in live_pids:
                visited.add(child)
                descendants.append(child)
                queue.append(child)
    return descendants


def _kill_tool_tree_and_verify_reaped(
    proc: subprocess.Popen[str],
) -> Tuple[bool, List[int], str, str]:
    """
    Terminate a timed-out tool subprocess AND all of its `/proc` descendants (keeping the
    tool inside the worker's own process group so controller `killpg` also kills everything),
    verifying zero surviving descendants.
    """
    root_pid = int(proc.pid)
    tracked_pids: set[int] = {root_pid}
    for dpid in collect_descendant_pids_from_proc(root_pid):
        tracked_pids.add(dpid)

    for pid in sorted(tracked_pids, reverse=True):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    stdout_s = ""
    stderr_s = ""
    try:
        stdout_s, stderr_s = proc.communicate(timeout=5)
    except Exception:
        pass

    surviving: List[int] = []
    for _ in range(30):
        for dpid in collect_descendant_pids_from_proc(root_pid):
            tracked_pids.add(dpid)
        alive_now = [pid for pid in sorted(tracked_pids) if _is_pid_alive_nonzombie(pid)]
        if not alive_now:
            surviving = []
            break
        for pid in reversed(alive_now):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        surviving = alive_now
        time.sleep(0.05)

    reaped_ok = len(surviving) == 0 and (not _is_pid_alive_nonzombie(root_pid))
    return reaped_ok, surviving, stdout_s, stderr_s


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
    if (
        _CACHED_V3_MODULE is None
        or Path(getattr(_CACHED_V3_MODULE, "__file__", "")).resolve() != registry_path.resolve()
    ):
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
# V3 Mandatory Authorization Receipt & External Frozen Approval Manifest Gate
# (Codex #1 s465.3 #2 — Authorize-Before-Touch, Zero Optional Fallback)
# ============================================================================


def compute_approval_manifest_core_v3(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract canonical core approval bindings shared by receipt and external frozen approval manifest."""
    out_dir_raw = doc.get("output_dir")
    led_dir_raw = doc.get("ledger_dir")
    if not isinstance(out_dir_raw, str) or not out_dir_raw.startswith("/"):
        raise ValueError(f"invalid output_dir: {out_dir_raw!r}")
    if not isinstance(led_dir_raw, str) or not led_dir_raw.startswith("/"):
        raise ValueError(f"invalid ledger_dir: {led_dir_raw!r}")
    return {
        "run_id": _validate_nonempty_clean_str(doc.get("run_id"), "run_id"),
        "approved_git_commit": _validate_nonempty_clean_str(
            doc.get("approved_git_commit"), "approved_git_commit"
        ),
        "worker_sha256": _validate_nonempty_clean_str(
            doc.get("worker_sha256"), "worker_sha256"
        ),
        "controller_sha256": _validate_nonempty_clean_str(
            doc.get("controller_sha256"), "controller_sha256"
        ),
        "spec_sha256": _validate_nonempty_clean_str(
            doc.get("spec_sha256"), "spec_sha256"
        ),
        "gate0_test_sha256": _validate_nonempty_clean_str(
            doc.get("gate0_test_sha256"), "gate0_test_sha256"
        ),
        "dualtrack_registry_v3_sha256": _validate_nonempty_clean_str(
            doc.get("dualtrack_registry_v3_sha256"), "dualtrack_registry_v3_sha256"
        ),
        "whitelist_manifest_sha256": _validate_nonempty_clean_str(
            doc.get("whitelist_manifest_sha256"), "whitelist_manifest_sha256"
        ),
        "tools_manifest_sha256": _validate_nonempty_clean_str(
            doc.get("tools_manifest_sha256"), "tools_manifest_sha256"
        ),
        "expected_h80_roster_sha256": _validate_nonempty_clean_str(
            doc.get("expected_h80_roster_sha256"), "expected_h80_roster_sha256"
        ),
        "output_dir": os.path.normpath(os.path.abspath(out_dir_raw)),
        "ledger_dir": os.path.normpath(os.path.abspath(led_dir_raw)),
        "max_total_wall_s": _validate_int(
            doc.get("max_total_wall_s"), "max_total_wall_s", min_value=1, max_value=86400
        ),
        "max_cmscan_wall_s": _validate_int(
            doc.get("max_cmscan_wall_s"), "max_cmscan_wall_s", min_value=1, max_value=86400
        ),
        "max_mmseqs_wall_s": _validate_int(
            doc.get("max_mmseqs_wall_s"), "max_mmseqs_wall_s", min_value=1, max_value=86400
        ),
        "max_mem_mib": _validate_int(
            doc.get("max_mem_mib"), "max_mem_mib", min_value=256, max_value=524288
        ),
        "threads": _validate_int(
            doc.get("threads"), "threads", min_value=1, max_value=32
        ),
    }


def _validate_external_approval_manifest_v3(
    manifest_path: Path,
    *,
    receipt_path: Path,
    expected_manifest_sha256: str,
    receipt_core: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Mandatory external frozen approval manifest validator (zero optional fallback).
    Reads raw bytes once via O_NOFOLLOW, verifies SHA-256 against `expected_manifest_sha256`,
    parses strictly from verified bytes, and proves exact core equality with receipt.
    """
    mp = Path(manifest_path).resolve()
    rp = Path(receipt_path).resolve()
    if mp == rp:
        raise RuntimeError(
            "ERR_APPROVAL_MANIFEST_SAME_FILE_AS_RECEIPT:approval_manifest must be independent"
        )
    raw_bytes, nbytes, actual_sha = read_regular_file_bytes_nofollow(
        mp, "APPROVAL_MANIFEST"
    )
    if actual_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_SHA_MISMATCH:actual={actual_sha},expected={expected_manifest_sha256}"
        )
    try:
        mdoc = load_json_strict_bytes(raw_bytes, label="approval_manifest")
    except Exception as exc:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_JSON_PARSE:{exc}") from exc
    if not isinstance(mdoc, Mapping):
        raise RuntimeError("ERR_APPROVAL_MANIFEST_NOT_MAPPING")
    if mdoc.get("schema") != APPROVAL_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_SCHEMA_MISMATCH:actual={mdoc.get('schema')!r},"
            f"expected={APPROVAL_MANIFEST_SCHEMA!r}"
        )
    if mdoc.get("approval_status") != APPROVAL_STATUS_REQUIRED:
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_STATUS_DENIED:actual={mdoc.get('approval_status')!r}"
        )
    approved_by = mdoc.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise RuntimeError("ERR_APPROVAL_MANIFEST_MISSING_APPROVED_BY")

    try:
        manifest_core = compute_approval_manifest_core_v3(mdoc)
    except Exception as exc:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_BAD_CORE:{exc}") from exc

    for key, exp_val in receipt_core.items():
        if manifest_core.get(key) != exp_val:
            raise RuntimeError(
                f"ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:{key}:"
                f"manifest={manifest_core.get(key)!r},receipt={exp_val!r}"
            )
    return {
        "approval_manifest_path": str(mp),
        "approval_manifest_bytes": nbytes,
        "approval_manifest_sha256": actual_sha,
        "approved_by": approved_by.strip(),
        "independent_manifest_file_verified": True,
    }


def validate_live_offline_authorization_receipt_v3(
    receipt_path: Optional[Path],
    *,
    approval_manifest_path: Optional[Path],
    run_id: str,
    worker_path: Path = DEFAULT_WORKER_PATH,
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
    gate0_test_path: Path = DEFAULT_GATE0_TEST_PATH,
    registry_v3_sha256: str = EXPECTED_REGISTRY_V3_SHA256,
    output_dir: Path,
    ledger_dir: Path,
    limits: ToolResourceLimits,
) -> Dict[str, Any]:
    """
    Phase 1 (Pre-Touch) V3 cryptographic authorization receipt + mandatory independent
    external frozen `--approval-manifest` verification.
    Executes FIRST in `--mode live-offline` BEFORE touching ANY of the 3 run manifests,
    ANY tool binary/DB/index, or ANY whitelist payload file!
    """
    if receipt_path is None:
        raise RuntimeError("ERR_LIVE_MODE_MISSING_AUTHORIZATION_RECEIPT")
    if approval_manifest_path is None:
        raise RuntimeError("ERR_LIVE_MODE_MISSING_APPROVAL_MANIFEST")

    raw_bytes, _rec_bytes, receipt_sha = read_regular_file_bytes_nofollow(
        receipt_path, "AUTHORIZATION_RECEIPT"
    )
    try:
        raw = load_json_strict_bytes(raw_bytes, label="authorization_receipt")
    except Exception as exc:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_JSON_PARSE:{exc}") from exc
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
    authorized_by = raw.get("authorized_by")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_AUTHORIZED_BY")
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
    approved_commit = raw.get("approved_git_commit")
    if not is_git_commit_40hex(approved_commit):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_GIT_COMMIT:{approved_commit!r}"
        )

    # Pin ALL 4 V3 files + frozen dualtrack_registry_v3.py
    _check_regular_non_symlink(worker_path, "LIVE_WORKER_V3")
    _check_regular_non_symlink(controller_path, "LIVE_CONTROLLER_V3")
    _check_regular_non_symlink(spec_path, "LIVE_SPEC_V3")
    _check_regular_non_symlink(gate0_test_path, "LIVE_GATE0_TEST_V3")

    code_bindings = [
        ("worker_sha256", sha256_file(worker_path)),
        ("controller_sha256", sha256_file(controller_path)),
        ("spec_sha256", sha256_file(spec_path)),
        ("gate0_test_sha256", sha256_file(gate0_test_path)),
        ("dualtrack_registry_v3_sha256", registry_v3_sha256),
    ]
    for key, expected_val in code_bindings:
        actual_val = raw.get(key)
        if not is_sha256_hex(actual_val) or actual_val != expected_val:
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_BINDING_MISMATCH:{key}:"
                f"receipt={actual_val!r},expected={expected_val!r}"
            )

    # Syntax-validate 3 manifest hashes ONLY (NEVER open those files before auth+isolation pass!)
    wl_sha_expected = raw.get("whitelist_manifest_sha256")
    tools_sha_expected = raw.get("tools_manifest_sha256")
    roster_sha_expected = raw.get("expected_h80_roster_sha256")
    for mkey, mval in (
        ("whitelist_manifest_sha256", wl_sha_expected),
        ("tools_manifest_sha256", tools_sha_expected),
        ("expected_h80_roster_sha256", roster_sha_expected),
    ):
        if not is_sha256_hex(mval):
            raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_{mkey.upper()}:{mval!r}")

    rec_out_dir = raw.get("output_dir")
    rec_ledger_dir = raw.get("ledger_dir")
    if (
        not isinstance(rec_out_dir, str)
        or os.path.normpath(os.path.abspath(rec_out_dir))
        != os.path.normpath(os.path.abspath(str(output_dir)))
    ):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_OUTPUT_DIR_MISMATCH:receipt={rec_out_dir!r},actual={str(output_dir)!r}"
        )
    if (
        not isinstance(rec_ledger_dir, str)
        or os.path.normpath(os.path.abspath(rec_ledger_dir))
        != os.path.normpath(os.path.abspath(str(ledger_dir)))
    ):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_LEDGER_DIR_MISMATCH:receipt={rec_ledger_dir!r},actual={str(ledger_dir)!r}"
        )

    # Validate exact resource limits bound in receipt
    limits.validate()
    rec_max_total = _validate_int(
        raw.get("max_total_wall_s"), "receipt.max_total_wall_s", min_value=1, max_value=86400
    )
    rec_max_cmscan = _validate_int(
        raw.get("max_cmscan_wall_s"), "receipt.max_cmscan_wall_s", min_value=1, max_value=86400
    )
    rec_max_mmseqs = _validate_int(
        raw.get("max_mmseqs_wall_s"), "receipt.max_mmseqs_wall_s", min_value=1, max_value=86400
    )
    rec_max_mem = _validate_int(
        raw.get("max_mem_mib"), "receipt.max_mem_mib", min_value=256, max_value=524288
    )
    rec_threads = _validate_int(
        raw.get("threads"), "receipt.threads", min_value=1, max_value=32
    )

    if limits.max_total_wall_s > rec_max_total:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_MAX_TOTAL_WALL_EXCEEDED:requested={limits.max_total_wall_s},receipt={rec_max_total}"
        )
    if limits.max_cmscan_wall_s > rec_max_cmscan:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_MAX_CMSCAN_WALL_EXCEEDED:requested={limits.max_cmscan_wall_s},receipt={rec_max_cmscan}"
        )
    if limits.max_mmseqs_wall_s > rec_max_mmseqs:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_MAX_MMSEQS_WALL_EXCEEDED:requested={limits.max_mmseqs_wall_s},receipt={rec_max_mmseqs}"
        )
    if limits.max_mem_mib > rec_max_mem:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_MAX_MEM_EXCEEDED:requested={limits.max_mem_mib},receipt={rec_max_mem}"
        )
    if limits.threads > rec_threads:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_THREADS_EXCEEDED:requested={limits.threads},receipt={rec_threads}"
        )

    # Mandatory external frozen --approval-manifest validation (ZERO optional fallback!)
    rec_approval_path_raw = raw.get("approval_manifest_path")
    rec_approval_sha = raw.get("approval_manifest_sha256")
    if not isinstance(rec_approval_path_raw, str) or not rec_approval_path_raw.startswith("/"):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_APPROVAL_MANIFEST_PATH:{rec_approval_path_raw!r}"
        )
    if not is_sha256_hex(rec_approval_sha):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_APPROVAL_MANIFEST_SHA:{rec_approval_sha!r}"
        )
    if Path(approval_manifest_path).resolve() != Path(rec_approval_path_raw).resolve():
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_PATH_MISMATCH:cli={str(approval_manifest_path)!r},"
            f"receipt={rec_approval_path_raw!r}"
        )

    receipt_core = compute_approval_manifest_core_v3(raw)
    approval_verification = _validate_external_approval_manifest_v3(
        Path(approval_manifest_path),
        receipt_path=receipt_path,
        expected_manifest_sha256=str(rec_approval_sha),
        receipt_core=receipt_core,
    )

    return {
        "required": True,
        "pretouch_verified": True,
        "manifest_digests_verified_pre_member_access": False,
        "receipt_path": str(receipt_path.resolve()),
        "receipt_sha256": receipt_sha,
        "run_id": run_id,
        "authorized_by": authorized_by.strip(),
        "approved_git_commit": approved_commit,
        "authorization_status": AUTH_STATUS_REQUIRED,
        "approval_manifest_sha256": str(rec_approval_sha),
        "approval_manifest_verification": approval_verification,
        "expected_manifest_digests": {
            "whitelist_manifest_sha256": str(wl_sha_expected),
            "tools_manifest_sha256": str(tools_sha_expected),
            "expected_h80_roster_sha256": str(roster_sha_expected),
        },
        "max_total_wall_s": rec_max_total,
        "max_cmscan_wall_s": rec_max_cmscan,
        "max_mmseqs_wall_s": rec_max_mmseqs,
        "max_mem_mib": rec_max_mem,
        "threads": rec_threads,
    }


# ============================================================================
# Anti-Leakage Whitelist Firewall, External H80 Roster, & Pre-Member-Access
# Zero-TOCTOU 3-Manifest Loader (`Codex #1 s465.3 #2`)
# ============================================================================


def _check_path_against_anti_leakage(path_str: str, label: str) -> None:
    """Reject forbidden extensions and sealed/protected path segments on raw & resolved paths."""
    raw_clean = _validate_nonempty_clean_str(path_str, f"{label}.path")
    p_raw = Path(raw_clean)
    if not p_raw.is_absolute():
        raise ValueError(f"ERR_WHITELIST_NON_ABSOLUTE_PATH:{label}:{raw_clean}")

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
            {
                "records",
                "items",
                "edges",
                "receipts",
                "registry_config_overrides",
                "schema",
                "description",
            }
        )
        list_key_found = None
        for lk in ("records", "items", "edges", "receipts"):
            if lk in parsed_json and isinstance(parsed_json[lk], list):
                list_key_found = lk
                break
        if list_key_found is not None:
            extra_wrap = sorted(set(parsed_json.keys()) - allowed_wrapper_keys)
            if extra_wrap:
                raise ValueError(
                    f"ERR_WHITELIST_DISALLOWED_WRAPPER_FIELD:{source_id}:fields={extra_wrap}"
                )
            records_list = parsed_json[list_key_found]
        else:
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


def validate_expected_h80_roster_dict(
    raw_roster: Mapping[str, Any],
    *,
    require_exact_80: bool = True,
    mode: str = "synthetic-gate0",
) -> Dict[str, Dict[str, List[str]]]:
    """Validate an explicit external `expected_h80_roster` mapping."""
    if not isinstance(raw_roster, Mapping) or len(raw_roster) == 0:
        raise ValueError("ERR_EXPECTED_H80_ROSTER_EMPTY_OR_INVALID")
    if require_exact_80 and len(raw_roster) != 80:
        raise ValueError(
            f"ERR_EXPECTED_H80_ROSTER_SIZE_MISMATCH:expected=80,actual={len(raw_roster)}"
        )

    normalized: Dict[str, Dict[str, List[str]]] = {}
    seen_global_chains: set[str] = set()
    for hid_raw, spec in sorted(raw_roster.items(), key=lambda kv: str(kv[0])):
        hid = _validate_nonempty_clean_str(hid_raw, "expected_h80_roster.h80_id")
        if mode == "synthetic-gate0" and not hid.startswith("SYN_"):
            raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_ROSTER_ID:{hid!r}")
        if not isinstance(spec, Mapping):
            raise ValueError(f"ERR_EXPECTED_H80_ROSTER_ENTRY_NOT_MAPPING:{hid}")
        req_prot_raw = spec.get("required_protein_chain_ids")
        req_rna_raw = spec.get("required_rna_chain_ids")
        if not isinstance(req_prot_raw, list) or len(req_prot_raw) == 0:
            raise ValueError(f"ERR_EXPECTED_H80_ROSTER_EMPTY_PROTEIN_CHAINS:{hid}")
        if not isinstance(req_rna_raw, list) or len(req_rna_raw) == 0:
            raise ValueError(f"ERR_EXPECTED_H80_ROSTER_EMPTY_RNA_CHAINS:{hid}")

        req_prot: List[str] = []
        for idx, cid in enumerate(req_prot_raw):
            clean_c = _validate_nonempty_clean_str(
                cid, f"expected_h80_roster[{hid}].required_protein_chain_ids[{idx}]"
            )
            if clean_c in seen_global_chains:
                raise ValueError(
                    f"ERR_EXPECTED_H80_ROSTER_DUPLICATE_CHAIN_ID:{hid}:{clean_c}"
                )
            seen_global_chains.add(clean_c)
            req_prot.append(clean_c)

        req_rna: List[str] = []
        for idx, cid in enumerate(req_rna_raw):
            clean_c = _validate_nonempty_clean_str(
                cid, f"expected_h80_roster[{hid}].required_rna_chain_ids[{idx}]"
            )
            if clean_c in seen_global_chains:
                raise ValueError(
                    f"ERR_EXPECTED_H80_ROSTER_DUPLICATE_CHAIN_ID:{hid}:{clean_c}"
                )
            seen_global_chains.add(clean_c)
            req_rna.append(clean_c)

        normalized[hid] = {
            "required_protein_chain_ids": sorted(req_prot),
            "required_rna_chain_ids": sorted(req_rna),
        }
    return normalized


def validate_expected_h80_roster_from_parsed(
    parsed: Any,
    *,
    roster_path: Path,
    roster_bytes: int,
    roster_sha256: str,
    require_exact_80: bool = True,
    mode: str = "synthetic-gate0",
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any], Dict[str, Any]]:
    """Validate `expected_h80_roster` strictly from already-verified parsed bytes."""
    _scan_json_for_forbidden_keys(parsed, "expected_h80_roster")
    if not isinstance(parsed, Mapping):
        raise ValueError("ERR_EXPECTED_H80_ROSTER_FILE_NOT_MAPPING")
    if parsed.get("schema") != EXPECTED_H80_ROSTER_SCHEMA:
        raise ValueError(
            f"ERR_EXPECTED_H80_ROSTER_SCHEMA_MISMATCH:actual={parsed.get('schema')!r},"
            f"expected={EXPECTED_H80_ROSTER_SCHEMA!r}"
        )
    roster_id = _validate_nonempty_clean_str(
        parsed.get("roster_id"), "expected_h80_roster.roster_id"
    )
    if mode == "synthetic-gate0" and not roster_id.startswith("SYN_"):
        raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_ROSTER_ID:{roster_id!r}")
    roster_map = validate_expected_h80_roster_dict(
        parsed.get("roster"),  # type: ignore[arg-type]
        require_exact_80=require_exact_80,
        mode=mode,
    )
    det_meta = {
        "schema": EXPECTED_H80_ROSTER_SCHEMA,
        "roster_id": roster_id,
        "expected_h80_count": len(roster_map),
        "roster_sha256": roster_sha256,
        "roster_bytes": int(roster_bytes),
    }
    op_meta = {
        "roster_path": str(roster_path.resolve()),
        "roster_bytes": int(roster_bytes),
        "roster_sha256": roster_sha256,
    }
    return roster_map, det_meta, op_meta


def validate_input_whitelist_manifest_from_parsed(
    raw_manifest: Any,
    *,
    manifest_path: Path,
    manifest_bytes: int,
    manifest_sha256: str,
    mode: str,
    read_counters: Optional[MemberReadCounters] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Validate whitelist manifest strictly from already-verified parsed bytes and load each
    whitelisted metadata payload member ONCE via `O_NOFOLLOW`, recording exact member reads.
    """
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

        if read_counters is not None:
            read_counters.record_payload_member_read(source_id, fpath)

        payload_raw, actual_bytes, actual_sha = read_regular_file_bytes_nofollow(
            fpath, f"WHITELIST_FILE_{source_id}"
        )
        real_fpath = Path(os.path.realpath(str(fpath)))
        _check_path_against_anti_leakage(str(real_fpath), f"whitelist_real[{source_id}]")

        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"ERR_WHITELIST_BYTES_MISMATCH:{source_id}:"
                f"actual={actual_bytes},expected={expected_bytes}"
            )
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"ERR_WHITELIST_SHA256_MISMATCH:{source_id}:"
                f"actual={actual_sha},expected={expected_sha}"
            )

        try:
            parsed = load_json_strict_bytes(payload_raw, label=f"source[{source_id}]")
        except Exception as exc:
            raise ValueError(f"ERR_WHITELIST_INVALID_JSON:{source_id}:{exc}") from exc

        _scan_json_for_forbidden_keys(parsed, f"source[{source_id}]")
        _enforce_allowed_fields_on_records(parsed, allowed_fields_set, source_id)

        loaded_by_source_id[source_id] = {
            "source_id": source_id,
            "role": role,
            "source_date_iso": source_date_iso,
            "sha256": actual_sha,
            "bytes": int(actual_bytes),
            "payload": parsed,
        }
        det_entries.append(
            {
                "source_id": source_id,
                "path_basename": fpath.name,
                "source_date_iso": source_date_iso,
                "sha256": actual_sha,
                "bytes": int(actual_bytes),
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
                "bytes": int(actual_bytes),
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
        "manifest_bytes": int(manifest_bytes),
        "manifest_sha256": manifest_sha256,
        "entries": op_entries,
    }
    return det_audit, op_audit, loaded_by_source_id


def validate_input_whitelist_manifest(
    manifest_path: Path,
    *,
    mode: str,
    read_counters: Optional[MemberReadCounters] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Standalone helper: read manifest bytes once via O_NOFOLLOW and validate all members."""
    _check_path_against_anti_leakage(str(manifest_path), "WHITELIST_MANIFEST")
    if read_counters is not None:
        read_counters.record_manifest_read("whitelist_manifest", manifest_path)
    wl_raw, wl_bytes, wl_sha = read_regular_file_bytes_nofollow(
        manifest_path, "WHITELIST_MANIFEST"
    )
    wl_parsed = load_json_strict_bytes(wl_raw, label="whitelist_manifest")
    return validate_input_whitelist_manifest_from_parsed(
        wl_parsed,
        manifest_path=manifest_path,
        manifest_bytes=wl_bytes,
        manifest_sha256=wl_sha,
        mode=mode,
        read_counters=read_counters,
    )


def verify_real_pinned_local_assets_from_parsed(
    raw: Any,
    *,
    manifest_path: Path,
    manifest_bytes: int,
    manifest_sha256: str,
    verify_on_disk_sha256: bool = True,
    read_counters: Optional[MemberReadCounters] = None,
) -> Dict[str, Any]:
    """Verify all 9 pinned real local tool/DB/index/V3 assets from already-verified parsed manifest."""
    if not isinstance(raw, Mapping) or raw.get("schema") != "phase7_card8_gate0a_local_assets_manifest_v1_0":
        raise RuntimeError(
            f"ERR_LOCAL_ASSETS_MANIFEST_SCHEMA_MISMATCH:{raw.get('schema') if isinstance(raw, Mapping) else None!r}"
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
        if read_counters is not None:
            read_counters.record_tool_asset_read(asset_key, fpath)
        st = _check_regular_non_symlink(fpath, f"PINNED_ASSET_{asset_key}")
        if st.st_size != expected["bytes"]:
            raise RuntimeError(
                f"ERR_PINNED_ASSET_BYTES_MISMATCH:{asset_key}:"
                f"actual={st.st_size},expected={expected['bytes']}"
            )
        actual_sha = sha256_file(fpath) if verify_on_disk_sha256 else expected["sha256"]
        if verify_on_disk_sha256 and actual_sha != expected["sha256"]:
            raise RuntimeError(
                f"ERR_PINNED_ASSET_SHA_MISMATCH:{asset_key}:"
                f"actual={actual_sha},expected={expected['sha256']}"
            )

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
        "manifest_bytes": int(manifest_bytes),
        "manifest_sha256": manifest_sha256,
        "verified_count": len(verified_assets),
        "all_pinned_real_assets_verified": True,
        "assets": verified_assets,
    }


def verify_real_pinned_local_assets(
    manifest_path: Path = LOCAL_ASSETS_MANIFEST_PATH,
    *,
    verify_on_disk_sha256: bool = True,
    read_counters: Optional[MemberReadCounters] = None,
) -> Dict[str, Any]:
    """Verify all 9 pinned local tool/DB/index/V3 assets reading manifest bytes once via O_NOFOLLOW."""
    if read_counters is not None:
        read_counters.record_manifest_read("tools_manifest", manifest_path)
    raw_bytes, m_bytes, m_sha = read_regular_file_bytes_nofollow(
        manifest_path, "LOCAL_ASSETS_MANIFEST"
    )
    parsed = load_json_strict_bytes(raw_bytes, label="local_assets_manifest")
    return verify_real_pinned_local_assets_from_parsed(
        parsed,
        manifest_path=manifest_path,
        manifest_bytes=m_bytes,
        manifest_sha256=m_sha,
        verify_on_disk_sha256=verify_on_disk_sha256,
        read_counters=read_counters,
    )


def verify_pinned_local_tools_manifest_from_parsed(
    raw: Any,
    *,
    tools_manifest_path: Path,
    tools_manifest_bytes: int,
    tools_manifest_sha256: str,
    mode: str,
    allow_synthetic_tool_stubs: bool = False,
    read_counters: Optional[MemberReadCounters] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Path]]:
    """Verify pinned local tools/DBs/indexes + frozen V3 strictly from already-verified parsed bytes."""
    if mode == "live-offline" and allow_synthetic_tool_stubs:
        raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS")

    if not allow_synthetic_tool_stubs:
        real_check = verify_real_pinned_local_assets_from_parsed(
            raw,
            manifest_path=tools_manifest_path,
            manifest_bytes=tools_manifest_bytes,
            manifest_sha256=tools_manifest_sha256,
            verify_on_disk_sha256=True,
            read_counters=read_counters,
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
                "tools_manifest_bytes": int(tools_manifest_bytes),
                "tools_manifest_sha256": tools_manifest_sha256,
                "assets": op_tools,
            },
            resolved_paths,
        )

    if mode != "synthetic-gate0":
        raise RuntimeError(f"ERR_SYNTHETIC_STUBS_FORBIDDEN_IN_MODE:{mode}")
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
        exp_bytes = _validate_int(entry.get("bytes"), f"tools.{k}.bytes", min_value=1)
        exp_sha = entry.get("sha256")
        if not is_sha256_hex(exp_sha):
            raise ValueError(f"ERR_SYNTHETIC_TOOL_INVALID_SHA:{k}")

        if read_counters is not None:
            read_counters.record_tool_asset_read(k, fpath)
        st = _check_regular_non_symlink(fpath, f"SYNTHETIC_TOOL_{k}")
        if st.st_size != exp_bytes:
            raise RuntimeError(f"ERR_SYNTHETIC_TOOL_BYTES_MISMATCH:{k}")
        actual_sha = sha256_file(fpath)
        if actual_sha != exp_sha:
            raise RuntimeError(f"ERR_SYNTHETIC_TOOL_SHA_MISMATCH:{k}")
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
            "tools_manifest_bytes": int(tools_manifest_bytes),
            "tools_manifest_sha256": tools_manifest_sha256,
            "assets": op_tools,
        },
        resolved_paths,
    )


def verify_three_manifest_raw_digests_only(
    *,
    whitelist_manifest_path: Path,
    tools_manifest_path: Path,
    expected_h80_roster_path: Path,
    expected_manifest_digests: Optional[Mapping[str, str]] = None,
    read_counters: Optional[MemberReadCounters] = None,
) -> Dict[str, Tuple[bytes, int, str]]:
    """
    Zero-TOCTOU Step 3 (`Codex #1 s465.3 #2`):
      Reads ONLY the 3 manifest files' raw bytes via `lstat` + `O_NOFOLLOW` + `fstat`
      dev/ino verification and checks ALL THREE SHA-256 digests against
      `expected_manifest_digests` BEFORE touching ANY tool asset or payload member!
      On ANY digest mismatch, raises `ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS`
      with `tool_asset_reads == 0` AND `payload_member_reads == 0`.
    """
    _check_path_against_anti_leakage(str(whitelist_manifest_path), "WHITELIST_MANIFEST")
    _check_path_against_anti_leakage(str(expected_h80_roster_path), "EXPECTED_H80_ROSTER")

    if read_counters is not None:
        read_counters.record_manifest_read("whitelist_manifest", whitelist_manifest_path)
    wl_raw, wl_bytes, wl_sha = read_regular_file_bytes_nofollow(
        whitelist_manifest_path, "WHITELIST_MANIFEST"
    )

    if read_counters is not None:
        read_counters.record_manifest_read("tools_manifest", tools_manifest_path)
    tools_raw, tools_bytes, tools_sha = read_regular_file_bytes_nofollow(
        tools_manifest_path, "TOOLS_MANIFEST"
    )

    if read_counters is not None:
        read_counters.record_manifest_read("expected_h80_roster", expected_h80_roster_path)
    roster_raw, roster_bytes, roster_sha = read_regular_file_bytes_nofollow(
        expected_h80_roster_path, "EXPECTED_H80_ROSTER"
    )

    if expected_manifest_digests is not None:
        actual_map = {
            "whitelist_manifest_sha256": wl_sha,
            "tools_manifest_sha256": tools_sha,
            "expected_h80_roster_sha256": roster_sha,
        }
        for key in (
            "whitelist_manifest_sha256",
            "tools_manifest_sha256",
            "expected_h80_roster_sha256",
        ):
            expected_val = expected_manifest_digests.get(key)
            if not is_sha256_hex(expected_val) or actual_map[key] != expected_val:
                raise RuntimeError(
                    f"ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS:{key}:"
                    f"actual={actual_map[key]!r},expected={expected_val!r}"
                )

    return {
        "whitelist_manifest": (wl_raw, wl_bytes, wl_sha),
        "tools_manifest": (tools_raw, tools_bytes, tools_sha),
        "expected_h80_roster": (roster_raw, roster_bytes, roster_sha),
    }


def verify_and_load_preauthorized_manifests(
    *,
    whitelist_manifest_path: Path,
    tools_manifest_path: Path,
    expected_h80_roster_path: Path,
    mode: str,
    allow_synthetic_tool_stubs: bool = False,
    require_exact_80: bool = True,
    expected_manifest_digests: Optional[Mapping[str, str]] = None,
    read_counters: Optional[MemberReadCounters] = None,
) -> Dict[str, Any]:
    """
    Zero-TOCTOU Pre-Member-Access Manifest Loader (`Codex #1 s465.3 #2`):
      Phase A: Read ONLY the 3 manifest files' raw bytes and verify ALL THREE digests FIRST.
               If ANY mismatches -> raise `ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS` with
               `tool_asset_reads == 0` AND `payload_member_reads == 0`!
      Phase B: Parse JSON STRICTLY from those exact verified in-memory `raw_bytes` (ZERO re-open!).
      Phase C: ONLY THEN verify the 9 pinned tool assets and load whitelist payload members.
    """
    counters = read_counters if read_counters is not None else MemberReadCounters()

    # Phase A: Raw bytes + pre-member-access digest check ONLY
    raw_manifests = verify_three_manifest_raw_digests_only(
        whitelist_manifest_path=whitelist_manifest_path,
        tools_manifest_path=tools_manifest_path,
        expected_h80_roster_path=expected_h80_roster_path,
        expected_manifest_digests=expected_manifest_digests,
        read_counters=counters,
    )
    wl_raw, wl_bytes, wl_sha = raw_manifests["whitelist_manifest"]
    tools_raw, tools_bytes, tools_sha = raw_manifests["tools_manifest"]
    roster_raw, roster_bytes, roster_sha = raw_manifests["expected_h80_roster"]

    # Phase B: Parse strictly from already-verified in-memory bytes (NEVER re-open!)
    tools_parsed = load_json_strict_bytes(tools_raw, label="tools_manifest")
    roster_parsed = load_json_strict_bytes(roster_raw, label="expected_h80_roster")
    wl_parsed = load_json_strict_bytes(wl_raw, label="whitelist_manifest")

    # Phase C: ONLY NOW verify tool assets & load whitelist payload members
    det_tools_audit, op_tools_audit, resolved_tool_paths = (
        verify_pinned_local_tools_manifest_from_parsed(
            tools_parsed,
            tools_manifest_path=tools_manifest_path,
            tools_manifest_bytes=tools_bytes,
            tools_manifest_sha256=tools_sha,
            mode=mode,
            allow_synthetic_tool_stubs=allow_synthetic_tool_stubs,
            read_counters=counters,
        )
    )
    expected_h80_roster, det_roster_meta, op_roster_meta = (
        validate_expected_h80_roster_from_parsed(
            roster_parsed,
            roster_path=expected_h80_roster_path,
            roster_bytes=roster_bytes,
            roster_sha256=roster_sha,
            require_exact_80=require_exact_80,
            mode=mode,
        )
    )
    det_whitelist_audit, op_whitelist_audit, loaded_by_source_id = (
        validate_input_whitelist_manifest_from_parsed(
            wl_parsed,
            manifest_path=whitelist_manifest_path,
            manifest_bytes=wl_bytes,
            manifest_sha256=wl_sha,
            mode=mode,
            read_counters=counters,
        )
    )

    return {
        "det_tools_audit": det_tools_audit,
        "op_tools_audit": op_tools_audit,
        "resolved_tool_paths": resolved_tool_paths,
        "expected_h80_roster": expected_h80_roster,
        "det_roster_meta": det_roster_meta,
        "op_roster_meta": op_roster_meta,
        "det_whitelist_audit": det_whitelist_audit,
        "op_whitelist_audit": op_whitelist_audit,
        "loaded_by_source_id": loaded_by_source_id,
        "verified_manifest_digests": {
            "whitelist_manifest_sha256": wl_sha,
            "tools_manifest_sha256": tools_sha,
            "expected_h80_roster_sha256": roster_sha,
        },
        "manifest_digests_verified_pre_member_access": expected_manifest_digests is not None,
        "parsed_from_verified_raw_bytes_only": True,
        "read_counters": counters,
    }


# ============================================================================
# Subprocess Tool Runners & Strict Output Parsers (cmscan + mmseqs2)
# ============================================================================


def _run_tool_subprocess_in_worker_pgid(
    cmd: List[str],
    *,
    timeout_s: float,
    cwd: Path,
    tool_name: str,
) -> Tuple[int, bool, float, str, str, bool, List[int]]:
    """
    Run local CPU tool WITHOUT `start_new_session=True` so it stays in the worker's own
    process group (allowing controller `os.killpg(worker_pgid, SIGKILL)` to atomically kill
    both worker AND tool descendants). On internal timeout, kills the tool PID AND all `/proc`
    descendants and verifies zero surviving descendants.
    """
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
    )
    timed_out = False
    reaped_ok = True
    surviving: List[int] = []
    try:
        stdout_s, stderr_s = proc.communicate(timeout=max(0.05, float(timeout_s)))
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        timed_out = True
        reaped_ok, surviving, stdout_s, stderr_s = _kill_tool_tree_and_verify_reaped(proc)
        if not stderr_s:
            stderr_s = f"{tool_name} process tree killed on timeout"
        rc = -signal.SIGKILL
    wall_s = round(time.perf_counter() - t0, 4)
    return rc, timed_out, wall_s, stdout_s, stderr_s, reaped_ok, surviving


def parse_cmscan_tblout(
    tblout_text: str,
    expected_query_keys: set[str],
    *,
    max_evalue: float = DEFAULT_CMSCAN_EVALUE,
    stdout_text: Optional[str] = None,
    allow_synthetic_rfam_prefix: bool = False,
) -> Dict[str, Any]:
    """
    Strictly parse Infernal `cmscan --tblout` with mandatory header, `# [ok]` EOF trailer,
    and optional stdout query-accounting verification (Codex #1 s463.3 #2).
    """
    expected_set = {str(k) for k in expected_query_keys}
    if not expected_set:
        return {
            "parse_ok": True,
            "eof_ok": True,
            "header_ok": True,
            "query_accounted": True,
            "accounted_query_keys": [],
            "missing_accounted_query_keys": [],
            "hits": {},
            "parse_errors": [],
            "data_contradiction_errors": [],
            "parsed_rows": 0,
        }

    lines = tblout_text.splitlines() if isinstance(tblout_text, str) else []
    nonempty_lines = [ln.strip() for ln in lines if ln.strip()]

    header_ok = False
    for stripped in nonempty_lines:
        if stripped.startswith("#"):
            if stripped.startswith("#target name"):
                header_ok = True
                break
        else:
            break

    eof_ok = bool(nonempty_lines) and nonempty_lines[-1] == "# [ok]"

    if (not nonempty_lines) or (not header_ok) or (not eof_ok):
        return {
            "parse_ok": False,
            "eof_ok": False,
            "header_ok": header_ok,
            "query_accounted": False,
            "accounted_query_keys": [],
            "missing_accounted_query_keys": sorted(expected_set),
            "hits": {},
            "parse_errors": ["EMPTY_OR_TRUNCATED_TBLOUT_MISSING_HEADER_OR_OK_TRAILER"],
            "data_contradiction_errors": [],
            "parsed_rows": 0,
        }

    hits_map: Dict[str, set[str]] = {qid: set() for qid in expected_set}
    data_errors: List[str] = []
    parsed_rows = 0

    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed_rows += 1
        cols = stripped.split()
        if len(cols) < 17:
            data_errors.append(
                f"CMSCAN_TBLOUT_SHORT_ROW:line={lineno}:cols={len(cols)}"
            )
            continue
        target_acc_raw = cols[1]
        query_name = cols[2].strip()
        evalue_raw = cols[15].strip()

        if query_name not in expected_set:
            data_errors.append(
                f"CMSCAN_TBLOUT_UNKNOWN_QUERY:line={lineno}:query={query_name!r}"
            )
            continue
        norm_acc = normalize_rfam_family_id(
            target_acc_raw, allow_synthetic=allow_synthetic_rfam_prefix
        )
        if norm_acc is None:
            data_errors.append(
                f"CMSCAN_TBLOUT_INVALID_RFAM_ACC:line={lineno}:acc={target_acc_raw!r}"
            )
            continue
        try:
            evalue = float(evalue_raw)
        except ValueError:
            data_errors.append(
                f"CMSCAN_TBLOUT_INVALID_EVALUE:line={lineno}:evalue={evalue_raw!r}"
            )
            continue
        if not math.isfinite(evalue) or evalue < 0.0:
            data_errors.append(
                f"CMSCAN_TBLOUT_NONFINITE_EVALUE:line={lineno}:evalue={evalue_raw!r}"
            )
            continue
        if evalue <= max_evalue:
            hits_map[query_name].add(norm_acc)

    parse_errors: List[str] = list(data_errors)
    query_accounted: Optional[bool] = None
    accounted_keys: List[str] = []
    missing_accounted: List[str] = []

    if stdout_text is not None:
        stdout_nonempty = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
        stdout_ok_eof = bool(stdout_nonempty) and stdout_nonempty[-1] in ("[ok]", "# [ok]")
        found_queries: set[str] = set()
        for ln in stdout_nonempty:
            m = _CMSCAN_STDOUT_QUERY_RE.match(ln)
            if m is not None:
                found_queries.add(m.group(1).strip())
        missing_accounted = sorted(expected_set - found_queries)
        unexpected_accounted = sorted(found_queries - expected_set)
        accounted_keys = sorted(found_queries)
        if not stdout_ok_eof:
            parse_errors.append("CMSCAN_STDOUT_MISSING_OK_TRAILER")
        if missing_accounted:
            parse_errors.append(
                f"CMSCAN_STDOUT_INCOMPLETE_QUERY_ACCOUNTING:missing={len(missing_accounted)}"
            )
        if unexpected_accounted:
            parse_errors.append(
                f"CMSCAN_STDOUT_UNEXPECTED_QUERIES:count={len(unexpected_accounted)}"
            )
        query_accounted = (
            stdout_ok_eof and len(missing_accounted) == 0 and len(unexpected_accounted) == 0
        )

    parse_ok = (
        header_ok
        and eof_ok
        and len(parse_errors) == 0
        and (query_accounted is not False)
    )
    sorted_hits = (
        {qid: sorted(fams) for qid, fams in sorted(hits_map.items())} if parse_ok else {}
    )
    return {
        "parse_ok": parse_ok,
        "eof_ok": eof_ok,
        "header_ok": header_ok,
        "query_accounted": query_accounted,
        "accounted_query_keys": accounted_keys,
        "missing_accounted_query_keys": missing_accounted,
        "hits": sorted_hits,
        "parse_errors": parse_errors,
        "data_contradiction_errors": data_errors,
        "parsed_rows": parsed_rows,
    }


def run_local_cmscan_rfam(
    rna_sequences_by_query_key: Mapping[str, str],
    *,
    cmscan_bin: Path,
    rfam_cm_path: Path,
    limits: ToolResourceLimits,
    work_dir: Path,
    batch_label: str = "rna_rfam_scan",
    wall_clock_deadline: Optional[float] = None,
    allow_synthetic_rfam_prefix: bool = False,
    tool_version: str = DEFAULT_CMSCAN_TOOL_VERSION,
    db_version: str = DEFAULT_RFAM_DB_VERSION,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """
    Execute local `cmscan --tblout` against Rfam 14.9 inside worker's PGID with unified
    wall-clock budget, strict EOF/header/stdout query accounting, and failure receipt.
    """
    ordered_keys = sorted(rna_sequences_by_query_key.keys())
    expected_set = set(ordered_keys)
    receipt_id = f"LOCAL_CMSCAN_{batch_label}"
    if not ordered_keys:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "cmscan",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "COMPLETED_EMPTY_QUERY_SET",
                "completed": True,
                "executed_subprocess": False,
                "returncode": 0,
                "timed_out": False,
                "wall_s": 0.0,
                "error_code": None,
                "query_count": 0,
                "screened_query_keys": [],
                "output_eof_verified": True,
                "query_accounted": True,
                "output_sha256": hashlib.sha256(b"").hexdigest(),
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": True,
                "stderr_tail": "",
            },
        )

    effective_timeout_s = float(limits.max_cmscan_wall_s)
    if wall_clock_deadline is not None:
        remaining_s = wall_clock_deadline - time.monotonic()
        if remaining_s <= 0.0:
            return (
                {},
                {
                    "receipt_id": receipt_id,
                    "tool": "cmscan",
                    "tool_version": tool_version,
                    "db_version": db_version,
                    "batch_label": batch_label,
                    "status": "TOTAL_WALL_CLOCK_EXCEEDED",
                    "completed": False,
                    "executed_subprocess": False,
                    "returncode": -1,
                    "timed_out": True,
                    "wall_s": 0.0,
                    "error_code": "TOTAL_WALL_CLOCK_EXCEEDED",
                    "query_count": len(ordered_keys),
                    "screened_query_keys": [],
                    "output_eof_verified": False,
                    "query_accounted": False,
                    "output_sha256": None,
                    "parsed_hit_rows": 0,
                    "parse_contradictions": [],
                    "descendants_reaped_verified": True,
                    "stderr_tail": "total wall-clock deadline already exhausted prior to cmscan",
                },
            )
        effective_timeout_s = min(effective_timeout_s, remaining_s)

    batch_dir = work_dir / f"cmscan_{batch_label}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = batch_dir / "queries.fasta"
    tblout_path = batch_dir / "cmscan.tblout"

    with fasta_path.open("w", encoding="utf-8") as fh:
        for qid in ordered_keys:
            seq = rna_sequences_by_query_key[qid].upper().replace("T", "U")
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
    rc, timed_out, wall_s, stdout_s, stderr_s, reaped_ok, surviving = (
        _run_tool_subprocess_in_worker_pgid(
            cmd,
            timeout_s=effective_timeout_s,
            cwd=batch_dir,
            tool_name="cmscan",
        )
    )

    if timed_out:
        deadline_hit = (
            wall_clock_deadline is not None and time.monotonic() >= wall_clock_deadline
        )
        err_code = "TOTAL_WALL_CLOCK_EXCEEDED" if deadline_hit else "ERR_CMSCAN_TIMEOUT"
        status_code = "TOTAL_WALL_CLOCK_EXCEEDED" if deadline_hit else "TIMEOUT"
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "cmscan",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": status_code,
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": True,
                "wall_s": wall_s,
                "error_code": err_code,
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "query_accounted": False,
                "output_sha256": None,
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": reaped_ok,
                "surviving_descendant_pids": surviving,
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if rc != 0:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "cmscan",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_CMSCAN_NONZERO_RC",
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "query_accounted": False,
                "output_sha256": None,
                "parsed_hit_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if not tblout_path.is_file() or os.lstat(str(tblout_path)).st_size == 0:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "cmscan",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "TOOL_OUTPUT_INCOMPLETE",
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "TOOL_OUTPUT_INCOMPLETE",
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "query_accounted": False,
                "output_sha256": None,
                "parsed_hit_rows": 0,
                "parse_contradictions": ["EMPTY_OR_MISSING_CMSCAN_TBLOUT"],
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )

    output_sha = sha256_file(tblout_path)
    tblout_text = tblout_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_cmscan_tblout(
        tblout_text,
        expected_set,
        max_evalue=limits.cmscan_evalue_threshold,
        stdout_text=stdout_s,
        allow_synthetic_rfam_prefix=allow_synthetic_rfam_prefix,
    )
    if not parsed["parse_ok"]:
        is_data_contradiction = len(parsed["data_contradiction_errors"]) > 0
        status_str = "PARSE_CONTRADICTION" if is_data_contradiction else "TOOL_OUTPUT_INCOMPLETE"
        err_str = (
            "ERR_CMSCAN_PARSE_CONTRADICTION" if is_data_contradiction else "TOOL_OUTPUT_INCOMPLETE"
        )
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "cmscan",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": status_str,
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": err_str,
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": bool(parsed["eof_ok"]),
                "query_accounted": bool(parsed["query_accounted"]),
                "output_sha256": output_sha,
                "parsed_hit_rows": int(parsed["parsed_rows"]),
                "parse_contradictions": list(parsed["parse_errors"][:50]),
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )

    return (
        parsed["hits"],
        {
            "receipt_id": receipt_id,
            "tool": "cmscan",
            "tool_version": tool_version,
            "db_version": db_version,
            "batch_label": batch_label,
            "status": "COMPLETED",
            "completed": True,
            "executed_subprocess": True,
            "returncode": 0,
            "timed_out": False,
            "wall_s": wall_s,
            "error_code": None,
            "query_count": len(ordered_keys),
            "screened_query_keys": ordered_keys,
            "output_eof_verified": True,
            "query_accounted": True,
            "output_sha256": output_sha,
            "parsed_hit_rows": int(parsed["parsed_rows"]),
            "parse_contradictions": [],
            "descendants_reaped_verified": True,
            "stderr_tail": stderr_s[-500:],
        },
    )


def parse_mmseqs_cluster_tsv(
    tsv_text: str,
    expected_query_keys: set[str],
) -> Dict[str, Any]:
    """Strictly parse mmseqs2 `easy-cluster` 2-column TSV requiring 100% query coverage."""
    expected_set = {str(k) for k in expected_query_keys}
    if not expected_set:
        return {
            "parse_ok": True,
            "complete_query_coverage": True,
            "missing_query_keys": [],
            "clusters": {},
            "parse_errors": [],
            "data_contradiction_errors": [],
            "parsed_rows": 0,
        }

    rep_to_members: Dict[str, set[str]] = collections.defaultdict(set)
    seen_members: set[str] = set()
    data_errors: List[str] = []
    parsed_rows = 0

    for lineno, raw_line in enumerate(tsv_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed_rows += 1
        parts = stripped.split("\t")
        if len(parts) != 2:
            data_errors.append(f"MMSEQS_TSV_BAD_COLUMNS:line={lineno}:cols={len(parts)}")
            continue
        rep_id, mem_id = parts[0].strip(), parts[1].strip()
        if rep_id not in expected_set or mem_id not in expected_set:
            data_errors.append(
                f"MMSEQS_TSV_UNKNOWN_ID:line={lineno}:rep={rep_id!r}:mem={mem_id!r}"
            )
            continue
        rep_to_members[rep_id].add(rep_id)
        rep_to_members[rep_id].add(mem_id)
        seen_members.add(mem_id)

    missing = sorted(expected_set - seen_members)
    parse_errors = list(data_errors)
    if missing:
        parse_errors.append(
            f"TOOL_OUTPUT_INCOMPLETE:MMSEQS_TSV_MISSING_QUERIES:count={len(missing)}:sample={missing[:5]}"
        )
    if parse_errors:
        return {
            "parse_ok": False,
            "complete_query_coverage": len(missing) == 0,
            "missing_query_keys": missing,
            "clusters": {},
            "parse_errors": parse_errors,
            "data_contradiction_errors": data_errors,
            "parsed_rows": parsed_rows,
        }

    adj: Dict[str, set[str]] = {qid: set() for qid in expected_set}
    for members in rep_to_members.values():
        ms = sorted(members)
        anchor = ms[0]
        for other in ms[1:]:
            adj[anchor].add(other)
            adj[other].add(anchor)

    visited: set[str] = set()
    chain_to_cluster: Dict[str, str] = {}
    for start in sorted(expected_set):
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
        cid = "PROT_CLUST_" + hashlib.sha256(canonical_json_bytes(comp)).hexdigest()[:16]
        for mid in comp:
            chain_to_cluster[mid] = cid

    return {
        "parse_ok": True,
        "complete_query_coverage": True,
        "missing_query_keys": [],
        "clusters": chain_to_cluster,
        "parse_errors": [],
        "data_contradiction_errors": [],
        "parsed_rows": parsed_rows,
    }


def run_local_mmseqs_protein_clustering(
    protein_sequences_by_query_key: Mapping[str, str],
    *,
    mmseqs_bin: Path,
    limits: ToolResourceLimits,
    work_dir: Path,
    batch_label: str = "protein_homology",
    wall_clock_deadline: Optional[float] = None,
    tool_version: str = DEFAULT_MMSEQS_TOOL_VERSION,
    db_version: str = DEFAULT_MMSEQS_DB_VERSION,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    Execute local `mmseqs easy-cluster` inside worker's PGID with unified wall-clock budget,
    strict non-empty output & 100% query coverage verification, and failure receipt.
    """
    ordered_keys = sorted(protein_sequences_by_query_key.keys())
    expected_set = set(ordered_keys)
    receipt_id = f"LOCAL_MMSEQS_{batch_label}"
    if not ordered_keys:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "mmseqs",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "COMPLETED_EMPTY_QUERY_SET",
                "completed": True,
                "executed_subprocess": False,
                "returncode": 0,
                "timed_out": False,
                "wall_s": 0.0,
                "error_code": None,
                "query_count": 0,
                "screened_query_keys": [],
                "output_eof_verified": True,
                "output_sha256": hashlib.sha256(b"").hexdigest(),
                "parsed_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": True,
                "stderr_tail": "",
            },
        )

    effective_timeout_s = float(limits.max_mmseqs_wall_s)
    if wall_clock_deadline is not None:
        remaining_s = wall_clock_deadline - time.monotonic()
        if remaining_s <= 0.0:
            return (
                {},
                {
                    "receipt_id": receipt_id,
                    "tool": "mmseqs",
                    "tool_version": tool_version,
                    "db_version": db_version,
                    "batch_label": batch_label,
                    "status": "TOTAL_WALL_CLOCK_EXCEEDED",
                    "completed": False,
                    "executed_subprocess": False,
                    "returncode": -1,
                    "timed_out": True,
                    "wall_s": 0.0,
                    "error_code": "TOTAL_WALL_CLOCK_EXCEEDED",
                    "query_count": len(ordered_keys),
                    "screened_query_keys": [],
                    "output_eof_verified": False,
                    "output_sha256": None,
                    "parsed_rows": 0,
                    "parse_contradictions": [],
                    "descendants_reaped_verified": True,
                    "stderr_tail": "total wall-clock deadline already exhausted prior to mmseqs",
                },
            )
        effective_timeout_s = min(effective_timeout_s, remaining_s)

    batch_dir = work_dir / f"mmseqs_{batch_label}"
    tmp_dir = batch_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = batch_dir / "proteins.fasta"
    out_prefix = batch_dir / "clusters"
    cluster_tsv_path = batch_dir / "clusters_cluster.tsv"

    with fasta_path.open("w", encoding="utf-8") as fh:
        for qid in ordered_keys:
            seq = protein_sequences_by_query_key[qid].upper()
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
    rc, timed_out, wall_s, _stdout_s, stderr_s, reaped_ok, surviving = (
        _run_tool_subprocess_in_worker_pgid(
            cmd,
            timeout_s=effective_timeout_s,
            cwd=batch_dir,
            tool_name="mmseqs",
        )
    )

    if timed_out:
        deadline_hit = (
            wall_clock_deadline is not None and time.monotonic() >= wall_clock_deadline
        )
        err_code = "TOTAL_WALL_CLOCK_EXCEEDED" if deadline_hit else "ERR_MMSEQS_TIMEOUT"
        status_code = "TOTAL_WALL_CLOCK_EXCEEDED" if deadline_hit else "TIMEOUT"
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "mmseqs",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": status_code,
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": True,
                "wall_s": wall_s,
                "error_code": err_code,
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "output_sha256": None,
                "parsed_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": reaped_ok,
                "surviving_descendant_pids": surviving,
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if rc != 0:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "mmseqs",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "FAILED",
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "ERR_MMSEQS_NONZERO_RC",
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "output_sha256": None,
                "parsed_rows": 0,
                "parse_contradictions": [],
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )
    if not cluster_tsv_path.is_file() or os.lstat(str(cluster_tsv_path)).st_size == 0:
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "mmseqs",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": "TOOL_OUTPUT_INCOMPLETE",
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": "TOOL_OUTPUT_INCOMPLETE",
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "output_sha256": None,
                "parsed_rows": 0,
                "parse_contradictions": ["EMPTY_OR_MISSING_MMSEQS_CLUSTER_TSV"],
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )

    output_sha = sha256_file(cluster_tsv_path)
    tsv_text = cluster_tsv_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_mmseqs_cluster_tsv(tsv_text, expected_set)
    if not parsed["parse_ok"]:
        is_data_contradiction = len(parsed["data_contradiction_errors"]) > 0
        status_str = "PARSE_CONTRADICTION" if is_data_contradiction else "TOOL_OUTPUT_INCOMPLETE"
        err_str = (
            "ERR_MMSEQS_PARSE_CONTRADICTION" if is_data_contradiction else "TOOL_OUTPUT_INCOMPLETE"
        )
        return (
            {},
            {
                "receipt_id": receipt_id,
                "tool": "mmseqs",
                "tool_version": tool_version,
                "db_version": db_version,
                "batch_label": batch_label,
                "status": status_str,
                "completed": False,
                "executed_subprocess": True,
                "returncode": rc,
                "timed_out": False,
                "wall_s": wall_s,
                "error_code": err_str,
                "query_count": len(ordered_keys),
                "screened_query_keys": [],
                "output_eof_verified": False,
                "output_sha256": output_sha,
                "parsed_rows": int(parsed["parsed_rows"]),
                "parse_contradictions": list(parsed["parse_errors"][:50]),
                "descendants_reaped_verified": True,
                "stderr_tail": stderr_s[-1000:],
            },
        )

    return (
        parsed["clusters"],
        {
            "receipt_id": receipt_id,
            "tool": "mmseqs",
            "tool_version": tool_version,
            "db_version": db_version,
            "batch_label": batch_label,
            "status": "COMPLETED",
            "completed": True,
            "executed_subprocess": True,
            "returncode": 0,
            "timed_out": False,
            "wall_s": wall_s,
            "error_code": None,
            "query_count": len(ordered_keys),
            "screened_query_keys": ordered_keys,
            "output_eof_verified": True,
            "output_sha256": output_sha,
            "parsed_rows": int(parsed["parsed_rows"]),
            "parse_contradictions": [],
            "descendants_reaped_verified": True,
            "stderr_tail": stderr_s[-500:],
        },
    )


# ============================================================================
# Independent Receipt Verification & Disjoint Chain Evaluation (s463.3 #2 + s465.3 #1)
# ============================================================================


def verify_independent_tool_receipt(
    receipt: Optional[Mapping[str, Any]],
    *,
    expected_tool: str,
    query_key: str,
    expected_tool_version: Optional[str] = None,
    expected_db_version: Optional[str] = None,
    require_query_accounted: bool = False,
) -> bool:
    """Verify an independent completed tool receipt covers `query_key` with EOF + SHA-256."""
    if not isinstance(receipt, Mapping):
        return False
    if receipt.get("tool") != expected_tool:
        return False
    if receipt.get("completed") is not True:
        return False
    if receipt.get("returncode") != 0:
        return False
    if receipt.get("output_eof_verified") is not True:
        return False
    if require_query_accounted and receipt.get("query_accounted") is not True:
        return False
    if not is_sha256_hex(receipt.get("output_sha256")):
        return False
    r_tool_ver = receipt.get("tool_version")
    r_db_ver = receipt.get("db_version")
    if not _is_clean_nonempty_str(r_tool_ver) or not _is_clean_nonempty_str(r_db_ver):
        return False
    if expected_tool_version is not None and r_tool_ver != expected_tool_version:
        return False
    if expected_db_version is not None and r_db_ver != expected_db_version:
        return False
    screened = receipt.get("screened_query_keys")
    if not isinstance(screened, (list, tuple, set, frozenset)):
        return False
    return query_key in screened


def _has_chain_key_alias_mismatch(chain_record: Mapping[str, Any]) -> bool:
    """Return True if both `chain_key` and `query_key` are provided (non-None) and contradict."""
    ck_present = "chain_key" in chain_record and chain_record["chain_key"] is not None
    qk_present = "query_key" in chain_record and chain_record["query_key"] is not None
    if not (ck_present and qk_present):
        return False
    ck_raw = chain_record["chain_key"]
    qk_raw = chain_record["query_key"]
    if not isinstance(ck_raw, str) or not isinstance(qk_raw, str):
        return True
    ck_norm = ck_raw.strip()
    qk_norm = qk_raw.strip()
    if not ck_norm or not qk_norm or ck_norm != qk_norm:
        return True
    return False


def _extract_chain_query_key(chain_record: Mapping[str, Any]) -> Optional[str]:
    """Return clean non-empty query_key (supporting explicit `query_key` or `chain_key`)."""
    qk = chain_record.get("query_key")
    if qk is not None:
        return qk if _is_clean_nonempty_str(qk) else None
    ck = chain_record.get("chain_key")
    if ck is not None:
        return ck if _is_clean_nonempty_str(ck) else None
    return None


def evaluate_rna_chain_record(
    chain_record: Mapping[str, Any],
    *,
    local_cmscan_hits: Optional[Mapping[str, List[str]]],
    local_cmscan_receipt: Optional[Mapping[str, Any]],
    preexisting_tool_receipts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    min_screenable_rna_nt: int = DEFAULT_MIN_SCREENABLE_RNA_NT,
    allow_synthetic_rfam_prefix: bool = False,
    default_source_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single RNA chain into one exact disjoint `RnaChainScreeningStatus`."""
    query_key = _extract_chain_query_key(chain_record)
    chain_key_disp = str(query_key or chain_record.get("chain_key", ""))
    canonical_id = chain_record.get("canonical_chain_id")
    seq_raw = chain_record.get("sequence")
    seq_sha_claimed = chain_record.get("seq_sha256")
    source_id = chain_record.get("source_id") or default_source_id
    tool_version = chain_record.get("tool_version")
    db_version = chain_record.get("db_version")
    receipt_id = chain_record.get("receipt_id")
    duplicate_flag = bool(chain_record.get("duplicate_or_collision", False))
    unassignable_flag = bool(chain_record.get("unassignable", False))
    claimed_status = chain_record.get("preexisting_status")
    claimed_families = chain_record.get("preexisting_rfam_families")
    preexisting_cmscan_completed = chain_record.get("preexisting_cmscan_completed")

    # 1. Contradictory alias mismatch (`chain_key != query_key`) fails closed!
    if _has_chain_key_alias_mismatch(chain_record):
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.CONTRADICTION.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "CONTRADICTION_ALIAS_MISMATCH_CHAIN_KEY_NE_QUERY_KEY",
        }

    # 2. Duplicate / collision takes precedence
    if duplicate_flag:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "DUPLICATE_OR_COLLISION_IDENTITY",
        }

    # 3. Check explicit preexisting logical / format contradictions FIRST (fail-closed!)
    pre_norm_families: List[str] = []
    if claimed_status is not None:
        if claimed_status == RnaChainScreeningStatus.SCREENED_HIT.value:
            if (
                not isinstance(claimed_families, list)
                or len(claimed_families) == 0
                or preexisting_cmscan_completed is False
            ):
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_SCREENED_HIT_EMPTY_OR_UNCOMPLETED",
                }
            cleaned_fams: set[str] = set()
            for raw_fam in claimed_families:
                norm_fam = normalize_rfam_family_id(
                    raw_fam, allow_synthetic=allow_synthetic_rfam_prefix
                )
                if norm_fam is None:
                    return {
                        "chain_key": chain_key_disp,
                        "query_key": query_key,
                        "canonical_chain_id": canonical_id,
                        "status": RnaChainScreeningStatus.CONTRADICTION.value,
                        "rfam_families": [],
                        "cmscan_completed": False,
                        "reason": f"CONTRADICTION_INVALID_OR_BLANK_RFAM_FAMILY:{raw_fam!r}",
                    }
                cleaned_fams.add(norm_fam)
            if not cleaned_fams:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_EMPTY_NORMALIZED_RFAM_SET",
                }
            pre_norm_families = sorted(cleaned_fams)
        elif claimed_status == RnaChainScreeningStatus.SCREENED_NO_HIT.value:
            if isinstance(claimed_families, list) and len(claimed_families) > 0:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_SCREENED_NO_HIT_WITH_NONEMPTY_FAMILIES",
                }
            if preexisting_cmscan_completed is False:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_BARE_NO_HIT_WITHOUT_COMPLETED_CMSCAN",
                }
        else:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.CONTRADICTION.value,
                "rfam_families": [],
                "cmscan_completed": False,
                "reason": f"CONTRADICTION_INVALID_PREEXISTING_STATUS:{claimed_status!r}",
            }

    # 4. Canonical identity check
    if unassignable_flag or not _is_clean_nonempty_str(canonical_id):
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "UNASSIGNABLE_CANONICAL_IDENTITY",
        }

    # 5. Sequence availability, validity, length, & seq_sha256 check
    if seq_raw is None or (isinstance(seq_raw, str) and len(seq_raw.strip()) == 0):
        if claimed_status is not None or preexisting_cmscan_completed is True:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
                "rfam_families": [],
                "cmscan_completed": False,
                "reason": "UNASSIGNABLE_BARE_PREEXISTING_FLAGS_WITHOUT_VERIFIED_SEQUENCE",
            }
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.MISSING_SEQUENCE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "MISSING_RNA_SEQUENCE",
        }

    norm_seq = normalize_rna_sequence(seq_raw)
    if norm_seq is None:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.CONTRADICTION.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "CONTRADICTION_INVALID_RNA_SEQUENCE_ALPHABET",
        }

    actual_seq_sha = compute_seq_sha256(norm_seq)
    if seq_sha_claimed is not None:
        if not is_sha256_hex(seq_sha_claimed) or seq_sha_claimed != actual_seq_sha:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.CONTRADICTION.value,
                "rfam_families": [],
                "cmscan_completed": False,
                "reason": "CONTRADICTION_RNA_SEQ_SHA256_MISMATCH",
            }

    if len(norm_seq) < min_screenable_rna_nt:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": f"SHORT_RNA_LT_{min_screenable_rna_nt}NT",
        }

    if seq_sha_claimed != actual_seq_sha:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "UNASSIGNABLE_MISSING_SEQ_SHA256",
        }
    if query_key is None:
        return {
            "chain_key": chain_key_disp,
            "query_key": None,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
            "rfam_families": [],
            "cmscan_completed": False,
            "reason": "UNASSIGNABLE_MISSING_QUERY_KEY",
        }

    # 6. Preexisting independent verified receipt
    pre_verified = False
    if (
        claimed_status
        in (
            RnaChainScreeningStatus.SCREENED_HIT.value,
            RnaChainScreeningStatus.SCREENED_NO_HIT.value,
        )
        and preexisting_cmscan_completed is True
        and _is_clean_nonempty_str(source_id)
        and _is_clean_nonempty_str(tool_version)
        and _is_clean_nonempty_str(db_version)
        and _is_clean_nonempty_str(receipt_id)
        and isinstance(preexisting_tool_receipts, Mapping)
        and str(receipt_id) in preexisting_tool_receipts
    ):
        ext_rec = preexisting_tool_receipts[str(receipt_id)]
        if verify_independent_tool_receipt(
            ext_rec,
            expected_tool="cmscan",
            query_key=query_key,
            expected_tool_version=str(tool_version),
            expected_db_version=str(db_version),
            require_query_accounted=False,
        ):
            pre_verified = True

    # 7. Local cmscan resolution
    if local_cmscan_receipt is not None:
        if not local_cmscan_receipt.get("completed", False):
            err_code = local_cmscan_receipt.get("error_code") or "ERR_CMSCAN_FAILED"
            if local_cmscan_receipt.get("status") == "PARSE_CONTRADICTION":
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": err_code,
                }
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
                "rfam_families": [],
                "cmscan_completed": False,
                "reason": err_code,
            }

        if (
            _is_clean_nonempty_str(source_id)
            and local_cmscan_hits is not None
            and query_key in local_cmscan_hits
            and verify_independent_tool_receipt(
                local_cmscan_receipt,
                expected_tool="cmscan",
                query_key=query_key,
                require_query_accounted=True,
            )
        ):
            local_fams: set[str] = set()
            for raw_fam in local_cmscan_hits[query_key]:
                nf = normalize_rfam_family_id(
                    raw_fam, allow_synthetic=allow_synthetic_rfam_prefix
                )
                if nf is None:
                    return {
                        "chain_key": chain_key_disp,
                        "query_key": query_key,
                        "canonical_chain_id": canonical_id,
                        "status": RnaChainScreeningStatus.CONTRADICTION.value,
                        "rfam_families": [],
                        "cmscan_completed": False,
                        "reason": f"CONTRADICTION_LOCAL_INVALID_RFAM:{raw_fam!r}",
                    }
                local_fams.add(nf)
            local_fams_sorted = sorted(local_fams)

            if pre_verified and local_fams_sorted != pre_norm_families:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.CONTRADICTION.value,
                    "rfam_families": [],
                    "cmscan_completed": False,
                    "reason": "CONTRADICTION_PREEXISTING_VS_LOCAL_CMSCAN_MISMATCH",
                }
            if local_fams_sorted:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": RnaChainScreeningStatus.SCREENED_HIT.value,
                    "rfam_families": local_fams_sorted,
                    "cmscan_completed": True,
                    "reason": "LOCAL_CMSCAN_VERIFIED_HIT",
                }
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.SCREENED_NO_HIT.value,
                "rfam_families": [],
                "cmscan_completed": True,
                "reason": "LOCAL_CMSCAN_VERIFIED_NO_HIT",
            }

    # 8. Verified preexisting fallback
    if pre_verified:
        if claimed_status == RnaChainScreeningStatus.SCREENED_HIT.value:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": RnaChainScreeningStatus.SCREENED_HIT.value,
                "rfam_families": pre_norm_families,
                "cmscan_completed": True,
                "reason": "PREEXISTING_RECEIPT_VERIFIED_CMSCAN_HIT",
            }
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": RnaChainScreeningStatus.SCREENED_NO_HIT.value,
            "rfam_families": [],
            "cmscan_completed": True,
            "reason": "PREEXISTING_RECEIPT_VERIFIED_CMSCAN_NO_HIT",
        }

    return {
        "chain_key": chain_key_disp,
        "query_key": query_key,
        "canonical_chain_id": canonical_id,
        "status": RnaChainScreeningStatus.UNASSIGNABLE.value,
        "rfam_families": [],
        "cmscan_completed": False,
        "reason": "UNASSIGNABLE_NO_VERIFIED_INDEPENDENT_CMSCAN_RECEIPT",
    }


def evaluate_protein_chain_record(
    chain_record: Mapping[str, Any],
    *,
    local_mmseqs_clusters: Optional[Mapping[str, str]],
    local_mmseqs_receipt: Optional[Mapping[str, Any]],
    preexisting_tool_receipts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    default_source_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single protein chain into one exact disjoint `ProteinChainScreeningStatus`."""
    query_key = _extract_chain_query_key(chain_record)
    chain_key_disp = str(query_key or chain_record.get("chain_key", ""))
    canonical_id = chain_record.get("canonical_chain_id")
    seq_raw = chain_record.get("sequence")
    seq_sha_claimed = chain_record.get("seq_sha256")
    source_id = chain_record.get("source_id") or default_source_id
    tool_version = chain_record.get("tool_version")
    db_version = chain_record.get("db_version")
    receipt_id = chain_record.get("receipt_id")
    duplicate_flag = bool(chain_record.get("duplicate_or_collision", False))
    unassignable_flag = bool(chain_record.get("unassignable", False))
    pre_cluster_raw = chain_record.get("preexisting_protein_cluster_id")
    pre_completed = chain_record.get("preexisting_mmseqs_completed")

    # 1. Contradictory alias mismatch (`chain_key != query_key`) fails closed!
    if _has_chain_key_alias_mismatch(chain_record):
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.CONTRADICTION.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "CONTRADICTION_ALIAS_MISMATCH_CHAIN_KEY_NE_QUERY_KEY",
        }

    # 2. Duplicate / collision takes precedence
    if duplicate_flag:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.DUPLICATE_OR_COLLISION.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "DUPLICATE_OR_COLLISION_IDENTITY",
        }

    # 3. Check explicit preexisting logical / format contradictions FIRST
    pre_cluster_norm: Optional[str] = None
    if pre_cluster_raw is not None:
        pre_cluster_norm = normalize_protein_cluster_id(pre_cluster_raw)
        if pre_cluster_norm is None:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": f"CONTRADICTION_INVALID_OR_BLANK_PROTEIN_CLUSTER:{pre_cluster_raw!r}",
            }
        if pre_completed is False:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": "CONTRADICTION_PROTEIN_CLUSTER_WITHOUT_COMPLETED_MMSEQS",
            }

    # 4. Canonical identity check
    if unassignable_flag or not _is_clean_nonempty_str(canonical_id):
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "UNASSIGNABLE_CANONICAL_IDENTITY",
        }

    # 5. Sequence availability, validity, & seq_sha256 check
    if seq_raw is None or (isinstance(seq_raw, str) and len(seq_raw.strip()) == 0):
        if pre_cluster_raw is not None or pre_completed is True:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": "UNASSIGNABLE_BARE_PREEXISTING_FLAGS_WITHOUT_VERIFIED_SEQUENCE",
            }
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.MISSING_SEQUENCE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "MISSING_PROTEIN_SEQUENCE",
        }

    norm_seq = normalize_protein_sequence(seq_raw)
    if norm_seq is None:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.CONTRADICTION.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "CONTRADICTION_INVALID_PROTEIN_SEQUENCE_ALPHABET",
        }

    actual_seq_sha = compute_seq_sha256(norm_seq)
    if seq_sha_claimed is not None:
        if not is_sha256_hex(seq_sha_claimed) or seq_sha_claimed != actual_seq_sha:
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": "CONTRADICTION_PROTEIN_SEQ_SHA256_MISMATCH",
            }

    if seq_sha_claimed != actual_seq_sha:
        return {
            "chain_key": chain_key_disp,
            "query_key": query_key,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "UNASSIGNABLE_MISSING_SEQ_SHA256",
        }
    if query_key is None:
        return {
            "chain_key": chain_key_disp,
            "query_key": None,
            "canonical_chain_id": canonical_id,
            "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
            "protein_cluster_id": None,
            "mmseqs_completed": False,
            "reason": "UNASSIGNABLE_MISSING_QUERY_KEY",
        }

    # 6. Local mmseqs2 resolution
    if local_mmseqs_receipt is not None:
        if not local_mmseqs_receipt.get("completed", False):
            err_code = local_mmseqs_receipt.get("error_code") or "ERR_MMSEQS_FAILED"
            if local_mmseqs_receipt.get("status") == "PARSE_CONTRADICTION":
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                    "protein_cluster_id": None,
                    "mmseqs_completed": False,
                    "reason": err_code,
                }
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value,
                "protein_cluster_id": None,
                "mmseqs_completed": False,
                "reason": err_code,
            }

        if (
            _is_clean_nonempty_str(source_id)
            and local_mmseqs_clusters is not None
            and query_key in local_mmseqs_clusters
            and verify_independent_tool_receipt(
                local_mmseqs_receipt,
                expected_tool="mmseqs",
                query_key=query_key,
            )
        ):
            clust_norm = normalize_protein_cluster_id(local_mmseqs_clusters[query_key])
            if clust_norm is None:
                return {
                    "chain_key": chain_key_disp,
                    "query_key": query_key,
                    "canonical_chain_id": canonical_id,
                    "status": ProteinChainScreeningStatus.CONTRADICTION.value,
                    "protein_cluster_id": None,
                    "mmseqs_completed": False,
                    "reason": "CONTRADICTION_LOCAL_INVALID_PROTEIN_CLUSTER",
                }
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.SCREENED_CLUSTERED.value,
                "protein_cluster_id": clust_norm,
                "mmseqs_completed": True,
                "reason": "LOCAL_MMSEQS_VERIFIED_CLUSTER",
            }

    # 7. Preexisting verified receipt fallback
    if (
        pre_cluster_norm is not None
        and pre_completed is True
        and _is_clean_nonempty_str(source_id)
        and _is_clean_nonempty_str(tool_version)
        and _is_clean_nonempty_str(db_version)
        and _is_clean_nonempty_str(receipt_id)
        and isinstance(preexisting_tool_receipts, Mapping)
        and str(receipt_id) in preexisting_tool_receipts
    ):
        ext_rec = preexisting_tool_receipts[str(receipt_id)]
        if verify_independent_tool_receipt(
            ext_rec,
            expected_tool="mmseqs",
            query_key=query_key,
            expected_tool_version=str(tool_version),
            expected_db_version=str(db_version),
        ):
            return {
                "chain_key": chain_key_disp,
                "query_key": query_key,
                "canonical_chain_id": canonical_id,
                "status": ProteinChainScreeningStatus.SCREENED_CLUSTERED.value,
                "protein_cluster_id": pre_cluster_norm,
                "mmseqs_completed": True,
                "reason": "PREEXISTING_RECEIPT_VERIFIED_MMSEQS_CLUSTER",
            }

    return {
        "chain_key": chain_key_disp,
        "query_key": query_key,
        "canonical_chain_id": canonical_id,
        "status": ProteinChainScreeningStatus.UNASSIGNABLE.value,
        "protein_cluster_id": None,
        "mmseqs_completed": False,
        "reason": "UNASSIGNABLE_NO_VERIFIED_INDEPENDENT_MMSEQS_RECEIPT",
    }


# ============================================================================
# V3 Closure #1 (`Codex #1 s465.3 #1`): Global Identity & Query-Key Uniqueness
# Audit Across ALL H80 + Candidate Entries (Protein + RNA, Pre-Tool!)
# ============================================================================


def audit_global_identity_and_query_key_uniqueness(
    h80_items: Sequence[Mapping[str, Any]],
    candidate_items: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Comprehensive pre-tool global identity & query-key uniqueness audit across ALL H80
    entries AND ALL candidate entries (protein + RNA), explicitly distinguishing legal
    identical sequence content (`seq_sha256` equal on distinct canonical chains with
    distinct unique `query_key`s) from illegal identity/query-key collisions and alias
    mismatches (`Codex #1 s465.3 #1`, closing `Akeys.py`).

    Checks ALL 6 invariants globally:
      U1: Global `canonical_chain_id` uniqueness (intra-entry, intra-domain, cross-domain, cross-modality).
      U2: Global `query_key` uniqueness EVEN WHEN `seq_sha256` is identical!
      U3: Unique `h80_id` within H80, unique `entry_id` within candidates, zero `h80_id == entry_id`.
      U4: Alias consistency (`chain_key` present alongside `query_key` MUST equal `query_key`).
      U5: Zero protein-vs-RNA `query_key` or `canonical_chain_id` overlap.
      U6: Screening query table builder never silently merges duplicate `query_key`s.
    """
    h80_id_counts: Dict[str, int] = collections.Counter()
    cand_id_counts: Dict[str, int] = collections.Counter()

    canon_occurrences: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    qk_occurrences: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seq_occurrences: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)

    violations: List[Dict[str, Any]] = []
    alias_mismatches: List[Dict[str, Any]] = []
    entry_and_h80_collisions: List[Dict[str, Any]] = []
    canonical_chain_id_collisions: List[Dict[str, Any]] = []
    query_key_collisions: List[Dict[str, Any]] = []
    cross_domain_collisions: List[Dict[str, Any]] = []
    cross_modality_collisions: List[Dict[str, Any]] = []

    offending_h80_ids: set[str] = set()
    offending_entry_ids: set[str] = set()
    offending_canonical_chain_ids: set[str] = set()
    offending_query_keys: set[str] = set()
    collision_kinds: set[str] = set()

    total_chains_checked = 0

    def _record_owner(domain: str, owner_id: str) -> None:
        if domain == "H80":
            offending_h80_ids.add(owner_id)
        else:
            offending_entry_ids.add(owner_id)

    def _scan_domain(
        records: Sequence[Mapping[str, Any]],
        *,
        domain: str,
        id_field: str,
        id_counter: Dict[str, int],
    ) -> None:
        nonlocal total_chains_checked
        for rec_idx, item in enumerate(records):
            if not isinstance(item, Mapping):
                raise ValueError(f"ERR_{domain}_ITEM_NOT_MAPPING:index={rec_idx}")
            raw_oid = item.get(id_field)
            oid_norm = raw_oid.strip() if isinstance(raw_oid, str) else ""
            if not oid_norm:
                oid_norm = f"<EMPTY_{id_field.upper()}_{rec_idx}>"
            if isinstance(raw_oid, str) and (
                raw_oid != oid_norm or _CONTROL_CHAR_RE.search(raw_oid) is not None
            ):
                ckind = f"NON_CANONICAL_WHITESPACE_{id_field.upper()}"
                collision_kinds.add(ckind)
                _record_owner(domain, oid_norm)
                violations.append(
                    {
                        "collision_kind": ckind,
                        "domain": domain,
                        "owner_id": oid_norm,
                        "raw_value": raw_oid,
                    }
                )
            id_counter[oid_norm] += 1

            for modality, chains_key in (("protein", "protein_chains"), ("rna", "rna_chains")):
                chains_raw = item.get(chains_key, [])
                if chains_raw is None:
                    chains_raw = []
                if not isinstance(chains_raw, list):
                    raise ValueError(f"ERR_{domain}_{chains_key.upper()}_NOT_LIST:{oid_norm}")
                for c_idx, chain in enumerate(chains_raw):
                    if not isinstance(chain, Mapping):
                        raise ValueError(
                            f"ERR_{domain}_{chains_key.upper()}_ITEM_NOT_MAPPING:{oid_norm}[{c_idx}]"
                        )
                    total_chains_checked += 1

                    canon_raw = chain.get("canonical_chain_id")
                    canon_norm = canon_raw.strip() if isinstance(canon_raw, str) else ""
                    if isinstance(canon_raw, str) and (
                        canon_raw != canon_norm or _CONTROL_CHAR_RE.search(canon_raw) is not None
                    ):
                        ckind = "NON_CANONICAL_WHITESPACE_CANONICAL_CHAIN_ID"
                        collision_kinds.add(ckind)
                        _record_owner(domain, oid_norm)
                        if canon_norm:
                            offending_canonical_chain_ids.add(canon_norm)
                        violations.append(
                            {
                                "collision_kind": ckind,
                                "domain": domain,
                                "owner_id": oid_norm,
                                "modality": modality,
                                "canonical_chain_id": canon_norm or None,
                            }
                        )

                    qk_present = "query_key" in chain and chain["query_key"] is not None
                    ck_present = "chain_key" in chain and chain["chain_key"] is not None
                    qk_raw = chain.get("query_key")
                    ck_raw = chain.get("chain_key")
                    qk_norm = qk_raw.strip() if isinstance(qk_raw, str) else ""
                    ck_norm = ck_raw.strip() if isinstance(ck_raw, str) else ""

                    if isinstance(qk_raw, str) and (
                        qk_raw != qk_norm or _CONTROL_CHAR_RE.search(qk_raw) is not None
                    ):
                        ckind = "NON_CANONICAL_WHITESPACE_QUERY_KEY"
                        collision_kinds.add(ckind)
                        _record_owner(domain, oid_norm)
                        if canon_norm:
                            offending_canonical_chain_ids.add(canon_norm)
                        if qk_norm:
                            offending_query_keys.add(qk_norm)
                        violations.append(
                            {
                                "collision_kind": ckind,
                                "domain": domain,
                                "owner_id": oid_norm,
                                "modality": modality,
                                "query_key": qk_norm or None,
                            }
                        )
                    if isinstance(ck_raw, str) and (
                        ck_raw != ck_norm or _CONTROL_CHAR_RE.search(ck_raw) is not None
                    ):
                        ckind = "NON_CANONICAL_WHITESPACE_CHAIN_KEY"
                        collision_kinds.add(ckind)
                        _record_owner(domain, oid_norm)
                        if canon_norm:
                            offending_canonical_chain_ids.add(canon_norm)
                        if ck_norm:
                            offending_query_keys.add(ck_norm)
                        violations.append(
                            {
                                "collision_kind": ckind,
                                "domain": domain,
                                "owner_id": oid_norm,
                                "modality": modality,
                                "chain_key": ck_norm or None,
                            }
                        )

                    # Invariant U4: alias consistency (`chain_key` vs `query_key`)
                    if ck_present and qk_present:
                        if (
                            not isinstance(ck_raw, str)
                            or not isinstance(qk_raw, str)
                            or not ck_norm
                            or not qk_norm
                            or ck_norm != qk_norm
                        ):
                            ckind = "ALIAS_MISMATCH_CHAIN_KEY_NE_QUERY_KEY"
                            collision_kinds.add(ckind)
                            _record_owner(domain, oid_norm)
                            if canon_norm:
                                offending_canonical_chain_ids.add(canon_norm)
                            if qk_norm:
                                offending_query_keys.add(qk_norm)
                            if ck_norm:
                                offending_query_keys.add(ck_norm)
                            rec_am = {
                                "collision_kind": ckind,
                                "domain": domain,
                                "owner_id": oid_norm,
                                "modality": modality,
                                "chain_index": c_idx,
                                "canonical_chain_id": canon_norm or None,
                                "query_key": qk_norm or None,
                                "chain_key": ck_norm or None,
                            }
                            alias_mismatches.append(rec_am)
                            violations.append(rec_am)

                    eff_qk = qk_norm if qk_present else ck_norm

                    # Content fingerprint strictly separated from identity
                    raw_seq = chain.get("sequence")
                    norm_seq = (
                        normalize_protein_sequence(raw_seq)
                        if modality == "protein"
                        else normalize_rna_sequence(raw_seq)
                    )
                    if norm_seq is not None:
                        eff_seq_sha = compute_seq_sha256(norm_seq)
                    else:
                        claimed_sha = chain.get("seq_sha256")
                        eff_seq_sha = (
                            str(claimed_sha).strip()
                            if isinstance(claimed_sha, str) and claimed_sha.strip()
                            else None
                        )

                    occ = {
                        "domain": domain,
                        "owner_id": oid_norm,
                        "modality": modality,
                        "chain_index": c_idx,
                        "canonical_chain_id": canon_norm or None,
                        "query_key": eff_qk or None,
                        "seq_sha256": eff_seq_sha,
                    }
                    if canon_norm:
                        canon_occurrences[canon_norm].append(occ)
                    if eff_qk:
                        qk_occurrences[eff_qk].append(occ)
                    if eff_seq_sha and canon_norm and eff_qk:
                        seq_occurrences[(modality, eff_seq_sha)].append(occ)

    _scan_domain(h80_items, domain="H80", id_field="h80_id", id_counter=h80_id_counts)
    _scan_domain(
        candidate_items, domain="CANDIDATE", id_field="entry_id", id_counter=cand_id_counts
    )

    # Invariant U3: entry_id / h80_id uniqueness within domain & across domains
    for hid, cnt in sorted(h80_id_counts.items()):
        if cnt > 1:
            ckind = "DUPLICATE_H80_ID"
            collision_kinds.add(ckind)
            offending_h80_ids.add(hid)
            rec_c = {
                "collision_kind": ckind,
                "domain": "H80",
                "id_value": hid,
                "occurrence_count": cnt,
            }
            entry_and_h80_collisions.append(rec_c)
            violations.append(rec_c)

    for eid, cnt in sorted(cand_id_counts.items()):
        if cnt > 1:
            ckind = "DUPLICATE_CANDIDATE_ENTRY_ID"
            collision_kinds.add(ckind)
            offending_entry_ids.add(eid)
            rec_c = {
                "collision_kind": ckind,
                "domain": "CANDIDATE",
                "id_value": eid,
                "occurrence_count": cnt,
            }
            entry_and_h80_collisions.append(rec_c)
            violations.append(rec_c)

    for shared_id in sorted(set(h80_id_counts.keys()) & set(cand_id_counts.keys())):
        ckind = "CROSS_DOMAIN_ENTRY_ID_VS_H80_ID_COLLISION"
        collision_kinds.add(ckind)
        offending_h80_ids.add(shared_id)
        offending_entry_ids.add(shared_id)
        rec_c = {
            "collision_kind": ckind,
            "id_value": shared_id,
            "domains": ["CANDIDATE", "H80"],
        }
        entry_and_h80_collisions.append(rec_c)
        cross_domain_collisions.append(rec_c)
        violations.append(rec_c)

    # Invariants U1 & U5: global canonical_chain_id uniqueness
    for cid, occs in sorted(canon_occurrences.items()):
        if len(occs) <= 1:
            continue
        domains = sorted({o["domain"] for o in occs})
        modalities = sorted({o["modality"] for o in occs})
        owner_pairs = [(o["domain"], o["owner_id"]) for o in occs]
        kinds_here: List[str] = []
        if len(modalities) > 1:
            kinds_here.append("CROSS_MODALITY_PROTEIN_VS_RNA_CANONICAL_CHAIN_ID_COLLISION")
        if len(domains) > 1:
            kinds_here.append("CROSS_DOMAIN_H80_VS_CANDIDATE_CANONICAL_CHAIN_ID_COLLISION")
        if len(set(owner_pairs)) < len(owner_pairs):
            kinds_here.append("INTRA_ENTRY_CANONICAL_CHAIN_ID_COLLISION")
        if len(domains) == 1 and len(set(owner_pairs)) > 1:
            kinds_here.append("INTRA_DOMAIN_CANONICAL_CHAIN_ID_COLLISION")
        if not kinds_here:
            kinds_here.append("INTRA_DOMAIN_CANONICAL_CHAIN_ID_COLLISION")

        offending_canonical_chain_ids.add(cid)
        for o in occs:
            _record_owner(o["domain"], o["owner_id"])
            if o["query_key"]:
                offending_query_keys.add(o["query_key"])
        for k in kinds_here:
            collision_kinds.add(k)

        sorted_occs = sorted(
            occs,
            key=lambda o: (
                o["domain"],
                o["owner_id"],
                o["modality"],
                o["chain_index"],
                str(o["query_key"] or ""),
            ),
        )
        rec_cc = {
            "canonical_chain_id": cid,
            "collision_kinds": sorted(kinds_here),
            "domains": domains,
            "modalities": modalities,
            "occurrence_count": len(sorted_occs),
            "occurrences": sorted_occs,
        }
        canonical_chain_id_collisions.append(rec_cc)
        if len(domains) > 1:
            cross_domain_collisions.append(rec_cc)
        if len(modalities) > 1:
            cross_modality_collisions.append(rec_cc)
        violations.append(rec_cc)

    # Invariants U2 & U5: global query_key uniqueness EVEN WHEN seq_sha256 is identical!
    for qk, occs in sorted(qk_occurrences.items()):
        if len(occs) <= 1:
            continue
        domains = sorted({o["domain"] for o in occs})
        modalities = sorted({o["modality"] for o in occs})
        owner_pairs = [(o["domain"], o["owner_id"]) for o in occs]
        seq_shas = sorted({o["seq_sha256"] for o in occs if o["seq_sha256"]})
        same_content = len(seq_shas) == 1 and all(o["seq_sha256"] is not None for o in occs)

        kinds_here = []
        if len(modalities) > 1:
            kinds_here.append("CROSS_MODALITY_PROTEIN_VS_RNA_QUERY_KEY_COLLISION")
        if len(domains) > 1:
            kinds_here.append("CROSS_DOMAIN_H80_VS_CANDIDATE_QUERY_KEY_COLLISION")
        if len(set(owner_pairs)) < len(owner_pairs):
            kinds_here.append("INTRA_ENTRY_QUERY_KEY_COLLISION")
        if len(domains) == 1 and len(set(owner_pairs)) > 1:
            kinds_here.append(
                "INTRA_DOMAIN_QUERY_KEY_COLLISION_SAME_CONTENT"
                if same_content
                else "INTRA_DOMAIN_QUERY_KEY_COLLISION_DIFF_CONTENT"
            )
        if not kinds_here:
            kinds_here.append(
                "INTRA_DOMAIN_QUERY_KEY_COLLISION_SAME_CONTENT"
                if same_content
                else "INTRA_DOMAIN_QUERY_KEY_COLLISION_DIFF_CONTENT"
            )

        offending_query_keys.add(qk)
        for o in occs:
            _record_owner(o["domain"], o["owner_id"])
            if o["canonical_chain_id"]:
                offending_canonical_chain_ids.add(o["canonical_chain_id"])
        for k in kinds_here:
            collision_kinds.add(k)

        sorted_occs = sorted(
            occs,
            key=lambda o: (
                o["domain"],
                o["owner_id"],
                o["modality"],
                o["chain_index"],
                str(o["canonical_chain_id"] or ""),
            ),
        )
        rec_qk = {
            "query_key": qk,
            "collision_kinds": sorted(kinds_here),
            "same_seq_sha256": same_content,
            "distinct_seq_sha256s": seq_shas,
            "domains": domains,
            "modalities": modalities,
            "occurrence_count": len(sorted_occs),
            "occurrences": sorted_occs,
        }
        query_key_collisions.append(rec_qk)
        if len(domains) > 1:
            cross_domain_collisions.append(rec_qk)
        if len(modalities) > 1:
            cross_modality_collisions.append(rec_qk)
        violations.append(rec_qk)

    # Legal identical-content tracking (same seq_sha256 on distinct canonical_chain_ids & distinct query_keys!)
    same_content_distinct_identity_group_count = 0
    same_content_distinct_identity_chain_count = 0
    for (_modality, _ssha), occs in sorted(seq_occurrences.items()):
        if len(occs) < 2:
            continue
        cids = [o["canonical_chain_id"] for o in occs]
        qks = [o["query_key"] for o in occs]
        if (
            len(set(cids)) == len(occs)
            and len(set(qks)) == len(occs)
            and all(c not in offending_canonical_chain_ids for c in cids)
            and all(q not in offending_query_keys for q in qks)
        ):
            same_content_distinct_identity_group_count += 1
            same_content_distinct_identity_chain_count += len(occs)

    alias_mismatches.sort(
        key=lambda r: (r["domain"], r["owner_id"], r["modality"], int(r["chain_index"]))
    )

    identity_uniqueness_verified = len(violations) == 0
    return {
        "identity_uniqueness_verified": identity_uniqueness_verified,
        "checked_before_screening_tools": True,
        "checked_domains": ["H80", "CANDIDATE"],
        "checked_modalities": ["protein", "rna"],
        "same_content_distinct_identity_permitted": True,
        "total_h80_entries": len(h80_items),
        "total_candidate_entries": len(candidate_items),
        "total_chains_checked": total_chains_checked,
        "unique_canonical_chain_id_count": len(canon_occurrences),
        "unique_query_key_count": len(qk_occurrences),
        "same_content_distinct_identity_group_count": same_content_distinct_identity_group_count,
        "same_content_distinct_identity_chain_count": same_content_distinct_identity_chain_count,
        "violation_count": len(violations),
        "collision_kinds": sorted(collision_kinds),
        "offending_h80_ids": sorted(offending_h80_ids),
        "offending_entry_ids": sorted(offending_entry_ids),
        "offending_canonical_chain_ids": sorted(offending_canonical_chain_ids),
        "offending_query_keys": sorted(offending_query_keys),
        "canonical_chain_id_collisions": canonical_chain_id_collisions,
        "query_key_collisions": query_key_collisions,
        "entry_and_h80_id_collisions": entry_and_h80_collisions,
        "cross_domain_collisions": cross_domain_collisions,
        "cross_modality_collisions": cross_modality_collisions,
        "alias_mismatches": alias_mismatches,
        "violations": violations,
    }


# ============================================================================
# Fixed-H80 Reconciliation with External Roster Equality & Global Uniqueness
# ============================================================================


def _aggregate_rna_entry_status(
    chain_results: Sequence[Mapping[str, Any]],
    *,
    required_chain_ids: Sequence[str],
    observed_chain_ids: set[str],
    has_global_collision: bool,
    raw_chain_count: int,
) -> str:
    """Collapse per-chain disjoint RNA statuses + roster checks into one entry-level status."""
    req_set = set(required_chain_ids)
    unexpected_ids = observed_chain_ids - req_set
    missing_req_ids = req_set - observed_chain_ids

    statuses = {c["status"] for c in chain_results}

    if RnaChainScreeningStatus.CONTRADICTION.value in statuses:
        return H80EntryReconcileStatus.CONTRADICTION.value
    if RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value in statuses:
        return H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value
    if has_global_collision or RnaChainScreeningStatus.DUPLICATE_OR_COLLISION.value in statuses:
        return H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value
    if unexpected_ids:
        return H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value
    if raw_chain_count < len(req_set):
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value
    if missing_req_ids:
        if RnaChainScreeningStatus.UNASSIGNABLE.value in statuses:
            return H80EntryReconcileStatus.UNASSIGNABLE.value
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value
    if not chain_results:
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value

    for non_complete in (
        RnaChainScreeningStatus.MISSING_SEQUENCE.value,
        RnaChainScreeningStatus.UNASSIGNABLE.value,
        RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value,
    ):
        if non_complete in statuses:
            return non_complete

    if not all(c.get("cmscan_completed") is True for c in chain_results):
        return H80EntryReconcileStatus.CONTRADICTION.value
    if RnaChainScreeningStatus.SCREENED_HIT.value in statuses:
        return H80EntryReconcileStatus.COMPLETE_SCREENED_HIT.value
    return H80EntryReconcileStatus.COMPLETE_SCREENED_NO_HIT.value


def _aggregate_protein_entry_status(
    chain_results: Sequence[Mapping[str, Any]],
    *,
    required_chain_ids: Sequence[str],
    observed_chain_ids: set[str],
    has_global_collision: bool,
    raw_chain_count: int,
) -> str:
    """Collapse per-chain disjoint protein statuses + roster checks into one entry-level status."""
    req_set = set(required_chain_ids)
    unexpected_ids = observed_chain_ids - req_set
    missing_req_ids = req_set - observed_chain_ids

    statuses = {c["status"] for c in chain_results}

    if ProteinChainScreeningStatus.CONTRADICTION.value in statuses:
        return H80EntryReconcileStatus.CONTRADICTION.value
    if ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value in statuses:
        return H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value
    if has_global_collision or ProteinChainScreeningStatus.DUPLICATE_OR_COLLISION.value in statuses:
        return H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value
    if unexpected_ids:
        return H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value
    if raw_chain_count < len(req_set):
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value
    if missing_req_ids:
        if ProteinChainScreeningStatus.UNASSIGNABLE.value in statuses:
            return H80EntryReconcileStatus.UNASSIGNABLE.value
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value
    if not chain_results:
        return H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value

    for non_complete in (
        ProteinChainScreeningStatus.MISSING_SEQUENCE.value,
        ProteinChainScreeningStatus.UNASSIGNABLE.value,
    ):
        if non_complete in statuses:
            return non_complete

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
    expected_h80_roster: Mapping[str, Mapping[str, Any]],
    local_cmscan_hits: Optional[Mapping[str, List[str]]],
    local_cmscan_receipt: Optional[Mapping[str, Any]],
    local_mmseqs_clusters: Optional[Mapping[str, str]],
    local_mmseqs_receipt: Optional[Mapping[str, Any]],
    preexisting_tool_receipts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    min_screenable_rna_nt: int = DEFAULT_MIN_SCREENABLE_RNA_NT,
    require_exact_80: bool = True,
    allow_synthetic_rfam_prefix: bool = False,
    default_source_id: Optional[str] = None,
    mode: str = "synthetic-gate0",
    external_colliding_chain_ids: Optional[set[str]] = None,
    external_colliding_query_keys: Optional[set[str]] = None,
    external_colliding_h80_ids: Optional[set[str]] = None,
) -> Tuple[Dict[str, Any], set[str], set[str]]:
    """
    Fixed-H80 item-by-item identity reconciliation with external `expected_h80_roster` equality,
    global chain-ID & query-key uniqueness (including cross-domain H80-vs-candidate collisions),
    alias consistency, verifiable per-chain provenance, and strict H80 Protein vs RNA separation.
    """
    if isinstance(h80_items, (str, bytes)) or not isinstance(h80_items, Sequence):
        raise ValueError("h80_items must be a sequence of H80 item records")

    roster = validate_expected_h80_roster_dict(
        expected_h80_roster,
        require_exact_80=require_exact_80,
        mode=mode,
    )
    n_total = len(roster)

    items_by_id: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    unexpected_extra_h80_ids: List[str] = []
    duplicate_h80_ids: set[str] = set()

    global_chain_occurrences: Dict[str, List[str]] = collections.defaultdict(list)
    global_query_key_occurrences: Dict[str, List[str]] = collections.defaultdict(list)

    for idx, item in enumerate(h80_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"ERR_H80_ITEM_NOT_MAPPING:index={idx}")
        hid = str(item.get("h80_id", "")).strip()
        raw_prot_chains = item.get("protein_chains", [])
        raw_rna_chains = item.get("rna_chains", [])
        if not isinstance(raw_prot_chains, list) or not isinstance(raw_rna_chains, list):
            raise ValueError(f"ERR_H80_CHAINS_NOT_LIST:{hid}")

        for c in raw_prot_chains:
            if isinstance(c, Mapping):
                cid = str(c.get("canonical_chain_id") or "").strip()
                if cid:
                    global_chain_occurrences[cid].append(f"{hid}:protein")
                qk = _extract_chain_query_key(c)
                if qk:
                    global_query_key_occurrences[qk].append(f"{hid}:protein")
        for c in raw_rna_chains:
            if isinstance(c, Mapping):
                cid = str(c.get("canonical_chain_id") or "").strip()
                if cid:
                    global_chain_occurrences[cid].append(f"{hid}:rna")
                qk = _extract_chain_query_key(c)
                if qk:
                    global_query_key_occurrences[qk].append(f"{hid}:rna")

        if hid in roster:
            items_by_id[hid].append(item)
            if len(items_by_id[hid]) > 1:
                duplicate_h80_ids.add(hid)
        else:
            unexpected_extra_h80_ids.append(hid or f"<EMPTY_H80_ID_AT_{idx}>")

    unexpected_extra_h80_ids.sort()
    missing_expected_h80_ids = sorted(hid for hid in roster.keys() if hid not in items_by_id)
    ext_cids = set(external_colliding_chain_ids or ())
    ext_qks = set(external_colliding_query_keys or ())
    ext_hids = set(external_colliding_h80_ids or ())

    colliding_chain_ids = sorted(
        {cid for cid, locs in global_chain_occurrences.items() if len(locs) > 1}
        | (ext_cids & set(global_chain_occurrences.keys()))
    )
    colliding_chain_id_set = set(colliding_chain_ids) | ext_cids
    colliding_query_keys = sorted(
        {qk for qk, locs in global_query_key_occurrences.items() if len(locs) > 1}
        | (ext_qks & set(global_query_key_occurrences.keys()))
    )
    colliding_query_key_set = set(colliding_query_keys) | ext_qks

    prot_entry_status_counts: Dict[str, int] = {
        H80EntryReconcileStatus.COMPLETE_PROTEIN_CLUSTERED.value: 0,
        H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value: 0,
        H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value: 0,
        H80EntryReconcileStatus.MISSING_SEQUENCE.value: 0,
        H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value: 0,
        H80EntryReconcileStatus.UNASSIGNABLE.value: 0,
        H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value: 0,
        H80EntryReconcileStatus.CONTRADICTION.value: 0,
    }
    rna_entry_status_counts_after: Dict[str, int] = {
        H80EntryReconcileStatus.COMPLETE_SCREENED_HIT.value: 0,
        H80EntryReconcileStatus.COMPLETE_SCREENED_NO_HIT.value: 0,
        H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value: 0,
        H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value: 0,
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
        "missing_required_chain_h80_rna_ids": [],
        "roster_mismatch_h80_rna_ids": [],
        "unscreened_short_h80_rna_ids": [],
        "unassignable_h80_rna_ids": [],
        "duplicate_or_collision_h80_rna_ids": [],
        "failed_h80_rna_ids": [],
        "contradiction_h80_rna_ids": [],
    }
    prot_gap_buckets: Dict[str, List[str]] = {
        "missing_h80_protein_ids": [],
        "missing_required_chain_h80_protein_ids": [],
        "roster_mismatch_h80_protein_ids": [],
        "unassignable_h80_protein_ids": [],
        "duplicate_or_collision_h80_protein_ids": [],
        "failed_h80_protein_ids": [],
        "contradiction_h80_protein_ids": [],
    }

    before_complete_ids: List[str] = []
    after_complete_ids: List[str] = []
    prot_complete_ids: List[str] = []
    per_item_records: List[Dict[str, Any]] = []
    chain_roster_mismatch_entries: List[str] = []

    for h80_id in sorted(roster.keys()):
        req_prot = roster[h80_id]["required_protein_chain_ids"]
        req_rna = roster[h80_id]["required_rna_chain_ids"]

        matched_items = items_by_id.get(h80_id, [])
        if not matched_items:
            prot_status = H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value
            rna_status_before = H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value
            rna_status_after = H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value
            prot_entry_status_counts[prot_status] += 1
            rna_entry_status_counts_before[rna_status_before] += 1
            rna_entry_status_counts_after[rna_status_after] += 1
            prot_gap_buckets["roster_mismatch_h80_protein_ids"].append(h80_id)
            rna_gap_buckets["roster_mismatch_h80_rna_ids"].append(h80_id)
            per_item_records.append(
                {
                    "h80_id": h80_id,
                    "present_in_panel": False,
                    "protein_status": prot_status,
                    "rna_rfam_status_before_local_cmscan": rna_status_before,
                    "rna_rfam_status_after_local_cmscan": rna_status_after,
                    "protein_chain_count": 0,
                    "rna_chain_count": 0,
                    "verified_rfam_families": [],
                    "verified_protein_clusters": [],
                }
            )
            continue

        item = matched_items[0]
        item_dup = (
            (h80_id in duplicate_h80_ids)
            or (h80_id in ext_hids)
            or bool(item.get("duplicate_or_collision", False))
        )
        raw_prot_chains = item.get("protein_chains", [])
        raw_rna_chains = item.get("rna_chains", [])

        obs_prot_ids: set[str] = set()
        obs_rna_ids: set[str] = set()
        prot_has_global_collision = item_dup
        rna_has_global_collision = item_dup

        prot_evals: List[Dict[str, Any]] = []
        for c in raw_prot_chains:
            c_copy = dict(c)
            cid = str(c_copy.get("canonical_chain_id") or "").strip()
            qk = _extract_chain_query_key(c_copy)
            if cid:
                obs_prot_ids.add(cid)
            if (
                item_dup
                or (cid and cid in colliding_chain_id_set)
                or (qk and qk in colliding_query_key_set)
            ):
                c_copy["duplicate_or_collision"] = True
                prot_has_global_collision = True
            ev = evaluate_protein_chain_record(
                c_copy,
                local_mmseqs_clusters=local_mmseqs_clusters,
                local_mmseqs_receipt=local_mmseqs_receipt,
                preexisting_tool_receipts=preexisting_tool_receipts,
                default_source_id=default_source_id,
            )
            prot_evals.append(ev)
            prot_chain_status_counts[ev["status"]] += 1
            if ev["protein_cluster_id"] and not prot_has_global_collision:
                h80_verified_protein_clusters.add(ev["protein_cluster_id"])

        prot_entry_status = _aggregate_protein_entry_status(
            prot_evals,
            required_chain_ids=req_prot,
            observed_chain_ids=obs_prot_ids,
            has_global_collision=prot_has_global_collision,
            raw_chain_count=len(raw_prot_chains),
        )
        prot_entry_status_counts[prot_entry_status] += 1

        if prot_entry_status == H80EntryReconcileStatus.COMPLETE_PROTEIN_CLUSTERED.value:
            prot_complete_ids.append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.MISSING_SEQUENCE.value:
            prot_gap_buckets["missing_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value:
            prot_gap_buckets["missing_required_chain_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value:
            prot_gap_buckets["roster_mismatch_h80_protein_ids"].append(h80_id)
            chain_roster_mismatch_entries.append(f"{h80_id}:protein")
        elif prot_entry_status == H80EntryReconcileStatus.DUPLICATE_OR_COLLISION.value:
            prot_gap_buckets["duplicate_or_collision_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value:
            prot_gap_buckets["failed_h80_protein_ids"].append(h80_id)
        elif prot_entry_status == H80EntryReconcileStatus.CONTRADICTION.value:
            prot_gap_buckets["contradiction_h80_protein_ids"].append(h80_id)
        else:
            prot_gap_buckets["unassignable_h80_protein_ids"].append(h80_id)

        rna_evals_before: List[Dict[str, Any]] = []
        rna_evals_after: List[Dict[str, Any]] = []
        item_rfam_fams: set[str] = set()
        for c in raw_rna_chains:
            c_copy = dict(c)
            cid = str(c_copy.get("canonical_chain_id") or "").strip()
            qk = _extract_chain_query_key(c_copy)
            if cid:
                obs_rna_ids.add(cid)
            if (
                item_dup
                or (cid and cid in colliding_chain_id_set)
                or (qk and qk in colliding_query_key_set)
            ):
                c_copy["duplicate_or_collision"] = True
                rna_has_global_collision = True

            ev_before = evaluate_rna_chain_record(
                c_copy,
                local_cmscan_hits=None,
                local_cmscan_receipt=None,
                preexisting_tool_receipts=preexisting_tool_receipts,
                min_screenable_rna_nt=min_screenable_rna_nt,
                allow_synthetic_rfam_prefix=allow_synthetic_rfam_prefix,
                default_source_id=default_source_id,
            )
            ev_after = evaluate_rna_chain_record(
                c_copy,
                local_cmscan_hits=local_cmscan_hits,
                local_cmscan_receipt=local_cmscan_receipt,
                preexisting_tool_receipts=preexisting_tool_receipts,
                min_screenable_rna_nt=min_screenable_rna_nt,
                allow_synthetic_rfam_prefix=allow_synthetic_rfam_prefix,
                default_source_id=default_source_id,
            )
            rna_evals_before.append(ev_before)
            rna_evals_after.append(ev_after)
            rna_chain_status_counts[ev_after["status"]] += 1
            if not rna_has_global_collision:
                for fam in ev_after["rfam_families"]:
                    item_rfam_fams.add(fam)
                    h80_verified_rfam_families.add(fam)

        rna_status_before = _aggregate_rna_entry_status(
            rna_evals_before,
            required_chain_ids=req_rna,
            observed_chain_ids=obs_rna_ids,
            has_global_collision=rna_has_global_collision,
            raw_chain_count=len(raw_rna_chains),
        )
        rna_status_after = _aggregate_rna_entry_status(
            rna_evals_after,
            required_chain_ids=req_rna,
            observed_chain_ids=obs_rna_ids,
            has_global_collision=rna_has_global_collision,
            raw_chain_count=len(raw_rna_chains),
        )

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
        elif rna_status_after == H80EntryReconcileStatus.MISSING_REQUIRED_CHAIN.value:
            rna_gap_buckets["missing_required_chain_h80_rna_ids"].append(h80_id)
        elif rna_status_after == H80EntryReconcileStatus.UNEXPECTED_ROSTER_MISMATCH.value:
            rna_gap_buckets["roster_mismatch_h80_rna_ids"].append(h80_id)
            chain_roster_mismatch_entries.append(f"{h80_id}:rna")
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
                "present_in_panel": True,
                "protein_status": prot_entry_status,
                "rna_rfam_status_before_local_cmscan": rna_status_before,
                "rna_rfam_status_after_local_cmscan": rna_status_after,
                "protein_chain_count": len(prot_evals),
                "rna_chain_count": len(rna_evals_after),
                "verified_rfam_families": sorted(item_rfam_fams),
                "verified_protein_clusters": sorted(
                    {
                        e["protein_cluster_id"]
                        for e in prot_evals
                        if e["protein_cluster_id"] and not prot_has_global_collision
                    }
                ),
            }
        )

    for b in rna_gap_buckets.values():
        b.sort()
    for b in prot_gap_buckets.values():
        b.sort()
    chain_roster_mismatch_entries.sort()

    x_prot = len(prot_complete_ids)
    x_rna_before = len(before_complete_ids)
    x_rna_after = len(after_complete_ids)

    prot_contradictions = prot_entry_status_counts[H80EntryReconcileStatus.CONTRADICTION.value]
    prot_tool_fails = prot_entry_status_counts[H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value]
    rna_contradictions = rna_entry_status_counts_after[H80EntryReconcileStatus.CONTRADICTION.value]
    rna_tool_fails = rna_entry_status_counts_after[H80EntryReconcileStatus.TOOL_EXECUTION_FAILED.value]

    roster_mismatch_count = (
        len(missing_expected_h80_ids)
        + len(unexpected_extra_h80_ids)
        + len(chain_roster_mismatch_entries)
    )
    global_chain_collision_count = (
        len(colliding_chain_ids)
        + len(colliding_query_keys)
        + len(duplicate_h80_ids)
        + len(ext_hids & set(roster.keys()))
    )
    total_h80_contradictions = (
        prot_contradictions
        + rna_contradictions
        + global_chain_collision_count
        + roster_mismatch_count
    )

    prot_has_fatal = (
        prot_contradictions > 0
        or prot_tool_fails > 0
        or global_chain_collision_count > 0
        or roster_mismatch_count > 0
    )
    rna_has_fatal = (
        rna_contradictions > 0
        or rna_tool_fails > 0
        or global_chain_collision_count > 0
        or roster_mismatch_count > 0
    )

    prot_cov = _coverage_label_from_counts(x_prot, n_total, has_fatal=prot_has_fatal)
    rna_cov_before = _coverage_label_from_counts(
        x_rna_before,
        n_total,
        has_fatal=(global_chain_collision_count > 0 or roster_mismatch_count > 0),
    )
    rna_cov_after = _coverage_label_from_counts(x_rna_after, n_total, has_fatal=rna_has_fatal)

    all_unresolved_rna = sorted(hid for bucket in rna_gap_buckets.values() for hid in bucket)
    all_unresolved_prot = sorted(hid for bucket in prot_gap_buckets.values() for hid in bucket)
    newly_resolved_rna = sorted(set(after_complete_ids) - set(before_complete_ids))

    if sum(prot_entry_status_counts.values()) != n_total:
        raise RuntimeError("ERR_H80_PROTEIN_DENOMINATOR_CONSERVATION_BROKEN")
    if sum(rna_entry_status_counts_after.values()) != n_total:
        raise RuntimeError("ERR_H80_RNA_DENOMINATOR_CONSERVATION_BROKEN")
    if x_prot + len(all_unresolved_prot) != n_total:
        raise RuntimeError("ERR_H80_PROTEIN_GAP_CONSERVATION_BROKEN")
    if x_rna_after + len(all_unresolved_rna) != n_total:
        raise RuntimeError("ERR_H80_RNA_GAP_CONSERVATION_BROKEN")

    roster_equality_audit = {
        "expected_h80_count": n_total,
        "observed_item_count": len(h80_items),
        "missing_expected_h80_ids": missing_expected_h80_ids,
        "unexpected_extra_h80_ids": unexpected_extra_h80_ids,
        "duplicate_h80_ids": sorted(duplicate_h80_ids),
        "chain_roster_mismatch_entries": chain_roster_mismatch_entries,
        "roster_equality_verified": (
            len(missing_expected_h80_ids) == 0
            and len(unexpected_extra_h80_ids) == 0
            and len(duplicate_h80_ids) == 0
            and len(chain_roster_mismatch_entries) == 0
        ),
    }

    reconciliation = {
        "total_h80_items": n_total,
        "require_exact_80": require_exact_80,
        "zero_protein_substitution_for_rna_confirmed": True,
        "zero_bare_flag_acceptance_confirmed": True,
        "roster_equality_audit": roster_equality_audit,
        "global_chain_uniqueness_verified": (
            len(colliding_chain_ids) == 0
            and len(colliding_query_keys) == 0
            and len(duplicate_h80_ids) == 0
            and len(ext_hids & set(roster.keys())) == 0
        ),
        "global_chain_collision_count": global_chain_collision_count,
        "colliding_chain_ids": colliding_chain_ids,
        "colliding_query_keys": colliding_query_keys,
        "contradiction_count": total_h80_contradictions,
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
# Core End-to-End Stage-1B-1 V3 Audit Orchestrator
# ============================================================================


def _extract_bundle_tables(
    loaded_by_source_id: Mapping[str, Mapping[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
    Dict[str, Any],
    Optional[str],
    Optional[str],
]:
    """Collect H80 items, candidates, explicit edges, preexisting receipts, and optional config."""
    h80_items: List[Dict[str, Any]] = []
    candidate_items: List[Dict[str, Any]] = []
    explicit_edges: List[Dict[str, Any]] = []
    preexisting_receipts: Dict[str, Dict[str, Any]] = {}
    registry_config_overrides: Dict[str, Any] = {}
    h80_source_id: Optional[str] = None
    cand_source_id: Optional[str] = None

    for source_id, info in sorted(loaded_by_source_id.items()):
        role = info["role"]
        payload = info["payload"]
        if role == "H80_PANEL_MANIFEST":
            items = payload.get("items") if isinstance(payload, Mapping) else payload
            if not isinstance(items, list):
                raise ValueError(f"ERR_H80_SOURCE_MISSING_ITEMS:{source_id}")
            if h80_source_id is None:
                h80_source_id = source_id
            for it in items:
                if isinstance(it, Mapping):
                    it_copy = dict(it)
                    it_copy.setdefault("_whitelist_source_id", source_id)
                    h80_items.append(it_copy)
        elif role == "CANDIDATE_METADATA_TABLE":
            recs = payload.get("records") if isinstance(payload, Mapping) else payload
            if not isinstance(recs, list):
                raise ValueError(f"ERR_CANDIDATE_SOURCE_MISSING_RECORDS:{source_id}")
            if cand_source_id is None:
                cand_source_id = source_id
            for r in recs:
                if isinstance(r, Mapping):
                    r_copy = dict(r)
                    r_copy.setdefault("_whitelist_source_id", source_id)
                    candidate_items.append(r_copy)
            if isinstance(payload, Mapping) and isinstance(
                payload.get("registry_config_overrides"), Mapping
            ):
                registry_config_overrides.update(dict(payload["registry_config_overrides"]))
        elif role == "EXPLICIT_CONFLICT_EDGES_TABLE":
            edges = payload.get("edges") if isinstance(payload, Mapping) else payload
            if not isinstance(edges, list):
                raise ValueError(f"ERR_EDGES_SOURCE_MISSING_EDGES:{source_id}")
            explicit_edges.extend(edges)
        elif role == "PREEXISTING_TOOL_RECEIPTS_MANIFEST":
            if isinstance(payload, Mapping):
                if payload.get("schema") not in (None, PREEXISTING_RECEIPTS_SCHEMA):
                    raise ValueError(
                        f"ERR_PREEXISTING_RECEIPTS_SCHEMA_MISMATCH:{source_id}:{payload.get('schema')!r}"
                    )
                rec_list = payload.get("receipts")
            else:
                rec_list = payload
            if not isinstance(rec_list, list):
                raise ValueError(f"ERR_PREEXISTING_RECEIPTS_NOT_LIST:{source_id}")
            for rec in rec_list:
                if not isinstance(rec, Mapping):
                    raise ValueError(f"ERR_PREEXISTING_RECEIPT_ENTRY_NOT_MAPPING:{source_id}")
                rid = _validate_nonempty_clean_str(
                    rec.get("receipt_id"), f"{source_id}.receipt_id"
                )
                if rid in preexisting_receipts:
                    raise ValueError(f"ERR_DUPLICATE_PREEXISTING_RECEIPT_ID:{rid}")
                preexisting_receipts[rid] = dict(rec)
        elif role in (
            "PREEXISTING_RFAM_TABLE",
            "PREEXISTING_PROTEIN_CLUSTER_TABLE",
            "CARD5_CARD6_AUDIT_TABLE",
            "PROTECTED_DEDUP_MANIFEST",
            "SEQUENCE_METADATA_JSON",
        ):
            continue
        else:
            raise ValueError(f"ERR_UNHANDLED_WHITELIST_ROLE:{role}")

    if not h80_items:
        raise ValueError("ERR_NO_H80_PANEL_ITEMS_IN_WHITELIST")
    if not candidate_items:
        raise ValueError("ERR_NO_CANDIDATE_RECORDS_IN_WHITELIST")
    return (
        h80_items,
        candidate_items,
        explicit_edges,
        preexisting_receipts,
        registry_config_overrides,
        h80_source_id,
        cand_source_id,
    )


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


def _merge_graph_edge_audit_status(
    derived_status: str, override_status: Optional[str]
) -> str:
    """Conservative merge of conflict_graph_edge_audit (MISSING_EDGE > UNAUDITED > AUDITED_COMPLETE)."""
    vals = {derived_status}
    if override_status is not None:
        vals.add(str(override_status))
    if "MISSING_EDGE" in vals:
        return "MISSING_EDGE"
    if "UNAUDITED" in vals:
        return "UNAUDITED"
    return "AUDITED_COMPLETE"


def execute_stage1b1_with_member_read_counters(
    *,
    mode: str,
    whitelist_manifest_path: Path,
    tools_manifest_path: Path,
    expected_h80_roster_path: Path,
    output_path: Path,
    run_id: str,
    limits: ToolResourceLimits,
    require_exact_80: bool = True,
    allow_synthetic_tool_stubs: bool = False,
    authorization_receipt_path: Optional[Path] = None,
    approval_manifest_path: Optional[Path] = None,
    ledger_dir: Optional[Path] = None,
    vault_probe_path: Path = VAULT_EACCES_PROBE_PATH,
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
    gate0_test_path: Path = DEFAULT_GATE0_TEST_PATH,
    require_network_isolation: bool = False,
    expected_manifest_digests: Optional[Mapping[str, str]] = None,
    read_counters: Optional[MemberReadCounters] = None,
    _override_rss_kib: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Unified V3 offline pure-CPU metadata audit entrypoint used identically by `live-offline`,
    `synthetic-gate0`, and Gate 0 V3 pre-member-access read-counter proofs (`Codex #1 s465.3 #2`).
    """
    t0_ns = time.perf_counter_ns()
    t_start_mono = time.monotonic()

    enforce_zero_gpu_environment()
    limits.validate()
    wall_clock_deadline = t_start_mono + float(limits.max_total_wall_s)

    if mode not in ("synthetic-gate0", "live-offline"):
        raise ValueError(f"ERR_INVALID_MODE:{mode!r}")
    if not isinstance(run_id, str) or _RUN_ID_RE.fullmatch(run_id) is None:
        raise ValueError(f"ERR_INVALID_RUN_ID:{run_id!r}")

    v3_mod, v3_meta = load_verified_dualtrack_registry_v3()

    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = sorted(os.getgroups())
    network_isolation = probe_network_isolation()
    eacces_probe = probe_vault_eacces(vault_probe_path)

    counters = read_counters if read_counters is not None else MemberReadCounters()

    # =========================================================================
    # STRICT ZERO-TOCTOU PRE-MEMBER-ACCESS SEQUENCE (Codex #1 s465.3 #2):
    #   Step 1: Validate --authorization-receipt + mandatory external frozen --approval-manifest
    #           (ZERO touching of the 3 run manifests, tool assets, or payload members!)
    #   Step 2: Enforce nobody + CUDA_VISIBLE_DEVICES="" + seccomp-bpf + vault EACCES
    #   Step 3: Read ONLY the 3 manifest files' raw bytes & verify ALL THREE SHA-256 digests
    #           BEFORE stating or reading ANY tool asset or whitelist payload member!
    #   Step 4: Parse strictly from those verified in-memory bytes (ZERO re-open!) and ONLY
    #           THEN verify pinned tool assets and load whitelist payload members!
    # =========================================================================
    auth_verification: Dict[str, Any]
    effective_expected_digests: Optional[Mapping[str, str]] = expected_manifest_digests

    if mode == "live-offline":
        if allow_synthetic_tool_stubs:
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS")
        if not require_exact_80:
            raise RuntimeError("ERR_LIVE_MODE_REQUIRES_EXACT_H80")
        if ledger_dir is None:
            raise RuntimeError("ERR_LIVE_MODE_MISSING_LEDGER_DIR")

        # STEP 1: Authorization receipt + mandatory external frozen approval manifest FIRST!
        auth_pretouch = validate_live_offline_authorization_receipt_v3(
            authorization_receipt_path,
            approval_manifest_path=approval_manifest_path,
            run_id=run_id,
            worker_path=Path(__file__).resolve(),
            controller_path=controller_path,
            spec_path=spec_path,
            gate0_test_path=gate0_test_path,
            registry_v3_sha256=v3_meta["sha256"],
            output_dir=output_path.resolve().parent,
            ledger_dir=ledger_dir,
            limits=limits,
        )

        # STEP 2: Isolation & identity BEFORE touching ANY of the 3 manifests or members!
        if (uid, euid, gid, egid) != (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID) or groups != []:
            raise RuntimeError(
                f"ERR_LIVE_MODE_REQUIRES_NOBODY:"
                f"uid={uid},euid={euid},gid={gid},egid={egid},groups={groups}"
            )
        if not network_isolation["network_isolation_verified"]:
            raise RuntimeError(
                f"ERR_LIVE_MODE_NETWORK_ISOLATION_NOT_VERIFIED:{network_isolation}"
            )
        if vault_probe_path.resolve() != VAULT_EACCES_PROBE_PATH.resolve():
            raise RuntimeError("ERR_LIVE_MODE_FORBIDS_CUSTOM_VAULT_PROBE_PATH")
        if not eacces_probe["eacces_confirmed"]:
            raise RuntimeError(
                f"ERR_LIVE_MODE_EACCES_NOT_CONFIRMED:{eacces_probe['reason']}"
            )

        # Live-offline ALWAYS locks expected_manifest_digests strictly from receipt!
        effective_expected_digests = dict(auth_pretouch["expected_manifest_digests"])
        auth_verification = dict(auth_pretouch)
    else:
        if require_network_isolation and not network_isolation["network_isolation_verified"]:
            raise RuntimeError(
                f"ERR_NETWORK_ISOLATION_NOT_VERIFIED:{network_isolation}"
            )
        auth_verification = {"required": False, "mode": mode}

    # STEP 3 & STEP 4: Verify ALL THREE manifests' raw bytes FIRST, parse strictly from verified
    # bytes, and ONLY THEN touch tool assets & whitelist payload members!
    manifest_bundle = verify_and_load_preauthorized_manifests(
        whitelist_manifest_path=whitelist_manifest_path,
        tools_manifest_path=tools_manifest_path,
        expected_h80_roster_path=expected_h80_roster_path,
        mode=mode,
        allow_synthetic_tool_stubs=allow_synthetic_tool_stubs,
        require_exact_80=require_exact_80,
        expected_manifest_digests=effective_expected_digests,
        read_counters=counters,
    )

    if mode == "live-offline":
        auth_verification["manifest_digests_verified_pre_member_access"] = True
        auth_verification["verified"] = True

    det_tools_audit = manifest_bundle["det_tools_audit"]
    op_tools_audit = manifest_bundle["op_tools_audit"]
    resolved_tool_paths = manifest_bundle["resolved_tool_paths"]
    expected_h80_roster = manifest_bundle["expected_h80_roster"]
    det_roster_meta = manifest_bundle["det_roster_meta"]
    op_roster_meta = manifest_bundle["op_roster_meta"]
    det_whitelist_audit = manifest_bundle["det_whitelist_audit"]
    op_whitelist_audit = manifest_bundle["op_whitelist_audit"]
    loaded_by_source_id = manifest_bundle["loaded_by_source_id"]

    # Step 5: Extract validated tables
    (
        h80_items,
        candidate_items,
        explicit_edges_raw,
        preexisting_tool_receipts,
        cfg_overrides,
        h80_source_id,
        cand_source_id,
    ) = _extract_bundle_tables(loaded_by_source_id)

    if mode == "synthetic-gate0":
        for item in h80_items:
            hid = str(item.get("h80_id", ""))
            if not hid.startswith("SYN_"):
                raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_H80_ID:{hid!r}")
        for rec in candidate_items:
            eid = str(rec.get("entry_id", ""))
            if not eid.startswith("SYN_"):
                raise ValueError(f"ERR_SYNTHETIC_MODE_REQUIRES_SYN_ENTRY_ID:{eid!r}")

    allow_syn_rfam = mode == "synthetic-gate0"

    # =========================================================================
    # STEP 6 (V3 CLOSURE #1 — PRE-TOOL GLOBAL IDENTITY & QUERY-KEY UNIQUENESS):
    #   Run BEFORE entering ANY screening tool (`cmscan`/`mmseqs`) or building
    #   the conflict graph (`Codex #1 s465.3 #1`, closing `Akeys.py`).
    # =========================================================================
    global_identity_audit = audit_global_identity_and_query_key_uniqueness(
        h80_items, candidate_items
    )
    identity_uniqueness_ok = bool(global_identity_audit["identity_uniqueness_verified"])
    global_colliding_cids = set(global_identity_audit["offending_canonical_chain_ids"])
    global_colliding_qks = set(global_identity_audit["offending_query_keys"])
    global_colliding_h80_ids = set(global_identity_audit["offending_h80_ids"])
    global_colliding_entry_ids = set(global_identity_audit["offending_entry_ids"])

    # Step 7: Build screening query tables (NEVER silently merging duplicate query_keys!)
    # and run local mmseqs2 & cmscan ONLY when global identity uniqueness passes!
    tool_receipts: List[Dict[str, Any]] = []
    mmseqs_clusters: Optional[Dict[str, str]]
    mmseqs_receipt: Optional[Dict[str, Any]]
    cmscan_hits: Optional[Dict[str, List[str]]]
    cmscan_receipt: Optional[Dict[str, Any]]

    if not identity_uniqueness_ok:
        mmseqs_clusters = None
        cmscan_hits = None
        mmseqs_receipt = {
            "receipt_id": "LOCAL_MMSEQS_global_protein_homology",
            "tool": "mmseqs",
            "tool_version": DEFAULT_MMSEQS_TOOL_VERSION,
            "db_version": DEFAULT_MMSEQS_DB_VERSION,
            "batch_label": "global_protein_homology",
            "status": "SKIPPED_PRE_TOOL_IDENTITY_COLLISION",
            "completed": False,
            "executed_subprocess": False,
            "returncode": -1,
            "timed_out": False,
            "wall_s": 0.0,
            "error_code": "ERR_IDENTITY_OR_QUERY_KEY_COLLISION",
            "query_count": 0,
            "screened_query_keys": [],
            "output_eof_verified": False,
            "output_sha256": None,
            "parsed_rows": 0,
            "parse_contradictions": [],
            "descendants_reaped_verified": True,
            "stderr_tail": "halted before mmseqs due to global identity/query_key uniqueness violation",
        }
        cmscan_receipt = {
            "receipt_id": "LOCAL_CMSCAN_global_rna_rfam14_9",
            "tool": "cmscan",
            "tool_version": DEFAULT_CMSCAN_TOOL_VERSION,
            "db_version": DEFAULT_RFAM_DB_VERSION,
            "batch_label": "global_rna_rfam14_9",
            "status": "SKIPPED_PRE_TOOL_IDENTITY_COLLISION",
            "completed": False,
            "executed_subprocess": False,
            "returncode": -1,
            "timed_out": False,
            "wall_s": 0.0,
            "error_code": "ERR_IDENTITY_OR_QUERY_KEY_COLLISION",
            "query_count": 0,
            "screened_query_keys": [],
            "output_eof_verified": False,
            "query_accounted": False,
            "output_sha256": None,
            "parsed_hit_rows": 0,
            "parse_contradictions": [],
            "descendants_reaped_verified": True,
            "stderr_tail": "halted before cmscan due to global identity/query_key uniqueness violation",
        }
        tool_receipts.extend([mmseqs_receipt, cmscan_receipt])
    else:
        all_protein_seqs: Dict[str, str] = {}
        all_rna_seqs: Dict[str, str] = {}
        seen_all_query_keys: set[str] = set()

        def _register_chain_sequences(records_list: Sequence[Mapping[str, Any]], id_field: str) -> None:
            for item in records_list:
                if item.get("duplicate_or_collision"):
                    continue
                for pc in item.get("protein_chains", []):
                    if not isinstance(pc, Mapping) or pc.get("duplicate_or_collision") or pc.get("unassignable"):
                        continue
                    qk = _extract_chain_query_key(pc)
                    norm_p = normalize_protein_sequence(pc.get("sequence"))
                    if qk and norm_p is not None:
                        # Belt-and-suspenders U6: NEVER silently merge even when sequence content matches!
                        if qk in seen_all_query_keys or qk in all_protein_seqs or qk in all_rna_seqs:
                            raise RuntimeError(
                                f"ERR_INTERNAL_DUPLICATE_QUERY_KEY_IN_SCREENING_TABLE:{id_field}:{qk}"
                            )
                        seen_all_query_keys.add(qk)
                        all_protein_seqs[qk] = norm_p
                for rc in item.get("rna_chains", []):
                    if not isinstance(rc, Mapping) or rc.get("duplicate_or_collision") or rc.get("unassignable"):
                        continue
                    qk = _extract_chain_query_key(rc)
                    norm_r = normalize_rna_sequence(rc.get("sequence"))
                    if qk and norm_r is not None and len(norm_r) >= limits.min_screenable_rna_nt:
                        if qk in seen_all_query_keys or qk in all_rna_seqs or qk in all_protein_seqs:
                            raise RuntimeError(
                                f"ERR_INTERNAL_DUPLICATE_QUERY_KEY_IN_SCREENING_TABLE:{id_field}:{qk}"
                            )
                        seen_all_query_keys.add(qk)
                        all_rna_seqs[qk] = norm_r

        _register_chain_sequences(h80_items, "h80_id")
        _register_chain_sequences(candidate_items, "entry_id")

        with tempfile.TemporaryDirectory(prefix="stage1b1_v3_tools_") as tmp_work_str:
            tmp_work_dir = Path(tmp_work_str)
            mmseqs_clusters, mmseqs_receipt = run_local_mmseqs_protein_clustering(
                all_protein_seqs,
                mmseqs_bin=resolved_tool_paths["mmseqs_bin"],
                limits=limits,
                work_dir=tmp_work_dir,
                batch_label="global_protein_homology",
                wall_clock_deadline=wall_clock_deadline,
            )
            tool_receipts.append(mmseqs_receipt)

            cmscan_hits, cmscan_receipt = run_local_cmscan_rfam(
                all_rna_seqs,
                cmscan_bin=resolved_tool_paths["cmscan_bin"],
                rfam_cm_path=resolved_tool_paths["rfam_cm_14_9"],
                limits=limits,
                work_dir=tmp_work_dir,
                batch_label="global_rna_rfam14_9",
                wall_clock_deadline=wall_clock_deadline,
                allow_synthetic_rfam_prefix=allow_syn_rfam,
            )
            tool_receipts.append(cmscan_receipt)

    # Check unified wall-clock deadline & exact integer RSS memory ceiling
    elapsed_total_s = round(time.monotonic() - t_start_mono, 4)
    total_wall_clock_exceeded = (
        time.monotonic() > wall_clock_deadline
        or any(r.get("error_code") == "TOTAL_WALL_CLOCK_EXCEEDED" for r in tool_receipts)
    )
    mem_accounting = measure_and_check_memory_accounting(
        limits.max_mem_mib, _override_rss_kib=_override_rss_kib
    )
    memory_ceiling_exceeded = bool(mem_accounting["memory_ceiling_exceeded"])

    resource_violation_codes: List[str] = []
    if total_wall_clock_exceeded:
        resource_violation_codes.append("TOTAL_WALL_CLOCK_EXCEEDED")
    if memory_ceiling_exceeded:
        resource_violation_codes.append("MEMORY_CEILING_EXCEEDED")

    # Step 8: Fixed-H80 reconciliation against external `expected_h80_roster`
    h80_local_cmscan_receipt = cmscan_receipt if identity_uniqueness_ok else None
    h80_local_mmseqs_receipt = mmseqs_receipt if identity_uniqueness_ok else None
    h80_reconciliation, h80_rfam_set, h80_prot_cluster_set = reconcile_h80_panel(
        h80_items,
        expected_h80_roster=expected_h80_roster,
        local_cmscan_hits=cmscan_hits if identity_uniqueness_ok else None,
        local_cmscan_receipt=h80_local_cmscan_receipt,
        local_mmseqs_clusters=mmseqs_clusters if identity_uniqueness_ok else None,
        local_mmseqs_receipt=h80_local_mmseqs_receipt,
        preexisting_tool_receipts=preexisting_tool_receipts,
        min_screenable_rna_nt=limits.min_screenable_rna_nt,
        require_exact_80=require_exact_80,
        allow_synthetic_rfam_prefix=allow_syn_rfam,
        default_source_id=h80_source_id,
        mode=mode,
        external_colliding_chain_ids=global_colliding_cids,
        external_colliding_query_keys=global_colliding_qks,
        external_colliding_h80_ids=global_colliding_h80_ids,
    )

    h80_rna_cov_enum = v3_mod.ReferenceSideCoverage(
        h80_reconciliation["h80_rna_rfam"]["effective_coverage"]
    )
    h80_prot_cov_enum = v3_mod.ReferenceSideCoverage(
        h80_reconciliation["h80_protein"]["effective_coverage"]
    )

    # Step 9: Candidate Required-Chain & Full 5-Channel Conflict-Graph Completeness Gate
    allowed_cfg_overrides = {
        "date_policy",
        "token_count_policy",
        "conflict_graph_edge_audit",
        "a_test_strict_rna_unseen_mode",
    }
    unknown_cfg = sorted(set(cfg_overrides.keys()) - allowed_cfg_overrides)
    if unknown_cfg:
        raise ValueError(f"ERR_DISALLOWED_REGISTRY_CONFIG_OVERRIDES:{unknown_cfg}")

    temp_v3_cfg = v3_mod.RegistryConfig.from_dict(
        {
            "token_cap": LOCKED_TOKEN_CAP,
            "global_reference_coverage": h80_rna_cov_enum.value,
            "h80_assessed_count": h80_reconciliation["h80_rna_rfam"]["assessed_count"],
            "h80_total_count": h80_reconciliation["h80_rna_rfam"]["total_count"],
        }
    )

    sorted_candidates = sorted(
        candidate_items, key=lambda r: str(r.get("entry_id", ""))
    )

    cand_colliding_chain_ids = sorted(
        c["canonical_chain_id"]
        for c in global_identity_audit["canonical_chain_id_collisions"]
        if "CANDIDATE" in c["domains"]
    )
    cand_colliding_query_keys = sorted(
        q["query_key"]
        for q in global_identity_audit["query_key_collisions"]
        if "CANDIDATE" in q["domains"]
    )
    cand_alias_mismatch_entries = sorted(
        {
            am["owner_id"]
            for am in global_identity_audit["alias_mismatches"]
            if am["domain"] == "CANDIDATE"
        }
    )

    cand_rna_chain_counts_before: Dict[str, int] = {s.value: 0 for s in RnaChainScreeningStatus}
    cand_rna_chain_counts_after: Dict[str, int] = {s.value: 0 for s in RnaChainScreeningStatus}
    cand_prot_chain_counts: Dict[str, int] = {s.value: 0 for s in ProteinChainScreeningStatus}
    cand_contradictions = len(cand_colliding_chain_ids) + len(cand_colliding_query_keys)
    cand_tool_failures = 0

    missing_candidate_protein_entries: List[str] = []
    unaudited_protein_entries: List[str] = []
    missing_candidate_rna_entries: List[str] = []
    unaudited_rna_entries: List[str] = []
    missing_bridge_audit_entries: List[Dict[str, Any]] = []
    has_missing_bridge_edge_channel = False
    has_unaudited_bridge_channel = False

    window_gaps: Dict[str, Dict[str, List[str]]] = {
        w: {
            "unscreened_short_rna_entry_ids": [],
            "unassignable_entry_ids": [],
            "missing_sequence_entry_ids": [],
            "missing_candidate_protein_entry_ids": [],
            "unaudited_protein_entry_ids": [],
            "missing_candidate_rna_entry_ids": [],
            "missing_bridge_audit_entry_ids": [],
            "identity_collision_entry_ids": [],
            "tool_failed_entry_ids": [],
            "contradiction_entry_ids": [],
            "unaudited_protected_entry_ids": [],
            "unaudited_card5_card6_entry_ids": [],
        }
        for w in ("PRE_CUTOFF", "B_TEST_WINDOW", "A_TEST_WINDOW", "OTHER")
    }

    v3_records: List[Any] = []
    seen_v3_entry_ids: set[str] = set()
    cand_local_mmseqs_receipt = mmseqs_receipt if identity_uniqueness_ok else None
    cand_local_cmscan_receipt = cmscan_receipt if identity_uniqueness_ok else None

    for rec in sorted_candidates:
        entry_id = _validate_nonempty_clean_str(rec.get("entry_id"), "candidate.entry_id")
        entry_src_id = rec.get("_whitelist_source_id") or cand_source_id
        release_date = rec.get("release_date")
        token_count = rec.get("token_count")
        win = _classify_date_window_for_gaps(release_date, v3_mod, temp_v3_cfg)
        gap_win = win if win in ("PRE_CUTOFF", "B_TEST_WINDOW", "A_TEST_WINDOW") else "OTHER"

        entry_has_identity_violation = entry_id in global_colliding_entry_ids
        if entry_has_identity_violation:
            window_gaps[gap_win]["identity_collision_entry_ids"].append(entry_id)

        raw_prot_chains = rec.get("protein_chains")
        raw_rna_chains = rec.get("rna_chains")
        if raw_prot_chains is None:
            raw_prot_chains = []
        if raw_rna_chains is None:
            raw_rna_chains = []
        if not isinstance(raw_prot_chains, list) or not isinstance(raw_rna_chains, list):
            raise ValueError(f"ERR_CANDIDATE_CHAINS_NOT_LIST:{entry_id}")

        # --- Protein chains audit ---
        prot_clusters_for_entry: set[str] = set()
        entry_missing_protein = False
        entry_unaudited_protein = entry_has_identity_violation

        if len(raw_prot_chains) == 0:
            entry_missing_protein = True
        else:
            for pc in raw_prot_chains:
                if not isinstance(pc, Mapping):
                    raise ValueError(f"ERR_CANDIDATE_PROTEIN_CHAIN_NOT_MAPPING:{entry_id}")
                pc_copy = dict(pc)
                cid = str(pc_copy.get("canonical_chain_id") or "").strip()
                qk = _extract_chain_query_key(pc_copy)
                if (cid and cid in global_colliding_cids) or (qk and qk in global_colliding_qks):
                    pc_copy["duplicate_or_collision"] = True
                ev = evaluate_protein_chain_record(
                    pc_copy,
                    local_mmseqs_clusters=mmseqs_clusters if identity_uniqueness_ok else None,
                    local_mmseqs_receipt=cand_local_mmseqs_receipt,
                    preexisting_tool_receipts=preexisting_tool_receipts,
                    default_source_id=entry_src_id,
                )
                cand_prot_chain_counts[ev["status"]] += 1
                st_p = ev["status"]
                if st_p == ProteinChainScreeningStatus.SCREENED_CLUSTERED.value:
                    if ev["protein_cluster_id"]:
                        prot_clusters_for_entry.add(ev["protein_cluster_id"])
                elif st_p == ProteinChainScreeningStatus.MISSING_SEQUENCE.value:
                    entry_missing_protein = True
                elif st_p == ProteinChainScreeningStatus.CONTRADICTION.value:
                    cand_contradictions += 1
                    entry_unaudited_protein = True
                elif st_p == ProteinChainScreeningStatus.TOOL_EXECUTION_FAILED.value:
                    cand_tool_failures += 1
                    entry_unaudited_protein = True
                else:
                    entry_unaudited_protein = True

        if entry_missing_protein:
            missing_candidate_protein_entries.append(entry_id)
            window_gaps[gap_win]["missing_candidate_protein_entry_ids"].append(entry_id)
        if entry_unaudited_protein:
            unaudited_protein_entries.append(entry_id)
            window_gaps[gap_win]["unaudited_protein_entry_ids"].append(entry_id)

        # --- RNA chains audit ---
        rna_fams_for_entry: set[str] = set()
        has_general_hit = False
        has_no_hit = False
        has_unassignable = entry_has_identity_violation
        has_short_rna = False
        entry_has_missing_seq = False
        entry_has_tool_fail = False
        entry_has_contradiction = False
        entry_missing_rna = False
        entry_unaudited_rna = entry_has_identity_violation

        if len(raw_rna_chains) == 0:
            entry_missing_rna = True
            has_unassignable = True
        else:
            for rc in raw_rna_chains:
                if not isinstance(rc, Mapping):
                    raise ValueError(f"ERR_CANDIDATE_RNA_CHAIN_NOT_MAPPING:{entry_id}")
                rc_copy = dict(rc)
                cid = str(rc_copy.get("canonical_chain_id") or "").strip()
                qk = _extract_chain_query_key(rc_copy)
                if (cid and cid in global_colliding_cids) or (qk and qk in global_colliding_qks):
                    rc_copy["duplicate_or_collision"] = True

                ev_before = evaluate_rna_chain_record(
                    rc_copy,
                    local_cmscan_hits=None,
                    local_cmscan_receipt=None,
                    preexisting_tool_receipts=preexisting_tool_receipts,
                    min_screenable_rna_nt=limits.min_screenable_rna_nt,
                    allow_synthetic_rfam_prefix=allow_syn_rfam,
                    default_source_id=entry_src_id,
                )
                ev_after = evaluate_rna_chain_record(
                    rc_copy,
                    local_cmscan_hits=cmscan_hits if identity_uniqueness_ok else None,
                    local_cmscan_receipt=cand_local_cmscan_receipt,
                    preexisting_tool_receipts=preexisting_tool_receipts,
                    min_screenable_rna_nt=limits.min_screenable_rna_nt,
                    allow_synthetic_rfam_prefix=allow_syn_rfam,
                    default_source_id=entry_src_id,
                )
                cand_rna_chain_counts_before[ev_before["status"]] += 1
                cand_rna_chain_counts_after[ev_after["status"]] += 1

                st_r = ev_after["status"]
                if st_r == RnaChainScreeningStatus.SCREENED_HIT.value:
                    has_general_hit = True
                    rna_fams_for_entry.update(ev_after["rfam_families"])
                elif st_r == RnaChainScreeningStatus.SCREENED_NO_HIT.value:
                    has_no_hit = True
                elif st_r == RnaChainScreeningStatus.UNSCREENED_SHORT_RNA.value:
                    has_short_rna = True
                elif st_r == RnaChainScreeningStatus.MISSING_SEQUENCE.value:
                    has_unassignable = True
                    entry_has_missing_seq = True
                    entry_missing_rna = True
                elif st_r == RnaChainScreeningStatus.TOOL_EXECUTION_FAILED.value:
                    has_unassignable = True
                    entry_has_tool_fail = True
                    entry_unaudited_rna = True
                    cand_tool_failures += 1
                elif st_r == RnaChainScreeningStatus.CONTRADICTION.value:
                    has_unassignable = True
                    entry_has_contradiction = True
                    entry_unaudited_rna = True
                    cand_contradictions += 1
                else:
                    has_unassignable = True
                    entry_unaudited_rna = True

        if entry_missing_rna:
            missing_candidate_rna_entries.append(entry_id)
            window_gaps[gap_win]["missing_candidate_rna_entry_ids"].append(entry_id)
        if entry_unaudited_rna:
            unaudited_rna_entries.append(entry_id)

        # --- All 5 Conflict-Bridge Provenance Channels Audit ---
        raw_bridge_audit = rec.get("bridge_channel_audit")
        bridge_issues: Dict[str, str] = {}
        group_fields_map = {
            "COMPLEX_BRIDGE": "complex_group_ids",
            "SOURCE_BRIDGE": "source_group_ids",
            "PROTECTED_BRIDGE": "protected_bridge_ids",
        }
        if not isinstance(raw_bridge_audit, Mapping):
            for ch in STRUCTURAL_BRIDGE_CHANNELS:
                bridge_issues[ch] = "UNAUDITED"
                has_unaudited_bridge_channel = True
        else:
            for ch in STRUCTURAL_BRIDGE_CHANNELS:
                ch_st = raw_bridge_audit.get(ch)
                grp_val = rec.get(group_fields_map[ch])
                if not isinstance(grp_val, list):
                    bridge_issues[ch] = "MISSING_EDGE"
                    has_missing_bridge_edge_channel = True
                elif ch_st not in ALLOWED_BRIDGE_AUDIT_STATUSES:
                    bridge_issues[ch] = "UNAUDITED"
                    has_unaudited_bridge_channel = True
                elif ch_st == "MISSING_EDGE":
                    bridge_issues[ch] = "MISSING_EDGE"
                    has_missing_bridge_edge_channel = True
                elif ch_st == "UNAUDITED":
                    bridge_issues[ch] = "UNAUDITED"
                    has_unaudited_bridge_channel = True

            for ch in ("PROTEIN_HOMOLOGY", "RNA_HOMOLOGY"):
                ch_st = raw_bridge_audit.get(ch)
                if ch_st == "MISSING_EDGE":
                    bridge_issues[ch] = "MISSING_EDGE"
                    has_missing_bridge_edge_channel = True
                elif ch_st == "UNAUDITED":
                    bridge_issues[ch] = "UNAUDITED"
                    has_unaudited_bridge_channel = True

        prot_audit_status = rec.get("protected_and_cross_track_audit", "UNKNOWN_UNPROVEN")
        prot_audit_obs = rec.get("protected_audit_observation", "UNAUDITED")
        if prot_audit_obs == "MISSING_EDGE":
            bridge_issues["PROTECTED_BRIDGE"] = "MISSING_EDGE"
            has_missing_bridge_edge_channel = True
        elif prot_audit_obs == "UNAUDITED":
            bridge_issues.setdefault("PROTECTED_BRIDGE", "UNAUDITED")
            has_unaudited_bridge_channel = True

        if bridge_issues:
            missing_bridge_audit_entries.append(
                {"entry_id": entry_id, "channel_gaps": dict(sorted(bridge_issues.items()))}
            )
            window_gaps[gap_win]["missing_bridge_audit_entry_ids"].append(entry_id)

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

        raw_entry_ref = rec.get("reference_side_coverage")
        if raw_entry_ref is not None:
            entry_ref_cov = v3_mod.worst_reference_coverage(
                h80_rna_cov_enum, v3_mod.ReferenceSideCoverage(raw_entry_ref)
            )
        else:
            entry_ref_cov = h80_rna_cov_enum

        # Guard frozen V3 against duplicate candidate entry_id crash while preserving fail-closed quarantine
        if entry_id in seen_v3_entry_ids:
            continue
        seen_v3_entry_ids.add(entry_id)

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
                "complex_group_ids": sorted(set(rec.get("complex_group_ids") or [])),
                "source_group_ids": sorted(set(rec.get("source_group_ids") or [])),
                "protected_bridge_ids": sorted(set(rec.get("protected_bridge_ids") or [])),
            }
        )
        v3_records.append(v3_rec)

    missing_candidate_protein_entries = sorted(set(missing_candidate_protein_entries))
    unaudited_protein_entries = sorted(set(unaudited_protein_entries))
    missing_candidate_rna_entries = sorted(set(missing_candidate_rna_entries))
    unaudited_rna_entries = sorted(set(unaudited_rna_entries))
    missing_bridge_audit_entries.sort(key=lambda item: item["entry_id"])
    for wdict in window_gaps.values():
        for k_g, lst in wdict.items():
            wdict[k_g] = sorted(set(lst))

    # Determine fail-closed conflict_graph_edge_audit propagation to frozen dualtrack_registry_v3!
    has_missing_chain_or_edge = (
        len(missing_candidate_protein_entries) > 0
        or len(missing_candidate_rna_entries) > 0
        or has_missing_bridge_edge_channel
    )
    has_unaudited_chain_or_edge = (
        (not identity_uniqueness_ok)
        or len(unaudited_protein_entries) > 0
        or len(unaudited_rna_entries) > 0
        or len(missing_bridge_audit_entries) > 0
        or len(cand_colliding_chain_ids) > 0
        or len(cand_colliding_query_keys) > 0
        or len(cand_alias_mismatch_entries) > 0
        or has_unaudited_bridge_channel
        or (not bool(mmseqs_receipt["completed"]))
        or (not bool(cmscan_receipt["completed"]))
    )
    if has_missing_chain_or_edge:
        derived_graph_edge_audit = v3_mod.AuditObservationStatus.MISSING_EDGE.value
    elif has_unaudited_chain_or_edge:
        derived_graph_edge_audit = v3_mod.AuditObservationStatus.UNAUDITED.value
    else:
        derived_graph_edge_audit = v3_mod.GraphEdgeAuditStatus.AUDITED_COMPLETE.value

    effective_graph_edge_audit = _merge_graph_edge_audit_status(
        derived_graph_edge_audit, cfg_overrides.get("conflict_graph_edge_audit")
    )
    graph_complete = (
        identity_uniqueness_ok
        and effective_graph_edge_audit == v3_mod.GraphEdgeAuditStatus.AUDITED_COMPLETE.value
    )

    candidate_graph_completeness_audit = {
        "required_bridge_channels": list(REQUIRED_BRIDGE_CHANNELS),
        "total_candidate_entries": len(sorted_candidates),
        "derived_conflict_graph_edge_audit": derived_graph_edge_audit,
        "conflict_graph_edge_audit": effective_graph_edge_audit,
        "graph_complete": graph_complete,
        "global_identity_uniqueness_verified": identity_uniqueness_ok,
        "global_identity_violation_count": int(global_identity_audit["violation_count"]),
        "global_identity_collision_kinds": list(global_identity_audit["collision_kinds"]),
        "global_identity_offending_entry_ids": list(global_identity_audit["offending_entry_ids"]),
        "global_identity_offending_canonical_chain_ids": list(
            global_identity_audit["offending_canonical_chain_ids"]
        ),
        "global_identity_offending_query_keys": list(global_identity_audit["offending_query_keys"]),
        "every_candidate_has_protein_and_rna_verified": (
            identity_uniqueness_ok
            and len(missing_candidate_protein_entries) == 0
            and len(unaudited_protein_entries) == 0
            and len(missing_candidate_rna_entries) == 0
            and len(unaudited_rna_entries) == 0
            and len(cand_colliding_chain_ids) == 0
            and len(cand_colliding_query_keys) == 0
            and len(cand_alias_mismatch_entries) == 0
        ),
        "missing_candidate_protein_count": len(missing_candidate_protein_entries),
        "missing_candidate_protein_entries": missing_candidate_protein_entries,
        "unaudited_protein_count": len(unaudited_protein_entries),
        "unaudited_protein_entries": unaudited_protein_entries,
        "missing_candidate_rna_count": len(missing_candidate_rna_entries),
        "missing_candidate_rna_entries": missing_candidate_rna_entries,
        "unaudited_rna_count": len(unaudited_rna_entries),
        "unaudited_rna_entries": unaudited_rna_entries,
        "missing_bridge_audit_count": len(missing_bridge_audit_entries),
        "missing_bridge_audit_entries": missing_bridge_audit_entries,
        "global_candidate_chain_collisions": cand_colliding_chain_ids,
        "global_candidate_query_key_collisions": cand_colliding_query_keys,
        "global_alias_mismatch_entries": cand_alias_mismatch_entries,
    }

    # Step 10: Build V3 RegistryConfig with fail-closed `conflict_graph_edge_audit` & invoke frozen V3!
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
    v3_cfg_dict["conflict_graph_edge_audit"] = effective_graph_edge_audit
    v3_config = v3_mod.RegistryConfig.from_dict(v3_cfg_dict)

    v3_edges = [v3_mod.ConflictEdge.from_dict(e) for e in explicit_edges_raw]

    v3_result = v3_mod.build_dualtrack_registry(
        records=v3_records,
        edges=v3_edges,
        config=v3_config,
    )
    v3_det = v3_result["deterministic_payload"]
    v3_det_sha = v3_result["deterministic_payload_sha256"]
    v3_summary = v3_det["summary"]
    v3_partitions = v3_summary["partitions"]

    # Step 11: Exact 5-partition conservation accounting tables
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

    # Step 12: Machine-readable Stage-1B-2 factual gap manifest
    stage1b2_gap_manifest = {
        "schema": GAP_MANIFEST_SCHEMA,
        "selection_policy": "FACTUAL_MISSINGNESS_ONLY_ZERO_OUTCOME_BACKSELECTION",
        "zero_outcome_based_selection_confirmed": True,
        "h80_rna_rfam_gaps": h80_reconciliation["h80_rna_rfam"]["gaps"],
        "h80_protein_gaps": h80_reconciliation["h80_protein"]["gaps"],
        "global_identity_uniqueness_gaps": {
            "offending_h80_ids": list(global_identity_audit["offending_h80_ids"]),
            "offending_entry_ids": list(global_identity_audit["offending_entry_ids"]),
            "offending_canonical_chain_ids": list(
                global_identity_audit["offending_canonical_chain_ids"]
            ),
            "offending_query_keys": list(global_identity_audit["offending_query_keys"]),
            "collision_kinds": list(global_identity_audit["collision_kinds"]),
            "alias_mismatches": list(global_identity_audit["alias_mismatches"]),
        },
        "candidate_graph_completeness_gaps": {
            "missing_candidate_protein_entries": missing_candidate_protein_entries,
            "unaudited_protein_entries": unaudited_protein_entries,
            "missing_candidate_rna_entries": missing_candidate_rna_entries,
            "unaudited_rna_entries": unaudited_rna_entries,
            "missing_bridge_audit_entries": missing_bridge_audit_entries,
            "global_candidate_chain_collisions": cand_colliding_chain_ids,
            "global_candidate_query_key_collisions": cand_colliding_query_keys,
            "global_alias_mismatch_entries": cand_alias_mismatch_entries,
        },
        "candidate_window_coverage_gaps": window_gaps,
    }

    # Step 13: Compute top-level factual audit verdict (strict priority!)
    total_contradictions = (
        h80_reconciliation["contradiction_count"] + cand_contradictions
    )
    total_tool_failures = (
        h80_reconciliation["tool_execution_failure_count"] + cand_tool_failures
    )
    if resource_violation_codes:
        audit_verdict = AuditVerdict.AUDIT_FAIL_RESOURCE_LIMIT.value
    elif not identity_uniqueness_ok:
        audit_verdict = AuditVerdict.AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION.value
    elif total_contradictions > 0:
        audit_verdict = AuditVerdict.AUDIT_FAIL_CONTRADICTION.value
    elif total_tool_failures > 0 or not all(r["completed"] for r in tool_receipts):
        audit_verdict = AuditVerdict.AUDIT_FAIL_TOOL_EXECUTION.value
    elif not graph_complete:
        audit_verdict = AuditVerdict.AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH.value
    else:
        audit_verdict = AuditVerdict.AUDIT_PASS_CLEAN.value

    track_b_adm = dict(v3_summary["track_b_pretest_admissibility"])
    track_b_adm["zero_transfer_to_track_a_verified"] = bool(
        v3_summary["invariants_verified"]["quarantined_b_never_transferred_to_a"]
    )
    if not graph_complete or not identity_uniqueness_ok:
        if track_b_adm.get("pretest_adapter_status") != "STOP_AT_ADAPTER":
            raise RuntimeError("ERR_V3_INCOMPLETE_GRAPH_DID_NOT_STOP_AT_ADAPTER")
        if comp_by_part["QUARANTINED"] != total_components:
            raise RuntimeError("ERR_V3_INCOMPLETE_GRAPH_DID_NOT_QUARANTINE_ALL_COMPONENTS")
        if (
            track_b_adm.get("b_dev_enrolled_components_count", 0) != 0
            or track_b_adm.get("b_test_enrolled_components_count", 0) != 0
        ):
            raise RuntimeError("ERR_V3_INCOMPLETE_GRAPH_HAD_NONZERO_TRACK_B_ENROLLMENT")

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
            "screening_halted_pre_tool_by_identity_collision": not identity_uniqueness_ok,
        },
    }

    deterministic_payload: Dict[str, Any] = {
        "schema": WORKER_REPORT_SCHEMA,
        "mode": mode,
        "audit_verdict": audit_verdict,
        "resource_limit_violation_codes": sorted(resource_violation_codes),
        "registry_v3_schema_version": v3_meta["schema_version"],
        "registry_v3_sha256": v3_meta["sha256"],
        "registry_v3_deterministic_payload_sha256": v3_det_sha,
        "expected_h80_roster_audit": det_roster_meta,
        "whitelist_audit": det_whitelist_audit,
        "pinned_tools_audit": det_tools_audit,
        "resource_limits": limits.to_dict(),
        "global_identity_uniqueness_audit": global_identity_audit,
        "h80_reconciliation": h80_reconciliation,
        "candidate_graph_completeness_audit": candidate_graph_completeness_audit,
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
        "pgid": os.getpgrp(),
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
        "expected_h80_roster_operational": op_roster_meta,
        "whitelist_operational": op_whitelist_audit,
        "pinned_tools_operational": op_tools_audit,
        "preauthorized_manifest_verification": {
            "manifest_digests_verified_pre_member_access": bool(
                manifest_bundle["manifest_digests_verified_pre_member_access"]
            ),
            "parsed_from_verified_raw_bytes_only": bool(
                manifest_bundle["parsed_from_verified_raw_bytes_only"]
            ),
            "verified_manifest_digests": dict(manifest_bundle["verified_manifest_digests"]),
            "member_read_counters": counters.to_dict(),
        },
        "network_isolation": network_isolation,
        "eacces_probe": eacces_probe,
        "authorization_receipt_verification": auth_verification,
        "resource_accounting": {
            "max_total_wall_s": limits.max_total_wall_s,
            "elapsed_total_s": elapsed_total_s,
            "total_wall_clock_exceeded": total_wall_clock_exceeded,
            **mem_accounting,
        },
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


def execute_stage1b1_metadata_audit(
    *,
    mode: str,
    whitelist_manifest_path: Path,
    tools_manifest_path: Path,
    expected_h80_roster_path: Path,
    output_path: Path,
    run_id: str,
    limits: ToolResourceLimits,
    require_exact_80: bool = True,
    allow_synthetic_tool_stubs: bool = False,
    authorization_receipt_path: Optional[Path] = None,
    approval_manifest_path: Optional[Path] = None,
    ledger_dir: Optional[Path] = None,
    vault_probe_path: Path = VAULT_EACCES_PROBE_PATH,
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
    gate0_test_path: Path = DEFAULT_GATE0_TEST_PATH,
    require_network_isolation: bool = False,
    expected_manifest_digests: Optional[Mapping[str, str]] = None,
    read_counters: Optional[MemberReadCounters] = None,
    _override_rss_kib: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Run complete offline pure-CPU Stage-1B-1 V3 metadata audit and write report envelope."""
    return execute_stage1b1_with_member_read_counters(
        mode=mode,
        whitelist_manifest_path=whitelist_manifest_path,
        tools_manifest_path=tools_manifest_path,
        expected_h80_roster_path=expected_h80_roster_path,
        output_path=output_path,
        run_id=run_id,
        limits=limits,
        require_exact_80=require_exact_80,
        allow_synthetic_tool_stubs=allow_synthetic_tool_stubs,
        authorization_receipt_path=authorization_receipt_path,
        approval_manifest_path=approval_manifest_path,
        ledger_dir=ledger_dir,
        vault_probe_path=vault_probe_path,
        controller_path=controller_path,
        spec_path=spec_path,
        gate0_test_path=gate0_test_path,
        require_network_isolation=require_network_isolation,
        expected_manifest_digests=expected_manifest_digests,
        read_counters=read_counters,
        _override_rss_kib=_override_rss_kib,
    )


# ============================================================================
# CLI Entrypoint
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1B-1 Offline Pure-CPU Metadata-Only Cross-Track Registry Audit Worker (V3)"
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
        "--expected-h80-roster",
        type=str,
        default=None,
        help="Path to external fixed expected_h80_roster JSON (mandatory).",
    )
    parser.add_argument(
        "--synthetic-bundle",
        type=str,
        default=None,
        help="Optional synthetic Gate 0 bundle descriptor JSON.",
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
        help="Cryptographic V3 authorization receipt JSON (mandatory in --mode live-offline).",
    )
    parser.add_argument(
        "--approval-manifest",
        type=str,
        default=None,
        help="Mandatory independent external frozen V3 approval manifest JSON (mandatory in --mode live-offline).",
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
    parser.add_argument(
        "--require-network-isolation",
        action="store_true",
        help="Require verified kernel seccomp-bpf network isolation (always enforced in live-offline).",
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
    roster_path: Optional[Path] = (
        Path(args.expected_h80_roster) if args.expected_h80_roster else None
    )
    allow_stubs = bool(args.allow_synthetic_tool_stubs)
    require_exact_80 = not bool(args.allow_non_80_h80_panel)

    if args.synthetic_bundle:
        if args.mode != "synthetic-gate0":
            raise RuntimeError("ERR_SYNTHETIC_BUNDLE_FORBIDDEN_IN_LIVE_MODE")
        bundle_p = Path(args.synthetic_bundle)
        _check_regular_non_symlink(bundle_p, "SYNTHETIC_BUNDLE")
        bundle = load_json_strict(bundle_p)
        if not isinstance(bundle, Mapping):
            raise ValueError("ERR_SYNTHETIC_BUNDLE_NOT_MAPPING")
        whitelist_path = Path(bundle["whitelist_manifest"])
        tools_path = Path(bundle["tools_manifest"])
        roster_path = Path(bundle["expected_h80_roster"])
        allow_stubs = bool(bundle.get("allow_synthetic_tool_stubs", True))
        require_exact_80 = bool(bundle.get("require_exact_80", True))

    if whitelist_path is None:
        raise RuntimeError("ERR_MISSING_WHITELIST_MANIFEST_ARG")
    if tools_path is None:
        raise RuntimeError("ERR_MISSING_TOOLS_MANIFEST_ARG")
    if roster_path is None:
        raise RuntimeError("ERR_MISSING_EXPECTED_H80_ROSTER_ARG")

    limits = ToolResourceLimits(
        max_cmscan_wall_s=args.max_cmscan_wall_s,
        max_mmseqs_wall_s=args.max_mmseqs_wall_s,
        max_total_wall_s=args.max_total_wall_s,
        threads=args.threads,
        max_mem_mib=args.max_mem_mib,
    )

    report = execute_stage1b1_with_member_read_counters(
        mode=args.mode,
        whitelist_manifest_path=whitelist_path,
        tools_manifest_path=tools_path,
        expected_h80_roster_path=roster_path,
        output_path=Path(args.output),
        run_id=args.run_id,
        limits=limits,
        require_exact_80=require_exact_80,
        allow_synthetic_tool_stubs=allow_stubs,
        authorization_receipt_path=(
            Path(args.authorization_receipt) if args.authorization_receipt else None
        ),
        approval_manifest_path=(
            Path(args.approval_manifest) if args.approval_manifest else None
        ),
        ledger_dir=Path(args.ledger_dir) if args.ledger_dir else None,
        vault_probe_path=Path(args.vault_probe_path),
        require_network_isolation=bool(args.require_network_isolation),
    )

    verdict = report["deterministic_payload"]["audit_verdict"]
    sys.stdout.write(report["deterministic_payload_sha256"] + "\n")
    if verdict != AuditVerdict.AUDIT_PASS_CLEAN.value:
        sys.stderr.write(f"ERR_STAGE1B1_AUDIT_VERDICT:{verdict}\n")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
