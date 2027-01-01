#!/usr/bin/env python3
"""
Phase 7 Stage-1A Non-Test Synthetic 1x H800 60 GiB VRAM & Wall-Clock Sentinel Worker (V5).

Strict compliance with `PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5.md` (closing Codex #1 §467.2
`Dcap.py` while preserving all V4 safety invariants):
- 100% deterministic synthetic RNP sequences (`SYN_512_STD`, `SYN_700_LO`, `SYN_701_HI`,
  `SYN_896_ATOMHEAVY`, `SYN_1024_DEEPMSA`) ONLY.
- ZERO access to `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`,
  `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files.
- ZERO imports from `ash_proj`, `phase3_rnp_wetlab`, `phase1b_ranking`, any
  `_v1`/`_v2`/`_v3`/`_v4` module, or any network library (`socket`, `urllib`, `requests`,
  `http`, `httpx`, `aiohttp`).
- ZERO `ast.Assert` statements (identical behavior under `-I -B` and `-O -I -B`).
- ZERO process-signaling operations (strictly read-only on all external GPU processes).
- Exact integer-byte VRAM accounting (`MAX_INCREMENTAL_BYTES = 60 GiB`,
  `MIN_FREE_BYTES = 8 GiB`, `DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES = 2 GiB`,
  `DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES = 1 GiB`,
  `DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES = 0`).
- Exact pre-load whole-GPU reconciliation & synchronized stricter cap BEFORE allocator limit
  & model load (`§467.2` / `Dcap.py`): `set_memory_fraction_fn` is deferred strictly AFTER
  `monitor.wait_for_initial_sample(...)`. Before calling `set_memory_fraction_fn` or
  `load_model_fn()`, verifies: (1) initial sample health/timeout/violation gate,
  (2) external coexistence unchanged, (3) exact whole-GPU reconciliation against
  `pre_load_baseline` (`init_gpu_used_delta_bytes == 0`, `init_gpu_free_delta_bytes >= 0`,
  `init_unattributed_delta_bytes == 0`; any unattributed whole-GPU change immediately stops
  with `UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD`, `0` allocator calls, `0` loads,
  `0` cells, `rc = 2`), and (4) strictly non-increasing synchronized caps
  (`synchronized_effective_cap_bytes <= baseline_effective_cap_bytes`) applied ONCE to
  `set_memory_fraction_fn`, synchronized to `monitor.tighten_effective_cap(...)`, and
  enforced across `post_load`, ALL 5 cells x 6 stage checkpoints, and `job_high_water_ledger`.
- Lifecycle-synchronized 3-phase background monitor (`§465.2 #2`): `PRE_LOAD` ->
  `ACTIVE_ALLOCATION` (enforcing `require_self_attribution = True` on EVERY background
  sample; absent or non-positive `self_smi_bytes` fails immediately with `rc = 2`) ->
  `POST_CLEANUP` (entered ONLY after clean unload + final cleanup with PyTorch
  `allocated == 0 and reserved == 0`). Retains `discrete_polling_samples_not_continuous_peak = True`.
- Mandatory independent frozen 4-file approval manifest (`§465.2 #3`): `--mode gpu-live`
  REQUIRES `--approval-manifest <path>` (distinct regular non-symlink file, schema
  `phase7_stage1a_h800_sentinel_approval_manifest_v5`) verified against
  `receipt["approval_manifest_sha256"]` and cross-verified field-by-field against ALL
  bound receipt fields with ZERO `independent_manifest_file_verified = False` fallback path.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import dataclasses
import errno
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Deterministic FP32 and offline defaults set BEFORE importing torch or Protenix.
# Never unset or override proxy variables (preserves environment proxy contract).
PROTENIX_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix")
PROTENIX_CCD_ROOT = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase3_rnp_wetlab/protenix_ccd_root"
)
PROTENIX_PY = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/"
    "miniconda/envs/protenix/bin/python"
)
os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PROTENIX_ROOT_DIR", str(PROTENIX_CCD_ROOT))

logging.getLogger().setLevel(logging.ERROR)


def _import_torch() -> Any:
    """Lazy-import PyTorch so pure-stdlib guards/locks/receipt-checks fail closed instantly."""
    import torch  # noqa: PLC0415

    return torch


def _import_numpy() -> Any:
    """Lazy-import NumPy only when needed in runtime version verification."""
    import numpy  # noqa: PLC0415

    return numpy


# ============================================================================
# Locked Constants, Exact Integer-Byte Limits, & Asset Digests
# ============================================================================

PROTENIX_CKPT_PATH = PROTENIX_DIR / "checkpoint" / "protenix-v2.pt"
EXPECTED_PROTENIX_V2_SHA256 = (
    "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
)
COMPONENTS_CIF_PATH = PROTENIX_CCD_ROOT / "common" / "components.cif"
EXPECTED_COMPONENTS_CIF_SHA256 = (
    "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0"
)
VAULT_EACCES_PROBE_PATH = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/"
    "phase7_card8_sparse_loc_scattering/gate0b_official_private_vault_v7"
)
DEFAULT_GPU_LOCK_PATH = Path("/tmp/phase7_dualtrack_h800_gpu_exclusive.lock")
DEFAULT_CONTROLLER_PATH = THIS_DIR / "run_phase7_h800_sentinel_controller_v5.py"
DEFAULT_SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V5.md"
DEFAULT_GATE0_TEST_PATH = THIS_DIR / "test_phase7_h800_sentinel_gate0_v5.py"

NOBODY_UID = 65534
NOBODY_GID = 65534

MIB_BYTES = 1024 ** 2  # 1,048,576
GIB_BYTES = 1024 ** 3  # 1,073,741,824
MAX_INCREMENTAL_BYTES = 60 * GIB_BYTES  # 64,424,509,440
MIN_FREE_BYTES = 8 * GIB_BYTES  # 8,589,934,592
DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES = 2 * GIB_BYTES  # 2,147,483,648
MIN_REQUIRED_MODEL_HEADROOM_BYTES = 12 * GIB_BYTES  # 12,884,901,888
DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES = 1 * GIB_BYTES  # 1,073,741,824 (bounded CUDA driver context floor)
DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES = 0  # Strict zero-change external coexistence!
DEFAULT_MONITOR_INTERVAL_S = 2.0
DEFAULT_INITIAL_MONITOR_TIMEOUT_S = 5.0
DEFAULT_MONITOR_STOP_JOIN_TIMEOUT_S = 5.0

MONITOR_PHASE_PRE_LOAD = "PRE_LOAD"
MONITOR_PHASE_ACTIVE_ALLOCATION = "ACTIVE_ALLOCATION"
MONITOR_PHASE_POST_CLEANUP = "POST_CLEANUP"
VALID_MONITOR_PHASES = (
    MONITOR_PHASE_PRE_LOAD,
    MONITOR_PHASE_ACTIVE_ALLOCATION,
    MONITOR_PHASE_POST_CLEANUP,
)

CHUNK_SIZE_TOKEN_THRESHOLD = 700
CHUNK_SIZE_ABOVE_THRESHOLD = 128

POOL_N_CYCLE = 10
POOL_DIFF_BATCHES = 2
POOL_DIFF_N_SAMPLE_PER_BATCH = 5
POOL_DIFF_N_STEP = 200
POOL_TOTAL_DECOYS = POOL_DIFF_BATCHES * POOL_DIFF_N_SAMPLE_PER_BATCH
FEATURE_SEED = 42
CELL_BASE_SEED = 20270101

EXIT_OK = 0
EXIT_RESOURCE_COEXISTENCE_ADMISSION = 2
EXIT_NUMERIC_OR_INTEGRITY = 3

WORKER_OUTPUT_SCHEMA = "phase7_stage1a_h800_synthetic_sentinel_report_v5"
AUTH_RECEIPT_SCHEMA = "phase7_stage1a_h800_sentinel_gpu_authorization_v5"
AUTH_STATUS_REQUIRED = "AUTHORIZED_GPU_LIVE_SENTINEL_V5_ONLY"
APPROVAL_MANIFEST_SCHEMA = "phase7_stage1a_h800_sentinel_approval_manifest_v5"

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
RNA_ALPHABET = "ACGU"
VALID_A3M_CHARS = frozenset(AA_ALPHABET + "-")

STATUS_PASS_WITHIN_CAP_BYTES = "PASS_WITHIN_CAP_BYTES"
STATUS_FAILED_RESOURCE_OR_COEXISTENCE = "FAILED_RESOURCE_OR_COEXISTENCE"
STATUS_FAILED_NUMERIC_OR_INTEGRITY = "FAILED_NUMERIC_OR_INTEGRITY"
STATUS_NOT_RUN = "NOT_RUN"
STATUS_CPU_DRYRUN_ONLY = "CPU_DRYRUN_FEATURIZED_ONLY"

REQUIRED_STAGE_CHECKPOINTS = (
    "trunk_c10",
    "diffusion_cache",
    "diff_batch1",
    "diff_batch2",
    "confidence_head",
)
REQUIRED_ALL_CELL_CHECKPOINTS = REQUIRED_STAGE_CHECKPOINTS + ("post_cell_cleanup",)

RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
GIT_COMMIT_40HEX_RE = re.compile(r"^[0-9a-f]{40}$")
GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
BARE_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

# Linux socket family constants (used exclusively with ctypes libc.socket probe, zero socket import)
_AF_UNIX = 1
_AF_INET = 2
_AF_INET6 = 10
_AF_PACKET = 17
_AF_VSOCK = 40
_SOCK_STREAM = 1
_SOCK_RAW = 3

KEPT_INPUT_FEATURE_KEYS = frozenset(
    {
        "token_index",
        "residue_index",
        "asym_id",
        "entity_id",
        "sym_id",
        "restype",
        "token_bonds",
        "ref_pos",
        "ref_mask",
        "ref_element",
        "ref_charge",
        "ref_atom_name_chars",
        "ref_space_uid",
        "has_frame",
        "frame_atom_index",
        "atom_to_token_idx",
        "atom_to_tokatom_idx",
        "is_protein",
        "is_ligand",
        "is_dna",
        "is_rna",
        "mol_id",
        "pae_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "distogram_rep_atom_mask",
        "msa",
        "deletion_value",
        "has_deletion",
        "profile",
        "deletion_mean",
        "template_aatype",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_pseudo_beta_mask",
        "template_unit_vector",
    }
)


# ============================================================================
# Explicit Failure Exceptions (Zero ast.Assert)
# ============================================================================


class GpuLockBusyError(RuntimeError):
    """Raised immediately when the fixed H800 exclusive lockfile is already held."""


class TelemetryUnavailableError(RuntimeError):
    """Raised when nvidia-smi / GPU telemetry is missing, failing, or unparseable."""


class NumericOrIntegrityError(RuntimeError):
    """Raised on non-finite tensors, config/feature mismatch, or integrity failure."""


class SimulatedCudaOomError(RuntimeError):
    """Pure-CPU sentinel exception class representing CUDA OOM in anonymous Gate 0 replay."""


class SentinelStopError(RuntimeError):
    """Immediate stop-on-first-anomaly signal inside execute_gpu_sentinel_loop."""

    def __init__(
        self,
        reason: str,
        *,
        category: str,
        stage: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(f"{reason} at stage={stage}")
        self.reason = str(reason)
        self.category = str(category)
        self.stage = str(stage)
        self.detail = {} if detail is None else dict(detail)


@dataclasses.dataclass(frozen=True)
class SyntheticCellSpec:
    """Immutable specification of one synthetic stress cell in the 5-cell H800 sentinel matrix."""

    cell_id: str
    n_tokens: int
    n_protein_aa: int
    n_rna_nt: int
    msa_a3m_rows: int
    expected_chunk_size: Optional[int]
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "n_tokens": self.n_tokens,
            "n_protein_aa": self.n_protein_aa,
            "n_rna_nt": self.n_rna_nt,
            "msa_a3m_rows": self.msa_a3m_rows,
            "expected_chunk_size": self.expected_chunk_size,
            "description": self.description,
        }


SYNTHETIC_STRESS_MATRIX: Tuple[SyntheticCellSpec, ...] = (
    SyntheticCellSpec(
        cell_id="SYN_512_STD",
        n_tokens=512,
        n_protein_aa=384,
        n_rna_nt=128,
        msa_a3m_rows=16,
        expected_chunk_size=None,
        description="Mid-size RNP baseline below 700-token chunking threshold (chunk_size=None).",
    ),
    SyntheticCellSpec(
        cell_id="SYN_700_LO",
        n_tokens=700,
        n_protein_aa=520,
        n_rna_nt=180,
        msa_a3m_rows=16,
        expected_chunk_size=None,
        description="Lower side of 700/701 chunking boundary (max unchunked token count, chunk_size=None).",
    ),
    SyntheticCellSpec(
        cell_id="SYN_701_HI",
        n_tokens=701,
        n_protein_aa=521,
        n_rna_nt=180,
        msa_a3m_rows=16,
        expected_chunk_size=128,
        description="Upper side of 700/701 chunking boundary (chunk_size=128 engages).",
    ),
    SyntheticCellSpec(
        cell_id="SYN_896_ATOMHEAVY",
        n_tokens=896,
        n_protein_aa=448,
        n_rna_nt=448,
        msa_a3m_rows=16,
        expected_chunk_size=128,
        description="High heavy-atom density RNA-rich RNP (>13k heavy atoms, chunk_size=128).",
    ),
    SyntheticCellSpec(
        cell_id="SYN_1024_DEEPMSA",
        n_tokens=1024,
        n_protein_aa=768,
        n_rna_nt=256,
        msa_a3m_rows=512,
        expected_chunk_size=128,
        description="Cap-boundary 1024-token RNP with deep 512-row synthetic protein MSA (chunk_size=128).",
    ),
)

SYNTHETIC_CELL_IDS: Tuple[str, ...] = tuple(c.cell_id for c in SYNTHETIC_STRESS_MATRIX)


# ============================================================================
# Canonical JSON, Hashing, & Strict Type Helpers
# ============================================================================


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic UTF-8 canonical JSON bytes (forbidding NaN/Inf)."""
    return (
        json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON bytes."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_bytes(raw: bytes) -> str:
    """Return SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(tensor: Any) -> str:
    """Return SHA-256 hex digest of a contiguous CPU tensor's raw bytes."""
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def is_sha256_hex(val: Any) -> bool:
    """Return True iff val is a lowercase 64-char SHA-256 hex string."""
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val)
    )


def is_git_commit_40hex(val: Any) -> bool:
    """Return True iff val is a lowercase 40-char git SHA-1 commit hex string."""
    return isinstance(val, str) and bool(GIT_COMMIT_40HEX_RE.match(val))


def is_clean_run_id(val: Any) -> bool:
    """Return True iff val is a clean slug [A-Za-z0-9._-]+ (not '.' or '..')."""
    return (
        isinstance(val, str)
        and bool(RUN_ID_RE.match(val))
        and val not in (".", "..")
        and ".." not in val
    )


def require_nonneg_int(val: Any, name: str) -> int:
    """Strictly require a non-negative Python int (rejecting bool, float, and None)."""
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"ERR_INVALID_NONNEG_INT:{name}={val!r}")
    return val


def require_int(val: Any, name: str) -> int:
    """Strictly require a Python int (allowing signed deltas; rejecting bool, float, and None)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"ERR_INVALID_INT:{name}={val!r}")
    return val


def format_bytes_display(n_bytes: Optional[int]) -> Optional[Dict[str, str]]:
    """Format exact integer bytes as human-readable MiB and GiB display strings."""
    if n_bytes is None:
        return None
    b = require_nonneg_int(n_bytes, "n_bytes")
    return {
        "mib": f"{b / float(MIB_BYTES):.3f} MiB",
        "gib": f"{b / float(GIB_BYTES):.6f} GiB",
    }


def load_json_strict(path: Path) -> Any:
    """Load UTF-8 JSON rejecting duplicate keys and non-finite numeric constants."""
    raw = Path(path).read_bytes()

    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"ERR_JSON_DUPLICATE_KEY:{k}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"ERR_JSON_NONFINITE_CONSTANT:{tok}")

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_dup,
        parse_constant=_reject_const,
    )


def write_excl_json(path: Path, obj: Dict[str, Any], *, allow_overwrite: bool = False) -> str:
    """Write formatted JSON atomically (O_CREAT|O_EXCL by default to enforce single-shot output)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if allow_overwrite else os.O_EXCL)
    try:
        fd = os.open(str(target), flags, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(f"ERR_OUTPUT_ALREADY_EXISTS:{target}") from exc
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha256_bytes(raw)


def compute_chunk_size(n_tokens: int) -> Optional[int]:
    """Return locked Protenix inference chunk size: 128 if n_tokens > 700 else None."""
    if isinstance(n_tokens, bool) or not isinstance(n_tokens, int) or n_tokens <= 0:
        raise ValueError(f"ERR_INVALID_N_TOKENS:{n_tokens!r}")
    return CHUNK_SIZE_ABOVE_THRESHOLD if n_tokens > CHUNK_SIZE_TOKEN_THRESHOLD else None


def query_installed_runtime_versions_stdlib() -> Dict[str, str]:
    """
    Query installed `torch` and `numpy` distribution versions via pure-stdlib
    `importlib.metadata` WITHOUT importing `torch` or `numpy`.
    """
    try:
        torch_ver = str(importlib.metadata.version("torch")).strip()
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("ERR_TORCH_DISTRIBUTION_NOT_FOUND") from exc
    try:
        numpy_ver = str(importlib.metadata.version("numpy")).strip()
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("ERR_NUMPY_DISTRIBUTION_NOT_FOUND") from exc
    if not torch_ver or not numpy_ver:
        raise RuntimeError("ERR_EMPTY_RUNTIME_DISTRIBUTION_VERSION")
    return {"torch_version": torch_ver, "numpy_version": numpy_ver}


# ============================================================================
# Deterministic Synthetic RNP Sequence & A3M Generators (Zero Real PDB Data)
# ============================================================================


def _sha256_counter_stream(domain_tag: str, n_bytes: int) -> bytes:
    """Generate deterministic pseudo-random bytes via SHA-256 counter mode."""
    if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes < 0:
        raise ValueError(f"ERR_NEGATIVE_BYTE_COUNT:{n_bytes}")
    chunks: List[bytes] = []
    produced = 0
    counter = 0
    prefix = domain_tag.encode("utf-8")
    while produced < n_bytes:
        digest = hashlib.sha256(prefix + b"|" + str(counter).encode("ascii")).digest()
        chunks.append(digest)
        produced += len(digest)
        counter += 1
    return b"".join(chunks)[:n_bytes]


def generate_synthetic_protein_seq(cell_id: str, length: int) -> str:
    """Generate a 100% deterministic synthetic protein sequence over the 20 standard AAs."""
    if not cell_id.startswith("SYN_"):
        raise ValueError(f"ERR_CELL_ID_MUST_START_WITH_SYN:{cell_id!r}")
    if isinstance(length, bool) or not isinstance(length, int) or length < 16:
        raise ValueError(f"ERR_INVALID_PROTEIN_LENGTH:{length!r}")
    raw = _sha256_counter_stream(
        f"PHASE7_STAGE1A_SENTINEL_V1|PROT|{cell_id}|{length}", length
    )
    return "".join(AA_ALPHABET[b % 20] for b in raw)


def generate_synthetic_rna_seq(cell_id: str, length: int) -> str:
    """Generate a 100% deterministic synthetic RNA sequence over standard ACGU."""
    if not cell_id.startswith("SYN_"):
        raise ValueError(f"ERR_CELL_ID_MUST_START_WITH_SYN:{cell_id!r}")
    if isinstance(length, bool) or not isinstance(length, int) or length < 8:
        raise ValueError(f"ERR_INVALID_RNA_LENGTH:{length!r}")
    raw = _sha256_counter_stream(
        f"PHASE7_STAGE1A_SENTINEL_V1|RNA|{cell_id}|{length}", length
    )
    return "".join(RNA_ALPHABET[b % 4] for b in raw)


def generate_synthetic_protein_a3m(cell_id: str, prot_seq: str, n_rows: int) -> str:
    """
    Generate a 100% deterministic aligned synthetic protein A3M with exact `n_rows` unique rows.
    """
    if not cell_id.startswith("SYN_"):
        raise ValueError(f"ERR_CELL_ID_MUST_START_WITH_SYN:{cell_id!r}")
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 1 or n_rows > 6859:
        raise ValueError(f"ERR_INVALID_A3M_ROW_COUNT:{n_rows!r}")
    seq_len = len(prot_seq)
    if seq_len < 16 or any(ch not in AA_ALPHABET for ch in prot_seq):
        raise ValueError(f"ERR_INVALID_SYNTHETIC_PROT_SEQ:len={seq_len}")

    aa_to_idx = {ch: i for i, ch in enumerate(AA_ALPHABET)}
    base_indices = [aa_to_idx[ch] for ch in prot_seq]

    lines: List[str] = [f">query_{cell_id}", prot_seq]
    seen_rows = {prot_seq}

    for k in range(1, n_rows):
        row_chars = list(prot_seq)
        code = k - 1
        d0 = (code % 19) + 1
        d1 = (code // 19) % 19
        d2 = (code // 361) % 19
        row_chars[0] = AA_ALPHABET[(base_indices[0] + d0) % 20]
        row_chars[1] = AA_ALPHABET[(base_indices[1] + d1 + 1) % 20]
        row_chars[2] = AA_ALPHABET[(base_indices[2] + d2 + 1) % 20]

        tail_len = seq_len - 10
        stream = _sha256_counter_stream(
            f"PHASE7_STAGE1A_SENTINEL_V1|MSA|{cell_id}|{k}", tail_len * 2
        )
        for offset in range(tail_len):
            pos = 10 + offset
            gate = stream[2 * offset]
            alt = stream[2 * offset + 1]
            if gate < 8:
                row_chars[pos] = "-"
            elif gate < 34:
                shift = (alt % 19) + 1
                row_chars[pos] = AA_ALPHABET[(base_indices[pos] + shift) % 20]

        row_seq = "".join(row_chars)
        if len(row_seq) != seq_len:
            raise NumericOrIntegrityError(f"ERR_A3M_ROW_LENGTH_MISMATCH:{cell_id}:{k}")
        if row_seq in seen_rows:
            raise NumericOrIntegrityError(f"ERR_A3M_DUPLICATE_ROW:{cell_id}:{k}")
        if all(ch == "-" for ch in row_seq):
            raise NumericOrIntegrityError(f"ERR_A3M_ALL_GAP_ROW:{cell_id}:{k}")
        if any(ch not in VALID_A3M_CHARS for ch in row_seq):
            raise NumericOrIntegrityError(f"ERR_A3M_INVALID_CHAR:{cell_id}:{k}")
        seen_rows.add(row_seq)
        lines.append(f">syn_{cell_id}_{k:04d}")
        lines.append(row_seq)

    if len(seen_rows) != n_rows:
        raise NumericOrIntegrityError(
            f"ERR_A3M_UNIQUE_ROW_COUNT_MISMATCH:{cell_id}:got={len(seen_rows)},expected={n_rows}"
        )
    return "\n".join(lines) + "\n"


def validate_synthetic_stress_matrix(
    matrix: Sequence[SyntheticCellSpec] = SYNTHETIC_STRESS_MATRIX,
) -> None:
    """Validate all invariants of the locked 5-cell synthetic stress matrix."""
    if len(matrix) != 5:
        raise NumericOrIntegrityError(f"ERR_MATRIX_SIZE_NOT_5:{len(matrix)}")
    seen_ids: set[str] = set()
    for cell in matrix:
        if cell.cell_id in seen_ids:
            raise NumericOrIntegrityError(f"ERR_DUPLICATE_CELL_ID:{cell.cell_id}")
        seen_ids.add(cell.cell_id)
        if not cell.cell_id.startswith("SYN_"):
            raise NumericOrIntegrityError(f"ERR_NON_SYNTHETIC_CELL_ID:{cell.cell_id}")
        if cell.n_protein_aa + cell.n_rna_nt != cell.n_tokens:
            raise NumericOrIntegrityError(
                f"ERR_TOKEN_SUM_MISMATCH:{cell.cell_id}:"
                f"{cell.n_protein_aa}+{cell.n_rna_nt}!={cell.n_tokens}"
            )
        if compute_chunk_size(cell.n_tokens) != cell.expected_chunk_size:
            raise NumericOrIntegrityError(
                f"ERR_CHUNK_SIZE_MISMATCH:{cell.cell_id}:"
                f"expected={cell.expected_chunk_size},computed={compute_chunk_size(cell.n_tokens)}"
            )


# ============================================================================
# Fixed Exclusive GPU Lock (`fcntl.flock(LOCK_EX | LOCK_NB)`, ZERO chown/chmod!)
# ============================================================================


class ExclusiveGpuLock:
    """
    Non-blocking exclusive advisory flock acquired BEFORE any CUDA init/telemetry/model load.

    Hard V3 safety guarantees:
    - Rejects symlinks (`O_NOFOLLOW`) and non-regular files (`fstat` check).
    - NEVER calls `chown`, `fchown`, `chmod`, or `fchmod` on any existing lockfile or directory.
    - Creates lockfile via `O_CREAT | O_EXCL | O_NOFOLLOW` ONLY if it does not yet exist inside
      an existing writable directory.
    """

    def __init__(self, lock_path: Path = DEFAULT_GPU_LOCK_PATH) -> None:
        self.lock_path = Path(lock_path)
        self._fd: Optional[int] = None

    def acquire(self) -> Dict[str, Any]:
        parent = self.lock_path.parent
        if not parent.is_dir():
            raise RuntimeError(f"ERR_GPU_LOCK_PARENT_NOT_DIR:{parent}")

        try:
            lst = os.lstat(str(self.lock_path))
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                raise RuntimeError(f"ERR_GPU_LOCK_NOT_REGULAR_FILE:{self.lock_path}")
        except FileNotFoundError:
            pass

        created_new = False
        try:
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_NOFOLLOW)
        except FileNotFoundError:
            try:
                fd = os.open(
                    str(self.lock_path),
                    os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o644,
                )
                created_new = True
            except FileExistsError:
                fd = os.open(str(self.lock_path), os.O_RDWR | os.O_NOFOLLOW)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RuntimeError(
                    f"ERR_GPU_LOCK_SYMLINK_FORBIDDEN:{self.lock_path}"
                ) from exc
            if exc.errno in (errno.EACCES, errno.EPERM):
                raise RuntimeError(
                    f"ERR_GPU_LOCK_PERMISSION_DENIED:{self.lock_path}"
                ) from exc
            raise

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"ERR_GPU_LOCK_NOT_REGULAR_FILE:{self.lock_path}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise GpuLockBusyError(
                    f"GPU_LOCK_BUSY: exclusive H800 lock already held at {self.lock_path}"
                ) from exc
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        holder = {
            "lock_path": str(self.lock_path),
            "created_new": created_new,
            "pid": os.getpid(),
            "uid": os.getuid(),
            "gid": os.getgid(),
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
            "owner_script": Path(__file__).name,
        }
        payload = (json.dumps(holder, sort_keys=True) + "\n").encode("utf-8")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        os.fsync(fd)
        return holder

    def release(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> Dict[str, Any]:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


# ============================================================================
# Single-H800 UUID Correspondence & Exact Integer-Byte `nvidia-smi` Parsers
# ============================================================================


def normalize_gpu_uuid(raw: Any) -> str:
    """Normalize a PyTorch or nvidia-smi GPU UUID to canonical `GPU-xxxxxxxx-...` lowercase hex."""
    if not isinstance(raw, str):
        raise ValueError(f"ERR_INVALID_GPU_UUID_TYPE:{raw!r}")
    s = raw.strip()
    if s.lower().startswith("gpu-"):
        norm = "GPU-" + s[4:].lower()
    elif BARE_UUID_RE.match(s.lower()):
        norm = "GPU-" + s.lower()
    else:
        raise ValueError(f"ERR_INVALID_GPU_UUID_FORMAT:{raw!r}")
    if not GPU_UUID_RE.match(norm):
        raise ValueError(f"ERR_INVALID_GPU_UUID_FORMAT:{raw!r}")
    return norm


def _parse_strict_nonneg_mib_to_bytes(raw_token: str, field_name: str) -> int:
    s = raw_token.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "NOT SUPPORTED"):
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:missing_field:{field_name}={raw_token!r}"
        )
    if not re.match(r"^[0-9]+$", s):
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:non_integer_mib:{field_name}={raw_token!r}"
        )
    return int(s) * MIB_BYTES


def parse_nvidia_smi_gpu_query(csv_text: str) -> List[Dict[str, Any]]:
    """
    Parse exact integer-byte records from:
      `nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`
    """
    gpus: List[Dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise TelemetryUnavailableError(
                f"TELEMETRY_UNAVAILABLE:malformed_gpu_query_line:{line!r}"
            )
        try:
            gpu_uuid = normalize_gpu_uuid(parts[0])
        except ValueError as exc:
            raise TelemetryUnavailableError(f"TELEMETRY_UNAVAILABLE:{exc}") from exc
        gpu_name = ",".join(parts[1:-3]).strip()
        total_bytes = _parse_strict_nonneg_mib_to_bytes(parts[-3], "memory.total")
        used_bytes = _parse_strict_nonneg_mib_to_bytes(parts[-2], "memory.used")
        free_bytes = _parse_strict_nonneg_mib_to_bytes(parts[-1], "memory.free")
        if total_bytes <= 0:
            raise TelemetryUnavailableError(
                f"TELEMETRY_UNAVAILABLE:nonpositive_total_bytes:{total_bytes}"
            )
        gpus.append(
            {
                "gpu_uuid": gpu_uuid,
                "name": gpu_name,
                "total_bytes": total_bytes,
                "used_bytes": used_bytes,
                "free_bytes": free_bytes,
            }
        )
    if not gpus:
        raise TelemetryUnavailableError("TELEMETRY_UNAVAILABLE:empty_gpu_query_output")
    return gpus


def parse_nvidia_smi_compute_apps(
    csv_text: str, *, target_gpu_uuid: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Parse exact integer-byte compute-app records from:
      `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader,nounits`
    filtered strictly by `target_gpu_uuid` when supplied.
    """
    norm_target = None if target_gpu_uuid is None else normalize_gpu_uuid(target_gpu_uuid)
    apps: List[Dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            raise TelemetryUnavailableError(
                f"TELEMETRY_UNAVAILABLE:malformed_compute_apps_line:{line!r}"
            )
        try:
            app_uuid = normalize_gpu_uuid(parts[0])
        except ValueError as exc:
            raise TelemetryUnavailableError(f"TELEMETRY_UNAVAILABLE:{exc}") from exc
        if not re.match(r"^[0-9]+$", parts[1]):
            raise TelemetryUnavailableError(
                f"TELEMETRY_UNAVAILABLE:invalid_pid:{parts[1]!r}"
            )
        pid = int(parts[1])
        proc_name = ",".join(parts[2:-1]).strip()
        used_bytes = _parse_strict_nonneg_mib_to_bytes(parts[-1], "used_gpu_memory")
        if norm_target is not None and app_uuid != norm_target:
            continue
        apps.append(
            {
                "gpu_uuid": app_uuid,
                "pid": pid,
                "process_name": proc_name,
                "used_bytes": used_bytes,
                "cmdline": None,
            }
        )
    return apps


def _read_proc_cmdline_best_effort(pid: int) -> Optional[str]:
    """Read /proc/<pid>/cmdline read-only; return None if inaccessible or vanished."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return " ".join(part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part)


def query_nvidia_smi_gpus() -> List[Dict[str, Any]]:
    """Query GPU inventory via read-only `nvidia-smi` (invoked ONLY in `gpu-live` mode)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:nvidia_smi_gpu_exec_failed:{exc}"
        ) from exc
    if proc.returncode != 0:
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:nvidia_smi_gpu_rc={proc.returncode},stderr={proc.stderr.strip()!r}"
        )
    return parse_nvidia_smi_gpu_query(proc.stdout)


def query_nvidia_smi_telemetry(target_gpu_uuid: str) -> Dict[str, Any]:
    """Query both GPU memory and compute apps filtered strictly to `target_gpu_uuid`."""
    norm_uuid = normalize_gpu_uuid(target_gpu_uuid)
    gpus = query_nvidia_smi_gpus()
    matched = [g for g in gpus if g["gpu_uuid"] == norm_uuid]
    if len(matched) != 1:
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:target_gpu_uuid_not_unique:{norm_uuid}:count={len(matched)}"
        )
    gpu_rec = matched[0]
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:nvidia_smi_apps_exec_failed:{exc}"
        ) from exc
    if proc.returncode != 0:
        raise TelemetryUnavailableError(
            f"TELEMETRY_UNAVAILABLE:nvidia_smi_apps_rc={proc.returncode},stderr={proc.stderr.strip()!r}"
        )
    apps = parse_nvidia_smi_compute_apps(proc.stdout, target_gpu_uuid=norm_uuid)
    for app in apps:
        app["cmdline"] = _read_proc_cmdline_best_effort(app["pid"])
    return {
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_uuid": norm_uuid,
        "gpu_name": gpu_rec["name"],
        "gpu_total_bytes": int(gpu_rec["total_bytes"]),
        "gpu_used_bytes": int(gpu_rec["used_bytes"]),
        "gpu_free_bytes": int(gpu_rec["free_bytes"]),
        "apps": apps,
    }


def verify_single_h800_device_and_uuid(
    *,
    device_info: Dict[str, Any],
    smi_gpus: Sequence[Dict[str, Any]],
    expected_gpu_uuid: Optional[str],
    require_expected_gpu_uuid: bool = True,
) -> Dict[str, Any]:
    """
    Verify single visible H800 device, mandatory non-null `expected_gpu_uuid` (by default),
    and exact PyTorch-CUDA <-> `nvidia-smi` UUID correspondence.
    Fails closed with `SentinelStopError("DEVICE_OR_TELEMETRY_VERIFICATION_FAILED", ...)` on any mismatch.
    """
    if require_expected_gpu_uuid and expected_gpu_uuid is None:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={"reason": "EXPECTED_GPU_UUID_MANDATORY_NON_NULL"},
        )
    dev_count = device_info.get("device_count")
    if isinstance(dev_count, bool) or dev_count != 1:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={"reason": "MULTI_OR_ZERO_CUDA_DEVICES", "device_count": dev_count},
        )
    cuda_name = str(device_info.get("device_name") or "")
    if "H800" not in cuda_name:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={"reason": "CUDA_DEVICE_NOT_H800", "device_name": cuda_name},
        )
    try:
        cuda_uuid = normalize_gpu_uuid(device_info.get("device_uuid"))
    except ValueError as exc:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={"reason": f"INVALID_CUDA_UUID:{exc}"},
        ) from exc

    if expected_gpu_uuid is not None:
        try:
            exp_norm = normalize_gpu_uuid(expected_gpu_uuid)
        except ValueError as exc:
            raise SentinelStopError(
                "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
                category="RESOURCE_OR_COEXISTENCE",
                stage="device_uuid_verification",
                detail={"reason": f"INVALID_EXPECTED_UUID:{exc}"},
            ) from exc
        if cuda_uuid != exp_norm:
            raise SentinelStopError(
                "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
                category="RESOURCE_OR_COEXISTENCE",
                stage="device_uuid_verification",
                detail={
                    "reason": "EXPECTED_GPU_UUID_MISMATCH",
                    "cuda_uuid": cuda_uuid,
                    "expected_gpu_uuid": exp_norm,
                },
            )

    matched = [g for g in smi_gpus if g.get("gpu_uuid") == cuda_uuid]
    if len(matched) != 1:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={
                "reason": "SMI_UUID_MISMATCH_OR_MISSING",
                "cuda_uuid": cuda_uuid,
                "smi_uuids": [g.get("gpu_uuid") for g in smi_gpus],
            },
        )
    smi_rec = matched[0]
    smi_name = str(smi_rec.get("name") or "")
    if "H800" not in smi_name:
        raise SentinelStopError(
            "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
            category="RESOURCE_OR_COEXISTENCE",
            stage="device_uuid_verification",
            detail={"reason": "SMI_DEVICE_NOT_H800", "smi_name": smi_name},
        )
    return {
        "device_count": 1,
        "gpu_uuid": cuda_uuid,
        "cuda_device_name": cuda_name,
        "smi_gpu_name": smi_name,
        "smi_total_bytes": require_nonneg_int(smi_rec["total_bytes"], "smi_total_bytes"),
        "smi_used_bytes": require_nonneg_int(smi_rec["used_bytes"], "smi_used_bytes"),
        "smi_free_bytes": require_nonneg_int(smi_rec["free_bytes"], "smi_free_bytes"),
    }


# ============================================================================
# Exact Integer-Byte Admission, VRAM Guard, Strict Self-Attribution,
# Strict Zero-Change External Coexistence, High-Water Ledger, & Monitor
# ============================================================================


def compute_preload_admission(
    *,
    baseline_total_bytes: int,
    baseline_used_bytes: int,
    baseline_free_bytes: int,
    max_incremental_bytes: int = MAX_INCREMENTAL_BYTES,
    min_free_bytes: int = MIN_FREE_BYTES,
    safety_margin_bytes: int = DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES,
    min_required_model_headroom_bytes: int = MIN_REQUIRED_MODEL_HEADROOM_BYTES,
) -> Dict[str, Any]:
    """
    Exact integer-byte pre-load admission formula executed BEFORE loading protenix-v2.pt.
    """
    b_tot = require_nonneg_int(baseline_total_bytes, "baseline_total_bytes")
    b_used = require_nonneg_int(baseline_used_bytes, "baseline_used_bytes")
    b_free = require_nonneg_int(baseline_free_bytes, "baseline_free_bytes")
    max_inc = require_nonneg_int(max_incremental_bytes, "max_incremental_bytes")
    min_free = require_nonneg_int(min_free_bytes, "min_free_bytes")
    margin = require_nonneg_int(safety_margin_bytes, "safety_margin_bytes")
    min_headroom = require_nonneg_int(
        min_required_model_headroom_bytes, "min_required_model_headroom_bytes"
    )
    if b_tot <= 0 or max_inc <= 0:
        raise ValueError("ERR_ADMISSION_NONPOSITIVE_LIMITS")

    available_above_floor_bytes = b_free - min_free
    hard_incremental_cap_bytes = min(max_inc, available_above_floor_bytes)
    effective_total_incremental_cap_bytes = hard_incremental_cap_bytes - margin

    rejection_reasons: List[str] = []
    if b_free < min_free + margin:
        rejection_reasons.append("BASELINE_FREE_BELOW_MIN_FREE_PLUS_SAFETY_MARGIN")
    if effective_total_incremental_cap_bytes <= 0:
        rejection_reasons.append("EFFECTIVE_CAP_NONPOSITIVE")
    if effective_total_incremental_cap_bytes < min_headroom:
        rejection_reasons.append("EFFECTIVE_CAP_BELOW_MIN_REQUIRED_MODEL_HEADROOM")

    admitted = len(rejection_reasons) == 0
    if admitted:
        frac = effective_total_incremental_cap_bytes / float(b_tot)
        if not (0.0 < frac <= 1.0):
            raise RuntimeError(f"ERR_INVALID_MEMORY_FRACTION:{frac}")
    else:
        frac = None

    return {
        "admitted": admitted,
        "failure_reason": None if admitted else "ADMISSION_INSUFFICIENT_FREE_VRAM",
        "rejection_reasons": rejection_reasons,
        "baseline_total_bytes": b_tot,
        "baseline_used_bytes": b_used,
        "baseline_free_bytes": b_free,
        "max_incremental_bytes": max_inc,
        "min_free_bytes": min_free,
        "safety_margin_bytes": margin,
        "min_required_model_headroom_bytes": min_headroom,
        "available_above_floor_bytes": available_above_floor_bytes,
        "hard_incremental_cap_bytes": hard_incremental_cap_bytes,
        "effective_total_incremental_cap_bytes": effective_total_incremental_cap_bytes,
        "per_process_memory_fraction": None if frac is None else round(frac, 8),
        "display": {
            "baseline_total": format_bytes_display(b_tot),
            "baseline_used": format_bytes_display(b_used),
            "baseline_free": format_bytes_display(b_free),
            "effective_cap": (
                format_bytes_display(effective_total_incremental_cap_bytes)
                if effective_total_incremental_cap_bytes >= 0
                else {"mib": "NEGATIVE", "gib": "NEGATIVE"}
            ),
            "min_free": format_bytes_display(min_free),
        },
    }


def evaluate_vram_guard_bytes(
    *,
    allocated_bytes: int,
    reserved_bytes: int,
    peak_reserved_bytes: int,
    free_bytes: int,
    total_bytes: int,
    gpu_used_bytes: int,
    self_smi_bytes: Optional[int] = None,
    baseline_used_bytes: int = 0,
    effective_cap_bytes: int = MAX_INCREMENTAL_BYTES,
    hard_incremental_cap_bytes: Optional[int] = None,
    min_free_bytes: int = MIN_FREE_BYTES,
    oom_triggered: bool = False,
    require_self_smi_attribution: bool = False,
) -> Dict[str, Any]:
    """
    Exact Python `int`-byte evaluation of VRAM ceiling, free-VRAM floor, and strict self-process
    GPU attribution.

    Hard V3 guarantees (`Codex #1 §463.2 #2`):
    - Whenever `allocated_bytes > 0` OR `reserved_bytes > 0` OR `require_self_smi_attribution` is
      True, `self_smi_bytes` MUST be a positive Python `int` (`> 0`). Missing `self_smi_bytes`
      is NEVER coerced to `0`: it stays `None`, sets `self_attribution_ok = False`, and fails
      with `SELF_GPU_TELEMETRY_UNATTRIBUTED`.
    - `self_smi_bytes` being `None` or `0` is explicitly allowed ONLY when `allocated_bytes == 0`
      and `reserved_bytes == 0` and `require_self_smi_attribution is False` (`pre_load_baseline`
      or `post_cleanup` zero-allocation state).
    - Exact 1-byte boundaries:
      - `peak_reserved_bytes > effective_cap_bytes` -> FAIL (`PEAK_RESERVED_EXCEEDED_CAP_BYTES`)
      - `reserved_bytes > effective_cap_bytes` -> FAIL (`RESERVED_EXCEEDED_CAP_BYTES`)
      - `self_smi_bytes > effective_cap_bytes` -> FAIL (`SELF_SMI_EXCEEDED_CAP_BYTES`)
      - `total_incremental_used_bytes > effective_cap_bytes` -> FAIL (`TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES`)
      - `free_bytes < min_free_bytes` -> FAIL (`FREE_VRAM_BELOW_MIN_FREE_BYTES`)
      - `oom_triggered == True` -> FAIL (`CUDA_OOM`)
    """
    alloc_b = require_nonneg_int(allocated_bytes, "allocated_bytes")
    res_b = require_nonneg_int(reserved_bytes, "reserved_bytes")
    peak_res_b = require_nonneg_int(peak_reserved_bytes, "peak_reserved_bytes")
    free_b = require_nonneg_int(free_bytes, "free_bytes")
    tot_b = require_nonneg_int(total_bytes, "total_bytes")
    gpu_used_b = require_nonneg_int(gpu_used_bytes, "gpu_used_bytes")
    base_used_b = require_nonneg_int(baseline_used_bytes, "baseline_used_bytes")
    eff_cap_b = require_nonneg_int(effective_cap_bytes, "effective_cap_bytes")
    hard_cap_b = (
        eff_cap_b
        if hard_incremental_cap_bytes is None
        else require_nonneg_int(hard_incremental_cap_bytes, "hard_incremental_cap_bytes")
    )
    min_free_b = require_nonneg_int(min_free_bytes, "min_free_bytes")

    must_have_self = bool(require_self_smi_attribution or alloc_b > 0 or res_b > 0)
    self_attribution_zero_alloc_exception = False
    if self_smi_bytes is None:
        self_smi_out: Optional[int] = None
        if must_have_self:
            self_attribution_ok = False
        else:
            self_attribution_ok = True
            self_attribution_zero_alloc_exception = True
        self_smi_for_max = 0
    else:
        self_smi_b = require_nonneg_int(self_smi_bytes, "self_smi_bytes")
        self_smi_out = self_smi_b
        if must_have_self and self_smi_b <= 0:
            self_attribution_ok = False
        else:
            self_attribution_ok = True
            if not must_have_self and self_smi_b == 0:
                self_attribution_zero_alloc_exception = True
        self_smi_for_max = self_smi_b

    gpu_delta_used_b = max(0, gpu_used_b - base_used_b)
    total_inc_b = max(peak_res_b, self_smi_for_max, gpu_delta_used_b)

    breach_reasons: List[str] = []
    if bool(oom_triggered):
        breach_reasons.append("CUDA_OOM")
    if not self_attribution_ok:
        breach_reasons.append("SELF_GPU_TELEMETRY_UNATTRIBUTED")
    if peak_res_b > eff_cap_b:
        breach_reasons.append("PEAK_RESERVED_EXCEEDED_CAP_BYTES")
    if res_b > eff_cap_b:
        breach_reasons.append("RESERVED_EXCEEDED_CAP_BYTES")
    if self_smi_out is not None and self_smi_out > eff_cap_b:
        breach_reasons.append("SELF_SMI_EXCEEDED_CAP_BYTES")
    if total_inc_b > eff_cap_b or total_inc_b > hard_cap_b:
        breach_reasons.append("TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES")
    if free_b < min_free_b:
        breach_reasons.append("FREE_VRAM_BELOW_MIN_FREE_BYTES")

    passed = len(breach_reasons) == 0
    return {
        "status": STATUS_PASS_WITHIN_CAP_BYTES if passed else STATUS_FAILED_RESOURCE_OR_COEXISTENCE,
        "passed": passed,
        "oom_triggered": bool(oom_triggered),
        "breach_reasons": breach_reasons,
        "allocated_bytes": alloc_b,
        "reserved_bytes": res_b,
        "peak_reserved_bytes": peak_res_b,
        "free_bytes": free_b,
        "total_bytes": tot_b,
        "gpu_used_bytes": gpu_used_b,
        "self_smi_bytes": self_smi_out,
        "self_attribution_required": must_have_self,
        "self_attribution_ok": self_attribution_ok,
        "self_attribution_zero_alloc_exception": self_attribution_zero_alloc_exception,
        "baseline_used_bytes": base_used_b,
        "gpu_delta_used_bytes": gpu_delta_used_b,
        "total_incremental_used_bytes": total_inc_b,
        "effective_cap_bytes": eff_cap_b,
        "hard_incremental_cap_bytes": hard_cap_b,
        "min_free_bytes": min_free_b,
        "display": {
            "allocated": format_bytes_display(alloc_b),
            "reserved": format_bytes_display(res_b),
            "peak_reserved": format_bytes_display(peak_res_b),
            "free": format_bytes_display(free_b),
            "total": format_bytes_display(tot_b),
            "gpu_used": format_bytes_display(gpu_used_b),
            "self_smi": format_bytes_display(self_smi_out),
            "total_incremental_used": format_bytes_display(total_inc_b),
            "effective_cap": format_bytes_display(eff_cap_b),
            "hard_incremental_cap": format_bytes_display(hard_cap_b),
            "min_free": format_bytes_display(min_free_b),
        },
    }


def evaluate_external_gpu_coexistence(
    *,
    initial_apps: Sequence[Dict[str, Any]],
    current_apps: Sequence[Dict[str, Any]],
    self_pid: int,
    target_gpu_uuid: str,
    external_drift_tolerance_bytes: int = DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
    require_self_present: bool = False,
    self_attribution_context: str = "unspecified",
) -> Dict[str, Any]:
    """
    Strictly read-only coexistence, zero-change external-process audit, and self-process
    attribution check on `target_gpu_uuid`.

    Detects:
    1. `EXTERNAL_OCCUPIER_DISAPPEARED` — any initial external PID disappeared.
    2. `NEW_EXTERNAL_GPU_PROCESS_DETECTED` — any new external PID appeared on `target_gpu_uuid`.
    3. `EXTERNAL_GPU_MEMORY_CHANGED` — any initial external PID's `used_bytes` changed by
       strictly more than `external_drift_tolerance_bytes` (default `0`: ANY non-zero change!).
    4. `SELF_GPU_TELEMETRY_UNATTRIBUTED` — when `require_self_present=True`, `self_pid` is
       missing from `target_gpu_uuid` compute-apps or reports `<= 0` bytes. Missing `self_pid`
       is NEVER coerced to `0` (`self_smi_bytes = None`).
    """
    norm_uuid = normalize_gpu_uuid(target_gpu_uuid)
    tol_b = require_nonneg_int(external_drift_tolerance_bytes, "external_drift_tolerance_bytes")

    init_ext: Dict[int, Dict[str, Any]] = {}
    for app in initial_apps:
        if normalize_gpu_uuid(app["gpu_uuid"]) != norm_uuid:
            continue
        pid = int(app["pid"])
        if pid == self_pid:
            continue
        init_ext[pid] = {
            "pid": pid,
            "process_name": str(app.get("process_name") or ""),
            "used_bytes": require_nonneg_int(app["used_bytes"], "initial_used_bytes"),
            "cmdline": app.get("cmdline"),
        }

    curr_all: Dict[int, Dict[str, Any]] = {}
    for app in current_apps:
        if normalize_gpu_uuid(app["gpu_uuid"]) != norm_uuid:
            continue
        pid = int(app["pid"])
        curr_all[pid] = {
            "pid": pid,
            "process_name": str(app.get("process_name") or ""),
            "used_bytes": require_nonneg_int(app["used_bytes"], "current_used_bytes"),
            "cmdline": app.get("cmdline"),
        }

    curr_ext = {pid: rec for pid, rec in curr_all.items() if pid != self_pid}
    disappeared = sorted(pid for pid in init_ext if pid not in curr_ext)
    new_pids = sorted(pid for pid in curr_ext if pid not in init_ext)

    drifted_records: List[Dict[str, Any]] = []
    alive_records: List[Dict[str, Any]] = []
    for pid in sorted(set(init_ext) & set(curr_ext)):
        init_b = init_ext[pid]["used_bytes"]
        curr_b = curr_ext[pid]["used_bytes"]
        delta_b = curr_b - init_b
        rec = {
            "pid": pid,
            "process_name": curr_ext[pid]["process_name"],
            "initial_used_bytes": init_b,
            "current_used_bytes": curr_b,
            "delta_bytes": delta_b,
            "abs_delta_bytes": abs(delta_b),
            "within_tolerance": abs(delta_b) <= tol_b,
        }
        alive_records.append(rec)
        if abs(delta_b) > tol_b:
            drifted_records.append(rec)

    max_abs_delta_b = max((int(r["abs_delta_bytes"]) for r in alive_records), default=0)

    ext_violations: List[str] = []
    if disappeared:
        ext_violations.append("EXTERNAL_OCCUPIER_DISAPPEARED")
    if new_pids:
        ext_violations.append("NEW_EXTERNAL_GPU_PROCESS_DETECTED")
    if drifted_records:
        ext_violations.append("EXTERNAL_GPU_MEMORY_CHANGED")

    self_entry = curr_all.get(self_pid)
    self_pid_present_in_smi = self_entry is not None
    self_smi_bytes: Optional[int] = (
        None if self_entry is None else int(self_entry["used_bytes"])
    )

    if require_self_present:
        self_attribution_ok = bool(
            self_pid_present_in_smi and self_smi_bytes is not None and self_smi_bytes > 0
        )
    else:
        self_attribution_ok = True

    violations: List[str] = list(ext_violations)
    if not self_attribution_ok:
        violations.append("SELF_GPU_TELEMETRY_UNATTRIBUTED")

    external_non_interference_ok = len(ext_violations) == 0
    zero_external_drift_proven = bool(
        tol_b == 0 and external_non_interference_ok and max_abs_delta_b == 0
    )

    return {
        "gpu_uuid": norm_uuid,
        "self_pid": self_pid,
        "self_pid_present_in_smi": self_pid_present_in_smi,
        "self_smi_bytes": self_smi_bytes,
        "self_attribution_required": bool(require_self_present),
        "self_attribution_ok": self_attribution_ok,
        "self_attribution_context": str(self_attribution_context),
        "external_drift_tolerance_bytes": tol_b,
        "max_observed_external_abs_delta_bytes": max_abs_delta_b,
        "zero_external_drift_proven": zero_external_drift_proven,
        "initial_external_pids": sorted(init_ext.keys()),
        "current_external_pids": sorted(curr_ext.keys()),
        "disappeared_external_pids": disappeared,
        "new_external_pids": new_pids,
        "drifted_external_records": drifted_records,
        "alive_external_records": alive_records,
        "initial_external_total_bytes": sum(r["used_bytes"] for r in init_ext.values()),
        "current_external_total_bytes": sum(r["used_bytes"] for r in curr_ext.values()),
        "external_violations": ext_violations,
        "violations": violations,
        "external_non_interference_ok": external_non_interference_ok,
        "non_interference_ok": bool(external_non_interference_ok and self_attribution_ok),
    }


class JobHighWaterLedger:
    """
    Cumulative job-lifetime exact-byte high-water ledger NEVER erased by per-cell peak resets.
    Aggregates over pre_load_baseline, post_load_checkpoint, all 5x6 cell stage checkpoints,
    background_monitor samples, and post_cleanup_audit.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.job_peak_allocated_bytes: int = 0
        self.job_peak_reserved_bytes: int = 0
        self.job_peak_self_smi_bytes: int = 0
        self.job_peak_gpu_used_bytes: int = 0
        self.job_peak_total_incremental_bytes: int = 0
        self.job_min_free_bytes: Optional[int] = None
        self.records_count: int = 0

    def update_from_vram_snapshot(self, snap: Dict[str, Any]) -> None:
        with self._lock:
            self.job_peak_allocated_bytes = max(
                self.job_peak_allocated_bytes, int(snap["allocated_bytes"])
            )
            self.job_peak_reserved_bytes = max(
                self.job_peak_reserved_bytes, int(snap["peak_reserved_bytes"])
            )
            smi_self = snap.get("self_smi_bytes")
            if smi_self is not None:
                self.job_peak_self_smi_bytes = max(
                    self.job_peak_self_smi_bytes, int(smi_self)
                )
            self.job_peak_gpu_used_bytes = max(
                self.job_peak_gpu_used_bytes, int(snap["gpu_used_bytes"])
            )
            self.job_peak_total_incremental_bytes = max(
                self.job_peak_total_incremental_bytes,
                int(snap["total_incremental_used_bytes"]),
            )
            fb = int(snap["free_bytes"])
            if self.job_min_free_bytes is None or fb < self.job_min_free_bytes:
                self.job_min_free_bytes = fb
            self.records_count += 1

    def merge_monitor_summary(self, mon: Dict[str, Any]) -> None:
        with self._lock:
            if mon.get("monitor_max_gpu_used_bytes") is not None:
                self.job_peak_gpu_used_bytes = max(
                    self.job_peak_gpu_used_bytes, int(mon["monitor_max_gpu_used_bytes"])
                )
            if mon.get("monitor_max_self_smi_bytes") is not None:
                self.job_peak_self_smi_bytes = max(
                    self.job_peak_self_smi_bytes, int(mon["monitor_max_self_smi_bytes"])
                )
            if mon.get("monitor_max_total_incremental_bytes") is not None:
                self.job_peak_total_incremental_bytes = max(
                    self.job_peak_total_incremental_bytes,
                    int(mon["monitor_max_total_incremental_bytes"]),
                )
            m_free = mon.get("monitor_min_free_bytes")
            if m_free is not None:
                if self.job_min_free_bytes is None or int(m_free) < self.job_min_free_bytes:
                    self.job_min_free_bytes = int(m_free)

    def merge_post_cleanup_audit(self, post_cln: Dict[str, Any]) -> None:
        with self._lock:
            if post_cln.get("post_allocated_bytes") is not None:
                self.job_peak_allocated_bytes = max(
                    self.job_peak_allocated_bytes, int(post_cln["post_allocated_bytes"])
                )
            if post_cln.get("post_reserved_bytes") is not None:
                self.job_peak_reserved_bytes = max(
                    self.job_peak_reserved_bytes, int(post_cln["post_reserved_bytes"])
                )
            if post_cln.get("self_smi_bytes") is not None:
                self.job_peak_self_smi_bytes = max(
                    self.job_peak_self_smi_bytes, int(post_cln["self_smi_bytes"])
                )
            if post_cln.get("gpu_used_bytes") is not None:
                self.job_peak_gpu_used_bytes = max(
                    self.job_peak_gpu_used_bytes, int(post_cln["gpu_used_bytes"])
                )
            if post_cln.get("post_total_incremental_used_bytes") is not None:
                self.job_peak_total_incremental_bytes = max(
                    self.job_peak_total_incremental_bytes,
                    int(post_cln["post_total_incremental_used_bytes"]),
                )
            if post_cln.get("gpu_free_bytes") is not None:
                fb = int(post_cln["gpu_free_bytes"])
                if self.job_min_free_bytes is None or fb < self.job_min_free_bytes:
                    self.job_min_free_bytes = fb

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "job_peak_allocated_bytes": self.job_peak_allocated_bytes,
                "job_peak_reserved_bytes": self.job_peak_reserved_bytes,
                "job_peak_self_smi_bytes": self.job_peak_self_smi_bytes,
                "job_peak_gpu_used_bytes": self.job_peak_gpu_used_bytes,
                "job_peak_total_incremental_bytes": self.job_peak_total_incremental_bytes,
                "job_min_free_bytes": self.job_min_free_bytes,
                "records_count": self.records_count,
                "display": {
                    "job_peak_reserved": format_bytes_display(self.job_peak_reserved_bytes),
                    "job_peak_self_smi": format_bytes_display(self.job_peak_self_smi_bytes),
                    "job_peak_total_incremental": format_bytes_display(
                        self.job_peak_total_incremental_bytes
                    ),
                    "job_min_free": (
                        None
                        if self.job_min_free_bytes is None
                        else format_bytes_display(self.job_min_free_bytes)
                    ),
                },
            }


class GpuTelemetryMonitor:
    """
    Independent background read-only telemetry monitor polling `nvidia-smi` on `gpu_uuid`.

    Hard V5 guarantees (`Codex #1 §467.2` + `§465.2 #1-#2` + V3 invariants):
    - Strictly read-only (never calls CUDA, never signals any external process).
    - Strictly monotonic non-increasing `tighten_effective_cap(...)` so synchronized pre-load
      caps can tighten (NEVER raise) the live monitor ceiling before model load.
    - Explicit thread-safe 3-phase lifecycle (`PRE_LOAD` -> `ACTIVE_ALLOCATION` -> `POST_CLEANUP`)
      with per-phase sample counters (`pre_load_sample_count`, `active_phase_sample_count`,
      `post_cleanup_sample_count`, `active_self_missing_count`).
    - Starts in `PRE_LOAD` (`require_self_attribution = False`) and exposes
      `wait_for_initial_sample(timeout_s=...)` so `execute_gpu_sentinel_loop` verifies the
      initial sample strictly BEFORE calling `load_model_fn()`.
    - Immediately after `load_model_fn()` returns, switches to `ACTIVE_ALLOCATION`
      (`require_self_attribution = True` on EVERY background sample): absent `self_pid`,
      `self_smi_bytes is None`, or `self_smi_bytes <= 0` increments `active_self_missing_count`
      and `telemetry_error_count`, records `vram_violation`
      (`MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED`), and latches an immediate stop.
    - Switches to `POST_CLEANUP` (`require_self_attribution = False`) ONLY after clean unload
      and final cleanup with PyTorch `allocated == 0 and reserved == 0`.
    - `stop()` joins the thread with timeout AND explicitly verifies `not thread.is_alive()` ->
      `monitor_thread_exited_cleanly: bool`.
    - Explicitly declares `discrete_polling_samples_not_continuous_peak = True`.
    """

    def __init__(
        self,
        *,
        telemetry_fn: Callable[[str], Dict[str, Any]],
        gpu_uuid: str,
        self_pid: int,
        initial_apps: Sequence[Dict[str, Any]],
        baseline_used_bytes: int,
        effective_cap_bytes: int,
        hard_incremental_cap_bytes: int,
        min_free_bytes: int,
        external_drift_tolerance_bytes: int = DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
        interval_s: float = DEFAULT_MONITOR_INTERVAL_S,
        initial_sample_timeout_s: float = DEFAULT_INITIAL_MONITOR_TIMEOUT_S,
        stop_join_timeout_s: float = DEFAULT_MONITOR_STOP_JOIN_TIMEOUT_S,
    ) -> None:
        self._telemetry_fn = telemetry_fn
        self._gpu_uuid = normalize_gpu_uuid(gpu_uuid)
        self._self_pid = int(self_pid)
        self._initial_apps = [dict(a) for a in initial_apps]
        self._baseline_used_bytes = require_nonneg_int(baseline_used_bytes, "baseline_used_bytes")
        self._effective_cap_bytes = require_nonneg_int(effective_cap_bytes, "effective_cap_bytes")
        self._hard_cap_bytes = require_nonneg_int(
            hard_incremental_cap_bytes, "hard_incremental_cap_bytes"
        )
        self._initial_effective_cap_bytes = self._effective_cap_bytes
        self._initial_hard_cap_bytes = self._hard_cap_bytes
        self._cap_tightened_count: int = 0
        self._min_free_bytes = require_nonneg_int(min_free_bytes, "min_free_bytes")
        self._drift_tol_bytes = require_nonneg_int(
            external_drift_tolerance_bytes, "external_drift_tolerance_bytes"
        )
        self._interval_s = max(0.005, float(interval_s))
        self._initial_sample_timeout_s = max(0.005, float(initial_sample_timeout_s))
        self._stop_join_timeout_s = max(0.01, float(stop_join_timeout_s))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._thread: Optional[threading.Thread] = None

        self._phase: str = MONITOR_PHASE_PRE_LOAD
        self._stop_requested: bool = False
        self._suspend_polling: bool = False
        self._in_poll: bool = False
        self._poll_request_seq: int = 0
        self._poll_completed_seq: int = 0

        self._thread_started: bool = False
        self._thread_exited_cleanly: bool = False
        self._initial_sample_done: bool = False
        self._initial_sample_received: bool = False
        self._initial_sample_timed_out: bool = False
        self._initial_sample_utc: Optional[str] = None
        self._initial_gpu_free_bytes: Optional[int] = None
        self._initial_gpu_used_bytes: Optional[int] = None
        self._initial_gpu_total_bytes: Optional[int] = None
        self._initial_sum_apps_used_bytes: Optional[int] = None
        self._initial_external_non_interference_ok: Optional[bool] = None
        self._initial_external_violations: List[str] = []

        self._pre_load_sample_count: int = 0
        self._active_phase_sample_count: int = 0
        self._post_cleanup_sample_count: int = 0
        self._active_self_missing_count: int = 0
        self._valid_sample_count: int = 0
        self._telemetry_error_count: int = 0
        self._first_valid_sample_utc: Optional[str] = None
        self._last_valid_sample_utc: Optional[str] = None
        self._first_valid_monotonic: Optional[float] = None
        self._last_valid_monotonic: Optional[float] = None
        self._min_free_observed: Optional[int] = None
        self._max_gpu_used_observed: Optional[int] = None
        self._max_self_smi_observed: Optional[int] = None
        self._max_total_inc_observed: Optional[int] = None
        self._external_violation: Optional[Dict[str, Any]] = None
        self._vram_violation: Optional[Dict[str, Any]] = None
        self._telemetry_error: Optional[str] = None
        self._violation: Optional[Dict[str, Any]] = None

    @property
    def telemetry_error_count(self) -> int:
        with self._lock:
            return self._telemetry_error_count

    @property
    def valid_sample_count(self) -> int:
        with self._lock:
            return self._valid_sample_count

    @property
    def first_violation(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return None if self._violation is None else dict(self._violation)

    @property
    def lifecycle_phase(self) -> str:
        with self._lock:
            return self._phase

    @property
    def pre_load_sample_count(self) -> int:
        with self._lock:
            return self._pre_load_sample_count

    @property
    def active_phase_sample_count(self) -> int:
        with self._lock:
            return self._active_phase_sample_count

    @property
    def post_cleanup_sample_count(self) -> int:
        with self._lock:
            return self._post_cleanup_sample_count

    @property
    def active_self_missing_count(self) -> int:
        with self._lock:
            return self._active_self_missing_count

    @property
    def initial_gpu_free_bytes(self) -> Optional[int]:
        with self._lock:
            return self._initial_gpu_free_bytes

    @property
    def initial_gpu_used_bytes(self) -> Optional[int]:
        with self._lock:
            return self._initial_gpu_used_bytes

    @property
    def initial_gpu_total_bytes(self) -> Optional[int]:
        with self._lock:
            return self._initial_gpu_total_bytes

    def _latch_violation(self, reason: str, detail: Dict[str, Any]) -> None:
        if self._violation is None:
            self._violation = {
                "reason": reason,
                "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                "detail": detail,
            }

    def set_phase(
        self,
        phase: str,
        *,
        wait_for_sample: bool = False,
        timeout_s: Optional[float] = None,
    ) -> bool:
        """
        Thread-safely transition monitor lifecycle phase (`PRE_LOAD`, `ACTIVE_ALLOCATION`,
        `POST_CLEANUP`). When `wait_for_sample=True`, wakes the background monitor thread
        and waits up to `timeout_s` for a background poll under the new phase to finish.
        """
        if phase not in VALID_MONITOR_PHASES:
            raise ValueError(f"ERR_INVALID_MONITOR_PHASE:{phase!r}")
        with self._cond:
            self._phase = phase
            if not wait_for_sample or self._thread is None or self._stop_requested:
                self._cond.notify_all()
                return True
            self._poll_request_seq += 1
            target_seq = self._poll_request_seq
            self._cond.notify_all()
            wait_t = (
                self._stop_join_timeout_s
                if timeout_s is None
                else max(0.005, float(timeout_s))
            )
            deadline = time.monotonic() + wait_t
            while self._poll_completed_seq < target_seq and not self._stop_requested:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            return self._poll_completed_seq >= target_seq

    def suspend_for_unload(self, wait_timeout_s: Optional[float] = None) -> None:
        """
        Pause starting NEW periodic background polls while model unload + final CUDA cleanup
        + PyTorch zero-allocation verification execute, briefly waiting for any in-flight poll
        without ever blocking indefinitely if the monitor is stuck.
        """
        wait_t = (
            min(0.05, self._stop_join_timeout_s)
            if wait_timeout_s is None
            else max(0.005, float(wait_timeout_s))
        )
        with self._cond:
            self._suspend_polling = True
            deadline = time.monotonic() + wait_t
            while self._in_poll:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)

    def resume_after_unload(self, new_phase: Optional[str] = None) -> None:
        """Resume polling and optionally switch phase atomically after unload verification."""
        if new_phase is not None and new_phase not in VALID_MONITOR_PHASES:
            raise ValueError(f"ERR_INVALID_MONITOR_PHASE:{new_phase!r}")
        with self._cond:
            if new_phase is not None:
                self._phase = new_phase
            self._suspend_polling = False
            self._cond.notify_all()

    def tighten_effective_cap(
        self,
        new_effective_cap_bytes: int,
        *,
        hard_incremental_cap_bytes: Optional[int] = None,
    ) -> Tuple[int, int]:
        """
        Strictly monotonic non-increasing synchronization of the background monitor's
        effective and hard incremental VRAM caps (`Codex #1 §467.2`).
        Raises ValueError if caller attempts to raise either cap above its current value.
        """
        new_eff = require_nonneg_int(new_effective_cap_bytes, "new_effective_cap_bytes")
        new_hard = (
            None
            if hard_incremental_cap_bytes is None
            else require_nonneg_int(hard_incremental_cap_bytes, "hard_incremental_cap_bytes")
        )
        with self._cond:
            if new_eff > self._effective_cap_bytes:
                raise ValueError(
                    f"ERR_MONITOR_CAP_CANNOT_BE_RAISED:"
                    f"requested={new_eff}>current={self._effective_cap_bytes}"
                )
            if new_hard is not None and new_hard > self._hard_cap_bytes:
                raise ValueError(
                    f"ERR_MONITOR_HARD_CAP_CANNOT_BE_RAISED:"
                    f"requested={new_hard}>current={self._hard_cap_bytes}"
                )
            eff_hard = self._hard_cap_bytes if new_hard is None else new_hard
            if new_eff > eff_hard:
                raise ValueError(
                    f"ERR_MONITOR_EFF_CAP_EXCEEDS_HARD_CAP:{new_eff}>{eff_hard}"
                )
            if new_eff < self._effective_cap_bytes or (
                new_hard is not None and new_hard < self._hard_cap_bytes
            ):
                self._cap_tightened_count += 1
            self._effective_cap_bytes = new_eff
            self._hard_cap_bytes = eff_hard

            if (
                self._max_self_smi_observed is not None
                and self._max_self_smi_observed > self._effective_cap_bytes
            ):
                v_det = {
                    "self_smi_bytes": self._max_self_smi_observed,
                    "effective_cap_bytes": self._effective_cap_bytes,
                }
                if self._vram_violation is None:
                    self._vram_violation = {"reason": "SELF_SMI_EXCEEDED_CAP_BYTES", **v_det}
                self._latch_violation("SELF_SMI_EXCEEDED_CAP_BYTES", v_det)
            if self._max_total_inc_observed is not None and (
                self._max_total_inc_observed > self._effective_cap_bytes
                or self._max_total_inc_observed > self._hard_cap_bytes
            ):
                v_det = {
                    "total_incremental_used_bytes": self._max_total_inc_observed,
                    "effective_cap_bytes": self._effective_cap_bytes,
                    "hard_incremental_cap_bytes": self._hard_cap_bytes,
                }
                if self._vram_violation is None:
                    self._vram_violation = {
                        "reason": "TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES",
                        **v_det,
                    }
                self._latch_violation("TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES", v_det)
            return self._effective_cap_bytes, self._hard_cap_bytes

    def wait_for_initial_sample(self, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """
        Block strictly until the initial background monitor sample completes or times out.
        Called immediately after `start()` and strictly BEFORE `set_memory_fraction_fn`
        and `load_model_fn()`.
        """
        wait_t = (
            self._initial_sample_timeout_s
            if timeout_s is None
            else max(0.005, float(timeout_s))
        )
        with self._cond:
            deadline = time.monotonic() + wait_t
            while not self._initial_sample_done:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            if not self._initial_sample_done:
                self._initial_sample_timed_out = True
                self._initial_sample_received = False
                self._latch_violation(
                    "INITIAL_MONITOR_SAMPLE_TIMEOUT",
                    {"timeout_s": wait_t},
                )
            elif not self._initial_sample_timed_out:
                self._initial_sample_received = True

            return {
                "initial_sample_received": self._initial_sample_received,
                "initial_sample_timed_out": self._initial_sample_timed_out,
                "initial_sample_utc": self._initial_sample_utc,
                "valid_sample_count": self._valid_sample_count,
                "telemetry_error_count": self._telemetry_error_count,
                "first_violation": None if self._violation is None else dict(self._violation),
                "initial_gpu_free_bytes": self._initial_gpu_free_bytes,
                "initial_gpu_used_bytes": self._initial_gpu_used_bytes,
                "initial_gpu_total_bytes": self._initial_gpu_total_bytes,
                "initial_sum_apps_used_bytes": self._initial_sum_apps_used_bytes,
                "initial_external_non_interference_ok": self._initial_external_non_interference_ok,
                "initial_external_violations": list(self._initial_external_violations),
            }

    def poll_once(self) -> None:
        with self._cond:
            phase = self._phase
            self._in_poll = True
        require_self = phase == MONITOR_PHASE_ACTIVE_ALLOCATION

        try:
            try:
                smi = self._telemetry_fn(self._gpu_uuid)
                gpu_total_b = require_nonneg_int(smi["gpu_total_bytes"], "gpu_total_bytes")
                gpu_used_b = require_nonneg_int(smi["gpu_used_bytes"], "gpu_used_bytes")
                gpu_free_b = require_nonneg_int(smi["gpu_free_bytes"], "gpu_free_bytes")
                occ = evaluate_external_gpu_coexistence(
                    initial_apps=self._initial_apps,
                    current_apps=smi["apps"],
                    self_pid=self._self_pid,
                    target_gpu_uuid=self._gpu_uuid,
                    external_drift_tolerance_bytes=self._drift_tol_bytes,
                    require_self_present=require_self,
                    self_attribution_context=f"background_monitor_{phase.lower()}",
                )
                sum_apps_used_b = sum(
                    require_nonneg_int(a["used_bytes"], "app_used_bytes")
                    for a in smi["apps"]
                    if normalize_gpu_uuid(a["gpu_uuid"]) == self._gpu_uuid
                )
                self_smi_raw = occ["self_smi_bytes"]
                sample_utc = datetime.now(timezone.utc).isoformat()
                sample_mono = time.monotonic()
            except Exception as exc:
                with self._cond:
                    self._telemetry_error_count += 1
                    if self._telemetry_error is None:
                        self._telemetry_error = str(exc)
                    self._latch_violation("TELEMETRY_UNAVAILABLE", {"error": str(exc)})
                return

            # Active-phase strict self-process attribution (`Codex #1 §465.2 #2`):
            # In ACTIVE_ALLOCATION, missing self_pid or non-positive self_smi_bytes is
            # NEVER coerced to 0 — it is an unattributed active telemetry failure!
            if require_self and (
                not occ["self_attribution_ok"]
                or self_smi_raw is None
                or int(self_smi_raw) <= 0
            ):
                with self._cond:
                    self._active_self_missing_count += 1
                    self._telemetry_error_count += 1
                    if not occ["external_non_interference_ok"]:
                        if self._external_violation is None:
                            self._external_violation = occ
                    v_det = {
                        "reason": "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED",
                        "phase": phase,
                        "self_pid": self._self_pid,
                        "self_pid_present_in_smi": occ["self_pid_present_in_smi"],
                        "self_smi_bytes": self_smi_raw,
                    }
                    if self._vram_violation is None:
                        self._vram_violation = v_det
                    self._latch_violation("MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED", v_det)
                return

            self_smi_b = 0 if self_smi_raw is None else int(self_smi_raw)
            gpu_delta_b = max(0, gpu_used_b - self._baseline_used_bytes)
            total_inc_b = max(self_smi_b, gpu_delta_b)

            with self._cond:
                self._valid_sample_count += 1
                if phase == MONITOR_PHASE_PRE_LOAD:
                    self._pre_load_sample_count += 1
                elif phase == MONITOR_PHASE_ACTIVE_ALLOCATION:
                    self._active_phase_sample_count += 1
                elif phase == MONITOR_PHASE_POST_CLEANUP:
                    self._post_cleanup_sample_count += 1

                if not self._initial_sample_done and self._initial_gpu_free_bytes is None:
                    self._initial_gpu_free_bytes = gpu_free_b
                    self._initial_gpu_used_bytes = gpu_used_b
                    self._initial_gpu_total_bytes = gpu_total_b
                    self._initial_sum_apps_used_bytes = sum_apps_used_b
                    self._initial_external_non_interference_ok = bool(
                        occ["external_non_interference_ok"]
                    )
                    self._initial_external_violations = list(occ["external_violations"])
                    self._initial_sample_utc = sample_utc

                if self._first_valid_sample_utc is None:
                    self._first_valid_sample_utc = sample_utc
                    self._first_valid_monotonic = sample_mono
                self._last_valid_sample_utc = sample_utc
                self._last_valid_monotonic = sample_mono

                if self._min_free_observed is None or gpu_free_b < self._min_free_observed:
                    self._min_free_observed = gpu_free_b
                if self._max_gpu_used_observed is None or gpu_used_b > self._max_gpu_used_observed:
                    self._max_gpu_used_observed = gpu_used_b
                if self._max_self_smi_observed is None or self_smi_b > self._max_self_smi_observed:
                    self._max_self_smi_observed = self_smi_b
                if self._max_total_inc_observed is None or total_inc_b > self._max_total_inc_observed:
                    self._max_total_inc_observed = total_inc_b

                if not occ["external_non_interference_ok"]:
                    if self._external_violation is None:
                        self._external_violation = occ
                    self._latch_violation(occ["external_violations"][0], occ)
                if gpu_free_b < self._min_free_bytes:
                    v_det = {"gpu_free_bytes": gpu_free_b, "min_free_bytes": self._min_free_bytes}
                    if self._vram_violation is None:
                        self._vram_violation = {"reason": "FREE_VRAM_BELOW_MIN_FREE_BYTES", **v_det}
                    self._latch_violation("FREE_VRAM_BELOW_MIN_FREE_BYTES", v_det)
                if self_smi_b > self._effective_cap_bytes:
                    v_det = {
                        "self_smi_bytes": self_smi_b,
                        "effective_cap_bytes": self._effective_cap_bytes,
                    }
                    if self._vram_violation is None:
                        self._vram_violation = {"reason": "SELF_SMI_EXCEEDED_CAP_BYTES", **v_det}
                    self._latch_violation("SELF_SMI_EXCEEDED_CAP_BYTES", v_det)
                if total_inc_b > self._effective_cap_bytes or total_inc_b > self._hard_cap_bytes:
                    v_det = {
                        "total_incremental_used_bytes": total_inc_b,
                        "effective_cap_bytes": self._effective_cap_bytes,
                        "hard_incremental_cap_bytes": self._hard_cap_bytes,
                    }
                    if self._vram_violation is None:
                        self._vram_violation = {
                            "reason": "TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES",
                            **v_det,
                        }
                    self._latch_violation("TOTAL_INCREMENTAL_EXCEEDED_CAP_BYTES", v_det)
        finally:
            with self._cond:
                self._in_poll = False
                self._cond.notify_all()

    def _run(self) -> None:
        try:
            # Mandatory initial sample at monitor start (PRE_LOAD, strictly before model load)
            self.poll_once()
            with self._cond:
                self._initial_sample_done = True
                self._cond.notify_all()

            while True:
                with self._cond:
                    if self._stop_requested:
                        break
                    if self._suspend_polling:
                        self._cond.wait(timeout=self._interval_s)
                        continue
                    if self._poll_completed_seq < self._poll_request_seq:
                        target_seq = self._poll_request_seq
                    else:
                        self._cond.wait(timeout=self._interval_s)
                        if self._stop_requested:
                            break
                        if self._suspend_polling:
                            continue
                        target_seq = self._poll_request_seq
                self.poll_once()
                with self._cond:
                    if target_seq > self._poll_completed_seq:
                        self._poll_completed_seq = target_seq
                    self._cond.notify_all()

            # Mandatory final sample right before thread exit (POST_CLEANUP when zero alloc verified)
            self.poll_once()
        finally:
            with self._cond:
                self._initial_sample_done = True
                self._poll_completed_seq = self._poll_request_seq
                self._cond.notify_all()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="phase7-gpu-telemetry-monitor-v5", daemon=True
        )
        self._thread_started = True
        self._thread_exited_cleanly = False
        self._thread.start()

    def stop(self) -> bool:
        with self._cond:
            self._stop_requested = True
            self._suspend_polling = False
            self._cond.notify_all()
        if self._thread is None:
            return False
        self._thread.join(timeout=self._stop_join_timeout_s)
        exited = not self._thread.is_alive()
        with self._cond:
            self._thread_exited_cleanly = exited
            if not exited:
                self._latch_violation(
                    "MONITOR_THREAD_FAILED_TO_EXIT",
                    {"join_timeout_s": self._stop_join_timeout_s},
                )
        return exited

    def check_violation(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return None if self._violation is None else dict(self._violation)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            if (
                self._first_valid_monotonic is not None
                and self._last_valid_monotonic is not None
                and self._valid_sample_count >= 2
            ):
                cov_s = max(0.0, round(self._last_valid_monotonic - self._first_valid_monotonic, 6))
            else:
                cov_s = 0.0
            return {
                "interval_s": self._interval_s,
                "initial_sample_timeout_s": self._initial_sample_timeout_s,
                "lifecycle_phase": self._phase,
                "effective_cap_bytes": self._effective_cap_bytes,
                "hard_incremental_cap_bytes": self._hard_cap_bytes,
                "initial_effective_cap_bytes": self._initial_effective_cap_bytes,
                "initial_hard_cap_bytes": self._initial_hard_cap_bytes,
                "cap_tightened_count": self._cap_tightened_count,
                "monitor_thread_started": self._thread_started,
                "monitor_thread_exited_cleanly": self._thread_exited_cleanly,
                "discrete_polling_samples_not_continuous_peak": True,
                "initial_sample_received": self._initial_sample_received,
                "initial_sample_timed_out": self._initial_sample_timed_out,
                "initial_sample_utc": self._initial_sample_utc,
                "initial_gpu_free_bytes": self._initial_gpu_free_bytes,
                "initial_gpu_used_bytes": self._initial_gpu_used_bytes,
                "initial_gpu_total_bytes": self._initial_gpu_total_bytes,
                "initial_sum_apps_used_bytes": self._initial_sum_apps_used_bytes,
                "initial_external_non_interference_ok": self._initial_external_non_interference_ok,
                "initial_external_violations": list(self._initial_external_violations),
                "pre_load_sample_count": self._pre_load_sample_count,
                "active_phase_sample_count": self._active_phase_sample_count,
                "post_cleanup_sample_count": self._post_cleanup_sample_count,
                "active_self_missing_count": self._active_self_missing_count,
                "valid_sample_count": self._valid_sample_count,
                "tick_count": self._valid_sample_count,
                "telemetry_error_count": self._telemetry_error_count,
                "error_count": self._telemetry_error_count,
                "first_valid_sample_utc": self._first_valid_sample_utc,
                "last_valid_sample_utc": self._last_valid_sample_utc,
                "coverage_duration_s": cov_s,
                "monitor_min_free_bytes": self._min_free_observed,
                "monitor_max_gpu_used_bytes": self._max_gpu_used_observed,
                "monitor_max_self_smi_bytes": self._max_self_smi_observed,
                "monitor_max_total_incremental_bytes": self._max_total_inc_observed,
                "external_violation": self._external_violation,
                "monitor_external_violation": self._external_violation,
                "vram_violation": self._vram_violation,
                "monitor_vram_violation": self._vram_violation,
                "monitor_telemetry_error": self._telemetry_error,
                "violation": self._violation,
            }


# ============================================================================
# Privilege, Kernel EACCES Probe, Kernel Network Isolation Probe, & Receipt V3
# ============================================================================


def probe_vault_eacces(vault_path: Path = VAULT_EACCES_PROBE_PATH) -> Dict[str, Any]:
    """
    Verify kernel-enforced `EACCES` on the sealed private vault when running as `nobody`.
    NEVER calls `os.listdir` when running as `root (uid == 0)`.
    """
    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = sorted(os.getgroups())
    target = Path(vault_path)

    if uid == 0 or euid == 0:
        return {
            "probe_path": str(target),
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
            "eacces_confirmed": False,
            "errno": None,
            "status": "SKIPPED_ROOT_CALLER_NO_VAULT_READ",
        }

    try:
        os.listdir(str(target))
    except PermissionError as exc:
        is_eacces = exc.errno == errno.EACCES
        return {
            "probe_path": str(target),
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
            "eacces_confirmed": bool(is_eacces),
            "errno": exc.errno,
            "status": "EACCES_CONFIRMED" if is_eacces else "PERMISSION_ERROR_NON_EACCES",
        }
    except FileNotFoundError as exc:
        return {
            "probe_path": str(target),
            "uid": uid,
            "euid": euid,
            "gid": gid,
            "egid": egid,
            "groups": groups,
            "eacces_confirmed": False,
            "errno": exc.errno,
            "status": "VAULT_PATH_MISSING",
        }

    return {
        "probe_path": str(target),
        "uid": uid,
        "euid": euid,
        "gid": gid,
        "egid": egid,
        "groups": groups,
        "eacces_confirmed": False,
        "errno": 0,
        "status": "ISOLATION_BREACH_VAULT_READABLE",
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


def compute_approval_manifest_core_v5(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Canonical approval-binding core shared between the mandatory independent frozen V5
    approval manifest and the V5 single-shot authorization receipt (`Codex #1 §465.2 #3`).
    """
    return {
        "schema": APPROVAL_MANIFEST_SCHEMA,
        "run_id": str(doc["run_id"]),
        "approved_git_commit": doc["approved_git_commit"],
        "worker_sha256": doc["worker_sha256"],
        "controller_sha256": doc["controller_sha256"],
        "spec_sha256": doc["spec_sha256"],
        "gate0_test_sha256": doc["gate0_test_sha256"],
        "protenix_py_realpath": os.path.realpath(str(doc["protenix_py_realpath"])),
        "expected_torch_version": str(doc["expected_torch_version"]).strip(),
        "expected_numpy_version": str(doc["expected_numpy_version"]).strip(),
        "protenix_v2_ckpt_sha256": doc["protenix_v2_ckpt_sha256"],
        "components_cif_sha256": doc["components_cif_sha256"],
        "expected_5cell_feature_sha256s": {
            cid: doc["expected_5cell_feature_sha256s"][cid] for cid in SYNTHETIC_CELL_IDS
        },
        "expected_gpu_uuid": normalize_gpu_uuid(doc["expected_gpu_uuid"]),
        "fixed_lock_path": str(Path(doc["fixed_lock_path"]).resolve()),
        "output_dir": str(Path(doc["output_dir"]).resolve()),
        "ledger_dir": str(Path(doc["ledger_dir"]).resolve()),
        "worker_uid": int(doc["worker_uid"]),
        "worker_gid": int(doc["worker_gid"]),
        "max_incremental_bytes": int(doc["max_incremental_bytes"]),
        "min_free_bytes": int(doc["min_free_bytes"]),
        "safety_margin_bytes": int(doc["safety_margin_bytes"]),
        "max_post_cleanup_context_bytes": int(doc["max_post_cleanup_context_bytes"]),
        "external_drift_tolerance_bytes": int(doc["external_drift_tolerance_bytes"]),
        "timeout_s": int(doc["timeout_s"]),
    }


def _validate_approval_manifest_file_v5(
    manifest_path: Path,
    *,
    receipt_path: Path,
    expected_manifest_sha256: str,
    receipt_core: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Validate the MANDATORY independent frozen V5 approval manifest file against its
    streaming SHA-256 digest and cross-verify EVERY bound field with the receipt.
    Rejects symlinks strictly BEFORE any path resolution.
    """
    mp = Path(manifest_path)
    try:
        st = os.lstat(str(mp))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_FOUND:{mp}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_REGULAR_FILE:{mp}")
    if st.st_size <= 0 or st.st_size > 1_048_576:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_INVALID_SIZE:{st.st_size}")

    if os.path.samefile(str(receipt_path), str(mp)):
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_MUST_BE_DISTINCT_FILE_FROM_RECEIPT:{mp}"
        )

    actual_sha = sha256_file(mp)
    if actual_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_SHA_MISMATCH:actual={actual_sha},expected={expected_manifest_sha256}"
        )

    mdoc = load_json_strict(mp)
    if not isinstance(mdoc, dict):
        raise RuntimeError("ERR_APPROVAL_MANIFEST_NOT_OBJECT")
    if mdoc.get("schema") != APPROVAL_MANIFEST_SCHEMA:
        raise RuntimeError(
            f"ERR_APPROVAL_MANIFEST_SCHEMA_MISMATCH:got={mdoc.get('schema')!r},expected={APPROVAL_MANIFEST_SCHEMA!r}"
        )
    approved_by = mdoc.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise RuntimeError("ERR_APPROVAL_MANIFEST_MISSING_APPROVED_BY")

    try:
        manifest_core = compute_approval_manifest_core_v5(mdoc)
    except Exception as exc:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_MISSING_OR_BAD_FIELD:{exc}") from exc

    for key, exp_val in receipt_core.items():
        if manifest_core.get(key) != exp_val:
            raise RuntimeError(
                f"ERR_APPROVAL_MANIFEST_FIELD_MISMATCH:{key}:"
                f"manifest={manifest_core.get(key)!r},receipt={exp_val!r}"
            )
    return {
        "approval_manifest_path": str(mp.resolve()),
        "approval_manifest_sha256": actual_sha,
        "approved_by": approved_by.strip(),
        "independent_manifest_file_verified": True,
    }


def validate_gpu_authorization_receipt_v5(
    receipt_path: Optional[Path],
    *,
    worker_path: Path = Path(__file__).resolve(),
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
    gate0_test_path: Path = DEFAULT_GATE0_TEST_PATH,
    approval_manifest_path: Optional[Path] = None,
    expected_run_id: Optional[str] = None,
    expected_output_dir: Optional[Path] = None,
    expected_ledger_dir: Optional[Path] = None,
    expected_lock_path: Optional[Path] = None,
    check_installed_runtime_versions: bool = True,
) -> Dict[str, Any]:
    """
    Fail-closed cryptographic validation of V5 GPU authorization receipt
    (`phase7_stage1a_h800_sentinel_gpu_authorization_v5`) AND MANDATORY independent
    frozen 4-file approval manifest (`phase7_stage1a_h800_sentinel_approval_manifest_v5`).
    ZERO fallback path; `independent_manifest_file_verified` is ALWAYS `True`.
    Pure-stdlib (NEVER imports `torch` or `numpy`).
    """
    if receipt_path is None:
        raise RuntimeError(
            "ERR_GPU_LIVE_MISSING_AUTH_RECEIPT:"
            " --mode gpu-live is strictly unauthorized without --authorization-receipt"
        )
    if approval_manifest_path is None:
        raise RuntimeError(
            "ERR_GPU_LIVE_MISSING_APPROVAL_MANIFEST:"
            " --mode gpu-live strictly requires --approval-manifest"
        )

    raw_path = Path(receipt_path)
    try:
        st = os.lstat(str(raw_path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_NOT_FOUND:{raw_path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_NOT_REGULAR_FILE:{raw_path}")
    if st.st_size <= 0 or st.st_size > 1_048_576:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_SIZE:{st.st_size}")

    raw_manifest_path = Path(approval_manifest_path)
    try:
        mst = os.lstat(str(raw_manifest_path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_FOUND:{raw_manifest_path}") from exc
    if stat.S_ISLNK(mst.st_mode) or not stat.S_ISREG(mst.st_mode):
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_REGULAR_FILE:{raw_manifest_path}")
    if mst.st_size <= 0 or mst.st_size > 1_048_576:
        raise RuntimeError(f"ERR_APPROVAL_MANIFEST_INVALID_SIZE:{mst.st_size}")

    doc = load_json_strict(raw_path)
    if not isinstance(doc, dict):
        raise RuntimeError("ERR_AUTH_RECEIPT_NOT_OBJECT")
    if doc.get("schema") != AUTH_RECEIPT_SCHEMA:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_SCHEMA_MISMATCH:got={doc.get('schema')!r},expected={AUTH_RECEIPT_SCHEMA!r}"
        )
    run_id = doc.get("run_id")
    if not is_clean_run_id(run_id):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_RUN_ID:{run_id!r}")
    if expected_run_id is not None and run_id != expected_run_id:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_RUN_ID_MISMATCH:receipt={run_id!r},expected={expected_run_id!r}"
        )
    if not is_git_commit_40hex(doc.get("approved_git_commit")):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_GIT_COMMIT:{doc.get('approved_git_commit')!r}"
        )
    authorized_by = doc.get("authorized_by")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_AUTHORIZED_BY")
    if doc.get("authorization_status") != AUTH_STATUS_REQUIRED:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_STATUS_DENIED:{doc.get('authorization_status')!r}"
        )
    if doc.get("synthetic_only_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_SYNTHETIC_ONLY_NOT_CONFIRMED")
    if doc.get("zero_real_pdb_access_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_ZERO_REAL_PDB_NOT_CONFIRMED")

    manifest_sha = doc.get("approval_manifest_sha256")
    if not is_sha256_hex(manifest_sha):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_APPROVAL_MANIFEST_SHA:{manifest_sha!r}")

    # Worker UID/GID exact binding
    w_uid = doc.get("worker_uid")
    w_gid = doc.get("worker_gid")
    if isinstance(w_uid, bool) or w_uid != NOBODY_UID:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_WORKER_UID:{w_uid!r}")
    if isinstance(w_gid, bool) or w_gid != NOBODY_GID:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_WORKER_GID:{w_gid!r}")

    # Exact integer-byte memory, post-cleanup context floor, zero drift, & timeout limits
    try:
        max_inc_b = require_nonneg_int(doc.get("max_incremental_bytes"), "max_incremental_bytes")
        min_free_b = require_nonneg_int(doc.get("min_free_bytes"), "min_free_bytes")
        margin_b = require_nonneg_int(doc.get("safety_margin_bytes"), "safety_margin_bytes")
        max_ctx_b = require_nonneg_int(
            doc.get("max_post_cleanup_context_bytes"), "max_post_cleanup_context_bytes"
        )
        drift_tol_b = require_nonneg_int(
            doc.get("external_drift_tolerance_bytes"), "external_drift_tolerance_bytes"
        )
        timeout_s = require_nonneg_int(doc.get("timeout_s"), "timeout_s")
    except ValueError as exc:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_INT_LIMIT:{exc}") from exc

    if max_inc_b <= 0 or max_inc_b > MAX_INCREMENTAL_BYTES:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_MAX_INCREMENTAL_BYTES:{max_inc_b}")
    if min_free_b < MIN_FREE_BYTES:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_MIN_FREE_BYTES:{min_free_b}")
    if margin_b < DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_SAFETY_MARGIN_BYTES:{margin_b}")
    if max_ctx_b > DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_MAX_POST_CLEANUP_CONTEXT_BYTES:{max_ctx_b}"
        )
    if drift_tol_b != 0:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_NONZERO_EXTERNAL_DRIFT_TOLERANCE:{drift_tol_b}"
        )
    if timeout_s < 1 or timeout_s > 7200:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_TIMEOUT_S:{timeout_s}")

    # Exact interpreter realpath + runtime dependency version bindings
    py_rp = doc.get("protenix_py_realpath")
    if not isinstance(py_rp, str) or not py_rp.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_PROTENIX_PY_REALPATH")
    if os.path.realpath(py_rp) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_PROTENIX_PY_MISMATCH:receipt={py_rp!r},expected={os.path.realpath(PROTENIX_PY)!r}"
        )
    if os.path.realpath(sys.executable) != os.path.realpath(PROTENIX_PY):
        raise RuntimeError(
            f"ERR_INTERPRETER_MISMATCH:actual={sys.executable!r},expected={PROTENIX_PY!r}"
        )

    exp_torch_ver = doc.get("expected_torch_version")
    exp_numpy_ver = doc.get("expected_numpy_version")
    if not isinstance(exp_torch_ver, str) or not exp_torch_ver.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_EXPECTED_TORCH_VERSION")
    if not isinstance(exp_numpy_ver, str) or not exp_numpy_ver.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_EXPECTED_NUMPY_VERSION")
    exp_torch_ver = exp_torch_ver.strip()
    exp_numpy_ver = exp_numpy_ver.strip()

    if check_installed_runtime_versions:
        installed = query_installed_runtime_versions_stdlib()
        if installed["torch_version"] != exp_torch_ver:
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_TORCH_VERSION_MISMATCH:"
                f"installed={installed['torch_version']!r},receipt={exp_torch_ver!r}"
            )
        if installed["numpy_version"] != exp_numpy_ver:
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_NUMPY_VERSION_MISMATCH:"
                f"installed={installed['numpy_version']!r},receipt={exp_numpy_ver!r}"
            )

    # Exact asset SHA-256 bindings
    ckpt_sha = doc.get("protenix_v2_ckpt_sha256")
    cif_sha = doc.get("components_cif_sha256")
    if not is_sha256_hex(ckpt_sha) or ckpt_sha != EXPECTED_PROTENIX_V2_SHA256:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_CKPT_SHA_MISMATCH:{ckpt_sha!r}")
    if not is_sha256_hex(cif_sha) or cif_sha != EXPECTED_COMPONENTS_CIF_SHA256:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_CIF_SHA_MISMATCH:{cif_sha!r}")

    # Exact 5-cell feature SHA-256 bindings
    feat_shas = doc.get("expected_5cell_feature_sha256s")
    if not isinstance(feat_shas, dict) or set(feat_shas.keys()) != set(SYNTHETIC_CELL_IDS):
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_INVALID_5CELL_FEATURE_KEYS:"
            f"{None if not isinstance(feat_shas, dict) else sorted(feat_shas.keys())}"
        )
    for cid in SYNTHETIC_CELL_IDS:
        if not is_sha256_hex(feat_shas[cid]):
            raise RuntimeError(f"ERR_AUTH_RECEIPT_BAD_CELL_FEATURE_SHA:{cid}={feat_shas[cid]!r}")

    # MANDATORY non-null expected_gpu_uuid!
    exp_gpu_uuid_raw = doc.get("expected_gpu_uuid")
    if exp_gpu_uuid_raw is None or not isinstance(exp_gpu_uuid_raw, str) or not exp_gpu_uuid_raw.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_EXPECTED_GPU_UUID")
    if not exp_gpu_uuid_raw.strip().upper().startswith("GPU-"):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_BAD_GPU_UUID:{exp_gpu_uuid_raw!r}")
    try:
        exp_gpu_uuid = normalize_gpu_uuid(exp_gpu_uuid_raw)
    except ValueError as exc:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_BAD_GPU_UUID:{exc}") from exc

    # Required absolute path bindings
    for pkey in ("fixed_lock_path", "output_dir", "ledger_dir"):
        pval = doc.get(pkey)
        if not isinstance(pval, str) or not pval.startswith("/"):
            raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_PATH:{pkey}={pval!r}")

    if expected_lock_path is not None:
        if Path(doc["fixed_lock_path"]).resolve() != Path(expected_lock_path).resolve():
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_LOCK_PATH_MISMATCH:"
                f"receipt={doc['fixed_lock_path']!r},expected={str(expected_lock_path)!r}"
            )
    if expected_output_dir is not None:
        if Path(doc["output_dir"]).resolve() != Path(expected_output_dir).resolve():
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_OUTPUT_DIR_MISMATCH:"
                f"receipt={doc['output_dir']!r},expected={str(expected_output_dir)!r}"
            )
    if expected_ledger_dir is not None:
        if Path(doc["ledger_dir"]).resolve() != Path(expected_ledger_dir).resolve():
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_LEDGER_DIR_MISMATCH:"
                f"receipt={doc['ledger_dir']!r},expected={str(expected_ledger_dir)!r}"
            )

    # Cryptographic file SHA-256 bindings against ALL 4 live V5 package files
    bindings = (
        ("worker_sha256", Path(worker_path)),
        ("controller_sha256", Path(controller_path)),
        ("spec_sha256", Path(spec_path)),
        ("gate0_test_sha256", Path(gate0_test_path)),
    )
    verified_hashes: Dict[str, str] = {}
    for key, target_path in bindings:
        expected_hex = doc.get(key)
        if not is_sha256_hex(expected_hex):
            raise RuntimeError(f"ERR_AUTH_RECEIPT_BAD_SHA_FIELD:{key}={expected_hex!r}")
        if not target_path.is_file():
            raise RuntimeError(f"ERR_AUTH_BOUND_FILE_MISSING:{key}:{target_path}")
        actual_hex = sha256_file(target_path)
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_SHA_MISMATCH:{key}:actual={actual_hex},receipt={expected_hex}"
            )
        verified_hashes[key] = actual_hex

    # Mandatory independent frozen approval manifest verification (ZERO fallback path!)
    doc_manifest_path_raw = doc.get("approval_manifest_path")
    if doc_manifest_path_raw is not None:
        if not isinstance(doc_manifest_path_raw, str) or not doc_manifest_path_raw.startswith("/"):
            raise RuntimeError(
                f"ERR_AUTH_RECEIPT_INVALID_APPROVAL_MANIFEST_PATH:{doc_manifest_path_raw!r}"
            )
        doc_mp = Path(doc_manifest_path_raw)
        try:
            doc_mst = os.lstat(str(doc_mp))
        except FileNotFoundError as exc:
            raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_FOUND:{doc_mp}") from exc
        if stat.S_ISLNK(doc_mst.st_mode) or not stat.S_ISREG(doc_mst.st_mode):
            raise RuntimeError(f"ERR_APPROVAL_MANIFEST_NOT_REGULAR_FILE:{doc_mp}")
        if not os.path.samefile(str(raw_manifest_path), str(doc_mp)):
            raise RuntimeError(
                f"ERR_APPROVAL_MANIFEST_PATH_MISMATCH:"
                f"cli={str(raw_manifest_path)!r},receipt={doc_manifest_path_raw!r}"
            )

    receipt_core = compute_approval_manifest_core_v5(doc)
    manifest_info = _validate_approval_manifest_file_v5(
        raw_manifest_path,
        receipt_path=raw_path,
        expected_manifest_sha256=manifest_sha,
        receipt_core=receipt_core,
    )

    return {
        "receipt_path": str(raw_path.resolve()),
        "receipt_sha256": sha256_file(raw_path),
        "schema": AUTH_RECEIPT_SCHEMA,
        "run_id": run_id,
        "approved_git_commit": doc["approved_git_commit"],
        "authorized_by": authorized_by.strip(),
        "authorization_status": AUTH_STATUS_REQUIRED,
        "approval_manifest_sha256": manifest_sha,
        "approval_manifest_verification": manifest_info,
        "worker_uid": NOBODY_UID,
        "worker_gid": NOBODY_GID,
        "max_incremental_bytes": max_inc_b,
        "min_free_bytes": min_free_b,
        "safety_margin_bytes": margin_b,
        "max_post_cleanup_context_bytes": max_ctx_b,
        "external_drift_tolerance_bytes": drift_tol_b,
        "timeout_s": timeout_s,
        "expected_gpu_uuid": exp_gpu_uuid,
        "fixed_lock_path": str(Path(doc["fixed_lock_path"]).resolve()),
        "output_dir": str(Path(doc["output_dir"]).resolve()),
        "ledger_dir": str(Path(doc["ledger_dir"]).resolve()),
        "protenix_py_realpath": os.path.realpath(py_rp),
        "expected_torch_version": exp_torch_ver,
        "expected_numpy_version": exp_numpy_ver,
        "protenix_v2_ckpt_sha256": ckpt_sha,
        "components_cif_sha256": cif_sha,
        "expected_5cell_feature_sha256s": dict(feat_shas),
        "verified_hashes": verified_hashes,
    }


# ============================================================================
# Pure FP32 Determinism Lock & Self-Contained Protenix-v2 Config Builder
# ============================================================================


def lock_fp32_deterministic() -> Dict[str, Any]:
    """Enforce and verify pure FP32 deterministic CUDA/PyTorch execution (TF32 OFF, Math SDPA)."""
    torch = _import_torch()
    if os.environ.get("LAYERNORM_TYPE") != "torch":
        raise NumericOrIntegrityError(
            f"ERR_LAYERNORM_TYPE_NOT_TORCH:{os.environ.get('LAYERNORM_TYPE')!r}"
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise NumericOrIntegrityError(
            f"ERR_CUBLAS_WORKSPACE_CONFIG:{os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise NumericOrIntegrityError(
            f"ERR_NVIDIA_TF32_OVERRIDE:{os.environ.get('NVIDIA_TF32_OVERRIDE')!r}"
        )

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return verify_fp32_deterministic_state()


def verify_fp32_deterministic_state() -> Dict[str, Any]:
    """Verify every pure-FP32 deterministic PyTorch/CUDA flag without using `assert`."""
    torch = _import_torch()
    cuda_bk = torch.backends.cuda
    checks = {
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "autocast_disabled": not bool(torch.is_autocast_enabled()),
        "matmul_tf32_off": not bool(cuda_bk.matmul.allow_tf32),
        "cudnn_tf32_off": not bool(torch.backends.cudnn.allow_tf32),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark_off": not bool(torch.backends.cudnn.benchmark),
        "math_sdp_on": bool(cuda_bk.math_sdp_enabled()),
        "flash_sdp_off": not bool(cuda_bk.flash_sdp_enabled()),
        "mem_efficient_sdp_off": not bool(cuda_bk.mem_efficient_sdp_enabled()),
        "cudnn_sdp_off": not bool(cuda_bk.cudnn_sdp_enabled()),
        "float32_matmul_precision_highest": torch.get_float32_matmul_precision() == "highest",
        "layernorm_type_torch": os.environ.get("LAYERNORM_TYPE") == "torch",
        "cublas_workspace_4096_8": os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "nvidia_tf32_override_0": os.environ.get("NVIDIA_TF32_OVERRIDE") == "0",
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise NumericOrIntegrityError(f"ERR_FP32_DETERMINISTIC_LOCK_FAILED:{failed}")
    return checks


def _ensure_protenix_on_sys_path() -> None:
    p_str = str(PROTENIX_DIR)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)


def _deep_update(dst: Dict[str, Any], src: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, Mapping) and k in dst and isinstance(dst[k], dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def build_locked_protenix_v2_config() -> Tuple[Any, Dict[str, Any]]:
    """
    Build unmodified `Protenix` v2 configuration matching BOTH Track A (Card #9) & Track B (B1).
    Uses ONLY official `Protenix/configs/` with zero `ash_proj/` dependency.
    """
    _ensure_protenix_on_sys_path()
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config.config import parse_configs

    merged_raw: Dict[str, Any] = {
        **copy.deepcopy(configs_base),
        "data": copy.deepcopy(data_configs),
        **copy.deepcopy(inference_configs),
    }
    _deep_update(merged_raw, model_configs["protenix-v2"])
    cfg = parse_configs(configs=merged_raw, arg_str=None, fill_required_with_null=True)

    cfg.model_name = "protenix-v2"
    cfg.dtype = "fp32"
    cfg.enable_tf32 = False
    cfg.enable_efficient_fusion = False
    cfg.enable_diffusion_shared_vars_cache = True
    cfg.triangle_multiplicative = "torch"
    cfg.triangle_attention = "torch"
    cfg.skip_amp.sample_diffusion = True
    cfg.skip_amp.confidence_head = True
    cfg.skip_amp.sample_diffusion_training = True
    cfg.skip_amp.loss = True
    cfg.model.N_cycle = POOL_N_CYCLE
    cfg.model.N_model_seed = 1
    cfg.sample_diffusion.N_step = POOL_DIFF_N_STEP
    cfg.sample_diffusion.N_sample = POOL_DIFF_N_SAMPLE_PER_BATCH
    cfg.sample_diffusion.guidance.enable = False
    cfg.infer_setting.dynamic_chunk_size = False
    cfg.infer_setting.chunk_size = None
    cfg.infer_setting.sample_diffusion_chunk_size = POOL_DIFF_N_SAMPLE_PER_BATCH
    cfg.use_template = False
    cfg.use_rna_msa = False
    cfg.use_msa = True
    cfg.msa_pair_as_unpair = True
    cfg.need_atom_confidence = True
    cfg.load_strict = True
    cfg.train_confidence_only = False
    cfg.mc_dropout_apply_rate = 0.0

    checks = {
        "model_name": cfg.model_name == "protenix-v2",
        "c_z_256": int(cfg.c_z) == 256,
        "dtype_fp32": cfg.dtype == "fp32",
        "enable_tf32_false": cfg.enable_tf32 is False,
        "enable_efficient_fusion_false": cfg.enable_efficient_fusion is False,
        "enable_diffusion_shared_vars_cache_true": cfg.enable_diffusion_shared_vars_cache is True,
        "triangle_multiplicative_torch": cfg.triangle_multiplicative == "torch",
        "triangle_attention_torch": cfg.triangle_attention == "torch",
        "n_cycle_10": int(cfg.model.N_cycle) == 10,
        "n_step_200": int(cfg.sample_diffusion.N_step) == 200,
        "n_sample_per_batch_5": int(cfg.sample_diffusion.N_sample) == 5,
        "guidance_disabled": cfg.sample_diffusion.guidance.enable is False,
        "use_template_false": cfg.use_template is False,
        "use_rna_msa_false": cfg.use_rna_msa is False,
        "use_msa_true": cfg.use_msa is True,
        "msa_pair_as_unpair_true": cfg.msa_pair_as_unpair is True,
        "need_atom_confidence_true": cfg.need_atom_confidence is True,
        "template_n_blocks_2": int(cfg.model.template_embedder.n_blocks) == 2,
        "msa_c_m_128": int(cfg.model.msa_module.c_m) == 128,
        "pairformer_n_blocks_48": int(cfg.model.pairformer.n_blocks) == 48,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise NumericOrIntegrityError(f"ERR_LOCKED_PROTENIX_CONFIG_MISMATCH:{failed}")

    summary = {
        "model_name": str(cfg.model_name),
        "c_z": int(cfg.c_z),
        "c_m": int(cfg.model.msa_module.c_m),
        "pairformer_n_blocks": int(cfg.model.pairformer.n_blocks),
        "template_n_blocks": int(cfg.model.template_embedder.n_blocks),
        "dtype": str(cfg.dtype),
        "enable_tf32": bool(cfg.enable_tf32),
        "enable_efficient_fusion": bool(cfg.enable_efficient_fusion),
        "enable_diffusion_shared_vars_cache": bool(cfg.enable_diffusion_shared_vars_cache),
        "triangle_multiplicative": str(cfg.triangle_multiplicative),
        "triangle_attention": str(cfg.triangle_attention),
        "N_cycle": int(cfg.model.N_cycle),
        "diffusion_batches": POOL_DIFF_BATCHES,
        "N_sample_per_batch": int(cfg.sample_diffusion.N_sample),
        "total_decoys": POOL_TOTAL_DECOYS,
        "N_step": int(cfg.sample_diffusion.N_step),
        "chunk_size_rule": "128 if n_tokens > 700 else None",
        "use_template": bool(cfg.use_template),
        "use_rna_msa": bool(cfg.use_rna_msa),
        "use_msa": bool(cfg.use_msa),
        "msa_pair_as_unpair": bool(cfg.msa_pair_as_unpair),
        "need_atom_confidence": bool(cfg.need_atom_confidence),
        "hpolish": "OFF",
        "all_config_checks_passed": True,
    }
    return cfg, summary


# ============================================================================
# Real Protenix CPU Featurization of Synthetic RNP Cells
# ============================================================================


def prewarm_ccd_cache() -> float:
    """Load CCD CIF & RDKit mol pickle once per process so per-cell featurize_s is clean."""
    _ensure_protenix_on_sys_path()
    t0 = time.perf_counter()
    from protenix.data.core.ccd import biotite_load_ccd_cif, get_component_rdkit_mol

    ccd_cif = biotite_load_ccd_cif()
    ala_mol = get_component_rdkit_mol("ALA")
    if len(ccd_cif) == 0 or ala_mol is None:
        raise NumericOrIntegrityError("ERR_CCD_PREWARM_FAILED")
    return round(time.perf_counter() - t0, 4)


def featurize_synthetic_cell(
    cell: SyntheticCellSpec,
    work_dir: Path,
    *,
    feature_seed: int = FEATURE_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build deterministic synthetic RNP sequences + A3M and run unmodified Protenix featurization.
    """
    torch = _import_torch()
    _ensure_protenix_on_sys_path()
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import dict_to_tensor

    prot_seq = generate_synthetic_protein_seq(cell.cell_id, cell.n_protein_aa)
    rna_seq = generate_synthetic_rna_seq(cell.cell_id, cell.n_rna_nt)
    a3m_text = generate_synthetic_protein_a3m(cell.cell_id, prot_seq, cell.msa_a3m_rows)

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    a3m_path = work_dir / f"{cell.cell_id}_unpaired.a3m"
    a3m_path.write_text(a3m_text, encoding="utf-8")

    seed_everything(feature_seed, deterministic=True)

    sample_dict = {
        "name": cell.cell_id,
        "sequences": [
            {
                "proteinChain": {
                    "sequence": prot_seq,
                    "count": 1,
                    "unpairedMsaPath": str(a3m_path),
                    "pairedMsaPath": "",
                }
            },
            {
                "rnaSequence": {
                    "sequence": rna_seq,
                    "count": 1,
                }
            },
        ],
    }

    s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
    feat_dict, atom_array, _token_array = s2f.get_feature_dict()
    feat_dict["distogram_rep_atom_mask"] = torch.Tensor(
        atom_array.distogram_rep_atom_mask
    ).long()

    msa_feat = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample_dict["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=False,
    )
    feat_dict.update(dict_to_tensor(msa_feat))
    feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
    feat = data_type_transform(feat_or_label_dict=feat_dict)

    n_tokens = int(feat["token_index"].shape[0])
    n_atoms = int(feat["atom_to_token_idx"].shape[0])
    n_msa_rows = int(feat["msa"].shape[0])
    prot_unpaired = int(msa_feat["prot_unpaired_num_alignments"])
    prot_paired = int(msa_feat["prot_paired_num_alignments"])
    rna_unpaired = int(msa_feat["rna_unpaired_num_alignments"])
    chunk_size = compute_chunk_size(n_tokens)

    if n_tokens != cell.n_tokens:
        raise NumericOrIntegrityError(
            f"ERR_FEAT_N_TOKENS_MISMATCH:{cell.cell_id}:got={n_tokens},expected={cell.n_tokens}"
        )
    if chunk_size != cell.expected_chunk_size:
        raise NumericOrIntegrityError(
            f"ERR_FEAT_CHUNK_SIZE_MISMATCH:{cell.cell_id}:got={chunk_size},expected={cell.expected_chunk_size}"
        )
    if prot_unpaired != cell.msa_a3m_rows:
        raise NumericOrIntegrityError(
            f"ERR_FEAT_PROT_UNPAIRED_MISMATCH:{cell.cell_id}:"
            f"got={prot_unpaired},expected={cell.msa_a3m_rows}"
        )
    if n_msa_rows < cell.msa_a3m_rows:
        raise NumericOrIntegrityError(
            f"ERR_FEAT_N_MSA_ROWS_TOO_SMALL:{cell.cell_id}:"
            f"got={n_msa_rows},min_expected={cell.msa_a3m_rows}"
        )
    if rna_unpaired != 1:
        raise NumericOrIntegrityError(
            f"ERR_FEAT_RNA_MSA_NOT_DISABLED:{cell.cell_id}:rna_unpaired={rna_unpaired}"
        )

    all_finite = True
    h = hashlib.sha256()
    for k in sorted(feat.keys()):
        v = feat[k]
        if torch.is_tensor(v):
            if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                all_finite = False
            h.update(k.encode("utf-8"))
            h.update(str(tuple(v.shape)).encode("ascii"))
            h.update(str(v.dtype).encode("ascii"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    if not all_finite:
        raise NumericOrIntegrityError(f"ERR_FEAT_NONFINITE_TENSOR:{cell.cell_id}")

    n_protein_atoms = int(feat["is_protein"].bool().sum().item())
    n_rna_atoms = int(feat["is_rna"].bool().sum().item())

    summary = {
        "cell_id": cell.cell_id,
        "n_tokens": n_tokens,
        "n_protein_aa": cell.n_protein_aa,
        "n_rna_nt": cell.n_rna_nt,
        "n_atoms": n_atoms,
        "n_protein_atoms": n_protein_atoms,
        "n_rna_atoms": n_rna_atoms,
        "atoms_per_token": round(n_atoms / float(n_tokens), 4),
        "a3m_unique_rows": cell.msa_a3m_rows,
        "prot_unpaired_num_alignments": prot_unpaired,
        "prot_paired_num_alignments": prot_paired,
        "rna_unpaired_num_alignments": rna_unpaired,
        "n_msa_rows": n_msa_rows,
        "chunk_size": chunk_size,
        "protein_seq_sha256": sha256_bytes(prot_seq.encode("ascii")),
        "rna_seq_sha256": sha256_bytes(rna_seq.encode("ascii")),
        "a3m_sha256": sha256_bytes(a3m_text.encode("ascii")),
        "msa_tensor_sha256": sha256_tensor(feat["msa"]),
        "unified_feature_sha256": h.hexdigest(),
        "all_features_finite": True,
    }
    return feat, summary


# ============================================================================
# Zero-Extrapolation Safe Operating Envelope & Discrete Wall-Clock Projections
# ============================================================================


def compute_safe_envelope_and_projections_v5(
    *,
    cell_runtime_records: Sequence[Dict[str, Any]],
    cells_dispatched: int,
    first_failure_reason: Optional[str],
    first_failure_cell_id: Optional[str],
    first_failure_stage: Optional[str],
    cleanup_failure_reasons: Sequence[str],
    last_completed_cell_id: Optional[str],
    all_checks_non_interference_ok: bool,
    all_self_attribution_ok: bool,
    cleanup_verified_ok: bool,
    initial_monitor_gate: Optional[Dict[str, Any]],
    monitor_summary: Optional[Dict[str, Any]],
    job_high_water: Dict[str, Any],
    effective_cap_bytes: Optional[int],
    hard_incremental_cap_bytes: Optional[int],
    min_free_bytes: int,
    expected_cell_ids: Sequence[str] = SYNTHETIC_CELL_IDS,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute strict zero-extrapolation verdict, discrete-cell envelope, and projections.

    Hard V5 rules (`Codex #1 §467.2` + `§465.2 #1-#2` + V3 invariants):
    - NEVER claims `all_5_cells_passed = True` when ANY cell, initial monitor gate,
      foreground or active-phase background self-attribution, coexistence, cleanup,
      monitor exit/per-phase coverage, or high-water check failed.
    - Reports strictly `observed_completed_cells` (only discrete cells that passed cleanly
      BEFORE the first failure; `[]` if Cell 1 failed or pre-load gate failed!).
    - ALWAYS sets `continuous_upper_bound_claimed = False` and
      `extrapolation_across_failure_forbidden = True`.
    - ONLY emits `wallclock_projections` for cleanly verified discrete cells BEFORE failure.
    """
    observed_completed_records: List[Dict[str, Any]] = []
    failed_cell_ids: List[str] = []
    not_run_cell_ids: List[str] = []
    stopped = False

    for rec in cell_runtime_records:
        cid = str(rec["cell_id"])
        st = rec.get("status")
        if st == STATUS_NOT_RUN:
            not_run_cell_ids.append(cid)
            stopped = True
        elif (
            not stopped
            and st == STATUS_PASS_WITHIN_CAP_BYTES
            and rec.get("all_outputs_finite") is True
            and rec.get("gpu_occupier_non_interference_ok", False) is True
        ):
            observed_completed_records.append(rec)
        else:
            failed_cell_ids.append(cid)
            stopped = True

    observed_completed_ids = [str(r["cell_id"]) for r in observed_completed_records]

    init_gate_ok = bool(
        isinstance(initial_monitor_gate, dict)
        and initial_monitor_gate.get("checked_before_model_load") is True
        and initial_monitor_gate.get("gate_passed") is True
    )

    mon_clean = False
    if isinstance(monitor_summary, dict):
        vsc = monitor_summary.get("valid_sample_count")
        pre_cnt = monitor_summary.get("pre_load_sample_count")
        act_cnt = monitor_summary.get("active_phase_sample_count")
        post_cnt = monitor_summary.get("post_cleanup_sample_count")
        miss_cnt = monitor_summary.get("active_self_missing_count")
        err_cnt = monitor_summary.get("telemetry_error_count")
        counts_int = (
            all(isinstance(x, int) and not isinstance(x, bool) for x in (vsc, pre_cnt, act_cnt, post_cnt, miss_cnt, err_cnt))
        )
        mon_clean = (
            counts_int
            and monitor_summary.get("monitor_thread_started") is True
            and monitor_summary.get("monitor_thread_exited_cleanly") is True
            and monitor_summary.get("discrete_polling_samples_not_continuous_peak") is True
            and monitor_summary.get("initial_sample_received") is True
            and monitor_summary.get("initial_sample_timed_out") is False
            and pre_cnt >= 1
            and act_cnt >= 1
            and post_cnt >= 1
            and miss_cnt == 0
            and err_cnt == 0
            and vsc >= 2
            and vsc >= pre_cnt + act_cnt + post_cnt
            and bool(monitor_summary.get("first_valid_sample_utc"))
            and bool(monitor_summary.get("last_valid_sample_utc"))
            and monitor_summary.get("violation") is None
            and monitor_summary.get("external_violation") is None
            and monitor_summary.get("vram_violation") is None
            and monitor_summary.get("monitor_telemetry_error") is None
            and (
                effective_cap_bytes is None
                or monitor_summary.get("effective_cap_bytes") == effective_cap_bytes
            )
            and (
                hard_incremental_cap_bytes is None
                or monitor_summary.get("hard_incremental_cap_bytes") == hard_incremental_cap_bytes
            )
        )

    hw_clean = True
    if effective_cap_bytes is not None:
        if int(job_high_water.get("job_peak_reserved_bytes", 0)) > effective_cap_bytes:
            hw_clean = False
        if int(job_high_water.get("job_peak_self_smi_bytes", 0)) > effective_cap_bytes:
            hw_clean = False
        if int(job_high_water.get("job_peak_total_incremental_bytes", 0)) > effective_cap_bytes:
            hw_clean = False
    if hard_incremental_cap_bytes is not None:
        if (
            int(job_high_water.get("job_peak_total_incremental_bytes", 0))
            > hard_incremental_cap_bytes
        ):
            hw_clean = False
    hw_min_free = job_high_water.get("job_min_free_bytes")
    if hw_min_free is None or int(hw_min_free) < min_free_bytes:
        hw_clean = False

    all_passed = (
        first_failure_reason is None
        and len(cleanup_failure_reasons) == 0
        and cleanup_verified_ok is True
        and init_gate_ok is True
        and cells_dispatched == len(expected_cell_ids)
        and observed_completed_ids == list(expected_cell_ids)
        and len(failed_cell_ids) == 0
        and len(not_run_cell_ids) == 0
        and all_checks_non_interference_ok is True
        and all_self_attribution_ok is True
        and mon_clean is True
        and hw_clean is True
    )
    verdict = "PASS" if all_passed else "FAILED"

    max_obs_tokens = max(
        (int(r["n_tokens"]) for r in observed_completed_records), default=0
    )

    envelope = {
        "sentinel_verdict": verdict,
        "all_5_cells_passed": all_passed,
        "n_cells_total": len(expected_cell_ids),
        "cells_dispatched": int(cells_dispatched),
        "n_cells_observed_completed": len(observed_completed_ids),
        "n_cells_failed": len(failed_cell_ids),
        "n_cells_not_run": len(not_run_cell_ids),
        "observed_completed_cells": observed_completed_ids,
        "failed_cell_ids": failed_cell_ids,
        "not_run_cell_ids": not_run_cell_ids,
        "first_failure_reason": first_failure_reason,
        "first_failure_cell_id": first_failure_cell_id,
        "first_failure_stage": first_failure_stage,
        "cleanup_failure_reasons": list(cleanup_failure_reasons),
        "cleanup_verified_ok": bool(cleanup_verified_ok),
        "initial_monitor_gate_passed": init_gate_ok,
        "last_completed_cell_id": last_completed_cell_id,
        "max_observed_completed_tokens": max_obs_tokens,
        "continuous_upper_bound_claimed": False,
        "extrapolation_across_failure_forbidden": True,
        "all_checks_non_interference_ok": bool(all_checks_non_interference_ok),
        "all_self_attribution_ok": bool(all_self_attribution_ok),
        "monitor_clean": mon_clean,
        "high_water_within_caps": hw_clean,
        "effective_cap_bytes": effective_cap_bytes,
        "hard_incremental_cap_bytes": hard_incremental_cap_bytes,
        "min_free_bytes": min_free_bytes,
    }

    per_tier_projections: List[Dict[str, Any]] = []
    for rec in observed_completed_records:
        total_s = float(rec["total_s"])
        per_tier_projections.append(
            {
                "cell_id": str(rec["cell_id"]),
                "observation_scope": "DISCRETE_VERIFIED_CELL_ONLY",
                "n_tokens": int(rec["n_tokens"]),
                "n_atoms": int(rec["n_atoms"]),
                "n_msa_rows": int(rec["n_msa_rows"]),
                "chunk_size": rec["chunk_size"],
                "pool_contract": "C10 + 2xS5/200 + ConfidenceHead (S=10)",
                "steady_state_s_per_target": round(total_s, 3),
                "track_a_card9_base_pool_20_targets_h": round((total_s * 20.0) / 3600.0, 3),
                "track_a_card9_base_pool_40_targets_h": round((total_s * 40.0) / 3600.0, 3),
                "track_b_b1_base_pool_40_targets_h": round((total_s * 40.0) / 3600.0, 3),
                "track_b_b1_base_pool_60_targets_h": round((total_s * 60.0) / 3600.0, 3),
            }
        )

    projections = {
        "scope": "DISCRETE_OBSERVED_CELLS_ONLY_NO_CONTINUOUS_INTERPOLATION",
        "continuous_interpolation_claimed": False,
        "extrapolation_across_failure_forbidden": True,
        "pool_contract": "C10 + 2xS5/200 + ConfidenceHead (S=10, need_atom_confidence=True, Hpolish=OFF)",
        "note": (
            "Discrete-cell steady-state observations ONLY for cleanly verified cells completed "
            "before any failure; zero continuous interpolation or extrapolation across failures."
        ),
        "per_tier_projections": per_tier_projections,
    }
    return envelope, projections


# ============================================================================
# Shared Injectable GPU Sentinel Core Loop (Live GPU + Gate 0 Anonymous Replay)
# ============================================================================


def _is_oom_exception(exc: BaseException) -> bool:
    if isinstance(exc, SimulatedCudaOomError):
        return True
    cls_name = type(exc).__name__
    if cls_name == "OutOfMemoryError":
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def _make_not_run_cell_record(
    cell: SyntheticCellSpec,
    *,
    first_failure_reason: Optional[str],
    first_failure_cell_id: Optional[str],
    first_failure_stage: Optional[str],
) -> Dict[str, Any]:
    origin = first_failure_cell_id or first_failure_stage or "pre_dispatch"
    return {
        "cell_id": cell.cell_id,
        "status": STATUS_NOT_RUN,
        "not_run_reason": f"STOPPED_AFTER_FIRST_ANOMALY:{origin}:{first_failure_reason}",
        "n_tokens": cell.n_tokens,
        "n_atoms": None,
        "n_msa_rows": None,
        "chunk_size": cell.expected_chunk_size,
        "featurize_s": None,
        "trunk_s": None,
        "diff_batch1_s": None,
        "diff_batch2_s": None,
        "conf_s": None,
        "total_s": None,
        "allocated_bytes": None,
        "reserved_bytes": None,
        "peak_reserved_bytes": None,
        "free_bytes": None,
        "total_bytes": None,
        "gpu_used_bytes": None,
        "self_smi_bytes": None,
        "total_incremental_used_bytes": None,
        "vram_breach_reasons": [],
        "breach_stage": None,
        "breach_reason": None,
        "stage_vram_checkpoints": {},
        "all_outputs_finite": None,
        "n_decoys_scored": 0,
        "ranking_score_min": None,
        "ranking_score_max": None,
        "gpu_occupier_non_interference_ok": None,
    }


def execute_gpu_sentinel_loop(
    *,
    matrix: Sequence[SyntheticCellSpec],
    self_pid: int,
    expected_gpu_uuid: Optional[str],
    max_incremental_bytes: int,
    min_free_bytes: int,
    safety_margin_bytes: int,
    min_required_model_headroom_bytes: int,
    external_drift_tolerance_bytes: int = DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
    max_post_cleanup_context_bytes: int = DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES,
    monitor_interval_s: float = DEFAULT_MONITOR_INTERVAL_S,
    initial_monitor_timeout_s: float = DEFAULT_INITIAL_MONITOR_TIMEOUT_S,
    monitor_stop_join_timeout_s: float = DEFAULT_MONITOR_STOP_JOIN_TIMEOUT_S,
    acquire_lock_fn: Callable[[], AbstractContextManager[Dict[str, Any]]],
    get_cuda_device_info_fn: Callable[[], Dict[str, Any]],
    query_smi_gpus_fn: Callable[[], List[Dict[str, Any]]],
    query_smi_telemetry_fn: Callable[[str], Dict[str, Any]],
    set_memory_fraction_fn: Callable[[float], None],
    load_model_fn: Callable[[], Tuple[Any, float]],
    read_cuda_mem_fn: Callable[[], Dict[str, int]],
    reset_peak_mem_fn: Callable[[], None],
    cleanup_cuda_fn: Callable[[], None],
    run_cell_fn: Callable[
        [
            SyntheticCellSpec,
            int,
            Any,
            Callable[[str], Dict[str, Any]],
        ],
        Tuple[Dict[str, Any], Dict[str, Any]],
    ],
    unload_model_fn: Optional[Callable[[Any], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the complete lock-first, stop-on-first-anomaly GPU sentinel V5 lifecycle.

    Both `--mode gpu-live` AND Gate 0 anonymous scalar/stub regression tests call this EXACT
    function. Enforces exact pre-load whole-GPU reconciliation and strictly non-increasing
    synchronized caps BEFORE `set_memory_fraction_fn` and `load_model_fn()` (`§467.2`),
    pre-load initial monitor sample verification gate (`§465.2 #1`), lifecycle-synchronized
    active-phase background monitor self-attribution (`§465.2 #2`), and complete wrapped
    cleanup/unload lifecycle auditing.
    """
    high_water = JobHighWaterLedger()
    lock_holder: Optional[Dict[str, Any]] = None
    device_identity: Optional[Dict[str, Any]] = None
    initial_smi: Optional[Dict[str, Any]] = None
    pre_load_baseline: Optional[Dict[str, Any]] = None
    admission: Optional[Dict[str, Any]] = None
    initial_monitor_gate: Optional[Dict[str, Any]] = None
    post_load_checkpoint: Optional[Dict[str, Any]] = None
    model_load_s: Optional[float] = None
    model_load_calls = 0
    model_loaded = False
    monitor_summary: Optional[Dict[str, Any]] = None
    post_cleanup_audit: Optional[Dict[str, Any]] = None

    cell_summaries: List[Dict[str, Any]] = []
    cell_runtime_records: List[Dict[str, Any]] = []
    coexistence_audits: List[Dict[str, Any]] = []
    cleanup_failure_reasons: List[str] = []
    unload_exception: Optional[str] = None
    final_cleanup_exception: Optional[str] = None

    cells_dispatched = 0
    first_failure_reason: Optional[str] = None
    first_failure_cell_id: Optional[str] = None
    first_failure_stage: Optional[str] = None
    first_failure_category: Optional[str] = None  # "RESOURCE_OR_COEXISTENCE" | "NUMERIC_OR_INTEGRITY"
    last_completed_cell_id: Optional[str] = None

    def _record_first_failure(
        reason: str,
        *,
        category: str,
        stage: str,
        cell_id: Optional[str] = None,
    ) -> None:
        nonlocal first_failure_reason, first_failure_cell_id, first_failure_stage, first_failure_category
        if first_failure_reason is None:
            first_failure_reason = str(reason)
            first_failure_cell_id = cell_id
            first_failure_stage = str(stage)
            first_failure_category = str(category)

    def _record_cleanup_failure(
        reason: str,
        *,
        stage: str,
        category: str = "RESOURCE_OR_COEXISTENCE",
        cell_id: Optional[str] = None,
    ) -> None:
        cleanup_failure_reasons.append(f"{stage}:{reason}")
        # Never overwrite an already-recorded primary failure; if none yet, promote to primary!
        _record_first_failure(reason, category=category, stage=stage, cell_id=cell_id)

    def _finalize() -> Dict[str, Any]:
        recorded_ids = {str(r["cell_id"]) for r in cell_runtime_records}
        for cell in matrix:
            if cell.cell_id not in recorded_ids:
                cell_runtime_records.append(
                    _make_not_run_cell_record(
                        cell,
                        first_failure_reason=first_failure_reason,
                        first_failure_cell_id=first_failure_cell_id,
                        first_failure_stage=first_failure_stage,
                    )
                )

        if monitor_summary is not None:
            high_water.merge_monitor_summary(monitor_summary)
        if post_cleanup_audit is not None:
            high_water.merge_post_cleanup_audit(post_cleanup_audit)
        hw_dict = high_water.to_dict()

        all_occ_ok = (
            all(bool(a.get("external_non_interference_ok")) for a in coexistence_audits)
            and (
                post_cleanup_audit is not None
                and bool(post_cleanup_audit.get("external_non_interference_ok"))
            )
            and (
                monitor_summary is None
                or monitor_summary.get("external_violation") is None
            )
        )
        all_self_attr_ok = (
            all(bool(a.get("self_attribution_ok")) for a in coexistence_audits)
            and (
                post_cleanup_audit is not None
                and bool(post_cleanup_audit.get("self_attribution_ok"))
            )
            and (
                monitor_summary is None
                or int(monitor_summary.get("active_self_missing_count", 0)) == 0
            )
        )
        zero_ext_drift_proven = bool(
            external_drift_tolerance_bytes == 0
            and all_occ_ok
            and all(bool(a.get("zero_external_drift_proven")) for a in coexistence_audits)
            and (
                post_cleanup_audit is not None
                and bool(post_cleanup_audit.get("zero_external_drift_proven"))
            )
        )
        cleanup_verified_ok = bool(
            post_cleanup_audit is not None
            and post_cleanup_audit.get("cleanup_verified_ok") is True
        )

        if admission is None:
            eff_cap = None
            hard_cap = None
        elif admission.get("synchronized_effective_cap_bytes") is not None:
            eff_cap = int(admission["synchronized_effective_cap_bytes"])
            hard_cap = int(admission["synchronized_hard_incremental_cap_bytes"])
        else:
            eff_cap = int(admission["effective_total_incremental_cap_bytes"])
            hard_cap = int(admission["hard_incremental_cap_bytes"])
        envelope, projections = compute_safe_envelope_and_projections_v5(
            cell_runtime_records=cell_runtime_records,
            cells_dispatched=cells_dispatched,
            first_failure_reason=first_failure_reason,
            first_failure_cell_id=first_failure_cell_id,
            first_failure_stage=first_failure_stage,
            cleanup_failure_reasons=cleanup_failure_reasons,
            last_completed_cell_id=last_completed_cell_id,
            all_checks_non_interference_ok=all_occ_ok,
            all_self_attribution_ok=all_self_attr_ok,
            cleanup_verified_ok=cleanup_verified_ok,
            initial_monitor_gate=initial_monitor_gate,
            monitor_summary=monitor_summary,
            job_high_water=hw_dict,
            effective_cap_bytes=eff_cap,
            hard_incremental_cap_bytes=hard_cap,
            min_free_bytes=min_free_bytes,
            expected_cell_ids=[c.cell_id for c in matrix],
        )

        verdict = envelope["sentinel_verdict"]
        if verdict == "PASS":
            exit_code = EXIT_OK
        elif first_failure_category == "NUMERIC_OR_INTEGRITY":
            exit_code = EXIT_NUMERIC_OR_INTEGRITY
        else:
            exit_code = EXIT_RESOURCE_COEXISTENCE_ADMISSION

        return {
            "sentinel_verdict": verdict,
            "exit_code": exit_code,
            "lock_holder": lock_holder,
            "device_identity": device_identity,
            "pre_load_baseline": pre_load_baseline,
            "admission": admission,
            "initial_monitor_gate": initial_monitor_gate,
            "post_load_checkpoint": post_load_checkpoint,
            "model_load_calls": model_load_calls,
            "model_loaded": model_loaded,
            "model_load_s": model_load_s,
            "cells_dispatched": cells_dispatched,
            "first_failure_reason": first_failure_reason,
            "first_failure_cell_id": first_failure_cell_id,
            "first_failure_stage": first_failure_stage,
            "first_failure_category": first_failure_category,
            "cleanup_failure_reasons": list(cleanup_failure_reasons),
            "unload_exception": unload_exception,
            "final_cleanup_exception": final_cleanup_exception,
            "last_completed_cell_id": last_completed_cell_id,
            "cell_summaries": cell_summaries,
            "per_cell_runtime_metrics": cell_runtime_records,
            "job_high_water_ledger": hw_dict,
            "background_monitor": monitor_summary,
            "external_coexistence_audit": {
                "external_drift_tolerance_bytes": int(external_drift_tolerance_bytes),
                "initial_snapshot": initial_smi,
                "checkpoint_audits": coexistence_audits,
                "all_checks_non_interference_ok": all_occ_ok,
                "all_self_attribution_ok": all_self_attr_ok,
                "zero_external_drift_proven": zero_ext_drift_proven,
            },
            "post_cleanup_audit": post_cleanup_audit,
            "safe_operating_envelope": envelope,
            "wallclock_projections": projections,
        }

    # STEP 1: Acquire fixed exclusive GPU lock FIRST (before ANY CUDA init or telemetry!)
    try:
        lock_cm = acquire_lock_fn()
        lock_holder = lock_cm.__enter__()
    except GpuLockBusyError:
        _record_first_failure(
            "GPU_LOCK_BUSY",
            category="RESOURCE_OR_COEXISTENCE",
            stage="gpu_lock_acquire",
        )
        return _finalize()
    except Exception as exc:
        _record_first_failure(
            f"GPU_LOCK_ACQUIRE_FAILED:{exc}",
            category="RESOURCE_OR_COEXISTENCE",
            stage="gpu_lock_acquire",
        )
        return _finalize()

    model: Any = None
    monitor: Optional[GpuTelemetryMonitor] = None
    verified_uuid: Optional[str] = None
    baseline_used_bytes = 0
    baseline_total_bytes = 0
    initial_apps: List[Dict[str, Any]] = []

    class _EarlyStop(Exception):
        """Internal control-flow signal so finally always completes before _finalize()."""

    try:
        # STEP 2: Single-H800 device & exact PyTorch <-> nvidia-smi UUID correspondence
        try:
            dev_info = get_cuda_device_info_fn()
            smi_gpus = query_smi_gpus_fn()
            device_identity = verify_single_h800_device_and_uuid(
                device_info=dev_info,
                smi_gpus=smi_gpus,
                expected_gpu_uuid=expected_gpu_uuid,
                require_expected_gpu_uuid=True,
            )
            verified_uuid = str(device_identity["gpu_uuid"])
        except SentinelStopError as exc:
            _record_first_failure(exc.reason, category=exc.category, stage=exc.stage)
            raise _EarlyStop() from exc
        except Exception as exc:
            _record_first_failure(
                "DEVICE_OR_TELEMETRY_VERIFICATION_FAILED",
                category="RESOURCE_OR_COEXISTENCE",
                stage="device_uuid_verification",
            )
            coexistence_audits.append(
                {
                    "stage": "device_uuid_verification",
                    "external_non_interference_ok": False,
                    "self_attribution_ok": False,
                    "zero_external_drift_proven": False,
                    "non_interference_ok": False,
                    "error": str(exc),
                }
            )
            raise _EarlyStop() from exc

        # STEP 3: Live pre_load baseline telemetry & initial external compute-app snapshot
        # Call `read_cuda_mem_fn()` BEFORE `query_smi_telemetry_fn(verified_uuid)` (matching
        # all other telemetry checkpoints) so that on live CUDA/H800 hardware, PyTorch's lazy
        # primary CUDA context initialization (`_lazy_init()` inside `synchronize`/`mem_get_info`)
        # is already materialized and attributed to `self_pid` in `initial_smi` BEFORE the
        # background monitor starts (preventing a false pre-load delta from our own CUDA context).
        try:
            baseline_cuda_mem = read_cuda_mem_fn()
            initial_smi = query_smi_telemetry_fn(verified_uuid)
            initial_apps = [dict(a) for a in initial_smi["apps"]]
            smi_tot_b = require_nonneg_int(initial_smi["gpu_total_bytes"], "smi_total_bytes")
            smi_used_b = require_nonneg_int(initial_smi["gpu_used_bytes"], "smi_used_bytes")
            smi_free_b = require_nonneg_int(initial_smi["gpu_free_bytes"], "smi_free_bytes")
            cuda_tot_b = require_nonneg_int(baseline_cuda_mem["total_bytes"], "cuda_total_bytes")
            cuda_free_b = require_nonneg_int(baseline_cuda_mem["free_bytes"], "cuda_free_bytes")
            base_alloc_b = require_nonneg_int(
                baseline_cuda_mem["allocated_bytes"], "baseline_allocated_bytes"
            )
            base_res_b = require_nonneg_int(
                baseline_cuda_mem["reserved_bytes"], "baseline_reserved_bytes"
            )
            base_peak_res_b = require_nonneg_int(
                baseline_cuda_mem["peak_reserved_bytes"], "baseline_peak_reserved_bytes"
            )
            baseline_total_bytes = min(smi_tot_b, cuda_tot_b)
            baseline_smi_free_bytes = smi_free_b
            baseline_cuda_free_bytes = cuda_free_b
            baseline_free_bytes = min(smi_free_b, cuda_free_b)
            baseline_used_bytes = smi_used_b
            baseline_sum_apps_used_bytes = sum(
                require_nonneg_int(a["used_bytes"], "baseline_app_used_bytes")
                for a in initial_apps
                if normalize_gpu_uuid(a["gpu_uuid"]) == verified_uuid
            )
            baseline_unattributed_used_bytes = baseline_used_bytes - baseline_sum_apps_used_bytes
            base_occ = evaluate_external_gpu_coexistence(
                initial_apps=initial_apps,
                current_apps=initial_apps,
                self_pid=self_pid,
                target_gpu_uuid=verified_uuid,
                external_drift_tolerance_bytes=external_drift_tolerance_bytes,
                require_self_present=(base_alloc_b > 0 or base_res_b > 0),
                self_attribution_context="pre_load_baseline",
            )
        except Exception as exc:
            _record_first_failure(
                "TELEMETRY_UNAVAILABLE",
                category="RESOURCE_OR_COEXISTENCE",
                stage="pre_load_baseline",
            )
            coexistence_audits.append(
                {
                    "stage": "pre_load_baseline",
                    "external_non_interference_ok": False,
                    "self_attribution_ok": False,
                    "zero_external_drift_proven": False,
                    "non_interference_ok": False,
                    "error": str(exc),
                }
            )
            raise _EarlyStop() from exc

        # STEP 4: Pre-load baseline admission BEFORE starting monitor (DO NOT call
        # `set_memory_fraction_fn` yet — deferred strictly AFTER initial monitor
        # reconciliation & cap synchronization per `Codex #1 §467.2`!)
        try:
            admission = compute_preload_admission(
                baseline_total_bytes=baseline_total_bytes,
                baseline_used_bytes=baseline_used_bytes,
                baseline_free_bytes=baseline_free_bytes,
                max_incremental_bytes=max_incremental_bytes,
                min_free_bytes=min_free_bytes,
                safety_margin_bytes=safety_margin_bytes,
                min_required_model_headroom_bytes=min_required_model_headroom_bytes,
            )
        except Exception as exc:
            _record_first_failure(
                f"ADMISSION_COMPUTATION_FAILED:{exc}",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_admission",
            )
            raise _EarlyStop() from exc

        baseline_eff_cap_bytes = int(admission["effective_total_incremental_cap_bytes"])
        baseline_hard_cap_bytes = int(admission["hard_incremental_cap_bytes"])
        eff_cap_bytes = baseline_eff_cap_bytes
        hard_cap_bytes = baseline_hard_cap_bytes

        admission.update(
            {
                "baseline_smi_total_bytes": smi_tot_b,
                "baseline_smi_used_bytes": smi_used_b,
                "baseline_smi_free_bytes": baseline_smi_free_bytes,
                "baseline_cuda_total_bytes": cuda_tot_b,
                "baseline_cuda_free_bytes": baseline_cuda_free_bytes,
                "baseline_sum_apps_used_bytes": baseline_sum_apps_used_bytes,
                "baseline_unattributed_used_bytes": baseline_unattributed_used_bytes,
                "baseline_hard_incremental_cap_bytes": baseline_hard_cap_bytes,
                "baseline_effective_cap_bytes": baseline_eff_cap_bytes,
                "init_hard_incremental_cap_bytes": None,
                "init_effective_cap_bytes": None,
                "pre_load_cuda_free_bytes": None,
                "cuda_pre_load_hard_cap_bytes": None,
                "cuda_pre_load_effective_cap_bytes": None,
                "effective_free_before_load_bytes": None,
                "synchronized_hard_incremental_cap_bytes": None,
                "synchronized_effective_cap_bytes": None,
                "applied_memory_fraction": None,
                "applied_memory_fraction_bytes_approx": None,
                "allocator_cap_set_after_initial_monitor": False,
                "allocator_cap_calls": 0,
                "init_gpu_used_delta_bytes": None,
                "init_gpu_free_delta_bytes": None,
                "init_unattributed_delta_bytes": None,
                "monitor_synchronized_effective_cap_bytes": None,
                "checkpoints_synchronized_effective_cap_bytes": None,
            }
        )

        # Record pre_load baseline into cumulative ledger
        pre_load_baseline = evaluate_vram_guard_bytes(
            allocated_bytes=base_alloc_b,
            reserved_bytes=base_res_b,
            peak_reserved_bytes=base_peak_res_b,
            free_bytes=baseline_free_bytes,
            total_bytes=baseline_total_bytes,
            gpu_used_bytes=baseline_used_bytes,
            self_smi_bytes=base_occ["self_smi_bytes"],
            baseline_used_bytes=baseline_used_bytes,
            effective_cap_bytes=max(0, baseline_eff_cap_bytes),
            hard_incremental_cap_bytes=max(0, baseline_hard_cap_bytes),
            min_free_bytes=min_free_bytes,
            require_self_smi_attribution=(base_alloc_b > 0 or base_res_b > 0),
        )
        high_water.update_from_vram_snapshot(pre_load_baseline)

        if not admission["admitted"]:
            _record_first_failure(
                "ADMISSION_INSUFFICIENT_FREE_VRAM",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_admission",
            )
            raise _EarlyStop()

        if not base_occ["self_attribution_ok"] or not pre_load_baseline["passed"]:
            reason = (
                "SELF_GPU_TELEMETRY_UNATTRIBUTED"
                if not base_occ["self_attribution_ok"]
                else str(pre_load_baseline["breach_reasons"][0])
            )
            _record_first_failure(
                reason,
                category="RESOURCE_OR_COEXISTENCE",
                stage="pre_load_baseline",
            )
            raise _EarlyStop()

        # STEP 5: Start independent background read-only monitor in PRE_LOAD phase,
        # perform exact whole-GPU reconciliation + synchronized cap computation STRICTLY
        # BEFORE `set_memory_fraction_fn` AND BEFORE `load_model_fn()` (`§467.2` + `§465.2 #1`)!
        try:
            monitor = GpuTelemetryMonitor(
                telemetry_fn=query_smi_telemetry_fn,
                gpu_uuid=verified_uuid,
                self_pid=self_pid,
                initial_apps=initial_apps,
                baseline_used_bytes=baseline_used_bytes,
                effective_cap_bytes=baseline_eff_cap_bytes,
                hard_incremental_cap_bytes=baseline_hard_cap_bytes,
                min_free_bytes=min_free_bytes,
                external_drift_tolerance_bytes=external_drift_tolerance_bytes,
                interval_s=monitor_interval_s,
                initial_sample_timeout_s=initial_monitor_timeout_s,
                stop_join_timeout_s=monitor_stop_join_timeout_s,
            )
            monitor.start()
        except Exception as exc:
            _record_first_failure(
                f"MONITOR_START_FAILED:{exc}",
                category="RESOURCE_OR_COEXISTENCE",
                stage="background_monitor_start",
            )
            raise _EarlyStop() from exc

        init_wait = monitor.wait_for_initial_sample(timeout_s=initial_monitor_timeout_s)
        cond_init_received = bool(init_wait["initial_sample_received"])
        cond_init_no_err_and_valid = (
            int(init_wait["telemetry_error_count"]) == 0
            and int(init_wait["valid_sample_count"]) >= 1
        )
        cond_init_no_viol = init_wait["first_violation"] is None
        cond_init_external_ok = bool(init_wait["initial_external_non_interference_ok"])

        init_gpu_free_b = init_wait["initial_gpu_free_bytes"]
        init_gpu_used_b = init_wait["initial_gpu_used_bytes"]
        init_gpu_total_b = init_wait["initial_gpu_total_bytes"]
        init_sum_apps_b = init_wait["initial_sum_apps_used_bytes"]

        # Exact whole-GPU reconciliation (`Codex #1 §467.2` / `Dcap.py`):
        # Our worker has allocated 0 bytes in PRE_LOAD phase; ANY whole-GPU used increase,
        # free decrease, or unattributed delta while compute-apps is unchanged MUST halt
        # BEFORE `set_memory_fraction_fn` and BEFORE `load_model_fn()`.
        if (
            init_gpu_free_b is not None
            and init_gpu_used_b is not None
            and init_sum_apps_b is not None
        ):
            init_gpu_used_delta_bytes: Optional[int] = int(init_gpu_used_b) - int(baseline_used_bytes)
            init_gpu_free_delta_bytes: Optional[int] = int(init_gpu_free_b) - int(baseline_smi_free_bytes)
            init_unattributed_used_bytes: Optional[int] = int(init_gpu_used_b) - int(init_sum_apps_b)
            init_unattributed_delta_bytes: Optional[int] = (
                int(init_unattributed_used_bytes) - int(baseline_unattributed_used_bytes)
            )
            cond_whole_gpu_reconciled = (
                init_gpu_used_delta_bytes == 0
                and init_gpu_free_delta_bytes >= 0
                and init_unattributed_delta_bytes == 0
            )
            init_avail_above_floor: Optional[int] = int(init_gpu_free_b) - int(min_free_bytes)
            init_hard_cap: Optional[int] = min(int(max_incremental_bytes), init_avail_above_floor)
            init_eff_cap: Optional[int] = init_hard_cap - int(safety_margin_bytes)
        else:
            init_gpu_used_delta_bytes = None
            init_gpu_free_delta_bytes = None
            init_unattributed_used_bytes = None
            init_unattributed_delta_bytes = None
            cond_whole_gpu_reconciled = False
            init_avail_above_floor = None
            init_hard_cap = None
            init_eff_cap = None

        # Query pre-load CUDA free bytes right after initial monitor sample so any tighter
        # CUDA-runtime free memory reading synchronizes caps strictly downward (NEVER upward).
        pre_load_cuda_free_bytes: Optional[int] = None
        cuda_pre_load_hard_cap_bytes: Optional[int] = None
        cuda_pre_load_effective_cap_bytes: Optional[int] = None
        cond_pre_load_cuda_ok = False
        pre_load_cuda_err_reason: Optional[str] = None
        try:
            pre_load_cuda_mem = read_cuda_mem_fn()
            pre_cuda_alloc_b = require_nonneg_int(
                pre_load_cuda_mem["allocated_bytes"], "pre_load_cuda_allocated_bytes"
            )
            pre_cuda_res_b = require_nonneg_int(
                pre_load_cuda_mem["reserved_bytes"], "pre_load_cuda_reserved_bytes"
            )
            pre_load_cuda_free_bytes = require_nonneg_int(
                pre_load_cuda_mem["free_bytes"], "pre_load_cuda_free_bytes"
            )
            if pre_cuda_alloc_b != 0 or pre_cuda_res_b != 0:
                cond_pre_load_cuda_ok = False
                pre_load_cuda_err_reason = "UNEXPECTED_PRE_LOAD_CUDA_ALLOCATION"
            else:
                cond_pre_load_cuda_ok = True
            cuda_pre_load_avail = pre_load_cuda_free_bytes - int(min_free_bytes)
            cuda_pre_load_hard_cap_bytes = min(int(max_incremental_bytes), cuda_pre_load_avail)
            cuda_pre_load_effective_cap_bytes = cuda_pre_load_hard_cap_bytes - int(
                safety_margin_bytes
            )
        except Exception as exc:
            cond_pre_load_cuda_ok = False
            pre_load_cuda_err_reason = f"PRE_LOAD_CUDA_MEM_READ_FAILED:{exc}"

        if (
            init_gpu_free_b is not None
            and init_hard_cap is not None
            and init_eff_cap is not None
            and pre_load_cuda_free_bytes is not None
            and cuda_pre_load_hard_cap_bytes is not None
            and cuda_pre_load_effective_cap_bytes is not None
        ):
            effective_free_before_load_bytes: Optional[int] = min(
                baseline_free_bytes, int(init_gpu_free_b), int(pre_load_cuda_free_bytes)
            )
            synchronized_hard_cap_bytes: Optional[int] = min(
                baseline_hard_cap_bytes, int(init_hard_cap), int(cuda_pre_load_hard_cap_bytes)
            )
            synchronized_eff_cap_bytes: Optional[int] = min(
                baseline_eff_cap_bytes, int(init_eff_cap), int(cuda_pre_load_effective_cap_bytes)
            )
            cond_init_free_margin = (
                int(init_gpu_free_b) >= int(min_free_bytes) + int(safety_margin_bytes)
                and int(effective_free_before_load_bytes)
                >= int(min_free_bytes) + int(safety_margin_bytes)
            )
            cond_sync_headroom = (
                int(synchronized_eff_cap_bytes) >= int(min_required_model_headroom_bytes)
                and int(synchronized_eff_cap_bytes) > 0
                and int(synchronized_eff_cap_bytes) <= int(baseline_eff_cap_bytes)
                and int(synchronized_hard_cap_bytes) <= int(baseline_hard_cap_bytes)
                and int(synchronized_hard_cap_bytes) <= int(max_incremental_bytes)
            )
        else:
            effective_free_before_load_bytes = None
            synchronized_hard_cap_bytes = None
            synchronized_eff_cap_bytes = None
            cond_init_free_margin = False
            cond_sync_headroom = False

        init_gate_failures: List[str] = []
        if not cond_init_received:
            init_gate_failures.append("INITIAL_MONITOR_SAMPLE_TIMEOUT")
        if not cond_init_no_err_and_valid:
            init_gate_failures.append(
                str(init_wait["first_violation"]["reason"])
                if isinstance(init_wait["first_violation"], dict)
                else "INITIAL_MONITOR_TELEMETRY_UNAVAILABLE"
            )
        if not cond_init_no_viol:
            v_reason = str(init_wait["first_violation"]["reason"])
            if v_reason not in init_gate_failures:
                init_gate_failures.append(v_reason)
        if not cond_init_external_ok:
            ext_v = (
                str(init_wait["initial_external_violations"][0])
                if init_wait.get("initial_external_violations")
                else "EXTERNAL_GPU_COEXISTENCE_CHANGED_BEFORE_LOAD"
            )
            if ext_v not in init_gate_failures:
                init_gate_failures.append(ext_v)
        if not cond_whole_gpu_reconciled:
            init_gate_failures.append("UNATTRIBUTED_WHOLE_GPU_MEMORY_CHANGE_BEFORE_LOAD")
        if not cond_pre_load_cuda_ok and pre_load_cuda_err_reason is not None:
            init_gate_failures.append(pre_load_cuda_err_reason)
        if not cond_init_free_margin:
            init_gate_failures.append("INITIAL_MONITOR_FREE_BELOW_MIN_FREE_PLUS_SAFETY_MARGIN")
        if not cond_sync_headroom:
            init_gate_failures.append("INITIAL_MONITOR_INSUFFICIENT_HEADROOM")

        init_gate_passed = bool(
            cond_init_received
            and cond_init_no_err_and_valid
            and cond_init_no_viol
            and cond_init_external_ok
            and cond_whole_gpu_reconciled
            and cond_pre_load_cuda_ok
            and cond_init_free_margin
            and cond_sync_headroom
        )
        initial_monitor_gate = {
            "checked_before_model_load": True,
            "checked_before_allocator_cap": True,
            "timeout_s": float(initial_monitor_timeout_s),
            "initial_sample_received": cond_init_received,
            "initial_sample_timed_out": bool(init_wait["initial_sample_timed_out"]),
            "initial_sample_utc": init_wait["initial_sample_utc"],
            "valid_sample_count_at_gate": int(init_wait["valid_sample_count"]),
            "telemetry_error_count_at_gate": int(init_wait["telemetry_error_count"]),
            "first_violation_at_gate": init_wait["first_violation"],
            "initial_external_non_interference_ok": cond_init_external_ok,
            "initial_gpu_free_bytes": init_gpu_free_b,
            "initial_gpu_used_bytes": init_gpu_used_b,
            "initial_gpu_total_bytes": init_gpu_total_b,
            "baseline_sum_apps_used_bytes": baseline_sum_apps_used_bytes,
            "baseline_unattributed_used_bytes": baseline_unattributed_used_bytes,
            "init_sum_apps_used_bytes": init_sum_apps_b,
            "init_unattributed_used_bytes": init_unattributed_used_bytes,
            "init_gpu_used_delta_bytes": init_gpu_used_delta_bytes,
            "init_gpu_free_delta_bytes": init_gpu_free_delta_bytes,
            "init_unattributed_delta_bytes": init_unattributed_delta_bytes,
            "whole_gpu_reconciled_ok": cond_whole_gpu_reconciled,
            "initial_available_above_floor_bytes": init_avail_above_floor,
            "initial_hard_incremental_cap_bytes": init_hard_cap,
            "init_hard_incremental_cap_bytes": init_hard_cap,
            "initial_effective_headroom_bytes": init_eff_cap,
            "init_effective_cap_bytes": init_eff_cap,
            "pre_load_cuda_free_bytes": pre_load_cuda_free_bytes,
            "cuda_pre_load_hard_cap_bytes": cuda_pre_load_hard_cap_bytes,
            "cuda_pre_load_effective_cap_bytes": cuda_pre_load_effective_cap_bytes,
            "baseline_hard_incremental_cap_bytes": baseline_hard_cap_bytes,
            "baseline_effective_cap_bytes": baseline_eff_cap_bytes,
            "effective_free_before_load_bytes": effective_free_before_load_bytes,
            "synchronized_hard_incremental_cap_bytes": synchronized_hard_cap_bytes,
            "synchronized_effective_cap_bytes": synchronized_eff_cap_bytes,
            "applied_memory_fraction": None,
            "applied_memory_fraction_bytes_approx": None,
            "allocator_cap_set_after_initial_monitor": False,
            "allocator_cap_calls": 0,
            "monitor_synchronized_effective_cap_bytes": None,
            "checkpoints_synchronized_effective_cap_bytes": None,
            "min_free_bytes": int(min_free_bytes),
            "safety_margin_bytes": int(safety_margin_bytes),
            "min_required_model_headroom_bytes": int(min_required_model_headroom_bytes),
            "min_free_plus_margin_ok": cond_init_free_margin,
            "admission_headroom_ok": cond_sync_headroom,
            "gate_passed": init_gate_passed,
            "failure_reasons": init_gate_failures,
        }
        admission.update(
            {
                "init_hard_incremental_cap_bytes": init_hard_cap,
                "init_effective_cap_bytes": init_eff_cap,
                "pre_load_cuda_free_bytes": pre_load_cuda_free_bytes,
                "cuda_pre_load_hard_cap_bytes": cuda_pre_load_hard_cap_bytes,
                "cuda_pre_load_effective_cap_bytes": cuda_pre_load_effective_cap_bytes,
                "effective_free_before_load_bytes": effective_free_before_load_bytes,
                "synchronized_hard_incremental_cap_bytes": synchronized_hard_cap_bytes,
                "synchronized_effective_cap_bytes": synchronized_eff_cap_bytes,
                "init_gpu_used_delta_bytes": init_gpu_used_delta_bytes,
                "init_gpu_free_delta_bytes": init_gpu_free_delta_bytes,
                "init_unattributed_delta_bytes": init_unattributed_delta_bytes,
            }
        )
        if not init_gate_passed:
            _record_first_failure(
                init_gate_failures[0],
                category="RESOURCE_OR_COEXISTENCE",
                stage="initial_monitor_sample_gate",
            )
            raise _EarlyStop()

        # STEP 5c: ONLY AFTER pre-load reconciliation & synchronized cap gate pass,
        # enforce the strictly non-increasing synchronized cap ONCE across allocator,
        # background monitor, post_load, ALL 5 cells x 6 stage checkpoints, & ledger!
        if synchronized_eff_cap_bytes is None or synchronized_hard_cap_bytes is None:
            _record_first_failure(
                "SYNCHRONIZED_CAP_MISSING",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_set_memory_fraction",
            )
            raise _EarlyStop()

        eff_cap_bytes = int(synchronized_eff_cap_bytes)
        hard_cap_bytes = int(synchronized_hard_cap_bytes)
        applied_memory_fraction = eff_cap_bytes / float(baseline_total_bytes)
        if not (0.0 < applied_memory_fraction <= 1.0):
            _record_first_failure(
                f"INVALID_APPLIED_MEMORY_FRACTION:{applied_memory_fraction}",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_set_memory_fraction",
            )
            raise _EarlyStop()

        try:
            set_memory_fraction_fn(applied_memory_fraction)
        except Exception as exc:
            _record_first_failure(
                f"SET_MEMORY_FRACTION_FAILED:{exc}",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_set_memory_fraction",
            )
            raise _EarlyStop() from exc

        try:
            monitor.tighten_effective_cap(
                eff_cap_bytes, hard_incremental_cap_bytes=hard_cap_bytes
            )
        except Exception as exc:
            _record_first_failure(
                f"MONITOR_CAP_SYNCHRONIZATION_FAILED:{exc}",
                category="RESOURCE_OR_COEXISTENCE",
                stage="preload_monitor_cap_sync",
            )
            raise _EarlyStop() from exc

        applied_bytes_approx = int(round(applied_memory_fraction * baseline_total_bytes))
        sync_alloc_meta = {
            "applied_memory_fraction": applied_memory_fraction,
            "applied_memory_fraction_bytes_approx": applied_bytes_approx,
            "allocator_cap_set_after_initial_monitor": True,
            "allocator_cap_calls": 1,
            "monitor_synchronized_effective_cap_bytes": eff_cap_bytes,
            "checkpoints_synchronized_effective_cap_bytes": eff_cap_bytes,
        }
        admission.update(sync_alloc_meta)
        admission["per_process_memory_fraction"] = round(applied_memory_fraction, 8)
        initial_monitor_gate.update(sync_alloc_meta)

        active_cell_stages: Dict[str, Any] = {}
        active_stage_name = "pre_load"

        def _run_checkpoint(
            stage: str,
            *,
            audit_stage_label: Optional[str] = None,
            oom_triggered: bool = False,
            require_self_present: bool = True,
        ) -> Dict[str, Any]:
            nonlocal active_stage_name
            active_stage_name = stage
            label = stage if audit_stage_label is None else audit_stage_label

            mon_viol = monitor.check_violation() if monitor is not None else None
            if mon_viol is not None:
                raise SentinelStopError(
                    str(mon_viol["reason"]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"source": "background_monitor", **mon_viol},
                )

            try:
                cuda_mem = read_cuda_mem_fn()
            except Exception as exc:
                raise SentinelStopError(
                    f"CUDA_MEM_READ_FAILED:{exc}",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"error": str(exc)},
                ) from exc

            try:
                smi = query_smi_telemetry_fn(verified_uuid)
            except Exception as exc:
                raise SentinelStopError(
                    "TELEMETRY_UNAVAILABLE",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"error": str(exc)},
                ) from exc

            alloc_b = require_nonneg_int(cuda_mem["allocated_bytes"], "allocated_bytes")
            res_b = require_nonneg_int(cuda_mem["reserved_bytes"], "reserved_bytes")
            peak_res_b = require_nonneg_int(
                cuda_mem["peak_reserved_bytes"], "peak_reserved_bytes"
            )
            must_attr = bool(require_self_present or alloc_b > 0 or res_b > 0)

            occ = evaluate_external_gpu_coexistence(
                initial_apps=initial_apps,
                current_apps=smi["apps"],
                self_pid=self_pid,
                target_gpu_uuid=verified_uuid,
                external_drift_tolerance_bytes=external_drift_tolerance_bytes,
                require_self_present=must_attr,
                self_attribution_context=label,
            )
            coexistence_audits.append({"stage": label, **occ})

            free_b = min(
                require_nonneg_int(cuda_mem["free_bytes"], "cuda_free_bytes"),
                require_nonneg_int(smi["gpu_free_bytes"], "smi_free_bytes"),
            )
            tot_b = min(
                require_nonneg_int(cuda_mem["total_bytes"], "cuda_total_bytes"),
                require_nonneg_int(smi["gpu_total_bytes"], "smi_total_bytes"),
            )
            vram = evaluate_vram_guard_bytes(
                allocated_bytes=alloc_b,
                reserved_bytes=res_b,
                peak_reserved_bytes=peak_res_b,
                free_bytes=free_b,
                total_bytes=tot_b,
                gpu_used_bytes=require_nonneg_int(smi["gpu_used_bytes"], "gpu_used_bytes"),
                self_smi_bytes=occ["self_smi_bytes"],
                baseline_used_bytes=baseline_used_bytes,
                effective_cap_bytes=eff_cap_bytes,
                hard_incremental_cap_bytes=hard_cap_bytes,
                min_free_bytes=min_free_bytes,
                oom_triggered=oom_triggered,
                require_self_smi_attribution=must_attr,
            )
            high_water.update_from_vram_snapshot(vram)
            active_cell_stages[stage] = vram

            if not occ["external_non_interference_ok"]:
                raise SentinelStopError(
                    str(occ["external_violations"][0]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"coexistence": occ, "vram": vram},
                )
            if not occ["self_attribution_ok"]:
                raise SentinelStopError(
                    "SELF_GPU_TELEMETRY_UNATTRIBUTED",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"coexistence": occ, "vram": vram},
                )
            if not vram["passed"]:
                raise SentinelStopError(
                    str(vram["breach_reasons"][0]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=stage,
                    detail={"vram": vram, "coexistence": occ},
                )
            return {"vram": vram, "coexistence": occ}

        # STEP 6: Load model -> switch monitor to ACTIVE_ALLOCATION (enforcing active-phase
        # self-attribution on EVERY background sample) -> post_load checkpoint
        try:
            active_stage_name = "model_load"
            model_load_calls += 1
            model, model_load_s = load_model_fn()
            model_loaded = True
            active_sync_ok = monitor.set_phase(
                MONITOR_PHASE_ACTIVE_ALLOCATION,
                wait_for_sample=True,
                timeout_s=min(initial_monitor_timeout_s, monitor_stop_join_timeout_s),
            )
            mon_post_load_viol = monitor.check_violation()
            if mon_post_load_viol is not None:
                raise SentinelStopError(
                    str(mon_post_load_viol["reason"]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="post_load_active_monitor_sync",
                    detail={"source": "background_monitor", **mon_post_load_viol},
                )
            if not active_sync_ok:
                raise SentinelStopError(
                    "MONITOR_ACTIVE_SAMPLE_TIMEOUT",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="post_load_active_monitor_sync",
                )
            post_load_res = _run_checkpoint("post_load", require_self_present=True)
            post_load_checkpoint = post_load_res["vram"]
        except SentinelStopError as exc:
            if isinstance(exc.detail, dict) and isinstance(exc.detail.get("vram"), dict):
                post_load_checkpoint = exc.detail["vram"]
            _record_first_failure(exc.reason, category=exc.category, stage=exc.stage)
            try:
                cleanup_cuda_fn()
            except Exception as cln_exc:
                _record_cleanup_failure(
                    f"POST_LOAD_CLEANUP_FAILED:{type(cln_exc).__name__}:{cln_exc}",
                    stage="post_load_cleanup",
                )
            raise _EarlyStop() from exc
        except Exception as exc:
            if _is_oom_exception(exc):
                _record_first_failure(
                    "CUDA_OOM",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="model_load",
                )
            else:
                _record_first_failure(
                    f"MODEL_LOAD_ERROR:{exc}",
                    category="NUMERIC_OR_INTEGRITY",
                    stage="model_load",
                )
            try:
                cleanup_cuda_fn()
            except Exception as cln_exc:
                _record_cleanup_failure(
                    f"POST_LOAD_CLEANUP_FAILED:{type(cln_exc).__name__}:{cln_exc}",
                    stage="post_load_cleanup",
                )
            raise _EarlyStop() from exc

        # STEP 7: Sequential 5-cell loop with STRICT STOP-ON-FIRST-ANOMALY
        for idx, cell in enumerate(matrix):
            pre_mon_viol = monitor.check_violation()
            if pre_mon_viol is not None:
                _record_first_failure(
                    str(pre_mon_viol["reason"]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage=f"pre_dispatch:{cell.cell_id}",
                    cell_id=None,
                )
                break

            cells_dispatched += 1
            active_cell_stages = {}
            active_stage_name = "pre_cell_cleanup"

            try:
                # Wrapped pre_cell_cleanup & pre_cell_reset_peak (closes Dmore1!)
                try:
                    cleanup_cuda_fn()
                except Exception as exc:
                    raise SentinelStopError(
                        f"PRE_CELL_CLEANUP_FAILED:{type(exc).__name__}:{exc}",
                        category="RESOURCE_OR_COEXISTENCE",
                        stage="pre_cell_cleanup",
                    ) from exc

                active_stage_name = "pre_cell_reset_peak"
                try:
                    reset_peak_mem_fn()
                except Exception as exc:
                    raise SentinelStopError(
                        f"PRE_CELL_RESET_PEAK_FAILED:{type(exc).__name__}:{exc}",
                        category="RESOURCE_OR_COEXISTENCE",
                        stage="pre_cell_reset_peak",
                    ) from exc

                active_stage_name = "cell_execution"
                cell_det, cell_rt = run_cell_fn(cell, idx, model, _run_checkpoint)

                active_stage_name = "post_cell_cleanup"
                try:
                    cleanup_cuda_fn()
                except Exception as exc:
                    raise SentinelStopError(
                        f"POST_CELL_CLEANUP_FAILED:{type(exc).__name__}:{exc}",
                        category="RESOURCE_OR_COEXISTENCE",
                        stage="post_cell_cleanup",
                    ) from exc

                post_ckpt = _run_checkpoint(
                    "post_cell_cleanup",
                    audit_stage_label=f"post_cell_cleanup:{cell.cell_id}",
                    require_self_present=True,
                )

                missing_stages = [
                    st for st in REQUIRED_ALL_CELL_CHECKPOINTS if st not in active_cell_stages
                ]
                if missing_stages:
                    raise NumericOrIntegrityError(
                        f"ERR_MISSING_STAGE_CHECKPOINTS:{cell.cell_id}:{missing_stages}"
                    )

                if cell_rt.get("all_outputs_finite") is not True:
                    raise NumericOrIntegrityError(
                        f"ERR_CELL_OUTPUTS_NOT_FINITE:{cell.cell_id}"
                    )
                if cell_rt.get("status") != STATUS_PASS_WITHIN_CAP_BYTES:
                    raise SentinelStopError(
                        str(cell_rt.get("breach_reason") or "CELL_NON_PASS_STATUS"),
                        category="RESOURCE_OR_COEXISTENCE",
                        stage=str(cell_rt.get("breach_stage") or active_stage_name),
                    )

                cell_rt["gpu_occupier_non_interference_ok"] = bool(
                    post_ckpt["coexistence"]["non_interference_ok"]
                )
                cell_rt["post_cell_cleanup_vram"] = post_ckpt["vram"]
                cell_rt["stage_vram_checkpoints"] = dict(active_cell_stages)
                cell_summaries.append(cell_det)
                cell_runtime_records.append(cell_rt)
                last_completed_cell_id = cell.cell_id

            except SentinelStopError as exc:
                _record_first_failure(
                    exc.reason,
                    category=exc.category,
                    stage=exc.stage,
                    cell_id=cell.cell_id,
                )
                try:
                    cleanup_cuda_fn()
                except Exception as cln_exc:
                    _record_cleanup_failure(
                        f"ERROR_RECOVERY_CLEANUP_FAILED:{type(cln_exc).__name__}:{cln_exc}",
                        stage=f"error_recovery_cleanup:{cell.cell_id}",
                        cell_id=cell.cell_id,
                    )
                vram_det = exc.detail.get("vram") if isinstance(exc.detail, dict) else None
                cell_runtime_records.append(
                    {
                        "cell_id": cell.cell_id,
                        "status": STATUS_FAILED_RESOURCE_OR_COEXISTENCE,
                        "n_tokens": cell.n_tokens,
                        "n_atoms": None,
                        "n_msa_rows": None,
                        "chunk_size": cell.expected_chunk_size,
                        "featurize_s": None,
                        "trunk_s": None,
                        "diff_batch1_s": None,
                        "diff_batch2_s": None,
                        "conf_s": None,
                        "total_s": None,
                        "allocated_bytes": None if vram_det is None else vram_det.get("allocated_bytes"),
                        "reserved_bytes": None if vram_det is None else vram_det.get("reserved_bytes"),
                        "peak_reserved_bytes": None if vram_det is None else vram_det.get("peak_reserved_bytes"),
                        "free_bytes": None if vram_det is None else vram_det.get("free_bytes"),
                        "total_bytes": None if vram_det is None else vram_det.get("total_bytes"),
                        "gpu_used_bytes": None if vram_det is None else vram_det.get("gpu_used_bytes"),
                        "self_smi_bytes": None if vram_det is None else vram_det.get("self_smi_bytes"),
                        "total_incremental_used_bytes": (
                            None if vram_det is None else vram_det.get("total_incremental_used_bytes")
                        ),
                        "vram_breach_reasons": (
                            [exc.reason]
                            if vram_det is None
                            else list(vram_det.get("breach_reasons") or [exc.reason])
                        ),
                        "breach_stage": exc.stage,
                        "breach_reason": exc.reason,
                        "stage_vram_checkpoints": dict(active_cell_stages),
                        "all_outputs_finite": False,
                        "n_decoys_scored": 0,
                        "ranking_score_min": None,
                        "ranking_score_max": None,
                        "gpu_occupier_non_interference_ok": (
                            False
                            if exc.reason
                            in (
                                "EXTERNAL_OCCUPIER_DISAPPEARED",
                                "NEW_EXTERNAL_GPU_PROCESS_DETECTED",
                                "EXTERNAL_GPU_MEMORY_CHANGED",
                                "SELF_GPU_TELEMETRY_UNATTRIBUTED",
                                "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED",
                                "MONITOR_ACTIVE_SAMPLE_TIMEOUT",
                                "TELEMETRY_UNAVAILABLE",
                            )
                            else True
                        ),
                    }
                )
                break  # STOP-ON-FIRST-ANOMALY: NEVER dispatch cell i+1!

            except Exception as exc:
                is_oom = _is_oom_exception(exc)
                if is_oom:
                    reason = "CUDA_OOM"
                    cat = "RESOURCE_OR_COEXISTENCE"
                    st_enum = STATUS_FAILED_RESOURCE_OR_COEXISTENCE
                else:
                    reason = f"NUMERIC_OR_INTEGRITY_ERROR:{exc}"
                    cat = "NUMERIC_OR_INTEGRITY"
                    st_enum = STATUS_FAILED_NUMERIC_OR_INTEGRITY

                _record_first_failure(
                    reason,
                    category=cat,
                    stage=active_stage_name,
                    cell_id=cell.cell_id,
                )
                try:
                    cleanup_cuda_fn()
                except Exception as cln_exc:
                    _record_cleanup_failure(
                        f"ERROR_RECOVERY_CLEANUP_FAILED:{type(cln_exc).__name__}:{cln_exc}",
                        stage=f"error_recovery_cleanup:{cell.cell_id}",
                        cell_id=cell.cell_id,
                    )
                oom_snap: Optional[Dict[str, Any]] = None
                try:
                    cm = read_cuda_mem_fn()
                    smi_post = query_smi_telemetry_fn(verified_uuid)
                    cm_alloc = int(cm["allocated_bytes"])
                    cm_res = int(cm["reserved_bytes"])
                    occ_post = evaluate_external_gpu_coexistence(
                        initial_apps=initial_apps,
                        current_apps=smi_post["apps"],
                        self_pid=self_pid,
                        target_gpu_uuid=verified_uuid,
                        external_drift_tolerance_bytes=external_drift_tolerance_bytes,
                        require_self_present=(cm_alloc > 0 or cm_res > 0),
                        self_attribution_context=f"post_error_cleanup:{cell.cell_id}",
                    )
                    coexistence_audits.append(
                        {"stage": f"post_error_cleanup:{cell.cell_id}", **occ_post}
                    )
                    oom_snap = evaluate_vram_guard_bytes(
                        allocated_bytes=cm_alloc,
                        reserved_bytes=cm_res,
                        peak_reserved_bytes=int(cm["peak_reserved_bytes"]),
                        free_bytes=min(int(cm["free_bytes"]), int(smi_post["gpu_free_bytes"])),
                        total_bytes=min(int(cm["total_bytes"]), int(smi_post["gpu_total_bytes"])),
                        gpu_used_bytes=int(smi_post["gpu_used_bytes"]),
                        self_smi_bytes=occ_post["self_smi_bytes"],
                        baseline_used_bytes=baseline_used_bytes,
                        effective_cap_bytes=eff_cap_bytes,
                        hard_incremental_cap_bytes=hard_cap_bytes,
                        min_free_bytes=min_free_bytes,
                        oom_triggered=is_oom,
                        require_self_smi_attribution=(cm_alloc > 0 or cm_res > 0),
                    )
                    high_water.update_from_vram_snapshot(oom_snap)
                except Exception as post_err_exc:
                    _record_cleanup_failure(
                        f"POST_ERROR_TELEMETRY_FAILED:{type(post_err_exc).__name__}:{post_err_exc}",
                        stage=f"post_error_cleanup:{cell.cell_id}",
                        cell_id=cell.cell_id,
                    )
                    oom_snap = None

                cell_runtime_records.append(
                    {
                        "cell_id": cell.cell_id,
                        "status": st_enum,
                        "n_tokens": cell.n_tokens,
                        "n_atoms": None,
                        "n_msa_rows": None,
                        "chunk_size": cell.expected_chunk_size,
                        "featurize_s": None,
                        "trunk_s": None,
                        "diff_batch1_s": None,
                        "diff_batch2_s": None,
                        "conf_s": None,
                        "total_s": None,
                        "allocated_bytes": None if oom_snap is None else oom_snap["allocated_bytes"],
                        "reserved_bytes": None if oom_snap is None else oom_snap["reserved_bytes"],
                        "peak_reserved_bytes": None if oom_snap is None else oom_snap["peak_reserved_bytes"],
                        "free_bytes": None if oom_snap is None else oom_snap["free_bytes"],
                        "total_bytes": None if oom_snap is None else oom_snap["total_bytes"],
                        "gpu_used_bytes": None if oom_snap is None else oom_snap["gpu_used_bytes"],
                        "self_smi_bytes": None if oom_snap is None else oom_snap["self_smi_bytes"],
                        "total_incremental_used_bytes": (
                            None if oom_snap is None else oom_snap["total_incremental_used_bytes"]
                        ),
                        "vram_breach_reasons": (
                            [reason] if oom_snap is None else list(oom_snap["breach_reasons"])
                        ),
                        "breach_stage": active_stage_name,
                        "breach_reason": reason,
                        "stage_vram_checkpoints": dict(active_cell_stages),
                        "all_outputs_finite": False,
                        "n_decoys_scored": 0,
                        "ranking_score_min": None,
                        "ranking_score_max": None,
                        "gpu_occupier_non_interference_ok": None,
                    }
                )
                break  # STOP-ON-FIRST-ANOMALY: NEVER dispatch cell i+1!

    except _EarlyStop:
        pass

    finally:
        # STEP 8 (INSIDE exclusive GPU lock): pause new polls during unload -> unload ->
        # final cleanup -> verify zero PyTorch alloc before switching monitor to POST_CLEANUP
        # -> stop monitor -> 5-condition post_cleanup_audit -> release lock!
        if monitor is not None:
            monitor.suspend_for_unload()

        if model is not None and unload_model_fn is not None:
            try:
                unload_model_fn(model)
            except Exception as exc:
                unload_exception = f"{type(exc).__name__}:{exc}"
                _record_cleanup_failure(
                    f"UNLOAD_MODEL_FAILED:{unload_exception}",
                    stage="unload_model",
                    category="RESOURCE_OR_COEXISTENCE",
                )
            finally:
                model = None

        if device_identity is not None:
            try:
                cleanup_cuda_fn()
            except Exception as exc:
                final_cleanup_exception = f"{type(exc).__name__}:{exc}"
                _record_cleanup_failure(
                    f"FINAL_CLEANUP_FAILED:{final_cleanup_exception}",
                    stage="final_cleanup",
                    category="RESOURCE_OR_COEXISTENCE",
                )

        if monitor is not None:
            next_phase: Optional[str] = None
            if (
                unload_exception is None
                and final_cleanup_exception is None
                and device_identity is not None
            ):
                try:
                    pre_stop_mem = read_cuda_mem_fn()
                    if (
                        int(pre_stop_mem["allocated_bytes"]) == 0
                        and int(pre_stop_mem["reserved_bytes"]) == 0
                    ):
                        next_phase = MONITOR_PHASE_POST_CLEANUP
                except Exception:
                    next_phase = None
            monitor.resume_after_unload(new_phase=next_phase)
            exited_cleanly = monitor.stop()
            monitor_summary = monitor.summary()
            if not exited_cleanly:
                _record_cleanup_failure(
                    "MONITOR_THREAD_FAILED_TO_EXIT",
                    stage="background_monitor_stop",
                    category="RESOURCE_OR_COEXISTENCE",
                )
            if monitor_summary.get("violation") is not None:
                _record_first_failure(
                    str(monitor_summary["violation"]["reason"]),
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="background_monitor",
                )
            if monitor_summary.get("active_self_missing_count", 0) > 0:
                _record_first_failure(
                    "MONITOR_ACTIVE_SELF_GPU_TELEMETRY_UNATTRIBUTED",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="background_monitor",
                )
            if monitor_summary.get("telemetry_error_count", 0) > 0:
                _record_first_failure(
                    "TELEMETRY_UNAVAILABLE",
                    category="RESOURCE_OR_COEXISTENCE",
                    stage="background_monitor",
                )
            if monitor_summary.get("valid_sample_count", 0) < 2:
                _record_cleanup_failure(
                    f"MONITOR_INSUFFICIENT_VALID_SAMPLES:{monitor_summary.get('valid_sample_count')}",
                    stage="background_monitor_coverage",
                    category="RESOURCE_OR_COEXISTENCE",
                )

        if verified_uuid is not None and initial_smi is not None:
            try:
                final_cuda_mem = read_cuda_mem_fn()
                final_smi = query_smi_telemetry_fn(verified_uuid)
                post_alloc_b = require_nonneg_int(
                    final_cuda_mem["allocated_bytes"], "post_allocated_bytes"
                )
                post_res_b = require_nonneg_int(
                    final_cuda_mem["reserved_bytes"], "post_reserved_bytes"
                )
                post_cuda_free_b = require_nonneg_int(
                    final_cuda_mem["free_bytes"], "post_cuda_free_bytes"
                )
                post_smi_free_b = require_nonneg_int(
                    final_smi["gpu_free_bytes"], "post_smi_free_bytes"
                )
                post_gpu_free_b = min(post_cuda_free_b, post_smi_free_b)
                post_gpu_used_b = require_nonneg_int(
                    final_smi["gpu_used_bytes"], "post_gpu_used_bytes"
                )
                post_pytorch_zero = (post_alloc_b == 0 and post_res_b == 0)

                final_occ = evaluate_external_gpu_coexistence(
                    initial_apps=initial_apps,
                    current_apps=final_smi["apps"],
                    self_pid=self_pid,
                    target_gpu_uuid=verified_uuid,
                    external_drift_tolerance_bytes=external_drift_tolerance_bytes,
                    require_self_present=(not post_pytorch_zero),
                    self_attribution_context="post_cleanup_audit",
                )

                raw_self_smi = final_occ["self_smi_bytes"]
                if raw_self_smi is None and post_pytorch_zero:
                    # Explicit zero-allocation exception: PyTorch allocated==0 & reserved==0
                    # and self_pid already cleared from nvidia-smi compute-apps.
                    post_self_smi_b: Optional[int] = 0
                    post_self_zero_exception = True
                else:
                    post_self_smi_b = raw_self_smi
                    post_self_zero_exception = False

                post_gpu_delta_b = max(0, post_gpu_used_b - baseline_used_bytes)
                post_total_inc_b = max(
                    post_res_b,
                    0 if post_self_smi_b is None else int(post_self_smi_b),
                    post_gpu_delta_b,
                )

                # Evaluate ALL 5 mandatory in-lock cleanup verification conditions
                cond1_no_exc = unload_exception is None and final_cleanup_exception is None
                cond2_pytorch_zero = post_pytorch_zero
                cond3_self_within_floor = (
                    final_occ["self_attribution_ok"] is True
                    and post_self_smi_b is not None
                    and int(post_self_smi_b) <= max_post_cleanup_context_bytes
                )
                cond4_free_and_inc_ok = (
                    post_gpu_free_b >= min_free_bytes
                    and post_total_inc_b <= max_post_cleanup_context_bytes
                )
                cond5_ext_ok = final_occ["external_non_interference_ok"] is True

                post_failures: List[str] = []
                if unload_exception is not None:
                    post_failures.append(f"UNLOAD_EXCEPTION:{unload_exception}")
                if final_cleanup_exception is not None:
                    post_failures.append(f"FINAL_CLEANUP_EXCEPTION:{final_cleanup_exception}")
                if post_alloc_b != 0:
                    post_failures.append(f"POST_CLEANUP_ALLOCATED_NONZERO:{post_alloc_b}")
                if post_res_b != 0:
                    post_failures.append(f"POST_CLEANUP_RESERVED_NONZERO:{post_res_b}")
                if not final_occ["self_attribution_ok"]:
                    post_failures.append("SELF_GPU_TELEMETRY_UNATTRIBUTED")
                if post_self_smi_b is not None and int(post_self_smi_b) > max_post_cleanup_context_bytes:
                    post_failures.append(
                        f"POST_CLEANUP_SELF_RESIDUAL_EXCEEDS_CONTEXT_FLOOR:"
                        f"{post_self_smi_b}>{max_post_cleanup_context_bytes}"
                    )
                if post_gpu_free_b < min_free_bytes:
                    post_failures.append(
                        f"POST_CLEANUP_FREE_BELOW_MIN_FREE_BYTES:{post_gpu_free_b}<{min_free_bytes}"
                    )
                if post_total_inc_b > max_post_cleanup_context_bytes:
                    post_failures.append(
                        f"POST_CLEANUP_INCREMENTAL_EXCEEDS_CONTEXT_FLOOR:"
                        f"{post_total_inc_b}>{max_post_cleanup_context_bytes}"
                    )
                if not cond5_ext_ok:
                    post_failures.extend(final_occ["external_violations"])

                cleanup_ok = bool(
                    cond1_no_exc
                    and cond2_pytorch_zero
                    and cond3_self_within_floor
                    and cond4_free_and_inc_ok
                    and cond5_ext_ok
                )

                post_cleanup_audit = {
                    **final_occ,
                    "cleanup_verified_ok": cleanup_ok,
                    "unload_exception": unload_exception,
                    "final_cleanup_exception": final_cleanup_exception,
                    "post_allocated_bytes": post_alloc_b,
                    "post_reserved_bytes": post_res_b,
                    "raw_self_smi_bytes": raw_self_smi,
                    "post_self_smi_bytes": post_self_smi_b,
                    "self_smi_bytes": post_self_smi_b,
                    "post_self_zero_alloc_exception": post_self_zero_exception,
                    "max_post_cleanup_context_bytes": int(max_post_cleanup_context_bytes),
                    "cuda_driver_context_floor_documented": True,
                    "cuda_free_bytes": post_cuda_free_b,
                    "smi_free_bytes": post_smi_free_b,
                    "post_gpu_free_bytes": post_gpu_free_b,
                    "gpu_free_bytes": post_gpu_free_b,
                    "gpu_used_bytes": post_gpu_used_b,
                    "baseline_used_bytes": baseline_used_bytes,
                    "post_gpu_delta_used_bytes": post_gpu_delta_b,
                    "post_total_incremental_used_bytes": post_total_inc_b,
                    "min_free_bytes": int(min_free_bytes),
                    "conditions": {
                        "no_cleanup_exceptions": cond1_no_exc,
                        "pytorch_zero_alloc_and_reserved": cond2_pytorch_zero,
                        "self_residual_within_context_floor": cond3_self_within_floor,
                        "free_and_incremental_within_bounds": cond4_free_and_inc_ok,
                        "external_non_interference_ok": cond5_ext_ok,
                    },
                    "failure_reasons": post_failures,
                }
                for pf in post_failures:
                    _record_cleanup_failure(
                        pf, stage="post_cleanup_audit", category="RESOURCE_OR_COEXISTENCE"
                    )
            except Exception as exc:
                post_cleanup_audit = {
                    "cleanup_verified_ok": False,
                    "unload_exception": unload_exception,
                    "final_cleanup_exception": final_cleanup_exception,
                    "external_non_interference_ok": False,
                    "self_attribution_ok": False,
                    "zero_external_drift_proven": False,
                    "non_interference_ok": False,
                    "post_allocated_bytes": None,
                    "post_reserved_bytes": None,
                    "post_self_smi_bytes": None,
                    "self_smi_bytes": None,
                    "gpu_free_bytes": None,
                    "post_gpu_free_bytes": None,
                    "gpu_used_bytes": None,
                    "post_total_incremental_used_bytes": None,
                    "error": f"{type(exc).__name__}:{exc}",
                    "failure_reasons": [f"POST_CLEANUP_TELEMETRY_UNAVAILABLE:{exc}"],
                }
                _record_cleanup_failure(
                    "TELEMETRY_UNAVAILABLE",
                    stage="post_cleanup_audit",
                    category="RESOURCE_OR_COEXISTENCE",
                )

        try:
            lock_cm.__exit__(None, None, None)
        except Exception as exc:
            _record_cleanup_failure(
                f"GPU_LOCK_RELEASE_FAILED:{type(exc).__name__}:{exc}",
                stage="gpu_lock_release",
                category="RESOURCE_OR_COEXISTENCE",
            )

    return _finalize()


# ============================================================================
# Asset Verification & Deterministic Guard Self-Checks
# ============================================================================


def verify_pinned_assets(*, verify_sha256: bool = True) -> Dict[str, Any]:
    """Verify read-only pinned Protenix-v2 checkpoint and CCD components.cif."""
    assets = (
        ("protenix_v2_ckpt", PROTENIX_CKPT_PATH, EXPECTED_PROTENIX_V2_SHA256),
        ("components_cif", COMPONENTS_CIF_PATH, EXPECTED_COMPONENTS_CIF_SHA256),
    )
    out: Dict[str, Any] = {}
    for name, path, expected_sha in assets:
        if not path.is_file():
            raise NumericOrIntegrityError(f"ERR_PINNED_ASSET_MISSING:{name}:{path}")
        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            raise NumericOrIntegrityError(f"ERR_PINNED_ASSET_EMPTY:{name}:{path}")
        if verify_sha256:
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                raise NumericOrIntegrityError(
                    f"ERR_PINNED_ASSET_SHA_MISMATCH:{name}:actual={actual_sha},expected={expected_sha}"
                )
            sha_verified = True
        else:
            sha_verified = False
        out[name] = {
            "path": str(path),
            "bytes": int(size_bytes),
            "expected_sha256": expected_sha,
            "sha256_verified": sha_verified,
        }
    return out


def _run_guard_self_checks_v5() -> Dict[str, Any]:
    """Pure deterministic integer-byte self-checks of V5 VRAM, admission, attribution, and zero-drift coexistence."""
    g_eq = evaluate_vram_guard_bytes(
        allocated_bytes=52 * GIB_BYTES,
        reserved_bytes=MAX_INCREMENTAL_BYTES,
        peak_reserved_bytes=MAX_INCREMENTAL_BYTES,
        free_bytes=MIN_FREE_BYTES,
        total_bytes=80 * GIB_BYTES,
        gpu_used_bytes=MAX_INCREMENTAL_BYTES,
        self_smi_bytes=MAX_INCREMENTAL_BYTES,
        baseline_used_bytes=0,
        effective_cap_bytes=MAX_INCREMENTAL_BYTES,
        hard_incremental_cap_bytes=MAX_INCREMENTAL_BYTES,
        min_free_bytes=MIN_FREE_BYTES,
    )
    g_plus1 = evaluate_vram_guard_bytes(
        allocated_bytes=52 * GIB_BYTES,
        reserved_bytes=MAX_INCREMENTAL_BYTES + 1,
        peak_reserved_bytes=MAX_INCREMENTAL_BYTES + 1,
        free_bytes=12 * GIB_BYTES,
        total_bytes=80 * GIB_BYTES,
        gpu_used_bytes=MAX_INCREMENTAL_BYTES + 1,
        self_smi_bytes=MAX_INCREMENTAL_BYTES + 1,
        baseline_used_bytes=0,
        effective_cap_bytes=MAX_INCREMENTAL_BYTES,
        hard_incremental_cap_bytes=MAX_INCREMENTAL_BYTES,
        min_free_bytes=MIN_FREE_BYTES,
    )
    g_minus1 = evaluate_vram_guard_bytes(
        allocated_bytes=48 * GIB_BYTES,
        reserved_bytes=50 * GIB_BYTES,
        peak_reserved_bytes=50 * GIB_BYTES,
        free_bytes=MIN_FREE_BYTES - 1,
        total_bytes=80 * GIB_BYTES,
        gpu_used_bytes=72 * GIB_BYTES + 1,
        self_smi_bytes=50 * GIB_BYTES,
        baseline_used_bytes=0,
        effective_cap_bytes=MAX_INCREMENTAL_BYTES,
        hard_incremental_cap_bytes=MAX_INCREMENTAL_BYTES,
        min_free_bytes=MIN_FREE_BYTES,
    )
    g_unattr = evaluate_vram_guard_bytes(
        allocated_bytes=4 * GIB_BYTES,
        reserved_bytes=5 * GIB_BYTES,
        peak_reserved_bytes=5 * GIB_BYTES,
        free_bytes=60 * GIB_BYTES,
        total_bytes=80 * GIB_BYTES,
        gpu_used_bytes=15 * GIB_BYTES,
        self_smi_bytes=None,
        baseline_used_bytes=10 * GIB_BYTES,
        effective_cap_bytes=58 * GIB_BYTES,
        hard_incremental_cap_bytes=60 * GIB_BYTES,
        min_free_bytes=MIN_FREE_BYTES,
    )
    adm_reject = compute_preload_admission(
        baseline_total_bytes=80 * GIB_BYTES,
        baseline_used_bytes=70 * GIB_BYTES,
        baseline_free_bytes=10 * GIB_BYTES,
    )
    if not (
        g_eq["passed"] is True
        and g_plus1["passed"] is False
        and "PEAK_RESERVED_EXCEEDED_CAP_BYTES" in g_plus1["breach_reasons"]
        and g_minus1["passed"] is False
        and "FREE_VRAM_BELOW_MIN_FREE_BYTES" in g_minus1["breach_reasons"]
        and g_unattr["passed"] is False
        and g_unattr["self_smi_bytes"] is None
        and "SELF_GPU_TELEMETRY_UNATTRIBUTED" in g_unattr["breach_reasons"]
        and adm_reject["admitted"] is False
        and adm_reject["failure_reason"] == "ADMISSION_INSUFFICIENT_FREE_VRAM"
    ):
        raise NumericOrIntegrityError("ERR_V5_BYTE_GUARD_SELF_CHECK_FAILED")

    test_uuid = "GPU-11111111-2222-3333-4444-555555555555"
    init_apps = parse_nvidia_smi_compute_apps(
        f"{test_uuid}, 12345, python /opt/gpu_occupier.py, 10240\n",
        target_gpu_uuid=test_uuid,
    )
    curr_ok = parse_nvidia_smi_compute_apps(
        f"{test_uuid}, 12345, python /opt/gpu_occupier.py, 10240\n"
        f"{test_uuid}, 99999, python phase7_h800_synthetic_sentinel_worker_v5.py, 24576\n",
        target_gpu_uuid=test_uuid,
    )
    curr_drift64 = parse_nvidia_smi_compute_apps(
        f"{test_uuid}, 12345, python /opt/gpu_occupier.py, 10304\n"
        f"{test_uuid}, 99999, python phase7_h800_synthetic_sentinel_worker_v5.py, 24576\n",
        target_gpu_uuid=test_uuid,
    )
    occ_ok = evaluate_external_gpu_coexistence(
        initial_apps=init_apps,
        current_apps=curr_ok,
        self_pid=99999,
        target_gpu_uuid=test_uuid,
        require_self_present=True,
        self_attribution_context="self_check_ok",
    )
    occ_drift64 = evaluate_external_gpu_coexistence(
        initial_apps=init_apps,
        current_apps=curr_drift64,
        self_pid=99999,
        target_gpu_uuid=test_uuid,
        require_self_present=True,
        self_attribution_context="self_check_drift64",
    )
    if not (
        occ_ok["non_interference_ok"] is True
        and occ_ok["zero_external_drift_proven"] is True
        and occ_ok["self_smi_bytes"] == 24576 * MIB_BYTES
        and occ_drift64["non_interference_ok"] is False
        and "EXTERNAL_GPU_MEMORY_CHANGED" in occ_drift64["external_violations"]
    ):
        raise NumericOrIntegrityError("ERR_V5_COEXISTENCE_SELF_CHECK_FAILED")

    return {
        "exact_1byte_vram_guard_passed": True,
        "preload_admission_guard_passed": True,
        "strict_self_attribution_guard_passed": True,
        "strict_zero_drift_external_coexistence_guard_passed": True,
    }


def _collect_sys_flags() -> Dict[str, int]:
    return {
        "isolated": int(sys.flags.isolated),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
        "ignore_environment": int(sys.flags.ignore_environment),
        "optimize": int(sys.flags.optimize),
    }


# ============================================================================
# CPU Dry-Run Mode (Zero GPU Execution, Strictly `CUDA_VISIBLE_DEVICES=""`)
# ============================================================================


def run_cpu_dryrun(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    """Execute strict pure-CPU dry-run verifying all 5 synthetic cells & configs with zero GPU."""
    t_start = time.perf_counter()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError(
            "ERR_CPU_DRYRUN_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES:"
            f"actual={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
        )

    validate_synthetic_stress_matrix()
    _cfg, cfg_summary = build_locked_protenix_v2_config()
    assets = verify_pinned_assets(verify_sha256=not bool(args.skip_ckpt_sha))
    guard_checks = _run_guard_self_checks_v5()
    eacces_probe = probe_vault_eacces(VAULT_EACCES_PROBE_PATH)
    net_probe = probe_network_isolation()
    runtime_versions = query_installed_runtime_versions_stdlib()

    ccd_cold_load_s = prewarm_ccd_cache()

    cell_summaries: List[Dict[str, Any]] = []
    cell_runtime: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="phase7_sentinel_v5_cpu_dryrun_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for cell in SYNTHETIC_STRESS_MATRIX:
            t_c0 = time.perf_counter()
            feat_cpu, cell_summary = featurize_synthetic_cell(
                cell, tmp_path / cell.cell_id, feature_seed=FEATURE_SEED
            )
            featurize_s = round(time.perf_counter() - t_c0, 4)
            del feat_cpu
            gc.collect()
            cell_summaries.append(cell_summary)
            cell_runtime.append(
                {
                    "cell_id": cell.cell_id,
                    "status": STATUS_CPU_DRYRUN_ONLY,
                    "featurize_s": featurize_s,
                    "n_tokens": cell_summary["n_tokens"],
                    "n_atoms": cell_summary["n_atoms"],
                    "n_msa_rows": cell_summary["n_msa_rows"],
                    "chunk_size": cell_summary["chunk_size"],
                }
            )

    deterministic_payload: Dict[str, Any] = {
        "schema": WORKER_OUTPUT_SCHEMA,
        "mode": "cpu-dryrun",
        "synthetic_only": True,
        "zero_real_pdb_access": True,
        "gpu_executed": False,
        "locked_inference_config": cfg_summary,
        "vram_guard_limits_bytes": {
            "max_incremental_bytes": MAX_INCREMENTAL_BYTES,
            "min_free_bytes": MIN_FREE_BYTES,
            "default_non_framework_safety_margin_bytes": DEFAULT_NON_FRAMEWORK_SAFETY_MARGIN_BYTES,
            "min_required_model_headroom_bytes": MIN_REQUIRED_MODEL_HEADROOM_BYTES,
            "default_max_post_cleanup_context_bytes": DEFAULT_MAX_POST_CLEANUP_CONTEXT_BYTES,
            "default_external_drift_tolerance_bytes": DEFAULT_EXTERNAL_DRIFT_TOLERANCE_BYTES,
            "chunk_size_threshold_tokens": CHUNK_SIZE_TOKEN_THRESHOLD,
            "chunk_size_above_threshold": CHUNK_SIZE_ABOVE_THRESHOLD,
            "exclusive_gpu_lock_default_path": str(DEFAULT_GPU_LOCK_PATH),
        },
        "pinned_assets_contract": {
            k: {
                "path": v["path"],
                "bytes": v["bytes"],
                "expected_sha256": v["expected_sha256"],
                "sha256_verified": v["sha256_verified"],
            }
            for k, v in assets.items()
        },
        "guard_self_checks": guard_checks,
        "synthetic_stress_matrix_spec": [c.to_dict() for c in SYNTHETIC_STRESS_MATRIX],
        "featurized_cells": cell_summaries,
    }
    det_sha256 = canonical_json_sha256(deterministic_payload)

    operational_metadata: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": sorted(os.getgroups()),
        "hostname": platform.node(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "runtime_versions": runtime_versions,
        "sys_flags": _collect_sys_flags(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "skip_ckpt_sha": bool(args.skip_ckpt_sha),
        "ccd_cold_load_s": ccd_cold_load_s,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        "eacces_probe": eacces_probe,
        "network_isolation": net_probe,
        "per_cell_runtime_metrics": cell_runtime,
    }

    report = {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_sha256,
        "operational_metadata": operational_metadata,
    }
    if args.output:
        write_excl_json(Path(args.output), report, allow_overwrite=False)
    return report, EXIT_OK


# ============================================================================
# GPU Live Mode (Strictly Fail-Closed Until Codex #1 V3 Authorization Receipt)
# ============================================================================


def _build_raw_protenix_v2_gpu_model(cfg: Any, device: Any) -> Tuple[Any, float]:
    """Instantiate unmodified Protenix-v2 and load verified Raw protenix-v2.pt in pure FP32."""
    torch = _import_torch()
    _ensure_protenix_on_sys_path()
    from protenix.model.protenix import Protenix

    t0 = time.perf_counter()

    def _blank_init(w: Any, *a: Any, **kw: Any) -> None:
        with torch.no_grad():
            w.fill_(float("nan"))

    with patch("protenix.model.triangular.layers.trunc_normal_init_", _blank_init), patch(
        "protenix.model.modules.primitives.trunc_normal_init_", _blank_init
    ):
        model = Protenix(cfg)

    lock_fp32_deterministic()
    ckpt_obj = torch.load(
        PROTENIX_CKPT_PATH, weights_only=True, map_location="cpu", mmap=True
    )
    if "model" not in ckpt_obj:
        raise NumericOrIntegrityError("ERR_PROTENIX_CKPT_MISSING_MODEL_KEY")
    raw_sd = {k.removeprefix("module."): v for k, v in ckpt_obj["model"].items()}
    model.load_state_dict(raw_sd, strict=True)
    del raw_sd, ckpt_obj
    model.float().to(device).eval().requires_grad_(False)
    torch.cuda.synchronize()
    return model, round(time.perf_counter() - t0, 4)


def _execute_single_cell_gpu_live(
    *,
    cell: SyntheticCellSpec,
    cell_index: int,
    model: Any,
    cfg: Any,
    device: Any,
    work_dir: Path,
    expected_feature_sha256: str,
    checkpoint_fn: Callable[[str], Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one synthetic cell through C10 trunk + 2xS5/200 diffusion + ConfidenceHead (S=10)."""
    torch = _import_torch()
    _ensure_protenix_on_sys_path()
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    t_cell_start = time.perf_counter()
    t_feat0 = time.perf_counter()
    feat_cpu, cell_det_summary = featurize_synthetic_cell(
        cell, work_dir / cell.cell_id, feature_seed=FEATURE_SEED
    )
    featurize_s = round(time.perf_counter() - t_feat0, 4)
    if cell_det_summary["unified_feature_sha256"] != expected_feature_sha256:
        raise NumericOrIntegrityError(
            f"ERR_FEATURE_SHA_MISMATCH_WITH_RECEIPT:{cell.cell_id}:"
            f"actual={cell_det_summary['unified_feature_sha256']},expected={expected_feature_sha256}"
        )

    n_tokens = int(cell_det_summary["n_tokens"])
    chunk_size = compute_chunk_size(n_tokens)
    cfg.infer_setting.chunk_size = chunk_size
    cfg.infer_setting.sample_diffusion_chunk_size = POOL_DIFF_N_SAMPLE_PER_BATCH

    f = None
    s_inputs = None
    s_trunk = None
    z_trunk = None
    contact_probs = None
    pair_z = None
    p_lm = None
    c_l = None
    coords_b1 = None
    coords_b2 = None
    decoy_ranking_scores: List[float] = []

    try:
        with torch.no_grad():
            lock_fp32_deterministic()
            cell_seed = CELL_BASE_SEED + 1000 * cell_index
            seed_everything(cell_seed, deterministic=True)

            f = to_device(
                {k: feat_cpu[k] for k in KEPT_INPUT_FEATURE_KEYS if k in feat_cpu},
                device,
            )
            f = model.relative_position_encoding.generate_relp(f)
            f = update_input_feature_dict(f)

            # Stage 1: Shared C10 Trunk
            t_trunk0 = time.perf_counter()
            s_inputs, s_trunk, z_trunk = model.get_pairformer_output(
                input_feature_dict=f,
                N_cycle=POOL_N_CYCLE,
                inplace_safe=False,
                chunk_size=chunk_size,
            )
            torch.cuda.synchronize()
            trunk_s = round(time.perf_counter() - t_trunk0, 4)
            if not (
                bool(torch.isfinite(s_inputs).all().item())
                and bool(torch.isfinite(s_trunk).all().item())
                and bool(torch.isfinite(z_trunk).all().item())
            ):
                raise NumericOrIntegrityError(f"ERR_NONFINITE_TRUNK_OUTPUT:{cell.cell_id}")

            for k in list(f.keys()):
                if "template_" in k or k in (
                    "msa",
                    "has_deletion",
                    "deletion_value",
                    "profile",
                    "deletion_mean",
                ):
                    del f[k]
            checkpoint_fn("trunk_c10")

            # Stage 2: Distogram & Diffusion Shared Cache
            distogram_logits = model.distogram_head(z_trunk)
            contact_probs = sample_confidence.compute_contact_prob(
                distogram_logits=distogram_logits,
                **sample_confidence.get_bin_params(cfg.loss.distogram),
            )
            del distogram_logits

            diff_mod = model.diffusion_module
            pair_z = diff_mod.diffusion_conditioning.prepare_cache(f["relp"], z_trunk, False)
            p_lm, c_l = diff_mod.atom_attention_encoder.prepare_cache(
                ref_pos=f["ref_pos"],
                ref_charge=f["ref_charge"],
                ref_mask=f["ref_mask"],
                ref_element=f["ref_element"],
                ref_atom_name_chars=f["ref_atom_name_chars"],
                atom_to_token_idx=f["atom_to_token_idx"],
                d_lm=f["d_lm"],
                v_lm=f["v_lm"],
                pad_info=f["pad_info"],
                r_l=True,
                z=pair_z,
                inplace_safe=False,
            )
            noise_schedule = model.inference_noise_scheduler(
                N_step=POOL_DIFF_N_STEP, device=device, dtype=torch.float32
            )
            checkpoint_fn("diffusion_cache")

            # Stage 3a: Diffusion Batch 1 (S=5, N_step=200)
            seed_everything(cell_seed + 101, deterministic=True)
            t_d1 = time.perf_counter()
            coords_b1 = model.sample_diffusion(
                denoise_net=diff_mod,
                input_feature_dict=f,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                N_sample=POOL_DIFF_N_SAMPLE_PER_BATCH,
                noise_schedule=noise_schedule,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )
            torch.cuda.synchronize()
            diff_batch1_s = round(time.perf_counter() - t_d1, 4)
            if tuple(coords_b1.shape) != (
                POOL_DIFF_N_SAMPLE_PER_BATCH,
                int(cell_det_summary["n_atoms"]),
                3,
            ) or not bool(torch.isfinite(coords_b1).all().item()):
                raise NumericOrIntegrityError(f"ERR_INVALID_DIFF_BATCH1:{cell.cell_id}")
            checkpoint_fn("diff_batch1")

            # Stage 3b: Diffusion Batch 2 (S=5, N_step=200)
            seed_everything(cell_seed + 202, deterministic=True)
            t_d2 = time.perf_counter()
            coords_b2 = model.sample_diffusion(
                denoise_net=diff_mod,
                input_feature_dict=f,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                N_sample=POOL_DIFF_N_SAMPLE_PER_BATCH,
                noise_schedule=noise_schedule,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )
            torch.cuda.synchronize()
            diff_batch2_s = round(time.perf_counter() - t_d2, 4)
            if tuple(coords_b2.shape) != (
                POOL_DIFF_N_SAMPLE_PER_BATCH,
                int(cell_det_summary["n_atoms"]),
                3,
            ) or not bool(torch.isfinite(coords_b2).all().item()):
                raise NumericOrIntegrityError(f"ERR_INVALID_DIFF_BATCH2:{cell.cell_id}")
            checkpoint_fn("diff_batch2")

            del pair_z, p_lm, c_l
            pair_z = None
            p_lm = None
            c_l = None
            torch.cuda.empty_cache()

            # Stage 4: ConfidenceHead (2 x S=5, return_full_data=True)
            t_conf0 = time.perf_counter()
            for batch_coords in (coords_b1, coords_b2):
                plddt_l, pae_l, pde_l, resolved_l = model.run_confidence_head(
                    input_feature_dict=f,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    pair_mask=None,
                    x_pred_coords=batch_coords,
                    triangle_multiplicative="torch",
                    triangle_attention="torch",
                    inplace_safe=False,
                    chunk_size=chunk_size,
                )
                if not (
                    bool(torch.isfinite(plddt_l).all().item())
                    and bool(torch.isfinite(pae_l).all().item())
                    and bool(torch.isfinite(pde_l).all().item())
                    and bool(torch.isfinite(resolved_l).all().item())
                ):
                    raise NumericOrIntegrityError(
                        f"ERR_NONFINITE_CONFIDENCE_LOGITS:{cell.cell_id}"
                    )

                sc_list, full_list = sample_confidence.compute_full_data_and_summary(
                    configs=cfg,
                    pae_logits=pae_l,
                    plddt_logits=plddt_l,
                    pde_logits=pde_l,
                    contact_probs=contact_probs,
                    token_asym_id=f["asym_id"],
                    token_has_frame=f["has_frame"],
                    atom_coordinate=batch_coords,
                    atom_to_token_idx=f["atom_to_token_idx"],
                    atom_is_polymer=1 - f["is_ligand"],
                    N_recycle=POOL_N_CYCLE,
                    interested_atom_mask=None,
                    return_full_data=True,
                    mol_id=None,
                    elements_one_hot=None,
                )
                for sc, fd in zip(sc_list, full_list):
                    rs = float(sc["ranking_score"])
                    if not math.isfinite(rs):
                        raise NumericOrIntegrityError(
                            f"ERR_NONFINITE_RANKING_SCORE:{cell.cell_id}"
                        )
                    if not bool(torch.isfinite(fd["atom_plddt"]).all().item()):
                        raise NumericOrIntegrityError(
                            f"ERR_NONFINITE_ATOM_PLDDT:{cell.cell_id}"
                        )
                    decoy_ranking_scores.append(round(rs, 6))
                del plddt_l, pae_l, pde_l, resolved_l, sc_list, full_list
                torch.cuda.empty_cache()

            torch.cuda.synchronize()
            conf_s = round(time.perf_counter() - t_conf0, 4)
            conf_ckpt = checkpoint_fn("confidence_head")

            if len(decoy_ranking_scores) != POOL_TOTAL_DECOYS:
                raise NumericOrIntegrityError(
                    f"ERR_DECOY_COUNT_MISMATCH:{cell.cell_id}:got={len(decoy_ranking_scores)}"
                )
    finally:
        del f, s_inputs, s_trunk, z_trunk, contact_probs, pair_z, p_lm, c_l
        del coords_b1, coords_b2, feat_cpu
        gc.collect()
        torch.cuda.empty_cache()

    total_s = round(time.perf_counter() - t_cell_start, 4)
    vram_final = conf_ckpt["vram"]
    cell_runtime = {
        "cell_id": cell.cell_id,
        "status": STATUS_PASS_WITHIN_CAP_BYTES,
        "n_tokens": n_tokens,
        "n_atoms": int(cell_det_summary["n_atoms"]),
        "n_msa_rows": int(cell_det_summary["n_msa_rows"]),
        "chunk_size": chunk_size,
        "featurize_s": featurize_s,
        "trunk_s": trunk_s,
        "diff_batch1_s": diff_batch1_s,
        "diff_batch2_s": diff_batch2_s,
        "conf_s": conf_s,
        "total_s": total_s,
        "allocated_bytes": int(vram_final["allocated_bytes"]),
        "reserved_bytes": int(vram_final["reserved_bytes"]),
        "peak_reserved_bytes": int(vram_final["peak_reserved_bytes"]),
        "free_bytes": int(vram_final["free_bytes"]),
        "total_bytes": int(vram_final["total_bytes"]),
        "gpu_used_bytes": int(vram_final["gpu_used_bytes"]),
        "self_smi_bytes": int(vram_final["self_smi_bytes"]),
        "total_incremental_used_bytes": int(vram_final["total_incremental_used_bytes"]),
        "vram_breach_reasons": [],
        "breach_stage": None,
        "breach_reason": None,
        "all_outputs_finite": True,
        "n_decoys_scored": len(decoy_ranking_scores),
        "ranking_score_min": min(decoy_ranking_scores),
        "ranking_score_max": max(decoy_ranking_scores),
    }
    return cell_det_summary, cell_runtime


def run_gpu_live(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    """Execute authorized H800 synthetic sentinel V5 (strictly fail-closed)."""
    t_start = time.perf_counter()
    if args.skip_ckpt_sha:
        raise RuntimeError("ERR_GPU_LIVE_FORBIDS_SKIP_CKPT_SHA")

    # Gate 1: Cryptographic V5 authorization receipt & MANDATORY frozen 4-file approval manifest
    auth_info = validate_gpu_authorization_receipt_v5(
        Path(args.authorization_receipt) if args.authorization_receipt else None,
        worker_path=Path(__file__).resolve(),
        controller_path=DEFAULT_CONTROLLER_PATH,
        spec_path=DEFAULT_SPEC_PATH,
        gate0_test_path=DEFAULT_GATE0_TEST_PATH,
        approval_manifest_path=Path(args.approval_manifest) if args.approval_manifest else None,
        expected_run_id=args.run_id,
        expected_output_dir=Path(args.output).resolve().parent if args.output else None,
        expected_lock_path=Path(args.lock_file),
        check_installed_runtime_versions=True,
    )

    # Gate 2: Strictly unprivileged `nobody (65534:65534, groups=[])`
    uid_tuple = (os.getuid(), os.geteuid(), os.getgid(), os.getegid())
    groups = sorted(os.getgroups())
    if uid_tuple != (NOBODY_UID, NOBODY_UID, NOBODY_GID, NOBODY_GID) or groups != []:
        raise RuntimeError(
            f"ERR_GPU_LIVE_REQUIRES_NOBODY_UID:uid_euid_gid_egid={uid_tuple},groups={groups}"
        )

    # Gate 3: Kernel EACCES self-probe on private vault
    eacces_probe = probe_vault_eacces(VAULT_EACCES_PROBE_PATH)
    if not eacces_probe["eacces_confirmed"]:
        raise RuntimeError(f"ERR_GPU_LIVE_EACCES_PROBE_FAILED:{eacces_probe}")

    # Gate 4: Kernel seccomp network isolation verification
    net_probe = probe_network_isolation()
    if not net_probe["network_isolation_verified"]:
        raise RuntimeError(f"ERR_GPU_LIVE_NETWORK_ISOLATION_NOT_VERIFIED:{net_probe}")

    # Gate 5: Pure-stdlib CUDA env check BEFORE importing torch or locking
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError("ERR_GPU_LIVE_NO_CUDA_DEVICE:CUDA_VISIBLE_DEVICES_EMPTY")

    # Gate 6: Matrix + pinned asset SHA-256 + locked Protenix-v2 config + runtime module versions
    validate_synthetic_stress_matrix()
    assets = verify_pinned_assets(verify_sha256=True)
    cfg, cfg_summary = build_locked_protenix_v2_config()

    torch_mod = _import_torch()
    numpy_mod = _import_numpy()
    actual_torch_ver = str(torch_mod.__version__).strip()
    actual_numpy_ver = str(numpy_mod.__version__).strip()
    if actual_torch_ver != auth_info["expected_torch_version"]:
        raise RuntimeError(
            f"ERR_GPU_LIVE_TORCH_VERSION_MISMATCH:"
            f"actual={actual_torch_ver!r},receipt={auth_info['expected_torch_version']!r}"
        )
    if actual_numpy_ver != auth_info["expected_numpy_version"]:
        raise RuntimeError(
            f"ERR_GPU_LIVE_NUMPY_VERSION_MISMATCH:"
            f"actual={actual_numpy_ver!r},receipt={auth_info['expected_numpy_version']!r}"
        )
    runtime_versions = {
        "torch_version": actual_torch_ver,
        "numpy_version": actual_numpy_ver,
    }

    fp32_checks: Dict[str, Any] = {}
    ccd_cold_load_s: Optional[float] = None
    expected_feat_shas = auth_info["expected_5cell_feature_sha256s"]

    with tempfile.TemporaryDirectory(prefix="phase7_sentinel_v5_gpu_live_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        def _get_cuda_device_info() -> Dict[str, Any]:
            torch = _import_torch()
            if not torch.cuda.is_available():
                raise RuntimeError("ERR_GPU_LIVE_NO_CUDA_DEVICE")
            nonlocal fp32_checks
            fp32_checks = lock_fp32_deterministic()
            count = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            return {
                "device_count": count,
                "device_name": str(torch.cuda.get_device_name(0)),
                "device_uuid": str(props.uuid),
            }

        def _set_mem_fraction(frac: float) -> None:
            torch = _import_torch()
            torch.cuda.set_per_process_memory_fraction(float(frac), 0)

        def _load_model() -> Tuple[Any, float]:
            nonlocal ccd_cold_load_s
            ccd_cold_load_s = prewarm_ccd_cache()
            torch = _import_torch()
            return _build_raw_protenix_v2_gpu_model(cfg, torch.device("cuda:0"))

        def _read_cuda_mem() -> Dict[str, int]:
            torch = _import_torch()
            torch.cuda.synchronize()
            free_b, total_b = torch.cuda.mem_get_info()
            return {
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "free_bytes": int(free_b),
                "total_bytes": int(total_b),
            }

        def _reset_peak_mem() -> None:
            torch = _import_torch()
            torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))

        def _cleanup_cuda() -> None:
            gc.collect()
            torch = _import_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def _unload_model(m: Any) -> None:
            del m
            _cleanup_cuda()

        def _run_cell(
            cell: SyntheticCellSpec,
            cell_index: int,
            model: Any,
            checkpoint_fn: Callable[[str], Dict[str, Any]],
        ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            torch = _import_torch()
            return _execute_single_cell_gpu_live(
                cell=cell,
                cell_index=cell_index,
                model=model,
                cfg=cfg,
                device=torch.device("cuda:0"),
                work_dir=tmp_path,
                expected_feature_sha256=expected_feat_shas[cell.cell_id],
                checkpoint_fn=checkpoint_fn,
            )

        loop_res = execute_gpu_sentinel_loop(
            matrix=SYNTHETIC_STRESS_MATRIX,
            self_pid=os.getpid(),
            expected_gpu_uuid=auth_info["expected_gpu_uuid"],
            max_incremental_bytes=int(auth_info["max_incremental_bytes"]),
            min_free_bytes=int(auth_info["min_free_bytes"]),
            safety_margin_bytes=int(auth_info["safety_margin_bytes"]),
            min_required_model_headroom_bytes=MIN_REQUIRED_MODEL_HEADROOM_BYTES,
            external_drift_tolerance_bytes=int(auth_info["external_drift_tolerance_bytes"]),
            max_post_cleanup_context_bytes=int(auth_info["max_post_cleanup_context_bytes"]),
            monitor_interval_s=DEFAULT_MONITOR_INTERVAL_S,
            initial_monitor_timeout_s=DEFAULT_INITIAL_MONITOR_TIMEOUT_S,
            acquire_lock_fn=lambda: ExclusiveGpuLock(Path(args.lock_file)),
            get_cuda_device_info_fn=_get_cuda_device_info,
            query_smi_gpus_fn=query_nvidia_smi_gpus,
            query_smi_telemetry_fn=query_nvidia_smi_telemetry,
            set_memory_fraction_fn=_set_mem_fraction,
            load_model_fn=_load_model,
            read_cuda_mem_fn=_read_cuda_mem,
            reset_peak_mem_fn=_reset_peak_mem,
            cleanup_cuda_fn=_cleanup_cuda,
            run_cell_fn=_run_cell,
            unload_model_fn=_unload_model,
        )

    deterministic_payload: Dict[str, Any] = {
        "schema": WORKER_OUTPUT_SCHEMA,
        "mode": "gpu-live",
        "synthetic_only": True,
        "zero_real_pdb_access": True,
        "gpu_executed": True,
        "locked_inference_config": cfg_summary,
        "fp32_deterministic_checks": fp32_checks,
        "vram_guard_limits_bytes": {
            "max_incremental_bytes": int(auth_info["max_incremental_bytes"]),
            "min_free_bytes": int(auth_info["min_free_bytes"]),
            "safety_margin_bytes": int(auth_info["safety_margin_bytes"]),
            "min_required_model_headroom_bytes": MIN_REQUIRED_MODEL_HEADROOM_BYTES,
            "max_post_cleanup_context_bytes": int(auth_info["max_post_cleanup_context_bytes"]),
            "external_drift_tolerance_bytes": int(auth_info["external_drift_tolerance_bytes"]),
            "chunk_size_threshold_tokens": CHUNK_SIZE_TOKEN_THRESHOLD,
            "chunk_size_above_threshold": CHUNK_SIZE_ABOVE_THRESHOLD,
            "exclusive_gpu_lock_default_path": str(DEFAULT_GPU_LOCK_PATH),
        },
        "pinned_assets_contract": {
            k: {
                "path": v["path"],
                "bytes": v["bytes"],
                "expected_sha256": v["expected_sha256"],
                "sha256_verified": v["sha256_verified"],
            }
            for k, v in assets.items()
        },
        "synthetic_stress_matrix_spec": [c.to_dict() for c in SYNTHETIC_STRESS_MATRIX],
        "featurized_cells": loop_res["cell_summaries"],
    }
    det_sha256 = canonical_json_sha256(deterministic_payload)

    operational_metadata: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": auth_info["run_id"],
        "sentinel_verdict": loop_res["sentinel_verdict"],
        "exit_code": int(loop_res["exit_code"]),
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": groups,
        "hostname": platform.node(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "runtime_versions": runtime_versions,
        "sys_flags": _collect_sys_flags(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_identity": loop_res["device_identity"],
        "authorization_receipt": auth_info,
        "eacces_probe": eacces_probe,
        "network_isolation": net_probe,
        "gpu_lock_holder": loop_res["lock_holder"],
        "pre_load_baseline": loop_res["pre_load_baseline"],
        "admission": loop_res["admission"],
        "initial_monitor_gate": loop_res["initial_monitor_gate"],
        "post_load_checkpoint": loop_res["post_load_checkpoint"],
        "ccd_cold_load_s": ccd_cold_load_s,
        "model_load_calls": loop_res["model_load_calls"],
        "model_loaded": loop_res["model_loaded"],
        "model_load_s": loop_res["model_load_s"],
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        "cells_dispatched": loop_res["cells_dispatched"],
        "first_failure_reason": loop_res["first_failure_reason"],
        "first_failure_cell_id": loop_res["first_failure_cell_id"],
        "first_failure_stage": loop_res["first_failure_stage"],
        "cleanup_failure_reasons": loop_res["cleanup_failure_reasons"],
        "unload_exception": loop_res["unload_exception"],
        "final_cleanup_exception": loop_res["final_cleanup_exception"],
        "last_completed_cell_id": loop_res["last_completed_cell_id"],
        "per_cell_runtime_metrics": loop_res["per_cell_runtime_metrics"],
        "job_high_water_ledger": loop_res["job_high_water_ledger"],
        "background_monitor": loop_res["background_monitor"],
        "external_coexistence_audit": loop_res["external_coexistence_audit"],
        "post_cleanup_audit": loop_res["post_cleanup_audit"],
        "safe_operating_envelope": loop_res["safe_operating_envelope"],
        "wallclock_projections": loop_res["wallclock_projections"],
    }

    report = {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_sha256,
        "operational_metadata": operational_metadata,
    }
    if args.output:
        write_excl_json(Path(args.output), report, allow_overwrite=False)
    return report, int(loop_res["exit_code"])


# ============================================================================
# CLI Entrypoint
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1A Non-Test Synthetic 1x H800 60 GiB Sentinel Worker (V5)"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("cpu-dryrun", "gpu-live"),
        help="Execution mode: pure-CPU dry-run or authorized fail-closed GPU live sentinel.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write single-shot non-overwrite JSON report.",
    )
    parser.add_argument(
        "--authorization-receipt",
        type=str,
        default=None,
        help="Cryptographic V5 authorization receipt JSON (mandatory in --mode gpu-live).",
    )
    parser.add_argument(
        "--approval-manifest",
        type=str,
        default=None,
        help="Mandatory independent frozen V5 4-file approval manifest JSON (required in --mode gpu-live).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run_id checked against authorization receipt in --mode gpu-live.",
    )
    parser.add_argument(
        "--lock-file",
        type=str,
        default=str(DEFAULT_GPU_LOCK_PATH),
        help="Path to fixed exclusive H800 flock file.",
    )
    parser.add_argument(
        "--skip-ckpt-sha",
        action="store_true",
        help="Optional fast-test flag (cpu-dryrun ONLY): skip streaming SHA-256 of 1.8GB checkpoint.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.mode == "cpu-dryrun":
        report, rc = run_cpu_dryrun(args)
    else:
        report, rc = run_gpu_live(args)
    sys.stdout.write(report["deterministic_payload_sha256"] + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
