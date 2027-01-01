#!/usr/bin/env python3
"""
Phase 7 Stage-1A Non-Test Synthetic 1x H800 60 GiB VRAM & Wall-Clock Sentinel Worker (V1).

Strict compliance with Phase 7 Stage-1A Sentinel Contract (`PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1.md`):
- 100% deterministic synthetic RNP sequences (`SYN_512_STD`, `SYN_700_LO`, `SYN_701_HI`,
  `SYN_896_ATOMHEAVY`, `SYN_1024_DEEPMSA`) ONLY.
- ZERO access to `gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`,
  `Dev30`, `H80`, `RNA3D_0513`, or any real PDB/mmCIF/metadata files.
- ZERO imports from `ash_proj`, `phase3_rnp_wetlab`, `phase1b_ranking`, or any network library
  (`socket`, `urllib`, `requests`, `http`, `httpx`, `aiohttp`).
- ZERO `ast.Assert` statements (explicit `if ...: raise RuntimeError/ValueError` everywhere for
  100% identical behavior under `-O` and non-`-O`).
- Uses ONLY official read-only `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix`,
  unmodified `Raw protenix-v2.pt`, and verified `components.cif`.
- Supports TWO explicit modes:
    * `--mode cpu-dryrun`: strictly requires `CUDA_VISIBLE_DEVICES=""`, runs zero GPU ops,
      featurizes all 5 synthetic cells with real Protenix `SampleDictToFeatures` +
      `InferenceMSAFeaturizer`, verifies locked `Protenix-v2` config + asset hashes + VRAM guard
      + `gpu_occupier` parser helpers, and emits canonical JSON with deterministic payload separation.
    * `--mode gpu-live`: strictly FAIL-CLOSED without valid `--authorization-receipt`,
      unprivileged `nobody (65534:65534, groups=[])`, kernel `EACCES` on private vault,
      verified `protenix-v2.pt` & `components.cif` SHA-256, exclusive non-blocking `fcntl.flock`
      on `/tmp/phase7_dualtrack_h800_gpu_exclusive.lock`, and pure-FP32 deterministic lock.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import errno
import fcntl
import gc
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Deterministic FP32 and offline defaults set BEFORE importing torch or Protenix.
# Never unset or override proxy variables (preserves environment proxy contract).
PROTENIX_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix")
PROTENIX_CCD_ROOT = Path(
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root"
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

# ============================================================================
# Locked Constants & Asset Digests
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
DEFAULT_CONTROLLER_PATH = THIS_DIR / "run_phase7_h800_sentinel_controller_v1.py"
DEFAULT_SPEC_PATH = THIS_DIR / "PHASE7_STAGE1A_H800_SENTINEL_SPEC_V1.md"

NOBODY_UID = 65534
NOBODY_GID = 65534
MAX_PEAK_RESERVED_GIB = 60.0
MIN_FREE_GIB = 8.0
CHUNK_SIZE_TOKEN_THRESHOLD = 700
CHUNK_SIZE_ABOVE_THRESHOLD = 128

POOL_N_CYCLE = 10
POOL_DIFF_BATCHES = 2
POOL_DIFF_N_SAMPLE_PER_BATCH = 5
POOL_DIFF_N_STEP = 200
POOL_TOTAL_DECOYS = POOL_DIFF_BATCHES * POOL_DIFF_N_SAMPLE_PER_BATCH
FEATURE_SEED = 42
CELL_BASE_SEED = 20270101

WORKER_OUTPUT_SCHEMA = "phase7_stage1a_h800_synthetic_sentinel_report_v1"
AUTH_RECEIPT_SCHEMA = "phase7_stage1a_h800_sentinel_gpu_authorization_v1"
AUTH_STATUS_REQUIRED = "AUTHORIZED_GPU_LIVE_SENTINEL_ONLY"

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
RNA_ALPHABET = "ACGU"
VALID_A3M_CHARS = frozenset(AA_ALPHABET + "-")

STATUS_PASS_WITHIN_60GIB = "PASS_WITHIN_60GIB"
STATUS_CEILING_BREACHED_OR_OOM = "CEILING_BREACHED_OR_OOM"
STATUS_CPU_DRYRUN_ONLY = "CPU_DRYRUN_FEATURIZED_ONLY"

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


class GpuLockBusyError(RuntimeError):
    """Raised immediately when the global H800 exclusive lockfile is already held."""


class VramCeilingBreachError(RuntimeError):
    """Raised when peak reserved VRAM exceeds 60 GiB or free VRAM drops below 8 GiB."""

    def __init__(self, message: str, stage: str, vram_snapshot: Dict[str, Any]) -> None:
        super().__init__(message)
        self.stage = stage
        self.vram_snapshot = vram_snapshot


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


# ============================================================================
# Canonical JSON, Hashing, & Pure Deterministic Helpers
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


# ============================================================================
# Deterministic Synthetic RNP Sequence & A3M Generators (Zero Real PDB Data)
# ============================================================================


def _sha256_counter_stream(domain_tag: str, n_bytes: int) -> bytes:
    """Generate deterministic pseudo-random bytes via SHA-256 counter mode."""
    if n_bytes < 0:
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

    - Row 0 is `>query_{cell_id}` with the exact query `prot_seq`.
    - Rows `1..n_rows-1` encode `(row_idx - 1)` bijectively in base-19 across positions 0, 1, 2
      (19^3 = 6859 >= 512) so every homolog is mathematically guaranteed distinct from query and
      from every other homolog, surviving `RawMsa._deduplicate_sequences` with zero row loss.
    - Positions >= 10 receive deterministic ~10% AA substitutions and ~3% single-site `-` gaps
      so `MSAModule` and gap/profile features exercise realistic non-trivial distributions.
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
        # Injective base-19 encoding of (k - 1) into positions 0, 1, 2 with non-zero shift on pos 0
        # so pos 0 ALWAYS differs from query and every (d0, d1, d2) triple is unique.
        code = k - 1
        d0 = (code % 19) + 1
        d1 = (code // 19) % 19
        d2 = (code // 361) % 19
        row_chars[0] = AA_ALPHABET[(base_indices[0] + d0) % 20]
        row_chars[1] = AA_ALPHABET[(base_indices[1] + d1 + 1) % 20]
        row_chars[2] = AA_ALPHABET[(base_indices[2] + d2 + 1) % 20]

        # Deterministic substitutions (~10%) and sparse gaps (~3%) on positions >= 10
        tail_len = seq_len - 10
        stream = _sha256_counter_stream(
            f"PHASE7_STAGE1A_SENTINEL_V1|MSA|{cell_id}|{k}", tail_len * 2
        )
        for offset in range(tail_len):
            pos = 10 + offset
            gate = stream[2 * offset]
            alt = stream[2 * offset + 1]
            if gate < 8:  # ~3.1% gap
                row_chars[pos] = "-"
            elif gate < 34:  # ~10.2% substitution
                shift = (alt % 19) + 1
                row_chars[pos] = AA_ALPHABET[(base_indices[pos] + shift) % 20]

        row_seq = "".join(row_chars)
        if len(row_seq) != seq_len:
            raise RuntimeError(f"ERR_A3M_ROW_LENGTH_MISMATCH:{cell_id}:{k}")
        if row_seq in seen_rows:
            raise RuntimeError(f"ERR_A3M_DUPLICATE_ROW:{cell_id}:{k}")
        if all(ch == "-" for ch in row_seq):
            raise RuntimeError(f"ERR_A3M_ALL_GAP_ROW:{cell_id}:{k}")
        if any(ch not in VALID_A3M_CHARS for ch in row_seq):
            raise RuntimeError(f"ERR_A3M_INVALID_CHAR:{cell_id}:{k}")
        seen_rows.add(row_seq)
        lines.append(f">syn_{cell_id}_{k:04d}")
        lines.append(row_seq)

    if len(seen_rows) != n_rows:
        raise RuntimeError(
            f"ERR_A3M_UNIQUE_ROW_COUNT_MISMATCH:{cell_id}:got={len(seen_rows)},expected={n_rows}"
        )
    return "\n".join(lines) + "\n"


def validate_synthetic_stress_matrix(
    matrix: Sequence[SyntheticCellSpec] = SYNTHETIC_STRESS_MATRIX,
) -> None:
    """Validate all invariants of the locked 5-cell synthetic stress matrix."""
    if len(matrix) != 5:
        raise RuntimeError(f"ERR_MATRIX_SIZE_NOT_5:{len(matrix)}")
    seen_ids: set[str] = set()
    for cell in matrix:
        if cell.cell_id in seen_ids:
            raise RuntimeError(f"ERR_DUPLICATE_CELL_ID:{cell.cell_id}")
        seen_ids.add(cell.cell_id)
        if not cell.cell_id.startswith("SYN_"):
            raise RuntimeError(f"ERR_NON_SYNTHETIC_CELL_ID:{cell.cell_id}")
        if cell.n_protein_aa + cell.n_rna_nt != cell.n_tokens:
            raise RuntimeError(
                f"ERR_TOKEN_SUM_MISMATCH:{cell.cell_id}:"
                f"{cell.n_protein_aa}+{cell.n_rna_nt}!={cell.n_tokens}"
            )
        if compute_chunk_size(cell.n_tokens) != cell.expected_chunk_size:
            raise RuntimeError(
                f"ERR_CHUNK_SIZE_MISMATCH:{cell.cell_id}:"
                f"expected={cell.expected_chunk_size},computed={compute_chunk_size(cell.n_tokens)}"
            )


# ============================================================================
# Global Exclusive GPU Lock (`fcntl.flock(LOCK_EX | LOCK_NB)`)
# ============================================================================


class ExclusiveGpuLock:
    """Non-blocking exclusive advisory flock serializing Track A & Track B H800 jobs."""

    def __init__(self, lock_path: Path = DEFAULT_GPU_LOCK_PATH) -> None:
        self.lock_path = Path(lock_path)
        self._fd: Optional[int] = None

    def acquire(self) -> Dict[str, Any]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Open without O_CREAT first so sticky-bit /tmp (fs.protected_regular) works cleanly
        # when an existing lockfile is owned by another UID with 0666 permissions.
        try:
            fd = os.open(str(self.lock_path), os.O_RDWR)
        except FileNotFoundError:
            fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o666)
            try:
                os.fchmod(fd, 0o666)
            except PermissionError:
                pass
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise GpuLockBusyError(
                f"GPU_LOCK_BUSY: exclusive H800 lock already held at {self.lock_path}"
            ) from exc
        except Exception:
            os.close(fd)
            raise

        self._fd = fd
        holder = {
            "lock_path": str(self.lock_path),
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
# Hard 60 GiB VRAM Ceiling Guard & `gpu_occupier.py` Non-Interference Audit
# ============================================================================


def evaluate_vram_guard(
    *,
    allocated_gib: float,
    reserved_gib: float,
    peak_reserved_gib: float,
    free_gib: float,
    total_gib: float,
    max_reserved_gib: float = MAX_PEAK_RESERVED_GIB,
    min_free_gib: float = MIN_FREE_GIB,
    oom_triggered: bool = False,
) -> Dict[str, Any]:
    """Pure deterministic evaluation of the hard 60 GiB incremental VRAM & 8 GiB free guard."""
    vals = {
        "allocated_gib": float(allocated_gib),
        "reserved_gib": float(reserved_gib),
        "peak_reserved_gib": float(peak_reserved_gib),
        "free_gib": float(free_gib),
        "total_gib": float(total_gib),
        "max_reserved_gib": float(max_reserved_gib),
        "min_free_gib": float(min_free_gib),
    }
    for k, v in vals.items():
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"ERR_INVALID_VRAM_METRIC:{k}={v!r}")

    breach_reasons: List[str] = []
    if oom_triggered:
        breach_reasons.append("CUDA_OOM")
    if vals["peak_reserved_gib"] > vals["max_reserved_gib"]:
        breach_reasons.append("PEAK_RESERVED_EXCEEDED_60GIB")
    if vals["free_gib"] < vals["min_free_gib"]:
        breach_reasons.append("FREE_VRAM_BELOW_8GIB")

    passed = len(breach_reasons) == 0
    return {
        "status": STATUS_PASS_WITHIN_60GIB if passed else STATUS_CEILING_BREACHED_OR_OOM,
        "passed": passed,
        "oom_triggered": bool(oom_triggered),
        "breach_reasons": breach_reasons,
        "allocated_gib": round(vals["allocated_gib"], 4),
        "reserved_gib": round(vals["reserved_gib"], 4),
        "peak_reserved_gib": round(vals["peak_reserved_gib"], 4),
        "free_gib": round(vals["free_gib"], 4),
        "total_gib": round(vals["total_gib"], 4),
        "max_reserved_gib": round(vals["max_reserved_gib"], 4),
        "min_free_gib": round(vals["min_free_gib"], 4),
    }


def parse_nvidia_smi_compute_apps(csv_text: str) -> List[Dict[str, Any]]:
    """
    Parse output of:
      `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits`
    into structured dictionaries.
    """
    procs: List[Dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"ERR_NVIDIA_SMI_MALFORMED_LINE:{line!r}")
        pid = int(parts[0])
        proc_name = ",".join(parts[1:-1]).strip()
        mem_str = parts[-1]
        if mem_str in ("[N/A]", "N/A", ""):
            used_mib: Optional[float] = None
        else:
            used_mib = float(mem_str)
        procs.append(
            {
                "pid": pid,
                "process_name": proc_name,
                "used_gpu_memory_mib": used_mib,
                "cmdline": None,
            }
        )
    return procs


def _read_proc_cmdline_best_effort(pid: int) -> Optional[str]:
    """Read /proc/<pid>/cmdline read-only; return None if inaccessible or vanished."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return " ".join(part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part)


def query_nvidia_smi_compute_apps() -> Dict[str, Any]:
    """Query active GPU compute apps via `nvidia-smi` (invoked ONLY in `gpu-live` mode)."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ERR_NVIDIA_SMI_FAILED:rc={proc.returncode},stderr={proc.stderr.strip()!r}"
        )
    apps = parse_nvidia_smi_compute_apps(proc.stdout)
    for app in apps:
        app["cmdline"] = _read_proc_cmdline_best_effort(app["pid"])
    return {
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "apps": apps,
    }


def _is_occupier_proc(app: Dict[str, Any], occupier_pattern: str = "gpu_occupier") -> bool:
    pname = str(app.get("process_name") or "")
    cmdline = str(app.get("cmdline") or "")
    return (occupier_pattern in pname) or (occupier_pattern in cmdline)


def evaluate_gpu_occupier_non_interference(
    *,
    initial_apps: Sequence[Dict[str, Any]],
    current_apps: Sequence[Dict[str, Any]],
    self_pid: int,
    occupier_pattern: str = "gpu_occupier",
) -> Dict[str, Any]:
    """Verify every pre-existing `gpu_occupier` PID remains alive and track self GPU memory."""
    init_occ = {
        int(a["pid"]): dict(a)
        for a in initial_apps
        if int(a["pid"]) != self_pid and _is_occupier_proc(a, occupier_pattern)
    }
    curr_by_pid = {int(a["pid"]): dict(a) for a in current_apps}

    missing_occ_pids = sorted(pid for pid in init_occ if pid not in curr_by_pid)
    alive_occ = [
        {
            "pid": pid,
            "initial_used_gpu_memory_mib": init_occ[pid].get("used_gpu_memory_mib"),
            "current_used_gpu_memory_mib": curr_by_pid[pid].get("used_gpu_memory_mib"),
            "process_name": curr_by_pid[pid].get("process_name"),
        }
        for pid in sorted(init_occ)
        if pid in curr_by_pid
    ]
    self_entry = curr_by_pid.get(self_pid)
    self_mib = None if self_entry is None else self_entry.get("used_gpu_memory_mib")
    non_interference_ok = len(missing_occ_pids) == 0

    return {
        "occupier_pattern": occupier_pattern,
        "initial_occupier_pids": sorted(init_occ.keys()),
        "alive_occupier_records": alive_occ,
        "missing_occupier_pids": missing_occ_pids,
        "non_interference_ok": non_interference_ok,
        "self_pid": self_pid,
        "self_nvidia_smi_proc_mib": self_mib,
        "external_compute_pids_current": sorted(
            pid for pid in curr_by_pid if pid != self_pid
        ),
    }


# ============================================================================
# Privilege, Kernel EACCES Self-Probe, & Fail-Closed Authorization Receipt
# ============================================================================


def probe_vault_eacces(vault_path: Path = VAULT_EACCES_PROBE_PATH) -> Dict[str, Any]:
    """
    Verify kernel-enforced `EACCES` on the sealed private vault when running as `nobody`.

    IMPORTANT: When invoked as `root (uid == 0)`, this probe MUST NEVER call `os.listdir` on
    the vault path (zero vault access as root!); it reports `SKIPPED_ROOT_CALLER_NO_VAULT_READ`.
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


def validate_gpu_authorization_receipt(
    receipt_path: Optional[Path],
    *,
    worker_path: Path = Path(__file__).resolve(),
    controller_path: Path = DEFAULT_CONTROLLER_PATH,
    spec_path: Path = DEFAULT_SPEC_PATH,
) -> Dict[str, Any]:
    """Fail-closed validation of the cryptographic GPU-live authorization receipt."""
    if receipt_path is None:
        raise RuntimeError(
            "ERR_GPU_LIVE_MISSING_AUTH_RECEIPT:"
            " --mode gpu-live is strictly unauthorized without --authorization-receipt"
        )
    raw_path = Path(receipt_path)
    try:
        st = os.lstat(str(raw_path))
    except FileNotFoundError as exc:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_NOT_FOUND:{raw_path}") from exc
    if os.path.islink(str(raw_path)) or not raw_path.is_file():
        raise RuntimeError(f"ERR_AUTH_RECEIPT_NOT_REGULAR_FILE:{raw_path}")
    if st.st_size <= 0 or st.st_size > 1_048_576:
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_SIZE:{st.st_size}")

    doc = load_json_strict(raw_path)
    if not isinstance(doc, dict):
        raise RuntimeError("ERR_AUTH_RECEIPT_NOT_OBJECT")
    if doc.get("schema") != AUTH_RECEIPT_SCHEMA:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_SCHEMA_MISMATCH:got={doc.get('schema')!r},expected={AUTH_RECEIPT_SCHEMA!r}"
        )
    if doc.get("authorization_status") != AUTH_STATUS_REQUIRED:
        raise RuntimeError(
            f"ERR_AUTH_RECEIPT_STATUS_DENIED:{doc.get('authorization_status')!r}"
        )
    authorized_by = doc.get("authorized_by")
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise RuntimeError("ERR_AUTH_RECEIPT_MISSING_AUTHORIZED_BY")
    if doc.get("synthetic_only_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_SYNTHETIC_ONLY_NOT_CONFIRMED")
    if doc.get("zero_real_pdb_access_confirmed") is not True:
        raise RuntimeError("ERR_AUTH_RECEIPT_ZERO_REAL_PDB_NOT_CONFIRMED")

    max_vram = doc.get("max_peak_reserved_gib")
    min_free = doc.get("min_free_gib")
    if (
        isinstance(max_vram, bool)
        or not isinstance(max_vram, (int, float))
        or not math.isfinite(float(max_vram))
        or float(max_vram) <= 0.0
        or float(max_vram) > MAX_PEAK_RESERVED_GIB
    ):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_MAX_VRAM:{max_vram!r}")
    if (
        isinstance(min_free, bool)
        or not isinstance(min_free, (int, float))
        or not math.isfinite(float(min_free))
        or float(min_free) < MIN_FREE_GIB
    ):
        raise RuntimeError(f"ERR_AUTH_RECEIPT_INVALID_MIN_FREE:{min_free!r}")

    bindings = (
        ("worker_sha256", Path(worker_path)),
        ("controller_sha256", Path(controller_path)),
        ("spec_sha256", Path(spec_path)),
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

    return {
        "receipt_path": str(raw_path.resolve()),
        "receipt_sha256": sha256_file(raw_path),
        "schema": AUTH_RECEIPT_SCHEMA,
        "authorized_by": authorized_by.strip(),
        "authorization_status": AUTH_STATUS_REQUIRED,
        "max_peak_reserved_gib": float(max_vram),
        "min_free_gib": float(min_free),
        "verified_hashes": verified_hashes,
    }


# ============================================================================
# Pure FP32 Determinism Lock & Self-Contained Protenix-v2 Config Builder
# ============================================================================


def lock_fp32_deterministic() -> Dict[str, Any]:
    """Enforce and verify pure FP32 deterministic CUDA/PyTorch execution (TF32 OFF, Math SDPA)."""
    torch = _import_torch()
    if os.environ.get("LAYERNORM_TYPE") != "torch":
        raise RuntimeError(
            f"ERR_LAYERNORM_TYPE_NOT_TORCH:{os.environ.get('LAYERNORM_TYPE')!r}"
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError(
            f"ERR_CUBLAS_WORKSPACE_CONFIG:{os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError(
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
        raise RuntimeError(f"ERR_FP32_DETERMINISTIC_LOCK_FAILED:{failed}")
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

    # Lock exact Phase 7 inference parameters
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

    # Explicit structural verification (zero ast.Assert)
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
        raise RuntimeError(f"ERR_LOCKED_PROTENIX_CONFIG_MISMATCH:{failed}")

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
        raise RuntimeError("ERR_CCD_PREWARM_FAILED")
    return round(time.perf_counter() - t0, 4)


def featurize_synthetic_cell(
    cell: SyntheticCellSpec,
    work_dir: Path,
    *,
    feature_seed: int = FEATURE_SEED,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build deterministic synthetic RNP sequences + A3M and run unmodified Protenix featurization:
      `SampleDictToFeatures` + `InferenceMSAFeaturizer` + `make_dummy_feature` + `data_type_transform`.
    Returns `(feat_cpu, deterministic_cell_summary)`.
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
        raise RuntimeError(
            f"ERR_FEAT_N_TOKENS_MISMATCH:{cell.cell_id}:got={n_tokens},expected={cell.n_tokens}"
        )
    if chunk_size != cell.expected_chunk_size:
        raise RuntimeError(
            f"ERR_FEAT_CHUNK_SIZE_MISMATCH:{cell.cell_id}:got={chunk_size},expected={cell.expected_chunk_size}"
        )
    if prot_unpaired != cell.msa_a3m_rows:
        raise RuntimeError(
            f"ERR_FEAT_PROT_UNPAIRED_MISMATCH:{cell.cell_id}:"
            f"got={prot_unpaired},expected={cell.msa_a3m_rows}"
        )
    if n_msa_rows < cell.msa_a3m_rows:
        raise RuntimeError(
            f"ERR_FEAT_N_MSA_ROWS_TOO_SMALL:{cell.cell_id}:"
            f"got={n_msa_rows},min_expected={cell.msa_a3m_rows}"
        )
    if rna_unpaired != 1:
        raise RuntimeError(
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
        raise RuntimeError(f"ERR_FEAT_NONFINITE_TENSOR:{cell.cell_id}")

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
# Safe Operating Envelope & Track A / Track B Wall-Clock Projections
# ============================================================================


def compute_safe_envelope_and_projections(
    cell_runtime_records: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute exact safe operating envelope and per-target Track A/B wall-clock projections."""
    by_id = {str(r["cell_id"]): r for r in cell_runtime_records}
    passing = [r for r in cell_runtime_records if r.get("status") == STATUS_PASS_WITHIN_60GIB]
    failed = [r for r in cell_runtime_records if r.get("status") != STATUS_PASS_WITHIN_60GIB]

    max_passing_tokens = max((int(r["n_tokens"]) for r in passing), default=0)
    peak_reserved_passing = max(
        (float(r["peak_reserved_gib"]) for r in passing), default=0.0
    )
    min_free_passing = min((float(r["free_gib"]) for r in passing), default=0.0)

    def _passed(cid: str) -> bool:
        rec = by_id.get(cid)
        return bool(rec is not None and rec.get("status") == STATUS_PASS_WITHIN_60GIB)

    envelope = {
        "n_cells_total": len(cell_runtime_records),
        "n_cells_passed": len(passing),
        "n_cells_failed": len(failed),
        "failed_cell_ids": [str(r["cell_id"]) for r in failed],
        "all_5_cells_passed": len(passing) == len(SYNTHETIC_STRESS_MATRIX),
        "max_passing_tokens": max_passing_tokens,
        "boundary_700_unchunked_passed": _passed("SYN_700_LO"),
        "boundary_701_chunked_passed": _passed("SYN_701_HI"),
        "atomheavy_896_passed": _passed("SYN_896_ATOMHEAVY"),
        "cap_1024_deepmsa_passed": _passed("SYN_1024_DEEPMSA"),
        "max_peak_reserved_gib_across_passing": round(peak_reserved_passing, 4),
        "min_free_gib_across_passing": round(min_free_passing, 4),
        "vram_ceiling_gib": MAX_PEAK_RESERVED_GIB,
        "min_free_ceiling_gib": MIN_FREE_GIB,
    }

    per_tier_projections: List[Dict[str, Any]] = []
    for rec in passing:
        total_s = float(rec["total_s"])
        per_tier_projections.append(
            {
                "cell_id": str(rec["cell_id"]),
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
        "pool_contract": "C10 + 2xS5/200 + ConfidenceHead (S=10, need_atom_confidence=True, Hpolish=OFF)",
        "note": (
            "Steady-state amortized per-target wall-clock excludes one-time process startup "
            "(ccd_cold_load_s + model_load_s) and reflects shared Track A & Track B base S=10 pool generation."
        ),
        "per_tier_projections": per_tier_projections,
    }
    return envelope, projections


# ============================================================================
# Asset Verification Helper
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
            raise RuntimeError(f"ERR_PINNED_ASSET_MISSING:{name}:{path}")
        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            raise RuntimeError(f"ERR_PINNED_ASSET_EMPTY:{name}:{path}")
        if verify_sha256:
            actual_sha = sha256_file(path)
            if actual_sha != expected_sha:
                raise RuntimeError(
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


# ============================================================================
# CPU Dry-Run Mode (Zero GPU Execution, Strictly `CUDA_VISIBLE_DEVICES=""`)
# ============================================================================


def _run_guard_self_checks() -> Dict[str, Any]:
    """Run pure-Python deterministic checks of VRAM guard & gpu_occupier parser."""
    g_pass = evaluate_vram_guard(
        allocated_gib=52.0,
        reserved_gib=59.9,
        peak_reserved_gib=59.9,
        free_gib=8.1,
        total_gib=80.0,
    )
    g_hi = evaluate_vram_guard(
        allocated_gib=55.0,
        reserved_gib=60.01,
        peak_reserved_gib=60.01,
        free_gib=12.0,
        total_gib=80.0,
    )
    g_lowfree = evaluate_vram_guard(
        allocated_gib=48.0,
        reserved_gib=50.0,
        peak_reserved_gib=50.0,
        free_gib=7.99,
        total_gib=80.0,
    )
    g_oom = evaluate_vram_guard(
        allocated_gib=58.0,
        reserved_gib=59.0,
        peak_reserved_gib=59.0,
        free_gib=10.0,
        total_gib=80.0,
        oom_triggered=True,
    )
    if not (
        g_pass["passed"] is True
        and g_pass["status"] == STATUS_PASS_WITHIN_60GIB
        and g_hi["passed"] is False
        and "PEAK_RESERVED_EXCEEDED_60GIB" in g_hi["breach_reasons"]
        and g_lowfree["passed"] is False
        and "FREE_VRAM_BELOW_8GIB" in g_lowfree["breach_reasons"]
        and g_oom["passed"] is False
        and "CUDA_OOM" in g_oom["breach_reasons"]
    ):
        raise RuntimeError("ERR_VRAM_GUARD_SELF_CHECK_FAILED")

    parsed_init = parse_nvidia_smi_compute_apps(
        "12345, python /opt/gpu_occupier.py, 10240\n"
    )
    parsed_curr = parse_nvidia_smi_compute_apps(
        "12345, python /opt/gpu_occupier.py, 10240\n"
        "99999, python phase7_h800_synthetic_sentinel_worker_v1.py, 24576\n"
    )
    occ_ok = evaluate_gpu_occupier_non_interference(
        initial_apps=parsed_init, current_apps=parsed_curr, self_pid=99999
    )
    occ_miss = evaluate_gpu_occupier_non_interference(
        initial_apps=parsed_init,
        current_apps=parsed_curr[1:],
        self_pid=99999,
    )
    if not (
        occ_ok["non_interference_ok"] is True
        and occ_ok["self_nvidia_smi_proc_mib"] == 24576.0
        and occ_miss["non_interference_ok"] is False
        and occ_miss["missing_occupier_pids"] == [12345]
    ):
        raise RuntimeError("ERR_GPU_OCCUPIER_SELF_CHECK_FAILED")

    return {
        "vram_guard_4case_matrix_passed": True,
        "gpu_occupier_non_interference_parser_passed": True,
    }


def _collect_sys_flags() -> Dict[str, int]:
    return {
        "isolated": int(sys.flags.isolated),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
        "ignore_environment": int(sys.flags.ignore_environment),
        "optimize": int(sys.flags.optimize),
    }


def run_cpu_dryrun(args: argparse.Namespace) -> Dict[str, Any]:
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
    guard_checks = _run_guard_self_checks()
    eacces_probe = probe_vault_eacces(VAULT_EACCES_PROBE_PATH)

    ccd_cold_load_s = prewarm_ccd_cache()

    cell_summaries: List[Dict[str, Any]] = []
    cell_runtime: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="phase7_sentinel_cpu_dryrun_") as tmp_dir:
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
        "vram_guard_limits": {
            "max_peak_reserved_gib": MAX_PEAK_RESERVED_GIB,
            "min_free_gib": MIN_FREE_GIB,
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
        "sys_flags": _collect_sys_flags(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "skip_ckpt_sha": bool(args.skip_ckpt_sha),
        "ccd_cold_load_s": ccd_cold_load_s,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        "eacces_probe": eacces_probe,
        "per_cell_runtime_metrics": cell_runtime,
    }

    report = {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_sha256,
        "operational_metadata": operational_metadata,
    }
    if args.output:
        write_excl_json(Path(args.output), report, allow_overwrite=False)
    return report


# ============================================================================
# GPU Live Mode (Strictly Fail-Closed Until Codex #1 Authorization Receipt)
# ============================================================================


def _snapshot_cuda_vram(
    *,
    max_reserved_gib: float,
    min_free_gib: float,
    oom_triggered: bool = False,
) -> Dict[str, Any]:
    """Read live CUDA memory metrics + evaluate hard 60 GiB ceiling guard."""
    torch = _import_torch()
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    alloc_b = torch.cuda.memory_allocated()
    res_b = torch.cuda.memory_reserved()
    peak_res_b = torch.cuda.max_memory_reserved()
    gib = float(1024 ** 3)
    return evaluate_vram_guard(
        allocated_gib=alloc_b / gib,
        reserved_gib=res_b / gib,
        peak_reserved_gib=peak_res_b / gib,
        free_gib=free_b / gib,
        total_gib=total_b / gib,
        max_reserved_gib=max_reserved_gib,
        min_free_gib=min_free_gib,
        oom_triggered=oom_triggered,
    )


def _enforce_vram_checkpoint(
    stage: str, *, max_reserved_gib: float, min_free_gib: float
) -> Dict[str, Any]:
    snap = _snapshot_cuda_vram(
        max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
    )
    if not snap["passed"]:
        raise VramCeilingBreachError(
            f"VRAM_CEILING_BREACHED at stage={stage}: {snap}",
            stage=stage,
            vram_snapshot=snap,
        )
    return snap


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
        raise RuntimeError("ERR_PROTENIX_CKPT_MISSING_MODEL_KEY")
    raw_sd = {
        k.removeprefix("module."): v for k, v in ckpt_obj["model"].items()
    }
    model.load_state_dict(raw_sd, strict=True)
    del raw_sd, ckpt_obj
    model.float().to(device).eval().requires_grad_(False)
    torch.cuda.synchronize()
    return model, round(time.perf_counter() - t0, 4)


def _execute_single_cell_gpu(
    *,
    cell: SyntheticCellSpec,
    cell_index: int,
    model: Any,
    cfg: Any,
    device: Any,
    work_dir: Path,
    max_reserved_gib: float,
    min_free_gib: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one synthetic cell through C10 trunk + 2xS5/200 diffusion + ConfidenceHead (S=10)."""
    torch = _import_torch()
    with torch.no_grad():
        return _execute_single_cell_gpu_nograd(
            cell=cell,
            cell_index=cell_index,
            model=model,
            cfg=cfg,
            device=device,
            work_dir=work_dir,
            max_reserved_gib=max_reserved_gib,
            min_free_gib=min_free_gib,
        )


def _execute_single_cell_gpu_nograd(
    *,
    cell: SyntheticCellSpec,
    cell_index: int,
    model: Any,
    cfg: Any,
    device: Any,
    work_dir: Path,
    max_reserved_gib: float,
    min_free_gib: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """No-grad implementation of single-cell synthetic H800 sentinel execution."""
    torch = _import_torch()
    _ensure_protenix_on_sys_path()
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t_cell_start = time.perf_counter()
    t_feat0 = time.perf_counter()
    feat_cpu, cell_det_summary = featurize_synthetic_cell(
        cell, work_dir / cell.cell_id, feature_seed=FEATURE_SEED
    )
    featurize_s = round(time.perf_counter() - t_feat0, 4)
    n_tokens = int(cell_det_summary["n_tokens"])
    chunk_size = compute_chunk_size(n_tokens)

    cfg.infer_setting.chunk_size = chunk_size
    cfg.infer_setting.sample_diffusion_chunk_size = POOL_DIFF_N_SAMPLE_PER_BATCH

    stage = "move_features"
    trunk_s: Optional[float] = None
    diff_batch1_s: Optional[float] = None
    diff_batch2_s: Optional[float] = None
    conf_s: Optional[float] = None
    stage_vram: Dict[str, Dict[str, Any]] = {}
    all_outputs_finite = False
    decoy_ranking_scores: List[float] = []
    breach_stage: Optional[str] = None
    breach_reason: Optional[str] = None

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

    try:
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
        stage = "trunk_c10"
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
            raise RuntimeError(f"ERR_NONFINITE_TRUNK_OUTPUT:{cell.cell_id}")

        # Release MSA/template tensors after trunk, matching stock Protenix._main_inference_loop
        for k in list(f.keys()):
            if "template_" in k or k in (
                "msa",
                "has_deletion",
                "deletion_value",
                "profile",
                "deletion_mean",
            ):
                del f[k]
        stage_vram[stage] = _enforce_vram_checkpoint(
            stage, max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )

        # Prepare distogram contact_probs & diffusion shared vars cache
        stage = "diffusion_cache"
        distogram_logits = model.distogram_head(z_trunk)
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=distogram_logits,
            **sample_confidence.get_bin_params(cfg.loss.distogram),
        )
        del distogram_logits

        diff_mod = model.diffusion_module
        pair_z = diff_mod.diffusion_conditioning.prepare_cache(
            f["relp"], z_trunk, False
        )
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
        stage_vram[stage] = _enforce_vram_checkpoint(
            stage, max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )

        # Stage 2a: Diffusion Batch 1 (S=5, N_step=200)
        stage = "diff_batch1"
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
            raise RuntimeError(f"ERR_INVALID_DIFF_BATCH1:{cell.cell_id}")
        stage_vram[stage] = _enforce_vram_checkpoint(
            stage, max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )

        # Stage 2b: Diffusion Batch 2 (S=5, N_step=200)
        stage = "diff_batch2"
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
            raise RuntimeError(f"ERR_INVALID_DIFF_BATCH2:{cell.cell_id}")
        stage_vram[stage] = _enforce_vram_checkpoint(
            stage, max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )

        # Release diffusion conditioning caches before ConfidenceHead
        del pair_z, p_lm, c_l
        pair_z = None
        p_lm = None
        c_l = None
        torch.cuda.empty_cache()

        # Stage 3: ConfidenceHead + compute_full_data_and_summary (2 x S=5, return_full_data=True)
        stage = "confidence_head"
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
                raise RuntimeError(f"ERR_NONFINITE_CONFIDENCE_LOGITS:{cell.cell_id}")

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
                    raise RuntimeError(f"ERR_NONFINITE_RANKING_SCORE:{cell.cell_id}")
                if not bool(torch.isfinite(fd["atom_plddt"]).all().item()):
                    raise RuntimeError(f"ERR_NONFINITE_ATOM_PLDDT:{cell.cell_id}")
                decoy_ranking_scores.append(round(rs, 6))
            del plddt_l, pae_l, pde_l, resolved_l, sc_list, full_list
            torch.cuda.empty_cache()

        torch.cuda.synchronize()
        conf_s = round(time.perf_counter() - t_conf0, 4)
        stage_vram[stage] = _enforce_vram_checkpoint(
            stage, max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )

        if len(decoy_ranking_scores) != POOL_TOTAL_DECOYS:
            raise RuntimeError(
                f"ERR_DECOY_COUNT_MISMATCH:{cell.cell_id}:got={len(decoy_ranking_scores)}"
            )
        all_outputs_finite = True
        final_vram = _snapshot_cuda_vram(
            max_reserved_gib=max_reserved_gib, min_free_gib=min_free_gib
        )
        cell_status = final_vram["status"]

    except VramCeilingBreachError as exc:
        breach_stage = exc.stage
        breach_reason = ";".join(exc.vram_snapshot.get("breach_reasons", []))
        final_vram = exc.vram_snapshot
        cell_status = STATUS_CEILING_BREACHED_OR_OOM
    except torch.cuda.OutOfMemoryError as exc:
        breach_stage = stage
        breach_reason = f"CUDA_OOM:{exc}"
        final_vram = _snapshot_cuda_vram(
            max_reserved_gib=max_reserved_gib,
            min_free_gib=min_free_gib,
            oom_triggered=True,
        )
        cell_status = STATUS_CEILING_BREACHED_OR_OOM
    finally:
        del f, s_inputs, s_trunk, z_trunk, contact_probs, pair_z, p_lm, c_l
        del coords_b1, coords_b2, feat_cpu
        gc.collect()
        torch.cuda.empty_cache()

    total_s = round(time.perf_counter() - t_cell_start, 4)
    cell_runtime = {
        "cell_id": cell.cell_id,
        "status": cell_status,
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
        "allocated_gib": final_vram["allocated_gib"],
        "reserved_gib": final_vram["reserved_gib"],
        "peak_reserved_gib": final_vram["peak_reserved_gib"],
        "free_gib": final_vram["free_gib"],
        "total_gib": final_vram["total_gib"],
        "vram_breach_reasons": final_vram["breach_reasons"],
        "breach_stage": breach_stage,
        "breach_reason": breach_reason,
        "stage_vram_checkpoints": stage_vram,
        "all_outputs_finite": all_outputs_finite,
        "n_decoys_scored": len(decoy_ranking_scores),
        "ranking_score_min": min(decoy_ranking_scores) if decoy_ranking_scores else None,
        "ranking_score_max": max(decoy_ranking_scores) if decoy_ranking_scores else None,
    }
    return cell_det_summary, cell_runtime


def run_gpu_live(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute authorized H800 synthetic sentinel (strictly fail-closed)."""
    t_start = time.perf_counter()
    if args.skip_ckpt_sha:
        raise RuntimeError("ERR_GPU_LIVE_FORBIDS_SKIP_CKPT_SHA")

    # Gate 1: Cryptographic authorization receipt
    auth_info = validate_gpu_authorization_receipt(
        Path(args.authorization_receipt) if args.authorization_receipt else None,
        worker_path=Path(__file__).resolve(),
        controller_path=DEFAULT_CONTROLLER_PATH,
        spec_path=DEFAULT_SPEC_PATH,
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

    # Gate 4: CUDA availability (pure-stdlib env check BEFORE importing torch!)
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError("ERR_GPU_LIVE_NO_CUDA_DEVICE:CUDA_VISIBLE_DEVICES_EMPTY")
    torch = _import_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("ERR_GPU_LIVE_NO_CUDA_DEVICE")

    # Gate 5: Asset SHA-256 verification + config + FP32 determinism lock
    validate_synthetic_stress_matrix()
    assets = verify_pinned_assets(verify_sha256=True)
    cfg, cfg_summary = build_locked_protenix_v2_config()
    fp32_checks = lock_fp32_deterministic()

    max_res_gib = min(MAX_PEAK_RESERVED_GIB, float(auth_info["max_peak_reserved_gib"]))
    min_free_gib = max(MIN_FREE_GIB, float(auth_info["min_free_gib"]))

    # Gate 6: Global exclusive H800 flock
    gpu_lock = ExclusiveGpuLock(Path(args.lock_file))
    with gpu_lock as lock_holder:
        initial_smi = query_nvidia_smi_compute_apps()
        ccd_cold_load_s = prewarm_ccd_cache()
        device = torch.device("cuda:0")
        model, model_load_s = _build_raw_protenix_v2_gpu_model(cfg, device)

        cell_summaries: List[Dict[str, Any]] = []
        cell_runtime_records: List[Dict[str, Any]] = []
        occupier_audits: List[Dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="phase7_sentinel_gpu_live_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for idx, cell in enumerate(SYNTHETIC_STRESS_MATRIX):
                cell_det, cell_rt = _execute_single_cell_gpu(
                    cell=cell,
                    cell_index=idx,
                    model=model,
                    cfg=cfg,
                    device=device,
                    work_dir=tmp_path,
                    max_reserved_gib=max_res_gib,
                    min_free_gib=min_free_gib,
                )
                post_smi = query_nvidia_smi_compute_apps()
                occ_audit = evaluate_gpu_occupier_non_interference(
                    initial_apps=initial_smi["apps"],
                    current_apps=post_smi["apps"],
                    self_pid=os.getpid(),
                )
                cell_rt["nvidia_smi_proc_mib"] = occ_audit["self_nvidia_smi_proc_mib"]
                cell_rt["gpu_occupier_non_interference_ok"] = occ_audit[
                    "non_interference_ok"
                ]
                cell_summaries.append(cell_det)
                cell_runtime_records.append(cell_rt)
                occupier_audits.append(
                    {"after_cell_id": cell.cell_id, **occ_audit}
                )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    envelope, projections = compute_safe_envelope_and_projections(cell_runtime_records)
    all_occ_ok = all(a["non_interference_ok"] for a in occupier_audits)

    deterministic_payload: Dict[str, Any] = {
        "schema": WORKER_OUTPUT_SCHEMA,
        "mode": "gpu-live",
        "synthetic_only": True,
        "zero_real_pdb_access": True,
        "gpu_executed": True,
        "locked_inference_config": cfg_summary,
        "fp32_deterministic_checks": fp32_checks,
        "vram_guard_limits": {
            "max_peak_reserved_gib": max_res_gib,
            "min_free_gib": min_free_gib,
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
        "groups": groups,
        "hostname": platform.node(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "sys_flags": _collect_sys_flags(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "authorization_receipt": auth_info,
        "eacces_probe": eacces_probe,
        "gpu_lock_holder": lock_holder,
        "ccd_cold_load_s": ccd_cold_load_s,
        "model_load_s": model_load_s,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        "per_cell_runtime_metrics": cell_runtime_records,
        "gpu_occupier_audit": {
            "initial_snapshot": initial_smi,
            "per_cell_audits": occupier_audits,
            "all_cells_non_interference_ok": all_occ_ok,
        },
        "safe_operating_envelope": envelope,
        "wallclock_projections": projections,
    }

    report = {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": det_sha256,
        "operational_metadata": operational_metadata,
    }
    if args.output:
        write_excl_json(Path(args.output), report, allow_overwrite=False)
    return report


# ============================================================================
# CLI Entrypoint
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 7 Stage-1A Non-Test Synthetic 1x H800 60 GiB Sentinel Worker (V1)"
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
        help="Cryptographic authorization receipt JSON (mandatory in --mode gpu-live).",
    )
    parser.add_argument(
        "--lock-file",
        type=str,
        default=str(DEFAULT_GPU_LOCK_PATH),
        help="Path to exclusive H800 flock file.",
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
        report = run_cpu_dryrun(args)
    else:
        report = run_gpu_live(args)
    sys.stdout.write(report["deterministic_payload_sha256"] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
