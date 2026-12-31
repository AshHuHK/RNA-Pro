#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-1 Runner v2: Local Boltz-2 Force-Free Native ContactConditioning Blind Probe.

Preserves v1 runner (`f189e1cc`, `0444`), v1 CPU smoke (`b84ed1aa`, `0444`), and Pre-Lock v2
(`4b822597`, `0444`) strictly unmodified. Incorporates 100% of Codex #1 §130 remediations:
  1. Atomic round-trip publish commit (`commit_0444(verifier_fn=...)` keeps `_committed=False` until
     full disk readback + R2 disk coord diff + dynamic recheck pass; any failure cleans all 4 files
     including `PUBLISH_MANIFEST.json` leaving ONLY `0444 RUN_FAILED.json`); mid-init `__enter__`
     cleanup; real-mode input/manifest/A3M checks wrapped inside `ExclusiveRunPublisher`.
  2. Zero-blind-spot dynamic R1/R2/R3 & full normalized aggregation re-verification (blocking ALL 13
     §130 counterexamples: `to_keys` live & post-hoc gate across all 19 arms, exact 19-arm & 40-call
     identity + cross-SHA binding, deduplicated shared-feats & 6-SHA tape/consumption audit, raw U
     & R2 confidence diff & whole-batch score & `fixed_top1_idx_U` recomputation, strict `sample_idx`
     0..4, full `W` recomputation from `C`, and complete normalized `aggregation` equality).
  3. Strengthened input/execution boundaries (independent frozen manifest SHAs + sequence SHA-256
     prefixes, approved blind-path confinement for A3M, dummy template zero-mask & zero-force +
     `entity_id`/`sym_id` + direct native `U` verification, strict determinism env assertions,
     CPU-only RNG isolation without touching CUDA RNG, removal of unused override callback, and
     prompt GPU tensor release).
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import functools
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import random
import shutil
import socket
import stat
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch as _mock_patch

# Deterministic FP32 environment setup BEFORE importing PyTorch / Boltz
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
# Ensure Numba `@njit(cache=True)` inside boltz has a writable cache dir even under UID 65534 (`nobody`)
if "NUMBA_CACHE_DIR" not in os.environ:
    _numba_cache_p = Path(tempfile.gettempdir()) / f"boltz2_numba_cache_uid{os.getuid()}"
    _numba_cache_p.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache_p)

# ---------------------------------------------------------------------------
# 0. Network Hard-Block & Frozen Constants
# ---------------------------------------------------------------------------


class _BlockedSocket(socket.socket):
    """Subclass of socket.socket (keeps third-party subclassing intact) that blocks ALL network I/O."""

    def __new__(cls, *args, **kwargs):
        raise RuntimeError("NETWORK_FORBIDDEN_IN_OFFLINE_STAGE1")


def _blocked_urlopen(*args, **kwargs):
    raise RuntimeError("URLLIB_NETWORK_FORBIDDEN_IN_OFFLINE_STAGE1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_FORBIDDEN_IN_OFFLINE_STAGE1"))  # type: ignore[assignment]
urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]
urllib.request.urlretrieve = _blocked_urlopen  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

import boltz
import boltz.data.const as boltz_const
import boltz.main as boltz_main
import boltz.model.modules.diffusionv2 as boltz_diffv2
import boltz.model.modules.encodersv2 as boltz_encv2
import boltz.model.potentials.potentials as boltz_potentials
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.module.inferencev2 import collate as boltz_collate
from boltz.data.parse.a3m import parse_a3m
from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Input, MSA
from boltz.model.loss.diffusionv2 import weighted_rigid_align
from boltz.model.models.boltz2 import Boltz2
from boltz.model.modules.confidencev2 import ConfidenceModule
from boltz.model.modules.diffusionv2 import AtomDiffusion
from boltz.model.modules.trunkv2 import ContactConditioning, DistogramModule
from boltz.model.modules.utils import compute_random_augmentation

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
C3D = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
BOLTZ_CACHE_DIR = ROOT / "gx" / "data" / "boltz-cache"
BOLTZ_MOLS_DIR = BOLTZ_CACHE_DIR / "mols"
BOLTZ2_CONF_CKPT = ROOT / "gx" / "weights" / "boltz2" / "boltz2_conf.ckpt"

for _p in (str(C2A), str(C2B), str(C3D)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_em_ops import same_type_nonlocal_pair_set
from sparse_dist_ops import CopySymmetricDistancePotential, CopySymmetricRestraint


class _PotentialsForbiddenGuard:
    """Hard runtime trap ensuring `get_potentials` is NEVER called anywhere in Stage-1."""

    def __init__(self) -> None:
        self.call_count: int = 0
        self.installed: bool = False

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        raise RuntimeError("POTENTIALS_FORBIDDEN_IN_STAGE1_FORCE_FREE_RUN")

    def install(self) -> None:
        boltz_potentials.get_potentials = self  # type: ignore[assignment]
        boltz_diffv2.get_potentials = self  # type: ignore[assignment]
        self.installed = True

    def verify_active_and_unused(self) -> None:
        if not self.installed:
            raise RuntimeError("PotentialsForbiddenGuard is not installed")
        if boltz_potentials.get_potentials is not self or boltz_diffv2.get_potentials is not self:
            raise RuntimeError("PotentialsForbiddenGuard was tampered/uninstalled")
        if self.call_count != 0:
            raise RuntimeError(f"get_potentials was called {self.call_count} times (must be 0)")


POTENTIALS_GUARD = _PotentialsForbiddenGuard()
POTENTIALS_GUARD.install()

# Frozen Protocol Anchors (verified ONLY in real GPU mode; NEVER read in CPU smoke!)
PRELOCK_V2_PATH = C3D / "PHASE5_CARD3_STAGE1_BOLTZ2_CONTACT_COND_PRELOCK_v2.md"
EXPECTED_REAL_ANCHORS: Dict[str, Any] = {
    "prelock_v2_sha256": "4b822597d2ee939573bdf455bb40eb95ec385db9e91eac7bdc0aed8d85c2eb1d",
    "boltz2_conf_ckpt_sha256": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "blind_inputs_manifest_v2_sha256": "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac",
    "phase5_blind_manifest_sha256": "4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69",
    "blind_packets_sha256": "260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4",
    "msa_9n9c_a3m_sha256": "fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "prot_seq_sha256_prefix_9n9c": "6fdc57ce",
    "rna_seq_sha256_prefix_9n9c": "7cfa2e16",
    "n_tokens_9n9c": 823,
    "prot_len_9n9c": 365,
    "rna_len_9n9c": 93,
    "prot_copies_9n9c": 2,
}

SELECTED_9N9C_OIDS: Tuple[str, ...] = ("pkt_01", "pkt_03", "pkt_04", "pkt_06")
R2_REPEAT_OID: str = "pkt_01"
R2_REPEAT_ARM_KEY: str = "pkt_01__C_A"

# Seeds (strictly separated per §2.3 & §2.4)
FEAT_NP_SEED: int = 20261229
FEAT_TORCH_SEED: int = 2026122901
TAPE_BASE_SEED: int = 202629300

# Protocol constants
A3M_PARSE_MAX_SEQS: int = 8192
FEATURIZER_MAX_SEQS: int = int(boltz_const.max_msa_seqs)  # 16384
RECYCLING_STEPS: int = 3  # 4 trunk cycles (0..3)
SAMPLING_STEPS: int = 200
DIFFUSION_SAMPLES: int = 5
MAX_PARALLEL_SAMPLES: int = 5
D_UPPER_A: float = 18.0
HUBER_DELTA_A: float = 4.0
DENOM_K: float = 5.0
CLOSE_CONTACT_CUTOFF_A: float = 1.5

# Gate thresholds (frozen per Pre-Lock v2 §5.2 & §5.3)
GATE_U_DUAL_CONF_TOL: float = 1e-6
GATE_R2_TENSOR_TOL: float = 1e-5
GATE_R2_CONF_TOL: float = 1e-5
GATE_MIN_B_LOSS: float = 1e-6
GATE_MIN_REL_DROP: float = 0.20
GATE_MIN_PKT_WINS: int = 3
GATE_MAX_RMSD_MEAN20: float = 2.5
GATE_MAX_WORST_CHAIN_RMSD_MEAN20: float = 3.0
GATE_MAX_ADDED_SN_MEAN20: float = 3.0
GATE_MAX_ADDED_SN_POS_COUNT: int = 10
GATE_MAX_PR_LT15_ADDED_MEAN20: float = 3.0

CONF_RAW_7_KEYS: Tuple[str, ...] = (
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "ptm",
    "iptm",
    "protein_iptm",
)
CONF_ALL_8_KEYS: Tuple[str, ...] = ("confidence_score",) + CONF_RAW_7_KEYS

CC_UNSPECIFIED: int = int(boltz_const.contact_conditioning_info["UNSPECIFIED"])  # 0
CC_UNSELECTED: int = int(boltz_const.contact_conditioning_info["UNSELECTED"])    # 1
CC_POCKET_BINDER: int = int(boltz_const.contact_conditioning_info["POCKET>BINDER"])  # 2
CC_BINDER_POCKET: int = int(boltz_const.contact_conditioning_info["BINDER>POCKET"])  # 3
CC_CONTACT: int = int(boltz_const.contact_conditioning_info["CONTACT"])          # 4

# ---------------------------------------------------------------------------
# 1. Core Utilities, Strict-Finite JSON, Hashing & Atomic Exclusive Publisher
# ---------------------------------------------------------------------------


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is forbidden for Stage-1 runner.")


def _require_nobody_uid() -> None:
    uid = os.getuid()
    if uid != 65534:
        raise PermissionError(f"Must run as OS user nobody (UID 65534), got uid={uid}")


def _verify_network_blocked() -> None:
    blocked_sock = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        blocked_sock = "NETWORK_FORBIDDEN" in str(e)
    _require(blocked_sock, "Socket network hard-block is NOT active!")
    blocked_url = False
    try:
        urllib.request.urlopen("http://127.0.0.1:1/")
    except RuntimeError as e:
        blocked_url = "URLLIB_NETWORK_FORBIDDEN" in str(e)
    _require(blocked_url, "urllib network hard-block is NOT active!")


def lock_fp32_deterministic() -> None:
    _require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", f"Bad CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}")
    _require(os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", f"Bad NVIDIA_TF32_OVERRIDE={os.environ.get('NVIDIA_TF32_OVERRIDE')!r}")
    _require(os.environ.get("HF_HUB_OFFLINE") == "1", f"Bad HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')!r}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _require(not torch.backends.cuda.matmul.allow_tf32, "TF32 matmul still enabled!")
        _require(not torch.backends.cudnn.allow_tf32, "TF32 cuDNN still enabled!")
    _require(torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms not enabled!")
    _require(torch.backends.cudnn.deterministic and (not torch.backends.cudnn.benchmark), "cuDNN determinism not locked!")
    _require(torch.get_float32_matmul_precision() == "highest", "FP32 matmul precision not highest!")


class _IsolatedCpuRng:
    """Save/restore ONLY the CPU default generator state (never touches or resets CUDA RNG!)."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._saved_state: Optional[torch.Tensor] = None

    def __enter__(self) -> None:
        self._saved_state = torch.default_generator.get_state().clone()
        torch.default_generator.manual_seed(self.seed)

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._saved_state is not None:
            torch.default_generator.set_state(self._saved_state)
        return False


def shared_shas_digest(shared_shas: Mapping[str, str]) -> str:
    return sha256_bytes(strict_json_dumps(dict(shared_shas)).encode("utf-8"))


def _json_values_match(a: Any, b: Any, *, tol: float = 1e-12, path: str = "") -> Tuple[bool, str]:
    """Strict structural & numerical comparison for normalized JSON objects (no bool/int confusion!)."""
    if a is None or b is None:
        return (a is None and b is None), f"{path}: null mismatch ({a!r} vs {b!r})"
    if isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not bool or type(b) is not bool or a != b:
            return False, f"{path}: bool mismatch ({a!r} vs {b!r})"
        return True, ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return (a == b), f"{path}: int mismatch ({a} vs {b})"
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)) or abs(fa - fb) > tol:
            return False, f"{path}: float mismatch ({fa} vs {fb}, tol={tol})"
        return True, ""
    if isinstance(a, str) and isinstance(b, str):
        return (a == b), f"{path}: str mismatch ({a!r} vs {b!r})"
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False, f"{path}: dict keys mismatch ({sorted(a.keys())} vs {sorted(b.keys())})"
        for k in sorted(a.keys()):
            ok, msg = _json_values_match(a[k], b[k], tol=tol, path=f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False, f"{path}: list len mismatch ({len(a)} vs {len(b)})"
        for idx, (va, vb) in enumerate(zip(a, b)):
            ok, msg = _json_values_match(va, vb, tol=tol, path=f"{path}[{idx}]")
            if not ok:
                return False, msg
        return True, ""
    return False, f"{path}: type mismatch ({type(a).__name__} vs {type(b).__name__})"


def seed_all_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in JSON payload: {obj}")
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite numpy float encountered: {v}")
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def strict_json_dumps(obj: Any) -> str:
    clean = _sanitize_json_obj(obj)
    return json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(s) for s in arr.shape).encode("ascii"))
    h.update(b"|")
    h.update(arr.numpy().tobytes())
    return h.hexdigest()


def write_exclusive_file_bytes(path: Path, payload: bytes) -> None:
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        try:
            os.unlink(str(path))
        except OSError:
            pass
        raise


def safe_rel_ratio(num: float, denom: float, *, min_denom: float = 1e-12) -> Tuple[Optional[float], bool]:
    if not (math.isfinite(num) and math.isfinite(denom)) or abs(denom) <= min_denom:
        return None, False
    val = float(num / denom)
    if not math.isfinite(val):
        return None, False
    return val, True


class ExclusiveRunPublisher:
    """Atomically claims a new exclusive `out_dir` at run start (ZERO overwrite/TOCTOU),
    stages artifacts, publishes & freezes `0444` with on-disk mode + SHA-256 + integrated
    round-trip verification BEFORE setting `_committed = True`, and on ANY exception
    (including mid-init or post-write readback failure!) cleans all partial artifacts &
    `PUBLISH_MANIFEST.json` leaving ONLY `0444 RUN_FAILED.json`."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.staging = self.out_dir / "_staging"
        self.status_p = self.out_dir / "RUN_STATUS.json"
        self._staged_shas: Dict[str, str] = {}
        self._published_paths: List[Path] = []
        self._committed: bool = False

    def _cleanup_and_write_failed(self, err_t: str, err_m: str) -> None:
        manifest_p = self.out_dir / "PUBLISH_MANIFEST.json"
        seen = set()
        all_cleanup: List[Path] = []
        for pp in list(self._published_paths) + [manifest_p]:
            sp = str(pp)
            if sp not in seen:
                seen.add(sp)
                all_cleanup.append(pp)
        for pp in all_cleanup:
            # Independent chmod and unlink attempts: unlink NEVER gated on chmod succeeding!
            try:
                os.chmod(str(pp), 0o600)
            except OSError:
                pass
            try:
                if pp.exists() or pp.is_symlink():
                    pp.unlink()
            except OSError:
                pass
        if self.staging.exists():
            shutil.rmtree(str(self.staging), ignore_errors=True)
        if self.status_p.exists():
            try:
                self.status_p.unlink()
            except OSError:
                pass
        fail_p = self.out_dir / "RUN_FAILED.json"
        fail_payload: Dict[str, Any] = {
            "status": "FAILED_TECHNICAL_INVALID",
            "error_type": err_t,
            "error_message": err_m,
        }
        try:
            write_exclusive_file_bytes(fail_p, strict_json_dumps(fail_payload).encode("utf-8"))
            os.chmod(str(fail_p), 0o444)
        except OSError:
            pass

    def __enter__(self) -> "ExclusiveRunPublisher":
        # Atomic exclusive directory claim — existing dir raises FileExistsError untouched!
        os.mkdir(str(self.out_dir), 0o755)
        try:
            os.mkdir(str(self.staging), 0o700)
            write_exclusive_file_bytes(self.status_p, strict_json_dumps({"status": "IN_PROGRESS"}).encode("utf-8"))
        except Exception as exc:
            self._cleanup_and_write_failed(type(exc).__name__, str(exc))
            raise
        return self

    def stage_file(self, rel_name: str, writer_fn: Callable[[Path], None]) -> str:
        _require(not self._committed, "Cannot stage after commit")
        _require("/" not in rel_name and ".." not in rel_name and rel_name not in self._staged_shas, f"Invalid/dup filename: {rel_name}")
        sp = self.staging / rel_name
        writer_fn(sp)
        _require(sp.exists() and sp.is_file(), f"Writer did not create staged file {sp}")
        fsha = sha256_file(sp)
        self._staged_shas[rel_name] = fsha
        return fsha

    def commit_0444(
        self,
        *,
        verifier_fn: Optional[Callable[[Path], Any]] = None,
    ) -> Dict[str, Any]:
        _require(not self._committed and len(self._staged_shas) > 0, "Nothing staged or already committed")
        verified_manifest: Dict[str, Dict[str, Any]] = {}
        for rel_name, exp_sha in self._staged_shas.items():
            dst = self.out_dir / rel_name
            os.replace(str(self.staging / rel_name), str(dst))
            self._published_paths.append(dst)
            os.chmod(str(dst), 0o444)
            st_mode = stat.S_IMODE(dst.stat().st_mode)
            _require(st_mode == 0o444, f"Published file {rel_name} mode {oct(st_mode)} != 0o444")
            actual_sha = sha256_file(dst)
            _require(actual_sha == exp_sha, f"Published file {rel_name} SHA changed after publish")
            verified_manifest[rel_name] = {
                "mode": "0444",
                "size_bytes": int(dst.stat().st_size),
                "sha256": actual_sha,
            }

        shutil.rmtree(str(self.staging))
        self.status_p.unlink()
        manifest_p = self.out_dir / "PUBLISH_MANIFEST.json"
        write_exclusive_file_bytes(
            manifest_p,
            strict_json_dumps({"status": "PUBLISHED_0444_VERIFIED", "files": verified_manifest}).encode("utf-8"),
        )
        self._published_paths.append(manifest_p)
        os.chmod(str(manifest_p), 0o444)
        _require(stat.S_IMODE(manifest_p.stat().st_mode) == 0o444, "PUBLISH_MANIFEST.json mode != 0o444")
        manifest_sha = sha256_file(manifest_p)

        # Integrated disk round-trip verification BEFORE `_committed = True`!
        # Any exception here leaves `_committed = False` -> __exit__ removes ALL 4 files & writes RUN_FAILED.json!
        verification_out = verifier_fn(self.out_dir) if verifier_fn is not None else None
        self._committed = True
        return {
            "status": "PUBLISHED_0444_VERIFIED",
            "files": verified_manifest,
            "manifest_sha256": manifest_sha,
            "verification": verification_out,
        }

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._committed:
            err_t = exc_type.__name__ if exc_type is not None else "UncommittedRun"
            err_m = str(exc) if exc is not None else "Run exited without commit_0444()"
            self._cleanup_and_write_failed(err_t, err_m)
        return False


# ---------------------------------------------------------------------------
# 2. Deterministic Per-Packet Fixed-Marginal Zero-Overlap Mismatch Builder `W`
# ---------------------------------------------------------------------------


def build_fixed_marginal_mismatch_packet(
    restraints: Sequence[Mapping[str, Any]],
    *,
    entity_lengths: Optional[Mapping[int, int]] = None,
) -> Dict[str, Any]:
    """Deterministically construct fixed-marginal zero-overlap mismatch `W(p)` from packet `C(p)` ONLY.

    Rule (Pre-Lock v2 §3.1):
      1. Sort `C(p)` ascending by `(entity_a, res_a, entity_b, res_b)` -> `[(a_0, b_0), ..., (a_{K-1}, b_{K-1})]`.
      2. Search cyclic shifts `s = 1..K-1` for the first `s` where `W_s = [(a_k, b_{(k+s)%K})]` has:
         (i) `set(W_s) ∩ set(C) == ∅` AND (ii) `len(set(W_s)) == K`.
      3. If NO cyclic shift succeeds, search all `K!` permutations `π` of 0-based sorted indices `(0..K-1)`
         in lexicographic order of `π` for the first `π` satisfying (i)-(ii).
      4. If none exists, fail closed (`ValueError`).
    """
    K = len(restraints)
    _require(K >= 2, f"Fixed-marginal mismatch requires K >= 2 restraints, got K={K}")

    # Validate bounds, uniqueness, and canonical sort
    norm_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(restraints):
        ea, ra = int(r["entity_a"]), int(r["res_a"])
        eb, rb = int(r["entity_b"]), int(r["res_b"])
        _require(ra >= 1 and rb >= 1, f"Restraint {idx} residue indices must be 1-based >= 1, got ({ra}, {rb})")
        if entity_lengths is not None:
            _require(ea in entity_lengths and eb in entity_lengths, f"Unknown entity in restraint {idx}: ({ea}, {eb})")
            _require(1 <= ra <= int(entity_lengths[ea]), f"res_a={ra} out of range [1, {entity_lengths[ea]}]")
            _require(1 <= rb <= int(entity_lengths[eb]), f"res_b={rb} out of range [1, {entity_lengths[eb]}]")
        row = dict(r)
        row["entity_a"] = ea
        row["res_a"] = ra
        row["entity_b"] = eb
        row["res_b"] = rb
        row["upper_A"] = float(r.get("upper_A", D_UPPER_A))
        row["weight"] = float(r.get("weight", 1.0))
        norm_rows.append(row)

    norm_rows.sort(key=lambda r: (r["entity_a"], r["res_a"], r["entity_b"], r["res_b"]))
    c_pairs = [(r["entity_a"], r["res_a"], r["entity_b"], r["res_b"]) for r in norm_rows]
    c_set = set(c_pairs)
    _require(len(c_set) == K, f"Duplicate pair collision in input packet C: {c_pairs}")

    a_list = [(r["entity_a"], r["res_a"], str(r.get("atom_a", "CA"))) for r in norm_rows]
    b_list = [(r["entity_b"], r["res_b"], str(r.get("atom_b", "C1'"))) for r in norm_rows]

    def _is_valid_pi(pi: Tuple[int, ...]) -> bool:
        w_pairs = [(a_list[k][0], a_list[k][1], b_list[pi[k]][0], b_list[pi[k]][1]) for k in range(K)]
        w_set = set(w_pairs)
        return len(w_set) == K and len(w_set.intersection(c_set)) == 0

    valid_cyclic_shifts: List[int] = []
    for s in range(1, K):
        pi_s = tuple((k + s) % K for k in range(K))
        if _is_valid_pi(pi_s):
            valid_cyclic_shifts.append(s)

    n_total_valid_derangements: Optional[int] = None
    first_lex_pi: Optional[Tuple[int, ...]] = None
    if K <= 8:
        cnt = 0
        for pi in itertools.permutations(range(K)):
            if _is_valid_pi(pi):
                cnt += 1
                if first_lex_pi is None:
                    first_lex_pi = pi
        n_total_valid_derangements = cnt

    if valid_cyclic_shifts:
        chosen_shift = int(valid_cyclic_shifts[0])
        selected_pi = tuple((k + chosen_shift) % K for k in range(K))
        selection_method = "cyclic_shift"
    else:
        chosen_shift = None
        if first_lex_pi is None and K > 8:
            for pi in itertools.permutations(range(K)):
                if _is_valid_pi(pi):
                    first_lex_pi = pi
                    break
        if first_lex_pi is None:
            raise ValueError(f"INFEASIBLE_FIXED_MARGINAL_MISMATCH: no zero-overlap collision-free permutation for C={c_pairs}")
        selected_pi = first_lex_pi
        selection_method = "lexicographic_index_fallback"

    w_restraints: List[Dict[str, Any]] = []
    for k in range(K):
        j = selected_pi[k]
        w_restraints.append({
            "entity_a": a_list[k][0],
            "res_a": a_list[k][1],
            "atom_a": a_list[k][2],
            "entity_b": b_list[j][0],
            "res_b": b_list[j][1],
            "atom_b": b_list[j][2],
            "upper_A": float(norm_rows[k]["upper_A"]),
            "weight": float(norm_rows[k]["weight"]),
        })

    w_pairs = [(r["entity_a"], r["res_a"], r["entity_b"], r["res_b"]) for r in w_restraints]
    w_set = set(w_pairs)
    _require(len(w_set) == K, "Internal duplicate in constructed W")
    _require(len(w_set.intersection(c_set)) == 0, "Non-empty overlap between W and C")
    _require(
        collections.Counter((p[0], p[1]) for p in w_pairs) == collections.Counter((p[0], p[1]) for p in c_pairs),
        "Endpoint-A marginal multiset mismatch in W",
    )
    _require(
        collections.Counter((p[2], p[3]) for p in w_pairs) == collections.Counter((p[2], p[3]) for p in c_pairs),
        "Endpoint-B marginal multiset mismatch in W",
    )

    return {
        "c_sorted_restraints": norm_rows,
        "w_restraints": w_restraints,
        "selection_method": selection_method,
        "selected_cyclic_shift": chosen_shift,
        "selected_pi_0based": list(selected_pi),
        "valid_cyclic_shifts": valid_cyclic_shifts,
        "n_valid_cyclic_shifts": len(valid_cyclic_shifts),
        "n_total_valid_derangements": n_total_valid_derangements,
        "overlap_count": 0,
        "marginal_a_exact_match": True,
        "marginal_b_exact_match": True,
        "unique_a": len(set((p[0], p[1]) for p in c_pairs)),
        "unique_b": len(set((p[2], p[3]) for p in c_pairs)),
        "evidentiary_label": "fixed_marginal_mismatch_control_NOT_known_true_negative",
    }


# ---------------------------------------------------------------------------
# 3. Offline Target -> Input -> Tokenized -> Featurizer -> Collate Pipeline
# ---------------------------------------------------------------------------


def decode_msa_row0_protein_sequence(msa_obj: MSA) -> Tuple[str, int]:
    """Decode first row (query) of a Boltz `MSA` object back to 1-letter protein sequence + deletion count."""
    _require(len(msa_obj.sequences) >= 1, "Parsed MSA has 0 sequences")
    s0 = msa_obj.sequences[0]
    res_start, res_end = int(s0["res_start"]), int(s0["res_end"])
    del_start, del_end = int(s0["del_start"]), int(s0["del_end"])
    tok_ids = [int(x["res_type"]) for x in msa_obj.residues[res_start:res_end]]
    chars: List[str] = []
    for tid in tok_ids:
        _require(0 <= tid < len(boltz_const.tokens), f"Out-of-range MSA token_id={tid}")
        tname = boltz_const.tokens[tid]
        if tname == "-":
            chars.append("-")
        elif tname in boltz_const.prot_token_to_letter:
            chars.append(boltz_const.prot_token_to_letter[tname])
        else:
            raise ValueError(f"Unexpected non-protein token in A3M query row: {tname}")
    return "".join(chars), int(del_end - del_start)


def parse_and_verify_local_protein_a3m(
    a3m_path: Path,
    expected_query_seq: str,
    *,
    expected_sha256: Optional[str] = None,
    max_seqs: int = A3M_PARSE_MAX_SEQS,
) -> Tuple[MSA, Dict[str, Any]]:
    """Fail-closed parser for local protein A3M (`taxonomy=None, max_seqs=8192`)."""
    a3m_path = Path(a3m_path)
    _require(a3m_path.exists() and a3m_path.is_file(), f"Missing local A3M file: {a3m_path}")
    actual_sha = sha256_file(a3m_path)
    if expected_sha256 is not None:
        _require(actual_sha == expected_sha256, f"A3M SHA mismatch: {actual_sha} != {expected_sha256}")

    msa_obj = parse_a3m(a3m_path, taxonomy=None, max_seqs=max_seqs)
    n_parsed_seqs = int(len(msa_obj.sequences))
    _require(n_parsed_seqs >= 1, f"A3M parsed 0 sequences: {a3m_path}")

    q_seq, q_n_del = decode_msa_row0_protein_sequence(msa_obj)
    _require(len(q_seq) == len(expected_query_seq), f"A3M query length {len(q_seq)} != expected {len(expected_query_seq)}")
    _require(q_seq == expected_query_seq, f"A3M query sequence mismatch against target protein sequence!")
    _require(q_n_del == 0, f"A3M query row has unexpected deletions: {q_n_del}")
    _require("-" not in q_seq, "A3M query row contains gap characters '-'")

    # Verify all parsed rows have exact query column length
    for idx in range(n_parsed_seqs):
        row = msa_obj.sequences[idx]
        rlen = int(row["res_end"]) - int(row["res_start"])
        _require(rlen == len(expected_query_seq), f"A3M row {idx} length {rlen} != query len {len(expected_query_seq)}")

    return msa_obj, {
        "a3m_path": str(a3m_path),
        "a3m_sha256": actual_sha,
        "a3m_parse_max_seqs": int(max_seqs),
        "taxonomy": None,
        "query_len": len(q_seq),
        "query_sha256": sha256_bytes(q_seq.encode("ascii")),
        "query_exact_match": True,
        "effective_parsed_depth": n_parsed_seqs,
    }


def extract_shared_feats_shas(
    feats: Mapping[str, Any],
    *,
    exclude_keys: Iterable[str] = ("contact_conditioning", "contact_threshold"),
) -> Dict[str, str]:
    excl = set(exclude_keys)
    out: Dict[str, str] = {}
    for k in sorted(feats.keys()):
        if k in excl:
            continue
        v = feats[k]
        if torch.is_tensor(v):
            out[k] = sha256_tensor(v)
    return out


def verify_shared_feats_unchanged(
    feats: Mapping[str, Any],
    expected_shared_shas: Mapping[str, str],
    *,
    context: str,
) -> None:
    cur = extract_shared_feats_shas(feats)
    _require(set(cur.keys()) == set(expected_shared_shas.keys()), f"[{context}] Shared feats key set drifted!")
    for k, exp in expected_shared_shas.items():
        if cur[k] != exp:
            raise RuntimeError(f"[{context}] Shared feature tensor `{k}` was mutated/drifted! {cur[k]} != {exp}")


def build_boltz2_offline_base_features(
    *,
    name: str,
    prot_seq: str,
    rna_seq: str,
    prot_a3m_path: Path,
    mol_dir: Path,
    expected_a3m_sha256: Optional[str] = None,
    feat_np_seed: int = FEAT_NP_SEED,
    feat_torch_seed: int = FEAT_TORCH_SEED,
    max_tokens: Optional[int] = None,
    max_atoms: Optional[int] = None,
    inference_contact_constraints: Optional[List[Any]] = None,
    a3m_parse_max_seqs: int = A3M_PARSE_MAX_SEQS,
    featurizer_max_seqs: int = FEATURIZER_MAX_SEQS,
    compute_frames: bool = True,
) -> Dict[str, Any]:
    """Hermetic offline `parse_boltz_schema -> Target -> Input -> Boltz2Tokenizer -> Boltz2Featurizer -> collate`."""
    _verify_network_blocked()
    mol_dir = Path(mol_dir)
    _require(mol_dir.exists() and mol_dir.is_dir(), f"Missing local mol_dir: {mol_dir}")

    # Fail-closed local canonicals loading
    ccd = load_canonicals(str(mol_dir))
    _require(len(ccd) > 0, "load_canonicals returned empty dict")

    # Parse & verify local protein A3M (shared identically by homodimer copies A & B)
    msa_obj, msa_audit = parse_and_verify_local_protein_a3m(
        prot_a3m_path,
        prot_seq,
        expected_sha256=expected_a3m_sha256,
        max_seqs=a3m_parse_max_seqs,
    )

    schema = {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": ["A", "B"],
                    "sequence": prot_seq,
                    "msa": str(prot_a3m_path),
                }
            },
            {
                "rna": {
                    "id": ["C"],
                    "sequence": rna_seq,
                }
            },
        ],
    }

    target = parse_boltz_schema(
        name=name,
        schema=schema,
        ccd=ccd,
        mol_dir=mol_dir,
        boltz_2=True,
    )
    _require(len(target.record.chains) == 3, f"Expected 3 chains (A,B,C), got {len(target.record.chains)}")
    _require(target.record.chains[0].chain_id == 0 and target.record.chains[0].entity_id == 0, "Chain 0 mismatch")
    _require(target.record.chains[1].chain_id == 1 and target.record.chains[1].entity_id == 0, "Chain 1 mismatch")
    _require(target.record.chains[2].chain_id == 2 and target.record.chains[2].entity_id == 1, "Chain 2 mismatch")
    _require(int(target.record.chains[2].msa_id) == -1, "RNA chain must use single-sequence msa_id=-1")

    # Attach exact same parsed A3M object to both protein copies 0 and 1; RNA chain 2 has NO MSA entry
    input_data = Input(
        structure=target.structure,
        msa={0: msa_obj, 1: msa_obj},
        record=target.record,
        residue_constraints=target.residue_constraints,
        templates=target.templates,
        extra_mols=target.extra_mols,
    )

    tokenized = Boltz2Tokenizer().tokenize(input_data)

    # Assemble molecules strictly from local mol_dir (fail-closed on any missing residue .pkl!)
    molecules: Dict[str, Any] = {}
    molecules.update(ccd)
    if input_data.extra_mols:
        molecules.update(input_data.extra_mols)
    needed_res_names = sorted(set(str(x) for x in tokenized.tokens["res_name"].tolist()) - set(molecules.keys()))
    if needed_res_names:
        for rn in needed_res_names:
            pkl_p = mol_dir / f"{rn}.pkl"
            _require(pkl_p.exists() and pkl_p.is_file(), f"Missing local molecule pkl: {pkl_p}")
        molecules.update(load_molecules(str(mol_dir), needed_res_names))

    # Dual RNG isolation: lock NumPy RNG + CPU-only Torch default generator (NEVER resets CUDA RNG!)
    np_rng = np.random.default_rng(int(feat_np_seed))
    featurizer = Boltz2Featurizer()
    with _IsolatedCpuRng(int(feat_torch_seed)):
        raw_features = featurizer.process(
            tokenized,
            molecules=molecules,
            random=np_rng,
            training=False,
            max_atoms=max_atoms,
            max_tokens=max_tokens,
            max_seqs=int(featurizer_max_seqs),
            pad_to_max_seqs=False,
            single_sequence_prop=0.0,
            msa_sampling=False,
            compute_frames=bool(compute_frames),
            inference_pocket_constraints=None,
            inference_contact_constraints=inference_contact_constraints,
            compute_constraint_features=True,
            override_method=None,
            compute_affinity=False,
        )

    # Single collate (batch=1)
    feats = boltz_collate([raw_features])

    # Comprehensive topology, padding, dummy-template, entity/sym, frames, and atom-index audit
    topo = audit_boltz2_topology_and_feats(
        feats=feats,
        tokenized=tokenized,
        target=target,
        prot_seq=prot_seq,
        rna_seq=rna_seq,
        expect_frames=bool(compute_frames),
        expect_native_u_contact=(inference_contact_constraints is None),
    )

    shared_shas = extract_shared_feats_shas(feats)
    return {
        "feats": feats,
        "tokenized": tokenized,
        "target": target,
        "msa_audit": msa_audit,
        "topo": topo,
        "shared_shas": shared_shas,
        "shared_shas_digest": shared_shas_digest(shared_shas),
        "rng_contract": {
            "feat_np_seed": int(feat_np_seed),
            "feat_torch_seed": int(feat_torch_seed),
            "a3m_parse_max_seqs": int(a3m_parse_max_seqs),
            "featurizer_max_seqs": int(featurizer_max_seqs),
            "msa_sampling": False,
            "pad_to_max_seqs": False,
            "training": False,
            "compute_frames": bool(compute_frames),
        },
    }


def audit_boltz2_topology_and_feats(
    *,
    feats: Mapping[str, torch.Tensor],
    tokenized: Any,
    target: Any,
    prot_seq: str,
    rna_seq: str,
    expect_frames: bool = True,
    expect_native_u_contact: bool = True,
) -> Dict[str, Any]:
    """Fail-closed topology, dummy-template, entity/sym, native-U, frames & atom-index audit."""
    expected_n_valid_tok = 2 * len(prot_seq) + len(rna_seq)
    tok_pad_mask = feats["token_pad_mask"][0].bool()
    T_pad = int(tok_pad_mask.shape[0])
    N_valid_tok = int(tok_pad_mask.sum().item())
    _require(N_valid_tok == expected_n_valid_tok, f"Valid tokens {N_valid_tok} != {expected_n_valid_tok}")
    _require(bool(tok_pad_mask[:N_valid_tok].all().item()), "Valid tokens must be contiguous prefix [0:N_valid_tok]")
    if T_pad > N_valid_tok:
        _require(not bool(tok_pad_mask[N_valid_tok:].any().item()), "Trailing padded tokens must have pad_mask=0")

    atom_pad_mask = feats["atom_pad_mask"][0].bool()
    A_pad = int(atom_pad_mask.shape[0])
    N_valid_atoms = int(atom_pad_mask.sum().item())
    _require(A_pad == int(feats["ref_pos"].shape[1]), f"A_pad mismatch: {A_pad} vs {feats['ref_pos'].shape[1]}")
    _require(A_pad % 32 == 0, f"A_pad={A_pad} not a multiple of atoms_per_window_queries=32")
    _require(A_pad >= N_valid_atoms and N_valid_atoms > 0, f"Invalid atom counts: N_valid={N_valid_atoms}, A_pad={A_pad}")
    _require(bool(atom_pad_mask[:N_valid_atoms].all().item()), "Valid atoms must be contiguous prefix [0:N_valid_atoms]")
    if A_pad > N_valid_atoms:
        _require(not bool(atom_pad_mask[N_valid_atoms:].any().item()), "Trailing padded atoms must have atom_pad_mask=0")

    # Verify zero user templates, zero template force, & all-masked native dummy placeholder (`Pre-Lock v2 L37`)
    _require(not bool(target.record.templates), f"User templates forbidden in Stage-1, found {len(target.record.templates)}")
    _require(not bool(tokenized.templates), "Tokenized templates must be empty/None in Stage-1")
    for tk in ("template_mask", "template_mask_cb", "template_mask_frame", "template_ca", "template_cb", "template_frame_rot", "template_frame_t"):
        _require(tk in feats, f"Missing expected native dummy template key `{tk}`")
        _require(float(feats[tk].float().abs().max().item()) == 0.0, f"Dummy template `{tk}` must be exact all-zero/masked!")
    if "template_force" in feats:
        _require(float(feats["template_force"].float().abs().max().item()) == 0.0, "template_force must be 0/False!")

    # Verify sparse potential tensors are empty (`force=False`)
    _require(tuple(feats["contact_pair_index"].shape) == (1, 2, 0), f"Non-empty contact_pair_index: {feats['contact_pair_index'].shape}")
    _require(tuple(feats["contact_union_index"].shape) == (1, 0), f"Non-empty contact_union_index: {feats['contact_union_index'].shape}")
    _require(tuple(feats["contact_negation_mask"].shape) == (1, 0), f"Non-empty contact_negation_mask: {feats['contact_negation_mask'].shape}")
    _require(tuple(feats["contact_thresholds"].shape) == (1, 0), f"Non-empty contact_thresholds: {feats['contact_thresholds'].shape}")

    # Direct verification of native `U` contact tensors BEFORE any arm cloning (`§130 Issue III`)
    if expect_native_u_contact:
        exp_u_cc, exp_u_thr = reconstruct_expected_contact_tensors(valid_token_mask=tok_pad_mask.cpu(), arm_kind="U", active_pairs=())
        _require(torch.equal(feats["contact_conditioning"].cpu().long(), exp_u_cc), "Native U contact_conditioning != expected all-UNSPECIFIED!")
        _require(torch.equal(feats["contact_threshold"].cpu().float(), exp_u_thr), "Native U contact_threshold != expected all-zero!")

    # Note: `rel_pos` is model-computed, NOT a native `feats` key!
    _require("rel_pos" not in feats, "`rel_pos` unexpectedly present in raw feats (should be model-computed)")

    # Verify frames presence & shapes when `compute_frames=True` (exact atom-identity checks run below after atom_names built!)
    frames_audit: Dict[str, Any] = {"compute_frames": bool(expect_frames)}
    if expect_frames:
        _require("frames_idx" in feats and "frame_resolved_mask" in feats, "Missing frames_idx / frame_resolved_mask!")
        f_idx = feats["frames_idx"]
        f_mask = feats["frame_resolved_mask"]
        _require(tuple(f_idx.shape) == (1, 1, T_pad, 3), f"Unexpected frames_idx shape: {tuple(f_idx.shape)}")
        _require(tuple(f_mask.shape) == (1, 1, T_pad), f"Unexpected frame_resolved_mask shape: {tuple(f_mask.shape)}")
        valid_f_idx = f_idx[0, 0, :N_valid_tok]
        _require(int(valid_f_idx.min().item()) >= 0 and int(valid_f_idx.max().item()) < N_valid_atoms, "frames_idx out of valid atom range!")
        if T_pad > N_valid_tok:
            _require(not bool(f_mask[0, 0, N_valid_tok:].any().item()), "Padded tokens must have frame_resolved_mask=0")
            _require(int(f_idx[0, 0, N_valid_tok:].abs().sum().item()) == 0, "Padded tokens must have frames_idx=0")
        frames_audit.update({
            "frames_idx_shape": list(f_idx.shape),
            "frame_resolved_mask_shape": list(f_mask.shape),
            "frame_resolved_mask_true_count": int(f_mask[0, 0, :N_valid_tok].bool().sum().item()),
            "frames_idx_min": int(valid_f_idx.min().item()),
            "frames_idx_max": int(valid_f_idx.max().item()),
            "inference_frame_note": "parse_boltz_schema initializes placeholder zero coords so featurizerv2 collinearity sets frame_resolved_mask=False; inference compute_frame_pred(inference=True) validates non-collinearity directly from predicted x_pred using frames_idx.",
        })

    # Verify `atom_to_token`, `token_to_rep_atom` (`disto_idx`), `token_to_center_atom` against `tokenized.tokens`
    a2t_oh = feats["atom_to_token"][0]  # [A_pad, T_pad]
    t2rep_oh = feats["token_to_rep_atom"][0]  # [T_pad, A_pad]
    t2ctr_oh = feats["token_to_center_atom"][0]  # [T_pad, A_pad]
    _require(tuple(a2t_oh.shape) == (A_pad, T_pad), f"atom_to_token shape mismatch: {tuple(a2t_oh.shape)}")
    _require(tuple(t2rep_oh.shape) == (T_pad, A_pad), f"token_to_rep_atom shape mismatch: {tuple(t2rep_oh.shape)}")
    _require(bool((a2t_oh[:N_valid_atoms].sum(dim=-1) == 1).all().item()), "Valid atoms must map to exactly 1 token")
    if A_pad > N_valid_atoms:
        _require(bool((a2t_oh[N_valid_atoms:].sum() == 0).item()), "Padded atoms must have zero atom_to_token rows")

    a2t_valid = a2t_oh[:N_valid_atoms].argmax(dim=-1).cpu().numpy()
    t2rep_valid = t2rep_oh[:N_valid_tok].argmax(dim=-1).cpu().numpy()
    t2ctr_valid = t2ctr_oh[:N_valid_tok].argmax(dim=-1).cpu().numpy()
    _require(bool((t2rep_oh[:N_valid_tok].sum(dim=-1) == 1).all().item()), "Valid tokens must have 1 rep atom")
    if T_pad > N_valid_tok:
        _require(bool((t2rep_oh[N_valid_tok:].sum() == 0).item()), "Padded tokens must have zero token_to_rep_atom")

    asym_tok = feats["asym_id"][0, :N_valid_tok].cpu().numpy()
    ent_tok = feats["entity_id"][0, :N_valid_tok].cpu().numpy()
    sym_tok = feats["sym_id"][0, :N_valid_tok].cpu().numpy()
    res_tok = feats["residue_index"][0, :N_valid_tok].cpu().numpy()  # 0-based in Boltz-2!
    mol_tok = feats["mol_type"][0, :N_valid_tok].cpu().numpy()

    # Cross-check `entity_id` and `sym_id` on padded tokens as well (`§130 Issue III`)
    if T_pad > N_valid_tok:
        _require(int(feats["entity_id"][0, N_valid_tok:].abs().sum().item()) == 0, "Padded entity_id must be 0")
        _require(int(feats["sym_id"][0, N_valid_tok:].abs().sum().item()) == 0, "Padded sym_id must be 0")
    struct_chains = tokenized.structure.chains
    _require(len(struct_chains) == 3, f"Expected 3 structure chains, got {len(struct_chains)}")
    _require(int(struct_chains[0]["entity_id"]) == 0 and int(struct_chains[0]["sym_id"]) == 0, "Chain 0 entity/sym mismatch")
    _require(int(struct_chains[1]["entity_id"]) == 0 and int(struct_chains[1]["sym_id"]) == 1, "Chain 1 entity/sym mismatch")
    _require(int(struct_chains[2]["entity_id"]) == 1 and int(struct_chains[2]["sym_id"]) == 0, "Chain 2 entity/sym mismatch")

    # Cross-check token metadata, exact sequence letters, and atom table ordering
    atom_names: List[str] = []
    atom_asym: List[int] = []
    atom_ent: List[int] = []
    atom_res: List[int] = []
    atom_is_p: List[bool] = []
    atom_is_r: List[bool] = []
    tok_heavy_atoms: List[List[int]] = []
    tok_ca_c1_atom: Dict[int, int] = {}

    struct_atoms = tokenized.structure.atoms
    cursor_atom = 0
    rec_prot_a: List[str] = []
    rec_prot_b: List[str] = []
    rec_rna_c: List[str] = []

    for ti, tok in enumerate(tokenized.tokens):
        t_asym = int(tok["asym_id"])
        t_ent = int(tok["entity_id"])
        t_sym = int(tok["sym_id"])
        t_res = int(tok["res_idx"])
        t_mol = int(tok["mol_type"])
        t_start = int(tok["atom_idx"])
        t_num = int(tok["atom_num"])
        _require(
            int(asym_tok[ti]) == t_asym
            and int(ent_tok[ti]) == t_ent
            and int(sym_tok[ti]) == t_sym
            and int(res_tok[ti]) == t_res
            and int(mol_tok[ti]) == t_mol,
            f"Token {ti} feat mismatch vs tokenized.tokens",
        )
        ch_rec = struct_chains[t_asym]
        _require(int(ch_rec["entity_id"]) == t_ent and int(ch_rec["sym_id"]) == t_sym, f"Token {ti} entity/sym mismatch vs chain {t_asym}")

        # Verify rep atom (`disto_idx`) and center atom (`center_idx`) exact alignment
        exp_rep = cursor_atom + int(tok["disto_idx"]) - t_start
        exp_ctr = cursor_atom + int(tok["center_idx"]) - t_start
        _require(int(t2rep_valid[ti]) == exp_rep, f"Token {ti} token_to_rep_atom={t2rep_valid[ti]} != disto_idx={exp_rep}")
        _require(int(t2ctr_valid[ti]) == exp_ctr, f"Token {ti} token_to_center_atom={t2ctr_valid[ti]} != center_idx={exp_ctr}")

        # Sequence character check
        rname = str(tok["res_name"])
        if t_mol == int(boltz_const.chain_type_ids["PROTEIN"]):
            ch = boltz_const.prot_token_to_letter[rname]
            if t_asym == 0:
                rec_prot_a.append(ch)
            elif t_asym == 1:
                rec_prot_b.append(ch)
            else:
                raise ValueError(f"Unexpected protein asym_id={t_asym}")
            target_bb = "CA"
        elif t_mol == int(boltz_const.chain_type_ids["RNA"]):
            ch = boltz_const.rna_token_to_letter[rname]
            _require(t_asym == 2, f"Unexpected RNA asym_id={t_asym}")
            rec_rna_c.append(ch)
            target_bb = "C1'"
        else:
            raise ValueError(f"Unexpected non-prot/RNA mol_type={t_mol}")

        t_atoms = struct_atoms[t_start : t_start + t_num]
        heavy_list: List[int] = []
        found_bb: Optional[int] = None
        for offset, a_rec in enumerate(t_atoms):
            gi = cursor_atom + offset
            _require(int(a2t_valid[gi]) == ti, f"Atom {gi} atom_to_token={a2t_valid[gi]} != {ti}")
            aname = str(a_rec["name"])
            atom_names.append(aname)
            atom_asym.append(t_asym)
            atom_ent.append(int(ent_tok[ti]))
            atom_res.append(t_res)
            atom_is_p.append(t_mol == int(boltz_const.chain_type_ids["PROTEIN"]))
            atom_is_r.append(t_mol == int(boltz_const.chain_type_ids["RNA"]))
            # Boltz-2 parse_polymer strips hydrogens; guard against any H anyway
            if not aname.startswith("H"):
                heavy_list.append(gi)
            if aname == target_bb:
                _require(found_bb is None, f"Duplicate {target_bb} in token {ti}")
                found_bb = gi
        _require(found_bb is not None, f"Missing backbone atom {target_bb} in token {ti} ({rname})")
        _require(len(heavy_list) > 0, f"Token {ti} has 0 heavy atoms")
        tok_ca_c1_atom[ti] = int(found_bb)
        tok_heavy_atoms.append(heavy_list)
        cursor_atom += t_num

    _require(cursor_atom == N_valid_atoms, f"Cursor atom count {cursor_atom} != N_valid_atoms {N_valid_atoms}")
    _require("".join(rec_prot_a) == prot_seq, "Parsed copy A sequence mismatch!")
    _require("".join(rec_prot_b) == prot_seq, "Parsed copy B sequence mismatch!")
    _require("".join(rec_rna_c) == rna_seq, "Parsed RNA chain C sequence mismatch!")

    # Exact per-token `frames_idx` atom-identity and token-ownership verification
    if expect_frames:
        f_idx_np = feats["frames_idx"][0, 0, :N_valid_tok].cpu().numpy()
        for ti in range(N_valid_tok):
            fa, fb, fc = int(f_idx_np[ti, 0]), int(f_idx_np[ti, 1]), int(f_idx_np[ti, 2])
            _require(len({fa, fb, fc}) == 3, f"Token {ti} frames_idx has duplicate atom indices: {(fa, fb, fc)}")
            _require(int(a2t_valid[fa]) == ti and int(a2t_valid[fb]) == ti and int(a2t_valid[fc]) == ti, f"Token {ti} frames_idx crosses token boundary!")
            triple_names = (atom_names[fa], atom_names[fb], atom_names[fc])
            if int(mol_tok[ti]) == int(boltz_const.chain_type_ids["PROTEIN"]):
                _require(triple_names == ("N", "CA", "C"), f"Protein token {ti} frame atoms {triple_names} != ('N', 'CA', 'C')")
            elif int(mol_tok[ti]) == int(boltz_const.chain_type_ids["RNA"]):
                _require(triple_names == ("C1'", "C3'", "C4'"), f"RNA token {ti} frame atoms {triple_names} != (\"C1'\", \"C3'\", \"C4'\")")
        frames_audit["all_valid_tokens_exact_frame_atom_triples_verified"] = True
        frames_audit["n_valid_tokens_with_verified_frame_triples"] = int(N_valid_tok)

    # Per-chain backbone atom arrays for Kabsch RMSD (`CA` on chains 0,1; `C1'` on chain 2)
    chain_bb_atoms: Dict[int, np.ndarray] = {0: [], 1: [], 2: []}  # type: ignore[dict-item]
    for ti in range(N_valid_tok):
        chain_bb_atoms[int(asym_tok[ti])].append(tok_ca_c1_atom[ti])
    chain_bb_atoms_np = {cid: np.array(idxs, dtype=np.int64) for cid, idxs in chain_bb_atoms.items()}
    _require(len(chain_bb_atoms_np[0]) == len(prot_seq) and len(chain_bb_atoms_np[1]) == len(prot_seq) and len(chain_bb_atoms_np[2]) == len(rna_seq), "Chain backbone counts mismatch")

    # Token lookup by (asym_id, res_idx_0based) and (entity_id, res_idx_0based)
    tok_by_asym_res: Dict[Tuple[int, int], int] = {}
    toks_by_ent_res: Dict[Tuple[int, int], List[int]] = {}
    for ti in range(N_valid_tok):
        key_ar = (int(asym_tok[ti]), int(res_tok[ti]))
        _require(key_ar not in tok_by_asym_res, f"Duplicate (asym, res_idx): {key_ar}")
        tok_by_asym_res[key_ar] = ti
        toks_by_ent_res.setdefault((int(ent_tok[ti]), int(res_tok[ti])), []).append(ti)

    # Resolved method_feature values
    mf_vals = sorted(set(int(x) for x in feats["method_feature"][0, :N_valid_tok].cpu().tolist()))
    id_to_method = {v: k for k, v in boltz_const.method_types_ids.items()}

    return {
        "n_valid_tokens": N_valid_tok,
        "t_pad": T_pad,
        "n_valid_atoms": N_valid_atoms,
        "a_pad": A_pad,
        "atom_names": atom_names,
        "atom_names_sha256": sha256_bytes("\n".join(atom_names).encode("ascii")),
        "atom_asym_np": np.array(atom_asym, dtype=np.int64),
        "atom_ent_np": np.array(atom_ent, dtype=np.int64),
        "atom_res_np": np.array(atom_res, dtype=np.int64),
        "atom_is_p_np": np.array(atom_is_p, dtype=bool),
        "atom_is_r_np": np.array(atom_is_r, dtype=bool),
        "asym_tok_np": asym_tok,
        "ent_tok_np": ent_tok,
        "res_tok_np": res_tok,
        "mol_tok_np": mol_tok,
        "tok_ca_c1_atom": tok_ca_c1_atom,
        "tok_rep_atom": {ti: int(t2rep_valid[ti]) for ti in range(N_valid_tok)},
        "tok_heavy_atoms": tok_heavy_atoms,
        "chain_bb_atoms_np": chain_bb_atoms_np,
        "tok_by_asym_res": tok_by_asym_res,
        "toks_by_ent_res": toks_by_ent_res,
        "valid_asym_ids": [0, 1, 2],
        "method_feature_values": mf_vals,
        "method_feature_names": [id_to_method.get(v, f"id_{v}") for v in mf_vals],
        "frames_audit": frames_audit,
        "msa_tensor_shape": list(feats["msa"].shape),
    }


# ---------------------------------------------------------------------------
# 4. Arm ContactConditioning Builder & Cell-by-Cell Independent Verifier
# ---------------------------------------------------------------------------


def map_packet_to_single_copy_token_pairs(
    restraints: Sequence[Mapping[str, Any]],
    *,
    prot_copy_asym_id: int,
    rna_asym_id: int,
    tok_by_asym_res: Mapping[Tuple[int, int], int],
) -> List[Tuple[int, int, float]]:
    """Map 1-based entity restraints to 0-based Boltz-2 `(tok_i, tok_j, upper_A)` on one protein copy + RNA."""
    _require(prot_copy_asym_id in (0, 1), f"Invalid protein copy asym_id={prot_copy_asym_id}")
    out: List[Tuple[int, int, float]] = []
    seen = set()
    for r in restraints:
        ea, ra_1b = int(r["entity_a"]), int(r["res_a"])
        eb, rb_1b = int(r["entity_b"]), int(r["res_b"])
        upper_A = float(r["upper_A"])
        _require(ea == 0 and eb == 1, f"Expected protein(0)-RNA(1) restraint, got ({ea}, {eb})")
        ti = tok_by_asym_res[(prot_copy_asym_id, ra_1b - 1)]
        tj = tok_by_asym_res[(rna_asym_id, rb_1b - 1)]
        pair_key = (min(ti, tj), max(ti, tj))
        _require(pair_key not in seen, f"Duplicate mapped token pair: {pair_key}")
        seen.add(pair_key)
        out.append((ti, tj, upper_A))
    return out


def reconstruct_expected_contact_tensors(
    *,
    valid_token_mask: torch.Tensor,  # [T_pad] bool
    arm_kind: str,  # "U", "B", "C_A", "C_B", "W_A", "W_B"
    active_pairs: Sequence[Tuple[int, int, float]] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independently reconstruct expected dense `contact_conditioning [1, T, T, 5]` & `contact_threshold [1, T, T]`."""
    _require(valid_token_mask.ndim == 1 and valid_token_mask.dtype == torch.bool, "valid_token_mask must be 1D bool")
    T = int(valid_token_mask.shape[0])
    vp = valid_token_mask[:, None] & valid_token_mask[None, :]  # [T, T]

    cc = torch.zeros((1, T, T, 5), dtype=torch.long)
    thr = torch.zeros((1, T, T), dtype=torch.float32)

    if arm_kind == "U":
        _require(len(active_pairs) == 0, "Arm U must have 0 active pairs")
        cc[0, vp, CC_UNSPECIFIED] = 1
    elif arm_kind == "B":
        _require(len(active_pairs) == 0, "Arm B must have 0 active pairs")
        cc[0, vp, CC_UNSELECTED] = 1
    elif arm_kind in ("C_A", "C_B", "W_A", "W_B"):
        _require(len(active_pairs) > 0, f"Arm {arm_kind} must have >=1 active pairs")
        cc[0, vp, CC_UNSELECTED] = 1
        for ti, tj, d_upper in active_pairs:
            _require(0 <= ti < T and 0 <= tj < T and ti != tj, f"Invalid token pair ({ti}, {tj})")
            _require(bool(valid_token_mask[ti].item()) and bool(valid_token_mask[tj].item()), "Active pair hits padded token")
            for a, b in ((ti, tj), (tj, ti)):
                cc[0, a, b, :] = 0
                cc[0, a, b, CC_CONTACT] = 1
                thr[0, a, b] = float(d_upper)
    else:
        raise ValueError(f"Unknown arm_kind: {arm_kind}")
    return cc, thr


def verify_arm_feats_cell_by_cell(
    *,
    feats_arm: Mapping[str, torch.Tensor],
    base_shared_shas: Mapping[str, str],
    arm_kind: str,
    active_pairs: Sequence[Tuple[int, int, float]] = (),
    context: str = "",
) -> Dict[str, Any]:
    """Fail-closed cell-by-cell verification of dense `contact_conditioning`/`contact_threshold`,
    symmetry on token axes (1, 2), padding zeros, empty sparse potential tensors, and shared-feats SHAs."""
    verify_shared_feats_unchanged(feats_arm, base_shared_shas, context=f"verify_arm:{context}")

    valid_mask = feats_arm["token_pad_mask"][0].bool().cpu()
    T = int(valid_mask.shape[0])
    N_valid = int(valid_mask.sum().item())
    vp = valid_mask[:, None] & valid_mask[None, :]
    exp_cc, exp_thr = reconstruct_expected_contact_tensors(
        valid_token_mask=valid_mask, arm_kind=arm_kind, active_pairs=active_pairs
    )

    cc = feats_arm["contact_conditioning"].detach().cpu()
    thr = feats_arm["contact_threshold"].detach().cpu()
    _require(tuple(cc.shape) == (1, T, T, 5), f"[{context}] Unexpected contact_conditioning shape: {tuple(cc.shape)}")
    _require(tuple(thr.shape) == (1, T, T), f"[{context}] Unexpected contact_threshold shape: {tuple(thr.shape)}")
    _require(torch.equal(cc, cc.transpose(1, 2)), f"[{context}] contact_conditioning not symmetric on token axes (1,2)")
    _require(torch.equal(thr, thr.transpose(1, 2)), f"[{context}] contact_threshold not symmetric on token axes (1,2)")
    _require(torch.equal(cc.long(), exp_cc), f"[{context}] Cell-by-cell contact_conditioning mismatch against expected!")
    _require(torch.equal(thr.float(), exp_thr), f"[{context}] Cell-by-cell contact_threshold mismatch against expected!")

    # Explicitly assert padding zeros
    if (~vp).any():
        _require(int(cc[0, ~vp].abs().sum().item()) == 0, f"[{context}] Non-zero padded contact_conditioning!")
        _require(float(thr[0, ~vp].abs().max().item()) == 0.0, f"[{context}] Non-zero padded contact_threshold!")

    # Explicitly assert empty sparse potential tensors (`force=False`)
    _require(tuple(feats_arm["contact_pair_index"].shape) == (1, 2, 0), f"[{context}] Non-empty contact_pair_index")
    _require(tuple(feats_arm["contact_union_index"].shape) == (1, 0), f"[{context}] Non-empty contact_union_index")
    _require(tuple(feats_arm["contact_negation_mask"].shape) == (1, 0), f"[{context}] Non-empty contact_negation_mask")
    _require(tuple(feats_arm["contact_thresholds"].shape) == (1, 0), f"[{context}] Non-empty contact_thresholds")

    class_counts = {
        "UNSPECIFIED": int(cc[0, vp, CC_UNSPECIFIED].sum().item()),
        "UNSELECTED": int(cc[0, vp, CC_UNSELECTED].sum().item()),
        "POCKET>BINDER": int(cc[0, vp, CC_POCKET_BINDER].sum().item()),
        "BINDER>POCKET": int(cc[0, vp, CC_BINDER_POCKET].sum().item()),
        "CONTACT": int(cc[0, vp, CC_CONTACT].sum().item()),
    }
    expected_directed_contacts = 2 * len(active_pairs)
    _require(class_counts["CONTACT"] == expected_directed_contacts, f"[{context}] CONTACT count mismatch")
    _require(class_counts["POCKET>BINDER"] == 0 and class_counts["BINDER>POCKET"] == 0, f"[{context}] Unexpected pocket classes")
    if arm_kind == "U":
        _require(class_counts["UNSPECIFIED"] == N_valid * N_valid and class_counts["UNSELECTED"] == 0, f"[{context}] Arm U count mismatch")
    else:
        _require(class_counts["UNSPECIFIED"] == 0 and class_counts["UNSELECTED"] == N_valid * N_valid - expected_directed_contacts, f"[{context}] Background count mismatch")

    return {
        "arm_kind": arm_kind,
        "n_valid_tokens": N_valid,
        "t_pad": T,
        "class_counts_valid": class_counts,
        "contact_conditioning_sha256": sha256_tensor(cc.long()),
        "contact_threshold_sha256": sha256_tensor(thr.float()),
        "shared_feats_sha_digest": shared_shas_digest(base_shared_shas),
        "symmetric_token_axes_1_2": True,
        "padding_exact_zero": True,
        "sparse_force_tensors_empty": True,
        "cell_by_cell_verified": True,
    }


def build_arm_feats_from_base(
    *,
    feats_U: Mapping[str, torch.Tensor],
    base_shared_shas: Mapping[str, str],
    arm_kind: str,
    active_pairs: Sequence[Tuple[int, int, float]] = (),
    context: str = "",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Shallow-clone `feats_U` replacing ONLY `contact_conditioning` & `contact_threshold` (for `U`, verify native directly!)."""
    valid_mask = feats_U["token_pad_mask"][0].bool().cpu()
    exp_cc, exp_thr = reconstruct_expected_contact_tensors(
        valid_token_mask=valid_mask, arm_kind=arm_kind, active_pairs=active_pairs
    )
    feats_arm = dict(feats_U)
    if arm_kind == "U":
        # Verify native `feats_U` tensors directly without overwriting (`§130 Issue III`)
        _require(torch.equal(feats_U["contact_conditioning"].cpu().long(), exp_cc), f"[{context}] Native U contact_conditioning mismatch!")
        _require(torch.equal(feats_U["contact_threshold"].cpu().float(), exp_thr), f"[{context}] Native U contact_threshold mismatch!")
    else:
        feats_arm["contact_conditioning"] = exp_cc.to(dtype=feats_U["contact_conditioning"].dtype, device=feats_U["contact_conditioning"].device)
        feats_arm["contact_threshold"] = exp_thr.to(dtype=feats_U["contact_threshold"].dtype, device=feats_U["contact_threshold"].device)
    audit = verify_arm_feats_cell_by_cell(
        feats_arm=feats_arm,
        base_shared_shas=base_shared_shas,
        arm_kind=arm_kind,
        active_pairs=active_pairs,
        context=context,
    )
    return feats_arm, audit


def move_feats_to_device(feats_cpu: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in feats_cpu.items():
        if torch.is_tensor(v):
            out[k] = v.to(device=device, non_blocking=False)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# 5. Stock-Parity Diffusion Noise Tape & Guarded Replay Controller
# ---------------------------------------------------------------------------


def compute_boltz2_schedule_cpu_fp32(
    *,
    num_sampling_steps: int,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    rho: float,
    gamma_0: float,
    gamma_min: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU FP32 match to `AtomDiffusion.sample_schedule` & `gammas` (`diffusionv2.py:276-292,331-333`)."""
    inv_rho = 1.0 / float(rho)
    steps = torch.arange(int(num_sampling_steps), device="cpu", dtype=torch.float32)
    sigmas = (
        float(sigma_max) ** inv_rho
        + steps / (int(num_sampling_steps) - 1) * (float(sigma_min) ** inv_rho - float(sigma_max) ** inv_rho)
    ) ** float(rho)
    sigmas = sigmas * float(sigma_data)
    sigmas = F.pad(sigmas, (0, 1), value=0.0)
    gammas = torch.where(sigmas > float(gamma_min), float(gamma_0), 0.0).to(torch.float32)
    return sigmas, gammas


@dataclasses.dataclass
class DiffusionNoiseTape:
    sigmas: torch.Tensor        # [N_step + 1] FP32 CPU
    gammas: torch.Tensor        # [N_step + 1] FP32 CPU
    eps0: torch.Tensor          # [S, A_pad, 3] FP32 CPU
    random_R: torch.Tensor      # [N_step, S, 3, 3] FP32 CPU
    random_tr: torch.Tensor     # [N_step, S, 1, 3] FP32 CPU (native 4-D!)
    eps_std: torch.Tensor       # [N_step, S, A_pad, 3] FP32 CPU (standard normal, always drawn!)
    num_sampling_steps: int
    multiplicity: int
    a_pad: int
    base_seed: int
    expected_shas: Dict[str, str]
    per_step_shas: List[str]
    tape_bundle_sha256: str


def _compute_step_slice_sha(
    sigma_tm: torch.Tensor,
    sigma_t: torch.Tensor,
    gamma_next: torch.Tensor,
    r_step: torch.Tensor,
    tr_step: torch.Tensor,
    eps_step: torch.Tensor,
) -> str:
    h = hashlib.sha256()
    for t in (sigma_tm, sigma_t, gamma_next, r_step, tr_step, eps_step):
        h.update(sha256_tensor(t).encode("ascii"))
    return h.hexdigest()


def build_diffusion_noise_tape(
    *,
    structure_module: Any,
    num_sampling_steps: int,
    multiplicity: int,
    a_pad: int,
    base_seed: int = TAPE_BASE_SEED,
) -> DiffusionNoiseTape:
    """Build deterministic CPU FP32 tape in EXACT stock `AtomDiffusion.sample()` RNG consumption order!"""
    sigmas, gammas = compute_boltz2_schedule_cpu_fp32(
        num_sampling_steps=num_sampling_steps,
        sigma_min=float(structure_module.sigma_min),
        sigma_max=float(structure_module.sigma_max),
        sigma_data=float(structure_module.sigma_data),
        rho=float(structure_module.rho),
        gamma_0=float(structure_module.gamma_0),
        gamma_min=float(structure_module.gamma_min),
    )

    with _IsolatedCpuRng(int(base_seed)):
        eps0 = torch.randn((multiplicity, a_pad, 3), device="cpu", dtype=torch.float32)
        r_list: List[torch.Tensor] = []
        tr_list: List[torch.Tensor] = []
        eps_list: List[torch.Tensor] = []
        for _step_idx in range(num_sampling_steps):
            # Exact stock order (`diffusionv2.py:345-373`): R, tr FIRST, then standard normal eps (even if noise_var==0!)
            r_i, tr_i = compute_random_augmentation(multiplicity, device="cpu", dtype=torch.float32)
            _require(tuple(r_i.shape) == (multiplicity, 3, 3), f"Unexpected R shape: {tuple(r_i.shape)}")
            _require(tuple(tr_i.shape) == (multiplicity, 1, 3), f"Unexpected tr shape: {tuple(tr_i.shape)}")
            eps_i = torch.randn((multiplicity, a_pad, 3), device="cpu", dtype=torch.float32)
            r_list.append(r_i)
            tr_list.append(tr_i)
            eps_list.append(eps_i)

    random_R = torch.stack(r_list, dim=0)
    random_tr = torch.stack(tr_list, dim=0)
    eps_std = torch.stack(eps_list, dim=0)

    # Verify proper SO(3) determinants
    dets = torch.linalg.det(random_R)
    _require(float((dets - 1.0).abs().max().item()) < 1e-4, "random_R not proper SO(3) det=+1")

    expected_shas = {
        "sigmas": sha256_tensor(sigmas),
        "gammas": sha256_tensor(gammas),
        "eps0": sha256_tensor(eps0),
        "random_R": sha256_tensor(random_R),
        "random_tr": sha256_tensor(random_tr),
        "eps_std": sha256_tensor(eps_std),
    }
    per_step_shas = [
        _compute_step_slice_sha(
            sigmas[i], sigmas[i + 1], gammas[i + 1], random_R[i], random_tr[i], eps_std[i]
        )
        for i in range(num_sampling_steps)
    ]
    bundle_sha = sha256_bytes(strict_json_dumps({"shas": expected_shas, "per_step": per_step_shas}).encode("utf-8"))
    return DiffusionNoiseTape(
        sigmas=sigmas,
        gammas=gammas,
        eps0=eps0,
        random_R=random_R,
        random_tr=random_tr,
        eps_std=eps_std,
        num_sampling_steps=int(num_sampling_steps),
        multiplicity=int(multiplicity),
        a_pad=int(a_pad),
        base_seed=int(base_seed),
        expected_shas=expected_shas,
        per_step_shas=per_step_shas,
        tape_bundle_sha256=bundle_sha,
    )


def verify_steering_args_force_free(steering_args: Mapping[str, Any]) -> None:
    _require(steering_args is not None, "steering_args must be explicitly provided")
    _require(bool(steering_args.get("fk_steering", True)) is False, f"fk_steering must be False, got {steering_args}")
    _require(bool(steering_args.get("physical_guidance_update", True)) is False, f"physical_guidance_update must be False, got {steering_args}")
    _require(bool(steering_args.get("contact_guidance_update", True)) is False, f"contact_guidance_update must be False, got {steering_args}")
    _require(int(steering_args.get("num_gd_steps", -1)) == 0, f"num_gd_steps must be 0, got {steering_args}")


def run_tape_replay_diffusion(
    *,
    structure_module: Any,
    tape: DiffusionNoiseTape,
    s_trunk: torch.Tensor,
    s_inputs: torch.Tensor,
    feats: Mapping[str, torch.Tensor],
    diffusion_conditioning: Mapping[str, Any],
    atom_mask: torch.Tensor,  # [1, A_pad] float
    steering_args: Mapping[str, Any],
    num_sampling_steps: int,
    multiplicity: int,
    max_parallel_samples: Optional[int] = MAX_PARALLEL_SAMPLES,
    device: torch.device,
    record_step_trace: bool = False,
    # Test-only fault-injection hooks (MUST be None in all normal/production calls!)
    _test_step_indices_override: Optional[Sequence[int]] = None,
    _test_pre_step_hook: Optional[Callable[[int, DiffusionNoiseTape], None]] = None,
) -> Dict[str, Any]:
    """Exact stock-parity (`diffusionv2.py:276-292,330-394,512-530`) tape-replay diffusion inside `torch.no_grad()`."""
    # --- Pre-step-0 hard guards (fail BEFORE denoiser step 0!) ---
    POTENTIALS_GUARD.verify_active_and_unused()
    verify_steering_args_force_free(steering_args)
    _require(int(num_sampling_steps) == tape.num_sampling_steps, f"Step count mismatch: {num_sampling_steps} vs tape {tape.num_sampling_steps}")
    _require(int(multiplicity) == tape.multiplicity, f"Multiplicity mismatch: {multiplicity} vs tape {tape.multiplicity}")
    _require(max_parallel_samples in (None, multiplicity), f"max_parallel_samples must be None or {multiplicity}, got {max_parallel_samples}")
    _require(tuple(feats["contact_pair_index"].shape)[-1] == 0, "Non-empty contact_pair_index forbidden in Stage-1!")
    _require(tuple(feats["contact_thresholds"].shape)[-1] == 0, "Non-empty contact_thresholds forbidden in Stage-1!")
    _require(int(atom_mask.shape[0]) == 1 and int(atom_mask.shape[1]) == tape.a_pad, f"atom_mask shape {tuple(atom_mask.shape)} != (1, {tape.a_pad})")

    # Verify tape shapes (`random_tr` MUST be 4-D [N_step, S, 1, 3]!)
    _require(tuple(tape.sigmas.shape) == (num_sampling_steps + 1,), f"Bad sigmas shape: {tuple(tape.sigmas.shape)}")
    _require(tuple(tape.gammas.shape) == (num_sampling_steps + 1,), f"Bad gammas shape: {tuple(tape.gammas.shape)}")
    _require(tuple(tape.eps0.shape) == (multiplicity, tape.a_pad, 3), f"Bad eps0 shape: {tuple(tape.eps0.shape)}")
    _require(tuple(tape.random_R.shape) == (num_sampling_steps, multiplicity, 3, 3), f"Bad random_R shape: {tuple(tape.random_R.shape)}")
    _require(tuple(tape.random_tr.shape) == (num_sampling_steps, multiplicity, 1, 3), f"Bad random_tr shape (must be 4-D): {tuple(tape.random_tr.shape)}")
    _require(tuple(tape.eps_std.shape) == (num_sampling_steps, multiplicity, tape.a_pad, 3), f"Bad eps_std shape: {tuple(tape.eps_std.shape)}")

    # Verify pre-step-0 SHA-256 of ALL 6 tape tensors AND recomputed schedule match
    pre_shas = {
        "sigmas": sha256_tensor(tape.sigmas),
        "gammas": sha256_tensor(tape.gammas),
        "eps0": sha256_tensor(tape.eps0),
        "random_R": sha256_tensor(tape.random_R),
        "random_tr": sha256_tensor(tape.random_tr),
        "eps_std": sha256_tensor(tape.eps_std),
    }
    for k, exp in tape.expected_shas.items():
        _require(pre_shas[k] == exp, f"Tape tensor `{k}` tampered BEFORE step 0! {pre_shas[k]} != {exp}")

    exp_sigmas, exp_gammas = compute_boltz2_schedule_cpu_fp32(
        num_sampling_steps=num_sampling_steps,
        sigma_min=float(structure_module.sigma_min),
        sigma_max=float(structure_module.sigma_max),
        sigma_data=float(structure_module.sigma_data),
        rho=float(structure_module.rho),
        gamma_0=float(structure_module.gamma_0),
        gamma_min=float(structure_module.gamma_min),
    )
    _require(torch.equal(tape.sigmas, exp_sigmas), "Tape sigmas do not match structure_module schedule!")
    _require(torch.equal(tape.gammas, exp_gammas), "Tape gammas do not match structure_module schedule!")

    # --- Replay loop (strictly inside torch.no_grad & pure FP32) ---
    step_scale = float(structure_module.step_scale)
    noise_scale = float(structure_module.noise_scale)
    align_rev = bool(structure_module.alignment_reverse_diff)

    atom_mask_rep = atom_mask.to(device=device, dtype=torch.float32).repeat_interleave(multiplicity, 0)  # [S, A_pad]
    init_sigma = float(tape.sigmas[0].item())
    atom_coords = (init_sigma * tape.eps0.to(device=device, dtype=torch.float32))

    step_sequence = list(range(num_sampling_steps)) if _test_step_indices_override is None else list(_test_step_indices_override)
    consumed_steps: List[int] = []
    consumed_step_shas: List[str] = []
    n_denoiser_batches = 0
    n_sample_steps = 0
    grad_seen_enabled = False
    step_trace: List[Dict[str, Any]] = []

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for expected_pos, step_idx in enumerate(step_sequence):
            if _test_pre_step_hook is not None:
                _test_pre_step_hook(step_idx, tape)

            # Enforce strict monotonic index order `0, 1, ..., N_step - 1`
            _require(step_idx == expected_pos, f"Tape step order/skip violation: expected {expected_pos}, got {step_idx}")
            _require(0 <= step_idx < num_sampling_steps, f"Tape step index out of bounds: {step_idx}")

            # Verify live per-step tensor slice binding (catches mid-run tape mutation!)
            s_tm_t = tape.sigmas[step_idx]
            s_t_t = tape.sigmas[step_idx + 1]
            g_next_t = tape.gammas[step_idx + 1]
            r_cpu = tape.random_R[step_idx]
            tr_cpu = tape.random_tr[step_idx]
            eps_cpu = tape.eps_std[step_idx]
            live_slice_sha = _compute_step_slice_sha(s_tm_t, s_t_t, g_next_t, r_cpu, tr_cpu, eps_cpu)
            _require(
                live_slice_sha == tape.per_step_shas[step_idx],
                f"Mid-run tape mutation detected at step {step_idx}! {live_slice_sha} != {tape.per_step_shas[step_idx]}",
            )
            consumed_steps.append(int(step_idx))
            consumed_step_shas.append(live_slice_sha)

            r_dev = r_cpu.to(device=device, dtype=torch.float32)
            tr_dev = tr_cpu.to(device=device, dtype=torch.float32)
            eps_dev = eps_cpu.to(device=device, dtype=torch.float32)

            # Exact stock augmentation (`diffusionv2.py:348-351`): center over full padded atom axis, rotate, translate
            atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdim=True)
            atom_coords = torch.einsum("bmd,bds->bms", atom_coords, r_dev) + tr_dev

            sigma_tm = float(s_tm_t.item())
            sigma_t = float(s_t_t.item())
            gamma = float(g_next_t.item())  # Explicitly `gammas[step_idx + 1]`!

            t_hat = sigma_tm * (1.0 + gamma)
            noise_var = (noise_scale ** 2) * (t_hat ** 2 - sigma_tm ** 2)
            eps = math.sqrt(noise_var) * eps_dev  # Standard normal scaled ONCE!
            atom_coords_noisy = atom_coords + eps

            if torch.is_grad_enabled():
                grad_seen_enabled = True
                raise RuntimeError(f"Autograd unexpectedly enabled at diffusion step {step_idx}!")
            _require(int(atom_coords_noisy.shape[0]) == multiplicity, f"Partial batch forbidden: {atom_coords_noisy.shape[0]} != {multiplicity}")

            atom_coords_denoised = structure_module.preconditioned_network_forward(
                atom_coords_noisy,
                t_hat,
                network_condition_kwargs=dict(
                    multiplicity=multiplicity,
                    s_trunk=s_trunk.float(),
                    s_inputs=s_inputs.float(),
                    feats=feats,
                    diffusion_conditioning=diffusion_conditioning,
                ),
            )
            n_denoiser_batches += 1
            n_sample_steps += multiplicity

            if record_step_trace:
                step_trace.append({
                    "step_idx": int(step_idx),
                    "t_hat": float(t_hat),
                    "atom_coords_noisy": atom_coords_noisy.detach().cpu().clone(),
                    "atom_coords_denoised": atom_coords_denoised.detach().cpu().clone(),
                })

            if align_rev:
                atom_coords_noisy = weighted_rigid_align(
                    atom_coords_noisy.float(),
                    atom_coords_denoised.float(),
                    atom_mask_rep.float(),
                    atom_mask_rep.float(),
                ).to(atom_coords_denoised.dtype)

            denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
            atom_coords = atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma

    # --- Post-step-end checks (detect skipped trailing steps or post-run mutation!) ---
    _require(consumed_steps == list(range(num_sampling_steps)), f"Incomplete/skipped tape steps: len={len(consumed_steps)} vs {num_sampling_steps}")
    _require(n_denoiser_batches == num_sampling_steps, f"Denoiser batch count {n_denoiser_batches} != {num_sampling_steps}")
    _require(n_sample_steps == num_sampling_steps * multiplicity, f"Sample-step count mismatch")
    _require(not grad_seen_enabled, "Autograd was enabled during diffusion")
    POTENTIALS_GUARD.verify_active_and_unused()

    post_shas = {
        "sigmas": sha256_tensor(tape.sigmas),
        "gammas": sha256_tensor(tape.gammas),
        "eps0": sha256_tensor(tape.eps0),
        "random_R": sha256_tensor(tape.random_R),
        "random_tr": sha256_tensor(tape.random_tr),
        "eps_std": sha256_tensor(tape.eps_std),
    }
    for k, exp in tape.expected_shas.items():
        _require(post_shas[k] == exp, f"Tape tensor `{k}` changed AFTER diffusion! {post_shas[k]} != {exp}")

    x_out_cpu = atom_coords.detach().cpu().to(torch.float32)
    _require(bool(torch.isfinite(x_out_cpu).all().item()), "Non-finite diffusion output coordinates!")

    return {
        "sample_atom_coords_cpu": x_out_cpu,
        "coords_sha256": sha256_tensor(x_out_cpu),
        "audit": {
            "num_sampling_steps": int(num_sampling_steps),
            "multiplicity": int(multiplicity),
            "max_parallel_samples": int(multiplicity if max_parallel_samples is None else max_parallel_samples),
            "n_denoiser_batches": int(n_denoiser_batches),
            "n_sample_steps": int(n_sample_steps),
            "consumed_step_count": len(consumed_steps),
            "consumed_steps_exact_0_to_N_minus_1": bool(consumed_steps == list(range(num_sampling_steps))),
            "consumed_steps_digest": sha256_bytes(",".join(str(x) for x in consumed_steps).encode("ascii")),
            "consumed_step_shas_digest": sha256_bytes("\n".join(consumed_step_shas).encode("ascii")),
            "tape_pre_shas": dict(pre_shas),
            "tape_post_shas": dict(post_shas),
            "tape_pre_shas_verified": True,
            "tape_post_shas_verified": True,
            "tape_bundle_sha256": tape.tape_bundle_sha256,
            "grad_enabled_ever": False,
            "potentials_call_count": int(POTENTIALS_GUARD.call_count),
        },
        "step_trace": step_trace if record_step_trace else None,
    }


# ---------------------------------------------------------------------------
# 6. Explicit Trunk + Conditioning & Validated Complete-Tuple Confidence Scoring
# ---------------------------------------------------------------------------


def audit_to_keys_callable(to_keys: Any, a_pad: int, device: torch.device) -> Dict[str, Any]:
    """Verify `to_keys` callable identity, `indexing_matrix`, `W/H` bindings, and fixed probe output (`encodersv2.py:346-352`)."""
    _require(isinstance(to_keys, functools.partial), f"to_keys must be functools.partial, got {type(to_keys)}")
    _require(to_keys.func is boltz_encv2.single_to_keys, "to_keys.func is NOT boltz.model.modules.encodersv2.single_to_keys!")
    kw = dict(to_keys.keywords or {})
    _require("indexing_matrix" in kw and "W" in kw and "H" in kw, f"to_keys missing expected bindings: {list(kw.keys())}")
    idx_mat = kw["indexing_matrix"]
    W_val = int(kw["W"])
    H_val = int(kw["H"])
    _require(torch.is_tensor(idx_mat), "to_keys indexing_matrix is not a Tensor")
    # Deterministic fixed probe tensor `[1, A_pad, 3]`
    probe = torch.arange(a_pad * 3, dtype=torch.float32, device=device).reshape(1, a_pad, 3) / float(max(1, a_pad * 3))
    with torch.no_grad():
        probe_out = to_keys(probe)
    return {
        "func_is_single_to_keys": True,
        "W": W_val,
        "H": H_val,
        "indexing_matrix_shape": list(idx_mat.shape),
        "indexing_matrix_sha256": sha256_tensor(idx_mat),
        "probe_output_shape": list(probe_out.shape),
        "probe_output_sha256": sha256_tensor(probe_out),
    }


def run_boltz2_trunk_and_conditioning(
    *,
    model: Any,
    feats_dev: Mapping[str, torch.Tensor],
    base_shared_shas: Mapping[str, str],
    recycling_steps: int,
    a_pad: int,
    device: torch.device,
    context: str,
) -> Dict[str, Any]:
    """Run Boltz-2 trunk + distogram + diffusion_conditioning WITHOUT triggering built-in confidence scoring."""
    POTENTIALS_GUARD.verify_active_and_unused()
    _require(bool(model.use_kernels) is False, f"[{context}] model.use_kernels must be False!")
    _require(not bool(model.training), f"[{context}] model must be in eval() mode!")

    n_recycle_cycles = 0
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        s_inputs = model.input_embedder(feats_dev)
        s_init = model.s_init(s_inputs)
        z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
        rel_pos = model.rel_pos(feats_dev)
        z_init = z_init + rel_pos
        z_init = z_init + model.token_bonds(feats_dev["token_bonds"].float())
        if bool(getattr(model, "bond_type_feature", False)):
            z_init = z_init + model.token_bonds_type(feats_dev["type_bonds"].long())
        z_init_cc = model.contact_conditioning(feats_dev)
        z_init = z_init + z_init_cc

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats_dev["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        for _cyc in range(int(recycling_steps) + 1):
            s = s_init + model.s_recycle(model.s_norm(s))
            z = z_init + model.z_recycle(model.z_norm(z))

            if bool(getattr(model, "use_templates", False)):
                tmod = model.template_module._orig_mod if bool(getattr(model, "is_template_compiled", False)) else model.template_module
                z = z + tmod(z, feats_dev, pair_mask, use_kernels=False)

            mmod = model.msa_module._orig_mod if bool(getattr(model, "is_msa_compiled", False)) else model.msa_module
            z = z + mmod(z, s_inputs, feats_dev, use_kernels=False)

            pmod = model.pairformer_module._orig_mod if bool(getattr(model, "is_pairformer_compiled", False)) else model.pairformer_module
            s, z = pmod(s, z, mask=mask, pair_mask=pair_mask, use_kernels=False)
            n_recycle_cycles += 1

        pdistogram = model.distogram_module(z)
        q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = model.diffusion_conditioning(
            s_trunk=s,
            z_trunk=z,
            relative_position_encoding=rel_pos,
            feats=feats_dev,
        )

    # Verify shared features untouched after trunk
    verify_shared_feats_unchanged(feats_dev, base_shared_shas, context=f"post_trunk:{context}")
    post_trunk_shared_digest = shared_shas_digest(extract_shared_feats_shas(feats_dev))

    for tname, tval in (
        ("s_inputs", s_inputs),
        ("rel_pos", rel_pos),
        ("z_init_cc", z_init_cc),
        ("s", s),
        ("z", z),
        ("pdistogram", pdistogram),
        ("q", q),
        ("c", c),
        ("atom_enc_bias", atom_enc_bias),
        ("atom_dec_bias", atom_dec_bias),
        ("token_trans_bias", token_trans_bias),
    ):
        _require(bool(torch.isfinite(tval).all().item()), f"[{context}] Non-finite trunk tensor `{tname}`")

    _require(pdistogram.ndim == 5 and int(pdistogram.shape[3]) == 1 and int(pdistogram.shape[4]) == 64, f"Unexpected pdistogram shape: {tuple(pdistogram.shape)}")
    to_keys_audit = audit_to_keys_callable(to_keys, a_pad=a_pad, device=device)

    diff_cond = {
        "q": q,
        "c": c,
        "to_keys": to_keys,
        "atom_enc_bias": atom_enc_bias,
        "atom_dec_bias": atom_dec_bias,
        "token_trans_bias": token_trans_bias,
    }
    return {
        "s_inputs": s_inputs,
        "rel_pos": rel_pos,
        "z_init_cc": z_init_cc,
        "s": s,
        "z": z,
        "pdistogram": pdistogram,
        "diffusion_conditioning": diff_cond,
        "to_keys_audit": to_keys_audit,
        "n_recycle_cycles": int(n_recycle_cycles),
        "post_trunk_shared_feats_sha_digest": post_trunk_shared_digest,
        "tensor_shas": {
            "s_inputs": sha256_tensor(s_inputs),
            "rel_pos": sha256_tensor(rel_pos),
            "z_init_cc": sha256_tensor(z_init_cc),
            "s": sha256_tensor(s),
            "z": sha256_tensor(z),
            "pdistogram": sha256_tensor(pdistogram),
            "q": sha256_tensor(q),
            "c": sha256_tensor(c),
            "atom_enc_bias": sha256_tensor(atom_enc_bias),
            "atom_dec_bias": sha256_tensor(atom_dec_bias),
            "token_trans_bias": sha256_tensor(token_trans_bias),
        },
    }


def derive_boltz2_confidence_score_whole_batch(
    complex_plddt: torch.Tensor,
    iptm: torch.Tensor,
    ptm: torch.Tensor,
) -> Tuple[torch.Tensor, bool]:
    """Exact `boltz/model/models/boltz2.py:1085-1094` whole-batch derivation of `confidence_score`."""
    _require(complex_plddt.ndim == 1 and iptm.shape == complex_plddt.shape and ptm.shape == complex_plddt.shape, "Confidence vector shape mismatch")
    iptm_all_zero_fallback = bool(torch.allclose(iptm, torch.zeros_like(iptm)))
    t_term = ptm if iptm_all_zero_fallback else iptm
    score = (4.0 * complex_plddt + t_term) / 5.0
    return score, iptm_all_zero_fallback


def validate_single_sample_confidence_raw_output(
    out_s: Mapping[str, Any],
    *,
    expected_chain_ids: Sequence[int],
    context: str,
) -> Dict[str, Any]:
    """Pre-merge per-sample guard catching `confidencev2.py:478-493` `compute_ptms` exception fallback!

    When `compute_ptms` raises (e.g. missing `frames_idx`), `confidencev2.py:488-493` catches it and
    replaces `ptm/iptm/ligand_iptm/protein_iptm/pair_chains_iptm` with finite `zeros_like(complex_plddt)`,
    changing `pair_chains_iptm` from a nested dict into a Tensor! Intercepting here rejects fallback
    without falsely rejecting legitimate zero values (e.g., `ligand_iptm == 0.0` on ligand-free RNP).
    """
    for k in CONF_RAW_7_KEYS:
        _require(k in out_s, f"[{context}] Missing confidence key `{k}`")
        v = out_s[k]
        _require(torch.is_tensor(v) and tuple(v.shape) == (1,), f"[{context}] Key `{k}` bad shape: {getattr(v, 'shape', type(v))}")
        _require(bool(torch.isfinite(v).all().item()), f"[{context}] Non-finite value in `{k}`")

    _require("pair_chains_iptm" in out_s, f"[{context}] Missing `pair_chains_iptm`")
    pci = out_s["pair_chains_iptm"]
    if not isinstance(pci, dict):
        raise RuntimeError(
            f"[{context}] SILENT_PTM_FALLBACK_DETECTED: `pair_chains_iptm` is {type(pci).__name__} (expected nested dict; likely compute_ptms exception fallback!)"
        )
    exp_set = set(int(c) for c in expected_chain_ids)
    actual_outer = set(int(k) for k in pci.keys())
    _require(actual_outer == exp_set, f"[{context}] Incomplete outer pair_chains_iptm keys: {actual_outer} != {exp_set}")
    pci_summary: Dict[str, Dict[str, float]] = {}
    for c1 in sorted(exp_set):
        inner = pci[c1]
        if not isinstance(inner, dict):
            raise RuntimeError(f"[{context}] Incomplete pair_chains_iptm[{c1}]: expected dict, got {type(inner).__name__}")
        actual_inner = set(int(k) for k in inner.keys())
        _require(actual_inner == exp_set, f"[{context}] Incomplete inner pair_chains_iptm[{c1}] keys: {actual_inner} != {exp_set}")
        pci_summary[str(c1)] = {}
        for c2 in sorted(exp_set):
            v12 = inner[c2]
            _require(torch.is_tensor(v12) and tuple(v12.shape) == (1,), f"[{context}] Bad pair_chains_iptm[{c1}][{c2}] shape")
            _require(bool(torch.isfinite(v12).all().item()), f"[{context}] Non-finite pair_chains_iptm[{c1}][{c2}]")
            pci_summary[str(c1)][str(c2)] = float(v12.item())

    # Check ligand_iptm finite (legitimately 0.0 on protein-RNA complexes!)
    if "ligand_iptm" in out_s:
        lv = out_s["ligand_iptm"]
        _require(torch.is_tensor(lv) and tuple(lv.shape) == (1,) and bool(torch.isfinite(lv).all().item()), f"[{context}] Non-finite ligand_iptm")

    return pci_summary


DIRECT_SWAP_WHITELIST = frozenset({
    ("U", "U", R2_REPEAT_ARM_KEY),
    (R2_REPEAT_ARM_KEY, "U", R2_REPEAT_ARM_KEY),
})


def run_validated_confidence_batch(
    *,
    confidence_module: Any,
    s_inputs: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    pdistogram: torch.Tensor,
    feats_dev: Mapping[str, torch.Tensor],
    x_pred_dev: torch.Tensor,  # [S, A_pad, 3]
    base_shared_shas: Mapping[str, str],
    expected_chain_ids: Sequence[int],
    call_kind: str,  # "base_U_full", "arm_full", "direct_swap"
    x_pred_source: str,
    trunk_source: str,
    feats_source: str,
    registered_trunk_shas: Mapping[str, Mapping[str, str]],
    registered_feats_cc_shas: Mapping[str, Tuple[str, str]],
    registered_coords_shas: Mapping[str, str],
    audit_log: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute sequential `B=1` confidence scoring with complete 5-input + `x_pred` provenance & SHA verification."""
    _require(call_kind in ("base_U_full", "arm_full", "direct_swap"), f"Invalid call_kind: {call_kind}")
    ctx = f"{call_kind}:{x_pred_source}|trunk={trunk_source}|feats={feats_source}"

    # 1. Enforce strict provenance tuple policy
    if call_kind == "base_U_full":
        _require(trunk_source == "U" and feats_source == "U", f"[{ctx}] base_U_full MUST use (trunk='U', feats='U')!")
    elif call_kind == "arm_full":
        _require(trunk_source == feats_source and trunk_source == x_pred_source, f"[{ctx}] arm_full MUST use matching (x_pred, trunk, feats)!")
    elif call_kind == "direct_swap":
        triple = (x_pred_source, trunk_source, feats_source)
        _require(
            triple in DIRECT_SWAP_WHITELIST,
            f"[{ctx}] UNAUTHORIZED_MIXED_CONFIDENCE_TUPLE: {triple} not in whitelist {sorted(DIRECT_SWAP_WHITELIST)}",
        )

    # 2. Verify actual live tensor SHAs of ALL 5 inputs + `x_pred` against registered canonical SHAs
    verify_shared_feats_unchanged(feats_dev, base_shared_shas, context=f"pre_conf:{ctx}")
    pre_conf_shared_digest = shared_shas_digest(extract_shared_feats_shas(feats_dev))
    _require(trunk_source in registered_trunk_shas, f"[{ctx}] Unregistered trunk_source={trunk_source}")
    _require(feats_source in registered_feats_cc_shas, f"[{ctx}] Unregistered feats_source={feats_source}")
    _require(x_pred_source in registered_coords_shas, f"[{ctx}] Unregistered x_pred_source={x_pred_source}")

    actual_shas = {
        "s_inputs": sha256_tensor(s_inputs),
        "s": sha256_tensor(s),
        "z": sha256_tensor(z),
        "pdistogram": sha256_tensor(pdistogram),
        "contact_conditioning": sha256_tensor(feats_dev["contact_conditioning"].long()),
        "contact_threshold": sha256_tensor(feats_dev["contact_threshold"].float()),
        "x_pred": sha256_tensor(x_pred_dev.float()),
    }
    exp_trunk = registered_trunk_shas[trunk_source]
    for tk in ("s_inputs", "s", "z", "pdistogram"):
        _require(actual_shas[tk] == exp_trunk[tk], f"[{ctx}] Live `{tk}` SHA mismatch vs registered `{trunk_source}`!")
    exp_cc_sha, exp_thr_sha = registered_feats_cc_shas[feats_source]
    _require(actual_shas["contact_conditioning"] == exp_cc_sha, f"[{ctx}] Live `contact_conditioning` SHA mismatch vs `{feats_source}`!")
    _require(actual_shas["contact_threshold"] == exp_thr_sha, f"[{ctx}] Live `contact_threshold` SHA mismatch vs `{feats_source}`!")
    _require(actual_shas["x_pred"] == registered_coords_shas[x_pred_source], f"[{ctx}] Live `x_pred` SHA mismatch vs `{x_pred_source}`!")

    # 3. Sequential `B=1` per-sample execution with pre-merge validation
    S = int(x_pred_dev.shape[0])
    per_sample_raw: List[Dict[str, torch.Tensor]] = []
    per_sample_pci: List[Dict[str, Dict[str, float]]] = []

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        pdist_logits = pdistogram[:, :, :, 0].detach()
        for sample_idx in range(S):
            out_s = confidence_module(
                s_inputs=s_inputs.detach(),
                s=s.detach(),
                z=z.detach(),
                x_pred=x_pred_dev[sample_idx : sample_idx + 1].detach(),
                feats=feats_dev,
                pred_distogram_logits=pdist_logits,
                multiplicity=1,
                run_sequentially=False,
                use_kernels=False,
            )
            pci_s = validate_single_sample_confidence_raw_output(
                out_s, expected_chain_ids=expected_chain_ids, context=f"{ctx}[s={sample_idx}]"
            )
            per_sample_raw.append({k: out_s[k].detach().cpu().to(torch.float32) for k in CONF_RAW_7_KEYS})
            per_sample_pci.append(pci_s)

    # Verify shared features unchanged AFTER confidence call
    verify_shared_feats_unchanged(feats_dev, base_shared_shas, context=f"post_conf:{ctx}")
    post_conf_shared_digest = shared_shas_digest(extract_shared_feats_shas(feats_dev))

    # 4. Concatenate validated per-sample scalars and derive exact 8th field (`boltz2.py:1085-1094` whole-batch!)
    merged: Dict[str, torch.Tensor] = {
        k: torch.cat([d[k] for d in per_sample_raw], dim=0) for k in CONF_RAW_7_KEYS
    }
    conf_score, iptm_zero_fallback = derive_boltz2_confidence_score_whole_batch(
        merged["complex_plddt"], merged["iptm"], merged["ptm"]
    )
    merged["confidence_score"] = conf_score

    scalars_json: Dict[str, List[float]] = {}
    for k in CONF_ALL_8_KEYS:
        vec = merged[k]
        _require(tuple(vec.shape) == (S,) and bool(torch.isfinite(vec).all().item()), f"[{ctx}] Non-finite merged `{k}`")
        scalars_json[k] = [float(x) for x in vec.tolist()]

    # Tie-break rule: argmax picks FIRST maximum index
    scores_list = scalars_json["confidence_score"]
    top1_idx = int(max(range(S), key=lambda i: (scores_list[i], -i)))

    entry = {
        "call_kind": call_kind,
        "x_pred_source": x_pred_source,
        "trunk_source": trunk_source,
        "feats_source": feats_source,
        "is_mixed_tuple": bool(trunk_source != feats_source),
        "n_samples": S,
        "n_sequential_b1_calls": S,
        "n_scalars": S * len(CONF_ALL_8_KEYS),
        "iptm_whole_batch_zero_fallback": bool(iptm_zero_fallback),
        "pre_merge_nested_pair_chains_iptm_verified": True,
        "pre_conf_shared_feats_sha_digest": pre_conf_shared_digest,
        "post_conf_shared_feats_sha_digest": post_conf_shared_digest,
        "input_shas": actual_shas,
        "top1_idx_first_max": top1_idx,
        "scalars": scalars_json,
        "pair_chains_iptm_per_sample": per_sample_pci,
    }
    audit_log.append(entry)
    return entry


# ---------------------------------------------------------------------------
# 7. L1 / L2 / L3 Diagnostics, Mirror Aggregation, Gates & Dynamic R3 Audit
# ---------------------------------------------------------------------------


def get_boltz2_distogram_proxy_bins(upper_A: float = D_UPPER_A) -> Dict[str, Any]:
    """63 `linspace(2, 22, 63)` edges + half-bin extrapolated centers -> `center <= 18.0` selects bins `0..50` (51 bins)."""
    edges = torch.linspace(2.0, 22.0, 63, dtype=torch.float64)
    w = float((edges[1] - edges[0]).item())
    centers = torch.cat([edges[:1] - 0.5 * w, 0.5 * (edges[:-1] + edges[1:]), edges[-1:] + 0.5 * w], dim=0)
    _require(int(centers.shape[0]) == 64, "Expected 64 distogram bins")
    mask = centers <= float(upper_A)
    selected_indices = torch.where(mask)[0].tolist()
    _require(selected_indices == list(range(51)), f"Unexpected <=18A proxy bins: {selected_indices[:3]}..{selected_indices[-3:]}")
    return {
        "n_bins": 64,
        "bin_width_A": w,
        "centers_f64": centers,
        "mask": mask,
        "selected_bin_indices": selected_indices,
        "n_selected_bins": len(selected_indices),
        "last_selected_center_A": float(centers[selected_indices[-1]].item()),
        "first_excluded_center_A": float(centers[selected_indices[-1] + 1].item()),
        "proxy_note": "Fixed discrete proxy bins 0..50 (centers 17.96774 A and 18.29032 A straddle 18.0 A); NOT exact continuous P(d <= 18.0 A) CDF.",
    }


def compute_l1_distogram_readout(
    *,
    pdistogram: torch.Tensor,  # [1, T, T, 1, 64]
    topo: Mapping[str, Any],
    copyA_C_pairs: Sequence[Tuple[int, int]],
    copyB_C_pairs: Sequence[Tuple[int, int]],
    copyA_W_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    copyB_W_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    proxy_bins: Mapping[str, Any],
) -> Dict[str, Any]:
    """Slice `pdistogram[0, :, :, 0, :]`, FP64 softmax on last axis, sum bins `0..50`, report explicit sets & denoms."""
    _require(pdistogram.ndim == 5 and int(pdistogram.shape[3]) == 1 and int(pdistogram.shape[4]) == 64, "Bad pdistogram shape")
    N_valid = int(topo["n_valid_tokens"])
    logits = pdistogram[0, :N_valid, :N_valid, 0, :].detach().cpu().to(torch.float64)
    probs = torch.softmax(logits, dim=-1)
    mask = proxy_bins["mask"]
    p_le18 = probs[..., mask].sum(dim=-1)  # [N_valid, N_valid]

    asym = topo["asym_tok_np"]
    prot_toks = [i for i in range(N_valid) if int(asym[i]) in (0, 1)]
    rna_toks = [i for i in range(N_valid) if int(asym[i]) == 2]
    all_cross_set = {(p, r) for p in prot_toks for r in rna_toks}

    def _mean_pairs(pairs_set: Iterable[Tuple[int, int]]) -> Dict[str, Any]:
        plist = sorted(pairs_set)
        if not plist:
            return {"count": 0, "mean_p_proxy": None, "defined": False}
        vals = [float(p_le18[i, j].item()) for i, j in plist]
        return {"count": len(vals), "mean_p_proxy": float(np.mean(vals)), "defined": True}

    set_ca = {(i, j) for i, j in copyA_C_pairs}
    set_cb = {(i, j) for i, j in copyB_C_pairs}
    other_c = all_cross_set - set_ca - set_cb

    out: Dict[str, Any] = {
        "copyA_C_pairs": _mean_pairs(set_ca),
        "copyB_C_pairs": _mean_pairs(set_cb),
        "other_cross_chain_excl_C": _mean_pairs(other_c),
    }
    if copyA_W_pairs is not None and copyB_W_pairs is not None:
        set_wa = {(i, j) for i, j in copyA_W_pairs}
        set_wb = {(i, j) for i, j in copyB_W_pairs}
        other_cw = all_cross_set - set_ca - set_cb - set_wa - set_wb
        out["copyA_W_pairs"] = _mean_pairs(set_wa)
        out["copyB_W_pairs"] = _mean_pairs(set_wb)
        out["other_cross_chain_excl_CW"] = _mean_pairs(other_cw)
    return out


def compute_tensor_diff_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    af = a.detach().cpu().to(torch.float64)
    bf = b.detach().cpu().to(torch.float64)
    diff = af - bf
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    num = float(torch.linalg.vector_norm(diff).item())
    den = float(torch.linalg.vector_norm(bf).item())
    rel_l2, rel_def = safe_rel_ratio(num, den, min_denom=1e-12)
    return {
        "max_abs_diff": max_abs,
        "l2_diff": num,
        "ref_l2": den,
        "rel_l2_diff": rel_l2,
        "rel_l2_defined": rel_def,
    }


def compute_l2_coupling_vs_ref(
    arm_trunk: Mapping[str, Any],
    ref_trunk: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare all trunk & diffusion_conditioning tensors (5 tensors + 1 callable `to_keys`) vs reference."""
    keys_top = ("z_init_cc", "rel_pos", "s", "z", "pdistogram")
    keys_dc = ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")
    out: Dict[str, Any] = {}
    for k in keys_top:
        out[k] = compute_tensor_diff_stats(arm_trunk[k], ref_trunk[k])
    for k in keys_dc:
        out[f"dc_{k}"] = compute_tensor_diff_stats(
            arm_trunk["diffusion_conditioning"][k],
            ref_trunk["diffusion_conditioning"][k],
        )
    tk_a = arm_trunk["to_keys_audit"]
    tk_r = ref_trunk["to_keys_audit"]
    to_keys_match = (
        tk_a["func_is_single_to_keys"]
        and tk_a["W"] == tk_r["W"]
        and tk_a["H"] == tk_r["H"]
        and tk_a["indexing_matrix_sha256"] == tk_r["indexing_matrix_sha256"]
        and tk_a["probe_output_sha256"] == tk_r["probe_output_sha256"]
    )
    out["to_keys_exact_match"] = bool(to_keys_match)
    return out


def proper_kabsch_rmsd_np(p_xyz: np.ndarray, q_xyz: np.ndarray) -> float:
    """Proper SO(3) Kabsch RMSD (`det(R) = +1`) in FP64."""
    p = np.asarray(p_xyz, dtype=np.float64)
    q = np.asarray(q_xyz, dtype=np.float64)
    _require(p.shape == q.shape and p.ndim == 2 and p.shape[1] == 3 and p.shape[0] >= 3, f"Bad Kabsch shapes: {p.shape} vs {q.shape}")
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    H = pc.T @ qc
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ D @ U.T
    _require(abs(float(np.linalg.det(R)) - 1.0) < 1e-6, "Kabsch rotation not proper SO(3)")
    p_rot = pc @ R.T
    return float(np.sqrt(np.mean(np.sum((p_rot - qc) ** 2, axis=-1))))


def protein_rna_close_pair_set(
    xyz_valid_np: np.ndarray,
    is_p_np: np.ndarray,
    is_r_np: np.ndarray,
    cutoff: float = CLOSE_CONTACT_CUTOFF_A,
) -> set:
    """Return unordered valid-atom pairs `(min(a,b), max(a,b))` between protein & RNA with STRICT `d < cutoff`."""
    p_idx = np.where(is_p_np)[0]
    r_idx = np.where(is_r_np)[0]
    if len(p_idx) == 0 or len(r_idx) == 0:
        return set()
    tp = cKDTree(xyz_valid_np[p_idx])
    tr = cKDTree(xyz_valid_np[r_idx])
    nbrs = tp.query_ball_tree(tr, r=float(cutoff))
    out = set()
    for kp, r_list in enumerate(nbrs):
        if not r_list:
            continue
        pa = int(p_idx[kp])
        px = xyz_valid_np[pa]
        for mr in r_list:
            ra = int(r_idx[mr])
            d = float(np.linalg.norm(px - xyz_valid_np[ra]))
            if d < float(cutoff):
                out.add((min(pa, ra), max(pa, ra)))
    return out


def build_packet_restraint_evaluators(
    restraints: Sequence[Mapping[str, Any]],
    topo: Mapping[str, Any],
    *,
    denom_k: float = DENOM_K,
    huber_delta_A: float = HUBER_DELTA_A,
) -> Dict[str, Any]:
    """Build primary `(CA, C1')`, secondary `token_to_rep_atom`, single-copy, and heavy-atom evaluators."""
    toks_by_ent_res = topo["toks_by_ent_res"]
    tok_by_asym_res = topo["tok_by_asym_res"]
    tok_ca_c1 = topo["tok_ca_c1_atom"]
    tok_rep = topo["tok_rep_atom"]
    tok_heavy = topo["tok_heavy_atoms"]

    ca_c1_restraints: List[CopySymmetricRestraint] = []
    rep_restraints: List[CopySymmetricRestraint] = []
    copyA_restraints: List[CopySymmetricRestraint] = []
    copyB_restraints: List[CopySymmetricRestraint] = []
    heavy_specs: List[Dict[str, Any]] = []

    for idx, r in enumerate(restraints):
        ea, ra_1b = int(r["entity_a"]), int(r["res_a"])
        eb, rb_1b = int(r["entity_b"]), int(r["res_b"])
        upper_A = float(r["upper_A"])
        weight = float(r["weight"])
        toks_a = sorted(toks_by_ent_res[(ea, ra_1b - 1)])
        toks_b = sorted(toks_by_ent_res[(eb, rb_1b - 1)])
        _require(len(toks_a) == 2 and len(toks_b) == 1, f"Expected 2 prot copies & 1 RNA copy, got ({len(toks_a)}, {len(toks_b)})")

        ca_a = tuple(tok_ca_c1[t] for t in toks_a)
        c1_b = tuple(tok_ca_c1[t] for t in toks_b)
        rep_a = tuple(tok_rep[t] for t in toks_a)
        rep_b = tuple(tok_rep[t] for t in toks_b)

        ta_A = tok_by_asym_res[(0, ra_1b - 1)]
        ta_B = tok_by_asym_res[(1, ra_1b - 1)]
        tb_R = tok_by_asym_res[(2, rb_1b - 1)]

        ca_c1_restraints.append(CopySymmetricRestraint(atoms_a=ca_a, atoms_b=c1_b, upper_A=upper_A, weight=weight, label=f"r{idx}"))
        rep_restraints.append(CopySymmetricRestraint(atoms_a=rep_a, atoms_b=rep_b, upper_A=upper_A, weight=weight, label=f"r{idx}"))
        copyA_restraints.append(CopySymmetricRestraint(atoms_a=(tok_ca_c1[ta_A],), atoms_b=(tok_ca_c1[tb_R],), upper_A=upper_A, weight=weight, label=f"r{idx}_A"))
        copyB_restraints.append(CopySymmetricRestraint(atoms_a=(tok_ca_c1[ta_B],), atoms_b=(tok_ca_c1[tb_R],), upper_A=upper_A, weight=weight, label=f"r{idx}_B"))

        heavy_specs.append({
            "heavy_a_copies": [np.array(tok_heavy[t], dtype=np.int64) for t in toks_a],
            "heavy_b_copies": [np.array(tok_heavy[t], dtype=np.int64) for t in toks_b],
            "upper_A": upper_A,
            "weight": weight,
        })

    return {
        "pot_ca_c1": CopySymmetricDistancePotential(ca_c1_restraints, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_rep": CopySymmetricDistancePotential(rep_restraints, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_copyA": CopySymmetricDistancePotential(copyA_restraints, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "pot_copyB": CopySymmetricDistancePotential(copyB_restraints, kind="huber", huber_delta_A=huber_delta_A, denom_k=denom_k),
        "heavy_specs": heavy_specs,
        "denom_k": float(denom_k),
        "huber_delta_A": float(huber_delta_A),
    }


def eval_heavy_atom_min_dist_huber(
    xyz_valid_np: np.ndarray,  # [N_valid_atoms, 3]
    heavy_specs: Sequence[Mapping[str, Any]],
    *,
    denom_k: float = DENOM_K,
    huber_delta_A: float = HUBER_DELTA_A,
) -> Dict[str, Any]:
    """Parallel descriptive proxy: min heavy-atom residue-residue copy-symmetric Huber loss & sat count.

    Note: Boltz-2's local training featurizer (`featurizerv2.py:920-955`) uses `np.min(cdist(present)) < cutoff`
    (strict `<`); this proxy uses `<= upper_A` and Huber excess as a parallel descriptive readout only.
    """
    total = 0.0
    sat = 0
    min_ds: List[float] = []
    for sp in heavy_specs:
        best_d = float("inf")
        for ia in sp["heavy_a_copies"]:
            xa = xyz_valid_np[ia]
            for ib in sp["heavy_b_copies"]:
                xb = xyz_valid_np[ib]
                dmat = np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=-1)
                d_ab = float(dmat.min())
                if d_ab < best_d:
                    best_d = d_ab
        min_ds.append(best_d)
        upper = float(sp["upper_A"])
        if best_d <= upper:
            sat += 1
        excess = max(0.0, best_d - upper)
        if excess <= huber_delta_A:
            loss_i = 0.5 * excess * excess
        else:
            loss_i = huber_delta_A * (excess - 0.5 * huber_delta_A)
        total += float(sp["weight"]) * loss_i
    return {
        "loss": float(total / float(denom_k)),
        "sat_count": int(sat),
        "min_dists_A": min_ds,
    }


def eval_potential_per_sample(
    pot: CopySymmetricDistancePotential,
    coords_valid: torch.Tensor,  # [S, N_valid_atoms, 3]
) -> Dict[str, Any]:
    """Evaluate frozen `CopySymmetricDistancePotential` returning per-sample loss & sat counts."""
    with torch.no_grad():
        ev = pot.evaluate(coords_valid.float())
    losses = [float(x) for x in ev["loss_per_sample"].detach().cpu().tolist()]
    n_act = [int(x) for x in ev["n_active"].detach().cpu().tolist()]
    k_tot = int(pot.num_restraints)
    sats = [int(k_tot - a) for a in n_act]
    return {"losses": losses, "sat_counts": sats}


def precompute_base_u_geometry(
    x_U_cpu: torch.Tensor,  # [S, A_pad, 3]
    topo: Mapping[str, Any],
) -> Dict[str, Any]:
    """Precompute valid-atom coordinates and `< 1.5 A` close-contact pair sets for each sample `s` of `U`."""
    N_valid = int(topo["n_valid_atoms"])
    S = int(x_U_cpu.shape[0])
    x_valid = x_U_cpu[:, :N_valid, :].detach().cpu().to(torch.float32)
    sn_sets: List[set] = []
    pr_sets: List[set] = []
    for s in range(S):
        xyz_s = x_valid[s].numpy()
        sn_sets.append(
            same_type_nonlocal_pair_set(
                xyz_s,
                topo["atom_is_p_np"],
                topo["atom_is_r_np"],
                topo["atom_asym_np"],
                topo["atom_res_np"],
                atom_names=topo["atom_names"],
                cutoff=CLOSE_CONTACT_CUTOFF_A,
            )
        )
        pr_sets.append(
            protein_rna_close_pair_set(
                xyz_s, topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A
            )
        )
    return {
        "x_U_valid": x_valid,
        "sn_sets_U": sn_sets,
        "pr_sets_U": pr_sets,
    }


def compute_geometry_vs_u_and_b(
    *,
    x_arm_cpu: torch.Tensor,  # [S, A_pad, 3]
    base_u_geom: Mapping[str, Any],
    x_B_cpu: torch.Tensor,    # [S, A_pad, 3]
    topo: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Compute per-sample per-chain Kabsch RMSD vs `U`, global Kabsch vs `U`/`B`, and `< 1.5 A` added clashes (valid atoms ONLY)."""
    N_valid = int(topo["n_valid_atoms"])
    S = int(x_arm_cpu.shape[0])
    x_arm_valid = x_arm_cpu[:, :N_valid, :].detach().cpu().to(torch.float32).numpy()
    x_u_valid = base_u_geom["x_U_valid"].numpy()
    x_b_valid = x_B_cpu[:, :N_valid, :].detach().cpu().to(torch.float32).numpy()

    chain_bb = topo["chain_bb_atoms_np"]
    out: List[Dict[str, Any]] = []
    for s in range(S):
        xyz_a = x_arm_valid[s]
        xyz_u = x_u_valid[s]
        xyz_b = x_b_valid[s]

        per_chain_rmsd: Dict[str, float] = {}
        for cid in (0, 1, 2):
            idx = chain_bb[cid]
            per_chain_rmsd[str(cid)] = proper_kabsch_rmsd_np(xyz_a[idx], xyz_u[idx])
        mean_chain_rmsd = float(np.mean([per_chain_rmsd["0"], per_chain_rmsd["1"], per_chain_rmsd["2"]]))
        global_rmsd_u = proper_kabsch_rmsd_np(xyz_a, xyz_u)
        global_rmsd_b = proper_kabsch_rmsd_np(xyz_a, xyz_b)

        sn_a = same_type_nonlocal_pair_set(
            xyz_a,
            topo["atom_is_p_np"],
            topo["atom_is_r_np"],
            topo["atom_asym_np"],
            topo["atom_res_np"],
            atom_names=topo["atom_names"],
            cutoff=CLOSE_CONTACT_CUTOFF_A,
        )
        pr_a = protein_rna_close_pair_set(
            xyz_a, topo["atom_is_p_np"], topo["atom_is_r_np"], cutoff=CLOSE_CONTACT_CUTOFF_A
        )
        added_sn = len(sn_a - base_u_geom["sn_sets_U"][s])
        added_pr = len(pr_a - base_u_geom["pr_sets_U"][s])

        out.append({
            "sample_idx": int(s),
            "per_chain_bb_rmsd_vs_U": per_chain_rmsd,
            "mean_chain_bb_rmsd_vs_U": mean_chain_rmsd,
            "global_valid_atom_rmsd_vs_U": global_rmsd_u,
            "global_valid_atom_rmsd_vs_B": global_rmsd_b,
            "sn_lt15_total": len(sn_a),
            "sn_lt15_added_vs_U": int(added_sn),
            "pr_lt15_total": len(pr_a),
            "pr_lt15_added_vs_U": int(added_pr),
        })
    return out


def compute_arm_l3_packet_records(
    *,
    x_arm_cpu: torch.Tensor,  # [S, A_pad, 3]
    eval_C: Mapping[str, Any],
    eval_W: Optional[Mapping[str, Any]],
    geom_per_sample: Sequence[Mapping[str, Any]],
    n_valid_atoms: int,
) -> List[Dict[str, Any]]:
    """Build per-sample L3 records scored on original `C(p)` (plus optional `W(p)` self-obedience)."""
    x_valid = x_arm_cpu[:, :n_valid_atoms, :].detach().cpu().to(torch.float32)
    x_valid_np = x_valid.numpy()
    S = int(x_valid.shape[0])

    ca_c1 = eval_potential_per_sample(eval_C["pot_ca_c1"], x_valid)
    rep = eval_potential_per_sample(eval_C["pot_rep"], x_valid)
    copyA = eval_potential_per_sample(eval_C["pot_copyA"], x_valid)
    copyB = eval_potential_per_sample(eval_C["pot_copyB"], x_valid)
    w_self = eval_potential_per_sample(eval_W["pot_ca_c1"], x_valid) if eval_W is not None else None

    rows: List[Dict[str, Any]] = []
    for s in range(S):
        heavy = eval_heavy_atom_min_dist_huber(
            x_valid_np[s], eval_C["heavy_specs"], denom_k=eval_C["denom_k"], huber_delta_A=eval_C["huber_delta_A"]
        )
        row: Dict[str, Any] = {
            "sample_idx": int(s),
            "loss_ca_c1_C": float(ca_c1["losses"][s]),
            "sat_ca_c1_C": int(ca_c1["sat_counts"][s]),
            "loss_rep_C": float(rep["losses"][s]),
            "sat_rep_C": int(rep["sat_counts"][s]),
            "loss_heavy_min_C": float(heavy["loss"]),
            "sat_heavy_min_C": int(heavy["sat_count"]),
            "loss_copyA_only_C": float(copyA["losses"][s]),
            "loss_copyB_only_C": float(copyB["losses"][s]),
            "geom": dict(geom_per_sample[s]),
        }
        if w_self is not None:
            row["loss_ca_c1_W_self"] = float(w_self["losses"][s])
            row["sat_ca_c1_W_self"] = int(w_self["sat_counts"][s])
        rows.append(row)
    return rows


def aggregate_stage1_metrics_and_gates(
    *,
    packet_ids: Sequence[str],
    l3_slots: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    # l3_slots[arm_role][pid] -> list of S=5 sample dicts; arm_role in ("U", "B", "C_A", "C_B", "W_A", "W_B")
    fixed_top1_idx_U: int,
    n_samples: int = DIFFUSION_SAMPLES,
) -> Dict[str, Any]:
    """Exact pre-locked mirror aggregation, strict inequalities, leave-one-sample-out, and functional stop gates."""
    pids = list(packet_ids)
    _require(len(pids) == 4 and len(set(pids)) == 4, f"Expected 4 distinct packets, got {pids}")
    expected_roles = ("U", "B", "C_A", "C_B", "W_A", "W_B")
    _require(set(l3_slots.keys()) == set(expected_roles), f"l3_slots roles mismatch: {sorted(l3_slots.keys())}")
    expected_s_list = list(range(int(n_samples)))
    for role in expected_roles:
        _require(set(l3_slots[role].keys()) == set(pids), f"l3_slots[{role}] packet keys mismatch: {sorted(l3_slots[role].keys())}")
        for pid in pids:
            rows = l3_slots[role][pid]
            _require(len(rows) == n_samples, f"Expected {n_samples} samples for {role}/{pid}")
            slot_sids = [int(r["sample_idx"]) for r in rows]
            geom_sids = [int(r["geom"]["sample_idx"]) for r in rows]
            _require(slot_sids == expected_s_list, f"Non-sequential/duplicate sample_idx in {role}/{pid}: {slot_sids}")
            _require(geom_sids == expected_s_list, f"Non-sequential/duplicate geom.sample_idx in {role}/{pid}: {geom_sids}")

    # 1. Per-slot mirror means -> per-packet mean5 -> equal-weight 4-packet mean20
    per_packet: Dict[str, Any] = {}
    slot_U: Dict[Tuple[str, int], float] = {}
    slot_B: Dict[Tuple[str, int], float] = {}
    slot_C: Dict[Tuple[str, int], float] = {}
    slot_W: Dict[Tuple[str, int], float] = {}
    slot_CA: Dict[Tuple[str, int], float] = {}
    slot_CB: Dict[Tuple[str, int], float] = {}
    slot_WA: Dict[Tuple[str, int], float] = {}
    slot_WB: Dict[Tuple[str, int], float] = {}

    wins_C_vs_B = 0
    wins_C_vs_W = 0
    wins_C_vs_U = 0

    for pid in pids:
        u_l = [float(l3_slots["U"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]
        b_l = [float(l3_slots["B"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]
        ca_l = [float(l3_slots["C_A"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]
        cb_l = [float(l3_slots["C_B"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]
        wa_l = [float(l3_slots["W_A"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]
        wb_l = [float(l3_slots["W_B"][pid][s]["loss_ca_c1_C"]) for s in range(n_samples)]

        c_m = [0.5 * (ca_l[s] + cb_l[s]) for s in range(n_samples)]
        w_m = [0.5 * (wa_l[s] + wb_l[s]) for s in range(n_samples)]

        for s in range(n_samples):
            slot_U[(pid, s)] = u_l[s]
            slot_B[(pid, s)] = b_l[s]
            slot_C[(pid, s)] = c_m[s]
            slot_W[(pid, s)] = w_m[s]
            slot_CA[(pid, s)] = ca_l[s]
            slot_CB[(pid, s)] = cb_l[s]
            slot_WA[(pid, s)] = wa_l[s]
            slot_WB[(pid, s)] = wb_l[s]

        m5_u = float(np.mean(u_l))
        m5_b = float(np.mean(b_l))
        m5_ca = float(np.mean(ca_l))
        m5_cb = float(np.mean(cb_l))
        m5_c = float(np.mean(c_m))
        m5_wa = float(np.mean(wa_l))
        m5_wb = float(np.mean(wb_l))
        m5_w = float(np.mean(w_m))

        # Strict `<` only: ties NEVER count as wins!
        strict_win_cb = bool(m5_c < m5_b)
        strict_win_cw = bool(m5_c < m5_w)
        strict_win_cu = bool(m5_c < m5_u)
        if strict_win_cb:
            wins_C_vs_B += 1
        if strict_win_cw:
            wins_C_vs_W += 1
        if strict_win_cu:
            wins_C_vs_U += 1

        rel_cb, rel_cb_def = safe_rel_ratio(m5_b - m5_c, m5_b, min_denom=GATE_MIN_B_LOSS)
        rel_cu, rel_cu_def = safe_rel_ratio(m5_u - m5_c, m5_u, min_denom=GATE_MIN_B_LOSS)

        per_packet[pid] = {
            "mean5_U": m5_u,
            "mean5_B": m5_b,
            "mean5_B_minus_U": float(m5_b - m5_u),
            "mean5_C_A": m5_ca,
            "mean5_C_B": m5_cb,
            "abs_diff_C_A_vs_C_B": float(abs(m5_ca - m5_cb)),
            "mean5_C_mirror_mean": m5_c,
            "mean5_W_A": m5_wa,
            "mean5_W_B": m5_wb,
            "abs_diff_W_A_vs_W_B": float(abs(m5_wa - m5_wb)),
            "mean5_W_mirror_mean": m5_w,
            "rel_drop_C_vs_B": rel_cb,
            "rel_drop_C_vs_B_defined": rel_cb_def,
            "rel_drop_C_vs_U": rel_cu,
            "rel_drop_C_vs_U_defined": rel_cu_def,
            "strict_win_C_lt_B": strict_win_cb,
            "strict_win_C_lt_W": strict_win_cw,
            "strict_win_C_lt_U": strict_win_cu,
            "fixed_top1_U_idx": int(fixed_top1_idx_U),
            "fixed_top1_U_loss": float(u_l[fixed_top1_idx_U]),
            "fixed_top1_B_loss": float(b_l[fixed_top1_idx_U]),
            "fixed_top1_C_mirror_mean": float(c_m[fixed_top1_idx_U]),
            "fixed_top1_W_mirror_mean": float(w_m[fixed_top1_idx_U]),
        }

    mean20_U = float(np.mean([per_packet[pid]["mean5_U"] for pid in pids]))
    mean20_B = float(np.mean([per_packet[pid]["mean5_B"] for pid in pids]))
    mean20_CA = float(np.mean([per_packet[pid]["mean5_C_A"] for pid in pids]))
    mean20_CB = float(np.mean([per_packet[pid]["mean5_C_B"] for pid in pids]))
    mean20_C = float(np.mean([per_packet[pid]["mean5_C_mirror_mean"] for pid in pids]))
    mean20_WA = float(np.mean([per_packet[pid]["mean5_W_A"] for pid in pids]))
    mean20_WB = float(np.mean([per_packet[pid]["mean5_W_B"] for pid in pids]))
    mean20_W = float(np.mean([per_packet[pid]["mean5_W_mirror_mean"] for pid in pids]))

    b_baseline_ok = bool(mean20_B > GATE_MIN_B_LOSS)
    if b_baseline_ok:
        rel_drop_C_vs_B, rel_drop_C_vs_B_def = safe_rel_ratio(mean20_B - mean20_C, mean20_B, min_denom=GATE_MIN_B_LOSS)
    else:
        rel_drop_C_vs_B, rel_drop_C_vs_B_def = None, False
    rel_drop_C_vs_U, rel_drop_C_vs_U_def = safe_rel_ratio(mean20_U - mean20_C, mean20_U, min_denom=GATE_MIN_B_LOSS)

    # 2. Secondary descriptive endpoints (rep_atom & heavy-atom min dist)
    def _mean20_field(role: str, field: str) -> float:
        return float(np.mean([float(l3_slots[role][pid][s][field]) for pid in pids for s in range(n_samples)]))

    secondary_endpoints = {
        "rep_atom_mean20_U": _mean20_field("U", "loss_rep_C"),
        "rep_atom_mean20_B": _mean20_field("B", "loss_rep_C"),
        "rep_atom_mean20_C_mirror_mean": 0.5 * (_mean20_field("C_A", "loss_rep_C") + _mean20_field("C_B", "loss_rep_C")),
        "rep_atom_mean20_W_mirror_mean": 0.5 * (_mean20_field("W_A", "loss_rep_C") + _mean20_field("W_B", "loss_rep_C")),
        "heavy_min_mean20_U": _mean20_field("U", "loss_heavy_min_C"),
        "heavy_min_mean20_B": _mean20_field("B", "loss_heavy_min_C"),
        "heavy_min_mean20_C_mirror_mean": 0.5 * (_mean20_field("C_A", "loss_heavy_min_C") + _mean20_field("C_B", "loss_heavy_min_C")),
        "heavy_min_mean20_W_mirror_mean": 0.5 * (_mean20_field("W_A", "loss_heavy_min_C") + _mean20_field("W_B", "loss_heavy_min_C")),
        "sat_ca_c1_mean20_U": _mean20_field("U", "sat_ca_c1_C"),
        "sat_ca_c1_mean20_B": _mean20_field("B", "sat_ca_c1_C"),
        "sat_ca_c1_mean20_C_mirror_mean": 0.5 * (_mean20_field("C_A", "sat_ca_c1_C") + _mean20_field("C_B", "sat_ca_c1_C")),
        "sat_ca_c1_mean20_W_mirror_mean": 0.5 * (_mean20_field("W_A", "sat_ca_c1_C") + _mean20_field("W_B", "sat_ca_c1_C")),
    }

    # 3. Synchronized leave-one-sample-out sensitivity (drops same noise index `s_drop` across ALL packets & mirrors!)
    loso: List[Dict[str, Any]] = []
    for s_drop in range(n_samples):
        keep = [s for s in range(n_samples) if s != s_drop]
        m16_b = float(np.mean([slot_B[(pid, s)] for pid in pids for s in keep]))
        m16_c = float(np.mean([slot_C[(pid, s)] for pid in pids for s in keep]))
        m16_w = float(np.mean([slot_W[(pid, s)] for pid in pids for s in keep]))
        r_cb, r_cb_def = safe_rel_ratio(m16_b - m16_c, m16_b, min_denom=GATE_MIN_B_LOSS)
        w_cb = sum(
            1 for pid in pids
            if float(np.mean([slot_C[(pid, s)] for s in keep])) < float(np.mean([slot_B[(pid, s)] for s in keep]))
        )
        w_cw = sum(
            1 for pid in pids
            if float(np.mean([slot_C[(pid, s)] for s in keep])) < float(np.mean([slot_W[(pid, s)] for s in keep]))
        )
        loso.append({
            "dropped_sample_idx": int(s_drop),
            "mean16_B": m16_b,
            "mean16_C": m16_c,
            "mean16_W": m16_w,
            "rel_drop_C_vs_B": r_cb,
            "rel_drop_C_vs_B_defined": r_cb_def,
            "wins_C_lt_B_of_4": int(w_cb),
            "wins_C_lt_W_of_4": int(w_cw),
            "pooled_C_lt_W": bool(m16_c < m16_w),
        })

    # 4. Individual-mirror fold preservation & close-contact safety (NEVER masked by averaging C_A and C_B!)
    def _mirror_geom_summary(role: str) -> Dict[str, Any]:
        slot_mean_chain_rmsds: List[float] = []
        per_chain_all: Dict[str, List[float]] = {"0": [], "1": [], "2": []}
        added_sn_list: List[int] = []
        added_pr_list: List[int] = []
        global_u_list: List[float] = []
        global_b_list: List[float] = []
        for pid in pids:
            for s in range(n_samples):
                g = l3_slots[role][pid][s]["geom"]
                c0 = float(g["per_chain_bb_rmsd_vs_U"]["0"])
                c1 = float(g["per_chain_bb_rmsd_vs_U"]["1"])
                c2 = float(g["per_chain_bb_rmsd_vs_U"]["2"])
                per_chain_all["0"].append(c0)
                per_chain_all["1"].append(c1)
                per_chain_all["2"].append(c2)
                slot_mean_chain_rmsds.append(float((c0 + c1 + c2) / 3.0))
                added_sn_list.append(int(g["sn_lt15_added_vs_U"]))
                added_pr_list.append(int(g["pr_lt15_added_vs_U"]))
                global_u_list.append(float(g["global_valid_atom_rmsd_vs_U"]))
                global_b_list.append(float(g["global_valid_atom_rmsd_vs_B"]))

        per_chain_mean20 = {cid: float(np.mean(vals)) for cid, vals in per_chain_all.items()}
        rmsd_mean20 = float(np.mean(slot_mean_chain_rmsds))
        worst_chain_rmsd_mean20 = float(max(per_chain_mean20.values()))
        added_sn_mean20 = float(np.mean(added_sn_list))
        added_sn_pos_count = int(sum(1 for x in added_sn_list if x > 0))
        pr_lt15_added_mean20 = float(np.mean(added_pr_list))

        return {
            "rmsd_mean20": rmsd_mean20,
            "per_chain_rmsd_mean20": per_chain_mean20,
            "worst_chain_rmsd_mean20": worst_chain_rmsd_mean20,
            "added_sn_mean20": added_sn_mean20,
            "added_sn_pos_count": added_sn_pos_count,
            "pr_lt15_added_mean20": pr_lt15_added_mean20,
            "global_rmsd_vs_U_mean20": float(np.mean(global_u_list)),
            "global_rmsd_vs_B_mean20": float(np.mean(global_b_list)),
            "fold_pass": bool(rmsd_mean20 <= GATE_MAX_RMSD_MEAN20 and worst_chain_rmsd_mean20 <= GATE_MAX_WORST_CHAIN_RMSD_MEAN20),
            "clash_pass": bool(
                added_sn_mean20 <= GATE_MAX_ADDED_SN_MEAN20
                and added_sn_pos_count <= GATE_MAX_ADDED_SN_POS_COUNT
                and pr_lt15_added_mean20 <= GATE_MAX_PR_LT15_ADDED_MEAN20
            ),
        }

    geom_by_role = {r: _mirror_geom_summary(r) for r in ("B", "C_A", "C_B", "W_A", "W_B")}

    # 5. Functional Stop Gates (Pre-Lock v2 §5.3)
    gate_coupling_C_vs_B = bool(
        b_baseline_ok
        and rel_drop_C_vs_B_def
        and (rel_drop_C_vs_B is not None and rel_drop_C_vs_B >= GATE_MIN_REL_DROP)
        and (wins_C_vs_B >= GATE_MIN_PKT_WINS)
    )
    gate_specificity_C_vs_W = bool(
        (wins_C_vs_W >= GATE_MIN_PKT_WINS) and (mean20_C < mean20_W)
    )
    gate_fold_both_mirrors = bool(geom_by_role["C_A"]["fold_pass"] and geom_by_role["C_B"]["fold_pass"])
    gate_clash_both_mirrors = bool(geom_by_role["C_A"]["clash_pass"] and geom_by_role["C_B"]["clash_pass"])
    functional_all_pass = bool(
        gate_coupling_C_vs_B
        and gate_specificity_C_vs_W
        and gate_fold_both_mirrors
        and gate_clash_both_mirrors
    )

    return {
        "pooled": {
            "mean20_U": mean20_U,
            "mean20_B": mean20_B,
            "mean20_B_minus_U": float(mean20_B - mean20_U),
            "mean20_C_A": mean20_CA,
            "mean20_C_B": mean20_CB,
            "abs_diff_mean20_C_A_vs_C_B": float(abs(mean20_CA - mean20_CB)),
            "mean20_C_mirror_mean": mean20_C,
            "mean20_W_A": mean20_WA,
            "mean20_W_B": mean20_WB,
            "abs_diff_mean20_W_A_vs_W_B": float(abs(mean20_WA - mean20_WB)),
            "mean20_W_mirror_mean": mean20_W,
            "b_baseline_gt_1e6": b_baseline_ok,
            "rel_drop_C_vs_B": rel_drop_C_vs_B,
            "rel_drop_C_vs_B_defined": rel_drop_C_vs_B_def,
            "rel_drop_C_vs_U": rel_drop_C_vs_U,
            "rel_drop_C_vs_U_defined": rel_drop_C_vs_U_def,
            "wins_C_lt_B_of_4": int(wins_C_vs_B),
            "wins_C_lt_W_of_4": int(wins_C_vs_W),
            "wins_C_lt_U_of_4": int(wins_C_vs_U),
            "pooled_C_lt_W": bool(mean20_C < mean20_W),
        },
        "per_packet": per_packet,
        "secondary_endpoints": secondary_endpoints,
        "leave_one_sample_out": loso,
        "geom_by_role": geom_by_role,
        "functional_gates": {
            "gate_coupling_C_vs_B": gate_coupling_C_vs_B,
            "gate_specificity_C_vs_W": gate_specificity_C_vs_W,
            "gate_fold_both_mirrors": gate_fold_both_mirrors,
            "gate_clash_both_mirrors": gate_clash_both_mirrors,
            "functional_all_pass": functional_all_pass,
        },
    }


def compute_dual_conf_max_abs_diff(conf_a: Mapping[str, Any], conf_b: Mapping[str, Any]) -> Dict[str, Any]:
    """Max abs diff across ALL samples for every one of the 8 scalar confidence fields."""
    per_field: Dict[str, float] = {}
    worst = 0.0
    for k in CONF_ALL_8_KEYS:
        va = np.asarray(conf_a["scalars"][k], dtype=np.float64)
        vb = np.asarray(conf_b["scalars"][k], dtype=np.float64)
        _require(va.shape == vb.shape and np.isfinite(va).all() and np.isfinite(vb).all(), f"Bad conf diff arrays on {k}")
        d = float(np.max(np.abs(va - vb)))
        per_field[k] = d
        if d > worst:
            worst = d
    return {"max_abs_diff_all_8": worst, "per_field_max_abs_diff": per_field}


def _build_expected_40_conf_schedule(pids: Sequence[str]) -> List[Tuple[str, str, str, str]]:
    sched: List[Tuple[str, str, str, str]] = [
        ("base_U_full", "U", "U", "U"),
        ("base_U_full", "U", "U", "U"),
        ("base_U_full", "B", "U", "U"),
        ("arm_full", "B", "B", "B"),
    ]
    for pid in pids:
        for suf in ("C_A", "C_B", "W_A", "W_B"):
            rk = f"{pid}__{suf}"
            sched.append(("base_U_full", rk, "U", "U"))
            sched.append(("arm_full", rk, rk, rk))
    sched.append(("direct_swap", "U", "U", R2_REPEAT_ARM_KEY))
    sched.append(("direct_swap", R2_REPEAT_ARM_KEY, "U", R2_REPEAT_ARM_KEY))
    r2k = f"{R2_REPEAT_ARM_KEY}__R2_REPEAT"
    sched.append(("base_U_full", r2k, "U", "U"))
    sched.append(("arm_full", r2k, r2k, r2k))
    return sched


def reaggregate_gates_from_lock_dict(
    lock: Mapping[str, Any],
    *,
    expected_num_steps: int = SAMPLING_STEPS,
    expected_recycling_steps: int = RECYCLING_STEPS,
    expected_multiplicity: int = DIFFUSION_SAMPLES,
) -> Dict[str, Any]:
    """Zero-blind-spot independent dynamic R1/R2/R3 & full normalized aggregation verification (ZERO blind boolean trust!)."""
    pids = list(lock["packet_ids"])
    _require(len(pids) == 4 and len(set(pids)) == 4, f"Expected 4 distinct packets in lock, got {pids}")
    valid_chain_ids = [int(c) for c in lock["topology"]["valid_asym_ids"]]
    entity_lengths_raw = lock["topology"].get("entity_lengths")
    entity_lengths = {int(k): int(v) for k, v in entity_lengths_raw.items()} if isinstance(entity_lengths_raw, Mapping) else None

    expected_formal_keys = ["U", "B"]
    for pid in pids:
        for suf in ("C_A", "C_B", "W_A", "W_B"):
            expected_formal_keys.append(f"{pid}__{suf}")
    r2_key = f"{R2_REPEAT_ARM_KEY}__R2_REPEAT"
    expected_all_19_keys = expected_formal_keys + [r2_key]

    trunk_runs = lock["audit_logs"]["trunk_runs"]
    diff_runs = lock["audit_logs"]["diffusion_runs"]
    conf_runs = lock["audit_logs"]["confidence_runs"]
    feat_audits = lock["audit_logs"]["feature_audits"]
    w_audits = lock["mismatch_w_audits"]

    # --- Base shared-feats digest & diffusion tape 6-SHA contract ---
    r3_errors: List[str] = []
    shared_base = lock.get("shared_feats_base_shas")
    exp_shared_digest = ""
    if not isinstance(shared_base, Mapping) or len(shared_base) == 0:
        r3_errors.append("missing_shared_feats_base_shas")
    else:
        exp_shared_digest = shared_shas_digest(shared_base)
        if str(lock.get("shared_feats_base_digest", "")) != exp_shared_digest:
            r3_errors.append("shared_feats_base_digest_mismatch")

    tape_audit = lock.get("diffusion_tape_audit")
    exp_tape_6_shas: Dict[str, str] = {}
    exp_tape_bundle_sha = ""
    exp_consumed_steps_digest = sha256_bytes(",".join(str(i) for i in range(expected_num_steps)).encode("ascii"))
    exp_consumed_step_shas_digest = ""
    if not isinstance(tape_audit, Mapping):
        r3_errors.append("missing_diffusion_tape_audit")
    else:
        t6 = tape_audit.get("tape_6_shas", {})
        if set(t6.keys()) != {"sigmas", "gammas", "eps0", "random_R", "random_tr", "eps_std"}:
            r3_errors.append("tape_6_shas_keys_invalid")
        else:
            exp_tape_6_shas = {str(k): str(v) for k, v in t6.items()}
        exp_tape_bundle_sha = str(tape_audit.get("tape_bundle_sha256", ""))
        exp_consumed_step_shas_digest = str(tape_audit.get("expected_consumed_step_shas_digest", ""))
        if list(tape_audit.get("random_tr_shape", [])) != [expected_num_steps, expected_multiplicity, 1, 3]:
            r3_errors.append("tape_random_tr_shape_mismatch")
        if int(tape_audit.get("num_sampling_steps", -1)) != expected_num_steps or int(tape_audit.get("multiplicity", -1)) != expected_multiplicity:
            r3_errors.append("tape_steps_or_mult_mismatch")

    # --- R1 independent numerical & raw-record checks ---
    r1_rec = lock["gate_r1"]
    r1_errors: List[str] = []
    if not (bool(r1_rec["strict_ckpt_load"]) and int(r1_rec["n_nonfinite_params"]) == 0):
        r1_errors.append("ckpt_load_or_nonfinite_params")
    if bool(r1_rec["use_kernels"]) is not False:
        r1_errors.append("use_kernels_not_false")
    st_args = r1_rec["steering_args"]
    if any(bool(st_args[k]) for k in ("fk_steering", "physical_guidance_update", "contact_guidance_update")) or int(st_args["num_gd_steps"]) != 0:
        r1_errors.append("steering_not_off")
    if int(r1_rec["potentials_call_count"]) != 0:
        r1_errors.append("potentials_called")
    if not bool(r1_rec["compute_frames_enabled"]):
        r1_errors.append("compute_frames_disabled")
    if not bool(r1_rec["shared_feats_all_arms_invariant"]):
        r1_errors.append("shared_feats_invariant_flag_false")
    if not bool(r1_rec["rel_pos_all_arms_invariant"]):
        r1_errors.append("rel_pos_invariant_flag_false")
    if not bool(r1_rec.get("to_keys_all_arms_exact_match", False)):
        r1_errors.append("to_keys_invariant_flag_false")
    if float(r1_rec["u_dual_conf_max_abs_diff"]) > GATE_U_DUAL_CONF_TOL:
        r1_errors.append(f"u_dual_conf_diff>{GATE_U_DUAL_CONF_TOL}")

    # Recompute U dual-confidence diff & fixed_top1_idx_U directly from raw `conf_runs[0]` & `conf_runs[1]`!
    if len(conf_runs) >= 2:
        try:
            re_u_diff = compute_dual_conf_max_abs_diff(conf_runs[0], conf_runs[1])
            if re_u_diff["max_abs_diff_all_8"] > GATE_U_DUAL_CONF_TOL:
                r1_errors.append(f"raw_u_dual_conf_drift={re_u_diff['max_abs_diff_all_8']}>{GATE_U_DUAL_CONF_TOL}")
            ok_umax, _ = _json_values_match(float(r1_rec["u_dual_conf_max_abs_diff"]), re_u_diff["max_abs_diff_all_8"], tol=1e-12)
            ok_upf, _ = _json_values_match(r1_rec["u_dual_conf_per_field_max_abs_diff"], re_u_diff["per_field_max_abs_diff"], tol=1e-12)
            if not (ok_umax and ok_upf):
                r1_errors.append("u_dual_conf_summary_mismatch_raw")
        except Exception as e:
            r1_errors.append(f"raw_u_dual_conf_recompute_err:{type(e).__name__}")
    else:
        r1_errors.append("missing_raw_u_conf_runs")
    r1_ok = len(r1_errors) == 0

    # --- R2 independent numerical & raw-record checks (4 raw tensors + 2x8 raw confidence diffs) ---
    r2_rec = lock["gate_r2"]
    r2_errors: List[str] = []
    for k in ("s", "z", "pdistogram", "x_raw"):
        v = float(r2_rec["raw_tensor_max_abs_diffs"][k])
        if not math.isfinite(v) or v > GATE_R2_TENSOR_TOL:
            r2_errors.append(f"r2_tensor_{k}={v}>{GATE_R2_TENSOR_TOL}")
    for ck in ("conf_base_U_full", "conf_arm_full"):
        cdict = r2_rec["confidence_max_abs_diffs"][ck]
        if set(cdict["per_field_max_abs_diff"].keys()) != set(CONF_ALL_8_KEYS):
            r2_errors.append(f"r2_conf_keys_missing_{ck}")
        else:
            re_max = max(float(x) for x in cdict["per_field_max_abs_diff"].values())
            if abs(re_max - float(cdict["max_abs_diff_all_8"])) > 1e-12 or re_max > GATE_R2_CONF_TOL:
                r2_errors.append(f"r2_conf_{ck}={re_max}>{GATE_R2_CONF_TOL}")
    if str(r2_rec["repeat_arm_key"]) != R2_REPEAT_ARM_KEY or str(r2_rec.get("repeat_run_key", "")) != r2_key or not bool(r2_rec["excluded_from_20_slots"]):
        r2_errors.append("r2_quarantine_flag_invalid")

    # Recompute R2 dual-confidence diffs directly from raw first-run `pkt_01__C_A` & `pkt_01__C_A__R2_REPEAT` conf_runs!
    conf_by_identity: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = {}
    for cr in conf_runs:
        tid = (str(cr.get("call_kind")), str(cr.get("x_pred_source")), str(cr.get("trunk_source")), str(cr.get("feats_source")))
        conf_by_identity.setdefault(tid, []).append(cr)
    for ck, k_orig, k_rep in (
        ("conf_base_U_full", ("base_U_full", R2_REPEAT_ARM_KEY, "U", "U"), ("base_U_full", r2_key, "U", "U")),
        ("conf_arm_full", ("arm_full", R2_REPEAT_ARM_KEY, R2_REPEAT_ARM_KEY, R2_REPEAT_ARM_KEY), ("arm_full", r2_key, r2_key, r2_key)),
    ):
        orig_list = conf_by_identity.get(k_orig, [])
        rep_list = conf_by_identity.get(k_rep, [])
        if len(orig_list) != 1 or len(rep_list) != 1:
            r2_errors.append(f"r2_raw_conf_missing_{ck}")
        else:
            try:
                re_r2c = compute_dual_conf_max_abs_diff(rep_list[0], orig_list[0])
                if re_r2c["max_abs_diff_all_8"] > GATE_R2_CONF_TOL:
                    r2_errors.append(f"raw_r2_conf_drift_{ck}={re_r2c['max_abs_diff_all_8']}>{GATE_R2_CONF_TOL}")
                ok_c, _ = _json_values_match(r2_rec["confidence_max_abs_diffs"][ck], re_r2c, tol=1e-12)
                if not ok_c:
                    r2_errors.append(f"r2_conf_summary_mismatch_raw_{ck}")
            except Exception as e:
                r2_errors.append(f"raw_r2_conf_recompute_err_{ck}:{type(e).__name__}")
    r2_ok = len(r2_errors) == 0

    # --- R3 Step 1: 19 `trunk_runs` exact identity, cycles, `rel_pos`, shared-feats, & `to_keys` ---
    trunk_by_key: Dict[str, Mapping[str, Any]] = {}
    if len(trunk_runs) != 19:
        r3_errors.append(f"trunk_runs={len(trunk_runs)}!=19")
    else:
        u_rel_pos_sha = str(trunk_runs[0].get("tensor_shas", {}).get("rel_pos", ""))
        u_to_keys = trunk_runs[0].get("to_keys_audit")
        if not isinstance(u_to_keys, Mapping) or not bool(u_to_keys.get("func_is_single_to_keys", False)):
            r3_errors.append("u_to_keys_audit_invalid")
        for idx, tr in enumerate(trunk_runs):
            exp_rk = expected_all_19_keys[idx]
            exp_is_r2 = (idx == 18)
            if str(tr.get("run_key")) != exp_rk or bool(tr.get("is_r2_repeat")) != exp_is_r2:
                r3_errors.append(f"trunk_identity_mismatch_{idx}")
            if int(tr.get("n_recycle_cycles", -1)) != expected_recycling_steps + 1:
                r3_errors.append(f"trunk_cycles_mismatch_{exp_rk}")
            if str(tr.get("post_trunk_shared_feats_sha_digest", "")) != exp_shared_digest:
                r3_errors.append(f"trunk_shared_feats_digest_mismatch_{exp_rk}")
            if str(tr.get("tensor_shas", {}).get("rel_pos", "")) != u_rel_pos_sha:
                r3_errors.append(f"trunk_rel_pos_drift_{exp_rk}")
            tk_cur = tr.get("to_keys_audit")
            ok_tk, _ = _json_values_match(tk_cur, u_to_keys, tol=0.0)
            if not (isinstance(tk_cur, Mapping) and bool(tk_cur.get("func_is_single_to_keys", False)) and ok_tk):
                r3_errors.append(f"trunk_to_keys_drift_{exp_rk}")
            trunk_by_key[exp_rk] = tr

    # --- R3 Step 2: 19 `feature_audits` exact identity & shared-feats binding ---
    if set(feat_audits.keys()) != set(expected_all_19_keys):
        r3_errors.append("feature_audits_keys_mismatch")
    else:
        for rk in expected_all_19_keys:
            fa = feat_audits[rk]
            if not (
                bool(fa.get("cell_by_cell_verified"))
                and bool(fa.get("sparse_force_tensors_empty"))
                and bool(fa.get("padding_exact_zero"))
                and bool(fa.get("symmetric_token_axes_1_2"))
                and str(fa.get("shared_feats_sha_digest", "")) == exp_shared_digest
            ):
                r3_errors.append(f"feature_audit_failed_{rk}")

    # --- R3 Step 3: Coord bundle keys (18 formal + 1 R2) ---
    formal_coord_shas = lock["coord_bundle_audit"]["formal_coord_shas"]
    r2_coord_shas = lock["coord_bundle_audit"]["r2_repeat_coord_shas"]
    if sorted(formal_coord_shas.keys()) != sorted(expected_formal_keys):
        r3_errors.append("formal_coord_keys_mismatch_or_r2_leak")
    if sorted(r2_coord_shas.keys()) != [r2_key]:
        r3_errors.append("r2_coord_keys_mismatch")
    all_coord_shas: Dict[str, str] = {}
    all_coord_shas.update({str(k): str(v) for k, v in formal_coord_shas.items()})
    all_coord_shas.update({str(k): str(v) for k, v in r2_coord_shas.items()})

    # --- R3 Step 4: 19 `diffusion_runs` exact identity, per-arm counts, tape 6-SHAs, consumption, & coord binding ---
    diff_by_key: Dict[str, Mapping[str, Any]] = {}
    if len(diff_runs) != 19:
        r3_errors.append(f"diff_runs={len(diff_runs)}!=19")
    else:
        for idx, dr in enumerate(diff_runs):
            exp_rk = expected_all_19_keys[idx]
            exp_is_r2 = (idx == 18)
            if str(dr.get("run_key")) != exp_rk or bool(dr.get("is_r2_repeat")) != exp_is_r2:
                r3_errors.append(f"diff_identity_mismatch_{idx}")
            if (
                int(dr.get("num_sampling_steps", -1)) != expected_num_steps
                or int(dr.get("multiplicity", -1)) != expected_multiplicity
                or int(dr.get("max_parallel_samples", -1)) != expected_multiplicity
                or int(dr.get("n_denoiser_batches", -1)) != expected_num_steps
                or int(dr.get("n_sample_steps", -1)) != expected_num_steps * expected_multiplicity
                or int(dr.get("consumed_step_count", -1)) != expected_num_steps
            ):
                r3_errors.append(f"diff_counts_mismatch_{exp_rk}")
            if not (
                bool(dr.get("consumed_steps_exact_0_to_N_minus_1"))
                and str(dr.get("consumed_steps_digest", "")) == exp_consumed_steps_digest
                and str(dr.get("consumed_step_shas_digest", "")) == exp_consumed_step_shas_digest
                and str(dr.get("tape_bundle_sha256", "")) == exp_tape_bundle_sha
                and dr.get("tape_pre_shas") == exp_tape_6_shas
                and dr.get("tape_post_shas") == exp_tape_6_shas
                and bool(dr.get("tape_pre_shas_verified"))
                and bool(dr.get("tape_post_shas_verified"))
                and str(dr.get("post_diff_shared_feats_sha_digest", "")) == exp_shared_digest
                and (not bool(dr.get("grad_enabled_ever")))
                and int(dr.get("potentials_call_count", -1)) == 0
            ):
                r3_errors.append(f"diff_tape_or_guard_mismatch_{exp_rk}")
            if str(dr.get("coords_sha256", "")) != all_coord_shas.get(exp_rk, ""):
                r3_errors.append(f"diff_coords_sha_mismatch_{exp_rk}")
            diff_by_key[exp_rk] = dr

    # --- R3 Step 5: 40 `confidence_runs` exact ordered identity, cross-SHA binding, whole-batch score & top1 ---
    exp_conf_sched = _build_expected_40_conf_schedule(pids)
    if len(conf_runs) != 40:
        r3_errors.append(f"conf_runs={len(conf_runs)}!=40")
    else:
        for ci, cr in enumerate(conf_runs):
            exp_kind, exp_xsrc, exp_tsrc, exp_fsrc = exp_conf_sched[ci]
            got_id = (str(cr.get("call_kind")), str(cr.get("x_pred_source")), str(cr.get("trunk_source")), str(cr.get("feats_source")))
            if got_id != (exp_kind, exp_xsrc, exp_tsrc, exp_fsrc):
                r3_errors.append(f"conf_identity_mismatch_{ci}:{got_id}!={(exp_kind, exp_xsrc, exp_tsrc, exp_fsrc)}")
            if (
                int(cr.get("n_samples", -1)) != expected_multiplicity
                or int(cr.get("n_sequential_b1_calls", -1)) != expected_multiplicity
                or int(cr.get("n_scalars", -1)) != expected_multiplicity * 8
                or not bool(cr.get("pre_merge_nested_pair_chains_iptm_verified"))
                or bool(cr.get("is_mixed_tuple")) != (exp_tsrc != exp_fsrc)
                or str(cr.get("pre_conf_shared_feats_sha_digest", "")) != exp_shared_digest
                or str(cr.get("post_conf_shared_feats_sha_digest", "")) != exp_shared_digest
            ):
                r3_errors.append(f"conf_counts_or_shared_mismatch_{ci}")

            # Cross-check ALL 7 input_shas against trunk, feature_audits, diffusion, and coord bundle!
            ishas = cr.get("input_shas", {})
            tr_ref = trunk_by_key.get(exp_tsrc, {}).get("tensor_shas", {})
            for tk in ("s_inputs", "s", "z", "pdistogram"):
                if str(ishas.get(tk, "")) != str(tr_ref.get(tk, "")):
                    r3_errors.append(f"conf_input_sha_mismatch_{ci}_{tk}")
            fa_ref = feat_audits.get(exp_fsrc, {})
            if str(ishas.get("contact_conditioning", "")) != str(fa_ref.get("contact_conditioning_sha256", "")):
                r3_errors.append(f"conf_input_sha_mismatch_{ci}_cc")
            if str(ishas.get("contact_threshold", "")) != str(fa_ref.get("contact_threshold_sha256", "")):
                r3_errors.append(f"conf_input_sha_mismatch_{ci}_thr")
            if str(ishas.get("x_pred", "")) != str(diff_by_key.get(exp_xsrc, {}).get("coords_sha256", "")) or str(ishas.get("x_pred", "")) != all_coord_shas.get(exp_xsrc, ""):
                r3_errors.append(f"conf_input_sha_mismatch_{ci}_x_pred")

            # Re-verify all 8 scalar arrays, whole-batch confidence_score derivation, top1_idx, and pair_chains_iptm!
            sc = cr.get("scalars", {})
            if set(sc.keys()) != set(CONF_ALL_8_KEYS):
                r3_errors.append(f"conf_missing_8_keys_{ci}")
            else:
                vals_ok = True
                for k in CONF_ALL_8_KEYS:
                    vs = sc[k]
                    if len(vs) != expected_multiplicity or not all(math.isfinite(float(x)) for x in vs):
                        vals_ok = False
                if not vals_ok:
                    r3_errors.append(f"conf_bad_vals_{ci}")
                else:
                    re_cs, re_fb = derive_boltz2_confidence_score_whole_batch(
                        torch.tensor(sc["complex_plddt"], dtype=torch.float32),
                        torch.tensor(sc["iptm"], dtype=torch.float32),
                        torch.tensor(sc["ptm"], dtype=torch.float32),
                    )
                    stored_cs = torch.tensor(sc["confidence_score"], dtype=torch.float32)
                    if float((re_cs - stored_cs).abs().max().item()) > 1e-6 or bool(re_fb) != bool(cr.get("iptm_whole_batch_zero_fallback")):
                        r3_errors.append(f"conf_whole_batch_score_mismatch_{ci}")
                    re_top1 = int(max(range(expected_multiplicity), key=lambda i: (float(sc["confidence_score"][i]), -i)))
                    if int(cr.get("top1_idx_first_max", -1)) != re_top1:
                        r3_errors.append(f"conf_top1_mismatch_{ci}")
            pci_list = cr.get("pair_chains_iptm_per_sample", [])
            exp_ckeys = {str(c) for c in valid_chain_ids}
            if len(pci_list) != expected_multiplicity:
                r3_errors.append(f"conf_pci_len_mismatch_{ci}")
            else:
                for pdict in pci_list:
                    if not isinstance(pdict, Mapping) or set(pdict.keys()) != exp_ckeys:
                        r3_errors.append(f"conf_pci_outer_mismatch_{ci}")
                        break
                    for c1 in exp_ckeys:
                        inner = pdict[c1]
                        if not isinstance(inner, Mapping) or set(inner.keys()) != exp_ckeys or not all(math.isfinite(float(v)) for v in inner.values()):
                            r3_errors.append(f"conf_pci_inner_mismatch_{ci}")
                            break

        # Verify lock["fixed_top1_idx_U"] directly against raw conf_runs[0]
        sc_u0 = conf_runs[0].get("scalars", {}).get("confidence_score", [])
        if len(sc_u0) == expected_multiplicity:
            re_fixed_top1 = int(max(range(expected_multiplicity), key=lambda i: (float(sc_u0[i]), -i)))
            if int(lock["fixed_top1_idx_U"]) != re_fixed_top1:
                r3_errors.append(f"fixed_top1_idx_U_mismatch:{lock['fixed_top1_idx_U']}!={re_fixed_top1}")

        # Verify confidence_summary_by_run matches raw conf_runs
        csum = lock.get("confidence_summary_by_run", {})
        if not _json_values_match(csum.get("U", {}).get("conf_base_U_full_1"), conf_runs[0].get("scalars"), tol=1e-12)[0]:
            r3_errors.append("conf_summary_U_1_mismatch")
        if not _json_values_match(csum.get("U", {}).get("conf_base_U_full_2"), conf_runs[1].get("scalars"), tol=1e-12)[0]:
            r3_errors.append("conf_summary_U_2_mismatch")
        for rk in expected_formal_keys[1:]:
            b_list = conf_by_identity.get(("base_U_full", rk, "U", "U"), [])
            a_list = conf_by_identity.get(("arm_full", rk, rk, rk), [])
            if len(b_list) != 1 or len(a_list) != 1:
                r3_errors.append(f"conf_summary_missing_{rk}")
            else:
                if not _json_values_match(csum.get(rk, {}).get("conf_base_U_full"), b_list[0].get("scalars"), tol=1e-12)[0]:
                    r3_errors.append(f"conf_summary_base_mismatch_{rk}")
                if not _json_values_match(csum.get(rk, {}).get("conf_arm_full"), a_list[0].get("scalars"), tol=1e-12)[0]:
                    r3_errors.append(f"conf_summary_arm_mismatch_{rk}")

        # Verify direct_swap_diagnostic matches raw whitelisted direct_swap & base_U_full conf_runs
        ds_diag = lock.get("direct_swap_diagnostic", {})
        sw_u = conf_by_identity.get(("direct_swap", "U", "U", R2_REPEAT_ARM_KEY), [])
        sw_ca = conf_by_identity.get(("direct_swap", R2_REPEAT_ARM_KEY, "U", R2_REPEAT_ARM_KEY), [])
        ca_base = conf_by_identity.get(("base_U_full", R2_REPEAT_ARM_KEY, "U", "U"), [])
        if len(sw_u) != 1 or len(sw_ca) != 1 or len(ca_base) != 1:
            r3_errors.append("direct_swap_raw_runs_missing")
        else:
            if not _json_values_match(ds_diag.get("U_coords_swap_vs_base_U_full"), compute_dual_conf_max_abs_diff(sw_u[0], conf_runs[0]), tol=1e-12)[0]:
                r3_errors.append("direct_swap_U_summary_mismatch")
            if not _json_values_match(ds_diag.get("pkt01_CA_coords_swap_vs_base_U_full"), compute_dual_conf_max_abs_diff(sw_ca[0], ca_base[0]), tol=1e-12)[0]:
                r3_errors.append("direct_swap_pkt01_CA_summary_mismatch")

    # --- R3 Step 6: Full independent recomputation of `W(p)` from raw `c_sorted_restraints` ---
    if set(w_audits.keys()) != set(pids):
        r3_errors.append("w_audits_keys_mismatch")
    else:
        for pid in pids:
            wa = w_audits[pid]
            try:
                re_w = build_fixed_marginal_mismatch_packet(wa["c_sorted_restraints"], entity_lengths=entity_lengths)
                ok_w, msg_w = _json_values_match(wa, re_w, tol=1e-12, path=f"w[{pid}]")
                if not ok_w:
                    r3_errors.append(f"w_recompute_mismatch_{pid}:{msg_w}")
            except Exception as e:
                r3_errors.append(f"w_recompute_err_{pid}:{type(e).__name__}")

    # --- R3 Step 7: Independently re-aggregate L3 metrics & compare ENTIRE normalized `aggregation`! ---
    re_agg: Optional[Dict[str, Any]] = None
    agg_full_match = False
    agg_mismatch_detail = ""
    try:
        re_agg = aggregate_stage1_metrics_and_gates(
            packet_ids=pids,
            l3_slots=lock["l3_slots_raw"],
            fixed_top1_idx_U=int(lock["fixed_top1_idx_U"]),
            n_samples=expected_multiplicity,
        )
        agg_full_match, agg_mismatch_detail = _json_values_match(lock["aggregation"], re_agg, tol=1e-12, path="aggregation")
        if not agg_full_match:
            r3_errors.append(f"aggregation_full_mismatch:{agg_mismatch_detail}")
    except Exception as e:
        r3_errors.append(f"l3_reaggregation_failed:{type(e).__name__}:{str(e)[:120]}")

    r3_ok = len(r3_errors) == 0
    re_fg = re_agg["functional_gates"] if re_agg is not None else {"functional_all_pass": False}

    tech_pass = bool(r1_ok and r2_ok and r3_ok)
    stage1_blind_pass = bool(tech_pass and bool(re_fg.get("functional_all_pass", False)))
    verdict = "STAGE1_BLIND_PASS" if stage1_blind_pass else ("STOP_AT_BLIND_DIAGNOSTIC" if tech_pass else "FAILED_TECHNICAL_INVALID")

    # Verify stored top-level summary fields match if already populated in a finalized lock
    if "verdict" in lock:
        if (
            str(lock["verdict"]) != verdict
            or bool(lock.get("technical_gates_pass")) != tech_pass
            or bool(lock.get("stage1_blind_pass")) != stage1_blind_pass
        ):
            r3_errors.append("top_level_verdict_fields_mismatch")
            r3_ok = False
            tech_pass = False
            stage1_blind_pass = False
            verdict = "FAILED_TECHNICAL_INVALID"

    return {
        "r1_pass": r1_ok,
        "r1_errors": r1_errors,
        "r2_pass": r2_ok,
        "r2_errors": r2_errors,
        "r3_pass": r3_ok,
        "r3_errors": r3_errors,
        "technical_gates_pass": tech_pass,
        "functional_gates": re_fg,
        "stage1_blind_pass": stage1_blind_pass,
        "verdict": verdict,
        "stored_matches_reaggregated": bool(agg_full_match),
    }


def verify_published_bundle_roundtrip(
    out_dir: Path,
    *,
    expected_num_steps: int = SAMPLING_STEPS,
    expected_recycling_steps: int = RECYCLING_STEPS,
    expected_multiplicity: int = DIFFUSION_SAMPLES,
) -> Dict[str, Any]:
    """Disk round-trip verification of published `0444` 4-file bundle (keys, shapes, SHAs, R2 disk x_raw diff, and full recheck)."""
    out_dir = Path(out_dir)
    manifest_p = out_dir / "PUBLISH_MANIFEST.json"
    lock_p = out_dir / "stage1_9N9C_u_boltz2_blind_lock.json"
    coords_p = out_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    r2_p = out_dir / "r2_repeat_excluded_coords.pt"

    expected_payload_files = {lock_p.name, coords_p.name, r2_p.name}
    expected_all_files = sorted(expected_payload_files | {manifest_p.name})
    actual_entries = sorted(os.listdir(str(out_dir)))
    _require(actual_entries == expected_all_files, f"Unexpected entries in {out_dir}: {actual_entries}")

    for fp in (manifest_p, lock_p, coords_p, r2_p):
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"{fp.name} mode {oct(mode)} != 0o444")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    _require(manifest.get("status") == "PUBLISHED_0444_VERIFIED", "Bad manifest status")
    mfiles = manifest.get("files", {})
    _require(
        isinstance(mfiles, Mapping) and set(mfiles.keys()) == expected_payload_files,
        f"Manifest files key set mismatch: {sorted(mfiles.keys()) if isinstance(mfiles, Mapping) else type(mfiles)} != {sorted(expected_payload_files)}",
    )
    for rel_name, meta in mfiles.items():
        fp = out_dir / rel_name
        _require(str(meta.get("mode")) == "0444", f"Manifest mode mismatch for {rel_name}")
        _require(sha256_file(fp) == meta["sha256"], f"Disk SHA mismatch for {rel_name}")
        _require(int(fp.stat().st_size) == int(meta["size_bytes"]), f"Disk size mismatch for {rel_name}")

    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    coords_formal = torch.load(coords_p, map_location="cpu", weights_only=True)
    coords_r2 = torch.load(r2_p, map_location="cpu", weights_only=True)

    a_pad = int(lock["topology"]["a_pad"])
    exp_shape = (expected_multiplicity, a_pad, 3)

    formal_shas = lock["coord_bundle_audit"]["formal_coord_shas"]
    _require(set(coords_formal.keys()) == set(formal_shas.keys()) and len(coords_formal) == 18, f"Expected 18 formal coord keys, got {len(coords_formal)}")
    for k, exp_sha in formal_shas.items():
        t = coords_formal[k]
        _require(tuple(t.shape) == exp_shape and t.dtype == torch.float32, f"Bad formal coord shape/dtype for {k}: {tuple(t.shape)} {t.dtype}")
        _require(bool(torch.isfinite(t).all().item()), f"Non-finite formal coord tensor on disk for {k}")
        _require(sha256_tensor(t) == exp_sha, f"Formal coord SHA mismatch on disk for {k}")

    r2_key = f"{R2_REPEAT_ARM_KEY}__R2_REPEAT"
    r2_shas = lock["coord_bundle_audit"]["r2_repeat_coord_shas"]
    _require(set(coords_r2.keys()) == set(r2_shas.keys()) and list(coords_r2.keys()) == [r2_key], f"Expected 1 quarantined R2 coord key, got {list(coords_r2.keys())}")
    t_r2 = coords_r2[r2_key]
    _require(tuple(t_r2.shape) == exp_shape and t_r2.dtype == torch.float32 and bool(torch.isfinite(t_r2).all().item()), f"Bad R2 coord shape/dtype/finite for {r2_key}")
    _require(sha256_tensor(t_r2) == r2_shas[r2_key], f"R2 coord SHA mismatch on disk for {r2_key}")

    # Independently recompute R2 `x_raw` max abs diff directly from the two loaded disk `.pt` tensors!
    disk_r2_x_raw_diff = float((t_r2 - coords_formal[R2_REPEAT_ARM_KEY]).abs().max().item())
    stored_r2_x_raw_diff = float(lock["gate_r2"]["raw_tensor_max_abs_diffs"]["x_raw"])
    _require(abs(disk_r2_x_raw_diff - stored_r2_x_raw_diff) <= 1e-12, f"Disk R2 x_raw diff {disk_r2_x_raw_diff} != stored {stored_r2_x_raw_diff}")
    _require(disk_r2_x_raw_diff <= GATE_R2_TENSOR_TOL, f"Disk R2 x_raw diff {disk_r2_x_raw_diff} > {GATE_R2_TENSOR_TOL}")

    recheck = reaggregate_gates_from_lock_dict(
        lock,
        expected_num_steps=expected_num_steps,
        expected_recycling_steps=expected_recycling_steps,
        expected_multiplicity=expected_multiplicity,
    )
    _require(recheck["technical_gates_pass"], f"Disk round-trip technical gate failed: {recheck}")
    _require(recheck["stored_matches_reaggregated"], "Disk round-trip aggregation mismatch!")
    _require(recheck["verdict"] == lock["verdict"], f"Disk verdict mismatch: {recheck['verdict']} != {lock['verdict']}")
    return {
        "entries": actual_entries,
        "all_0444": True,
        "n_formal_coords": len(coords_formal),
        "n_r2_coords": len(coords_r2),
        "coord_shape": list(exp_shape),
        "disk_r2_x_raw_max_abs_diff": disk_r2_x_raw_diff,
        "recheck": recheck,
    }


# ---------------------------------------------------------------------------
# 8. Unified Stage-1 Pipeline Execution Core (Shared by CPU Smoke & Real GPU!)
# ---------------------------------------------------------------------------


def execute_stage1_pipeline_core(
    *,
    publisher: ExclusiveRunPublisher,
    model: Any,
    base_pkg: Mapping[str, Any],
    packet_ids: Sequence[str],
    packets_by_id: Mapping[str, Mapping[str, Any]],
    entity_lengths: Mapping[int, int],
    steering_args: Mapping[str, Any],
    recycling_steps: int,
    num_sampling_steps: int,
    multiplicity: int,
    max_parallel_samples: Optional[int],
    tape_base_seed: int,
    device: torch.device,
    run_mode: str,  # "synthetic_cpu_smoke" or "real_9n9c_gpu"
    provenance_meta: Mapping[str, Any],
    expected_ckpt_audit: Mapping[str, Any],
) -> Dict[str, Any]:
    """Unified end-to-end execution core driving all 18 formal + 1 quarantined R2 arms, 40 confidence batches,
    L1/L2/L3 diagnostics, mirror aggregation, dynamic R1/R2/R3 verification, and atomic `0444` publishing."""
    t_start = time.perf_counter()
    POTENTIALS_GUARD.verify_active_and_unused()
    verify_steering_args_force_free(steering_args)

    pids = list(packet_ids)
    _require(len(pids) == 4, f"Expected 4 packets, got {len(pids)}")
    feats_U_cpu = base_pkg["feats"]
    base_shared_shas = base_pkg["shared_shas"]
    topo = base_pkg["topo"]
    a_pad = int(topo["a_pad"])
    n_valid_atoms = int(topo["n_valid_atoms"])
    valid_chain_ids = list(topo["valid_asym_ids"])

    # 1. Build deterministic W(p) mismatch packets & restraint evaluators for all 4 packets
    w_audits: Dict[str, Any] = {}
    eval_C_by_pid: Dict[str, Any] = {}
    eval_W_by_pid: Dict[str, Any] = {}
    tok_pairs_by_pid: Dict[str, Dict[str, List[Tuple[int, int, float]]]] = {}
    for pid in pids:
        pkt = packets_by_id[pid]
        c_rest = list(pkt["restraints"])
        denom_k = float(pkt.get("denom_k", DENOM_K))
        w_res = build_fixed_marginal_mismatch_packet(c_rest, entity_lengths=entity_lengths)
        w_audits[pid] = w_res
        eval_C_by_pid[pid] = build_packet_restraint_evaluators(w_res["c_sorted_restraints"], topo, denom_k=denom_k)
        eval_W_by_pid[pid] = build_packet_restraint_evaluators(w_res["w_restraints"], topo, denom_k=denom_k)
        tok_pairs_by_pid[pid] = {
            "C_A": map_packet_to_single_copy_token_pairs(w_res["c_sorted_restraints"], prot_copy_asym_id=0, rna_asym_id=2, tok_by_asym_res=topo["tok_by_asym_res"]),
            "C_B": map_packet_to_single_copy_token_pairs(w_res["c_sorted_restraints"], prot_copy_asym_id=1, rna_asym_id=2, tok_by_asym_res=topo["tok_by_asym_res"]),
            "W_A": map_packet_to_single_copy_token_pairs(w_res["w_restraints"], prot_copy_asym_id=0, rna_asym_id=2, tok_by_asym_res=topo["tok_by_asym_res"]),
            "W_B": map_packet_to_single_copy_token_pairs(w_res["w_restraints"], prot_copy_asym_id=1, rna_asym_id=2, tok_by_asym_res=topo["tok_by_asym_res"]),
        }

    # 2. Build shared CPU FP32 diffusion noise tape ONCE
    tape = build_diffusion_noise_tape(
        structure_module=model.structure_module,
        num_sampling_steps=num_sampling_steps,
        multiplicity=multiplicity,
        a_pad=a_pad,
        base_seed=tape_base_seed,
    )
    proxy_bins = get_boltz2_distogram_proxy_bins(D_UPPER_A)

    # Registries for strict provenance/SHA checking
    registered_trunk_shas: Dict[str, Dict[str, str]] = {}
    registered_feats_cc_shas: Dict[str, Tuple[str, str]] = {}
    registered_coords_shas: Dict[str, str] = {}
    trunk_runs_log: List[Dict[str, Any]] = []
    diffusion_runs_log: List[Dict[str, Any]] = []
    confidence_runs_log: List[Dict[str, Any]] = []
    feature_audits: Dict[str, Any] = {}

    formal_coords_dict: Dict[str, torch.Tensor] = {}
    r2_coords_dict: Dict[str, torch.Tensor] = {}

    # Shared refs kept on device for U (needed for base_U_full confidence & L2 refs) and B (L2 refs)
    ref_trunk_U: Optional[Dict[str, Any]] = None
    ref_trunk_B: Optional[Dict[str, Any]] = None
    feats_U_dev: Optional[Dict[str, torch.Tensor]] = None
    feats_pkt01_CA_dev: Optional[Dict[str, torch.Tensor]] = None
    saved_pkt01_CA_first: Dict[str, Any] = {}
    rel_pos_U_sha: Optional[str] = None
    rel_pos_all_invariant = True
    to_keys_all_match = True

    def _run_one_arm(
        *,
        run_key: str,
        arm_kind: str,
        active_pairs: Sequence[Tuple[int, int, float]],
        is_r2_repeat: bool = False,
    ) -> Dict[str, Any]:
        nonlocal rel_pos_U_sha, rel_pos_all_invariant, to_keys_all_match, feats_U_dev, feats_pkt01_CA_dev
        feats_arm_cpu, f_audit = build_arm_feats_from_base(
            feats_U=feats_U_cpu,
            base_shared_shas=base_shared_shas,
            arm_kind=arm_kind,
            active_pairs=active_pairs,
            context=run_key,
        )
        feature_audits[run_key] = f_audit
        registered_feats_cc_shas[run_key] = (
            f_audit["contact_conditioning_sha256"],
            f_audit["contact_threshold_sha256"],
        )
        feats_arm_dev = move_feats_to_device(feats_arm_cpu, device)
        if run_key == "U":
            feats_U_dev = feats_arm_dev
        if run_key == R2_REPEAT_ARM_KEY and not is_r2_repeat:
            feats_pkt01_CA_dev = feats_arm_dev

        trunk_out = run_boltz2_trunk_and_conditioning(
            model=model,
            feats_dev=feats_arm_dev,
            base_shared_shas=base_shared_shas,
            recycling_steps=recycling_steps,
            a_pad=a_pad,
            device=device,
            context=run_key,
        )
        registered_trunk_shas[run_key] = dict(trunk_out["tensor_shas"])
        if run_key == "U":
            rel_pos_U_sha = trunk_out["tensor_shas"]["rel_pos"]
        else:
            if trunk_out["tensor_shas"]["rel_pos"] != rel_pos_U_sha:
                rel_pos_all_invariant = False
                raise RuntimeError(f"[{run_key}] rel_pos drifted from U!")
            _require(ref_trunk_U is not None, "Missing ref_trunk_U")
            if trunk_out["to_keys_audit"] != ref_trunk_U["to_keys_audit"]:
                to_keys_all_match = False
                raise RuntimeError(f"[{run_key}] to_keys callable/binding/probe drifted from U!")

        trunk_runs_log.append({
            "run_key": run_key,
            "arm_kind": arm_kind,
            "is_r2_repeat": bool(is_r2_repeat),
            "n_recycle_cycles": int(trunk_out["n_recycle_cycles"]),
            "post_trunk_shared_feats_sha_digest": trunk_out["post_trunk_shared_feats_sha_digest"],
            "tensor_shas": dict(trunk_out["tensor_shas"]),
            "to_keys_audit": dict(trunk_out["to_keys_audit"]),
        })

        diff_out = run_tape_replay_diffusion(
            structure_module=model.structure_module,
            tape=tape,
            s_trunk=trunk_out["s"],
            s_inputs=trunk_out["s_inputs"],
            feats=feats_arm_dev,
            diffusion_conditioning=trunk_out["diffusion_conditioning"],
            atom_mask=feats_arm_dev["atom_pad_mask"].float(),
            steering_args=steering_args,
            num_sampling_steps=num_sampling_steps,
            multiplicity=multiplicity,
            max_parallel_samples=max_parallel_samples,
            device=device,
        )
        x_cpu = diff_out["sample_atom_coords_cpu"]
        x_sha = diff_out["coords_sha256"]
        _require(sha256_tensor(x_cpu) == x_sha, f"[{run_key}] Diffusion returned mismatched coords_sha256!")
        registered_coords_shas[run_key] = x_sha

        # Verify shared feats untouched after diffusion too
        verify_shared_feats_unchanged(feats_arm_dev, base_shared_shas, context=f"post_diff:{run_key}")
        post_diff_shared_digest = shared_shas_digest(extract_shared_feats_shas(feats_arm_dev))

        d_log = dict(diff_out["audit"])
        d_log["run_key"] = run_key
        d_log["is_r2_repeat"] = bool(is_r2_repeat)
        d_log["coords_sha256"] = x_sha
        d_log["post_diff_shared_feats_sha_digest"] = post_diff_shared_digest
        diffusion_runs_log.append(d_log)

        if is_r2_repeat:
            r2_coords_dict[run_key] = x_cpu
        else:
            formal_coords_dict[run_key] = x_cpu

        return {
            "run_key": run_key,
            "feats_dev": feats_arm_dev,
            "trunk": trunk_out,
            "x_cpu": x_cpu,
            "x_sha": x_sha,
        }

    # --- Step A: Run `U` and its dual identical `conf_base_U_full` calls (R1 determinism!) ---
    res_U = _run_one_arm(run_key="U", arm_kind="U", active_pairs=())
    ref_trunk_U = res_U["trunk"]
    x_U_dev = res_U["x_cpu"].to(device=device, dtype=torch.float32)

    conf_U_1 = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_U_dev,  # type: ignore[arg-type]
        x_pred_dev=x_U_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="base_U_full",
        x_pred_source="U",
        trunk_source="U",
        feats_source="U",
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    conf_U_2 = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_U_dev,  # type: ignore[arg-type]
        x_pred_dev=x_U_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="base_U_full",
        x_pred_source="U",
        trunk_source="U",
        feats_source="U",
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    u_dual_conf_diff = compute_dual_conf_max_abs_diff(conf_U_1, conf_U_2)
    fixed_top1_idx_U = int(conf_U_1["top1_idx_first_max"])
    base_u_geom = precompute_base_u_geometry(res_U["x_cpu"], topo)

    # --- Step B: Run `B` (UNSELECTED zero-contact background) + dual confidence ---
    res_B = _run_one_arm(run_key="B", arm_kind="B", active_pairs=())
    ref_trunk_B = res_B["trunk"]
    x_B_dev = res_B["x_cpu"].to(device=device, dtype=torch.float32)

    conf_B_baseU = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_U_dev,  # type: ignore[arg-type]
        x_pred_dev=x_B_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="base_U_full",
        x_pred_source="B",
        trunk_source="U",
        feats_source="U",
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    conf_B_arm = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_B["s_inputs"],
        s=ref_trunk_B["s"],
        z=ref_trunk_B["z"],
        pdistogram=ref_trunk_B["pdistogram"],
        feats_dev=res_B["feats_dev"],
        x_pred_dev=x_B_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="arm_full",
        x_pred_source="B",
        trunk_source="B",
        feats_source="B",
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )

    l2_B_vs_U = compute_l2_coupling_vs_ref(ref_trunk_B, ref_trunk_U)
    geom_U = compute_geometry_vs_u_and_b(x_arm_cpu=res_U["x_cpu"], base_u_geom=base_u_geom, x_B_cpu=res_B["x_cpu"], topo=topo)
    geom_B = compute_geometry_vs_u_and_b(x_arm_cpu=res_B["x_cpu"], base_u_geom=base_u_geom, x_B_cpu=res_B["x_cpu"], topo=topo)

    # Storage for L1, L2, L3, and dual confidence across all 4 packets
    l3_slots_raw: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        role: {} for role in ("U", "B", "C_A", "C_B", "W_A", "W_B")
    }
    l1_readouts: Dict[str, Dict[str, Any]] = {}
    l2_couplings: Dict[str, Dict[str, Any]] = {"B_vs_U": l2_B_vs_U}
    confidence_summary_by_run: Dict[str, Any] = {
        "U": {"conf_base_U_full_1": conf_U_1["scalars"], "conf_base_U_full_2": conf_U_2["scalars"], "dual_max_abs_diff": u_dual_conf_diff},
        "B": {"conf_base_U_full": conf_B_baseU["scalars"], "conf_arm_full": conf_B_arm["scalars"]},
    }

    for pid in pids:
        l3_slots_raw["U"][pid] = compute_arm_l3_packet_records(
            x_arm_cpu=res_U["x_cpu"], eval_C=eval_C_by_pid[pid], eval_W=None, geom_per_sample=geom_U, n_valid_atoms=n_valid_atoms
        )
        l3_slots_raw["B"][pid] = compute_arm_l3_packet_records(
            x_arm_cpu=res_B["x_cpu"], eval_C=eval_C_by_pid[pid], eval_W=None, geom_per_sample=geom_B, n_valid_atoms=n_valid_atoms
        )
        ca_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["C_A"]]
        cb_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["C_B"]]
        wa_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["W_A"]]
        wb_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["W_B"]]
        l1_readouts[pid] = {
            "U": compute_l1_distogram_readout(pdistogram=ref_trunk_U["pdistogram"], topo=topo, copyA_C_pairs=ca_p, copyB_C_pairs=cb_p, copyA_W_pairs=wa_p, copyB_W_pairs=wb_p, proxy_bins=proxy_bins),
            "B": compute_l1_distogram_readout(pdistogram=ref_trunk_B["pdistogram"], topo=topo, copyA_C_pairs=ca_p, copyB_C_pairs=cb_p, copyA_W_pairs=wa_p, copyB_W_pairs=wb_p, proxy_bins=proxy_bins),
        }

    # --- Step C: Run all 16 packet × arm runs (`C_A, C_B, W_A, W_B` for each packet) ---
    for pid in pids:
        ca_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["C_A"]]
        cb_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["C_B"]]
        wa_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["W_A"]]
        wb_p = [(i, j) for i, j, _ in tok_pairs_by_pid[pid]["W_B"]]
        for suf in ("C_A", "C_B", "W_A", "W_B"):
            rk = f"{pid}__{suf}"
            res_arm = _run_one_arm(run_key=rk, arm_kind=suf, active_pairs=tok_pairs_by_pid[pid][suf], is_r2_repeat=False)
            x_arm_dev = res_arm["x_cpu"].to(device=device, dtype=torch.float32)

            c_base = run_validated_confidence_batch(
                confidence_module=model.confidence_module,
                s_inputs=ref_trunk_U["s_inputs"],
                s=ref_trunk_U["s"],
                z=ref_trunk_U["z"],
                pdistogram=ref_trunk_U["pdistogram"],
                feats_dev=feats_U_dev,  # type: ignore[arg-type]
                x_pred_dev=x_arm_dev,
                base_shared_shas=base_shared_shas,
                expected_chain_ids=valid_chain_ids,
                call_kind="base_U_full",
                x_pred_source=rk,
                trunk_source="U",
                feats_source="U",
                registered_trunk_shas=registered_trunk_shas,
                registered_feats_cc_shas=registered_feats_cc_shas,
                registered_coords_shas=registered_coords_shas,
                audit_log=confidence_runs_log,
            )
            c_arm = run_validated_confidence_batch(
                confidence_module=model.confidence_module,
                s_inputs=res_arm["trunk"]["s_inputs"],
                s=res_arm["trunk"]["s"],
                z=res_arm["trunk"]["z"],
                pdistogram=res_arm["trunk"]["pdistogram"],
                feats_dev=res_arm["feats_dev"],
                x_pred_dev=x_arm_dev,
                base_shared_shas=base_shared_shas,
                expected_chain_ids=valid_chain_ids,
                call_kind="arm_full",
                x_pred_source=rk,
                trunk_source=rk,
                feats_source=rk,
                registered_trunk_shas=registered_trunk_shas,
                registered_feats_cc_shas=registered_feats_cc_shas,
                registered_coords_shas=registered_coords_shas,
                audit_log=confidence_runs_log,
            )
            confidence_summary_by_run[rk] = {
                "conf_base_U_full": c_base["scalars"],
                "conf_arm_full": c_arm["scalars"],
            }

            l1_readouts[pid][suf] = compute_l1_distogram_readout(
                pdistogram=res_arm["trunk"]["pdistogram"],
                topo=topo,
                copyA_C_pairs=ca_p,
                copyB_C_pairs=cb_p,
                copyA_W_pairs=wa_p if suf.startswith("W") else None,
                copyB_W_pairs=wb_p if suf.startswith("W") else None,
                proxy_bins=proxy_bins,
            )
            l2_couplings[rk] = {
                "vs_U": compute_l2_coupling_vs_ref(res_arm["trunk"], ref_trunk_U),
                "vs_B": compute_l2_coupling_vs_ref(res_arm["trunk"], ref_trunk_B),
            }
            geom_arm = compute_geometry_vs_u_and_b(x_arm_cpu=res_arm["x_cpu"], base_u_geom=base_u_geom, x_B_cpu=res_B["x_cpu"], topo=topo)
            l3_slots_raw[suf][pid] = compute_arm_l3_packet_records(
                x_arm_cpu=res_arm["x_cpu"],
                eval_C=eval_C_by_pid[pid],
                eval_W=eval_W_by_pid[pid] if suf.startswith("W") else None,
                geom_per_sample=geom_arm,
                n_valid_atoms=n_valid_atoms,
            )

            if rk == R2_REPEAT_ARM_KEY:
                saved_pkt01_CA_first = {
                    "s_cpu": res_arm["trunk"]["s"].detach().cpu().clone(),
                    "z_cpu": res_arm["trunk"]["z"].detach().cpu().clone(),
                    "pdistogram_cpu": res_arm["trunk"]["pdistogram"].detach().cpu().clone(),
                    "x_cpu": res_arm["x_cpu"].detach().cpu().clone(),
                    "conf_base_U_full": c_base,
                    "conf_arm_full": c_arm,
                }
            # Release heavy GPU trunk/diffusion tensors from EVERY completed arm (`feats_pkt01_CA_dev` already captured separately!)
            del res_arm, x_arm_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # --- Step D: Standalone Whitelisted 2-Call Direct-Head Swap Diagnostic (Descriptive ONLY!) ---
    _require(feats_pkt01_CA_dev is not None and "x_cpu" in saved_pkt01_CA_first, "Missing pkt_01 C_A reference for direct_swap")
    conf_swap_U = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_pkt01_CA_dev,
        x_pred_dev=x_U_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="direct_swap",
        x_pred_source="U",
        trunk_source="U",
        feats_source=R2_REPEAT_ARM_KEY,
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    x_pkt01_CA_dev = saved_pkt01_CA_first["x_cpu"].to(device=device, dtype=torch.float32)
    conf_swap_pkt01_CA = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_pkt01_CA_dev,
        x_pred_dev=x_pkt01_CA_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="direct_swap",
        x_pred_source=R2_REPEAT_ARM_KEY,
        trunk_source="U",
        feats_source=R2_REPEAT_ARM_KEY,
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    direct_swap_diagnostic = {
        "descriptive_only_non_gating": True,
        "U_coords_swap_vs_base_U_full": compute_dual_conf_max_abs_diff(conf_swap_U, conf_U_1),
        "pkt01_CA_coords_swap_vs_base_U_full": compute_dual_conf_max_abs_diff(conf_swap_pkt01_CA, saved_pkt01_CA_first["conf_base_U_full"]),
    }

    # --- Step E: Quarantined Gate R2 Repeat (`pkt_01__C_A__R2_REPEAT`, strictly excluded from 20 slots!) ---
    r2_key = f"{R2_REPEAT_ARM_KEY}__R2_REPEAT"
    res_r2 = _run_one_arm(run_key=r2_key, arm_kind="C_A", active_pairs=tok_pairs_by_pid[R2_REPEAT_OID]["C_A"], is_r2_repeat=True)
    x_r2_dev = res_r2["x_cpu"].to(device=device, dtype=torch.float32)

    conf_r2_base = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=ref_trunk_U["s_inputs"],
        s=ref_trunk_U["s"],
        z=ref_trunk_U["z"],
        pdistogram=ref_trunk_U["pdistogram"],
        feats_dev=feats_U_dev,  # type: ignore[arg-type]
        x_pred_dev=x_r2_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="base_U_full",
        x_pred_source=r2_key,
        trunk_source="U",
        feats_source="U",
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )
    conf_r2_arm = run_validated_confidence_batch(
        confidence_module=model.confidence_module,
        s_inputs=res_r2["trunk"]["s_inputs"],
        s=res_r2["trunk"]["s"],
        z=res_r2["trunk"]["z"],
        pdistogram=res_r2["trunk"]["pdistogram"],
        feats_dev=res_r2["feats_dev"],
        x_pred_dev=x_r2_dev,
        base_shared_shas=base_shared_shas,
        expected_chain_ids=valid_chain_ids,
        call_kind="arm_full",
        x_pred_source=r2_key,
        trunk_source=r2_key,
        feats_source=r2_key,
        registered_trunk_shas=registered_trunk_shas,
        registered_feats_cc_shas=registered_feats_cc_shas,
        registered_coords_shas=registered_coords_shas,
        audit_log=confidence_runs_log,
    )

    r2_raw_diffs = {
        "s": float((res_r2["trunk"]["s"].detach().cpu() - saved_pkt01_CA_first["s_cpu"]).abs().max().item()),
        "z": float((res_r2["trunk"]["z"].detach().cpu() - saved_pkt01_CA_first["z_cpu"]).abs().max().item()),
        "pdistogram": float((res_r2["trunk"]["pdistogram"].detach().cpu() - saved_pkt01_CA_first["pdistogram_cpu"]).abs().max().item()),
        "x_raw": float((res_r2["x_cpu"] - saved_pkt01_CA_first["x_cpu"]).abs().max().item()),
    }
    r2_conf_diffs = {
        "conf_base_U_full": compute_dual_conf_max_abs_diff(conf_r2_base, saved_pkt01_CA_first["conf_base_U_full"]),
        "conf_arm_full": compute_dual_conf_max_abs_diff(conf_r2_arm, saved_pkt01_CA_first["conf_arm_full"]),
    }

    # --- Step F: Aggregation, Dynamic R1/R2/R3 Re-Verification & Atomic 0444 Publish ---
    aggregation = aggregate_stage1_metrics_and_gates(
        packet_ids=pids,
        l3_slots=l3_slots_raw,
        fixed_top1_idx_U=fixed_top1_idx_U,
        n_samples=multiplicity,
    )

    gate_r1 = {
        "strict_ckpt_load": bool(expected_ckpt_audit["strict_ckpt_load"]),
        "n_nonfinite_params": int(expected_ckpt_audit["n_nonfinite_params"]),
        "use_kernels": bool(model.use_kernels),
        "steering_args": dict(steering_args),
        "potentials_call_count": int(POTENTIALS_GUARD.call_count),
        "compute_frames_enabled": bool(topo["frames_audit"]["compute_frames"]),
        "u_dual_conf_max_abs_diff": float(u_dual_conf_diff["max_abs_diff_all_8"]),
        "u_dual_conf_per_field_max_abs_diff": dict(u_dual_conf_diff["per_field_max_abs_diff"]),
        "shared_feats_all_arms_invariant": True,
        "rel_pos_all_arms_invariant": bool(rel_pos_all_invariant),
        "to_keys_all_arms_exact_match": bool(to_keys_all_match),
    }
    gate_r2 = {
        "repeat_arm_key": R2_REPEAT_ARM_KEY,
        "repeat_run_key": r2_key,
        "excluded_from_20_slots": True,
        "raw_tensor_max_abs_diffs": r2_raw_diffs,
        "confidence_max_abs_diffs": r2_conf_diffs,
    }

    lock_payload: Dict[str, Any] = {
        "schema": "phase5_card3_stage1_boltz2_contact_cond_blind_lock_v2",
        "run_mode": run_mode,
        "provenance": dict(provenance_meta),
        "evidentiary_boundaries": {
            "dev_targets_exposed": 1,
            "independent_unexposed_targets": 0,
            "training_date_cutoff_verified_in_ckpt_hp": False,
            "reference_evaluated": False,
            "sealed_paths_accessed": False,
            "w_control_label": "fixed_marginal_mismatch_control_NOT_known_true_negative",
            "mirror_scope_note": "Mirror-paired single-copy assignment measures average single-copy-assignment response; NOT equivalent to 5 independent copy-symmetric OR restraints.",
            "protein_iptm_scope_note": "Boltz-2 protein_iptm reflects protein-protein interfaces only (mol_type == PROTEIN on both sides).",
        },
        "protocol_config": {
            "recycling_steps": int(recycling_steps),
            "num_sampling_steps": int(num_sampling_steps),
            "multiplicity": int(multiplicity),
            "max_parallel_samples": int(multiplicity if max_parallel_samples is None else max_parallel_samples),
            "use_kernels": False,
            "pure_fp32": True,
            "steering_args": dict(steering_args),
            "tape_base_seed": int(tape_base_seed),
            "rng_contract": dict(base_pkg["rng_contract"]),
            "msa_audit": dict(base_pkg["msa_audit"]),
            "distogram_proxy_bins": {k: v for k, v in proxy_bins.items() if k not in ("centers_f64", "mask")},
        },
        "topology": {
            "n_valid_tokens": int(topo["n_valid_tokens"]),
            "t_pad": int(topo["t_pad"]),
            "n_valid_atoms": int(topo["n_valid_atoms"]),
            "a_pad": int(topo["a_pad"]),
            "entity_lengths": {str(k): int(v) for k, v in entity_lengths.items()},
            "atom_names_sha256": topo["atom_names_sha256"],
            "valid_asym_ids": list(topo["valid_asym_ids"]),
            "method_feature_values": list(topo["method_feature_values"]),
            "method_feature_names": list(topo["method_feature_names"]),
            "frames_audit": dict(topo["frames_audit"]),
            "msa_tensor_shape": list(topo["msa_tensor_shape"]),
        },
        "shared_feats_base_shas": dict(base_shared_shas),
        "shared_feats_base_digest": shared_shas_digest(base_shared_shas),
        "diffusion_tape_audit": {
            "base_seed": int(tape.base_seed),
            "num_sampling_steps": int(tape.num_sampling_steps),
            "multiplicity": int(tape.multiplicity),
            "a_pad": int(tape.a_pad),
            "random_tr_shape": list(tape.random_tr.shape),
            "tape_6_shas": dict(tape.expected_shas),
            "tape_bundle_sha256": tape.tape_bundle_sha256,
            "expected_consumed_steps_digest": sha256_bytes(",".join(str(i) for i in range(tape.num_sampling_steps)).encode("ascii")),
            "expected_consumed_step_shas_digest": sha256_bytes("\n".join(tape.per_step_shas).encode("ascii")),
        },
        "packet_ids": pids,
        "fixed_top1_idx_U": int(fixed_top1_idx_U),
        "mismatch_w_audits": w_audits,
        "l1_distogram_readouts": l1_readouts,
        "l2_coupling_diagnostics": l2_couplings,
        "l3_slots_raw": l3_slots_raw,
        "confidence_summary_by_run": confidence_summary_by_run,
        "direct_swap_diagnostic": direct_swap_diagnostic,
        "aggregation": aggregation,
        "gate_r1": gate_r1,
        "gate_r2": gate_r2,
        "coord_bundle_audit": {
            "formal_coord_shas": {k: sha256_tensor(v) for k, v in formal_coords_dict.items()},
            "r2_repeat_coord_shas": {k: sha256_tensor(v) for k, v in r2_coords_dict.items()},
        },
        "audit_logs": {
            "trunk_runs": trunk_runs_log,
            "diffusion_runs": diffusion_runs_log,
            "confidence_runs": confidence_runs_log,
            "feature_audits": feature_audits,
        },
        "wall_seconds": round(float(time.perf_counter() - t_start), 3) if run_mode == "real_9n9c_gpu" else 0.0,
    }

    # Independent dynamic R1/R2/R3 + functional-gate verification BEFORE publishing!
    recheck = reaggregate_gates_from_lock_dict(
        lock_payload,
        expected_num_steps=num_sampling_steps,
        expected_recycling_steps=recycling_steps,
        expected_multiplicity=multiplicity,
    )
    lock_payload["independent_recheck"] = recheck
    lock_payload["technical_gates_pass"] = bool(recheck["technical_gates_pass"])
    lock_payload["stage1_blind_pass"] = bool(recheck["stage1_blind_pass"])
    lock_payload["verdict"] = str(recheck["verdict"])

    # Technical failure MUST abort publishing (leaving ONLY 0444 RUN_FAILED.json!).
    # Technically valid functional stop (`STOP_AT_BLIND_DIAGNOSTIC`) STILL publishes complete 0444 blind lock!
    if not recheck["technical_gates_pass"]:
        raise RuntimeError(
            f"TECHNICAL_GATE_FAILURE: r1={recheck['r1_errors']}, r2={recheck['r2_errors']}, r3={recheck['r3_errors']}"
        )

    publisher.stage_file(
        "stage1_9N9C_u_boltz2_blind_lock.json",
        lambda p: p.write_bytes(strict_json_dumps(lock_payload).encode("utf-8")),
    )
    publisher.stage_file(
        "stage1_9N9C_u_boltz2_raw_coords.pt",
        lambda p: torch.save(formal_coords_dict, str(p)),
    )
    publisher.stage_file(
        "r2_repeat_excluded_coords.pt",
        lambda p: torch.save(r2_coords_dict, str(p)),
    )
    # Integrated post-write round-trip verifier: `_committed` becomes True ONLY AFTER full disk readback passes!
    manifest_info = publisher.commit_0444(
        verifier_fn=lambda d: verify_published_bundle_roundtrip(
            d,
            expected_num_steps=num_sampling_steps,
            expected_recycling_steps=recycling_steps,
            expected_multiplicity=multiplicity,
        )
    )
    roundtrip = manifest_info["verification"]
    return {
        "verdict": lock_payload["verdict"],
        "technical_gates_pass": True,
        "stage1_blind_pass": lock_payload["stage1_blind_pass"],
        "manifest_info": manifest_info,
        "roundtrip": roundtrip,
        "lock_payload": lock_payload,
    }


# ---------------------------------------------------------------------------
# 9. Pure-CPU Offline Synthetic Verification Suite (`--smoke_test`)
# ---------------------------------------------------------------------------


class _SyntheticMinimalPairformer(nn.Module):
    def __init__(self, token_s: int, token_z: int) -> None:
        super().__init__()
        self.s_proj = nn.Linear(token_s + token_z, token_s)
        self.z_proj = nn.Linear(token_z, token_z)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, pair_mask: torch.Tensor, use_kernels: bool = False):
        z_mean = (z * pair_mask[..., None]).sum(dim=2) / mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        s_out = s + 0.1 * torch.tanh(self.s_proj(torch.cat([s, z_mean], dim=-1)))
        z_out = z + 0.1 * torch.tanh(self.z_proj(0.5 * (z + z.transpose(1, 2))))
        return s_out * mask[..., None], z_out * pair_mask[..., None]


class _SyntheticMinimalMSAModule(nn.Module):
    def __init__(self, token_s: int, token_z: int) -> None:
        super().__init__()
        self.proj = nn.Linear(token_s, token_z)

    def forward(self, z: torch.Tensor, s_inputs: torch.Tensor, feats: Mapping[str, torch.Tensor], use_kernels: bool = False):
        p = self.proj(s_inputs)
        return 0.05 * (p[:, :, None, :] + p[:, None, :, :])


class _SyntheticMinimalTemplateModule(nn.Module):
    def forward(self, z: torch.Tensor, feats: Mapping[str, torch.Tensor], pair_mask: torch.Tensor, use_kernels: bool = False):
        return torch.zeros_like(z)


class _SyntheticMinimalInputEmbedder(nn.Module):
    def __init__(self, token_s: int) -> None:
        super().__init__()
        self.res_enc = nn.Linear(boltz_const.num_tokens, token_s, bias=False)
        self.prof_enc = nn.Linear(boltz_const.num_tokens + 1, token_s, bias=False)

    def forward(self, feats: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rt = feats["res_type"].float()
        pr = feats["profile"].float()
        dm = feats["deletion_mean"].float().unsqueeze(-1)
        return self.res_enc(rt) + self.prof_enc(torch.cat([pr, dm], dim=-1))


class _SyntheticBoltz2Host(nn.Module):
    """Tiny CPU Boltz-2-compatible host using REAL Boltz-2 ContactConditioning, RelativePositionEncoder,
    DistogramModule, DiffusionConditioning (with real `to_keys`), AtomDiffusion, and ConfidenceModule
    (with its own independent ContactConditioning & real `compute_ptms`)!"""

    def __init__(self, *, token_s: int = 16, token_z: int = 16, atom_s: int = 16, atom_z: int = 8) -> None:
        super().__init__()
        self.use_kernels = False
        self.use_templates = True
        self.is_template_compiled = False
        self.is_msa_compiled = False
        self.is_pairformer_compiled = False
        self.bond_type_feature = True

        self.input_embedder = _SyntheticMinimalInputEmbedder(token_s)
        self.s_init = nn.Linear(token_s, token_s, bias=False)
        self.z_init_1 = nn.Linear(token_s, token_z, bias=False)
        self.z_init_2 = nn.Linear(token_s, token_z, bias=False)
        self.rel_pos = boltz_encv2.RelativePositionEncoder(token_z)
        self.token_bonds = nn.Linear(1, token_z, bias=False)
        self.token_bonds_type = nn.Embedding(len(boltz_const.bond_types) + 1, token_z)
        self.contact_conditioning = ContactConditioning(token_z=token_z, cutoff_min=4.0, cutoff_max=20.0)

        self.s_norm = nn.LayerNorm(token_s)
        self.z_norm = nn.LayerNorm(token_z)
        self.s_recycle = nn.Linear(token_s, token_s, bias=False)
        self.z_recycle = nn.Linear(token_z, token_z, bias=False)
        self.template_module = _SyntheticMinimalTemplateModule()
        self.msa_module = _SyntheticMinimalMSAModule(token_s, token_z)
        self.pairformer_module = _SyntheticMinimalPairformer(token_s, token_z)
        self.distogram_module = DistogramModule(token_z=token_z, num_bins=64, num_distograms=1)

        atom_feat_dim = 3 + 1 + boltz_const.num_elements + 4 * 64  # 388
        from boltz.model.modules.diffusion_conditioning import DiffusionConditioning
        self.diffusion_conditioning = DiffusionConditioning(
            token_s=token_s,
            token_z=token_z,
            atom_s=atom_s,
            atom_z=atom_z,
            atoms_per_window_queries=32,
            atoms_per_window_keys=128,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            atom_feature_dim=atom_feat_dim,
            conditioning_transition_layers=1,
            use_no_atom_char=False,
            use_atom_backbone_feat=False,
            use_residue_feats_atoms=False,
        )

        self.structure_module = AtomDiffusion(
            score_model_args=dict(
                token_s=token_s,
                atom_s=atom_s,
                atoms_per_window_queries=32,
                atoms_per_window_keys=128,
                sigma_data=16.0,
                dim_fourier=32,
                atom_encoder_depth=1,
                atom_encoder_heads=2,
                token_transformer_depth=1,
                token_transformer_heads=2,
                atom_decoder_depth=1,
                atom_decoder_heads=2,
                conditioning_transition_layers=1,
            ),
            num_sampling_steps=4,
            sigma_min=0.0001,
            sigma_max=160.0,
            sigma_data=16.0,
            rho=7,
            gamma_0=0.8,
            gamma_min=1.0,
            noise_scale=1.003,
            step_scale=1.5,
            coordinate_augmentation=True,
            alignment_reverse_diff=True,
            synchronize_sigmas=True,
        )

        self.confidence_module = ConfidenceModule(
            token_s=token_s,
            token_z=token_z,
            pairformer_args={
                "num_blocks": 1,
                "num_heads": 2,
                "dropout": 0.0,
                "v2": True,
                "pairwise_head_width": 8,
                "pairwise_num_heads": 2,
            },
            num_dist_bins=64,
            token_level_confidence=True,
            max_dist=22,
            add_s_to_z_prod=True,
            add_s_input_to_s=True,
            add_z_input_to_z=True,
            maximum_bond_distance=0,
            bond_type_feature=True,
            confidence_args={
                "num_plddt_bins": 50,
                "num_pde_bins": 64,
                "num_pae_bins": 64,
                "use_separate_heads": False,
            },
            conditioning_cutoff_min=4.0,
            conditioning_cutoff_max=20.0,
        )

        # Populate non-zero distinct background & contact weights (like trained boltz2_conf.ckpt!)
        with torch.no_grad():
            self.contact_conditioning.encoding_unspecified.copy_(torch.linspace(-0.4, 0.4, token_z))
            self.contact_conditioning.encoding_unselected.copy_(torch.linspace(0.5, -0.3, token_z))
            self.confidence_module.contact_conditioning.encoding_unspecified.copy_(torch.linspace(-0.35, 0.45, token_z))
            self.confidence_module.contact_conditioning.encoding_unselected.copy_(torch.linspace(0.6, -0.25, token_z))
            # Give confidence heads non-zero final weights (init.final_init_ zeros them out at construction!)
            g_init = torch.Generator(device="cpu").manual_seed(999001)
            for name, p in self.confidence_module.named_parameters():
                if float(p.abs().max().item()) == 0.0:
                    p.copy_(0.25 * torch.randn(p.shape, generator=g_init, dtype=p.dtype))
            # Give score_model output projection small non-zero weights so denoiser responds to conditioning
            for name, p in self.structure_module.named_parameters():
                if float(p.abs().max().item()) == 0.0:
                    p.copy_(0.05 * torch.randn(p.shape, generator=g_init, dtype=p.dtype))


def _expect_raises(fn: Callable[[], Any], label: str, *, redact_path: Optional[Path] = None) -> Dict[str, Any]:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if redact_path is not None:
            msg = msg.replace(str(redact_path), "<TMPDIR>")
        return {"passed_rejected": True, "label": label, "exc_type": type(exc).__name__, "exc_msg": msg[:240]}
    raise AssertionError(f"Expected exception for negative test `{label}`, but it succeeded!")


def _write_synthetic_a3m(path: Path, query_seq: str, homolog_seqs: Sequence[str] = ()) -> None:
    lines = [">query\n", f"{query_seq}\n"]
    for idx, hs in enumerate(homolog_seqs):
        lines.append(f">homolog_{idx}\n")
        lines.append(f"{hs}\n")
    path.write_text("".join(lines), encoding="utf-8")


def run_offline_cpu_smoke_test(smoke_out: Path) -> Dict[str, Any]:
    """Comprehensive §6 offline pure-CPU synthetic verification suite (UID 65534, GPU hidden, network blocked)."""
    _reject_optimized_mode()
    _require_nobody_uid()
    _verify_network_blocked()
    POTENTIALS_GUARD.verify_active_and_unused()
    _require(not torch.cuda.is_available(), "CPU smoke test MUST run with hidden GPU (CUDA_VISIBLE_DEVICES='')!")
    _require(not smoke_out.exists(), f"Refusing to overwrite existing smoke_out: {smoke_out}")

    lock_fp32_deterministic()
    seed_all_rngs(20261229)

    results: Dict[str, Any] = {}
    neg_results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="p5_c3_s1_smoke_") as tmp_str:
        tmpd = Path(tmp_str)

        # ===================================================================
        # TEST 1: Real Offline Schema/A3M/Featurizer + Dual RNG + Padding + Cell-by-Cell CC
        # ===================================================================
        # 1a. `5aa x 2 + 5nt` complex (`K=5` distinct endpoints on both sides!)
        prot5 = "AGVLI"
        rna5 = "AUGCA"
        a3m5 = tmpd / "prot5.a3m"
        _write_synthetic_a3m(a3m5, prot5, ["AGVLV", "AGILI"])
        base5 = build_boltz2_offline_base_features(
            name="syn_5x2_5",
            prot_seq=prot5,
            rna_seq=rna5,
            prot_a3m_path=a3m5,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            max_tokens=None,
            compute_frames=True,
        )
        # Prove atom padding (`A_pad > N_valid_atoms`) naturally occurs!
        _require(base5["topo"]["a_pad"] > base5["topo"]["n_valid_atoms"], "Expected A_pad > N_valid_atoms on 5x2+5 complex")

        # 1b. Dual NumPy + Torch CPU RNG determinism check!
        base5_rep = build_boltz2_offline_base_features(
            name="syn_5x2_5",
            prot_seq=prot5,
            rna_seq=rna5,
            prot_a3m_path=a3m5,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            compute_frames=True,
        )
        _require(base5["shared_shas"] == base5_rep["shared_shas"], "Dual RNG determinism failed on identical seeds!")

        base5_diff_torch = build_boltz2_offline_base_features(
            name="syn_5x2_5",
            prot_seq=prot5,
            rna_seq=rna5,
            prot_a3m_path=a3m5,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED + 77,
            compute_frames=True,
        )
        _require(
            base5["shared_shas"]["ref_pos"] != base5_diff_torch["shared_shas"]["ref_pos"],
            "Expected ref_pos to depend on Torch CPU RNG (`featurizerv2.py:1494-1500`)!",
        )

        # 1c. `4aa x 2 + 4nt` complex with explicit non-zero token padding (`N_valid=12, max_tokens=16`)
        prot4 = "AGVL"
        rna4 = "AUGC"
        a3m4 = tmpd / "prot4.a3m"
        _write_synthetic_a3m(a3m4, prot4, ["AGVI"])
        base4_pad = build_boltz2_offline_base_features(
            name="syn_4x2_4_pad",
            prot_seq=prot4,
            rna_seq=rna4,
            prot_a3m_path=a3m4,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            max_tokens=16,
            compute_frames=True,
        )
        _require(base4_pad["topo"]["n_valid_tokens"] == 12 and base4_pad["topo"]["t_pad"] == 16, "Token padding check failed")
        # Verify U and B on padded token matrix (B stays UNSELECTED on valid, exact 0 on pad!)
        _, audit_u4 = build_arm_feats_from_base(feats_U=base4_pad["feats"], base_shared_shas=base4_pad["shared_shas"], arm_kind="U", context="u4_pad")
        _, audit_b4 = build_arm_feats_from_base(feats_U=base4_pad["feats"], base_shared_shas=base4_pad["shared_shas"], arm_kind="B", context="b4_pad")

        # 1d. Compare our C_A/W_A dense matrices cell-by-cell against STOCK `Boltz2Featurizer` `force=False` output!
        pkt5_c = [
            {"entity_a": 0, "res_a": i + 1, "atom_a": "CA", "entity_b": 1, "res_b": i + 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0}
            for i in range(5)
        ]
        w5_res = build_fixed_marginal_mismatch_packet(pkt5_c, entity_lengths={0: 5, 1: 5})
        _require(w5_res["selection_method"] == "cyclic_shift" and w5_res["selected_cyclic_shift"] == 1, "Expected s=1 on K=5 distinct")
        _require(w5_res["valid_cyclic_shifts"] == [1, 2, 3, 4] and w5_res["n_total_valid_derangements"] == 44, "Expected 4 cyclic shifts and 44 derangements on K=5 distinct!")

        for label_arm, rest_list, copy_id in (
            ("C_A", w5_res["c_sorted_restraints"], 0),
            ("C_B", w5_res["c_sorted_restraints"], 1),
            ("W_A", w5_res["w_restraints"], 0),
            ("W_B", w5_res["w_restraints"], 1),
        ):
            tp = map_packet_to_single_copy_token_pairs(rest_list, prot_copy_asym_id=copy_id, rna_asym_id=2, tok_by_asym_res=base5["topo"]["tok_by_asym_res"])
            feats_ours, _ = build_arm_feats_from_base(
                feats_U=base5["feats"], base_shared_shas=base5["shared_shas"], arm_kind=label_arm, active_pairs=tp, context=f"stock_cmp_{label_arm}"
            )
            stock_cc_specs = [((copy_id, r["res_a"] - 1), (2, r["res_b"] - 1), float(r["upper_A"]), False) for r in rest_list]
            base5_stock = build_boltz2_offline_base_features(
                name=f"syn_stock_{label_arm}",
                prot_seq=prot5,
                rna_seq=rna5,
                prot_a3m_path=a3m5,
                mol_dir=BOLTZ_MOLS_DIR,
                feat_np_seed=FEAT_NP_SEED,
                feat_torch_seed=FEAT_TORCH_SEED,
                inference_contact_constraints=stock_cc_specs,
                compute_frames=True,
            )
            _require(
                torch.equal(feats_ours["contact_conditioning"], base5_stock["feats"]["contact_conditioning"]),
                f"Our `{label_arm}` contact_conditioning diverged from stock Boltz2Featurizer force=False!",
            )
            _require(
                torch.equal(feats_ours["contact_threshold"], base5_stock["feats"]["contact_threshold"]),
                f"Our `{label_arm}` contact_threshold diverged from stock Boltz2Featurizer force=False!",
            )
            _require(tuple(base5_stock["feats"]["contact_pair_index"].shape) == (1, 2, 0), "Stock force=False emitted non-empty contact_pair_index!")

        # 1e. Negative feature/input tests: missing mol pkl, missing A3M, wrong A3M query, moved pair same counts & symmetry, shared-feats mutation!
        bad_mol_dir = tmpd / "empty_mols"
        bad_mol_dir.mkdir()
        neg_results["missing_local_mol_pkl"] = _expect_raises(
            lambda: build_boltz2_offline_base_features(
                name="bad_mol", prot_seq=prot5, rna_seq=rna5, prot_a3m_path=a3m5, mol_dir=bad_mol_dir
            ),
            "missing local mol pkl fail-closed",
            redact_path=tmpd,
        )
        neg_results["missing_local_a3m"] = _expect_raises(
            lambda: build_boltz2_offline_base_features(
                name="bad_a3m", prot_seq=prot5, rna_seq=rna5, prot_a3m_path=tmpd / "nonexistent.a3m", mol_dir=BOLTZ_MOLS_DIR
            ),
            "missing local a3m fail-closed",
            redact_path=tmpd,
        )
        wrong_a3m = tmpd / "wrong_query.a3m"
        _write_synthetic_a3m(wrong_a3m, "AAAAA", ["AGVLI"])
        neg_results["wrong_a3m_query_sequence"] = _expect_raises(
            lambda: build_boltz2_offline_base_features(
                name="wrong_q", prot_seq=prot5, rna_seq=rna5, prot_a3m_path=wrong_a3m, mol_dir=BOLTZ_MOLS_DIR
            ),
            "wrong A3M query sequence fail-closed",
            redact_path=tmpd,
        )

        # Pair moved / copy swapped keeping total CONTACT=10 and exact symmetry!
        tp_ca = map_packet_to_single_copy_token_pairs(w5_res["c_sorted_restraints"], prot_copy_asym_id=0, rna_asym_id=2, tok_by_asym_res=base5["topo"]["tok_by_asym_res"])
        tp_cb = map_packet_to_single_copy_token_pairs(w5_res["c_sorted_restraints"], prot_copy_asym_id=1, rna_asym_id=2, tok_by_asym_res=base5["topo"]["tok_by_asym_res"])
        feats_cb_only, _ = build_arm_feats_from_base(feats_U=base5["feats"], base_shared_shas=base5["shared_shas"], arm_kind="C_B", active_pairs=tp_cb, context="cb_ref")
        neg_results["moved_pair_copy_swap_same_counts_and_symmetry"] = _expect_raises(
            lambda: verify_arm_feats_cell_by_cell(
                feats_arm=feats_cb_only, base_shared_shas=base5["shared_shas"], arm_kind="C_A", active_pairs=tp_ca, context="copy_swap_tamper"
            ),
            "copy-swapped contact matrix preserving count=10 and symmetry",
            redact_path=tmpd,
        )
        # In-place mutation of shared feature tensor caught immediately
        feats_mut = dict(base5["feats"])
        feats_mut["ref_pos"] = base5["feats"]["ref_pos"].clone()
        feats_mut["ref_pos"][0, 0, 0] += 0.125
        neg_results["shared_feats_inplace_mutation"] = _expect_raises(
            lambda: verify_shared_feats_unchanged(feats_mut, base5["shared_shas"], context="mut_test"),
            "shared non-constraint feature mutation caught",
            redact_path=tmpd,
        )

        # ===================================================================
        # TEST 2: `W` Mismatch Exact Combinatorics & Codex #1 §128 Fallback Case
        # ===================================================================
        # Codex #1 §128 exact example: 0-based [(0,0),(0,1),(1,0),(2,2),(3,3)] -> 1-based [(1,1),(1,2),(2,1),(3,3),(4,4)]
        codex_fb_packet = [
            {"entity_a": 0, "res_a": a + 1, "atom_a": "CA", "entity_b": 1, "res_b": b + 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0}
            for a, b in [(0, 0), (0, 1), (1, 0), (2, 2), (3, 3)]
        ]
        fb_res = build_fixed_marginal_mismatch_packet(codex_fb_packet, entity_lengths={0: 4, 1: 4})
        _require(fb_res["selection_method"] == "lexicographic_index_fallback", f"Expected fallback, got {fb_res['selection_method']}")
        _require(fb_res["valid_cyclic_shifts"] == [], f"Expected 0 valid cyclic shifts, got {fb_res['valid_cyclic_shifts']}")
        _require(fb_res["selected_pi_0based"] == [3, 4, 1, 0, 2], f"Expected pi=(3,4,1,0,2), got {fb_res['selected_pi_0based']}")

        neg_results["w_infeasible_k1"] = _expect_raises(
            lambda: build_fixed_marginal_mismatch_packet(codex_fb_packet[:1], entity_lengths={0: 4, 1: 4}),
            "W infeasible K=1",
        )
        majority_rep_pkt = [
            {"entity_a": 0, "res_a": 1, "atom_a": "CA", "entity_b": 1, "res_b": 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 1, "atom_a": "CA", "entity_b": 1, "res_b": 2, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 1, "atom_a": "CA", "entity_b": 1, "res_b": 3, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 2, "atom_a": "CA", "entity_b": 1, "res_b": 4, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
        ]
        neg_results["w_infeasible_majority_repeated_endpoint"] = _expect_raises(
            lambda: build_fixed_marginal_mismatch_packet(majority_rep_pkt, entity_lengths={0: 4, 1: 4}),
            "W infeasible majority-repeated endpoint",
        )
        dup_pkt = [codex_fb_packet[0], codex_fb_packet[0], codex_fb_packet[3]]
        neg_results["w_duplicate_collision"] = _expect_raises(
            lambda: build_fixed_marginal_mismatch_packet(dup_pkt, entity_lengths={0: 4, 1: 4}),
            "W duplicate pair collision",
        )
        oob_pkt = list(codex_fb_packet)
        oob_pkt[0] = dict(oob_pkt[0], res_a=99)
        neg_results["w_out_of_range_residue"] = _expect_raises(
            lambda: build_fixed_marginal_mismatch_packet(oob_pkt, entity_lengths={0: 4, 1: 4}),
            "W out-of-range residue index",
        )

        # ===================================================================
        # TEST 3: Stock-Parity Diffusion Tape Replay vs Stock `AtomDiffusion.sample()` & Guards
        # ===================================================================
        seed_all_rngs(20261229)
        syn_model = _SyntheticBoltz2Host(token_s=16, token_z=16, atom_s=16, atom_z=8).float().eval().requires_grad_(False)
        device_cpu = torch.device("cpu")
        steering_off = dataclasses.asdict(
            boltz_main.BoltzSteeringParams(
                fk_steering=False,
                num_particles=1,
                fk_lambda=4.0,
                fk_resampling_interval=3,
                physical_guidance_update=False,
                contact_guidance_update=False,
                num_gd_steps=0,
            )
        )

        trunk_u5 = run_boltz2_trunk_and_conditioning(
            model=syn_model,
            feats_dev=base5["feats"],
            base_shared_shas=base5["shared_shas"],
            recycling_steps=1,
            a_pad=base5["topo"]["a_pad"],
            device=device_cpu,
            context="parity_u5",
        )

        # Compare OUR tape replay vs STOCK `AtomDiffusion.sample()` under IDENTICAL CPU RNG state!
        n_steps_parity = 4
        mult_parity = 5
        parity_seed = 202699911
        tape_parity = build_diffusion_noise_tape(
            structure_module=syn_model.structure_module,
            num_sampling_steps=n_steps_parity,
            multiplicity=mult_parity,
            a_pad=base5["topo"]["a_pad"],
            base_seed=parity_seed,
        )
        _require(tuple(tape_parity.random_tr.shape) == (n_steps_parity, mult_parity, 1, 3), "random_tr must be 4-D [N, S, 1, 3]")

        ours_parity = run_tape_replay_diffusion(
            structure_module=syn_model.structure_module,
            tape=tape_parity,
            s_trunk=trunk_u5["s"],
            s_inputs=trunk_u5["s_inputs"],
            feats=base5["feats"],
            diffusion_conditioning=trunk_u5["diffusion_conditioning"],
            atom_mask=base5["feats"]["atom_pad_mask"].float(),
            steering_args=steering_off,
            num_sampling_steps=n_steps_parity,
            multiplicity=mult_parity,
            max_parallel_samples=mult_parity,
            device=device_cpu,
            record_step_trace=True,
        )

        # Wrap `preconditioned_network_forward` temporarily to record stock `AtomDiffusion.sample()` per-step inputs!
        stock_trace: List[Dict[str, Any]] = []
        orig_pnf = syn_model.structure_module.preconditioned_network_forward

        def _trace_pnf(noised_atom_coords, sigma, network_condition_kwargs):
            out = orig_pnf(noised_atom_coords, sigma, network_condition_kwargs)
            stock_trace.append({
                "t_hat": float(sigma),
                "atom_coords_noisy": noised_atom_coords.detach().cpu().clone(),
                "atom_coords_denoised": out.detach().cpu().clone(),
            })
            return out

        with _mock_patch.object(syn_model.structure_module, "preconditioned_network_forward", side_effect=_trace_pnf):
            with _IsolatedCpuRng(parity_seed):
                stock_out = syn_model.structure_module.sample(
                    atom_mask=base5["feats"]["atom_pad_mask"].float(),
                    num_sampling_steps=n_steps_parity,
                    multiplicity=mult_parity,
                    max_parallel_samples=mult_parity,
                    steering_args=steering_off,
                    s_trunk=trunk_u5["s"].float(),
                    s_inputs=trunk_u5["s_inputs"].float(),
                    feats=base5["feats"],
                    diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                )

        _require(len(stock_trace) == n_steps_parity and len(ours_parity["step_trace"]) == n_steps_parity, "Step trace count mismatch")
        max_step_t_hat_diff = max(abs(ours_parity["step_trace"][i]["t_hat"] - stock_trace[i]["t_hat"]) for i in range(n_steps_parity))
        max_step_noisy_diff = max(
            float((ours_parity["step_trace"][i]["atom_coords_noisy"] - stock_trace[i]["atom_coords_noisy"]).abs().max().item())
            for i in range(n_steps_parity)
        )
        max_step_denoised_diff = max(
            float((ours_parity["step_trace"][i]["atom_coords_denoised"] - stock_trace[i]["atom_coords_denoised"]).abs().max().item())
            for i in range(n_steps_parity)
        )
        final_coords_parity_diff = float((ours_parity["sample_atom_coords_cpu"] - stock_out["sample_atom_coords"].detach().cpu()).abs().max().item())
        _require(max_step_t_hat_diff == 0.0 and max_step_noisy_diff == 0.0 and max_step_denoised_diff == 0.0 and final_coords_parity_diff == 0.0,
                 f"Stock CPU parity failed! t_hat={max_step_t_hat_diff}, noisy={max_step_noisy_diff}, den={max_step_denoised_diff}, final={final_coords_parity_diff}")

        # Negative diffusion & tape guards: count denoiser calls to confirm pre-step-0 rejection (`0` calls!)
        pre0_calls = {"n": 0}

        def _count_pnf(*a, **kw):
            pre0_calls["n"] += 1
            return orig_pnf(*a, **kw)

        with _mock_patch.object(syn_model.structure_module, "preconditioned_network_forward", side_effect=_count_pnf):
            # Tamper each of the 6 tape tensors
            for tfield in ("sigmas", "gammas", "eps0", "random_R", "random_tr", "eps_std"):
                t_bad = copy.deepcopy(tape_parity)
                getattr(t_bad, tfield).add_(0.01)
                pre0_calls["n"] = 0
                neg_results[f"tampered_tape_{tfield}"] = _expect_raises(
                    lambda tb=t_bad: run_tape_replay_diffusion(
                        structure_module=syn_model.structure_module, tape=tb,
                        s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                        diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                        atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                        num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                    ),
                    f"tampered tape {tfield} rejected before step 0",
                )
                _require(pre0_calls["n"] == 0, f"tampered_{tfield} ran {pre0_calls['n']} denoiser calls before failing!")

            # Bad 3-D random_tr shape `[N, S, 3]` rejected before step 0
            t_bad3d = copy.deepcopy(tape_parity)
            t_bad3d.random_tr = t_bad3d.random_tr.squeeze(2)
            pre0_calls["n"] = 0
            neg_results["bad_3d_random_tr_shape"] = _expect_raises(
                lambda: run_tape_replay_diffusion(
                    structure_module=syn_model.structure_module, tape=t_bad3d,
                    s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                    diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                    atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                    num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                ),
                "bad 3D random_tr rejected before step 0",
            )
            _require(pre0_calls["n"] == 0, "bad_3d_random_tr ran denoiser calls!")

            # Steering flags enabled & non-empty contact_pair_index
            for sflag in ("contact_guidance_update", "fk_steering", "physical_guidance_update"):
                st_bad = dict(steering_off, **{sflag: True})
                pre0_calls["n"] = 0
                neg_results[f"steering_flag_{sflag}_true"] = _expect_raises(
                    lambda sb=st_bad: run_tape_replay_diffusion(
                        structure_module=syn_model.structure_module, tape=tape_parity,
                        s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                        diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                        atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=sb,
                        num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                    ),
                    f"steering {sflag}=True rejected before step 0",
                )
                _require(pre0_calls["n"] == 0, f"steering {sflag} ran denoiser calls!")

            feats_nonempty_cpi = dict(base5["feats"])
            feats_nonempty_cpi["contact_pair_index"] = torch.zeros((1, 2, 1), dtype=torch.long)
            pre0_calls["n"] = 0
            neg_results["non_empty_contact_pair_index"] = _expect_raises(
                lambda: run_tape_replay_diffusion(
                    structure_module=syn_model.structure_module, tape=tape_parity,
                    s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=feats_nonempty_cpi,
                    diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                    atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                    num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                ),
                "non-empty contact_pair_index rejected before step 0",
            )
            _require(pre0_calls["n"] == 0, "non_empty_contact_pair_index ran denoiser calls!")

        # Skipped step, swapped step order, mid-run tape mutation, and direct get_potentials trap!
        neg_results["tape_skipped_step"] = _expect_raises(
            lambda: run_tape_replay_diffusion(
                structure_module=syn_model.structure_module, tape=tape_parity,
                s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                _test_step_indices_override=[0, 1, 2],
            ),
            "skipped trailing tape step",
        )
        neg_results["tape_swapped_step_order"] = _expect_raises(
            lambda: run_tape_replay_diffusion(
                structure_module=syn_model.structure_module, tape=tape_parity,
                s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                _test_step_indices_override=[0, 2, 1, 3],
            ),
            "swapped tape step order",
        )
        t_mut = copy.deepcopy(tape_parity)
        neg_results["tape_mid_run_mutation"] = _expect_raises(
            lambda: run_tape_replay_diffusion(
                structure_module=syn_model.structure_module, tape=t_mut,
                s_trunk=trunk_u5["s"], s_inputs=trunk_u5["s_inputs"], feats=base5["feats"],
                diffusion_conditioning=trunk_u5["diffusion_conditioning"],
                atom_mask=base5["feats"]["atom_pad_mask"].float(), steering_args=steering_off,
                num_sampling_steps=n_steps_parity, multiplicity=mult_parity, max_parallel_samples=mult_parity, device=device_cpu,
                _test_pre_step_hook=lambda si, tp: tp.eps_std[2].add_(0.5) if si == 2 else None,
            ),
            "mid-run tape mutation at step 2",
        )
        # Test get_potentials trap (temporarily save/restore call_count so guard remains 0 for formal checks)
        saved_pot_cnt = POTENTIALS_GUARD.call_count
        neg_results["get_potentials_runtime_trap"] = _expect_raises(
            lambda: boltz_diffv2.get_potentials(steering_off, boltz2=True),
            "get_potentials forbidden trap",
        )
        _require(POTENTIALS_GUARD.call_count == saved_pot_cnt + 1, "Potentials guard counter did not increment!")
        POTENTIALS_GUARD.call_count = saved_pot_cnt

        # ===================================================================
        # TEST 4: Confidence Silent-Zero Interception, Whole-Batch Score, & Complete-Tuple Isolation
        # ===================================================================
        # 4a. Reproduce `compute_frames=False` silent zero fallback in REAL `ConfidenceModule` and prove pre-merge rejection!
        base5_noframes = build_boltz2_offline_base_features(
            name="syn_noframes",
            prot_seq=prot5,
            rna_seq=rna5,
            prot_a3m_path=a3m5,
            mol_dir=BOLTZ_MOLS_DIR,
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            compute_frames=False,
        )
        with torch.no_grad():
            raw_noframes = syn_model.confidence_module(
                s_inputs=trunk_u5["s_inputs"],
                s=trunk_u5["s"],
                z=trunk_u5["z"],
                x_pred=ours_parity["sample_atom_coords_cpu"][0:1],
                feats=base5_noframes["feats"],
                pred_distogram_logits=trunk_u5["pdistogram"][:, :, :, 0],
                multiplicity=1,
                run_sequentially=False,
                use_kernels=False,
            )
        # Confirm Codex #1's exact reproduction: 7 raw scalars finite, TMs 0.0, pair_chains_iptm is Tensor!
        all7_finite_noframes = all(bool(torch.isfinite(raw_noframes[k]).all().item()) for k in CONF_RAW_7_KEYS)
        pci_is_tensor_noframes = torch.is_tensor(raw_noframes["pair_chains_iptm"])
        _require(all7_finite_noframes and pci_is_tensor_noframes, "Failed to reproduce missing-frame silent-zero fallback!")
        neg_results["confidence_missing_frames_silent_zero_intercepted"] = _expect_raises(
            lambda: validate_single_sample_confidence_raw_output(raw_noframes, expected_chain_ids=[0, 1, 2], context="noframes"),
            "missing-frame silent-zero compute_ptms fallback intercepted pre-merge",
        )
        # Incomplete pair_chains_iptm dict also rejected
        bad_pci_out = dict(raw_noframes)
        bad_pci_out["pair_chains_iptm"] = {0: {0: torch.tensor([0.5])}}
        neg_results["confidence_incomplete_pair_chains_iptm"] = _expect_raises(
            lambda: validate_single_sample_confidence_raw_output(bad_pci_out, expected_chain_ids=[0, 1, 2], context="bad_pci"),
            "incomplete pair_chains_iptm dict rejected",
        )

        # 4b. Whole-batch vs per-sample `confidence_score` derivation (reproducing Codex #1's 0.10 diff!)
        plddt_t = torch.tensor([0.8, 0.8, 0.8, 0.8, 0.8], dtype=torch.float32)
        ptm_t = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
        iptm_t = torch.tensor([0.0, 0.6, 0.6, 0.6, 0.6], dtype=torch.float32)  # sample 0 is 0, batch NOT allclose 0!
        wb_score, wb_fb = derive_boltz2_confidence_score_whole_batch(plddt_t, iptm_t, ptm_t)
        per_sample_wrong_s0 = float((4.0 * 0.8 + 0.5) / 5.0)
        wb_s0 = float(wb_score[0].item())
        _require((not wb_fb) and abs(per_sample_wrong_s0 - wb_s0 - 0.10) < 1e-6, "Whole-batch vs per-sample 0.10 diff check failed!")
        # And when ALL 5 iptm are 0, whole-batch falls back to ptm
        wb_score_all0, wb_fb_all0 = derive_boltz2_confidence_score_whole_batch(plddt_t, torch.zeros(5), ptm_t)
        _require(wb_fb_all0 and abs(float(wb_score_all0[0].item()) - per_sample_wrong_s0) < 1e-6, "Whole-batch all-zero fallback failed!")
        # Verify fixed-top1 tie-break picks FIRST maximum index
        tie_scores = [0.5, 0.9, 0.9, 0.7, 0.9]
        tie_top1 = int(max(range(len(tie_scores)), key=lambda i: (tie_scores[i], -i)))
        _require(tie_top1 == 1, f"Expected first max tie-break index 1, got {tie_top1}")
        # Verify `to_keys` callable audit rejects non-partial / wrong callable
        neg_results["to_keys_tampered_callable"] = _expect_raises(
            lambda: audit_to_keys_callable(lambda x: x, a_pad=base5["topo"]["a_pad"], device=device_cpu),
            "tampered to_keys callable rejected",
            redact_path=tmpd,
        )

        # 4c. Complete-tuple SHA/provenance isolation, unauthorized mixed tuple, wrong coords, wrong swap source, non-ranking NaN/drift
        feats_ca5, audit_ca5 = build_arm_feats_from_base(feats_U=base5["feats"], base_shared_shas=base5["shared_shas"], arm_kind="C_A", active_pairs=tp_ca, context="iso_ca5")
        trunk_ca5 = run_boltz2_trunk_and_conditioning(
            model=syn_model, feats_dev=feats_ca5, base_shared_shas=base5["shared_shas"], recycling_steps=1, a_pad=base5["topo"]["a_pad"], device=device_cpu, context="iso_ca5"
        )
        reg_t = {"U": trunk_u5["tensor_shas"], R2_REPEAT_ARM_KEY: trunk_ca5["tensor_shas"], "pkt_03__C_A": trunk_ca5["tensor_shas"]}
        reg_f = {
            "U": (sha256_tensor(base5["feats"]["contact_conditioning"].long()), sha256_tensor(base5["feats"]["contact_threshold"].float())),
            R2_REPEAT_ARM_KEY: (audit_ca5["contact_conditioning_sha256"], audit_ca5["contact_threshold_sha256"]),
            "pkt_03__C_A": (audit_ca5["contact_conditioning_sha256"], audit_ca5["contact_threshold_sha256"]),
        }
        x_u5 = ours_parity["sample_atom_coords_cpu"]
        x_alt5 = x_u5 + 0.25
        reg_c = {"U": sha256_tensor(x_u5), R2_REPEAT_ARM_KEY: sha256_tensor(x_alt5)}
        iso_log: List[Dict[str, Any]] = []

        # Passing stale `feats_ca5` into `base_U_full` MUST fail!
        neg_results["conf_base_U_stale_arm_feats_leak"] = _expect_raises(
            lambda: run_validated_confidence_batch(
                confidence_module=syn_model.confidence_module,
                s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], pdistogram=trunk_u5["pdistogram"],
                feats_dev=feats_ca5, x_pred_dev=x_u5, base_shared_shas=base5["shared_shas"], expected_chain_ids=[0, 1, 2],
                call_kind="base_U_full", x_pred_source="U", trunk_source="U", feats_source="U",
                registered_trunk_shas=reg_t, registered_feats_cc_shas=reg_f, registered_coords_shas=reg_c, audit_log=iso_log,
            ),
            "stale arm feats leaked into conf_base_U_full",
        )
        # Wrong x_pred coords passed under `U` tag MUST fail!
        neg_results["conf_wrong_x_pred_coords"] = _expect_raises(
            lambda: run_validated_confidence_batch(
                confidence_module=syn_model.confidence_module,
                s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], pdistogram=trunk_u5["pdistogram"],
                feats_dev=base5["feats"], x_pred_dev=x_alt5, base_shared_shas=base5["shared_shas"], expected_chain_ids=[0, 1, 2],
                call_kind="base_U_full", x_pred_source="U", trunk_source="U", feats_source="U",
                registered_trunk_shas=reg_t, registered_feats_cc_shas=reg_f, registered_coords_shas=reg_c, audit_log=iso_log,
            ),
            "wrong x_pred coords SHA rejected",
        )
        # Unauthorized direct_swap source (`pkt_03__C_A` not in whitelist!) MUST fail!
        neg_results["conf_unauthorized_direct_swap_source"] = _expect_raises(
            lambda: run_validated_confidence_batch(
                confidence_module=syn_model.confidence_module,
                s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], pdistogram=trunk_u5["pdistogram"],
                feats_dev=feats_ca5, x_pred_dev=x_u5, base_shared_shas=base5["shared_shas"], expected_chain_ids=[0, 1, 2],
                call_kind="direct_swap", x_pred_source="U", trunk_source="U", feats_source="pkt_03__C_A",
                registered_trunk_shas=reg_t, registered_feats_cc_shas=reg_f, registered_coords_shas=reg_c, audit_log=iso_log,
            ),
            "unauthorized direct_swap source rejected",
        )
        # Non-ranking field (`complex_ipde`, `protein_iptm`) NaN rejected!
        with torch.no_grad():
            valid_one = syn_model.confidence_module(
                s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], x_pred=x_u5[0:1],
                feats=base5["feats"], pred_distogram_logits=trunk_u5["pdistogram"][:, :, :, 0],
                multiplicity=1, run_sequentially=False, use_kernels=False,
            )
        # Confirm legitimate `ligand_iptm == 0.0` on ligand-free protein-RNA complex is ACCEPTED (not falsely rejected!)
        legit_ligand_iptm_zero = bool(float(valid_one["ligand_iptm"].item()) == 0.0)
        _require(legit_ligand_iptm_zero, "Expected ligand_iptm==0.0 on ligand-free protein-RNA synthetic complex")
        _ = validate_single_sample_confidence_raw_output(valid_one, expected_chain_ids=[0, 1, 2], context="legit_zero_ok")
        for bad_nr_key in ("complex_ipde", "protein_iptm"):
            nan_out = dict(valid_one)
            nan_out[bad_nr_key] = torch.tensor([float("nan")])
            neg_results[f"conf_nonranking_nan_{bad_nr_key}"] = _expect_raises(
                lambda no=nan_out, bk=bad_nr_key: validate_single_sample_confidence_raw_output(no, expected_chain_ids=[0, 1, 2], context=f"nan_{bk}"),
                f"non-ranking field {bad_nr_key} NaN rejected",
            )

        # Verify valid whitelisted `direct_swap` detects NON-ZERO direct head effect on asymmetric synthetic input!
        c_iso_u = run_validated_confidence_batch(
            confidence_module=syn_model.confidence_module,
            s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], pdistogram=trunk_u5["pdistogram"],
            feats_dev=base5["feats"], x_pred_dev=x_u5, base_shared_shas=base5["shared_shas"], expected_chain_ids=[0, 1, 2],
            call_kind="base_U_full", x_pred_source="U", trunk_source="U", feats_source="U",
            registered_trunk_shas=reg_t, registered_feats_cc_shas=reg_f, registered_coords_shas=reg_c, audit_log=iso_log,
        )
        c_iso_swap = run_validated_confidence_batch(
            confidence_module=syn_model.confidence_module,
            s_inputs=trunk_u5["s_inputs"], s=trunk_u5["s"], z=trunk_u5["z"], pdistogram=trunk_u5["pdistogram"],
            feats_dev=feats_ca5, x_pred_dev=x_u5, base_shared_shas=base5["shared_shas"], expected_chain_ids=[0, 1, 2],
            call_kind="direct_swap", x_pred_source="U", trunk_source="U", feats_source=R2_REPEAT_ARM_KEY,
            registered_trunk_shas=reg_t, registered_feats_cc_shas=reg_f, registered_coords_shas=reg_c, audit_log=iso_log,
        )
        direct_head_shift = compute_dual_conf_max_abs_diff(c_iso_swap, c_iso_u)
        _require(direct_head_shift["max_abs_diff_all_8"] > 1e-6, f"Expected non-zero direct head shift on synthetic input, got {direct_head_shift}")

        # ===================================================================
        # TEST 5: Full End-to-End 18+1 Pipeline + 40 Confidence Batches + Disk Round-Trip
        #         (Both `STOP_AT_BLIND_DIAGNOSTIC` functional stop AND `STAGE1_BLIND_PASS`!)
        # ===================================================================
        # Build 4 distinct K=5 packets on our real `5aa x 2 + 5nt` complex
        syn_packets = {}
        shifts_4 = [(0, 1, 2, 3, 4), (1, 2, 3, 4, 0), (2, 3, 4, 0, 1), (3, 4, 0, 1, 2)]
        for pid, perm in zip(SELECTED_9N9C_OIDS, shifts_4):
            syn_packets[pid] = {
                "opaque_id": pid,
                "denom_k": 5.0,
                "restraints": [
                    {"entity_a": 0, "res_a": i + 1, "atom_a": "CA", "entity_b": 1, "res_b": perm[i] + 1, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0}
                    for i in range(5)
                ],
            }

        # 5a. Technically valid run that naturally stops (`STOP_AT_BLIND_DIAGNOSTIC`) MUST still publish full 0444 bundle!
        e2e_stop_dir = tmpd / "e2e_tech_valid_func_stop"
        with ExclusiveRunPublisher(e2e_stop_dir) as pub_stop:
            e2e_stop = execute_stage1_pipeline_core(
                publisher=pub_stop,
                model=syn_model,
                base_pkg=base5,
                packet_ids=SELECTED_9N9C_OIDS,
                packets_by_id=syn_packets,
                entity_lengths={0: 5, 1: 5},
                steering_args=steering_off,
                recycling_steps=1,
                num_sampling_steps=2,
                multiplicity=5,
                max_parallel_samples=5,
                tape_base_seed=TAPE_BASE_SEED,
                device=device_cpu,
                run_mode="synthetic_cpu_smoke",
                provenance_meta={"synthetic": True},
                expected_ckpt_audit={"strict_ckpt_load": True, "n_nonfinite_params": 0},
            )
        _require(e2e_stop["technical_gates_pass"], "E2E stop run failed technical gates!")
        _require(e2e_stop["verdict"] == "STOP_AT_BLIND_DIAGNOSTIC", f"Expected STOP_AT_BLIND_DIAGNOSTIC, got {e2e_stop['verdict']}")
        _require(e2e_stop["roundtrip"]["n_formal_coords"] == 18 and e2e_stop["roundtrip"]["n_r2_coords"] == 1, "E2E disk coord counts wrong!")

        # 5a-2. Technically INVALID run (e.g. non-finite ckpt param) MUST abort publishing & leave ONLY 0444 RUN_FAILED.json!
        e2e_tech_fail_dir = tmpd / "e2e_tech_invalid"

        def _sim_e2e_tech_fail():
            with ExclusiveRunPublisher(e2e_tech_fail_dir) as pub_tf:
                execute_stage1_pipeline_core(
                    publisher=pub_tf,
                    model=syn_model,
                    base_pkg=base5,
                    packet_ids=SELECTED_9N9C_OIDS,
                    packets_by_id=syn_packets,
                    entity_lengths={0: 5, 1: 5},
                    steering_args=steering_off,
                    recycling_steps=1,
                    num_sampling_steps=2,
                    multiplicity=5,
                    max_parallel_samples=5,
                    tape_base_seed=TAPE_BASE_SEED,
                    device=device_cpu,
                    run_mode="synthetic_cpu_smoke",
                    provenance_meta={"synthetic": True},
                    expected_ckpt_audit={"strict_ckpt_load": True, "n_nonfinite_params": 1},
                )

        neg_results["e2e_technical_invalid_aborts_publish"] = _expect_raises(
            _sim_e2e_tech_fail, "technical invalid run aborts publish and writes RUN_FAILED.json", redact_path=tmpd
        )
        e2e_tf_entries = sorted(os.listdir(str(e2e_tech_fail_dir)))
        _require(
            e2e_tf_entries == ["RUN_FAILED.json"]
            and stat.S_IMODE((e2e_tech_fail_dir / "RUN_FAILED.json").stat().st_mode) == 0o444,
            f"Technical failure run left unexpected entries: {e2e_tf_entries}",
        )

        # 5b. Negative dynamic-R1/R2/R3 tests from clean serialized lock bytes (ALL 6 prior + ALL 13 §130 counterexamples!)
        base_lock = e2e_stop["lock_payload"]
        base_lock_bytes = strict_json_dumps(base_lock).encode("utf-8")
        re_ref = reaggregate_gates_from_lock_dict(
            json.loads(base_lock_bytes), expected_num_steps=2, expected_recycling_steps=1, expected_multiplicity=5
        )
        _require(re_ref["technical_gates_pass"] and re_ref["stored_matches_reaggregated"], "Clean serialized lock recheck failed!")

        def _assert_recheck_rejects(name_tag: str, mutator: Callable[[Dict[str, Any]], None]) -> None:
            cand = json.loads(base_lock_bytes)
            mutator(cand)
            rc = reaggregate_gates_from_lock_dict(cand, expected_num_steps=2, expected_recycling_steps=1, expected_multiplicity=5)
            _require(
                (not rc["technical_gates_pass"]) and rc["verdict"] == "FAILED_TECHNICAL_INVALID",
                f"Dynamic recheck FAILED to reject `{name_tag}`: {rc}",
            )
            neg_results[f"recheck_{name_tag}"] = {
                "passed_rejected": True,
                "label": f"dynamic recheck rejects {name_tag}",
                "exc_type": "TechnicalGateRejected",
                "exc_msg": f"r1={rc['r1_errors'][:2]} r2={rc['r2_errors'][:2]} r3={rc['r3_errors'][:2]}"[:240],
            }

        # Prior 6 dynamic checks
        _assert_recheck_rejects("r2_summary_nonranking_drift", lambda d: (
            d["gate_r2"]["confidence_max_abs_diffs"]["conf_arm_full"]["per_field_max_abs_diff"].__setitem__("protein_iptm", 2e-5),
            d["gate_r2"]["confidence_max_abs_diffs"]["conf_arm_full"].__setitem__("max_abs_diff_all_8", 2e-5),
        ))
        _assert_recheck_rejects("missing_conf_batch", lambda d: d["audit_logs"]["confidence_runs"].pop())
        _assert_recheck_rejects("r2_coord_leaked_into_formal", lambda d: d["coord_bundle_audit"]["formal_coord_shas"].__setitem__(f"{R2_REPEAT_ARM_KEY}__R2_REPEAT", "0" * 64))
        _assert_recheck_rejects("wrong_direct_swap_source", lambda d: d["audit_logs"]["confidence_runs"][36].__setitem__("feats_source", "pkt_03__C_A"))
        _assert_recheck_rejects("nonzero_w_overlap_summary", lambda d: d["mismatch_w_audits"]["pkt_01"].__setitem__("overlap_count", 1))
        _assert_recheck_rejects("tampered_stored_functional_bool", lambda d: d["aggregation"]["functional_gates"].__setitem__("functional_all_pass", True))

        # ALL 13 §130 counterexamples + extra top-level/shared-feats checks
        _assert_recheck_rejects("s130_01_to_keys_invariant_false", lambda d: d["gate_r1"].__setitem__("to_keys_all_arms_exact_match", False))
        _assert_recheck_rejects("s130_02_to_keys_mismatched_probe", lambda d: d["audit_logs"]["trunk_runs"][1]["to_keys_audit"].__setitem__("probe_output_sha256", "0" * 64))
        _assert_recheck_rejects("s130_03_same_count_duplicate_diffusion", lambda d: d["audit_logs"]["diffusion_runs"].__setitem__(1, copy.deepcopy(d["audit_logs"]["diffusion_runs"][0])))
        _assert_recheck_rejects("s130_04_divergent_tape_hash", lambda d: d["audit_logs"]["diffusion_runs"][2].__setitem__("tape_bundle_sha256", "0" * 64))
        _assert_recheck_rejects("s130_05_same_count_duplicate_normal_conf", lambda d: d["audit_logs"]["confidence_runs"].__setitem__(3, copy.deepcopy(d["audit_logs"]["confidence_runs"][2])))
        _assert_recheck_rejects("s130_06_wrong_x_pred_digest", lambda d: d["audit_logs"]["confidence_runs"][4]["input_shas"].__setitem__("x_pred", "0" * 64))
        _assert_recheck_rejects("s130_07_raw_u_confidence_drift", lambda d: d["audit_logs"]["confidence_runs"][1]["scalars"]["complex_ipde"].__setitem__(0, float(d["audit_logs"]["confidence_runs"][1]["scalars"]["complex_ipde"][0]) + 0.01))
        _assert_recheck_rejects("s130_08_raw_r2_confidence_drift", lambda d: d["audit_logs"]["confidence_runs"][-1]["scalars"]["protein_iptm"].__setitem__(0, float(d["audit_logs"]["confidence_runs"][-1]["scalars"]["protein_iptm"][0]) + 0.01))
        _assert_recheck_rejects("s130_09_wrong_fixed_top1_idx_U", lambda d: d.__setitem__("fixed_top1_idx_U", (int(d["fixed_top1_idx_U"]) + 1) % 5))
        _assert_recheck_rejects("s130_10_duplicate_sample_id", lambda d: d["l3_slots_raw"]["C_A"]["pkt_01"][1].__setitem__("sample_idx", 0))
        _assert_recheck_rejects("s130_11_pooled_background_error", lambda d: d["aggregation"]["pooled"].__setitem__("mean20_B", float(d["aggregation"]["pooled"]["mean20_B"]) + 1.0))
        _assert_recheck_rejects("s130_12_over_limit_stored_clash_count", lambda d: d["aggregation"]["geom_by_role"]["C_B"].__setitem__("added_sn_pos_count", 19))
        _assert_recheck_rejects("s130_13_w_replaced_by_c_stale_summary", lambda d: d["mismatch_w_audits"]["pkt_01"].__setitem__("w_restraints", copy.deepcopy(d["mismatch_w_audits"]["pkt_01"]["c_sorted_restraints"])))
        _assert_recheck_rejects("top_level_verdict_tamper", lambda d: d.__setitem__("verdict", "STAGE1_BLIND_PASS"))
        _assert_recheck_rejects("shared_feats_digest_tamper", lambda d: d["audit_logs"]["trunk_runs"][1].__setitem__("post_trunk_shared_feats_sha_digest", "0" * 64))

        # ===================================================================
        # TEST 6: Mirror Aggregation, Exact Ties, Single-Mirror Violations, B<=1e-6, LOSO
        # ===================================================================
        def _mk_slot(loss: float, *, sample_idx: int = 0, rmsd_c0: float = 0.5, rmsd_c1: float = 0.5, rmsd_c2: float = 0.5, sn: int = 0, pr: int = 0) -> Dict[str, Any]:
            return {
                "sample_idx": int(sample_idx),
                "loss_ca_c1_C": float(loss),
                "sat_ca_c1_C": 5 if loss == 0.0 else 0,
                "loss_rep_C": float(loss),
                "sat_rep_C": 0,
                "loss_heavy_min_C": float(loss),
                "sat_heavy_min_C": 0,
                "loss_copyA_only_C": float(loss),
                "loss_copyB_only_C": float(loss),
                "geom": {
                    "sample_idx": int(sample_idx),
                    "per_chain_bb_rmsd_vs_U": {"0": float(rmsd_c0), "1": float(rmsd_c1), "2": float(rmsd_c2)},
                    "mean_chain_bb_rmsd_vs_U": float((rmsd_c0 + rmsd_c1 + rmsd_c2) / 3.0),
                    "global_valid_atom_rmsd_vs_U": 0.5,
                    "global_valid_atom_rmsd_vs_B": 0.5,
                    "sn_lt15_total": sn,
                    "sn_lt15_added_vs_U": int(sn),
                    "pr_lt15_total": pr,
                    "pr_lt15_added_vs_U": int(pr),
                },
            }

        def _mk_all_pass_slots() -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
            return {
                "U": {p: [_mk_slot(10.0, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
                "B": {p: [_mk_slot(10.0, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
                "C_A": {p: [_mk_slot(6.0, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
                "C_B": {p: [_mk_slot(6.0, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
                "W_A": {p: [_mk_slot(9.5, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
                "W_B": {p: [_mk_slot(9.5, sample_idx=si) for si in range(5)] for p in SELECTED_9N9C_OIDS},
            }

        # 6a. Clean pass
        agg_pass = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=_mk_all_pass_slots(), fixed_top1_idx_U=0)
        _require(agg_pass["functional_gates"]["functional_all_pass"], "Clean passing fixture failed!")

        # 6b. Cherry-picking `min(C_A, C_B)` rejected: C_A=2.0, C_B=18.0 -> equal-weight mirror mean = 10.0 == B -> MUST fail!
        s_cherry = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_cherry["C_A"][p] = [_mk_slot(2.0, sample_idx=si) for si in range(5)]
            s_cherry["C_B"][p] = [_mk_slot(18.0, sample_idx=si) for si in range(5)]
        agg_cherry = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_cherry, fixed_top1_idx_U=0)
        _require(abs(agg_cherry["pooled"]["mean20_C_mirror_mean"] - 10.0) < 1e-12, "Equal-weight mirror mean wrong!")
        _require(agg_cherry["pooled"]["wins_C_lt_B_of_4"] == 0, "Exact tie C==B must NOT count as a win!")
        _require(not agg_cherry["functional_gates"]["gate_coupling_C_vs_B"], "Cherry-pick C_A/C_B must fail!")

        # 6c. Exact ties on 2 packets with B and W -> only 2/4 wins < 3 -> MUST fail!
        s_tie = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS[:2]:
            s_tie["C_A"][p] = [_mk_slot(10.0, sample_idx=si) for si in range(5)]
            s_tie["C_B"][p] = [_mk_slot(10.0, sample_idx=si) for si in range(5)]
            s_tie["W_A"][p] = [_mk_slot(10.0, sample_idx=si) for si in range(5)]
            s_tie["W_B"][p] = [_mk_slot(10.0, sample_idx=si) for si in range(5)]
        agg_tie = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_tie, fixed_top1_idx_U=0)
        _require(agg_tie["pooled"]["wins_C_lt_B_of_4"] == 2 and agg_tie["pooled"]["wins_C_lt_W_of_4"] == 2, "Ties counted as wins!")
        _require((not agg_tie["functional_gates"]["gate_coupling_C_vs_B"]) and (not agg_tie["functional_gates"]["gate_specificity_C_vs_W"]), "Tie case must fail!")

        # 6d. Single-mirror C_B fold violation (`C_A` passes, `C_B` worst_chain=3.2 > 3.0) -> MUST fail!
        s_cb_fold = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_cb_fold["C_B"][p] = [_mk_slot(6.0, sample_idx=si, rmsd_c0=0.5, rmsd_c1=0.5, rmsd_c2=3.2) for si in range(5)]
        agg_cb_fold = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_cb_fold, fixed_top1_idx_U=0)
        _require(agg_cb_fold["geom_by_role"]["C_A"]["fold_pass"] and (not agg_cb_fold["geom_by_role"]["C_B"]["fold_pass"]), "C_B fold check wrong")
        _require(not agg_cb_fold["functional_gates"]["gate_fold_both_mirrors"], "Single-mirror C_B fold violation must fail!")

        # 6e. Single-mirror C_B clash pos_count violation (`11/20 > 10`) -> MUST fail!
        s_cb_clash = _mk_all_pass_slots()
        cnt_set = 0
        for p in SELECTED_9N9C_OIDS:
            for si in range(5):
                if cnt_set < 11:
                    s_cb_clash["C_B"][p][si] = _mk_slot(6.0, sample_idx=si, sn=1)
                    cnt_set += 1
        agg_cb_clash = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_cb_clash, fixed_top1_idx_U=0)
        _require(agg_cb_clash["geom_by_role"]["C_B"]["added_sn_pos_count"] == 11, "pos_count must be integer 11")
        _require(agg_cb_clash["geom_by_role"]["C_A"]["clash_pass"] and (not agg_cb_clash["geom_by_role"]["C_B"]["clash_pass"]), "C_B clash check wrong")
        _require(not agg_cb_clash["functional_gates"]["gate_clash_both_mirrors"], "Single-mirror C_B clash pos_count=11 must fail!")

        # 6f. B explains entire drop (`U=10, B=6, C=6`) -> MUST fail!
        s_bg_only = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_bg_only["B"][p] = [_mk_slot(6.0, sample_idx=si) for si in range(5)]
        agg_bg_only = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_bg_only, fixed_top1_idx_U=0)
        _require(not agg_bg_only["functional_gates"]["gate_coupling_C_vs_B"], "B-explains-all case must fail C vs B!")

        # 6g. W matches C (`W=6, C=6`) -> MUST fail!
        s_w_match = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_w_match["W_A"][p] = [_mk_slot(6.0, sample_idx=si) for si in range(5)]
            s_w_match["W_B"][p] = [_mk_slot(6.0, sample_idx=si) for si in range(5)]
        agg_w_match = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_w_match, fixed_top1_idx_U=0)
        _require(not agg_w_match["functional_gates"]["gate_specificity_C_vs_W"], "W==C case must fail C vs W!")

        # 6h. `mean20(B) <= 1e-6` fail-closed + `null` / `defined=false`!
        s_zero_b = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_zero_b["B"][p] = [_mk_slot(0.0, sample_idx=si) for si in range(5)]
            s_zero_b["C_A"][p] = [_mk_slot(0.0, sample_idx=si) for si in range(5)]
            s_zero_b["C_B"][p] = [_mk_slot(0.0, sample_idx=si) for si in range(5)]
        agg_zero_b = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_zero_b, fixed_top1_idx_U=0)
        _require(
            agg_zero_b["pooled"]["rel_drop_C_vs_B"] is None
            and (not agg_zero_b["pooled"]["rel_drop_C_vs_B_defined"])
            and (not agg_zero_b["functional_gates"]["gate_coupling_C_vs_B"]),
            "B<=1e-6 fail-closed & null/defined=false failed!",
        )

        # 6i. Synchronized LOSO drops same noise index `s=0` across ALL 4 packets & BOTH mirrors!
        s_loso = _mk_all_pass_slots()
        for p in SELECTED_9N9C_OIDS:
            s_loso["C_A"][p][0] = _mk_slot(0.0, sample_idx=0)
            s_loso["C_B"][p][0] = _mk_slot(0.0, sample_idx=0)
            for si in range(1, 5):
                s_loso["C_A"][p][si] = _mk_slot(10.0, sample_idx=si)
                s_loso["C_B"][p][si] = _mk_slot(10.0, sample_idx=si)
        agg_loso = aggregate_stage1_metrics_and_gates(packet_ids=SELECTED_9N9C_OIDS, l3_slots=s_loso, fixed_top1_idx_U=0)
        _require(abs(agg_loso["leave_one_sample_out"][0]["mean16_C"] - 10.0) < 1e-12, "LOSO dropping s=0 did not drop across all packets & mirrors!")
        _require(abs(agg_loso["leave_one_sample_out"][1]["mean16_C"] - 7.5) < 1e-12, "LOSO dropping s=1 mismatch!")

        # ===================================================================
        # TEST 7: All 4 `ExclusiveRunPublisher` Rollback Fault Modes + Overwrite Rejection
        # ===================================================================
        # Mode 1: existing out_dir overwrite rejected
        exist_dir = tmpd / "already_exists"
        exist_dir.mkdir()
        neg_results["publisher_overwrite_existing_dir"] = _expect_raises(
            lambda: ExclusiveRunPublisher(exist_dir).__enter__(),
            "overwrite existing out_dir rejected",
            redact_path=tmpd,
        )

        # Mode 2: exception during staging -> exact `["RUN_FAILED.json"]` (0444)
        pub_stage_fail = tmpd / "pub_stage_fail"

        def _sim_stage_fail():
            with ExclusiveRunPublisher(pub_stage_fail) as pub:
                pub.stage_file("a.txt", lambda p: p.write_text("hello\n"))
                raise RuntimeError("simulated_stage_crash")

        neg_results["publisher_fault_during_stage"] = _expect_raises(_sim_stage_fail, "rollback during staging", redact_path=tmpd)
        entries_stage = sorted(os.listdir(str(pub_stage_fail)))
        _require(entries_stage == ["RUN_FAILED.json"] and stat.S_IMODE((pub_stage_fail / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Stage rollback left {entries_stage}")

        # Mode 3: mid-commit failure after first file already moved & chmodded 0444!
        pub_mid_fail = tmpd / "pub_mid_commit_fail"
        orig_replace = os.replace
        call_n = {"n": 0}

        def _fail_second_replace(src, dst):
            call_n["n"] += 1
            if call_n["n"] == 2:
                raise OSError("simulated_second_replace_fail")
            return orig_replace(src, dst)

        def _sim_mid_commit():
            with _mock_patch("os.replace", side_effect=_fail_second_replace):
                with ExclusiveRunPublisher(pub_mid_fail) as pub:
                    pub.stage_file("f1.pt", lambda p: p.write_text("c1\n"))
                    pub.stage_file("f2.json", lambda p: p.write_text("{}\n"))
                    pub.commit_0444()

        neg_results["publisher_fault_mid_commit_replace"] = _expect_raises(_sim_mid_commit, "rollback mid-commit replace", redact_path=tmpd)
        entries_mid = sorted(os.listdir(str(pub_mid_fail)))
        _require(entries_mid == ["RUN_FAILED.json"] and stat.S_IMODE((pub_mid_fail / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Mid-commit rollback left {entries_mid}")

        # Mode 4: persistent `os.chmod` failure on `PUBLISH_MANIFEST.json` (must STILL unlink manifest & leave ONLY 0444 RUN_FAILED.json!)
        pub_mfail = tmpd / "pub_manifest_chmod_fail"
        orig_chmod = os.chmod

        def _chmod_fail_manifest(path_arg, mode_arg, *a, **kw):
            if str(path_arg).endswith("PUBLISH_MANIFEST.json"):
                raise OSError("simulated_persistent_manifest_chmod_failure")
            return orig_chmod(path_arg, mode_arg, *a, **kw)

        def _sim_manifest_chmod_fail():
            with _mock_patch("os.chmod", side_effect=_chmod_fail_manifest):
                with ExclusiveRunPublisher(pub_mfail) as pub:
                    pub.stage_file("stage1_9N9C_u_boltz2_raw_coords.pt", lambda p: p.write_text("c1\n"))
                    pub.stage_file("stage1_9N9C_u_boltz2_blind_lock.json", lambda p: p.write_text("{}\n"))
                    pub.commit_0444()

        neg_results["publisher_fault_persistent_manifest_chmod"] = _expect_raises(_sim_manifest_chmod_fail, "rollback persistent manifest chmod failure", redact_path=tmpd)
        entries_mfail = sorted(os.listdir(str(pub_mfail)))
        _require(entries_mfail == ["RUN_FAILED.json"] and stat.S_IMODE((pub_mfail / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Manifest chmod rollback left {entries_mfail}")

        # Mode 5: uncommitted exit without calling commit_0444()
        pub_uncomm = tmpd / "pub_uncommitted"
        with ExclusiveRunPublisher(pub_uncomm) as pub:
            pub.stage_file("x.txt", lambda p: p.write_text("abc\n"))
        entries_uncomm = sorted(os.listdir(str(pub_uncomm)))
        _require(entries_uncomm == ["RUN_FAILED.json"] and stat.S_IMODE((pub_uncomm / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Uncommitted exit left {entries_uncomm}")

        # Mode 6 (§130 Issue I): integrated readback failure (wrong expected step count 3 vs 2) MUST roll back ALL 4 files!
        captured_payloads = {
            fn: (e2e_stop_dir / fn).read_bytes()
            for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")
        }
        pub_rb_steps = tmpd / "pub_readback_wrong_steps"

        def _sim_rb_wrong_steps():
            with ExclusiveRunPublisher(pub_rb_steps) as pub:
                for fn, b in captured_payloads.items():
                    pub.stage_file(fn, lambda p, data=b: p.write_bytes(data))
                pub.commit_0444(
                    verifier_fn=lambda d: verify_published_bundle_roundtrip(
                        d, expected_num_steps=3, expected_recycling_steps=1, expected_multiplicity=5
                    )
                )

        neg_results["publisher_readback_wrong_steps_rollback"] = _expect_raises(_sim_rb_wrong_steps, "readback wrong steps rolls back all 4 files", redact_path=tmpd)
        entries_rb_steps = sorted(os.listdir(str(pub_rb_steps)))
        _require(entries_rb_steps == ["RUN_FAILED.json"] and stat.S_IMODE((pub_rb_steps / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Readback wrong steps left {entries_rb_steps}")

        # Mode 7 (§130 Issue I): simulated disk I/O read fault during integrated readback -> ONLY RUN_FAILED.json!
        pub_rb_io = tmpd / "pub_readback_io_fault"

        def _sim_rb_io():
            with ExclusiveRunPublisher(pub_rb_io) as pub:
                for fn, b in captured_payloads.items():
                    pub.stage_file(fn, lambda p, data=b: p.write_bytes(data))
                pub.commit_0444(verifier_fn=lambda d: (_ for _ in ()).throw(OSError("simulated_disk_read_io_fault")))

        neg_results["publisher_readback_io_fault_rollback"] = _expect_raises(_sim_rb_io, "readback IO fault rolls back all 4 files", redact_path=tmpd)
        entries_rb_io = sorted(os.listdir(str(pub_rb_io)))
        _require(entries_rb_io == ["RUN_FAILED.json"] and stat.S_IMODE((pub_rb_io / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Readback IO fault left {entries_rb_io}")

        # Mode 8 (§130 Issue I): manifest missing one payload record -> rejected by verify_published_bundle_roundtrip!
        pub_rb_miss_man = tmpd / "pub_readback_manifest_missing_entry"

        def _sim_rb_manifest_missing():
            with ExclusiveRunPublisher(pub_rb_miss_man) as pub:
                for fn, b in captured_payloads.items():
                    pub.stage_file(fn, lambda p, data=b: p.write_bytes(data))

                def _tamper_man_and_verify(d: Path):
                    mp = d / "PUBLISH_MANIFEST.json"
                    mdata = json.loads(mp.read_text(encoding="utf-8"))
                    del mdata["files"]["r2_repeat_excluded_coords.pt"]
                    os.chmod(str(mp), 0o600)
                    mp.write_bytes(strict_json_dumps(mdata).encode("utf-8"))
                    os.chmod(str(mp), 0o444)
                    return verify_published_bundle_roundtrip(d, expected_num_steps=2, expected_recycling_steps=1, expected_multiplicity=5)

                pub.commit_0444(verifier_fn=_tamper_man_and_verify)

        neg_results["publisher_readback_manifest_missing_record_rollback"] = _expect_raises(
            _sim_rb_manifest_missing, "manifest missing file record rolls back all 4 files", redact_path=tmpd
        )
        entries_rb_man = sorted(os.listdir(str(pub_rb_miss_man)))
        _require(entries_rb_man == ["RUN_FAILED.json"] and stat.S_IMODE((pub_rb_miss_man / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Manifest missing record left {entries_rb_man}")

        # Mode 9 (§130 Issue I): disk R2 coordinate tampered (+1e-3) caught directly from loaded .pt tensors & rolled back!
        pub_rb_r2_tamp = tmpd / "pub_readback_r2_disk_coord_tamper"

        def _sim_rb_r2_coord_tamper():
            r2_obj = torch.load(e2e_stop_dir / "r2_repeat_excluded_coords.pt", map_location="cpu", weights_only=True)
            r2_k = f"{R2_REPEAT_ARM_KEY}__R2_REPEAT"
            r2_obj[r2_k] = r2_obj[r2_k] + 1e-3
            lock_tamp = json.loads(captured_payloads["stage1_9N9C_u_boltz2_blind_lock.json"])
            new_r2_sha = sha256_tensor(r2_obj[r2_k])
            lock_tamp["coord_bundle_audit"]["r2_repeat_coord_shas"][r2_k] = new_r2_sha
            lock_tamp["audit_logs"]["diffusion_runs"][-1]["coords_sha256"] = new_r2_sha
            lock_tamp["audit_logs"]["confidence_runs"][-2]["input_shas"]["x_pred"] = new_r2_sha
            lock_tamp["audit_logs"]["confidence_runs"][-1]["input_shas"]["x_pred"] = new_r2_sha
            with ExclusiveRunPublisher(pub_rb_r2_tamp) as pub:
                pub.stage_file("stage1_9N9C_u_boltz2_blind_lock.json", lambda p: p.write_bytes(strict_json_dumps(lock_tamp).encode("utf-8")))
                pub.stage_file("stage1_9N9C_u_boltz2_raw_coords.pt", lambda p: p.write_bytes(captured_payloads["stage1_9N9C_u_boltz2_raw_coords.pt"]))
                pub.stage_file("r2_repeat_excluded_coords.pt", lambda p: torch.save(r2_obj, str(p)))
                pub.commit_0444(
                    verifier_fn=lambda d: verify_published_bundle_roundtrip(
                        d, expected_num_steps=2, expected_recycling_steps=1, expected_multiplicity=5
                    )
                )

        neg_results["publisher_readback_r2_disk_coord_diff_rollback"] = _expect_raises(
            _sim_rb_r2_coord_tamper, "disk R2 x_raw drift caught directly from .pt tensors & rolled back", redact_path=tmpd
        )
        entries_rb_r2 = sorted(os.listdir(str(pub_rb_r2_tamp)))
        _require(entries_rb_r2 == ["RUN_FAILED.json"] and stat.S_IMODE((pub_rb_r2_tamp / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Disk R2 tamper left {entries_rb_r2}")

        # Mode 10 (§130 Issue I): `__enter__` mid-init failure AFTER `os.mkdir(out_dir)` cleans up & writes RUN_FAILED.json!
        pub_mid_init = tmpd / "pub_mid_init_fail"
        orig_mkdir = os.mkdir
        mk_cnt = {"n": 0}

        def _fail_second_mkdir(path_arg, mode_arg=0o777):
            mk_cnt["n"] += 1
            if mk_cnt["n"] == 2:
                raise OSError("simulated_staging_mkdir_fail")
            return orig_mkdir(path_arg, mode_arg)

        def _sim_mid_init():
            with _mock_patch("os.mkdir", side_effect=_fail_second_mkdir):
                with ExclusiveRunPublisher(pub_mid_init):
                    pass

        neg_results["publisher_enter_mid_init_cleanup"] = _expect_raises(_sim_mid_init, "mid-init __enter__ cleanup writes RUN_FAILED.json", redact_path=tmpd)
        entries_mid_init = sorted(os.listdir(str(pub_mid_init)))
        _require(entries_mid_init == ["RUN_FAILED.json"] and stat.S_IMODE((pub_mid_init / "RUN_FAILED.json").stat().st_mode) == 0o444, f"Mid-init fail left {entries_mid_init}")

        # ===================================================================
        # Assemble Deterministic Byte-Identical Smoke Summary Report
        # ===================================================================
        results = {
            "schema": "phase5_card3_stage1_boltz2_cpu_smoke_v2",
            "STAGE1_OFFLINE_CPU_SMOKE_PASS": True,
            "uid": int(os.getuid()),
            "cuda_available": bool(torch.cuda.is_available()),
            "network_hard_blocked": True,
            "potentials_guard_call_count": int(POTENTIALS_GUARD.call_count),
            "scope_guarantees": {
                "gpu_used": False,
                "network_used": False,
                "real_boltz2_ckpt_loaded": False,
                "real_9n9c_target_or_msa_read": False,
                "sealed_paths_referenced_or_probed": False,
                "reference_evaluated": False,
            },
            "runtime_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "boltz": getattr(boltz, "__version__", "2.2.1"),
            },
            "prelock_v2_sha256": sha256_file(PRELOCK_V2_PATH),
            "runner_sha256": sha256_file(Path(__file__)),
            "test1_offline_featurizer_and_padding": {
                "complex_5x2_5_valid_tokens": int(base5["topo"]["n_valid_tokens"]),
                "complex_5x2_5_valid_atoms": int(base5["topo"]["n_valid_atoms"]),
                "complex_5x2_5_a_pad": int(base5["topo"]["a_pad"]),
                "complex_5x2_5_frames_audit": base5["topo"]["frames_audit"],
                "dual_rng_same_seed_exact_match": True,
                "dual_rng_diff_torch_seed_changed_ref_pos": True,
                "complex_4x2_4_padded_valid_tokens": int(base4_pad["topo"]["n_valid_tokens"]),
                "complex_4x2_4_padded_t_pad": int(base4_pad["topo"]["t_pad"]),
                "padded_U_counts": audit_u4["class_counts_valid"],
                "padded_B_counts": audit_b4["class_counts_valid"],
                "stock_force_false_exact_cell_parity_all_4_arms": True,
            },
            "test2_mismatch_w_combinatorics": {
                "k5_distinct_selection_method": w5_res["selection_method"],
                "k5_distinct_selected_shift": w5_res["selected_cyclic_shift"],
                "k5_distinct_valid_cyclic_shifts": w5_res["valid_cyclic_shifts"],
                "k5_distinct_n_total_valid_derangements": w5_res["n_total_valid_derangements"],
                "codex128_fallback_selection_method": fb_res["selection_method"],
                "codex128_fallback_valid_cyclic_shifts": fb_res["valid_cyclic_shifts"],
                "codex128_fallback_selected_pi_0based": fb_res["selected_pi_0based"],
            },
            "test3_stock_diffusion_cpu_parity": {
                "num_sampling_steps": n_steps_parity,
                "multiplicity": mult_parity,
                "random_tr_shape": list(tape_parity.random_tr.shape),
                "max_step_t_hat_diff": float(max_step_t_hat_diff),
                "max_step_atom_coords_noisy_diff": float(max_step_noisy_diff),
                "max_step_atom_coords_denoised_diff": float(max_step_denoised_diff),
                "final_sample_atom_coords_diff": float(final_coords_parity_diff),
                "all_pre_step0_negative_tests_zero_denoiser_calls": True,
            },
            "test4_confidence_guards_and_isolation": {
                "noframes_7_scalars_finite_reproduced": bool(all7_finite_noframes),
                "noframes_pair_chains_iptm_tensor_reproduced": bool(pci_is_tensor_noframes),
                "legitimate_ligand_iptm_zero_accepted": bool(legit_ligand_iptm_zero),
                "whole_batch_vs_per_sample_diff_s0": round(float(per_sample_wrong_s0 - wb_s0), 6),
                "whole_batch_all_zero_fallback_verified": True,
                "u_fixed_top1_tie_break_first_max_verified": True,
                "asymmetric_direct_swap_max_abs_diff_all_8": float(direct_head_shift["max_abs_diff_all_8"]),
                "asymmetric_direct_swap_nonzero_detected": bool(direct_head_shift["max_abs_diff_all_8"] > 1e-6),
            },
            "test5_e2e_18plus1_and_disk_roundtrip": {
                "verdict_tech_valid_func_stop": e2e_stop["verdict"],
                "technical_gates_pass": bool(e2e_stop["technical_gates_pass"]),
                "published_entries": e2e_stop["roundtrip"]["entries"],
                "tech_invalid_aborted_entries": e2e_tf_entries,
                "n_formal_coords": e2e_stop["roundtrip"]["n_formal_coords"],
                "n_r2_coords": e2e_stop["roundtrip"]["n_r2_coords"],
                "coord_shape": e2e_stop["roundtrip"]["coord_shape"],
                "disk_r2_x_raw_max_abs_diff": e2e_stop["roundtrip"]["disk_r2_x_raw_max_abs_diff"],
                "total_trunk_runs": len(base_lock["audit_logs"]["trunk_runs"]),
                "total_recycle_cycles": sum(r["n_recycle_cycles"] for r in base_lock["audit_logs"]["trunk_runs"]),
                "total_diffusion_runs": len(base_lock["audit_logs"]["diffusion_runs"]),
                "total_conf_logical_batches": len(base_lock["audit_logs"]["confidence_runs"]),
                "total_conf_sequential_b1_calls": sum(c["n_sequential_b1_calls"] for c in base_lock["audit_logs"]["confidence_runs"]),
                "total_conf_scalars": sum(c["n_scalars"] for c in base_lock["audit_logs"]["confidence_runs"]),
                "dynamic_r1_r2_r3_all_21_tamper_checks_caught": True,
            },
            "test6_mirror_gates_ties_and_loso": {
                "clean_pass_verified": True,
                "cherry_pick_rejected": True,
                "exact_ties_not_counted_as_wins": True,
                "single_mirror_cb_fold_violation_failed": True,
                "single_mirror_cb_clash_pos_count_11_failed": True,
                "bg_explains_all_failed": True,
                "w_matches_c_failed": True,
                "b_le_1e6_fail_closed_null_defined_false": True,
                "synchronized_loso_verified": True,
            },
            "test7_publisher_rollback_exact_entries": {
                "stage_fail": entries_stage,
                "mid_commit_replace_fail": entries_mid,
                "persistent_manifest_chmod_fail": entries_mfail,
                "uncommitted_exit": entries_uncomm,
                "readback_wrong_steps_fail": entries_rb_steps,
                "readback_io_fault_fail": entries_rb_io,
                "readback_manifest_missing_record_fail": entries_rb_man,
                "readback_r2_disk_coord_tamper_fail": entries_rb_r2,
                "enter_mid_init_fail": entries_mid_init,
            },
            "negative_tests_summary": {
                "n_negative_tests_passed": len(neg_results),
                "cases": neg_results,
            },
        }

    payload_bytes = strict_json_dumps(results).encode("utf-8")
    write_exclusive_file_bytes(smoke_out, payload_bytes)
    os.chmod(str(smoke_out), 0o444)
    return results


# ---------------------------------------------------------------------------
# 10. Real Single-Target 9N9C GPU Blind Execution (UNEXECUTED UNTIL §130 SIGN-OFF!)
# ---------------------------------------------------------------------------


def run_real_9n9c_gpu_blind_lock(out_dir: Path) -> Dict[str, Any]:
    """Single-target blind `9N9C set u` H800 run (`nobody`, `UID 65534`, atomic exclusive 0444 publish).

    Strictly gated behind explicit CLI `--run_9n9c_gpu`; NEVER invoked during `--smoke_test`.
    Claims `ExclusiveRunPublisher(out_dir)` FIRST (rejecting existing dirs untouched) and wraps ALL
    input/anchor/manifest/A3M checks inside it so any failure archives `0444 RUN_FAILED.json`.
    Stops strictly at blind lock or `RUN_FAILED.json` — ZERO reference evaluation, ZERO sealed paths.
    """
    _reject_optimized_mode()
    _require_nobody_uid()
    _verify_network_blocked()
    POTENTIALS_GUARD.verify_active_and_unused()
    _require(torch.cuda.is_available(), "CUDA GPU required for --run_9n9c_gpu")

    lock_fp32_deterministic()
    seed_all_rngs(FEAT_NP_SEED)

    with ExclusiveRunPublisher(out_dir) as publisher:
        # Verify ONLY approved blind anchors & independently frozen manifest SHAs (ZERO sealed-dir probing!)
        m_d0_path = ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json"
        m_p5_path = P5D / "blind_workspace/phase5_blind_manifest.json"
        anchor_checks = [
            ("prelock_v2_sha256", PRELOCK_V2_PATH),
            ("boltz2_conf_ckpt_sha256", BOLTZ2_CONF_CKPT),
            ("blind_inputs_manifest_v2_sha256", m_d0_path),
            ("phase5_blind_manifest_sha256", m_p5_path),
            ("blind_packets_sha256", C2B / "blind_packets" / "9N9C_blind_packets.json"),
            ("ops_sha256", C2B / "sparse_dist_ops.py"),
            ("local_em_ops_sha256", C2A / "local_em_ops.py"),
        ]
        for ak, ap in anchor_checks:
            _require(ap.exists() and sha256_file(ap) == EXPECTED_REAL_ANCHORS[ak], f"Anchor SHA mismatch: {ak} ({ap})")

        # Load 9N9C sequences & protein A3M strictly from SHA-verified blind manifests
        m_d0 = json.loads(m_d0_path.read_text(encoding="utf-8"))["targets"]
        m_p5 = json.loads(m_p5_path.read_text(encoding="utf-8"))["targets"]
        rec = {**m_d0, **m_p5}["9N9C"]
        seqs = rec["sequences"]
        _require(len(seqs) == 2, f"Expected 2 entities in 9N9C manifest, got {len(seqs)}")
        ent0, ent1 = seqs[0], seqs[1]
        _require(ent0["entity_type"] == "proteinChain" and int(ent0["count"]) == 2 and len(ent0["sequence"]) == EXPECTED_REAL_ANCHORS["prot_len_9n9c"], "9N9C entity 0 mismatch")
        _require(ent1["entity_type"] == "rnaSequence" and int(ent1["count"]) == 1 and len(ent1["sequence"]) == EXPECTED_REAL_ANCHORS["rna_len_9n9c"], "9N9C entity 1 mismatch")
        prot_seq = str(ent0["sequence"])
        rna_seq = str(ent1["sequence"])
        prot_seq_sha256 = sha256_bytes(prot_seq.encode("ascii"))
        rna_seq_sha256 = sha256_bytes(rna_seq.encode("ascii"))
        _require(prot_seq_sha256.startswith(EXPECTED_REAL_ANCHORS["prot_seq_sha256_prefix_9n9c"]), f"9N9C protein seq SHA mismatch: {prot_seq_sha256}")
        _require(rna_seq_sha256.startswith(EXPECTED_REAL_ANCHORS["rna_seq_sha256_prefix_9n9c"]), f"9N9C RNA seq SHA mismatch: {rna_seq_sha256}")

        # Confine A3M path strictly to approved blind directory BEFORE opening/reading
        approved_blind_root = (ROOT / "RFM_rnp_exec").resolve()
        p_msa_raw = Path(ent0["unpairedMsaPath"])
        prot_a3m_path = ((p_msa_raw / "non_pairing.a3m") if p_msa_raw.is_dir() else p_msa_raw).resolve()
        _require(
            approved_blind_root in prot_a3m_path.parents and "sealed" not in prot_a3m_path.as_posix().lower(),
            f"A3M path outside approved blind workspace: {prot_a3m_path}",
        )
        _require(sha256_file(prot_a3m_path) == EXPECTED_REAL_ANCHORS["msa_9n9c_a3m_sha256"], f"9N9C A3M SHA mismatch: {prot_a3m_path}")

        blind_pkts = json.loads((C2B / "blind_packets" / "9N9C_blind_packets.json").read_text(encoding="utf-8"))["packets"]
        packets_by_id = {pid: blind_pkts[pid] for pid in SELECTED_9N9C_OIDS}

        base_pkg = build_boltz2_offline_base_features(
            name="9N9C_stage1_u",
            prot_seq=prot_seq,
            rna_seq=rna_seq,
            prot_a3m_path=prot_a3m_path,
            mol_dir=BOLTZ_MOLS_DIR,
            expected_a3m_sha256=EXPECTED_REAL_ANCHORS["msa_9n9c_a3m_sha256"],
            feat_np_seed=FEAT_NP_SEED,
            feat_torch_seed=FEAT_TORCH_SEED,
            max_tokens=None,
            max_atoms=None,
            a3m_parse_max_seqs=A3M_PARSE_MAX_SEQS,
            featurizer_max_seqs=FEATURIZER_MAX_SEQS,
            compute_frames=True,
        )
        _require(int(base_pkg["topo"]["n_valid_tokens"]) == EXPECTED_REAL_ANCHORS["n_tokens_9n9c"], "9N9C valid token count mismatch!")

        # Explicit Boltz-2 offline checkpoint load (`boltz/main.py:1314-1328`)
        diffusion_params = boltz_main.Boltz2DiffusionParams()
        pairformer_args = boltz_main.PairformerArgsV2()
        msa_args = boltz_main.MSAModuleArgs()
        steering_params = boltz_main.BoltzSteeringParams(
            fk_steering=False,
            num_particles=1,
            fk_lambda=4.0,
            fk_resampling_interval=3,
            physical_guidance_update=False,
            contact_guidance_update=False,
            num_gd_steps=0,
        )
        predict_args = {
            "recycling_steps": RECYCLING_STEPS,
            "sampling_steps": SAMPLING_STEPS,
            "diffusion_samples": DIFFUSION_SAMPLES,
            "max_parallel_samples": MAX_PARALLEL_SAMPLES,
            "write_confidence_summary": True,
            "write_full_pae": False,
            "write_full_pde": False,
        }
        steering_dict = dataclasses.asdict(steering_params)

        device = torch.device("cuda:0")
        model = Boltz2.load_from_checkpoint(
            str(BOLTZ2_CONF_CKPT),
            strict=True,
            map_location="cpu",
            predict_args=predict_args,
            diffusion_process_args=dataclasses.asdict(diffusion_params),
            ema=False,
            use_kernels=False,
            pairformer_args=dataclasses.asdict(pairformer_args),
            msa_args=dataclasses.asdict(msa_args),
            steering_args=steering_dict,
        )
        n_nonfinite = sum(int((~torch.isfinite(p)).sum().item()) for p in model.parameters())
        _require(n_nonfinite == 0, f"Loaded boltz2_conf.ckpt has {n_nonfinite} non-finite parameters!")
        model = model.float().to(device).eval().requires_grad_(False)
        _require(bool(model.use_kernels) is False, "Loaded model.use_kernels != False")
        torch.cuda.reset_peak_memory_stats(device)

        provenance_meta = {
            "prelock_v2_sha256": EXPECTED_REAL_ANCHORS["prelock_v2_sha256"],
            "runner_sha256": sha256_file(Path(__file__)),
            "boltz2_conf_ckpt_sha256": EXPECTED_REAL_ANCHORS["boltz2_conf_ckpt_sha256"],
            "blind_inputs_manifest_v2_sha256": EXPECTED_REAL_ANCHORS["blind_inputs_manifest_v2_sha256"],
            "phase5_blind_manifest_sha256": EXPECTED_REAL_ANCHORS["phase5_blind_manifest_sha256"],
            "blind_packets_sha256": EXPECTED_REAL_ANCHORS["blind_packets_sha256"],
            "msa_9n9c_a3m_sha256": EXPECTED_REAL_ANCHORS["msa_9n9c_a3m_sha256"],
            "prot_seq_sha256": prot_seq_sha256,
            "rna_seq_sha256": rna_seq_sha256,
            "ops_sha256": EXPECTED_REAL_ANCHORS["ops_sha256"],
            "local_em_ops_sha256": EXPECTED_REAL_ANCHORS["local_em_ops_sha256"],
            "uid": int(os.getuid()),
            "gpu_name": torch.cuda.get_device_name(device),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "boltz": getattr(boltz, "__version__", "2.2.1"),
        }

        res = execute_stage1_pipeline_core(
            publisher=publisher,
            model=model,
            base_pkg=base_pkg,
            packet_ids=SELECTED_9N9C_OIDS,
            packets_by_id=packets_by_id,
            entity_lengths={0: len(prot_seq), 1: len(rna_seq)},
            steering_args=steering_dict,
            recycling_steps=RECYCLING_STEPS,
            num_sampling_steps=SAMPLING_STEPS,
            multiplicity=DIFFUSION_SAMPLES,
            max_parallel_samples=MAX_PARALLEL_SAMPLES,
            tape_base_seed=TAPE_BASE_SEED,
            device=device,
            run_mode="real_9n9c_gpu",
            provenance_meta=provenance_meta,
            expected_ckpt_audit={"strict_ckpt_load": True, "n_nonfinite_params": n_nonfinite},
        )
        return res


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #3 Stage-1 Boltz-2 Force-Free ContactConditioning Runner")
    ap.add_argument("--smoke_test", action="store_true", help="Run hermetic offline pure-CPU synthetic verification suite")
    ap.add_argument("--smoke_out", type=str, default=None, help="Output JSON path for --smoke_test (must not exist)")
    ap.add_argument("--run_9n9c_gpu", action="store_true", help="Run authorized single-target 9N9C H800 blind lock")
    ap.add_argument("--out_dir", type=str, default=None, help="New exclusive output directory for --run_9n9c_gpu")
    args = ap.parse_args()

    _require(bool(args.smoke_test) ^ bool(args.run_9n9c_gpu), "Specify exactly one of --smoke_test or --run_9n9c_gpu")

    if args.smoke_test:
        _require(args.smoke_out is not None, "--smoke_out is required with --smoke_test")
        res = run_offline_cpu_smoke_test(Path(args.smoke_out))
        print(f"STAGE1_OFFLINE_CPU_SMOKE_PASS={res['STAGE1_OFFLINE_CPU_SMOKE_PASS']} neg_tests={res['negative_tests_summary']['n_negative_tests_passed']}")
    else:
        _require(args.out_dir is not None, "--out_dir is required with --run_9n9c_gpu")
        res = run_real_9n9c_gpu_blind_lock(Path(args.out_dir))
        print(f"STAGE1_9N9C_VERDICT={res['verdict']} technical_pass={res['technical_gates_pass']} blind_pass={res['stage1_blind_pass']}")


if __name__ == "__main__":
    main()
