"""Phase 7 Track B1 V2 Fail-Closed Data Contracts, Roster Binding, and Integrity Helpers.

100% standalone module for Phase 7 Track B1 V2 (Same-Base Raw protenix-v2.pt RNP
Pairwise Reranker). Pure CPU, zero network, zero GPU, zero legacy imports, and
zero `ast.Assert` statements (all runtime invariants fail closed via explicit
exceptions).

Hardening upgrades over V1 (Codex #1 §455.1/§455.4/§455.5 & Codex #2 §285 #2/#4):
  - Explicit pre-locked `EnrolledRoster` + `EnrolledTargetEntry` binding exact
    planned families, targets, `eval_mode` (`DEV_DEVELOPMENT_REPORT` vs
    `TEST_SINGLE_SHOT_LOCKED_EVAL`), partition window, `pool_manifest_sha256`,
    per-slot `coords_sha256` (0..9), and `expected_supervision_table_sha256`.
  - Direct cryptographic binding of `TargetSupervisionRecord` to `release_date`
    and `pool_manifest_sha256`, plus explicit per-slot `delivery_event_id` for
    exact shared-`?` cancellation provenance.
  - Full integrity re-verification helpers for pools, rosters, and supervision
    tables (zero stale digest or cross-pool substitution bypasses).
  - Exact fixed-point scale constant (`FIXED_POINT_SCALE = 10**12`, `tau_0 = 0`,
    `tau_tie = 0`) and `dualtrack_registry_v2` partition/exclusion contracts.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

# ---------------------------------------------------------------------------
# Frozen Track B1 V2 Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "phase7_trackb1_v2"
DEFAULT_REGISTRY_ID: str = "dualtrack_registry_v2"

# B3 Base Checkpoint Pinning (Unmodified Raw protenix-v2.pt; zero fine-tuning)
BASE_MODEL_NAME: str = "Raw protenix-v2.pt"
BASE_CHECKPOINT_CUTOFF: str = "2021-09-30"
BASE_CHECKPOINT_SHA256: str = (
    "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
)

# Strict S=10 Sampling Contract
REQUIRED_SAMPLING_SPEC: str = "C10_2xS5_200"
STRICT_POOL_SIZE: int = 10
REQUIRED_SLOT_IDS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

# Track B1 Partition Temporal Windows (ISO YYYY-MM-DD, inclusive)
VALID_PARTITIONS: Tuple[str, ...] = ("DEV", "TEST")
DEV_MAX_RELEASE_DATE: str = "2021-09-30"
TEST_MIN_RELEASE_DATE: str = "2021-10-01"
TEST_MAX_RELEASE_DATE: str = "2025-06-30"

# Explicit Evaluation Modes (Strictly Separating DEV Reports vs TEST Single-Shot)
EVAL_MODE_DEV: str = "DEV_DEVELOPMENT_REPORT"
EVAL_MODE_TEST: str = "TEST_SINGLE_SHOT_LOCKED_EVAL"
VALID_EVAL_MODES: Tuple[str, ...] = (EVAL_MODE_DEV, EVAL_MODE_TEST)

# Scoring Timepoints
TIMEPOINT_RAW: str = "RAW"
TIMEPOINT_LOCALREL_V3: str = "LOCALREL_V3"
VALID_TIMEPOINTS: Tuple[str, ...] = (TIMEPOINT_RAW, TIMEPOINT_LOCALREL_V3)

# Pre-Locked Model Roster, Hyperparameter Grid, & CV Feasibility Floor
PRIMARY_MODEL_ID: str = "B1_45"
LOCKED_MODEL_IDS: Tuple[str, ...] = (
    "B0_native",
    "B0_phys",
    "B1_19",
    "B1_33",
    "B1_45",
)
LEARNED_MODEL_IDS: Tuple[str, ...] = ("B1_19", "B1_33", "B1_45")
L2_REG_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
MIN_ACTIVE_TRAIN_FAMILIES: int = 2

# Physical Geometry Constants (Reference-Free)
CLASH_CUTOFF_A: float = 2.0
CLASH_THRESHOLD_PER_ATOM: float = 0.005
O3P_MIN_DIST_A: float = 1.45
O3P_MAX_DIST_A: float = 1.78
O3P_IDEAL_DIST_A: float = 1.607
B0_PHYS_MAX_O3P_BAD_FRAC: float = 0.05

# Training Pairwise Tie Tolerance (Used ONLY for building training ordered pairs)
TIE_EPSILON: float = 1e-12

# Exact Zero-Tolerance Fixed-Point Evaluation Constants (tau_0 = 0, tau_tie = 0)
FIXED_POINT_SCALE: int = 10**12
EXACT_EVAL_TAU_ZERO: int = 0
EXACT_EVAL_TAU_TIE: int = 0
MIN_NONZERO_BLOCKS_ALPHA_005: int = 6
MIN_NONZERO_BLOCKS_ALPHA_0025: int = 7
LOW_POWER_REVIEW_MAX_G: int = 9
MAX_EXACT_SIGNFLIP_M: int = 36

# Allowed Native Score Keys inside Blind Inference Input
MANDATORY_NATIVE_SCORE_KEYS: Tuple[str, ...] = ("ranking_score",)
OPTIONAL_NATIVE_SCORE_KEYS: Tuple[str, ...] = (
    "ptm",
    "iptm",
    "gpde",
    "plddt_mean_0_100",
    "rna_mean_plddt",
    "mean_pae",
    "iface_mean_pae",
)
ALLOWED_NATIVE_SCORE_KEYS: frozenset[str] = frozenset(
    MANDATORY_NATIVE_SCORE_KEYS + OPTIONAL_NATIVE_SCORE_KEYS
)

# Delivery-Inclusive Supervision Statuses (Strictly Outside Blind Inference)
STATUS_DELIVERED: str = "DELIVERED"
STATUS_UNDELIVERED_PHYSICAL_FAILURE: str = "UNDELIVERED_PHYSICAL_FAILURE"
STATUS_UNKNOWN_UNMEASURED: str = "UNKNOWN_UNMEASURED"
VALID_DELIVERY_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_DELIVERED,
        STATUS_UNDELIVERED_PHYSICAL_FAILURE,
        STATUS_UNKNOWN_UNMEASURED,
    }
)

# Explicit Status Enums Separating Pre-Test Stop vs Post-Unblind Resolution
STATUS_STOP_AT_ADAPTER: str = "STOP_AT_ADAPTER"
STATUS_READY_FOR_LOCKED_EVAL: str = "READY_FOR_LOCKED_EVAL"
STATUS_NO_ESTIMAND: str = "NO_ESTIMAND"
STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND: str = "INSUFFICIENT_RESOLUTION_POST_UNBLIND"
STATUS_RESOLVED: str = "RESOLVED"

# Fail-Closed Blind Inference Firewall: Forbidden Supervision/Reference Keys
FORBIDDEN_BLIND_KEYS: frozenset[str] = frozenset(
    {
        "gt_coords",
        "gt_atom_mask",
        "gt_mask",
        "gt_contacts",
        "gt_structure",
        "ground_truth",
        "reference_mmcif",
        "reference_pdb",
        "reference_coords",
        "reference_path",
        "reference_structure",
        "native_mmcif",
        "native_coords",
        "pr_dockq",
        "pr_dockq_raw",
        "pr_dockq_localrel",
        "raw_pr_dockq",
        "localrel_pr_dockq",
        "dockq",
        "rmsd_to_gt",
        "lddt_to_gt",
        "tm_score",
        "y_label",
        "y_true",
        "label",
        "labels",
        "target_label",
        "supervision",
        "supervision_table",
        "delivery_status",
        "raw_status",
        "localrel_status",
        "is_delivered",
        "delivered",
        "utility",
        "oracle_score",
        "oracle_slot",
        "oracle_utility",
        "regret",
        "best_slot",
        "fold_label",
        "rfm2d_prior",
        "rfm_pair",
        "rfm_valid",
    }
)

FORBIDDEN_BLIND_KEY_PREFIXES: Tuple[str, ...] = (
    "gt_",
    "oracle_",
    "ground_truth_",
    "reference_",
    "pr_dockq",
    "y_label",
    "rfm2d_",
)

# Forbidden Sealed Benchmark, Hard-Excluded Panel, & Track A Contamination Markers
FORBIDDEN_BENCHMARK_MARKERS: Tuple[str, ...] = (
    "sealed71",
    "f1_locked_confirm",
    "d_2025h2_untouched70",
    "e=2026",
    "lockbox",
    "mc-blindtest",
    "mc_blindtest",
    "rfam 15.1",
    "rfam_15_1",
    "gate0b_official_private_vault_v7",
    "stage1a_cache/bundles",
    "track_a",
    "tracka",
    "a_dev",
    "a_test",
    "quarantined",
    "h80",
    "card5",
    "card6",
    "card_5",
    "card_6",
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions (Zero `ast.Assert`)
# ---------------------------------------------------------------------------


class TrackB1ContractError(ValueError):
    """Base fail-closed error for Phase 7 Track B1 V2 contract violations."""


class TrackB1LeakageError(TrackB1ContractError):
    """Raised when supervision, reference, sealed, or cross-track leakage is detected."""


class TrackB1IntegrityError(TrackB1ContractError):
    """Raised on SHA-256 mismatch, NaN/Inf corruption, or schema/cardinality violation."""


class TrackB1InfeasibleTrainingError(TrackB1ContractError):
    """Raised when DEV training/CV is infeasible (e.g., 0 or <2 active training families)."""


# ---------------------------------------------------------------------------
# Canonical Serialization & SHA-256 Primitives
# ---------------------------------------------------------------------------


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff `value` is a strict 64-character lowercase hex SHA-256 string."""
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def require_valid_sha256_hex(value: Any, field_name: str) -> str:
    """Validate and return a strict 64-character lowercase hex SHA-256 string."""
    if not is_valid_sha256_hex(value):
        raise TrackB1IntegrityError(
            f"Field `{field_name}` must be a 64-char lowercase hex SHA-256; got {value!r}"
        )
    return value


def _normalize_for_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TrackB1IntegrityError(
                f"Non-finite float encountered during canonical serialization: {obj!r}"
            )
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise TrackB1IntegrityError(
                f"Non-finite numpy float encountered during canonical serialization: {val!r}"
            )
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        return _normalize_for_json(obj.tolist())
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k in sorted(obj.keys(), key=lambda x: str(x)):
            if not isinstance(k, str):
                raise TrackB1IntegrityError(
                    f"Canonical JSON mapping keys must be str; got {type(k).__name__}"
                )
            out[k] = _normalize_for_json(obj[k])
        return out
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json(v) for v in obj]
    raise TrackB1IntegrityError(
        f"Unsupported type for canonical JSON serialization: {type(obj).__name__}"
    )


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` into deterministic, NaN-forbidding UTF-8 canonical JSON bytes."""
    norm = _normalize_for_json(obj)
    text = json.dumps(
        norm,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return text.encode("utf-8")


def sha256_hex_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_hex_json(obj: Any) -> str:
    """Return lowercase hex SHA-256 of canonical JSON representation."""
    return sha256_hex_bytes(canonical_json_bytes(obj))


def sha256_hex_array(arr: np.ndarray, *, dtype: Any = None) -> str:
    """Return deterministic SHA-256 over little-endian dtype, shape, and raw bytes."""
    a = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
    if np.issubdtype(a.dtype, np.floating):
        if not np.all(np.isfinite(a)):
            raise TrackB1IntegrityError("Cannot hash array containing NaN or Inf values")
        a = np.where(a == 0.0, 0.0, a).astype(np.dtype(a.dtype).newbyteorder("<"), copy=False)
    else:
        a = np.ascontiguousarray(a, dtype=np.dtype(a.dtype).newbyteorder("<"))
    header = f"dtype={a.dtype.str};shape={a.shape};".encode("ascii")
    h = hashlib.sha256()
    h.update(header)
    h.update(np.ascontiguousarray(a).tobytes(order="C"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Temporal Window, Firewall, Eval-Mode, & Contamination Guards
# ---------------------------------------------------------------------------


def validate_nonempty_str(value: Any, field_name: str) -> str:
    """Require a non-empty stripped string."""
    if not isinstance(value, str) or not value.strip():
        raise TrackB1ContractError(
            f"Field `{field_name}` must be a non-empty string; got {value!r}"
        )
    return value


def validate_no_forbidden_benchmark_tag(value: str, field_name: str) -> str:
    """Fail closed if a string references any sealed benchmark, H80/Card5/6, or Track A tag."""
    low = value.lower()
    for marker in FORBIDDEN_BENCHMARK_MARKERS:
        if marker in low:
            raise TrackB1LeakageError(
                f"Forbidden sealed/Track-A/hard-excluded marker `{marker}` detected in "
                f"`{field_name}`={value!r}"
            )
    return value


def validate_partition(partition: Any) -> str:
    """Validate Track B1 partition tag (`DEV` or `TEST`)."""
    if not isinstance(partition, str) or partition not in VALID_PARTITIONS:
        raise TrackB1ContractError(
            f"Invalid Track B1 partition `{partition!r}`; must be one of {VALID_PARTITIONS}"
        )
    return partition


def validate_eval_mode(eval_mode: Any, *, partition: Optional[str] = None) -> str:
    """Validate explicit evaluation mode and cross-check partition compatibility."""
    if not isinstance(eval_mode, str) or eval_mode not in VALID_EVAL_MODES:
        raise TrackB1ContractError(
            f"Invalid eval_mode `{eval_mode!r}`; must be one of {VALID_EVAL_MODES}"
        )
    if partition is not None:
        part = validate_partition(partition)
        if eval_mode == EVAL_MODE_DEV and part != "DEV":
            raise TrackB1ContractError(
                f"eval_mode `{EVAL_MODE_DEV}` requires partition `DEV`; got `{part}`"
            )
        if eval_mode == EVAL_MODE_TEST and part != "TEST":
            raise TrackB1ContractError(
                f"eval_mode `{EVAL_MODE_TEST}` requires partition `TEST`; got `{part}`"
            )
    return eval_mode


def validate_timepoint(timepoint: Any) -> str:
    """Validate scoring timepoint (`RAW` or `LOCALREL_V3`)."""
    if not isinstance(timepoint, str) or timepoint not in VALID_TIMEPOINTS:
        raise TrackB1ContractError(
            f"Invalid scoring_timepoint `{timepoint!r}`; valid={VALID_TIMEPOINTS}"
        )
    return timepoint


def validate_iso_date_strict(release_date: Any, field_name: str = "release_date") -> _dt.date:
    """Validate strict ISO YYYY-MM-DD calendar date with exact round-trip."""
    if not isinstance(release_date, str) or not _ISO_DATE_RE.match(release_date):
        raise TrackB1ContractError(
            f"Invalid ISO `{field_name}` `{release_date!r}`; expected strict YYYY-MM-DD"
        )
    try:
        parsed = _dt.date.fromisoformat(release_date)
    except ValueError as exc:
        raise TrackB1ContractError(
            f"Invalid calendar `{field_name}` `{release_date!r}`: {exc}"
        ) from exc
    if parsed.isoformat() != release_date:
        raise TrackB1ContractError(
            f"Non-canonical ISO `{field_name}` `{release_date!r}`"
        )
    return parsed


def validate_iso_date_in_partition(release_date: Any, partition: str) -> str:
    """Enforce strict ISO YYYY-MM-DD release date inside Track B1 partition window."""
    part = validate_partition(partition)
    parsed = validate_iso_date_strict(release_date, field_name="release_date")

    if part == "DEV":
        dev_max = _dt.date.fromisoformat(DEV_MAX_RELEASE_DATE)
        if parsed > dev_max:
            raise TrackB1ContractError(
                f"DEV release_date `{release_date}` violates cutoff <= `{DEV_MAX_RELEASE_DATE}`"
            )
    elif part == "TEST":
        test_min = _dt.date.fromisoformat(TEST_MIN_RELEASE_DATE)
        test_max = _dt.date.fromisoformat(TEST_MAX_RELEASE_DATE)
        if parsed < test_min or parsed > test_max:
            raise TrackB1ContractError(
                f"TEST release_date `{release_date}` outside early post-cutoff window "
                f"[{TEST_MIN_RELEASE_DATE}, {TEST_MAX_RELEASE_DATE}]"
            )
    return str(release_date)


def default_raw_delivery_event_id(pool_manifest_sha256: str, slot_id: int) -> str:
    """Deterministic shared-pool RAW delivery event identifier for `(pool, slot_id)`."""
    require_valid_sha256_hex(pool_manifest_sha256, "pool_manifest_sha256")
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0 or slot_id >= STRICT_POOL_SIZE:
        raise TrackB1ContractError(f"Invalid slot_id `{slot_id!r}`")
    return f"RAW:{pool_manifest_sha256}:slot{slot_id}"


def _is_forbidden_blind_key(key: str) -> bool:
    low = key.strip().lower()
    if low in FORBIDDEN_BLIND_KEYS:
        return True
    for prefix in FORBIDDEN_BLIND_KEY_PREFIXES:
        if low.startswith(prefix):
            return True
    return False


def scan_for_forbidden_blind_keys(obj: Any, path: str = "$") -> None:
    """Recursively scan blind inference inputs and reject ANY supervision/reference key."""
    if isinstance(obj, Mapping):
        for raw_k, val in obj.items():
            k_str = str(raw_k)
            if _is_forbidden_blind_key(k_str):
                raise TrackB1LeakageError(
                    f"Forbidden supervision/reference/label key `{k_str}` detected in blind "
                    f"inference input at `{path}.{k_str}`"
                )
            scan_for_forbidden_blind_keys(val, path=f"{path}.{k_str}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            scan_for_forbidden_blind_keys(item, path=f"{path}[{idx}]")
    elif hasattr(obj, "__dict__") and not isinstance(obj, np.ndarray):
        scan_for_forbidden_blind_keys(vars(obj), path=path)


# ---------------------------------------------------------------------------
# Data Structures (Blind Topology, Blind Candidate Pool)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlindTopology:
    """Strictly reference-free target molecular topology shared across all 10 slots."""

    n_tokens: int
    n_atoms: int
    atom_to_token: np.ndarray        # int64 [n_atoms], values in [0, n_tokens - 1]
    atom_role_in_token: np.ndarray   # int64 [n_atoms], unique local atom id within each token
    token_asym_id: np.ndarray        # int64 [n_tokens], chain copy id
    token_entity_id: np.ndarray      # int64 [n_tokens], identical chemical entities share id
    token_entity_res_idx: np.ndarray # int64 [n_tokens], residue index within entity chain
    token_is_rna: np.ndarray         # bool [n_tokens]
    token_is_prot: np.ndarray        # bool [n_tokens]
    token_c1p_atom_idx: np.ndarray   # int64 [n_tokens], -1 when absent
    token_ca_atom_idx: np.ndarray    # int64 [n_tokens], -1 when absent
    covalent_o3p_pairs: np.ndarray   # int64 [K, 2], atom index pairs (O3', P)


def validate_blind_topology(topo: BlindTopology) -> BlindTopology:
    """Fail-closed structural validation of a BlindTopology instance."""
    if not isinstance(topo, BlindTopology):
        raise TrackB1ContractError(
            f"Expected BlindTopology instance; got {type(topo).__name__}"
        )
    if isinstance(topo.n_tokens, bool) or not isinstance(topo.n_tokens, int) or topo.n_tokens <= 0:
        raise TrackB1ContractError(f"n_tokens must be positive int; got {topo.n_tokens!r}")
    if isinstance(topo.n_atoms, bool) or not isinstance(topo.n_atoms, int) or topo.n_atoms <= 0:
        raise TrackB1ContractError(f"n_atoms must be positive int; got {topo.n_atoms!r}")

    a2t = np.asarray(topo.atom_to_token)
    arole = np.asarray(topo.atom_role_in_token)
    tasym = np.asarray(topo.token_asym_id)
    tent = np.asarray(topo.token_entity_id)
    tres = np.asarray(topo.token_entity_res_idx)
    trna = np.asarray(topo.token_is_rna)
    tprot = np.asarray(topo.token_is_prot)
    tc1p = np.asarray(topo.token_c1p_atom_idx)
    tca = np.asarray(topo.token_ca_atom_idx)
    o3p = np.asarray(topo.covalent_o3p_pairs)

    if a2t.ndim != 1 or a2t.shape[0] != topo.n_atoms or not np.issubdtype(a2t.dtype, np.integer):
        raise TrackB1IntegrityError("atom_to_token must be 1D integer array of length n_atoms")
    if np.any(a2t < 0) or np.any(a2t >= topo.n_tokens):
        raise TrackB1IntegrityError("atom_to_token contains out-of-range token index")

    if arole.ndim != 1 or arole.shape[0] != topo.n_atoms or not np.issubdtype(arole.dtype, np.integer):
        raise TrackB1IntegrityError("atom_role_in_token must be 1D integer array of length n_atoms")

    for name, arr in (
        ("token_asym_id", tasym),
        ("token_entity_id", tent),
        ("token_entity_res_idx", tres),
        ("token_c1p_atom_idx", tc1p),
        ("token_ca_atom_idx", tca),
    ):
        if arr.ndim != 1 or arr.shape[0] != topo.n_tokens or not np.issubdtype(arr.dtype, np.integer):
            raise TrackB1IntegrityError(f"{name} must be 1D integer array of length n_tokens")

    for name, arr in (("token_is_rna", trna), ("token_is_prot", tprot)):
        if arr.ndim != 1 or arr.shape[0] != topo.n_tokens or arr.dtype != np.bool_:
            raise TrackB1IntegrityError(f"{name} must be 1D bool array of length n_tokens")

    if np.any(trna & tprot):
        raise TrackB1IntegrityError("A token cannot simultaneously be RNA and protein")

    for name, arr in (("token_c1p_atom_idx", tc1p), ("token_ca_atom_idx", tca)):
        valid = arr >= 0
        if np.any(arr < -1) or np.any(arr >= topo.n_atoms):
            raise TrackB1IntegrityError(f"{name} contains out-of-range atom index")
        if np.any(valid):
            tok_ids = np.flatnonzero(valid)
            if not np.array_equal(a2t[arr[valid]], tok_ids):
                raise TrackB1IntegrityError(f"{name} points to atom belonging to a different token")

    if o3p.ndim != 2 or o3p.shape[1] != 2 or not np.issubdtype(o3p.dtype, np.integer):
        raise TrackB1IntegrityError("covalent_o3p_pairs must be integer array of shape [K, 2]")
    if o3p.shape[0] > 0:
        if np.any(o3p < 0) or np.any(o3p >= topo.n_atoms):
            raise TrackB1IntegrityError("covalent_o3p_pairs contains out-of-range atom index")
        if np.any(o3p[:, 0] == o3p[:, 1]):
            raise TrackB1IntegrityError("covalent_o3p_pairs cannot connect an atom to itself")

    chain_tokens: Dict[Tuple[int, int], list[int]] = {}
    for t_idx in range(topo.n_tokens):
        key = (int(tent[t_idx]), int(tasym[t_idx]))
        chain_tokens.setdefault(key, []).append(t_idx)

    token_atom_roles: Dict[int, list[int]] = {t: [] for t in range(topo.n_tokens)}
    for a_idx in range(topo.n_atoms):
        token_atom_roles[int(a2t[a_idx])].append(int(arole[a_idx]))
    for t_idx, roles in token_atom_roles.items():
        if len(roles) != len(set(roles)):
            raise TrackB1IntegrityError(
                f"Duplicate atom_role_in_token inside token {t_idx}"
            )

    asym_to_entity: Dict[int, int] = {}
    for ent_id, asym_id in chain_tokens.keys():
        if asym_id in asym_to_entity and asym_to_entity[asym_id] != ent_id:
            raise TrackB1IntegrityError(
                f"Chain asym_id {asym_id} mixes multiple entity_ids"
            )
        asym_to_entity[asym_id] = ent_id

    entity_ref_sig: Dict[int, Tuple[Tuple[int, bool, bool, Tuple[int, ...], bool, bool], ...]] = {}
    for (ent_id, asym_id), t_list in sorted(chain_tokens.items()):
        res_indices = [int(tres[t]) for t in t_list]
        if len(res_indices) != len(set(res_indices)):
            raise TrackB1IntegrityError(
                f"Duplicate token_entity_res_idx inside entity={ent_id}, asym={asym_id}"
            )
        ordered_t = sorted(t_list, key=lambda t: int(tres[t]))
        sig = tuple(
            (
                int(tres[t]),
                bool(trna[t]),
                bool(tprot[t]),
                tuple(sorted(token_atom_roles[t])),
                bool(tc1p[t] >= 0),
                bool(tca[t] >= 0),
            )
            for t in ordered_t
        )
        if ent_id not in entity_ref_sig:
            entity_ref_sig[ent_id] = sig
        elif entity_ref_sig[ent_id] != sig:
            raise TrackB1IntegrityError(
                f"Equivalent copy mismatch on entity_id={ent_id}, asym_id={asym_id}"
            )

    return topo


def compute_topology_sha256(topo: BlindTopology) -> str:
    """Compute deterministic SHA-256 over a validated BlindTopology."""
    validate_blind_topology(topo)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "n_tokens": topo.n_tokens,
        "n_atoms": topo.n_atoms,
        "atom_to_token_sha256": sha256_hex_array(topo.atom_to_token, dtype=np.int64),
        "atom_role_in_token_sha256": sha256_hex_array(topo.atom_role_in_token, dtype=np.int64),
        "token_asym_id_sha256": sha256_hex_array(topo.token_asym_id, dtype=np.int64),
        "token_entity_id_sha256": sha256_hex_array(topo.token_entity_id, dtype=np.int64),
        "token_entity_res_idx_sha256": sha256_hex_array(topo.token_entity_res_idx, dtype=np.int64),
        "token_is_rna_sha256": sha256_hex_array(topo.token_is_rna, dtype=np.bool_),
        "token_is_prot_sha256": sha256_hex_array(topo.token_is_prot, dtype=np.bool_),
        "token_c1p_atom_idx_sha256": sha256_hex_array(topo.token_c1p_atom_idx, dtype=np.int64),
        "token_ca_atom_idx_sha256": sha256_hex_array(topo.token_ca_atom_idx, dtype=np.int64),
        "covalent_o3p_pairs_sha256": sha256_hex_array(topo.covalent_o3p_pairs, dtype=np.int64),
    }
    return sha256_hex_json(payload)


@dataclass(frozen=True)
class BlindCandidateRecord:
    """One blind candidate structure (slot 0..9) with zero supervision fields."""

    slot_id: int
    target_id: str
    topology_sha256: str
    coords: np.ndarray                         # float64 [n_atoms, 3]
    coords_sha256: str
    native_scores: Mapping[str, Optional[float]]


@dataclass(frozen=True)
class BlindTargetPool:
    """Validated strict S=10 blind candidate pool for one RNP target."""

    schema_version: str
    target_id: str
    family_id: str
    partition: str
    release_date: str
    registry_id: str
    base_checkpoint_sha256: str
    input_provenance_sha256: str
    sampling_spec: str
    topology: BlindTopology
    topology_sha256: str
    candidates: Tuple[BlindCandidateRecord, ...]
    pool_manifest_sha256: str


def compute_pool_manifest_sha256(
    *,
    schema_version: str,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    registry_id: str,
    base_checkpoint_sha256: str,
    input_provenance_sha256: str,
    sampling_spec: str,
    topology_sha256: str,
    candidates: Sequence[BlindCandidateRecord],
) -> str:
    """Compute canonical SHA-256 over the full S=10 blind pool manifest."""
    ordered = sorted(candidates, key=lambda c: int(c.slot_id))
    slot_entries = [
        {
            "slot_id": int(c.slot_id),
            "target_id": str(c.target_id),
            "topology_sha256": str(c.topology_sha256),
            "coords_sha256": str(c.coords_sha256),
            "native_scores": {
                k: (None if c.native_scores[k] is None else float(c.native_scores[k]))
                for k in sorted(c.native_scores.keys())
            },
        }
        for c in ordered
    ]
    payload = {
        "schema_version": schema_version,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "release_date": release_date,
        "registry_id": registry_id,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "input_provenance_sha256": input_provenance_sha256,
        "sampling_spec": sampling_spec,
        "topology_sha256": topology_sha256,
        "slots": slot_entries,
    }
    return sha256_hex_json(payload)


def verify_blind_target_pool_integrity(pool: BlindTargetPool) -> BlindTargetPool:
    """Re-verify EVERY digest, window, slot contiguity, and checkpoint pin on a BlindTargetPool."""
    if not isinstance(pool, BlindTargetPool):
        raise TrackB1ContractError(
            f"Expected BlindTargetPool; got {type(pool).__name__}"
        )
    if pool.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"BlindTargetPool schema_version `{pool.schema_version}` != `{SCHEMA_VERSION}`"
        )
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(pool.target_id, "target_id"), "target_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(pool.family_id, "family_id"), "family_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(pool.registry_id, "registry_id"), "registry_id")
    validate_partition(pool.partition)
    validate_iso_date_in_partition(pool.release_date, pool.partition)
    if pool.base_checkpoint_sha256 != BASE_CHECKPOINT_SHA256:
        raise TrackB1IntegrityError(
            f"BlindTargetPool `{pool.target_id}` base_checkpoint_sha256 mismatch"
        )
    require_valid_sha256_hex(pool.input_provenance_sha256, "input_provenance_sha256")
    if pool.sampling_spec != REQUIRED_SAMPLING_SPEC:
        raise TrackB1ContractError(
            f"BlindTargetPool `{pool.target_id}` invalid sampling_spec `{pool.sampling_spec}`"
        )
    actual_topo_sha = compute_topology_sha256(pool.topology)
    if actual_topo_sha != pool.topology_sha256:
        raise TrackB1IntegrityError(
            f"BlindTargetPool `{pool.target_id}` topology_sha256 mismatch"
        )
    if len(pool.candidates) != STRICT_POOL_SIZE:
        raise TrackB1ContractError(
            f"BlindTargetPool `{pool.target_id}` expected {STRICT_POOL_SIZE} candidates, got {len(pool.candidates)}"
        )
    for expected_s, cand in enumerate(pool.candidates):
        if isinstance(cand.slot_id, bool) or cand.slot_id != expected_s:
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` candidate index {expected_s} has slot_id={cand.slot_id!r}"
            )
        if cand.target_id != pool.target_id:
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` slot {expected_s} target_id mismatch"
            )
        if cand.topology_sha256 != actual_topo_sha:
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` slot {expected_s} topology_sha256 mismatch"
            )
        arr = np.asarray(cand.coords, dtype=np.float64)
        if arr.shape != (pool.topology.n_atoms, 3) or not np.all(np.isfinite(arr)):
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` slot {expected_s} corrupted coordinates"
            )
        actual_csha = sha256_hex_array(arr, dtype=np.float64)
        if actual_csha != cand.coords_sha256:
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` slot {expected_s} coords_sha256 mismatch"
            )
        if "ranking_score" not in cand.native_scores or cand.native_scores["ranking_score"] is None:
            raise TrackB1IntegrityError(
                f"BlindTargetPool `{pool.target_id}` slot {expected_s} missing ranking_score"
            )
    actual_manifest_sha = compute_pool_manifest_sha256(
        schema_version=pool.schema_version,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        registry_id=pool.registry_id,
        base_checkpoint_sha256=pool.base_checkpoint_sha256,
        input_provenance_sha256=pool.input_provenance_sha256,
        sampling_spec=pool.sampling_spec,
        topology_sha256=actual_topo_sha,
        candidates=pool.candidates,
    )
    if actual_manifest_sha != pool.pool_manifest_sha256:
        raise TrackB1IntegrityError(
            f"BlindTargetPool `{pool.target_id}` pool_manifest_sha256 mismatch"
        )
    return pool


# ---------------------------------------------------------------------------
# Pre-Locked Enrolled Roster (Cryptographically Binds Pools, Eval Mode, & Supervision)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnrolledTargetEntry:
    """One pre-locked enrolled target binding identity, window, pool SHA, & 10 slot SHAs."""

    target_id: str
    family_id: str
    partition: str
    release_date: str
    pool_manifest_sha256: str
    slot_coords_sha256: Tuple[str, ...]


@dataclass(frozen=True)
class EnrolledRoster:
    """Pre-locked evaluation/training roster required by EVERY training and eval entrypoint."""

    schema_version: str
    roster_id: str
    registry_id: str
    eval_mode: str
    partition: str
    release_date_min: Optional[str]
    release_date_max: str
    base_checkpoint_sha256: str
    planned_family_ids: Tuple[str, ...]
    targets: Tuple[EnrolledTargetEntry, ...]
    expected_supervision_table_sha256: str
    roster_sha256: str

    def target_map(self) -> Dict[str, EnrolledTargetEntry]:
        return {entry.target_id: entry for entry in self.targets}

    def family_to_target_ids(self) -> Dict[str, Tuple[str, ...]]:
        grouped: Dict[str, list[str]] = {}
        for entry in self.targets:
            grouped.setdefault(entry.family_id, []).append(entry.target_id)
        return {fid: tuple(sorted(tids)) for fid, tids in sorted(grouped.items())}


def compute_enrolled_roster_sha256(
    *,
    schema_version: str,
    roster_id: str,
    registry_id: str,
    eval_mode: str,
    partition: str,
    release_date_min: Optional[str],
    release_date_max: str,
    base_checkpoint_sha256: str,
    planned_family_ids: Sequence[str],
    targets: Sequence[EnrolledTargetEntry],
    expected_supervision_table_sha256: str,
) -> str:
    """Compute canonical SHA-256 over an EnrolledRoster."""
    ordered_targets = sorted(targets, key=lambda e: (e.family_id, e.target_id))
    payload = {
        "schema_version": schema_version,
        "roster_id": roster_id,
        "registry_id": registry_id,
        "eval_mode": eval_mode,
        "partition": partition,
        "release_date_min": release_date_min,
        "release_date_max": release_date_max,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "planned_family_ids": list(sorted(planned_family_ids)),
        "expected_supervision_table_sha256": expected_supervision_table_sha256,
        "targets": [
            {
                "target_id": e.target_id,
                "family_id": e.family_id,
                "partition": e.partition,
                "release_date": e.release_date,
                "pool_manifest_sha256": e.pool_manifest_sha256,
                "slot_coords_sha256": list(e.slot_coords_sha256),
            }
            for e in ordered_targets
        ],
    }
    return sha256_hex_json(payload)


def verify_enrolled_roster_integrity(roster: EnrolledRoster) -> EnrolledRoster:
    """Fail-closed integrity verification of an EnrolledRoster."""
    if not isinstance(roster, EnrolledRoster):
        raise TrackB1ContractError(
            f"Expected EnrolledRoster; got {type(roster).__name__}"
        )
    if roster.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"EnrolledRoster schema_version `{roster.schema_version}` != `{SCHEMA_VERSION}`"
        )
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(roster.roster_id, "roster_id"), "roster_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(roster.registry_id, "registry_id"), "registry_id")
    part = validate_partition(roster.partition)
    validate_eval_mode(roster.eval_mode, partition=part)

    if part == "DEV":
        if roster.release_date_min is not None:
            raise TrackB1ContractError(
                f"DEV roster must have release_date_min=None; got {roster.release_date_min!r}"
            )
        if roster.release_date_max != DEV_MAX_RELEASE_DATE:
            raise TrackB1ContractError(
                f"DEV roster release_date_max must be `{DEV_MAX_RELEASE_DATE}`; got `{roster.release_date_max}`"
            )
    else:
        if roster.release_date_min != TEST_MIN_RELEASE_DATE or roster.release_date_max != TEST_MAX_RELEASE_DATE:
            raise TrackB1ContractError(
                f"TEST roster window must be [{TEST_MIN_RELEASE_DATE}, {TEST_MAX_RELEASE_DATE}]; "
                f"got [{roster.release_date_min}, {roster.release_date_max}]"
            )

    if roster.base_checkpoint_sha256 != BASE_CHECKPOINT_SHA256:
        raise TrackB1IntegrityError("EnrolledRoster base_checkpoint_sha256 mismatch")
    require_valid_sha256_hex(
        roster.expected_supervision_table_sha256, "expected_supervision_table_sha256"
    )
    require_valid_sha256_hex(roster.roster_sha256, "roster_sha256")

    seen_tids: set[str] = set()
    observed_fams: set[str] = set()
    for entry in roster.targets:
        if not isinstance(entry, EnrolledTargetEntry):
            raise TrackB1ContractError("EnrolledRoster.targets contains non-EnrolledTargetEntry")
        tid = validate_no_forbidden_benchmark_tag(
            validate_nonempty_str(entry.target_id, "entry.target_id"), "entry.target_id"
        )
        fid = validate_no_forbidden_benchmark_tag(
            validate_nonempty_str(entry.family_id, "entry.family_id"), "entry.family_id"
        )
        if tid in seen_tids:
            raise TrackB1IntegrityError(f"Duplicate target_id `{tid}` in EnrolledRoster")
        seen_tids.add(tid)
        observed_fams.add(fid)
        if entry.partition != part:
            raise TrackB1IntegrityError(
                f"EnrolledTargetEntry `{tid}` partition `{entry.partition}` != roster `{part}`"
            )
        validate_iso_date_in_partition(entry.release_date, part)
        require_valid_sha256_hex(entry.pool_manifest_sha256, f"roster[{tid}].pool_manifest_sha256")
        if len(entry.slot_coords_sha256) != STRICT_POOL_SIZE:
            raise TrackB1IntegrityError(
                f"EnrolledTargetEntry `{tid}` must carry {STRICT_POOL_SIZE} slot_coords_sha256"
            )
        for s_idx, csha in enumerate(entry.slot_coords_sha256):
            require_valid_sha256_hex(csha, f"roster[{tid}].slot_coords_sha256[{s_idx}]")

    planned_sorted = tuple(sorted(set(roster.planned_family_ids)))
    if tuple(roster.planned_family_ids) != planned_sorted:
        raise TrackB1IntegrityError("EnrolledRoster.planned_family_ids must be sorted and unique")
    if set(planned_sorted) != observed_fams:
        raise TrackB1IntegrityError(
            f"EnrolledRoster planned_family_ids mismatch: declared={sorted(planned_sorted)}, "
            f"observed={sorted(observed_fams)}"
        )

    actual_sha = compute_enrolled_roster_sha256(
        schema_version=roster.schema_version,
        roster_id=roster.roster_id,
        registry_id=roster.registry_id,
        eval_mode=roster.eval_mode,
        partition=roster.partition,
        release_date_min=roster.release_date_min,
        release_date_max=roster.release_date_max,
        base_checkpoint_sha256=roster.base_checkpoint_sha256,
        planned_family_ids=roster.planned_family_ids,
        targets=roster.targets,
        expected_supervision_table_sha256=roster.expected_supervision_table_sha256,
    )
    if actual_sha != roster.roster_sha256:
        raise TrackB1IntegrityError(
            f"EnrolledRoster roster_sha256 mismatch: declared `{roster.roster_sha256}`, "
            f"computed `{actual_sha}`"
        )
    return roster


def build_enrolled_roster(
    *,
    roster_id: str,
    eval_mode: str,
    pools: Sequence[BlindTargetPool],
    expected_supervision_table_sha256: str,
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> EnrolledRoster:
    """Construct and verify a pre-locked EnrolledRoster from validated BlindTargetPools."""
    validate_eval_mode(eval_mode)
    partition = "DEV" if eval_mode == EVAL_MODE_DEV else "TEST"
    date_min: Optional[str] = None if partition == "DEV" else TEST_MIN_RELEASE_DATE
    date_max: str = DEV_MAX_RELEASE_DATE if partition == "DEV" else TEST_MAX_RELEASE_DATE
    require_valid_sha256_hex(expected_supervision_table_sha256, "expected_supervision_table_sha256")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(roster_id, "roster_id"), "roster_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(registry_id, "registry_id"), "registry_id")

    entries: list[EnrolledTargetEntry] = []
    seen: set[str] = set()
    for p in pools:
        verify_blind_target_pool_integrity(p)
        if p.partition != partition:
            raise TrackB1ContractError(
                f"Pool `{p.target_id}` partition `{p.partition}` != roster partition `{partition}`"
            )
        if p.registry_id != registry_id:
            raise TrackB1ContractError(
                f"Pool `{p.target_id}` registry_id `{p.registry_id}` != roster `{registry_id}`"
            )
        if p.target_id in seen:
            raise TrackB1ContractError(f"Duplicate pool target_id `{p.target_id}` in build_enrolled_roster")
        seen.add(p.target_id)
        entries.append(
            EnrolledTargetEntry(
                target_id=p.target_id,
                family_id=p.family_id,
                partition=p.partition,
                release_date=p.release_date,
                pool_manifest_sha256=p.pool_manifest_sha256,
                slot_coords_sha256=tuple(c.coords_sha256 for c in p.candidates),
            )
        )

    entries.sort(key=lambda e: (e.family_id, e.target_id))
    planned_fams = tuple(sorted({e.family_id for e in entries}))
    rsha = compute_enrolled_roster_sha256(
        schema_version=SCHEMA_VERSION,
        roster_id=roster_id,
        registry_id=registry_id,
        eval_mode=eval_mode,
        partition=partition,
        release_date_min=date_min,
        release_date_max=date_max,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        planned_family_ids=planned_fams,
        targets=entries,
        expected_supervision_table_sha256=expected_supervision_table_sha256,
    )
    roster = EnrolledRoster(
        schema_version=SCHEMA_VERSION,
        roster_id=roster_id,
        registry_id=registry_id,
        eval_mode=eval_mode,
        partition=partition,
        release_date_min=date_min,
        release_date_max=date_max,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        planned_family_ids=planned_fams,
        targets=tuple(entries),
        expected_supervision_table_sha256=expected_supervision_table_sha256,
        roster_sha256=rsha,
    )
    return verify_enrolled_roster_integrity(roster)


# ---------------------------------------------------------------------------
# Separate Supervision Records (Training / Post-Freeze Evaluation ONLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotSupervisionRecord:
    """Dedicated RNP PR-DockQ delivery-inclusive utility for a single candidate slot."""

    target_id: str
    slot_id: int
    coords_sha256: str
    raw_status: str
    raw_pr_dockq: Optional[float]
    raw_delivery_event_id: str
    localrel_status: Optional[str] = None
    localrel_pr_dockq: Optional[float] = None
    localrel_delivery_event_id: Optional[str] = None


@dataclass(frozen=True)
class TargetSupervisionRecord:
    """Strict 10-slot supervision record cryptographically bound to pool, date, & family."""

    target_id: str
    family_id: str
    partition: str
    release_date: str
    pool_manifest_sha256: str
    slots: Tuple[SlotSupervisionRecord, ...]
    supervision_sha256: str


@dataclass(frozen=True)
class SupervisionTable:
    """Isolated supervision table; NEVER imported or touched by blind inference."""

    schema_version: str
    partition: str
    registry_id: str
    targets: Mapping[str, TargetSupervisionRecord]
    table_sha256: str


def compute_target_supervision_sha256(
    *,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    pool_manifest_sha256: str,
    slots: Sequence[SlotSupervisionRecord],
) -> str:
    """Compute canonical SHA-256 over one TargetSupervisionRecord."""
    ordered = sorted(slots, key=lambda s: int(s.slot_id))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "release_date": release_date,
        "pool_manifest_sha256": pool_manifest_sha256,
        "slots": [
            {
                "slot_id": int(s.slot_id),
                "coords_sha256": str(s.coords_sha256),
                "raw_status": str(s.raw_status),
                "raw_pr_dockq": s.raw_pr_dockq,
                "raw_delivery_event_id": str(s.raw_delivery_event_id),
                "localrel_status": s.localrel_status,
                "localrel_pr_dockq": s.localrel_pr_dockq,
                "localrel_delivery_event_id": s.localrel_delivery_event_id,
            }
            for s in ordered
        ],
    }
    return sha256_hex_json(payload)


def compute_supervision_table_sha256(
    *,
    schema_version: str,
    partition: str,
    registry_id: str,
    targets: Mapping[str, TargetSupervisionRecord],
) -> str:
    """Compute canonical SHA-256 over an entire SupervisionTable."""
    payload = {
        "schema_version": schema_version,
        "partition": partition,
        "registry_id": registry_id,
        "target_supervision_shas": {
            tid: targets[tid].supervision_sha256 for tid in sorted(targets.keys())
        },
    }
    return sha256_hex_json(payload)


def validate_utility_status_pair(
    status: Any,
    value: Any,
    *,
    field_prefix: str,
) -> Tuple[str, Optional[float]]:
    """Enforce exact separation between DELIVERED [0,1], UNDELIVERED=0.0, and UNKNOWN=?."""
    if not isinstance(status, str) or status not in VALID_DELIVERY_STATUSES:
        raise TrackB1ContractError(
            f"{field_prefix}_status must be one of {sorted(VALID_DELIVERY_STATUSES)}; got {status!r}"
        )
    if status == STATUS_DELIVERED:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TrackB1ContractError(
                f"{field_prefix} must be finite float in [0, 1] when DELIVERED; got {value!r}"
            )
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
            raise TrackB1ContractError(
                f"{field_prefix} out of [0, 1] when DELIVERED: {fval!r}"
            )
        return status, (0.0 if fval == 0.0 else fval)
    if status == STATUS_UNDELIVERED_PHYSICAL_FAILURE:
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TrackB1ContractError(
                    f"{field_prefix} must be 0.0 (or None coerced to 0.0) for "
                    f"UNDELIVERED_PHYSICAL_FAILURE; got {value!r}"
                )
            fval = float(value)
            if not math.isfinite(fval) or abs(fval) > 1e-15:
                raise TrackB1ContractError(
                    f"{field_prefix} MUST be exact 0.0 for UNDELIVERED_PHYSICAL_FAILURE; got {fval!r}"
                )
        return status, 0.0
    if value is not None:
        raise TrackB1ContractError(
            f"{field_prefix} MUST be None (`?`) for UNKNOWN_UNMEASURED; got {value!r}"
        )
    return status, None


def verify_target_supervision_integrity(sup: TargetSupervisionRecord) -> TargetSupervisionRecord:
    """Re-verify every field, slot contiguity, utility invariant, and SHA-256 on TargetSupervisionRecord."""
    if not isinstance(sup, TargetSupervisionRecord):
        raise TrackB1ContractError(
            f"Expected TargetSupervisionRecord; got {type(sup).__name__}"
        )
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(sup.target_id, "target_id"), "target_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(sup.family_id, "family_id"), "family_id")
    part = validate_partition(sup.partition)
    validate_iso_date_in_partition(sup.release_date, part)
    require_valid_sha256_hex(sup.pool_manifest_sha256, "pool_manifest_sha256")
    require_valid_sha256_hex(sup.supervision_sha256, "supervision_sha256")

    if len(sup.slots) != STRICT_POOL_SIZE:
        raise TrackB1ContractError(
            f"TargetSupervisionRecord `{sup.target_id}` must have {STRICT_POOL_SIZE} slots"
        )
    for expected_s, sl in enumerate(sup.slots):
        if not isinstance(sl, SlotSupervisionRecord):
            raise TrackB1ContractError("Invalid SlotSupervisionRecord element")
        if sl.target_id != sup.target_id:
            raise TrackB1IntegrityError(
                f"SlotSupervisionRecord target_id mismatch on `{sup.target_id}` slot {expected_s}"
            )
        if isinstance(sl.slot_id, bool) or sl.slot_id != expected_s:
            raise TrackB1IntegrityError(
                f"SlotSupervisionRecord slot_id mismatch on `{sup.target_id}` index {expected_s}: got {sl.slot_id!r}"
            )
        require_valid_sha256_hex(sl.coords_sha256, f"sup[{sup.target_id}].slot[{expected_s}].coords_sha256")
        validate_nonempty_str(
            sl.raw_delivery_event_id,
            f"sup[{sup.target_id}].slot[{expected_s}].raw_delivery_event_id",
        )
        validate_utility_status_pair(
            sl.raw_status,
            sl.raw_pr_dockq,
            field_prefix=f"sup[{sup.target_id}].slot[{expected_s}].raw_pr_dockq",
        )
        if sl.localrel_status is None and sl.localrel_pr_dockq is None:
            if sl.localrel_delivery_event_id is not None:
                raise TrackB1ContractError(
                    f"localrel_delivery_event_id set without localrel_status on `{sup.target_id}` slot {expected_s}"
                )
        else:
            validate_utility_status_pair(
                sl.localrel_status,
                sl.localrel_pr_dockq,
                field_prefix=f"sup[{sup.target_id}].slot[{expected_s}].localrel_pr_dockq",
            )
            validate_nonempty_str(
                sl.localrel_delivery_event_id,
                f"sup[{sup.target_id}].slot[{expected_s}].localrel_delivery_event_id",
            )

    actual_sha = compute_target_supervision_sha256(
        target_id=sup.target_id,
        family_id=sup.family_id,
        partition=sup.partition,
        release_date=sup.release_date,
        pool_manifest_sha256=sup.pool_manifest_sha256,
        slots=sup.slots,
    )
    if actual_sha != sup.supervision_sha256:
        raise TrackB1IntegrityError(
            f"TargetSupervisionRecord `{sup.target_id}` supervision_sha256 mismatch: "
            f"declared `{sup.supervision_sha256}`, computed `{actual_sha}`"
        )
    return sup


def verify_supervision_table_integrity(supervision: SupervisionTable) -> SupervisionTable:
    """Re-verify every target record and overall table_sha256 on a SupervisionTable."""
    if not isinstance(supervision, SupervisionTable):
        raise TrackB1ContractError(
            f"Expected SupervisionTable; got {type(supervision).__name__}"
        )
    if supervision.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"SupervisionTable schema_version `{supervision.schema_version}` != `{SCHEMA_VERSION}`"
        )
    part = validate_partition(supervision.partition)
    validate_no_forbidden_benchmark_tag(
        validate_nonempty_str(supervision.registry_id, "registry_id"), "registry_id"
    )
    require_valid_sha256_hex(supervision.table_sha256, "table_sha256")
    for tid, rec in supervision.targets.items():
        verify_target_supervision_integrity(rec)
        if rec.target_id != tid:
            raise TrackB1IntegrityError(
                f"SupervisionTable key `{tid}` != record target_id `{rec.target_id}`"
            )
        if rec.partition != part:
            raise TrackB1IntegrityError(
                f"SupervisionTable target `{tid}` partition `{rec.partition}` != table `{part}`"
            )
    actual_tbl_sha = compute_supervision_table_sha256(
        schema_version=supervision.schema_version,
        partition=supervision.partition,
        registry_id=supervision.registry_id,
        targets=supervision.targets,
    )
    if actual_tbl_sha != supervision.table_sha256:
        raise TrackB1IntegrityError(
            f"SupervisionTable table_sha256 mismatch: declared `{supervision.table_sha256}`, "
            f"computed `{actual_tbl_sha}`"
        )
    return supervision
