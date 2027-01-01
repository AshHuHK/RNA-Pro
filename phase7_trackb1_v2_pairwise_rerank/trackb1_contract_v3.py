"""Phase 7 Track B1 V3 Fail-Closed Data Contracts, Locked Protocol Roster, Attested Failures, & Receipts.

100% standalone module for Phase 7 Track B1 V3 (Same-Base Raw protenix-v2.pt RNP
Pairwise Reranker). Pure CPU, zero network, zero GPU, zero legacy imports, and
zero `ast.Assert` statements (all runtime invariants fail closed via explicit
exceptions).

Hardening upgrades over V2 (Codex #1 §457.3 #2 / §457.4 / §457.1 & Codex #2 §287 #1/#2/#4):
  - B1.V3-1: Locks protocol parameters (`alpha`, `alpha_exact`, `min_m`, `exact_max_m = 36`,
    `low_power_review_max_G = 9`) directly INSIDE `EnrolledRoster` and `enrolled_roster_sha256`,
    and defines cryptographically verified receipts & attestations (`AdapterPrecheckReceipt`,
    `ExposureReceipt`, `ExchangeabilityAttestation`, `LowPowerReviewReceipt`, `DevRefitReceipt`,
    `ArmProvenanceReceipt`) plus `STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS`.
  - B1.V3-2: Shared deterministic `make_family_grouped_folds`, `freeze_outer_fold_assignment`,
    and `simulate_nested_cv_feasibility` verifying EVERY actual outer training fit, EVERY actual
    inner training fit, and EVERY full-DEV final-refit inner fit has `>= 2` active training
    families (`STOP_AT_ADAPTER (INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES)`).
  - B1.V3-3: Dedicated `AttestedFailureRecord` (`ATTESTED_POOL_GEN_FAILURE`,
    `ATTESTED_UNDELIVERED_FAILURE`, `ATTESTED_INFRA_UNKNOWN`) integrated into `EnrolledRoster`
    and `SupervisionTable` so proven pool/delivery/infra failures preserve planned `G` with
    exact `0.0` or `?` WITHOUT fabricating fake 10-slot pools or fake rankings.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

# ---------------------------------------------------------------------------
# Frozen Track B1 V3 Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "phase7_trackb1_v3"
DEFAULT_REGISTRY_ID: str = "dualtrack_registry_v3"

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
BASELINE_MODEL_IDS: Tuple[str, ...] = ("B0_native", "B0_phys")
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
LOCKED_PRIMARY_ALPHA: float = 0.05
LOCKED_PRIMARY_ALPHA_FRAC: Fraction = Fraction(1, 20)
LOCKED_PRIMARY_ALPHA_EXACT: str = "1/20"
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

# Dedicated Attested Failure Record Classes (B1.V3-3)
FAILURE_CLASS_POOL_GEN: str = "ATTESTED_POOL_GEN_FAILURE"
FAILURE_CLASS_UNDELIVERED: str = "ATTESTED_UNDELIVERED_FAILURE"
FAILURE_CLASS_INFRA_UNKNOWN: str = "ATTESTED_INFRA_UNKNOWN"
VALID_ATTESTED_FAILURE_CLASSES: frozenset[str] = frozenset(
    {
        FAILURE_CLASS_POOL_GEN,
        FAILURE_CLASS_UNDELIVERED,
        FAILURE_CLASS_INFRA_UNKNOWN,
    }
)
ATTESTED_FAILURE_DISPOSITION_BY_CLASS: Mapping[str, str] = {
    FAILURE_CLASS_POOL_GEN: "0.0",
    FAILURE_CLASS_UNDELIVERED: "0.0",
    FAILURE_CLASS_INFRA_UNKNOWN: "?",
}

# Explicit Status Enums (Pre-Test, Post-Unblind, & Unmet Preconditions)
STATUS_STOP_AT_ADAPTER: str = "STOP_AT_ADAPTER"
STATUS_READY_FOR_LOCKED_EVAL: str = "READY_FOR_LOCKED_EVAL"
PRECHECK_STATUS_PASS: str = "PASS"
PRECHECK_STATUS_STOP: str = "STOP_AT_ADAPTER"
STOP_REASON_INFEASIBLE_NESTED_CV: str = "INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES"

STATUS_NO_ESTIMAND: str = "NO_ESTIMAND"
STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND: str = "INSUFFICIENT_RESOLUTION_POST_UNBLIND"
STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS: str = "DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS"
STATUS_RESOLVED: str = "RESOLVED"

# Low-Power Review Decisions (Mandatory Pre-Unblinding when 6 <= G_test <= 9)
LOW_POWER_DECISION_PROCEED: str = "PROCEED_CONFIRMATORY"
LOW_POWER_DECISION_DOWNGRADE: str = "DOWNGRADE_DESCRIPTIVE"
VALID_LOW_POWER_DECISIONS: frozenset[str] = frozenset(
    {LOW_POWER_DECISION_PROCEED, LOW_POWER_DECISION_DOWNGRADE}
)

# Signed Arm Provenance Kinds (B1.V3-1)
PROVENANCE_FROZEN_LEARNED_MODEL: str = "FROZEN_LEARNED_MODEL"
PROVENANCE_SIGNED_DETERMINISTIC_BASELINE: str = "SIGNED_DETERMINISTIC_BASELINE"
VALID_ARM_PROVENANCE_KINDS: frozenset[str] = frozenset(
    {PROVENANCE_FROZEN_LEARNED_MODEL, PROVENANCE_SIGNED_DETERMINISTIC_BASELINE}
)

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

# Forbidden Sealed Benchmark, Hard-Excluded Panel (H80/Card5/Card6), & Track A Contamination Markers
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
_FRAC_RE = re.compile(r"^-?\d+/\d+$")

NumericExactInput = Union[int, float, Fraction, np.integer, np.floating]


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions (Zero `ast.Assert`; all subclass ValueError)
# ---------------------------------------------------------------------------


class TrackB1ContractError(ValueError):
    """Base fail-closed error for Phase 7 Track B1 V3 contract violations."""


class TrackB1LeakageError(TrackB1ContractError):
    """Raised when supervision, reference, sealed, or cross-track leakage is detected."""


class TrackB1IntegrityError(TrackB1ContractError):
    """Raised on SHA-256 mismatch, NaN/Inf corruption, or schema/cardinality violation."""


class TrackB1InfeasibleTrainingError(TrackB1ContractError):
    """Raised when DEV training/nested CV is infeasible (e.g., any fit < 2 active families)."""


# ---------------------------------------------------------------------------
# Exact Fixed-Point Rational Helpers (Shared by Contract & Evaluator)
# ---------------------------------------------------------------------------


def to_exact_fixed_point(value: NumericExactInput, *, field_name: str = "value") -> Fraction:
    """Convert numeric input to exact rational at locked `FIXED_POINT_SCALE = 10**12`.

    - `Fraction` inputs are preserved losslessly without re-quantization.
    - Exact integer inputs become `Fraction(int(value), 1)`.
    - Float inputs are quantized monotonically via exact round-half-to-even
      `round(Fraction(float(value)) * 10**12) / 10**12` (distinct from arbitrary
      decimal rationals; eliminates IEEE-754 drift at 1e-12 resolution while
      preserving exact coordinatewise monotonicity on locked float64 inputs).
    """
    if isinstance(value, bool) or value is None:
        raise TrackB1IntegrityError(f"`{field_name}` cannot be bool or None; got {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise TrackB1IntegrityError(f"Non-finite `{field_name}`={fv!r}")
        scaled_int = round(Fraction(fv) * FIXED_POINT_SCALE)
        return Fraction(int(scaled_int), FIXED_POINT_SCALE)
    raise TrackB1ContractError(
        f"`{field_name}` must be int, float, or Fraction; got {type(value).__name__}"
    )


def fraction_to_str(fr: Optional[Fraction]) -> Optional[str]:
    """Serialize a Fraction as reduced canonical `numerator/denominator`."""
    if fr is None:
        return None
    return f"{fr.numerator}/{fr.denominator}"


def parse_exact_fraction_str(value: Any, field_name: str = "fraction") -> Fraction:
    """Strictly parse a reduced canonical `num/den` rational string."""
    if not isinstance(value, str) or not _FRAC_RE.match(value):
        raise TrackB1IntegrityError(
            f"Field `{field_name}` must be canonical `num/den` string; got {value!r}"
        )
    num_s, den_s = value.split("/")
    den = int(den_s)
    if den <= 0:
        raise TrackB1IntegrityError(f"Field `{field_name}` denominator must be > 0; got {value!r}")
    fr = Fraction(int(num_s), den)
    if f"{fr.numerator}/{fr.denominator}" != value:
        raise TrackB1IntegrityError(
            f"Field `{field_name}` must be reduced canonical fraction; got `{value}`, "
            f"expected `{fr.numerator}/{fr.denominator}`"
        )
    return fr


def min_blocks_for_alpha_exact(alpha_frac: Fraction) -> int:
    """Smallest integer k >= 1 such that exact two-sided minimum p = 2 / 2^k <= alpha_frac."""
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha_frac!r}")
    k = 1
    while Fraction(2, 1 << k) > alpha_frac:
        k += 1
    return k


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

    chain_tokens: Dict[Tuple[int, int], List[int]] = {}
    for t_idx in range(topo.n_tokens):
        key = (int(tent[t_idx]), int(tasym[t_idx]))
        chain_tokens.setdefault(key, []).append(t_idx)

    token_atom_roles: Dict[int, List[int]] = {t: [] for t in range(topo.n_tokens)}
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
# Dedicated AttestedFailureRecord (B1.V3-3: Preserves Planned G Without Fake Pools)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttestedFailureRecord:
    """Explicit attested failure record preserving planned G with U=0.0 or `?` without fake pools.

    Connects B77-82 and B204-205:
      - `ATTESTED_POOL_GEN_FAILURE` / `ATTESTED_UNDELIVERED_FAILURE` -> `utility_disposition = "0.0"`
      - `ATTESTED_INFRA_UNKNOWN` -> `utility_disposition = "?"` (conservative `[-1, +1]` diff; NEVER cancels!)
      - Unattested missing pool / short pool / integrity corruption STILL fails closed with whole-run halt!
    """

    schema_version: str
    target_id: str
    family_id: str
    partition: str
    release_date: str
    registry_id: str
    base_checkpoint_sha256: str
    failure_class: str
    utility_disposition: str
    provenance_sha256: str
    record_sha256: str


def compute_attested_failure_sha256(
    *,
    schema_version: str,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    registry_id: str,
    base_checkpoint_sha256: str,
    failure_class: str,
    utility_disposition: str,
    provenance_sha256: str,
) -> str:
    """Compute canonical SHA-256 over an AttestedFailureRecord."""
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "target_id": target_id,
            "family_id": family_id,
            "partition": partition,
            "release_date": release_date,
            "registry_id": registry_id,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "failure_class": failure_class,
            "utility_disposition": utility_disposition,
            "provenance_sha256": provenance_sha256,
        }
    )


def verify_attested_failure_record_integrity(rec: AttestedFailureRecord) -> AttestedFailureRecord:
    """Fail-closed integrity verification of an AttestedFailureRecord."""
    if not isinstance(rec, AttestedFailureRecord):
        raise TrackB1ContractError(
            f"Expected AttestedFailureRecord; got {type(rec).__name__}"
        )
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"AttestedFailureRecord schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(rec.target_id, "target_id"), "target_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(rec.family_id, "family_id"), "family_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(rec.registry_id, "registry_id"), "registry_id")
    part = validate_partition(rec.partition)
    validate_iso_date_in_partition(rec.release_date, part)
    if rec.base_checkpoint_sha256 != BASE_CHECKPOINT_SHA256:
        raise TrackB1IntegrityError(
            f"AttestedFailureRecord `{rec.target_id}` base_checkpoint_sha256 mismatch"
        )
    if rec.failure_class not in VALID_ATTESTED_FAILURE_CLASSES:
        raise TrackB1ContractError(
            f"Invalid failure_class `{rec.failure_class!r}`; valid={sorted(VALID_ATTESTED_FAILURE_CLASSES)}"
        )
    expected_disp = ATTESTED_FAILURE_DISPOSITION_BY_CLASS[rec.failure_class]
    if rec.utility_disposition != expected_disp:
        raise TrackB1ContractError(
            f"AttestedFailureRecord `{rec.target_id}` failure_class `{rec.failure_class}` "
            f"requires utility_disposition `{expected_disp}`; got `{rec.utility_disposition!r}`"
        )
    require_valid_sha256_hex(rec.provenance_sha256, f"attested_failure[{rec.target_id}].provenance_sha256")
    require_valid_sha256_hex(rec.record_sha256, f"attested_failure[{rec.target_id}].record_sha256")
    actual_sha = compute_attested_failure_sha256(
        schema_version=rec.schema_version,
        target_id=rec.target_id,
        family_id=rec.family_id,
        partition=rec.partition,
        release_date=rec.release_date,
        registry_id=rec.registry_id,
        base_checkpoint_sha256=rec.base_checkpoint_sha256,
        failure_class=rec.failure_class,
        utility_disposition=rec.utility_disposition,
        provenance_sha256=rec.provenance_sha256,
    )
    if actual_sha != rec.record_sha256:
        raise TrackB1IntegrityError(
            f"AttestedFailureRecord `{rec.target_id}` record_sha256 mismatch: "
            f"declared `{rec.record_sha256}`, computed `{actual_sha}`"
        )
    return rec


def build_attested_failure_record(
    *,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    failure_class: str,
    provenance_sha256: str,
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> AttestedFailureRecord:
    """Construct and cryptographically verify an AttestedFailureRecord."""
    if failure_class not in VALID_ATTESTED_FAILURE_CLASSES:
        raise TrackB1ContractError(
            f"Invalid failure_class `{failure_class!r}`; valid={sorted(VALID_ATTESTED_FAILURE_CLASSES)}"
        )
    disp = ATTESTED_FAILURE_DISPOSITION_BY_CLASS[failure_class]
    rec_sha = compute_attested_failure_sha256(
        schema_version=SCHEMA_VERSION,
        target_id=target_id,
        family_id=family_id,
        partition=partition,
        release_date=release_date,
        registry_id=registry_id,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        failure_class=failure_class,
        utility_disposition=disp,
        provenance_sha256=provenance_sha256,
    )
    rec = AttestedFailureRecord(
        schema_version=SCHEMA_VERSION,
        target_id=target_id,
        family_id=family_id,
        partition=partition,
        release_date=release_date,
        registry_id=registry_id,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        failure_class=failure_class,
        utility_disposition=disp,
        provenance_sha256=provenance_sha256,
        record_sha256=rec_sha,
    )
    return verify_attested_failure_record_integrity(rec)


# ---------------------------------------------------------------------------
# Pre-Locked Enrolled Roster (B1.V3-1 Locked Protocol + B1.V3-3 Attested Failures)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnrolledTargetEntry:
    """One pre-locked enrolled S=10 pool target binding identity, window, pool SHA, & 10 slot SHAs."""

    target_id: str
    family_id: str
    partition: str
    release_date: str
    pool_manifest_sha256: str
    slot_coords_sha256: Tuple[str, ...]


@dataclass(frozen=True)
class EnrolledRoster:
    """Pre-locked evaluation/training roster locking protocol parameters, pools, & attested failures."""

    schema_version: str
    roster_id: str
    registry_id: str
    eval_mode: str
    partition: str
    release_date_min: Optional[str]
    release_date_max: str
    base_checkpoint_sha256: str
    alpha: float
    alpha_exact: str
    min_m: int
    exact_max_m: int
    low_power_review_max_G: int
    planned_family_ids: Tuple[str, ...]
    targets: Tuple[EnrolledTargetEntry, ...]
    attested_failures: Tuple[AttestedFailureRecord, ...]
    expected_supervision_table_sha256: str
    roster_sha256: str

    @property
    def enrolled_roster_sha256(self) -> str:
        return self.roster_sha256

    def locked_protocol_dict(self) -> Dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "alpha_exact": self.alpha_exact,
            "min_m": int(self.min_m),
            "exact_max_m": int(self.exact_max_m),
            "low_power_review_max_G": int(self.low_power_review_max_G),
        }

    def target_map(self) -> Dict[str, EnrolledTargetEntry]:
        return {entry.target_id: entry for entry in self.targets}

    def attested_failure_map(self) -> Dict[str, AttestedFailureRecord]:
        return {rec.target_id: rec for rec in self.attested_failures}

    def family_to_target_ids(self) -> Dict[str, Tuple[str, ...]]:
        """Map family_id -> sorted S=10 pool target_ids (excluding attested-failure targets)."""
        grouped: Dict[str, List[str]] = {}
        for entry in self.targets:
            grouped.setdefault(entry.family_id, []).append(entry.target_id)
        return {fid: tuple(sorted(tids)) for fid, tids in sorted(grouped.items())}

    def family_to_all_target_ids(self) -> Dict[str, Tuple[str, ...]]:
        """Map family_id -> sorted ALL enrolled target_ids (S=10 pools + attested failures)."""
        grouped: Dict[str, List[str]] = {}
        for entry in self.targets:
            grouped.setdefault(entry.family_id, []).append(entry.target_id)
        for rec in self.attested_failures:
            grouped.setdefault(rec.family_id, []).append(rec.target_id)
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
    alpha: float,
    alpha_exact: str,
    min_m: int,
    exact_max_m: int,
    low_power_review_max_G: int,
    planned_family_ids: Sequence[str],
    targets: Sequence[EnrolledTargetEntry],
    attested_failures: Sequence[AttestedFailureRecord],
    expected_supervision_table_sha256: str,
) -> str:
    """Compute canonical SHA-256 over an EnrolledRoster (including locked protocol & attested failures)."""
    ordered_targets = sorted(targets, key=lambda e: (e.family_id, e.target_id))
    ordered_failures = sorted(attested_failures, key=lambda r: (r.family_id, r.target_id))
    payload = {
        "schema_version": schema_version,
        "roster_id": roster_id,
        "registry_id": registry_id,
        "eval_mode": eval_mode,
        "partition": partition,
        "release_date_min": release_date_min,
        "release_date_max": release_date_max,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "locked_protocol": {
            "alpha": float(alpha),
            "alpha_exact": str(alpha_exact),
            "min_m": int(min_m),
            "exact_max_m": int(exact_max_m),
            "low_power_review_max_G": int(low_power_review_max_G),
        },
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
        "attested_failures": [
            {
                "target_id": r.target_id,
                "family_id": r.family_id,
                "failure_class": r.failure_class,
                "utility_disposition": r.utility_disposition,
                "provenance_sha256": r.provenance_sha256,
                "record_sha256": r.record_sha256,
            }
            for r in ordered_failures
        ],
    }
    return sha256_hex_json(payload)


def compute_roster_pools_digest_sha256(roster: EnrolledRoster) -> str:
    """Deterministic SHA-256 over the exact blind pool manifests + attested failures in a roster."""
    verify_enrolled_roster_integrity(roster)
    ordered_targets = sorted(roster.targets, key=lambda e: (e.family_id, e.target_id))
    ordered_failures = sorted(roster.attested_failures, key=lambda r: (r.family_id, r.target_id))
    return sha256_hex_json(
        {
            "schema_version": roster.schema_version,
            "partition": roster.partition,
            "registry_id": roster.registry_id,
            "base_checkpoint_sha256": roster.base_checkpoint_sha256,
            "pool_manifests": [
                {
                    "target_id": e.target_id,
                    "family_id": e.family_id,
                    "pool_manifest_sha256": e.pool_manifest_sha256,
                    "slot_coords_sha256": list(e.slot_coords_sha256),
                }
                for e in ordered_targets
            ],
            "attested_failure_shas": [
                {"target_id": r.target_id, "record_sha256": r.record_sha256}
                for r in ordered_failures
            ],
        }
    )


def verify_enrolled_roster_integrity(roster: EnrolledRoster) -> EnrolledRoster:
    """Fail-closed integrity verification of an EnrolledRoster (including locked protocol & attested failures)."""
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

    # Validate locked protocol parameters
    alpha_frac = parse_exact_fraction_str(roster.alpha_exact, "alpha_exact")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"EnrolledRoster alpha must lie in (0, 1); got {alpha_frac}")
    if isinstance(roster.alpha, bool) or not math.isfinite(float(roster.alpha)):
        raise TrackB1IntegrityError(f"EnrolledRoster invalid alpha {roster.alpha!r}")
    if abs(float(roster.alpha) - float(alpha_frac)) > 1e-15:
        raise TrackB1IntegrityError(
            f"EnrolledRoster alpha `{roster.alpha}` disagrees with alpha_exact `{roster.alpha_exact}`"
        )
    if isinstance(roster.exact_max_m, bool) or not isinstance(roster.exact_max_m, int):
        raise TrackB1ContractError(f"EnrolledRoster exact_max_m must be int; got {roster.exact_max_m!r}")
    if roster.exact_max_m < 1 or roster.exact_max_m > MAX_EXACT_SIGNFLIP_M:
        raise TrackB1ContractError(
            f"EnrolledRoster exact_max_m={roster.exact_max_m} outside [1, {MAX_EXACT_SIGNFLIP_M}]"
        )
    min_req = min_blocks_for_alpha_exact(alpha_frac)
    if isinstance(roster.min_m, bool) or not isinstance(roster.min_m, int):
        raise TrackB1ContractError(f"EnrolledRoster min_m must be int; got {roster.min_m!r}")
    if roster.min_m < min_req or roster.min_m > roster.exact_max_m:
        raise TrackB1ContractError(
            f"EnrolledRoster min_m={roster.min_m} invalid for alpha={roster.alpha_exact} "
            f"(requires [{min_req}, {roster.exact_max_m}])"
        )
    if (
        isinstance(roster.low_power_review_max_G, bool)
        or not isinstance(roster.low_power_review_max_G, int)
        or roster.low_power_review_max_G < 1
    ):
        raise TrackB1ContractError(
            f"EnrolledRoster low_power_review_max_G must be int >= 1; got {roster.low_power_review_max_G!r}"
        )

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

    for frec in roster.attested_failures:
        verify_attested_failure_record_integrity(frec)
        if frec.partition != part:
            raise TrackB1IntegrityError(
                f"AttestedFailureRecord `{frec.target_id}` partition `{frec.partition}` != roster `{part}`"
            )
        if frec.registry_id != roster.registry_id:
            raise TrackB1IntegrityError(
                f"AttestedFailureRecord `{frec.target_id}` registry_id `{frec.registry_id}` != roster `{roster.registry_id}`"
            )
        if frec.target_id in seen_tids:
            raise TrackB1IntegrityError(
                f"Target `{frec.target_id}` duplicated across targets and attested_failures in EnrolledRoster"
            )
        seen_tids.add(frec.target_id)
        observed_fams.add(frec.family_id)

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
        alpha=roster.alpha,
        alpha_exact=roster.alpha_exact,
        min_m=roster.min_m,
        exact_max_m=roster.exact_max_m,
        low_power_review_max_G=roster.low_power_review_max_G,
        planned_family_ids=roster.planned_family_ids,
        targets=roster.targets,
        attested_failures=roster.attested_failures,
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
    attested_failures: Sequence[AttestedFailureRecord] = (),
    registry_id: str = DEFAULT_REGISTRY_ID,
    alpha: NumericExactInput = LOCKED_PRIMARY_ALPHA,
    min_m: Optional[int] = None,
    exact_max_m: int = MAX_EXACT_SIGNFLIP_M,
    low_power_review_max_G: int = LOW_POWER_REVIEW_MAX_G,
) -> EnrolledRoster:
    """Construct and verify a pre-locked EnrolledRoster with locked protocol fields & attested failures."""
    validate_eval_mode(eval_mode)
    partition = "DEV" if eval_mode == EVAL_MODE_DEV else "TEST"
    date_min: Optional[str] = None if partition == "DEV" else TEST_MIN_RELEASE_DATE
    date_max: str = DEV_MAX_RELEASE_DATE if partition == "DEV" else TEST_MAX_RELEASE_DATE
    require_valid_sha256_hex(expected_supervision_table_sha256, "expected_supervision_table_sha256")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(roster_id, "roster_id"), "roster_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(registry_id, "registry_id"), "registry_id")

    alpha_frac = to_exact_fixed_point(alpha, field_name="alpha")
    if alpha_frac <= 0 or alpha_frac >= 1:
        raise TrackB1ContractError(f"alpha must lie strictly in (0, 1); got {alpha!r}")
    alpha_exact = fraction_to_str(alpha_frac) or ""
    alpha_f = float(alpha_frac)
    resolved_min_m = min_blocks_for_alpha_exact(alpha_frac) if min_m is None else int(min_m)

    entries: List[EnrolledTargetEntry] = []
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

    verified_failures: List[AttestedFailureRecord] = []
    for frec in attested_failures:
        verify_attested_failure_record_integrity(frec)
        if frec.partition != partition:
            raise TrackB1ContractError(
                f"AttestedFailureRecord `{frec.target_id}` partition `{frec.partition}` != `{partition}`"
            )
        if frec.registry_id != registry_id:
            raise TrackB1ContractError(
                f"AttestedFailureRecord `{frec.target_id}` registry_id `{frec.registry_id}` != `{registry_id}`"
            )
        if frec.target_id in seen:
            raise TrackB1ContractError(
                f"Duplicate target_id `{frec.target_id}` across pools and attested_failures"
            )
        seen.add(frec.target_id)
        verified_failures.append(frec)

    entries.sort(key=lambda e: (e.family_id, e.target_id))
    verified_failures.sort(key=lambda r: (r.family_id, r.target_id))
    planned_fams = tuple(sorted({e.family_id for e in entries} | {r.family_id for r in verified_failures}))

    rsha = compute_enrolled_roster_sha256(
        schema_version=SCHEMA_VERSION,
        roster_id=roster_id,
        registry_id=registry_id,
        eval_mode=eval_mode,
        partition=partition,
        release_date_min=date_min,
        release_date_max=date_max,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        alpha=alpha_f,
        alpha_exact=alpha_exact,
        min_m=resolved_min_m,
        exact_max_m=exact_max_m,
        low_power_review_max_G=low_power_review_max_G,
        planned_family_ids=planned_fams,
        targets=entries,
        attested_failures=verified_failures,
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
        alpha=alpha_f,
        alpha_exact=alpha_exact,
        min_m=resolved_min_m,
        exact_max_m=exact_max_m,
        low_power_review_max_G=low_power_review_max_G,
        planned_family_ids=planned_fams,
        targets=tuple(entries),
        attested_failures=tuple(verified_failures),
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
    attested_failures: Mapping[str, AttestedFailureRecord] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.attested_failures is None:
            object.__setattr__(self, "attested_failures", {})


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
    attested_failures: Optional[Mapping[str, AttestedFailureRecord]] = None,
) -> str:
    """Compute canonical SHA-256 over an entire SupervisionTable (including attested failures)."""
    af_map = attested_failures if attested_failures is not None else {}
    payload = {
        "schema_version": schema_version,
        "partition": partition,
        "registry_id": registry_id,
        "target_supervision_shas": {
            tid: targets[tid].supervision_sha256 for tid in sorted(targets.keys())
        },
        "attested_failure_shas": {
            tid: af_map[tid].record_sha256 for tid in sorted(af_map.keys())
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
    """Re-verify every target record, attested failure, disjointness, and overall table_sha256."""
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
    af_map = supervision.attested_failures
    if not isinstance(af_map, Mapping):
        raise TrackB1ContractError("SupervisionTable.attested_failures must be a mapping")
    for tid, frec in af_map.items():
        verify_attested_failure_record_integrity(frec)
        if frec.target_id != tid:
            raise TrackB1IntegrityError(
                f"SupervisionTable attested_failures key `{tid}` != record `{frec.target_id}`"
            )
        if frec.partition != part:
            raise TrackB1IntegrityError(
                f"SupervisionTable attested failure `{tid}` partition `{frec.partition}` != `{part}`"
            )
        if frec.registry_id != supervision.registry_id:
            raise TrackB1IntegrityError(
                f"SupervisionTable attested failure `{tid}` registry_id `{frec.registry_id}` != `{supervision.registry_id}`"
            )
        if tid in supervision.targets:
            raise TrackB1IntegrityError(
                f"Target `{tid}` appears in BOTH SupervisionTable.targets and attested_failures"
            )
    actual_tbl_sha = compute_supervision_table_sha256(
        schema_version=supervision.schema_version,
        partition=supervision.partition,
        registry_id=supervision.registry_id,
        targets=supervision.targets,
        attested_failures=af_map,
    )
    if actual_tbl_sha != supervision.table_sha256:
        raise TrackB1IntegrityError(
            f"SupervisionTable table_sha256 mismatch: declared `{supervision.table_sha256}`, "
            f"computed `{actual_tbl_sha}`"
        )
    return supervision


# ---------------------------------------------------------------------------
# Shared Family-Grouped Folding & Every-Fit Nested-CV Feasibility Simulator (B1.V3-2)
# ---------------------------------------------------------------------------


def make_family_grouped_folds(
    family_ids: Sequence[str],
    *,
    n_folds: int,
    seed: int,
    active_family_ids: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Deterministically assign whole families to balanced folds `0..K-1`.

    Uses SHA-256 ordering (zero dependence on Python hash randomization or global RNG).
    When `active_family_ids` is supplied (training-fold-internal only), active families
    are balanced across folds first; when `active_family_ids is None` (outer-fold freezing),
    assignment depends ONLY on blind family target counts and `seed` (zero label dependence!).
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise TrackB1ContractError(f"n_folds must be int >= 2; got {n_folds!r}")

    fam_counts: Dict[str, int] = {}
    for fid in family_ids:
        fam_counts[str(fid)] = fam_counts.get(str(fid), 0) + 1

    unique_fams = sorted(fam_counts.keys())
    if len(unique_fams) < 2:
        raise TrackB1InfeasibleTrainingError(
            f"STOP_AT_ADAPTER ({STOP_REASON_INFEASIBLE_NESTED_CV}): "
            f"Family-grouped CV requires >= 2 distinct families; got {len(unique_fams)}"
        )

    K = min(n_folds, len(unique_fams))
    active_set = set(active_family_ids) if active_family_ids is not None else set(unique_fams)

    ordered_fams = sorted(
        unique_fams,
        key=lambda f: (
            0 if f in active_set else 1,
            -fam_counts[f],
            sha256_hex_bytes(f"{seed}|{f}".encode("utf-8")),
        ),
    )

    fold_active_counts = [0] * K
    fold_loads = [0] * K
    fold_fam_counts = [0] * K
    assignment: Dict[str, int] = {}
    for fid in ordered_fams:
        if fid in active_set:
            best_fold = min(
                range(K),
                key=lambda k: (fold_active_counts[k], fold_loads[k], fold_fam_counts[k], k),
            )
            fold_active_counts[best_fold] += 1
        else:
            best_fold = min(
                range(K),
                key=lambda k: (fold_loads[k], fold_fam_counts[k], k),
            )
        assignment[fid] = best_fold
        fold_loads[best_fold] += fam_counts[fid]
        fold_fam_counts[best_fold] += 1
    return assignment


@dataclass(frozen=True)
class FrozenOuterFoldAssignment:
    """Label-blind outer-fold assignment frozen ONCE before any OOF mutation checks."""

    schema_version: str
    enrolled_roster_sha256: str
    n_outer_folds_requested: int
    n_outer_folds_actual: int
    outer_seed: int
    fold_assignment: Mapping[str, int]
    assignment_sha256: str


def freeze_outer_fold_assignment(
    enrolled_roster: EnrolledRoster,
    *,
    n_outer_folds: int = 5,
    outer_seed: int = 700,
) -> FrozenOuterFoldAssignment:
    """Freeze whole-family outer folds ONCE from blind DEV roster (ZERO label dependence)."""
    verify_enrolled_roster_integrity(enrolled_roster)
    if enrolled_roster.partition != "DEV" or enrolled_roster.eval_mode != EVAL_MODE_DEV:
        raise TrackB1ContractError(
            f"freeze_outer_fold_assignment requires DEV roster; got `{enrolled_roster.partition}`"
        )
    # Use normal S=10 pool targets for fold balance (all planned families still assigned)
    fam_to_all = enrolled_roster.family_to_all_target_ids()
    expanded: List[str] = []
    for fid in sorted(fam_to_all.keys()):
        expanded.extend([fid] * len(fam_to_all[fid]))
    fold_map = make_family_grouped_folds(
        expanded,
        n_folds=n_outer_folds,
        seed=outer_seed,
        active_family_ids=None,  # Strictly label-blind!
    )
    K_out = max(fold_map.values()) + 1
    ordered_map = {f: int(fold_map[f]) for f in sorted(fold_map.keys())}
    asha = sha256_hex_json(
        {
            "schema_version": SCHEMA_VERSION,
            "enrolled_roster_sha256": enrolled_roster.roster_sha256,
            "n_outer_folds_requested": int(n_outer_folds),
            "n_outer_folds_actual": int(K_out),
            "outer_seed": int(outer_seed),
            "fold_assignment": ordered_map,
        }
    )
    return FrozenOuterFoldAssignment(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        n_outer_folds_requested=int(n_outer_folds),
        n_outer_folds_actual=int(K_out),
        outer_seed=int(outer_seed),
        fold_assignment=ordered_map,
        assignment_sha256=asha,
    )


@dataclass(frozen=True)
class NestedCVFeasibilityAudit:
    """Exact pre-fit simulation audit verifying EVERY actual fit has >= 2 active training families."""

    feasible: bool
    stop_code: Optional[str]
    G_dev_enrolled: int
    G_dev_active: int
    min_active_train_families_required: int
    min_active_outer_train_fit: int
    min_active_inner_train_fit: int
    min_active_final_refit_inner_fit: int
    outer_fold_assignment: Mapping[str, int]
    outer_train_active_counts: Tuple[int, ...]
    inner_train_active_counts: Tuple[Tuple[int, ...], ...]
    final_refit_inner_train_active_counts: Tuple[int, ...]
    violations: Tuple[str, ...]
    audit_sha256: str


def simulate_nested_cv_feasibility(
    *,
    family_target_counts: Mapping[str, int],
    active_family_ids: Sequence[str],
    n_outer_folds: int = 5,
    inner_n_folds: int = 5,
    outer_seed: int = 700,
    inner_seed: int = 701,
    final_refit_inner_n_folds: Optional[int] = None,
    final_refit_inner_seed: Optional[int] = None,
    l2_grid_size: int = len(L2_REG_GRID),
    min_active_train_families: int = MIN_ACTIVE_TRAIN_FAMILIES,
    check_outer_cv: bool = True,
    frozen_outer_fold_map: Optional[Mapping[str, int]] = None,
) -> NestedCVFeasibilityAudit:
    """Simulate exact outer & inner family-grouped folds BEFORE fitting (closes 3->2->1 trap!).

    Verifies that:
      - EVERY actual outer training fit has >= `min_active_train_families` (2) active families,
      - EVERY actual inner training fit inside every outer fold has >= `min_active_train_families` (2),
      - EVERY actual inner training fit in the full-DEV final refit has >= `min_active_train_families` (2).
    """
    if isinstance(min_active_train_families, bool) or not isinstance(min_active_train_families, int) or min_active_train_families < 1:
        raise TrackB1ContractError(f"min_active_train_families must be int >= 1; got {min_active_train_families!r}")
    if isinstance(l2_grid_size, bool) or not isinstance(l2_grid_size, int) or l2_grid_size < 1:
        raise TrackB1ContractError(f"l2_grid_size must be int >= 1; got {l2_grid_size!r}")

    clean_counts: Dict[str, int] = {}
    for fid, cnt in sorted(family_target_counts.items()):
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt <= 0:
            raise TrackB1ContractError(f"Invalid target count {cnt!r} for family `{fid}`")
        clean_counts[str(fid)] = int(cnt)

    unique_fams = sorted(clean_counts.keys())
    active_set = sorted(set(str(f) for f in active_family_ids))
    unknown_active = sorted(set(active_set) - set(unique_fams))
    if unknown_active:
        raise TrackB1ContractError(
            f"active_family_ids contains families absent from family_target_counts: {unknown_active}"
        )

    G_dev_enrolled = len(unique_fams)
    G_dev_active = len(active_set)
    active_lookup = set(active_set)
    violations: List[str] = []

    refit_k = inner_n_folds if final_refit_inner_n_folds is None else final_refit_inner_n_folds
    refit_seed = inner_seed if final_refit_inner_seed is None else final_refit_inner_seed

    expanded_all: List[str] = []
    for fid in unique_fams:
        expanded_all.extend([fid] * clean_counts[fid])

    outer_map: Dict[str, int] = {}
    outer_train_counts: List[int] = []
    inner_train_counts: List[Tuple[int, ...]] = []

    if G_dev_active < min_active_train_families:
        violations.append(
            f"G_dev_active={G_dev_active} < required {min_active_train_families}"
        )

    if check_outer_cv:
        if G_dev_enrolled < 2:
            violations.append(f"G_dev_enrolled={G_dev_enrolled} < 2 required for outer CV")
        else:
            if frozen_outer_fold_map is not None:
                if set(frozen_outer_fold_map.keys()) != set(unique_fams):
                    raise TrackB1IntegrityError(
                        "frozen_outer_fold_map family set does not match DEV families"
                    )
                outer_map = {f: int(frozen_outer_fold_map[f]) for f in unique_fams}
                fold_vals = sorted(set(outer_map.values()))
                if len(fold_vals) < 2 or fold_vals != list(range(len(fold_vals))):
                    raise TrackB1IntegrityError(
                        f"frozen_outer_fold_map must map to contiguous folds 0..K-1 (K>=2); got {fold_vals}"
                    )
            else:
                outer_map = make_family_grouped_folds(
                    expanded_all,
                    n_folds=n_outer_folds,
                    seed=outer_seed,
                    active_family_ids=None,
                )
            K_out = max(outer_map.values()) + 1
            for kf in range(K_out):
                tr_fams = [f for f in unique_fams if outer_map[f] != kf]
                tr_active = [f for f in tr_fams if f in active_lookup]
                outer_train_counts.append(len(tr_active))
                if len(tr_active) < min_active_train_families:
                    violations.append(
                        f"outer_fold={kf}: G_outer_train_active={len(tr_active)} < {min_active_train_families}"
                    )
                if l2_grid_size > 1:
                    if len(tr_fams) < 2:
                        inner_train_counts.append((0,))
                        violations.append(
                            f"outer_fold={kf}: G_outer_train_total={len(tr_fams)} < 2 for inner CV"
                        )
                    else:
                        tr_expanded: List[str] = []
                        for f in tr_fams:
                            tr_expanded.extend([f] * clean_counts[f])
                        in_map = make_family_grouped_folds(
                            tr_expanded,
                            n_folds=inner_n_folds,
                            seed=inner_seed + kf * 17,
                            active_family_ids=tr_active,
                        )
                        K_in = max(in_map.values()) + 1
                        fold_in_counts: List[int] = []
                        for ik in range(K_in):
                            in_tr_act = [
                                f for f in tr_fams if in_map[f] != ik and f in active_lookup
                            ]
                            fold_in_counts.append(len(in_tr_act))
                            if len(in_tr_act) < min_active_train_families:
                                violations.append(
                                    f"outer_fold={kf},inner_fold={ik}: "
                                    f"G_inner_train_active={len(in_tr_act)} < {min_active_train_families}"
                                )
                        inner_train_counts.append(tuple(fold_in_counts))
                else:
                    inner_train_counts.append((len(tr_active),))

    # Full-DEV final refit inner CV simulation
    refit_in_counts: List[int] = []
    if l2_grid_size > 1:
        if G_dev_enrolled < 2:
            refit_in_counts.append(0)
            violations.append(f"final_refit: G_dev_enrolled={G_dev_enrolled} < 2 for inner CV")
        else:
            refit_map = make_family_grouped_folds(
                expanded_all,
                n_folds=refit_k,
                seed=refit_seed,
                active_family_ids=active_set,
            )
            K_refit = max(refit_map.values()) + 1
            for rk in range(K_refit):
                r_tr_act = [f for f in unique_fams if refit_map[f] != rk and f in active_lookup]
                refit_in_counts.append(len(r_tr_act))
                if len(r_tr_act) < min_active_train_families:
                    violations.append(
                        f"final_refit_inner_fold={rk}: "
                        f"G_fit_active={len(r_tr_act)} < {min_active_train_families}"
                    )
    else:
        refit_in_counts.append(G_dev_active)

    min_outer = min(outer_train_counts) if outer_train_counts else (G_dev_active if not check_outer_cv else 0)
    flat_inner = [c for tup in inner_train_counts for c in tup]
    min_inner = min(flat_inner) if flat_inner else (min(refit_in_counts) if refit_in_counts else 0)
    min_refit = min(refit_in_counts) if refit_in_counts else 0

    feasible = len(violations) == 0
    stop_code = (
        None
        if feasible
        else f"{STATUS_STOP_AT_ADAPTER} ({STOP_REASON_INFEASIBLE_NESTED_CV})"
    )
    audit_sha = sha256_hex_json(
        {
            "feasible": feasible,
            "stop_code": stop_code,
            "G_dev_enrolled": G_dev_enrolled,
            "G_dev_active": G_dev_active,
            "min_active_train_families_required": min_active_train_families,
            "min_active_outer_train_fit": min_outer,
            "min_active_inner_train_fit": min_inner,
            "min_active_final_refit_inner_fit": min_refit,
            "outer_fold_assignment": {f: outer_map[f] for f in sorted(outer_map.keys())},
            "outer_train_active_counts": outer_train_counts,
            "inner_train_active_counts": [list(t) for t in inner_train_counts],
            "final_refit_inner_train_active_counts": refit_in_counts,
            "violations": violations,
        }
    )
    return NestedCVFeasibilityAudit(
        feasible=feasible,
        stop_code=stop_code,
        G_dev_enrolled=G_dev_enrolled,
        G_dev_active=G_dev_active,
        min_active_train_families_required=min_active_train_families,
        min_active_outer_train_fit=min_outer,
        min_active_inner_train_fit=min_inner,
        min_active_final_refit_inner_fit=min_refit,
        outer_fold_assignment=outer_map,
        outer_train_active_counts=tuple(outer_train_counts),
        inner_train_active_counts=tuple(inner_train_counts),
        final_refit_inner_train_active_counts=tuple(refit_in_counts),
        violations=tuple(violations),
        audit_sha256=audit_sha,
    )


# ---------------------------------------------------------------------------
# Confirmatory Precondition Receipts & Attestations (B1.V3-1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdapterPrecheckReceipt:
    """Verified pre-test adapter readiness & nested-CV feasibility receipt (NEVER touches TEST labels)."""

    schema_version: str
    precheck_status: str                 # "PASS" or "STOP_AT_ADAPTER"
    readiness_status: str                # "READY_FOR_LOCKED_EVAL" or "STOP_AT_ADAPTER"
    stop_reasons: Tuple[str, ...]
    enrolled_roster_sha256: str
    dev_roster_sha256: Optional[str]
    G_test_planned: int
    n_test_targets_planned: int
    n_test_attested_failures: int
    G_dev_enrolled: int
    G_dev_active: int
    min_active_families_per_outer_train_fit: int
    min_active_families_per_inner_train_fit: int
    min_active_families_per_final_refit_inner_fit: int
    nested_cv_every_fit_feasible: bool
    nested_cv_audit_sha256: str
    protocol_alpha_exact: str
    protocol_min_m: int
    protocol_exact_max_m: int
    protocol_low_power_review_max_G: int
    power_review_flag: str
    receipt_sha256: str


def compute_adapter_precheck_receipt_sha256(rec: AdapterPrecheckReceipt) -> str:
    return sha256_hex_json(
        {
            "schema_version": rec.schema_version,
            "precheck_status": rec.precheck_status,
            "readiness_status": rec.readiness_status,
            "stop_reasons": list(rec.stop_reasons),
            "enrolled_roster_sha256": rec.enrolled_roster_sha256,
            "dev_roster_sha256": rec.dev_roster_sha256,
            "G_test_planned": int(rec.G_test_planned),
            "n_test_targets_planned": int(rec.n_test_targets_planned),
            "n_test_attested_failures": int(rec.n_test_attested_failures),
            "G_dev_enrolled": int(rec.G_dev_enrolled),
            "G_dev_active": int(rec.G_dev_active),
            "min_active_families_per_outer_train_fit": int(rec.min_active_families_per_outer_train_fit),
            "min_active_families_per_inner_train_fit": int(rec.min_active_families_per_inner_train_fit),
            "min_active_families_per_final_refit_inner_fit": int(rec.min_active_families_per_final_refit_inner_fit),
            "nested_cv_every_fit_feasible": bool(rec.nested_cv_every_fit_feasible),
            "nested_cv_audit_sha256": rec.nested_cv_audit_sha256,
            "protocol_alpha_exact": rec.protocol_alpha_exact,
            "protocol_min_m": int(rec.protocol_min_m),
            "protocol_exact_max_m": int(rec.protocol_exact_max_m),
            "protocol_low_power_review_max_G": int(rec.protocol_low_power_review_max_G),
            "power_review_flag": rec.power_review_flag,
        }
    )


def verify_adapter_precheck_receipt_integrity(rec: AdapterPrecheckReceipt) -> AdapterPrecheckReceipt:
    """Fail-closed cryptographic & semantic verification of an AdapterPrecheckReceipt."""
    if not isinstance(rec, AdapterPrecheckReceipt):
        raise TrackB1ContractError(f"Expected AdapterPrecheckReceipt; got {type(rec).__name__}")
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"AdapterPrecheckReceipt schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if rec.precheck_status not in (PRECHECK_STATUS_PASS, PRECHECK_STATUS_STOP):
        raise TrackB1ContractError(f"Invalid precheck_status `{rec.precheck_status!r}`")
    expected_readiness = (
        STATUS_READY_FOR_LOCKED_EVAL if rec.precheck_status == PRECHECK_STATUS_PASS else STATUS_STOP_AT_ADAPTER
    )
    if rec.readiness_status != expected_readiness:
        raise TrackB1IntegrityError(
            f"AdapterPrecheckReceipt readiness_status `{rec.readiness_status}` inconsistent with `{rec.precheck_status}`"
        )
    if rec.precheck_status == PRECHECK_STATUS_PASS and len(rec.stop_reasons) > 0:
        raise TrackB1IntegrityError("PASS precheck receipt cannot carry stop_reasons")
    if rec.precheck_status == PRECHECK_STATUS_STOP and len(rec.stop_reasons) == 0:
        raise TrackB1IntegrityError("STOP_AT_ADAPTER precheck receipt must carry stop_reasons")
    require_valid_sha256_hex(rec.enrolled_roster_sha256, "precheck.enrolled_roster_sha256")
    if rec.dev_roster_sha256 is not None:
        require_valid_sha256_hex(rec.dev_roster_sha256, "precheck.dev_roster_sha256")
    require_valid_sha256_hex(rec.nested_cv_audit_sha256, "precheck.nested_cv_audit_sha256")
    require_valid_sha256_hex(rec.receipt_sha256, "precheck.receipt_sha256")
    parse_exact_fraction_str(rec.protocol_alpha_exact, "precheck.protocol_alpha_exact")
    actual_sha = compute_adapter_precheck_receipt_sha256(rec)
    if actual_sha != rec.receipt_sha256:
        raise TrackB1IntegrityError(
            f"AdapterPrecheckReceipt receipt_sha256 mismatch: declared `{rec.receipt_sha256}`, "
            f"computed `{actual_sha}`"
        )
    return rec


@dataclass(frozen=True)
class ExposureReceipt:
    """Cryptographically signed single-exposure unblinding receipt (NEVER defaults to 1)."""

    schema_version: str
    enrolled_roster_sha256: str
    supervision_table_sha256: str
    frozen_arm_predictions_sha256: Mapping[str, str]
    exposure_count: int
    ledger_entry_id: str
    receipt_sha256: str


def compute_exposure_receipt_sha256(
    *,
    schema_version: str,
    enrolled_roster_sha256: str,
    supervision_table_sha256: str,
    frozen_arm_predictions_sha256: Mapping[str, str],
    exposure_count: int,
    ledger_entry_id: str,
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "enrolled_roster_sha256": enrolled_roster_sha256,
            "supervision_table_sha256": supervision_table_sha256,
            "frozen_arm_predictions_sha256": {
                k: str(frozen_arm_predictions_sha256[k])
                for k in sorted(frozen_arm_predictions_sha256.keys())
            },
            "exposure_count": int(exposure_count),
            "ledger_entry_id": ledger_entry_id,
        }
    )


def verify_exposure_receipt_integrity(rec: ExposureReceipt) -> ExposureReceipt:
    """Fail-closed verification of ExposureReceipt."""
    if not isinstance(rec, ExposureReceipt):
        raise TrackB1ContractError(f"Expected ExposureReceipt; got {type(rec).__name__}")
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"ExposureReceipt schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    require_valid_sha256_hex(rec.enrolled_roster_sha256, "exposure.enrolled_roster_sha256")
    require_valid_sha256_hex(rec.supervision_table_sha256, "exposure.supervision_table_sha256")
    validate_nonempty_str(rec.ledger_entry_id, "exposure.ledger_entry_id")
    if isinstance(rec.exposure_count, bool) or not isinstance(rec.exposure_count, int) or rec.exposure_count < 1:
        raise TrackB1ContractError(f"ExposureReceipt exposure_count must be int >= 1; got {rec.exposure_count!r}")
    if not isinstance(rec.frozen_arm_predictions_sha256, Mapping) or len(rec.frozen_arm_predictions_sha256) == 0:
        raise TrackB1ContractError("ExposureReceipt frozen_arm_predictions_sha256 must be non-empty mapping")
    for k, sha in rec.frozen_arm_predictions_sha256.items():
        validate_nonempty_str(k, "exposure.arm_key")
        require_valid_sha256_hex(sha, f"exposure.frozen_arm_predictions_sha256[{k}]")
    require_valid_sha256_hex(rec.receipt_sha256, "exposure.receipt_sha256")
    actual_sha = compute_exposure_receipt_sha256(
        schema_version=rec.schema_version,
        enrolled_roster_sha256=rec.enrolled_roster_sha256,
        supervision_table_sha256=rec.supervision_table_sha256,
        frozen_arm_predictions_sha256=rec.frozen_arm_predictions_sha256,
        exposure_count=rec.exposure_count,
        ledger_entry_id=rec.ledger_entry_id,
    )
    if actual_sha != rec.receipt_sha256:
        raise TrackB1IntegrityError(
            f"ExposureReceipt receipt_sha256 mismatch: declared `{rec.receipt_sha256}`, computed `{actual_sha}`"
        )
    return rec


def build_exposure_receipt(
    *,
    enrolled_roster: EnrolledRoster,
    supervision_table_sha256: str,
    frozen_arm_predictions_sha256: Mapping[str, str],
    exposure_count: int,
    ledger_entry_id: str,
) -> ExposureReceipt:
    """Construct and cryptographically verify an ExposureReceipt (idempotent for offline replay)."""
    verify_enrolled_roster_integrity(enrolled_roster)
    frozen_clean = {str(k): str(v) for k, v in sorted(frozen_arm_predictions_sha256.items())}
    rsha = compute_exposure_receipt_sha256(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        supervision_table_sha256=supervision_table_sha256,
        frozen_arm_predictions_sha256=frozen_clean,
        exposure_count=exposure_count,
        ledger_entry_id=ledger_entry_id,
    )
    rec = ExposureReceipt(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        supervision_table_sha256=supervision_table_sha256,
        frozen_arm_predictions_sha256=frozen_clean,
        exposure_count=exposure_count,
        ledger_entry_id=ledger_entry_id,
        receipt_sha256=rsha,
    )
    return verify_exposure_receipt_integrity(rec)


@dataclass(frozen=True)
class ExchangeabilityAttestation:
    """Explicit inference-validity / exchangeability attestation (NEVER defaults to True)."""

    schema_version: str
    enrolled_roster_sha256: str
    valid: bool
    registry_disjointness_verified: bool
    composite_nonpositive_null_justified: bool
    model_premise: str
    attestor_id: str
    attestation_sha256: str


def compute_exchangeability_attestation_sha256(
    *,
    schema_version: str,
    enrolled_roster_sha256: str,
    valid: bool,
    registry_disjointness_verified: bool,
    composite_nonpositive_null_justified: bool,
    model_premise: str,
    attestor_id: str,
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "enrolled_roster_sha256": enrolled_roster_sha256,
            "valid": bool(valid),
            "registry_disjointness_verified": bool(registry_disjointness_verified),
            "composite_nonpositive_null_justified": bool(composite_nonpositive_null_justified),
            "model_premise": model_premise,
            "attestor_id": attestor_id,
        }
    )


def verify_exchangeability_attestation_integrity(
    att: ExchangeabilityAttestation,
) -> ExchangeabilityAttestation:
    """Fail-closed verification of ExchangeabilityAttestation."""
    if not isinstance(att, ExchangeabilityAttestation):
        raise TrackB1ContractError(
            f"Expected ExchangeabilityAttestation; got {type(att).__name__}"
        )
    if att.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"ExchangeabilityAttestation schema_version `{att.schema_version}` != `{SCHEMA_VERSION}`"
        )
    require_valid_sha256_hex(att.enrolled_roster_sha256, "exchangeability.enrolled_roster_sha256")
    for bname, bval in (
        ("valid", att.valid),
        ("registry_disjointness_verified", att.registry_disjointness_verified),
        ("composite_nonpositive_null_justified", att.composite_nonpositive_null_justified),
    ):
        if not isinstance(bval, bool):
            raise TrackB1ContractError(f"ExchangeabilityAttestation `{bname}` must be bool")
    validate_nonempty_str(att.model_premise, "exchangeability.model_premise")
    validate_nonempty_str(att.attestor_id, "exchangeability.attestor_id")
    require_valid_sha256_hex(att.attestation_sha256, "exchangeability.attestation_sha256")
    actual_sha = compute_exchangeability_attestation_sha256(
        schema_version=att.schema_version,
        enrolled_roster_sha256=att.enrolled_roster_sha256,
        valid=att.valid,
        registry_disjointness_verified=att.registry_disjointness_verified,
        composite_nonpositive_null_justified=att.composite_nonpositive_null_justified,
        model_premise=att.model_premise,
        attestor_id=att.attestor_id,
    )
    if actual_sha != att.attestation_sha256:
        raise TrackB1IntegrityError(
            f"ExchangeabilityAttestation SHA mismatch: declared `{att.attestation_sha256}`, computed `{actual_sha}`"
        )
    return att


def build_exchangeability_attestation(
    *,
    enrolled_roster: EnrolledRoster,
    valid: bool,
    registry_disjointness_verified: bool,
    composite_nonpositive_null_justified: bool,
    model_premise: str,
    attestor_id: str,
) -> ExchangeabilityAttestation:
    """Construct and cryptographically verify an ExchangeabilityAttestation."""
    verify_enrolled_roster_integrity(enrolled_roster)
    asha = compute_exchangeability_attestation_sha256(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        valid=valid,
        registry_disjointness_verified=registry_disjointness_verified,
        composite_nonpositive_null_justified=composite_nonpositive_null_justified,
        model_premise=model_premise,
        attestor_id=attestor_id,
    )
    att = ExchangeabilityAttestation(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        valid=valid,
        registry_disjointness_verified=registry_disjointness_verified,
        composite_nonpositive_null_justified=composite_nonpositive_null_justified,
        model_premise=model_premise,
        attestor_id=attestor_id,
        attestation_sha256=asha,
    )
    return verify_exchangeability_attestation_integrity(att)


@dataclass(frozen=True)
class LowPowerReviewReceipt:
    """Pre-unblinding low-power review receipt (mandatory whenever 6 <= G_test <= 9)."""

    schema_version: str
    enrolled_roster_sha256: str
    G_test_planned: int
    low_power_review_max_G: int
    decision: str                        # "PROCEED_CONFIRMATORY" or "DOWNGRADE_DESCRIPTIVE"
    recorded_pre_unblinding: bool
    rationale: str
    receipt_sha256: str


def compute_low_power_review_receipt_sha256(
    *,
    schema_version: str,
    enrolled_roster_sha256: str,
    G_test_planned: int,
    low_power_review_max_G: int,
    decision: str,
    recorded_pre_unblinding: bool,
    rationale: str,
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "enrolled_roster_sha256": enrolled_roster_sha256,
            "G_test_planned": int(G_test_planned),
            "low_power_review_max_G": int(low_power_review_max_G),
            "decision": decision,
            "recorded_pre_unblinding": bool(recorded_pre_unblinding),
            "rationale": rationale,
        }
    )


def verify_low_power_review_receipt_integrity(rec: LowPowerReviewReceipt) -> LowPowerReviewReceipt:
    """Fail-closed verification of LowPowerReviewReceipt."""
    if not isinstance(rec, LowPowerReviewReceipt):
        raise TrackB1ContractError(f"Expected LowPowerReviewReceipt; got {type(rec).__name__}")
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"LowPowerReviewReceipt schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    require_valid_sha256_hex(rec.enrolled_roster_sha256, "low_power.enrolled_roster_sha256")
    if isinstance(rec.G_test_planned, bool) or not isinstance(rec.G_test_planned, int) or rec.G_test_planned < 0:
        raise TrackB1ContractError(f"Invalid G_test_planned {rec.G_test_planned!r}")
    if isinstance(rec.low_power_review_max_G, bool) or not isinstance(rec.low_power_review_max_G, int) or rec.low_power_review_max_G < 1:
        raise TrackB1ContractError(f"Invalid low_power_review_max_G {rec.low_power_review_max_G!r}")
    if rec.decision not in VALID_LOW_POWER_DECISIONS:
        raise TrackB1ContractError(
            f"Invalid low-power decision `{rec.decision!r}`; valid={sorted(VALID_LOW_POWER_DECISIONS)}"
        )
    if not isinstance(rec.recorded_pre_unblinding, bool):
        raise TrackB1ContractError("recorded_pre_unblinding must be bool")
    validate_nonempty_str(rec.rationale, "low_power.rationale")
    require_valid_sha256_hex(rec.receipt_sha256, "low_power.receipt_sha256")
    actual_sha = compute_low_power_review_receipt_sha256(
        schema_version=rec.schema_version,
        enrolled_roster_sha256=rec.enrolled_roster_sha256,
        G_test_planned=rec.G_test_planned,
        low_power_review_max_G=rec.low_power_review_max_G,
        decision=rec.decision,
        recorded_pre_unblinding=rec.recorded_pre_unblinding,
        rationale=rec.rationale,
    )
    if actual_sha != rec.receipt_sha256:
        raise TrackB1IntegrityError(
            f"LowPowerReviewReceipt SHA mismatch: declared `{rec.receipt_sha256}`, computed `{actual_sha}`"
        )
    return rec


def build_low_power_review_receipt(
    *,
    enrolled_roster: EnrolledRoster,
    decision: str,
    rationale: str,
    recorded_pre_unblinding: bool = True,
) -> LowPowerReviewReceipt:
    """Construct and verify a pre-unblinding LowPowerReviewReceipt bound to EnrolledRoster."""
    verify_enrolled_roster_integrity(enrolled_roster)
    G_planned = len(enrolled_roster.planned_family_ids)
    rsha = compute_low_power_review_receipt_sha256(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        G_test_planned=G_planned,
        low_power_review_max_G=enrolled_roster.low_power_review_max_G,
        decision=decision,
        recorded_pre_unblinding=recorded_pre_unblinding,
        rationale=rationale,
    )
    rec = LowPowerReviewReceipt(
        schema_version=SCHEMA_VERSION,
        enrolled_roster_sha256=enrolled_roster.roster_sha256,
        G_test_planned=G_planned,
        low_power_review_max_G=enrolled_roster.low_power_review_max_G,
        decision=decision,
        recorded_pre_unblinding=recorded_pre_unblinding,
        rationale=rationale,
        receipt_sha256=rsha,
    )
    return verify_low_power_review_receipt_integrity(rec)


@dataclass(frozen=True)
class DevRefitReceipt:
    """Cryptographic receipt proving single deterministic full-DEV refit of a learned B1_* model."""

    schema_version: str
    model_id: str
    dev_roster_sha256: str
    dev_supervision_table_sha256: str
    model_sha256: str
    standardizer_sha256: str
    selected_l2: float
    inner_n_folds: int
    inner_seed: int
    G_dev_enrolled: int
    G_dev_active: int
    min_inner_train_fit_active_families: int
    single_refit_verified: bool
    receipt_sha256: str


def compute_dev_refit_receipt_sha256(
    *,
    schema_version: str,
    model_id: str,
    dev_roster_sha256: str,
    dev_supervision_table_sha256: str,
    model_sha256: str,
    standardizer_sha256: str,
    selected_l2: float,
    inner_n_folds: int,
    inner_seed: int,
    G_dev_enrolled: int,
    G_dev_active: int,
    min_inner_train_fit_active_families: int,
    single_refit_verified: bool,
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "model_id": model_id,
            "dev_roster_sha256": dev_roster_sha256,
            "dev_supervision_table_sha256": dev_supervision_table_sha256,
            "model_sha256": model_sha256,
            "standardizer_sha256": standardizer_sha256,
            "selected_l2": float(selected_l2),
            "inner_n_folds": int(inner_n_folds),
            "inner_seed": int(inner_seed),
            "G_dev_enrolled": int(G_dev_enrolled),
            "G_dev_active": int(G_dev_active),
            "min_inner_train_fit_active_families": int(min_inner_train_fit_active_families),
            "single_refit_verified": bool(single_refit_verified),
        }
    )


def verify_dev_refit_receipt_integrity(rec: DevRefitReceipt) -> DevRefitReceipt:
    """Fail-closed cryptographic verification of DevRefitReceipt."""
    if not isinstance(rec, DevRefitReceipt):
        raise TrackB1ContractError(f"Expected DevRefitReceipt; got {type(rec).__name__}")
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"DevRefitReceipt schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if rec.model_id not in LEARNED_MODEL_IDS:
        raise TrackB1ContractError(f"Invalid DevRefitReceipt model_id `{rec.model_id}`")
    require_valid_sha256_hex(rec.dev_roster_sha256, "dev_refit.dev_roster_sha256")
    require_valid_sha256_hex(rec.dev_supervision_table_sha256, "dev_refit.dev_supervision_table_sha256")
    require_valid_sha256_hex(rec.model_sha256, "dev_refit.model_sha256")
    require_valid_sha256_hex(rec.standardizer_sha256, "dev_refit.standardizer_sha256")
    require_valid_sha256_hex(rec.receipt_sha256, "dev_refit.receipt_sha256")
    if isinstance(rec.selected_l2, bool) or not math.isfinite(float(rec.selected_l2)) or float(rec.selected_l2) <= 0.0:
        raise TrackB1IntegrityError(f"Invalid DevRefitReceipt selected_l2={rec.selected_l2!r}")
    if not isinstance(rec.single_refit_verified, bool):
        raise TrackB1ContractError("DevRefitReceipt single_refit_verified must be bool")
    actual_sha = compute_dev_refit_receipt_sha256(
        schema_version=rec.schema_version,
        model_id=rec.model_id,
        dev_roster_sha256=rec.dev_roster_sha256,
        dev_supervision_table_sha256=rec.dev_supervision_table_sha256,
        model_sha256=rec.model_sha256,
        standardizer_sha256=rec.standardizer_sha256,
        selected_l2=rec.selected_l2,
        inner_n_folds=rec.inner_n_folds,
        inner_seed=rec.inner_seed,
        G_dev_enrolled=rec.G_dev_enrolled,
        G_dev_active=rec.G_dev_active,
        min_inner_train_fit_active_families=rec.min_inner_train_fit_active_families,
        single_refit_verified=rec.single_refit_verified,
    )
    if actual_sha != rec.receipt_sha256:
        raise TrackB1IntegrityError(
            f"DevRefitReceipt SHA mismatch: declared `{rec.receipt_sha256}`, computed `{actual_sha}`"
        )
    return rec


@dataclass(frozen=True)
class ArmProvenanceReceipt:
    """Signed whole-arm provenance binding predictions to frozen B1_* model OR deterministic B0_* recompute."""

    schema_version: str
    provenance_kind: str                 # FROZEN_LEARNED_MODEL or SIGNED_DETERMINISTIC_BASELINE
    model_id: str
    enrolled_roster_sha256: str
    scoring_timepoint: str
    blind_pools_digest_sha256: str
    predictions_sha256: str
    model_sha256: Optional[str]
    dev_refit_receipt_sha256: Optional[str]
    dev_roster_sha256: Optional[str]
    receipt_sha256: str


def compute_arm_provenance_receipt_sha256(
    *,
    schema_version: str,
    provenance_kind: str,
    model_id: str,
    enrolled_roster_sha256: str,
    scoring_timepoint: str,
    blind_pools_digest_sha256: str,
    predictions_sha256: str,
    model_sha256: Optional[str],
    dev_refit_receipt_sha256: Optional[str],
    dev_roster_sha256: Optional[str],
) -> str:
    return sha256_hex_json(
        {
            "schema_version": schema_version,
            "provenance_kind": provenance_kind,
            "model_id": model_id,
            "enrolled_roster_sha256": enrolled_roster_sha256,
            "scoring_timepoint": scoring_timepoint,
            "blind_pools_digest_sha256": blind_pools_digest_sha256,
            "predictions_sha256": predictions_sha256,
            "model_sha256": model_sha256,
            "dev_refit_receipt_sha256": dev_refit_receipt_sha256,
            "dev_roster_sha256": dev_roster_sha256,
        }
    )


def verify_arm_provenance_receipt_integrity(rec: ArmProvenanceReceipt) -> ArmProvenanceReceipt:
    """Fail-closed verification of ArmProvenanceReceipt."""
    if not isinstance(rec, ArmProvenanceReceipt):
        raise TrackB1ContractError(f"Expected ArmProvenanceReceipt; got {type(rec).__name__}")
    if rec.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"ArmProvenanceReceipt schema_version `{rec.schema_version}` != `{SCHEMA_VERSION}`"
        )
    if rec.provenance_kind not in VALID_ARM_PROVENANCE_KINDS:
        raise TrackB1ContractError(
            f"Invalid provenance_kind `{rec.provenance_kind!r}`; valid={sorted(VALID_ARM_PROVENANCE_KINDS)}"
        )
    if rec.model_id not in LOCKED_MODEL_IDS:
        raise TrackB1ContractError(f"Invalid ArmProvenanceReceipt model_id `{rec.model_id}`")
    validate_timepoint(rec.scoring_timepoint)
    require_valid_sha256_hex(rec.enrolled_roster_sha256, "arm_prov.enrolled_roster_sha256")
    require_valid_sha256_hex(rec.blind_pools_digest_sha256, "arm_prov.blind_pools_digest_sha256")
    require_valid_sha256_hex(rec.predictions_sha256, "arm_prov.predictions_sha256")
    require_valid_sha256_hex(rec.receipt_sha256, "arm_prov.receipt_sha256")

    if rec.provenance_kind == PROVENANCE_FROZEN_LEARNED_MODEL:
        if rec.model_id not in LEARNED_MODEL_IDS:
            raise TrackB1IntegrityError(
                f"FROZEN_LEARNED_MODEL provenance invalid for non-learned model `{rec.model_id}`"
            )
        require_valid_sha256_hex(rec.model_sha256, "arm_prov.model_sha256")
        require_valid_sha256_hex(rec.dev_refit_receipt_sha256, "arm_prov.dev_refit_receipt_sha256")
        require_valid_sha256_hex(rec.dev_roster_sha256, "arm_prov.dev_roster_sha256")
    else:
        if rec.model_id not in BASELINE_MODEL_IDS:
            raise TrackB1IntegrityError(
                f"SIGNED_DETERMINISTIC_BASELINE provenance invalid for learned model `{rec.model_id}`"
            )
        if rec.model_sha256 is not None or rec.dev_refit_receipt_sha256 is not None or rec.dev_roster_sha256 is not None:
            raise TrackB1IntegrityError(
                "SIGNED_DETERMINISTIC_BASELINE must have model_sha256/dev_refit_receipt_sha256/dev_roster_sha256=None"
            )

    actual_sha = compute_arm_provenance_receipt_sha256(
        schema_version=rec.schema_version,
        provenance_kind=rec.provenance_kind,
        model_id=rec.model_id,
        enrolled_roster_sha256=rec.enrolled_roster_sha256,
        scoring_timepoint=rec.scoring_timepoint,
        blind_pools_digest_sha256=rec.blind_pools_digest_sha256,
        predictions_sha256=rec.predictions_sha256,
        model_sha256=rec.model_sha256,
        dev_refit_receipt_sha256=rec.dev_refit_receipt_sha256,
        dev_roster_sha256=rec.dev_roster_sha256,
    )
    if actual_sha != rec.receipt_sha256:
        raise TrackB1IntegrityError(
            f"ArmProvenanceReceipt SHA mismatch: declared `{rec.receipt_sha256}`, computed `{actual_sha}`"
        )
    return rec
