"""Phase 7 Track B1 Fail-Closed Data Contracts, Constants, and Integrity Helpers.

100% standalone module for Phase 7 Track B1 (Same-Base Raw protenix-v2.pt RNP
Pairwise Reranker). Pure CPU, zero network, zero GPU, zero legacy imports, and
zero `ast.Assert` statements (all runtime invariants fail closed via explicit
exceptions).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Frozen Track B1 Constants (Codex #1 §451.5/§453.4 & Codex #2 §279/§281/§283)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: str = "phase7_trackb1_v1"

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

# Pre-Locked Model Roster & Hyperparameter Grid
PRIMARY_MODEL_ID: str = "B1_45"
LOCKED_MODEL_IDS: Tuple[str, ...] = (
    "B0_native",
    "B0_phys",
    "B1_19",
    "B1_33",
    "B1_45",
)
L2_REG_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)

# Physical Geometry Constants (Reference-Free)
CLASH_CUTOFF_A: float = 2.0
CLASH_THRESHOLD_PER_ATOM: float = 0.005
O3P_MIN_DIST_A: float = 1.45
O3P_MAX_DIST_A: float = 1.78
O3P_IDEAL_DIST_A: float = 1.607
B0_PHYS_MAX_O3P_BAD_FRAC: float = 0.05

# Statistical Gate Constants
TIE_EPSILON: float = 1e-12
MIN_NONZERO_BLOCKS_ALPHA_005: int = 6
MIN_NONZERO_BLOCKS_ALPHA_0025: int = 7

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

# Forbidden Sealed Benchmark & Track A Contamination Markers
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
    """Base fail-closed error for Phase 7 Track B1 contract violations."""


class TrackB1LeakageError(TrackB1ContractError):
    """Raised when supervision, reference, sealed, or cross-track leakage is detected."""


class TrackB1IntegrityError(TrackB1ContractError):
    """Raised on SHA-256 mismatch, NaN/Inf corruption, or schema/cardinality violation."""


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
        # Normalize -0.0 to 0.0 for deterministic canonical JSON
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
        # Canonicalize -0.0 to +0.0 before hashing
        a = np.where(a == 0.0, 0.0, a).astype(np.dtype(a.dtype).newbyteorder("<"), copy=False)
    else:
        a = np.ascontiguousarray(a, dtype=np.dtype(a.dtype).newbyteorder("<"))
    header = f"dtype={a.dtype.str};shape={a.shape};".encode("ascii")
    h = hashlib.sha256()
    h.update(header)
    h.update(np.ascontiguousarray(a).tobytes(order="C"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Temporal Window, Firewall, & Contamination Guards
# ---------------------------------------------------------------------------


def validate_nonempty_str(value: Any, field_name: str) -> str:
    """Require a non-empty stripped string."""
    if not isinstance(value, str) or not value.strip():
        raise TrackB1ContractError(
            f"Field `{field_name}` must be a non-empty string; got {value!r}"
        )
    return value


def validate_no_forbidden_benchmark_tag(value: str, field_name: str) -> str:
    """Fail closed if a string references any sealed benchmark or Track A namespace."""
    low = value.lower()
    for marker in FORBIDDEN_BENCHMARK_MARKERS:
        if marker in low:
            raise TrackB1LeakageError(
                f"Forbidden sealed/Track-A marker `{marker}` detected in `{field_name}`={value!r}"
            )
    return value


def validate_partition(partition: Any) -> str:
    """Validate Track B1 partition tag (`DEV` or `TEST`)."""
    if not isinstance(partition, str) or partition not in VALID_PARTITIONS:
        raise TrackB1ContractError(
            f"Invalid Track B1 partition `{partition!r}`; must be one of {VALID_PARTITIONS}"
        )
    return partition


def validate_iso_date_in_partition(release_date: Any, partition: str) -> str:
    """Enforce strict ISO YYYY-MM-DD release date inside Track B1 partition window."""
    part = validate_partition(partition)
    if not isinstance(release_date, str) or not _ISO_DATE_RE.match(release_date):
        raise TrackB1ContractError(
            f"Invalid ISO release_date `{release_date!r}`; expected strict YYYY-MM-DD"
        )
    try:
        parsed = _dt.date.fromisoformat(release_date)
    except ValueError as exc:
        raise TrackB1ContractError(
            f"Invalid calendar release_date `{release_date!r}`: {exc}"
        ) from exc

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
    return release_date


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
# Data Structures (Blind Topology, Blind Candidate Pool, Supervision Records)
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
    if not isinstance(topo.n_tokens, int) or topo.n_tokens <= 0:
        raise TrackB1ContractError(f"n_tokens must be positive int; got {topo.n_tokens!r}")
    if not isinstance(topo.n_atoms, int) or topo.n_atoms <= 0:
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

    # Verify equivalent copies of each entity have identical residue & atom-role layout
    chain_tokens: Dict[Tuple[int, int], list[int]] = {}
    for t_idx in range(topo.n_tokens):
        key = (int(tent[t_idx]), int(tasym[t_idx]))
        chain_tokens.setdefault(key, []).append(t_idx)

    # Check unique atom_role_in_token per token
    token_atom_roles: Dict[int, list[int]] = {t: [] for t in range(topo.n_tokens)}
    for a_idx in range(topo.n_atoms):
        token_atom_roles[int(a2t[a_idx])].append(int(arole[a_idx]))
    for t_idx, roles in token_atom_roles.items():
        if len(roles) != len(set(roles)):
            raise TrackB1IntegrityError(
                f"Duplicate atom_role_in_token inside token {t_idx}"
            )

    # Ensure each (asym_id) maps to a single entity_id
    asym_to_entity: Dict[int, int] = {}
    for ent_id, asym_id in chain_tokens.keys():
        if asym_id in asym_to_entity and asym_to_entity[asym_id] != ent_id:
            raise TrackB1IntegrityError(
                f"Chain asym_id {asym_id} mixes multiple entity_ids"
            )
        asym_to_entity[asym_id] = ent_id

    # Verify all copies of the same entity_id have identical token signatures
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
    localrel_status: Optional[str] = None
    localrel_pr_dockq: Optional[float] = None


@dataclass(frozen=True)
class TargetSupervisionRecord:
    """Strict 10-slot supervision record bound to one target and family."""

    target_id: str
    family_id: str
    partition: str
    slots: Tuple[SlotSupervisionRecord, ...]
    supervision_sha256: str


@dataclass(frozen=True)
class SupervisionTable:
    """Isolated supervision table; NEVER imported or touched by blind inference."""

    schema_version: str
    partition: str
    targets: Mapping[str, TargetSupervisionRecord]
    table_sha256: str


def compute_target_supervision_sha256(
    *,
    target_id: str,
    family_id: str,
    partition: str,
    slots: Sequence[SlotSupervisionRecord],
) -> str:
    """Compute canonical SHA-256 over one TargetSupervisionRecord."""
    ordered = sorted(slots, key=lambda s: int(s.slot_id))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "slots": [
            {
                "slot_id": int(s.slot_id),
                "coords_sha256": str(s.coords_sha256),
                "raw_status": str(s.raw_status),
                "raw_pr_dockq": s.raw_pr_dockq,
                "localrel_status": s.localrel_status,
                "localrel_pr_dockq": s.localrel_pr_dockq,
            }
            for s in ordered
        ],
    }
    return sha256_hex_json(payload)


def compute_supervision_table_sha256(
    *,
    schema_version: str,
    partition: str,
    targets: Mapping[str, TargetSupervisionRecord],
) -> str:
    """Compute canonical SHA-256 over an entire SupervisionTable."""
    payload = {
        "schema_version": schema_version,
        "partition": partition,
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
                    f"{field_prefix} must be 0.0 (or None coerced to 0.0) for UNDELIVERED_PHYSICAL_FAILURE; got {value!r}"
                )
            fval = float(value)
            if not math.isfinite(fval) or abs(fval) > 1e-15:
                raise TrackB1ContractError(
                    f"{field_prefix} MUST be exact 0.0 for UNDELIVERED_PHYSICAL_FAILURE; got {fval!r}"
                )
        return status, 0.0
    # STATUS_UNKNOWN_UNMEASURED
    if value is not None:
        raise TrackB1ContractError(
            f"{field_prefix} MUST be None (`?`) for UNKNOWN_UNMEASURED; got {value!r}"
        )
    return status, None
