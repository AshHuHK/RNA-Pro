"""Phase 7 Track B1 V3 Fail-Closed Blind Pool Adapter, Attested Failures, Roster & Precheck Receipt.

Strictly separates:
  1. Blind inference loading (`load_blind_target_pool_strict`, JSON file loader/serializer),
     enforcing the fail-closed supervision/reference firewall, strict S=10 pool contract,
     partition date windows, and full SHA-256 verification.
  2. Dedicated `AttestedFailureRecord` loading (`load_attested_failure_record_strict`,
     `load_blind_pool_collection_with_attested_failures_strict`) so proven pool-generation,
     undelivered, or infra-unknown failures preserve planned `G` WITHOUT fabricating fake
     10-slot pools (unattested missing pools / short pools / corruption still fail closed!).
  3. Single-slot integrity/tie diagnostic extraction (`extract_s1_diagnostic_view`),
     strictly marked ineligible for formal S=10 scoring.
  4. Separate supervision loading (`load_supervision_table_strict`), pre-locked protocol roster
     loading (`load_enrolled_roster_strict`), and roster-bound train/eval binding
     (`bind_pools_and_supervision_strict`), used ONLY in training and post-freeze eval.
  5. Strictly pre-test observable adapter pre-check (`run_adapter_precheck`) that simulates
     exact outer-fold AND inner-fold assignments on DEV active families BEFORE fitting (closing
     the `3 -> 2 -> 1` nested-CV trap!) and emits a signed `AdapterPrecheckReceipt`.

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from trackb1_contract_v3 import (  # noqa: E402
    ALLOWED_NATIVE_SCORE_KEYS,
    BASE_CHECKPOINT_SHA256,
    CLASH_CUTOFF_A,
    CLASH_THRESHOLD_PER_ATOM,
    EVAL_MODE_DEV,
    EVAL_MODE_TEST,
    L2_REG_GRID,
    LOCKED_PRIMARY_ALPHA_FRAC,
    MANDATORY_NATIVE_SCORE_KEYS,
    MIN_ACTIVE_TRAIN_FAMILIES,
    MIN_NONZERO_BLOCKS_ALPHA_005,
    O3P_IDEAL_DIST_A,
    O3P_MAX_DIST_A,
    O3P_MIN_DIST_A,
    PRECHECK_STATUS_PASS,
    PRECHECK_STATUS_STOP,
    REQUIRED_SAMPLING_SPEC,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STATUS_READY_FOR_LOCKED_EVAL,
    STATUS_STOP_AT_ADAPTER,
    STOP_REASON_INFEASIBLE_NESTED_CV,
    STRICT_POOL_SIZE,
    TIE_EPSILON,
    AdapterPrecheckReceipt,
    AttestedFailureRecord,
    BlindCandidateRecord,
    BlindTargetPool,
    BlindTopology,
    EnrolledRoster,
    EnrolledTargetEntry,
    FrozenOuterFoldAssignment,
    NestedCVFeasibilityAudit,
    SlotSupervisionRecord,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    canonical_json_bytes,
    compute_adapter_precheck_receipt_sha256,
    compute_pool_manifest_sha256,
    compute_supervision_table_sha256,
    compute_target_supervision_sha256,
    compute_topology_sha256,
    default_raw_delivery_event_id,
    parse_exact_fraction_str,
    require_valid_sha256_hex,
    scan_for_forbidden_blind_keys,
    sha256_hex_array,
    sha256_hex_json,
    simulate_nested_cv_feasibility,
    validate_blind_topology,
    validate_eval_mode,
    validate_iso_date_in_partition,
    validate_no_forbidden_benchmark_tag,
    validate_nonempty_str,
    validate_partition,
    validate_utility_status_pair,
    verify_adapter_precheck_receipt_integrity,
    verify_attested_failure_record_integrity,
    verify_blind_target_pool_integrity,
    verify_enrolled_roster_integrity,
    verify_supervision_table_integrity,
)

# Forbidden fallback keys inside supervision tables (Codex #2 §283: ZERO fallback averaging!)
_FORBIDDEN_SUPERVISION_FALLBACK_KEYS: frozenset[str] = frozenset(
    {
        "rna_fallback_score",
        "interface_fallback_score",
        "fallback_utility",
        "imputed_pr_dockq",
        "fallback_average",
    }
)


def _require_mapping(obj: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise TrackB1ContractError(
            f"`{label}` must be a mapping; got {type(obj).__name__}"
        )
    return obj


def _parse_blind_topology(raw_topo: Any) -> BlindTopology:
    if isinstance(raw_topo, BlindTopology):
        return validate_blind_topology(raw_topo)
    d = _require_mapping(raw_topo, "topology")
    required_keys = (
        "n_tokens",
        "n_atoms",
        "atom_to_token",
        "atom_role_in_token",
        "token_asym_id",
        "token_entity_id",
        "token_entity_res_idx",
        "token_is_rna",
        "token_is_prot",
        "token_c1p_atom_idx",
        "token_ca_atom_idx",
        "covalent_o3p_pairs",
    )
    for k in required_keys:
        if k not in d:
            raise TrackB1ContractError(f"Missing required topology field `{k}`")

    n_tokens = d["n_tokens"]
    n_atoms = d["n_atoms"]
    if isinstance(n_tokens, bool) or not isinstance(n_tokens, int):
        raise TrackB1ContractError(f"topology.n_tokens must be int; got {n_tokens!r}")
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int):
        raise TrackB1ContractError(f"topology.n_atoms must be int; got {n_atoms!r}")

    o3p_raw = np.asarray(d["covalent_o3p_pairs"], dtype=np.int64)
    if o3p_raw.size == 0:
        o3p_arr = np.zeros((0, 2), dtype=np.int64)
    else:
        o3p_arr = o3p_raw

    topo = BlindTopology(
        n_tokens=n_tokens,
        n_atoms=n_atoms,
        atom_to_token=np.asarray(d["atom_to_token"], dtype=np.int64).copy(),
        atom_role_in_token=np.asarray(d["atom_role_in_token"], dtype=np.int64).copy(),
        token_asym_id=np.asarray(d["token_asym_id"], dtype=np.int64).copy(),
        token_entity_id=np.asarray(d["token_entity_id"], dtype=np.int64).copy(),
        token_entity_res_idx=np.asarray(d["token_entity_res_idx"], dtype=np.int64).copy(),
        token_is_rna=np.asarray(d["token_is_rna"], dtype=np.bool_).copy(),
        token_is_prot=np.asarray(d["token_is_prot"], dtype=np.bool_).copy(),
        token_c1p_atom_idx=np.asarray(d["token_c1p_atom_idx"], dtype=np.int64).copy(),
        token_ca_atom_idx=np.asarray(d["token_ca_atom_idx"], dtype=np.int64).copy(),
        covalent_o3p_pairs=o3p_arr.copy(),
    )
    return validate_blind_topology(topo)


def _serialize_blind_topology(topo: BlindTopology) -> Dict[str, Any]:
    validate_blind_topology(topo)
    return {
        "n_tokens": int(topo.n_tokens),
        "n_atoms": int(topo.n_atoms),
        "atom_to_token": topo.atom_to_token.astype(np.int64).tolist(),
        "atom_role_in_token": topo.atom_role_in_token.astype(np.int64).tolist(),
        "token_asym_id": topo.token_asym_id.astype(np.int64).tolist(),
        "token_entity_id": topo.token_entity_id.astype(np.int64).tolist(),
        "token_entity_res_idx": topo.token_entity_res_idx.astype(np.int64).tolist(),
        "token_is_rna": topo.token_is_rna.astype(np.bool_).tolist(),
        "token_is_prot": topo.token_is_prot.astype(np.bool_).tolist(),
        "token_c1p_atom_idx": topo.token_c1p_atom_idx.astype(np.int64).tolist(),
        "token_ca_atom_idx": topo.token_ca_atom_idx.astype(np.int64).tolist(),
        "covalent_o3p_pairs": topo.covalent_o3p_pairs.astype(np.int64).tolist(),
    }


def serialize_blind_target_pool(pool: BlindTargetPool) -> Dict[str, Any]:
    """Serialize a verified BlindTargetPool into a strict JSON-compatible blind dict."""
    verify_blind_target_pool_integrity(pool)
    return {
        "schema_version": pool.schema_version,
        "target_id": pool.target_id,
        "family_id": pool.family_id,
        "partition": pool.partition,
        "release_date": pool.release_date,
        "registry_id": pool.registry_id,
        "base_checkpoint_sha256": pool.base_checkpoint_sha256,
        "input_provenance_sha256": pool.input_provenance_sha256,
        "sampling_spec": pool.sampling_spec,
        "topology": _serialize_blind_topology(pool.topology),
        "topology_sha256": pool.topology_sha256,
        "candidates": [
            {
                "slot_id": int(c.slot_id),
                "target_id": c.target_id,
                "topology_sha256": c.topology_sha256,
                "coords": c.coords.astype(np.float64).tolist(),
                "coords_sha256": c.coords_sha256,
                "native_scores": {
                    k: (None if c.native_scores[k] is None else float(c.native_scores[k]))
                    for k in sorted(c.native_scores.keys())
                },
            }
            for c in pool.candidates
        ],
        "pool_manifest_sha256": pool.pool_manifest_sha256,
    }


def write_blind_pools_json(pools: Sequence[BlindTargetPool], path: Path) -> str:
    """Write blind pools to JSON file (zero supervision fields) and return canonical SHA-256."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pools": [serialize_blind_target_pool(p) for p in pools],
    }
    raw_bytes = canonical_json_bytes(payload)
    path.write_bytes(raw_bytes)
    return sha256_hex_json(payload)


def load_blind_pools_json(
    path: Path,
    *,
    expected_partition: Optional[str] = None,
) -> Tuple[BlindTargetPool, ...]:
    """Read and strictly validate blind pools from a JSON file (fail-closed firewall)."""
    obj = json.loads(path.read_text(encoding="utf-8"))
    d = _require_mapping(obj, "blind_pools_json")
    scan_for_forbidden_blind_keys(d, path="$")
    if d.get("schema_version") != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"blind_pools_json schema_version `{d.get('schema_version')}` != `{SCHEMA_VERSION}`"
        )
    raw_pools = d.get("pools")
    if not isinstance(raw_pools, list):
        raise TrackB1ContractError("blind_pools_json.pools must be a list")
    return load_blind_pool_collection_strict(raw_pools, expected_partition=expected_partition)


def _parse_native_scores(raw_scores: Any, *, slot_id: int) -> Dict[str, Optional[float]]:
    d = _require_mapping(raw_scores, f"candidates[{slot_id}].native_scores")
    out: Dict[str, Optional[float]] = {}
    for k, v in d.items():
        if not isinstance(k, str):
            raise TrackB1ContractError(
                f"native_scores key must be str on slot {slot_id}; got {type(k).__name__}"
            )
        if k not in ALLOWED_NATIVE_SCORE_KEYS:
            raise TrackB1ContractError(
                f"Unexpected native_scores key `{k}` on slot {slot_id}; "
                f"allowed={sorted(ALLOWED_NATIVE_SCORE_KEYS)}"
            )
        if v is None:
            out[k] = None
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise TrackB1IntegrityError(
                    f"native_scores[`{k}`] must be finite float or None on slot {slot_id}; got {v!r}"
                )
            fval = float(v)
            if not math.isfinite(fval):
                raise TrackB1IntegrityError(
                    f"Non-finite native_scores[`{k}`]={fval!r} on slot {slot_id}"
                )
            out[k] = 0.0 if fval == 0.0 else fval

    for mk in MANDATORY_NATIVE_SCORE_KEYS:
        if mk not in out or out[mk] is None:
            raise TrackB1ContractError(
                f"Mandatory native score `{mk}` missing or None on slot {slot_id}"
            )
    return out


def load_blind_target_pool_strict(raw_payload: Mapping[str, Any]) -> BlindTargetPool:
    """Strictly validate and load a single blind S=10 target pool (fail-closed)."""
    payload = _require_mapping(raw_payload, "blind_target_pool")

    # 1. Fail-closed supervision / reference / label firewall
    scan_for_forbidden_blind_keys(payload, path="$")

    # 2. Required manifest fields & schema version
    required_top = (
        "schema_version",
        "target_id",
        "family_id",
        "partition",
        "release_date",
        "registry_id",
        "base_checkpoint_sha256",
        "input_provenance_sha256",
        "sampling_spec",
        "topology",
        "topology_sha256",
        "candidates",
        "pool_manifest_sha256",
    )
    for k in required_top:
        if k not in payload:
            raise TrackB1ContractError(f"Missing required blind pool manifest field `{k}`")

    schema_version = validate_nonempty_str(payload["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"Unsupported schema_version `{schema_version}`; expected `{SCHEMA_VERSION}`"
        )

    target_id = validate_no_forbidden_benchmark_tag(
        validate_nonempty_str(payload["target_id"], "target_id"),
        "target_id",
    )
    family_id = validate_no_forbidden_benchmark_tag(
        validate_nonempty_str(payload["family_id"], "family_id"),
        "family_id",
    )
    registry_id = validate_no_forbidden_benchmark_tag(
        validate_nonempty_str(payload["registry_id"], "registry_id"),
        "registry_id",
    )
    partition = validate_partition(payload["partition"])
    release_date = validate_iso_date_in_partition(payload["release_date"], partition)

    base_sha = require_valid_sha256_hex(
        payload["base_checkpoint_sha256"], "base_checkpoint_sha256"
    )
    if base_sha != BASE_CHECKPOINT_SHA256:
        raise TrackB1IntegrityError(
            f"base_checkpoint_sha256 mismatch: expected `{BASE_CHECKPOINT_SHA256}`, got `{base_sha}`"
        )

    prov_sha = require_valid_sha256_hex(
        payload["input_provenance_sha256"], "input_provenance_sha256"
    )
    if "input_provenance" in payload and payload["input_provenance"] is not None:
        actual_prov_sha = sha256_hex_json(payload["input_provenance"])
        if actual_prov_sha != prov_sha:
            raise TrackB1IntegrityError(
                f"input_provenance_sha256 mismatch: declared `{prov_sha}`, computed `{actual_prov_sha}`"
            )

    sampling_spec = validate_nonempty_str(payload["sampling_spec"], "sampling_spec")
    if sampling_spec != REQUIRED_SAMPLING_SPEC:
        raise TrackB1ContractError(
            f"Invalid sampling_spec `{sampling_spec}`; Track B1 requires `{REQUIRED_SAMPLING_SPEC}`"
        )

    # 3. Validate blind topology & verify topology_sha256
    topo = _parse_blind_topology(payload["topology"])
    declared_topo_sha = require_valid_sha256_hex(payload["topology_sha256"], "topology_sha256")
    actual_topo_sha = compute_topology_sha256(topo)
    if actual_topo_sha != declared_topo_sha:
        raise TrackB1IntegrityError(
            f"topology_sha256 mismatch on `{target_id}`: declared `{declared_topo_sha}`, "
            f"computed `{actual_topo_sha}`"
        )

    # 4. Validate strict S=10 candidates & slot contiguity 0..9
    raw_cands = payload["candidates"]
    if not isinstance(raw_cands, (list, tuple)):
        raise TrackB1ContractError("`candidates` must be a list or tuple of 10 candidate records")
    if len(raw_cands) != STRICT_POOL_SIZE:
        raise TrackB1ContractError(
            f"Strict S=10 pool violation on `{target_id}`: got S={len(raw_cands)}, expected {STRICT_POOL_SIZE}"
        )

    parsed_by_slot: Dict[int, BlindCandidateRecord] = {}
    for idx, rc in enumerate(raw_cands):
        cdict = _require_mapping(rc, f"candidates[{idx}]")
        for req_ck in ("slot_id", "target_id", "topology_sha256", "coords", "coords_sha256", "native_scores"):
            if req_ck not in cdict:
                raise TrackB1ContractError(
                    f"Missing required candidate field `{req_ck}` at candidates[{idx}]"
                )
        slot_id = cdict["slot_id"]
        if isinstance(slot_id, bool) or not isinstance(slot_id, int):
            raise TrackB1ContractError(
                f"Candidate slot_id must be int at candidates[{idx}]; got {slot_id!r}"
            )
        if slot_id < 0 or slot_id >= STRICT_POOL_SIZE:
            raise TrackB1ContractError(
                f"Candidate slot_id `{slot_id}` out of strict range 0..{STRICT_POOL_SIZE - 1}"
            )
        if slot_id in parsed_by_slot:
            raise TrackB1ContractError(
                f"Duplicate candidate slot_id `{slot_id}` inside target `{target_id}`"
            )

        cand_tid = validate_nonempty_str(cdict["target_id"], f"candidates[{idx}].target_id")
        if cand_tid != target_id:
            raise TrackB1IntegrityError(
                f"Cross-pool target_id mismatch on slot {slot_id}: pool=`{target_id}`, candidate=`{cand_tid}`"
            )

        cand_topo_sha = require_valid_sha256_hex(
            cdict["topology_sha256"], f"candidates[{idx}].topology_sha256"
        )
        if cand_topo_sha != actual_topo_sha:
            raise TrackB1IntegrityError(
                f"Cross-slot topology_sha256 mismatch on `{target_id}` slot {slot_id}: "
                f"pool=`{actual_topo_sha}`, candidate=`{cand_topo_sha}`"
            )

        coords_raw = np.asarray(cdict["coords"], dtype=np.float64)
        if coords_raw.ndim != 2 or coords_raw.shape != (topo.n_atoms, 3):
            raise TrackB1IntegrityError(
                f"Candidate coords shape mismatch on `{target_id}` slot {slot_id}: "
                f"got {coords_raw.shape}, expected {(topo.n_atoms, 3)}"
            )
        if not np.all(np.isfinite(coords_raw)):
            raise TrackB1IntegrityError(
                f"Non-finite (NaN/Inf) coordinates detected on `{target_id}` slot {slot_id}"
            )
        coords_clean = np.where(coords_raw == 0.0, 0.0, coords_raw).astype(np.float64, copy=True)

        declared_coords_sha = require_valid_sha256_hex(
            cdict["coords_sha256"], f"candidates[{idx}].coords_sha256"
        )
        actual_coords_sha = sha256_hex_array(coords_clean, dtype=np.float64)
        if actual_coords_sha != declared_coords_sha:
            raise TrackB1IntegrityError(
                f"coords_sha256 mismatch on `{target_id}` slot {slot_id}: "
                f"declared `{declared_coords_sha}`, computed `{actual_coords_sha}`"
            )

        native_scores = _parse_native_scores(cdict["native_scores"], slot_id=slot_id)
        parsed_by_slot[slot_id] = BlindCandidateRecord(
            slot_id=slot_id,
            target_id=cand_tid,
            topology_sha256=cand_topo_sha,
            coords=coords_clean,
            coords_sha256=actual_coords_sha,
            native_scores=native_scores,
        )

    if tuple(sorted(parsed_by_slot.keys())) != REQUIRED_SLOT_IDS:
        raise TrackB1ContractError(
            f"Candidate slots on `{target_id}` are not contiguous 0..9: "
            f"got {sorted(parsed_by_slot.keys())}"
        )

    ordered_candidates = tuple(parsed_by_slot[s] for s in REQUIRED_SLOT_IDS)

    # 5. Verify full pool_manifest_sha256
    declared_manifest_sha = require_valid_sha256_hex(
        payload["pool_manifest_sha256"], "pool_manifest_sha256"
    )
    actual_manifest_sha = compute_pool_manifest_sha256(
        schema_version=schema_version,
        target_id=target_id,
        family_id=family_id,
        partition=partition,
        release_date=release_date,
        registry_id=registry_id,
        base_checkpoint_sha256=base_sha,
        input_provenance_sha256=prov_sha,
        sampling_spec=sampling_spec,
        topology_sha256=actual_topo_sha,
        candidates=ordered_candidates,
    )
    if actual_manifest_sha != declared_manifest_sha:
        raise TrackB1IntegrityError(
            f"pool_manifest_sha256 mismatch on `{target_id}`: "
            f"declared `{declared_manifest_sha}`, computed `{actual_manifest_sha}`"
        )

    return BlindTargetPool(
        schema_version=schema_version,
        target_id=target_id,
        family_id=family_id,
        partition=partition,
        release_date=release_date,
        registry_id=registry_id,
        base_checkpoint_sha256=base_sha,
        input_provenance_sha256=prov_sha,
        sampling_spec=sampling_spec,
        topology=topo,
        topology_sha256=actual_topo_sha,
        candidates=ordered_candidates,
        pool_manifest_sha256=actual_manifest_sha,
    )


def load_blind_pool_collection_strict(
    raw_pools: Sequence[Mapping[str, Any]],
    *,
    expected_partition: Optional[str] = None,
) -> Tuple[BlindTargetPool, ...]:
    """Load and validate a collection of blind S=10 pools with unique target IDs."""
    if expected_partition is not None:
        validate_partition(expected_partition)
    seen_targets: set[str] = set()
    loaded: List[BlindTargetPool] = []
    for raw in raw_pools:
        pool = load_blind_target_pool_strict(raw)
        if expected_partition is not None and pool.partition != expected_partition:
            raise TrackB1ContractError(
                f"Pool `{pool.target_id}` has partition `{pool.partition}`, "
                f"expected `{expected_partition}`"
            )
        if pool.target_id in seen_targets:
            raise TrackB1ContractError(f"Duplicate target_id `{pool.target_id}` in pool collection")
        seen_targets.add(pool.target_id)
        loaded.append(pool)
    loaded.sort(key=lambda p: (p.family_id, p.target_id))
    return tuple(loaded)


# ---------------------------------------------------------------------------
# Dedicated AttestedFailureRecord Loaders (B1.V3-3)
# ---------------------------------------------------------------------------


def load_attested_failure_record_strict(raw_record: Any) -> AttestedFailureRecord:
    """Strictly parse and cryptographically verify an AttestedFailureRecord."""
    if isinstance(raw_record, AttestedFailureRecord):
        return verify_attested_failure_record_integrity(raw_record)
    d = _require_mapping(raw_record, "attested_failure_record")
    required = (
        "schema_version",
        "target_id",
        "family_id",
        "partition",
        "release_date",
        "registry_id",
        "base_checkpoint_sha256",
        "failure_class",
        "utility_disposition",
        "provenance_sha256",
        "record_sha256",
    )
    for k in required:
        if k not in d:
            raise TrackB1ContractError(f"Missing required AttestedFailureRecord field `{k}`")
    rec = AttestedFailureRecord(
        schema_version=str(d["schema_version"]),
        target_id=str(d["target_id"]),
        family_id=str(d["family_id"]),
        partition=str(d["partition"]),
        release_date=str(d["release_date"]),
        registry_id=str(d["registry_id"]),
        base_checkpoint_sha256=str(d["base_checkpoint_sha256"]),
        failure_class=str(d["failure_class"]),
        utility_disposition=str(d["utility_disposition"]),
        provenance_sha256=str(d["provenance_sha256"]),
        record_sha256=str(d["record_sha256"]),
    )
    return verify_attested_failure_record_integrity(rec)


def load_blind_pool_collection_with_attested_failures_strict(
    *,
    raw_pools: Sequence[Mapping[str, Any]],
    raw_attested_failures: Sequence[Any] = (),
    expected_partition: Optional[str] = None,
) -> Tuple[Tuple[BlindTargetPool, ...], Tuple[AttestedFailureRecord, ...]]:
    """Load validated S=10 blind pools alongside disjoint AttestedFailureRecords."""
    pools = load_blind_pool_collection_strict(raw_pools, expected_partition=expected_partition)
    pool_tids = {p.target_id for p in pools}
    failures: List[AttestedFailureRecord] = []
    seen_fail: set[str] = set()
    for raw_f in raw_attested_failures:
        frec = load_attested_failure_record_strict(raw_f)
        if expected_partition is not None and frec.partition != expected_partition:
            raise TrackB1ContractError(
                f"AttestedFailureRecord `{frec.target_id}` partition `{frec.partition}` != `{expected_partition}`"
            )
        if frec.target_id in pool_tids:
            raise TrackB1IntegrityError(
                f"Target `{frec.target_id}` cannot appear in BOTH S=10 pools and attested_failures"
            )
        if frec.target_id in seen_fail:
            raise TrackB1ContractError(
                f"Duplicate AttestedFailureRecord for target `{frec.target_id}`"
            )
        seen_fail.add(frec.target_id)
        failures.append(frec)
    failures.sort(key=lambda r: (r.family_id, r.target_id))
    return pools, tuple(failures)


# ---------------------------------------------------------------------------
# Separate S1 Integrity / Tie Diagnostic View (NEVER Conflated with S=10!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class S1DiagnosticView:
    """Strictly separate single-slot diagnostic view (NOT eligible for formal scoring)."""

    view_mode: str
    eligible_for_formal_scoring: bool
    target_id: str
    family_id: str
    partition: str
    slot_id: int
    coords_sha256: str
    native_ranking_score: float
    clash_lt2_per_atom: float
    clash_gt_0005: bool
    o3p_present: bool
    o3p_bad_frac: Optional[float]
    o3p_mean_abs_dev: Optional[float]
    diagnostic_sha256: str


def extract_s1_diagnostic_view(
    pool: BlindTargetPool,
    *,
    slot_id: int = 0,
) -> S1DiagnosticView:
    """Extract an isolated single-slot integrity view using ONLY slot `slot_id`.

    NEVER reads any other slot `j != slot_id` and is permanently tagged
    `eligible_for_formal_scoring = False`.
    """
    verify_blind_target_pool_integrity(pool)
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0 or slot_id >= STRICT_POOL_SIZE:
        raise TrackB1ContractError(
            f"Invalid diagnostic slot_id `{slot_id}`; must be int in 0..{STRICT_POOL_SIZE - 1}"
        )

    cand = pool.candidates[slot_id]
    topo = pool.topology
    pts = cand.coords
    n_atom = int(pts.shape[0])
    a2t = topo.atom_to_token
    atom_chain = topo.token_asym_id[a2t]
    atom_res = topo.token_entity_res_idx[a2t]

    clash_rate = 0.0
    if n_atom >= 2:
        pairs = cKDTree(pts).query_pairs(r=CLASH_CUTOFF_A, output_type="ndarray")
        if len(pairs) > 0:
            i_idx = pairs[:, 0]
            j_idx = pairs[:, 1]
            non_nb = (atom_chain[i_idx] != atom_chain[j_idx]) | (
                np.abs(atom_res[i_idx] - atom_res[j_idx]) > 1
            )
            clash_rate = float(int(np.sum(non_nb))) / float(n_atom)

    o3p = topo.covalent_o3p_pairs
    if o3p.shape[0] > 0:
        d_o3p = np.linalg.norm(pts[o3p[:, 0]] - pts[o3p[:, 1]], axis=1)
        bad_cnt = int(np.sum((d_o3p < O3P_MIN_DIST_A) | (d_o3p > O3P_MAX_DIST_A)))
        o3p_bad: Optional[float] = float(bad_cnt) / float(o3p.shape[0])
        devs = np.sort(np.abs(d_o3p - O3P_IDEAL_DIST_A))
        o3p_dev: Optional[float] = float(np.mean(devs))
        o3p_present = True
    else:
        o3p_bad = None
        o3p_dev = None
        o3p_present = False

    rk_val = cand.native_scores["ranking_score"]
    if rk_val is None or not math.isfinite(float(rk_val)):
        raise TrackB1IntegrityError(f"Missing finite ranking_score on slot {slot_id}")

    diag_payload = {
        "view_mode": "S1_INTEGRITY_DIAGNOSTIC_ONLY",
        "eligible_for_formal_scoring": False,
        "target_id": pool.target_id,
        "family_id": pool.family_id,
        "partition": pool.partition,
        "slot_id": int(slot_id),
        "coords_sha256": cand.coords_sha256,
        "native_ranking_score": float(rk_val),
        "clash_lt2_per_atom": clash_rate,
        "clash_gt_0005": bool(clash_rate > CLASH_THRESHOLD_PER_ATOM),
        "o3p_present": o3p_present,
        "o3p_bad_frac": o3p_bad,
        "o3p_mean_abs_dev": o3p_dev,
    }
    return S1DiagnosticView(
        view_mode="S1_INTEGRITY_DIAGNOSTIC_ONLY",
        eligible_for_formal_scoring=False,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        slot_id=int(slot_id),
        coords_sha256=cand.coords_sha256,
        native_ranking_score=float(rk_val),
        clash_lt2_per_atom=clash_rate,
        clash_gt_0005=bool(clash_rate > CLASH_THRESHOLD_PER_ATOM),
        o3p_present=o3p_present,
        o3p_bad_frac=o3p_bad,
        o3p_mean_abs_dev=o3p_dev,
        diagnostic_sha256=sha256_hex_json(diag_payload),
    )


# ---------------------------------------------------------------------------
# Pre-Test Observable Adapter Pre-Check & Nested-CV Every-Fit Simulator (B1.V3-1 & B1.V3-2)
# ---------------------------------------------------------------------------


def _count_target_raw_valid_pairs(sup: TargetSupervisionRecord, tie_eps: float = TIE_EPSILON) -> int:
    obs = [float(sl.raw_pr_dockq) for sl in sup.slots if sl.raw_pr_dockq is not None]
    cnt = 0
    for i in range(len(obs)):
        for j in range(len(obs)):
            if i != j and obs[i] - obs[j] > tie_eps:
                cnt += 1
    return cnt


def run_adapter_precheck(
    *,
    test_roster: EnrolledRoster,
    test_pools: Sequence[BlindTargetPool],
    dev_roster: Optional[EnrolledRoster] = None,
    dev_supervision_table: Optional[SupervisionTable] = None,
    dev_family_target_counts: Optional[Mapping[str, int]] = None,
    dev_active_family_ids: Optional[Sequence[str]] = None,
    n_outer_folds: int = 5,
    inner_n_folds: int = 5,
    outer_seed: int = 700,
    inner_seed: int = 701,
    final_refit_inner_n_folds: Optional[int] = None,
    final_refit_inner_seed: Optional[int] = None,
    l2_grid: Sequence[float] = L2_REG_GRID,
    min_active_train_families: int = MIN_ACTIVE_TRAIN_FAMILIES,
    frozen_outer_folds: Optional[FrozenOuterFoldAssignment] = None,
) -> AdapterPrecheckReceipt:
    """Strictly pre-test observable adapter pre-check emitting a signed AdapterPrecheckReceipt.

    NEVER inspects TEST supervision! Verifies:
      1. `test_roster` is a valid `TEST_SINGLE_SHOT_LOCKED_EVAL` roster and `test_pools` match
         `test_roster.targets` 1-to-1 (preserving `test_roster.attested_failures` in `G_test_planned`
         without fake pools).
      2. Exact simulation of outer-fold AND inner-fold AND full-DEV final-refit inner-fold
         assignments on DEV active families BEFORE fitting: EVERY actual outer training fit,
         EVERY actual inner training fit, and EVERY final-refit inner training fit MUST have
         `>= min_active_train_families (2)` active training families (closing the `3 -> 2 -> 1` trap!).
      3. Pre-test resolution floor: `G_test_planned >= max(6, test_roster.min_m)` and locked
         confirmatory `alpha == 1/20 (0.05)`!
    """
    verify_enrolled_roster_integrity(test_roster)
    if test_roster.partition != "TEST" or test_roster.eval_mode != EVAL_MODE_TEST:
        raise TrackB1ContractError(
            f"run_adapter_precheck requires TEST roster (`{EVAL_MODE_TEST}`); "
            f"got partition=`{test_roster.partition}`, eval_mode=`{test_roster.eval_mode}`"
        )

    # Verify 1-to-1 alignment between blind test_pools and test_roster.targets
    roster_tmap = test_roster.target_map()
    pool_map: Dict[str, BlindTargetPool] = {}
    for p in test_pools:
        verify_blind_target_pool_integrity(p)
        if p.partition != "TEST":
            raise TrackB1ContractError(
                f"run_adapter_precheck expects TEST pools; got `{p.partition}` on `{p.target_id}`"
            )
        if p.target_id in pool_map:
            raise TrackB1ContractError(f"Duplicate TEST pool target_id `{p.target_id}`")
        pool_map[p.target_id] = p

    if set(pool_map.keys()) != set(roster_tmap.keys()):
        raise TrackB1IntegrityError(
            f"TEST blind pools/roster target mismatch: "
            f"missing_in_pools={sorted(set(roster_tmap.keys()) - set(pool_map.keys()))}, "
            f"extra_in_pools={sorted(set(pool_map.keys()) - set(roster_tmap.keys()))}"
        )
    for tid, pool in pool_map.items():
        re_entry = roster_tmap[tid]
        if (
            pool.family_id != re_entry.family_id
            or pool.release_date != re_entry.release_date
            or pool.pool_manifest_sha256 != re_entry.pool_manifest_sha256
            or tuple(c.coords_sha256 for c in pool.candidates) != re_entry.slot_coords_sha256
        ):
            raise TrackB1IntegrityError(
                f"TEST pool `{tid}` does not match enrolled TEST roster entry"
            )

    # Resolve DEV family counts and active DEV families (NEVER touching TEST supervision!)
    dev_roster_sha: Optional[str] = None
    if dev_roster is not None and dev_supervision_table is not None:
        verify_enrolled_roster_integrity(dev_roster)
        verify_supervision_table_integrity(dev_supervision_table)
        if dev_roster.partition != "DEV" or dev_roster.eval_mode != EVAL_MODE_DEV:
            raise TrackB1ContractError(
                f"run_adapter_precheck dev_roster must be DEV; got `{dev_roster.partition}`"
            )
        if dev_supervision_table.partition != "DEV":
            raise TrackB1ContractError("run_adapter_precheck dev_supervision_table must be DEV")
        if dev_supervision_table.table_sha256 != dev_roster.expected_supervision_table_sha256:
            raise TrackB1IntegrityError(
                "DEV supervision table_sha256 does not match dev_roster expected_supervision_table_sha256"
            )
        dev_roster_sha = dev_roster.roster_sha256
        fam_to_all = dev_roster.family_to_all_target_ids()
        fam_counts = {fid: len(tids) for fid, tids in fam_to_all.items()}
        fam_vp: Dict[str, int] = {fid: 0 for fid in fam_counts.keys()}
        for tid, sup in dev_supervision_table.targets.items():
            fam_vp[sup.family_id] = fam_vp.get(sup.family_id, 0) + _count_target_raw_valid_pairs(sup)
        active_fams = sorted(fid for fid, cnt in fam_vp.items() if cnt > 0)
    elif dev_family_target_counts is not None and dev_active_family_ids is not None:
        fam_counts = {str(k): int(v) for k, v in dev_family_target_counts.items()}
        active_fams = sorted(set(str(f) for f in dev_active_family_ids))
    else:
        raise TrackB1ContractError(
            "run_adapter_precheck requires either (dev_roster, dev_supervision_table) "
            "or (dev_family_target_counts, dev_active_family_ids)"
        )

    frozen_map = None
    if frozen_outer_folds is not None:
        if dev_roster_sha is not None and frozen_outer_folds.enrolled_roster_sha256 != dev_roster_sha:
            raise TrackB1IntegrityError(
                "frozen_outer_folds enrolled_roster_sha256 does not match dev_roster"
            )
        frozen_map = frozen_outer_folds.fold_assignment

    nested_audit: NestedCVFeasibilityAudit = simulate_nested_cv_feasibility(
        family_target_counts=fam_counts,
        active_family_ids=active_fams,
        n_outer_folds=n_outer_folds,
        inner_n_folds=inner_n_folds,
        outer_seed=outer_seed,
        inner_seed=inner_seed,
        final_refit_inner_n_folds=final_refit_inner_n_folds,
        final_refit_inner_seed=final_refit_inner_seed,
        l2_grid_size=len(tuple(l2_grid)),
        min_active_train_families=min_active_train_families,
        check_outer_cv=True,
        frozen_outer_fold_map=frozen_map,
    )

    G_test = len(test_roster.planned_family_ids)
    n_test_targets = len(test_roster.targets) + len(test_roster.attested_failures)
    n_test_failures = len(test_roster.attested_failures)
    alpha_frac = parse_exact_fraction_str(test_roster.alpha_exact, "test_roster.alpha_exact")
    min_blocks_confirmatory = max(MIN_NONZERO_BLOCKS_ALPHA_005, test_roster.min_m)

    reasons: List[str] = []
    if G_test == 0:
        reasons.append("G_TEST_ZERO")
    elif G_test < min_blocks_confirmatory:
        reasons.append("KNOWN_MAX_BLOCKS_BELOW_RESOLUTION_FLOOR")
    if alpha_frac != LOCKED_PRIMARY_ALPHA_FRAC:
        reasons.append("NON_LOCKED_CONFIRMATORY_ALPHA")
    if not nested_audit.feasible:
        reasons.append(STOP_REASON_INFEASIBLE_NESTED_CV)

    if reasons:
        p_status = PRECHECK_STATUS_STOP
        r_status = STATUS_STOP_AT_ADAPTER
        power_flag = "HALTED_AT_ADAPTER"
    elif G_test <= test_roster.low_power_review_max_G:
        p_status = PRECHECK_STATUS_PASS
        r_status = STATUS_READY_FOR_LOCKED_EVAL
        power_flag = "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED"
    else:
        p_status = PRECHECK_STATUS_PASS
        r_status = STATUS_READY_FOR_LOCKED_EVAL
        power_flag = "STANDARD_POWER_REGIME"

    draft = AdapterPrecheckReceipt(
        schema_version=SCHEMA_VERSION,
        precheck_status=p_status,
        readiness_status=r_status,
        stop_reasons=tuple(reasons),
        enrolled_roster_sha256=test_roster.roster_sha256,
        dev_roster_sha256=dev_roster_sha,
        G_test_planned=G_test,
        n_test_targets_planned=n_test_targets,
        n_test_attested_failures=n_test_failures,
        G_dev_enrolled=nested_audit.G_dev_enrolled,
        G_dev_active=nested_audit.G_dev_active,
        min_active_families_per_outer_train_fit=nested_audit.min_active_outer_train_fit,
        min_active_families_per_inner_train_fit=nested_audit.min_active_inner_train_fit,
        min_active_families_per_final_refit_inner_fit=nested_audit.min_active_final_refit_inner_fit,
        nested_cv_every_fit_feasible=nested_audit.feasible,
        nested_cv_audit_sha256=nested_audit.audit_sha256,
        protocol_alpha_exact=test_roster.alpha_exact,
        protocol_min_m=test_roster.min_m,
        protocol_exact_max_m=test_roster.exact_max_m,
        protocol_low_power_review_max_G=test_roster.low_power_review_max_G,
        power_review_flag=power_flag,
        receipt_sha256="0" * 64,
    )
    rsha = compute_adapter_precheck_receipt_sha256(draft)
    receipt = AdapterPrecheckReceipt(
        schema_version=draft.schema_version,
        precheck_status=draft.precheck_status,
        readiness_status=draft.readiness_status,
        stop_reasons=draft.stop_reasons,
        enrolled_roster_sha256=draft.enrolled_roster_sha256,
        dev_roster_sha256=draft.dev_roster_sha256,
        G_test_planned=draft.G_test_planned,
        n_test_targets_planned=draft.n_test_targets_planned,
        n_test_attested_failures=draft.n_test_attested_failures,
        G_dev_enrolled=draft.G_dev_enrolled,
        G_dev_active=draft.G_dev_active,
        min_active_families_per_outer_train_fit=draft.min_active_families_per_outer_train_fit,
        min_active_families_per_inner_train_fit=draft.min_active_families_per_inner_train_fit,
        min_active_families_per_final_refit_inner_fit=draft.min_active_families_per_final_refit_inner_fit,
        nested_cv_every_fit_feasible=draft.nested_cv_every_fit_feasible,
        nested_cv_audit_sha256=draft.nested_cv_audit_sha256,
        protocol_alpha_exact=draft.protocol_alpha_exact,
        protocol_min_m=draft.protocol_min_m,
        protocol_exact_max_m=draft.protocol_exact_max_m,
        protocol_low_power_review_max_G=draft.protocol_low_power_review_max_G,
        power_review_flag=draft.power_review_flag,
        receipt_sha256=rsha,
    )
    return verify_adapter_precheck_receipt_integrity(receipt)


# Alias preserving V2 nomenclature
evaluate_pretest_adapter_readiness = run_adapter_precheck


# ---------------------------------------------------------------------------
# Pre-Locked Roster Loader
# ---------------------------------------------------------------------------


def load_enrolled_roster_strict(raw_roster: Mapping[str, Any]) -> EnrolledRoster:
    """Strictly parse and cryptographically verify a pre-locked V3 EnrolledRoster."""
    d = _require_mapping(raw_roster, "enrolled_roster")
    required = (
        "schema_version",
        "roster_id",
        "registry_id",
        "eval_mode",
        "partition",
        "release_date_min",
        "release_date_max",
        "base_checkpoint_sha256",
        "alpha",
        "alpha_exact",
        "min_m",
        "exact_max_m",
        "low_power_review_max_G",
        "planned_family_ids",
        "targets",
        "expected_supervision_table_sha256",
        "roster_sha256",
    )
    for k in required:
        if k not in d:
            raise TrackB1ContractError(f"Missing required enrolled_roster field `{k}`")

    validate_eval_mode(d["eval_mode"], partition=d["partition"])
    raw_targets = d["targets"]
    if not isinstance(raw_targets, (list, tuple)):
        raise TrackB1ContractError("enrolled_roster.targets must be a list or tuple")

    entries: List[EnrolledTargetEntry] = []
    for idx, rt in enumerate(raw_targets):
        td = _require_mapping(rt, f"enrolled_roster.targets[{idx}]")
        for tk in ("target_id", "family_id", "partition", "release_date", "pool_manifest_sha256", "slot_coords_sha256"):
            if tk not in td:
                raise TrackB1ContractError(
                    f"Missing enrolled_roster.targets[{idx}] field `{tk}`"
                )
        raw_c_shas = td["slot_coords_sha256"]
        if not isinstance(raw_c_shas, (list, tuple)) or len(raw_c_shas) != STRICT_POOL_SIZE:
            raise TrackB1IntegrityError(
                f"enrolled_roster.targets[{idx}].slot_coords_sha256 must have length {STRICT_POOL_SIZE}"
            )
        entries.append(
            EnrolledTargetEntry(
                target_id=str(td["target_id"]),
                family_id=str(td["family_id"]),
                partition=str(td["partition"]),
                release_date=str(td["release_date"]),
                pool_manifest_sha256=str(td["pool_manifest_sha256"]),
                slot_coords_sha256=tuple(str(s) for s in raw_c_shas),
            )
        )

    raw_failures = d.get("attested_failures", ())
    if not isinstance(raw_failures, (list, tuple)):
        raise TrackB1ContractError("enrolled_roster.attested_failures must be a list or tuple")
    attested_failures = tuple(load_attested_failure_record_strict(rf) for rf in raw_failures)

    planned_raw = d["planned_family_ids"]
    if not isinstance(planned_raw, (list, tuple)):
        raise TrackB1ContractError("enrolled_roster.planned_family_ids must be a list or tuple")

    roster = EnrolledRoster(
        schema_version=str(d["schema_version"]),
        roster_id=str(d["roster_id"]),
        registry_id=str(d["registry_id"]),
        eval_mode=str(d["eval_mode"]),
        partition=str(d["partition"]),
        release_date_min=(None if d["release_date_min"] is None else str(d["release_date_min"])),
        release_date_max=str(d["release_date_max"]),
        base_checkpoint_sha256=str(d["base_checkpoint_sha256"]),
        alpha=float(d["alpha"]),
        alpha_exact=str(d["alpha_exact"]),
        min_m=int(d["min_m"]),
        exact_max_m=int(d["exact_max_m"]),
        low_power_review_max_G=int(d["low_power_review_max_G"]),
        planned_family_ids=tuple(str(f) for f in planned_raw),
        targets=tuple(entries),
        attested_failures=attested_failures,
        expected_supervision_table_sha256=str(d["expected_supervision_table_sha256"]),
        roster_sha256=str(d["roster_sha256"]),
    )
    return verify_enrolled_roster_integrity(roster)


# ---------------------------------------------------------------------------
# Separate Supervision Table Loader (Training / Post-Freeze Evaluation ONLY)
# ---------------------------------------------------------------------------


def _scan_no_fallback_averaging(obj: Any, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for raw_k, val in obj.items():
            k_low = str(raw_k).strip().lower()
            if k_low in _FORBIDDEN_SUPERVISION_FALLBACK_KEYS:
                raise TrackB1ContractError(
                    f"Forbidden fallback-averaging key `{raw_k}` in supervision table at `{path}.{raw_k}`"
                )
            _scan_no_fallback_averaging(val, path=f"{path}.{raw_k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _scan_no_fallback_averaging(item, path=f"{path}[{idx}]")


def load_supervision_table_strict(
    raw_table: Mapping[str, Any],
    *,
    expected_partition: Optional[str] = None,
) -> SupervisionTable:
    """Strictly load and verify an isolated Track B1 V3 supervision table (with attested failures).

    NEVER called by blind feature extraction or blind model inference.
    """
    tbl = _require_mapping(raw_table, "supervision_table")
    _scan_no_fallback_averaging(tbl)

    for k in ("schema_version", "partition", "registry_id", "targets", "table_sha256"):
        if k not in tbl:
            raise TrackB1ContractError(f"Missing required supervision_table field `{k}`")

    schema_version = validate_nonempty_str(tbl["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"Unsupported supervision schema_version `{schema_version}`; expected `{SCHEMA_VERSION}`"
        )
    partition = validate_partition(tbl["partition"])
    if expected_partition is not None:
        validate_partition(expected_partition)
        if partition != expected_partition:
            raise TrackB1ContractError(
                f"Supervision partition `{partition}` != expected `{expected_partition}`"
            )
    registry_id = validate_no_forbidden_benchmark_tag(
        validate_nonempty_str(tbl["registry_id"], "registry_id"),
        "registry_id",
    )

    raw_targets = tbl["targets"]
    if not isinstance(raw_targets, (list, tuple)):
        raise TrackB1ContractError("supervision_table.targets must be a list or tuple")

    parsed_targets: Dict[str, TargetSupervisionRecord] = {}
    for t_idx, rt in enumerate(raw_targets):
        td = _require_mapping(rt, f"targets[{t_idx}]")
        for req_tk in (
            "target_id",
            "family_id",
            "partition",
            "release_date",
            "pool_manifest_sha256",
            "slots",
            "supervision_sha256",
        ):
            if req_tk not in td:
                raise TrackB1ContractError(
                    f"Missing required target supervision field `{req_tk}` at targets[{t_idx}]"
                )
        tid = validate_no_forbidden_benchmark_tag(
            validate_nonempty_str(td["target_id"], f"targets[{t_idx}].target_id"),
            f"targets[{t_idx}].target_id",
        )
        fid = validate_no_forbidden_benchmark_tag(
            validate_nonempty_str(td["family_id"], f"targets[{t_idx}].family_id"),
            f"targets[{t_idx}].family_id",
        )
        t_part = validate_partition(td["partition"])
        if t_part != partition:
            raise TrackB1ContractError(
                f"Target `{tid}` supervision partition `{t_part}` != table partition `{partition}`"
            )
        rel_date = validate_iso_date_in_partition(td["release_date"], t_part)
        pool_sha = require_valid_sha256_hex(
            td["pool_manifest_sha256"], f"targets[{t_idx}].pool_manifest_sha256"
        )
        if tid in parsed_targets:
            raise TrackB1ContractError(f"Duplicate target_id `{tid}` in supervision table")

        raw_slots = td["slots"]
        if not isinstance(raw_slots, (list, tuple)) or len(raw_slots) != STRICT_POOL_SIZE:
            raise TrackB1ContractError(
                f"Supervision target `{tid}` must have exactly {STRICT_POOL_SIZE} slots"
            )
        slots_by_id: Dict[int, SlotSupervisionRecord] = {}
        for s_idx, rs in enumerate(raw_slots):
            sd = _require_mapping(rs, f"targets[{t_idx}].slots[{s_idx}]")
            for req_sk in ("slot_id", "coords_sha256", "raw_status", "raw_pr_dockq"):
                if req_sk not in sd:
                    raise TrackB1ContractError(
                        f"Missing slot supervision field `{req_sk}` on `{tid}` slot entry {s_idx}"
                    )
            sid = sd["slot_id"]
            if isinstance(sid, bool) or not isinstance(sid, int) or sid < 0 or sid >= STRICT_POOL_SIZE:
                raise TrackB1ContractError(f"Invalid supervision slot_id `{sid}` on `{tid}`")
            if sid in slots_by_id:
                raise TrackB1ContractError(f"Duplicate supervision slot_id `{sid}` on `{tid}`")
            csha = require_valid_sha256_hex(
                sd["coords_sha256"], f"supervision[{tid}].slot[{sid}].coords_sha256"
            )
            raw_status, raw_val = validate_utility_status_pair(
                sd["raw_status"],
                sd["raw_pr_dockq"],
                field_prefix=f"supervision[{tid}].slot[{sid}].raw_pr_dockq",
            )
            raw_ev = validate_nonempty_str(
                sd.get("raw_delivery_event_id", default_raw_delivery_event_id(pool_sha, sid)),
                f"supervision[{tid}].slot[{sid}].raw_delivery_event_id",
            )

            loc_status_raw = sd.get("localrel_status", None)
            loc_val_raw = sd.get("localrel_pr_dockq", None)
            loc_ev_raw = sd.get("localrel_delivery_event_id", None)
            if loc_status_raw is None and loc_val_raw is None:
                if loc_ev_raw is not None:
                    raise TrackB1ContractError(
                        f"localrel_delivery_event_id provided without localrel_status on `{tid}` slot {sid}"
                    )
                loc_status, loc_val, loc_ev = None, None, None
            else:
                loc_status, loc_val = validate_utility_status_pair(
                    loc_status_raw,
                    loc_val_raw,
                    field_prefix=f"supervision[{tid}].slot[{sid}].localrel_pr_dockq",
                )
                loc_ev = validate_nonempty_str(
                    loc_ev_raw,
                    f"supervision[{tid}].slot[{sid}].localrel_delivery_event_id",
                )

            slots_by_id[sid] = SlotSupervisionRecord(
                target_id=tid,
                slot_id=sid,
                coords_sha256=csha,
                raw_status=raw_status,
                raw_pr_dockq=raw_val,
                raw_delivery_event_id=raw_ev,
                localrel_status=loc_status,
                localrel_pr_dockq=loc_val,
                localrel_delivery_event_id=loc_ev,
            )

        if tuple(sorted(slots_by_id.keys())) != REQUIRED_SLOT_IDS:
            raise TrackB1ContractError(f"Supervision slots on `{tid}` are not contiguous 0..9")
        ordered_slots = tuple(slots_by_id[s] for s in REQUIRED_SLOT_IDS)
        declared_sup_sha = require_valid_sha256_hex(
            td["supervision_sha256"], f"targets[{t_idx}].supervision_sha256"
        )
        actual_sup_sha = compute_target_supervision_sha256(
            target_id=tid,
            family_id=fid,
            partition=t_part,
            release_date=rel_date,
            pool_manifest_sha256=pool_sha,
            slots=ordered_slots,
        )
        if actual_sup_sha != declared_sup_sha:
            raise TrackB1IntegrityError(
                f"supervision_sha256 mismatch on `{tid}`: "
                f"declared `{declared_sup_sha}`, computed `{actual_sup_sha}`"
            )

        parsed_targets[tid] = TargetSupervisionRecord(
            target_id=tid,
            family_id=fid,
            partition=t_part,
            release_date=rel_date,
            pool_manifest_sha256=pool_sha,
            slots=ordered_slots,
            supervision_sha256=actual_sup_sha,
        )

    raw_af = tbl.get("attested_failures", ())
    if not isinstance(raw_af, (list, tuple)):
        raise TrackB1ContractError("supervision_table.attested_failures must be a list or tuple")
    parsed_af: Dict[str, AttestedFailureRecord] = {}
    for rf in raw_af:
        frec = load_attested_failure_record_strict(rf)
        if frec.partition != partition:
            raise TrackB1IntegrityError(
                f"Supervision attested failure `{frec.target_id}` partition `{frec.partition}` != `{partition}`"
            )
        if frec.registry_id != registry_id:
            raise TrackB1IntegrityError(
                f"Supervision attested failure `{frec.target_id}` registry_id `{frec.registry_id}` != `{registry_id}`"
            )
        if frec.target_id in parsed_targets:
            raise TrackB1IntegrityError(
                f"Target `{frec.target_id}` duplicated across supervision targets and attested_failures"
            )
        if frec.target_id in parsed_af:
            raise TrackB1ContractError(
                f"Duplicate attested_failure `{frec.target_id}` in supervision table"
            )
        parsed_af[frec.target_id] = frec

    declared_tbl_sha = require_valid_sha256_hex(tbl["table_sha256"], "table_sha256")
    actual_tbl_sha = compute_supervision_table_sha256(
        schema_version=schema_version,
        partition=partition,
        registry_id=registry_id,
        targets=parsed_targets,
        attested_failures=parsed_af,
    )
    if actual_tbl_sha != declared_tbl_sha:
        raise TrackB1IntegrityError(
            f"table_sha256 mismatch: declared `{declared_tbl_sha}`, computed `{actual_tbl_sha}`"
        )

    table = SupervisionTable(
        schema_version=schema_version,
        partition=partition,
        registry_id=registry_id,
        targets=parsed_targets,
        table_sha256=actual_tbl_sha,
        attested_failures=parsed_af,
    )
    return verify_supervision_table_integrity(table)


def bind_pools_and_supervision_strict(
    pools: Sequence[BlindTargetPool],
    supervision: SupervisionTable,
    *,
    enrolled_roster: Optional[EnrolledRoster] = None,
) -> Tuple[Tuple[BlindTargetPool, TargetSupervisionRecord], ...]:
    """Bind blind S=10 pools to isolated supervision records for training or evaluation ONLY.

    Verifies full integrity of pools, supervision, attested_failures, and (when supplied)
    EnrolledRoster. Any unattested missing pool fails closed with TrackB1IntegrityError.
    """
    verify_supervision_table_integrity(supervision)

    roster_map: Optional[Dict[str, EnrolledTargetEntry]] = None
    roster_af_map: Optional[Dict[str, AttestedFailureRecord]] = None
    if enrolled_roster is not None:
        verify_enrolled_roster_integrity(enrolled_roster)
        if enrolled_roster.partition != supervision.partition:
            raise TrackB1IntegrityError(
                f"Roster partition `{enrolled_roster.partition}` != supervision `{supervision.partition}`"
            )
        if enrolled_roster.registry_id != supervision.registry_id:
            raise TrackB1IntegrityError(
                f"Roster registry_id `{enrolled_roster.registry_id}` != supervision `{supervision.registry_id}`"
            )
        if enrolled_roster.expected_supervision_table_sha256 != supervision.table_sha256:
            raise TrackB1IntegrityError(
                f"Supervision table_sha256 `{supervision.table_sha256}` != roster expected "
                f"`{enrolled_roster.expected_supervision_table_sha256}`"
            )
        roster_map = enrolled_roster.target_map()
        roster_af_map = enrolled_roster.attested_failure_map()
        if set(roster_af_map.keys()) != set(supervision.attested_failures.keys()):
            raise TrackB1IntegrityError(
                f"Attested failure target mismatch between roster and supervision: "
                f"roster_only={sorted(set(roster_af_map.keys()) - set(supervision.attested_failures.keys()))}, "
                f"sup_only={sorted(set(supervision.attested_failures.keys()) - set(roster_af_map.keys()))}"
            )
        for tid, r_frec in roster_af_map.items():
            s_frec = supervision.attested_failures[tid]
            if r_frec.record_sha256 != s_frec.record_sha256:
                raise TrackB1IntegrityError(
                    f"AttestedFailureRecord SHA mismatch on `{tid}` between roster and supervision"
                )

    pool_map: Dict[str, BlindTargetPool] = {}
    for p in pools:
        verify_blind_target_pool_integrity(p)
        if p.target_id in pool_map:
            raise TrackB1ContractError(f"Duplicate pool target_id `{p.target_id}`")
        if p.target_id in supervision.attested_failures:
            raise TrackB1IntegrityError(
                f"Target `{p.target_id}` is an AttestedFailureRecord; cannot supply a pool for it"
            )
        pool_map[p.target_id] = p

    pool_ids = set(pool_map.keys())
    sup_ids = set(supervision.targets.keys())
    if pool_ids != sup_ids:
        missing_sup = sorted(pool_ids - sup_ids)
        extra_sup = sorted(sup_ids - pool_ids)
        raise TrackB1IntegrityError(
            f"Unattested pool/supervision target mismatch (whole-run halt): "
            f"missing_in_supervision={missing_sup}, extra_in_supervision={extra_sup}"
        )
    if roster_map is not None and set(roster_map.keys()) != pool_ids:
        raise TrackB1IntegrityError(
            f"Unattested roster/pool target mismatch (whole-run halt): "
            f"missing_in_pools={sorted(set(roster_map.keys()) - pool_ids)}, "
            f"extra_in_pools={sorted(pool_ids - set(roster_map.keys()))}"
        )

    pairs: List[Tuple[BlindTargetPool, TargetSupervisionRecord]] = []
    for tid in sorted(pool_ids):
        pool = pool_map[tid]
        sup = supervision.targets[tid]
        if pool.partition != sup.partition or pool.partition != supervision.partition:
            raise TrackB1IntegrityError(
                f"Partition mismatch binding `{tid}`: pool=`{pool.partition}`, sup=`{sup.partition}`"
            )
        if pool.family_id != sup.family_id:
            raise TrackB1IntegrityError(
                f"Family mismatch binding `{tid}`: pool=`{pool.family_id}`, sup=`{sup.family_id}`"
            )
        if pool.release_date != sup.release_date:
            raise TrackB1IntegrityError(
                f"Release date mismatch binding `{tid}`: pool=`{pool.release_date}`, sup=`{sup.release_date}`"
            )
        if pool.pool_manifest_sha256 != sup.pool_manifest_sha256:
            raise TrackB1IntegrityError(
                f"pool_manifest_sha256 mismatch binding `{tid}`: "
                f"pool=`{pool.pool_manifest_sha256}`, sup=`{sup.pool_manifest_sha256}`"
            )
        for s in REQUIRED_SLOT_IDS:
            if pool.candidates[s].coords_sha256 != sup.slots[s].coords_sha256:
                raise TrackB1IntegrityError(
                    f"Slot coords_sha256 mismatch binding `{tid}` slot {s}: "
                    f"pool=`{pool.candidates[s].coords_sha256}`, sup=`{sup.slots[s].coords_sha256}`"
                )
        if roster_map is not None:
            re_entry = roster_map[tid]
            if (
                pool.family_id != re_entry.family_id
                or pool.release_date != re_entry.release_date
                or pool.pool_manifest_sha256 != re_entry.pool_manifest_sha256
                or tuple(c.coords_sha256 for c in pool.candidates) != re_entry.slot_coords_sha256
            ):
                raise TrackB1IntegrityError(
                    f"Pool `{tid}` does not match pre-locked EnrolledRoster entry"
                )
        pairs.append((pool, sup))

    pairs.sort(key=lambda pair: (pair[0].family_id, pair[0].target_id))
    return tuple(pairs)
