"""Phase 7 Track B1 Fail-Closed Blind Pool Adapter & Separate Supervision Loader.

Strictly separates:
  1. Blind inference loading (`load_blind_target_pool_strict`), which enforces the
     fail-closed supervision/reference firewall, strict S=10 pool contract,
     partition date windows, and SHA-256 verification.
  2. Single-slot integrity/tie diagnostic extraction (`extract_s1_diagnostic_view`),
     strictly marked ineligible for formal S=10 scoring.
  3. Separate supervision loading (`load_supervision_table_strict`) and train/eval
     binding (`bind_pools_and_supervision_strict`), used ONLY in training and
     post-freeze evaluation.

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from trackb1_contract_v1 import (
    ALLOWED_NATIVE_SCORE_KEYS,
    BASE_CHECKPOINT_SHA256,
    CLASH_CUTOFF_A,
    CLASH_THRESHOLD_PER_ATOM,
    MANDATORY_NATIVE_SCORE_KEYS,
    O3P_IDEAL_DIST_A,
    O3P_MAX_DIST_A,
    O3P_MIN_DIST_A,
    REQUIRED_SAMPLING_SPEC,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STRICT_POOL_SIZE,
    BlindCandidateRecord,
    BlindTargetPool,
    BlindTopology,
    SlotSupervisionRecord,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    TrackB1LeakageError,
    compute_pool_manifest_sha256,
    compute_supervision_table_sha256,
    compute_target_supervision_sha256,
    compute_topology_sha256,
    require_valid_sha256_hex,
    scan_for_forbidden_blind_keys,
    sha256_hex_array,
    sha256_hex_json,
    validate_blind_topology,
    validate_iso_date_in_partition,
    validate_no_forbidden_benchmark_tag,
    validate_nonempty_str,
    validate_partition,
    validate_utility_status_pair,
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

    This view NEVER reads any other slot `j != slot_id` and is permanently tagged
    `eligible_for_formal_scoring = False`.
    """
    if not isinstance(pool, BlindTargetPool):
        raise TrackB1ContractError(
            f"extract_s1_diagnostic_view requires BlindTargetPool; got {type(pool).__name__}"
        )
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
    """Strictly load and verify an isolated Track B1 supervision table.

    NEVER called by blind feature extraction or blind model inference.
    """
    tbl = _require_mapping(raw_table, "supervision_table")
    _scan_no_fallback_averaging(tbl)

    for k in ("schema_version", "partition", "targets", "table_sha256"):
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

    raw_targets = tbl["targets"]
    if not isinstance(raw_targets, (list, tuple)):
        raise TrackB1ContractError("supervision_table.targets must be a list or tuple")

    parsed_targets: Dict[str, TargetSupervisionRecord] = {}
    for t_idx, rt in enumerate(raw_targets):
        td = _require_mapping(rt, f"targets[{t_idx}]")
        for req_tk in ("target_id", "family_id", "partition", "slots", "supervision_sha256"):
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
                raise TrackB1ContractError(
                    f"Invalid supervision slot_id `{sid}` on `{tid}`"
                )
            if sid in slots_by_id:
                raise TrackB1ContractError(
                    f"Duplicate supervision slot_id `{sid}` on `{tid}`"
                )
            csha = require_valid_sha256_hex(
                sd["coords_sha256"], f"supervision[{tid}].slot[{sid}].coords_sha256"
            )
            raw_status, raw_val = validate_utility_status_pair(
                sd["raw_status"],
                sd["raw_pr_dockq"],
                field_prefix=f"supervision[{tid}].slot[{sid}].raw_pr_dockq",
            )

            loc_status_raw = sd.get("localrel_status", None)
            loc_val_raw = sd.get("localrel_pr_dockq", None)
            if loc_status_raw is None and loc_val_raw is None:
                loc_status, loc_val = None, None
            else:
                loc_status, loc_val = validate_utility_status_pair(
                    loc_status_raw,
                    loc_val_raw,
                    field_prefix=f"supervision[{tid}].slot[{sid}].localrel_pr_dockq",
                )

            slots_by_id[sid] = SlotSupervisionRecord(
                target_id=tid,
                slot_id=sid,
                coords_sha256=csha,
                raw_status=raw_status,
                raw_pr_dockq=raw_val,
                localrel_status=loc_status,
                localrel_pr_dockq=loc_val,
            )

        if tuple(sorted(slots_by_id.keys())) != REQUIRED_SLOT_IDS:
            raise TrackB1ContractError(
                f"Supervision slots on `{tid}` are not contiguous 0..9"
            )
        ordered_slots = tuple(slots_by_id[s] for s in REQUIRED_SLOT_IDS)
        declared_sup_sha = require_valid_sha256_hex(
            td["supervision_sha256"], f"targets[{t_idx}].supervision_sha256"
        )
        actual_sup_sha = compute_target_supervision_sha256(
            target_id=tid,
            family_id=fid,
            partition=t_part,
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
            slots=ordered_slots,
            supervision_sha256=actual_sup_sha,
        )

    declared_tbl_sha = require_valid_sha256_hex(tbl["table_sha256"], "table_sha256")
    actual_tbl_sha = compute_supervision_table_sha256(
        schema_version=schema_version,
        partition=partition,
        targets=parsed_targets,
    )
    if actual_tbl_sha != declared_tbl_sha:
        raise TrackB1IntegrityError(
            f"table_sha256 mismatch: declared `{declared_tbl_sha}`, computed `{actual_tbl_sha}`"
        )

    return SupervisionTable(
        schema_version=schema_version,
        partition=partition,
        targets=parsed_targets,
        table_sha256=actual_tbl_sha,
    )


def bind_pools_and_supervision_strict(
    pools: Sequence[BlindTargetPool],
    supervision: SupervisionTable,
) -> Tuple[Tuple[BlindTargetPool, TargetSupervisionRecord], ...]:
    """Bind blind pools to isolated supervision records for training or evaluation ONLY.

    Verifies exact 1-to-1 target alignment, partition match, family_id match, and
    per-slot coords_sha256 identity.
    """
    if not isinstance(supervision, SupervisionTable):
        raise TrackB1ContractError(
            f"Expected SupervisionTable; got {type(supervision).__name__}"
        )
    pool_map: Dict[str, BlindTargetPool] = {}
    for p in pools:
        if not isinstance(p, BlindTargetPool):
            raise TrackB1ContractError(
                f"Expected BlindTargetPool element; got {type(p).__name__}"
            )
        if p.target_id in pool_map:
            raise TrackB1ContractError(f"Duplicate pool target_id `{p.target_id}`")
        pool_map[p.target_id] = p

    pool_ids = set(pool_map.keys())
    sup_ids = set(supervision.targets.keys())
    if pool_ids != sup_ids:
        missing_sup = sorted(pool_ids - sup_ids)
        extra_sup = sorted(sup_ids - pool_ids)
        raise TrackB1IntegrityError(
            f"Pool/supervision target mismatch: missing_in_supervision={missing_sup}, "
            f"extra_in_supervision={extra_sup}"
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
        for s in REQUIRED_SLOT_IDS:
            if pool.candidates[s].coords_sha256 != sup.slots[s].coords_sha256:
                raise TrackB1IntegrityError(
                    f"Slot coords_sha256 mismatch binding `{tid}` slot {s}: "
                    f"pool=`{pool.candidates[s].coords_sha256}`, sup=`{sup.slots[s].coords_sha256}`"
                )
        pairs.append((pool, sup))

    pairs.sort(key=lambda pair: (pair[0].family_id, pair[0].target_id))
    return tuple(pairs)
