"""Phase 7 Card #9 (Stage A1) — Trusted Oracle Generator, Strict Schema Validator & Bounded Query Proxy.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation of:
  1. Trusted `oracle_gen`: produces strictly separated `sealed_oracle_bundle`
     (containing `q_hold`, hidden nuisance parameters, true coords SHA-256,
     pre-sealed full `potential_response_table`, and ground-truth utilities)
     and strictly whitelisted public `working_obs`.
  2. `validate_working_obs_strict`: exact nested-whitelist validator rejecting
     any unexpected key, NaN/Inf, invalid sigma/q shape, duplicate key, or
     hidden-class leakage tag.
  3. `SealedQueryProxy` & `SealedQueryProxyFactory`: fixed-quota, fixed-length
     standardized query IPC (`{query_key, status, reading_value_or_none}`) with
     strictly independent per-(target, strategy, K) sessions and full transcript
     logging.
  4. Four-role workspace file-visibility & read-only manifest verifier (explicitly
     NOT claiming 4-way kernel UID isolation when fewer than 4 OS UIDs exist).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from card9_saxs_physics_v1 import (
    build_q_split,
    compute_truth_allatom_saxs_chunked,
    simulate_saxs_observation,
)

WORKING_OBS_SCHEMA_VERSION = "card9_working_obs_v1"
SEALED_ORACLE_SCHEMA_VERSION = "card9_sealed_oracle_v1"

ALLOWED_TOP_KEYS: frozenset = frozenset(
    {
        "schema_version",
        "anon_target_id",
        "scenario_spec_id",
        "q_work_grid",
        "I_work",
        "sigma_work",
        "cov_work_optional",
        "loc_work_obs",
        "query_menu_blind_keys",
    }
)

ALLOWED_LOC_OBS_KEYS: frozenset = frozenset(
    {
        "obs_id",
        "source_id",
        "prot_res_group",
        "rna_res_group",
        "reading_type",
        "status",
        "value_or_none",
        "noise_sd",
        "conflict_group_id",
    }
)

ALLOWED_QUERY_KEY_KEYS: frozenset = frozenset(
    {
        "query_key",
        "prot_res_group",
        "rna_res_group",
        "reading_type",
        "expected_noise_sd",
    }
)

ALLOWED_RESPONSE_KEYS: frozenset = frozenset(
    {
        "query_key",
        "status",
        "reading_value_or_none",
    }
)

VALID_OBS_STATUSES: frozenset = frozenset({"OK", "EMPTY", "UNAVAILABLE"})
VALID_READING_TYPES: frozenset = frozenset({"DISTANCE_A"})

# Belt-and-suspenders hidden-class leakage substring blocklist for public IDs
FORBIDDEN_LEAK_TOKENS: Tuple[str, ...] = (
    "q_hold",
    "sealed",
    "oracle",
    "true_",
    "truth",
    "enantiomorph",
    "alias",
    "null_regime",
    "pdb",
    "family_",
    "dockq",
    "hidden",
    "secret",
)


# ---------------------------------------------------------------------------
# Deterministic Cryptographic Seeding & Serialization Helpers
# ---------------------------------------------------------------------------
def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON-compatible object to canonical UTF-8 bytes (no NaN/Inf)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of canonical JSON serialization."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def deterministic_rng_from_parts(*parts: Any) -> np.random.Generator:
    """Derive a reproducible PCG64 Generator from ordered seed components."""
    joined = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(joined).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


def compute_coords_sha256(coords: np.ndarray, elements: Sequence[str]) -> str:
    """Compute deterministic content hash of rounded truth coordinates + elements."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] != len(elements):
        raise ValueError("Invalid coords or elements shape for coords hash.")
    payload = [
        [str(elem).strip().upper(), round(float(x), 6), round(float(y), 6), round(float(z), 6)]
        for elem, (x, y, z) in zip(elements, pts)
    ]
    return sha256_canonical(payload)


def _check_no_leak_tokens(value: str, field_name: str) -> None:
    low = value.lower()
    for token in FORBIDDEN_LEAK_TOKENS:
        if token in low:
            raise ValueError(
                f"Hidden-class/oracle leakage token {token!r} forbidden in public field {field_name!r}: {value!r}"
            )


def _require_finite_float(val: Any, name: str, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a numeric float, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval!r}.")
    if positive and fval <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {fval}.")
    if nonnegative and fval < 0.0:
        raise ValueError(f"{name} must be non-negative, got {fval}.")
    return fval


def _require_res_group(val: Any, name: str) -> List[str]:
    if not isinstance(val, list) or len(val) == 0:
        raise ValueError(f"{name} must be a non-empty list of residue ID strings.")
    out: List[str] = []
    seen: Set[str] = set()
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings.")
        s = item.strip()
        _check_no_leak_tokens(s, name)
        if s in seen:
            raise ValueError(f"Duplicate residue entry {s!r} in {name}.")
        seen.add(s)
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Strict Nested-Whitelist Validator for Public `working_obs`
# ---------------------------------------------------------------------------
def validate_working_obs_strict(working_obs: Any) -> Dict[str, Any]:
    """Validate public `working_obs` against the exact nested whitelist contract.

    Rejects any unexpected/missing key at top level or inside nested records,
    NaN/Inf, non-positive sigma_work, non-increasing/non-positive q_work_grid,
    shape mismatch, duplicate obs_id/query_key, or hidden-class leakage tokens.
    """
    if not isinstance(working_obs, dict):
        raise ValueError("working_obs must be a dict.")

    actual_top = set(working_obs.keys())
    extra_top = actual_top - ALLOWED_TOP_KEYS
    missing_top = ALLOWED_TOP_KEYS - actual_top
    if extra_top:
        raise ValueError(f"Forbidden/unexpected top-level keys in working_obs: {sorted(extra_top)}")
    if missing_top:
        raise ValueError(f"Missing required top-level keys in working_obs: {sorted(missing_top)}")

    if working_obs["schema_version"] != WORKING_OBS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported working_obs schema_version: {working_obs['schema_version']!r}"
        )

    for id_field in ("anon_target_id", "scenario_spec_id"):
        val = working_obs[id_field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{id_field} must be a non-empty string.")
        _check_no_leak_tokens(val, id_field)

    # Validate q_work_grid, I_work, sigma_work
    for arr_field in ("q_work_grid", "I_work", "sigma_work"):
        if not isinstance(working_obs[arr_field], list) or len(working_obs[arr_field]) == 0:
            raise ValueError(f"{arr_field} must be a non-empty list of floats.")

    q_list = [_require_finite_float(x, "q_work_grid", positive=True) for x in working_obs["q_work_grid"]]
    i_list = [_require_finite_float(x, "I_work") for x in working_obs["I_work"]]
    s_list = [_require_finite_float(x, "sigma_work", positive=True) for x in working_obs["sigma_work"]]

    n_q = len(q_list)
    if len(i_list) != n_q or len(s_list) != n_q:
        raise ValueError(
            f"Shape mismatch: len(q_work_grid)={n_q}, len(I_work)={len(i_list)}, len(sigma_work)={len(s_list)}."
        )
    if n_q < 6:
        raise ValueError(f"q_work_grid must have at least 6 points, got {n_q}.")
    for idx in range(1, n_q):
        if q_list[idx] <= q_list[idx - 1]:
            raise ValueError("q_work_grid must be strictly increasing.")

    # Optional covariance matrix strictly matching (n_q, n_q)
    cov_opt = working_obs["cov_work_optional"]
    if cov_opt is not None:
        if not isinstance(cov_opt, list) or len(cov_opt) != n_q:
            raise ValueError("cov_work_optional must be None or a (n_q x n_q) nested list.")
        for r_idx, row in enumerate(cov_opt):
            if not isinstance(row, list) or len(row) != n_q:
                raise ValueError(f"cov_work_optional row {r_idx} has wrong length.")
            for c_idx, cell in enumerate(row):
                _require_finite_float(cell, f"cov_work_optional[{r_idx}][{c_idx}]")

    # Validate loc_work_obs strictly
    loc_obs = working_obs["loc_work_obs"]
    if not isinstance(loc_obs, list):
        raise ValueError("loc_work_obs must be a list.")
    seen_obs_ids: Set[str] = set()
    for idx, rec in enumerate(loc_obs):
        if not isinstance(rec, dict):
            raise ValueError(f"loc_work_obs[{idx}] must be a dict.")
        rkeys = set(rec.keys())
        if rkeys != ALLOWED_LOC_OBS_KEYS:
            raise ValueError(
                f"loc_work_obs[{idx}] keys mismatch. Extra={sorted(rkeys - ALLOWED_LOC_OBS_KEYS)}, "
                f"Missing={sorted(ALLOWED_LOC_OBS_KEYS - rkeys)}"
            )
        obs_id = rec["obs_id"]
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise ValueError(f"loc_work_obs[{idx}].obs_id must be a non-empty string.")
        _check_no_leak_tokens(obs_id, "obs_id")
        if obs_id in seen_obs_ids:
            raise ValueError(f"Duplicate obs_id in loc_work_obs: {obs_id!r}")
        seen_obs_ids.add(obs_id)

        source_id = rec["source_id"]
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"loc_work_obs[{idx}].source_id must be a non-empty string.")
        _check_no_leak_tokens(source_id, "source_id")

        _require_res_group(rec["prot_res_group"], f"loc_work_obs[{idx}].prot_res_group")
        _require_res_group(rec["rna_res_group"], f"loc_work_obs[{idx}].rna_res_group")

        if rec["reading_type"] not in VALID_READING_TYPES:
            raise ValueError(f"Invalid reading_type: {rec['reading_type']!r}")
        status = rec["status"]
        if status not in VALID_OBS_STATUSES:
            raise ValueError(f"Invalid status in loc_work_obs[{idx}]: {status!r}")
        if status == "OK":
            _require_finite_float(rec["value_or_none"], f"loc_work_obs[{idx}].value_or_none", nonnegative=True)
        else:
            if rec["value_or_none"] is not None:
                raise ValueError(f"loc_work_obs[{idx}].value_or_none must be None when status={status!r}.")
        _require_finite_float(rec["noise_sd"], f"loc_work_obs[{idx}].noise_sd", positive=True)
        cg = rec["conflict_group_id"]
        if cg is not None:
            if not isinstance(cg, str) or not cg.strip():
                raise ValueError(f"loc_work_obs[{idx}].conflict_group_id must be None or non-empty string.")
            _check_no_leak_tokens(cg, "conflict_group_id")

    # Validate query_menu_blind_keys strictly
    menu = working_obs["query_menu_blind_keys"]
    if not isinstance(menu, list):
        raise ValueError("query_menu_blind_keys must be a list.")
    seen_qkeys: Set[str] = set()
    for idx, qitem in enumerate(menu):
        if not isinstance(qitem, dict):
            raise ValueError(f"query_menu_blind_keys[{idx}] must be a dict.")
        qkeys = set(qitem.keys())
        if qkeys != ALLOWED_QUERY_KEY_KEYS:
            raise ValueError(
                f"query_menu_blind_keys[{idx}] keys mismatch. Extra={sorted(qkeys - ALLOWED_QUERY_KEY_KEYS)}, "
                f"Missing={sorted(ALLOWED_QUERY_KEY_KEYS - qkeys)}"
            )
        qk = qitem["query_key"]
        if not isinstance(qk, str) or not qk.strip():
            raise ValueError(f"query_menu_blind_keys[{idx}].query_key must be a non-empty string.")
        _check_no_leak_tokens(qk, "query_key")
        if qk in seen_qkeys:
            raise ValueError(f"Duplicate query_key in query_menu_blind_keys: {qk!r}")
        seen_qkeys.add(qk)
        _require_res_group(qitem["prot_res_group"], f"query_menu_blind_keys[{idx}].prot_res_group")
        _require_res_group(qitem["rna_res_group"], f"query_menu_blind_keys[{idx}].rna_res_group")
        if qitem["reading_type"] not in VALID_READING_TYPES:
            raise ValueError(f"Invalid reading_type in query menu: {qitem['reading_type']!r}")
        _require_finite_float(
            qitem["expected_noise_sd"], f"query_menu_blind_keys[{idx}].expected_noise_sd", positive=True
        )

    return working_obs


# ---------------------------------------------------------------------------
# Standardized Fixed-Length Query Response Framing & Bounded Proxy
# ---------------------------------------------------------------------------
def standardize_query_response(
    query_key: str,
    status: str,
    reading_value_or_none: Optional[float],
) -> Dict[str, Any]:
    """Build exact 3-key standardized query proxy response record."""
    if not isinstance(query_key, str) or not query_key.strip():
        raise ValueError("query_key must be a non-empty string.")
    if status not in VALID_OBS_STATUSES:
        raise ValueError(f"Invalid response status: {status!r}")
    if status == "OK":
        val = round(_require_finite_float(reading_value_or_none, "reading_value_or_none", nonnegative=True), 6)
    else:
        if reading_value_or_none is not None:
            raise ValueError(f"reading_value_or_none must be None when status={status!r}.")
        val = None
    return {
        "query_key": query_key,
        "status": status,
        "reading_value_or_none": val,
    }


def serialize_fixed_length_response(resp: Dict[str, Any], fixed_bytes: int = 128) -> bytes:
    """Serialize response into an exact fixed-byte UTF-8 frame (no length side-channel)."""
    if set(resp.keys()) != ALLOWED_RESPONSE_KEYS:
        raise ValueError("Response dict violates exact 3-key schema.")
    raw = canonical_json_bytes(resp)
    if len(raw) > fixed_bytes:
        raise ValueError(f"Serialized response ({len(raw)} bytes) exceeds fixed_bytes={fixed_bytes}.")
    return raw + b" " * (fixed_bytes - len(raw))


def deserialize_fixed_length_response(frame: bytes, fixed_bytes: int = 128) -> Dict[str, Any]:
    """Parse fixed-byte response frame and validate its 3-key schema."""
    if not isinstance(frame, (bytes, bytearray)) or len(frame) != fixed_bytes:
        raise ValueError(f"Expected exact {fixed_bytes}-byte response frame.")
    obj = json.loads(frame.decode("utf-8").strip())
    if not isinstance(obj, dict) or set(obj.keys()) != ALLOWED_RESPONSE_KEYS:
        raise ValueError("Decoded frame does not match exact 3-key response schema.")
    return standardize_query_response(obj["query_key"], obj["status"], obj["reading_value_or_none"])


class SealedQueryProxy:
    """Trusted bounded query proxy for a single independent (target, strategy, K) session.

    Holds a deep-copied private potential response table, enforces hard quota K,
    returns only fixed-length standardized 3-key payloads, logs every query step,
    and never exposes unqueried entries, scores, or ground truth.
    """

    def __init__(
        self,
        session_id: str,
        potential_response_table: Dict[str, Dict[str, Any]],
        allowed_query_keys: Sequence[str],
        quota_K: int,
        fixed_bytes: int = 128,
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if not isinstance(quota_K, int) or quota_K < 0:
            raise ValueError("quota_K must be a non-negative integer.")
        if not isinstance(fixed_bytes, int) or fixed_bytes < 64:
            raise ValueError("fixed_bytes must be an integer >= 64.")

        allowed_set = set(str(k) for k in allowed_query_keys)
        if len(allowed_set) != len(allowed_query_keys):
            raise ValueError("allowed_query_keys must not contain duplicates.")

        private_table: Dict[str, Dict[str, Any]] = {}
        for k in allowed_set:
            if k not in potential_response_table:
                raise ValueError(f"potential_response_table missing allowed query_key {k!r}.")
            entry = potential_response_table[k]
            if not isinstance(entry, dict) or set(entry.keys()) != ALLOWED_RESPONSE_KEYS:
                raise ValueError(f"Invalid table entry schema for {k!r}.")
            if entry["query_key"] != k:
                raise ValueError(f"Mismatched query_key inside table entry for {k!r}.")
            private_table[k] = standardize_query_response(
                entry["query_key"], entry["status"], entry["reading_value_or_none"]
            )

        self._session_id: str = session_id
        self._quota_K: int = quota_K
        self._fixed_bytes: int = fixed_bytes
        self._allowed_keys: frozenset = frozenset(allowed_set)
        self._private_table: Dict[str, Dict[str, Any]] = private_table
        self._queried_keys: Set[str] = set()
        self._transcript: List[Dict[str, Any]] = []

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def quota_K(self) -> int:
        return self._quota_K

    @property
    def queries_used(self) -> int:
        return len(self._transcript)

    @property
    def queries_remaining(self) -> int:
        return self._quota_K - len(self._transcript)

    def query(self, query_key: str) -> Dict[str, Any]:
        """Execute one bounded query and return a standardized 3-key payload."""
        if len(self._transcript) >= self._quota_K:
            raise ValueError(
                f"Session {self._session_id!r} exceeded query quota K={self._quota_K}."
            )
        if not isinstance(query_key, str) or query_key not in self._allowed_keys:
            raise ValueError(f"Invalid or unauthorized query_key {query_key!r}.")
        if query_key in self._queried_keys:
            raise ValueError(
                f"Duplicate query_key {query_key!r} within session {self._session_id!r}."
            )

        raw_entry = self._private_table[query_key]
        # Round-trip through exact fixed-length frame to enforce bounded IPC width
        frame = serialize_fixed_length_response(raw_entry, fixed_bytes=self._fixed_bytes)
        delivered = deserialize_fixed_length_response(frame, fixed_bytes=self._fixed_bytes)

        self._queried_keys.add(query_key)
        self._transcript.append(
            {
                "step_index": len(self._transcript),
                "query_key": query_key,
                "response": copy.deepcopy(delivered),
                "frame_bytes": len(frame),
            }
        )
        return copy.deepcopy(delivered)

    def export_transcript(self) -> List[Dict[str, Any]]:
        """Return a deep copy of the ordered delivered transcript for provenance."""
        return copy.deepcopy(self._transcript)


class SealedQueryProxyFactory:
    """Issues strictly independent SealedQueryProxy sessions per (target, strategy, K)."""

    def __init__(
        self,
        anon_target_id: str,
        potential_response_table: Dict[str, Dict[str, Any]],
        allowed_query_keys: Sequence[str],
        fixed_bytes: int = 128,
    ) -> None:
        self._anon_target_id = str(anon_target_id)
        self._table = copy.deepcopy(potential_response_table)
        self._allowed_keys = list(allowed_query_keys)
        self._fixed_bytes = int(fixed_bytes)
        self._issued_sessions: Set[str] = set()

    def open_session(self, strategy_budget_key: str, quota_K: int) -> SealedQueryProxy:
        session_id = f"{self._anon_target_id}::{strategy_budget_key}::K={quota_K}"
        if session_id in self._issued_sessions:
            raise ValueError(
                f"Independent proxy session violation: session {session_id!r} already issued."
            )
        self._issued_sessions.add(session_id)
        return SealedQueryProxy(
            session_id=session_id,
            potential_response_table=self._table,
            allowed_query_keys=self._allowed_keys,
            quota_K=quota_K,
            fixed_bytes=self._fixed_bytes,
        )


# ---------------------------------------------------------------------------
# Trusted `oracle_gen` Bundle Generator
# ---------------------------------------------------------------------------
def _residue_centroids_from_atoms(atoms: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    grouped: Dict[str, List[np.ndarray]] = {}
    for a in atoms:
        rk = f"{a['chain_id']}:{int(a['res_id'])}"
        grouped.setdefault(rk, []).append(np.asarray(a["coord"], dtype=np.float64))
    return {rk: np.mean(pts, axis=0) for rk, pts in grouped.items()}


def _min_group_distance(
    centroids: Dict[str, np.ndarray],
    prot_res_group: Sequence[str],
    rna_res_group: Sequence[str],
) -> float:
    best = float("inf")
    for pr in prot_res_group:
        if pr not in centroids:
            raise ValueError(f"Protein residue {pr!r} missing from truth atoms.")
        for rr in rna_res_group:
            if rr not in centroids:
                raise ValueError(f"RNA residue {rr!r} missing from truth atoms.")
            d = float(np.linalg.norm(centroids[pr] - centroids[rr]))
            if d < best:
                best = d
    return best


def generate_oracle_and_working_bundle(
    master_seed: int,
    family_id: str,
    scenario_id: str,
    rep_id: int,
    anon_target_id: str,
    scenario_spec_id: str,
    true_atoms: Sequence[Dict[str, Any]],
    true_candidate_id: str,
    loc_obs_specs: Sequence[Dict[str, Any]],
    query_menu_specs: Sequence[Dict[str, Any]],
    ground_truth_eval: Dict[str, Any],
    q_split: Optional[Dict[str, Any]] = None,
    noise_cfg: Optional[Dict[str, Any]] = None,
    is_null_regime: bool = False,
    null_regime_type: Optional[str] = None,
    expose_cov_work: bool = False,
    block_size: int = 128,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trusted `oracle_gen`: generate paired (sealed_oracle_bundle, working_obs).

    Deterministically seeded per (master_seed, family_id, scenario_id, rep_id).
    Computes all-atom Cromer-Mann + displaced-solvent + hydration-shell X-ray SAXS
    on full [q_work | gap | q_hold], pre-seals the complete query potential response
    table, and strictly validates the emitted public `working_obs`.
    """
    rng = deterministic_rng_from_parts(master_seed, family_id, scenario_id, rep_id)
    qs = q_split if q_split is not None else build_q_split()
    ncfg = dict(noise_cfg) if noise_cfg is not None else {}

    coords = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elements = [str(a["element"]).strip().upper() for a in true_atoms]
    coords_hash = compute_coords_sha256(coords, elements)

    I_true_full = compute_truth_allatom_saxs_chunked(
        coords=coords,
        elements=elements,
        q_grid=qs["q_full"],
        include_solvent=bool(ncfg.get("include_solvent", True)),
        include_hydration=bool(ncfg.get("include_hydration", True)),
        block_size=block_size,
    )

    sim = simulate_saxs_observation(
        I_true_full=I_true_full,
        q_split=qs,
        rng=rng,
        scale_true=ncfg.get("scale_true"),
        bg_true=ncfg.get("bg_true"),
        rel_noise_base=float(ncfg.get("rel_noise_base", 0.015)),
        high_q_noise_slope=float(ncfg.get("high_q_noise_slope", 0.08)),
        corr_fraction=float(ncfg.get("corr_fraction", 0.35)),
        corr_len_q=float(ncfg.get("corr_len_q", 0.012)),
        pure_background=bool(ncfg.get("pure_background", False)),
    )

    centroids = _residue_centroids_from_atoms(true_atoms)

    # Build public working localization observations
    loc_work_obs: List[Dict[str, Any]] = []
    for spec in loc_obs_specs:
        status = str(spec.get("status", "OK"))
        noise_sd = float(spec.get("noise_sd", 1.5))
        if status == "OK":
            if "override_value" in spec and spec["override_value"] is not None:
                obs_val = round(float(spec["override_value"]), 6)
            else:
                true_d = _min_group_distance(centroids, spec["prot_res_group"], spec["rna_res_group"])
                noisy_d = max(0.5, true_d + float(rng.normal(0.0, noise_sd)))
                obs_val = round(noisy_d, 6)
        else:
            obs_val = None
        loc_work_obs.append(
            {
                "obs_id": str(spec["obs_id"]),
                "source_id": str(spec["source_id"]),
                "prot_res_group": list(spec["prot_res_group"]),
                "rna_res_group": list(spec["rna_res_group"]),
                "reading_type": str(spec.get("reading_type", "DISTANCE_A")),
                "status": status,
                "value_or_none": obs_val,
                "noise_sd": round(noise_sd, 6),
                "conflict_group_id": spec.get("conflict_group_id"),
            }
        )

    # Build public blind query menu AND pre-sealed full potential_response_table
    query_menu_blind_keys: List[Dict[str, Any]] = []
    potential_response_table: Dict[str, Dict[str, Any]] = {}
    for qspec in query_menu_specs:
        qk = str(qspec["query_key"])
        exp_sd = float(qspec.get("expected_noise_sd", 1.2))
        q_status = str(qspec.get("sealed_status", "OK"))
        if q_status == "OK":
            if "override_response_value" in qspec and qspec["override_response_value"] is not None:
                q_val = round(float(qspec["override_response_value"]), 6)
            else:
                true_d = _min_group_distance(centroids, qspec["prot_res_group"], qspec["rna_res_group"])
                q_val = round(max(0.5, true_d + float(rng.normal(0.0, exp_sd))), 6)
        else:
            q_val = None

        query_menu_blind_keys.append(
            {
                "query_key": qk,
                "prot_res_group": list(qspec["prot_res_group"]),
                "rna_res_group": list(qspec["rna_res_group"]),
                "reading_type": str(qspec.get("reading_type", "DISTANCE_A")),
                "expected_noise_sd": round(exp_sd, 6),
            }
        )
        potential_response_table[qk] = standardize_query_response(qk, q_status, q_val)

    working_obs: Dict[str, Any] = {
        "schema_version": WORKING_OBS_SCHEMA_VERSION,
        "anon_target_id": str(anon_target_id),
        "scenario_spec_id": str(scenario_spec_id),
        "q_work_grid": [round(float(x), 8) for x in qs["q_work"]],
        "I_work": [round(float(x), 8) for x in sim["I_work_obs"]],
        "sigma_work": [round(float(x), 8) for x in sim["sigma_work"]],
        "cov_work_optional": (
            [[round(float(v), 10) for v in row] for row in sim["cov_work"]]
            if expose_cov_work
            else None
        ),
        "loc_work_obs": loc_work_obs,
        "query_menu_blind_keys": query_menu_blind_keys,
    }
    validate_working_obs_strict(working_obs)

    sealed_oracle_bundle: Dict[str, Any] = {
        "schema_version": SEALED_ORACLE_SCHEMA_VERSION,
        "anon_target_id": str(anon_target_id),
        "family_id": str(family_id),
        "scenario_id": str(scenario_id),
        "rep_id": int(rep_id),
        "scenario_spec_id": str(scenario_spec_id),
        "q_hold_grid": [round(float(x), 8) for x in qs["q_hold"]],
        "I_hold_obs": [round(float(x), 8) for x in sim["I_hold_obs"]],
        "sigma_hold": [round(float(x), 8) for x in sim["sigma_hold"]],
        "I_hold_true": [round(float(x), 8) for x in sim["I_hold_true"]],
        "hidden_params": {
            **sim["hidden_params"],
            "true_candidate_id": str(true_candidate_id),
            "true_coords_sha256": coords_hash,
            "is_null_regime": bool(is_null_regime),
            "null_regime_type": null_regime_type,
        },
        "potential_response_table": potential_response_table,
        "ground_truth_eval": copy.deepcopy(ground_truth_eval),
        "working_obs_sha256": sha256_canonical(working_obs),
    }

    return sealed_oracle_bundle, working_obs


# ---------------------------------------------------------------------------
# Four-Role Workspace Boundary Manifest & Isolation Verifier
# ---------------------------------------------------------------------------
def build_directory_manifest(root_dir: Path, role: str) -> Dict[str, Any]:
    """Build SHA-256 file-visibility manifest for a role workspace directory."""
    root = Path(root_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Workspace directory for role {role!r} does not exist: {root}")
    files: Dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            files[rel] = h
    return {
        "role": str(role),
        "root_dir": str(root),
        "visible_files": files,
        "os_uid": int(os.getuid()) if hasattr(os, "getuid") else -1,
        "four_way_kernel_uid_isolation_claimed": False,
    }


def verify_role_workspace_separation(
    oracle_dir: Path,
    pool_dir: Path,
    solver_dir: Path,
    eval_dir: Path,
    sealed_filename_markers: Iterable[str] = ("sealed_oracle", "q_hold", "potential_response"),
) -> Dict[str, Any]:
    """Verify distinct role directories and confirm zero sealed files leak into unprivileged workspaces."""
    dirs = {
        "oracle_gen": Path(oracle_dir).resolve(),
        "pool_gen": Path(pool_dir).resolve(),
        "blind_solver": Path(solver_dir).resolve(),
        "locked_eval": Path(eval_dir).resolve(),
    }
    resolved_list = list(dirs.values())
    if len(set(resolved_list)) != 4:
        raise ValueError("All four role workspaces must be distinct directories.")

    # Ensure no role directory is nested inside another
    for r1, p1 in dirs.items():
        for r2, p2 in dirs.items():
            if r1 == r2:
                continue
            try:
                p1.relative_to(p2)
                raise ValueError(f"Role workspace {r1!r} ({p1}) must not be nested inside {r2!r} ({p2}).")
            except ValueError as exc:
                if "must not be nested" in str(exc):
                    raise

    manifests = {role: build_directory_manifest(path, role) for role, path in dirs.items()}

    markers = tuple(m.lower() for m in sealed_filename_markers)
    for unpriv_role in ("pool_gen", "blind_solver"):
        for rel_name in manifests[unpriv_role]["visible_files"]:
            low = rel_name.lower()
            for m in markers:
                if m in low:
                    raise ValueError(
                        f"Sealed artifact {rel_name!r} leaked into unprivileged workspace {unpriv_role!r}!"
                    )

    # Confirm exact sealed file hashes from oracle_gen do NOT appear inside blind_solver
    oracle_sealed_hashes = {
        digest
        for rel, digest in manifests["oracle_gen"]["visible_files"].items()
        if any(m in rel.lower() for m in markers)
    }
    solver_hashes = set(manifests["blind_solver"]["visible_files"].values())
    leaked_hashes = oracle_sealed_hashes.intersection(solver_hashes)
    if leaked_hashes:
        raise ValueError(
            f"Sealed oracle content hash leaked into blind_solver workspace: {sorted(leaked_hashes)}"
        )

    return {
        "status": "VERIFIED",
        "four_way_kernel_uid_isolation_claimed": False,
        "manifests": manifests,
    }
