"""Phase 7 Card #9 (Stage A1) V3 — Trusted Oracle Generator, Lossless Pool Canonicalizer, Strict Schema Validator & Multi-Process Trusted Query Proxy.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert implementation of:
  1. Single Canonical Lossless Precision for Blind Pool Hashing & Solving (A1.V3-2):
     - `canonicalize_blind_pool` serializes ALL blind pool numeric fields (`native_score`,
       atom coordinates, optional `physical_metrics`) as exact lossless IEEE-754 float64
       values with validated exact JSON round-trip (ZERO truncation to 10/6 decimals),
       so ANY `3e-11` perturbation changes BOTH `blind_pool_sha256` AND solver inputs
       identically.
  2. Post-Delivery `I_work` Precision Finalization Before `sigma_work`/`cov_work` (A1.V3-2):
     - `generate_oracle_and_working_bundle` finalizes delivered `(q_work, I_work)` to exact
       public wire precision FIRST, then derives `sigma_work` and `cov_work_optional`
       strictly from that finalized public `I_work` array (ZERO pre-rounding truth leakage).
  3. `validate_working_obs_strict`: exact nested-whitelist validator rejecting
     any unexpected key, NaN/Inf, invalid sigma/q shape, duplicate key, or
     hidden-class leakage tag.
  4. Authoritative Trusted-Side Query Proxy (`SealedQueryProxy`,
     `SealedQueryProxyFactory`, `PipeQueryProxyServer`, `PipeQueryProxyClient`):
     - Proxy owns sealed `potential_response_table` and `AUTHORITATIVE_STRATEGY_QUOTA`;
       NEVER trusts caller-passed quota.
     - Enforces upfront key pre-commitment for `Arm 4_fixed (K=1/2)` BEFORE opening.
     - Emits exact fixed-length (128-byte) 3-key frames and exports deterministic
       `session_metadata`, `session_transcripts`, `policy_violation_events`, and
       `proxy_audit_deterministic_sha256` for full confirmatory cross-verification.
  5. Four-role workspace boundary verifier with honest OS privilege / UID disclosure.

CLI entrypoints:
  - `proxy-server`: run trusted query proxy as a separate OS process over stdio pipes.
  - `verify-workspaces`: verify four-role workspace isolation and permission modes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import numbers
import os
import stat
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

WORKING_OBS_SCHEMA_VERSION = "card9_working_obs_v3"
SEALED_ORACLE_SCHEMA_VERSION = "card9_sealed_oracle_v3"
ENROLLED_ROSTER_SCHEMA_VERSION = "card9_enrolled_roster_v3"
PROXY_AUDIT_SCHEMA_VERSION = "card9_proxy_audit_v3"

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

ALLOWED_CANDIDATE_KEYS: frozenset = frozenset(
    {
        "candidate_id",
        "native_score",
        "physical_pass",
        "equiv_permutations",
        "atoms",
        "physical_metrics",
    }
)

ALLOWED_ATOM_KEYS: frozenset = frozenset(
    {
        "chain_id",
        "chain_type",
        "res_id",
        "atom_name",
        "element",
        "coord",
    }
)

VALID_OBS_STATUSES: frozenset = frozenset({"OK", "EMPTY", "UNAVAILABLE"})
VALID_READING_TYPES: frozenset = frozenset({"DISTANCE_A"})
VALID_NULL_CLASSIFICATIONS: frozenset = frozenset(
    {"NON_NULL", "PROVEN_UNINFORMATIVE_NULL", "HARD_ALIAS_STRESS"}
)
PROVEN_UNINFORMATIVE_NULL_TYPES: frozenset = frozenset(
    {"ENANTIOMORPH", "PURE_BG", "PROVEN_EXACT_UNINFORMATIVE_NULL"}
)

# Trusted-side authoritative strategy quota table (NEVER controlled by caller!)
AUTHORITATIVE_STRATEGY_QUOTA: Dict[str, int] = {
    "Arm 4 (K=1)": 1,
    "Arm 4 (K=2)": 2,
    "Arm 4_fixed (K=1)": 1,
    "Arm 4_fixed (K=2)": 2,
    "Arm 4_rand (K=1)": 1,
    "Arm 4_rand (K=2)": 2,
}

# Strategies that MUST pre-commit ordered query keys BEFORE proxy serves any query
PRECOMMIT_REQUIRED_STRATEGIES: frozenset = frozenset(
    {"Arm 4_fixed (K=1)", "Arm 4_fixed (K=2)"}
)

POLICY_VIOLATION_EVENTS: frozenset = frozenset(
    {
        "CALLER_QUOTA_OVERRIDE_IGNORED",
        "QUERY_REJECTED_QUOTA_EXCEEDED",
        "QUERY_REJECTED_UNAUTHORIZED_KEY",
        "QUERY_REJECTED_DUPLICATE_KEY",
        "QUERY_REJECTED_PRECOMMIT_VIOLATION",
        "QUERY_REJECTED_UNKNOWN_SESSION",
        "SESSION_REJECTED_DUPLICATE",
        "SESSION_REJECTED_UNAUTHORIZED_STRATEGY",
        "SESSION_REJECTED_UNKNOWN_TARGET",
        "SESSION_REJECTED_MISSING_PRECOMMIT",
        "SESSION_REJECTED_INVALID_PRECOMMIT",
        "SESSION_REJECTED_UNAUTHORIZED_PRECOMMIT_KEY",
        "UNKNOWN_OP_REJECTED",
        "PROTOCOL_PARSE_ERROR",
    }
)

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
# Deterministic Cryptographic Seeding & Lossless Canonical Serialization Helpers
# ---------------------------------------------------------------------------
def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON-compatible object to canonical UTF-8 bytes (no NaN/Inf)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Compute SHA-256 hex digest of canonical JSON serialization."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def canonical_lossless_float(val: Any, name: str = "float") -> float:
    """Validate and return an exact lossless IEEE-754 float64 with verified JSON round-trip."""
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a real float, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval!r}.")
    if fval == 0.0:
        fval = 0.0
    rt = json.loads(json.dumps(fval, allow_nan=False))
    if float(rt) != fval:
        raise ValueError(f"{name} failed exact IEEE-754 JSON round-trip: {fval!r} != {rt!r}.")
    return fval


def _canonicalize_metrics_recursive(val: Any, name: str) -> Any:
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, numbers.Integral) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, numbers.Real):
        return canonical_lossless_float(val, name=name)
    if isinstance(val, (list, tuple)):
        return [_canonicalize_metrics_recursive(x, f"{name}[{i}]") for i, x in enumerate(val)]
    if isinstance(val, dict):
        out: Dict[str, Any] = {}
        for k in sorted(val.keys()):
            if not isinstance(k, str):
                raise ValueError(f"{name} keys must be strings, got {type(k).__name__}.")
            out[k] = _canonicalize_metrics_recursive(val[k], f"{name}.{k}")
        return out
    raise ValueError(f"Unsupported type in {name}: {type(val).__name__}.")


def deterministic_rng_from_parts(*parts: Any) -> Any:
    """Derive a reproducible PCG64 Generator from ordered seed components."""
    import numpy as np

    joined = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(joined).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed_int))


def compute_coords_sha256(coords: Any, elements: Sequence[str]) -> str:
    """Compute lossless deterministic content hash of truth coordinates + elements."""
    import numpy as np

    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] != len(elements):
        raise ValueError("Invalid coords or elements shape for coords hash.")
    payload = [
        [
            str(elem).strip().upper(),
            canonical_lossless_float(x, "coord_x"),
            canonical_lossless_float(y, "coord_y"),
            canonical_lossless_float(z, "coord_z"),
        ]
        for elem, (x, y, z) in zip(elements, pts)
    ]
    return sha256_canonical(payload)


def canonicalize_blind_pool(pool_candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonicalize blind RAW candidate pool ONCE with exact lossless IEEE-754 float64 precision.

    A1.V3-2 Guarantee:
      - ZERO truncation of `native_score`, atom coordinates, or `physical_metrics`.
      - Strict candidate & atom key whitelists prevent unhashed fields from reaching the solver.
      - Both `compute_blind_pool_sha256` and `blind_solver` operate on this EXACT canonical structure.
    """
    if not isinstance(pool_candidates, (list, tuple)) or len(pool_candidates) == 0:
        raise ValueError("pool_candidates must be a non-empty sequence.")
    sorted_cands = sorted(pool_candidates, key=lambda c: str(c["candidate_id"]))
    seen_ids: Set[str] = set()
    canonical_list: List[Dict[str, Any]] = []
    for cand in sorted_cands:
        if not isinstance(cand, dict):
            raise ValueError("Each candidate in pool_candidates must be a dict.")
        extra_ck = set(cand.keys()) - ALLOWED_CANDIDATE_KEYS
        if extra_ck:
            raise ValueError(f"Unexpected unhashed keys in blind pool candidate: {sorted(extra_ck)}")
        for req_ck in ("candidate_id", "native_score", "atoms"):
            if req_ck not in cand:
                raise ValueError(f"Blind pool candidate missing required key {req_ck!r}.")

        cid = str(cand["candidate_id"])
        if not cid.strip():
            raise ValueError("candidate_id must be non-empty.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate candidate_id in blind pool: {cid!r}")
        seen_ids.add(cid)

        raw_atoms = cand["atoms"]
        if not isinstance(raw_atoms, (list, tuple)) or len(raw_atoms) == 0:
            raise ValueError(f"Candidate {cid!r} must have a non-empty atoms list.")
        atoms_norm: List[Dict[str, Any]] = []
        for a_idx, a in enumerate(raw_atoms):
            if not isinstance(a, dict):
                raise ValueError(f"Candidate {cid!r} atom[{a_idx}] must be a dict.")
            ak = set(a.keys())
            if ak != ALLOWED_ATOM_KEYS:
                raise ValueError(
                    f"Candidate {cid!r} atom[{a_idx}] keys mismatch: "
                    f"extra={sorted(ak - ALLOWED_ATOM_KEYS)}, missing={sorted(ALLOWED_ATOM_KEYS - ak)}"
                )
            raw_coord = a["coord"]
            if not isinstance(raw_coord, (list, tuple)) or len(raw_coord) != 3:
                raise ValueError(f"Candidate {cid!r} atom[{a_idx}].coord must have length 3.")
            ctype = str(a["chain_type"]).strip().lower()
            if ctype not in ("protein", "rna"):
                raise ValueError(f"Unsupported chain_type in candidate {cid!r}: {ctype!r}")
            atoms_norm.append(
                {
                    "chain_id": str(a["chain_id"]),
                    "chain_type": ctype,
                    "res_id": int(a["res_id"]),
                    "atom_name": str(a["atom_name"]),
                    "element": str(a["element"]).strip().upper(),
                    "coord": [
                        canonical_lossless_float(raw_coord[0], f"{cid}.atom[{a_idx}].x"),
                        canonical_lossless_float(raw_coord[1], f"{cid}.atom[{a_idx}].y"),
                        canonical_lossless_float(raw_coord[2], f"{cid}.atom[{a_idx}].z"),
                    ],
                }
            )

        perms_raw = cand.get("equiv_permutations")
        perms_norm = (
            sorted(
                [{str(k): str(v) for k, v in sorted(p.items())} for p in perms_raw],
                key=lambda d: sorted(d.items()),
            )
            if perms_raw is not None
            else None
        )

        entry: Dict[str, Any] = {
            "candidate_id": cid,
            "native_score": canonical_lossless_float(cand["native_score"], f"{cid}.native_score"),
            "physical_pass": bool(cand.get("physical_pass", True)),
            "equiv_permutations": perms_norm,
            "atoms": atoms_norm,
        }
        if "physical_metrics" in cand and cand["physical_metrics"] is not None:
            entry["physical_metrics"] = _canonicalize_metrics_recursive(
                cand["physical_metrics"], f"{cid}.physical_metrics"
            )
        canonical_list.append(entry)
    return canonical_list


def compute_blind_pool_sha256(pool_candidates: Sequence[Dict[str, Any]]) -> str:
    """Compute canonical lossless SHA-256 digest of a blind RAW candidate pool."""
    return sha256_canonical(canonicalize_blind_pool(pool_candidates))


def _check_no_leak_tokens(value: str, field_name: str) -> None:
    low = value.lower()
    for token in FORBIDDEN_LEAK_TOKENS:
        if token in low:
            raise ValueError(
                f"Hidden-class/oracle leakage token {token!r} forbidden in public field {field_name!r}: {value!r}"
            )


def _require_finite_float(
    val: Any, name: str, positive: bool = False, nonnegative: bool = False
) -> float:
    fval = canonical_lossless_float(val, name=name)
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
    """Validate public `working_obs` against the exact nested whitelist contract."""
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

    cov_opt = working_obs["cov_work_optional"]
    if cov_opt is not None:
        if not isinstance(cov_opt, list) or len(cov_opt) != n_q:
            raise ValueError("cov_work_optional must be None or a (n_q x n_q) nested list.")
        for r_idx, row in enumerate(cov_opt):
            if not isinstance(row, list) or len(row) != n_q:
                raise ValueError(f"cov_work_optional row {r_idx} has wrong length.")
            for c_idx, cell in enumerate(row):
                _require_finite_float(cell, f"cov_work_optional[{r_idx}][{c_idx}]")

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
            _require_finite_float(
                rec["value_or_none"], f"loc_work_obs[{idx}].value_or_none", nonnegative=True
            )
        else:
            if rec["value_or_none"] is not None:
                raise ValueError(
                    f"loc_work_obs[{idx}].value_or_none must be None when status={status!r}."
                )
        _require_finite_float(rec["noise_sd"], f"loc_work_obs[{idx}].noise_sd", positive=True)
        cg = rec["conflict_group_id"]
        if cg is not None:
            if not isinstance(cg, str) or not cg.strip():
                raise ValueError(
                    f"loc_work_obs[{idx}].conflict_group_id must be None or non-empty string."
                )
            _check_no_leak_tokens(cg, "conflict_group_id")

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
            qitem["expected_noise_sd"],
            f"query_menu_blind_keys[{idx}].expected_noise_sd",
            positive=True,
        )

    return working_obs


# ---------------------------------------------------------------------------
# Standardized Fixed-Length Query Response Framing & Authoritative Trusted Proxy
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
        val = round(
            _require_finite_float(reading_value_or_none, "reading_value_or_none", nonnegative=True),
            6,
        )
        if val == 0.0:
            val = 0.0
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
    """Trusted bounded query proxy for a single independent (target, strategy, K) session."""

    def __init__(
        self,
        session_id: str,
        anon_target_id: str,
        strategy_budget_key: str,
        potential_response_table: Dict[str, Dict[str, Any]],
        allowed_query_keys: Sequence[str],
        precommitted_keys: Optional[Sequence[str]] = None,
        fixed_bytes: int = 128,
        audit_sink: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if strategy_budget_key not in AUTHORITATIVE_STRATEGY_QUOTA:
            raise ValueError(
                f"Unauthorized strategy_budget_key for query proxy: {strategy_budget_key!r}"
            )
        quota_K = int(AUTHORITATIVE_STRATEGY_QUOTA[strategy_budget_key])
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

        precommit_tuple: Optional[Tuple[str, ...]] = None
        if strategy_budget_key in PRECOMMIT_REQUIRED_STRATEGIES:
            if precommitted_keys is None or not isinstance(precommitted_keys, (list, tuple)):
                if audit_sink is not None:
                    audit_sink.append(
                        {
                            "event": "SESSION_REJECTED_MISSING_PRECOMMIT",
                            "session_id": session_id,
                            "strategy_budget_key": strategy_budget_key,
                        }
                    )
                raise ValueError(
                    f"Strategy {strategy_budget_key!r} MUST pre-commit ordered query keys BEFORE proxy opens."
                )
            p_list = [str(k) for k in precommitted_keys]
            if len(p_list) > quota_K or len(set(p_list)) != len(p_list):
                if audit_sink is not None:
                    audit_sink.append(
                        {
                            "event": "SESSION_REJECTED_INVALID_PRECOMMIT",
                            "session_id": session_id,
                            "strategy_budget_key": strategy_budget_key,
                            "precommitted_keys": p_list,
                        }
                    )
                raise ValueError(
                    f"Invalid precommitted_keys for {strategy_budget_key!r} (quota={quota_K}): {p_list}"
                )
            for k in p_list:
                if k not in allowed_set:
                    if audit_sink is not None:
                        audit_sink.append(
                            {
                                "event": "SESSION_REJECTED_UNAUTHORIZED_PRECOMMIT_KEY",
                                "session_id": session_id,
                                "strategy_budget_key": strategy_budget_key,
                                "query_key": k,
                            }
                        )
                    raise ValueError(f"Unauthorized precommitted query_key {k!r}.")
            precommit_tuple = tuple(p_list)

        self._session_id: str = session_id
        self._anon_target_id: str = str(anon_target_id)
        self._strategy_budget_key: str = strategy_budget_key
        self._quota_K: int = quota_K
        self._fixed_bytes: int = fixed_bytes
        self._allowed_keys: frozenset = frozenset(allowed_set)
        self._private_table: Dict[str, Dict[str, Any]] = private_table
        self._precommitted_keys: Optional[Tuple[str, ...]] = precommit_tuple
        self._queried_keys: Set[str] = set()
        self._transcript: List[Dict[str, Any]] = []
        self._audit_sink: List[Dict[str, Any]] = audit_sink if audit_sink is not None else []

        self._audit_sink.append(
            {
                "event": "SESSION_OPENED",
                "session_id": session_id,
                "anon_target_id": self._anon_target_id,
                "strategy_budget_key": strategy_budget_key,
                "authoritative_quota_K": quota_K,
                "precommitted_keys": list(precommit_tuple) if precommit_tuple is not None else None,
            }
        )

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def anon_target_id(self) -> str:
        return self._anon_target_id

    @property
    def strategy_budget_key(self) -> str:
        return self._strategy_budget_key

    @property
    def quota_K(self) -> int:
        return self._quota_K

    @property
    def queries_used(self) -> int:
        return len(self._transcript)

    @property
    def queries_remaining(self) -> int:
        return self._quota_K - len(self._transcript)

    @property
    def precommitted_keys(self) -> Optional[Tuple[str, ...]]:
        return self._precommitted_keys

    def query(self, query_key: str) -> Dict[str, Any]:
        """Execute one bounded query and return a standardized 3-key payload."""
        step_idx = len(self._transcript)
        if step_idx >= self._quota_K:
            self._audit_sink.append(
                {
                    "event": "QUERY_REJECTED_QUOTA_EXCEEDED",
                    "session_id": self._session_id,
                    "step_index": step_idx,
                    "query_key": str(query_key),
                    "authoritative_quota_K": self._quota_K,
                }
            )
            raise ValueError(
                f"Session {self._session_id!r} exceeded authoritative query quota K={self._quota_K}."
            )
        if not isinstance(query_key, str) or query_key not in self._allowed_keys:
            self._audit_sink.append(
                {
                    "event": "QUERY_REJECTED_UNAUTHORIZED_KEY",
                    "session_id": self._session_id,
                    "step_index": step_idx,
                    "query_key": str(query_key),
                }
            )
            raise ValueError(f"Invalid or unauthorized query_key {query_key!r}.")
        if query_key in self._queried_keys:
            self._audit_sink.append(
                {
                    "event": "QUERY_REJECTED_DUPLICATE_KEY",
                    "session_id": self._session_id,
                    "step_index": step_idx,
                    "query_key": query_key,
                }
            )
            raise ValueError(
                f"Duplicate query_key {query_key!r} within session {self._session_id!r}."
            )
        if self._precommitted_keys is not None:
            if step_idx >= len(self._precommitted_keys) or query_key != self._precommitted_keys[step_idx]:
                self._audit_sink.append(
                    {
                        "event": "QUERY_REJECTED_PRECOMMIT_VIOLATION",
                        "session_id": self._session_id,
                        "step_index": step_idx,
                        "query_key": query_key,
                        "expected_precommitted_key": (
                            self._precommitted_keys[step_idx]
                            if step_idx < len(self._precommitted_keys)
                            else None
                        ),
                    }
                )
                raise ValueError(
                    f"Pre-commitment violation in {self._session_id!r} at step {step_idx}: "
                    f"got {query_key!r}, expected precommitted key."
                )

        raw_entry = self._private_table[query_key]
        frame = serialize_fixed_length_response(raw_entry, fixed_bytes=self._fixed_bytes)
        delivered = deserialize_fixed_length_response(frame, fixed_bytes=self._fixed_bytes)

        self._queried_keys.add(query_key)
        self._transcript.append(
            {
                "step_index": step_idx,
                "query_key": query_key,
                "response": copy.deepcopy(delivered),
                "frame_bytes": len(frame),
            }
        )
        self._audit_sink.append(
            {
                "event": f"QUERY_DELIVERED_{delivered['status']}",
                "session_id": self._session_id,
                "step_index": step_idx,
                "query_key": query_key,
                "response_status": delivered["status"],
                "frame_bytes": len(frame),
            }
        )
        return copy.deepcopy(delivered)

    def export_transcript(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._transcript)

    def export_metadata(self) -> Dict[str, Any]:
        return {
            "session_id": self._session_id,
            "anon_target_id": self._anon_target_id,
            "strategy_budget_key": self._strategy_budget_key,
            "authoritative_quota_K": self._quota_K,
            "precommitted_keys": (
                list(self._precommitted_keys) if self._precommitted_keys is not None else None
            ),
            "queries_delivered": len(self._transcript),
            "queried_keys": [step["query_key"] for step in self._transcript],
            "response_statuses": [step["response"]["status"] for step in self._transcript],
        }


def build_proxy_audit_log_payload(
    sessions_by_id: Dict[str, SealedQueryProxy],
    audit_events: Sequence[Dict[str, Any]],
    n_targets: int,
    fixed_bytes: int = 128,
    server_pid: Optional[int] = None,
) -> Dict[str, Any]:
    """Build canonical V3 trusted proxy audit log with deterministic digest."""
    session_transcripts = {
        sid: sess.export_transcript() for sid, sess in sorted(sessions_by_id.items())
    }
    session_metadata = {
        sid: sess.export_metadata() for sid, sess in sorted(sessions_by_id.items())
    }
    policy_violations = [
        copy.deepcopy(ev) for ev in audit_events if str(ev.get("event", "")) in POLICY_VIOLATION_EVENTS
    ]
    deterministic_audit_body: Dict[str, Any] = {
        "schema_version": PROXY_AUDIT_SCHEMA_VERSION,
        "fixed_bytes": int(fixed_bytes),
        "n_targets": int(n_targets),
        "n_sessions_issued": len(session_transcripts),
        "session_transcripts": session_transcripts,
        "session_metadata": session_metadata,
        "policy_violation_events": policy_violations,
    }
    det_sha = sha256_canonical(deterministic_audit_body)
    return {
        **deterministic_audit_body,
        "proxy_audit_deterministic_sha256": det_sha,
        "server_pid": int(server_pid if server_pid is not None else os.getpid()),
        "audit_events": copy.deepcopy(list(audit_events)),
    }


def compute_proxy_audit_deterministic_sha256(proxy_audit_log: Dict[str, Any]) -> str:
    """Recompute deterministic SHA-256 over canonical trusted proxy audit payload."""
    body = {
        "schema_version": str(proxy_audit_log.get("schema_version", "")),
        "fixed_bytes": int(proxy_audit_log.get("fixed_bytes", 0)),
        "n_targets": int(proxy_audit_log.get("n_targets", 0)),
        "n_sessions_issued": int(proxy_audit_log.get("n_sessions_issued", 0)),
        "session_transcripts": proxy_audit_log.get("session_transcripts", {}),
        "session_metadata": proxy_audit_log.get("session_metadata", {}),
        "policy_violation_events": proxy_audit_log.get("policy_violation_events", []),
    }
    return sha256_canonical(body)


class SealedQueryProxyFactory:
    """Issues strictly independent SealedQueryProxy sessions per (target, strategy) using authoritative quotas."""

    def __init__(
        self,
        anon_target_id: str,
        potential_response_table: Dict[str, Dict[str, Any]],
        allowed_query_keys: Sequence[str],
        fixed_bytes: int = 128,
        audit_sink: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._anon_target_id = str(anon_target_id)
        self._table = copy.deepcopy(potential_response_table)
        self._allowed_keys = list(allowed_query_keys)
        self._fixed_bytes = int(fixed_bytes)
        self._issued_sessions: Dict[str, SealedQueryProxy] = {}
        self._audit_sink: List[Dict[str, Any]] = audit_sink if audit_sink is not None else []

    def open_session(
        self,
        strategy_budget_key: str,
        precommitted_keys: Optional[Sequence[str]] = None,
        requested_quota_K: Optional[int] = None,
    ) -> SealedQueryProxy:
        """Open an isolated session. Ignores/logs any caller-requested quota override."""
        if strategy_budget_key not in AUTHORITATIVE_STRATEGY_QUOTA:
            self._audit_sink.append(
                {
                    "event": "SESSION_REJECTED_UNAUTHORIZED_STRATEGY",
                    "anon_target_id": self._anon_target_id,
                    "strategy_budget_key": str(strategy_budget_key),
                }
            )
            raise ValueError(
                f"Unauthorized strategy_budget_key for query proxy: {strategy_budget_key!r}"
            )
        auth_k = AUTHORITATIVE_STRATEGY_QUOTA[strategy_budget_key]
        if requested_quota_K is not None and int(requested_quota_K) != auth_k:
            self._audit_sink.append(
                {
                    "event": "CALLER_QUOTA_OVERRIDE_IGNORED",
                    "anon_target_id": self._anon_target_id,
                    "strategy_budget_key": strategy_budget_key,
                    "caller_requested_quota_K": int(requested_quota_K),
                    "authoritative_quota_K": auth_k,
                }
            )
        session_id = f"{self._anon_target_id}::{strategy_budget_key}::K={auth_k}"
        if session_id in self._issued_sessions:
            self._audit_sink.append(
                {
                    "event": "SESSION_REJECTED_DUPLICATE",
                    "session_id": session_id,
                }
            )
            raise ValueError(
                f"Independent proxy session violation: session {session_id!r} already issued."
            )
        proxy = SealedQueryProxy(
            session_id=session_id,
            anon_target_id=self._anon_target_id,
            strategy_budget_key=strategy_budget_key,
            potential_response_table=self._table,
            allowed_query_keys=self._allowed_keys,
            precommitted_keys=precommitted_keys,
            fixed_bytes=self._fixed_bytes,
            audit_sink=self._audit_sink,
        )
        self._issued_sessions[session_id] = proxy
        return proxy

    def export_sessions(self) -> Dict[str, SealedQueryProxy]:
        return dict(self._issued_sessions)

    def export_audit_log(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._audit_sink)


def build_proxy_audit_log_from_factories(
    factories_by_target: Dict[str, SealedQueryProxyFactory],
    fixed_bytes: int = 128,
) -> Dict[str, Any]:
    """Assemble a canonical `card9_proxy_audit_v3` audit log from per-target factories."""
    all_sessions: Dict[str, SealedQueryProxy] = {}
    all_events: List[Dict[str, Any]] = []
    for tid in sorted(factories_by_target.keys()):
        fac = factories_by_target[tid]
        all_sessions.update(fac.export_sessions())
        all_events.extend(fac.export_audit_log())
    return build_proxy_audit_log_payload(
        sessions_by_id=all_sessions,
        audit_events=all_events,
        n_targets=len(factories_by_target),
        fixed_bytes=fixed_bytes,
        server_pid=os.getpid(),
    )


# ---------------------------------------------------------------------------
# Real Separate-Process Trusted Query Proxy Server & Unprivileged Pipe Client
# ---------------------------------------------------------------------------
class PipeQueryProxyServer:
    """Trusted query proxy running in its own OS process, communicating via stdio pipes."""

    def __init__(
        self,
        tables_by_target: Dict[str, Dict[str, Any]],
        fixed_bytes: int = 128,
    ) -> None:
        self._fixed_bytes = int(fixed_bytes)
        self._audit_events: List[Dict[str, Any]] = []
        self._factories: Dict[str, SealedQueryProxyFactory] = {}
        self._sessions: Dict[str, SealedQueryProxy] = {}
        for tid, spec in sorted(tables_by_target.items()):
            self._factories[str(tid)] = SealedQueryProxyFactory(
                anon_target_id=str(tid),
                potential_response_table=spec["potential_response_table"],
                allowed_query_keys=spec["allowed_query_keys"],
                fixed_bytes=self._fixed_bytes,
                audit_sink=self._audit_events,
            )

    def handle_request(self, req: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """Process a single IPC request; returns (response_dict, should_stop)."""
        op = str(req.get("op", ""))
        if op == "SHUTDOWN":
            self._audit_events.append({"event": "SERVER_SHUTDOWN", "server_pid": os.getpid()})
            return {"ok": True, "op": "SHUTDOWN", "server_pid": os.getpid()}, True

        if op == "PING":
            return {"ok": True, "op": "PING", "server_pid": os.getpid()}, False

        if op == "OPEN_SESSION":
            tid = str(req.get("anon_target_id", ""))
            strategy = str(req.get("strategy_budget_key", ""))
            precommit = req.get("precommitted_keys")
            req_k = req.get("requested_quota_K")
            if tid not in self._factories:
                self._audit_events.append(
                    {
                        "event": "SESSION_REJECTED_UNKNOWN_TARGET",
                        "anon_target_id": tid,
                        "strategy_budget_key": strategy,
                    }
                )
                return {"ok": False, "error": f"Unknown anon_target_id: {tid!r}"}, False
            try:
                sess = self._factories[tid].open_session(
                    strategy_budget_key=strategy,
                    precommitted_keys=precommit,
                    requested_quota_K=req_k,
                )
                self._sessions[sess.session_id] = sess
                return {
                    "ok": True,
                    "session_id": sess.session_id,
                    "authoritative_quota_K": sess.quota_K,
                    "server_pid": os.getpid(),
                }, False
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}, False

        if op == "QUERY":
            sid = str(req.get("session_id", ""))
            qk = req.get("query_key")
            if sid not in self._sessions:
                self._audit_events.append(
                    {
                        "event": "QUERY_REJECTED_UNKNOWN_SESSION",
                        "session_id": sid,
                        "query_key": str(qk),
                    }
                )
                return {"ok": False, "error": f"Unknown session_id: {sid!r}"}, False
            sess = self._sessions[sid]
            try:
                delivered = sess.query(str(qk))
                frame = serialize_fixed_length_response(delivered, fixed_bytes=self._fixed_bytes)
                return {
                    "ok": True,
                    "session_id": sid,
                    "frame_utf8": frame.decode("utf-8"),
                    "frame_bytes": len(frame),
                }, False
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}, False

        if op == "EXPORT_TRANSCRIPT":
            sid = str(req.get("session_id", ""))
            if sid not in self._sessions:
                return {"ok": False, "error": f"Unknown session_id: {sid!r}"}, False
            return {
                "ok": True,
                "session_id": sid,
                "transcript": self._sessions[sid].export_transcript(),
            }, False

        self._audit_events.append({"event": "UNKNOWN_OP_REJECTED", "op": op})
        return {"ok": False, "error": f"Unknown op: {op!r}"}, False

    def serve_streams(self, in_stream: Any, out_stream: Any) -> Dict[str, Any]:
        """Serve newline-delimited canonical JSON IPC until SHUTDOWN or EOF."""
        self._audit_events.append({"event": "SERVER_STARTED", "server_pid": os.getpid()})
        while True:
            raw_line = in_stream.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    resp: Dict[str, Any] = {"ok": False, "error": "Request must be a JSON object."}
                    stop = False
                else:
                    resp, stop = self.handle_request(req)
            except Exception as exc:
                self._audit_events.append({"event": "PROTOCOL_PARSE_ERROR", "error": str(exc)})
                resp = {"ok": False, "error": f"Malformed IPC request: {exc}"}
                stop = False
            out_stream.write(canonical_json_bytes(resp).decode("utf-8") + "\n")
            out_stream.flush()
            if stop:
                break

        return build_proxy_audit_log_payload(
            sessions_by_id=self._sessions,
            audit_events=self._audit_events,
            n_targets=len(self._factories),
            fixed_bytes=self._fixed_bytes,
            server_pid=os.getpid(),
        )


class PipeQueryProxySession:
    """Unprivileged client-side session handle talking strictly to trusted proxy over pipes."""

    def __init__(
        self,
        client: "PipeQueryProxyClient",
        session_id: str,
        quota_K: int,
        fixed_bytes: int = 128,
    ) -> None:
        self._client = client
        self._session_id = session_id
        self._quota_K = int(quota_K)
        self._fixed_bytes = int(fixed_bytes)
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
        resp = self._client._rpc(
            {"op": "QUERY", "session_id": self._session_id, "query_key": str(query_key)}
        )
        if not resp.get("ok"):
            raise ValueError(f"Trusted proxy rejected query: {resp.get('error')}")
        frame_bytes = str(resp["frame_utf8"]).encode("utf-8")
        delivered = deserialize_fixed_length_response(frame_bytes, fixed_bytes=self._fixed_bytes)
        self._transcript.append(
            {
                "step_index": len(self._transcript),
                "query_key": str(query_key),
                "response": copy.deepcopy(delivered),
                "frame_bytes": len(frame_bytes),
            }
        )
        return copy.deepcopy(delivered)

    def export_transcript(self) -> List[Dict[str, Any]]:
        return copy.deepcopy(self._transcript)


class PipeQueryProxyTargetAdapter:
    """Per-target adapter exposing the same `open_session(...)` interface as SealedQueryProxyFactory."""

    def __init__(self, client: "PipeQueryProxyClient", anon_target_id: str) -> None:
        self._client = client
        self._anon_target_id = str(anon_target_id)

    def open_session(
        self,
        strategy_budget_key: str,
        precommitted_keys: Optional[Sequence[str]] = None,
        requested_quota_K: Optional[int] = None,
    ) -> PipeQueryProxySession:
        return self._client.open_session(
            anon_target_id=self._anon_target_id,
            strategy_budget_key=strategy_budget_key,
            precommitted_keys=precommitted_keys,
            requested_quota_K=requested_quota_K,
        )


class PipeQueryProxyClient:
    """Unprivileged IPC client communicating with a separate-process PipeQueryProxyServer."""

    def __init__(self, in_stream: Any, out_stream: Any, fixed_bytes: int = 128) -> None:
        self._in = in_stream
        self._out = out_stream
        self._fixed_bytes = int(fixed_bytes)
        self.server_pid: Optional[int] = None

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._out.write(canonical_json_bytes(payload).decode("utf-8") + "\n")
        self._out.flush()
        raw = self._in.readline()
        if not raw:
            raise RuntimeError("Trusted query proxy IPC pipe closed unexpectedly.")
        resp = json.loads(raw)
        if not isinstance(resp, dict):
            raise RuntimeError("Malformed non-object response from trusted query proxy.")
        if "server_pid" in resp:
            self.server_pid = int(resp["server_pid"])
        return resp

    def ping(self) -> int:
        resp = self._rpc({"op": "PING"})
        if not resp.get("ok"):
            raise RuntimeError(f"Proxy PING failed: {resp}")
        return int(resp["server_pid"])

    def open_session(
        self,
        anon_target_id: str,
        strategy_budget_key: str,
        precommitted_keys: Optional[Sequence[str]] = None,
        requested_quota_K: Optional[int] = None,
    ) -> PipeQueryProxySession:
        req: Dict[str, Any] = {
            "op": "OPEN_SESSION",
            "anon_target_id": str(anon_target_id),
            "strategy_budget_key": str(strategy_budget_key),
        }
        if precommitted_keys is not None:
            req["precommitted_keys"] = [str(k) for k in precommitted_keys]
        if requested_quota_K is not None:
            req["requested_quota_K"] = int(requested_quota_K)
        resp = self._rpc(req)
        if not resp.get("ok"):
            raise ValueError(f"Trusted proxy rejected OPEN_SESSION: {resp.get('error')}")
        return PipeQueryProxySession(
            client=self,
            session_id=str(resp["session_id"]),
            quota_K=int(resp["authoritative_quota_K"]),
            fixed_bytes=self._fixed_bytes,
        )

    def for_target(self, anon_target_id: str) -> PipeQueryProxyTargetAdapter:
        return PipeQueryProxyTargetAdapter(self, anon_target_id)

    def shutdown(self) -> Dict[str, Any]:
        return self._rpc({"op": "SHUTDOWN"})


# ---------------------------------------------------------------------------
# Trusted `oracle_gen` Bundle Generator (A1.4 + A1.V3-2 Post-Delivery Precision)
# ---------------------------------------------------------------------------
def _residue_centroids_from_atoms(atoms: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    import numpy as np

    grouped: Dict[str, List[Any]] = {}
    for a in atoms:
        rk = f"{a['chain_id']}:{int(a['res_id'])}"
        grouped.setdefault(rk, []).append(np.asarray(a["coord"], dtype=np.float64))
    return {rk: np.mean(pts, axis=0) for rk, pts in grouped.items()}


def _min_group_distance(
    centroids: Dict[str, Any],
    prot_res_group: Sequence[str],
    rna_res_group: Sequence[str],
) -> float:
    import numpy as np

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
    public_calib_cfg: Optional[Dict[str, Any]] = None,
    is_null_regime: bool = False,
    null_regime_type: Optional[str] = None,
    null_regime_classification: Optional[str] = None,
    expose_cov_work: bool = False,
    block_size: int = 128,
    blind_pool_sha256: Optional[str] = None,
    forced_I_work_obs: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trusted `oracle_gen`: generate paired (sealed_oracle_bundle, working_obs).

    A1.V3-2 Guarantee:
      Delivered public `(q_work_grid, I_work)` are finalized to exact public wire precision
      FIRST; `sigma_work` and `cov_work_optional` are estimated strictly from those
      finalized public arrays + pre-locked target-independent calibration.
    """
    import numpy as np

    from card9_saxs_physics_v3 import (
        DEFAULT_PUBLIC_SIGMA_CALIB,
        build_q_split,
        compute_truth_allatom_saxs_chunked,
        simulate_saxs_observation,
    )

    rng = deterministic_rng_from_parts(master_seed, family_id, scenario_id, rep_id)
    qs = q_split if q_split is not None else build_q_split()
    ncfg = dict(noise_cfg) if noise_cfg is not None else {}

    if null_regime_classification is None:
        null_cls = "PROVEN_UNINFORMATIVE_NULL" if is_null_regime else "NON_NULL"
    else:
        null_cls = str(null_regime_classification)
    if null_cls not in VALID_NULL_CLASSIFICATIONS:
        raise ValueError(f"Invalid null_regime_classification: {null_cls!r}")
    if null_cls == "PROVEN_UNINFORMATIVE_NULL":
        if str(null_regime_type) not in PROVEN_UNINFORMATIVE_NULL_TYPES:
            raise ValueError(
                f"PROVEN_UNINFORMATIVE_NULL requires null_regime_type in "
                f"{sorted(PROVEN_UNINFORMATIVE_NULL_TYPES)}; got {null_regime_type!r} "
                f"(never equating 'scrambled' by name with proven-uninformative!)."
            )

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
        public_calib_cfg=public_calib_cfg or DEFAULT_PUBLIC_SIGMA_CALIB,
        forced_I_work_obs=forced_I_work_obs,
    )

    centroids = _residue_centroids_from_atoms(true_atoms)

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

    # STRICTLY post-delivery finalized public wire arrays (A1.4 + A1.V3-2)
    working_obs: Dict[str, Any] = {
        "schema_version": WORKING_OBS_SCHEMA_VERSION,
        "anon_target_id": str(anon_target_id),
        "scenario_spec_id": str(scenario_spec_id),
        "q_work_grid": list(sim["q_work_wire"]),
        "I_work": list(sim["I_work_wire"]),
        "sigma_work": list(sim["sigma_work_wire"]),
        "cov_work_optional": (
            [list(row) for row in sim["cov_work_wire"]] if expose_cov_work else None
        ),
        "loc_work_obs": loc_work_obs,
        "query_menu_blind_keys": query_menu_blind_keys,
    }
    validate_working_obs_strict(working_obs)

    gt_copy = copy.deepcopy(ground_truth_eval)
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
        "private_oracle_noise": {
            "sigma_true_work": [round(float(x), 8) for x in sim["private_oracle_noise"]["sigma_true_work"]],
            "sigma_true_hold": [round(float(x), 8) for x in sim["private_oracle_noise"]["sigma_true_hold"]],
        },
        "hidden_params": {
            **sim["hidden_params"],
            "true_candidate_id": str(true_candidate_id),
            "true_coords_sha256": coords_hash,
            "is_null_regime": bool(is_null_regime),
            "null_regime_type": null_regime_type,
            "null_regime_classification": null_cls,
        },
        "potential_response_table": potential_response_table,
        "potential_response_table_sha256": sha256_canonical(potential_response_table),
        "ground_truth_eval": gt_copy,
        "ground_truth_eval_sha256": sha256_canonical(gt_copy),
        "working_obs_sha256": sha256_canonical(working_obs),
        "blind_pool_sha256": str(blind_pool_sha256) if blind_pool_sha256 is not None else None,
    }

    return sealed_oracle_bundle, working_obs


# ---------------------------------------------------------------------------
# Four-Role Workspace Boundary Manifest, Permission & Immutability Verifier
# ---------------------------------------------------------------------------
def build_directory_manifest(root_dir: Path, role: str) -> Dict[str, Any]:
    """Build SHA-256 file-visibility and POSIX mode manifest for a role workspace."""
    root = Path(root_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Workspace directory for role {role!r} does not exist: {root}")
    files: Dict[str, str] = {}
    modes: Dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
            modes[rel] = oct(stat.S_IMODE(path.stat().st_mode))
    euid = int(os.geteuid()) if hasattr(os, "geteuid") else -1
    return {
        "role": str(role),
        "root_dir": str(root),
        "root_mode": oct(stat.S_IMODE(root.stat().st_mode)),
        "visible_files": files,
        "file_modes": modes,
        "os_euid": euid,
        "running_as_uid0_dac_bypass_disclosed": bool(euid == 0),
        "four_way_kernel_uid_isolation_claimed": False,
    }


def verify_role_workspace_separation(
    oracle_dir: Path,
    pool_dir: Path,
    solver_dir: Path,
    eval_dir: Path,
    sealed_filename_markers: Iterable[str] = ("sealed_oracle", "q_hold", "potential_response"),
    require_oracle_dir_mode: Optional[int] = None,
    require_readonly_dirs: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Verify distinct role directories, permissions, and zero sealed leakage into unprivileged roles."""
    dirs = {
        "oracle_gen": Path(oracle_dir).resolve(),
        "pool_gen": Path(pool_dir).resolve(),
        "blind_solver": Path(solver_dir).resolve(),
        "locked_eval": Path(eval_dir).resolve(),
    }
    resolved_list = list(dirs.values())
    if len(set(resolved_list)) != 4:
        raise ValueError("All four role workspaces must be distinct directories.")

    for r1, p1 in dirs.items():
        for r2, p2 in dirs.items():
            if r1 == r2:
                continue
            try:
                p1.relative_to(p2)
                raise ValueError(
                    f"Role workspace {r1!r} ({p1}) must not be nested inside {r2!r} ({p2})."
                )
            except ValueError as exc:
                if "must not be nested" in str(exc):
                    raise

    manifests = {role: build_directory_manifest(path, role) for role, path in dirs.items()}

    if require_oracle_dir_mode is not None:
        actual_mode = stat.S_IMODE(dirs["oracle_gen"].stat().st_mode)
        if actual_mode != require_oracle_dir_mode:
            raise ValueError(
                f"oracle_dir mode {oct(actual_mode)} != required {oct(require_oracle_dir_mode)}."
            )

    if require_readonly_dirs is not None:
        for ro_dir in require_readonly_dirs:
            ro_root = Path(ro_dir).resolve()
            for p in sorted(ro_root.rglob("*")):
                if p.is_file():
                    m = stat.S_IMODE(p.stat().st_mode)
                    if m & 0o222:
                        raise ValueError(
                            f"Read-only manifest violation: file {p} has write bit set ({oct(m)})."
                        )

    markers = tuple(m.lower() for m in sealed_filename_markers)
    for unpriv_role in ("pool_gen", "blind_solver"):
        for rel_name in manifests[unpriv_role]["visible_files"]:
            low = rel_name.lower()
            for m in markers:
                if m in low:
                    raise ValueError(
                        f"Sealed artifact {rel_name!r} leaked into unprivileged workspace {unpriv_role!r}!"
                    )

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

    euid = int(os.geteuid()) if hasattr(os, "geteuid") else -1
    return {
        "status": "VERIFIED",
        "os_euid": euid,
        "running_as_uid0_dac_bypass_disclosed": bool(euid == 0),
        "four_way_kernel_uid_isolation_claimed": False,
        "manifests": manifests,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoints for Multi-Process Isolation (A1.6 + A1.V3-3)
# ---------------------------------------------------------------------------
def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Card #9 Stage A1 V3 Trusted Oracle & Proxy IPC CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("proxy-server", help="Run trusted query proxy over stdio pipes.")
    p_srv.add_argument("--sealed-tables", required=True, help="Path to sealed potential_response_tables JSON.")
    p_srv.add_argument("--audit-log", required=True, help="Output path for trusted proxy_audit_log JSON.")
    p_srv.add_argument("--fixed-bytes", type=int, default=128)

    p_ver = sub.add_parser("verify-workspaces", help="Verify 4-role workspace isolation.")
    p_ver.add_argument("--oracle-dir", required=True)
    p_ver.add_argument("--pool-dir", required=True)
    p_ver.add_argument("--solver-dir", required=True)
    p_ver.add_argument("--eval-dir", required=True)

    args = parser.parse_args(argv)

    if args.command == "proxy-server":
        tables_path = Path(args.sealed_tables)
        tables = json.loads(tables_path.read_text(encoding="utf-8"))
        server = PipeQueryProxyServer(tables_by_target=tables, fixed_bytes=int(args.fixed_bytes))
        audit = server.serve_streams(sys.stdin, sys.stdout)
        Path(args.audit_log).write_bytes(canonical_json_bytes(audit))
        return 0

    if args.command == "verify-workspaces":
        res = verify_role_workspace_separation(
            oracle_dir=Path(args.oracle_dir),
            pool_dir=Path(args.pool_dir),
            solver_dir=Path(args.solver_dir),
            eval_dir=Path(args.eval_dir),
        )
        print(json.dumps(res, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(_cli_main())
