#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC3 / v3`) Shared Real-Evidence Registry,
Permutation-Invariant Same-Evidence Adjudication Merger, Global-First Projected
Scenario Solver, Exact Cycle-Cover & Bipartite Matching `G_controlled`, &
Conflict-Graph-Aware Deterministic Routing Engine (`card8_gate0a_registry_v3.py`).

Closes 100% of Codex #1 (§391.3, §391.4, §391.5) and Codex #2 (§229 #1, #3, #4, #5):
  1. **Global-First Scenario Projection Across Strata (`#1 §391.3.2`, `#2 #1`)**:
     Never slices a stratum first and forces out-of-stratum constraint variables to `False`!
     Solves coupled super-components over global variables first and projects each feasible
     global assignment onto the stratum's active entries & induced edges (fixing `core.py`
     X-ray/NMR `[0, 1]` and `Codex #2 #1` XOR `{A, C}` projection `[1, 2]`!).
  2. **Unified Active-Induced Constraint Semantics & Replayable Witnesses (`#1 §391.3.3`, `#2 #1`)**:
     - An edge `(u, v)` is active-induced iff `(u, v) in active_unr_edges` AND `u in active_set`
       AND `v in active_set` (or confirmed edge between active endpoints);
     - Supports `shared_decision_group`, `xor_edge_group`, `at_least_one_edge_group`,
       `mutex_edge_group`, and full `implication` (`if_node/if_edge -> then_node/then_edge`),
       rejecting unknown fields or unsupported forms (`ERR_BAD_SCENARIO_CONSTRAINT`);
     - Emits full replayable witnesses (`active_nodes`, `active_unresolved_edges`, `family_partition`,
       `representative_ids`) AND explicit `u_prime_clique_cover_members` for outer bounds!
  3. **Confirmed-Edges-Only `G_verified` Decoupled from Reachable Bounds (`#1 §391.3.1`, `#2 #1`)**:
     `G_verified` is always reported directly as the confirmed-edges-only baseline (never crashing
     when joint constraints force `[G_min, G_max]` below `G_verified`, e.g. `u7` `3` vs `[2,2]` or
     `cert.py` `481` vs `[480,480]`!), and is ONLY treated as a reachable failure witness when
     `confirmed_baseline_scenario_feasible == True`!
  4. **Exact Global Derangement + Unambiguous Partial Metrics (`#1 §391.3.4`, `#2 #4`)**:
     - Keeps Hopcroft-Karp exact full-set derangement (`G_controlled = G` iff matching `== G`, else `0`);
     - Renames raw bipartite matching size to `max_bipartite_directed_matching_edges`;
     - Computes exact `max_closed_derangeable_subset_size` + `closed_derangeable_subset_cycles`
       (via exact zero-weight self-loop + unit-weight legal-edge maximum-weight perfect assignment
       for `G <= 64`, so `A->B, B->C` yields `max_bipartite_directed_matching_edges = 2` and
       `max_closed_derangeable_subset_size = 0`!);
     - Tracks `proven_uncontrollable_witness` SEPARATELY from `unknown_control_witness`, and labels
       control bounds conditionally (`CONDITIONAL_ON_VERIFIED_LEGAL_EDGE_GRAPH`) or `UNPROVEN_UNKNOWN_CONTROL_STATUS`.
  5. **Permutation-Invariant Same-Evidence Adjudication & Strict Provenance (`#1 §391.5`, `#2 #3`)**:
     - NO silent fallback from `record_id -> stable_record_key` or `evidence_origin -> source_db`;
     - Strict ISO timestamp validation (rejecting `"unknown"` or timestamps `> authorized_capture_date_iso`);
     - Negative adjudications (`confirmed_ineligible`) ALSO require full provenance before shrinking `G_max`;
     - Same-key audited records deduplicate ONLY on full eligibility-relevant semantic equality;
       any disagreement (including E2 compatibility True vs False) quarantines as `unresolved` with
       both records preserved (**100% invariant to input list permutation**!);
     - Explicit paired `(e2_paired_loc_record_key, scat_key)` compatibility with matching construct &
       state refs (cannot be overridden by single-sided flag!), splitting the `(E1_verified, E2_scat_verified)`
       cell cleanly into `E2_verified_joint_compatible`, `E2_double_verified_compat_unverified`, and
       `E2_double_verified_compat_incompatible`!
  6. **Clear Routing Priority & Structured Conditional-Independence Attestation (`#1 §391.4–5`, `#2 #5`)**:
     Enforces exact priority: (1) Frame incomplete, (2) `G_max == 0`, (3) `G_min < 6` (before expensive
     power eval; unproven if aux incomplete or outer bound!), (4) Conflict graph incomplete / aux
     incomplete / unproven bounds vs independent proven failure witness, (5) `ELIGIBLE` requiring
     all gates + structured `conditional_independence_attestation` with `evidence_ref` & `applicable_strata`.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict, deque
from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_power_v3 import evaluate_G_range_confirmatory_power

LOC_STATUSES: Tuple[str, ...] = (
    "E1_verified",
    "E1_unresolved",
    "E1_confirmed_ineligible",
    "E1_absent",
)
SCAT_STATUSES: Tuple[str, ...] = (
    "E2_scat_verified",
    "E2_scat_unresolved",
    "E2_scat_confirmed_ineligible",
    "E2_scat_absent",
)
MODALITY_PRECEDENCE: Dict[str, int] = {
    "verified": 0,
    "unresolved": 1,
    "confirmed_ineligible": 2,
    "absent": 3,
}
ALLOWED_CONTROL_STATES = frozenset({"VERIFIED_LEGAL", "VERIFIED_ILLEGAL", "UNKNOWN"})
ALLOWED_METHODS: Tuple[str, ...] = ("X-ray", "Cryo-EM", "NMR")
ALLOWED_GRAPH_RULES: Tuple[str, ...] = ("R1", "R2", "R3", "R4")

EXACT_COMP_STATE_CAP: int = 16384    # 2^14 exact joint states per super-component
EXACT_CTRL_GLOBAL_CAP: int = 16384   # 2^14 exact global control scenarios
EXACT_MIS_NODE_CAP: int = 24         # Exact branch-and-bound MIS cap on U'
EXACT_CLOSED_SUBSET_CAP: int = 64    # Exact max-weight cycle cover cap for diagnostic subset metric

ISO_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)?$", re.ASCII)


class Gate0ARegistryError(RuntimeError):
    """Hard governance error raised on Track 2B mixing, auto-pairing, or malformed inputs."""

    def __init__(self, code: str, detail: Optional[Dict[str, Any]] = None) -> None:
        self.code = code
        self.detail = detail or {}
        super().__init__(f"{code}: {json.dumps(self.detail, sort_keys=True)}")


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _strict_nonneg_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise Gate0ARegistryError("ERR_INVALID_NONNEG_INT", {"field": name, "value": val})
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Gate0ARegistryError("ERR_INVALID_BOOL", {"field": name, "value": val})
    return val


def _strict_optional_bool(val: Any, name: str) -> Optional[bool]:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise Gate0ARegistryError("ERR_INVALID_OPTIONAL_BOOL", {"field": name, "value": val})
    return val


def _nonempty_str(val: Any) -> Optional[str]:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _validate_iso_timestamp(val: Any, *, authorized_capture_date_iso: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate strict ISO-8601 date/UTC timestamp (`Codex #1 §391.5`):
      - Rejects `"unknown"`, non-strings, invalid calendar dates, AND timestamps strictly after
        `authorized_capture_date_iso`!
    """
    s = _nonempty_str(val)
    if s is None:
        return None, "MISSING_SOURCE_TIMESTAMP"
    m = ISO_TS_RE.fullmatch(s)
    if not m:
        return None, f"INVALID_SOURCE_TIMESTAMP_FORMAT:{s}"
    try:
        d_obs = date.fromisoformat(m.group(1))
    except ValueError:
        return None, f"INVALID_SOURCE_TIMESTAMP_CALENDAR:{s}"
    if authorized_capture_date_iso is not None:
        d_cap = date.fromisoformat(authorized_capture_date_iso)
        if d_obs > d_cap:
            return None, f"SOURCE_TIMESTAMP_AFTER_AUTHORIZED_CAPTURE:{s}>{authorized_capture_date_iso}"
    return s, None


def _normalize_control_state(val: Any) -> str:
    if val is None:
        return "UNKNOWN"
    if isinstance(val, bool) or not isinstance(val, str):
        raise Gate0ARegistryError("ERR_CONTROL_STATE_MUST_BE_TRISTATE_ENUM", {"value": val})
    s = val.strip().upper()
    if s not in ALLOWED_CONTROL_STATES:
        raise Gate0ARegistryError("ERR_UNKNOWN_CONTROL_STATE", {"value": val, "allowed": sorted(ALLOWED_CONTROL_STATES)})
    return s


def _normalize_cluster_id(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, str):
        raise Gate0ARegistryError("ERR_INVALID_CONTROL_CLUSTER_ID", {"value": val})
    s = val.strip()
    if not s or s.upper() in {"UNKNOWN", "NONE", "NULL", "NA", "N/A", "UNVERIFIED"}:
        return None
    return s


# ============================================================================
# Permutation-Invariant Same-Evidence Adjudication (`§5.1`, `#1 §391.5`, `#2 #3`)
# ============================================================================

def adjudicate_single_evidence_record(
    rec: Dict[str, Any],
    *,
    modality: str,
    authorized_capture_date_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly adjudicate one auxiliary-evidence record for `modality in ("localization", "scattering")`:
      - Permanent `Track 2B` bar & separate-single-chain auto-pair bar;
      - NO fallback from `record_id -> stable_record_key` or `evidence_origin -> source_db`;
      - Strict ISO timestamp validation (<= `authorized_capture_date_iso`);
      - BOTH positive (`verified`) AND negative (`confirmed_ineligible`) audited adjudications
        require complete verifiable provenance (`stable_record_key`, `record_id`, `source_db`,
        `source_timestamp`, `reviewer_id`, `evidence_rationale`) — preventing baseless negative
        records from shrinking `G_max`!
    """
    if modality not in ("localization", "scattering"):
        raise Gate0ARegistryError("ERR_UNKNOWN_MODALITY", {"modality": modality})

    source_kind = str(rec.get("evidence_origin", "")).strip().lower()
    if source_kind in ("track_2b", "reference_derived", "simulated", "synthetic_projection"):
        raise Gate0ARegistryError("ERR_TRACK_2B_FORBIDDEN_IN_GATE0A", {"record_id": rec.get("record_id"), "evidence_origin": rec.get("evidence_origin")})

    rec_id = _nonempty_str(rec.get("record_id")) or ""
    stable_key = _nonempty_str(rec.get("stable_record_key")) or ""  # NO fallback to record_id!
    source_db = _nonempty_str(rec.get("source_db")) or ""           # NO fallback to evidence_origin!
    adj_mode = str(rec.get("adjudication_mode", "automated_metadata_only")).strip()
    source_ts, ts_err = _validate_iso_timestamp(rec.get("source_timestamp"), authorized_capture_date_iso=authorized_capture_date_iso)

    is_single_chain = _strict_optional_bool(rec.get("is_separate_single_chain_marks_only"), "is_separate_single_chain_marks_only")
    claimed_pair = _strict_optional_bool(rec.get("claimed_pairwise_distance"), "claimed_pairwise_distance")
    if modality == "localization" and is_single_chain is True:
        if claimed_pair is True or rec.get("proposed_status") == "verified":
            raise Gate0ARegistryError("ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN", {"record_id": rec_id, "stable_record_key": stable_key})
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible",
            "reason": "SEPARATE_SINGLE_CHAIN_MARKS_NOT_PAIRWISE_CROSSLINK",
            "construct_identity_ref": None, "state_condition_ref": None, "correspondence_ref": None,
            "continuous_q_block_evidence_ref": None, "e2_paired_loc_record_key": None,
            "e2_same_object_state_compatible": False, "e2_compatibility_evidence_ref": None,
        }

    fwd_circ = _strict_optional_bool(rec.get("forward_circular"), "forward_circular")
    rev_circ = _strict_optional_bool(rec.get("reverse_circular"), "reverse_circular")
    same_construct = _strict_optional_bool(rec.get("same_construct_verified"), "same_construct_verified")
    same_state = _strict_optional_bool(rec.get("same_state_verified"), "same_state_verified")
    corresp_ok = _strict_optional_bool(rec.get("correspondence_verified"), "correspondence_verified")
    qblock_ok = _strict_optional_bool(rec.get("auditable_continuous_q_block"), "auditable_continuous_q_block") if modality == "scattering" else True
    e2_compat = _strict_optional_bool(rec.get("e2_same_object_state_compatible"), "e2_same_object_state_compatible") if modality == "scattering" else None
    e2_paired_loc = _nonempty_str(rec.get("e2_paired_loc_record_key")) if modality == "scattering" else None
    e2_compat_ref = _nonempty_str(rec.get("e2_compatibility_evidence_ref")) if modality == "scattering" else None

    construct_ref = _nonempty_str(rec.get("construct_identity_ref"))
    state_ref = _nonempty_str(rec.get("state_condition_ref"))
    corresp_ref = _nonempty_str(rec.get("correspondence_ref"))
    qblock_ref = _nonempty_str(rec.get("continuous_q_block_evidence_ref")) if modality == "scattering" else None
    reviewer_id = _nonempty_str(rec.get("reviewer_id"))
    rationale = _nonempty_str(rec.get("evidence_rationale"))

    # Common base provenance required for ANY audited ruling (positive OR negative!)
    base_prov_missing: List[str] = []
    if not stable_key:
        base_prov_missing.append("MISSING_STABLE_RECORD_KEY")
    if not rec_id:
        base_prov_missing.append("MISSING_RECORD_ID")
    if not source_db:
        base_prov_missing.append("MISSING_SOURCE_DB")
    if ts_err is not None:
        base_prov_missing.append(ts_err)
    if not reviewer_id:
        base_prov_missing.append("MISSING_REVIEWER_ID")
    if not rationale:
        base_prov_missing.append("MISSING_EVIDENCE_RATIONALE")

    neg_reasons: List[str] = []
    if fwd_circ is True:
        neg_reasons.append("FORWARD_CIRCULAR_USED_IN_STRUCTURE_SOLVE_OR_REFINE")
    if rev_circ is True:
        neg_reasons.append("REVERSE_CIRCULAR_CURATED_FROM_REFERENCE_STRUCTURE")
    if same_construct is False:
        neg_reasons.append("CONFIRMED_CONSTRUCT_OR_SEQUENCE_MISMATCH")
    if same_state is False:
        neg_reasons.append("CONFIRMED_STATE_OR_BUFFER_MISMATCH")
    if corresp_ok is False:
        neg_reasons.append("CONFIRMED_CORRESPONDENCE_FAILURE_OR_NAME_ONLY_MATCH")
    if modality == "scattering" and qblock_ok is False:
        neg_reasons.append("NO_AUDITABLE_CONTINUOUS_Q_BLOCK")

    if neg_reasons:
        # Negative ruling ONLY becomes confirmed_ineligible when audited with full base provenance!
        if adj_mode == "audited_adjudication_manifest" and len(base_prov_missing) == 0:
            return {
                "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
                "source_db": source_db, "source_timestamp": source_ts,
                "reviewer_id": reviewer_id, "evidence_rationale": rationale,
                "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible",
                "reason": ";".join(neg_reasons),
                "construct_identity_ref": construct_ref, "state_condition_ref": state_ref,
                "correspondence_ref": corresp_ref, "continuous_q_block_evidence_ref": qblock_ref,
                "e2_paired_loc_record_key": e2_paired_loc, "e2_same_object_state_compatible": False,
                "e2_compatibility_evidence_ref": e2_compat_ref,
            }
        # Unsubstantiated negative ruling CANNOT shrink G_max -> stays unresolved!
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "reviewer_id": reviewer_id, "evidence_rationale": rationale,
            "tier_status": "unresolved", "e3_tag": "E3_unverified",
            "reason": ";".join(["UNSUBSTANTIATED_NEGATIVE_RULING_CANNOT_SHRINK_G_MAX"] + neg_reasons + base_prov_missing),
            "construct_identity_ref": construct_ref, "state_condition_ref": state_ref,
            "correspondence_ref": corresp_ref, "continuous_q_block_evidence_ref": qblock_ref,
            "e2_paired_loc_record_key": e2_paired_loc, "e2_same_object_state_compatible": None,
            "e2_compatibility_evidence_ref": e2_compat_ref,
        }

    # Additional positive-verification provenance fields
    pos_prov_missing = list(base_prov_missing)
    if not construct_ref:
        pos_prov_missing.append("MISSING_CONSTRUCT_IDENTITY_REF")
    if not state_ref:
        pos_prov_missing.append("MISSING_STATE_CONDITION_REF")
    if not corresp_ref:
        pos_prov_missing.append("MISSING_CORRESPONDENCE_REF")
    if modality == "scattering" and not qblock_ref:
        pos_prov_missing.append("MISSING_CONTINUOUS_Q_BLOCK_EVIDENCE_REF")

    all_flags_verified = (
        fwd_circ is False
        and rev_circ is False
        and same_construct is True
        and same_state is True
        and corresp_ok is True
        and (qblock_ok is True)
    )
    if adj_mode == "audited_adjudication_manifest" and all_flags_verified and len(pos_prov_missing) == 0:
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "reviewer_id": reviewer_id, "evidence_rationale": rationale,
            "tier_status": "verified", "e3_tag": None,
            "reason": "VERIFIED_INDEPENDENT_SAME_CONSTRUCT_SAME_STATE",
            "construct_identity_ref": construct_ref, "state_condition_ref": state_ref,
            "correspondence_ref": corresp_ref, "continuous_q_block_evidence_ref": qblock_ref,
            "e2_paired_loc_record_key": e2_paired_loc,
            "e2_same_object_state_compatible": e2_compat,
            "e2_compatibility_evidence_ref": e2_compat_ref,
        }

    missing_reasons: List[str] = []
    if adj_mode == "automated_metadata_only":
        missing_reasons.append("AUTOMATED_METADATA_CANNOT_SELF_VERIFY_INDEPENDENCE")
    elif adj_mode != "audited_adjudication_manifest":
        missing_reasons.append(f"UNRECOGNIZED_ADJUDICATION_MODE:{adj_mode}")
    if fwd_circ is None:
        missing_reasons.append("FORWARD_CIRCULARITY_UNVERIFIED")
    if rev_circ is None:
        missing_reasons.append("REVERSE_CIRCULARITY_UNVERIFIED")
    if same_construct is None:
        missing_reasons.append("CONSTRUCT_IDENTITY_UNVERIFIED")
    if same_state is None:
        missing_reasons.append("STATE_CONDITION_UNVERIFIED")
    if corresp_ok is None:
        missing_reasons.append("ENTITY_RESIDUE_CORRESPONDENCE_UNVERIFIED")
    if modality == "scattering" and qblock_ok is None:
        missing_reasons.append("CONTINUOUS_Q_BLOCK_UNVERIFIED")
    if adj_mode == "audited_adjudication_manifest":
        missing_reasons.extend(pos_prov_missing)

    return {
        "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
        "source_db": source_db, "source_timestamp": source_ts,
        "reviewer_id": reviewer_id, "evidence_rationale": rationale,
        "tier_status": "unresolved", "e3_tag": "E3_unverified",
        "reason": ";".join(missing_reasons) if missing_reasons else "E3_UNVERIFIED",
        "construct_identity_ref": construct_ref, "state_condition_ref": state_ref,
        "correspondence_ref": corresp_ref, "continuous_q_block_evidence_ref": qblock_ref,
        "e2_paired_loc_record_key": e2_paired_loc,
        "e2_same_object_state_compatible": e2_compat,
        "e2_compatibility_evidence_ref": e2_compat_ref,
    }


def _semantic_adjudication_signature(item: Dict[str, Any]) -> Tuple[Any, ...]:
    """Full eligibility-relevant semantic tuple — invariant to record order (`Codex #1 §391.5`, `#2 #3`)!"""
    return (
        item["tier_status"],
        item["reason"],
        item.get("construct_identity_ref"),
        item.get("state_condition_ref"),
        item.get("correspondence_ref"),
        item.get("continuous_q_block_evidence_ref"),
        item.get("e2_paired_loc_record_key"),
        item.get("e2_same_object_state_compatible"),
        item.get("e2_compatibility_evidence_ref"),
    )


def _canonical_record_sort_key(item: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Order-invariant canonical tie-breaker across records (independent of input list order!)."""
    return (
        str(item.get("stable_record_key") or ""),
        str(item.get("record_id") or ""),
        str(item.get("source_db") or ""),
        sha256_canonical(item),
    )


def resolve_entry_modality_status(
    records: Sequence[Dict[str, Any]],
    *,
    modality: str,
    retrieval_complete: bool,
    incomplete_sources: Sequence[str] = (),
    authorized_capture_date_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """
    100% PERMUTATION-INVARIANT two-stage adjudication:
      - Stage 1 (Same-Evidence Key Merge): Group by `stable_record_key` (records lacking a key
        get a content-hashed keyless bucket so order never matters!).
        * Within a key, if `>= 1` audited records exist:
            - Compare FULL eligibility-relevant semantic signatures `_semantic_adjudication_signature`!
            - If `len(distinct_signatures) > 1` -> **`CONFLICT_QUARANTINED`** (`unresolved`, storing
              ALL conflicting records sorted canonically — NEVER choosing by input order or `record_id`!).
            - If all audited records have the EXACT same semantic signature -> deduplicate cleanly
              and supersede automated records on that key (preserving automated history).
        * If only automated records exist -> sort canonically by `(precedence, canonical_key)`.
      - Stage 2 (Cross-Evidence Precedence): `verified > unresolved > confirmed_ineligible > absent`,
        with incomplete-retrieval unresolved sentinel when `retrieval_complete == False`.
    """
    _strict_bool(retrieval_complete, "retrieval_complete")
    prefix = "E1_" if modality == "localization" else "E2_scat_"

    raw_adj = [adjudicate_single_evidence_record(r, modality=modality, authorized_capture_date_iso=authorized_capture_date_iso) for r in records]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in raw_adj:
        sk = item["stable_record_key"]
        if not sk:
            sk = f"__KEYLESS_{sha256_canonical(item)[:16]}__"
        grouped[sk].append(item)

    resolved_evidence_items: List[Dict[str, Any]] = []
    quarantined_conflicts: List[Dict[str, Any]] = []
    duplicate_audited_keys: List[str] = []

    for sk in sorted(grouped.keys()):
        bucket = sorted(grouped[sk], key=_canonical_record_sort_key)
        audited = [x for x in bucket if x["adjudication_mode"] == "audited_adjudication_manifest"]
        automated = [x for x in bucket if x["adjudication_mode"] != "audited_adjudication_manifest"]
        if audited:
            if len(audited) > 1:
                duplicate_audited_keys.append(sk)
            sigs = {_semantic_adjudication_signature(x) for x in audited}
            if len(sigs) > 1:
                q_rec = {
                    "stable_record_key": sk,
                    "record_id": audited[0]["record_id"],
                    "tier_status": "unresolved",
                    "e3_tag": "E3_unverified",
                    "reason": f"AUDITED_SEMANTIC_CONFLICT_ON_SAME_KEY:n_distinct={len(sigs)}",
                    "quarantined_conflict": True,
                    "audited_records": audited,
                    "automated_history": automated,
                    "e2_paired_loc_record_key": None,
                    "e2_same_object_state_compatible": None,
                }
                quarantined_conflicts.append(q_rec)
                resolved_evidence_items.append(q_rec)
            else:
                win_a = audited[0]
                resolved_evidence_items.append({
                    **win_a,
                    "stable_record_key": sk,
                    "quarantined_conflict": False,
                    "superseded_automated_count": len(automated),
                    "automated_history": automated,
                    "dedup_audited_count": len(audited),
                })
        else:
            win_u = sorted(automated, key=lambda x: (MODALITY_PRECEDENCE[x["tier_status"]], _canonical_record_sort_key(x)))[0]
            resolved_evidence_items.append({
                **win_u,
                "stable_record_key": sk,
                "quarantined_conflict": False,
                "superseded_automated_count": 0,
                "automated_history": automated,
            })

    if not retrieval_complete:
        resolved_evidence_items.append({
            "stable_record_key": f"__RETRIEVAL_INCOMPLETE_{modality.upper()}__",
            "record_id": f"RETRIEVAL_INCOMPLETE_{modality.upper()}",
            "adjudication_mode": "completeness_guard",
            "source_db": ",".join(sorted(set(str(s) for s in incomplete_sources))) or "UNSPECIFIED_SOURCE",
            "source_timestamp": None,
            "tier_status": "unresolved",
            "e3_tag": "E3_unverified",
            "reason": f"RETRIEVAL_INCOMPLETE:{','.join(sorted(set(str(s) for s in incomplete_sources))) or 'UNSPECIFIED'}",
            "quarantined_conflict": False,
            "e2_paired_loc_record_key": None,
            "e2_same_object_state_compatible": None,
        })

    if not resolved_evidence_items:
        return {
            "base_status": "absent",
            "full_status": prefix + "absent",
            "e3_tag": None,
            "retrieval_complete": retrieval_complete,
            "resolved_evidence_items": [],
            "unresolved_evidence_items": [],
            "quarantined_conflicts": [],
            "duplicate_audited_keys": [],
            "winning_record_id": None,
            "winning_stable_key": None,
            "winning_reason": "COMPLETE_ZERO_CANDIDATE_IN_QUERIED_DATABASES",
            "winning_item": None,
        }

    ordered = sorted(resolved_evidence_items, key=lambda x: (MODALITY_PRECEDENCE[x["tier_status"]], _canonical_record_sort_key(x)))
    win = ordered[0]
    unresolved_items = [x for x in ordered if x["tier_status"] == "unresolved"]
    return {
        "base_status": win["tier_status"],
        "full_status": prefix + win["tier_status"],
        "e3_tag": win["e3_tag"],
        "retrieval_complete": retrieval_complete,
        "resolved_evidence_items": ordered,
        "unresolved_evidence_items": unresolved_items,
        "quarantined_conflicts": quarantined_conflicts,
        "duplicate_audited_keys": sorted(set(duplicate_audited_keys)),
        "winning_record_id": win["record_id"],
        "winning_stable_key": win["stable_record_key"],
        "winning_reason": win["reason"],
        "winning_item": win,
    }


def build_cartesian_registry(
    entries: Sequence[Dict[str, Any]],
    *,
    authorized_capture_date_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Mutually exclusive `4 x 4` Cartesian registry with explicit paired `(loc_key, scat_key)`
    E2 cross-modality compatibility AND clean split of the `(E1_verified, E2_scat_verified)` cell
    into `VERIFIED_JOINT_COMPATIBLE`, `COMPAT_UNVERIFIED`, and `COMPAT_CONFIRMED_INCOMPATIBLE`!
    """
    seen_ids: Set[str] = set()
    matrix: Dict[str, Dict[str, int]] = {ls: {ss: 0 for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    matrix_ids: Dict[str, Dict[str, List[str]]] = {ls: {ss: [] for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    in_frame_records: List[Dict[str, Any]] = []
    out_of_frame_records: List[Dict[str, Any]] = []
    e2_double_ver_split = {
        "E2_verified_joint_compatible": [],
        "E2_double_verified_compat_unverified": [],
        "E2_double_verified_compat_incompatible": [],
    }

    for ent in sorted(entries, key=lambda x: str(x["entry_id"]).upper()):
        eid = str(ent["entry_id"]).upper()
        if eid in seen_ids:
            raise Gate0ARegistryError("ERR_DUPLICATE_ENTRY_ID", {"entry_id": eid})
        seen_ids.add(eid)

        if not _strict_bool(ent.get("in_frame"), "in_frame"):
            out_of_frame_records.append({
                "entry_id": eid,
                "method": ent.get("method"),
                "exclusion_kind": ent.get("exclusion_kind", "PROTOCOL_EXCLUSION"),
                "exclusion_reasons": list(ent.get("exclusion_reasons") or []),
            })
            continue

        loc_complete = _strict_bool(ent.get("loc_retrieval_complete"), "loc_retrieval_complete")
        scat_complete = _strict_bool(ent.get("scat_retrieval_complete"), "scat_retrieval_complete")
        loc_res = resolve_entry_modality_status(
            ent.get("localization_records") or [], modality="localization",
            retrieval_complete=loc_complete, incomplete_sources=ent.get("loc_incomplete_sources") or (),
            authorized_capture_date_iso=authorized_capture_date_iso,
        )
        scat_res = resolve_entry_modality_status(
            ent.get("scattering_records") or [], modality="scattering",
            retrieval_complete=scat_complete, incomplete_sources=ent.get("scat_incomplete_sources") or (),
            authorized_capture_date_iso=authorized_capture_date_iso,
        )

        ls = loc_res["full_status"]
        ss = scat_res["full_status"]
        matrix[ls][ss] += 1
        matrix_ids[ls][ss].append(eid)

        e1_elig = "VERIFIED" if loc_res["base_status"] == "verified" else ("UNRESOLVED" if loc_res["base_status"] == "unresolved" else "INELIGIBLE")

        # Strict paired `(loc_key, scat_key)` E2 cross-modality compatibility (`Codex #1 §391.5`, `Codex #2 #3`):
        #   - Requires an explicit verified pair `(vl, vs)` where:
        #       1. `vs["e2_paired_loc_record_key"] == vl["stable_record_key"]`;
        #       2. `vs["e2_same_object_state_compatible"] is True`;
        #       3. `vs["e2_compatibility_evidence_ref"]` is non-empty;
        #       4. `vl["construct_identity_ref"] == vs["construct_identity_ref"]` AND
        #          `vl["state_condition_ref"] == vs["state_condition_ref"]` (flag NEVER overrides mismatch!).
        #   - If ALL verified scattering records are explicitly incompatible (flag False OR construct/state mismatch)
        #     AND there are NO unresolved loc/scat items -> `E2 = INELIGIBLE` (`E2_COMPAT_CONFIRMED_INCOMPATIBLE`);
        #   - Otherwise if compatibility is unproven -> `E2 = UNRESOLVED` (`E2_COMPAT_UNVERIFIED`).
        e2_selected_pair: Optional[Dict[str, Any]] = None
        e2_compat_status = "NOT_APPLICABLE"

        if loc_res["base_status"] == "verified" and scat_res["base_status"] == "verified":
            ver_locs = {x["stable_record_key"]: x for x in loc_res["resolved_evidence_items"] if x["tier_status"] == "verified"}
            ver_scats = [x for x in scat_res["resolved_evidence_items"] if x["tier_status"] == "verified"]
            any_unverified_pair = False
            any_incompat_pair = False

            for vs in ver_scats:
                pkey = vs.get("e2_paired_loc_record_key")
                flag = vs.get("e2_same_object_state_compatible")
                cref = vs.get("e2_compatibility_evidence_ref")
                if pkey and pkey in ver_locs:
                    vl = ver_locs[pkey]
                    refs_match = (
                        vl.get("construct_identity_ref") == vs.get("construct_identity_ref")
                        and vl.get("state_condition_ref") == vs.get("state_condition_ref")
                    )
                    if flag is True and cref and refs_match:
                        e2_selected_pair = {
                            "loc_stable_record_key": vl["stable_record_key"],
                            "scat_stable_record_key": vs["stable_record_key"],
                            "construct_identity_ref": vl["construct_identity_ref"],
                            "state_condition_ref": vl["state_condition_ref"],
                            "continuous_q_block_evidence_ref": vs["continuous_q_block_evidence_ref"],
                            "e2_compatibility_evidence_ref": cref,
                        }
                        break
                    elif flag is False or (flag is True and not refs_match):
                        # Explicit mismatch or False flag -> incompatible (note flag=True with mismatched refs is contradictory -> unverified!)
                        if flag is False:
                            any_incompat_pair = True
                        else:
                            any_unverified_pair = True
                    else:
                        any_unverified_pair = True
                else:
                    if flag is False:
                        any_incompat_pair = True
                    else:
                        any_unverified_pair = True

            if e2_selected_pair is not None:
                e2_elig = "VERIFIED"
                e2_compat_status = "E2_COMPAT_VERIFIED_PAIR"
                e2_double_ver_split["E2_verified_joint_compatible"].append(eid)
            elif (not any_unverified_pair) and any_incompat_pair and len(loc_res["unresolved_evidence_items"]) == 0 and len(scat_res["unresolved_evidence_items"]) == 0:
                e2_elig = "INELIGIBLE"
                e2_compat_status = "E2_COMPAT_CONFIRMED_INCOMPATIBLE"
                e2_double_ver_split["E2_double_verified_compat_incompatible"].append(eid)
            else:
                e2_elig = "UNRESOLVED"
                e2_compat_status = "E2_COMPAT_UNVERIFIED"
                e2_double_ver_split["E2_double_verified_compat_unverified"].append(eid)
        elif loc_res["base_status"] in ("verified", "unresolved") and scat_res["base_status"] in ("verified", "unresolved"):
            e2_elig = "UNRESOLVED"
            e2_compat_status = "E2_PENDING_SINGLE_MODALITY_RESOLUTION"
        else:
            e2_elig = "INELIGIBLE"
            e2_compat_status = "E2_INELIGIBLE_BY_MODALITY"

        loc_ctrl_state = _normalize_control_state(ent.get("loc_control_state"))
        scat_ctrl_state = _normalize_control_state(ent.get("scat_control_state"))
        ctrl_cluster = _normalize_cluster_id(ent.get("control_cluster_id"))

        in_frame_records.append({
            "entry_id": eid,
            "method": str(ent.get("method", "UNKNOWN")),
            "release_date": ent.get("release_date"),
            "exact_ba1_tokens": ent.get("exact_ba1_tokens"),
            "graph_exposure_by_rule": dict(ent.get("graph_exposure_by_rule") or {}),
            "rna_rfam_audit": ent.get("rna_rfam_audit"),
            "control_cluster_id": ctrl_cluster,
            "loc_control_state": loc_ctrl_state,
            "scat_control_state": scat_ctrl_state,
            "representative_sort_key": str(ent.get("representative_sort_key") or eid),
            "localization_status": ls,
            "scattering_status": ss,
            "localization_e3_tag": loc_res["e3_tag"],
            "scattering_e3_tag": scat_res["e3_tag"],
            "e1_question_eligibility": e1_elig,
            "e2_question_eligibility": e2_elig,
            "e2_compat_status": e2_compat_status,
            "e2_selected_verified_pair": e2_selected_pair,
            "localization_adjudication": loc_res,
            "scattering_adjudication": scat_res,
        })

    total_cells = sum(matrix[ls][ss] for ls in LOC_STATUSES for ss in SCAT_STATUSES)
    if total_cells != len(in_frame_records):
        raise Gate0ARegistryError("ERR_CARTESIAN_SUM_MISMATCH", {"total_cells": total_cells, "n_in_frame": len(in_frame_records)})

    e1_verified_n = sum(1 for r in in_frame_records if r["e1_question_eligibility"] == "VERIFIED")
    e2_verified_n = sum(1 for r in in_frame_records if r["e2_question_eligibility"] == "VERIFIED")
    e1_only_verified_n = e1_verified_n - e2_verified_n

    return {
        "n_total_entries_input": len(entries),
        "n_in_frame_entries": len(in_frame_records),
        "n_out_of_frame_excluded": len(out_of_frame_records),
        "cartesian_4x4_counts": matrix,
        "cartesian_4x4_entry_ids": matrix_ids,
        "double_verified_cell_e2_split": {k: {"count": len(v), "entry_ids": sorted(v)} for k, v in e2_double_ver_split.items()},
        "nested_verified_summary": {
            "E1_verified_entries": e1_verified_n,
            "E2_verified_entries_subset_of_E1": e2_verified_n,
            "E1_only_verified_entries": e1_only_verified_n,
            "strict_nesting_verified": (e2_verified_n <= e1_verified_n),
            "double_verified_cell_total": matrix["E1_verified"]["E2_scat_verified"],
            "double_verified_compat_unverified": len(e2_double_ver_split["E2_double_verified_compat_unverified"]),
            "double_verified_compat_incompatible": len(e2_double_ver_split["E2_double_verified_compat_incompatible"]),
            "never_pool_note": "E2 is strictly a subset of E1; NEVER add |E1|+|E2| or cross-subtract across cohorts.",
        },
        "in_frame_records": in_frame_records,
        "out_of_frame_excluded": out_of_frame_records,
    }


# ============================================================================
# Feature-Preserving Induced Edges, Bipartite Matching, & Exact Cycle Cover
# ============================================================================

def _norm_edge(e: Sequence[Any]) -> Tuple[str, str]:
    if not isinstance(e, (list, tuple)) or len(e) != 2:
        raise Gate0ARegistryError("ERR_BAD_EDGE_TUPLE", {"edge": e})
    u, v = str(e[0]).strip().upper(), str(e[1]).strip().upper()
    if not u or not v or u == v:
        raise Gate0ARegistryError("ERR_INVALID_EDGE_ENDPOINTS", {"edge": e})
    return (min(u, v), max(u, v))


def _build_induced_edges_from_feature_groups(
    active_nodes: Sequence[str],
    confirmed_feature_groups: Sequence[Dict[str, Any]],
    confirmed_pairwise_edges: Sequence[Tuple[str, str]],
) -> Set[Tuple[str, str]]:
    aset = {str(x).strip().upper() for x in active_nodes}
    edges: Set[Tuple[str, str]] = set()
    for grp in confirmed_feature_groups:
        mems = sorted({str(m).strip().upper() for m in (grp.get("members") or []) if str(m).strip().upper() in aset})
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                edges.add((mems[i], mems[j]))
    for u_r, v_r in confirmed_pairwise_edges:
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in aset and v in aset:
            edges.add((min(u, v), max(u, v)))
    return edges


def _connected_components(active_nodes: Sequence[str], adj: Dict[str, Set[str]]) -> List[List[str]]:
    aset = set(active_nodes)
    visited: Set[str] = set()
    comps: List[List[str]] = []
    for u in sorted(aset):
        if u in visited:
            continue
        comp: List[str] = []
        dq: deque[str] = deque([u])
        visited.add(u)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb in aset and nb not in visited:
                    visited.add(nb)
                    dq.append(nb)
        comps.append(sorted(comp))
    return comps


def _exact_bipartite_max_matching(n: int, adj_out: Sequence[Sequence[int]]) -> Tuple[int, Dict[int, int]]:
    match_r: List[int] = [-1] * n
    match_l: List[int] = [-1] * n
    dist: List[int] = [0] * n

    def _bfs() -> bool:
        dq: deque[int] = deque()
        found = False
        for u in range(n):
            if match_l[u] == -1:
                dist[u] = 0
                dq.append(u)
            else:
                dist[u] = -1
        while dq:
            u = dq.popleft()
            for v in adj_out[u]:
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == -1:
                    dist[w] = dist[u] + 1
                    dq.append(w)
        return found

    def _dfs(u: int) -> bool:
        for v in adj_out[u]:
            w = match_r[v]
            if w == -1 or (dist[w] == dist[u] + 1 and _dfs(w)):
                match_l[u] = v
                match_r[v] = u
                return True
        dist[u] = -1
        return False

    matched = 0
    while _bfs():
        for u in range(n):
            if match_l[u] == -1 and _dfs(u):
                matched += 1
    assignment = {u: match_l[u] for u in range(n) if match_l[u] != -1}
    return matched, assignment


def _exact_max_closed_derangeable_subset(n: int, adj_out: Sequence[Sequence[int]]) -> Tuple[int, Dict[int, int]]:
    """
    EXACT maximum closed derangeable subset (`Codex #1 §391.3.4`, `Codex #2 §229 #4`):
      - Every vertex `i` has a self-loop `i -> i` of weight `0`, and every legal directed edge
        `i -> j` (`i != j`) has weight `1` (minimize cost `-weight` -> self-loop cost `0`,
        legal non-self-loop cost `-1`, illegal edge cost `+INF`)!
      - Solve exact integer Hungarian assignment on the `n x n` cost matrix -> every vertex is
        assigned a unique target, decomposing into vertex-disjoint cycles. Vertices NOT on
        self-loops form the **EXACT MAXIMUM CLOSED SUBSET** admitting an internal derangement!
      - Example: `A -> B, B -> C` has `max_bipartite_directed_matching_edges = 2` but
        **`max_closed_derangeable_subset_size = 0`**!
    """
    if n < 2:
        return 0, {}
    INF = 10 ** 9
    cost = [[INF] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        cost[i + 1][i + 1] = 0
        for j in adj_out[i]:
            if j != i:
                cost[i + 1][j + 1] = -1

    # Classic 1-indexed O(n^3) exact integer Hungarian algorithm (Jonker-Volgenant/Kuhn-Munkres)
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row_i0 = cost[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    perm: Dict[int, int] = {}
    for j in range(1, n + 1):
        i = p[j]
        if i != j:
            perm[i - 1] = j - 1
    return len(perm), perm


def evaluate_global_family_derangement(
    family_reps: Sequence[Dict[str, Any]],
    *,
    ctrl_state_key: str,
    allowed_control_pairs: Optional[Set[Tuple[str, str]]] = None,
    forbidden_control_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Exact full-set global derangement + unambiguous partial diagnostics:
      - `G_controlled = G` iff ALL `G` enrolled families admit a verified legal derangement (`G >= 2`);
      - `max_bipartite_directed_matching_edges`: exact raw bipartite matching size (NEVER called a closed subset!);
      - `max_closed_derangeable_subset_size` + `closed_derangeable_subset_witness`: exact maximum
        self-contained closed cycle-cover subset (computed for `G <= 64`, else `None` when not global).
    """
    G = len(family_reps)
    has_unknown = any((r[ctrl_state_key] == "UNKNOWN" or r["control_cluster_id"] is None) for r in family_reps)
    has_illegal = any((r[ctrl_state_key] == "VERIFIED_ILLEGAL") for r in family_reps)
    if G < 2:
        return {
            "G_enrolled": G, "G_controlled": 0, "global_derangement_feasible": False,
            "max_bipartite_directed_matching_edges": 0,
            "max_closed_derangeable_subset_size": 0,
            "closed_derangeable_subset_witness": {},
            "has_unknown_control_status": has_unknown,
            "has_verified_illegal_control": has_illegal,
            "derangement_witness": None,
        }

    adj_out: List[List[int]] = [[] for _ in range(G)]
    for i in range(G):
        ri = family_reps[i]
        if ri[ctrl_state_key] != "VERIFIED_LEGAL" or ri["control_cluster_id"] is None:
            continue
        for j in range(G):
            if i == j:
                continue
            rj = family_reps[j]
            if rj[ctrl_state_key] != "VERIFIED_LEGAL" or rj["control_cluster_id"] is None:
                continue
            if ri["control_cluster_id"] == rj["control_cluster_id"]:
                continue
            pair = (ri["entry_id"], rj["entry_id"])
            if allowed_control_pairs is not None and pair not in allowed_control_pairs:
                continue
            if forbidden_control_pairs is not None and pair in forbidden_control_pairs:
                continue
            adj_out[i].append(j)

    matched, assign = _exact_bipartite_max_matching(G, adj_out)
    if matched == G:
        witness = {family_reps[u]["entry_id"]: family_reps[v]["entry_id"] for u, v in sorted(assign.items())}
        return {
            "G_enrolled": G, "G_controlled": G, "global_derangement_feasible": True,
            "max_bipartite_directed_matching_edges": G,
            "max_closed_derangeable_subset_size": G,
            "closed_derangeable_subset_witness": witness,
            "has_unknown_control_status": False,
            "has_verified_illegal_control": False,
            "derangement_witness": witness,
        }

    if G <= EXACT_CLOSED_SUBSET_CAP:
        closed_sz, closed_perm = _exact_max_closed_derangeable_subset(G, adj_out)
        closed_wit: Optional[Dict[str, str]] = {family_reps[u]["entry_id"]: family_reps[v]["entry_id"] for u, v in sorted(closed_perm.items())}
    else:
        closed_sz = None
        closed_wit = None

    return {
        "G_enrolled": G, "G_controlled": 0, "global_derangement_feasible": False,
        "max_bipartite_directed_matching_edges": matched,
        "max_closed_derangeable_subset_size": closed_sz,
        "closed_derangeable_subset_witness": closed_wit,
        "has_unknown_control_status": has_unknown,
        "has_verified_illegal_control": has_illegal,
        "derangement_witness": None,
    }


# ============================================================================
# Strict Scenario Constraints, Exact MIS, & Verifiable Clique Cover
# ============================================================================

def _validate_and_normalize_constraints(constraints: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strict schema validation of all scenario constraints (`Codex #1 §391.3.3`, `#2 #1`)."""
    out: List[Dict[str, Any]] = []
    for idx_c, raw in enumerate(constraints):
        if not isinstance(raw, dict):
            raise Gate0ARegistryError("ERR_BAD_SCENARIO_CONSTRAINT", {"index": idx_c, "reason": "NOT_DICT"})
        kind = str(raw.get("kind", "")).strip()
        if kind == "shared_decision_group":
            allowed_k = {"kind", "nodes", "edges", "constraint_id"}
            extra = set(raw.keys()) - allowed_k
            if extra:
                raise Gate0ARegistryError("ERR_UNKNOWN_CONSTRAINT_FIELDS", {"kind": kind, "extra": sorted(extra)})
            nodes = sorted({str(x).strip().upper() for x in (raw.get("nodes") or []) if str(x).strip()})
            edges = sorted({_norm_edge(e) for e in (raw.get("edges") or [])})
            if len(nodes) + len(edges) < 2:
                raise Gate0ARegistryError("ERR_SHARED_DECISION_GROUP_TOO_SMALL", {"index": idx_c})
            out.append({"kind": kind, "nodes": nodes, "edges": edges})
        elif kind in ("xor_edge_group", "at_least_one_edge_group", "mutex_edge_group"):
            allowed_k = {"kind", "trigger_node", "edges", "constraint_id"}
            extra = set(raw.keys()) - allowed_k
            if extra:
                raise Gate0ARegistryError("ERR_UNKNOWN_CONSTRAINT_FIELDS", {"kind": kind, "extra": sorted(extra)})
            edges = sorted({_norm_edge(e) for e in (raw.get("edges") or [])})
            if not edges:
                raise Gate0ARegistryError("ERR_EDGE_GROUP_EMPTY", {"kind": kind, "index": idx_c})
            trig = str(raw["trigger_node"]).strip().upper() if raw.get("trigger_node") is not None else None
            out.append({"kind": kind, "trigger_node": trig, "edges": edges})
        elif kind == "implication":
            allowed_k = {"kind", "if_node", "if_edge", "then_node", "then_edge", "constraint_id"}
            extra = set(raw.keys()) - allowed_k
            if extra:
                raise Gate0ARegistryError("ERR_UNKNOWN_CONSTRAINT_FIELDS", {"kind": kind, "extra": sorted(extra)})
            has_if_n = raw.get("if_node") is not None
            has_if_e = raw.get("if_edge") is not None
            has_th_n = raw.get("then_node") is not None
            has_th_e = raw.get("then_edge") is not None
            if (int(has_if_n) + int(has_if_e) != 1) or (int(has_th_n) + int(has_th_e) != 1):
                raise Gate0ARegistryError("ERR_IMPLICATION_MUST_HAVE_EXACT_ONE_IF_AND_ONE_THEN", {"index": idx_c, "raw": raw})
            out.append({
                "kind": kind,
                "if_node": (str(raw["if_node"]).strip().upper() if has_if_n else None),
                "if_edge": (_norm_edge(raw["if_edge"]) if has_if_e else None),
                "then_node": (str(raw["then_node"]).strip().upper() if has_th_n else None),
                "then_edge": (_norm_edge(raw["then_edge"]) if has_th_e else None),
            })
        else:
            raise Gate0ARegistryError("ERR_UNKNOWN_SCENARIO_CONSTRAINT_KIND", {"kind": kind})
    return out


def _constraint_touched_nodes(c: Dict[str, Any]) -> Set[str]:
    touched: Set[str] = set()
    for u in (c.get("nodes") or ()):
        touched.add(u)
    for k in ("trigger_node", "if_node", "then_node"):
        if c.get(k) is not None:
            touched.add(c[k])
    for e in (c.get("edges") or ()):
        touched.add(e[0]); touched.add(e[1])
    for k in ("if_edge", "then_edge"):
        if c.get(k) is not None:
            touched.add(c[k][0]); touched.add(c[k][1])
    return touched


def _edge_is_active_induced(
    e: Tuple[str, str],
    active_set: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    conf_edges: Set[Tuple[str, str]],
) -> bool:
    """
    UNIFIED ACTIVE-INDUCED EDGE SEMANTICS (`Codex #1 §391.3.3`, `Codex #2 #1`):
    An edge `(u, v)` holds in a scenario iff BOTH endpoints `u, v` are in `active_set` AND
    `(u, v)` is either a confirmed edge OR turned ON in `active_unr_edges`!
    """
    return (e[0] in active_set) and (e[1] in active_set) and ((e in conf_edges) or (e in active_unr_edges))


def _check_scenario_constraints(
    active_set: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    conf_edges: Set[Tuple[str, str]],
    constraints: Sequence[Dict[str, Any]],
) -> bool:
    for c in constraints:
        kind = c["kind"]
        if kind == "shared_decision_group":
            vals: Set[bool] = set()
            for u in c["nodes"]:
                vals.add(u in active_set)
            for e in c["edges"]:
                vals.add(_edge_is_active_induced(e, active_set, active_unr_edges, conf_edges))
            if len(vals) > 1:
                return False
        elif kind == "xor_edge_group":
            trig = c["trigger_node"]
            if trig is None or trig in active_set:
                cnt = sum(1 for e in c["edges"] if _edge_is_active_induced(e, active_set, active_unr_edges, conf_edges))
                if cnt != 1:
                    return False
        elif kind == "at_least_one_edge_group":
            trig = c["trigger_node"]
            if trig is None or trig in active_set:
                if not any(_edge_is_active_induced(e, active_set, active_unr_edges, conf_edges) for e in c["edges"]):
                    return False
        elif kind == "mutex_edge_group":
            trig = c["trigger_node"]
            if trig is None or trig in active_set:
                cnt = sum(1 for e in c["edges"] if _edge_is_active_induced(e, active_set, active_unr_edges, conf_edges))
                if cnt > 1:
                    return False
        elif kind == "implication":
            cond = (c["if_node"] in active_set) if c["if_node"] is not None else _edge_is_active_induced(c["if_edge"], active_set, active_unr_edges, conf_edges)
            if cond:
                cons = (c["then_node"] in active_set) if c["then_node"] is not None else _edge_is_active_induced(c["then_edge"], active_set, active_unr_edges, conf_edges)
                if not cons:
                    return False
    return True


def _exact_mis_branch_and_bound(nodes: Sequence[str], adj: Dict[str, Set[str]]) -> Tuple[int, List[str]]:
    n_list = sorted(nodes)
    idx = {u: i for i, u in enumerate(n_list)}
    n = len(n_list)
    nb_mask = [0] * n
    for i, u in enumerate(n_list):
        m = 0
        for v in adj.get(u, ()):
            j = idx.get(v)
            if j is not None and j != i:
                m |= (1 << j)
        nb_mask[i] = m

    best_size = 0
    best_mask = 0

    def _rec(avail: int, cur_mask: int, cur_size: int) -> None:
        nonlocal best_size, best_mask
        if cur_size + avail.bit_count() <= best_size:
            return
        if avail == 0:
            if cur_size > best_size:
                best_size = cur_size
                best_mask = cur_mask
            return
        best_v = -1
        best_deg = -1
        tmp = avail
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            deg = (nb_mask[v] & avail).bit_count()
            if deg == 0:
                _rec(avail ^ lsb, cur_mask | lsb, cur_size + 1)
                return
            if deg > best_deg:
                best_deg = deg
                best_v = v
            tmp ^= lsb
        v_bit = 1 << best_v
        _rec(avail & ~(v_bit | nb_mask[best_v]), cur_mask | v_bit, cur_size + 1)
        _rec(avail ^ v_bit, cur_mask, cur_size)

    _rec((1 << n) - 1, 0, 0)
    return best_size, [n_list[i] for i in range(n) if (best_mask >> i) & 1]


def _verifiable_clique_cover_upper_bound(
    nodes: Sequence[str],
    adj: Dict[str, Set[str]],
    confirmed_feature_groups: Sequence[Dict[str, Any]],
) -> Tuple[int, List[List[str]]]:
    remaining = set(nodes)
    cliques: List[List[str]] = []
    cand_groups = sorted(
        (sorted(set(str(m).upper() for m in (g.get("members") or [])) & remaining) for g in confirmed_feature_groups),
        key=lambda xs: (-len(xs), xs),
    )
    for grp in cand_groups:
        sub = sorted(u for u in grp if u in remaining)
        if len(sub) >= 2:
            if all(sub[j] in adj.get(sub[i], ()) for i in range(len(sub)) for j in range(i + 1, len(sub))):
                cliques.append(sub)
                remaining -= set(sub)
    while remaining:
        u = min(remaining)
        clique = [u]
        remaining.remove(u)
        for v in sorted(remaining):
            if all(v in adj.get(w, ()) for w in clique):
                clique.append(v)
        for w in clique[1:]:
            remaining.remove(w)
        cliques.append(sorted(clique))
    return len(cliques), cliques


# ============================================================================
# Global-First Projected Four-Denominator Solver (`#1 §391.3`, `#2 #1, #4`)
# ============================================================================

def _select_family_rep(comp_nodes: Sequence[str], rec_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return min((rec_by_id[u] for u in comp_nodes), key=lambda r: (r["representative_sort_key"], r["entry_id"]))


def _pack_witness(
    active_projected: Sequence[str],
    active_edges_projected: Sequence[Tuple[str, str]],
    comps: Sequence[Sequence[str]],
    rec_by_id: Dict[str, Dict[str, Any]],
    global_active: Sequence[str],
    global_unr_edges: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    reps = [_select_family_rep(c, rec_by_id)["entry_id"] for c in comps]
    return {
        "G_realized": len(comps),
        "projected_active_nodes": sorted(active_projected),
        "projected_active_unresolved_edges": [list(e) for e in sorted(active_edges_projected)],
        "family_partition": [list(c) for c in comps],
        "representative_ids": reps,
        "global_active_nodes": sorted(global_active),
        "global_active_unresolved_edges": [list(e) for e in sorted(global_unr_edges)],
    }


def solve_four_denominators_for_question(
    global_in_frame_records: Sequence[Dict[str, Any]],
    *,
    question: str,
    stratum_entry_ids: Optional[Sequence[str]] = None,
    confirmed_feature_groups: Sequence[Dict[str, Any]] = (),
    confirmed_pairwise_edges: Sequence[Tuple[str, str]] = (),
    unresolved_pairwise_edges: Sequence[Tuple[str, str]] = (),
    scenario_constraints: Sequence[Dict[str, Any]] = (),
    allowed_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    forbidden_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    exact_comp_state_cap: int = EXACT_COMP_STATE_CAP,
    exact_ctrl_global_cap: int = EXACT_CTRL_GLOBAL_CAP,
) -> Dict[str, Any]:
    """
    GLOBAL-FIRST PROJECTED four-denominator solver (`Codex #1 §391.3`, `Codex #2 §229 #1, #4`):
      - `global_in_frame_records`: FULL in-frame cohort (so cross-stratum joint constraints like
        `shared_decision_group` or `xor_edge_group` are solved on the GLOBAL variable space FIRST!).
      - `stratum_entry_ids`: if `None`, counts over all global entries; if a subset `S` (e.g., X-ray
        or R2-unexposed), projects every globally feasible scenario onto `S` (existentially quantifying
        over out-of-stratum variables — NEVER forcing out-of-stratum variables to `False`!).
      - Retains `G_verified` as confirmed-edges-only baseline WITHOUT crashing when joint constraints
        force `[G_min, G_max]` away from `G_verified`, and explicitly tracks whether the baseline
        scenario is feasible (`confirmed_baseline_scenario_feasible`)!
    """
    if question not in ("E1", "E2"):
        raise Gate0ARegistryError("ERR_UNKNOWN_QUESTION", {"question": question})
    elig_key = "e1_question_eligibility" if question == "E1" else "e2_question_eligibility"
    ctrl_key = "loc_control_state" if question == "E1" else "scat_control_state"

    rec_by_id: Dict[str, Dict[str, Any]] = {r["entry_id"]: r for r in global_in_frame_records}
    all_cand_ids = sorted(eid for eid, r in rec_by_id.items() if r[elig_key] in ("VERIFIED", "UNRESOLVED"))
    all_cand_set = set(all_cand_ids)
    stratum_set = (set(all_cand_ids) if stratum_entry_ids is None else ({str(x).strip().upper() for x in stratum_entry_ids} & all_cand_set))

    strat_ver_ids = sorted(eid for eid in stratum_set if rec_by_id[eid][elig_key] == "VERIFIED")
    strat_unr_ids = sorted(eid for eid in stratum_set if rec_by_id[eid][elig_key] == "UNRESOLVED")
    global_ver_ids = sorted(eid for eid in all_cand_ids if rec_by_id[eid][elig_key] == "VERIFIED")
    global_unr_ids = sorted(eid for eid in all_cand_ids if rec_by_id[eid][elig_key] == "UNRESOLVED")

    allowed_cp = {(str(a).upper(), str(b).upper()) for a, b in allowed_control_pairs} if allowed_control_pairs is not None else None
    forbidden_cp = {(str(a).upper(), str(b).upper()) for a, b in forbidden_control_pairs} if forbidden_control_pairs is not None else None

    norm_constraints = _validate_and_normalize_constraints(scenario_constraints)

    # Confirmed & unresolved edges on GLOBAL candidate set
    conf_edges_global = _build_induced_edges_from_feature_groups(all_cand_ids, confirmed_feature_groups, confirmed_pairwise_edges)
    unres_edges_global: Set[Tuple[str, str]] = set()
    for u_r, v_r in unresolved_pairwise_edges:
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in all_cand_set and v in all_cand_set:
            e = (min(u, v), max(u, v))
            if e not in conf_edges_global:
                unres_edges_global.add(e)

    # Also ensure any edge referenced inside a constraint between candidate nodes is known!
    active_constraints: List[Dict[str, Any]] = []
    for c in norm_constraints:
        touched = _constraint_touched_nodes(c)
        if touched & all_cand_set:
            active_constraints.append(c)

    # Denominators 1 & 2 (Stratum confirmed-edges-only baseline)
    n_verified_entries = len(strat_ver_ids)
    ver_conf_edges = _build_induced_edges_from_feature_groups(strat_ver_ids, confirmed_feature_groups, confirmed_pairwise_edges)
    adj_ver_conf: Dict[str, Set[str]] = defaultdict(set)
    for u, v in ver_conf_edges:
        adj_ver_conf[u].add(v); adj_ver_conf[v].add(u)
    ver_comps = _connected_components(strat_ver_ids, adj_ver_conf)
    g_verified = len(ver_comps)
    ver_reps = [_select_family_rep(c, rec_by_id) for c in ver_comps]
    ver_ctrl_eval = evaluate_global_family_derangement(
        ver_reps, ctrl_state_key=ctrl_key, allowed_control_pairs=allowed_cp, forbidden_control_pairs=forbidden_cp,
    )
    g_ctrl_verified = ver_ctrl_eval["G_controlled"]

    # Check if the all-unresolved-OFF confirmed baseline is globally feasible!
    confirmed_baseline_feasible = _check_scenario_constraints(set(global_ver_ids), set(), conf_edges_global, active_constraints)

    # Build GLOBAL coupled super-components (confirmed U unresolved U constraint coupling)
    adj_conf_g: Dict[str, Set[str]] = defaultdict(set)
    adj_union_g: Dict[str, Set[str]] = defaultdict(set)
    for u, v in conf_edges_global:
        adj_conf_g[u].add(v); adj_conf_g[v].add(u)
        adj_union_g[u].add(v); adj_union_g[v].add(u)
    for u, v in unres_edges_global:
        adj_union_g[u].add(v); adj_union_g[v].add(u)

    adj_super: Dict[str, Set[str]] = {u: set(adj_union_g.get(u, ())) for u in all_cand_ids}
    for c in active_constraints:
        touched_in = sorted(_constraint_touched_nodes(c) & all_cand_set)
        for i in range(len(touched_in) - 1):
            adj_super[touched_in[i]].add(touched_in[i + 1])
            adj_super[touched_in[i + 1]].add(touched_in[i])

    super_comps = _connected_components(all_cand_ids, adj_super)

    g_min_total = 0
    g_max_total = 0
    exact_enrolled_bounds = True
    comp_audits: List[Dict[str, Any]] = []
    min_wit_nodes_s: List[str] = []
    min_wit_edges_s: List[Tuple[str, str]] = []
    min_wit_nodes_g: List[str] = []
    min_wit_edges_g: List[Tuple[str, str]] = []
    max_wit_nodes_s: List[str] = []
    max_wit_edges_s: List[Tuple[str, str]] = []
    max_wit_nodes_g: List[str] = []
    max_wit_edges_g: List[Tuple[str, str]] = []
    # Keep track of exact reachable G counts per super-component (for witnessability!)
    comp_reachable_G_sets: List[Optional[Set[int]]] = []

    for comp_nodes in super_comps:
        cset = set(comp_nodes)
        s_in_comp = sorted(cset & stratum_set)
        c_constraints = [c for c in active_constraints if (_constraint_touched_nodes(c) & cset)]
        c_ver = [u for u in comp_nodes if rec_by_id[u][elig_key] == "VERIFIED"]
        c_unr = [u for u in comp_nodes if rec_by_id[u][elig_key] == "UNRESOLVED"]
        c_conf_e = {e for e in conf_edges_global if e[0] in cset and e[1] in cset}
        c_unr_e = sorted(e for e in unres_edges_global if e[0] in cset and e[1] in cset)

        # If this super-component contains ZERO nodes in the target stratum, check feasibility if constrained, else contributes 0!
        if not s_in_comp:
            if c_constraints and (1 << (len(c_unr) + len(c_unr_e))) <= exact_comp_state_cap:
                any_feas = False
                for mask_e in range(1 << len(c_unr_e)):
                    act_ue = {c_unr_e[bi] for bi in range(len(c_unr_e)) if (mask_e >> bi) & 1}
                    for mask_n in range(1 << len(c_unr)):
                        aset_cur = set(c_ver) | {c_unr[bj] for bj in range(len(c_unr)) if (mask_n >> bj) & 1}
                        if _check_scenario_constraints(aset_cur, act_ue, c_conf_e, c_constraints):
                            any_feas = True
                            break
                    if any_feas:
                        break
                if not any_feas:
                    raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {"question": question, "component": comp_nodes})
            continue

        n_bits = len(c_unr) + len(c_unr_e)
        if (1 << n_bits) <= exact_comp_state_cap:
            c_min: Optional[int] = None
            c_max: Optional[int] = None
            reach_set: Set[int] = set()
            best_min_state: Optional[Tuple[List[str], List[Tuple[str, str]], List[str], List[Tuple[str, str]]]] = None
            best_max_state: Optional[Tuple[List[str], List[Tuple[str, str]], List[str], List[Tuple[str, str]]]] = None
            n_feasible = 0

            for mask_e in range(1 << len(c_unr_e)):
                act_ue = {c_unr_e[bi] for bi in range(len(c_unr_e)) if (mask_e >> bi) & 1}
                for mask_n in range(1 << len(c_unr)):
                    active_g = list(c_ver) + [c_unr[bj] for bj in range(len(c_unr)) if (mask_n >> bj) & 1]
                    aset_g = set(active_g)
                    if c_constraints and not _check_scenario_constraints(aset_g, act_ue, c_conf_e, c_constraints):
                        continue
                    n_feasible += 1
                    # Project feasible global assignment onto the target stratum `stratum_set`!
                    active_s = [u for u in active_g if u in stratum_set]
                    aset_s = set(active_s)
                    # Induced edges strictly within `active_s` (confirmed feature cliques already in `c_conf_e`!)
                    adj_s: Dict[str, Set[str]] = defaultdict(set)
                    for u, v in c_conf_e:
                        if u in aset_s and v in aset_s:
                            adj_s[u].add(v); adj_s[v].add(u)
                    act_ue_s: List[Tuple[str, str]] = []
                    for u, v in act_ue:
                        if u in aset_s and v in aset_s:
                            adj_s[u].add(v); adj_s[v].add(u)
                            act_ue_s.append((u, v))
                    g_cnt = len(_connected_components(active_s, adj_s))
                    reach_set.add(g_cnt)
                    if c_min is None or g_cnt < c_min:
                        c_min = g_cnt
                        best_min_state = (sorted(active_s), sorted(act_ue_s), sorted(active_g), sorted(act_ue))
                    if c_max is None or g_cnt > c_max:
                        c_max = g_cnt
                        best_max_state = (sorted(active_s), sorted(act_ue_s), sorted(active_g), sorted(act_ue))

            if n_feasible == 0:
                raise Gate0ARegistryError("ERR_INFEASIBLE_SCENARIO_CONSTRAINTS", {"question": question, "component": comp_nodes})
            assert c_min is not None and c_max is not None and best_min_state is not None and best_max_state is not None
            g_min_total += c_min
            g_max_total += c_max
            min_wit_nodes_s.extend(best_min_state[0]); min_wit_edges_s.extend(best_min_state[1])
            min_wit_nodes_g.extend(best_min_state[2]); min_wit_edges_g.extend(best_min_state[3])
            max_wit_nodes_s.extend(best_max_state[0]); max_wit_edges_s.extend(best_max_state[1])
            max_wit_nodes_g.extend(best_max_state[2]); max_wit_edges_g.extend(best_max_state[3])
            comp_reachable_G_sets.append(reach_set)
            comp_audits.append({
                "stratum_nodes": s_in_comp, "global_component_nodes": comp_nodes,
                "n_constraints": len(c_constraints), "n_feasible_scenarios": n_feasible,
                "method": "EXACT_GLOBAL_JOINT_PROJECTION", "exact": True,
                "g_min": c_min, "g_max": c_max, "reachable_G_values": sorted(reach_set),
                "min_witness_projected_nodes": best_min_state[0],
                "min_witness_projected_edges": [list(e) for e in best_min_state[1]],
                "max_witness_projected_nodes": best_max_state[0],
                "max_witness_projected_edges": [list(e) for e in best_max_state[1]],
            })
        else:
            # Oversized super-component: project onto stratum nodes `s_in_comp`
            s_ver = [u for u in s_in_comp if rec_by_id[u][elig_key] == "VERIFIED"]
            s_unr = [u for u in s_in_comp if rec_by_id[u][elig_key] == "UNRESOLVED"]
            s_set_c = set(s_in_comp)
            s_conf_adj: Dict[str, Set[str]] = defaultdict(set)
            s_union_adj: Dict[str, Set[str]] = defaultdict(set)
            for u, v in c_conf_e:
                if u in s_set_c and v in s_set_c:
                    s_conf_adj[u].add(v); s_conf_adj[v].add(u)
                    s_union_adj[u].add(v); s_union_adj[v].add(u)
            for u, v in c_unr_e:
                if u in s_set_c and v in s_set_c:
                    s_union_adj[u].add(v); s_union_adj[v].add(u)

            sub_union = _connected_components(s_in_comp, s_union_adj)
            c_min_lb = sum(1 for sc in sub_union if any(rec_by_id[u][elig_key] == "VERIFIED" for u in sc))
            s_ver_set = set(s_ver)
            k_ver_s = len(_connected_components(s_ver, s_conf_adj))
            u_prime = [u for u in s_unr if not (s_conf_adj.get(u, set()) & s_ver_set)]

            if not c_constraints and len(u_prime) <= EXACT_MIS_NODE_CAP:
                alpha_up, mis_chosen = _exact_mis_branch_and_bound(u_prime, s_conf_adj)
                c_max_exact = k_ver_s + alpha_up
                min_nodes = sorted(u for sc in sub_union if any(rec_by_id[x][elig_key] == "VERIFIED" for x in sc) for u in sc)
                min_edges = sorted(e for e in c_unr_e if e[0] in set(min_nodes) and e[1] in set(min_nodes))
                max_nodes = sorted(s_ver + mis_chosen)
                g_min_total += c_min_lb
                g_max_total += c_max_exact
                min_wit_nodes_s.extend(min_nodes); min_wit_edges_s.extend(min_edges)
                min_wit_nodes_g.extend(min_nodes); min_wit_edges_g.extend(min_edges)
                max_wit_nodes_s.extend(max_nodes); max_wit_nodes_g.extend(max_nodes)
                comp_reachable_G_sets.append({c_min_lb, c_max_exact})
                comp_audits.append({
                    "stratum_nodes": s_in_comp, "n_u_prime": len(u_prime),
                    "method": "EXACT_STRUCTURAL_THEOREM_U_PRIME_MIS", "exact": True,
                    "g_min": c_min_lb, "g_max": c_max_exact,
                    "min_witness_projected_nodes": min_nodes,
                    "min_witness_projected_edges": [list(e) for e in min_edges],
                    "max_witness_projected_nodes": max_nodes,
                    "max_witness_projected_edges": [],
                })
            else:
                exact_enrolled_bounds = False
                k_cliques, clique_cert = _verifiable_clique_cover_upper_bound(u_prime, s_conf_adj, confirmed_feature_groups)
                c_max_ub = k_ver_s + k_cliques
                g_min_total += c_min_lb
                g_max_total += c_max_ub
                comp_reachable_G_sets.append(None)
                comp_audits.append({
                    "stratum_nodes": s_in_comp, "n_u_prime": len(u_prime),
                    "n_constraints_relaxed": len(c_constraints),
                    "method": "CONSERVATIVE_OUTER_BOUND_CLIQUE_COVER", "exact": False,
                    "g_min": c_min_lb, "g_max": c_max_ub,
                    "n_u_prime_cliques": k_cliques,
                    "u_prime_clique_cover_members": clique_cert,
                })

    # Reconstruct full replayable min & max witnesses when exact!
    def _build_full_wit(act_s: List[str], ue_s: List[Tuple[str, str]], act_g: List[str], ue_g: List[Tuple[str, str]]) -> Dict[str, Any]:
        as_set = set(act_s)
        adj_w: Dict[str, Set[str]] = defaultdict(set)
        for u, v in conf_edges_global:
            if u in as_set and v in as_set:
                adj_w[u].add(v); adj_w[v].add(u)
        for u, v in ue_s:
            if u in as_set and v in as_set:
                adj_w[u].add(v); adj_w[v].add(u)
        comps_w = _connected_components(act_s, adj_w)
        return _pack_witness(act_s, ue_s, comps_w, rec_by_id, act_g, ue_g)

    min_witness_obj = _build_full_wit(min_wit_nodes_s, min_wit_edges_s, min_wit_nodes_g, min_wit_edges_g) if exact_enrolled_bounds else None
    max_witness_obj = _build_full_wit(max_wit_nodes_s, max_wit_edges_s, max_wit_nodes_g, max_wit_edges_g) if exact_enrolled_bounds else None

    # Exact Minkowski sum of proven reachable G values when all components exact & small
    proven_reachable_Gs: Set[int] = set()
    if exact_enrolled_bounds:
        acc_g: Set[int] = {0}
        for rs in comp_reachable_G_sets:
            assert rs is not None
            acc_g = {a + b for a in acc_g for b in rs}
        proven_reachable_Gs = acc_g

    # Denominator 4: Separate global `G_controlled` over globally feasible scenarios projected onto stratum!
    # Only global variables touching components that intersect `stratum_set` matter for stratum control!
    rel_nodes: Set[str] = set()
    for comp_nodes in super_comps:
        if set(comp_nodes) & stratum_set:
            rel_nodes |= set(comp_nodes)
    rel_ver = sorted(u for u in rel_nodes if rec_by_id[u][elig_key] == "VERIFIED")
    rel_unr = sorted(u for u in rel_nodes if rec_by_id[u][elig_key] == "UNRESOLVED")
    rel_conf_e = {e for e in conf_edges_global if e[0] in rel_nodes and e[1] in rel_nodes}
    rel_unr_e = sorted(e for e in unres_edges_global if e[0] in rel_nodes and e[1] in rel_nodes)
    rel_constraints = [c for c in active_constraints if (_constraint_touched_nodes(c) & rel_nodes)]

    total_ctrl_bits = len(rel_unr) + len(rel_unr_e)
    proven_uncontrollable_witness: Optional[Dict[str, Any]] = None
    unknown_control_witness: Optional[Dict[str, Any]] = None
    any_scenario_has_unknown_ctrl = bool(ver_ctrl_eval["has_unknown_control_status"])
    any_scenario_has_illegal_ctrl = bool(ver_ctrl_eval["has_verified_illegal_control"])

    if (1 << total_ctrl_bits) <= exact_ctrl_global_cap:
        exact_ctrl_enum = True
        g_ctrl_min: Optional[int] = None
        g_ctrl_max: Optional[int] = None
        all_scenarios_globally_controllable = True
        n_global_feasible = 0
        for mask_e in range(1 << len(rel_unr_e)):
            act_ue = {rel_unr_e[bi] for bi in range(len(rel_unr_e)) if (mask_e >> bi) & 1}
            for mask_n in range(1 << len(rel_unr)):
                active_g = list(rel_ver) + [rel_unr[bj] for bj in range(len(rel_unr)) if (mask_n >> bj) & 1]
                aset_g = set(active_g)
                if rel_constraints and not _check_scenario_constraints(aset_g, act_ue, rel_conf_e, rel_constraints):
                    continue
                n_global_feasible += 1
                active_s = [u for u in active_g if u in stratum_set]
                aset_s = set(active_s)
                adj_s: Dict[str, Set[str]] = defaultdict(set)
                for u, v in rel_conf_e:
                    if u in aset_s and v in aset_s:
                        adj_s[u].add(v); adj_s[v].add(u)
                for u, v in act_ue:
                    if u in aset_s and v in aset_s:
                        adj_s[u].add(v); adj_s[v].add(u)
                comps = _connected_components(active_s, adj_s)
                g_e = len(comps)
                reps = [_select_family_rep(c, rec_by_id) for c in comps]
                ce = evaluate_global_family_derangement(
                    reps, ctrl_state_key=ctrl_key, allowed_control_pairs=allowed_cp, forbidden_control_pairs=forbidden_cp,
                )
                gc = ce["G_controlled"]
                if ce["has_unknown_control_status"]:
                    any_scenario_has_unknown_ctrl = True
                if ce["has_verified_illegal_control"]:
                    any_scenario_has_illegal_ctrl = True
                if g_e > 0 and not ce["global_derangement_feasible"]:
                    all_scenarios_globally_controllable = False
                    wit_payload = {
                        "G_enrolled": g_e, "G_controlled": gc,
                        "max_bipartite_directed_matching_edges": ce["max_bipartite_directed_matching_edges"],
                        "max_closed_derangeable_subset_size": ce["max_closed_derangeable_subset_size"],
                        "has_unknown_control_status": ce["has_unknown_control_status"],
                        "has_verified_illegal_control": ce["has_verified_illegal_control"],
                        "rep_ids": [r["entry_id"] for r in reps],
                    }
                    if ce["has_unknown_control_status"]:
                        if unknown_control_witness is None:
                            unknown_control_witness = wit_payload
                    else:
                        if proven_uncontrollable_witness is None:
                            proven_uncontrollable_witness = wit_payload
                if g_ctrl_min is None or gc < g_ctrl_min:
                    g_ctrl_min = gc
                if g_ctrl_max is None or gc > g_ctrl_max:
                    g_ctrl_max = gc
        if n_global_feasible == 0:
            raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIOS", {"question": question})
        assert g_ctrl_min is not None and g_ctrl_max is not None
        ctrl_bounds_kind = (
            "UNPROVEN_UNKNOWN_CONTROL_STATUS_CONDITIONAL_ON_VERIFIED_EDGES"
            if any_scenario_has_unknown_ctrl
            else "EXACT_COMPATIBLE_SCENARIO_EXTREMA"
        )
    else:
        exact_ctrl_enum = False
        g_ctrl_min = 0
        g_ctrl_max = g_max_total
        all_scenarios_globally_controllable = None
        ctrl_bounds_kind = "CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED"

    if n_verified_entries >= 1 and exact_enrolled_bounds and g_min_total < 1:
        raise Gate0ARegistryError("ERR_INTERNAL_EXACT_G_MIN_LT_1_WITH_VERIFIED_ENTRY", {"n_verified": n_verified_entries, "g_min": g_min_total})

    return {
        "question": question,
        "N_verified_entries": n_verified_entries,
        "G_verified": g_verified,
        "confirmed_baseline_scenario_feasible": confirmed_baseline_feasible,
        "G_min": g_min_total,
        "G_max": g_max_total,
        "enrolled_bounds_kind": ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_enrolled_bounds else "CONSERVATIVE_OUTER_BOUND"),
        "proven_reachable_G_values": (sorted(proven_reachable_Gs) if exact_enrolled_bounds else None),
        "enrolled_min_witness": min_witness_obj,
        "enrolled_max_witness": max_witness_obj,
        "G_controlled_verified": g_ctrl_verified,
        "verified_global_derangement_feasible": ver_ctrl_eval["global_derangement_feasible"],
        "verified_max_bipartite_directed_matching_edges": ver_ctrl_eval["max_bipartite_directed_matching_edges"],
        "verified_max_closed_derangeable_subset_size": ver_ctrl_eval["max_closed_derangeable_subset_size"],
        "verified_derangement_witness": ver_ctrl_eval["derangement_witness"],
        "G_controlled_min": g_ctrl_min,
        "G_controlled_max": g_ctrl_max,
        "controlled_bounds_kind": ctrl_bounds_kind,
        "controlled_bounds_scope": "CONDITIONAL_ON_VERIFIED_LEGAL_EDGE_GRAPH",
        "exact_ctrl_enumeration_completed": exact_ctrl_enum,
        "all_compatible_scenarios_globally_controllable": all_scenarios_globally_controllable,
        "any_scenario_has_unknown_control_status": any_scenario_has_unknown_ctrl,
        "any_scenario_has_verified_illegal_control": any_scenario_has_illegal_ctrl,
        "proven_uncontrollable_witness": proven_uncontrollable_witness,
        "unknown_control_witness": unknown_control_witness,
        "n_unresolved_candidate_entries": len(strat_unr_ids),
        "n_unresolved_conflict_edges_in_coupled_scope": len(rel_unr_e),
        "n_scenario_constraints_in_coupled_scope": len(rel_constraints),
        "verified_entry_ids": strat_ver_ids,
        "unresolved_entry_ids": strat_unr_ids,
        "component_audits": comp_audits,
        "separate_denominator_note": "G_controlled is evaluated on verified legal edges via exact bipartite matching and reported separately; global derangement infeasibility NEVER collapses enrolled G_verified or exact enrolled G_min to 0.",
    }


# ============================================================================
# Deterministic Pre-Locked Routing With Explicit Priority & Attestation (`§5.3`)
# ============================================================================

def validate_conditional_independence_attestation(
    attestation: Optional[Dict[str, Any]],
    *,
    stratum_name: str,
) -> Tuple[bool, str]:
    """Structured conditional-independence attestation with auditable `evidence_ref` & stratum scope (`Codex #2 §229 #5`)."""
    if attestation is None:
        return False, "CONDITIONAL_INDEPENDENCE_ATTESTATION_MISSING"
    if not isinstance(attestation, dict):
        raise Gate0ARegistryError("ERR_BAD_COND_INDEP_ATTESTATION", {"attestation": attestation})
    just = _strict_bool(attestation.get("justified"), "conditional_independence_attestation.justified")
    if not just:
        return False, "CONDITIONAL_INDEPENDENCE_NOT_JUSTIFIED"
    eref = _nonempty_str(attestation.get("evidence_ref"))
    if not eref:
        return False, "CONDITIONAL_INDEPENDENCE_MISSING_EVIDENCE_REF"
    strata = attestation.get("applicable_strata")
    if not isinstance(strata, list) or stratum_name not in [str(x) for x in strata]:
        return False, f"CONDITIONAL_INDEPENDENCE_STRATUM_NOT_COVERED:{stratum_name}"
    return True, f"JUSTIFIED:{eref}"


def route_gate0a_question(
    denom_report: Dict[str, Any],
    *,
    stratum_name: str = "R2_unexposed",
    frame_retrieval_complete: bool = True,
    auxiliary_retrieval_complete: bool = True,
    conflict_graph_complete: bool = True,
    conditional_independence_attestation: Optional[Dict[str, Any]] = None,
    max_subdivisions: int = 64,
    max_range_G_count: int = 512,
    max_wall_s: float = 120.0,
    max_single_G_wall_s: float = 30.0,
) -> Dict[str, Any]:
    """
    Deterministic pre-locked routing with explicit priority order (`Codex #1 §391.3–5`, `Codex #2 §229 #5`):
      Priority 1: `frame_retrieval_complete == False` -> `STOP_COVERAGE_INCOMPLETE_FRAME` (never interpret counts);
      Priority 2: `G_max == 0` -> `EMPTY_REAL_ESTIMAND` iff `auxiliary_retrieval_complete` else `STOP_COVERAGE_INCOMPLETE_AUXILIARY`;
      Priority 3: `G_min < 6` -> stops IMMEDIATELY BEFORE running expensive power range evaluation!
                  * `STOP_CONFIRMATORY_PROVEN_G_LT_6` ONLY when exact bounds AND `auxiliary_retrieval_complete`;
                  * `STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6` when outer bound OR `!auxiliary_retrieval_complete` (aligned with Annex §4!).
      Priority 4 (`G_min >= 6`): evaluate per-integer power on `[G_min, G_max]`; check ALL gates:
                  * `ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION` requires:
                      (a) `frame_retrieval_complete` & `auxiliary_retrieval_complete` & `conflict_graph_complete`;
                      (b) `exact_enr` & `exact_ctrl` (`controlled_bounds_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"`);
                      (c) `power_audit["all_G_in_range_proven_pass_both"] == True`;
                      (d) `all_compatible_scenarios_globally_controllable is True` & `G_controlled_min >= 6`;
                      (e) `conditional_independence_attestation` justified with `evidence_ref` covering `stratum_name`.
                  * Otherwise separate independent `PROVEN_FAIL_EXACT_WITNESS` (using ONLY proven reachable
                    scenario witnesses — NEVER unfeasible `G_verified` or unproven outer-bound points!) vs.
                    `UNPROVEN_CONSERVATIVE_STOP` (missing conflict graph, incomplete aux, outer bounds,
                    budget/subdivision cap, unknown control, or missing conditional-independence ref).
    """
    _strict_bool(frame_retrieval_complete, "frame_retrieval_complete")
    _strict_bool(auxiliary_retrieval_complete, "auxiliary_retrieval_complete")
    _strict_bool(conflict_graph_complete, "conflict_graph_complete")

    G_min = _strict_nonneg_int(denom_report["G_min"], "G_min")
    G_max = _strict_nonneg_int(denom_report["G_max"], "G_max")
    _strict_nonneg_int(denom_report.get("G_verified", G_min), "G_verified")
    G_ctrl_min = _strict_nonneg_int(denom_report["G_controlled_min"], "G_controlled_min")
    G_ctrl_max = _strict_nonneg_int(denom_report["G_controlled_max"], "G_controlled_max")
    if G_min > G_max or G_ctrl_min > G_ctrl_max or G_ctrl_max > G_max:
        raise Gate0ARegistryError("ERR_INCONSISTENT_DENOMINATOR_BOUNDS", {
            "G_min": G_min, "G_max": G_max, "G_ctrl_min": G_ctrl_min, "G_ctrl_max": G_ctrl_max,
        })

    all_ctrl = denom_report["all_compatible_scenarios_globally_controllable"]
    if all_ctrl is not None:
        _strict_bool(all_ctrl, "all_compatible_scenarios_globally_controllable")
    exact_enr = (denom_report.get("enrolled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")
    exact_ctrl = (denom_report.get("controlled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")
    ci_ok, ci_msg = validate_conditional_independence_attestation(conditional_independence_attestation, stratum_name=stratum_name)

    # Priority 1: Frame completeness
    if not frame_retrieval_complete:
        return {
            "question": denom_report["question"],
            "stratum_name": stratum_name,
            "routing_decision": "STOP_COVERAGE_INCOMPLETE_FRAME",
            "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": "Frame retrieval or entry BA1/metadata parsing is incomplete; cannot establish upper bound or claim EMPTY_REAL_ESTIMAND.",
            "power_audit": None,
        }

    # Priority 2: Empty cohort
    if G_max == 0:
        if not auxiliary_retrieval_complete:
            return {
                "question": denom_report["question"],
                "stratum_name": stratum_name,
                "routing_decision": "STOP_COVERAGE_INCOMPLETE_AUXILIARY",
                "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
                "confirmatory_real_data_promoted": False,
                "downstream_status": "UNEXECUTED",
                "reason": "Auxiliary retrieval is incomplete; G_max == 0 cannot be interpreted as EMPTY_REAL_ESTIMAND.",
                "power_audit": None,
            }
        return {
            "question": denom_report["question"],
            "stratum_name": stratum_name,
            "routing_decision": "EMPTY_REAL_ESTIMAND",
            "stop_category": "PROVEN_EMPTY_WITHIN_QUERIED_SCOPE",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": "Frame and auxiliary retrieval verified complete and exact G_max == 0 within queried scope.",
            "power_audit": None,
        }

    # Priority 3: Low-G stop BEFORE expensive range power calculation (`Codex #1 §391.5`)!
    if G_min < 6:
        if exact_enr and auxiliary_retrieval_complete and conflict_graph_complete:
            return {
                "question": denom_report["question"],
                "stratum_name": stratum_name,
                "routing_decision": "STOP_CONFIRMATORY_PROVEN_G_LT_6",
                "stop_category": "PROVEN_FAIL_EXACT_WITNESS",
                "confirmatory_real_data_promoted": False,
                "downstream_status": "UNEXECUTED",
                "reason": f"Exact reachable scenario witness has G_min={G_min} < 6 (G_max={G_max}); stops confirmatory promotion prior to power sweep.",
                "power_audit": None,
            }
        unp: List[str] = []
        if not exact_enr:
            unp.append("ENROLLED_BOUNDS_CONSERVATIVE_OUTER_ONLY")
        if not auxiliary_retrieval_complete:
            unp.append("AUXILIARY_RETRIEVAL_INCOMPLETE")
        if not conflict_graph_complete:
            unp.append("CONFLICT_GRAPH_INCOMPLETE")
        return {
            "question": denom_report["question"],
            "stratum_name": stratum_name,
            "routing_decision": "STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6",
            "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "unproven_reasons": unp,
            "reason": f"G_min={G_min} < 6 under incomplete coverage/graph or outer bounds ({'; '.join(unp)}); conservatively stops without asserting a proven failure witness.",
            "power_audit": None,
        }

    # Priority 4 (`G_min >= 6`): Per-integer power audit
    power_audit = evaluate_G_range_confirmatory_power(
        G_min, G_max,
        max_subdivisions=max_subdivisions, max_range_G_count=max_range_G_count,
        max_wall_s=max_wall_s, max_single_G_wall_s=max_single_G_wall_s,
    )

    if (
        auxiliary_retrieval_complete
        and conflict_graph_complete
        and exact_enr
        and exact_ctrl
        and power_audit["all_G_in_range_proven_pass_both"]
        and all_ctrl is True
        and G_ctrl_min >= 6
        and ci_ok
    ):
        return {
            "question": denom_report["question"],
            "stratum_name": stratum_name,
            "routing_decision": "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION",
            "stop_category": "ELIGIBLE_REQUIRES_SEPARATE_PRELOCK",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "conditional_independence_status": ci_msg,
            "reason": (
                f"Complete frame/auxiliary/conflict-graph coverage, exact scenario extrema G in [{G_min}, {G_max}], "
                f"every integer G proven >=80% power on q in [0.20, 0.50] under BOTH complete-pair and 5% stress, "
                f"every scenario globally controllable (G_controlled == G >= 6), and conditional independence "
                f"attested ({ci_msg}). Separate pre-lock & dual-Codex authorization still required."
            ),
            "power_audit": power_audit,
        }

    unproven_reasons: List[str] = []
    proven_fail_reasons: List[str] = []

    if not auxiliary_retrieval_complete:
        unproven_reasons.append("AUXILIARY_RETRIEVAL_INCOMPLETE")
    if not conflict_graph_complete:
        unproven_reasons.append("CONFLICT_GRAPH_INCOMPLETE")
    if not exact_enr:
        unproven_reasons.append("ENROLLED_BOUNDS_CONSERVATIVE_OUTER_ONLY")
    if not power_audit["evaluation_complete"]:
        unproven_reasons.append(f"POWER_EVAL_INCOMPLETE:{power_audit['incompleteness_reason']}")
    elif power_audit["any_G_in_range_unproven"]:
        unproven_reasons.append(f"POWER_SUBDIVISION_CAP_UNPROVEN_G:{power_audit['unproven_G_list']}")

    # Proven power failure ONLY from explicitly reachable witness G values (NEVER unfeasible G_verified!)
    pf_set = set(power_audit["proven_fail_G_list"])
    span = G_max - G_min + 1
    reach_list = denom_report.get("proven_reachable_G_values")
    if auxiliary_retrieval_complete and conflict_graph_complete and power_audit["evaluation_complete"] and len(pf_set) == span:
        proven_fail_reasons.append(f"ALL_G_IN_RANGE_PROVEN_UNDERPOWERED:[{G_min},{G_max}]")
    elif auxiliary_retrieval_complete and conflict_graph_complete and exact_enr and isinstance(reach_list, list):
        reach_fail = sorted(set(reach_list) & pf_set)
        if reach_fail:
            proven_fail_reasons.append(f"REACHABLE_SCENARIO_PROVEN_UNDERPOWERED:G={reach_fail[:10]}")
        elif pf_set:
            unproven_reasons.append(f"UNREACHABLE_OR_UNPROVEN_G_FAILS_POWER:G={sorted(pf_set)[:10]}")
    elif pf_set:
        unproven_reasons.append(f"POWER_FAIL_UNDER_INCOMPLETE_COVERAGE_OR_OUTER_BOUND:G={sorted(pf_set)[:10]}")

    # Controllability: separately check proven_uncontrollable_witness vs unknown_control_witness!
    p_unc = denom_report.get("proven_uncontrollable_witness")
    u_unc = denom_report.get("unknown_control_witness")
    if p_unc is not None and auxiliary_retrieval_complete and conflict_graph_complete:
        proven_fail_reasons.append(
            f"REACHABLE_SCENARIO_PROVEN_GLOBALLY_UNCONTROLLABLE:G={p_unc.get('G_enrolled')},"
            f"max_edges={p_unc.get('max_bipartite_directed_matching_edges')},"
            f"max_closed={p_unc.get('max_closed_derangeable_subset_size')}"
        )
    if u_unc is not None or denom_report.get("any_scenario_has_unknown_control_status"):
        unproven_reasons.append("CONTROL_STATUS_OR_CLUSTER_UNKNOWN_IN_SCENARIO")
    if not denom_report.get("exact_ctrl_enumeration_completed", True) or all_ctrl is None:
        unproven_reasons.append("GLOBAL_CONTROL_CAP_EXCEEDED_UNPROVEN")

    if not ci_ok:
        unproven_reasons.append(ci_msg)

    if proven_fail_reasons:
        return {
            "question": denom_report["question"],
            "stratum_name": stratum_name,
            "routing_decision": "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE",
            "stop_category": "PROVEN_FAIL_EXACT_WITNESS",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "proven_fail_reasons": proven_fail_reasons,
            "unproven_reasons": unproven_reasons,
            "reason": "; ".join(proven_fail_reasons + unproven_reasons),
            "power_audit": power_audit,
        }

    if not conflict_graph_complete:
        dec = "STOP_CONFIRMATORY_UNPROVEN_CONFLICT_GRAPH_INCOMPLETE"
    elif not auxiliary_retrieval_complete:
        dec = "STOP_COVERAGE_INCOMPLETE_AUXILIARY"
    else:
        dec = "STOP_CONFIRMATORY_UNPROVEN_CONSERVATIVE_HOLD"

    return {
        "question": denom_report["question"],
        "stratum_name": stratum_name,
        "routing_decision": dec,
        "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
        "confirmatory_real_data_promoted": False,
        "downstream_status": "UNEXECUTED",
        "proven_fail_reasons": [],
        "unproven_reasons": unproven_reasons,
        "reason": "Conservatively stops without claiming proven failure; unproven items: " + "; ".join(unproven_reasons),
        "power_audit": power_audit,
    }
