#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A V1.3`) Shared Real-Evidence Registry,
Permutation-Invariant Adjudication & Pairwise E2 Compatibility Engine,
Joint Nested (`E2 ⊆ E1`) Scoped-Constraint Projected Scenario Solver with Replayable Joint
Global Witnesses, Baseline-Isolated Exact Derangement `G_controlled`, & Strict Credential-Gated
Routing Engine (`card8_gate0a_registry_v1_3.py`).

Closes 100% of Codex #1 (§395.3) and Codex #2 (§233 #3):
  1. **Joint Nested (`E2 ⊆ E1`) Feasibility & Explicit Constraint Scope (`#1 §395.3`)**:
     - Solves EVERY component over the JOINT nested variable space `(A_E1, A_E2, y_e)` enforcing
       `V_E1 ⊆ A_E1 ⊆ V_E1 ∪ U_E1`, `V_E2 ⊆ A_E2 ⊆ V_E2 ∪ U_E2`, **`A_E2 ⊆ A_E1`**, and shared
       physical conflict-edge switches `y_e`!
     - Supports explicit constraint `scope in {"SHARED_GRAPH", "E1", "E2", "BOTH_SEPARATE"}`
       (default `"SHARED_GRAPH"`, evaluated on `(A_E1, y_e)` and propagated into `E2` via `A_E2 ⊆ A_E1`
       without falsely duplicating E1-only shared decisions onto E2 membership!).
     - Closes `nest.py` (`B, C` E1-verified E2-ineligible, `A` E1/E2-unresolved, `AB/BC` confirmed,
       `mutex([AB, BC])` -> `A` forbidden in `E1` -> `A` forbidden in `E2` -> `E2 = [0, 0]`, `EMPTY`!),
       `scope.py` (`shared_decision_group([A, B])` with `scope="E1"`/`"SHARED_GRAPH"` -> `E2 = [0, 1]`,
       explicit `scope="BOTH_SEPARATE"` -> `E2 = [0, 0]`), and `extra.py` (unregistered IDs in
       constraints HARD-REJECTED via `ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID`, distinct
       from known protocol-ineligible entries!).
     - EVERY emitted witness (`enrolled_min_witness`, `enrolled_max_witness`, `global_feasible_witness`,
       `proven_uncontrollable_witness`, `unknown_control_witness`) carries a complete self-verified
       JOINT extension `(global_e1_active_nodes, global_e2_active_nodes, global_active_unresolved_edges)`
       verified by `_verify_joint_global_witness_invariants`!
  2. **Strict Feasibility Credential Guard & Exact Conditional Disclosure (`#2 §233 #3`)**:
     - `route_gate0a_question` NEVER defaults missing `global_feasibility_status` to `"PROVEN_FEASIBLE"`;
       requires verified `global_feasibility_status == "PROVEN_FEASIBLE"`, `joint_nested_feasibility_verified is True`,
       AND concrete `global_feasible_witness` before claiming `EMPTY`, `PROVEN_FAIL_EXACT_WITNESS`, or `ELIGIBLE`!
     - Explicitly separates `coverage_and_feasibility_complete` and `bounds_and_control_exact`, setting
       `observed_counts_conditional_only = not (coverage_and_feasibility_complete and bounds_and_control_exact)`!
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import defaultdict, deque
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_power_v1_3 import evaluate_G_range_confirmatory_power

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
ALLOWED_CONSTRAINT_SCOPES = frozenset({"SHARED_GRAPH", "E1", "E2", "BOTH_SEPARATE"})

EXACT_COMP_STATE_CAP: int = 16384           # Exact joint states cap per super-component
EXACT_CTRL_GLOBAL_CAP: int = 16384          # Exact joint global control scenarios cap
EXACT_MIS_NODE_CAP: int = 24                # Exact branch-and-bound MIS cap on U'
EXACT_CLOSED_SUBSET_CAP: int = 64           # Exact max-weight cycle cover cap for diagnostic subset metric
EXACT_FEASIBILITY_STEP_CAP: int = 50000     # Deterministic backtracking budget for oversized component feasibility

ISO_DATE_ONLY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$", re.ASCII)
ISO_TS_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?(Z|([+-])(\d{2}):(\d{2})))?$",
    re.ASCII,
)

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



def _validate_authorized_date_strict(authorized_capture_date_iso: str) -> date:
    s = _nonempty_str(authorized_capture_date_iso)
    if s is None or not ISO_DATE_ONLY_RE.fullmatch(s):
        raise Gate0ARegistryError("ERR_INVALID_AUTHORIZED_CAPTURE_DATE", {"value": authorized_capture_date_iso})
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise Gate0ARegistryError("ERR_INVALID_AUTHORIZED_CAPTURE_DATE_CALENDAR", {"value": authorized_capture_date_iso}) from exc


def _validate_iso_timestamp(val: Any, *, authorized_capture_date_iso: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Validate strict full ISO-8601 date / UTC or offset datetime (`Codex #1 §393.5`, `Codex #2 §231 #2`):
      - Rejects `"unknown"`, non-strings, invalid calendar dates, out-of-range hour/minute/second
        (e.g. `T25:00:00Z`, `T99:99:99Z`, `T24:00:00Z`), invalid timezone offsets, AND instants whose
        UTC calendar date exceeds `authorized_capture_date_iso`!
      - Strictly validates `authorized_capture_date_iso` itself whenever supplied!
    """
    d_cap: Optional[date] = None
    if authorized_capture_date_iso is not None:
        d_cap = _validate_authorized_date_strict(authorized_capture_date_iso)

    s = _nonempty_str(val)
    if s is None:
        return None, "MISSING_SOURCE_TIMESTAMP"
    m = ISO_TS_RE.fullmatch(s)
    if not m:
        return None, f"INVALID_SOURCE_TIMESTAMP_FORMAT:{s}"

    y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        d_obs = date(y, mo, da)
    except ValueError:
        return None, f"INVALID_SOURCE_TIMESTAMP_CALENDAR:{s}"

    cmp_date = d_obs
    if m.group(4) is not None:
        hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
        if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            return None, f"INVALID_SOURCE_TIMESTAMP_TIME:{s}"
        frac = m.group(7)
        micro = int((frac + "000000")[:6]) if frac else 0
        tz_tok = m.group(8)
        if tz_tok == "Z":
            tz = timezone.utc
        else:
            sign = 1 if m.group(9) == "+" else -1
            tz_h, tz_m = int(m.group(10)), int(m.group(11))
            if not (0 <= tz_h <= 23 and 0 <= tz_m <= 59):
                return None, f"INVALID_SOURCE_TIMESTAMP_TZ:{s}"
            tz = timezone(timedelta(hours=sign * tz_h, minutes=sign * tz_m))
        try:
            dt_obs = datetime(y, mo, da, hh, mm, ss, microsecond=micro, tzinfo=tz)
        except ValueError:
            return None, f"INVALID_SOURCE_TIMESTAMP_DATETIME:{s}"
        cmp_date = dt_obs.astimezone(timezone.utc).date()

    if d_cap is not None and cmp_date > d_cap:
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


def _parse_e2_pair_assessments(raw: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parse optional multi-pair `e2_pair_assessments` list on a scattering record:
      Each item is a dict `{"loc_record_key": str, "compatible": bool, "evidence_ref": str}`.
      Malformed entries are recorded as validation errors (never silently accepted as negative proof!).
    """
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        raise Gate0ARegistryError("ERR_E2_PAIR_ASSESSMENTS_NOT_LIST", {"value": raw})
    parsed: List[Dict[str, Any]] = []
    errs: List[str] = []
    for idx_i, item in enumerate(raw):
        if not isinstance(item, dict):
            errs.append(f"PAIR_ASSESSMENT_{idx_i}_NOT_DICT")
            continue
        lk = _nonempty_str(item.get("loc_record_key"))
        comp = item.get("compatible")
        eref = _nonempty_str(item.get("evidence_ref"))
        if comp is not None and not isinstance(comp, bool):
            raise Gate0ARegistryError("ERR_E2_PAIR_COMPAT_NOT_BOOL", {"index": idx_i, "value": comp})
        parsed.append({
            "loc_record_key": lk,
            "compatible": comp,
            "evidence_ref": eref,
        })
    parsed.sort(key=lambda x: (str(x["loc_record_key"] or ""), str(x["compatible"]), str(x["evidence_ref"] or "")))
    return parsed, errs


# ============================================================================
# Permutation-Invariant Same-Evidence Adjudication (`§5.1`, `#1 §393.5`, `#2 #2`)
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
      - Strict full ISO-8601 date+time+tz validation (`<= authorized_capture_date_iso`);
      - BOTH positive (`verified`) AND negative (`confirmed_ineligible` — INCLUDING single-chain
        disqualification!) require complete audited provenance (`audited_adjudication_manifest`,
        `stable_record_key`, `record_id`, `source_db`, valid `source_timestamp`, `reviewer_id`,
        `evidence_rationale`) before confirming `ineligible` / shrinking `G_max`!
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

    reviewer_id = _nonempty_str(rec.get("reviewer_id"))
    rationale = _nonempty_str(rec.get("evidence_rationale"))

    # Common base provenance required for ANY audited ruling (positive, negative, or single-chain exclusion!)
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

    is_single_chain = _strict_optional_bool(rec.get("is_separate_single_chain_marks_only"), "is_separate_single_chain_marks_only")
    claimed_pair = _strict_optional_bool(rec.get("claimed_pairwise_distance"), "claimed_pairwise_distance")
    if modality == "localization" and is_single_chain is True:
        if claimed_pair is True or rec.get("proposed_status") == "verified":
            raise Gate0ARegistryError("ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN", {"record_id": rec_id, "stable_record_key": stable_key})
        if adj_mode == "audited_adjudication_manifest" and len(base_prov_missing) == 0:
            return {
                "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
                "source_db": source_db, "source_timestamp": source_ts,
                "reviewer_id": reviewer_id, "evidence_rationale": rationale,
                "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible",
                "reason": "SEPARATE_SINGLE_CHAIN_MARKS_NOT_PAIRWISE_CROSSLINK",
                "construct_identity_ref": None, "state_condition_ref": None, "correspondence_ref": None,
                "continuous_q_block_evidence_ref": None, "e2_paired_loc_record_key": None,
                "e2_same_object_state_compatible": None, "e2_compatibility_evidence_ref": None,
                "e2_pair_assessments": [],
            }
        # Unsubstantiated single-chain flag CANNOT shrink G_max -> stays unresolved (`Codex #2 §231 #2`)!
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "reviewer_id": reviewer_id, "evidence_rationale": rationale,
            "tier_status": "unresolved", "e3_tag": "E3_unverified",
            "reason": ";".join(["UNVERIFIED_SINGLE_CHAIN_MARK_CANNOT_SHRINK_G_MAX"] + base_prov_missing),
            "construct_identity_ref": None, "state_condition_ref": None, "correspondence_ref": None,
            "continuous_q_block_evidence_ref": None, "e2_paired_loc_record_key": None,
            "e2_same_object_state_compatible": None, "e2_compatibility_evidence_ref": None,
            "e2_pair_assessments": [],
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
    e2_pair_assess, _pair_errs = _parse_e2_pair_assessments(rec.get("e2_pair_assessments")) if modality == "scattering" else ([], [])

    construct_ref = _nonempty_str(rec.get("construct_identity_ref"))
    state_ref = _nonempty_str(rec.get("state_condition_ref"))
    corresp_ref = _nonempty_str(rec.get("correspondence_ref"))
    qblock_ref = _nonempty_str(rec.get("continuous_q_block_evidence_ref")) if modality == "scattering" else None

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
                "e2_compatibility_evidence_ref": e2_compat_ref, "e2_pair_assessments": e2_pair_assess,
            }
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "reviewer_id": reviewer_id, "evidence_rationale": rationale,
            "tier_status": "unresolved", "e3_tag": "E3_unverified",
            "reason": ";".join(["UNSUBSTANTIATED_NEGATIVE_RULING_CANNOT_SHRINK_G_MAX"] + neg_reasons + base_prov_missing),
            "construct_identity_ref": construct_ref, "state_condition_ref": state_ref,
            "correspondence_ref": corresp_ref, "continuous_q_block_evidence_ref": qblock_ref,
            "e2_paired_loc_record_key": e2_paired_loc, "e2_same_object_state_compatible": None,
            "e2_compatibility_evidence_ref": e2_compat_ref, "e2_pair_assessments": e2_pair_assess,
        }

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
            "e2_pair_assessments": e2_pair_assess,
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
        "e2_pair_assessments": e2_pair_assess,
    }


def _semantic_adjudication_signature(item: Dict[str, Any]) -> Tuple[Any, ...]:
    """Full eligibility-relevant semantic tuple — invariant to record order (`#1 §393.5`, `#2 #2`)!"""
    pair_sig = tuple(
        (p.get("loc_record_key"), p.get("compatible"), p.get("evidence_ref"))
        for p in (item.get("e2_pair_assessments") or [])
    )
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
        pair_sig,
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




def _evaluate_entry_e2_pairwise(
    loc_res: Dict[str, Any],
    scat_res: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Exhaustive pairwise `(loc_key, scat_key)` E2 compatibility evaluation (`Codex #1 §393.5`, `Codex #2 §231 #2`):
      - Supports BOTH legacy single-pair fields (`e2_paired_loc_record_key`, `e2_same_object_state_compatible`,
        `e2_compatibility_evidence_ref`) AND multi-pair `e2_pair_assessments` on every verified scattering record;
      - Positive (`True`): requires `loc_key in ver_locs`, matching `construct_identity_ref` AND
        `state_condition_ref`, AND non-empty `evidence_ref`;
      - Negative (`False`): requires `loc_key in ver_locs` AND non-empty `evidence_ref` — missing key,
        nonexistent key, or missing `evidence_ref` NEVER counts as `VERIFIED_INCOMPATIBLE`!
      - Aggregation across ALL potential `(verified L, verified S)` pairs:
          * `>= 1` `VERIFIED_COMPATIBLE` pair -> `E2 = VERIFIED`!
          * Zero unresolved loc/scat AND `>= 1` verified L & `>= 1` verified S AND **EVERY** `(L, S)` pair
            is `VERIFIED_INCOMPATIBLE` -> `E2 = INELIGIBLE` (`E2_COMPAT_CONFIRMED_INCOMPATIBLE`)!
          * Otherwise -> `E2 = UNRESOLVED` (`E2_COMPAT_UNVERIFIED` or `E2_PENDING_SINGLE_MODALITY_RESOLUTION`),
            returning exact `unverified_candidate_pairs` & `invalid_or_unsubstantiated_rulings` for worklist!
      - NEVER alters `E1`!
    """
    if loc_res["base_status"] not in ("verified", "unresolved") or scat_res["base_status"] not in ("verified", "unresolved"):
        return {
            "e2_elig": "INELIGIBLE",
            "e2_compat_status": "E2_INELIGIBLE_BY_MODALITY",
            "e2_selected_pair": None,
            "e2_unverified_candidate_pairs": [],
            "e2_invalid_or_unsubstantiated_rulings": [],
        }

    ver_locs = {x["stable_record_key"]: x for x in loc_res["resolved_evidence_items"] if x["tier_status"] == "verified"}
    ver_scats = sorted(
        [x for x in scat_res["resolved_evidence_items"] if x["tier_status"] == "verified"],
        key=lambda x: x["stable_record_key"],
    )
    has_any_unresolved_single = (len(loc_res["unresolved_evidence_items"]) > 0 or len(scat_res["unresolved_evidence_items"]) > 0)

    if not ver_locs or not ver_scats:
        return {
            "e2_elig": "UNRESOLVED",
            "e2_compat_status": "E2_PENDING_SINGLE_MODALITY_RESOLUTION",
            "e2_selected_pair": None,
            "e2_unverified_candidate_pairs": [],
            "e2_invalid_or_unsubstantiated_rulings": [],
        }

    pair_status: Dict[Tuple[str, str], str] = {}
    pair_verified_payload: Dict[Tuple[str, str], Dict[str, Any]] = {}
    invalid_rulings: List[Dict[str, Any]] = []

    for vs in ver_scats:
        sk = vs["stable_record_key"]
        raw_claims: List[Tuple[Optional[str], Optional[bool], Optional[str], str]] = []
        if vs.get("e2_same_object_state_compatible") is not None or vs.get("e2_paired_loc_record_key") is not None or vs.get("e2_compatibility_evidence_ref") is not None:
            raw_claims.append((
                vs.get("e2_paired_loc_record_key"),
                vs.get("e2_same_object_state_compatible"),
                vs.get("e2_compatibility_evidence_ref"),
                "legacy_single_pair_fields",
            ))
        for pa in (vs.get("e2_pair_assessments") or []):
            raw_claims.append((
                pa.get("loc_record_key"),
                pa.get("compatible"),
                pa.get("evidence_ref"),
                "e2_pair_assessments",
            ))

        verdicts_by_lk: Dict[str, Set[str]] = defaultdict(set)
        for lk, flag, cref, origin in raw_claims:
            if flag is None:
                continue
            if not lk:
                invalid_rulings.append({"scat_key": sk, "loc_key": None, "flag": flag, "origin": origin, "reason": "MISSING_PAIRED_LOC_RECORD_KEY"})
                continue
            if lk not in ver_locs:
                invalid_rulings.append({"scat_key": sk, "loc_key": lk, "flag": flag, "origin": origin, "reason": "PAIRED_LOC_KEY_NOT_IN_VERIFIED_LOC_RECORDS"})
                continue
            if not cref:
                invalid_rulings.append({"scat_key": sk, "loc_key": lk, "flag": flag, "origin": origin, "reason": "MISSING_COMPATIBILITY_EVIDENCE_REF"})
                continue
            vl = ver_locs[lk]
            refs_match = (
                vl.get("construct_identity_ref") == vs.get("construct_identity_ref")
                and vl.get("state_condition_ref") == vs.get("state_condition_ref")
            )
            if flag is True:
                if refs_match:
                    verdicts_by_lk[lk].add("VERIFIED_COMPATIBLE")
                    pair_verified_payload[(lk, sk)] = {
                        "loc_stable_record_key": lk,
                        "scat_stable_record_key": sk,
                        "construct_identity_ref": vl["construct_identity_ref"],
                        "state_condition_ref": vl["state_condition_ref"],
                        "continuous_q_block_evidence_ref": vs["continuous_q_block_evidence_ref"],
                        "e2_compatibility_evidence_ref": cref,
                    }
                else:
                    verdicts_by_lk[lk].add("CONSTRUCT_OR_STATE_REF_MISMATCH")
                    invalid_rulings.append({"scat_key": sk, "loc_key": lk, "flag": True, "origin": origin, "reason": "CONSTRUCT_OR_STATE_REF_MISMATCH"})
            elif flag is False:
                # Validated negative pairwise verdict: `vs` already passed full base provenance,
                # `lk` is an existing verified localization record, and `cref` is non-empty!
                verdicts_by_lk[lk].add("VERIFIED_INCOMPATIBLE")

        for lk in sorted(ver_locs.keys()):
            vset = verdicts_by_lk.get(lk, set())
            if len(vset) == 0:
                pair_status[(lk, sk)] = "UNVERIFIED"
            elif len(vset) > 1:
                pair_status[(lk, sk)] = "CONFLICTING_UNVERIFIED"
                invalid_rulings.append({"scat_key": sk, "loc_key": lk, "flag": None, "origin": "pairwise_merge", "reason": f"CONFLICTING_PAIR_VERDICTS:{sorted(vset)}"})
            else:
                st = next(iter(vset))
                pair_status[(lk, sk)] = st if st in ("VERIFIED_COMPATIBLE", "VERIFIED_INCOMPATIBLE") else "UNVERIFIED"

    # 1. Any verified compatible pair wins immediately (deterministic sorted order)
    for pair_k in sorted(pair_status.keys()):
        if pair_status[pair_k] == "VERIFIED_COMPATIBLE":
            return {
                "e2_elig": "VERIFIED",
                "e2_compat_status": "E2_COMPAT_VERIFIED_PAIR",
                "e2_selected_pair": pair_verified_payload[pair_k],
                "e2_unverified_candidate_pairs": [],
                "e2_invalid_or_unsubstantiated_rulings": invalid_rulings,
            }

    # 2. Check whether EVERY candidate pair is provably incompatible AND no unresolved single-modality records remain!
    unverified_pairs = [
        {"loc_stable_record_key": lk, "scat_stable_record_key": sk, "pair_status": st}
        for (lk, sk), st in sorted(pair_status.items())
        if st != "VERIFIED_INCOMPATIBLE"
    ]
    if (not has_any_unresolved_single) and len(pair_status) >= 1 and len(unverified_pairs) == 0:
        return {
            "e2_elig": "INELIGIBLE",
            "e2_compat_status": "E2_COMPAT_CONFIRMED_INCOMPATIBLE",
            "e2_selected_pair": None,
            "e2_unverified_candidate_pairs": [],
            "e2_invalid_or_unsubstantiated_rulings": invalid_rulings,
        }

    # 3. Otherwise remains UNRESOLVED (preserving [0, 1] upper bound & emitting pair worklist!)
    compat_st = (
        "E2_COMPAT_UNVERIFIED"
        if (loc_res["base_status"] == "verified" and scat_res["base_status"] == "verified")
        else "E2_PENDING_SINGLE_MODALITY_RESOLUTION"
    )
    return {
        "e2_elig": "UNRESOLVED",
        "e2_compat_status": compat_st,
        "e2_selected_pair": None,
        "e2_unverified_candidate_pairs": unverified_pairs,
        "e2_invalid_or_unsubstantiated_rulings": invalid_rulings,
    }


def build_cartesian_registry(
    entries: Sequence[Dict[str, Any]],
    *,
    authorized_capture_date_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Mutually exclusive `4 x 4` Cartesian registry with exhaustive pairwise `(loc_key, scat_key)`
    E2 cross-modality compatibility AND clean split of the `(E1_verified, E2_scat_verified)` cell!
    """
    if authorized_capture_date_iso is not None:
        _validate_authorized_date_strict(authorized_capture_date_iso)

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
        e2_eval = _evaluate_entry_e2_pairwise(loc_res, scat_res)
        e2_elig = e2_eval["e2_elig"]
        e2_compat_status = e2_eval["e2_compat_status"]
        e2_selected_pair = e2_eval["e2_selected_pair"]

        if loc_res["base_status"] == "verified" and scat_res["base_status"] == "verified":
            if e2_elig == "VERIFIED":
                e2_double_ver_split["E2_verified_joint_compatible"].append(eid)
            elif e2_elig == "INELIGIBLE":
                e2_double_ver_split["E2_double_verified_compat_incompatible"].append(eid)
            else:
                e2_double_ver_split["E2_double_verified_compat_unverified"].append(eid)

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
            "e2_unverified_candidate_pairs": e2_eval["e2_unverified_candidate_pairs"],
            "e2_invalid_or_unsubstantiated_rulings": e2_eval["e2_invalid_or_unsubstantiated_rulings"],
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



# ============================================================================
# Strict Scoped Scenario Constraints, Exact MIS, & Verifiable Clique Cover (`v5`)
# ============================================================================

def _validate_and_normalize_constraints(constraints: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Strict schema validation of all scenario constraints with explicit `scope` (`Codex #1 §395.3`):
      - `scope in {"SHARED_GRAPH", "E1", "E2", "BOTH_SEPARATE"}` (defaults to `"SHARED_GRAPH"`,
        which evaluates on the shared `(A_E1, y_e)` physical graph and propagates to `E2` via `A_E2 ⊆ A_E1`
        WITHOUT falsely duplicating E1-only membership groups onto E2!).
    """
    out: List[Dict[str, Any]] = []
    for idx_c, raw in enumerate(constraints):
        if not isinstance(raw, dict):
            raise Gate0ARegistryError("ERR_BAD_SCENARIO_CONSTRAINT", {"index": idx_c, "reason": "NOT_DICT"})
        kind = str(raw.get("kind", "")).strip()
        raw_scope = raw.get("scope", "SHARED_GRAPH")
        if not isinstance(raw_scope, str) or raw_scope.strip().upper() not in ALLOWED_CONSTRAINT_SCOPES:
            raise Gate0ARegistryError("ERR_INVALID_CONSTRAINT_SCOPE", {"index": idx_c, "scope": raw_scope, "allowed": sorted(ALLOWED_CONSTRAINT_SCOPES)})
        scope = raw_scope.strip().upper()

        if kind == "shared_decision_group":
            allowed_k = {"kind", "nodes", "edges", "constraint_id", "scope"}
            extra = set(raw.keys()) - allowed_k
            if extra:
                raise Gate0ARegistryError("ERR_UNKNOWN_CONSTRAINT_FIELDS", {"kind": kind, "extra": sorted(extra)})
            nodes = sorted({str(x).strip().upper() for x in (raw.get("nodes") or []) if str(x).strip()})
            edges = sorted({_norm_edge(e) for e in (raw.get("edges") or [])})
            if len(nodes) + len(edges) < 2:
                raise Gate0ARegistryError("ERR_SHARED_DECISION_GROUP_TOO_SMALL", {"index": idx_c})
            out.append({"kind": kind, "scope": scope, "nodes": nodes, "edges": edges})
        elif kind in ("xor_edge_group", "at_least_one_edge_group", "mutex_edge_group"):
            allowed_k = {"kind", "trigger_node", "edges", "constraint_id", "scope"}
            extra = set(raw.keys()) - allowed_k
            if extra:
                raise Gate0ARegistryError("ERR_UNKNOWN_CONSTRAINT_FIELDS", {"kind": kind, "extra": sorted(extra)})
            edges = sorted({_norm_edge(e) for e in (raw.get("edges") or [])})
            if not edges:
                raise Gate0ARegistryError("ERR_EDGE_GROUP_EMPTY", {"kind": kind, "index": idx_c})
            trig = str(raw["trigger_node"]).strip().upper() if raw.get("trigger_node") is not None else None
            out.append({"kind": kind, "scope": scope, "trigger_node": trig, "edges": edges})
        elif kind == "implication":
            allowed_k = {"kind", "if_node", "if_edge", "then_node", "then_edge", "constraint_id", "scope"}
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
                "scope": scope,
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
    return (e[0] in active_set) and (e[1] in active_set) and ((e in conf_edges) or (e in active_unr_edges))


def _check_single_constraint_on_set(
    c: Dict[str, Any],
    active_set: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    conf_edges: Set[Tuple[str, str]],
) -> bool:
    kind = c["kind"]
    if kind == "shared_decision_group":
        vals: Set[bool] = set()
        for u in c["nodes"]:
            vals.add(u in active_set)
        for e in c["edges"]:
            vals.add(_edge_is_active_induced(e, active_set, active_unr_edges, conf_edges))
        return len(vals) <= 1
    if kind == "xor_edge_group":
        trig = c["trigger_node"]
        if trig is None or trig in active_set:
            return sum(1 for e in c["edges"] if _edge_is_active_induced(e, active_set, active_unr_edges, conf_edges)) == 1
        return True
    if kind == "at_least_one_edge_group":
        trig = c["trigger_node"]
        if trig is None or trig in active_set:
            return any(_edge_is_active_induced(e, active_set, active_unr_edges, conf_edges) for e in c["edges"])
        return True
    if kind == "mutex_edge_group":
        trig = c["trigger_node"]
        if trig is None or trig in active_set:
            return sum(1 for e in c["edges"] if _edge_is_active_induced(e, active_set, active_unr_edges, conf_edges)) <= 1
        return True
    if kind == "implication":
        cond = (c["if_node"] in active_set) if c["if_node"] is not None else _edge_is_active_induced(c["if_edge"], active_set, active_unr_edges, conf_edges)
        if cond:
            cons = (c["then_node"] in active_set) if c["then_node"] is not None else _edge_is_active_induced(c["then_edge"], active_set, active_unr_edges, conf_edges)
            return cons
        return True
    return True


def _check_scenario_constraints(
    active_set: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    conf_edges: Set[Tuple[str, str]],
    constraints: Sequence[Dict[str, Any]],
) -> bool:
    return all(_check_single_constraint_on_set(c, active_set, active_unr_edges, conf_edges) for c in constraints)


def _check_joint_scenario_constraints(
    active_e1: Set[str],
    active_e2: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    conf_edges: Set[Tuple[str, str]],
    constraints: Sequence[Dict[str, Any]],
) -> bool:
    """
    EXACT JOINT NESTED CONSTRAINT CHECK (`Codex #1 §395.3`):
      - Enforces strict nesting `active_e2 ⊆ active_e1`;
      - Evaluates `scope in ("SHARED_GRAPH", "E1")` on `(active_e1, y_e)`,
        `scope == "E2"` on `(active_e2, y_e)`, and `scope == "BOTH_SEPARATE"` on BOTH!
    """
    if not active_e2.issubset(active_e1):
        return False
    for c in constraints:
        sc = c.get("scope", "SHARED_GRAPH")
        if sc in ("SHARED_GRAPH", "E1"):
            if not _check_single_constraint_on_set(c, active_e1, active_unr_edges, conf_edges):
                return False
        elif sc == "E2":
            if not _check_single_constraint_on_set(c, active_e2, active_unr_edges, conf_edges):
                return False
        elif sc == "BOTH_SEPARATE":
            if not _check_single_constraint_on_set(c, active_e1, active_unr_edges, conf_edges):
                return False
            if not _check_single_constraint_on_set(c, active_e2, active_unr_edges, conf_edges):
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


def _select_family_rep(comp_nodes: Sequence[str], rec_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return min((rec_by_id[u] for u in comp_nodes), key=lambda r: (r["representative_sort_key"], r["entry_id"]))


def _pack_joint_witness(
    *,
    question: str,
    active_projected: Sequence[str],
    active_edges_projected: Sequence[Tuple[str, str]],
    comps: Sequence[Sequence[str]],
    rec_by_id: Dict[str, Dict[str, Any]],
    global_e1_active: Sequence[str],
    global_e2_active: Sequence[str],
    global_unr_edges: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    reps = [_select_family_rep(c, rec_by_id)["entry_id"] for c in comps]
    e1_s = sorted(set(global_e1_active))
    e2_s = sorted(set(global_e2_active))
    e2_set = set(e2_s)
    ge_s = sorted(set(global_unr_edges))
    ge2_s = sorted(e for e in ge_s if e[0] in e2_set and e[1] in e2_set)
    return {
        "G_realized": len(comps),
        "projected_active_nodes": sorted(active_projected),
        "projected_active_unresolved_edges": [list(e) for e in sorted(active_edges_projected)],
        "family_partition": [list(c) for c in comps],
        "representative_ids": reps,
        "global_active_nodes": (e1_s if question == "E1" else e2_s),
        "global_e1_active_nodes": e1_s,
        "global_e2_active_nodes": e2_s,
        "global_active_unresolved_edges": [list(e) for e in (ge_s if question == "E1" else ge2_s)],
        "global_joint_active_unresolved_edges": [list(e) for e in ge_s],
    }


# ============================================================================
# Deterministic Joint Nested `(A_E1, A_E2, y_e)` Feasibility Solver (`v5`)
# ============================================================================

def _solve_component_feasibility_exact_joint(
    *,
    comp_nodes: Sequence[str],
    rec_by_id: Dict[str, Dict[str, Any]],
    c_conf_e: Set[Tuple[str, str]],
    c_unr_e: Sequence[Tuple[str, str]],
    c_constraints: Sequence[Dict[str, Any]],
    max_steps: int = EXACT_FEASIBILITY_STEP_CAP,
) -> Tuple[str, Optional[Tuple[List[str], List[str], List[Tuple[str, str]]]]]:
    """
    Sound & exact deterministic unit-propagation + backtracking JOINT `(A_E1, A_E2, y_e)`
    feasibility solver enforcing strict nesting `A_E2 ⊆ A_E1` + scoped constraints (`#1 §395.3`)!
    """
    comp_set = set(comp_nodes)
    c_ver_e1 = sorted(u for u in comp_nodes if rec_by_id[u]["e1_question_eligibility"] == "VERIFIED")
    c_ver_e2 = sorted(u for u in comp_nodes if rec_by_id[u]["e2_question_eligibility"] == "VERIFIED")
    if not c_constraints:
        return "PROVEN_FEASIBLE", (c_ver_e1, c_ver_e2, [])

    c_unr_e_set = set(c_unr_e)
    init_n1: Dict[str, Optional[bool]] = {}
    init_n2: Dict[str, Optional[bool]] = {}
    for u in comp_nodes:
        e1_st = rec_by_id[u]["e1_question_eligibility"]
        e2_st = rec_by_id[u]["e2_question_eligibility"]
        init_n1[u] = True if e1_st == "VERIFIED" else (False if e1_st == "INELIGIBLE" else None)
        init_n2[u] = True if e2_st == "VERIFIED" else (False if e2_st == "INELIGIBLE" else None)
    for c in c_constraints:
        for u in _constraint_touched_nodes(c):
            if u not in comp_set:
                # Known ineligible / out-of-frame entries registered outside candidate set -> fixed False
                init_n1[u] = False
                init_n2[u] = False
    init_edge: Dict[Tuple[str, str], Optional[bool]] = {e: None for e in c_unr_e}

    def _eval_edge(e: Tuple[str, str], nm: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> Optional[bool]:
        if e not in c_conf_e and e not in c_unr_e_set:
            return False
        vu = nm.get(e[0], False)
        vv = nm.get(e[1], False)
        if vu is False or vv is False:
            return False
        if e in c_conf_e:
            return True if (vu is True and vv is True) else None
        ve = em.get(e, False)
        if ve is False:
            return False
        if vu is True and vv is True and ve is True:
            return True
        return None

    def _set_n1(u: str, val: bool, n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]]) -> Tuple[bool, bool]:
        changed = False
        cur = n1.get(u, False)
        if cur is not None:
            if cur is not val:
                return False, False
        else:
            n1[u] = val
            changed = True
        if val is False:
            c2 = n2.get(u, False)
            if c2 is True:
                return False, False
            if c2 is None:
                n2[u] = False
                changed = True
        return True, changed

    def _set_n2(u: str, val: bool, n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]]) -> Tuple[bool, bool]:
        changed = False
        cur = n2.get(u, False)
        if cur is not None:
            if cur is not val:
                return False, False
        else:
            n2[u] = val
            changed = True
        if val is True:
            c1 = n1.get(u, False)
            if c1 is False:
                return False, False
            if c1 is None:
                n1[u] = True
                changed = True
        return True, changed

    def _set_q(q_idx: int, u: str, val: bool, n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]]) -> Tuple[bool, bool]:
        return _set_n1(u, val, n1, n2) if q_idx == 1 else _set_n2(u, val, n1, n2)

    def _force_edge_true(q_idx: int, e: Tuple[str, str], n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> Tuple[bool, bool]:
        if e not in c_conf_e and e not in c_unr_e_set:
            return False, False
        changed = False
        ok, ch = _set_q(q_idx, e[0], True, n1, n2)
        if not ok:
            return False, False
        changed |= ch
        ok, ch = _set_q(q_idx, e[1], True, n1, n2)
        if not ok:
            return False, False
        changed |= ch
        if e in c_unr_e_set:
            cur_e = em[e]
            if cur_e is False:
                return False, False
            if cur_e is None:
                em[e] = True
                changed = True
        return True, changed

    def _force_edge_false(q_idx: int, e: Tuple[str, str], n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> Tuple[bool, bool]:
        if e not in c_conf_e and e not in c_unr_e_set:
            return True, False
        nm = n1 if q_idx == 1 else n2
        vu = nm.get(e[0], False)
        vv = nm.get(e[1], False)
        if vu is False or vv is False:
            return True, False
        if e in c_conf_e:
            if vu is True and vv is True:
                return False, False
            if vu is True and vv is None:
                return _set_q(q_idx, e[1], False, n1, n2)
            if vv is True and vu is None:
                return _set_q(q_idx, e[0], False, n1, n2)
            return True, False
        ve = em[e]
        if ve is False:
            return True, False
        if vu is True and vv is True:
            if ve is True:
                return False, False
            em[e] = False
            return True, True
        if ve is True and vu is True and vv is None:
            return _set_q(q_idx, e[1], False, n1, n2)
        if ve is True and vv is True and vu is None:
            return _set_q(q_idx, e[0], False, n1, n2)
        return True, False

    def _propagate_one(c: Dict[str, Any], q_idx: int, n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> Tuple[bool, bool]:
        nm = n1 if q_idx == 1 else n2
        changed = False
        kind = c["kind"]
        if kind == "shared_decision_group":
            has_t = False
            has_f = False
            for u in c["nodes"]:
                v = nm.get(u, False)
                if v is True:
                    has_t = True
                elif v is False:
                    has_f = True
            for e in c["edges"]:
                v = _eval_edge(e, nm, em)
                if v is True:
                    has_t = True
                elif v is False:
                    has_f = True
            if has_t and has_f:
                return False, False
            if has_t:
                for u in c["nodes"]:
                    ok, ch = _set_q(q_idx, u, True, n1, n2)
                    if not ok:
                        return False, False
                    changed |= ch
                for e in c["edges"]:
                    ok, ch = _force_edge_true(q_idx, e, n1, n2, em)
                    if not ok:
                        return False, False
                    changed |= ch
            elif has_f:
                for u in c["nodes"]:
                    ok, ch = _set_q(q_idx, u, False, n1, n2)
                    if not ok:
                        return False, False
                    changed |= ch
                for e in c["edges"]:
                    ok, ch = _force_edge_false(q_idx, e, n1, n2, em)
                    if not ok:
                        return False, False
                    changed |= ch
        elif kind in ("xor_edge_group", "at_least_one_edge_group", "mutex_edge_group"):
            trig = c["trigger_node"]
            tval = True if trig is None else nm.get(trig, False)
            if tval is False:
                return True, False
            n_true = 0
            unk_es: List[Tuple[str, str]] = []
            for e in c["edges"]:
                ev = _eval_edge(e, nm, em)
                if ev is True:
                    n_true += 1
                elif ev is None:
                    unk_es.append(e)
            viol_if_trig = False
            if kind == "xor_edge_group" and (n_true > 1 or (n_true == 0 and len(unk_es) == 0)):
                viol_if_trig = True
            elif kind == "at_least_one_edge_group" and (n_true == 0 and len(unk_es) == 0):
                viol_if_trig = True
            elif kind == "mutex_edge_group" and (n_true > 1):
                viol_if_trig = True
            if viol_if_trig:
                if tval is True:
                    return False, False
                assert trig is not None
                ok, ch = _set_q(q_idx, trig, False, n1, n2)
                if not ok:
                    return False, False
                changed |= ch
            elif tval is True:
                if kind in ("xor_edge_group", "mutex_edge_group") and n_true == 1:
                    for e in unk_es:
                        ok, ch = _force_edge_false(q_idx, e, n1, n2, em)
                        if not ok:
                            return False, False
                        changed |= ch
                if kind in ("xor_edge_group", "at_least_one_edge_group") and n_true == 0 and len(unk_es) == 1:
                    ok, ch = _force_edge_true(q_idx, unk_es[0], n1, n2, em)
                    if not ok:
                        return False, False
                    changed |= ch
        elif kind == "implication":
            v_cond = nm.get(c["if_node"], False) if c["if_node"] is not None else _eval_edge(c["if_edge"], nm, em)
            v_cons = nm.get(c["then_node"], False) if c["then_node"] is not None else _eval_edge(c["then_edge"], nm, em)
            if v_cond is True and v_cons is False:
                return False, False
            if v_cond is True and v_cons is None:
                ok, ch = (_set_q(q_idx, c["then_node"], True, n1, n2) if c["then_node"] is not None else _force_edge_true(q_idx, c["then_edge"], n1, n2, em))
                if not ok:
                    return False, False
                changed |= ch
            elif v_cons is False and v_cond is None:
                ok, ch = (_set_q(q_idx, c["if_node"], False, n1, n2) if c["if_node"] is not None else _force_edge_false(q_idx, c["if_edge"], n1, n2, em))
                if not ok:
                    return False, False
                changed |= ch
        return True, changed

    def _propagate(n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> bool:
        while True:
            changed = False
            # Enforce nesting invariants on all component nodes
            for u in comp_nodes:
                if n2[u] is True:
                    ok, ch = _set_n1(u, True, n1, n2)
                    if not ok:
                        return False
                    changed |= ch
                if n1[u] is False:
                    ok, ch = _set_n2(u, False, n1, n2)
                    if not ok:
                        return False
                    changed |= ch
            for c in c_constraints:
                sc = c.get("scope", "SHARED_GRAPH")
                q_targets = (1,) if sc in ("SHARED_GRAPH", "E1") else ((2,) if sc == "E2" else (1, 2))
                for q_idx in q_targets:
                    ok, ch = _propagate_one(c, q_idx, n1, n2, em)
                    if not ok:
                        return False
                    changed |= ch
            if not changed:
                return True

    constrained_n1: Set[str] = set()
    constrained_n2: Set[str] = set()
    constrained_edges: Set[Tuple[str, str]] = set()
    for c in c_constraints:
        sc = c.get("scope", "SHARED_GRAPH")
        touched_c = _constraint_touched_nodes(c) & comp_set
        if sc in ("SHARED_GRAPH", "E1", "BOTH_SEPARATE"):
            constrained_n1 |= {u for u in touched_c if init_n1[u] is None}
        if sc in ("E2", "BOTH_SEPARATE"):
            constrained_n2 |= {u for u in touched_c if init_n2[u] is None}
            constrained_n1 |= {u for u in touched_c if init_n1[u] is None}
        for e in (c.get("edges") or ()):
            if e in c_unr_e_set:
                constrained_edges.add(e)
        for k in ("if_edge", "then_edge"):
            if c.get(k) is not None and c[k] in c_unr_e_set:
                constrained_edges.add(c[k])

    branch_vars: List[Tuple[str, Any]] = (
        [("N1", u) for u in sorted(constrained_n1)]
        + [("N2", u) for u in sorted(constrained_n2)]
        + [("E", e) for e in sorted(constrained_edges)]
    )

    steps = 0
    budget_hit = False
    found_sol: Optional[Tuple[List[str], List[str], List[Tuple[str, str]]]] = None

    def _dfs(n1: Dict[str, Optional[bool]], n2: Dict[str, Optional[bool]], em: Dict[Tuple[str, str], Optional[bool]]) -> bool:
        nonlocal steps, budget_hit, found_sol
        steps += 1
        if steps > max_steps:
            budget_hit = True
            return False
        if not _propagate(n1, n2, em):
            return False

        pick: Optional[Tuple[str, Any]] = None
        for vkind, vkey in branch_vars:
            if vkind == "N1" and n1[vkey] is None:
                pick = (vkind, vkey); break
            if vkind == "N2" and n2[vkey] is None:
                pick = (vkind, vkey); break
            if vkind == "E" and em[vkey] is None:
                pick = (vkind, vkey); break

        if pick is None:
            act_e1 = sorted(u for u in comp_nodes if n1.get(u) is True)
            act_e2 = sorted(u for u in comp_nodes if n2.get(u) is True)
            a1_set = set(act_e1)
            act_ye = sorted(e for e in c_unr_e if em.get(e) is True and e[0] in a1_set and e[1] in a1_set)
            if _check_joint_scenario_constraints(a1_set, set(act_e2), set(act_ye), c_conf_e, c_constraints):
                found_sol = (act_e1, act_e2, act_ye)
                return True
            return False

        vkind, vkey = pick
        for val in (False, True):
            n1_c, n2_c, em_c = dict(n1), dict(n2), dict(em)
            if vkind == "N1":
                ok, _ = _set_n1(vkey, val, n1_c, n2_c)
                if not ok:
                    continue
            elif vkind == "N2":
                ok, _ = _set_n2(vkey, val, n1_c, n2_c)
                if not ok:
                    continue
            else:
                em_c[vkey] = val
            if _dfs(n1_c, n2_c, em_c):
                return True
            if budget_hit:
                return False
        return False

    if _dfs(init_n1, init_n2, init_edge):
        assert found_sol is not None
        return "PROVEN_FEASIBLE", found_sol
    if budget_hit:
        return "UNPROVEN_BUDGET_EXCEEDED", None
    return "PROVEN_INFEASIBLE", None


def _verify_joint_global_witness_invariants(
    wit: Dict[str, Any],
    *,
    question: str,
    global_ver_e1: Sequence[str],
    global_ver_e2: Sequence[str],
    all_e1_cand_set: Set[str],
    all_e2_cand_set: Set[str],
    stratum_set_q: Set[str],
    conf_edges_global: Set[Tuple[str, str]],
    unres_edges_global: Set[Tuple[str, str]],
    active_constraints: Sequence[Dict[str, Any]],
    rec_by_id: Dict[str, Dict[str, Any]],
) -> None:
    """
    Built-in replay assertion guaranteeing EVERY emitted witness carries a 100% globally feasible
    JOINT nested extension `(A_E1, A_E2, y_e)` (`A_E2 ⊆ A_E1`), satisfies ALL scoped constraints,
    and projects identically to its reported `question` stratum `G`, partition, and representatives!
    """
    g_e1 = set(wit["global_e1_active_nodes"])
    g_e2 = set(wit["global_e2_active_nodes"])
    g_edges_joint = {tuple(e) for e in wit["global_joint_active_unresolved_edges"]}
    if not set(global_ver_e1).issubset(g_e1) or not g_e1.issubset(all_e1_cand_set):
        raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_INVALID_E1_NODES", {"e1": sorted(g_e1)})
    if not set(global_ver_e2).issubset(g_e2) or not g_e2.issubset(all_e2_cand_set):
        raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_INVALID_E2_NODES", {"e2": sorted(g_e2)})
    if not g_e2.issubset(g_e1):
        raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_E2_NOT_SUBSET_E1", {"extra_e2": sorted(g_e2 - g_e1)})
    for e in g_edges_joint:
        if e not in unres_edges_global or e[0] not in g_e1 or e[1] not in g_e1:
            raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_INVALID_EDGE", {"edge": list(e)})
    if not _check_joint_scenario_constraints(g_e1, g_e2, g_edges_joint, conf_edges_global, active_constraints):
        raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_VIOLATES_CONSTRAINTS", {"witness": wit})

    g_q = g_e1 if question == "E1" else g_e2
    proj_nodes = sorted(g_q & stratum_set_q)
    proj_set = set(proj_nodes)
    adj_s: Dict[str, Set[str]] = defaultdict(set)
    for u, v in conf_edges_global:
        if u in proj_set and v in proj_set:
            adj_s[u].add(v); adj_s[v].add(u)
    proj_ue = sorted(e for e in g_edges_joint if e[0] in proj_set and e[1] in proj_set)
    for u, v in proj_ue:
        adj_s[u].add(v); adj_s[v].add(u)
    comps_s = _connected_components(proj_nodes, adj_s)
    reps_s = [_select_family_rep(c, rec_by_id)["entry_id"] for c in comps_s]
    expected_g = wit.get("G_realized") if "G_realized" in wit else wit.get("G_enrolled")
    rep_key = "representative_ids" if "representative_ids" in wit else "rep_ids"
    if expected_g != len(comps_s) or wit["projected_active_nodes"] != proj_nodes or wit[rep_key] != reps_s:
        raise Gate0ARegistryError("ERR_INTERNAL_JOINT_WITNESS_PROJECTION_MISMATCH", {"expected_g": expected_g, "replayed_g": len(comps_s)})


def _node_joint_domain(rec: Dict[str, Any]) -> List[Tuple[bool, bool]]:
    e1 = rec["e1_question_eligibility"]
    e2 = rec["e2_question_eligibility"]
    if e1 == "VERIFIED" and e2 == "VERIFIED":
        return [(True, True)]
    if e1 == "VERIFIED" and e2 == "UNRESOLVED":
        return [(True, False), (True, True)]
    if e1 == "VERIFIED" and e2 == "INELIGIBLE":
        return [(True, False)]
    if e1 == "UNRESOLVED" and e2 == "UNRESOLVED":
        return [(False, False), (True, False), (True, True)]
    if e1 == "UNRESOLVED" and e2 == "INELIGIBLE":
        return [(False, False), (True, False)]
    if e1 == "INELIGIBLE" and e2 == "INELIGIBLE":
        return [(False, False)]
    raise Gate0ARegistryError("ERR_NESTING_VIOLATION_E2_NOT_SUBSET_E1", {"entry_id": rec.get("entry_id"), "e1": e1, "e2": e2})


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
    known_out_of_frame_ids: Optional[Sequence[str]] = None,
    exact_comp_state_cap: int = EXACT_COMP_STATE_CAP,
    exact_ctrl_global_cap: int = EXACT_CTRL_GLOBAL_CAP,
    exact_feasibility_step_cap: int = EXACT_FEASIBILITY_STEP_CAP,
) -> Dict[str, Any]:
    """
    JOINT NESTED (`E2 ⊆ E1`) GLOBAL-FEASIBILITY-PROVEN PROJECTED four-denominator solver (`RC5 / v5`):
      - Validates strict `E2 ⊆ E1` eligibility nesting on every input record AND hard-rejects any
        constraint referencing an unregistered entry ID (`ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID`);
      - Solves every coupled component on the JOINT `(A_E1, A_E2, y_e)` space (`A_E2 ⊆ A_E1`) with
        explicit constraint `scope in {"SHARED_GRAPH", "E1", "E2", "BOTH_SEPARATE"}`;
      - Every emitted witness (min, max, global_feasible, control failure) carries a complete
        self-verified joint extension `(global_e1_active_nodes, global_e2_active_nodes, y_e)`!
    """
    if not isinstance(exact_comp_state_cap, int) or isinstance(exact_comp_state_cap, bool) or exact_comp_state_cap <= 0:
        raise Gate0ARegistryError("ERR_BAD_EXACT_COMP_STATE_CAP", {"exact_comp_state_cap": exact_comp_state_cap})
    if not isinstance(exact_ctrl_global_cap, int) or isinstance(exact_ctrl_global_cap, bool) or exact_ctrl_global_cap <= 0:
        raise Gate0ARegistryError("ERR_BAD_EXACT_CTRL_GLOBAL_CAP", {"exact_ctrl_global_cap": exact_ctrl_global_cap})
    if exact_comp_state_cap < exact_ctrl_global_cap:
        raise Gate0ARegistryError(
            "ERR_COMPONENT_STATE_CAP_LT_CTRL_STATE_CAP",
            {"exact_comp_state_cap": exact_comp_state_cap, "exact_ctrl_global_cap": exact_ctrl_global_cap},
        )
    if question not in ("E1", "E2"):
        raise Gate0ARegistryError("ERR_UNKNOWN_QUESTION", {"question": question})
    elig_key = "e1_question_eligibility" if question == "E1" else "e2_question_eligibility"
    ctrl_key = "loc_control_state" if question == "E1" else "scat_control_state"

    rec_by_id: Dict[str, Dict[str, Any]] = {r["entry_id"]: r for r in global_in_frame_records}
    # Validate nesting on ALL records immediately!
    for r in global_in_frame_records:
        _node_joint_domain(r)

    registered_ids: Set[str] = set(rec_by_id.keys()) | {
        str(x).strip().upper() for x in (known_out_of_frame_ids or ()) if str(x).strip()
    }
    norm_constraints = _validate_and_normalize_constraints(scenario_constraints)

    # Hard-reject any constraint referencing an UNREGISTERED entry ID (`Codex #1 §395.3` `extra.py`)!
    for c in norm_constraints:
        unk_refs = sorted(_constraint_touched_nodes(c) - registered_ids)
        if unk_refs:
            raise Gate0ARegistryError("ERR_CONSTRAINT_REFERENCES_UNREGISTERED_ENTRY_ID", {
                "question": question, "unknown_entry_ids": unk_refs, "constraint": c,
            })

    # Joint candidate universe = all E1 candidates (`E2 ⊆ E1` guarantees all E2 candidates are inside!)
    all_e1_cand_ids = sorted(eid for eid, r in rec_by_id.items() if r["e1_question_eligibility"] in ("VERIFIED", "UNRESOLVED"))
    all_e1_cand_set = set(all_e1_cand_ids)
    all_e2_cand_ids = sorted(eid for eid, r in rec_by_id.items() if r["e2_question_eligibility"] in ("VERIFIED", "UNRESOLVED"))
    all_e2_cand_set = set(all_e2_cand_ids)
    all_q_cand_set = all_e1_cand_set if question == "E1" else all_e2_cand_set

    stratum_set_q = (
        set(all_q_cand_set)
        if stratum_entry_ids is None
        else ({str(x).strip().upper() for x in stratum_entry_ids} & all_q_cand_set)
    )

    strat_ver_ids = sorted(eid for eid in stratum_set_q if rec_by_id[eid][elig_key] == "VERIFIED")
    strat_unr_ids = sorted(eid for eid in stratum_set_q if rec_by_id[eid][elig_key] == "UNRESOLVED")
    global_ver_e1 = sorted(eid for eid in all_e1_cand_ids if rec_by_id[eid]["e1_question_eligibility"] == "VERIFIED")
    global_ver_e2 = sorted(eid for eid in all_e2_cand_ids if rec_by_id[eid]["e2_question_eligibility"] == "VERIFIED")

    allowed_cp = {(str(a).upper(), str(b).upper()) for a, b in allowed_control_pairs} if allowed_control_pairs is not None else None
    forbidden_cp = {(str(a).upper(), str(b).upper()) for a, b in forbidden_control_pairs} if forbidden_control_pairs is not None else None

    conf_edges_global = _build_induced_edges_from_feature_groups(all_e1_cand_ids, confirmed_feature_groups, confirmed_pairwise_edges)
    unres_edges_global: Set[Tuple[str, str]] = set()
    for u_r, v_r in unresolved_pairwise_edges:
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in all_e1_cand_set and v in all_e1_cand_set:
            e = (min(u, v), max(u, v))
            if e not in conf_edges_global:
                unres_edges_global.add(e)

    # Check constraints touching ONLY known-ineligible entries directly (cannot silently ignore vacuous contradictions!)
    active_constraints: List[Dict[str, Any]] = []
    for c in norm_constraints:
        if _constraint_touched_nodes(c) & all_e1_cand_set:
            active_constraints.append(c)
        else:
            if not _check_joint_scenario_constraints(set(), set(), set(), set(), [c]):
                raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {
                    "question": question, "scope": "known_ineligible_constraint", "constraint": c,
                })

    # Denominators 1 & 2 (Stratum confirmed-edges-only baseline — isolated diagnostic!)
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
    confirmed_baseline_feasible = _check_joint_scenario_constraints(
        set(global_ver_e1), set(global_ver_e2), set(), conf_edges_global, active_constraints,
    )

    # Build GLOBAL coupled super-components over the JOINT E1 candidate universe!
    adj_union_g: Dict[str, Set[str]] = defaultdict(set)
    for u, v in conf_edges_global:
        adj_union_g[u].add(v); adj_union_g[v].add(u)
    for u, v in unres_edges_global:
        adj_union_g[u].add(v); adj_union_g[v].add(u)

    adj_super: Dict[str, Set[str]] = {u: set(adj_union_g.get(u, ())) for u in all_e1_cand_ids}
    for c in active_constraints:
        touched_in = sorted(_constraint_touched_nodes(c) & all_e1_cand_set)
        for i in range(len(touched_in) - 1):
            adj_super[touched_in[i]].add(touched_in[i + 1])
            adj_super[touched_in[i + 1]].add(touched_in[i])

    super_comps = _connected_components(all_e1_cand_ids, adj_super)

    g_min_total = 0
    g_max_total = 0
    exact_enrolled_bounds = True
    any_comp_feasibility_unproven = False
    unproven_feas_components: List[List[str]] = []
    comp_audits: List[Dict[str, Any]] = []
    out_of_stratum_audits: List[Dict[str, Any]] = []

    out_stratum_e1_nodes: List[str] = []
    out_stratum_e2_nodes: List[str] = []
    out_stratum_ye_edges: List[Tuple[str, str]] = []
    any_feas_e1_g: List[str] = []
    any_feas_e2_g: List[str] = []
    any_feas_ye_g: List[Tuple[str, str]] = []

    min_wit_e1_g: List[str] = []
    min_wit_e2_g: List[str] = []
    min_wit_ye_g: List[Tuple[str, str]] = []
    max_wit_e1_g: List[str] = []
    max_wit_e2_g: List[str] = []
    max_wit_ye_g: List[Tuple[str, str]] = []
    comp_reachable_G_sets: List[Optional[Set[int]]] = []

    for comp_nodes in super_comps:
        cset = set(comp_nodes)
        s_in_comp_q = sorted(cset & stratum_set_q)
        c_constraints = [c for c in active_constraints if (_constraint_touched_nodes(c) & cset)]
        c_conf_e = {e for e in conf_edges_global if e[0] in cset and e[1] in cset}
        c_unr_e = sorted(e for e in unres_edges_global if e[0] in cset and e[1] in cset)
        c_ver_e1 = [u for u in comp_nodes if rec_by_id[u]["e1_question_eligibility"] == "VERIFIED"]
        c_ver_e2 = [u for u in comp_nodes if rec_by_id[u]["e2_question_eligibility"] == "VERIFIED"]

        # Case 1: Component has ZERO target-stratum candidates for `question` -> prove >= 1 JOINT extension!
        if not s_in_comp_q:
            if not c_constraints:
                out_stratum_e1_nodes.extend(c_ver_e1)
                out_stratum_e2_nodes.extend(c_ver_e2)
                any_feas_e1_g.extend(c_ver_e1)
                any_feas_e2_g.extend(c_ver_e2)
                out_of_stratum_audits.append({
                    "global_component_nodes": comp_nodes, "n_constraints": 0,
                    "feasibility_status": "PROVEN_FEASIBLE_UNCONSTRAINED",
                    "feasible_extension_e1_nodes": sorted(c_ver_e1),
                    "feasible_extension_e2_nodes": sorted(c_ver_e2),
                    "feasible_extension_edges": [],
                })
            else:
                f_status, f_sol = _solve_component_feasibility_exact_joint(
                    comp_nodes=comp_nodes, rec_by_id=rec_by_id,
                    c_conf_e=c_conf_e, c_unr_e=c_unr_e, c_constraints=c_constraints,
                    max_steps=exact_feasibility_step_cap,
                )
                if f_status == "PROVEN_INFEASIBLE":
                    raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {
                        "question": question, "scope": "out_of_stratum_component", "component": comp_nodes,
                    })
                if f_status == "UNPROVEN_BUDGET_EXCEEDED":
                    any_comp_feasibility_unproven = True
                    exact_enrolled_bounds = False
                    unproven_feas_components.append(comp_nodes)
                    out_of_stratum_audits.append({
                        "global_component_nodes": comp_nodes, "n_constraints": len(c_constraints),
                        "feasibility_status": "UNPROVEN_BUDGET_EXCEEDED",
                    })
                else:
                    assert f_sol is not None
                    ext_e1, ext_e2, ext_ye = f_sol
                    out_stratum_e1_nodes.extend(ext_e1)
                    out_stratum_e2_nodes.extend(ext_e2)
                    out_stratum_ye_edges.extend(ext_ye)
                    any_feas_e1_g.extend(ext_e1)
                    any_feas_e2_g.extend(ext_e2)
                    any_feas_ye_g.extend(ext_ye)
                    out_of_stratum_audits.append({
                        "global_component_nodes": comp_nodes, "n_constraints": len(c_constraints),
                        "feasibility_status": "PROVEN_FEASIBLE",
                        "feasible_extension_e1_nodes": ext_e1,
                        "feasible_extension_e2_nodes": ext_e2,
                        "feasible_extension_edges": [list(e) for e in ext_ye],
                    })
            continue

        # Compute exact JOINT state space size = prod(|domain(u)|) * 2^|c_unr_e|
        node_domains = [_node_joint_domain(rec_by_id[u]) for u in comp_nodes]
        joint_state_count = 1 << len(c_unr_e)
        for dom in node_domains:
            joint_state_count *= len(dom)
            if joint_state_count > exact_comp_state_cap:
                break

        # Case 2: Exact JOINT nested enumeration on this component!
        if joint_state_count <= exact_comp_state_cap:
            c_min: Optional[int] = None
            c_max: Optional[int] = None
            reach_set: Set[int] = set()
            best_min_state: Optional[Tuple[List[str], List[str], List[Tuple[str, str]], List[str], List[Tuple[str, str]]]] = None
            best_max_state: Optional[Tuple[List[str], List[str], List[Tuple[str, str]], List[str], List[Tuple[str, str]]]] = None
            n_feasible = 0

            for mask_e in range(1 << len(c_unr_e)):
                act_ye_raw = {c_unr_e[bi] for bi in range(len(c_unr_e)) if (mask_e >> bi) & 1}
                for choice_vec in itertools.product(*node_domains):
                    act_e1_list: List[str] = []
                    act_e2_list: List[str] = []
                    for u_n, (b1, b2) in zip(comp_nodes, choice_vec):
                        if b1:
                            act_e1_list.append(u_n)
                        if b2:
                            act_e2_list.append(u_n)
                    aset_e1 = set(act_e1_list)
                    aset_e2 = set(act_e2_list)
                    act_ye = {e for e in act_ye_raw if e[0] in aset_e1 and e[1] in aset_e1}
                    if c_constraints and not _check_joint_scenario_constraints(aset_e1, aset_e2, act_ye, c_conf_e, c_constraints):
                        continue
                    n_feasible += 1
                    aset_q = aset_e1 if question == "E1" else aset_e2
                    active_s = sorted(aset_q & stratum_set_q)
                    aset_s = set(active_s)
                    adj_s: Dict[str, Set[str]] = defaultdict(set)
                    for u, v in c_conf_e:
                        if u in aset_s and v in aset_s:
                            adj_s[u].add(v); adj_s[v].add(u)
                    act_ue_s: List[Tuple[str, str]] = []
                    for u, v in act_ye:
                        if u in aset_s and v in aset_s:
                            adj_s[u].add(v); adj_s[v].add(u)
                            act_ue_s.append((u, v))
                    g_cnt = len(_connected_components(active_s, adj_s))
                    reach_set.add(g_cnt)
                    if c_min is None or g_cnt < c_min:
                        c_min = g_cnt
                        best_min_state = (sorted(act_e1_list), sorted(act_e2_list), sorted(act_ye), active_s, sorted(act_ue_s))
                    if c_max is None or g_cnt > c_max:
                        c_max = g_cnt
                        best_max_state = (sorted(act_e1_list), sorted(act_e2_list), sorted(act_ye), active_s, sorted(act_ue_s))

            if n_feasible == 0:
                raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {
                    "question": question, "scope": "in_stratum_joint_component", "component": comp_nodes,
                })
            assert c_min is not None and c_max is not None and best_min_state is not None and best_max_state is not None
            g_min_total += c_min
            g_max_total += c_max
            min_wit_e1_g.extend(best_min_state[0]); min_wit_e2_g.extend(best_min_state[1]); min_wit_ye_g.extend(best_min_state[2])
            max_wit_e1_g.extend(best_max_state[0]); max_wit_e2_g.extend(best_max_state[1]); max_wit_ye_g.extend(best_max_state[2])
            any_feas_e1_g.extend(best_min_state[0]); any_feas_e2_g.extend(best_min_state[1]); any_feas_ye_g.extend(best_min_state[2])
            comp_reachable_G_sets.append(reach_set)
            comp_audits.append({
                "stratum_nodes": s_in_comp_q, "global_component_nodes": comp_nodes,
                "n_constraints": len(c_constraints), "n_feasible_joint_scenarios": n_feasible,
                "method": "EXACT_JOINT_NESTED_GLOBAL_PROJECTION", "exact": True,
                "g_min": c_min, "g_max": c_max, "reachable_G_values": sorted(reach_set),
                "min_witness_projected_nodes": best_min_state[3],
                "min_witness_projected_edges": [list(e) for e in best_min_state[4]],
                "max_witness_projected_nodes": best_max_state[3],
                "max_witness_projected_edges": [list(e) for e in best_max_state[4]],
            })
        else:
            # Case 3: Oversized in-stratum component
            s_ver = [u for u in s_in_comp_q if rec_by_id[u][elig_key] == "VERIFIED"]
            s_unr = [u for u in s_in_comp_q if rec_by_id[u][elig_key] == "UNRESOLVED"]
            s_set_c = set(s_in_comp_q)
            s_conf_adj: Dict[str, Set[str]] = defaultdict(set)
            s_union_adj: Dict[str, Set[str]] = defaultdict(set)
            for u, v in c_conf_e:
                if u in s_set_c and v in s_set_c:
                    s_conf_adj[u].add(v); s_conf_adj[v].add(u)
                    s_union_adj[u].add(v); s_union_adj[v].add(u)
            for u, v in c_unr_e:
                if u in s_set_c and v in s_set_c:
                    s_union_adj[u].add(v); s_union_adj[v].add(u)

            sub_union = _connected_components(s_in_comp_q, s_union_adj)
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
                # Build exact nested joint extensions (A_E2 ⊆ A_E1 always holds when unconstrained!)
                if question == "E1":
                    min_e1 = sorted(set(min_nodes) | set(c_ver_e1))
                    min_e2 = sorted(c_ver_e2)
                    max_e1 = sorted(set(max_nodes) | set(c_ver_e1))
                    max_e2 = sorted(c_ver_e2)
                else:
                    min_e2 = sorted(set(min_nodes) | set(c_ver_e2))
                    min_e1 = sorted(set(c_ver_e1) | set(min_e2))
                    max_e2 = sorted(set(max_nodes) | set(c_ver_e2))
                    max_e1 = sorted(set(c_ver_e1) | set(max_e2))
                g_min_total += c_min_lb
                g_max_total += c_max_exact
                min_wit_e1_g.extend(min_e1); min_wit_e2_g.extend(min_e2); min_wit_ye_g.extend(min_edges)
                max_wit_e1_g.extend(max_e1); max_wit_e2_g.extend(max_e2)
                any_feas_e1_g.extend(min_e1); any_feas_e2_g.extend(min_e2); any_feas_ye_g.extend(min_edges)
                comp_reachable_G_sets.append({c_min_lb, c_max_exact})
                comp_audits.append({
                    "stratum_nodes": s_in_comp_q, "global_component_nodes": comp_nodes,
                    "n_u_prime": len(u_prime),
                    "method": "EXACT_STRUCTURAL_THEOREM_U_PRIME_MIS", "exact": True,
                    "g_min": c_min_lb, "g_max": c_max_exact,
                    "min_witness_projected_nodes": min_nodes,
                    "min_witness_projected_edges": [list(e) for e in min_edges],
                    "max_witness_projected_nodes": max_nodes,
                    "max_witness_projected_edges": [],
                })
            else:
                if c_constraints:
                    f_status, f_sol = _solve_component_feasibility_exact_joint(
                        comp_nodes=comp_nodes, rec_by_id=rec_by_id,
                        c_conf_e=c_conf_e, c_unr_e=c_unr_e, c_constraints=c_constraints,
                        max_steps=exact_feasibility_step_cap,
                    )
                    if f_status == "PROVEN_INFEASIBLE":
                        raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {
                            "question": question, "scope": "oversized_in_stratum_joint_component", "component": comp_nodes,
                        })
                    if f_status == "UNPROVEN_BUDGET_EXCEEDED":
                        any_comp_feasibility_unproven = True
                        unproven_feas_components.append(comp_nodes)
                    else:
                        assert f_sol is not None
                        any_feas_e1_g.extend(f_sol[0]); any_feas_e2_g.extend(f_sol[1]); any_feas_ye_g.extend(f_sol[2])
                else:
                    any_feas_e1_g.extend(c_ver_e1); any_feas_e2_g.extend(c_ver_e2)

                exact_enrolled_bounds = False
                k_cliques, clique_cert = _verifiable_clique_cover_upper_bound(u_prime, s_conf_adj, confirmed_feature_groups)
                c_max_ub = k_ver_s + k_cliques
                g_min_total += c_min_lb
                g_max_total += c_max_ub
                comp_reachable_G_sets.append(None)
                comp_audits.append({
                    "stratum_nodes": s_in_comp_q, "global_component_nodes": comp_nodes,
                    "n_u_prime": len(u_prime), "n_constraints_relaxed": len(c_constraints),
                    "method": "CONSERVATIVE_OUTER_BOUND_CLIQUE_COVER", "exact": False,
                    "g_min": c_min_lb, "g_max": c_max_ub,
                    "n_u_prime_cliques": k_cliques,
                    "u_prime_clique_cover_members": clique_cert,
                })

    global_feasibility_status = "UNPROVEN_BUDGET_EXCEEDED" if any_comp_feasibility_unproven else "PROVEN_FEASIBLE"

    def _build_and_verify_joint_wit(e1_g: List[str], e2_g: List[str], ye_g: List[Tuple[str, str]]) -> Dict[str, Any]:
        e1_sorted = sorted(set(e1_g))
        e2_sorted = sorted(set(e2_g))
        e1_set = set(e1_sorted)
        ye_sorted = sorted({e for e in ye_g if e[0] in e1_set and e[1] in e1_set})
        aq_set = e1_set if question == "E1" else set(e2_sorted)
        act_s = sorted(aq_set & stratum_set_q)
        as_set = set(act_s)
        ue_s = sorted(e for e in ye_sorted if e[0] in as_set and e[1] in as_set)
        adj_w: Dict[str, Set[str]] = defaultdict(set)
        for u, v in conf_edges_global:
            if u in as_set and v in as_set:
                adj_w[u].add(v); adj_w[v].add(u)
        for u, v in ue_s:
            adj_w[u].add(v); adj_w[v].add(u)
        comps_w = _connected_components(act_s, adj_w)
        wit = _pack_joint_witness(
            question=question, active_projected=act_s, active_edges_projected=ue_s,
            comps=comps_w, rec_by_id=rec_by_id,
            global_e1_active=e1_sorted, global_e2_active=e2_sorted, global_unr_edges=ye_sorted,
        )
        _verify_joint_global_witness_invariants(
            wit, question=question, global_ver_e1=global_ver_e1, global_ver_e2=global_ver_e2,
            all_e1_cand_set=all_e1_cand_set, all_e2_cand_set=all_e2_cand_set,
            stratum_set_q=stratum_set_q, conf_edges_global=conf_edges_global,
            unres_edges_global=unres_edges_global, active_constraints=active_constraints, rec_by_id=rec_by_id,
        )
        return wit

    if global_feasibility_status == "PROVEN_FEASIBLE":
        global_feasible_witness: Optional[Dict[str, Any]] = _build_and_verify_joint_wit(any_feas_e1_g, any_feas_e2_g, any_feas_ye_g)
        if exact_enrolled_bounds:
            min_witness_obj: Optional[Dict[str, Any]] = _build_and_verify_joint_wit(
                min_wit_e1_g + out_stratum_e1_nodes, min_wit_e2_g + out_stratum_e2_nodes, min_wit_ye_g + out_stratum_ye_edges,
            )
            max_witness_obj: Optional[Dict[str, Any]] = _build_and_verify_joint_wit(
                max_wit_e1_g + out_stratum_e1_nodes, max_wit_e2_g + out_stratum_e2_nodes, max_wit_ye_g + out_stratum_ye_edges,
            )
        else:
            min_witness_obj = None
            max_witness_obj = None
    else:
        global_feasible_witness = None
        min_witness_obj = None
        max_witness_obj = None
        exact_enrolled_bounds = False

    proven_reachable_Gs: Set[int] = set()
    if exact_enrolled_bounds and global_feasibility_status == "PROVEN_FEASIBLE":
        acc_g: Set[int] = {0}
        for rs in comp_reachable_G_sets:
            assert rs is not None
            acc_g = {a + b for a in acc_g for b in rs}
        proven_reachable_Gs = acc_g

    # Denominator 4: Global `G_controlled` over JOINT globally FEASIBLE scenarios ONLY!
    rel_nodes_list: List[str] = []
    rel_nodes: Set[str] = set()
    for comp_nodes in super_comps:
        if set(comp_nodes) & stratum_set_q:
            rel_nodes |= set(comp_nodes)
    rel_nodes_list = sorted(rel_nodes)
    rel_conf_e = {e for e in conf_edges_global if e[0] in rel_nodes and e[1] in rel_nodes}
    rel_unr_e = sorted(e for e in unres_edges_global if e[0] in rel_nodes and e[1] in rel_nodes)
    rel_constraints = [c for c in active_constraints if (_constraint_touched_nodes(c) & rel_nodes)]

    rel_domains = [_node_joint_domain(rec_by_id[u]) for u in rel_nodes_list]
    ctrl_joint_states = 1 << len(rel_unr_e)
    for dom in rel_domains:
        ctrl_joint_states *= len(dom)
        if ctrl_joint_states > exact_ctrl_global_cap:
            break

    proven_uncontrollable_witness: Optional[Dict[str, Any]] = None
    unknown_control_witness: Optional[Dict[str, Any]] = None
    any_scenario_has_unknown_ctrl: Optional[bool] = False
    any_scenario_has_illegal_ctrl: Optional[bool] = False

    if global_feasibility_status != "PROVEN_FEASIBLE":
        exact_ctrl_enum = False
        g_ctrl_min = 0
        g_ctrl_max = g_max_total
        all_scenarios_globally_controllable: Optional[bool] = None
        any_scenario_has_unknown_ctrl = None
        any_scenario_has_illegal_ctrl = None
        ctrl_bounds_kind = "UNPROVEN_GLOBAL_FEASIBILITY_BUDGET_EXCEEDED"
    elif ctrl_joint_states <= exact_ctrl_global_cap:
        exact_ctrl_enum = True
        g_ctrl_min_opt: Optional[int] = None
        g_ctrl_max_opt: Optional[int] = None
        all_scenarios_globally_controllable = True
        n_global_feasible = 0
        for mask_e in range(1 << len(rel_unr_e)):
            act_ye_raw = {rel_unr_e[bi] for bi in range(len(rel_unr_e)) if (mask_e >> bi) & 1}
            for choice_vec in itertools.product(*rel_domains):
                act_e1_rel: List[str] = []
                act_e2_rel: List[str] = []
                for u_n, (b1, b2) in zip(rel_nodes_list, choice_vec):
                    if b1:
                        act_e1_rel.append(u_n)
                    if b2:
                        act_e2_rel.append(u_n)
                aset_e1_rel = set(act_e1_rel)
                aset_e2_rel = set(act_e2_rel)
                act_ye_rel = {e for e in act_ye_raw if e[0] in aset_e1_rel and e[1] in aset_e1_rel}
                if rel_constraints and not _check_joint_scenario_constraints(aset_e1_rel, aset_e2_rel, act_ye_rel, rel_conf_e, rel_constraints):
                    continue
                scen_idx = n_global_feasible
                n_global_feasible += 1
                aset_q_rel = aset_e1_rel if question == "E1" else aset_e2_rel
                active_s = sorted(aset_q_rel & stratum_set_q)
                aset_s = set(active_s)
                adj_s: Dict[str, Set[str]] = defaultdict(set)
                for u, v in rel_conf_e:
                    if u in aset_s and v in aset_s:
                        adj_s[u].add(v); adj_s[v].add(u)
                act_ue_s: List[Tuple[str, str]] = []
                for u, v in act_ye_rel:
                    if u in aset_s and v in aset_s:
                        adj_s[u].add(v); adj_s[v].add(u)
                        act_ue_s.append((u, v))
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
                    full_e1 = sorted(set(act_e1_rel) | set(out_stratum_e1_nodes))
                    full_e2 = sorted(set(act_e2_rel) | set(out_stratum_e2_nodes))
                    full_ye = sorted(set(act_ye_rel) | set(out_stratum_ye_edges))
                    full_e2_set = set(full_e2)
                    full_ye_q = full_ye if question == "E1" else sorted(e for e in full_ye if e[0] in full_e2_set and e[1] in full_e2_set)
                    wit_payload = {
                        "scenario_index": scen_idx,
                        "G_enrolled": g_e, "G_controlled": gc,
                        "max_bipartite_directed_matching_edges": ce["max_bipartite_directed_matching_edges"],
                        "max_closed_derangeable_subset_size": ce["max_closed_derangeable_subset_size"],
                        "has_unknown_control_status": ce["has_unknown_control_status"],
                        "has_verified_illegal_control": ce["has_verified_illegal_control"],
                        "projected_active_nodes": active_s,
                        "projected_active_unresolved_edges": [list(e) for e in sorted(act_ue_s)],
                        "family_partition": [list(c) for c in comps],
                        "rep_ids": [r["entry_id"] for r in reps],
                        "global_active_nodes": (full_e1 if question == "E1" else full_e2),
                        "global_e1_active_nodes": full_e1,
                        "global_e2_active_nodes": full_e2,
                        "global_active_unresolved_edges": [list(e) for e in full_ye_q],
                        "global_joint_active_unresolved_edges": [list(e) for e in full_ye],
                    }
                    if ce["has_unknown_control_status"]:
                        if unknown_control_witness is None:
                            _verify_joint_global_witness_invariants(
                                wit_payload, question=question, global_ver_e1=global_ver_e1, global_ver_e2=global_ver_e2,
                                all_e1_cand_set=all_e1_cand_set, all_e2_cand_set=all_e2_cand_set,
                                stratum_set_q=stratum_set_q, conf_edges_global=conf_edges_global,
                                unres_edges_global=unres_edges_global, active_constraints=active_constraints, rec_by_id=rec_by_id,
                            )
                            unknown_control_witness = wit_payload
                    else:
                        if proven_uncontrollable_witness is None:
                            _verify_joint_global_witness_invariants(
                                wit_payload, question=question, global_ver_e1=global_ver_e1, global_ver_e2=global_ver_e2,
                                all_e1_cand_set=all_e1_cand_set, all_e2_cand_set=all_e2_cand_set,
                                stratum_set_q=stratum_set_q, conf_edges_global=conf_edges_global,
                                unres_edges_global=unres_edges_global, active_constraints=active_constraints, rec_by_id=rec_by_id,
                            )
                            proven_uncontrollable_witness = wit_payload
                if g_ctrl_min_opt is None or gc < g_ctrl_min_opt:
                    g_ctrl_min_opt = gc
                if g_ctrl_max_opt is None or gc > g_ctrl_max_opt:
                    g_ctrl_max_opt = gc
        if n_global_feasible == 0:
            raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIO_CONSTRAINTS", {"question": question, "scope": "joint_control_enum"})
        assert g_ctrl_min_opt is not None and g_ctrl_max_opt is not None
        g_ctrl_min, g_ctrl_max = g_ctrl_min_opt, g_ctrl_max_opt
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
        any_scenario_has_unknown_ctrl = None
        any_scenario_has_illegal_ctrl = None
        ctrl_bounds_kind = "CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED"

    if n_verified_entries >= 1 and exact_enrolled_bounds and global_feasibility_status == "PROVEN_FEASIBLE" and g_min_total < 1:
        raise Gate0ARegistryError("ERR_INTERNAL_EXACT_G_MIN_LT_1_WITH_VERIFIED_ENTRY", {"n_verified": n_verified_entries, "g_min": g_min_total})

    enrolled_bounds_kind = (
        "UNPROVEN_GLOBAL_FEASIBILITY_BUDGET_EXCEEDED"
        if global_feasibility_status != "PROVEN_FEASIBLE"
        else ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_enrolled_bounds else "CONSERVATIVE_OUTER_BOUND")
    )

    return {
        "question": question,
        "joint_nested_feasibility_verified": (global_feasibility_status == "PROVEN_FEASIBLE"),
        "global_feasibility_status": global_feasibility_status,
        "unproven_feasibility_components": unproven_feas_components,
        "global_feasible_witness": global_feasible_witness,
        "out_of_stratum_component_audits": out_of_stratum_audits,
        "N_verified_entries": n_verified_entries,
        "G_verified": g_verified,
        "confirmed_baseline_scenario_feasible": confirmed_baseline_feasible,
        "confirmed_baseline_control_diagnostic": {
            "confirmed_baseline_scenario_feasible": confirmed_baseline_feasible,
            "G_verified": g_verified,
            "G_controlled_verified": g_ctrl_verified,
            "global_derangement_feasible": ver_ctrl_eval["global_derangement_feasible"],
            "has_unknown_control_status": ver_ctrl_eval["has_unknown_control_status"],
            "has_verified_illegal_control": ver_ctrl_eval["has_verified_illegal_control"],
            "note": "Diagnostic for confirmed-edges-only baseline only; isolated from compatible-scenario flags when baseline is infeasible.",
        },
        "G_min": g_min_total,
        "G_max": g_max_total,
        "enrolled_bounds_kind": enrolled_bounds_kind,
        "proven_reachable_G_values": (sorted(proven_reachable_Gs) if (exact_enrolled_bounds and global_feasibility_status == "PROVEN_FEASIBLE") else None),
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
        "separate_denominator_note": "G_controlled is evaluated on verified legal edges via exact bipartite matching over joint nested (E2 ⊆ E1) feasible scenarios and reported separately; global derangement infeasibility NEVER collapses enrolled G_verified or exact enrolled G_min to 0.",
    }


# ============================================================================
# Deterministic Pre-Locked Routing With Strict Feasibility Credential Guard (`v5`)
# ============================================================================

def validate_conditional_independence_attestation(
    attestation: Optional[Dict[str, Any]],
    *,
    stratum_name: str,
) -> Tuple[bool, str]:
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


def _validate_witness_self_consistency(
    w: Any,
    *,
    question: str,
    label: str,
    expected_g_exact: Optional[int] = None,
    g_lo: Optional[int] = None,
    g_hi: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Verify internal structural consistency of a witness dict attached to `denom_report` (`Codex #2 §235`):
      - Valid `global_e1_active_nodes` & `global_e2_active_nodes` (lists of unique strings) with `E2 ⊆ E1`;
      - Valid `projected_active_nodes` subset of the corresponding question's global active nodes;
      - Valid `family_partition` forming an exact disjoint partition of `projected_active_nodes` (non-empty families);
      - Valid `representative_ids` (`len == len(family_partition)`, each `rep[i] in family_partition[i]`);
      - Exact `G_realized == len(family_partition) == len(representative_ids)`;
      - Range check `g_lo <= G_realized <= g_hi` (and exact equality `G_realized == expected_g_exact` when specified)!
    """
    if not isinstance(w, dict):
        return False, f"{label}_NOT_DICT"
    g_e1 = w.get("global_e1_active_nodes")
    g_e2 = w.get("global_e2_active_nodes")
    proj = w.get("projected_active_nodes")
    fp = w.get("family_partition")
    reps = w.get("representative_ids")
    g_real = w.get("G_realized")
    if not isinstance(g_real, int) or isinstance(g_real, bool) or g_real < 0:
        return False, f"{label}_BAD_G_REALIZED:{g_real!r}"
    for fname, lst in (("global_e1_active_nodes", g_e1), ("global_e2_active_nodes", g_e2), ("projected_active_nodes", proj), ("representative_ids", reps)):
        if not isinstance(lst, list) or not all(isinstance(x, str) and x.strip() for x in lst):
            return False, f"{label}_BAD_LIST:{fname}"
        if len(set(lst)) != len(lst):
            return False, f"{label}_DUPLICATE_ENTRIES:{fname}"
    e1_set, e2_set, proj_set = set(g_e1), set(g_e2), set(proj)
    if not e2_set.issubset(e1_set):
        return False, f"{label}_VIOLATES_E2_SUBSET_E1"
    q_glob_set = e1_set if question == "E1" else e2_set
    if not proj_set.issubset(q_glob_set):
        return False, f"{label}_PROJECTED_NODES_NOT_SUBSET_OF_{question}_GLOBAL"
    if "global_active_nodes" in w:
        ga = w.get("global_active_nodes")
        if not isinstance(ga, list) or set(ga) != q_glob_set or len(ga) != len(q_glob_set):
            return False, f"{label}_GLOBAL_ACTIVE_NODES_MISMATCH_{question}"
    if not isinstance(fp, list):
        return False, f"{label}_FAMILY_PARTITION_NOT_LIST"
    flat_fp: List[str] = []
    for fam in fp:
        if not isinstance(fam, list) or len(fam) == 0 or not all(isinstance(x, str) and x.strip() for x in fam):
            return False, f"{label}_BAD_FAMILY_BUCKET"
        flat_fp.extend(fam)
    if len(flat_fp) != len(set(flat_fp)) or set(flat_fp) != proj_set:
        return False, f"{label}_FAMILY_PARTITION_MISMATCH_PROJECTED_NODES"
    if len(reps) != len(fp) or any(reps[i] not in set(fp[i]) for i in range(len(fp))):
        return False, f"{label}_REPRESENTATIVES_MISMATCH_PARTITION"
    if g_real != len(fp):
        return False, f"{label}_G_REALIZED_MISMATCH_PARTITION_LEN:{g_real}!={len(fp)}"
    if g_lo is not None and g_hi is not None and not (g_lo <= g_real <= g_hi):
        return False, f"{label}_G_REALIZED_OUTSIDE_BOUNDS:{g_real}_NOT_IN_[{g_lo},{g_hi}]"
    if expected_g_exact is not None and g_real != expected_g_exact:
        return False, f"{label}_G_REALIZED_MISMATCH_EXTREMUM:{g_real}!={expected_g_exact}"
    return True, "OK"


def _has_valid_joint_feasibility_credentials(
    denom_report: Dict[str, Any],
    *,
    G_min: int,
    G_max: int,
    G_ctrl_min: int,
    G_ctrl_max: int,
    all_ctrl: Optional[bool],
    exact_enr: bool,
) -> Tuple[bool, str]:
    """
    Strict self-consistent credential guard (`Codex #2 §233 #3, §235`):
      - Rejects missing/unproven `global_feasibility_status` or `joint_nested_feasibility_verified != True`;
      - Verifies structural self-consistency of `global_feasible_witness` (and BOTH `enrolled_min_witness`
        & `enrolled_max_witness` plus `proven_reachable_G_values` whenever `exact_enr == True`):
        `G_min <= G_realized <= G_max`, disjoint `family_partition == projected_active_nodes`,
        `len(representative_ids) == len(family_partition) == G_realized`, `E2 ⊆ E1`;
      - When `all_ctrl is True`, enforces `G_ctrl_min == G_min` and `G_ctrl_max == G_max` (and `1` not
        reachable when `exact_enr` holds, since a single family cannot derange)!
    """
    question = denom_report.get("question")
    if question not in ("E1", "E2"):
        return False, f"INVALID_OR_MISSING_QUESTION:{question!r}"
    gfs = denom_report.get("global_feasibility_status")
    if gfs != "PROVEN_FEASIBLE":
        return False, f"MISSING_OR_UNPROVEN_GLOBAL_FEASIBILITY_STATUS:{gfs!r}"
    if denom_report.get("joint_nested_feasibility_verified") is not True:
        return False, "JOINT_NESTED_FEASIBILITY_NOT_VERIFIED"

    gw_ok, gw_err = _validate_witness_self_consistency(
        denom_report.get("global_feasible_witness"), question=question, label="GLOBAL_FEASIBLE_WITNESS",
        g_lo=G_min, g_hi=G_max,
    )
    if not gw_ok:
        return False, gw_err

    if exact_enr:
        min_ok, min_err = _validate_witness_self_consistency(
            denom_report.get("enrolled_min_witness"), question=question, label="ENROLLED_MIN_WITNESS",
            expected_g_exact=G_min, g_lo=G_min, g_hi=G_max,
        )
        if not min_ok:
            return False, min_err
        max_ok, max_err = _validate_witness_self_consistency(
            denom_report.get("enrolled_max_witness"), question=question, label="ENROLLED_MAX_WITNESS",
            expected_g_exact=G_max, g_lo=G_min, g_hi=G_max,
        )
        if not max_ok:
            return False, max_err
        reach = denom_report.get("proven_reachable_G_values")
        if (
            not isinstance(reach, list) or len(reach) == 0
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in reach)
            or min(reach) != G_min or max(reach) != G_max
            or denom_report["global_feasible_witness"]["G_realized"] not in set(reach)
        ):
            return False, "INCONSISTENT_PROVEN_REACHABLE_G_VALUES"

    # Full control-flag & control-witness consistency checks (`Codex #1 §399.2`)
    reach_set: Optional[Set[int]] = (
        set(denom_report["proven_reachable_G_values"])
        if exact_enr and isinstance(denom_report.get("proven_reachable_G_values"), list)
        else None
    )
    exact_ctrl_done = denom_report.get("exact_ctrl_enumeration_completed")
    ctrl_kind = denom_report.get("controlled_bounds_kind")
    any_unk = denom_report.get("any_scenario_has_unknown_control_status")
    any_ill = denom_report.get("any_scenario_has_verified_illegal_control")
    p_unc = denom_report.get("proven_uncontrollable_witness")
    u_unc = denom_report.get("unknown_control_witness")

    if not isinstance(exact_ctrl_done, bool):
        return False, f"MISSING_OR_BAD_EXACT_CTRL_ENUMERATION_COMPLETED:{exact_ctrl_done!r}"
    if exact_ctrl_done:
        if not isinstance(any_unk, bool) or not isinstance(any_ill, bool):
            return False, "MISSING_OR_NONBOOL_CTRL_FLAGS_WITH_EXACT_CTRL_ENUM"
    else:
        if all_ctrl is not None:
            return False, f"INCONSISTENT_ALL_CTRL_WITH_INCOMPLETE_CTRL_ENUM:all_ctrl={all_ctrl!r}"
        if ctrl_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA":
            return False, "INCONSISTENT_CTRL_KIND_EXACT_WITH_INCOMPLETE_CTRL_ENUM"
        if any_unk is not None and not isinstance(any_unk, bool):
            return False, "BAD_ANY_UNK_TYPE"
        if any_ill is not None and not isinstance(any_ill, bool):
            return False, "BAD_ANY_ILL_TYPE"

    if ctrl_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA":
        if (not exact_ctrl_done) or (any_unk is not False):
            return False, f"INCONSISTENT_EXACT_CTRL_KIND:exact_done={exact_ctrl_done},any_unk={any_unk!r}"

    if all_ctrl is True:
        if not exact_ctrl_done:
            return False, "INCONSISTENT_ALL_CTRL_TRUE_WITHOUT_EXACT_ENUM"
        if p_unc is not None or u_unc is not None:
            return False, "INCONSISTENT_ALL_CTRL_TRUE_WITH_NONNULL_CONTROL_WITNESS"
        if any_unk is not False or any_ill is not False:
            return False, f"INCONSISTENT_ALL_CTRL_TRUE_WITH_UNKNOWN_OR_ILLEGAL:unk={any_unk!r},ill={any_ill!r}"
        if exact_enr and (G_ctrl_min != G_min or G_ctrl_max != G_max):
            return False, f"INCONSISTENT_ALL_CTRL_BOUNDS:G=[{G_min},{G_max}],G_ctrl=[{G_ctrl_min},{G_ctrl_max}]"
        if (not exact_enr) and (G_ctrl_min < G_min or G_ctrl_max > G_max):
            return False, f"INCONSISTENT_ALL_CTRL_OUTER_BOUNDS:G=[{G_min},{G_max}],G_ctrl=[{G_ctrl_min},{G_ctrl_max}]"
        if reach_set is not None and 1 in reach_set:
            return False, "INCONSISTENT_ALL_CTRL_WITH_REACHABLE_G_EQ_1"
    elif all_ctrl is False:
        if not exact_ctrl_done:
            return False, "INCONSISTENT_ALL_CTRL_FALSE_WITHOUT_EXACT_ENUM"
        if G_max == 0:
            return False, "INCONSISTENT_ALL_CTRL_FALSE_WITH_G_MAX_ZERO"
        if p_unc is None and u_unc is None:
            return False, "INCONSISTENT_ALL_CTRL_FALSE_WITHOUT_ANY_CONTROL_WITNESS"
        if G_ctrl_min != 0:
            return False, f"INCONSISTENT_ALL_CTRL_FALSE_WITH_NONZERO_G_CTRL_MIN:{G_ctrl_min}"

    # Validate any attached control witness (`proven_uncontrollable_witness` / `unknown_control_witness`)
    def _check_ctrl_wit(cw: Any, *, is_unknown_kind: bool, label: str) -> Tuple[bool, str]:
        if not isinstance(cw, dict):
            return False, f"{label}_NOT_DICT"
        g_enr = cw.get("G_enrolled")
        g_ctl = cw.get("G_controlled")
        if not isinstance(g_enr, int) or isinstance(g_enr, bool) or g_enr < 1:
            return False, f"{label}_BAD_G_ENROLLED:{g_enr!r}"
        if not isinstance(g_ctl, int) or isinstance(g_ctl, bool) or g_ctl != 0:
            return False, f"{label}_BAD_G_CONTROLLED_MUST_BE_ZERO:{g_ctl!r}"
        if not (G_min <= g_enr <= G_max):
            return False, f"{label}_G_ENROLLED_OUTSIDE_BOUNDS:{g_enr}_NOT_IN_[{G_min},{G_max}]"
        if reach_set is not None and g_enr not in reach_set:
            return False, f"{label}_G_ENROLLED_NOT_IN_REACHABLE_SET:{g_enr}"
        if not (G_ctrl_min <= g_ctl <= G_ctrl_max):
            return False, f"{label}_G_CONTROLLED_OUTSIDE_CTRL_BOUNDS:{g_ctl}_NOT_IN_[{G_ctrl_min},{G_ctrl_max}]"
        cw_unk = cw.get("has_unknown_control_status")
        cw_ill = cw.get("has_verified_illegal_control")
        if not isinstance(cw_unk, bool) or not isinstance(cw_ill, bool):
            return False, f"{label}_BAD_CTRL_STATUS_BOOLS"
        if is_unknown_kind:
            if not cw_unk:
                return False, f"{label}_EXPECTED_UNKNOWN_TRUE"
            if any_unk is not True:
                return False, f"{label}_CONTRADICTS_OUTER_ANY_UNK_FALSE"
        else:
            if cw_unk:
                return False, f"{label}_PROVEN_UNCONTROLLABLE_CANNOT_HAVE_UNKNOWN_TRUE"
        if cw_ill and any_ill is not True:
            return False, f"{label}_HAS_ILLEGAL_TRUE_CONTRADICTS_OUTER_ANY_ILL_FALSE"
        adapted = {
            "G_realized": g_enr,
            "global_e1_active_nodes": cw.get("global_e1_active_nodes"),
            "global_e2_active_nodes": cw.get("global_e2_active_nodes"),
            "projected_active_nodes": cw.get("projected_active_nodes"),
            "family_partition": cw.get("family_partition"),
            "representative_ids": cw.get("rep_ids"),
        }
        if "global_active_nodes" in cw:
            adapted["global_active_nodes"] = cw.get("global_active_nodes")
        return _validate_witness_self_consistency(adapted, question=question, label=label, g_lo=G_min, g_hi=G_max)

    if p_unc is not None:
        ok_p, err_p = _check_ctrl_wit(p_unc, is_unknown_kind=False, label="PROVEN_UNCONTROLLABLE_WITNESS")
        if not ok_p:
            return False, err_p
    if u_unc is not None:
        ok_u, err_u = _check_ctrl_wit(u_unc, is_unknown_kind=True, label="UNKNOWN_CONTROL_WITNESS")
        if not ok_u:
            return False, err_u

    return True, "PROVEN_JOINT_FEASIBLE_WITH_VERIFIED_SELF_CONSISTENT_WITNESSES"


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

    all_ctrl = denom_report.get("all_compatible_scenarios_globally_controllable")
    if all_ctrl is not None:
        _strict_bool(all_ctrl, "all_compatible_scenarios_globally_controllable")
    exact_enr = (denom_report.get("enrolled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")
    exact_ctrl = (denom_report.get("controlled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")
    feas_ok, feas_reason = _has_valid_joint_feasibility_credentials(
        denom_report,
        G_min=G_min, G_max=G_max, G_ctrl_min=G_ctrl_min, G_ctrl_max=G_ctrl_max,
        all_ctrl=all_ctrl, exact_enr=exact_enr,
    )
    glob_wit = denom_report.get("global_feasible_witness") if feas_ok else None
    ci_ok, ci_msg = validate_conditional_independence_attestation(conditional_independence_attestation, stratum_name=stratum_name)

    cov_and_feas_ok = bool(frame_retrieval_complete and auxiliary_retrieval_complete and conflict_graph_complete and feas_ok)
    bounds_and_ctrl_exact = bool(exact_enr and exact_ctrl)
    cond_only = not (cov_and_feas_ok and bounds_and_ctrl_exact)
    if not cov_and_feas_ok:
        cond_note = "Observed counts are strictly conditional on available graph, retrieval coverage, and joint feasibility credentials; CANNOT be interpreted as exact target-population bounds."
    elif not bounds_and_ctrl_exact:
        cond_note = "Coverage and joint feasibility are complete, but enrolled bounds are conservative outer bounds and/or control enumeration is incomplete/unknown; read bounds_kind and unproven_reasons before interpreting extrema."
    else:
        cond_note = "Complete verified frame, auxiliary, conflict-graph coverage, joint nested feasibility, and exact enrolled/control extrema within queried scope."

    base_meta = {
        "question": denom_report["question"],
        "stratum_name": stratum_name,
        "confirmatory_real_data_promoted": False,
        "downstream_status": "UNEXECUTED",
        "coverage_and_feasibility_complete": cov_and_feas_ok,
        "bounds_and_control_exact": bounds_and_ctrl_exact,
        "observed_counts_conditional_only": cond_only,
        "observed_counts_disclosure_note": cond_note,
    }

    # Priority 1: Frame completeness
    if not frame_retrieval_complete:
        return {
            **base_meta,
            "routing_decision": "STOP_COVERAGE_INCOMPLETE_FRAME",
            "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
            "reason": "Frame retrieval, framework-source count/key reconciliation, or entry BA1/metadata parsing is incomplete; cannot establish upper bound or claim EMPTY_REAL_ESTIMAND.",
            "power_audit": None,
        }

    # Priority 1.5: Joint nested global feasibility credential gate (`#1 §395.3`, `#2 §233 #3`)
    if not feas_ok:
        return {
            **base_meta,
            "routing_decision": "STOP_CONFIRMATORY_UNPROVEN_GLOBAL_FEASIBILITY",
            "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
            "unproven_reasons": [feas_reason],
            "reason": f"Joint nested global feasibility credentials incomplete or unproven ({feas_reason}); conservatively stops without claiming exact bounds, ELIGIBLE, PROVEN_FAIL_EXACT_WITNESS, or EMPTY.",
            "power_audit": None,
        }

    # Priority 2: Empty cohort
    if G_max == 0:
        if not auxiliary_retrieval_complete:
            return {
                **base_meta,
                "routing_decision": "STOP_COVERAGE_INCOMPLETE_AUXILIARY",
                "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
                "reason": "Auxiliary retrieval or per-entry completeness is incomplete/contradictory; G_max == 0 cannot be interpreted as EMPTY_REAL_ESTIMAND.",
                "power_audit": None,
            }
        return {
            **base_meta,
            "routing_decision": "EMPTY_REAL_ESTIMAND",
            "stop_category": "PROVEN_EMPTY_WITHIN_QUERIED_SCOPE",
            "reason": "Frame and auxiliary retrieval verified complete, joint nested feasibility proven with witness, and exact G_max == 0 within queried scope.",
            "power_audit": None,
        }

    # Priority 3: Low-G stop BEFORE expensive power calculation
    if G_min < 6:
        if exact_enr and auxiliary_retrieval_complete and conflict_graph_complete:
            return {
                **base_meta,
                "routing_decision": "STOP_CONFIRMATORY_PROVEN_G_LT_6",
                "stop_category": "PROVEN_FAIL_EXACT_WITNESS",
                "reason": f"Exact reachable joint-nested scenario witness has G_min={G_min} < 6 (G_max={G_max}); stops confirmatory promotion prior to power sweep.",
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
            **base_meta,
            "routing_decision": "STOP_CONFIRMATORY_UNPROVEN_G_MIN_LT_6",
            "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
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
            **base_meta,
            "routing_decision": "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION",
            "stop_category": "ELIGIBLE_REQUIRES_SEPARATE_PRELOCK",
            "conditional_independence_status": ci_msg,
            "reason": (
                f"Complete frame/auxiliary/conflict-graph coverage, joint nested feasibility proven, exact scenario "
                f"extrema G in [{G_min}, {G_max}], every integer G proven >=80% power on q in [0.20, 0.50] under "
                f"BOTH complete-pair and 5% stress, every feasible scenario globally controllable (G_controlled == G >= 6), "
                f"and conditional independence attested ({ci_msg}). Separate pre-lock & dual-Codex authorization still required."
            ),
            "power_audit": power_audit,
        }

    unproven_reasons: List[str] = []
    proven_fail_reasons: List[str] = []
    conditional_universal_notes: List[str] = []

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

    pf_set = set(power_audit["proven_fail_G_list"])
    span = G_max - G_min + 1
    reach_list = denom_report.get("proven_reachable_G_values")
    if auxiliary_retrieval_complete and conflict_graph_complete and power_audit["evaluation_complete"] and len(pf_set) == span:
        assert glob_wit is not None
        proven_fail_reasons.append(
            f"ALL_G_IN_RANGE_PROVEN_UNDERPOWERED:[{G_min},{G_max}];EXISTENCE_WITNESS_G={glob_wit['G_realized']}"
        )
    elif auxiliary_retrieval_complete and conflict_graph_complete and exact_enr and isinstance(reach_list, list):
        reach_fail = sorted(set(reach_list) & pf_set)
        if reach_fail:
            proven_fail_reasons.append(f"REACHABLE_SCENARIO_PROVEN_UNDERPOWERED:G={reach_fail[:10]}")
        elif pf_set:
            unproven_reasons.append(f"UNREACHABLE_OR_UNPROVEN_G_FAILS_POWER:G={sorted(pf_set)[:10]}")
    elif pf_set:
        unproven_reasons.append(f"POWER_FAIL_UNDER_INCOMPLETE_COVERAGE_OR_OUTER_BOUND:G={sorted(pf_set)[:10]}")

    p_unc = denom_report.get("proven_uncontrollable_witness")
    u_unc = denom_report.get("unknown_control_witness")
    if p_unc is not None and auxiliary_retrieval_complete and conflict_graph_complete:
        proven_fail_reasons.append(
            f"REACHABLE_SCENARIO_PROVEN_GLOBALLY_UNCONTROLLABLE:G={p_unc.get('G_enrolled')},"
            f"scenario_index={p_unc.get('scenario_index')},"
            f"max_edges={p_unc.get('max_bipartite_directed_matching_edges')},"
            f"max_closed={p_unc.get('max_closed_derangeable_subset_size')}"
        )
    if u_unc is not None or denom_report.get("any_scenario_has_unknown_control_status") is True:
        unproven_reasons.append("CONTROL_STATUS_OR_CLUSTER_UNKNOWN_IN_FEASIBLE_SCENARIO")
    if not denom_report.get("exact_ctrl_enumeration_completed", True) or all_ctrl is None:
        unproven_reasons.append("GLOBAL_CONTROL_CAP_EXCEEDED_UNPROVEN")

    if not ci_ok:
        unproven_reasons.append(ci_msg)

    if proven_fail_reasons:
        return {
            **base_meta,
            "routing_decision": "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE",
            "stop_category": "PROVEN_FAIL_EXACT_WITNESS",
            "proven_fail_reasons": proven_fail_reasons,
            "unproven_reasons": unproven_reasons,
            "conditional_universal_notes": conditional_universal_notes,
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
        **base_meta,
        "routing_decision": dec,
        "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
        "proven_fail_reasons": [],
        "unproven_reasons": unproven_reasons,
        "conditional_universal_notes": conditional_universal_notes,
        "reason": "; ".join(unproven_reasons) if unproven_reasons else "CONSERVATIVE_STOP",
        "power_audit": power_audit,
    }

