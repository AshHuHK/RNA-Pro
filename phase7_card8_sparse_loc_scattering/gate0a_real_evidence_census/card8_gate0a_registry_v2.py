#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC2 / v2`) Shared Real-Evidence Registry,
Same-Evidence Adjudication Merger, Feature-Preserving Conflict-Graph Solver,
Exact/Clique-Cover `[G_min, G_max]`, General Bipartite Matching `G_controlled`,
& Proven-Fail vs. Unproven Deterministic Routing Engine (`card8_gate0a_registry_v2.py`).

Closes 100% of Codex #1 (§389.3.1–5, §389.4.1, §389.4.4) and Codex #2 (§227 #1, #2, #4, #5, #6):
  1. **Zero Missing-As-Absent Collapse**: Requires explicit per-entry/per-modality retrieval
     completeness (`COMPLETE_RETRIEVED` vs `INCOMPLETE_OR_NOT_QUERIED`). Missing/incomplete
     auxiliary retrieval NEVER drops a modality to `absent` (retains `unresolved` with explicit
     `RETRIEVAL_INCOMPLETE` tag!).
  2. **Same-Evidence Keyed Adjudication BEFORE Cross-Evidence Precedence**:
     Groups records by `(entry_id, modality, stable_record_key)` so an audited `confirmed_ineligible`
     adjudication supersedes a stale automated `E3_unverified` record on the SAME evidence (preserving
     full history), contradictory audited records on the same key are quarantined, orphan/out-of-frame
     adjudications are explicitly reconciled, missing `record_id`/`source_db`/`source_timestamp` CANNOT
     self-verify, and `E2` requires explicit verified cross-modality same-object/state compatibility
     plus an auditable continuous `q`-block evidence reference (summary `q_min/q_max` is NOT sufficient!).
  3. **Feature-Group Membership (Zero Chain-Splitting & Zero Mixed-Feature False Closure)**:
     Confirmed shared features (`protein S-CC`, `Pfam P`, `Rfam 14.9`, `same-complex`) are stored as
     complete member sets (`confirmed_feature_groups`) and projected onto any stratum/question/scenario
     active set `S` by connecting all co-members in `S`, WITHOUT taking transitive closure across
     distinct unrelated features (`A--B` via `F1` and `B--C` via `F2` splits into 2 families when `B`
     is inactive!).
  4. **Exact Joint-Constraint Solver + Exact `O(V+E)` / MIS / Clique-Cover Theorem**:
     - Supports joint scenario constraints (`shared_decision_groups`, `xor_edge_groups`,
       `at_least_one_edge_groups`, `implication_constraints`) across coupled super-components with
       explicit witness assignments!
     - When unconstrained and exceeding bit-enumeration cap, applies Codex #1 §389.3.3's exact theorem:
         * Exact `G_min` = `# union components containing >= 1 verified node`;
         * Exact `G_max` = `#components(G_conf[V_ver]) + alpha(G_conf[U'])`, where `U'` is the set of
           unresolved nodes having NO confirmed edge to ANY verified node!
         * Exact branch-and-bound MIS for `|U'| <= 24`; verifiable confirmed-graph clique cover on `U'`
           (`CONSERVATIVE_OUTER_BOUND`) for larger `U'` — NEVER `G_verified + n_unresolved_rows`!
  5. **Tri-State Controllability & General Bipartite Perfect-Matching Derangement**:
     - Missing control legality or missing cluster ID -> `"UNKNOWN"` (NEVER default `True` or
       unique `CLUSTER_{eid}`; rejects string-to-bool coercion!).
     - Unknown clusters NEVER count as verified-distinct!
     - Uses exact pure-stdlib Hopcroft-Karp / augmenting-path maximum bipartite matching on verified
       legal directed donor->recipient edges (handling arbitrary pairwise restrictions like `A<->B, A<->C`
       where `2*max_cluster <= F` fails!). Reports `G_controlled = G` iff matching covers all `G`
       enrolled families (with verifiable permutation witness), else `0` (UNIDENTIFIED, NEVER collapsing
       enrolled `G_verified` or exact enrolled `G_min` to `0`!), plus separate `max_controlled_subset_size`.
  6. **Strict Separation of `PROVEN_FAIL` vs. `UNPROVEN` Routing & Complete Worklist**:
     - Checks retrieval completeness FIRST (`STOP_COVERAGE_INCOMPLETE_*` before `EMPTY_REAL_ESTIMAND`).
     - Separates proven failure witnesses (`STOP_CONFIRMATORY_PROVEN_*`) from unproven outer bounds,
       subdivision caps, control caps, unknown control, or missing conditional-independence justification
       (`STOP_CONFIRMATORY_UNPROVEN_*`).
     - Never splices optimal `G` from one scenario with optimal `G_controlled` from another!
     - Worklist lists EVERY unresolved evidence record (even when another record won `verified`!),
       EVERY unresolved conflict edge/group/constraint, EVERY `UNKNOWN` control/cluster entry, and
       unscreened short RNAs!
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_power_v2 import evaluate_G_range_confirmatory_power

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


def _normalize_control_state(val: Any) -> str:
    """Strict tri-state control legality: NEVER accepts strings coerced via bool() or defaults to legal!"""
    if val is None:
        return "UNKNOWN"
    if isinstance(val, bool):
        raise Gate0ARegistryError("ERR_CONTROL_STATE_MUST_BE_TRISTATE_ENUM", {"value": val})
    s = str(val).strip().upper()
    if s not in ALLOWED_CONTROL_STATES:
        raise Gate0ARegistryError("ERR_UNKNOWN_CONTROL_STATE", {"value": val, "allowed": sorted(ALLOWED_CONTROL_STATES)})
    return s


def _normalize_cluster_id(val: Any) -> Optional[str]:
    """Missing/empty/placeholder cluster ID -> None (UNKNOWN, NEVER auto-assigned distinct!)."""
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, str):
        raise Gate0ARegistryError("ERR_INVALID_CONTROL_CLUSTER_ID", {"value": val})
    s = val.strip()
    if not s or s.upper() in {"UNKNOWN", "NONE", "NULL", "NA", "N/A", "UNVERIFIED"}:
        return None
    return s


# ============================================================================
# Same-Evidence Keyed Adjudication & Deterministic Precedence (`§5.1`)
# ============================================================================

def adjudicate_single_evidence_record(rec: Dict[str, Any], *, modality: str) -> Dict[str, Any]:
    """
    Strictly adjudicate one auxiliary-evidence record for `modality in ("localization", "scattering")`.
    Enforces:
      - Permanent `Track 2B` bar (`ERR_TRACK_2B_FORBIDDEN_IN_GATE0A`);
      - Permanent separate-single-chain auto-pair bar (`ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN`);
      - Strict optional-bool checking (no string-as-bool!);
      - Full `Pre-Lock §5.1` mandatory provenance fields (`stable_record_key`/`record_id`, `source_db`,
        `source_timestamp`, `construct_identity`, `state_condition`, `correspondence_ref`, `reviewer_id`,
        `evidence_rationale_sha256` or non-empty rationale, and for scattering `continuous_q_block_evidence_ref`)
        required for `verified`!
      - Automated metadata records (`automated_metadata_only`) NEVER self-verify!
    """
    if modality not in ("localization", "scattering"):
        raise Gate0ARegistryError("ERR_UNKNOWN_MODALITY", {"modality": modality})

    source_kind = str(rec.get("evidence_origin", "")).strip().lower()
    if source_kind in ("track_2b", "reference_derived", "simulated", "synthetic_projection"):
        raise Gate0ARegistryError("ERR_TRACK_2B_FORBIDDEN_IN_GATE0A", {"record_id": rec.get("record_id"), "evidence_origin": rec.get("evidence_origin")})

    rec_id = _nonempty_str(rec.get("record_id")) or ""
    stable_key = _nonempty_str(rec.get("stable_record_key")) or rec_id
    adj_mode = str(rec.get("adjudication_mode", "automated_metadata_only")).strip()
    source_db = _nonempty_str(rec.get("source_db")) or _nonempty_str(rec.get("evidence_origin")) or ""
    source_ts = _nonempty_str(rec.get("source_timestamp"))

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
            "e2_cross_modality_compatible": False,
        }

    fwd_circ = _strict_optional_bool(rec.get("forward_circular"), "forward_circular")
    rev_circ = _strict_optional_bool(rec.get("reverse_circular"), "reverse_circular")
    same_construct = _strict_optional_bool(rec.get("same_construct_verified"), "same_construct_verified")
    same_state = _strict_optional_bool(rec.get("same_state_verified"), "same_state_verified")
    corresp_ok = _strict_optional_bool(rec.get("correspondence_verified"), "correspondence_verified")
    qblock_ok = _strict_optional_bool(rec.get("auditable_continuous_q_block"), "auditable_continuous_q_block") if modality == "scattering" else True
    e2_compat = _strict_optional_bool(rec.get("e2_same_object_state_compatible"), "e2_same_object_state_compatible")

    def _inelig(reason: str) -> Dict[str, Any]:
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible",
            "reason": reason, "e2_cross_modality_compatible": False,
        }

    if fwd_circ is True:
        return _inelig("FORWARD_CIRCULAR_USED_IN_STRUCTURE_SOLVE_OR_REFINE")
    if rev_circ is True:
        return _inelig("REVERSE_CIRCULAR_CURATED_FROM_REFERENCE_STRUCTURE")
    if same_construct is False:
        return _inelig("CONFIRMED_CONSTRUCT_OR_SEQUENCE_MISMATCH")
    if same_state is False:
        return _inelig("CONFIRMED_STATE_OR_BUFFER_MISMATCH")
    if corresp_ok is False:
        return _inelig("CONFIRMED_CORRESPONDENCE_FAILURE_OR_NAME_ONLY_MATCH")
    if modality == "scattering" and qblock_ok is False:
        return _inelig("NO_AUDITABLE_CONTINUOUS_Q_BLOCK")

    # Mandatory provenance fields required to promote to `verified` (`Pre-Lock §5.1`, Codex #1 §389.4.4, #2 #2)
    missing_prov: List[str] = []
    if not stable_key:
        missing_prov.append("MISSING_STABLE_RECORD_KEY")
    if not rec_id:
        missing_prov.append("MISSING_RECORD_ID")
    if not source_db:
        missing_prov.append("MISSING_SOURCE_DB")
    if not source_ts:
        missing_prov.append("MISSING_SOURCE_TIMESTAMP")
    if not _nonempty_str(rec.get("reviewer_id")):
        missing_prov.append("MISSING_REVIEWER_ID")
    if not _nonempty_str(rec.get("evidence_rationale")):
        missing_prov.append("MISSING_EVIDENCE_RATIONALE")
    if not _nonempty_str(rec.get("construct_identity_ref")):
        missing_prov.append("MISSING_CONSTRUCT_IDENTITY_REF")
    if not _nonempty_str(rec.get("state_condition_ref")):
        missing_prov.append("MISSING_STATE_CONDITION_REF")
    if not _nonempty_str(rec.get("correspondence_ref")):
        missing_prov.append("MISSING_CORRESPONDENCE_REF")
    if modality == "scattering" and not _nonempty_str(rec.get("continuous_q_block_evidence_ref")):
        missing_prov.append("MISSING_CONTINUOUS_Q_BLOCK_EVIDENCE_REF")

    all_flags_verified = (
        fwd_circ is False
        and rev_circ is False
        and same_construct is True
        and same_state is True
        and corresp_ok is True
        and (qblock_ok is True)
    )
    if adj_mode == "audited_adjudication_manifest" and all_flags_verified and len(missing_prov) == 0:
        return {
            "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
            "source_db": source_db, "source_timestamp": source_ts,
            "tier_status": "verified", "e3_tag": None,
            "reason": "VERIFIED_INDEPENDENT_SAME_CONSTRUCT_SAME_STATE",
            "e2_cross_modality_compatible": (e2_compat is True),
            "e2_compatibility_explicit": (e2_compat is not None),
            "construct_identity_ref": _nonempty_str(rec.get("construct_identity_ref")),
            "state_condition_ref": _nonempty_str(rec.get("state_condition_ref")),
        }

    # Unresolved (E3_unverified) with full explicit reason list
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
        missing_reasons.extend(missing_prov)

    return {
        "record_id": rec_id, "stable_record_key": stable_key, "adjudication_mode": adj_mode,
        "source_db": source_db, "source_timestamp": source_ts,
        "tier_status": "unresolved", "e3_tag": "E3_unverified",
        "reason": ";".join(missing_reasons) if missing_reasons else "E3_UNVERIFIED",
        "e2_cross_modality_compatible": False,
    }


def resolve_entry_modality_status(
    records: Sequence[Dict[str, Any]],
    *,
    modality: str,
    retrieval_complete: bool,
    incomplete_sources: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Two-stage deterministic adjudication per `Pre-Lock v1.0 §5.1`, Codex #1 §389.4.4, & Codex #2 #1–#2:
      Stage 1 (Same-Evidence Resolution): Group all records by `stable_record_key`.
        - Records missing a stable key are kept as isolated `unresolved` (never upgraded!).
        - Within the same `stable_record_key`:
            * If `>= 1` audited adjudication records exist:
                - If all audited records agree on the same `tier_status` -> that audited status
                  SUPERSEDES automated records on the same key (full automated history retained!);
                  duplicate identical audited keys are logged as warning/duplicate!
                - If audited records for the SAME key disagree (e.g. one says `verified`, one says
                  `confirmed_ineligible`) -> **`CONFLICT_QUARANTINED`** (`unresolved` with explicit
                  `AUDITED_ADJUDICATION_CONFLICT_ON_SAME_KEY` reason; `verified` NEVER silently wins!).
            * If ONLY automated records exist for that key -> resolve by deterministic precedence.
      Stage 2 (Cross-Evidence Precedence): Across DISTINCT resolved evidence keys:
        `verified > unresolved (retaining E3_unverified) > confirmed_ineligible > absent`.
      Retrieval Completeness Guard:
        - If `retrieval_complete == False`, an entry with no `verified` record can NEVER become `absent`
          (and even if all fetched records are `confirmed_ineligible`, an unfetched source could still
          hold eligible evidence, so missing retrieval injects an explicit `RETRIEVAL_INCOMPLETE`
          unresolved sentinel!).
    """
    _strict_bool(retrieval_complete, "retrieval_complete")
    prefix = "E1_" if modality == "localization" else "E2_scat_"

    raw_adjudicated = [adjudicate_single_evidence_record(r, modality=modality) for r in records]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    keyless_idx = 0
    for item in raw_adjudicated:
        sk = item["stable_record_key"]
        if not sk:
            keyless_idx += 1
            sk = f"__KEYLESS_{keyless_idx}__"
        grouped[sk].append(item)

    resolved_evidence_items: List[Dict[str, Any]] = []
    quarantined_conflicts: List[Dict[str, Any]] = []
    duplicate_audited_keys: List[str] = []

    for sk in sorted(grouped.keys()):
        bucket = grouped[sk]
        audited = [x for x in bucket if x["adjudication_mode"] == "audited_adjudication_manifest"]
        automated = [x for x in bucket if x["adjudication_mode"] != "audited_adjudication_manifest"]
        if audited:
            if len(audited) > 1:
                duplicate_audited_keys.append(sk)
            distinct_statuses = {x["tier_status"] for x in audited}
            if len(distinct_statuses) > 1:
                # Contradictory audited adjudications on the SAME evidence key -> quarantine!
                q_rec = {
                    "stable_record_key": sk,
                    "record_id": audited[0]["record_id"],
                    "tier_status": "unresolved",
                    "e3_tag": "E3_unverified",
                    "reason": f"AUDITED_ADJUDICATION_CONFLICT_ON_SAME_KEY:{sorted(distinct_statuses)}",
                    "quarantined_conflict": True,
                    "audited_records": audited,
                    "automated_history": automated,
                    "e2_cross_modality_compatible": False,
                }
                quarantined_conflicts.append(q_rec)
                resolved_evidence_items.append(q_rec)
            else:
                # Consistent audited adjudication supersedes automated records on the SAME key!
                win_a = sorted(audited, key=lambda x: x["record_id"])[0]
                resolved_evidence_items.append({
                    **win_a,
                    "stable_record_key": sk,
                    "quarantined_conflict": False,
                    "superseded_automated_count": len(automated),
                    "automated_history": automated,
                })
        else:
            # Automated-only records on this key
            win_u = sorted(automated, key=lambda x: (MODALITY_PRECEDENCE[x["tier_status"]], x["record_id"]))[0]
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
            "e2_cross_modality_compatible": False,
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

    ordered = sorted(resolved_evidence_items, key=lambda x: (MODALITY_PRECEDENCE[x["tier_status"]], x["stable_record_key"], x["record_id"]))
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


def build_cartesian_registry(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Classify EVERY in-frame entry into EXACTLY ONE mutually exclusive cell of the `4 x 4` Cartesian
    matrix while preserving per-modality completeness, same-evidence adjudication history, tri-state
    controllability, and `E2` cross-modality same-object/state verification!
    """
    seen_ids: Set[str] = set()
    matrix: Dict[str, Dict[str, int]] = {ls: {ss: 0 for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    matrix_ids: Dict[str, Dict[str, List[str]]] = {ls: {ss: [] for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    in_frame_records: List[Dict[str, Any]] = []
    out_of_frame_records: List[Dict[str, Any]] = []
    e2_compat_warnings: List[Dict[str, Any]] = []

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
            ent.get("localization_records") or [],
            modality="localization",
            retrieval_complete=loc_complete,
            incomplete_sources=ent.get("loc_incomplete_sources") or (),
        )
        scat_res = resolve_entry_modality_status(
            ent.get("scattering_records") or [],
            modality="scattering",
            retrieval_complete=scat_complete,
            incomplete_sources=ent.get("scat_incomplete_sources") or (),
        )

        ls = loc_res["full_status"]
        ss = scat_res["full_status"]
        matrix[ls][ss] += 1
        matrix_ids[ls][ss].append(eid)

        e1_elig = "VERIFIED" if loc_res["base_status"] == "verified" else ("UNRESOLVED" if loc_res["base_status"] == "unresolved" else "INELIGIBLE")

        # Strict E2 nesting + verified cross-modality same-object/state compatibility (`Pre-Lock §5.1`, Codex #2 #2):
        # If both modalities are individually `verified`, check that a verified `(loc, scat)` pair is
        # attested compatible for the SAME construct & state (either explicit `e2_same_object_state_compatible=True`
        # on the winning scattering record OR matching `(construct_identity_ref, state_condition_ref)`).
        # If not verified compatible, E2 cannot claim VERIFIED (stays UNRESOLVED until cross-modality compatibility is verified!).
        e2_cross_compat_verified = False
        if loc_res["base_status"] == "verified" and scat_res["base_status"] == "verified":
            ver_locs = [x for x in loc_res["resolved_evidence_items"] if x["tier_status"] == "verified"]
            ver_scats = [x for x in scat_res["resolved_evidence_items"] if x["tier_status"] == "verified"]
            for vl in ver_locs:
                for vs in ver_scats:
                    if vs.get("e2_cross_modality_compatible") is True:
                        e2_cross_compat_verified = True
                        break
                    if (
                        vl.get("construct_identity_ref") and vs.get("construct_identity_ref")
                        and vl["construct_identity_ref"] == vs["construct_identity_ref"]
                        and vl.get("state_condition_ref") and vs.get("state_condition_ref")
                        and vl["state_condition_ref"] == vs["state_condition_ref"]
                        and not vs.get("e2_compatibility_explicit", False)
                    ):
                        e2_cross_compat_verified = True
                        break
                if e2_cross_compat_verified:
                    break
            if e2_cross_compat_verified:
                e2_elig = "VERIFIED"
            else:
                e2_elig = "UNRESOLVED"
                e2_compat_warnings.append({
                    "entry_id": eid,
                    "reason": "E2_CROSS_MODALITY_SAME_OBJECT_STATE_UNVERIFIED",
                })
        elif loc_res["base_status"] in ("verified", "unresolved") and scat_res["base_status"] in ("verified", "unresolved"):
            e2_elig = "UNRESOLVED"
        else:
            e2_elig = "INELIGIBLE"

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
            "control_cluster_id": ctrl_cluster,          # None => UNKNOWN (NEVER default unique!)
            "loc_control_state": loc_ctrl_state,         # VERIFIED_LEGAL / VERIFIED_ILLEGAL / UNKNOWN
            "scat_control_state": scat_ctrl_state,       # VERIFIED_LEGAL / VERIFIED_ILLEGAL / UNKNOWN
            "representative_sort_key": str(ent.get("representative_sort_key") or eid),
            "localization_status": ls,
            "scattering_status": ss,
            "localization_e3_tag": loc_res["e3_tag"],
            "scattering_e3_tag": scat_res["e3_tag"],
            "e1_question_eligibility": e1_elig,
            "e2_question_eligibility": e2_elig,
            "e2_cross_modality_compatible_verified": e2_cross_compat_verified,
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
        "nested_verified_summary": {
            "E1_verified_entries": e1_verified_n,
            "E2_verified_entries_subset_of_E1": e2_verified_n,
            "E1_only_verified_entries": e1_only_verified_n,
            "strict_nesting_verified": (e2_verified_n <= e1_verified_n),
            "e2_cross_modality_unverified_count": len(e2_compat_warnings),
            "never_pool_note": "E2 is strictly a subset of E1; NEVER add |E1|+|E2| or cross-subtract across cohorts.",
        },
        "e2_cross_modality_warnings": e2_compat_warnings,
        "in_frame_records": in_frame_records,
        "out_of_frame_excluded": out_of_frame_records,
    }


# ============================================================================
# Feature-Preserving Induced Edges & General Bipartite Matching Derangement
# ============================================================================

def _build_induced_edges_from_feature_groups(
    active_nodes: Sequence[str],
    confirmed_feature_groups: Sequence[Dict[str, Any]],
    confirmed_pairwise_edges: Sequence[Tuple[str, str]],
) -> Set[Tuple[str, str]]:
    """
    EXACT feature-preserving edge induction (`Codex #1 §389.3.1`, `Codex #2 §227 #4`):
      - Every confirmed shared feature (protein S-CC, Pfam P, Rfam 14.9, same-complex) is represented
        by its COMPLETE member set. On any subset `S` of active entries, all pairs `{u, v} <= S`
        belonging to the same feature group are directly connected — ZERO chain splitting when an
        intermediate entry `B` is filtered out!
      - Distinct features are NEVER transitively closed through inactive nodes: if `A--B` shares
        feature `F1` and `B--C` shares distinct feature `F2` (and `A, C` share NO feature), removing
        `B` yields NO edge between `A` and `C`!
    """
    aset = {str(x).upper() for x in active_nodes}
    edges: Set[Tuple[str, str]] = set()
    for grp in confirmed_feature_groups:
        mems = sorted({str(m).upper() for m in (grp.get("members") or []) if str(m).upper() in aset})
        for i in range(len(mems)):
            for j in range(i + 1, len(mems)):
                edges.add((mems[i], mems[j]))
    for u_r, v_r in confirmed_pairwise_edges:
        u, v = str(u_r).upper(), str(v_r).upper()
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
    """
    Pure-stdlib exact Hopcroft-Karp / augmenting-path maximum bipartite matching for `n` left nodes
    (enrolled families) to `n` right nodes (donor families).
    A complete global derangement over ALL `n` enrolled families exists iff matching size == `n`!
    """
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


def evaluate_global_family_derangement(
    family_reps: Sequence[Dict[str, Any]],
    *,
    ctrl_state_key: str,
    allowed_control_pairs: Optional[Set[Tuple[str, str]]] = None,
    forbidden_control_pairs: Optional[Set[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Exact general bipartite-matching global derangement check (`Codex #1 §389.3.4`, `Codex #2 §227 #5`):
      - `G = len(family_reps)` enrolled families (each represented deterministically by `min_key_member`).
      - Family `i` and donor `j` (`i != j`) form a VERIFIED LEGAL control edge iff:
          1. BOTH `i` and `j` have `ctrl_state == "VERIFIED_LEGAL"` (unknown or illegal -> NO edge!);
          2. BOTH `i` and `j` have explicit non-null `control_cluster_id` AND `cluster_i != cluster_j`;
          3. If `allowed_control_pairs` is supplied, `(rep_i, rep_j)` MUST be in `allowed_control_pairs`;
          4. If `forbidden_control_pairs` is supplied, `(rep_i, rep_j)` MUST NOT be in `forbidden_control_pairs`.
      - Global derangement succeeds (`G_controlled = G`) iff maximum bipartite matching size `== G`
        (AND `G >= 2`)! Otherwise global derangement is `UNIDENTIFIED` and `G_controlled = 0` —
        NEVER collapsing enrolled `G`!
      - Separately reports `max_controlled_subset_size` (matching size, or 0 if `< 2`) and
        `has_unknown_control_status` so unknown control is distinguished from proven-illegal!
    """
    G = len(family_reps)
    has_unknown = any(
        (r[ctrl_state_key] == "UNKNOWN" or r["control_cluster_id"] is None)
        for r in family_reps
    )
    has_illegal = any((r[ctrl_state_key] == "VERIFIED_ILLEGAL") for r in family_reps)
    if G < 2:
        return {
            "G_enrolled": G,
            "G_controlled": 0,
            "global_derangement_feasible": False,
            "max_controlled_subset_size": 0,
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
            "G_enrolled": G,
            "G_controlled": G,
            "global_derangement_feasible": True,
            "max_controlled_subset_size": G,
            "has_unknown_control_status": False,
            "has_verified_illegal_control": False,
            "derangement_witness": witness,
        }
    return {
        "G_enrolled": G,
        "G_controlled": 0,
        "global_derangement_feasible": False,
        "max_controlled_subset_size": (matched if matched >= 2 else 0),
        "has_unknown_control_status": has_unknown,
        "has_verified_illegal_control": has_illegal,
        "derangement_witness": None,
    }


# ============================================================================
# Exact MIS & Verifiable Clique-Cover Upper Bound on `U'` (`Codex #1 §389.3.3`)
# ============================================================================

def _exact_mis_branch_and_bound(nodes: Sequence[str], adj: Dict[str, Set[str]]) -> Tuple[int, List[str]]:
    """Exact maximum independent set on induced subgraph `adj[nodes]` (fast for `|nodes| <= 24`)."""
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
        # Pick vertex in avail with minimum degree (fast pruning) or maximum degree to branch early
        # Choosing max-degree vertex in avail shrinks subproblems rapidly!
        best_v = -1
        best_deg = -1
        tmp = avail
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            deg = (nb_mask[v] & avail).bit_count()
            if deg == 0:
                # Isolated vertex is ALWAYS optimal to include!
                _rec(avail ^ lsb, cur_mask | lsb, cur_size + 1)
                return
            if deg > best_deg:
                best_deg = deg
                best_v = v
            tmp ^= lsb
        v_bit = 1 << best_v
        # Branch 1: include best_v
        _rec(avail & ~(v_bit | nb_mask[best_v]), cur_mask | v_bit, cur_size + 1)
        # Branch 2: exclude best_v
        _rec(avail ^ v_bit, cur_mask, cur_size)

    _rec((1 << n) - 1, 0, 0)
    chosen = [n_list[i] for i in range(n) if (best_mask >> i) & 1]
    return best_size, chosen


def _verifiable_clique_cover_upper_bound(
    nodes: Sequence[str],
    adj: Dict[str, Set[str]],
    confirmed_feature_groups: Sequence[Dict[str, Any]],
) -> Tuple[int, List[List[str]]]:
    """
    Construct a verifiable clique cover of `G_conf[nodes]` where every emitted set `C` is
    verified to be a clique in `adj` (every pair in `C` is adjacent in `adj`).
    By weak duality, `alpha(G_conf[nodes]) <= |clique_cover|` ALWAYS holds with an auditable certificate!
    """
    remaining = set(nodes)
    cliques: List[List[str]] = []

    # First greedily consume largest confirmed feature groups (each is guaranteed a clique in G_conf!)
    cand_groups = sorted(
        (sorted(set(str(m).upper() for m in (g.get("members") or [])) & remaining) for g in confirmed_feature_groups),
        key=lambda xs: (-len(xs), xs),
    )
    for grp in cand_groups:
        sub = sorted(u for u in grp if u in remaining)
        if len(sub) >= 2:
            # Verify clique property explicitly
            ok = all(sub[j] in adj.get(sub[i], ()) for i in range(len(sub)) for j in range(i + 1, len(sub)))
            if ok:
                cliques.append(sub)
                remaining -= set(sub)

    # Greedily form cliques on any remaining vertices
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
# Four Separate Denominators with Feature Groups, Joint Constraints, & Exact/Outer Bounds
# ============================================================================

def _select_family_rep(comp_nodes: Sequence[str], rec_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-locked deterministic representative order within a conflict family."""
    return min((rec_by_id[u] for u in comp_nodes), key=lambda r: (r["representative_sort_key"], r["entry_id"]))


def _check_scenario_constraints(
    active_set: Set[str],
    active_unr_edges: Set[Tuple[str, str]],
    constraints: Sequence[Dict[str, Any]],
) -> bool:
    """
    Verify joint feasibility constraints (`Codex #1 §389.3.2`, `Codex #2 §227 #4`):
      - `shared_decision_group`: all listed `nodes` and `edges` must take the SAME boolean state;
      - `xor_edge_group`: when `trigger_node` (optional, or always if None) is active, EXACTLY ONE
        edge in `edges` (whose endpoints are active) must be ON;
      - `at_least_one_edge_group`: when `trigger_node` is active, AT LEAST ONE edge in `edges` must be ON;
      - `mutex_edge_group`: AT MOST ONE edge in `edges` may be ON;
      - `implication`: if `if_node` active then `then_node` active (or `if_edge` ON then `then_edge` ON).
    """
    for c in constraints:
        kind = str(c.get("kind", "")).strip()
        if kind == "shared_decision_group":
            vals: Set[bool] = set()
            for u in c.get("nodes") or []:
                vals.add(str(u).upper() in active_set)
            for e in c.get("edges") or []:
                eu, ev = str(e[0]).upper(), str(e[1]).upper()
                vals.add((min(eu, ev), max(eu, ev)) in active_unr_edges)
            if len(vals) > 1:
                return False
        elif kind == "xor_edge_group":
            trig = c.get("trigger_node")
            if trig is None or str(trig).upper() in active_set:
                cnt = 0
                for e in c.get("edges") or []:
                    eu, ev = str(e[0]).upper(), str(e[1]).upper()
                    ek = (min(eu, ev), max(eu, ev))
                    if ek in active_unr_edges:
                        cnt += 1
                if cnt != 1:
                    return False
        elif kind == "at_least_one_edge_group":
            trig = c.get("trigger_node")
            if trig is None or str(trig).upper() in active_set:
                if not any((min(str(e[0]).upper(), str(e[1]).upper()), max(str(e[0]).upper(), str(e[1]).upper())) in active_unr_edges for e in (c.get("edges") or [])):
                    return False
        elif kind == "mutex_edge_group":
            cnt = sum(1 for e in (c.get("edges") or []) if (min(str(e[0]).upper(), str(e[1]).upper()), max(str(e[0]).upper(), str(e[1]).upper())) in active_unr_edges)
            if cnt > 1:
                return False
        elif kind == "implication":
            if_n = c.get("if_node")
            th_n = c.get("then_node")
            if if_n is not None and th_n is not None:
                if str(if_n).upper() in active_set and str(th_n).upper() not in active_set:
                    return False
        else:
            raise Gate0ARegistryError("ERR_UNKNOWN_SCENARIO_CONSTRAINT_KIND", {"kind": kind})
    return True


def solve_four_denominators_for_question(
    in_frame_records: Sequence[Dict[str, Any]],
    *,
    question: str,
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
    Compute ALL FOUR separate denominators for `question in ("E1", "E2")` per `Pre-Lock v1.0 §5.2`,
    `Codex #1 §389.3`, and `Codex #2 §227 #4–#5`:
      1. `N_verified_entries`;
      2. `G_verified` (feature-preserving induced graph on verified entries);
      3. `[G_min, G_max]` with explicit `enrolled_bounds_kind` (`EXACT_COMPATIBLE_SCENARIO_EXTREMA`
         vs `CONSERVATIVE_OUTER_BOUND`), witness assignments, and coupled super-component constraints;
      4. Separate `G_controlled` (`G_controlled_verified`, `[G_controlled_min, G_controlled_max]`,
         `all_compatible_scenarios_globally_controllable`, `controlled_bounds_kind`) via exact
         general bipartite matching — NEVER collapsing enrolled `G_verified` or exact `G_min` to 0!
    """
    if question not in ("E1", "E2"):
        raise Gate0ARegistryError("ERR_UNKNOWN_QUESTION", {"question": question})
    elig_key = "e1_question_eligibility" if question == "E1" else "e2_question_eligibility"
    ctrl_key = "loc_control_state" if question == "E1" else "scat_control_state"

    rec_by_id: Dict[str, Dict[str, Any]] = {r["entry_id"]: r for r in in_frame_records}
    cand_ids = sorted(eid for eid, r in rec_by_id.items() if r[elig_key] in ("VERIFIED", "UNRESOLVED"))
    ver_ids = sorted(eid for eid in cand_ids if rec_by_id[eid][elig_key] == "VERIFIED")
    unres_ids = sorted(eid for eid in cand_ids if rec_by_id[eid][elig_key] == "UNRESOLVED")
    cand_set = set(cand_ids)

    allowed_cp = {(str(a).upper(), str(b).upper()) for a, b in allowed_control_pairs} if allowed_control_pairs is not None else None
    forbidden_cp = {(str(a).upper(), str(b).upper()) for a, b in forbidden_control_pairs} if forbidden_control_pairs is not None else None

    # Build feature-preserving confirmed edges on `cand_ids` (exact cliques per feature group, NO mixed-feature closure!)
    conf_edges = _build_induced_edges_from_feature_groups(cand_ids, confirmed_feature_groups, confirmed_pairwise_edges)
    unres_edges: Set[Tuple[str, str]] = set()
    for u_r, v_r in unresolved_pairwise_edges:
        u, v = str(u_r).upper(), str(v_r).upper()
        if u != v and u in cand_set and v in cand_set:
            e = (min(u, v), max(u, v))
            if e not in conf_edges:
                unres_edges.add(e)

    # Filter scenario constraints touching at least one candidate node or edge
    active_constraints: List[Dict[str, Any]] = []
    for c in scenario_constraints:
        c_nodes = {str(x).upper() for x in (c.get("nodes") or [])}
        for key in ("trigger_node", "if_node", "then_node"):
            if c.get(key) is not None:
                c_nodes.add(str(c[key]).upper())
        for e in (c.get("edges") or []):
            c_nodes.add(str(e[0]).upper()); c_nodes.add(str(e[1]).upper())
        if c_nodes & cand_set:
            active_constraints.append(dict(c))

    adj_conf: Dict[str, Set[str]] = defaultdict(set)
    adj_union: Dict[str, Set[str]] = defaultdict(set)
    for u, v in conf_edges:
        adj_conf[u].add(v); adj_conf[v].add(u)
        adj_union[u].add(v); adj_union[v].add(u)
    for u, v in unres_edges:
        adj_union[u].add(v); adj_union[v].add(u)

    # Denominator 1 & 2: N_verified_entries & G_verified (on verified entries ONLY, feature-preserving!)
    n_verified_entries = len(ver_ids)
    ver_conf_edges = _build_induced_edges_from_feature_groups(ver_ids, confirmed_feature_groups, confirmed_pairwise_edges)
    adj_ver_conf: Dict[str, Set[str]] = defaultdict(set)
    for u, v in ver_conf_edges:
        adj_ver_conf[u].add(v); adj_ver_conf[v].add(u)
    ver_comps = _connected_components(ver_ids, adj_ver_conf)
    g_verified = len(ver_comps)
    ver_reps = [_select_family_rep(c, rec_by_id) for c in ver_comps]
    ver_ctrl_eval = evaluate_global_family_derangement(
        ver_reps, ctrl_state_key=ctrl_key, allowed_control_pairs=allowed_cp, forbidden_control_pairs=forbidden_cp,
    )
    g_ctrl_verified = ver_ctrl_eval["G_controlled"]

    # Build coupled super-components (merge union components that share any joint scenario constraint!)
    adj_super: Dict[str, Set[str]] = {u: set(adj_union.get(u, ())) for u in cand_ids}
    for c in active_constraints:
        touched: List[str] = []
        for u in (c.get("nodes") or []):
            su = str(u).upper()
            if su in cand_set:
                touched.append(su)
        for key in ("trigger_node", "if_node", "then_node"):
            if c.get(key) is not None and str(c[key]).upper() in cand_set:
                touched.append(str(c[key]).upper())
        for e in (c.get("edges") or []):
            for end in e:
                se = str(end).upper()
                if se in cand_set:
                    touched.append(se)
        for i in range(len(touched) - 1):
            adj_super[touched[i]].add(touched[i + 1])
            adj_super[touched[i + 1]].add(touched[i])

    super_comps = _connected_components(cand_ids, adj_super)
    g_min_total = 0
    g_max_total = 0
    exact_enrolled_bounds = True
    comp_audits: List[Dict[str, Any]] = []
    min_witness_active: List[str] = []
    max_witness_active: List[str] = []
    infeasible_super_component = False

    for comp_nodes in super_comps:
        cset = set(comp_nodes)
        c_ver = [u for u in comp_nodes if rec_by_id[u][elig_key] == "VERIFIED"]
        c_unr = [u for u in comp_nodes if rec_by_id[u][elig_key] == "UNRESOLVED"]
        c_conf_e = sorted(e for e in conf_edges if e[0] in cset and e[1] in cset)
        c_unr_e = sorted(e for e in unres_edges if e[0] in cset and e[1] in cset)
        c_constraints = [
            c for c in active_constraints
            if (
                {str(x).upper() for x in (c.get("nodes") or [])}
                | {str(c[k]).upper() for k in ("trigger_node", "if_node", "then_node") if c.get(k) is not None}
                | {str(end).upper() for e in (c.get("edges") or []) for end in e}
            ) & cset
        ]
        n_bits = len(c_unr) + len(c_unr_e)

        if (1 << n_bits) <= exact_comp_state_cap:
            c_min: Optional[int] = None
            c_max: Optional[int] = None
            best_min_act: List[str] = []
            best_max_act: List[str] = []
            n_feasible = 0
            for mask_e in range(1 << len(c_unr_e)):
                act_ue: Set[Tuple[str, str]] = set()
                adj_cur: Dict[str, Set[str]] = defaultdict(set)
                for u, v in c_conf_e:
                    adj_cur[u].add(v); adj_cur[v].add(u)
                for bit_i, (u, v) in enumerate(c_unr_e):
                    if (mask_e >> bit_i) & 1:
                        act_ue.add((u, v))
                        adj_cur[u].add(v); adj_cur[v].add(u)
                for mask_n in range(1 << len(c_unr)):
                    active = list(c_ver)
                    for bit_j, u in enumerate(c_unr):
                        if (mask_n >> bit_j) & 1:
                            active.append(u)
                    aset_cur = set(active)
                    if c_constraints and not _check_scenario_constraints(aset_cur, act_ue, c_constraints):
                        continue
                    n_feasible += 1
                    g_cnt = len(_connected_components(active, adj_cur))
                    if c_min is None or g_cnt < c_min:
                        c_min = g_cnt
                        best_min_act = sorted(active)
                    if c_max is None or g_cnt > c_max:
                        c_max = g_cnt
                        best_max_act = sorted(active)
            if n_feasible == 0:
                infeasible_super_component = True
                exact_enrolled_bounds = False
                comp_audits.append({"nodes": comp_nodes, "feasible_scenarios": 0, "error": "INFEASIBLE_SCENARIO_CONSTRAINTS"})
                continue
            assert c_min is not None and c_max is not None
            g_min_total += c_min
            g_max_total += c_max
            min_witness_active.extend(best_min_act)
            max_witness_active.extend(best_max_act)
            comp_audits.append({
                "nodes": comp_nodes, "n_verified": len(c_ver), "n_unresolved_nodes": len(c_unr),
                "n_unresolved_edges": len(c_unr_e), "n_constraints": len(c_constraints),
                "n_feasible_scenarios": n_feasible, "method": "EXACT_JOINT_ENUMERATION",
                "exact": True, "g_min": c_min, "g_max": c_max,
                "min_witness_active": best_min_act, "max_witness_active": best_max_act,
            })
        else:
            # Oversized super-component: apply Codex #1 §389.3.3 exact structural theorem!
            # Union subcomponents inside comp_nodes (ignoring constraint links if any):
            sub_union_comps = _connected_components(comp_nodes, adj_union)
            c_min_exact = sum(1 for sc in sub_union_comps if any(rec_by_id[u][elig_key] == "VERIFIED" for u in sc))
            ver_set_c = set(c_ver)
            k_ver_c = len(_connected_components(c_ver, adj_conf))
            # U' = unresolved nodes with ZERO confirmed edges to ANY verified node!
            u_prime = [u for u in c_unr if not (adj_conf.get(u, set()) & ver_set_c)]

            if not c_constraints and len(u_prime) <= EXACT_MIS_NODE_CAP:
                # PROVABLY EXACT even when 2^(|c_unr|+|c_unr_e|) >> 16,384 (e.g. 1 center + 15 confirmed-adjacent unresolved!)
                alpha_up, mis_chosen = _exact_mis_branch_and_bound(u_prime, adj_conf)
                c_max_exact = k_ver_c + alpha_up
                min_wit = sorted(u for sc in sub_union_comps if any(rec_by_id[x][elig_key] == "VERIFIED" for x in sc) for u in sc)
                max_wit = sorted(c_ver + mis_chosen)
                g_min_total += c_min_exact
                g_max_total += c_max_exact
                min_witness_active.extend(min_wit)
                max_witness_active.extend(max_wit)
                comp_audits.append({
                    "nodes": comp_nodes, "n_verified": len(c_ver), "n_unresolved_nodes": len(c_unr),
                    "n_unresolved_edges": len(c_unr_e), "n_u_prime": len(u_prime),
                    "method": "EXACT_STRUCTURAL_THEOREM_U_PRIME_MIS",
                    "exact": True, "g_min": c_min_exact, "g_max": c_max_exact,
                    "min_witness_active": min_wit, "max_witness_active": max_wit,
                })
            else:
                # Verifiable clique cover on U' (NEVER G_verified + n_unresolved_rows!)
                exact_enrolled_bounds = False
                k_cliques, clique_cert = _verifiable_clique_cover_upper_bound(u_prime, adj_conf, confirmed_feature_groups)
                c_max_ub = k_ver_c + k_cliques
                g_min_total += c_min_exact
                g_max_total += c_max_ub
                comp_audits.append({
                    "nodes": comp_nodes, "n_verified": len(c_ver), "n_unresolved_nodes": len(c_unr),
                    "n_unresolved_edges": len(c_unr_e), "n_u_prime": len(u_prime),
                    "n_constraints_relaxed": len(c_constraints),
                    "method": "CONSERVATIVE_OUTER_BOUND_CLIQUE_COVER",
                    "exact": False, "g_min": c_min_exact, "g_max": c_max_ub,
                    "n_u_prime_cliques": k_cliques,
                    "u_prime_clique_cover_size_verified": sum(len(cl) for cl in clique_cert) == len(u_prime),
                })

    if infeasible_super_component:
        raise Gate0ARegistryError("ERR_INFEASIBLE_SCENARIO_CONSTRAINTS", {"question": question})

    # Denominator 4: Separate global `G_controlled` bounds via general bipartite matching!
    total_unr_bits = len(unres_ids) + len(unres_edges)
    unres_edges_sorted = sorted(unres_edges)
    proven_uncontrolled_witness: Optional[Dict[str, Any]] = None
    any_scenario_has_unknown_ctrl = bool(ver_ctrl_eval["has_unknown_control_status"])
    any_scenario_has_illegal_ctrl = bool(ver_ctrl_eval["has_verified_illegal_control"])

    if (1 << total_unr_bits) <= exact_ctrl_global_cap:
        exact_ctrl_bounds = True
        g_ctrl_min: Optional[int] = None
        g_ctrl_max: Optional[int] = None
        all_scenarios_globally_controllable = True
        n_global_feasible = 0
        for mask_e in range(1 << len(unres_edges_sorted)):
            act_ue = set()
            adj_cur: Dict[str, Set[str]] = defaultdict(set)
            for u, v in conf_edges:
                adj_cur[u].add(v); adj_cur[v].add(u)
            for bit_i, (u, v) in enumerate(unres_edges_sorted):
                if (mask_e >> bit_i) & 1:
                    act_ue.add((u, v))
                    adj_cur[u].add(v); adj_cur[v].add(u)
            for mask_n in range(1 << len(unres_ids)):
                active = list(ver_ids)
                for bit_j, u in enumerate(unres_ids):
                    if (mask_n >> bit_j) & 1:
                        active.append(u)
                aset_cur = set(active)
                if active_constraints and not _check_scenario_constraints(aset_cur, act_ue, active_constraints):
                    continue
                n_global_feasible += 1
                comps = _connected_components(active, adj_cur)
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
                    if proven_uncontrolled_witness is None:
                        proven_uncontrolled_witness = {
                            "G_enrolled": g_e, "G_controlled": gc,
                            "max_controlled_subset_size": ce["max_controlled_subset_size"],
                            "has_unknown_control_status": ce["has_unknown_control_status"],
                            "has_verified_illegal_control": ce["has_verified_illegal_control"],
                            "rep_ids": [r["entry_id"] for r in reps],
                        }
                if g_ctrl_min is None or gc < g_ctrl_min:
                    g_ctrl_min = gc
                if g_ctrl_max is None or gc > g_ctrl_max:
                    g_ctrl_max = gc
        if n_global_feasible == 0:
            raise Gate0ARegistryError("ERR_INFEASIBLE_GLOBAL_SCENARIOS", {"question": question})
        assert g_ctrl_min is not None and g_ctrl_max is not None
    else:
        exact_ctrl_bounds = False
        g_ctrl_min = 0
        g_ctrl_max = g_max_total
        all_scenarios_globally_controllable = None  # UNPROVEN (cap exceeded — NEVER falsely claimed proven fail!)

    if n_verified_entries >= 1 and exact_enrolled_bounds and g_min_total < 1:
        raise Gate0ARegistryError("ERR_INTERNAL_EXACT_G_MIN_LT_1_WITH_VERIFIED_ENTRY", {"n_verified": n_verified_entries, "g_min": g_min_total})

    return {
        "question": question,
        "N_verified_entries": n_verified_entries,
        "G_verified": g_verified,
        "G_min": g_min_total,
        "G_max": g_max_total,
        "enrolled_bounds_kind": ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_enrolled_bounds else "CONSERVATIVE_OUTER_BOUND"),
        "enrolled_min_witness_active": (sorted(min_witness_active) if exact_enrolled_bounds else None),
        "enrolled_max_witness_active": (sorted(max_witness_active) if exact_enrolled_bounds else None),
        "G_controlled_verified": g_ctrl_verified,
        "verified_global_derangement_feasible": ver_ctrl_eval["global_derangement_feasible"],
        "verified_max_controlled_subset_size": ver_ctrl_eval["max_controlled_subset_size"],
        "verified_derangement_witness": ver_ctrl_eval["derangement_witness"],
        "G_controlled_min": g_ctrl_min,
        "G_controlled_max": g_ctrl_max,
        "controlled_bounds_kind": ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_ctrl_bounds else "CONSERVATIVE_OUTER_BOUND_GLOBAL_CAP_EXCEEDED"),
        "all_compatible_scenarios_globally_controllable": all_scenarios_globally_controllable,
        "any_scenario_has_unknown_control_status": any_scenario_has_unknown_ctrl,
        "any_scenario_has_verified_illegal_control": any_scenario_has_illegal_ctrl,
        "uncontrolled_scenario_witness": proven_uncontrolled_witness,
        "n_unresolved_candidate_entries": len(unres_ids),
        "n_unresolved_conflict_edges": len(unres_edges),
        "n_scenario_constraints": len(active_constraints),
        "verified_entry_ids": ver_ids,
        "unresolved_entry_ids": unres_ids,
        "component_audits": comp_audits,
        "separate_denominator_note": "G_controlled is computed via exact bipartite matching and reported strictly separately; global derangement infeasibility NEVER collapses enrolled G_verified or exact enrolled G_min to 0.",
    }


# ============================================================================
# Deterministic Pre-Locked Routing Separating PROVEN_FAIL vs. UNPROVEN (`§5.3`)
# ============================================================================

def route_gate0a_question(
    denom_report: Dict[str, Any],
    *,
    frame_retrieval_complete: bool = True,
    auxiliary_retrieval_complete: bool = True,
    conditional_independence_justified: bool = False,
    max_subdivisions: int = 64,
    max_range_G_count: int = 512,
    max_wall_s: float = 120.0,
) -> Dict[str, Any]:
    """
    Deterministic pre-locked routing (`Pre-Lock v1.0 §5.3`, `Codex #1 §389.3.5 & §389.4.1`,
    `Codex #2 §227 #1, #5, #6`):
      1. Native type & denominator sanity checks FIRST.
      2. **Frame Completeness Gate**: if `frame_retrieval_complete == False` ->
         `STOP_COVERAGE_INCOMPLETE_FRAME` (NEVER claims `EMPTY_REAL_ESTIMAND`!).
      3. **`G_max == 0` Gate**:
           - If `auxiliary_retrieval_complete == True` -> `EMPTY_REAL_ESTIMAND` (within queried scope);
           - Else -> `STOP_COVERAGE_INCOMPLETE_AUXILIARY` (unretrieved auxiliary data can NEVER yield EMPTY!).
      4. **Direct Per-Integer Power Evaluation** on `[G_min, G_max]` (tri-state: PROVEN_PASS / PROVEN_FAIL / UNPROVEN).
      5. **`G_min < 6` Gate**:
           - If `enrolled_bounds_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"` ->
             `STOP_CONFIRMATORY_PROVEN_G_LT_6` (explicitly witnessable `< 6` scenario!);
           - Else -> `STOP_CONFIRMATORY_UNPROVEN_OUTER_BOUND_G_MIN_LT_6` (outer bound `< 6`, reachability unproven!).
      6. **Confirmatory Promotion Application Eligibility (`G_min >= 6`)** requires ALL of:
           (a) `frame_retrieval_complete == True` AND `auxiliary_retrieval_complete == True`;
           (b) `enrolled_bounds_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"`;
           (c) `power_audit["all_G_in_range_proven_pass_both"] == True`;
           (d) `controlled_bounds_kind == "EXACT_COMPATIBLE_SCENARIO_EXTREMA"` AND
               `all_compatible_scenarios_globally_controllable is True` AND `G_controlled_min >= 6`
               (requiring `G_controlled == G` on EVERY compatible scenario, NEVER just a 6-family subset!);
           (e) `conditional_independence_justified is True`.
         If ALL hold -> `ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION` (STILL locks
         `confirmatory_real_data_promoted = False, downstream_status = "UNEXECUTED"`!).
      7. **Conservative Stop Distinction (PROVEN_FAIL vs. UNPROVEN)**:
           - ONLY emit `STOP_CONFIRMATORY_PROVEN_*` when a **reachable exact witness scenario** fails
             power (`G_min` or `G_max` exact witness fails, or every `G` in `[G_min, G_max]` is proven
             underpowered) OR an exact scenario witness fails global controllability with ZERO `UNKNOWN` control;
           - Otherwise emit `STOP_CONFIRMATORY_UNPROVEN_*` explicitly stating what was unproven (outer
             bounds, subdivision/budget cap, unknown control status, global control cap, incomplete
             auxiliary retrieval, or missing conditional-independence justification) — NEVER falsely
             claiming a proven failure scenario exists!
    """
    _strict_bool(frame_retrieval_complete, "frame_retrieval_complete")
    _strict_bool(auxiliary_retrieval_complete, "auxiliary_retrieval_complete")
    _strict_bool(conditional_independence_justified, "conditional_independence_justified")

    G_min = _strict_nonneg_int(denom_report["G_min"], "G_min")
    G_max = _strict_nonneg_int(denom_report["G_max"], "G_max")
    G_ver = _strict_nonneg_int(denom_report.get("G_verified", G_min), "G_verified")
    G_ctrl_min = _strict_nonneg_int(denom_report["G_controlled_min"], "G_controlled_min")
    G_ctrl_max = _strict_nonneg_int(denom_report["G_controlled_max"], "G_controlled_max")
    if G_min > G_max or G_ctrl_min > G_ctrl_max or G_ctrl_max > G_max:
        raise Gate0ARegistryError("ERR_INCONSISTENT_DENOMINATOR_BOUNDS", {
            "G_min": G_min, "G_max": G_max, "G_ctrl_min": G_ctrl_min, "G_ctrl_max": G_ctrl_max,
        })
    if not (G_min <= G_ver <= G_max) and denom_report.get("enrolled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA":
        raise Gate0ARegistryError("ERR_G_VERIFIED_OUTSIDE_EXACT_BOUNDS", {"G_ver": G_ver, "G_min": G_min, "G_max": G_max})

    all_ctrl = denom_report["all_compatible_scenarios_globally_controllable"]
    if all_ctrl is not None:
        _strict_bool(all_ctrl, "all_compatible_scenarios_globally_controllable")
    exact_enr = (denom_report.get("enrolled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")
    exact_ctrl = (denom_report.get("controlled_bounds_kind") == "EXACT_COMPATIBLE_SCENARIO_EXTREMA")

    if not frame_retrieval_complete:
        return {
            "question": denom_report["question"],
            "routing_decision": "STOP_COVERAGE_INCOMPLETE_FRAME",
            "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": "Common eligibility frame retrieval is incomplete; cannot establish upper bound or claim EMPTY_REAL_ESTIMAND.",
            "power_audit": None,
        }

    if G_max == 0:
        if not auxiliary_retrieval_complete:
            return {
                "question": denom_report["question"],
                "routing_decision": "STOP_COVERAGE_INCOMPLETE_AUXILIARY",
                "stop_category": "UNPROVEN_COVERAGE_INCOMPLETE",
                "confirmatory_real_data_promoted": False,
                "downstream_status": "UNEXECUTED",
                "reason": "Auxiliary database retrieval is incomplete; G_max == 0 cannot be interpreted as EMPTY_REAL_ESTIMAND.",
                "power_audit": None,
            }
        return {
            "question": denom_report["question"],
            "routing_decision": "EMPTY_REAL_ESTIMAND",
            "stop_category": "PROVEN_EMPTY_WITHIN_QUERIED_SCOPE",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": "Frame and auxiliary retrieval verified complete and exact G_max == 0 across all compatible scenarios within queried window and databases.",
            "power_audit": None,
        }

    power_audit = evaluate_G_range_confirmatory_power(
        G_min, G_max, max_subdivisions=max_subdivisions, max_range_G_count=max_range_G_count, max_wall_s=max_wall_s,
    )

    if G_min < 6:
        if exact_enr:
            decision = (
                "STOP_CONFIRMATORY_PROVEN_G_LT_6_AND_NO_POWERED_G_IN_RANGE"
                if (power_audit["evaluation_complete"] and not power_audit["any_G_in_range_proven_pass_both"] and not power_audit["any_G_in_range_unproven"])
                else "STOP_CONFIRMATORY_PROVEN_G_LT_6"
            )
            cat = "PROVEN_FAIL_EXACT_WITNESS"
            reason = f"Exact reachable scenario witness has G_min={G_min} < 6 (G_max={G_max}); immediately stops confirmatory promotion."
        else:
            decision = "STOP_CONFIRMATORY_UNPROVEN_OUTER_BOUND_G_MIN_LT_6"
            cat = "UNPROVEN_CONSERVATIVE_STOP"
            reason = f"Conservative outer lower bound G_min={G_min} < 6 (reachability unproven); conservatively stops confirmatory promotion without asserting a proven <6 witness."
        return {
            "question": denom_report["question"],
            "routing_decision": decision,
            "stop_category": cat,
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": reason,
            "power_audit": power_audit,
        }

    # G_min >= 6: check full eligibility conjunction
    if (
        auxiliary_retrieval_complete
        and exact_enr
        and exact_ctrl
        and power_audit["all_G_in_range_proven_pass_both"]
        and all_ctrl is True
        and G_ctrl_min >= 6
        and conditional_independence_justified
    ):
        return {
            "question": denom_report["question"],
            "routing_decision": "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION",
            "stop_category": "ELIGIBLE_REQUIRES_SEPARATE_PRELOCK",
            "confirmatory_real_data_promoted": False,  # Zero automatic GPU/execution permission!
            "downstream_status": "UNEXECUTED",
            "reason": (
                f"Complete retrieval, exact scenario extrema G in [{G_min}, {G_max}], every G proven >=80% power on "
                f"continuous q in [0.20, 0.50] under BOTH complete-pair and 5% missingness stress, every scenario "
                f"globally controllable via verified bipartite derangement (G_controlled == G >= 6), and conditional "
                f"independence justified. Separate pre-lock & dual-Codex authorization still required."
            ),
            "power_audit": power_audit,
        }

    # Determine whether we have a PROVEN reachable failure witness vs. an UNPROVEN conservative stop!
    unproven_reasons: List[str] = []
    proven_fail_reasons: List[str] = []

    if not auxiliary_retrieval_complete:
        unproven_reasons.append("AUXILIARY_RETRIEVAL_INCOMPLETE")
    if not exact_enr:
        unproven_reasons.append("ENROLLED_BOUNDS_CONSERVATIVE_OUTER_ONLY")
    if not power_audit["evaluation_complete"]:
        unproven_reasons.append(f"POWER_EVAL_INCOMPLETE:{power_audit['incompleteness_reason']}")
    elif power_audit["any_G_in_range_unproven"]:
        unproven_reasons.append(f"POWER_SUBDIVISION_CAP_UNPROVEN_G:{power_audit['unproven_G_list']}")

    # Proven power failure ONLY when either (i) every G in [G_min, G_max] is proven fail, OR
    # (ii) bounds are exact and an explicitly reachable witness (G_min, G_max, or G_verified) is proven fail!
    pf_set = set(power_audit["proven_fail_G_list"])
    span = G_max - G_min + 1
    if power_audit["evaluation_complete"] and len(pf_set) == span:
        proven_fail_reasons.append(f"ALL_G_IN_RANGE_PROVEN_UNDERPOWERED:[{G_min},{G_max}]")
    elif exact_enr and (G_min in pf_set or G_max in pf_set or G_ver in pf_set):
        witness_gs = sorted({g for g in (G_min, G_ver, G_max) if g in pf_set})
        proven_fail_reasons.append(f"REACHABLE_SCENARIO_PROVEN_UNDERPOWERED:G={witness_gs}")
    elif pf_set:
        # Failed G lies in an outer-bound / unverified interior -> unproven reachability!
        unproven_reasons.append(f"OUTER_OR_INTERIOR_G_FAILS_POWER_REACHABILITY_UNPROVEN:G={sorted(pf_set)[:10]}")

    # Controllability check: proven illegal/topology-impossible witness vs. unknown/cap-exceeded!
    if not exact_ctrl or all_ctrl is None:
        unproven_reasons.append("GLOBAL_CONTROL_CAP_EXCEEDED_UNPROVEN")
    elif all_ctrl is False:
        wit = denom_report.get("uncontrolled_scenario_witness") or {}
        if wit.get("has_unknown_control_status"):
            unproven_reasons.append("CONTROL_STATUS_OR_CLUSTER_UNKNOWN_IN_WITNESS_SCENARIO")
        else:
            proven_fail_reasons.append(f"REACHABLE_SCENARIO_PROVEN_GLOBALLY_UNCONTROLLABLE:G={wit.get('G_enrolled')},max_sub={wit.get('max_controlled_subset_size')}")

    if not conditional_independence_justified:
        unproven_reasons.append("CONDITIONAL_INDEPENDENCE_NOT_JUSTIFIED")

    if proven_fail_reasons:
        return {
            "question": denom_report["question"],
            "routing_decision": "STOP_CONFIRMATORY_PROVEN_UNDERPOWERED_OR_UNCONTROLLABLE",
            "stop_category": "PROVEN_FAIL_EXACT_WITNESS",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "proven_fail_reasons": proven_fail_reasons,
            "unproven_reasons": unproven_reasons,
            "reason": "; ".join(proven_fail_reasons + unproven_reasons),
            "power_audit": power_audit,
        }

    return {
        "question": denom_report["question"],
        "routing_decision": "STOP_CONFIRMATORY_UNPROVEN_CONSERVATIVE_HOLD",
        "stop_category": "UNPROVEN_CONSERVATIVE_STOP",
        "confirmatory_real_data_promoted": False,
        "downstream_status": "UNEXECUTED",
        "proven_fail_reasons": [],
        "unproven_reasons": unproven_reasons,
        "reason": "Conservatively stops without claiming proven failure; unproven items: " + "; ".join(unproven_reasons),
        "power_audit": power_audit,
    }
