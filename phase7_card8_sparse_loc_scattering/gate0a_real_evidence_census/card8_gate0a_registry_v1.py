#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Shared Real-Evidence Registry, 4x4 Cartesian
Cross-Tabulation, Exact Compatible-Scenario `[G_min, G_max]` & Separate `G_controlled`
Solver, & Deterministic Pre-Locked Routing Engine (`card8_gate0a_registry_v1.py`).

Strictly implements `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md §5.1, §5.2, & §5.3`:
  1. Nested Evidence Tiers (`E1` sparse localization, `E2 ⊆ E1` joint localization+scattering,
     `E3_confirmed_ineligible` / `E3_unverified`) with ZERO name collision with protein homology
     de-exposure rules `R1–R4`.
  2. Strict per-modality isolation & deterministic multi-evidence precedence:
       `verified > unresolved (retaining E3_unverified tag) > confirmed_ineligible > absent`.
     Every in-frame entry lands in EXACTLY ONE cell of the 4x4 Cartesian matrix:
       `{E1_verified, E1_unresolved, E1_confirmed_ineligible, E1_absent}`
       x `{E2_scat_verified, E2_scat_unresolved, E2_scat_confirmed_ineligible, E2_scat_absent}`.
  3. Anti-fabrication & anti-circularity guardrails:
       - Separate single-chain region marks NEVER auto-pair into a pairwise cross-link distance;
       - `Track 2B` (reference-derived / simulated cues) is permanently barred from `E1/E2/E3`;
       - Automated metadata lookup NEVER upgrades unproven evidence to `verified` (stays `unresolved`).
  4. Four separate denominators reported independently for BOTH `E1 (2A)` and `E2 (#8)`:
       (1) `N_verified_entries`,
       (2) `G_verified`,
       (3) `[G_min, G_max]` over ALL compatible assignments of unresolved eligibility & unresolved
           conflict/source edges (component-decomposed exact enumeration up to `EXACT_COMP_CAP`,
           falling back strictly to explicitly labeled `CONSERVATIVE_OUTER_BOUND` if exceeded —
           NEVER `G_verified + n_unresolved_rows`!),
       (4) Separate `G_controlled` (`[G_ctrl_min, G_ctrl_max]`) checking legal specificity-control
           feasibility (global derangement across data-source/control clusters) WITHOUT EVER
           collapsing enrolled `G_verified` or exact enrolled `G_min` to 0!
  5. Deterministic pre-locked routing per `Pre-Lock v1.0 §5.3` using exact unrounded rational power.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_power_v1 import evaluate_G_range_confirmatory_power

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
ALLOWED_METHODS: Tuple[str, ...] = ("X-ray", "Cryo-EM", "NMR")
ALLOWED_GRAPH_RULES: Tuple[str, ...] = ("R1", "R2", "R3", "R4")
EXACT_COMP_STATE_CAP: int = 16384  # 2^14 exact assignments per connected component


class Gate0ARegistryError(RuntimeError):
    """Hard governance error raised on forbidden Track 2B mixing, auto-pairing, or schema violation."""

    def __init__(self, code: str, detail: Optional[Dict[str, Any]] = None) -> None:
        self.code = code
        self.detail = detail or {}
        super().__init__(f"{code}: {json.dumps(self.detail, sort_keys=True)}")


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


# ============================================================================
# Evidence Record Adjudication & Deterministic Precedence (`§5.1`)
# ============================================================================

def adjudicate_single_evidence_record(rec: Dict[str, Any], *, modality: str) -> Dict[str, Any]:
    """
    Strictly adjudicate one auxiliary-evidence record for `modality in ("localization", "scattering")`.

    HARD GUARDRAILS:
      - Rejects `Track 2B` / reference-derived / simulated cues immediately (`ERR_TRACK_2B_FORBIDDEN_IN_GATE0A`).
      - Rejects separate single-chain region marks claiming pairwise localization (`ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN`).
      - Never allows `automated_metadata_only` source to yield `verified` without an explicit
        audited adjudication attestation (`adjudication_mode == "audited_manual_or_structured"`).
      - Strictly enforces bidirectional circularity (`forward_circular` & `reverse_circular`) AND
        same-construct/same-state/correspondence verification.
    """
    if modality not in ("localization", "scattering"):
        raise Gate0ARegistryError("ERR_UNKNOWN_MODALITY", {"modality": modality})

    source_kind = str(rec.get("evidence_origin", "")).strip().lower()
    if source_kind in ("track_2b", "reference_derived", "simulated", "synthetic_projection"):
        raise Gate0ARegistryError("ERR_TRACK_2B_FORBIDDEN_IN_GATE0A", {"record_id": rec.get("record_id"), "evidence_origin": rec.get("evidence_origin")})

    if modality == "localization" and bool(rec.get("is_separate_single_chain_marks_only", False)):
        if bool(rec.get("claimed_pairwise_distance", False)) or rec.get("proposed_status") == "verified":
            raise Gate0ARegistryError("ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN", {"record_id": rec.get("record_id")})
        return {
            "record_id": str(rec.get("record_id", "")),
            "tier_status": "confirmed_ineligible",
            "e3_tag": "E3_confirmed_ineligible",
            "reason": "SEPARATE_SINGLE_CHAIN_MARKS_NOT_PAIRWISE_CROSSLINK",
        }

    # Check explicit confirmed-ineligible conditions (bidirectional circularity or construct/state mismatch)
    fwd_circ = rec.get("forward_circular")      # True / False / None (unknown)
    rev_circ = rec.get("reverse_circular")      # True / False / None (unknown)
    same_construct = rec.get("same_construct_verified")   # True / False / None
    same_state = rec.get("same_state_verified")           # True / False / None
    corresp_ok = rec.get("correspondence_verified")       # True / False / None (entity/residue or q-block)
    qblock_ok = rec.get("auditable_continuous_q_block") if modality == "scattering" else True

    if fwd_circ is True:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "FORWARD_CIRCULAR_USED_IN_STRUCTURE_SOLVE_OR_REFINE"}
    if rev_circ is True:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "REVERSE_CIRCULAR_CURATED_FROM_REFERENCE_STRUCTURE"}
    if same_construct is False:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "CONFIRMED_CONSTRUCT_OR_SEQUENCE_MISMATCH"}
    if same_state is False:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "CONFIRMED_STATE_OR_BUFFER_MISMATCH"}
    if corresp_ok is False:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "CONFIRMED_CORRESPONDENCE_FAILURE_OR_NAME_ONLY_MATCH"}
    if modality == "scattering" and qblock_ok is False:
        return {"record_id": str(rec.get("record_id", "")), "tier_status": "confirmed_ineligible", "e3_tag": "E3_confirmed_ineligible", "reason": "NO_AUDITABLE_CONTINUOUS_Q_BLOCK"}

    # Verification requires explicit audited attestation AND all bidirectional & physical flags strictly True
    adj_mode = str(rec.get("adjudication_mode", "automated_metadata_only")).strip()
    all_true = (
        fwd_circ is False
        and rev_circ is False
        and same_construct is True
        and same_state is True
        and corresp_ok is True
        and (qblock_ok is True)
    )
    if all_true and adj_mode == "audited_adjudication_manifest":
        return {
            "record_id": str(rec.get("record_id", "")),
            "tier_status": "verified",
            "e3_tag": None,
            "reason": "VERIFIED_INDEPENDENT_SAME_CONSTRUCT_SAME_STATE",
        }

    # Otherwise: potentially resolvable -> MUST stay `unresolved` with explicit `E3_unverified` reason tag!
    missing_reasons: List[str] = []
    if adj_mode != "automated_metadata_only" and adj_mode != "audited_adjudication_manifest":
        missing_reasons.append(f"UNRECOGNIZED_ADJUDICATION_MODE:{adj_mode}")
    if adj_mode == "automated_metadata_only":
        missing_reasons.append("AUTOMATED_METADATA_CANNOT_SELF_VERIFY_INDEPENDENCE")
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
    return {
        "record_id": str(rec.get("record_id", "")),
        "tier_status": "unresolved",
        "e3_tag": "E3_unverified",
        "reason": ";".join(missing_reasons) if missing_reasons else "E3_UNVERIFIED",
    }


def resolve_entry_modality_status(records: Sequence[Dict[str, Any]], *, modality: str) -> Dict[str, Any]:
    """
    Deterministic multi-evidence precedence per `Pre-Lock v1.0 §5.1`:
      `verified > unresolved (retaining E3_unverified tag) > confirmed_ineligible > absent`.
    Strictly isolated per modality: scattering failure/unverified NEVER erases valid localization!
    """
    prefix = "E1_" if modality == "localization" else "E2_scat_"
    if not records:
        return {
            "base_status": "absent",
            "full_status": prefix + "absent",
            "e3_tag": None,
            "adjudicated_records": [],
            "winning_record_id": None,
            "winning_reason": "NO_CANDIDATE_RECORD_IN_QUERIED_DATABASES",
        }
    adj = [adjudicate_single_evidence_record(r, modality=modality) for r in records]
    adj_sorted = sorted(adj, key=lambda x: (MODALITY_PRECEDENCE[x["tier_status"]], x["record_id"]))
    win = adj_sorted[0]
    return {
        "base_status": win["tier_status"],
        "full_status": prefix + win["tier_status"],
        "e3_tag": win["e3_tag"],
        "adjudicated_records": adj,
        "winning_record_id": win["record_id"],
        "winning_reason": win["reason"],
    }


def build_cartesian_registry(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Classify EVERY in-frame entry into EXACTLY ONE mutually exclusive cell of the 4x4 Cartesian matrix:
      `{E1_verified, E1_unresolved, E1_confirmed_ineligible, E1_absent}`
      x `{E2_scat_verified, E2_scat_unresolved, E2_scat_confirmed_ineligible, E2_scat_absent}`.

    Entries disqualified by biological/token eligibility frame (`in_frame == False`) are reported
    separately in `out_of_frame_excluded` and NEVER mixed into `E1`/`E2`.
    """
    seen_ids: Set[str] = set()
    matrix: Dict[str, Dict[str, int]] = {ls: {ss: 0 for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    matrix_ids: Dict[str, Dict[str, List[str]]] = {ls: {ss: [] for ss in SCAT_STATUSES} for ls in LOC_STATUSES}
    in_frame_records: List[Dict[str, Any]] = []
    out_of_frame_records: List[Dict[str, Any]] = []

    for ent in sorted(entries, key=lambda x: str(x["entry_id"]).upper()):
        eid = str(ent["entry_id"]).upper()
        if eid in seen_ids:
            raise Gate0ARegistryError("ERR_DUPLICATE_ENTRY_ID", {"entry_id": eid})
        seen_ids.add(eid)

        if not bool(ent.get("in_frame", False)):
            out_of_frame_records.append({
                "entry_id": eid,
                "method": ent.get("method"),
                "exclusion_reasons": list(ent.get("exclusion_reasons") or []),
            })
            continue

        loc_res = resolve_entry_modality_status(ent.get("localization_records") or [], modality="localization")
        scat_res = resolve_entry_modality_status(ent.get("scattering_records") or [], modality="scattering")

        ls = loc_res["full_status"]
        ss = scat_res["full_status"]
        matrix[ls][ss] += 1
        matrix_ids[ls][ss].append(eid)

        # Strictly nested E1 & E2 eligibility states per entry:
        #   - E1 state: verified / unresolved / ineligible (confirmed_ineligible or absent)
        #   - E2 state (E2 ⊆ E1):
        #       * verified iff E1_verified AND E2_scat_verified
        #       * unresolved iff (E1 in {verified, unresolved}) AND (E2_scat in {verified, unresolved}) AND NOT both verified
        #       * ineligible otherwise
        e1_elig = "VERIFIED" if loc_res["base_status"] == "verified" else ("UNRESOLVED" if loc_res["base_status"] == "unresolved" else "INELIGIBLE")
        if loc_res["base_status"] == "verified" and scat_res["base_status"] == "verified":
            e2_elig = "VERIFIED"
        elif loc_res["base_status"] in ("verified", "unresolved") and scat_res["base_status"] in ("verified", "unresolved"):
            e2_elig = "UNRESOLVED"
        else:
            e2_elig = "INELIGIBLE"

        in_frame_records.append({
            "entry_id": eid,
            "method": str(ent.get("method", "UNKNOWN")),
            "release_date": ent.get("release_date"),
            "exact_ba1_tokens": ent.get("exact_ba1_tokens"),
            "graph_exposure_by_rule": dict(ent.get("graph_exposure_by_rule") or {}),
            "rna_rfam_audit": ent.get("rna_rfam_audit"),
            "control_cluster_id": str(ent.get("control_cluster_id", f"CLUSTER_{eid}")),
            "loc_control_legal": bool(ent.get("loc_control_legal", True)),
            "scat_control_legal": bool(ent.get("scat_control_legal", True)),
            "localization_status": ls,
            "scattering_status": ss,
            "localization_e3_tag": loc_res["e3_tag"],
            "scattering_e3_tag": scat_res["e3_tag"],
            "e1_question_eligibility": e1_elig,
            "e2_question_eligibility": e2_elig,
            "localization_adjudication": loc_res,
            "scattering_adjudication": scat_res,
        })

    # Verify mutually exclusive sum == len(in_frame_records) (zero double-counting!)
    total_cells = sum(matrix[ls][ss] for ls in LOC_STATUSES for ss in SCAT_STATUSES)
    if total_cells != len(in_frame_records):
        raise Gate0ARegistryError("ERR_CARTESIAN_SUM_MISMATCH", {"total_cells": total_cells, "n_in_frame": len(in_frame_records)})

    e1_verified_n = sum(matrix["E1_verified"][ss] for ss in SCAT_STATUSES)
    e2_verified_n = matrix["E1_verified"]["E2_scat_verified"]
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
            "never_pool_note": "E2 is strictly a subset of E1; NEVER add |E1|+|E2| or cross-subtract across cohorts.",
        },
        "in_frame_records": in_frame_records,
        "out_of_frame_excluded": out_of_frame_records,
    }


# ============================================================================
# Exact Compatible-Scenario `[G_min, G_max]` & Separate `G_controlled` (`§5.2`)
# ============================================================================

def _connected_components_count(active_nodes: Sequence[str], adj: Dict[str, Set[str]]) -> Tuple[int, List[List[str]]]:
    active_set = set(active_nodes)
    visited: Set[str] = set()
    comps: List[List[str]] = []
    for u in sorted(active_set):
        if u in visited:
            continue
        comp: List[str] = []
        dq: deque[str] = deque([u])
        visited.add(u)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb in active_set and nb not in visited:
                    visited.add(nb)
                    dq.append(nb)
        comps.append(sorted(comp))
    return len(comps), comps


def _max_global_derangement_families(family_control_keys: Sequence[Tuple[bool, str]]) -> int:
    """
    Count how many enrolled families possess a LEGAL specificity control under global cross-family
    derangement (no family paired to a donor sharing the same `control_cluster_id`, and each
    family's own modality control legality flag must be True).
      - Filter to `legally_controllable` families (`legal == True`). Let `F` be their count and
        `M = max_c count(cluster == c)` be the largest data-source/control-cluster size.
      - By Hall's Marriage Theorem / classic derangement-with-color-classes theorem:
          * A complete derangement over ALL `F` legal families exists iff `F >= 2` and `2 * M <= F`
            -> all `F` families are legally controlled (`G_controlled = F`)!
          * If `F < 2` -> `0` families can be cross-family deranged (`G_controlled = 0`).
          * If `2 * M > F` -> at most `2 * (F - M)` families can participate in a valid cross-cluster
            derangement (wait: if global derangement over the enrolled set is required per Pre-Lock §5.2
            "global derangement or decoy infeasibility records specificity as UNIDENTIFIED and may
            yield G_controlled == 0 without collapsing enrolled G_verified or exact enrolled G_min to 0",
            then global derangement infeasible => `G_controlled = 0`!).
    We follow `Pre-Lock v1.0 §5.2` strictly: global derangement across the enrolled families succeeds
    iff `F >= 2` and `2 * M <= F` (yielding `G_controlled = F`); otherwise global derangement is
    infeasible (`UNIDENTIFIED`) and `G_controlled = 0` — WITHOUT EVER altering enrolled `G`!
    """
    legal_clusters = [cid for (ok, cid) in family_control_keys if ok]
    F = len(legal_clusters)
    if F < 2:
        return 0
    counts: Dict[str, int] = defaultdict(int)
    for c in legal_clusters:
        counts[c] += 1
    max_cluster = max(counts.values())
    if 2 * max_cluster <= F:
        return F
    return 0


def solve_four_denominators_for_question(
    in_frame_records: Sequence[Dict[str, Any]],
    *,
    question: str,
    confirmed_conflict_edges: Sequence[Tuple[str, str]],
    unresolved_conflict_edges: Sequence[Tuple[str, str]],
    exact_comp_state_cap: int = EXACT_COMP_STATE_CAP,
) -> Dict[str, Any]:
    """
    Compute ALL FOUR separate denominators for `question in ("E1", "E2")` per `Pre-Lock v1.0 §5.2`:
      1. `N_verified_entries`
      2. `G_verified` (enrolled conflict families among verified entries under confirmed conflict edges;
         also reports `[G_verified_min, G_verified_max]` if unresolved edges connect verified entries!)
      3. `[G_min, G_max]` across ALL compatible scenarios of unresolved entry eligibility AND
         unresolved conflict/source edges (component-decomposed exact solver; falls back ONLY on
         oversized single components to explicitly labeled `CONSERVATIVE_OUTER_BOUND` — NEVER
         `G_verified + n_unresolved_rows`!).
      4. Separate `G_controlled` (`G_ctrl_verified` and `[G_ctrl_min, G_ctrl_max]`): global derangement
         feasibility NEVER collapses enrolled `G_verified` or exact enrolled `G_min` to 0!

    Note on representative choice within a family: deterministic lexical representative (`min(entry_id)`),
    and a family is controllable iff its representative (or equivalently, checked conservatively: every
    member / representative — here deterministic representative `min(entry_id)`) has legal control.
    """
    if question not in ("E1", "E2"):
        raise Gate0ARegistryError("ERR_UNKNOWN_QUESTION", {"question": question})
    elig_key = "e1_question_eligibility" if question == "E1" else "e2_question_eligibility"
    ctrl_key = "loc_control_legal" if question == "E1" else "scat_control_legal"

    rec_by_id: Dict[str, Dict[str, Any]] = {r["entry_id"]: r for r in in_frame_records}
    cand_ids = sorted(eid for eid, r in rec_by_id.items() if r[elig_key] in ("VERIFIED", "UNRESOLVED"))
    ver_ids = sorted(eid for eid in cand_ids if rec_by_id[eid][elig_key] == "VERIFIED")
    unres_ids = sorted(eid for eid in cand_ids if rec_by_id[eid][elig_key] == "UNRESOLVED")
    cand_set = set(cand_ids)

    # Normalize & deduplicate edges restricted to candidate nodes (VERIFIED ∪ UNRESOLVED)
    conf_edges: Set[Tuple[str, str]] = set()
    for u_raw, v_raw in confirmed_conflict_edges:
        u, v = str(u_raw).upper(), str(v_raw).upper()
        if u != v and u in cand_set and v in cand_set:
            conf_edges.add((min(u, v), max(u, v)))
    unres_edges: Set[Tuple[str, str]] = set()
    for u_raw, v_raw in unresolved_conflict_edges:
        u, v = str(u_raw).upper(), str(v_raw).upper()
        if u != v and u in cand_set and v in cand_set:
            e = (min(u, v), max(u, v))
            if e not in conf_edges:
                unres_edges.add(e)

    # Build confirmed-only adjacency and union (confirmed ∪ unresolved) adjacency
    adj_conf: Dict[str, Set[str]] = defaultdict(set)
    adj_union: Dict[str, Set[str]] = defaultdict(set)
    for u, v in conf_edges:
        adj_conf[u].add(v); adj_conf[v].add(u)
        adj_union[u].add(v); adj_union[v].add(u)
    for u, v in unres_edges:
        adj_union[u].add(v); adj_union[v].add(u)

    # Denominators 1 & 2: N_verified_entries & G_verified (on verified entries under confirmed edges)
    n_verified_entries = len(ver_ids)
    g_verified, ver_comps = _connected_components_count(ver_ids, adj_conf)
    ver_ctrl_keys = [(bool(rec_by_id[comp[0]][ctrl_key]), str(rec_by_id[comp[0]]["control_cluster_id"])) for comp in ver_comps]
    g_ctrl_verified = _max_global_derangement_families(ver_ctrl_keys)

    # Denominator 3: Exact component-decomposed `[G_min, G_max]` across ALL compatible scenarios!
    # Connected components of `adj_union` have ZERO edges between them, so enrolled family counts are
    # STRICTLY ADDITIVE across union components!
    _, union_comps = _connected_components_count(cand_ids, adj_union)
    g_min_total = 0
    g_max_total = 0
    exact_enrolled_bounds = True
    comp_audits: List[Dict[str, Any]] = []

    for comp_nodes in union_comps:
        cset = set(comp_nodes)
        c_ver = [u for u in comp_nodes if rec_by_id[u][elig_key] == "VERIFIED"]
        c_unr = [u for u in comp_nodes if rec_by_id[u][elig_key] == "UNRESOLVED"]
        c_conf_e = sorted(e for e in conf_edges if e[0] in cset and e[1] in cset)
        c_unr_e = sorted(e for e in unres_edges if e[0] in cset and e[1] in cset)

        n_bits = len(c_unr) + len(c_unr_e)
        if (1 << n_bits) <= exact_comp_state_cap:
            c_min: Optional[int] = None
            c_max: Optional[int] = None
            # Enumerate all 2^(len(c_unr) + len(c_unr_e)) consistent assignments!
            for mask_e in range(1 << len(c_unr_e)):
                adj_cur: Dict[str, Set[str]] = defaultdict(set)
                for u, v in c_conf_e:
                    adj_cur[u].add(v); adj_cur[v].add(u)
                for bit_i, (u, v) in enumerate(c_unr_e):
                    if (mask_e >> bit_i) & 1:
                        adj_cur[u].add(v); adj_cur[v].add(u)
                for mask_n in range(1 << len(c_unr)):
                    active = list(c_ver)
                    for bit_j, u in enumerate(c_unr):
                        if (mask_n >> bit_j) & 1:
                            active.append(u)
                    g_cnt, _ = _connected_components_count(active, adj_cur)
                    if c_min is None or g_cnt < c_min:
                        c_min = g_cnt
                    if c_max is None or g_cnt > c_max:
                        c_max = g_cnt
            assert c_min is not None and c_max is not None
            g_min_total += c_min
            g_max_total += c_max
            comp_audits.append({
                "nodes": comp_nodes, "n_verified": len(c_ver), "n_unresolved_nodes": len(c_unr),
                "n_unresolved_edges": len(c_unr_e), "exact": True, "g_min": c_min, "g_max": c_max,
            })
        else:
            # Conservative outer bound ONLY when a single union component exceeds exact enumeration cap!
            # Soundness proof:
            #   - Turning on unresolved nodes/edges can merge verified components down to at least 1
            #     whenever len(c_ver) >= 1 (else 0 when all unresolved nodes are OFF).
            #   - For ANY active subset A <= c_unr and ANY edge subset F <= c_unr_e, adding edges to
            #     (c_ver U A, E_conf[c_ver]) can only decrease/preserve component count, so
            #     #components <= #components(G_conf[c_ver]) + |A| <= #components(G_conf[c_ver]) + |c_unr|
            #     (provably sound even if an unresolved node is a confirmed-edge cut-vertex!).
            exact_enrolled_bounds = False
            c_min_lb = 1 if len(c_ver) >= 1 else 0
            k_ver_comp, _ = _connected_components_count(c_ver, adj_conf)
            c_max_ub = k_ver_comp + len(c_unr)
            g_min_total += c_min_lb
            g_max_total += c_max_ub
            comp_audits.append({
                "nodes": comp_nodes, "n_verified": len(c_ver), "n_unresolved_nodes": len(c_unr),
                "n_unresolved_edges": len(c_unr_e), "exact": False,
                "bound_kind": "CONSERVATIVE_OUTER_BOUND", "g_min": c_min_lb, "g_max": c_max_ub,
            })

    # Denominator 4: Separate `G_controlled` bounds across compatible global scenarios!
    # Because global derangement couples control clusters across components, enumerate globally if
    # total unresolved bits <= exact_comp_state_cap, else compute conservative `[0, g_max_total]`!
    total_unr_bits = len(unres_ids) + len(unres_edges)
    unres_edges_sorted = sorted(unres_edges)
    if (1 << total_unr_bits) <= exact_comp_state_cap:
        exact_ctrl_bounds = True
        g_ctrl_min: Optional[int] = None
        g_ctrl_max: Optional[int] = None
        all_scenarios_derangeable = True
        for mask_e in range(1 << len(unres_edges_sorted)):
            adj_cur: Dict[str, Set[str]] = defaultdict(set)
            for u, v in conf_edges:
                adj_cur[u].add(v); adj_cur[v].add(u)
            for bit_i, (u, v) in enumerate(unres_edges_sorted):
                if (mask_e >> bit_i) & 1:
                    adj_cur[u].add(v); adj_cur[v].add(u)
            for mask_n in range(1 << len(unres_ids)):
                active = list(ver_ids)
                for bit_j, u in enumerate(unres_ids):
                    if (mask_n >> bit_j) & 1:
                        active.append(u)
                g_e, comps = _connected_components_count(active, adj_cur)
                keys = [(bool(rec_by_id[comp[0]][ctrl_key]), str(rec_by_id[comp[0]]["control_cluster_id"])) for comp in comps]
                gc = _max_global_derangement_families(keys)
                if g_e > 0 and gc < g_e:
                    all_scenarios_derangeable = False
                if g_ctrl_min is None or gc < g_ctrl_min:
                    g_ctrl_min = gc
                if g_ctrl_max is None or gc > g_ctrl_max:
                    g_ctrl_max = gc
        assert g_ctrl_min is not None and g_ctrl_max is not None
    else:
        exact_ctrl_bounds = False
        g_ctrl_min = 0
        g_ctrl_max = g_max_total
        all_scenarios_derangeable = False

    # Sanity check per Pre-Lock §5.2: if n_verified_entries >= 1, exact G_min MUST be >= 1!
    if n_verified_entries >= 1 and exact_enrolled_bounds and g_min_total < 1:
        raise Gate0ARegistryError("ERR_INTERNAL_EXACT_G_MIN_LT_1_WITH_VERIFIED_ENTRY", {"n_verified": n_verified_entries, "g_min": g_min_total})

    return {
        "question": question,
        "N_verified_entries": n_verified_entries,
        "G_verified": g_verified,
        "G_min": g_min_total,
        "G_max": g_max_total,
        "enrolled_bounds_kind": ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_enrolled_bounds else "CONSERVATIVE_OUTER_BOUND"),
        "G_controlled_verified": g_ctrl_verified,
        "G_controlled_min": g_ctrl_min,
        "G_controlled_max": g_ctrl_max,
        "controlled_bounds_kind": ("EXACT_COMPATIBLE_SCENARIO_EXTREMA" if exact_ctrl_bounds else "CONSERVATIVE_OUTER_BOUND"),
        "all_compatible_scenarios_globally_controllable": all_scenarios_derangeable,
        "n_unresolved_candidate_entries": len(unres_ids),
        "n_unresolved_conflict_edges": len(unres_edges),
        "verified_entry_ids": ver_ids,
        "unresolved_entry_ids": unres_ids,
        "component_audits": comp_audits,
        "separate_denominator_note": "G_controlled is reported strictly separately and NEVER collapses enrolled G_verified or exact enrolled G_min to 0.",
    }


# ============================================================================
# Deterministic Pre-Locked Routing Engine (`Pre-Lock v1.0 §5.3`)
# ============================================================================

def route_gate0a_question(denom_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic pre-locked routing rule from `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md §5.3`:
      1. `G_max == 0` -> `EMPTY_REAL_ESTIMAND` (withdraw real wet-lab claim within queried scope).
      2. `G_min < 6`  -> `STOP_CONFIRMATORY_G_LT_6` (no confirmatory real-data promotion;
         also checks whether `G_max` itself could ever pass if unresolved items were resolved).
      3. For `G_min >= 6`: evaluates unrounded positive-directional sign-test power across continuous
         `q in [0.20, 0.50]` under BOTH complete-pair AND `k = ceil(0.05 * G)` worst-case missingness
         stress for EVERY integer `G in [G_min, G_max]`, AND requires legal controllability across
         all compatible scenarios (`G_controlled_min >= 6` and `all_compatible_scenarios_globally_controllable`):
         - If ALL compatible scenarios pass -> `ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION`
           (zero automatic GPU/execution permission!).
         - Else if `G_max` fails confirmatory power -> `STOP_CONFIRMATORY_EVEN_AT_G_MAX_DESCRIPTIVE_ONLY`.
         - Else -> `STOP_CONFIRMATORY_UNDERPOWERED_OR_UNCONTROLLED_SCENARIOS`.
    """
    G_min = int(denom_report["G_min"])
    G_max = int(denom_report["G_max"])
    G_ctrl_min = int(denom_report["G_controlled_min"])
    G_ctrl_max = int(denom_report["G_controlled_max"])
    all_ctrl = bool(denom_report["all_compatible_scenarios_globally_controllable"])

    if G_max == 0:
        return {
            "question": denom_report["question"],
            "routing_decision": "EMPTY_REAL_ESTIMAND",
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": "G_max == 0 across all compatible eligibility and source scenarios within queried window and databases.",
            "power_audit": None,
        }

    power_audit = evaluate_G_range_confirmatory_power(G_min, G_max)
    any_G_pass_both = bool(power_audit["any_G_in_range_pass_both_complete_and_5pct_stress"])
    all_G_pass_both = bool(power_audit["all_G_in_range_pass_both_complete_and_5pct_stress"])

    if G_min < 6:
        decision = (
            "STOP_CONFIRMATORY_G_LT_6_AND_G_MAX_UNDERPOWERED"
            if (G_max < 6 or not any_G_pass_both)
            else "STOP_CONFIRMATORY_G_LT_6_PENDING_UNRESOLVED_ADJUDICATION"
        )
        return {
            "question": denom_report["question"],
            "routing_decision": decision,
            "confirmatory_real_data_promoted": False,
            "downstream_status": "UNEXECUTED",
            "reason": f"G_min={G_min} < 6 immediately stops confirmatory real-data promotion (G_max={G_max}, any_G_in_range_passes_both_power={any_G_pass_both}).",
            "power_audit": power_audit,
        }

    if all_G_pass_both and all_ctrl and G_ctrl_min >= 6:
        return {
            "question": denom_report["question"],
            "routing_decision": "ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION",
            "confirmatory_real_data_promoted": False,  # Zero automatic execution permission!
            "downstream_status": "UNEXECUTED",
            "reason": f"Every compatible scenario G in [{G_min}, {G_max}] satisfies G>=6, legal controllability (G_ctrl_min={G_ctrl_min}), and exact unrounded >=80% power on q in [0.20, 0.50] under BOTH complete-pair and 5% missingness stress. Separate pre-lock & dual-Codex authorization still required.",
            "power_audit": power_audit,
        }

    if not power_audit["any_G_in_range_pass_both_complete_and_5pct_stress"] or G_ctrl_max < 6:
        decision = "STOP_CONFIRMATORY_EVEN_AT_G_MAX_DESCRIPTIVE_ONLY"
        reason = f"No compatible scenario in G in [{G_min}, {G_max}] passes both complete-pair and 5% missingness stress >=80% power with legal controllability (G_ctrl_max={G_ctrl_max})."
    else:
        decision = "STOP_CONFIRMATORY_UNDERPOWERED_OR_UNCONTROLLED_SCENARIOS"
        reason = f"At least one compatible scenario in G in [{G_min}, {G_max}] fails >=80% power under complete-pair/5%-stress or lacks legal controllability (all_G_pass_both={all_G_pass_both}, all_ctrl={all_ctrl}, G_ctrl_min={G_ctrl_min})."

    return {
        "question": denom_report["question"],
        "routing_decision": decision,
        "confirmatory_real_data_promoted": False,
        "downstream_status": "UNEXECUTED",
        "reason": reason,
        "power_audit": power_audit,
    }
