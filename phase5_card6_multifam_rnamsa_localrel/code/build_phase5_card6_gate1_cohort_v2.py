#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 1 — Full-Window Multi-Subunit Compact Long-RNA RNP Cohort Pipeline (`v2`)

Supersedes `build_phase5_card6_gate1_cohort_v1.py` (`eeefcbbc`, retained untouched) by closing ALL 5
Codex #1 §266.3 offline-audit findings while preserving 100% of `v1`'s verified invariants:
  1. Historical-56 in-window `obs_spr` alias merging & unresolved-alias propagation (§266.3 #1):
     For ANY historical-56 ID appearing in the live window, preserves frozen historical alias edges,
     unions valid live in-window `obs_spr` edges, and sets `alias_metadata_resolved = old_ok and live_ok`,
     propagating newly malformed/unresolved rows to `hist_unresolved_alias_ids` while keeping already-
     proven HITs strictly ahead of UNKNOWN. Card #5's 12 IDs retain fail-closed absence handling.
  2. Exact Day-Level Representative Ordering `(release_day_utc, pdb_id)` (§266.3 #2):
     Sorts both tracks and cross-candidate exact-composition deduplication strictly by verified UTC
     calendar day `(init_rel[:10], pdb_id)` per `Pre-Lock v1.0 §1.2` (leaving `server_order_audit`
     separate on full timestamp `(init_rel, pdb_id)`).
  3. Safe Permutation Budget Guard Preventing `2000!` JSON Overflow (§266.3 #3):
     Computes `math.factorial(C_q)` ONLY when `total_ba1_chains <= CARD6_MAX_BA1_CHAINS` (`<= 8`, max `8!`).
     For mega-homomers (`total_ba1_chains > 8`, e.g., `2000+1` capsids), sets `perm_budget = None` and
     `perm_budget_status = "SKIPPED_TOTAL_BA1_CHAINS_GT_8"` while preserving `composition_sig_sha256`
     and `EXCLUDED_TOTAL_CHAIN_CAP` so full-window `json.dumps` never violates Python 3.11's 4300-digit
     int-str limit without loosening interpreter limits.
  4. Strict Non-Whitespace Identifier Validation & Sanitized Parser Exception Accounting (§266.3 #4):
     Rejects empty or whitespace-containing `assembly_id`, `entity_id`, and `asym_id` BEFORE set checks
     (`ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER`). Catches foreseeable parser/validator
     `(ValueError, RecursionError)` inside `call_checked` and returns a sanitized failure receipt
     preserving exact `post_sent`, `http_status`, `raw_bytes_len`, `total_response_bytes`, and logs
     (without double-counting bytes, leaking raw response text, or swallowing `AssertionError`).
  5. Honest Prior-Contact Stratification for Historical-56 Hits & Explicit Evidence/Time Anchors (§266.3 #5):
     Adds explicit `T_HIST56_EXPOSED_LEVEL_UNSPECIFIED` tier (never misclassifying historical-56 hits as
     `T0` and never speculating `T3/T4`), persists `prior_contact_evidence_sources` and
     `prior_contact_time_anchors_utc` per entry, and explicitly notes pure-count Path P2 selection-bias
     boundaries (§266.2).

Modes:
  - `--mock_self_test --out_json <path>` (STRICTLY OFFLINE, network hard-blocked, zero real Card #6 data!)
  - `--run_gate1_real --confirm_gate1_real_clash_only ...` (ONLY after Codex #1 approval!)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
PINNED_CARD5_G1V6_PATH = CARD5_DIR / "build_phase5_card5_gate1_cohort_v6.py"
PINNED_CARD5_G1V6_SHA256 = "7ef63bed63f7439d1e5debfa1889c881ab0af51d5ce259cc37e00a27cc63eac7"

PINNED_ENRICHED56_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"
PINNED_CARD5_BLIND12_RECON_SHA256 = "ae1baf7de4c9eb802cd7b3a21e7114df24776e44a0e00d17c2d3221b54d33d49"
PINNED_CARD5_GATE1_V6_RECEIPT_SHA256 = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"
PINNED_TAXONOMY_NODES_DMP_SHA256 = "8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96"

# Frozen Card #6 Hard Enrollment Caps (Pre-Lock v1.0 §1.2 + Errata v1.3–v1.4)
CARD6_MIN_PROT_ENTITIES_POS = 1
CARD6_MAX_PROT_ENTITIES_POS = 4
CARD6_MIN_RNA_ENTITIES_POS = 1
CARD6_MAX_RNA_ENTITIES_POS = 2
CARD6_MIN_BA1_CHAINS = 2
CARD6_MAX_BA1_CHAINS = 8
CARD6_MAX_PERM_BUDGET = 120
CARD6_MAX_BA1_LEN = 2000
CARD6_MIN_MAX_RNA_LEN = 25
CARD6_LOCALREL_DEV_IDS: frozenset[str] = frozenset({"9XZQ"})

CARD6_REASON_PRIORITY_ORDER: Tuple[str, ...] = (
    "1:EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE",
    "2:ELIGIBILITY_UNKNOWN_STRUCTURAL_CONTAINER",
    "3:EXCLUDED_FORBIDDEN_POLYMER_TYPE_OR_MISSING_POLY",
    "4:ELIGIBILITY_UNKNOWN_BA1_UNPROVEN_OR_CONTRADICTION",
    "5a:EXCLUDED_ENTITY_COUNT_CAP",
    "5b:EXCLUDED_TOTAL_CHAIN_CAP",
    "5c:ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE",
    "6a:EXCLUDED_BA1_LEN_GT_2000",
    "6b:EXCLUDED_MAX_RNA_LEN_LT_25",
    "6c:EXCLUDED_NONCANONICAL_OR_AMBIGUOUS_SEQ",
    "7:EXCLUDED_PERMUTATION_BUDGET_GT_120",
    "8a:EXCLUDED_VIRAL",
    "8b:ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC",
    "9:ELIGIBLE",
)

PURE_COUNT_P2_SELECTION_BIAS_NOTE = (
    "Under pure-count Path P2 (without polymer_monomer_count or Path P1 instance mapping), unique BA1 "
    "solvability requires all entry entities to be present in BA1 and either a single entity per polymer "
    "type or exactly 1 copy per multi-entity polymer type; multi-entity homomeric stoichiometries "
    "(e.g., 2:2:2) fail closed to ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES."
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _is_clean_nonws_id(val: Any) -> bool:
    """Strict identifier check (§266.3 #4): non-empty str with ZERO whitespace anywhere."""
    return type(val) is str and len(val) > 0 and (val == val.strip()) and (not any(ch.isspace() for ch in val))


def _load_verified_card5_g1v6() -> Any:
    if _sha256_file(PINNED_CARD5_G1V6_PATH) != PINNED_CARD5_G1V6_SHA256:
        raise RuntimeError("ERR_CARD5_G1V6_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("card5_gate1_v6_verified", str(PINNED_CARD5_G1V6_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_IMPORT_CARD5_G1V6")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. CARD #5 12-TARGET RECONCILIATION & PRIOR-CONTACT LEDGER LOADERS
# =============================================================================
def load_pinned_card5_12_exposure_records(
    recon_path: Path,
    expected_sha256: str,
    g1v6: Any,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    raw = recon_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("receipt_validity") != "VALID_BLIND12_RECONCILIATION_AND_MODEL_VIEW" or obj.get("overall_pass") is not True:
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_NOT_VALID")
    rows = obj.get("reconciliation_rows")
    if type(rows) is not list or len(rows) != 12:
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_COUNT_NOT_12")
    time_anchor = obj.get("post_sent_utc") if type(obj.get("post_sent_utc")) is str else obj.get("attempt_utc")
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for row in rows:
        cid = g1v6.normalize_pdb_id(row.get("pdb_id"))
        if cid in seen:
            raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_DUP_ID")
        seen.add(cid)
        csig = row.get("composition_sig_sha256")
        if type(csig) is not str or not g1v6._RE_SHA256_HEX.fullmatch(csig):
            raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_BAD_COMP_SIG")
        c_tot = row.get("ba1_total_instances")
        c_p = row.get("ba1_protein_instances")
        c_r = row.get("ba1_rna_instances")
        if not all(type(x) is int and x >= 1 for x in (c_tot, c_p, c_r)) or c_p + c_r != c_tot:
            raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_BAD_BA1_COUNTS")
        raw_edm = row.get("entity_digest_map")
        if type(raw_edm) is not list or len(raw_edm) == 0:
            raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_BAD_EDM")
        ent_pairs_set: Set[Tuple[str, str]] = set()
        for ed in raw_edm:
            npt = ed.get("norm_poly_type")
            csh = ed.get("canonical_seq_sha256")
            if npt not in ("proteinChain", "rnaSequence") or type(csh) is not str or not g1v6._RE_SHA256_HEX.fullmatch(csh):
                raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_BAD_EDM_ENTRY")
            ent_pairs_set.add((npt, csh))
        ent_pairs = sorted(ent_pairs_set)
        out.append({
            "canonical_pdb_id": cid,
            "source_ledger": "CARD5_EVALUATED_12",
            "alias_metadata_resolved": False,  # Updated from Pass-1 GraphQL iff present in window!
            "obs_spr_alias_edges": [],
            "ba1_status": "PROVEN_BA1",
            "ba1_composition_sig_sha256": csig,
            "necessary_incompatibility_profile": {
                "ba1_conflict_reasons": [],
                "has_unique_ba1_info": True,
                "n1_evidence_available": True,
                "ba1_total_instances": c_tot,
                "ba1_protein_instances": c_p,
                "ba1_rna_instances": c_r,
                "ba1_dna_instances": 0,
                "ba1_na_hybrid_instances": 0,
                "entry_entity_enumeration_proven_complete": True,
                "complete_entry_canonical_entity_set": [[pt, sh] for pt, sh in ent_pairs],
            },
        })
    return out, (time_anchor if type(time_anchor) is str else None)


def load_pinned_card5_gate1_window_id_set(
    gate1_v6_path: Path,
    expected_sha256: str,
    g1v6: Any,
) -> Tuple[Set[str], Optional[str]]:
    raw = gate1_v6_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("schema") != "phase5_card5_gate1_full_window_result_v6" or obj.get("overall_pass") is not True:
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_INVALID")
    rows = obj.get("per_entry_audit")
    if type(rows) is not list:
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_MISSING_ROWS")
    t_anc = obj.get("first_full_window_request_utc") if type(obj.get("first_full_window_request_utc")) is str else None
    return {g1v6.normalize_pdb_id(r["pdb_id"]) for r in rows}, t_anc


def build_unified_68id_exposure_ledger(
    enriched56_records: Sequence[Dict[str, Any]],
    card5_12_records: Sequence[Dict[str, Any]],
    *,
    win_aliases: Dict[str, Set[str]],
    cand_alias_resolved_map: Dict[str, bool],
    g1v6: Any,
) -> List[Dict[str, Any]]:
    """Merges audited 56-ID historical records + 12 evaluated Card #5 records (verifying exact
    disjointness). For BOTH historical-56 AND Card #5-12 entries present in the current window:
      - Historical-56 in-window: preserves frozen historical edges AND unions valid live `obs_spr`
        edges, setting `alias_metadata_resolved = old_ok and live_ok` (§266.3 #1!).
      - Card #5-12 in-window: merges live `obs_spr` edges and sets `alias_metadata_resolved = live_ok`
        (absent from window stays `False` fail-closed!)."""
    seen: Set[str] = set()
    merged: List[Dict[str, Any]] = []
    for hr in enriched56_records:
        cid = g1v6.normalize_pdb_id(hr["canonical_pdb_id"])
        if cid in seen:
            raise g1v6.Gate1SafeError("ERR_LEDGER68_DUP_IN_56")
        seen.add(cid)
        rec = dict(hr)
        rec["source_ledger"] = "HISTORICAL_56"
        old_edges = set(g1v6.normalize_pdb_id(x) for x in hr.get("obs_spr_alias_edges", []))
        old_res = bool(hr.get("alias_metadata_resolved", False))
        if cid in win_aliases:
            rec["obs_spr_alias_edges"] = sorted(old_edges | set(win_aliases[cid]))
            rec["alias_metadata_resolved"] = bool(old_res and cand_alias_resolved_map[cid])
        else:
            rec["obs_spr_alias_edges"] = sorted(old_edges)
            rec["alias_metadata_resolved"] = old_res
        merged.append(rec)

    for cr in card5_12_records:
        cid = g1v6.normalize_pdb_id(cr["canonical_pdb_id"])
        if cid in seen:
            raise g1v6.Gate1SafeError("ERR_LEDGER68_OVERLAP_BETWEEN_56_AND_12")
        seen.add(cid)
        rec = dict(cr)
        rec["source_ledger"] = "CARD5_EVALUATED_12"
        old_edges = set(g1v6.normalize_pdb_id(x) for x in cr.get("obs_spr_alias_edges", []))
        if cid in win_aliases:
            rec["obs_spr_alias_edges"] = sorted(old_edges | set(win_aliases[cid]))
            rec["alias_metadata_resolved"] = bool(cand_alias_resolved_map[cid])
        else:
            rec["obs_spr_alias_edges"] = sorted(old_edges)
            rec["alias_metadata_resolved"] = False
        merged.append(rec)
    return merged


# =============================================================================
# 2. CARD #6 PURE-COUNT PATH P2 EXACT BA1 SOLVER + SEALED PROOF
# =============================================================================
def _compute_ba1_proof_digest(
    entity_records_canon: Sequence[Dict[str, Any]],
    counts: Tuple[int, int, int, int],
    proof_mode: str,
    copy_vector: Dict[str, int],
) -> str:
    payload = {
        "entities": [[e["entity_id"], e["norm_poly_type"], e["can_len"], e["can_seq_sha256"]] for e in entity_records_canon],
        "counts_ent_tot_p_r": list(counts),
        "proof_mode": proof_mode,
        "copy_vector": sorted([[k, int(v)] for k, v in copy_vector.items()]),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def solve_card6_pure_count_ba1_exact(
    entity_records_canon: Sequence[Dict[str, Any]],
    *,
    c_ent: int,
    c_tot: int,
    c_p: int,
    c_r: int,
    local_ba1_evidence: Optional[Dict[str, int]] = None,
    node_budget: int = 500_000,
) -> Dict[str, Any]:
    prot_ents = [e for e in entity_records_canon if e["norm_poly_type"] == "proteinChain"]
    rna_ents = [e for e in entity_records_canon if e["norm_poly_type"] == "rnaSequence"]
    ordered = prot_ents + rna_ents
    n_p = len(prot_ents)
    n_all = len(ordered)
    eids_set = {e["entity_id"] for e in ordered}

    if (c_p + c_r) != c_tot or c_ent > c_tot or c_ent < 2 or c_ent > n_all or c_p < 1 or c_r < 1:
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_BA1_COUNT_CONTRADICTION", "classification": "EXACT_0"}

    if local_ba1_evidence is not None:
        if set(local_ba1_evidence.keys()) != eids_set:
            return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES", "classification": "BAD_EVIDENCE"}
        if any(type(v) is not int or v < 0 for v in local_ba1_evidence.values()):
            return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES", "classification": "BAD_EVIDENCE"}
        s_tot = sum(local_ba1_evidence.values())
        s_p = sum(local_ba1_evidence[e["entity_id"]] for e in prot_ents)
        s_r = sum(local_ba1_evidence[e["entity_id"]] for e in rna_ents)
        s_act = sum(1 for v in local_ba1_evidence.values() if v > 0)
        if s_tot == c_tot and s_p == c_p and s_r == c_r and s_act == c_ent:
            cvec = {e["entity_id"]: int(local_ba1_evidence[e["entity_id"]]) for e in ordered}
            mode = "PROVEN_PATH_P1_LOCAL_EVIDENCE"
            return {
                "proven": True, "status": mode, "classification": "EXACT_1",
                "copy_vector": cvec,
                "ba1_proof_digest_sha256": _compute_ba1_proof_digest(entity_records_canon, (c_ent, c_tot, c_p, c_r), mode, cvec),
            }
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_BA1_COUNT_CONTRADICTION", "classification": "EXACT_0"}

    found: List[Dict[str, int]] = []
    cur = [0] * n_all
    nodes_visited = 0
    exhausted = False

    def _dfs(pos: int, rem_p: int, rem_r: int, rem_act: int) -> None:
        nonlocal nodes_visited, exhausted
        if len(found) >= 2 or exhausted:
            return
        nodes_visited += 1
        if nodes_visited > node_budget:
            exhausted = True
            return
        if pos == n_all:
            if rem_p == 0 and rem_r == 0 and rem_act == 0:
                found.append({ordered[k]["entity_id"]: cur[k] for k in range(n_all)})
            return
        rem_slots = n_all - pos
        if rem_act < 0 or rem_act > rem_slots:
            return
        if pos < n_p:
            rem_p_slots = n_p - pos
            rem_r_slots = n_all - n_p
            min_r_act = 1 if rem_r > 0 else 0
            max_r_act = min(rem_r, rem_r_slots)
            min_p_act = max(1 if rem_p > 0 else 0, rem_act - max_r_act)
            max_p_act = min(rem_p, rem_p_slots, rem_act - min_r_act)
            if min_p_act > max_p_act:
                return
            if pos == n_p - 1:
                v = rem_p
                a = 1 if v > 0 else 0
                if rem_act - a < min_r_act or rem_act - a > max_r_act:
                    return
                cur[pos] = v
                _dfs(pos + 1, 0, rem_r, rem_act - a)
                return
            lo_v = 1 if min_p_act == rem_p_slots else 0
            for v in range(lo_v, rem_p + 1):
                a = 1 if v > 0 else 0
                if rem_act - a < min_r_act or rem_act - a > (rem_p_slots - 1) + max_r_act:
                    continue
                if rem_p - v < max(0, min_p_act - a):
                    break
                cur[pos] = v
                _dfs(pos + 1, rem_p - v, rem_r, rem_act - a)
                if len(found) >= 2 or exhausted:
                    return
        else:
            if rem_p != 0:
                return
            rem_r_slots = n_all - pos
            if rem_act < (1 if rem_r > 0 else 0) or rem_act > min(rem_r, rem_r_slots):
                return
            if pos == n_all - 1:
                v = rem_r
                a = 1 if v > 0 else 0
                if rem_act - a != 0:
                    return
                cur[pos] = v
                _dfs(pos + 1, 0, 0, 0)
                return
            lo_v = 1 if rem_act == rem_r_slots else 0
            for v in range(lo_v, rem_r + 1):
                a = 1 if v > 0 else 0
                if rem_act - a < 0 or rem_act - a > rem_r_slots - 1:
                    continue
                if rem_r - v < rem_act - a:
                    break
                cur[pos] = v
                _dfs(pos + 1, 0, rem_r - v, rem_act - a)
                if len(found) >= 2 or exhausted:
                    return

    _dfs(0, c_p, c_r, c_ent)

    if len(found) >= 2:
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES", "classification": "AT_LEAST_2_AMBIGUOUS", "nodes_visited": nodes_visited}
    if exhausted:
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_SOLVER_RESOURCE_EXHAUSTED", "classification": "RESOURCE_EXHAUSTED_UNKNOWN", "nodes_visited": nodes_visited}
    if len(found) == 0:
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_BA1_COUNT_CONTRADICTION", "classification": "EXACT_0", "nodes_visited": nodes_visited}

    cvec = found[0]
    mode = "PROVEN_PATH_P2_PURE_COUNT_UNIQUE"
    return {
        "proven": True, "status": mode, "classification": "EXACT_1",
        "copy_vector": cvec, "nodes_visited": nodes_visited,
        "ba1_proof_digest_sha256": _compute_ba1_proof_digest(entity_records_canon, (c_ent, c_tot, c_p, c_r), mode, cvec),
    }


def verify_sealed_ba1_proof_before_eligibility(
    entity_records_canon: Sequence[Dict[str, Any]],
    counts: Tuple[int, int, int, int],
    proof: Dict[str, Any],
    *,
    local_ba1_evidence: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    if not proof.get("proven"):
        raise RuntimeError("ERR_VERIFY_UNPROVEN_BA1_PROOF")
    c_ent, c_tot, c_p, c_r = counts
    cvec = proof["copy_vector"]
    expected_dig = _compute_ba1_proof_digest(entity_records_canon, counts, proof["status"], cvec)
    if expected_dig != proof.get("ba1_proof_digest_sha256"):
        raise RuntimeError("ERR_BA1_PROOF_DIGEST_TAMPERED")
    recheck = solve_card6_pure_count_ba1_exact(
        entity_records_canon, c_ent=c_ent, c_tot=c_tot, c_p=c_p, c_r=c_r, local_ba1_evidence=local_ba1_evidence,
    )
    if (not recheck.get("proven")) or recheck["copy_vector"] != cvec or recheck["ba1_proof_digest_sha256"] != expected_dig:
        raise RuntimeError("ERR_BA1_PROOF_RECHECK_MISMATCH")
    return dict(cvec)


# =============================================================================
# 3. HONEST PRIOR-CONTACT STRATIFICATION WITH EVIDENCE SOURCES & TIME ANCHORS (§266.3 #5)
# =============================================================================
def classify_prior_contact_tier_v2(
    cid: str,
    *,
    card5_12_ids: Set[str],
    hist56_direct_ids: Set[str],
    card5_gate1_window_ids: Set[str],
    localrel_dev_ids: Set[str],
    has_out_of_scope_historical_unknown: bool,
    card5_12_time_anchor_utc: Optional[str],
    card5_gate1_time_anchor_utc: Optional[str],
    enriched56_sha256: str,
    card5_12_recon_sha256: str,
    card5_gate1_receipt_sha256: str,
) -> Tuple[str, Dict[str, bool], List[str], Dict[str, Optional[str]]]:
    """Errata v1.1 E1 + Codex #1 §266.3 #5:
    - Adds explicit `T_HIST56_EXPOSED_LEVEL_UNSPECIFIED` so historical-56 direct hits are NEVER
      contradictorily tagged `T0` and NEVER speculatively upgraded to `T3/T4`;
    - Explicitly records `prior_contact_evidence_sources` and `prior_contact_time_anchors_utc`;
    - Preserves `flag_out_of_scope_historical_unknown` independently (so `T0` explicitly means
      `NO_CONTACT_ESTABLISHED_IN_AUDITED_SOURCES`, NOT proven zero contact!)."""
    f_t5 = cid in localrel_dev_ids
    f_t4 = cid in card5_12_ids
    f_t3 = cid in card5_12_ids
    f_hist56 = cid in hist56_direct_ids
    f_t2 = cid in card5_gate1_window_ids
    f_t1 = False  # No metadata-only-without-sequence-processing receipt exists in audited sources

    sources: List[str] = []
    anchors: Dict[str, Optional[str]] = {}
    if f_t5:
        sources.append("LOCALREL_DEV_CHIRAL_SIGN_CHECK_9XZQ")
        anchors["localrel_dev_check_utc"] = "2026-12-30T03:04:00Z"
    if f_t4:
        sources.append(f"CARD5_EVALUATED_12_RECON:{card5_12_recon_sha256[:12]}")
        anchors["card5_12_blind_fetch_utc"] = card5_12_time_anchor_utc
    if f_hist56:
        sources.append(f"HISTORICAL_56_LEDGER:{enriched56_sha256[:12]}")
        anchors["historical_56_contact_utc"] = "UNKNOWN_PRE_LEDGER"
    if f_t2:
        sources.append(f"CARD5_GATE1_V6_WINDOW:{card5_gate1_receipt_sha256[:12]}")
        anchors["card5_gate1_window_utc"] = card5_gate1_time_anchor_utc
    if has_out_of_scope_historical_unknown:
        anchors["out_of_scope_historical_utc"] = "UNKNOWN_UNBOUNDED"

    if f_t5:
        tier = "T5_USED_FOR_LOCALREL_DEV"
    elif f_t4:
        tier = "T4_SCORE_OR_REF_VISIBLE"
    elif f_t3:
        tier = "T3_USED_FOR_PREDICTION_OR_INPUT_FETCHED"
    elif f_hist56:
        tier = "T_HIST56_EXPOSED_LEVEL_UNSPECIFIED"
    elif f_t2:
        tier = "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1"
    elif f_t1:
        tier = "T1_METADATA_ONLY_VISIBLE"
    else:
        tier = "T0_PRIOR_CONTACT_NOT_ESTABLISHED_IN_AUDITED_SOURCES"

    bitmask = {
        "flag_t5_used_for_localrel_dev": f_t5,
        "flag_t4_score_or_ref_visible": f_t4,
        "flag_t3_used_for_prediction_or_input_fetched": f_t3,
        "flag_hist56_direct_exposed_level_unspecified": f_hist56,
        "flag_t2_machine_processed_public_content_card5_gate1": f_t2,
        "flag_t1_metadata_only_visible": f_t1,
        "flag_out_of_scope_historical_unknown": bool(has_out_of_scope_historical_unknown),
    }
    return tier, bitmask, sources, anchors


def _finalize_card6_full_frame_pool(
    track_name: str,
    sorted_ids: Sequence[str],
    per_entry: Dict[str, Dict[str, Any]],
    disp_key: str,
) -> Dict[str, Any]:
    """Deduplicates qualified entries in exact `(release_day_utc, pdb_id)` order (§266.3 #2) by copy-
    aware BA1 `composition_sig_sha256` WITHOUT premature `N_cap=12` truncation."""
    qual_pre = [per_entry[cid] for cid in sorted_ids if per_entry[cid][disp_key] == "QUALIFIED_PRE_DEDUP"]
    seen_comp: Dict[str, str] = {}
    qual_dedup: List[Dict[str, Any]] = []
    dedup_map: Dict[str, Tuple[str, Optional[str]]] = {}
    for rec in qual_pre:
        csig = rec["composition_sig_sha256"]
        assert csig is not None
        if csig in seen_comp:
            dedup_map[rec["pdb_id"]] = ("REMOVED_EXACT_COMPOSITION_DUPLICATE", seen_comp[csig])
            rec[disp_key] = "DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION"
        else:
            seen_comp[csig] = rec["pdb_id"]
            dedup_map[rec["pdb_id"]] = ("UNIQUE_KEPT", None)
            rec[disp_key] = "QUALIFIED_FULL_FRAME_POOL"
            qual_dedup.append(rec)

    disp_counts: Dict[str, int] = {}
    for cid in sorted_ids:
        d = per_entry[cid][disp_key]
        disp_counts[d] = disp_counts.get(d, 0) + 1

    n_dedup = len(qual_dedup)
    return {
        "track_name": track_name,
        "pool_status": "COMPLETE_FULL_FRAME_POOL_NONEMPTY" if n_dedup > 0 else "COMPLETE_FULL_FRAME_POOL_EMPTY",
        "estimand_status": "PRE_QUOTA_FULL_FRAME_POOL_PENDING_GATE2_CLUSTER_QUOTA" if n_dedup > 0 else "NO_ESTIMAND",
        "pre_dedup_qualified_count": len(qual_pre),
        "pre_quota_dedup_eligible_count": n_dedup,
        "pre_quota_dedup_eligible_ids": [r["pdb_id"] for r in qual_dedup],
        "disposition_counts": dict(sorted(disp_counts.items())),
        "dedup_map": {k: {"status": v[0], "duplicate_of": v[1]} for k, v in sorted(dedup_map.items())},
    }


def _evaluate_card6_dual_track_gate1_v2(
    *,
    g1v6: Any,
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    p1_gql_batches: List[Dict[str, Any]],
    p2_gql_batches: List[Dict[str, Any]],
    p1_raw_by_id: Dict[str, Dict[str, Any]],
    p1_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]],
    p2_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]],
    request_logs: List[Dict[str, Any]],
    total_response_bytes: int,
    enriched56_records: Sequence[Dict[str, Any]],
    enriched56_sha256: str,
    card5_12_records: Sequence[Dict[str, Any]],
    card5_12_recon_sha256: str,
    card5_12_time_anchor_utc: Optional[str],
    card5_gate1_window_ids: Set[str],
    card5_gate1_receipt_sha256: str,
    card5_gate1_time_anchor_utc: Optional[str],
    taxonomy_resolver: Callable[[int], Optional[bool]],
    proven_ba1_evidence_by_id: Optional[Dict[str, Dict[str, int]]] = None,
    expected_ledger68_count: Optional[int] = None,
    has_unbounded_out_of_scope_gaps: bool = True,
    strict_server_order: bool = False,
) -> Dict[str, Any]:
    win_start_dt = g1v6.parse_strict_utc_timestamp(g1v6.LOCKED_WINDOW_START_UTC)
    win_end_dt = g1v6.parse_strict_utc_timestamp(g1v6.LOCKED_WINDOW_END_UTC)

    p1_ids: List[str] = s1["ids"]
    p2_ids: List[str] = s2["ids"]
    if p2_ids != p1_ids or s2["total_count"] != s1["total_count"] or p2_rev_map != p1_rev_map:
        raise g1v6.Gate1SafeError("ERR_BATCH_REVISION_OR_WINDOW_DRIFT")

    # Separate server-order audit on exact timestamp (init_rel, cid)
    server_order_audit = g1v6.audit_search_server_return_order(p1_ids, p1_rev_map)
    if strict_server_order and not server_order_audit["exact_asc_release_id_order"]:
        raise g1v6.Gate1SafeError("ERR_SEARCH_SERVER_ORDER_INVERSION")

    norm_ev_map: Dict[str, Dict[str, int]] = {}
    if proven_ba1_evidence_by_id is not None:
        for rk, rv in proven_ba1_evidence_by_id.items():
            nk = g1v6.normalize_pdb_id(rk)
            if nk in norm_ev_map or type(rv) is not dict:
                raise g1v6.Gate1SafeError("ERR_INVALID_LOCAL_BA1_EVIDENCE")
            clean_ev: Dict[str, int] = {}
            for ek, cnt in rv.items():
                if not _is_clean_nonws_id(ek) or type(cnt) is not int or cnt < 0:
                    raise g1v6.Gate1SafeError("ERR_INVALID_LOCAL_BA1_EVIDENCE_VALUE")
                clean_ev[ek] = cnt
            norm_ev_map[nk] = clean_ev

    win_aliases: Dict[str, Set[str]] = {}
    cand_alias_resolved_map: Dict[str, bool] = {}
    for cid in p1_ids:
        als, al_res = g1v6._extract_obs_spr_aliases_checked(cid, p1_raw_by_id[cid]["pdbx_database_PDB_obs_spr"])
        win_aliases[cid] = als
        cand_alias_resolved_map[cid] = al_res

    ledger68_records = build_unified_68id_exposure_ledger(
        enriched56_records, card5_12_records,
        win_aliases=win_aliases, cand_alias_resolved_map=cand_alias_resolved_map, g1v6=g1v6,
    )
    if expected_ledger68_count is not None and len(ledger68_records) != expected_ledger68_count:
        raise g1v6.Gate1SafeError("ERR_LEDGER68_COUNT_MISMATCH")

    hist56_direct_ids = {g1v6.normalize_pdb_id(r["canonical_pdb_id"]) for r in enriched56_records}
    card5_12_ids = {g1v6.normalize_pdb_id(r["canonical_pdb_id"]) for r in card5_12_records}

    node_to_comp, comp_to_win, exposed_comps = g1v6._build_alias_closure(win_aliases, ledger68_records)
    hist_unresolved_alias_ids = sorted(
        hr["canonical_pdb_id"] for hr in ledger68_records if not hr.get("alias_metadata_resolved", True)
    )

    # §266.3 #2: Sort strictly by verified UTC calendar day `(release_day_utc, pdb_id)` per Pre-Lock v1.0 §1.2!
    sorted_ids = sorted(p1_ids, key=lambda cid: (p1_rev_map[cid][1][:10], cid))
    per_entry: Dict[str, Dict[str, Any]] = {}

    for cid in sorted_ids:
        raw_ent = p1_raw_by_id[cid]
        cids = raw_ent["rcsb_entry_container_identifiers"]
        container_entry_id = g1v6.normalize_pdb_id(cids["entry_id"])
        status_code, init_rel, rev_dt, maj_r, min_r = p1_rev_map[cid]
        init_dt = g1v6.parse_strict_utc_timestamp(init_rel)

        contact_tier, contact_bitmask, contact_sources, contact_anchors = classify_prior_contact_tier_v2(
            cid,
            card5_12_ids=card5_12_ids,
            hist56_direct_ids=hist56_direct_ids,
            card5_gate1_window_ids=card5_gate1_window_ids,
            localrel_dev_ids=set(CARD6_LOCALREL_DEV_IDS),
            has_out_of_scope_historical_unknown=has_unbounded_out_of_scope_gaps,
            card5_12_time_anchor_utc=card5_12_time_anchor_utc,
            card5_gate1_time_anchor_utc=card5_gate1_time_anchor_utc,
            enriched56_sha256=enriched56_sha256,
            card5_12_recon_sha256=card5_12_recon_sha256,
            card5_gate1_receipt_sha256=card5_gate1_receipt_sha256,
        )

        # Priority 2: Structural container + strict non-whitespace ID verification (§266.3 #4!)
        struct_err: Optional[str] = None
        c_asm_ids = cids["assembly_ids"]
        c_pe_ids = cids["polymer_entity_ids"]
        asms = raw_ent["assemblies"]
        pes = raw_ent["polymer_entities"]
        if container_entry_id != cid:
            struct_err = "ELIGIBILITY_UNKNOWN_CONTAINER_ID_MISMATCH"
        elif c_asm_ids is None or asms is None:
            struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISSING"
        elif any(not _is_clean_nonws_id(aid) for aid in c_asm_ids):
            struct_err = "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
        elif len(c_asm_ids) != len(set(c_asm_ids)):
            struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
        else:
            asm_actual = [a["rcsb_assembly_container_identifiers"]["assembly_id"] for a in asms]
            if any(not _is_clean_nonws_id(aid) for aid in asm_actual):
                struct_err = "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
            elif len(asm_actual) != len(set(asm_actual)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
            elif set(asm_actual) != set(c_asm_ids):
                struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISMATCH"
            elif c_pe_ids is None or pes is None:
                struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISSING"
            elif any(not _is_clean_nonws_id(eid) for eid in c_pe_ids):
                struct_err = "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
            elif len(c_pe_ids) != len(set(c_pe_ids)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ENTITY_ID"
            else:
                pe_actual = [pe["rcsb_polymer_entity_container_identifiers"]["entity_id"] for pe in pes]
                if any(not _is_clean_nonws_id(eid) for eid in pe_actual):
                    struct_err = "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
                elif len(pe_actual) != len(set(pe_actual)) or set(pe_actual) != set(c_pe_ids):
                    struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISMATCH"
                else:
                    all_asyms: List[str] = []
                    for pe in pes:
                        al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
                        if al is None or len(al) == 0:
                            struct_err = "ELIGIBILITY_UNKNOWN_INVALID_ASYM_IDS"
                            break
                        if any(not _is_clean_nonws_id(aid) for aid in al):
                            struct_err = "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
                            break
                        if len(al) != len(set(al)):
                            struct_err = "ELIGIBILITY_UNKNOWN_INVALID_ASYM_IDS"
                            break
                        all_asyms.extend(al)
                    if struct_err is None and len(all_asyms) != len(set(all_asyms)):
                        struct_err = "ELIGIBILITY_UNKNOWN_SHARED_ASYM_ACROSS_ENTITIES"

        ba1_proof_mode = "NOT_EVALUATED"
        ba1_proof_digest: Optional[str] = None
        proven_ba1_profile: Optional[Dict[str, Any]] = None
        comp_sig: Optional[str] = None
        total_ba1_len: Optional[int] = None
        max_rna_len: Optional[int] = None
        total_ba1_chains: Optional[int] = None
        n_prot_pos: Optional[int] = None
        n_rna_pos: Optional[int] = None
        perm_budget: Optional[int] = None
        perm_budget_status = "NOT_EVALUATED"
        ba1_copy_vector_audit: Optional[Dict[str, int]] = None
        mono_matches_sum: Optional[bool] = None
        elig_status = "ELIGIBLE"

        if status_code != "REL" or not (win_start_dt <= init_dt < win_end_dt):
            elig_status = "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
        elif struct_err is not None:
            elig_status = struct_err
        else:
            ent_canon: List[Dict[str, Any]] = []
            entry_poly_err: Optional[str] = None
            has_forb_entry_poly = False
            for pe in sorted(pes or [], key=lambda x: x["rcsb_polymer_entity_container_identifiers"]["entity_id"]):
                eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
                ep = pe["entity_poly"]
                if ep is None or ep["type"] is None:
                    if entry_poly_err is None:
                        entry_poly_err = "ELIGIBILITY_UNKNOWN_MISSING_ENTITY_POLY"
                    continue
                pt = ep["type"]
                if pt == "polypeptide(L)":
                    norm_pt = "proteinChain"
                elif pt == "polyribonucleotide":
                    norm_pt = "rnaSequence"
                else:
                    has_forb_entry_poly = True
                    continue
                full_clean = g1v6.strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"])
                can_clean = g1v6.strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"])
                can_sha = hashlib.sha256(can_clean.encode("utf-8")).hexdigest() if can_clean is not None else None
                can_len = len(can_clean) if can_clean is not None else None
                ent_canon.append({
                    "entity_id": eid,
                    "norm_poly_type": norm_pt,
                    "full_clean": full_clean,
                    "can_clean": can_clean,
                    "can_len": can_len,
                    "can_seq_sha256": can_sha,
                    "raw_pe": pe,
                })

            if has_forb_entry_poly:
                elig_status = "EXCLUDED_FORBIDDEN_POLYMER_TYPE"
            elif entry_poly_err is not None:
                elig_status = entry_poly_err
            else:
                asm1_list = [a for a in (asms or []) if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
                if "1" not in (c_asm_ids or []) or len(asm1_list) != 1:
                    elig_status = "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
                else:
                    ainfo = asm1_list[0]["rcsb_assembly_info"]
                    req6 = (
                        "polymer_entity_count", "polymer_entity_instance_count",
                        "polymer_entity_instance_count_protein", "polymer_entity_instance_count_RNA",
                        "polymer_entity_instance_count_DNA", "polymer_entity_instance_count_nucleic_acid_hybrid",
                    )
                    if any(type(ainfo.get(k)) is not int for k in req6):
                        elig_status = "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES"
                    else:
                        c_ent = ainfo["polymer_entity_count"]
                        c_tot = ainfo["polymer_entity_instance_count"]
                        c_p = ainfo["polymer_entity_instance_count_protein"]
                        c_r = ainfo["polymer_entity_instance_count_RNA"]
                        c_dna = ainfo["polymer_entity_instance_count_DNA"]
                        c_hyb = ainfo["polymer_entity_instance_count_nucleic_acid_hybrid"]
                        c_mono = ainfo.get("polymer_monomer_count")
                        if c_dna > 0 or c_hyb > 0 or (c_p + c_r) < c_tot or c_p < 1 or c_r < 1:
                            elig_status = "EXCLUDED_FORBIDDEN_POLYMER_TYPE"
                        else:
                            proof = solve_card6_pure_count_ba1_exact(
                                ent_canon, c_ent=c_ent, c_tot=c_tot, c_p=c_p, c_r=c_r,
                                local_ba1_evidence=norm_ev_map.get(cid),
                            )
                            ba1_proof_mode = proof["status"]
                            if not proof["proven"]:
                                elig_status = proof["status"]
                            else:
                                ba1_copies = verify_sealed_ba1_proof_before_eligibility(
                                    ent_canon, (c_ent, c_tot, c_p, c_r), proof,
                                    local_ba1_evidence=norm_ev_map.get(cid),
                                )
                                ba1_proof_digest = proof["ba1_proof_digest_sha256"]
                                ba1_copy_vector_audit = dict(ba1_copies)

                                pos_ents = [e for e in ent_canon if ba1_copies[e["entity_id"]] > 0]
                                pos_prot = [e for e in pos_ents if e["norm_poly_type"] == "proteinChain"]
                                pos_rna = [e for e in pos_ents if e["norm_poly_type"] == "rnaSequence"]
                                n_prot_pos = len(pos_prot)
                                n_rna_pos = len(pos_rna)
                                total_ba1_chains = sum(ba1_copies[e["entity_id"]] for e in ent_canon)

                                missing_seq = any(e["can_clean"] is None for e in pos_ents)
                                noncanon_seq = False
                                viral_hit = False
                                tax_unk = False
                                if not missing_seq:
                                    total_ba1_len = sum(ba1_copies[e["entity_id"]] * int(e["can_len"]) for e in pos_ents)
                                    max_rna_len = max((int(e["can_len"]) for e in pos_rna), default=0)
                                    if type(c_mono) is int:
                                        mono_matches_sum = (c_mono == total_ba1_len)

                                    collapsed_counts: Dict[Tuple[str, str], int] = defaultdict(int)
                                    for e in pos_ents:
                                        c_e = ba1_copies[e["entity_id"]]
                                        cc = str(e["can_clean"])
                                        fc = e["full_clean"]
                                        sh = str(e["can_seq_sha256"])
                                        collapsed_counts[(e["norm_poly_type"], sh)] += c_e
                                        if e["norm_poly_type"] == "proteinChain":
                                            if fc is None or fc != cc or not set(cc).issubset(g1v6.ALLOWED_CANONICAL_AA):
                                                noncanon_seq = True
                                        else:
                                            if fc is None or fc != cc or not set(cc).issubset(g1v6.ALLOWED_CANONICAL_RNA):
                                                noncanon_seq = True
                                        pe = e["raw_pe"]
                                        pe_meta = pe["rcsb_polymer_entity"]
                                        src_part = pe_meta["rcsb_source_part_count"] if pe_meta is not None else None
                                        orgs = pe["rcsb_entity_source_organism"]
                                        if src_part != 1 or orgs is None or len(orgs) == 0:
                                            tax_unk = True
                                        else:
                                            for org in orgs:
                                                tid = org["ncbi_taxonomy_id"]
                                                if tid is None:
                                                    tax_unk = True
                                                else:
                                                    vf = taxonomy_resolver(tid)
                                                    if vf is True:
                                                        viral_hit = True
                                                    elif vf is None:
                                                        tax_unk = True

                                    ms_sorted = sorted([[k[0], k[1], v] for k, v in collapsed_counts.items()])
                                    comp_sig = hashlib.sha256(json.dumps(ms_sorted, separators=(",", ":")).encode("utf-8")).hexdigest()
                                    proven_ba1_profile = {
                                        "comp_sig_sha256": comp_sig,
                                        "protein_instances": c_p,
                                        "rna_instances": c_r,
                                        "total_instances": c_tot,
                                        "active_canonical_entity_set": sorted(collapsed_counts.keys()),
                                    }
                                    # §266.3 #3: Compute factorial ONLY within chain cap <= 8 (max 8! = 40320);
                                    # NEVER compute 2000! and crash Python 3.11 json.dumps!
                                    if total_ba1_chains <= CARD6_MAX_BA1_CHAINS:
                                        pb = 1
                                        for cq in collapsed_counts.values():
                                            pb *= math.factorial(cq)
                                        perm_budget = pb
                                        perm_budget_status = "COMPUTED_EXACT"
                                    else:
                                        perm_budget = None
                                        perm_budget_status = "SKIPPED_TOTAL_BA1_CHAINS_GT_8"

                                if not (CARD6_MIN_PROT_ENTITIES_POS <= n_prot_pos <= CARD6_MAX_PROT_ENTITIES_POS
                                        and CARD6_MIN_RNA_ENTITIES_POS <= n_rna_pos <= CARD6_MAX_RNA_ENTITIES_POS):
                                    elig_status = "EXCLUDED_ENTITY_COUNT_CAP"
                                elif not (CARD6_MIN_BA1_CHAINS <= total_ba1_chains <= CARD6_MAX_BA1_CHAINS):
                                    elig_status = "EXCLUDED_TOTAL_CHAIN_CAP"
                                elif missing_seq:
                                    elig_status = "ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE"
                                elif total_ba1_len is not None and total_ba1_len > CARD6_MAX_BA1_LEN:
                                    elig_status = "EXCLUDED_BA1_LEN_GT_2000"
                                elif max_rna_len is not None and max_rna_len < CARD6_MIN_MAX_RNA_LEN:
                                    elig_status = "EXCLUDED_MAX_RNA_LEN_LT_25"
                                elif noncanon_seq:
                                    elig_status = "EXCLUDED_NONCANONICAL_OR_AMBIGUOUS_SEQ"
                                elif perm_budget is not None and perm_budget > CARD6_MAX_PERM_BUDGET:
                                    elig_status = "EXCLUDED_PERMUTATION_BUDGET_GT_120"
                                elif viral_hit:
                                    elig_status = "EXCLUDED_VIRAL"
                                elif tax_unk:
                                    elig_status = "ELIGIBILITY_UNKNOWN_TAXONOMY_OR_SYNTHETIC"
                                else:
                                    elig_status = "ELIGIBLE"

        comp_id = node_to_comp[cid]
        flag_direct = comp_id in exposed_comps
        flag_ambig = len(comp_to_win.get(comp_id, set())) > 1
        unk_id_reasons: List[str] = []
        if not cand_alias_resolved_map[cid]:
            unk_id_reasons.append("CANDIDATE_ALIAS_METADATA_UNRESOLVED")
        if flag_ambig:
            unk_id_reasons.append("WINDOW_ALIAS_IDENTITY_AMBIGUITY")
        for hid in hist_unresolved_alias_ids:
            unk_id_reasons.append(f"LEDGER68_ALIAS_METADATA_UNRESOLVED:{hid}")
        if flag_direct:
            id_path = "HIT"
        elif unk_id_reasons:
            id_path = "UNKNOWN"
        else:
            id_path = "RULED_OUT_WITHIN_DECLARED_OBS_SPR_SCOPE"

        comp_hit = False
        comp_hit_sources: List[str] = []
        unk_comp_reasons: List[str] = []
        if proven_ba1_profile is None:
            unk_comp_reasons.append("CANDIDATE_BA1_UNPROVEN")
        else:
            for hr in ledger68_records:
                st, rsn = g1v6._eval_ba1_collision_contrapositives(proven_ba1_profile, hr)
                if st == "EXACT_MATCH":
                    comp_hit = True
                    comp_hit_sources.append(hr["canonical_pdb_id"])
                elif st == "UNKNOWN":
                    unk_comp_reasons.append(f"{hr['canonical_pdb_id']}:{rsn}")
        if comp_hit:
            comp_path = "HIT"
        elif unk_comp_reasons:
            comp_path = "UNKNOWN"
        else:
            comp_path = "RULED_OUT_WITHIN_68"

        if id_path == "HIT":
            t1_exp_primary = "EXPOSED_DIRECT_ID_OR_ALIAS_68"
            t2_exp_primary = "EXPOSED_DIRECT_ID_OR_ALIAS_68"
        elif comp_path == "HIT":
            t1_exp_primary = "EXPOSED_EXACT_COMPOSITION_DERIVED_68"
            t2_exp_primary = "EXPOSED_EXACT_COMPOSITION_DERIVED_68"
        elif id_path == "UNKNOWN" or comp_path == "UNKNOWN":
            t1_exp_primary = "ISOLATED_EXPOSURE_UNKNOWN"
            t2_exp_primary = "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER68"
        else:
            t2_exp_primary = "NOT_DETECTED_IN_AUDITED_68ID_LEDGER"
            if has_unbounded_out_of_scope_gaps or contact_bitmask["flag_t2_machine_processed_public_content_card5_gate1"]:
                t1_exp_primary = "ISOLATED_PRIOR_CONTACT_OR_OUT_OF_SCOPE_UNKNOWN"
            else:
                t1_exp_primary = "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER"

        def _pre_dedup_disp(exp_prim: str, not_det_lbl: str) -> str:
            if elig_status == "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE":
                return "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
            if exp_prim == "EXPOSED_DIRECT_ID_OR_ALIAS_68":
                return "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"
            if exp_prim == "EXPOSED_EXACT_COMPOSITION_DERIVED_68":
                return "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68"
            if exp_prim != not_det_lbl:
                return exp_prim
            if elig_status != "ELIGIBLE":
                return elig_status
            return "QUALIFIED_PRE_DEDUP"

        t1_disp = _pre_dedup_disp(t1_exp_primary, "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER")
        t2_disp = _pre_dedup_disp(t2_exp_primary, "NOT_DETECTED_IN_AUDITED_68ID_LEDGER")

        per_entry[cid] = {
            "pdb_id": cid,
            "initial_release_utc": init_rel,
            "release_day_utc": init_rel[:10],
            "revision": f"{maj_r}.{min_r}",
            "alias_component_id": comp_id,
            "prior_contact_primary_tier": contact_tier,
            "prior_contact_bitmask": contact_bitmask,
            "prior_contact_evidence_sources": contact_sources,
            "prior_contact_time_anchors_utc": contact_anchors,
            "raw_exposure_flags": {
                "identity_path_within_68": id_path,
                "composition_path_within_68": comp_path,
                "flag_direct_id_or_alias_68": flag_direct,
                "flag_exact_composition_derived_68": comp_hit,
                "comp_hit_sources_68": sorted(comp_hit_sources),
                "flag_alias_window_ambiguity": flag_ambig,
                "flag_candidate_alias_metadata_resolved": cand_alias_resolved_map[cid],
                "flag_out_of_scope_unbounded_gaps_present": bool(has_unbounded_out_of_scope_gaps),
            },
            "unknown_reasons_identity_68": sorted(unk_id_reasons),
            "unknown_reasons_composition_68": sorted(unk_comp_reasons),
            "track1_exposure_primary": t1_exp_primary,
            "track2_exposure_primary": t2_exp_primary,
            "ba1_proof_mode": ba1_proof_mode,
            "ba1_proof_digest_sha256": ba1_proof_digest,
            "ba1_copy_vector": ba1_copy_vector_audit,
            "n_prot_entities_pos": n_prot_pos,
            "n_rna_entities_pos": n_rna_pos,
            "total_ba1_chains": total_ba1_chains,
            "perm_budget": perm_budget,
            "perm_budget_status": perm_budget_status,
            "total_ba1_len": total_ba1_len,
            "max_rna_len": max_rna_len,
            "polymer_monomer_count_matches_canonical_sum_audit_only": mono_matches_sum,
            "composition_sig_sha256": comp_sig,
            "eligibility_status": elig_status,
            "track1_final_disposition": t1_disp,
            "track2_final_disposition": t2_disp,
        }

    track1_summary = _finalize_card6_full_frame_pool("track1_strict_clean", sorted_ids, per_entry, "track1_final_disposition")
    track2_summary = _finalize_card6_full_frame_pool("track2_ledger68_desc", sorted_ids, per_entry, "track2_final_disposition")
    overlap_n = len(set(track1_summary["pre_quota_dedup_eligible_ids"]).intersection(set(track2_summary["pre_quota_dedup_eligible_ids"])))

    per_stage_counts: Dict[str, Dict[str, int]] = {}
    for stg in g1v6.STAGE_ORDER:
        rows = [r for r in request_logs if r["stage"] == stg]
        per_stage_counts[stg] = {
            "attempts": len(rows),
            "posts_sent": sum(1 for r in rows if r["post_sent"]),
            "parsed_ok": sum(1 for r in rows if r.get("response_parsed_ok", False)),
            "passed": sum(1 for r in rows if r["pass_ok"]),
        }
    tier_counts: Dict[str, int] = {}
    for cid in sorted_ids:
        t = per_entry[cid]["prior_contact_primary_tier"]
        tier_counts[t] = tier_counts.get(t, 0) + 1

    return {
        "schema": "phase5_card6_gate1_full_window_result_v2",
        "window_process_state": "COMPLETE_ENUMERATION_COMPLETED",
        "evaluation_state": "NOT_YET_EXECUTED",
        "receipt_validity": "VALID_CARD6_GATE1_FULL_FRAME_PRE_QUOTA_POOL",
        "overall_pass": True,
        "error_code": "OK",
        "consistency_mode": "TWO_PASS_OBSERVED_ID_AND_REVISION_CONSISTENCY_ONLY",
        "window_utc": [g1v6.LOCKED_WINDOW_START_UTC, g1v6.LOCKED_WINDOW_END_UTC],
        "window_naming_disclosure": "RETROSPECTIVE_RELEASE_CALENDAR_WINDOW_NOT_PROVEN_POST_CUTOFF",
        "dedup_ordering_key": "UTC_RELEASE_DAY_THEN_PDB_ID",
        "pure_count_p2_selection_bias_disclosure": PURE_COUNT_P2_SELECTION_BIAS_NOTE,
        "obs_spr_null_dual_disclosure": {
            "conditional_frozen_receipt_track2": "assumes_obs_spr_null_means_empty_alias_list",
            "strict_unknown_interpretation": "N=0_NO_ESTIMAND_without_obs_spr_null_assumption",
        },
        "card6_locked_caps": {
            "prot_entities_pos": [CARD6_MIN_PROT_ENTITIES_POS, CARD6_MAX_PROT_ENTITIES_POS],
            "rna_entities_pos": [CARD6_MIN_RNA_ENTITIES_POS, CARD6_MAX_RNA_ENTITIES_POS],
            "total_ba1_chains": [CARD6_MIN_BA1_CHAINS, CARD6_MAX_BA1_CHAINS],
            "max_perm_budget": CARD6_MAX_PERM_BUDGET,
            "max_ba1_len": CARD6_MAX_BA1_LEN,
            "min_max_rna_len": CARD6_MIN_MAX_RNA_LEN,
            "no_premature_n_cap_truncation_in_gate1": True,
            "reason_priority_order": list(CARD6_REASON_PRIORITY_ORDER),
        },
        "anchors": {
            "card5_g1v6_module_sha256": PINNED_CARD5_G1V6_SHA256,
            "enriched56_supplement_sha256": enriched56_sha256,
            "card5_12_reconciliation_sha256": card5_12_recon_sha256,
            "card5_gate1_v6_receipt_sha256": card5_gate1_receipt_sha256,
            "frozen_queries_manifest_sha256": g1v6.compute_frozen_queries_manifest_sha256(g1v6.LOCKED_PAGE_SIZE),
            "ledger68_total_ids": len(ledger68_records),
            "ledger68_unresolved_alias_ids": hist_unresolved_alias_ids,
            "localrel_dev_disclosed_ids": sorted(CARD6_LOCALREL_DEV_IDS),
        },
        "raw_sequences_or_responses_persisted": False,
        "total_attempts": len(request_logs),
        "total_posts_sent": sum(1 for r in request_logs if r["post_sent"]),
        "total_response_bytes": total_response_bytes,
        "per_stage_accounting": per_stage_counts,
        "request_logs": request_logs,
        "server_order_audit": server_order_audit,
        "pass1_audit": {
            "search": s1,
            "graphql_batches": p1_gql_batches,
            "revision_bindings": {k: list(v) for k, v in sorted(p1_rev_map.items())},
        },
        "pass2_audit": {
            "search": s2,
            "graphql_batches": p2_gql_batches,
            "revision_bindings": {k: list(v) for k, v in sorted(p2_rev_map.items())},
        },
        "total_window_candidates": len(sorted_ids),
        "prior_contact_primary_tier_counts": dict(sorted(tier_counts.items())),
        "track1_strict_clean": track1_summary,
        "track2_ledger68_desc": track2_summary,
        "overlap_track1_and_track2_pool_count": overlap_n,
        "per_entry_audit": [per_entry[cid] for cid in sorted_ids],
    }


# =============================================================================
# 4. TWO-PASS ORCHESTRATOR WITH SANITIZED PARSER EXCEPTION ACCOUNTING (§266.3 #4)
# =============================================================================
def execute_card6_gate1_v2_pipeline(
    *,
    g1v6: Any,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    enriched56_records: Sequence[Dict[str, Any]],
    enriched56_sha256: str,
    card5_12_records: Sequence[Dict[str, Any]],
    card5_12_recon_sha256: str,
    card5_gate1_window_ids: Set[str],
    card5_gate1_receipt_sha256: str,
    taxonomy_resolver: Callable[[int], Optional[bool]],
    card5_12_time_anchor_utc: Optional[str] = None,
    card5_gate1_time_anchor_utc: Optional[str] = None,
    proven_ba1_evidence_by_id: Optional[Dict[str, Dict[str, int]]] = None,
    expected_ledger68_count: Optional[int] = None,
    has_unbounded_out_of_scope_gaps: bool = True,
    strict_server_order: bool = False,
    page_size: int = 100,
    graphql_batch_size: int = 25,
    max_total_requests: int = 200,
    max_total_response_bytes: int = 64 * 1024 * 1024,
    total_budget_s: float = 300.0,
    clock_fn: Callable[[], float] = time.monotonic,
    wall_utc_fn: Optional[Callable[[], str]] = None,
    arm_os_hard_watchdog: bool = True,
) -> Dict[str, Any]:
    if wall_utc_fn is None:
        wall_utc_fn = g1v6._default_now_utc

    request_logs: List[Dict[str, Any]] = []
    global_seq = [0]
    total_resp_bytes = [0]
    first_attempt_utc: List[Optional[str]] = [None]
    first_req_sent_utc: List[Optional[str]] = [None]
    first_cand_visible_utc: List[Optional[str]] = [None]

    def _delivery_status() -> str:
        n_att = len(request_logs)
        n_posts = sum(1 for r in request_logs if r["post_sent"])
        if n_posts > 0:
            return "SENT_CONFIRMED"
        if n_att == 0:
            return "NO_ATTEMPT"
        if any(r.get("write_started", False) for r in request_logs):
            return "WRITE_INTERRUPTED_DELIVERY_UNKNOWN"
        return "PROXY_REFUSED_NOT_SENT"

    def _build_failure(err_code: str) -> Dict[str, Any]:
        per_stage: Dict[str, Dict[str, int]] = {}
        for stg in g1v6.STAGE_ORDER:
            rows = [r for r in request_logs if r["stage"] == stg]
            per_stage[stg] = {
                "attempts": len(rows),
                "posts_sent": sum(1 for r in rows if r["post_sent"]),
                "parsed_ok": sum(1 for r in rows if r.get("response_parsed_ok", False)),
                "passed": sum(1 for r in rows if r["pass_ok"]),
            }
        unavail = {"pool_status": "UNAVAILABLE_PROCESS_NOT_COMPLETE", "estimand_status": "UNAVAILABLE_PROCESS_NOT_COMPLETE", "pre_quota_dedup_eligible_count": None, "pre_quota_dedup_eligible_ids": []}
        return {
            "schema": "phase5_card6_gate1_full_window_result_v2",
            "window_process_state": "INCOMPLETE_QUERY_HALTED",
            "evaluation_state": "NOT_YET_EXECUTED",
            "receipt_validity": "FAILED_QUERY_NOT_A_VALID_COHORT_LEDGER",
            "overall_pass": False,
            "error_code": err_code,
            "first_full_window_attempt_utc": first_attempt_utc[0],
            "first_full_window_request_utc": first_req_sent_utc[0],
            "request_delivery_status": _delivery_status(),
            "first_window_candidate_visible_utc": first_cand_visible_utc[0],
            "total_attempts": len(request_logs),
            "total_posts_sent": sum(1 for r in request_logs if r["post_sent"]),
            "total_response_bytes": total_resp_bytes[0],
            "per_stage_accounting": per_stage,
            "request_logs": request_logs,
            "track1_strict_clean": {"track_name": "track1_strict_clean", **unavail},
            "track2_ledger68_desc": {"track_name": "track2_ledger68_desc", **unavail},
            "per_entry_audit": [],
        }

    try:
        g1v6.validate_proxy_environment(env)
    except g1v6.Gate1SafeError as e:
        return _build_failure(e.code)

    deadline = clock_fn() + total_budget_s
    old_handler = None
    if arm_os_hard_watchdog:
        def _sigalrm_abort(signum: int, frame: Any) -> None:
            raise g1v6.Gate1SafeError("ERR_WALLCLOCK_HARD_ABORT")

        old_handler = signal.signal(signal.SIGALRM, _sigalrm_abort)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    def call_checked(stage: str, stage_seq: int, host: str, path: str, payload: Dict[str, Any], kind: str) -> Tuple[Any, str, str, str, Dict[str, Any]]:
        g1v6._check_deadline(deadline, clock_fn)
        if len(request_logs) + 1 > max_total_requests:
            raise g1v6.Gate1SafeError("ERR_MAX_TOTAL_REQUESTS_EXCEEDED")
        rem_bytes = max_total_response_bytes - total_resp_bytes[0]
        if rem_bytes <= 0:
            raise g1v6.Gate1SafeError("ERR_TOTAL_RESPONSE_BYTES_EXCEED_CAP")
        gseq = global_seq[0]
        global_seq[0] += 1
        req_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        req_sha = _sha256_bytes(req_bytes)
        lrow: Dict[str, Any] = {
            "global_seq_idx": gseq, "stage": stage, "stage_seq_idx": stage_seq,
            "host": host, "path": path, "req_bytes_len": len(req_bytes), "req_sha256": req_sha,
            "write_started": False, "post_sent": False, "http_status": None,
            "raw_bytes_len": 0, "raw_sha256": None, "canon_sha256": None,
            "response_parsed_ok": False, "pass_ok": False, "error_code": "OK",
        }
        if first_attempt_utc[0] is None:
            first_attempt_utc[0] = wall_utc_fn()
        bytes_accounted = False
        try:
            status, raw_bytes, sent_flag, sent_utc = g1v6._execute_single_clash_request(
                conn_factory, "POST", host, path, req_bytes, deadline, clock_fn,
                remaining_total_bytes=rem_bytes, wall_utc_fn=wall_utc_fn,
            )
            lrow["write_started"] = True
            lrow["post_sent"] = bool(sent_flag)
            if lrow["post_sent"] and first_req_sent_utc[0] is None and sent_utc is not None:
                first_req_sent_utc[0] = sent_utc
            lrow["http_status"] = status
            lrow["raw_bytes_len"] = len(raw_bytes)
            lrow["raw_sha256"] = _sha256_bytes(raw_bytes)
            total_resp_bytes[0] += len(raw_bytes)
            bytes_accounted = True

            # §266.3 #4: Convert foreseeable JSON/schema ValueError & RecursionError into sanitized failure receipt!
            try:
                parsed = g1v6.strict_json_loads(raw_bytes)
                g1v6._check_deadline(deadline, clock_fn)
                if kind == "search":
                    def _on_first(_cid: str) -> None:
                        if first_cand_visible_utc[0] is None:
                            first_cand_visible_utc[0] = wall_utc_fn()
                    tot, ids_out = g1v6.validate_and_extract_search_response(parsed, on_first_valid_id=_on_first)
                    validated: Any = {"total_count": tot, "ids": ids_out}
                elif kind == "gql_detail":
                    g1v6.validate_strict_schema(parsed, g1v6.RAW_GRAPHQL_DETAIL_RESPONSE_SCHEMA)
                    validated = parsed
                elif kind == "gql_rev":
                    g1v6.validate_strict_schema(parsed, g1v6.RAW_GRAPHQL_REV_PASS2_SCHEMA)
                    validated = parsed
                else:
                    raise g1v6.Gate1SafeError("ERR_INTERNAL_VALIDATOR_KIND")
                canon_sha = hashlib.sha256(json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            except ValueError as ve:
                raise g1v6.Gate1SafeError("ERR_RESPONSE_PARSE_VALUE_ERROR") from ve
            except RecursionError as re_err:
                raise g1v6.Gate1SafeError("ERR_RESPONSE_PARSE_RECURSION_ERROR") from re_err

            lrow["canon_sha256"] = canon_sha
            lrow["response_parsed_ok"] = True
            request_logs.append(lrow)
            return validated, req_sha, str(lrow["raw_sha256"]), canon_sha, lrow
        except g1v6.Gate1SafeError as e:
            if getattr(e, "write_started", False):
                lrow["write_started"] = True
            if getattr(e, "post_sent", False):
                lrow["post_sent"] = True
                if first_req_sent_utc[0] is None and getattr(e, "post_sent_utc", None) is not None:
                    first_req_sent_utc[0] = e.post_sent_utc
            if getattr(e, "http_status", None) is not None and lrow["http_status"] is None:
                lrow["http_status"] = int(e.http_status)
            if not bytes_accounted:
                b_read = int(getattr(e, "bytes_read", 0))
                if b_read > 0 and lrow["raw_bytes_len"] == 0:
                    lrow["raw_bytes_len"] = b_read
                    total_resp_bytes[0] += b_read
            lrow["error_code"] = e.code
            request_logs.append(lrow)
            raise

    def enumerate_search(pass_tag: str) -> Dict[str, Any]:
        ids: List[str] = []
        seen: Set[str] = set()
        pages_meta: List[Dict[str, Any]] = []
        expected_total: Optional[int] = None
        term_proof = ""
        start = 0
        for p_idx in range(g1v6.LOCKED_MAX_PAGES):
            payload = g1v6.build_frozen_search_payload(start=start, rows=page_size)
            val, req_sha, raw_sha, canon_sha, lrow = call_checked(f"{pass_tag}_search", p_idx, g1v6.LOCKED_SEARCH_HOST, g1v6.LOCKED_SEARCH_PATH, payload, "search")
            tot: int = val["total_count"]
            rset: List[str] = val["ids"]
            try:
                if len(rset) > page_size:
                    raise g1v6.Gate1SafeError("ERR_PAGE_EXCEEDS_PAGE_SIZE")
                if expected_total is None:
                    expected_total = tot
                    if g1v6.compute_required_two_pass_requests(expected_total, page_size, graphql_batch_size) > max_total_requests:
                        raise g1v6.Gate1SafeError("ERR_WINDOW_EXCEEDS_MAX_REQUEST_BUDGET")
                elif tot != expected_total:
                    raise g1v6.Gate1SafeError("ERR_SEARCH_TOTAL_DRIFT")
                pages_meta.append({"page": p_idx, "start": start, "count": len(rset), "total_count": tot, "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha})
                if expected_total == 0:
                    if len(rset) != 0:
                        raise g1v6.Gate1SafeError("ERR_NONEMPTY_PAGE_WHEN_TOTAL_0")
                    lrow["pass_ok"] = True
                    term_proof = "EMPTY_WINDOW_TOTAL_0"
                    break
                for cid in rset:
                    if cid in seen:
                        raise g1v6.Gate1SafeError("ERR_DUPLICATE_ID_ACROSS_PAGES")
                    seen.add(cid); ids.append(cid)
                if len(ids) > expected_total:
                    raise g1v6.Gate1SafeError("ERR_SEARCH_RETURNED_MORE_THAN_TOTAL")
                if len(rset) < page_size:
                    if len(ids) != expected_total:
                        raise g1v6.Gate1SafeError("ERR_TRUNCATED_OR_MISSING_PAGE")
                    lrow["pass_ok"] = True
                    term_proof = "SHORT_FINAL_PAGE"
                    break
                lrow["pass_ok"] = True
            except g1v6.Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise
            start += page_size
            if start >= expected_total:
                ex_val, ex_req, ex_raw, ex_can, ex_lrow = call_checked(
                    f"{pass_tag}_search", p_idx + 1, g1v6.LOCKED_SEARCH_HOST, g1v6.LOCKED_SEARCH_PATH,
                    g1v6.build_frozen_search_payload(start=start, rows=page_size), "search",
                )
                try:
                    if ex_val["total_count"] != expected_total:
                        raise g1v6.Gate1SafeError("ERR_SEARCH_TOTAL_DRIFT_ON_TERMINATION_PROBE")
                    if len(ex_val["ids"]) != 0:
                        raise g1v6.Gate1SafeError("ERR_EXTRA_PAGE_BEYOND_TOTAL_COUNT")
                    ex_lrow["pass_ok"] = True
                except g1v6.Gate1SafeError as e:
                    ex_lrow["error_code"] = e.code
                    raise
                pages_meta.append({"page": p_idx + 1, "start": start, "count": 0, "total_count": ex_val["total_count"], "is_termination_probe": True, "req_sha256": ex_req, "raw_sha256": ex_raw, "canon_sha256": ex_can})
                term_proof = "EXACT_MULTIPLE_EMPTY_PROBE_VERIFIED"
                break
        else:
            raise g1v6.Gate1SafeError("ERR_MAX_PAGES_EXCEEDED")
        if expected_total is None or len(ids) != expected_total:
            raise g1v6.Gate1SafeError("ERR_TRUNCATED_OR_MISSING_PAGE")
        return {"ids": ids, "total_count": expected_total, "termination_proof": term_proof, "pages": pages_meta}

    try:
        s1 = enumerate_search("pass1")
        p1_ids = s1["ids"]
        p1_raw_by_id: Dict[str, Dict[str, Any]] = {}
        p1_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]] = {}
        p1_gql_batches: List[Dict[str, Any]] = []
        for b_idx, b0 in enumerate(range(0, len(p1_ids), graphql_batch_size)):
            batch = p1_ids[b0 : b0 + graphql_batch_size]
            parsed, req_sha, raw_sha, canon_sha, lrow = call_checked(
                "pass1_gql", b_idx, g1v6.LOCKED_GRAPHQL_HOST, g1v6.LOCKED_GRAPHQL_PATH,
                {"query": g1v6.FROZEN_GRAPHQL_DETAIL_QUERY, "variables": {"ids": batch}}, "gql_detail",
            )
            try:
                entries = parsed["data"]["entries"]
                got_ids = [g1v6.normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                    raise g1v6.Gate1SafeError("ERR_GRAPHQL_PASS1_BATCH_1TO1_MISMATCH")
                p1_gql_batches.append({"batch_idx": b_idx, "count": len(entries), "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha})
                for ent, cid in zip(entries, got_ids):
                    acc = ent["rcsb_accession_info"]
                    if g1v6.parse_strict_utc_timestamp(acc["revision_date"]) < g1v6.parse_strict_utc_timestamp(acc["initial_release_date"]):
                        raise g1v6.Gate1SafeError("ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
                    st_obj = ent["pdbx_database_status"]
                    p1_raw_by_id[cid] = ent
                    p1_rev_map[cid] = (st_obj["status_code"] if st_obj is not None else None, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"])
                lrow["pass_ok"] = True
            except g1v6.Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise

        s2 = enumerate_search("pass2")
        p2_ids = s2["ids"]
        if p2_ids != p1_ids or s2["total_count"] != s1["total_count"]:
            raise g1v6.Gate1SafeError("ERR_BATCH_REVISION_OR_WINDOW_DRIFT")
        p2_rev_map: Dict[str, Tuple[Optional[str], str, str, int, int]] = {}
        p2_gql_batches: List[Dict[str, Any]] = []
        for b_idx, b0 in enumerate(range(0, len(p2_ids), graphql_batch_size)):
            batch = p2_ids[b0 : b0 + graphql_batch_size]
            parsed, req_sha, raw_sha, canon_sha, lrow = call_checked(
                "pass2_gql", b_idx, g1v6.LOCKED_GRAPHQL_HOST, g1v6.LOCKED_GRAPHQL_PATH,
                {"query": g1v6.FROZEN_GRAPHQL_REVISION_PASS2_QUERY, "variables": {"ids": batch}}, "gql_rev",
            )
            try:
                entries = parsed["data"]["entries"]
                got_ids = [g1v6.normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                    raise g1v6.Gate1SafeError("ERR_GRAPHQL_PASS2_BATCH_1TO1_MISMATCH")
                p2_gql_batches.append({"batch_idx": b_idx, "count": len(entries), "req_sha256": req_sha, "raw_sha256": raw_sha, "canon_sha256": canon_sha})
                for ent, cid in zip(entries, got_ids):
                    acc = ent["rcsb_accession_info"]
                    if g1v6.parse_strict_utc_timestamp(acc["revision_date"]) < g1v6.parse_strict_utc_timestamp(acc["initial_release_date"]):
                        raise g1v6.Gate1SafeError("ERR_REVISION_DATE_BEFORE_INITIAL_RELEASE")
                    st_obj = ent["pdbx_database_status"]
                    p2_rev_map[cid] = (st_obj["status_code"] if st_obj is not None else None, acc["initial_release_date"], acc["revision_date"], acc["major_revision"], acc["minor_revision"])
                lrow["pass_ok"] = True
            except g1v6.Gate1SafeError as e:
                lrow["error_code"] = e.code
                raise

        g1v6._check_deadline(deadline, clock_fn)
        res = _evaluate_card6_dual_track_gate1_v2(
            g1v6=g1v6, s1=s1, s2=s2, p1_gql_batches=p1_gql_batches, p2_gql_batches=p2_gql_batches,
            p1_raw_by_id=p1_raw_by_id, p1_rev_map=p1_rev_map, p2_rev_map=p2_rev_map,
            request_logs=request_logs, total_response_bytes=total_resp_bytes[0],
            enriched56_records=enriched56_records, enriched56_sha256=enriched56_sha256,
            card5_12_records=card5_12_records, card5_12_recon_sha256=card5_12_recon_sha256,
            card5_12_time_anchor_utc=card5_12_time_anchor_utc,
            card5_gate1_window_ids=card5_gate1_window_ids, card5_gate1_receipt_sha256=card5_gate1_receipt_sha256,
            card5_gate1_time_anchor_utc=card5_gate1_time_anchor_utc,
            taxonomy_resolver=taxonomy_resolver, proven_ba1_evidence_by_id=proven_ba1_evidence_by_id,
            expected_ledger68_count=expected_ledger68_count,
            has_unbounded_out_of_scope_gaps=has_unbounded_out_of_scope_gaps,
            strict_server_order=strict_server_order,
        )
        res["first_full_window_attempt_utc"] = first_attempt_utc[0]
        res["first_full_window_request_utc"] = first_req_sent_utc[0]
        res["request_delivery_status"] = _delivery_status()
        res["first_window_candidate_visible_utc"] = first_cand_visible_utc[0]
        return res
    except g1v6.Gate1SafeError as e:
        return _build_failure(e.code)
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


# =============================================================================
# 5. COMPREHENSIVE OFFLINE MOCK SELF-TEST (INCLUDING ALL 5 §266.3 REGRESSIONS!)
# =============================================================================
def _make_mock_entry(
    pdb_id: str,
    rel_utc: str,
    entities: Sequence[Tuple[str, str, str, int, int]],
    *,
    c_ent: int, c_tot: int, c_p: int, c_r: int,
    c_dna: int = 0, c_hyb: int = 0, c_mono: Optional[int] = None,
    obs_spr: Optional[List[Dict[str, Any]]] = None,
    status_code: str = "REL",
) -> Dict[str, Any]:
    pes = []
    asym_ord = ord("A")
    for eid, ptype, seq, taxid, spart in entities:
        asym = chr(asym_ord); asym_ord += 1
        pes.append({
            "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": [asym]},
            "entity_poly": {"type": ptype, "pdbx_seq_one_letter_code": seq, "pdbx_seq_one_letter_code_can": seq},
            "rcsb_entity_source_organism": [{"ncbi_taxonomy_id": taxid, "ncbi_scientific_name": f"Tax{taxid}"}],
            "rcsb_polymer_entity": {"rcsb_source_part_count": spart},
        })
    return {
        "rcsb_id": pdb_id,
        "rcsb_entry_container_identifiers": {
            "entry_id": pdb_id, "assembly_ids": ["1"], "polymer_entity_ids": [e[0] for e in entities],
        },
        "pdbx_database_status": {"status_code": status_code},
        "pdbx_database_PDB_obs_spr": obs_spr,
        "rcsb_accession_info": {"initial_release_date": rel_utc, "revision_date": rel_utc, "major_revision": 1, "minor_revision": 0},
        "exptl": [{"method": "ELECTRON MICROSCOPY"}],
        "assemblies": [{
            "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
            "rcsb_assembly_info": {
                "polymer_entity_count": c_ent, "polymer_entity_instance_count": c_tot,
                "polymer_entity_instance_count_protein": c_p, "polymer_entity_instance_count_RNA": c_r,
                "polymer_entity_instance_count_DNA": c_dna, "polymer_entity_instance_count_nucleic_acid_hybrid": c_hyb,
                "polymer_monomer_count": c_mono if c_mono is not None else sum(len(e[2]) for e in entities),
            },
        }],
        "polymer_entities": pes,
    }


def _make_mock_conn_factory(
    entries_ordered: Sequence[Dict[str, Any]],
    *,
    raw_override_first_response: Optional[bytes] = None,
) -> Callable[..., Any]:
    by_id = {e["rcsb_id"]: e for e in entries_ordered}
    all_ids = [e["rcsb_id"] for e in entries_ordered]
    call_counter = [0]

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self._bio = io.BytesIO(body)
            self._hdrs = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(body))}

        def getheader(self, name: str, default: Any = None) -> Any:
            return self._hdrs.get(name, default)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, host: str, port: int, timeout: float = 30.0, context: Any = None) -> None:
            assert host == "127.0.0.1" and port == 7890
            self._resp_bytes = b""

        def set_tunnel(self, host: str, port: int, headers: Any = None) -> None:
            self._target_host = host

        def request(self, method: str, path: str, body: bytes = b"", headers: Any = None) -> None:
            cidx = call_counter[0]
            call_counter[0] += 1
            if cidx == 0 and raw_override_first_response is not None:
                self._resp_bytes = raw_override_first_response
                return
            req = json.loads(body.decode("utf-8"))
            if path == "/rcsbsearch/v2/query":
                st = int(req["request_options"]["paginate"]["start"])
                rw = int(req["request_options"]["paginate"]["rows"])
                sl = all_ids[st : st + rw]
                out = {"query_id": "mock_q", "result_type": "entry", "total_count": len(all_ids), "result_set": [{"identifier": x, "score": 1.0} for x in sl]}
            else:
                ids = req["variables"]["ids"]
                if "Gate1RevisionCheck" in req["query"]:
                    ents = [{"rcsb_id": x, "pdbx_database_status": by_id[x]["pdbx_database_status"], "rcsb_accession_info": by_id[x]["rcsb_accession_info"]} for x in ids]
                else:
                    ents = [by_id[x] for x in ids]
                out = {"data": {"entries": ents}}
            self._resp_bytes = json.dumps(out, separators=(",", ":")).encode("utf-8")

        def getresponse(self) -> _FakeResp:
            return _FakeResp(self._resp_bytes)

        def close(self) -> None:
            pass

    return _FakeConn


def _comp_sig_for(items: Sequence[Tuple[str, str, int]]) -> str:
    ms = sorted([[pt, hashlib.sha256(seq.encode()).hexdigest(), c] for pt, seq, c in items])
    return hashlib.sha256(json.dumps(ms, separators=(",", ":")).encode("utf-8")).hexdigest()


def run_card6_gate1_v2_mock_self_test(g1v6: Any) -> Dict[str, Any]:
    P_TAG = "polypeptide(L)"
    R_TAG = "polyribonucleotide"
    D_TAG = "polydeoxyribonucleotide"
    AA20 = "ACDEFGHIKLMNPQRSTVWY"

    def mk_p(seed: int, L: int) -> str:
        return "".join(AA20[(seed * 7 + i * 3) % 20] for i in range(L))

    def mk_r(seed: int, L: int) -> str:
        nts = "ACGU"
        return "".join(nts[(seed * 5 + i * 3) % 4] for i in range(L))

    hist_p = mk_p(90, 80); hist_r = mk_r(90, 30)
    c5_p1 = mk_p(91, 90); c5_r1 = mk_r(91, 28)
    c5_p2 = mk_p(92, 100); c5_r2 = mk_r(92, 35)

    # Historical 8H01 has an existing frozen historical alias edge `8OLD` (verifies old edges preserved!)
    mock_e56 = [{
        "canonical_pdb_id": "8H01", "alias_metadata_resolved": True, "obs_spr_alias_edges": ["8OLD"],
        "ba1_status": "PROVEN_BA1",
        "ba1_composition_sig_sha256": _comp_sig_for([("proteinChain", hist_p, 1), ("rnaSequence", hist_r, 1)]),
        "necessary_incompatibility_profile": {
            "ba1_conflict_reasons": [], "has_unique_ba1_info": True, "n1_evidence_available": True,
            "ba1_total_instances": 2, "ba1_protein_instances": 1, "ba1_rna_instances": 1,
            "ba1_dna_instances": 0, "ba1_na_hybrid_instances": 0,
            "entry_entity_enumeration_proven_complete": True,
            "complete_entry_canonical_entity_set": [
                ["proteinChain", hashlib.sha256(hist_p.encode()).hexdigest()],
                ["rnaSequence", hashlib.sha256(hist_r.encode()).hexdigest()],
            ],
        },
    }]
    mock_c5_12 = [
        {
            "canonical_pdb_id": "9PMM", "alias_metadata_resolved": False, "obs_spr_alias_edges": [],
            "ba1_status": "PROVEN_BA1",
            "ba1_composition_sig_sha256": _comp_sig_for([("proteinChain", c5_p1, 1), ("rnaSequence", c5_r1, 1)]),
            "necessary_incompatibility_profile": {
                "ba1_conflict_reasons": [], "has_unique_ba1_info": True, "n1_evidence_available": True,
                "ba1_total_instances": 2, "ba1_protein_instances": 1, "ba1_rna_instances": 1,
                "ba1_dna_instances": 0, "ba1_na_hybrid_instances": 0,
                "entry_entity_enumeration_proven_complete": True,
                "complete_entry_canonical_entity_set": [
                    ["proteinChain", hashlib.sha256(c5_p1.encode()).hexdigest()],
                    ["rnaSequence", hashlib.sha256(c5_r1.encode()).hexdigest()],
                ],
            },
        },
        {
            "canonical_pdb_id": "9XZQ", "alias_metadata_resolved": False, "obs_spr_alias_edges": [],
            "ba1_status": "PROVEN_BA1",
            "ba1_composition_sig_sha256": _comp_sig_for([("proteinChain", c5_p2, 1), ("rnaSequence", c5_r2, 1)]),
            "necessary_incompatibility_profile": {
                "ba1_conflict_reasons": [], "has_unique_ba1_info": True, "n1_evidence_available": True,
                "ba1_total_instances": 2, "ba1_protein_instances": 1, "ba1_rna_instances": 1,
                "ba1_dna_instances": 0, "ba1_na_hybrid_instances": 0,
                "entry_entity_enumeration_proven_complete": True,
                "complete_entry_canonical_entity_set": [
                    ["proteinChain", hashlib.sha256(c5_p2.encode()).hexdigest()],
                    ["rnaSequence", hashlib.sha256(c5_r2.encode()).hexdigest()],
                ],
            },
        },
    ]

    entries: List[Dict[str, Any]] = []
    for idx in range(1, 15):
        pid = f"9C{idx:02d}"
        # §266.3 #2: Put 9C04 at 2026-01-15T12:00:00Z while 9DUP is at 2026-01-15T01:00:00Z (same day!)
        day = "2026-01-15T12:00:00Z" if idx == 4 else f"2025-12-{idx:02d}T00:00:00Z"
        if idx == 1:
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(1, 1000), 9606, 1), ("2", P_TAG, mk_p(2, 975), 9606, 1), ("3", R_TAG, mk_r(1, 25), 9606, 1)], c_ent=3, c_tot=3, c_p=2, c_r=1, c_mono=1999))
        elif idx == 2:
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(3, 200), 562, 1), ("2", P_TAG, mk_p(4, 150), 562, 1), ("3", P_TAG, mk_p(5, 180), 562, 1), ("4", R_TAG, mk_r(2, 40), 562, 1), ("5", R_TAG, mk_r(3, 10), 562, 1)], c_ent=5, c_tot=5, c_p=3, c_r=2))
        elif idx == 3:
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(6, 100), 9606, 1), ("2", R_TAG, mk_r(4, 30), 9606, 1)], c_ent=2, c_tot=6, c_p=5, c_r=1))
        else:
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(10 + idx, 120 + idx), 9606, 1), ("2", R_TAG, mk_r(10 + idx, 28 + idx), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    # Same-day earlier-hour duplicate of 9C04 (§266.3 #2): 9C04 MUST win because ("2026-01-15","9C04") < ("2026-01-15","9DUP")!
    entries.append(_make_mock_entry("9DUP", "2026-01-15T01:00:00Z", [("1", P_TAG, mk_p(14, 124), 9606, 1), ("2", R_TAG, mk_r(14, 32), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    # §266.3 #3: Mega-homomer 1P(2000) + 1R(1) -> P2 unique, MUST NOT compute 2000! and MUST serialize cleanly!
    entries.append(_make_mock_entry("9CAP", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(49, 100), 9606, 1), ("2", R_TAG, mk_r(49, 30), 9606, 1)], c_ent=2, c_tot=2001, c_p=2000, c_r=1))

    # Hard caps & exclusions
    entries.append(_make_mock_entry("9BIG", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(50, 1976), 9606, 1), ("2", R_TAG, mk_r(50, 25), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("9SRN", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(51, 150), 9606, 1), ("2", R_TAG, mk_r(51, 24), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    same_r = mk_r(52, 30)
    entries.append(_make_mock_entry("9PRM", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(52, 100), 9606, 1), ("2", R_TAG, same_r, 9606, 1), ("3", R_TAG, same_r, 9606, 1)], c_ent=3, c_tot=7, c_p=5, c_r=2))
    entries.append(_make_mock_entry("9AMB", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(53, 120), 9606, 1), ("2", P_TAG, mk_p(54, 140), 9606, 1), ("3", R_TAG, mk_r(53, 30), 9606, 1)], c_ent=3, c_tot=6, c_p=4, c_r=2))
    entries.append(_make_mock_entry("9DNA", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(55, 120), 9606, 1), ("2", R_TAG, mk_r(55, 30), 9606, 1), ("3", D_TAG, "ACGTACGTAC", 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("9VIR", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(56, 120), 2697049, 1), ("2", R_TAG, mk_r(56, 30), 2697049, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    e_mseq = _make_mock_entry("9MSQ", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(58, 120), 9606, 1), ("2", R_TAG, mk_r(58, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1)
    e_mseq["polymer_entities"][1]["entity_poly"]["pdbx_seq_one_letter_code_can"] = None
    entries.append(e_mseq)

    # §266.3 #4: Whitespace entity_id AND whitespace asym_id MUST both be rejected!
    e_wse = _make_mock_entry("9WSE", "2025-12-15T00:00:00Z", [(" ", P_TAG, mk_p(59, 120), 9606, 1), ("2", R_TAG, mk_r(59, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1)
    entries.append(e_wse)
    e_wsa = _make_mock_entry("9WSA", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(60, 120), 9606, 1), ("2", R_TAG, mk_r(60, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1)
    e_wsa["polymer_entities"][0]["rcsb_polymer_entity_container_identifiers"]["asym_ids"] = [" "]
    entries.append(e_wsa)

    # 68-ID OR exposure entries + historical 8H01 NOT in Card #5 Gate 1 window (proves T_HIST56_EXPOSED_LEVEL_UNSPECIFIED!)
    entries.append(_make_mock_entry("9PMM", "2025-12-17T00:00:00Z", [("1", P_TAG, c5_p1, 9606, 1), ("2", R_TAG, c5_r1, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1, obs_spr=[{"id": "SPRSDE", "pdb_id": "9PMM", "replace_pdb_id": "9ALS"}]))
    entries.append(_make_mock_entry("9XZQ", "2026-01-14T00:00:00Z", [("1", P_TAG, c5_p2, 9606, 1), ("2", R_TAG, c5_r2, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("9ALS", "2025-12-18T00:00:00Z", [("1", P_TAG, mk_p(57, 110), 9606, 1), ("2", R_TAG, mk_r(57, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("9C5C", "2026-01-15T00:00:00Z", [("1", P_TAG, c5_p2, 9606, 1), ("2", R_TAG, c5_r2, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("9H5C", "2025-12-16T00:00:00Z", [("1", P_TAG, hist_p, 9606, 1), ("2", R_TAG, hist_r, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    entries.append(_make_mock_entry("8H01", "2025-12-16T00:00:00Z", [("1", P_TAG, hist_p, 9606, 1), ("2", R_TAG, hist_r, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # Entry 8OLD linked ONLY via frozen historical edge of 8H01 (verifies old historical edge is preserved even when 8H01 is in window!)
    entries.append(_make_mock_entry("8OLD", "2025-12-19T00:00:00Z", [("1", P_TAG, mk_p(61, 115), 9606, 1), ("2", R_TAG, mk_r(61, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    entries.sort(key=lambda e: (e["rcsb_accession_info"]["initial_release_date"], e["rcsb_id"]))
    tax_res = g1v6.dict_taxonomy_resolver({9606: False, 562: False, 2697049: True})
    env_ok = {"HTTP_PROXY": g1v6.LOCKED_PROXY_URL, "HTTPS_PROXY": g1v6.LOCKED_PROXY_URL, "http_proxy": g1v6.LOCKED_PROXY_URL, "https_proxy": g1v6.LOCKED_PROXY_URL, "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1"}
    mock_c5_g1_ids = {f"9C{i:02d}" for i in range(1, 11)} | {"9PMM", "9XZQ"}
    fixed_ts = lambda: "2026-12-30T00:00:00Z"

    # A. Primary full-window run (verifying ALL §266.3 #2, #3, #4a, #5 + full json.dumps serialization!)
    rep = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64, card5_12_time_anchor_utc="2026-12-29T22:02:40Z",
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64, card5_gate1_time_anchor_utc="2026-12-29T21:11:00Z",
        taxonomy_resolver=tax_res, expected_ledger68_count=3, has_unbounded_out_of_scope_gaps=True,
        page_size=10, graphql_batch_size=8, wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    # CRITICAL §266.3 #3: Full report MUST serialize cleanly under Python 3.11 default int_max_str_digits!
    full_serialized_bytes = json.dumps(rep, sort_keys=True, allow_nan=False).encode("utf-8")
    assert len(full_serialized_bytes) > 1000
    assert rep["overall_pass"] is True and rep["error_code"] == "OK"
    by_id = {r["pdb_id"]: r for r in rep["per_entry_audit"]}

    assert rep["track1_strict_clean"]["pre_quota_dedup_eligible_count"] == 0 and rep["track1_strict_clean"]["estimand_status"] == "NO_ESTIMAND"
    assert rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"] == 14
    # §266.3 #2: 9C04 (12:00) beats 9DUP (01:00) on 2026-01-15!
    assert "9C04" in rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_ids"] and "9DUP" not in rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_ids"]
    assert by_id["9DUP"]["track2_final_disposition"] == "DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION"
    assert rep["track2_ledger68_desc"]["dedup_map"]["9DUP"]["duplicate_of"] == "9C04"
    # §266.3 #3: 9CAP (2000+1) skipped factorial safely, kept comp_sig, excluded by total chain cap!
    assert by_id["9CAP"]["perm_budget"] is None and by_id["9CAP"]["perm_budget_status"] == "SKIPPED_TOTAL_BA1_CHAINS_GT_8"
    assert by_id["9CAP"]["composition_sig_sha256"] is not None and by_id["9CAP"]["track2_final_disposition"] == "EXCLUDED_TOTAL_CHAIN_CAP"
    # §266.3 #4a: whitespace entity_id & asym_id both rejected!
    assert by_id["9WSE"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
    assert by_id["9WSA"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"
    # §266.3 #5: 8H01 NOT in Card #5 Gate 1 window -> T_HIST56_EXPOSED_LEVEL_UNSPECIFIED (NOT T0!) & old edge 8OLD preserved!
    assert by_id["8H01"]["prior_contact_primary_tier"] == "T_HIST56_EXPOSED_LEVEL_UNSPECIFIED"
    assert by_id["8OLD"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"
    assert by_id["9XZQ"]["prior_contact_primary_tier"] == "T5_USED_FOR_LOCALREL_DEV"
    assert by_id["9PMM"]["prior_contact_primary_tier"] == "T4_SCORE_OR_REF_VISIBLE"
    assert by_id["9C01"]["prior_contact_primary_tier"] == "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1"
    assert by_id["9C11"]["prior_contact_primary_tier"] == "T0_PRIOR_CONTACT_NOT_ESTABLISHED_IN_AUDITED_SOURCES"

    # B. §266.3 #1 Regression 1 (Valid live obs_spr on in-window historical 8H01 pointing to 9C01 -> pool drops 14 -> 13!)
    entries_h1 = json.loads(json.dumps(entries))
    for e in entries_h1:
        if e["rcsb_id"] == "8H01":
            e["pdbx_database_PDB_obs_spr"] = [{"id": "SPRSDE", "pdb_id": "8H01", "replace_pdb_id": "9C01"}]
    rep_h1 = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries_h1), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, expected_ledger68_count=3, page_size=10, graphql_batch_size=8,
        wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    by_h1 = {r["pdb_id"]: r for r in rep_h1["per_entry_audit"]}
    assert rep_h1["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"] == 13
    assert by_h1["9C01"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"
    assert by_h1["8OLD"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"  # old edge preserved!

    # C. §266.3 #1 Regression 2 (Malformed obs_spr id=None on in-window historical 8H01 -> propagates unresolved, pool = 0, HITs preserved!)
    entries_h2 = json.loads(json.dumps(entries))
    for e in entries_h2:
        if e["rcsb_id"] == "8H01":
            e["pdbx_database_PDB_obs_spr"] = [{"id": None, "pdb_id": "8H01", "replace_pdb_id": "9C01"}]
    rep_h2 = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries_h2), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, expected_ledger68_count=3, page_size=10, graphql_batch_size=8,
        wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    by_h2 = {r["pdb_id"]: r for r in rep_h2["per_entry_audit"]}
    assert rep_h2["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"] == 0
    assert "8H01" in rep_h2["anchors"]["ledger68_unresolved_alias_ids"]
    assert by_h2["9C01"]["track2_final_disposition"] == "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER68"
    assert by_h2["9PMM"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"  # Proven HIT stays HIT!
    assert by_h2["9H5C"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68"  # Proven comp HIT stays HIT!

    # D. §266.3 #4b: Sanitized failure receipt for BOTH ValueError (5000-digit int!) AND RecursionError (deep nesting!)
    huge_int_body = ('{"total_count":' + ("9" * 5000) + ',"result_set":[]}').encode("utf-8")
    rep_ve = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries, raw_override_first_response=huge_int_body), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    assert (
        rep_ve["overall_pass"] is False
        and rep_ve["window_process_state"] == "INCOMPLETE_QUERY_HALTED"
        and rep_ve["error_code"] == "ERR_RESPONSE_PARSE_VALUE_ERROR"
        and rep_ve["total_posts_sent"] == 1
        and rep_ve["total_response_bytes"] == len(huge_int_body)
        and rep_ve["request_logs"][0]["http_status"] == 200
        and rep_ve["request_logs"][0]["raw_bytes_len"] == len(huge_int_body)
    )

    deep_nest_body = (("[" * 2500) + ("]" * 2500)).encode("utf-8")
    rep_re = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries, raw_override_first_response=deep_nest_body), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    assert (
        rep_re["overall_pass"] is False
        and rep_re["window_process_state"] == "INCOMPLETE_QUERY_HALTED"
        and rep_re["error_code"] == "ERR_RESPONSE_PARSE_RECURSION_ERROR"
        and rep_re["total_posts_sent"] == 1
        and rep_re["total_response_bytes"] == len(deep_nest_body)
        and rep_re["request_logs"][0]["http_status"] == 200
    )

    # E. Sealed cross-boundary proof tamper rejection (§264.4)
    ent_tamper = [
        {"entity_id": "1", "norm_poly_type": "proteinChain", "can_len": 600, "can_seq_sha256": "a" * 64},
        {"entity_id": "2", "norm_poly_type": "proteinChain", "can_len": 700, "can_seq_sha256": "b" * 64},
        {"entity_id": "3", "norm_poly_type": "rnaSequence",  "can_len": 25,  "can_seq_sha256": "c" * 64},
    ]
    p_valid = solve_card6_pure_count_ba1_exact(ent_tamper, c_ent=3, c_tot=4, c_p=3, c_r=1, local_ba1_evidence={"1": 1, "2": 2, "3": 1})
    p_mut = dict(p_valid); p_mut["copy_vector"] = {"1": 2, "2": 1, "3": 1}
    tamper_caught = False
    try:
        verify_sealed_ba1_proof_before_eligibility(ent_tamper, (3, 4, 3, 1), p_mut, local_ba1_evidence={"1": 1, "2": 2, "3": 1})
    except RuntimeError:
        tamper_caught = True
    assert tamper_caught is True

    return {
        "schema": "phase5_card6_gate1_offline_mock_audit_v2",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "card5_g1v6_module_sha256": PINNED_CARD5_G1V6_SHA256,
        "total_mock_entries": len(entries),
        "track1_strict_clean_pool_count": rep["track1_strict_clean"]["pre_quota_dedup_eligible_count"],
        "track2_ledger68_full_frame_pool_count": rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"],
        "codex1_266_3_regressions": {
            "hist56_in_window_valid_sprsde_pool_count": rep_h1["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"],
            "hist56_in_window_malformed_id_null_pool_count": rep_h2["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"],
            "hist56_old_edge_preserved": (by_h1["8OLD"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"),
            "same_day_rep_kept_9C04_over_earlier_hour_9DUP": (rep["track2_ledger68_desc"]["dedup_map"]["9DUP"]["duplicate_of"] == "9C04"),
            "mega_homomer_2000_factorial_skipped_and_json_serialized": (by_id["9CAP"]["perm_budget"] is None and by_id["9CAP"]["perm_budget_status"] == "SKIPPED_TOTAL_BA1_CHAINS_GT_8"),
            "whitespace_entity_and_asym_ids_rejected": (by_id["9WSE"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER" and by_id["9WSA"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_WHITESPACE_OR_INVALID_IDENTIFIER"),
            "parser_value_error_sanitized_receipt": [rep_ve["error_code"], rep_ve["total_posts_sent"], rep_ve["total_response_bytes"]],
            "parser_recursion_error_sanitized_receipt": [rep_re["error_code"], rep_re["total_posts_sent"], rep_re["total_response_bytes"]],
            "hist56_contact_tier_not_t0": by_id["8H01"]["prior_contact_primary_tier"],
        },
        "disposition_counts_track2": rep["track2_ledger68_desc"]["disposition_counts"],
        "prior_contact_primary_tier_counts": rep["prior_contact_primary_tier_counts"],
        "sealed_ba1_proof_tamper_caught": tamper_caught,
        "ALL_CARD6_GATE1_V2_MOCK_TESTS_PASS": True,
    }


def run_live_card6_gate1_v2_full_window(
    *,
    g1v6: Any,
    expected_script_sha256: str,
    enriched56_json: Path,
    card5_12_recon_json: Path,
    card5_gate1_v6_json: Path,
    taxonomy_nodes_dmp: Path,
    out_path: Path,
) -> Tuple[str, bool, str]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise g1v6.Gate1SafeError("ERR_MUST_RUN_AS_NOBODY")
    actual_self_sha = _sha256_file(Path(__file__).resolve())
    if actual_self_sha != expected_script_sha256.lower():
        raise g1v6.Gate1SafeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if out_path.exists() or out_path.is_symlink():
        raise g1v6.Gate1SafeError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    if not out_path.parent.is_dir() or any(out_path.parent.iterdir()):
        raise g1v6.Gate1SafeError("ERR_LIVE_OUTPUT_DIR_NOT_EMPTY_OR_MISSING")

    env_map = dict(os.environ)
    g1v6.validate_proxy_environment(env_map)
    e56_recs = g1v6.load_pinned_enriched56_supplement(enriched56_json, PINNED_ENRICHED56_SHA256)
    c5_12_recs, c5_12_t = load_pinned_card5_12_exposure_records(card5_12_recon_json, PINNED_CARD5_BLIND12_RECON_SHA256, g1v6)
    c5_g1_ids, c5_g1_t = load_pinned_card5_gate1_window_id_set(card5_gate1_v6_json, PINNED_CARD5_GATE1_V6_RECEIPT_SHA256, g1v6)
    tax_res = g1v6.load_ncbi_nodes_dmp_viral_resolver(taxonomy_nodes_dmp, PINNED_TAXONOMY_NODES_DMP_SHA256)

    report = execute_card6_gate1_v2_pipeline(
        g1v6=g1v6, conn_factory=http.client.HTTPSConnection, env=env_map,
        enriched56_records=e56_recs, enriched56_sha256=PINNED_ENRICHED56_SHA256,
        card5_12_records=c5_12_recs, card5_12_recon_sha256=PINNED_CARD5_BLIND12_RECON_SHA256,
        card5_12_time_anchor_utc=c5_12_t,
        card5_gate1_window_ids=c5_g1_ids, card5_gate1_receipt_sha256=PINNED_CARD5_GATE1_V6_RECEIPT_SHA256,
        card5_gate1_time_anchor_utc=c5_g1_t,
        taxonomy_resolver=tax_res, expected_ledger68_count=68, has_unbounded_out_of_scope_gaps=True,
        strict_server_order=False, total_budget_s=g1v6.LOCKED_TOTAL_BUDGET_S, arm_os_hard_watchdog=True,
    )
    report["live_execution_metadata"] = {
        "uid": uid, "gid": gid, "python": sys.version.split()[0],
        "script_sha256": actual_self_sha,
        "taxonomy_nodes_dmp_sha256": PINNED_TAXONOMY_NODES_DMP_SHA256,
        "proxy_host": g1v6.LOCKED_PROXY_HOST, "proxy_port": g1v6.LOCKED_PROXY_PORT,
        "tls_ca_certs_loaded": len(g1v6.build_strict_tls_context().get_ca_certs()),
    }
    sha = g1v6.write_json_atomic_verified(out_path, report)
    return sha, bool(report["overall_pass"]), str(report["error_code"])


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("CARD6_GATE1_V2_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    if os.getuid() != 65534 or os.getgid() != 65534:
        print(f"CARD6_GATE1_V2_ERROR:ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}", file=sys.stderr)
        sys.exit(2)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_gate1_real", action="store_true")
    ap.add_argument("--confirm_gate1_real_clash_only", action="store_true")
    ap.add_argument("--expected_script_sha256", type=str, default=None)
    ap.add_argument("--enriched56_json", type=str, default=None)
    ap.add_argument("--card5_12_recon_json", type=str, default=None)
    ap.add_argument("--card5_gate1_v6_json", type=str, default=None)
    ap.add_argument("--taxonomy_nodes_dmp", type=str, default=None)
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    g1v6 = _load_verified_card5_g1v6()
    if bool(args.mock_self_test) == bool(args.run_gate1_real):
        print("CARD6_GATE1_V2_ERROR:ERR_EXACTLY_ONE_MODE_REQUIRED", file=sys.stderr)
        sys.exit(2)

    if args.mock_self_test:
        g1v6._block_network_for_offline_mode()
        res = run_card6_gate1_v2_mock_self_test(g1v6)
        sha = g1v6.write_json_atomic_verified(Path(args.out_json), res)
        print(json.dumps({"ALL_CARD6_GATE1_V2_MOCK_TESTS_PASS": res["ALL_CARD6_GATE1_V2_MOCK_TESTS_PASS"], "out_json": args.out_json, "sha256": sha}, indent=2))
        return

    if not (args.confirm_gate1_real_clash_only and args.expected_script_sha256 and args.enriched56_json and args.card5_12_recon_json and args.card5_gate1_v6_json and args.taxonomy_nodes_dmp):
        print("CARD6_GATE1_V2_ERROR:ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED", file=sys.stderr)
        sys.exit(2)
    sha, ok, ec = run_live_card6_gate1_v2_full_window(
        g1v6=g1v6,
        expected_script_sha256=args.expected_script_sha256,
        enriched56_json=Path(args.enriched56_json),
        card5_12_recon_json=Path(args.card5_12_recon_json),
        card5_gate1_v6_json=Path(args.card5_gate1_v6_json),
        taxonomy_nodes_dmp=Path(args.taxonomy_nodes_dmp),
        out_path=Path(args.out_json),
    )
    if ok:
        print(json.dumps({"CARD6_GATE1_V2_LIVE_OK": True, "sha256": sha, "out_json": args.out_json}, indent=2))
        return
    print(f"CARD6_GATE1_V2_LIVE_FAILED code={ec} sha256={sha}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
