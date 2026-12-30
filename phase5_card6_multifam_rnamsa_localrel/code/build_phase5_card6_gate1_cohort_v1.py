#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 1 — Full-Window Multi-Subunit Compact Long-RNA RNP Cohort Pipeline (`v1`)

Aligned 1-to-1 with `PHASE5_CARD6_PRELOCK_v1.0.md` + `ERRATA v1.1–v1.4` + Codex #1 §264.4:
  1. Reuses SHA-pinned, Codex #1-converged Card #5 Gate 1 `v6` (`7ef63bed...`) transport,
     strict closed JSON parser, live-verified RCSB Search/GraphQL schemas, SIGALRM watchdog,
     streaming 64 MiB cumulative byte cap, exact post-send timestamp sampling, NCBI `nodes.dmp`
     viral resolver (`8730c688`), enriched 56-ID supplement validator (`79dc8e77`), and atomic
     `os.link` JSON writer.
  2. Unified `68`-ID Audited Exposure Ledger (`56` historical `79dc8e77` ∪ `12` evaluated Card #5
     targets `ae1baf7d`, verifying exact disjointness `|56 ∪ 12| = 68`) with disjunctive (`OR`)
     matching across: (a) direct PDB ID, (b) `obs_spr` alias component (merging Pass-1 `obs_spr`
     edges for Card #5's 12 targets in the window!), and (c) exact copy-aware BA1 canonical
     composition signature (plus exact sound contrapositives `N1/N2/N3` on unproven historical BA1s).
  3. Explicit Prior-Contact Stratification (`Errata v1.1` E1): per-entry boolean contact bitmask
     (`T5..T1` + independent `OUT_OF_SCOPE_HISTORICAL_UNKNOWN`, NEVER masked by `T1/T2`!) + single
     mutually exclusive highest-contact primary tier. Honestly marks `9XZQ` (`T09`, already hard-
     excluded as a Card #5 target) with `T5_USED_FOR_LOCALREL_DEV` (chiral-sign sanity check).
  4. Exact Pure-Count Path P2 BA1 Multi-Subunit Solver + Sealed Cross-Boundary Proof (closing §264.4!):
     - Entry-level exclusion of ANY non-(`polypeptide(L)`/`polyribonucleotide`) entity (even 0-copy);
     - Solves exact `sum_P c_e == c_p`, `sum_R c_e == c_r`, `sum_e I(c_e > 0) == c_ent` (ZERO unproven
       `polymer_monomer_count` assumption — `polymer_monomer_count_matches_canonical_sum` logged as
       audit-only!); supports optional external proven `Path P1` evidence verified against all counts;
     - Seals `(entity_table_sha256, ba1_counts, proof_mode, copy_vector)` into `ba1_proof_digest_sha256`
       and re-verifies full proof directly inside eligibility evaluation so cross-boundary vector
       tampering is impossible!
  5. Explicit Deterministic Eligibility Priority Hierarchy (`Pre-Lock v1.0` §1.2 + `Errata v1.3–v1.4`):
     - `1 <= n_prot_pos <= 4`, `1 <= n_rna_pos <= 2`, `2 <= sum(c_e) <= 8`;
     - **Hard User Rule**: `total_ba1_len <= 2000` (strictly skipping `> 2000` mega-complexes!);
     - Long-RNA length proxy gate: `max_rna_len >= 25` nt;
     - Strict canonical AA/RNA sequences (`pdbx_seq_one_letter_code == pdbx_seq_one_letter_code_can`
       and standard 20 AA / `ACGU`), fail-closed on missing sequence;
     - Cross-entity sequence-equivalence permutation budget: merge identical `(norm_poly_type, can_seq_sha256)`
       BEFORE computing `prod_q (C_q!) <= 120`;
     - Pinned official NCBI `nodes.dmp` non-viral check (`EXCLUDED_VIRAL` beats `ELIGIBILITY_UNKNOWN_TAXONOMY`).
  6. Full-Frame Deduplicated Candidate Pool Output (NO premature `N_cap = 12` truncation in Gate 1!):
     - Deduplicates qualified candidates by exact copy-aware BA1 `composition_sig_sha256` keeping earliest
       `(release_day_utc, pdb_id)` representative, outputting the COMPLETE `pre_quota_dedup_eligible_ids`
       pool so Gate 2 builds the true full-frame homology/Rfam cluster graph before round-robin `k=2` quota!
     - Persists ZERO raw sequences and ZERO raw HTTP responses (`raw_sequences_or_responses_persisted = False`).

Modes:
  - `--mock_self_test --out_json <path>` (STRICTLY OFFLINE, network hard-blocked, zero real data!)
  - `--run_gate1_real --confirm_gate1_real_clash_only ...` (ONLY after Codex #1 approval!)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import time
import urllib.request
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
CARD6_MAX_BA1_LEN = 2000       # Hard User Rule: skip > 2000 mega-complexes!
CARD6_MIN_MAX_RNA_LEN = 25     # Length proxy: >= 1 RNA chain >= 25 nt in BA1!
CARD6_LOCALREL_DEV_IDS: frozenset[str] = frozenset({"9XZQ"})  # Honest disclosure: T09 chiral sign check!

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


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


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
) -> List[Dict[str, Any]]:
    """Loads Card #5's 12 evaluated targets from frozen `blind_reconciliation_ledger_v4_nobody.json`
    into the exact same validated record format used by `enriched56` (so all 68 IDs share one
    unified OR exposure engine!)."""
    raw = recon_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("receipt_validity") != "VALID_BLIND12_RECONCILIATION_AND_MODEL_VIEW" or obj.get("overall_pass") is not True:
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_NOT_VALID")
    rows = obj.get("reconciliation_rows")
    if type(rows) is not list or len(rows) != 12:
        raise g1v6.Gate1SafeError("ERR_CARD5_RECON12_COUNT_NOT_12")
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
            "alias_metadata_resolved": False,  # Updated from Pass-1 GraphQL if present in window!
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
    return out


def load_pinned_card5_gate1_window_id_set(
    gate1_v6_path: Path,
    expected_sha256: str,
    g1v6: Any,
) -> Set[str]:
    """Reads ONLY the set of entry PDB IDs whose content was machine-processed in Card #5 Gate 1
    (`b6ff1061`), solely for accurate `T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1` stratification."""
    raw = gate1_v6_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("schema") != "phase5_card5_gate1_full_window_result_v6" or obj.get("overall_pass") is not True:
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_INVALID")
    rows = obj.get("per_entry_audit")
    if type(rows) is not list:
        raise g1v6.Gate1SafeError("ERR_CARD5_GATE1_RECEIPT_MISSING_ROWS")
    return {g1v6.normalize_pdb_id(r["pdb_id"]) for r in rows}


def build_unified_68id_exposure_ledger(
    enriched56_records: Sequence[Dict[str, Any]],
    card5_12_records: Sequence[Dict[str, Any]],
    *,
    win_aliases: Dict[str, Set[str]],
    cand_alias_resolved_map: Dict[str, bool],
    g1v6: Any,
) -> List[Dict[str, Any]]:
    """Merges audited 56-ID historical records + 12 evaluated Card #5 records (verifying exact
    disjointness `|56 ∪ 12| == 68` in production, or exact disjointness for arbitrary mock sizes),
    populating live Pass-1 `obs_spr` alias resolution for any Card #5 record present in the window."""
    seen: Set[str] = set()
    merged: List[Dict[str, Any]] = []
    for hr in enriched56_records:
        cid = g1v6.normalize_pdb_id(hr["canonical_pdb_id"])
        if cid in seen:
            raise g1v6.Gate1SafeError("ERR_LEDGER68_DUP_IN_56")
        seen.add(cid)
        rec = dict(hr)
        rec["source_ledger"] = "HISTORICAL_56"
        merged.append(rec)
    for cr in card5_12_records:
        cid = g1v6.normalize_pdb_id(cr["canonical_pdb_id"])
        if cid in seen:
            raise g1v6.Gate1SafeError("ERR_LEDGER68_OVERLAP_BETWEEN_56_AND_12")
        seen.add(cid)
        rec = dict(cr)
        if cid in win_aliases:
            rec["obs_spr_alias_edges"] = sorted(win_aliases[cid])
            rec["alias_metadata_resolved"] = bool(cand_alias_resolved_map[cid])
        merged.append(rec)
    return merged


# =============================================================================
# 2. CARD #6 PURE-COUNT PATH P2 EXACT BA1 SOLVER + SEALED PROOF (CLOSING §264.4)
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
    """Solves exact BA1 per-entity copy vector from proven pure aggregate counts ONLY:
      sum_{PROT} c_e == c_p, sum_{RNA} c_e == c_r, sum_e I(c_e > 0) == c_ent
    (ZERO unproven `polymer_monomer_count` assumption!). Seals the input entities, aggregate counts,
    proof mode, and solution vector with `ba1_proof_digest_sha256`."""
    prot_ents = [e for e in entity_records_canon if e["norm_poly_type"] == "proteinChain"]
    rna_ents = [e for e in entity_records_canon if e["norm_poly_type"] == "rnaSequence"]
    ordered = prot_ents + rna_ents
    n_p = len(prot_ents)
    n_all = len(ordered)
    eids_set = {e["entity_id"] for e in ordered}

    if (c_p + c_r) != c_tot or c_ent > c_tot or c_ent < 2 or c_ent > n_all or c_p < 1 or c_r < 1:
        return {"proven": False, "status": "ELIGIBILITY_UNKNOWN_BA1_COUNT_CONTRADICTION", "classification": "EXACT_0"}

    # Optional external Path P1 proven per-entity evidence (verified against ALL 4 aggregate counts!)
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

    # Path P2: Complete branch-and-bound over all c_e >= 0 satisfying sum_P==c_p, sum_R==c_r, sum I(c_e>0)==c_ent
    # Stops early ONLY after finding 2 complete valid solutions (zero prefix truncation!)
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
            # Need at least 1 active RNA entity (since rem_r >= 1) and at most min(rem_r, rem_r_slots) active RNA!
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
    """Re-verifies sealed BA1 proof digest AND re-runs solver / count proof before eligibility (closing §264.4!)."""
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
# 3. CARD #6 PRIOR-CONTACT STRATIFICATION & DUAL-TRACK EVALUATION ENGINE
# =============================================================================
def classify_prior_contact_tier(
    cid: str,
    *,
    card5_12_ids: Set[str],
    card5_gate1_window_ids: Set[str],
    localrel_dev_ids: Set[str],
    has_out_of_scope_historical_unknown: bool,
) -> Tuple[str, Dict[str, bool]]:
    """Errata v1.1 E1: full boolean contact bitmask + single mutually exclusive highest-contact tier
    + independent OUT_OF_SCOPE_HISTORICAL_UNKNOWN flag (NEVER masked by T1/T2!)."""
    f_t5 = cid in localrel_dev_ids
    f_t4 = cid in card5_12_ids
    f_t3 = cid in card5_12_ids
    f_t2 = cid in card5_gate1_window_ids
    f_t1 = False
    if f_t5:
        tier = "T5_USED_FOR_LOCALREL_DEV"
    elif f_t4:
        tier = "T4_SCORE_OR_REF_VISIBLE"
    elif f_t3:
        tier = "T3_USED_FOR_PREDICTION_OR_INPUT_FETCHED"
    elif f_t2:
        tier = "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1"
    elif f_t1:
        tier = "T1_METADATA_ONLY_VISIBLE"
    else:
        tier = "T0_PRIOR_CONTACT_NOT_ESTABLISHED"
    bitmask = {
        "flag_t5_used_for_localrel_dev": f_t5,
        "flag_t4_score_or_ref_visible": f_t4,
        "flag_t3_used_for_prediction_or_input_fetched": f_t3,
        "flag_t2_machine_processed_public_content_card5_gate1": f_t2,
        "flag_t1_metadata_only_visible": f_t1,
        "flag_out_of_scope_historical_unknown": bool(has_out_of_scope_historical_unknown),
    }
    return tier, bitmask


def _finalize_card6_full_frame_pool(
    track_name: str,
    sorted_ids: Sequence[str],
    per_entry: Dict[str, Dict[str, Any]],
    disp_key: str,
) -> Dict[str, Any]:
    """Deduplicates qualified entries by exact copy-aware BA1 `composition_sig_sha256` keeping earliest
    `(release_day_utc, pdb_id)` representative — WITHOUT truncating at `N_cap=12` (Gate 2 builds the
    full-frame homology/Rfam cluster graph over this entire deduplicated pool first!)."""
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


def _evaluate_card6_dual_track_gate1(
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
    card5_gate1_window_ids: Set[str],
    card5_gate1_receipt_sha256: str,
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
                if type(ek) is not str or len(ek) == 0 or type(cnt) is not int or cnt < 0:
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
    card5_12_ids = {g1v6.normalize_pdb_id(r["canonical_pdb_id"]) for r in card5_12_records}

    node_to_comp, comp_to_win, exposed_comps = g1v6._build_alias_closure(win_aliases, ledger68_records)
    hist_unresolved_alias_ids = sorted(
        hr["canonical_pdb_id"] for hr in ledger68_records if not hr.get("alias_metadata_resolved", True)
    )

    sorted_ids = sorted(p1_ids, key=lambda cid: (p1_rev_map[cid][1], cid))
    per_entry: Dict[str, Dict[str, Any]] = {}

    for cid in sorted_ids:
        raw_ent = p1_raw_by_id[cid]
        cids = raw_ent["rcsb_entry_container_identifiers"]
        container_entry_id = g1v6.normalize_pdb_id(cids["entry_id"])
        status_code, init_rel, rev_dt, maj_r, min_r = p1_rev_map[cid]
        init_dt = g1v6.parse_strict_utc_timestamp(init_rel)

        contact_tier, contact_bitmask = classify_prior_contact_tier(
            cid,
            card5_12_ids=card5_12_ids,
            card5_gate1_window_ids=card5_gate1_window_ids,
            localrel_dev_ids=set(CARD6_LOCALREL_DEV_IDS),
            has_out_of_scope_historical_unknown=has_unbounded_out_of_scope_gaps,
        )

        # Priority 1: Window & active status
        struct_err: Optional[str] = None
        c_asm_ids = cids["assembly_ids"]
        c_pe_ids = cids["polymer_entity_ids"]
        asms = raw_ent["assemblies"]
        pes = raw_ent["polymer_entities"]
        if container_entry_id != cid:
            struct_err = "ELIGIBILITY_UNKNOWN_CONTAINER_ID_MISMATCH"
        elif c_asm_ids is None or asms is None:
            struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISSING"
        elif len(c_asm_ids) != len(set(c_asm_ids)):
            struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
        else:
            asm_actual = [a["rcsb_assembly_container_identifiers"]["assembly_id"] for a in asms]
            if len(asm_actual) != len(set(asm_actual)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ASSEMBLY_ID"
            elif set(asm_actual) != set(c_asm_ids):
                struct_err = "ELIGIBILITY_UNKNOWN_ASSEMBLY_LIST_MISMATCH"
            elif c_pe_ids is None or pes is None:
                struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISSING"
            elif len(c_pe_ids) != len(set(c_pe_ids)):
                struct_err = "ELIGIBILITY_UNKNOWN_DUPLICATE_ENTITY_ID"
            else:
                pe_actual = [pe["rcsb_polymer_entity_container_identifiers"]["entity_id"] for pe in pes]
                if len(pe_actual) != len(set(pe_actual)) or set(pe_actual) != set(c_pe_ids):
                    struct_err = "ELIGIBILITY_UNKNOWN_ENTITY_LIST_MISMATCH"
                else:
                    all_asyms: List[str] = []
                    for pe in pes:
                        al = pe["rcsb_polymer_entity_container_identifiers"]["asym_ids"]
                        if al is None or len(al) == 0 or len(al) != len(set(al)):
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
        ba1_copy_vector_audit: Optional[Dict[str, int]] = None
        mono_matches_sum: Optional[bool] = None
        elig_status = "ELIGIBLE"

        if status_code != "REL" or not (win_start_dt <= init_dt < win_end_dt):
            elig_status = "EXCLUDED_OUT_OF_WINDOW_OR_INACTIVE"
        elif struct_err is not None:
            elig_status = struct_err
        else:
            # Priority 3: Entry-level polymer entity inspection (forbidden DNA/hybrid/other excluded at entry level! E8 #2)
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
                # Priority 4: BA1 unique copy-vector proof via Pure-Count Path P2 (or verified Path P1)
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
                                # Re-verify sealed cross-boundary proof directly before eligibility (§264.4!)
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

                                # Check canonical sequence presence across ALL positive-copy entities
                                missing_seq = any(e["can_clean"] is None for e in pos_ents)
                                if not missing_seq:
                                    total_ba1_len = sum(ba1_copies[e["entity_id"]] * int(e["can_len"]) for e in ent_canon if ba1_copies[e["entity_id"]] > 0)
                                    max_rna_len = max((int(e["can_len"]) for e in pos_rna), default=0)
                                    if type(c_mono) is int:
                                        mono_matches_sum = (c_mono == total_ba1_len)

                                    collapsed_counts: Dict[Tuple[str, str], int] = defaultdict(int)
                                    noncanon_seq = False
                                    viral_hit = False
                                    tax_unk = False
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
                                    # Cross-entity sequence-equivalence permutation budget: prod(C_q!) (E8 #3!)
                                    pb = 1
                                    for cq in collapsed_counts.values():
                                        pb *= math.factorial(cq)
                                    perm_budget = pb

                                # Priority 5..9: Explicit deterministic Card #6 eligibility order!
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

        # Disjunctive (OR) Two-Path Exposure Evaluation against Unified 68-ID Ledger (56 ∪ 12; E1 #3!)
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

        # Primary exposure reason for BOTH tracks (Track 1 NEVER overwrites known HITs!)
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
            # Track 1 strict clean isolates entries with unbounded historical gaps OR prior T2 window contact!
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
        "schema": "phase5_card6_gate1_full_window_result_v1",
        "window_process_state": "COMPLETE_ENUMERATION_COMPLETED",
        "evaluation_state": "NOT_YET_EXECUTED",
        "receipt_validity": "VALID_CARD6_GATE1_FULL_FRAME_PRE_QUOTA_POOL",
        "overall_pass": True,
        "error_code": "OK",
        "consistency_mode": "TWO_PASS_OBSERVED_ID_AND_REVISION_CONSISTENCY_ONLY",
        "window_utc": [g1v6.LOCKED_WINDOW_START_UTC, g1v6.LOCKED_WINDOW_END_UTC],
        "window_naming_disclosure": "RETROSPECTIVE_RELEASE_CALENDAR_WINDOW_NOT_PROVEN_POST_CUTOFF",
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
# 4. TWO-PASS ORCHESTRATOR (REUSING VERIFIED CARD #5 v6 TRANSPORT PRIMITIVES!)
# =============================================================================
def execute_card6_gate1_v1_pipeline(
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
        unavail = {"pool_status": "UNAVAILABLE_PROCESS_NOT_COMPLETE", "estimand_status": "UNAVAILABLE_PROCESS_NOT_COMPLETE", "pre_quota_dedup_eligible_count": None, "pre_quota_dedup_eligible_ids": []}
        return {
            "schema": "phase5_card6_gate1_full_window_result_v1",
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
        res = _evaluate_card6_dual_track_gate1(
            g1v6=g1v6, s1=s1, s2=s2, p1_gql_batches=p1_gql_batches, p2_gql_batches=p2_gql_batches,
            p1_raw_by_id=p1_raw_by_id, p1_rev_map=p1_rev_map, p2_rev_map=p2_rev_map,
            request_logs=request_logs, total_response_bytes=total_resp_bytes[0],
            enriched56_records=enriched56_records, enriched56_sha256=enriched56_sha256,
            card5_12_records=card5_12_records, card5_12_recon_sha256=card5_12_recon_sha256,
            card5_gate1_window_ids=card5_gate1_window_ids, card5_gate1_receipt_sha256=card5_gate1_receipt_sha256,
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
# 5. OFFLINE MOCK SELF-TEST SUITE (ZERO REAL CARD #6 DATA; NETWORK BLOCKED!)
# =============================================================================
def _make_mock_entry(
    pdb_id: str,
    rel_utc: str,
    entities: Sequence[Tuple[str, str, str, int, int]],  # (eid, poly_type, seq, taxid, src_part)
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


def _make_mock_conn_factory(entries_ordered: Sequence[Dict[str, Any]]) -> Callable[..., Any]:
    by_id = {e["rcsb_id"]: e for e in entries_ordered}
    all_ids = [e["rcsb_id"] for e in entries_ordered]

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


def run_card6_gate1_mock_self_test(g1v6: Any) -> Dict[str, Any]:
    """Comprehensive strictly-offline synthetic self-test covering EVERY Card #6 Gate 1 contract!"""
    P_TAG = "polypeptide(L)"
    R_TAG = "polyribonucleotide"
    D_TAG = "polydeoxyribonucleotide"
    AA20 = "ACDEFGHIKLMNPQRSTVWY"

    def mk_p(seed: int, L: int) -> str:
        return "".join(AA20[(seed * 7 + i * 3) % 20] for i in range(L))

    def mk_r(seed: int, L: int) -> str:
        nts = "ACGU"
        return "".join(nts[(seed * 5 + i * 3) % 4] for i in range(L))

    # Synthetic historical-56 (1 mock record) & Card-5-12 (2 mock records incl. 9XZQ -> T5!)
    hist_p = mk_p(90, 80); hist_r = mk_r(90, 30)
    c5_p1 = mk_p(91, 90); c5_r1 = mk_r(91, 28)
    c5_p2 = mk_p(92, 100); c5_r2 = mk_r(92, 35)  # 9XZQ mock

    mock_e56 = [{
        "canonical_pdb_id": "8H01", "alias_metadata_resolved": True, "obs_spr_alias_edges": [],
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
    # 14 DISTINCT ELIGIBLE entries (proving Gate 1 does NOT prematurely truncate at N_cap=12!),
    # including multi-subunit 2P+1R, 3P+2R, boundary total_ba1_len == 2000, boundary max_rna_len == 25,
    # boundary perm_budget == 120 (5P+1R=6 chains, 5!=120), AND differing monomer_count (proving monomer_count is audit-only!)
    for idx in range(1, 15):
        pid = f"9C{idx:02d}"
        day = f"2025-12-{idx:02d}T00:00:00Z"
        if idx == 1:
            # 2P + 1R heterotrimer (1:1:1) with exact boundary max_rna_len = 25 & total_ba1_len = 2000!
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(1, 1000), 9606, 1), ("2", P_TAG, mk_p(2, 975), 9606, 1), ("3", R_TAG, mk_r(1, 25), 9606, 1)], c_ent=3, c_tot=3, c_p=2, c_r=1, c_mono=1999))
        elif idx == 2:
            # 3P + 2R heteropentamer (1:1:1:1:1) with 1 long RNA (40 nt) + 1 short companion RNA (10 nt) -> retained intact!
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(3, 200), 562, 1), ("2", P_TAG, mk_p(4, 150), 562, 1), ("3", P_TAG, mk_p(5, 180), 562, 1), ("4", R_TAG, mk_r(2, 40), 562, 1), ("5", R_TAG, mk_r(3, 10), 562, 1)], c_ent=5, c_tot=5, c_p=3, c_r=2))
        elif idx == 3:
            # 1P (5 copies, 5!=120) + 1R (1 copy, 30 nt) -> boundary perm_budget = 120 PASS!
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(6, 100), 9606, 1), ("2", R_TAG, mk_r(4, 30), 9606, 1)], c_ent=2, c_tot=6, c_p=5, c_r=1))
        else:
            entries.append(_make_mock_entry(pid, day, [("1", P_TAG, mk_p(10 + idx, 120 + idx), 9606, 1), ("2", R_TAG, mk_r(10 + idx, 28 + idx), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    # Cross-candidate exact composition duplicate of 9C04 -> DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION
    entries.append(_make_mock_entry("9DUP", "2025-12-20T00:00:00Z", [("1", P_TAG, mk_p(14, 124), 9606, 1), ("2", R_TAG, mk_r(14, 32), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    # Hard-cap exclusions:
    # - 2001 > 2000 (Hard User Rule mega-complex exclusion!)
    entries.append(_make_mock_entry("9BIG", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(50, 1976), 9606, 1), ("2", R_TAG, mk_r(50, 25), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - max_rna_len = 24 < 25
    entries.append(_make_mock_entry("9SRN", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(51, 150), 9606, 1), ("2", R_TAG, mk_r(51, 24), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Cross-entity identical-seq permutation budget: 2 PROT entities with SAME seq, 1 copy each? No, 1P(5 copies) + 2R(same seq, 1+1) -> 5!*2! = 240 > 120!
    same_r = mk_r(52, 30)
    entries.append(_make_mock_entry("9PRM", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(52, 100), 9606, 1), ("2", R_TAG, same_r, 9606, 1), ("3", R_TAG, same_r, 9606, 1)], c_ent=3, c_tot=7, c_p=5, c_r=2))
    # - Ambiguous 2P + 1R with c_p=4, c_r=2 (3 pure-count solutions (1,3,2)/(2,2,2)/(3,1,2)) -> ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES!
    entries.append(_make_mock_entry("9AMB", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(53, 120), 9606, 1), ("2", P_TAG, mk_p(54, 140), 9606, 1), ("3", R_TAG, mk_r(53, 30), 9606, 1)], c_ent=3, c_tot=6, c_p=4, c_r=2))
    # - Entry-level 0-copy DNA -> EXCLUDED_FORBIDDEN_POLYMER_TYPE!
    entries.append(_make_mock_entry("9DNA", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(55, 120), 9606, 1), ("2", R_TAG, mk_r(55, 30), 9606, 1), ("3", D_TAG, "ACGTACGTAC", 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Viral taxid (2697049) -> EXCLUDED_VIRAL!
    entries.append(_make_mock_entry("9VIR", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(56, 120), 2697049, 1), ("2", R_TAG, mk_r(56, 30), 2697049, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Missing canonical sequence on positive-copy entity -> ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE!
    e_mseq = _make_mock_entry("9MSQ", "2025-12-15T00:00:00Z", [("1", P_TAG, mk_p(58, 120), 9606, 1), ("2", R_TAG, mk_r(58, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1)
    e_mseq["polymer_entities"][1]["entity_poly"]["pdbx_seq_one_letter_code_can"] = None
    entries.append(e_mseq)

    # 68-ID OR Exposure tests:
    # - Card #5 direct IDs (9PMM -> T4, 9XZQ -> T5!)
    entries.append(_make_mock_entry("9PMM", "2025-12-17T00:00:00Z", [("1", P_TAG, c5_p1, 9606, 1), ("2", R_TAG, c5_r1, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1, obs_spr=[{"id": "SPRSDE", "pdb_id": "9PMM", "replace_pdb_id": "9ALS"}]))
    entries.append(_make_mock_entry("9XZQ", "2026-01-14T00:00:00Z", [("1", P_TAG, c5_p2, 9606, 1), ("2", R_TAG, c5_r2, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Alias of Card #5 9PMM -> EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68!
    entries.append(_make_mock_entry("9ALS", "2025-12-18T00:00:00Z", [("1", P_TAG, mk_p(57, 110), 9606, 1), ("2", R_TAG, mk_r(57, 30), 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Composition collision with Card #5 9XZQ -> EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68!
    entries.append(_make_mock_entry("9C5C", "2026-01-15T00:00:00Z", [("1", P_TAG, c5_p2, 9606, 1), ("2", R_TAG, c5_r2, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))
    # - Composition collision with historical 8H01 -> EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68!
    entries.append(_make_mock_entry("9H5C", "2025-12-16T00:00:00Z", [("1", P_TAG, hist_p, 9606, 1), ("2", R_TAG, hist_r, 9606, 1)], c_ent=2, c_tot=2, c_p=1, c_r=1))

    entries.sort(key=lambda e: (e["rcsb_accession_info"]["initial_release_date"], e["rcsb_id"]))
    tax_res = g1v6.dict_taxonomy_resolver({9606: False, 562: False, 2697049: True})
    env_ok = {"HTTP_PROXY": g1v6.LOCKED_PROXY_URL, "HTTPS_PROXY": g1v6.LOCKED_PROXY_URL, "http_proxy": g1v6.LOCKED_PROXY_URL, "https_proxy": g1v6.LOCKED_PROXY_URL, "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1"}

    # Simulate Card #5 Gate 1 window IDs containing 9C01..9C10 + 9PMM + 9XZQ (leaving 9C11..9C14 as T0!)
    mock_c5_g1_ids = {f"9C{i:02d}" for i in range(1, 11)} | {"9PMM", "9XZQ"}
    fixed_ts = lambda: "2026-12-30T00:00:00Z"

    rep = execute_card6_gate1_v1_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries), env=env_ok,
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, expected_ledger68_count=3, has_unbounded_out_of_scope_gaps=True,
        page_size=10, graphql_batch_size=8, wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    assert rep["overall_pass"] is True and rep["error_code"] == "OK"
    by_id = {r["pdb_id"]: r for r in rep["per_entry_audit"]}

    # Verify Track 1 strict clean == 0 (NO_ESTIMAND), Track 2 full-frame pool == ALL 14 (NO premature N_cap=12 cut!)
    assert rep["track1_strict_clean"]["pre_quota_dedup_eligible_count"] == 0 and rep["track1_strict_clean"]["estimand_status"] == "NO_ESTIMAND"
    assert rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"] == 14
    assert rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_ids"] == [f"9C{i:02d}" for i in range(1, 15)]

    # Verify exact boundary & multi-subunit records
    assert by_id["9C01"]["total_ba1_len"] == 2000 and by_id["9C01"]["max_rna_len"] == 25 and by_id["9C01"]["polymer_monomer_count_matches_canonical_sum_audit_only"] is False
    assert by_id["9C02"]["n_prot_entities_pos"] == 3 and by_id["9C02"]["n_rna_entities_pos"] == 2 and by_id["9C02"]["total_ba1_chains"] == 5
    assert by_id["9C03"]["perm_budget"] == 120 and by_id["9C03"]["track2_final_disposition"] == "QUALIFIED_FULL_FRAME_POOL"
    assert by_id["9DUP"]["track2_final_disposition"] == "DEDUP_REMOVED_CROSS_CANDIDATE_EXACT_COMPOSITION"
    assert by_id["9BIG"]["track2_final_disposition"] == "EXCLUDED_BA1_LEN_GT_2000" and by_id["9BIG"]["total_ba1_len"] == 2001
    assert by_id["9SRN"]["track2_final_disposition"] == "EXCLUDED_MAX_RNA_LEN_LT_25" and by_id["9SRN"]["max_rna_len"] == 24
    assert by_id["9PRM"]["track2_final_disposition"] == "EXCLUDED_PERMUTATION_BUDGET_GT_120" and by_id["9PRM"]["perm_budget"] == 240
    # Unproven BA1 / entry-level DNA / missing sequence -> eligibility_status records exact cause AND track2 isolates exposure unknown conservatively!
    assert by_id["9AMB"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES" and by_id["9AMB"]["track2_final_disposition"] == "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER68"
    assert by_id["9DNA"]["eligibility_status"] == "EXCLUDED_FORBIDDEN_POLYMER_TYPE" and by_id["9DNA"]["track2_final_disposition"] == "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER68"
    assert by_id["9MSQ"]["eligibility_status"] == "ELIGIBILITY_UNKNOWN_MISSING_SEQUENCE" and by_id["9MSQ"]["track2_final_disposition"] == "ISOLATED_EXPOSURE_UNKNOWN_WITHIN_LEDGER68"
    assert by_id["9VIR"]["track2_final_disposition"] == "EXCLUDED_VIRAL"

    # Verify 68-ID OR exposure + T0..T5 contact stratification (9XZQ -> T5, 9PMM -> T4, 9C01 -> T2, 9C11 -> T0!)
    assert by_id["9PMM"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68" and by_id["9PMM"]["prior_contact_primary_tier"] == "T4_SCORE_OR_REF_VISIBLE"
    assert by_id["9XZQ"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68" and by_id["9XZQ"]["prior_contact_primary_tier"] == "T5_USED_FOR_LOCALREL_DEV"
    assert by_id["9ALS"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS_68"
    assert by_id["9C5C"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68"
    assert by_id["9H5C"]["track2_final_disposition"] == "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED_68"
    assert by_id["9C01"]["prior_contact_primary_tier"] == "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1"
    assert by_id["9C11"]["prior_contact_primary_tier"] == "T0_PRIOR_CONTACT_NOT_ESTABLISHED"
    assert all(r["prior_contact_bitmask"]["flag_out_of_scope_historical_unknown"] is True for r in rep["per_entry_audit"])

    # Verify Codex #1 §264.4 sealed cross-boundary BA1 proof tamper rejection!
    ent_tamper = [
        {"entity_id": "1", "norm_poly_type": "proteinChain", "can_len": 600, "can_seq_sha256": "a" * 64},
        {"entity_id": "2", "norm_poly_type": "proteinChain", "can_len": 700, "can_seq_sha256": "b" * 64},
        {"entity_id": "3", "norm_poly_type": "rnaSequence",  "can_len": 25,  "can_seq_sha256": "c" * 64},
    ]
    p_valid = solve_card6_pure_count_ba1_exact(ent_tamper, c_ent=3, c_tot=4, c_p=3, c_r=1, local_ba1_evidence={"1": 1, "2": 2, "3": 1})
    assert p_valid["proven"] is True
    p_mut = dict(p_valid); p_mut["copy_vector"] = {"1": 2, "2": 1, "3": 1}  # Codex #1 §264.4 exact attack!
    tamper_caught = False
    try:
        verify_sealed_ba1_proof_before_eligibility(ent_tamper, (3, 4, 3, 1), p_mut, local_ba1_evidence={"1": 1, "2": 2, "3": 1})
    except RuntimeError:
        tamper_caught = True
    assert tamper_caught is True

    # Verify proxy env rejection
    bad_env_rep = execute_card6_gate1_v1_pipeline(
        g1v6=g1v6, conn_factory=_make_mock_conn_factory(entries), env={"HTTP_PROXY": "http://bad:1"},
        enriched56_records=mock_e56, enriched56_sha256="0" * 64,
        card5_12_records=mock_c5_12, card5_12_recon_sha256="1" * 64,
        card5_gate1_window_ids=mock_c5_g1_ids, card5_gate1_receipt_sha256="2" * 64,
        taxonomy_resolver=tax_res, wall_utc_fn=fixed_ts, arm_os_hard_watchdog=False,
    )
    assert bad_env_rep["overall_pass"] is False and bad_env_rep["error_code"] == "ERR_PROXY_ENV_VIOLATION"

    return {
        "schema": "phase5_card6_gate1_offline_mock_audit_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "card5_g1v6_module_sha256": PINNED_CARD5_G1V6_SHA256,
        "total_mock_entries": len(entries),
        "track1_strict_clean_pool_count": rep["track1_strict_clean"]["pre_quota_dedup_eligible_count"],
        "track2_ledger68_full_frame_pool_count": rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"],
        "no_premature_n_cap_12_truncation_verified": (rep["track2_ledger68_desc"]["pre_quota_dedup_eligible_count"] == 14),
        "disposition_counts_track2": rep["track2_ledger68_desc"]["disposition_counts"],
        "prior_contact_primary_tier_counts": rep["prior_contact_primary_tier_counts"],
        "sealed_ba1_proof_tamper_caught": tamper_caught,
        "proxy_env_guard_error_code": bad_env_rep["error_code"],
        "ALL_CARD6_GATE1_MOCK_TESTS_PASS": True,
    }


def run_live_card6_gate1_full_window(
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
    c5_12_recs = load_pinned_card5_12_exposure_records(card5_12_recon_json, PINNED_CARD5_BLIND12_RECON_SHA256, g1v6)
    c5_g1_ids = load_pinned_card5_gate1_window_id_set(card5_gate1_v6_json, PINNED_CARD5_GATE1_V6_RECEIPT_SHA256, g1v6)
    tax_res = g1v6.load_ncbi_nodes_dmp_viral_resolver(taxonomy_nodes_dmp, PINNED_TAXONOMY_NODES_DMP_SHA256)

    report = execute_card6_gate1_v1_pipeline(
        g1v6=g1v6, conn_factory=http.client.HTTPSConnection, env=env_map,
        enriched56_records=e56_recs, enriched56_sha256=PINNED_ENRICHED56_SHA256,
        card5_12_records=c5_12_recs, card5_12_recon_sha256=PINNED_CARD5_BLIND12_RECON_SHA256,
        card5_gate1_window_ids=c5_g1_ids, card5_gate1_receipt_sha256=PINNED_CARD5_GATE1_V6_RECEIPT_SHA256,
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
        print("CARD6_GATE1_ERROR:ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY", file=sys.stderr)
        sys.exit(2)
    if os.getuid() != 65534 or os.getgid() != 65534:
        print(f"CARD6_GATE1_ERROR:ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}", file=sys.stderr)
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
        print("CARD6_GATE1_ERROR:ERR_EXACTLY_ONE_MODE_REQUIRED", file=sys.stderr)
        sys.exit(2)

    if args.mock_self_test:
        g1v6._block_network_for_offline_mode()
        res = run_card6_gate1_mock_self_test(g1v6)
        sha = g1v6.write_json_atomic_verified(Path(args.out_json), res)
        print(json.dumps({"ALL_CARD6_GATE1_MOCK_TESTS_PASS": res["ALL_CARD6_GATE1_MOCK_TESTS_PASS"], "out_json": args.out_json, "sha256": sha}, indent=2))
        return

    if not (args.confirm_gate1_real_clash_only and args.expected_script_sha256 and args.enriched56_json and args.card5_12_recon_json and args.card5_gate1_v6_json and args.taxonomy_nodes_dmp):
        print("CARD6_GATE1_ERROR:ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED", file=sys.stderr)
        sys.exit(2)
    sha, ok, ec = run_live_card6_gate1_full_window(
        g1v6=g1v6,
        expected_script_sha256=args.expected_script_sha256,
        enriched56_json=Path(args.enriched56_json),
        card5_12_recon_json=Path(args.card5_12_recon_json),
        card5_gate1_v6_json=Path(args.card5_gate1_v6_json),
        taxonomy_nodes_dmp=Path(args.taxonomy_nodes_dmp),
        out_path=Path(args.out_json),
    )
    if ok:
        print(json.dumps({"CARD6_GATE1_LIVE_OK": True, "sha256": sha, "out_json": args.out_json}, indent=2))
        return
    print(f"CARD6_GATE1_LIVE_FAILED code={ec} sha256={sha}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
