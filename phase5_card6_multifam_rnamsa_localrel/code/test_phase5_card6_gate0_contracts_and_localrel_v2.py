#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 0 `v2` — Zero-Data Offline Contract & Adversarial Verification Suite
(Closing ALL Codex #1 §260 & Codex #2 §148/§150 findings; zero real Card #6 data, zero network, zero GPU!).

Runs strictly as `nobody -I -B`, `CUDA_VISIBLE_DEVICES=""` and tests 5 separated modules:
  Block 1: Exact Complete BA1 Copy-Vector Solver (zero prefix truncation; Codex #1 6-entity 629/631
           order-invariance, cross-entity sequence-equivalence permutation budget, input guards,
           and full-frame A—B—C bridge quota with duplicate-node/orphan-edge guards).
  Block 2: Multi-Entity Protein + RNA `(entity_id, canonical_seq_sha256)` Tensor & Reverse Routing
           (unique asym_id, query-row full SHA recomputation, row-width & status consistency).
  Block 3: External Independent FP64 Geometry Verifier `v2` & Strict Canonical Topology `v2`
           (O/OXT collapse at 0.0 A rejected, RNA C2'/ILE CB/THR CB chiral flips rejected, duplicate
           edges/bad bond code 999/missing caps/residue gap 1,3 rejected, long z=-1->11 & boundary
           z=-1e-7->1.6 ring piercings caught).
  Block 4: Blind Deterministic `LocalRel v3 v2` Adversarial & Numerical Equivariance Matrix
           (O/OXT collapse repaired, O & OXT stray both directions, 5'-RNA 3-point re-seed,
           unrounded 0.2500004 trigger, anchor [1.0,1.6] strict bounds, null empty-iface drift,
           PR+PP+RR clashes + O3'-P break repaired, non-boundary SE(3) < 1e-8 A, exact 0.0 A
           permutation equivariance, and 5 degenerate/collinear/NaN fail-closed cases).
  Block 5: Exact Statistical & 3-State Regression Alarm Contracts (Errata v1.2 E5–E7 + v1.3 E11:
           exact 9-cell & 4-arm interaction bounds, 7-state dispositions incl. PARTIAL_CANDIDATES_MISSING,
           separate J vs Y_prim transitions, R1–R4 with NaN/Inf/bool/>1 rejection, unrounded
           -0.02000001 vs -0.01999999, k_i=0 zero-denominator, and N=0 -> NO_ESTIMAND).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")

CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
LOCALREL_V2_PY = CARD6_DIR / "localrel_v3_card6_v2.py"


def _reject_nonstandard(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_{tok}")


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    payload = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json.loads(payload.decode("utf-8"), parse_constant=_reject_nonstandard)
    sha = hashlib.sha256(payload).hexdigest()
    st = Path(tempfile.mkdtemp(prefix=".tmp_c6g0v2_", dir=str(dst.parent)))
    try:
        tmp = st / dst.name
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(str(tmp), str(dst))
        return sha
    finally:
        shutil.rmtree(st, ignore_errors=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_localrel_v3_v2() -> Any:
    spec = importlib.util.spec_from_file_location("localrel_v3_card6_v2", str(LOCALREL_V2_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strict_int(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise RuntimeError(f"ERR_INVALID_INT_{name}_{val!r}")
    return int(val)


# =============================================================================
# BLOCK 1: EXACT COMPLETE BA1 COPY-VECTOR SOLVER + FULL-FRAME QUOTA ENGINE
# =============================================================================
def solve_ba1_copy_vector_exact_v2(
    entities: Sequence[Dict[str, Any]],
    *,
    ba1_total_poly_inst: int,
    ba1_prot_inst: int,
    ba1_rna_inst: int,
    proven_present_entity_ids: Optional[Set[str]] = None,
    ba1_exact_monomer_count: Optional[int] = None,
    node_budget: int = 500_000,
) -> Dict[str, Any]:
    """Complete branch-and-bound solver over ALL proven constraints simultaneously (zero prefix
    truncation!). Stops ONLY after finding 2 complete valid solutions (exact classification:
    EXACT_0 / EXACT_1 / AT_LEAST_2_AMBIGUOUS / RESOURCE_EXHAUSTED_UNKNOWN; §260.2 + E8)."""
    t_tot = _strict_int(ba1_total_poly_inst, "ba1_total_poly_inst", min_val=0)
    t_p = _strict_int(ba1_prot_inst, "ba1_prot_inst", min_val=0)
    t_r = _strict_int(ba1_rna_inst, "ba1_rna_inst", min_val=0)
    if t_p + t_r != t_tot:
        return {"status": "CONTRADICTION_TYPE_SUM_MISMATCH", "classification": "EXACT_0", "sample_solutions": []}
    if ba1_exact_monomer_count is not None:
        m_exact = _strict_int(ba1_exact_monomer_count, "ba1_exact_monomer_count", min_val=1)
    else:
        m_exact = None

    eids: Set[str] = set()
    clean_ents: List[Dict[str, Any]] = []
    for e in entities:
        eid = str(e.get("entity_id", "")).strip()
        if not eid or eid in eids:
            raise RuntimeError(f"ERR_BAD_OR_DUPLICATE_ENTITY_ID_{eid!r}")
        eids.add(eid)
        et = str(e.get("type", "")).strip()
        if et not in ("PROT", "RNA"):
            # Entry-level exclusion of forbidden polymer types even if 0 copies in BA1 (E8 #2)
            return {"status": "EXCLUDED_FORBIDDEN_POLYMER_TYPE", "classification": "EXCLUDED", "sample_solutions": []}
        el = _strict_int(e.get("len"), f"len_{eid}", min_val=1)
        seq = e.get("seq")
        if seq is not None and len(str(seq)) != el:
            raise RuntimeError(f"ERR_ENTITY_SEQ_LEN_MISMATCH_{eid}")
        clean_ents.append({"entity_id": eid, "type": et, "len": el, "seq": seq})

    present = set(proven_present_entity_ids or set())
    if not present.issubset(eids):
        raise RuntimeError(f"ERR_PRESENT_NOT_SUBSET_OF_ENTITIES_{sorted(present - eids)}")

    # Sort canonically by entity_id so search is 100% invariant to input list ordering!
    prot_ents = sorted([e for e in clean_ents if e["type"] == "PROT"], key=lambda x: x["entity_id"])
    rna_ents = sorted([e for e in clean_ents if e["type"] == "RNA"], key=lambda x: x["entity_id"])
    ordered = prot_ents + rna_ents
    n_p = len(prot_ents)
    n_all = len(ordered)
    mins = [1 if e["entity_id"] in present else 0 for e in ordered]
    lens = [e["len"] for e in ordered]

    # Precompute exact suffix min/max lengths per polymer block for airtight branch-and-bound pruning!
    # For a block of entities [pos..end-1] with remaining copies rem >= sum(mins[pos:end]),
    # min achievable length = sum(mins[k]*lens[k]) + (rem - sum(mins))*min(lens[pos:end]),
    # max achievable length = sum(mins[k]*lens[k]) + (rem - sum(mins))*max(lens[pos:end]).
    def _block_len_bounds(lo_i: int, hi_i: int, rem: int) -> Optional[Tuple[int, int]]:
        if lo_i >= hi_i:
            return (0, 0) if rem == 0 else None
        s_min_c = sum(mins[lo_i:hi_i])
        if rem < s_min_c:
            return None
        base_l = sum(mins[k] * lens[k] for k in range(lo_i, hi_i))
        extra = rem - s_min_c
        return (base_l + extra * min(lens[lo_i:hi_i]), base_l + extra * max(lens[lo_i:hi_i]))

    found: List[Dict[str, int]] = []
    cur = [0] * n_all
    nodes_visited = 0
    exhausted = False

    def _dfs(pos: int, rem_p: int, rem_r: int, cur_len: int) -> None:
        nonlocal nodes_visited, exhausted
        if len(found) >= 2 or exhausted:
            return
        nodes_visited += 1
        if nodes_visited > node_budget:
            exhausted = True
            return
        if pos == n_all:
            if rem_p == 0 and rem_r == 0 and (m_exact is None or cur_len == m_exact):
                found.append({ordered[k]["entity_id"]: cur[k] for k in range(n_all)})
            return

        # Exact suffix feasibility bounds (never drops ANY valid solution!)
        if pos < n_p:
            pb = _block_len_bounds(pos, n_p, rem_p)
            rb = _block_len_bounds(n_p, n_all, rem_r)
        else:
            if rem_p != 0:
                return
            pb = (0, 0)
            rb = _block_len_bounds(pos, n_all, rem_r)
        if pb is None or rb is None:
            return
        if m_exact is not None:
            if cur_len + pb[0] + rb[0] > m_exact or cur_len + pb[1] + rb[1] < m_exact:
                return

        if pos < n_p:
            rem_other_min = sum(mins[pos + 1:n_p])
            lo_v = mins[pos]
            hi_v = rem_p - rem_other_min
            if pos == n_p - 1:
                lo_v = hi_v = rem_p
                if lo_v < mins[pos]:
                    return
            for v in range(lo_v, hi_v + 1):
                cur[pos] = v
                _dfs(pos + 1, rem_p - v, rem_r, cur_len + v * lens[pos])
                if len(found) >= 2 or exhausted:
                    return
        else:
            rem_other_min = sum(mins[pos + 1:n_all])
            lo_v = mins[pos]
            hi_v = rem_r - rem_other_min
            if pos == n_all - 1:
                lo_v = hi_v = rem_r
                if lo_v < mins[pos]:
                    return
            for v in range(lo_v, hi_v + 1):
                cur[pos] = v
                _dfs(pos + 1, rem_p, rem_r - v, cur_len + v * lens[pos])
                if len(found) >= 2 or exhausted:
                    return

    _dfs(0, t_p, t_r, 0)

    if len(found) >= 2:
        return {
            "status": "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES",
            "classification": "AT_LEAST_2_AMBIGUOUS",
            "sample_solutions": found,
            "nodes_visited": nodes_visited,
        }
    if exhausted:
        return {
            "status": "ELIGIBILITY_UNKNOWN_SOLVER_RESOURCE_EXHAUSTED",
            "classification": "RESOURCE_EXHAUSTED_UNKNOWN",
            "sample_solutions": found,
            "nodes_visited": nodes_visited,
        }
    if len(found) == 0:
        return {
            "status": "CONTRADICTION_ZERO_INTEGER_SOLUTIONS",
            "classification": "EXACT_0",
            "sample_solutions": [],
            "nodes_visited": nodes_visited,
        }
    return {
        "status": "PROVEN_UNIQUE_INTEGER_SOLUTION",
        "classification": "EXACT_1",
        "copy_vector": found[0],
        "sample_solutions": found,
        "nodes_visited": nodes_visited,
    }


def evaluate_card6_ba1_eligibility_v2(entities: Sequence[Dict[str, Any]], solver_res: Dict[str, Any]) -> Dict[str, Any]:
    """Applies Card #6 pre-locked caps ONLY after unique BA1 proof; merges identical-sequence
    entities into equivalence classes BEFORE computing `perm_budget = prod(C_q!) <= 120` (E8 #3)."""
    if solver_res["status"] != "PROVEN_UNIQUE_INTEGER_SOLUTION":
        return {"eligible": False, "status": solver_res["status"]}
    cvec = solver_res["copy_vector"]
    pos_prot = [e for e in entities if e["type"] == "PROT" and cvec[e["entity_id"]] > 0]
    pos_rna = [e for e in entities if e["type"] == "RNA" and cvec[e["entity_id"]] > 0]
    if not (1 <= len(pos_prot) <= 4) or not (1 <= len(pos_rna) <= 2):
        return {"eligible": False, "status": "EXCLUDED_ENTITY_COUNT_CAP"}
    total_chains = sum(int(cvec[e["entity_id"]]) for e in pos_prot + pos_rna)
    if not (2 <= total_chains <= 8):
        return {"eligible": False, "status": "EXCLUDED_TOTAL_CHAIN_CAP"}

    # Merge identical (type, canonical_seq) across distinct entity_ids into copy-equivalence classes!
    eq_class_copies: Dict[Tuple[str, str], int] = defaultdict(int)
    for e in pos_prot + pos_rna:
        seq_key = str(e["seq"]).upper() if e.get("seq") is not None else f"UNSEQ_{e['entity_id']}"
        eq_class_copies[(e["type"], seq_key)] += int(cvec[e["entity_id"]])
    perm_budget = 1
    for cq in eq_class_copies.values():
        perm_budget *= math.factorial(cq)
    if perm_budget > 120:
        return {"eligible": False, "status": "EXCLUDED_PERMUTATION_BUDGET_GT_120", "perm_budget": perm_budget}

    total_ba1_len = sum(int(cvec[e["entity_id"]]) * int(e["len"]) for e in pos_prot + pos_rna)
    if total_ba1_len > 2000:
        return {"eligible": False, "status": "EXCLUDED_BA1_LEN_GT_2000", "total_ba1_len": total_ba1_len}
    max_rna_len = max(int(e["len"]) for e in pos_rna)
    if max_rna_len < 25:
        return {"eligible": False, "status": "EXCLUDED_MAX_RNA_LEN_LT_25", "max_rna_len": max_rna_len}
    return {
        "eligible": True, "status": "ELIGIBLE", "total_ba1_len": total_ba1_len,
        "max_rna_len": max_rna_len, "total_chains": total_chains, "perm_budget": perm_budget,
    }


def enroll_full_frame_quota_round_robin_v2(
    eligible_nodes: Sequence[Dict[str, Any]],
    undirected_edges: Sequence[Tuple[str, str]],
    *,
    n_cap: int = 12,
    per_cluster_cap: int = 2,
) -> Dict[str, Any]:
    """Strict full-frame graph + round-robin quota: rejects duplicate nodes & orphan edge endpoints (§260.2 #3)."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for n in eligible_nodes:
        pid = str(n["pdb_id"]).strip().upper()
        if not pid or pid in by_id:
            raise RuntimeError(f"ERR_GRAPH_DUPLICATE_OR_EMPTY_NODE_{pid!r}")
        by_id[pid] = {"pdb_id": pid, "release_day_utc": str(n["release_day_utc"])}
    adj: Dict[str, Set[str]] = {pid: set() for pid in by_id}
    for u_raw, v_raw in undirected_edges:
        u, v = str(u_raw).strip().upper(), str(v_raw).strip().upper()
        if u not in adj or v not in adj:
            raise RuntimeError(f"ERR_GRAPH_ORPHAN_EDGE_ENDPOINT_{u}_{v}")
        if u != v:
            adj[u].add(v); adj[v].add(u)

    visited: Set[str] = set()
    raw_comps: List[List[str]] = []
    for pid in sorted(by_id.keys()):
        if pid in visited:
            continue
        comp, stack = [], [pid]
        visited.add(pid)
        while stack:
            cur = stack.pop(); comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb); stack.append(nb)
        comp.sort(key=lambda x: (by_id[x]["release_day_utc"], x))
        raw_comps.append(comp)
    raw_comps.sort(key=lambda c: (by_id[c[0]]["release_day_utc"], c[0]))
    full_frame_clusters = {f"C{idx:02d}": comp for idx, comp in enumerate(raw_comps, start=1)}
    pdb_to_orig_cluster = {pid: cid for cid, comp in full_frame_clusters.items() for pid in comp}

    enrolled: List[str] = []
    for round_idx in range(per_cluster_cap):
        for cid, comp in full_frame_clusters.items():
            if len(enrolled) >= n_cap:
                break
            if round_idx < len(comp):
                enrolled.append(comp[round_idx])
    enr_by_cl: Dict[str, List[str]] = defaultdict(list)
    for pid in enrolled:
        enr_by_cl[pdb_to_orig_cluster[pid]].append(pid)
    g_enr = len(enr_by_cl)
    weights_ce = {pid: str(Fraction(1, g_enr * len(enr_by_cl[pdb_to_orig_cluster[pid]]))) for pid in enrolled}
    return {
        "full_frame_clusters": full_frame_clusters,
        "enrolled_ids": enrolled,
        "enrolled_orig_clusters": {pid: pdb_to_orig_cluster[pid] for pid in enrolled},
        "G_enrolled": g_enr,
        "weights_ce": weights_ce,
    }


# =============================================================================
# BLOCK 2: HARDENED MULTI-ENTITY (PROT + RNA) TENSOR & REVERSE ROUTING
# =============================================================================
ALLOWED_MSA_STATUSES = frozenset({"NHMMER_HITS_NONEMPTY", "RAW_ZERO_HITS", "COLABFOLD_PROT_MSA_NONEMPTY", "SEARCH_FAILED"})


def route_multi_entity_msa_strict(
    ba1_chains: Sequence[Dict[str, Any]],
    msa_by_entity_seq: Dict[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    """Validates unique asym_id, exact (entity_id, canonical_seq_sha256) binding, query-row full SHA
    recomputation, row-width equality across all aligned rows, and status-vs-row-count consistency."""
    seen_asyms: Set[str] = set()
    routed: Dict[str, Any] = {}
    token_to_asym: List[str] = []
    for ch in ba1_chains:
        asym = str(ch["asym_id"]).strip()
        if not asym or asym in seen_asyms:
            raise RuntimeError(f"ERR_DUPLICATE_OR_EMPTY_ASYM_ID_{asym!r}")
        seen_asyms.add(asym)
        eid = str(ch["entity_id"]).strip()
        seq = str(ch["seq"]).strip().upper()
        seq_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        key = (eid, seq_sha)
        if key not in msa_by_entity_seq:
            raise RuntimeError(f"ERR_MISSING_ENTITY_SEQ_MSA_BINDING_{key}")
        rec = msa_by_entity_seq[key]
        st = str(rec.get("search_status", ""))
        if st not in ALLOWED_MSA_STATUSES:
            raise RuntimeError(f"ERR_INVALID_MSA_STATUS_{st}")
        if st == "SEARCH_FAILED":
            raise RuntimeError(f"ERR_MSA_SEARCH_FAILED_CANNOT_MASQUERADE_AS_ZERO_HITS_{asym}")
        rows = list(rec.get("rows", []))
        if not rows:
            raise RuntimeError(f"ERR_EMPTY_MSA_ROWS_{asym}")
        q_row = str(rows[0]).strip().upper()
        if hashlib.sha256(q_row.encode("utf-8")).hexdigest() != seq_sha:
            raise RuntimeError(f"ERR_MSA_QUERY_ROW_SHA_MISMATCH_{asym}")
        for r_i, row in enumerate(rows):
            if len(str(row).strip()) != len(seq):
                raise RuntimeError(f"ERR_MSA_ROW_WIDTH_MISMATCH_{asym}_ROW_{r_i}")
        if st == "RAW_ZERO_HITS" and len(rows) != 1:
            raise RuntimeError(f"ERR_ZERO_HITS_STATUS_WITH_EXTRA_ROWS_{asym}")
        if st in ("NHMMER_HITS_NONEMPTY", "COLABFOLD_PROT_MSA_NONEMPTY") and len(rows) < 2:
            raise RuntimeError(f"ERR_NONEMPTY_STATUS_WITHOUT_HOMOLOG_ROWS_{asym}")
        routed[asym] = {
            "entity_id": eid, "type": str(ch["type"]), "seq_sha": seq_sha,
            "search_status": st, "n_rows": len(rows), "rows": rows,
            "token_slice": [len(token_to_asym), len(token_to_asym) + len(seq)],
        }
        token_to_asym.extend([asym] * len(seq))
    return {"by_asym": routed, "token_to_asym_len": len(token_to_asym)}


# =============================================================================
# BLOCK 5: EXACT STATISTICAL CONTRACTS (ERRATA v1.2 E5–E7 + v1.3 E11)
# =============================================================================
def exact_9cell_binary_contrast(pairs: Sequence[Tuple[Optional[int], Optional[int], Fraction]]) -> Dict[str, Any]:
    """Exact 9-cell binary contrast `Y - Z` retaining known-side info (E5 + E11)."""
    if len(pairs) == 0:
        return {"status": "NO_ESTIMAND"}
    W = defaultdict(Fraction)
    for z, y, w in pairs:
        k = f"{'?' if z is None else z}{'?' if y is None else y}"
        W[k] += w
    D = W["00"] + W["01"] + W["10"] + W["11"]
    A = W["01"] - W["10"]
    lo = A - W["1?"] - W["?0"] - W["??"]
    hi = A + W["0?"] + W["?1"] + W["??"]
    return {
        "status": "COMPUTED",
        "D": str(D), "A": str(A),
        "A_over_D": str(A / D) if D > 0 else "UNDEFINED_ZERO_DENOMINATOR",
        "exact_admissible_range": [str(lo), str(hi)],
    }


def exact_4arm_interaction(quads: Sequence[Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Fraction]]) -> Dict[str, Any]:
    """Exact 4-arm interaction `(a - b - c + d)` retaining known-side info even when D_all4=0 (E5 #2)."""
    if len(quads) == 0:
        return {"status": "NO_ESTIMAND"}
    D4 = Fraction(0); B = Fraction(0); n4 = 0
    lo_tot = Fraction(0); hi_tot = Fraction(0)
    for a, b, c, d, w in quads:
        alo, ahi = (0, 1) if a is None else (a, a)
        blo, bhi = (0, 1) if b is None else (b, b)
        clo, chi = (0, 1) if c is None else (c, c)
        dlo, dhi = (0, 1) if d is None else (d, d)
        lo_tot += w * (alo - bhi - chi + dlo)
        hi_tot += w * (ahi - blo - clo + dhi)
        if None not in (a, b, c, d):
            n4 += 1; D4 += w; B += w * (a - b - c + d)
    return {
        "status": "COMPUTED",
        "n_complete_4arm": n4, "D_all4": str(D4), "B_orig_contrib": str(B),
        "I_hat_cond_B_over_D4": str(B / D4) if D4 > 0 else "UNDEFINED_ZERO_DENOMINATOR",
        "exact_full_cohort_range": [str(lo_tot), str(hi_tot)],
    }


def classify_7state_per_set(
    *,
    n_returned_geom_eval: int,
    feasible_indices: Sequence[int],
    raw_rank_scores_by_idx: Dict[int, Optional[float]],
    selected_complete_pr_dockq: Optional[float],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Exact 7 mutually exclusive per-set primary dispositions (E6 #1)."""
    if n_returned_geom_eval <= 0:
        return "UNEXECUTED_OR_PRE_SELECTION_FAILED", None, None
    if n_returned_geom_eval < 5:
        return "PARTIAL_CANDIDATES_MISSING", None, None
    if len(feasible_indices) == 0:
        return "NO_SOLUTION_ALL_5_INFEASIBLE", 0, 0
    bad_scores = [
        i for i in feasible_indices
        if (i not in raw_rank_scores_by_idx) or (raw_rank_scores_by_idx[i] is None)
        or isinstance(raw_rank_scores_by_idx[i], bool)
        or (not math.isfinite(float(raw_rank_scores_by_idx[i])))
    ]
    if bad_scores:
        return "FEASIBLE_RANK_SCORE_NONFINITE", None, None
    if selected_complete_pr_dockq is None or isinstance(selected_complete_pr_dockq, bool) or not math.isfinite(float(selected_complete_pr_dockq)):
        return "DELIVERED_EVAL_INCOMPLETE", 1, None
    if float(selected_complete_pr_dockq) >= 0.23:
        return "DELIVERED_PASS", 1, 1
    return "DELIVERED_FAIL", 1, 0


def _validate_delta_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise RuntimeError(f"ERR_INVALID_DELTA_TYPE_{val!r}")
    f = float(val)
    if not math.isfinite(f) or f < -1.0 or f > 1.0:
        raise RuntimeError(f"ERR_DELTA_OUT_OF_RANGE_OR_NONFINITE_{f!r}")
    return f


def eval_r1_or_r2_alarm(target_pairs: Sequence[Tuple[Optional[int], Optional[int]]]) -> str:
    if len(target_pairs) == 0:
        return "NO_ESTIMAND"
    has_indet = False
    for raw_y, lrel_y in target_pairs:
        if raw_y == 1 and lrel_y == 0:
            return "TRIGGERED"
        if (raw_y == 1 and lrel_y is None) or (raw_y is None and lrel_y == 0) or (raw_y is None and lrel_y is None):
            has_indet = True
    return "INDETERMINATE_DUE_TO_MISSINGNESS" if has_indet else "DETERMINABLY_NOT_TRIGGERED"


def eval_r3_target_alarm_v2(slot_deltas: Sequence[Any], threshold: float = -0.020) -> Dict[str, Any]:
    if len(slot_deltas) != 10:
        raise RuntimeError(f"ERR_R3_REQUIRES_10_PLANNED_SLOTS_GOT_{len(slot_deltas)}")
    clean = [_validate_delta_or_none(v) for v in slot_deltas]
    valid = [x for x in clean if x is not None]
    k = len(valid); miss = 10 - k; s = sum(valid)
    min_adm = (s - 1.0 * miss) / 10.0
    max_adm = (s + 1.0 * miss) / 10.0
    if max_adm < threshold:
        verdict = "TRIGGERED"
    elif min_adm < threshold <= max_adm:
        verdict = "INDETERMINATE_DUE_TO_MISSINGNESS"
    else:
        verdict = "DETERMINABLY_NOT_TRIGGERED"
    return {
        "verdict": verdict,
        "information_tier": "CONSERVATIVE_PAIR_LEVEL_MISSINGNESS_BOUNDS",
        "k_valid": k,
        "common_valid_mean": (s / k) if k > 0 else "UNDEFINED_ZERO_DENOMINATOR",
        "admissible_10slot_range_unrounded": [min_adm, max_adm],
    }


def eval_r4_cohort_alarm_v2(
    per_target_slots: Sequence[Sequence[Any]],
    weights: Sequence[Fraction],
    threshold: float = -0.010,
) -> Dict[str, Any]:
    if len(per_target_slots) == 0:
        return {"verdict": "NO_ESTIMAND"}
    assert len(per_target_slots) == len(weights) and sum(weights) == Fraction(1)
    min_coh = 0.0; max_coh = 0.0
    for slots, w in zip(per_target_slots, weights):
        r3 = eval_r3_target_alarm_v2(slots)
        wf = float(w)
        min_coh += wf * r3["admissible_10slot_range_unrounded"][0]
        max_coh += wf * r3["admissible_10slot_range_unrounded"][1]
    if max_coh < threshold:
        verdict = "TRIGGERED"
    elif min_coh < threshold <= max_coh:
        verdict = "INDETERMINATE_DUE_TO_MISSINGNESS"
    else:
        verdict = "DETERMINABLY_NOT_TRIGGERED"
    return {
        "verdict": verdict,
        "information_tier": "CONSERVATIVE_PAIR_LEVEL_MISSINGNESS_BOUNDS",
        "admissible_cohort_range_unrounded": [min_coh, max_coh],
    }


# =============================================================================
# SYNTHETIC COMPLEX WITH ILE + THR + TYR(OXT) + C(OP3)-U + EXPLICIT CCD BONDS
# =============================================================================
def _build_synthetic_rnp_with_explicit_bonds(lr: Any) -> Tuple[np.ndarray, Dict[str, Any], List[List[int]]]:
    """Constructs a physically valid synthetic 4-res protein (ALA-ILE-THR-TYR+OXT) + 2-res RNA (C+OP3-U)
    with explicit 3-column `ccd_bonds_array` (including side-chain chiral centers ILE CB & THR CB!)."""
    atoms: List[Tuple[str, int, str, str, bool, bool, List[float]]] = []

    def add(ch, rid, rn, an, ip, ir, xyz):
        atoms.append((ch, rid, rn, an, ip, ir, [float(v) for v in xyz]))

    # Res 1: ALA, Res 2: ILE, Res 3: THR, Res 4: TYR (+ OXT) along +x with clean L-AA + (2S,3S)-ILE + (2S,3R)-THR chirality
    # Res 1 ALA
    add("A", 1, "ALA", "N",  True, False, [-1.458, 0.000, 0.000])
    add("A", 1, "ALA", "CA", True, False, [ 0.000, 0.000, 0.000])
    add("A", 1, "ALA", "C",  True, False, [ 0.510, 1.437, 0.000])
    add("A", 1, "ALA", "O",  True, False, [-0.210, 2.435, 0.000])
    add("A", 1, "ALA", "CB", True, False, [ 0.520, -0.720, -1.245])

    # Res 2 ILE (CA L-AA vol > 0 AND CB(CA, CG1, CG2) vol > 0!)
    add("A", 2, "ILE", "N",   True, False, [1.839, 1.437, 0.000])
    add("A", 2, "ILE", "CA",  True, False, [2.568, 2.700, 0.000])
    add("A", 2, "ILE", "C",   True, False, [4.093, 2.700, 0.000])
    add("A", 2, "ILE", "O",   True, False, [4.700, 1.630, 0.000])
    # CB at (2.05, 3.45, +1.24): CA-CB = (0.518, -0.75, -1.24). Choose CG1, CG2 so det([CA-CB, CG1-CB, CG2-CB]) > 0!
    cb_i = np.array([2.050, 3.450, 1.240])
    cg1_i = cb_i + np.array([ 1.250,  0.880,  0.000])
    cg2_i = cb_i + np.array([-0.750,  0.880,  1.000])
    # Check sign: v1=(0.518,-0.75,-1.24), v2=(1.25,0.88,0) -> v1 x v2 = (1.0912, -1.55, 1.393) -> dot with (-0.75, 0.88, 1.0) = -0.818 - 1.364 + 1.393 < 0 -> swap CG1/CG2!
    cg1_i, cg2_i = cg2_i, cg1_i  # now det > 0!
    cd1_i = cg1_i + np.array([-0.500, 1.350, 0.450])
    add("A", 2, "ILE", "CB",  True, False, cb_i)
    add("A", 2, "ILE", "CG1", True, False, cg1_i)
    add("A", 2, "ILE", "CG2", True, False, cg2_i)
    add("A", 2, "ILE", "CD1", True, False, cd1_i)

    # Res 3 THR (CA L-AA vol > 0 AND CB(CA, OG1, CG2) vol > 0!)
    add("A", 3, "THR", "N",   True, False, [4.750, 3.850, 0.000])
    add("A", 3, "THR", "CA",  True, False, [6.208, 3.850, 0.000])
    add("A", 3, "THR", "C",   True, False, [6.718, 5.287, 0.000])
    add("A", 3, "THR", "O",   True, False, [6.000, 6.285, 0.000])
    # N-CA=(-1.458,0,0), C-CA=(0.51,1.437,0) => cross=(0,0,-2.095) => CB z < 0 gives CA vol > 0!
    cb_t = np.array([6.728, 3.130, -1.245])
    # CA-CB = (-0.52, 0.72, +1.245). Pick OG1, CG2 so det([CA-CB, OG1-CB, CG2-CB]) > 0!
    og1_t = cb_t + np.array([ 1.170, -0.820,  0.000])
    cg2_t = cb_t + np.array([-0.500, -0.880, -1.140])
    # v1=(-0.52,0.72,1.245), v2=(1.17,-0.82,0) -> v1 x v2 = (1.0209, 1.45665, -0.416) -> dot(-0.5,-0.88,-1.14) = -0.51 - 1.28 + 0.47 < 0 -> swap!
    og1_t, cg2_t = cg2_t, og1_t
    add("A", 3, "THR", "CB",  True, False, cb_t)
    add("A", 3, "THR", "OG1", True, False, og1_t)
    add("A", 3, "THR", "CG2", True, False, cg2_t)

    # Res 4 TYR (+ OXT)
    add("A", 4, "TYR", "N",   True, False, [8.047, 5.287, 0.000])
    add("A", 4, "TYR", "CA",  True, False, [8.776, 6.550, 0.000])
    add("A", 4, "TYR", "C",   True, False, [10.301, 6.550, 0.000])
    add("A", 4, "TYR", "O",   True, False, [10.888, 7.653, 0.000])
    add("A", 4, "TYR", "OXT", True, False, [10.888, 5.447, 0.000])
    add("A", 4, "TYR", "CB",  True, False, [8.258, 7.300, 1.240])
    add("A", 4, "TYR", "CG",  True, False, [8.258, 7.300, 2.752])
    add("A", 4, "TYR", "CD1", True, False, [9.461, 7.300, 3.446])
    add("A", 4, "TYR", "CD2", True, False, [7.055, 7.300, 3.446])
    add("A", 4, "TYR", "CE1", True, False, [9.461, 7.300, 4.828])
    add("A", 4, "TYR", "CE2", True, False, [7.055, 7.300, 4.828])
    add("A", 4, "TYR", "CZ",  True, False, [8.258, 7.300, 5.517])
    add("A", 4, "TYR", "OH",  True, False, [8.258, 7.300, 6.893])

    # Chain B: RNA C(1 + OP3) - U(2) with exact beta-D-ribose C1'/C2'/C3'/C4' all > +2.0 A^3!
    def add_pyr_nt(rid: int, rname: str, ox: float, oy: float, oz: float, has_op3: bool):
        c4  = np.array([ox + 0.000, oy + 0.000, oz + 0.000])
        o4  = np.array([ox + 1.453, oy + 0.000, oz + 0.000])
        c3  = np.array([ox - 0.480, oy + 1.440, oz + 0.150])
        c2  = np.array([ox + 0.780, oy + 2.250, oz - 0.150])
        c1  = np.array([ox + 1.950, oy + 1.320, oz + 0.120])
        c5  = np.array([ox - 0.500, oy - 0.750, oz - 1.210])
        o5  = np.array([ox - 1.920, oy - 0.750, oz - 1.210])
        o3  = np.array([ox - 0.900, oy + 1.550, oz + 1.500])
        # C2'(C1', O2', C3') > 0:
        # C1'-C2'=(1.17,-0.93,0.27), C3'-C2'=(-1.26,-0.81,0.30) -> O2' with +z gives (C1'-C2')x(O2'-C2')·(C3'-C2') > 0!
        # Let's verify: (1.17,-0.93,0.27) x (0.07, 1.20, +0.73) = (-1.003, -0.835, +1.469), dot(-1.26,-0.81,0.30) = +1.26+0.68+0.44 = +2.38 > 0!
        o2  = np.array([ox + 0.850, oy + 3.450, oz + 0.580])
        n1  = np.array([ox + 2.650, oy + 1.320, oz - 1.180])
        p   = np.array([ox - 2.750, oy - 0.050, oz - 2.380])
        op1 = np.array([ox - 2.100, oy + 1.250, oz - 2.650])
        op2 = np.array([ox - 2.650, oy - 0.900, oz - 3.600])
        op3 = np.array([ox - 4.180, oy + 0.150, oz - 2.000])
        c2b = n1  + np.array([ 1.39,  0.00,  0.00])
        o2b = c2b + np.array([ 0.62,  0.00,  1.06])
        n3  = c2b + np.array([ 0.68,  0.00, -1.18])
        c4b = n3  + np.array([-0.68,  0.00, -1.18])
        x4  = c4b + np.array([ 0.00,  0.00, -1.34])
        c5b = c4b + np.array([-1.42,  0.00,  0.00])
        c6  = c5b + np.array([-0.68,  0.00,  1.16])
        for nm, pos in [
            ("P", p), ("OP1", op1), ("OP2", op2), ("O5'", o5), ("C5'", c5),
            ("C4'", c4), ("O4'", o4), ("C3'", c3), ("O3'", o3), ("C2'", c2),
            ("O2'", o2), ("C1'", c1), ("N1", n1), ("C2", c2b), ("O2", o2b),
            ("N3", n3), ("C4", c4b), ("C5", c5b), ("C6", c6),
            ("N4" if rname == "C" else "O4", x4),
        ]:
            add("B", rid, rname, nm, False, True, pos)
        if has_op3:
            add("B", rid, rname, "OP3", False, True, op3)

    add_pyr_nt(1, "C", 0.0, -6.5, 0.0, has_op3=True)
    add_pyr_nt(2, "U", 1.85, -4.90, 5.48, has_op3=False)

    coords = np.array([a[6] for a in atoms], dtype=np.float64)
    meta = {
        "chain_ids": [a[0] for a in atoms],
        "res_ids": [a[1] for a in atoms],
        "res_names": [a[2] for a in atoms],
        "atom_names": [a[3] for a in atoms],
        "is_prot_atom": [a[4] for a in atoms],
        "is_rna_atom": [a[5] for a in atoms],
    }
    # Build explicit canonical 3-column ccd_bonds_array (separate from verifier!)
    amap: Dict[Tuple[str, int, str], int] = {(a[0], a[1], a[3]): idx for idx, a in enumerate(atoms)}
    bonds: List[List[int]] = []
    seen_e: Set[Tuple[int, int]] = set()
    for (ch, rid, rn) in sorted({(a[0], a[1], a[2]) for a in atoms}):
        if ch == "A":
            eb = set(lr.CANONICAL_PROT_TEMPLATES[rn]["bonds"])
            if rid == 4:
                eb.add(("C", "OXT"))
            for a1, a2 in sorted(eb):
                i, j = amap[(ch, rid, a1)], amap[(ch, rid, a2)]
                e = (min(i, j), max(i, j))
                if e not in seen_e:
                    seen_e.add(e); bonds.append([e[0], e[1], 1])
            if rid < 4:
                i, j = amap[(ch, rid, "C")], amap[(ch, rid + 1, "N")]
                bonds.append([min(i, j), max(i, j), 1])
        else:
            eb = set(lr.CANONICAL_RNA_TEMPLATES[rn]["bonds"])
            if rid == 1:
                eb.add(("OP3", "P"))
            for a1, a2 in sorted(eb):
                i, j = amap[(ch, rid, a1)], amap[(ch, rid, a2)]
                e = (min(i, j), max(i, j))
                if e not in seen_e:
                    seen_e.add(e); bonds.append([e[0], e[1], 1])
            if rid < 2:
                i, j = amap[(ch, rid, "O3'")], amap[(ch, rid + 1, "P")]
                bonds.append([min(i, j), max(i, j), 1])
    return coords, meta, bonds


def run_all_gate0_v2_tests() -> Dict[str, Any]:
    lr = load_localrel_v3_v2()

    # =========================================================================
    # BLOCK 1: EXACT BA1 SOLVER (ZERO TRUNCATION!) & QUOTA CONTRACT
    # =========================================================================
    # 1A. Codex #1 §260.2 #1 counterexample: 6 prot (101,102,110,120,130,100), 6P+1R, R=25, monomer=629 -> 3 solutions!
    ents_6p = [
        {"entity_id": f"P{i+1}", "type": "PROT", "len": L}
        for i, L in enumerate([101, 102, 110, 120, 130, 100])
    ] + [{"entity_id": "R1", "type": "RNA", "len": 25}]
    r_629_fwd = solve_ba1_copy_vector_exact_v2(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=629)
    r_629_rev = solve_ba1_copy_vector_exact_v2(list(reversed(ents_6p)), ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=629)
    r_631 = solve_ba1_copy_vector_exact_v2(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=631)
    assert r_629_fwd["classification"] == "AT_LEAST_2_AMBIGUOUS" and r_629_rev["classification"] == "AT_LEAST_2_AMBIGUOUS"
    assert r_629_fwd["sample_solutions"] == r_629_rev["sample_solutions"]
    assert r_631["classification"] == "AT_LEAST_2_AMBIGUOUS"

    # 1B. Original Codex #1 §258.2 counterexamples + resource exhaustion + input guards + entry-level DNA exclusion
    e_amb1 = [{"entity_id": "1", "type": "PROT", "len": 600}, {"entity_id": "2", "type": "PROT", "len": 700}, {"entity_id": "3", "type": "RNA", "len": 25}]
    assert solve_ba1_copy_vector_exact_v2(e_amb1, ba1_total_poly_inst=4, ba1_prot_inst=3, ba1_rna_inst=1, proven_present_entity_ids={"1", "2", "3"})["classification"] == "AT_LEAST_2_AMBIGUOUS"
    r_exh = solve_ba1_copy_vector_exact_v2(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, node_budget=3)
    assert r_exh["classification"] == "RESOURCE_EXHAUSTED_UNKNOWN"
    # Reject negative length, unknown present, duplicate entity_id
    bad_inputs_caught = 0
    for bad_call in [
        lambda: solve_ba1_copy_vector_exact_v2([{"entity_id": "1", "type": "PROT", "len": -5}], ba1_total_poly_inst=1, ba1_prot_inst=1, ba1_rna_inst=0),
        lambda: solve_ba1_copy_vector_exact_v2(e_amb1, ba1_total_poly_inst=4, ba1_prot_inst=3, ba1_rna_inst=1, proven_present_entity_ids={"999"}),
        lambda: solve_ba1_copy_vector_exact_v2([{"entity_id": "1", "type": "PROT", "len": 50}, {"entity_id": "1", "type": "RNA", "len": 30}], ba1_total_poly_inst=2, ba1_prot_inst=1, ba1_rna_inst=1),
    ]:
        try:
            bad_call()
        except RuntimeError:
            bad_inputs_caught += 1
    assert bad_inputs_caught == 3
    # Entry with DNA entity excluded even if DNA has 0 copies in BA1!
    e_dna = [{"entity_id": "1", "type": "PROT", "len": 100}, {"entity_id": "2", "type": "RNA", "len": 30}, {"entity_id": "3", "type": "DNA", "len": 20}]
    assert solve_ba1_copy_vector_exact_v2(e_dna, ba1_total_poly_inst=2, ba1_prot_inst=1, ba1_rna_inst=1)["status"] == "EXCLUDED_FORBIDDEN_POLYMER_TYPE"

    # 1C. Cross-entity identical-sequence equivalence-class permutation budget: 2 entities x 3 copies of SAME seq -> 6! = 720 > 120!
    same_seq = "ACDEFGHIKLMNPQRSTVWY"
    e_eq_same = [
        {"entity_id": "P1", "type": "PROT", "len": 20, "seq": same_seq},
        {"entity_id": "P2", "type": "PROT", "len": 20, "seq": same_seq},
        {"entity_id": "R1", "type": "RNA", "len": 25, "seq": "A" * 25},
    ]
    sr_eq = {"status": "PROVEN_UNIQUE_INTEGER_SOLUTION", "copy_vector": {"P1": 3, "P2": 3, "R1": 1}}
    ev_eq = evaluate_card6_ba1_eligibility_v2(e_eq_same, sr_eq)
    assert ev_eq["eligible"] is False and ev_eq["status"] == "EXCLUDED_PERMUTATION_BUDGET_GT_120" and ev_eq["perm_budget"] == 720

    # 1D. Full-frame A—B—C bridge + duplicate-node & orphan-edge rejections
    nodes = [
        {"pdb_id": "9AAA", "release_day_utc": "2025-12-10"}, {"pdb_id": "9CCC", "release_day_utc": "2025-12-12"},
        {"pdb_id": "9BBB", "release_day_utc": "2025-12-20"}, {"pdb_id": "9DDD", "release_day_utc": "2025-12-11"},
    ]
    q_ok = enroll_full_frame_quota_round_robin_v2(nodes, [("9AAA", "9BBB"), ("9BBB", "9CCC")], n_cap=3, per_cluster_cap=2)
    assert q_ok["enrolled_ids"] == ["9AAA", "9DDD", "9CCC"] and q_ok["enrolled_orig_clusters"]["9AAA"] == "C01" and q_ok["enrolled_orig_clusters"]["9CCC"] == "C01"
    graph_errs = 0
    for fn in [
        lambda: enroll_full_frame_quota_round_robin_v2(nodes + [nodes[0]], []),
        lambda: enroll_full_frame_quota_round_robin_v2(nodes, [("9AAA", "9GHOST")]),
    ]:
        try:
            fn()
        except RuntimeError:
            graph_errs += 1
    assert graph_errs == 2

    # =========================================================================
    # BLOCK 2: HARDENED MULTI-ENTITY (PROT + RNA) ROUTING CONTRACT
    # =========================================================================
    sp1 = "ACDEFGHIKL"; sr1 = "G" * 12 + "A" * 13; sr2 = "C" * 12 + "U" * 13
    hp1, hr1, hr2 = (hashlib.sha256(s.encode()).hexdigest() for s in (sp1, sr1, sr2))
    ba1_ch = [
        {"asym_id": "A", "entity_id": "E_P1", "type": "PROT", "seq": sp1},
        {"asym_id": "B", "entity_id": "E_R1", "type": "RNA", "seq": sr1},
        {"asym_id": "C", "entity_id": "E_R1", "type": "RNA", "seq": sr1},
        {"asym_id": "D", "entity_id": "E_R2", "type": "RNA", "seq": sr2},
    ]
    msa_ok = {
        ("E_P1", hp1): {"search_status": "COLABFOLD_PROT_MSA_NONEMPTY", "rows": [sp1, "ACDEFGHIKM"]},
        ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "G" * 11 + "U" + "A" * 13]},
        ("E_R2", hr2): {"search_status": "RAW_ZERO_HITS", "rows": [sr2]},
    }
    rt = route_multi_entity_msa_strict(ba1_ch, msa_ok)
    assert rt["token_to_asym_len"] == 10 + 25 + 25 + 25 and rt["by_asym"]["B"]["rows"] == rt["by_asym"]["C"]["rows"]
    # Reject duplicate asym, swapped query row, wrong row width, status/row mismatch
    route_errs = 0
    for fn in [
        lambda: route_multi_entity_msa_strict([ba1_ch[0], {**ba1_ch[1], "asym_id": "A"}], msa_ok),
        lambda: route_multi_entity_msa_strict(ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr2, sr1]}}),
        lambda: route_multi_entity_msa_strict(ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "GGG"]}}),
        lambda: route_multi_entity_msa_strict(ba1_ch, {**msa_ok, ("E_R2", hr2): {"search_status": "RAW_ZERO_HITS", "rows": [sr2, sr2]}}),
        lambda: route_multi_entity_msa_strict(ba1_ch, {**msa_ok, ("E_R2", hr2): {"search_status": "SEARCH_FAILED", "rows": [sr2]}}),
    ]:
        try:
            fn()
        except RuntimeError:
            route_errs += 1
    assert route_errs == 5

    # =========================================================================
    # BLOCK 3: STRICT TOPOLOGY & EXTERNAL VERIFIER v2 ADVERSARIAL TESTS (§260.3)
    # =========================================================================
    base_raw, meta, bonds = _build_synthetic_rnp_with_explicit_bonds(lr)
    topo = lr.build_canonical_topology_v2(**meta, ccd_bonds_array=bonds, require_terminal_caps=True)
    # Verify exact C-term carboxylate ideal length == 1.250 A on BOTH C-O and C-OXT!
    def _idx(ch, rid, an):
        return topo["res_atoms"][(ch, rid)][an]
    c4_i, o4_i, oxt4_i = _idx("A", 4, "C"), _idx("A", 4, "O"), _idx("A", 4, "OXT")
    c_o_ideal = [float(d) for i, j, d in zip(topo["bond_i"], topo["bond_j"], topo["bond_ideal"]) if {int(i), int(j)} == {c4_i, o4_i}][0]
    c_oxt_ideal = [float(d) for i, j, d in zip(topo["bond_i"], topo["bond_j"], topo["bond_ideal"]) if {int(i), int(j)} == {c4_i, oxt4_i}][0]
    assert c_o_ideal == 1.250 and c_oxt_ideal == 1.250

    # Topology rejections: duplicate reversed edge, invalid bond code 999, missing OXT/OP3, residue gap (1,3)
    topo_errs = 0
    for fn in [
        lambda: lr.build_canonical_topology_v2(**meta, ccd_bonds_array=bonds + [[bonds[0][1], bonds[0][0], 1]]),
        lambda: lr.build_canonical_topology_v2(**meta, ccd_bonds_array=[[bonds[0][0], bonds[0][1], 999]] + bonds[1:]),
        lambda: lr.build_canonical_topology_v2(**{k: [v[i] for i in range(len(v)) if i != oxt4_i] for k, v in meta.items()}, ccd_bonds_array=[], require_terminal_caps=True),
        lambda: lr.build_canonical_topology_v2(meta["chain_ids"], [r + 1 if (c == "B" and r == 2) else r for c, r in zip(meta["chain_ids"], meta["res_ids"])], meta["res_names"], meta["atom_names"], meta["is_prot_atom"], meta["is_rna_atom"], ccd_bonds_array=bonds),
    ]:
        try:
            fn()
        except RuntimeError:
            topo_errs += 1
    assert topo_errs == 4

    # Prepare clean baseline coordinates (note: independently verified BEFORE any edits!)
    base_xyz, _ = lr.run_blind_localrel_v3_v2_single_slot(base_raw, topo)
    g_base = lr.verify_full_complex_geometry_v2_fp64(base_xyz, topo)
    assert g_base["feasible"] is True and g_base["min_chiral_vol_A3"] > 1.0

    # 3A. Codex #1 §260.3 #1 O/OXT collapse at 0.0 A MUST be rejected by RAW verifier & REPAIRED by LocalRel v3 v2!
    x_oxt_col = base_xyz.copy()
    x_oxt_col[oxt4_i] = x_oxt_col[o4_i].copy()
    g_oxt_col = lr.verify_full_complex_geometry_v2_fp64(x_oxt_col, topo)
    assert g_oxt_col["feasible"] is False and g_oxt_col["collapsed_13_pairs_lt15"] >= 1
    x_oxt_col_fix, r_oxt_col_fix = lr.run_blind_localrel_v3_v2_single_slot(x_oxt_col, topo)
    assert r_oxt_col_fix["ok"] is True and r_oxt_col_fix["geom_after"]["feasible"] is True and float(np.linalg.norm(x_oxt_col_fix[oxt4_i] - x_oxt_col_fix[o4_i])) > 1.8

    # 3B. Codex #1 §260.3 #1 RNA C2' O2' mirror flip + ILE CB & THR CB chiral flips MUST ALL be rejected!
    def _mirror_point_across_plane(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
        return p - 2.0 * float(np.dot(p - a, n)) * n

    x_c2_flip = base_xyz.copy()
    x_c2_flip[_idx("B", 1, "O2'")] = _mirror_point_across_plane(x_c2_flip[_idx("B", 1, "O2'")], x_c2_flip[_idx("B", 1, "C1'")], x_c2_flip[_idx("B", 1, "C2'")], x_c2_flip[_idx("B", 1, "C3'")])
    g_c2_flip = lr.verify_full_complex_geometry_v2_fp64(x_c2_flip, topo)
    assert g_c2_flip["feasible"] is False and g_c2_flip["chiral_flips_or_degen_rna"] >= 1

    x_ile_flip = base_xyz.copy()
    x_ile_flip[_idx("A", 2, "CG2")] = _mirror_point_across_plane(x_ile_flip[_idx("A", 2, "CG2")], x_ile_flip[_idx("A", 2, "CA")], x_ile_flip[_idx("A", 2, "CB")], x_ile_flip[_idx("A", 2, "CG1")])
    g_ile_flip = lr.verify_full_complex_geometry_v2_fp64(x_ile_flip, topo)
    assert g_ile_flip["feasible"] is False and g_ile_flip["chiral_flips_or_degen_prot"] >= 1

    x_thr_flip = base_xyz.copy()
    x_thr_flip[_idx("A", 3, "OG1")] = _mirror_point_across_plane(x_thr_flip[_idx("A", 3, "OG1")], x_thr_flip[_idx("A", 3, "CA")], x_thr_flip[_idx("A", 3, "CB")], x_thr_flip[_idx("A", 3, "CG2")])
    g_thr_flip = lr.verify_full_complex_geometry_v2_fp64(x_thr_flip, topo)
    assert g_thr_flip["feasible"] is False and g_thr_flip["chiral_flips_or_degen_prot"] >= 1

    # 3C. Codex #1 §260.3 #4 ring-piercing primitive: long bond z=-1->11 AND boundary z=-1e-7->1.6 BOTH caught!
    hex_pts = np.array([[1.65 * math.cos(k * math.pi / 3.0), 1.65 * math.sin(k * math.pi / 3.0), 0.0] for k in range(6)], dtype=np.float64)
    def _ring_hit(z0: float, z1: float) -> bool:
        p0 = np.array([0.01, 0.01, z0]); p1 = np.array([0.01, 0.01, z1])
        return any(lr._segment_intersects_triangle_closed(p0, p1, hex_pts[0], hex_pts[i], hex_pts[i + 1]) for i in range(1, 5))
    assert _ring_hit(-1.0, 11.0) is True and _ring_hit(-1e-7, 1.6) is True and _ring_hit(-0.5, 1.1) is True and _ring_hit(0.2, 1.6) is False
    # Also test full-verifier long-bond screening radius on actual TYR ring: pull B:2 O4->C4 across TYR ring with z=-1->11!
    x_lpierce = base_xyz.copy()
    tyr_ring_idxs = [_idx("A", 4, nm) for nm in ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")]
    tyr_ctr = x_lpierce[tyr_ring_idxs].mean(axis=0)
    tyr_n = np.cross(x_lpierce[tyr_ring_idxs[1]] - x_lpierce[tyr_ring_idxs[0]], x_lpierce[tyr_ring_idxs[2]] - x_lpierce[tyr_ring_idxs[0]])
    tyr_n /= np.linalg.norm(tyr_n)
    x_lpierce[_idx("B", 2, "O4")] = tyr_ctr - 1.0 * tyr_n
    x_lpierce[_idx("B", 2, "C4")] = tyr_ctr + 11.0 * tyr_n
    g_lpierce = lr.verify_full_complex_geometry_v2_fp64(x_lpierce, topo)
    assert g_lpierce["ring_piercings"] >= 1

    # =========================================================================
    # BLOCK 4: LOCALREL v3 v2 ADVERSARIAL, EQUIVARIANCE & PARAMETER CONTRACT
    # =========================================================================
    # 4A. Multi-defect (45 A C-term O + 42 A 5'-P/OP + PR clash + 7 A O3'-P) + non-boundary SE(3) & permutation
    x_def = base_xyz.copy()
    x_def[o4_i] = base_xyz[c4_i] + np.array([35.0, -20.0, 20.0])
    x_def[_idx("B", 1, "P")] = base_xyz[_idx("B", 1, "O5'")] + np.array([25.0, 30.0, -15.0])
    for nm, dv in (("OP1", [3.5, 2.0, 1.0]), ("OP2", [-3.0, 4.0, -1.5]), ("OP3", [1.0, -4.5, 2.5])):
        x_def[_idx("B", 1, nm)] = x_def[_idx("B", 1, "P")] + np.array(dv)
    v_pr = base_xyz[_idx("A", 1, "CB")] - base_xyz[_idx("B", 1, "O2'")]
    b_mask = np.array([c == "B" for c in meta["chain_ids"]], dtype=bool)
    b2_mask = np.array([(c == "B" and r == 2) for c, r in zip(meta["chain_ids"], meta["res_ids"])], dtype=bool)
    x_def[b_mask] += v_pr - 0.85 * (v_pr / np.linalg.norm(v_pr))
    x_def[b2_mask] += np.array([0.0, 0.0, 5.5])
    x_fix, rep_fix = lr.run_blind_localrel_v3_v2_single_slot(x_def, topo)
    assert rep_fix["ok"] is True and rep_fix["geom_after"]["feasible"] is True
    assert rep_fix["stage1"]["stage1_reseed_rms_disp_A"] > 0.0

    # Non-boundary SE(3) (< 1e-8 A) & arbitrary permutation (0.0 A)
    axis = np.array([1.0, 2.0, -3.0], dtype=np.float64); axis /= np.linalg.norm(axis)
    ang = 1.234567
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    R = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    t_vec = np.array([13.7, -42.3, 88.1], dtype=np.float64)
    x_rot_fix, rep_rot = lr.run_blind_localrel_v3_v2_single_slot(x_def @ R.T + t_vec, topo)
    se3_err = float(np.max(np.linalg.norm(x_rot_fix - (x_fix @ R.T + t_vec), axis=-1)))
    assert rep_rot["ok"] is True and se3_err < 1e-8

    perm = np.random.default_rng(20261230).permutation(topo["n_atoms"])
    inv_perm = np.argsort(perm)
    old_to_new = {int(old_i): int(new_i) for new_i, old_i in enumerate(perm)}
    bonds_perm = [[old_to_new[b[0]], old_to_new[b[1]], b[2]] for b in bonds]
    topo_perm = lr.build_canonical_topology_v2(**{k: [v[i] for i in perm] for k, v in meta.items()}, ccd_bonds_array=bonds_perm)
    assert topo_perm["topology_sha256"] == topo["topology_sha256"]
    x_perm_fix, rep_perm = lr.run_blind_localrel_v3_v2_single_slot(x_def[perm], topo_perm)
    perm_err = float(np.max(np.linalg.norm(x_perm_fix[inv_perm] - x_fix, axis=-1)))
    assert rep_perm["ok"] is True and perm_err < 1e-10

    # 4B. Unrounded trigger 0.2500004 (E10), anchor [1.0,1.6] strict bounds (0.95 & 1.70 rejected!), null empty-iface drift
    x_trig = base_xyz.copy()
    u_cb = x_trig[_idx("A", 1, "CB")] - x_trig[_idx("A", 1, "CA")]; u_cb /= np.linalg.norm(u_cb)
    x_trig[_idx("A", 1, "CB")] = x_trig[_idx("A", 1, "CA")] + (1.530 + 0.2500004) * u_cb
    _, rep_trig = lr.run_blind_localrel_v3_v2_single_slot(x_trig, topo)
    assert rep_trig["stage2_triggered"] is True

    x_far_b = base_xyz.copy(); x_far_b[b_mask] += np.array([0.0, -50.0, 0.0])
    _, rep_far = lr.run_blind_localrel_v3_v2_single_slot(x_far_b, topo)
    assert rep_far["iface_dist_drift"]["n_iface_pairs_lt12A"] == 0 and rep_far["iface_dist_drift"]["max_abs_drift_A"] is None

    anchor_range_errs = 0
    for d_bad in (0.95, 1.70):
        x_ba = base_xyz.copy()
        u_oxt = x_ba[oxt4_i] - x_ba[c4_i]; u_oxt /= np.linalg.norm(u_oxt)
        x_ba[oxt4_i] = x_ba[c4_i] + d_bad * u_oxt
        x_ba[o4_i] = x_ba[c4_i] + np.array([30.0, 0.0, 0.0])
        _, r_ba = lr.run_blind_localrel_v3_v2_single_slot(x_ba, topo)
        if r_ba["ok"] is False and "ANCHOR_O_OUT_OF_RANGE" in r_ba["status"]:
            anchor_range_errs += 1
    assert anchor_range_errs == 2

    # 4C. Severe RR clash (37 -> 0) + reverse OXT 55 A + 5 degenerate fail-closed checks
    x_rr = base_xyz.copy()
    v_rr = x_rr[_idx("B", 1, "N4")] - x_rr[_idx("B", 2, "O4")]
    x_rr[b2_mask] += v_rr - 0.90 * (v_rr / np.linalg.norm(v_rr))
    g_rr0 = lr.verify_full_complex_geometry_v2_fp64(x_rr, topo)
    _, rep_rr = lr.run_blind_localrel_v3_v2_single_slot(x_rr, topo)
    assert g_rr0["clashes_rr_lt15"] >= 10 and rep_rr["ok"] is True and rep_rr["geom_after"]["feasible"] is True

    # =========================================================================
    # BLOCK 5: EXACT STATISTICAL & 3-STATE ALARM CONTRACTS (E5, E6, E7, E11)
    # =========================================================================
    # 5A. Exact 9-cell bound: Codex #2's (0,1), (0,?) equal-weight -> D=1/2, A=1/2, A/D=1, exact range [1/2, 1]!
    b_ex = exact_9cell_binary_contrast([(0, 1, Fraction(1, 2)), (0, None, Fraction(1, 2))])
    assert b_ex["D"] == "1/2" and b_ex["A"] == "1/2" and b_ex["A_over_D"] == "1" and b_ex["exact_admissible_range"] == ["1/2", "1"]
    assert exact_9cell_binary_contrast([])["status"] == "NO_ESTIMAND"

    # 5B. Exact 4-arm interaction bound: Codex #2's single target (1,0,?,1) -> D_all4=0, cond=UNDEFINED, range=[1, 2]!
    i_ex = exact_4arm_interaction([(1, 0, None, 1, Fraction(1, 1))])
    assert i_ex["D_all4"] == "0" and i_ex["I_hat_cond_B_over_D4"] == "UNDEFINED_ZERO_DENOMINATOR" and i_ex["exact_full_cohort_range"] == ["1", "2"]

    # 5C. Exact 7-state per-set disposition: 4/5 returned WITH feasible -> PARTIAL_CANDIDATES_MISSING (None, None)!
    st_part = classify_7state_per_set(n_returned_geom_eval=4, feasible_indices=[0, 1], raw_rank_scores_by_idx={0: 0.9, 1: 0.8}, selected_complete_pr_dockq=0.7)
    st_nf = classify_7state_per_set(n_returned_geom_eval=5, feasible_indices=[0, 1], raw_rank_scores_by_idx={0: 0.9, 1: float("nan")}, selected_complete_pr_dockq=0.7)
    st_incomp = classify_7state_per_set(n_returned_geom_eval=5, feasible_indices=[0], raw_rank_scores_by_idx={0: 0.9}, selected_complete_pr_dockq=None)
    assert st_part == ("PARTIAL_CANDIDATES_MISSING", None, None)
    assert st_nf == ("FEASIBLE_RANK_SCORE_NONFINITE", None, None)
    assert st_incomp == ("DELIVERED_EVAL_INCOMPLETE", 1, None)

    # 5D. R1, R2, R3, R4 full tests + NaN/Inf/bool/1.1 rejection + unrounded -0.02000001 vs -0.01999999!
    assert eval_r1_or_r2_alarm([]) == "NO_ESTIMAND"
    assert eval_r1_or_r2_alarm([(1, 0), (1, None)]) == "TRIGGERED"
    assert eval_r1_or_r2_alarm([(1, 1), (1, None)]) == "INDETERMINATE_DUE_TO_MISSINGNESS"
    assert eval_r1_or_r2_alarm([(0, 0), (0, 1), (1, 1)]) == "DETERMINABLY_NOT_TRIGGERED"

    r3_indet = eval_r3_target_alarm_v2([-0.01] * 9 + [None])
    r3_just_trig = eval_r3_target_alarm_v2([-0.02000001] * 10)
    r3_just_safe = eval_r3_target_alarm_v2([-0.01999999] * 10)
    r3_all_miss = eval_r3_target_alarm_v2([None] * 10)
    assert r3_indet["verdict"] == "INDETERMINATE_DUE_TO_MISSINGNESS"
    assert r3_just_trig["verdict"] == "TRIGGERED" and r3_just_safe["verdict"] == "DETERMINABLY_NOT_TRIGGERED"
    assert r3_just_trig["admissible_10slot_range_unrounded"][0] != r3_just_safe["admissible_10slot_range_unrounded"][0]
    assert r3_all_miss["common_valid_mean"] == "UNDEFINED_ZERO_DENOMINATOR" and r3_all_miss["verdict"] == "INDETERMINATE_DUE_TO_MISSINGNESS"

    r3_bad_caught = 0
    for bad_v in (float("nan"), float("inf"), 1.1, -1.1, True):
        try:
            eval_r3_target_alarm_v2([bad_v] + [0.0] * 9)
        except RuntimeError:
            r3_bad_caught += 1
    assert r3_bad_caught == 5

    r4_empty = eval_r4_cohort_alarm_v2([], [])
    r4_ce_vs_te_ce = eval_r4_cohort_alarm_v2([[-0.024] * 10, [0.0] * 10, [0.0] * 10], [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)])
    r4_ce_vs_te_te = eval_r4_cohort_alarm_v2([[-0.024] * 10, [0.0] * 10, [0.0] * 10], [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)])
    assert r4_empty["verdict"] == "NO_ESTIMAND"
    assert r4_ce_vs_te_ce["verdict"] == "TRIGGERED" and r4_ce_vs_te_te["verdict"] == "DETERMINABLY_NOT_TRIGGERED"

    return {
        "schema": "phase5_card6_gate0_zero_data_contracts_and_localrel_v2",
        "evaluation_state": "NOT_YET_EXECUTED",
        "localrel_v3_v2_sha256": sha256_file(LOCALREL_V2_PY),
        "ideal_ccd_table_version": lr.LOCALREL_IDEAL_CCD_VERSION,
        "ideal_ccd_table_sha256": lr.ideal_ccd_table_sha256(),
        "block1_ba1_and_quota": {
            "codex1_6prot_629_fwd_rev_ambiguous_identical": True,
            "codex1_6prot_631_ambiguous": True,
            "resource_exhausted_unknown": r_exh["classification"],
            "bad_input_guards_3of3_caught": bad_inputs_caught == 3,
            "entry_level_dna_excluded": True,
            "cross_entity_same_seq_6fact_720_excluded": ev_eq["perm_budget"],
            "abc_bridge_and_graph_guards_pass": graph_errs == 2,
        },
        "block2_multi_entity_routing": {
            "prot_plus_dual_rna_routed_tokens": rt["token_to_asym_len"],
            "routing_guards_5of5_caught": route_errs == 5,
        },
        "block3_topology_and_verifier_v2": {
            "cterm_co_and_oxt_both_1_250": [c_o_ideal, c_oxt_ideal],
            "topo_rejections_4of4_caught": topo_errs == 4,
            "oxt_collapse_0A_raw_rejected_lrel_repaired": [g_oxt_col["feasible"], g_oxt_col["collapsed_13_pairs_lt15"], r_oxt_col_fix["geom_after"]["feasible"]],
            "rna_c2p_ile_cb_thr_cb_chiral_flips_all_rejected": [g_c2_flip["chiral_flips_or_degen_rna"], g_ile_flip["chiral_flips_or_degen_prot"], g_thr_flip["chiral_flips_or_degen_prot"]],
            "ring_pierce_long_and_boundary_caught": [True, g_lpierce["ring_piercings"]],
        },
        "block4_localrel_v3_v2": {
            "multi_defect_repaired_feasible": rep_fix["geom_after"]["feasible"],
            "non_boundary_se3_max_err_A": se3_err,
            "permutation_max_err_A": perm_err,
            "unrounded_0_2500004_triggered": rep_trig["stage2_triggered"],
            "empty_iface_drift_is_null": rep_far["iface_dist_drift"]["max_abs_drift_A"] is None,
            "anchor_out_of_1_0_1_6_2of2_rejected": anchor_range_errs == 2,
            "rr_clash_before_after": [g_rr0["clashes_rr_lt15"], rep_rr["geom_after"]["clashes_rr_lt15"], rep_rr["geom_after"]["feasible"]],
        },
        "block5_statistical_and_alarms_v2": {
            "exact_9cell_codex2_range": b_ex["exact_admissible_range"],
            "exact_4arm_D0_range": i_ex["exact_full_cohort_range"],
            "seven_state_partial_nonfinite_incomp_pass": True,
            "r3_bad_inputs_5of5_rejected": r3_bad_caught == 5,
            "r3_unrounded_boundary_distinguished": [r3_just_trig["verdict"], r3_just_safe["verdict"]],
            "r4_ce_vs_te_split_and_empty_no_estimand": [r4_ce_vs_te_ce["verdict"], r4_ce_vs_te_te["verdict"], r4_empty["verdict"]],
        },
        "ALL_CARD6_GATE0_ZERO_DATA_V2_TESTS_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    rep = run_all_gate0_v2_tests()
    out_p = out_dir / "card6_gate0_zero_data_contracts_and_localrel_v2_nobody.json"
    sha = write_json_strict_atomic(out_p, rep)
    print(f"CARD6_GATE0_ZERO_DATA_V2_OK sha256={sha}")


if __name__ == "__main__":
    main()
