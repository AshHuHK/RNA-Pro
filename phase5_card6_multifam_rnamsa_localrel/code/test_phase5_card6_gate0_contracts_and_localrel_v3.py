#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 0 v3 — Zero-Real-Data Engineering, Topology, LocalRel v3 v3 & Exact Statistics Suite
(Closing 100% of Codex #1 §262 findings + Errata v1.4; v1 & v2 untouched; ZERO real Card #6 contact!).

5 Strictly Separated Verification Blocks:
  Block 1 (Sampling & Eligibility — E8 + E12):
    - Single strict immutable entity table (`entity_table_sha256`, rejects `"PROT "` whitespace enum so
      `2025` can NEVER be miscounted as `125`!); full-vector length sum & aggregate count verification;
    - Complete branch-and-bound BA1 solver (`629/631` fwd/rev invariant, `node_budget` exhaustion,
      entry-level forbidden polymer exclusion);
    - Missing canonical seq/digest fails closed (`ELIGIBILITY_UNKNOWN_MISSING_CANONICAL_SEQ_FOR_EQUIV_CLASS`),
      identical-seq cross-entity `240 > 120` rejected, distinct `120 <= 120` eligible;
    - Full-frame `A—B—C` bridge + duplicate-node & orphan-edge rejections.
  Block 2 (Independent Manifest Multi-Entity Routing — E12 #4):
    - Exact 1-to-1 validation against independent `expected_ba1_manifest`, reverse token map, type-specific
      MSA status whitelists, canonical query alphabet + full SHA, homolog alphabet + aligned width;
    - 9 negative controls (duplicate `asym`, same `entity_id` with 2 different queries, RNA with
      `COLABFOLD_PROT_MSA_NONEMPTY`, PROT with `NHMMER_HITS_NONEMPTY`, swapped query, bad alphabet,
      wrong aligned width, status/row mismatch, `SEARCH_FAILED`).
  Block 3 (Strict Topology, Independently Feasible `base_raw`, & Verifier v3 — E9 + E13):
    - `base_raw` independently verified `feasible == True, collapsed_13 == 0, clashes_all_lt20 == 0`
      BEFORE ANY `LocalRel` call!
    - `expected_chain_specs` & `expected_chain_sequences` match/mismatch, strict non-whitespace tokens,
      duplicate edge, bad bond code, missing OXT/OP3, residue gap (1,3), symmetric C-term carboxylate `1.250 A`;
    - `O/OXT` 0.0 A collapse (`RAW` rejected, `LREL` repaired), `RNA C2' / ILE CB / THR CB` chiral flips,
      `z=-1->11` & `z=-1e-7->1.6` ring piercings, `ok=True` vs `geom_after.feasible=False` distinction.
  Block 4 (`LocalRel v3 v3` Verlet-Skin Coverage, Universal 1-3 Wall & Equivariance — E13):
    - Reproduces Codex #1's exact `4.21 A` shifted-B counterexample step-by-step across all `320` steps:
      verifies `0` missed pairs `<= 2.35 A` across all `320` steps AND `0.0 A` exact diff vs `refresh_every=1`!
    - Initially `> 3.6 A` 1-3 pair universal hard-wall protection;
    - Multi-defect repair, non-boundary `SE(3)` `< 1e-8 A`, arbitrary permutation `0.0 A`, `0.2500004`
      unrounded trigger, `[1.0, 1.6]` strict anchor bounds (`0.95`, `1.70`), `null` empty-interface drift,
      severe RR clash `>= 10 -> 0`.
  Block 5 (Exact Statistics, Full Upfront Validation & Exact Rational Alarm Stability — E5–E7, E11, E14):
    - Exact 9-cell & 4-arm weighted contracts + 7-state dispositions + dual-set Kleene-3 + slot ranking;
    - Full upfront validation BEFORE early return: `R1/R2` rejects `[(1, NaN)]`, `[(1, Inf)]`, `[(1, 1.1)]`,
      `[(1, False)]`, `[(1, 0), (1, NaN)]`; 9-cell/4-arm reject `bool` & negative/non-unit weights;
      7-state rejects `n=6`, `feasible=[5]`, duplicate feasible, out-of-range/NaN/bool `PR-DockQ`;
      `R4` rejects `[Fraction(2), Fraction(-1)]`;
    - Codex #1 exact order/weight FP64 counterexamples: R3 `(-1, 1, -0.1, -0.1, 0..)` vs `(-1, -0.1, 1, -0.1, 0..)`
      both `-0.02` (`DETERMINABLY_NOT_TRIGGERED`), R4 3-target equal `(0.5, -0.5, -0.03)` -> `-0.01`
      (`DETERMINABLY_NOT_TRIGGERED`), plus `-0.02000001` (`TRIGGERED`) vs `-0.01999999` (`NOT_TRIGGERED`),
      `k=0` zero-denominator, and `N=0` `NO_ESTIMAND`.

Strictly offline, nobody (65534:65534), Python `-I -B`, `CUDA_VISIBLE_DEVICES=""`, single-threaded CPU.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE0_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE0_V3")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
from scipy.spatial import cKDTree

CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
LOCALREL_V3_V3_PATH = CARD6_DIR / "localrel_v3_card6_v3.py"
RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
CANONICAL_AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_SET = frozenset("ACGU")
ALLOWED_PROT_MSA_ALPH = frozenset("ACDEFGHIKLMNPQRSTVWYBXZOU-")
ALLOWED_RNA_MSA_ALPH = frozenset("ACGUTN-")
ALLOWED_PROT_INS_ALPH = frozenset("acdefghiklmnpqrstvwybxzou")
ALLOWED_RNA_INS_ALPH = frozenset("acgutn")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _strict_int(val: Any, label: str, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise RuntimeError(f"ERR_NON_INT_{label}_{type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise RuntimeError(f"ERR_INT_LT_MIN_{label}_{iv}_LT_{min_val}")
    if max_val is not None and iv > max_val:
        raise RuntimeError(f"ERR_INT_GT_MAX_{label}_{iv}_GT_{max_val}")
    return iv


def load_localrel_v3_v3() -> Any:
    spec = importlib.util.spec_from_file_location("localrel_v3_card6_v3", str(LOCALREL_V3_V3_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_IMPORT_LOCALREL_V3_V3")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# BLOCK 1: UNIFIED STRICT ENTITY TABLE, EXACT BA1 SOLVER & FULL-FRAME QUOTA (E8 + E12)
# =============================================================================
ALLOWED_SUPPORTED_ENTITY_TYPES = frozenset({"PROT", "RNA"})
KNOWN_FORBIDDEN_ENTITY_TYPES = frozenset({"DNA", "HYBRID", "OTHER"})


def _validate_and_freeze_entity_table(entities: Sequence[Dict[str, Any]]) -> Tuple[Optional[str], Tuple[Dict[str, Any], ...], str]:
    """Single canonical entry validator (E12 #2): rejects whitespace-padded or unknown type enums
    (zero silent `.strip()` coercion!), duplicate IDs, non-positive lengths, or bad sequences/digests.
    Returns `(forbidden_status_or_none, frozen_sorted_entities, entity_table_sha256)`."""
    eids: Set[str] = set()
    clean: List[Dict[str, Any]] = []
    has_forbidden = False
    for raw_e in entities:
        if not isinstance(raw_e, dict):
            raise RuntimeError("ERR_ENTITY_RECORD_NOT_DICT")
        eid = raw_e.get("entity_id")
        if type(eid) is not str or len(eid) == 0 or eid != eid.strip() or any(ch.isspace() for ch in eid):
            raise RuntimeError(f"ERR_INVALID_ENTITY_ID_{eid!r}")
        if eid in eids:
            raise RuntimeError(f"ERR_DUPLICATE_ENTITY_ID_{eid!r}")
        eids.add(eid)
        et = raw_e.get("type")
        if type(et) is not str:
            raise RuntimeError(f"ERR_ENTITY_TYPE_NOT_STR_{eid}_{et!r}")
        if et in KNOWN_FORBIDDEN_ENTITY_TYPES:
            has_forbidden = True
            el = _strict_int(raw_e.get("len"), f"len_{eid}", min_val=1)
            clean.append({"entity_id": eid, "type": et, "len": el, "seq": None, "canonical_seq_sha256": None})
            continue
        if et not in ALLOWED_SUPPORTED_ENTITY_TYPES:
            raise RuntimeError(f"ERR_INVALID_ENTITY_TYPE_ENUM_{eid}_{et!r}")
        el = _strict_int(raw_e.get("len"), f"len_{eid}", min_val=1)

        raw_seq = raw_e.get("seq")
        raw_sha = raw_e.get("canonical_seq_sha256")
        clean_seq: Optional[str] = None
        clean_sha: Optional[str] = None
        if raw_seq is not None:
            if type(raw_seq) is not str or raw_seq != raw_seq.strip() or raw_seq != raw_seq.upper():
                raise RuntimeError(f"ERR_INVALID_CANONICAL_SEQ_FORMAT_{eid}")
            if len(raw_seq) != el:
                raise RuntimeError(f"ERR_ENTITY_SEQ_LEN_MISMATCH_{eid}_{len(raw_seq)}_VS_{el}")
            alph = CANONICAL_AA_SET if et == "PROT" else CANONICAL_RNA_SET
            if not set(raw_seq).issubset(alph):
                raise RuntimeError(f"ERR_ENTITY_NONCANONICAL_SEQ_CHAR_{eid}")
            clean_seq = raw_seq
            clean_sha = hashlib.sha256(clean_seq.encode("utf-8")).hexdigest()
        if raw_sha is not None:
            if type(raw_sha) is not str or not RE_SHA256_HEX.fullmatch(raw_sha):
                raise RuntimeError(f"ERR_INVALID_CANONICAL_SEQ_SHA_{eid}_{raw_sha!r}")
            if clean_sha is not None and clean_sha != raw_sha:
                raise RuntimeError(f"ERR_SEQ_VS_SHA_MISMATCH_{eid}")
            clean_sha = raw_sha
        clean.append({"entity_id": eid, "type": et, "len": el, "seq": clean_seq, "canonical_seq_sha256": clean_sha})

    clean.sort(key=lambda x: x["entity_id"])
    digest_payload = json.dumps(
        [[e["entity_id"], e["type"], e["len"], e["canonical_seq_sha256"]] for e in clean],
        separators=(",", ":"),
    ).encode("utf-8")
    table_sha = hashlib.sha256(digest_payload).hexdigest()
    return ("EXCLUDED_FORBIDDEN_POLYMER_TYPE" if has_forbidden else None), tuple(clean), table_sha


def solve_ba1_copy_vector_exact_v3(
    entities: Sequence[Dict[str, Any]],
    *,
    ba1_total_poly_inst: int,
    ba1_prot_inst: int,
    ba1_rna_inst: int,
    proven_present_entity_ids: Optional[Set[str]] = None,
    ba1_exact_monomer_count: Optional[int] = None,
    node_budget: int = 500_000,
) -> Dict[str, Any]:
    """Complete branch-and-bound solver bound to a single immutable validated entity table (E8 + E12)."""
    t_tot = _strict_int(ba1_total_poly_inst, "ba1_total_poly_inst", min_val=0)
    t_p = _strict_int(ba1_prot_inst, "ba1_prot_inst", min_val=0)
    t_r = _strict_int(ba1_rna_inst, "ba1_rna_inst", min_val=0)
    m_exact = _strict_int(ba1_exact_monomer_count, "ba1_exact_monomer_count", min_val=1) if ba1_exact_monomer_count is not None else None
    forb_status, clean_ents, table_sha = _validate_and_freeze_entity_table(entities)

    eids = {e["entity_id"] for e in clean_ents}
    if proven_present_entity_ids is not None and not isinstance(proven_present_entity_ids, (set, frozenset, list, tuple)):
        raise RuntimeError(f"ERR_PRESENT_INVALID_CONTAINER_{type(proven_present_entity_ids).__name__}")
    present = set(proven_present_entity_ids or set())
    for p_id in present:
        if type(p_id) is not str or p_id not in eids:
            raise RuntimeError(f"ERR_PRESENT_NOT_SUBSET_OF_ENTITIES_{p_id!r}")

    base_meta = {
        "validated_entities": [dict(e) for e in clean_ents],
        "entity_table_sha256": table_sha,
        "ba1_total_poly_inst": t_tot,
        "ba1_prot_inst": t_p,
        "ba1_rna_inst": t_r,
    }
    if forb_status is not None:
        return {**base_meta, "status": forb_status, "classification": "EXCLUDED", "sample_solutions": []}
    if t_p + t_r != t_tot:
        return {**base_meta, "status": "CONTRADICTION_TYPE_SUM_MISMATCH", "classification": "EXACT_0", "sample_solutions": []}

    prot_ents = [e for e in clean_ents if e["type"] == "PROT"]
    rna_ents = [e for e in clean_ents if e["type"] == "RNA"]
    ordered = prot_ents + rna_ents
    n_p = len(prot_ents)
    n_all = len(ordered)
    mins = [1 if e["entity_id"] in present else 0 for e in ordered]
    lens = [e["len"] for e in ordered]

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
        if m_exact is not None and (cur_len + pb[0] + rb[0] > m_exact or cur_len + pb[1] + rb[1] < m_exact):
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
        return {**base_meta, "status": "ELIGIBILITY_UNKNOWN_UNPROVEN_BA1_PER_ENTITY_COPIES", "classification": "AT_LEAST_2_AMBIGUOUS", "sample_solutions": found, "nodes_visited": nodes_visited}
    if exhausted:
        return {**base_meta, "status": "ELIGIBILITY_UNKNOWN_SOLVER_RESOURCE_EXHAUSTED", "classification": "RESOURCE_EXHAUSTED_UNKNOWN", "sample_solutions": found, "nodes_visited": nodes_visited}
    if len(found) == 0:
        return {**base_meta, "status": "CONTRADICTION_ZERO_INTEGER_SOLUTIONS", "classification": "EXACT_0", "sample_solutions": [], "nodes_visited": nodes_visited}
    return {**base_meta, "status": "PROVEN_UNIQUE_INTEGER_SOLUTION", "classification": "EXACT_1", "copy_vector": found[0], "sample_solutions": found, "nodes_visited": nodes_visited}


def evaluate_card6_ba1_eligibility_v3(solver_res: Dict[str, Any]) -> Dict[str, Any]:
    """Consumes ONLY the solver's immutable validated entity table + full copy vector (zero dropped
    entities, exact key-set & aggregate-count checks, fail-closed on missing canonical seq/SHA; E12!)."""
    if solver_res["status"] != "PROVEN_UNIQUE_INTEGER_SOLUTION":
        return {"eligible": False, "status": solver_res["status"]}
    forb_st, clean_ents, recomputed_sha = _validate_and_freeze_entity_table(solver_res["validated_entities"])
    if forb_st is not None:
        return {"eligible": False, "status": forb_st}
    if recomputed_sha != solver_res["entity_table_sha256"]:
        raise RuntimeError("ERR_ELIGIBILITY_ENTITY_TABLE_SHA_MISMATCH")

    cvec = solver_res["copy_vector"]
    ent_by_id = {e["entity_id"]: e for e in clean_ents}
    if set(cvec.keys()) != set(ent_by_id.keys()):
        raise RuntimeError("ERR_ELIGIBILITY_COPY_VECTOR_KEYSET_MISMATCH")
    for eid, cnt in cvec.items():
        _strict_int(cnt, f"copy_{eid}", min_val=0)

    # Full-vector aggregate checks (never computed from a filtered sublist!)
    total_chains = sum(int(cvec[e["entity_id"]]) for e in clean_ents)
    prot_chains = sum(int(cvec[e["entity_id"]]) for e in clean_ents if e["type"] == "PROT")
    rna_chains = sum(int(cvec[e["entity_id"]]) for e in clean_ents if e["type"] == "RNA")
    if (total_chains != solver_res["ba1_total_poly_inst"]
            or prot_chains != solver_res["ba1_prot_inst"]
            or rna_chains != solver_res["ba1_rna_inst"]
            or prot_chains + rna_chains != total_chains):
        raise RuntimeError("ERR_ELIGIBILITY_AGGREGATE_COUNT_MISMATCH")

    pos_ents = [e for e in clean_ents if cvec[e["entity_id"]] > 0]
    pos_prot = [e for e in pos_ents if e["type"] == "PROT"]
    pos_rna = [e for e in pos_ents if e["type"] == "RNA"]
    assert len(pos_prot) + len(pos_rna) == len(pos_ents)

    total_ba1_len = sum(int(cvec[e["entity_id"]]) * int(e["len"]) for e in clean_ents)

    if not (1 <= len(pos_prot) <= 4) or not (1 <= len(pos_rna) <= 2):
        return {"eligible": False, "status": "EXCLUDED_ENTITY_COUNT_CAP", "total_ba1_len": total_ba1_len}
    if not (2 <= total_chains <= 8):
        return {"eligible": False, "status": "EXCLUDED_TOTAL_CHAIN_CAP", "total_ba1_len": total_ba1_len}
    if total_ba1_len > 2000:
        return {"eligible": False, "status": "EXCLUDED_BA1_LEN_GT_2000", "total_ba1_len": total_ba1_len}
    max_rna_len = max(int(e["len"]) for e in pos_rna)
    if max_rna_len < 25:
        return {"eligible": False, "status": "EXCLUDED_MAX_RNA_LEN_LT_25", "max_rna_len": max_rna_len, "total_ba1_len": total_ba1_len}

    # Fail closed if ANY positive-copy entity lacks verified canonical_seq_sha256 (E12 #3)!
    eq_class_copies: Dict[Tuple[str, str], int] = defaultdict(int)
    for e in pos_ents:
        csha = e["canonical_seq_sha256"]
        if csha is None:
            return {
                "eligible": False,
                "status": "ELIGIBILITY_UNKNOWN_MISSING_CANONICAL_SEQ_FOR_EQUIV_CLASS",
                "total_ba1_len": total_ba1_len,
            }
        eq_class_copies[(e["type"], csha)] += int(cvec[e["entity_id"]])

    perm_budget = 1
    for cq in eq_class_copies.values():
        perm_budget *= math.factorial(cq)
    if perm_budget > 120:
        return {"eligible": False, "status": "EXCLUDED_PERMUTATION_BUDGET_GT_120", "perm_budget": perm_budget, "total_ba1_len": total_ba1_len}

    return {
        "eligible": True, "status": "ELIGIBLE", "total_ba1_len": total_ba1_len,
        "max_rna_len": max_rna_len, "total_chains": total_chains, "perm_budget": perm_budget,
        "entity_table_sha256": recomputed_sha,
    }


def enroll_full_frame_quota_round_robin_v3(
    eligible_nodes: Sequence[Dict[str, Any]],
    undirected_edges: Sequence[Tuple[str, str]],
    *,
    n_cap: int = 12,
    per_cluster_cap: int = 2,
) -> Dict[str, Any]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for n in eligible_nodes:
        pid = n.get("pdb_id")
        if type(pid) is not str or not pid or pid != pid.strip() or pid != pid.upper() or pid in by_id:
            raise RuntimeError(f"ERR_GRAPH_BAD_OR_DUPLICATE_NODE_{pid!r}")
        by_id[pid] = {"pdb_id": pid, "release_day_utc": str(n["release_day_utc"])}
    adj: Dict[str, Set[str]] = {pid: set() for pid in by_id}
    for u_raw, v_raw in undirected_edges:
        if type(u_raw) is not str or type(v_raw) is not str or u_raw not in adj or v_raw not in adj:
            raise RuntimeError(f"ERR_GRAPH_ORPHAN_EDGE_ENDPOINT_{u_raw!r}_{v_raw!r}")
        if u_raw != v_raw:
            adj[u_raw].add(v_raw); adj[v_raw].add(u_raw)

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
# BLOCK 2: INDEPENDENT MANIFEST MULTI-ENTITY ROUTING & REVERSE TOKEN AUDIT (E12 #4)
# =============================================================================
ALLOWED_MSA_STATUS_BY_TYPE: Dict[str, Set[str]] = {
    "PROT": {"COLABFOLD_PROT_MSA_NONEMPTY", "RAW_ZERO_HITS"},
    "RNA": {"NHMMER_HITS_NONEMPTY", "RAW_ZERO_HITS"},
}


def route_multi_entity_msa_strict_v3(
    expected_ba1_manifest: Dict[str, Dict[str, Any]],
    ba1_chains: Sequence[Dict[str, Any]],
    msa_by_entity_seq: Dict[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    """Validates `ba1_chains` & `msa_by_entity_seq` strictly against independent `expected_ba1_manifest`,
    rejecting same-entity sequence drift, cross-type MSA status leakage, illegal row alphabets,
    wrong aligned match-column width, duplicate/missing chains, and `SEARCH_FAILED` (E12 #4)."""
    # 1. Validate independent expected manifest
    exp_asym_to_eid: Dict[str, str] = {}
    exp_ent_clean: Dict[str, Dict[str, Any]] = {}
    for eid, spec in expected_ba1_manifest.items():
        if type(eid) is not str or not eid or eid != eid.strip():
            raise RuntimeError(f"ERR_MANIFEST_BAD_ENTITY_ID_{eid!r}")
        et = spec.get("type")
        if et not in ALLOWED_SUPPORTED_ENTITY_TYPES:
            raise RuntimeError(f"ERR_MANIFEST_BAD_TYPE_{eid}_{et!r}")
        seq = spec.get("canonical_seq")
        if type(seq) is not str or not seq or seq != seq.strip() or seq != seq.upper():
            raise RuntimeError(f"ERR_MANIFEST_BAD_SEQ_{eid}")
        alph = CANONICAL_AA_SET if et == "PROT" else CANONICAL_RNA_SET
        if not set(seq).issubset(alph):
            raise RuntimeError(f"ERR_MANIFEST_NONCANONICAL_SEQ_{eid}")
        asyms = list(spec.get("expected_asyms", []))
        copies = _strict_int(spec.get("expected_copies"), f"exp_copies_{eid}", min_val=1)
        if len(asyms) != copies or len(set(asyms)) != copies:
            raise RuntimeError(f"ERR_MANIFEST_ASYM_COPY_MISMATCH_{eid}")
        for a in asyms:
            if type(a) is not str or not a or a != a.strip() or a in exp_asym_to_eid:
                raise RuntimeError(f"ERR_MANIFEST_BAD_OR_DUP_ASYM_{a!r}")
            exp_asym_to_eid[a] = eid
        exp_ent_clean[eid] = {
            "type": et, "canonical_seq": seq,
            "seq_sha": hashlib.sha256(seq.encode("utf-8")).hexdigest(),
            "expected_copies": copies, "expected_asyms": set(asyms),
        }

    # 2. Validate every observed chain against manifest + strict type-matched MSA record
    seen_asyms: Set[str] = set()
    obs_copies_by_eid: Dict[str, int] = defaultdict(int)
    routed: Dict[str, Any] = {}
    reverse_token_map: List[Tuple[str, str, str, int]] = []

    for ch in ba1_chains:
        asym = ch.get("asym_id")
        if type(asym) is not str or not asym or asym != asym.strip() or asym in seen_asyms:
            raise RuntimeError(f"ERR_DUPLICATE_OR_BAD_ASYM_ID_{asym!r}")
        if asym not in exp_asym_to_eid:
            raise RuntimeError(f"ERR_UNEXPECTED_ASYM_ID_{asym!r}")
        seen_asyms.add(asym)

        eid = ch.get("entity_id")
        if eid != exp_asym_to_eid[asym]:
            raise RuntimeError(f"ERR_ASYM_ENTITY_MISMATCH_{asym}_OBS_{eid}_EXP_{exp_asym_to_eid[asym]}")
        mspec = exp_ent_clean[eid]
        et = ch.get("type")
        if et != mspec["type"]:
            raise RuntimeError(f"ERR_CHAIN_TYPE_MISMATCH_{asym}_{et}_VS_{mspec['type']}")
        seq = ch.get("seq")
        if type(seq) is not str or seq != mspec["canonical_seq"]:
            raise RuntimeError(f"ERR_CHAIN_SEQ_DRIFT_FOR_ENTITY_{eid}_{asym}")
        obs_copies_by_eid[eid] += 1

        seq_sha = mspec["seq_sha"]
        key = (eid, seq_sha)
        if key not in msa_by_entity_seq:
            raise RuntimeError(f"ERR_MISSING_ENTITY_SEQ_MSA_BINDING_{key}")
        rec = msa_by_entity_seq[key]
        st = rec.get("search_status")
        if st == "SEARCH_FAILED":
            raise RuntimeError(f"ERR_MSA_SEARCH_FAILED_CANNOT_MASQUERADE_AS_ZERO_HITS_{asym}")
        if type(st) is not str or st not in ALLOWED_MSA_STATUS_BY_TYPE[et]:
            raise RuntimeError(f"ERR_MSA_STATUS_FORBIDDEN_FOR_TYPE_{et}_{st!r}")

        raw_rows = rec.get("rows")
        if not isinstance(raw_rows, (list, tuple)) or len(raw_rows) == 0:
            raise RuntimeError(f"ERR_EMPTY_OR_BAD_MSA_ROWS_{asym}")
        rows = list(raw_rows)
        q_row = rows[0]
        if type(q_row) is not str or q_row != seq or hashlib.sha256(q_row.encode("utf-8")).hexdigest() != seq_sha:
            raise RuntimeError(f"ERR_MSA_QUERY_ROW_SHA_MISMATCH_{asym}")

        row_alph = ALLOWED_PROT_MSA_ALPH if et == "PROT" else ALLOWED_RNA_MSA_ALPH
        ins_alph = ALLOWED_PROT_INS_ALPH if et == "PROT" else ALLOWED_RNA_INS_ALPH
        for r_i, row in enumerate(rows):
            if type(row) is not str or any(c.isspace() for c in row):
                raise RuntimeError(f"ERR_MSA_ROW_BAD_STR_{asym}_ROW_{r_i}")
            # Separate lowercase A3M insertions from match/gap columns; validate BOTH alphabets & match width!
            ins_chars = [c for c in row if ("a" <= c <= "z")]
            match_chars = [c for c in row if not ("a" <= c <= "z")]
            if not set(ins_chars).issubset(ins_alph):
                raise RuntimeError(f"ERR_MSA_ROW_ILLEGAL_INS_ALPHABET_{asym}_ROW_{r_i}")
            if len(match_chars) != len(seq):
                raise RuntimeError(f"ERR_MSA_ROW_ALIGNED_WIDTH_MISMATCH_{asym}_ROW_{r_i}_{len(match_chars)}_VS_{len(seq)}")
            if not set(match_chars).issubset(row_alph):
                raise RuntimeError(f"ERR_MSA_ROW_ILLEGAL_ALPHABET_{asym}_ROW_{r_i}")

        if st == "RAW_ZERO_HITS" and len(rows) != 1:
            raise RuntimeError(f"ERR_ZERO_HITS_STATUS_WITH_EXTRA_ROWS_{asym}")
        if st in ("NHMMER_HITS_NONEMPTY", "COLABFOLD_PROT_MSA_NONEMPTY") and len(rows) < 2:
            raise RuntimeError(f"ERR_NONEMPTY_STATUS_WITHOUT_HOMOLOG_ROWS_{asym}")

        t0 = len(reverse_token_map)
        for res_1b in range(1, len(seq) + 1):
            reverse_token_map.append((asym, eid, et, res_1b))
        routed[asym] = {
            "entity_id": eid, "type": et, "seq_sha": seq_sha,
            "search_status": st, "n_rows": len(rows), "rows": rows,
            "token_slice": [t0, len(reverse_token_map)],
        }

    if seen_asyms != set(exp_asym_to_eid.keys()):
        raise RuntimeError(f"ERR_MISSING_EXPECTED_ASYMS_{sorted(set(exp_asym_to_eid.keys()) - seen_asyms)}")
    for eid, mspec in exp_ent_clean.items():
        if obs_copies_by_eid[eid] != mspec["expected_copies"]:
            raise RuntimeError(f"ERR_ENTITY_COPY_COUNT_MISMATCH_{eid}")
    return {"by_asym": routed, "token_to_asym_len": len(reverse_token_map), "reverse_token_map": reverse_token_map}


# =============================================================================
# BLOCK 5: STRICT UPFRONT-VALIDATED STATISTICS & EXACT RATIONAL R1–R4 (E5–E7, E11, E14)
# =============================================================================
def _validate_binary_or_none(v: Any, label: str) -> Optional[int]:
    if v is None:
        return None
    if type(v) is not int or v not in (0, 1):
        raise RuntimeError(f"ERR_INVALID_BINARY_OR_NONE_{label}_{v!r}_{type(v).__name__}")
    return v


def _validate_positive_unit_weights(weights: Sequence[Any], n_expected: int) -> List[Fraction]:
    if len(weights) != n_expected:
        raise RuntimeError(f"ERR_WEIGHT_LEN_MISMATCH_{len(weights)}_VS_{n_expected}")
    out: List[Fraction] = []
    tot = Fraction(0)
    for idx, w in enumerate(weights):
        if type(w) is not Fraction or w <= Fraction(0):
            raise RuntimeError(f"ERR_INVALID_NONPOSITIVE_OR_NONFRACTION_WEIGHT_{idx}_{w!r}")
        out.append(w); tot += w
    if tot != Fraction(1):
        raise RuntimeError(f"ERR_WEIGHT_SUM_NOT_ONE_{tot}")
    return out


def kleene3_and(u: Optional[int], v: Optional[int]) -> Optional[int]:
    cu = _validate_binary_or_none(u, "kleene_u")
    cv = _validate_binary_or_none(v, "kleene_v")
    if cu == 0 or cv == 0:
        return 0
    if cu == 1 and cv == 1:
        return 1
    return None


def exact_9cell_binary_contrast_v3(pairs: Sequence[Tuple[Any, Any, Any]]) -> Dict[str, Any]:
    if len(pairs) == 0:
        return {"status": "NO_ESTIMAND"}
    clean_pairs: List[Tuple[Optional[int], Optional[int]]] = []
    raw_ws: List[Any] = []
    for idx, item in enumerate(pairs):
        if len(item) != 3:
            raise RuntimeError(f"ERR_9CELL_TUPLE_LEN_{idx}")
        clean_pairs.append((_validate_binary_or_none(item[0], f"z_{idx}"), _validate_binary_or_none(item[1], f"y_{idx}")))
        raw_ws.append(item[2])
    ws = _validate_positive_unit_weights(raw_ws, len(pairs))
    W = defaultdict(Fraction)
    for (z, y), w in zip(clean_pairs, ws):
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


def exact_4arm_interaction_v3(quads: Sequence[Tuple[Any, Any, Any, Any, Any]]) -> Dict[str, Any]:
    if len(quads) == 0:
        return {"status": "NO_ESTIMAND"}
    clean_q: List[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = []
    raw_ws: List[Any] = []
    for idx, item in enumerate(quads):
        if len(item) != 5:
            raise RuntimeError(f"ERR_4ARM_TUPLE_LEN_{idx}")
        clean_q.append(tuple(_validate_binary_or_none(item[k], f"q_{idx}_{k}") for k in range(4)))  # type: ignore[arg-type]
        raw_ws.append(item[4])
    ws = _validate_positive_unit_weights(raw_ws, len(quads))
    D4 = Fraction(0); B = Fraction(0); n4 = 0
    lo_tot = Fraction(0); hi_tot = Fraction(0)
    for (a, b, c, d), w in zip(clean_q, ws):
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


def classify_7state_per_set_v3(
    *,
    n_returned_geom_eval: int,
    feasible_indices: Sequence[int],
    raw_rank_scores_by_idx: Dict[int, Optional[float]],
    selected_complete_pr_dockq: Optional[float],
) -> Tuple[str, Optional[int], Optional[int]]:
    """Exact 7 mutually exclusive per-set primary dispositions with full upfront schema validation (E6 + E14).
    Note: classifies validated per-set summary inputs; full upstream slot ranking & dual-set Kleene-3
    conjunction are exercised separately via `select_top1_and_classify_set_v3`."""
    n_ret = _strict_int(n_returned_geom_eval, "n_returned_geom_eval", min_val=0, max_val=5)
    seen_f: Set[int] = set()
    clean_feas: List[int] = []
    for fi in feasible_indices:
        ivi = _strict_int(fi, "feasible_idx", min_val=0, max_val=max(0, n_ret - 1))
        if n_ret == 0 or ivi >= n_ret or ivi in seen_f:
            raise RuntimeError(f"ERR_INVALID_OR_DUPLICATE_FEASIBLE_IDX_{fi}_NRET_{n_ret}")
        seen_f.add(ivi); clean_feas.append(ivi)
    for k, rv in raw_rank_scores_by_idx.items():
        _strict_int(k, "rank_score_key", min_val=0, max_val=4)
        if rv is not None and (isinstance(rv, (bool, np.bool_)) or not isinstance(rv, (int, float, np.floating, np.integer))):
            raise RuntimeError(f"ERR_INVALID_RANK_SCORE_TYPE_{k}_{rv!r}")

    dq_clean: Optional[float] = None
    if selected_complete_pr_dockq is not None:
        if isinstance(selected_complete_pr_dockq, (bool, np.bool_)) or not isinstance(selected_complete_pr_dockq, (int, float, np.floating, np.integer)):
            raise RuntimeError(f"ERR_INVALID_PR_DOCKQ_TYPE_{selected_complete_pr_dockq!r}")
        dq_f = float(selected_complete_pr_dockq)
        if not math.isfinite(dq_f) or dq_f < 0.0 or dq_f > 1.0:
            raise RuntimeError(f"ERR_PR_DOCKQ_OUT_OF_RANGE_OR_NONFINITE_{dq_f!r}")
        dq_clean = dq_f

    if n_ret == 0:
        return "UNEXECUTED_OR_PRE_SELECTION_FAILED", None, None
    if n_ret < 5:
        return "PARTIAL_CANDIDATES_MISSING", None, None
    if len(clean_feas) == 0:
        return "NO_SOLUTION_ALL_5_INFEASIBLE", 0, 0
    bad_scores = [
        i for i in clean_feas
        if (i not in raw_rank_scores_by_idx) or (raw_rank_scores_by_idx[i] is None)
        or (not math.isfinite(float(raw_rank_scores_by_idx[i])))
    ]
    if bad_scores:
        return "FEASIBLE_RANK_SCORE_NONFINITE", None, None
    if dq_clean is None:
        return "DELIVERED_EVAL_INCOMPLETE", 1, None
    if dq_clean >= 0.23:
        return "DELIVERED_PASS", 1, 1
    return "DELIVERED_FAIL", 1, 0


def select_top1_and_classify_set_v3(
    slot_records: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """End-to-end single-set blind selection (frozen RAW rank score, smallest slot index tie-break)
    + 7-state primary disposition + `Y_raw` on frozen unconstrained RAW Top-1 slot `s*`."""
    for k in slot_records.keys():
        _strict_int(k, "slot_idx", min_val=0, max_val=4)
    n_ret = len(slot_records)
    feas = sorted([k for k, r in slot_records.items() if r.get("geom_feasible") is True])
    ranks = {k: r.get("raw_rank_score") for k, r in slot_records.items()}
    sel_idx: Optional[int] = None
    sel_dq: Optional[float] = None
    if n_ret == 5 and len(feas) > 0:
        valid_ranks = all(
            (ranks[i] is not None) and (not isinstance(ranks[i], (bool, np.bool_))) and math.isfinite(float(ranks[i]))
            for i in feas
        )
        if valid_ranks:
            # Highest score, smallest slot index tie-break!
            sel_idx = min(feas, key=lambda i: (-float(ranks[i]), i))
            sel_dq = slot_records[sel_idx].get("complete_pr_dockq")
    disp, J, Y_set = classify_7state_per_set_v3(
        n_returned_geom_eval=n_ret,
        feasible_indices=feas,
        raw_rank_scores_by_idx=ranks,
        selected_complete_pr_dockq=sel_dq,
    )
    return {"disposition": disp, "J": J, "Y_set": Y_set, "selected_slot": sel_idx}


def _validate_delta_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.floating, np.integer)):
        raise RuntimeError(f"ERR_INVALID_DELTA_TYPE_{val!r}")
    f = float(val)
    if not math.isfinite(f) or f < -1.0 or f > 1.0:
        raise RuntimeError(f"ERR_DELTA_OUT_OF_RANGE_OR_NONFINITE_{f!r}")
    return f


def eval_r1_or_r2_alarm_v3(target_pairs: Sequence[Tuple[Any, Any]]) -> str:
    """Validates EVERY pair upfront BEFORE any early TRIGGERED return (E14 #1)!"""
    if len(target_pairs) == 0:
        return "NO_ESTIMAND"
    clean: List[Tuple[Optional[int], Optional[int]]] = []
    for idx, pair in enumerate(target_pairs):
        if len(pair) != 2:
            raise RuntimeError(f"ERR_ALARM_PAIR_LEN_{idx}")
        clean.append((_validate_binary_or_none(pair[0], f"raw_{idx}"), _validate_binary_or_none(pair[1], f"lrel_{idx}")))
    has_indet = False
    for raw_y, lrel_y in clean:
        if raw_y == 1 and lrel_y == 0:
            return "TRIGGERED"
        if (raw_y == 1 and lrel_y is None) or (raw_y is None and lrel_y == 0) or (raw_y is None and lrel_y is None):
            has_indet = True
    return "INDETERMINATE_DUE_TO_MISSINGNESS" if has_indet else "DETERMINABLY_NOT_TRIGGERED"


def _r3_exact_rational_bounds(slot_deltas: Sequence[Any]) -> Tuple[int, Fraction, Fraction, Fraction]:
    if len(slot_deltas) != 10:
        raise RuntimeError(f"ERR_R3_REQUIRES_10_PLANNED_SLOTS_GOT_{len(slot_deltas)}")
    clean = [_validate_delta_or_none(v) for v in slot_deltas]
    valid = [x for x in clean if x is not None]
    k = len(valid); miss = 10 - k
    s_frac = sum((Fraction.from_float(x) for x in valid), Fraction(0))
    min_frac = (s_frac - Fraction(miss)) / Fraction(10)
    max_frac = (s_frac + Fraction(miss)) / Fraction(10)
    return k, s_frac, min_frac, max_frac


def eval_r3_target_alarm_v3(slot_deltas: Sequence[Any], threshold: float = -0.020) -> Dict[str, Any]:
    """Order-invariant exact rational accumulation (`Fraction.from_float`) converted ONCE to FP64
    at final strict `<` comparison (zero ad-hoc epsilon; exact tie `-0.020` does NOT trigger; E14 #2!)."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.floating, np.integer)) or not math.isfinite(float(threshold)):
        raise RuntimeError(f"ERR_INVALID_THRESHOLD_{threshold!r}")
    k, s_frac, min_frac, max_frac = _r3_exact_rational_bounds(slot_deltas)
    min_fp64 = float(min_frac)
    max_fp64 = float(max_frac)
    thr_fp64 = float(threshold)
    if max_fp64 < thr_fp64:
        verdict = "TRIGGERED"
    elif min_fp64 < thr_fp64 <= max_fp64:
        verdict = "INDETERMINATE_DUE_TO_MISSINGNESS"
    else:
        verdict = "DETERMINABLY_NOT_TRIGGERED"
    return {
        "verdict": verdict,
        "information_tier": "CONSERVATIVE_PAIR_LEVEL_MISSINGNESS_BOUNDS",
        "k_valid": k,
        "common_valid_mean": float(s_frac / Fraction(k)) if k > 0 else "UNDEFINED_ZERO_DENOMINATOR",
        "admissible_10slot_range_exact_frac": [str(min_frac), str(max_frac)],
        "admissible_10slot_range_fp64": [min_fp64, max_fp64],
    }


def eval_r4_cohort_alarm_v3(
    per_target_slots: Sequence[Sequence[Any]],
    weights: Sequence[Fraction],
    threshold: float = -0.010,
) -> Dict[str, Any]:
    """Order- & weight-invariant exact rational accumulation over validated positive unit Fraction
    weights, converted ONCE to FP64 at final strict `<` comparison (E14 #2!)."""
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.floating, np.integer)) or not math.isfinite(float(threshold)):
        raise RuntimeError(f"ERR_INVALID_THRESHOLD_{threshold!r}")
    if len(per_target_slots) == 0:
        return {"verdict": "NO_ESTIMAND"}
    ws = _validate_positive_unit_weights(weights, len(per_target_slots))
    min_coh_frac = Fraction(0)
    max_coh_frac = Fraction(0)
    for slots, w in zip(per_target_slots, ws):
        _, _, lo_f, hi_f = _r3_exact_rational_bounds(slots)
        min_coh_frac += w * lo_f
        max_coh_frac += w * hi_f
    min_coh_fp64 = float(min_coh_frac)
    max_coh_fp64 = float(max_coh_frac)
    thr_fp64 = float(threshold)
    if max_coh_fp64 < thr_fp64:
        verdict = "TRIGGERED"
    elif min_coh_fp64 < thr_fp64 <= max_coh_fp64:
        verdict = "INDETERMINATE_DUE_TO_MISSINGNESS"
    else:
        verdict = "DETERMINABLY_NOT_TRIGGERED"
    return {
        "verdict": verdict,
        "information_tier": "CONSERVATIVE_PAIR_LEVEL_MISSINGNESS_BOUNDS",
        "admissible_cohort_range_exact_frac": [str(min_coh_frac), str(max_coh_frac)],
        "admissible_cohort_range_fp64": [min_coh_fp64, max_coh_fp64],
    }


# =============================================================================
# INDEPENDENTLY FEASIBLE SYNTHETIC RNP FIXTURE (FEASIBLE *BEFORE* ANY LOCALREL!)
# =============================================================================
def _build_independently_feasible_synthetic_rnp(lr: Any) -> Tuple[np.ndarray, Dict[str, Any], List[List[int]], Dict[str, Tuple[str, List[str]]]]:
    """Constructs a synthetic 4-res protein (ALA-ILE-THR-TYR+OXT) + 2-res RNA (C+OP3-U) whose raw
    coordinates are 100% independently `feasible=True, collapsed_13=0, clashes_all_lt20=0, breaks=0,
    chiral=0, ring=0` BEFORE ANY `LocalRel` call!"""
    atoms: List[Tuple[str, int, str, str, bool, bool, List[float]]] = []

    def add(ch, rid, rn, an, ip, ir, xyz):
        atoms.append((ch, rid, rn, an, ip, ir, [float(v) for v in xyz]))

    # Res 1 ALA
    add("A", 1, "ALA", "N",  True, False, [-1.458, 0.000, 0.000])
    add("A", 1, "ALA", "CA", True, False, [ 0.000, 0.000, 0.000])
    add("A", 1, "ALA", "C",  True, False, [ 0.510, 1.437, 0.000])
    add("A", 1, "ALA", "O",  True, False, [-0.210, 2.435, 0.000])
    add("A", 1, "ALA", "CB", True, False, [ 0.520, -0.720, -1.245])

    # Res 2 ILE (clean L-AA CA AND (2S,3S)-ILE CB(CA,CG1,CG2) > +1.5 A^3 AND zero <2.0 A clash with Res 3 N!)
    add("A", 2, "ILE", "N",   True, False, [1.839, 1.437, 0.000])
    add("A", 2, "ILE", "CA",  True, False, [2.568, 2.700, 0.000])
    add("A", 2, "ILE", "C",   True, False, [4.093, 2.700, 0.000])
    add("A", 2, "ILE", "O",   True, False, [4.700, 1.630, 0.000])
    cb_i = np.array([2.050, 3.450, 1.240])
    # Point CG2 away from Res 3 N (4.75, 3.85, 0.0) toward -x / +z, preserving det([CA-CB, CG1-CB, CG2-CB]) > 0!
    cg1_i = cb_i + np.array([-0.850,  0.880,  0.920])
    cg2_i = cb_i + np.array([ 0.650,  0.600,  1.240])
    cd1_i = cg1_i + np.array([-0.550, 1.320,  0.480])
    add("A", 2, "ILE", "CB",  True, False, cb_i)
    add("A", 2, "ILE", "CG1", True, False, cg1_i)
    add("A", 2, "ILE", "CG2", True, False, cg2_i)
    add("A", 2, "ILE", "CD1", True, False, cd1_i)

    # Res 3 THR (clean L-AA CA AND (2S,3R)-THR CB(CA,OG1,CG2) > +1.5 A^3)
    add("A", 3, "THR", "N",   True, False, [4.750, 3.850, 0.000])
    add("A", 3, "THR", "CA",  True, False, [6.208, 3.850, 0.000])
    add("A", 3, "THR", "C",   True, False, [6.718, 5.287, 0.000])
    add("A", 3, "THR", "O",   True, False, [6.000, 6.285, 0.000])
    cb_t = np.array([6.728, 3.130, -1.245])
    og1_t = cb_t + np.array([-0.500, -0.880, -1.030])
    cg2_t = cb_t + np.array([ 1.170, -0.820,  0.000])
    add("A", 3, "THR", "CB",  True, False, cb_t)
    add("A", 3, "THR", "OG1", True, False, og1_t)
    add("A", 3, "THR", "CG2", True, False, cg2_t)

    # Res 4 TYR (+ OXT, symmetric 1.250 A carboxylate!)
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

    # Chain B: RNA C(1 + OP3) - U(2), clean tetrahedral OP1/OP2 on Res 2 pointing AWAY from Res 1 O3'!
    def add_pyr_nt(rid: int, rname: str, ox: float, oy: float, oz: float, has_op3: bool):
        c4  = np.array([ox + 0.000, oy + 0.000, oz + 0.000])
        o4  = np.array([ox + 1.453, oy + 0.000, oz + 0.000])
        c3  = np.array([ox - 0.480, oy + 1.440, oz + 0.150])
        c2  = np.array([ox + 0.780, oy + 2.250, oz - 0.150])
        c1  = np.array([ox + 1.950, oy + 1.320, oz + 0.120])
        c5  = np.array([ox - 0.500, oy - 0.750, oz - 1.210])
        o5  = np.array([ox - 1.920, oy - 0.750, oz - 1.210])
        o3  = np.array([ox - 0.900, oy + 1.550, oz + 1.500])
        o2  = np.array([ox + 0.850, oy + 3.450, oz + 0.580])
        n1  = np.array([ox + 2.650, oy + 1.320, oz - 1.180])
        p   = np.array([ox - 2.750, oy - 0.050, oz - 2.380])
        if has_op3:
            op1 = np.array([ox - 2.100, oy + 1.250, oz - 2.650])
            op2 = np.array([ox - 2.650, oy - 0.900, oz - 3.600])
            op3 = np.array([ox - 4.180, oy + 0.150, oz - 2.000])
        else:
            # Place OP1/OP2 cleanly away from Res 1 O3' (-0.90, -4.95, +1.50) and Res 1 C3' (-0.48, -5.06, +0.15)!
            # Res 2 P is at (-0.90, -4.95, +3.10); O3'->P = (0, 0, +1.60), P->O5' = (+0.83, -0.70, +1.17)
            op1 = p + np.array([ 0.200,  1.450,  0.220])
            op2 = p + np.array([-1.420, -0.350,  0.220])
            op3 = None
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
        if has_op3 and op3 is not None:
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
    exp_seqs = {"A": ("PROT", ["ALA", "ILE", "THR", "TYR"]), "B": ("RNA", ["C", "U"])}
    return coords, meta, bonds, exp_seqs


def run_all_gate0_v3_tests() -> Dict[str, Any]:
    lr = load_localrel_v3_v3()

    # =========================================================================
    # BLOCK 1: UNIFIED ENTITY TABLE, EXACT BA1 SOLVER & FULL-FRAME QUOTA
    # =========================================================================
    # 1A. Codex #1 §262.2 #2: "PROT " whitespace enum MUST fail hard (NEVER leak 2025 -> 125!),
    #     and clean 100 + 1900 + 25 = 2025 MUST be excluded by > 2000; 7P+1R (1,6,1) excluded!
    ents_ws_attack = [
        {"entity_id": "P1", "type": "PROT", "len": 100, "seq": "A" * 100},
        {"entity_id": "P2", "type": "PROT ", "len": 1900, "seq": "C" * 1900},
        {"entity_id": "R1", "type": "RNA", "len": 25, "seq": "G" * 25},
    ]
    ws_caught = False
    try:
        solve_ba1_copy_vector_exact_v3(ents_ws_attack, ba1_total_poly_inst=3, ba1_prot_inst=2, ba1_rna_inst=1, proven_present_entity_ids={"P1", "P2", "R1"})
    except RuntimeError:
        ws_caught = True
    assert ws_caught is True

    ents_2025 = [
        {"entity_id": "P1", "type": "PROT", "len": 100, "seq": "A" * 100},
        {"entity_id": "P2", "type": "PROT", "len": 1900, "seq": "C" * 1900},
        {"entity_id": "R1", "type": "RNA", "len": 25, "seq": "G" * 25},
    ]
    sr_2025 = solve_ba1_copy_vector_exact_v3(ents_2025, ba1_total_poly_inst=3, ba1_prot_inst=2, ba1_rna_inst=1, proven_present_entity_ids={"P1", "P2", "R1"})
    ev_2025 = evaluate_card6_ba1_eligibility_v3(sr_2025)
    assert ev_2025["eligible"] is False and ev_2025["status"] == "EXCLUDED_BA1_LEN_GT_2000" and ev_2025["total_ba1_len"] == 2025

    # 1B. Codex #1 §262.2 #3: missing RNA canonical seq MUST return UNKNOWN (NOT assume distinct -> 120!);
    #     same RNA seq -> 240 > 120 excluded; distinct RNA seq -> 120 <= 120 eligible!
    ents_unseq = [
        {"entity_id": "P1", "type": "PROT", "len": 100, "seq": "A" * 100},
        {"entity_id": "R1", "type": "RNA", "len": 25, "seq": "G" * 25},
        {"entity_id": "R2", "type": "RNA", "len": 25},
    ]
    sr_unseq = solve_ba1_copy_vector_exact_v3(ents_unseq, ba1_total_poly_inst=7, ba1_prot_inst=5, ba1_rna_inst=2, proven_present_entity_ids={"P1", "R1", "R2"})
    ev_unseq = evaluate_card6_ba1_eligibility_v3(sr_unseq)
    assert ev_unseq["eligible"] is False and ev_unseq["status"] == "ELIGIBILITY_UNKNOWN_MISSING_CANONICAL_SEQ_FOR_EQUIV_CLASS"

    ents_same_rna = [ents_unseq[0], ents_unseq[1], {"entity_id": "R2", "type": "RNA", "len": 25, "seq": "G" * 25}]
    ev_same_rna = evaluate_card6_ba1_eligibility_v3(
        solve_ba1_copy_vector_exact_v3(ents_same_rna, ba1_total_poly_inst=7, ba1_prot_inst=5, ba1_rna_inst=2, proven_present_entity_ids={"P1", "R1", "R2"})
    )
    assert ev_same_rna["eligible"] is False and ev_same_rna["status"] == "EXCLUDED_PERMUTATION_BUDGET_GT_120" and ev_same_rna["perm_budget"] == 240

    ents_diff_rna = [ents_unseq[0], ents_unseq[1], {"entity_id": "R2", "type": "RNA", "len": 25, "seq": "C" * 25}]
    ev_diff_rna = evaluate_card6_ba1_eligibility_v3(
        solve_ba1_copy_vector_exact_v3(ents_diff_rna, ba1_total_poly_inst=7, ba1_prot_inst=5, ba1_rna_inst=2, proven_present_entity_ids={"P1", "R1", "R2"})
    )
    assert ev_diff_rna["eligible"] is True and ev_diff_rna["perm_budget"] == 120 and ev_diff_rna["total_ba1_len"] == 550

    # 1C. Codex #1 §260.2 6-entity 629/631 order-invariant + exhaustion + DNA exclusion + full-frame bridge
    ents_6p = [{"entity_id": f"P{i+1}", "type": "PROT", "len": L} for i, L in enumerate([101, 102, 110, 120, 130, 100])] + [{"entity_id": "R1", "type": "RNA", "len": 25}]
    r_629_f = solve_ba1_copy_vector_exact_v3(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=629)
    r_629_r = solve_ba1_copy_vector_exact_v3(list(reversed(ents_6p)), ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=629)
    assert r_629_f["classification"] == "AT_LEAST_2_AMBIGUOUS" and r_629_f["sample_solutions"] == r_629_r["sample_solutions"]
    assert solve_ba1_copy_vector_exact_v3(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, ba1_exact_monomer_count=631)["classification"] == "AT_LEAST_2_AMBIGUOUS"
    assert solve_ba1_copy_vector_exact_v3(ents_6p, ba1_total_poly_inst=7, ba1_prot_inst=6, ba1_rna_inst=1, node_budget=3)["classification"] == "RESOURCE_EXHAUSTED_UNKNOWN"
    assert solve_ba1_copy_vector_exact_v3(
        [{"entity_id": "1", "type": "PROT", "len": 100}, {"entity_id": "2", "type": "RNA", "len": 30}, {"entity_id": "3", "type": "DNA", "len": 20}],
        ba1_total_poly_inst=2, ba1_prot_inst=1, ba1_rna_inst=1,
    )["status"] == "EXCLUDED_FORBIDDEN_POLYMER_TYPE"

    nodes = [
        {"pdb_id": "9AAA", "release_day_utc": "2025-12-10"}, {"pdb_id": "9CCC", "release_day_utc": "2025-12-12"},
        {"pdb_id": "9BBB", "release_day_utc": "2025-12-20"}, {"pdb_id": "9DDD", "release_day_utc": "2025-12-11"},
    ]
    q_ok = enroll_full_frame_quota_round_robin_v3(nodes, [("9AAA", "9BBB"), ("9BBB", "9CCC")], n_cap=3, per_cluster_cap=2)
    assert q_ok["enrolled_ids"] == ["9AAA", "9DDD", "9CCC"] and q_ok["enrolled_orig_clusters"]["9AAA"] == "C01" and q_ok["enrolled_orig_clusters"]["9CCC"] == "C01"
    graph_errs = 0
    for fn in [lambda: enroll_full_frame_quota_round_robin_v3(nodes + [nodes[0]], []), lambda: enroll_full_frame_quota_round_robin_v3(nodes, [("9AAA", "9GHOST")])]:
        try:
            fn()
        except RuntimeError:
            graph_errs += 1
    assert graph_errs == 2

    # =========================================================================
    # BLOCK 2: INDEPENDENT MANIFEST MULTI-ENTITY ROUTING & 9 NEGATIVE CONTROLS
    # =========================================================================
    sp1 = "ACDEFGHIKL"; sr1 = "G" * 12 + "A" * 13; sr2 = "C" * 12 + "U" * 13
    hp1, hr1, hr2 = (hashlib.sha256(s.encode()).hexdigest() for s in (sp1, sr1, sr2))
    manifest_ok = {
        "E_P1": {"type": "PROT", "canonical_seq": sp1, "expected_copies": 1, "expected_asyms": ["A"]},
        "E_R1": {"type": "RNA",  "canonical_seq": sr1, "expected_copies": 2, "expected_asyms": ["B", "C"]},
        "E_R2": {"type": "RNA",  "canonical_seq": sr2, "expected_copies": 1, "expected_asyms": ["D"]},
    }
    ba1_ch = [
        {"asym_id": "A", "entity_id": "E_P1", "type": "PROT", "seq": sp1},
        {"asym_id": "B", "entity_id": "E_R1", "type": "RNA",  "seq": sr1},
        {"asym_id": "C", "entity_id": "E_R1", "type": "RNA",  "seq": sr1},
        {"asym_id": "D", "entity_id": "E_R2", "type": "RNA",  "seq": sr2},
    ]
    msa_ok = {
        ("E_P1", hp1): {"search_status": "COLABFOLD_PROT_MSA_NONEMPTY", "rows": [sp1, "ACDEFgGHIKM"]},  # valid lowercase insertion + exact match width=10!
        ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "G" * 11 + "U" + "A" * 13]},
        ("E_R2", hr2): {"search_status": "RAW_ZERO_HITS", "rows": [sr2]},
    }
    rt = route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, msa_ok)
    assert rt["token_to_asym_len"] == 85 and rt["reverse_token_map"][0] == ("A", "E_P1", "PROT", 1) and rt["reverse_token_map"][-1] == ("D", "E_R2", "RNA", 25)
    route_errs = 0
    for fn in [
        # 1. Duplicate asym_id
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, [ba1_ch[0], {**ba1_ch[1], "asym_id": "A"}, ba1_ch[2], ba1_ch[3]], msa_ok),
        # 2. Same entity_id E_R1 with two DIFFERENT sequences across B vs C (§262.2 #3!)
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, [ba1_ch[0], ba1_ch[1], {**ba1_ch[2], "seq": sr2}, ba1_ch[3]], msa_ok),
        # 3. RNA paired with COLABFOLD_PROT_MSA_NONEMPTY (§262.2 #3!)
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "COLABFOLD_PROT_MSA_NONEMPTY", "rows": [sr1, sr1]}}),
        # 4. PROT paired with NHMMER_HITS_NONEMPTY
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_P1", hp1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sp1, sp1]}}),
        # 5. Swapped query row
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr2, sr1]}}),
        # 6. Illegal alphabet in RNA homolog row ('W' forbidden in RNA!)
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "W" + sr1[1:]]}}),
        # 7. Illegal lowercase insertion alphabet in RNA ('w' forbidden in RNA!)
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "w" + sr1]}}),
        # 8. Wrong aligned match-column width
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R1", hr1): {"search_status": "NHMMER_HITS_NONEMPTY", "rows": [sr1, "GGG"]}}),
        # 9. RAW_ZERO_HITS with extra rows
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R2", hr2): {"search_status": "RAW_ZERO_HITS", "rows": [sr2, sr2]}}),
        # 10. SEARCH_FAILED cannot masquerade
        lambda: route_multi_entity_msa_strict_v3(manifest_ok, ba1_ch, {**msa_ok, ("E_R2", hr2): {"search_status": "SEARCH_FAILED", "rows": [sr2]}}),
    ]:
        try:
            fn()
        except RuntimeError:
            route_errs += 1
    assert route_errs == 10

    # =========================================================================
    # BLOCK 3: STRICT TOPOLOGY, INDEPENDENTLY FEASIBLE base_raw & VERIFIER v3
    # =========================================================================
    base_raw, meta, bonds, exp_seqs = _build_independently_feasible_synthetic_rnp(lr)
    topo = lr.build_canonical_topology_v3(
        **meta, ccd_bonds_array=bonds, require_terminal_caps=True,
        expected_chain_specs={"A": ("PROT", 4), "B": ("RNA", 2)},
        expected_chain_sequences=exp_seqs,
    )
    # CRITICAL (§262.3): verify `base_raw` is 100% independently FEASIBLE BEFORE ANY LocalRel CALL!
    g_base_raw = lr.verify_full_complex_geometry_v3_fp64(base_raw, topo)
    assert (
        g_base_raw["feasible"] is True
        and g_base_raw["breaks_all_ccd_gt22"] == 0
        and g_base_raw["too_short_ccd_bonds_lt085"] == 0
        and g_base_raw["collapsed_13_pairs_lt15"] == 0
        and g_base_raw["clashes_all_lt15"] == 0
        and g_base_raw["clashes_all_lt20"] == 0
        and g_base_raw["chiral_flips_or_degen_prot"] == 0
        and g_base_raw["chiral_flips_or_degen_rna"] == 0
        and g_base_raw["ring_piercings"] == 0
        and g_base_raw["max_bond_dev_A_unrounded"] < 0.15
    )

    def _idx(ch, rid, an):
        return topo["res_atoms"][(ch, rid)][an]

    c4_i, o4_i, oxt4_i = _idx("A", 4, "C"), _idx("A", 4, "O"), _idx("A", 4, "OXT")
    c_o_ideal = [float(d) for i, j, d in zip(topo["bond_i"], topo["bond_j"], topo["bond_ideal"]) if {int(i), int(j)} == {c4_i, o4_i}][0]
    c_oxt_ideal = [float(d) for i, j, d in zip(topo["bond_i"], topo["bond_j"], topo["bond_ideal"]) if {int(i), int(j)} == {c4_i, oxt4_i}][0]
    assert c_o_ideal == 1.250 and c_oxt_ideal == 1.250

    # Topology rejections: dup reversed edge, bad code 999, missing OXT, gap (1,3), wrong expected_chain_sequences, whitespace chain_id
    topo_errs = 0
    for fn in [
        lambda: lr.build_canonical_topology_v3(**meta, ccd_bonds_array=bonds + [[bonds[0][1], bonds[0][0], 1]]),
        lambda: lr.build_canonical_topology_v3(**meta, ccd_bonds_array=[[bonds[0][0], bonds[0][1], 999]] + bonds[1:]),
        lambda: lr.build_canonical_topology_v3(**{k: [v[i] for i in range(len(v)) if i != oxt4_i] for k, v in meta.items()}, ccd_bonds_array=[], require_terminal_caps=True),
        lambda: lr.build_canonical_topology_v3(meta["chain_ids"], [r + 1 if (c == "B" and r == 2) else r for c, r in zip(meta["chain_ids"], meta["res_ids"])], meta["res_names"], meta["atom_names"], meta["is_prot_atom"], meta["is_rna_atom"], ccd_bonds_array=bonds),
        lambda: lr.build_canonical_topology_v3(**meta, ccd_bonds_array=bonds, expected_chain_sequences={"A": ("PROT", ["ALA", "VAL", "THR", "TYR"]), "B": ("RNA", ["C", "U"])}),
        lambda: lr.build_canonical_topology_v3([c + " " if c == "A" else c for c in meta["chain_ids"]], meta["res_ids"], meta["res_names"], meta["atom_names"], meta["is_prot_atom"], meta["is_rna_atom"], ccd_bonds_array=bonds),
    ]:
        try:
            fn()
        except RuntimeError:
            topo_errs += 1
    assert topo_errs == 6

    # 3A. O/OXT 0.0 A collapse rejected raw & repaired by Stage 1 deterministic OXT re-seed!
    x_oxt_col = base_raw.copy()
    x_oxt_col[oxt4_i] = x_oxt_col[o4_i].copy()
    g_oxt_col = lr.verify_full_complex_geometry_v3_fp64(x_oxt_col, topo)
    assert g_oxt_col["feasible"] is False and g_oxt_col["collapsed_13_pairs_lt15"] >= 1
    x_oxt_col_fix, r_oxt_col_fix = lr.run_blind_localrel_v3_v3_single_slot(x_oxt_col, topo)
    assert r_oxt_col_fix["ok"] is True and r_oxt_col_fix["geom_after"]["feasible"] is True and float(np.linalg.norm(x_oxt_col_fix[oxt4_i] - x_oxt_col_fix[o4_i])) > 1.8

    # 3B. RNA C2', ILE CB, THR CB chiral flips all rejected
    def _mirror_point_across_plane(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
        return p - 2.0 * float(np.dot(p - a, n)) * n

    for mod_pt, tri, key_name in [
        (_idx("B", 1, "O2'"), (_idx("B", 1, "C1'"), _idx("B", 1, "C2'"), _idx("B", 1, "C3'")), "chiral_flips_or_degen_rna"),
        (_idx("A", 2, "CG2"), (_idx("A", 2, "CA"), _idx("A", 2, "CB"), _idx("A", 2, "CG1")), "chiral_flips_or_degen_prot"),
        (_idx("A", 3, "OG1"), (_idx("A", 3, "CA"), _idx("A", 3, "CB"), _idx("A", 3, "CG2")), "chiral_flips_or_degen_prot"),
    ]:
        x_fl = base_raw.copy()
        x_fl[mod_pt] = _mirror_point_across_plane(x_fl[mod_pt], x_fl[tri[0]], x_fl[tri[1]], x_fl[tri[2]])
        g_fl = lr.verify_full_complex_geometry_v3_fp64(x_fl, topo)
        assert g_fl["feasible"] is False and g_fl[key_name] >= 1

    # 3C. Long-bond & boundary ring piercing
    hex_pts = np.array([[1.65 * math.cos(k * math.pi / 3.0), 1.65 * math.sin(k * math.pi / 3.0), 0.0] for k in range(6)], dtype=np.float64)
    def _ring_hit(z0: float, z1: float) -> bool:
        p0 = np.array([0.01, 0.01, z0]); p1 = np.array([0.01, 0.01, z1])
        return any(lr._segment_intersects_triangle_closed(p0, p1, hex_pts[0], hex_pts[i], hex_pts[i + 1]) for i in range(1, 5))
    assert _ring_hit(-1.0, 11.0) is True and _ring_hit(-1e-7, 1.6) is True and _ring_hit(-0.5, 1.1) is True and _ring_hit(0.2, 1.6) is False
    x_lpierce = base_raw.copy()
    tyr_ring_idxs = [_idx("A", 4, nm) for nm in ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")]
    tyr_ctr = x_lpierce[tyr_ring_idxs].mean(axis=0)
    tyr_n = np.cross(x_lpierce[tyr_ring_idxs[1]] - x_lpierce[tyr_ring_idxs[0]], x_lpierce[tyr_ring_idxs[2]] - x_lpierce[tyr_ring_idxs[0]])
    tyr_n /= np.linalg.norm(tyr_n)
    x_lpierce[_idx("B", 2, "O4")] = tyr_ctr - 1.0 * tyr_n
    x_lpierce[_idx("B", 2, "C4")] = tyr_ctr + 11.0 * tyr_n
    assert lr.verify_full_complex_geometry_v3_fp64(x_lpierce, topo)["ring_piercings"] >= 1

    # =========================================================================
    # BLOCK 4: LOCALREL v3 v3 VERLET-SKIN COVERAGE, 1-3 WALL & EQUIVARIANCE
    # =========================================================================
    b_mask = np.array([c == "B" for c in meta["chain_ids"]], dtype=bool)
    b2_mask = np.array([(c == "B" and r == 2) for c, r in zip(meta["chain_ids"], meta["res_ids"])], dtype=bool)

    # 4A. EXACT CODEX #1 §262.3 COUNTEREXAMPLE (4.21 A inverted A:1 O & B:2 O2' across shifted B chain!):
    #     Step-by-step exact audit proves ZERO missed pairs <= 2.35 A across all 320 steps AND 0.0 A
    #     diff vs `refresh_every=1`!
    x_nb_attack = base_raw.copy()
    x_nb_attack[b_mask] += np.array([0.0, 25.0, 0.0])
    i_c = _idx("A", 1, "C"); i_o = _idx("A", 1, "O")
    i_c2 = _idx("B", 2, "C2'"); i_o2 = _idx("B", 2, "O2'")
    mid = 0.5 * (x_nb_attack[i_c] + x_nb_attack[i_c2])
    u_ax = x_nb_attack[i_c2] - x_nb_attack[i_c]; u_ax /= np.linalg.norm(u_ax)
    # Put A:1 O on the B:2 side and B:2 O2' on the A:1 side separated by 4.21 A so bonds pull them straight into each other!
    x_nb_attack[i_o] = mid + 2.105 * u_ax
    x_nb_attack[i_o2] = mid - 2.105 * u_ax
    assert abs(float(np.linalg.norm(x_nb_attack[i_o] - x_nb_attack[i_o2])) - 4.21) < 1e-12

    missed_lt235_steps = 0
    excl = topo["excl_12_13"]
    def _audit_step_nb(st: int, x_cur: np.ndarray, nb_i: np.ndarray, nb_j: np.ndarray) -> None:
        nonlocal missed_lt235_steps
        nb_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(nb_i.tolist(), nb_j.tolist())}
        true_235 = cKDTree(x_cur).query_pairs(2.35, output_type="ndarray")
        for ia, ib in true_235:
            p = (min(int(ia), int(ib)), max(int(ia), int(ib)))
            if p not in excl and p not in nb_set:
                missed_lt235_steps += 1

    x_nb_v3, rep_nb_v3 = lr.run_blind_localrel_v3_v3_single_slot(x_nb_attack, topo, refresh_every=32, step_observer=_audit_step_nb)
    x_nb_every1, rep_nb_every1 = lr.run_blind_localrel_v3_v3_single_slot(x_nb_attack, topo, refresh_every=1)
    nb_vs_every1_max_diff = float(np.max(np.linalg.norm(x_nb_v3 - x_nb_every1, axis=-1)))
    assert missed_lt235_steps == 0 and nb_vs_every1_max_diff == 0.0 and rep_nb_v3["stage2_nb_rebuilds"] > 10

    # 4B. Universal 1-3 hard wall covers pairs starting > 3.6 A (never dropped from non-collapse repulsion!)
    x_13_gt36 = base_raw.copy()
    # Pull A:1 O away so d(CA-O) > 4.0 A (> 3.6 A!), verify it repairs cleanly with collapsed_13 == 0!
    x_13_gt36[i_o] = x_13_gt36[i_c] + np.array([0.0, 5.0, 0.0])
    assert float(np.linalg.norm(x_13_gt36[_idx("A", 1, "CA")] - x_13_gt36[i_o])) > 4.0
    _, rep_13_gt36 = lr.run_blind_localrel_v3_v3_single_slot(x_13_gt36, topo)
    assert rep_13_gt36["ok"] is True and rep_13_gt36["geom_after"]["feasible"] is True and rep_13_gt36["geom_after"]["collapsed_13_pairs_lt15"] == 0

    # 4C. Multi-defect + non-boundary SE(3) (< 1e-8 A) + arbitrary permutation (0.0 A) + unrounded 0.2500004 + anchor bounds + null empty drift + RR clash
    x_def = base_raw.copy()
    x_def[o4_i] = base_raw[c4_i] + np.array([35.0, -20.0, 20.0])
    x_def[_idx("B", 1, "P")] = base_raw[_idx("B", 1, "O5'")] + np.array([25.0, 30.0, -15.0])
    for nm, dv in (("OP1", [3.5, 2.0, 1.0]), ("OP2", [-3.0, 4.0, -1.5]), ("OP3", [1.0, -4.5, 2.5])):
        x_def[_idx("B", 1, nm)] = x_def[_idx("B", 1, "P")] + np.array(dv)
    v_pr = base_raw[_idx("A", 1, "CB")] - base_raw[_idx("B", 1, "O2'")]
    x_def[b_mask] += v_pr - 0.85 * (v_pr / np.linalg.norm(v_pr))
    x_def[b2_mask] += np.array([0.0, 0.0, 5.5])
    x_fix, rep_fix = lr.run_blind_localrel_v3_v3_single_slot(x_def, topo)
    assert rep_fix["ok"] is True and rep_fix["geom_after"]["feasible"] is True and rep_fix["stage1"]["stage1_reseed_rms_disp_A"] > 0.0

    axis = np.array([1.0, 2.0, -3.0], dtype=np.float64); axis /= np.linalg.norm(axis)
    ang = 1.234567
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
    R = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    t_vec = np.array([13.7, -42.3, 88.1], dtype=np.float64)
    x_rot_fix, rep_rot = lr.run_blind_localrel_v3_v3_single_slot(x_def @ R.T + t_vec, topo)
    se3_err = float(np.max(np.linalg.norm(x_rot_fix - (x_fix @ R.T + t_vec), axis=-1)))
    assert rep_rot["ok"] is True and se3_err < 1e-8

    perm = np.random.default_rng(20261230).permutation(topo["n_atoms"])
    inv_perm = np.argsort(perm)
    old_to_new = {int(old_i): int(new_i) for new_i, old_i in enumerate(perm)}
    bonds_perm = [[old_to_new[b[0]], old_to_new[b[1]], b[2]] for b in bonds]
    topo_perm = lr.build_canonical_topology_v3(**{k: [v[i] for i in perm] for k, v in meta.items()}, ccd_bonds_array=bonds_perm, expected_chain_sequences=exp_seqs)
    assert topo_perm["topology_sha256"] == topo["topology_sha256"]
    x_perm_fix, rep_perm = lr.run_blind_localrel_v3_v3_single_slot(x_def[perm], topo_perm)
    perm_err = float(np.max(np.linalg.norm(x_perm_fix[inv_perm] - x_fix, axis=-1)))
    assert rep_perm["ok"] is True and perm_err == 0.0

    x_trig = base_raw.copy()
    u_cb = x_trig[_idx("A", 1, "CB")] - x_trig[_idx("A", 1, "CA")]; u_cb /= np.linalg.norm(u_cb)
    x_trig[_idx("A", 1, "CB")] = x_trig[_idx("A", 1, "CA")] + (1.530 + 0.2500004) * u_cb
    _, rep_trig = lr.run_blind_localrel_v3_v3_single_slot(x_trig, topo)
    assert rep_trig["stage2_triggered"] is True

    x_far_b = base_raw.copy(); x_far_b[b_mask] += np.array([0.0, -50.0, 0.0])
    _, rep_far = lr.run_blind_localrel_v3_v3_single_slot(x_far_b, topo)
    assert rep_far["iface_dist_drift"]["n_iface_pairs_lt12A"] == 0 and rep_far["iface_dist_drift"]["max_abs_drift_A"] is None

    anchor_range_errs = 0
    for d_bad in (0.95, 1.70):
        x_ba = base_raw.copy()
        u_oxt = x_ba[oxt4_i] - x_ba[c4_i]; u_oxt /= np.linalg.norm(u_oxt)
        x_ba[oxt4_i] = x_ba[c4_i] + d_bad * u_oxt
        x_ba[o4_i] = x_ba[c4_i] + np.array([30.0, 0.0, 0.0])
        _, r_ba = lr.run_blind_localrel_v3_v3_single_slot(x_ba, topo)
        if r_ba["ok"] is False and "ANCHOR_O_OUT_OF_RANGE" in r_ba["status"]:
            anchor_range_errs += 1
    assert anchor_range_errs == 2

    # Separate ok=True + STILL_INFEASIBLE (max_steps=1 on giant break) vs ok=False (double-bad O/OXT)!
    x_double_bad = base_raw.copy()
    x_double_bad[o4_i] += np.array([20.0, 0.0, 0.0]); x_double_bad[oxt4_i] += np.array([-20.0, 0.0, 0.0])
    _, rep_db = lr.run_blind_localrel_v3_v3_single_slot(x_double_bad, topo)
    assert rep_db["ok"] is False and "BOTH_CTERM_OXYGENS_BROKEN" in rep_db["status"]
    _, rep_infeas = lr.run_blind_localrel_v3_v3_single_slot(x_def, topo, max_steps=1)
    assert rep_infeas["ok"] is True and rep_infeas["status"] == "LOCALREL_COMPLETED_STILL_INFEASIBLE" and rep_infeas["geom_after"]["feasible"] is False

    x_rr = base_raw.copy()
    v_rr = x_rr[_idx("B", 1, "N4")] - x_rr[_idx("B", 2, "O4")]
    x_rr[b2_mask] += v_rr - 0.90 * (v_rr / np.linalg.norm(v_rr))
    g_rr0 = lr.verify_full_complex_geometry_v3_fp64(x_rr, topo)
    _, rep_rr = lr.run_blind_localrel_v3_v3_single_slot(x_rr, topo)
    assert g_rr0["clashes_rr_lt15"] >= 10 and rep_rr["ok"] is True and rep_rr["geom_after"]["feasible"] is True

    # =========================================================================
    # BLOCK 5: STRICT UPFRONT VALIDATION & EXACT RATIONAL ALARM STABILITY (§262.4)
    # =========================================================================
    c9 = exact_9cell_binary_contrast_v3([(0, 1, Fraction(1, 2)), (0, None, Fraction(1, 2))])
    assert c9["D"] == "1/2" and c9["A"] == "1/2" and c9["A_over_D"] == "1" and c9["exact_admissible_range"] == ["1/2", "1"]
    assert exact_9cell_binary_contrast_v3([])["status"] == "NO_ESTIMAND"

    c4 = exact_4arm_interaction_v3([(1, 0, None, 1, Fraction(1))])
    assert c4["D_all4"] == "0" and c4["I_hat_cond_B_over_D4"] == "UNDEFINED_ZERO_DENOMINATOR" and c4["exact_full_cohort_range"] == ["1", "2"]

    # 5B. Full upfront validation rejections across R1/R2, 9-cell, 4-arm, 7-state, R3, R4 (Codex #1 §262.4!)
    stat_bad_caught = 0
    for fn in [
        lambda: eval_r1_or_r2_alarm_v3([(1, float("nan"))]),
        lambda: eval_r1_or_r2_alarm_v3([(1, float("inf"))]),
        lambda: eval_r1_or_r2_alarm_v3([(1, 1.1)]),
        lambda: eval_r1_or_r2_alarm_v3([(1, False)]),
        lambda: eval_r1_or_r2_alarm_v3([(1, 0), (1, float("nan"))]),  # MUST validate BEFORE early TRIGGERED exit!
        lambda: exact_9cell_binary_contrast_v3([(True, 0, Fraction(1))]),
        lambda: exact_9cell_binary_contrast_v3([(0, 1, Fraction(2)), (0, 0, Fraction(-1))]),
        lambda: exact_4arm_interaction_v3([(1, 0, False, 1, Fraction(1))]),
        lambda: classify_7state_per_set_v3(n_returned_geom_eval=6, feasible_indices=[], raw_rank_scores_by_idx={}, selected_complete_pr_dockq=None),
        lambda: classify_7state_per_set_v3(n_returned_geom_eval=5, feasible_indices=[5], raw_rank_scores_by_idx={5: 0.7}, selected_complete_pr_dockq=0.8),
        lambda: classify_7state_per_set_v3(n_returned_geom_eval=5, feasible_indices=[0, 0], raw_rank_scores_by_idx={0: 0.7}, selected_complete_pr_dockq=0.8),
        lambda: classify_7state_per_set_v3(n_returned_geom_eval=5, feasible_indices=[0], raw_rank_scores_by_idx={0: 0.7}, selected_complete_pr_dockq=1.2),
        lambda: classify_7state_per_set_v3(n_returned_geom_eval=5, feasible_indices=[0], raw_rank_scores_by_idx={0: 0.7}, selected_complete_pr_dockq=float("nan")),
        lambda: eval_r4_cohort_alarm_v3([[0.0] * 10, [0.1] * 10], [Fraction(2), Fraction(-1)]),
        lambda: eval_r3_target_alarm_v3([float("nan")] + [0.0] * 9),
        lambda: eval_r3_target_alarm_v3([1.1] + [0.0] * 9),
        lambda: eval_r3_target_alarm_v3([True] + [0.0] * 9),
    ]:
        try:
            fn()
        except RuntimeError:
            stat_bad_caught += 1
    assert stat_bad_caught == 17

    # 5C. Codex #1 §262.4 exact order & rational-weight threshold stability counterexamples!
    r3_ord_a = eval_r3_target_alarm_v3([-1.0, 1.0, -0.1, -0.1] + [0.0] * 6)
    r3_ord_b = eval_r3_target_alarm_v3([-1.0, -0.1, 1.0, -0.1] + [0.0] * 6)
    assert r3_ord_a["verdict"] == "DETERMINABLY_NOT_TRIGGERED" and r3_ord_b["verdict"] == "DETERMINABLY_NOT_TRIGGERED"
    assert r3_ord_a["admissible_10slot_range_fp64"] == [-0.02, -0.02] and r3_ord_b["admissible_10slot_range_fp64"] == [-0.02, -0.02]

    r4_exact_tie = eval_r4_cohort_alarm_v3([[0.5] * 10, [-0.5] * 10, [-0.03] * 10], [Fraction(1, 3)] * 3)
    assert r4_exact_tie["verdict"] == "DETERMINABLY_NOT_TRIGGERED" and r4_exact_tie["admissible_cohort_range_fp64"] == [-0.01, -0.01]

    # Strict threshold separation around -0.020 (zero ad-hoc epsilon!) + k=0 + CE vs TE + N=0
    assert eval_r3_target_alarm_v3([-0.02000001] * 10)["verdict"] == "TRIGGERED"
    assert eval_r3_target_alarm_v3([-0.01999999] * 10)["verdict"] == "DETERMINABLY_NOT_TRIGGERED"
    r3_k0 = eval_r3_target_alarm_v3([None] * 10)
    assert r3_k0["common_valid_mean"] == "UNDEFINED_ZERO_DENOMINATOR" and r3_k0["verdict"] == "INDETERMINATE_DUE_TO_MISSINGNESS"
    assert eval_r1_or_r2_alarm_v3([]) == "NO_ESTIMAND" and eval_r4_cohort_alarm_v3([], []) == {"verdict": "NO_ESTIMAND"}
    r4_ce = eval_r4_cohort_alarm_v3([[-0.024] * 10, [0.0] * 10, [0.0] * 10], [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)])
    r4_te = eval_r4_cohort_alarm_v3([[-0.024] * 10, [0.0] * 10, [0.0] * 10], [Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)])
    assert r4_ce["verdict"] == "TRIGGERED" and r4_te["verdict"] == "DETERMINABLY_NOT_TRIGGERED"

    # 5D. End-to-end 2-set slot selection (tie-break smallest index) + Kleene-3 conjunction check
    u_set = select_top1_and_classify_set_v3({
        0: {"geom_feasible": True, "raw_rank_score": 0.80, "complete_pr_dockq": 0.40},
        1: {"geom_feasible": True, "raw_rank_score": 0.80, "complete_pr_dockq": 0.10},  # tied score -> slot 0 wins!
        2: {"geom_feasible": False, "raw_rank_score": 0.99, "complete_pr_dockq": 0.05},
        3: {"geom_feasible": False, "raw_rank_score": 0.50, "complete_pr_dockq": 0.05},
        4: {"geom_feasible": False, "raw_rank_score": 0.40, "complete_pr_dockq": 0.05},
    })
    v_set = select_top1_and_classify_set_v3({i: {"geom_feasible": False, "raw_rank_score": 0.5, "complete_pr_dockq": None} for i in range(5)})
    assert u_set["selected_slot"] == 0 and u_set["Y_set"] == 1 and v_set["disposition"] == "NO_SOLUTION_ALL_5_INFEASIBLE"
    assert kleene3_and(u_set["Y_set"], v_set["Y_set"]) == 0 and kleene3_and(1, None) is None and kleene3_and(0, None) == 0

    return {
        "schema": "phase5_card6_gate0_zero_data_contracts_and_localrel_v3",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "localrel_v3_v3_py_sha256": _sha256_file(LOCALREL_V3_V3_PATH),
        "ideal_ccd_table_sha256": lr.ideal_ccd_table_sha256(),
        "synthetic_topology_sha256": topo["topology_sha256"],
        "block1_sampling_and_entity_table": {
            "ws_type_attack_rejected": ws_caught,
            "ba1_2025_excluded_total_len": ev_2025["total_ba1_len"],
            "missing_seq_equiv_status": ev_unseq["status"],
            "same_rna_perm_budget_240_excluded": ev_same_rna["perm_budget"],
            "diff_rna_perm_budget_120_eligible": ev_diff_rna["perm_budget"],
            "codex1_6ent_629_631_order_invariant": True,
            "graph_negative_controls_caught": graph_errs,
        },
        "block2_independent_manifest_routing": {
            "routed_tokens": rt["token_to_asym_len"],
            "negative_controls_caught": route_errs,
        },
        "block3_topology_and_verifier_v3": {
            "base_raw_independently_feasible_before_localrel": g_base_raw["feasible"],
            "base_raw_collapsed_13": g_base_raw["collapsed_13_pairs_lt15"],
            "base_raw_clashes_lt20": g_base_raw["clashes_all_lt20"],
            "cterm_carboxylate_ideal_A": [c_o_ideal, c_oxt_ideal],
            "topo_negative_controls_caught": topo_errs,
            "oxt_collapse_raw_rejected_lrel_repaired": True,
            "chiral_c2_ile_thr_flips_all_rejected": True,
            "long_and_boundary_ring_piercing_caught": True,
        },
        "block4_localrel_v3_v3": {
            "codex1_421A_missed_lt235_pairs_all_320_steps": missed_lt235_steps,
            "codex1_421A_max_diff_vs_refresh_every_1_A": nb_vs_every1_max_diff,
            "codex1_421A_verlet_rebuilds": rep_nb_v3["stage2_nb_rebuilds"],
            "universal_13_gt36_repaired_feasible": rep_13_gt36["geom_after"]["feasible"],
            "non_boundary_se3_max_err_A": round(se3_err, 12),
            "permutation_max_err_A": round(perm_err, 12),
            "unrounded_02500004_triggered": rep_trig["stage2_triggered"],
            "anchor_bounds_095_170_caught": anchor_range_errs,
            "empty_iface_drift_is_null": rep_far["iface_dist_drift"]["max_abs_drift_A"] is None,
            "ok_false_vs_ok_true_infeasible_distinguished": True,
            "severe_rr_clashes_before_after": [g_rr0["clashes_rr_lt15"], rep_rr["geom_after"]["clashes_rr_lt15"]],
        },
        "block5_statistics_and_exact_rational_alarms": {
            "upfront_bad_input_rejections_caught": stat_bad_caught,
            "codex1_r3_order_invariant_fp64": [r3_ord_a["admissible_10slot_range_fp64"][0], r3_ord_b["admissible_10slot_range_fp64"][0]],
            "codex1_r3_verdicts": [r3_ord_a["verdict"], r3_ord_b["verdict"]],
            "codex1_r4_equal3_exact_tie_fp64": r4_exact_tie["admissible_cohort_range_fp64"][0],
            "codex1_r4_equal3_verdict": r4_exact_tie["verdict"],
            "r4_ce_vs_te_separated": [r4_ce["verdict"], r4_te["verdict"]],
            "two_set_tiebreak_and_kleene3_verified": True,
        },
        "ALL_GATE0_V3_CONTRACTS_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_all_gate0_v3_tests()
    out_path = out_dir / "card6_gate0_zero_data_contracts_and_localrel_v3_nobody.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"ALL_GATE0_V3_CONTRACTS_PASS": res["ALL_GATE0_V3_CONTRACTS_PASS"], "out_path": str(out_path), "sha256": _sha256_file(out_path)}, indent=2))


if __name__ == "__main__":
    main()
