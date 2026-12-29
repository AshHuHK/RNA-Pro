#!/usr/bin/env python3
"""Phase 5 Card #5 C5-0C Offline Mock-API Cohort, Clustering & Statistical Estimand Self-Test v2.

Supersedes v1 (f7b49e91, preserved untouched) by closing EVERY Codex #1 §194.3 and Codex #2 §120
finding:
- M1: Duplicates across pages & revision conflicts FAIL CLOSED (duplicates never offset missing
      records); records BOTH raw response-byte SHA-256 and canonical re-serialized SHA-256;
      aligns discovery fields strictly with Pre-Lock + two-pass observed ID/version consistency.
- M2: Strict ba1_assembly_id=='1', strict non-bool int counts, strict int TaxIDs, unique entity IDs,
      recursive type/key whitelist (rejects nested dicts/forbidden keys anywhere!), layered
      transport vs derived tables, full symmetric alias-closure exposure isolation (never ENROLLED!),
      and isolated EXPOSURE_COVERAGE_UNKNOWN.
- M3: Rejects duplicate pdb_ids before clustering, asserts unique IDs & sum(weights)==1, tests
      mock MMseqs2 3-gate boundaries (id>=30%, cov_a/b>=80%, E<=1e-3), RNA 80% bidirectional
      coverage, FAMILY_UNKNOWN, and historical bridge edges.
- M4: Full 9-cell (00,01,10,11,0?,1?,?0,?1,??) counts + original weights; separates D, A (observed
      contribution), A/D (conditional mean), and missingness admissible range; NO_ESTIMAND for G=0;
      G=1 marker; wholly-missing cluster weight retention; leave-one-cluster-out with SPANS_ZERO;
      Kleene 3-valued dual-set conjunction truth table; exact rational verification of ALL Codex #2
      §118 + §120 counterexamples (including 2-cluster A=3/8, D=5/8, A/D=3/5 vs [0, 3/8]!).

Strictly offline, zero-network, zero-GPU, zero-real-data, nobody (65534:65534).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import socket
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# === PRE-IMPORT HARD GUARDS ===
if not __debug__:
    raise RuntimeError("CARD5_MOCK_0C_V2_ASSERTION_FAILED: Running with python -O is forbidden")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("CARD5_MOCK_0C_V2_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be empty string ''")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_MOCK_0C_V2")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_MOCK_0C_V2")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

DISCOVERY_ALLOWED_KEYS: Set[str] = {"canonical_pdb_id", "initial_release_utc", "status"}
TRANSPORT_DETAIL_ALLOWED_KEYS: Set[str] = {
    "canonical_pdb_id", "obsolete_aliases", "initial_release_utc", "latest_revision_utc",
    "revision_version", "status", "exp_method", "ba1_assembly_id", "entities", "taxonomy_lineage_version",
}
TRANSPORT_ENTITY_ALLOWED_KEYS: Set[str] = {
    "entity_id", "polymer_type", "full_seq", "canonical_seq",
    "ba1_copy_count", "asym_chain_count", "ncbi_taxids", "is_synthetic_or_chimeric",
}
DERIVED_ENTITY_ALLOWED_KEYS: Set[str] = {"entity_id", "is_viral_flags", "rfam_families"}
FORBIDDEN_ANYWHERE_KEYS: Set[str] = {
    "coordinates", "coords", "transform_matrix", "symmetry_matrices",
    "modeled_residue_mask", "resolved_residues", "contacts", "interfaces",
    "title", "abstract", "emdb_map", "density", "templates", "mutations",
}
ALLOWED_CANONICAL_AA: Set[str] = set("ACDEFGHIKLMNPQRSTVWY")
ALLOWED_CANONICAL_RNA: Set[str] = set("ACGU")


def _strict_int(v: Any, name: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError(f"STRICT_INT_REQUIRED_{name}")
    return v


def _check_recursive_primitives(obj: Any, allowed_dict_keys: Optional[Set[str]] = None, path: str = "root") -> None:
    """Recursively reject forbidden keys anywhere AND reject unexpected nested dict/object types."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"NON_STR_KEY_AT_{path}")
            if k in FORBIDDEN_ANYWHERE_KEYS:
                raise ValueError(f"FORBIDDEN_KEY_{k}_AT_{path}")
            if allowed_dict_keys is not None and k not in allowed_dict_keys:
                raise ValueError(f"UNKNOWN_KEY_{k}_AT_{path}")
            _check_recursive_primitives(v, None, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, dict) and path != "root.entities":
                raise ValueError(f"FORBIDDEN_NESTED_OBJECT_AT_{path}[{idx}]")
            _check_recursive_primitives(item, None, f"{path}[{idx}]")
    elif not isinstance(obj, (str, int, float, bool, type(None))):
        raise ValueError(f"FORBIDDEN_TYPE_AT_{path}")


# =============================================================================
# M1: Two-Pass Observed-Consistency Paginated Discovery (Closes §194.3 M1)
# =============================================================================
def fetch_discovery_single_pass(
    mock_fetch_raw_page: Callable[[int, int], Tuple[int, bytes]],
    page_size: int,
    proxy_url: Optional[str],
    t_start_utc: str,
    t_end_utc: str,
) -> Dict[str, Any]:
    if proxy_url != "http://127.0.0.1:7890":
        raise RuntimeError("PROXY_UNAVAILABLE_OR_INVALID")

    page_idx = 0
    expected_total: Optional[int] = None
    all_rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    page_audit: List[Dict[str, Any]] = []

    while True:
        http_status, raw_bytes = mock_fetch_raw_page(page_idx, page_size)
        if http_status != 200:
            raise RuntimeError(f"HTTP_ERROR_STATUS_{http_status}")
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        resp = json.loads(raw_bytes.decode("utf-8"))
        canon_sha = hashlib.sha256(json.dumps(resp, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

        if "total_count" not in resp or "records" not in resp or not isinstance(resp["records"], list):
            raise ValueError("DISCOVERY_SCHEMA_MISSING_REQUIRED_KEY")
        tot = _strict_int(resp["total_count"], "total_count")
        if expected_total is None:
            expected_total = tot
        elif tot != expected_total:
            raise RuntimeError("INCOMPLETE_SNAPSHOT_TOTAL_DRIFT")

        recs = resp["records"]
        page_audit.append({"page": page_idx, "n_records": len(recs), "raw_bytes_sha256": raw_sha, "canonical_sha256": canon_sha})
        if len(recs) == 0:
            break

        for r in recs:
            if not isinstance(r, dict) or set(r.keys()) != DISCOVERY_ALLOWED_KEYS:
                raise ValueError("DISCOVERY_RECORD_SCHEMA_MISMATCH")
            _check_recursive_primitives(r, DISCOVERY_ALLOWED_KEYS, "discovery")
            cid = str(r["canonical_pdb_id"])
            if cid in seen_ids:
                raise RuntimeError(f"DUPLICATE_ENTRY_ACROSS_PAGES_{cid}")
            seen_ids.add(cid)
            all_rows.append(r)

        if len(recs) < page_size:
            break
        page_idx += 1
        if page_idx > 1000:
            raise RuntimeError("PAGINATION_LOOP_GUARD")

    if expected_total is not None and len(all_rows) != expected_total:
        raise RuntimeError("MISSING_PAGE_OR_COUNT_MISMATCH")

    sort_keys = [(r["initial_release_utc"], r["canonical_pdb_id"]) for r in all_rows]
    if sort_keys != sorted(sort_keys):
        raise RuntimeError("PAGE_ORDER_INSTABILITY")

    in_window = [r for r in all_rows if t_start_utc <= r["initial_release_utc"] < t_end_utc]
    return {"total_reported": expected_total, "records": in_window, "page_audit": page_audit}


def fetch_discovery_two_pass_consistent(
    pass1_fn: Callable[[int, int], Tuple[int, bytes]],
    pass2_fn: Callable[[int, int], Tuple[int, bytes]],
    page_size: int,
    proxy_url: Optional[str],
    t_start_utc: str,
    t_end_utc: str,
) -> Dict[str, Any]:
    """Observed two-pass consistency check (explicitly NOT a server-guaranteed transactional snapshot)."""
    p1 = fetch_discovery_single_pass(pass1_fn, page_size, proxy_url, t_start_utc, t_end_utc)
    p2 = fetch_discovery_single_pass(pass2_fn, page_size, proxy_url, t_start_utc, t_end_utc)
    if p1["records"] != p2["records"]:
        raise RuntimeError("TWO_PASS_OBSERVED_INCONSISTENCY")
    return {
        "consistency_mode": "TWO_PASS_OBSERVED_CONSISTENCY_ONLY",
        "in_window_count": len(p1["records"]),
        "pass1_pages": p1["page_audit"],
        "pass2_pages": p2["page_audit"],
        "records": p1["records"],
    }


# =============================================================================
# M2: Layered Transport + Derived Audit & Full Alias-Closure Exposure Isolation
# =============================================================================
def audit_transport_and_derived_entry(
    transport_rec: Dict[str, Any],
    derived_entities: Sequence[Dict[str, Any]],
    expected_rev_version: str,
    exposure_closure_ids: Set[str],
    exposure_coverage_known: bool,
    exposed_composition_sigs: Set[str],
    max_ba1_residues: int = 1024,
) -> Dict[str, Any]:
    if not isinstance(transport_rec, dict) or set(transport_rec.keys()) != TRANSPORT_DETAIL_ALLOWED_KEYS:
        raise ValueError("TRANSPORT_DETAIL_SCHEMA_MISMATCH")
    _check_recursive_primitives(transport_rec, TRANSPORT_DETAIL_ALLOWED_KEYS, "root")

    cid = str(transport_rec["canonical_pdb_id"])
    if str(transport_rec["revision_version"]) != expected_rev_version:
        return {"pdb_id": cid, "decision": "EXCLUDED_REVISION_DRIFT"}
    if str(transport_rec["status"]) != "ACTIVE":
        return {"pdb_id": cid, "decision": "EXCLUDED_OBSOLETE_OR_INACTIVE"}
    if str(transport_rec["ba1_assembly_id"]) != "1":
        return {"pdb_id": cid, "decision": "EXCLUDED_NOT_BA1"}

    # Symmetric alias closure check: (entry_id U entry_aliases) intersect exposure_closure_ids
    raw_aliases = transport_rec["obsolete_aliases"]
    if not isinstance(raw_aliases, list) or not all(isinstance(a, str) for a in raw_aliases):
        raise ValueError("INVALID_OBSOLETE_ALIASES")
    entry_id_closure = {cid}.union(raw_aliases)
    if entry_id_closure.intersection(exposure_closure_ids):
        return {"pdb_id": cid, "decision": "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS"}
    if not exposure_coverage_known:
        return {"pdb_id": cid, "decision": "ISOLATED_EXPOSURE_UNKNOWN"}

    # Map derived entity annotations strictly by entity_id with recursive whitelist check
    derived_map: Dict[str, Dict[str, Any]] = {}
    for d_ent in derived_entities:
        if not isinstance(d_ent, dict) or set(d_ent.keys()) != DERIVED_ENTITY_ALLOWED_KEYS:
            raise ValueError("DERIVED_ENTITY_SCHEMA_MISMATCH")
        _check_recursive_primitives(d_ent, DERIVED_ENTITY_ALLOWED_KEYS, "derived")
        eid = str(d_ent["entity_id"])
        if eid in derived_map:
            raise ValueError(f"DUPLICATE_DERIVED_ENTITY_{eid}")
        if not isinstance(d_ent["rfam_families"], list) or not all(isinstance(x, str) for x in d_ent["rfam_families"]):
            raise ValueError("INVALID_RFAM_FAMILIES_TYPE")
        derived_map[eid] = d_ent

    entities = transport_rec["entities"]
    if not isinstance(entities, list) or len(entities) == 0:
        return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_EMPTY_ENTITIES"}

    seen_eids: Set[str] = set()
    poly_types: Set[str] = set()
    total_ba1_len = 0
    multiset_sig: List[Tuple[str, str, int]] = []
    prot_seqs: List[str] = []
    rna_seqs: List[str] = []
    rfam_fams: Set[str] = set()

    for ent in entities:
        if not isinstance(ent, dict) or set(ent.keys()) != TRANSPORT_ENTITY_ALLOWED_KEYS:
            raise ValueError("TRANSPORT_ENTITY_SCHEMA_MISMATCH")
        _check_recursive_primitives(ent, TRANSPORT_ENTITY_ALLOWED_KEYS, "entity")
        eid = str(ent["entity_id"])
        if eid in seen_eids:
            raise ValueError(f"DUPLICATE_ENTITY_ID_{eid}")
        seen_eids.add(eid)

        ba1_copies = _strict_int(ent["ba1_copy_count"], "ba1_copy_count")
        _strict_int(ent["asym_chain_count"], "asym_chain_count")
        if ba1_copies < 0:
            raise ValueError("NEGATIVE_BA1_COPY_COUNT")
        if ba1_copies == 0:
            continue

        pt = str(ent["polymer_type"])
        poly_types.add(pt)
        if pt not in ("proteinChain", "rnaSequence"):
            return {"pdb_id": cid, "decision": f"EXCLUDED_FORBIDDEN_POLYMER_{pt}"}

        full_seq = str(ent["full_seq"])
        can_seq = str(ent["canonical_seq"])
        if len(full_seq) == 0 or full_seq != can_seq:
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_SEQ_MISMATCH"}
        allowed_alpha = ALLOWED_CANONICAL_AA if pt == "proteinChain" else ALLOWED_CANONICAL_RNA
        if not set(can_seq).issubset(allowed_alpha):
            return {"pdb_id": cid, "decision": "EXCLUDED_NONCANONICAL_OR_AMBIGUOUS_SEQ"}

        if not isinstance(ent["is_synthetic_or_chimeric"], bool):
            raise ValueError("INVALID_SYNTHETIC_FLAG")
        if ent["is_synthetic_or_chimeric"]:
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_SYNTHETIC_OR_CHIMERIC"}

        taxids = ent["ncbi_taxids"]
        if not isinstance(taxids, list) or len(taxids) == 0 or any((not isinstance(t, int) or isinstance(t, bool) or t <= 0) for t in taxids):
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_TAXONOMY"}

        if eid not in derived_map:
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_MISSING_DERIVED"}
        vflags = derived_map[eid]["is_viral_flags"]
        if not isinstance(vflags, list) or len(vflags) != len(taxids):
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_VIRAL_LENGTH"}
        if any(v is None or not isinstance(v, bool) for v in vflags):
            return {"pdb_id": cid, "decision": "ELIGIBILITY_UNKNOWN_VIRAL_STATUS"}
        if any(v is True for v in vflags):
            return {"pdb_id": cid, "decision": "EXCLUDED_VIRAL"}

        total_ba1_len += len(full_seq) * ba1_copies
        seq_sha = hashlib.sha256(can_seq.encode("utf-8")).hexdigest()
        multiset_sig.append((pt, seq_sha, ba1_copies))
        if pt == "proteinChain":
            prot_seqs.append(can_seq)
        else:
            rna_seqs.append(can_seq)
        for rf in derived_map[eid]["rfam_families"]:
            if rf:
                rfam_fams.add(rf)

    if poly_types != {"proteinChain", "rnaSequence"}:
        return {"pdb_id": cid, "decision": "EXCLUDED_NOT_PROTEIN_PLUS_RNA"}
    if total_ba1_len > max_ba1_residues:
        return {"pdb_id": cid, "decision": "EXCLUDED_BA1_LEN_EXCEEDS_1024", "total_ba1_len": total_ba1_len}

    multiset_sig.sort()
    comp_sig = hashlib.sha256(json.dumps(multiset_sig, separators=(",", ":")).encode("utf-8")).hexdigest()
    if comp_sig in exposed_composition_sigs:
        return {"pdb_id": cid, "decision": "EXCLUDED_EXPOSED_EXACT_COMPOSITION_DERIVED"}

    return {
        "pdb_id": cid,
        "decision": "ENROLLED",
        "initial_release_utc": str(transport_rec["initial_release_utc"]),
        "exposure_status": "NOT_DETECTED_IN_AUDITED_EXPOSURE_LEDGER",
        "total_ba1_len": total_ba1_len,
        "composition_sig_sha256": comp_sig,
        "prot_seqs": sorted(prot_seqs),
        "rna_seqs": sorted(rna_seqs),
        "rfam_families": sorted(rfam_fams),
        "rfam_status": "KNOWN" if len(rfam_fams) > 0 else "FAMILY_UNKNOWN",
    }


# =============================================================================
# M3: Mock MMseqs2 3-Gate + RNA 80% Global Cov + Historical Bridge Clustering
# =============================================================================
def nw_global_identity_and_cov(seq_a: str, seq_b: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> Tuple[float, float, float]:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0.0, 0.0, 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    tb = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i * gap; tb[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j * gap; tb[0][j] = 2
    for i in range(1, m + 1):
        ca = seq_a[i - 1]
        for j in range(1, n + 1):
            d_s = dp[i - 1][j - 1] + (match if ca == seq_b[j - 1] else mismatch)
            u_s = dp[i - 1][j] + gap
            l_s = dp[i][j - 1] + gap
            best, db = d_s, 0
            if u_s > best:
                best, db = u_s, 1
            if l_s > best:
                best, db = l_s, 2
            dp[i][j] = best; tb[i][j] = db
    i, j = m, n
    matches = cols = aln_a = aln_b = 0
    while i > 0 or j > 0:
        d = tb[i][j]
        if d == 0:
            if seq_a[i - 1] == seq_b[j - 1]:
                matches += 1
            aln_a += 1; aln_b += 1; i -= 1; j -= 1
        elif d == 1:
            i -= 1
        else:
            j -= 1
        cols += 1
    return matches / cols, aln_a / m, aln_b / n


def cluster_enrolled_with_mock_mmseqs2(
    entries: Sequence[Dict[str, Any]],
    mock_mmseqs2_hits: Sequence[Dict[str, Any]],
    historical_refs: Sequence[Dict[str, Any]],
    prot_id_thresh: float = 0.30,
    prot_cov_thresh: float = 0.80,
    prot_eval_thresh: float = 1e-3,
    rna_id_thresh: float = 0.80,
    rna_cov_thresh: float = 0.80,
    short_chain_thresh: int = 20,
) -> Dict[str, Any]:
    # Reject duplicate pdb_ids immediately before clustering!
    ids = [e["pdb_id"] for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("DUPLICATE_ENROLLED_PDB_ID")
    ordered = sorted(entries, key=lambda e: (e["initial_release_utc"], e["pdb_id"]))
    n = len(ordered)
    id_to_idx = {e["pdb_id"]: idx for idx, e in enumerate(ordered)}
    adj: Dict[int, Set[int]] = {i: set() for i in range(n)}
    edge_map: Dict[Tuple[int, int], Set[str]] = {}
    short_bridges: List[Tuple[str, str]] = []

    # 1. Protein edges strictly from mock MMseqs2 3-gate results (id, bidirectional cov, E-value!)
    for hit in mock_mmseqs2_hits:
        u_id, v_id = str(hit["u"]), str(hit["v"])
        if u_id not in id_to_idx or v_id not in id_to_idx or u_id == v_id:
            continue
        if (
            float(hit["pident"]) >= prot_id_thresh
            and float(hit["qcov"]) >= prot_cov_thresh
            and float(hit["tcov"]) >= prot_cov_thresh
            and float(hit["evalue"]) <= prot_eval_thresh
        ):
            i, j = sorted((id_to_idx[u_id], id_to_idx[v_id]))
            adj[i].add(j); adj[j].add(i)
            edge_map.setdefault((i, j), set()).add("MMSEQS2_PROTEIN_HOMOLOGY")
            if int(hit.get("min_len", 100)) <= short_chain_thresh:
                short_bridges.append((ordered[i]["pdb_id"], ordered[j]["pdb_id"]))

    # 2. RNA global alignment 80% id + 80% bidirectional coverage + Rfam edges
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = ordered[i], ordered[j]
            for ra in ei["rna_seqs"]:
                for rb in ej["rna_seqs"]:
                    ident, cov_a, cov_b = nw_global_identity_and_cov(ra, rb)
                    if ident >= rna_id_thresh and cov_a >= rna_cov_thresh and cov_b >= rna_cov_thresh:
                        adj[i].add(j); adj[j].add(i)
                        edge_map.setdefault((i, j), set()).add("RNA_GLOBAL_HOMOLOGY")
                        if min(len(ra), len(rb)) <= short_chain_thresh:
                            short_bridges.append((ei["pdb_id"], ej["pdb_id"]))
                        break
            shared_rfam = sorted(set(ei["rfam_families"]).intersection(ej["rfam_families"]))
            if shared_rfam:
                adj[i].add(j); adj[j].add(i)
                edge_map.setdefault((i, j), set()).add(f"SHARED_RFAM:{','.join(shared_rfam)}")

    # 3. Connected components + exact weights summing to 1
    visited: Set[int] = set()
    components: List[Dict[str, Any]] = []
    for start in range(n):
        if start in visited:
            continue
        comp_idx: List[int] = []
        q = [start]
        visited.add(start)
        while q:
            cur = q.pop(0)
            comp_idx.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comp_idx.sort()
        members = [ordered[idx] for idx in comp_idx]
        rep = min(members, key=lambda m: (m["initial_release_utc"], m["pdb_id"]))
        components.append({"member_ids": [m["pdb_id"] for m in members], "size": len(members), "earliest_rep_id": rep["pdb_id"]})

    G = len(components)
    weights_by_id: Dict[str, str] = {}
    w_sum = Fraction(0, 1)
    for comp in components:
        w = Fraction(1, G * comp["size"])
        comp["per_member_weight_exact"] = f"{w.numerator}/{w.denominator}"
        for mid in comp["member_ids"]:
            weights_by_id[mid] = f"{w.numerator}/{w.denominator}"
            w_sum += w
    assert len(weights_by_id) == n and (n == 0 or w_sum == Fraction(1, 1))

    # 4. Historical bridge detection (separately logged, never silently dropped!)
    hist_bridges: List[Dict[str, Any]] = []
    for e in ordered:
        for h in historical_refs:
            if not h.get("rna_seqs"):
                continue
            for ra in e["rna_seqs"]:
                for hr in h["rna_seqs"]:
                    ident, cov_a, cov_b = nw_global_identity_and_cov(ra, hr)
                    if ident >= rna_id_thresh and cov_a >= rna_cov_thresh and cov_b >= rna_cov_thresh:
                        hist_bridges.append({"enrolled_id": e["pdb_id"], "historical_id": h["pdb_id"], "reason": "HISTORICAL_RNA_HOMOLOGY"})

    return {
        "n_enrolled": n,
        "G_components": G,
        "weight_sum_exact": str(w_sum),
        "components": components,
        "weights_by_id": weights_by_id,
        "edges": [{"u": ordered[i]["pdb_id"], "v": ordered[j]["pdb_id"], "reasons": sorted(rs)} for (i, j), rs in sorted(edge_map.items())],
        "short_chain_bridges": sorted(set(short_bridges)),
        "historical_bridges": hist_bridges,
        "family_unknown_ids": [e["pdb_id"] for e in ordered if e["rfam_status"] == "FAMILY_UNKNOWN"],
    }


# =============================================================================
# M4: Full 9-Cell Estimand, Kleene 3-Valued Conjunction & Codex #2 §118/§120 Audit
# =============================================================================
def kleene_dual_set_and(s_u: Optional[int], s_v: Optional[int]) -> Optional[int]:
    """Exact Kleene 3-valued conjunction: 0 if either set confirmed 0; 1 iff both 1; else None (?)."""
    if s_u == 0 or s_v == 0:
        return 0
    if s_u == 1 and s_v == 1:
        return 1
    return None


def compute_binary_contrast_v2(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute full 9-cell counts + weights, D, A (observed contribution), A/D (conditional mean),
    full-cohort missingness admissible range, and leave-one-cluster-out sensitivity."""
    n = len(rows)
    if n == 0:
        return {
            "status": "NO_ESTIMAND",
            "G_clusters": 0,
            "D_observed_weight": "UNDEFINED",
            "A_observed_contribution": "UNDEFINED",
            "A_over_D_conditional_mean": "UNDEFINED",
            "missingness_admissible_range_exact": "NO_ESTIMAND",
        }

    clusters = sorted({r["cluster"] for r in rows})
    G = len(clusters)
    cell_keys = ("00", "01", "10", "11", "0?", "1?", "?0", "?1", "??")
    cell_counts = {k: 0 for k in cell_keys}
    cell_weights = {k: Fraction(0, 1) for k in cell_keys}

    D = Fraction(0, 1)
    A = Fraction(0, 1)
    lo = Fraction(0, 1)
    hi = Fraction(0, 1)
    w_total = Fraction(0, 1)

    for r in rows:
        w = Fraction(r["weight"])
        w_total += w
        z, y = r["z"], r["y"]
        zk = "?" if z is None else str(z)
        yk = "?" if y is None else str(y)
        ck = f"{zk}{yk}"
        cell_counts[ck] += 1
        cell_weights[ck] += w
        if z is not None and y is not None:
            D += w
            A += w * (y - z)
        z_lo, z_hi = (0, 1) if z is None else (z, z)
        y_lo, y_hi = (0, 1) if y is None else (y, y)
        lo += w * (y_lo - z_hi)
        hi += w * (y_hi - z_lo)

    assert w_total == Fraction(1, 1), f"weights must sum to 1, got {w_total}"

    # Leave-one-cluster-out sensitivity (retains missing clusters; spans zero -> SPANS_ZERO!)
    loco: Dict[str, Any] = {}
    if G == 1:
        loco_status = "NONE_G_EQ_1"
    else:
        loco_status = "COMPUTED"
        for drop_c in clusters:
            sub = [r for r in rows if r["cluster"] != drop_c]
            sub_w_sum = sum((Fraction(r["weight"]) for r in sub), Fraction(0, 1))
            s_lo = sum((Fraction(r["weight"]) * ((0 if r["y"] is None else r["y"]) - (1 if r["z"] is None else r["z"])) for r in sub), Fraction(0, 1)) / sub_w_sum
            s_hi = sum((Fraction(r["weight"]) * ((1 if r["y"] is None else r["y"]) - (0 if r["z"] is None else r["z"])) for r in sub), Fraction(0, 1)) / sub_w_sum
            if s_lo > 0:
                direction = "POSITIVE"
            elif s_hi < 0:
                direction = "NEGATIVE"
            elif s_lo == 0 and s_hi == 0:
                direction = "EXACT_ZERO"
            else:
                direction = "SPANS_ZERO"
            loco[str(drop_c)] = {"admissible_range": [str(s_lo), str(s_hi)], "direction": direction}

    return {
        "status": "OK",
        "G_clusters": G,
        "n_enrolled": n,
        "cell_counts": cell_counts,
        "cell_weights": {k: str(v) for k, v in cell_weights.items()},
        "D_observed_weight": str(D),
        "A_observed_contribution": str(A),
        "A_over_D_conditional_mean": str(A / D) if D > 0 else "UNDEFINED",
        "missingness_admissible_range_exact": [str(lo), str(hi)],
        "loco_status": loco_status,
        "leave_one_cluster_out": loco,
    }


def run_self_test() -> Dict[str, Any]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise RuntimeError(f"MUST_RUN_AS_NOBODY_65534_GOT_{uid}:{gid}")
    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    assert net_blocked

    out: Dict[str, Any] = {
        "schema": "phase5_card5_cohort_c5_0c_mock_audit_v2",
        "runtime": {"uid": uid, "gid": gid, "network_hard_blocked": net_blocked},
        "tests": {},
    }

    # --- M1: Raw+Canonical Hashes, Two-Pass Consistency, Duplicate Fails Closed ---
    def raw_p(obj: Dict[str, Any]) -> Tuple[int, bytes]:
        return 200, json.dumps(obj, indent=2).encode("utf-8")

    p_ok = {
        0: raw_p({"total_count": 2, "records": [{"canonical_pdb_id": "9AA1", "initial_release_utc": "2026-01-01T00:00:00Z", "status": "ACTIVE"}]}),
        1: raw_p({"total_count": 2, "records": [{"canonical_pdb_id": "9AA2", "initial_release_utc": "2026-02-01T00:00:00Z", "status": "ACTIVE"}]}),
        2: raw_p({"total_count": 2, "records": []}),
    }
    res_2p = fetch_discovery_two_pass_consistent(lambda p, s: p_ok[p], lambda p, s: p_ok[p], 1, "http://127.0.0.1:7890", "2025-12-01T00:00:00Z", "2026-12-01T00:00:00Z")
    assert res_2p["in_window_count"] == 2
    assert res_2p["pass1_pages"][0]["raw_bytes_sha256"] != res_2p["pass1_pages"][0]["canonical_sha256"]

    # Codex #1 §194.3 M1 counterexample: duplicate across pages [A,B],[B] with total_count=3 MUST FAIL CLOSED!
    p_dup = {
        0: raw_p({"total_count": 3, "records": [
            {"canonical_pdb_id": "9AA1", "initial_release_utc": "2026-01-01T00:00:00Z", "status": "ACTIVE"},
            {"canonical_pdb_id": "9AA2", "initial_release_utc": "2026-02-01T00:00:00Z", "status": "ACTIVE"},
        ]}),
        1: raw_p({"total_count": 3, "records": [
            {"canonical_pdb_id": "9AA2", "initial_release_utc": "2026-02-01T00:00:00Z", "status": "ACTIVE"},
        ]}),
    }
    m1_fails: Dict[str, str] = {}
    for name, fn in [
        ("dup_across_pages_fails_closed", lambda: fetch_discovery_single_pass(lambda p, s: p_dup[p], 2, "http://127.0.0.1:7890", "2025-12-01T00:00:00Z", "2026-12-01T00:00:00Z")),
        ("two_pass_drift", lambda: fetch_discovery_two_pass_consistent(
            lambda p, s: p_ok[p],
            lambda p, s: raw_p({"total_count": 2, "records": [{"canonical_pdb_id": "9AA1", "initial_release_utc": "2026-01-01T00:00:00Z", "status": "OBSOLETE"}]}) if p == 0 else p_ok[p],
            1, "http://127.0.0.1:7890", "2025-12-01T00:00:00Z", "2026-12-01T00:00:00Z",
        )),
        ("proxy_unavailable", lambda: fetch_discovery_single_pass(lambda p, s: p_ok[p], 1, None, "2025-12-01T00:00:00Z", "2026-12-01T00:00:00Z")),
        ("http_503", lambda: fetch_discovery_single_pass(lambda p, s: (503, b""), 1, "http://127.0.0.1:7890", "2025-12-01T00:00:00Z", "2026-12-01T00:00:00Z")),
    ]:
        try:
            fn()
            m1_fails[name] = "UNEXPECTED_PASS"
        except (RuntimeError, ValueError) as e:
            m1_fails[name] = str(e)
    assert all(v != "UNEXPECTED_PASS" for v in m1_fails.values())
    assert m1_fails["two_pass_drift"] == "TWO_PASS_OBSERVED_INCONSISTENCY"
    assert m1_fails["dup_across_pages_fails_closed"] == "DUPLICATE_ENTRY_ACROSS_PAGES_9AA2"
    out["tests"]["M1_two_pass_discovery_and_fail_closed"] = {"two_pass_ok_count": res_2p["in_window_count"], "failures_caught": m1_fails, "PASS": True}

    # --- M2: All Codex #1 §194.3 M2 Counterexamples ---
    def mk_td(cid: str, rel: str, p_seq: str, r_seq: str, **ov: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        t = {
            "canonical_pdb_id": cid, "obsolete_aliases": [], "initial_release_utc": rel,
            "latest_revision_utc": rel, "revision_version": "1.0", "status": "ACTIVE",
            "exp_method": "ELECTRON MICROSCOPY", "ba1_assembly_id": "1",
            "taxonomy_lineage_version": "NCBI_2026_MOCK",
            "entities": [
                {"entity_id": "P0", "polymer_type": "proteinChain", "full_seq": p_seq, "canonical_seq": p_seq, "ba1_copy_count": 1, "asym_chain_count": 1, "ncbi_taxids": [562], "is_synthetic_or_chimeric": False},
                {"entity_id": "R0", "polymer_type": "rnaSequence", "full_seq": r_seq, "canonical_seq": r_seq, "ba1_copy_count": 1, "asym_chain_count": 1, "ncbi_taxids": [562], "is_synthetic_or_chimeric": False},
            ],
        }
        t.update(ov)
        d = [
            {"entity_id": "P0", "is_viral_flags": [False], "rfam_families": []},
            {"entity_id": "R0", "is_viral_flags": [False], "rfam_families": []},
        ]
        return t, d

    # 1. assembly 2 rejected; 2. copy_count=1.9 rejected; 3. TaxID=[None] isolated; 4. nested forbidden obj in rfam_families rejected;
    # 5. symmetric exposure closure (current ID hits hist alias AND current alias hits hist ID) -> EXCLUDED (never ENROLLED!);
    # 6. unknown exposure coverage -> ISOLATED!
    t_asm2, d_asm2 = mk_td("9AS2", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC", ba1_assembly_id="2")
    assert audit_transport_and_derived_entry(t_asm2, d_asm2, "1.0", set(), True, set())["decision"] == "EXCLUDED_NOT_BA1"

    t_flt, d_flt = mk_td("9FLT", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC")
    t_flt["entities"][0]["ba1_copy_count"] = 1.9
    flt_err = ""
    try:
        audit_transport_and_derived_entry(t_flt, d_flt, "1.0", set(), True, set())
    except ValueError as e:
        flt_err = str(e)
    assert "STRICT_INT_REQUIRED" in flt_err

    t_taxn, d_taxn = mk_td("9TXN", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC")
    t_taxn["entities"][0]["ncbi_taxids"] = [None]
    assert audit_transport_and_derived_entry(t_taxn, d_taxn, "1.0", set(), True, set())["decision"] == "ELIGIBILITY_UNKNOWN_TAXONOMY"

    t_nest, d_nest = mk_td("9NST", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC")
    d_nest[1]["rfam_families"] = [{"coordinates": [[0, 0, 0]]}]
    nest_err = ""
    try:
        audit_transport_and_derived_entry(t_nest, d_nest, "1.0", set(), True, set())
    except ValueError as e:
        nest_err = str(e)
    assert "FORBIDDEN" in nest_err

    # Symmetric alias closure: exposure_closure_ids contains BOTH historical IDs AND their aliases
    exp_closure = {"9ZIF", "8OLD_ALIAS"}
    t_cur_hits_alias, d_cur = mk_td("8OLD_ALIAS", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC")
    t_alias_hits_hist, d_al = mk_td("9NEW1", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC", obsolete_aliases=["9ZIF"])
    t_unk_exp, d_ue = mk_td("9UNK1", "2026-01-01T00:00:00Z", "ACDEFGHIKLMNPQR", "GGGCUAGCUAGC")
    assert audit_transport_and_derived_entry(t_cur_hits_alias, d_cur, "1.0", exp_closure, True, set())["decision"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS"
    assert audit_transport_and_derived_entry(t_alias_hits_hist, d_al, "1.0", exp_closure, True, set())["decision"] == "EXCLUDED_EXPOSED_DIRECT_ID_OR_ALIAS"
    assert audit_transport_and_derived_entry(t_unk_exp, d_ue, "1.0", exp_closure, False, set())["decision"] == "ISOLATED_EXPOSURE_UNKNOWN"

    out["tests"]["M2_strict_transport_recursive_whitelist_and_exposure"] = {
        "asm2_rejected": True,
        "float_copy_rejected": flt_err,
        "null_taxid_isolated": True,
        "nested_forbidden_obj_rejected": nest_err,
        "symmetric_alias_closure_excluded": True,
        "unknown_exposure_isolated": True,
        "PASS": True,
    }

    # --- M3: Reject Dup IDs, Mock MMseqs2 E-Value Gate (1e-3 vs 1.1e-3), RNA 80% Cov, Historical Bridge ---
    tA, dA = mk_td("9C0A", "2026-02-01T00:00:00Z", "ACDEFGHIKLMNPQR", "AAAAAAAAAAAAAAAAAAAA")
    tB, dB = mk_td("9C0B", "2026-03-01T00:00:00Z", "MMMMMMMMMMMMMMM", "GGGCUAGCUAGCUAGC")  # 16 nt short RNA
    tC, dC = mk_td("9C0C", "2026-01-15T00:00:00Z", "SSSSSSSSSSSSSSS", "GGGCUAGCUAGCUAGC")
    tD, dD = mk_td("9C0D", "2026-04-01T00:00:00Z", "TTTTTTTTTTTTTTT", "CCCCCCCCCCCCCCCCCCCC")
    eA = audit_transport_and_derived_entry(tA, dA, "1.0", set(), True, set())
    eB = audit_transport_and_derived_entry(tB, dB, "1.0", set(), True, set())
    eC = audit_transport_and_derived_entry(tC, dC, "1.0", set(), True, set())
    eD = audit_transport_and_derived_entry(tD, dD, "1.0", set(), True, set())

    # Reject duplicate enrolled ID before clustering
    dup_id_err = ""
    try:
        cluster_enrolled_with_mock_mmseqs2([eA, eA], [], [])
    except ValueError as e:
        dup_id_err = str(e)
    assert dup_id_err == "DUPLICATE_ENROLLED_PDB_ID"

    # Mock MMseqs2 hits: A-B passes (id=0.30, qcov=0.80, tcov=0.80, E=1e-3); A-D fails E-value (1.1e-3)!
    mm_hits = [
        {"u": "9C0A", "v": "9C0B", "pident": 0.30, "qcov": 0.80, "tcov": 0.80, "evalue": 1e-3, "min_len": 150},
        {"u": "9C0A", "v": "9C0D", "pident": 0.45, "qcov": 0.90, "tcov": 0.90, "evalue": 1.1e-3, "min_len": 150},
    ]
    hist_refs = [{"pdb_id": "9ZIF_HIST", "rna_seqs": ["CCCCCCCCCCCCCCCCCCCC"]}]
    cl = cluster_enrolled_with_mock_mmseqs2([eA, eB, eC, eD], mm_hits, hist_refs)
    assert cl["G_components"] == 2 and cl["weight_sum_exact"] == "1"
    assert cl["components"][0]["member_ids"] == ["9C0C", "9C0A", "9C0B"]
    assert cl["components"][0]["earliest_rep_id"] == "9C0C"
    assert len(cl["short_chain_bridges"]) == 1
    assert len(cl["historical_bridges"]) == 1 and cl["historical_bridges"][0]["enrolled_id"] == "9C0D"
    assert len(cl["family_unknown_ids"]) == 4

    out["tests"]["M3_mmseqs2_3gate_and_historical_bridge"] = {
        "dup_id_rejected": dup_id_err,
        "G_components": cl["G_components"],
        "weight_sum_exact": cl["weight_sum_exact"],
        "evalue_1_1e_3_excluded_9C0D_singleton": cl["components"][1]["member_ids"] == ["9C0D"],
        "short_chain_bridges": cl["short_chain_bridges"],
        "historical_bridges": cl["historical_bridges"],
        "PASS": True,
    }

    # --- M4: Codex #2 §118 + §120 Exact Arithmetic + 9 Cells + G=0/1 + Wholly Missing + Kleene ---
    # 4a. Codex #2 §120 2-cluster counterexample: cluster 1 size 1 (0,1); cluster 2 size 4 (1,0), (1,?), (1,?), (1,?)
    c2_cl = [
        {"cluster": "g1", "z": 0, "y": 1, "weight": "1/2"},
        {"cluster": "g2", "z": 1, "y": 0, "weight": "1/8"},
        {"cluster": "g2", "z": 1, "y": None, "weight": "1/8"},
        {"cluster": "g2", "z": 1, "y": None, "weight": "1/8"},
        {"cluster": "g2", "z": 1, "y": None, "weight": "1/8"},
    ]
    r_c2_cl = compute_binary_contrast_v2(c2_cl)
    assert r_c2_cl["D_observed_weight"] == "5/8"
    assert r_c2_cl["A_observed_contribution"] == "3/8"
    assert r_c2_cl["A_over_D_conditional_mean"] == "3/5"
    assert r_c2_cl["missingness_admissible_range_exact"] == ["0", "3/8"]
    assert r_c2_cl["cell_counts"]["1?"] == 3 and r_c2_cl["cell_weights"]["1?"] == "3/8"

    c2_unw = [dict(r, weight="1/5") for r in c2_cl]
    r_c2_unw = compute_binary_contrast_v2(c2_unw)
    assert r_c2_unw["D_observed_weight"] == "2/5"
    assert r_c2_unw["A_observed_contribution"] == "0"
    assert r_c2_unw["A_over_D_conditional_mean"] == "0"
    assert r_c2_unw["missingness_admissible_range_exact"] == ["-3/5", "0"]

    # 4b. Codex #2 §118 6-case counterexample: A=1/6, D=1/2, A/D=1/3, range=[-1/6, 1/3]
    m6_rows = [
        {"cluster": f"g{i}", "z": z, "y": y, "weight": "1/6"}
        for i, (z, y) in enumerate([(0, 1), (0, 0), (1, 1), (1, None), (1, None), (0, None)])
    ]
    r_m6 = compute_binary_contrast_v2(m6_rows)
    assert r_m6["D_observed_weight"] == "1/2" and r_m6["A_observed_contribution"] == "1/6" and r_m6["A_over_D_conditional_mean"] == "1/3"
    assert r_m6["missingness_admissible_range_exact"] == ["-1/6", "1/3"]

    # 4c. Empty G=0 -> NO_ESTIMAND; G=1 -> NONE_G_EQ_1; wholly-missing cluster retains weight 1/2
    r_empty = compute_binary_contrast_v2([])
    assert r_empty["status"] == "NO_ESTIMAND" and r_empty["missingness_admissible_range_exact"] == "NO_ESTIMAND"
    r_g1 = compute_binary_contrast_v2([{"cluster": "g1", "z": 0, "y": 1, "weight": "1"}])
    assert r_g1["loco_status"] == "NONE_G_EQ_1"
    r_wmiss = compute_binary_contrast_v2([
        {"cluster": "g1", "z": 0, "y": 1, "weight": "1/2"},
        {"cluster": "g2", "z": None, "y": None, "weight": "1/2"},
    ])
    assert r_wmiss["D_observed_weight"] == "1/2" and r_wmiss["A_observed_contribution"] == "1/2"
    assert r_wmiss["A_over_D_conditional_mean"] == "1" and r_wmiss["missingness_admissible_range_exact"] == ["0", "1"]

    # 4d. Kleene 3-valued dual-set conjunction truth table
    kleene_tbl = {
        f"{'?' if u is None else u}_{'?' if v is None else v}": ("?" if kleene_dual_set_and(u, v) is None else str(kleene_dual_set_and(u, v)))
        for u in (0, 1, None) for v in (0, 1, None)
    }
    assert kleene_tbl["0_?"] == "0" and kleene_tbl["?_0"] == "0" and kleene_tbl["1_?"] == "?" and kleene_tbl["1_1"] == "1"

    out["tests"]["M4_9cell_estimands_codex2_120_and_kleene"] = {
        "codex2_120_2cluster_cluster_eq": {k: r_c2_cl[k] for k in ("D_observed_weight", "A_observed_contribution", "A_over_D_conditional_mean", "missingness_admissible_range_exact")},
        "codex2_120_2cluster_target_eq": {k: r_c2_unw[k] for k in ("D_observed_weight", "A_observed_contribution", "A_over_D_conditional_mean", "missingness_admissible_range_exact")},
        "codex2_118_6case": {k: r_m6[k] for k in ("D_observed_weight", "A_observed_contribution", "A_over_D_conditional_mean", "missingness_admissible_range_exact")},
        "empty_G0_status": r_empty["status"],
        "G1_loco_status": r_g1["loco_status"],
        "wholly_missing_cluster_range": r_wmiss["missingness_admissible_range_exact"],
        "kleene_truth_table": kleene_tbl,
        "PASS": True,
    }

    out["ALL_TESTS_PASS"] = all(v.get("PASS") is True for v in out["tests"].values())
    assert out["ALL_TESTS_PASS"] is True
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Card #5 C5-0C Offline Mock-API Self-Test v2")
    parser.add_argument("--self_test", action="store_true", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    report = run_self_test()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    print(f"CARD5_MOCK_0C_V2_OK sha256={hashlib.sha256(payload.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
