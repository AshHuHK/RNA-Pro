#!/usr/bin/env python3
"""Phase 5 Card #6 Companion Strict Intra-Class Exhaustive PR-DockQ 2.1.3 Worker `v2`
(Closing 100% of Codex #1 §286.4; retains frozen `v1` `b3c4f0f9` untouched).

Key Upgrades over `v1` (`b3c4f0f9`):
  1. Strict Frozen Canonical Equivalence-Class Mapping (`prod(c_q!) <= 120`):
     - Requires explicit `native_chain_equiv_class: Dict[str, str]` and per-prediction
       `pred_chain_equiv_class: Dict[str, str]` mapping EVERY polymer chain to its frozen
       canonical class key (`"{PROT|RNA}:{canonical_seq_sha256}"`).
     - NEVER calls heuristic `group_chains(..., allow_mm=...)` across distinct entities!
     - Enumerates 100% EXCLUSIVELY intra-class bijections via exact Cartesian product of
       per-class permutations (`itertools.product(*[itertools.permutations(...)])`), verifying
       `n_unique_maps_generated == prod(c_q!) <= 120`!
     - If ANY native or predicted chain lacks a valid class key, or class multisets mismatch,
       fails closed immediately with `UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS` (`UNKNOWN`) —
       NEVER swaps chains across distinct canonical classes even when resolved residues are identical!
  2. Pure PR-Interface Ranking Objective (`pr_dockq_equal` ONLY — NEVER `tdq`, NEVER PP tie-break):
     - Ranks complete intra-class bijections strictly by equal-weighted mean DockQ over the
       COMPLETE native PR interface set (`pr_dockq_equal`), deterministic lexicographic `cm_key` tie-break.
  3. Non-Shrinking Strict Native PR Interface Discovery:
     - Native self-comparison NaN/missing NEVER shrinks `expected_native_pr_interfaces`; forces `UNKNOWN`.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from DockQ.DockQ import (
    FNAT_THRESHOLD,
    get_residue_distances,
    load_PDB,
    run_on_all_native_interfaces,
)

RNA_RESNAMES = {"A", "C", "G", "U", "ADE", "CYT", "GUA", "URA"}
MAX_EXHAUSTIVE_BIJECTIONS = 120


def _finite_or_none(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def classify_chains(model: Any) -> Dict[str, str]:
    ch_type: Dict[str, str] = {}
    for ch in model:
        rnames = {r.resname.strip().upper() for r in ch}
        ch_type[ch.id] = "RNA" if bool(rnames & RNA_RESNAMES) else "PROT"
    return ch_type


def discover_expected_native_pr_interfaces_strict(
    native_model: Any,
    nat_types: Dict[str, str],
    *,
    self_runner: Callable[..., Tuple[Dict[str, Any], float]] = run_on_all_native_interfaces,
) -> Dict[str, Any]:
    n_chains = [c.id for c in native_model]
    contact_pr: Dict[str, int] = {}
    for i in range(len(n_chains)):
        for j in range(i + 1, len(n_chains)):
            c1, c2 = n_chains[i], n_chains[j]
            if {nat_types.get(c1, "?"), nat_types.get(c2, "?")} != {"PROT", "RNA"}:
                continue
            d2 = np.asarray(get_residue_distances(native_model[c1], native_model[c2], "ref"))
            nat_total = int(np.nonzero(d2 < (FNAT_THRESHOLD ** 2))[0].shape[0])
            if nat_total > 0:
                contact_pr[f"{c1}{c2}"] = nat_total

    id_map = {c: c for c in n_chains}
    self_res, _ = self_runner(native_model, native_model, chain_map=id_map, capri_peptide=False)
    self_res = self_res or {}
    self_pr_keys = {
        k for k in self_res.keys()
        if len(k) == 2 and {nat_types.get(k[0], "?"), nat_types.get(k[1], "?")} == {"PROT", "RNA"}
    }
    expected_pr_ifaces = sorted(set(contact_pr.keys()) | self_pr_keys)

    anomalies: List[Dict[str, Any]] = []
    nat_meta: Dict[str, Any] = {}
    for k in expected_pr_ifaces:
        v = self_res.get(k)
        if not isinstance(v, dict):
            anomalies.append({"interface": k, "issue": "MISSING_IN_NATIVE_SELF_RUN", "contact_nat_total": contact_pr.get(k)})
            nat_meta[k] = {"chain1": k[0], "chain2": k[1], "contact_nat_total": contact_pr.get(k), "self_ok": False}
            continue
        req_vals = {fld: _finite_or_none(v.get(fld)) for fld in ("DockQ", "fnat", "iRMSD", "LRMSD")}
        if any(val is None for val in req_vals.values()):
            anomalies.append({"interface": k, "issue": "NONFINITE_OR_MISSING_SELF_METRIC", "fields": req_vals, "contact_nat_total": contact_pr.get(k)})
            nat_meta[k] = {"chain1": k[0], "chain2": k[1], "contact_nat_total": contact_pr.get(k), "self_ok": False, **req_vals}
            continue
        nat_meta[k] = {
            "chain1": k[0], "chain2": k[1], "contact_nat_total": contact_pr.get(k), "self_ok": True,
            "self_dockq": req_vals["DockQ"], "self_fnat": req_vals["fnat"],
            "nat_total": int(v["nat_total"]) if "nat_total" in v else contact_pr.get(k),
        }

    return {
        "expected_native_pr_interfaces": expected_pr_ifaces,
        "expected_native_pr_meta": nat_meta,
        "native_self_check_ok": (len(anomalies) == 0),
        "native_self_anomalies": anomalies,
    }


def _fail_rec(reason: str, expected_pr_ifaces: List[str], obs_pr: Optional[List[str]] = None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    obs = obs_pr or []
    d: Dict[str, Any] = {
        "complete_pr_interfaces": False,
        "reason": reason,
        "mapping_objective": "pr_dockq_equal_ONLY_strict_intraclass_never_pp",
        "exhaustive_intraclass_all_maps_evaluated": False,
        "expected_perm_budget_prod_cq_fact": None,
        "n_valid_intraclass_bijections_evaluated": 0,
        "expected_native_pr_interfaces": expected_pr_ifaces,
        "observed_pr_interfaces": obs,
        "missing_pr_interfaces": sorted(set(expected_pr_ifaces) - set(obs)),
        "mapping_direction": "native_to_pred",
        "native_to_pred_chain_map": {},
        "pr_dockq_equal": None, "pr_fnat_equal": None, "pr_prec_equal": None,
        "pr_irmsd_equal": None, "pr_lrmsd_equal": None,
        "n_expected_pr_ifaces": len(expected_pr_ifaces), "n_observed_pr_ifaces": len(obs),
        "pr_interfaces": {}, "pp_interfaces": {},
    }
    if extra:
        d.update(extra)
    return d


def _validate_and_enumerate_intraclass_bijections(
    n_chains: List[str],
    m_chains: List[str],
    nat_types: Dict[str, str],
    pred_types: Dict[str, str],
    nat_cls: Optional[Dict[str, str]],
    pred_cls: Optional[Dict[str, str]],
) -> Tuple[Optional[str], Optional[int], List[Dict[str, str]]]:
    """Validates exact equivalence-class assignments for every chain and enumerates ONLY
    intra-class bijections, verifying exact unique count == prod(c_q!) <= 120."""
    if not isinstance(nat_cls, dict) or not isinstance(pred_cls, dict):
        return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_MISSING_MAP", None, []
    if set(nat_cls.keys()) != set(n_chains) or set(pred_cls.keys()) != set(m_chains):
        return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_KEYSET", None, []

    nat_by_cls: Dict[str, List[str]] = collections.defaultdict(list)
    pred_by_cls: Dict[str, List[str]] = collections.defaultdict(list)
    for c in sorted(n_chains):
        cl = nat_cls.get(c)
        if not isinstance(cl, str) or not cl.strip() or not cl.startswith(f"{nat_types[c]}:"):
            return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_NAT_LABEL", None, []
        nat_by_cls[cl].append(c)
    for c in sorted(m_chains):
        cl = pred_cls.get(c)
        if not isinstance(cl, str) or not cl.strip() or not cl.startswith(f"{pred_types[c]}:"):
            return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_PRED_LABEL", None, []
        pred_by_cls[cl].append(c)

    if set(nat_by_cls.keys()) != set(pred_by_cls.keys()):
        return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_SET", None, []
    prod_fact = 1
    cls_keys = sorted(nat_by_cls.keys())
    for cl in cls_keys:
        if len(nat_by_cls[cl]) != len(pred_by_cls[cl]):
            return "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_MULTIPLICITY", None, []
        prod_fact *= math.factorial(len(nat_by_cls[cl]))
        if prod_fact > MAX_EXHAUSTIVE_BIJECTIONS:
            return "EXCEEDED_EXHAUSTIVE_PERMUTATION_CAP_120", prod_fact, []

    per_cls_perms = [list(itertools.permutations(pred_by_cls[cl])) for cl in cls_keys]
    bijections: List[Dict[str, str]] = []
    seen = set()
    for combo in itertools.product(*per_cls_perms):
        cm: Dict[str, str] = {}
        for cl, p_tuple in zip(cls_keys, combo):
            for nc, mc in zip(nat_by_cls[cl], p_tuple):
                cm[nc] = mc
        ck = tuple(sorted(cm.items()))
        if ck in seen:
            return "ERR_DUPLICATE_INTRACLASS_BIJECTION", prod_fact, []
        seen.add(ck)
        bijections.append(cm)

    if len(bijections) != prod_fact:
        return "ERR_BIJECTION_COUNT_MISMATCH", prod_fact, []
    return None, prod_fact, bijections


def score_one(
    pred_cif: str,
    native_model: Any,
    nat_types: Dict[str, str],
    native_info: Dict[str, Any],
    nat_equiv_class: Optional[Dict[str, str]],
    pred_equiv_class: Optional[Dict[str, str]],
) -> Dict[str, Any]:
    expected_pr_ifaces: List[str] = native_info["expected_native_pr_interfaces"]

    if not native_info["native_self_check_ok"]:
        return _fail_rec(
            "NATIVE_SELF_INTERFACE_ANOMALY", expected_pr_ifaces,
            extra={"native_self_anomalies": native_info["native_self_anomalies"]},
        )
    if not expected_pr_ifaces:
        return _fail_rec("NO_NATIVE_PR_INTERFACES", [])

    pred_model = load_PDB(pred_cif)
    pred_types = classify_chains(pred_model)
    m_chains = [c.id for c in pred_model]
    n_chains = [c.id for c in native_model]

    err_cls, prod_fact, bijections = _validate_and_enumerate_intraclass_bijections(
        n_chains, m_chains, nat_types, pred_types, nat_equiv_class, pred_equiv_class,
    )
    if err_cls is not None:
        return _fail_rec(err_cls, expected_pr_ifaces, extra={"expected_perm_budget_prod_cq_fact": prod_fact})

    best_complete: Optional[Tuple[float, Tuple[Tuple[str, str], ...], Dict[str, Any], Dict[str, str]]] = None
    best_partial_obs: List[str] = []
    n_complete_found = 0

    for cm in bijections:
        cm_key = tuple(sorted(cm.items()))
        res, _tdq_ignored = run_on_all_native_interfaces(pred_model, native_model, chain_map=cm, capri_peptide=False)
        res = res or {}
        obs_pr = sorted(
            k for k in res.keys()
            if len(k) == 2 and {nat_types.get(k[0], "?"), nat_types.get(k[1], "?")} == {"PROT", "RNA"}
        )
        if len(obs_pr) > len(best_partial_obs):
            best_partial_obs = obs_pr
        if obs_pr != expected_pr_ifaces:
            continue
        if any(_finite_or_none(res[k].get(fld)) is None for k in expected_pr_ifaces for fld in ("DockQ", "fnat", "iRMSD", "LRMSD")):
            continue
        # Pure PR-only objective: equal-weighted mean over complete native PR interface set ONLY!
        pr_dq_mean = float(sum(float(res[k]["DockQ"]) for k in expected_pr_ifaces) / len(expected_pr_ifaces))
        n_complete_found += 1
        if best_complete is None or (pr_dq_mean > best_complete[0]) or (pr_dq_mean == best_complete[0] and cm_key < best_complete[1]):
            best_complete = (pr_dq_mean, cm_key, res, dict(cm))

    if best_complete is None:
        return _fail_rec(
            "INCOMPLETE_OR_NONFINITE_PR_INTERFACES", expected_pr_ifaces, best_partial_obs,
            extra={
                "exhaustive_intraclass_all_maps_evaluated": True,
                "expected_perm_budget_prod_cq_fact": prod_fact,
                "n_valid_intraclass_bijections_evaluated": len(bijections),
            },
        )

    best_pr_dq, _, best_res, best_cm = best_complete
    pr_dqs, pr_fnats, pr_irmsds, pr_lrmsds, pr_precs = [], [], [], [], []
    pr_ifaces: Dict[str, Any] = {}
    pp_ifaces: Dict[str, Any] = {}
    for k in expected_pr_ifaces:
        v = best_res[k]
        dq, fn, ir, lr = float(v["DockQ"]), float(v["fnat"]), float(v["iRMSD"]), float(v["LRMSD"])
        fnn = _finite_or_none(v.get("fnonnat"))
        prec = (1.0 - fnn) if fnn is not None else None
        pr_dqs.append(dq); pr_fnats.append(fn); pr_irmsds.append(ir); pr_lrmsds.append(lr)
        if prec is not None:
            pr_precs.append(prec)
        pr_ifaces[f"{k[0]}:{k[1]}"] = {
            "native_chain1": k[0], "native_chain2": k[1],
            "pred_chain1": best_cm[k[0]], "pred_chain2": best_cm[k[1]],
            "DockQ": dq, "fnat": fn, "fnonnat": fnn, "precision": prec, "iRMSD": ir, "LRMSD": lr,
            "nat_correct": int(v["nat_correct"]) if "nat_correct" in v else None,
            "nat_total": int(v["nat_total"]) if "nat_total" in v else None,
            "clashes": int(v["clashes"]) if "clashes" in v else None,
        }
    for k, v in sorted(best_res.items()):
        if len(k) == 2 and nat_types.get(k[0]) == "PROT" and nat_types.get(k[1]) == "PROT":
            dq = _finite_or_none(v.get("DockQ"))
            if dq is not None:
                pp_ifaces[f"{k[0]}:{k[1]}"] = {"DockQ": dq, "fnat": _finite_or_none(v.get("fnat"))}
    n_pr = len(expected_pr_ifaces)
    return {
        "complete_pr_interfaces": True,
        "reason": "OK",
        "mapping_objective": "pr_dockq_equal_ONLY_strict_intraclass_never_pp",
        "exhaustive_intraclass_all_maps_evaluated": True,
        "expected_perm_budget_prod_cq_fact": prod_fact,
        "n_valid_intraclass_bijections_evaluated": len(bijections),
        "n_complete_maps_found": n_complete_found,
        "expected_native_pr_interfaces": expected_pr_ifaces,
        "observed_pr_interfaces": expected_pr_ifaces,
        "missing_pr_interfaces": [],
        "mapping_direction": "native_to_pred",
        "native_to_pred_chain_map": best_cm,
        "pr_dockq_equal": best_pr_dq,
        "pr_fnat_equal": float(sum(pr_fnats) / n_pr),
        "pr_prec_equal": float(sum(pr_precs) / len(pr_precs)) if len(pr_precs) == n_pr else None,
        "pr_irmsd_equal": float(sum(pr_irmsds) / n_pr),
        "pr_lrmsd_equal": float(sum(pr_lrmsds) / n_pr),
        "n_expected_pr_ifaces": n_pr, "n_observed_pr_ifaces": n_pr,
        "pr_interfaces": pr_ifaces, "pp_interfaces": pp_ifaces,
    }


def main() -> None:
    req = json.loads(sys.stdin.read())
    nat_model = load_PDB(req["native_cif"])
    nat_types = classify_chains(nat_model)
    nat_equiv_class = req.get("native_chain_equiv_class")

    stub_nan_key = req.get("_test_stub_self_nan_iface")
    if stub_nan_key:
        def _stub_self(m1: Any, m2: Any, **kw: Any) -> Tuple[Dict[str, Any], float]:
            res, tdq = run_on_all_native_interfaces(m1, m2, **kw)
            if stub_nan_key in res:
                res[stub_nan_key]["DockQ"] = float("nan")
            return res, tdq
        native_info = discover_expected_native_pr_interfaces_strict(nat_model, nat_types, self_runner=_stub_self)
    else:
        native_info = discover_expected_native_pr_interfaces_strict(nat_model, nat_types)

    out = {}
    for item in req["pred_cifs"]:
        out[item["tag"]] = score_one(
            item["path"], nat_model, nat_types, native_info,
            nat_equiv_class, item.get("pred_chain_equiv_class"),
        )

    print(json.dumps({
        "schema": "dockq_card6_full_iface_worker_v2",
        "max_exhaustive_bijections": MAX_EXHAUSTIVE_BIJECTIONS,
        "mapping_objective": "pr_dockq_equal_ONLY_strict_intraclass_never_pp",
        "nat_types": nat_types,
        **native_info,
        "results": out,
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
