#!/usr/bin/env python3
"""Phase 5 Card #6 Companion Full-Interface DockQ 2.1.3 Worker `v1`.

Upgrades Card #5 `dockq_card5_full_iface_worker_v2.py` (`c100a1f2`, untouched) strictly per Card #6
`Pre-Lock v1.0 §3.1`:
  1. Exhaustive Copy-Class Permutation Search (`prod(c_e!) <= 120`, ZERO silent `[:500]` truncation):
     - Evaluates 100% of generated bijective type-compatible chain mappings; fails closed with
       `EXCEEDED_EXHAUSTIVE_PERMUTATION_CAP_120` if a mapping tier exceeds 120 candidate bijections
       (never silently truncates!).
  2. Pure PR-Interface Ranking Objective (`pr_dockq_equal` ONLY — NEVER `tdq`!):
     - Ranks complete bijective mappings strictly by equal-weighted mean DockQ over the COMPLETE
       native PR interface set (`pr_dockq_equal`), deterministic lexicographic `cm_key` tie-break.
     - Protein-Protein (PP) interfaces are still reported descriptively in `pp_interfaces` for the
       selected mapping, but NEVER influence chain-map selection!
  3. Non-Shrinking Strict Native PR Interface Discovery:
     - Discovers `expected_native_pr_interfaces` independently from native inter-chain contacts
       (`get_residue_distances(c1, c2, "ref") < FNAT_THRESHOLD**2`, `nat_total > 0`) unioned with
       self-comparison PR keys; NEVER shrinks on NaN/missing self-comparison (forces `UNKNOWN` via
       `NATIVE_SELF_INTERFACE_ANOMALY`).
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from DockQ.DockQ import (
    FNAT_THRESHOLD,
    get_all_chain_maps,
    get_residue_distances,
    group_chains,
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
    """Determines COMPLETE native PR interface set from native contacts + self-check without shrinking."""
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


def _is_complete_type_bijection(
    cm: Dict[str, str], n_chains: List[str], m_chains: List[str], nat_types: Dict[str, str], pred_types: Dict[str, str]
) -> bool:
    if len(n_chains) != len(m_chains) or set(cm.keys()) != set(n_chains):
        return False
    vals = list(cm.values())
    if len(set(vals)) != len(n_chains) or set(vals) != set(m_chains):
        return False
    return all(nat_types.get(nc) == pred_types.get(mc) for nc, mc in cm.items())


def _fail_rec(reason: str, expected_pr_ifaces: List[str], obs_pr: Optional[List[str]] = None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    obs = obs_pr or []
    d: Dict[str, Any] = {
        "complete_pr_interfaces": False,
        "reason": reason,
        "mapping_objective": "pr_dockq_equal_ONLY_never_pp",
        "exhaustive_all_maps_evaluated": False,
        "n_valid_bijections_evaluated": 0,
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


def score_one(
    pred_cif: str,
    native_model: Any,
    nat_types: Dict[str, str],
    native_info: Dict[str, Any],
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

    if sorted(nat_types.values()) != sorted(pred_types.values()):
        return _fail_rec("CHAIN_COUNT_OR_POLY_TYPE_MISMATCH", expected_pr_ifaces)

    # Strict exhaustive search over copy-class bijections ranked STRICTLY by `pr_dockq_equal` (NEVER `tdq`!)
    best_complete: Optional[Tuple[float, Tuple[Tuple[str, str], ...], Dict[str, Any], Dict[str, str]]] = None
    best_partial_obs: List[str] = []
    seen_maps = set()
    n_valid_eval = 0
    n_complete_found = 0

    for allow_mm in (0, 2, 5, 15, 50, 200):
        try:
            clusters, rev = group_chains(pred_model, native_model, m_chains, n_chains, allow_mm)
            raw_maps = []
            gen = get_all_chain_maps(clusters, {}, rev, m_chains, n_chains)
            for cm in gen:
                if _is_complete_type_bijection(cm, n_chains, m_chains, nat_types, pred_types):
                    raw_maps.append(dict(cm))
                    if len(raw_maps) > MAX_EXHAUSTIVE_BIJECTIONS:
                        return _fail_rec(
                            "EXCEEDED_EXHAUSTIVE_PERMUTATION_CAP_120", expected_pr_ifaces, best_partial_obs,
                            extra={"allow_mm_tier": allow_mm},
                        )
        except Exception:
            raw_maps = []

        if not raw_maps:
            continue

        found_complete_in_tier = False
        for cm in raw_maps:
            cm_key = tuple(sorted(cm.items()))
            if cm_key in seen_maps:
                continue
            seen_maps.add(cm_key)
            n_valid_eval += 1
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
            found_complete_in_tier = True
            n_complete_found += 1
            if best_complete is None or (pr_dq_mean > best_complete[0]) or (pr_dq_mean == best_complete[0] and cm_key < best_complete[1]):
                best_complete = (pr_dq_mean, cm_key, res, dict(cm))
        if found_complete_in_tier:
            break

    if best_complete is None:
        return _fail_rec(
            "INCOMPLETE_OR_NONFINITE_PR_INTERFACES", expected_pr_ifaces, best_partial_obs,
            extra={"exhaustive_all_maps_evaluated": True, "n_valid_bijections_evaluated": n_valid_eval},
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
        "mapping_objective": "pr_dockq_equal_ONLY_never_pp",
        "exhaustive_all_maps_evaluated": True,
        "n_valid_bijections_evaluated": n_valid_eval,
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
        out[item["tag"]] = score_one(item["path"], nat_model, nat_types, native_info)

    print(json.dumps({
        "schema": "dockq_card6_full_iface_worker_v1",
        "max_exhaustive_bijections": MAX_EXHAUSTIVE_BIJECTIONS,
        "mapping_objective": "pr_dockq_equal_ONLY_never_pp",
        "nat_types": nat_types,
        **native_info,
        "results": out,
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
