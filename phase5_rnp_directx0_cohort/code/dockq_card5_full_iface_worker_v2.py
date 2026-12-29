#!/usr/bin/env python3
"""Phase 5 Card #5 Companion Full-Interface DockQ 2.1.3 Worker v2 (Closing Codex #1 §248.2 #2).

Supersedes v1 (b92848ae, retained untouched; historical df74dc9f untouched).
Key closure over v1:
  - Discovers `expected_native_pr_interfaces` directly from native inter-chain residue contacts
    (`get_residue_distances(c1, c2, "ref") < FNAT_THRESHOLD**2`, `nat_total > 0`) INDEPENDENTLY of whether
    DockQ self-comparison succeeds!
  - NEVER shrinks `expected_native_pr_interfaces` if native self-comparison returns NaN/None or omits a key;
    instead sets `native_self_check_ok = False`, records `native_self_anomalies`, retains the full expected
    interface set, and forces EVERY candidate to return `complete_pr_interfaces = False`,
    `reason = "NATIVE_SELF_INTERFACE_ANOMALY"`, `pr_dockq_equal = null` (`UNKNOWN`).
  - Also supports internal unit-test self-verification (`--self_test_nonfinite_stub`) to prove that a
    stubbed self-comparison returning `AB=1.0, BC=NaN` NEVER shrinks `expected_native_pr_interfaces` to `["AB"]`!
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
    """Determine COMPLETE native PR interface set from native contacts + verify self-comparison without shrinking."""
    n_chains = [c.id for c in native_model]
    # 1. Contact-based ground-truth expected PR interfaces (independent of self-DockQ finiteness!)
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

    # 2. Run native self-comparison and union any additional PR keys reported
    id_map = {c: c for c in n_chains}
    self_res, _ = self_runner(native_model, native_model, chain_map=id_map, capri_peptide=False)
    self_res = self_res or {}
    self_pr_keys = {
        k for k in self_res.keys()
        if len(k) == 2 and {nat_types.get(k[0], "?"), nat_types.get(k[1], "?")} == {"PROT", "RNA"}
    }
    expected_pr_ifaces = sorted(set(contact_pr.keys()) | self_pr_keys)

    # 3. Audit every expected PR interface in self-comparison — NEVER drop anomalies from expected_pr_ifaces!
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


def score_one(
    pred_cif: str,
    native_model: Any,
    nat_types: Dict[str, str],
    native_info: Dict[str, Any],
) -> Dict[str, Any]:
    expected_pr_ifaces: List[str] = native_info["expected_native_pr_interfaces"]

    if not native_info["native_self_check_ok"]:
        return {
            "complete_pr_interfaces": False,
            "reason": "NATIVE_SELF_INTERFACE_ANOMALY",
            "expected_native_pr_interfaces": expected_pr_ifaces,
            "observed_pr_interfaces": [],
            "missing_pr_interfaces": expected_pr_ifaces,
            "native_self_anomalies": native_info["native_self_anomalies"],
            "mapping_direction": "native_to_pred",
            "native_to_pred_chain_map": {},
            "pr_dockq_equal": None, "pr_fnat_equal": None, "pr_prec_equal": None,
            "pr_irmsd_equal": None, "pr_lrmsd_equal": None,
            "n_expected_pr_ifaces": len(expected_pr_ifaces), "n_observed_pr_ifaces": 0,
            "pr_interfaces": {}, "pp_interfaces": {},
        }

    pred_model = load_PDB(pred_cif)
    pred_types = classify_chains(pred_model)
    m_chains = [c.id for c in pred_model]
    n_chains = [c.id for c in native_model]

    if not expected_pr_ifaces:
        return {
            "complete_pr_interfaces": False, "reason": "NO_NATIVE_PR_INTERFACES",
            "expected_native_pr_interfaces": [], "observed_pr_interfaces": [], "missing_pr_interfaces": [],
            "mapping_direction": "native_to_pred", "native_to_pred_chain_map": {},
            "pr_dockq_equal": None, "pr_fnat_equal": None, "pr_prec_equal": None, "pr_irmsd_equal": None, "pr_lrmsd_equal": None,
            "n_expected_pr_ifaces": 0, "n_observed_pr_ifaces": 0, "pr_interfaces": {}, "pp_interfaces": {},
        }

    if sorted(nat_types.values()) != sorted(pred_types.values()):
        return {
            "complete_pr_interfaces": False, "reason": "CHAIN_COUNT_OR_POLY_TYPE_MISMATCH",
            "expected_native_pr_interfaces": expected_pr_ifaces, "observed_pr_interfaces": [], "missing_pr_interfaces": expected_pr_ifaces,
            "mapping_direction": "native_to_pred", "native_to_pred_chain_map": {},
            "pr_dockq_equal": None, "pr_fnat_equal": None, "pr_prec_equal": None, "pr_irmsd_equal": None, "pr_lrmsd_equal": None,
            "n_expected_pr_ifaces": len(expected_pr_ifaces), "n_observed_pr_ifaces": 0, "pr_interfaces": {}, "pp_interfaces": {},
        }

    best_complete: Optional[Tuple[float, Tuple[Tuple[str, str], ...], Dict[str, Any], Dict[str, str]]] = None
    best_partial_obs: List[str] = []
    seen_maps = set()

    for allow_mm in (0, 2, 5, 15, 50, 200):
        try:
            clusters, rev = group_chains(pred_model, native_model, m_chains, n_chains, allow_mm)
            maps = list(get_all_chain_maps(clusters, {}, rev, m_chains, n_chains))
        except Exception:
            maps = []
        found_complete = False
        for cm in maps[:500]:
            if not _is_complete_type_bijection(cm, n_chains, m_chains, nat_types, pred_types):
                continue
            cm_key = tuple(sorted(cm.items()))
            if cm_key in seen_maps:
                continue
            seen_maps.add(cm_key)
            res, tdq = run_on_all_native_interfaces(pred_model, native_model, chain_map=cm, capri_peptide=False)
            res = res or {}
            obs_pr = sorted(k for k in res.keys() if len(k) == 2 and {nat_types.get(k[0], "?"), nat_types.get(k[1], "?")} == {"PROT", "RNA"})
            if len(obs_pr) > len(best_partial_obs):
                best_partial_obs = obs_pr
            if obs_pr != expected_pr_ifaces:
                continue
            if any(_finite_or_none(res[k].get(fld)) is None for k in expected_pr_ifaces for fld in ("DockQ", "fnat", "iRMSD", "LRMSD")):
                continue
            found_complete = True
            tdq_f = float(tdq)
            if best_complete is None or (tdq_f > best_complete[0]) or (tdq_f == best_complete[0] and cm_key < best_complete[1]):
                best_complete = (tdq_f, cm_key, res, dict(cm))
        if found_complete:
            break

    if best_complete is None:
        return {
            "complete_pr_interfaces": False, "reason": "INCOMPLETE_OR_NONFINITE_PR_INTERFACES",
            "expected_native_pr_interfaces": expected_pr_ifaces,
            "observed_pr_interfaces": best_partial_obs,
            "missing_pr_interfaces": sorted(set(expected_pr_ifaces) - set(best_partial_obs)),
            "mapping_direction": "native_to_pred", "native_to_pred_chain_map": {},
            "pr_dockq_equal": None, "pr_fnat_equal": None, "pr_prec_equal": None, "pr_irmsd_equal": None, "pr_lrmsd_equal": None,
            "n_expected_pr_ifaces": len(expected_pr_ifaces), "n_observed_pr_ifaces": len(best_partial_obs),
            "pr_interfaces": {}, "pp_interfaces": {},
        }

    _, _, best_res, best_cm = best_complete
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
        "complete_pr_interfaces": True, "reason": "OK",
        "expected_native_pr_interfaces": expected_pr_ifaces,
        "observed_pr_interfaces": expected_pr_ifaces,
        "missing_pr_interfaces": [],
        "mapping_direction": "native_to_pred",
        "native_to_pred_chain_map": best_cm,
        "pr_dockq_equal": float(sum(pr_dqs) / n_pr),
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

    # Optional deterministic unit-test hook to prove non-finite self-comparison NEVER shrinks expected set (§248.2 #2)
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
        "schema": "dockq_card5_full_iface_worker_v2",
        "nat_types": nat_types,
        **native_info,
        "results": out,
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
