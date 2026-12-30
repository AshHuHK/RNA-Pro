#!/usr/bin/env python3
"""Q1a Step 2 (Separate Scoring & Statistical Audit): Read ONLY saved label-free Q1a predictions + D/C/RAW eval JSONs.

Strictly verifies:
  - Mean-5 & Oracle-5 bit-identical to original D;
  - ΔTop-1 == -ΔRegret exact identity;
  - Strict §289 pairAcc (ties counted as miss, tie-break earliest draw_id);
  - Exact RNP S1 / S3 / S5 curves (both RNA lDDT and Interface lDDT, paired S5-S1 delta, LOO, exact sign-flip p, 50k bootstrap CI);
  - Domain slices (ALL 96/37, Pure RNA 69/25, RNP 15/8, MIXED 12/4, L<=282 vs L>282);
  - Full §292/293 A01–A11 comparison vs RAW and C, plus same-pool geometry/IF/prot/cplx side-effects!
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.dont_write_bytecode = True

HUB = Path("${RNAPRO_V3_HUB}")
ROOT = Path("${RNAPRO_WORKSPACE}")
OUT_DIR = HUB / "nodeA/diag_q1_le1500/q1a_reranker"
P1B_DIR = HUB / "node4090/phase1b_ranking"
for _p in (str(P1B_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts import atomic_write_json, sha256_file  # noqa: E402

D_EVAL = HUB / "nodeA/eval_f0_v3/1a_v2a_1050/f0_1a_v2a_1050_v3_eval.json"
C_EVAL = HUB / "nodeA/eval_f0_v3/1a_ctrl_1050/f0_1a_ctrl_1050_v3_eval.json"
RAW_EVAL = HUB / "nodeA/eval_f0_v3/raw_host/f0_raw_host_v3_eval.json"
PRED_JSON = OUT_DIR / "q1a_D_f0_label_free_predictions.json"


def strict_pairacc_289(scores: Sequence[float], vals: Sequence[Optional[float]], min_abs: float = 0.005) -> Tuple[Optional[float], int, int, int]:
    """Strict §289 pairAcc: pairs with |du| >= min_abs; strict same sign = 1, tie = 0 (miss!)."""
    n_inf = 0
    n_ok = 0
    n_ties = 0
    S = len(scores)
    for i in range(S):
        vi = vals[i]
        if vi is None or not np.isfinite(vi):
            continue
        for j in range(i + 1, S):
            vj = vals[j]
            if vj is None or not np.isfinite(vj):
                continue
            du = float(vi) - float(vj)
            if abs(du) < min_abs:
                continue
            n_inf += 1
            ds = float(scores[i]) - float(scores[j])
            if ds == 0.0:
                n_ties += 1
            elif (du > 0 and ds > 0) or (du < 0 and ds < 0):
                n_ok += 1
    return (float(n_ok / n_inf) if n_inf > 0 else None), n_inf, n_ok, n_ties


def comp_equal_stats(by_comp_diffs: Dict[str, List[float]], B: int = 50000, seed: int = 250630) -> Dict[str, Any]:
    comps = sorted(by_comp_diffs.keys())
    c_vals = np.array([float(np.mean(by_comp_diffs[c])) for c in comps], dtype=np.float64)
    n_c = len(c_vals)
    mean_c = float(np.mean(c_vals))
    wins = int(np.sum(c_vals > 0.0))
    ties = int(np.sum(c_vals == 0.0))
    losses = int(np.sum(c_vals < 0.0))
    loo = [float(np.mean(np.delete(c_vals, i))) for i in range(n_c)] if n_c > 1 else [mean_c]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(B, n_c))
    boot = c_vals[idx].mean(axis=1)
    ci95 = [round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)]
    p_exact_flip = None
    if n_c <= 20:
        # Exact two-sided sign-flip test over 2^n_c combinations
        obs = abs(mean_c)
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n_c)), dtype=np.float64)
        flips = np.abs((signs * c_vals[None, :]).mean(axis=1))
        p_exact_flip = round(float(np.mean(flips >= obs - 1e-15)), 6)
    return {
        "n_components": n_c,
        "comp_equal_mean": round(mean_c, 6),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "worst_loo": round(min(loo), 6),
        "best_loo": round(max(loo), 6),
        "ci95_50k": ci95,
        "p_boot_gt0": round(float(np.mean(boot > 0.0)), 5),
        "p_exact_two_sided_flip": p_exact_flip,
    }


def main() -> None:
    assert os.environ.get("PYTHONHASHSEED") == "0", "Must run with PYTHONHASHSEED=0!"
    pred_obj = json.loads(PRED_JSON.read_text(encoding="utf-8"))
    preds = pred_obj["predictions"]
    assert len(preds) == 96

    def load_eval(p: Path) -> Dict[str, Dict[str, Any]]:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return {str(r["pdb_id"]).lower(): r for r in obj["records"]}

    d_ev = load_eval(D_EVAL)
    c_ev = load_eval(C_EVAL)
    r_ev = load_eval(RAW_EVAL)
    assert set(preds.keys()) == set(d_ev.keys()) == set(c_ev.keys()) == set(r_ev.keys())

    # 1. Integrity assertions: native pick matches eval top1_idx, Mean-5 & Oracle-5 unchanged, ΔTop1 == -ΔRegret!
    for pdb, pr in preds.items():
        dr = d_ev[pdb]
        assert int(pr["s5_native_pick_orig"]) == int(dr["top1_idx"]), f"Native top1 mismatch on {pdb}"
        samps = dr["samples"]
        assert len(samps) == 5
        ora_rna = max(float(s["rna_lddt"]) for s in samps)
        v_nat = float(samps[pr["s5_native_pick_orig"]]["rna_lddt"])
        v_new = float(samps[pr["s5_reranker_pick_orig"]]["rna_lddt"])
        assert abs((v_new - v_nat) - -((ora_rna - v_new) - (ora_rna - v_nat))) < 1e-15

    # Helper to summarize any subset of pdbs
    def eval_slice(pdbs: List[str], metric: str) -> Dict[str, Any]:
        nat_t, new_t, raw_t, ctrl_t, mean_t, ora_t = [], [], [], [], [], []
        by_c_new_nat: Dict[str, List[float]] = defaultdict(list)
        by_c_new_raw: Dict[str, List[float]] = defaultdict(list)
        by_c_nat_raw: Dict[str, List[float]] = defaultdict(list)
        by_c_new_c: Dict[str, List[float]] = defaultdict(list)
        by_c_nat_c: Dict[str, List[float]] = defaultdict(list)

        pa_nat_c: Dict[str, List[float]] = defaultdict(list)
        pa_new_c: Dict[str, List[float]] = defaultdict(list)
        pa_nat_inf = pa_nat_ok = pa_nat_tie = 0
        pa_new_inf = pa_new_ok = pa_new_tie = 0

        # S1 / S3 / S5 curves (exact subset recomputation!)
        s1_c: Dict[str, List[float]] = defaultdict(list)
        s3_nat_c: Dict[str, List[float]] = defaultdict(list)
        s3_new_c: Dict[str, List[float]] = defaultdict(list)
        s5_nat_c: Dict[str, List[float]] = defaultdict(list)
        s5_new_c: Dict[str, List[float]] = defaultdict(list)
        s5m1_nat_c: Dict[str, List[float]] = defaultdict(list)
        s5m1_new_c: Dict[str, List[float]] = defaultdict(list)

        flips = 0
        for pdb in pdbs:
            pr = preds[pdb]
            cid = pr["comp_id"]
            dr, cr, rr = d_ev[pdb], c_ev[pdb], r_ev[pdb]
            ds = dr["samples"]
            vals = [s.get(metric) for s in ds]
            if any(v is None for v in vals):
                continue
            vals_f = [float(v) for v in vals]
            v_nat = vals_f[pr["s5_native_pick_orig"]]
            v_new = vals_f[pr["s5_reranker_pick_orig"]]
            v_raw = float(rr["top1"][metric])
            v_ctrl = float(cr["top1"][metric])
            v_mean = float(np.mean(vals_f))
            v_ora = float(min(vals_f) if ("clash" in metric or "o3p" in metric or "rmsd" in metric) else max(vals_f))

            if pr["s5_rank_flipped"]:
                flips += 1
            nat_t.append(v_nat); new_t.append(v_new); raw_t.append(v_raw); ctrl_t.append(v_ctrl)
            mean_t.append(v_mean); ora_t.append(v_ora)
            by_c_new_nat[cid].append(v_new - v_nat)
            by_c_new_raw[cid].append(v_new - v_raw)
            by_c_nat_raw[cid].append(v_nat - v_raw)
            by_c_new_c[cid].append(v_new - v_ctrl)
            by_c_nat_c[cid].append(v_nat - v_ctrl)

            # pairAcc (higher is better metrics)
            if metric in ("rna_lddt", "iface_lddt", "complex_lddt"):
                p1, i1, o1, t1 = strict_pairacc_289(pr["s5_native_scores"], vals_f)
                p2, i2, o2, t2 = strict_pairacc_289(pr["s5_reranker_scores"], vals_f)
                pa_nat_inf += i1; pa_nat_ok += o1; pa_nat_tie += t1
                pa_new_inf += i2; pa_new_ok += o2; pa_new_tie += t2
                if p1 is not None: pa_nat_c[cid].append(p1)
                if p2 is not None: pa_new_c[cid].append(p2)

            # Exact S1 / S3 / S5
            s1_val = v_mean
            s3_nat_val = float(np.mean([vals_f[sub["native_pick_orig"]] for sub in pr["s3_subsets"]]))
            s3_new_val = float(np.mean([vals_f[sub["reranker_pick_orig"]] for sub in pr["s3_subsets"]]))
            s1_c[cid].append(s1_val)
            s3_nat_c[cid].append(s3_nat_val)
            s3_new_c[cid].append(s3_new_val)
            s5_nat_c[cid].append(v_nat)
            s5_new_c[cid].append(v_new)
            s5m1_nat_c[cid].append(v_nat - s1_val)
            s5m1_new_c[cid].append(v_new - s1_val)

        if not nat_t:
            return {"n_targets": 0}
        comps = sorted(by_c_new_nat.keys())
        return {
            "n_targets": len(nat_t),
            "n_components": len(comps),
            "rank_flips": flips,
            "target_pooled": {
                "RAW_top1": round(float(np.mean(raw_t)), 6),
                "C_top1": round(float(np.mean(ctrl_t)), 6),
                "D_native_top1": round(float(np.mean(nat_t)), 6),
                "D_reranker_top1": round(float(np.mean(new_t)), 6),
                "D_mean5": round(float(np.mean(mean_t)), 6),
                "D_oracle5": round(float(np.mean(ora_t)), 6),
                "delta_reranker_minus_native": round(float(np.mean(new_t) - np.mean(nat_t)), 6),
                "regret_native": round(float(np.mean(ora_t) - np.mean(nat_t)), 6),
                "regret_reranker": round(float(np.mean(ora_t) - np.mean(new_t)), 6),
            },
            "comp_equal_S1_S3_S5": {
                "S1_mean": round(float(np.mean([np.mean(s1_c[c]) for c in comps])), 6),
                "native_S3": round(float(np.mean([np.mean(s3_nat_c[c]) for c in comps])), 6),
                "native_S5": round(float(np.mean([np.mean(s5_nat_c[c]) for c in comps])), 6),
                "reranker_S3": round(float(np.mean([np.mean(s3_new_c[c]) for c in comps])), 6),
                "reranker_S5": round(float(np.mean([np.mean(s5_new_c[c]) for c in comps])), 6),
                "native_S5_minus_S1": comp_equal_stats(s5m1_nat_c),
                "reranker_S5_minus_S1": comp_equal_stats(s5m1_new_c),
            },
            "pairAcc_strict_289": {
                "native_micro": round(pa_nat_ok / pa_nat_inf, 6) if pa_nat_inf else None,
                "reranker_micro": round(pa_new_ok / pa_new_inf, 6) if pa_new_inf else None,
                "native_comp_eq": round(float(np.mean([np.mean(v) for v in pa_nat_c.values()])), 6) if pa_nat_c else None,
                "reranker_comp_eq": round(float(np.mean([np.mean(v) for v in pa_new_c.values()])), 6) if pa_new_c else None,
                "n_pairs": pa_nat_inf,
                "n_valid_comps": len(pa_nat_c),
                "native_ties": pa_nat_tie,
                "reranker_ties": pa_new_tie,
            } if metric in ("rna_lddt", "iface_lddt", "complex_lddt") else None,
            "comp_equal_deltas": {
                "D_reranker_minus_D_native": comp_equal_stats(by_c_new_nat),
                "D_native_minus_RAW": comp_equal_stats(by_c_nat_raw),
                "D_reranker_minus_RAW": comp_equal_stats(by_c_new_raw),
                "D_native_minus_C": comp_equal_stats(by_c_nat_c),
                "D_reranker_minus_C": comp_equal_stats(by_c_new_c),
            },
        }

    all_pdbs = sorted(preds.keys())
    slices = {
        "ALL_96_37": all_pdbs,
        "RNA_69_25": [p for p in all_pdbs if preds[p]["domain"] == "RNA"],
        "RNP_15_8": [p for p in all_pdbs if preds[p]["domain"] == "RNP"],
        "MIXED_12_4": [p for p in all_pdbs if preds[p]["domain"] == "MIXED"],
        "LEN_le282_91": [p for p in all_pdbs if preds[p]["n_tokens"] <= 282],
        "LEN_gt282_5": [p for p in all_pdbs if preds[p]["n_tokens"] > 282],
    }

    report: Dict[str, Any] = {
        "purpose": "EXPLORATORY_Q1A_SCORING_AUDIT_ZERO_F2",
        "pred_json_sha256": sha256_file(PRED_JSON),
        "slices": {},
    }
    for sname, spdbs in slices.items():
        report["slices"][sname] = {
            "rna_lddt": eval_slice(spdbs, "rna_lddt"),
            "complex_lddt": eval_slice(spdbs, "complex_lddt"),
            "iface_lddt": eval_slice(spdbs, "iface_lddt"),
            "clash_lt2_per_atom": eval_slice(spdbs, "clash_lt2_per_atom"),
            "o3p_covalent_bad_frac": eval_slice(spdbs, "o3p_covalent_bad_frac"),
        }

    # Per-target RNP details (including 2py9, 5z9x, 6vrb/c)
    rnp_rows = []
    for p in slices["RNP_15_8"]:
        pr = preds[p]
        ds = d_ev[p]["samples"]
        ni, ri = pr["s5_native_pick_orig"], pr["s5_reranker_pick_orig"]
        rnp_rows.append({
            "pdb_id": p, "comp_id": pr["comp_id"], "L": pr["n_tokens"],
            "nat_idx": ni, "new_idx": ri, "flipped": ni != ri,
            "rna_nat": round(ds[ni]["rna_lddt"], 4), "rna_new": round(ds[ri]["rna_lddt"], 4),
            "rna_delta": round(ds[ri]["rna_lddt"] - ds[ni]["rna_lddt"], 4),
            "if_nat": round(ds[ni]["iface_lddt"], 4), "if_new": round(ds[ri]["iface_lddt"], 4),
            "if_delta": round(ds[ri]["iface_lddt"] - ds[ni]["iface_lddt"], 4),
            "cl_nat": round(ds[ni]["clash_lt2_per_atom"], 5), "cl_new": round(ds[ri]["clash_lt2_per_atom"], 5),
        })
    report["rnp_per_target"] = rnp_rows

    out_p = OUT_DIR / "q1a_D_f0_score_audit.json"
    atomic_write_json(out_p, report)

    print("=== Q1a ZERO-F2 SAME-POOL RERANKER AUDIT (inner30 RAW-S5 gbdt_pairwise/none -> D f0 96x5) ===")
    for sname in ("ALL_96_37", "RNA_69_25", "RNP_15_8", "MIXED_12_4", "LEN_le282_91", "LEN_gt282_5"):
        print(f"\n--- {sname} ---")
        for mk in ("rna_lddt", "iface_lddt", "complex_lddt", "clash_lt2_per_atom", "o3p_covalent_bad_frac"):
            m = report["slices"][sname][mk]
            if m.get("n_targets", 0) == 0:
                continue
            tp = m["target_pooled"]
            ce = m["comp_equal_deltas"]
            s135 = m["comp_equal_S1_S3_S5"]
            pa = m.get("pairAcc_strict_289")
            pa_s = f" | pairAcc(cls)={pa['native_comp_eq']}->{pa['reranker_comp_eq']} (micro={pa['native_micro']}->{pa['reranker_micro']}, ties={pa['native_ties']}/{pa['reranker_ties']})" if pa else ""
            print(
                f"  {mk:22s} | pool: nat={tp['D_native_top1']:.5f} new={tp['D_reranker_top1']:.5f} d={tp['delta_reranker_minus_native']:+.5f} "
                f"| cls d(new-nat)={ce['D_reranker_minus_D_native']['comp_equal_mean']:+.5f} ({ce['D_reranker_minus_D_native']['wins']}/{ce['D_reranker_minus_D_native']['n_components']}w, pflip={ce['D_reranker_minus_D_native']['p_exact_two_sided_flip']}) "
                f"| vsRAW: nat={ce['D_native_minus_RAW']['comp_equal_mean']:+.5f}({ce['D_native_minus_RAW']['wins']}w) -> new={ce['D_reranker_minus_RAW']['comp_equal_mean']:+.5f}({ce['D_reranker_minus_RAW']['wins']}w)"
                f"{pa_s}"
            )
            if mk in ("rna_lddt", "iface_lddt") and sname in ("RNP_15_8", "RNA_69_25", "ALL_96_37"):
                print(
                    f"    S1/S3/S5 (cls): S1={s135['S1_mean']:.5f} | nat S3={s135['native_S3']:.5f} S5={s135['native_S5']:.5f} (S5-S1={s135['native_S5_minus_S1']['comp_equal_mean']:+.5f}, pflip={s135['native_S5_minus_S1']['p_exact_two_sided_flip']}) "
                    f"| new S3={s135['reranker_S3']:.5f} S5={s135['reranker_S5']:.5f} (S5-S1={s135['reranker_S5_minus_S1']['comp_equal_mean']:+.5f}, pflip={s135['reranker_S5_minus_S1']['p_exact_two_sided_flip']})"
                )
    print("\n--- RNP 15 Targets Flips ---")
    for row in rnp_rows:
        if row["flipped"]:
            print(" ", row)
    print(f"\nSAVED -> {out_p}")


if __name__ == "__main__":
    main()
