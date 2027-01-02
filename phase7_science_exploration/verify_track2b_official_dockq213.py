#!/usr/bin/env python3
"""Official DockQ 2.1.3 verification of ALL 120 Track 2B Post-IF-Relax Blind FFT Modes (CPU-only)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
OUT_DIR = SCI_DIR / "track2_blind_fine_physics" / "out_track2b_post_ifrel"

sys.path.insert(0, str(CARD6_DIR))
import dockq_card6_full_iface_worker_v3 as dw3  # type: ignore


def main() -> None:
    t0 = time.perf_counter()
    data = json.loads((OUT_DIR / "track2b_post_ifrel_blind_results.json").read_text())
    c6_eq_all = json.loads((SCI_DIR / "cache/c6_pred_equiv_12targets.json").read_text())
    c6_add7 = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())

    print("=== OFFICIAL DOCKQ 2.1.3 VERIFICATION: TRACK 2B (100% BLIND POST-IF-RELAX, 120 COMPLEXES) ===", flush=True)
    sel_keys = ["P1_PostPi", "P2_PostFine4", "P3_PostThermo", "P4_PostPiPlusEnt"]
    feat_keys = ["t2_pi_post", "n_hb_post", "neg_dh_post", "n_cont_post", "neg_strain", "neg_c20_post"]

    agg_top1 = {k: [] for k in sel_keys}
    agg_top5 = {k: [] for k in sel_keys}
    agg_rho_sel = {k: [] for k in sel_keys}
    agg_rho_feat = {k: [] for k in feat_keys}
    obs_list = []
    pool_best = []
    out_targets = []

    for trow in data["targets"]:
        coh, tid, pdb = trow["cohort"], trow["tid"], trow["pdb"]
        if coh == "C6":
            ref_cif = CARD6_DIR / "live_gate3c_c6_1_refs_v4_root" / f"{pdb}_ba1_clean.cif"
            te = c6_add7["per_target_evaluation"][tid]
            slots = [s for sk in ("u", "v") for s in te["arms"]["M0_LREL"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["raw_rank_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            pred_eq = c6_eq_all[tid]["pred_chain_equiv_class"]
            nat_eq = {nc: pred_eq[pc] for nc, pc in nat_to_pred.items()}
            obs_off = float(top["pr_dockq_equal"])
        else:
            ref_cif = CARD5_DIR / "gate3c_eval_refs_v4_root_only" / f"{pdb}_ba1_clean.cif"
            te = c5_eval["per_target_evaluation"][tid]
            slots = [s for sk in ("u", "v") for s in te["arms"]["M0_OFF"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["ranking_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            nt_tmp = dw3.classify_chains(dw3.load_PDB(str(ref_cif)))
            nat_eq = {nc: f"{nt_tmp[nc]}:0" for nc in nat_to_pred}
            pred_eq = {pc: f"{nt_tmp[nc]}:0" for nc, pc in nat_to_pred.items()}
            obs_off = float(top["pr_dockq_equal"])

        obs_list.append(obs_off)
        nat_model = dw3.load_PDB(str(ref_cif))
        nat_types = dw3.classify_chains(nat_model)
        nat_info = dw3.discover_expected_native_pr_interfaces_strict(nat_model, nat_types)

        mode_dq_map: Dict[int, float] = {}
        mode_fn_map: Dict[int, float] = {}
        for m in trow["modes"]:
            r = dw3.score_one(m["cif"], nat_model, nat_types, nat_info, nat_eq, pred_eq)
            dq = float(r.get("pr_dockq_equal") or 0.0)
            fn = float(r.get("pr_fnat_equal") or 0.0)
            m["official_dockq"] = round(dq, 4)
            m["official_fnat"] = round(fn, 4)
            m["official_irmsd"] = round(float(r.get("pr_irmsd_equal") or 99.0), 3)
            mode_dq_map[m["mode_idx"]] = dq
            mode_fn_map[m["mode_idx"]] = fn

        dqs = np.asarray([m["official_dockq"] for m in trow["modes"]], dtype=np.float64)
        pool_best.append(float(np.max(dqs)))

        rhos_feat = {}
        for fk in feat_keys:
            vals = np.asarray([m["feats"][fk] for m in trow["modes"]], dtype=np.float64)
            rho = float(spearmanr(vals, dqs).statistic) if np.std(vals) > 1e-9 else 0.0
            rhos_feat[fk] = round(rho, 4)
            agg_rho_feat[fk].append(rho)

        sel_summary = {}
        parts = [f"obs={obs_off:.4f}", f"best24={float(np.max(dqs)):.4f}"]
        for sk in sel_keys:
            m1 = trow["top1_by_selector"][sk]
            m5 = trow["top5_by_selector"][sk]
            dq1 = mode_dq_map[m1]
            dq5 = max(mode_dq_map[x] for x in m5)
            sv = np.asarray([m["post_scores"][sk] for m in trow["modes"]], dtype=np.float64)
            rho = float(spearmanr(sv, dqs).statistic) if np.std(sv) > 1e-9 else 0.0
            agg_top1[sk].append(dq1)
            agg_top5[sk].append(dq5)
            agg_rho_sel[sk].append(rho)
            sel_summary[sk] = {"top1_mode": m1, "top1_dq": round(dq1, 4), "top1_fnat": round(mode_fn_map[m1], 3), "top5_best_dq": round(dq5, 4), "rho": round(rho, 4)}
            parts.append(f"{sk}={dq1:.4f}(t5={dq5:.4f})")

        print(f"{coh} {tid} {pdb} | " + " | ".join(parts), flush=True)
        out_targets.append({
            "cohort": coh, "tid": tid, "pdb": pdb, "obs_official": obs_off,
            "best24_official": round(float(np.max(dqs)), 4),
            "selectors": sel_summary, "feature_rhos": rhos_feat,
            "top5_by_selector": trow["top5_by_selector"],
            "modes": trow["modes"],
        })

    m_obs = float(np.mean(obs_list))
    print(f"\n=== 5-TARGET OFFICIAL DOCKQ 2.1.3 SUMMARY (Obs={m_obs:.4f}, Best-24 Pool={np.mean(pool_best):.4f}) ===", flush=True)
    for sk in sel_keys:
        m1 = float(np.mean(agg_top1[sk]))
        m5 = float(np.mean(agg_top5[sk]))
        mr = float(np.mean(agg_rho_sel[sk]))
        beats = sum(v > o for v, o in zip(agg_top1[sk], obs_list))
        print(f"  {sk:18s} | Top1={m1:.4f} ({m1/m_obs:.2f}x, beats={beats}/5) | Top5={m5:.4f} ({m5/m_obs:.2f}x) | mean_rho={mr:+.4f}", flush=True)
    print("  Post-IF feature mean Spearman rho across 5 targets:", {k: round(float(np.mean(v)), 4) for k, v in agg_rho_feat.items()}, flush=True)

    out_p = OUT_DIR / "track2b_official_dockq213_verified.json"
    out_p.write_text(json.dumps({
        "wall_s": round(time.perf_counter() - t0, 2),
        "obs_mean": round(m_obs, 4),
        "best24_mean": round(float(np.mean(pool_best)), 4),
        "selector_summary": {
            sk: {
                "top1_mean": round(float(np.mean(agg_top1[sk])), 4),
                "top5_mean": round(float(np.mean(agg_top5[sk])), 4),
                "mean_rho": round(float(np.mean(agg_rho_sel[sk])), 4),
                "beats_obs": sum(v > o for v, o in zip(agg_top1[sk], obs_list)),
            } for sk in sel_keys
        },
        "feature_mean_rhos": {k: round(float(np.mean(v)), 4) for k, v in agg_rho_feat.items()},
        "targets": out_targets,
    }, indent=2) + "\n")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
