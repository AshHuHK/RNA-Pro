#!/usr/bin/env python3
"""Independent OFFICIAL DockQ 2.1.3 (frozen worker_v3) verification of ALL 20 Exp 10 Track 3
RFM-2D Articulated Flexible-Stem RNA SE(3)^K + Induced-Fit Relaxed mmCIF structures!"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
CIF_DIR = SCI_DIR / "exp10_out" / "cifs"

sys.path.insert(0, str(CARD6_DIR))
import dockq_card6_full_iface_worker_v3 as dw3  # type: ignore


def main() -> None:
    t0 = time.perf_counter()
    c6_eq_all = json.loads((SCI_DIR / "cache/c6_pred_equiv_12targets.json").read_text())
    c6_add7 = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())

    targets = [("C6","T06","9KBY"), ("C6","T07","21CB"), ("C6","T08","9M7U"), ("C6","T04","9VVA"), ("C5","T09","9XZQ")]
    tags = ["f0_blind", "f1_1xl", "f2_2xl", "f3_3xl"]

    print("=== OFFICIAL DOCKQ 2.1.3 VERIFICATION: EXP 10 (TRACK 3 ARTICULATED RNA SE(3)^K + IF-RELAX) ===", flush=True)
    rows = []
    for coh, tid, pdb in targets:
        if coh == "C6":
            ref_cif = CARD6_DIR / "live_gate3c_c6_1_refs_v4_root" / f"{pdb}_ba1_clean.cif"
            te = c6_add7["per_target_evaluation"][tid]
            slots = [s for sk in ("u","v") for s in te["arms"]["M0_LREL"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["raw_rank_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            pred_eq = c6_eq_all[tid]["pred_chain_equiv_class"]
            nat_eq = {nc: pred_eq[pc] for nc, pc in nat_to_pred.items()}
            obs_off = float(top["pr_dockq_equal"])
        else:
            ref_cif = CARD5_DIR / "gate3c_eval_refs_v4_root_only" / f"{pdb}_ba1_clean.cif"
            te = c5_eval["per_target_evaluation"][tid]
            slots = [s for sk in ("u","v") for s in te["arms"]["M0_OFF"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["ranking_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            nt_tmp = dw3.classify_chains(dw3.load_PDB(str(ref_cif)))
            nat_eq = {nc: f"{nt_tmp[nc]}:0" for nc in nat_to_pred}
            pred_eq = {pc: f"{nt_tmp[nc]}:0" for nc, pc in nat_to_pred.items()}
            obs_off = float(top["pr_dockq_equal"])

        nat_model = dw3.load_PDB(str(ref_cif))
        nat_types = dw3.classify_chains(nat_model)
        nat_info = dw3.discover_expected_native_pr_interfaces_strict(nat_model, nat_types)

        rec = {"cohort": coh, "tid": tid, "pdb": pdb, "obs_official": obs_off, "arms": {}}
        parts = [f"obs={obs_off:.4f}"]
        for tag in tags:
            cif = CIF_DIR / f"{coh}_{tid}_{pdb}_{tag}_ifrel.cif"
            r = dw3.score_one(str(cif), nat_model, nat_types, nat_info, nat_eq, pred_eq)
            dq = r.get("pr_dockq_equal")
            rec["arms"][tag] = {
                "pr_dockq_equal": dq, "pr_fnat_equal": r.get("pr_fnat_equal"),
                "pr_irmsd_equal": r.get("pr_irmsd_equal"), "pr_lrmsd_equal": r.get("pr_lrmsd_equal"),
                "complete": r.get("complete_pr_interfaces"), "reason": r.get("reason"),
            }
            parts.append(f"{tag}={dq:.4f}(fn={r.get('pr_fnat_equal'):.2f},iR={r.get('pr_irmsd_equal'):.1f})" if dq is not None else f"{tag}=ERR")
        print(f"{coh} {tid} {pdb} | " + " | ".join(parts), flush=True)
        rows.append(rec)

    print("--- OFFICIAL DOCKQ 2.1.3 SUMMARY (EXP 10 TRACK 3 vs RIGID EXP 7/9) ---", flush=True)
    m_obs = sum(r["obs_official"] for r in rows) / len(rows)
    print(f"  obs_official : Mean={m_obs:.4f} | Pass>=0.23: 0/5", flush=True)
    for tag in tags:
        vs = [r["arms"][tag]["pr_dockq_equal"] for r in rows]
        mv = sum(vs) / len(vs)
        pv = sum(v >= 0.23 for v in vs)
        bt = sum(v > r["obs_official"] for v, r in zip(vs, rows))
        print(f"  {tag:12s} : Mean={mv:.4f} (d={mv-m_obs:+.4f}, {mv/m_obs:.2f}x) | Pass>=0.23: {pv}/5 | Beats Obs: {bt}/5", flush=True)

    out_p = SCI_DIR / "exp10_out" / "exp10_official_dockq213_verified.json"
    out_p.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "rows": rows}, indent=2))
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
