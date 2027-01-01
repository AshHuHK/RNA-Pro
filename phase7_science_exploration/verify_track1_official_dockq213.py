#!/usr/bin/env python3
"""Official DockQ 2.1.3 (frozen worker_v3) verification of ALL 70 Track 1 Diffusion-Time Physics Steering CIFs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
TRACK1_OUT = SCI_DIR / "track1_diffusion_steering" / "out" / "h800_pilot"

sys.path.insert(0, str(CARD6_DIR))
import dockq_card6_full_iface_worker_v3 as dw3  # type: ignore


def main() -> None:
    t0 = time.perf_counter()
    c6_eq_all = json.loads((SCI_DIR / "cache/c6_pred_equiv_12targets.json").read_text())
    c6_add7 = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())

    manifest = json.loads((TRACK1_OUT / "track1_h800_pilot_manifest.json").read_text())
    records = manifest["records"]

    # Cache loaded native models & equivalence classes per (cohort, tid)
    nat_cache: Dict[str, Any] = {}
    out_rows: List[Dict[str, Any]] = []

    print("=== OFFICIAL DOCKQ 2.1.3 VERIFICATION: TRACK 1 DIFFUSION-TIME PHYSICS STEERING (70 CIFs) ===", flush=True)
    cur_t = None
    for rec in records:
        coh, tid, pdb, tag = rec["cohort"], rec["tid"], rec["pdb"], rec["tag"]
        tkey = f"{coh}_{tid}"
        if tkey not in nat_cache:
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
            nat_model = dw3.load_PDB(str(ref_cif))
            nat_types = dw3.classify_chains(nat_model)
            nat_info = dw3.discover_expected_native_pr_interfaces_strict(nat_model, nat_types)
            nat_cache[tkey] = (nat_model, nat_types, nat_info, nat_eq, pred_eq, obs_off)

        nat_model, nat_types, nat_info, nat_eq, pred_eq, obs_off = nat_cache[tkey]
        if tkey != cur_t:
            cur_t = tkey
            print(f"\n--- {coh} {tid} ({pdb}) | Card Obs Official={obs_off:.4f} ---", flush=True)

        per_s: List[Dict[str, Any]] = []
        for s_i, cp_str in enumerate(rec["cifs"]):
            r = dw3.score_one(cp_str, nat_model, nat_types, nat_info, nat_eq, pred_eq)
            per_s.append({
                "sample": s_i,
                "pr_dockq_equal": r.get("pr_dockq_equal"),
                "pr_fnat_equal": r.get("pr_fnat_equal"),
                "pr_irmsd_equal": r.get("pr_irmsd_equal"),
                "pr_lrmsd_equal": r.get("pr_lrmsd_equal"),
                "complete": r.get("complete_pr_interfaces"),
                "reason": r.get("reason"),
            })

        dqs = [float(x["pr_dockq_equal"]) if x["pr_dockq_equal"] is not None else 0.0 for x in per_s]
        r_idx = int(rec["top1_by_rank_idx"])
        p_idx = int(rec["top1_by_phys_idx"])
        b_idx = int(np.argmax(dqs))

        row = {
            "cohort": coh,
            "tid": tid,
            "pdb": pdb,
            "tag": tag,
            "arm": rec["arm"],
            "obs_official": obs_off,
            "n_xl": rec["n_xl_pairs"],
            "n_rfm_bp": rec["n_rfm_bp"],
            "c2_sym": rec["c2_sym_active"],
            "o3p_breaks": rec["o3p_breaks"],
            "o3p_max_A": rec["o3p_max_A"],
            "c15_clashes": rec["c15_clashes"],
            "top1_rank_idx": r_idx,
            "top1_rank_dq": dqs[r_idx],
            "top1_rank_fnat": per_s[r_idx]["pr_fnat_equal"],
            "top1_rank_irmsd": per_s[r_idx]["pr_irmsd_equal"],
            "top1_phys_idx": p_idx,
            "top1_phys_dq": dqs[p_idx],
            "top1_phys_fnat": per_s[p_idx]["pr_fnat_equal"],
            "top1_phys_irmsd": per_s[p_idx]["pr_irmsd_equal"],
            "best5_idx": b_idx,
            "best5_dq": dqs[b_idx],
            "best5_fnat": per_s[b_idx]["pr_fnat_equal"],
            "best5_irmsd": per_s[b_idx]["pr_irmsd_equal"],
            "mean5_dq": round(float(np.mean(dqs)), 4),
            "per_sample": per_s,
            "diff_s": rec["diff_s"],
            "peak_vram_mb": rec["peak_vram_mb"],
        }
        out_rows.append(row)
        print(
            f"  {tag:20s} | rankTop1={row['top1_rank_dq']:.4f}(fn={row['top1_rank_fnat'] or 0:.2f},iR={row['top1_rank_irmsd'] or 99:5.1f}) | "
            f"physTop1={row['top1_phys_dq']:.4f}(fn={row['top1_phys_fnat'] or 0:.2f},iR={row['top1_phys_irmsd'] or 99:5.1f}) | "
            f"best5={row['best5_dq']:.4f} mean5={row['mean5_dq']:.4f} | o3p={row['o3p_breaks']} c15={row['c15_clashes']:2d}",
            flush=True,
        )

    out_path = TRACK1_OUT / "track1_official_dockq213_verified.json"
    out_path.write_text(
        json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "n_rows": len(out_rows), "rows": out_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
