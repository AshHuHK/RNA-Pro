#!/usr/bin/env python3
"""Official DockQ 2.1.3 (frozen worker_v3) verification of Track 1C (wave12 or wave3) CIFs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")

sys.path.insert(0, str(CARD6_DIR))
import dockq_card6_full_iface_worker_v3 as dw3  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=["wave12", "wave3"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = SCI_DIR / "track1_diffusion_steering" / "out" / f"h800_track1c_{args.wave}"
    manifest = json.loads((out_dir / f"track1c_{args.wave}_manifest.json").read_text())
    records = manifest["records"]

    c6_eq_all = json.loads((SCI_DIR / "cache/c6_pred_equiv_12targets.json").read_text())
    c6_add7 = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())

    nat_cache: Dict[str, Any] = {}
    out_rows: List[Dict[str, Any]] = []
    print(f"=== OFFICIAL DOCKQ 2.1.3 VERIFICATION: TRACK 1C ({args.wave}) ===", flush=True)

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
                "o3p": rec["o3p_per_sample"][s_i],
                "c15": rec["c15_per_sample"][s_i],
                "complete": r.get("complete_pr_interfaces"),
                "reason": r.get("reason"),
            })

        dqs = [float(x["pr_dockq_equal"]) if x["pr_dockq_equal"] is not None else 0.0 for x in per_s]
        p_i = int(rec["top1_by_phys_idx"])
        pi_i = int(rec["top1_by_pi_idx"])
        r_i = int(rec["top1_by_rank_idx"])
        b_i = int(np.argmax(dqs))
        n_pass = sum(v >= 0.23 and per_s[k]["o3p"] == 0 for k, v in enumerate(dqs))

        row = {
            "cohort": coh, "tid": tid, "pdb": pdb, "tag": tag, "kind": rec["kind"],
            "mask_mode": rec["mask_mode"], "n_sample": rec["n_sample"], "n_xl": rec["n_xl"],
            "obs_official": obs_off,
            "physTop1": per_s[p_i], "piTop1": per_s[pi_i], "rankTop1": per_s[r_i], "bestN": per_s[b_i],
            "meanN_dq": round(float(np.mean(dqs)), 4), "n_clean_pass": n_pass,
            "per_sample": per_s, "diff_s": rec["diff_s"], "peak_vram_mb": rec["peak_vram_mb"],
        }
        out_rows.append(row)
        print(
            f"  {tag:32s} | physTop={dqs[p_i]:.4f}(fn={per_s[p_i]['pr_fnat_equal'] or 0:.2f},iR={per_s[p_i]['pr_irmsd_equal'] or 99:4.1f},o3p={per_s[p_i]['o3p']},c15={per_s[p_i]['c15']:2d}) | "
            f"piTop={dqs[pi_i]:.4f}(fn={per_s[pi_i]['pr_fnat_equal'] or 0:.2f},o3p={per_s[pi_i]['o3p']},c15={per_s[pi_i]['c15']:2d}) | "
            f"rankTop={dqs[r_i]:.4f} | bestN={dqs[b_i]:.4f}(o3p={per_s[b_i]['o3p']},c15={per_s[b_i]['c15']:2d}) pass={n_pass}/{rec['n_sample']}",
            flush=True,
        )

    out_path = out_dir / f"track1c_{args.wave}_official_dockq213_verified.json"
    out_path.write_text(
        json.dumps({"wave": args.wave, "wall_s": round(time.perf_counter() - t0, 2), "rows": out_rows}, indent=2) + "\n"
    )
    print(f"\nSaved -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
