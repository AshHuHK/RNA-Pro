#!/usr/bin/env python3
"""One-shot batched OFFICIAL DockQ 2.1.3 (frozen `dockq_card6_full_iface_worker_v3.py`)
independent verification of ALL rescued & induced-fit-relaxed mmCIF structures from:
  - Exp 7: 9KBY, 21CB, 9M7U, 9VVA, 9XZQ (obs, a1_ifrel, a4_ifrel, a6_ifrel)
  - Exp 8: 9V7X (obs, C2_1XL_per_iface_NS_ifrel), 9XZS (obs, 2XL_per_copy_NS_ifrel)
  - Exp 9: 9KBY, 21CB, 9M7U, 9VVA, 9XZQ (3xl12_ns_rigid, 3xl12_ns_ifrel, 10slot_3xl12_ifrel)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

CARD5_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0")
CARD6_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")

sys.path.insert(0, str(CARD6_DIR))
import dockq_card6_full_iface_worker_v3 as dw3  # type: ignore


def main() -> None:
    t0 = time.perf_counter()
    c6_eq_all = json.loads((SCI_DIR / "cache/c6_pred_equiv_12targets.json").read_text())
    c6_add7 = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())

    jobs = [
        ("C6", "T06", "9KBY", [
            ("obs", SCI_DIR / "exp7_out/cifs/C6_T06_9KBY_obs.cif"),
            ("e7_a1_blind_if", SCI_DIR / "exp7_out/cifs/C6_T06_9KBY_a1_ifrel.cif"),
            ("e7_a4_1xl_if", SCI_DIR / "exp7_out/cifs/C6_T06_9KBY_a4_ifrel.cif"),
            ("e7_a6_2xl_if", SCI_DIR / "exp7_out/cifs/C6_T06_9KBY_a6_ifrel.cif"),
            ("e9_3xl12_rigid", SCI_DIR / "exp9_out/cifs/C6_T06_9KBY_3xl12_ns_rigid.cif"),
            ("e9_3xl12_if", SCI_DIR / "exp9_out/cifs/C6_T06_9KBY_3xl12_ns_ifrel.cif"),
            ("e9_10slot_if", SCI_DIR / "exp9_out/cifs/C6_T06_9KBY_10slot_3xl12_ifrel.cif"),
        ]),
        ("C6", "T07", "21CB", [
            ("obs", SCI_DIR / "exp7_out/cifs/C6_T07_21CB_obs.cif"),
            ("e7_a1_blind_if", SCI_DIR / "exp7_out/cifs/C6_T07_21CB_a1_ifrel.cif"),
            ("e7_a4_1xl_if", SCI_DIR / "exp7_out/cifs/C6_T07_21CB_a4_ifrel.cif"),
            ("e7_a6_2xl_if", SCI_DIR / "exp7_out/cifs/C6_T07_21CB_a6_ifrel.cif"),
            ("e9_3xl12_rigid", SCI_DIR / "exp9_out/cifs/C6_T07_21CB_3xl12_ns_rigid.cif"),
            ("e9_3xl12_if", SCI_DIR / "exp9_out/cifs/C6_T07_21CB_3xl12_ns_ifrel.cif"),
            ("e9_10slot_if", SCI_DIR / "exp9_out/cifs/C6_T07_21CB_10slot_3xl12_ifrel.cif"),
        ]),
        ("C6", "T08", "9M7U", [
            ("obs", SCI_DIR / "exp7_out/cifs/C6_T08_9M7U_obs.cif"),
            ("e7_a1_blind_if", SCI_DIR / "exp7_out/cifs/C6_T08_9M7U_a1_ifrel.cif"),
            ("e7_a4_1xl_if", SCI_DIR / "exp7_out/cifs/C6_T08_9M7U_a4_ifrel.cif"),
            ("e7_a6_2xl_if", SCI_DIR / "exp7_out/cifs/C6_T08_9M7U_a6_ifrel.cif"),
            ("e9_3xl12_rigid", SCI_DIR / "exp9_out/cifs/C6_T08_9M7U_3xl12_ns_rigid.cif"),
            ("e9_3xl12_if", SCI_DIR / "exp9_out/cifs/C6_T08_9M7U_3xl12_ns_ifrel.cif"),
            ("e9_10slot_if", SCI_DIR / "exp9_out/cifs/C6_T08_9M7U_10slot_3xl12_ifrel.cif"),
        ]),
        ("C6", "T04", "9VVA", [
            ("obs", SCI_DIR / "exp7_out/cifs/C6_T04_9VVA_obs.cif"),
            ("e7_a1_blind_if", SCI_DIR / "exp7_out/cifs/C6_T04_9VVA_a1_ifrel.cif"),
            ("e7_a4_1xl_if", SCI_DIR / "exp7_out/cifs/C6_T04_9VVA_a4_ifrel.cif"),
            ("e7_a6_2xl_if", SCI_DIR / "exp7_out/cifs/C6_T04_9VVA_a6_ifrel.cif"),
            ("e9_3xl12_rigid", SCI_DIR / "exp9_out/cifs/C6_T04_9VVA_3xl12_ns_rigid.cif"),
            ("e9_3xl12_if", SCI_DIR / "exp9_out/cifs/C6_T04_9VVA_3xl12_ns_ifrel.cif"),
            ("e9_10slot_if", SCI_DIR / "exp9_out/cifs/C6_T04_9VVA_10slot_3xl12_ifrel.cif"),
        ]),
        ("C5", "T09", "9XZQ", [
            ("obs", SCI_DIR / "exp7_out/cifs/C5_T09_9XZQ_obs.cif"),
            ("e7_a1_blind_if", SCI_DIR / "exp7_out/cifs/C5_T09_9XZQ_a1_ifrel.cif"),
            ("e7_a4_1xl_if", SCI_DIR / "exp7_out/cifs/C5_T09_9XZQ_a4_ifrel.cif"),
            ("e7_a6_2xl_if", SCI_DIR / "exp7_out/cifs/C5_T09_9XZQ_a6_ifrel.cif"),
            ("e9_3xl12_rigid", SCI_DIR / "exp9_out/cifs/C5_T09_9XZQ_3xl12_ns_rigid.cif"),
            ("e9_3xl12_if", SCI_DIR / "exp9_out/cifs/C5_T09_9XZQ_3xl12_ns_ifrel.cif"),
            ("e9_10slot_if", SCI_DIR / "exp9_out/cifs/C5_T09_9XZQ_10slot_3xl12_ifrel.cif"),
        ]),
        ("C6", "T12", "9V7X", [
            ("obs", SCI_DIR / "exp8_out/cifs/C6_T12_9V7X_obs.cif"),
            ("e8_c2_1xl_if", SCI_DIR / "exp8_out/cifs/C6_T12_9V7X_C2_1XL_per_iface_NS_ifrel.cif"),
            ("e8_c2_2xl_if", SCI_DIR / "exp8_out/cifs/C6_T12_9V7X_C2_2XL_per_iface_NS_ifrel.cif"),
        ]),
        ("C5", "T10", "9XZS", [
            ("obs", SCI_DIR / "exp8_out/cifs/C5_T10_9XZS_obs.cif"),
            ("e8_1xl_if", SCI_DIR / "exp8_out/cifs/C5_T10_9XZS_1XL_per_copy_NS_ifrel.cif"),
            ("e8_2xl_if", SCI_DIR / "exp8_out/cifs/C5_T10_9XZS_2XL_per_copy_NS_ifrel.cif"),
        ]),
    ]

    print("=== OFFICIAL DOCKQ 2.1.3 (FROZEN worker_v3) INDEPENDENT VERIFICATION ===", flush=True)
    out = []
    for coh, tid, pdb, cifs in jobs:
        if coh == "C6":
            ref_cif = CARD6_DIR / "live_gate3c_c6_1_refs_v4_root" / f"{pdb}_ba1_clean.cif"
            te = c6_add7["per_target_evaluation"][tid]
            slots = [s for sk in ("u", "v") for s in te["arms"]["M0_LREL"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["raw_rank_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            pred_eq = c6_eq_all[tid]["pred_chain_equiv_class"]
            nat_eq = {nc: pred_eq[pc] for nc, pc in nat_to_pred.items()}
        else:
            ref_cif = CARD5_DIR / "gate3c_eval_refs_v4_root_only" / f"{pdb}_ba1_clean.cif"
            te = c5_eval["per_target_evaluation"][tid]
            slots = [s for sk in ("u", "v") for s in te["arms"]["M0_OFF"]["sets"][sk]["samples"] if s.get("pr_dockq_equal") is not None]
            top = max(slots, key=lambda s: float(s["ranking_score"]))
            nat_to_pred = top["native_to_pred_chain_map"]
            nat_m_tmp = dw3.load_PDB(str(ref_cif))
            nt_tmp = dw3.classify_chains(nat_m_tmp)
            # In C5 T09 (1P/1R) and T10 (2 identical P / 1 R), all chains of same polymer type share class :0!
            nat_eq = {nc: f"{nt_tmp[nc]}:0" for nc in nat_to_pred}
            pred_eq = {pc: f"{nt_tmp[nc]}:0" for nc, pc in nat_to_pred.items()}

        nat_model = dw3.load_PDB(str(ref_cif))
        nat_types = dw3.classify_chains(nat_model)
        nat_info = dw3.discover_expected_native_pr_interfaces_strict(nat_model, nat_types)

        rec = {"cohort": coh, "tid": tid, "pdb": pdb, "arms": {}}
        parts = []
        for tag, cif in cifs:
            if not cif.exists():
                continue
            r = dw3.score_one(str(cif), nat_model, nat_types, nat_info, nat_eq, pred_eq)
            dq = r.get("pr_dockq_equal")
            rec["arms"][tag] = {
                "pr_dockq_equal": dq,
                "pr_fnat_equal": r.get("pr_fnat_equal"),
                "pr_irmsd_equal": r.get("pr_irmsd_equal"),
                "pr_lrmsd_equal": r.get("pr_lrmsd_equal"),
                "complete": r.get("complete_pr_interfaces"),
                "reason": r.get("reason"),
            }
            parts.append(f"{tag}={dq:.3f}" if dq is not None else f"{tag}=ERR({r.get('reason')})")
        print(f"{coh} {tid} {pdb} | " + " | ".join(parts), flush=True)
        out.append(rec)

    out_path = SCI_DIR / "official_dockq213_verified_summary.json"
    out_path.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "rows": out}, indent=2))
    print(f"Verified ALL rescued CIFs -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
