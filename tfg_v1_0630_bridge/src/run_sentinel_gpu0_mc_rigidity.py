#!/usr/bin/env python3
"""
GPU 0 — Anti-Rigidity & Multi-Conformer TFG Steerability Sentinel on `protenix_base_20250630_v1.0.0`
====================================================================================================
Implements the Total Plan (路线 γ, §2.1) Anti-Rigidity / TFG-Steerability Sentinel comparing
`V1-0630 Raw` vs `armC@500` (and `armF@500` if present) under EXACT SAME DiffusionTape & MSADrawTape
on TWO strictly historical pre-2025-06 multi-conformer 3D RNA benchmarks (ZERO 2025H2/2026 access!):

  Panel A: `U5` 3D Bimodal Riboswitch (`5E54` vs `5SWE`, 71 nt, RMS(A,B)=4.35 A, B=8 replicas, n_cycle=10)
    - Unsteered (`U`) vs Cross-Replica Bimodal W2 (`True_W2_50`) vs Matched Unimodal Sham (`Sham_Uni_50`)
    - Plus Bidirectional Oracle 2D-SS TFG (`True_2D_A`, `True_2D_B`)
    - Graded on work W2, 6 HELD-OUT pair W2, and exact 3D C1' RMSD to State A (5E54) & State B (5SWE)!

  Panel B: 6 Historical 2-State Conformational Switches (`plan.json`, L=33..112 nt, B=4, n_cycle=10):
    `RA_S2_add_Asw_112`, `RA_S1_rpsO_S15`, `TI_add_aptamer_A_X`, `TI_SAM_I_A_A`, `TI_TPP_aptamer_A_X`, `TI_preQ1_I_A_A`
    - Unsteered (`U`) vs `True_2D_A` vs `True_2D_B` vs Matched Decoy `Sham_2D`
    - Tested across: `V1-0630 Raw`, `armC@500 (no-2D trunk, pure diffusion rigidity)`, `armC@500 (State-2D trunk + TFG)`,
      and `armF@500 (no-2D trunk)` if step_0500.pt is present!
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
WORK = ROOT / "work_v1_0630_tfg_bridge_20261227"
V2 = ROOT / "work_protenix_v1_0630_20261226/v2_clean"
sys.path.insert(0, str(WORK / "src"))

from v1_0630_tfg_bridge import (
    V10630TFGHost,
    build_24ch_cond_from_pair_prob,
    eval_2d_satisfaction_3d,
    eval_geometry_safety,
    kabsch_rmsd,
    make_2d_ss_term,
    make_sham_2d_edges,
    make_w2_bimodal_term,
)
import m0_rna_msa_eval as m0
from v3_tfg_core import MultiModalGuide


def eval_u5_3d(xyz_np: np.ndarray, rna_c1: np.ndarray, ref_A: np.ndarray, ref_B: np.ndarray, u5: dict) -> dict:
    """Grade [B, N_atom, 3] against exact 3D 5E54 (A) & 5SWE (B) C1' coords + work & held-out W2 distances!"""
    c1_xyz = xyz_np[:, rna_c1]  # [B, L, 3]
    common = np.asarray(u5["common"], dtype=np.int64)
    rms_A = [kabsch_rmsd(c1_xyz[b, common], ref_A[common]) for b in range(len(xyz_np))]
    rms_B = [kabsch_rmsd(c1_xyz[b, common], ref_B[common]) for b in range(len(xyz_np))]
    # Pair distances on work (3 pairs) and held-out (6 pairs)
    w_ij = np.asarray(u5["work"], dtype=np.int64)
    h_ij = np.asarray(u5["held"], dtype=np.int64)
    d_w = np.linalg.norm(c1_xyz[:, w_ij[:, 0]] - c1_xyz[:, w_ij[:, 1]], axis=-1)  # [B, 3]
    d_h = np.linalg.norm(c1_xyz[:, h_ij[:, 0]] - c1_xyz[:, h_ij[:, 1]], axis=-1)  # [B, 6]
    q_w = np.asarray(u5["arms"]["50"]["w2"], dtype=np.float64)
    w2_work = float(np.sqrt(np.mean((np.sort(d_w, axis=0) - q_w) ** 2)))
    # Held-out bimodal spread & distance to A/B held-out vectors
    hA = np.asarray(u5["held_A"], dtype=np.float64)
    hB = np.asarray(u5["held_B"], dtype=np.float64)
    err_hA = np.mean(np.abs(d_h - hA[None, :]), axis=-1)
    err_hB = np.mean(np.abs(d_h - hB[None, :]), axis=-1)
    n_pref_A = sum(1 for a, b in zip(rms_A, rms_B) if a < b - 0.15)
    n_pref_B = sum(1 for a, b in zip(rms_A, rms_B) if b < a - 0.15)
    # Cross-replica pairwise C1' RMSD diversity
    divs = [kabsch_rmsd(c1_xyz[i, common], c1_xyz[j, common]) for i in range(len(xyz_np)) for j in range(i + 1, len(xyz_np))]
    return dict(
        best_rms_A=round(min(rms_A), 3),
        best_rms_B=round(min(rms_B), 3),
        dual_max_best=round(max(min(rms_A), min(rms_B)), 3),
        mean_rms_A=round(float(np.mean(rms_A)), 3),
        mean_rms_B=round(float(np.mean(rms_B)), 3),
        n_pref_A=n_pref_A,
        n_pref_B=n_pref_B,
        work_w2_A=round(w2_work, 3),
        work_std_A=round(float(d_w.std(axis=0).mean()), 3),
        held_std_A=round(float(d_h.std(axis=0).mean()), 3),
        held_best_errA=round(float(err_hA.min()), 3),
        held_best_errB=round(float(err_hB.min()), 3),
        ensemble_div_A=round(float(np.mean(divs)), 3),
    )


def make_graph_cond(edges, L):
    P = np.zeros((L, L), dtype=np.float32)
    for u, v in edges:
        P[u, v] = P[v, u] = 1.0
    return build_24ch_cond_from_pair_prob(P, [L])


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    plan5 = json.loads((ROOT / "work_mc3d_tfg_20261221/phase0bc_e2e_codex1/plan.json").read_text())
    u5 = json.loads((ROOT / "work_v3_multimodal_tfg_20261225/trackB_gpu1_phys_multi/u5.lock.json").read_text())
    u5_refs = np.load(ROOT / "work_v3_multimodal_tfg_20261225/trackB_gpu1_phys_multi/u5.references.npz")
    ref_A, ref_B = u5_refs["A"], u5_refs["B"]

    armC_ckpt = V2 / "runs/armC_full_safecrop_v3_s20261227/step_0500.pt"
    armF_ckpt = V2 / "runs/armF_full_legacycrop_v3_s20261227/step_0500.pt"
    models = [("V1_0630_Raw", None), ("armC_step500", armC_ckpt)]
    if armF_ckpt.is_file():
        models.append(("armF_step500", armF_ckpt))
    else:
        print(f"[INFO] {armF_ckpt.name} not yet present at start; running V1_0630_Raw vs armC_step500 (will check armF after Panel A).", flush=True)

    # Strictly `same=True` historical pre-2025-06 switches with genuinely distinct 2D states (A != B)!
    switches = [
        "RA_S3_h44_top",        # 25 nt (A-B=2, B-A=2)
        "TI_pre_miR21_A_A",     # 31 nt (A-B=2, B-A=0)
        "TI_add_aptamer_A_X",   # 71 nt (A-B=2, B-A=6)
        "RA_S1_rpsO_S15",       # 76 nt (A-B=9, B-A=7)
        "RA_S2_add_Asw_112",    # 112 nt (A-B=11, B-A=10)
    ]

    all_out = {"panel_A_u5": {}, "panel_B_switches": {}, "models": []}

    idx_m = 0
    while idx_m < len(models):
        mname, ckpt_p = models[idx_m]
        idx_m += 1
        # Check if armF finished while we were running!
        if idx_m == len(models) and all(x[0] != "armF_step500" for x in models) and armF_ckpt.is_file():
            models.append(("armF_step500", armF_ckpt))
        all_out["models"].append(mname)

        print(f"\n==================== LOADING MODEL: {mname} ====================", flush=True)
        host = V10630TFGHost(dev, r1_ckpt=ckpt_p, n_cycle=10, n_sample=8, n_step=200, dump_dir=WORK / "runtime/gpu0_sentinel")

        # ---------------- PANEL A: U5 3D Bimodal Riboswitch (5E54/5SWE, B=8) ----------------
        print(f"\n--- [{mname}] PANEL A: U5 Bimodal 3D Riboswitch (5E54 vs 5SWE, L=71, B=8, n_cycle=10) ---", flush=True)
        seq_u5 = u5["sequences"][0]
        ifd_u5 = host.featurize_rna_sequences("u5_adenine", [seq_u5])
        tc_u5 = host.run_trunk(ifd_u5, seed_tag="sentinel|u5_adenine", cond_2d=None, has_protein_context=False, n_cycle=10)
        tape_u5 = m0.DiffusionTape(8, len(ifd_u5["ref_pos"]), 200, "sentinel|u5_adenine")
        c1_u5 = tc_u5["topo"].rna_c1.cpu().numpy()

        # Oracle 2D graphs for adenine aptamer (71 nt, matches seq_u5!)
        gA_u5 = [sorted(e) for e in plan5["TI_add_aptamer_A_X"]["oracle"][0]]
        gB_u5 = [sorted(e) for e in plan5["TI_add_aptamer_A_X"]["oracle"][1]]

        u5_arms = [
            ("Unsteered", "U", None, False),
            ("True_W2_50", "guided", MultiModalGuide(tc_u5["topo"], [make_w2_bimodal_term(tc_u5["topo"].rna_c1, u5["work"], np.asarray(u5["arms"]["50"]["w2"]))], budget=0.10, rna_only_safety=True), True),
            ("Sham_Uni_50", "guided", MultiModalGuide(tc_u5["topo"], [make_w2_bimodal_term(tc_u5["topo"].rna_c1, u5["work"], np.asarray(u5["arms"]["50"]["uni"]), name="w2_sham_uni")], budget=0.10, rna_only_safety=True), True),
            ("True_2D_StateA", "guided", MultiModalGuide(tc_u5["topo"], [make_2d_ss_term(tc_u5["topo"].rna_c1, gA_u5, competitor_edges=gB_u5)], budget=0.12, rna_only_safety=True), True),
            ("True_2D_StateB", "guided", MultiModalGuide(tc_u5["topo"], [make_2d_ss_term(tc_u5["topo"].rna_c1, gB_u5, competitor_edges=gA_u5)], budget=0.12, rna_only_safety=True), True),
        ]
        u5_res = {}
        for aname, mode, guide, hp in u5_arms:
            xyz, info = host.sample_tfg(tc_u5, tape_u5, mode=mode, guide=guide, hpolish=hp, hpolish_rna_only=True, guide_stride=2)
            xnp = xyz.numpy()
            m3d = eval_u5_3d(xnp, c1_u5, ref_A, ref_B, u5)
            geom = eval_geometry_safety(xnp, tc_u5["topo"])
            sA = eval_2d_satisfaction_3d(xnp, c1_u5, gA_u5)["sat_frac_mean"]
            sB = eval_2d_satisfaction_3d(xnp, c1_u5, gB_u5)["sat_frac_mean"]
            u5_res[aname] = dict(**m3d, sat_2d_A=sA, sat_2d_B=sB, geom=geom, wall_s=round(info["wall_s"], 1))
            print(
                f"  {aname:15s} | bestA={m3d['best_rms_A']:.2f}A bestB={m3d['best_rms_B']:.2f}A (dual={m3d['dual_max_best']:.2f}A) | "
                f"prefA/B={m3d['n_pref_A']}/{m3d['n_pref_B']} | w2_work={m3d['work_w2_A']:.2f}A std_w/h={m3d['work_std_A']:.2f}/{m3d['held_std_A']:.2f} | "
                f"div={m3d['ensemble_div_A']:.2f}A | satA/B={sA:.3f}/{sB:.3f} | cl15={geom['clash_lt15_total']} cl20={geom['clash_lt20_total']} o3p={geom['o3p_bad_frac_mean']:.4f} ({info['wall_s']:.1f}s)",
                flush=True,
            )
        all_out["panel_A_u5"][mname] = u5_res

        # ---------------- PANEL B: 6 Historical 2-State Switches (B=4, n_cycle=10) ----------------
        # For armC/armF, test BOTH (no_2d trunk = pure diffusion steerability) AND (state_2d trunk + TFG)!
        trunk_modes = ["no_2d"] if ckpt_p is None else ["no_2d", "state_2d"]
        for tmode in trunk_modes:
            tag = f"{mname}__{tmode}"
            print(f"\n--- [{tag}] PANEL B: 6-Switch Bidirectional 2D->3D Sentinel (B=4, n_cycle=10) ---", flush=True)
            sw_out = {}
            for cid in switches:
                rec = plan5[cid]
                seq = rec["seqs"][0]
                L = len(seq)
                gA = [sorted(e) for e in rec["oracle"][0]]
                gB = [sorted(e) for e in rec["oracle"][1]]
                sA_set, sB_set = {tuple(e) for e in gA}, {tuple(e) for e in gB}
                excl_A = [list(e) for e in sorted(sA_set - sB_set)] or gA
                excl_B = [list(e) for e in sorted(sB_set - sA_set)] or gB
                gSham = make_sham_2d_edges(gA, L, forbidden_edges=gA + gB, seed=20261227 + L)

                ifd = host.featurize_rna_sequences(cid, [seq])
                tape = m0.DiffusionTape(4, len(ifd["ref_pos"]), 200, f"sentinel|{cid}")

                tc_u = host.run_trunk(ifd, seed_tag=f"sentinel|{cid}", cond_2d=None, has_protein_context=False, n_cycle=10)
                tc_A = host.run_trunk(ifd, seed_tag=f"sentinel|{cid}", cond_2d=make_graph_cond(gA, L), has_protein_context=False, n_cycle=10) if tmode == "state_2d" else tc_u
                tc_B = host.run_trunk(ifd, seed_tag=f"sentinel|{cid}", cond_2d=make_graph_cond(gB, L), has_protein_context=False, n_cycle=10) if tmode == "state_2d" else tc_u
                tc_S = host.run_trunk(ifd, seed_tag=f"sentinel|{cid}", cond_2d=make_graph_cond(gSham, L), has_protein_context=False, n_cycle=10) if tmode == "state_2d" else tc_u
                c1_idx = tc_u["topo"].rna_c1.cpu().numpy()

                xyz_u, _ = host.sample_tfg(tc_u, tape, mode="U", hpolish=False)
                g_A = MultiModalGuide(tc_A["topo"], [make_2d_ss_term(tc_A["topo"].rna_c1, gA, competitor_edges=gB)], budget=0.12, rna_only_safety=True)
                xyz_A, _ = host.sample_tfg(tc_A, tape, mode="guided", guide=g_A, hpolish=True, hpolish_rna_only=True, guide_stride=2)

                g_B = MultiModalGuide(tc_B["topo"], [make_2d_ss_term(tc_B["topo"].rna_c1, gB, competitor_edges=gA)], budget=0.12, rna_only_safety=True)
                xyz_B, _ = host.sample_tfg(tc_B, tape, mode="guided", guide=g_B, hpolish=True, hpolish_rna_only=True, guide_stride=2)

                g_S = MultiModalGuide(tc_S["topo"], [make_2d_ss_term(tc_S["topo"].rna_c1, gSham, name="sham_2d")], budget=0.12, rna_only_safety=True)
                xyz_S, _ = host.sample_tfg(tc_S, tape, mode="guided", guide=g_S, hpolish=True, hpolish_rna_only=True, guide_stride=2)

                xU, xA, xB, xS = xyz_u.numpy(), xyz_A.numpy(), xyz_B.numpy(), xyz_S.numpy()
                # Full & exclusive pair satisfaction
                satA_U = eval_2d_satisfaction_3d(xU, c1_idx, gA)["sat_frac_mean"]
                satB_U = eval_2d_satisfaction_3d(xU, c1_idx, gB)["sat_frac_mean"]
                satA_A = eval_2d_satisfaction_3d(xA, c1_idx, gA)["sat_frac_mean"]
                satB_A = eval_2d_satisfaction_3d(xA, c1_idx, gB)["sat_frac_mean"]
                satA_B = eval_2d_satisfaction_3d(xB, c1_idx, gA)["sat_frac_mean"]
                satB_B = eval_2d_satisfaction_3d(xB, c1_idx, gB)["sat_frac_mean"]
                satA_S = eval_2d_satisfaction_3d(xS, c1_idx, gA)["sat_frac_mean"]
                satB_S = eval_2d_satisfaction_3d(xS, c1_idx, gB)["sat_frac_mean"]

                exA_U = eval_2d_satisfaction_3d(xU, c1_idx, excl_A)["sat_frac_mean"]
                exB_U = eval_2d_satisfaction_3d(xU, c1_idx, excl_B)["sat_frac_mean"]
                exA_A = eval_2d_satisfaction_3d(xA, c1_idx, excl_A)["sat_frac_mean"]
                exB_A = eval_2d_satisfaction_3d(xA, c1_idx, excl_B)["sat_frac_mean"]
                exA_B = eval_2d_satisfaction_3d(xB, c1_idx, excl_A)["sat_frac_mean"]
                exB_B = eval_2d_satisfaction_3d(xB, c1_idx, excl_B)["sat_frac_mean"]

                # Bidirectional switching metrics!
                delta_switch_all = (satA_A - satA_U) + (satB_B - satB_U)
                delta_switch_excl = (exA_A - exA_U) + (exB_B - exB_U)
                bidir_margin_excl = (exA_A - exB_A) + (exB_B - exA_B)
                sham_delta = (satA_S - satA_U) + (satB_S - satB_U)
                cross_rmsd = float(np.mean([kabsch_rmsd(xA[b, c1_idx], xB[b, c1_idx]) for b in range(4)]))
                geomA = eval_geometry_safety(xA, tc_A["topo"])
                geomB = eval_geometry_safety(xB, tc_B["topo"])

                sw_out[cid] = dict(
                    L=L,
                    satA_U=satA_U, satB_U=satB_U,
                    satA_A=satA_A, satB_A=satB_A,
                    satA_B=satA_B, satB_B=satB_B,
                    satA_S=satA_S, satB_S=satB_S,
                    exA_U=exA_U, exB_U=exB_U, exA_A=exA_A, exB_A=exB_A, exA_B=exA_B, exB_B=exB_B,
                    delta_switch_all=round(delta_switch_all, 4),
                    delta_switch_excl=round(delta_switch_excl, 4),
                    bidir_margin_excl=round(bidir_margin_excl, 4),
                    sham_delta_all=round(sham_delta, 4),
                    cross_AB_rmsd=round(cross_rmsd, 3),
                    cl15_AB=geomA["clash_lt15_total"] + geomB["clash_lt15_total"],
                    cl20_AB=geomA["clash_lt20_total"] + geomB["clash_lt20_total"],
                    o3p_AB=round(0.5 * (geomA["o3p_bad_frac_mean"] + geomB["o3p_bad_frac_mean"]), 5),
                )
                print(
                    f"  {cid:20s} (L={L:3d}) | sat(A|A)={satA_A:.3f} (U:{satA_U:.3f}) sat(B|B)={satB_B:.3f} (U:{satB_U:.3f}) | "
                    f"ex_margin={bidir_margin_excl:+.3f} d_sw={delta_switch_all:+.3f} (sham={sham_delta:+.3f}) | "
                    f"RMSD(A,B)={cross_rmsd:.2f}A | cl15={sw_out[cid]['cl15_AB']} cl20={sw_out[cid]['cl20_AB']} o3p={sw_out[cid]['o3p_AB']:.4f}",
                    flush=True,
                )
            all_out["panel_B_switches"][tag] = sw_out

        del host
        torch.cuda.empty_cache()

    # Compute explicit Anti-Rigidity Sentinel Verdict (armC vs Raw)!
    def _mean_sw(tag, k):
        return float(np.mean([v[k] for v in all_out["panel_B_switches"][tag].values()]))

    raw_d = _mean_sw("V1_0630_Raw__no_2d", "delta_switch_all")
    raw_m = _mean_sw("V1_0630_Raw__no_2d", "bidir_margin_excl")
    raw_r = _mean_sw("V1_0630_Raw__no_2d", "cross_AB_rmsd")
    c_no_d = _mean_sw("armC_step500__no_2d", "delta_switch_all")
    c_no_m = _mean_sw("armC_step500__no_2d", "bidir_margin_excl")
    c_no_r = _mean_sw("armC_step500__no_2d", "cross_AB_rmsd")
    c_2d_d = _mean_sw("armC_step500__state_2d", "delta_switch_all")
    c_2d_m = _mean_sw("armC_step500__state_2d", "bidir_margin_excl")
    c_2d_r = _mean_sw("armC_step500__state_2d", "cross_AB_rmsd")

    verdict = dict(
        raw_mean_delta_sw=round(raw_d, 4),
        raw_mean_excl_margin=round(raw_m, 4),
        raw_mean_cross_rmsd=round(raw_r, 3),
        armC_no2d_mean_delta_sw=round(c_no_d, 4),
        armC_no2d_mean_excl_margin=round(c_no_m, 4),
        armC_no2d_mean_cross_rmsd=round(c_no_r, 3),
        armC_no2d_rigidity_ratio_margin=round(c_no_m / max(raw_m, 1e-6), 4),
        armC_no2d_rigidity_ratio_rmsd=round(c_no_r / max(raw_r, 1e-6), 4),
        armC_state2d_mean_delta_sw=round(c_2d_d, 4),
        armC_state2d_mean_excl_margin=round(c_2d_m, 4),
        armC_state2d_mean_cross_rmsd=round(c_2d_r, 3),
        armC_state2d_rigidity_ratio_margin=round(c_2d_m / max(raw_m, 1e-6), 4),
        armC_passes_80pct_anti_rigidity_gate=bool((c_no_m >= 0.80 * raw_m) and (c_2d_m >= 0.80 * raw_m)),
    )
    if "armF_step500__no_2d" in all_out["panel_B_switches"]:
        f_no_d = _mean_sw("armF_step500__no_2d", "delta_switch_all")
        f_no_m = _mean_sw("armF_step500__no_2d", "bidir_margin_excl")
        f_no_r = _mean_sw("armF_step500__no_2d", "cross_AB_rmsd")
        f_2d_d = _mean_sw("armF_step500__state_2d", "delta_switch_all")
        f_2d_m = _mean_sw("armF_step500__state_2d", "bidir_margin_excl")
        f_2d_r = _mean_sw("armF_step500__state_2d", "cross_AB_rmsd")
        verdict.update(
            armF_no2d_mean_delta_sw=round(f_no_d, 4),
            armF_no2d_mean_excl_margin=round(f_no_m, 4),
            armF_no2d_mean_cross_rmsd=round(f_no_r, 3),
            armF_no2d_rigidity_ratio_margin=round(f_no_m / max(raw_m, 1e-6), 4),
            armF_state2d_mean_delta_sw=round(f_2d_d, 4),
            armF_state2d_mean_excl_margin=round(f_2d_m, 4),
            armF_state2d_mean_cross_rmsd=round(f_2d_r, 3),
            armF_passes_80pct_anti_rigidity_gate=bool((f_no_m >= 0.80 * raw_m) and (f_2d_m >= 0.80 * raw_m)),
        )
    all_out["anti_rigidity_verdict"] = verdict
    all_out["elapsed_s"] = round(time.perf_counter() - t0, 1)

    print("\n" + "=" * 120)
    print("ANTI-RIGIDITY SENTINEL VERDICT (V1-0630 Raw vs armC@500):")
    print(json.dumps(verdict, indent=2))
    print("=" * 120, flush=True)

    out_p = WORK / "eval/sentinel_gpu0_mc_rigidity.json"
    out_p.write_text(json.dumps(all_out, indent=2))
    print(f"[GPU 0 SENTINEL COMPLETE] Saved -> {out_p} in {all_out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
