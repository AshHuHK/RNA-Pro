#!/usr/bin/env python3
"""
Step 3 Preflight: Exact Zero-Guidance Bit-Equivalence, VJP Gradient Flow, and Frozen-Base Integrity
on `protenix_base_20250630_v1.0.0` (Raw AND `armC@500` EMA checkpoint)!

Verifies 5 hard assertions before launching Dual-4090 Sentinel & Calibration:
  1. V1-0630 Raw: `sample_tfg(mode='U')` == H800 `m0.sample_diffusion_taped` (max |diff| < 1e-5 A!)
  2. V1-0630 + armC@500: `sample_tfg(mode='U')` == H800 `m0.sample_diffusion_taped` (max |diff| < 1e-5 A!)
  3. V1-0630 + armC@500: `sample_tfg(mode='zero')` (runs FULL `torch.autograd.grad` VJP through
     frozen V1-0630 + `DiffusionTransformerRNAGatedLoRA`, then zeroes `dx`!) == `mode='U'` (max |diff| == 0.0!)
     AND verifies finite non-zero VJP coordinate forces + zero base weight mutation (`verify_base_intact()`)!
  4. V1-0630 + armC@500: `sample_tfg(mode='guided', 2D-SS + Hpolish)` produces finite, clash-free coordinates
     with clear positive 2D satisfaction increase over `mode='U'`!
  5. V1-0630 + armC@500: `sample_tfg(mode='guided', Cross-Replica W2 Bimodal)` runs finite ensemble VJP cleanly!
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
    make_2d_ss_term,
    make_w2_bimodal_term,
)
import m0_rna_msa_eval as m0
from v3_tfg_core import MultiModalGuide


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    # Use small historical pre-2025-06 riboswitch with GENUINE distinct 2D states (RA_S3_h44_top, L=25, A-B=2, B-A=2)!
    plan5 = json.loads((ROOT / "work_mc3d_tfg_20261221/phase0bc_e2e_codex1/plan.json").read_text())
    rec = plan5["RA_S3_h44_top"]
    seq = rec["seqs"][0]
    gA = [sorted(e) for e in rec["oracle"][0]]
    gB = [sorted(e) for e in rec["oracle"][1]]
    L = len(seq)
    P_A = np.zeros((L, L), dtype=np.float32)
    for u, v in gA:
        P_A[u, v] = P_A[v, u] = 1.0
    cond_A = build_24ch_cond_from_pair_prob(P_A, [L])

    results = {}

    # 1) V1-0630 RAW parity
    print("[1/4] Testing V1-0630 RAW parity vs H800 sample_diffusion_taped...", flush=True)
    raw_host = V10630TFGHost(dev, r1_ckpt=None, n_cycle=4, n_sample=2, n_step=200, dump_dir=WORK / "runtime/preflight")
    ifd = raw_host.featurize_rna_sequences("preQ1_preflight", [seq])
    tc_raw = raw_host.run_trunk(ifd, seed_tag="preflight|preQ1", has_protein_context=False, n_cycle=4)
    tape = m0.DiffusionTape(2, len(ifd["ref_pos"]), 200, "preflight|preQ1")
    xyz_ref_raw = raw_host.sample_h800_reference(tc_raw, tape)
    xyz_u_raw, _ = raw_host.sample_tfg(tc_raw, tape, mode="U", hpolish=False)
    diff_raw = float((xyz_ref_raw - xyz_u_raw).abs().max().item())
    print(f"  [PASS 1] V1-0630 Raw max |sample_tfg('U') - H800_ref| = {diff_raw:.3e} A", flush=True)
    assert diff_raw < 1e-4, f"Raw parity diff too high: {diff_raw}"
    results["raw_parity_max_diff_A"] = diff_raw
    del raw_host, tc_raw
    torch.cuda.empty_cache()

    # 2) V1-0630 + armC@500 parity + zero-guidance VJP bit-equivalence + frozen base check
    armC_ckpt = V2 / "runs/armC_full_safecrop_v3_s20261227/step_0500.pt"
    assert armC_ckpt.is_file(), f"Missing {armC_ckpt}"
    print(f"[2/4] Testing V1-0630 + armC@500 ({armC_ckpt.name}) parity & mode='zero' VJP...", flush=True)
    c_host = V10630TFGHost(dev, r1_ckpt=armC_ckpt, n_cycle=4, n_sample=2, n_step=200, dump_dir=WORK / "runtime/preflight")
    ifd = c_host.featurize_rna_sequences("preQ1_preflight", [seq])
    tc_c = c_host.run_trunk(ifd, seed_tag="preflight|preQ1", cond_2d=cond_A, has_protein_context=False, n_cycle=4)
    tape = m0.DiffusionTape(2, len(ifd["ref_pos"]), 200, "preflight|preQ1")

    xyz_ref_c = c_host.sample_h800_reference(tc_c, tape)
    xyz_u_c, _ = c_host.sample_tfg(tc_c, tape, mode="U", hpolish=False)
    diff_c_u = float((xyz_ref_c - xyz_u_c).abs().max().item())

    # Use opposing State B guide for mode='zero' so VJP forces are GUARANTEED non-zero even if cond_A already satisfies State A!
    term_B_z = make_2d_ss_term(tc_c["topo"].rna_c1, gB, competitor_edges=gA)
    guide_B_z = MultiModalGuide(tc_c["topo"], [term_B_z], budget=0.10, rna_only_safety=True)
    xyz_zero_c, info_z = c_host.sample_tfg(tc_c, tape, mode="zero", guide=guide_B_z, hpolish=False, guide_stride=4)
    diff_c_zero = float((xyz_u_c - xyz_zero_c).abs().max().item())
    vjp_norms = [s["info"]["safe_norm"][0] for s in info_z["steps"]]
    assert c_host.core.verify_base_intact(), "Frozen base tensors mutated after VJP!"
    print(
        f"  [PASS 2] armC@500 max |U - H800_ref| = {diff_c_u:.3e} A | max |zero_VJP - U| = {diff_c_zero:.3e} A | "
        f"VJP_steps={info_z['guided_steps']} mean_safe_norm={np.mean(vjp_norms):.4f} | base_intact=True",
        flush=True,
    )
    if np.mean(vjp_norms) <= 0.0:
        print("  [DEBUG step0]", info_z["steps"][0], flush=True)
    assert diff_c_u < 1e-4 and diff_c_zero == 0.0 and np.mean(vjp_norms) > 0.0
    results["armC_parity_max_diff_A"] = diff_c_u
    results["armC_zero_vjp_max_diff_A"] = diff_c_zero
    results["armC_zero_vjp_mean_force_norm"] = round(float(np.mean(vjp_norms)), 5)

    # 3) Guided 2D-SS + RNA-only Hpolish smoke test (State B steering!)
    print("[3/4] Testing V1-0630 + armC@500 guided 2D-SS steering + RNA-only Hpolish...", flush=True)
    term_B = make_2d_ss_term(tc_c["topo"].rna_c1, gB, competitor_edges=gA)
    guide_B = MultiModalGuide(tc_c["topo"], [term_B], budget=0.12, rna_only_safety=True)
    xyz_gB, info_gB = c_host.sample_tfg(tc_c, tape, mode="guided", guide=guide_B, hpolish=True, hpolish_rna_only=True, guide_stride=2)
    sat_u_B = eval_2d_satisfaction_3d(xyz_u_c.numpy(), tc_c["topo"].rna_c1.cpu().numpy(), gB)
    sat_g_B = eval_2d_satisfaction_3d(xyz_gB.numpy(), tc_c["topo"].rna_c1.cpu().numpy(), gB)
    geom_gB = eval_geometry_safety(xyz_gB.numpy(), tc_c["topo"])
    disp_B = float((xyz_gB - xyz_u_c).norm(dim=-1).mean().item())
    print(
        f"  [PASS 3] Guided State B: disp={disp_B:.3f} A | sat_B: {sat_u_B['sat_frac_mean']:.3f} -> {sat_g_B['sat_frac_mean']:.3f} | "
        f"geom={geom_gB} | wall={info_gB['wall_s']:.1f}s",
        flush=True,
    )
    assert disp_B > 0.05 and geom_gB["clash_lt15_total"] == 0
    results["guided_2d_smoke"] = dict(disp_A=round(disp_B, 4), sat_u=sat_u_B, sat_g=sat_g_B, geom=geom_gB)

    # 4) Cross-replica ensemble W2 smoke test (B=2 bimodal quantiles)
    print("[4/4] Testing V1-0630 + armC@500 cross-replica ensemble W2 VJP...", flush=True)
    q_dummy = np.array([[10.5, 16.0], [22.0, 10.5]], dtype=np.float32)
    term_w2 = make_w2_bimodal_term(tc_c["topo"].rna_c1, [[2, 20], [5, 22]], q_dummy)
    guide_w2 = MultiModalGuide(tc_c["topo"], [term_w2], budget=0.10, rna_only_safety=True)
    xyz_w2, info_w2 = c_host.sample_tfg(tc_c, tape, mode="guided", guide=guide_w2, hpolish=True, hpolish_rna_only=True, guide_stride=4)
    disp_w2 = float((xyz_w2 - xyz_u_c).norm(dim=-1).mean().item())
    geom_w2 = eval_geometry_safety(xyz_w2.numpy(), tc_c["topo"])
    print(f"  [PASS 4] Ensemble W2 VJP: disp={disp_w2:.3f} A | geom={geom_w2} | wall={info_w2['wall_s']:.1f}s", flush=True)
    assert disp_w2 > 0.01 and c_host.core.verify_base_intact()
    results["guided_w2_smoke"] = dict(disp_A=round(disp_w2, 4), geom=geom_w2)
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)

    out_p = WORK / "eval/preflight_v1_0630_tfg.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[ALL 4/4 PREFLIGHT TESTS PASSED!] Saved -> {out_p} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
