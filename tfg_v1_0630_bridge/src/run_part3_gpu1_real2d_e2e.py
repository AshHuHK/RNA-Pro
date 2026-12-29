#!/usr/bin/env python3
"""
GPU 1 Part 3 — Real Active-2D (`n_pred_bp > 0`) End-to-End Closed Loop on `V1-0630 + armC@500`:
  (A) Unseen Historical RNP Guardrail (`1urn`, `2mfe`, `4ngb`) with REAL ViennaRNA 2.7.2 BPP ->
      `Unified Decoder v5 (budget=1)` -> 24-ch `cond_2d` + Active 2D-SS TFG (`b0.10_s2_hp`)!
  (B) Fully Blind Multi-Conformer 2D->3D Closed Loop (`RA_S1_rpsO_S15`, `RA_S2_add_Asw_112`) with
      ZERO oracle labels: ViennaRNA 2.7.2 BPP -> `Unified Decoder v5 (budget=2)` -> `(G1, G2)` ->
      `armC@500 + TFG (b0.14_s2_hp)`!
Strictly historical pre-2025-06 targets ONLY. Read-only on H800.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
WORK = ROOT / "work_v1_0630_tfg_bridge_20261227"
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
UNIF5 = ROOT / "work_unified_decoder_v5_20261227"

sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(UNIF5 / "src"))

from v1_0630_tfg_bridge import (
    V10630TFGHost,
    build_24ch_cond_from_pair_prob,
    eval_2d_satisfaction_3d,
    eval_geometry_safety,
    kabsch_rmsd,
    make_2d_ss_term,
    move_to_device,
)
from run_calib_gpu1_budget_rnp import _eval_rnp_batch
import m0_rna_msa_eval as m0
from protenix.model.protenix import update_input_feature_dict
from unified_decode_v5 import decode_unified_v5
from v2_dataset import V2BioassemblyFeaturizer, V2RFMPriorProvider
from v3_tfg_core import MultiModalGuide


def compute_viennarna_bpp(seqs: list) -> np.ndarray:
    """Compute exact single- or multi-chain ViennaRNA 2.7.2 partition-function BPP via /opt/conda/bin/python3."""
    code = (
        "import json, sys; "
        "sys.path.append('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/RFMcoFold_data_recovery_20261202/environment/conda/lib/python3.11/site-packages'); "
        "import RNA, numpy as np; "
        "seqs = json.loads(sys.stdin.read()); "
        "s = '&'.join(x.upper().replace('T', 'U') for x in seqs); "
        "fc = RNA.fold_compound(s); fc.pf(); "
        "b = np.array(fc.bpp(), dtype=np.float32)[1:, 1:]; b = np.clip(b + b.T, 0.0, 1.0); "
        "np.fill_diagonal(b, 0.0); "
        "print(json.dumps(b.tolist()))"
    )
    out = subprocess.check_output(["/opt/conda/bin/python3", "-c", code], input=json.dumps(seqs), text=True, timeout=60)
    return np.asarray(json.loads(out), dtype=np.float32)


def edge_f1(pred_edges, true_edges) -> float:
    ps = {tuple(sorted((int(u), int(v)))) for u, v in pred_edges}
    ts = {tuple(sorted((int(u), int(v)))) for u, v in true_edges}
    if not ps and not ts:
        return 1.0
    if not ps or not ts:
        return 0.0
    tp = len(ps & ts)
    return round(2.0 * tp / (len(ps) + len(ts)), 4)


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    armC_ckpt = V2 / "runs/armC_full_safecrop_v3_s20261227/step_0500.pt"
    host = V10630TFGHost(dev, r1_ckpt=armC_ckpt, n_cycle=10, n_sample=4, n_step=200, dump_dir=WORK / "runtime/gpu1_part3")

    # ---------------- PART 3A: Real Active-2D RNP Guardrail (1urn, 2mfe, 4ngb) ----------------
    print("=" * 115)
    print("PART 3A: ACTIVE-2D UNSEEN RNP GUARDRAIL (ViennaRNA BPP -> Unified v5 -> 24ch cond_2d + Active TFG b0.10_s2_hp)")
    print("=" * 115, flush=True)

    rows = {r["pdb_id"]: r for r in map(json.loads, (V2 / "manifests/train_abc_clean_v2.jsonl").read_text().splitlines()) if r}
    banned = json.loads((V1 / "manifests/banned_template_pdbs_250630.json").read_text())
    rfm_provider = V2RFMPriorProvider(mode="dev_eval", chain_cache_dir=V1 / "dev_rfm_cache/chains", dev_assembly_index=V1 / "dev_rfm_cache/assembly_index.json", vienna_cache_dir=V1 / "vienna_cache", allow_vienna_fallback=True)
    featurizer = V2BioassemblyFeaturizer(
        rfm_provider=rfm_provider, rna_tpl_provider=None, rna_tpl_policy=None,
        banned_template_pdbs=banned, enable_prot_msa=True, enable_prot_template=True,
        enable_rna_msa=False, enable_2d=False, stage="eval", ref_pos_augment=False, global_cutoff_date="2025-06-30",
    )

    nt_idx_map = {21: "A", 22: "G", 23: "C", 24: "U"}
    part3a = {}
    for pdb in ("1urn", "2mfe", "4ngb"):
        bio = featurizer.load_bioassembly(Path(rows[pdb]["bioassembly_pkl"]))
        samp = featurizer.build_sample(bio, domain="RNP", slot_seed_tag=f"rnp_sentinel|{pdb}", crop_size=10000, full_max_tokens=10000, training=False, rnp_interface_safe_crop=False)
        ifd = update_input_feature_dict(host.host.relative_position_encoding.generate_relp(move_to_device(samp["input_feature_dict"], dev)))
        L_tot = len(ifd["token_index"])
        rep_m = samp["input_feature_dict"]["distogram_rep_atom_mask"].numpy().astype(bool)
        is_rna_tok = samp["input_feature_dict"]["is_rna"].numpy()[rep_m].astype(bool)
        rna_tok_idx = [i for i, flg in enumerate(is_rna_tok) if flg]

        rt = samp["input_feature_dict"]["restype"].numpy()
        asym_np = samp["input_feature_dict"]["asym_id"].numpy()
        rna_seqs, cur_a, cur_s = [], None, []
        for ti in rna_tok_idx:
            a = int(asym_np[ti]); ch = nt_idx_map.get(int(rt[ti].argmax()), "A")
            if cur_a is None or a == cur_a:
                cur_s.append(ch); cur_a = a
            else:
                rna_seqs.append("".join(cur_s)); cur_s = [ch]; cur_a = a
        if cur_s:
            rna_seqs.append("".join(cur_s))

        P_rna = compute_viennarna_bpp(rna_seqs)
        dec = decode_unified_v5(P_rna, rna_seqs, budget=1, profile="calibrated")
        pred_edges = dec["primary"]
        cond_real2d = build_24ch_cond_from_pair_prob(P_rna, [len(s) for s in rna_seqs], n_total_tokens=L_tot, rna_token_indices=rna_tok_idx)
        print(f"  [{pdb}] RNA chains={[len(s) for s in rna_seqs]} | ViennaRNA->Unified_v5 decoded {len(pred_edges)} bp (maxP={float(P_rna.max()):.3f})", flush=True)

        tape = m0.DiffusionTape(4, len(ifd["ref_pos"]), 200, f"rnp_sentinel|{pdb}")
        tc_no2d = host.run_trunk(ifd, seed_tag=f"rnp_sentinel|{pdb}", cond_2d=None, has_protein_context=True, n_cycle=10)
        tc_2d = host.run_trunk(ifd, seed_tag=f"rnp_sentinel|{pdb}", cond_2d=cond_real2d, has_protein_context=True, n_cycle=10)

        xyz_no2d, inf0 = host.sample_tfg(tc_no2d, tape, mode="U", hpolish=False)
        xyz_2d_u, inf1 = host.sample_tfg(tc_2d, tape, mode="U", hpolish=False)
        gd = MultiModalGuide(tc_2d["topo"], [make_2d_ss_term(tc_2d["topo"].rna_c1, pred_edges, name="rnp_active_2d")], budget=0.10, rna_only_safety=True)
        xyz_2d_tfg, inf2 = host.sample_tfg(tc_2d, tape, mode="guided", guide=gd, hpolish=True, hpolish_rna_only=True, guide_stride=2)

        x0, x1, x2 = xyz_no2d.numpy(), xyz_2d_u.numpy(), xyz_2d_tfg.numpy()
        c1_idx = tc_2d["topo"].rna_c1.cpu().numpy()
        arms = [
            ("No2D_Unsteered", x0, inf0, tc_no2d["topo"]),
            ("Real2D_TrunkOnly", x1, inf1, tc_2d["topo"]),
            ("Real2D_TFG_HpolishRNA", x2, inf2, tc_2d["topo"]),
        ]
        p_out = {"rna_chains": [len(s) for s in rna_seqs], "n_pred_bp": len(pred_edges), "pred_edges": pred_edges}
        for aname, xarr, inf, topo in arms:
            met = _eval_rnp_batch(xarr, samp, ref_prot_xyz=x0)
            geom = eval_geometry_safety(xarr, topo)
            sat = eval_2d_satisfaction_3d(xarr, c1_idx, pred_edges)["sat_frac_mean"]
            p_out[aname] = dict(**met, pred_2d_sat=sat, geom=geom, wall_s=round(inf["wall_s"], 1))
            print(
                f"    {pdb} {aname:22s} | cplx={met['complex_lddt']:.4f} rna={met['rna_lddt']:.4f} prot={met['prot_lddt']:.4f} "
                f"if={met['iface_lddt']:.4f} | rmsd={met['rna_c1_rmsd']:.2f}A ca_dr={met['prot_ca_drift']:.3f}A | "
                f"sat2d={sat:.3f} | cl15={geom['clash_lt15_total']} cl20={geom['clash_lt20_total']} o3p={met['o3p_bad_frac']:.4f}",
                flush=True,
            )
        part3a[pdb] = p_out

    # ---------------- PART 3B: Blind Multi-Conformer Closed Loop (Unified v5 K=2 -> armC@500 -> TFG) ----------------
    print("\n" + "=" * 115)
    print("PART 3B: FULLY BLIND MULTI-CONFORMER 2D->3D LOOP (ZERO ORACLE LABELS! Unified v5 K=2 -> armC@500 + TFG b0.14_s2_hp)")
    print("=" * 115, flush=True)

    plan5 = json.loads((ROOT / "work_mc3d_tfg_20261221/phase0bc_e2e_codex1/plan.json").read_text())
    part3b = {}
    for cid in ("RA_S1_rpsO_S15", "RA_S2_add_Asw_112"):
        rec = plan5[cid]
        seq = rec["seqs"][0]
        L = len(seq)
        gA = [sorted(e) for e in rec["oracle"][0]]
        gB = [sorted(e) for e in rec["oracle"][1]]

        P_v = compute_viennarna_bpp([seq])
        dec2 = decode_unified_v5(P_v, [seq], budget=2, profile="calibrated")
        blind_graphs = [dec2["graphs"][0], dec2["graphs"][1] if len(dec2["graphs"]) > 1 else dec2["graphs"][0]]
        f1_matrix = [[edge_f1(bg, gA), edge_f1(bg, gB)] for bg in blind_graphs]
        best_assign_2d = max(0.5 * (f1_matrix[0][0] + f1_matrix[1][1]), 0.5 * (f1_matrix[0][1] + f1_matrix[1][0]))
        print(
            f"  [{cid} L={L}] Unified_v5(K=2) blind graphs: |G1|={len(blind_graphs[0])}, |G2|={len(blind_graphs[1])} | "
            f"F1 vs (OracleA,OracleB): G1={f1_matrix[0]}, G2={f1_matrix[1]} (best 2-state F1={best_assign_2d:.4f})",
            flush=True,
        )

        ifd = host.featurize_rna_sequences(cid, [seq])
        tape = m0.DiffusionTape(4, len(ifd["ref_pos"]), 200, f"blind_e2e|{cid}")
        tc_u = host.run_trunk(ifd, seed_tag=f"blind_e2e|{cid}", cond_2d=None, has_protein_context=False, n_cycle=10)
        c1_idx = tc_u["topo"].rna_c1.cpu().numpy()

        xyz_u, _ = host.sample_tfg(tc_u, tape, mode="U", hpolish=False)
        xU = xyz_u.numpy()

        # Steer M1 toward blind G1 (competing against G2) and M2 toward blind G2 (competing against G1)
        x_modes = []
        for mi, (g_tgt, g_cmp) in enumerate([(blind_graphs[0], blind_graphs[1]), (blind_graphs[1], blind_graphs[0])]):
            P_g = np.zeros((L, L), dtype=np.float32)
            for u, v in g_tgt:
                P_g[u, v] = P_g[v, u] = 1.0
            cond_g = build_24ch_cond_from_pair_prob(P_g, [L])
            tc_m = host.run_trunk(ifd, seed_tag=f"blind_e2e|{cid}", cond_2d=cond_g, has_protein_context=False, n_cycle=10)
            gd_m = MultiModalGuide(tc_m["topo"], [make_2d_ss_term(tc_m["topo"].rna_c1, g_tgt, competitor_edges=g_cmp)], budget=0.14, rna_only_safety=True)
            xyz_m, _ = host.sample_tfg(tc_m, tape, mode="guided", guide=gd_m, hpolish=True, hpolish_rna_only=True, guide_stride=2)
            x_modes.append((xyz_m.numpy(), eval_geometry_safety(xyz_m.numpy(), tc_m["topo"])))

        xM1, gM1 = x_modes[0]
        xM2, gM2 = x_modes[1]
        satA_U = eval_2d_satisfaction_3d(xU, c1_idx, gA)["sat_frac_mean"]
        satB_U = eval_2d_satisfaction_3d(xU, c1_idx, gB)["sat_frac_mean"]
        satA_M1 = eval_2d_satisfaction_3d(xM1, c1_idx, gA)["sat_frac_mean"]
        satB_M1 = eval_2d_satisfaction_3d(xM1, c1_idx, gB)["sat_frac_mean"]
        satA_M2 = eval_2d_satisfaction_3d(xM2, c1_idx, gA)["sat_frac_mean"]
        satB_M2 = eval_2d_satisfaction_3d(xM2, c1_idx, gB)["sat_frac_mean"]
        best_3d_A = max(satA_M1, satA_M2)
        best_3d_B = max(satB_M1, satB_M2)
        cross_rmsd = float(np.mean([kabsch_rmsd(xM1[b, c1_idx], xM2[b, c1_idx]) for b in range(4)]))
        part3b[cid] = dict(
            L=L,
            blind_2d_f1_matrix=f1_matrix,
            blind_2d_best_mean_f1=round(best_assign_2d, 4),
            unsteered_sat_A=satA_U, unsteered_sat_B=satB_U,
            M1_sat_A=satA_M1, M1_sat_B=satB_M1,
            M2_sat_A=satA_M2, M2_sat_B=satB_M2,
            blind_best_3d_sat_A=best_3d_A, blind_best_3d_sat_B=best_3d_B,
            delta_best_dual_sat=round((best_3d_A - satA_U) + (best_3d_B - satB_U), 4),
            blind_cross_M1_M2_rmsd=round(cross_rmsd, 3),
            cl15_total=gM1["clash_lt15_total"] + gM2["clash_lt15_total"],
            cl20_total=gM1["clash_lt20_total"] + gM2["clash_lt20_total"],
            o3p_mean=round(0.5 * (gM1["o3p_bad_frac_mean"] + gM2["o3p_bad_frac_mean"]), 5),
        )
        print(
            f"    3D Blind Result: U(A/B)={satA_U:.3f}/{satB_U:.3f} -> M1(A/B)={satA_M1:.3f}/{satB_M1:.3f}, "
            f"M2(A/B)={satA_M2:.3f}/{satB_M2:.3f} | best(A/B)={best_3d_A:.3f}/{best_3d_B:.3f} (d_dual={part3b[cid]['delta_best_dual_sat']:+.3f}) | "
            f"RMSD(M1,M2)={cross_rmsd:.2f}A | cl15={part3b[cid]['cl15_total']} cl20={part3b[cid]['cl20_total']} o3p={part3b[cid]['o3p_mean']:.4f}",
            flush=True,
        )

    out = dict(part3a_active_2d_rnp=part3a, part3b_blind_mc_e2e=part3b, elapsed_s=round(time.perf_counter() - t0, 1))
    out_p = WORK / "eval/part3_gpu1_real2d_e2e.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[GPU 1 PART 3 COMPLETE] Saved -> {out_p} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
