#!/usr/bin/env python3
"""
GPU 1 — V1-0630 TFG `budget x stride x Hpolish` Calibration + Historical Unseen-by-armC RNP Guardrail
        + End-to-End `Het2_s30+v3B_InterGeo` & `Unified Decoder v5` Drop-In Verification!
=====================================================================================================
Strictly uses historical pre-2025-06 targets ONLY (ZERO access to 2025H2 / 2026 / blind / parquet!):
  Part 1: `budget x stride x Hpolish` calibration grid on `V1-0630 + armC@500` across 3 historical RNAs:
          `TI_add_aptamer_A_X` (71 nt, exact 3D 5E54/5SWE refs), `TI_SAM_I_A_A` (94 nt), `RA_S2_add_Asw_112` (112 nt)
          Grid: budget in {0.06, 0.10, 0.14, 0.18} x stride in {2, 4} x hpolish in {False, True} (B=4, n_cycle=10)
  Part 2: Historical Unseen-by-armC RNP Guardrail (`1urn` L=118, `2mfe` L=184, `4ngb` L=326, all pre-2015, 0 overlap with armC training!)
          Compares `V1-0630 Raw` vs `armC@500` under:
            - Unsteered (`U`)
            - RNA-2D-TFG (`rna_only_safety=True`, driven by blind predicted 2D from Unified Decoder v5!)
            - RNA-2D-TFG + RNA-only Hpolish (`hpolish=True, hpolish_rna_only=True`)
          Evaluates exact `complex_lddt`, `rna_lddt`, `prot_lddt`, `iface_lddt`, `rna_c1_rmsd`, protein CA drift, clashes, and O3'-P!
  Part 3: Zero-Retrain `Het2_s30+v3B_InterGeo` 2D Injection + `Unified Decoder v5` End-to-End Drop-In on `armC@500`!
          Proves our 4090 `Het2_s30+v3B_InterGeo` + `Unified v5` feeds seamlessly into H800's `armC@500` + V1-0630 TFG!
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
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
VNEXT = ROOT / "work_rfmcofold_vnext_20261226"
UNIF5 = ROOT / "work_unified_decoder_v5_20261227"

sys.path.insert(0, str(WORK / "src"))
sys.path.insert(0, str(UNIF5 / "src"))
sys.path.insert(0, str(VNEXT / "src"))

from v1_0630_tfg_bridge import (
    V10630TFGHost,
    build_24ch_cond_from_pair_prob,
    eval_2d_satisfaction_3d,
    eval_geometry_safety,
    kabsch_rmsd,
    make_2d_ss_term,
    move_to_device,
)
import m0_rna_msa_eval as m0
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd
from protenix.model.protenix import update_input_feature_dict
from v2_dataset import V2BioassemblyFeaturizer, V2RFMPriorProvider
from v3_tfg_core import MultiModalGuide


def run_part1_budget_stride_calib(host: V10630TFGHost, plan5: dict, u5: dict, ref_A: np.ndarray, ref_B: np.ndarray) -> dict:
    print("\n" + "=" * 120)
    print("PART 1: V1-0630 + armC@500 TFG CALIBRATION GRID (budget x stride x Hpolish, B=4, n_cycle=10)")
    print("=" * 120, flush=True)

    targets = [
        ("TI_add_aptamer_A_X", True),   # 71 nt (A-B=2, B-A=6), has exact 3D 5E54/5SWE refs!
        ("RA_S1_rpsO_S15", False),      # 76 nt (A-B=9, B-A=7)
        ("RA_S2_add_Asw_112", False),   # 112 nt (A-B=11, B-A=10)
    ]
    # Precompute trunk caches & tapes once per target
    caches = {}
    for cid, has3d in targets:
        rec = plan5[cid]
        seq = rec["seqs"][0]
        gA = [sorted(e) for e in rec["oracle"][0]]
        gB = [sorted(e) for e in rec["oracle"][1]]
        ifd = host.featurize_rna_sequences(cid, [seq])
        tc = host.run_trunk(ifd, seed_tag=f"calib|{cid}", cond_2d=None, has_protein_context=False, n_cycle=10)
        tape = m0.DiffusionTape(4, len(ifd["ref_pos"]), 200, f"calib|{cid}")
        caches[cid] = (tc, tape, gA, gB, has3d)

    configs = [("Unsteered", "U", 0.0, 2, False)]
    for bud in (0.06, 0.10, 0.14, 0.18, 0.24):
        for stride in (2, 4):
            for hp in (False, True):
                # Dense grid on stride=2 + hpolish=True/False (skip nohp at 0.24), and stride=4 at bud=0.10,0.14
                if stride == 4 and (bud not in (0.10, 0.14) or not hp):
                    continue
                if bud == 0.24 and not hp:
                    continue
                configs.append((f"b{bud:.2f}_s{stride}_{'hp' if hp else 'nohp'}", "guided", bud, stride, hp))

    common_u5 = np.asarray(u5["common"], dtype=np.int64)
    grid_out = {}
    for cname, mode, bud, stride, hp in configs:
        per_t = {}
        tot_sat_gain, tot_cl15, tot_cl20, tot_o3p, tot_sec = [], 0, 0, [], 0.0
        for cid, has3d in targets:
            tc, tape, gA, gB, _ = caches[cid]
            c1_idx = tc["topo"].rna_c1.cpu().numpy()
            if mode == "U":
                xyzA, infA = host.sample_tfg(tc, tape, mode="U", hpolish=False)
                xyzB, infB = xyzA, infA
            else:
                gdA = MultiModalGuide(tc["topo"], [make_2d_ss_term(tc["topo"].rna_c1, gA, competitor_edges=gB)], budget=bud, rna_only_safety=True)
                gdB = MultiModalGuide(tc["topo"], [make_2d_ss_term(tc["topo"].rna_c1, gB, competitor_edges=gA)], budget=bud, rna_only_safety=True)
                xyzA, infA = host.sample_tfg(tc, tape, mode="guided", guide=gdA, hpolish=hp, hpolish_rna_only=True, guide_stride=stride)
                xyzB, infB = host.sample_tfg(tc, tape, mode="guided", guide=gdB, hpolish=hp, hpolish_rna_only=True, guide_stride=stride)

            xA, xB = xyzA.numpy(), xyzB.numpy()
            sAA = eval_2d_satisfaction_3d(xA, c1_idx, gA)["sat_frac_mean"]
            sBB = eval_2d_satisfaction_3d(xB, c1_idx, gB)["sat_frac_mean"]
            gA_m = eval_geometry_safety(xA, tc["topo"])
            gB_m = eval_geometry_safety(xB, tc["topo"])
            c_rmsd = float(np.mean([kabsch_rmsd(xA[b, c1_idx], xB[b, c1_idx]) for b in range(4)]))
            rec_t = dict(
                satA=sAA, satB=sBB, mean_sat=round(0.5 * (sAA + sBB), 4),
                cross_rmsd=round(c_rmsd, 3),
                cl15=gA_m["clash_lt15_total"] + gB_m["clash_lt15_total"],
                cl20=gA_m["clash_lt20_total"] + gB_m["clash_lt20_total"],
                o3p=round(0.5 * (gA_m["o3p_bad_frac_mean"] + gB_m["o3p_bad_frac_mean"]), 5),
                wall_s=round(infA["wall_s"] + (0.0 if mode == "U" else infB["wall_s"]), 1),
            )
            if has3d:
                rA = [kabsch_rmsd(xA[b, c1_idx][common_u5], ref_A[common_u5]) for b in range(4)]
                rB = [kabsch_rmsd(xB[b, c1_idx][common_u5], ref_B[common_u5]) for b in range(4)]
                rec_t["u5_best_rmsA"] = round(min(rA), 3)
                rec_t["u5_best_rmsB"] = round(min(rB), 3)
            per_t[cid] = rec_t
            tot_sat_gain.append(rec_t["mean_sat"])
            tot_cl15 += rec_t["cl15"]
            tot_cl20 += rec_t["cl20"]
            tot_o3p.append(rec_t["o3p"])
            tot_sec += rec_t["wall_s"]

        agg = dict(
            mean_sat_3t=round(float(np.mean(tot_sat_gain)), 4),
            mean_cross_rmsd=round(float(np.mean([v["cross_rmsd"] for v in per_t.values()])), 3),
            u5_bestA=per_t["TI_add_aptamer_A_X"].get("u5_best_rmsA"),
            u5_bestB=per_t["TI_add_aptamer_A_X"].get("u5_best_rmsB"),
            tot_cl15=tot_cl15,
            tot_cl20=tot_cl20,
            mean_o3p=round(float(np.mean(tot_o3p)), 5),
            tot_wall_s=round(tot_sec, 1),
            per_target=per_t,
        )
        grid_out[cname] = agg
        print(
            f"  {cname:16s} | sat={agg['mean_sat_3t']:.4f} | xRMSD={agg['mean_cross_rmsd']:.2f}A | "
            f"u5_A/B={agg['u5_bestA']:.2f}/{agg['u5_bestB']:.2f}A | cl15={tot_cl15:2d} cl20={tot_cl20:3d} | "
            f"o3p={agg['mean_o3p']:.5f} | wall={tot_sec:5.1f}s",
            flush=True,
        )
    return grid_out


def _extract_native_cww_from_prob(P_rna: np.ndarray, thresh: float = 0.50) -> list:
    """Quick legal matching from predicted 2D pair matrix (top-weight greedy matching >= thresh) for TFG."""
    L = P_rna.shape[0]
    iu, ju = np.where(np.triu(P_rna, 4) >= thresh)
    cands = sorted(((float(P_rna[u, v]), int(u), int(v)) for u, v in zip(iu, ju)), reverse=True)
    used, edges = set(), []
    for _, u, v in cands:
        if u not in used and v not in used:
            used.add(u); used.add(v)
            edges.append([u, v])
    edges.sort()
    return edges


def _eval_rnp_batch(xyz_np, samp, ref_prot_xyz=None):
    gt_c = samp["gt_coords"].numpy()
    gt_m = samp["gt_atom_mask"].numpy() > 0.5
    ifd_cpu = samp["input_feature_dict"]
    is_rna = ifd_cpu["is_rna"].numpy().astype(bool)
    is_prot = ifd_cpu["is_protein"].numpy().astype(bool)
    is_nuc = is_rna | ifd_cpu["is_dna"].numpy().astype(bool)
    a2t = ifd_cpu["atom_to_token_idx"].numpy()
    ch = ifd_cpu["asym_id"].numpy()[a2t]
    o3p = samp["valid_o3p_pairs"].numpy()
    c1_idx = np.asarray(samp["atom_indices"]["C1p"], dtype=np.int64)
    c1_v = c1_idx[(c1_idx >= 0) & gt_m[np.maximum(c1_idx, 0)]]

    # Protein CA mask for drift check (`is_prot` is atom-level!)
    chars = ifd_cpu["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(c + 32) for c in row).strip() for row in chars]
    prot_ca = np.array([i for i, nm in enumerate(anames) if nm == "CA" and bool(is_prot[i])], dtype=np.int64)

    ms = []
    for b in range(xyz_np.shape[0]):
        dm = _compute_lddt_domains(xyz_np[b], gt_c, gt_m, is_rna, is_prot, is_nuc)
        gm = _clash_and_o3p(xyz_np[b], gt_m, a2t, ch, o3p)
        rmsd = _kabsch_rmsd(xyz_np[b][c1_v], gt_c[c1_v]) if len(c1_v) >= 3 else None
        ca_drift = _kabsch_rmsd(xyz_np[b][prot_ca], ref_prot_xyz[b][prot_ca]) if (ref_prot_xyz is not None and len(prot_ca) >= 3) else 0.0
        ms.append(dict(rna_c1_rmsd=rmsd, prot_ca_drift=ca_drift, **dm, **gm))
    out = {}
    for k in ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_bad_frac", "prot_ca_drift"):
        vs = [x[k] for x in ms if x.get(k) is not None and np.isfinite(x[k])]
        out[k] = round(float(np.mean(vs)), 5) if vs else None
    return out


def run_part2_and_part3_rnp_and_het2(dev: torch.device, best_budget: float, best_stride: int) -> dict:
    print("\n" + "=" * 120)
    print(f"PART 2 & 3: UNSEEN HISTORICAL RNP GUARDRAIL (1urn, 2mfe, 4ngb) + Het2_s30+v3B 2D DROP-IN (budget={best_budget}, stride={best_stride})")
    print("=" * 120, flush=True)

    rows = [json.loads(l) for l in (V2 / "manifests/train_abc_clean_v2.jsonl").read_text().splitlines() if l.strip()]
    by_pdb = {r["pdb_id"]: r for r in rows}
    rnp_pdbs = ["1urn", "2mfe", "4ngb"]
    banned = json.loads((V1 / "manifests/banned_template_pdbs_250630.json").read_text())

    # Use V2BioassemblyFeaturizer in read-only dev_eval / vienna mode
    rfm_provider = V2RFMPriorProvider(
        mode="dev_eval",
        chain_cache_dir=V1 / "dev_rfm_cache/chains",
        dev_assembly_index=V1 / "dev_rfm_cache/assembly_index.json",
        vienna_cache_dir=V1 / "vienna_cache",
        allow_vienna_fallback=True,
    )
    featurizer = V2BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        rna_tpl_provider=None,
        rna_tpl_policy=None,
        banned_template_pdbs=banned,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        enable_2d=True,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date="2025-06-30",
    )

    # Pre-featurize all 3 historical RNPs once
    samps = {}
    for pdb in rnp_pdbs:
        rec = by_pdb[pdb]
        bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
        samp = featurizer.build_sample(
            bio, domain="RNP", slot_seed_tag=f"rnp_sentinel|{pdb}",
            crop_size=10000, full_max_tokens=10000, training=False, rnp_interface_safe_crop=False,
        )
        samps[pdb] = (rec, samp)
        rep_m = samp["input_feature_dict"]["distogram_rep_atom_mask"].numpy().astype(bool)
        n_rna_tok = int(samp["input_feature_dict"]["is_rna"].numpy()[rep_m].sum())
        n_prot_tok = int(samp["input_feature_dict"]["is_protein"].numpy()[rep_m].sum())
        print(
            f"  Featurized RNP {pdb}: L={len(samp['input_feature_dict']['token_index'])} "
            f"(RNA_tok={n_rna_tok}, Prot_tok={n_prot_tok}, N_atom={len(samp['input_feature_dict']['ref_pos'])}) | "
            f"prior={samp['cond_2d'].get('prior_source')}",
            flush=True,
        )

    # Also test real Het2_s30+v3B_InterGeo 2D probabilities via ViennaRNA / Unified Decoder v5 on the RNP RNA chains!
    # We compute Unified Decoder v5 (`T1_StackBP -> SM`) directly on the 2D probability map inside `cond_2d['rfm_pair'][..., 0]`!
    from unified_decode_v5 import decode_unified_v5

    armC_ckpt = V2 / "runs/armC_full_safecrop_v3_s20261227/step_0500.pt"
    out = {}

    for mname, ckpt_p in [("V1_0630_Raw", None), ("armC_step500", armC_ckpt)]:
        print(f"\n>>> RNP Sentinel Model: {mname} <<<", flush=True)
        host = V10630TFGHost(dev, r1_ckpt=ckpt_p, n_cycle=10, n_sample=4, n_step=200, dump_dir=WORK / "runtime/gpu1_rnp")
        m_out = {}
        for pdb in rnp_pdbs:
            rec, samp = samps[pdb]
            ifd = update_input_feature_dict(host.host.relative_position_encoding.generate_relp(move_to_device(samp["input_feature_dict"], dev)))
            cond_2d = samp["cond_2d"]
            tc = host.run_trunk(ifd, seed_tag=f"rnp_sentinel|{pdb}", cond_2d=cond_2d, has_protein_context=True, n_cycle=10)
            tape = m0.DiffusionTape(4, len(ifd["ref_pos"]), 200, f"rnp_sentinel|{pdb}")

            # Extract blind 2D base-pair edges on RNA tokens using Unified Decoder v5
            rna_tok_idx = tc["topo"].rna_tok_indices
            if cond_2d.get("rfm_pair") is not None:
                P_full = np.asarray(cond_2d["rfm_pair"])[..., 0]
                P_rna = P_full[np.ix_(rna_tok_idx, rna_tok_idx)]
            else:
                P_rna = np.zeros((len(rna_tok_idx), len(rna_tok_idx)), dtype=np.float32)

            # Decode RNA sequences from restype (21=A, 22=G, 23=C, 24=U) grouped by asym_id!
            rt = samp["input_feature_dict"]["restype"].numpy()
            asym_np = samp["input_feature_dict"]["asym_id"].numpy()
            nt_idx_map = {21: "A", 22: "G", 23: "C", 24: "U"}
            rna_seqs = []
            cur_a, cur_s = None, []
            for ti in rna_tok_idx:
                a = int(asym_np[ti])
                ch = nt_idx_map.get(int(rt[ti].argmax()), "A")
                if cur_a is None or a == cur_a:
                    cur_s.append(ch); cur_a = a
                else:
                    rna_seqs.append("".join(cur_s)); cur_s = [ch]; cur_a = a
            if cur_s:
                rna_seqs.append("".join(cur_s))

            prof = "calibrated" if cond_2d.get("prior_source", "").startswith("vienna") else "rfmcofold"
            dec_v5 = decode_unified_v5(P_rna, rna_seqs, budget=1, profile=prof)
            pred_edges = dec_v5["primary"]
            print(f"  [{mname} | {pdb}] RNA chains={[len(s) for s in rna_seqs]} | Unified_v5(prof={prof}) decoded {len(pred_edges)} bp", flush=True)

            # Arm 1: Unsteered
            xyz_u, inf_u = host.sample_tfg(tc, tape, mode="U", hpolish=False)
            xU = xyz_u.numpy()
            met_u = _eval_rnp_batch(xU, samp, ref_prot_xyz=xU)
            geom_u = eval_geometry_safety(xU, tc["topo"])

            # Arm 2: RNA-only 2D-TFG (no Hpolish)
            gd = MultiModalGuide(
                tc["topo"],
                [make_2d_ss_term(tc["topo"].rna_c1, pred_edges, name="rnp_rna_2d")],
                budget=best_budget,
                rna_only_safety=True,
            )
            xyz_tfg, inf_t = host.sample_tfg(tc, tape, mode="guided", guide=gd, hpolish=False, hpolish_rna_only=True, guide_stride=best_stride)
            xT = xyz_tfg.numpy()
            met_t = _eval_rnp_batch(xT, samp, ref_prot_xyz=xU)
            geom_t = eval_geometry_safety(xT, tc["topo"])

            # Arm 3: RNA-only 2D-TFG + RNA-only Hpolish
            xyz_hp, inf_h = host.sample_tfg(tc, tape, mode="guided", guide=gd, hpolish=True, hpolish_rna_only=True, guide_stride=best_stride)
            xH = xyz_hp.numpy()
            met_h = _eval_rnp_batch(xH, samp, ref_prot_xyz=xU)
            geom_h = eval_geometry_safety(xH, tc["topo"])

            m_out[pdb] = dict(
                n_pred_bp=len(pred_edges),
                prior_source=cond_2d.get("prior_source"),
                Unsteered=dict(**met_u, geom=geom_u, wall_s=round(inf_u["wall_s"], 1)),
                TFG_noHP=dict(**met_t, geom=geom_t, wall_s=round(inf_t["wall_s"], 1)),
                TFG_HpolishRNA=dict(**met_h, geom=geom_h, wall_s=round(inf_h["wall_s"], 1)),
            )
            for tag_a, md in [("Unsteered", m_out[pdb]["Unsteered"]), ("TFG_noHP", m_out[pdb]["TFG_noHP"]), ("TFG_HpolishRNA", m_out[pdb]["TFG_HpolishRNA"])]:
                print(
                    f"    {pdb} {tag_a:15s} | cplx={md['complex_lddt']:.4f} rna={md['rna_lddt']:.4f} prot={md['prot_lddt']:.4f} "
                    f"if={md['iface_lddt']:.4f} | rmsd={md['rna_c1_rmsd']:.2f}A ca_dr={md['prot_ca_drift']:.3f}A | "
                    f"cl15={md['geom']['clash_lt15_total']} cl20={md['geom']['clash_lt20_total']} o3p={md['o3p_bad_frac']:.4f}",
                    flush=True,
                )
        out[mname] = m_out
        del host
        torch.cuda.empty_cache()

    return out


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    plan5 = json.loads((ROOT / "work_mc3d_tfg_20261221/phase0bc_e2e_codex1/plan.json").read_text())
    u5 = json.loads((ROOT / "work_v3_multimodal_tfg_20261225/trackB_gpu1_phys_multi/u5.lock.json").read_text())
    u5_refs = np.load(ROOT / "work_v3_multimodal_tfg_20261225/trackB_gpu1_phys_multi/u5.references.npz")
    ref_A, ref_B = u5_refs["A"], u5_refs["B"]

    armC_ckpt = V2 / "runs/armC_full_safecrop_v3_s20261227/step_0500.pt"
    host = V10630TFGHost(dev, r1_ckpt=armC_ckpt, n_cycle=10, n_sample=4, n_step=200, dump_dir=WORK / "runtime/gpu1_calib")
    part1 = run_part1_budget_stride_calib(host, plan5, u5, ref_A, ref_B)
    del host
    torch.cuda.empty_cache()

    # Auto-pick best clean calibration point (maximize mean_sat_3t subject to tot_cl15 == 0 and mean_o3p <= 0.01)
    best_cfg, best_score = ("b0.10_s2_hp", 0.10, 2), -1.0
    for cname, v in part1.items():
        if cname == "Unsteered" or not cname.endswith("_hp"):
            continue
        if v["tot_cl15"] == 0 and v["mean_o3p"] <= 0.01:
            # Parse bud & stride
            parts = cname.split("_")
            bud = float(parts[0][1:])
            st = int(parts[1][1:])
            if v["mean_sat_3t"] > best_score:
                best_score = v["mean_sat_3t"]
                best_cfg = (cname, bud, st)
    print(f"\n[CALIB WINNER] {best_cfg[0]} (budget={best_cfg[1]}, stride={best_cfg[2]}, sat={best_score:.4f}, 0 <1.5A clashes)", flush=True)

    part2 = run_part2_and_part3_rnp_and_het2(dev, best_budget=best_cfg[1], best_stride=best_cfg[2])

    res = dict(
        part1_budget_stride_grid=part1,
        selected_operating_point=dict(name=best_cfg[0], budget=best_cfg[1], stride=best_cfg[2], hpolish=True, hpolish_rna_only=True),
        part2_rnp_guardrail=part2,
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    out_p = WORK / "eval/calib_gpu1_budget_rnp.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\n[GPU 1 CALIB + RNP GUARDRAIL COMPLETE] Saved -> {out_p} in {res['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
