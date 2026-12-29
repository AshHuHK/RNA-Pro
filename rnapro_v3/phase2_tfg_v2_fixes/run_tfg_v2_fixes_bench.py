#!/usr/bin/env python3
"""Task B (§21): Unit Tests & Live GPU 1 Benchmark for Phase 2 TFG v2 Targeted Fixes
(strictly `inner_train`-only; ZERO overlap with `f0/f1/f2/D/E`!):

  1. Unit Tests:
     - `PermutationInvariantNMRDistEnergy` autograd `gradcheck` + exact permutation invariance on
       shuffled 4-chain (`8x0s`) & 8-chain (`4rne`) homomers + bitwise identity on single-chain RNA.
     - `rigid_push_and_shake_polish` synthetic overlapping-dimer separation test (`Clash -> 0`, `O3'-P -> 0`).
  2. Live Benchmark 1 — Permutation-Invariant Multi-Chain NMR NOE (`6` Part-2 hard RNAs: `8x0s [4ch]`,
     `4rne [8ch]`, plus 4 single-chain `6mxq, 8uye, 2kzl, 6uet`, `S=5` FP32):
     - Compares `RAW` vs `Old_FixedChain_NOE` (from `regime_ablation_report.json`) vs `PermInv_NOE`!
  3. Live Benchmark 2 — Extreme-Clash Rigid Push + SHAKE O3'-P Polish (`6u7z`, `4frg`, `6c27`, `6vu1`, `S=5` FP32):
     - Compares `RAW` vs `Old_Arm1_Polish` (from `phase2_tfg_stress_report.json`) vs `RigidPush_SHAKE_Polish`!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
OUT_DIR = HUB / "node4090/phase2_tfg_v2_fixes"
STRESS_DIR = HUB / "node4090/phase2_tfg_stress"
PROTO_DIR = HUB / "node4090/phase2_tfg_proto"
for _p in (
    str(OUT_DIR),
    str(STRESS_DIR),
    str(PROTO_DIR),
    str(HUB / "node4090/phase1b_ranking"),
    str(HUB / "shared_code"),
    str(HUB / "nodeA/code"),
    str(LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_core"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_eval"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"),
    str(LEGACY / "work_phase2_20261225/p2_core"),
    str(LEGACY / "work_phase2_20261225/p2_data"),
    str(LEGACY / "work_protenix_v2_rna_20261224"),
    str(LEGACY / "work_protenix_v2_rna_20261224/omniv21_work"),
):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import torch

from protenix.model.protenix import update_input_feature_dict
from protenix.model.utils import expand_at_dim, rot_vec_mul

from energies import ClashEnergy, CompositeTFGGuide, NMRDistEnergy, O3PEnergy, WeightedTermSpec
from io_adapters import load_inference_topology_from_bioassembly
from m0_rna_msa_eval import DiffusionTape, MSADrawTape
from omniv21_modules import extract_rna_token_mask
from p2_assembly_dataset import Featurizer
import prefetch_worker_v3 as pworker
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider
from rnet2_wrapper import UnifiedRNAProV3Model
from run_phase2_tfg_stress import (
    F0_JSONL,
    F2_JSONL,
    MC_FULL_ASM,
    _build_noisy_exp_constraints,
    _eval_draws,
    _fast_init,
    _move_to_dev,
    _np,
)
from run_tfg_regime_ablation import sample_diffusion_active_tfg
from sampler_tfg import sample_diffusion_taped_tfg
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy
from tfg_v2_kernels import PermutationInvariantNMRDistEnergy, rigid_push_and_shake_polish, shake_project_o3p_
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host


def run_unit_tests(sel_by_pdb: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Verify gradcheck, exact homomer permutation invariance, single-chain identity, and synthetic clash+SHAKE."""
    # 1. Exact permutation invariance on real 8x0s (4ch) & 4rne (8ch) topologies!
    perm_tests = {}
    for pdb in ("8x0s", "4rne"):
        topo = load_inference_topology_from_bioassembly(Path(sel_by_pdb[pdb]["bioassembly_pkl"]), pdb)
        rng = np.random.default_rng(42)
        gt_fake = rng.normal(0.0, 12.0, size=(topo.n_atoms, 3)).astype(np.float64)
        c1s = topo.c1p_atom_idx[topo.c1p_atom_idx >= 0]
        # Sample 18 cross-chain pairs
        pairs = []
        for _ in range(18):
            i, j = int(rng.choice(c1s)), int(rng.choice(c1s))
            if i != j:
                pairs.append((i, j))
        pairs_arr = np.asarray(pairs, dtype=np.int64)
        d_gt = np.linalg.norm(gt_fake[pairs_arr[:, 0]] - gt_fake[pairs_arr[:, 1]], axis=-1)
        d_lo = np.maximum(d_gt - 0.5, 1.0).astype(np.float32)
        d_hi = (d_gt + 0.5).astype(np.float32)

        e_old = NMRDistEnergy(pairs_arr, d_lo, d_hi)
        e_pi = PermutationInvariantNMRDistEnergy(
            pairs_arr, d_lo, d_hi,
            atom_to_token=topo.atom_to_token, token_asym_id=topo.token_asym_id,
            token_orig_res_pos=topo.token_orig_res_pos, token_entity_seq_sha=topo.token_entity_seq_sha,
            c1p_atom_idx=topo.c1p_atom_idx, rna_token_indices=topo.rna_token_indices,
        )
        # Apply a non-trivial cyclic chain permutation to the coordinates!
        x_perm = gt_fake.copy()
        grp = e_pi.homomer_groups[0]
        for idx_c, ch_src in enumerate(grp):
            ch_dst = grp[(idx_c + 1) % len(grp)]
            for pos, a_src in e_pi._chain_pos_to_atom[ch_src].items():
                a_dst = e_pi._chain_pos_to_atom[ch_dst][pos]
                x_perm[a_dst] = gt_fake[a_src]
        x_t = torch.from_numpy(x_perm[None, :, :]).double().requires_grad_(True)
        val_old = float(e_old.energy(x_t).item())
        val_pi = float(e_pi.energy(x_t).item())
        assert val_old > 1.0, f"Expected large mismatch for fixed-chain NOE on permuted {pdb}, got {val_old}"
        assert val_pi < 1e-6, f"Expected ~0 energy for PermInv NOE on permuted {pdb}, got {val_pi}"

        perm_tests[pdb] = {
            "n_homomer_chains": len(grp),
            "old_fixed_chain_energy_on_permuted_gt": round(val_old, 3),
            "perminv_energy_on_permuted_gt": round(val_pi, 8),
        }

    # 1b. Fast exact autograd gradcheck on compact 4-chain x 3-nt = 12-atom synthetic homomer (<0.2s!)
    rng_gc = np.random.default_rng(7)
    a2t_gc = np.arange(12, dtype=np.int64)
    asym_gc = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
    pos_gc = np.array([0, 1, 2] * 4, dtype=np.int64)
    sha_gc = ["homomer_sha"] * 12
    pairs_gc = np.array([[0, 3], [1, 7], [2, 11], [4, 10]], dtype=np.int64)
    e_gc = PermutationInvariantNMRDistEnergy(
        pairs_gc, np.full(4, 4.0), np.full(4, 7.0),
        atom_to_token=a2t_gc, token_asym_id=asym_gc, token_orig_res_pos=pos_gc,
        token_entity_seq_sha=sha_gc, c1p_atom_idx=a2t_gc, rna_token_indices=a2t_gc,
    )
    x_gc = torch.from_numpy(rng_gc.normal(0.0, 5.0, size=(1, 12, 3))).double().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: e_gc.energy(z).sum(), (x_gc,), eps=1e-5, atol=1e-4, rtol=1e-3)
    perm_tests["compact_4ch_gradcheck_pass"] = True

    # 2. Single-chain exact bitwise identity check (`6mxq`)
    t_sc = load_inference_topology_from_bioassembly(Path(sel_by_pdb["6mxq"]["bioassembly_pkl"]), "6mxq")
    c1_sc = t_sc.c1p_atom_idx[t_sc.c1p_atom_idx >= 0]
    p_sc = np.stack([c1_sc[:10], c1_sc[-10:]], axis=1)
    d_lo_sc = np.full(10, 6.0, dtype=np.float32)
    d_hi_sc = np.full(10, 12.0, dtype=np.float32)
    x_sc = torch.randn(2, t_sc.n_atoms, 3, dtype=torch.float32) * 10.0
    diff_sc = float((
        NMRDistEnergy(p_sc, d_lo_sc, d_hi_sc).energy(x_sc)
        - PermutationInvariantNMRDistEnergy(
            p_sc, d_lo_sc, d_hi_sc,
            atom_to_token=t_sc.atom_to_token, token_asym_id=t_sc.token_asym_id,
            token_orig_res_pos=t_sc.token_orig_res_pos, token_entity_seq_sha=t_sc.token_entity_seq_sha,
            c1p_atom_idx=t_sc.c1p_atom_idx, rna_token_indices=t_sc.rna_token_indices,
        ).energy(x_sc)
    ).abs().max().item())
    assert diff_sc == 0.0, f"Single-chain identity drift: {diff_sc}"

    # 3. Synthetic overlapping dimer + broken O3'-P SHAKE test
    a2t = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    ach = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    o3p = np.array([[1, 2], [5, 6]], dtype=np.int64)
    # Chain 0 and chain 1 overlapping at ~0.8A, with stretched O3'-P = 2.1A!
    x_syn = torch.tensor([[[
        0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.6, 0.0, 0.0], [5.1, 0.0, 0.0],
        [0.4, 0.5, 0.0], [1.9, 0.5, 0.0], [4.0, 0.5, 0.0], [5.5, 0.5, 0.0],
    ]], dtype=torch.float32)
    ec = ClashEnergy(a2t, ach, d_cut=2.05)
    eo = O3PEnergy(o3p, d_lo=1.52, d_hi=1.69)
    x_fixed = rigid_push_and_shake_polish(
        x_syn, atom_to_token=a2t, atom_chain=ach, covalent_o3p_pairs=o3p, e_clash=ec, e_o3p=eo
    )
    d_o3p = torch.linalg.vector_norm(x_fixed[0, o3p[:, 0]] - x_fixed[0, o3p[:, 1]], dim=-1)
    assert bool(((d_o3p >= 1.50) & (d_o3p <= 1.72)).all().item()), f"SHAKE failed: {d_o3p}"
    assert float(ec.energy(x_fixed).item()) < 1e-4, f"Rigid push failed: {ec.energy(x_fixed)}"

    print(f"[PASS] Task B Unit Tests: 8x0s & 4rne PermInv exact + gradcheck + single-chain 0.0 diff + synthetic dimer SHAKE OK!", flush=True)
    return {"homomer_perm_tests": perm_tests, "single_chain_diff": diff_sc, "synthetic_dimer_shake_pass": True}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sel = json.loads((STRESS_DIR / "selected_inner_train_16.json").read_text(encoding="utf-8"))
    old_p1 = json.loads((STRESS_DIR / "phase2_tfg_stress_report.json").read_text(encoding="utf-8"))
    old_reg = json.loads((STRESS_DIR / "regime_ablation_report.json").read_text(encoding="utf-8"))
    sel_by_pdb = {r["pdb_id"].lower(): r for r in sel["selected_16"]}

    # Hard anti-leakage assertion (strictly inner_train only!)
    f0_pdbs = {json.loads(l)["pdb_id"].lower() for l in F0_JSONL.open() if l.strip()}
    f2_pdbs = {json.loads(l)["pdb_id"].lower() for l in F2_JSONL.open() if l.strip()}
    for p, r in sel_by_pdb.items():
        assert r["inner_val_v3_split"] == "inner_train" and p not in f0_pdbs and p not in f2_pdbs and r["release_date"] < "2025-07-01"

    unit_res = run_unit_tests(sel_by_pdb)

    part2_pdbs = [p.lower() for p in sel["part2_6_exp_hint_pdbs"]]  # 8x0s, 6mxq, 8uye, 4rne, 2kzl, 6uet
    clash_pdbs = ["6u7z", "4frg", "6c27", "6vu1"]                    # All extreme/high-clash (>0.02/atom) inner_train targets!
    all_targets = list(dict.fromkeys(part2_pdbs + clash_pdbs))

    old_p1_by_pdb = {r["pdb_id"].lower(): r for r in old_p1["part1_records"]}
    old_p2_active_by_pdb = {r["pdb_id"].lower(): r for r in old_reg["part2_active_per_target"]}

    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda:0")

    ban_list, _ = pworker.load_ban_1692()
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=None, banned_template_pdbs=ban_list, rna_msa_index_json=None, rna_msa_raw_dir=None,
        enable_prot_msa=True, enable_prot_template=True, enable_rna_msa=False,
        rna_msa_drop_prob=1.0, rfm_drop_prob=1.0, rfm_corrupt_prob=0.0,
        stage="eval", ref_pos_augment=False, global_cutoff_date="2025-06-30",
    )
    rfm_prov = RFMv3PriorProvider(mode="train_oof", oof_manifest_json=DEFAULT_OOF_MANIFEST, routes_tsv=DEFAULT_ROUTES_TSV, verified_asm_json=MC_FULL_ASM)

    n_cycle, n_sample, n_step = 10, 5, 200
    with _fast_init():
        host, cfg, _ = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device, n_cycle=n_cycle, n_sample=n_sample, n_step=n_step)
    cfg.use_msa, cfg.use_rna_msa, cfg.use_template = True, False, True
    model = UnifiedRNAProV3Model(host, use_rfm_branch=False, use_rnet2_branch=False, prediff_blocks=2)
    model.set_eval_mode()
    schedule = host.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)

    nmr_results: List[Dict[str, Any]] = []
    clash_results: List[Dict[str, Any]] = []

    for pdb in all_targets:
        rec = sel_by_pdb[pdb]
        pkl_path = Path(rec["bioassembly_pkl"])
        bio = featurizer.load_bioassembly(pkl_path)
        samp = featurizer.build_sample(
            bio, domain=rec["domain"], slot_seed_tag=f"tfg_stress|{pdb}",
            crop_size=10000, full_max_tokens=10000, training=False,
            rnp_interface_safe_crop=False, force_rna_msa=False, include_gt_labels=False,
        )
        ifd_raw = dict(samp["input_feature_dict"])
        ifd_raw.pop("bond_mask", None)
        ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(ifd_raw, device)))
        L, A = len(ifd["token_index"]), len(ifd["ref_pos"])
        rna_tok, chain = extract_rna_token_mask(ifd, L), ifd["asym_id"]
        mc = host.msa_module.msa_configs
        msa_tape = MSADrawTape(len(ifd["msa"]), n_cycle, f"TFG_STRESS|{pdb}|RNA_MSA_OFF", mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
        diff_tape = DiffusionTape(n_sample, A, n_step, f"TFG_STRESS|{pdb}")

        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond={"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False})
            s_in, s_star, z_st = model.forward_trunk(ifd, ctx, n_cycle=n_cycle, train_grad=False, use_bf16_trunk=False, depth_feat=0.0, msa_tape=msa_tape, chunk_size=None, rnet2_cond=None)
            z_diff = model.refine_pair(z_st, rna_tok, ctx)
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

        topo = load_inference_topology_from_bioassembly(pkl_path, pdb)
        atom_chain = topo.token_asym_id[topo.atom_to_token]
        rfm_cond = rfm_prov.build_cond(
            pdb_id=pdb, orig_n_rna_chains=topo.orig_n_rna_chains, n_tokens=topo.n_tokens,
            token_is_rna=topo.token_is_rna, token_asym_id=topo.token_asym_id,
            token_entity_seq_sha=topo.token_entity_seq_sha, token_orig_res_pos=topo.token_orig_res_pos,
            enabled=True, slot_tag=f"tfg_stress|{pdb}", p_corrupt=0.0,
        )
        rt = topo.rna_token_indices
        p_rfm = rfm_cond["rfm_pair"].numpy()[np.ix_(rt, rt, [0])][:, :, 0]
        v_rfm = rfm_cond["rfm_valid"].numpy()[np.ix_(rt, rt)]
        e_clash = ClashEnergy(topo.atom_to_token, atom_chain, d_cut=2.05)
        e_o3p = O3PEnergy(topo.covalent_o3p_pairs, d_lo=1.52, d_hi=1.69)

        ta, aa = bio["token_array"], bio["atom_array"]
        feat_gt = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt, labels_gt = feat_gt.get_all_input_features(), feat_gt.get_labels()
        o3p_gt = extract_o3p_covalent_and_legacy(ta, aa, training=False)
        gt_c = _np(labels_gt["coordinate"]).astype(np.float32)
        gt_m = _np(labels_gt["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna_np, is_prot_np = _np(ifd_gt["is_rna"]).astype(bool), _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
        a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
        cov_o3p = o3p_gt["covalent_o3p_pairs"].numpy()
        c1_idx_gt = np.asarray(o3p_gt["atom_indices"]["C1p"], dtype=np.int64)
        c1_valid = c1_idx_gt[(c1_idx_gt >= 0) & gt_m[np.maximum(c1_idx_gt, 0)]]

        with torch.autocast(device_type="cuda", enabled=False):
            xyz_raw = sample_diffusion_taped_tfg(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape, guide=None)
        ev_raw = _eval_draws(xyz_raw.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)

        # ---- Benchmark 1: Permutation-Invariant Multi-Chain NMR NOE ----
        if pdb in part2_pdbs:
            res_names = aa.res_name
            rna_letters = [
                (str(res_names[int(ci_a)]).strip().upper() if int(ci_a) >= 0 else "N")
                for ci_a in topo.c1p_atom_idx
            ]
            rna_letters = [c if c in ("A", "C", "G", "U") else "N" for c in rna_letters]
            exp_c = _build_noisy_exp_constraints(pdb, gt_c, gt_m, topo, "".join(rna_letters), c1_valid)
            old_e_nmr = exp_c["e_nmr"]
            e_nmr_pi = PermutationInvariantNMRDistEnergy(
                old_e_nmr._pairs,
                old_e_nmr._d_lo,
                old_e_nmr._d_hi,
                atom_to_token=topo.atom_to_token,
                token_asym_id=topo.token_asym_id,
                token_orig_res_pos=topo.token_orig_res_pos,
                token_entity_seq_sha=topo.token_entity_seq_sha,
                c1p_atom_idx=topo.c1p_atom_idx,
                rna_token_indices=topo.rna_token_indices,
                weights=old_e_nmr._w,
                huber_delta=old_e_nmr.huber_delta,
            )
            w_nmr = float(max(exp_c["nmr_meta"]["n_sampled_10pct"], 1)) * 4.0
            ts = time.perf_counter()
            with torch.autocast(device_type="cuda", enabled=False):
                xyz_pi = sample_diffusion_active_tfg(
                    host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape,
                    global_term=e_nmr_pi, global_weight=w_nmr, sigma_min=1.0, sigma_max=50.0,
                    n_inner=4, lr_global=0.8, atom_to_token=topo.atom_to_token,
                    broadcast_residue_step=True, e_clash=e_clash, e_o3p=e_o3p,
                    polish_steps=0, polish_w_o3p=12.0,
                )
                xyz_pi = rigid_push_and_shake_polish(
                    xyz_pi, atom_to_token=topo.atom_to_token, atom_chain=atom_chain,
                    covalent_o3p_pairs=topo.covalent_o3p_pairs, e_clash=e_clash, e_o3p=e_o3p,
                )
            dt_pi = round(time.perf_counter() - ts, 2)
            ev_pi = _eval_draws(xyz_pi.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
            old_m = old_p2_active_by_pdb[pdb]["Mod1_NMR_NOE_Active"]
            nmr_results.append({
                "pdb_id": pdb,
                "n_rna_chains": int(rec["n_rna_chains"]),
                "has_symmetry": bool(e_nmr_pi.has_symmetry),
                "RAW": ev_raw["mean5"],
                "Old_FixedChain_NOE": old_m,
                "PermInv_NOE": ev_pi["mean5"],
                "delta_vs_RAW_old": round(old_m["rna_lddt"] - ev_raw["mean5"]["rna_lddt"], 5),
                "delta_vs_RAW_perminv": round(ev_pi["mean5"]["rna_lddt"] - ev_raw["mean5"]["rna_lddt"], 5),
                "gain_perminv_vs_old": round(ev_pi["mean5"]["rna_lddt"] - old_m["rna_lddt"], 5),
                "seconds": dt_pi,
            })
            print(
                f"[FIX1 PermInv-NMR {pdb} nc={rec['n_rna_chains']}] "
                f"RAW={ev_raw['mean5']['rna_lddt']:.4f} | OldFixed={old_m['rna_lddt']:.4f} ({old_m['rna_lddt']-ev_raw['mean5']['rna_lddt']:+.4f}) | "
                f"PermInv={ev_pi['mean5']['rna_lddt']:.4f} ({ev_pi['mean5']['rna_lddt']-ev_raw['mean5']['rna_lddt']:+.4f}) | "
                f"cl={ev_pi['mean5']['clash']:.5f} o3p={ev_pi['mean5']['o3p_bad']:.4f} ({dt_pi}s)",
                flush=True,
            )
            del xyz_pi

        # ---- Benchmark 2: Extreme-Clash Rigid Push + SHAKE O3'-P Polish ----
        if pdb in clash_pdbs:
            ts = time.perf_counter()
            # Run low-noise geom diffusion (without final_polish) + rigid_push_and_shake_polish!
            g_low = CompositeTFGGuide(
                terms=[
                    WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                    WeightedTermSpec(e_o3p, weight=4.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
                ],
                step_size=0.35, max_atom_step=0.20, max_rms_step=0.10,
                final_polish_steps=0,
            )
            with torch.autocast(device_type="cuda", enabled=False):
                xyz_g = sample_diffusion_taped_tfg(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape, guide=g_low)
                xyz_rp = rigid_push_and_shake_polish(
                    xyz_g, atom_to_token=topo.atom_to_token, atom_chain=atom_chain,
                    covalent_o3p_pairs=topo.covalent_o3p_pairs, e_clash=e_clash, e_o3p=e_o3p,
                )
            dt_rp = round(time.perf_counter() - ts, 2)
            ev_rp = _eval_draws(xyz_rp.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
            # Also test pure post-RAW rigid_push_and_shake_polish (zero diffusion perturbation!)
            with torch.autocast(device_type="cuda", enabled=False):
                xyz_post = rigid_push_and_shake_polish(
                    xyz_raw, atom_to_token=topo.atom_to_token, atom_chain=atom_chain,
                    covalent_o3p_pairs=topo.covalent_o3p_pairs, e_clash=e_clash, e_o3p=e_o3p,
                )
            ev_post = _eval_draws(xyz_post.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)

            old_a1 = old_p1_by_pdb[pdb]["Arm1_TFG_Clash_O3P"]["mean5"]
            clash_results.append({
                "pdb_id": pdb,
                "n_rna_chains": int(rec["n_rna_chains"]),
                "RAW": ev_raw["mean5"],
                "Old_Arm1_Polish": old_a1,
                "TFG_RigidPush_SHAKE": ev_rp["mean5"],
                "PostRAW_RigidPush_SHAKE": ev_post["mean5"],
                "seconds": dt_rp,
            })
            print(
                f"[FIX2 Clash+SHAKE {pdb}] RAW: lddt={ev_raw['mean5']['rna_lddt']:.4f} cl={ev_raw['mean5']['clash']:.5f} | "
                f"OldA1: lddt={old_a1['rna_lddt']:.4f} cl={old_a1['clash']:.5f} o3p={old_a1['o3p_bad']:.4f} | "
                f"TFG+RP+SHAKE: lddt={ev_rp['mean5']['rna_lddt']:.4f} cl={ev_rp['mean5']['clash']:.5f} o3p={ev_rp['mean5']['o3p_bad']:.4f} | "
                f"PostRAW+RP+SHAKE: lddt={ev_post['mean5']['rna_lddt']:.4f} cl={ev_post['mean5']['clash']:.5f} o3p={ev_post['mean5']['o3p_bad']:.4f}",
                flush=True,
            )
            del xyz_g, xyz_rp, xyz_post

        del xyz_raw, ifd, s_in, s_star, z_st, z_diff, pair_z, p_lm, c_l
        torch.cuda.empty_cache()

    # Summaries
    def _nmr_agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n": len(rows),
            "RAW_lddt": round(float(np.mean([r["RAW"]["rna_lddt"] for r in rows])), 5),
            "Old_FixedChain_NOE_lddt": round(float(np.mean([r["Old_FixedChain_NOE"]["rna_lddt"] for r in rows])), 5),
            "PermInv_NOE_lddt": round(float(np.mean([r["PermInv_NOE"]["rna_lddt"] for r in rows])), 5),
            "delta_old_vs_RAW": round(float(np.mean([r["delta_vs_RAW_old"] for r in rows])), 5),
            "delta_perminv_vs_RAW": round(float(np.mean([r["delta_vs_RAW_perminv"] for r in rows])), 5),
            "PermInv_clash_zero_frac": round(float(np.mean([r["PermInv_NOE"]["clash_zero_frac"] for r in rows])), 4),
            "PermInv_o3p_zero_frac": round(float(np.mean([r["PermInv_NOE"]["o3p_zero_frac"] for r in rows])), 4),
        }

    nmr_summary = {
        "ALL_6": _nmr_agg(nmr_results),
        "HOMOMER_2": _nmr_agg([r for r in nmr_results if r["has_symmetry"]]),
        "SINGLE_CHAIN_4": _nmr_agg([r for r in nmr_results if not r["has_symmetry"]]),
    }

    clash_summary = {}
    for arm in ("RAW", "Old_Arm1_Polish", "TFG_RigidPush_SHAKE", "PostRAW_RigidPush_SHAKE"):
        clash_summary[arm] = {
            "mean_rna_lddt": round(float(np.mean([r[arm]["rna_lddt"] for r in clash_results])), 5),
            "mean_clash": round(float(np.mean([r[arm]["clash"] for r in clash_results])), 6),
            "clash_gt_0005_draw_frac": round(float(np.mean([r[arm]["clash_gt_0005_frac"] for r in clash_results])), 4),
            "mean_o3p_bad": round(float(np.mean([r[arm]["o3p_bad"] for r in clash_results])), 6),
            "o3p_zero_draw_frac": round(float(np.mean([r[arm]["o3p_zero_frac"] for r in clash_results])), 4),
        }

    out = {
        "split_scope": "STRICT_INNER_TRAIN_ONLY",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "unit_tests": unit_res,
        "fix1_perminv_nmr_summary": nmr_summary,
        "fix1_perminv_nmr_per_target": nmr_results,
        "fix2_extreme_clash_shake_summary": clash_summary,
        "fix2_extreme_clash_shake_per_target": clash_results,
    }
    (OUT_DIR / "tfg_v2_fixes_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Render crisp Chinese Markdown report
    md = [
        "# Phase 2 TFG v2 定点短板补强实测报告（严格 `inner_train`-Only）",
        "",
        f"- **严格防泄露范围**：全部靶标取自 `inner_train.jsonl`（与 `f0/f1/f2/D/E` **零重叠**，`release_date < 2025-07-01`）。",
        f"- **环境与耗时**：RTX 4090 FP32（`TF32=False`, Math SDPA, `S=5, n_step=200`）· 总耗时 `{out['elapsed_seconds']}s` · 零修改 `Protenix_v3`。",
        f"- **单元测试全绿**：`8x0s` (4链) 与 `4rne` (8链) 置换不变性精确验证（打乱链序后旧固定链 NOE 能量 `>{unit_res['homomer_perm_tests']['8x0s']['old_fixed_chain_energy_on_permuted_gt']:.1f}` → `PermInv` 精确 `0.000000`）+ `gradcheck` PASS + 单链精确 `0.0` 差 + 合成穿插二聚体 SHAKE 归零 PASS。",
        "",
        "## 一、补强 1：多链同源多聚体 NMR NOE 链置换不变匹配（`PermutationInvariantNMRDistEnergy`）",
        "",
        "| 子集 (`N`) | RAW RNA lDDT | 旧固定链 NOE (`Δ vs RAW`) | **新置换不变 `PermInv_NOE` (`Δ vs RAW`)** | `PermInv` 零碰撞率 | `PermInv` 零 O3'-P 率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sk in ("ALL_6", "HOMOMER_2", "SINGLE_CHAIN_4"):
        s = nmr_summary[sk]
        md.append(
            f"| `{sk}` (`{s['n']}`) | `{s['RAW_lddt']:.4f}` | `{s['Old_FixedChain_NOE_lddt']:.4f}` (`{s['delta_old_vs_RAW']:+.4f}`) | "
            f"**`{s['PermInv_NOE_lddt']:.4f}` (`{s['delta_perminv_vs_RAW']:+.4f}`)** | `{s['PermInv_clash_zero_frac']*100:.1f}%` | `{s['PermInv_o3p_zero_frac']*100:.1f}%` |"
        )
    md += [
        "",
        "### 逐靶对比明细",
        "| PDB | 链数/对称性 | RAW lDDT | 旧固定链 NOE (`Δ`) | **新 `PermInv_NOE` (`Δ`)** | `PermInv` 净改善 vs 旧版 | Clash / O3'-P |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in nmr_results:
        md.append(
            f"| `{r['pdb_id']}` | `{r['n_rna_chains']}ch` ({'同源对称' if r['has_symmetry'] else '单链'}) | `{r['RAW']['rna_lddt']:.4f}` | "
            f"`{r['Old_FixedChain_NOE']['rna_lddt']:.4f}` (`{r['delta_vs_RAW_old']:+.4f}`) | "
            f"**`{r['PermInv_NOE']['rna_lddt']:.4f}` (`{r['delta_vs_RAW_perminv']:+.4f}`)** | "
            f"`{r['gain_perminv_vs_old']:+.4f}` | `{r['PermInv_NOE']['clash']:.5f}` / `{r['PermInv_NOE']['o3p_bad']:.4f}` |"
        )
    md += [
        "",
        "## 二、补强 2：极端穿插刚体初推 + SHAKE 共价 `O3'-P` 投影（`6u7z / 4frg / 6c27 / 6vu1`，`RAW Clash > 0.02`）",
        "",
        "| 臂名 | 4 极端高碰撞靶 Mean-5 RNA lDDT | Mean-5 Clash | `Clash > 0.005` 抽样率 | Mean-5 O3'-P 违约 | `O3'-P == 0` 抽样率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("RAW", "Old_Arm1_Polish", "TFG_RigidPush_SHAKE", "PostRAW_RigidPush_SHAKE"):
        s = clash_summary[arm]
        md.append(
            f"| `{arm}` | `{s['mean_rna_lddt']:.4f}` | `{s['mean_clash']:.5f}` | `{s['clash_gt_0005_draw_frac']*100:.1f}%` | "
            f"`{s['mean_o3p_bad']:.5f}` | **`{s['o3p_zero_draw_frac']*100:.1f}%`** |"
        )
    md += [
        "",
        "### 逐靶对比明细（重点观测 `6u7z` 极端穿插 `RAW Clash=0.04183`）",
        "| PDB | RAW lDDT / Clash | 旧 Arm1 lDDT / Clash / O3'-P | **TFG+RigidPush+SHAKE lDDT / Clash / O3'-P** | **PostRAW+RigidPush+SHAKE lDDT / Clash / O3'-P** |",
        "|---|---|---|---|---|",
    ]
    for r in clash_results:
        md.append(
            f"| `{r['pdb_id']}` | `{r['RAW']['rna_lddt']:.4f}` / `{r['RAW']['clash']:.5f}` | "
            f"`{r['Old_Arm1_Polish']['rna_lddt']:.4f}` / `{r['Old_Arm1_Polish']['clash']:.5f}` / `{r['Old_Arm1_Polish']['o3p_bad']:.4f}` | "
            f"**`{r['TFG_RigidPush_SHAKE']['rna_lddt']:.4f}` / `{r['TFG_RigidPush_SHAKE']['clash']:.5f}` / `{r['TFG_RigidPush_SHAKE']['o3p_bad']:.4f}`** | "
            f"**`{r['PostRAW_RigidPush_SHAKE']['rna_lddt']:.4f}` / `{r['PostRAW_RigidPush_SHAKE']['clash']:.5f}` / `{r['PostRAW_RigidPush_SHAKE']['o3p_bad']:.4f}`** |"
        )

    (OUT_DIR / "REPORT_TFG_V2_FIXES.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[TASK B V2 FIXES COMPLETE] {out['elapsed_seconds']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
