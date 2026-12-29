#!/usr/bin/env python3
"""Supplementary Regime-B Ablation for Task B (`phase2_tfg_stress`):
Tests two key scientific questions revealed by Conservative Regime A (`max_rms_step=0.25 A`):
  1. **Extreme-clash O3'-P protection (`6u7z`, `6c27`)**: Does strengthening `final_polish` O3'-P weight
     (`w_o3p: 3.0 -> 12.0`, `steps: 30 -> 50`) eliminate the remaining `3.03%` O3'-P residual on `6u7z`
     (`RAW clash = 0.04183`) while keeping `Clash < 0.005`?
  2. **Active Mid-Noise Global Topology Steering (`6` Part-2 hard RNAs + `4` Part-3 multi-conformer RNAs)**:
     In Regime A (`max_rms_step = 0.25 A` applied to C1' atoms only), per-step displacements were ~1/60th
     of EDM's mid-noise stochasticity (`1.5 * sigma ~ 15-30 A`) and moved only 1/21 atoms per nucleotide.
     Regime B tests:
       - Higher-sigma window (`sigma in [1.0, 60.0]`), `K=4` inner clean-manifold steps per denoising step,
       - `sigma`-adaptive trust region (`max_atom_step = clamp(0.25 * sigma, 0.25, 2.5) A`),
       - **Residue-coherent rigid translation propagation**: when a coarse-grained C1'-level energy
         (`NMR NOE`, `SAXS Rg`, `SHAPE/DMS`, `MultiConf Repel`) produces a displacement on token `t`'s `C1'`
         atom, broadcast that translation coherently to ALL atoms of token `t` so the denoiser doesn't
         immediately snap back stretched nucleotides!
       - Followed by the exact geometry-certifying final polish (`E_clash + E_o3p`).

Strictly `inner_train`-only (`ZERO` overlap with `f0/f1/f2/D/E`), FP32 (`TF32=False`, Math SDPA).
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
STRESS_DIR = HUB / "node4090/phase2_tfg_stress"
PROTO_DIR = HUB / "node4090/phase2_tfg_proto"
for _p in (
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

import protenix.model.modules.primitives as _prims
import protenix.model.triangular.layers as _tri_layers
from protenix.model.protenix import update_input_feature_dict
from protenix.model.utils import expand_at_dim, rot_vec_mul

from energies import (
    ClashEnergy,
    CompositeTFGGuide,
    MultiConformerRepulsionEnergy,
    O3PEnergy,
    TFGEnergyTerm,
    WeightedTermSpec,
)
from io_adapters import load_inference_topology_from_bioassembly
from m0_rna_msa_eval import DiffusionTape, MSADrawTape
from omniv21_modules import extract_rna_token_mask
from p2_assembly_dataset import Featurizer
import prefetch_worker_v3 as pworker
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider
from rnet2_wrapper import UnifiedRNAProV3Model
from run_phase2_tfg_stress import (
    MC_FULL_ASM,
    _build_noisy_exp_constraints,
    _eval_draws,
    _fast_init,
    _move_to_dev,
    _np,
)
from sampler_tfg import sample_diffusion_taped_tfg
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host


def sample_diffusion_active_tfg(
    v2: Any,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_schedule: torch.Tensor,
    tape: Any,
    *,
    global_term: Optional[TFGEnergyTerm],
    global_weight: float,
    sigma_min: float,
    sigma_max: float,
    n_inner: int,
    lr_global: float,
    atom_to_token: np.ndarray,
    broadcast_residue_step: bool,
    e_clash: ClashEnergy,
    e_o3p: O3PEnergy,
    polish_steps: int = 50,
    polish_w_o3p: float = 12.0,
) -> torch.Tensor:
    """Active mid-noise TFG sampler with `sigma`-adaptive trust region + optional residue-coherent broadcast."""
    device = s_inputs.device
    dtype = torch.float32
    sd_cfg = v2.configs.sample_diffusion
    gamma0 = float(sd_cfg.get("gamma0", 0.8))
    gamma_min = float(sd_cfg.get("gamma_min", 1.0))
    noise_scale_lambda = float(sd_cfg.get("noise_scale_lambda", 1.003))
    step_scale_eta = float(sd_cfg.get("step_scale_eta", 1.5))

    a2t_t = torch.from_numpy(np.asarray(atom_to_token, dtype=np.int64)).to(device)
    n_tok = int(a2t_t.max().item()) + 1
    tok_counts = torch.bincount(a2t_t, minlength=n_tok).clamp_min(1).to(dtype).view(1, n_tok, 1)

    geom_guide = CompositeTFGGuide(
        terms=[
            WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
            WeightedTermSpec(e_o3p, weight=4.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
        ],
        step_size=0.35, max_atom_step=0.20, max_rms_step=0.10,
        final_polish_steps=polish_steps, final_polish_lr=0.25,
        final_polish_terms=[WeightedTermSpec(e_clash, weight=1.5), WeightedTermSpec(e_o3p, weight=polish_w_o3p)],
    )

    n_step = int(noise_schedule.numel() - 1)
    n_sample = tape.n_sample
    n_atom = tape.n_atom
    x_l = noise_schedule[0].to(device=device, dtype=dtype) * tape.x0_std.to(device=device, dtype=dtype)

    for step_i in range(n_step):
        c_tau_last = noise_schedule[step_i].to(device=device, dtype=dtype)
        c_tau = noise_schedule[step_i + 1].to(device=device, dtype=dtype)

        x_c = x_l - torch.mean(x_l, dim=-2, keepdim=True)
        rot_i = tape.rot[step_i].to(device=device, dtype=dtype)
        tr_i = tape.trans[step_i].to(device=device, dtype=dtype)
        x_l = rot_vec_mul(r=expand_at_dim(rot_i, dim=-3, n=n_atom), t=x_c) + tr_i[..., None, :]

        gamma = gamma0 if float(c_tau.item()) > gamma_min else 0.0
        t_hat_scalar = c_tau_last * (gamma + 1.0)
        delta_noise = torch.sqrt(torch.clamp(t_hat_scalar * t_hat_scalar - c_tau_last * c_tau_last, min=0.0))
        x_noisy = x_l + noise_scale_lambda * delta_noise * tape.eps[step_i].to(device=device, dtype=dtype)
        t_hat = t_hat_scalar.reshape(1).expand(n_sample).to(dtype)

        with torch.no_grad():
            x_denoised = v2.diffusion_module(
                x_noisy=x_noisy, t_hat_noise_level=t_hat, input_feature_dict=input_feature_dict,
                s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=None, pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                chunk_size=None, inplace_safe=False, enable_efficient_fusion=False,
            )

        sig = float(t_hat_scalar.item())
        # Active mid-noise global steering with sigma-adaptive trust region + residue-coherent broadcast!
        if global_term is not None and sigma_min <= sig <= sigma_max:
            max_step = max(0.30, min(2.50, 0.25 * sig))
            x_cur = x_denoised.detach().clone()
            for _ in range(int(n_inner)):
                with torch.enable_grad():
                    x_var = x_cur.detach().requires_grad_(True)
                    e_val = global_term.energy(x_var)
                    loss = (float(global_weight) * e_val).sum()
                    grad = torch.autograd.grad(loss, x_var)[0]
                if not torch.isfinite(grad).all():
                    break
                step_vec = -float(lr_global) * grad
                if broadcast_residue_step:
                    # Sum per-token force (e.g. from C1' atom) and apply coherently to ALL atoms of that token!
                    tok_step = torch.zeros((n_sample, n_tok, 3), device=device, dtype=dtype)
                    idx_exp = a2t_t.view(1, n_atom, 1).expand(n_sample, n_atom, 3)
                    tok_step.scatter_add_(1, idx_exp, step_vec)
                    # Note: for C1'-only energy, only 1 atom per token has non-zero grad, so tok_step IS the C1' step!
                    # If all atoms have grad (like Cryo-EM), average across token atoms so rigid motion stays bounded!
                    nonzero_cnt = torch.zeros((n_sample, n_tok, 1), device=device, dtype=dtype)
                    nz_mask = (step_vec.abs().sum(dim=-1, keepdim=True) > 1e-12).to(dtype)
                    nonzero_cnt.scatter_add_(1, a2t_t.view(1, n_atom, 1).expand(n_sample, n_atom, 1), nz_mask)
                    tok_step = tok_step / nonzero_cnt.clamp_min(1.0)
                    step_vec = tok_step[:, a2t_t, :]
                # Per-atom norm clip + per-sample RMS clip (adaptive to sigma!)
                anorm = torch.linalg.vector_norm(step_vec, dim=-1, keepdim=True).clamp_min(1e-8)
                step_vec = step_vec * torch.clamp(max_step / anorm, max=1.0)
                rms = torch.sqrt(torch.mean(step_vec.pow(2), dim=(-2, -1), keepdim=True).clamp_min(1e-12))
                step_vec = step_vec * torch.clamp((0.65 * max_step) / rms, max=1.0)
                x_cur = x_cur + step_vec
            x_denoised = x_cur

        # Local geometry guidance (low noise only)
        dx_g = geom_guide.compute_step(x_denoised, sigma=sig)
        x_denoised = x_denoised + dx_g

        delta = (x_noisy - x_denoised) / t_hat[..., None, None]
        dt = c_tau - t_hat
        x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

    x_l = geom_guide.run_final_geometry_polish(x_l)
    return x_l


def main() -> None:
    t0 = time.perf_counter()
    sel = json.loads((STRESS_DIR / "selected_inner_train_16.json").read_text(encoding="utf-8"))
    by_pdb = {r["pdb_id"].lower(): r for r in sel["selected_16"]}
    part2_pdbs = [p.lower() for p in sel["part2_6_exp_hint_pdbs"]]
    part3_pdbs = [p.lower() for p in sel["part3_4_multiconf_pdbs"]]
    polish_fix_pdbs = ["6u7z", "6c27"]
    target_order = list(dict.fromkeys(polish_fix_pdbs + part2_pdbs + part3_pdbs))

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

    polish_results = []
    part2_active_results = []
    part3_active_results = []

    for pdb in target_order:
        rec = by_pdb[pdb]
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
        del xyz_raw

        # 1. Extreme-clash O3'-P protection test (w_o3p = 12.0, steps = 50)
        if pdb in polish_fix_pdbs:
            with torch.autocast(device_type="cuda", enabled=False):
                xyz_pf = sample_diffusion_active_tfg(
                    host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape,
                    global_term=None, global_weight=0.0, sigma_min=0.0, sigma_max=0.0, n_inner=0, lr_global=0.0,
                    atom_to_token=topo.atom_to_token, broadcast_residue_step=False,
                    e_clash=e_clash, e_o3p=e_o3p, polish_steps=50, polish_w_o3p=12.0,
                )
            ev_pf = _eval_draws(xyz_pf.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
            polish_results.append({"pdb_id": pdb, "RAW": ev_raw["mean5"], "StrongO3P_Polish": ev_pf["mean5"]})
            print(
                f"[POLISH-FIX {pdb}] RAW: lddt={ev_raw['mean5']['rna_lddt']:.4f} cl={ev_raw['mean5']['clash']:.5f} o3p={ev_raw['mean5']['o3p_bad']:.4f} -> "
                f"w_o3p=12: lddt={ev_pf['mean5']['rna_lddt']:.4f} cl={ev_pf['mean5']['clash']:.5f} o3p={ev_pf['mean5']['o3p_bad']:.4f}",
                flush=True,
            )
            del xyz_pf

        # 2. Active Regime-B Experimental Constraints (6 hard RNAs)
        if pdb in part2_pdbs:
            res_names = aa.res_name
            rna_letters = []
            for ti_rna, ci_a in zip(topo.rna_token_indices, topo.c1p_atom_idx):
                rn = str(res_names[int(ci_a)] if int(ci_a) >= 0 else "N").strip().upper()
                rna_letters.append(rn if rn in ("A", "C", "G", "U") else "N")
            exp_c = _build_noisy_exp_constraints(pdb, gt_c, gt_m, topo, "".join(rna_letters), c1_valid)
            n_rna_nt = float(max(len(c1_valid), 1))
            active_specs = [
                ("Mod1_NMR_NOE_Active", exp_c["e_nmr"], float(max(exp_c["nmr_meta"]["n_sampled_10pct"], 1)) * 4.0, 1.0, 50.0, True),
                ("Mod2_SAXS_Rg_Active", exp_c["e_saxs"], n_rna_nt * 2.5, 1.0, 50.0, True),
                ("Mod3_CryoEM_8A_Active", exp_c["e_em"], n_rna_nt * 35.0, 1.5, 50.0, False),
                ("Mod4_SHAPE_DMS_Active", exp_c["e_react"], n_rna_nt * 10.0, 0.8, 30.0, True),
            ]
            row = {"pdb_id": pdb, "RAW": ev_raw["mean5"]}
            bits = [f"RAW={ev_raw['mean5']['rna_lddt']:.4f}(TM={ev_raw['mean5']['rna_tm']:.3f})"]
            for mname, mterm, mw, smin, smax, bcast in active_specs:
                with torch.autocast(device_type="cuda", enabled=False):
                    xyz_m = sample_diffusion_active_tfg(
                        host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape,
                        global_term=mterm, global_weight=mw, sigma_min=smin, sigma_max=smax,
                        n_inner=4, lr_global=0.8, atom_to_token=topo.atom_to_token,
                        broadcast_residue_step=bcast, e_clash=e_clash, e_o3p=e_o3p,
                        polish_steps=50, polish_w_o3p=12.0,
                    )
                evm = _eval_draws(xyz_m.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
                row[mname] = evm["mean5"]
                dl = evm["mean5"]["rna_lddt"] - ev_raw["mean5"]["rna_lddt"]
                dt = evm["mean5"]["rna_tm"] - ev_raw["mean5"]["rna_tm"]
                bits.append(f"{mname.split('_')[1]}={evm['mean5']['rna_lddt']:.4f}({dl:+.4f},dTM={dt:+.3f},cl={evm['mean5']['clash']:.4f})")
                del xyz_m
            part2_active_results.append(row)
            print(f"[P2-ACTIVE {pdb}] " + " | ".join(bits), flush=True)

        # 3. Active Regime-B Multi-Conformer Repulsion (4 multi-chain RNAs)
        if pdb in part3_pdbs:
            n_rna_nt = float(max(len(c1_valid), 1))
            e_repel = MultiConformerRepulsionEnergy(topo.c1p_atom_idx, margin_angstrom=6.0)
            with torch.autocast(device_type="cuda", enabled=False):
                xyz_mc = sample_diffusion_active_tfg(
                    host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape,
                    global_term=e_repel, global_weight=n_rna_nt * 8.0, sigma_min=1.5, sigma_max=60.0,
                    n_inner=4, lr_global=1.0, atom_to_token=topo.atom_to_token,
                    broadcast_residue_step=True, e_clash=e_clash, e_o3p=e_o3p,
                    polish_steps=50, polish_w_o3p=12.0,
                )
            ev_mc = _eval_draws(xyz_mc.cpu().numpy(), gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np, a2t_np, ch_np, cov_o3p, c1_valid, topo, p_rfm, v_rfm)
            part3_active_results.append({"pdb_id": pdb, "RAW": {"mean5": ev_raw["mean5"], "oracle5": ev_raw["oracle5"]}, "Active_MultiConf_Repel": {"mean5": ev_mc["mean5"], "oracle5": ev_mc["oracle5"]}})
            print(
                f"[P3-ACTIVE {pdb}] pwRMSD: {ev_raw['mean5']['pairwise_c1_rmsd_mean']:.2f}->{ev_mc['mean5']['pairwise_c1_rmsd_mean']:.2f}A "
                f"(max {ev_raw['mean5']['pairwise_c1_rmsd_max']:.2f}->{ev_mc['mean5']['pairwise_c1_rmsd_max']:.2f}A) | "
                f"clash0={ev_mc['mean5']['clash_zero_frac']*100:.0f}% o3p0={ev_mc['mean5']['o3p_zero_frac']*100:.0f}% | "
                f"Oracle lDDT: {ev_raw['oracle5']['rna_lddt']:.4f}->{ev_mc['oracle5']['rna_lddt']:.4f}",
                flush=True,
            )
            del xyz_mc

        del ifd, s_in, s_star, z_st, z_diff, pair_z, p_lm, c_l
        torch.cuda.empty_cache()

    p2_agg = {"n_targets": len(part2_active_results)}
    for k in ("RAW", "Mod1_NMR_NOE_Active", "Mod2_SAXS_Rg_Active", "Mod3_CryoEM_8A_Active", "Mod4_SHAPE_DMS_Active"):
        p2_agg[k] = {
            "mean_rna_lddt": round(float(np.mean([r[k]["rna_lddt"] for r in part2_active_results])), 5),
            "mean_rna_tm": round(float(np.mean([r[k]["rna_tm"] for r in part2_active_results])), 5),
            "mean_c1_rmsd": round(float(np.mean([r[k]["c1_rmsd"] for r in part2_active_results])), 4),
            "mean_clash": round(float(np.mean([r[k]["clash"] for r in part2_active_results])), 6),
            "clash_zero_draw_frac": round(float(np.mean([r[k]["clash_zero_frac"] for r in part2_active_results])), 4),
            "o3p_zero_draw_frac": round(float(np.mean([r[k]["o3p_zero_frac"] for r in part2_active_results])), 4),
        }
        p2_agg[k]["delta_rna_lddt_vs_RAW"] = round(p2_agg[k]["mean_rna_lddt"] - p2_agg["RAW"]["mean_rna_lddt"], 5)
        p2_agg[k]["delta_rna_tm_vs_RAW"] = round(p2_agg[k]["mean_rna_tm"] - p2_agg["RAW"]["mean_rna_tm"], 5)

    p3_agg = {"n_targets": len(part3_active_results)}
    for k in ("RAW", "Active_MultiConf_Repel"):
        p3_agg[k] = {
            "mean_pairwise_c1_rmsd": round(float(np.mean([r[k]["mean5"]["pairwise_c1_rmsd_mean"] for r in part3_active_results])), 4),
            "mean_pairwise_c1_rmsd_max": round(float(np.mean([r[k]["mean5"]["pairwise_c1_rmsd_max"] for r in part3_active_results])), 4),
            "clash_zero_draw_frac": round(float(np.mean([r[k]["mean5"]["clash_zero_frac"] for r in part3_active_results])), 4),
            "o3p_zero_draw_frac": round(float(np.mean([r[k]["mean5"]["o3p_zero_frac"] for r in part3_active_results])), 4),
            "mean5_rna_lddt": round(float(np.mean([r[k]["mean5"]["rna_lddt"] for r in part3_active_results])), 5),
            "oracle5_rna_lddt": round(float(np.mean([r[k]["oracle5"]["rna_lddt"] for r in part3_active_results])), 5),
        }

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "polish_o3p_fix": polish_results,
        "part2_active_summary": p2_agg,
        "part2_active_per_target": part2_active_results,
        "part3_active_summary": p3_agg,
        "part3_active_per_target": part3_active_results,
    }
    out_p = STRESS_DIR / "regime_ablation_report.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[REGIME-B COMPLETE] {out['elapsed_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
