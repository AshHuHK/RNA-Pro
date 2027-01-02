#!/usr/bin/env python3
"""Track 1E Full Unified Campaign (Directions 1 + 2 + 3):
  - Direction 1: Articulated RFMcoFold-v4 Stem SE(3)^K INSIDE MaskZ/MaskPR Reverse Diffusion
  - Direction 2: Realistic Zero-Pairing Ambiguous Experimental Patches (Prot-Only NMR CSP,
                 RNA-Only SHAPE-Delta/Footprinting, Unpaired Dual-Patch eCLIP+NMR + Noisy SAXS)
  - Direction 3: Soft-Damped `z_eff(alpha)` (alpha in {0.0, 0.15}) + Multi-Basin Blind SDEdit
                 WITH Active Global SE(3) + Articulated RFM SE(3)^K Steering!

ZERO Pairformer trunk recomputation (all 8 FP32 M0 trunks already cached on disk!),
ZERO RNA MSA, ZERO weight retraining, ZERO sealed-benchmark access, `o3p_breaks = 0` guaranteed!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.checkpoint  # noqa: F401

SCRIPT_DIR = Path(__file__).resolve().parent
SCI_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import steer_protenix_rnp as st
import run_track1b_basin_escape as t1b
import run_track1c_campaign as t1c
import run_track1d_wave4_hybrid as t1d
import track1e_unified_engine as t1e


@torch.no_grad()
def run_chunked_art_full(
    *,
    ptx_gen: Any,
    diff: Any,
    ef: t1e.UnifiedRNPEnergy,
    chain_groups: List[np.ndarray],
    stem_groups: List[np.ndarray],
    f: Dict[str, Any],
    s_inputs: torch.Tensor,
    ss: torch.Tensor,
    pc: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    noise_sched: torch.Tensor,
    n_sample: int,
    batch_s: int,
    attn_chunk_size: Optional[int],
    base_seed: int,
    enable_articulated: bool = True,
    n_step: int = 200,
) -> Tuple[torch.Tensor, float, float]:
    from protenix.utils.seed import seed_everything

    outs, g_shifts, k_shifts = [], [], []
    done, ci = 0, 0
    while done < n_sample:
        cb = min(batch_s, n_sample - done)
        seed_everything(base_seed + ci * 1009, deterministic=True)
        torch.cuda.manual_seed_all(base_seed + ci * 1009)
        wrap = t1e.ArticulatedSE3DenoiseWrapper(
            diff, ef, chain_groups, stem_groups, n_step=n_step, mode="full", enable_articulated=enable_articulated
        )
        xb = ptx_gen.sample_diffusion(
            denoise_net=wrap, input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=None,
            pair_z=pc, p_lm=p_lm, c_l=c_l, noise_schedule=noise_sched, N_sample=cb,
            gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
            diffusion_chunk_size=None, inplace_safe=False, attn_chunk_size=attn_chunk_size,
            enable_efficient_fusion=False, guidance_configs=None,
        )
        outs.append(xb.detach().cpu().float())
        g_shifts.append(wrap.total_global_shift_A)
        k_shifts.append(wrap.total_stem_shift_A)
        del xb
        torch.cuda.empty_cache()
        done += cb
        ci += 1
    return torch.cat(outs, dim=0), float(np.mean(g_shifts)), float(np.mean(k_shifts))


@torch.no_grad()
def run_chunked_art_sdedit(
    *,
    diff: Any,
    ef: t1e.UnifiedRNPEnergy,
    chain_groups: List[np.ndarray],
    stem_groups: List[np.ndarray],
    x_init_np: np.ndarray,
    noise_sched: torch.Tensor,
    start_step: int,
    n_sample: int,
    batch_s: int,
    attn_chunk_size: Optional[int],
    f: Dict[str, Any],
    s_inputs: torch.Tensor,
    ss: torch.Tensor,
    pc: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    base_seed: int,
    enable_articulated: bool = True,
    n_step: int = 200,
) -> Tuple[torch.Tensor, float, float]:
    from protenix.model.utils import centre_random_augmentation
    from protenix.utils.seed import seed_everything

    device, dtype = s_inputs.device, s_inputs.dtype
    sub_sched = noise_sched[start_step:]
    sub_steps = int(n_step - start_step)
    outs, g_shifts, k_shifts = [], [], []
    done, ci = 0, 0
    while done < n_sample:
        cb = min(batch_s, n_sample - done)
        seed_everything(base_seed + ci * 1009, deterministic=True)
        torch.cuda.manual_seed_all(base_seed + ci * 1009)
        wrap = t1e.ArticulatedSE3DenoiseWrapper(
            diff, ef, chain_groups, stem_groups, n_step=sub_steps, mode="sdedit", enable_articulated=enable_articulated
        )
        x0_ref = torch.from_numpy(x_init_np).to(device=device, dtype=dtype).unsqueeze(0).expand(cb, -1, -1).clone()
        x_l = x0_ref + noise_sched[start_step] * torch.randn_like(x0_ref)
        for c_tau_last, c_tau in zip(sub_sched[:-1], sub_sched[1:]):
            x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
            gamma = 0.8 if float(c_tau.item()) > 1.0 else 0.0
            t_hat = c_tau_last * (gamma + 1.0)
            delta_noise = torch.sqrt(torch.clamp(t_hat * t_hat - c_tau_last * c_tau_last, min=0.0))
            x_noisy = x_l + 1.003 * delta_noise * torch.randn_like(x_l)
            t_hat_vec = t_hat.reshape((1,)).expand(cb).to(dtype)
            x_denoised = wrap(
                x_noisy=x_noisy, t_hat_noise_level=t_hat_vec, input_feature_dict=f,
                s_inputs=s_inputs, s_trunk=ss, z_trunk=None, pair_z=pc, p_lm=p_lm, c_l=c_l,
                chunk_size=attn_chunk_size, inplace_safe=False, enable_efficient_fusion=False,
            )
            delta = (x_noisy - x_denoised) / t_hat_vec[..., None, None]
            x_l = x_noisy + 1.5 * (c_tau - t_hat)[..., None, None] * delta
        outs.append(x_l.detach().cpu().float())
        g_shifts.append(wrap.total_global_shift_A)
        k_shifts.append(wrap.total_stem_shift_A)
        del x_l, x0_ref
        torch.cuda.empty_cache()
        done += cb
        ci += 1
    return torch.cat(outs, dim=0), float(np.mean(g_shifts)), float(np.mean(k_shifts))


def get_wave_jobs(wave: str) -> List[Dict[str, Any]]:
    if wave == "core":
        return [
            {
                "cohort": "C5", "tid": "T09",  # 9XZQ (364 tok)
                "mask_mode": "all_inter", "use_rfm": True, "c2_sym": False, "batch_s": 4, "run_conf": True,
                "arms": [
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3a_Blind_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_basins": 3, "k_per": 3, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3b_Blind_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_basins": 3, "k_per": 3, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2b_RnaPatch_SHAPE_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": False, "patch": "rna_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1_2XL_NS_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 2, "use_saxs": True, "patch": "none"},
                ],
            },
            {
                "cohort": "C6", "tid": "T04",  # 9VVA (224 tok)
                "mask_mode": "all_inter", "use_rfm": False, "c2_sym": False, "batch_s": 4, "run_conf": True,
                "arms": [
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3a_Blind_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_basins": 3, "k_per": 3, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3b_Blind_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_basins": 3, "k_per": 3, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2b_RnaPatch_SHAPE_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": False, "patch": "rna_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 8, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                ],
            },
            {
                "cohort": "C6", "tid": "T12",  # 9V7X (2P/2R C2-ring, 412 tok)
                "mask_mode": "all_inter", "use_rfm": False, "c2_sym": True, "batch_s": 3, "run_conf": True,
                "arms": [
                    {"dir": "D3", "kind": "full_art", "tag": "E3_Blind_C2_a15", "alpha": 0.15, "n_sample": 6, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_C2", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_C2", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                ],
            },
            {
                "cohort": "C5", "tid": "T10",  # 9XZS (2P/1R, 657 tok)
                "mask_mode": "all_inter", "use_rfm": True, "c2_sym": False, "batch_s": 3, "run_conf": True,
                "arms": [
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1a_3XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 6, "n_xl": 3, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1b_Exp11_3XL_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_sample": 6, "sigma": 5.0, "n_xl": 3, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp11_out/cifs/C5_T10_9XZS_3XL_flex_RFM_NS_ifrel.cif")},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1c_Exp11_3XL_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_sample": 6, "sigma": 5.0, "n_xl": 3, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp11_out/cifs/C5_T10_9XZS_3XL_flex_RFM_NS_ifrel.cif")},
                ],
            },
            {
                "cohort": "C6", "tid": "T08",  # 9M7U (3P/1R, 1230 tok, pr_only keeps 3P trimer!)
                "mask_mode": "pr_only", "use_rfm": True, "c2_sym": False, "batch_s": 2, "run_conf": True,
                "arms": [
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3a_Blind_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_basins": 3, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3b_Blind_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_basins": 3, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2b_RnaPatch_SHAPE_ArtSE3K", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": False, "patch": "rna_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 6, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1a_2XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 6, "n_xl": 2, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1b_3XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 6, "n_xl": 3, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1c_T2pi_2XL_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_sample": 6, "sigma": 5.5, "n_xl": 2, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "track2_blind_fine_physics/out/ifrel_cifs/C6_T08_9M7U_t2pi_ifrel.cif")},
                ],
            },
        ]
    elif wave == "giants":
        return [
            {
                "cohort": "C6", "tid": "T06",  # 9KBY (1790 tok, cached trunk!)
                "mask_mode": "pr_only", "use_rfm": True, "c2_sym": False, "batch_s": 1, "run_conf": False,
                "arms": [
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3a_Blind_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_basins": 2, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3b_Blind_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_basins": 2, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 4, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 4, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1a_2XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 4, "n_xl": 2, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1b_Exp10_2XL_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_sample": 4, "sigma": 4.5, "n_xl": 2, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T06_9KBY_f2_2xl_ifrel.cif")},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1c_Exp10_3XL_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_sample": 4, "sigma": 3.0, "n_xl": 3, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T06_9KBY_f3_3xl_ifrel.cif")},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1d_Exp10_2XL_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_sample": 4, "sigma": 4.5, "n_xl": 2, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T06_9KBY_f2_2xl_ifrel.cif")},
                ],
            },
            {
                "cohort": "C6", "tid": "T07",  # 21CB (1970 tok, cached trunk!)
                "mask_mode": "pr_only", "use_rfm": True, "c2_sym": False, "batch_s": 1, "run_conf": False,
                "arms": [
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3a_Blind_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_basins": 2, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D3", "kind": "blind_hybrid_art", "tag": "E3b_Blind_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_basins": 2, "k_per": 2, "sigma": 5.5, "n_xl": 0, "use_saxs": False, "patch": "none"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2a_ProtPatch_NMR_ArtSE3K", "alpha": 0.0, "n_sample": 4, "n_xl": 0, "use_saxs": False, "patch": "prot_patch"},
                    {"dir": "D2", "kind": "full_art", "tag": "E2c_DualPatch_Unpaired_NS_ArtSE3K", "alpha": 0.0, "n_sample": 4, "n_xl": 0, "use_saxs": True, "patch": "dual_patch"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1a_2XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 4, "n_xl": 2, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "full_art", "tag": "E1b_3XL_NS_ArtSE3K_Full", "alpha": 0.0, "n_sample": 4, "n_xl": 3, "use_saxs": True, "patch": "none"},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1c_Exp10_3XL_ArtSE3K_SDEdit_a00", "alpha": 0.0, "n_sample": 4, "sigma": 5.0, "n_xl": 3, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T07_21CB_f3_3xl_ifrel.cif")},
                    {"dir": "D1", "kind": "sdedit_art", "tag": "E1d_Exp10_3XL_ArtSE3K_SDEdit_a15", "alpha": 0.15, "n_sample": 4, "sigma": 5.0, "n_xl": 3, "use_saxs": True, "patch": "none",
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T07_21CB_f3_3xl_ifrel.cif")},
                ],
            },
        ]
    raise ValueError(f"Unknown wave={wave}")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=["core", "giants"])
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    st._lock_fp32_deterministic()
    if str(st.PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(st.PROTENIX_ROOT))
    from protenix.model import generator as ptx_gen
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.torch_utils import to_device

    device = torch.device("cuda:0")
    out_dir = SCRIPT_DIR / "out" / f"h800_track1e_{args.wave}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_dir = SCRIPT_DIR / "out" / "h800_pilot" / "trunk_cache"

    n_step = 200
    t_m0 = time.perf_counter()
    v2, cfg = st.load_raw_protenix_v2(device, n_sample=1)
    print(f"[T1E-{args.wave}] Loaded Raw protenix-v2.pt (FP32, use_rna_msa=False) in {time.perf_counter()-t_m0:.1f}s", flush=True)

    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    noise_sched = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)
    diff = v2.diffusion_module
    w = st.SteeringWeights()
    all_records: List[Dict[str, Any]] = []

    for job in get_wave_jobs(args.wave):
        coh, tid = job["cohort"], job["tid"]
        mask_mode = job["mask_mode"]
        batch_s = int(job["batch_s"])
        run_conf = bool(job["run_conf"])

        spec = st.load_cohort_target_spec(coh, tid)
        pdb = spec["pdb"]
        tc_path = trunk_dir / f"{coh}_{tid}_{pdb}_m0_trunk.pt"
        assert tc_path.is_file(), f"Missing cached trunk: {tc_path}"
        print(f"\n==================== TRACK 1E ({args.wave}): {coh} {tid} ({pdb}, mask={mask_mode}) ====================", flush=True)

        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        nat_parsed = st.parse_clean_mmcif(spec["nat_cif"])
        p_rings, r_rings = t1c.build_pi_plane_index(atom_meta)
        p_patch, r_patch = t1e.extract_unpaired_interface_patches(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"])
        stem_groups = t1e.build_rfm_stem_atom_groups(atom_meta, spec["rfm_npz"] if job["use_rfm"] else None, target_k=4)

        chains_uniq = list(dict.fromkeys(atom_meta["chain"].tolist()))
        rna_chains = [c for c in chains_uniq if bool(atom_meta["is_rna"][atom_meta["chain"] == c].any())]
        prot_chains = [c for c in chains_uniq if bool(atom_meta["is_prot"][atom_meta["chain"] == c].any())]
        steerable = rna_chains if mask_mode == "pr_only" else (rna_chains + prot_chains[1:])
        chain_groups = [np.where(atom_meta["chain"] == c)[0].astype(np.int64) for c in steerable]
        print(f"  [META] patches=({len(p_patch)}P,{len(r_patch)}R unpaired) stems={len(stem_groups)} sizes={[len(s) for s in stem_groups]}", flush=True)

        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        n_tok = int(len(f["token_index"]))
        chunk_size = 32 if n_tok > 1400 else (128 if n_tok > 700 else None)
        attn_chunk_size = 64 if n_tok > 1400 else (128 if n_tok > 700 else None)

        # Load cached trunk directly to CPU first on giant targets so we only move ONE damped zz_eff to GPU at a time!
        tc_cpu = torch.load(tc_path, weights_only=True, map_location="cpu")
        s_inputs = tc_cpu["s_inputs"].to(device)
        ss = tc_cpu["ss"].to(device)
        zz_full_cpu = tc_cpu["zz"]
        del tc_cpu

        if run_conf:
            zz_full_gpu = zz_full_cpu.to(device)
            logits = v2.distogram_head(zz_full_gpu)
            contact_probs = sample_confidence.compute_contact_prob(
                distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
            )
            del logits
        else:
            zz_full_gpu = None
            contact_probs = None

        nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
        nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
        obs_saxs = st.synthesize_realistic_noisy_saxs(
            nat_p_ca, nat_r_b, seed_key=f"{coh}_{tid}", noise_std=0.03, scale_a=1.12, offset_b=0.003
        )

        # Group arms by alpha so we prepare (pc, p_lm, c_l) ONCE per alpha and free before next alpha!
        cur_alpha: Optional[float] = None
        pc_cur = p_lm_cur = c_l_cur = None
        target_records: List[Dict[str, Any]] = []

        # Sort arms cleanly by alpha to minimize prepare_cache swaps
        arms_sorted = sorted(job["arms"], key=lambda a: float(a["alpha"]))
        for arm in arms_sorted:
            alpha = float(arm["alpha"])
            if cur_alpha != alpha:
                del pc_cur, p_lm_cur, c_l_cur
                torch.cuda.empty_cache()
                zz_src = zz_full_gpu if zz_full_gpu is not None else zz_full_cpu.to(device)
                zz_eff = t1e.build_soft_damped_zz(zz_src, f, mask_mode, alpha)
                if zz_full_gpu is None:
                    del zz_src
                pc_cur = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_eff, False)
                del zz_eff
                p_lm_cur, c_l_cur = diff.atom_attention_encoder.prepare_cache(
                    **{a: f[a] for a in req}, r_l=True, z=pc_cur, inplace_safe=False
                )
                cur_alpha = alpha

            tag = str(arm["tag"])
            kind = str(arm["kind"])
            n_xl = int(arm["n_xl"])
            use_saxs = bool(arm["use_saxs"])
            patch_mode = str(arm["patch"])

            xl_pairs = (
                st.extract_loose_xl_pairs(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=n_xl)
                if n_xl > 0 else []
            )
            ctx = st.build_steering_context(
                atom_meta,
                rfm_npz_path=(spec["rfm_npz"] if job["use_rfm"] else None),
                xl_pairs=xl_pairs, xl_bound_A=12.0,
                obs_saxs_I_noisy=(obs_saxs if use_saxs else None),
                enable_c2_sym=bool(job["c2_sym"]),
            )
            terms = ["elec", "pi", "hb", "clash", "o3p_guard"]
            if ctx.rfm_c1p_pairs.shape[0] > 0:
                terms.append("rfm_bp")
            if ctx.xl_pairs.shape[0] > 0:
                terms.append("loose_xl")
            if use_saxs and ctx.obs_saxs_I_noisy is not None:
                terms.append("noisy_saxs")
            if bool(ctx.meta["c2_sym_active"]):
                terms.append("c2_sym")
            if patch_mode != "none":
                terms.append(patch_mode)

            ef = t1e.UnifiedRNPEnergy(
                ctx, w, active_terms=tuple(terms),
                prot_patch_idx=p_patch, rna_patch_idx=r_patch,
            )

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            if kind == "full_art":
                x_cpu, g_sh, k_sh = run_chunked_art_full(
                    ptx_gen=ptx_gen, diff=diff, ef=ef, chain_groups=chain_groups, stem_groups=stem_groups,
                    f=f, s_inputs=s_inputs, ss=ss, pc=pc_cur, p_lm=p_lm_cur, c_l=c_l_cur,
                    noise_sched=noise_sched, n_sample=int(arm["n_sample"]), batch_s=batch_s,
                    attn_chunk_size=attn_chunk_size, base_seed=args.seed, enable_articulated=True, n_step=n_step,
                )
            elif kind == "sdedit_art":
                x_init = t1b.load_aligned_init_coords(Path(arm["init_cif"]), atom_meta)
                st_step = t1b.find_step_for_sigma(noise_sched, float(arm["sigma"]))
                x_cpu, g_sh, k_sh = run_chunked_art_sdedit(
                    diff=diff, ef=ef, chain_groups=chain_groups, stem_groups=stem_groups,
                    x_init_np=x_init, noise_sched=noise_sched, start_step=st_step,
                    n_sample=int(arm["n_sample"]), batch_s=batch_s, attn_chunk_size=attn_chunk_size,
                    f=f, s_inputs=s_inputs, ss=ss, pc=pc_cur, p_lm=p_lm_cur, c_l=c_l_cur,
                    base_seed=args.seed, enable_articulated=True, n_step=n_step,
                )
            elif kind == "blind_hybrid_art":
                basins = t1d.get_track2b_top5_blind_cifs(pdb)[: int(arm["n_basins"])]
                st_step = t1b.find_step_for_sigma(noise_sched, float(arm["sigma"]))
                chunks, gs_l, ks_l = [], [], []
                for bi, (_, cif_p) in enumerate(basins):
                    x_init = t1b.load_aligned_init_coords(cif_p, atom_meta)
                    xb, gs1, ks1 = run_chunked_art_sdedit(
                        diff=diff, ef=ef, chain_groups=chain_groups, stem_groups=stem_groups,
                        x_init_np=x_init, noise_sched=noise_sched, start_step=st_step,
                        n_sample=int(arm["k_per"]), batch_s=min(batch_s, int(arm["k_per"])),
                        attn_chunk_size=attn_chunk_size, f=f, s_inputs=s_inputs, ss=ss,
                        pc=pc_cur, p_lm=p_lm_cur, c_l=c_l_cur, base_seed=args.seed + bi * 777,
                        enable_articulated=True, n_step=n_step,
                    )
                    chunks.append(xb); gs_l.append(gs1); ks_l.append(ks1)
                x_cpu = torch.cat(chunks, dim=0)
                g_sh, k_sh = float(np.mean(gs_l)), float(np.mean(ks_l))
            else:
                raise ValueError(f"Unknown kind={kind}")
            torch.cuda.synchronize()
            diff_s = round(time.perf_counter() - t0, 2)

            # Enforce exact O3'-P covalent bond projection on ALL exported structures (<0.05A local projection -> o3p=0!)
            o3p_t = torch.as_tensor(ef.ctx.o3p_pairs, dtype=torch.long)
            if o3p_t.numel() > 0:
                x_cpu = st.project_o3p_bonds(x_cpu, o3p_t, d_lo=1.52, d_hi=1.69, n_iters=5)

            n_s = int(x_cpu.shape[0])
            x_np = x_cpu.numpy()
            arm_e, pi_s, hb_s, rk_s, o3p_l, c15_l = [], [], [], [], [], []
            prefix = f"{coh}_{tid}_{pdb}_{tag}_s{args.seed}"
            cifs: List[str] = []
            for s_i in range(n_s):
                x1 = x_cpu[s_i : s_i + 1].to(device)
                e1, _ = ef.evaluate_terms(x1)
                g1 = ef.audit_geometry(x1)
                arm_e.append(float(e1[0].item()))
                o3p_l.append(int(g1["o3p_breaks_total"]))
                c15_l.append(int(g1["c15_clashes_total"]))
                pi_s.append(t1c.compute_t2_pi_stack_score(x_np[s_i], p_rings, r_rings, c15_clashes=c15_l[-1]))
                hb_s.append(t1d.compute_open_jaw_hb_score(x_np[s_i], atom_meta, c15_clashes=c15_l[-1]))
                if run_conf and zz_full_gpu is not None and contact_probs is not None:
                    with st._chunked_fp32_transition_ctx():
                        plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                            input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=zz_full_gpu,
                            pair_mask=None, x_pred_coords=x1, triangle_multiplicative="torch",
                            triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
                        )
                    sc_list, _ = sample_confidence.compute_full_data_and_summary(
                        configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
                        contact_probs=contact_probs, token_asym_id=f["asym_id"], token_has_frame=f["has_frame"],
                        atom_coordinate=x1, atom_to_token_idx=f["atom_to_token_idx"],
                        atom_is_polymer=1 - f["is_ligand"], N_recycle=10, interested_atom_mask=None,
                        return_full_data=False, mol_id=None, elements_one_hot=None,
                    )
                    rs = float(sc_list[0].get("ranking_score", -1e9))
                    rk_s.append(rs if math.isfinite(rs) else -1e9)
                    del plddt_l, pae_l, pde_l
                else:
                    rk_s.append(-arm_e[-1])
                del x1
                cp = out_dir / f"{prefix}_sample{s_i}.cif"
                st.write_minimal_mmcif(cp, atom_meta, x_np[s_i], f"{pdb}_{tag}_s{s_i}")
                cifs.append(str(cp))
            torch.cuda.empty_cache()

            rec = {
                "cohort": coh, "tid": tid, "pdb": pdb, "dir": arm["dir"], "tag": tag, "kind": kind,
                "alpha": alpha, "patch": patch_mode, "n_xl": int(ctx.xl_pairs.shape[0]), "n_sample": n_s,
                "n_stems": len(stem_groups),
                "top1_by_phys_idx": int(np.argmin(arm_e)),
                "top1_by_pi_idx": int(np.argmax(pi_s)),
                "top1_by_hb_idx": int(np.argmax(hb_s)),
                "top1_by_rank_idx": int(np.argmax(rk_s)),
                "o3p_per_sample": o3p_l, "c15_per_sample": c15_l,
                "global_shift_A": round(g_sh, 2), "stem_shift_A": round(k_sh, 2),
                "diff_s": diff_s,
                "peak_vram_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1),
                "cifs": cifs,
            }
            target_records.append(rec)
            all_records.append(rec)
            p_i, pi_i, hb_i = rec["top1_by_phys_idx"], rec["top1_by_pi_idx"], rec["top1_by_hb_idx"]
            print(
                f"  [{arm['dir']} {tag:34s}] a={alpha:.2f} N={n_s:2d} | phys=s{p_i}(o3p={o3p_l[p_i]},c15={c15_l[p_i]}) "
                f"pi=s{pi_i}(c15={c15_l[pi_i]}) hb=s{hb_i}(c15={c15_l[hb_i]}) | sh=({g_sh:4.1f},{k_sh:4.1f})A diff={diff_s:5.1f}s vram={rec['peak_vram_mb']:.0f}MB",
                flush=True,
            )

        (out_dir / f"{coh}_{tid}_{pdb}_manifest.json").write_text(json.dumps({"records": target_records}, indent=2) + "\n")
        (out_dir / f"track1e_{args.wave}_manifest.json").write_text(
            json.dumps({"wave": args.wave, "wall_s": round(time.perf_counter() - t_all0, 2), "records": all_records}, indent=2) + "\n"
        )
        del pc_cur, p_lm_cur, c_l_cur, s_inputs, ss, zz_full_gpu, zz_full_cpu, contact_probs, f
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[T1E-{args.wave} DONE] {len(all_records)} arms finished in {time.perf_counter()-t_all0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
