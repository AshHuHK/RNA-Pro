#!/usr/bin/env python3
"""Track 1C Full Campaign: Scaling `zz_inter=0` Collective-SE(3) Diffusion Co-Folding & `MaskZ/MaskPR SDEdit`
across ALL remaining failed post-cutoff RNP targets (Zero RNA MSA, Zero Retraining, Strictly <45 GiB VRAM).

Waves:
  --wave wave12:
      - C5 T09 9XZQ (N=20, cached trunk, Blind & 2-XL) + Track 2 T2_pi_stack blind selector
      - C6 T04 9VVA (N=20, cached trunk, Blind, 1-XL & 2-XL) + Track 2 T2_pi_stack blind selector
      - C5 T10 9XZS (2P/1R, 657 tok, all_inter mask, N=10: Blind, 2-XL, SDEdit s4A & s2A)
      - C6 T08 9M7U (3P/1R, 1230 tok, pr_only mask, N=6: Blind, 1-XL, 2-XL, Blind-T2pi SDEdit s4A/s2A, 1-XL SDEdit s2A)
  --wave wave3:
      - C6 T06 9KBY (1P/1R, 1790 tok, pr_only mask, N=4, batch_s=1: Blind, 2-XL, 3-XL, SDEdit 2-XL s3A & 3-XL s2A)
      - C6 T07 21CB (1P/1R, 1970 tok, pr_only mask, N=4, batch_s=1: Blind, 2-XL, 3-XL, SDEdit 3-XL s3A & 3-XL s2A)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.utils.checkpoint  # noqa: F401

SCRIPT_DIR = Path(__file__).resolve().parent
SCI_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import steer_protenix_rnp as st
import run_track1b_basin_escape as t1b

# Aromatic & Arg guanidinium planes for Track 2 T2_pi_stack blind selector (zero native leakage!)
PROT_RING_ATOMS: Dict[str, Tuple[str, ...]] = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "ARG": ("NE", "CZ", "NH1", "NH2"),
}
RNA_RING_ATOMS: Dict[str, Tuple[str, ...]] = {
    "A": ("N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"),
    "G": ("N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6"),
    "C": ("N1", "C2", "N3", "C4", "C5", "C6"),
    "U": ("N1", "C2", "N3", "C4", "C5", "C6"),
}


def build_pi_plane_index(atom_meta: Dict[str, np.ndarray]) -> Tuple[List[Tuple[np.ndarray, bool]], List[np.ndarray]]:
    """Pre-index protein aromatic/Arg rings and RNA nucleobase rings from blind atom_meta."""
    prot_groups: Dict[Tuple[str, int, str], List[int]] = {}
    rna_groups: Dict[Tuple[str, int, str], List[int]] = {}
    for i in range(len(atom_meta["chain"])):
        ch = str(atom_meta["chain"][i])
        rid = int(atom_meta["res_id"][i])
        rn = str(atom_meta["res_name"][i]).upper()
        an = str(atom_meta["atom_name"][i]).upper()
        if bool(atom_meta["is_prot"][i]) and rn in PROT_RING_ATOMS and an in PROT_RING_ATOMS[rn]:
            prot_groups.setdefault((ch, rid, rn), []).append(i)
        elif bool(atom_meta["is_rna"][i]):
            b = rn[-1] if rn else ""
            if b in RNA_RING_ATOMS and an in RNA_RING_ATOMS[b]:
                rna_groups.setdefault((ch, rid, b), []).append(i)

    p_rings = [(np.asarray(idxs, dtype=np.int64), (k[2] == "ARG")) for k, idxs in prot_groups.items() if len(idxs) >= 3]
    r_rings = [np.asarray(idxs, dtype=np.int64) for idxs in rna_groups.values() if len(idxs) >= 3]
    return p_rings, r_rings


def _ring_centers_normals(xyz: np.ndarray, rings: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if not rings:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    ctrs = np.zeros((len(rings), 3), dtype=np.float64)
    nrms = np.zeros((len(rings), 3), dtype=np.float64)
    for k, idxs in enumerate(rings):
        pts = xyz[idxs].astype(np.float64)
        c = pts.mean(axis=0)
        ctrs[k] = c
        rel = pts - c
        # Exact ring normal via smallest singular vector
        _, _, vt = np.linalg.svd(rel, full_matrices=False)
        n = vt[-1]
        nrms[k] = n / max(float(np.linalg.norm(n)), 1e-8)
    return ctrs, nrms


def compute_t2_pi_stack_score(
    xyz: np.ndarray,
    p_rings: Sequence[Tuple[np.ndarray, bool]],
    r_rings: Sequence[np.ndarray],
    *,
    c15_clashes: int = 0,
) -> float:
    """First-principles Track 2 planar aromatic pi-stacking + Arg cation-pi score (higher = better)."""
    if not p_rings or not r_rings:
        return 0.0
    p_idxs = [x[0] for x in p_rings]
    is_arg = np.asarray([x[1] for x in p_rings], dtype=bool)
    pc, pn = _ring_centers_normals(xyz, p_idxs)
    rc, rn = _ring_centers_normals(xyz, r_rings)

    diff = pc[:, None, :] - rc[None, :, :]  # [Np, Nr, 3]
    dist = np.sqrt((diff * diff).sum(axis=-1) + 1e-12)  # [Np, Nr]
    mask = (dist >= 2.8) & (dist <= 6.2)
    if not mask.any():
        return -0.25 * float(c15_clashes)

    pi, ri = np.where(mask)
    d = dist[pi, ri]
    u = diff[pi, ri] / d[:, None]
    # Coplanarity |n_p . n_r| and stacking projection |u . n_r|
    cos_plane = np.abs((pn[pi] * rn[ri]).sum(axis=-1))
    cos_elev = np.abs((u * rn[ri]).sum(axis=-1))
    w_dist = np.exp(-((d - 3.9) / 1.15) ** 2)
    w_type = np.where(is_arg[pi], 1.35, 1.0)
    score = float(np.sum(w_type * w_dist * (0.55 * cos_plane + 0.45 * cos_elev)))
    # Mild penalty on severe steric overlaps so broken structures never win blind selection
    return score - 0.15 * float(c15_clashes)


def build_blind_pair_mask(f: Dict[str, Any], mask_mode: str, dtype: torch.dtype) -> torch.Tensor:
    """Build inter-chain z_trunk mask cleanly (all_inter vs pr_only)."""
    asym = f["asym_id"]
    if mask_mode == "all_inter":
        keep = (asym[:, None] == asym[None, :])
    elif mask_mode == "pr_only":
        # Keep all intra-chain AND protein-protein / rna-rna blocks; zero ONLY protein-RNA cross-blocks!
        tok_is_rna = f["is_rna"]
        # Map atom-level is_rna to token-level via atom_to_token_idx
        n_tok = int(len(asym))
        a2t = f["atom_to_token_idx"].long()
        t_rna = torch.zeros(n_tok, device=asym.device, dtype=torch.bool)
        t_rna.scatter_(0, a2t, tok_is_rna.bool())
        keep = (t_rna[:, None] == t_rna[None, :])
    else:
        raise ValueError(f"Unknown mask_mode={mask_mode}")
    return keep.to(dtype=dtype).unsqueeze(-1)


@torch.no_grad()
def run_chunked_se3_sampling(
    *,
    ptx_gen: Any,
    diff: Any,
    ef_cur: st.RNPDiffusionPhysicsEnergy,
    chain_groups: List[np.ndarray],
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
    n_step: int = 200,
) -> Tuple[torch.Tensor, float]:
    """Run N_sample trajectories in VRAM-safe chunks of size `batch_s`, returning [N_sample, A, 3] on CPU."""
    from protenix.utils.seed import seed_everything

    outs: List[torch.Tensor] = []
    shifts: List[float] = []
    done = 0
    chunk_i = 0
    while done < n_sample:
        cur_b = min(batch_s, n_sample - done)
        seed_everything(base_seed + chunk_i * 1009, deterministic=True)
        torch.cuda.manual_seed_all(base_seed + chunk_i * 1009)
        wrap = t1b.CollectiveSE3DenoiseWrapper(diff, ef_cur, chain_groups, n_step=n_step)
        x_b = ptx_gen.sample_diffusion(
            denoise_net=wrap,
            input_feature_dict=f,
            s_inputs=s_inputs,
            s_trunk=ss,
            z_trunk=None,
            pair_z=pc,
            p_lm=p_lm,
            c_l=c_l,
            noise_schedule=noise_sched,
            N_sample=cur_b,
            gamma0=0.8,
            gamma_min=1.0,
            noise_scale_lambda=1.003,
            step_scale_eta=1.5,
            diffusion_chunk_size=None,
            inplace_safe=False,
            attn_chunk_size=attn_chunk_size,
            enable_efficient_fusion=False,
            guidance_configs=None,
        )
        outs.append(x_b.detach().cpu().float())
        shifts.append(wrap.total_se3_shift_A)
        del x_b
        torch.cuda.empty_cache()
        done += cur_b
        chunk_i += 1
    return torch.cat(outs, dim=0), float(np.mean(shifts))


@torch.no_grad()
def run_chunked_sdedit(
    *,
    diff: Any,
    ef_sd: st.RNPDiffusionPhysicsEnergy,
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
    n_step: int = 200,
) -> torch.Tensor:
    """Run partial-noise SDEdit co-folding in VRAM-safe chunks, returning [N_sample, A, 3] on CPU."""
    from protenix.model.utils import centre_random_augmentation
    from protenix.utils.seed import seed_everything

    device = s_inputs.device
    dtype = s_inputs.dtype
    outs: List[torch.Tensor] = []
    done = 0
    chunk_i = 0
    sub_sched = noise_sched[start_step:]
    while done < n_sample:
        cur_b = min(batch_s, n_sample - done)
        seed_everything(base_seed + chunk_i * 1009, deterministic=True)
        torch.cuda.manual_seed_all(base_seed + chunk_i * 1009)
        dn = st.PhysicsSteeredDenoiseWrapper(
            diff,
            ef_sd,
            arm="S0_blind_phys",
            n_step=(n_step - start_step),
            t_start_frac=0.05,
            t_end_frac=0.85,
            step_lr=0.25,
            max_step_A=0.35,
            n_inner_steps=1,
        )
        x0_ref = torch.from_numpy(x_init_np).to(device=device, dtype=dtype).unsqueeze(0).expand(cur_b, -1, -1).clone()
        x_l = x0_ref + noise_sched[start_step] * torch.randn_like(x0_ref)
        for c_tau_last, c_tau in zip(sub_sched[:-1], sub_sched[1:]):
            x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
            gamma = 0.8 if float(c_tau.item()) > 1.0 else 0.0
            t_hat = c_tau_last * (gamma + 1.0)
            delta_noise = torch.sqrt(torch.clamp(t_hat * t_hat - c_tau_last * c_tau_last, min=0.0))
            x_noisy = x_l + 1.003 * delta_noise * torch.randn_like(x_l)
            t_hat_vec = t_hat.reshape((1,)).expand(cur_b).to(dtype)
            x_denoised = dn(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat_vec,
                input_feature_dict=f,
                s_inputs=s_inputs,
                s_trunk=ss,
                z_trunk=None,
                pair_z=pc,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=attn_chunk_size,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )
            delta = (x_noisy - x_denoised) / t_hat_vec[..., None, None]
            x_l = x_noisy + 1.5 * (c_tau - t_hat)[..., None, None] * delta
        outs.append(x_l.detach().cpu().float())
        del x_l, x0_ref
        torch.cuda.empty_cache()
        done += cur_b
        chunk_i += 1
    return torch.cat(outs, dim=0)


def get_wave_jobs(wave: str) -> List[Dict[str, Any]]:
    if wave == "wave12":
        return [
            {
                "cohort": "C5", "tid": "T09",  # 9XZQ (364 tok, cached trunk!)
                "mask_mode": "all_inter", "use_rfm": True, "n_sample": 20, "batch_s": 5, "run_conf": True,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskZ_N20", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_2XL_MaskZ_N20", "n_xl": 2, "use_saxs": True},
                ],
            },
            {
                "cohort": "C6", "tid": "T04",  # 9VVA (224 tok, cached trunk!)
                "mask_mode": "all_inter", "use_rfm": False, "n_sample": 20, "batch_s": 5, "run_conf": True,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskZ_N20", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_1XL_MaskZ_N20", "n_xl": 1, "use_saxs": True},
                    {"kind": "se3", "tag": "C1c_SE3_2XL_MaskZ_N20", "n_xl": 2, "use_saxs": True},
                ],
            },
            {
                "cohort": "C5", "tid": "T10",  # 9XZS (2P/1R, 657 tok, 0 direct PP contacts!)
                "mask_mode": "all_inter", "use_rfm": True, "n_sample": 10, "batch_s": 5, "run_conf": True,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskZ_N10", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_2XL_MaskZ_N10", "n_xl": 2, "use_saxs": True},
                    {"kind": "sdedit", "tag": "C2_SDEdit_2xl_exp8_MaskZ_s4A", "n_xl": 2, "use_saxs": True, "sigma": 4.0,
                     "init_cif": str(SCI_DIR / "exp8_out/cifs/C5_T10_9XZS_2XL_per_copy_NS_ifrel.cif")},
                    {"kind": "sdedit", "tag": "C3_SDEdit_2xl_exp8_MaskZ_s2A", "n_xl": 2, "use_saxs": True, "sigma": 2.0,
                     "init_cif": str(SCI_DIR / "exp8_out/cifs/C5_T10_9XZS_2XL_per_copy_NS_ifrel.cif")},
                ],
            },
            {
                "cohort": "C6", "tid": "T08",  # 9M7U (3P/1R, 1230 tok, pr_only keeps 3P trimer intact!)
                "mask_mode": "pr_only", "use_rfm": True, "n_sample": 6, "batch_s": 2, "run_conf": True,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskPR_N6", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_1XL_MaskPR_N6", "n_xl": 1, "use_saxs": True},
                    {"kind": "se3", "tag": "C1c_SE3_2XL_MaskPR_N6", "n_xl": 2, "use_saxs": True},
                    {"kind": "sdedit", "tag": "C2_SDEdit_blind_t2pi_MaskPR_s4A", "n_xl": 0, "use_saxs": False, "sigma": 4.0,
                     "init_cif": str(SCI_DIR / "track2_blind_fine_physics/out/ifrel_cifs/C6_T08_9M7U_t2pi_ifrel.cif")},
                    {"kind": "sdedit", "tag": "C3_SDEdit_blind_t2pi_MaskPR_s2A", "n_xl": 0, "use_saxs": False, "sigma": 2.0,
                     "init_cif": str(SCI_DIR / "track2_blind_fine_physics/out/ifrel_cifs/C6_T08_9M7U_t2pi_ifrel.cif")},
                    {"kind": "sdedit", "tag": "C4_SDEdit_1xl_exp7_MaskPR_s2A", "n_xl": 1, "use_saxs": True, "sigma": 2.0,
                     "init_cif": str(SCI_DIR / "exp7_out/cifs/C6_T08_9M7U_a4_ifrel.cif")},
                ],
            },
        ]
    elif wave == "wave3":
        return [
            {
                "cohort": "C6", "tid": "T06",  # 9KBY (1P/1R, 1790 tok, RFM 32/32!)
                "mask_mode": "pr_only", "use_rfm": True, "n_sample": 4, "batch_s": 1, "run_conf": False,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskPR_N4", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_2XL_MaskPR_N4", "n_xl": 2, "use_saxs": True},
                    {"kind": "se3", "tag": "C1c_SE3_3XL_MaskPR_N4", "n_xl": 3, "use_saxs": True},
                    {"kind": "sdedit", "tag": "C2_SDEdit_2xl_exp10_MaskPR_s3A", "n_xl": 2, "use_saxs": True, "sigma": 3.0,
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T06_9KBY_f2_2xl_ifrel.cif")},
                    {"kind": "sdedit", "tag": "C3_SDEdit_3xl_exp10_MaskPR_s2A", "n_xl": 3, "use_saxs": True, "sigma": 2.0,
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T06_9KBY_f3_3xl_ifrel.cif")},
                ],
            },
            {
                "cohort": "C6", "tid": "T07",  # 21CB (1P/1R, 1970 tok, RFM 0.818!)
                "mask_mode": "pr_only", "use_rfm": True, "n_sample": 4, "batch_s": 1, "run_conf": False,
                "arms": [
                    {"kind": "se3", "tag": "C1a_SE3_Blind_MaskPR_N4", "n_xl": 0, "use_saxs": False},
                    {"kind": "se3", "tag": "C1b_SE3_2XL_MaskPR_N4", "n_xl": 2, "use_saxs": True},
                    {"kind": "se3", "tag": "C1c_SE3_3XL_MaskPR_N4", "n_xl": 3, "use_saxs": True},
                    {"kind": "sdedit", "tag": "C2_SDEdit_3xl_exp10_MaskPR_s3A", "n_xl": 3, "use_saxs": True, "sigma": 3.0,
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T07_21CB_f3_3xl_ifrel.cif")},
                    {"kind": "sdedit", "tag": "C3_SDEdit_3xl_exp10_MaskPR_s2A", "n_xl": 3, "use_saxs": True, "sigma": 2.0,
                     "init_cif": str(SCI_DIR / "exp10_out/cifs/C6_T07_21CB_f3_3xl_ifrel.cif")},
                ],
            },
        ]
    raise ValueError(f"Unknown wave: {wave}")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True, choices=["wave12", "wave3"])
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    st._lock_fp32_deterministic()
    if str(st.PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(st.PROTENIX_ROOT))
    from protenix.model import generator as ptx_gen
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    device = torch.device("cuda:0")
    out_dir = SCRIPT_DIR / "out" / f"h800_track1c_{args.wave}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_dir = SCRIPT_DIR / "out" / "h800_pilot" / "trunk_cache"
    trunk_dir.mkdir(parents=True, exist_ok=True)

    n_step = 200
    t_m0 = time.perf_counter()
    v2, cfg = st.load_raw_protenix_v2(device, n_sample=1)
    print(f"[T1C-{args.wave}] Loaded Raw protenix-v2.pt (FP32, use_rna_msa=False) in {time.perf_counter()-t_m0:.1f}s", flush=True)

    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    noise_sched = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)

    jobs = get_wave_jobs(args.wave)
    all_records: List[Dict[str, Any]] = []

    for job in jobs:
        coh, tid = job["cohort"], job["tid"]
        mask_mode = job["mask_mode"]
        n_sample = int(job["n_sample"])
        batch_s = int(job["batch_s"])
        run_conf = bool(job["run_conf"])

        spec = st.load_cohort_target_spec(coh, tid)
        pdb = spec["pdb"]
        print(f"\n==================== TRACK 1C ({args.wave}): {coh} {tid} ({pdb}, N={n_sample}, mask={mask_mode}) ====================", flush=True)

        t_tr0 = time.perf_counter()
        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        nat_parsed = st.parse_clean_mmcif(spec["nat_cif"])
        p_rings, r_rings = build_pi_plane_index(atom_meta)

        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        n_tok = int(len(f["token_index"]))
        chunk_size = 32 if n_tok > 1400 else (128 if n_tok > 700 else None)
        attn_chunk_size = 64 if n_tok > 1400 else (128 if n_tok > 700 else None)

        tc_path = trunk_dir / f"{coh}_{tid}_{pdb}_m0_trunk.pt"
        if tc_path.is_file():
            tc = torch.load(tc_path, weights_only=True, map_location=device)
            s_inputs, ss, zz_full = tc["s_inputs"], tc["ss"], tc["zz"]
        else:
            seed_everything(st.LOCKED_TRUNK_SEED, deterministic=True)
            torch.cuda.manual_seed_all(st.LOCKED_TRUNK_SEED)
            with st._chunked_fp32_transition_ctx():
                s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
                s_init = v2.linear_no_bias_sinit(s_inputs)
                z_init = (
                    v2.linear_no_bias_zinit1(s_init)[..., None, :]
                    + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
                )
                z_init = z_init + v2.relative_position_encoding(f["relp"])
                z_init = z_init + v2.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))

                ss = torch.zeros_like(s_init)
                zz_full = torch.zeros_like(z_init)
                for cyc in range(10):
                    z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz_full))
                    if v2.template_embedder.n_blocks > 0:
                        z_pre = z_pre + v2.template_embedder(
                            f, z_pre, triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )
                    with st._deterministic_msa_subsample_ctx(cyc, seed=st.LOCKED_TRUNK_SEED):
                        z_post = v2.msa_module(
                            f, z_pre, s_inputs, pair_mask=None,
                            triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )
                    del z_pre
                    s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
                    z_cur = z_post
                    del z_post
                    for blk in v2.pairformer_stack.blocks:
                        s_cur, z_cur = blk(
                            s_cur, z_cur, pair_mask=None,
                            triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )
                    ss, zz_full = s_cur, z_cur
                    del s_cur, z_cur
                del z_init, s_init
            torch.save({"s_inputs": s_inputs.cpu(), "ss": ss.cpu(), "zz": zz_full.cpu()}, tc_path)

        # Build masked pair_z; free zz_full immediately if run_conf=False (saves ~2.0 GB on giant 1970-tok targets!)
        keep_mask = build_blind_pair_mask(f, mask_mode, zz_full.dtype)
        zz_mask = zz_full * keep_mask
        if run_conf:
            logits = v2.distogram_head(zz_full)
            contact_probs = sample_confidence.compute_contact_prob(
                distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
            )
            del logits
        else:
            del zz_full
            zz_full = None
            contact_probs = None
        torch.cuda.empty_cache()

        diff = v2.diffusion_module
        pc_mask = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_mask, False)
        del zz_mask
        p_lm_mask, c_l_mask = diff.atom_attention_encoder.prepare_cache(
            **{a: f[a] for a in req}, r_l=True, z=pc_mask, inplace_safe=False
        )
        torch.cuda.synchronize()
        peak_tr_mb = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1)
        print(f"[TRUNK] {coh} {tid} ({pdb}) tok={n_tok} atoms={len(atom_meta['chain'])} trunk={time.perf_counter()-t_tr0:.1f}s peak_vram={peak_tr_mb:.0f}MB", flush=True)

        # Steerable rigid chain groups:
        #   pr_only -> steer RNA chains only (keeping multi-protein trimer fixed as frame!)
        #   all_inter -> steer all RNA chains + secondary protein copies (for RNA-bridged 2P/1R 9XZS!)
        chains_uniq = list(dict.fromkeys(atom_meta["chain"].tolist()))
        rna_chains = [c for c in chains_uniq if bool(atom_meta["is_rna"][atom_meta["chain"] == c].any())]
        prot_chains = [c for c in chains_uniq if bool(atom_meta["is_prot"][atom_meta["chain"] == c].any())]
        steerable = rna_chains if mask_mode == "pr_only" else (rna_chains + prot_chains[1:])
        chain_groups = [np.where(atom_meta["chain"] == c)[0].astype(np.int64) for c in steerable]

        # Precompute noisy SAXS once per target
        nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
        nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
        obs_saxs = st.synthesize_realistic_noisy_saxs(
            nat_p_ca, nat_r_b, seed_key=f"{coh}_{tid}", noise_std=0.03, scale_a=1.12, offset_b=0.003
        )
        w = st.SteeringWeights()
        target_records: List[Dict[str, Any]] = []

        for arm in job["arms"]:
            tag = str(arm["tag"])
            kind = str(arm["kind"])
            n_xl = int(arm["n_xl"])
            use_saxs = bool(arm["use_saxs"])

            xl_pairs = (
                st.extract_loose_xl_pairs(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=n_xl)
                if n_xl > 0
                else []
            )
            ctx = st.build_steering_context(
                atom_meta,
                rfm_npz_path=(spec["rfm_npz"] if job["use_rfm"] else None),
                xl_pairs=xl_pairs,
                xl_bound_A=12.0,
                obs_saxs_I_noisy=(obs_saxs if use_saxs else None),
                enable_c2_sym=False,
            )
            terms = ["elec", "pi", "hb", "clash", "o3p_guard"]
            if ctx.rfm_c1p_pairs.shape[0] > 0:
                terms.append("rfm_bp")
            if ctx.xl_pairs.shape[0] > 0:
                terms.append("loose_xl")
            if use_saxs and ctx.obs_saxs_I_noisy is not None:
                terms.append("noisy_saxs")
            ef = st.RNPDiffusionPhysicsEnergy(ctx, w, active_terms=tuple(terms))

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            if kind == "se3":
                x_cpu, se3_shift = run_chunked_se3_sampling(
                    ptx_gen=ptx_gen, diff=diff, ef_cur=ef, chain_groups=chain_groups,
                    f=f, s_inputs=s_inputs, ss=ss, pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask,
                    noise_sched=noise_sched, n_sample=n_sample, batch_s=batch_s,
                    attn_chunk_size=attn_chunk_size, base_seed=args.seed, n_step=n_step,
                )
            else:
                x_init_np = t1b.load_aligned_init_coords(Path(arm["init_cif"]), atom_meta)
                st_step = t1b.find_step_for_sigma(noise_sched, float(arm["sigma"]))
                x_cpu = run_chunked_sdedit(
                    diff=diff, ef_sd=ef, x_init_np=x_init_np, noise_sched=noise_sched,
                    start_step=st_step, n_sample=n_sample, batch_s=batch_s,
                    attn_chunk_size=attn_chunk_size, f=f, s_inputs=s_inputs, ss=ss,
                    pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask, base_seed=args.seed, n_step=n_step,
                )
                se3_shift = 0.0
            torch.cuda.synchronize()
            diff_s = round(time.perf_counter() - t0, 2)

            # Evaluate per-sample physics energy, geometry, Track 2 T2_pi_stack blind score, and optional confidence head!
            arm_energies: List[float] = []
            pi_scores: List[float] = []
            o3p_list: List[int] = []
            c15_list: List[int] = []
            rank_scores: List[float] = []

            x_np = x_cpu.numpy()
            prefix = f"{coh}_{tid}_{pdb}_{tag}_s{args.seed}"
            cifs: List[str] = []
            for s_i in range(n_sample):
                x1_gpu = x_cpu[s_i : s_i + 1].to(device)
                e1, _ = ef.evaluate_terms(x1_gpu)
                g1 = ef.audit_geometry(x1_gpu)
                arm_energies.append(float(e1[0].item()))
                o3p_list.append(int(g1["o3p_breaks_total"]))
                c15_list.append(int(g1["c15_clashes_total"]))
                pi_scores.append(compute_t2_pi_stack_score(x_np[s_i], p_rings, r_rings, c15_clashes=c15_list[-1]))
                if run_conf and zz_full is not None and contact_probs is not None:
                    with st._chunked_fp32_transition_ctx():
                        plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                            input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=zz_full,
                            pair_mask=None, x_pred_coords=x1_gpu, triangle_multiplicative="torch",
                            triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
                        )
                    sc_list, _ = sample_confidence.compute_full_data_and_summary(
                        configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
                        contact_probs=contact_probs, token_asym_id=f["asym_id"], token_has_frame=f["has_frame"],
                        atom_coordinate=x1_gpu, atom_to_token_idx=f["atom_to_token_idx"],
                        atom_is_polymer=1 - f["is_ligand"], N_recycle=10, interested_atom_mask=None,
                        return_full_data=False, mol_id=None, elements_one_hot=None,
                    )
                    rs = float(sc_list[0].get("ranking_score", -1e9))
                    rank_scores.append(rs if math.isfinite(rs) else -1e9)
                    del plddt_l, pae_l, pde_l
                else:
                    rank_scores.append(-arm_energies[-1])
                del x1_gpu
                cp = out_dir / f"{prefix}_sample{s_i}.cif"
                st.write_minimal_mmcif(cp, atom_meta, x_np[s_i], f"{pdb}_{tag}_s{s_i}")
                cifs.append(str(cp))
            torch.cuda.empty_cache()

            top1_phys = int(np.argmin(arm_energies))
            top1_pi = int(np.argmax(pi_scores))
            top1_rank = int(np.argmax(rank_scores))
            peak_vram_mb = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1)

            rec = {
                "cohort": coh, "tid": tid, "pdb": pdb, "tag": tag, "kind": kind,
                "mask_mode": mask_mode, "n_sample": n_sample, "n_xl": int(ctx.xl_pairs.shape[0]),
                "n_rfm_bp": int(ctx.rfm_c1p_pairs.shape[0]),
                "top1_by_phys_idx": top1_phys, "top1_by_pi_idx": top1_pi, "top1_by_rank_idx": top1_rank,
                "arm_energies": [round(v, 3) for v in arm_energies],
                "pi_scores": [round(v, 3) for v in pi_scores],
                "rank_scores": [round(v, 4) for v in rank_scores],
                "o3p_per_sample": o3p_list, "c15_per_sample": c15_list,
                "se3_shift_A": round(se3_shift, 2), "diff_s": diff_s, "peak_vram_mb": peak_vram_mb,
                "cifs": cifs,
            }
            target_records.append(rec)
            all_records.append(rec)
            print(
                f"  [{tag:32s}] N={n_sample:2d} xl={rec['n_xl']} rfm={rec['n_rfm_bp']:2d} | "
                f"physTop=s{top1_phys}(o3p={o3p_list[top1_phys]},c15={c15_list[top1_phys]}) "
                f"piTop=s{top1_pi}(pi={pi_scores[top1_pi]:.1f},o3p={o3p_list[top1_pi]},c15={c15_list[top1_pi]}) | "
                f"shift={se3_shift:5.1f}A diff={diff_s:5.1f}s vram={peak_vram_mb:.0f}MB",
                flush=True,
            )

        # Save incremental per-target & overall wave manifests right after each target completes!
        (out_dir / f"{coh}_{tid}_{pdb}_manifest.json").write_text(json.dumps({"records": target_records}, indent=2) + "\n")
        (out_dir / f"track1c_{args.wave}_manifest.json").write_text(
            json.dumps({"wave": args.wave, "wall_s": round(time.perf_counter() - t_all0, 2), "records": all_records}, indent=2) + "\n"
        )

        del s_inputs, ss, zz_full, pc_mask, p_lm_mask, c_l_mask, contact_probs, f
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[T1C-{args.wave} DONE] {len(all_records)} arms finished in {time.perf_counter()-t_all0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
