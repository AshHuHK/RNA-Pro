#!/usr/bin/env python3
"""Track 1B: Causal Basin-Escape & Apo->Holo Diffusion Co-Folding on Unmodified Raw Protenix-v2 (use_rna_msa=False).

Tests two mechanistic hypotheses discovered from Track 1A (where 0.03 A/step per-atom x0 steering
eliminated 100% of clashes/breaks yet could not escape the Pairformer trunk's wrong global basin):

  H1 (Collective SE(3) Basin Escape + Cross-Chain Pair-Z Masking):
     Zeroing ONLY the hallucinated inter-chain blocks of z_trunk (`zz_inter = 0`, preserving 100% of
     intra-chain protein & RNA folding representations!) and projecting physics/XL/C2/SAXS gradients
     onto exact rigid-body SE(3) chain translations (<=3.5 A/step) & rotations (<=12 deg/step) during
     full 200-step reverse diffusion allows escaping the Pairformer attractor with ZERO covalent bond distortion!

  H2 (Partial-Noise SDEdit Apo->Holo Co-Folding, Unmasked vs Mask-Inter-Z):
     Seeding Protenix-v2's own reverse diffusion at sigma = 4.0 A (step 143) or sigma = 2.0 A (step 152)
     from a global SE(3)/C2/T2_pi docked pose directly measures (a) whether unmodified z_trunk snaps the
     correct pose back to the wrong basin, and (b) whether masking zz_inter lets Protenix-v2 co-fold
     the apo-docked pose into a clean holo complex!
"""

from __future__ import annotations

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


def rodrigues_batch(rotvec: torch.Tensor) -> torch.Tensor:
    """Exact batched Rodrigues formula: rotvec [B, 3] -> R [B, 3, 3] (FP32, zero NaN at angle=0)."""
    theta = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)  # [B, 1]
    safe_theta = torch.clamp(theta, min=1e-8)
    k = rotvec / safe_theta  # [B, 3]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)  # [B, 3, 3]
    I = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).unsqueeze(0).expand(rotvec.shape[0], -1, -1)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    R = I + sin_t * K + (1.0 - cos_t) * torch.bmm(K, K)
    small = (theta < 1e-7).unsqueeze(-1)
    return torch.where(small, I, R)


def load_aligned_init_coords(cif_path: Path, atom_meta: Dict[str, np.ndarray]) -> np.ndarray:
    """Load all-atom coords from a rescued CIF and strictly align 1-to-1 to Protenix atom_meta order."""
    arr = st.parse_clean_mmcif(cif_path)
    lut: Dict[Tuple[str, int, str], np.ndarray] = {}
    for i in range(len(arr["chain"])):
        key = (str(arr["chain"][i]), int(arr["res_id"][i]), str(arr["atom_name"][i]))
        lut[key] = arr["xyz"][i]
    n_a = len(atom_meta["chain"])
    out = np.zeros((n_a, 3), dtype=np.float32)
    matched = 0
    for i in range(n_a):
        key = (str(atom_meta["chain"][i]), int(atom_meta["res_id"][i]), str(atom_meta["atom_name"][i]))
        if key in lut:
            out[i] = lut[key]
            matched += 1
    assert matched == n_a, f"Atom mismatch loading {cif_path}: matched {matched}/{n_a}"
    out -= out.mean(axis=0, keepdims=True)
    return out


class CollectiveSE3DenoiseWrapper:
    """Applies exact per-chain rigid-body SE(3) translation/rotation steering (0 covalent distortion!)
    plus optional local atomic induced-fit polish inside unmodified Protenix-v2 `sample_diffusion`."""

    def __init__(
        self,
        base_denoise_net: Any,
        energy_fn: Optional[st.RNPDiffusionPhysicsEnergy],
        chain_atom_groups: List[np.ndarray],
        *,
        n_step: int = 200,
        se3_start_frac: float = 0.30,
        se3_end_frac: float = 0.88,
        se3_max_trans_A: float = 3.5,
        se3_max_rot_deg: float = 12.0,
        se3_n_inner: int = 4,
        local_start_frac: float = 0.65,
        local_end_frac: float = 0.95,
        local_step_lr: float = 0.30,
        local_max_step_A: float = 0.35,
    ) -> None:
        self.base_denoise_net = base_denoise_net
        self.energy_fn = energy_fn
        self.chain_atom_groups = chain_atom_groups
        self.n_step = int(n_step)
        self.se3_s0 = int(round(se3_start_frac * n_step))
        self.se3_s1 = int(round(se3_end_frac * n_step))
        self.se3_max_trans_A = float(se3_max_trans_A)
        self.se3_max_rot_rad = math.radians(float(se3_max_rot_deg))
        self.se3_n_inner = int(se3_n_inner)
        self.loc_s0 = int(round(local_start_frac * n_step))
        self.loc_s1 = int(round(local_end_frac * n_step))
        self.local_step_lr = float(local_step_lr)
        self.local_max_step_A = float(local_max_step_A)
        self._step_i = 0
        self.total_se3_shift_A = 0.0

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        step_i = self._step_i
        self._step_i += 1
        x0 = self.base_denoise_net(*args, **kwargs)
        if self.energy_fn is None:
            return x0

        # 1. Exact Collective Rigid-Body SE(3) Chain Steering (ZERO bond/angle distortion!)
        env_se3 = st.cosine_window_envelope(step_i, self.se3_s0, self.se3_s1, ramp_frac=0.12)
        if env_se3 > 0.0 and self.se3_n_inner > 0 and len(self.chain_atom_groups) > 0:
            x_cur = x0.detach().clone()
            groups_t = [torch.as_tensor(g, device=x_cur.device, dtype=torch.long) for g in self.chain_atom_groups]
            for _ in range(self.se3_n_inner):
                with torch.enable_grad():
                    x_var = x_cur.detach().clone().requires_grad_(True)
                    tot_e, _ = self.energy_fn.evaluate_terms(x_var)
                    (grad,) = torch.autograd.grad(tot_e.sum(), x_var, create_graph=False)
                if not torch.isfinite(grad).all():
                    break
                e_before = tot_e.detach()
                x_prop = x_cur.clone()
                for g_idx in groups_t:
                    xg = x_cur[:, g_idx, :]  # [B, M, 3]
                    gg = grad[:, g_idx, :]   # [B, M, 3]
                    com = xg.mean(dim=1, keepdim=True)  # [B, 1, 3]
                    rel = xg - com  # [B, M, 3]
                    # Exact net force & torque on rigid chain
                    F = -gg.sum(dim=1)  # [B, 3]
                    tau = -torch.cross(rel, gg, dim=-1).sum(dim=1)  # [B, 3]
                    f_norm = torch.linalg.vector_norm(F, dim=-1, keepdim=True)
                    t_norm = torch.linalg.vector_norm(tau, dim=-1, keepdim=True)
                    # Smooth saturated translation & rotation step
                    max_t = self.se3_max_trans_A * env_se3
                    max_r = self.se3_max_rot_rad * env_se3
                    dt = F / torch.sqrt(f_norm * f_norm + 25.0) * max_t
                    dt_n = torch.linalg.vector_norm(dt, dim=-1, keepdim=True)
                    dt = dt * torch.clamp(max_t / torch.clamp(dt_n, min=1e-12), max=1.0)
                    rotvec = tau / torch.sqrt(t_norm * t_norm + 2500.0) * max_r
                    rv_n = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
                    rotvec = rotvec * torch.clamp(max_r / torch.clamp(rv_n, min=1e-12), max=1.0)
                    R = rodrigues_batch(rotvec)  # [B, 3, 3]
                    xg_new = torch.bmm(rel, R.transpose(-1, -2)) + com + dt.unsqueeze(1)
                    x_prop[:, g_idx, :] = xg_new
                # Re-center & accept per-sample only if energy decreases
                x_prop = x_prop - x_prop.mean(dim=1, keepdim=True)
                with torch.no_grad():
                    e_after, _ = self.energy_fn.evaluate_terms(x_prop)
                improved = (e_after < e_before) & torch.isfinite(e_after)
                if improved.any():
                    x_cur = torch.where(improved[:, None, None], x_prop, x_cur)
                else:
                    break
            self.total_se3_shift_A += float(torch.linalg.vector_norm(x_cur - x0, dim=-1).mean().item())
            x0 = x_cur

        # 2. Local Atomic Induced-Fit Polish (steps 130..190, leaving 190..199 unmodified!)
        env_loc = st.cosine_window_envelope(step_i, self.loc_s0, self.loc_s1, ramp_frac=0.10)
        if env_loc > 0.0:
            dx, _ = st.compute_normalized_physics_step(
                x0,
                self.energy_fn,
                env=env_loc,
                step_lr=self.local_step_lr,
                max_step_A=self.local_max_step_A,
                project_o3p=True,
                backtrack_max=3,
            )
            x0 = x0 + dx
        return x0


@torch.no_grad()
def run_sdedit_from_pose(
    *,
    denoise_net: Any,
    x_init_np: np.ndarray,
    noise_schedule: torch.Tensor,
    start_step: int,
    n_sample: int,
    input_feature_dict: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    pair_z: torch.Tensor,
    p_lm: torch.Tensor,
    c_l: torch.Tensor,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    step_scale_eta: float = 1.5,
) -> torch.Tensor:
    """Exact Protenix-v2 EDM reverse diffusion starting at `start_step` from `x_init + sigma * eps`."""
    from protenix.model.utils import centre_random_augmentation

    device = s_inputs.device
    dtype = s_inputs.dtype
    x0_ref = torch.from_numpy(x_init_np).to(device=device, dtype=dtype).unsqueeze(0).expand(n_sample, -1, -1).clone()
    sig0 = noise_schedule[start_step]
    x_l = x0_ref + sig0 * torch.randn_like(x0_ref)

    sub_sched = noise_schedule[start_step:]
    for step_idx, (c_tau_last, c_tau) in enumerate(zip(sub_sched[:-1], sub_sched[1:])):
        x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
        gamma = float(gamma0) if float(c_tau.item()) > gamma_min else 0.0
        t_hat = c_tau_last * (gamma + 1.0)
        delta_noise = torch.sqrt(torch.clamp(t_hat * t_hat - c_tau_last * c_tau_last, min=0.0))
        x_noisy = x_l + noise_scale_lambda * delta_noise * torch.randn_like(x_l)
        t_hat_vec = t_hat.reshape((1,)).expand(n_sample).to(dtype)
        x_denoised = denoise_net(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat_vec,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=None,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            chunk_size=None,
            inplace_safe=False,
            enable_efficient_fusion=False,
        )
        delta = (x_noisy - x_denoised) / t_hat_vec[..., None, None]
        dt = c_tau - t_hat
        x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta
    return x_l


def find_step_for_sigma(noise_schedule: torch.Tensor, target_sigma: float) -> int:
    sig = noise_schedule.detach().cpu().numpy()
    return int(np.argmin(np.abs(sig[:-1] - target_sigma)))


@torch.no_grad()
def main() -> None:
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
    out_dir = SCRIPT_DIR / "out" / "h800_track1b"
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_dir = SCRIPT_DIR / "out" / "h800_pilot" / "trunk_cache"

    n_sample = 5
    n_step = 200
    seed = 101

    t_m0 = time.perf_counter()
    v2, cfg = st.load_raw_protenix_v2(device, n_sample=n_sample)
    print(f"[T1B] Loaded Raw protenix-v2.pt (FP32, use_rna_msa=False) in {time.perf_counter()-t_m0:.1f}s", flush=True)

    JOBS = [
        {
            "cohort": "C6", "tid": "T04", "c2_sym": "off", "use_rfm": False, "n_xl_se3": 1,
            "sdedit_inits": [
                ("blind_exp10", SCI_DIR / "exp10_out/cifs/C6_T04_9VVA_f0_blind_ifrel.cif"),
                ("1xl_exp10", SCI_DIR / "exp10_out/cifs/C6_T04_9VVA_f1_1xl_ifrel.cif"),
            ],
        },
        {
            "cohort": "C5", "tid": "T09", "c2_sym": "off", "use_rfm": True, "n_xl_se3": 2,
            "sdedit_inits": [
                ("blind_t2pi", SCI_DIR / "track2_blind_fine_physics/out/ifrel_cifs/C5_T09_9XZQ_t2pi_ifrel.cif"),
                ("2xl_exp7", SCI_DIR / "exp7_out/cifs/C5_T09_9XZQ_a6_ifrel.cif"),
            ],
        },
        {
            "cohort": "C6", "tid": "T12", "c2_sym": "on", "use_rfm": False, "n_xl_se3": 1,
            "sdedit_inits": [
                ("1xl_c2_exp8", SCI_DIR / "exp8_out/cifs/C6_T12_9V7X_C2_1XL_per_iface_NS_ifrel.cif"),
            ],
        },
    ]

    all_records: List[Dict[str, Any]] = []
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    noise_sched = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)
    step_4A = find_step_for_sigma(noise_sched, 4.0)
    step_2A = find_step_for_sigma(noise_sched, 2.0)
    print(f"[T1B] SDEdit steps: sigma=4.0A -> step {step_4A} ({float(noise_sched[step_4A]):.2f}A), sigma=2.0A -> step {step_2A} ({float(noise_sched[step_2A]):.2f}A)", flush=True)

    for job in JOBS:
        coh, tid = job["cohort"], job["tid"]
        spec = st.load_cohort_target_spec(coh, tid)
        pdb = spec["pdb"]
        print(f"\n==================== TRACK 1B: {coh} {tid} ({pdb}) ====================", flush=True)

        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        nat_parsed = st.parse_clean_mmcif(spec["nat_cif"])
        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        n_tok = int(len(f["token_index"]))
        chunk_size = 32 if n_tok > 1500 else (128 if n_tok > 700 else None)

        # Load cached deterministic FP32 M0 trunk (0s Pairformer recompute!)
        tc_path = trunk_dir / f"{coh}_{tid}_{pdb}_m0_trunk.pt"
        tc = torch.load(tc_path, weights_only=True, map_location=device)
        s_inputs, ss, zz_full = tc["s_inputs"], tc["ss"], tc["zz"]

        # Build exact inter-chain masked zz: keeps 100% of intra-chain folding, zeroes ONLY cross-chain hallucination!
        asym = f["asym_id"]
        same_chain = (asym[:, None] == asym[None, :]).to(dtype=zz_full.dtype).unsqueeze(-1)
        zz_mask = zz_full * same_chain

        diff = v2.diffusion_module
        pc_full = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_full, False)
        p_lm_full, c_l_full = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc_full, inplace_safe=False)

        pc_mask = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_mask, False)
        p_lm_mask, c_l_mask = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc_mask, inplace_safe=False)

        logits = v2.distogram_head(zz_full)
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
        )

        # Prepare rigid chain groups for Collective SE(3): move RNA chains (plus 2nd protein copy for 2P/2R C2!)
        chains_uniq = list(dict.fromkeys(atom_meta["chain"].tolist()))
        rna_chains = [c for c in chains_uniq if bool(atom_meta["is_rna"][atom_meta["chain"] == c].any())]
        prot_chains = [c for c in chains_uniq if bool(atom_meta["is_prot"][atom_meta["chain"] == c].any())]
        # Keep first protein chain as reference frame; steer all RNA chains + any secondary protein chains!
        steerable_chains = rna_chains + prot_chains[1:]
        chain_groups = [np.where(atom_meta["chain"] == c)[0].astype(np.int64) for c in steerable_chains]

        # Build contexts: blind vs XL+SAXS
        nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
        nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
        obs_saxs = st.synthesize_realistic_noisy_saxs(nat_p_ca, nat_r_b, seed_key=f"{coh}_{tid}", noise_std=0.03, scale_a=1.12, offset_b=0.003)
        xl_pairs = st.extract_loose_xl_pairs(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=int(job["n_xl_se3"]))
        c2_flag = (job["c2_sym"] == "on")

        ctx_blind = st.build_steering_context(
            atom_meta,
            rfm_npz_path=(spec["rfm_npz"] if job["use_rfm"] else None),
            xl_pairs=[],
            obs_saxs_I_noisy=None,
            enable_c2_sym=c2_flag,
        )
        ctx_xl = st.build_steering_context(
            atom_meta,
            rfm_npz_path=(spec["rfm_npz"] if job["use_rfm"] else None),
            xl_pairs=xl_pairs,
            xl_bound_A=12.0,
            obs_saxs_I_noisy=obs_saxs,
            enable_c2_sym=c2_flag,
        )
        w = st.SteeringWeights()
        terms_blind = ["elec", "pi", "hb", "clash", "o3p_guard"]
        if ctx_blind.rfm_c1p_pairs.shape[0] > 0:
            terms_blind.append("rfm_bp")
        if bool(ctx_blind.meta["c2_sym_active"]):
            terms_blind.append("c2_sym")
        ef_blind = st.RNPDiffusionPhysicsEnergy(ctx_blind, w, active_terms=tuple(terms_blind))

        terms_xl = list(terms_blind) + ["loose_xl", "noisy_saxs"]
        ef_xl = st.RNPDiffusionPhysicsEnergy(ctx_xl, w, active_terms=tuple(terms_xl))

        def eval_and_save(tag: str, x_pred: torch.Tensor, ef_rank: st.RNPDiffusionPhysicsEnergy, diff_s: float, se3_shift: float) -> None:
            with st._chunked_fp32_transition_ctx():
                plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                    input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=zz_full,
                    pair_mask=None, x_pred_coords=x_pred, triangle_multiplicative="torch",
                    triangle_attention="torch", inplace_safe=False, chunk_size=chunk_size,
                )
            sc_list, _ = sample_confidence.compute_full_data_and_summary(
                configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
                contact_probs=contact_probs, token_asym_id=f["asym_id"], token_has_frame=f["has_frame"],
                atom_coordinate=x_pred, atom_to_token_idx=f["atom_to_token_idx"],
                atom_is_polymer=1 - f["is_ligand"], N_recycle=10, interested_atom_mask=None,
                return_full_data=False, mol_id=None, elements_one_hot=None,
            )
            rank_scores = [float(sc.get("ranking_score", -1e9)) for sc in sc_list]
            top1_rank = int(np.argmax(rank_scores))
            arm_e, _ = ef_rank.evaluate_terms(x_pred)
            top1_phys = int(torch.argmin(arm_e).item())
            geom = ef_rank.audit_geometry(x_pred)
            x_np = x_pred.detach().cpu().float().numpy()
            prefix = f"{coh}_{tid}_{pdb}_{tag}_s{seed}"
            cifs = []
            for s_i in range(n_sample):
                cp = out_dir / f"{prefix}_sample{s_i}.cif"
                st.write_minimal_mmcif(cp, atom_meta, x_np[s_i], f"{pdb}_{tag}_s{s_i}")
                cifs.append(str(cp))
            rec = {
                "cohort": coh, "tid": tid, "pdb": pdb, "tag": tag, "seed": seed, "n_sample": n_sample,
                "o3p_breaks": geom["o3p_breaks_total"], "o3p_max_A": geom["o3p_max_A"],
                "c15_clashes": geom["c15_clashes_total"], "c20_clashes": geom["c20_clashes_total"],
                "top1_by_rank_idx": top1_rank, "top1_by_phys_idx": top1_phys,
                "se3_shift_A": round(se3_shift, 2), "diff_s": round(diff_s, 2), "cifs": cifs,
            }
            all_records.append(rec)
            print(
                f"  [{tag:28s}] o3p={rec['o3p_breaks']}(max={rec['o3p_max_A']:.2f}A) c15={rec['c15_clashes']:3d} "
                f"shift={se3_shift:5.1f}A rank=s{top1_rank}({rank_scores[top1_rank]:.3f}) phys=s{top1_phys} diff={diff_s:.1f}s",
                flush=True,
            )

        # --- H1: Full 200-step Collective SE(3) Steering from Pure Gaussian Noise ---
        for tag, use_mask, ef_cur in [
            ("B1a_SE3_Blind_MaskZ", True, ef_blind),
            ("B1b_SE3_XL_FullZ", False, ef_xl),
            ("B1c_SE3_XL_MaskZ", True, ef_xl),
        ]:
            seed_everything(seed, deterministic=True)
            torch.cuda.manual_seed_all(seed)
            wrap = CollectiveSE3DenoiseWrapper(diff, ef_cur, chain_groups, n_step=n_step)
            t0 = time.perf_counter()
            x_pred = ptx_gen.sample_diffusion(
                denoise_net=wrap, input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=None,
                pair_z=(pc_mask if use_mask else pc_full), p_lm=(p_lm_mask if use_mask else p_lm_full),
                c_l=(c_l_mask if use_mask else c_l_full), noise_schedule=noise_sched, N_sample=n_sample,
                gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
                diffusion_chunk_size=None, inplace_safe=False, attn_chunk_size=None,
                enable_efficient_fusion=False, guidance_configs=None,
            )
            torch.cuda.synchronize()
            eval_and_save(tag, x_pred, ef_cur, time.perf_counter() - t0, wrap.total_se3_shift_A)
            del x_pred
            torch.cuda.empty_cache()

        # --- H2: Partial-Noise SDEdit Co-Folding from Global Docked Poses ---
        for init_lbl, init_cif in job["sdedit_inits"]:
            x_init_np = load_aligned_init_coords(init_cif, atom_meta)
            is_blind_init = init_lbl.startswith("blind")
            ef_sd = ef_blind if is_blind_init else ef_xl
            for mode_lbl, use_mask, st_step, use_guard in [
                (f"B2_SDEdit_{init_lbl}_FullZ_s4A", False, step_4A, False),
                (f"B3_SDEdit_{init_lbl}_MaskZ_s4A", True, step_4A, True),
                (f"B4_SDEdit_{init_lbl}_MaskZ_s2A", True, step_2A, True),
            ]:
                seed_everything(seed, deterministic=True)
                torch.cuda.manual_seed_all(seed)
                if use_guard:
                    dn = st.PhysicsSteeredDenoiseWrapper(
                        diff, ef_sd, arm="S0_blind_phys", n_step=(n_step - st_step),
                        t_start_frac=0.05, t_end_frac=0.85, step_lr=0.25, max_step_A=0.35, n_inner_steps=1,
                    )
                else:
                    dn = diff
                t0 = time.perf_counter()
                x_pred = run_sdedit_from_pose(
                    denoise_net=dn, x_init_np=x_init_np, noise_schedule=noise_sched,
                    start_step=st_step, n_sample=n_sample, input_feature_dict=f,
                    s_inputs=s_inputs, s_trunk=ss, pair_z=(pc_mask if use_mask else pc_full),
                    p_lm=(p_lm_mask if use_mask else p_lm_full), c_l=(c_l_mask if use_mask else c_l_full),
                )
                torch.cuda.synchronize()
                eval_and_save(mode_lbl, x_pred, ef_sd, time.perf_counter() - t0, 0.0)
                del x_pred
                torch.cuda.empty_cache()

        del s_inputs, ss, zz_full, zz_mask, pc_full, pc_mask, p_lm_full, p_lm_mask, c_l_full, c_l_mask, logits, f
        gc.collect()
        torch.cuda.empty_cache()

    man_path = out_dir / "track1b_manifest.json"
    man_path.write_text(json.dumps({"wall_s": round(time.perf_counter() - t_all0, 2), "records": all_records}, indent=2) + "\n")
    print(f"\n[T1B DONE] {len(all_records)} arms finished in {time.perf_counter()-t_all0:.1f}s -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
