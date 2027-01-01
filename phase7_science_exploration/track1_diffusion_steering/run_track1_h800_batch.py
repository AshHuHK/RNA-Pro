#!/usr/bin/env python3
"""Batched H800 runner for Track 1 Diffusion-Time Physics Steering on Raw Protenix-v2 (use_rna_msa=False).

Loads Raw protenix-v2.pt ONCE and computes each target's deterministic FP32 M0 Pairformer trunk ONCE,
then runs multiple diffusion-steering arms back-to-back in GPU memory with zero reload overhead.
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


@torch.no_grad()
def run_batched_pilot(
    jobs: Sequence[Dict[str, Any]],
    *,
    n_sample: int = 5,
    n_step: int = 200,
    seed: int = 101,
    out_dir: Path = SCRIPT_DIR / "out" / "h800_pilot",
) -> Dict[str, Any]:
    t_all0 = time.perf_counter()
    st._lock_fp32_deterministic()
    if str(st.PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(st.PROTENIX_ROOT))
    from protenix.model import generator as ptx_gen
    from protenix.model import sample_confidence
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "H800 CUDA device required for Track 1 pilot!"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_m0 = time.perf_counter()
    v2, cfg = st.load_raw_protenix_v2(device, n_sample=n_sample)
    model_load_s = round(time.perf_counter() - t_m0, 2)
    print(f"[BATCH] Loaded unmodified Raw protenix-v2.pt (FP32, use_rna_msa=False) in {model_load_s}s", flush=True)

    all_records: List[Dict[str, Any]] = []

    for job in jobs:
        cohort = str(job["cohort"])
        tid = str(job["tid"])
        arms: List[Dict[str, Any]] = list(job["arms"])
        c2_mode = str(job.get("c2_sym", "auto"))

        spec = st.load_cohort_target_spec(cohort, tid)
        pdb = spec["pdb"]
        print(f"\n==================== TARGET {cohort} {tid} ({pdb}) ====================", flush=True)

        t_tr0 = time.perf_counter()
        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        nat_parsed = st.parse_clean_mmcif(spec["nat_cif"]) if spec["nat_cif"].is_file() else None

        # Precompute noisy SAXS once per target (deterministic per cohort_tid)
        obs_saxs_noisy = None
        if nat_parsed is not None:
            nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
            nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
            obs_saxs_noisy = st.synthesize_realistic_noisy_saxs(
                nat_p_ca, nat_r_b, seed_key=f"{cohort}_{tid}", noise_std=0.03, scale_a=1.12, offset_b=0.003
            )

        # Deterministic FP32 M0 Pairformer trunk (computed ONCE per target!)
        seed_everything(st.LOCKED_TRUNK_SEED, deterministic=True)
        torch.cuda.manual_seed_all(st.LOCKED_TRUNK_SEED)
        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        n_tok = int(len(f["token_index"]))
        chunk_size = 32 if n_tok > 1500 else (128 if n_tok > 700 else None)

        trunk_cache_path = out_dir / "trunk_cache" / f"{cohort}_{tid}_{pdb}_m0_trunk.pt"
        if trunk_cache_path.is_file():
            tc = torch.load(trunk_cache_path, weights_only=True, map_location=device)
            s_inputs, ss, zz = tc["s_inputs"], tc["ss"], tc["zz"]
        else:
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
                zz = torch.zeros_like(z_init)
                for cyc in range(10):
                    z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz))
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
                    ss, zz = s_cur, z_cur
                    del s_cur, z_cur
                del z_init, s_init
            trunk_cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"s_inputs": s_inputs.cpu(), "ss": ss.cpu(), "zz": zz.cpu()}, trunk_cache_path)

        # Prepare diffusion cache ONCE per target
        logits = v2.distogram_head(zz)
        diff = v2.diffusion_module
        pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
        req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
        p_lm, c_l = diff.atom_attention_encoder.prepare_cache(
            **{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False
        )
        noise_sched = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
        )
        torch.cuda.synchronize()
        trunk_s = round(time.perf_counter() - t_tr0, 2)
        print(f"[TRUNK] {cohort} {tid} ({pdb}) n_tok={n_tok} n_atoms={len(atom_meta['chain'])} trunk={trunk_s}s", flush=True)

        c2_flag = True if c2_mode == "on" else (False if c2_mode == "off" else (st.detect_c2_homodimer_chains(atom_meta) is not None))

        for arm_cfg in arms:
            tag = str(arm_cfg["tag"])
            base_arm = str(arm_cfg["arm"])
            use_rfm = bool(arm_cfg.get("use_rfm", base_arm in ("S1_phys_rfm2d", "S2_phys_rfm_1xl_ns", "S3_phys_rfm_2xl_ns")))
            use_saxs = bool(arm_cfg.get("use_saxs", base_arm in ("S2_phys_rfm_1xl_ns", "S3_phys_rfm_2xl_ns")))
            n_xl = int(arm_cfg.get("n_xl", 1 if base_arm == "S2_phys_rfm_1xl_ns" else (2 if base_arm == "S3_phys_rfm_2xl_ns" else 0)))
            t_start = float(arm_cfg.get("t_start_frac", 0.50))
            t_end = float(arm_cfg.get("t_end_frac", 0.95))
            step_lr = float(arm_cfg.get("step_lr", 0.25))
            max_step_A = float(arm_cfg.get("max_step_A", 0.35))
            n_inner = int(arm_cfg.get("n_inner_steps", 1))
            xl_bound = float(arm_cfg.get("xl_bound", 12.0))

            xl_pairs: List[Tuple[int, int]] = []
            if n_xl > 0 and nat_parsed is not None:
                xl_pairs = st.extract_loose_xl_pairs(
                    atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=n_xl
                )

            ctx = st.build_steering_context(
                atom_meta,
                rfm_npz_path=(spec["rfm_npz"] if use_rfm else None),
                rfm_p_min=0.50,
                xl_pairs=xl_pairs,
                xl_bound_A=xl_bound,
                obs_saxs_I_noisy=(obs_saxs_noisy if use_saxs else None),
                enable_c2_sym=c2_flag,
            )
            weights = st.SteeringWeights()
            if base_arm == "baseline":
                act_terms: Tuple[str, ...] = ()
            else:
                terms = ["elec", "pi", "hb", "clash", "o3p_guard"]
                if use_rfm and ctx.rfm_c1p_pairs.shape[0] > 0:
                    terms.append("rfm_bp")
                if n_xl > 0 and ctx.xl_pairs.shape[0] > 0:
                    terms.append("loose_xl")
                if use_saxs and ctx.obs_saxs_I_noisy is not None:
                    terms.append("noisy_saxs")
                if bool(ctx.meta["c2_sym_active"]):
                    terms.append("c2_sym")
                act_terms = tuple(terms)

            energy_fn = st.RNPDiffusionPhysicsEnergy(ctx, weights, active_terms=act_terms) if act_terms else None

            torch.cuda.reset_peak_memory_stats(device)
            seed_everything(seed, deterministic=True)
            torch.cuda.manual_seed_all(seed)

            wrapper = st.PhysicsSteeredDenoiseWrapper(
                base_denoise_net=diff,
                energy_fn=energy_fn,
                arm=base_arm,
                n_step=n_step,
                t_start_frac=t_start,
                t_end_frac=t_end,
                step_lr=step_lr,
                max_step_A=max_step_A,
                n_inner_steps=n_inner,
            )

            t_d0 = time.perf_counter()
            x_pred = ptx_gen.sample_diffusion(
                denoise_net=wrapper,
                input_feature_dict=f,
                s_inputs=s_inputs,
                s_trunk=ss,
                z_trunk=None,
                pair_z=pc,
                p_lm=p_lm,
                c_l=c_l,
                noise_schedule=noise_sched,
                N_sample=n_sample,
                gamma0=0.8,
                gamma_min=1.0,
                noise_scale_lambda=1.003,
                step_scale_eta=1.5,
                diffusion_chunk_size=None,
                inplace_safe=False,
                attn_chunk_size=None,
                enable_efficient_fusion=False,
                guidance_configs=None,
            )
            torch.cuda.synchronize()
            diff_s = round(time.perf_counter() - t_d0, 2)

            t_c0 = time.perf_counter()
            with st._chunked_fp32_transition_ctx():
                plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                    input_feature_dict=f,
                    s_inputs=s_inputs,
                    s_trunk=ss,
                    z_trunk=zz,
                    pair_mask=None,
                    x_pred_coords=x_pred,
                    triangle_multiplicative="torch",
                    triangle_attention="torch",
                    inplace_safe=False,
                    chunk_size=chunk_size,
                )
            sc_list, _ = sample_confidence.compute_full_data_and_summary(
                configs=cfg,
                pae_logits=pae_l,
                plddt_logits=plddt_l,
                pde_logits=pde_l,
                contact_probs=contact_probs,
                token_asym_id=f["asym_id"],
                token_has_frame=f["has_frame"],
                atom_coordinate=x_pred,
                atom_to_token_idx=f["atom_to_token_idx"],
                atom_is_polymer=1 - f["is_ligand"],
                N_recycle=10,
                interested_atom_mask=None,
                return_full_data=False,
                mol_id=None,
                elements_one_hot=None,
            )
            conf_list = [
                {k: (round(float(sc[k]), 4) if math.isfinite(float(sc[k])) else None) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc}
                for sc in sc_list
            ]
            torch.cuda.synchronize()
            conf_s = round(time.perf_counter() - t_c0, 2)

            # Audit geometry & energies
            audit_e = st.RNPDiffusionPhysicsEnergy(ctx, weights, active_terms=st.RNPDiffusionPhysicsEnergy.ALL_TERMS)
            geom_audit = audit_e.audit_geometry(x_pred)
            final_tot_e, final_raw_e = audit_e.evaluate_terms(x_pred)
            final_e_per_sample = [
                {
                    "sample": s_i,
                    "total": round(float(final_tot_e[s_i].item()), 4),
                    **{k: round(float(v[s_i].item()), 4) for k, v in final_raw_e.items()},
                }
                for s_i in range(n_sample)
            ]

            x_cpu = x_pred.detach().cpu().float().contiguous()
            x_np = x_cpu.numpy()
            prefix = f"{cohort}_{tid}_{pdb}_{tag}_s{seed}"
            cif_paths: List[str] = []
            for s_i in range(n_sample):
                cp = out_dir / f"{prefix}_sample{s_i}.cif"
                st.write_minimal_mmcif(cp, atom_meta, x_np[s_i], f"{pdb}_{tag}_s{s_i}")
                cif_paths.append(str(cp))

            rank_scores = [c.get("ranking_score") if c.get("ranking_score") is not None else -1e9 for c in conf_list]
            top1_idx = int(np.argmax(rank_scores))
            top1_cif = out_dir / f"{prefix}_top1.cif"
            st.write_minimal_mmcif(top1_cif, atom_meta, x_np[top1_idx], f"{pdb}_{tag}_top1")

            # Also pick physics-energy top1 (strictly blind / active-arm energy!)
            if energy_fn is not None:
                arm_e, _ = energy_fn.evaluate_terms(x_pred)
                phys_top1_idx = int(torch.argmin(arm_e).item())
            else:
                phys_top1_idx = top1_idx

            peak_vram_mb = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 1)
            rec = {
                "cohort": cohort,
                "tid": tid,
                "pdb": pdb,
                "tag": tag,
                "arm": base_arm,
                "seed": seed,
                "n_sample": n_sample,
                "t_start_frac": t_start,
                "t_end_frac": t_end,
                "step_lr": step_lr,
                "max_step_A": max_step_A,
                "n_inner_steps": n_inner,
                "use_rna_msa": False,
                "active_terms": list(act_terms),
                "n_xl_pairs": int(ctx.xl_pairs.shape[0]),
                "n_rfm_bp": int(ctx.rfm_c1p_pairs.shape[0]),
                "c2_sym_active": bool(ctx.meta["c2_sym_active"]),
                "o3p_breaks": geom_audit["o3p_breaks_total"],
                "o3p_max_A": geom_audit["o3p_max_A"],
                "c15_clashes": geom_audit["c15_clashes_total"],
                "c20_clashes": geom_audit["c20_clashes_total"],
                "top1_by_rank_idx": top1_idx,
                "top1_by_phys_idx": phys_top1_idx,
                "confidence": conf_list,
                "final_energies": final_e_per_sample,
                "diff_s": diff_s,
                "conf_s": conf_s,
                "peak_vram_mb": peak_vram_mb,
                "cifs": cif_paths,
                "top1_cif": str(top1_cif),
                "n_steered_steps": len(wrapper.grad_norms),
                "mean_step_rms_A": round(float(np.mean([g["step_rms_A"] for g in wrapper.grad_norms])), 5) if wrapper.grad_norms else 0.0,
            }
            all_records.append(rec)
            (out_dir / f"{prefix}_telemetry.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

            print(
                f"  [{tag:20s}] terms={len(act_terms)} xl={ctx.xl_pairs.shape[0]} rfm={ctx.rfm_c1p_pairs.shape[0]} c2={int(bool(ctx.meta['c2_sym_active']))} | "
                f"o3p_b={rec['o3p_breaks']} (max={rec['o3p_max_A']:.2f}A) c15={rec['c15_clashes']:3d} | "
                f"rank_top1=s{top1_idx}({rank_scores[top1_idx]:.3f}) phys_top1=s{phys_top1_idx} | "
                f"rms={rec['mean_step_rms_A']:.4f}A diff={diff_s:.1f}s vram={peak_vram_mb:.0f}MB",
                flush=True,
            )

            del x_pred, plddt_l, pae_l, pde_l
            torch.cuda.empty_cache()

        del logits, pc, p_lm, c_l, s_inputs, ss, zz, f
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "model_load_s": model_load_s,
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
        "n_records": len(all_records),
        "records": all_records,
    }
    sum_path = out_dir / "track1_h800_pilot_manifest.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BATCH DONE] {len(all_records)} arms finished in {summary['total_wall_s']}s -> {sum_path}", flush=True)
    return summary


if __name__ == "__main__":
    PILOT_JOBS = [
        {
            "cohort": "C6",
            "tid": "T04",  # 9VVA (198aa + 26nt, unbound false hairpin, Obs=0.0963)
            "c2_sym": "off",
            "arms": [
                {"tag": "baseline", "arm": "baseline"},
                {"tag": "S0_blind_phys", "arm": "S0_blind_phys", "step_lr": 0.25, "max_step_A": 0.35, "n_inner_steps": 1, "t_start_frac": 0.50},
                {"tag": "S0_blind_strong", "arm": "S0_blind_phys", "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S2_1xl_ns_norfm", "arm": "S2_phys_rfm_1xl_ns", "use_rfm": False, "n_xl": 1, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S3_2xl_ns_norfm", "arm": "S3_phys_rfm_2xl_ns", "use_rfm": False, "n_xl": 2, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
            ],
        },
        {
            "cohort": "C5",
            "tid": "T09",  # 9XZQ (293aa + 71nt, RFM 0-MSA F1=0.776, Obs=0.0247)
            "c2_sym": "off",
            "arms": [
                {"tag": "baseline", "arm": "baseline"},
                {"tag": "S0_blind_phys", "arm": "S0_blind_phys", "step_lr": 0.25, "max_step_A": 0.35, "n_inner_steps": 1, "t_start_frac": 0.50},
                {"tag": "S1_phys_rfm2d", "arm": "S1_phys_rfm2d", "use_rfm": True, "step_lr": 0.35, "max_step_A": 0.50, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S2_phys_rfm_1xl_ns", "arm": "S2_phys_rfm_1xl_ns", "use_rfm": True, "n_xl": 1, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S3_phys_rfm_2xl_ns", "arm": "S3_phys_rfm_2xl_ns", "use_rfm": True, "n_xl": 2, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
            ],
        },
        {
            "cohort": "C6",
            "tid": "T12",  # 9V7X (2P/2R C2-ring, 306aa + 106nt, Obs=0.0216)
            "c2_sym": "on",
            "arms": [
                {"tag": "baseline", "arm": "baseline"},
                {"tag": "S0_blind_c2", "arm": "S0_blind_phys", "use_rfm": False, "step_lr": 0.35, "max_step_A": 0.50, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S2_c2_1xl_ns", "arm": "S2_phys_rfm_1xl_ns", "use_rfm": False, "n_xl": 1, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
                {"tag": "S3_c2_2xl_ns", "arm": "S3_phys_rfm_2xl_ns", "use_rfm": False, "n_xl": 2, "use_saxs": True, "step_lr": 0.45, "max_step_A": 0.65, "n_inner_steps": 2, "t_start_frac": 0.45},
            ],
        },
    ]
    run_batched_pilot(PILOT_JOBS)
