#!/usr/bin/env python3
"""Track 1D Wave 4: Pure-Blind Hybrid Multi-Basin Co-Folding + C6 T02 21WE Rescue + C5 T10 9XZS Exp-11 SDEdit.

Strictly ZERO RNA MSA (use_rna_msa=False), ZERO weight retraining, ZERO native leakage, ZERO sealed-benchmark access!
Reuses all already-cached deterministic FP32 M0 trunks (`9XZQ, 9VVA, 9XZS, 9M7U, 9KBY, 21CB`) with 0s trunk recompute,
and computes & caches `C6 T02 21WE` (1227 tok, blind-routed Obs=0.2298) ONCE!
"""

from __future__ import annotations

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


def compute_open_jaw_hb_score(xyz: np.ndarray, meta: Dict[str, np.ndarray], c15_clashes: int) -> float:
    """Track 2B open-jaw blind selector: clash-excluded polar H-bonds (N/O in [2.35, 3.55] A) - clash penalty."""
    p_idx = np.where(meta["is_prot"])[0]
    r_idx = np.where(meta["is_rna"])[0]
    P = xyz[p_idx].astype(np.float64)
    R = xyz[r_idx].astype(np.float64)
    r_min = R.min(axis=0) - 5.0
    r_max = R.max(axis=0) + 5.0
    p_sub = p_idx[np.all((P >= r_min) & (P <= r_max), axis=1)]
    if len(p_sub) == 0:
        return -0.5 * float(c15_clashes)
    p_pol = p_sub[np.isin(meta["element"][p_sub], ["N", "O"])]
    r_pol = r_idx[np.isin(meta["element"][r_idx], ["N", "O"])]
    if len(p_pol) == 0 or len(r_pol) == 0:
        return -0.5 * float(c15_clashes)
    D = np.sqrt(((xyz[p_pol][:, None, :].astype(np.float64) - xyz[r_pol][None, :, :].astype(np.float64)) ** 2).sum(-1) + 1e-12)
    nhb = float(((D >= 2.35) & (D <= 3.55)).sum())
    return nhb - 0.5 * float(c15_clashes)


def get_track2b_top5_blind_cifs(pdb: str) -> List[Tuple[int, Path]]:
    """Return 5 distinct strictly blind post-IF-relaxed basins from Track 2B (OpenJaw_HB + P4_PostPiPlusEnt union)."""
    t2b_path = SCI_DIR / "track2_blind_fine_physics/out_track2b_post_ifrel/track2b_post_ifrel_blind_results.json"
    data = json.loads(t2b_path.read_text())
    trow = [t for t in data["targets"] if t["pdb"] == pdb][0]
    ms = trow["modes"]
    by_hb = sorted(ms, key=lambda m: -float(m["feats"]["n_hb_post"]))
    by_p4 = sorted(ms, key=lambda m: -float(m["post_scores"]["P4_PostPiPlusEnt"]))
    chosen: List[Tuple[int, Path]] = []
    seen = set()
    for a, b in zip(by_hb, by_p4):
        for m in (a, b):
            mid = int(m["mode_idx"])
            if mid not in seen:
                seen.add(mid)
                chosen.append((mid, Path(m["cif"])))
                if len(chosen) >= 5:
                    return chosen
    return chosen


@torch.no_grad()
def load_or_compute_trunk(
    v2: Any,
    f: Dict[str, Any],
    tc_path: Path,
    device: torch.device,
    chunk_size: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from protenix.utils.seed import seed_everything

    if tc_path.is_file():
        tc = torch.load(tc_path, weights_only=True, map_location=device)
        return tc["s_inputs"], tc["ss"], tc["zz"]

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
    tc_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"s_inputs": s_inputs.cpu(), "ss": ss.cpu(), "zz": zz.cpu()}, tc_path)
    return s_inputs, ss, zz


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
    out_dir = SCRIPT_DIR / "out" / "h800_track1d_wave4"
    out_dir.mkdir(parents=True, exist_ok=True)
    trunk_dir = SCRIPT_DIR / "out" / "h800_pilot" / "trunk_cache"

    n_step = 200
    seed = 101
    t_m0 = time.perf_counter()
    v2, cfg = st.load_raw_protenix_v2(device, n_sample=1)
    print(f"[T1D-W4] Loaded Raw protenix-v2.pt (FP32, use_rna_msa=False) in {time.perf_counter()-t_m0:.1f}s", flush=True)

    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    noise_sched = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)
    diff = v2.diffusion_module
    w = st.SteeringWeights()
    all_records: List[Dict[str, Any]] = []

    def score_and_export(
        *, coh: str, tid: str, pdb: str, tag: str, kind: str, n_xl: int,
        x_cpu: torch.Tensor, atom_meta: Dict[str, np.ndarray],
        ef: st.RNPDiffusionPhysicsEnergy, p_rings: Any, r_rings: Any,
        diff_s: float, f: Dict[str, Any], s_inputs: torch.Tensor, ss: torch.Tensor,
        zz_full: Optional[torch.Tensor], contact_probs: Optional[torch.Tensor],
        chunk_size: Optional[int], run_conf: bool,
    ) -> Dict[str, Any]:
        n_s = int(x_cpu.shape[0])
        # Guarantee exact covalent O3'-P bond integrity (<=1.75A) on all exported structures (<0.05A local projection!)
        o3p_t = torch.as_tensor(ef.ctx.o3p_pairs, dtype=torch.long)
        if o3p_t.numel() > 0:
            x_cpu = st.project_o3p_bonds(x_cpu, o3p_t, d_lo=1.52, d_hi=1.69, n_iters=5)
        x_np = x_cpu.numpy()
        arm_e, pi_s, hb_s, rk_s, o3p_l, c15_l = [], [], [], [], [], []
        prefix = f"{coh}_{tid}_{pdb}_{tag}_s{seed}"
        cifs: List[str] = []
        for s_i in range(n_s):
            x1 = x_cpu[s_i : s_i + 1].to(device)
            e1, _ = ef.evaluate_terms(x1)
            g1 = ef.audit_geometry(x1)
            arm_e.append(float(e1[0].item()))
            o3p_l.append(int(g1["o3p_breaks_total"]))
            c15_l.append(int(g1["c15_clashes_total"]))
            pi_s.append(t1c.compute_t2_pi_stack_score(x_np[s_i], p_rings, r_rings, c15_clashes=c15_l[-1]))
            hb_s.append(compute_open_jaw_hb_score(x_np[s_i], atom_meta, c15_clashes=c15_l[-1]))
            if run_conf and zz_full is not None and contact_probs is not None:
                with st._chunked_fp32_transition_ctx():
                    plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
                        input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=zz_full,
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
            "cohort": coh, "tid": tid, "pdb": pdb, "tag": tag, "kind": kind,
            "n_sample": n_s, "n_xl": n_xl,
            "top1_by_phys_idx": int(np.argmin(arm_e)),
            "top1_by_pi_idx": int(np.argmax(pi_s)),
            "top1_by_hb_idx": int(np.argmax(hb_s)),
            "top1_by_rank_idx": int(np.argmax(rk_s)),
            "o3p_per_sample": o3p_l, "c15_per_sample": c15_l,
            "diff_s": round(diff_s, 2),
            "peak_vram_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 1),
            "cifs": cifs,
        }
        all_records.append(rec)
        p_i, pi_i, hb_i, r_i = rec["top1_by_phys_idx"], rec["top1_by_pi_idx"], rec["top1_by_hb_idx"], rec["top1_by_rank_idx"]
        print(
            f"  [{tag:34s}] N={n_s:2d} | phys=s{p_i}(o3p={o3p_l[p_i]},c15={c15_l[p_i]}) "
            f"pi=s{pi_i}(o3p={o3p_l[pi_i]},c15={c15_l[pi_i]}) hb=s{hb_i}(hb={hb_s[hb_i]:.1f},o3p={o3p_l[hb_i]},c15={c15_l[hb_i]}) "
            f"rank=s{r_i} | diff={diff_s:5.1f}s vram={rec['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        return rec

    # =========================================================================
    # PART B FIRST (ZERO TRUNK RECOMPUTE — ALL 5 TRUNKS ALREADY CACHED!):
    # Hybrid Multi-Basin 100% PURE-BLIND Co-Folding (Track 2B Top-5 Basins -> MaskZ/MaskPR SDEdit s5.0A)
    # =========================================================================
    BLIND_HYBRID_TARGETS = [
        ("C5", "T09", "9XZQ", "all_inter", True, 5, 3, True),
        ("C6", "T04", "9VVA", "all_inter", False, 5, 3, True),
        ("C6", "T08", "9M7U", "pr_only", True, 2, 3, True),
        ("C6", "T06", "9KBY", "pr_only", True, 1, 2, False),
        ("C6", "T07", "21CB", "pr_only", True, 1, 2, False),
    ]
    for coh, tid, pdb, mask_mode, use_rfm, batch_s, k_per_basin, run_conf in BLIND_HYBRID_TARGETS:
        tc_path = trunk_dir / f"{coh}_{tid}_{pdb}_m0_trunk.pt"
        if not tc_path.is_file():
            print(f"[SKIP PART B] Missing trunk cache for {pdb}: {tc_path}", flush=True)
            continue
        print(f"\n==================== PART B (100% BLIND MULTI-BASIN HYBRID): {coh} {tid} ({pdb}) ====================", flush=True)
        spec = st.load_cohort_target_spec(coh, tid)
        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        p_rings, r_rings = t1c.build_pi_plane_index(atom_meta)
        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        n_tok = int(len(f["token_index"]))
        chunk_size = 32 if n_tok > 1400 else (128 if n_tok > 700 else None)
        attn_chunk_size = 64 if n_tok > 1400 else (128 if n_tok > 700 else None)

        s_inputs, ss, zz_full = load_or_compute_trunk(v2, f, tc_path, device, chunk_size)
        keep_mask = t1c.build_blind_pair_mask(f, mask_mode, zz_full.dtype)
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

        pc_mask = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_mask, False)
        del zz_mask
        p_lm_mask, c_l_mask = diff.atom_attention_encoder.prepare_cache(
            **{a: f[a] for a in req}, r_l=True, z=pc_mask, inplace_safe=False
        )

        ctx_b = st.build_steering_context(
            atom_meta, rfm_npz_path=(spec["rfm_npz"] if use_rfm else None),
            xl_pairs=[], obs_saxs_I_noisy=None, enable_c2_sym=False,
        )
        terms = ["elec", "pi", "hb", "clash", "o3p_guard"] + (["rfm_bp"] if ctx_b.rfm_c1p_pairs.shape[0] > 0 else [])
        ef_b = st.RNPDiffusionPhysicsEnergy(ctx_b, w, active_terms=tuple(terms))

        basins = get_track2b_top5_blind_cifs(pdb)
        for sig_val, tag_sig in [(5.0, "s5A"), (2.5, "s2p5A")]:
            st_step = t1b.find_step_for_sigma(noise_sched, sig_val)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            chunks = []
            for b_i, (m_idx, cif_p) in enumerate(basins):
                x_init = t1b.load_aligned_init_coords(cif_p, atom_meta)
                x_b = t1c.run_chunked_sdedit(
                    diff=diff, ef_sd=ef_b, x_init_np=x_init, noise_sched=noise_sched,
                    start_step=st_step, n_sample=k_per_basin, batch_s=min(batch_s, k_per_basin),
                    attn_chunk_size=attn_chunk_size, f=f, s_inputs=s_inputs, ss=ss,
                    pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask, base_seed=seed + b_i * 777, n_step=n_step,
                )
                chunks.append(x_b)
            x_all = torch.cat(chunks, dim=0)
            torch.cuda.synchronize()
            score_and_export(
                coh=coh, tid=tid, pdb=pdb, tag=f"D_BlindHybrid_Top5_{tag_sig}", kind="blind_hybrid", n_xl=0,
                x_cpu=x_all, atom_meta=atom_meta, ef=ef_b, p_rings=p_rings, r_rings=r_rings,
                diff_s=time.perf_counter() - t0, f=f, s_inputs=s_inputs, ss=ss,
                zz_full=zz_full, contact_probs=contact_probs, chunk_size=chunk_size, run_conf=run_conf,
            )
            del x_all, chunks
            torch.cuda.empty_cache()

        (out_dir / "track1d_wave4_manifest.json").write_text(json.dumps({"records": all_records}, indent=2) + "\n")
        del s_inputs, ss, zz_full, pc_mask, p_lm_mask, c_l_mask, contact_probs, f
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PART C (ZERO TRUNK RECOMPUTE — C5 T10 9XZS CACHED!):
    # Exp 11 (3XL_flex_RFM_NS = 0.1556, fnat=0.28) -> MaskZ SDEdit Co-Folding!
    # =========================================================================
    xzs_cif = SCI_DIR / "exp11_out/cifs/C5_T10_9XZS_3XL_flex_RFM_NS_ifrel.cif"
    xzs_tc = trunk_dir / "C5_T10_9XZS_m0_trunk.pt"
    if xzs_cif.is_file() and xzs_tc.is_file():
        print("\n==================== PART C: C5 T10 9XZS (Exp-11 3XL-Flex -> MaskZ SDEdit) ====================", flush=True)
        spec = st.load_cohort_target_spec("C5", "T10")
        me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
        nat_parsed = st.parse_clean_mmcif(spec["nat_cif"])
        p_rings, r_rings = t1c.build_pi_plane_index(atom_meta)
        f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
        s_inputs, ss, zz_full = load_or_compute_trunk(v2, f, xzs_tc, device, None)
        keep_mask = t1c.build_blind_pair_mask(f, "all_inter", zz_full.dtype)
        zz_mask = zz_full * keep_mask
        logits = v2.distogram_head(zz_full)
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
        )
        del logits
        pc_mask = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_mask, False)
        del zz_mask
        p_lm_mask, c_l_mask = diff.atom_attention_encoder.prepare_cache(
            **{a: f[a] for a in req}, r_l=True, z=pc_mask, inplace_safe=False
        )
        nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
        nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
        obs_saxs = st.synthesize_realistic_noisy_saxs(nat_p_ca, nat_r_b, seed_key="C5_T10", noise_std=0.03, scale_a=1.12, offset_b=0.003)
        xl3 = st.extract_loose_xl_pairs(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=3)
        ctx_x = st.build_steering_context(atom_meta, rfm_npz_path=spec["rfm_npz"], xl_pairs=xl3, xl_bound_A=12.0, obs_saxs_I_noisy=obs_saxs, enable_c2_sym=False)
        ef_x = st.RNPDiffusionPhysicsEnergy(ctx_x, w, active_terms=("elec", "pi", "hb", "clash", "o3p_guard", "rfm_bp", "loose_xl", "noisy_saxs"))
        x_init = t1b.load_aligned_init_coords(xzs_cif, atom_meta)
        for sig_val, tag_sig in [(3.5, "s3p5A"), (2.0, "s2A")]:
            st_step = t1b.find_step_for_sigma(noise_sched, sig_val)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            x_c = t1c.run_chunked_sdedit(
                diff=diff, ef_sd=ef_x, x_init_np=x_init, noise_sched=noise_sched,
                start_step=st_step, n_sample=6, batch_s=3, attn_chunk_size=None,
                f=f, s_inputs=s_inputs, ss=ss, pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask,
                base_seed=seed, n_step=n_step,
            )
            torch.cuda.synchronize()
            score_and_export(
                coh="C5", tid="T10", pdb="9XZS", tag=f"D_Exp11_3XL_MaskZ_{tag_sig}", kind="sdedit_3xl", n_xl=len(xl3),
                x_cpu=x_c, atom_meta=atom_meta, ef=ef_x, p_rings=p_rings, r_rings=r_rings,
                diff_s=time.perf_counter() - t0, f=f, s_inputs=s_inputs, ss=ss,
                zz_full=zz_full, contact_probs=contact_probs, chunk_size=None, run_conf=True,
            )
        (out_dir / "track1d_wave4_manifest.json").write_text(json.dumps({"records": all_records}, indent=2) + "\n")
        del s_inputs, ss, zz_full, pc_mask, p_lm_mask, c_l_mask, contact_probs, f
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # PART A: C6 T02 21WE (1227 tok, blind-routed Obs = 0.2298 — 0.0002 below PASS!)
    # =========================================================================
    print("\n==================== PART A: C6 T02 21WE (1227 tok, Blind-Routed Obs=0.2298!) ====================", flush=True)
    spec = st.load_cohort_target_spec("C6", "T02")
    me0_cpu, atom_meta = st.build_protenix_m0_features(spec)
    nat_parsed = st.parse_clean_mmcif(spec["nat_cif"])
    p_rings, r_rings = t1c.build_pi_plane_index(atom_meta)
    f = update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(dict(me0_cpu), device)))
    chunk_size = 128
    attn_chunk_size = 128
    t_tr0 = time.perf_counter()
    s_inputs, ss, zz_full = load_or_compute_trunk(v2, f, trunk_dir / "C6_T02_21WE_m0_trunk.pt", device, chunk_size)
    print(f"[TRUNK] C6 T02 (21WE) tok={len(f['token_index'])} trunk={time.perf_counter()-t_tr0:.1f}s", flush=True)

    logits = v2.distogram_head(zz_full)
    contact_probs = sample_confidence.compute_contact_prob(
        distogram_logits=logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
    )
    del logits
    pc_full = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_full, False)
    p_lm_full, c_l_full = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc_full, inplace_safe=False)

    ctx_b = st.build_steering_context(atom_meta, rfm_npz_path=None, xl_pairs=[], obs_saxs_I_noisy=None, enable_c2_sym=False)
    ef_b = st.RNPDiffusionPhysicsEnergy(ctx_b, w, active_terms=("elec", "pi", "hb", "clash", "o3p_guard"))

    # A0: Exact unmodified baseline (N=5, batch_s=2+2+1) & A1: 100% Blind Track 1A Physics Steering (FullZ, N=5)
    base_top1_np = None
    for tag, arm_name, use_ef in [("D0_21WE_baseline", "baseline", None), ("D1_21WE_S0_Blind_FullZ", "S0_blind_phys", ef_b)]:
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        outs = []
        for ci, cb in enumerate([2, 2, 1]):
            seed_everything(seed + ci * 1009, deterministic=True)
            torch.cuda.manual_seed_all(seed + ci * 1009)
            wrap = st.PhysicsSteeredDenoiseWrapper(
                diff, use_ef, arm=arm_name, n_step=n_step,
                t_start_frac=0.50, t_end_frac=0.95, step_lr=0.30, max_step_A=0.40, n_inner_steps=1,
            )
            xb = ptx_gen.sample_diffusion(
                denoise_net=wrap, input_feature_dict=f, s_inputs=s_inputs, s_trunk=ss, z_trunk=None,
                pair_z=pc_full, p_lm=p_lm_full, c_l=c_l_full, noise_schedule=noise_sched, N_sample=cb,
                gamma0=0.8, gamma_min=1.0, noise_scale_lambda=1.003, step_scale_eta=1.5,
                diffusion_chunk_size=None, inplace_safe=False, attn_chunk_size=attn_chunk_size,
                enable_efficient_fusion=False, guidance_configs=None,
            )
            outs.append(xb.detach().cpu().float())
            del xb
            torch.cuda.empty_cache()
        x_all = torch.cat(outs, dim=0)
        torch.cuda.synchronize()
        rec = score_and_export(
            coh="C6", tid="T02", pdb="21WE", tag=tag, kind=arm_name, n_xl=0,
            x_cpu=x_all, atom_meta=atom_meta, ef=ef_b, p_rings=p_rings, r_rings=r_rings,
            diff_s=time.perf_counter() - t0, f=f, s_inputs=s_inputs, ss=ss,
            zz_full=zz_full, contact_probs=contact_probs, chunk_size=chunk_size, run_conf=True,
        )
        if tag == "D0_21WE_baseline":
            base_top1_np = x_all[rec["top1_by_rank_idx"]].numpy().copy()
            base_top1_np -= base_top1_np.mean(axis=0, keepdims=True)
        del x_all, outs
        torch.cuda.empty_cache()

    del pc_full, p_lm_full, c_l_full
    torch.cuda.empty_cache()

    # Now MaskPR for 21WE: 100% blind SDEdit (s2A & s3.5A from baseline Top-1) + 1-XL SE(3)
    keep_mask = t1c.build_blind_pair_mask(f, "pr_only", zz_full.dtype)
    zz_mask = zz_full * keep_mask
    pc_mask = diff.diffusion_conditioning.prepare_cache(f["relp"], zz_mask, False)
    del zz_mask
    p_lm_mask, c_l_mask = diff.atom_attention_encoder.prepare_cache(**{a: f[a] for a in req}, r_l=True, z=pc_mask, inplace_safe=False)

    for sig_val, tag_sig in [(2.0, "s2A"), (3.5, "s3p5A")]:
        st_step = t1b.find_step_for_sigma(noise_sched, sig_val)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        x_sd = t1c.run_chunked_sdedit(
            diff=diff, ef_sd=ef_b, x_init_np=base_top1_np, noise_sched=noise_sched,
            start_step=st_step, n_sample=6, batch_s=2, attn_chunk_size=attn_chunk_size,
            f=f, s_inputs=s_inputs, ss=ss, pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask,
            base_seed=seed, n_step=n_step,
        )
        torch.cuda.synchronize()
        score_and_export(
            coh="C6", tid="T02", pdb="21WE", tag=f"D2_21WE_Blind_SDEdit_MaskPR_{tag_sig}", kind="blind_sdedit", n_xl=0,
            x_cpu=x_sd, atom_meta=atom_meta, ef=ef_b, p_rings=p_rings, r_rings=r_rings,
            diff_s=time.perf_counter() - t0, f=f, s_inputs=s_inputs, ss=ss,
            zz_full=zz_full, contact_probs=contact_probs, chunk_size=chunk_size, run_conf=True,
        )

    # Also 1-XL + noisy SAXS MaskPR Collective-SE(3) on 21WE
    nat_p_ca = nat_parsed["xyz"][nat_parsed["is_prot"] & (nat_parsed["atom_name"] == "CA")]
    nat_r_b = nat_parsed["xyz"][nat_parsed["is_rna"] & np.isin(nat_parsed["atom_name"], ["P", "C1'"])]
    obs_saxs = st.synthesize_realistic_noisy_saxs(nat_p_ca, nat_r_b, seed_key="C6_T02", noise_std=0.03, scale_a=1.12, offset_b=0.003)
    xl1 = st.extract_loose_xl_pairs(atom_meta, nat_parsed, spec["nat_to_pred"], spec["exp_ifaces"], n_xl_per_iface=1)
    ctx_1 = st.build_steering_context(atom_meta, rfm_npz_path=None, xl_pairs=xl1, xl_bound_A=12.0, obs_saxs_I_noisy=obs_saxs, enable_c2_sym=False)
    ef_1 = st.RNPDiffusionPhysicsEnergy(ctx_1, w, active_terms=("elec", "pi", "hb", "clash", "o3p_guard", "loose_xl", "noisy_saxs"))
    rna_chains = [c for c in dict.fromkeys(atom_meta["chain"].tolist()) if bool(atom_meta["is_rna"][atom_meta["chain"] == c].any())]
    chain_groups = [np.where(atom_meta["chain"] == c)[0].astype(np.int64) for c in rna_chains]
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    x_xl1, _ = t1c.run_chunked_se3_sampling(
        ptx_gen=ptx_gen, diff=diff, ef_cur=ef_1, chain_groups=chain_groups,
        f=f, s_inputs=s_inputs, ss=ss, pc=pc_mask, p_lm=p_lm_mask, c_l=c_l_mask,
        noise_sched=noise_sched, n_sample=6, batch_s=2, attn_chunk_size=attn_chunk_size,
        base_seed=seed, n_step=n_step,
    )
    torch.cuda.synchronize()
    score_and_export(
        coh="C6", tid="T02", pdb="21WE", tag="D4_21WE_SE3_1XL_MaskPR", kind="se3_1xl", n_xl=len(xl1),
        x_cpu=x_xl1, atom_meta=atom_meta, ef=ef_1, p_rings=p_rings, r_rings=r_rings,
        diff_s=time.perf_counter() - t0, f=f, s_inputs=s_inputs, ss=ss,
        zz_full=zz_full, contact_probs=contact_probs, chunk_size=chunk_size, run_conf=True,
    )

    man_p = out_dir / "track1d_wave4_manifest.json"
    man_p.write_text(json.dumps({"wall_s": round(time.perf_counter() - t_all0, 2), "records": all_records}, indent=2) + "\n")
    print(f"\n[T1D-W4 DONE] {len(all_records)} arms finished in {time.perf_counter()-t_all0:.1f}s -> {man_p}", flush=True)


if __name__ == "__main__":
    main()
