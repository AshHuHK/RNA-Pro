#!/usr/bin/env python3
"""
Phase 5 Card #2A — Joint-Pose-Preserving Local Cryo-EM (H1) Refinement Runner.

Hardened per Codex #1 (§55) & Codex #2 (§53):
  - Runs strictly as `nobody` (UID 65534); kernel ACL verified against `sealed_h2_maps/` & `eval_sealed_refs/`.
  - Immutable seed IDs per CARD2A_PLAN entry (independent of `--keys` filtering!); `9GBZ_nhmmer` &
    `9GBZ_cmsearch` share exact PDB seed for `G-null` map. Partial `--keys` runs NEVER write top-level
    `card2a_blind_lock.json` until all 6 entries are present & verified.
  - Preserves ALL true same-path zero-force controls on BOTH `u` AND `v`:
      * Base_raw                 (frozen Card #1 intact 6-DOF aligned to H1)
      * NoMap_LocalRelV2         (post-alignment lightweight LocalRel v2 baseline)
      * PostHoc_NoEM_Local       (exact 160-step PostHoc graph with em_force_scale=0.0 + LocalRel v2)
      * PostHoc_H1_Local         (160-step PostHoc on H1 + LocalRel v2)
      * PostHoc_Gnull_Local      (160-step PostHoc on G-null from exact same Base_raw pose + LocalRel v2)
      * J_intact_raw / J_intact  (free intact step-120->199 continuation WITHOUT VJP, raw & + LocalRel v2, u & v!)
      * DiffVJP_H1_Intact_raw / DiffVJP_H1_Intact         (12-step H1 VJP from exact same step-120 pose)
      * DiffVJP_Gnull_Intact_raw / DiffVJP_Gnull_Intact   (12-step G-null VJP from exact same step-120 pose)
    plus `DiffVJP_Zero` (`dx=0`) parity <= 1e-5 vs `J_intact_raw`!
  - Logs step-by-step `step_delta_rms`, `dx_rms`, realized ratios, valid/fallback counts, VRAM peaks, OOB, and hand ambiguity.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
for p in (str(P3D), str(P4D), str(P5D), str(C2A)):
    if p not in sys.path:
        sys.path.insert(0, p)

from em_density_ops import (
    BandMatchedDensityOp,
    bandlimit_and_resample_map,
    flip_map_handedness_x,
    make_phase_scrambled_null_map,
    masked_pearson_cc,
    out_of_box_fraction,
    read_mrc_gz,
    refine_single_rigid_continuous,
    whole_box_fft_rigid_search,
)
from local_em_ops import (
    blind_local_clash_relief_v2,
    lock_handedness_and_dock_intact_6dof,
    posthoc_trust_region_local_em,
)
from phase4_regression_tests import select_blind_top1_strict
from protenix_card2_engine import (
    build_noise_tape,
    build_raw_protenix_host,
    check_vram_guard,
    run_U_with_fork_cache,
    run_from_step120_fork,
    sha256_file,
)
from run_phase5_card1_multifam import (
    featurize_phase5_target,
    run_trunk_fixed_tape,
    seed_for_target,
    verify_single_switch_and_tape,
)


CARD2A_PLAN: List[Dict[str, Any]] = [
    {
        "key": "8Z1F_nhmmer", "pdb": "8Z1F", "entry_arm": "ON_rfam_nhmmer", "rna_mode": "rfam_nhmmer",
        "tier": "tier1_primary_whole_complex", "emdb": "EMD-39726", "allow_h2_eval": True,
        "plan_seed_id": 0, "pdb_seed_id": 0,
        "h1_path": str(C2A / "blind_h1_maps" / "8Z1F_EMD-39726_half_map_1.map.gz"),
    },
    {
        "key": "8UAU_nhmmer", "pdb": "8UAU", "entry_arm": "ON_rfam_nhmmer", "rna_mode": "rfam_nhmmer",
        "tier": "tier1_primary_whole_complex", "emdb": "EMD-42071", "allow_h2_eval": True,
        "plan_seed_id": 1, "pdb_seed_id": 1,
        "h1_path": str(C2A / "blind_h1_maps" / "8UAU_EMD-42071_half_map_1.map.gz"),
    },
    {
        "key": "8CBO_nhmmer", "pdb": "8CBO", "entry_arm": "ON_rfam_nhmmer", "rna_mode": "rfam_nhmmer",
        "tier": "tier2_flagged_softmask_lowstart", "emdb": "EMD-16547", "allow_h2_eval": True,
        "plan_seed_id": 2, "pdb_seed_id": 2,
        "h1_path": str(C2A / "blind_h1_maps" / "8CBO_EMD-16547_half_map_1.map.gz"),
    },
    {
        "key": "9GBZ_nhmmer", "pdb": "9GBZ", "entry_arm": "ON_rfam_nhmmer", "rna_mode": "rfam_nhmmer",
        "tier": "tier2_flagged_focused_uniform", "emdb": "EMD-51225", "allow_h2_eval": True,
        "plan_seed_id": 3, "pdb_seed_id": 3,
        "h1_path": str(C2A / "blind_h1_maps" / "9GBZ_EMD-51225_half_map_1.map.gz"),
    },
    {
        "key": "9GBZ_cmsearch", "pdb": "9GBZ", "entry_arm": "ON_rfam_cmsearch", "rna_mode": "rfam_cmsearch",
        "tier": "tier2_flagged_focused_sensitivity", "emdb": "EMD-51225", "allow_h2_eval": True,
        "plan_seed_id": 4, "pdb_seed_id": 3,  # Shares exact PDB seed_id with 9GBZ_nhmmer for G-null!
        "h1_path": str(C2A / "blind_h1_maps" / "9GBZ_EMD-51225_half_map_1.map.gz"),
    },
    {
        "key": "8VZ6_off_fidelity", "pdb": "8VZ6", "entry_arm": "OFF_U", "rna_mode": None,
        "tier": "tier3_fidelity_ctrl_no_h2", "emdb": "EMD-43682", "allow_h2_eval": False,
        "plan_seed_id": 5, "pdb_seed_id": 4,
        "h1_path": str(ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_e0_emdb" / "h1_work" / "8VZ6_emd_43682_half_map_1.map.gz"),
    },
]

ALL_SAVED_ARMS = [
    "Base_raw",
    "NoMap_LocalRelV2",
    "PostHoc_NoEM_Local",
    "PostHoc_H1_Local",
    "PostHoc_Gnull_Local",
    "J_intact_raw",
    "J_intact",
    "DiffVJP_H1_Intact_raw",
    "DiffVJP_H1_Intact",
    "DiffVJP_Gnull_Intact_raw",
    "DiffVJP_Gnull_Intact",
]


def apply_intact_rigid_to_step120(
    trace_120: torch.Tensor,
    den_120: torch.Tensor,
    R_all: torch.Tensor,
    t_all: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Covariantly apply a SINGLE intact 6-DOF SO(3) x R^3 transform (ZERO splitting!)
    to BOTH den_120 and trace_120, centered at den_120.mean(0)."""
    c = den_120.mean(dim=0, keepdim=True)
    dn = torch.einsum("ij,nj->ni", R_all, den_120 - c) + t_all[None, :]
    tr = torch.einsum("ij,nj->ni", R_all, trace_120 - c) + t_all[None, :]
    return tr, dn


def _summarize_vjp_logs(vjp_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    dx_means = [float(np.mean(l["dx_rms"])) for l in vjp_logs]
    sd_means = [float(np.mean(l["step_delta_rms"])) for l in vjp_logs]
    n_steps = len(vjp_logs)
    n_valid = sum(1 for l in vjp_logs for v in l["step_delta_rms"] if v > 0.0)
    n_tot = sum(len(l["step_delta_rms"]) for l in vjp_logs)
    return {
        "n_guide_steps": n_steps,
        "valid_sample_steps": n_valid,
        "fallback_sample_steps": n_tot - n_valid,
        "dx_rms_mean": round(float(np.mean(dx_means)), 6) if dx_means else 0.0,
        "step_delta_rms_mean": round(float(np.mean(sd_means)), 6) if sd_means else 0.0,
        "step_delta_rms_per_step": [round(x, 5) for x in sd_means],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(P5D / "blind_workspace" / "phase5_blind_manifest.json"))
    ap.add_argument("--card1_dir", default=str(P5D / "card1_run"))
    ap.add_argument("--out_dir", default=str(C2A / "card2a_run"))
    ap.add_argument("--keys", default="", help="Optional subset of CARD2A_PLAN keys (NEVER writes final lock unless all 6 exist!)")
    ap.add_argument("--cpu_check_only", action="store_true")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    assert os.getuid() == 65534, f"Must run as nobody (65534), got uid={os.getuid()}"
    assert not os.access(str(C2A / "sealed_h2_maps"), os.R_OK) and not os.access(str(C2A / "sealed_h2_maps"), os.X_OK)
    assert not os.access(str(P5D / "eval_sealed_refs"), os.R_OK) and not os.access(str(P5D / "eval_sealed_refs"), os.X_OK)

    man_p = Path(args.manifest)
    manifest = json.loads(man_p.read_text())
    card1_dir = Path(args.card1_dir)
    card1_lock_p = card1_dir / "phase5_card1_blind_lock.json"
    card1_lock = json.loads(card1_lock_p.read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sel_keys = [x.strip() for x in args.keys.split(",") if x.strip()]
    plan = [e for e in CARD2A_PLAN if (not sel_keys or e["key"] in sel_keys)]
    assert len(plan) > 0, f"Empty plan for keys={args.keys}"

    if args.cpu_check_only:
        rep = {"uid": os.getuid(), "acl_sealed_h2_blocked": True, "acl_sealed_refs_blocked": True, "entries": {}}
        for entry in plan:
            p_h1 = Path(entry["h1_path"])
            assert p_h1.exists(), f"Missing H1 map: {p_h1}"
            m1 = read_mrc_gz(p_h1)
            b1 = bandlimit_and_resample_map(m1["vol"], m1["origin"], m1["voxel"], f_pass=0.10, f_cut=0.125, target_voxel=2.0)
            rep["entries"][entry["key"]] = {
                "pdb": entry["pdb"], "tier": entry["tier"], "entry_arm": entry["entry_arm"],
                "plan_seed_id": entry["plan_seed_id"], "pdb_seed_id": entry["pdb_seed_id"],
                "allow_h2_eval": entry["allow_h2_eval"], "h1_sha256": sha256_file(p_h1),
                "h1_8A_shape": list(b1["shape"]), "h1_8A_voxel": [round(float(x), 4) for x in b1["voxel"]],
            }
            print(f"[CPU OK] {entry['key']:18s} ({entry['tier']}) seed={entry['plan_seed_id']}/{entry['pdb_seed_id']} H1_8A={b1['shape']}", flush=True)
        p_out = out_dir / "card2a_cpu_preflight.json"
        p_out.write_text(json.dumps(rep, indent=2))
        print(f"[CARD2A CPU PREFLIGHT DONE] sha={sha256_file(p_out)} -> {p_out}", flush=True)
        return

    device = torch.device("cuda:0")
    host = build_raw_protenix_host(device=device)
    print(f"[Phase5 Card2A] Host ready sha={host.base_sha[:12]} VRAM={check_vram_guard()}", flush=True)

    for entry in plan:
        key = entry["key"]
        pdb = entry["pdb"]
        arm_name = entry["entry_arm"]
        rna_mode = entry["rna_mode"]
        plan_sid = int(entry["plan_seed_id"])
        pdb_sid = int(entry["pdb_seed_id"])
        t_p0 = time.perf_counter()
        tdir = out_dir / key
        tdir.mkdir(parents=True, exist_ok=True)
        rec = manifest["targets"][pdb]
        manifest_idx = manifest["targets_order"].index(pdb)
        print(f"\n================ [Phase5 Card2A BLIND] {key} ({entry['tier']}, {entry['emdb']}, sid={plan_sid}/{pdb_sid}) ================", flush=True)

        p_h1 = Path(entry["h1_path"])
        h1_sha = sha256_file(p_h1)
        m1_raw = read_mrc_gz(p_h1)
        h1_8a_orig = bandlimit_and_resample_map(m1_raw["vol"], m1_raw["origin"], m1_raw["voxel"], f_pass=0.10, f_cut=0.125, target_voxel=2.0)

        feat_off, _, meta_off = featurize_phase5_target(rec, rna_msa_mode=None)
        s_off = meta_off["n_msa_rows"]
        tok_is_rna = meta_off["tok_is_rna"]
        import m0_rna_msa_eval as m0
        ms_off = m0.sha256_tensor(feat_off["msa"])
        tape_off = m0.MSADrawTape(s_off, 10, f"phase5_c_{pdb}|{ms_off}|s=20261228", cutoff=16384, lower_bound=1)

        if rna_mode is None:
            feat_cur = feat_off
        else:
            feat_cur, _, _ = featurize_phase5_target(rec, rna_msa_mode=rna_mode, base_feat_off=feat_off, max_rna_rows=max(1, s_off - 1))
            msa_keys = [k for k in feat_cur.keys() if "msa" in k or "deletion" in k or k == "profile" or "num_alignments" in k]
            verify_single_switch_and_tape(pdb, feat_off, feat_cur, tok_is_rna, msa_keys)

        torch.cuda.reset_peak_memory_stats(device)
        ctx = run_trunk_fixed_tape(host, feat_cur, tape_off, f"phase5_{pdb}_{arm_name}")
        vram_trunk = check_vram_guard()

        c1_pt_p = card1_dir / pdb / "blind_arms.pt"
        c1_pt_sha = sha256_file(c1_pt_p)
        assert c1_pt_sha == card1_lock["targets"][pdb]["blind_arms_sha256"], f"[{key}] Card #1 blind_arms.pt SHA mismatch!"
        c1_pt = torch.load(c1_pt_p, map_location="cpu", weights_only=True)
        a2t_np = c1_pt["atom_to_token_idx"].numpy()
        asym_a_np = c1_pt["asym_id"].numpy()[a2t_np]
        res_a_np = c1_pt["residue_index"].numpy()[a2t_np]
        is_p_np = c1_pt["is_prot_atom"].numpy().astype(bool)
        is_r_np = c1_pt["is_rna_atom"].numpy().astype(bool)
        anames = c1_pt["atom_names"]
        w_elec_cpu = c1_pt["elec_weights"].float()
        w_elec_np = w_elec_cpu.numpy()

        # Replay Card #1 u & v to capture exact step-120 fork state (den_120, trace_120)
        replay_sets = {}
        tapes_sets = {}
        for s_tag in ("u", "v"):
            sd = seed_for_target(manifest_idx, s_tag)
            tape_n = build_noise_tape(ctx.noise_sched, ctx.n_atoms, 5, seed=sd, device=device)
            res_u = run_U_with_fork_cache(ctx, tape_n, fork_step=120)
            x_c1 = c1_pt["arms"][arm_name][s_tag]["x_raw"]
            max_diff = float((res_u["x_final"] - x_c1).abs().max().item())
            assert max_diff <= 1e-3, f"[{key} {s_tag}] Replay drift vs Card #1: {max_diff}"
            rs_vals = [float(d["ranking_score"]) for d in res_u["native_rank"]]
            t1_idx, _ = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_vals], key="s")
            c1_t1 = card1_lock["targets"][pdb]["arms"][arm_name]["sets"][s_tag]["top1_idx"]
            assert t1_idx == c1_t1, f"[{key} {s_tag}] Top-1 idx mismatch replay={t1_idx} vs card1={c1_t1}"
            replay_sets[s_tag] = {
                "seed": sd, "top1_idx_card1": c1_t1, "replay_max_abs_diff": round(max_diff, 6),
                "x_final": res_u["x_final"], "den_120": res_u["den_120"], "trace_120": res_u["trace_120"],
                "native_rank": rs_vals,
            }
            tapes_sets[s_tag] = tape_n
            print(f"  [{key} {s_tag}] replay verified max_diff={max_diff:.2e} top1={c1_t1} (peak {check_vram_guard()['peak_reserved_gib']}G)", flush=True)

        # Stable seed for handedness lock & G-null (keyed by immutable pdb_sid / plan_sid!)
        hand_seed = 20261228 + pdb_sid * 101
        gnull_seed = 202612280 + pdb_sid * 37
        x_all10 = torch.cat([replay_sets["u"]["x_final"], replay_sets["v"]["x_final"]], dim=0)
        hand_lock = lock_handedness_and_dock_intact_6dof(
            x_all10, w_elec_cpu, h1_8a_orig, device, n_rot=256, top_k=6, seed=hand_seed
        )
        chosen_hand = hand_lock["chosen_hand"]
        h1_use = h1_8a_orig if chosen_hand == "orig" else flip_map_handedness_x(h1_8a_orig)
        gnull_use = make_phase_scrambled_null_map(h1_use, seed=gnull_seed)
        op_h1 = BandMatchedDensityOp(h1_use["shape"], h1_use["origin"], h1_use["voxel"], f_pass=h1_use["f_pass_invA"], f_cut=h1_use["f_cut_invA"], device=device)
        obs_h1 = torch.tensor(h1_use["vol"], dtype=torch.float32, device=device)
        obs_gnull = torch.tensor(gnull_use["vol"], dtype=torch.float32, device=device)
        print(f"  [{key}] E3 hand={chosen_hand} (orig={hand_lock['cc_orig_mean']:.4f}, mir={hand_lock['cc_mir_mean']:.4f}, margin={hand_lock['margin']:.4f}, ambig={hand_lock['ambig']})", flush=True)

        def _dock_den120_intact(den120_b: torch.Tensor, seed_off: int) -> List[Dict[str, Any]]:
            out_f = []
            for bi in range(den120_b.shape[0]):
                x = den120_b[bi].to(device=device, dtype=torch.float32)
                starts = whole_box_fft_rigid_search(x, w_elec_cpu.to(device), obs_h1, op_h1, n_rot=256, top_k=6, seed=seed_off + bi * 29)
                bf = None
                for st in starts:
                    rf = refine_single_rigid_continuous(x, w_elec_cpu.to(device), obs_h1, op_h1, st["R"], st["t"], steps=35)
                    rf["oob"] = float(out_of_box_fraction(rf["coords"], op_h1.origin, op_h1.voxel, op_h1.shape).item())
                    if bf is None or rf["cc"] > bf["cc"]:
                        bf = rf
                out_f.append(bf)
            return out_f

        arms_coords: Dict[str, Dict[str, torch.Tensor]] = {a: {} for a in ALL_SAVED_ARMS}
        entry_lock_sets: Dict[str, Any] = {}

        for s_idx, s_tag in enumerate(("u", "v")):
            fits_final = hand_lock["fits"][s_idx * 5 : (s_idx + 1) * 5]
            base_map_raw = torch.stack([f["coords"].detach().cpu() for f in fits_final], dim=0)
            arms_coords["Base_raw"][s_tag] = base_map_raw

            torch.cuda.reset_peak_memory_stats(device)
            nomap_rel_list, nomap_metas = [], []
            ph_noem_list, ph_noem_metas = [], []
            ph_h1_list, ph_h1_metas = [], []
            ph_gn_list, ph_gn_metas = [], []
            for bi in range(5):
                x0_np = base_map_raw[bi].numpy()
                xr, rm = blind_local_clash_relief_v2(x0_np, is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=anames)
                nomap_rel_list.append(torch.from_numpy(xr).float()); nomap_metas.append(rm)

                xne, mne = posthoc_trust_region_local_em(
                    x0_np, w_elec_np, is_p_np, is_r_np, asym_a_np, res_a_np, obs_h1, op_h1, device,
                    atom_names=anames, em_force_scale=0.0,
                )
                ph_noem_list.append(torch.from_numpy(xne).float()); ph_noem_metas.append(mne)

                xh1, mh1 = posthoc_trust_region_local_em(
                    x0_np, w_elec_np, is_p_np, is_r_np, asym_a_np, res_a_np, obs_h1, op_h1, device,
                    atom_names=anames, em_force_scale=1.5,
                )
                ph_h1_list.append(torch.from_numpy(xh1).float()); ph_h1_metas.append(mh1)

                xgn, mgn = posthoc_trust_region_local_em(
                    x0_np, w_elec_np, is_p_np, is_r_np, asym_a_np, res_a_np, obs_gnull, op_h1, device,
                    atom_names=anames, em_force_scale=1.5,
                )
                ph_gn_list.append(torch.from_numpy(xgn).float()); ph_gn_metas.append(mgn)
            vram_posthoc = check_vram_guard()

            arms_coords["NoMap_LocalRelV2"][s_tag] = torch.stack(nomap_rel_list, dim=0)
            arms_coords["PostHoc_NoEM_Local"][s_tag] = torch.stack(ph_noem_list, dim=0)
            arms_coords["PostHoc_H1_Local"][s_tag] = torch.stack(ph_h1_list, dim=0)
            arms_coords["PostHoc_Gnull_Local"][s_tag] = torch.stack(ph_gn_list, dim=0)

            # Intact step-120 alignment -> J_intact (BOTH u & v!), DiffVJP_H1_Intact, DiffVJP_Gnull_Intact
            den120_seed = 202612290 + plan_sid * 100 + s_idx * 17
            fits_120 = _dock_den120_intact(replay_sets[s_tag]["den_120"], seed_off=den120_seed)
            tr120_intact = []
            for bi in range(5):
                tr_m, _ = apply_intact_rigid_to_step120(
                    replay_sets[s_tag]["trace_120"][bi].to(device),
                    replay_sets[s_tag]["den_120"][bi].to(device),
                    fits_120[bi]["R"], fits_120[bi]["t"],
                )
                tr120_intact.append(tr_m.detach().cpu())
            x_start_120 = torch.stack(tr120_intact, dim=0)

            torch.cuda.reset_peak_memory_stats(device)
            res_j = run_from_step120_fork(ctx, tapes_sets[s_tag], x_start_120, mode="J", fork_step=120)
            res_z = run_from_step120_fork(ctx, tapes_sets[s_tag], x_start_120, mode="G_zero", op=op_h1, obs_vol=obs_h1, fork_step=120)
            parity_zero_max = float((res_j["x_final_map"] - res_z["x_final_map"]).abs().max().item())
            assert parity_zero_max <= 1e-5, f"[{key} {s_tag}] G_zero parity failed: {parity_zero_max}"
            del res_z

            res_g = run_from_step120_fork(ctx, tapes_sets[s_tag], x_start_120, mode="G", op=op_h1, obs_vol=obs_h1, fork_step=120, vjp_budget=0.08)
            res_gn = run_from_step120_fork(ctx, tapes_sets[s_tag], x_start_120, mode="G_null", op=op_h1, obs_vol=obs_gnull, fork_step=120, vjp_budget=0.08)
            vram_vjp = check_vram_guard()

            rs_j = [float(d["ranking_score"]) for d in ctx.native_rank(res_j["x_final_map"])]
            rs_g = [float(d["ranking_score"]) for d in ctx.native_rank(res_g["x_final_map"])]
            rs_gn = [float(d["ranking_score"]) for d in ctx.native_rank(res_gn["x_final_map"])]
            t1_j_nat, _ = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_j], key="s")
            t1_g_nat, _ = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_g], key="s")
            t1_gn_nat, _ = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_gn], key="s")

            j_rel_list, j_rel_metas = [], []
            g_rel_list, g_rel_metas = [], []
            gn_rel_list, gn_rel_metas = [], []
            for bi in range(5):
                xj, mj = blind_local_clash_relief_v2(res_j["x_final_map"][bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=anames)
                j_rel_list.append(torch.from_numpy(xj).float()); j_rel_metas.append(mj)
                xg, mg = blind_local_clash_relief_v2(res_g["x_final_map"][bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=anames)
                g_rel_list.append(torch.from_numpy(xg).float()); g_rel_metas.append(mg)
                xgn, mgn = blind_local_clash_relief_v2(res_gn["x_final_map"][bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=anames)
                gn_rel_list.append(torch.from_numpy(xgn).float()); gn_rel_metas.append(mgn)

            arms_coords["J_intact_raw"][s_tag] = res_j["x_final_map"]
            arms_coords["J_intact"][s_tag] = torch.stack(j_rel_list, dim=0)
            arms_coords["DiffVJP_H1_Intact_raw"][s_tag] = res_g["x_final_map"]
            arms_coords["DiffVJP_H1_Intact"][s_tag] = torch.stack(g_rel_list, dim=0)
            arms_coords["DiffVJP_Gnull_Intact_raw"][s_tag] = res_gn["x_final_map"]
            arms_coords["DiffVJP_Gnull_Intact"][s_tag] = torch.stack(gn_rel_list, dim=0)

            h1_ccs = {}
            with torch.no_grad():
                for aname in ALL_SAVED_ARMS:
                    xs = arms_coords[aname][s_tag].to(device)
                    h1_ccs[aname] = [round(float(masked_pearson_cc(op_h1.simulate(xs[bi], w_elec_cpu.to(device)), obs_h1, mask=None).item()), 5) for bi in range(5)]

            vjp_g_sum = _summarize_vjp_logs(res_g["vjp_logs"])
            vjp_gn_sum = _summarize_vjp_logs(res_gn["vjp_logs"])
            dx_ratio = round(vjp_gn_sum["dx_rms_mean"] / max(vjp_g_sum["dx_rms_mean"], 1e-12), 4)
            sd_ratio = round(vjp_gn_sum["step_delta_rms_mean"] / max(vjp_g_sum["step_delta_rms_mean"], 1e-12), 4)
            ph_move_h1 = float(np.mean([m["realized_total_move_rms_A"] for m in ph_h1_metas]))
            ph_move_gn = float(np.mean([m["realized_total_move_rms_A"] for m in ph_gn_metas]))
            ph_move_ratio = round(ph_move_gn / max(ph_move_h1, 1e-12), 4)

            entry_lock_sets[s_tag] = {
                "seed": replay_sets[s_tag]["seed"],
                "den120_seed": den120_seed,
                "top1_idx_fixed_card1": replay_sets[s_tag]["top1_idx_card1"],
                "top1_idx_j_intact_native": t1_j_nat,
                "top1_idx_diffvjp_h1_native": t1_g_nat,
                "top1_idx_diffvjp_gnull_native": t1_gn_nat,
                "replay_max_abs_diff": replay_sets[s_tag]["replay_max_abs_diff"],
                "parity_zero_max_abs_diff": parity_zero_max,
                "vjp_h1_summary": vjp_g_sum,
                "vjp_gnull_summary": vjp_gn_sum,
                "vjp_dx_ratio_gnull_over_h1": dx_ratio,
                "vjp_step_delta_ratio_gnull_over_h1": sd_ratio,
                "posthoc_move_ratio_gnull_over_h1": ph_move_ratio,
                "base_h1_cc_init": [round(float(f["cc"]), 5) for f in fits_final],
                "base_oob": [round(float(f["oob"]), 4) for f in fits_final],
                "den120_h1_cc": [round(float(f["cc"]), 5) for f in fits_120],
                "den120_oob": [round(float(f["oob"]), 4) for f in fits_120],
                "h1_cc_all_arms": h1_ccs,
                "vram_posthoc": vram_posthoc,
                "vram_vjp": vram_vjp,
                "nomap_rel_meta": nomap_metas,
                "posthoc_noem_meta": ph_noem_metas,
                "posthoc_h1_meta": ph_h1_metas,
                "posthoc_gnull_meta": ph_gn_metas,
                "j_intact_rel_meta": j_rel_metas,
                "diffvjp_h1_rel_meta": g_rel_metas,
                "diffvjp_gnull_rel_meta": gn_rel_metas,
                "j_intact_wall_s": round(res_j["wall_s"], 2),
                "diffvjp_h1_wall_s": round(res_g["wall_s"], 2),
                "diffvjp_gnull_wall_s": round(res_gn["wall_s"], 2),
            }
            c1i = replay_sets[s_tag]["top1_idx_card1"]
            print(
                f"  [{key} {s_tag} idx={c1i}] H1_CC: Base={h1_ccs['Base_raw'][c1i]:.4f} PH_NoEM={h1_ccs['PostHoc_NoEM_Local'][c1i]:.4f} "
                f"PH_H1={h1_ccs['PostHoc_H1_Local'][c1i]:.4f} PH_Gn={h1_ccs['PostHoc_Gnull_Local'][c1i]:.4f} "
                f"J={h1_ccs['J_intact'][c1i]:.4f} VJP_H1={h1_ccs['DiffVJP_H1_Intact'][c1i]:.4f} VJP_Gn={h1_ccs['DiffVJP_Gnull_Intact'][c1i]:.4f} "
                f"| sd_ratio={sd_ratio} ph_ratio={ph_move_ratio}",
                flush=True,
            )

        coords_p = tdir / "card2a_blind_arms.pt"
        torch.save(
            {
                "key": key, "pdb": pdb, "entry_arm": arm_name, "tier": entry["tier"],
                "chosen_hand": chosen_hand,
                "h1_8a_meta": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h1_use.items() if k != "vol"},
                "arms": arms_coords,
            },
            coords_p,
        )
        t_entry = {
            "key": key, "pdb": pdb, "entry_arm": arm_name, "tier": entry["tier"],
            "emdb": entry["emdb"], "allow_h2_eval": entry["allow_h2_eval"],
            "plan_seed_id": plan_sid, "pdb_seed_id": pdb_sid,
            "hand_seed": hand_seed, "gnull_seed": gnull_seed,
            "h1_sha256": h1_sha, "card1_blind_arms_sha256": c1_pt_sha,
            "chosen_hand": chosen_hand,
            "hand_orig_cc": hand_lock["cc_orig_mean"], "hand_mir_cc": hand_lock["cc_mir_mean"],
            "hand_margin": hand_lock["margin"], "hand_ambig": hand_lock["ambig"],
            "trunk_s": round(ctx.trunk_s, 2), "vram_trunk": vram_trunk,
            "blind_arms_sha256": sha256_file(coords_p),
            "target_wall_s": round(time.perf_counter() - t_p0, 2),
            "sets": entry_lock_sets,
        }
        tmp_p = tdir / "target_lock.json.tmp"
        tmp_p.write_text(json.dumps(t_entry, indent=2))
        os.replace(tmp_p, tdir / "target_lock.json")

        del ctx, tapes_sets, replay_sets, arms_coords, obs_h1, obs_gnull
        gc.collect()
        torch.cuda.empty_cache()

    # Assemble top-level card2a_blind_lock.json ONLY when ALL 6 CARD2A_PLAN entries exist!
    all_keys = [e["key"] for e in CARD2A_PLAN]
    missing_locks = [k for k in all_keys if not (out_dir / k / "target_lock.json").exists()]
    if missing_locks:
        print(f"[PARTIAL RUN] Saved per-entry target_lock.json; NOT writing final card2a_blind_lock.json because missing: {missing_locks}", flush=True)
        return

    entries_full = {k: json.loads((out_dir / k / "target_lock.json").read_text()) for k in all_keys}
    lock_summary: Dict[str, Any] = {
        "uid": os.getuid(),
        "manifest_sha256": sha256_file(man_p),
        "card1_lock_sha256": sha256_file(card1_lock_p),
        "base_ckpt_sha256": host.base_sha,
        "entries_order": all_keys,
        "entries": entries_full,
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
    }
    lock_p = out_dir / "card2a_blind_lock.json"
    tmp_l = out_dir / "card2a_blind_lock.json.tmp"
    tmp_l.write_text(json.dumps(lock_summary, indent=2))
    os.replace(tmp_l, lock_p)
    print(f"\n[PHASE 5 CARD 2A BLIND LOCKED (6/6 COMPLETE)] wall={lock_summary['total_wall_s']}s sha={sha256_file(lock_p)} -> {lock_p}", flush=True)


if __name__ == "__main__":
    main()
