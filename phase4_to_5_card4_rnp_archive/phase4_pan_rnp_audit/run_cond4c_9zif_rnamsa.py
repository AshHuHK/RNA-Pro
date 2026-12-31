#!/usr/bin/env python3
"""
Phase 4 — Conditional 4C: 9ZIF Single-Switch Real RNA MSA Post-Hoc Mechanistic Case.

IMPORTANT:
  - Strictly labeled POST-HOC MECHANISTIC CASE (NEVER prospective blind validation).
  - Runs strictly as OS user `nobody` (UID 65534) with kernel-enforced zero access to H2 / refs.
  - Hard wall-clock budget cap: <= 2,700 s (strictly inside remaining 3,070.25 s of 8.80 GPU-h schedule;
    4,320 s anomaly reserve untouched).
  - Single input switch ONLY: clones exact feat_off dict (bit-identical ref_pos & ALL non-MSA features!)
    and replaces ONLY RNA MSA keys using the SHA-pinned --rna_msa_path (with use_rna_msa=True).
  - Hardened hard-clash-free Top-1 selector (select_blind_top1_strict): NEVER falls back on all-infeasible!
  - Full-box H1 handedness locked to Card #2's verified 'orig' (no H2 read).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
for p in (str(P3D), str(P4D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from em_density_ops import (
    BandMatchedDensityOp,
    bandlimit_and_resample_map,
    blind_h1_envelope_mask,
    fit_two_component_rigid,
    read_mrc_gz,
)
from phase4_regression_tests import check_symmetric_feasibility, select_blind_top1_strict
from protenix_card2_engine import (
    BLIND_MANIFEST_V2,
    build_noise_tape,
    build_raw_protenix_host,
    check_vram_guard,
    featurize_from_blind_manifest,
    run_U_with_fork_cache,
    run_shared_trunk,
    sha256_file,
)


def seed_for_9zif(set_tag: str) -> int:
    # Matches Card #2 Stage A exactly (pdb_idx=2 for 9ZIF in ['8VZ6', '9N9C', '9ZIF', '8ZQ9'])
    return 2026122700 + 2 * 100 + 0 + (1 if set_tag == "u" else 2)


def assemble_complex_from_pr(coords_p: torch.Tensor, coords_r: torch.Tensor, is_p: torch.Tensor, is_r: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((int(is_p.shape[0]), 3), dtype=torch.float32, device=coords_p.device)
    out[is_p] = coords_p
    out[is_r] = coords_r
    return out


EXPECTED_OFF_UNIFIED_FEAT_SHA = "dc2186581fe3930818d70713d90f2d40392b87e53fd4f9f689d1c1b3635214aa"
EXPECTED_OFF_MSA_TAPE_SHA = "02575f67e77d910436ba81def3bd6fa38b8551bb129751882484d0e3c2cd8057"
OFF_TARGET_KEY = "stageA_c_9ZIF"


def build_single_switch_on_feat(
    rec: Dict[str, Any],
    feat_off: Dict[str, torch.Tensor],
    rna_msa_path: Path,
    *,
    feature_seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Clone feat_off so ref_pos and ALL non-MSA tensors are 100% BIT-IDENTICAL; replace ONLY RNA MSA keys."""
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from protenix.data.utils import data_type_transform
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import dict_to_tensor

    seed_everything(feature_seed, deterministic=True)
    seqs = []
    for ent in rec["sequences"]:
        if ent["entity_type"] == "proteinChain":
            seqs.append({"proteinChain": {
                "sequence": ent["sequence"],
                "count": ent["count"],
                "unpairedMsaPath": ent["unpairedMsaPath"],
                "pairedMsaPath": ent["pairedMsaPath"],
            }})
        else:
            seqs.append({"rnaSequence": {
                "sequence": ent["sequence"],
                "count": ent["count"],
                "unpairedMsaPath": str(rna_msa_path),
            }})
    sample = {"name": f"{rec['query_name']}_complex_rnamsa_on", "sequences": seqs}
    s2f = SampleDictToFeatures(sample, extract_features_for_tfg=False)
    _, atom_array, _ = s2f.get_feature_dict()
    msa_on_raw = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=True,
    )
    msa_on = data_type_transform(dict_to_tensor(msa_on_raw))

    feat_on = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in feat_off.items()}
    msa_keys = sorted(msa_on.keys())
    for k in msa_keys:
        feat_on[k] = msa_on[k]

    # Strict bit-identity verification!
    ca_mask = atom_array.centre_atom_mask.astype(bool)
    tok_is_rna = torch.tensor(np.isin(atom_array.res_name[ca_mask], ["A", "C", "G", "U"]), dtype=torch.bool)
    non_msa_keys = sorted(set(feat_off.keys()) - set(msa_keys))
    for k in non_msa_keys:
        v0, v1 = feat_off[k], feat_on[k]
        if torch.is_tensor(v0):
            assert torch.equal(v0, v1), f"Non-MSA feature drift detected on {k}!"
    for k in ("msa", "msa_mask", "deletion_matrix", "has_deletion", "deletion_value"):
        if k in feat_off and k in feat_on:
            x0, x1 = feat_off[k], feat_on[k]
            assert x0.shape == x1.shape, f"MSA shape mismatch on {k}: {x0.shape} != {x1.shape}"
            assert torch.equal(x0[:, ~tok_is_rna], x1[:, ~tok_is_rna]), f"Protein MSA col drift on {k}!"
            assert torch.equal(x0[0, tok_is_rna], x1[0, tok_is_rna]), f"RNA query row0 drift on {k}!"
    prof_prot_diff = float((feat_on["profile"][~tok_is_rna] - feat_off["profile"][~tok_is_rna]).abs().max().item())
    prof_rna_diff = float((feat_on["profile"][tok_is_rna] - feat_off["profile"][tok_is_rna]).abs().max().item())
    assert prof_prot_diff == 0.0, f"Protein profile drift: {prof_prot_diff}"
    assert prof_rna_diff > 0.0, "RNA profile did not change! Single-switch failed."

    # Verify decoupled OFF MSADrawTape matches Codex #1 §41 SHA exactly & check per-cycle RNA active rows!
    import m0_rna_msa_eval as m0
    ms_off = m0.sha256_tensor(feat_off["msa"])
    tape_off = m0.MSADrawTape(len(feat_off["msa"]), 10, f"{OFF_TARGET_KEY}|{ms_off}|s=20261227", cutoff=16384, lower_bound=1)
    assert tape_off.tape_sha256 == EXPECTED_OFF_MSA_TAPE_SHA, (
        f"OFF MSA tape SHA mismatch: {tape_off.tape_sha256} != {EXPECTED_OFF_MSA_TAPE_SHA}"
    )
    rna_changed_row = (feat_on["msa"][:, tok_is_rna] != feat_off["msa"][:, tok_is_rna]).any(dim=1)
    per_cycle_changed_rna_rows = []
    for cyc in range(10):
        idx_c = tape_off.cycle_indices[cyc].long()
        assert torch.equal(feat_on["msa"][idx_c][:, ~tok_is_rna], feat_off["msa"][idx_c][:, ~tok_is_rna]), (
            f"Post-subsample protein MSA drift at cycle {cyc}!"
        )
        per_cycle_changed_rna_rows.append(int(rna_changed_row[idx_c].sum().item()))

    diff_summary = {
        "n_non_msa_keys_bit_identical": len(non_msa_keys),
        "ref_pos_bit_identical": True,
        "prot_profile_max_abs_diff": prof_prot_diff,
        "rna_profile_max_abs_diff": round(prof_rna_diff, 6),
        "off_msa_tape_sha256": tape_off.tape_sha256,
        "per_cycle_changed_rna_rows": per_cycle_changed_rna_rows,
        "msa_keys_replaced": msa_keys,
        "rna_msa_path": str(rna_msa_path),
        "rna_msa_sha256": sha256_file(rna_msa_path),
    }
    return feat_on, diff_summary, tape_off


@torch.no_grad()
def run_shared_trunk_with_fixed_tape(
    host: Any,
    feat_cpu: Dict[str, torch.Tensor],
    fixed_tape: Any,
    target_key: str,
) -> Any:
    """Recompute C10 trunk FROM SCRATCH on feat_on while forcing exact frozen OFF MSADrawTape."""
    from types import SimpleNamespace
    import m0_rna_msa_eval as m0
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from protenix_card2_engine import lock_fp32_deterministic

    device = host.device
    lock_fp32_deterministic()
    seed_everything(20261227, deterministic=True)

    keep = set(
        "token_index residue_index asym_id entity_id sym_id restype token_bonds ref_pos ref_mask "
        "ref_element ref_charge ref_atom_name_chars ref_space_uid has_frame frame_atom_index "
        "atom_to_token_idx atom_to_tokatom_idx is_protein is_ligand is_dna is_rna mol_id "
        "pae_rep_atom_mask plddt_m_rep_atom_mask distogram_rep_atom_mask msa deletion_value "
        "has_deletion profile deletion_mean template_aatype template_backbone_frame_mask "
        "template_distogram template_pseudo_beta_mask template_unit_vector".split()
    )
    f = update_input_feature_dict(
        host.v2.relative_position_encoding.generate_relp(
            to_device({a: feat_cpu[a] for a in keep if a in feat_cpu}, device)
        )
    )
    n_tok = int(len(f["token_index"]))
    n_atom = int(len(f["is_rna"]))
    rna_tok_mask = m0.extract_rna_token_mask(f, n_tok)
    chunk_size = 128 if n_tok > 700 else None
    v2 = host.v2

    t0 = time.perf_counter()
    s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
    s_init = v2.linear_no_bias_sinit(s_inputs)
    z_init = v2.linear_no_bias_zinit1(s_init)[..., None, :] + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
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
        with fixed_tape.intercept_cycle(cyc):
            z_post = v2.msa_module(
                f, z_pre, s_inputs, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
        z_cur = z_post
        for blk in v2.pairformer_stack.blocks:
            s_cur, z_cur = blk(
                s_cur, z_cur, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        ss, zz = s_cur, z_cur
    s = s_inputs
    torch.cuda.synchronize()
    trunk_s = time.perf_counter() - t0
    assert torch.isfinite(s).all() and torch.isfinite(ss).all() and torch.isfinite(zz).all(), f"Non-finite trunk on {target_key}!"

    # Mirror protenix_card2_engine.run_shared_trunk diffusion conditioning cache & closures byte-for-byte
    from protenix_card2_engine import decode_atom_names
    from em_density_ops import verify_electron_weights_from_names

    logits = v2.distogram_head(zz)
    diff = v2.diffusion_module
    pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    p_lm, c_l = diff.atom_attention_encoder.prepare_cache(
        **{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False
    )

    def predict(x: torch.Tensor, t_lvl: torch.Tensor) -> torch.Tensor:
        return diff(
            x_noisy=x,
            t_hat_noise_level=t_lvl,
            input_feature_dict=f,
            s_inputs=s,
            s_trunk=ss,
            z_trunk=None,
            pair_z=pc,
            p_lm=p_lm,
            c_l=c_l,
            chunk_size=None,
            inplace_safe=False,
            enable_efficient_fusion=False,
        )

    def native_rank(y: torch.Tensor) -> List[Dict[str, float]]:
        from protenix.model import sample_confidence
        cs_conf = 128 if n_tok > 700 else None
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=logits, **sample_confidence.get_bin_params(host.cfg.loss.distogram)
        )
        plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
            input_feature_dict=f, s_inputs=s, s_trunk=ss, z_trunk=zz,
            pair_mask=None, x_pred_coords=y.to(device),
            triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=False, chunk_size=cs_conf,
        )
        sc_list, _ = sample_confidence.compute_full_data_and_summary(
            configs=host.cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
            contact_probs=contact_probs, token_asym_id=f["asym_id"],
            token_has_frame=f["has_frame"], atom_coordinate=y.to(device),
            atom_to_token_idx=f["atom_to_token_idx"], atom_is_polymer=1 - f["is_ligand"],
            N_recycle=10, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )
        return [{k: float(sc[k]) for k in ("ranking_score", "has_clash", "ptm", "plddt") if k in sc} for sc in sc_list]

    atom_names = decode_atom_names(feat_cpu["ref_atom_name_chars"])
    elec_weights = verify_electron_weights_from_names(feat_cpu["ref_element"], atom_names).to(device)
    is_prot_atom = f["is_protein"].bool()
    is_rna_atom = f["is_rna"].bool()
    noise_sched = v2.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    return SimpleNamespace(
        target_key=target_key,
        f=f,
        feat_cpu=feat_cpu,
        n_tokens=n_tok,
        n_atoms=n_atom,
        atom_names=atom_names,
        elec_weights=elec_weights,
        is_prot_atom=is_prot_atom,
        is_rna_atom=is_rna_atom,
        noise_sched=noise_sched,
        msa_tape_sha=fixed_tape.tape_sha256,
        trunk_s=trunk_s,
        ss=ss,
        zz=zz,
        predict=predict,
        native_rank=native_rank,
        device=device,
    )


def run_hard_rsplit_arm(
    u_x_dict: Dict[str, torch.Tensor],
    w_p_dev: torch.Tensor,
    w_r_dev: torch.Tensor,
    is_p_dev: torch.Tensor,
    is_r_dev: torch.Tensor,
    vol_h1: torch.Tensor,
    op_h1: BandMatchedDensityOp,
    mask_h1: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    out: Dict[str, Any] = {}
    for set_tag in ("u", "v"):
        flist = []
        recs = []
        for si in range(5):
            x_s = u_x_dict[set_tag][si].to(device)
            fit = fit_two_component_rigid(
                x_s[is_p_dev], w_p_dev, x_s[is_r_dev], w_r_dev,
                vol_h1, op_h1, mask=mask_h1,
                n_rot_primary=256, n_rot_secondary=192,
                n_starts_first=3, n_starts_second=2,
                seed=3001 + 2 * 100 + (0 if set_tag == "u" else 50) + si,
                both_orders=True,
            )
            sym_f = check_symmetric_feasibility(
                fit["coords_p"], fit["coords_r"], op_h1.origin, op_h1.voxel, op_h1.shape,
                oob_max_thr=0.15, clash_cutoff_A=2.0,
            )
            from em_density_ops import intergroup_clash_count
            pr_cl15 = int(intergroup_clash_count(fit["coords_p"], fit["coords_r"], cutoff_A=1.5))
            x_comb = assemble_complex_from_pr(fit["coords_p"], fit["coords_r"], is_p_dev, is_r_dev).cpu()
            flist.append(x_comb)
            recs.append({
                "sample": si,
                "cc_full": float(fit["cc_full"]),
                "cc_mask": float(fit["cc_mask"]),
                "clashes_lt2": int(sym_f["clashes_lt2"]),
                "clashes_lt15": pr_cl15,
                "clash_cap_lt2": int(sym_f["clash_cap"]),
                "oob_max": float(sym_f["oob_max"]),
                "feasible": bool(sym_f["feasible"]),
                "order": fit["order"],
                "n_candidates": int(fit["n_candidates_evaluated"]),
            })
        top1_idx, status = select_blind_top1_strict(recs, key="cc_full")
        out[set_tag] = {
            "coords": torch.stack(flist),
            "records": recs,
            "top1_idx": top1_idx,
            "status": status,
        }
    return out, round(time.perf_counter() - t0, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rna_msa_path", required=True)
    ap.add_argument("--expected_rna_msa_sha256", required=True)
    ap.add_argument("--label", default="rfam_full")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hard_cap_s", type=float, default=2500.0)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    assert os.getuid() == 65534, f"Must run as nobody (65534), got {os.getuid()}"
    assert args.hard_cap_s <= 2700.0, f"hard_cap_s exceeds 2700s budget cap: {args.hard_cap_s}"

    rna_msa_p = Path(args.rna_msa_path)
    actual_sha = sha256_file(rna_msa_p)
    assert actual_sha == args.expected_rna_msa_sha256, f"RNA MSA SHA mismatch: {actual_sha} != {args.expected_rna_msa_sha256}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    manifest = json.loads(BLIND_MANIFEST_V2.read_text())
    rec = manifest["targets"]["9ZIF"]

    # Load frozen Card #2 Stage A OFF U_cache (reuse exact coordinates & masks!)
    off_ucache_p = P3D / "stage_a_blind" / "9ZIF" / "U_cache.pt"
    off_ucache = torch.load(off_ucache_p, weights_only=False, map_location="cpu")
    is_p = off_ucache["is_prot_atom"]
    is_r = off_ucache["is_rna_atom"]
    w_all = off_ucache["elec_weights"]
    is_p_dev = is_p.to(device)
    is_r_dev = is_r.to(device)
    w_p_dev = w_all[is_p].to(device)
    w_r_dev = w_all[is_r].to(device)

    # Load H1 8A map (locked hand = 'orig' from Card #2 Stage A E3)
    raw_h1 = read_mrc_gz(Path(rec["h1_path"]))
    bl8 = bandlimit_and_resample_map(raw_h1["vol"], raw_h1["origin"], raw_h1["voxel"], f_pass=0.10, f_cut=0.125, target_voxel=2.0)
    del raw_h1
    op_h1 = BandMatchedDensityOp(bl8["shape"], bl8["origin"], bl8["voxel"], f_pass=0.10, f_cut=0.125, device=device)
    vol_h1 = torch.tensor(bl8["vol"], dtype=torch.float32, device=device)
    mask_h1 = blind_h1_envelope_mask(vol_h1)

    # Featurize OFF & assert bit-identical unified feature SHA vs historical Card #2 U_cache.pt!
    feat_off, _, finfo_off = featurize_from_blind_manifest(rec, subset="complex")
    assert finfo_off["unified_feature_sha256"] == EXPECTED_OFF_UNIFIED_FEAT_SHA, (
        f"OFF unified feature SHA mismatch: {finfo_off['unified_feature_sha256']} != {EXPECTED_OFF_UNIFIED_FEAT_SHA}"
    )
    assert finfo_off["unified_feature_sha256"] == off_ucache["feature_info"]["unified_feature_sha256"], (
        "OFF unified feature SHA mismatch vs frozen U_cache.pt!"
    )
    feat_on, switch_diff, fixed_off_tape = build_single_switch_on_feat(rec, feat_off, rna_msa_p)
    switch_diff["off_unified_feature_sha256"] = finfo_off["unified_feature_sha256"]
    print(f"[Cond4C] Single-switch + OFF SHA + fixed OFF tape verified: {json.dumps(switch_diff)}", flush=True)

    # 1. OFF + hard clash-free R-split (reuses exact frozen Card #2 U_cache!)
    off_u_x = {"u": off_ucache["u"]["x_final"], "v": off_ucache["v"]["x_final"]}
    off_rsplit, t_off_rs = run_hard_rsplit_arm(off_u_x, w_p_dev, w_r_dev, is_p_dev, is_r_dev, vol_h1, op_h1, mask_h1, device)
    print(f"[Cond4C] OFF hard R-split done ({t_off_rs}s): u={off_rsplit['u']['status']}/{off_rsplit['u']['top1_idx']}, v={off_rsplit['v']['status']}/{off_rsplit['v']['top1_idx']}", flush=True)

    assert (time.perf_counter() - t_all0) < args.hard_cap_s, "Budget cap hit before ON arm!"

    # 2. Load Raw protenix-v2.pt host ONCE & RECOMPUTE ON trunk FROM SCRATCH with FIXED OFF MSADrawTape
    host = build_raw_protenix_host(device=device)
    ctx_on = run_shared_trunk_with_fixed_tape(host, feat_on, fixed_off_tape, f"cond4c_on_9ZIF_{args.label}")
    # Assert ON trunk ACTUALLY differs from frozen OFF trunk (never accidentally loaded cached OFF trunk!)
    off_trunk = torch.load(P3D / "stage_a_blind" / "9ZIF" / "trunk_cache.pt", weights_only=True, map_location="cpu")
    assert off_trunk["msa_tape_sha"] == ctx_on.msa_tape_sha, "MSA tape SHA mismatch vs frozen OFF trunk!"
    trunk_zz_diff = float((ctx_on.zz.cpu() - off_trunk["zz"]).abs().max().item())
    trunk_ss_diff = float((ctx_on.ss.cpu() - off_trunk["ss"]).abs().max().item())
    assert trunk_zz_diff > 1e-4 and trunk_ss_diff > 1e-4, f"ON trunk equals OFF trunk! zz={trunk_zz_diff}, ss={trunk_ss_diff}"
    switch_diff["on_vs_off_trunk_zz_max_abs_diff"] = round(trunk_zz_diff, 6)
    switch_diff["on_vs_off_trunk_ss_max_abs_diff"] = round(trunk_ss_diff, 6)
    del off_trunk
    print(f"[Cond4C] ON trunk recomputed (same tape {ctx_on.msa_tape_sha[:12]}, zz_diff={trunk_zz_diff:.4f}, ss_diff={trunk_ss_diff:.4f})", flush=True)
    timings = {"off_hard_rsplit_s": t_off_rs, "on_trunk_s": round(ctx_on.trunk_s, 2)}

    on_u_data: Dict[str, Any] = {}
    for set_tag in ("u", "v"):
        sd = seed_for_9zif(set_tag)
        tape = build_noise_tape(ctx_on.noise_sched, ctx_on.n_atoms, 5, seed=sd, device=device)
        res = run_U_with_fork_cache(ctx_on, tape)
        rs_vals = [float(d["ranking_score"]) for d in res["native_rank"]]
        top1_idx, status = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_vals], key="s")
        on_u_data[set_tag] = {
            "seed": sd,
            "x_final": res["x_final"],
            "ranking_score": rs_vals,
            "top1_idx": top1_idx,
            "status": status,
            "wall_s": round(res["wall_s"], 2),
        }
        timings[f"on_U_{set_tag}_s"] = round(res["wall_s"], 2)
        del tape, res
    vram_after_u = check_vram_guard()
    del ctx_on, host
    gc.collect()
    torch.cuda.empty_cache()

    assert (time.perf_counter() - t_all0) < args.hard_cap_s, "Budget cap hit before ON hard R-split!"

    # 3. ON + hard clash-free R-split (u, v)
    on_u_x = {"u": on_u_data["u"]["x_final"], "v": on_u_data["v"]["x_final"]}
    on_rsplit, t_on_rs = run_hard_rsplit_arm(on_u_x, w_p_dev, w_r_dev, is_p_dev, is_r_dev, vol_h1, op_h1, mask_h1, device)
    timings["on_hard_rsplit_s"] = t_on_rs
    total_s = round(time.perf_counter() - t_all0, 2)
    timings["total_wall_s"] = total_s
    print(f"[Cond4C] ON hard R-split done ({t_on_rs}s): u={on_rsplit['u']['status']}/{on_rsplit['u']['top1_idx']}, v={on_rsplit['v']['status']}/{on_rsplit['v']['top1_idx']} total={total_s}s", flush=True)

    # Save blind outputs & SHA-signed lock
    torch.save(
        {
            "off_U_cache_ref": str(off_ucache_p),
            "off_U_cache_sha256": sha256_file(off_ucache_p),
            "off_hard_rsplit": off_rsplit,
            "on_U": on_u_data,
            "on_hard_rsplit": on_rsplit,
        },
        out_dir / "cond4c_blind_coords.pt",
    )
    lock = {
        "uid": os.getuid(),
        "label": args.label,
        "post_hoc_mechanistic_case": True,
        "prospective_blind_claim": False,
        "target": "9ZIF",
        "single_switch_diff": switch_diff,
        "timings_s": timings,
        "vram_after_u": vram_after_u,
        "blind_coords_sha256": sha256_file(out_dir / "cond4c_blind_coords.pt"),
        "off_U_top1": {"u": int(off_ucache["u"]["top1_idx"]), "v": int(off_ucache["v"]["top1_idx"])},
        "off_hard_rsplit_top1": {s: {"idx": off_rsplit[s]["top1_idx"], "status": off_rsplit[s]["status"], "records": off_rsplit[s]["records"]} for s in ("u", "v")},
        "on_U_top1": {s: {"idx": on_u_data[s]["top1_idx"], "status": on_u_data[s]["status"], "ranking_score": on_u_data[s]["ranking_score"]} for s in ("u", "v")},
        "on_hard_rsplit_top1": {s: {"idx": on_rsplit[s]["top1_idx"], "status": on_rsplit[s]["status"], "records": on_rsplit[s]["records"]} for s in ("u", "v")},
    }
    lock_p = out_dir / "cond4c_blind_lock.json"
    lock_p.write_text(json.dumps(lock, indent=2))
    print(f"[Cond4C LOCKED] wall={total_s}s sha={sha256_file(lock_p)} -> {lock_p}", flush=True)


if __name__ == "__main__":
    main()
