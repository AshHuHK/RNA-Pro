#!/usr/bin/env python3
"""
Phase 5 Card #1 — Cross-Family Multi-RNP Single-Switch RNA MSA (OFF vs nhmmer vs cmsearch)
                  + Blind Hard-Bond Local Clash-Relief Runner.

Runs strictly as OS user `nobody` (UID 65534) with kernel-enforced zero access to eval_sealed_refs/.
Strictly enforces ALL Codex #1 & #2 audit invariants:
  - Unmodified Raw protenix-v2.pt (SHA 8f931f97...), FP32 deterministic (TF32 OFF, math SDP only),
    C10 (N_cycle=10), chunk_size=128 for N>700, use_template=False, msa_pair_as_unpair=True.
  - Exact single input switch: clones feat_off (ALL non-MSA tensors including ref_pos bit-identical!),
    replaces ONLY MSA keys using SHA-verified RNA A3M (depth capped <= S_off if needed so S_on == S_off),
    forces EXACT frozen OFF MSADrawTape on ALL 10 cycles, asserts protein columns bit-identical on ALL 10
    cycles post-subsampling, and recomputes ON trunk from scratch (asserts zz_diff > 1e-4 & ss_diff > 1e-4).
  - Runs BOTH u and v noise sets (S=5 each, shared trunk per arm) with deterministic target-indexed seeds.
  - Applies deterministic blind hard-bond local clash-relief (ZERO native info) identically to ALL arms
    (saving BOTH raw and relaxed coordinates before root evaluation!).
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
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
for p in (str(P3D), str(P4D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from em_density_ops import verify_electron_weights_from_names
from phase4_regression_tests import select_blind_top1_strict
from protenix_card2_engine import (
    build_noise_tape,
    build_raw_protenix_host,
    check_vram_guard,
    decode_atom_names,
    lock_fp32_deterministic,
    run_U_with_fork_cache,
    sha256_file,
)


def seed_for_target(target_idx: int, set_tag: str) -> int:
    return 2026122800 + target_idx * 100 + (1 if set_tag == "u" else 2)


def featurize_phase5_target(
    rec: Dict[str, Any],
    *,
    rna_msa_mode: Optional[str] = None,  # None (OFF), "rfam_nhmmer", or "rfam_cmsearch"
    feature_seed: int = 42,
    base_feat_off: Optional[Dict[str, torch.Tensor]] = None,
    max_rna_rows: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Any, Dict[str, Any]]:
    """Build deterministic Protenix feature dict; when base_feat_off is passed, clone ALL non-MSA tensors bit-identically."""
    from protenix.data.constants import RNA_CHAIN
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from protenix.data.msa.msa_utils import RawMsa
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import dict_to_tensor

    seed_everything(feature_seed, deterministic=True)
    protenix_seqs = []
    used_rna_msas = []
    for ent in rec["sequences"]:
        if ent["entity_type"] == "proteinChain":
            protenix_seqs.append({
                "proteinChain": {
                    "sequence": ent["sequence"],
                    "count": ent["count"],
                    "unpairedMsaPath": ent["unpairedMsaPath"],
                    "pairedMsaPath": ent["pairedMsaPath"],
                }
            })
        else:
            d = {"sequence": ent["sequence"], "count": ent["count"]}
            if rna_msa_mode is not None and rna_msa_mode in ent.get("rna_msas", {}):
                m_info = ent["rna_msas"][rna_msa_mode]
                a3m_p = Path(m_info["path"])
                assert sha256_file(a3m_p) == m_info["sha256"], f"RNA MSA SHA mismatch on {rec['pdb']} {rna_msa_mode}"
                txt = a3m_p.read_text()
                if max_rna_rows is not None and m_info["depth"] > max_rna_rows:
                    msa_cap = RawMsa.from_a3m(query=ent["sequence"], ctype=RNA_CHAIN, a3m=txt, depth_limit=max_rna_rows, dedup=False)
                    d["unpairedMsa"] = msa_cap.to_a3m()
                    used_rna_msas.append({"path": str(a3m_p), "sha256": m_info["sha256"], "depth_raw": m_info["depth"], "depth_used": msa_cap.depth})
                else:
                    d["unpairedMsaPath"] = str(a3m_p)
                    used_rna_msas.append({"path": str(a3m_p), "sha256": m_info["sha256"], "depth_raw": m_info["depth"], "depth_used": m_info["depth"]})
            protenix_seqs.append({"rnaSequence": d})

    sample_dict = {"name": f"{rec['pdb'].lower()}_p5_{rna_msa_mode or 'off'}", "sequences": protenix_seqs}
    s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
    feat_dict, atom_array, _ = s2f.get_feature_dict()
    feat_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    msa_raw = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample_dict["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=(rna_msa_mode is not None),
    )
    msa_t = data_type_transform(dict_to_tensor(msa_raw))

    if base_feat_off is None:
        feat_dict.update(dict_to_tensor(msa_raw))
        feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
        feat = data_type_transform(feat_or_label_dict=feat_dict)
    else:
        feat = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_feat_off.items()}
        for k, v in msa_t.items():
            feat[k] = v

    ca_mask = atom_array.centre_atom_mask.astype(bool)
    tok_is_rna = torch.tensor(np.isin(atom_array.res_name[ca_mask], ["A", "C", "G", "U"]), dtype=torch.bool)
    h = hashlib.sha256()
    for k in sorted(feat.keys()):
        v = feat[k]
        if torch.is_tensor(v):
            h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    meta = {
        "pdb": rec["pdb"],
        "mode": rna_msa_mode or "off",
        "n_tokens": int(len(tok_is_rna)),
        "n_atoms": int(feat["is_rna"].shape[0]),
        "n_msa_rows": int(feat["msa"].shape[0]),
        "tok_is_rna": tok_is_rna,
        "used_rna_msas": used_rna_msas,
        "unified_feature_sha256": h.hexdigest(),
    }
    return feat, atom_array, meta


def verify_single_switch_and_tape(
    pdb: str,
    feat_off: Dict[str, torch.Tensor],
    feat_on: Dict[str, torch.Tensor],
    tok_is_rna: torch.Tensor,
    msa_keys: List[str],
) -> Tuple[Any, Dict[str, Any]]:
    """Verify bit-identical non-MSA tensors, protein MSA cols, AND construct frozen OFF C10 MSADrawTape."""
    import m0_rna_msa_eval as m0

    non_msa_keys = sorted(set(feat_off.keys()) - set(msa_keys))
    for k in non_msa_keys:
        v0, v1 = feat_off[k], feat_on[k]
        if torch.is_tensor(v0):
            assert torch.equal(v0, v1), f"[{pdb}] Non-MSA drift on {k}!"

    assert feat_off["msa"].shape == feat_on["msa"].shape, (
        f"[{pdb}] MSA shape mismatch OFF={feat_off['msa'].shape} vs ON={feat_on['msa'].shape}! Cap max_rna_rows <= S_off."
    )
    for k in ("msa", "msa_mask", "deletion_matrix", "has_deletion", "deletion_value"):
        if k in feat_off and k in feat_on:
            assert torch.equal(feat_off[k][:, ~tok_is_rna], feat_on[k][:, ~tok_is_rna]), f"[{pdb}] Prot MSA col drift on {k}!"
            assert torch.equal(feat_off[k][0, tok_is_rna], feat_on[k][0, tok_is_rna]), f"[{pdb}] RNA row0 drift on {k}!"

    prof_prot_diff = float((feat_on["profile"][~tok_is_rna] - feat_off["profile"][~tok_is_rna]).abs().max().item())
    prof_rna_diff = float((feat_on["profile"][tok_is_rna] - feat_off["profile"][tok_is_rna]).abs().max().item())
    assert prof_prot_diff == 0.0, f"[{pdb}] Prot profile drift={prof_prot_diff}"
    assert prof_rna_diff > 0.0, f"[{pdb}] RNA profile unchanged!"

    ms_off = m0.sha256_tensor(feat_off["msa"])
    tape_off = m0.MSADrawTape(len(feat_off["msa"]), 10, f"phase5_c_{pdb}|{ms_off}|s=20261228", cutoff=16384, lower_bound=1)
    rna_changed = (feat_on["msa"][:, tok_is_rna] != feat_off["msa"][:, tok_is_rna]).any(dim=1)
    per_cyc_changed = []
    for cyc in range(10):
        idx_c = tape_off.cycle_indices[cyc].long()
        assert torch.equal(feat_on["msa"][idx_c][:, ~tok_is_rna], feat_off["msa"][idx_c][:, ~tok_is_rna]), f"[{pdb}] Post-subsample prot drift cyc={cyc}!"
        per_cyc_changed.append(int(rna_changed[idx_c].sum().item()))

    return tape_off, {
        "n_non_msa_keys_bit_identical": len(non_msa_keys),
        "ref_pos_bit_identical": True,
        "msa_shape": list(feat_on["msa"].shape),
        "prot_profile_max_abs_diff": prof_prot_diff,
        "rna_profile_max_abs_diff": round(prof_rna_diff, 6),
        "off_msa_tape_sha256": tape_off.tape_sha256,
        "per_cycle_changed_rna_rows": per_cyc_changed,
    }


@torch.no_grad()
def run_trunk_fixed_tape(host: Any, feat_cpu: Dict[str, torch.Tensor], tape_msa: Any, target_key: str) -> Any:
    """Execute Raw Protenix-v2 C10 trunk from scratch using exact fixed MSADrawTape."""
    import m0_rna_msa_eval as m0
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    device = host.device
    lock_fp32_deterministic()
    seed_everything(20261228, deterministic=True)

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
        with tape_msa.intercept_cycle(cyc):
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

    logits = v2.distogram_head(zz)
    diff = v2.diffusion_module
    pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    p_lm, c_l = diff.atom_attention_encoder.prepare_cache(
        **{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False
    )

    def predict(x: torch.Tensor, t_lvl: torch.Tensor) -> torch.Tensor:
        return diff(
            x_noisy=x, t_hat_noise_level=t_lvl, input_feature_dict=f,
            s_inputs=s, s_trunk=ss, z_trunk=None, pair_z=pc, p_lm=p_lm, c_l=c_l,
            chunk_size=None, inplace_safe=False, enable_efficient_fusion=False,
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
    noise_sched = v2.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    return SimpleNamespace(
        target_key=target_key, f=f, feat_cpu=feat_cpu, n_tokens=n_tok, n_atoms=n_atom,
        atom_names=atom_names, elec_weights=elec_weights,
        is_prot_atom=f["is_protein"].bool(), is_rna_atom=f["is_rna"].bool(),
        noise_sched=noise_sched, msa_tape_sha=tape_msa.tape_sha256,
        trunk_s=trunk_s, ss=ss, zz=zz, predict=predict, native_rank=native_rank, device=device,
    )


def blind_local_clash_relief(
    xyz0_np: np.ndarray,
    is_p: np.ndarray,
    is_r: np.ndarray,
    asym_a: np.ndarray,
    res_a: np.ndarray,
    device: torch.device,
    *,
    steps: int = 350,
    lr: float = 0.03,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministic blind local distance-restraint soft-penalty clash-relief (ZERO native info!).
    Uses distance-inferred local pairs (d0<1.85A 5000x, same/adj residue <4.5A 200x, med intra-chain 10x),
    PR repulsion (<2.35A 80x), and non-clashing coordinate tether. All atoms are movable; not strict hard topology.
    """
    t0 = time.perf_counter()
    p_idx_np = np.where(is_p)[0]
    r_idx_np = np.where(is_r)[0]
    tp, tr = cKDTree(xyz0_np[p_idx_np]), cKDTree(xyz0_np[r_idx_np])
    cl22 = sum(len(x) for x in tp.query_ball_tree(tr, r=2.2))
    if cl22 == 0:
        return xyz0_np.copy(), {"triggered": False, "init_pr_lt22": 0, "move_rms_A": 0.0, "max_move_A": 0.0, "wall_s": round(time.perf_counter() - t0, 3)}

    x0 = torch.tensor(xyz0_np, dtype=torch.float32, device=device)
    p_idx = torch.tensor(p_idx_np, dtype=torch.long, device=device)
    r_idx = torch.tensor(r_idx_np, dtype=torch.long, device=device)

    with torch.no_grad():
        d_pr0 = torch.cdist(x0[p_idx], x0[r_idx])
        cp, cr = torch.where(d_pr0 < 2.2)
        clash_atoms = torch.unique(torch.cat([p_idx[cp], r_idx[cr]]))
        if len(clash_atoms) == 0:
            return xyz0_np.copy(), {"triggered": False, "init_pr_lt22": 0, "move_rms_A": 0.0, "max_move_A": 0.0, "wall_s": round(time.perf_counter() - t0, 3)}
        d_to_cl = torch.cdist(x0, x0[clash_atoms]).min(dim=1).values
        tether_w = torch.where(d_to_cl < 8.0, torch.full_like(d_to_cl, 0.02), torch.full_like(d_to_cl, 5.0))

    pairs_loc = cKDTree(xyz0_np).query_pairs(4.5, output_type="ndarray")
    li, lj = pairs_loc.T
    same_local = (asym_a[li] == asym_a[lj]) & (np.abs(res_a[li] - res_a[lj]) <= 1)
    li, lj = li[same_local], lj[same_local]
    d0_loc = np.linalg.norm(xyz0_np[li] - xyz0_np[lj], axis=-1)
    is_cov = d0_loc < 1.85
    ti_cov = torch.tensor(li[is_cov], dtype=torch.long, device=device)
    tj_cov = torch.tensor(lj[is_cov], dtype=torch.long, device=device)
    td0_cov = torch.tensor(d0_loc[is_cov], dtype=torch.float32, device=device)
    ti_loc = torch.tensor(li[~is_cov], dtype=torch.long, device=device)
    tj_loc = torch.tensor(lj[~is_cov], dtype=torch.long, device=device)
    td0_loc = torch.tensor(d0_loc[~is_cov], dtype=torch.float32, device=device)

    pairs_med = cKDTree(xyz0_np).query_pairs(6.5, output_type="ndarray")
    mi, mj = pairs_med.T
    same_med = (asym_a[mi] == asym_a[mj]) & (np.abs(res_a[mi] - res_a[mj]) >= 2) & (np.abs(res_a[mi] - res_a[mj]) <= 6)
    mi, mj = mi[same_med], mj[same_med]
    ti_med = torch.tensor(mi, dtype=torch.long, device=device)
    tj_med = torch.tensor(mj, dtype=torch.long, device=device)
    td0_med = torch.tensor(np.linalg.norm(xyz0_np[mi] - xyz0_np[mj], axis=-1), dtype=torch.float32, device=device)

    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        d_cov = torch.linalg.norm(x[ti_cov] - x[tj_cov] + 1e-8, dim=-1)
        loss_cov = 5000.0 * ((d_cov - td0_cov) ** 2).sum()
        d_loc = torch.linalg.norm(x[ti_loc] - x[tj_loc] + 1e-8, dim=-1)
        loss_loc = 200.0 * ((d_loc - td0_loc) ** 2).sum()
        d_med = torch.linalg.norm(x[ti_med] - x[tj_med] + 1e-8, dim=-1)
        loss_med = 10.0 * ((d_med - td0_med) ** 2).sum()
        d_pr = torch.cdist(x[p_idx], x[r_idx])
        loss_pr = 80.0 * (torch.relu(2.35 - d_pr) ** 2).sum()
        loss_teth = (tether_w * ((x - x0) ** 2).sum(dim=-1)).sum()
        loss = (loss_cov + loss_loc + loss_med + loss_pr + loss_teth) / float(len(x0))
        loss.backward()
        opt.step()

    out_np = x.detach().cpu().numpy()
    assert np.isfinite(out_np).all(), "Non-finite relaxed coordinates!"
    rm = float(np.sqrt(np.mean(np.sum((out_np - xyz0_np) ** 2, axis=-1))))
    mx = float(np.max(np.linalg.norm(out_np - xyz0_np, axis=-1)))
    return out_np, {"triggered": True, "init_pr_lt22": int(cl22), "move_rms_A": round(rm, 4), "max_move_A": round(mx, 3), "wall_s": round(time.perf_counter() - t0, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--targets", default="", help="Comma-separated subset of PDBs (empty = all in manifest)")
    ap.add_argument("--cpu_check_only", action="store_true", help="Run zero-GPU single-switch & fixed-tape audit only")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    assert os.getuid() == 65534, f"Must run as nobody (65534), got uid={os.getuid()}"
    man_p = Path(args.manifest)
    manifest = json.loads(man_p.read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_list = [x.strip() for x in args.targets.split(",") if x.strip()] if args.targets else list(manifest["targets_order"])

    # CPU-only preflight check across all targets (0 GPU!)
    if args.cpu_check_only:
        cpu_rep = {"uid": os.getuid(), "manifest_sha256": sha256_file(man_p), "targets": {}}
        for pdb in target_list:
            rec = manifest["targets"][pdb]
            feat_off, _, meta_off = featurize_phase5_target(rec, rna_msa_mode=None)
            s_off = meta_off["n_msa_rows"]
            modes = sorted({m for e in rec["sequences"] if e["entity_type"] == "rnaSequence" for m in e.get("rna_msas", {}).keys()})
            t_ent = {"n_tokens": meta_off["n_tokens"], "n_atoms": meta_off["n_atoms"], "S_off": s_off, "off_sha": meta_off["unified_feature_sha256"], "modes": {}}
            for mode in modes:
                feat_on, _, meta_on = featurize_phase5_target(rec, rna_msa_mode=mode, base_feat_off=feat_off, max_rna_rows=max(1, s_off - 1))
                msa_keys = [k for k in feat_on.keys() if "msa" in k or "deletion" in k or k == "profile" or "num_alignments" in k]
                _, diff = verify_single_switch_and_tape(pdb, feat_off, feat_on, meta_off["tok_is_rna"], msa_keys)
                t_ent["modes"][mode] = {"used_rna_msas": meta_on["used_rna_msas"], "switch_diff": diff}
                print(f"[CPU OK] {pdb:4s} {mode:14s} tok={meta_off['n_tokens']:4d} S_off={s_off:5d} rna_prof_diff={diff['rna_profile_max_abs_diff']:.4f} cyc_rows={diff['per_cycle_changed_rna_rows'][:3]}...", flush=True)
            cpu_rep["targets"][pdb] = t_ent
        p_out = out_dir / "phase5_card1_cpu_preflight.json"
        p_out.write_text(json.dumps(cpu_rep, indent=2))
        print(f"[CPU PREFLIGHT DONE] sha={sha256_file(p_out)} -> {p_out}", flush=True)
        return

    # Full GPU Blind Execution!
    device = torch.device("cuda:0")
    host = build_raw_protenix_host(device=device)
    print(f"[Phase5 Card1] Host ready sha={host.base_sha[:12]} VRAM={check_vram_guard()}", flush=True)

    lock_summary: Dict[str, Any] = {
        "uid": os.getuid(),
        "manifest_sha256": sha256_file(man_p),
        "base_ckpt_sha256": host.base_sha,
        "targets_order": target_list,
        "targets": {},
    }

    for pdb in target_list:
        manifest_idx = manifest["targets_order"].index(pdb)
        t_p0 = time.perf_counter()
        tdir = out_dir / pdb
        tdir.mkdir(parents=True, exist_ok=True)
        rec = manifest["targets"][pdb]
        print(f"\n================ [Phase5 Card1 BLIND] {pdb} (idx={manifest_idx}, {rec['family']}, tok={rec['n_tokens']}) ================", flush=True)

        feat_off, _, meta_off = featurize_phase5_target(rec, rna_msa_mode=None)
        s_off = meta_off["n_msa_rows"]
        tok_is_rna = meta_off["tok_is_rna"]
        modes = sorted({m for e in rec["sequences"] if e["entity_type"] == "rnaSequence" for m in e.get("rna_msas", {}).keys()})

        import m0_rna_msa_eval as m0
        ms_off = m0.sha256_tensor(feat_off["msa"])
        tape_off = m0.MSADrawTape(s_off, 10, f"phase5_c_{pdb}|{ms_off}|s=20261228", cutoff=16384, lower_bound=1)

        # Prepare topology metadata once for root evaluator + blind clash relief
        a2t_np = feat_off["atom_to_token_idx"].cpu().numpy()
        asym_a_np = feat_off["asym_id"].cpu().numpy()[a2t_np]
        res_a_np = feat_off["residue_index"].cpu().numpy()[a2t_np]
        is_p_np = feat_off["is_protein"].cpu().numpy().astype(bool)
        is_r_np = feat_off["is_rna"].cpu().numpy().astype(bool)

        arm_list = [("OFF_U", None)] + [(f"ON_{m}", m) for m in modes]
        off_ss_cpu = off_zz_cpu = None
        arms_coords: Dict[str, Any] = {}
        arms_lock: Dict[str, Any] = {}

        for arm_name, mode in arm_list:
            if mode is None:
                feat_cur = feat_off
                switch_info = {"mode": "OFF", "off_unified_feature_sha256": meta_off["unified_feature_sha256"], "off_msa_tape_sha256": tape_off.tape_sha256}
            else:
                feat_cur, _, meta_on = featurize_phase5_target(rec, rna_msa_mode=mode, base_feat_off=feat_off, max_rna_rows=max(1, s_off - 1))
                msa_keys = [k for k in feat_cur.keys() if "msa" in k or "deletion" in k or k == "profile" or "num_alignments" in k]
                _, diff = verify_single_switch_and_tape(pdb, feat_off, feat_cur, tok_is_rna, msa_keys)
                switch_info = {"mode": mode, "used_rna_msas": meta_on["used_rna_msas"], **diff}

            torch.cuda.reset_peak_memory_stats(device)
            ctx = run_trunk_fixed_tape(host, feat_cur, tape_off, f"phase5_{pdb}_{arm_name}")
            vram_trunk = check_vram_guard()
            if mode is None:
                off_ss_cpu = ctx.ss.detach().cpu()
                off_zz_cpu = ctx.zz.detach().cpu()
            else:
                zz_diff = float((ctx.zz.detach().cpu() - off_zz_cpu).abs().max().item())
                ss_diff = float((ctx.ss.detach().cpu() - off_ss_cpu).abs().max().item())
                assert zz_diff > 1e-4 and ss_diff > 1e-4, f"[{pdb} {arm_name}] ON trunk identical to OFF! zz={zz_diff} ss={ss_diff}"
                switch_info["on_vs_off_trunk_zz_max_abs_diff"] = round(zz_diff, 6)
                switch_info["on_vs_off_trunk_ss_max_abs_diff"] = round(ss_diff, 6)

            arm_c = {}
            arm_l = {"trunk_s": round(ctx.trunk_s, 2), "vram_trunk": vram_trunk, "switch_info": switch_info, "sets": {}}
            for s_tag in ("u", "v"):
                torch.cuda.reset_peak_memory_stats(device)
                sd = seed_for_target(manifest_idx, s_tag)
                tape_n = build_noise_tape(ctx.noise_sched, ctx.n_atoms, 5, seed=sd, device=device)
                res = run_U_with_fork_cache(ctx, tape_n)
                vram_u = check_vram_guard()
                rs_vals = [float(d["ranking_score"]) for d in res["native_rank"]]
                top1_idx, status = select_blind_top1_strict([{"s": v, "feasible": True} for v in rs_vals], key="s")
                x_raw = res["x_final"]  # [5, N, 3] CPU
                assert torch.isfinite(x_raw).all(), f"[{pdb} {arm_name} {s_tag}] Non-finite raw coordinates!"
                rel_list, rel_metas = [], []
                for si in range(5):
                    xr, rm = blind_local_clash_relief(x_raw[si].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device)
                    rel_list.append(torch.from_numpy(xr).float())
                    rel_metas.append(rm)
                x_rel = torch.stack(rel_list, dim=0)
                assert torch.isfinite(x_rel).all(), f"[{pdb} {arm_name} {s_tag}] Non-finite relaxed coordinates!"
                arm_c[s_tag] = {"x_raw": x_raw, "x_rel": x_rel}
                arm_l["sets"][s_tag] = {
                    "seed": sd, "top1_idx": top1_idx, "status": status,
                    "ranking_score": rs_vals, "u_wall_s": round(res["wall_s"], 2),
                    "vram_u": vram_u, "relax_meta": rel_metas,
                }
                del tape_n, res
            arms_coords[arm_name] = arm_c
            arms_lock[arm_name] = arm_l
            print(f"  [{pdb} {arm_name:16s}] trunk={ctx.trunk_s:.1f}s (peak {vram_trunk['peak_reserved_gib']}G) u_top1={arm_l['sets']['u']['top1_idx']} v_top1={arm_l['sets']['v']['top1_idx']} (u_peak {arm_l['sets']['u']['vram_u']['peak_reserved_gib']}G)", flush=True)
            del ctx
            gc.collect()
            torch.cuda.empty_cache()

        # Save topology (INCLUDING elec_weights!) + blind coordinates + atomic per-target lock!
        atom_names_list = decode_atom_names(feat_off["ref_atom_name_chars"])
        elec_weights_cpu = verify_electron_weights_from_names(feat_off["ref_element"], atom_names_list).cpu()
        coords_p = tdir / "blind_arms.pt"
        torch.save(
            {
                "pdb": pdb,
                "n_tokens": meta_off["n_tokens"],
                "n_atoms": meta_off["n_atoms"],
                "is_prot_atom": feat_off["is_protein"].cpu().bool(),
                "is_rna_atom": feat_off["is_rna"].cpu().bool(),
                "atom_names": atom_names_list,
                "elec_weights": elec_weights_cpu,
                "asym_id": feat_off["asym_id"].cpu(),
                "entity_id": feat_off["entity_id"].cpu(),
                "sym_id": feat_off["sym_id"].cpu(),
                "residue_index": feat_off["residue_index"].cpu(),
                "restype": feat_off["restype"].cpu(),
                "atom_to_token_idx": feat_off["atom_to_token_idx"].cpu(),
                "ref_element": feat_off["ref_element"].cpu(),
                "arms": arms_coords,
            },
            coords_p,
        )
        t_entry = {
            "pdb": pdb, "manifest_idx": manifest_idx,
            "family": rec["family"], "role": rec["role"], "n_tokens": meta_off["n_tokens"],
            "blind_arms_sha256": sha256_file(coords_p),
            "target_wall_s": round(time.perf_counter() - t_p0, 2),
            "arms": arms_lock,
        }
        # Atomic per-target lock write (preserves prior targets even if a later target OOMs!)
        t_lock_tmp = tdir / "target_lock.json.tmp"
        t_lock_p = tdir / "target_lock.json"
        t_lock_tmp.write_text(json.dumps(t_entry, indent=2))
        os.replace(t_lock_tmp, t_lock_p)
        lock_summary["targets"][pdb] = t_entry
        del arms_coords, off_ss_cpu, off_zz_cpu
        gc.collect()
        torch.cuda.empty_cache()

    lock_summary["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
    lock_p = out_dir / "phase5_card1_blind_lock.json"
    lock_p.write_text(json.dumps(lock_summary, indent=2))
    print(f"\n[PHASE 5 CARD 1 BLIND LOCKED] wall={lock_summary['total_wall_s']}s sha={sha256_file(lock_p)} -> {lock_p}", flush=True)


if __name__ == "__main__":
    main()
