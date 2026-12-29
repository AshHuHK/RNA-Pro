#!/usr/bin/env python3
"""Strict FP32 Paired Evaluation for T003 (`T003-2Lever-ZG` vs `T003-3Lever-FG`) on Inner-Val v2 (32) or D=2025H2 (23).

Includes ALL audited evaluation contracts:
  - True pre-merge per-chain RNA MSA depth & fail-closed dual O3'-P summary (`cov1622` + legacy).
  - Zero GT label reads during Stage 1 inference (`include_gt_labels=False`).
  - Clean Multi-Chain V4 RFMcoFold 2D (`mode="inner_oof_eval"` on Inner-Val v2; `mode="dev_eval"` on D=2025H2).
  - Pre-retrieval excluded-73 clean RNA templates (`inner_val_v2`) / strict cutoff (`d2025h2`), with optional `--include_high 1`.
  - Exact `MSADrawTape` + `DiffusionTape` deterministic FP32 (`TF32=False`, `C10/S5/200`) pairing!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_ROOT = ROOT / "work_nodeB/T001_highcap_msa_rfm"
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
T003_DIR = Path(__file__).resolve().parent
for _p in (str(T003_DIR), str(T002_DIR), str(V2 / "dev_post_waveB"), str(T001_ROOT / "code"), str(V2 / "eval"), str(V1 / "v1_eval"), str(V2 / "core"), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from eval_v2_2025h2 import _file_sha256, _move_to_dev  # noqa: E402
from fix_eval_rna_msa_and_dual_o3p import summarize_dual_o3p  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_assembly_dataset import RT  # noqa: E402
from t001_dataset import T001RFMPriorProvider, extract_o3p_covalent_and_legacy  # noqa: E402
from t003_dataset import T003BioassemblyFeaturizer  # noqa: E402
from t003_model import T003Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_bridge import V2TemplatePolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset", type=str, default="inner_val_v2", choices=["inner_val_v2", "d2025h2"])
    ap.add_argument("--zero_geom", type=int, default=0, choices=[0, 1])
    ap.add_argument("--enable_rna_tpl", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--include_high", type=int, default=0, choices=[0, 1])
    ap.add_argument("--enable_rna_msa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--only_pdbs", type=str, default="")
    ap.add_argument("--out_dir", type=Path, default=T003_DIR / "eval")
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    args = ap.parse_args()

    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "inner_val_v2":
        panel_path = T001_ROOT / "data_prep/inner_abc_v2/inner_val_v2.jsonl"
        rna_msa_idx = T001_ROOT / "data_prep/rt_rna_msa_whitelist_index_nodeB.json"
        rna_msa_dir = RT / "rna_msa/msas"
        rna_tpl_cache = T002_DIR / "rna_tpl_inner_clean/cache"
        banned_path = T002_DIR / "banned_template_pdbs_t002_inner.json"
        forbidden_sources = json.loads((T001_ROOT / "data_prep/inner_abc_v2/inner_excluded_all_v2.json").read_text())
        rfm_mode = "inner_oof_eval"
        tape_prefix = "INNERVALV2"
    else:
        panel_path = V1 / "manifests/dev_2025h2_panel.jsonl"
        rna_msa_idx = V2 / "dev_post_waveB/d2025h2_rna_msa/rna_sequence_to_pdb_chains.json"
        rna_msa_dir = V2 / "dev_post_waveB/d2025h2_rna_msa/msas"
        rna_tpl_cache = V2 / "rna_tpl/cache"
        banned_path = V1 / "manifests/banned_template_pdbs_250630.json"
        forbidden_sources = json.loads(banned_path.read_text())
        rfm_mode = "dev_eval"
        tape_prefix = "D2025H2"

    panel = [json.loads(l) for l in panel_path.open() if l.strip()]
    if args.only_pdbs.strip():
        allow = {x.strip().lower() for x in args.only_pdbs.split(",") if x.strip()}
        panel = [r for r in panel if r["pdb_id"].lower() in allow]

    rfm_provider = T001RFMPriorProvider(mode=rfm_mode) if args.enable_rfm else None
    banned = json.loads(banned_path.read_text())
    tpl_policy = V2TemplatePolicy(
        training=False,
        include_high=bool(args.include_high),
        keep=4,
        drop=0.0,
        occlusion=0.0,
        zero_geom_control=bool(args.zero_geom),
    )
    featurizer = T003BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        rna_tpl_cache_root=rna_tpl_cache,
        rna_tpl_policy=tpl_policy,
        banned_template_pdbs=banned,
        forbidden_source_pdbs=forbidden_sources,
        rna_msa_index_json=rna_msa_idx if args.enable_rna_msa else None,
        rna_msa_raw_dir=rna_msa_dir if args.enable_rna_msa else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=bool(args.enable_rna_msa),
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
    )

    host, cfg, host_sha = load_frozen_protenix_host(
        "protenix_base_20250630_v1.0.0", device, n_cycle=args.n_cycle, n_sample=args.n_sample, n_step=args.n_step
    )
    cfg.use_msa = True
    cfg.use_rna_msa = bool(args.enable_rna_msa)
    cfg.use_template = True

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_ext = ck.get("extra", {})
    if "zero_geom" in ck_ext and bool(args.zero_geom) != bool(ck_ext["zero_geom"]):
        raise ValueError(f"Checkpoint arm mismatch: ckpt zero_geom={ck_ext['zero_geom']} vs --zero_geom {args.zero_geom}")
    model = T003Model(host, init_zero_u=bool(ck.get("init_zero_u", True)), prediff_blocks=int(ck.get("prediff_blocks", 2)))
    assert ck["frozen_sha256"] == model.frozen_sha256, "Frozen host SHA mismatch!"
    model.load_trainable_state_dict(ck["ema"])
    model.set_eval_mode()

    schedule = host.inference_noise_scheduler(N_step=args.n_step, device=device, dtype=torch.float32)
    records_out: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, rec in enumerate(panel, 1):
            pdb = rec["pdb_id"].lower()
            t0 = time.perf_counter()
            bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
            samp_inf = featurizer.build_sample(
                bio, domain=rec["domain"], slot_seed_tag=f"eval|{pdb}",
                crop_size=10000, full_max_tokens=10000, training=False,
                rnp_interface_safe_crop=False, force_rna_msa=bool(args.enable_rna_msa),
                include_gt_labels=False, enable_rna_tpl=bool(args.enable_rna_tpl),
            )
            ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(samp_inf["input_feature_dict"], device)))
            c2d = samp_inf["cond_2d"]
            cond_dev = {
                "rfm_pair": c2d["rfm_pair"].to(device) if c2d["rfm_pair"] is not None else None,
                "rfm_valid": c2d["rfm_valid"].to(device) if c2d["rfm_valid"] is not None else None,
                "rna_2d_available": bool(c2d["rna_2d_available"]),
            }
            L = len(ifd["token_index"])
            rna_tok = extract_rna_token_mask(ifd, L)
            rep = ifd["distogram_rep_atom_mask"].bool()
            prot_tok = ifd["is_protein"].bool()[rep]
            chain = ifd["asym_id"]
            has_prot_ctx = bool(prot_tok.any().item())

            key = f"{tape_prefix}|{pdb}|FULL"
            mc = host.msa_module.msa_configs
            msa_tape = MSADrawTape(len(ifd["msa"]), args.n_cycle, key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
            diff_tape = DiffusionTape(args.n_sample, len(ifd["ref_pos"]), args.n_step, f"{tape_prefix}|{pdb}")
            chunk_sz = 128 if L > 640 else None

            with torch.autocast(device_type="cuda", enabled=False):
                ctx = model.encode_2d(rna_tok, chain, has_protein_context=has_prot_ctx, cond=cond_dev)
                s_in, s_star, z_st = model.forward_trunk(
                    ifd, ctx, n_cycle=args.n_cycle, train_grad=False, use_bf16_trunk=False,
                    depth_feat=samp_inf["depth_feat"], msa_tape=msa_tape, chunk_size=chunk_sz, record_tpl_stats=True,
                )
                z_diff = model.refine_pair(z_st, rna_tok, ctx)
                pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
                p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                    ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                    ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                    atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                    pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
                )
                xyz = sample_diffusion_taped(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape)
                contact = conf.compute_contact_prob(
                    distogram_logits=host.distogram_head(z_diff),
                    **conf.get_bin_params(cfg.loss.distogram),
                )
                pl, pa, pd, _ = host.run_confidence_head(
                    input_feature_dict=ifd, s_inputs=s_in.float(), s_trunk=s_star, z_trunk=z_diff,
                    pair_mask=None, x_pred_coords=xyz, triangle_multiplicative="torch", triangle_attention="torch",
                    inplace_safe=False, chunk_size=chunk_sz,
                )
                summaries, _ = conf.compute_full_data_and_summary(
                    configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact,
                    token_asym_id=chain, token_has_frame=ifd["has_frame"], atom_coordinate=xyz,
                    atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
                    N_recycle=args.n_cycle, interested_atom_mask=None, return_full_data=False,
                    mol_id=None, elements_one_hot=None,
                )

            xyz_np = xyz.detach().cpu().numpy()
            ranking_scores = [float(summaries[s_i]["ranking_score"]) for s_i in range(args.n_sample)]
            top1_i = int(np.argmax(ranking_scores))

            # STAGE 2: Post-hoc scoring against GT labels
            o3p_info = extract_o3p_covalent_and_legacy(bio["token_array"], bio["atom_array"], training=False)
            gt_c_np = bio["atom_array"].coord.astype(np.float32)
            gt_m_np = bio["atom_array"].is_resolved.astype(bool)
            is_rna_np = samp_inf["input_feature_dict"]["is_rna"].numpy().astype(bool)
            is_prot_np = samp_inf["input_feature_dict"]["is_protein"].numpy().astype(bool)
            is_nuc_np = is_rna_np | samp_inf["input_feature_dict"]["is_dna"].numpy().astype(bool)
            a2t_np = samp_inf["input_feature_dict"]["atom_to_token_idx"].numpy()
            ch_np = samp_inf["input_feature_dict"]["asym_id"].numpy()[a2t_np]
            o3p_old = o3p_info["legacy_o3p_pairs"].numpy()
            o3p_cov = o3p_info["covalent_o3p_pairs"].numpy()
            c1_idx = np.asarray(o3p_info["atom_indices"]["C1p"], dtype=np.int64)
            c1_valid = c1_idx[(c1_idx >= 0) & gt_m_np[np.maximum(c1_idx, 0)]]

            sample_metrics = []
            for s_i in range(args.n_sample):
                pr = xyz_np[s_i]
                dom_l = _compute_lddt_domains(pr, gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
                gm_old = _clash_and_o3p(pr, gt_m_np, a2t_np, ch_np, o3p_old)
                gm_cov = _clash_and_o3p(pr, gt_m_np, a2t_np, ch_np, o3p_cov)
                rmsd_c1 = _kabsch_rmsd(pr[c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
                sample_metrics.append({
                    "ranking_score": ranking_scores[s_i],
                    "rna_c1_rmsd": rmsd_c1,
                    **dom_l,
                    **gm_old,
                    "o3p_bad_frac_cov1622": gm_cov["o3p_bad_frac"],
                })

            mean5 = {
                mk: (
                    float(np.mean([x[mk] for x in sample_metrics if x[mk] is not None and np.isfinite(x[mk])]))
                    if any(x[mk] is not None and np.isfinite(x[mk]) for x in sample_metrics)
                    else None
                )
                for mk in ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_bad_frac", "o3p_bad_frac_cov1622")
            }

            dt = time.perf_counter() - t0
            t1 = sample_metrics[top1_i]
            rec_out = {
                "pdb_id": pdb,
                "domain": rec["domain"],
                "block_g": rec.get("block_g", ""),
                "novel_vs_abc": rec.get("novel_vs_abc_block", rec.get("novel_vs_abc", False)),
                "n_tokens": int(L),
                "n_rna": int(rna_tok.sum().item()),
                "n_prot": int(prot_tok.sum().item()),
                "rna_msa_premerge_raw_nonq": int(samp_inf["rna_nonq_depth"]),
                "rfm_used": bool(ctx.get("has_2d", False)),
                "prior_source": str(c2d.get("prior_source", "none")),
                "g": round(float(ctx["g"].detach().item()), 4),
                "rna_tpl_meta": samp_inf["rna_tpl_meta"],
                "rna_tpl_stats": dict(model.rna_template_embedder.last_stats),
                "paired_mask_sha256": samp_inf["paired_mask_sha256"],
                "n_o3p_old": int(len(o3p_old)),
                "n_o3p_cov1622": int(len(o3p_cov)),
                "status": "ok",
                "seconds": round(dt, 2),
                "top1_idx": top1_i,
                "top1": t1,
                "mean5": mean5,
                "samples": sample_metrics,
            }
            records_out.append(rec_out)
            print(
                f"[{args.tag}] ({idx:2d}/{len(panel)}) {pdb} [{rec['domain']:3s} L={L:4d} msa={samp_inf['rna_nonq_depth']:4d} "
                f"rfm={int(rec_out['rfm_used'])} tpl={samp_inf['rna_tpl_meta']['slots_used']} rel={rec_out['rna_tpl_stats'].get('rel_rms',0):.3f}] "
                f"Top1 rna={t1['rna_lddt']:.3f} prot={(t1['prot_lddt'] or 0.0):.3f} if={(t1['iface_lddt'] or 0.0):.3f} "
                f"rmsd={(t1['rna_c1_rmsd'] or 0.0):.2f}A o3p1622={(t1['o3p_bad_frac_cov1622'] or 0.0):.4f} ({dt:.1f}s)",
                flush=True,
            )

    if rfm_provider is not None:
        assert rfm_provider.forbidden_rfm_reads == 0 and rfm_provider.verification_failures == 0

    payload = {
        "version": "t003_eval_v1",
        "tag": args.tag,
        "dataset": args.dataset,
        "host_sha": host_sha,
        "panel_sha256": _file_sha256(panel_path),
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _file_sha256(args.ckpt),
        "zero_geom": bool(args.zero_geom),
        "enable_rna_tpl": bool(args.enable_rna_tpl),
        "enable_rfm": bool(args.enable_rfm),
        "include_high": bool(args.include_high),
        "enable_rna_msa": bool(args.enable_rna_msa),
        "n_cycle": args.n_cycle,
        "n_sample": args.n_sample,
        "n_step": args.n_step,
        "records": records_out,
        "summary": summarize_dual_o3p(records_out),
    }
    out_p = args.out_dir / f"{args.tag}_eval.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[{args.tag}] SAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
