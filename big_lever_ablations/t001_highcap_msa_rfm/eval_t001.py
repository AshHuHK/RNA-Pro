#!/usr/bin/env python3
"""Strict Two-Stage Zero-Leakage FP32 Evaluator (`infer` -> `score`) for T001 (`Inner-ABC` & `D=2025H2`).

Satisfies 100% of B-Codex #2 §2.4 hard evaluation gates:
  - Stage 1 (`--stage infer`):
      * Strict FP32 (`TF32=False`, deterministic Math SDPA), paired `MSADrawTape` & `DiffusionTape`,
        identical `n_cycle=10`, `n_sample=5`, `n_step=200`.
      * NEVER touches `gt_coords`, `gt_atom_mask`, `is_resolved`, or `valid_o3p_pairs`!
      * Uses native frozen `ConfidenceHead` for `ranking_score` and `top1_idx`.
      * Freezes every target's predicted coordinates `[n_sample, N_atom, 3]`, `ranking_scores`, `top1_idx`,
        `msa_input_sha256`, `rna_nonq_depth`, `prior_source`, and tape hashes into `predictions/{tag}/`!
  - Stage 2 (`--stage score`):
      * Independent scorer reading ONLY frozen `predictions/{tag}/` + panel ground truth.
      * Verifies completeness, finite coords, SHA integrity, and computes:
          - `complex_lddt`, `rna_lddt`, `prot_lddt`, `iface_lddt`, `rna_c1_rmsd`, `clash_lt2_per_atom`
          - BOTH `o3p_legacy` (`1,613` on D) AND `o3p_covalent` (`1,622` on D) — micro bad/total AND macro!
          - Top-1, Mean-5, and Oracle-5 stratified by Domain & Old/Novel!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
DATA_PREP = T001_ROOT / "data_prep"
CODE_DIR = T001_ROOT / "code"
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
D_MSA_DIR = V2 / "dev_post_waveB/d2025h2_rna_msa"

for _p in (str(CODE_DIR), str(V1 / "v1_core"), str(V1 / "v1_eval"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, T001RFMPriorProvider, extract_o3p_covalent_and_legacy  # noqa: E402
from t001_model import T001Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _file_sha256(p: Optional[Path]) -> Optional[str]:
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _o3p_stats(pred: np.ndarray, pairs: np.ndarray) -> Dict[str, Any]:
    n = int(len(pairs))
    if n == 0:
        return {"n_bonds": 0, "n_bad": 0, "bad_frac": None}
    d = np.linalg.norm(pred[pairs[:, 0]] - pred[pairs[:, 1]], axis=1)
    bad = int(((d < 1.45) | (d > 1.78)).sum())
    return {"n_bonds": n, "n_bad": bad, "bad_frac": float(bad / n)}


def stage_infer(args: argparse.Namespace) -> None:
    """Stage 1: Zero-GT-access deterministic FP32 inference & confidence ranking."""
    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device("cuda:0")
    pred_dir = args.out_dir / "predictions" / args.tag
    pred_dir.mkdir(parents=True, exist_ok=True)

    panel = [json.loads(l) for l in args.panel.open() if l.strip()]
    # Safety: NEVER allow E=2026!
    for r in panel:
        assert str(r.get("release_date", "")) < "2026-01-01", f"CRITICAL E=2026 VIOLATION: {r['pdb_id']} {r.get('release_date')}"

    banned = json.loads(args.banned_pdbs.read_text())
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt is not None else None
    use_rfm = bool(ck.get("use_rfm_branch", False)) if ck is not None else False

    rna_msa_on = args.rna_msa_mode == "on"
    if args.panel_kind == "d2025h2":
        rna_idx = D_MSA_DIR / "rna_sequence_to_pdb_chains.json"
        rna_dir = D_MSA_DIR / "msas"
        rfm_mode = "dev_eval"
        tape_prefix = "D2025H2"
    else:
        rna_idx = DATA_PREP / "rt_rna_msa_whitelist_index_nodeB.json"
        rna_dir = RT / "rna_msa/msas"
        rfm_mode = "inner_oof_eval"
        tape_prefix = "INNER_ABC_V2"

    rfm_provider = T001RFMPriorProvider(mode=rfm_mode) if use_rfm else None
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        rna_msa_index_json=rna_idx if rna_msa_on else None,
        rna_msa_raw_dir=rna_dir if rna_msa_on else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=rna_msa_on,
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
    cfg.use_rna_msa = rna_msa_on
    cfg.use_template = True

    model = T001Model(host, use_rfm_branch=use_rfm, prediff_blocks=int(ck.get("prediff_blocks", 2)) if ck else 2)
    if ck is not None:
        assert ck.get("frozen_sha256") == model.frozen_sha256, "Frozen host SHA mismatch on eval load!"
        model.load_trainable_state_dict(ck["ema"])
    model.set_eval_mode()

    schedule = host.inference_noise_scheduler(N_step=args.n_step, device=device, dtype=torch.float32)
    manifest_recs: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, rec in enumerate(panel, 1):
            pdb = rec["pdb_id"].lower()
            t0 = time.perf_counter()
            bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
            # CRITICAL ZERO-LEAKAGE: include_gt_labels=False so GT coords/masks/O3P are NEVER read!
            samp = featurizer.build_sample(
                bio,
                domain=rec["domain"],
                slot_seed_tag=f"eval|{pdb}",
                crop_size=10000,
                full_max_tokens=10000,
                training=False,
                rnp_interface_safe_crop=False,
                force_rna_msa=rna_msa_on,
                include_gt_labels=False,
            )
            ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(samp["input_feature_dict"], device)))
            L = len(ifd["token_index"])
            rna_tok = extract_rna_token_mask(ifd, L)
            chain = ifd["asym_id"]

            msa_key = f"{tape_prefix}|{pdb}|RNA_MSA_{args.rna_msa_mode.upper()}"
            diff_key = f"{tape_prefix}|{pdb}"
            mc = host.msa_module.msa_configs
            msa_tape = MSADrawTape(len(ifd["msa"]), args.n_cycle, msa_key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
            diff_tape = DiffusionTape(args.n_sample, len(ifd["ref_pos"]), args.n_step, diff_key)
            chunk_sz = 128 if L > 640 else None

            cond = {
                "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device) if samp["cond_2d"]["rfm_pair"] is not None else None,
                "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device) if samp["cond_2d"]["rfm_valid"] is not None else None,
                "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
            }

            with torch.autocast(device_type="cuda", enabled=False):
                ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond=cond)
                s_in, s_star, z_st = model.forward_trunk(
                    ifd, ctx, n_cycle=args.n_cycle, train_grad=False, use_bf16_trunk=False,
                    depth_feat=samp["depth_feat"], msa_tape=msa_tape, chunk_size=chunk_sz,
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

            xyz_np = xyz.cpu().float().numpy()
            assert np.isfinite(xyz_np).all(), f"Non-finite predicted coords on {pdb}!"
            rscores = [float(summaries[s_i]["ranking_score"]) for s_i in range(args.n_sample)]
            assert all(np.isfinite(rscores)), f"Non-finite ranking_score on {pdb}!"
            top1_idx = int(np.argmax(rscores))

            npz_p = pred_dir / f"{pdb}.npz"
            np.savez_compressed(npz_p, pred_coords=xyz_np, ranking_scores=np.asarray(rscores, dtype=np.float64))
            npz_sha = _file_sha256(npz_p)

            dt = round(time.perf_counter() - t0, 1)
            manifest_recs.append({
                "pdb_id": pdb,
                "domain": rec["domain"],
                "block_g": rec["block_g"],
                "novel_vs_abc": bool(rec.get("novel_vs_abc_block", True)),
                "n_tokens": int(L),
                "n_atoms": int(xyz_np.shape[1]),
                "rna_msa_mode": args.rna_msa_mode,
                "rna_nonq_depth": int(samp["rna_nonq_depth"]),
                "depth_feat": round(float(samp["depth_feat"]), 5),
                "msa_rows": int(ifd["msa"].shape[0]),
                "input_sha256": samp["input_sha256"],
                "msa_tape_key": msa_key,
                "diff_tape_key": diff_key,
                "prior_source": samp["cond_2d"].get("prior_source", "none"),
                "rfm_used": bool(ctx.get("has_2d", False)),
                "ranking_scores": rscores,
                "top1_idx": top1_idx,
                "pred_npz": str(npz_p),
                "pred_npz_sha256": npz_sha,
                "seconds": dt,
            })
            print(
                f"[INFER {args.tag}] ({idx:2d}/{len(panel)}) {pdb} [{rec['domain']:3s} L={L:4d}] "
                f"msa_nonq={samp['rna_nonq_depth']:5d} prior={samp['cond_2d'].get('prior_source','none'):24s} "
                f"top1={top1_idx} rk={rscores[top1_idx]:.3f} ({dt:.1f}s)",
                flush=True,
            )
            torch.cuda.empty_cache()

    pred_man = {
        "version": "t001_eval_infer_v1",
        "tag": args.tag,
        "panel_kind": args.panel_kind,
        "panel_path": str(args.panel),
        "panel_sha256": _file_sha256(args.panel),
        "host_sha": host_sha,
        "ckpt": str(args.ckpt) if args.ckpt else None,
        "ckpt_sha256": _file_sha256(args.ckpt),
        "ckpt_step": int(ck["step"]) if ck else 0,
        "use_rfm_branch": use_rfm,
        "rna_msa_mode": args.rna_msa_mode,
        "n_cycle": int(args.n_cycle),
        "n_sample": int(args.n_sample),
        "n_step": int(args.n_step),
        "gt_touched": False,
        "records": manifest_recs,
    }
    man_p = pred_dir / "infer_manifest.json"
    man_p.write_text(json.dumps(pred_man, indent=2) + "\n")
    print(f"[INFER {args.tag}] FROZEN -> {man_p} (n={len(manifest_recs)}, gt_touched=False)", flush=True)


def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = (
        "complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd",
        "clash_lt2_per_atom", "o3p_legacy_bad_frac", "o3p_covalent_bad_frac",
    )

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "top1": None, "mean5": None, "oracle5": None, "o3p_micro": None}
        out: Dict[str, Any] = {"n": len(sub)}
        for kind in ("top1", "mean5"):
            d: Dict[str, Optional[float]] = {}
            for m in metrics:
                vals = [float(r[kind][m]) for r in sub if r.get(kind, {}).get(m) is not None and np.isfinite(r[kind][m])]
                d[m] = round(float(np.mean(vals)), 5) if vals else None
            out[kind] = d
        od: Dict[str, Optional[float]] = {}
        for m in metrics:
            bests = []
            for r in sub:
                vs = [float(s[m]) for s in r["samples"] if s.get(m) is not None and np.isfinite(s[m])]
                if vs:
                    bests.append(min(vs) if ("rmsd" in m or "clash" in m or "o3p" in m) else max(vs))
            od[m] = round(float(np.mean(bests)), 5) if bests else None
        out["oracle5"] = od

        # Micro O3'-P bad/total for BOTH legacy and covalent denominators (Top-1 and all-5)!
        micro: Dict[str, Any] = {}
        for denom in ("legacy", "covalent"):
            t1_bad = sum(int(r["top1"][f"o3p_{denom}_n_bad"]) for r in sub)
            t1_tot = sum(int(r["top1"][f"o3p_{denom}_n_bonds"]) for r in sub)
            a5_bad = sum(int(s[f"o3p_{denom}_n_bad"]) for r in sub for s in r["samples"])
            a5_tot = sum(int(s[f"o3p_{denom}_n_bonds"]) for r in sub for s in r["samples"])
            micro[denom] = {
                "top1_bad": t1_bad, "top1_total": t1_tot,
                "top1_frac": round(t1_bad / t1_tot, 6) if t1_tot > 0 else None,
                "all5_bad": a5_bad, "all5_total": a5_tot,
                "all5_frac": round(a5_bad / a5_tot, 6) if a5_tot > 0 else None,
            }
        out["o3p_micro"] = micro
        return out

    rna = [r for r in records if r["domain"] == "RNA"]
    rnp = [r for r in records if r["domain"] == "RNP"]
    return {
        "n_total": len(records),
        "ALL": _agg(records),
        "RNA_all": _agg(rna),
        "RNA_old": _agg([r for r in rna if not r.get("novel_vs_abc")]),
        "RNA_novel": _agg([r for r in rna if r.get("novel_vs_abc")]),
        "RNP_all": _agg(rnp),
        "RNP_old": _agg([r for r in rnp if not r.get("novel_vs_abc")]),
        "RNP_novel": _agg([r for r in rnp if r.get("novel_vs_abc")]),
    }


def stage_score(args: argparse.Namespace) -> None:
    """Stage 2: Independent ground-truth scorer reading ONLY frozen Stage 1 predictions."""
    pred_dir = args.out_dir / "predictions" / args.tag
    man_p = pred_dir / "infer_manifest.json"
    pred_man = json.loads(man_p.read_text())
    panel = [json.loads(l) for l in Path(pred_man["panel_path"]).open() if l.strip()]
    assert _file_sha256(Path(pred_man["panel_path"])) == pred_man["panel_sha256"], "Panel SHA drift!"
    panel_by_pdb = {r["pdb_id"].lower(): r for r in panel}
    assert len(pred_man["records"]) == len(panel), f"Incomplete predictions: {len(pred_man['records'])} != {len(panel)}"

    # Minimal label-only featurizer (never alters frozen predictions/rankings!)
    from p2_assembly_dataset import Featurizer, Phase2BioassemblyFeaturizer

    scored_recs: List[Dict[str, Any]] = []
    for rec in pred_man["records"]:
        pdb = rec["pdb_id"]
        pr = panel_by_pdb[pdb]
        npz_p = Path(rec["pred_npz"])
        assert _file_sha256(npz_p) == rec["pred_npz_sha256"], f"Prediction SHA drift on {pdb}!"
        with np.load(npz_p, allow_pickle=False) as z:
            xyz_np = z["pred_coords"].astype(np.float32)
            rscores = z["ranking_scores"].astype(np.float64).tolist()
        assert np.isfinite(xyz_np).all()
        assert int(np.argmax(rscores)) == int(rec["top1_idx"])

        bio = Phase2BioassemblyFeaturizer.load_bioassembly(Path(pr["bioassembly_pkl"]))
        ta, aa = bio["token_array"], bio["atom_array"]
        feat = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt = feat.get_all_input_features()
        labels = feat.get_labels()
        o3p_info = extract_o3p_covalent_and_legacy(ta, aa, training=False)

        def _np(x):
            return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

        gt_c_np = _np(labels["coordinate"]).astype(np.float32)
        gt_m_np = _np(labels["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna_np = _np(ifd_gt["is_rna"]).astype(bool)
        is_prot_np = _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
        a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
        leg_o3p = o3p_info["legacy_o3p_pairs"].numpy()
        cov_o3p = o3p_info["covalent_o3p_pairs"].numpy()
        c1_idx = np.asarray(o3p_info["atom_indices"]["C1p"], dtype=np.int64)
        c1_valid = c1_idx[(c1_idx >= 0) & gt_m_np[np.maximum(c1_idx, 0)]]

        assert xyz_np.shape[1] == gt_c_np.shape[0], f"Atom count mismatch on {pdb}: {xyz_np.shape[1]} != {gt_c_np.shape[0]}"

        sample_metrics = []
        for s_i in range(xyz_np.shape[0]):
            dm = _compute_lddt_domains(xyz_np[s_i], gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
            gm = _clash_and_o3p(xyz_np[s_i], gt_m_np, a2t_np, ch_np, leg_o3p)
            ol = _o3p_stats(xyz_np[s_i], leg_o3p)
            oc = _o3p_stats(xyz_np[s_i], cov_o3p)
            rmsd = _kabsch_rmsd(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
            sample_metrics.append({
                "ranking_score": float(rscores[s_i]),
                "rna_c1_rmsd": rmsd,
                **dm,
                "clash_lt2_per_atom": gm["clash_lt2_per_atom"],
                "o3p_legacy_bad_frac": ol["bad_frac"],
                "o3p_legacy_n_bad": ol["n_bad"],
                "o3p_legacy_n_bonds": ol["n_bonds"],
                "o3p_covalent_bad_frac": oc["bad_frac"],
                "o3p_covalent_n_bad": oc["n_bad"],
                "o3p_covalent_n_bonds": oc["n_bonds"],
            })

        top1_i = int(rec["top1_idx"])
        top1 = sample_metrics[top1_i]
        mkeys = (
            "complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd",
            "clash_lt2_per_atom", "o3p_legacy_bad_frac", "o3p_covalent_bad_frac",
        )
        mean5 = {
            k: (float(np.mean([x[k] for x in sample_metrics if x[k] is not None and np.isfinite(x[k])]))
                if any(x[k] is not None and np.isfinite(x[k]) for x in sample_metrics) else None)
            for k in mkeys
        }
        scored_recs.append({
            **rec,
            "top1": top1,
            "mean5": mean5,
            "samples": sample_metrics,
        })

    summary = _summarize(scored_recs)
    payload = {
        "version": "t001_eval_scored_v1",
        "infer_manifest_sha256": _file_sha256(man_p),
        **{k: v for k, v in pred_man.items() if k != "records"},
        "summary": summary,
        "records": scored_recs,
    }
    out_p = args.out_dir / f"{args.tag}_eval.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[SCORE {args.tag}] SAVED -> {out_p}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["infer", "score", "both"], default="both")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--panel_kind", choices=["inner_abc", "d2025h2"], required=True)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--rna_msa_mode", choices=["on", "off"], required=True)
    ap.add_argument("--banned_pdbs", type=Path, default=V1 / "manifests/banned_template_pdbs_250630.json")
    ap.add_argument("--out_dir", type=Path, default=T001_ROOT / "eval")
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    args = ap.parse_args()

    if args.panel is None:
        args.panel = (
            V1 / "manifests/dev_2025h2_panel.jsonl"
            if args.panel_kind == "d2025h2"
            else DATA_PREP / "inner_abc_v2/inner_val_v2.jsonl"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("infer", "both"):
        stage_infer(args)
    if args.stage in ("score", "both"):
        stage_score(args)


if __name__ == "__main__":
    main()
