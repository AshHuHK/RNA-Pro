#!/usr/bin/env python3
"""Unified Two-Stage Zero-Leakage FP32 Evaluator (`infer` -> `score`) for RNA-Pro V3 on `f0_dev_screen.jsonl`.

Supports RAW V1-0630, `1a-Ctrl`, `1a-V2A`, and `1a-V2A + RibonanzaNet2` (`UnifiedRNAProV3Model` `ema_eval.pt`):
  - Pins `Protenix_v3` FIRST on `sys.path` and asserts RAW host SHA `e850a6b1...`.
  - Enforces 1,692-PDB template ban (`5c735cfe...`) + `selected_templates[*]["pdb"]` audit + date cutoff 2025-06-30.
  - Strict FP32 (`TF32=False`, deterministic Math SDPA), paired `MSADrawTape` & `DiffusionTape`,
    `n_cycle=10`, `n_sample=5`, `n_step=200`.
  - Memory-safe for long `L > 2000` complexes (`7u5d`, `7u5e` in `f0`): `chunk_size=4`, `draw_bs=1` on `L > 2000`.
  - Supports multi-GPU target sharding (`--shard_idx`, `--num_shards`) and `--max_tokens` filtering.
  - Strict Stage 1 (`--stage infer`, `include_gt_labels=False`) -> Stage 2 (`--stage score`) separation.
  - NEVER touches `E=2026` (hard date assertion `< 2026-01-01`).
"""
from __future__ import annotations

import os
import sys

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
SHARED = HUB / "shared_code"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
INNER_V3 = ROOT_LEGACY / "work_node4090_rnapro_v2/inner_val_v3"

for _p in (str(SHARED), str(HUB / "nodeA/code"), str(T001_CODE), str(V1 / "v1_core"), str(V1 / "v1_eval"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402
from rnet2_branch import RNet2CacheProvider  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from train_rnapro_v3_ddp import EXPECTED_BAN1692_SHA, EXPECTED_HOST_SHA, GLOBAL_CUTOFF_DATE, audit_template_records  # noqa: E402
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
    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device(args.device)
    pred_dir = args.out_dir / "predictions" / args.tag
    pred_dir.mkdir(parents=True, exist_ok=True)

    panel = [json.loads(l) for l in args.panel.open("r", encoding="utf-8") if l.strip()]
    for r in panel:
        assert str(r.get("release_date", "")) < "2026-01-01", f"E=2026 VIOLATION: {r['pdb_id']}"
    if args.max_tokens > 0:
        panel = [r for r in panel if int(r["n_tokens"]) <= int(args.max_tokens)]
    # Sort descending by length and round-robin shard so GPUs balance cleanly
    panel_sorted = sorted(panel, key=lambda r: (-int(r["n_tokens"]), str(r["pdb_id"]).lower()))
    my_panel = [r for i, r in enumerate(panel_sorted) if i % int(args.num_shards) == int(args.shard_idx)]

    ban_list, ban_sha = pworker.load_ban_1692()
    assert ban_sha == EXPECTED_BAN1692_SHA
    ban_set = set(ban_list)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False) if args.ckpt is not None else None
    if ck is not None:
        ccfg = ck["contract"]["config"]
        use_rfm = bool(ccfg["use_rfm"])
        use_rnet2 = bool(ccfg["use_rnet2"])
    else:
        use_rfm = False
        use_rnet2 = False

    rfm_provider = (
        RFMv3PriorProvider(
            mode="eval_train_full",
            oof_manifest_json=args.rfm_v3_manifest,
            routes_tsv=args.routes_tsv,
            verified_asm_json=args.rfm_v3_asm_json,
        )
        if use_rfm
        else None
    )
    rnet2_provider = RNet2CacheProvider(args.rnet2_cache_dir) if use_rnet2 else None

    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=ban_list,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        rna_msa_drop_prob=1.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=GLOBAL_CUTOFF_DATE,
    )

    host, cfg, host_sha = load_frozen_protenix_host(
        "protenix_base_20250630_v1.0.0", device, n_cycle=args.n_cycle, n_sample=args.n_sample, n_step=args.n_step
    )
    assert host_sha == EXPECTED_HOST_SHA
    cfg.use_msa = True
    cfg.use_rna_msa = False
    cfg.use_template = True

    model = UnifiedRNAProV3Model(host, use_rfm_branch=use_rfm, use_rnet2_branch=use_rnet2, prediff_blocks=2)
    if ck is not None:
        assert ck["frozen_sha256"] == model.frozen_sha256, "Frozen host SHA mismatch!"
        model.load_trainable_state_dict(ck["ema"])
    model.set_eval_mode()

    schedule = host.inference_noise_scheduler(N_step=args.n_step, device=device, dtype=torch.float32)

    with torch.no_grad():
        for idx, rec in enumerate(my_panel, 1):
            pdb = rec["pdb_id"].lower()
            meta_p = pred_dir / f"{pdb}.meta.json"
            npz_p = pred_dir / f"{pdb}.npz"
            if meta_p.is_file() and npz_p.is_file():
                continue
            t0 = time.perf_counter()
            bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
            samp = featurizer.build_sample(
                bio,
                domain=rec["domain"],
                slot_seed_tag=f"eval_v3|{pdb}",
                crop_size=10000,
                full_max_tokens=10000,
                training=False,
                rnp_interface_safe_crop=False,
                force_rna_msa=False,
                include_gt_labels=False,
            )
            taud = audit_template_records(featurizer.template_featurizer._last_strict_audit, pdb, ban_set)
            assert not taud["violations"], f"Eval template violation on {pdb}: {taud['violations']}"

            rnet2_dev = None
            rnet2_used = False
            if rnet2_provider is not None:
                rc_cpu = rnet2_provider.build_rnet2_cond(
                    bio,
                    domain=rec["domain"],
                    slot_seed_tag=f"eval_v3|{pdb}",
                    crop_size=10000,
                    full_max_tokens=10000,
                    training=False,
                    rnp_interface_safe_crop=False,
                    rnet2_drop_prob=0.0,
                )
                rnet2_used = bool(rc_cpu["has_rnet2"])
                rnet2_dev = {
                    "has_rnet2": rnet2_used,
                    "s_rnet": rc_cpu["s_rnet"].to(device) if rc_cpu["s_rnet"] is not None else None,
                    "z_rnet": rc_cpu["z_rnet"].to(device) if rc_cpu["z_rnet"] is not None else None,
                    "s_mask": rc_cpu["s_mask"].to(device),
                    "z_mask": rc_cpu["z_mask"].to(device),
                }

            ifd_raw = dict(samp["input_feature_dict"])
            ifd_raw.pop("bond_mask", None)  # Unused in eval, frees 9.8 GiB on L=4104!
            ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(ifd_raw, device)))
            L = len(ifd["token_index"])
            rna_tok = extract_rna_token_mask(ifd, L)
            chain = ifd["asym_id"]

            msa_key = f"RNAPRO_V3_F0|{pdb}|RNA_MSA_OFF"
            diff_key = f"RNAPRO_V3_F0|{pdb}"
            mc = host.msa_module.msa_configs
            msa_tape = MSADrawTape(len(ifd["msa"]), args.n_cycle, msa_key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
            diff_tape = DiffusionTape(args.n_sample, len(ifd["ref_pos"]), args.n_step, diff_key)
            chunk_sz = 4 if L > 2000 else (128 if L > 640 else None)

            cond = {
                "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device) if samp["cond_2d"]["rfm_pair"] is not None else None,
                "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device) if samp["cond_2d"]["rfm_valid"] is not None else None,
                "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
            }

            with torch.autocast(device_type="cuda", enabled=False):
                ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond=cond)
                s_in, s_star, z_st = model.forward_trunk(
                    ifd, ctx, n_cycle=args.n_cycle, train_grad=False, use_bf16_trunk=False,
                    depth_feat=0.0, msa_tape=msa_tape, chunk_size=chunk_sz, rnet2_cond=rnet2_dev,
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
            assert np.isfinite(xyz_np).all(), f"Non-finite coords on {pdb}"
            rscores = [float(summaries[s_i]["ranking_score"]) for s_i in range(args.n_sample)]
            top1_idx = int(np.argmax(rscores))
            np.savez_compressed(npz_p, pred_coords=xyz_np, ranking_scores=np.asarray(rscores, dtype=np.float64))
            npz_sha = _file_sha256(npz_p)
            dt = round(time.perf_counter() - t0, 1)
            meta_obj = {
                "pdb_id": pdb,
                "domain": rec["domain"],
                "comp_id": rec.get("inner_val_v3_comp_id", ""),
                "n_tokens": int(L),
                "n_atoms": int(xyz_np.shape[1]),
                "input_sha256": samp["input_sha256"],
                "prior_source": samp["cond_2d"].get("prior_source", "none"),
                "rfm_used": bool(ctx.get("has_2d", False)),
                "rnet2_used": rnet2_used,
                "tpl_selected": taud["selected_templates_verified"],
                "ranking_scores": rscores,
                "top1_idx": top1_idx,
                "pred_npz": str(npz_p),
                "pred_npz_sha256": npz_sha,
                "seconds": dt,
            }
            meta_p.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
            print(
                f"[EVAL {args.tag} s{args.shard_idx}] ({idx:2d}/{len(my_panel)}) {pdb} [{rec['domain']:5s} L={L:4d}] "
                f"rfm={int(meta_obj['rfm_used'])} rnet={int(rnet2_used)} rk={rscores[top1_idx]:.3f} ({dt:.1f}s)",
                flush=True,
            )
            torch.cuda.empty_cache()


def stage_score(args: argparse.Namespace) -> None:
    pred_dir = args.out_dir / "predictions" / args.tag
    panel = [json.loads(l) for l in args.panel.open("r", encoding="utf-8") if l.strip()]
    if args.max_tokens > 0:
        panel = [r for r in panel if int(r["n_tokens"]) <= int(args.max_tokens)]
    from p2_assembly_dataset import Featurizer, Phase2BioassemblyFeaturizer

    scored_recs: List[Dict[str, Any]] = []
    for pr in panel:
        pdb = pr["pdb_id"].lower()
        meta_p = pred_dir / f"{pdb}.meta.json"
        assert meta_p.is_file(), f"Missing prediction meta for {pdb}: {meta_p}"
        rec = json.loads(meta_p.read_text(encoding="utf-8"))
        npz_p = Path(rec["pred_npz"])
        assert _file_sha256(npz_p) == rec["pred_npz_sha256"], f"Prediction SHA drift on {pdb}"
        with np.load(npz_p, allow_pickle=False) as z:
            xyz_np = z["pred_coords"].astype(np.float32)
            rscores = z["ranking_scores"].astype(np.float64).tolist()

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
                "clash_gt_0005": bool(gm["clash_lt2_per_atom"] > 0.005),
                "o3p_legacy_bad_frac": ol["bad_frac"],
                "o3p_legacy_n_bad": ol["n_bad"],
                "o3p_legacy_n_bonds": ol["n_bonds"],
                "o3p_covalent_bad_frac": oc["bad_frac"],
                "o3p_covalent_n_bad": oc["n_bad"],
                "o3p_covalent_n_bonds": oc["n_bonds"],
            })

        top1 = sample_metrics[int(rec["top1_idx"])]
        mkeys = ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_covalent_bad_frac")
        mean5 = {
            k: (float(np.mean([x[k] for x in sample_metrics if x[k] is not None and np.isfinite(x[k])]))
                if any(x[k] is not None and np.isfinite(x[k]) for x in sample_metrics) else None)
            for k in mkeys
        }
        scored_recs.append({**rec, "top1": top1, "mean5": mean5, "samples": sample_metrics})

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        mkeys = ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_covalent_bad_frac")
        out: Dict[str, Any] = {"n": len(sub)}
        for kind in ("top1", "mean5"):
            out[kind] = {
                m: (round(float(np.mean([float(r[kind][m]) for r in sub if r[kind][m] is not None and np.isfinite(r[kind][m])])), 5)
                    if any(r[kind][m] is not None and np.isfinite(r[kind][m]) for r in sub) else None)
                for m in mkeys
            }
        out["top1"]["clash_gt_0005_frac"] = round(float(np.mean([float(r["top1"]["clash_gt_0005"]) for r in sub])), 5)
        out["all5_clash_gt_0005_frac"] = round(float(np.mean([float(s["clash_gt_0005"]) for r in sub for s in r["samples"]])), 5)
        od = {}
        for m in mkeys:
            bests = []
            for r in sub:
                vs = [float(s[m]) for s in r["samples"] if s[m] is not None and np.isfinite(s[m])]
                if vs:
                    bests.append(min(vs) if ("rmsd" in m or "clash" in m or "o3p" in m) else max(vs))
            od[m] = round(float(np.mean(bests)), 5) if bests else None
        out["oracle5"] = od
        t1_bad = sum(int(r["top1"]["o3p_covalent_n_bad"]) for r in sub)
        t1_tot = sum(int(r["top1"]["o3p_covalent_n_bonds"]) for r in sub)
        out["o3p_covalent_micro_top1"] = {"bad": t1_bad, "total": t1_tot, "frac": round(t1_bad / t1_tot, 6) if t1_tot else None}
        return out

    summary = {
        "tag": args.tag,
        "n_total": len(scored_recs),
        "ALL": _agg(scored_recs),
        "RNA": _agg([r for r in scored_recs if r["domain"] == "RNA"]),
        "RNP": _agg([r for r in scored_recs if r["domain"] == "RNP"]),
        "MIXED": _agg([r for r in scored_recs if r["domain"] == "MIXED"]),
    }
    out_p = args.out_dir / f"{args.tag}_eval.json"
    out_p.write_text(json.dumps({"summary": summary, "records": scored_recs}, indent=2) + "\n", encoding="utf-8")
    print(f"[SCORE {args.tag}] SAVED -> {out_p}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["infer", "score", "both"], default="both")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--panel", type=Path, default=INNER_V3 / "f0_dev_screen.jsonl")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--rfm_v3_manifest", type=Path, default=DEFAULT_OOF_MANIFEST)
    ap.add_argument("--routes_tsv", type=Path, default=DEFAULT_ROUTES_TSV)
    ap.add_argument("--rfm_v3_asm_json", type=Path, default=None)
    ap.add_argument("--rnet2_cache_dir", type=Path, default=HUB / "nodeA/rnet2_cache_w0_46")
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--max_tokens", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("infer", "both"):
        stage_infer(args)
    if args.stage in ("score", "both"):
        stage_score(args)


if __name__ == "__main__":
    main()
