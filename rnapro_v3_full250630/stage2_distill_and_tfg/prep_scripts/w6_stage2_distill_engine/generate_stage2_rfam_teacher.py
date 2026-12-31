#!/usr/bin/env python3
"""Stage-2 Strong-Teacher Distillation Engine (Track A: Rfam 15.0 Multi-Seed Teacher).

Production sharded generator supporting:
  - Future Stage-1 Flagship V3 `ema_eval.pt` (`--ckpt_path <path>`) OR Raw Protenix V1-0630 Step-0 wrapper (`--ckpt_path ""`)
  - Optional future 4-fold/Full `RFM-v4` 2D prior (`--rfm_v4_bindings <path>` or `none`)
  - S-only RibonanzaNet2 (`w4_pae_and_stage2_prep/rnet2_s_only`, ZERO `z`!) + genuine Rfam 15.0 seed A3M MSA
  - Multi-GPU / multi-node sharding (`--shard_id`, `--num_shards`)
  - Pre-repair native quality gates (`rna_mean_plddt`, cross-seed `pairwise_c1_lddt` & `pairwise_rna_tm`,
    `<2.0A` heavy clashes, `O3'-P`, `chiral_flips`, `SS_cons` 2D satisfaction)
  - Optional secondary `physics_repair_v3_pure` archive strictly separated under `derived_coords_pure/`
  - Exports Stage-2 DDP-ready `.pkl.gz` bioassemblies + `rfam_teacher_manifest.jsonl`!

Hard Scientific Red Lines:
  - Strictly Rfam 15.0 (`<=2025-06-30`); hard block against `Rfam 15.1`, `>2025-06-30`, and `banned_template_pdbs_250630.json`.
  - Hard length filter `30 <= L <= 1,500`.
  - FP32, `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`, Math SDPA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

W6_DIR = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine")
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))

import stage2_bioassembly_io as s2io  # noqa: E402
import eval_flagship_v3_j2 as base_ej2  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import physics_repair_v3_pure as pure_rep  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rna_tm_score  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from v3_tfg_core import check_fp32_deterministic, lock_fp32_deterministic  # noqa: E402


def compute_cross_seed_consistency(xyz_np: np.ndarray, c1_idx: np.ndarray) -> Dict[str, Any]:
    """Compute all-pairs cross-seed C1' lDDT and RNA TM-score across [S, N_atom, 3]."""
    S = int(xyz_np.shape[0])
    if S < 2:
        return {"n_pairs": 0, "pairwise_c1_lddt_mean": None, "pairwise_rna_tm_mean": None}
    lddts: List[float] = []
    tms: List[float] = []
    c1 = np.asarray(c1_idx, dtype=np.int64)
    for i in range(S):
        pi = xyz_np[i, c1, :]
        for j in range(i + 1, S):
            pj = xyz_np[j, c1, :]
            lddts.append(float(compute_c1_lddt(pi, pj)))
            tms.append(float(compute_rna_tm_score(pi, pj)))
    return {
        "n_pairs": len(lddts),
        "pairwise_c1_lddt_mean": round(float(np.mean(lddts)), 5),
        "pairwise_c1_lddt_min": round(float(np.min(lddts)), 5),
        "pairwise_rna_tm_mean": round(float(np.mean(tms)), 5),
        "pairwise_rna_tm_min": round(float(np.min(tms)), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Strong-Teacher Rfam 15.0 Distillation Generator")
    ap.add_argument("--rfam_jsonl", type=Path, default=s2io.W4_DIR / "rfam15_distill_3000.jsonl")
    ap.add_argument("--rfam_ss_jsonl", type=Path, default=s2io.W4_DIR / "rfam15_ss_cons.jsonl")
    ap.add_argument("--rfam_a3m_dir", type=Path, default=s2io.W4_DIR / "rfam15_a3m")
    ap.add_argument("--ckpt_path", type=str, default="", help="Stage-1 Flagship_V3 ema_eval.pt, or '' for Raw V1-0630 Step-0")
    ap.add_argument("--rfm_v4_bindings", type=str, default="none", help="Optional RFM-v4 Full bindings JSON, or 'none'")
    ap.add_argument("--rfam_acs", type=str, default="", help="Comma-separated subset of Rfam ACs (empty = all)")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=4)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--seed_prefix", type=str, default="W6_STAGE2_RFAM15_TEACHER")
    ap.add_argument("--run_pure_repair", type=int, default=1)
    ap.add_argument("--plddt_gate", type=float, default=70.0)
    ap.add_argument("--pairwise_lddt_gate", type=float, default=0.65)
    ap.add_argument("--out_dir", type=Path, default=s2io.W6_DIR / "rfam_teacher_smoke")
    args = ap.parse_args()

    assert 0 <= args.shard_id < args.num_shards
    lock_fp32_deterministic()
    check_fp32_deterministic()
    device = torch.device("cuda:0")

    s2io.assert_no_forbidden_source(str(args.rfam_jsonl), context="rfam_jsonl")
    s2io.assert_no_forbidden_source(str(args.rfam_a3m_dir), context="rfam_a3m_dir")
    banned_pdbs, ban_sha = s2io.load_banned_pdbs_250630()

    # Load Rfam 15.0 catalog & SS_cons
    rows = [json.loads(ln) for ln in args.rfam_jsonl.open("r", encoding="utf-8") if ln.strip()]
    ss_map: Dict[str, Dict[str, Any]] = {}
    if args.rfam_ss_jsonl.exists():
        for ln in args.rfam_ss_jsonl.open("r", encoding="utf-8"):
            if ln.strip():
                sr = json.loads(ln)
                ss_map[str(sr["rfam_ac"])] = sr

    if args.rfam_acs.strip():
        wanted = [x.strip() for x in args.rfam_acs.split(",") if x.strip()]
        by_ac = {str(r["rfam_ac"]): r for r in rows}
        selected = [by_ac[ac] for ac in wanted]
    else:
        selected = rows[args.shard_id :: args.num_shards]

    print(
        f"[RFAM-TEACHER] shard={args.shard_id}/{args.num_shards} n_targets={len(selected)} "
        f"ckpt={args.ckpt_path or 'RAW_V1_0630_STEP0'} rfm_v4={args.rfm_v4_bindings} "
        f"S={args.n_sample} cyc={args.n_cycle} step={args.n_step}",
        flush=True,
    )

    # Load Flagship V3 J2 model (supports future ema_eval.pt AND Raw V1-0630 Step-0 wrapper!)
    ckpt_arg = Path(args.ckpt_path) if args.ckpt_path.strip() else None
    model, cfg, model_meta = base_ej2.build_flagship_j2_model(
        ckpt_path=ckpt_arg,
        device=device,
        use_rfm=True,
        use_rnet2=True,
        prebuild_tbm=True,
        n_cycle=int(args.n_cycle),
        n_sample=int(args.n_sample),
        n_step=int(args.n_step),
    )
    cfg.enable_tf32 = False
    lock_fp32_deterministic()
    check_fp32_deterministic()
    rnet2_prov = s2io.Stage2MultiDirRNet2Provider()
    schedule = model.host.inference_noise_scheduler(N_step=int(args.n_step), device=device, dtype=torch.float32)

    out_dir = Path(args.out_dir)
    pkl_dir = out_dir / "bioassemblies"
    npz_dir = out_dir / "native_predictions"
    rep_dir = out_dir / "derived_coords_pure"
    pkl_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    if args.run_pure_repair:
        rep_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="s2_rfam_infer_") as tmp_dump:
        infer_ds = s2io.build_protenix_infer_dataset(cfg, Path(tmp_dump), use_rna_msa=True)

        for r in selected:
            t0 = time.perf_counter()
            ac = str(r["rfam_ac"])
            seq = str(r["sequence"]).strip().upper().replace("T", "U")
            L = len(seq)
            s2io.assert_no_forbidden_source(f"{ac} {r.get('rfam_id', '')} {r.get('description', '')}", context=ac)
            assert 30 <= L <= 1500, f"Length out of [30, 1500] on {ac}: L={L}"
            assert ac.lower() not in banned_pdbs, f"Forbidden banned ID overlap: {ac}"
            seq_sha = hashlib.sha256(seq.encode("ascii")).hexdigest()
            if r.get("seq_sha256"):
                assert seq_sha == str(r["seq_sha256"]), f"seq_sha256 mismatch on {ac}"

            a3m_path = args.rfam_a3m_dir / f"{ac}.a3m"
            assert a3m_path.exists(), f"Missing Rfam 15.0 A3M: {a3m_path}"

            ifd_cpu, aa_tpl, ta_tpl, seq_by_entity = s2io.build_rna_ifd_and_bio(
                infer_ds, model.host, ac, [seq], a3m_paths=[a3m_path]
            )
            rnet2_cpu, rnet2_stats = s2io.align_rnet2_for_bio(rnet2_prov, seq_by_entity, aa_tpl, ta_tpl)
            assert rnet2_stats["has_rnet2"] and rnet2_stats["n_valid_tokens"] == L, f"RNet2 incomplete on {ac}: {rnet2_stats}"

            # Optional RFM-v4 2D prior hook (ready for future 4-fold/Full RFM-v4 bindings!)
            cond_2d_cpu: Dict[str, Any] = {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False}
            if args.rfm_v4_bindings.strip().lower() not in ("", "none"):
                raise NotImplementedError("Pass finalized RFM-v4 Full bindings adapter once H800 4-fold completes.")

            msa_rows = int(ifd_cpu["msa"].shape[0])
            assert msa_rows >= 2 or int(r.get("n_a3m_seqs", 1)) == 1, f"Rfam A3M did not load for {ac}: msa_rows={msa_rows}"

            n_atoms = int(len(ifd_cpu["ref_pos"]))
            rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
            chain_cpu = ifd_cpu["asym_id"]
            msa_key = f"{args.seed_prefix}|{ac}|MSA"
            diff_key = f"{args.seed_prefix}|{ac}|DIFF"
            msa_tape = MSADrawTape(msa_rows, int(args.n_cycle), msa_key, 16384, 1)
            depth_feat = float(np.log1p(msa_rows) / np.log(1025.0))
            chunk_sz = 32 if L > 1000 else (128 if L > 640 else None)

            # Build anchors (pure RNA -> pred_iface_pae_present=False, rna_mean_plddt active!)
            bio_stub = {"atom_array": aa_tpl, "token_array": ta_tpl}
            anchors = base_ej2.extract_pred_side_anchor_indices_input_only(bio_stub)

            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
                    model,
                    ifd_cpu,
                    rna_tok_cpu,
                    chain_cpu,
                    cond_2d_cpu,
                    rnet2_cpu,
                    has_protein_context=False,
                    n_cycle=int(args.n_cycle),
                    depth_feat=depth_feat,
                    enable_tbm=False,
                    msa_tape=msa_tape,
                    device=device,
                    chunk_size=chunk_sz,
                    large_token_threshold=800,
                    verbose=False,
                )
                diff_tape = DiffusionTape(int(args.n_sample), n_atoms, int(args.n_step), diff_key)
                z_diff_owner = [z_diff]
                del z_diff
                xyz_np, scalars, _summaries = base_ej2.run_diffusion_and_confidence_with_pae4(
                    host=model.host,
                    cfg=cfg,
                    ifd=ifd_dev,
                    relp_store=relp_store,
                    s_inputs=s_inputs,
                    s_star=s_star,
                    z_diff_owner=z_diff_owner,
                    anchors=anchors,
                    schedule=schedule,
                    diff_tape=diff_tape,
                    n_sample=int(args.n_sample),
                    n_cycle=int(args.n_cycle),
                    chunk_size=chunk_sz,
                    large_token_threshold=800,
                    row_chunk_prepare_cache=256,
                )
            peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            del s_inputs, s_star, ifd_dev, relp_store
            torch.cuda.empty_cache()

            # Pre-repair native quality gates
            topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(aa_tpl)
            c1_idx = anchors["rna_c1_atoms"]
            ss_pairs = ss_map.get(ac, {}).get("ss_pairs", [])
            per_draw_audits: List[Dict[str, Any]] = []
            for s_i in range(int(args.n_sample)):
                ga = s2io.audit_draw_pure_geometry(xyz_np[s_i], topo_pure)
                ss_stat = s2io.compute_ss_satisfaction(xyz_np[s_i, c1_idx, :], ss_pairs)
                per_draw_audits.append({
                    "sample_idx": s_i,
                    "ranking_score": round(float(scalars["ranking_scores"][s_i]), 6),
                    "rna_mean_plddt": round(float(scalars["rna_mean_plddt"][s_i]), 6),
                    "ptm": round(float(scalars["ptm"][s_i]), 6),
                    **ga,
                    "ss_cons_sat_frac": ss_stat["sat_frac"],
                    "ss_cons_mean_viol_A": ss_stat["mean_viol_A"],
                })

            cross_seed = compute_cross_seed_consistency(xyz_np, c1_idx)
            top1_idx = int(np.argmax(scalars["ranking_scores"]))
            top1_aud = per_draw_audits[top1_idx]
            native_npz = npz_dir / f"{ac}_native.npz"
            native_npz_sha = base_ej2._atomic_save_npz(native_npz, pred_coords=xyz_np, **scalars)

            # Optional secondary pure repair archive (NEVER overwrites native coordinates!)
            pure_rep_info: Optional[Dict[str, Any]] = None
            if args.run_pure_repair:
                xyz_rep, rep_auds = pure_rep.repair_coords_v3_pure(xyz_np, topo_pure, mode="local_uid")
                rep_npz = rep_dir / f"{ac}_pure_repair.npz"
                rep_sha = base_ej2._atomic_save_npz(rep_npz, pred_coords=xyz_rep, **scalars)
                top1_rep_aud = s2io.audit_draw_pure_geometry(
                    xyz_rep[top1_idx], topo_pure, ref_xyz_for_chirality=xyz_np[top1_idx]
                )
                pure_rep_info = {
                    "repaired_npz": str(rep_npz),
                    "repaired_npz_sha256": rep_sha,
                    "top1_post_repair": top1_rep_aud,
                    "all_draws_clash_20_before_sum": sum(int(a["nb_clash_20_before"]) for a in rep_auds),
                    "all_draws_clash_20_after_sum": sum(int(a["nb_clash_20_after"]) for a in rep_auds),
                    "all_draws_chiral_flips_sum": sum(int(a["chiral_flips"]) for a in rep_auds),
                }

            # Evaluate teacher quality gates (pre-repair native!)
            plddt_ok = float(top1_aud["rna_mean_plddt"]) >= float(args.plddt_gate)
            pw_ok = (cross_seed["pairwise_c1_lddt_mean"] or 0.0) >= float(args.pairwise_lddt_gate)
            geom_ok = bool(top1_aud["passes_hard_gate"])

            # Export Stage-2 DDP-ready .pkl.gz using Top-1 NATIVE coordinates (primary!)
            distill_pdb_id = f"rfam15_{ac.lower()}"
            distill_meta = {
                "distill_track": "rfam15_strong_teacher",
                "rfam_ac": ac,
                "rfam_id": str(r.get("rfam_id", "")),
                "clan": str(r.get("clan", "")),
                "seq_sha256": seq_sha,
                "teacher_model": model_meta,
                "rfm_v4_bindings": args.rfm_v4_bindings,
                "msa_rows": msa_rows,
                "top1_sample_idx": top1_idx,
                "coord_source": "native_unrepaired_top1",
                "top1_native_audit": top1_aud,
                "cross_seed_consistency": cross_seed,
                "gates": {
                    "plddt_ge_gate": plddt_ok,
                    "pairwise_c1_lddt_ge_gate": pw_ok,
                    "native_geom_hard_gate": geom_ok,
                    "full_teacher_accept": bool(plddt_ok and pw_ok and geom_ok),
                },
            }
            pkl_path, pkl_sha = s2io.export_distill_bioassembly_pkl_gz(
                pkl_dir / f"{distill_pdb_id}.pkl.gz",
                pdb_id=distill_pdb_id,
                seq_by_entity=seq_by_entity,
                atom_array_template=aa_tpl,
                token_array_template=ta_tpl,
                xyz_coords_f32=xyz_np[top1_idx],
                distill_meta=distill_meta,
                release_date=s2io.GLOBAL_CUTOFF_DATE,
            )

            rec = {
                "pdb_id": distill_pdb_id,
                "domain": "RNA",
                "release_date": s2io.GLOBAL_CUTOFF_DATE,
                "rfam_ac": ac,
                "rfam_id": str(r.get("rfam_id", "")),
                "clan": str(r.get("clan", "")),
                "length": L,
                "n_atoms": n_atoms,
                "seq_sha256": seq_sha,
                "msa_rows": msa_rows,
                "rnet2_stats": rnet2_stats,
                "bioassembly_pkl": str(pkl_path),
                "bioassembly_pkl_sha256": pkl_sha,
                "native_npz": str(native_npz),
                "native_npz_sha256": native_npz_sha,
                "top1_idx": top1_idx,
                "top1_native_audit": top1_aud,
                "per_draw_native_audits": per_draw_audits,
                "cross_seed_consistency": cross_seed,
                "quality_gates": distill_meta["gates"],
                "pure_repair_secondary": pure_rep_info,
                "peak_vram_gib": peak_gib,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            manifest_rows.append(rec)
            print(
                f"[RFAM-TEACHER] {ac} ({rec['rfam_id']} L={L} msa={msa_rows}) "
                f"top1 pLDDT={top1_aud['rna_mean_plddt']:.4f} pw_lDDT={cross_seed['pairwise_c1_lddt_mean']:.4f} "
                f"pw_TM={cross_seed['pairwise_rna_tm_mean']:.4f} ss_sat={top1_aud['ss_cons_sat_frac']:.3f} "
                f"clash20={top1_aud['nb_clash_20']} o3p_bad={top1_aud['o3p_bad_152_170']} "
                f"vram={peak_gib:.2f}GiB {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    manifest_path = out_dir / "rfam_teacher_manifest.jsonl"
    manifest_sha = s2io.atomic_write_jsonl(manifest_path, manifest_rows)
    summary = {
        "engine": "generate_stage2_rfam_teacher_v1",
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "ban_future_250630_sha256": ban_sha,
        "model_meta": model_meta,
        "rfm_v4_bindings": args.rfm_v4_bindings,
        "n_targets": len(manifest_rows),
        "manifest_jsonl": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "records": manifest_rows,
    }
    s2io.atomic_write_json(out_dir / "rfam_teacher_summary.json", summary)
    print(f"[RFAM-TEACHER DONE] {len(manifest_rows)} families -> {manifest_path} ({manifest_sha[:16]})", flush=True)


if __name__ == "__main__":
    main()
