#!/usr/bin/env python3
"""W10 Task 1 Upgrade (`eval_flagship_v3_j2_v1_2.py`, clean copy in `w10_msa357_and_tbm_inference_prep/`):
Upgrades `w6/eval_flagship_v3_j2_v1_1.py` WITHOUT modifying any locked vault (`w5..w9/`).

Enhancements vs v1.1:
  1. Default `--rna_msa_index_json` switched from the broken hash-key `rna_msa_index_v3_8515.json` to the
     Codex #2 §357 literal-sequence index:
       `$HUB/phase0_full250630/stage0_shards/rna_msa_sequence357.json`
       (`SHA-256 = ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb`).
  2. Fail-closed SHA-256 pin check by default (`verify_rna_msa_sha=True`, overridable via
     `--allow_custom_rna_msa_index 1` only for explicit diagnostics/ablation).
  3. Logs `rna_msa_index_json` + `rna_msa_index_sha256` at summary level AND logs
     `req_rna_msa`, `rna_nonq_depth`, `depth_feat`, `msa_rows` in EVERY target record
     (both `trunk_only=True` and full diffusion `trunk_only=False`).
  4. Full CLI `main()` entry point supporting `v1.1` TBM flags + `--trunk_only`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
P348_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_348")

for _p in (str(W5_DIR), str(P348_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_flagship_v3_j2 as base_ej2  # noqa: E402
import physics_repair_v3_pure as pure_rep  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer  # noqa: E402

EVAL_ENGINE_VERSION = "flagship_v3_j2_eval_v1.2_msa357"
DEFAULT_RNA_MSA_357_JSON = HUB / "phase0_full250630/stage0_shards/rna_msa_sequence357.json"
EXPECTED_RNA_MSA_357_SHA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
DEFAULT_TBM_ACCEPTED = P348_DIR / "freeze01/tbm/accepted"
DEFAULT_TBM_BUILD_ID = "89609ec8beeebd308713646bb46c61cc3e7487ea56300ce4dfca667e9452b8b6"
DEFAULT_TBM_CATALOG_SHA = "5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_rna_msa_index(path: Path, *, allow_custom: bool = False) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"RNA MSA index not found: {path}")
    got = sha256_file(path)
    if (not allow_custom) and got != EXPECTED_RNA_MSA_357_SHA:
        raise ValueError(
            f"HARD BLOCK: RNA MSA index SHA mismatch for {path}: got={got}, "
            f"expected pinned rna_msa_sequence357.json={EXPECTED_RNA_MSA_357_SHA}. "
            f"Pass allow_custom=True / --allow_custom_rna_msa_index 1 only for explicit diagnostics."
        )
    return got


def infer_and_score_v1_2(
    panel: List[Dict[str, Any]],
    *,
    model: base_ej2.UnifiedFlagshipV3J2Model,
    cfg: Any,
    model_meta: Dict[str, Any],
    out_dir: Path,
    tag: str,
    seed_prefix: str,
    device: torch.device,
    n_cycle: int = 10,
    n_sample: int = 5,
    n_step: int = 200,
    enable_rna_msa: bool = True,
    rna_msa_index_json: Path = DEFAULT_RNA_MSA_357_JSON,
    allow_custom_rna_msa_index: bool = False,
    rfm_provider: Optional[RFMv4PriorProvider] = None,
    rnet2_provider: Optional[rnet_s.RNet2CacheProvider] = None,
    tbm_provider: Optional[Any] = None,
    tbm_attach: Optional[Any] = None,
    enable_tbm: bool = False,
    run_pure_repair: bool = False,
    trunk_only: bool = False,
    large_token_threshold: int = 800,
    row_chunk_prepare_cache: int = 256,
) -> Dict[str, Any]:
    """Run deterministic FP32 inference with pinned `rna_msa_sequence357.json` + full RNA MSA telemetry."""
    cfg.enable_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from v2_bridge import _extract_c1p_center_mask

    rna_msa_sha = "NONE"
    if enable_rna_msa:
        rna_msa_sha = verify_rna_msa_index(Path(rna_msa_index_json), allow_custom=allow_custom_rna_msa_index)

    banned, ban_sha = pworker.load_ban_future_250630()
    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider if model.use_rfm_branch else None,
        banned_template_pdbs=banned,
        rna_msa_index_json=Path(rna_msa_index_json) if enable_rna_msa else None,
        rna_msa_raw_dir=(base_ej2.RT / "rna_msa/msas") if enable_rna_msa else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=enable_rna_msa,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=base_ej2.GLOBAL_CUTOFF_DATE,
    )

    pred_dir = out_dir / "predictions" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "derived_coords_pure" / tag if (run_pure_repair and not trunk_only) else None
    if rep_dir is not None:
        rep_dir.mkdir(parents=True, exist_ok=True)

    schedule = model.host.inference_noise_scheduler(N_step=int(n_step), device=device, dtype=torch.float32)
    records: List[Dict[str, Any]] = []

    for row in panel:
        t0 = time.perf_counter()
        pdb = str(row["pdb_id"]).lower()
        dom = str(row["domain"]).upper()
        pkl_p = Path(row["bioassembly_pkl"])
        rd = str(row.get("release_date", ""))
        if rd:
            assert rd <= base_ej2.GLOBAL_CUTOFF_DATE, f"Cutoff violation on {pdb}: {rd}"

        bio = feat.load_bioassembly(pkl_p)
        anchors = base_ej2.extract_pred_side_anchor_indices_input_only(bio)
        slot_tag = f"{seed_prefix}|{pdb}"

        samp = feat.build_sample(
            bio,
            domain=dom,
            crop_size=100000,
            full_max_tokens=100000,
            slot_seed_tag=slot_tag,
            training=False,
            rnp_interface_safe_crop=False,
            force_rna_msa=bool(enable_rna_msa),
            include_gt_labels=False,
        )
        ifd_cpu = dict(samp["input_feature_dict"])
        ifd_cpu.pop("bond_mask", None)
        L = int(len(ifd_cpu["token_index"]))
        n_atoms = int(len(ifd_cpu["ref_pos"]))
        req_rna_msa = bool(samp["req_rna_msa"])
        rna_nonq_depth = int(samp["rna_nonq_depth"])
        depth_feat = float(samp["depth_feat"])
        msa_rows = int(ifd_cpu["msa"].shape[0])

        rnet2_cpu = None
        rnet2_stats: Dict[str, Any] = {"has_rnet2": False, "n_valid_tokens": 0, "n_masked_overlen": 0}
        if model.use_rnet2_s_only and rnet2_provider is not None:
            ta, aa = bio["token_array"], bio["atom_array"]
            centres = aa[ta.get_annotation("centre_atom_index")]
            rnet2_cpu = rnet2_provider.align(
                bio.get("sequences", {}),
                centres.is_rna.astype(bool),
                centres.asym_id_int,
                centres.label_entity_id,
                getattr(centres, "label_seq_id", None),
                dropped=False,
            )
            rnet2_stats = {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                for k, v in rnet2_cpu.items()
                if k not in ("s_rnet", "s_mask")
            }

        tbm_stats: Dict[str, Any] = {"tbm_attempted": False, "tbm_has": False, "n_kept": 0, "n_dropped": 0}
        orig_n_rna = int(
            row.get(
                "n_rna_chains",
                len(
                    {
                        int(x)
                        for x in bio["atom_array"][bio["token_array"].get_annotation("centre_atom_index")].asym_id_int[
                            bio["atom_array"][bio["token_array"].get_annotation("centre_atom_index")].is_rna.astype(bool)
                        ]
                    }
                ),
            )
        )
        if enable_tbm and tbm_provider is not None and tbm_attach is not None and dom == "RNA" and orig_n_rna == 1:
            tbm_stats["tbm_attempted"] = True
            ta, aa = bio["token_array"], bio["atom_array"]
            ca = aa[ta.get_annotation("centre_atom_index")]
            tok_is_rna = ca.is_rna.astype(bool)
            tok_asym = ca.asym_id_int.astype(np.int64)
            tok_shas = feat._entity_rna_seq_shas(bio, ta, aa)
            tok_pos = np.where(samp["token_orig_res_id"].numpy() > 0, samp["token_orig_res_id"].numpy() - 1, -1).astype(np.int64)
            tok_c1p = _extract_c1p_center_mask(ta, aa)
            binding = {
                "slot_idx": 0,
                "pdb_id": pdb,
                "token_is_rna": tok_is_rna,
                "token_asym_id": tok_asym,
                "token_entity_seq_sha": tok_shas,
                "token_orig_res_pos": tok_pos,
                "token_is_c1p_rep": tok_c1p,
            }
            slot_obj = {
                "slot_idx": 0,
                "step": 0,
                "domain": dom,
                "n_rna_chains": orig_n_rna,
                "pdb_id": pdb,
                "release_date": rd,
                "slot_seed_tag": slot_tag,
            }
            ifd_cpu, tmeta = tbm_attach(
                tbm_provider,
                ifd_cpu,
                binding,
                slot_obj,
                drop=0.0,
                training=False,
                zero_geom=False,
                enabled=True,
            )
            tbm_stats["tbm_has"] = bool(ifd_cpu.get("rna_tpl_has", False))
            tbm_stats["n_kept"] = len(tmeta.get("kept", []))
            tbm_stats["n_dropped"] = len(tmeta.get("dropped", []))

        rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
        chain_cpu = ifd_cpu["asym_id"]
        has_prot = bool(samp["orig_has_protein"])
        msa_key = f"{seed_prefix}|{pdb}|RNA_MSA_{'ON' if enable_rna_msa else 'OFF'}"
        diff_key = f"{seed_prefix}|{pdb}"
        msa_tape = MSADrawTape(len(ifd_cpu["msa"]), int(n_cycle), msa_key, 16384, 1)

        torch.cuda.reset_peak_memory_stats(device)
        chunk_sz = 4 if L > 2000 else (32 if L > 1000 else (128 if L > 640 else None))
        with torch.autocast(device_type="cuda", enabled=False):
            s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
                model,
                ifd_cpu,
                rna_tok_cpu,
                chain_cpu,
                samp["cond_2d"],
                rnet2_cpu,
                has_protein_context=has_prot,
                n_cycle=int(n_cycle),
                depth_feat=depth_feat,
                enable_tbm=bool(enable_tbm),
                msa_tape=msa_tape,
                device=device,
                chunk_size=chunk_sz,
                large_token_threshold=int(large_token_threshold),
                verbose=(L > int(large_token_threshold)),
            )

            if trunk_only:
                peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                s_max = float(s_star.abs().max().item())
                z_max = float(z_diff.abs().max().item())
                assert np.isfinite(s_max) and np.isfinite(z_max)
                s_sha = hashlib.sha256(s_star.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
                z_sha = hashlib.sha256(z_diff.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
                del s_inputs, s_star, z_diff, ifd_dev, relp_store
                torch.cuda.empty_cache()
                rec = {
                    "pdb_id": pdb,
                    "domain": dom,
                    "release_date": rd,
                    "n_tokens": L,
                    "n_atoms": n_atoms,
                    "trunk_only": True,
                    "req_rna_msa": req_rna_msa,
                    "rna_nonq_depth": rna_nonq_depth,
                    "depth_feat": round(depth_feat, 6),
                    "msa_rows": msa_rows,
                    "s_star_max_abs": round(s_max, 5),
                    "z_diff_max_abs": round(z_max, 5),
                    "s_star_sha16": s_sha,
                    "z_diff_sha16": z_sha,
                    "rnet2_stats": rnet2_stats,
                    "tbm_stats": tbm_stats,
                    "trunk_diag": {k: v for k, v in trunk_diag.items() if k != "rnet2_cycle_audit"},
                    "peak_vram_gib": peak_gib,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                records.append(rec)
                print(
                    f"[EVAL-J2-v1.2 TRUNK {tag}] {pdb} ({dom} L={L}) req_msa={req_rna_msa} nonq={rna_nonq_depth} "
                    f"depth_feat={depth_feat:.4f} msa_rows={msa_rows} vram={peak_gib:.2f}GiB {rec['elapsed_s']:.1f}s",
                    flush=True,
                )
                continue

            diff_tape = DiffusionTape(int(n_sample), n_atoms, int(n_step), diff_key)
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
                n_sample=int(n_sample),
                n_cycle=int(n_cycle),
                chunk_size=chunk_sz,
                large_token_threshold=int(large_token_threshold),
                row_chunk_prepare_cache=int(row_chunk_prepare_cache),
            )
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        del s_inputs, s_star, ifd_dev, relp_store
        torch.cuda.empty_cache()

        npz_p = pred_dir / f"{pdb}.npz"
        npz_sha = base_ej2._atomic_save_npz(npz_p, pred_coords=xyz_np, **scalars)
        win_idx = int(np.argmax(scalars["ranking_scores"]))

        rec = {
            "pdb_id": pdb,
            "domain": dom,
            "release_date": rd,
            "n_tokens": L,
            "n_atoms": n_atoms,
            "trunk_only": False,
            "req_rna_msa": req_rna_msa,
            "rna_nonq_depth": rna_nonq_depth,
            "depth_feat": round(depth_feat, 6),
            "msa_rows": msa_rows,
            "pred_npz": str(npz_p),
            "pred_npz_sha256": npz_sha,
            "top1_idx": win_idx,
            "native_scalars": {
                k: (bool(v.item()) if v.dtype == np.bool_ else [round(float(x), 6) for x in v.tolist()])
                for k, v in scalars.items()
            },
            "rnet2_stats": rnet2_stats,
            "tbm_stats": tbm_stats,
            "trunk_diag": {k: v for k, v in trunk_diag.items() if k != "rnet2_cycle_audit"},
            "peak_vram_gib": peak_gib,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        if run_pure_repair and rep_dir is not None:
            topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(bio["atom_array"])
            xyz_rep, rep_auds = pure_rep.repair_coords_v3_pure(xyz_np, topo_pure, mode="local_uid")
            rep_npz = rep_dir / f"{pdb}_pure_repair.npz"
            rep_npz_sha = base_ej2._atomic_save_npz(rep_npz, pred_coords=xyz_rep, **scalars)
            rec["pure_repair_secondary"] = {
                "repaired_npz": str(rep_npz),
                "repaired_npz_sha256": rep_npz_sha,
                "nb_clash_20_before_sum": sum(int(a["nb_clash_20_before"]) for a in rep_auds),
                "nb_clash_20_after_sum": sum(int(a["nb_clash_20_after"]) for a in rep_auds),
                "chiral_flips_sum": sum(int(a["chiral_flips"]) for a in rep_auds),
            }

        records.append(rec)
        print(
            f"[EVAL-J2-v1.2 {tag}] {pdb} ({dom} L={L}) req_msa={req_rna_msa} nonq={rna_nonq_depth} "
            f"depth_feat={depth_feat:.4f} vram={peak_gib:.2f}GiB {rec['elapsed_s']:.1f}s",
            flush=True,
        )

    out_summary = {
        "eval_engine_version": EVAL_ENGINE_VERSION,
        "tag": tag,
        "ban_future_250630_sha256": ban_sha,
        "enable_rna_msa": bool(enable_rna_msa),
        "rna_msa_index_json": str(Path(rna_msa_index_json).resolve()) if enable_rna_msa else "NONE",
        "rna_msa_index_sha256": rna_msa_sha,
        "model_meta": model_meta,
        "n_targets": len(records),
        "n_req_rna_msa": sum(int(r["req_rna_msa"]) for r in records),
        "n_rna_msa_nonq_positive": sum(int(r["rna_nonq_depth"] > 0) for r in records),
        "n_sample": int(n_sample),
        "n_cycle": int(n_cycle),
        "n_step": int(n_step),
        "trunk_only": bool(trunk_only),
        "enable_tbm": bool(enable_tbm),
        "records": records,
    }
    base_ej2._atomic_write_json(out_dir / f"{tag}_summary.json", out_summary)
    return out_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--use_rfm", type=int, default=1)
    ap.add_argument("--use_rnet2", type=int, default=1)
    ap.add_argument("--enable_tbm", type=int, default=0)
    ap.add_argument("--enable_rna_msa", type=int, default=1)
    ap.add_argument("--rna_msa_index_json", "--rna_msa_index", dest="rna_msa_index_json", type=Path, default=DEFAULT_RNA_MSA_357_JSON)
    ap.add_argument("--allow_custom_rna_msa_index", type=int, default=0, choices=[0, 1])
    ap.add_argument("--rfm_v4_bindings", type=Path, default=None)
    ap.add_argument("--rfm_v4_mode", choices=["eval_full", "train_oof"], default="eval_full")
    ap.add_argument("--rfm_v4_folds", type=Path, default=None)
    ap.add_argument("--rnet2_old_dir", type=Path, default=base_ej2.DEFAULT_RNET2_OLD)
    ap.add_argument("--rnet2_delta_dir", type=Path, default=base_ej2.DEFAULT_RNET2_DELTA)
    ap.add_argument("--tbm_accepted_dir", type=Path, default=DEFAULT_TBM_ACCEPTED)
    ap.add_argument("--tbm_build_id", type=str, default=DEFAULT_TBM_BUILD_ID)
    ap.add_argument("--tbm_catalog_sha256", type=str, default=DEFAULT_TBM_CATALOG_SHA)
    ap.add_argument("--run_pure_repair", type=int, default=0)
    ap.add_argument("--trunk_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--allow_formal_split", type=int, default=0, choices=[0, 1])
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--large_token_threshold", type=int, default=800)
    ap.add_argument("--seed_prefix", type=str, default="FLAGSHIP_V3_J2_V1_2")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args(argv)

    if not bool(args.allow_formal_split) and base_ej2.FORBIDDEN_RE.search(str(args.panel)):
        raise ValueError(f"HARD BLOCK: Forbidden panel path `{args.panel}`!")

    panel = [json.loads(l) for l in args.panel.open("r", encoding="utf-8") if l.strip()]
    device = torch.device(args.device)
    model, cfg, model_meta = base_ej2.build_flagship_j2_model(
        ckpt_path=Path(args.ckpt) if args.ckpt else None,
        device=device,
        use_rfm=bool(args.use_rfm),
        use_rnet2=bool(args.use_rnet2),
        prebuild_tbm=True,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
    )
    rfm_prov = None
    if model.use_rfm_branch and args.rfm_v4_bindings is not None:
        rfm_prov = RFMv4PriorProvider(
            mode=args.rfm_v4_mode,
            bindings_json=args.rfm_v4_bindings,
            folds_jsonl=args.rfm_v4_folds,
        )
    rnet2_prov = rnet_s.RNet2CacheProvider(args.rnet2_old_dir, args.rnet2_delta_dir) if model.use_rnet2_s_only else None
    tbm_prov = None
    tbm_attach = None
    if bool(args.enable_tbm):
        import provider347
        tbm_prov = provider347.Provider(args.tbm_accepted_dir, args.tbm_build_id, args.tbm_catalog_sha256)
        tbm_attach = provider347.attach_verified

    infer_and_score_v1_2(
        panel,
        model=model,
        cfg=cfg,
        model_meta=model_meta,
        out_dir=args.out_dir,
        tag=args.tag,
        seed_prefix=args.seed_prefix,
        device=device,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
        enable_rna_msa=bool(args.enable_rna_msa),
        rna_msa_index_json=args.rna_msa_index_json,
        allow_custom_rna_msa_index=bool(args.allow_custom_rna_msa_index),
        rfm_provider=rfm_prov,
        rnet2_provider=rnet2_prov,
        tbm_provider=tbm_prov,
        tbm_attach=tbm_attach,
        enable_tbm=bool(args.enable_tbm),
        run_pure_repair=bool(args.run_pure_repair),
        trunk_only=bool(args.trunk_only),
        large_token_threshold=args.large_token_threshold,
    )


if __name__ == "__main__":
    main()
