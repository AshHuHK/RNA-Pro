#!/usr/bin/env python3
"""W10 Task 1 Live Smoke Driver (`run_w10_task1_msa357_smoke.py`):
Verifies:
  1. `guard357.index` on pinned `rna_msa_sequence357.json` (`ad03e18c...`).
  2. Fail-closed rejection when mistakenly passing legacy hash-key `rna_msa_index_v3_8515.json`.
  3. Live `eval_flagship_v3_j2_v1_2.py` comparison on `5iem` (RNA, L=57, depth=489) + `9de5` (RNP, L=105, depth=17):
     - Legacy `v3_8515` -> `rna_nonq_depth == 0, depth_feat == 0.0`
     - Pinned `rna_msa_sequence357.json` -> `rna_nonq_depth == 489 / 17`, `depth_feat > 0`
     - Full Step-0 zero-drift parity (`raw host` vs `UnifiedFlagshipV3J2Model` `max_abs == 0.0`)
  4. Direct `stage2_prefetch_worker_v1_1.py` CPU-spawn worker check confirming live non-zero RNA MSA depth
     and fail-closed SHA check, plus builds a tiny 2-step smoke schedule (`smoke_sched_msa357/`) for
     `train_rnapro_v3_stage2_distill_ddp_v1_1.py --parity_smoke 2`.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W10_DIR = HUB / "node4090/w10_msa357_and_tbm_inference_prep"
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
P348 = LEGACY / "group_sync_20261218/work_codex2/phase0_348/freeze01"

for _p in (str(W10_DIR), str(W5_DIR), str(PHASE0)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_flagship_v3_j2 as base_ej2  # noqa: E402
import eval_flagship_v3_j2_v1_2 as ej2_v12  # noqa: E402
import guard357  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
import stage2_prefetch_worker_v1_1 as s2w  # noqa: E402

LEGACY_MSA_IDX = PHASE0 / "stage0_shards/rna_msa_index_v3_8515.json"
PINNED_MSA_IDX = PHASE0 / "stage0_shards/rna_msa_sequence357.json"
SOURCEMAP_357 = PHASE0 / "stage0_shards/sourcemap357.jsonl"


def _det_int(seed_tag: str) -> int:
    return int.from_bytes(hashlib.sha256(seed_tag.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def _build_two_step_msa357_smoke_schedule(out_dir: Path, rows: Dict[str, Dict[str, Any]]) -> Path:
    """Create a 2-step STAGE2_MOCK_SMOKE schedule with `5iem` + `9de5` for DDP v1.1 `--parity_smoke 2`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slots: List[Dict[str, Any]] = []
    steps_rows: List[Dict[str, Any]] = []
    idx = 0
    pdbs_order = ["5iem", "9de5"]
    for step in (1, 2):
        for rank in (0, 1):
            pdb = pdbs_order[(step + rank) % 2]
            r = rows[pdb]
            tag = f"w10_msa357_smoke|s{step}|r{rank}|{pdb}"
            sl = {
                "slot_idx": idx,
                "step": step,
                "rank_owner": rank,
                "local_mi": 0,
                "stream": "main",
                "source_kind": "real_pdb",
                "pdb_id": pdb,
                "domain": str(r["domain"]).upper(),
                "n_rna_chains": int(r["n_rna_chains"]),
                "bioassembly_pkl": str(r["bioassembly_pkl"]),
                "release_date": str(r["release_date"]),
                "conf_weight": 1.0,
                "n_cycle": 2,
                "force_rna_msa": True,
                "slot_seed_tag": tag,
                "trunk_seed": _det_int(f"{tag}|trunk"),
                "diff_seed": _det_int(f"{tag}|diff"),
                "slot_sha256": hashlib.sha256(tag.encode()).hexdigest()[:16],
            }
            slots.append(sl)
            idx += 1
        steps_rows.append({"step": step, "aux_per_rank": 0, "n_main": 2})

    (out_dir / "stage2_schedule.json").write_text(json.dumps({"slots": slots, "onehop_slots": []}, indent=2) + "\n")
    (out_dir / "stage2_steps.jsonl").write_text("\n".join(json.dumps(x) for x in steps_rows) + "\n")
    (out_dir / "source.json").write_text(json.dumps({"stage": "STAGE2_MOCK_SMOKE", "purpose": "W10 MSA357 DDP smoke"}, indent=2) + "\n")
    return out_dir


def main() -> None:
    t0 = time.perf_counter()
    smoke_root = W10_DIR / "task1_msa357_smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)

    # 1. Verify guard357 on pinned sequence index
    g357_res = guard357.index(PINNED_MSA_IDX, SOURCEMAP_357, None)
    assert g357_res["sequence_keys"] == 4961 and g357_res["nonquery_pre"] == 1912

    # 2. Verify fail-closed SHA block on legacy hash-key index
    legacy_rejected = False
    try:
        ej2_v12.verify_rna_msa_index(LEGACY_MSA_IDX, allow_custom=False)
    except ValueError:
        legacy_rejected = True
    assert legacy_rejected, "Expected fail-closed rejection of legacy hash-key index!"

    # 3. Load `5iem` (RNA, L=57, depth=489) and `9de5` (RNP, L=105, depth=17) from freeze01/catalog.jsonl
    cat_by_pdb = {}
    for ln in (P348 / "catalog.jsonl").open():
        if not ln.strip():
            continue
        o = json.loads(ln)
        p = o["pdb_id"].lower()
        if p in ("5iem", "9de5"):
            cat_by_pdb[p] = o
    assert set(cat_by_pdb) == {"5iem", "9de5"}
    panel = [
        {
            "pdb_id": p,
            "domain": cat_by_pdb[p]["domain"],
            "release_date": cat_by_pdb[p]["release_date"],
            "n_rna_chains": int(cat_by_pdb[p]["n_rna_chains"]),
            "bioassembly_pkl": cat_by_pdb[p]["bioassembly_pkl"],
        }
        for p in ("5iem", "9de5")
    ]

    device = torch.device("cuda:0")
    rnet2_prov = rnet_s.RNet2CacheProvider(base_ej2.DEFAULT_RNET2_OLD, base_ej2.DEFAULT_RNET2_DELTA)

    # Build Flagship V3 J2 Step-0 model (use_rfm=1, use_rnet2=1, prebuild_tbm=1, zero-init residuals)
    model_j2, cfg_j2, meta_j2 = base_ej2.build_flagship_j2_model(
        ckpt_path=None,
        device=device,
        use_rfm=True,
        use_rnet2=True,
        prebuild_tbm=True,
        n_cycle=4,
        n_sample=1,
        n_step=10,
    )

    # 3a. Diagnostic control with legacy hash-key index (`allow_custom_rna_msa_index=True`, trunk_only=True)
    sum_legacy = ej2_v12.infer_and_score_v1_2(
        panel,
        model=model_j2,
        cfg=cfg_j2,
        model_meta=meta_j2,
        out_dir=smoke_root / "eval_legacy_v3_8515_control",
        tag="legacy_v3_8515",
        seed_prefix="W10_MSA357",
        device=device,
        n_cycle=4,
        n_sample=1,
        n_step=10,
        enable_rna_msa=True,
        rna_msa_index_json=LEGACY_MSA_IDX,
        allow_custom_rna_msa_index=True,
        rnet2_provider=rnet2_prov,
        trunk_only=True,
    )
    for r in sum_legacy["records"]:
        assert r["rna_nonq_depth"] == 0 and r["depth_feat"] == 0.0, f"Unexpected non-zero legacy depth on {r}"

    # 3b. Production pinned `rna_msa_sequence357.json` (full diffusion n_cycle=4, n_sample=1, n_step=10)
    sum_msa357_j2 = ej2_v12.infer_and_score_v1_2(
        panel,
        model=model_j2,
        cfg=cfg_j2,
        model_meta=meta_j2,
        out_dir=smoke_root / "eval_msa357_j2_step0",
        tag="msa357_j2_step0",
        seed_prefix="W10_MSA357",
        device=device,
        n_cycle=4,
        n_sample=1,
        n_step=10,
        enable_rna_msa=True,
        rna_msa_index_json=PINNED_MSA_IDX,
        allow_custom_rna_msa_index=False,
        rnet2_provider=rnet2_prov,
        trunk_only=False,
    )
    del model_j2
    torch.cuda.empty_cache()

    # 3c. Raw frozen host reference (`use_rfm=0, use_rnet2=0, prebuild_tbm=0`) with same `rna_msa_sequence357.json` -> Step-0 zero-drift == 0.0!
    model_raw, cfg_raw, meta_raw = base_ej2.build_flagship_j2_model(
        ckpt_path=None,
        device=device,
        use_rfm=False,
        use_rnet2=False,
        prebuild_tbm=False,
        n_cycle=4,
        n_sample=1,
        n_step=10,
    )
    sum_msa357_raw = ej2_v12.infer_and_score_v1_2(
        panel,
        model=model_raw,
        cfg=cfg_raw,
        model_meta=meta_raw,
        out_dir=smoke_root / "eval_msa357_raw_host",
        tag="msa357_raw_host",
        seed_prefix="W10_MSA357",
        device=device,
        n_cycle=4,
        n_sample=1,
        n_step=10,
        enable_rna_msa=True,
        rna_msa_index_json=PINNED_MSA_IDX,
        allow_custom_rna_msa_index=False,
        rnet2_provider=None,
        trunk_only=False,
    )
    del model_raw
    torch.cuda.empty_cache()

    eval_checks = {}
    for r_leg, r_j2, r_raw in zip(sum_legacy["records"], sum_msa357_j2["records"], sum_msa357_raw["records"]):
        p = r_j2["pdb_id"]
        assert r_j2["req_rna_msa"] is True
        assert r_j2["rna_nonq_depth"] > 0 and r_j2["depth_feat"] > 0.0
        exp_df = min(1.0, math.log1p(r_j2["rna_nonq_depth"]) / math.log1p(16384.0))
        assert abs(r_j2["depth_feat"] - exp_df) < 1e-5
        with np.load(r_j2["pred_npz"], allow_pickle=False) as z1, np.load(r_raw["pred_npz"], allow_pickle=False) as z2:
            coord_diff = float(np.max(np.abs(z1["pred_coords"] - z2["pred_coords"])))
            rank_diff = float(np.max(np.abs(z1["ranking_scores"] - z2["ranking_scores"])))
        assert coord_diff == 0.0 and rank_diff == 0.0, f"Step-0 drift on {p}: coord={coord_diff}, rank={rank_diff}"
        eval_checks[p] = {
            "domain": r_j2["domain"],
            "n_tokens": r_j2["n_tokens"],
            "legacy_v3_8515_nonq_depth": r_leg["rna_nonq_depth"],
            "legacy_v3_8515_depth_feat": r_leg["depth_feat"],
            "msa357_req_rna_msa": r_j2["req_rna_msa"],
            "msa357_nonq_depth": r_j2["rna_nonq_depth"],
            "msa357_depth_feat": r_j2["depth_feat"],
            "msa357_msa_rows": r_j2["msa_rows"],
            "step0_coord_max_abs_diff": coord_diff,
            "step0_ranking_max_abs_diff": rank_diff,
            "j2_pred_sha256": r_j2["pred_npz_sha256"],
            "raw_pred_sha256": r_raw["pred_npz_sha256"],
        }

    # 4. Direct CPU-spawn `stage2_prefetch_worker_v1_1.py` smoke on `5iem` + `9de5`
    worker_cfg = {
        "scratch_dir": str(smoke_root / "worker_scratch"),
        "seed": 20261230,
        "use_rfm": False,
        "use_rnet2": True,
        "enable_rna_msa": True,
        "allow_custom_rna_msa_index": False,
        "enable_tbm": False,
        "rfm_oof_bindings": "",
        "folds_jsonl": "",
        "rfm_stage2_full_bindings": "",
        "rna_msa_index_json": str(PINNED_MSA_IDX),
        "rnet2_search_dirs": [str(base_ej2.DEFAULT_RNET2_OLD), str(base_ej2.DEFAULT_RNET2_DELTA)],
        "tbm_accepted_dir": "",
        "tbm_build_id": "",
        "tbm_catalog_sha256": "",
        "crop_size": 384,
        "full_max_tokens": 384,
        "rnp_interface_safe_crop": True,
        "rna_msa_drop_prob": 0.0,
        "rfm_drop_prob": 0.0,
        "rfm_corrupt_prob": 0.0,
        "rnet2_drop_prob": 0.0,
        "tbm_drop_prob": 0.5,
    }
    worker_checks = {}
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=mp.get_context("spawn"),
        initializer=s2w.start_worker,
        initargs=(worker_cfg,),
    ) as pool:
        for i, p in enumerate(("5iem", "9de5")):
            r = cat_by_pdb[p]
            slot = {
                "slot_idx": i,
                "step": 1,
                "source_kind": "real_pdb",
                "pdb_id": p,
                "domain": str(r["domain"]).upper(),
                "n_rna_chains": int(r["n_rna_chains"]),
                "bioassembly_pkl": str(r["bioassembly_pkl"]),
                "release_date": str(r["release_date"]),
                "force_rna_msa": True,
                "slot_seed_tag": f"w10_worker_smoke|{p}",
            }
            _raw, _tpl, _rn, ameta, cpu_s, _pid = pool.submit(s2w.fetch_slot, slot).result(timeout=300)
            assert ameta["req_rna_msa"] is True and ameta["rna_nonq_depth"] > 0 and ameta["depth_feat"] > 0.0
            assert ameta["rna_msa_index_sha256"] == ej2_v12.EXPECTED_RNA_MSA_357_SHA
            worker_checks[p] = {
                "req_rna_msa": ameta["req_rna_msa"],
                "rna_nonq_depth": ameta["rna_nonq_depth"],
                "depth_feat": ameta["depth_feat"],
                "msa_rows": ameta["msa_rows"],
                "rna_msa_index_sha256": ameta["rna_msa_index_sha256"],
                "cpu_s": round(cpu_s, 3),
            }

    # Build 2-step smoke schedule for `train_rnapro_v3_stage2_distill_ddp_v1_1.py --parity_smoke 2`
    sched_dir = _build_two_step_msa357_smoke_schedule(smoke_root / "smoke_sched_msa357", cat_by_pdb)

    report = {
        "status": "PASS",
        "guard357": g357_res,
        "legacy_hash_key_fail_closed_rejected": legacy_rejected,
        "rna_msa_index_sha256": ej2_v12.EXPECTED_RNA_MSA_357_SHA,
        "eval_v1_2_checks": eval_checks,
        "stage2_prefetch_worker_v1_1_checks": worker_checks,
        "ddp_smoke_schedule_dir": str(sched_dir),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = W10_DIR / "task1_msa357_smoke_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print("[TASK1 MSA357 SMOKE PASS]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
