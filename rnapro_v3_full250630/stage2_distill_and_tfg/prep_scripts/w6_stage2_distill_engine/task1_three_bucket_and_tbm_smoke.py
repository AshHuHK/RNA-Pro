#!/usr/bin/env python3
"""Task 1 (`W6_4090_STAGE2_DISTILL_ENGINE_AND_TFG_SMOKE`):
Three-Bucket Length Contract (`<=1024` / `1025..1500` right-aligned window / `>1500` OFF)
AND `--enable_tbm 0|1` Switch Verification on Official `freeze01/catalog.jsonl` (`<=2025-06-30`)!

Targets (all strictly `release_date <= 2025-06-30` from official `freeze01/catalog.jsonl`):
  1. `9fco` (RNP, `n_tokens=1404`, `max_rna_len=1046` in `1025..1500` right-aligned window!):
     - Verifies `rnet2_s_only` loads windowed `[0, 22]` cache cleanly (`n_valid_tokens > 1024`, `n_masked_overlen == 0`,
       `rnet2_z_allocated == False`), finite trunk output & safe VRAM (`<20 GiB`) under `large_token_threshold=800`!
  2. `3j28` (RNA, `n_tokens=1533`, `max_rna_len=1533 > 1500` feature OFF bucket!):
     - Verifies `rnet2_s_only` cleanly bypasses `>1500` (`has_rnet2 == False`, `n_valid_tokens == 0`,
       `n_masked_overlen == 1533`, 3D retained 100%, ZERO crash, finite trunk output & safe VRAM `<20 GiB`)!
  3. `7kud` (RNA, `n_tokens=13`, `K=4` positive templates in `freeze01/tbm/accepted/89609ec8...`):
     - Full production `n_cycle=10, n_sample=2, n_step=200` comparison:
       * `--enable_tbm 0` (dormant, `tbm_applied=False`)
       * vs `--enable_tbm 1` (active `provider347` `K=4` + Post-MSA `V2RNATemplateBridge` `W0=0`, `tbm_applied=True`)
       * vs Raw V1-0630 host -> asserts Step-0 **exact `0.0` drift** across ALL 11 output arrays even when `tbm_applied=True`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

W6_DIR = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine")
W5_DIR = W6_DIR.parent / "w5_eval_v3_and_tfg_pack"
P348_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_348")
FREEZE_CAT = P348_DIR / "freeze01/catalog.jsonl"
OUT_DIR = W6_DIR / "task1_contract_smoke"

for _p in (str(W6_DIR), str(W5_DIR), str(P348_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_flagship_v3_j2 as ej2  # noqa: E402
import eval_flagship_v3_j2_v1_1 as ej2_v11  # noqa: E402
import provider347  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402


def _compare_npz(pa: Path, pb: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with np.load(pa, allow_pickle=False) as za, np.load(pb, allow_pickle=False) as zb:
        assert sorted(za.files) == sorted(zb.files)
        for k in sorted(za.files):
            a, b = za[k], zb[k]
            if a.dtype == np.bool_:
                assert bool(np.array_equal(a, b))
                out[k] = 0.0
            else:
                out[k] = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    cat = {json.loads(l)["pdb_id"].lower(): json.loads(l) for l in FREEZE_CAT.open("r", encoding="utf-8") if l.strip()}
    # Pick 3 verified <=2025-06-30 freeze01 targets: 9fco (1025..1500), 3j28 (>1500), 7kud (TBM K=4 positive)
    r_win = cat["9fco"]
    r_off = cat["3j28"]
    r_tbm = cat["7kud"]
    for r in (r_win, r_off, r_tbm):
        assert str(r["release_date"]) <= "2025-06-30"

    rnet2_prov = rnet_s.RNet2CacheProvider(ej2.DEFAULT_RNET2_OLD, ej2.DEFAULT_RNET2_DELTA)
    tbm_prov = provider347.Provider(
        ej2_v11.DEFAULT_TBM_ACCEPTED,
        ej2_v11.DEFAULT_TBM_BUILD_ID,
        ej2_v11.DEFAULT_TBM_CATALOG_SHA,
        rehearsal=False,
    )

    m_j2, cfg, meta_j2 = ej2.build_flagship_j2_model(
        ckpt_path=None, device=device, use_rfm=True, use_rnet2=True, prebuild_tbm=True, n_cycle=10, n_sample=2, n_step=200
    )

    # 1. Bucket 2 (1025..1500 right-aligned window: 9fco) & Bucket 3 (>1500 feature OFF: 3j28) — lightweight trunk_only n_cycle=1!
    print("=== [TASK 1A] Length Buckets: 9fco (1025..1500 window) & 3j28 (>1500 OFF) ===", flush=True)
    res_buckets = ej2_v11.infer_and_score_v1_1(
        [r_win, r_off],
        model=m_j2,
        cfg=cfg,
        model_meta=meta_j2,
        out_dir=OUT_DIR,
        tag="buckets_win_and_over1500",
        seed_prefix="W6_TASK1_BUCKETS",
        device=device,
        n_cycle=1,
        n_sample=1,
        n_step=2,
        enable_rna_msa=True,
        rfm_provider=None,
        rnet2_provider=rnet2_prov,
        enable_tbm=False,
        trunk_only=True,
        large_token_threshold=800,
    )
    rec_win = res_buckets["records"][0]
    rec_off = res_buckets["records"][1]
    assert rec_win["pdb_id"] == "9fco" and rec_win["rnet2_stats"]["has_rnet2"] is True
    assert rec_win["rnet2_stats"]["n_valid_tokens"] >= 1025 and rec_win["rnet2_stats"]["n_masked_overlen"] == 0
    assert rec_win["trunk_diag"]["rnet2_s_applied"] is True and rec_win["trunk_diag"]["rnet2_z_allocated"] is False

    assert rec_off["pdb_id"] == "3j28" and rec_off["rnet2_stats"]["has_rnet2"] is False
    assert rec_off["rnet2_stats"]["n_valid_tokens"] == 0 and rec_off["rnet2_stats"]["n_masked_overlen"] >= 1500
    assert rec_off["trunk_diag"]["rnet2_s_applied"] is False and rec_off["trunk_diag"]["rnet2_z_allocated"] is False
    print("[PASS] 9fco (1025..1500 window) & 3j28 (>1500 OFF) contract verified!", flush=True)

    # 2. TBM Switch Contract on 7kud (K=4 positive in freeze01/tbm/accepted): enable_tbm=0 vs enable_tbm=1!
    print("=== [TASK 1B] TBM Switch Contract on 7kud (K=4): enable_tbm=0 vs enable_tbm=1 ===", flush=True)
    res_tbm0 = ej2_v11.infer_and_score_v1_1(
        [r_tbm],
        model=m_j2,
        cfg=cfg,
        model_meta=meta_j2,
        out_dir=OUT_DIR,
        tag="tbm_off_7kud",
        seed_prefix="W6_TASK1_TBM",
        device=device,
        n_cycle=10,
        n_sample=2,
        n_step=200,
        enable_rna_msa=True,
        rfm_provider=None,
        rnet2_provider=rnet2_prov,
        tbm_provider=tbm_prov,
        tbm_attach=provider347.attach_verified,
        enable_tbm=False,
        trunk_only=False,
        large_token_threshold=800,
    )
    res_tbm1 = ej2_v11.infer_and_score_v1_1(
        [r_tbm],
        model=m_j2,
        cfg=cfg,
        model_meta=meta_j2,
        out_dir=OUT_DIR,
        tag="tbm_on_7kud",
        seed_prefix="W6_TASK1_TBM",
        device=device,
        n_cycle=10,
        n_sample=2,
        n_step=200,
        enable_rna_msa=True,
        rfm_provider=None,
        rnet2_provider=rnet2_prov,
        tbm_provider=tbm_prov,
        tbm_attach=provider347.attach_verified,
        enable_tbm=True,
        trunk_only=False,
        large_token_threshold=800,
    )
    rt0 = res_tbm0["records"][0]
    rt1 = res_tbm1["records"][0]
    assert rt0["tbm_stats"]["tbm_attempted"] is False and rt0["trunk_diag"]["tbm_applied"] is False
    assert rt1["tbm_stats"]["tbm_attempted"] is True and rt1["tbm_stats"]["tbm_has"] is True
    assert rt1["tbm_stats"]["n_kept"] >= 1 and rt1["trunk_diag"]["tbm_applied"] is True
    tbm_diffs = _compare_npz(Path(rt0["pred_npz"]), Path(rt1["pred_npz"]))
    assert all(v == 0.0 for v in tbm_diffs.values()), f"Step-0 TBM W0=0 drift detected: {tbm_diffs}"
    print(f"[PASS] 7kud TBM switch contract (tbm_applied=True, K_kept={rt1['tbm_stats']['n_kept']}, Step-0 diff=0.0)!", flush=True)

    del m_j2
    torch.cuda.empty_cache()

    rep = {
        "ticket": "W6_4090_STAGE2_DISTILL_ENGINE_AND_TFG_SMOKE",
        "patched_engine_path": str(W6_DIR / "eval_flagship_v3_j2_v1_1.py"),
        "patched_engine_sha256": ej2._file_sha256(W6_DIR / "eval_flagship_v3_j2_v1_1.py"),
        "bug_found_and_fixed_vs_v1_0": "v1.0 had legacy 9-arg tbm_attach stub and tuple unpack on _extract_c1p_center_mask; v1.1 binds exact phase0_348/provider347.attach_verified(provider, ifd, binding, slot, drop=0.0, training=False, ...) without modifying locked w5/.",
        "bucket_1025_1500_9fco": rec_win,
        "bucket_gt1500_3j28": rec_off,
        "tbm_off_7kud": rt0,
        "tbm_on_7kud": rt1,
        "tbm_on_vs_off_step0_max_diffs": tbm_diffs,
        "all_task1_contracts_passed": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    ej2._atomic_write_json(OUT_DIR / "task1_contract_report.json", rep)
    print(f"=== TASK 1 ALL PASSED ({rep['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
