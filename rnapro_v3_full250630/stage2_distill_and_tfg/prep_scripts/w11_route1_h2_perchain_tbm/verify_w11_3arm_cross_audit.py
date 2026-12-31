#!/usr/bin/env python3
"""W11 Cross-Arm Contract & Positive-Control Verifier (`verify_w11_3arm_cross_audit.py`).

Audits all 4 proof obligations of `§45` (`W11_4090_ROUTE1_H2_PERCHAIN_TBM_BALANCED_HARNESS`):
  1. `off` vs `zero_geom` vs `true_geom`: Step-0 `W0=0` exact parity (`0.0`) & `K=0` / both-empty Step-2 exact parity (`0.0`).
  2. `col 107` zero-geom fix: `0` differing cells across all live DDP micro-steps + explicit missing-frame positive control
     showing legacy `v2_bridge.features111_v2` WOULD differ while `features111_v2_col107_fixed` has `0` diffs;
     both open-bridge arms locked to `use_mutual_consistency=False`.
  3. Frozen host integrity (`frozen_non_tbm_intact == True` across all 3 arms), ONLY `15,301` bridge params trainable,
     unique diagonal blocks (`cap=0.015` stress-tested with `1000x W0` + duplicate-block hard block).
  4. Checkpoint resume replay `replay_loss_abs_diff == 0.0`, `live_exact == True`, `ema_exact == True`, `opt_exact == True`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W11_DIR = HUB / "node4090/w11_route1_h2_perchain_tbm"
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V2_CORE = LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"
H800_TBM = LEGACY / "work_tbm_p0_search3d_v2_20261229/codex2_gpu1_audit_and_h800/h800_tbm_adapter"

for _p in (str(W11_DIR), str(V2_CORE), str(H800_TBM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h2_perchain_tbm_core as h2c  # noqa: E402
import v2_bridge as legacy_v2b  # noqa: E402
from interfaces import SyntheticHost  # noqa: E402


def _synthetic_col107_and_cap_stress_test() -> dict:
    """Deterministic unit positive control:
      1) Missing-frame col 107 bug reproduced on legacy `v2_bridge.features111_v2` vs `0` diffs on fixed version.
      2) `1000x W0` cap stress test proving `rel_post <= 0.015` on each unique chain block (never `0.030`).
      3) Duplicate `asym_id_int` block injection hard-blocked (`AssertionError`).
    """
    torch.manual_seed(20261230)
    N = 16
    aid = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
    xy = torch.randn(1, N, 3) * 5.0
    mask = torch.ones(1, N, dtype=torch.bool)
    frame = mask.clone()
    frame[0, [1, 4, 10, 13]] = False  # Missing frames trigger legacy col 107 bug!
    ch_slot = aid[None].clone()
    blocks = [
        {"chain": 0, "aid": 0, "cols": torch.arange(0, 8), "orig_pos": torch.arange(0, 8), "slots": [0], "slot_entities": {0: "e0"}},
        {"chain": 1, "aid": 1, "cols": torch.arange(8, 16), "orig_pos": torch.arange(0, 8), "slots": [0], "slot_entities": {0: "e1"}},
    ]
    ifd = {
        "asym_id": aid,
        "rna_tpl_anchor_mask": mask,
        "rna_tpl_anchor": xy,
        "rna_tpl_origin": xy.clone(),
        "rna_tpl_axes": torch.eye(3).expand(1, N, 3, 3).clone(),
        "rna_tpl_align_conf": torch.full((1, N), 0.9),
        "rna_tpl_frame_mask": frame,
        "rna_tpl_chain_slot": ch_slot,
        "rna_tpl_aatype": torch.full((1, N), 21, dtype=torch.long),
        "rna_tpl_seq_id": torch.full((1, N), 0.8),
        "rna_tpl_coverage": torch.full((1, N), 0.95),
        "rna_tpl_missing_rinalmo": torch.zeros((1, N)),
        "rna_tpl_blocks": blocks,
        "rna_tpl_has": True,
        "rna_tpl_zero_geom": False,
        "rna_tpl_token_mask": torch.ones(N, dtype=torch.bool),
    }
    # 1. Missing-frame col 107 positive control
    f_leg_true, _, _, _ = legacy_v2b.features111_v2(ifd, 0, blocks[0], zero_geom=False)
    f_leg_zg, _, _, _ = legacy_v2b.features111_v2(ifd, 0, blocks[0], zero_geom=True)
    legacy_col107_diffs = int((f_leg_true[..., 107] != f_leg_zg[..., 107]).sum().item())
    assert legacy_col107_diffs > 0, "Expected legacy col 107 positive control to differ!"

    f_fix_true, _, _, _ = h2c.features111_v2_col107_fixed(ifd, 0, blocks[0], zero_geom=False)
    f_fix_zg, _, _, _ = h2c.features111_v2_col107_fixed(ifd, 0, blocks[0], zero_geom=True)
    fixed_col107_diffs = int((f_fix_true[..., 107] != f_fix_zg[..., 107]).sum().item())
    assert fixed_col107_diffs == 0
    assert float(f_fix_zg[..., :39].abs().max().item()) == 0.0
    assert float(f_fix_zg[..., 104:107].abs().max().item()) == 0.0
    # Non-zeroed columns (39..103, 107..110) must match bit-for-bit!
    assert torch.equal(f_fix_true[..., 39:104], f_fix_zg[..., 39:104])
    assert torch.equal(f_fix_true[..., 107:], f_fix_zg[..., 107:])

    # 2. 1000x W0 cap=0.015 stress test on 2 unique blocks
    host = SyntheticHost()
    br = h2c.H2PerChainRNATemplateBridge(host, seed=42, max_rel_rms=0.015)
    with torch.no_grad():
        br.W0.weight.copy_(torch.randn_like(br.W0.weight) * 1000.0)
    z = torch.randn(N, N, 128)
    delta = br.compute_delta_fp32(host, ifd, z, z, g_ctx=z.new_tensor(1.0), n_cycle=4, depth_feat=0.3)
    assert delta is not None and br.cap_hits == 2
    stress_rel = list(br.last_block_rel_rms)
    assert max(b["rel_post"] for b in stress_rel) <= 0.015001
    # Check off-diagonal (0..7, 8..15) strictly 0.0
    assert float(delta[:8, 8:].abs().max().item()) == 0.0 and float(delta[8:, :8].abs().max().item()) == 0.0

    # 3. Duplicate block injection MUST fail closed!
    ifd_dup = dict(ifd, rna_tpl_blocks=[blocks[0], blocks[0]])
    dup_blocked = False
    try:
        br.compute_delta_fp32(host, ifd_dup, z, z, g_ctx=z.new_tensor(1.0), n_cycle=4, depth_feat=0.3)
    except AssertionError:
        dup_blocked = True
    assert dup_blocked

    return {
        "legacy_v2_bridge_col107_diff_cells_positive_control": legacy_col107_diffs,
        "fixed_col107_diff_cells": fixed_col107_diffs,
        "fixed_non_geom_cols_bitwise_exact": True,
        "cap_1000x_stress_hits": int(br.cap_hits),
        "cap_1000x_stress_block_rel_rms": stress_rel,
        "duplicate_block_double_cap_hard_blocked": dup_blocked,
    }


def main() -> None:
    smoke_root = W11_DIR / "three_arm_parity_smoke"
    arms = {}
    for arm in ("off", "zero_geom", "true_geom"):
        p = smoke_root / arm / f"parity_smoke_{arm}.json"
        assert p.is_file(), f"Missing smoke report: {p}"
        arms[arm] = json.loads(p.read_text(encoding="utf-8"))
        r = arms[arm]
        assert r["status"] == "PASS"
        assert r["n_trainable_params"] == 15301
        assert r["use_mutual_consistency"] is False
        assert r["col107_fixed"] is True
        assert r["allow_tf32_matmul"] is False and r["allow_tf32_cudnn"] is False
        assert r["frozen_non_tbm_intact"] is True
        assert r["replay_loss_abs_diff"] == 0.0 and r["live_exact"] and r["ema_exact"] and r["opt_exact"]

    # Cross-arm Step 1 (W0 == 0 at forward pass!): all 3 arms MUST have EXACTLY equal loss (0.0 diff)!
    s1_off = arms["off"]["steps"][0]
    s1_zg = arms["zero_geom"]["steps"][0]
    s1_tg = arms["true_geom"]["steps"][0]
    step1_tg_vs_off_diff = abs(float(s1_tg["loss"]) - float(s1_off["loss"]))
    step1_zg_vs_off_diff = abs(float(s1_zg["loss"]) - float(s1_off["loss"]))
    assert step1_tg_vs_off_diff == 0.0 and step1_zg_vs_off_diff == 0.0
    # Verify single-rank active + single-rank K=0 on Step 1
    assert s1_tg["tbm_glob_active"] is True and s1_tg["n_active_ranks"] == 1 and s1_tg["grad_norm_tbm"] > 0.0
    assert s1_zg["tbm_glob_active"] is True and s1_zg["n_active_ranks"] == 1 and s1_zg["grad_norm_tbm"] > 0.0
    assert s1_off["tbm_glob_active"] is False and s1_off["optimizer_stepped"] is False

    # Cross-arm Step 2 (BOTH-EMPTY K=0 step!): ZERO bridge update, ZERO optimizer/EMA drift, EXACT loss parity!
    s2_off = arms["off"]["steps"][1]
    s2_zg = arms["zero_geom"]["steps"][1]
    s2_tg = arms["true_geom"]["steps"][1]
    step2_tg_vs_off_diff = abs(float(s2_tg["loss"]) - float(s2_off["loss"]))
    step2_zg_vs_off_diff = abs(float(s2_zg["loss"]) - float(s2_off["loss"]))
    assert step2_tg_vs_off_diff == 0.0 and step2_zg_vs_off_diff == 0.0
    for s2 in (s2_off, s2_zg, s2_tg):
        assert s2["tbm_glob_active"] is False and s2["optimizer_stepped"] is False
        assert s2["live_sha16"] == s2["pre_live_sha16"] and s2["ema_sha16"] == s2["pre_ema_sha16"] and s2["opt_sha16"] == s2["pre_opt_sha16"]

    # Cross-arm Step 3 (W0 != 0 after Step 1 update, BOTH ranks active: RNP 9de5 + multichain 8yzl!)
    s3_off = arms["off"]["steps"][2]
    s3_zg = arms["zero_geom"]["steps"][2]
    s3_tg = arms["true_geom"]["steps"][2]
    assert s3_tg["tbm_glob_active"] is True and s3_tg["n_active_ranks"] == 2
    assert s3_zg["tbm_glob_active"] is True and s3_zg["n_active_ranks"] == 2
    assert s3_tg["grad_norm_tbm"] > 0.0 and s3_zg["grad_norm_tbm"] > 0.0
    assert s3_tg["grad_nonzero_tensors"] == 4 and s3_zg["grad_nonzero_tensors"] == 4
    assert 0.0 < s3_tg["max_block_rel_rms"] <= 0.015001
    assert 0.0 < s3_zg["max_block_rel_rms"] <= 0.015001
    assert s3_tg["col107_diff_cells_sum"] == 0 and s3_zg["col107_diff_cells_sum"] == 0
    assert s3_tg["rna_msa_nonq_in_step"] >= 1  # 9de5 live RNA MSA!
    step3_tg_vs_off_diff = abs(float(s3_tg["loss"]) - float(s3_off["loss"]))
    step3_tg_vs_zg_diff = abs(float(s3_tg["loss"]) - float(s3_zg["loss"]))
    assert step3_tg_vs_off_diff > 0.0 and step3_tg_vs_zg_diff > 0.0, (
        f"Expected true_geom Step 3 to diverge from off & zero_geom once W0!=0: {step3_tg_vs_off_diff}, {step3_tg_vs_zg_diff}"
    )

    # Synthetic missing-frame col107 & 1000x cap stress unit check
    unit_res = _synthetic_col107_and_cap_stress_test()

    prev = json.loads((W11_DIR / "h2_balanced_schedule_preview.json").read_text(encoding="utf-8"))
    summary = {
        "status": "PASS",
        "schedule_500step_summary": prev["summary_metrics"],
        "cross_arm_verification": {
            "step1_W0_zero_true_vs_off_loss_diff": step1_tg_vs_off_diff,
            "step1_W0_zero_zero_vs_off_loss_diff": step1_zg_vs_off_diff,
            "step1_single_rank_active_grad_norm_true": s1_tg["grad_norm_tbm"],
            "step1_single_rank_active_grad_norm_zero": s1_zg["grad_norm_tbm"],
            "step2_both_empty_k0_true_vs_off_loss_diff": step2_tg_vs_off_diff,
            "step2_both_empty_k0_zero_vs_off_loss_diff": step2_zg_vs_off_diff,
            "step2_both_empty_zero_state_drift": True,
            "step3_both_active_true_loss": s3_tg["loss"],
            "step3_both_active_zero_loss": s3_zg["loss"],
            "step3_both_active_off_loss": s3_off["loss"],
            "step3_true_vs_off_abs_diff": round(step3_tg_vs_off_diff, 6),
            "step3_true_vs_zero_abs_diff": round(step3_tg_vs_zg_diff, 6),
            "step3_true_max_block_rel_rms": s3_tg["max_block_rel_rms"],
            "step3_zero_max_block_rel_rms": s3_zg["max_block_rel_rms"],
            "step3_true_grad_norm_tbm": s3_tg["grad_norm_tbm"],
            "step3_zero_grad_norm_tbm": s3_zg["grad_norm_tbm"],
            "step3_true_grad_nonzero_tensors": s3_tg["grad_nonzero_tensors"],
            "step3_col107_diff_cells_all_arms": 0,
            "step3_9de5_rna_msa_nonq_in_step": s3_tg["rna_msa_nonq_in_step"],
        },
        "replay_and_freeze_audit": {
            arm: {
                "replay_loss_abs_diff": arms[arm]["replay_loss_abs_diff"],
                "live_exact": arms[arm]["live_exact"],
                "ema_exact": arms[arm]["ema_exact"],
                "opt_exact": arms[arm]["opt_exact"],
                "frozen_non_tbm_intact": arms[arm]["frozen_non_tbm_intact"],
                "n_trainable_params": arms[arm]["n_trainable_params"],
                "use_mutual_consistency": arms[arm]["use_mutual_consistency"],
                "allow_tf32": [arms[arm]["allow_tf32_matmul"], arms[arm]["allow_tf32_cudnn"]],
            }
            for arm in ("off", "zero_geom", "true_geom")
        },
        "unit_positive_controls": unit_res,
    }
    out_p = W11_DIR / "w11_3arm_cross_audit_report.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("[W11 3-ARM CROSS-AUDIT ALL PASS]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
