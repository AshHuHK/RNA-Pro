#!/usr/bin/env python3
"""End-to-End 2-Target Smoke & Contract Verification Suite for `eval_flagship_v3_j2.py`.

Tests strictly on 2 short `inner_train` public targets (`<=256` tokens: `4kyy` Pure RNA L=41 + `1a1t` RNP L=77;
ZERO access to `f0/f1/f2/D/E/Sealed71/Lockbox/MC-BlindTest/Rfam 15.1`!):
  1. **Step-0 Zero-Drift Parity**:
     - Raw Protenix V1-0630 host (`use_rfm=0, use_rnet2=0`)
     - vs Step-0 `UnifiedFlagshipV3J2Model` (`use_rfm=1 [real non-empty zero-MSA 2D cond!], use_rnet2=1 [S-only,
       rnet2_drop=0.0, ZERO z!], prebuild_tbm=True [dormant]`)
     - Asserts `max_abs_coord_diff == 0.0` AND `max_abs_scalar_diff == 0.0` on BOTH `4kyy` and `1a1t`!
  2. **`ema_eval.pt` Round-Trip Loading Check**:
     - Serializes a valid `ema_eval.pt` payload (exact `ddp_resume_state.py` schema) and reloads via
       `build_flagship_j2_model(ckpt_path=...)` -> asserts exact `0.0` diff!
  3. **§32 160 B/target Predicted-Side PAE 4-Scalar Export & GT-Perturbation Invariance**:
     - Corrupts `atom_array.coord` (`N(1234.5, 500)`) and sets `atom_array.is_resolved = False` on `1a1t` (RNP)
       and `4kyy` (Pure RNA) before input anchor extraction & inference -> asserts **exact `0.0` diff** across
       `pred_coords` and ALL 9 scalar arrays (`ranking_scores, ptm, iptm, gpde, plddt_mean_0_100,
       pred_iface_mean_pae, pred_iface_p25_pae, rna_prot_mean_pae, rna_mean_plddt`)!
     - Asserts `pred_iface_pae_present == True` on `1a1t` (RNP) and `False` on `4kyy` (Pure RNA), all finite!
  4. **`--run_pure_repair 1` Secondary Readout Chaining**:
     - Runs `physics_repair_v3_pure` (`local_uid`) as strictly secondary readout under `derived_coords_pure/`,
       asserting native `.npz` SHA-256 is 100% UNCHANGED (zero overwrite!) and `chiral_flips == 0`!
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

OUT_ROOT = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w5_eval_v3_and_tfg_pack")
HUB = OUT_ROOT.parent.parent
W3_PANEL = HUB / "node4090/w3_inner84_reranker_topo/panel_inner84_locked.jsonl"
SMOKE_DIR = OUT_ROOT / "smoke_test_2targets"

sys.path.insert(0, str(OUT_ROOT))
import eval_flagship_v3_j2 as ej2  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402


class _SyntheticNonEmptyZeroMSARFMProvider:
    """Deterministic zero-MSA 2D cond provider for Step-0 zero-drift verification BEFORE RFM-v4 finishes training.

    Produces finite, symmetric, non-zero 24-ch pair tensors on RNA tokens so `has_2d == True` is actively exercised
    through `base.adapter` + `base.prediff`, verifying that Step-0 zero-init weights guarantee 0.0 drift!
    """

    def build_cond(
        self,
        *,
        pdb_id: str,
        orig_n_rna_chains: int,
        n_tokens: int,
        token_is_rna: np.ndarray,
        token_asym_id: np.ndarray,
        token_entity_seq_sha,
        token_orig_res_pos: np.ndarray,
        enabled: bool = True,
        slot_tag: str = "",
        corrupt_rng=None,
        p_corrupt: float = 0.0,
    ) -> Dict[str, Any]:
        is_rna = np.asarray(token_is_rna, dtype=bool)
        L = int(n_tokens)
        if not enabled or int(is_rna.sum()) < 4:
            return {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False, "prior_source": "off", "rfm_used": False}
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(pdb_id.encode()).digest()[:8], "little"))
        pair = np.zeros((L, L, 24), dtype=np.float32)
        valid = np.zeros((L, L), dtype=np.float32)
        r_idx = np.flatnonzero(is_rna)
        sub = rng.normal(0.0, 0.25, size=(len(r_idx), len(r_idx), 24)).astype(np.float32)
        sub = 0.5 * (sub + np.transpose(sub, (1, 0, 2)))
        pair[np.ix_(r_idx, r_idx)] = sub
        vsub = np.ones((len(r_idx), len(r_idx)), dtype=np.float32)
        np.fill_diagonal(vsub, 0.0)
        valid[np.ix_(r_idx, r_idx)] = vsub
        return {
            "rfm_pair": torch.from_numpy(pair),
            "rfm_valid": torch.from_numpy(valid),
            "rna_2d_available": True,
            "prior_source": "step0_smoke_nonempty_zero_msa_2d",
            "rfm_used": True,
            "corrupted": False,
            "swap_frac": 0.0,
        }


def _compare_npz(p_a: Path, p_b: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with np.load(p_a, allow_pickle=False) as za, np.load(p_b, allow_pickle=False) as zb:
        assert sorted(za.files) == sorted(zb.files), f"NPZ key mismatch: {za.files} vs {zb.files}"
        for k in sorted(za.files):
            a, b = za[k], zb[k]
            if a.dtype == np.bool_:
                assert bool(np.array_equal(a, b)), f"Bool mismatch on {k}"
                out[k] = 0.0
            else:
                out[k] = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return out


def main() -> None:
    t0 = time.perf_counter()
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    # Select 2 short public `inner_train` targets (`<=256`): 4kyy (Pure RNA L=41) + 1a1t (RNP L=77)
    all_w3 = [json.loads(l) for l in W3_PANEL.open("r", encoding="utf-8") if l.strip()]
    by_pdb = {str(r["pdb_id"]).lower(): r for r in all_w3}
    panel = [by_pdb["4kyy"], by_pdb["1a1t"]]
    for r in panel:
        assert int(r["n_tokens"]) <= 256 and str(r["release_date"]) <= "2025-06-30"
    panel_p = SMOKE_DIR / "smoke_panel_2targets.jsonl"
    panel_p.write_text("\n".join(json.dumps(r) for r in panel) + "\n", encoding="utf-8")

    rnet2_prov = rnet_s.RNet2CacheProvider(ej2.DEFAULT_RNET2_OLD, ej2.DEFAULT_RNET2_DELTA)
    synth_rfm = _SyntheticNonEmptyZeroMSARFMProvider()

    # 1. Baseline: Raw Protenix V1-0630 host (use_rfm=False, use_rnet2=False)
    print("=== [TEST 1A] Raw Protenix V1-0630 Host Baseline ===", flush=True)
    m_raw, cfg, meta_raw = ej2.build_flagship_j2_model(
        ckpt_path=None, device=device, use_rfm=False, use_rnet2=False, prebuild_tbm=False
    )
    res_raw = ej2.infer_and_optionally_score_panel(
        panel,
        model=m_raw,
        cfg=cfg,
        model_meta=meta_raw,
        out_dir=SMOKE_DIR,
        tag="smoke_raw_host",
        seed_prefix="W5_SMOKE_V3_J2",
        device=device,
        n_cycle=10,
        n_sample=2,
        n_step=200,
        enable_rna_msa=True,
        rfm_provider=None,
        rnet2_provider=None,
        enable_tbm=False,
        run_pure_repair=False,
        score_gt=True,
        large_token_threshold=800,
    )
    del m_raw
    torch.cuda.empty_cache()

    # 2. Step-0 UnifiedFlagshipV3J2Model (use_rfm=True w/ non-empty 2D + use_rnet2=True S-only + dormant TBM + pure repair!)
    print("=== [TEST 1B + 3] Step-0 UnifiedFlagshipV3J2Model (RFM ON + RNet2 S-only ON + Pure Repair) ===", flush=True)
    m_j2, cfg, meta_j2 = ej2.build_flagship_j2_model(
        ckpt_path=None, device=device, use_rfm=True, use_rnet2=True, prebuild_tbm=True
    )
    res_j2 = ej2.infer_and_optionally_score_panel(
        panel,
        model=m_j2,
        cfg=cfg,
        model_meta=meta_j2,
        out_dir=SMOKE_DIR,
        tag="smoke_step0_j2_full",
        seed_prefix="W5_SMOKE_V3_J2",
        device=device,
        n_cycle=10,
        n_sample=2,
        n_step=200,
        enable_rna_msa=True,
        rfm_provider=synth_rfm,
        rnet2_provider=rnet2_prov,
        enable_tbm=False,
        run_pure_repair=True,
        score_gt=True,
        large_token_threshold=800,
    )

    # Assert Step-0 zero-drift against Raw host AND active RNet2 S-only (ZERO z!) AND active 2D path!
    step0_diffs: Dict[str, Any] = {}
    for r_j2 in res_j2["records"]:
        pdb = r_j2["pdb_id"]
        assert r_j2["trunk_diag"]["has_2d"] is True, f"2D path was not exercised on {pdb}!"
        assert r_j2["trunk_diag"]["rnet2_s_applied"] is True, f"RNet2 S-only was not applied on {pdb}!"
        assert r_j2["trunk_diag"]["rnet2_z_allocated"] is False
        assert r_j2["trunk_diag"]["tbm_applied"] is False
        p_raw = SMOKE_DIR / "predictions/smoke_raw_host" / f"{pdb}.npz"
        p_j2 = SMOKE_DIR / "predictions/smoke_step0_j2_full" / f"{pdb}.npz"
        diffs = _compare_npz(p_raw, p_j2)
        step0_diffs[pdb] = diffs
        assert all(v == 0.0 for v in diffs.values()), f"Step-0 drift detected on {pdb}: {diffs}"

        # Assert pure_repair_secondary did NOT overwrite native NPZ and had 0 chiral flips!
        assert ej2._file_sha256(p_j2) == r_j2["pred_npz_sha256"]
        assert r_j2["pure_repair_secondary"]["chiral_flips_sum"] == 0
        assert Path(r_j2["pure_repair_secondary"]["repaired_npz"]).is_file()
        assert Path(r_j2["pure_repair_secondary"]["repaired_npz"]).resolve() != p_j2.resolve()
    print(f"[PASS] Test 1 (Step-0 Zero-Drift) & Test 3 (Pure Repair Secondary): {step0_diffs}", flush=True)

    # 3. Test 2: `ema_eval.pt` exact round-trip load verification!
    print("=== [TEST 2] ema_eval.pt Round-Trip Save/Load Verification ===", flush=True)
    with tempfile.TemporaryDirectory(dir=SMOKE_DIR) as td:
        ema_p = Path(td) / "ema_eval.pt"
        ema_payload = {
            "version": "rnapro_v3.ddp.1",
            "ema_only": True,
            "step": 0,
            "frozen_sha256": str(m_j2.frozen_sha256),
            "contract": {"config": {"arm": "smoke_ema_roundtrip", "use_rfm": True, "use_rnet2": True, "prebuild_tbm": True}},
            "ema": {k: v.detach().cpu().clone() for k, v in m_j2.trainable_state_dict().items()},
        }
        torch.save(ema_payload, ema_p)
        del m_j2
        torch.cuda.empty_cache()

        m_rt, cfg, meta_rt = ej2.build_flagship_j2_model(
            ckpt_path=ema_p, device=device, use_rfm=False, use_rnet2=False, prebuild_tbm=False
        )
        assert meta_rt["use_rfm"] is True and meta_rt["use_rnet2_s_only"] is True and meta_rt["prebuild_tbm"] is True
        ej2.infer_and_optionally_score_panel(
            [by_pdb["1a1t"]],
            model=m_rt,
            cfg=cfg,
            model_meta=meta_rt,
            out_dir=SMOKE_DIR,
            tag="smoke_ema_rt",
            seed_prefix="W5_SMOKE_V3_J2",
            device=device,
            n_cycle=10,
            n_sample=2,
            n_step=200,
            enable_rna_msa=True,
            rfm_provider=synth_rfm,
            rnet2_provider=rnet2_prov,
            enable_tbm=False,
            run_pure_repair=False,
            score_gt=False,
            large_token_threshold=800,
        )
    ema_rt_diff = _compare_npz(
        SMOKE_DIR / "predictions/smoke_step0_j2_full/1a1t.npz",
        SMOKE_DIR / "predictions/smoke_ema_rt/1a1t.npz",
    )
    assert all(v == 0.0 for v in ema_rt_diff.values()), f"EMA roundtrip drift: {ema_rt_diff}"
    print(f"[PASS] Test 2 (ema_eval.pt Round-Trip): {ema_rt_diff}", flush=True)

    # 4. Test 4: Strict GT-Perturbation Invariance on 4-Scalar Predicted-Side PAE Export!
    print("=== [TEST 4] GT-Perturbation Invariance on 4-Scalar PAE Export (4kyy + 1a1t) ===", flush=True)
    from t001_dataset import T001BioassemblyFeaturizer

    orig_load = T001BioassemblyFeaturizer.load_bioassembly

    def _corrupted_bio_loader(path: Path):
        bio = orig_load(path)
        aa = bio["atom_array"]
        rng = np.random.default_rng(20261230)
        aa.coord = rng.normal(loc=1234.5, scale=500.0, size=aa.coord.shape).astype(np.float32)
        if hasattr(aa, "is_resolved"):
            aa.is_resolved = np.zeros_like(aa.is_resolved, dtype=bool)
        return bio

    try:
        T001BioassemblyFeaturizer.load_bioassembly = staticmethod(_corrupted_bio_loader)
        ej2.infer_and_optionally_score_panel(
            panel,
            model=m_rt,
            cfg=cfg,
            model_meta=meta_rt,
            out_dir=SMOKE_DIR,
            tag="smoke_gt_perturbed",
            seed_prefix="W5_SMOKE_V3_J2",
            device=device,
            n_cycle=10,
            n_sample=2,
            n_step=200,
            enable_rna_msa=True,
            rfm_provider=synth_rfm,
            rnet2_provider=rnet2_prov,
            enable_tbm=False,
            run_pure_repair=False,
            score_gt=False,
            large_token_threshold=800,
        )
    finally:
        T001BioassemblyFeaturizer.load_bioassembly = orig_load

    gt_pert_diffs: Dict[str, Any] = {}
    pae4_values: Dict[str, Any] = {}
    for pdb, exp_pres in (("4kyy", False), ("1a1t", True)):
        p_clean = SMOKE_DIR / "predictions/smoke_step0_j2_full" / f"{pdb}.npz"
        p_pert = SMOKE_DIR / "predictions/smoke_gt_perturbed" / f"{pdb}.npz"
        d = _compare_npz(p_clean, p_pert)
        gt_pert_diffs[pdb] = d
        assert all(v == 0.0 for v in d.values()), f"GT LEAKAGE on {pdb}: {d}"
        with np.load(p_clean, allow_pickle=False) as zc:
            assert bool(zc["pred_iface_pae_present"].item()) == exp_pres
            pae4_values[pdb] = {
                k: (bool(zc[k].item()) if zc[k].dtype == np.bool_ else [round(float(x), 4) for x in zc[k].tolist()])
                for k in ("pred_iface_pae_present", "pred_iface_mean_pae", "pred_iface_p25_pae", "rna_prot_mean_pae", "rna_mean_plddt", "iptm", "ranking_scores")
            }
            if exp_pres:
                assert all(x > 0.0 for x in zc["pred_iface_mean_pae"].tolist())
                assert all(x > 0.0 for x in zc["rna_prot_mean_pae"].tolist())
            assert all(x > 0.0 for x in zc["rna_mean_plddt"].tolist())

    del m_rt
    torch.cuda.empty_cache()

    report = {
        "ticket": "W5_4090_EVAL_V3_HARNESS_AND_TFG_DISTILL_PACK",
        "eval_engine_path": str(OUT_ROOT / "eval_flagship_v3_j2.py"),
        "eval_engine_sha256": ej2._file_sha256(OUT_ROOT / "eval_flagship_v3_j2.py"),
        "targets_tested": [{"pdb_id": r["pdb_id"], "domain": r["domain"], "n_tokens": r["n_tokens"], "release_date": r["release_date"]} for r in panel],
        "tests": {
            "test1_step0_zero_drift_vs_raw_host": {"passed": True, "max_diffs": step0_diffs},
            "test2_ema_eval_pt_roundtrip": {"passed": True, "max_diffs": ema_rt_diff},
            "test3_pure_repair_secondary_non_overwrite": {
                "passed": True,
                "summaries": {r["pdb_id"]: r["pure_repair_secondary"] for r in res_j2["records"]},
            },
            "test4_pae4_gt_perturbation_invariance": {"passed": True, "max_diffs": gt_pert_diffs, "pae4_values": pae4_values},
            "test5_rnet2_s_only_zero_z": {
                "passed": True,
                "trunk_diags": {r["pdb_id"]: r["trunk_diag"] for r in res_j2["records"]},
            },
        },
        "all_tests_passed": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    ej2._atomic_write_json(SMOKE_DIR / "smoke_verification_report.json", report)
    print(f"=== ALL 5 SMOKE TESTS PASSED ({report['elapsed_s']}s) ===", flush=True)
    print(json.dumps(pae4_values, indent=2), flush=True)


if __name__ == "__main__":
    main()
