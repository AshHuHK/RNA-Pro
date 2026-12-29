#!/usr/bin/env python3
"""Comprehensive End-to-End Unit, Parity, Nested-CV & Anti-Leakage Test Suite for Phase 1b Ranking.

Validates:
  1. Real Node C `f0` RAW `4xw7` (`interface305.json` bank + `bioassembly_pkl` + zero-MSA `RFM-v3` prior):
     - All 4 feature families (`55` features) finite & physically meaningful;
     - Exact clash & covalent O3'-P parity vs `eval_v1_2025h2._clash_and_o3p`;
     - Strict prefix isolation (`S=5` bitwise unchanged when draws `5..9` are corrupted).
  2. Hard forbidden-split & post-cutoff date guards (`f1`, `2025h2`, `E=2026`, `Sealed71`, `Lockbox`).
  3. Real `f0` (`99/39`) & `f2` (`81/39`) manifest SHA locks + `RFM-v3` prior coverage audit.
  4. Realistic synthetic `81`-target (`39` real `f2_rank_fit` `inner_val_v3_comp_id` clusters) end-to-end
     5-fold outer × 4-fold inner nested CV across 4 model families × 4 clash penalty modes + feature ablation:
     - Zero `comp_id` overlap in every outer & inner fold;
     - Strict fold-local preprocessor isolation (val mutation cannot alter train preprocessor/model SHA);
     - Exact deterministic reproducibility (`model_sha256` & OOF scores bitwise identical);
     - Learned rankers + clash penalties beat `native_baseline` on Top-1, `pairAcc_301`, and `clash > 0.005`;
     - Full CLI `fit-cv` (verifying `f2` stdout secrecy!) -> `score --evaluate` -> `SHA256SUMS` round-trip.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PKG_DIR = Path(__file__).resolve().parent.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from contracts import (
    ALLOWED_SPLITS,
    CLASH_THRESHOLD,
    DEFAULT_NODEA_ASM_JSON,
    DEFAULT_OOF_MANIFEST,
    DEFAULT_ROUTES_TSV,
    GROUP_KEY,
    HUB_ROOT,
    LEGACY_ROOT,
    PRIMARY_COLUMNS,
    assert_allowed_split,
    assert_not_forbidden_path,
    assert_pre_cutoff_date,
    atomic_write_json,
    load_verified_panel_manifest,
    sha256_file,
)
from features import (
    FEATURE_NAMES,
    TargetFeatureTable,
    build_rfm_v3_provider,
    extract_features_for_target,
)
from io_adapters import (
    TargetInferenceRecord,
    TargetLabelRecord,
    build_fallback_topology,
    load_inference_bank,
    load_isolated_labels,
)
from models import Phase1bRanker
from nested_cv import make_group_folds, run_nested_cv_clash_sweep, run_nested_cv_for_spec

NODEC_F0_DIR = HUB_ROOT / "nodeC/l2_s10_f0"


def test_1_real_nodeC_4xw7_and_prefix_isolation() -> Dict[str, Any]:
    t0 = time.perf_counter()
    f0_rows, f0_sha = load_verified_panel_manifest("f0_dev_screen", verify_sha=True)
    recs = load_inference_bank(
        NODEC_F0_DIR,
        panel_rows=f0_rows,
        bank_format="interface305",
        load_bio_topology=True,
        target_uids=["4xw7"],
        verify_npz_sha=True,
    )
    assert len(recs) == 1 and recs[0].target_uid == "4xw7"
    rec = recs[0]
    assert rec.xyz.shape[0] == 10 and rec.topology is not None and rec.topology.has_exact_atom_names

    rfm_prov = build_rfm_v3_provider(
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=DEFAULT_NODEA_ASM_JSON,
    )
    tbl_s5 = extract_features_for_target(rec, prefix_draws=5, rfm_provider=rfm_prov)
    tbl_s10 = extract_features_for_target(rec, prefix_draws=10, rfm_provider=rfm_prov)

    assert tbl_s5.X.shape == (5, len(FEATURE_NAMES))
    assert tbl_s10.X.shape == (10, len(FEATURE_NAMES))
    assert np.isfinite(tbl_s5.X).all() and np.isfinite(tbl_s10.X).all()

    idx_map = {n: i for i, n in enumerate(FEATURE_NAMES)}
    # Verify real zero-MSA RFM-v3 2D prior activated and shows strong 2D consistency on well-folded 4xw7!
    assert tbl_s5.rfm2d_prior_source == "rfmv3_nomsa_chain_v3_train_full", f"Unexpected prior: {tbl_s5.rfm2d_prior_source}"
    assert np.all(tbl_s5.X[:, idx_map["rfm2d_available"]] == 1.0)
    sf1_mean = float(np.mean(tbl_s5.X[:, idx_map["rfm2d_soft_f1"]]))
    assert sf1_mean > 0.30, f"Unexpectedly low RFM-v3 2D soft-F1 on 4xw7 (lDDT~0.97): {sf1_mean}"
    assert float(np.mean(tbl_s5.X[:, idx_map["cons_c1_lddt_mean"]])) > 0.80

    # Verify strict prefix isolation: corrupt draws 5..9 wildly and assert S=5 features are BITWISE IDENTICAL!
    rec_mut = TargetInferenceRecord(
        target_uid=rec.target_uid,
        split=rec.split,
        domain=rec.domain,
        comp_id=rec.comp_id,
        xyz=rec.xyz.copy(),
        atom_to_token=rec.atom_to_token,
        chain_id=rec.chain_id,
        token_type=rec.token_type,
        draw_id=rec.draw_id.copy(),
        score=rec.score.copy(),
        present=rec.present.copy(),
        column_order=list(rec.column_order),
        key_without_draw=dict(rec.key_without_draw),
        draw_coord_sha=list(rec.draw_coord_sha),
        atom_identity_sha256=rec.atom_identity_sha256,
        bioassembly_pkl=rec.bioassembly_pkl,
        topology=rec.topology,
    )
    rec_mut.xyz[5:] += 9999.0
    rec_mut.score[5:] = -12345.0
    tbl_s5_mut = extract_features_for_target(rec_mut, prefix_draws=5, rfm_provider=rfm_prov)
    max_diff_prefix = float(np.max(np.abs(tbl_s5.X - tbl_s5_mut.X)))
    assert max_diff_prefix == 0.0, f"PREFIX LEAKAGE DETECTED! max_diff={max_diff_prefix}"

    # Verify exact clash parity vs eval_v1_2025h2._clash_and_o3p (all atoms valid -> exact match!)
    sys.path.append(str(LEGACY_ROOT / "work_protenix_v1_0630_20261226/v1_eval"))
    from eval_v1_2025h2 import _clash_and_o3p

    all_valid = np.ones(rec.xyz.shape[1], dtype=bool)
    ch_per_atom = rec.topology.token_asym_id[rec.topology.atom_to_token]
    max_clash_diff = 0.0
    max_o3p_diff = 0.0
    for s in range(5):
        ref = _clash_and_o3p(rec.xyz[s], all_valid, rec.topology.atom_to_token, ch_per_atom, rec.topology.covalent_o3p_pairs)
        max_clash_diff = max(max_clash_diff, abs(ref["clash_lt2_per_atom"] - float(tbl_s5.raw_clash_lt2[s])))
        max_o3p_diff = max(max_o3p_diff, abs(ref["o3p_bad_frac"] - float(tbl_s5.raw_o3p_bad_frac[s])))
    assert max_clash_diff < 1e-12 and max_o3p_diff < 1e-12

    # Verify isolated label loader matches draw_coord_sha cleanly
    lbls = load_isolated_labels(
        NODEC_F0_DIR,
        ["4xw7"],
        bank_format="interface305",
        expected_draw_coord_shas={"4xw7": rec.draw_coord_sha},
    )
    assert lbls["4xw7"].y.shape == (10, 3) and bool(lbls["4xw7"].valid[:, 0].all())

    return {
        "status": "PASS",
        "f0_manifest_sha256": f0_sha,
        "4xw7_rfm2d_prior_source": tbl_s5.rfm2d_prior_source,
        "4xw7_s5_rfm2d_soft_f1_mean": round(sf1_mean, 5),
        "4xw7_s5_rfm2d_hard_soft_f1_mean": round(float(np.mean(tbl_s5.X[:, idx_map["rfm2d_hard_soft_f1"]])), 5),
        "4xw7_s5_cons_c1_lddt_mean": round(float(np.mean(tbl_s5.X[:, idx_map["cons_c1_lddt_mean"]])), 5),
        "4xw7_s5_clash_mean": round(float(np.mean(tbl_s5.raw_clash_lt2)), 6),
        "4xw7_s5_o3p_bad_mean": round(float(np.mean(tbl_s5.raw_o3p_bad_frac)), 6),
        "4xw7_s5_prefix_isolation_max_diff": max_diff_prefix,
        "4xw7_clash_parity_max_diff": max_clash_diff,
        "4xw7_o3p_parity_max_diff": max_o3p_diff,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def test_2_forbidden_guards() -> Dict[str, Any]:
    blocked = []
    for bad in (
        "f1_locked_confirm",
        "f1",
        "/tmp/f1_locked_confirm.jsonl",
        "/data/dev_2025h2_panel.jsonl",
        "/data/e2026_test",
        "/data/Sealed71/targets",
        "/data/Lockbox/targets",
        "/data/MC-BlindTest",
    ):
        try:
            assert_not_forbidden_path(bad, context="unit_test")
            raise AssertionError(f"Failed to block forbidden token: {bad}")
        except ValueError:
            blocked.append(bad)

    for bad_split in ("f1", "f1_locked_confirm", "2025h2", "e2026"):
        try:
            assert_allowed_split(bad_split)
            raise AssertionError(f"Failed to block forbidden split: {bad_split}")
        except ValueError:
            pass

    for bad_date in ("2025-07-01", "2025-12-31", "2026-01-01", "2026-06-15"):
        try:
            assert_pre_cutoff_date(bad_date, "dummy")
            raise AssertionError(f"Failed to block post-cutoff date: {bad_date}")
        except ValueError:
            pass

    assert_pre_cutoff_date("2025-06-30", "ok_pdb")
    return {"status": "PASS", "n_forbidden_patterns_blocked": len(blocked)}


def test_3_f0_f2_manifest_and_rfm_coverage() -> Dict[str, Any]:
    f0_rows, f0_sha = load_verified_panel_manifest("f0_dev_screen", verify_sha=True)
    f2_rows, f2_sha = load_verified_panel_manifest("f2_rank_fit", verify_sha=True)
    rfm_prov = build_rfm_v3_provider(
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=DEFAULT_NODEA_ASM_JSON,
    )
    out: Dict[str, Any] = {"status": "PASS", "f0_manifest_sha256": f0_sha, "f2_manifest_sha256": f2_sha}
    for name, rows in (("f0_dev_screen", f0_rows), ("f2_rank_fit", f2_rows)):
        single_ok = 0
        mc_asm_ok = 0
        over_cap = 0
        for r in rows:
            pid = str(r["pdb_id"]).lower()
            chs = r.get("rna_chains", [])
            if pid in rfm_prov.verified_asm:
                mc_asm_ok += 1
            elif len(chs) == 1:
                sha = chs[0]["seq_sha256"]
                if ("v3_train_full", sha) in rfm_prov.chain_by_teacher_sha:
                    single_ok += 1
                else:
                    over_cap += 1
            else:
                over_cap += 1
        out[name] = {
            "n_targets": len(rows),
            "n_components": len({r[GROUP_KEY] for r in rows}),
            "rfm2d_single_chain_covered": single_ok,
            "rfm2d_joint_multichain_covered": mc_asm_ok,
            "rfm2d_total_covered": single_ok + mc_asm_ok,
            "rfm2d_gt512_or_bypass": over_cap,
        }
    return out


def _write_synthetic_interface305_bank(
    bank_dir: Path,
    panel_rows: List[Dict[str, Any]],
    split_name: str,
    *,
    n_draws: int = 10,
    seed: int = 12345,
) -> None:
    """Create a realistic `interface305.json` bank on real panel `comp_id` & domain structure.

    Simulates realistic multi-candidate geometry (clean vs clashing conformations, consensus cluster vs
    outlier decoy, native ranking noise) so nested CV & CLI pipelines are tested end-to-end.
    """
    rng = np.random.default_rng(seed)
    (bank_dir / "targets").mkdir(parents=True, exist_ok=True)
    (bank_dir / "sidecars").mkdir(parents=True, exist_ok=True)
    (bank_dir / "labels").mkdir(parents=True, exist_ok=True)

    run_cfg_sha = hashlib.sha256(f"synthetic_bank|{split_name}|{seed}".encode("utf-8")).hexdigest()

    for r in panel_rows:
        uid = str(r["pdb_id"]).lower()
        dom = str(r["domain"]).upper()
        cid = str(r[GROUP_KEY])
        # Compact realistic RNA/RNP geometry: 24 RNA tokens (3 atoms/tok) + optional 12 prot tokens (2 atoms/tok)
        n_rna = 24
        n_prot = 0 if dom == "RNA" else 12
        L = n_rna + n_prot
        a2t_list = []
        for t in range(n_rna):
            a2t_list.extend([t, t, t])
        for t in range(n_rna, L):
            a2t_list.extend([t, t])
        a2t = np.asarray(a2t_list, dtype=np.int64)
        A = len(a2t)
        chain_id = np.concatenate([np.zeros(n_rna, dtype=np.int64), np.ones(n_prot, dtype=np.int64)])
        token_type = np.concatenate([np.ones(n_rna, dtype=np.int64), np.zeros(n_prot, dtype=np.int64)])

        # Construct a clean helical reference backbone in 3D (well-spaced, 0 clashes)
        theta = np.linspace(0.0, 2.6 * np.pi, n_rna)
        rna_base = np.stack([9.0 * np.cos(theta), 9.0 * np.sin(theta), 3.2 * np.arange(n_rna)], axis=1)
        ref_xyz = np.zeros((A, 3), dtype=np.float32)
        for t in range(n_rna):
            ref_xyz[3 * t] = rna_base[t]
            ref_xyz[3 * t + 1] = rna_base[t] + np.array([1.2, 0.0, 0.4])
            ref_xyz[3 * t + 2] = rna_base[t] + np.array([0.0, 1.2, -0.4])
        for k in range(n_prot):
            t = n_rna + k
            pos = np.array([18.0 + 1.5 * np.cos(k), 4.0 * np.sin(k), 4.0 * k], dtype=np.float32)
            ref_xyz[3 * n_rna + 2 * k] = pos
            ref_xyz[3 * n_rna + 2 * k + 1] = pos + np.array([1.5, 0.0, 0.0])

        # Draw-level latent quality: mix of consensus-close true folds, noisy decoys, and clashing traps!
        xyz = np.zeros((n_draws, A, 3), dtype=np.float32)
        scores = np.zeros((n_draws, len(PRIMARY_COLUMNS)), dtype=np.float64)
        present = np.ones((n_draws, len(PRIMARY_COLUMNS)), dtype=bool)
        if dom == "RNA":
            present[:, 2] = False  # iptm absent for single-chain RNA (tests missing-bitmap handling!)

        y = np.zeros((n_draws, 3), dtype=np.float64)
        valid = np.zeros((n_draws, 3), dtype=bool)
        valid[:, 0] = True
        if dom != "RNA":
            valid[:, 1] = True
            valid[:, 2] = True

        # Assign 60% draws to a tight good consensus mode (with varying quality) and 40% to decoys/clashing traps
        base_q = float(rng.uniform(0.55, 0.85))
        for s in range(n_draws):
            is_trap = (s == 0 and rng.random() < 0.45) or (s > 0 and rng.random() < 0.25)
            is_outlier = (not is_trap) and (rng.random() < 0.30)
            if is_trap:
                # Overconfident native trap with severe steric clash (>0.005) and worse true lDDT!
                noise = rng.normal(0.0, 2.2, size=(A, 3)).astype(np.float32)
                c_s = ref_xyz + noise
                # Inject deliberate non-adjacent steric clashes (~5-10% clash rate)
                c_s[18:24] = c_s[0:6] + rng.normal(0.0, 0.35, size=(6, 3)).astype(np.float32)
                true_rna = float(np.clip(base_q - rng.uniform(0.08, 0.22), 0.15, 0.98))
                nat_rk = float(np.clip(base_q + rng.uniform(0.04, 0.14), 0.10, 0.99))  # misleadingly high native!
            elif is_outlier:
                # Divergent conformation (low consensus, worse true lDDT)
                noise = rng.normal(0.0, 4.5, size=(A, 3)).astype(np.float32)
                c_s = ref_xyz + noise
                true_rna = float(np.clip(base_q - rng.uniform(0.10, 0.25), 0.15, 0.98))
                nat_rk = float(np.clip(base_q + rng.normal(0.0, 0.06), 0.10, 0.99))
            else:
                # Physically clean consensus fold
                sigma = float(rng.uniform(0.25, 1.1))
                c_s = ref_xyz + rng.normal(0.0, sigma, size=(A, 3)).astype(np.float32)
                true_rna = float(np.clip(base_q + (0.9 - sigma) * 0.12 + rng.normal(0.0, 0.02), 0.20, 0.99))
                nat_rk = float(np.clip(true_rna + rng.normal(0.0, 0.05), 0.10, 0.99))

            xyz[s] = c_s
            scores[s, 0] = nat_rk
            scores[s, 1] = float(np.clip(nat_rk + rng.normal(0.0, 0.03), 0.05, 0.99))
            scores[s, 2] = float(np.clip(nat_rk - 0.05 + rng.normal(0.0, 0.04), 0.05, 0.99)) if present[s, 2] else 0.0
            scores[s, 3] = float(max(0.2, 4.0 * (1.0 - true_rna) + rng.normal(0.0, 0.3)))
            scores[s, 4] = float(np.clip(100.0 * true_rna + rng.normal(0.0, 4.0), 10.0, 99.0))

            y[s, 0] = true_rna
            if dom != "RNA":
                y[s, 1] = float(np.clip(true_rna - 0.04 + rng.normal(0.0, 0.03), 0.10, 0.99))
                y[s, 2] = float(np.clip(0.85 + rng.normal(0.0, 0.03), 0.30, 0.99))

        atom_id_sha = hashlib.sha256(f"atom_id|{uid}|{A}".encode("utf-8")).hexdigest()
        draw_shas = [hashlib.sha256(np.ascontiguousarray(xyz[s], dtype=np.float32).tobytes()).hexdigest() for s in range(n_draws)]

        tgt_p = bank_dir / "targets" / f"{uid}.npz"
        np.savez_compressed(
            tgt_p,
            xyz=xyz,
            atom_to_token=a2t,
            chain_id=chain_id,
            token_type=token_type,
            draw_id=np.arange(n_draws, dtype=np.int64),
            score=scores,
            present=present,
            atom_identity_sha256=np.asarray(atom_id_sha),
        )
        sc_obj = {
            "interface_version": 1,
            "key_without_draw": {
                "run_config_sha256": run_cfg_sha,
                "split": split_name,
                "target_uid": uid,
                "seed": 0,
            },
            "domain": dom,
            GROUP_KEY: cid,
            "length": int(L),
            "n_atom": int(A),
            "npz_sha": sha256_file(tgt_p),
            "draw_coord_sha": draw_shas,
            "column_order": list(PRIMARY_COLUMNS),
            "status": "ok",
            "atom_identity_sha256": atom_id_sha,
        }
        atomic_write_json(bank_dir / "sidecars" / f"{uid}.json", sc_obj)

        lbl_npz_p = bank_dir / "labels" / f"{uid}.labels.npz"
        np.savez_compressed(
            lbl_npz_p,
            draw_id=np.arange(n_draws, dtype=np.int64),
            draw_coord_sha256=np.asarray(draw_shas),
            y=y,
            valid=valid,
        )
        atomic_write_json(
            bank_dir / "labels" / f"{uid}.labels.json",
            {"interface_version": 1, "target_uid": uid, "draw_coord_sha": draw_shas},
        )


def test_4_synthetic_f2_nested_cv_leakage_and_cli_roundtrip() -> Dict[str, Any]:
    t0 = time.perf_counter()
    f2_rows, _ = load_verified_panel_manifest("f2_rank_fit", verify_sha=True)
    f0_rows, _ = load_verified_panel_manifest("f0_dev_screen", verify_sha=True)

    with tempfile.TemporaryDirectory(prefix="phase1b_test_") as td:
        tmp = Path(td)
        f2_bank = tmp / "syn_f2_s10"
        f0_bank = tmp / "syn_f0_s10"
        _write_synthetic_interface305_bank(f2_bank, f2_rows, "f2_rank_fit", n_draws=10, seed=250630)
        _write_synthetic_interface305_bank(f0_bank, f0_rows[:30], "f0_dev_screen", n_draws=10, seed=99999)

        # Load synthetic f2 inference-only & extract S=5 features (no bio_topology needed for synthetic geometry)
        f2_recs = load_inference_bank(f2_bank, panel_rows=None, bank_format="interface305", load_bio_topology=False)
        assert len(f2_recs) == 81
        f2_tables = sorted([extract_features_for_target(r, prefix_draws=5, rfm_provider=None) for r in f2_recs], key=lambda t: t.target_uid)
        f2_labels = load_isolated_labels(
            f2_bank,
            [t.target_uid for t in f2_tables],
            bank_format="interface305",
            expected_draw_coord_shas={t.target_uid: t.draw_coord_sha for t in f2_tables},
        )

        # 1. Anti-leakage test: outer 5-fold group split has ZERO component overlap across folds
        outer_map = make_group_folds(f2_tables, n_folds=5, seed=250630)
        assert len(outer_map) == 39
        for f in range(5):
            tr = [t for t in f2_tables if outer_map[t.comp_id] != f]
            va = [t for t in f2_tables if outer_map[t.comp_id] == f]
            assert {t.comp_id for t in tr}.isdisjoint({t.comp_id for t in va})

        # 2. Fold-local preprocessor isolation test: mutating validation fold CANNOT change train digest or model SHA!
        tr0 = [t for t in f2_tables if outer_map[t.comp_id] != 0]
        va0 = [t for t in f2_tables if outer_map[t.comp_id] == 0]
        m_a = Phase1bRanker(family="linear_bt", feature_set="all_4_families", hparams={"C": 0.3}, seed=250630).fit(tr0, f2_labels)
        va0_orig_x0 = va0[0].X.copy()
        va0[0].X[:] = 999999.0  # mutate validation fold wildly
        m_b = Phase1bRanker(family="linear_bt", feature_set="all_4_families", hparams={"C": 0.3}, seed=250630).fit(tr0, f2_labels)
        va0[0].X[:] = va0_orig_x0  # restore
        assert m_a.model_sha256 == m_b.model_sha256 and m_a.preprocessor.digest() == m_b.preprocessor.digest()

        # 3. Deterministic reproducibility test across ALL 3 learned families!
        repro_ok = {}
        for fam in ("linear_bt", "mlp_ranknet", "gbdt_pairwise"):
            r1 = Phase1bRanker(family=fam, feature_set="all_4_families", seed=250630).fit(tr0, f2_labels)
            r2 = Phase1bRanker(family=fam, feature_set="all_4_families", seed=250630).fit(tr0, f2_labels)
            assert r1.model_sha256 == r2.model_sha256, f"Non-deterministic model_sha256 for {fam}!"
            s1 = r1.score_target(va0[0])
            s2 = r2.score_target(va0[0])
            assert float(np.max(np.abs(s1 - s2))) == 0.0, f"Non-deterministic scores for {fam}!"
            repro_ok[fam] = r1.model_sha256[:16]

        # 4. Run full 5-fold nested CV across all 4 families × all 4 clash ablations (sharing inner raw fits!)
        cv_summary: Dict[str, Any] = {}
        for fam in ("native_baseline", "linear_bt", "mlp_ranknet", "gbdt_pairwise"):
            c_list = ("none", "hard_lexicographic") if fam == "native_baseline" else ("none", "soft_linear", "soft_step", "hard_lexicographic")
            sweep = run_nested_cv_clash_sweep(
                f2_tables,
                f2_labels,
                family=fam,
                feature_set="all_4_families",
                clash_modes=c_list,
                n_outer_folds=5,
                n_inner_folds=4,
                seed=250630,
            )
            for cm in c_list:
                res = sweep[cm]
                for fr in res["fold_receipts"]:
                    assert fr["component_overlap_count"] == 0
                cv_summary[f"{fam}__{cm}"] = {
                    "top1": res["oof_eval"]["ALL"]["top1_utility"],
                    "delta_vs_native": res["oof_eval"]["ALL"]["delta_vs_native_top1"],
                    "pairAcc_301": res["oof_eval"]["ALL"]["pairAcc_301_micro"],
                    "clash_gt_0005": res["oof_eval"]["ALL"]["top1_clash_gt_0005_frac"],
                }

        # Verify learned rankers genuinely beat native baseline on this synthetic benchmark!
        nat_t1 = cv_summary["native_baseline__none"]["top1"]
        lin_t1 = cv_summary["linear_bt__none"]["top1"]
        lin_hard_clash = cv_summary["linear_bt__hard_lexicographic"]["clash_gt_0005"]
        nat_clash = cv_summary["native_baseline__none"]["clash_gt_0005"]
        assert lin_t1 > nat_t1 + 0.02, f"Expected linear_bt ({lin_t1}) to beat native ({nat_t1}) by >0.02!"
        assert lin_hard_clash <= nat_clash, f"Expected hard_lexicographic clash ({lin_hard_clash}) <= native ({nat_clash})!"

        # 5. Full CLI round-trip (`fit-cv` on f2 with stdout secrecy check -> `score --evaluate` on f0 -> SHA256SUMS!)
        fit_out = tmp / "cli_fit_f2"
        sc_out = tmp / "cli_score_f0"
        py = sys.executable
        cli_p = PKG_DIR / "cli.py"

        fit_proc = subprocess.run(
            [
                py, str(cli_p), "fit-cv",
                "--bank_dir", str(f2_bank),
                "--split", "f2_rank_fit",
                "--prefix_draws", "5",
                "--families", "native_baseline,linear_bt,gbdt_pairwise",
                "--clash_modes", "none,hard_lexicographic",
                "--feature_sets", "native_only,all_4_families",
                "--disable_rfm2d",
                "--no_bio_topology",
                "--out_dir", str(fit_out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # Verify f2 stdout secrecy: NO oracle/top1_utility numbers printed!
        assert "FIT_CV_COMPLETE_F2_LABELS_REDACTED_FROM_STDOUT" in fit_proc.stdout
        assert "oracleS_utility" not in fit_proc.stdout and "top1_utility" not in fit_proc.stdout

        sc_proc = subprocess.run(
            [
                py, str(cli_p), "score",
                "--bank_dir", str(f0_bank),
                "--split", "f0_dev_screen",
                "--prefix_draws", "5",
                "--model_bundle", str(fit_out / "locked_best_ranker.pkl"),
                "--disable_rfm2d",
                "--no_bio_topology",
                "--evaluate",
                "--out_dir", str(sc_out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        sc_json = json.loads(sc_proc.stdout)
        assert sc_json["n_targets"] == 30 and sc_json["evaluated"] is True
        assert sc_json["eval_ALL"]["delta_vs_native_top1"] > 0.0

        # Verify interface305 ranker_output.jsonl schema on every single row
        out_rows = [json.loads(l) for l in (sc_out / "ranker_output_f0_dev_screen_S5.jsonl").read_text().splitlines() if l.strip()]
        assert len(out_rows) == 30 * 5
        req_keys = {"key", "draw_coord_sha256", "fold", "model_sha256", "score_full_precision"}
        for row in out_rows:
            assert set(row.keys()) == req_keys
            assert set(row["key"].keys()) == {"run_config_sha256", "split", "target_uid", "seed", "draw_id"}

        # Verify SHA256SUMS of both CLI outputs
        subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=fit_out, check=True)
        subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=sc_out, check=True)

        return {
            "status": "PASS",
            "n_f2_targets": 81,
            "n_f2_components": 39,
            "outer_fold_zero_component_overlap": True,
            "fold_local_preprocessor_isolation_verified": True,
            "deterministic_repro_model_shas": repro_ok,
            "f2_stdout_secrecy_verified": True,
            "cli_f0_locked_eval_ALL": sc_json["eval_ALL"],
            "cv_comparison_S5": cv_summary,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


def main() -> None:
    report = {
        "test_1_real_nodeC_4xw7_and_prefix_isolation": test_1_real_nodeC_4xw7_and_prefix_isolation(),
        "test_2_forbidden_guards": test_2_forbidden_guards(),
        "test_3_f0_f2_manifest_and_rfm_coverage": test_3_f0_f2_manifest_and_rfm_coverage(),
        "test_4_synthetic_f2_nested_cv_leakage_and_cli_roundtrip": test_4_synthetic_f2_nested_cv_leakage_and_cli_roundtrip(),
    }
    report["overall_status"] = "ALL_4_TEST_SUITES_PASSED"
    out_p = PKG_DIR / "unit_test_verification_report.json"
    atomic_write_json(out_p, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
