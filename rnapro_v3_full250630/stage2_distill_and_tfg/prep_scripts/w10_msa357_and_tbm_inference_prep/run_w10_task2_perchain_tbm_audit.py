#!/usr/bin/env python3
"""W10 Task 2 Live GPU Audit (`run_w10_task2_perchain_tbm_audit.py`):
Verifies inference-only GPU `search3d v2` (`libsearch3d_v2_tm1_fast_gpu.so`) -> Per-Chain `(asym_id_int, pos1)`
111-col `V2RNATemplateBridge` contract on RTX 4090 with REAL `Protenix V1-0630` host (`e850a6b1...`):
  1. Live GPU `libsearch3d_v2_tm1_fast_gpu.so` alignment probe on real pre-2025-06 RNA C1' traces (`4c40` & `5ud5`).
  2. Fail-closed checks: `training=True` rejected (`RuntimeError`), non-RNA `asym_id_int` rejected (`ValueError`).
  3. Multi-Chain Same-Sequence RNA Homodimer (`4c40`, RNA, L=38, 2 identical copies `asym_id_int=0, 1`, `K=3` real templates):
     - Case A1 (Both copies templated): `W0=0` Step-0 bitwise exact zero-drift (`0.0`); non-zero `W0` -> diagonal
       `(0,0)` & `(1,1)` active (`>0`, `rel_rms <= 0.015`), cross-chain off-diagonal `(0,1)/(1,0)` strictly `0.0`!
     - Case A2 (Partial same-sequence isolation — ONLY `asym_id=0` templated, identical copy `asym_id=1` untemplated):
       non-zero `W0` -> `(0,0)` active (`>0`), untemplated identical copy `(1,1)` strictly `0.0`, cross-chain strictly `0.0`!
     - Case A3 (Perturbation non-interference): mutating `asym_id=1`'s template leaves `(0,0)` delta bitwise identical (`0.0`)!
  4. RNP Assembly (`5ud5`, RNP, L=182, protein L=110 + RNA L=72, `K=4` real templates):
     - Full trunk `W0=0` Step-0 bitwise exact zero-drift (`0.0`)!
     - Non-zero `W0` -> RNA diagonal support active (`>0`, `rel_rms <= 0.015`), ALL protein-protein, protein-RNA,
       RNA-protein, and unmapped RNA off-support pairs strictly `max_abs == 0.0`!
     - Zero-geom negative control (`zero_geom_control=True`): columns `0..38` and `104..106` strictly `0.0`!
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W10_DIR = HUB / "node4090/w10_msa357_and_tbm_inference_prep"
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
P348 = LEGACY / "group_sync_20261218/work_codex2/phase0_348/freeze01"
TBM_ACCEPTED_ROOT = P348 / "tbm/accepted/89609ec8beeebd308713646bb46c61cc3e7487ea56300ce4dfca667e9452b8b6"

for _p in (str(W10_DIR), str(W5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_flagship_v3_j2 as base_ej2  # noqa: E402
import perchain_tbm_bridge_adapter as pc_tbm  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
from m0_rna_msa_eval import MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer  # noqa: E402
from v2_bridge import features111_v2  # noqa: E402


def _move_ifd_to_dev(ifd_cpu: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in ifd_cpu.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif k == "rna_tpl_blocks":
            out[k] = [
                {bk: (bv.to(device) if torch.is_tensor(bv) else bv) for bk, bv in blk.items()}
                for blk in v
            ]
        else:
            out[k] = v
    return out


def _extract_chain_c1p_xyz(bio: Dict[str, Any], target_aid: int) -> np.ndarray:
    ta, aa = bio["token_array"], bio["atom_array"]
    ca = aa[ta.get_annotation("centre_atom_index")]
    is_rna = ca.is_rna.astype(bool)
    aids = ca.asym_id_int.astype(np.int64)
    c1_mask = pc_tbm._extract_c1p_center_mask(ta, aa)
    sel = np.flatnonzero(is_rna & (aids == int(target_aid)) & c1_mask)
    pts = []
    for t in sel:
        c_idx = int(ta.get_annotation("centre_atom_index")[t])
        if str(aa.atom_name[c_idx]).strip() == "C1'":
            pts.append(aa.coord[c_idx])
        else:
            for a_i in ta[t].atom_indices:
                if str(aa.atom_name[a_i]).strip() == "C1'":
                    pts.append(aa.coord[a_i])
                    break
    return np.asarray(pts, dtype=np.float32)


def _load_real_payload(
    tbm_index: Dict[str, Any],
    key: str,
    *,
    asym_id_int: int,
    expected_seq_sha: str,
) -> pc_tbm.PerChainTemplatePayload:
    meta = tbm_index[key]
    assert meta["seq_sha256"] == expected_seq_sha, f"seq_sha mismatch for {key}"
    npz_p = TBM_ACCEPTED_ROOT / meta["relpath"]
    return pc_tbm.PerChainTemplatePayload.from_npz(
        asym_id_int=asym_id_int,
        seq_sha256=expected_seq_sha,
        meta=meta,
        npz_path=npz_p,
    )


def _run_trunk_step0_check(
    model: base_ej2.UnifiedFlagshipV3J2Model,
    ifd_with_tbm: Dict[str, Any],
    ifd_without_tbm: Dict[str, Any],
    samp: Dict[str, Any],
    pdb: str,
    device: torch.device,
    n_cycle: int = 2,
) -> Dict[str, Any]:
    L = int(len(ifd_without_tbm["token_index"]))
    rna_tok = extract_rna_token_mask(ifd_without_tbm, L)
    chain = ifd_without_tbm["asym_id"]
    has_prot = bool(samp["orig_has_protein"])
    msa_tape_0 = MSADrawTape(len(ifd_without_tbm["msa"]), n_cycle, f"W10_TBM_STEP0|{pdb}", 16384, 1)
    msa_tape_1 = MSADrawTape(len(ifd_with_tbm["msa"]), n_cycle, f"W10_TBM_STEP0|{pdb}", 16384, 1)
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        _, s0, z0, _, _, _, d0 = base_ej2.forward_trunk_j2_long_safe(
            model, ifd_without_tbm, rna_tok, chain, samp["cond_2d"], None,
            has_protein_context=has_prot, n_cycle=n_cycle, depth_feat=float(samp["depth_feat"]),
            enable_tbm=False, msa_tape=msa_tape_0, device=device, chunk_size=None,
        )
        _, s1, z1, _, _, _, d1 = base_ej2.forward_trunk_j2_long_safe(
            model, ifd_with_tbm, rna_tok, chain, samp["cond_2d"], None,
            has_protein_context=has_prot, n_cycle=n_cycle, depth_feat=float(samp["depth_feat"]),
            enable_tbm=True, msa_tape=msa_tape_1, device=device, chunk_size=None,
        )
        s_diff = float((s1 - s0).abs().max().item())
        z_diff = float((z1 - z0).abs().max().item())
        s_bitwise = bool(torch.equal(s1.contiguous().view(torch.uint8), s0.contiguous().view(torch.uint8)))
        z_bitwise = bool(torch.equal(z1.contiguous().view(torch.uint8), z0.contiguous().view(torch.uint8)))
    assert d0["tbm_applied"] is False and d1["tbm_applied"] is True
    assert s_diff == 0.0 and z_diff == 0.0 and s_bitwise and z_bitwise, f"Step-0 TBM drift on {pdb}!"
    return {
        "tbm_applied_off": bool(d0["tbm_applied"]),
        "tbm_applied_on": bool(d1["tbm_applied"]),
        "s_star_max_abs_diff": s_diff,
        "z_diff_max_abs_diff": z_diff,
        "s_star_bitwise_exact": s_bitwise,
        "z_diff_bitwise_exact": z_bitwise,
        "z_post_ref": z0.detach().clone(),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    tbm_index = json.loads((TBM_ACCEPTED_ROOT / "index.json").read_text())

    cat_by_pdb = {}
    for ln in (P348 / "catalog.jsonl").open():
        if not ln.strip():
            continue
        o = json.loads(ln)
        p = o["pdb_id"].lower()
        if p in ("4c40", "5ud5"):
            cat_by_pdb[p] = o
    assert set(cat_by_pdb) == {"4c40", "5ud5"}

    banned, _ban_sha = pworker.load_ban_future_250630()
    feat = T001BioassemblyFeaturizer(
        rfm_provider=None,
        banned_template_pdbs=banned,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=base_ej2.GLOBAL_CUTOFF_DATE,
    )

    bio_4c40 = feat.load_bioassembly(Path(cat_by_pdb["4c40"]["bioassembly_pkl"]))
    bio_5ud5 = feat.load_bioassembly(Path(cat_by_pdb["5ud5"]["bioassembly_pkl"]))

    samp_4c40 = feat.build_sample(
        bio_4c40, domain="RNA", crop_size=100000, full_max_tokens=100000,
        slot_seed_tag="W10_TBM|4c40", training=False, rnp_interface_safe_crop=False,
        force_rna_msa=False, include_gt_labels=False,
    )
    samp_5ud5 = feat.build_sample(
        bio_5ud5, domain="RNP", crop_size=100000, full_max_tokens=100000,
        slot_seed_tag="W10_TBM|5ud5", training=False, rnp_interface_safe_crop=False,
        force_rna_msa=False, include_gt_labels=False,
    )
    ifd_4c40_base = dict(samp_4c40["input_feature_dict"])
    ifd_4c40_base.pop("bond_mask", None)
    ifd_5ud5_base = dict(samp_5ud5["input_feature_dict"])
    ifd_5ud5_base.pop("bond_mask", None)

    bind_4c40 = pc_tbm.extract_bioassembly_token_bindings(bio_4c40, feat, samp_4c40)
    bind_5ud5 = pc_tbm.extract_bioassembly_token_bindings(bio_5ud5, feat, samp_5ud5)

    # Identify exact RNA asym_id_ints & seq_shas
    rna_aids_4c40 = sorted({int(a) for a in bind_4c40["token_asym_id"][bind_4c40["token_is_rna"]]})
    assert len(rna_aids_4c40) == 2, f"Expected 2 RNA chains in 4c40, got {rna_aids_4c40}"
    sha_4c40 = cat_by_pdb["4c40"]["rna_chains"][0]["seq_sha256"]
    assert cat_by_pdb["4c40"]["rna_chains"][1]["seq_sha256"] == sha_4c40, "4c40 must be same-sequence homodimer"

    rna_aids_5ud5 = sorted({int(a) for a in bind_5ud5["token_asym_id"][bind_5ud5["token_is_rna"]]})
    prot_aids_5ud5 = sorted({int(a) for a in bind_5ud5["token_asym_id"][~bind_5ud5["token_is_rna"]]})
    assert len(rna_aids_5ud5) == 1 and len(prot_aids_5ud5) >= 1
    sha_5ud5 = cat_by_pdb["5ud5"]["rna_chains"][0]["seq_sha256"]

    # Load real 111-col accepted template payloads (`6q8v_ce7e8b6688ff4962` K=3, `8upy_06baa57c0720aa5a` K=4)
    pay_4c40_a = _load_real_payload(tbm_index, "6q8v_ce7e8b6688ff4962", asym_id_int=rna_aids_4c40[0], expected_seq_sha=sha_4c40)
    pay_4c40_b = _load_real_payload(tbm_index, "6q8v_ce7e8b6688ff4962", asym_id_int=rna_aids_4c40[1], expected_seq_sha=sha_4c40)
    pay_5ud5 = _load_real_payload(tbm_index, "8upy_06baa57c0720aa5a", asym_id_int=rna_aids_5ud5[0], expected_seq_sha=sha_5ud5)

    # 1. Live GPU `libsearch3d_v2_tm1_fast_gpu.so` probe on real pre-2025-06 C1' traces (`4c40` & `5ud5`)
    q_4c40_xyz = _extract_chain_c1p_xyz(bio_4c40, rna_aids_4c40[0])
    t_4c40_mask = pay_4c40_a.arrays["atom_mask"][0, :, 2].astype(bool)
    t_4c40_xyz = pay_4c40_a.arrays["coords"][0, t_4c40_mask, 2].astype(np.float32)

    q_5ud5_xyz = _extract_chain_c1p_xyz(bio_5ud5, rna_aids_5ud5[0])
    t_5ud5_mask = pay_5ud5.arrays["atom_mask"][0, :, 2].astype(bool)
    t_5ud5_xyz = pay_5ud5.arrays["coords"][0, t_5ud5_mask, 2].astype(np.float32)

    gpu_search3d_probe = pc_tbm.run_gpu_search3d_v2_tm1_fast_probe([
        (q_4c40_xyz, t_4c40_xyz),
        (q_5ud5_xyz, t_5ud5_xyz),
    ])
    for pr in gpu_search3d_probe["pairs"]:
        assert np.isfinite(pr["fine_tm"]) and pr["fine_tm"] >= pr["coarse_tm"] > 0.0
        assert pr["orthogonal_error"] < 1e-6 and pr["det_error"] < 1e-6

    # 2. Fail-closed contract checks
    training_blocked = False
    try:
        pc_tbm.attach_perchain_templates_inference_only(
            ifd_4c40_base, pdb_id="4c40", chain_templates_by_asym={rna_aids_4c40[0]: pay_4c40_a},
            training=True, **bind_4c40,
        )
    except RuntimeError:
        training_blocked = True
    assert training_blocked

    non_rna_aid_blocked = False
    try:
        bad_pay = pc_tbm.PerChainTemplatePayload(
            asym_id_int=prot_aids_5ud5[0], seq_sha256=sha_5ud5,
            chain_length=pay_5ud5.chain_length, npz_path=pay_5ud5.npz_path,
            meta=pay_5ud5.meta, arrays=pay_5ud5.arrays,
        )
        pc_tbm.attach_perchain_templates_inference_only(
            ifd_5ud5_base, pdb_id="5ud5", chain_templates_by_asym={prot_aids_5ud5[0]: bad_pay},
            training=False, **bind_5ud5,
        )
    except ValueError:
        non_rna_aid_blocked = True
    assert non_rna_aid_blocked

    # 3. Load REAL Protenix V1-0630 host + UnifiedFlagshipV3J2Model (`V2RNATemplateBridge` 111-col)
    model, cfg, model_meta = base_ej2.build_flagship_j2_model(
        ckpt_path=None, device=device, use_rfm=False, use_rnet2=False, prebuild_tbm=True,
        n_cycle=2, n_sample=1, n_step=10,
    )
    # Hard re-lock FP32 / TF32=False immediately post-Protenix.__init__!
    cfg.enable_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert model.tbm_bridge is not None and sum(p.numel() for p in model.tbm_bridge.parameters()) == 15301
    assert torch.count_nonzero(model.tbm_bridge.W0.weight) == 0

    # =========================================================================
    # TEST A: Multi-Chain Homodimer RNA `4c40` (2 identical-sequence copies!)
    # =========================================================================
    ifd_4c40_both, meta_4c40_both = pc_tbm.attach_perchain_templates_inference_only(
        ifd_4c40_base, pdb_id="4c40",
        chain_templates_by_asym={rna_aids_4c40[0]: pay_4c40_a, rna_aids_4c40[1]: pay_4c40_b},
        keep=4, include_high=False, zero_geom_control=False, training=False, **bind_4c40,
    )
    assert meta_4c40_both["chains_mapped"] == rna_aids_4c40 and meta_4c40_both["chains_unmapped_rna"] == []

    # A1 Step-0 zero-drift check (W0 == 0, full Protenix trunk)
    step0_4c40 = _run_trunk_step0_check(model, ifd_4c40_both, ifd_4c40_base, samp_4c40, "4c40", device, n_cycle=2)
    z_ref_4c40 = step0_4c40.pop("z_post_ref")

    # =========================================================================
    # TEST B: RNP Assembly `5ud5` (Protein L=110 + RNA L=72, K=4 real templates)
    # =========================================================================
    ifd_5ud5_on, meta_5ud5_on = pc_tbm.attach_perchain_templates_inference_only(
        ifd_5ud5_base, pdb_id="5ud5",
        chain_templates_by_asym={rna_aids_5ud5[0]: pay_5ud5},
        keep=4, include_high=False, zero_geom_control=False, training=False, **bind_5ud5,
    )
    assert meta_5ud5_on["chains_mapped"] == rna_aids_5ud5 and len(meta_5ud5_on["slots_kept"]) == 4

    # B1 Step-0 zero-drift check (W0 == 0, full Protenix trunk)
    step0_5ud5 = _run_trunk_step0_check(model, ifd_5ud5_on, ifd_5ud5_base, samp_5ud5, "5ud5", device, n_cycle=2)
    z_ref_5ud5 = step0_5ud5.pop("z_post_ref")

    # =========================================================================
    # NON-ZERO RANDOM W0 ISOLATION & ZERO-BLEED PROBE (deterministic seed)
    # =========================================================================
    w0_backup = model.tbm_bridge.W0.weight.detach().clone()
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(20261230)
        model.tbm_bridge.W0.weight.copy_(torch.randn(model.tbm_bridge.W0.weight.shape, generator=g, device=device) * 0.05)

    try:
        # --- A1: 4c40 BOTH copies templated ---
        ifd_4c40_both_dev = _move_ifd_to_dev(ifd_4c40_both, device)
        with torch.no_grad():
            delta_both = model.tbm_bridge.compute_delta_fp32(
                model.host.template_embedder, ifd_4c40_both_dev, z_ref_4c40, z_ref_4c40,
                g_ctx=z_ref_4c40.new_tensor(1.0), n_cycle=4, depth_feat=0.0, record_support_mask=True,
            )
        assert delta_both is not None and torch.isfinite(delta_both).all()
        sup_both = pc_tbm.expected_support_mask(ifd_4c40_both_dev)
        aid_4c40 = ifd_4c40_both_dev["asym_id"]
        m_a0 = aid_4c40 == rna_aids_4c40[0]
        m_a1 = aid_4c40 == rna_aids_4c40[1]
        diag_00 = m_a0[:, None] & m_a0[None, :]
        diag_11 = m_a1[:, None] & m_a1[None, :]
        off_01 = (m_a0[:, None] & m_a1[None, :]) | (m_a1[:, None] & m_a0[None, :])

        a1_res = {
            "diag_00_sup_max_abs": round(float(delta_both[diag_00 & sup_both].abs().max().item()), 6),
            "diag_11_sup_max_abs": round(float(delta_both[diag_11 & sup_both].abs().max().item()), 6),
            "cross_chain_offdiag_max_abs": float(delta_both[off_01].abs().max().item()),
            "all_off_support_max_abs": float(delta_both[~sup_both].abs().max().item()),
            "rel_rms_mean": round(float(model.tbm_bridge.last_stats["rel_rms_mean"]), 6),
            "support_pairs": int(sup_both.sum().item()),
        }
        assert a1_res["diag_00_sup_max_abs"] > 0.0 and a1_res["diag_11_sup_max_abs"] > 0.0
        assert a1_res["cross_chain_offdiag_max_abs"] == 0.0 and a1_res["all_off_support_max_abs"] == 0.0
        assert a1_res["rel_rms_mean"] <= 0.015001

        # --- A2: 4c40 PARTIAL same-sequence isolation (ONLY asym_id=0 templated; identical copy asym_id=1 UNTEMPLATED!) ---
        ifd_4c40_only0, meta_4c40_only0 = pc_tbm.attach_perchain_templates_inference_only(
            ifd_4c40_base, pdb_id="4c40",
            chain_templates_by_asym={rna_aids_4c40[0]: pay_4c40_a},
            keep=4, include_high=False, zero_geom_control=False, training=False, **bind_4c40,
        )
        assert meta_4c40_only0["chains_mapped"] == [rna_aids_4c40[0]]
        assert meta_4c40_only0["chains_unmapped_rna"] == [rna_aids_4c40[1]]
        ifd_4c40_only0_dev = _move_ifd_to_dev(ifd_4c40_only0, device)
        with torch.no_grad():
            delta_only0 = model.tbm_bridge.compute_delta_fp32(
                model.host.template_embedder, ifd_4c40_only0_dev, z_ref_4c40, z_ref_4c40,
                g_ctx=z_ref_4c40.new_tensor(1.0), n_cycle=4, depth_feat=0.0, record_support_mask=True,
            )
        assert delta_only0 is not None and torch.isfinite(delta_only0).all()
        sup_only0 = pc_tbm.expected_support_mask(ifd_4c40_only0_dev)
        a2_res = {
            "templated_copy_00_max_abs": round(float(delta_only0[diag_00 & sup_only0].abs().max().item()), 6),
            "untemplated_same_seq_copy_11_max_abs": float(delta_only0[diag_11].abs().max().item()),
            "cross_chain_offdiag_max_abs": float(delta_only0[off_01].abs().max().item()),
            "all_off_support_max_abs": float(delta_only0[~sup_only0].abs().max().item()),
            "copy00_matches_both_max_abs_diff": float((delta_only0[diag_00] - delta_both[diag_00]).abs().max().item()),
        }
        assert a2_res["templated_copy_00_max_abs"] > 0.0
        assert a2_res["untemplated_same_seq_copy_11_max_abs"] == 0.0
        assert a2_res["cross_chain_offdiag_max_abs"] == 0.0
        assert a2_res["all_off_support_max_abs"] == 0.0
        assert a2_res["copy00_matches_both_max_abs_diff"] == 0.0

        # --- A3: Perturbation non-interference across identical-sequence copies ---
        pert_arrays = copy.deepcopy(pay_4c40_b.arrays)
        # Non-rigid coordinate perturbation on copy 1 only (scales pairwise distances -> changes distogram bins!)
        pert_arrays["coords"] = pert_arrays["coords"] * 1.35
        pay_4c40_b_pert = pc_tbm.PerChainTemplatePayload(
            asym_id_int=pay_4c40_b.asym_id_int, seq_sha256=pay_4c40_b.seq_sha256,
            chain_length=pay_4c40_b.chain_length, npz_path=pay_4c40_b.npz_path,
            meta=pay_4c40_b.meta, arrays=pert_arrays,
        )
        ifd_4c40_pert, _ = pc_tbm.attach_perchain_templates_inference_only(
            ifd_4c40_base, pdb_id="4c40",
            chain_templates_by_asym={rna_aids_4c40[0]: pay_4c40_a, rna_aids_4c40[1]: pay_4c40_b_pert},
            keep=4, include_high=False, zero_geom_control=False, training=False, **bind_4c40,
        )
        ifd_4c40_pert_dev = _move_ifd_to_dev(ifd_4c40_pert, device)
        with torch.no_grad():
            delta_pert = model.tbm_bridge.compute_delta_fp32(
                model.host.template_embedder, ifd_4c40_pert_dev, z_ref_4c40, z_ref_4c40,
                g_ctx=z_ref_4c40.new_tensor(1.0), n_cycle=4, depth_feat=0.0,
            )
        a3_res = {
            "copy00_drift_when_copy11_mutated": float((delta_pert[diag_00] - delta_both[diag_00]).abs().max().item()),
            "copy11_delta_changed_max_abs": round(float((delta_pert[diag_11] - delta_both[diag_11]).abs().max().item()), 6),
            "cross_chain_offdiag_max_abs": float(delta_pert[off_01].abs().max().item()),
        }
        assert a3_res["copy00_drift_when_copy11_mutated"] == 0.0
        assert a3_res["copy11_delta_changed_max_abs"] > 0.0
        assert a3_res["cross_chain_offdiag_max_abs"] == 0.0

        # --- B2: RNP `5ud5` non-zero W0 isolation (protein + cross-domain strictly 0.0!) ---
        ifd_5ud5_on_dev = _move_ifd_to_dev(ifd_5ud5_on, device)
        with torch.no_grad():
            delta_5ud5 = model.tbm_bridge.compute_delta_fp32(
                model.host.template_embedder, ifd_5ud5_on_dev, z_ref_5ud5, z_ref_5ud5,
                g_ctx=z_ref_5ud5.new_tensor(1.0), n_cycle=4, depth_feat=0.0, record_support_mask=True,
            )
        assert delta_5ud5 is not None and torch.isfinite(delta_5ud5).all()
        sup_5ud5 = pc_tbm.expected_support_mask(ifd_5ud5_on_dev)
        is_rna_5 = ifd_5ud5_on_dev["rna_tpl_token_mask"]
        is_prot_5 = ~is_rna_5
        prot_prot = is_prot_5[:, None] & is_prot_5[None, :]
        prot_rna = (is_prot_5[:, None] & is_rna_5[None, :]) | (is_rna_5[:, None] & is_prot_5[None, :])
        rna_unsup = (is_rna_5[:, None] & is_rna_5[None, :]) & (~sup_5ud5)

        b2_res = {
            "n_tokens": int(len(is_rna_5)),
            "n_rna_tokens": int(is_rna_5.sum().item()),
            "n_prot_tokens": int(is_prot_5.sum().item()),
            "rna_support_pairs": int(sup_5ud5.sum().item()),
            "rna_support_max_abs": round(float(delta_5ud5[sup_5ud5].abs().max().item()), 6),
            "prot_prot_max_abs": float(delta_5ud5[prot_prot].abs().max().item()),
            "prot_rna_cross_max_abs": float(delta_5ud5[prot_rna].abs().max().item()),
            "rna_unmapped_max_abs": float(delta_5ud5[rna_unsup].abs().max().item()) if bool(rna_unsup.any()) else 0.0,
            "all_off_support_max_abs": float(delta_5ud5[~sup_5ud5].abs().max().item()),
            "rel_rms_mean": round(float(model.tbm_bridge.last_stats["rel_rms_mean"]), 6),
        }
        assert b2_res["rna_support_max_abs"] > 0.0
        assert b2_res["prot_prot_max_abs"] == 0.0
        assert b2_res["prot_rna_cross_max_abs"] == 0.0
        assert b2_res["rna_unmapped_max_abs"] == 0.0
        assert b2_res["all_off_support_max_abs"] == 0.0
        assert b2_res["rel_rms_mean"] <= 0.015001

        # --- B3: Zero-geom feature verification on 5ud5 ---
        f_full, d_full, _, _ = features111_v2(ifd_5ud5_on_dev, 0, ifd_5ud5_on_dev["rna_tpl_blocks"][0], zero_geom=False)
        f_zg, d_zg, _, _ = features111_v2(ifd_5ud5_on_dev, 0, ifd_5ud5_on_dev["rna_tpl_blocks"][0], zero_geom=True)
        assert f_full.shape[-1] == 111 and torch.equal(d_full, d_zg)
        zg_check = {
            "feature_dim": int(f_full.shape[-1]),
            "dgram_0_38_max_abs": float(f_zg[..., :39].abs().max().item()),
            "uv_104_106_max_abs": float(f_zg[..., 104:107].abs().max().item()),
            "full_dgram_positive": bool(float(f_full[..., :39].abs().max().item()) > 0.0),
        }
        assert zg_check["dgram_0_38_max_abs"] == 0.0 and zg_check["uv_104_106_max_abs"] == 0.0 and zg_check["full_dgram_positive"]
    finally:
        with torch.no_grad():
            model.tbm_bridge.W0.weight.copy_(w0_backup)

    report = {
        "status": "PASS",
        "device": torch.cuda.get_device_name(device),
        "host_sha256": model_meta["host_sha256"],
        "tbm_bridge_params": 15301,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "gpu_search3d_v2_tm1_fast_probe": gpu_search3d_probe,
        "fail_closed_guards": {
            "training_mode_rejected": training_blocked,
            "non_rna_asym_id_rejected": non_rna_aid_blocked,
        },
        "multichain_homodimer_4c40": {
            "pdb_id": "4c40",
            "domain": "RNA",
            "release_date": cat_by_pdb["4c40"]["release_date"],
            "n_tokens": int(len(ifd_4c40_base["token_index"])),
            "rna_asym_ids": rna_aids_4c40,
            "same_sequence_copies": True,
            "template_key": "6q8v_ce7e8b6688ff4962",
            "K_slots": 3,
            "step0_zero_drift": step0_4c40,
            "case_A1_both_copies_templated": a1_res,
            "case_A2_only_copy0_same_seq_isolation": a2_res,
            "case_A3_copy1_perturbation_non_interference": a3_res,
        },
        "rnp_5ud5": {
            "pdb_id": "5ud5",
            "domain": "RNP",
            "release_date": cat_by_pdb["5ud5"]["release_date"],
            "n_tokens": int(len(ifd_5ud5_base["token_index"])),
            "rna_asym_ids": rna_aids_5ud5,
            "prot_asym_ids": prot_aids_5ud5,
            "template_key": "8upy_06baa57c0720aa5a",
            "K_slots": 4,
            "step0_zero_drift": step0_5ud5,
            "case_B2_nonzero_W0_isolation": b2_res,
            "case_B3_zero_geom_111col_check": zg_check,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = W10_DIR / "task2_perchain_tbm_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print("[TASK2 PER-CHAIN TBM BRIDGE AUDIT PASS]", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
