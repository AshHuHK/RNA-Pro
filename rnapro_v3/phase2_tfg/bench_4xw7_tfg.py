#!/usr/bin/env python3
"""Task C (§17): Live Single-Target `4xw7` (`L=127`, `S=5`) 3-Arm TFG Benchmark on RTX 4090 (24GB).

HARD RED-LINE COMPLIANCE:
  - ZERO modifications to `Protenix_v3` source code.
  - Evaluates strictly ONLY single target `4xw7` (`L=127`, `f0_dev_screen.jsonl`) — NEVER touches
    full `f0`, `f2`, `f1`, `D=2025H2`, or `E=2026`.
  - Locks `Protenix_v3` FIRST on `sys.path`, frozen host `protenix_base_20250630_v1.0.0` (`e850a6b1...`),
    `1,692`-PDB template ban (`5c735cfe...`), FP32 (`TF32=False`, Math SDPA, deterministic),
    `n_cycle=10`, `n_sample=5`, `n_step=200`.
  - Compares 3 strictly paired arms sharing the EXACT same frozen trunk & `DiffusionTape`:
      1. `Arm0_RAW` (unguided baseline; verified bitwise identical to `sample_diffusion_taped`!)
      2. `Arm1_TFG_Clash_O3P` (`RAW + E_clash + E_o3p`)
      3. `Arm2_TFG_Clash_O3P_RFMv3` (`RAW + E_clash + E_o3p + E_rfm2d` from zero-MSA `v3_train_full`!)
  - Reports peak VRAM, wall time & overhead ratio, `clash_lt2_per_atom` & `>0.005` count, covalent `O3'-P`
    bad frac, `RFM-v3` 2D soft-F1 & hard-soft-F1, RNA all-atom lDDT, `C1'` lDDT, `C1'` Kabsch RMSD,
    RNA TM-score, `Rg` ratio, and Protenix confidence `ranking_score`.
"""
from __future__ import annotations

import os
import sys

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}!"

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PKG_DIR = Path(__file__).resolve().parent
HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
SHARED = HUB / "shared_code"
ROOT_LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
IV3 = ROOT_LEGACY / "work_node4090_rnapro_v2/inner_val_v3"

for _p in (
    str(PKG_DIR),
    str(HUB / "node4090/phase1b_ranking"),
    str(HUB / "node4090/wave2_eval_suite"),
    str(SHARED),
    str(HUB / "nodeA/code"),
    str(T001_CODE),
    str(V1 / "v1_core"),
    str(V1 / "v1_eval"),
    str(V2 / "core"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from train_rnapro_v3_ddp import EXPECTED_BAN1692_SHA, EXPECTED_HOST_SHA, GLOBAL_CUTOFF_DATE, audit_template_records  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from p2_assembly_dataset import Featurizer  # noqa: E402

from io_adapters import load_inference_topology_from_bioassembly  # noqa: E402
from features import _estimate_3d_basepair_matrix, _score_rfm2d_consistency  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rg_ratio, compute_rna_tm_score  # noqa: E402

from energies import (  # noqa: E402
    ClashEnergy,
    CompositeTFGGuide,
    O3PEnergy,
    RFMv3Pair2DEnergy,
    WeightedTermSpec,
)
from sampler_tfg import sample_diffusion_taped_tfg  # noqa: E402


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def main() -> None:
    t_total = time.perf_counter()
    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Strictly load ONLY single target `4xw7` from f0_dev_screen.jsonl
    f0_rows = [json.loads(l) for l in (IV3 / "f0_dev_screen.jsonl").open("r", encoding="utf-8") if l.strip()]
    rec_4xw7 = [r for r in f0_rows if str(r["pdb_id"]).lower() == "4xw7"]
    assert len(rec_4xw7) == 1
    rec = rec_4xw7[0]
    pdb = "4xw7"
    assert str(rec.get("release_date", "")) <= GLOBAL_CUTOFF_DATE

    ban_list, ban_sha = pworker.load_ban_1692()
    assert ban_sha == EXPECTED_BAN1692_SHA
    ban_set = set(ban_list)

    # Load frozen RAW host (zero modification to Protenix_v3!)
    n_cycle, n_sample, n_step = 10, 5, 200
    host, cfg, host_sha = load_frozen_protenix_host(
        "protenix_base_20250630_v1.0.0", device, n_cycle=n_cycle, n_sample=n_sample, n_step=n_step
    )
    assert host_sha == EXPECTED_HOST_SHA
    cfg.use_msa = True
    cfg.use_rna_msa = False
    cfg.use_template = True
    model = UnifiedRNAProV3Model(host, use_rfm_branch=False, use_rnet2_branch=False, prediff_blocks=2)
    model.set_eval_mode()

    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=None,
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
    pkl_path = Path(rec["bioassembly_pkl"])
    bio = featurizer.load_bioassembly(pkl_path)
    samp = featurizer.build_sample(
        bio,
        domain=rec["domain"],
        slot_seed_tag=f"tfg_proto|{pdb}",
        crop_size=10000,
        full_max_tokens=10000,
        training=False,
        rnp_interface_safe_crop=False,
        force_rna_msa=False,
        include_gt_labels=False,
    )
    taud = audit_template_records(featurizer.template_featurizer._last_strict_audit, pdb, ban_set)
    assert not taud["violations"], f"Template violation: {taud['violations']}"

    ifd_raw = dict(samp["input_feature_dict"])
    ifd_raw.pop("bond_mask", None)
    ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(ifd_raw, device)))
    L = len(ifd["token_index"])
    rna_tok = extract_rna_token_mask(ifd, L)
    chain = ifd["asym_id"]

    # Shared frozen trunk & diffusion caches (computed ONCE, identical across all 3 arms!)
    msa_key = f"RNAPRO_V3_TFG_PROTO|{pdb}|RNA_MSA_OFF"
    diff_key = f"RNAPRO_V3_TFG_PROTO|{pdb}|S5"
    mc = host.msa_module.msa_configs
    msa_tape = MSADrawTape(len(ifd["msa"]), n_cycle, msa_key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
    diff_tape = DiffusionTape(n_sample, len(ifd["ref_pos"]), n_step, diff_key)
    schedule = host.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)

    t_trunk = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond={"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False})
        s_in, s_star, z_st = model.forward_trunk(
            ifd, ctx, n_cycle=n_cycle, train_grad=False, use_bf16_trunk=False,
            depth_feat=0.0, msa_tape=msa_tape, chunk_size=None, rnet2_cond=None,
        )
        z_diff = model.refine_pair(z_st, rna_tok, ctx)
        pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
        p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
            ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
            atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
            pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
        )
        contact = conf.compute_contact_prob(
            distogram_logits=host.distogram_head(z_diff),
            **conf.get_bin_params(cfg.loss.distogram),
        )
    trunk_s = round(time.perf_counter() - t_trunk, 2)

    # Inference-only topology + zero-MSA RFMcoFold-v3 prior for 4xw7
    topo = load_inference_topology_from_bioassembly(pkl_path, pdb)
    atom_chain = topo.token_asym_id[topo.atom_to_token]

    rfm_prov = RFMv3PriorProvider(
        mode="eval_train_full",
        oof_manifest_json=DEFAULT_OOF_MANIFEST,
        routes_tsv=DEFAULT_ROUTES_TSV,
        verified_asm_json=HUB / "shared_code/rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json",
    )
    rfm_cond = rfm_prov.build_cond(
        pdb_id=pdb,
        orig_n_rna_chains=topo.orig_n_rna_chains,
        n_tokens=topo.n_tokens,
        token_is_rna=topo.token_is_rna,
        token_asym_id=topo.token_asym_id,
        token_entity_seq_sha=topo.token_entity_seq_sha,
        token_orig_res_pos=topo.token_orig_res_pos,
        enabled=True,
        slot_tag="tfg_proto|4xw7",
        p_corrupt=0.0,
    )
    assert rfm_cond["rna_2d_available"], "Expected RFM-v3 2D prior on 4xw7!"
    rt = topo.rna_token_indices
    p_rfm = rfm_cond["rfm_pair"].numpy()[np.ix_(rt, rt, [0])][:, :, 0]
    v_rfm = rfm_cond["rfm_valid"].numpy()[np.ix_(rt, rt)]

    # Build energy kernels (strictly inference-only!)
    e_clash = ClashEnergy(topo.atom_to_token, atom_chain, d_cut=2.05)
    e_o3p = O3PEnergy(topo.covalent_o3p_pairs, d_lo=1.52, d_hi=1.69)
    e_rfm2d = RFMv3Pair2DEnergy.from_rfm_prob_matrix(
        p_rfm, v_rfm, topo.c1p_atom_idx, base_heavy_atoms=topo.base_heavy_atoms, p_min=0.50, hb_weight=0.35
    )

    guide_arm1 = CompositeTFGGuide(
        terms=[
            WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
            WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
        ],
        step_size=0.35,
        max_atom_step=0.20,
        max_rms_step=0.10,
        final_polish_steps=25,
        final_polish_lr=0.25,
        final_polish_terms=[
            WeightedTermSpec(e_clash, weight=1.5),
            WeightedTermSpec(e_o3p, weight=3.0),
        ],
    )
    guide_arm2 = CompositeTFGGuide(
        terms=[
            WeightedTermSpec(e_clash, weight=1.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
            WeightedTermSpec(e_o3p, weight=2.0, sigma_min=0.0, sigma_max=2.5, ramp_frac=0.15),
            WeightedTermSpec(e_rfm2d, weight=0.15, sigma_min=0.15, sigma_max=8.0, ramp_frac=0.20),
        ],
        step_size=0.35,
        max_atom_step=0.20,
        max_rms_step=0.10,
        final_polish_steps=25,
        final_polish_lr=0.25,
        final_polish_terms=[
            WeightedTermSpec(e_clash, weight=1.5),
            WeightedTermSpec(e_o3p, weight=3.0),
        ],
    )

    # Load isolated GT labels ONLY for post-sampling scoring (NEVER passed to TFG!)
    ta, aa = bio["token_array"], bio["atom_array"]
    feat_gt = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
    ifd_gt = feat_gt.get_all_input_features()
    labels_gt = feat_gt.get_labels()
    o3p_gt = extract_o3p_covalent_and_legacy(ta, aa, training=False)
    gt_c = _np(labels_gt["coordinate"]).astype(np.float32)
    gt_m = _np(labels_gt["coordinate_mask"]).astype(np.float32) > 0.5
    is_rna_np = _np(ifd_gt["is_rna"]).astype(bool)
    is_prot_np = _np(ifd_gt["is_protein"]).astype(bool)
    is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
    a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
    ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
    cov_o3p_np = o3p_gt["covalent_o3p_pairs"].numpy()
    c1_idx_gt = np.asarray(o3p_gt["atom_indices"]["C1p"], dtype=np.int64)
    c1_valid = c1_idx_gt[(c1_idx_gt >= 0) & gt_m[np.maximum(c1_idx_gt, 0)]]

    arm_configs = [
        ("Arm0_RAW", None),
        ("Arm1_TFG_Clash_O3P", guide_arm1),
        ("Arm2_TFG_Clash_O3P_RFMv3", guide_arm2),
    ]

    arm_results: Dict[str, Any] = {}
    raw_ref_xyz: np.ndarray | None = None
    raw_diff_s: float = 1.0

    for arm_name, guide in arm_configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm = time.perf_counter()
        with torch.autocast(device_type="cuda", enabled=False):
            xyz = sample_diffusion_taped_tfg(
                host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape, guide=guide
            )
            with torch.no_grad():
                pl, pa, pd, _ = host.run_confidence_head(
                    input_feature_dict=ifd, s_inputs=s_in.float(), s_trunk=s_star, z_trunk=z_diff,
                    pair_mask=None, x_pred_coords=xyz, triangle_multiplicative="torch", triangle_attention="torch",
                    inplace_safe=False, chunk_size=None,
                )
                summaries, _ = conf.compute_full_data_and_summary(
                    configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact,
                    token_asym_id=chain, token_has_frame=ifd["has_frame"], atom_coordinate=xyz,
                    atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
                    N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False,
                    mol_id=None, elements_one_hot=None,
                )
        arm_s = time.perf_counter() - t_arm
        pk_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        pk_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3)
        xyz_np = xyz.detach().cpu().float().numpy()
        assert np.isfinite(xyz_np).all(), f"Non-finite coords in {arm_name}!"

        if arm_name == "Arm0_RAW":
            raw_diff_s = arm_s
            raw_ref_xyz = xyz_np
            # Verify exact bitwise identity vs original unguided sample_diffusion_taped!
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                xyz_orig = sample_diffusion_taped(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape)
            raw_parity_max = float(np.max(np.abs(xyz_np - xyz_orig.cpu().float().numpy())))
            assert raw_parity_max == 0.0, f"RAW wrapper drift: {raw_parity_max}"
        else:
            raw_parity_max = None

        rscores = [float(summaries[s_i]["ranking_score"]) for s_i in range(n_sample)]
        top1_idx = int(np.argmax(rscores))
        per_draw = []
        for s_i in range(n_sample):
            dm = _compute_lddt_domains(xyz_np[s_i], gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np)
            gm = _clash_and_o3p(xyz_np[s_i], gt_m, a2t_np, ch_np, cov_o3p_np)
            c1_lddt = compute_c1_lddt(xyz_np[s_i, c1_valid], gt_c[c1_valid])
            tm = compute_rna_tm_score(xyz_np[s_i, c1_valid], gt_c[c1_valid])
            rmsd = _kabsch_rmsd(xyz_np[s_i, c1_valid], gt_c[c1_valid])
            rg_r = compute_rg_ratio(xyz_np[s_i, c1_valid], gt_c[c1_valid])
            q3d, b3d = _estimate_3d_basepair_matrix(xyz_np[s_i], topo)
            r2d = _score_rfm2d_consistency(q3d, b3d, p_rfm, v_rfm)
            per_draw.append({
                "draw_id": s_i,
                "ranking_score": round(rscores[s_i], 5),
                "rna_lddt": round(float(dm["rna_lddt"]), 5),
                "c1_lddt": round(float(c1_lddt), 5),
                "rna_tm_score": round(float(tm), 5),
                "rna_c1_rmsd": round(float(rmsd), 5),
                "rg_ratio": round(float(rg_r), 5),
                "clash_lt2_per_atom": round(float(gm["clash_lt2_per_atom"]), 6),
                "clash_gt_0005": bool(gm["clash_lt2_per_atom"] > 0.005),
                "o3p_covalent_bad_frac": round(float(gm["o3p_bad_frac"]), 6),
                "rfm2d_soft_f1": round(float(r2d["soft_f1"]), 5),
                "rfm2d_hard_soft_f1": round(float(r2d["hard_soft_f1"]), 5),
            })

        def _agg(k: str) -> float:
            return round(float(np.mean([float(d[k]) for d in per_draw])), 6)

        arm_results[arm_name] = {
            "seconds": round(arm_s, 2),
            "overhead_vs_raw": round(arm_s / raw_diff_s, 3),
            "peak_alloc_gib": pk_alloc,
            "peak_reserved_gib": pk_res,
            "top1_idx": top1_idx,
            "raw_wrapper_bitwise_max_diff": raw_parity_max,
            "guide_telemetry": guide.telemetry if guide is not None else None,
            "mean5": {
                "rna_lddt": _agg("rna_lddt"),
                "c1_lddt": _agg("c1_lddt"),
                "rna_tm_score": _agg("rna_tm_score"),
                "rna_c1_rmsd": _agg("rna_c1_rmsd"),
                "rg_ratio": _agg("rg_ratio"),
                "clash_lt2_per_atom": _agg("clash_lt2_per_atom"),
                "clash_gt_0005_count": int(sum(1 for d in per_draw if d["clash_gt_0005"])),
                "o3p_covalent_bad_frac": _agg("o3p_covalent_bad_frac"),
                "rfm2d_soft_f1": _agg("rfm2d_soft_f1"),
                "rfm2d_hard_soft_f1": _agg("rfm2d_hard_soft_f1"),
                "ranking_score": _agg("ranking_score"),
            },
            "top1": per_draw[top1_idx],
            "draws": per_draw,
        }
        print(
            f"[4xw7 {arm_name}] {arm_s:.1f}s ({arm_s/raw_diff_s:.2f}x) peak={pk_alloc:.2f}GiB | "
            f"mean5 rna_lddt={arm_results[arm_name]['mean5']['rna_lddt']:.4f} "
            f"c1_lddt={arm_results[arm_name]['mean5']['c1_lddt']:.4f} "
            f"clash={arm_results[arm_name]['mean5']['clash_lt2_per_atom']:.5f} "
            f"(>0.005: {arm_results[arm_name]['mean5']['clash_gt_0005_count']}/5) "
            f"o3p={arm_results[arm_name]['mean5']['o3p_covalent_bad_frac']:.5f} "
            f"rfm2d_sf1={arm_results[arm_name]['mean5']['rfm2d_soft_f1']:.4f}",
            flush=True,
        )

    out_report = {
        "target": "4xw7",
        "length": int(L),
        "n_atoms": int(len(ifd["ref_pos"])),
        "n_cycle": n_cycle,
        "n_sample": n_sample,
        "n_step": n_step,
        "device": torch.cuda.get_device_name(device),
        "protenix_file": str(protenix.__file__),
        "host_sha256": host_sha,
        "ban_1692_sha256": ban_sha,
        "rfm_v3_prior_source": rfm_cond["prior_source"],
        "rfm_v3_n_active_pairs_ge_050": int(len(e_rfm2d._pairs_np)),
        "shared_trunk_seconds": trunk_s,
        "total_seconds": round(time.perf_counter() - t_total, 2),
        "arms": arm_results,
    }
    out_p = PKG_DIR / "bench_4xw7_tfg_report.json"
    out_p.write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8")

    # Write concise Chinese Markdown summary report
    md_lines = [
        "# Phase 2 可微 TFG 单靶 `4xw7` (`L=127`, `S=5`) 4090 实测对比报告",
        "",
        f"- **硬件与锁参**：`{out_report['device']}` · FP32 (`TF32=False`, Math SDPA, 确定性) · `n_cycle=10`, `n_sample=5`, `n_step=200` · **零修改 `Protenix_v3`**（`Arm0_RAW` 与原版 `sample_diffusion_taped` 逐位误差 `0.0`）",
        f"- **零 MSA `RFM-v3` 先验**：`{rfm_cond['prior_source']}`（`p >= 0.50` 激活碱基对 `{len(e_rfm2d._pairs_np)}` 对）· 共享冻结主干耗时 `{trunk_s}s`",
        "",
        "| 臂名 | 耗时 (`倍率`) | 峰值显存 (`Alloc/Res GiB`) | Mean-5 RNA lDDT | Mean-5 C1' lDDT | Mean-5 TM | Mean-5 Clash (`>0.005` 样本数) | Mean-5 O3'-P 违约 | Mean-5 `RFM-v3` Soft-F1 | Top-1 RNA lDDT / Clash |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for an in ("Arm0_RAW", "Arm1_TFG_Clash_O3P", "Arm2_TFG_Clash_O3P_RFMv3"):
        r = arm_results[an]
        m = r["mean5"]
        t1 = r["top1"]
        md_lines.append(
            f"| `{an}` | `{r['seconds']:.1f}s` (`{r['overhead_vs_raw']:.2f}x`) | `{r['peak_alloc_gib']:.2f}/{r['peak_reserved_gib']:.2f}` | "
            f"**`{m['rna_lddt']:.4f}`** | `{m['c1_lddt']:.4f}` | `{m['rna_tm_score']:.4f}` | "
            f"**`{m['clash_lt2_per_atom']:.5f}`** (`{m['clash_gt_0005_count']}/5`) | `{m['o3p_covalent_bad_frac']:.5f}` | "
            f"`{m['rfm2d_soft_f1']:.4f}` | `{t1['rna_lddt']:.4f}` / `{t1['clash_lt2_per_atom']:.5f}` |"
        )
    md_lines.append("")
    (PKG_DIR / "REPORT_4XW7_TFG_BENCH.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[TASK C 4XW7 BENCH COMPLETE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
