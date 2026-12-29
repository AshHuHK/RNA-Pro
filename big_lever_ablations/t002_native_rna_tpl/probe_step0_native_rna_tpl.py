#!/usr/bin/env python3
"""Fast Step-0 Amplitude & Zero-Training Probe for NativeRNATemplateEmbedder on GPU 0.

Measures on real D=2025H2 targets (with Official RNA MSA, deterministic FP32, C10/S5/200):
  - Exact Step-0 `delta_rna / z_before_tpl` relative RMS across cycles (Codex #1 §257 requirement!)
  - Zero-training Top-1 / Mean-5 lDDT & RMSD comparing:
      (a) No RNA Template (official Raw+MSA)
      (b) Pretrained NativeRNATemplateEmbedder ZeroGeom (same support & frame mask, dgram=0, uv=0)
      (c) Pretrained NativeRNATemplateEmbedder FullGeom (real M2-v1.1 3D distogram + unit vectors)
  - Tests `9m79` (both `std_le95` AND `high_id` `9j6y` 2.69A homolog!), `9e75`, `9g4q`, `9rvp`!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
for _p in (str(T002_DIR), str(V2 / "eval"), str(V1 / "v1_eval"), str(V2 / "core"), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from eval_v2_2025h2 import _move_to_dev  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from p2_assembly_dataset import MSAFeaturizer, RT  # noqa: E402
from t002_rna_template import NativeRNATemplateEmbedder  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_bridge import V2RNATemplateProvider, V2TemplatePolicy  # noqa: E402
from v2_dataset import V2BioassemblyFeaturizer  # noqa: E402


def eval_one(
    host, cfg, rna_tpl: NativeRNATemplateEmbedder, schedule, featurizer, rec: Dict[str, Any],
    *, mode: str, include_high: bool, device: torch.device, n_cycle: int = 10, n_sample: int = 5, n_step: int = 200
) -> Dict[str, Any]:
    pdb = rec["pdb_id"]
    if mode == "no_tpl":
        featurizer.rna_tpl_policy = V2TemplatePolicy(training=False, include_high=False, keep=4, drop=1.0, occlusion=0.0)
        use_rna_tpl = False
    elif mode == "zero_geom":
        featurizer.rna_tpl_policy = V2TemplatePolicy(training=False, include_high=include_high, keep=4, drop=0.0, occlusion=0.0, zero_geom_control=True)
        use_rna_tpl = True
    elif mode == "full_geom":
        featurizer.rna_tpl_policy = V2TemplatePolicy(training=False, include_high=include_high, keep=4, drop=0.0, occlusion=0.0, zero_geom_control=False)
        use_rna_tpl = True
    else:
        raise ValueError(mode)

    bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
    samp = featurizer.build_sample(
        bio,
        domain=rec["domain"],
        slot_seed_tag=f"eval|{pdb}",
        crop_size=10000,
        full_max_tokens=10000,
        training=False,
        rnp_interface_safe_crop=False,
    )
    if not use_rna_tpl:
        samp["input_feature_dict"]["rna_tpl_has"] = False
        samp["input_feature_dict"]["rna_tpl_blocks"] = []

    ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(samp["input_feature_dict"], device)))
    L = len(ifd["token_index"])
    chain = ifd["asym_id"]
    key = f"D2025H2|{pdb}|FULL"
    mc = host.msa_module.msa_configs
    msa_tape = MSADrawTape(len(ifd["msa"]), n_cycle, key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
    diff_tape = DiffusionTape(n_sample, len(ifd["ref_pos"]), n_step, f"D2025H2|{pdb}")
    chunk_sz = 128 if L > 640 else None

    cycle_rel_rms: List[float] = []
    with torch.no_grad():
        with torch.autocast(device_type="cuda", enabled=False):
            s_in = host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_sz)
            s_init = host.linear_no_bias_sinit(s_in)
            z_init = host.linear_no_bias_zinit1(s_init)[..., None, :] + host.linear_no_bias_zinit2(s_init)[..., None, :, :]
            z_init = z_init + host.relative_position_encoding(ifd["relp"]) + host.linear_no_bias_token_bond(ifd["token_bonds"].unsqueeze(-1))
            s = torch.zeros_like(s_init)
            z = torch.zeros_like(z_init)
            for c in range(n_cycle):
                z_before_tpl = z_init + host.linear_no_bias_z_cycle(host.layernorm_z_cycle(z))
                delta_prot = (
                    host.template_embedder(ifd, z_before_tpl, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz)
                    if host.template_embedder.n_blocks > 0
                    else 0
                )
                delta_rna = rna_tpl(ifd, z_before_tpl, chunk_size=chunk_sz, record_stats=True) if use_rna_tpl else None
                if delta_rna is not None:
                    cycle_rel_rms.append(round(rna_tpl.last_stats["rel_rms"], 5))
                zc = z_before_tpl + delta_prot
                if delta_rna is not None:
                    zc = (zc.float() + delta_rna.float()).to(zc.dtype)
                with msa_tape.intercept_cycle(c):
                    zc = host.msa_module(ifd, zc, s_in, pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz)
                sc = s_init + host.linear_no_bias_s(host.layernorm_s(s))
                s, z = host.pairformer_stack(sc, zc, pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz)

            s_star, z_diff = s.float(), z.float()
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
                N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False,
                mol_id=None, elements_one_hot=None,
            )

    xyz_np = xyz.detach().cpu().numpy()
    gt_c_np = samp["gt_coords"].numpy()
    gt_m_np = samp["gt_atom_mask"].numpy().astype(bool)
    is_rna_np = samp["input_feature_dict"]["is_rna"].numpy().astype(bool)
    is_prot_np = samp["input_feature_dict"]["is_protein"].numpy().astype(bool)
    is_nuc_np = is_rna_np | samp["input_feature_dict"]["is_dna"].numpy().astype(bool)
    a2t_np = samp["input_feature_dict"]["atom_to_token_idx"].numpy()
    ch_np = samp["input_feature_dict"]["asym_id"].numpy()[a2t_np]
    o3p_old = samp["valid_o3p_pairs"].numpy()
    c1_idx = np.asarray(samp["atom_indices"]["C1p"], dtype=np.int64)
    c1_valid = c1_idx[(c1_idx >= 0) & gt_m_np[np.maximum(c1_idx, 0)]]

    sms = []
    for s_i in range(n_sample):
        dm = _compute_lddt_domains(xyz_np[s_i], gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
        gm = _clash_and_o3p(xyz_np[s_i], gt_m_np, a2t_np, ch_np, o3p_old)
        rmsd = _kabsch_rmsd(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
        sms.append({"rk": float(summaries[s_i]["ranking_score"]), "rmsd": rmsd, **dm, **gm})

    t1 = sms[int(np.argmax([x["rk"] for x in sms]))]
    m5_rna = float(np.mean([x["rna_lddt"] for x in sms]))
    m5_rmsd = float(np.mean([x["rmsd"] for x in sms if x["rmsd"] is not None]))
    m5_if = float(np.mean([x["iface_lddt"] for x in sms if x["iface_lddt"] is not None])) if any(x["iface_lddt"] is not None for x in sms) else None
    o5_rna = float(np.max([x["rna_lddt"] for x in sms]))
    return {
        "pdb": pdb,
        "mode": mode,
        "include_high": include_high,
        "n_slots": int(rna_tpl.last_stats.get("n_slots", 0)) if use_rna_tpl else 0,
        "cycle_rel_rms_c0_c9": [cycle_rel_rms[0], cycle_rel_rms[-1]] if cycle_rel_rms else [],
        "cycle_rel_rms_mean": round(float(np.mean(cycle_rel_rms)), 5) if cycle_rel_rms else 0.0,
        "top1_rna": round(float(t1["rna_lddt"]), 4),
        "mean5_rna": round(m5_rna, 4),
        "oracle5_rna": round(o5_rna, 4),
        "top1_rmsd": round(float(t1["rmsd"]), 2) if t1["rmsd"] is not None else None,
        "mean5_rmsd": round(m5_rmsd, 2),
        "top1_if": round(float(t1["iface_lddt"]), 4) if t1["iface_lddt"] is not None else None,
        "mean5_if": round(m5_if, 4) if m5_if is not None else None,
        "top1_o3p": round(float(t1["o3p_bad_frac"]), 4),
    }


def main() -> None:
    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    panel = [json.loads(l) for l in (V1 / "manifests/dev_2025h2_panel.jsonl").open() if l.strip()]
    by_pdb = {r["pdb_id"].lower(): r for r in panel}
    banned = json.loads((V1 / "manifests/banned_template_pdbs_250630.json").read_text())

    class _NullRFMProvider:
        def build_cond(self, **kwargs):
            return {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False, "prior_source": "disabled"}

    tpl_provider = V2RNATemplateProvider(V2 / "rna_tpl/cache")
    featurizer = V2BioassemblyFeaturizer(
        rfm_provider=_NullRFMProvider(),
        rna_tpl_provider=tpl_provider,
        rna_tpl_policy=V2TemplatePolicy(training=False, include_high=False, keep=4, drop=0.0, occlusion=0.0),
        banned_template_pdbs=banned,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        enable_2d=False,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date="2025-06-30",
    )
    rna_msa_root = V2 / "dev_post_waveB/d2025h2_rna_msa"
    featurizer.enable_rna_msa = True
    featurizer.msa_featurizer = MSAFeaturizer(
        dataset_name="t002_step0_probe",
        prot_seq_or_filename_to_msadir_jsons=[str(RT / "common/seq_to_pdb_index.json")],
        prot_msadir_raw_paths=[str(RT / "mmcif_msa_template")],
        rna_seq_or_filename_to_msadir_jsons=[str(rna_msa_root / "rna_sequence_to_pdb_chains.json")],
        rna_msadir_raw_paths=[str(rna_msa_root / "msas")],
        prot_pairing_dbs=["pairing"],
        prot_non_pairing_dbs=["pairing-non_pairing"],
        prot_indexing_methods=["sequence"],
        rna_indexing_methods=["sequence"],
        enable_prot_msa=True,
        enable_rna_msa=True,
    )

    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device, n_cycle=10, n_sample=5, n_step=200)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    rna_tpl = NativeRNATemplateEmbedder(host.template_embedder).to(device)
    rna_tpl.eval()
    schedule = host.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    cases = [
        ("9m79", True, "no_tpl"),
        ("9m79", True, "zero_geom"),
        ("9m79", True, "full_geom"),
        ("9m79", False, "full_geom"),
        ("9e75", False, "no_tpl"),
        ("9e75", False, "zero_geom"),
        ("9e75", False, "full_geom"),
        ("9g4q", False, "no_tpl"),
        ("9g4q", False, "zero_geom"),
        ("9g4q", False, "full_geom"),
        ("9rvp", False, "no_tpl"),
        ("9rvp", False, "zero_geom"),
        ("9rvp", False, "full_geom"),
    ]
    results = []
    for pdb, inc_high, mode in cases:
        t0 = time.perf_counter()
        res = eval_one(host, cfg, rna_tpl, schedule, featurizer, by_pdb[pdb], mode=mode, include_high=inc_high, device=device)
        res["sec"] = round(time.perf_counter() - t0, 1)
        results.append(res)
        print(
            f"[STEP0 {pdb} high={int(inc_high)} {mode:9s}] slots={res['n_slots']} rel_rms={res['cycle_rel_rms_c0_c9']} "
            f"Top1={res['top1_rna']:.4f} ({res['top1_rmsd']}A) Mean5={res['mean5_rna']:.4f} ({res['mean5_rmsd']}A) "
            f"Or5={res['oracle5_rna']:.4f} IF={res['mean5_if']} o3p={res['top1_o3p']:.4f} ({res['sec']}s)",
            flush=True,
        )
        torch.cuda.empty_cache()

    out_p = T002_DIR / "step0_native_rna_tpl_probe.json"
    out_p.write_text(json.dumps({"host_sha": host_sha, "results": results}, indent=2) + "\n")
    print(f"SAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
