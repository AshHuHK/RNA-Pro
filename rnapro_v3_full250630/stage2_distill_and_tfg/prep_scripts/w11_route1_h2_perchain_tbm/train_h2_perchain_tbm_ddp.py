#!/usr/bin/env python3
"""W11 Task 2 (`train_h2_perchain_tbm_ddp.py`):
Route-1 Independent Branch H2 Frozen-Host 3-Arm Per-Chain TBM DDP Trainer (`off` / `zero_geom` / `true_geom`).

Enforces EVERY Codex #2 `VERDICT361.md` (§4–§5) hard contract:
  1. STRICTLY FROZEN HOST / 2D / RNet2: Loads `Protenix V1-0630` host (`e850a6b1...`) + optional `--init_from_stage1_ema`,
     freezes ALL non-`tbm_bridge.*` parameters AND buffers (`.eval()`, `requires_grad_(False)`), fingerprints full
     frozen state at startup and hard-asserts zero drift at every step & replay!
  2. ONLY `15,301` PRIVATE BRIDGE PARAMETERS TRAINABLE: `H2PerChainRNATemplateBridge(..., use_mutual_consistency=False,
     max_rel_rms=0.015)` with fixed `col 107` zero-geom (`features111_v2_col107_fixed`) and unique `(pdb, orig_asym_id_int)`
     destination blocks (cap=0.015 can NEVER double to 0.030!).
  3. IDENTICAL 3-ARM EXECUTION (`--tbm_arm {off, zero_geom, true_geom}`): Same sample order, crops, donor order, K,
     `tbm_drop=0.50`, `rna_msa_sequence357.json` (`ad03e18c...`), and RNG streams across all 3 arms!
  4. INDEPENDENT BRIDGE OPTIMIZER & EMA: When a step has ZERO active TBM slots across both ranks (both-empty step,
     or `arm == "off"`), AdamW optimizer and bridge EMA are NOT stepped -> exact zero weight/state drift!
  5. FULL FP32 DETERMINISM (`allow_tf32=False` re-locked immediately after `Protenix.__init__`!) + atomic resumable
     `--parity_smoke N` verifying `replay_loss_abs_diff == 0.0`, `live_exact == True`, `ema_exact == True`, and
     `frozen_non_tbm_intact == True`!
"""
from __future__ import annotations

import os
import sys

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
import datetime
import gc
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.distributed as dist
import protenix.model.utils as _ptx_utils

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
W11_DIR = HUB / "node4090/w11_route1_h2_perchain_tbm"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (
    str(W11_DIR), str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR), str(T001_CODE),
    str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"),
    str(WORK_V2), str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402

import h2_perchain_tbm_core as h2c  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, crop_bioassembly_v2  # noqa: E402
from train_rnapro_v3_full250630_ddp import (  # noqa: E402
    EXPECTED_HOST_SHA,
    StratifiedPermutedNoiseSampler,
    _pack_sdev,
    atomic_write_json,
    audit_template_records,
    utc_now,
)
from train_t001 import _chunked_interface_atom_mask  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_bridge import _extract_c1p_center_mask  # noqa: E402

DEFAULT_RNA_MSA_357_JSON = PHASE0 / "stage0_shards/rna_msa_sequence357.json"


def _state_dict_sha(sd: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        v = sd[k]
        if torch.is_tensor(v):
            h.update(str(v.dtype).encode("utf-8"))
            h.update(str(tuple(v.shape)).encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


def _non_tbm_state_sha(model: UnifiedFlagshipV3J2Model) -> str:
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("tbm_bridge.")}
    return _state_dict_sha(sd)


def _tbm_state_dict(model: UnifiedFlagshipV3J2Model) -> Dict[str, torch.Tensor]:
    return {k: v for k, v in model.named_parameters() if k.startswith("tbm_bridge.")}


def _verify_cross_rank_tbm(model: UnifiedFlagshipV3J2Model, ema: Dict[str, torch.Tensor], rank: int, world_size: int) -> Tuple[str, str]:
    live_sha = _state_dict_sha({k: v for k, v in _tbm_state_dict(model).items()})[:16]
    ema_sha = _state_dict_sha(ema)[:16]
    all_shas = [None for _ in range(world_size)]
    dist.all_gather_object(all_shas, (live_sha, ema_sha))
    assert all(x == all_shas[0] for x in all_shas), f"Cross-rank TBM parity drift: {all_shas}"
    return live_sha, ema_sha


def _save_h2_ckpt(
    ckpt_dir: Path,
    *,
    model: UnifiedFlagshipV3J2Model,
    ema: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    manifest: Dict[str, Any],
    config: Dict[str, Any],
    rank: int,
) -> None:
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": int(step),
            "tbm_live": {k: v.detach().cpu() for k, v in _tbm_state_dict(model).items()},
            "tbm_ema": {k: v.detach().cpu() for k, v in ema.items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "manifest": manifest,
            "config": config,
        }
        tmp = ckpt_dir / "h2_bridge_ckpt.pt.tmp"
        dst = ckpt_dir / "h2_bridge_ckpt.pt"
        torch.save(payload, tmp)
        os.replace(tmp, dst)
        atomic_write_json(
            ckpt_dir / "metadata.json",
            {
                "step": int(step),
                "ckpt_sha256": h2c.sha256_file(dst),
                "tbm_live_sha16": _state_dict_sha(payload["tbm_live"])[:16],
                "tbm_ema_sha16": _state_dict_sha(payload["tbm_ema"])[:16],
                "manifest": manifest,
                "config": config,
            },
        )
    dist.barrier()


def _load_h2_ckpt(
    ckpt_dir: Path,
    *,
    model: UnifiedFlagshipV3J2Model,
    ema: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    manifest: Dict[str, Any],
    config: Dict[str, Any],
    device: torch.device,
) -> int:
    meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
    dst = ckpt_dir / "h2_bridge_ckpt.pt"
    assert h2c.sha256_file(dst) == meta["ckpt_sha256"], "H2 checkpoint SHA mismatch!"
    ck = torch.load(dst, map_location="cpu", weights_only=False)
    assert ck["manifest"] == manifest and ck["config"] == config, "H2 checkpoint contract mismatch!"
    pmap = _tbm_state_dict(model)
    with torch.no_grad():
        for k, v in ck["tbm_live"].items():
            pmap[k].copy_(v.to(device=device, dtype=pmap[k].dtype))
        for k, v in ck["tbm_ema"].items():
            ema[k].copy_(v.to(device=device, dtype=ema[k].dtype))
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    return int(ck["step"])


def _step_micro_h2(
    model: UnifiedFlagshipV3J2Model,
    sdev: Dict[str, Any],
    *,
    arm: str,
    n_cycle: int,
    diff_bs: int,
    diff_chunk: int,
    loss_multiplier: float,
    disto_loss_fn: DistogramLoss,
    mse_loss_fn: MSELoss,
    sigma_data: float,
    trunk_seed: int,
    diff_seed: int,
    w_clash: float,
    w_bond: float,
    w_rg: float,
) -> Dict[str, Any]:
    """Run one frozen-host micro-step (only `15,301` `tbm_bridge` params can ever receive gradients!)."""
    host = model.host
    ifd = sdev["ifd"]
    gt_c = sdev["gt_coords"]
    gt_m = sdev["gt_atom_mask"]
    valid_a = gt_m > 0.5
    supervised_count = int(valid_a.sum().item())
    assert supervised_count > 0
    L = len(ifd["token_index"])
    enable_tbm = (arm != "off")

    rna_tok = extract_rna_token_mask(ifd, L)
    rep = ifd["distogram_rep_atom_mask"].bool()
    chain = ifd["asym_id"]
    is_rna_a = ifd["is_rna"].bool()
    is_prot_a = ifd["is_protein"].bool()
    is_nuc_a = is_rna_a | ifd["is_dna"].bool()
    a2t = ifd["atom_to_token_idx"].long()

    cm = crop_masks(
        is_cropped=sdev["is_cropped"],
        visible=valid_a[rep],
        chain=chain,
        original_index=sdev["token_orig_res_id"],
    )
    if sdev["is_cropped"]:
        assert not cm["global_rg"] and not cm["global_pose"]

    # Audit col-107 zero-geom invariance on every active template block!
    col107_diff_cells = 0
    zero_geom_dgram_max = 0.0
    zero_geom_uv_max = 0.0
    if enable_tbm and bool(ifd.get("rna_tpl_has", False)):
        for blk in ifd["rna_tpl_blocks"]:
            for k_sl in blk["slots"]:
                f_true, d_true, _, _ = h2c.features111_v2_col107_fixed(ifd, k_sl, blk, zero_geom=False)
                f_zg, d_zg, _, _ = h2c.features111_v2_col107_fixed(ifd, k_sl, blk, zero_geom=True)
                assert torch.equal(d_true, d_zg)
                col107_diff_cells += int((f_true[..., 107] != f_zg[..., 107]).sum().item())
                zero_geom_dgram_max = max(zero_geom_dgram_max, float(f_zg[..., :39].abs().max().item()))
                zero_geom_uv_max = max(zero_geom_uv_max, float(f_zg[..., 104:107].abs().max().item()))
        assert col107_diff_cells == 0, f"FATAL: col 107 differed on {col107_diff_cells} cells!"
        assert zero_geom_dgram_max == 0.0 and zero_geom_uv_max == 0.0

    cpu_st = torch.get_rng_state()
    cuda_st = torch.cuda.get_rng_state()
    np_st = np.random.get_state()
    py_st = random.getstate()
    try:
        ctx = model.encode_2d(
            rna_tok,
            chain,
            has_protein_context=sdev["orig_has_protein"],
            cond=sdev["cond"],
        )
        torch.manual_seed(trunk_seed)
        torch.cuda.manual_seed(trunk_seed)
        np.random.seed(trunk_seed)
        random.seed(trunk_seed)

        s_in, s_st, z_st, tbm_applied = model.forward_trunk(
            ifd,
            ctx,
            n_cycle=n_cycle,
            train_grad=(enable_tbm and bool(ifd.get("rna_tpl_has", False))),
            use_bf16_trunk=False,
            depth_feat=sdev["depth_feat"],
            rnet2_cond=sdev["rnet2_cond"],
            enable_tbm=enable_tbm,
        )
        z_diff = model.refine_pair(z_st, rna_tok, ctx)

        with torch.autocast(device_type="cuda", enabled=False):
            disto_logits = host.distogram_head(z_diff.float())
            l_dist = disto_loss_fn(logits=disto_logits, true_coordinate=gt_c, coordinate_mask=gt_m, rep_atom_mask=rep)
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff.float(), False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

            torch.manual_seed(diff_seed)
            torch.cuda.manual_seed(diff_seed)
            np.random.seed(diff_seed)
            random.seed(diff_seed)

            eff_bs = int(diff_bs)
            eff_chunk = min(int(diff_chunk), eff_bs)
            _rot_rng = np.random.default_rng(int(diff_seed) ^ 0x5A5A5A5A)
            _orig_urr = _ptx_utils.uniform_random_rotation

            def _det_urr(N_sample: int = 1) -> torch.Tensor:
                r = Rotation.random(num=N_sample, random_state=_rot_rng)
                return torch.from_numpy(r.as_matrix()).float()

            active_noise_sampler = StratifiedPermutedNoiseSampler(host.train_noise_sampler, seed=int(diff_seed) ^ 0xA5A5A5A5)
            _ptx_utils.uniform_random_rotation = _det_urr
            try:
                _, x_den_f, sig_f = sample_diffusion_training(
                    noise_sampler=active_noise_sampler,
                    denoise_net=host.diffusion_module,
                    label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
                    input_feature_dict=ifd,
                    s_inputs=s_in.float(), s_trunk=s_st.float(), z_trunk=None,
                    pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                    N_sample=eff_bs, diffusion_chunk_size=eff_chunk,
                    use_conditioning=True, enable_efficient_fusion=False,
                )
            finally:
                _ptx_utils.uniform_random_rotation = _orig_urr

            with torch.no_grad():
                true_aligned, _ = mse_loss_fn.weighted_rigid_align(
                    pred_coordinate=x_den_f.float(), true_coordinate=gt_c, coordinate_mask=gt_m,
                    is_dna=ifd["is_dna"], is_rna=ifd["is_rna"], is_ligand=ifd["is_ligand"],
                )
                iface_a = _chunked_interface_atom_mask(gt_c, valid_a, is_rna_a, is_prot_a, cutoff=8.0, chunk=512)

            per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
            atom_sq = (1.0 / 3.0) * (x_den_f.float() - true_aligned.detach()).pow(2).sum(dim=-1) * per_sample_scale[:, None]
            l_mse = domain_mean(
                atom_sq,
                {
                    "rna": (valid_a & is_rna_a).unsqueeze(0),
                    "protein": (valid_a & is_prot_a).unsqueeze(0),
                    "interface": (valid_a & iface_a).unsqueeze(0),
                },
            )
            l_sl = smooth_lddt(x_den_f.float(), gt_c, valid_a, is_nuc_a, chunk=256, rna=is_rna_a, protein=is_prot_a)
            reg = compute_low_noise_geom_reg_p2(
                x_den_f.float(), sig_f.float(), gt_m, a2t, chain,
                sdev["token_orig_res_id"], sdev["train_o3p_pairs"],
                atom_ref_uid=sdev["atom_ref_uid"],
                clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=2.0, block_size=256,
            )
            rgs = rg_losses(x_den_f.float(), gt_c, valid_a, is_rna_a, is_cropped=sdev["is_cropped"], low_noise=(sig_f < 2.0))
            l_rg = rgs["rna"] if (sdev["is_cropped"] or not sdev["orig_has_protein"]) else 0.5 * (rgs["rna"] + rgs["whole"])

            loss = (
                4.0 * (l_mse + l_sl)
                + 1.0 * l_dist
                + float(w_clash) * reg["loss_clash"]
                + float(w_bond) * reg["loss_bond"]
                + float(w_rg) * l_rg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {sdev['pdb_id']}!")
            if tbm_applied and loss.requires_grad:
                (loss * float(loss_multiplier)).backward()
    finally:
        torch.set_rng_state(cpu_st)
        torch.cuda.set_rng_state(cuda_st)
        np.random.set_state(np_st)
        random.setstate(py_st)

    bridge_blocks = list(model.tbm_bridge.last_block_rel_rms) if (tbm_applied and model.tbm_bridge is not None) else []
    max_blk_rel = max((b["rel_post"] for b in bridge_blocks), default=0.0)
    return {
        "slot_idx": int(sdev["slot_idx"]),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "req_rna_msa": bool(sdev["req_rna_msa"]),
        "rna_nonq_depth": int(sdev["rna_nonq_depth"]),
        "depth_feat": round(float(sdev["depth_feat"]), 6),
        "tbm_applied": bool(tbm_applied),
        "n_tbm_blocks": len(bridge_blocks),
        "block_rel_rms": bridge_blocks,
        "max_block_rel_rms": round(max_blk_rel, 6),
        "col107_diff_cells": int(col107_diff_cells),
        "loss": round(float(loss.detach().item()), 6),
        "mse": round(float(l_mse.detach().item()), 6),
        "slddt": round(float(l_sl.detach().item()), 6),
        "dist": round(float(l_dist.detach().item()), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tbm_arm", type=str, required=True, choices=["off", "zero_geom", "true_geom"])
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--schedule_dir", type=Path, required=True)
    ap.add_argument("--init_from_stage1_ema", type=str, default="")
    ap.add_argument("--rna_msa_index_json", type=Path, default=DEFAULT_RNA_MSA_357_JSON)
    ap.add_argument("--tbm_drop", type=float, default=0.50)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=384)
    ap.add_argument("--diff_bs", type=int, default=2)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_tbm", type=float, default=1.0e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--w_clash", type=float, default=5.0)
    ap.add_argument("--w_bond", type=float, default=0.10)
    ap.add_argument("--w_rg", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--parity_smoke", type=int, default=3)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, f"Expected 2-GPU DDP, got world_size={world_size}"

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        enforce_fp32_no_tf32()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        # Verify pinned MSA357 index SHA fail-closed!
        rna_msa_sha = h2c.sha256_file(args.rna_msa_index_json)
        if rna_msa_sha != h2c.EXPECTED_RNA_MSA_357_SHA:
            raise RuntimeError(f"H2 requires pinned rna_msa_sequence357.json ({h2c.EXPECTED_RNA_MSA_357_SHA}), got {rna_msa_sha}")

        # Verify Node C `frozen_rule_control` (`A原/A35`, ZERO >0.95)
        tbm_provider = h2c.FrozenRuleControlProvider()
        banned, ban_sha = pworker.load_ban_future_250630()
        ban_set = set(banned)

        sched_p = args.schedule_dir / "h2_schedule.json"
        steps_p = args.schedule_dir / "h2_steps.jsonl"
        sched_obj = json.loads(sched_p.read_text(encoding="utf-8"))
        total_steps = len([l for l in steps_p.open() if l.strip()])
        target_end_step = min(int(args.parity_smoke), total_steps) if args.parity_smoke > 0 else total_steps
        by_step_rank: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for sl in sched_obj["slots"]:
            by_step_rank[(int(sl["step"]), int(sl["rank_owner"]))].append(sl)
        for k in by_step_rank:
            by_step_rank[k].sort(key=lambda x: int(x["local_mi"]))

        # Load frozen Protenix V1-0630 host + immediate FP32 / TF32=False re-lock!
        host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
        assert host_sha == EXPECTED_HOST_SHA
        cfg.enable_tf32 = False
        enforce_fp32_no_tf32(cfg)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        cfg.use_msa = True
        cfg.use_rna_msa = True
        cfg.use_template = True

        model = UnifiedFlagshipV3J2Model(
            host,
            use_rfm_branch=False,
            use_rnet2_s_only=False,
            prebuild_tbm_bridge=False,
            prediff_blocks=2,
            init_seed=args.seed,
        )
        if args.init_from_stage1_ema.strip():
            ck_s1 = torch.load(Path(args.init_from_stage1_ema), map_location="cpu", weights_only=True)
            sd_s1 = ck_s1["ema"] if "ema" in ck_s1 else ck_s1["trainable"]
            # Load matching host/base weights if present
            pmap_all = dict(model.named_parameters())
            with torch.no_grad():
                for k, v in sd_s1.items():
                    if k in pmap_all and not k.startswith("tbm_bridge."):
                        pmap_all[k].copy_(v.to(device=device, dtype=pmap_all[k].dtype))

        # Attach Route-1 H2 Per-Chain 111-col bridge (`use_mutual_consistency=False`, `col107` fixed, `cap=0.015`)
        model.tbm_bridge = h2c.H2PerChainRNATemplateBridge(
            model.host.template_embedder,
            seed=args.seed + 97,
            scale_mode="sqrt_m",
            max_rel_rms=0.015,
        ).to(device)

        # STRICTLY FREEZE ALL NON-TBM PARAMETERS & BUFFERS!
        model.eval()
        for n, p in model.named_parameters():
            if n.startswith("tbm_bridge."):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        model.tbm_bridge.train()

        trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        n_trainable = sum(p.numel() for _, p in trainable_params)
        assert n_trainable == 15301 and all(n.startswith("tbm_bridge.") for n, _ in trainable_params), (
            f"Expected ONLY 15,301 tbm_bridge params trainable, got {n_trainable}"
        )

        # Broadcast bridge weights across ranks and record frozen non-TBM fingerprint
        with torch.no_grad():
            for _, p in trainable_params:
                dist.broadcast(p.data, src=0)
        frozen_non_tbm_sha0 = _non_tbm_state_sha(model)

        # Independent AdamW + EMA strictly over the 15,301 bridge params!
        optimizer = torch.optim.AdamW([p for _, p in trainable_params], lr=float(args.lr_tbm), weight_decay=float(args.weight_decay))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        ema = {k: v.detach().clone() for k, v in _tbm_state_dict(model).items()}

        disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
        mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
        sigma_data = float(cfg.model.diffusion_module.sigma_data)

        feat = T001BioassemblyFeaturizer(
            rfm_provider=None,
            banned_template_pdbs=banned,
            rna_msa_index_json=args.rna_msa_index_json,
            rna_msa_raw_dir=RT / "rna_msa/msas",
            enable_prot_msa=True,
            enable_prot_template=True,
            enable_rna_msa=True,
            rna_msa_drop_prob=0.0,
            rfm_drop_prob=1.0,
            rfm_corrupt_prob=0.0,
            stage="train",
            ref_pos_augment=True,
            global_cutoff_date="2025-06-30",
        )

        manifest_contract = {
            "stage": "route1_h2_perchain_tbm_ddp_v1",
            "tbm_arm": str(args.tbm_arm),
            "schedule_sha256": h2c.sha256_file(sched_p),
            "frozen_rule_control_build_id": tbm_provider.build_id,
            "rna_msa_index_sha256": rna_msa_sha,
            "ban_future_sha256": ban_sha,
            "use_mutual_consistency": False,
            "max_rel_rms": 0.015,
            "col107_fixed": True,
        }
        config_contract = {
            "tbm_arm": str(args.tbm_arm),
            "tbm_drop": float(args.tbm_drop),
            "lr_tbm": float(args.lr_tbm),
            "weight_decay": float(args.weight_decay),
            "crop_size": int(args.crop_size),
            "diff_bs": int(args.diff_bs),
            "seed": int(args.seed),
        }

        def _build_slot_sample(sl: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            bio = feat.load_bioassembly(Path(sl["bioassembly_pkl"]))
            tag = str(sl["slot_seed_tag"])
            dom = str(sl["domain"]).upper()
            samp = feat.build_sample(
                bio,
                domain=dom,
                slot_seed_tag=tag,
                crop_size=int(args.crop_size),
                full_max_tokens=int(args.full_max_tokens),
                training=True,
                rnp_interface_safe_crop=True,
                force_rna_msa=True,
                include_gt_labels=True,
            )
            tpl_audit = json.loads(json.dumps(feat.template_featurizer._last_strict_audit, default=str, allow_nan=False))
            taud = audit_template_records(tpl_audit, str(sl["pdb_id"]), ban_set)
            assert not taud["violations"], f"Protein template violation: {taud['violations']}"

            # Attach per-chain H2 templates using IDENTICAL crop/seed/drop/K across all 3 arms!
            crop_res = crop_bioassembly_v2(
                bio, domain=dom, crop_size=int(args.crop_size), full_max_tokens=int(args.full_max_tokens),
                crop_seed_tag=f"{tag}|crop", training=True, rnp_interface_safe_crop=True,
            )
            ta_c, aa_c = crop_res["token_array"], crop_res["atom_array"]
            ca_c = aa_c[ta_c.get_annotation("centre_atom_index")]
            ifd_tbm, tmeta = tbm_provider.attach_perchain_h2(
                samp["input_feature_dict"],
                pdb_id=str(sl["pdb_id"]).lower(),
                release_date=str(sl["release_date"]),
                token_is_rna=ca_c.is_rna.astype(bool),
                token_asym_id=ca_c.asym_id_int.astype(np.int64),
                token_entity_seq_sha=feat._entity_rna_seq_shas(bio, ta_c, aa_c),
                token_orig_pos1=samp["token_orig_res_id"].numpy().astype(np.int64),
                token_is_c1p_rep=_extract_c1p_center_mask(ta_c, aa_c),
                slot_seed_tag=tag,
                arm=str(args.tbm_arm),
                tbm_drop=float(args.tbm_drop),
                training=True,
            )
            samp["input_feature_dict"] = ifd_tbm
            return samp, tmeta

        def _execute_step(step_num: int) -> Dict[str, Any]:
            t_s0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            pre_live_sha, pre_ema_sha = _verify_cross_rank_tbm(model, ema, rank, world_size)
            pre_opt_sha = _state_dict_sha(optimizer.state_dict())[:16]

            rank_slots = by_step_rank[(step_num, rank)]
            all_step_slots = by_step_rank[(step_num, 0)] + by_step_rank[(step_num, 1)]
            w_scale = float(world_size) / max(1e-8, math.fsum(float(s.get("assembly_weight", 1.0)) for s in all_step_slots))

            local_ml: List[Dict[str, Any]] = []
            for sl in rank_slots:
                samp, tmeta = _build_slot_sample(sl)
                sl_pack = {**sl, "stream": str(sl.get("stream", "main"))}
                sdev = _pack_sdev(samp, None, sl_pack, model.host, device)
                ml = _step_micro_h2(
                    model,
                    sdev,
                    arm=str(args.tbm_arm),
                    n_cycle=int(sl["n_cycle"]),
                    diff_bs=int(args.diff_bs),
                    diff_chunk=int(args.diff_chunk),
                    loss_multiplier=float(sl.get("assembly_weight", 1.0)) * w_scale,
                    disto_loss_fn=disto_loss_fn,
                    mse_loss_fn=mse_loss_fn,
                    sigma_data=sigma_data,
                    trunk_seed=int(sl["trunk_seed"]),
                    diff_seed=int(sl["diff_seed"]),
                    w_clash=float(args.w_clash),
                    w_bond=float(args.w_bond),
                    w_rg=float(args.w_rg),
                )
                ml["rank"] = int(rank)
                ml["tbm_reason"] = str(tmeta["reason"])
                ml["chains_mapped"] = list(tmeta["chains_mapped"])
                local_ml.append(ml)
                del sdev, samp

            # Verify ZERO gradients on ALL frozen non-TBM parameters!
            non_tbm_grads = [n for n, p in model.named_parameters() if (not n.startswith("tbm_bridge.")) and p.grad is not None]
            assert not non_tbm_grads, f"FATAL: Non-TBM frozen parameter received grad: {non_tbm_grads[:5]}"

            loc_tbm_active = int(any(bool(m["tbm_applied"]) for m in local_ml))
            tbm_cnt_t = torch.tensor([loc_tbm_active], dtype=torch.long, device=device)
            dist.all_reduce(tbm_cnt_t, op=dist.ReduceOp.SUM)
            n_active_ranks = int(tbm_cnt_t.item())
            tbm_glob_active = (n_active_ranks > 0)

            grad_norm_tbm = 0.0
            grad_nonzero_params = 0
            optimizer_stepped = False
            if tbm_glob_active:
                # Sync gradients across ranks (empty rank contributes zero tensor; average over active ranks!)
                tbm_ps = [p for _, p in trainable_params]
                for p in tbm_ps:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(float(n_active_ranks))
                sq_sum = sum(float(p.grad.detach().float().square().sum().item()) for p in tbm_ps)
                grad_norm_tbm = math.sqrt(sq_sum)
                grad_nonzero_params = sum(int(p.grad.detach().norm().item() > 0.0) for p in tbm_ps)
                assert math.isfinite(grad_norm_tbm)
                torch.nn.utils.clip_grad_norm_(tbm_ps, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer_stepped = True
                with torch.no_grad():
                    sd_live = _tbm_state_dict(model)
                    dec_ema = min(float(args.ema_decay), (1.0 + step_num) / (10.0 + step_num))
                    for k, v in ema.items():
                        v.mul_(dec_ema).add_(sd_live[k], alpha=1.0 - dec_ema)
            else:
                optimizer.zero_grad(set_to_none=True)

            live_sha, ema_sha = _verify_cross_rank_tbm(model, ema, rank, world_size)
            post_opt_sha = _state_dict_sha(optimizer.state_dict())[:16]
            frozen_intact = (_non_tbm_state_sha(model) == frozen_non_tbm_sha0) and bool(model.verify_frozen_intact())
            assert frozen_intact, "FATAL: Frozen host / non-TBM parameter or buffer drifted!"

            if not tbm_glob_active:
                assert live_sha == pre_live_sha and ema_sha == pre_ema_sha and post_opt_sha == pre_opt_sha, (
                    "FATAL: Both-empty or off step modified bridge weights/EMA/optimizer!"
                )

            gathered = [None, None]
            dist.all_gather_object(gathered, local_ml)
            all_ml = sorted(gathered[0] + gathered[1], key=lambda x: x["slot_idx"])
            return {
                "step": int(step_num),
                "tbm_arm": str(args.tbm_arm),
                "tbm_glob_active": bool(tbm_glob_active),
                "n_active_ranks": int(n_active_ranks),
                "optimizer_stepped": bool(optimizer_stepped),
                "loss": round(float(np.mean([m["loss"] for m in all_ml])), 6),
                "grad_norm_tbm": round(float(grad_norm_tbm), 6),
                "grad_nonzero_tensors": int(grad_nonzero_params),
                "max_block_rel_rms": round(max((m["max_block_rel_rms"] for m in all_ml), default=0.0), 6),
                "col107_diff_cells_sum": sum(int(m["col107_diff_cells"]) for m in all_ml),
                "rna_msa_req_in_step": sum(int(m["req_rna_msa"]) for m in all_ml),
                "rna_msa_nonq_in_step": sum(int(m["rna_nonq_depth"] > 0) for m in all_ml),
                "pre_live_sha16": pre_live_sha,
                "live_sha16": live_sha,
                "pre_ema_sha16": pre_ema_sha,
                "ema_sha16": ema_sha,
                "pre_opt_sha16": pre_opt_sha,
                "opt_sha16": post_opt_sha,
                "frozen_non_tbm_intact": bool(frozen_intact),
                "sec": round(time.perf_counter() - t_s0, 2),
                "micros": all_ml,
            }

        smoke_records: List[Dict[str, Any]] = []
        save_step = target_end_step - 1
        ckpt_dir = args.out_dir / f"ckpt_step_{save_step:04d}"

        for step in range(1, target_end_step + 1):
            rec = _execute_step(step)
            smoke_records.append(rec)
            if rank == 0:
                print(
                    f"[H2-{args.tbm_arm}] step {step}/{target_end_step} active={rec['tbm_glob_active']}(r={rec['n_active_ranks']}) "
                    f"loss={rec['loss']:.6f} gn_tbm={rec['grad_norm_tbm']:.5f} rel_rms={rec['max_block_rel_rms']:.6f} "
                    f"col107_diff={rec['col107_diff_cells_sum']} msa={rec['rna_msa_req_in_step']}/{rec['rna_msa_nonq_in_step']} "
                    f"frozen_ok={rec['frozen_non_tbm_intact']} {rec['sec']:.1f}s",
                    flush=True,
                )
            if args.parity_smoke > 0 and step == save_step:
                _save_h2_ckpt(
                    ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                    step=step, manifest=manifest_contract, config=config_contract, rank=rank,
                )

        if args.parity_smoke > 0:
            loaded_step = _load_h2_ckpt(
                ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                manifest=manifest_contract, config=config_contract, device=device,
            )
            assert loaded_step == save_step
            replay_rec = _execute_step(target_end_step)
            orig_rec = smoke_records[-1]
            loss_diff = abs(float(replay_rec["loss"]) - float(orig_rec["loss"]))
            live_exact = (replay_rec["live_sha16"] == orig_rec["live_sha16"])
            ema_exact = (replay_rec["ema_sha16"] == orig_rec["ema_sha16"])
            opt_exact = (replay_rec["opt_sha16"] == orig_rec["opt_sha16"])
            frozen_ok = bool(replay_rec["frozen_non_tbm_intact"])
            assert loss_diff == 0.0 and live_exact and ema_exact and opt_exact and frozen_ok
            if rank == 0:
                rep = {
                    "status": "PASS",
                    "tbm_arm": str(args.tbm_arm),
                    "n_trainable_params": n_trainable,
                    "use_mutual_consistency": False,
                    "max_rel_rms_cap": 0.015,
                    "col107_fixed": True,
                    "rna_msa_index_sha256": rna_msa_sha,
                    "frozen_rule_control_build_id": tbm_provider.build_id,
                    "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                    "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                    "frozen_non_tbm_sha256": frozen_non_tbm_sha0,
                    "frozen_non_tbm_intact": frozen_ok,
                    "replay_loss_abs_diff": loss_diff,
                    "live_exact": live_exact,
                    "ema_exact": ema_exact,
                    "opt_exact": opt_exact,
                    "steps": smoke_records,
                    "original_last": orig_rec,
                    "replay_last": replay_rec,
                }
                atomic_write_json(args.out_dir / f"parity_smoke_{args.tbm_arm}.json", rep)
                print(
                    f"[H2-{args.tbm_arm} PARITY SMOKE PASS] loss_diff={loss_diff} live_exact={live_exact} "
                    f"ema_exact={ema_exact} opt_exact={opt_exact} frozen_ok={frozen_ok}",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
