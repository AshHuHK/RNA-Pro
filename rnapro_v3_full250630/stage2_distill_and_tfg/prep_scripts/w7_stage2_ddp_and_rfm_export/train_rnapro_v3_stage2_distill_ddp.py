#!/usr/bin/env python3
"""Task 2 (`W7_4090_STAGE2_TRAINER_MIXED_SCHED_AND_RFM_EXPORT_PREP`):
Stage-2 Joint Distillation Dual-GPU Deterministic DDP Trainer (`train_rnapro_v3_stage2_distill_ddp.py`).

Builds cleanly on `phase0_full250630/train_rnapro_v3_full250630_ddp.py` (SHA `1184585f`, with post-init
`allow_tf32=False` hard re-lock!) and `stage2_prefetch_worker.py`:
  - `--init_from_stage1_ema <ema_eval.pt>`: zero-drift initialization from Stage-1 Flagship EMA into both
    live & EMA weights (inheriting `RNet2 s-only`, `RFM-v4`, and optional dormant/active `J2` TBM!).
  - Multi-directory S-only `RNet2` (`nodeA + union744 + w4/rfam15 + w5/tier1`, `rnet2_z_params == 0`).
  - Dual-route `RFM-v4` prior (Real PDB -> strict OOF; Rfam 15.0 / Tier-1 TFG -> `RFM-v4 Full`).
  - Per-source loss weighting (`w_real=1.0`, `w_onehop=0.5`, `w_rfam=0.7`, `w_tfg=0.8` × per-slot `conf_weight`,
    plus `w_clash=5.0, w_bond=0.10, w_rg=0.10`).
  - Full atomic resumable DDP checkpoints + `--parity_smoke 3` verifying `replay_loss_abs_diff == 0.0`,
    `live_exact == True`, `ema_exact == True`, `rnet2_z_params == 0`, and `frozen_host_intact == True`!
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

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import gc
import io
import json
import math
import multiprocessing as mp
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
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W7_DIR = HUB / "node4090/w7_stage2_ddp_and_rfm_export"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (
    str(W7_DIR), str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR), str(T001_CODE),
    str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"),
    str(WORK_V2), str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402

from ddp_resume_state import file_sha256, load_full_ddp_checkpoint, save_full_ddp_checkpoint  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
import stage2_prefetch_worker as s2worker  # noqa: E402
from train_flagship_ddp import broadcast_model_and_verify, verify_cross_rank_parity  # noqa: E402
from train_rnapro_v3_full250630_ddp import (  # noqa: E402
    EXPECTED_HOST_SHA,
    StratifiedPermutedNoiseSampler,
    _pack_sdev,
    atomic_write_json,
    audit_template_records,
    sync_grads_and_indclip_multi,
    utc_now,
)
from train_t001 import _chunked_interface_atom_mask  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _step_micro_stage2(
    model: UnifiedFlagshipV3J2Model,
    sdev: Dict[str, Any],
    *,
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
    enable_tbm: bool,
    use_bf16_trunk: bool,
    source_kind: str,
) -> Dict[str, Any]:
    host = model.host
    ifd = sdev["ifd"]
    gt_c = sdev["gt_coords"]
    gt_m = sdev["gt_atom_mask"]
    valid_a = gt_m > 0.5
    supervised_count = int(valid_a.sum().item())
    assert supervised_count > 0, f"Zero supervised atoms on {sdev['pdb_id']}!"
    L = len(ifd["token_index"])
    is_onehop = (sdev["domain"] == "ONEHOP_RBP" or source_kind == "onehop")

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

    rnet2_audit: List[Dict[str, Any]] = []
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
            train_grad=True,
            use_bf16_trunk=bool(use_bf16_trunk),
            depth_feat=sdev["depth_feat"],
            rnet2_cond=sdev["rnet2_cond"],
            enable_tbm=enable_tbm,
            rnet2_audit=rnet2_audit,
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
                iface_a = (
                    torch.zeros_like(valid_a)
                    if is_onehop
                    else _chunked_interface_atom_mask(gt_c, valid_a, is_rna_a, is_prot_a, cutoff=8.0, chunk=512)
                )

            per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
            atom_sq = (1.0 / 3.0) * (x_den_f.float() - true_aligned.detach()).pow(2).sum(dim=-1) * per_sample_scale[:, None]
            if is_onehop:
                prot = (valid_a & is_prot_a).unsqueeze(0)
                if bool(is_rna_a.any()) or not bool(prot.any()):
                    raise ValueError("1-Hop requires supervised protein and no RNA")
                empty = torch.zeros_like(prot)
                l_mse = domain_mean(atom_sq, {"rna": empty, "protein": prot, "interface": empty})
            else:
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
            if is_onehop:
                l_rg = rgs["whole"] if (not sdev["is_cropped"]) else gt_c.new_zeros(())
            else:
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
            (loss * float(loss_multiplier)).backward()
    finally:
        torch.set_rng_state(cpu_st)
        torch.cuda.set_rng_state(cuda_st)
        np.random.set_state(np_st)
        random.setstate(py_st)

    has_rnet2 = bool(sdev["rnet2_cond"] is not None and sdev["rnet2_cond"].get("has_rnet2", False))
    return {
        "slot_idx": int(sdev["slot_idx"]),
        "slot_sha256": str(sdev["slot_sha256"]),
        "stream": str(sdev["stream"]),
        "source_kind": str(source_kind),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_atoms": int(gt_c.shape[0]),
        "supervised_count": int(supervised_count),
        "loss_multiplier": round(float(loss_multiplier), 8),
        "msa_rows": int(ifd["msa"].shape[0]),
        "n_cycle": int(n_cycle),
        "is_cropped": bool(sdev["is_cropped"]),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "rnet2_used": has_rnet2,
        "tbm_used": bool(tbm_applied),
        "loss": round(float(loss.detach().item()), 6),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
    }


class Stage2SlotPrefetcher:
    def __init__(self, slots: List[Dict[str, Any]], worker_cfg: Dict[str, Any], workers: int):
        self.slots = slots
        self.workers = max(1, int(workers))
        self.idx = 0
        self.pending: Dict[int, Any] = {}
        self.window = max(2, 2 * self.workers)
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=s2worker.start_worker,
            initargs=(worker_cfg,),
        )
        for j in range(min(self.window, len(self.slots))):
            self.pending[j] = self.pool.submit(s2worker.fetch_slot, self.slots[j])

    def pop_next(self, expected_slot_idx: int):
        j = self.idx
        sl = self.slots[j]
        assert int(sl["slot_idx"]) == int(expected_slot_idx), f"Prefetch drift: {sl['slot_idx']} != {expected_slot_idx}"
        t0 = time.perf_counter()
        raw, tpl_audit, rnet2_bytes, audit_meta, cpu_s, _ = self.pending.pop(j).result(timeout=900)
        wait_s = time.perf_counter() - t0
        nxt = j + self.window
        if nxt < len(self.slots):
            self.pending[nxt] = self.pool.submit(s2worker.fetch_slot, self.slots[nxt])
        self.idx += 1
        samp = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        rnet2_cpu = torch.load(io.BytesIO(rnet2_bytes), map_location="cpu", weights_only=False) if rnet2_bytes is not None else None
        return samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Mixed Distillation Dual-GPU Deterministic DDP Trainer")
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--schedule_dir", type=Path, required=True, help="Output directory of build_stage2_mixed_schedule.py")
    ap.add_argument("--init_from_stage1_ema", type=str, default="", help="Stage-1 Flagship ema_eval.pt to initialize live & EMA weights")
    ap.add_argument("--rfm_oof_bindings", type=str, default="", help="Optional strict OOF bindings JSON for real PDB slots")
    ap.add_argument("--folds_jsonl", type=str, default="", help="Required when --rfm_oof_bindings is provided")
    ap.add_argument("--rfm_stage2_full_bindings", type=str, default="", help="RFM-v4 Full bindings JSON for Rfam 15.0 & Tier-1 TFG slots")
    ap.add_argument("--rna_msa_index_json", type=Path, default=PHASE0 / "stage0_shards/rna_msa_index_v3_8515.json")
    ap.add_argument(
        "--rnet2_search_dirs",
        type=str,
        default=",".join([
            str(HUB / "nodeA/rnet2_cache_w0_46"),
            str(PHASE0 / "rnet2_v4_union744"),
            str(W4_DIR / "rnet2_s_only"),
            str(W5_DIR / "tier1_tfg_hints_pack/rnet2_s_only_backfill"),
        ]),
    )
    ap.add_argument("--use_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_rnet2", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_rna_msa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--prebuild_tbm_bridge", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_accepted_dir", type=str, default="")
    ap.add_argument("--tbm_build_id", type=str, default="")
    ap.add_argument("--tbm_catalog_sha256", type=str, default="")
    ap.add_argument("--w_real", type=float, default=1.0)
    ap.add_argument("--w_onehop", type=float, default=0.5)
    ap.add_argument("--w_rfam", type=float, default=0.7)
    ap.add_argument("--w_tfg", type=float, default=0.8)
    ap.add_argument("--w_clash", type=float, default=5.0)
    ap.add_argument("--w_bond", type=float, default=0.10)
    ap.add_argument("--w_rg", type=float, default=0.10)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=384)
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_bf16_trunk", type=int, default=0, choices=[0, 1])
    ap.add_argument("--diff_bs", type=int, default=4)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_host", type=float, default=1.0e-5)
    ap.add_argument("--lr_new", type=float, default=5.0e-5)
    ap.add_argument("--lr_rnet2", type=float, default=2.5e-5)
    ap.add_argument("--lr_tbm", type=float, default=5.0e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--total_steps", type=int, default=0, help="0 = read from stage2_schedule.json")
    ap.add_argument("--max_steps_this_run", type=int, default=0)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--rnet2_drop_prob", type=float, default=0.25)
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=0.25)
    ap.add_argument("--tbm_drop_prob", type=float, default=0.50)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    ap.add_argument("--parity_smoke", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume_expected_sums_sha", type=str, default=None)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 2, f"Expected 2-GPU DDP (world_size=2), got {world_size}"

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        enforce_fp32_no_tf32()
        torch.use_deterministic_algorithms(bool(args.deterministic))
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

        sched_p = args.schedule_dir / "stage2_schedule.json"
        steps_p = args.schedule_dir / "stage2_steps.jsonl"
        source_p = args.schedule_dir / "source.json"
        assert sched_p.is_file() and steps_p.is_file() and source_p.is_file(), f"Incomplete schedule_dir: {args.schedule_dir}"
        tape_sha = file_sha256(sched_p)
        sched_obj = json.loads(sched_p.read_text(encoding="utf-8"))
        src_meta = json.loads(source_p.read_text(encoding="utf-8"))
        if src_meta.get("stage") == "STAGE2_MOCK_SMOKE" and args.parity_smoke <= 0:
            raise RuntimeError("Refusing STAGE2_MOCK_SMOKE schedule outside --parity_smoke!")
        step_meta_by_step = {int(r["step"]): r for r in (json.loads(l) for l in steps_p.open() if l.strip())}
        total_steps = int(args.total_steps) if int(args.total_steps) > 0 else len(step_meta_by_step)
        assert total_steps == len(step_meta_by_step)

        by_step_rank: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for sl in sched_obj["slots"] + sched_obj["onehop_slots"]:
            by_step_rank[(int(sl["step"]), int(sl["rank_owner"]))].append(sl)
        for k in by_step_rank:
            by_step_rank[k].sort(key=lambda x: int(x["local_mi"]))

        ban_list, ban_sha = s2worker.load_ban_future_250630()
        ban_set = set(ban_list)
        rnet2_dirs = [x.strip() for x in args.rnet2_search_dirs.split(",") if x.strip()]

        init_ema_sha = "NONE"
        if args.init_from_stage1_ema.strip():
            init_ema_p = Path(args.init_from_stage1_ema)
            assert init_ema_p.is_file(), f"Missing --init_from_stage1_ema: {init_ema_p}"
            init_ema_sha = file_sha256(init_ema_p)

        manifest_contract = {
            "stage": "stage2_joint_distill_ddp_v1",
            "tape_sha256": tape_sha,
            "steps_sha256": file_sha256(steps_p),
            "source_sha256": file_sha256(source_p),
            "ban_future_sha256": ban_sha,
            "init_from_stage1_ema_sha256": init_ema_sha,
            "rfm_oof_bindings_sha256": file_sha256(Path(args.rfm_oof_bindings)) if args.rfm_oof_bindings.strip() else "NONE",
            "rfm_stage2_full_bindings_sha256": file_sha256(Path(args.rfm_stage2_full_bindings)) if args.rfm_stage2_full_bindings.strip() else "NONE",
            "tbm_build_id": str(args.tbm_build_id) if args.enable_tbm else "DORMANT",
        }
        config_contract = {
            "arm": str(args.arm),
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "prebuild_tbm_bridge": bool(args.prebuild_tbm_bridge),
            "enable_tbm": bool(args.enable_tbm),
            "use_bf16_trunk": bool(args.use_bf16_trunk),
            "w_real": float(args.w_real),
            "w_onehop": float(args.w_onehop),
            "w_rfam": float(args.w_rfam),
            "w_tfg": float(args.w_tfg),
            "w_clash": float(args.w_clash),
            "w_bond": float(args.w_bond),
            "w_rg": float(args.w_rg),
            "crop_size": int(args.crop_size),
            "full_max_tokens": int(args.full_max_tokens),
            "diff_bs": int(args.diff_bs),
            "diff_chunk": int(args.diff_chunk),
            "lr_host": float(args.lr_host),
            "lr_new": float(args.lr_new),
            "lr_rnet2": float(args.lr_rnet2),
            "lr_tbm": float(args.lr_tbm),
            "total_steps": int(total_steps),
        }

        host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
        assert host_sha == EXPECTED_HOST_SHA, f"Host SHA mismatch: {host_sha}"
        # Hard FP32 / TF32=False re-lock right after Protenix.__init__ (W6 §36 fix!)
        cfg.enable_tf32 = False
        enforce_fp32_no_tf32(cfg)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 re-lock failed!"
        cfg.use_msa = True
        cfg.use_rna_msa = bool(args.enable_rna_msa)
        cfg.use_template = True

        model = UnifiedFlagshipV3J2Model(
            host,
            use_rfm_branch=bool(args.use_rfm),
            use_rnet2_s_only=bool(args.use_rnet2),
            prebuild_tbm_bridge=bool(args.prebuild_tbm_bridge),
            prediff_blocks=2,
            init_seed=args.seed,
            rnet2_max_rms_ratio=float(args.rnet2_max_rms_ratio) if args.rnet2_max_rms_ratio > 0 else None,
        )
        diags = model.checkpoint_diagnostics()
        assert int(diags["rnet2_z_params"]) == 0, f"Forbidden RNet2 z params: {diags}"

        # Zero-drift Stage-1 EMA initialization (when --init_from_stage1_ema provided and not resuming!)
        stage1_init_step = 0
        if args.init_from_stage1_ema.strip() and args.resume is None:
            ck_s1 = torch.load(Path(args.init_from_stage1_ema), map_location="cpu", weights_only=True)
            sd_s1 = ck_s1["ema"] if "ema" in ck_s1 else ck_s1["trainable"]
            model.load_trainable_state_dict(sd_s1)
            stage1_init_step = int(ck_s1.get("step", 0))
            if rank == 0:
                print(
                    f"[{args.arm}] Initialized live & EMA from Stage-1 ema_eval.pt "
                    f"(step={stage1_init_step}, sha={init_ema_sha[:16]})",
                    flush=True,
                )

        init_sha = broadcast_model_and_verify(model, rank, world_size, device)
        assert model.verify_frozen_intact(), "Frozen Protenix host check failed at startup!"
        model.set_train_mode()

        param_groups = model.trainable_param_groups(
            lr_host=args.lr_host, lr_new=args.lr_new, lr_rnet2=args.lr_rnet2,
            lr_tbm=args.lr_tbm, weight_decay=args.weight_decay,
        )
        named_clip_groups = [(g["name"], g["params"], 1.0) for g in param_groups]
        optimizer = torch.optim.AdamW(param_groups)

        def lr_lambda(step_idx: int) -> float:
            if step_idx < args.warmup_steps:
                return float(step_idx + 1) / float(max(1, args.warmup_steps))
            prog = float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

        disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
        mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
        sigma_data = float(cfg.model.diffusion_module.sigma_data)

        start_step = 0
        cum_stats = Counter()
        if args.resume is not None:
            rc = load_full_ddp_checkpoint(
                args.resume,
                model=model,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                manifest=manifest_contract,
                config=config_contract,
                device=device,
                expected_sha256sums=args.resume_expected_sums_sha,
            )
            start_step = int(rc["step"])
            cum_stats.update(rc["cursor"].get("cum_stats", {}))

        target_end_step = args.parity_smoke if args.parity_smoke > 0 else (args.max_steps_this_run if args.max_steps_this_run > 0 else total_steps)
        target_end_step = min(int(target_end_step), total_steps)
        assert target_end_step > start_step

        if rank == 0:
            atomic_write_json(
                args.out_dir / "run_config.json",
                {
                    "started_utc": utc_now(),
                    "host_sha256": host_sha,
                    "init_trainable_sha16": init_sha,
                    "stage1_init_step": stage1_init_step,
                    "diagnostics": diags,
                    "manifest_contract": manifest_contract,
                    "config_contract": config_contract,
                    "start_step": start_step,
                    "target_end_step": target_end_step,
                },
            )
            print(
                f"[{args.arm}] STAGE-2 READY | host={host_sha[:12]} init={init_sha} rnet2_z={diags['rnet2_z_params']} "
                f"steps={start_step+1}..{target_end_step}/{total_steps}",
                flush=True,
            )

        my_slots: List[Dict[str, Any]] = []
        for s_num in range(start_step + 1, target_end_step + 1):
            my_slots.extend(by_step_rank[(s_num, rank)])
        if args.parity_smoke > 0:
            assert target_end_step >= start_step + 2
            my_slots.extend(by_step_rank[(target_end_step, rank)])

        worker_cfg = {
            "scratch_dir": str(args.out_dir / f"worker_scratch_r{rank}"),
            "seed": int(args.seed) + 1000 * rank,
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "enable_tbm": bool(args.enable_tbm),
            "rfm_oof_bindings": str(args.rfm_oof_bindings),
            "folds_jsonl": str(args.folds_jsonl),
            "rfm_stage2_full_bindings": str(args.rfm_stage2_full_bindings),
            "rna_msa_index_json": str(args.rna_msa_index_json),
            "rnet2_search_dirs": rnet2_dirs,
            "tbm_accepted_dir": str(args.tbm_accepted_dir),
            "tbm_build_id": str(args.tbm_build_id),
            "tbm_catalog_sha256": str(args.tbm_catalog_sha256),
            "crop_size": int(args.crop_size),
            "full_max_tokens": int(args.full_max_tokens),
            "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
            "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
            "rfm_drop_prob": float(args.rfm_drop_prob),
            "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
            "rnet2_drop_prob": float(args.rnet2_drop_prob),
            "tbm_drop_prob": float(args.tbm_drop_prob),
        }

        source_w_cli = {
            "real_pdb": float(args.w_real),
            "onehop": float(args.w_onehop),
            "rfam15": float(args.w_rfam),
            "tier1_tfg": float(args.w_tfg),
        }

        prefetcher = Stage2SlotPrefetcher(my_slots, worker_cfg, workers=args.workers)
        log_path = args.out_dir / "train_log.jsonl"
        smoke_records: List[Dict[str, Any]] = []
        smoke_save_step = target_end_step - 1 if args.parity_smoke > 0 else 0
        smoke_ckpt_dir = args.out_dir / f"smoke_ckpt_step_{smoke_save_step:04d}"
        smoke_ckpt_receipt: Optional[Dict[str, Any]] = None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()

        def _execute_step(step_num: int) -> Dict[str, Any]:
            t_s0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            smeta = step_meta_by_step[step_num]
            rank_slots = by_step_rank[(step_num, rank)]

            # Normalize per-source weighted multipliers cleanly across all slots in this step on BOTH ranks!
            all_step_slots = by_step_rank[(step_num, 0)] + by_step_rank[(step_num, 1)]
            raw_ws = [
                source_w_cli[str(s["source_kind"])] * float(s.get("conf_weight", 1.0))
                for s in all_step_slots
            ]
            # Average gradient across world_size ranks: sum_all_slots(mult_i) == world_size
            w_scale = float(world_size) / max(1e-8, math.fsum(raw_ws))

            local_ml: List[Dict[str, Any]] = []
            local_err = ""
            try:
                for sl in rank_slots:
                    samp, tpl_audit, rnet2_cpu, audit_meta, _wait_s, _cpu_s = prefetcher.pop_next(int(sl["slot_idx"]))
                    assert int(audit_meta["forbidden_rfm_reads"]) == 0, "Forbidden RFM read!"
                    assert int(audit_meta["verification_failures"]) == 0, "RFM verification failure!"
                    taud = audit_template_records(tpl_audit, str(sl["pdb_id"]), ban_set)
                    assert not taud["violations"], f"Template violation: {taud['violations']}"

                    sk = str(sl["source_kind"])
                    mult = source_w_cli[sk] * float(sl.get("conf_weight", 1.0)) * w_scale
                    sdev = _pack_sdev(samp, rnet2_cpu, sl, model.host, device)
                    ml = _step_micro_stage2(
                        model,
                        sdev,
                        n_cycle=int(sl["n_cycle"]),
                        diff_bs=int(args.diff_bs),
                        diff_chunk=int(args.diff_chunk),
                        loss_multiplier=mult,
                        disto_loss_fn=disto_loss_fn,
                        mse_loss_fn=mse_loss_fn,
                        sigma_data=sigma_data,
                        trunk_seed=int(sl["trunk_seed"]),
                        diff_seed=int(sl["diff_seed"]),
                        w_clash=float(args.w_clash),
                        w_bond=float(args.w_bond),
                        w_rg=float(args.w_rg),
                        enable_tbm=bool(args.enable_tbm),
                        use_bf16_trunk=bool(args.use_bf16_trunk),
                        source_kind=sk,
                    )
                    ml["rank"] = int(rank)
                    local_ml.append(ml)
                    del sdev, samp, rnet2_cpu
            except Exception as exc:
                local_err = f"rank{rank}:{type(exc).__name__}:{exc}"
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            errs_all = [None, None]
            dist.all_gather_object(errs_all, local_err)
            if any(errs_all):
                raise RuntimeError(" | ".join(e for e in errs_all if e))

            rnet_glob_active = False
            if args.use_rnet2 and model.rnet2_s_branch is not None:
                loc_rn = any(bool(m["rnet2_used"]) for m in local_ml)
                rnet_glob_active = rnet_s.synchronize_activity(model.rnet2_s_branch, loc_rn)

            tbm_glob_active = False
            if model.tbm_bridge is not None:
                loc_tbm = int(any(bool(m["tbm_used"]) for m in local_ml))
                tbm_t = torch.tensor([loc_tbm], dtype=torch.long, device=device)
                dist.all_reduce(tbm_t, op=dist.ReduceOp.SUM)
                tbm_glob_active = bool(tbm_t.item() > 0)
                if not tbm_glob_active:
                    for p in model.tbm_parameters():
                        p.grad = None

            gstats = sync_grads_and_indclip_multi(named_clip_groups, world_size=world_size, device=device)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                sd = model.trainable_state_dict()
                dec_ema = min(float(args.ema_decay), (1.0 + step_num) / (10.0 + step_num))
                for k, v in ema.items():
                    if k.startswith("rnet2_s_branch.") and (not rnet_glob_active):
                        continue
                    if k.startswith("tbm_bridge.") and (not tbm_glob_active):
                        continue
                    v.mul_(dec_ema).add_(sd[k], alpha=1.0 - dec_ema)

            live_sha, ema_sha = verify_cross_rank_parity(model, ema, rank, world_size)
            dt = time.perf_counter() - t_s0

            gathered = [None, None]
            dist.all_gather_object(
                gathered,
                {
                    "rank": rank,
                    "ml": local_ml,
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                },
            )
            all_ml = sorted(gathered[0]["ml"] + gathered[1]["ml"], key=lambda x: x["slot_idx"])
            src_breakdown = Counter(m["source_kind"] for m in all_ml)
            rec = {
                "step": int(step_num),
                "utc": utc_now(),
                "n_slots_in_step": len(all_ml),
                "aux_per_rank": int(smeta["aux_per_rank"]),
                "source_counts": dict(src_breakdown),
                "loss": round(math.fsum(m["loss"] * m["loss_multiplier"] for m in all_ml) / world_size, 6),
                "mse": round(float(np.mean([m["mse"] for m in all_ml])), 5),
                "slddt": round(float(np.mean([m["slddt"] for m in all_ml])), 5),
                "dist": round(float(np.mean([m["dist"] for m in all_ml])), 5),
                "rfm_on_in_step": sum(int(m["rfm_used"]) for m in all_ml),
                "rnet2_on_in_step": sum(int(m["rnet2_used"]) for m in all_ml),
                "tbm_on_in_step": sum(int(m["tbm_used"]) for m in all_ml),
                "gstats": gstats,
                "live_sha16": live_sha,
                "ema_sha16": ema_sha,
                "sec": round(dt, 2),
                "peak_alloc_gib_by_rank": [gathered[0]["peak_alloc_gib"], gathered[1]["peak_alloc_gib"]],
                "micros": all_ml,
            }
            return rec

        try:
            for step in range(start_step + 1, target_end_step + 1):
                rec = _execute_step(step)
                cum_stats["slots"] += rec["n_slots_in_step"]
                cum_stats["rfm_on"] += rec["rfm_on_in_step"]
                cum_stats["rnet2_on"] += rec["rnet2_on_in_step"]
                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                    gs = rec["gstats"]
                    print(
                        f"[{args.arm}] step {step:4d}/{total_steps} slots={rec['n_slots_in_step']} "
                        f"src={rec['source_counts']} | loss={rec['loss']:.5f} gn_h={gs['gn_host_pre']:.2f} "
                        f"gn_2d={gs.get('gn_new_2d_pre', 0):.3f} gn_rn={gs.get('gn_rnet2_pre', 0):.3f} "
                        f"rfm={rec['rfm_on_in_step']} rn={rec['rnet2_on_in_step']} | "
                        f"{rec['sec']:.1f}s alloc={rec['peak_alloc_gib_by_rank']}",
                        flush=True,
                    )

                if args.parity_smoke > 0:
                    smoke_records.append(rec)
                    if step == smoke_save_step:
                        assert model.verify_frozen_intact(), "Frozen host drifted!"
                        cursor = {"next_step": step + 1, "cum_stats": dict(cum_stats)}
                        smoke_ckpt_receipt = save_full_ddp_checkpoint(
                            smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                            step=step, cursor=cursor, manifest=manifest_contract, config=config_contract,
                            device=device, write_ema_eval=True,
                        )
                elif (args.save_every > 0 and step % args.save_every == 0) or step == target_end_step:
                    assert model.verify_frozen_intact(), f"Frozen host drifted at step {step}!"
                    ck_dir = args.out_dir / f"ckpt_step_{step:04d}"
                    save_full_ddp_checkpoint(
                        ck_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                        step=step, cursor={"next_step": step + 1, "cum_stats": dict(cum_stats)},
                        manifest=manifest_contract, config=config_contract, device=device, write_ema_eval=True,
                    )

            if args.parity_smoke > 0:
                assert len(smoke_records) >= 2 and smoke_ckpt_receipt is not None
                load_full_ddp_checkpoint(
                    smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                    manifest=manifest_contract, config=config_contract, device=device,
                    expected_sha256sums=smoke_ckpt_receipt["sha256sums_sha256"],
                )
                replay_rec = _execute_step(target_end_step)
                orig_rec = smoke_records[-1]
                loss_diff = abs(float(replay_rec["loss"]) - float(orig_rec["loss"]))
                live_exact = replay_rec["live_sha16"] == orig_rec["live_sha16"]
                ema_exact = replay_rec["ema_sha16"] == orig_rec["ema_sha16"]
                frozen_intact = bool(model.verify_frozen_intact())
                if rank == 0:
                    rep = {
                        "arm": args.arm,
                        "status": "PASS" if (loss_diff == 0.0 and live_exact and ema_exact and frozen_intact) else "FAIL",
                        "replay_loss_abs_diff": loss_diff,
                        "live_exact": live_exact,
                        "ema_exact": ema_exact,
                        "rnet2_z_params": int(diags["rnet2_z_params"]),
                        "frozen_host_intact": frozen_intact,
                        "stage1_ema_init_sha256": init_ema_sha,
                        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                        "saved_step": smoke_save_step,
                        "replay_step": target_end_step,
                        "steps": smoke_records,
                        "original": orig_rec,
                        "replay": replay_rec,
                    }
                    atomic_write_json(args.out_dir / "parity_smoke_report.json", rep)
                    print(
                        f"[{args.arm}] STAGE-2 PARITY SMOKE {rep['status']} | loss_diff={loss_diff} "
                        f"live_exact={live_exact} ema_exact={ema_exact} rnet2_z={diags['rnet2_z_params']} "
                        f"frozen_intact={frozen_intact}",
                        flush=True,
                    )
                assert loss_diff == 0.0 and live_exact and ema_exact and frozen_intact
        finally:
            prefetcher.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
