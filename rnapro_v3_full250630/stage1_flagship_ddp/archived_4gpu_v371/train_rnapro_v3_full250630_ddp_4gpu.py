#!/usr/bin/env python3
"""Stage 1 Flagship V3 J2 Dual-H800 (2x80GB) Deterministic DDP Trainer (Full <=2025-06-30).

Stage 1 plan B, 3500-step continuation contract for freeze02_3500.
  - Frozen RAW Protenix V1-0630 host (`e850a6b1...`), `confidence_head` strictly frozen.
  - Full <=2025-06-30 zero-deletion corpus (`freeze02_3500/schedule.json` + `freeze02_3500/steps.jsonl`):
      * 28,000 main RNA/RNP/MIXED slots (4/rank/step) + 2,624 auxiliary `ONEHOP_RBP` slots (0 or 1/rank/step)
      * Exact per-step loss multipliers from `steps.jsonl` (`4*main + aux == 1.0`)
      * Emits full per-slot executed optimizer update receipts (`slot_receipts.jsonl`) matching `verify363.py`!
  - Protein template ban list: ONLY post-2025-06-30 future blind sets (`1,399` PDBs) + Q-60d + global cutoff.
  - RNA MSA ON (`rna_msa_sequence357.json`, `drop=0.50`, independent RNG).
  - Physically zero-MSA RFMcoFold-v4 4-fold OOF prior (`<=1,024` full + `1,025..1,500` right-aligned masked window + `>1,500` OFF, `drop=0.25`, `corrupt=0.20`).
  - Node C accepted S-only RibonanzaNet2 (`w0..46`) L308 residual branch (`lr=5e-5`, `drop=0.25`, zero `z` anywhere,
    per-cycle RMS ratio logging + guardrail raise, `synchronize_activity` + conditional EMA update).
  - Pre-built Post-MSA 111-column bridge is dormant throughout all 3500 steps.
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
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import norm as sp_norm
import torch
import torch.distributed as dist
import protenix.model.utils as _ptx_utils

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
STAGE1_4GPU_DIR = Path(__file__).resolve().parent
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (
    str(STAGE1_4GPU_DIR), str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR), str(T001_CODE),
    str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"),
    str(WORK_V2), str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from ddp_resume_state import file_sha256, load_full_ddp_checkpoint, save_full_ddp_checkpoint  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import b371_layout  # noqa: E402
import prefetch_worker_v3_4gpu as pworker  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
from train_flagship_ddp import broadcast_model_and_verify, verify_cross_rank_parity  # noqa: E402
from train_t001 import _chunked_interface_atom_mask, _move_to_dev  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402

EXPECTED_HOST_SHA = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
GLOBAL_CUTOFF_DATE = "2025-06-30"


def _safe_state_digest_64(mapping: Dict[str, torch.Tensor]) -> str:
    """Full 64-hex SHA-256 over named tensors, byte-compatible with train_flagship_ddp._safe_state_digest[:16]."""
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous().reshape(-1)
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(mapping[k].shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _verify_cross_rank_parity_64(
    model: UnifiedFlagshipV3J2Model, ema: Dict[str, torch.Tensor], rank: int, world_size: int
) -> Tuple[str, str]:
    p_sha = _safe_state_digest_64(model.trainable_state_dict())
    e_sha = _safe_state_digest_64(ema)
    if world_size > 1:
        p_all = [None for _ in range(world_size)]
        e_all = [None for _ in range(world_size)]
        dist.all_gather_object(p_all, p_sha)
        dist.all_gather_object(e_all, e_sha)
        if len(set(p_all)) != 1:
            raise RuntimeError(f"LIVE 64-hex SHA diverged across ranks: {p_all}")
        if len(set(e_all)) != 1:
            raise RuntimeError(f"EMA 64-hex SHA diverged across ranks: {e_all}")
    return p_sha, e_sha


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return file_sha256(path)


def audit_template_records(audit_list: Sequence[Mapping[str, Any]], query_pdb: str, ban_set: Set[str]) -> Dict[str, Any]:
    q = query_pdb.lower()
    chains = 0
    n_sel_tot = 0
    violations: List[str] = []
    max_rd = ""
    for rec in audit_list:
        chains += 1
        stpls = rec.get("selected_templates", [])
        n_sel = int(rec.get("n_selected", -1))
        if len(stpls) != n_sel:
            violations.append(f"len_mismatch:{q}:{len(stpls)}!={n_sel}")
        cutoff = str(rec.get("cutoff", ""))
        for t in stpls:
            n_sel_tot += 1
            tp = str(t.get("pdb", "")).lower()
            trd = str(t.get("release_date", ""))
            if not tp or tp in ban_set or tp == q:
                violations.append(f"banned_or_self:{q}:{tp}")
            if (not trd) or trd > cutoff or trd > GLOBAL_CUTOFF_DATE:
                violations.append(f"date_violation:{q}:{tp}:{trd}>{cutoff}")
            if trd > max_rd:
                max_rd = trd
    return {
        "chains_audited": chains,
        "selected_templates_verified": n_sel_tot,
        "violations": violations,
        "max_selected_release_date": max_rd,
    }


def sync_grads_and_indclip_multi(
    named_groups: List[Tuple[str, List[torch.nn.Parameter], float]],
    *,
    world_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    all_params: List[torch.nn.Parameter] = []
    group_slices: List[Tuple[str, int, int, float]] = []
    for gname, plist, max_norm in named_groups:
        s0 = len(all_params)
        all_params.extend(plist)
        group_slices.append((gname, s0, len(all_params), float(max_norm)))
    n_all = len(all_params)

    nonfinite = 0
    part_local = torch.zeros(n_all, dtype=torch.int32, device=device)
    for i, p in enumerate(all_params):
        if p.grad is not None:
            part_local[i] = 1
            if not bool(torch.isfinite(p.grad).all().item()):
                nonfinite = 1

    if world_size > 1:
        nf_t = torch.tensor([nonfinite], dtype=torch.int32, device=device)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        nonfinite = int(nf_t.item())
    if nonfinite > 0:
        raise FloatingPointError("Coordinated abort: non-finite gradient detected on at least one rank!")

    part_global = part_local.clone()
    if world_size > 1:
        dist.all_reduce(part_global, op=dist.ReduceOp.SUM)
        active_indices = torch.nonzero(part_global > 0, as_tuple=False).flatten().tolist()
        BUCKET_ELEMS = 32 * 1024 * 1024
        cur_bucket: List[int] = []
        cur_elems = 0

        def _flush(idxs: List[int]) -> None:
            if not idxs:
                return
            total = sum(all_params[i].numel() for i in idxs)
            flat = torch.empty(total, dtype=torch.float32, device=device)
            off = 0
            for i in idxs:
                p = all_params[i]
                n = p.numel()
                if p.grad is not None:
                    flat[off : off + n].copy_(p.grad.detach().float().reshape(-1))
                else:
                    flat[off : off + n].zero_()
                off += n
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(float(world_size))
            off = 0
            for i in idxs:
                p = all_params[i]
                n = p.numel()
                g_sync = flat[off : off + n].view_as(p).to(dtype=p.dtype)
                if p.grad is None:
                    p.grad = g_sync.clone()
                else:
                    p.grad.copy_(g_sync)
                off += n

        for i in active_indices:
            n = all_params[i].numel()
            if cur_bucket and cur_elems + n > BUCKET_ELEMS:
                _flush(cur_bucket)
                cur_bucket = []
                cur_elems = 0
            cur_bucket.append(i)
            cur_elems += n
        _flush(cur_bucket)

        for i in range(n_all):
            if int(part_global[i].item()) == 0:
                all_params[i].grad = None

    stats: Dict[str, Any] = {}
    for gname, s0, s1, max_norm in group_slices:
        g_ps = all_params[s0:s1]
        active = [p for p in g_ps if p.grad is not None]
        gn_pre = (
            float(torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True).item())
            if active
            else 0.0
        )
        stats[f"gn_{gname}_pre"] = round(gn_pre, 5)
        stats[f"{gname}_clipped"] = bool(gn_pre > max_norm)
        stats[f"n_{gname}_part"] = int((part_global[s0:s1] > 0).sum().item())
        stats[f"n_{gname}_total"] = s1 - s0
    return stats


class StratifiedPermutedNoiseSampler:
    def __init__(self, base_sampler: Any, seed: int) -> None:
        self.p_mean = float(getattr(base_sampler, "p_mean", -1.2))
        self.p_std = float(getattr(base_sampler, "p_std", 1.5))
        self.sigma_data = float(getattr(base_sampler, "sigma_data", 16.0))
        self.rng = np.random.default_rng(int(seed))

    def __call__(self, size: Any, device: torch.device = torch.device("cpu")) -> torch.Tensor:
        shape = (size,) if isinstance(size, int) else tuple(size)
        n = int(np.prod(shape))
        u = (np.arange(n, dtype=np.float64) + self.rng.uniform(1e-6, 1.0 - 1e-6, size=n)) / float(n)
        self.rng.shuffle(u)
        sig = self.sigma_data * np.exp(self.p_mean + self.p_std * sp_norm.ppf(u))
        return torch.from_numpy(sig.astype(np.float32)).reshape(shape).to(device)


def _pack_sdev(
    samp: Dict[str, Any],
    rnet2_cond_cpu: Optional[Dict[str, Any]],
    slot: Dict[str, Any],
    host: Any,
    device: torch.device,
) -> Dict[str, Any]:
    ifd_dev = _move_to_dev(samp["input_feature_dict"], device)
    ifd_dev = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev))
    cond_dev = {
        "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_pair"] is not None else None,
        "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device, non_blocking=True) if samp["cond_2d"]["rfm_valid"] is not None else None,
        "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
        "prior_source": str(samp["cond_2d"]["prior_source"]),
        "rfm_used": bool(samp["cond_2d"].get("rfm_used", False)),
        "corrupted": bool(samp["cond_2d"].get("corrupted", False)),
        "swap_frac": float(samp["cond_2d"].get("swap_frac", 0.0)),
    }
    rnet2_dev: Optional[Dict[str, Any]] = None
    if rnet2_cond_cpu is not None and bool(rnet2_cond_cpu.get("has_rnet2", False)):
        # Physically S-only pack: NEVER moves or touches any z tensor!
        rnet2_dev = {
            "has_rnet2": True,
            "s_rnet": rnet2_cond_cpu["s_rnet"].to(device, non_blocking=True),
            "s_mask": rnet2_cond_cpu["s_mask"].to(device, non_blocking=True),
        }
    return {
        "slot_idx": int(slot["slot_idx"]),
        "slot_sha256": str(slot["slot_sha256"]),
        "stream": str(slot["stream"]),
        "pdb_id": str(samp["pdb_id"]),
        "domain": str(slot["domain"]),
        "ifd": ifd_dev,
        "gt_coords": samp["gt_coords"].to(device, non_blocking=True),
        "gt_atom_mask": samp["gt_atom_mask"].to(device, non_blocking=True),
        "train_o3p_pairs": samp["train_o3p_pairs"].to(device, non_blocking=True),
        "token_orig_res_id": samp["token_orig_res_id"].to(device, non_blocking=True),
        "atom_ref_uid": samp["atom_ref_uid"].to(device, non_blocking=True),
        "cond": cond_dev,
        "rnet2_cond": rnet2_dev,
        "req_rna_msa": bool(samp["req_rna_msa"]),
        "rna_nonq_depth": int(samp["rna_nonq_depth"]),
        "depth_feat": float(samp["depth_feat"]),
        "is_cropped": bool(samp["is_cropped"]),
        "crop_method": str(samp["crop_method"]),
        "orig_has_protein": bool(samp["orig_has_protein"]),
        "input_sha256": str(samp["input_sha256"]),
    }


def _step_micro(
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
) -> Dict[str, Any]:
    host = model.host
    ifd = sdev["ifd"]
    gt_c = sdev["gt_coords"]
    gt_m = sdev["gt_atom_mask"]
    valid_a = gt_m > 0.5
    supervised_count = int(valid_a.sum().item())
    assert supervised_count > 0, f"Zero supervised atoms on {sdev['pdb_id']}!"
    L = len(ifd["token_index"])
    is_onehop = (sdev["domain"] == "ONEHOP_RBP")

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
        torch.manual_seed(trunk_seed)
        torch.cuda.manual_seed(trunk_seed)
        np.random.seed(trunk_seed)
        random.seed(trunk_seed)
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
            use_bf16_trunk=True,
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
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_atoms": int(gt_c.shape[0]),
        "supervised_count": int(supervised_count),
        "loss_multiplier": round(float(loss_multiplier), 8),
        "msa_rows": int(ifd["msa"].shape[0]),
        "req_rna_msa": bool(sdev["req_rna_msa"]),
        "rna_nonq_depth": int(sdev["rna_nonq_depth"]),
        "depth_feat": float(sdev["depth_feat"]),
        "n_cycle": int(n_cycle),
        "is_cropped": bool(sdev["is_cropped"]),
        "crop_method": str(sdev["crop_method"]),
        "input_sha256": str(sdev["input_sha256"]),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "rnet2_used": has_rnet2,
        "rnet2_audit": rnet2_audit[-1] if rnet2_audit else None,
        "rnet2_by_cycle": rnet2_audit,
        "tbm_used": bool(tbm_applied),
        "loss": round(float(loss.detach().item()), 6),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
        "g": round(float(ctx["g"].detach().item()), 4),
    }


class SlotPrefetcher:
    def __init__(self, slots: List[Dict[str, Any]], worker_cfg: Dict[str, Any], workers: int):
        self.slots = slots
        self.workers = int(workers)
        self.idx = 0
        self.pending: Dict[int, Any] = {}
        self.window = max(2, 2 * self.workers)
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=pworker.start_worker,
            initargs=(worker_cfg,),
        )
        for j in range(min(self.window, len(self.slots))):
            self.pending[j] = self.pool.submit(pworker.fetch_slot, self.slots[j])

    def pop_next(self, expected_slot_idx: int):
        j = self.idx
        sl = self.slots[j]
        assert int(sl["slot_idx"]) == int(expected_slot_idx), f"Prefetch drift: {sl['slot_idx']} != {expected_slot_idx}"
        t0 = time.perf_counter()
        raw, tpl_audit, rnet2_bytes, audit_meta, cpu_s, _ = self.pending.pop(j).result(timeout=900)
        wait_s = time.perf_counter() - t0
        nxt = j + self.window
        if nxt < len(self.slots):
            self.pending[nxt] = self.pool.submit(pworker.fetch_slot, self.slots[nxt])
        self.idx += 1
        samp = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        rnet2_cpu = torch.load(io.BytesIO(rnet2_bytes), map_location="cpu", weights_only=False) if rnet2_bytes is not None else None
        return samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 Flagship V3 J2 Full <=2025-06-30 DDP Trainer")
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--freeze_dir", type=Path, required=True, help="Codex #2 freeze02_3500 directory (schedule.json, steps.jsonl, folds.jsonl)")
    ap.add_argument("--rfm_v4_bindings", type=Path, required=True)
    ap.add_argument("--rna_msa_index_json", type=Path, default=PHASE0 / "stage0_shards/rna_msa_sequence357.json")
    ap.add_argument("--rnet2_old_dir", type=Path, default=HUB / "nodeA/rnet2_cache_w0_46")
    ap.add_argument("--rnet2_delta_dir", type=Path, default=PHASE0 / "rnet2_v4_union744")
    ap.add_argument("--use_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_rnet2", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_rna_msa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--prebuild_tbm_bridge", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0], help="Stage 1 plan B keeps the prebuilt bridge dormant.")
    ap.add_argument("--tbm_accepted_dir", type=Path, default=None)
    ap.add_argument("--tbm_build_id", type=str, default="")
    ap.add_argument("--tbm_catalog_sha256", type=str, default="")
    ap.add_argument("--w_clash", type=float, default=5.0)
    ap.add_argument("--w_bond", type=float, default=0.10)
    ap.add_argument("--w_rg", type=float, default=0.10)
    ap.add_argument("--crop_size", type=int, default=512)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=1, choices=[0, 1])
    ap.add_argument("--diff_bs", type=int, default=8)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_host", type=float, default=2.0e-5)
    ap.add_argument("--lr_new", type=float, default=1.0e-4)
    ap.add_argument("--lr_rnet2", type=float, default=5.0e-5)
    ap.add_argument("--lr_tbm", type=float, default=1.0e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--total_steps", type=int, default=3500)
    ap.add_argument("--max_steps_this_run", type=int, default=0)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--rnet2_drop_prob", type=float, default=0.25)
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=0.25)
    ap.add_argument("--tbm_drop_prob", type=float, default=0.50)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    ap.add_argument("--parity_smoke", type=int, default=0)
    ap.add_argument("--allow_preview", type=int, default=0, choices=[0, 1], help="Allow PREVIEW freeze_dir ONLY for smoke tests")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume_expected_sums_sha", type=str, default=None)
    ap.add_argument("--run_id", type=str, default="")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 4:
        raise RuntimeError(f"Expected 4x H800 DDP (world_size=4), got {world_size}")
    if not (0 <= local_rank < torch.cuda.device_count()):
        raise RuntimeError(f"Invalid local_rank={local_rank} for device_count={torch.cuda.device_count()}")

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        enforce_fp32_no_tf32()
        torch.use_deterministic_algorithms(bool(args.deterministic))
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        sched_p = args.freeze_dir / "schedule.json"
        steps_p = args.freeze_dir / "steps.jsonl"
        folds_p = args.freeze_dir / "folds.jsonl"
        source_p = args.freeze_dir / "source.json"
        if not __debug__:
            raise RuntimeError("Training requires enabled assertions")
        if args.allow_preview and args.parity_smoke <= 0:
            raise RuntimeError("--allow_preview requires a smoke run")
        if source_p.is_file():
            src_meta = json.loads(source_p.read_text(encoding="utf-8"))
            if (not args.allow_preview) and src_meta.get("stage") != "FROZEN_INPUT":
                raise RuntimeError(f"Refusing non-FROZEN_INPUT stage={src_meta.get('stage')!r} in {args.freeze_dir}! Pass --allow_preview 1 ONLY for rehearsal.")
        else:
            raise RuntimeError(f"Missing source.json in {args.freeze_dir}!")
        tape_sha = file_sha256(sched_p)
        sched_obj = json.loads(sched_p.read_text(encoding="utf-8"))
        if src_meta != sched_obj["stats"]["source"]:
            raise RuntimeError("Source and schedule disagree")
        if src_meta.get("stage") == "FROZEN_INPUT":
            import prefixcheck351_4gpu as check
            if args.total_steps != 3500 or args.enable_tbm or not args.prebuild_tbm_bridge:
                raise RuntimeError("Stage 1 plan B requires 3500 steps and the prebuilt, dormant bridge")
            if args.parity_smoke <= 0 and args.save_every != 250:
                raise RuntimeError("Stage 1 plan B saves a full checkpoint every 250 steps")
            approved_tape = b371_layout.APPROVED_TAPE_SHA
            approved_freeze = b371_layout.APPROVED_FREEZE_SHA
            _, checked_source, _ = check.schedule(args.freeze_dir, approved_tape)
            check.approved(args.freeze_dir, checked_source, approved_freeze)
            if tape_sha != approved_tape:
                raise RuntimeError("Loaded tape changed during validation")
        elif src_meta.get("stage") != "PREVIEW":
            raise RuntimeError("Unrecognized schedule source")
        step_meta_by_step = {int(r["step"]): r for r in (json.loads(l) for l in steps_p.open() if l.strip())}
        assert len(step_meta_by_step) == int(args.total_steps)

        # Group ALL main + onehop slots by step & B371 exec_rank (zero mutation of frozen two-owner tape!)
        by_step_rank: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for sl in sched_obj["slots"] + sched_obj["onehop_slots"]:
            ex_r, _ = b371_layout.exec_rank_and_mi(sl, world_size)
            by_step_rank[(int(sl["step"]), int(ex_r))].append(sl)
        for k in by_step_rank:
            by_step_rank[k].sort(key=lambda x: int(x["local_mi"]))

        ban_list, ban_sha = pworker.load_ban_future_250630()
        ban_set = set(ban_list)

        manifest_contract = {
            "tape_sha256": tape_sha,
            "steps_sha256": file_sha256(steps_p),
            "folds_sha256": file_sha256(folds_p),
            "ban_future_sha256": ban_sha,
            "rna_msa_index_sha256": file_sha256(args.rna_msa_index_json) if args.enable_rna_msa else "NONE",
            "rfm_v4_bindings_sha256": file_sha256(args.rfm_v4_bindings) if args.use_rfm else "NONE",
            "rnet2_old_sha256": file_sha256(args.rnet2_old_dir / "rnet2_cache_manifest.json") if args.use_rnet2 else "NONE",
            "rnet2_delta_sha256": file_sha256(args.rnet2_delta_dir / "manifest.json") if args.use_rnet2 else "NONE",
            "tbm_build_id": str(args.tbm_build_id) if args.enable_tbm else "DORMANT",
            "teachers_ledger_sha256": file_sha256(PHASE0 / "rfm_v4_teachers_ledger.json"),
            "master_plan_sha256": b371_layout.APPROVED_MASTER_PLAN_SHA,
        }
        if (src_meta.get("stage") == "FROZEN_INPUT" and args.enable_rna_msa
                and manifest_contract["rna_msa_index_sha256"] != "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"):
            raise RuntimeError("Stage 1 requires the pinned literal-sequence RNA MSA index, verify --rna_msa_index_json")
        run_id = str(args.run_id).strip() or f"stage1_4gpu_{args.arm}"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
            raise ValueError(f"Invalid canonical run_id: {run_id!r}")
        config_contract = {
            "arm": str(args.arm),
            "run_id": run_id,
            "world_size": int(world_size),
            "mapping_version": b371_layout.MAPPING_VERSION_B371,
            "rng_wrapper_version": b371_layout.RNG_WRAPPER_VERSION_4GPU,
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "prebuild_tbm_bridge": bool(args.prebuild_tbm_bridge),
            "enable_tbm": bool(args.enable_tbm),
            "w_clash": float(args.w_clash),
            "w_bond": float(args.w_bond),
            "w_rg": float(args.w_rg),
            "crop_size": int(args.crop_size),
            "full_max_tokens": int(args.full_max_tokens),
            "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
            "diff_bs": int(args.diff_bs),
            "diff_chunk": int(args.diff_chunk),
            "lr_host": float(args.lr_host),
            "lr_new": float(args.lr_new),
            "lr_rnet2": float(args.lr_rnet2),
            "lr_tbm": float(args.lr_tbm),
            "weight_decay": float(args.weight_decay),
            "warmup_steps": int(args.warmup_steps),
            "total_steps": int(args.total_steps),
            "ema_decay": float(args.ema_decay),
            "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
            "rfm_drop_prob": float(args.rfm_drop_prob),
            "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
            "rnet2_drop_prob": float(args.rnet2_drop_prob),
            "rnet2_max_rms_ratio": float(args.rnet2_max_rms_ratio),
            "tbm_drop_prob": float(args.tbm_drop_prob),
        }

        host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
        assert host_sha == EXPECTED_HOST_SHA, f"Host SHA mismatch: {host_sha}"
        # Protenix.__init__ resets allow_tf32 from configs_inference.enable_tf32=True; re-lock FP32 immediately.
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
        init_sha = broadcast_model_and_verify(model, rank, world_size, device)
        assert model.verify_frozen_intact(), "Frozen Protenix host check failed at startup!"
        model.set_train_mode()
        diags = model.checkpoint_diagnostics()

        param_groups = model.trainable_param_groups(
            lr_host=args.lr_host, lr_new=args.lr_new, lr_rnet2=args.lr_rnet2,
            lr_tbm=args.lr_tbm, weight_decay=args.weight_decay,
        )
        named_clip_groups = [(g["name"], g["params"], 1.0) for g in param_groups]
        optimizer = torch.optim.AdamW(param_groups)

        def lr_lambda(step_idx: int) -> float:
            if step_idx < args.warmup_steps:
                return float(step_idx + 1) / float(max(1, args.warmup_steps))
            prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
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
            if rank == 0:
                print(f"[{args.arm}] RESUMED verified DDP ckpt {args.resume} at step={start_step}", flush=True)

        target_end_step = args.parity_smoke if args.parity_smoke > 0 else (args.max_steps_this_run if args.max_steps_this_run > 0 else args.total_steps)
        target_end_step = min(int(target_end_step), int(args.total_steps))
        assert target_end_step > start_step
        if args.resume is not None and rc["cursor"].get("next_step") != start_step + 1:
            raise RuntimeError("Resume cursor mismatch")
        if args.parity_smoke > 0 and target_end_step < start_step + 2:
            raise ValueError("Parity smoke needs at least two steps")
        receipt_check = [None]
        if rank == 0:
            try:
                import receipt353_4gpu as receipt353
                receipt_state = receipt353.prepare(
                    args.out_dir / "slot_receipts.jsonl", resume=args.resume is not None,
                    step=start_step, slots=sched_obj["slots"] + sched_obj["onehop_slots"],
                    steps_by_step=step_meta_by_step,
                    tape=tape_sha, smoke=args.parity_smoke > 0,
                )
            except Exception as exc:
                receipt_check[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(receipt_check, src=0)
        if receipt_check[0] is not None:
            raise RuntimeError(receipt_check[0])

        if rank == 0:
            atomic_write_json(
                args.out_dir / "run_config.json",
                {
                    "started_utc": utc_now(),
                    "receipt_preflight": receipt_state,
                    "host_sha256": host_sha,
                    "init_trainable_sha16": init_sha,
                    "diagnostics": diags,
                    "manifest_contract": manifest_contract,
                    "config_contract": config_contract,
                    "start_step": start_step,
                    "target_end_step": target_end_step,
                },
            )
            print(
                f"[{args.arm}] READY | host={host_sha[:12]} init={init_sha} rfm={args.use_rfm} "
                f"rnet2_s={args.use_rnet2} msa={args.enable_rna_msa} tbm={args.enable_tbm} "
                f"steps={start_step+1}..{target_end_step}/{args.total_steps}",
                flush=True,
            )

        my_slots: List[Dict[str, Any]] = []
        for s_num in range(start_step + 1, target_end_step + 1):
            my_slots.extend(by_step_rank[(s_num, rank)])
        if args.parity_smoke > 0:
            # Replay the FINAL smoke step (e.g. Step 3 with 1-Hop aux micro-batch when --parity_smoke 3!)
            assert target_end_step >= start_step + 2, "--parity_smoke requires at least 2 steps (recommend 3 to cover Step 3 1-Hop!)"
            my_slots.extend(by_step_rank[(target_end_step, rank)])

        worker_cfg = {
            "scratch_dir": str(args.out_dir / f"worker_scratch_r{rank}"),
            "seed": int(args.seed),
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "enable_tbm": bool(args.enable_tbm),
            "rfm_v4_bindings": str(args.rfm_v4_bindings),
            "folds_jsonl": str(folds_p),
            "rna_msa_index_json": str(args.rna_msa_index_json),
            "rnet2_old_dir": str(args.rnet2_old_dir),
            "rnet2_delta_dir": str(args.rnet2_delta_dir),
            "tbm_accepted_dir": str(args.tbm_accepted_dir) if args.tbm_accepted_dir else "",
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

        prefetcher = SlotPrefetcher(my_slots, worker_cfg, workers=args.workers)
        log_path = args.out_dir / "train_log.jsonl"
        receipt_path = args.out_dir / "slot_receipts.jsonl"
        tpl_max_rd = ""
        smoke_records: List[Dict[str, Any]] = []
        smoke_save_step = target_end_step - 1 if args.parity_smoke > 0 else 0
        smoke_ckpt_dir = args.out_dir / f"smoke_ckpt_step_{smoke_save_step:04d}"
        smoke_ckpt_receipt: Optional[Dict[str, Any]] = None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()

        def _execute_step(step_num: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
            nonlocal tpl_max_rd
            t_s0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            smeta = step_meta_by_step[step_num]
            rank_slots = by_step_rank[(step_num, rank)]
            exp_cnt = b371_layout.expected_rank_slot_count(smeta, rank)
            if len(rank_slots) != exp_cnt:
                raise RuntimeError(f"Step {step_num} rank {rank}: got {len(rank_slots)} slots, expected {exp_cnt}")

            local_ml: List[Dict[str, Any]] = []
            local_wait = 0.0
            local_cpu = 0.0
            local_tpl_chains = 0
            local_tpl_sel = 0
            local_err = ""
            tbm_active_this_step = False

            try:
                for sl in rank_slots:
                    samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s = prefetcher.pop_next(int(sl["slot_idx"]))
                    local_wait += wait_s
                    local_cpu += cpu_s
                    assert int(audit_meta["forbidden_rfm_reads"]) == 0, "Forbidden RFM read detected!"
                    assert int(audit_meta["verification_failures"]) == 0, "RFM verification failure!"
                    taud = audit_template_records(tpl_audit, str(sl["pdb_id"]), ban_set)
                    assert not taud["violations"], f"Template ban/date violation: {taud['violations']}"
                    local_tpl_chains += taud["chains_audited"]
                    local_tpl_sel += taud["selected_templates_verified"]
                    if taud["max_selected_release_date"] > tpl_max_rd:
                        tpl_max_rd = taud["max_selected_release_date"]

                    ex_r, ex_mi = b371_layout.exec_rank_and_mi(sl, world_size)
                    if ex_r != rank:
                        raise RuntimeError(f"Slot {sl['slot_idx']} assigned to rank {rank}, expected {ex_r}")
                    mult = b371_layout.exact_multiplier(sl, smeta, world_size)
                    sdev = _pack_sdev(samp, rnet2_cpu, sl, model.host, device)
                    ml = _step_micro(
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
                        enable_tbm=tbm_active_this_step,
                    )
                    ml["rank"] = int(rank)
                    ml["exec_rank"] = int(rank)
                    ml["tape_rank_owner"] = int(sl["rank_owner"])
                    ml["local_mi"] = int(sl["local_mi"])
                    ml["exec_local_mi"] = int(ex_mi)
                    ml["multiplier_hex"] = float(mult).hex()
                    ml["world_size"] = int(world_size)
                    ml["mapping_version"] = b371_layout.MAPPING_VERSION_B371
                    ml["full_input_sha256"] = str(audit_meta.get("full_input_sha256", ""))
                    ml["rnet2_stats"] = audit_meta.get("rnet2_stats", {})
                    ml["tbm_stats"] = audit_meta.get("tbm_stats", {})
                    local_ml.append(ml)
                    del sdev, samp, rnet2_cpu
            except Exception as exc:
                local_err = f"rank{rank}:{type(exc).__name__}:{exc}"
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            errs_all = [None for _ in range(world_size)]
            dist.all_gather_object(errs_all, local_err)
            if any(errs_all):
                raise RuntimeError(" | ".join(e for e in errs_all if e))

            # Activity gating for S-only RNet2 & TBM bridge (zero drift when globally inactive in this step!)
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

            live_sha256, ema_sha256 = _verify_cross_rank_parity_64(model, ema, rank, world_size)
            live_sha, ema_sha = live_sha256[:16], ema_sha256[:16]
            dt = time.perf_counter() - t_s0

            gathered_ml = [None for _ in range(world_size)]
            dist.all_gather_object(
                gathered_ml,
                {
                    "rank": rank,
                    "ml": local_ml,
                    "wait_s": round(local_wait, 3),
                    "cpu_s": round(local_cpu, 3),
                    "tpl_chains": local_tpl_chains,
                    "tpl_sel": local_tpl_sel,
                    "tpl_max_rd": tpl_max_rd,
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                    "peak_resv_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
                },
            )
            gathered_sorted = sorted(gathered_ml, key=lambda g: int(g["rank"]))
            if [int(g["rank"]) for g in gathered_sorted] != list(range(world_size)):
                raise RuntimeError("Incomplete rank gather!")
            all_ml = sorted([m for g in gathered_sorted for m in g["ml"]], key=lambda x: int(x["slot_idx"]))
            lrs = scheduler.get_last_lr()
            exec_n_slots_by_rank = [len(g["ml"]) for g in gathered_sorted]
            exec_aux_by_rank = [sum(1 for m in g["ml"] if m["stream"] == "onehop") for g in gathered_sorted]
            rec = {
                "step": int(step_num),
                "utc": utc_now(),
                "world_size": int(world_size),
                "mapping_version": b371_layout.MAPPING_VERSION_B371,
                "n_cycle": int(all_ml[0]["n_cycle"]),
                "n_slots_in_step": len(all_ml),
                "aux_per_rank": int(smeta["aux_per_rank"]),
                "exec_n_slots_by_rank": exec_n_slots_by_rank,
                "exec_aux_by_rank": exec_aux_by_rank,
                "loss": round(math.fsum(
                    float(m["loss"]) * float.fromhex(m["multiplier_hex"]) for m in all_ml
                ) / float(world_size), 5),
                "loss_micro_mean": round(float(np.mean([m["loss"] for m in all_ml])), 5),
                "mse": round(float(np.mean([m["mse"] for m in all_ml])), 5),
                "slddt": round(float(np.mean([m["slddt"] for m in all_ml])), 5),
                "dist": round(float(np.mean([m["dist"] for m in all_ml])), 5),
                "clash": round(float(np.mean([m["clash"] for m in all_ml])), 6),
                "bond": round(float(np.mean([m["bond"] for m in all_ml])), 6),
                "rg": round(float(np.mean([m["rg"] for m in all_ml])), 5),
                "g": round(float(np.mean([m["g"] for m in all_ml])), 4),
                "rna_msa_req_in_step": sum(int(m["req_rna_msa"]) for m in all_ml),
                "rna_msa_nonq_in_step": sum(int(m["rna_nonq_depth"] > 0) for m in all_ml),
                "rfm_on_in_step": sum(int(m["rfm_used"]) for m in all_ml),
                "rnet2_on_in_step": sum(int(m["rnet2_used"]) for m in all_ml),
                "tbm_on_in_step": sum(int(m["tbm_used"]) for m in all_ml),
                "gstats": gstats,
                "lrs": [float(x) for x in lrs],
                "live_sha16": live_sha,
                "ema_sha16": ema_sha,
                "live_sha256": live_sha256,
                "ema_sha256": ema_sha256,
                "sec": round(dt, 2),
                "wait_s_by_rank": [g["wait_s"] for g in gathered_sorted],
                "peak_alloc_gib_by_rank": [g["peak_alloc_gib"] for g in gathered_sorted],
                "peak_resv_gib_by_rank": [g["peak_resv_gib"] for g in gathered_sorted],
                "tpl_chains": sum(int(g["tpl_chains"]) for g in gathered_sorted),
                "tpl_sel": sum(int(g["tpl_sel"]) for g in gathered_sorted),
                "tpl_max_rd": max(str(g["tpl_max_rd"]) for g in gathered_sorted),
                "micros": all_ml,
            }
            # Exact verify363_4gpu / pairs371 B371 per-slot receipts!
            slot_receipts = [
                {
                    "tape_sha256": tape_sha,
                    "slot_idx": int(m["slot_idx"]),
                    "slot_sha256": str(m["slot_sha256"]),
                    "rank": int(m["exec_rank"]),
                    "exec_rank": int(m["exec_rank"]),
                    "tape_rank_owner": int(m["tape_rank_owner"]),
                    "local_mi": int(m["local_mi"]),
                    "exec_local_mi": int(m["exec_local_mi"]),
                    "stream": str(m["stream"]),
                    "loss_multiplier": float(m["loss_multiplier"]),
                    "multiplier_hex": str(m["multiplier_hex"]),
                    "world_size": int(world_size),
                    "mapping_version": b371_layout.MAPPING_VERSION_B371,
                    "pdb_id": str(m["pdb"]),
                    "step": int(step_num),
                    "optimizer_step": int(step_num),
                    "step_success": True,
                    "overflow": False,
                    "supervised_count": int(m["supervised_count"]),
                    "loss": float(m["loss"]),
                    "gradient_finite": True,
                }
                for m in all_ml
            ]
            return rec, slot_receipts

        try:
            for step in range(start_step + 1, target_end_step + 1):
                rec, slot_receipts = _execute_step(step)
                cum_stats["slots"] += len(slot_receipts)
                cum_stats["rfm_on"] += rec["rfm_on_in_step"]
                cum_stats["rnet2_on"] += rec["rnet2_on_in_step"]
                cum_stats["tbm_on"] += rec["tbm_on_in_step"]

                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps(rec) + "\n")
                    with receipt_path.open("a", encoding="utf-8") as rf:
                        for sr in slot_receipts:
                            rf.write(json.dumps(sr, sort_keys=True) + "\n")
                    if args.parity_smoke == 0:
                        atomic_write_json(
                            args.out_dir / "live_progress.json",
                            {
                                "run_id": run_id,
                                "arm": args.arm,
                                "world_size": int(world_size),
                                "mapping_version": b371_layout.MAPPING_VERSION_B371,
                                "step": int(step),
                                "target_end_step": int(target_end_step),
                                "total_steps": int(args.total_steps),
                                "utc": rec["utc"],
                                "loss": rec["loss"],
                                "sec": rec["sec"],
                                "wait_s_by_rank": rec["wait_s_by_rank"],
                                "peak_alloc_gib_by_rank": rec["peak_alloc_gib_by_rank"],
                                "peak_resv_gib_by_rank": rec["peak_resv_gib_by_rank"],
                                "live_sha16": rec["live_sha16"],
                                "ema_sha16": rec["ema_sha16"],
                                "cum_slots": int(cum_stats["slots"]),
                            },
                        )
                    if step == start_step + 1 or step % 10 == 0 or step == target_end_step or args.parity_smoke > 0:
                        gs = rec["gstats"]
                        print(
                            f"[{args.arm}] step {step:4d}/{args.total_steps} (slots={rec['n_slots_in_step']}) | "
                            f"loss={rec['loss']:.4f} mse={rec['mse']:.3f} sl={rec['slddt']:.3f} cl={rec['clash']:.5f} "
                            f"gn_h={gs['gn_host_pre']:.2f} gn_2d={gs.get('gn_new_2d_pre', 0):.2f} "
                            f"gn_rn={gs.get('gn_rnet2_pre', 0):.2f} rfm={rec['rfm_on_in_step']} rn={rec['rnet2_on_in_step']} "
                            f"tbm={rec['tbm_on_in_step']} | {rec['sec']:.1f}s alloc={rec['peak_alloc_gib_by_rank']}",
                            flush=True,
                        )

                if args.parity_smoke > 0:
                    smoke_records.append(rec)
                    if step == smoke_save_step:
                        assert model.verify_frozen_intact(), "Frozen host drifted before smoke checkpoint!"
                        cursor = {"next_step": step + 1, "cum_stats": dict(cum_stats)}
                        smoke_ckpt_receipt = save_full_ddp_checkpoint(
                            smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                            step=step, cursor=cursor, manifest=manifest_contract, config=config_contract,
                            device=device, write_ema_eval=True,
                        )
                else:
                    # Preserve Base@2500, each 250-step checkpoint, and the end of a segment.
                    if step == 2500 or (args.save_every > 0 and step % args.save_every == 0) or step == target_end_step:
                        assert model.verify_frozen_intact(), f"Frozen host drifted at step {step}!"
                        ck_dir = args.out_dir / f"ckpt_step_{step:04d}"
                        cursor = {"next_step": step + 1, "cum_stats": dict(cum_stats)}
                        rc = save_full_ddp_checkpoint(
                            ck_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                            step=step, cursor=cursor, manifest=manifest_contract, config=config_contract,
                            device=device, write_ema_eval=True,
                        )
                        if rank == 0:
                            ck_rec = {
                                "step": int(step),
                                "utc": utc_now(),
                                "run_id": run_id,
                                "ckpt_dir": str(ck_dir.resolve()),
                                "ckpt_name": ck_dir.name,
                                "sha256sums_sha256": str(rc["sha256sums_sha256"]),
                                "world_size": int(world_size),
                            }
                            with (args.out_dir / "ckpt_manifest_4gpu.jsonl").open("a", encoding="utf-8") as cf:
                                cf.write(json.dumps(ck_rec, sort_keys=True) + "\n")
                            print(f"[{args.arm}] SAVED FULL DDP CKPT {ck_dir.name} | sums_sha={rc['sha256sums_sha256']}", flush=True)

            if args.parity_smoke > 0:
                assert len(smoke_records) >= 2 and smoke_ckpt_receipt is not None
                load_full_ddp_checkpoint(
                    smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                    manifest=manifest_contract, config=config_contract, device=device,
                    expected_sha256sums=smoke_ckpt_receipt["sha256sums_sha256"],
                )
                replay_rec, _ = _execute_step(target_end_step)
                orig_rec = smoke_records[-1]
                loss_diff = abs(float(replay_rec["loss"]) - float(orig_rec["loss"]))
                live_exact = replay_rec["live_sha16"] == orig_rec["live_sha16"]
                ema_exact = replay_rec["ema_sha16"] == orig_rec["ema_sha16"]
                live256_exact = replay_rec["live_sha256"] == orig_rec["live_sha256"]
                ema256_exact = replay_rec["ema_sha256"] == orig_rec["ema_sha256"]
                all_exact = (loss_diff == 0.0 and live_exact and ema_exact and live256_exact and ema256_exact)
                if rank == 0:
                    smoke_rep = {
                        "arm": args.arm,
                        "world_size": int(world_size),
                        "mapping_version": b371_layout.MAPPING_VERSION_B371,
                        "status": "PASS" if all_exact else "FAIL",
                        "replay_loss_abs_diff": loss_diff,
                        "replay_live_sha_exact": live_exact,
                        "replay_ema_sha_exact": ema_exact,
                        "replay_live_sha256_exact": live256_exact,
                        "replay_ema_sha256_exact": ema256_exact,
                        "saved_ckpt_sums_sha256": str(smoke_ckpt_receipt["sha256sums_sha256"]),
                        "step1": smoke_records[0],
                        "saved_step": smoke_save_step,
                        "replay_step": target_end_step,
                        "original": orig_rec,
                        "replay": replay_rec,
                    }
                    atomic_write_json(args.out_dir / "parity_smoke_report.json", smoke_rep)
                    print(
                        f"[{args.arm}] PARITY SMOKE {smoke_rep['status']} | loss_diff={loss_diff} "
                        f"live64={live256_exact} ema64={ema256_exact}",
                        flush=True,
                    )
                if not all_exact:
                    raise RuntimeError(f"Parity smoke failed: loss_diff={loss_diff}, live64={live256_exact}, ema64={ema256_exact}")
                return

            if rank == 0:
                atomic_write_json(
                    args.out_dir / "train_summary.json",
                    {
                        "arm": args.arm,
                        "status": "COMPLETED",
                        "finished_utc": utc_now(),
                        "start_step": start_step,
                        "end_step": target_end_step,
                        "total_steps": args.total_steps,
                        "cum_stats": dict(cum_stats),
                        "manifest_contract": manifest_contract,
                        "config_contract": config_contract,
                    },
                )
                print(f"[{args.arm}] FINISHED at step {target_end_step}/{args.total_steps}", flush=True)
        finally:
            prefetcher.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
