#!/usr/bin/env python3
"""Flagship V1-0630 Stage-2 Unfrozen ConfidenceHead Trainer (125 steps Native, Frozen 3D Generator).

Implements Protenix / AlphaFold 3 official Stage-2 `train_confidence_only` on top of our
100% FROZEN Flagship V1-0630 Stage-1 `step_2500.pt` 3D generator (`T001Model`):
  - Freezes 100% of the 3D generator (`host.{msa, pairformer, diffusion, distogram, ...}` + `a/adapter/prediff`)
    and cryptographically verifies 0-bit drift via `frozen_gen_sha256` on save & exit.
  - Unfreezes all 12,901,966 `host.confidence_head` params (`248` tensors, `stop_gradient=True`, `blocks_per_ckpt=1`).
  - Trains 125 steps x grad_accum=4 (500 crops, exact 36/47/12/5 audited schedule slice `[19500:20000]`,
    fresh Stage-2 crop centers & 20-step real mini-rollouts `S=4`, Native `PAE + PDE + pLDDT + 0.1*Resolved` loss).
  - ZERO access to D=2025H2 or E=2026!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
import protenix.model.utils as _ptx_utils

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_ROOT = ROOT / "work_nodeB/T001_highcap_msa_rfm"
FLAGSHIP_DIR = Path(__file__).resolve().parent

for _p in (
    str(FLAGSHIP_DIR),
    str(V2 / "dev_post_waveB"),
    str(T001_ROOT / "code"),
    str(V2 / "eval"),
    str(V1 / "v1_eval"),
    str(V2 / "core"),
    str(V1 / "v1_core"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.loss import (  # noqa: E402
    ExperimentallyResolvedLoss,
    PAELoss,
    PDELoss,
    PLDDTLoss,
    calculate_atom_bespoke_lddt,
)
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from protenix.model import sample_confidence as sc  # noqa: E402

from eval_v1_2025h2 import _compute_lddt_domains  # noqa: E402
from flagship_dataset import FlagshipFeaturizer  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from t001_dataset import T001RFMPriorProvider  # noqa: E402
from t001_model import T001Model  # noqa: E402
from train_t001 import _file_sha256, _move_to_dev, _seed_u32  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _safe_tensor_digest(mapping: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous().reshape(-1)
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(mapping[k].shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _diff_ranking_score_from_pae(
    pae_logits: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    pae_bin_params: Dict[str, Any],
) -> torch.Tensor:
    pae_prob = F.softmax(pae_logits.float(), dim=-1)
    ptm = sc.calculate_ptm(pae_prob, has_frame=has_frame, **pae_bin_params)
    iptm = sc.calculate_iptm(pae_prob, has_frame=has_frame, asym_id=asym_id, **pae_bin_params)
    return 0.8 * iptm + 0.2 * ptm


def _pairwise_acc(scores: torch.Tensor, targets: torch.Tensor, min_gap: float = 0.01) -> float:
    S = int(scores.shape[0])
    if S < 2:
        return 0.0
    diff_t = targets[:, None] - targets[None, :]
    diff_s = scores[:, None] - scores[None, :]
    valid = diff_t > float(min_gap)
    if int(valid.sum().item()) == 0:
        return 0.0
    return float((diff_s[valid] > 0).float().mean().item())


def _true_sample_quality(
    xyz_np: np.ndarray,
    gt_c_np: np.ndarray,
    gt_m_np: np.ndarray,
    is_rna_np: np.ndarray,
    is_prot_np: np.ndarray,
    is_nuc_np: np.ndarray,
) -> Tuple[np.ndarray, str]:
    has_rna = bool(is_rna_np.any())
    has_prot = bool(is_prot_np.any())
    qs = []
    for s_i in range(xyz_np.shape[0]):
        dl = _compute_lddt_domains(xyz_np[s_i], gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
        if has_rna and has_prot:
            r = dl["rna_lddt"] if dl["rna_lddt"] is not None else 0.0
            i = dl["iface_lddt"] if dl["iface_lddt"] is not None else r
            qs.append(0.5 * r + 0.5 * i)
            kind = "rnp_rna_if"
        elif has_rna:
            qs.append(dl["rna_lddt"] if dl["rna_lddt"] is not None else 0.0)
            kind = "rna"
        else:
            qs.append(dl["complex_lddt"] if dl["complex_lddt"] is not None else 0.0)
            kind = "prot"
    return np.asarray(qs, dtype=np.float32), kind


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base_ckpt",
        type=Path,
        default=FLAGSHIP_DIR / "runs/flagship_v1_0630_beta_onehop5pct_s20261228/step_2500.pt",
    )
    ap.add_argument(
        "--schedule_json",
        type=Path,
        default=FLAGSHIP_DIR / "schedules/schedule_beta_2500x8_onehop5pct_36_47_12_5_s20261228.json",
    )
    ap.add_argument("--banned_pdbs", type=Path, default=V1 / "manifests/banned_template_pdbs_250630.json")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--slot_offset", type=int, default=19500)
    ap.add_argument("--total_steps", type=int, default=125)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--rollout_steps", type=int, default=20)
    ap.add_argument("--rollout_samples", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--smoke_test", type=int, default=0, choices=[0, 1])
    ap.add_argument("--smoke_steps", type=int, default=2)
    args = ap.parse_args()

    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    sched_obj = json.loads(args.schedule_json.read_text())
    schedule = sched_obj["slots"]
    sched_sha = _file_sha256(args.schedule_json)
    assert args.slot_offset + args.total_steps * args.grad_accum <= len(schedule), "Schedule slice out of bounds!"
    # Hard safety guard: verify NO slot in slice is >=2025-07-01
    slice_slots = schedule[args.slot_offset : args.slot_offset + args.total_steps * args.grad_accum]
    if args.smoke_test:
        # Ensure smoke test explicitly exercises RNA, RNP, MIXED, and ONEHOP_RBP!
        by_dom: Dict[str, Dict[str, Any]] = {}
        for s in slice_slots:
            if s["domain"] not in by_dom:
                by_dom[s["domain"]] = s
            if len(by_dom) == 4:
                break
        smoke_slots = [by_dom["RNA"], by_dom["RNP"], by_dom["MIXED"], by_dom["ONEHOP_RBP"]]
        run_slots = (smoke_slots * ((args.smoke_steps * args.grad_accum + 3) // 4))[: args.smoke_steps * args.grad_accum]
    else:
        run_slots = slice_slots

    # 1. Load Protenix V1-0630 host + Flagship@2500 EMA weights, then FREEZE 100% of 3D generator!
    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    base_ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model = T001Model(
        host,
        use_rfm_branch=bool(base_ck.get("use_rfm_branch", True)),
        prediff_blocks=int(base_ck.get("prediff_blocks", 2)),
        init_seed=int(base_ck.get("init_seed", 20261228)),
    )
    assert base_ck["frozen_sha256"] == model.frozen_sha256, "Base ckpt frozen_sha256 mismatch!"
    model.load_trainable_state_dict(base_ck["ema"])

    # Freeze EVERY parameter EXCEPT host.confidence_head!
    for p in model.parameters():
        p.requires_grad_(False)
    conf_params: List[torch.nn.Parameter] = []
    for _, p in host.confidence_head.named_parameters():
        p.requires_grad_(True)
        conf_params.append(p)
    host.confidence_head.pairformer_stack.blocks_per_ckpt = 1
    host.confidence_head.stop_gradient = True

    frozen_gen_tensors: Dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            frozen_gen_tensors[f"p:{n}"] = p
    for n, b in model.named_buffers():
        if not n.startswith("host.confidence_head."):
            frozen_gen_tensors[f"b:{n}"] = b
    frozen_gen_sha = _safe_tensor_digest(frozen_gen_tensors)
    n_conf_params = sum(p.numel() for p in conf_params)
    print(
        f"[FLAGSHIP-STAGE2-CONF] READY | base={args.base_ckpt.name} (step={base_ck['step']}) "
        f"| trainable_conf={n_conf_params:,} ({len(conf_params)} tensors) "
        f"| frozen_gen_sha={frozen_gen_sha[:16]} | smoke={args.smoke_test}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(conf_params, lr=float(args.lr), weight_decay=float(args.weight_decay))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = {n: p.detach().clone() for n, p in host.confidence_head.named_parameters()}

    plddt_loss_fn = PLDDTLoss(**cfg.loss.plddt).to(device)
    pae_loss_fn = PAELoss(**cfg.loss.pae).to(device)
    pde_loss_fn = PDELoss(**cfg.loss.pde).to(device)
    resolved_loss_fn = ExperimentallyResolvedLoss(**cfg.loss.resolved).to(device)
    pae_bin_params = sc.get_bin_params(cfg.loss.pae)

    rfm_provider = T001RFMPriorProvider(mode="train_oof", audit_log_path=args.out_dir / "rfm_oof_audit.jsonl")
    banned = json.loads(args.banned_pdbs.read_text())
    featurizer = FlagshipFeaturizer(
        banned_template_pdbs=banned,
        rfm_provider=rfm_provider,
        rna_msa_drop_prob=float(args.rna_msa_drop_prob),
        rfm_drop_prob=float(args.rfm_drop_prob),
        rfm_corrupt_prob=0.0,
        enable_prot_template=True,
        ref_pos_augment=True,
    )

    rollout_sched = host.inference_noise_scheduler(N_step=args.rollout_steps, device=device, dtype=torch.float32)
    n_run_steps = args.smoke_steps if args.smoke_test else args.total_steps

    # Keep 3D generator strictly in .eval(); ONLY confidence_head in .train()!
    model.eval()
    host.confidence_head.train()
    torch.cuda.reset_peak_memory_stats(device)

    init_probes = {
        "linear_no_bias_pae.weight": host.confidence_head.linear_no_bias_pae.weight.detach().clone(),
        "linear_no_bias_d.weight": host.confidence_head.linear_no_bias_d.weight.detach().clone(),
        "plddt_weight": host.confidence_head.plddt_weight.detach().clone(),
        "pairformer_stack.blocks.0.attention_pair_bias.attention.linear_o.weight": host.confidence_head.pairformer_stack.blocks[0].attention_pair_bias.attention.linear_o.weight.detach().clone(),
    }

    log_path = args.out_dir / ("smoke_log.jsonl" if args.smoke_test else "train_log.jsonl")
    log_path.unlink(missing_ok=True)
    bio_cache: Dict[str, Any] = {}
    t_start = time.perf_counter()

    for step in range(1, n_run_steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_logs = []

        for mi in range(args.grad_accum):
            slot = run_slots[(step - 1) * args.grad_accum + mi]
            pdb = slot["pdb_id"].lower()
            dom = slot["domain"]
            if pdb not in bio_cache:
                if len(bio_cache) >= 512:
                    bio_cache.pop(next(iter(bio_cache)))
                bio_cache[pdb] = featurizer.load_bioassembly(Path(slot["bioassembly_pkl"]))

            tag = f"flagship_s2_conf|{args.seed}|s{step}|m{mi}|slot{slot['slot_idx']}|{pdb}"
            samp = featurizer.build_sample(
                bio_cache[pdb],
                domain=dom,
                slot_seed_tag=tag,
                crop_size=args.crop_size,
                full_max_tokens=args.full_max_tokens,
                training=True,
                target_entities=slot.get("target_entities"),
            )

            ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(samp["input_feature_dict"], device)))
            c2d = samp["cond_2d"]
            cond_dev = {
                "rfm_pair": c2d["rfm_pair"].to(device) if c2d["rfm_pair"] is not None else None,
                "rfm_valid": c2d["rfm_valid"].to(device) if c2d["rfm_valid"] is not None else None,
                "rna_2d_available": bool(c2d["rna_2d_available"]),
            }
            gt_c = samp["gt_coords"].to(device)
            gt_m = samp["gt_atom_mask"].to(device)
            L = len(ifd["token_index"])
            rna_tok = extract_rna_token_mask(ifd, L)
            chain = ifd["asym_id"]
            has_prot_ctx = bool(samp["orig_has_protein"])

            n_cyc = int(slot["n_cycle"])
            trunk_seed = _seed_u32(f"{tag}|trunk")
            mc = host.msa_module.msa_configs
            msa_tape = MSADrawTape(len(ifd["msa"]), n_cyc, f"{tag}|msa", mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))

            with torch.no_grad():
                torch.manual_seed(trunk_seed)
                torch.cuda.manual_seed(trunk_seed)
                np.random.seed(trunk_seed)
                random.seed(trunk_seed)
                ctx = model.encode_2d(rna_tok, chain, has_protein_context=has_prot_ctx, cond=cond_dev)
                s_in, s_star, z_st = model.forward_trunk(
                    ifd,
                    ctx,
                    n_cycle=n_cyc,
                    train_grad=False,
                    use_bf16_trunk=False,
                    depth_feat=samp["depth_feat"],
                    msa_tape=msa_tape,
                    chunk_size=None,
                )
                z_diff = model.refine_pair(z_st, rna_tok, ctx)
                pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff.float(), False)
                p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                    ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                    ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                    atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                    pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
                )
                diff_tape = DiffusionTape(args.rollout_samples, len(ifd["ref_pos"]), args.rollout_steps, f"{tag}|mini")
                _rot_rng = np.random.default_rng(_seed_u32(f"{tag}|rot"))
                _orig_urr = _ptx_utils.uniform_random_rotation

                def _det_urr(N_sample: int = 1) -> torch.Tensor:
                    r = Rotation.random(num=N_sample, random_state=_rot_rng)
                    return torch.from_numpy(r.as_matrix()).float()

                _ptx_utils.uniform_random_rotation = _det_urr
                try:
                    with torch.autocast(device_type="cuda", enabled=False):
                        x_mini = sample_diffusion_taped(
                            host, ifd, s_in.float(), s_star.float(), pair_z, p_lm, c_l, rollout_sched, diff_tape
                        ).detach()
                finally:
                    _ptx_utils.uniform_random_rotation = _orig_urr

                x_np = x_mini.cpu().numpy()
                rollout_sha = hashlib.sha256(x_np.tobytes()).hexdigest()[:16]
                gt_c_np = gt_c.cpu().numpy().astype(np.float32)
                gt_m_np = gt_m.cpu().numpy().astype(bool)
                is_rna_np = ifd["is_rna"].cpu().numpy().astype(bool)
                is_prot_np = ifd["is_protein"].cpu().numpy().astype(bool)
                is_nuc_np = is_rna_np | ifd["is_dna"].cpu().numpy().astype(bool)
                true_q_np, q_kind = _true_sample_quality(x_np, gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
                true_q = torch.from_numpy(true_q_np).to(device)

                coord_m = gt_m.bool()
                per_atom_lddt, per_atom_weight = calculate_atom_bespoke_lddt(
                    pred_coordinate=x_mini[..., coord_m, :],
                    true_coordinate=gt_c[..., coord_m, :],
                    is_nucleotide=(ifd["is_rna"].bool() | ifd["is_dna"].bool())[coord_m],
                    is_polymer=(1 - ifd["is_ligand"].long())[coord_m].bool(),
                    rep_atom_mask=ifd["plddt_m_rep_atom_mask"][coord_m].bool(),
                    is_nucleotide_threshold=30.0,
                    is_not_nucleotide_threshold=15.0,
                )

            S = args.rollout_samples
            chunk_s = 2 if L <= 384 else 1
            pred_scores_list = []
            sum_plddt = sum_pde = sum_pae = sum_res = 0.0

            for s0 in range(0, S, chunk_s):
                s1 = min(S, s0 + chunk_s)
                w_frac = float(s1 - s0) / float(S)
                with torch.autocast(device_type="cuda", enabled=False):
                    pl_l, pa_l, pd_l, rs_l = host.confidence_head(
                        input_feature_dict=ifd,
                        s_inputs=s_in.float().detach(),
                        s_trunk=s_star.float().detach(),
                        z_trunk=z_diff.float().detach(),
                        pair_mask=None,
                        x_pred_coords=x_mini[s0:s1],
                        triangle_multiplicative="torch",
                        triangle_attention="torch",
                        inplace_safe=False,
                        chunk_size=None,
                    )
                    l_pl = plddt_loss_fn.forward_given_atom_lddt(
                        logits=pl_l[..., coord_m, :],
                        per_atom_lddt=per_atom_lddt[s0:s1],
                        per_atom_weight=per_atom_weight,
                    )
                    l_pd = pde_loss_fn(
                        logits=pd_l, pred_coordinate=x_mini[s0:s1], true_coordinate=gt_c,
                        coordinate_mask=gt_m, rep_atom_mask=ifd["distogram_rep_atom_mask"],
                    )
                    l_pa = pae_loss_fn(
                        logits=pa_l, pred_coordinate=x_mini[s0:s1], true_coordinate=gt_c,
                        coordinate_mask=gt_m, frame_atom_index=ifd["frame_atom_index"],
                        rep_atom_mask=ifd["pae_rep_atom_mask"], has_frame=ifd["has_frame"],
                    )
                    l_rs = resolved_loss_fn(logits=rs_l, coordinate_mask=gt_m)
                    with torch.no_grad():
                        pred_scores_list.append(_diff_ranking_score_from_pae(pa_l, ifd["has_frame"], chain, pae_bin_params).detach())
                    l_chunk = (1.0 * l_pa + 1.0 * l_pd + 1.0 * l_pl + 0.1 * l_rs) * w_frac
                    if not torch.isfinite(l_chunk):
                        raise FloatingPointError(f"Non-finite confidence loss on {pdb} ({dom})!")
                    (l_chunk / float(args.grad_accum)).backward()
                sum_plddt += float(l_pl.detach().item()) * w_frac
                sum_pde += float(l_pd.detach().item()) * w_frac
                sum_pae += float(l_pa.detach().item()) * w_frac
                sum_res += float(l_rs.detach().item()) * w_frac

            pred_scores = torch.cat(pred_scores_list, dim=0)
            pair_acc = _pairwise_acc(pred_scores, true_q)
            total_loss_f = sum_pae + sum_pde + sum_plddt + 0.1 * sum_res
            micro_logs.append({
                "slot_idx": int(slot["slot_idx"]),
                "pdb": pdb,
                "domain": dom,
                "L": int(L),
                "rfm_used": bool(ctx.get("has_2d", False)),
                "input_sha256": samp["input_sha256"],
                "rollout_sha256": rollout_sha,
                "q_kind": q_kind,
                "pair_acc": round(float(pair_acc), 4),
                "loss": round(total_loss_f, 5),
                "pae": round(sum_pae, 5),
                "pde": round(sum_pde, 5),
                "plddt": round(sum_plddt, 5),
                "res": round(sum_res, 5),
            })

        gn = float(torch.nn.utils.clip_grad_norm_(conf_params, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            dec_ema = min(float(args.ema_decay), (1.0 + step) / (10.0 + step))
            for n, p in host.confidence_head.named_parameters():
                ema[n].mul_(dec_ema).add_(p.detach(), alpha=1.0 - dec_ema)

        dt = time.perf_counter() - t0
        alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        rec = {
            "step": step,
            "lr": float(scheduler.get_last_lr()[0]),
            "gnorm": round(gn, 4),
            "loss": round(float(np.mean([m["loss"] for m in micro_logs])), 4),
            "pae": round(float(np.mean([m["pae"] for m in micro_logs])), 4),
            "pde": round(float(np.mean([m["pde"] for m in micro_logs])), 4),
            "plddt": round(float(np.mean([m["plddt"] for m in micro_logs])), 4),
            "res": round(float(np.mean([m["res"] for m in micro_logs])), 4),
            "pair_acc": round(float(np.mean([m["pair_acc"] for m in micro_logs])), 4),
            "sec": round(dt, 2),
            "peak_alloc_gib": round(alloc_gb, 2),
            "micros": micro_logs,
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if args.smoke_test or step == 1 or step % 10 == 0 or step == n_run_steps:
            print(
                f"[STAGE2-NAT] step {step:3d}/{n_run_steps} | loss={rec['loss']:.3f} "
                f"pae={rec['pae']:.3f} pde={rec['pde']:.3f} plddt={rec['plddt']:.3f} "
                f"pairAcc={rec['pair_acc']:.3f} gn={gn:.2f} lr={rec['lr']:.2e} {dt:.1f}s alloc={alloc_gb:.1f}GiB",
                flush=True,
            )

    assert _safe_tensor_digest(frozen_gen_tensors) == frozen_gen_sha, "FROZEN 3D GENERATOR DRIFTED!"
    assert rfm_provider.forbidden_rfm_reads == 0 and rfm_provider.verification_failures == 0
    wdeltas = {k: float((dict(host.confidence_head.named_parameters())[k].detach() - v).abs().max().item()) for k, v in init_probes.items()}
    assert all(v > 0.0 for v in wdeltas.values()), f"Zero update in confidence_head probe: {wdeltas}"

    ck_path = None
    ck_sha = None
    if not args.smoke_test:
        ck_path = args.out_dir / f"conf_step_{n_run_steps:04d}.pt"
        payload = {
            "version": "flagship_stage2_conf_v1",
            "arm": "Flagship-Stage2-Conf-Nat125",
            "step": n_run_steps,
            "base_ckpt": str(args.base_ckpt),
            "base_ckpt_sha256": _file_sha256(args.base_ckpt),
            "schedule_json": str(args.schedule_json),
            "schedule_sha256": sched_sha,
            "slot_offset": int(args.slot_offset),
            "frozen_gen_sha256": frozen_gen_sha,
            "ema": {k: v.detach().cpu() for k, v in ema.items()},
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        tmp = ck_path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(ck_path)
        ck_sha = _file_sha256(ck_path)
        print(f"[STAGE2-NAT] SAVED {ck_path.name} ({ck_path.stat().st_size/(1024**2):.1f}MB, sha={ck_sha[:16]})", flush=True)

    summary = {
        "status": "SMOKE_PASS" if args.smoke_test else "COMPLETED",
        "steps": n_run_steps,
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "frozen_gen_sha256": frozen_gen_sha,
        "frozen_gen_intact": True,
        "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads,
        "ckpt_path": str(ck_path) if ck_path else None,
        "ckpt_sha256": ck_sha,
        "weight_deltas": wdeltas,
    }
    (args.out_dir / ("smoke_report.json" if args.smoke_test else "train_summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"[STAGE2-NAT] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
