#!/usr/bin/env python3
"""T004 Stage-2 Unfrozen ConfidenceHead Trainer (`T004-Conf-Native` vs `T004-Conf-NativeRank`).

Implements Protenix / AlphaFold 3 official Stage-2 `train_confidence_only` on top of our
all-time-record `T003-2Lever-ZG@360` 3D generator (100% FROZEN & SHA-256 verified):
  - Freezes 100% of the 3D generator (`host.{msa, pairformer, diffusion}`, `a/adapter/prediff`,
    `rna_template_embedder`) -> ZERO risk of degrading 3D coordinates, Mean-5, Oracle-5, or O3'-P!
  - Unfreezes 100% of `host.confidence_head` (12,901,966 params, 248 tensors, `stop_gradient=True`).
  - Generates REAL inference-distribution mini-rollouts (`N_step=20, N_sample=4`, `torch.no_grad()`,
    `diffusion_module.eval()`) using deterministic per-slot seeds so GPU 0 and GPU 1 receive
    BIT-FOR-BIT IDENTICAL 3D rollouts (cryptographically verified via `rollout_sha256`!).
  - Strictly paired 2x H800 A/B comparison on unseen `Inner-Train v2` slice (`slot_offset=5440`):
      * GPU 0 (`T004-Conf-Native`): Official native `PAELoss + PDELoss + PLDDTLoss + 0.1*ResolvedLoss`.
      * GPU 1 (`T004-Conf-NativeRank`): IDENTICAL native loss + differentiable Bradley-Terry pairwise
        ranking calibration loss directly on Protenix's exact `ranking_score = 0.8*iptm + 0.2*ptm`
        across the 4 rollouts vs true domain-aware lDDT!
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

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
DATA_PREP = T001_ROOT / "data_prep"
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
T003_DIR = V2 / "dev_post_waveB/t003_trilever_indclip"
T004_DIR = Path(__file__).resolve().parent
for _p in (str(T004_DIR), str(T003_DIR), str(T002_DIR), str(V2 / "dev_post_waveB"), str(T001_ROOT / "code"), str(V2 / "eval"), str(V1 / "v1_eval"), str(V2 / "core"), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.loss import ExperimentallyResolvedLoss, PAELoss, PDELoss, PLDDTLoss, calculate_atom_bespoke_lddt  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from protenix.model import sample_confidence as sc  # noqa: E402

from eval_v1_2025h2 import _compute_lddt_domains  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from t001_dataset import T001RFMPriorProvider  # noqa: E402
from t003_dataset import T003BioassemblyFeaturizer  # noqa: E402
from t003_model import T003Model  # noqa: E402


def _safe_tensor_digest(mapping: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
from train_t001 import _file_sha256, _move_to_dev, _seed_u32  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_bridge import V2TemplatePolicy  # noqa: E402


def _diff_ranking_score_from_pae(
    pae_logits: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    pae_bin_params: Dict[str, Any],
) -> torch.Tensor:
    """100% differentiable Protenix ranking_score = 0.8*iptm + 0.2*ptm from pae_logits [S, L, L, 64]."""
    pae_prob = F.softmax(pae_logits.float(), dim=-1)
    ptm = sc.calculate_ptm(pae_prob, has_frame=has_frame, **pae_bin_params)
    iptm = sc.calculate_iptm(pae_prob, has_frame=has_frame, asym_id=asym_id, **pae_bin_params)
    return 0.8 * iptm + 0.2 * ptm


def _pairwise_bt_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    *,
    beta: float = 20.0,
    min_gap: float = 0.01,
) -> Tuple[torch.Tensor, float]:
    """Differentiable Bradley-Terry pairwise ranking loss over S rollout samples."""
    S = int(scores.shape[0])
    if S < 2:
        return scores.new_zeros(()), 0.0
    diff_t = targets[:, None] - targets[None, :]  # [S, S]
    diff_s = scores[:, None] - scores[None, :]    # [S, S]
    valid = diff_t > float(min_gap)               # strictly ordered pairs (i better than j)
    n_pairs = int(valid.sum().item())
    if n_pairs == 0:
        return scores.new_zeros(()), 0.0
    # Weight slightly by target quality difference (clipped) so big quality gaps matter more than noise!
    w = diff_t[valid].clamp(0.01, 0.25).detach()
    w = w / w.mean().clamp_min(1e-6)
    loss = (F.softplus(-float(beta) * diff_s[valid]) * w).mean()
    acc = float((diff_s[valid] > 0).float().mean().item())
    return loss, acc


def _true_sample_quality(
    xyz_np: np.ndarray,
    gt_c_np: np.ndarray,
    gt_m_np: np.ndarray,
    is_rna_np: np.ndarray,
    is_prot_np: np.ndarray,
    is_nuc_np: np.ndarray,
) -> Tuple[np.ndarray, str]:
    """Compute exact domain-aware target quality for each of the S rollout samples."""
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
    ap = argparse.ArgumentParser(description="T004 Stage-2 Unfrozen ConfidenceHead Trainer")
    ap.add_argument("--arm", type=str, required=True, choices=["T004-Conf-Native", "T004-Conf-NativeRank"])
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--base_t003_ckpt", type=Path, default=T003_DIR / "runs/T003_2Lever_ZG_s20261228/step_0360.pt")
    ap.add_argument("--slot_offset", type=int, default=5440)
    ap.add_argument("--manifest", type=Path, default=DATA_PREP / "inner_abc_v2/inner_train_v2.jsonl")
    ap.add_argument("--split_audit", type=Path, default=DATA_PREP / "inner_abc_v2/inner_abc_v2_audit.json")
    ap.add_argument("--schedule_json", type=Path, default=DATA_PREP / "inner_abc_v2/schedule_2000x4_seed20261227.json")
    ap.add_argument("--banned_pdbs", type=Path, default=T002_DIR / "banned_template_pdbs_t002_inner.json")
    ap.add_argument("--rna_tpl_cache", type=Path, default=T002_DIR / "rna_tpl_inner_clean/cache")
    ap.add_argument("--total_steps", type=int, default=300)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--rollout_steps", type=int, default=20)
    ap.add_argument("--rollout_samples", type=int, default=4)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--w_rank", type=float, default=0.5)
    ap.add_argument("--rank_beta", type=float, default=20.0)
    ap.add_argument("--save_every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--smoke_test", type=int, default=0, choices=[0, 1])
    ap.add_argument("--smoke_steps", type=int, default=3)
    args = ap.parse_args()

    enforce_fp32_no_tf32()
    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    split_aud = json.loads(args.split_audit.read_text())
    man_sha = _file_sha256(args.manifest)
    sched_sha = _file_sha256(args.schedule_json)
    assert man_sha == split_aud["outputs_sha256"]["inner_train_v2.jsonl"]
    assert sched_sha == split_aud["outputs_sha256"]["schedule_2000x4_seed20261227.json"]
    sched_obj = json.loads(args.schedule_json.read_text())
    schedule = sched_obj["slots"]
    assert args.slot_offset + args.total_steps * args.grad_accum <= len(schedule), "Schedule slice out of bounds!"

    # 1. Load Protenix V1-0630 host + T003-2Lever-ZG@360 weights, then FREEZE 100% of 3D generator!
    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    model = T003Model(host, init_zero_u=True, prediff_blocks=2, init_seed=args.seed)
    base_ck = torch.load(args.base_t003_ckpt, map_location="cpu", weights_only=False)
    assert base_ck["frozen_sha256"] == model.frozen_sha256
    model.load_trainable_state_dict(base_ck["ema"])

    # Freeze EVERY parameter in model EXCEPT host.confidence_head!
    for p in model.parameters():
        p.requires_grad_(False)
    conf_params: List[torch.nn.Parameter] = []
    conf_names: List[str] = []
    for n, p in host.confidence_head.named_parameters():
        p.requires_grad_(True)
        conf_params.append(p)
        conf_names.append(n)
    # Enable gradient checkpointing inside confidence_head's 4 Pairformer blocks for low VRAM!
    host.confidence_head.pairformer_stack.blocks_per_ckpt = 1
    host.confidence_head.stop_gradient = True

    # Snapshot ALL frozen generator tensors to prove 0-bit drift of 3D generator!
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
        f"[{args.arm}] Stage-2 ConfidenceHead READY | base={args.base_t003_ckpt.name} "
        f"| trainable_conf_params={n_conf_params:,} ({len(conf_params)} tensors) "
        f"| frozen_gen_sha={frozen_gen_sha[:16]}",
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

    # Official Protenix Stage-2 Confidence losses
    plddt_loss_fn = PLDDTLoss(**cfg.loss.plddt).to(device)
    pae_loss_fn = PAELoss(**cfg.loss.pae).to(device)
    pde_loss_fn = PDELoss(**cfg.loss.pde).to(device)
    resolved_loss_fn = ExperimentallyResolvedLoss(**cfg.loss.resolved).to(device)
    pae_bin_params = sc.get_bin_params(cfg.loss.pae)

    # Zero-leakage Inner-Train v2 featurizer (matching T003-2Lever-ZG eval-clean mode for RNA MSA/RFM, 0% drop or light 25% MSA drop!)
    # Match T003-2Lever-ZG zero_geom=True for frozen generator exact consistency!
    tpl_policy = V2TemplatePolicy(training=False, include_high=False, keep=4, drop=0.0, occlusion=0.0, zero_geom_control=True)
    rfm_provider = T001RFMPriorProvider(mode="train_oof", audit_log_path=args.out_dir / "rfm_oof_audit.jsonl")
    banned = json.loads(args.banned_pdbs.read_text())
    featurizer = T003BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        rna_tpl_cache_root=args.rna_tpl_cache,
        rna_tpl_policy=tpl_policy,
        banned_template_pdbs=banned,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=True,
        rna_msa_drop_prob=0.25,
        rfm_drop_prob=0.10,
        rfm_corrupt_prob=0.0,
        stage="train",
        ref_pos_augment=True,
    )

    rollout_sched = host.inference_noise_scheduler(N_step=args.rollout_steps, device=device, dtype=torch.float32)
    use_rank_loss = args.arm == "T004-Conf-NativeRank"
    n_run_steps = args.smoke_steps if args.smoke_test else args.total_steps

    # Keep 3D generator in .eval() ALWAYS; only confidence_head in .train()!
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
    cur_window = -1
    forbidden_centers_by_pdb: Dict[str, Set[int]] = defaultdict(set)

    for step in range(1, n_run_steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        micro_logs = []

        for mi in range(args.grad_accum):
            slot = schedule[args.slot_offset + (step - 1) * args.grad_accum + mi]
            if int(slot["window"]) != cur_window:
                cur_window = int(slot["window"])
                forbidden_centers_by_pdb.clear()
            pdb = slot["pdb_id"]
            if pdb not in bio_cache:
                if len(bio_cache) >= 512:
                    bio_cache.pop(next(iter(bio_cache)))
                bio_cache[pdb] = featurizer.load_bioassembly(Path(slot["bioassembly_pkl"]))

            tag = f"t004|{args.seed}|slot{slot['slot_idx']}|{pdb}"
            samp = featurizer.build_sample(
                bio_cache[pdb],
                domain=slot["domain"],
                slot_seed_tag=tag,
                crop_size=args.crop_size,
                full_max_tokens=args.full_max_tokens,
                training=True,
                forbidden_centers=forbidden_centers_by_pdb[pdb],
                rnp_interface_safe_crop=False,
            )
            if samp["crop_center_token_idx"] >= 0:
                forbidden_centers_by_pdb[pdb].add(int(samp["crop_center_token_idx"]))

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
            rep = ifd["distogram_rep_atom_mask"].bool()
            prot_tok = ifd["is_protein"].bool()[rep]
            chain = ifd["asym_id"]
            has_prot_ctx = bool(samp["orig_has_protein"] or prot_tok.any().item())

            # 1. Frozen 3D generator trunk + REAL mini-rollout (`N_step=20, N_sample=4`) under deterministic seed!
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
                    ifd, ctx, n_cycle=n_cyc, train_grad=False, use_bf16_trunk=False,
                    depth_feat=samp["depth_feat"], msa_tape=msa_tape, chunk_size=None, record_tpl_stats=False,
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

                # Compute deterministic rollout SHA + exact true sample quality for pairing & ranking!
                x_np = x_mini.cpu().numpy()
                rollout_sha = hashlib.sha256(x_np.tobytes()).hexdigest()[:16]
                gt_c_np = gt_c.cpu().numpy().astype(np.float32)
                gt_m_np = gt_m.cpu().numpy().astype(bool)
                is_rna_np = ifd["is_rna"].cpu().numpy().astype(bool)
                is_prot_np = ifd["is_protein"].cpu().numpy().astype(bool)
                is_nuc_np = is_rna_np | ifd["is_dna"].cpu().numpy().astype(bool)
                true_q_np, q_kind = _true_sample_quality(x_np, gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
                true_q = torch.from_numpy(true_q_np).to(device)

                # Precompute bespoke per-atom lDDT labels once under no_grad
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

            # 2. Unfrozen ConfidenceHead forward + official Stage-2 losses (FP32, grad_ckpt=1!)
            # Run in sample chunks of 2 to keep VRAM well under 30 GiB even at L=512!
            S = args.rollout_samples
            chunk_s = 2 if L <= 384 else 1
            pred_scores_list = []
            sum_plddt = sum_pde = sum_pae = sum_res = 0.0

            if not use_rank_loss:
                # Pure native loss: can backprop each sample chunk directly (ultra-low VRAM!)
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
                            raise FloatingPointError(f"Non-finite confidence loss on {pdb}!")
                        (l_chunk / float(args.grad_accum)).backward()
                    sum_plddt += float(l_pl.detach().item()) * w_frac
                    sum_pde += float(l_pd.detach().item()) * w_frac
                    sum_pae += float(l_pa.detach().item()) * w_frac
                    sum_res += float(l_rs.detach().item()) * w_frac
                pred_scores = torch.cat(pred_scores_list, dim=0)
                with torch.no_grad():
                    l_rank_val, pair_acc = _pairwise_bt_ranking_loss(pred_scores, true_q, beta=args.rank_beta)
                    l_rank_f = float(l_rank_val.item())
                total_loss_f = sum_pae + sum_pde + sum_plddt + 0.1 * sum_res
            else:
                # Native + Differentiable Pairwise Ranking Loss: keep scalar ranking scores [S] connected to graph!
                # First pass: backprop native loss per chunk, AND accumulate score grads via exact 2-pass score retention?
                # Even cleaner & 100% exact: keep scalar `r_chunk` (shape [chunk_s])? Wait: keeping graph across chunks
                # uses 2x activation (still <28 GiB with blocks_per_ckpt=1 since checkpointing only stores block inputs!).
                # Let's retain graph of scalar r_chunk (only checkpointed inputs retained!) -> 100% exact joint gradient!
                r_chunks = []
                l_nat_chunks = []
                with torch.autocast(device_type="cuda", enabled=False):
                    for s0 in range(0, S, chunk_s):
                        s1 = min(S, s0 + chunk_s)
                        w_frac = float(s1 - s0) / float(S)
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
                        r_chunks.append(_diff_ranking_score_from_pae(pa_l, ifd["has_frame"], chain, pae_bin_params))
                        l_nat_chunks.append((1.0 * l_pa + 1.0 * l_pd + 1.0 * l_pl + 0.1 * l_rs) * w_frac)
                        sum_plddt += float(l_pl.detach().item()) * w_frac
                        sum_pde += float(l_pd.detach().item()) * w_frac
                        sum_pae += float(l_pa.detach().item()) * w_frac
                        sum_res += float(l_rs.detach().item()) * w_frac
                    pred_scores = torch.cat(r_chunks, dim=0)
                    l_rank, pair_acc = _pairwise_bt_ranking_loss(pred_scores, true_q, beta=args.rank_beta)
                    l_total = sum(l_nat_chunks) + float(args.w_rank) * l_rank
                    if not torch.isfinite(l_total):
                        raise FloatingPointError(f"Non-finite total loss on {pdb}!")
                    (l_total / float(args.grad_accum)).backward()
                    l_rank_f = float(l_rank.detach().item())
                    total_loss_f = float(l_total.detach().item())

            micro_logs.append({
                "slot_idx": int(slot["slot_idx"]),
                "pdb": pdb,
                "domain": slot["domain"],
                "L": int(L),
                "input_sha256": samp["input_sha256"],
                "rollout_sha256": rollout_sha,
                "q_kind": q_kind,
                "q_spread": round(float(true_q_np.max() - true_q_np.min()), 4),
                "pair_acc": round(float(pair_acc), 4),
                "loss": round(total_loss_f, 5),
                "pae": round(sum_pae, 5),
                "pde": round(sum_pde, 5),
                "plddt": round(sum_plddt, 5),
                "res": round(sum_res, 5),
                "rank": round(l_rank_f, 5),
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
            "arm": args.arm,
            "lr": float(scheduler.get_last_lr()[0]),
            "gnorm": round(gn, 4),
            "loss": round(float(np.mean([m["loss"] for m in micro_logs])), 4),
            "pae": round(float(np.mean([m["pae"] for m in micro_logs])), 4),
            "pde": round(float(np.mean([m["pde"] for m in micro_logs])), 4),
            "plddt": round(float(np.mean([m["plddt"] for m in micro_logs])), 4),
            "rank": round(float(np.mean([m["rank"] for m in micro_logs])), 4),
            "pair_acc": round(float(np.mean([m["pair_acc"] for m in micro_logs])), 4),
            "sec": round(dt, 2),
            "peak_alloc_gib": round(alloc_gb, 2),
            "micros": micro_logs,
        }
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")

        if args.smoke_test or step == 1 or step % 10 == 0 or step == n_run_steps:
            print(
                f"[{args.arm}] step {step:3d}/{n_run_steps} | loss={rec['loss']:.3f} "
                f"pae={rec['pae']:.3f} pde={rec['pde']:.3f} plddt={rec['plddt']:.3f} rank={rec['rank']:.3f} "
                f"pairAcc={rec['pair_acc']:.3f} gn={gn:.2f} lr={rec['lr']:.2e} {dt:.1f}s alloc={alloc_gb:.1f}GiB",
                flush=True,
            )

        if (not args.smoke_test) and (step % args.save_every == 0 or step == n_run_steps):
            assert _safe_tensor_digest(frozen_gen_tensors) == frozen_gen_sha, "FROZEN 3D GENERATOR DRIFTED!"
            ck_p = args.out_dir / f"conf_step_{step:04d}.pt"
            payload = {
                "version": "t004_conf_head_v1",
                "arm": args.arm,
                "step": step,
                "base_t003_ckpt": str(args.base_t003_ckpt),
                "frozen_gen_sha256": frozen_gen_sha,
                "ema": {k: v.detach().cpu() for k, v in ema.items()},
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }
            tmp = ck_p.with_suffix(".tmp")
            torch.save(payload, tmp)
            tmp.replace(ck_p)
            print(f"[{args.arm}] SAVED {ck_p.name} ({ck_p.stat().st_size/(1024**2):.1f}MB) | frozen_gen_intact=True", flush=True)

    assert _safe_tensor_digest(frozen_gen_tensors) == frozen_gen_sha, "FROZEN 3D GENERATOR DRIFTED!"
    assert rfm_provider.forbidden_rfm_reads == 0 and rfm_provider.verification_failures == 0
    wdeltas = {k: float((dict(host.confidence_head.named_parameters())[k].detach() - v).abs().max().item()) for k, v in init_probes.items()}
    assert all(v > 0.0 for v in wdeltas.values()), f"Zero update in confidence_head probe: {wdeltas}"
    summary = {
        "arm": args.arm,
        "status": "SMOKE_PASS" if args.smoke_test else "COMPLETED",
        "steps": n_run_steps,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
        "frozen_gen_sha256": frozen_gen_sha,
        "frozen_gen_intact": True,
        "forbidden_rfm_reads": rfm_provider.forbidden_rfm_reads,
        "weight_deltas": wdeltas,
    }
    (args.out_dir / ("smoke_report.json" if args.smoke_test else "train_summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{args.arm}] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
