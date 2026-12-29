#!/usr/bin/env python3
"""T002 Native Independent Deep-Copy RNA TemplateEmbedder (Codex #1 §257 Specification).

Design principles (100% first-principles, ZERO ad-hoc gates/caps/extra columns):
  1. Keeps `host.template_embedder` 100% FROZEN and UNTOUCHED (zero protein template dilution
     or protein mapping drift!).
  2. Creates an independent trainable deep copy:
       `rna_template_embedder = copy.deepcopy(host.template_embedder)` (~0.42M params).
  3. Consumes ONLY the exact 5 native Protenix TemplateEmbedder fields (108-col format:
     39 distogram + 1 pseudo_beta_mask + 32 aatype_j + 32 aatype_i + 3 unit_vector + 1 frame_mask)
     by calling `rna_template_embedder.single_template_forward(...)` directly per valid RNA chain submatrix!
  4. Accumulates strictly over valid intra-chain pairs, divides by per-pair valid slot count,
     guarantees EXACT 0.0 outside support, applies native `relu -> linear_no_bias_u`, and scatters back
     to `z_cur` BEFORE `host.msa_module` (sharing the exact same pre-template `z_before_tpl` as protein!).
  5. When `not ifd.get("rna_tpl_has", False)`, returns `None` immediately without consuming ANY RNG!
  6. Supports paired `zero_geom=True` negative control with IDENTICAL support mask (`pseudo_beta_mask`),
     IDENTICAL frame-valid mask (`backbone_frame_mask`), and IDENTICAL `aatype`, zeroing ONLY
     `template_distogram` (39) and `template_unit_vector` (3) — zero coordinate leakage!
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn


def build_native_rna_slot_features(
    ifd: Dict[str, Any],
    slot: int,
    block: Dict[str, Any],
    *,
    zero_geom: bool = False,
) -> Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Build exact 5 native TemplateEmbedder fields for valid tokens of a single RNA chain & slot.

    Returns `(idx_in_block, mini_ifd)` where `idx_in_block` is 1D LongTensor of valid positions in `block["cols"]`
    (length `m >= 2`), and `mini_ifd` contains:
      - `template_distogram`:           [1, m, m, 39]
      - `template_pseudo_beta_mask`:    [1, m, m]
      - `template_aatype`:              [1, m]
      - `template_unit_vector`:         [1, m, m, 3]
      - `template_backbone_frame_mask`: [1, m, m]
    Returns `None` if fewer than 2 valid tokens exist in this slot.
    """
    dev = ifd["rna_tpl_align_conf"].device
    cols = block["cols"].to(dev)
    take = cols.clamp_min(0)

    def get(k: str) -> torch.Tensor:
        return ifd["rna_tpl_" + k][slot, take]

    with torch.autocast(device_type=cols.device.type, enabled=False):
        conf = get("align_conf").float()
        c = get("anchor").float()
        o = get("origin").float()
        e = get("axes").float()
        sid = get("seq_id").float()
        cov = get("coverage").float()
        ok = (
            (cols >= 0)
            & get("anchor_mask")
            & (get("chain_slot") == block["chain"])
            & (ifd["asym_id"][take] == block["aid"])
            & ifd["rna_tpl_token_mask"][take]
            & (conf > 0)
            & torch.isfinite(conf)
            & torch.isfinite(c).all(-1)
            & torch.isfinite(sid)
            & torch.isfinite(cov)
        )
        idx = torch.where(ok)[0]
        m = int(idx.numel())
        if m < 2:
            return None

        c_sub = c[idx]
        o_sub = o[idx]
        e_sub = e[idx]
        aa_sub = get("aatype")[idx].long()
        good_sub = (
            get("frame_mask")[idx]
            & torch.isfinite(o_sub).all(-1)
            & torch.isfinite(e_sub).all((-1, -2))
        )
        eye_m = torch.eye(m, device=dev, dtype=torch.bool)
        # Coordinate-independent frame-valid mask: STRICTLY IDENTICAL between FullGeom and ZeroGeom!
        # (Fixes Codex #1 §259 degenerate anchor_j == origin_i counterexample: degenerate length<=1e-6
        #  is masked ONLY inside uv values, NEVER altering template_backbone_frame_mask!)
        frame_valid_2d = good_sub[:, None].expand(m, m) & (~eye_m)
        frame_mask_out = frame_valid_2d.float()

        if zero_geom:
            dgram = torch.zeros((m, m, 39), device=dev, dtype=torch.float32)
            uv = torch.zeros((m, m, 3), device=dev, dtype=torch.float32)
        else:
            sq = (c_sub[:, None] - c_sub[None, :]).square().sum(-1)
            breaks = torch.linspace(3.25, 50.75, 39, device=dev, dtype=torch.float32).square()
            upper = torch.cat([breaks[1:], breaks.new_tensor([1e16])])
            dgram = ((sq[..., None] > breaks) & (sq[..., None] <= upper)).float()

            o_clean = torch.where(good_sub[:, None], o_sub, 0.0)
            e_clean = torch.where(good_sub[:, None, None], e_sub, 0.0)
            rel = c_sub[None] - o_clean[:, None]
            uv_raw = torch.einsum("iab,ijb->ija", e_clean, rel)
            length = torch.linalg.vector_norm(uv_raw, dim=-1)
            uv_valid = frame_valid_2d & (length > 1e-6) & torch.isfinite(length)
            uv = torch.where(uv_valid[..., None], uv_raw / length.clamp_min(1e-6)[..., None], 0.0)

        pbeta_mask = torch.ones((m, m), device=dev, dtype=torch.float32)
        mini_ifd = {
            "template_distogram": dgram.unsqueeze(0),
            "template_pseudo_beta_mask": pbeta_mask.unsqueeze(0),
            "template_aatype": aa_sub.unsqueeze(0),
            "template_unit_vector": uv.unsqueeze(0),
            "template_backbone_frame_mask": frame_mask_out.unsqueeze(0),
        }
        return idx, mini_ifd


class NativeRNATemplateEmbedder(nn.Module):
    """Wraps an independent deep copy of Protenix's native `TemplateEmbedder` exclusively for RNA chains.

    Leaves `host.template_embedder` completely frozen and untouched for proteins!
    """

    def __init__(self, host_template_embedder: nn.Module) -> None:
        super().__init__()
        if host_template_embedder.n_blocks < 1:
            raise ValueError("host.template_embedder has n_blocks < 1!")
        self.embedder = copy.deepcopy(host_template_embedder)
        for p in self.embedder.parameters():
            p.requires_grad_(True)
        self.c = int(self.embedder.c)
        self.c_z = int(self.embedder.c_z)
        self.last_stats: Dict[str, float] = {}

    def forward(
        self,
        ifd: Dict[str, Any],
        z_before_tpl: torch.Tensor,
        *,
        triangle_attention: str = "torch",
        triangle_multiplicative: str = "torch",
        chunk_size: Optional[int] = None,
        record_stats: bool = False,
    ) -> Optional[torch.Tensor]:
        """Compute native RNA template residual delta `[L, L, c_z]` in FP32 (or `None` if no RNA templates).

        - Reads `z_before_tpl` (shared pre-template `z` with `host.template_embedder`).
        - Returns `None` without consuming any RNG when `not ifd.get("rna_tpl_has", False)`.
        - Exact `0.0` outside intra-chain valid RNA support pairs.
        """
        if not ifd.get("rna_tpl_has", False):
            if record_stats:
                self.last_stats = {"has": 0.0, "n_blocks": 0.0, "n_slots": 0.0, "sup_pairs": 0.0, "rel_rms": 0.0}
            return None

        blocks = ifd.get("rna_tpl_blocks", [])
        if not blocks:
            if record_stats:
                self.last_stats = {"has": 0.0, "n_blocks": 0.0, "n_slots": 0.0, "sup_pairs": 0.0, "rel_rms": 0.0}
            return None

        zero_geom = bool(ifd.get("rna_tpl_zero_geom", False))
        dev = z_before_tpl.device
        z_dtype = z_before_tpl.dtype
        delta_total = torch.zeros_like(z_before_tpl, dtype=torch.float32)
        any_written = False
        n_blocks_used = 0
        n_slots_used = 0
        sup_pairs_total = 0
        rel_rms_vals: List[float] = []

        for block in blocks:
            cols = block["cols"].to(dev)
            M = int(cols.numel())
            if M < 2:
                continue
            ix = (cols[:, None], cols[None, :])
            # Apply native layernorm_z ONCE on this chain block's pre-template z!
            z_blk_ln = self.embedder.layernorm_z(z_before_tpl[ix])

            u_blk = torch.zeros((M, M, self.c), device=dev, dtype=torch.float32)
            cnt_blk = torch.zeros((M, M, 1), device=dev, dtype=torch.float32)
            slots_here = 0

            for k in block["slots"]:
                built = build_native_rna_slot_features(ifd, int(k), block, zero_geom=zero_geom)
                if built is None:
                    continue
                idx, mini_ifd = built
                m = int(idx.numel())
                ij = (idx[:, None], idx[None, :])
                z_sub_ln = z_blk_ln[ij]
                ones_m = torch.ones((m, m), device=dev, dtype=z_sub_ln.dtype)
                # Cast float tensors in mini_ifd to match autocast / z_sub_ln dtype safely
                mini_cast = {
                    kf: (vf.to(dtype=z_sub_ln.dtype) if vf.is_floating_point() else vf)
                    for kf, vf in mini_ifd.items()
                }
                sub_chunk = chunk_size if chunk_size is not None else (128 if m > 640 else None)
                v_sub = self.embedder.single_template_forward(
                    template_id=0,
                    input_feature_dict=mini_cast,
                    z=z_sub_ln,
                    pair_mask=ones_m,
                    multichain_mask=ones_m,
                    triangle_attention=triangle_attention,
                    triangle_multiplicative=triangle_multiplicative,
                    inplace_safe=False,
                    chunk_size=sub_chunk,
                )
                u_blk = u_blk.index_put(ij, v_sub.float(), accumulate=True)
                cnt_blk = cnt_blk.index_put(ij, torch.ones((m, m, 1), device=dev, dtype=torch.float32), accumulate=True)
                slots_here += 1

            if slots_here == 0:
                continue

            has_sup = cnt_blk > 0.5
            if not bool(has_sup.any().item()):
                continue

            # Exact per-pair mean across valid slots; empty support stays strictly 0.0!
            u_mean = torch.where(has_sup, u_blk / cnt_blk.clamp_min(1.0), torch.zeros_like(u_blk))
            delta_blk = self.embedder.linear_no_bias_u(self.embedder.relu(u_mean.to(dtype=z_dtype)))
            delta_blk = torch.where(has_sup, delta_blk.float(), torch.zeros_like(delta_blk, dtype=torch.float32))

            delta_total = delta_total.index_put(ix, delta_blk, accumulate=True)
            any_written = True
            n_blocks_used += 1
            n_slots_used += slots_here

            if record_stats:
                sup2d = has_sup[..., 0]
                sup_pairs_total += int(sup2d.sum().item())
                z_sup_rms = float(torch.sqrt(z_before_tpl[ix][sup2d].detach().float().square().mean() + 1e-12).item())
                d_sup_rms = float(torch.sqrt(delta_blk[sup2d].detach().float().square().mean() + 1e-12).item())
                rel_rms_vals.append(d_sup_rms / max(z_sup_rms, 1e-8))

        if record_stats:
            self.last_stats = {
                "has": 1.0 if any_written else 0.0,
                "n_blocks": float(n_blocks_used),
                "n_slots": float(n_slots_used),
                "sup_pairs": float(sup_pairs_total),
                "rel_rms": float(sum(rel_rms_vals) / len(rel_rms_vals)) if rel_rms_vals else 0.0,
            }
        return delta_total if any_written else None
