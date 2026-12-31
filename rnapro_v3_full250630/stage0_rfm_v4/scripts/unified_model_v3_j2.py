#!/usr/bin/env python3
"""Stage 1 Flagship V3 J2 Unified Model Container (Full <=2025-06-30).

Combines:
  1. `T001Model`: Protenix V1-0630 host (`e850a6b1...`) unfrozen (`msa_module`, 48 `pairformer_stack`,
     `diffusion_module` excl. `fourier_embedding`), strictly frozen (`input_embedder`, `template_embedder`,
     `confidence_head`, etc.), plus `RFMcoFold-v4` 2D Adapter + 2-block `PreDiffusionRNAPairRefiner`.
  2. Node C accepted `RNet2SOnlyBranch` (`1eac9563...`): physically S-only (ZERO `z` anywhere!),
     bias-free `W0=0` residual injection at L308 (after `template_embedder`, before `msa_module`),
     `lr=5e-5`, `rnet2_drop=0.25` (eval 0), per-cycle RMS ratio logging & configurable guardrail raise.
  3. Pre-built `V2RNATemplateBridge` (Post-MSA 111-col `W0=0` RNA template bridge):
     dormant during Steps 1..1,750 (zero-drift, skipped by optimizer/EMA when inactive),
     conditionally unfrozen & active during Steps 1,751..2,500 iff J2 gate + short mechanism check pass.
"""
from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
T001_CODE = ROOT / "work_nodeB/T001_highcap_msa_rfm/code"
V2_CORE = ROOT / "work_protenix_v1_0630_20261226/v2_clean/core"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"

for _p in (str(NODEC_RNET), str(T001_CODE), str(V2_CORE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rnet2_s_only_branch as rnet_s  # noqa: E402
from t001_model import T001Model  # noqa: E402
from v2_bridge import V2RNATemplateBridge  # noqa: E402

EXPECTED_RNET2_S_ONLY_SHA = "1eac9563f53da8cf44f5f57a634994a7b16f83ec13eba7b0f511aa0c62b5f655"


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class UnifiedFlagshipV3J2Model(nn.Module):
    """Unified Stage 1 Flagship V3 J2 container with strict param-group separation and zero-z guarantee."""

    def __init__(
        self,
        host: nn.Module,
        *,
        use_rfm_branch: bool = True,
        use_rnet2_s_only: bool = True,
        prebuild_tbm_bridge: bool = True,
        prediff_blocks: int = 2,
        init_seed: int = 20261230,
        rnet2_max_rms_ratio: Optional[float] = 0.25,
        tbm_max_rel_rms: float = 0.015,
    ) -> None:
        super().__init__()
        self.base = T001Model(
            host,
            use_rfm_branch=use_rfm_branch,
            prediff_blocks=prediff_blocks,
            init_seed=init_seed,
        )
        self.host = self.base.host
        self.use_rfm_branch = bool(use_rfm_branch)
        self.use_rnet2_s_only = bool(use_rnet2_s_only)
        self.prebuild_tbm_bridge = bool(prebuild_tbm_bridge)
        self.rnet2_max_rms_ratio = rnet2_max_rms_ratio
        self.frozen_sha256 = self.base.frozen_sha256
        dev = next(self.host.parameters()).device

        # 1. Node C accepted S-only RibonanzaNet2 branch (verify SHA!)
        if self.use_rnet2_s_only:
            actual_sha = _file_sha(NODEC_RNET / "rnet2_s_only_branch.py")
            assert actual_sha == EXPECTED_RNET2_S_ONLY_SHA, f"rnet2_s_only_branch.py SHA mismatch: {actual_sha}"
            self.rnet2_s_branch = rnet_s.RNet2SOnlyBranch(init_seed=init_seed).to(dev)
            # Hard assert ZERO z parameters exist anywhere on this branch!
            assert not any("z" in n.lower() for n, _ in self.rnet2_s_branch.named_parameters()), (
                "Forbidden pair/z parameter found in S-only RNet2 branch!"
            )
        else:
            self.rnet2_s_branch = None

        # 2. Pre-built Post-MSA 111-col W0=0 RNA Template Bridge (dormant Steps 1..1,750, optional Steps 1,751..2,500)
        if self.prebuild_tbm_bridge:
            self.tbm_bridge = V2RNATemplateBridge(
                self.host.template_embedder,
                seed=init_seed + 97,
                scale_mode="sqrt_m",
                use_mutual_consistency=True,
                max_rel_rms=tbm_max_rel_rms,
            ).to(dev)
        else:
            self.tbm_bridge = None

        # Canonical deduplicated trainable parameter registries
        self.host_trainable_names: List[str] = [f"base.host.{n}" for n in self.base.unfrozen_host_names]
        self.new2d_trainable_names: List[str] = [f"base.{n}" for n in self.base.new_param_names]
        self.rnet2_trainable_names: List[str] = []
        if self.use_rnet2_s_only:
            for n, p in self.named_parameters():
                if n.startswith("rnet2_s_branch."):
                    p.requires_grad_(True)
                    self.rnet2_trainable_names.append(n)
        self.tbm_trainable_names: List[str] = []
        if self.prebuild_tbm_bridge:
            for n, p in self.named_parameters():
                if n.startswith("tbm_bridge."):
                    p.requires_grad_(True)
                    self.tbm_trainable_names.append(n)

        self.trainable_name_set = (
            set(self.host_trainable_names)
            | set(self.new2d_trainable_names)
            | set(self.rnet2_trainable_names)
            | set(self.tbm_trainable_names)
        )
        actual_req = {n for n, p in self.named_parameters() if p.requires_grad}
        assert actual_req == self.trainable_name_set, f"Trainable scope mismatch: {actual_req ^ self.trainable_name_set}"
        self.set_eval_mode()

    def set_train_mode(self) -> None:
        self.base.set_train_mode()
        if self.rnet2_s_branch is not None:
            self.rnet2_s_branch.train()
        if self.tbm_bridge is not None:
            self.tbm_bridge.train()

    def set_eval_mode(self) -> None:
        self.base.set_eval_mode()
        if self.rnet2_s_branch is not None:
            self.rnet2_s_branch.eval()
        if self.tbm_bridge is not None:
            self.tbm_bridge.eval()

    def verify_frozen_intact(self) -> bool:
        return self.base.verify_frozen_intact()

    def rnet2_parameters(self) -> List[nn.Parameter]:
        return list(self.rnet2_s_branch.parameters()) if self.rnet2_s_branch is not None else []

    def tbm_parameters(self) -> List[nn.Parameter]:
        return list(self.tbm_bridge.parameters()) if self.tbm_bridge is not None else []

    def checkpoint_diagnostics(self) -> Dict[str, Any]:
        d = dict(self.base.checkpoint_diagnostics())
        d["use_rfm_branch"] = self.use_rfm_branch
        d["use_rnet2_s_only"] = self.use_rnet2_s_only
        d["prebuild_tbm_bridge"] = self.prebuild_tbm_bridge
        d["n_trainable_rnet2_s_params"] = sum(p.numel() for p in self.rnet2_parameters())
        d["n_trainable_tbm_params"] = sum(p.numel() for p in self.tbm_parameters())
        d["rnet2_z_params"] = 0
        return d

    def trainable_param_groups(
        self,
        *,
        lr_host: float = 2.0e-5,
        lr_new: float = 1.0e-4,
        lr_rnet2: float = 5.0e-5,
        lr_tbm: float = 1.0e-4,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, Any]]:
        pmap = dict(self.named_parameters())
        groups: List[Dict[str, Any]] = [
            {"name": "host", "params": [pmap[n] for n in self.host_trainable_names], "lr": float(lr_host), "weight_decay": float(weight_decay)},
        ]
        if self.new2d_trainable_names:
            groups.append({"name": "new_2d", "params": [pmap[n] for n in self.new2d_trainable_names], "lr": float(lr_new), "weight_decay": float(weight_decay)})
        if self.rnet2_trainable_names:
            groups.append({"name": "rnet2", "params": [pmap[n] for n in self.rnet2_trainable_names], "lr": float(lr_rnet2), "weight_decay": float(weight_decay)})
        if self.tbm_trainable_names:
            groups.append({"name": "tbm", "params": [pmap[n] for n in self.tbm_trainable_names], "lr": float(lr_tbm), "weight_decay": float(weight_decay)})
        return groups

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {n: p for n, p in self.named_parameters() if n in self.trainable_name_set}

    def load_trainable_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        expected = self.trainable_name_set
        got = set(sd.keys())
        if got != expected:
            raise ValueError(f"Trainable state_dict mismatch: missing={len(expected-got)} unexpected={len(got-expected)}")
        pmap = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                pmap[k].copy_(v.to(device=pmap[k].device, dtype=pmap[k].dtype))

    def encode_2d(self, *args, **kwargs):
        return self.base.encode_2d(*args, **kwargs)

    def refine_pair(self, *args, **kwargs):
        return self.base.refine_pair(*args, **kwargs)

    def forward_trunk(
        self,
        ifd: Dict[str, Any],
        ctx: Dict[str, Any],
        *,
        n_cycle: int,
        train_grad: bool,
        use_bf16_trunk: bool,
        depth_feat: float,
        rnet2_cond: Optional[Dict[str, Any]] = None,
        enable_tbm: bool = False,
        rnet2_audit: Optional[List[Dict[str, Any]]] = None,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Trunk forward with:
          - L308 S-only RibonanzaNet2 residual injection (after template_embedder, before msa_module)
          - Post-MSA conditional V2RNATemplateBridge FP32 write-back (when enable_tbm=True and ifd['rna_tpl_has'])
          - RFM-v4 multi-depth 2D pair adapter across 48 Pairformer blocks
        Returns `(s_inputs_fp32, s_fp32, z_fp32, tbm_applied)`."""
        from protenix.model.utils import checkpoint_blocks

        host = self.host
        base = self.base
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                s_inputs = host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_size)
                s_init = host.linear_no_bias_sinit(s_inputs)
                z_init = (
                    host.linear_no_bias_zinit1(s_init)[..., None, :]
                    + host.linear_no_bias_zinit2(s_init)[..., None, :, :]
                )
                z_init = z_init + host.relative_position_encoding(ifd["relp"])
                z_init = z_init + host.linear_no_bias_token_bond(ifd["token_bonds"].unsqueeze(dim=-1))

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        has_2d = bool(base.use_rfm_branch and ctx.get("has_2d", False))
        has_inter = float(ctx.get("has_inter", 0.0))
        packed_rnet2 = None
        if self.use_rnet2_s_only and rnet2_cond is not None and bool(rnet2_cond.get("has_rnet2", False)):
            packed_rnet2 = {"s_rnet": rnet2_cond["s_rnet"], "s_mask": rnet2_cond["s_mask"]}

        prep_blocks = host.pairformer_stack._prep_blocks(
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            inplace_safe=False,
            chunk_size=chunk_size,
        )

        tbm_applied = False
        for c in range(int(n_cycle)):
            is_last = c == int(n_cycle) - 1
            grad_on = bool(train_grad and is_last)
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    z_cur = z_init + host.linear_no_bias_z_cycle(host.layernorm_z_cycle(z))
                    if host.template_embedder.n_blocks > 0:
                        z_cur = z_cur + host.template_embedder(
                            ifd, z_cur, triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )
                    s_cur = s_init + host.linear_no_bias_s(host.layernorm_s(s))

            with torch.set_grad_enabled(grad_on):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    # L308 S-only RibonanzaNet2 residual injection (handles cond=None cleanly with DDP anchor!)
                    if self.use_rnet2_s_only:
                        s_cur = self.rnet2_s_branch(
                            s_cur,
                            packed_rnet2,
                            cycle=c,
                            layer="L308",
                            audit=rnet2_audit,
                            max_ratio=self.rnet2_max_rms_ratio,
                        )

                    z_pre_msa = z_cur
                    z_cur = host.msa_module(
                        ifd, z_cur, s_inputs, pair_mask=None,
                        triangle_multiplicative="torch", triangle_attention="torch",
                        inplace_safe=False, chunk_size=chunk_size,
                    )

                    # Post-MSA conditional RNA Template Bridge (dormant when enable_tbm=False!)
                    if enable_tbm and (self.tbm_bridge is not None) and bool(ifd.get("rna_tpl_has", False)):
                        delta_tbm = self.tbm_bridge.compute_delta_fp32(
                            host.template_embedder,
                            ifd,
                            z_pre_msa,
                            z_cur,
                            g_ctx=ctx["g"],
                            n_cycle=int(n_cycle),
                            depth_feat=float(depth_feat),
                        )
                        if delta_tbm is not None:
                            z_cur = (z_cur.float() + delta_tbm).to(z_cur.dtype)
                            tbm_applied = True

                    if has_2d:
                        scales = base.adapter.cycle_scales(c, int(n_cycle), has_inter, z_cur.device, depth_feat=depth_feat)
                        deltas_map = base.adapter.precompute_block_deltas(ctx)
                    else:
                        scales = None
                        deltas_map = {}

                    for g_idx in range(12):
                        b_start = g_idx * 4
                        if has_2d and (b_start in deltas_map):
                            z_cur = z_cur + (ctx["g"] * scales[g_idx]).to(dtype=z_cur.dtype) * deltas_map[b_start].to(dtype=z_cur.dtype)
                        if grad_on:
                            s_cur, z_cur = checkpoint_blocks(prep_blocks[b_start : b_start + 4], args=(s_cur, z_cur), blocks_per_ckpt=2)
                        else:
                            for blk in prep_blocks[b_start : b_start + 4]:
                                s_cur, z_cur = blk(s_cur, z_cur)
                    s, z = s_cur, z_cur

        return s_inputs.float(), s.float(), z.float(), tbm_applied
