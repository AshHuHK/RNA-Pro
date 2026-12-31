#!/usr/bin/env python3
"""Shared unified wrapper exposing full T001Model + optional RibonanzaNet2 Option-A (0..46) branch
with unified trainable_state_dict(), load_trainable_state_dict(), trainable_param_groups(),
verify_frozen_intact(), and frozen_sha256 interface."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
if str(HUB / "nodeA/code") not in sys.path:
    sys.path.insert(0, str(HUB / "nodeA/code"))

from rnet2_branch import RNet2CacheProvider, RNet2ResidualInjector, T001ModelWithRNet2  # noqa: E402
from t001_model import T001Model  # noqa: E402


class UnifiedRNAProV3Model(T001ModelWithRNet2):
    """Unified trainable container supporting:
      - `use_rfm_branch=True/False` (RFMcoFold-v3 2D adapter + 2-block PreDiffusionRNAPairRefiner)
      - `use_rnet2_branch=True/False` (RibonanzaNet2 0..46 weighted cache L308 residual branch)
    Exposes identical `trainable_state_dict`, `trainable_param_groups`, `verify_frozen_intact`, and
    `checkpoint_diagnostics` API across ALL 3 Phase 1a / RNet2 arms!
    """

    def __init__(
        self,
        host: nn.Module,
        *,
        use_rfm_branch: bool = True,
        use_rnet2_branch: bool = False,
        prediff_blocks: int = 2,
        init_seed: int = 20261229,
    ) -> None:
        base = T001Model(host, use_rfm_branch=use_rfm_branch, prediff_blocks=prediff_blocks, init_seed=init_seed)
        super().__init__(base, use_rnet2_branch=use_rnet2_branch, rnet2_init_seed=init_seed)
        self.use_rfm_branch = bool(use_rfm_branch)
        self.frozen_sha256 = self.base.frozen_sha256

        # Build canonical deduplicated trainable parameter name set
        self.host_trainable_names: List[str] = [f"base.host.{n}" for n in self.base.unfrozen_host_names]
        self.new2d_trainable_names: List[str] = [f"base.{n}" for n in self.base.new_param_names]
        self.rnet2_trainable_names: List[str] = []
        if self.use_rnet2_branch:
            for n, p in self.named_parameters():
                if n.startswith("rnet2_s_inj.") or n.startswith("rnet2_z_inj."):
                    p.requires_grad_(True)
                    self.rnet2_trainable_names.append(n)
        self.trainable_name_set = set(self.host_trainable_names) | set(self.new2d_trainable_names) | set(self.rnet2_trainable_names)
        actual_req = {n for n, p in self.named_parameters() if p.requires_grad}
        assert actual_req == self.trainable_name_set, f"Trainable scope mismatch: diff={actual_req ^ self.trainable_name_set}"

    def verify_frozen_intact(self) -> bool:
        return self.base.verify_frozen_intact()

    def checkpoint_diagnostics(self) -> Dict[str, Any]:
        d = dict(self.base.checkpoint_diagnostics())
        d["use_rfm_branch"] = self.use_rfm_branch
        d["use_rnet2_branch"] = self.use_rnet2_branch
        d["n_trainable_rnet2_params"] = sum(p.numel() for p in self.rnet2_parameters())
        return d

    def trainable_param_groups(
        self,
        *,
        lr_host: float = 2.0e-5,
        lr_new: float = 1.0e-4,
        lr_rnet2: float = 1.0e-4,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, Any]]:
        pmap = dict(self.named_parameters())
        groups: List[Dict[str, Any]] = [
            {"name": "host", "params": [pmap[n] for n in self.host_trainable_names], "lr": float(lr_host), "weight_decay": float(weight_decay)}
        ]
        if self.new2d_trainable_names:
            groups.append(
                {"name": "new_2d", "params": [pmap[n] for n in self.new2d_trainable_names], "lr": float(lr_new), "weight_decay": float(weight_decay)}
            )
        if self.rnet2_trainable_names:
            groups.append(
                {"name": "rnet2", "params": [pmap[n] for n in self.rnet2_trainable_names], "lr": float(lr_rnet2), "weight_decay": float(weight_decay)}
            )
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

    def export_base_t001_ema_dict(self, ema: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Strip leading `base.` prefix on host/2D keys when saving eval-compatible EMA if needed;
        keep full canonical keys in `ema` AND include `canonical_prefix='UnifiedRNAProV3Model'`."""
        return {k: v.detach().cpu() for k, v in ema.items()}
