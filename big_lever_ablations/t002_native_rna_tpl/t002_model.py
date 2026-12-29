#!/usr/bin/env python3
"""T002 Paired High-Capacity Native RNA Template Model Container (`T002-ZeroGeom` vs `T002-FullGeom`).

Implements 100% of Codex #1 §257 + T001 Scheme-B Unfrozen Host Contracts:
  - Identical 353.7M unfrozen host scope on BOTH GPU 0 (`T002-ZeroGeom`) and GPU 1 (`T002-FullGeom`):
      * Unfrozen host: `msa_module` (3.0M), ALL 48 `pairformer_stack` blocks (147.4M),
        `diffusion_module` (203.3M, keeping `diffusion_conditioning.fourier_embedding.{w,b}` FIXED!).
      * Strictly FROZEN host (SHA-256 verified on init & every checkpoint save):
        `input_embedder`, `host.template_embedder` (protein path 100% untouched!), `distogram_head`,
        `confidence_head`, `linear_no_bias_{sinit,zinit1,zinit2,s,z_cycle,token_bond}`,
        `relative_position_encoding`, `layernorm_{s,z_cycle}`, and `fourier_embedding.{w,b}`.
  - Independent trainable deep copy `self.rna_template_embedder = NativeRNATemplateEmbedder(host.template_embedder)`
    (~0.42M params) consuming ONLY the exact 5 native Protenix TemplateEmbedder fields (108-col format,
    NO extra 3 cols, NO 0.015 cap, NO ad-hoc gates or MC).
  - Both `host.template_embedder` (frozen, no_grad) and `self.rna_template_embedder` (trainable, grad_on)
    read the EXACT SAME `z_before_tpl`, add their deltas into `z_cur`, and feed `host.msa_module` -> 48 Pairformer blocks!
  - Preserves T001 MSAStack eval-inplace fix (`.train()` ONLY on unfrozen modules) and dynamic `msa_max_size` pre-hook!
"""
from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

T002_DIR = Path(__file__).resolve().parent
if str(T002_DIR) not in sys.path:
    sys.path.insert(0, str(T002_DIR))

from t002_rna_template import NativeRNATemplateEmbedder  # noqa: E402


def _tensor_digest(mapping: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _msa_dynamic_max_size_pre_hook(module: nn.Module, args: Tuple[Any, ...]) -> None:
    if args and torch.is_tensor(args[0]) and args[0].ndim >= 3:
        module.msa_max_size = int(args[0].shape[-3])


class T002Model(nn.Module):
    """Unified Scheme-B Unfrozen Protenix V1-0630 + Native Independent RNA TemplateEmbedder Deep Copy."""

    UNFROZEN_HOST_PREFIXES = (
        "msa_module.",
        "pairformer_stack.",
        "diffusion_module.",
    )
    EXPLICITLY_FROZEN_SUBSTRINGS = (
        "diffusion_conditioning.fourier_embedding.",
    )

    def __init__(
        self,
        host: nn.Module,
        *,
        init_zero_u: bool = False,
        init_seed: int = 20261227,
    ) -> None:
        super().__init__()
        self.host = host
        self.c_z = int(host.c_z)
        self.init_zero_u = bool(init_zero_u)
        self.init_seed = int(init_seed)

        # 1. Configure exact Scheme-B unfrozen vs frozen host parameter masks
        for p in self.host.parameters():
            p.requires_grad_(False)

        self.unfrozen_host_names: List[str] = []
        self.frozen_host_names: List[str] = []
        for name, p in self.host.named_parameters():
            is_unfrozen = any(name.startswith(pref) for pref in self.UNFROZEN_HOST_PREFIXES)
            if any(sub in name for sub in self.EXPLICITLY_FROZEN_SUBSTRINGS):
                is_unfrozen = False
            p.requires_grad_(is_unfrozen)
            if is_unfrozen:
                self.unfrozen_host_names.append(name)
            else:
                self.frozen_host_names.append(name)

        # Verify host.template_embedder is 100% FROZEN!
        assert not any(p.requires_grad for p in self.host.template_embedder.parameters()), (
            "host.template_embedder MUST remain 100% frozen!"
        )

        # Snapshot frozen host tensors & buffers for immutable integrity verification!
        self._frozen_tensors: Dict[str, torch.Tensor] = {}
        for name, p in self.host.named_parameters():
            if not p.requires_grad:
                self._frozen_tensors[f"param:{name}"] = p
        for name, b in self.host.named_buffers():
            self._frozen_tensors[f"buf:{name}"] = b
        self.frozen_sha256 = _tensor_digest(self._frozen_tensors)

        # 2. Register MSAStack forward pre-hooks to avoid static 16,384-row DDP padding!
        from protenix.model.modules.pairformer import MSAStack

        self._msa_hook_handles = []
        self.n_msa_stacks_hooked = 0
        for mod in self.host.msa_module.modules():
            if isinstance(mod, MSAStack):
                self._msa_hook_handles.append(mod.register_forward_pre_hook(_msa_dynamic_max_size_pre_hook))
                self.n_msa_stacks_hooked += 1
        assert self.n_msa_stacks_hooked > 0, "Failed to locate MSAStack modules!"

        # 3. Independent trainable deep copy of native TemplateEmbedder for RNA ONLY!
        dev = next(self.host.parameters()).device
        self.rna_template_embedder = NativeRNATemplateEmbedder(self.host.template_embedder).to(dev)
        if self.init_zero_u:
            with torch.no_grad():
                self.rna_template_embedder.embedder.linear_no_bias_u.weight.zero_()

        self.rna_tpl_param_names: List[str] = []
        for n, p in self.named_parameters():
            if n.startswith("rna_template_embedder."):
                p.requires_grad_(True)
                self.rna_tpl_param_names.append(n)
        assert len(self.rna_tpl_param_names) > 0

        # Canonical trainable parameter registry
        self.trainable_name_set = set(f"host.{n}" for n in self.unfrozen_host_names) | set(self.rna_tpl_param_names)
        actual_req = {n for n, p in self.named_parameters() if p.requires_grad}
        assert actual_req == self.trainable_name_set, (
            f"Trainable scope mismatch: diff={actual_req ^ self.trainable_name_set}"
        )
        self.set_eval_mode()

    def set_train_mode(self) -> None:
        """host.eval() base + .train() ONLY on unfrozen modules (keeps host.template_embedder in eval!)."""
        self.eval()
        self.host.msa_module.train()
        self.host.pairformer_stack.train()
        self.host.diffusion_module.train()
        self.rna_template_embedder.train()

    def set_eval_mode(self) -> None:
        self.eval()

    def verify_frozen_intact(self) -> bool:
        for name, p in self.host.named_parameters():
            if name in self.frozen_host_names and p.requires_grad:
                raise RuntimeError(f"Frozen host parameter gained requires_grad: {name}")
        cur = _tensor_digest(self._frozen_tensors)
        if cur != self.frozen_sha256:
            raise RuntimeError(f"Frozen host bytes drifted: {cur} != {self.frozen_sha256}")
        return True

    def checkpoint_diagnostics(self) -> Dict[str, Any]:
        dm = self.host.diffusion_module
        return {
            "init_zero_u": self.init_zero_u,
            "n_msa_stacks_hooked": self.n_msa_stacks_hooked,
            "diff_fine_grained": getattr(dm, "use_fine_grained_checkpoint", None),
            "n_trainable_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad),
            "n_trainable_rna_tpl_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("rna_template_embedder.") and p.requires_grad),
            "n_frozen_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and (not p.requires_grad)),
            "frozen_sha256": self.frozen_sha256,
        }

    def trainable_param_groups(self, lr_host: float, lr_tpl: float, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
        host_ps = [p for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad]
        tpl_ps = [p for n, p in self.named_parameters() if n.startswith("rna_template_embedder.") and p.requires_grad]
        return [
            {"name": "host", "params": host_ps, "lr": float(lr_host), "weight_decay": float(weight_decay)},
            {"name": "rna_tpl", "params": tpl_ps, "lr": float(lr_tpl), "weight_decay": float(weight_decay)},
        ]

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

    def forward_trunk(
        self,
        ifd: Dict[str, Any],
        *,
        n_cycle: int,
        train_grad: bool,
        use_bf16_trunk: bool,
        msa_tape: Optional[Any] = None,
        chunk_size: Optional[int] = None,
        record_tpl_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared trunk forward: protein & RNA TemplateEmbedders share `z_before_tpl`, then MSA -> 48 Pairformer."""
        from protenix.model.utils import checkpoint_blocks

        host = self.host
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

        prep_blocks = host.pairformer_stack._prep_blocks(
            pair_mask=None,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            inplace_safe=False,
            chunk_size=chunk_size,
        )

        for c in range(int(n_cycle)):
            is_last = c == int(n_cycle) - 1
            grad_on = bool(train_grad and is_last)
            # Frozen cycle-add & native protein template_embedder run under no_grad on z_before_tpl
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    z_before_tpl = z_init + host.linear_no_bias_z_cycle(host.layernorm_z_cycle(z))
                    delta_prot = (
                        host.template_embedder(
                            ifd,
                            z_before_tpl,
                            triangle_multiplicative="torch",
                            triangle_attention="torch",
                            inplace_safe=False,
                            chunk_size=chunk_size,
                        )
                        if host.template_embedder.n_blocks > 0
                        else 0
                    )
                    s_cur = s_init + host.linear_no_bias_s(host.layernorm_s(s))

            # Unfrozen RNA TemplateEmbedder (reading same z_before_tpl!) + MSA + 48 Pairformer
            with torch.set_grad_enabled(grad_on):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    delta_rna = self.rna_template_embedder(
                        ifd,
                        z_before_tpl,
                        triangle_attention="torch",
                        triangle_multiplicative="torch",
                        chunk_size=chunk_size,
                        record_stats=bool(record_tpl_stats and is_last),
                    )
                    z_cur = z_before_tpl + delta_prot
                    if delta_rna is not None:
                        z_cur = (z_cur.float() + delta_rna.float()).to(z_cur.dtype)

                    msa_ctx = msa_tape.intercept_cycle(c) if msa_tape is not None else contextlib.nullcontext()
                    with msa_ctx:
                        z_cur = host.msa_module(
                            ifd,
                            z_cur,
                            s_inputs,
                            pair_mask=None,
                            triangle_multiplicative="torch",
                            triangle_attention="torch",
                            inplace_safe=False,
                            chunk_size=chunk_size,
                        )

                    for g_idx in range(12):
                        b_start = g_idx * 4
                        if grad_on:
                            s_cur, z_cur = checkpoint_blocks(
                                prep_blocks[b_start : b_start + 4],
                                args=(s_cur, z_cur),
                                blocks_per_ckpt=2,
                            )
                        else:
                            for blk in prep_blocks[b_start : b_start + 4]:
                                s_cur, z_cur = blk(s_cur, z_cur)
                    s, z = s_cur, z_cur

        return s_inputs.float(), s.float(), z.float()

    def save_checkpoint(
        self,
        path: Path,
        *,
        step: int,
        ema: Dict[str, torch.Tensor],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
        ema_only: bool = False,
    ) -> None:
        self.verify_frozen_intact()
        if set(ema.keys()) != self.trainable_name_set:
            raise ValueError("EMA key set mismatch with trainable_name_set!")
        payload: Dict[str, Any] = {
            "version": "t002_native_rna_tpl_v1",
            "step": int(step),
            "init_zero_u": self.init_zero_u,
            "init_seed": self.init_seed,
            "frozen_sha256": self.frozen_sha256,
            "ema_only": bool(ema_only),
            "ema": {k: v.detach().cpu() for k, v in ema.items()},
            "extra": extra or {},
        }
        if not ema_only:
            payload["live"] = {k: v.detach().cpu() for k, v in self.trainable_state_dict().items()}
            if optimizer is not None:
                payload["optimizer"] = optimizer.state_dict()
            if scheduler is not None:
                payload["scheduler"] = scheduler.state_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
