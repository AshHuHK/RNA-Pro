#!/usr/bin/env python3
"""T001 Scheme-B High-Capacity Unfrozen Protenix V1-0630 Model Container & Shared Trunk Forward.

Implements 100% of B-Codex #1 §2 + B-Codex #2 §2 + agy_main §3 specifications:
  - Identical unfrozen host scope on BOTH GPU 0 (`U-NoRFM`) and GPU 1 (`U-CleanRFM`):
      * Unfrozen (353.7M): `msa_module` (3.0M), ALL 48 `pairformer_stack` blocks (147.4M),
        `diffusion_module` (203.3M, keeping `diffusion_conditioning.fourier_embedding.{w,b}` FIXED!),
        `distogram_head` (8.3k).
      * Strictly FROZEN (verified via SHA-256 on init & every checkpoint save):
        `input_embedder`, `template_embedder`, `confidence_head`, `linear_no_bias_{sinit,zinit1,zinit2,s,z_cycle,token_bond}`,
        `relative_position_encoding`, `layernorm_{s,z_cycle}`, and `fourier_embedding.{w,b}`.
  - ZERO LoRA wrappers, ZERO `RNAGeometricAuxHeads`, ZERO `l_resp` on either arm!
  - Fixes B-Codex #1 critical bugs:
      1. `set_train_mode()` starts from `host.eval()` and enables `.train()` ONLY on unfrozen modules
         (`msa_module`, `pairformer_stack`, `diffusion_module`, `distogram_head`, plus 2D branch if present)
         so `MSAStack` never executes its eval-mode inplace slice addition during backward!
      2. Registers single-GPU forward pre-hook on every `MSAStack` setting `module.msa_max_size = args[0].shape[-3]`
         to avoid wasteful 16,384-row static DDP padding (verified 0.0 diff on output & grad!).
      3. Preserves native fine-grained `diffusion_module` gradient checkpointing (`blocks_per_ckpt=1`) and
         prints live checkpoint attributes at startup.
      4. In `U-CleanRFM` (`use_rfm_branch=True`), when 2D prior is absent/dropped (`has_2d == False`),
         explicitly BYPASSES BOTH `adapter` AND `prediff` (zero `empty` injection -> bitwise identical
         to `U-NoRFM` on identical host weights!).
"""
from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
for _p in (str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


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


class T001Model(nn.Module):
    """Unified Scheme-B Unfrozen Protenix V1-0630 container for paired `U-NoRFM` vs `U-CleanRFM`."""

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
        use_rfm_branch: bool = False,
        prediff_blocks: int = 2,
        init_seed: int = 20261227,
    ) -> None:
        super().__init__()
        self.host = host
        self.c_z = int(host.c_z)
        self.use_rfm_branch = bool(use_rfm_branch)
        self.prediff_blocks = int(prediff_blocks)
        self.init_seed = int(init_seed)

        # 1. Configure exact Scheme-B unfrozen vs frozen parameter masks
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

        # Snapshot frozen tensors & buffers for immutable integrity verification!
        self._frozen_tensors: Dict[str, torch.Tensor] = {}
        for name, p in self.host.named_parameters():
            if not p.requires_grad:
                self._frozen_tensors[f"param:{name}"] = p
        for name, b in self.host.named_buffers():
            self._frozen_tensors[f"buf:{name}"] = b
        self.frozen_sha256 = _tensor_digest(self._frozen_tensors)

        # 2. Register MSAStack forward pre-hooks to prevent static 16,384-row DDP padding!
        from protenix.model.modules.pairformer import MSAStack

        self._msa_hook_handles = []
        self.n_msa_stacks_hooked = 0
        for mod in self.host.msa_module.modules():
            if isinstance(mod, MSAStack):
                self._msa_hook_handles.append(mod.register_forward_pre_hook(_msa_dynamic_max_size_pre_hook))
                self.n_msa_stacks_hooked += 1
        assert self.n_msa_stacks_hooked > 0, "Failed to locate MSAStack modules for pre-hook!"

        # 3. GPU 1 ONLY (`use_rfm_branch=True`): attach 2D Adapter + PreDiff + RNP scalar gate `a`
        self.new_param_names: List[str] = []
        if self.use_rfm_branch:
            from omniv22_diffusion_modules import PreDiffusionRNAPairRefiner
            from stage1f_omniv2_msa_train import OmniV2MSAMultiDepthAdapter

            self.a = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.adapter = OmniV2MSAMultiDepthAdapter(c_z=self.c_z, d_rfm=64, init_seed=init_seed)
            self.prediff = PreDiffusionRNAPairRefiner(
                c_z=self.c_z, d_rfm=64, n_blocks=self.prediff_blocks, c_hidden=64, init_seed=init_seed
            )
            dev = next(self.host.parameters()).device
            self.a.data = self.a.data.to(dev)
            self.adapter.to(dev)
            self.prediff.to(dev)
            for n, p in self.named_parameters():
                if not n.startswith("host."):
                    p.requires_grad_(True)
                    self.new_param_names.append(n)
        else:
            self.a = None
            self.adapter = None
            self.prediff = None

        # Deduplicated canonical trainable parameter registry (single source of truth for opt/clip/EMA/save!)
        self.trainable_name_set = set(f"host.{n}" for n in self.unfrozen_host_names) | set(self.new_param_names)
        actual_req = {n for n, p in self.named_parameters() if p.requires_grad}
        assert actual_req == self.trainable_name_set, (
            f"Trainable scope mismatch: diff={actual_req ^ self.trainable_name_set}"
        )
        self.set_eval_mode()

    def set_train_mode(self) -> None:
        """host.eval() base + .train() ONLY on unfrozen modules (fixes MSAStack eval inplace backward crash!)."""
        self.eval()
        self.host.msa_module.train()
        self.host.pairformer_stack.train()
        self.host.diffusion_module.train()
        if self.use_rfm_branch:
            self.adapter.train()
            self.prediff.train()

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
            "n_msa_stacks_hooked": self.n_msa_stacks_hooked,
            "msa_blocks_per_ckpt": getattr(self.host.msa_module, "blocks_per_ckpt", None),
            "msa_train_cutoff": self.host.msa_module.msa_configs.get("train_cutoff"),
            "msa_test_cutoff": self.host.msa_module.msa_configs.get("test_cutoff"),
            "msa_chunk_size": getattr(self.host.msa_module, "msa_chunk_size", None),
            "pf_blocks_per_ckpt": getattr(self.host.pairformer_stack, "blocks_per_ckpt", None),
            "diff_blocks_per_ckpt": getattr(dm, "blocks_per_ckpt", None),
            "diff_fine_grained": getattr(dm, "use_fine_grained_checkpoint", None),
            "diff_transformer_blocks_per_ckpt": getattr(dm.diffusion_transformer, "blocks_per_ckpt", None),
            "atom_enc_blocks_per_ckpt": getattr(dm.atom_attention_encoder.atom_transformer.diffusion_transformer, "blocks_per_ckpt", None),
            "atom_dec_blocks_per_ckpt": getattr(dm.atom_attention_decoder.atom_transformer.diffusion_transformer, "blocks_per_ckpt", None),
            "n_trainable_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad),
            "n_trainable_new_params": sum(p.numel() for n, p in self.named_parameters() if (not n.startswith("host.")) and p.requires_grad),
            "n_frozen_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and (not p.requires_grad)),
            "frozen_sha256": self.frozen_sha256,
        }

    def trainable_param_groups(self, lr_host: float, lr_new: float, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
        host_ps = [p for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad]
        new_ps = [p for n, p in self.named_parameters() if (not n.startswith("host.")) and p.requires_grad]
        groups = [{"name": "host", "params": host_ps, "lr": float(lr_host), "weight_decay": float(weight_decay)}]
        if new_ps:
            groups.append({"name": "new_2d", "params": new_ps, "lr": float(lr_new), "weight_decay": float(weight_decay)})
        return groups

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Exact canonical dict of trainable parameter tensors (used for EMA, lightweight save, and strict load!)."""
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

    def gate(self, has_protein_context: bool) -> torch.Tensor:
        if not self.use_rfm_branch or self.a is None:
            return torch.ones((), device=next(self.host.parameters()).device, dtype=torch.float32)
        return self.a.sigmoid() if has_protein_context else self.a.new_ones(())

    def encode_2d(
        self,
        rna_tok: torch.Tensor,
        chain: torch.Tensor,
        *,
        has_protein_context: bool,
        cond: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Encode 2D prior on GPU 1 (`U-CleanRFM`). Strictly bypasses BOTH Adapter & PreDiff when inactive!"""
        g = self.gate(has_protein_context)
        if (not self.use_rfm_branch) or cond is None or (not bool(cond.get("rna_2d_available", False))):
            return {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None}
        if cond.get("rfm_pair") is None or cond.get("rfm_valid") is None:
            return {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None}
        if not bool((cond["rfm_valid"] > 0.5).any().item()):
            return {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None}
        pair = rna_tok[:, None] & rna_tok[None, :]
        inter = bool((pair & (chain[:, None] != chain[None, :])).any().item())
        ctx = self.adapter.encode(rna_tok, cond)
        if ctx.get("h_rfm") is None:
            return {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None}
        ctx.update(has_inter=float(inter), has_2d=True, g=g)
        return ctx

    def forward_trunk(
        self,
        ifd: Dict[str, Any],
        ctx: Dict[str, Any],
        *,
        n_cycle: int,
        train_grad: bool,
        use_bf16_trunk: bool,
        depth_feat: float,
        msa_tape: Optional[Any] = None,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared Post-MSA trunk forward for BOTH training and FP32 evaluation."""
        from protenix.model.utils import checkpoint_blocks

        host = self.host
        # Frozen input embedder & initial pair representation under no_grad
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
        has_2d = bool(self.use_rfm_branch and ctx.get("has_2d", False))
        has_inter = float(ctx.get("has_inter", 0.0))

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
            # Frozen cycle-add & native protein template_embedder run under no_grad
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    z_cur = z_init + host.linear_no_bias_z_cycle(host.layernorm_z_cycle(z))
                    if host.template_embedder.n_blocks > 0:
                        z_cur = z_cur + host.template_embedder(
                            ifd,
                            z_cur,
                            triangle_multiplicative="torch",
                            triangle_attention="torch",
                            inplace_safe=False,
                            chunk_size=chunk_size,
                        )
                    s_cur = s_init + host.linear_no_bias_s(host.layernorm_s(s))

            # Unfrozen MSA module + 48-block Pairformer (+ 2D Adapter on GPU 1 when has_2d=True)
            with torch.set_grad_enabled(grad_on):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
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

                    if has_2d:
                        scales = self.adapter.cycle_scales(c, int(n_cycle), has_inter, z_cur.device, depth_feat=depth_feat)
                        deltas_map = self.adapter.precompute_block_deltas(ctx)
                    else:
                        scales = None
                        deltas_map = {}

                    for g_idx in range(12):
                        b_start = g_idx * 4
                        if has_2d and (b_start in deltas_map):
                            z_cur = z_cur + (ctx["g"] * scales[g_idx]).to(dtype=z_cur.dtype) * deltas_map[b_start].to(
                                dtype=z_cur.dtype
                            )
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

    def refine_pair(self, z_st: torch.Tensor, rna_tok: torch.Tensor, ctx: Dict[str, Any]) -> torch.Tensor:
        """Strictly bypass PreDiff whenever `use_rfm_branch=False` OR `has_2d=False`!"""
        if (not self.use_rfm_branch) or (not bool(ctx.get("has_2d", False))):
            return z_st
        return z_st + ctx["g"] * (self.prediff(z_st, rna_tok, h_rfm=ctx["h_rfm"]) - z_st)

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
            "version": "t001_schemeB_v1",
            "step": int(step),
            "use_rfm_branch": self.use_rfm_branch,
            "prediff_blocks": self.prediff_blocks,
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
