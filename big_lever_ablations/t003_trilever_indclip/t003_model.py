#!/usr/bin/env python3
"""T003 Unified Tri-Lever High-Capacity Model Container (`T003-2Lever-ZG` vs `T003-3Lever-FG`).

Combines ALL proven big levers on Protenix V1-0630 (`protenix_base_20250630_v1.0.0`):
  1. Unfrozen 353.66M host (`msa_module` + 48 `pairformer_stack` blocks + `diffusion_module` with
     `fourier_embedding.{w,b}` fixed; `host.template_embedder`, `distogram_head`, `confidence_head`,
     `input_embedder`, etc. 100% FROZEN & SHA-256 verified!), warm-started from certified
     `T002-ZeroGeom@1000` EMA host weights (0 excluded-73, 0 RFM, 0 RNA template geometry).
  2. Clean Multi-Chain `RFMcoFold-250630` 2D branch (`a` + `OmniV2MSAMultiDepthAdapter` + 2-block
     `PreDiffusionRNAPairRefiner`), strictly bypassing BOTH Adapter & PreDiff when `has_2d == False`.
  3. Independent deep copy `NativeRNATemplateEmbedder` (`0.42M`, `linear_no_bias_u` zero-init for
     zero step-0 shock) reading shared `z_before_tpl` alongside frozen `host.template_embedder`.
  4. Independent per-group optimizer & gradient clipping (`host`, `new_2d`, `rna_tpl`) fixing the
     T001/T002 merged-clip amplitude starvation!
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
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
for _p in (str(T002_DIR), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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


class T003Model(nn.Module):
    """Unified 4-Lever Protenix V1-0630 Model: Unfrozen Host + Official RNA MSA + Clean Multi-Chain RFM 2D + Native RNA Template."""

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
        init_zero_u: bool = True,
        prediff_blocks: int = 2,
        init_seed: int = 20261228,
    ) -> None:
        super().__init__()
        self.host = host
        self.c_z = int(host.c_z)
        self.init_zero_u = bool(init_zero_u)
        self.prediff_blocks = int(prediff_blocks)
        self.init_seed = int(init_seed)

        # 1. Exact Scheme-B unfrozen vs frozen host parameter masks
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

        assert not any(p.requires_grad for p in self.host.template_embedder.parameters()), (
            "host.template_embedder MUST remain 100% frozen!"
        )

        # Snapshot frozen host tensors & buffers for immutable integrity verification
        self._frozen_tensors: Dict[str, torch.Tensor] = {}
        for name, p in self.host.named_parameters():
            if not p.requires_grad:
                self._frozen_tensors[f"param:{name}"] = p
        for name, b in self.host.named_buffers():
            self._frozen_tensors[f"buf:{name}"] = b
        self.frozen_sha256 = _tensor_digest(self._frozen_tensors)

        # 2. Dynamic MSAStack pre-hook avoiding static 16,384-row DDP padding
        from protenix.model.modules.pairformer import MSAStack

        self._msa_hook_handles = []
        self.n_msa_stacks_hooked = 0
        for mod in self.host.msa_module.modules():
            if isinstance(mod, MSAStack):
                self._msa_hook_handles.append(mod.register_forward_pre_hook(_msa_dynamic_max_size_pre_hook))
                self.n_msa_stacks_hooked += 1
        assert self.n_msa_stacks_hooked > 0

        dev = next(self.host.parameters()).device

        # 3. Clean Multi-Chain RFMcoFold 2D branch (`a` + `adapter` + `prediff`)
        from omniv22_diffusion_modules import PreDiffusionRNAPairRefiner
        from stage1f_omniv2_msa_train import OmniV2MSAMultiDepthAdapter

        self.a = nn.Parameter(torch.zeros((), dtype=torch.float32, device=dev))
        self.adapter = OmniV2MSAMultiDepthAdapter(c_z=self.c_z, d_rfm=64, init_seed=init_seed).to(dev)
        self.prediff = PreDiffusionRNAPairRefiner(
            c_z=self.c_z, d_rfm=64, n_blocks=self.prediff_blocks, c_hidden=64, init_seed=init_seed
        ).to(dev)

        # 4. Independent trainable deep copy of native TemplateEmbedder for RNA ONLY!
        self.rna_template_embedder = NativeRNATemplateEmbedder(self.host.template_embedder).to(dev)
        if self.init_zero_u:
            with torch.no_grad():
                self.rna_template_embedder.embedder.linear_no_bias_u.weight.zero_()

        self.new_2d_param_names: List[str] = []
        self.rna_tpl_param_names: List[str] = []
        for n, p in self.named_parameters():
            if n.startswith("host."):
                continue
            p.requires_grad_(True)
            if n.startswith("rna_template_embedder."):
                self.rna_tpl_param_names.append(n)
            else:
                self.new_2d_param_names.append(n)

        assert len(self.new_2d_param_names) > 0 and len(self.rna_tpl_param_names) > 0
        self.trainable_name_set = (
            set(f"host.{n}" for n in self.unfrozen_host_names)
            | set(self.new_2d_param_names)
            | set(self.rna_tpl_param_names)
        )
        actual_req = {n for n, p in self.named_parameters() if p.requires_grad}
        assert actual_req == self.trainable_name_set, (
            f"Trainable scope mismatch: diff={actual_req ^ self.trainable_name_set}"
        )
        self.set_eval_mode()

    def load_warmstart_host_from_t002(self, ckpt_path: Path) -> Dict[str, Any]:
        """Warm-start ONLY unfrozen `host.*` weights from certified `T002-ZeroGeom@1000` EMA checkpoint."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["frozen_sha256"] == self.frozen_sha256, (
            f"Warmstart frozen_sha256 mismatch: {ck['frozen_sha256']} != {self.frozen_sha256}"
        )
        ext = ck.get("extra", {})
        assert bool(ext.get("zero_geom", False)) is True, (
            f"Warmstart MUST come from ZeroGeom checkpoint (got arm={ext.get('arm')}, zero_geom={ext.get('zero_geom')})!"
        )
        ema_sd = ck["ema"]
        pmap = dict(self.named_parameters())
        loaded = 0
        with torch.no_grad():
            for name in self.unfrozen_host_names:
                fk = f"host.{name}"
                assert fk in ema_sd, f"Missing {fk} in warmstart checkpoint!"
                pmap[fk].copy_(ema_sd[fk].to(device=pmap[fk].device, dtype=pmap[fk].dtype))
                loaded += 1
        self.verify_frozen_intact()
        return {
            "warmstart_ckpt": str(ckpt_path),
            "warmstart_step": int(ck["step"]),
            "warmstart_arm": str(ext.get("arm", "")),
            "n_host_tensors_loaded": loaded,
        }

    def set_train_mode(self) -> None:
        self.eval()
        self.host.msa_module.train()
        self.host.pairformer_stack.train()
        self.host.diffusion_module.train()
        self.adapter.train()
        self.prediff.train()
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
        return {
            "init_zero_u": self.init_zero_u,
            "prediff_blocks": self.prediff_blocks,
            "n_msa_stacks_hooked": self.n_msa_stacks_hooked,
            "n_trainable_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad),
            "n_trainable_new_2d_params": sum(p.numel() for n, p in self.named_parameters() if n in self.new_2d_param_names),
            "n_trainable_rna_tpl_params": sum(p.numel() for n, p in self.named_parameters() if n in self.rna_tpl_param_names),
            "n_frozen_host_params": sum(p.numel() for n, p in self.named_parameters() if n.startswith("host.") and (not p.requires_grad)),
            "frozen_sha256": self.frozen_sha256,
        }

    def trainable_param_groups(
        self,
        *,
        lr_host: float,
        lr_2d: float,
        lr_tpl_body: float,
        lr_tpl_u: float,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, Any]]:
        host_ps = [p for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad]
        rfm_ps = [p for n, p in self.named_parameters() if n in self.new_2d_param_names]
        tpl_u_ps = [p for n, p in self.named_parameters() if n == "rna_template_embedder.embedder.linear_no_bias_u.weight"]
        tpl_body_ps = [
            p for n, p in self.named_parameters()
            if n in self.rna_tpl_param_names and n != "rna_template_embedder.embedder.linear_no_bias_u.weight"
        ]
        assert len(tpl_u_ps) == 1 and (len(tpl_body_ps) + 1) == len(self.rna_tpl_param_names)
        return [
            {"name": "host", "params": host_ps, "lr": float(lr_host), "weight_decay": float(weight_decay)},
            {"name": "new_2d", "params": rfm_ps, "lr": float(lr_2d), "weight_decay": float(weight_decay)},
            {"name": "rna_tpl_body", "params": tpl_body_ps, "lr": float(lr_tpl_body), "weight_decay": float(weight_decay)},
            {"name": "rna_tpl_u", "params": tpl_u_ps, "lr": float(lr_tpl_u), "weight_decay": 0.0},
        ]

    def clip_groups_independently(self, max_norm: float = 1.0) -> Dict[str, float]:
        """Independent per-branch gradient clipping fixing T001/T002 merged-clip amplitude starvation!"""
        host_ps = [p for n, p in self.named_parameters() if n.startswith("host.") and p.requires_grad]
        rfm_ps = [p for n, p in self.named_parameters() if n in self.new_2d_param_names]
        tpl_ps = [p for n, p in self.named_parameters() if n in self.rna_tpl_param_names]
        gn_host = float(torch.nn.utils.clip_grad_norm_(host_ps, max_norm, error_if_nonfinite=True).item())
        gn_2d = float(torch.nn.utils.clip_grad_norm_(rfm_ps, max_norm, error_if_nonfinite=True).item())
        gn_tpl = float(torch.nn.utils.clip_grad_norm_(tpl_ps, max_norm, error_if_nonfinite=True).item())
        return {
            "host_total": round(gn_host, 5),
            "new_2d": round(gn_2d, 5),
            "rna_tpl": round(gn_tpl, 5),
        }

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

    def gate(self, has_protein_context: bool) -> torch.Tensor:
        return self.a.sigmoid() if has_protein_context else self.a.new_ones(())

    def encode_2d(
        self,
        rna_tok: torch.Tensor,
        chain: torch.Tensor,
        *,
        has_protein_context: bool,
        cond: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Encode clean multi-chain RFM 2D prior. Strictly bypasses BOTH Adapter & PreDiff when inactive!"""
        g = self.gate(has_protein_context)
        if cond is None or (not bool(cond.get("rna_2d_available", False))):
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
        record_tpl_stats: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared trunk forward: shared `z_before_tpl` -> (Protein Tpl + Native RNA Tpl) -> MSA -> 48 Pairformer + RFM 2D Adapter."""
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
        has_2d = bool(ctx.get("has_2d", False))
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
        if not bool(ctx.get("has_2d", False)):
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
            "version": "t003_trilever_indclip_v1",
            "step": int(step),
            "init_zero_u": self.init_zero_u,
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
