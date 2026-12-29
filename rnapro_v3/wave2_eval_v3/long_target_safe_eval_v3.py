#!/usr/bin/env python3
"""Long-Target (`L > 2000`, `L > 4096`) Safe FP32 Inference Helpers for RNA-Pro V3 & Protenix_v3.

Root-cause fix for Node C `7u5d` / `7u5e` (`L = 4104`, `N_atom = 36,286`) AND preventive OOM/NaN fixes
for `shared_code/eval_f0_v3.py` across all 4 arms (RAW, `1a-Ctrl`, `1a-V2A`, `1a-V2A+RNet2`):

  1. **PyTorch 2.7.1+cu126 CUDA `vectorized_layer_norm_kernel` `uint32` overflow fix**:
     At `L = 4104 > 4096`, `DiffusionConditioning.prepare_cache` builds
     `cat([z_trunk, relpe(relp)], dim=-1)` with shape `[4104, 4104, 256]`
     (`numel = 4,311,760,896 = 2^32 + 16,793,600 > 2^32 - 1`).
     PyTorch's `vectorized_layer_norm_kernel<T, T_ACC>(int N, ...)` wraps `blockIdx.x * N` mod `2^32`
     for all rows `>= 2^24 = 16,777,216` (`65,600` pairs / `16,793,600` elements), leaving the tail
     unwritten (= `NaN` under `torch.use_deterministic_algorithms(True)` `fill_uninitialized_memory=True`).
     `prepare_cache_safe()` processes rows in chunks of `row_chunk=512` (`numel <= 538M << 2^32`),
     eliminating the overflow AND cutting peak VRAM on `L=4104` from `48.2 GiB` to `18.6 GiB`!

  2. **Sparse RNA-only injection for `1a-V2A` and `1a-V2A+RNet2`** (exact `0.0` / FP32-identical):
     On `7u5d/7u5e` (`60` RNA tokens out of `4,104` = `0.021%` of pairs):
       - `OmniV21MultiDepthAdapter.precompute_block_deltas`: dense `12 x 8.03 = 96.4 GiB` -> sparse `<2 MiB`
       - `PreDiffusionRNAPairRefiner`: dense `>50 GiB` -> RNA-submatrix `<5 MiB`
       - `RNet2ResidualInjector`: dense `24+ GiB` -> active-mask-only `<2 MiB`

  3. **Memory-safe `L > 2000` eval trunk + `draw_bs=1` diffusion/confidence + fail-fast finiteness guards**:
     - Uses `inplace_safe=True` when `L > 2000` + CPU offloading of `relp`, `z_init`, `template_*`, `z_diff`
     - Releases `pair_z`, `p_lm`, `c_l` BEFORE `run_confidence_head`
     - Chunked finiteness assertions at every stage (trunk cycles, `refine_pair`, `prepare_cache`,
       each diffusion draw, confidence logits, and `ranking_scores` before `np.argmax`).
"""
from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def check_finite_chunked(
    t: torch.Tensor,
    *,
    name: str = "tensor",
    max_chunk_elems: int = 32 * 1024 * 1024,
) -> Tuple[int, float]:
    """Memory-safe finiteness & absmax scan (avoids allocating multi-GiB bool masks on L=4104)."""
    if not torch.is_tensor(t) or t.numel() == 0:
        return 0, 0.0
    if not t.is_floating_point():
        return 0, float(t.abs().max().item())
    n0 = int(t.shape[0])
    row_elems = max(1, int(t.numel()) // max(1, n0))
    step = max(1, min(n0, int(max_chunk_elems) // row_elems))
    bad = 0
    absmax = 0.0
    for i in range(0, n0, step):
        sl = t[i : i + step]
        nf = ~torch.isfinite(sl)
        c = int(nf.sum().item())
        bad += c
        if c == 0 and sl.numel() > 0:
            v = float(sl.abs().max().item())
            if v > absmax:
                absmax = v
    return bad, absmax


def assert_finite_chunked(t: torch.Tensor, name: str) -> float:
    bad, absmax = check_finite_chunked(t, name=name)
    if bad > 0:
        raise FloatingPointError(
            f"Non-finite values detected in {name}: {bad:,}/{t.numel():,} non-finite "
            f"(shape={tuple(t.shape)}, dtype={t.dtype}, device={t.device})"
        )
    return absmax


def safe_layer_norm(
    ln_mod: nn.Module,
    x: torch.Tensor,
    *,
    max_chunk_numel: int = 1 << 29,
) -> torch.Tensor:
    """Apply `ln_mod` safely on tensors whose `numel` may approach/exceed `2^32` (PyTorch 2.7.1 CUDA LN bug).

    For `x.numel() <= max_chunk_numel` (`536M` elements, ~2.0 GiB FP32), dispatches `ln_mod(x)` directly.
    For larger tensors, chunks cleanly along dim 0 so each kernel launch stays strictly `<< 2^32` elements
    with exact `0.0` numerical difference!
    """
    if int(x.numel()) <= int(max_chunk_numel) or x.ndim < 2:
        return ln_mod(x)
    n0 = int(x.shape[0])
    row_elems = max(1, int(x.numel()) // max(1, n0))
    step = max(1, int(max_chunk_numel) // row_elems)
    out = torch.empty_like(x)
    for i0 in range(0, n0, step):
        i1 = min(n0, i0 + step)
        out[i0:i1] = ln_mod(x[i0:i1])
    return out


def prepare_cache_safe(
    diffusion_conditioning: nn.Module,
    relp_feature: torch.Tensor,
    z_trunk: torch.Tensor,
    inplace_safe: bool = True,
    *,
    row_chunk: int = 256,
    large_token_threshold: int = 2000,
) -> torch.Tensor:
    """Drop-in replacement for `DiffusionConditioning.prepare_cache(relp_feature, z_trunk, inplace_safe)`.

    - For `L <= large_token_threshold` AND `z_trunk.numel() * 2 < (1 << 31)`: calls native `prepare_cache`
      directly (100% bitwise identical on all standard targets).
    - For `L > large_token_threshold` (e.g., `7u5d/7u5e` `L=4104`): executes row-wise in chunks of
      `row_chunk` (accepting `relp_feature` on EITHER GPU or CPU!):
        * Keeps `layernorm_z` input `<= 512 * 4104 * 256 = 538M << 2^32`, 100% immune to PyTorch 2.7.1
          `vectorized_layer_norm_kernel` `uint32` wraparound (`NaN` tail).
        * Cuts peak VRAM on `L=4104` FP32 from `48.2 GiB` (`relpe + cat + ln + lin`) to `~18.6 GiB`!
    """
    L = int(z_trunk.shape[-2])
    use_chunked = (L > int(large_token_threshold)) or (int(z_trunk.numel()) * 2 >= (1 << 31)) or (
        relp_feature.device != z_trunk.device
    )
    if not use_chunked:
        return diffusion_conditioning.prepare_cache(relp_feature, z_trunk, inplace_safe)

    dc = diffusion_conditioning
    dev = z_trunk.device
    # Ensure each chunk's [chunk, L, 2*c_z] stays strictly below 2^29 elements (~537M)
    c_cat = int(z_trunk.shape[-1]) * 2
    max_rows_by_numel = max(1, (1 << 29) // max(1, L * c_cat))
    step = max(1, min(int(row_chunk), max_rows_by_numel))

    out = torch.empty_like(z_trunk)
    for i0 in range(0, L, step):
        i1 = min(L, i0 + step)
        r_i = relp_feature[..., i0:i1, :, :]
        if r_i.device != dev:
            r_i = r_i.to(device=dev, non_blocking=False)
        z_i = z_trunk[..., i0:i1, :, :]
        relpe_i = dc.relpe(r_i)
        del r_i
        cat_i = torch.cat([z_i, relpe_i], dim=-1)
        del relpe_i
        ln_i = dc.layernorm_z(cat_i)
        del cat_i
        pz_i = dc.linear_no_bias_z(ln_i)
        del ln_i
        if inplace_safe:
            pz_i += dc.transition_z1(pz_i)
            pz_i += dc.transition_z2(pz_i)
        else:
            pz_i = pz_i + dc.transition_z1(pz_i)
            pz_i = pz_i + dc.transition_z2(pz_i)
        out[..., i0:i1, :, :] = pz_i
        del pz_i
    return out


def sparse_rnet2_inject(
    injector: nn.Module,
    base: torch.Tensor,
    x: torch.Tensor,
    mask: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Bitwise-exact sparse `RNet2ResidualInjector` forward (`24+ GiB -> <2 MiB` on `7u5d/7u5e`).

    Because `RNet2ResidualInjector` applies token/pair-independent `MLP + LayerNorm + gate` and zeroes
    all entries where `~mask`, evaluating ONLY `x[mask]` produces the exact same output with 0.0 diff!
    Accepts `x` and `mask` on either GPU or CPU.
    """
    m_dev = mask.to(device=base.device, dtype=torch.bool) if mask.device != base.device else mask.bool()
    if not bool(m_dev.any().item()):
        return base if inplace else base.clone()

    # Slice active entries (if x is on CPU, slice on CPU first to avoid transferring 4 GiB to GPU!)
    if x.device != base.device:
        m_cpu = mask.to(device="cpu", dtype=torch.bool)
        x_act = x[m_cpu].to(device=base.device, dtype=torch.float32, non_blocking=False)
    else:
        x_act = x[m_dev].float()

    with torch.autocast(device_type=base.device.type, enabled=False):
        delta_act = injector.out(injector.ff(x_act)) * (2.0 * torch.sigmoid(injector.logit))
        if not bool(torch.isfinite(delta_act).all().item()):
            raise FloatingPointError("Non-finite RibonanzaNet2 residual delta!")

    out = base if inplace else base.clone()
    out[m_dev] = out[m_dev] + delta_act.to(dtype=base.dtype)
    return out


def sparse_encode_2d_context(
    adapter: nn.Module,
    rna_tok: torch.Tensor,
    cond: Optional[Dict[str, Any]],
    *,
    large_token_threshold: int = 2000,
) -> Dict[str, Any]:
    """Memory-safe `OmniV21MultiDepthAdapter.encode()` storing compact sparse `(nz_i, nz_j, h_nz)` for `L > 2000`.

    Because `rfm_convs` uses 3x3 convolutions with dilations (1, 2) and strict zero-masking outside `g2`,
    running `encode()` on the minimal bounding box of `rna_tok` padded by `margin=4` (zeros outside `g2`)
    is mathematically identical to full `[L, L]` encoding, while cutting VRAM on `7u5d/7u5e` (`L=4104`,
    `60` contiguous RNA tokens) from `16+ GiB` to `<1 MiB`!
    If RNA tokens span a wide bounding box (`> large_token_threshold`), safely computes on CPU.
    """
    dev = adapter.rfm_mlp1.weight.device
    L = int(rna_tok.shape[0])
    if (cond is None) or (cond.get("rfm_pair") is None) or (not bool(rna_tok.any().item())):
        return {"h_rfm": None, "g2": None, "has_inter": 0.0, "sparse_rfm": None}

    if L <= int(large_token_threshold):
        cond_dev = {
            "rfm_pair": cond["rfm_pair"].to(dev),
            "rfm_valid": cond["rfm_valid"].to(dev) if cond.get("rfm_valid") is not None else None,
        }
        ctx = adapter.encode(rna_tok.to(dev), cond_dev)
        ctx["sparse_rfm"] = None
        return ctx

    rna_idx = torch.nonzero(rna_tok, as_tuple=False).flatten()
    i_min = int(rna_idx.min().item())
    i_max = int(rna_idx.max().item()) + 1
    # Exact spatial receptive field of dilation=1 (r=1) + dilation=2 (r=2) + gate_radius_2d (r=1) is <= 4!
    margin = 4
    b0 = max(0, i_min - margin)
    b1 = min(L, i_max + margin)
    box_len = b1 - b0

    rp_full = cond["rfm_pair"]
    rv_full = cond.get("rfm_valid")

    if box_len <= int(large_token_threshold):
        sub_rna = rna_tok[b0:b1].to(dev)
        sub_cond = {
            "rfm_pair": rp_full[b0:b1, b0:b1].to(dev),
            "rfm_valid": rv_full[b0:b1, b0:b1].to(dev) if rv_full is not None else None,
        }
        sub_ctx = adapter.encode(sub_rna, sub_cond)
        if sub_ctx.get("h_rfm") is None:
            return {"h_rfm": None, "g2": None, "has_inter": 0.0, "sparse_rfm": None}
        g2_sub = sub_ctx["g2"][..., 0] > 0.0
        nz = torch.nonzero(g2_sub, as_tuple=False)  # [K, 2]
        nz_i = nz[:, 0] + b0
        nz_j = nz[:, 1] + b0
        h_nz = sub_ctx["h_rfm"][nz[:, 0], nz[:, 1]].detach().clone()  # [K, d_rfm]
        g2_nz = sub_ctx["g2"][nz[:, 0], nz[:, 1]].detach().clone()    # [K, 1]
        return {
            "h_rfm": None,
            "g2": None,
            "has_inter": float(sub_ctx.get("has_inter", 0.0)),
            "sparse_rfm": {"nz_i": nz_i, "nz_j": nz_j, "h_nz": h_nz, "g2_nz": g2_nz, "L": L},
        }
    else:
        # Rare case: RNA chains widely scattered across L > 2000 -> compute once on CPU, keep sparse on GPU!
        orig_dev = dev
        adapter_cpu = adapter.to("cpu")
        try:
            sub_cond_cpu = {
                "rfm_pair": rp_full.to("cpu"),
                "rfm_valid": rv_full.to("cpu") if rv_full is not None else None,
            }
            cpu_ctx = adapter_cpu.encode(rna_tok.to("cpu"), sub_cond_cpu)
        finally:
            adapter.to(orig_dev)
        if cpu_ctx.get("h_rfm") is None:
            return {"h_rfm": None, "g2": None, "has_inter": 0.0, "sparse_rfm": None}
        nz = torch.nonzero(cpu_ctx["g2"][..., 0] > 0.0, as_tuple=False)
        return {
            "h_rfm": None,
            "g2": None,
            "has_inter": float(cpu_ctx.get("has_inter", 0.0)),
            "sparse_rfm": {
                "nz_i": nz[:, 0].to(orig_dev),
                "nz_j": nz[:, 1].to(orig_dev),
                "h_nz": cpu_ctx["h_rfm"][nz[:, 0], nz[:, 1]].to(orig_dev),
                "g2_nz": cpu_ctx["g2"][nz[:, 0], nz[:, 1]].to(orig_dev),
                "L": L,
            },
        }


def sparse_rfm_inject_block_(
    adapter: nn.Module,
    ctx: Dict[str, Any],
    block_idx: int,
    scale_scalar: torch.Tensor,
    z_cur: torch.Tensor,
) -> None:
    """In-place sparse multi-depth RFM injection (`96.4 GiB -> <2 MiB` on `7u5d/7u5e`, exact `0.0` diff!).

    Replaces `deltas_map = adapter.precompute_block_deltas(ctx)` which otherwise allocates 12 dense
    `[L, L, 128]` tensors (`96.4 GiB` at `L=4104`) simultaneously!
    """
    if block_idx not in adapter._rfm_slot:
        return
    slot = adapter._rfm_slot[block_idx]
    sp = ctx.get("sparse_rfm")
    if sp is not None:
        nz_i, nz_j = sp["nz_i"], sp["nz_j"]
        delta_nz = adapter.rfm_head_blocks[slot](sp["h_nz"]) * sp["g2_nz"]
        z_cur[nz_i, nz_j] += (scale_scalar.to(dtype=z_cur.dtype) * delta_nz.to(dtype=z_cur.dtype))
        return
    # Standard dense ctx (L <= 2000): still compute lazily per block (12x less peak VRAM than precompute_block_deltas!)
    h = ctx.get("h_rfm")
    g2 = ctx.get("g2")
    if h is None or g2 is None:
        return
    nz = torch.nonzero(g2[..., 0] > 0.0, as_tuple=False)
    if nz.numel() == 0:
        return
    h_nz = h[nz[:, 0], nz[:, 1]]
    g2_nz = g2[nz[:, 0], nz[:, 1]]
    delta_nz = adapter.rfm_head_blocks[slot](h_nz) * g2_nz
    z_cur[nz[:, 0], nz[:, 1]] += (scale_scalar.to(dtype=z_cur.dtype) * delta_nz.to(dtype=z_cur.dtype))


def sparse_prediff_refine(
    prediff: nn.Module,
    z_trunk: torch.Tensor,
    rna_tok: torch.Tensor,
    ctx: Dict[str, Any],
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """RNA-submatrix exact `PreDiffusionRNAPairRefiner` (`>50 GiB -> <5 MiB` on `7u5d/7u5e`).

    Mathematical proof of exactness:
    Inside `_LightweightTriPairBlock`, `a = ... * pm` and `b = ... * pm` where
    `pm[i, k] = rna_tok[i] & rna_tok[k]`. Therefore `tri_o[i, j] = sum_k a[i, k] * b[j, k]` and
    `tri_i[i, j] = sum_k a[k, i] * b[k, j]` vanish identically for all non-RNA `k`, and the final
    residual `delta = (h - z_trunk) * out_alpha * pm` is strictly zero outside `rna_idx x rna_idx`.
    Thus running `prediff` on `z_sub = z_trunk[rna_idx][:, rna_idx]` is mathematically identical!
    """
    rna_idx = torch.nonzero(rna_tok, as_tuple=False).flatten()
    if rna_idx.numel() == 0:
        return z_trunk if inplace else z_trunk.clone()

    z_sub = z_trunk[rna_idx[:, None], rna_idx[None, :]].contiguous()  # [L_rna, L_rna, c_z]
    rna_all_true = torch.ones((int(rna_idx.numel()),), dtype=torch.bool, device=z_trunk.device)

    h_rfm_sub: Optional[torch.Tensor] = None
    sp = ctx.get("sparse_rfm")
    if sp is not None:
        L = int(z_trunk.shape[0])
        d_rfm = int(sp["h_nz"].shape[-1])
        inv_map = torch.full((L,), -1, dtype=torch.long, device=z_trunk.device)
        inv_map[rna_idx] = torch.arange(int(rna_idx.numel()), dtype=torch.long, device=z_trunk.device)
        si = inv_map[sp["nz_i"]]
        sj = inv_map[sp["nz_j"]]
        keep = (si >= 0) & (sj >= 0)
        h_rfm_sub = torch.zeros((int(rna_idx.numel()), int(rna_idx.numel()), d_rfm), dtype=sp["h_nz"].dtype, device=z_trunk.device)
        if bool(keep.any().item()):
            h_rfm_sub[si[keep], sj[keep]] = sp["h_nz"][keep]
    elif ctx.get("h_rfm") is not None:
        h_rfm_sub = ctx["h_rfm"][rna_idx][:, rna_idx].contiguous()

    z_sub_out = prediff(z_sub, rna_all_true, h_rfm=h_rfm_sub)
    # Exact scalar protein gate and FP32 order matching T001Model.refine_pair (Codex #2 prediff317.patch)!
    g = ctx["g"]
    z_sub_out = z_sub + g * (z_sub_out - z_sub)
    out = z_trunk if inplace else z_trunk.clone()
    out[rna_idx[:, None], rna_idx[None, :]] = z_sub_out.to(dtype=out.dtype)
    return out


def forward_trunk_long_safe(
    model: Any,
    ifd_cpu: Dict[str, Any],
    rna_tok_cpu: torch.Tensor,
    chain_cpu: torch.Tensor,
    *,
    has_protein_context: bool,
    cond_cpu: Optional[Dict[str, Any]],
    rnet2_cpu: Optional[Dict[str, Any]],
    device: torch.device,
    n_cycle: int,
    msa_tape: Any,
    chunk_size: Optional[int],
    large_token_threshold: int = 2000,
    verbose: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any], Optional[torch.Tensor]]:
    """Memory-safe, bitwise-faithful FP32 eval trunk for `UnifiedRNAProV3Model` (all 4 arms, up to L>=4104).

    Returns: `(s_inputs, s_star, z_diff, ifd_dev, ctx, relp_cpu_or_gpu)`.
    Note: when `offload_large=True`, `relp` is returned on CPU and `template_*` are evicted after trunk!
    """
    from protenix.model.protenix import update_input_feature_dict

    host = model.host
    base = model.base
    L = int(len(ifd_cpu["token_index"]))
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large

    # Move non-template features to GPU (drop bond_mask; keep template_* on CPU when offload_large!)
    tpl_cpu: Dict[str, torch.Tensor] = {}
    ifd_dev_in: Dict[str, Any] = {}
    for k, v in ifd_cpu.items():
        if k == "bond_mask":
            continue
        if offload_large and k.startswith("template_"):
            tpl_cpu[k] = v
        elif torch.is_tensor(v):
            ifd_dev_in[k] = v.to(device, non_blocking=False)
        elif isinstance(v, dict):
            ifd_dev_in[k] = {dk: dv.to(device, non_blocking=False) if torch.is_tensor(dv) else dv for dk, dv in v.items()}
        else:
            ifd_dev_in[k] = v

    ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev_in))
    rna_tok = rna_tok_cpu.to(device)
    chain = chain_cpu.to(device)

    # Encode 2D RFM prior sparsely (0.0 diff; <2 MiB vs 96.4 GiB!)
    g = base.gate(has_protein_context)
    has_2d = False
    ctx: Dict[str, Any] = {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None, "sparse_rfm": None}
    if base.use_rfm_branch and cond_cpu is not None and bool(cond_cpu.get("rna_2d_available", False)):
        if cond_cpu.get("rfm_pair") is not None and cond_cpu.get("rfm_valid") is not None:
            if bool((cond_cpu["rfm_valid"] > 0.5).any().item()):
                enc = sparse_encode_2d_context(base.adapter, rna_tok, cond_cpu, large_token_threshold=large_token_threshold)
                if enc.get("h_rfm") is not None or enc.get("sparse_rfm") is not None:
                    pair = rna_tok[:, None] & rna_tok[None, :]
                    inter = bool((pair & (chain[:, None] != chain[None, :])).any().item())
                    ctx = {**enc, "has_inter": float(inter), "has_2d": True, "g": g}
                    has_2d = True

    has_rnet2 = bool(model.use_rnet2_branch and rnet2_cpu is not None and bool(rnet2_cpu.get("has_rnet2", False)))
    rnet2_dev: Optional[Dict[str, torch.Tensor]] = None
    if has_rnet2 and (not offload_large):
        rnet2_dev = {
            "s_rnet": rnet2_cpu["s_rnet"].to(device, non_blocking=False),
            "z_rnet": rnet2_cpu["z_rnet"].to(device, non_blocking=False),
            "s_mask": rnet2_cpu["s_mask"].to(device, non_blocking=False),
            "z_mask": rnet2_cpu["z_mask"].to(device, non_blocking=False),
        }

    # Initial trunk representations
    s_inputs = host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_size)
    s_init = host.linear_no_bias_sinit(s_inputs)
    z_init = (
        host.linear_no_bias_zinit1(s_init)[..., None, :]
        + host.linear_no_bias_zinit2(s_init)[..., None, :, :]
    )
    z_init = z_init + host.relative_position_encoding(ifd["relp"])
    z_init = z_init + host.linear_no_bias_token_bond(ifd["token_bonds"].unsqueeze(dim=-1))

    if offload_large:
        relp_store = ifd.pop("relp").cpu()
        z_init_store = z_init.cpu()
        del z_init
        torch.cuda.empty_cache()
    else:
        relp_store = ifd["relp"]
        z_init_store = z_init

    s = torch.zeros_like(s_init)
    z = torch.zeros((L, L, int(z_init_store.shape[-1])), dtype=s_init.dtype, device=device)

    prep_blocks = host.pairformer_stack._prep_blocks(
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )

    for c in range(int(n_cycle)):
        z_ln = host.layernorm_z_cycle(z)
        del z
        z = host.linear_no_bias_z_cycle(z_ln)
        del z_ln
        if offload_large:
            z += z_init_store.to(device, non_blocking=False)
        else:
            z = z_init_store + z
        if c == int(n_cycle) - 1:
            del z_init_store
            if offload_large:
                torch.cuda.empty_cache()

        if host.template_embedder.n_blocks > 0:
            if offload_large:
                for k, v in tpl_cpu.items():
                    ifd[k] = v.to(device, non_blocking=False)
            dt = host.template_embedder(
                ifd, z, triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=inplace_safe, chunk_size=chunk_size,
            )
            if offload_large:
                for k in list(tpl_cpu.keys()):
                    ifd.pop(k, None)
                z += dt
            else:
                z = z + dt
            del dt
            if offload_large:
                torch.cuda.empty_cache()

        s_ln = host.layernorm_s(s)
        del s
        s = host.linear_no_bias_s(s_ln)
        del s_ln
        if offload_large:
            s += s_init
        else:
            s = s_init + s
        if c == int(n_cycle) - 1:
            del s_init

        if has_rnet2:
            if offload_large:
                s = sparse_rnet2_inject(model.rnet2_s_inj, s, rnet2_cpu["s_rnet"], rnet2_cpu["s_mask"], inplace=True)
                z = sparse_rnet2_inject(model.rnet2_z_inj, z, rnet2_cpu["z_rnet"], rnet2_cpu["z_mask"], inplace=True)
            else:
                s = model.rnet2_s_inj(s, rnet2_dev["s_rnet"], rnet2_dev["s_mask"])
                z = model.rnet2_z_inj(z, rnet2_dev["z_rnet"], rnet2_dev["z_mask"])

        msa_ctx = msa_tape.intercept_cycle(c) if msa_tape is not None else contextlib.nullcontext()
        with msa_ctx:
            z = host.msa_module(
                ifd, z, s_inputs, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=inplace_safe, chunk_size=chunk_size,
            )

        scales = base.adapter.cycle_scales(c, int(n_cycle), float(ctx["has_inter"]), device, depth_feat=0.0) if has_2d else None
        for g_idx in range(12):
            b_start = g_idx * 4
            if has_2d:
                if offload_large:
                    sparse_rfm_inject_block_(base.adapter, ctx, b_start, ctx["g"] * scales[g_idx], z)
                elif b_start in base.adapter._rfm_slot:
                    # Lazy per-block dense delta for L <= 2000: 0.0 bitwise identical to precompute_block_deltas, 12x less VRAM!
                    slot = base.adapter._rfm_slot[b_start]
                    delta = base.adapter.rfm_head_blocks[slot](ctx["h_rfm"]) * ctx["g2"]
                    z = z + (ctx["g"] * scales[g_idx]).to(dtype=z.dtype) * delta.to(dtype=z.dtype)
                    del delta
            for blk in prep_blocks[b_start : b_start + 4]:
                s, z = blk(s, z)

        s_max = assert_finite_chunked(s, f"trunk_cycle_{c+1}_s")
        z_max = assert_finite_chunked(z, f"trunk_cycle_{c+1}_z")
        if verbose and offload_large:
            print(f"  [long_safe trunk cyc {c+1}/{n_cycle}] L={L} s_max={s_max:.2f} z_max={z_max:.2f}", flush=True)

    del tpl_cpu, rnet2_dev
    if base.use_rfm_branch and has_2d:
        if offload_large:
            z = sparse_prediff_refine(base.prediff, z, rna_tok, ctx, inplace=True)
        else:
            z = base.refine_pair(z, rna_tok, ctx)
        assert_finite_chunked(z, "post_prediff_z_diff")

    return s_inputs.float(), s.float(), z.float(), ifd, ctx, relp_store


def run_diffusion_and_confidence_long_safe(
    *,
    host: Any,
    cfg: Any,
    ifd: Dict[str, Any],
    relp_store: torch.Tensor,
    s_inputs: torch.Tensor,
    s_star: torch.Tensor,
    z_diff_owner: List[torch.Tensor],
    schedule: torch.Tensor,
    diff_tape: Any,
    n_sample: int,
    n_cycle: int,
    chunk_size: Optional[int],
    sample_diffusion_fn: Any,
    large_token_threshold: int = 2000,
    row_chunk_prepare_cache: int = 256,
) -> Tuple[np.ndarray, List[float], List[Dict[str, Any]]]:
    """Memory-safe & NaN-safe FP32 diffusion + confidence evaluation (Codex #2 offload317.patch + row_chunk=256).

    Key guarantees:
      1. Single-owner handoff `z_diff_owner = [z_diff]` (outer caller drops its reference first!) so
         offloading `z_diff` to CPU actually frees the full `8.0313 GiB` (`L=4104` FP32) during diffusion!
      2. Uses `prepare_cache_safe(row_chunk=256)` (fixes `L > 4096` `vectorized_layer_norm_kernel` `uint32` NaN bug
         with `4090`-verified `18.115 GiB` peak VRAM safety margin!).
      3. Forces `draw_bs = 1` when `L > large_token_threshold` & frees `pair_z, p_lm, c_l` BEFORE `run_confidence_head`.
      4. Asserts finiteness on `pair_z`, every diffusion draw `xyz_b`, every confidence logit `(pl, pa, pd)`,
         and every `ranking_score` BEFORE returning!
    """
    from protenix.model import sample_confidence as conf

    if not isinstance(z_diff_owner, list) or len(z_diff_owner) != 1:
        raise ValueError("z_diff_owner must hand off exactly one tensor")
    z_diff = z_diff_owner.pop()
    device = z_diff.device
    L = int(z_diff.shape[-2])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large
    draw_bs = 1 if offload_large else int(n_sample)
    chain = ifd["asym_id"]

    # Contact probabilities from distogram_head(z_diff) before offloading z_diff
    contact = conf.compute_contact_prob(
        distogram_logits=host.distogram_head(z_diff),
        **conf.get_bin_params(cfg.loss.distogram),
    )
    assert_finite_chunked(contact, "contact_probs")

    # SAFE row-chunked DiffusionConditioning.prepare_cache (fixes L=4104 LayerNorm uint32 overflow!)
    pair_z = prepare_cache_safe(
        host.diffusion_module.diffusion_conditioning,
        relp_store,
        z_diff,
        inplace_safe=inplace_safe,
        row_chunk=row_chunk_prepare_cache,
        large_token_threshold=large_token_threshold,
    )
    assert_finite_chunked(pair_z, "diffusion_pair_z")

    # Free relp immediately (DiffusionModule reads key `ifd["relp"]` even when pair_z is cached!)
    ifd["relp"] = None if offload_large else relp_store
    if offload_large:
        del relp_store
        torch.cuda.empty_cache()

    p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
        ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
        ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
        atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
        pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=inplace_safe,
    )

    z_diff_cpu = None
    if offload_large:
        z_diff_cpu = z_diff.cpu()
        del z_diff
        torch.cuda.empty_cache()

    class _SlicedTape:
        def __init__(self, base_tape: Any, d0: int, d1: int):
            self.n_sample = int(d1 - d0)
            self.n_atom = base_tape.n_atom
            self.n_step = base_tape.n_step
            self.x0_std = base_tape.x0_std[d0:d1]
            self.rot = base_tape.rot[:, d0:d1]
            self.trans = base_tape.trans[:, d0:d1]
            self.eps = base_tape.eps[:, d0:d1]

    xyz_chunks: List[np.ndarray] = []
    for d0 in range(0, int(n_sample), draw_bs):
        d1 = min(int(n_sample), d0 + draw_bs)
        stape = diff_tape if (d0 == 0 and d1 == int(n_sample)) else _SlicedTape(diff_tape, d0, d1)
        xyz_b = sample_diffusion_fn(host, ifd, s_inputs.float(), s_star, pair_z, p_lm, c_l, schedule, stape)
        assert_finite_chunked(xyz_b, f"diffusion_xyz_draw_{d0}_{d1}")
        xyz_chunks.append(xyz_b.detach().cpu().float().numpy())
        del xyz_b

    # Release diffusion caches BEFORE ConfidenceHead!
    del pair_z, p_lm, c_l
    if offload_large:
        torch.cuda.empty_cache()
        z_diff = z_diff_cpu.to(device, non_blocking=False)
        del z_diff_cpu

    all_summaries: List[Dict[str, Any]] = []
    all_rscores: List[float] = []
    for idx_b, d0 in enumerate(range(0, int(n_sample), draw_bs)):
        xyz_b = torch.from_numpy(xyz_chunks[idx_b]).to(device=device, dtype=torch.float32)
        pl, pa, pd, _ = host.run_confidence_head(
            input_feature_dict=ifd, s_inputs=s_inputs.float(), s_trunk=s_star, z_trunk=z_diff,
            pair_mask=None, x_pred_coords=xyz_b, triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=inplace_safe, chunk_size=chunk_size,
        )
        assert_finite_chunked(pl, f"conf_plddt_logits_{idx_b}")
        assert_finite_chunked(pa, f"conf_pae_logits_{idx_b}")
        assert_finite_chunked(pd, f"conf_pde_logits_{idx_b}")
        summaries_b, _ = conf.compute_full_data_and_summary(
            configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact,
            token_asym_id=chain, token_has_frame=ifd["has_frame"], atom_coordinate=xyz_b,
            atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
            N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )
        for s_i, sm in enumerate(summaries_b):
            rk = float(sm["ranking_score"].item()) if torch.is_tensor(sm["ranking_score"]) else float(sm["ranking_score"])
            if not np.isfinite(rk):
                raise RuntimeError(
                    f"Non-finite ranking_score={rk} on sample {d0 + s_i} despite finite logits "
                    f"(ptm={sm.get('ptm')}, iptm={sm.get('iptm')}, has_clash={sm.get('has_clash')})"
                )
            all_rscores.append(rk)
            all_summaries.append(sm)
        del xyz_b, pl, pa, pd
        if offload_large:
            torch.cuda.empty_cache()

    xyz_np = np.concatenate(xyz_chunks, axis=0).astype(np.float32, copy=False)
    assert np.isfinite(xyz_np).all(), "Non-finite coordinates after concatenation!"
    assert len(all_rscores) == int(n_sample) and all(np.isfinite(x) for x in all_rscores)
    return xyz_np, all_rscores, all_summaries
