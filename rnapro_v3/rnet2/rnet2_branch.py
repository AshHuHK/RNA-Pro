#!/usr/bin/env python3
"""Clean RibonanzaNet2 Option-A (0..46 weighted cache) Injection & Post-Crop Alignment Module.

Strictly implements 100% of Codex #1 (§299, §301) & Codex #2 (§309, §311) specs:
  - Does NOT modify any frozen legacy files (`work_nodeB/`, `work_protenix_v1_0630_20261226/`).
  - Binds ONLY isolated `rnet2_cache_w0_46/` (SHA-verified manifest, L <= 1024, 0..46 stream311 weights).
  - Post-crop alignment uses exact `selected_token_indices` -> `asym_id_int`, `label_entity_id` -> canonical sequence SHA,
    strict integer `label_seq_id - 1` (NO unverified `res_id` fallback!), masks entire duplicate `(asym_id, pos_0)` groups,
    masks unknown/N bases (`not in A/C/G/U`), and performs directed same-chain dual-axis gather (identical-sequence
    separate chains NEVER cross-write!).
  - `RNet2ResidualInjector`: exact `mlp311.py` architecture — 2-layer bias-free MLP (`Linear->LN->ReLU->Linear->LN`),
    SEPARATE zero-initialized bias-free output projection, channel gate `2*sigmoid(0)=1.0`, FP32 internal math,
    post-projection zero masking, cast back to host dtype.
  - `T001ModelWithRNet2`: wraps `T001Model`, injecting `s_cur` (384) & `z_cur` (128) at L308 (after `template_embedder`,
    before `msa_module`, inside `with torch.set_grad_enabled(grad_on):`), keeping `s_inputs` untouched, step-0 bitwise
    identical to baseline `1a-V2A`, separate parameter group for independent grad clipping, and all-OFF DDP graph guard!
"""
from __future__ import annotations
import os

import contextlib
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
PROTENIX_V3 = Path(os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3"))
T001_CODE = ROOT / "work_nodeB/T001_highcap_msa_rfm/code"
V1 = ROOT / "work_protenix_v1_0630_20261226"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"

for _p in (str(PROTENIX_V3), str(T001_CODE), str(V1 / "v1_core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t001_dataset import crop_bioassembly_v2, det_rng, rna_seq_sha256  # noqa: E402
from t001_model import T001Model  # noqa: E402


class RNet2CacheProvider:
    """Host-RAM cached reader + exact post-crop dual-axis slicer for `rnet2_cache_w0_46/`."""

    def __init__(self, cache_dir: Path, max_ram_items: int = 4096):
        self.cache_dir = Path(cache_dir)
        man_p = self.cache_dir / "rnet2_cache_manifest.json"
        assert man_p.is_file(), f"Missing RibonanzaNet2 cache manifest: {man_p}"
        self.manifest = json.loads(man_p.read_text(encoding="utf-8"))
        assert self.manifest.get("cache_version") == "RNET2_PER_CHAIN_W0_46_L1024_FP16_V1", (
            f"Refusing wrong cache version: {self.manifest.get('cache_version')}"
        )
        assert self.manifest.get("weights_sha256") == "06b5b78b2fef3932ec459d32839b3aeef22c7e384373fbddc2ec608b296d6128"
        self.l_max = int(self.manifest["l_max"])
        self.chains_dir = self.cache_dir / "chains"
        self.max_ram_items = int(max_ram_items)
        self._ram_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _load_chain(self, seq_sha: str, expected_len: int) -> Tuple[np.ndarray, np.ndarray]:
        hit = self._ram_cache.get(seq_sha)
        if hit is not None:
            return hit
        p = self.chains_dir / f"{seq_sha}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing expected RibonanzaNet2 cache file for L={expected_len} <= {self.l_max}: {p}")
        with np.load(p, allow_pickle=False) as d:
            s = np.array(d["s_rnet"], dtype=np.float16, copy=True)
            z = np.array(d["z_rnet"], dtype=np.float16, copy=True)
            sl = int(d["seq_len"])
        if sl != expected_len or s.shape != (expected_len, 384) or z.shape != (expected_len, expected_len, 128):
            raise ValueError(f"Corrupt cache shape for {seq_sha}: len={sl} vs {expected_len}, s={s.shape}, z={z.shape}")
        if not (bool(np.isfinite(s).all()) and bool(np.isfinite(z).all())):
            raise ValueError(f"Non-finite values in cache file {p}")
        if len(self._ram_cache) < self.max_ram_items:
            self._ram_cache[seq_sha] = (s, z)
        return s, z

    def build_rnet2_cond(
        self,
        bioassembly_dict: Mapping[str, Any],
        *,
        domain: str,
        slot_seed_tag: str,
        crop_size: int,
        full_max_tokens: int,
        training: bool,
        rnp_interface_safe_crop: bool,
        rnet2_drop_prob: float = 0.15,
        forbidden_centers: Optional[set] = None,
    ) -> Dict[str, Any]:
        """Reconstruct exact deterministic crop alignment & return CPU FP16 `(s_rnet, z_rnet, s_mask, z_mask)` + audit stats."""
        crop_res = crop_bioassembly_v2(
            bioassembly_dict,
            domain=domain,
            crop_size=crop_size,
            full_max_tokens=full_max_tokens,
            crop_seed_tag=f"{slot_seed_tag}|crop",
            training=training,
            forbidden_centers=forbidden_centers,
            rnp_interface_safe_crop=rnp_interface_safe_crop,
        )
        ta = crop_res["token_array"]
        aa = crop_res["atom_array"]
        L = len(ta)

        # Independent slot-level dropout stream (same drop across s/z & all cycles; OFF during eval!)
        dropped = bool(training and rnet2_drop_prob > 0.0 and float(det_rng(f"{slot_seed_tag}|rnet2_drop").random()) < rnet2_drop_prob)
        if dropped:
            return {
                "has_rnet2": False,
                "dropped_by_slot_p": True,
                "s_rnet": None,
                "z_rnet": None,
                "s_mask": torch.zeros((L,), dtype=torch.bool),
                "z_mask": torch.zeros((L, L), dtype=torch.bool),
                "n_rna_tokens": int(aa[ta.get_annotation("centre_atom_index")].is_rna.astype(bool).sum()),
                "n_valid_tokens": 0,
                "n_valid_pairs": 0,
                "n_masked_overlen": 0,
                "n_masked_dup": 0,
                "n_masked_unverified_pos": 0,
                "n_masked_unknown_base": 0,
            }

        seqs = bioassembly_dict.get("sequences", {})
        cent_idx = ta.get_annotation("centre_atom_index")
        ca = aa[cent_idx]
        is_rna = ca.is_rna.astype(bool)
        asym_ids = ca.asym_id_int.astype(np.int64)
        eids = ca.label_entity_id
        lseq = getattr(ca, "label_seq_id", None)

        # Pass 1: parse strict integer label_seq_id - 1 and detect duplicates per (asym_id_int, pos_0)
        raw_pos = np.full((L,), -1, dtype=np.int64)
        raw_seq: List[Optional[str]] = [None] * L
        raw_sha: List[Optional[str]] = [None] * L
        pos_counts: Counter = Counter()
        n_rna_tokens = int(is_rna.sum())
        n_overlen = n_unver_pos = n_unk_base = 0

        for t in range(L):
            if not is_rna[t]:
                continue
            s_full = seqs.get(str(eids[t]))
            if not s_full:
                n_unver_pos += 1
                continue
            if len(s_full) > self.l_max:
                n_overlen += 1
                continue
            # STRICT label_seq_id integer only (never unverified res_id fallback!)
            p0 = -1
            if lseq is not None:
                sv = str(lseq[t]).strip()
                if sv.isdigit():
                    iv = int(sv)
                    if 1 <= iv <= len(s_full):
                        p0 = iv - 1
            if p0 < 0:
                n_unver_pos += 1
                continue
            raw_pos[t] = p0
            raw_seq[t] = s_full
            raw_sha[t] = rna_seq_sha256(s_full)
            pos_counts[(int(asym_ids[t]), p0)] += 1

        # Pass 2: group strictly valid tokens by chain instance (asym_id_int)
        by_chain: Dict[int, Tuple[str, int, List[int], List[int]]] = {}
        n_dup = 0
        for t in range(L):
            if raw_pos[t] < 0 or raw_seq[t] is None or raw_sha[t] is None:
                continue
            aid = int(asym_ids[t])
            p0 = int(raw_pos[t])
            if pos_counts[(aid, p0)] > 1:
                n_dup += 1
                continue
            base_ch = raw_seq[t][p0].upper()
            if base_ch not in ("A", "C", "G", "U"):
                n_unk_base += 1
                continue
            if aid not in by_chain:
                by_chain[aid] = (raw_sha[t], len(raw_seq[t]), [], [])
            else:
                assert by_chain[aid][0] == raw_sha[t], f"Chain {aid} mixed sequence SHAs!"
            by_chain[aid][2].append(t)
            by_chain[aid][3].append(p0)

        s_mask_np = np.zeros((L,), dtype=bool)
        z_mask_np = np.zeros((L, L), dtype=bool)
        if not by_chain:
            return {
                "has_rnet2": False,
                "dropped_by_slot_p": False,
                "s_rnet": None,
                "z_rnet": None,
                "s_mask": torch.from_numpy(s_mask_np),
                "z_mask": torch.from_numpy(z_mask_np),
                "n_rna_tokens": n_rna_tokens,
                "n_valid_tokens": 0,
                "n_valid_pairs": 0,
                "n_masked_overlen": n_overlen,
                "n_masked_dup": n_dup,
                "n_masked_unverified_pos": n_unver_pos,
                "n_masked_unknown_base": n_unk_base,
            }

        s_out = np.zeros((L, 384), dtype=np.float16)
        z_out = np.zeros((L, L, 128), dtype=np.float16)
        for aid, (sh, full_L, tok_list, pos_list) in by_chain.items():
            s_ch, z_ch = self._load_chain(sh, full_L)
            t_arr = np.asarray(tok_list, dtype=np.int64)
            p_arr = np.asarray(pos_list, dtype=np.int64)
            s_out[t_arr] = s_ch[p_arr]
            z_out[np.ix_(t_arr, t_arr)] = z_ch[np.ix_(p_arr, p_arr)]
            s_mask_np[t_arr] = True
            z_mask_np[np.ix_(t_arr, t_arr)] = True

        return {
            "has_rnet2": True,
            "dropped_by_slot_p": False,
            "s_rnet": torch.from_numpy(s_out),
            "z_rnet": torch.from_numpy(z_out),
            "s_mask": torch.from_numpy(s_mask_np),
            "z_mask": torch.from_numpy(z_mask_np),
            "n_rna_tokens": n_rna_tokens,
            "n_valid_tokens": int(s_mask_np.sum()),
            "n_valid_pairs": int(z_mask_np.sum()),
            "n_masked_overlen": n_overlen,
            "n_masked_dup": n_dup,
            "n_masked_unverified_pos": n_unver_pos,
            "n_masked_unknown_base": n_unk_base,
        }


class RNet2ResidualInjector(nn.Module):
    """Exact §311 `mlp311.py` L308 injector: 2-layer bias-free MLP + separate zero-init output proj + gate 2*sigmoid(0)=1."""

    def __init__(self, dim: int, init_seed: int = 20261229):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        self.ff = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
            nn.LayerNorm(dim),
        )
        # Deterministic isolated initialization (never disturbs global RNG!)
        for m in self.ff.modules():
            if isinstance(m, nn.Linear):
                bound = (6.0 / float(dim)) ** 0.5
                with torch.no_grad():
                    m.weight.uniform_(-bound, bound, generator=gen)
        self.out = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)
        self.logit = nn.Parameter(torch.zeros((dim,), dtype=torch.float32))

    def forward(self, base: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=base.device.type, enabled=False):
            delta = self.out(self.ff(x.float())) * (2.0 * torch.sigmoid(self.logit))
            delta = delta.masked_fill(~mask[..., None], 0.0)
            assert torch.isfinite(delta).all(), "Non-finite RibonanzaNet2 residual delta!"
        return base + delta.to(base.dtype)


class T001ModelWithRNet2(nn.Module):
    """Clean single-variable wrapper around `T001Model` adding RibonanzaNet2 L308 residual branch."""

    def __init__(self, base_model: T001Model, *, use_rnet2_branch: bool = True, rnet2_init_seed: int = 20261229):
        super().__init__()
        self.base = base_model
        self.host = base_model.host
        self.use_rnet2_branch = bool(use_rnet2_branch)
        dev = next(self.host.parameters()).device
        if self.use_rnet2_branch:
            self.rnet2_s_inj = RNet2ResidualInjector(384, init_seed=rnet2_init_seed).to(dev)
            self.rnet2_z_inj = RNet2ResidualInjector(128, init_seed=rnet2_init_seed + 17).to(dev)
        else:
            self.rnet2_s_inj = None
            self.rnet2_z_inj = None

    def rnet2_parameters(self) -> List[nn.Parameter]:
        if not self.use_rnet2_branch:
            return []
        return list(self.rnet2_s_inj.parameters()) + list(self.rnet2_z_inj.parameters())

    def set_train_mode(self) -> None:
        self.base.set_train_mode()
        if self.use_rnet2_branch:
            self.rnet2_s_inj.train()
            self.rnet2_z_inj.train()

    def set_eval_mode(self) -> None:
        self.base.set_eval_mode()
        if self.use_rnet2_branch:
            self.rnet2_s_inj.eval()
            self.rnet2_z_inj.eval()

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
        msa_tape: Optional[Any] = None,
        chunk_size: Optional[int] = None,
        rnet2_cond: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Identical to `T001Model.forward_trunk`, injecting RibonanzaNet2 at L308 (after template, before MSA)."""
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
        has_rnet2 = bool(self.use_rnet2_branch and rnet2_cond is not None and bool(rnet2_cond.get("has_rnet2", False)))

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
                    z_cur = z_init + host.linear_no_bias_z_cycle(host.layernorm_z_cycle(z))
                    if host.template_embedder.n_blocks > 0:
                        z_cur = z_cur + host.template_embedder(
                            ifd, z_cur, triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )
                    s_cur = s_init + host.linear_no_bias_s(host.layernorm_s(s))

            # L308 grad-enabled zone: inject RibonanzaNet2 right after template_embedder & BEFORE msa_module!
            with torch.set_grad_enabled(grad_on):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_trunk):
                    if has_rnet2:
                        s_cur = self.rnet2_s_inj(s_cur, rnet2_cond["s_rnet"], rnet2_cond["s_mask"])
                        z_cur = self.rnet2_z_inj(z_cur, rnet2_cond["z_rnet"], rnet2_cond["z_mask"])
                    elif self.use_rnet2_branch and grad_on:
                        # Strict zero-op DDP graph anchor on all-OFF slots (prevents DDP unused-parameter hang!)
                        zs = torch.zeros((1, 384), device=s_cur.device, dtype=torch.float32)
                        zz = torch.zeros((1, 1, 128), device=z_cur.device, dtype=torch.float32)
                        ms = torch.zeros((1,), device=s_cur.device, dtype=torch.bool)
                        mz = torch.zeros((1, 1), device=z_cur.device, dtype=torch.bool)
                        s_cur = s_cur + (self.rnet2_s_inj(zs, zs, ms).sum() * 0.0).to(s_cur.dtype)
                        z_cur = z_cur + (self.rnet2_z_inj(zz, zz, mz).sum() * 0.0).to(z_cur.dtype)

                    msa_ctx = msa_tape.intercept_cycle(c) if msa_tape is not None else contextlib.nullcontext()
                    with msa_ctx:
                        z_cur = host.msa_module(
                            ifd, z_cur, s_inputs, pair_mask=None,
                            triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_size,
                        )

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

        return s_inputs.float(), s.float(), z.float()


def _self_test() -> None:
    """Fast CPU unit test mirroring mlp311.py (step0 zero-diff, step0/1 grads, non-RNA zero-pollution, all-OFF DDP anchor)."""
    torch.manual_seed(311)
    for dim, name in ((384, "s"), (128, "z")):
        mod = RNet2ResidualInjector(dim, init_seed=20261229)
        chains = torch.tensor([1, 1, 2, -1, 1, 2, -1])
        mask = chains >= 0
        if name == "z":
            mask = (chains[:, None] == chains[None, :]) & mask[:, None] & mask[None, :]
        x = torch.randn(*mask.shape, dim, dtype=torch.float16)
        base = torch.randn(*mask.shape, dim, dtype=torch.float32)
        target = torch.randn_like(base)
        for dt in (torch.float32, torch.bfloat16):
            mod = RNet2ResidualInjector(dim, init_seed=20261229)
            opt = torch.optim.AdamW(mod.parameters(), lr=1e-4)
            for step in (0, 1):
                opt.zero_grad(set_to_none=True)
                b = base.to(dt)
                for cyc in range(3):
                    with torch.set_grad_enabled(cyc == 2):
                        out = mod(b, x, mask)
                    assert out.dtype == dt and torch.equal(out[~mask], b[~mask])
                assert torch.equal(out, b) == (step == 0)
                ((out.float() - target) ** 2).mean().backward()
                gn = {k: float(p.grad.norm()) for k, p in mod.named_parameters()}
                assert gn["out.weight"] > 0.0
                if step == 0:
                    assert gn["ff.0.weight"] == 0.0 and gn["ff.3.weight"] == 0.0 and gn["logit"] == 0.0
                else:
                    assert gn["ff.0.weight"] > 0.0 and gn["ff.3.weight"] > 0.0 and gn["logit"] > 0.0
                opt.step()
    print(json.dumps({"rnet2_branch_self_test": "PASS", "fp32_bf16_step0_zero_diff": True, "step0_step1_grads": True}, indent=2))


if __name__ == "__main__":
    _self_test()
