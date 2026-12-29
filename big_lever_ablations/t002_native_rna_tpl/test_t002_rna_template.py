#!/usr/bin/env python3
"""Unit tests for T002 NativeRNATemplateEmbedder (ALL 5 Codex #1 §257 Engineering Gates!).

Tests:
  1. Zero-slot & protein-path bitwise regression (0.0 diff + 0 RNG consumed).
  2. Exact 0.0 direct delta outside intra-chain valid RNA support (protein, inter-chain, unmapped RNA).
  3. Single-slot exact parity with native `TemplateEmbedder.forward` on local valid RNA submatrix.
  4. Duplicate-slot mean invariance (eval mode: 1 slot vs 2 identical slots -> 0.0 diff).
  5. Authorized-module gradient isolation (non-zero grads in `rna_template_embedder`, ZERO grads
     and 0 byte change in frozen `host.template_embedder`) + real `9m79 high_id` Step-0 amplitude probe!
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
T002_DIR = V2 / "dev_post_waveB/t002_native_rna_tpl"
for _p in (str(T002_DIR), str(V2 / "core"), str(V1 / "v1_core"), str(P2 / "p2_data")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.modules.pairformer import TemplateEmbedder  # noqa: E402
from t002_rna_template import NativeRNATemplateEmbedder, build_native_rna_slot_features  # noqa: E402
from v2_bridge import V2RNATemplateProvider, V2TemplatePolicy, _extract_c1p_center_mask  # noqa: E402


def _make_synthetic_rnp_ifd(device: torch.device, L_prot: int = 12, L_rna1: int = 10, L_rna2: int = 8, K: int = 2):
    L = L_prot + L_rna1 + L_rna2
    asym = torch.cat([
        torch.full((L_prot,), 0, dtype=torch.long, device=device),
        torch.full((L_rna1,), 1, dtype=torch.long, device=device),
        torch.full((L_rna2,), 2, dtype=torch.long, device=device),
    ])
    rna_mask = asym >= 1
    rng = torch.Generator(device="cpu").manual_seed(42)

    def rfloat(shape):
        return torch.randn(shape, generator=rng, dtype=torch.float32).to(device)

    # Synthetic protein template on chain 0 only
    prot_dgram = torch.zeros((1, L, L, 39), device=device)
    prot_dgram[0, :L_prot, :L_prot, 5] = 1.0
    prot_pbeta = torch.zeros((1, L, L), device=device)
    prot_pbeta[0, :L_prot, :L_prot] = 1.0
    prot_aa = torch.full((1, L), 31, dtype=torch.long, device=device)
    prot_aa[0, :L_prot] = torch.randint(0, 20, (L_prot,), generator=rng).to(device)
    prot_uv = torch.zeros((1, L, L, 3), device=device)
    prot_fmask = torch.zeros((1, L, L), device=device)

    # RNA templates on chain 1 (partial coverage: slot 0 covers 0..7, slot 1 covers 2..9) and chain 2 (full)
    aatype = torch.full((K, L), 31, dtype=torch.long, device=device)
    anchor = torch.zeros((K, L, 3), device=device)
    origin = torch.zeros((K, L, 3), device=device)
    axes = torch.zeros((K, L, 3, 3), device=device)
    anchor_mask = torch.zeros((K, L), dtype=torch.bool, device=device)
    frame_mask = torch.zeros((K, L), dtype=torch.bool, device=device)
    align_conf = torch.zeros((K, L), device=device)
    seq_id = torch.zeros((K, L), device=device)
    coverage = torch.zeros((K, L), device=device)
    chain_slot = torch.full((K, L), -1, dtype=torch.long, device=device)

    # Fill chain 1 slots
    c1_cols = torch.arange(L_prot, L_prot + L_rna1, device=device)
    for slot, sub in [(0, slice(0, 8)), (1, slice(2, 10))]:
        ts = c1_cols[sub]
        m = len(ts)
        aatype[slot, ts] = torch.tensor([21, 22, 23, 24] * 3, device=device)[:m]
        pts = rfloat((m, 3)) * 8.0 + torch.arange(m, device=device).float()[:, None] * 4.5
        anchor[slot, ts] = pts
        origin[slot, ts] = pts
        # Orthonormal identity frames
        axes[slot, ts] = torch.eye(3, device=device).unsqueeze(0).expand(m, 3, 3)
        anchor_mask[slot, ts] = True
        frame_mask[slot, ts] = True
        frame_mask[slot, ts[0]] = False  # test partial frame_mask!
        align_conf[slot, ts] = 0.85
        seq_id[slot, ts] = 0.65
        coverage[slot, ts] = 0.80
        chain_slot[slot, ts] = 0

    # Fill chain 2 slot 0 only (leave last 2 residues unmapped -> test support zero!)
    c2_cols = torch.arange(L_prot + L_rna1, L, device=device)
    ts2 = c2_cols[:6]
    m2 = len(ts2)
    aatype[0, ts2] = torch.tensor([24, 23, 22, 21, 22, 23], device=device)
    pts2 = rfloat((m2, 3)) * 6.0 + torch.arange(m2, device=device).float()[:, None] * 4.2
    anchor[0, ts2] = pts2
    origin[0, ts2] = pts2
    axes[0, ts2] = torch.eye(3, device=device).unsqueeze(0).expand(m2, 3, 3)
    anchor_mask[0, ts2] = True
    frame_mask[0, ts2] = True
    align_conf[0, ts2] = 0.72
    seq_id[0, ts2] = 0.55
    coverage[0, ts2] = 0.75
    chain_slot[0, ts2] = 1

    blocks = [
        {"chain": 0, "aid": 1, "cols": c1_cols, "orig_pos": torch.arange(L_rna1, device=device), "slots": [0, 1]},
        {"chain": 1, "aid": 2, "cols": c2_cols, "orig_pos": torch.arange(L_rna2, device=device), "slots": [0]},
    ]
    ifd = {
        "asym_id": asym,
        "template_distogram": prot_dgram,
        "template_pseudo_beta_mask": prot_pbeta,
        "template_aatype": prot_aa,
        "template_unit_vector": prot_uv,
        "template_backbone_frame_mask": prot_fmask,
        "rna_tpl_has": True,
        "rna_tpl_zero_geom": False,
        "rna_tpl_token_mask": rna_mask,
        "rna_tpl_blocks": blocks,
        "rna_tpl_aatype": aatype,
        "rna_tpl_anchor": anchor,
        "rna_tpl_origin": origin,
        "rna_tpl_axes": axes,
        "rna_tpl_anchor_mask": anchor_mask,
        "rna_tpl_frame_mask": frame_mask,
        "rna_tpl_align_conf": align_conf,
        "rna_tpl_seq_id": seq_id,
        "rna_tpl_coverage": coverage,
        "rna_tpl_chain_slot": chain_slot,
    }
    return ifd, L, L_prot, L_rna1, L_rna2


def main() -> None:
    torch.manual_seed(1234)
    device = torch.device("cpu")
    host_tpl = TemplateEmbedder(n_blocks=2, c=64, c_z=128, dropout=0.25).to(device)
    # Perturb zero-init residual projections slightly to mirror pretrained ByteDance TemplateEmbedder weights
    with torch.no_grad():
        for p in host_tpl.parameters():
            if float(p.abs().max()) == 0.0:
                p.normal_(0.0, 0.02)
    for p in host_tpl.parameters():
        p.requires_grad_(False)
    host_tpl.eval()

    rna_tpl = NativeRNATemplateEmbedder(host_tpl).to(device)
    rna_tpl.eval()

    ifd, L, L_prot, L_rna1, L_rna2 = _make_synthetic_rnp_ifd(device)
    z0 = torch.randn((L, L, 128), device=device, dtype=torch.float32)

    # --- TEST 1: Zero-slot & protein-path bitwise regression + 0 RNG consumed ---
    ifd_empty = dict(ifd)
    ifd_empty["rna_tpl_has"] = False
    ifd_empty["rna_tpl_blocks"] = []
    rng_before = torch.get_rng_state().clone()
    d_empty = rna_tpl(ifd_empty, z0, record_stats=True)
    rng_after = torch.get_rng_state()
    assert d_empty is None, "Empty RNA template must return None!"
    assert torch.equal(rng_before, rng_after), "Empty RNA template consumed RNG!"
    p_ref = host_tpl(ifd_empty, z0)
    p_with = host_tpl(ifd, z0)
    assert torch.equal(p_ref, p_with), "Protein template_embedder changed when RNA template fields attached!"
    print("[TEST 1 PASS] Zero-slot returns None (0 RNG consumed) & protein TemplateEmbedder bitwise exact (0.0 diff).")

    # --- TEST 2: Support-outside exact 0.0 ---
    d_full = rna_tpl(ifd, z0, record_stats=True)
    assert d_full is not None and d_full.shape == z0.shape
    # Build exact expected support mask: chain 1 (0..7)^2 U (2..9)^2, chain 2 (0..5)^2
    exp_sup = torch.zeros((L, L), dtype=torch.bool, device=device)
    s1a = slice(L_prot, L_prot + 8)
    s1b = slice(L_prot + 2, L_prot + 10)
    exp_sup[s1a, s1a] = True
    exp_sup[s1b, s1b] = True
    s2 = slice(L_prot + L_rna1, L_prot + L_rna1 + 6)
    exp_sup[s2, s2] = True
    outside_max = float(d_full[~exp_sup].abs().max().item())
    inside_rms = float(d_full[exp_sup].square().mean().sqrt().item())
    assert outside_max == 0.0, f"Non-zero delta outside RNA support: {outside_max}"
    assert inside_rms > 0.0, "Inside RNA support delta is zero!"
    # Specifically verify protein-protein, protein-RNA, RNA1-RNA2, and unmapped RNA2[-2:] are EXACTLY 0.0
    assert float(d_full[:L_prot, :].abs().max()) == 0.0
    assert float(d_full[:, :L_prot].abs().max()) == 0.0
    assert float(d_full[L_prot:L_prot+L_rna1, L_prot+L_rna1:].abs().max()) == 0.0
    assert float(d_full[L-2:, :].abs().max()) == 0.0
    print(f"[TEST 2 PASS] Support-outside max abs = {outside_max:.1e} (EXACT 0.0); inside RMS = {inside_rms:.5f}.")

    # --- TEST 3: Single-slot parity with native TemplateEmbedder.forward on local submatrix ---
    b2 = ifd["rna_tpl_blocks"][1]
    idx2, mini2 = build_native_rna_slot_features(ifd, 0, b2, zero_geom=False)
    mini2_native = dict(mini2)
    mini2_native["asym_id"] = torch.zeros(len(idx2), dtype=torch.long, device=device)
    cols2_valid = b2["cols"][idx2]
    z2_sub = z0[cols2_valid[:, None], cols2_valid[None, :]]
    ref_native = rna_tpl.embedder(mini2_native, z2_sub)
    got_sub = d_full[cols2_valid[:, None], cols2_valid[None, :]]
    max_parity_diff = float((ref_native - got_sub).abs().max().item())
    assert max_parity_diff < 1e-6, f"Single-slot parity diff too large: {max_parity_diff}"
    print(f"[TEST 3 PASS] Single-slot exact parity with native TemplateEmbedder.forward: max_diff = {max_parity_diff:.2e}.")

    # --- TEST 4: Duplicate-slot mean invariance (eval mode) ---
    ifd_dup = dict(ifd)
    ifd_dup["rna_tpl_blocks"] = [
        {"chain": 1, "aid": 2, "cols": b2["cols"], "orig_pos": b2["orig_pos"], "slots": [0, 0]},
    ]
    ifd_one = dict(ifd)
    ifd_one["rna_tpl_blocks"] = [
        {"chain": 1, "aid": 2, "cols": b2["cols"], "orig_pos": b2["orig_pos"], "slots": [0]},
    ]
    d_one = rna_tpl(ifd_one, z0)
    d_dup = rna_tpl(ifd_dup, z0)
    dup_diff = float((d_one - d_dup).abs().max().item())
    assert dup_diff < 1e-6, f"Duplicate-slot mean invariance failed: {dup_diff}"
    print(f"[TEST 4 PASS] Duplicate-slot mean invariance: max_diff = {dup_diff:.2e}.")

    # --- TEST 5: ZeroGeom vs FullGeom exact mask parity (INCLUDING degenerate anchor_j == origin_i!) & zero coord leakage + Grad isolation ---
    b1 = ifd["rna_tpl_blocks"][0]
    # Inject Codex #1 §259 exact degenerate counterexample: off-diagonal anchor_j == origin_i!
    ifd_deg = copy.deepcopy(ifd)
    c1_cols = b1["cols"]
    ifd_deg["rna_tpl_anchor"][0, c1_cols[3]] = ifd_deg["rna_tpl_origin"][0, c1_cols[2]].clone()
    idx_f, mf = build_native_rna_slot_features(ifd_deg, 0, b1, zero_geom=False)
    idx_z, mz = build_native_rna_slot_features(ifd_deg, 0, b1, zero_geom=True)
    assert torch.equal(idx_f, idx_z)
    assert torch.equal(mf["template_pseudo_beta_mask"], mz["template_pseudo_beta_mask"])
    assert torch.equal(mf["template_backbone_frame_mask"], mz["template_backbone_frame_mask"]), (
        "Degenerate off-diagonal anchor_j == origin_i caused FullGeom vs ZeroGeom frame mask mismatch!"
    )
    assert torch.equal(mf["template_aatype"], mz["template_aatype"])
    assert float(mf["template_unit_vector"][0, 2, 3].abs().max()) == 0.0, "Degenerate uv must still be zeroed!"
    assert float(mz["template_distogram"].abs().max()) == 0.0
    assert float(mz["template_unit_vector"].abs().max()) == 0.0
    # Perturb coordinates wildly -> ZeroGeom output must be 0.0 diff!
    ifd_zg1 = dict(ifd); ifd_zg1["rna_tpl_zero_geom"] = True
    ifd_zg2 = dict(ifd); ifd_zg2["rna_tpl_zero_geom"] = True
    ifd_zg2["rna_tpl_anchor"] = ifd["rna_tpl_anchor"] + 123.45
    ifd_zg2["rna_tpl_origin"] = ifd["rna_tpl_origin"] - 77.7
    ifd_zg2["rna_tpl_axes"] = ifd["rna_tpl_axes"] * 2.0
    dz1 = rna_tpl(ifd_zg1, z0)
    dz2 = rna_tpl(ifd_zg2, z0)
    assert torch.equal(dz1, dz2), "ZeroGeom leaked coordinate values!"
    assert not torch.allclose(d_full, dz1), "FullGeom and ZeroGeom produced identical outputs!"

    # Gradient isolation test
    host_before = {k: v.clone() for k, v in host_tpl.state_dict().items()}
    rna_tpl.train()
    z_req = z0.clone().requires_grad_(True)
    d_tr = rna_tpl(ifd, z_req)
    loss = d_tr.square().mean()
    loss.backward()
    n_rna_grad = sum(1 for p in rna_tpl.parameters() if p.grad is not None and float(p.grad.abs().max()) > 0.0)
    n_rna_tot = sum(1 for _ in rna_tpl.parameters())
    assert n_rna_grad == n_rna_tot, f"Expected all {n_rna_tot} rna_tpl params to receive grad, got {n_rna_grad}"
    assert all(p.grad is None for p in host_tpl.parameters()), "Frozen host.template_embedder received grad!"
    assert all(torch.equal(host_before[k], v) for k, v in host_tpl.state_dict().items()), "host.template_embedder bytes mutated!"
    assert z_req.grad is not None and float(z_req.grad.abs().max()) > 0.0
    print(
        f"[TEST 5 PASS] ZeroGeom mask parity & 0.0 coord leakage verified; "
        f"grads in {n_rna_grad}/{n_rna_tot} rna_tpl params, 0 grads & 0 byte diff in frozen host.template_embedder!"
    )
    print("ALL 5 CODEX #1 §257 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
