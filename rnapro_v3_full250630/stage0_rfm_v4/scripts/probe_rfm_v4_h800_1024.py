#!/usr/bin/env python3
"""Isolated Node A H800 80GB VRAM, Step-Time, Finiteness, and Reload Probe for RFMcoFold-v4 (L=512/768/1024).

Strictly isolated probe (writes ONLY to `$HUB/phase0_full250630/rfm_v4_h800_probe/`).
Never reads heldout splits, never writes outside probe dir, discards probe checkpoints after reload check.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RFM = ROOT / "work_rfmcofold_250630_20261225"
OUT = HUB / "phase0_full250630/rfm_v4_h800_probe"
sys.path.insert(0, str(RFM / "src"))

import rf250630.features as rf_feat  # noqa: E402
from losses_250630 import objective  # noqa: E402
from model_250630 import RFMcoFold  # noqa: E402
from rf250630.layout import make_layout  # noqa: E402


def make_synthetic_case(chains_lens: list[int], seed: int, device: torch.device):
    rng = np.random.default_rng(seed)
    alphabet = np.array(["A", "C", "G", "U"])
    comp = {"A": "U", "U": "A", "G": "C", "C": "G"}
    chains = []
    for idx, clen in enumerate(chains_lens):
        cid = f"C{idx}"
        seq_list = rng.choice(alphabet, size=clen).tolist()
        # Interior stems so boundary unknown masking still leaves full supervised positions
        off = min(64, clen // 6)
        n_st = min((clen - 2 * off) // 3, 40)
        for k in range(n_st):
            seq_list[clen - 1 - off - k] = comp[seq_list[off + k]]
        seq = "".join(seq_list)
        chains.append({
            "id": cid,
            "sequence": seq,
            "orig_chain": cid,
            "orig_positions": list(range(1, clen + 1)),
        })
    layout = make_layout(chains, device=device)
    L = len(layout.tokens)
    # Synthetic finite non-MSA features matching RFMcoFold-v3 nomsa contract
    v = {}
    m = {}
    for k, dim in rf_feat.RESIDUE.items():
        if "msa" in k:
            v[k] = torch.zeros((L, dim), dtype=torch.float32, device=device)
            m[k] = torch.zeros((L,), dtype=torch.bool, device=device)
        else:
            v[k] = torch.randn((L, dim), dtype=torch.float32, device=device) * 0.1
            m[k] = torch.ones((L,), dtype=torch.bool, device=device)
    for k, dim in rf_feat.PAIR.items():
        if "msa" in k:
            v[k] = torch.zeros((L, L, dim), dtype=torch.float32, device=device)
            m[k] = torch.zeros((L, L), dtype=torch.bool, device=device)
        else:
            t = torch.randn((L, L, dim), dtype=torch.float32, device=device) * 0.1
            v[k] = 0.5 * (t + t.transpose(0, 1))
            m[k] = torch.ones((L, L), dtype=torch.bool, device=device)
    # Include realistic inter_thermo on multi-chain cases so all T3 modules are exercised!
    if len(chains) > 1 and "inter_thermo" in rf_feat.PAIR:
        t = torch.randn((L, L, rf_feat.PAIR["inter_thermo"]), dtype=torch.float32, device=device) * 0.1
        v["inter_thermo"] = 0.5 * (t + t.transpose(0, 1))
        m["inter_thermo"] = torch.ones((L, L), dtype=torch.bool, device=device)
    # Build a synthetic valid pair graph (non-crossing stems) + multi-chain cross-pair LW on multi-chain cases
    pairs = []
    lw = []
    for c in chains:
        clen = len(c["sequence"])
        off = min(64, clen // 6)
        n_st = min((clen - 2 * off) // 3, 40)
        for k in range(n_st):
            i = off + 1 + k
            j = clen - off - k
            if j - i >= 4:
                pairs.append([c["id"], i, c["id"], j])
                lw.append([c["id"], i, c["id"], j, "cWW"])
    row = {
        "id": f"probe_{'_'.join(map(str, chains_lens))}",
        "block_id": "probe_blk",
        "source": "PDB",
        "domain": "RNP" if len(chains) > 1 else "pure",
        "chains": chains,
        "graphs": [{"pairs": pairs, "unknown": []}],
        "unknown": [],
        "positive_only": False,
        "observable_lw": True,
        "is_nmr": False,
        "is_window": False,
        "lw": lw,
        "near_lw": [],
        "zero_cww": [],
        "zero_lw": [],
        "zero_physical": [],
        "masked_chain_pairs": [],
        "unknown_edges": [],
    }
    return layout, v, m, row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)

    torch.manual_seed(20261230)
    model = RFMcoFold(thermo_mode="T3").to(device)
    ema = RFMcoFold(thermo_mode="T3").to(device)
    ema.load_state_dict(model.state_dict())
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-2)

    cases = [
        ("single_512", [512]),
        ("single_768", [768]),
        ("single_1024", [1024]),
        ("multi_508x2_1024", [508, 508]),
        ("multi_336x3_1024", [336, 336, 336]),
        ("window_1024_mask", [1024]),
    ]

    results = []
    for name, lens in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        layout, v, m, row = make_synthetic_case(lens, seed=100 + sum(lens), device=device)
        if name == "window_1024_mask":
            row["is_window"] = True
            # Mark boundary unknown positions as in windowed projection
            row["unknown"] = [[row["chains"][0]["id"], k] for k in range(1, 65)]

        # Warmup 1 step + timed 3 steps (2 micro-batches/step matching train_rfm_v3_nomsa.py!)
        step_times = []
        losses = []
        gnorms = []
        for s in range(4):
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            accum = {}
            loss_sum = 0.0
            for mi in range(2):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    out = model(layout, v, m, depth=4)
                loss, _ = objective(out, layout, row, "T3", zero_weight=0.05)
                assert torch.isfinite(loss), f"Non-finite loss in {name}"
                loss_sum += float(loss.detach())
                (loss / 2.0).backward()
                if mi == 0:
                    for p in params:
                        if p.grad is not None:
                            accum[p] = p.grad
                            p.grad = None
                else:
                    for p, g in accum.items():
                        if p.grad is None:
                            p.grad = g
                        else:
                            p.grad.add_(g)
                del out, loss
            accum.clear()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            opt.step()
            with torch.no_grad():
                for q, p in zip(ema.parameters(), params):
                    q.lerp_(p, 0.001)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if s >= 1:
                step_times.append(dt)
                losses.append(loss_sum / 2.0)
                gnorms.append(gn)

        peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        results.append({
            "case": name,
            "chains_lens": lens,
            "layout_len": len(layout.tokens),
            "mean_step_s_2micro": round(float(np.mean(step_times)), 4),
            "p50_step_s_2micro": round(float(np.median(step_times)), 4),
            "peak_alloc_gib": round(peak_alloc_gb, 3),
            "peak_reserved_gib": round(peak_res_gb, 3),
            "loss_mean": round(float(np.mean(losses)), 4),
            "grad_norm_mean": round(float(np.mean(gnorms)), 4),
            "all_finite": True,
        })
        del layout, v, m, row

    # Full checkpoint save & reload exact next-step resume parity (live + ema + optimizer + RNG!)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "probe_reload.pt"
        layout_r, v_r, m_r, row_r = make_synthetic_case([508, 508], seed=999, device=device)
        torch.save({
            "live": model.state_dict(),
            "ema": ema.state_dict(),
            "opt": opt.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device),
        }, ckpt)
        ckpt_mb = ckpt.stat().st_size / (1024**2)

        def run_one_step(m_live, m_ema, m_opt):
            m_live.train()
            m_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = m_live(layout_r, v_r, m_r, depth=4)
            loss, _ = objective(out, layout_r, row_r, "T3", zero_weight=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m_live.parameters()), 1.0, error_if_nonfinite=True)
            m_opt.step()
            with torch.no_grad():
                for q, p in zip(m_ema.parameters(), m_live.parameters()):
                    q.lerp_(p, 0.001)
            return float(loss.detach()), [t.detach().clone() for t in out]

        loss1, o1 = run_one_step(model, ema, opt)

        loaded = torch.load(ckpt, map_location=device, weights_only=False)
        model2 = RFMcoFold(thermo_mode="T3").to(device)
        ema2 = RFMcoFold(thermo_mode="T3").to(device)
        model2.load_state_dict(loaded["live"])
        ema2.load_state_dict(loaded["ema"])
        opt2 = torch.optim.AdamW(list(model2.parameters()), lr=1e-4, weight_decay=1e-2)
        opt2.load_state_dict(loaded["opt"])
        torch.set_rng_state(loaded["cpu_rng"].cpu())
        torch.cuda.set_rng_state(loaded["cuda_rng"].cpu(), device)

        loss2, o2 = run_one_step(model2, ema2, opt2)
        part_names = ("pair", "single", "lw", "coarse")
        reload_diffs = {nm: float((t1 - t2).abs().max()) for nm, t1, t2 in zip(part_names, o1, o2)}
        live_param_diff = max(float((p1 - p2).abs().max()) for p1, p2 in zip(model.parameters(), model2.parameters()))
        ema_param_diff = max(float((p1 - p2).abs().max()) for p1, p2 in zip(ema.parameters(), ema2.parameters()))
        reload_diffs["next_step_loss_abs_diff"] = abs(loss1 - loss2)
        reload_diffs["next_step_live_param_max_diff"] = live_param_diff
        reload_diffs["next_step_ema_param_max_diff"] = ema_param_diff
        max_diff = max(reload_diffs.values())

    # Estimate wallclock for 4x14k + 1x24k = 80k steps on 2x H800 (90% <=512, 10% 1024)
    t512 = next(r["mean_step_s_2micro"] for r in results if r["case"] == "single_512")
    t1024 = next(r["mean_step_s_2micro"] for r in results if r["case"] == "multi_508x2_1024")
    eff_step_s = 0.90 * t512 + 0.10 * t1024
    eta_2gpu_h = (80000 * eff_step_s) / 2.0 / 3600.0
    eta_2gpu_20pct_long_h = (80000 * (0.80 * t512 + 0.20 * t1024)) / 2.0 / 3600.0

    report = {
        "gpu": props.name,
        "gpu_total_gib": round(props.total_memory / (1024**3), 2),
        "n_params": sum(p.numel() for p in model.parameters()),
        "results": results,
        "reload_parity_max_abs_diff": max_diff,
        "reload_parity_by_head": reload_diffs,
        "ckpt_size_mb": round(ckpt_mb, 2),
        "wallclock_estimate_4x14k_plus_24k_on_2xH800": {
            "eff_step_s_10pct_long": round(eff_step_s, 4),
            "total_hours_2xH800_10pct_long": round(eta_2gpu_h, 2),
            "total_hours_2xH800_20pct_long": round(eta_2gpu_20pct_long_h, 2),
        },
    }
    (OUT / "h800_probe_1024_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
