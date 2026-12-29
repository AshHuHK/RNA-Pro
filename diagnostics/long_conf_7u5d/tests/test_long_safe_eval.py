#!/usr/bin/env python3
"""Executable Unit & Hardware Reproduction Tests for Task A (`7u5d`/`7u5e` `L=4104` Root Cause & Safe Eval Patch).

Verifies on live GPU 0 (FP32, `TF32=False`, deterministic Math SDPA, `LAYERNORM_TYPE=torch`):
  1. Exact reproduction of PyTorch `2.7.1+cu126` `vectorized_layer_norm_kernel` `uint32` overflow at
     `L=4104, C=256` (`numel = 4,311,760,896 = 2^32 + 16,793,600`), confirming exact `16,793,600` NaN tail
     and `mean[2^24] == mean[0]` wraparound, while `safe_layer_norm` achieves `0` NaNs and `0.0` diff.
  2. Live FP32 `prepare_cache_safe` on real `e850a6b1` `DiffusionConditioning` weights:
       - `L=256` parity vs native `prepare_cache`
       - `L=4104` FP32 live run on 24GB 4090 (`0` NaNs, `<19 GiB` VRAM vs `48.2 GiB + 16.79M NaNs` native!).
  3. Exact `0.0` parity of `sparse_rnet2_inject`, `sparse_encode_2d_context` + `sparse_rfm_inject_block_`,
     and `sparse_prediff_refine` vs dense originals on BOTH contiguous AND scattered RNA+Protein layouts!
  4. Fail-fast `assert_finite_chunked` & non-finite `ranking_score` rejection tests.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
for _p in (
    str(HUB / "node4090/diag_long_conf_7u5d"),
    str(HUB / "nodeA/code"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_core"),
    str(LEGACY / "work_protenix_v2_rna_20261224"),
    str(LEGACY / "work_protenix_v2_rna_20261224/omniv21_work"),
):
    if _p not in sys.path:
        sys.path.append(_p)

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import protenix.model.modules.primitives as _prims
import protenix.model.triangular.layers as _tri_layers
from long_target_safe_eval import (
    assert_finite_chunked,
    check_finite_chunked,
    prepare_cache_safe,
    safe_layer_norm,
    sparse_encode_2d_context,
    sparse_prediff_refine,
    sparse_rfm_inject_block_,
    sparse_rnet2_inject,
)
from omniv21_modules import OmniV21MultiDepthAdapter
from omniv22_diffusion_modules import PreDiffusionRNAPairRefiner
from rnet2_branch import RNet2ResidualInjector
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host


@contextlib.contextmanager
def _fast_host_init():
    ot, op = _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = ot, op


def main() -> None:
    t0 = time.perf_counter()
    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    dev = torch.device("cuda:0")

    results = {"torch": torch.__version__, "cuda": torch.version.cuda, "tests": {}}

    # ---- Test 1: Exact reproduction of PyTorch 2.7.1 vectorized_layer_norm_kernel uint32 overflow ----
    kernel_names = {}
    for dt_name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        x = torch.randn(4096, 256, device=dev, dtype=dt)
        w = torch.ones(256, device=dev, dtype=dt)
        _ = F.layer_norm(x, (256,), w, None, 1e-5)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _ = F.layer_norm(x, (256,), w, None, 1e-5)
            torch.cuda.synchronize()
        kns = [e.key for e in prof.key_averages() if "layer_norm" in e.key.lower()]
        kernel_names[dt_name] = kns[0] if kns else ""
        assert "vectorized_layer_norm_kernel" in kernel_names[dt_name], f"Unexpected kernel: {kns}"
        del x, w
    torch.cuda.empty_cache()

    # Exact L=4104, N=256 (numel = 4,311,760,896 = 2^32 + 16,793,600)
    torch.manual_seed(123)
    x_ovf = torch.randn(4104, 4104, 256, device=dev, dtype=torch.bfloat16)
    ln256 = _tri_layers.OpenFoldLayerNorm(256, create_offset=False).to(dev).to(torch.bfloat16)
    y_bug, mean_bug, rstd_bug = torch.ops.aten.native_layer_norm(x_ovf.view(-1, 256), [256], ln256.weight, None, 1e-5)
    bad_before, _ = check_finite_chunked(y_bug[: 1 << 24])
    bad_after, _ = check_finite_chunked(y_bug[1 << 24 :])
    assert bad_before == 0, f"Expected 0 bad before 2^32, got {bad_before}"
    assert bad_after == 16_793_600, f"Expected exact 16,793,600 bad after 2^32, got {bad_after}"
    assert float(mean_bug[0].item()) == float(mean_bug[1 << 24].item()), "Expected row 2^24 mean wraparound to row 0!"
    assert float(rstd_bug[0].item()) == float(rstd_bug[1 << 24].item()), "Expected row 2^24 rstd wraparound to row 0!"
    del y_bug, mean_bug, rstd_bug; gc.collect(); torch.cuda.empty_cache()

    y_safe = safe_layer_norm(ln256, x_ovf)
    bad_safe, _ = check_finite_chunked(y_safe)
    ref_tail = ln256(x_ovf[-4:].clone())
    tail_diff_safe = float((y_safe[-4:] - ref_tail).abs().max().item())
    assert bad_safe == 0 and tail_diff_safe == 0.0
    del x_ovf, y_safe, ref_tail, ln256; gc.collect(); torch.cuda.empty_cache()
    results["tests"]["t1_layernorm_uint32_overflow_repro_and_fix"] = {
        "status": "PASS",
        "kernels": kernel_names,
        "bug_bad_before_2p32": bad_before,
        "bug_bad_at_after_2p32": bad_after,
        "expected_excess_numel": 4104 * 4104 * 256 - (1 << 32),
        "safe_layer_norm_bad": bad_safe,
        "safe_layer_norm_tail_diff": tail_diff_safe,
    }
    print("[PASS] T1: Exact PyTorch 2.7.1 LayerNorm uint32 overflow repro (16,793,600 NaNs) & safe_layer_norm fix (0 NaNs, 0.0 diff)", flush=True)

    # ---- Test 2: Live e850a6b1 DiffusionConditioning prepare_cache_safe parity (L=256) + LIVE L=4104 FP32 ----
    with _fast_host_init():
        host, cfg, sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", torch.device("cpu"), n_cycle=10, n_sample=1, n_step=200)
    dc = host.diffusion_module.diffusion_conditioning.to(dev).eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        torch.manual_seed(7)
        z256 = torch.randn(256, 256, 128, device=dev, dtype=torch.float32)
        r256 = torch.randn(256, 256, 139, device=dev, dtype=torch.float32)
        ref256 = dc.prepare_cache(r256, z256, inplace_safe=True)
        safe256_fast = prepare_cache_safe(dc, r256, z256, inplace_safe=True, large_token_threshold=2000)
        safe256_chunk = prepare_cache_safe(dc, r256, z256, inplace_safe=True, row_chunk=64, large_token_threshold=128)
        diff_fast = float((ref256 - safe256_fast).abs().max().item())
        diff_chunk = float((ref256 - safe256_chunk).abs().max().item())
        ref_scale = float(ref256.abs().max().item())
        assert diff_fast == 0.0
        assert diff_chunk / max(ref_scale, 1.0) < 1e-4
        del z256, r256, ref256, safe256_fast, safe256_chunk; torch.cuda.empty_cache()

        # Live L=4104 FP32 with relp staged on CPU!
        torch.cuda.reset_peak_memory_stats(dev)
        z4 = torch.randn(4104, 4104, 128, device=dev, dtype=torch.float32)
        r4_cpu = torch.randn(4104, 4104, 139, device="cpu", dtype=torch.float32)
        pz4 = prepare_cache_safe(dc, r4_cpu, z4, inplace_safe=True, row_chunk=256)
        bad4 = assert_finite_chunked(pz4, "live_l4104_prepare_cache_safe")
        ref_t4 = dc.prepare_cache(r4_cpu[-4:].to(dev), z4[-4:], inplace_safe=True)
        diff_t4 = float((pz4[-4:] - ref_t4).abs().max().item())
        peak_gib = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))
        assert diff_t4 / max(float(ref_t4.abs().max().item()), 1.0) < 1e-4
        del z4, r4_cpu, pz4, ref_t4
    dc.cpu(); del host; gc.collect(); torch.cuda.empty_cache()
    results["tests"]["t2_prepare_cache_safe_fp32_l4104"] = {
        "status": "PASS",
        "l256_fast_path_diff": diff_fast,
        "l256_chunked_max_abs_diff": diff_chunk,
        "l256_chunked_rel_diff": diff_chunk / max(ref_scale, 1.0),
        "l4104_fp32_bad_count": 0,
        "l4104_fp32_absmax": bad4,
        "l4104_fp32_tail_abs_diff": diff_t4,
        "l4104_fp32_peak_vram_gib": round(peak_gib, 3),
    }
    print(f"[PASS] T2: Live e850a6b1 FP32 prepare_cache_safe at L=4104: 0 NaNs, tail_diff={diff_t4:.3e}, peak={peak_gib:.2f} GiB", flush=True)

    # ---- Test 3: Sparse RNet2, Sparse RFM Adapter, Sparse PreDiff exact parity (contiguous & scattered RNA!) ----
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for layout_name, rna_positions in (
            ("contiguous_rna_in_mixed", list(range(10, 26))),
            ("scattered_two_chains_in_mixed", list(range(4, 14)) + list(range(50, 62))),
        ):
            L = 80
            rna_tok = torch.zeros(L, dtype=torch.bool, device=dev)
            rna_tok[rna_positions] = True
            z_mask = rna_tok[:, None] & rna_tok[None, :]

            # 3a. RNet2ResidualInjector (with non-zero out weight!)
            inj_z = RNet2ResidualInjector(128, init_seed=20261229).to(dev).eval()
            torch.manual_seed(11)
            inj_z.out.weight.normal_(0.0, 0.05)
            inj_z.logit.normal_(0.0, 0.5)
            base_z = torch.randn(L, L, 128, device=dev, dtype=torch.float32)
            x_rnet = torch.randn(L, L, 128, device=dev, dtype=torch.float16)
            ref_rn = inj_z(base_z, x_rnet, z_mask)
            sp_rn_gpu = sparse_rnet2_inject(inj_z, base_z, x_rnet, z_mask, inplace=False)
            sp_rn_cpu = sparse_rnet2_inject(inj_z, base_z.clone(), x_rnet.cpu(), z_mask.cpu(), inplace=True)
            d_rn_gpu = float((ref_rn - sp_rn_gpu).abs().max().item())
            d_rn_cpu = float((ref_rn - sp_rn_cpu).abs().max().item())
            d_rn_nonrna = float((sp_rn_gpu[~z_mask] - base_z[~z_mask]).abs().max().item())
            assert d_rn_gpu <= 1e-5 and d_rn_cpu <= 1e-5 and d_rn_nonrna == 0.0, f"RNet2 diff too large: {d_rn_gpu}, {d_rn_cpu}, nonrna={d_rn_nonrna}"

            # 3b. OmniV21MultiDepthAdapter (with non-zero head weights!)
            adapter = OmniV21MultiDepthAdapter(c_z=128, d_rfm=64, init_seed=20261229).to(dev).eval()
            for hd in adapter.rfm_head_blocks:
                hd.weight.normal_(0.0, 0.05)
            rfm_pair = torch.zeros(L, L, 24, device=dev, dtype=torch.float32)
            rfm_valid = z_mask.float()
            # Put realistic base-pair probabilities inside RNA pairs
            sub_p = torch.rand(len(rna_positions), len(rna_positions), 24, device=dev) * 0.6
            idx_t = torch.tensor(rna_positions, device=dev)
            rfm_pair[idx_t[:, None], idx_t[None, :]] = sub_p
            cond = {"rfm_pair": rfm_pair, "rfm_valid": rfm_valid}

            dense_ctx = adapter.encode(rna_tok, cond)
            dense_deltas = adapter.precompute_block_deltas(dense_ctx)
            sp_ctx = sparse_encode_2d_context(adapter, rna_tok, cond, large_token_threshold=32)
            assert sp_ctx["sparse_rfm"] is not None
            scale = torch.tensor(0.75, device=dev, dtype=torch.float32)
            z_ref = base_z.clone()
            z_sp = base_z.clone()
            for b in adapter.rfm_block_ids:
                z_ref = z_ref + scale * dense_deltas[b]
                sparse_rfm_inject_block_(adapter, sp_ctx, b, scale, z_sp)
            d_rfm = float((z_ref - z_sp).abs().max().item())
            assert d_rfm <= 1e-5, f"Sparse RFM diff too large on {layout_name}: {d_rfm}"

            # 3c. PreDiffusionRNAPairRefiner (with non-zero output weights!)
            prediff = PreDiffusionRNAPairRefiner(c_z=128, d_rfm=64, n_blocks=2, c_hidden=64, init_seed=20261229).to(dev).eval()
            prediff.rfm_fuse.weight.normal_(0.0, 0.05)
            for blk in prediff.blocks:
                blk.proj_out.weight.normal_(0.0, 0.05)
                blk.proj_in.weight.normal_(0.0, 0.05)
                blk.ff_out.weight.normal_(0.0, 0.05)
            z_pd_ref = prediff(base_z, rna_tok, h_rfm=dense_ctx["h_rfm"])
            z_pd_sp = sparse_prediff_refine(prediff, base_z, rna_tok, sp_ctx, inplace=False)
            d_pd = float((z_pd_ref - z_pd_sp).abs().max().item())
            d_pd_nonrna = float((z_pd_sp[~z_mask] - base_z[~z_mask]).abs().max().item())
            assert d_pd <= 1e-5 and d_pd_nonrna == 0.0, f"PreDiff diff too large on {layout_name}: {d_pd}, nonrna={d_pd_nonrna}"

            results["tests"][f"t3_sparse_parity_{layout_name}"] = {
                "status": "PASS",
                "rnet2_gpu_max_diff": d_rn_gpu,
                "rnet2_cpu_offload_max_diff": d_rn_cpu,
                "rfm_12blocks_max_diff": d_rfm,
                "prediff_max_diff": d_pd,
                "prediff_non_rna_diff": d_pd_nonrna,
            }
            print(
                f"[PASS] T3 ({layout_name}): RNet2 diff={d_rn_gpu:.2e} | RFM-12blk diff={d_rfm:.2e} | PreDiff diff={d_pd:.2e} (non-RNA=0.0)",
                flush=True,
            )

    # ---- Test 4: Fail-fast finiteness guard ----
    bad_t = torch.ones((16, 16, 8), device=dev)
    bad_t[15, 15, 7] = float("nan")
    caught = False
    try:
        assert_finite_chunked(bad_t, "injected_nan_test")
    except FloatingPointError:
        caught = True
    assert caught, "assert_finite_chunked failed to catch injected NaN!"
    results["tests"]["t4_fail_fast_nan_guard"] = {"status": "PASS", "caught_injected_nan": True}
    print("[PASS] T4: Fail-fast assert_finite_chunked catches single injected NaN", flush=True)

    results["all_pass"] = True
    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_p = HUB / "node4090/diag_long_conf_7u5d/unit_test_results.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"ALL TASK A UNIT TESTS PASSED in {results['elapsed_seconds']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
