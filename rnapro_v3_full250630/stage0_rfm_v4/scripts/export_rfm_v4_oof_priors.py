#!/usr/bin/env python3
"""Physically Zero-MSA RFMcoFold-v4 OOF & Full Prior Exporter (<=1024 Full + 1025..1500 Right-Aligned 1024/512 Window).

Strict Invariants:
  1. Physically ZERO MSA files/arrays/masks (ZeroMSAGuardV4 hard-asserts 0/0/0/0).
  2. FP32 deterministic inference (NVIDIA_TF32_OVERRIDE=0, allow_tf32=False, depth=4).
  3. Exact user-locked length tiering:
       - layout_len <= 1024: full joint assembly inference (single-chain or multi-chain).
       - 1025 <= layout_len <= 1500: right-aligned 1024/512 sliding window (starts=[0, L-1024]),
         FP32 sum/count overlap averaging, explicit unknown mask (`rfm_valid=False`) on unobserved cross-corner pairs.
       - layout_len > 1500: feature OFF (skipped here; 100% retained in 3D training).
  4. In `oof` mode, fold k checkpoint ONLY exports PDBs whose frozen `folds.jsonl` entry has `fold == k`.
  5. Disk-verifies every emitted `.npz` (symmetry, LW transpose symmetry, finiteness, bounds, SHA-256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
RFM = ROOT / "work_rfmcofold_250630_20261225"
V4_DELTA = PHASE0 / "rfm_v4_features_delta"

sys.path.insert(0, str(PHASE0))
sys.path.insert(0, str(RFM / "src"))

import data_and_sampler_250630 as ds25  # noqa: E402
from export_3d_oof_250630 import build_features, tensors  # noqa: E402
from losses_250630 import row_logits  # noqa: E402
from model_250630 import RFMcoFold, TRANSPOSE_18_IDX  # noqa: E402
from rf250630.layout import Layout  # noqa: E402
import train_rfm_v4_nomsa as tr_v4  # noqa: E402
from train_rfm_v4_nomsa import DIMER_ROOTS, ZeroMSAGuardV4, assemble_v4  # noqa: E402

MSA_POLICY = "PHYSICALLY_DISABLED_ZERO_MSA_V4"
GAP_LEN = 8
MAX_FULL_LEN = 1024
MAX_WIN_LEN = 1500
TRANSPOSE_18_NP = np.asarray(TRANSPOSE_18_IDX, dtype=np.int64)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def norm_rna(s: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(s.upper().split()).replace("T", "U"))


def seq_sha(s: str) -> str:
    return hashlib.sha256(norm_rna(s).encode("ascii")).hexdigest()


def atomic_savez(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def slice_layout_and_features(
    layout: Layout,
    v: Dict[str, Any],
    m: Dict[str, torch.Tensor],
    a: int,
    b: int,
) -> Tuple[Layout, Dict[str, Any], Dict[str, torch.Tensor], np.ndarray]:
    """Slice a full 1025..1500 layout + feature tensors to token range [a, b) (len <= 1024).
    Returns (sub_layout, sub_v, sub_m, global_valid_residue_indices_for_sub_valid)."""
    sub_coords = layout.coordinates[a:b]
    sub_slots = {k: i for i, k in enumerate(sub_coords) if k is not None}
    sub_layout = Layout(
        chains=layout.chains,
        coordinates=sub_coords,
        slots=sub_slots,
        tokens=layout.tokens[a:b],
        valid=layout.valid[a:b],
        chain=layout.chain[a:b],
        relpos=layout.relpos[a:b, a:b],
        pair_type=layout.pair_type[a:b, a:b],
        domain=layout.domain[a:b, a:b],
    )
    sub_v: Dict[str, Any] = {}
    sub_m: Dict[str, torch.Tensor] = {}
    for k, val in v.items():
        if k == "inter_thermo":
            blocks = []
            for sl_i, sl_j, prob, desc in val:
                i0, i1 = max(sl_i.start, a), min(sl_i.stop, b)
                j0, j1 = max(sl_j.start, a), min(sl_j.stop, b)
                if i1 > i0 and j1 > j0:
                    sub_p = prob[i0 - sl_i.start : i1 - sl_i.start, j0 - sl_j.start : j1 - sl_j.start, :]
                    blocks.append((slice(i0 - a, i1 - a), slice(j0 - a, j1 - a), sub_p, desc))
            sub_v[k] = blocks
        elif val.ndim == 2:
            sub_v[k] = val[a:b]
        elif val.ndim == 3:
            sub_v[k] = val[a:b, a:b]
        else:
            raise ValueError(f"Unexpected ndim for feature {k}: {val.shape}")
    for k, mask in m.items():
        if mask.ndim == 1:
            sub_m[k] = mask[a:b]
        elif mask.ndim == 2:
            sub_m[k] = mask[a:b, a:b]
        else:
            raise ValueError(f"Unexpected ndim for mask {k}: {mask.shape}")

    # Global residue index (0..N_res-1) for every valid (non-gap) token in [a, b)
    valid_prefix = torch.cumsum(layout.valid.long(), dim=0) - 1
    g_res_idx = valid_prefix[a:b][sub_layout.valid].cpu().numpy().astype(np.int64)
    return sub_layout, sub_v, sub_m, g_res_idx


@torch.no_grad()
def infer_assembly(
    model: RFMcoFold,
    chains: List[Dict[str, Any]],
    feat_index: Path,
    fit: dict,
    guard: ZeroMSAGuardV4,
    device: torch.device,
    temp_T: float = 1.0,
) -> Dict[str, Any]:
    """Run FP32 RFM-v4 inference (full for <=1024, right-aligned 1024/512 window for 1025..1500)."""
    clens = [len(c["sequence"]) for c in chains]
    n_res = sum(clens)
    layout_len = n_res + GAP_LEN * (len(chains) - 1)
    assert 1 <= layout_len <= MAX_WIN_LEN, f"Unexpected layout_len {layout_len}"

    row_in = {"chains": [{"id": c["id"], "sequence": c["sequence"]} for c in chains]}
    tape = ds25.slot(0, 0, 0, eval_mode=True)
    layout, v, m = assemble_v4(row_in, feat_index, fit, tape, device, shuffle=False)
    guard.audit_batch(v, m)
    assert len(layout.tokens) == layout_len

    if layout_len <= MAX_FULL_LEN:
        pred = model(layout, v, m, depth=4)
        data = tensors(layout, pred, temp_T)
        data["window_mode"] = "full"
        data["window_starts"] = np.asarray([0], dtype=np.int32)
        data["window_bits"] = np.ones((n_res,), dtype=np.uint8)
        return data

    # Right-aligned 1024/512 sliding window with FP32 sum/count overlap averaging & explicit unknown mask
    starts = [0, layout_len - MAX_FULL_LEN]
    p_sum = np.zeros((n_res, n_res), dtype=np.float32)
    lw_sum = np.zeros((n_res, n_res, 18), dtype=np.float32)
    pair_cnt = np.zeros((n_res, n_res), dtype=np.uint8)
    ent_sum = np.zeros((n_res,), dtype=np.float32)
    res_cnt = np.zeros((n_res,), dtype=np.uint8)
    win_bits = np.zeros((n_res,), dtype=np.uint8)

    for w_idx, a in enumerate(starts):
        b = a + MAX_FULL_LEN
        sub_layout, sub_v, sub_m, g_idx = slice_layout_and_features(layout, v, m, a, b)
        guard.audit_batch(sub_v, sub_m)
        pred = model(sub_layout, sub_v, sub_m, depth=4)
        pair, single, lw, _ = pred
        q = (row_logits(pair, single, sub_layout.domain) / float(temp_T)).softmax(-1)
        ent = -torch.special.xlogy(q, q).sum(-1)
        p_mat = (q[:, 1:] * q[:, 1:].T).sqrt()
        ix = sub_layout.valid
        p_sub = p_mat[ix][:, ix].detach().float().cpu().numpy()
        lw_sub = lw[ix][:, ix].float().sigmoid().detach().cpu().numpy()
        ent_sub = ent[ix].detach().float().cpu().numpy()

        p_sum[np.ix_(g_idx, g_idx)] += p_sub
        lw_sum[np.ix_(g_idx, g_idx)] += lw_sub
        pair_cnt[np.ix_(g_idx, g_idx)] += 1
        ent_sum[g_idx] += ent_sub
        res_cnt[g_idx] += 1
        win_bits[g_idx] |= (1 << w_idx)

    assert res_cnt.min() >= 1, "Uncovered residue in right-aligned 1024/512 window!"
    valid = pair_cnt > 0
    np.fill_diagonal(valid, False)
    p_avg = np.zeros_like(p_sum)
    lw_avg = np.zeros_like(lw_sum)
    np.divide(p_sum, pair_cnt.astype(np.float32), out=p_avg, where=valid)
    np.divide(lw_sum, pair_cnt.astype(np.float32)[..., None], out=lw_avg, where=valid[..., None])
    # Enforce exact symmetry after FP32 averaging
    p_avg = 0.5 * (p_avg + p_avg.T)
    lw_avg = 0.5 * (lw_avg + np.transpose(lw_avg, (1, 0, 2))[:, :, TRANSPOSE_18_NP])
    ent_avg = ent_sum / res_cnt.astype(np.float32)

    data = build_features(p_avg, lw_avg, clens, valid, ent_avg)
    data["window_mode"] = "window_1024_512_right"
    data["window_starts"] = np.asarray(starts, dtype=np.int32)
    data["window_bits"] = win_bits
    return data


def verify_npz_v4(path: Path, clens: List[int], expected_teacher: str, expected_model_sha: str) -> str:
    fsha = sha_file(path)
    n = sum(clens)
    cids = np.repeat(np.arange(len(clens)), clens)
    exp_inter = (cids[:, None] != cids[None, :]).astype(np.float32)
    with np.load(path, allow_pickle=False) as z:
        assert str(z["msa_policy"].item()) == MSA_POLICY
        assert str(z["teacher"].item()) == expected_teacher
        assert str(z["model_sha256"].item()) == expected_model_sha
        rp = z["rfm_pair"].astype(np.float32)
        rv = z["rfm_valid"]
        assert rp.shape == (n, n, 24) and rv.shape == (n, n) and rv.dtype == np.bool_
        assert np.isfinite(rp).all() and np.array_equal(rv, rv.T) and (not rv.diagonal().any())
        p = rp[:, :, 0]
        lw = rp[:, :, 1:19]
        assert np.all((p >= 0.0) & (p <= 1.0)) and np.all((lw >= 0.0) & (lw <= 1.0))
        assert np.allclose(p, p.T, atol=2e-3)
        assert np.allclose(rp[:, :, 20], exp_inter, atol=1e-5)
        lw_t = np.transpose(lw, (1, 0, 2))[:, :, TRANSPOSE_18_NP]
        assert np.allclose(lw, lw_t, atol=2e-3)
        # Ensure unobserved pairs in windowed mode carry zero signal
        if not rv.all():
            unobs = ~rv
            np.fill_diagonal(unobs, False)
            if unobs.any():
                assert float(np.abs(p[unobs]).max()) == 0.0
                assert float(np.abs(lw[unobs]).max()) == 0.0
    return fsha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--teacher", type=str, required=True, choices=["fold0", "fold1", "fold2", "fold3", "full"])
    ap.add_argument("--mode", type=str, required=True, choices=["oof", "full"])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--thermo-fit", type=Path, required=True)
    ap.add_argument("--feat-index", type=Path, default=V4_DELTA / "feature_index_v4_nomsa.json")
    ap.add_argument("--extra-dimer-dir", type=Path, action="append", default=[], help="Additional read-only dimer cache directories (e.g. host_dimer592/dimer_delta)")
    ap.add_argument("--temp-T", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    if args.mode == "oof":
        assert args.teacher.startswith("fold"), "OOF mode requires teacher in fold0..fold3"
        target_fold = int(args.teacher[-1])
    else:
        assert args.teacher == "full", "Full mode requires teacher=full"
        target_fold = -1

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    if args.extra_dimer_dir:
        extra_resolved = []
        for ed in args.extra_dimer_dir:
            ed_res = ed.resolve()
            if not ed_res.is_dir():
                raise FileNotFoundError(f"Missing --extra-dimer-dir: {ed_res}")
            if ed_res not in tr_v4.DIMER_ROOTS:
                extra_resolved.append(ed_res)
        if extra_resolved:
            tr_v4.DIMER_ROOTS = tuple(tr_v4.DIMER_ROOTS) + tuple(extra_resolved)

    t0 = time.perf_counter()
    guard = ZeroMSAGuardV4()
    guard.install()

    fold_by_pdb: Dict[str, int] = {}
    for ln in args.folds.open():
        if not ln.strip():
            continue
        o = json.loads(ln)
        fold_by_pdb[o["pdb_id"].lower()] = int(o["fold"])

    targets: List[dict] = []
    for ln in args.catalog.open():
        if not ln.strip():
            continue
        c = json.loads(ln)
        p = c["pdb_id"].lower()
        if args.mode == "oof" and fold_by_pdb[p] != target_fold:
            continue
        if int(c["rna_layout_len"]) > MAX_WIN_LEN:
            continue
        targets.append(c)
    targets.sort(key=lambda x: (-int(x["rna_layout_len"]), x["pdb_id"].lower()))
    my_targets = targets[args.shard_idx :: args.num_shards]

    ckpt_sha = sha_file(args.ckpt)
    fit = json.loads(args.thermo_fit.read_text())
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    from guard351 import check_source
    check_source(args.teacher, ck, fit, args.feat_index, args.folds, catalog=args.catalog)
    if not 1.0 <= args.temp_T <= 4.0 or not 0 <= args.shard_idx < args.num_shards:
        raise ValueError("temperature/shard outside bounds")
    model = RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    del ck

    out_dir = args.out_dir
    npz_dir = out_dir / "assemblies" / args.teacher
    npz_dir.mkdir(parents=True, exist_ok=True)

    # Ensure feat_index has empty list fallback for any <4nt ultra-short chain without mutating master index
    fidx_map = json.loads(args.feat_index.read_text())
    missing_short = 0
    for c in my_targets:
        for ch in c["rna_chains"]:
            ns = norm_rna(ch["sequence"])
            sh = seq_sha(ns)
            if sh not in fidx_map:
                assert len(ns) < 4, f"Missing feature for >=4nt chain {c['pdb_id']} L={len(ns)} {sh}"
                fidx_map[sh] = []
                missing_short += 1
    local_fidx = out_dir / f"_fidx_{args.teacher}_s{args.shard_idx}.json"
    local_fidx.write_text(json.dumps(fidx_map) + "\n")

    bindings: Dict[str, Dict[str, Any]] = {}
    n_full = 0
    n_win = 0
    for idx, c in enumerate(my_targets, 1):
        pdb = c["pdb_id"].lower()
        chains = []
        for ch in sorted(c["rna_chains"], key=lambda x: int(x["asym_id_int"])):
            ns = norm_rna(ch["sequence"])
            chains.append({
                "id": f"A{int(ch['asym_id_int'])}",
                "asym_id_int": int(ch["asym_id_int"]),
                "sequence": ns,
                "seq_sha256": seq_sha(ns),
                "length": len(ns),
                "orig_positions": list(range(1, len(ns) + 1)),
            })
        clens = [x["length"] for x in chains]
        data = infer_assembly(model, chains, local_fidx, fit, guard, device, temp_T=args.temp_T)
        if data["window_mode"] == "full":
            n_full += 1
        else:
            n_win += 1

        mapping = [(ch["id"], pos1) for ch in chains for pos1 in ch["orig_positions"]]
        out_p = npz_dir / f"{pdb}.npz"
        atomic_savez(
            out_p,
            {
                "rfm_pair": data["rfm_pair"].astype(np.float16),
                "rfm_seq": data["rfm_seq"].astype(np.float16),
                "rfm_valid": data["rfm_valid"].astype(bool),
                "seq_valid": data["seq_valid"].astype(bool),
                "entropy": data["entropy"].astype(np.float32),
                "window_mode": np.asarray(data["window_mode"]),
                "window_starts": data["window_starts"],
                "window_bits": data["window_bits"],
                "residue_map": np.asarray(json.dumps(mapping)),
                "chain_order": np.asarray(json.dumps([ch["id"] for ch in chains])),
                "chain_shas": np.asarray(json.dumps([ch["seq_sha256"] for ch in chains])),
                "teacher": np.asarray(args.teacher),
                "model_sha256": np.asarray(ckpt_sha),
                "temp_T": np.asarray(args.temp_T, dtype=np.float32),
                "pdb_id": np.asarray(pdb),
                "version": np.asarray("250630.v4_nomsa"),
                "msa_policy": np.asarray(MSA_POLICY),
            },
        )
        fsha = verify_npz_v4(out_p, clens, args.teacher, ckpt_sha)
        bindings[pdb] = {
            "pdb_id": pdb,
            "teacher": args.teacher,
            "mode": args.mode,
            "window_mode": data["window_mode"],
            "window_starts": data["window_starts"].tolist(),
            "model_sha256": ckpt_sha,
            "temp_T": float(args.temp_T),
            "npz_path": str(out_p.resolve()),
            "file_sha256": fsha,
            "src_indices_in_target_order": list(range(len(chains))),
            "target_asym_id_ints": [ch["asym_id_int"] for ch in chains],
            "target_chain_lengths": clens,
            "target_chain_order": [ch["id"] for ch in chains],
            "target_chain_shas": [ch["seq_sha256"] for ch in chains],
        }
        if idx % 200 == 0 or idx == len(my_targets):
            print(
                f"[EXPORT {args.teacher} s{args.shard_idx}/{args.num_shards}] {idx}/{len(my_targets)} "
                f"(full={n_full} win={n_win}) {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    snap = guard.snapshot()
    assert snap["msa_files_opened"] == 0 and snap["msa_arrays_loaded"] == 0 and snap["msa_nonzero_mask_count"] == 0 and snap["msa_nonzero_value_count"] == 0
    local_fidx.unlink(missing_ok=True)
    shard_out = out_dir / f"bindings_{args.mode}_{args.teacher}_s{args.shard_idx}of{args.num_shards}.json"
    shard_out.write_text(json.dumps({
        "teacher": args.teacher,
        "mode": args.mode,
        "model_sha256": ckpt_sha,
        "temp_T": float(args.temp_T),
        "n_exported": len(bindings),
        "n_full": n_full,
        "n_window": n_win,
        "missing_lt4_chains": missing_short,
        "dimer_roots": [str(r) for r in tr_v4.DIMER_ROOTS],
        "nomsa_telemetry": snap,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bindings": bindings,
    }, indent=2, sort_keys=True) + "\n")
    print(f"[DONE {args.teacher} s{args.shard_idx}/{args.num_shards}] {len(bindings)} assemblies -> {shard_out}", flush=True)


if __name__ == "__main__":
    main()
