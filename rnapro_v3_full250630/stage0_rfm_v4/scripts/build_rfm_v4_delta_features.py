#!/usr/bin/env python3
"""Build ONLY the missing RFMcoFold-v4 non-MSA chain features (432 chains <=1500) + missing multi-chain dimers.

Strictly read-only on upstream caches (`nomsa_feature_cache`, `nomsa_dimer_cache`, `preview/catalog.jsonl`).
Writes ONLY into `$HUB/phase0_full250630/rfm_v4_features_delta/`.
Enforces physically ZERO MSA arrays (`{emb, reactivity, ens_res, ens_pair}` ONLY!).
For 1025 <= L <= 1500, applies right-aligned 1024/512 sliding window (`[0, L-1024]`) with FP32 sum/count
overlap averaging for RiNALMo (`emb`) and RibonanzaNet2 (`reactivity`), matching FINAL v3 contract.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
# Ensure ViennaRNA 2.7.2 binaries are on PATH
VIENNA_BIN = "/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/vienna/bin"
os.environ["PATH"] = f"{VIENNA_BIN}:{os.environ.get('PATH', '')}"

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
DEP = ROOT / "RFMcoFold_deployment_20261202"
V4_SRC = ROOT / "RFMcoFold_K4_thermo_fdrop_20261208/src"
NOMSA_VAULT = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa"
NOMSA_IDX = NOMSA_VAULT / "feature_index_nomsa.json"
NOMSA_DIMER = NOMSA_VAULT / "nomsa_dimer_cache"
SHARDS = HUB / "phase0_full250630/stage0_shards"
P346 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview"
OUT = HUB / "phase0_full250630/rfm_v4_features_delta"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def window_starts_right(L: int, win: int = 1024, max_stride: int = 512) -> List[int]:
    if L <= win:
        return [0]
    starts = list(range(0, L - win, max_stride))
    if not starts or starts[-1] != L - win:
        starts.append(L - win)
    return starts


def run_neural_gpu(rows: List[dict], device: str, neural_dir: Path, shard_idx: int = 0, num_shards: int = 1) -> None:
    import torch

    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            # extract.py explicitly sets use_flash_attn=False; stub only satisfies top-level import
            sys.modules["flash_attn"] = types.SimpleNamespace(
                flash_attn_varlen_qkvpacked_func=None,
                flash_attn_qkvpacked_func=None,
            )

    sys.path.insert(0, str(DEP / "ribonanza"))
    rn = _load_module("rn_v4", DEP / "ribonanza/extract.py")
    ri = _load_module("ri_v4", DEP / "rinalmo/extract.py")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ribo = rn.load_model(device)
    rinalmo, alphabet = ri.load_model(device)
    neural_dir.mkdir(parents=True, exist_ok=True)

    # 3-chain numerical parity check on shard 0 against existing nomsa_feature_cache!
    if shard_idx == 0:
        nomsa_idx = json.loads(NOMSA_IDX.read_text())
        checked = 0
        max_emb_diff = 0.0
        max_react_diff = 0.0
        with torch.inference_mode():
            for ln in (P346 / "catalog.jsonl").open():
                if checked >= 3:
                    break
                obj = json.loads(ln)
                for ch in obj.get("rna_chains", []):
                    sh = ch["seq_sha256"]
                    seq = ch["sequence"]
                    if sh in nomsa_idx and 16 <= len(seq) <= 128:
                        ref_p = nomsa_idx[sh][0] if isinstance(nomsa_idx[sh], list) else nomsa_idx[sh]
                        with np.load(ref_p, allow_pickle=False) as ref:
                            if "emb" not in ref.files or "reactivity" not in ref.files:
                                continue
                            clean_ri = "".join(c if c in "ACGUNRYSWKMBDHV" else "N" for c in seq)
                            toks = torch.tensor([alphabet.encode(clean_ri)], device=device)
                            e = rinalmo(toks)["representation"][0, 1:-1].float().cpu().numpy().astype(np.float16)
                            r = rn.predict(ribo, seq, device).astype(np.float16)
                            ed = float(np.abs(e.astype(np.float32) - ref["emb"].astype(np.float32)).max())
                            rd = float(np.abs(r.astype(np.float32) - ref["reactivity"].astype(np.float32)).max())
                            max_emb_diff = max(max_emb_diff, ed)
                            max_react_diff = max(max_react_diff, rd)
                            checked += 1
                            break
        print(f"[Parity-3 Check] checked={checked} max_emb_diff={max_emb_diff:.6f} max_react_diff={max_react_diff:.6f}", flush=True)
        assert checked == 3 and max_emb_diff < 5e-3 and max_react_diff < 5e-3, f"Parity failed! {max_emb_diff}, {max_react_diff}"

    my_rows = [r for i, r in enumerate(rows) if i % num_shards == shard_idx]
    t0 = time.monotonic()
    done = 0
    with torch.inference_mode():
        for rec in my_rows:
            sha = rec["seq_sha256"]
            seq = rec["sequence"]
            L = len(seq)
            out_p = neural_dir / f"{sha}.npz"
            if out_p.is_file():
                done += 1
                continue

            starts = window_starts_right(L, 1024, 512)
            emb_sum = np.zeros((L, 1280), dtype=np.float32)
            react_sum = np.zeros((L, 10), dtype=np.float32)
            cnt = np.zeros((L, 1), dtype=np.float32)

            for st in starts:
                ed = min(L, st + 1024)
                sub = seq[st:ed]
                clean_ri = "".join(c if c in "ACGUNRYSWKMBDHV" else "N" for c in sub)
                toks = torch.tensor([alphabet.encode(clean_ri)], device=device)
                e = rinalmo(toks)["representation"][0, 1:-1].float().cpu().numpy()
                r = rn.predict(ribo, sub, device).astype(np.float32)
                assert e.shape == (len(sub), 1280) and np.isfinite(e).all(), f"Bad emb {sha} {st}:{ed}"
                assert r.shape == (len(sub), 10) and np.isfinite(r).all(), f"Bad react {sha} {st}:{ed}"
                emb_sum[st:ed] += e
                react_sum[st:ed] += r
                cnt[st:ed] += 1.0
                if len(sub) > 400:
                    del toks, e, r
                    torch.cuda.empty_cache()

            assert (cnt > 0).all()
            emb = (emb_sum / cnt).astype(np.float16)
            react = (react_sum / cnt).astype(np.float16)
            atomic_savez(out_p, {"emb": emb, "reactivity": react})
            done += 1
            if done % 50 == 0 or done == len(my_rows):
                print(f"[Neural {device} s{shard_idx}/{num_shards}] {done}/{len(my_rows)} ({time.monotonic()-t0:.1f}s)", flush=True)


def _vienna_worker(task: Tuple[str, str, str]) -> str:
    sha, seq, out_path = task
    out_p = Path(out_path)
    if out_p.is_file():
        return sha
    sys.path.insert(0, str(V4_SRC))
    from rfmcofold.vienna_provider import ensemble

    pair, res = ensemble(seq)
    assert pair.shape == (len(seq), len(seq)) and res.shape == (len(seq), 5), f"Bad shape {sha}"
    assert np.isfinite(pair).all() and np.isfinite(res).all(), f"Non-finite vienna {sha}"
    atomic_savez(out_p, {"ens_pair": pair.astype(np.float16), "ens_res": res.astype(np.float16)})
    return sha


def _dimer_worker(task: Tuple[str, str, str]) -> Tuple[str, str]:
    a, b, cache_dir = task
    sys.path.insert(0, str(V4_SRC))
    from rfmcofold import thermo_cache

    key = thermo_cache.key_for(a, b)
    # Check existing nomsa_dimer_cache first
    old_p = NOMSA_DIMER / key[:2] / f"{key}.npz"
    dst = Path(cache_dir) / key[:2] / f"{key}.npz"
    if dst.is_file():
        return key, "exists"
    if old_p.is_file():
        return key, "in_old_nomsa"
    thermo_cache.ensure(Path(cache_dir), a, b)
    return key, "computed"


def merge_chain_features(rows: List[dict], neural_dir: Path, vienna_dir: Path, merged_dir: Path) -> Dict[str, str]:
    merged_dir.mkdir(parents=True, exist_ok=True)
    new_map: Dict[str, str] = {}
    for rec in rows:
        sha = rec["seq_sha256"]
        L = rec["length"]
        out_p = merged_dir / f"{sha}.npz"
        if not out_p.is_file():
            with np.load(neural_dir / f"{sha}.npz", allow_pickle=False) as zn, \
                 np.load(vienna_dir / f"{sha}.npz", allow_pickle=False) as zv:
                emb = zn["emb"]
                react = zn["reactivity"]
                ep = zv["ens_pair"]
                er = zv["ens_res"]
                assert emb.shape == (L, 1280) and react.shape == (L, 10)
                assert ep.shape == (L, L) and er.shape == (L, 5)
                assert all(np.isfinite(x).all() for x in (emb, react, ep, er))
                # Physically ZERO MSA keys!
                atomic_savez(out_p, {
                    "emb": emb,
                    "reactivity": react,
                    "ens_pair": ep,
                    "ens_res": er,
                })
        new_map[sha] = [str(out_p.resolve())]
    return new_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["neural", "cpu", "merge", "all"], default="all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (SHARDS / "rfm_v4_missing_chains.jsonl").open() if l.strip()]
    rows.sort(key=lambda r: (r["length"], r["seq_sha256"]))
    neural_dir = OUT / "neural"
    vienna_dir = OUT / "vienna"
    merged_dir = OUT / "chains_nomsa"
    dimer_dir = OUT / "dimer_delta"

    if args.stage in ("neural", "all"):
        run_neural_gpu(rows, args.device, neural_dir, args.shard_idx, args.num_shards)

    if args.stage in ("cpu", "all"):
        t0 = time.monotonic()
        v_tasks = [(r["seq_sha256"], r["sequence"], str(vienna_dir / f"{r['seq_sha256']}.npz")) for r in rows]
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed([pool.submit(_vienna_worker, t) for t in v_tasks]):
                fut.result()
                done += 1
                if done % 100 == 0 or done == len(v_tasks):
                    print(f"[Vienna] {done}/{len(v_tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)

        # Also collect all unique multi-chain pairs in catalog with layout_len <= 1500
        sys.path.insert(0, str(V4_SRC))
        from rfmcofold import thermo_cache
        pairs = set()
        for ln in (P346 / "catalog.jsonl").open():
            if not ln.strip():
                continue
            c = json.loads(ln)
            if c["rna_layout_len"] <= 1500 and len(c["rna_chains"]) >= 2:
                seqs = [ch["sequence"] for ch in c["rna_chains"] if len(ch["sequence"]) >= 11]
                for a, b in combinations(seqs, 2):
                    pairs.add(tuple(sorted((a, b))))
        need_dimers = []
        reused = 0
        for a, b in sorted(pairs):
            key = thermo_cache.key_for(a, b)
            if (NOMSA_DIMER / key[:2] / f"{key}.npz").is_file():
                reused += 1
            else:
                need_dimers.append((a, b, str(dimer_dir)))
        print(f"[Dimers <=1500] total_pairs={len(pairs)}, already_in_nomsa={reused}, to_compute={len(need_dimers)}", flush=True)
        if need_dimers:
            td = time.monotonic()
            dd = 0
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for fut in as_completed([pool.submit(_dimer_worker, t) for t in need_dimers]):
                    fut.result()
                    dd += 1
                    if dd % 100 == 0 or dd == len(need_dimers):
                        print(f"[Dimers] {dd}/{len(need_dimers)} ({time.monotonic()-td:.1f}s)", flush=True)

    if args.stage in ("merge", "all"):
        new_map = merge_chain_features(rows, neural_dir, vienna_dir, merged_dir)
        base_idx = json.loads(NOMSA_IDX.read_text())
        merged_idx = dict(base_idx)
        merged_idx.update(new_map)
        out_idx = OUT / "feature_index_v4_nomsa.json"
        out_idx.write_text(json.dumps(merged_idx, sort_keys=True) + "\n")
        print(json.dumps({
            "base_chains": len(base_idx),
            "new_chains_merged": len(new_map),
            "total_index_chains": len(merged_idx),
            "index_path": str(out_idx),
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
