#!/usr/bin/env python3
"""Task B1-2 (`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`):
Build Physically Zero-MSA `RFMcoFold-v4` Chain Features (`emb [L,1280]`, `reactivity [L,10]`,
`ens_pair [L,L]`, `ens_res [L,5]` ONLY — ZERO MSA arrays!) for the 3,000-Family Rfam 15.0 Pool.

Exact replica of `$HUB/phase0_full250630/build_rfm_v4_delta_features.py`:
  - `--stage vienna` (runs with `RFMcoFold_deployment_20261202/runtime/env/bin/python`, ViennaRNA 2.7.2, multi-CPU)
  - `--stage neural` (runs with `anaconda3/envs/protenix/bin/python` on `CUDA_VISIBLE_DEVICES=0` / `1`,
    runs Parity-3 audit vs `nomsa_feature_cache`, `<=1024` full, `1025..1500` right-aligned `[0, L-1024]` FP32 avg!)
  - `--stage merge` (merges exact 4 keys `{emb, reactivity, ens_pair, ens_res}`, verifies zero MSA keys,
    writes `feature_index_rfam15_nomsa.json` & `manifest.json`, and optionally cleans intermediate dirs).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
DEP = ROOT / "RFMcoFold_deployment_20261202"
V4_SRC = ROOT / "RFMcoFold_K4_thermo_fdrop_20261208/src"
NOMSA_IDX = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa/feature_index_nomsa.json"
P346 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview"

OUT_ROOT = HUB / "node4090/w4_pae_and_stage2_prep"
POOL_JSONL = OUT_ROOT / "rfam15_distill_3000.jsonl"
OUT = OUT_ROOT / "rfm_v4_nomsa"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _stub_flash_attn() -> None:
    """Stub flash_attn submodules since rinalmo/extract.py sets use_flash_attn=False."""
    if "flash_attn" in sys.modules:
        return
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass
    fa = types.ModuleType("flash_attn")
    fa.flash_attn_varlen_qkvpacked_func = None
    fa.flash_attn_qkvpacked_func = None
    fa_layers = types.ModuleType("flash_attn.layers")
    fa_rot = types.ModuleType("flash_attn.layers.rotary")
    fa_rot.apply_rotary_emb_func = None
    fa_rot.RotaryEmbedding = None
    fa_pad = types.ModuleType("flash_attn.bert_padding")
    fa_pad.unpad_input = None
    fa_pad.pad_input = None
    fa_layers.rotary = fa_rot
    fa.layers = fa_layers
    fa.bert_padding = fa_pad
    sys.modules["flash_attn"] = fa
    sys.modules["flash_attn.layers"] = fa_layers
    sys.modules["flash_attn.layers.rotary"] = fa_rot
    sys.modules["flash_attn.bert_padding"] = fa_pad


def run_neural_gpu(rows: List[dict], neural_dir: Path, shard_idx: int = 0, num_shards: int = 1) -> None:
    import torch

    _stub_flash_attn()
    sys.path.insert(0, str(DEP / "ribonanza"))
    rn = _load_module("rn_v4", DEP / "ribonanza/extract.py")
    ri = _load_module("ri_v4", DEP / "rinalmo/extract.py")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    # Always pass "cuda" (NOT "cuda:0") because ribonanza/extract.py passes device directly to torch.autocast!
    # Isolation across dual 4090s is enforced via CUDA_VISIBLE_DEVICES=0 / CUDA_VISIBLE_DEVICES=1.
    device = "cuda"
    ribo = rn.load_model(device)
    rinalmo, alphabet = ri.load_model(device)
    neural_dir.mkdir(parents=True, exist_ok=True)

    # Parity-3 audit on shard 0 against locked nomsa_feature_cache!
    if shard_idx == 0:
        nomsa_idx = json.loads(NOMSA_IDX.read_text(encoding="utf-8"))
        checks = []
        max_emb_diff = 0.0
        max_react_diff = 0.0
        with torch.inference_mode():
            for ln in (P346 / "catalog.jsonl").open("r", encoding="utf-8"):
                if len(checks) >= 3:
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
                            checks.append({
                                "seq_sha256": sh,
                                "length": len(seq),
                                "ref_path": ref_p,
                                "max_emb_diff": ed,
                                "max_react_diff": rd,
                            })
                            break
        passed = (len(checks) == 3 and max_emb_diff < 5e-3 and max_react_diff < 5e-3)
        audit = {
            "passed": passed,
            "checked": len(checks),
            "max_emb_diff": max_emb_diff,
            "max_react_diff": max_react_diff,
            "threshold": 5e-3,
            "device_name": torch.cuda.get_device_name(0),
            "pytorch": torch.__version__,
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "checks": checks,
        }
        (OUT / "parity3_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(
            f"[RFM-v4 Parity-3] passed={passed} checked={len(checks)} "
            f"max_emb_diff={max_emb_diff:.6f} max_react_diff={max_react_diff:.6f}",
            flush=True,
        )
        assert passed, f"Parity-3 FAILED! emb={max_emb_diff} react={max_react_diff}"

    # Longest-first interleaved sharding balances GPU 0 & GPU 1 runtime almost perfectly!
    ordered = sorted(rows, key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    my_rows = ordered[shard_idx::num_shards]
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
            if done <= 5 or done % 150 == 0 or done == len(my_rows):
                print(f"[RFM-v4 Neural s{shard_idx}/{num_shards}] {done}/{len(my_rows)} L={L} ({time.monotonic()-t0:.1f}s)", flush=True)


def _vienna_worker(task: Tuple[str, str, str]) -> str:
    sha, seq, out_path = task
    out_p = Path(out_path)
    if out_p.is_file():
        return sha
    if str(V4_SRC) not in sys.path:
        sys.path.insert(0, str(V4_SRC))
    from rfmcofold.vienna_provider import ensemble

    pair, res = ensemble(seq)
    assert pair.shape == (len(seq), len(seq)) and res.shape == (len(seq), 5), f"Bad shape {sha}"
    assert np.isfinite(pair).all() and np.isfinite(res).all(), f"Non-finite vienna {sha}"
    atomic_savez(out_p, {"ens_pair": pair.astype(np.float16), "ens_res": res.astype(np.float16)})
    return sha


def run_vienna_cpu(rows: List[dict], vienna_dir: Path, workers: int) -> None:
    vienna_dir.mkdir(parents=True, exist_ok=True)
    # Longest-first prevents straggler tail at the end!
    ordered = sorted(rows, key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    tasks = [(r["seq_sha256"], r["sequence"], str(vienna_dir / f"{r['seq_sha256']}.npz")) for r in ordered]
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_vienna_worker, t) for t in tasks]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done <= 10 or done % 250 == 0 or done == len(tasks):
                print(f"[RFM-v4 ViennaRNA] {done}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)


def merge_and_audit(rows: List[dict], neural_dir: Path, vienna_dir: Path, merged_dir: Path, cleanup: bool) -> None:
    t0 = time.monotonic()
    merged_dir.mkdir(parents=True, exist_ok=True)
    feat_idx: Dict[str, List[str]] = {}
    items = []
    expected_keys = ["emb", "ens_pair", "ens_res", "reactivity"]

    for i, rec in enumerate(sorted(rows, key=lambda r: r["seq_sha256"]), 1):
        sha = rec["seq_sha256"]
        L = int(rec["length"])
        out_p = merged_dir / f"{sha}.npz"
        if not out_p.is_file():
            with np.load(neural_dir / f"{sha}.npz", allow_pickle=False) as zn, \
                 np.load(vienna_dir / f"{sha}.npz", allow_pickle=False) as zv:
                emb = zn["emb"]
                react = zn["reactivity"]
                ep = zv["ens_pair"]
                er = zv["ens_res"]
                assert emb.shape == (L, 1280) and emb.dtype == np.float16
                assert react.shape == (L, 10) and react.dtype == np.float16
                assert ep.shape == (L, L) and ep.dtype == np.float16
                assert er.shape == (L, 5) and er.dtype == np.float16
                assert all(np.isfinite(x).all() for x in (emb, react, ep, er))
                atomic_savez(out_p, {"emb": emb, "reactivity": react, "ens_pair": ep, "ens_res": er})
        # Audit zero-MSA keys on EVERY merged file!
        with np.load(out_p, allow_pickle=False) as zchk:
            assert sorted(zchk.files) == expected_keys, f"Unexpected keys in {out_p}: {zchk.files}"
        feat_idx[sha] = [str(out_p.resolve())]
        items.append({
            "rfam_ac": rec["rfam_ac"],
            "seq_sha256": sha,
            "length": L,
            "mode": rec["mode"],
            "npz_sha256": sha256_file(out_p),
        })
        if i % 500 == 0 or i == len(rows):
            print(f"[RFM-v4 Merge] {i}/{len(rows)} verified ({time.monotonic()-t0:.1f}s)", flush=True)

    assert len(feat_idx) == len(rows)
    out_idx = OUT / "feature_index_rfam15_nomsa.json"
    out_idx.write_text(json.dumps(feat_idx, sort_keys=True) + "\n", encoding="utf-8")

    parity3_p = OUT / "parity3_audit.json"
    manifest = {
        "schema": "RFM_V4_NOMSA_CHAIN_CACHE",
        "pool_source": "Rfam_15.0_distill_3000",
        "msa_policy": "PHYSICALLY_DISABLED_ZERO_MSA_KEYS",
        "verified_keys": expected_keys,
        "n_chains": len(items),
        "n_full_le1024": sum(1 for it in items if it["length"] <= 1024),
        "n_window_1025_1500": sum(1 for it in items if it["length"] > 1024),
        "parity3_sha256": sha256_file(parity3_p) if parity3_p.is_file() else None,
        "feature_index_path": str(out_idx),
        "feature_index_sha256": sha256_file(out_idx),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_merge_s": round(time.monotonic() - t0, 2),
        "items": items,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if cleanup:
        for d in (neural_dir, vienna_dir):
            if d.is_dir():
                shutil.rmtree(d)
        print("[RFM-v4 Merge] Cleaned intermediate neural/ & vienna/ directories.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["vienna", "neural", "merge"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cleanup-intermediates", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    neural_dir = OUT / "neural"
    vienna_dir = OUT / "vienna"
    merged_dir = OUT / "chains_nomsa"

    if args.stage == "vienna":
        run_vienna_cpu(rows, vienna_dir, args.workers)
    elif args.stage == "neural":
        run_neural_gpu(rows, neural_dir, args.shard_idx, args.num_shards)
    elif args.stage == "merge":
        merge_and_audit(rows, neural_dir, vienna_dir, merged_dir, args.cleanup_intermediates)


if __name__ == "__main__":
    main()
