#!/usr/bin/env python3
"""Offline Per-Chain Frozen RibonanzaNet2 Feature Extractor (L <= 1024, inner_train + f0 ONLY).

Strictly implements 100% of Codex #1 (§299) & Codex #2 (§309) extraction & determinism specs:
  - Locks exact release RibonanzaNet2 files (`pytorch_model_fsdp.bin` c9403171..., `pairwise.yaml` 0d90ad2f...,
    `Network.py` 64bd5d1f..., `dropout.py` 127df4c2...), `strict=True` (2,697 tensors), `eval()`, `no_grad()`,
    FP32 (`TF32=False`, Math SDPA, `torch.use_deterministic_algorithms(True)`).
  - Reads ONLY `inner_train.jsonl` (910eeea9...) & `f0_dev_screen.jsonl` (a0e562ff...); NEVER touches f1/f2/D/E.
  - Raw manifest sequence string defines `seq_sha256`; encoding maps A:0, C:1, G:2, U:3, PAD:4, N/other -> X:5 (NEVER PAD=4!).
  - Keeps `L <= 1024` (exact 3,805 unique chains: 3,747 inner_train + 58 f0; 16.095 GiB FP16; 640 >1024 explicitly OFF).
  - Runs 2-repeat bitwise determinism + zero-4-RNG-drift check on L=13, L=181, and max real chain (L=975).
  - Atomic temp-write -> reload shape/dtype/finiteness verify -> os.replace for every `.npz` file!
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
import yaml

RNET_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/GITHUB/RNAPro/release_data/ribonanzanet2_checkpoint")
IV3_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_node4090_rnapro_v2/inner_val_v3")
OUT_ROOT = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeA/rnet2_cache")

EXP_SHAS = {
    "ckpt": (RNET_DIR / "pytorch_model_fsdp.bin", "c94031719c8a1c70a9068d5de861f65083cdf0555a15570b3724a8d6d7750e35"),
    "yaml": (RNET_DIR / "pairwise.yaml", "0d90ad2f69b5fa230b5da5546646a666c160cab28493c2f5c0677e1a058489ff"),
    "network": (RNET_DIR / "Network.py", "64bd5d1f45e92d7d0dd3de6b1f6a12687b8f556457947d267dbc2095b03008e4"),
    "dropout": (RNET_DIR / "dropout.py", "127df4c2f78d54d51487a4f0b4cf90a791d80ab6a208b74276858f305e92aa4e"),
    "inner_train": (IV3_DIR / "inner_train.jsonl", "910eeea9eb852fef3a2c4478fc40a5941030981fde9cd53a58b7b28bb117b74f"),
    "f0_dev_screen": (IV3_DIR / "f0_dev_screen.jsonl", "a0e562ffba6e2a7c49c915780ad199ab30594ce0c1700180595920b48d87f37c"),
}

VOCAB = {"A": 0, "C": 1, "G": 2, "U": 3, "PAD": 4, "X": 5}
L_MAX = 1024


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _snapshot_4rng(device: torch.device) -> Dict[str, Any]:
    py_st = random.getstate()
    np_st = np.random.get_state()
    tc_st = torch.get_rng_state()
    cu_st = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return {
        "py": _sha_bytes(pickle.dumps(py_st)),
        "np": _sha_bytes(pickle.dumps((np_st[0], np_st[1].tobytes(), int(np_st[2]), int(np_st[3]), float(np_st[4])))),
        "torch_cpu": _sha_bytes(tc_st.numpy().tobytes()),
        "torch_cuda": _sha_bytes(cu_st.cpu().numpy().tobytes()) if cu_st is not None else None,
    }


def _verify_all_inputs() -> None:
    for name, (p, exp) in EXP_SHAS.items():
        got = _sha_file(p)
        assert got == exp, f"SHA mismatch for {name} ({p}): got {got} vs expected {exp}"


def _encode_rna_seq(seq: str) -> Tuple[np.ndarray, int]:
    """Encode raw RNA string to RibonanzaNet2 IDs: A=0, C=1, G=2, U=3, N/other -> X=5 (NEVER PAD=4!)."""
    ids = np.empty((len(seq),), dtype=np.int64)
    n_unk = 0
    for i, ch in enumerate(seq):
        u = ch.upper()
        if u in ("A", "C", "G", "U"):
            ids[i] = VOCAB[u]
        else:
            ids[i] = VOCAB["X"]
            n_unk += 1
    return ids, n_unk


def _collect_chains() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect unique RNA chains from inner_train + f0_dev_screen ONLY."""
    by_sha: Dict[str, Dict[str, Any]] = {}
    split_counts = {"inner_train": 0, "f0_dev_screen": 0}
    for split_name in ("inner_train", "f0_dev_screen"):
        path = EXP_SHAS[split_name][0]
        for line in path.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            for ch in rec.get("rna_chains", []):
                seq = str(ch["sequence"])
                sh = str(ch["seq_sha256"])
                calc = _sha_bytes(seq.encode("ascii"))
                assert calc == sh, f"Manifest seq_sha256 mismatch: {calc} vs {sh}"
                assert len(seq) == int(ch["len"]), f"Length mismatch on {sh}"
                if sh not in by_sha:
                    by_sha[sh] = {
                        "seq_sha256": sh,
                        "seq": seq,
                        "len": len(seq),
                        "first_split": split_name,
                        "splits": {split_name},
                        "copies": 1,
                    }
                    split_counts[split_name] += 1
                else:
                    assert by_sha[sh]["seq"] == seq
                    by_sha[sh]["splits"].add(split_name)
                    by_sha[sh]["copies"] += 1

    all_chains = sorted(by_sha.values(), key=lambda x: x["seq_sha256"])
    kept = [c for c in all_chains if c["len"] <= L_MAX]
    dropped = [c for c in all_chains if c["len"] > L_MAX]
    f0_total = sum(1 for c in all_chains if "f0_dev_screen" in c["splits"])
    f0_kept = sum(1 for c in kept if "f0_dev_screen" in c["splits"])
    assert len(all_chains) == 4445, f"Expected 4445 unique chains, got {len(all_chains)}"
    assert len(kept) == 3805, f"Expected 3805 kept chains (L<=1024), got {len(kept)}"
    assert len(dropped) == 640, f"Expected 640 dropped chains (L>1024), got {len(dropped)}"
    assert f0_total == f0_kept, f"f0 must be 100% covered: {f0_kept}/{f0_total}"
    stats = {
        "n_unique_total": len(all_chains),
        "n_unique_kept_le1024": len(kept),
        "n_unique_dropped_gt1024": len(dropped),
        "max_kept_len": max(c["len"] for c in kept),
        "min_dropped_len": min(c["len"] for c in dropped),
        "f0_unique_chains_kept": f0_kept,
        "f0_unique_chains_total": f0_total,
        "first_split_counts": split_counts,
        "expected_s_bytes_fp16": sum(c["len"] * 384 * 2 for c in kept),
        "expected_z_bytes_fp16": sum(c["len"] * c["len"] * 128 * 2 for c in kept),
    }
    return kept, stats


class _AttrDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _load_frozen_rnet2(device: torch.device) -> torch.nn.Module:
    if str(RNET_DIR) not in sys.path:
        sys.path.insert(0, str(RNET_DIR))
    spec = importlib.util.spec_from_file_location("rnet2_release_network", str(RNET_DIR / "Network.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg_raw = yaml.safe_load((RNET_DIR / "pairwise.yaml").read_text(encoding="utf-8"))
    cfg = _AttrDict(cfg_raw)
    model = mod.RibonanzaNet(cfg)
    sd = torch.load(str(RNET_DIR / "pytorch_model_fsdp.bin"), map_location="cpu", weights_only=False)
    assert len(sd) == 2697, f"Expected exact 2697 state_dict keys, got {len(sd)}"
    incomp = model.load_state_dict(sd, strict=True)
    assert not incomp.missing_keys and not incomp.unexpected_keys
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval().to(device=device, dtype=torch.float32)
    return model


def _infer_one(model: torch.nn.Module, seq: str, device: torch.device) -> Tuple[np.ndarray, np.ndarray, int, str, str]:
    ids_np, n_unk = _encode_rna_seq(seq)
    L = len(seq)
    src = torch.from_numpy(ids_np).unsqueeze(0).to(device=device, dtype=torch.long)
    src_mask = torch.ones((1, L), device=device, dtype=torch.long)
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        s_t, z_t = model.get_embeddings(src, src_mask=src_mask)
    s32 = s_t.squeeze(0).detach().cpu().contiguous().numpy().astype(np.float32)
    z32 = z_t.squeeze(0).detach().cpu().contiguous().numpy().astype(np.float32)
    assert s32.shape == (L, 384) and z32.shape == (L, L, 128)
    assert bool(np.isfinite(s32).all()) and bool(np.isfinite(z32).all())
    s16 = s32.astype(np.float16)
    z16 = z32.astype(np.float16)
    assert bool(np.isfinite(s16).all()) and bool(np.isfinite(z16).all())
    return s16, z16, n_unk, _sha_bytes(s32.tobytes()), _sha_bytes(z32.tobytes())


def _atomic_save_npz(target_path: Path, s16: np.ndarray, z16: np.ndarray, seq_len: int, n_unk: int) -> str:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}.", suffix=".npz", dir=str(target_path.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        np.savez(
            tmp_p,
            s_rnet=np.ascontiguousarray(s16, dtype=np.float16),
            z_rnet=np.ascontiguousarray(z16, dtype=np.float16),
            seq_len=np.int64(seq_len),
            n_unknown_nt=np.int64(n_unk),
        )
        # Reload verify before atomic rename!
        with np.load(tmp_p, allow_pickle=False) as d:
            assert set(d.files) == {"s_rnet", "z_rnet", "seq_len", "n_unknown_nt"}
            assert d["s_rnet"].dtype == np.float16 and d["s_rnet"].shape == (seq_len, 384)
            assert d["z_rnet"].dtype == np.float16 and d["z_rnet"].shape == (seq_len, seq_len, 128)
            assert int(d["seq_len"]) == seq_len and int(d["n_unknown_nt"]) == n_unk
            assert bool(np.isfinite(d["s_rnet"]).all()) and bool(np.isfinite(d["z_rnet"]).all())
        sh = _sha_file(tmp_p)
        os.replace(tmp_p, target_path)
        return sh
    finally:
        if tmp_p.exists():
            tmp_p.unlink()


def _run_worker(rank: int, world: int) -> None:
    _verify_all_inputs()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    chains_dir = OUT_ROOT / "chains"
    chains_dir.mkdir(exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    kept, stats = _collect_chains()
    # Longest-first round-robin sharding across GPUs
    kept_sorted = sorted(kept, key=lambda c: (-c["len"], c["seq_sha256"]))
    my_chains = [c for i, c in enumerate(kept_sorted) if (i % world) == rank]

    t0 = time.perf_counter()
    model = _load_frozen_rnet2(device)
    print(f"[GPU{rank}] Loaded frozen RibonanzaNet2 (c9403171, 2697 keys) in {time.perf_counter()-t0:.2f}s | assigned {len(my_chains)}/{len(kept)}", flush=True)

    # Mandatory determinism & max-len (L=975) check on rank 0
    if rank == 0:
        max_chain = kept_sorted[0]
        det_cases = []
        for label, seq_c in (("synth_13", "ACGUACGUACGUN"), ("synth_181", ("ACGU" * 45) + "A"), (f"real_max_{max_chain['len']}", max_chain["seq"])):
            torch.cuda.reset_peak_memory_stats(device)
            r0 = _snapshot_4rng(device)
            s1, z1, nu1, shs1, shz1 = _infer_one(model, seq_c, device)
            r1 = _snapshot_4rng(device)
            s2, z2, nu2, shs2, shz2 = _infer_one(model, seq_c, device)
            r2 = _snapshot_4rng(device)
            assert shs1 == shs2 and shz1 == shz2 and np.array_equal(s1, s2) and np.array_equal(z1, z2), f"Non-deterministic on {label}!"
            assert r0 == r1 == r2, f"RNG drift on {label}: {r0} vs {r1} vs {r2}"
            det_cases.append({
                "label": label, "len": len(seq_c), "n_unk": nu1,
                "repeat_bitwise_exact": True, "zero_4rng_drift": True,
                "fp32_s_sha": shs1, "fp32_z_sha": shz1,
                "fp16_s_sha": _sha_bytes(s1.tobytes()), "fp16_z_sha": _sha_bytes(z1.tobytes()),
                "peak_alloc_gib": round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3),
                "peak_reserved_gib": round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3),
            })
        (OUT_ROOT / "determinism_and_maxlen_check.json").write_text(json.dumps(det_cases, indent=2) + "\n", encoding="utf-8")
        print(f"[GPU0] Determinism + max-len L={max_chain['len']} PASS: peak_alloc={det_cases[-1]['peak_alloc_gib']}GiB", flush=True)
        torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats(device)
    t_run = time.perf_counter()
    meta_rows = []
    skipped = 0
    for idx, ch in enumerate(my_chains):
        sh = ch["seq_sha256"]
        L = ch["len"]
        out_p = chains_dir / f"{sh}.npz"
        if out_p.is_file():
            try:
                with np.load(out_p, allow_pickle=False) as d:
                    if d["s_rnet"].shape == (L, 384) and d["z_rnet"].shape == (L, L, 128) and d["s_rnet"].dtype == np.float16:
                        skipped += 1
                        meta_rows.append({"seq_sha256": sh, "len": L, "n_unknown_nt": int(d["n_unknown_nt"]), "npz_sha256": _sha_file(out_p)})
                        continue
            except Exception:
                pass
        s16, z16, n_unk, _, _ = _infer_one(model, ch["seq"], device)
        npz_sha = _atomic_save_npz(out_p, s16, z16, L, n_unk)
        meta_rows.append({"seq_sha256": sh, "len": L, "n_unknown_nt": n_unk, "npz_sha256": npz_sha})
        if (idx + 1) % 250 == 0 or (idx + 1) == len(my_chains) or idx < 5:
            dt = time.perf_counter() - t_run
            pk = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
            print(f"[GPU{rank}] [{idx+1:4d}/{len(my_chains)}] last_L={L:4d} skipped={skipped} peak={pk:.2f}GiB elapsed={dt:.1f}s", flush=True)
        if L >= 512:
            torch.cuda.empty_cache()

    rec_rank = {
        "rank": rank, "world": world, "n_processed": len(meta_rows), "n_skipped": skipped,
        "peak_alloc_gib": round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3),
        "peak_reserved_gib": round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3),
        "seconds": round(time.perf_counter() - t_run, 2),
        "items": meta_rows,
    }
    (OUT_ROOT / f"rank{rank}_meta.json").write_text(json.dumps(rec_rank, indent=2) + "\n", encoding="utf-8")


def _merge(world: int) -> None:
    _verify_all_inputs()
    kept, stats = _collect_chains()
    det = json.loads((OUT_ROOT / "determinism_and_maxlen_check.json").read_text(encoding="utf-8"))
    items_by_sha: Dict[str, Dict[str, Any]] = {}
    rank_stats = []
    for r in range(world):
        rm = json.loads((OUT_ROOT / f"rank{r}_meta.json").read_text(encoding="utf-8"))
        rank_stats.append({k: v for k, v in rm.items() if k != "items"})
        for it in rm["items"]:
            items_by_sha[it["seq_sha256"]] = it

    assert len(items_by_sha) == len(kept) == 3805, f"Missing chains: {len(items_by_sha)} vs 3805"
    chains_dir = OUT_ROOT / "chains"
    sha_lines = []
    total_npz_bytes = 0
    for c in sorted(kept, key=lambda x: x["seq_sha256"]):
        sh = c["seq_sha256"]
        p = chains_dir / f"{sh}.npz"
        assert p.is_file(), f"Missing file {p}"
        total_npz_bytes += p.stat().st_size
        sha_lines.append(f"{items_by_sha[sh]['npz_sha256']}  chains/{sh}.npz")

    manifest = {
        "cache_version": "RNET2_PER_CHAIN_L1024_FP16_V1",
        "source_disclosure": "External pretrained RibonanzaNet2 (release pytorch_model_fsdp.bin mtime 2025-03-31; NOT claimed zero pretraining contact)",
        "immutable_inputs": {k: {"path": str(v[0]), "sha256": v[1]} for k, v in EXP_SHAS.items()},
        "code_sha256": _sha_file(Path(__file__)),
        "vocab": VOCAB,
        "encoding_rule": "A:0, C:1, G:2, U:3, PAD:4, N/other->X:5 (PAD never used for unknown)",
        "l_max": L_MAX,
        "coverage_stats": stats,
        "total_npz_bytes_on_disk": total_npz_bytes,
        "total_npz_gib_on_disk": round(total_npz_bytes / (1024**3), 4),
        "determinism_and_maxlen_check": det,
        "rank_stats": rank_stats,
    }
    man_p = OUT_ROOT / "rnet2_cache_manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sha_lines.insert(0, f"{_sha_file(OUT_ROOT / 'determinism_and_maxlen_check.json')}  determinism_and_maxlen_check.json")
    sha_lines.insert(0, f"{_sha_file(man_p)}  rnet2_cache_manifest.json")
    sha_lines.insert(0, f"{_sha_file(Path(__file__))}  ../code/extract_rnet2_cache.py")
    (OUT_ROOT / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "immutable_inputs"}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        _merge(args.world)
    else:
        _run_worker(args.rank, args.world)


if __name__ == "__main__":
    main()
