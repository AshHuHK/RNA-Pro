#!/usr/bin/env python3
"""Task B1-1 (`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`):
Dual-GPU RTX 4090 `RNet2 (w0..46)` `s_rnet` Cache Extraction (`RNET2_S_ONLY_W0_46_NODEC_V4`)
for the Curated 3,000-Family Rfam 15.0 Stage 2 Distillation Pool.

Exact replica of `$HUB/nodeC_stage0/rnet2_v4_delta/{extract.py,generate.py}`:
  - FP32 deterministic lock (`TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, Math SDPA only).
  - Runs `parity5` on BOTH GPUs against `$HUB/nodeA/rnet2_cache_w0_46/chains/` BEFORE extraction.
  - `L <= 1024`: full single pass; `1025 <= L <= 1500`: right-aligned `[0, L-1024]` windows with
    FP32 sum/count overlap averaging BEFORE FP16 cast.
  - Exact `.npz` schema: `s_rnet [L,384] fp16, seq_len int64, n_unknown_nt int64, s_mask bool,
    window_starts int32, count int32, window_bits uint8`.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
OLD_RNET2 = HUB / "nodeA/rnet2_cache_w0_46"
CAT_8473 = LEGACY / "group_sync_20261218/work_codex2/phase0_346/preview/catalog.jsonl"
OUT_ROOT = HUB / "node4090/w4_pae_and_stage2_prep"
POOL_JSONL = OUT_ROOT / "rfam15_distill_3000.jsonl"
OUT = OUT_ROOT / "rnet2_s_only"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put_text(p: Path, txt: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, p)


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def configure() -> None:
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
    torch.set_float32_matmul_precision("highest")


def load_parity5_samples() -> List[Tuple[str, str]]:
    """Exact same 5 prespecified short chains as Node C `parity5_audit.json`."""
    index: Dict[str, str] = {}
    with CAT_8473.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for chain in row["rna_chains"]:
                s = re.sub("[^ACGU]", "N", chain["sequence"].upper().replace("T", "U"))
                index[sha_bytes(s.encode())] = s
    prior = {p.stem for p in (OLD_RNET2 / "chains").glob("*.npz")}
    samples = [
        min((h for h in prior if ("N" in index[h]) == (i == 4)), key=lambda h: (abs(len(index[h]) - n), h))
        for i, n in enumerate([13, 31, 64, 128, 80])
    ]
    assert len(set(samples)) == 5
    return [(h, index[h]) for h in samples]


@torch.no_grad()
def infer_s_only(seq: str, model, weights, ref, device: torch.device) -> np.ndarray:
    ids, _ = ref._encode_rna_seq(seq)
    assert 1 <= len(seq) <= 1024
    x = torch.from_numpy(ids).unsqueeze(0).to(device)
    valid = torch.ones_like(x)
    with torch.autocast("cuda", enabled=False):
        h = model.encoder(x)
        context = model.outer_product_mean(h) + model.pos_encoder(h)
        for i in range(47):
            h, context = model.transformer_encoder[i]([h, context, valid, False])
            if i == 0:
                acc = weights[i] * h
            else:
                acc.add_(weights[i] * h)
    a = acc[0].cpu().contiguous().numpy()
    assert a.shape == (len(seq), 384) and a.dtype == np.float32 and np.isfinite(a).all()
    if len(seq) > 400:
        del x, valid, h, context, acc
        torch.cuda.empty_cache()
    return a


def main() -> None:
    assert __debug__ and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    configure()
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    assert world == 2
    t0 = time.monotonic()

    sys.path.insert(0, str(HUB / "nodeA/code"))
    import extract_rnet2_cache_w0_46 as ref

    manifest = json.loads((OLD_RNET2 / "rnet2_cache_manifest.json").read_text(encoding="utf-8"))
    provenance: Dict[str, str] = {
        str(OLD_RNET2 / "rnet2_cache_manifest.json"): digest(OLD_RNET2 / "rnet2_cache_manifest.json"),
        str(HUB / "nodeA/code/extract_rnet2_cache_w0_46.py"): digest(HUB / "nodeA/code/extract_rnet2_cache_w0_46.py"),
        str(HUB / "shared_code/rnet2_wrapper.py"): digest(HUB / "shared_code/rnet2_wrapper.py"),
        str(POOL_JSONL): digest(POOL_JSONL),
    }
    for k in ("ckpt", "yaml", "network", "dropout"):
        path, exp = ref.EXP_SHAS[k]
        assert digest(path) == exp == manifest["immutable_inputs"][k]["sha256"], k
        provenance[str(path)] = exp

    weights, wsha = ref._layer_weights_0_46(device)
    assert wsha == manifest["weights_sha256"]
    model = ref._load_frozen_rnet2(device)

    # 1. Parity-5 check on BOTH RTX 4090 GPUs against Node A H800 reference cache!
    samples = load_parity5_samples()
    checks = []
    for h, s in samples:
        with np.load(OLD_RNET2 / "chains" / f"{h}.npz", allow_pickle=False) as f:
            b = f["s_rnet"]
            assert b.dtype == np.float16 and b.shape == (len(s), 384)
            keys = sorted(f.files)
        a = infer_s_only(s, model, weights, ref, device).astype(np.float16)
        max_abs = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
        checks.append({
            "seq_sha256": h,
            "length": len(s),
            "source_keys": keys,
            "dtype": str(b.dtype),
            "old_sha256": sha_bytes(b.tobytes()),
            "new_sha256": sha_bytes(a.tobytes()),
            "bitwise_exact": a.tobytes() == b.tobytes(),
            "max_abs": max_abs,
            "gpu": rank,
            "device": torch.cuda.get_device_name(device),
        })

    allchecks = [None, None]
    dist.all_gather_object(allchecks, checks)
    bitwise_all = all(c["bitwise_exact"] for grp in allchecks for c in grp)
    max_abs_all = max(c["max_abs"] for grp in allchecks for c in grp)
    # Cross-GPU RTX 4090 determinism (GPU 0 vs GPU 1 must be 100% bitwise exact!)
    gpu01_bitwise = all(c0["new_sha256"] == c1["new_sha256"] for c0, c1 in zip(allchecks[0], allchecks[1]))
    # Pass gate: either bitwise_exact vs H800 OR <= 2e-3 FP16 ULP across GPU architectures (and strictly gpu01_bitwise!)
    passed = bool(gpu01_bitwise and (bitwise_all or max_abs_all <= 2e-3))

    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        put_text(
            OUT / "parity5_audit.json",
            json.dumps({
                "passed": passed,
                "bitwise_exact_vs_h800_nodeA": bitwise_all,
                "gpu0_vs_gpu1_4090_bitwise_exact": gpu01_bitwise,
                "max_abs_vs_h800_nodeA": max_abs_all,
                "utc": utc(),
                "pytorch": torch.__version__,
                "n_chains": 5,
                "gpus": [0, 1],
                "weights_sha256": wsha,
                "inputs": provenance,
                "checks": allchecks,
                "comparison": "s_rnet FP16 vs nodeA/rnet2_cache_w0_46 on 5 prespecified short chains across both RTX 4090s",
            }, indent=2, sort_keys=True) + "\n",
        )
        print(
            f"[RNet2 parity5] passed={passed} bitwise_vs_h800={bitwise_all} "
            f"gpu01_4090_bitwise={gpu01_bitwise} max_abs={max_abs_all:.6g}",
            flush=True,
        )
    dist.barrier()
    assert passed, f"Parity-5 failed! bitwise={bitwise_all} gpu01={gpu01_bitwise} max_abs={max_abs_all}"

    if "--parity-only" in sys.argv:
        dist.destroy_process_group()
        return

    # 2. Dual-GPU extraction across all 3,000 Rfam 15.0 chains (longest-first interleaved balancing!)
    rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    chains_dir = OUT / "chains"
    chains_dir.mkdir(parents=True, exist_ok=True)
    assigned = sorted(rows, key=lambda r: (-r["length"], r["seq_sha256"]))[rank::world]

    local_items = []
    torch.cuda.reset_peak_memory_stats(device)
    for j, r in enumerate(assigned, 1):
        s, h, L = r["sequence"], r["seq_sha256"], int(r["length"])
        starts = [0] if L <= 1024 else [0, L - 1024]
        assert 30 <= L <= 1500 and starts[-1] <= 512
        target = chains_dir / f"{h}.npz"
        if target.is_file():
            with np.load(target, allow_pickle=False) as f:
                assert f["s_rnet"].shape == (L, 384) and f["s_rnet"].dtype == np.float16
            local_items.append({
                "rfam_ac": r["rfam_ac"],
                "seq_sha256": h,
                "length": L,
                "mode": r["mode"],
                "window_starts": starts,
                "n_unknown_nt": s.count("N"),
                "npz_sha256": digest(target),
                "gpu": rank,
            })
            continue

        bits = np.zeros(L, np.uint8)
        count = np.zeros(L, np.int32)
        accum = np.zeros((L, 384), np.float32)
        for k, a in enumerate(starts):
            region = slice(a, a + 1024)
            accum[region] += infer_s_only(s[region], model, weights, ref, device)
            bits[region] |= 1 << k
            count[region] += 1
        assert count.min() == 1 and count.sum() == min(L, 1024) * len(starts)
        accum /= count[:, None].astype(np.float32)
        v = accum.astype(np.float16)
        assert np.isfinite(v).all()
        mask = np.frombuffer(s.encode("ascii"), dtype="S1") != b"N"

        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                s_rnet=v,
                seq_len=np.int64(L),
                n_unknown_nt=np.int64(s.count("N")),
                s_mask=mask,
                window_starts=np.array(starts, np.int32),
                count=count,
                window_bits=bits,
            )
        with np.load(tmp, allow_pickle=False) as f:
            assert np.array_equal(f["s_rnet"], v) and np.array_equal(f["s_mask"], mask)
        os.replace(tmp, target)
        local_items.append({
            "rfam_ac": r["rfam_ac"],
            "seq_sha256": h,
            "length": L,
            "mode": r["mode"],
            "window_starts": starts,
            "n_unknown_nt": s.count("N"),
            "npz_sha256": digest(target),
            "gpu": rank,
        })
        if j <= 5 or j % 150 == 0 or j == len(assigned):
            print(f"[RNet2 GPU{rank}] {j}/{len(assigned)} L={L} {time.monotonic()-t0:.1f}s", flush=True)

    rep = {
        "gpu": rank,
        "device": torch.cuda.get_device_name(device),
        "peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "items": local_items,
    }
    reports = [None, None]
    dist.all_gather_object(reports, rep)
    if rank == 0:
        items = sorted([it for grp in reports for it in grp.pop("items")], key=lambda x: x["seq_sha256"])
        assert len(items) == len(rows)
        assert {p.stem for p in chains_dir.iterdir() if p.suffix == ".npz"} == {r["seq_sha256"] for r in rows}
        meta = {
            "cache_version": "RNET2_S_ONLY_W0_46_NODEC_V4",
            "pool_source": "Rfam_15.0_distill_3000",
            "weights_sha256": wsha,
            "inputs": provenance,
            "utc": utc(),
            "pytorch": torch.__version__,
            "n_chains": len(items),
            "n_full": sum(1 for it in items if it["length"] <= 1024),
            "n_window": sum(1 for it in items if it["length"] > 1024),
            "ranks": reports,
            "s_rnet": "[L,384] FP16, weighted FP32 blocks 0..46, FP32 window sum/count before cast",
            "s_mask": "ACGU: true, N: false. window_bits[i] & window_bits[j] != 0 iff jointly observed",
            "window": "L <= 1024 full, 1025..1500 starts [0,L-1024]",
            "parity5_sha256": digest(OUT / "parity5_audit.json"),
            "items": items,
        }
        put_text(OUT / "manifest.json", json.dumps(meta, indent=2) + "\n")
        print(
            f"[RNet2 DONE] n_chains={len(items)} n_full={meta['n_full']} n_window={meta['n_window']} "
            f"elapsed={time.monotonic()-t0:.1f}s",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
