#!/usr/bin/env python3
"""Backfill Missing `RNet2 s-only` (`w0..46`) and `RFMcoFold-v4` Zero-MSA Chain Features (`<= 1,500`)
for the Stage-2 Tier-1 Experimental Hints Pack (`tier1_tfg_hints_pack/`).

Runs single-GPU (or isolated `CUDA_VISIBLE_DEVICES=1`) with:
  - `--stage rnet2`: `parity5` check vs `nodeA/rnet2_cache_w0_46` + exact `RNET2_S_ONLY_W0_46_NODEC_V4` schema!
  - `--stage rfm_neural`: `Parity-3` check vs `nomsa_feature_cache` + `RiNALMo 1280` + `RNet2 reactivity 10`!
  - `--stage rfm_vienna`: runs under `RFMcoFold_deployment_20261202/runtime/env/bin/python` (ViennaRNA 2.7.2, 12 CPUs)!
  - `--stage finalize`: merges exact 4 zero-MSA keys `{emb, ens_pair, ens_res, reactivity}`, cleans intermediates,
    and writes unified `tier1_feature_lookup.json` asserting 100% coverage of all Tier-1 `<=1,500` unique chains!
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
DEP = ROOT / "RFMcoFold_deployment_20261202"
V4_SRC = ROOT / "RFMcoFold_K4_thermo_fdrop_20261208/src"
OLD_RNET2 = HUB / "nodeA/rnet2_cache_w0_46"
CAT_8473 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview/catalog.jsonl"
NOMSA_IDX = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa/feature_index_nomsa.json"

RNET2_U744 = HUB / "phase0_full250630/rnet2_v4_union744/chains"
RNET2_RFAM15 = HUB / "node4090/w4_pae_and_stage2_prep/rnet2_s_only/chains"
RFM_V4_IDX = HUB / "phase0_full250630/rfm_v4_features_delta/feature_index_v4_nomsa.json"
RFM_RFAM15_IDX = HUB / "node4090/w4_pae_and_stage2_prep/rfm_v4_nomsa/feature_index_rfam15_nomsa.json"

PACK_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack/tier1_tfg_hints_pack"
RNET2_OUT = PACK_DIR / "rnet2_s_only_backfill"
RFM_OUT = PACK_DIR / "rfm_v4_nomsa_backfill"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_savez(path: Path, data: dict, compressed: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with tmp.open("wb") as fh:
            if compressed:
                np.savez_compressed(fh, **data)
            else:
                np.savez(fh, **data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_flash_attn() -> None:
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


def window_starts_right(L: int, win: int = 1024, max_stride: int = 512) -> List[int]:
    if L <= win:
        return [0]
    starts = list(range(0, L - win, max_stride))
    if not starts or starts[-1] != L - win:
        starts.append(L - win)
    return starts


def run_rnet2_backfill() -> None:
    import torch

    t0 = time.monotonic()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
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

    sys.path.insert(0, str(HUB / "nodeA/code"))
    import extract_rnet2_cache_w0_46 as ref

    manifest = json.loads((OLD_RNET2 / "rnet2_cache_manifest.json").read_text(encoding="utf-8"))
    weights, wsha = ref._layer_weights_0_46(device)
    assert wsha == manifest["weights_sha256"]
    model = ref._load_frozen_rnet2(device)

    @torch.no_grad()
    def _infer(seq: str) -> np.ndarray:
        ids, _ = ref._encode_rna_seq(seq)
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

    # Parity-5 audit vs nodeA
    index: Dict[str, str] = {}
    with CAT_8473.open("r", encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            for ch in row["rna_chains"]:
                s = re.sub("[^ACGU]", "N", ch["sequence"].upper().replace("T", "U"))
                index[sha_bytes(s.encode())] = s
    prior = {p.stem for p in (OLD_RNET2 / "chains").glob("*.npz")}
    samples = [
        min((h for h in prior if ("N" in index[h]) == (i == 4)), key=lambda h: (abs(len(index[h]) - n), h))
        for i, n in enumerate([13, 31, 64, 128, 80])
    ]
    checks = []
    for h in samples:
        s = index[h]
        with np.load(OLD_RNET2 / "chains" / f"{h}.npz", allow_pickle=False) as f:
            b = f["s_rnet"]
        a = _infer(s).astype(np.float16)
        ma = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
        checks.append({"seq_sha256": h, "length": len(s), "max_abs": ma, "bitwise_exact": a.tobytes() == b.tobytes()})
    max_abs = max(c["max_abs"] for c in checks)
    passed = max_abs <= 2e-3
    RNET2_OUT.mkdir(parents=True, exist_ok=True)
    (RNET2_OUT / "parity5_audit.json").write_text(json.dumps({
        "passed": passed, "max_abs_vs_h800_nodeA": max_abs, "weights_sha256": wsha,
        "pytorch": torch.__version__, "device": torch.cuda.get_device_name(device), "checks": checks,
    }, indent=2) + "\n", encoding="utf-8")
    assert passed, f"Tier-1 RNet2 parity5 failed: {max_abs}"
    print(f"[Tier-1 RNet2 parity5] passed={passed} max_abs={max_abs:.6g}", flush=True)

    rows = [json.loads(l) for l in (PACK_DIR / "missing_rnet2_chains.jsonl").open("r", encoding="utf-8") if l.strip()]
    rows.sort(key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    chains_dir = RNET2_OUT / "chains"
    chains_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for j, r in enumerate(rows, 1):
        s, h, L = r["sequence"], r["seq_sha256"], int(r["length"])
        starts = [0] if L <= 1024 else [0, L - 1024]
        target = chains_dir / f"{h}.npz"
        if not target.is_file():
            bits = np.zeros(L, np.uint8)
            count = np.zeros(L, np.int32)
            accum = np.zeros((L, 384), np.float32)
            for k, a in enumerate(starts):
                region = slice(a, a + 1024)
                accum[region] += _infer(s[region])
                bits[region] |= 1 << k
                count[region] += 1
            accum /= count[:, None].astype(np.float32)
            v = accum.astype(np.float16)
            mask = np.frombuffer(s.encode("ascii"), dtype="S1") != b"N"
            atomic_savez(
                target,
                {
                    "s_rnet": v,
                    "seq_len": np.int64(L),
                    "n_unknown_nt": np.int64(s.count("N")),
                    "s_mask": mask,
                    "window_starts": np.array(starts, np.int32),
                    "count": count,
                    "window_bits": bits,
                },
                compressed=False,
            )
        items.append({
            "seq_sha256": h, "length": L, "mode": r["mode"], "window_starts": starts,
            "n_unknown_nt": s.count("N"), "npz_sha256": sha256_file(target),
        })
        if j <= 3 or j % 100 == 0 or j == len(rows):
            print(f"[Tier-1 RNet2] {j}/{len(rows)} L={L} ({time.monotonic()-t0:.1f}s)", flush=True)

    (RNET2_OUT / "manifest.json").write_text(json.dumps({
        "cache_version": "RNET2_S_ONLY_W0_46_NODEC_V4",
        "pool_source": "Tier1_TFG_Hints_Pack_Pre250630",
        "weights_sha256": wsha,
        "pytorch": torch.__version__,
        "n_chains": len(items),
        "n_full": sum(1 for x in items if x["length"] <= 1024),
        "n_window": sum(1 for x in items if x["length"] > 1024),
        "parity5_sha256": sha256_file(RNET2_OUT / "parity5_audit.json"),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "items": sorted(items, key=lambda x: x["seq_sha256"]),
    }, indent=2) + "\n", encoding="utf-8")


def run_rfm_neural_backfill() -> None:
    import torch

    t0 = time.monotonic()
    _stub_flash_attn()
    sys.path.insert(0, str(DEP / "ribonanza"))
    rn = _load_module("rn_t1", DEP / "ribonanza/extract.py")
    ri = _load_module("ri_t1", DEP / "rinalmo/extract.py")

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

    device = "cuda"
    ribo = rn.load_model(device)
    rinalmo, alphabet = ri.load_model(device)
    RFM_OUT.mkdir(parents=True, exist_ok=True)
    neural_dir = RFM_OUT / "neural"
    neural_dir.mkdir(parents=True, exist_ok=True)

    # Parity-3 audit
    nomsa_idx = json.loads(NOMSA_IDX.read_text(encoding="utf-8"))
    checks = []
    max_emb = 0.0
    max_react = 0.0
    with torch.inference_mode():
        for ln in CAT_8473.open("r", encoding="utf-8"):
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
                        max_emb = max(max_emb, ed)
                        max_react = max(max_react, rd)
                        checks.append({"seq_sha256": sh, "length": len(seq), "max_emb_diff": ed, "max_react_diff": rd})
                        break
    passed = (len(checks) == 3 and max_emb < 5e-3 and max_react < 5e-3)
    (RFM_OUT / "parity3_audit.json").write_text(json.dumps({
        "passed": passed, "checked": len(checks), "max_emb_diff": max_emb, "max_react_diff": max_react,
        "pytorch": torch.__version__, "checks": checks,
    }, indent=2) + "\n", encoding="utf-8")
    assert passed, f"Tier-1 RFM-v4 Parity-3 failed: emb={max_emb} react={max_react}"
    print(f"[Tier-1 RFM-v4 Parity-3] passed={passed} max_emb={max_emb:.6f} max_react={max_react:.6f}", flush=True)

    rows = [json.loads(l) for l in (PACK_DIR / "missing_rfm_v4_chains.jsonl").open("r", encoding="utf-8") if l.strip()]
    rows.sort(key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    with torch.inference_mode():
        for j, rec in enumerate(rows, 1):
            sha, seq, L = rec["seq_sha256"], rec["sequence"], int(rec["length"])
            out_p = neural_dir / f"{sha}.npz"
            if not out_p.is_file():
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
                    emb_sum[st:ed] += e
                    react_sum[st:ed] += r
                    cnt[st:ed] += 1.0
                    if len(sub) > 400:
                        del toks, e, r
                        torch.cuda.empty_cache()
                atomic_savez(out_p, {
                    "emb": (emb_sum / cnt).astype(np.float16),
                    "reactivity": (react_sum / cnt).astype(np.float16),
                })
            if j <= 3 or j % 100 == 0 or j == len(rows):
                print(f"[Tier-1 RFM-v4 Neural] {j}/{len(rows)} L={L} ({time.monotonic()-t0:.1f}s)", flush=True)


def _vienna_worker(task: Tuple[str, str, str]) -> str:
    sha, seq, out_path = task
    out_p = Path(out_path)
    if out_p.is_file():
        return sha
    if str(V4_SRC) not in sys.path:
        sys.path.insert(0, str(V4_SRC))
    from rfmcofold.vienna_provider import ensemble

    pair, res = ensemble(seq)
    assert pair.shape == (len(seq), len(seq)) and res.shape == (len(seq), 5)
    assert np.isfinite(pair).all() and np.isfinite(res).all()
    atomic_savez(out_p, {"ens_pair": pair.astype(np.float16), "ens_res": res.astype(np.float16)})
    return sha


def run_rfm_vienna_backfill(workers: int) -> None:
    rows = [json.loads(l) for l in (PACK_DIR / "missing_rfm_v4_chains.jsonl").open("r", encoding="utf-8") if l.strip()]
    vdir = RFM_OUT / "vienna"
    vdir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("[Tier-1 ViennaRNA] 0 missing chains.", flush=True)
        return
    rows.sort(key=lambda r: (-int(r["length"]), r["seq_sha256"]))
    tasks = [(r["seq_sha256"], r["sequence"], str(vdir / f"{r['seq_sha256']}.npz")) for r in rows]
    t0 = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_vienna_worker, t) for t in tasks]):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[Tier-1 ViennaRNA] {done}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)


def run_finalize() -> None:
    t0 = time.monotonic()
    rows_rfm = [json.loads(l) for l in (PACK_DIR / "missing_rfm_v4_chains.jsonl").open("r", encoding="utf-8") if l.strip()]
    ndir = RFM_OUT / "neural"
    vdir = RFM_OUT / "vienna"
    mdir = RFM_OUT / "chains_nomsa"
    mdir.mkdir(parents=True, exist_ok=True)
    expected_keys = ["emb", "ens_pair", "ens_res", "reactivity"]
    backfill_rfm_idx: Dict[str, List[str]] = {}
    items_rfm = []
    for rec in sorted(rows_rfm, key=lambda r: r["seq_sha256"]):
        sha, L = rec["seq_sha256"], int(rec["length"])
        out_p = mdir / f"{sha}.npz"
        if not out_p.is_file():
            with np.load(ndir / f"{sha}.npz", allow_pickle=False) as zn, np.load(vdir / f"{sha}.npz", allow_pickle=False) as zv:
                atomic_savez(out_p, {
                    "emb": zn["emb"], "reactivity": zn["reactivity"],
                    "ens_pair": zv["ens_pair"], "ens_res": zv["ens_res"],
                })
        with np.load(out_p, allow_pickle=False) as zchk:
            assert sorted(zchk.files) == expected_keys
            assert zchk["emb"].shape == (L, 1280) and zchk["ens_pair"].shape == (L, L)
        backfill_rfm_idx[sha] = [str(out_p.resolve())]
        items_rfm.append({"seq_sha256": sha, "length": L, "mode": rec["mode"], "npz_sha256": sha256_file(out_p)})

    for d in (ndir, vdir):
        if d.is_dir():
            shutil.rmtree(d)

    (RFM_OUT / "feature_index_tier1_backfill_nomsa.json").write_text(
        json.dumps(backfill_rfm_idx, sort_keys=True) + "\n", encoding="utf-8"
    )
    (RFM_OUT / "manifest.json").write_text(json.dumps({
        "schema": "RFM_V4_NOMSA_CHAIN_CACHE",
        "pool_source": "Tier1_TFG_Hints_Pack_Pre250630",
        "msa_policy": "PHYSICALLY_DISABLED_ZERO_MSA_KEYS",
        "verified_keys": expected_keys,
        "n_chains": len(items_rfm),
        "parity3_sha256": sha256_file(RFM_OUT / "parity3_audit.json") if (RFM_OUT / "parity3_audit.json").is_file() else None,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "items": items_rfm,
    }, indent=2) + "\n", encoding="utf-8")

    # Build unified 100%-coverage lookup across ALL Tier-1 <=1,500 chains!
    rnet2_all: Dict[str, Tuple[str, str]] = {}
    for src, d in [
        ("nodeA", OLD_RNET2 / "chains"),
        ("union744", RNET2_U744),
        ("rfam15_w4", RNET2_RFAM15),
        ("tier1_backfill", RNET2_OUT / "chains"),
    ]:
        if d.is_dir():
            for fp in d.glob("*.npz"):
                rnet2_all.setdefault(fp.stem, (src, str(fp.resolve())))

    rfm_all: Dict[str, Tuple[str, str]] = {}
    for src, idx_p in [
        ("v4_delta", RFM_V4_IDX),
        ("rfam15_w4", RFM_RFAM15_IDX),
        ("tier1_backfill", RFM_OUT / "feature_index_tier1_backfill_nomsa.json"),
    ]:
        if idx_p.is_file():
            m = json.loads(idx_p.read_text(encoding="utf-8"))
            for k, v in m.items():
                p_str = v[0] if isinstance(v, list) else v
                if Path(p_str).is_file():
                    rfm_all.setdefault(k, (src, str(Path(p_str).resolve())))

    hints = [json.loads(l) for l in (PACK_DIR / "tier1_hints_index.jsonl").open("r", encoding="utf-8") if l.strip()]
    lookup: Dict[str, Dict[str, Any]] = {}
    for h in hints:
        for seq, sh in zip(h["sequences"], h["seq_sha256s"]):
            if len(seq) > 1500:
                continue
            if sh not in lookup:
                assert sh in rnet2_all, f"Missing RNet2 coverage after backfill for {sh}!"
                assert sh in rfm_all, f"Missing RFM-v4 coverage after backfill for {sh}!"
                rn_src, rn_p = rnet2_all[sh]
                rf_src, rf_p = rfm_all[sh]
                lookup[sh] = {
                    "length": len(seq),
                    "mode": "full" if len(seq) <= 1024 else "window_1024_512_right",
                    "rnet2_source": rn_src,
                    "rnet2_npz": rn_p,
                    "rfm_v4_source": rf_src,
                    "rfm_v4_nomsa_npz": rf_p,
                }

    (PACK_DIR / "tier1_feature_lookup.json").write_text(json.dumps(lookup, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "tier1_unique_chains_le1500_covered": len(lookup),
        "rnet2_coverage_pct": 100.0,
        "rfm_v4_nomsa_coverage_pct": 100.0,
        "rnet2_backfilled": len(list((RNET2_OUT / "chains").glob("*.npz"))),
        "rfm_v4_backfilled": len(items_rfm),
        "elapsed_finalize_s": round(time.monotonic() - t0, 2),
    }, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["rnet2", "rfm_neural", "rfm_vienna", "finalize"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.stage == "rnet2":
        run_rnet2_backfill()
    elif args.stage == "rfm_neural":
        run_rfm_neural_backfill()
    elif args.stage == "rfm_vienna":
        run_rfm_vienna_backfill(args.workers)
    elif args.stage == "finalize":
        run_finalize()


if __name__ == "__main__":
    main()
