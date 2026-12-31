#!/usr/bin/env python3
"""Physically MSA-OFF, Clean-Base RFMcoFold-v4 Trainer (L <= 1024, 4-Fold OOF + Full).

Runs on BOTH Node A (2x H800) and Node C (2x H800) over shared SSD.
Hard Invariants:
  1. Physically ZERO MSA files/arrays/masks loaded (ZeroMSAGuard hard-asserts 0 MSA touches).
  2. Supports layouts up to L <= 1024 (full <=1024 + right-aligned 1024/512 windows for 1025..1500).
  3. Clean-base random initialization (no legacy checkpoints/temps/fits); fits `inter_thermo`
     strictly on the fold's own training rows using unified nomsa dimer vault.
  4. Saves full resumable checkpoints (`live + ema + optimizer + sampler + cpu_rng + cuda_rng`).
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RFM = ROOT / "work_rfmcofold_250630_20261225"
OLD_NOMSA = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa"
V4_DELTA = HUB / "phase0_full250630/rfm_v4_features_delta"

ALLOWED_FEAT_ROOTS = (
    (OLD_NOMSA / "nomsa_feature_cache").resolve(),
    (V4_DELTA / "chains_nomsa").resolve(),
)
DIMER_ROOTS = (
    (V4_DELTA / "dimer_delta").resolve(),
    (OLD_NOMSA / "nomsa_dimer_cache").resolve(),
)
ALLOWED_NON_MSA_KEYS = {
    "emb", "emb_mask",
    "reactivity", "reactivity_mask",
    "ens_res", "ens_res_mask",
    "ens_pair", "ens_pair_mask",
}
ALLOWED_SPLITS_V4 = {"Fold-0", "Fold-1", "Fold-2", "Fold-3", "Full", "AUX"}
MAX_LAYOUT_LEN = 1024

sys.path.insert(0, str(RFM / "src"))
import data_and_sampler_250630 as ds25  # noqa: E402
import rf250630.features as rf_feat  # noqa: E402
from losses_250630 import objective  # noqa: E402
from model_250630 import RFMcoFold  # noqa: E402


def resolve_dimer_path(base_unused: Any, a: str, b: str) -> Path:
    key = ds25.key_for(a, b)
    for root in DIMER_ROOTS:
        p = root / key[:2] / f"{key}.npz"
        if p.is_file():
            return p
    return DIMER_ROOTS[0] / key[:2] / f"{key}.npz"


# Patch dimer_path + FIT splits cleanly for v4 multi-root nomsa dimer cache
ds25.dimer_path = resolve_dimer_path
ds25.SPLITS = ALLOWED_SPLITS_V4
ds25.FIT = ALLOWED_SPLITS_V4


def validate_v4(rows: List[dict], max_layout_len: int = MAX_LAYOUT_LEN) -> str:
    if not rows:
        raise ValueError("empty manifest")
    ids = set()
    for r in rows:
        rid = r["id"]
        if rid in ids:
            raise ValueError(f"duplicate row id: {rid}")
        ids.add(rid)
        if r["source"] not in ("PDB", "TR0", "DRACO", "SPOT_TR0", "RNAStrAlign", "STRAND", "chainbreak"):
            raise ValueError(f"bad source: {r['source']}")
        if not r["chains"]:
            raise ValueError(f"empty chains: {rid}")
        llen = sum(len(c["sequence"]) for c in r["chains"]) + 8 * (len(r["chains"]) - 1)
        if llen > max_layout_len:
            raise ValueError(f"layout {llen} > {max_layout_len}: {rid}")
    return ds25.digest([r["id"] for r in rows])


class ZeroMSAGuardV4:
    """Hard runtime guard ensuring ZERO MSA files/arrays/masks are ever touched."""

    def __init__(self) -> None:
        self.reset()
        self._installed = False

    def reset(self) -> None:
        self.msa_files_opened = 0
        self.msa_arrays_loaded = 0
        self.msa_nonzero_mask_count = 0
        self.msa_nonzero_value_count = 0
        self.clean_files_opened = 0
        self.unique_paths_opened: set[str] = set()
        self.keys_seen: collections.Counter = collections.Counter()

    def install(self) -> None:
        if self._installed:
            return
        guard = self

        def guarded_read_chain(path: Path) -> Dict[str, np.ndarray]:
            rp = Path(path).resolve()
            sp = str(rp)
            if "/msa/" in sp or rp.parent.name == "msa":
                guard.msa_files_opened += 1
                raise RuntimeError(f"HARD BLOCK: MSA path touched: {sp}")
            if not any(sp.startswith(str(rt) + os.sep) for rt in ALLOWED_FEAT_ROOTS):
                raise RuntimeError(f"HARD BLOCK: Feature path outside v4 nomsa vaults: {sp}")
            with np.load(rp, allow_pickle=False) as z:
                out = {}
                for k in z.files:
                    if "msa" in k.lower():
                        guard.msa_arrays_loaded += 1
                        raise RuntimeError(f"HARD BLOCK: MSA key {k} inside {sp}")
                    if k.removesuffix("_mask") in (rf_feat.RESIDUE.keys() | rf_feat.PAIR.keys()):
                        assert k in ALLOWED_NON_MSA_KEYS, f"Unexpected key {k}"
                        out[k] = z[k]
                        guard.keys_seen[k] += 1
            guard.clean_files_opened += 1
            guard.unique_paths_opened.add(sp)
            return out

        rf_feat.read_chain = guarded_read_chain  # type: ignore[assignment]
        self._installed = True

    def audit_batch(self, v: Dict[str, Any], m: Dict[str, torch.Tensor]) -> None:
        for k in ("msa_res", "msa_pair"):
            if bool(m[k].any().item()):
                self.msa_nonzero_mask_count += 1
                raise RuntimeError(f"HARD BLOCK: non-zero MSA mask in {k}")
            if float(v[k].abs().max().item()) > 0.0:
                self.msa_nonzero_value_count += 1
                raise RuntimeError(f"HARD BLOCK: non-zero MSA value in {k}")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "msa_files_opened": self.msa_files_opened,
            "msa_arrays_loaded": self.msa_arrays_loaded,
            "msa_nonzero_mask_count": self.msa_nonzero_mask_count,
            "msa_nonzero_value_count": self.msa_nonzero_value_count,
            "clean_files_opened": self.clean_files_opened,
            "unique_clean_files_opened": len(self.unique_paths_opened),
            "keys_loaded": dict(sorted(self.keys_seen.items())),
        }


def rate(step: int, n: int) -> float:
    if step <= 500:
        return 3e-4 * step / 500
    return 1e-5 + 2.9e-4 * (1.0 + math.cos(math.pi * (step - 500) / max(1, n - 500))) / 2.0


def model_init_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def dimer_blocks_v4(chains_meta: List[dict], fit: dict) -> List[dict]:
    """Build inter-chain dimer blocks, supporting both full chains and right-aligned window slices."""
    if not fit:
        return []
    if fit["provider"] != ds25.VERSION or fit["features"] != list(ds25.FEATURES) or fit["training_pairs"] < 1:
        raise ValueError("fit schema")
    out = []
    for idx_u in range(len(chains_meta)):
        for idx_v in range(idx_u + 1, len(chains_meta)):
            cu, cv = chains_meta[idx_u], chains_meta[idx_v]
            u, v = cu["id"], cv["id"]
            a_full = cu.get("orig_sequence", cu["sequence"]).upper().replace("T", "U")
            b_full = cv.get("orig_sequence", cv["sequence"]).upper().replace("T", "U")
            lu, ru = cu.get("orig_slice", [0, len(a_full)])
            lv, rv = cv.get("orig_slice", [0, len(b_full)])
            path = resolve_dimer_path(None, a_full, b_full)
            if not ds25.dimer_exists(path):
                continue
            i, j, p, x, connected = ds25.read_dimer(path)
            if a_full > b_full:
                i, j = j, i
            mask = (i >= lu) & (i < ru) & (j >= lv) & (j < rv)
            ii = (i[mask] - lu + 1).tolist()
            jj = (j[mask] - lv + 1).tolist()
            pp = p[mask].tolist()
            z = (np.clip(x, fit["low"], fit["high"]) - fit["mean"]) / fit["sd"]
            out.append(dict(
                chains=[u, v],
                descriptor=[*z, float(a_full == b_full), float(connected)],
                bpp=list(zip(ii, jj, pp)),
            ))
    return out


def assemble_v4(
    row: dict,
    feat_index: Path,
    fit: dict,
    tape: dict,
    device: torch.device,
    shuffle: bool = True,
) -> Tuple[Any, Dict[str, Any], Dict[str, torch.Tensor]]:
    """Assemble layout + physically zero-MSA features, slicing parent chain features for 1025..1500 right-aligned windows."""
    chains = list(row["chains"])
    if shuffle:
        random.Random(tape["order"]).shuffle(chains)
    layout = ds25.make_layout(chains, device)
    drop = {k for group, flag in zip(ds25.GROUPS, tape["drop"]) if flag for k in group}

    # Pre-slice any chain that carries `orig_seq_sha256` + `orig_slice` (goes through ZeroMSAGuardV4!)
    sliced_feats: Dict[str, Dict[str, np.ndarray]] = {}
    has_sliced = False
    for c in chains:
        if "orig_slice" in c and "orig_seq_sha256" in c:
            has_sliced = True
            l0, r0 = int(c["orig_slice"][0]), int(c["orig_slice"][1])
            p_sha = str(c["orig_seq_sha256"])
            arrs: Dict[str, np.ndarray] = {}
            for path in rf_feat.chain_paths(Path(feat_index), p_sha):
                for k, arr in rf_feat.read_chain(Path(path)).items():
                    base_k = k.removesuffix("_mask")
                    if base_k in rf_feat.PAIR:
                        arrs[k] = arr[l0:r0, l0:r0]
                    elif base_k in rf_feat.RESIDUE:
                        arrs[k] = arr[l0:r0]
            sliced_feats[c["id"]] = arrs

    safe: Dict[str, Any] = {"chains": chains}
    if sliced_feats:
        safe["features"] = sliced_feats
    safe["inter_thermo"] = [] if "inter_thermo" in drop else dimer_blocks_v4(chains, fit)

    # For rows with sliced chains, load unsliced chains individually and sliced chains from safe["features"]
    if not has_sliced:
        vals, masks = rf_feat.compose_features(layout, safe, feat_index, drop=drop, require_embedding=False)
    else:
        for c in chains:
            if c["id"] not in sliced_feats:
                seq_s = c["sequence"].upper().replace("T", "U")
                key = hashlib.sha256(seq_s.encode("ascii")).hexdigest()
                arrs = {}
                for path in rf_feat.chain_paths(Path(feat_index), key):
                    arrs.update(rf_feat.read_chain(Path(path)))
                sliced_feats[c["id"]] = arrs
        vals, masks = rf_feat.compose_features(layout, safe, feature_dir=None, drop=drop, require_embedding=False)
    return layout, vals, masks


def run_train(
    manifest_path: Path,
    feat_index: Path,
    steps: int,
    out_dir: Path,
    seed: int,
    save_grid: List[int],
    device: torch.device,
    resume_ckpt: Optional[Path] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = ZeroMSAGuardV4()
    guard.install()

    rows = ds25.read_rows(manifest_path)
    man_sha = validate_v4(rows, MAX_LAYOUT_LEN)
    fit = ds25.fit_thermo(rows, DIMER_ROOTS[0])

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    free_b, total_b = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))

    model = RFMcoFold(thermo_mode="T3").to(device).train()
    init_sha = model_init_sha256(model)
    ema = copy.deepcopy(model).eval()
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.05},
            {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=3e-4,
        foreach=False,
    )
    sampler = ds25.Sampler(rows, seed)

    contract = {
        "version": "RFMcoFold-v4-nomsa-L1024",
        "manifest_path": str(manifest_path.resolve()),
        "manifest_id_digest": man_sha,
        "n_rows": len(rows),
        "feature_index": str(feat_index.resolve()),
        "dimer_roots": [str(r) for r in DIMER_ROOTS],
        "fit": fit,
        "fit_sha256": ds25.digest(fit),
        "steps": steps,
        "seed": seed,
        "max_layout_len": MAX_LAYOUT_LEN,
        "mode": "T3",
        "zero_weight": 0.05,
        "grid": sorted(save_grid),
        "msa_policy": "PHYSICALLY_DISABLED_ZERO_MSA_V4",
        "clean_base_init_sha256": init_sha,
    }

    start_step = 0
    if resume_ckpt is not None:
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        ck_c = ck["contract"]
        assert ck_c["manifest_id_digest"] == man_sha, "Resume manifest mismatch!"
        assert ck_c["fit_sha256"] == contract["fit_sha256"], "Resume thermo_fit mismatch!"
        assert int(ck_c["seed"]) == int(seed), "Resume seed mismatch!"
        model.load_state_dict(ck["live"], strict=True)
        ema.load_state_dict(ck["ema"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        sampler = ck["sampler"]
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"], device)
        start_step = int(ck["step"])
        contract["clean_base_init_sha256"] = ck_c["clean_base_init_sha256"]
        contract["resumed_from"] = str(resume_ckpt.resolve())
        contract["resumed_at_step"] = start_step
        print(f"[RFM-v4 {out_dir.name}] RESUMED from {resume_ckpt} at step {start_step}/{steps}", flush=True)
        del ck

    (out_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    (out_dir / "thermo_fit.json").write_text(json.dumps(fit, indent=2) + "\n")

    times: List[float] = []
    t_global = time.perf_counter()
    log_mode = "a" if (resume_ckpt is not None and (out_dir / "updates.jsonl").is_file()) else "w"
    with (out_dir / "updates.jsonl").open(log_mode, encoding="utf-8") as log:
        for step in range(start_step + 1, steps + 1):
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            cur_lr = rate(step, steps)
            for grp in opt.param_groups:
                grp["lr"] = cur_lr

            record = []
            accumulated: Dict[torch.nn.Parameter, torch.Tensor] = {}
            for mi in range(2):
                r = rows[sampler.draw()]
                tape = ds25.slot(seed, step, mi, False)
                torch.manual_seed(tape["seed"])
                random.seed(tape["seed"])
                np.random.seed(tape["seed"] % (2**32))
                layout, v, m = assemble_v4(r, feat_index, fit, tape, device, shuffle=True)
                guard.audit_batch(v, m)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    output = model(layout, v, m, depth=tape["depth"])
                loss, metrics = objective(output, layout, r, "T3", zero_weight=0.05)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step} mi {mi} id={r['id']}")
                (loss / 2.0).backward()
                gn = float(torch.stack([p.grad.detach().float().norm() for p in params if p.grad is not None]).norm())
                if mi == 0:
                    for p in params:
                        if p.grad is not None:
                            accumulated[p] = p.grad
                            p.grad = None
                else:
                    for p, g in accumulated.items():
                        if p.grad is None:
                            p.grad = g
                        else:
                            p.grad.add_(g)
                sampler.norms[ds25.stratum(r)][r["block_id"]] += gn
                record.append(dict(
                    source=r["source"],
                    stratum=ds25.stratum(r),
                    id=r["id"],
                    L=len(layout.tokens),
                    loss=float(loss.detach()),
                    grad_norm=gn,
                    **metrics,
                ))
                del output, loss, v, m
            accumulated.clear()
            tot_gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            opt.step()
            with torch.no_grad():
                for q, p in zip(ema.parameters(), params):
                    q.lerp_(p, 0.001)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            times.append(elapsed)
            peak_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
            if peak_gb > 70.0:
                raise MemoryError(f"Peak reserved {peak_gb:.2f} GiB > 70 GiB gate!")

            print(
                json.dumps(dict(
                    step=step,
                    slots=record,
                    grad_norm=round(tot_gn, 5),
                    lr=cur_lr,
                    seconds=round(elapsed, 4),
                    peak_gib=round(peak_gb, 3),
                ), allow_nan=False),
                file=log,
                flush=True,
            )
            if step % 500 == 0 or step == start_step + 1 or step == steps:
                done_now = max(1, step - start_step)
                avg_s = (time.perf_counter() - t_global) / done_now
                eta_h = (steps - step) * avg_s / 3600.0
                print(
                    f"[RFM-v4 {out_dir.name}] step {step}/{steps} | avg={avg_s:.3f}s/st | "
                    f"peak={peak_gb:.2f}GiB | loss={record[0]['loss']:.4f} | ETA={eta_h:.2f}h",
                    flush=True,
                )
            if step in save_grid:
                tmp = out_dir / f"step{step}.tmp"
                torch.save(
                    dict(
                        contract=contract,
                        step=step,
                        live=model.state_dict(),
                        ema=ema.state_dict(),
                        optimizer=opt.state_dict(),
                        sampler=sampler,
                        cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device),
                    ),
                    tmp,
                )
                os.replace(tmp, out_dir / f"step{step}.pt")

    snap = guard.snapshot()
    assert snap["msa_files_opened"] == 0 and snap["msa_arrays_loaded"] == 0 and snap["msa_nonzero_mask_count"] == 0
    summary = dict(
        steps=steps,
        n_rows=len(rows),
        n_eff=sampler.n_eff(),
        p50_s=round(float(np.median(times)), 4),
        p95_s=round(float(np.quantile(times, 0.95)), 4),
        mean_s=round(float(np.mean(times)), 4),
        total_hours=round((time.perf_counter() - t_global) / 3600.0, 3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
        nomsa_telemetry=snap,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("[RFM-v4 COMPLETE]", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--feat-index", type=Path, default=V4_DELTA / "feature_index_v4_nomsa.json")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--grid", nargs="+", type=int, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    grid = args.grid if args.grid else sorted({args.steps // 2, args.steps})
    device = torch.device("cuda:0")
    run_train(args.manifest, args.feat_index, args.steps, args.out, args.seed, grid, device, resume_ckpt=args.resume)


if __name__ == "__main__":
    main()
