#!/usr/bin/env python3
"""W16 Step 3c: Dual-GPU RTX 4090 `RFMcoFold-v4 Full` (`step24000.pt`, `8963fbd5...`, `T=1.0`, `ZeroMSAGuardV4 0/0/0/0`)
2D Prior Export for the `+7,000` NEW Rfam 15.0 targets, followed by strict merge & verification with W12's
3,744 bindings (`3,000` Rfam 15.0 prefix + `744` Tier-1 & aliases)!

Produces:
  - `rfm_v4_full_priors/assemblies/full/<target_id>.npz` (7,000 new verified `.npz` files)
  - `rfm_v4_full_rfam15_10k_bindings.json` (all 10,000 Rfam 15.0 targets: 3,000 W12 + 7,000 W16)
  - `rfm_v4_full_stage2_all_10744_bindings.json` (all 10,000 Rfam 15.0 + 744 W12 Tier-1 & aliases = 10,744 bindings)
  - `provider_readback_audit.json` (`RFMv4PriorProvider(mode="eval_full")` readback across all window targets + Layer 1/2/3 + Tier-1!)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W12_DIR = HUB / "node4090/w12_rfm_v4_full_stage2_3711"
W16_DIR = HUB / "node4090/w16_rfam15_10k_distill_and_legal_msa"
POOL_JSONL = W16_DIR / "rfam15_distill_10000.jsonl"

CKPT_PATH = PHASE0 / "rfm_v4_runs/full/step24000.pt"
THERMO_FIT_PATH = PHASE0 / "rfm_v4_runs/full/thermo_fit.json"
EXPECTED_FULL_CKPT_SHA = "8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7"
EXPECTED_W12_BINDINGS_SHA = "b8ccd1e40c4ffa7e71ae110082ba6480aeeaebad95cea996004395a43906a5bf"

if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))

import export_rfm_v4_oof_priors as base_exp  # noqa: E402
import guard351  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_export_shard(shard_idx: int, num_shards: int, device_str: str) -> None:
    assert 0 <= shard_idx < num_shards
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    import train_rfm_v4_nomsa as tr_v4
    w16_nomsa_dir = (W16_DIR / "rfm_v4_nomsa").resolve()
    tr_v4.ALLOWED_FEAT_ROOTS = tuple(tr_v4.ALLOWED_FEAT_ROOTS) + (w16_nomsa_dir,)
    guard = base_exp.ZeroMSAGuardV4()
    guard.install()

    ckpt_sha = sha_file(CKPT_PATH)
    assert ckpt_sha == EXPECTED_FULL_CKPT_SHA, f"Full ckpt SHA mismatch: {ckpt_sha}"
    fit = json.loads(THERMO_FIT_PATH.read_text(encoding="utf-8"))
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    assert int(ck.get("step", -1)) == 24000
    contract = ck.get("contract", {})
    assert contract.get("version") == "RFMcoFold-v4-nomsa-L1024"
    assert contract.get("msa_policy") == base_exp.MSA_POLICY

    device = torch.device(device_str)
    model = base_exp.RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    del ck

    all_rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    new7k = [r for r in all_rows if not r.get("w4_prefix_member", False)]
    assert len(new7k) == 7000
    ordered = sorted(new7k, key=lambda r: (-int(r["length"]), r["target_id"]))
    my_items = ordered[shard_idx::num_shards]

    fidx_path = w16_nomsa_dir / "feature_index_rfam15_new7k_nomsa.json"
    fidx_map = json.loads(fidx_path.read_text(encoding="utf-8"))

    out_root = W16_DIR / "rfm_v4_full_priors"
    npz_dir = out_root / "assemblies/full"
    npz_dir.mkdir(parents=True, exist_ok=True)

    bindings: Dict[str, Dict[str, Any]] = {}
    n_full = 0
    n_win = 0
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for idx, rec in enumerate(my_items, 1):
        tid = str(rec["target_id"])
        ns = base_exp.norm_rna(str(rec["sequence"]))
        sh = base_exp.seq_sha(ns)
        assert sh == str(rec["seq_sha256"]) and sh in fidx_map
        clens = [len(ns)]
        out_p = npz_dir / f"{tid}.npz"

        if out_p.is_file():
            fsha = base_exp.verify_npz_v4(out_p, clens, "full", ckpt_sha)
            with np.load(out_p, allow_pickle=False) as z:
                wmode = str(z["window_mode"].item())
                wstarts = [int(x) for x in z["window_starts"].tolist()]
            if wmode == "full":
                n_full += 1
            else:
                n_win += 1
            b_rec = {
                "pdb_id": tid, "mode": "full", "teacher": "full", "temp_T": 1.0,
                "model_sha256": ckpt_sha, "npz_path": str(out_p.resolve()), "file_sha256": fsha,
                "window_mode": wmode, "window_starts": wstarts,
                "target_chain_order": ["A0"], "target_asym_id_ints": [0],
                "target_chain_shas": [sh], "target_chain_lengths": clens,
                "src_indices_in_target_order": [0],
            }
            with np.load(out_p, allow_pickle=False) as z:
                guard351.check_npz(z, b_rec)
            bindings[tid] = b_rec
            continue

        chains = [{
            "id": "A0", "asym_id_int": 0, "sequence": ns, "seq_sha256": sh,
            "length": len(ns), "orig_positions": list(range(1, len(ns) + 1)),
        }]
        data = base_exp.infer_assembly(model, chains, fidx_path, fit, guard, device, temp_T=1.0)
        if data["window_mode"] == "full":
            n_full += 1
        else:
            n_win += 1
        mapping = [("A0", pos1) for pos1 in range(1, len(ns) + 1)]
        base_exp.atomic_savez(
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
                "chain_order": np.asarray(json.dumps(["A0"])),
                "chain_shas": np.asarray(json.dumps([sh])),
                "teacher": np.asarray("full"),
                "msa_policy": np.asarray(base_exp.MSA_POLICY),
                "version": np.asarray("250630.v4_nomsa"),
                "temp_T": np.asarray(1.0, dtype=np.float32),
                "model_sha256": np.asarray(ckpt_sha),
                "pdb_id": np.asarray(tid),
            },
        )
        fsha = base_exp.verify_npz_v4(out_p, clens, "full", ckpt_sha)
        b_rec = {
            "pdb_id": tid, "mode": "full", "teacher": "full", "temp_T": 1.0,
            "model_sha256": ckpt_sha, "npz_path": str(out_p.resolve()), "file_sha256": fsha,
            "window_mode": data["window_mode"], "window_starts": [int(x) for x in data["window_starts"].tolist()],
            "target_chain_order": ["A0"], "target_asym_id_ints": [0],
            "target_chain_shas": [sh], "target_chain_lengths": clens,
            "src_indices_in_target_order": [0],
        }
        with np.load(out_p, allow_pickle=False) as z:
            guard351.check_npz(z, b_rec)
        bindings[tid] = b_rec
        if idx <= 5 or idx % 250 == 0 or idx == len(my_items):
            print(f"[W16-RFM-Full s{shard_idx}/{num_shards}] {idx}/{len(my_items)} L={len(ns)} {data['window_mode']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    telem = guard.snapshot()
    assert (
        telem["msa_files_opened"] == 0
        and telem["msa_arrays_loaded"] == 0
        and telem["msa_nonzero_mask_count"] == 0
        and telem["msa_nonzero_value_count"] == 0
    ), f"ZeroMSAGuardV4 violation: {telem}"
    out_shard = {
        "exporter": "w16_step3c_export_rfm_full_new7k",
        "teacher": "full", "mode": "full", "ckpt_path": str(CKPT_PATH), "ckpt_step": 24000,
        "dryrun_only_not_production": False, "model_sha256": ckpt_sha, "temp_T": 1.0,
        "shard_idx": shard_idx, "num_shards": num_shards,
        "n_unique_targets": len(my_items), "n_bindings_total": len(bindings),
        "n_full": n_full, "n_window": n_win,
        "infer_elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3),
        "nomsa_telemetry": telem,
        "bindings": bindings,
    }
    sp = out_root / f"bindings_new7k_full_s{shard_idx}of{num_shards}.json"
    tmp = sp.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_shard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, sp)
    print(f"[W16-RFM-Full s{shard_idx} DONE] n={len(bindings)} full={n_full} win={n_win} elapsed={out_shard['infer_elapsed_s']}s vram={out_shard['peak_vram_gib']}GiB guard={telem}", flush=True)


def run_merge_and_verify() -> None:
    t0 = time.perf_counter()
    out_root = W16_DIR / "rfm_v4_full_priors"
    s0_p = out_root / "bindings_new7k_full_s0of2.json"
    s1_p = out_root / "bindings_new7k_full_s1of2.json"
    s0 = json.loads(s0_p.read_text(encoding="utf-8"))
    s1 = json.loads(s1_p.read_text(encoding="utf-8"))

    for label, s in (("s0of2", s0), ("s1of2", s1)):
        assert int(s["ckpt_step"]) == 24000 and s["dryrun_only_not_production"] is False
        assert float(s["temp_T"]) == 1.0 and s["model_sha256"] == EXPECTED_FULL_CKPT_SHA
        nt = s["nomsa_telemetry"]
        assert nt["msa_files_opened"] == 0 and nt["msa_arrays_loaded"] == 0 and nt["msa_nonzero_mask_count"] == 0 and nt["msa_nonzero_value_count"] == 0

    w12_p = W12_DIR / "rfm_v4_full_stage2_bindings.json"
    assert sha_file(w12_p) == EXPECTED_W12_BINDINGS_SHA, "W12 bindings SHA mismatch!"
    w12 = json.loads(w12_p.read_text(encoding="utf-8"))
    w12_b = w12["bindings"]
    w12_rfam = {k: v for k, v in w12_b.items() if k.startswith("rfam15_")}
    w12_tier1 = {k: v for k, v in w12_b.items() if not k.startswith("rfam15_")}
    assert len(w12_rfam) == 3000 and len(w12_tier1) == 744

    b0, b1 = s0["bindings"], s1["bindings"]
    assert not (set(b0.keys()) & set(b1.keys()))
    new7k_b = {**b0, **b1}
    assert len(new7k_b) == 7000
    assert not (set(new7k_b.keys()) & set(w12_b.keys()))

    # Independently verify EVERY SINGLE ONE of the 7,000 new .npz files!
    new_win_ids: List[str] = []
    for pid, rec in sorted(new7k_b.items()):
        npz_p = Path(rec["npz_path"])
        fsha = base_exp.verify_npz_v4(npz_p, rec["target_chain_lengths"], "full", EXPECTED_FULL_CKPT_SHA)
        assert fsha == rec["file_sha256"]
        with np.load(npz_p, allow_pickle=False) as z:
            guard351.check_npz(z, rec)
            if rec["window_mode"] == "window_1024_512_right":
                new_win_ids.append(pid)
                unobs = ~z["rfm_valid"]
                np.fill_diagonal(unobs, False)
                assert unobs.any() and float(np.abs(z["rfm_pair"][:, :, :20][unobs]).max()) == 0.0

    # Verify W4/W12 3,000 prefix exact match against rfam15_distill_10000.jsonl!
    pool_rows = [json.loads(l) for l in POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    assert len(pool_rows) == 10000
    rfam10k_b = {k: (w12_rfam[k] if k in w12_rfam else new7k_b[k]) for k in sorted(set(w12_rfam.keys()) | set(new7k_b.keys()))}
    assert len(rfam10k_b) == 10000
    for r in pool_rows:
        tid = r["target_id"]
        assert tid in rfam10k_b and rfam10k_b[tid]["target_chain_shas"] == [r["seq_sha256"]] and rfam10k_b[tid]["target_chain_lengths"] == [int(r["length"])]

    all_stage2_b = {k: (rfam10k_b[k] if k in rfam10k_b else w12_tier1[k]) for k in sorted(set(rfam10k_b.keys()) | set(w12_tier1.keys()))}
    assert len(all_stage2_b) == 10744

    all_win_ids = sorted(k for k, v in rfam10k_b.items() if v["window_mode"] == "window_1024_512_right")
    base_meta = {
        "exporter": "w16_step3c_export_rfm_full_new7k",
        "teacher": "full", "mode": "full", "ckpt_path": str(CKPT_PATH), "ckpt_step": 24000,
        "dryrun_only_not_production": False, "model_sha256": EXPECTED_FULL_CKPT_SHA, "temp_T": 1.0,
        "w12_source_bindings_sha256": EXPECTED_W12_BINDINGS_SHA,
        "nomsa_telemetry": {
            "msa_files_opened": 0, "msa_arrays_loaded": 0,
            "msa_nonzero_mask_count": 0, "msa_nonzero_value_count": 0,
            "clean_files_opened_new7k": int(s0["nomsa_telemetry"]["clean_files_opened"]) + int(s1["nomsa_telemetry"]["clean_files_opened"]),
        },
        "new7k_shards": {
            "s0of2": {"sha256": sha_file(s0_p), "n": int(s0["n_bindings_total"]), "elapsed_s": float(s0["infer_elapsed_s"]), "peak_vram_gib": float(s0["peak_vram_gib"])},
            "s1of2": {"sha256": sha_file(s1_p), "n": int(s1["n_bindings_total"]), "elapsed_s": float(s1["infer_elapsed_s"]), "peak_vram_gib": float(s1["peak_vram_gib"])},
        },
    }

    rfam10k_doc = {
        **base_meta,
        "scope": "rfam15_10000_only",
        "n_bindings_total": len(rfam10k_b),
        "n_w12_reused": 3000,
        "n_w16_new": 7000,
        "n_full": len(rfam10k_b) - len(all_win_ids),
        "n_window": len(all_win_ids),
        "window_ids": all_win_ids,
        "bindings": rfam10k_b,
    }
    rfam10k_p = W16_DIR / "rfm_v4_full_rfam15_10k_bindings.json"
    tmp1 = rfam10k_p.with_suffix(".tmp")
    tmp1.write_text(json.dumps(rfam10k_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp1, rfam10k_p)

    all_doc = {
        **base_meta,
        "scope": "stage2_all_rfam15_10000_plus_tier1_744",
        "n_bindings_total": len(all_stage2_b),
        "n_rfam15_bindings": len(rfam10k_b),
        "n_tier1_and_alias_bindings": len(w12_tier1),
        "n_full": len(all_stage2_b) - len(all_win_ids),
        "n_window": len(all_win_ids),
        "window_ids": all_win_ids,
        "bindings": all_stage2_b,
    }
    all_p = W16_DIR / "rfm_v4_full_stage2_all_10744_bindings.json"
    tmp2 = all_p.with_suffix(".tmp")
    tmp2.write_text(json.dumps(all_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp2, all_p)

    # Spotlight RFMv4PriorProvider(mode="eval_full") readback audit!
    prov = RFMv4PriorProvider(mode="eval_full", bindings_json=all_p)
    spot_ids = list(all_win_ids) + [
        "rfam15_rf00167",
        "tier1_t1_xsi_kta_pmc4755865",
        next(r["target_id"] for r in pool_rows if r["selection_layer"] == "layer2_remaining_rfam15_families"),
        next(r["target_id"] for r in pool_rows if r["selection_layer"] == "layer3_within_family_le80_diverse"),
    ]
    spot_ids = list(dict.fromkeys(spot_ids))
    spot_res = []
    for pid in spot_ids:
        b = all_stage2_b[pid]
        clens, aids, shas = b["target_chain_lengths"], b["target_asym_id_ints"], b["target_chain_shas"]
        tot_l = sum(clens)
        cond = prov.build_cond(
            pdb_id=pid, orig_n_rna_chains=len(clens), n_tokens=tot_l,
            token_is_rna=np.ones(tot_l, dtype=bool),
            token_asym_id=np.concatenate([np.full(cl, aid, dtype=np.int64) for cl, aid in zip(clens, aids)]),
            token_entity_seq_sha=[sh for cl, sh in zip(clens, shas) for _ in range(cl)],
            token_orig_res_pos=np.concatenate([np.arange(cl, dtype=np.int64) for cl in clens]),
            enabled=True, slot_tag=f"w16_spot|{pid}",
        )
        assert cond["rna_2d_available"] is True and cond["rfm_used"] is True
        assert tuple(cond["rfm_pair"].shape) == (tot_l, tot_l, 24) and torch.isfinite(cond["rfm_pair"]).all()
        spot_res.append({"pdb_id": pid, "chain_lengths": clens, "window_mode": b["window_mode"], "valid_frac": round(float(cond["rfm_valid"].float().mean().item()), 5)})
    assert prov.forbidden_rfm_reads == 0 and prov.verification_failures == 0

    audit = {
        "status": "PASS",
        "rfam10k_bindings_sha256": sha_file(rfam10k_p),
        "all_10744_bindings_sha256": sha_file(all_p),
        "n_new7k_verified": len(new7k_b),
        "n_window_total": len(all_win_ids),
        "n_window_new7k": len(new_win_ids),
        "spotlight_readback": spot_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_root / "provider_readback_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[W16-RFM-Full MERGE PASS] 10k_sha={audit['rfam10k_bindings_sha256'][:16]} all10744_sha={audit['all_10744_bindings_sha256'][:16]} windows={len(all_win_ids)} (new={len(new_win_ids)}) elapsed={audit['elapsed_s']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["export", "merge"], required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    if args.action == "export":
        run_export_shard(args.shard_idx, args.num_shards, args.device)
    else:
        run_merge_and_verify()


if __name__ == "__main__":
    main()
