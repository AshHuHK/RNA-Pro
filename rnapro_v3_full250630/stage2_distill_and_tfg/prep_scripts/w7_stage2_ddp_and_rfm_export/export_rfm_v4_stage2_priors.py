#!/usr/bin/env python3
"""Task 3A (`W7_4090_STAGE2_TRAINER_MIXED_SCHED_AND_RFM_EXPORT_PREP`):
Physically Zero-MSA RFMcoFold-v4 Stage-2 Prior Exporter (`export_rfm_v4_stage2_priors.py`).

Strictly reuses `phase0_full250630/export_rfm_v4_oof_priors.py`'s exact:
  - `<= 1,024` full joint assembly inference (`window_mode == "full"`)
  - `1,025..1,500` right-aligned `1024/512` sliding-window FP32 `sum/count` averaging with explicit
    unknown mask (`rfm_valid=False` on unobserved cross-corner pairs, `window_mode == "window_1024_512_right"`)
  - `ZeroMSAGuardV4` (`0/0/0/0`), `temp_T=1.0`, `verify_npz_v4`, and `guard351.check_npz`
  - Outputs `RFMv4PriorProvider(mode="eval_full")`-ready `.npz` + `bindings_stage2_full_s{shard}of{num_shards}.json`!

Supports sharded export across Stage-2 `w4` Rfam 15.0 (3,000 chains) + `w5` Tier-1 (711 unique chains / 736 hints)
AND alias bindings matching Stage-2 `.pkl.gz` bioassembly `pdb_id`s (`rfam15_{ac}`, `tfg_{slug}_{tag}`).

Production guard: enforces `ck['step'] == 24000` by default; pass `--dryrun_allow_intermediate_ckpt 1`
ONLY for benchmarking/dry-runs with intermediate checkpoints (explicitly stamped `dryrun_only_not_production=True`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"

if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))

import export_rfm_v4_oof_priors as base_exp  # noqa: E402
import guard351  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402


def build_merged_stage2_feature_index(out_path: Path) -> Tuple[Path, Dict[str, List[str]]]:
    """Merge w4 Rfam 15.0 + w5 Tier-1 + master v4 zero-MSA feature indices into a read-only local JSON."""
    merged: Dict[str, List[str]] = {}
    master_p = PHASE0 / "rfm_v4_features_delta/feature_index_v4_nomsa.json"
    if master_p.exists():
        merged.update(json.loads(master_p.read_text(encoding="utf-8")))
    w4_p = W4_DIR / "rfm_v4_nomsa/feature_index_rfam15_nomsa.json"
    if w4_p.exists():
        merged.update(json.loads(w4_p.read_text(encoding="utf-8")))
    t1_lk_p = W5_DIR / "tier1_tfg_hints_pack/tier1_feature_lookup.json"
    if t1_lk_p.exists():
        lk = json.loads(t1_lk_p.read_text(encoding="utf-8"))
        for sha, info in lk.items():
            npzp = info.get("rfm_v4_nomsa_npz")
            if npzp:
                merged[sha] = [str(npzp)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged) + "\n", encoding="utf-8")
    return out_path, merged


def collect_stage2_targets(
    *,
    source: str,
    rfam_acs: Sequence[str],
    tier1_hint_ids: Sequence[str],
    alias_manifests: Sequence[Path],
) -> List[Dict[str, Any]]:
    """Collect normalized Stage-2 export items (`target_id`, `source_group`, `sequences`, `aliases`)."""
    items: List[Dict[str, Any]] = []
    # Map rfam_ac / hint_id -> extra Stage-2 bioassembly pdb_id aliases (e.g. rfam15_rf03160, tfg_..._state0)
    aliases_by_key: Dict[str, List[str]] = {}
    for mp in alias_manifests:
        if mp.is_file():
            for ln in mp.open("r", encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                pid = str(r["pdb_id"]).lower()
                if r.get("rfam_ac"):
                    aliases_by_key.setdefault(str(r["rfam_ac"]), []).append(pid)
                if r.get("hint_id"):
                    aliases_by_key.setdefault(str(r["hint_id"]), []).append(pid)

    if source in ("rfam15", "both"):
        rf_rows = [json.loads(l) for l in (W4_DIR / "rfam15_distill_3000.jsonl").open("r", encoding="utf-8") if l.strip()]
        if rfam_acs:
            by_ac = {str(r["rfam_ac"]): r for r in rf_rows}
            rf_rows = [by_ac[ac] for ac in rfam_acs]
        for r in rf_rows:
            ac = str(r["rfam_ac"])
            seq = base_exp.norm_rna(str(r["sequence"]))
            if len(seq) > base_exp.MAX_WIN_LEN:
                continue
            tid = f"rfam15_{ac.lower()}"
            als = sorted(set([tid] + aliases_by_key.get(ac, [])))
            items.append({
                "target_id": tid,
                "source_group": "rfam15",
                "raw_id": ac,
                "sequences": [seq],
                "layout_len": len(seq),
                "aliases": als,
            })

    if source in ("tier1", "both"):
        t1_rows = [json.loads(l) for l in (W5_DIR / "tier1_tfg_hints_pack/tier1_hints_index.jsonl").open("r", encoding="utf-8") if l.strip()]
        if tier1_hint_ids:
            by_hid = {str(r["hint_id"]): r for r in t1_rows}
            t1_rows = [by_hid[h] for h in tier1_hint_ids]
        for r in t1_rows:
            hid = str(r["hint_id"])
            seqs = [base_exp.norm_rna(str(s)) for s in r["sequences"]]
            layout_len = sum(len(s) for s in seqs) + base_exp.GAP_LEN * (len(seqs) - 1)
            if layout_len > base_exp.MAX_WIN_LEN:
                continue
            safe_tid = f"tier1_{''.join(c if c.isalnum() else '_' for c in hid.lower()).strip('_')[:56]}"
            als = sorted(set([safe_tid] + aliases_by_key.get(hid, [])))
            items.append({
                "target_id": safe_tid,
                "source_group": "tier1_tfg",
                "raw_id": hid,
                "sequences": seqs,
                "layout_len": layout_len,
                "aliases": als,
            })

    items.sort(key=lambda x: (-int(x["layout_len"]), x["target_id"]))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 RFMcoFold-v4 Zero-MSA Prior Exporter (Rfam 15.0 + Tier-1)")
    ap.add_argument("--source", type=str, default="both", choices=["rfam15", "tier1", "both"])
    ap.add_argument("--rfam_acs", type=str, default="", help="Optional comma-separated Rfam ACs subset")
    ap.add_argument("--tier1_hint_ids", type=str, default="", help="Optional comma-separated Tier-1 hint_ids subset")
    ap.add_argument("--alias_manifests", type=str, default="", help="Optional Stage-2 manifests to emit pdb_id binding aliases")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--thermo-fit", type=Path, required=True)
    ap.add_argument("--temp-T", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dryrun_allow_intermediate_ckpt", type=int, default=0, choices=[0, 1])
    ap.add_argument("--verify_provider_readback", type=int, default=1, choices=[0, 1])
    args = ap.parse_args()

    assert 1.0 <= args.temp_T <= 4.0 and 0 <= args.shard_idx < args.num_shards
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.perf_counter()
    import train_rfm_v4_nomsa as tr_v4
    # Register our two signed Stage-2 zero-MSA vaults in-memory while keeping ZeroMSAGuardV4 100% active!
    tr_v4.ALLOWED_FEAT_ROOTS = tuple(tr_v4.ALLOWED_FEAT_ROOTS) + (
        (W4_DIR / "rfm_v4_nomsa").resolve(),
        (W5_DIR / "tier1_tfg_hints_pack/rfm_v4_nomsa_backfill").resolve(),
    )
    guard = base_exp.ZeroMSAGuardV4()
    guard.install()

    rfam_acs = [x.strip() for x in args.rfam_acs.split(",") if x.strip()]
    t1_hids = [x.strip() for x in args.tier1_hint_ids.split(",") if x.strip()]
    alias_mps = [Path(x.strip()) for x in args.alias_manifests.split(",") if x.strip()]
    all_items = collect_stage2_targets(
        source=args.source, rfam_acs=rfam_acs, tier1_hint_ids=t1_hids, alias_manifests=alias_mps
    )
    my_items = all_items[args.shard_idx :: args.num_shards]
    assert my_items, "No Stage-2 targets selected!"

    ckpt_sha = base_exp.sha_file(args.ckpt)
    fit = json.loads(args.thermo_fit.read_text(encoding="utf-8"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_step = int(ck.get("step", -1))
    contract = ck.get("contract", {})
    assert contract.get("version") == "RFMcoFold-v4-nomsa-L1024", f"Bad version: {contract.get('version')}"
    assert contract.get("msa_policy") == base_exp.MSA_POLICY, f"Bad msa_policy: {contract.get('msa_policy')}"
    if not args.dryrun_allow_intermediate_ckpt:
        assert ck_step == 24000, f"Production Stage-2 export requires full step=24000, got {ck_step}!"
    else:
        print(f"[STAGE2-RFM-EXPORT DRYRUN] Using intermediate ckpt step={ck_step} (NOT PRODUCTION!)", flush=True)

    device = torch.device(args.device)
    model = base_exp.RFMcoFold(thermo_mode="T3")
    model.load_state_dict(ck["ema"], strict=True)
    model.to(device).eval()
    del ck

    out_dir = Path(args.out_dir)
    npz_dir = out_dir / "assemblies" / "full"
    npz_dir.mkdir(parents=True, exist_ok=True)
    local_fidx, fidx_map = build_merged_stage2_feature_index(out_dir / f"_stage2_fidx_s{args.shard_idx}.json")

    bindings: Dict[str, Dict[str, Any]] = {}
    per_item_bench: List[Dict[str, Any]] = []
    n_full = 0
    n_win = 0
    torch.cuda.reset_peak_memory_stats(device)
    t_infer_start = time.perf_counter()

    for idx, it in enumerate(my_items, 1):
        ti0 = time.perf_counter()
        tid = it["target_id"]
        chains = []
        for ci, ns in enumerate(it["sequences"]):
            sh = base_exp.seq_sha(ns)
            assert sh in fidx_map, f"Missing zero-MSA precomputed feature for {tid} chain {ci} L={len(ns)} sha={sh}"
            chains.append({
                "id": f"A{ci}",
                "asym_id_int": ci,
                "sequence": ns,
                "seq_sha256": sh,
                "length": len(ns),
                "orig_positions": list(range(1, len(ns) + 1)),
            })
        clens = [c["length"] for c in chains]
        data = base_exp.infer_assembly(model, chains, local_fidx, fit, guard, device, temp_T=float(args.temp_T))
        if data["window_mode"] == "full":
            n_full += 1
        else:
            n_win += 1

        mapping = [(c["id"], pos1) for c in chains for pos1 in c["orig_positions"]]
        # Emit primary .npz and any Stage-2 bioassembly pdb_id alias .npz (each self-consistent with its own pdb_id!)
        for al_pid in it["aliases"]:
            out_p = npz_dir / f"{al_pid}.npz"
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
                    "chain_order": np.asarray(json.dumps([c["id"] for c in chains])),
                    "chain_shas": np.asarray(json.dumps([c["seq_sha256"] for c in chains])),
                    "teacher": np.asarray("full"),
                    "model_sha256": np.asarray(ckpt_sha),
                    "temp_T": np.asarray(args.temp_T, dtype=np.float32),
                    "pdb_id": np.asarray(al_pid),
                    "version": np.asarray("250630.v4_nomsa"),
                    "msa_policy": np.asarray(base_exp.MSA_POLICY),
                },
            )
            fsha = base_exp.verify_npz_v4(out_p, clens, "full", ckpt_sha)
            b_rec = {
                "pdb_id": al_pid,
                "teacher": "full",
                "mode": "full",
                "window_mode": data["window_mode"],
                "window_starts": data["window_starts"].tolist(),
                "model_sha256": ckpt_sha,
                "temp_T": float(args.temp_T),
                "npz_path": str(out_p.resolve()),
                "file_sha256": fsha,
                "src_indices_in_target_order": list(range(len(chains))),
                "target_asym_id_ints": [c["asym_id_int"] for c in chains],
                "target_chain_lengths": clens,
                "target_chain_order": [c["id"] for c in chains],
                "target_chain_shas": [c["seq_sha256"] for c in chains],
            }
            with np.load(out_p, allow_pickle=False) as zchk:
                guard351.check_npz(zchk, b_rec)
            bindings[al_pid] = b_rec

        dt_item = time.perf_counter() - ti0
        per_item_bench.append({
            "target_id": tid,
            "raw_id": it["raw_id"],
            "source_group": it["source_group"],
            "layout_len": int(it["layout_len"]),
            "chain_lengths": clens,
            "window_mode": str(data["window_mode"]),
            "valid_pair_frac": round(float(data["rfm_valid"].mean()), 5),
            "n_aliases": len(it["aliases"]),
            "elapsed_s": round(dt_item, 3),
        })
        print(
            f"[STAGE2-RFM {args.shard_idx}/{args.num_shards}] {idx}/{len(my_items)} {it['raw_id']} "
            f"({it['source_group']} L={it['layout_len']} {data['window_mode']} aliases={len(it['aliases'])}) {dt_item:.2f}s",
            flush=True,
        )

    t_infer_total = time.perf_counter() - t_infer_start
    peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
    snap = guard.snapshot()
    assert (
        snap["msa_files_opened"] == 0
        and snap["msa_arrays_loaded"] == 0
        and snap["msa_nonzero_mask_count"] == 0
        and snap["msa_nonzero_value_count"] == 0
    ), f"ZeroMSAGuardV4 violated: {snap}"
    local_fidx.unlink(missing_ok=True)

    bindings_path = out_dir / f"bindings_stage2_full_s{args.shard_idx}of{args.num_shards}.json"
    out_obj = {
        "exporter": "export_rfm_v4_stage2_priors_v1",
        "teacher": "full",
        "mode": "full",
        "ckpt_path": str(args.ckpt),
        "ckpt_step": ck_step,
        "dryrun_only_not_production": bool(args.dryrun_allow_intermediate_ckpt),
        "model_sha256": ckpt_sha,
        "temp_T": float(args.temp_T),
        "n_unique_targets": len(my_items),
        "n_bindings_total": len(bindings),
        "n_full": n_full,
        "n_window": n_win,
        "nomsa_telemetry": snap,
        "peak_vram_gib": peak_gib,
        "infer_elapsed_s": round(t_infer_total, 2),
        "mean_s_per_target": round(t_infer_total / max(1, len(my_items)), 3),
        "est_3711_chains_2x4090_min": round((3711.0 * (t_infer_total / max(1, len(my_items)))) / (2.0 * 60.0), 1),
        "per_item_bench": per_item_bench,
        "bindings": bindings,
    }
    bindings_path.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # End-to-end RFMv4PriorProvider(mode="eval_full") readback audit!
    if args.verify_provider_readback:
        prov = RFMv4PriorProvider(mode="eval_full", bindings_json=bindings_path)
        n_ok = 0
        for al_pid, b in bindings.items():
            clens = b["target_chain_lengths"]
            aids = b["target_asym_id_ints"]
            shas = b["target_chain_shas"]
            tok_is_rna = np.ones(sum(clens), dtype=bool)
            tok_asym = np.concatenate([np.full(cl, aid, dtype=np.int64) for cl, aid in zip(clens, aids)])
            tok_sha = [sh for cl, sh in zip(clens, shas) for _ in range(cl)]
            tok_pos = np.concatenate([np.arange(cl, dtype=np.int64) for cl in clens])
            cond = prov.build_cond(
                pdb_id=al_pid,
                orig_n_rna_chains=len(clens),
                n_tokens=sum(clens),
                token_is_rna=tok_is_rna,
                token_asym_id=tok_asym,
                token_entity_seq_sha=tok_sha,
                token_orig_res_pos=tok_pos,
                enabled=True,
                slot_tag=f"readback|{al_pid}",
            )
            assert cond["rna_2d_available"] and cond["rfm_used"]
            assert cond["rfm_pair"].shape == (sum(clens), sum(clens), 24)
            assert torch.isfinite(cond["rfm_pair"]).all()
            if b["window_mode"] == "window_1024_512_right":
                # Verify unobserved cross-corner pairs are explicitly masked False!
                assert float(cond["rfm_valid"].mean().item()) < 0.99
            n_ok += 1
        assert prov.forbidden_rfm_reads == 0 and prov.verification_failures == 0
        out_obj["provider_readback_verified"] = {"n_bindings_read_ok": n_ok, "read_counts": dict(prov.read_counts)}
        bindings_path.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[STAGE2-RFM READBACK PASS] {n_ok}/{len(bindings)} bindings verified via RFMv4PriorProvider "
            f"| vram={peak_gib:.2f}GiB mean={out_obj['mean_s_per_target']:.2f}s/target "
            f"est_3711_2x4090={out_obj['est_3711_chains_2x4090_min']:.1f}min",
            flush=True,
        )


if __name__ == "__main__":
    main()
