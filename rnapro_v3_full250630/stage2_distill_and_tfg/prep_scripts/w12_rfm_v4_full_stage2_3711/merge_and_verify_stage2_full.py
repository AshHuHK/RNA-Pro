#!/usr/bin/env python3
"""W12 Merger & Full Production Verifier (`merge_and_verify_stage2_full.py`):
Merges `bindings_stage2_full_s0of2.json` + `bindings_stage2_full_s1of2.json` into:
  `$HUB/node4090/w12_rfm_v4_full_stage2_3711/rfm_v4_full_stage2_bindings.json`
Then independently verifies:
  1. Zero key overlap between shards, exact coverage of all 3,736 targets (3,000 Rfam 15.0 + 736 Tier-1 / 711 unique Tier-1 chains) + all 8 W6 smoke aliases = 3,744 bindings!
  2. `ZeroMSAGuardV4 == 0/0/0/0`, `ckpt_step == 24000`, `dryrun_only_not_production == False`, `temp_T == 1.0`,
     `model_sha256 == 8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7`.
  3. Re-runs `verify_npz_v4` + `guard351.check_npz` + byte SHA-256 + right-aligned window unknown-mask check
     on ALL 3,744 / 3,744 `.npz` files!
  4. Runs an explicit `RFMv4PriorProvider(mode="eval_full")` readback audit over 10+ spotlight targets
     (all 5 `1,025..1,500` right-aligned windows + `T1_XSI_KTA_PMC4755865` 2-chain dimer + W6 smoke aliases +
     representative Rfam & Tier-1 monomers), saving `provider_readback_10target_audit.json`!
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W7_DIR = HUB / "node4090/w7_stage2_ddp_and_rfm_export"
W12_DIR = HUB / "node4090/w12_rfm_v4_full_stage2_3711"

for _p in (str(PHASE0), str(W7_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import export_rfm_v4_oof_priors as base_exp  # noqa: E402
import guard351  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402

EXPECTED_FULL_CKPT_SHA = "8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    s0_p = W12_DIR / "bindings_stage2_full_s0of2.json"
    s1_p = W12_DIR / "bindings_stage2_full_s1of2.json"
    assert s0_p.is_file() and s1_p.is_file(), "Missing shard bindings JSON!"

    s0 = json.loads(s0_p.read_text(encoding="utf-8"))
    s1 = json.loads(s1_p.read_text(encoding="utf-8"))

    for label, s in (("s0of2", s0), ("s1of2", s1)):
        assert s["teacher"] == "full" and s["mode"] == "full"
        assert int(s["ckpt_step"]) == 24000
        assert s["dryrun_only_not_production"] is False
        assert float(s["temp_T"]) == 1.0
        assert s["model_sha256"] == EXPECTED_FULL_CKPT_SHA
        nt = s["nomsa_telemetry"]
        assert (
            nt["msa_files_opened"] == 0
            and nt["msa_arrays_loaded"] == 0
            and nt["msa_nonzero_mask_count"] == 0
            and nt["msa_nonzero_value_count"] == 0
        ), f"ZeroMSAGuardV4 failure in {label}: {nt}"

    b0, b1 = s0["bindings"], s1["bindings"]
    overlap = set(b0.keys()) & set(b1.keys())
    assert not overlap, f"Shard key overlap: {sorted(overlap)[:10]}"
    merged_bindings = {}
    for k in sorted(set(b0.keys()) | set(b1.keys())):
        merged_bindings[k] = b0[k] if k in b0 else b1[k]

    n_unique_targets = int(s0["n_unique_targets"]) + int(s1["n_unique_targets"])
    n_full = int(s0["n_full"]) + int(s1["n_full"])
    n_window = int(s0["n_window"]) + int(s1["n_window"])
    assert n_unique_targets == 3736, f"Expected 3,736 targets (3,000 Rfam15 + 736 Tier-1), got {n_unique_targets}"
    assert n_window == 5 and n_full == 3731, f"Expected full=3731 window=5, got full={n_full} window={n_window}"
    assert len(merged_bindings) == 3744, f"Expected 3,744 bindings (incl. 8 W6 aliases), got {len(merged_bindings)}"

    # Full independent re-verification of EVERY SINGLE ONE of the 3,744 .npz files!
    n_verified = 0
    window_ids: List[str] = []
    multichain_ids: List[str] = []
    unique_seq_shas: set = set()
    rfam_count = 0
    tier1_count = 0

    for pid, rec in merged_bindings.items():
        assert rec["teacher"] == "full" and rec["mode"] == "full"
        assert float(rec["temp_T"]) == 1.0
        assert rec["model_sha256"] == EXPECTED_FULL_CKPT_SHA
        npz_p = Path(rec["npz_path"])
        assert npz_p.is_file(), f"Missing .npz: {npz_p}"
        clens = rec["target_chain_lengths"]
        fsha = base_exp.verify_npz_v4(npz_p, clens, "full", EXPECTED_FULL_CKPT_SHA)
        assert fsha == rec["file_sha256"], f"SHA mismatch on {pid}: {fsha} != {rec['file_sha256']}"
        with np.load(npz_p, allow_pickle=False) as z:
            guard351.check_npz(z, rec)
            if rec["window_mode"] == "window_1024_512_right":
                window_ids.append(pid)
                # Confirm unobserved cross-corner pairs are strictly masked False and zeroed on all pair channels (0..19)!
                valid = z["rfm_valid"]
                pair = z["rfm_pair"]
                unobs = ~valid
                np.fill_diagonal(unobs, False)
                assert unobs.any() and float(valid.mean()) < 0.99, f"Expected partial unknown mask on window target {pid}"
                assert float(np.abs(pair[:, :, :20][unobs]).max()) == 0.0, f"Non-zero pair channel on masked unknown cell in {pid}!"
        if len(clens) > 1:
            multichain_ids.append(pid)
        for sh in rec["target_chain_shas"]:
            unique_seq_shas.add(sh)
        if pid.startswith("rfam15_"):
            rfam_count += 1
        else:
            tier1_count += 1
        n_verified += 1

    assert n_verified == len(merged_bindings) == 3744
    assert len(window_ids) == 5, f"Expected 5 window targets, got {window_ids}"
    assert len(multichain_ids) >= 1, "Expected XSI KtA multichain target!"

    merged_out = {
        "exporter": "export_rfm_v4_stage2_priors_v1",
        "teacher": "full",
        "mode": "full",
        "ckpt_path": str(s0["ckpt_path"]),
        "ckpt_step": 24000,
        "dryrun_only_not_production": False,
        "model_sha256": EXPECTED_FULL_CKPT_SHA,
        "temp_T": 1.0,
        "n_unique_targets": n_unique_targets,
        "n_unique_chain_seq_shas": len(unique_seq_shas),
        "n_bindings_total": len(merged_bindings),
        "n_rfam15_bindings": rfam_count,
        "n_tier1_and_alias_bindings": tier1_count,
        "n_full": n_full,
        "n_window": n_window,
        "window_ids": sorted(window_ids),
        "multichain_ids": sorted(multichain_ids),
        "guard351_and_verify_npz_v4_verified": n_verified,
        "nomsa_telemetry": {
            "msa_files_opened": 0,
            "msa_arrays_loaded": 0,
            "msa_nonzero_mask_count": 0,
            "msa_nonzero_value_count": 0,
            "clean_files_opened_sum": int(s0["nomsa_telemetry"]["clean_files_opened"]) + int(s1["nomsa_telemetry"]["clean_files_opened"]),
        },
        "shards": {
            "s0of2": {
                "path": str(s0_p.resolve()),
                "sha256": sha_file(s0_p),
                "n_unique_targets": int(s0["n_unique_targets"]),
                "n_bindings_total": int(s0["n_bindings_total"]),
                "infer_elapsed_s": float(s0["infer_elapsed_s"]),
                "peak_vram_gib": float(s0["peak_vram_gib"]),
            },
            "s1of2": {
                "path": str(s1_p.resolve()),
                "sha256": sha_file(s1_p),
                "n_unique_targets": int(s1["n_unique_targets"]),
                "n_bindings_total": int(s1["n_bindings_total"]),
                "infer_elapsed_s": float(s1["infer_elapsed_s"]),
                "peak_vram_gib": float(s1["peak_vram_gib"]),
            },
        },
        "bindings": merged_bindings,
    }
    merged_p = W12_DIR / "rfm_v4_full_stage2_bindings.json"
    tmp_p = W12_DIR / "rfm_v4_full_stage2_bindings.json.tmp"
    tmp_p.write_text(json.dumps(merged_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_p, merged_p)
    merged_sha = sha_file(merged_p)

    # Explicit 10+ spotlight RFMv4PriorProvider(mode="eval_full") readback audit on the MERGED production JSON!
    prov = RFMv4PriorProvider(mode="eval_full", bindings_json=merged_p)
    spotlight_ids: List[str] = []
    # 1) All 5 right-aligned window targets (1,025..1,500)
    spotlight_ids.extend(sorted(window_ids))
    # 2) All multichain XSI KtA targets (primary + any W6 alias)
    spotlight_ids.extend(sorted(multichain_ids))
    # 3) W6 Rfam & TFG smoke aliases + short/medium monomers to reach >= 12 targets
    for cand in ["rfam15_rf03160", "rfam15_rf00012", "rfam15_rf00005", "rfam15_rf00167"]:
        if cand in merged_bindings and cand not in spotlight_ids:
            spotlight_ids.append(cand)
    for k in sorted(merged_bindings.keys()):
        if len(spotlight_ids) >= 12:
            break
        if k.startswith("tfg_") and k not in spotlight_ids:
            spotlight_ids.append(k)

    spotlight_records = []
    for pid in spotlight_ids:
        b = merged_bindings[pid]
        clens = b["target_chain_lengths"]
        aids = b["target_asym_id_ints"]
        shas = b["target_chain_shas"]
        tot_l = sum(clens)
        tok_is_rna = np.ones(tot_l, dtype=bool)
        tok_asym = np.concatenate([np.full(cl, aid, dtype=np.int64) for cl, aid in zip(clens, aids)])
        tok_sha = [sh for cl, sh in zip(clens, shas) for _ in range(cl)]
        tok_pos = np.concatenate([np.arange(cl, dtype=np.int64) for cl in clens])
        cond = prov.build_cond(
            pdb_id=pid,
            orig_n_rna_chains=len(clens),
            n_tokens=tot_l,
            token_is_rna=tok_is_rna,
            token_asym_id=tok_asym,
            token_entity_seq_sha=tok_sha,
            token_orig_res_pos=tok_pos,
            enabled=True,
            slot_tag=f"w12_spotlight|{pid}",
        )
        assert cond["rna_2d_available"] is True and cond["rfm_used"] is True
        assert tuple(cond["rfm_pair"].shape) == (tot_l, tot_l, 24)
        assert torch.isfinite(cond["rfm_pair"]).all()
        vfrac = float(cond["rfm_valid"].float().mean().item())
        if b["window_mode"] == "window_1024_512_right":
            assert vfrac < 0.99
        else:
            exp_full_vfrac = float(tot_l * (tot_l - 1)) / float(tot_l * tot_l)
            assert abs(vfrac - exp_full_vfrac) < 1e-5, f"Unexpected full vfrac on {pid}: {vfrac} vs {exp_full_vfrac}"
        spotlight_records.append({
            "pdb_id": pid,
            "chain_lengths": clens,
            "window_mode": b["window_mode"],
            "window_starts": b["window_starts"],
            "rfm_pair_shape": list(cond["rfm_pair"].shape),
            "valid_pair_frac": round(vfrac, 5),
            "prior_source": str(cond["prior_source"]),
            "file_sha256": b["file_sha256"],
        })

    assert prov.forbidden_rfm_reads == 0 and prov.verification_failures == 0

    audit_rep = {
        "status": "PASS",
        "merged_bindings_json": str(merged_p),
        "merged_bindings_sha256": merged_sha,
        "ckpt_step": 24000,
        "model_sha256": EXPECTED_FULL_CKPT_SHA,
        "temp_T": 1.0,
        "n_unique_targets": n_unique_targets,
        "n_unique_chain_seq_shas": len(unique_seq_shas),
        "n_bindings_total": len(merged_bindings),
        "n_full": n_full,
        "n_window": n_window,
        "window_ids": sorted(window_ids),
        "multichain_ids": sorted(multichain_ids),
        "guard351_and_verify_npz_v4_verified": n_verified,
        "nomsa_telemetry": merged_out["nomsa_telemetry"],
        "shards": merged_out["shards"],
        "spotlight_provider_readback": {
            "n_checked": len(spotlight_records),
            "forbidden_rfm_reads": int(prov.forbidden_rfm_reads),
            "verification_failures": int(prov.verification_failures),
            "records": spotlight_records,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    audit_p = W12_DIR / "provider_readback_10target_audit.json"
    audit_p.write_text(json.dumps(audit_rep, indent=2) + "\n", encoding="utf-8")
    print(
        f"[W12 MERGE+GUARD351+READBACK ALL PASS] targets={n_unique_targets} bindings={len(merged_bindings)} "
        f"(full={n_full}, window={n_window} {sorted(window_ids)}, multichain={sorted(multichain_ids)}) | "
        f"guard351={n_verified}/{n_verified} | nomsa=0/0/0/0 | spotlight={len(spotlight_records)} PASS | "
        f"merged_sha256={merged_sha} ({audit_rep['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
