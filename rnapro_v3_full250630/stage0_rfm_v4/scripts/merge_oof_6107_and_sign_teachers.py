#!/usr/bin/env python3
"""Merge all 4 RFMcoFold-v4 OOF folds into the official 6,107-PDB Stage-1 OOF binding table,
cryptographically verify all 5 teachers (Full + Fold 0..3) and all 6,107 NPZ priors via guard351,
and emit the signed 5-teacher master ledger with strict OOF vs Full role separation."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
P0 = HUB / "phase0_full250630"
FREEZE02 = ROOT / "group_sync_20261218/work_codex2/phase0_362/freeze02_3500"

sys.path.insert(0, str(P0))
sys.path.insert(0, str(ROOT / "work_rfmcofold_250630_20261225/src"))
import guard351  # noqa: E402


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_dir_sha256sums(d: Path) -> str:
    sums_p = d / "SHA256SUMS"
    assert sums_p.is_file(), f"Missing SHA256SUMS in {d}"
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        exp_h, rel = ln.split(None, 1)
        rel = rel.lstrip("*").strip()
        act_h = sha256_file(d / rel)
        assert act_h == exp_h, f"SHA mismatch in {d}/{rel}: {act_h} != {exp_h}"
    return sha256_file(sums_p)


def write_dir_sha256sums(d: Path, filenames: List[str]) -> str:
    lines = []
    for rel in sorted(filenames):
        h = sha256_file(d / rel)
        lines.append(f"{h}  {rel}\n")
    sums_p = d / "SHA256SUMS"
    sums_p.write_text("".join(lines), encoding="utf-8")
    return sha256_file(sums_p)


def verify_one_npz(item: Tuple[str, Dict[str, Any]]) -> Tuple[str, str, int]:
    pdb, b = item
    p = Path(b["npz_path"])
    assert p.is_file(), f"Missing NPZ for {pdb}: {p}"
    act_sha = sha256_file(p)
    assert act_sha == b["file_sha256"], f"NPZ SHA mismatch for {pdb}: {act_sha} != {b['file_sha256']}"
    with np.load(p, allow_pickle=False) as z:
        guard351.check_npz(z, b)
        n_res = int(z["rfm_seq"].shape[0])
    return pdb, str(b["window_mode"]), n_res


def main() -> None:
    t0 = time.perf_counter()
    folds_p = FREEZE02 / "folds.jsonl"
    cat_p = FREEZE02 / "catalog.jsonl"
    fidx_p = P0 / "rfm_v4_features_delta/feature_index_v4_nomsa.json"
    full_manifest_p = P0 / "rfm_v4_manifests_8515/v4_full_train.jsonl"

    # 1. Verify all 5 teachers (SHA256SUMS + guard351.check_source + 0/0/0/0 MSA)
    teacher_specs = [
        ("full", P0 / "rfm_v4_runs/full", "step24000.pt", "FULL_EVAL_ONLY_NEVER_TRAIN_OOF"),
        ("fold0", P0 / "rfm_v4_runs/fold0", "step14000.pt", "TRAIN_OOF_FOLD_0"),
        ("fold1", HUB / "nodeC_stage0/rfm_v4_runs/fold1", "step14000.pt", "TRAIN_OOF_FOLD_1"),
        ("fold2", HUB / "nodeC_stage0/rfm_v4_runs/fold2", "step14000.pt", "TRAIN_OOF_FOLD_2"),
        ("fold3", P0 / "rfm_v4_runs/fold3", "step14000.pt", "TRAIN_OOF_FOLD_3"),
    ]
    diag_paths = {
        "fold0": HUB / "node4090/w9_rfm_v4_fold0_oof_export/diag_eval_fold0_all195_pdb_supplement.json",
        "fold1": HUB / "nodeC_stage0/rfm_v4_oof_export/fold1/diag_eval_fold1.json",
        "fold2": HUB / "nodeC_stage0/rfm_v4_oof_export/fold2/diag_eval_fold2.json",
        "fold3": P0 / "rfm_v4_oof_export/fold3/diag_eval_fold3_all.json",
    }

    teachers_ledger: Dict[str, Any] = {}
    ckpt_sha_by_teacher: Dict[str, str] = {}
    for name, tdir, ckname, role in teacher_specs:
        sums_sha = verify_dir_sha256sums(tdir)
        ck_p = tdir / ckname
        fit_p = tdir / "thermo_fit.json"
        contract_p = tdir / "contract.json"
        summary_p = tdir / "summary.json"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        fit = json.loads(fit_p.read_text(encoding="utf-8"))
        summ = json.loads(summary_p.read_text(encoding="utf-8"))
        pin_dig = guard351.check_source(
            name,
            ck,
            fit,
            fidx_p,
            folds_p,
            catalog=cat_p,
            full_manifest=full_manifest_p if name == "full" else None,
        )
        msa = summ["nomsa_telemetry"]
        assert (
            msa["msa_files_opened"] == 0
            and msa["msa_arrays_loaded"] == 0
            and msa["msa_nonzero_mask_count"] == 0
            and msa["msa_nonzero_value_count"] == 0
        ), f"Non-zero MSA telemetry on {name}: {msa}"
        ck_sha = sha256_file(ck_p)
        ckpt_sha_by_teacher[name] = ck_sha
        entry: Dict[str, Any] = {
            "role": role,
            "dir": str(tdir),
            "dir_sha256sums_sha256": sums_sha,
            "ckpt_path": str(ck_p),
            "ckpt_sha256": ck_sha,
            "thermo_fit_path": str(fit_p),
            "thermo_fit_sha256": sha256_file(fit_p),
            "contract_path": str(contract_p),
            "contract_sha256": sha256_file(contract_p),
            "summary_path": str(summary_p),
            "summary_sha256": sha256_file(summary_p),
            "guard351_manifest_digest": pin_dig,
            "steps": int(summ["steps"]),
            "n_rows": int(summ["n_rows"]),
            "total_hours": float(summ["total_hours"]),
            "peak_reserved_gib": float(summ["peak_reserved_gib"]),
            "nomsa_telemetry": msa,
        }
        if name in diag_paths and diag_paths[name].is_file():
            dp = diag_paths[name]
            dd = json.loads(dp.read_text(encoding="utf-8"))
            entry["diag_eval_path"] = str(dp)
            entry["diag_eval_sha256"] = sha256_file(dp)
            entry["diag_eval_metrics"] = {
                "n_eval_blocks": dd.get("n_eval_blocks"),
                "diag_observed_edge_micro_f1": dd.get("diag_observed_edge_micro_f1"),
                "f1_mean": dd.get("f1_mean"),
                "nll_T1": dd.get("nll_T1"),
                "temp_T_hat": dd.get("temp_T_hat"),
                "nll_Topt": dd.get("nll_Topt"),
            }
        teachers_ledger[name] = entry
        print(f"[TEACHER PASS] {name:5s} role={role} ckpt_sha={ck_sha[:12]}... guard351={pin_dig[:12]}...")

    # 2. Merge Fold 3 shards (s0of2 + s1of2) and sign fold3 dir SHA256SUMS
    f3_dir = P0 / "rfm_v4_oof_export/fold3"
    f3_s0 = json.loads((f3_dir / "bindings_oof_fold3_s0of2.json").read_text(encoding="utf-8"))
    f3_s1 = json.loads((f3_dir / "bindings_oof_fold3_s1of2.json").read_text(encoding="utf-8"))
    for label, sh in [("s0of2", f3_s0), ("s1of2", f3_s1)]:
        m = sh["nomsa_telemetry"]
        assert (
            m["msa_files_opened"] == 0
            and m["msa_arrays_loaded"] == 0
            and m["msa_nonzero_mask_count"] == 0
            and m["msa_nonzero_value_count"] == 0
        ), f"Fold 3 {label} non-zero MSA!"
        assert sh["model_sha256"] == ckpt_sha_by_teacher["fold3"]
        assert float(sh["temp_T"]) == 1.0
        assert sh["missing_lt4_chains"] == 0
    f3_bindings: Dict[str, Dict[str, Any]] = {}
    for sh in (f3_s0, f3_s1):
        for k, v in sh["bindings"].items():
            assert k not in f3_bindings, f"Duplicate Fold 3 PDB: {k}"
            f3_bindings[k] = v
    f3_merged_p = f3_dir / "bindings_oof_fold3_1907.json"
    f3_merged_obj = {
        "teacher": "fold3",
        "mode": "oof",
        "model_sha256": ckpt_sha_by_teacher["fold3"],
        "temp_T": 1.0,
        "n_exported": len(f3_bindings),
        "n_full": sum(1 for v in f3_bindings.values() if v["window_mode"] == "full"),
        "n_window": sum(1 for v in f3_bindings.values() if v["window_mode"] == "window_1024_512_right"),
        "shards": ["bindings_oof_fold3_s0of2.json", "bindings_oof_fold3_s1of2.json"],
        "bindings": dict(sorted(f3_bindings.items())),
    }
    f3_merged_p.write_text(json.dumps(f3_merged_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    f3_rel_files = [str(p.relative_to(f3_dir)) for p in f3_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"]
    f3_sums_sha = write_dir_sha256sums(f3_dir, f3_rel_files)
    print(f"[FOLD3 MERGED] n={len(f3_bindings)} (full={f3_merged_obj['n_full']}, win={f3_merged_obj['n_window']}) SHA256SUMS={f3_sums_sha[:12]}...")

    # 3. Merge all 4 OOF folds -> official 6,107 bindings JSON
    oof_sources = [
        ("fold0", HUB / "node4090/w9_rfm_v4_fold0_oof_export/oof_fold0/bindings_oof_fold0_383.json"),
        ("fold1", HUB / "nodeC_stage0/rfm_v4_oof_export/fold1/bindings_oof_fold1_s0of1.json"),
        ("fold2", HUB / "nodeC_stage0/rfm_v4_oof_export/fold2/bindings_oof_fold2_s0of1.json"),
        ("fold3", f3_merged_p),
    ]
    all_bindings: Dict[str, Dict[str, Any]] = {}
    fold_counts: Dict[str, Dict[str, int]] = {}
    source_shas: Dict[str, str] = {}
    for fname, sp in oof_sources:
        source_shas[fname] = sha256_file(sp)
        obj = json.loads(sp.read_text(encoding="utf-8"))
        bmap = obj["bindings"] if "bindings" in obj else obj
        n_f = 0
        n_w = 0
        for pdb, b in bmap.items():
            assert pdb not in all_bindings, f"Cross-fold duplicate PDB: {pdb}"
            assert b["teacher"] == fname, f"Wrong teacher on {pdb}: {b['teacher']} != {fname}"
            assert b["mode"] == "oof", f"Wrong mode on {pdb}: {b['mode']}"
            assert b["model_sha256"] == ckpt_sha_by_teacher[fname], f"Wrong ckpt SHA on {pdb}"
            assert float(b["temp_T"]) == 1.0, f"Wrong temp_T on {pdb}: {b['temp_T']}"
            all_bindings[pdb] = b
            if b["window_mode"] == "full":
                n_f += 1
            elif b["window_mode"] == "window_1024_512_right":
                n_w += 1
            else:
                raise ValueError(f"Unknown window_mode on {pdb}: {b['window_mode']}")
        fold_counts[fname] = {"total": len(bmap), "full": n_f, "window": n_w}

    # 4. Exact route check via guard351.exact_bindings against freeze02_3500/folds.jsonl
    expected_route: Dict[str, str] = {}
    n_off = 0
    for ln in folds_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        p = r["pdb_id"].lower()
        view = str(r.get("view", "full"))
        if view == "OFF":
            expected_route[p] = "OFF"
            n_off += 1
        else:
            expected_route[p] = f"fold{int(r['fold'])}"
    n_exact = guard351.exact_bindings(all_bindings, expected_route)
    assert n_exact == 6107 and n_off == 2409 and (n_exact + n_off == 8516), (n_exact, n_off)
    print(f"[GUARD351 EXACT_BINDINGS PASS] n_eligible={n_exact}, n_off={n_off}, total=8516")

    # 5. Full 6,107 NPZ verification (byte SHA + guard351.check_npz)
    n_full_tot = 0
    n_win_tot = 0
    n_res_tot = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for pdb, wmode, n_res in ex.map(verify_one_npz, sorted(all_bindings.items())):
            if wmode == "full":
                n_full_tot += 1
            else:
                n_win_tot += 1
            n_res_tot += n_res
    assert n_full_tot == 6067 and n_win_tot == 40, (n_full_tot, n_win_tot)
    print(f"[GUARD351 CHECK_NPZ 6107/6107 PASS] full={n_full_tot}, window={n_win_tot}, residues={n_res_tot}")

    # 6. Emit official oof_v4_bindings_6107.json & rfm_v4_teachers_ledger.json
    oof_out = P0 / "rfm_v4_oof_export/oof_v4_bindings_6107.json"
    oof_payload = {
        "scope": "TRAIN_OOF_ONLY_4FOLD_6107_ZERO_MSA_V4",
        "msa_policy": "PHYSICALLY_DISABLED_ZERO_MSA_V4",
        "temp_T": 1.0,
        "folds_jsonl_sha256": sha256_file(folds_p),
        "catalog_jsonl_sha256": sha256_file(cat_p),
        "n_eligible": n_exact,
        "n_off_retained_3d_only": n_off,
        "n_full": n_full_tot,
        "n_window": n_win_tot,
        "n_residues_total": n_res_tot,
        "fold_counts": fold_counts,
        "source_binding_shas": source_shas,
        "teacher_ckpt_shas": {k: ckpt_sha_by_teacher[k] for k in ("fold0", "fold1", "fold2", "fold3")},
        "guard351_verified": True,
        "bindings": dict(sorted(all_bindings.items())),
    }
    oof_out.write_text(json.dumps(oof_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    oof_sha = sha256_file(oof_out)

    full_eval_b = HUB / "nodeC_stage0/rfm_v4_full_export/bindings_full_6107.json"
    stage2_full_b = HUB / "node4090/w12_rfm_v4_full_stage2_3711/rfm_v4_full_stage2_bindings.json"
    ledger_out = P0 / "rfm_v4_teachers_ledger.json"
    ledger = {
        "version": "RFMcoFold-v4-nomsa-L1024-5TEACHER-LEDGER-v1",
        "msa_policy": "PHYSICALLY_DISABLED_ZERO_MSA_V4",
        "teacher351_pin_sha256": sha256_file(P0 / "teacher351.json"),
        "folds_jsonl_sha256": sha256_file(folds_p),
        "catalog_jsonl_sha256": sha256_file(cat_p),
        "feature_index_sha256": sha256_file(fidx_p),
        "teachers": teachers_ledger,
        "binding_tables": {
            "stage1_train_oof_6107": {
                "role": "TRAIN_OOF_ONLY_NEVER_FULL",
                "path": str(oof_out),
                "sha256": oof_sha,
                "n_bindings": n_exact,
                "n_full": n_full_tot,
                "n_window": n_win_tot,
                "fold_counts": fold_counts,
            },
            "eval_full_6107": {
                "role": "FULL_EVAL_ONLY_NEVER_TRAIN_OOF",
                "path": str(full_eval_b),
                "sha256": sha256_file(full_eval_b),
                "dir_sha256sums_sha256": sha256_file(full_eval_b.parent / "SHA256SUMS"),
            },
            "stage2_full_3744": {
                "role": "STAGE2_DISTILL_FULL_ONLY_NEVER_STAGE1_OOF",
                "path": str(stage2_full_b),
                "sha256": sha256_file(stage2_full_b),
                "dir_sha256sums_sha256": sha256_file(stage2_full_b.parent / "SHA256SUMS"),
            },
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    ledger_out.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger_sha = sha256_file(ledger_out)
    print(f"[OFFICIAL OOF 6107] {oof_out} SHA256={oof_sha}")
    print(f"[OFFICIAL 5-TEACHER LEDGER] {ledger_out} SHA256={ledger_sha}")
    print(f"[ALL DONE in {time.perf_counter()-t0:.2f}s]")


if __name__ == "__main__":
    main()
