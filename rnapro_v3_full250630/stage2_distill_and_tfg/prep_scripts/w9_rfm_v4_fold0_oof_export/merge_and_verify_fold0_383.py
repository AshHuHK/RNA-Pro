#!/usr/bin/env python3
"""Merge Fold-0 OOF shards (s0of2 + s1of2) -> `bindings_oof_fold0_383.json` and run full `guard351.check_npz` on all 383 .npz!"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W9 = HUB / "node4090/w9_rfm_v4_fold0_oof_export"
OOF_DIR = W9 / "oof_fold0"
P348_FOLDS = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_348/freeze01/folds.jsonl")

if str(PHASE0) not in sys.path:
    sys.path.insert(0, str(PHASE0))

import guard351  # noqa: E402

EXPECTED_CKPT_SHA = "58a5b13ae9461e48132c5c0a68bf5003697e0d6adb36b776bfad59ed2e2d5a6c"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_json(p: Path, obj: Any) -> str:
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_file(p)


def main() -> None:
    s0_p = OOF_DIR / "bindings_oof_fold0_s0of2.json"
    s1_p = OOF_DIR / "bindings_oof_fold0_s1of2.json"
    assert s0_p.is_file() and s1_p.is_file(), f"Missing shard bindings: {s0_p}, {s1_p}"
    s0 = json.loads(s0_p.read_text(encoding="utf-8"))
    s1 = json.loads(s1_p.read_text(encoding="utf-8"))

    # Verify strict 0/0/0/0 ZeroMSAGuardV4 telemetry and exact teacher/temp/ckpt pins on both shards
    for tag, obj in (("s0of2", s0), ("s1of2", s1)):
        assert obj["teacher"] == "fold0" and obj["mode"] == "oof"
        assert float(obj["temp_T"]) == 1.0, f"{tag} temp_T != 1.0: {obj['temp_T']}"
        assert obj["model_sha256"] == EXPECTED_CKPT_SHA, f"{tag} model_sha256 mismatch!"
        nt = obj["nomsa_telemetry"]
        assert (
            int(nt["msa_files_opened"]) == 0
            and int(nt["msa_arrays_loaded"]) == 0
            and int(nt["msa_nonzero_mask_count"]) == 0
            and int(nt["msa_nonzero_value_count"]) == 0
        ), f"{tag} MSA telemetry violation: {nt}"

    b0: Dict[str, Any] = s0["bindings"]
    b1: Dict[str, Any] = s1["bindings"]
    overlap = set(b0.keys()) & set(b1.keys())
    assert len(overlap) == 0, f"Duplicate PDBs across shards: {overlap}"

    merged_bindings: Dict[str, Any] = {}
    merged_bindings.update(b0)
    merged_bindings.update(b1)

    n_total = len(merged_bindings)
    n_full = sum(1 for v in merged_bindings.values() if v["window_mode"] == "full")
    n_win = sum(1 for v in merged_bindings.values() if v["window_mode"] == "window_1024_512_right")
    assert n_total == 383, f"Expected 383 Fold-0 targets, got {n_total}"
    assert n_full == 382 and n_win == 1, f"Expected 382 full + 1 window, got {n_full} full + {n_win} window"

    # Cross-check exact target set against official frozen folds.jsonl (fold == 0 & view != OFF)
    exp_fold0 = set()
    for ln in P348_FOLDS.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if int(r["fold"]) == 0 and str(r.get("view", "full")) != "OFF":
            exp_fold0.add(str(r["pdb_id"]).lower())
    assert set(merged_bindings.keys()) == exp_fold0, (
        f"Target set mismatch vs folds.jsonl: missing={len(exp_fold0 - set(merged_bindings))} "
        f"extra={len(set(merged_bindings) - exp_fold0)}"
    )

    # Run guard351.check_npz + byte-SHA verification on ALL 383 .npz files!
    win_pdbs = []
    for pdb, b in sorted(merged_bindings.items()):
        p = Path(b["npz_path"])
        assert p.is_file(), f"Missing .npz: {p}"
        act_sha = sha256_file(p)
        assert act_sha == b["file_sha256"], f"SHA mismatch on {pdb}: {act_sha} != {b['file_sha256']}"
        with np.load(p, allow_pickle=False) as z:
            guard351.check_npz(z, b)
        if b["window_mode"] != "full":
            win_pdbs.append(pdb)

    merged_obj = {
        "teacher": "fold0",
        "mode": "oof",
        "model_sha256": EXPECTED_CKPT_SHA,
        "temp_T": 1.0,
        "n_exported": n_total,
        "n_full": n_full,
        "n_window": n_win,
        "window_pdbs": win_pdbs,
        "guard351_check_npz_verified": n_total,
        "folds_jsonl_exact_match": True,
        "shard_files": {
            "s0of2": {"path": str(s0_p), "sha256": sha256_file(s0_p), "n": len(b0), "elapsed_s": s0["elapsed_s"]},
            "s1of2": {"path": str(s1_p), "sha256": sha256_file(s1_p), "n": len(b1), "elapsed_s": s1["elapsed_s"]},
        },
        "nomsa_telemetry": {
            "msa_files_opened": 0,
            "msa_arrays_loaded": 0,
            "msa_nonzero_mask_count": 0,
            "msa_nonzero_value_count": 0,
            "clean_files_opened_sum": int(s0["nomsa_telemetry"]["clean_files_opened"]) + int(s1["nomsa_telemetry"]["clean_files_opened"]),
        },
        "bindings": dict(sorted(merged_bindings.items())),
    }
    out_p = OOF_DIR / "bindings_oof_fold0_383.json"
    out_sha = atomic_write_json(out_p, merged_obj)
    print(
        f"[FOLD0-MERGE+GUARD351 ALL PASS] {n_total}/383 (full={n_full}, window={n_win} {win_pdbs}) "
        f"| nomsa=0/0/0/0 | guard351.check_npz=383/383 | sha256={out_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
