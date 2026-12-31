#!/usr/bin/env python3
"""W14b CPU-Only Reviewed Adapter for Node C `verify_stage2_fixes_adversarial.py` (Suites 1-4).

Zero model / CUDA imports; ZERO `assert` statements; delegates directly to W14b `stage2_s2fix369_core.py`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

W14B_DIR = Path(__file__).resolve().parent
if str(W14B_DIR) not in sys.path:
    sys.path.insert(0, str(W14B_DIR))

import stage2_s2fix369_core as core  # noqa: E402

gate_defaults = core.gate_defaults
teacher_accept = core.teacher_accept
tfg_accept = core.tfg_accept
lddt = core.lddt
consensus = core.consensus
native_abs_geom_audit = core.native_abs_geom_audit
depth_features = core.depth_features
require_teacher_signature = core.require_teacher_signature


@lru_cache(maxsize=512)
def _tm_local(a_bytes: bytes, b_bytes: bytes) -> float:
    import suite2
    pa = np.frombuffer(a_bytes, dtype=np.float64).reshape(-1, 3)
    pb = np.frombuffer(b_bytes, dtype=np.float64).reshape(-1, 3)
    return float(suite2._pure().compute_rna_tm_score(pa, pb))


def suite2_consistency(xyz: np.ndarray, c1_idx: np.ndarray, top1_idx: int) -> dict:
    arr = np.asarray(xyz, dtype=np.float64)
    idx = np.asarray(c1_idx, dtype=np.int64)
    if arr.ndim != 3 or arr.shape[0] != 4 or arr.shape[2] != 3 or not bool(np.isfinite(arr).all()):
        raise ValueError("bad ensemble")
    n = int(idx.size)
    if (
        n < 3
        or len(set(idx.tolist())) != n
        or int(idx.min()) < 0
        or int(idx.max()) >= arr.shape[1]
        or type(top1_idx) is not int
        or top1_idx not in range(4)
    ):
        raise ValueError("bad anchors or top1_idx")
    clouds = arr[:, idx, :]
    if any(float(np.ptp(c, axis=0).max()) == 0.0 for c in clouds):
        raise ValueError("collapsed point cloud")
    res = core.consensus(
        [clouds[i] for i in range(4)],
        [1.0 if i == top1_idx else 0.0 for i in range(4)],
        [0, 1, 2, 3],
        lambda a, b: _tm_local(np.asarray(a, dtype=np.float64).tobytes(), np.asarray(b, dtype=np.float64).tobytes()),
    )
    pw = res["sym_pairwise_c1_lddt_mean_raw"]
    sup = res["top1_support_sym_lddt_mean_raw"]
    tm_m = res["sym_pairwise_rna_tm_mean_raw"]
    return {
        "n_pairs": res["n_pairs"],
        "pairwise_c1_lddt_mean": pw,
        "top1_c1_lddt_mean": sup,
        "pairwise_rna_tm_mean": tm_m,
        "pairwise_pass": core.gate(70.0, pw, sup, True),
    }
