"""Exact RNA 3D Coordinate Geometry Metrics (`C1'` lDDT, RNA TM-score, `Rg` ratio, Clash, Covalent O3'-P)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


def _kabsch_align(p: np.ndarray, q: np.ndarray, weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted Kabsch alignment mapping `p -> q`; returns `(p_aligned, rmsd)`."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if len(p) < 3:
        return p.copy(), 0.0
    if weights is None:
        w = np.ones(len(p), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.ones(len(p), dtype=np.float64)
        w_sum = float(len(p))
    wn = w / w_sum
    mu_p = np.sum(p * wn[:, None], axis=0, keepdims=True)
    mu_q = np.sum(q * wn[:, None], axis=0, keepdims=True)
    pc = p - mu_p
    qc = q - mu_q
    H = (pc * wn[:, None]).T @ qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    p_al = pc @ R.T + mu_q
    diff = p_al - q
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return p_al, rmsd


def compute_rna_tm_score(pred_c1: np.ndarray, true_c1: np.ndarray) -> Optional[float]:
    """Exact RNA TM-score (Zhang & Skolnick / US-align RNA d0 formula) via multi-window iterative Kabsch."""
    p = np.asarray(pred_c1, dtype=np.float64)
    t = np.asarray(true_c1, dtype=np.float64)
    L = len(t)
    if L < 3 or len(p) != L:
        return None
    # RNA-TM standard d0(L) (Gong et al. / US-align RNA): max(0.5, 0.6 * sqrt(L - 0.5) - 2.5) for L>=30, smooth below
    if L >= 30:
        d0 = max(0.5, 0.6 * np.sqrt(float(L) - 0.5) - 2.5)
    elif L >= 24:
        d0 = 0.7
    elif L >= 20:
        d0 = 0.6
    elif L >= 16:
        d0 = 0.5
    elif L >= 12:
        d0 = 0.4
    else:
        d0 = 0.3
    d0_sq = d0 * d0

    def _tm_of(p_al: np.ndarray) -> float:
        d2 = np.sum((p_al - t) ** 2, axis=1)
        return float(np.mean(1.0 / (1.0 + d2 / d0_sq)))

    # Initial global Kabsch + iterative TM-weighted re-alignment + local seed fragments
    best_tm = 0.0
    seeds = [(0, L)]
    for frac in (0.5, 0.25):
        wlen = max(4, int(round(L * frac)))
        if wlen < L:
            step = max(1, (L - wlen) // 4)
            for st in range(0, L - wlen + 1, step):
                seeds.append((st, st + wlen))

    for st, en in seeds[:16]:
        # Align seed fragment first
        sub_p, sub_t = p[st:en], t[st:en]
        mu_p = sub_p.mean(axis=0, keepdims=True)
        mu_t = sub_t.mean(axis=0, keepdims=True)
        H = (sub_p - mu_p).T @ (sub_t - mu_t)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        p_al = (p - mu_p) @ R.T + mu_t
        best_tm = max(best_tm, _tm_of(p_al))
        # 4 iterations of TM-score weighted refinement
        for _ in range(4):
            d2 = np.sum((p_al - t) ** 2, axis=1)
            w = 1.0 / (1.0 + d2 / d0_sq)
            p_al, _ = _kabsch_align(p, t, weights=w)
            tm = _tm_of(p_al)
            if tm > best_tm:
                best_tm = tm
    return float(best_tm)


def compute_c1_lddt(pred_c1: np.ndarray, true_c1: np.ndarray, cutoff: float = 30.0) -> Optional[float]:
    """Exact RNA C1' lDDT (30 A inclusion radius for nucleotides, thresholds 0.5/1/2/4 A)."""
    p = np.asarray(pred_c1, dtype=np.float64)
    t = np.asarray(true_c1, dtype=np.float64)
    n = len(t)
    if n < 2 or len(p) != n:
        return None
    if n <= 1024:
        dt = np.linalg.norm(t[:, None, :] - t[None, :, :], axis=-1)
        dp = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        mask = (dt < cutoff) & (~np.eye(n, dtype=bool))
        cnt = mask.sum(axis=1)
        ok = cnt > 0
        if not ok.any():
            return None
        err = np.abs(dp - dt)
        s = 0.25 * ((err < 0.5).astype(np.float64) + (err < 1.0) + (err < 2.0) + (err < 4.0))
        return float(np.mean((s * mask).sum(axis=1)[ok] / cnt[ok]))
    tree = cKDTree(t)
    nbrs = tree.query_ball_point(t, r=cutoff)
    scores = []
    for i, nb in enumerate(nbrs):
        if len(nb) <= 1:
            continue
        idx = np.asarray([j for j in nb if j != i], dtype=np.int64)
        dt = np.linalg.norm(t[idx] - t[i], axis=1)
        dp = np.linalg.norm(p[idx] - p[i], axis=1)
        err = np.abs(dp - dt)
        sv = 0.25 * ((err < 0.5).astype(np.float64) + (err < 1.0) + (err < 2.0) + (err < 4.0))
        scores.append(float(sv.mean()))
    return float(np.mean(scores)) if scores else None


def compute_rg_ratio(pred_pts: np.ndarray, true_pts: np.ndarray) -> Optional[float]:
    p = np.asarray(pred_pts, dtype=np.float64)
    t = np.asarray(true_pts, dtype=np.float64)
    if len(p) < 2 or len(t) != len(p):
        return None
    pc = p - p.mean(axis=0, keepdims=True)
    tc = t - t.mean(axis=0, keepdims=True)
    rg_p = float(np.sqrt(np.mean(np.sum(pc * pc, axis=1))))
    rg_t = float(np.sqrt(np.mean(np.sum(tc * tc, axis=1))))
    if rg_t <= 1e-8:
        return None
    return float(rg_p / rg_t)


def compute_clash_and_o3p(
    pred: np.ndarray,
    valid: np.ndarray,
    a2t: np.ndarray,
    chain: np.ndarray,
    o3p_pairs: np.ndarray,
) -> Dict[str, Optional[float]]:
    vidx = np.flatnonzero(valid)
    clash_rate = 0.0
    if len(vidx) >= 2:
        pts = pred[vidx].astype(np.float64)
        toks = a2t[vidx]
        chs = chain[vidx]
        pairs = cKDTree(pts).query_pairs(r=2.0, output_type="ndarray")
        if len(pairs) > 0:
            i, j = pairs[:, 0], pairs[:, 1]
            non_nb = (chs[i] != chs[j]) | (np.abs(toks[i] - toks[j]) > 1)
            clash_rate = float(non_nb.sum()) / float(len(vidx))
    o3p_bad: Optional[float] = None
    if len(o3p_pairs) > 0:
        d = np.linalg.norm(pred[o3p_pairs[:, 0]] - pred[o3p_pairs[:, 1]], axis=1)
        o3p_bad = float(((d < 1.45) | (d > 1.78)).mean())
    return {"clash_lt2_per_atom": clash_rate, "o3p_covalent_bad_frac": o3p_bad}
