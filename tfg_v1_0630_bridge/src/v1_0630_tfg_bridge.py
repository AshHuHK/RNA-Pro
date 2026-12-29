#!/usr/bin/env python3
"""
Production TFG Bridge for Protenix `protenix_base_20250630_v1.0.0` + `v2_clean` (`R1V2`)
========================================================================================
Connects our hardened `v3_tfg_core.py` (PCGrad + Dead-Zone + Per-Modality Norm + Cross-Replica
Ensemble W2 + RNA-only Hpolish) and `Unified Decoder v5` directly onto H800's V1-0630 host and
any `v2_clean` Stage 1A/1B EMA checkpoint (`armC`, `armF`, future Stage 1B `T*` with `use_rna_tpl=1`).

Strictly READ-ONLY on all H800 and upstream directories.
Zero access to any blind / sealed / lockbox / 2025H2 / 2026 / parquet files.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
TFG_SHARED = ROOT / "work_v3_multimodal_tfg_20261225/shared_engine"
P3 = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")

for _p in (
    str(TFG_SHARED),
    str(V2 / "core"),
    str(V1 / "v1_core"),
    str(V1 / "v1_eval"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
    str(P3),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from protenix.data.inference.infer_dataloader import InferenceDataset  # noqa: E402

import m0_rna_msa_eval as m0  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v2_r1_modules import R1V2  # noqa: E402
from v3_tfg_core import (  # noqa: E402
    AtomTopology,
    ModalityTerm,
    MultiModalGuide,
    check_fp32_deterministic,
    ensemble_w2_bimodal_pr_loss,
    hpolish_step,
    lock_fp32_deterministic,
    make_loss_force_fn,
    sample_v3_tfg,
)


def move_to_device(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, dev) for v in obj]
    return obj


def build_24ch_cond_from_pair_prob(
    P_rna: np.ndarray,
    chain_lengths: Sequence[int],
    lw_rna: Optional[np.ndarray] = None,
    n_total_tokens: Optional[int] = None,
    rna_token_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Build exact 24-channel `cond_2d` matching `export_3d_oof_250630.build_features` & `v2_dataset.py`."""
    n = int(sum(chain_lengths))
    P = np.clip(0.5 * (np.asarray(P_rna, dtype=np.float32) + np.asarray(P_rna, dtype=np.float32).T), 0.0, 1.0)
    np.fill_diagonal(P, 0.0)
    assert P.shape == (n, n), (P.shape, n)
    valid = np.ones((n, n), dtype=bool)
    np.fill_diagonal(valid, False)

    if lw_rna is None:
        lw = np.zeros((n, n, 18), dtype=np.float32)
        lw[..., 0] = P  # channel 0 of LW is cWW
    else:
        lw = np.clip(np.asarray(lw_rna, dtype=np.float32), 0.0, 1.0)
        lw = np.where(valid[..., None], lw, 0.0)

    chain = np.repeat(np.arange(len(chain_lengths)), chain_lengths)
    inter = chain[:, None] != chain[None, :]
    idx = np.arange(n)
    nc = np.clip(lw[..., 1:].sum(-1), 0.0, 1.0)
    pair = np.zeros((n, n, 24), dtype=np.float32)
    pair[..., 0] = P
    pair[..., 1:19] = lw
    pair[..., 19] = nc
    pair[..., 20] = inter.astype(np.float32)
    pair[..., 21] = np.where(inter, 1.0, np.log1p(np.abs(idx[:, None] - idx[None, :])) / 6.0)
    pair[..., 22] = P.max(1)[:, None]
    pair[..., 23] = P.max(0)[None, :]

    if n_total_tokens is None or rna_token_indices is None:
        return {
            "rfm_pair": torch.from_numpy(pair),
            "rfm_valid": torch.from_numpy(valid.astype(np.float32)),
            "rna_2d_available": True,
        }

    L = int(n_total_tokens)
    dst = np.asarray(rna_token_indices, dtype=np.int64)
    assert len(dst) == n
    pair_full = np.zeros((L, L, 24), dtype=np.float32)
    valid_full = np.zeros((L, L), dtype=np.float32)
    pair_full[np.ix_(dst, dst)] = pair
    valid_full[np.ix_(dst, dst)] = valid.astype(np.float32)
    return {
        "rfm_pair": torch.from_numpy(pair_full),
        "rfm_valid": torch.from_numpy(valid_full),
        "rna_2d_available": True,
    }


def extract_atom_topology(ifd: Dict[str, Any], device: torch.device) -> AtomTopology:
    """Build exact `AtomTopology` (RNA & RNP compatible) directly from Protenix `input_feature_dict`."""
    a2t = ifd["atom_to_token_idx"].to(device=device, dtype=torch.long)
    asym = ifd["asym_id"].to(device=device, dtype=torch.long)
    L = int(asym.numel())
    n_atom = int(a2t.numel())
    is_rna_tok = extract_rna_token_mask(ifd, L).to(device=device, dtype=torch.bool)
    raw_is_rna = ifd["is_rna"].to(device=device, dtype=torch.bool)
    is_rna_atom = raw_is_rna if int(raw_is_rna.numel()) == n_atom else is_rna_tok[a2t]

    chars = ifd["ref_atom_name_chars"].detach().cpu().argmax(-1).tolist()
    names = ["".join(chr(c + 32) for c in row).strip() for row in chars]

    a2t_cpu = a2t.detach().cpu().tolist()
    asym_cpu = asym.detach().cpu().tolist()
    is_rna_cpu = is_rna_tok.detach().cpu().tolist()

    # Per-token lookup for RNA C1', O3', P atoms (in exact token order)
    c1_by_tok: Dict[int, int] = {}
    o3_by_tok: Dict[int, int] = {}
    p_by_tok: Dict[int, int] = {}
    for ai, (ti, nm) in enumerate(zip(a2t_cpu, names)):
        if is_rna_cpu[ti]:
            if nm == "C1'" and ti not in c1_by_tok:
                c1_by_tok[ti] = ai
            elif nm == "O3'" and ti not in o3_by_tok:
                o3_by_tok[ti] = ai
            elif nm == "P" and ti not in p_by_tok:
                p_by_tok[ti] = ai

    # RNA C1' list (for Hpolish Rg/CR check; if non-RNA tokens exist, keep RNA C1' + protein CA!)
    c1_list: List[int] = []
    rna_c1_list: List[int] = []
    for ti in range(L):
        if ti in c1_by_tok:
            c1_list.append(c1_by_tok[ti])
            rna_c1_list.append(c1_by_tok[ti])

    # Consecutive intra-chain O3' -> P phosphodiester links
    links_list: List[List[int]] = []
    for ti in range(L - 1):
        if is_rna_cpu[ti] and is_rna_cpu[ti + 1] and asym_cpu[ti] == asym_cpu[ti + 1]:
            if ti in o3_by_tok and (ti + 1) in p_by_tok:
                links_list.append([o3_by_tok[ti], p_by_tok[ti + 1]])

    links_t = (
        torch.tensor(links_list, device=device, dtype=torch.long)
        if links_list
        else torch.zeros((0, 2), device=device, dtype=torch.long)
    )
    c1_t = torch.tensor(c1_list, device=device, dtype=torch.long)
    topo = AtomTopology(a2t, asym, links_t, c1_t, names, is_rna_atom=is_rna_atom)
    topo.rna_c1 = torch.tensor(rna_c1_list, device=device, dtype=torch.long)
    topo.rna_tok_indices = [ti for ti in range(L) if is_rna_cpu[ti]]
    return topo


def m0_tape_to_v3_tape(tape: m0.DiffusionTape, schedule: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    """Convert H800 `m0.DiffusionTape` into `v3_tfg_core.sample_v3_tfg` dict for 100% bit-exact parity."""
    return {
        "schedule": schedule.to(device=device, dtype=torch.float32),
        "sample_id": torch.arange(tape.n_sample),
        "eps0": tape.x0_std.to(device=device, dtype=torch.float32),
        "rotation": tape.rot.to(device=device, dtype=torch.float32),
        "translation": tape.trans.to(device=device, dtype=torch.float32)[:, :, None, :],
        "eps": tape.eps.to(device=device, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Differentiable 2D Secondary-Structure & Bimodal W2 TFG ModalityTerms
# ---------------------------------------------------------------------------

def make_2d_ss_term(
    rna_c1_idx: torch.Tensor,
    target_edges: Sequence[Sequence[int]],
    competitor_edges: Optional[Sequence[Sequence[int]]] = None,
    *,
    weights: Optional[Sequence[float]] = None,
    d_lo: float = 9.8,
    d_hi: float = 11.2,
    excl_boost: float = 1.8,
    repel_strength: float = 0.30,
    repel_cut: float = 13.5,
    repel_tmax: float = 140.0,
    term_weight: float = 1.0,
    deadzone_floor: float = 1e-3,
    name: str = "ss_2d",
) -> ModalityTerm:
    """Differentiable C1'-C1' flat-bottom 2D base-pair attraction + competing-stem unzip repulsion."""
    dev = rna_c1_idx.device
    n_rna = int(rna_c1_idx.numel())
    t_set = sorted({tuple(sorted((int(u), int(v)))) for u, v in target_edges if 0 <= int(u) < n_rna and 0 <= int(v) < n_rna and int(u) != int(v)})
    c_set = sorted({tuple(sorted((int(u), int(v)))) for u, v in (competitor_edges or []) if 0 <= int(u) < n_rna and 0 <= int(v) < n_rna and int(u) != int(v)})
    t_s, c_s = set(t_set), set(c_set)
    c_excl = [e for e in c_set if e not in t_s]

    w_lookup = {}
    if weights is not None:
        for e, wv in zip(target_edges, weights):
            w_lookup[tuple(sorted((int(e[0]), int(e[1]))))] = float(wv)

    if t_set:
        ti = rna_c1_idx[torch.tensor([u for u, _ in t_set], device=dev, dtype=torch.long)]
        tj = rna_c1_idx[torch.tensor([v for _, v in t_set], device=dev, dtype=torch.long)]
        tw = torch.tensor(
            [w_lookup.get(e, 1.0) * (excl_boost if (c_s and e not in c_s) else 1.0) for e in t_set],
            device=dev,
            dtype=torch.float32,
        )
    else:
        ti = tj = torch.zeros((0,), device=dev, dtype=torch.long)
        tw = torch.zeros((0,), device=dev, dtype=torch.float32)

    if c_excl:
        ci = rna_c1_idx[torch.tensor([u for u, _ in c_excl], device=dev, dtype=torch.long)]
        cj = rna_c1_idx[torch.tensor([v for _, v in c_excl], device=dev, dtype=torch.long)]
    else:
        ci = cj = torch.zeros((0,), device=dev, dtype=torch.long)

    def _loss_fn(x: torch.Tensor, t: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        loss = x.sum() * 0.0
        info: Dict[str, Any] = {"n_tgt": len(t_set), "n_cmp_excl": len(c_excl)}
        if ti.numel() > 0:
            d = (x[:, ti] - x[:, tj]).norm(dim=-1)  # [B, E]
            viol = (d - d_hi).clamp_min(0.0) + (d_lo - d).clamp_min(0.0)
            # Smooth Huber-like quadratic + linear tail (bounded gradient on extreme far pairs)
            per_e = 0.5 * viol.square() / (1.0 + 0.1 * viol)
            l_tgt = (per_e * tw[None, :]).sum() / tw.sum().clamp_min(1e-8)
            loss = loss + l_tgt
            info["tgt_sat"] = float(((d >= d_lo - 0.8) & (d <= d_hi + 0.8)).float().mean().item())
            info["tgt_viol"] = float(viol.mean().item())
        if ci.numel() > 0 and repel_strength > 0.0 and t <= repel_tmax:
            dc = (x[:, ci] - x[:, cj]).norm(dim=-1)
            rep = (repel_cut - dc).clamp_min(0.0)
            l_cmp = 0.5 * rep.square().mean()
            loss = loss + float(repel_strength) * l_cmp
            info["cmp_min_d"] = float(dc.min().item())
        return loss, info

    return ModalityTerm(
        name=name,
        force_fn=make_loss_force_fn(_loss_fn),
        weight=term_weight,
        deadzone_floor=deadzone_floor,
        ensemble=False,
        normalize=True,
    )


def make_w2_bimodal_term(
    rna_c1_idx: torch.Tensor,
    work_pairs: Sequence[Sequence[int]],
    target_quantiles: np.ndarray,
    *,
    term_weight: float = 1.0,
    deadzone_floor: float = 1e-3,
    name: str = "w2_bimodal",
) -> ModalityTerm:
    """Cross-replica 1D Wasserstein-2 bimodal P(r) ModalityTerm (`ensemble=True`)."""
    dev = rna_c1_idx.device
    idx_i = rna_c1_idx[torch.tensor([int(u) for u, _ in work_pairs], device=dev, dtype=torch.long)]
    idx_j = rna_c1_idx[torch.tensor([int(v) for _, v in work_pairs], device=dev, dtype=torch.long)]
    q_t = torch.tensor(target_quantiles, device=dev, dtype=torch.float32)

    def _loss_fn(x: torch.Tensor, t: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return ensemble_w2_bimodal_pr_loss(x, idx_i, idx_j, q_t)

    return ModalityTerm(
        name=name,
        force_fn=make_loss_force_fn(_loss_fn),
        weight=term_weight,
        deadzone_floor=deadzone_floor,
        ensemble=True,
        normalize=True,
    )


def make_sham_2d_edges(
    target_edges: Sequence[Sequence[int]],
    L: int,
    forbidden_edges: Optional[Sequence[Sequence[int]]] = None,
    seed: int = 20261227,
) -> List[Tuple[int, int]]:
    """Matched-cardinality, matched-separation decoy base pairs strictly disjoint from real graphs."""
    rng = np.random.default_rng(seed)
    forb = {tuple(sorted((int(u), int(v)))) for u, v in target_edges}
    if forbidden_edges:
        forb.update(tuple(sorted((int(u), int(v)))) for u, v in forbidden_edges)
    used_nodes = set()
    seps = sorted([abs(int(v) - int(u)) for u, v in target_edges], reverse=True)
    sham: List[Tuple[int, int]] = []
    for sep in seps:
        # Try matched separation (+/- 3 nt) with disjoint endpoints
        cands = []
        for ds in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            s = max(4, min(L - 1, sep + ds))
            for u in range(L - s):
                v = u + s
                if (u, v) not in forb and u not in used_nodes and v not in used_nodes:
                    cands.append((u, v))
            if cands:
                break
        if cands:
            pick = cands[int(rng.integers(0, len(cands)))]
            sham.append(pick)
            used_nodes.add(pick[0]); used_nodes.add(pick[1])
            forb.add(pick)
    sham.sort()
    return sham


# ---------------------------------------------------------------------------
# 3D Structure & 2D-3D Consistency Evaluation Helpers
# ---------------------------------------------------------------------------

def kabsch_rmsd(pred: np.ndarray, ref: np.ndarray) -> float:
    P = np.asarray(pred, dtype=np.float64)
    Q = np.asarray(ref, dtype=np.float64)
    Pc = P - P.mean(0, keepdims=True)
    Qc = Q - Q.mean(0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def eval_2d_satisfaction_3d(
    xyz_np: np.ndarray,
    rna_c1_idx: Sequence[int],
    edges: Sequence[Sequence[int]],
    d_lo: float = 9.0,
    d_hi: float = 12.2,
) -> Dict[str, Any]:
    """Evaluate 3D C1'-C1' base-pair satisfaction for a batch of structures [B, N_atom, 3]."""
    c1 = np.asarray(rna_c1_idx, dtype=np.int64)
    es = [tuple(sorted((int(u), int(v)))) for u, v in edges if 0 <= int(u) < len(c1) and 0 <= int(v) < len(c1)]
    if not es:
        return {"sat_frac_mean": 0.0, "sat_frac_per_sample": [0.0] * len(xyz_np), "mean_viol": 0.0}
    ui = c1[[u for u, _ in es]]
    vj = c1[[v for _, v in es]]
    d = np.linalg.norm(xyz_np[:, ui] - xyz_np[:, vj], axis=-1)  # [B, E]
    sat = ((d >= d_lo) & (d <= d_hi)).mean(axis=-1)
    viol = (np.maximum(0.0, d - 11.2) + np.maximum(0.0, 9.8 - d)).mean(axis=-1)
    return {
        "sat_frac_mean": round(float(sat.mean()), 4),
        "sat_frac_best": round(float(sat.max()), 4),
        "sat_frac_per_sample": [round(float(v), 4) for v in sat],
        "mean_viol": round(float(viol.mean()), 4),
    }


def eval_geometry_safety(xyz_np: np.ndarray, topo: AtomTopology) -> Dict[str, Any]:
    """Compute exact <1.5A / <2.0A heavy-atom clashes and O3'-P bond bad% across [B, N, 3]."""
    tok = topo.token.detach().cpu().numpy()
    ch = topo.chain.detach().cpu().numpy()[tok]
    links = topo.links.detach().cpu().numpy()
    n = len(tok)
    idx = np.arange(n)
    valid_nb = (idx[:, None] < idx[None, :]) & ((ch[:, None] != ch[None, :]) | (np.abs(tok[:, None] - tok[None, :]) > 1))

    c15_list, c20_list, o3p_bad_list, min_d_list = [], [], [], []
    for b in range(xyz_np.shape[0]):
        pts = xyz_np[b]
        # Chunked pairwise distance for low RAM
        c15 = c20 = 0
        md = float("inf")
        for lo in range(0, n, 512):
            sl = slice(lo, min(n, lo + 512))
            diff = pts[sl, None, :] - pts[None, :, :]
            d = np.sqrt(np.sum(diff * diff, axis=-1))
            m = valid_nb[sl]
            if m.any():
                dv = d[m]
                md = min(md, float(dv.min()))
                c15 += int((dv < 1.5).sum())
                c20 += int((dv < 2.0).sum())
        c15_list.append(c15)
        c20_list.append(c20)
        min_d_list.append(round(md, 4))
        if len(links) > 0:
            dl = np.linalg.norm(pts[links[:, 0]] - pts[links[:, 1]], axis=-1)
            o3p_bad_list.append(float(((dl < 1.52) | (dl > 1.70)).mean()))
        else:
            o3p_bad_list.append(0.0)
    return {
        "clash_lt15_mean": round(float(np.mean(c15_list)), 3),
        "clash_lt20_mean": round(float(np.mean(c20_list)), 3),
        "clash_lt15_total": int(sum(c15_list)),
        "clash_lt20_total": int(sum(c20_list)),
        "min_heavy_d": round(float(min(min_d_list)), 4),
        "o3p_bad_frac_mean": round(float(np.mean(o3p_bad_list)), 5),
    }


# ---------------------------------------------------------------------------
# Unified V1-0630 + R1V2 TFG Host Wrapper
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _skip_unused_truncnorm_init():
    """Losslessly skip 10-min CPU scipy truncnorm.rvs during Protenix(cfg) right before strict=True load_state_dict."""
    import protenix.model.triangular.layers as _tri_layers
    import protenix.model.modules.primitives as _prims

    orig_tri = _tri_layers.trunc_normal_init_
    orig_prim = _prims.trunc_normal_init_

    def _noop(weights: torch.Tensor, scale: float = 1.0, fan: str = "fan_in") -> None:
        return None

    _tri_layers.trunc_normal_init_ = _noop
    _prims.trunc_normal_init_ = _noop
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_ = orig_tri
        _prims.trunc_normal_init_ = orig_prim


class V10630TFGHost:
    """Frozen `protenix_base_20250630_v1.0.0` + optional `v2_clean` `R1V2` checkpoint + hardened TFG."""

    def __init__(
        self,
        device: torch.device,
        *,
        r1_ckpt: Optional[Path] = None,
        n_cycle: int = 10,
        n_sample: int = 5,
        n_step: int = 200,
        use_rna_tpl: bool = False,
        dump_dir: Optional[Path] = None,
    ):
        lock_fp32_deterministic()
        enforce_fp32_no_tf32()
        self.device = device
        self.n_cycle = int(n_cycle)
        self.n_sample = int(n_sample)
        self.n_step = int(n_step)
        self.r1_ckpt = Path(r1_ckpt) if r1_ckpt is not None else None

        with _skip_unused_truncnorm_init():
            self.host, self.cfg, self.host_sha = load_frozen_protenix_host(
                "protenix_base_20250630_v1.0.0",
                device,
                verify_sha=True,
                n_cycle=self.n_cycle,
                n_sample=self.n_sample,
                n_step=self.n_step,
            )
        # Protenix.__init__ line 99 sets allow_tf32 = configs.enable_tf32 (True by default); re-lock FP32!
        self.cfg.enable_tf32 = False
        lock_fp32_deterministic()
        enforce_fp32_no_tf32(self.cfg)
        self.cfg.use_msa = True
        self.cfg.use_rna_msa = False
        self.cfg.use_template = True
        if dump_dir is not None:
            dump_dir = Path(dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            empty_j = dump_dir / "empty.json"
            empty_j.write_text("[]")
            self.cfg.dump_dir = str(dump_dir)
            self.cfg.input_json_path = str(empty_j)
        self._infer_ds: Optional[InferenceDataset] = None

        self.core: Optional[R1V2] = None
        self.use_rna_tpl = False
        self.ckpt_step: Optional[int] = None
        if self.r1_ckpt is not None:
            ck = torch.load(self.r1_ckpt, map_location="cpu", weights_only=False)
            self.ckpt_step = int(ck.get("step", -1))
            self.use_rna_tpl = bool(use_rna_tpl and ck.get("use_rna_tpl", False))
            self.core = R1V2(
                self.host,
                use_r2=bool(ck.get("use_r2", False)),
                full=bool(ck.get("full", True)),
                use_rna_tpl=bool(ck.get("use_rna_tpl", False)),
                zero_geom_control=bool(ck.get("zero_geom_control", False)),
                bridge_scale_mode=str(ck.get("bridge_scale_mode", "sqrt_m")),
                bridge_mutual_consistency=bool(ck.get("bridge_mutual_consistency", True)),
                bridge_max_rel_rms=float(ck.get("bridge_max_rel_rms", 0.015)),
                lora_rank=int(ck.get("lora_rank", 8)),
                prediff_blocks=int(ck.get("prediff_blocks", 2)),
            )
            self.core.load_state_dict(ck["ema"], strict=True)
            self.core.eval()
            for p in self.core.parameters():
                p.requires_grad_(False)
            assert self.core.verify_base_intact(), "Base host tensors modified after loading R1V2!"

        self.schedule = self.host.inference_noise_scheduler(N_step=self.n_step, device=device, dtype=torch.float32)

    def featurize_rna_sequences(self, name: str, seqs: Sequence[str]) -> Dict[str, Any]:
        """Build clean `input_feature_dict` for arbitrary RNA sequences (query-only A1 MSA, zero template)."""
        if self._infer_ds is None:
            self._infer_ds = InferenceDataset(configs=self.cfg)
        desc = {"name": name, "sequences": [{"rnaSequence": {"sequence": s.upper().replace("T", "U"), "count": 1}} for s in seqs]}
        data, _, _ = self._infer_ds.process_one(desc)
        ifd = move_to_device(data["input_feature_dict"], self.device)
        ifd = update_input_feature_dict(self.host.relative_position_encoding.generate_relp(ifd))
        keep = set(
            "relp ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx atom_to_tokatom_idx "
            "distogram_rep_atom_mask residue_index asym_id entity_id sym_id token_index token_bonds is_rna is_dna is_protein "
            "is_ligand ref_space_uid has_frame frame_atom_index mol_id pae_rep_atom_mask plddt_m_rep_atom_mask d_lm v_lm pad_info".split()
        )
        ifd_a1, _ = m0.assemble_rna_msa_for_ifd({k: v for k, v in ifd.items() if k in keep}, list(seqs), "A1")
        return move_to_device(ifd_a1, self.device)

    @torch.no_grad()
    def run_trunk(
        self,
        ifd: Dict[str, Any],
        *,
        seed_tag: str,
        cond_2d: Optional[Dict[str, Any]] = None,
        has_protein_context: bool = False,
        n_cycle: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run deterministic FP32 trunk + diffusion conditioning cache once."""
        check_fp32_deterministic()
        nc = self.n_cycle if n_cycle is None else int(n_cycle)
        L = len(ifd["token_index"])
        rna_tok = extract_rna_token_mask(ifd, L)
        rep = ifd["distogram_rep_atom_mask"].bool()
        prot_tok = ifd["is_protein"].bool()[rep]
        chain = ifd["asym_id"]
        mc = self.host.msa_module.msa_configs
        msa_tape = m0.MSADrawTape(len(ifd["msa"]), nc, seed_tag, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
        chunk_sz = 128 if L > 640 else None

        with torch.autocast(device_type="cuda", enabled=False):
            if self.core is None:
                s_in = self.host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_sz)
                s_init = self.host.linear_no_bias_sinit(s_in)
                z_init = (
                    self.host.linear_no_bias_zinit1(s_init)[..., None, :]
                    + self.host.linear_no_bias_zinit2(s_init)[..., None, :, :]
                )
                z_init = (
                    z_init
                    + self.host.relative_position_encoding(ifd["relp"])
                    + self.host.linear_no_bias_token_bond(ifd["token_bonds"].unsqueeze(-1))
                )
                s = torch.zeros_like(s_init)
                z = torch.zeros_like(z_init)
                for c in range(nc):
                    zc = z_init + self.host.linear_no_bias_z_cycle(self.host.layernorm_z_cycle(z))
                    if self.host.template_embedder.n_blocks > 0:
                        zc = zc + self.host.template_embedder(
                            ifd, zc, triangle_multiplicative="torch", triangle_attention="torch",
                            inplace_safe=False, chunk_size=chunk_sz,
                        )
                    with msa_tape.intercept_cycle(c):
                        zc = self.host.msa_module(
                            ifd, zc, s_in, pair_mask=None, triangle_multiplicative="torch",
                            triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz,
                        )
                    sc = s_init + self.host.linear_no_bias_s(self.host.layernorm_s(s))
                    s, z = self.host.pairformer_stack(
                        sc, zc, pair_mask=None, triangle_multiplicative="torch",
                        triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz,
                    )
                s_in_f, s_star, z_diff = s_in.float(), s.float(), z.float()
            else:
                if cond_2d is None:
                    cond_dev = {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False}
                else:
                    cond_dev = {
                        "rfm_pair": cond_2d["rfm_pair"].to(self.device) if cond_2d.get("rfm_pair") is not None else None,
                        "rfm_valid": cond_2d["rfm_valid"].to(self.device) if cond_2d.get("rfm_valid") is not None else None,
                        "rna_2d_available": bool(cond_2d.get("rna_2d_available", False)),
                    }
                with self.core.active(rna_tok, has_protein_context=bool(has_protein_context)):
                    ctx = self.core.encode(chain, has_2d=bool(cond_dev["rna_2d_available"]), cond=cond_dev)
                    s_in_f, s_star, z_st = self.core.trunk(
                        ifd, ctx, n_cycle=nc, train_grad=False, bf16=False, depth_feat=0.0,
                        use_bridge=self.use_rna_tpl, msa_tape=msa_tape, chunk_size=chunk_sz,
                    )
                    z_diff = self.core.refine(z_st, ctx, protein=prot_tok, chain=chain, valid=None)

            pair_z = self.host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
            p_lm, c_l = self.host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

        topo = extract_atom_topology(ifd, self.device)
        return {
            "ifd": ifd,
            "s_inputs": s_in_f,
            "s_trunk": s_star,
            "z_diff": z_diff,
            "pair_z": pair_z,
            "p_lm": p_lm,
            "c_l": c_l,
            "rna_tok": rna_tok,
            "has_protein_context": bool(has_protein_context),
            "topo": topo,
        }

    def sample_tfg(
        self,
        trunk_cache: Dict[str, Any],
        diff_tape: m0.DiffusionTape,
        *,
        mode: str = "U",
        guide: Optional[MultiModalGuide] = None,
        hpolish: bool = False,
        hpolish_rna_only: bool = True,
        guide_stride: int = 2,
        t_min: float = 2.5,
        t_max: float = 165.0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run deterministic FP32 diffusion with optional PCGrad-TFG + RNA-only Hpolish on V1-0630 (+ R1V2)."""
        check_fp32_deterministic()
        v3_tape = m0_tape_to_v3_tape(diff_tape, self.schedule, self.device)
        ifd = trunk_cache["ifd"]
        s_in = trunk_cache["s_inputs"]
        s_tr = trunk_cache["s_trunk"]
        pair_z = trunk_cache["pair_z"]
        p_lm = trunk_cache["p_lm"]
        c_l = trunk_cache["c_l"]

        def _predict(x_noisy: torch.Tensor, t_hat: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.host.diffusion_module(
                    x_noisy=x_noisy,
                    t_hat_noise_level=t_hat,
                    input_feature_dict=ifd,
                    s_inputs=s_in,
                    s_trunk=s_tr,
                    z_trunk=None,
                    pair_z=pair_z,
                    p_lm=p_lm,
                    c_l=c_l,
                    chunk_size=None,
                    inplace_safe=False,
                    enable_efficient_fusion=False,
                )

        act_ctx = (
            self.core.active(trunk_cache["rna_tok"], has_protein_context=trunk_cache["has_protein_context"])
            if self.core is not None
            else contextlib.nullcontext()
        )
        with act_ctx:
            xyz_cpu, info = sample_v3_tfg(
                _predict,
                v3_tape,
                mode=mode,
                guide=guide,
                hpolish=hpolish,
                hpolish_rna_only=hpolish_rna_only,
                guide_stride=guide_stride,
                t_min=t_min,
                t_max=t_max,
            )
        return xyz_cpu, info

    @torch.no_grad()
    def sample_h800_reference(self, trunk_cache: Dict[str, Any], diff_tape: m0.DiffusionTape) -> torch.Tensor:
        """Exact H800 `m0.sample_diffusion_taped` reference for bit-exact parity verification."""
        act_ctx = (
            self.core.active(trunk_cache["rna_tok"], has_protein_context=trunk_cache["has_protein_context"])
            if self.core is not None
            else contextlib.nullcontext()
        )
        with act_ctx, torch.autocast(device_type="cuda", enabled=False):
            xyz = m0.sample_diffusion_taped(
                self.host,
                trunk_cache["ifd"],
                trunk_cache["s_inputs"],
                trunk_cache["s_trunk"],
                trunk_cache["pair_z"],
                trunk_cache["p_lm"],
                trunk_cache["c_l"],
                self.schedule,
                diff_tape,
            )
        return xyz.detach().cpu()
