#!/usr/bin/env python3
"""Dual Utility Script (H800 GPU, ~45s, <6 GiB VRAM):
1) Export all 512 blind Groove-Preserving 3D-FFT candidate modes (Exp 6) for all 5 failed
   2-body post-cutoff RNPs into `exp6_out/all512_modes/` for Track 2 (Codex #2).
2) Run user's standalone `RFMcoFold-v4` (`/inspire/ssd/project/sais-lifescience/public/ash_proj/RFM/weights/step24000.pt`,
   zero-MSA mode, FP32, TF32=False, depth=4, T=1.0) on ALL 7 failed post-cutoff RNPs
   (`9KBY, 21CB, 9M7U, 9VVA, 9XZQ, 9V7X, 9XZS`), save 2D base-pair probabilities & stems
   into `rfm_2d_cache/` for Track 1 (Codex #1) and Track 3 (Articulated Flexible-Stem RNA SE(3)^K),
   and benchmark RFM zero-MSA 2D F1 vs Protenix-v2 3D base-pair F1 against native 3D structures!
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["PYTHONHASHSEED"] = "0"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
RFM_DIR = Path("/inspire/ssd/project/sais-lifescience/public/ash_proj/RFM")
sys.path.insert(0, str(SCI_DIR))
sys.path.insert(0, str(RFM_DIR / "code/src"))

import exp1_gpu_exact as e1
import exp5_h800_fft_blind_se3 as e5
import exp6_h800_softcore_groove_fft_se3 as e6

from model_250630 import RFMcoFold, sym_prob_from_logits  # type: ignore
from rf250630.layout import make_layout  # type: ignore
from rf250630.features import compose_features  # type: ignore

DEVICE = e5.DEVICE
MODES_DIR = SCI_DIR / "exp6_out" / "all512_modes"
RFM_CACHE = SCI_DIR / "rfm_2d_cache"
MODES_DIR.mkdir(parents=True, exist_ok=True)
RFM_CACHE.mkdir(parents=True, exist_ok=True)

WC_SET = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
RN_TO_1 = {"A": "A", "ADE": "A", "C": "C", "CYT": "C", "G": "G", "GUA": "G", "U": "U", "URA": "U"}


def extract_rna_chains(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract ordered RNA chains (chain_id, res_ids, sequence) from parsed atom structure."""
    by_ch: Dict[str, Dict[int, str]] = {}
    ch_order: List[str] = []
    for i in range(len(parsed["xyz"])):
        if not parsed["is_rna"][i]:
            continue
        c = str(parsed["chain"][i])
        r = int(parsed["res_id"][i])
        rn = RN_TO_1.get(str(parsed["res_name"][i]).strip().upper(), "N")
        if c not in by_ch:
            by_ch[c] = {}
            ch_order.append(c)
        if r not in by_ch[c]:
            by_ch[c][r] = rn
    out = []
    for c in ch_order:
        rids = sorted(by_ch[c].keys())
        seq = "".join(by_ch[c][r] for r in rids)
        out.append({"id": c, "res_ids": rids, "sequence": seq})
    return out


def detect_3d_wc_bp(parsed: Dict[str, Any], xyz: np.ndarray, chains: List[Dict[str, Any]]) -> set:
    """Detect canonical 3D Watson-Crick / GU base pairs via C1'-C1' (8.5-13.0A) + polar base H-bond (<=3.5A)."""
    # Build per-residue base polar atoms and C1'
    pos_lut: Dict[Tuple[str, int], int] = {}
    seq_flat: List[str] = []
    for ch in chains:
        for r, b in zip(ch["res_ids"], ch["sequence"]):
            pos_lut[(ch["id"], r)] = len(seq_flat)
            seq_flat.append(b)
    L = len(seq_flat)
    c1_xyz = np.full((L, 3), np.nan, dtype=np.float64)
    pol_atoms: List[List[np.ndarray]] = [[] for _ in range(L)]
    BASE_POL = {"N1", "N2", "N3", "N4", "N6", "O2", "O4", "O6"}
    for i in range(len(xyz)):
        if not parsed["is_rna"][i]:
            continue
        k = (str(parsed["chain"][i]), int(parsed["res_id"][i]))
        if k not in pos_lut:
            continue
        idx = pos_lut[k]
        an = str(parsed["atom_name"][i])
        if an == "C1'":
            c1_xyz[idx] = xyz[i]
        if an in BASE_POL:
            pol_atoms[idx].append(xyz[i])
    pairs = set()
    for i in range(L):
        if np.isnan(c1_xyz[i, 0]) or not pol_atoms[i]:
            continue
        pi = np.asarray(pol_atoms[i])
        for j in range(i + 3, L):
            if (seq_flat[i], seq_flat[j]) not in WC_SET:
                continue
            if np.isnan(c1_xyz[j, 0]) or not pol_atoms[j]:
                continue
            dc1 = float(np.linalg.norm(c1_xyz[i] - c1_xyz[j]))
            if not (8.2 <= dc1 <= 13.2):
                continue
            pj = np.asarray(pol_atoms[j])
            d_pol = np.sqrt(((pi[:, None, :] - pj[None, :, :]) ** 2).sum(-1))
            # At least 2 base-base H-bonds < 3.6A (WC/GU)
            if int((d_pol < 3.6).sum()) >= 2:
                pairs.add((i, j))
    return pairs


def decode_stems_from_prob(p_mat: np.ndarray, thr: float = 0.35, min_len: int = 2) -> List[List[Tuple[int, int]]]:
    """Extract greedy 1-to-1 base pairs (p >= thr) and group contiguous anti-parallel diagonals into stems."""
    L = p_mat.shape[0]
    cands = []
    for i in range(L):
        for j in range(i + 3, L):
            if p_mat[i, j] >= thr:
                cands.append((float(p_mat[i, j]), i, j))
    cands.sort(reverse=True)
    used = set()
    bps = set()
    for _, i, j in cands:
        if i not in used and j not in used:
            bps.add((i, j))
            used.add(i); used.add(j)

    # Group contiguous anti-parallel stems: (i, j) connected to (i+1, j-1) or bulge of 1 nt
    visited = set()
    stems = []
    for i, j in sorted(bps):
        if (i, j) in visited:
            continue
        stem = [(i, j)]
        visited.add((i, j))
        ci, cj = i, j
        while True:
            nxt = None
            for di, dj in [(1, -1), (2, -1), (1, -2)]:
                if (ci + di, cj + dj) in bps and (ci + di, cj + dj) not in visited:
                    nxt = (ci + di, cj + dj)
                    break
            if nxt is None:
                break
            stem.append(nxt); visited.add(nxt); ci, cj = nxt
        if len(stem) >= min_len:
            stems.append(stem)
    return stems


def f1_score(pred_set: set, ref_set: set) -> Tuple[float, int, int, int]:
    tp = len(pred_set & ref_set)
    p = len(pred_set); r = len(ref_set)
    f1 = (2.0 * tp / (p + r)) if (p + r) > 0 else 0.0
    return f1, tp, p, r


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    # 1) Export all 512 blind Exp-6 FFT modes for Codex #2 (Track 2)
    targets_5 = [("C6", "T06"), ("C6", "T07"), ("C6", "T08"), ("C6", "T04"), ("C5", "T09")]
    rots = e5.super_fibonacci_so3(e6.N_ROT)
    print("=== PART 1: EXPORT ALL 512 BLIND EXP-6 FFT MODES FOR CODEX #2 (TRACK 2) ===", flush=True)
    for coh, tid in targets_5:
        B = e5.load_target_bundle(coh, tid)
        pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
        p_idx = np.where(pred["is_prot"])[0]
        r_idx = np.where(pred["is_rna"])[0]
        p_com = xyz_obs[p_idx].mean(axis=0)
        r_com = xyz_obs[r_idx].mean(axis=0)
        p_xyz0 = torch.tensor(xyz_obs[p_idx] - p_com, device=DEVICE, dtype=torch.float32)
        r_xyz0 = torch.tensor(xyz_obs[r_idx] - r_com, device=DEVICE, dtype=torch.float32)
        modes, h_vox, dt = e6.run_fft_v2(p_xyz0, r_xyz0, pred, p_idx, r_idx, rots, N=e6.GRID_N)
        M = len(modes)
        rots_m = np.stack([m["rot"] for m in modes], axis=0).astype(np.float32)
        trans_m = np.stack([m["trans"] for m in modes], axis=0).astype(np.float32)
        fft_sc = np.array([m["fft_score"] for m in modes], dtype=np.float32)
        clu_sz = np.array([m["cluster_size"] for m in modes], dtype=np.int32)
        r_xyz0_np = xyz_obs[r_idx] - r_com
        mode_xyz_r = np.einsum("mij,nj->mni", rots_m, r_xyz0_np) + trans_m[:, None, :] + p_com[None, None, :]
        mode_dqs = e5.compute_batch_pr_dockq_gpu(
            pred, xyz_obs, r_idx, mode_xyz_r, nat, B["nat_to_pred"], B["res_maps"], B["exp_ifaces"]
        ).astype(np.float32)
        out_npz = MODES_DIR / f"{coh}_{tid}_{B['pdb']}_all512_modes.npz"
        np.savez_compressed(
            out_npz,
            rot=rots_m, trans=trans_m, fft_score=fft_sc, cluster_size=clu_sz,
            mode_dq=mode_dqs, obs_dq=np.float32(B["obs_dq"]), ref2_dq=np.float32(B["ref2_dq"]),
            p_com=p_com.astype(np.float64), r_com=r_com.astype(np.float64), h_vox=np.float32(h_vox),
        )
        print(f"  Saved {out_npz.name} (M={M}, top1_dq={mode_dqs[0]:.3f}, best={mode_dqs.max():.3f}, {dt:.1f}s)", flush=True)

    # 2) Run RFMcoFold-v4 (zero-MSA mode!) on ALL 7 failed post-cutoff RNPs!
    print("\n=== PART 2: RFMcoFold-v4 (ZERO-MSA) 2D PREDICTION ON ALL 7 FAILED POST-CUTOFF RNPs ===", flush=True)
    ck = torch.load(RFM_DIR / "weights/step24000.pt", map_location="cpu", weights_only=False)
    model = RFMcoFold(thermo_mode="T3").eval().to(DEVICE)
    model.load_state_dict(ck["ema"], strict=True)
    print(f"Loaded RFMcoFold-v4 EMA (T3, 31.5M params) on {DEVICE}", flush=True)

    targets_7 = targets_5 + [("C6", "T12"), ("C5", "T10")]
    rfm_summary = []
    with torch.no_grad():
        for coh, tid in targets_7:
            B = e5.load_target_bundle(coh, tid)
            pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
            r_chains = extract_rna_chains(pred)
            # Build RFM layout (zero-MSA, sequence-only!)
            strands = [{"id": c["id"], "sequence": c["sequence"]} for c in r_chains]
            layout = make_layout(strands, device=DEVICE)
            values, available = compose_features(layout, {}, feature_dir=None)
            ctx_id = 3 if len(r_chains) > 1 else 2  # rnp_multi=3, rnp_mono=2!
            pair, single, lw18, coarse3 = model(layout, values, available, depth=4, ctx_id=ctx_id, run_lw=True)
            p_full = sym_prob_from_logits(pair, single, layout.domain)
            ix = layout.valid
            p_cww = p_full[ix][:, ix].float().cpu().numpy()
            lw_prob = lw18[ix][:, ix].float().sigmoid().cpu().numpy()

            # Compare RFM 2D vs Protenix-v2 3D vs Native 3D base pairs (mapped to pred indexing!)
            # Map native RNA chains -> pred RNA chains
            nat_r_chains = []
            for ch in r_chains:
                # find nat chain mapping to pred chain ch["id"]
                nc = [k for k, v in B["nat_to_pred"].items() if v == ch["id"]]
                if nc:
                    rmap = B["res_maps"].get(nc[0], {})
                    inv_r = {pr: nr for nr, pr in rmap.items()}
                    nat_r_chains.append((nc[0], ch["id"], inv_r))

            # Build pred-indexed native coordinates for RNA BP detection
            # Quick direct BP check on pred 3D and native 3D aligned to pred res_ids
            bp_protenix = detect_3d_wc_bp(pred, xyz_obs, r_chains)

            # Map native RNA atoms into pred res_id space for fair exact BP comparison
            nat_remapped_xyz = np.full_like(xyz_obs, np.nan)
            p_atom_lut = {
                (str(pred["chain"][i]), int(pred["res_id"][i]), str(pred["atom_name"][i])): i
                for i in np.where(pred["is_rna"])[0]
            }
            for i in np.where(nat["is_rna"])[0]:
                nc = str(nat["chain"][i])
                if nc not in B["nat_to_pred"]:
                    continue
                pc = B["nat_to_pred"][nc]
                rmap = B["res_maps"].get(nc, {})
                nr = int(nat["res_id"][i])
                if nr not in rmap:
                    continue
                key = (pc, rmap[nr], str(nat["atom_name"][i]))
                if key in p_atom_lut:
                    nat_remapped_xyz[p_atom_lut[key]] = nat["xyz"][i]
            bp_native = detect_3d_wc_bp(pred, nat_remapped_xyz, r_chains)

            stems_rfm = decode_stems_from_prob(p_cww, thr=0.35, min_len=2)
            bp_rfm_035 = {pair_ij for st in stems_rfm for pair_ij in st}
            # Also raw threshold 0.40 greedy
            stems_040 = decode_stems_from_prob(p_cww, thr=0.40, min_len=1)
            bp_rfm_040 = {pair_ij for st in stems_040 for pair_ij in st}

            f1_ptx, tp_p, np_p, nr_n = f1_score(bp_protenix, bp_native)
            f1_rfm, tp_r, np_r, _ = f1_score(bp_rfm_040, bp_native)
            L_tot = sum(len(c["sequence"]) for c in r_chains)
            print(
                f"  {coh} {tid} {B['pdb']} (L={L_tot:3d}nt, {len(r_chains)}ch) | "
                f"NatBP={nr_n:2d} | Protenix3D F1={f1_ptx:.3f} ({tp_p}/{np_p}) | "
                f"RFM-v4(0-MSA) F1={f1_rfm:.3f} ({tp_r}/{np_r}, max_p={p_cww.max():.2f}, stems={len(stems_rfm)})",
                flush=True,
            )

            out_rfm = RFM_CACHE / f"{coh}_{tid}_{B['pdb']}_rfm2d.npz"
            np.savez_compressed(
                out_rfm,
                p_cww=p_cww.astype(np.float32),
                lw18_prob=lw_prob.astype(np.float16),
                chains_json=np.array(json.dumps(r_chains)),
                stems_json=np.array(json.dumps(stems_rfm)),
                bp_protenix=np.array(sorted(bp_protenix), dtype=np.int32) if bp_protenix else np.zeros((0, 2), dtype=np.int32),
                bp_native=np.array(sorted(bp_native), dtype=np.int32) if bp_native else np.zeros((0, 2), dtype=np.int32),
            )
            rfm_summary.append({
                "cohort": coh, "tid": tid, "pdb": B["pdb"], "rna_len": L_tot, "n_rna_ch": len(r_chains),
                "nat_bp": nr_n, "protenix_3d_f1": round(f1_ptx, 4), "rfm_0msa_f1": round(f1_rfm, 4),
                "rfm_max_p": round(float(p_cww.max()), 4), "n_rfm_stems": len(stems_rfm),
                "rfm_stem_sizes": [len(s) for s in stems_rfm],
            })

    (RFM_CACHE / "rfm_v4_0msa_summary.json").write_text(json.dumps({"rows": rfm_summary, "wall_s": round(time.perf_counter() - t0, 2)}, indent=2))
    print(f"DONE in {time.perf_counter()-t0:.1f}s -> {MODES_DIR} & {RFM_CACHE}", flush=True)


if __name__ == "__main__":
    main()
