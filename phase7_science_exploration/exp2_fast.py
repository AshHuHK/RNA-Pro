#!/usr/bin/env python3
"""Experiment 2 (Fast Local /opt/conda/bin/python + PyTorch):
Track B — Geometry + First-Principles Binding Physics + 3D SE(3) Pose Consensus Reranking
Across ALL 24 Real Post-Cutoff RNP Complexes (240 Raw protenix-v2.pt Structures, Zero MSA!).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONHASHSEED"] = "0"

import numpy as np
import torch

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
sys.path.insert(0, str(SCI_DIR))
import exp1_fast as exp1

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec")
CARD5_DIR = ROOT / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "phase5_card6_multifam_rnamsa_localrel"
OUT_DIR = SCI_DIR / "exp2_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or len(set(xs)) == 1 or len(set(ys)) == 1:
        return None
    def ranks(vs: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vs[order[j + 1]] == vs[order[i]]:
                j += 1
            avg = 0.5 * (i + j)
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


def compute_o3p_breaks(xyz: np.ndarray, parsed: Dict[str, Any]) -> int:
    o3, p = {}, {}
    for i in range(len(xyz)):
        if not parsed["is_rna"][i]:
            continue
        an = str(parsed["atom_name"][i])
        if an == "O3'":
            o3[(str(parsed["chain"][i]), int(parsed["res_id"][i]))] = xyz[i]
        elif an == "P":
            p[(str(parsed["chain"][i]), int(parsed["res_id"][i]))] = xyz[i]
    return sum(1 for (c, r), pos in o3.items() if (c, r + 1) in p and float(np.linalg.norm(pos - p[(c, r + 1)])) > 2.2)


def compute_contact_set(xyz: np.ndarray, parsed: Dict[str, Any], idx: Dict[str, Any], cutoff: float = 5.0) -> set:
    p_idx, r_idx = idx["p_idx"], idx["r_idx"]
    if len(p_idx) == 0 or len(r_idx) == 0:
        return set()
    pt = torch.as_tensor(xyz[p_idx], dtype=torch.float32)
    rt = torch.as_tensor(xyz[r_idx], dtype=torch.float32)
    cset = set()
    bs = 512
    for s in range(0, len(rt), bs):
        d = torch.cdist(rt[s:s + bs], pt)
        hits = (d < cutoff).nonzero(as_tuple=False).tolist()
        for ri_o, pi_l in hits:
            ri = int(r_idx[s + ri_o]); pi = int(p_idx[pi_l])
            cset.add(((str(parsed["chain"][pi]), int(parsed["res_id"][pi])), (str(parsed["chain"][ri]), int(parsed["res_id"][ri]))))
    return cset


def pool_consensus(coords_list: List[np.ndarray], parsed: Dict[str, Any], idx: Dict[str, Any]) -> List[Dict[str, float]]:
    S = len(coords_list)
    p_ca = idx["p_ca"][:: max(1, len(idx["p_ca"]) // 350)]
    r_c1 = idx["r_c1"] if len(idx["r_c1"]) > 0 else idx["r_idx"]
    r_c1 = r_c1[:: max(1, len(r_c1) // 250)]
    csets = [compute_contact_set(x, parsed, idx, cutoff=5.0) for x in coords_list]

    lmat = np.zeros((S, S), dtype=np.float64)
    jmat = np.ones((S, S), dtype=np.float64)
    for i in range(S):
        Pi, Ri = coords_list[i][p_ca], coords_list[i][r_c1]
        for j in range(i + 1, S):
            Pj, Rj = coords_list[j][p_ca], coords_list[j][r_c1]
            R_ij, t_ij = exp1.kabsch(Pi, Pj)
            d = float(np.sqrt(np.mean(np.sum(((Ri @ R_ij.T + t_ij) - Rj) ** 2, axis=1))))
            lmat[i, j] = lmat[j, i] = d
            u = len(csets[i] | csets[j])
            jac = len(csets[i] & csets[j]) / float(u) if u > 0 else 0.0
            jmat[i, j] = jmat[j, i] = jac

    out = []
    for i in range(S):
        ol = [lmat[i, j] for j in range(S) if j != i]
        oj = [jmat[i, j] for j in range(S) if j != i]
        out.append({
            "cons_med_lrmsd": round(float(np.median(ol)), 4),
            "cons_mean_lrmsd": round(float(np.mean(ol)), 4),
            "cons_mean_jacc": round(float(np.mean(oj)), 4),
            "cons_med_jacc": round(float(np.median(oj)), 4),
            "n_res_contacts": float(len(csets[i])),
        })
    return out


def main() -> None:
    t0 = time.perf_counter()
    c5_eval = json.loads((CARD5_DIR / "live_gate3c_c5_1_locked_eval_v4_out/gate3c_c5_1_locked_reference_evaluation_v4_root.json").read_text())
    c6_eval = json.loads((CARD6_DIR / "live_gate3c_c6_1_addendum_v7_out/card6_gate3c_c6_1_post_hoc_addendum_v7_root.json").read_text())

    all_targets: List[Dict[str, Any]] = []
    # Card #5 (12 targets, M0_OFF)
    for tid in [f"T{i:02d}" for i in range(1, 13)]:
        td = c5_eval["per_target_evaluation"][tid]
        pt = torch.load(CARD5_DIR / "live_gate3b_c5_1_blind_v3_out" / tid / f"blind_coords_{tid}.pt", weights_only=False, map_location="cpu")
        parsed = {
            "chain": np.array([str(x).strip() for x in pt["chain_ids"]], dtype=object),
            "res_id": np.array([int(x) for x in pt["res_ids"]], dtype=np.int32),
            "res_name": np.array([str(x).strip().upper() for x in pt["res_names"]], dtype=object),
            "atom_name": np.array([str(x).strip().upper() for x in pt["atom_names"]], dtype=object),
            "element": np.array([str(x).strip().upper() for x in pt["elements"]], dtype=object),
            "xyz": np.zeros((len(pt["atom_names"]), 3), dtype=np.float64),
            "is_prot": np.asarray(pt["is_prot_atom"], dtype=bool),
            "is_rna": np.asarray(pt["is_rna_atom"], dtype=bool),
        }
        idx = exp1.precompute_indices(parsed)
        coords_l, meta_l = [], []
        for sk in ("u", "v"):
            arr = np.asarray(pt["arms"]["M0_OFF"][sk].numpy(), dtype=np.float64)
            for s_i, sr in enumerate(td["arms"]["M0_OFF"]["sets"][sk]["samples"]):
                if sr.get("pr_dockq_equal") is None or sr.get("ranking_score") is None:
                    continue
                coords_l.append(arr[s_i])
                meta_l.append({"slot": f"{sk}_{s_i}", "pr_dockq": float(sr["pr_dockq_equal"]), "ranking_score": float(sr["ranking_score"])})
        cons_l = pool_consensus(coords_l, parsed, idx)
        samps = []
        for xyz, m, c in zip(coords_l, meta_l, cons_l):
            phys = exp1.score_physics_torch(xyz, idx)
            rg = float(np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1))))
            rx = xyz[idx["r_idx"]]
            r_rg = float(np.sqrt(np.mean(np.sum((rx - rx.mean(axis=0)) ** 2, axis=1))))
            samps.append({**m, **phys, **c, "o3p_breaks": float(compute_o3p_breaks(xyz, parsed)), "complex_rg": round(rg, 3), "rna_rg": round(r_rg, 3)})
        all_targets.append({"cohort": "C5", "tid": tid, "pdb_id": td["pdb_id"], "cluster_id": f"C5_{td['cluster_id']}", "samples": samps})

    # Card #6 (12 targets, M0_LREL)
    for tid in [f"T{i:02d}" for i in range(1, 13)]:
        td = c6_eval["per_target_evaluation"][tid]
        parsed, _ = exp1.load_cached_c6(tid)
        idx = exp1.precompute_indices(parsed)
        pt = torch.load(CARD6_DIR / "live_gate3b_c6_1_blind_v4_out" / tid / f"{tid}_blind_coords_4arm_v3.pt", weights_only=True, map_location="cpu")
        coords_l, meta_l = [], []
        for sk in ("u", "v"):
            arr = np.asarray(pt[f"M0_LREL_{sk}"].numpy(), dtype=np.float64)
            for s_i, sr in enumerate(td["arms"]["M0_LREL"]["sets"][sk]["samples"]):
                if sr.get("pr_dockq_equal") is None or sr.get("raw_rank_score") is None:
                    continue
                coords_l.append(arr[s_i])
                meta_l.append({"slot": f"{sk}_{s_i}", "pr_dockq": float(sr["pr_dockq_equal"]), "ranking_score": float(sr["raw_rank_score"])})
        cons_l = pool_consensus(coords_l, parsed, idx)
        samps = []
        for xyz, m, c in zip(coords_l, meta_l, cons_l):
            phys = exp1.score_physics_torch(xyz, idx)
            rg = float(np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1))))
            rx = xyz[idx["r_idx"]]
            r_rg = float(np.sqrt(np.mean(np.sum((rx - rx.mean(axis=0)) ** 2, axis=1))))
            samps.append({**m, **phys, **c, "o3p_breaks": float(compute_o3p_breaks(xyz, parsed)), "complex_rg": round(rg, 3), "rna_rg": round(r_rg, 3)})
        all_targets.append({"cohort": "C6", "tid": tid, "pdb_id": td["pdb_id"], "cluster_id": f"C6_{td['cluster_id']}", "samples": samps})

    nat_dqs = [max(t["samples"], key=lambda s: s["ranking_score"])["pr_dockq"] for t in all_targets]
    ora_dqs = [max(t["samples"], key=lambda s: s["pr_dockq"])["pr_dockq"] for t in all_targets]
    m_nat, m_ora = float(np.mean(nat_dqs)), float(np.mean(ora_dqs))

    signals = [
        ("native_ranking_score", lambda s: s["ranking_score"]),
        ("pose_cons_neg_med_lrmsd", lambda s: -s["cons_med_lrmsd"]),
        ("pose_cons_neg_mean_lrmsd", lambda s: -s["cons_mean_lrmsd"]),
        ("pose_cons_mean_jacc", lambda s: s["cons_mean_jacc"]),
        ("pose_cons_med_jacc", lambda s: s["cons_med_jacc"]),
        ("phys_neg_E_elec", lambda s: -s["E_elec"]),
        ("phys_net_q_10A", lambda s: s["net_q_10A"]),
        ("phys_n_hb", lambda s: s["n_hb"]),
        ("phys_n_stack", lambda s: s["n_stack"]),
        ("phys_n_cont", lambda s: s["n_cont"]),
        ("phys_n_res_contacts", lambda s: s["n_res_contacts"]),
        ("phys_frac_rna_bound", lambda s: s["frac_rna_bound"]),
        ("phys_neg_E_blind_phys", lambda s: -s["E_blind_phys"]),
        ("geom_neg_clash25", lambda s: -s["n_clash25"]),
        ("geom_neg_complex_rg", lambda s: -s["complex_rg"]),
    ]

    print(f"=== EXP 2: 24 POST-CUTOFF RNPs (240 STRUCTURES, ZERO MSA, wall={time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  Native Top1 = {m_nat:.4f} | Oracle Best-10 = {m_ora:.4f} | Max Gap = +{m_ora - m_nat:.4f}")
    sums = {}
    for sn, sfn in signals:
        dqs, rhos, w, ti, l = [], [], 0, 0, 0
        for t, ndq in zip(all_targets, nat_dqs):
            vals = [float(sfn(s)) for s in t["samples"]]
            ys = [float(s["pr_dockq"]) for s in t["samples"]]
            dq = ys[int(np.argmax(vals))]
            dqs.append(dq)
            if dq > ndq + 1e-6: w += 1
            elif dq < ndq - 1e-6: l += 1
            else: ti += 1
            r = spearman(vals, ys)
            if r is not None: rhos.append(r)
        mdq, mrho = float(np.mean(dqs)), float(np.mean(rhos))
        sums[sn] = {"top1": round(mdq, 4), "delta": round(mdq - m_nat, 4), "rho": round(mrho, 4), "wtl": [w, ti, l]}
        print(f"  {sn:28s} | Top1={mdq:.4f} ({mdq-m_nat:+.4f}) | MeanRho={mrho:+.3f} | W/T/L={w:2d}/{ti:2d}/{l:2d}")

    def znorm(a: np.ndarray) -> np.ndarray:
        sd = float(np.std(a))
        return (a - float(np.mean(a))) / sd if sd > 1e-9 else np.zeros_like(a)

    feat_cols = [
        "ranking_score", "cons_med_lrmsd", "cons_mean_lrmsd", "cons_mean_jacc", "cons_med_jacc",
        "n_res_contacts", "E_elec", "net_q_10A", "n_hb", "n_stack", "n_cont",
        "frac_rna_bound", "mean_burial", "n_clash25", "o3p_breaks", "complex_rg", "rna_rg",
    ]
    X_t = [np.column_stack([znorm(np.array([float(s[c]) for s in t["samples"]])) for c in feat_cols]) for t in all_targets]
    y_t = [np.array([float(s["pr_dockq"]) for s in t["samples"]]) for t in all_targets]

    print("\n=== STRICT LEAVE-ONE-CLUSTER-OUT (LOCO) PAIRWISE RIDGE RERANKER ===")
    for lam in (10.0, 50.0, 200.0):
        dqs, rhos, w, ti, l = [], [], 0, 0, 0
        for i, tgt in enumerate(all_targets):
            Pr, Py = [], []
            for j, tr in enumerate(all_targets):
                if tr["cluster_id"] == tgt["cluster_id"]:
                    continue
                Xj, yj = X_t[j], y_t[j]
                for a in range(len(yj)):
                    for b in range(a + 1, len(yj)):
                        dy = yj[a] - yj[b]
                        if abs(dy) >= 0.005:
                            Pr.append(Xj[a] - Xj[b]); Py.append(dy)
            A = np.asarray(Pr); bv = np.asarray(Py)
            wh = np.linalg.solve(A.T @ A + lam * np.eye(len(feat_cols)), A.T @ bv)
            sc = X_t[i] @ wh
            dq = float(y_t[i][int(np.argmax(sc))])
            dqs.append(dq)
            if dq > nat_dqs[i] + 1e-6: w += 1
            elif dq < nat_dqs[i] - 1e-6: l += 1
            else: ti += 1
            r = spearman(sc.tolist(), y_t[i].tolist())
            if r is not None: rhos.append(r)
        mdq, mrho = float(np.mean(dqs)), float(np.mean(rhos))
        sums[f"LOCO_ridge_{int(lam)}"] = {"top1": round(mdq, 4), "delta": round(mdq - m_nat, 4), "rho": round(mrho, 4), "wtl": [w, ti, l]}
        print(f"  LOCO_ridge(lam={int(lam):3d})          | Top1={mdq:.4f} ({mdq-m_nat:+.4f}) | MeanRho={mrho:+.3f} | W/T/L={w:2d}/{ti:2d}/{l:2d}")

    out_p = OUT_DIR / "exp2_fast_results.json"
    out_p.write_text(json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "mean_native": m_nat, "mean_oracle": m_ora, "summaries": sums, "per_target": all_targets}, indent=2), encoding="utf-8")
    print(f"Saved: {out_p} (total wall={time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
