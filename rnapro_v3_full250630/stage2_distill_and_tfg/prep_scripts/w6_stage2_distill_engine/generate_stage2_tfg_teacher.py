#!/usr/bin/env python3
"""Stage-2 Strong-Teacher Distillation Engine (Track B: Tier-1 5-Modality Wet-Lab TFG + Hpolish).

Production sharded generator connecting:
  - `UnifiedFlagshipV3J2Model` (both future Stage-1 `ema_eval.pt` AND Step-0 Raw V1-0630 wrapper!)
  - Hardened `v3_tfg_core.py` (`sample_v3_tfg`, `MultiModalGuide`, `ensemble_w2_bimodal_pr_loss`, `hpolish_step`)
  - `$HUB/node4090/w5_eval_v3_and_tfg_pack/tier1_tfg_hints_pack/` (all 5 Tier-1 modalities, <=2025-06-30!)
  - Paired **Unguided (`U`) vs TFG (`G + Hpolish`)** evaluation on identical `DiffusionTape`s!

Supported Tier-1 Modalities (100% coverage of all 5 Tier-1 sources):
  1. `chemical_probing_multiconf_diff2d` (`DANCE-MaP`): State-0 & State-1 competitive attract/repel diff-2D TFG
  2. `multiconf_bimodal_pr_ensemble_w2` + `XSI_KTA`: virtual Au-tip (`au_tips`) cross-replica W2 bimodal P(r) TFG
  3. `multiconf_bimodal_pr_ensemble_w2` + `DEER`: exact 50/50 Gaussian-mixture W2 on `work_pairs`, audited on 6 `held_pairs`
  4. `chemical_probing_1d_shape` (`RMDB`): ViennaRNA `RNAfold --shape` Deigan 2D TFG, audited on independent held-out DMS!
  5. `chemical_probing_1d_dual_2a3_dms` (`ArchiveII Dual`): 2A3 guide Deigan 2D TFG, audited on strictly held-out DMS!

Hard Geometry & Scientific Red Lines:
  - Strict `<= 2025-06-30` & zero forbidden sources (`SHARC`, `Tb-seq`, `R09`, `MC-BlindTest`, `D_2025H2`, `E=2026`, `Sealed71`, `Lockbox`, `Rfam 15.1`).
  - Hard export geometry gate: `nb_clash_20 == 0 & o3p_bad_152_170 == 0 & chiral_flips == 0` (reports raw post-Hpolish AND optional `physics_repair_v3_pure` fallback transparently!).
  - Exports Stage-2 DDP-ready `.pkl.gz` bioassemblies + `tfg_teacher_manifest.jsonl` + `tfg_unguided_vs_guided_summary.json`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

W6_DIR = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine")
if str(W6_DIR) not in sys.path:
    sys.path.insert(0, str(W6_DIR))

import stage2_bioassembly_io as s2io  # noqa: E402
import eval_flagship_v3_j2 as base_ej2  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import erf  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

import physics_repair_v3_pure as pure_rep  # noqa: E402
from m0_rna_msa_eval import DiffusionTape  # noqa: E402
from v1_0630_tfg_bridge import (  # noqa: E402
    eval_2d_satisfaction_3d,
    kabsch_rmsd,
    m0_tape_to_v3_tape,
    make_2d_ss_term,
    make_w2_bimodal_term,
)
from v3_tfg_core import (  # noqa: E402
    ModalityTerm,
    MultiModalGuide,
    check_fp32_deterministic,
    ensemble_w2_bimodal_pr_loss,
    lock_fp32_deterministic,
    make_loss_force_fn,
    sample_v3_tfg,
)

RNAFOLD_BIN = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/vienna/bin/RNAfold")
WC_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}


# ---------------------------------------------------------------------------
# Modality-Specific Physics & Independent Experimental Validation Helpers
# ---------------------------------------------------------------------------

def gaussian_mixture_quantiles(
    mu_a: float, mu_b: float, sigma: float, n_rep: int, w_a: float = 0.5
) -> np.ndarray:
    """Exact sorted quantiles of `w_a * N(mu_a, sigma^2) + (1-w_a) * N(mu_b, sigma^2)` at (0.5..n-0.5)/n."""
    def _cdf(r: float) -> float:
        za = (r - mu_a) / (sigma * math.sqrt(2.0))
        zb = (r - mu_b) / (sigma * math.sqrt(2.0))
        return w_a * 0.5 * (1.0 + erf(za)) + (1.0 - w_a) * 0.5 * (1.0 + erf(zb))

    lo = min(mu_a, mu_b) - 6.0 * sigma
    hi = max(mu_a, mu_b) + 6.0 * sigma
    qs = []
    for k in range(n_rep):
        p = (k + 0.5) / float(n_rep)
        qs.append(float(brentq(lambda r: _cdf(r) - p, lo, hi, xtol=1e-6)))
    return np.asarray(qs, dtype=np.float32)


def au_tips_kta(x_c1: torch.Tensor, seq1: int = 27, rad: float = 6.7) -> torch.Tensor:
    """Exact virtual Au-nanocrystal centers at the two 3' termini of the XSI KtA duplex (`kt_driver.py`)."""
    def _unit(z: torch.Tensor) -> torch.Tensor:
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _tip(out: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        mid = 0.5 * (out + inner)
        u = _unit(mid[:, :3].mean(1) - mid[:, 4:7].mean(1))
        b = out[:, 0] - mid[:, 0]
        b = _unit(b - (b * u).sum(-1, keepdim=True) * u)
        ang = math.radians(-28.5)
        return mid[:, 0] + 9.6 * u + rad * (math.cos(ang) * b + math.sin(ang) * torch.linalg.cross(u, b))

    a = _tip(x_c1[:, -7:].flip(1), x_c1[:, :7])
    b = _tip(x_c1[:, seq1 - 7 : seq1].flip(1), x_c1[:, seq1 : seq1 + 7])
    return torch.stack((a, b), dim=1)


def make_kta_w2_term(rna_c1_idx: torch.Tensor, target_q: np.ndarray, seq1: int = 27) -> ModalityTerm:
    dev = rna_c1_idx.device
    q_t = torch.tensor(target_q, device=dev, dtype=torch.float32).reshape(-1, 1)
    idx_i = torch.tensor([0], device=dev, dtype=torch.long)
    idx_j = torch.tensor([1], device=dev, dtype=torch.long)

    def _loss(x: torch.Tensor, t: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        tips = au_tips_kta(x[:, rna_c1_idx], seq1=seq1, rad=6.7)
        return ensemble_w2_bimodal_pr_loss(tips, idx_i, idx_j, q_t)

    return ModalityTerm(
        name="xsi_kta_w2_bimodal",
        force_fn=make_loss_force_fn(_loss),
        weight=1.0,
        deadzone_floor=1e-4,
        ensemble=True,
        normalize=True,
    )


def vienna_shape_fold_edges(seq: str, react: Sequence[float]) -> List[Tuple[int, int]]:
    """Run ViennaRNA RNAfold --shape (Deigan m=1.8, b=-0.6) using ONLY 1D SHAPE/2A3 reactivity."""
    assert RNAFOLD_BIN.exists(), f"Missing ViennaRNA binary: {RNAFOLD_BIN}"
    with tempfile.TemporaryDirectory() as td:
        shp_p = Path(td) / "r.shape"
        lines = []
        for i, v in enumerate(react, 1):
            if v is not None and np.isfinite(v):
                lines.append(f"{i}\t{max(0.0, float(v)):.4f}")
        shp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(RNAFOLD_BIN), "--noPS", f"--shape={shp_p}", "--shapeMethod=Dm1.8b-0.6"],
            input=f">q\n{seq}\n",
            text=True,
            capture_output=True,
            check=True,
        )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    db = out_lines[-1].split()[0]
    stack: List[int] = []
    edges: List[Tuple[int, int]] = []
    for i, ch in enumerate(db):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            edges.append((stack.pop(), i))
    return sorted(edges)


def soft_unpaired_3d(c1_xyz: np.ndarray, seq: str) -> np.ndarray:
    L = len(seq)
    pts = np.asarray(c1_xyz, dtype=np.float64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    wc = np.zeros((L, L), dtype=bool)
    for i in range(L):
        for j in range(i + 4, L):
            if (seq[i], seq[j]) in WC_PAIRS:
                wc[i, j] = wc[j, i] = True
    s_hi = 1.0 / (1.0 + np.exp(np.clip((d - 11.6) / 0.55, -40.0, 40.0)))
    s_lo = 1.0 / (1.0 + np.exp(np.clip((9.0 - d) / 0.55, -40.0, 40.0)))
    p_ij = np.where(wc, s_hi * s_lo, 0.0)
    p_pair = 1.0 - np.prod(1.0 - np.clip(p_ij, 0.0, 0.9999), axis=1)
    return 1.0 - p_pair


def eval_1d_probing_3d(c1_xyz: np.ndarray, seq: str, react: Sequence[float], modality: str) -> Dict[str, Optional[float]]:
    L = len(seq)
    pts = np.asarray(c1_xyz, dtype=np.float64)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    paired = np.zeros(L, dtype=bool)
    for i in range(L):
        for j in range(i + 4, L):
            if (seq[i], seq[j]) in WC_PAIRS and 9.0 <= d[i, j] <= 12.2:
                paired[i] = paired[j] = True
    unp_v, par_v = [], []
    u_3d = soft_unpaired_3d(c1_xyz, seq)
    xs, ys = [], []
    for i, val in enumerate(react):
        if val is None or not np.isfinite(val):
            continue
        if modality == "dms" and seq[i] not in ("A", "C"):
            continue
        (par_v if paired[i] else unp_v).append(float(val))
        xs.append(float(u_3d[i]))
        ys.append(float(np.clip(val, -0.5, 3.0)))
    auroc = None
    if len(unp_v) >= 3 and len(par_v) >= 3:
        u = np.asarray(unp_v, dtype=np.float64)
        p = np.asarray(par_v, dtype=np.float64)
        ranks = rankdata(np.concatenate([u, p]))
        auroc = round(float((ranks[: len(u)].sum() - len(u) * (len(u) + 1) / 2.0) / (len(u) * len(p))), 5)
    pr = sr = None
    if len(xs) >= 6:
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        sx, sy = x.std(), y.std()
        if sx > 1e-8 and sy > 1e-8:
            pr = round(float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)), 5)
        sp_r = spearmanr(x, y)
        if np.isfinite(sp_r.statistic):
            sr = round(float(sp_r.statistic), 5)
    return {"auroc": auroc, "pearson": pr, "spearman": sr}


def enforce_hard_geometry_gate_and_pick(
    xyz_batch: np.ndarray,
    topo_pure: Any,
    scores_higher_better: Sequence[float],
    *,
    allow_pure_repair_fallback: bool = True,
) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """Select the highest-scoring conformer passing the hard Hpolish gate (`clash20=0 & o3p_bad=0 & chiral=0`).

    If no raw post-Hpolish conformer passes directly and `allow_pure_repair_fallback=True`,
    runs `physics_repair_v3_pure` on the best conformer and transparently logs BOTH pre- and post-repair audits!
    """
    auds = [s2io.audit_draw_pure_geometry(xyz_batch[b], topo_pure) for b in range(len(xyz_batch))]
    order = sorted(range(len(xyz_batch)), key=lambda i: float(scores_higher_better[i]), reverse=True)
    for idx in order:
        if auds[idx]["passes_hard_gate"]:
            return xyz_batch[idx], idx, {
                "gate_status": "hpolish_direct_pass",
                "selected_idx": idx,
                "post_hpolish_raw_audit": auds[idx],
                "final_export_audit": auds[idx],
                "all_draws_pass_count": sum(1 for a in auds if a["passes_hard_gate"]),
                "all_draws_clash_20_sum": sum(int(a["nb_clash_20"]) for a in auds),
                "all_draws_o3p_bad_145_178_sum": sum(int(a["o3p_bad_145_178"]) for a in auds),
                "all_draws_o3p_bad_152_170_sum": sum(int(a["o3p_bad_152_170"]) for a in auds),
            }

    best_idx = order[0]
    raw_best = xyz_batch[best_idx]
    if allow_pure_repair_fallback:
        rep_batch, _ = pure_rep.repair_coords_v3_pure(raw_best[None, ...], topo_pure, mode="local_uid")
        rep_xyz = rep_batch[0]
        post_aud = s2io.audit_draw_pure_geometry(rep_xyz, topo_pure, ref_xyz_for_chirality=raw_best)
        return rep_xyz, best_idx, {
            "gate_status": "pure_repair_fallback_pass" if post_aud["passes_hard_gate"] else "hard_gate_failed",
            "selected_idx": best_idx,
            "post_hpolish_raw_audit": auds[best_idx],
            "final_export_audit": post_aud,
            "all_draws_pass_count": sum(1 for a in auds if a["passes_hard_gate"]),
            "all_draws_clash_20_sum": sum(int(a["nb_clash_20"]) for a in auds),
            "all_draws_o3p_bad_145_178_sum": sum(int(a["o3p_bad_145_178"]) for a in auds),
        "all_draws_o3p_bad_152_170_sum": sum(int(a["o3p_bad_152_170"]) for a in auds),
        }

    return raw_best, best_idx, {
        "gate_status": "hard_gate_failed",
        "selected_idx": best_idx,
        "post_hpolish_raw_audit": auds[best_idx],
        "final_export_audit": auds[best_idx],
        "all_draws_pass_count": 0,
        "all_draws_clash_20_sum": sum(int(a["nb_clash_20"]) for a in auds),
        "all_draws_o3p_bad_145_178_sum": sum(int(a["o3p_bad_145_178"]) for a in auds),
        "all_draws_o3p_bad_152_170_sum": sum(int(a["o3p_bad_152_170"]) for a in auds),
    }


def eval_w2_numpy(d_mat: np.ndarray, q_mat: np.ndarray) -> float:
    """1D Wasserstein-2 RMS across [B, M] vs target quantiles [B, M]."""
    ds = np.sort(np.asarray(d_mat, dtype=np.float64), axis=0)
    qt = np.asarray(q_mat, dtype=np.float64)
    return round(float(np.sqrt(np.mean((ds - qt) ** 2))), 5)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Strong-Teacher Tier-1 5-Modality TFG Distillation Engine")
    ap.add_argument("--tier1_dir", type=Path, default=s2io.W5_DIR / "tier1_tfg_hints_pack")
    ap.add_argument("--ckpt_path", type=str, default="", help="Stage-1 Flagship_V3 ema_eval.pt, or '' for Raw V1-0630 Step-0")
    ap.add_argument("--rfm_v4_bindings", type=str, default="none")
    ap.add_argument("--hint_ids", type=str, default="", help="Comma-separated hint_ids (empty = shard all)")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--dance_replicas", type=int, default=4, help="Replicas per state for DANCE-MaP (4 or 8)")
    ap.add_argument("--seed_prefix", type=str, default="W6_STAGE2_TFG_TEACHER")
    ap.add_argument("--out_dir", type=Path, default=s2io.W6_DIR / "tfg_teacher_smoke")
    args = ap.parse_args()

    assert 0 <= args.shard_id < args.num_shards
    lock_fp32_deterministic()
    check_fp32_deterministic()
    device = torch.device("cuda:0")

    tier1_idx_path = args.tier1_dir / "tier1_hints_index.jsonl"
    all_hints = [json.loads(ln) for ln in tier1_idx_path.open("r", encoding="utf-8") if ln.strip()]
    by_id = {str(r["hint_id"]): r for r in all_hints}

    # Build quick sequence -> companion DMS lookup for RMDB classic held-out validation
    rmdb_dms_by_seq: Dict[str, Dict[str, Any]] = {}
    for r in all_hints:
        if r.get("modality") == "chemical_probing_1d_dms" and r.get("n_chains") == 1:
            rmdb_dms_by_seq[str(r["seq_sha256"])] = r

    if args.hint_ids.strip():
        wanted = [x.strip() for x in args.hint_ids.split(",") if x.strip()]
        selected = [by_id[hid] for hid in wanted]
    else:
        selected = all_hints[args.shard_id :: args.num_shards]

    print(
        f"[TFG-TEACHER] shard={args.shard_id}/{args.num_shards} n_hints={len(selected)} "
        f"ckpt={args.ckpt_path or 'RAW_V1_0630_STEP0'} cyc={args.n_cycle} step={args.n_step}",
        flush=True,
    )

    ckpt_arg = Path(args.ckpt_path) if args.ckpt_path.strip() else None
    model, cfg, model_meta = base_ej2.build_flagship_j2_model(
        ckpt_path=ckpt_arg,
        device=device,
        use_rfm=True,
        use_rnet2=True,
        prebuild_tbm=True,
        n_cycle=int(args.n_cycle),
        n_sample=4,
        n_step=int(args.n_step),
    )
    cfg.enable_tf32 = False
    lock_fp32_deterministic()
    check_fp32_deterministic()
    rnet2_prov = s2io.Stage2MultiDirRNet2Provider()
    schedule = model.host.inference_noise_scheduler(N_step=int(args.n_step), device=device, dtype=torch.float32)

    out_dir = Path(args.out_dir)
    pkl_dir = out_dir / "bioassemblies"
    npz_dir = out_dir / "tfg_trajectories"
    pkl_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    comparison_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="s2_tfg_infer_") as tmp_dump:
        infer_ds = s2io.build_protenix_infer_dataset(cfg, Path(tmp_dump), use_rna_msa=True)

        for row in selected:
            t0 = time.perf_counter()
            hid = str(row["hint_id"])
            mod = str(row["modality"])
            src = str(row["source_asset_id"])
            rd = str(row["release_or_pub_date"])
            s2io.assert_no_forbidden_source(f"{hid} {src} {mod}", context=hid)
            assert rd <= s2io.GLOBAL_CUTOFF_DATE, f"Cutoff violation on {hid}: {rd}"

            seqs = [str(s).strip().upper().replace("T", "U") for s in row["sequences"]]
            L_total = sum(len(s) for s in seqs)
            assert 30 <= L_total <= 1500, f"Length out of [30, 1500] on {hid}: L={L_total}"

            payload_path = args.tier1_dir / str(row["payload_relpath"])
            payload = np.load(payload_path, allow_pickle=True)
            tpl = dict(row["v3_tfg_core_template"])

            # 1. Build Protenix input_feature_dict + RNet2 S-only + J2 trunk ONCE per target
            ifd_cpu, aa_tpl, ta_tpl, seq_by_entity = s2io.build_rna_ifd_and_bio(
                infer_ds, model.host, hid, seqs, a3m_paths=None
            )
            rnet2_cpu, rnet2_stats = s2io.align_rnet2_for_bio(rnet2_prov, seq_by_entity, aa_tpl, ta_tpl)
            assert rnet2_stats["has_rnet2"] and rnet2_stats["n_valid_tokens"] == L_total, (
                f"RNet2 incomplete on {hid}: {rnet2_stats}"
            )
            cond_2d_cpu = {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False}
            if args.rfm_v4_bindings.strip().lower() not in ("", "none"):
                raise NotImplementedError("RFM-v4 Full bindings adapter activates once H800 4-fold finishes.")

            torch.cuda.reset_peak_memory_stats(device)
            trunk = s2io.run_j2_trunk_and_build_predict(
                model,
                ifd_cpu,
                rnet2_cpu=rnet2_cpu,
                cond_2d_cpu=cond_2d_cpu,
                n_cycle=int(args.n_cycle),
                msa_key=f"{args.seed_prefix}|{hid}|MSA",
                device=device,
                enable_tbm=False,
            )
            topo = trunk["topo"]
            topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(aa_tpl)
            c1_idx = topo.rna_c1.detach().cpu().numpy()
            n_atoms = int(len(aa_tpl))

            def _make_v3_tape(B: int, tag: str) -> Dict[str, torch.Tensor]:
                m0_t = DiffusionTape(B, n_atoms, int(args.n_step), f"{args.seed_prefix}|{hid}|{tag}")
                return m0_tape_to_v3_tape(m0_t, schedule, device)

            # -----------------------------------------------------------------
            # Modality 1: DANCE-MaP Multi-Conformer Competitive Diff-2D TFG
            # -----------------------------------------------------------------
            if mod == "chemical_probing_multiconf_diff2d":
                B = int(args.dance_replicas)
                edges_arr = np.asarray(payload[tpl.get("edge_key", "direct_diff_edges")], dtype=np.float32)
                s0_tgt = [(int(r[0]), int(r[1])) for r in edges_arr if float(r[2]) > 0.0]
                s0_w = [abs(float(r[2])) for r in edges_arr if float(r[2]) > 0.0]
                s1_tgt = [(int(r[0]), int(r[1])) for r in edges_arr if float(r[3]) > 0.0]
                s1_w = [abs(float(r[3])) for r in edges_arr if float(r[3]) > 0.0]

                v3_tape = _make_v3_tape(B, "DANCE")
                # Unguided baseline on exact same tape
                xyz_u, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="U", guide=None, hpolish=False)
                u_np = xyz_u.numpy()

                # State-0 TFG + Hpolish
                term_s0 = make_2d_ss_term(
                    topo.rna_c1, s0_tgt, competitor_edges=s1_tgt, weights=s0_w,
                    excl_boost=1.8, repel_strength=0.30, name="dance_state0",
                )
                guide_s0 = MultiModalGuide(
                    topo, [term_s0],
                    budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]),
                    mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]),
                    t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]),
                )
                xyz_s0, info_s0 = sample_v3_tfg(
                    trunk["predict"], v3_tape, mode="guided", guide=guide_s0,
                    hpolish=True, hpolish_rna_only=True, guide_stride=int(tpl["guide_stride"]),
                )
                s0_np = xyz_s0.numpy()

                # State-1 TFG + Hpolish
                term_s1 = make_2d_ss_term(
                    topo.rna_c1, s1_tgt, competitor_edges=s0_tgt, weights=s1_w,
                    excl_boost=1.8, repel_strength=0.30, name="dance_state1",
                )
                guide_s1 = MultiModalGuide(
                    topo, [term_s1],
                    budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]),
                    mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]),
                    t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]),
                )
                xyz_s1, info_s1 = sample_v3_tfg(
                    trunk["predict"], v3_tape, mode="guided", guide=guide_s1,
                    hpolish=True, hpolish_rna_only=True, guide_stride=int(tpl["guide_stride"]),
                )
                s1_np = xyz_s1.numpy()

                u_s0_sat = eval_2d_satisfaction_3d(u_np, c1_idx, s0_tgt)
                u_s1_sat = eval_2d_satisfaction_3d(u_np, c1_idx, s1_tgt)
                g0_s0_sat = eval_2d_satisfaction_3d(s0_np, c1_idx, s0_tgt)
                g0_s1_sat = eval_2d_satisfaction_3d(s0_np, c1_idx, s1_tgt)
                g1_s0_sat = eval_2d_satisfaction_3d(s1_np, c1_idx, s0_tgt)
                g1_s1_sat = eval_2d_satisfaction_3d(s1_np, c1_idx, s1_tgt)

                # Score per conformer = own-state sat - competitor-state sat
                s0_scores = [a - b for a, b in zip(g0_s0_sat["sat_frac_per_sample"], g0_s1_sat["sat_frac_per_sample"])]
                s1_scores = [a - b for a, b in zip(g1_s1_sat["sat_frac_per_sample"], g1_s0_sat["sat_frac_per_sample"])]
                pick_s0, idx_s0, gate_s0 = enforce_hard_geometry_gate_and_pick(s0_np, topo_pure, s0_scores)
                pick_s1, idx_s1, gate_s1 = enforce_hard_geometry_gate_and_pick(s1_np, topo_pure, s1_scores)
                inter_state_rmsd = round(float(kabsch_rmsd(pick_s0[c1_idx], pick_s1[c1_idx])), 4)

                base_ej2._atomic_save_npz(npz_dir / f"{hid}_U_S0_S1.npz", u_coords=u_np, s0_coords=s0_np, s1_coords=s1_np)
                fit_comp = {
                    "hint_id": hid,
                    "modality": mod,
                    "length": L_total,
                    "n_replicas": B,
                    "unguided": {"state0_sat_mean": u_s0_sat["sat_frac_mean"], "state1_sat_mean": u_s1_sat["sat_frac_mean"]},
                    "tfg_state0": {
                        "state0_sat_mean": g0_s0_sat["sat_frac_mean"],
                        "state1_sat_mean": g0_s1_sat["sat_frac_mean"],
                        "margin_s0_minus_s1": round(g0_s0_sat["sat_frac_mean"] - g0_s1_sat["sat_frac_mean"], 4),
                        "gate": gate_s0,
                    },
                    "tfg_state1": {
                        "state0_sat_mean": g1_s0_sat["sat_frac_mean"],
                        "state1_sat_mean": g1_s1_sat["sat_frac_mean"],
                        "margin_s1_minus_s0": round(g1_s1_sat["sat_frac_mean"] - g1_s0_sat["sat_frac_mean"], 4),
                        "gate": gate_s1,
                    },
                    "exported_state0_vs_state1_c1_rmsd_A": inter_state_rmsd,
                }
                exports = [
                    ("state0", pick_s0, gate_s0, {"state_margin": round(s0_scores[idx_s0], 4)}),
                    ("state1", pick_s1, gate_s1, {"state_margin": round(s1_scores[idx_s1], 4)}),
                ]

            # -----------------------------------------------------------------
            # Modality 2 & 3: Bimodal Ensemble-W2 TFG (XSI KtA & DEER 5E54/5SWE)
            # -----------------------------------------------------------------
            elif mod == "multiconf_bimodal_pr_ensemble_w2":
                B = int(tpl.get("batch_replicas", 8))
                v3_tape = _make_v3_tape(B, "W2")
                xyz_u, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="U", guide=None, hpolish=False)
                u_np = xyz_u.numpy()

                if "XSI_KTA" in hid.upper():
                    q_bimodal = np.asarray(payload["target_quantiles_bimodal"], dtype=np.float32).reshape(B, 1)
                    seq1_len = len(seqs[0])
                    term = make_kta_w2_term(topo.rna_c1, q_bimodal, seq1=seq1_len)
                    guide = MultiModalGuide(
                        topo, [term],
                        budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]),
                        mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]),
                        t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]),
                    )
                    xyz_g, info_g = sample_v3_tfg(
                        trunk["predict"], v3_tape, mode="guided", guide=guide,
                        hpolish=True, hpolish_rna_only=True, guide_stride=int(tpl["guide_stride"]),
                    )
                    g_np = xyz_g.numpy()

                    def _kta_dists(arr_np: np.ndarray) -> np.ndarray:
                        t_c1 = torch.from_numpy(arr_np[:, c1_idx, :]).float()
                        tips = au_tips_kta(t_c1, seq1=seq1_len, rad=6.7)
                        return (tips[:, 0] - tips[:, 1]).norm(dim=-1).numpy()

                    d_u = _kta_dists(u_np)
                    d_g = _kta_dists(g_np)
                    w2_u = eval_w2_numpy(d_u[:, None], q_bimodal)
                    w2_g = eval_w2_numpy(d_g[:, None], q_bimodal)

                    # Split replicas into low-mode (bottom half) and high-mode (top half)
                    order_g = np.argsort(d_g)
                    low_ids, high_ids = order_g[: B // 2], order_g[B // 2 :]
                    low_scores = [-abs(float(d_g[i]) - float(np.median(q_bimodal[: B // 2]))) for i in low_ids]
                    high_scores = [-abs(float(d_g[i]) - float(np.median(q_bimodal[B // 2 :]))) for i in high_ids]
                    pick_lo, lo_local, gate_lo = enforce_hard_geometry_gate_and_pick(g_np[low_ids], topo_pure, low_scores)
                    pick_hi, hi_local, gate_hi = enforce_hard_geometry_gate_and_pick(g_np[high_ids], topo_pure, high_scores)
                    d_pick_lo = float(_kta_dists(pick_lo[None, ...])[0])
                    d_pick_hi = float(_kta_dists(pick_hi[None, ...])[0])

                    base_ej2._atomic_save_npz(npz_dir / f"{hid}_U_G.npz", u_coords=u_np, g_coords=g_np, d_u=d_u, d_g=d_g)
                    fit_comp = {
                        "hint_id": hid,
                        "modality": f"{mod}::XSI_KTA",
                        "length": L_total,
                        "n_replicas": B,
                        "unguided": {
                            "w2_bimodal_A": w2_u,
                            "d_sorted_A": [round(float(x), 2) for x in sorted(d_u.tolist())],
                            "low4_mean_A": round(float(np.sort(d_u)[: B // 2].mean()), 2),
                            "high4_mean_A": round(float(np.sort(d_u)[B // 2 :].mean()), 2),
                            "mode_gap_A": round(float(np.sort(d_u)[B // 2 :].mean() - np.sort(d_u)[: B // 2].mean()), 2),
                        },
                        "tfg_guided": {
                            "w2_bimodal_A": w2_g,
                            "w2_delta_A": round(w2_g - w2_u, 5),
                            "d_sorted_A": [round(float(x), 2) for x in sorted(d_g.tolist())],
                            "low4_mean_A": round(float(np.sort(d_g)[: B // 2].mean()), 2),
                            "high4_mean_A": round(float(np.sort(d_g)[B // 2 :].mean()), 2),
                            "mode_gap_A": round(float(np.sort(d_g)[B // 2 :].mean() - np.sort(d_g)[: B // 2].mean()), 2),
                            "gate_low_mode": gate_lo,
                            "gate_high_mode": gate_hi,
                        },
                        "exported_low_vs_high_c1_rmsd_A": round(float(kabsch_rmsd(pick_lo[c1_idx], pick_hi[c1_idx])), 4),
                    }
                    exports = [
                        ("low_mode", pick_lo, gate_lo, {"au_tip_dist_A": round(d_pick_lo, 2)}),
                        ("high_mode", pick_hi, gate_hi, {"au_tip_dist_A": round(d_pick_hi, 2)}),
                    ]

                else:
                    # DEER 5E54/5SWE Bimodal (50/50 exact Gaussian-mixture quantiles on work_pairs; audited on 6 held_pairs!)
                    work_pairs = np.asarray(payload["work_pairs"], dtype=np.int64)
                    held_pairs = np.asarray(payload["held_pairs"], dtype=np.int64)
                    w_da = np.asarray(payload["work_dist_A"], dtype=np.float64)
                    w_db = np.asarray(payload["work_dist_B"], dtype=np.float64)
                    h_da = np.asarray(payload["held_dist_A"], dtype=np.float64)
                    h_db = np.asarray(payload["held_dist_B"], dtype=np.float64)
                    sigma_a = float(np.asarray(payload["sigma_a"]).ravel()[0])

                    q_work = np.stack(
                        [gaussian_mixture_quantiles(w_da[m], w_db[m], sigma_a, B, w_a=0.5) for m in range(len(work_pairs))],
                        axis=1,
                    )
                    q_held = np.stack(
                        [gaussian_mixture_quantiles(h_da[m], h_db[m], sigma_a, B, w_a=0.5) for m in range(len(held_pairs))],
                        axis=1,
                    )

                    term = make_w2_bimodal_term(topo.rna_c1, work_pairs.tolist(), q_work, deadzone_floor=1e-4, name="deer_w2_50_50")
                    guide = MultiModalGuide(
                        topo, [term],
                        budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]),
                        mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]),
                        t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]),
                    )
                    xyz_g, info_g = sample_v3_tfg(
                        trunk["predict"], v3_tape, mode="guided", guide=guide,
                        hpolish=True, hpolish_rna_only=True, guide_stride=int(tpl["guide_stride"]),
                    )
                    g_np = xyz_g.numpy()

                    def _pair_dists(arr_np: np.ndarray, pairs_ij: np.ndarray) -> np.ndarray:
                        ci = c1_idx[pairs_ij[:, 0]]
                        cj = c1_idx[pairs_ij[:, 1]]
                        return np.linalg.norm(arr_np[:, ci, :] - arr_np[:, cj, :], axis=-1)

                    dw_u, dw_g = _pair_dists(u_np, work_pairs), _pair_dists(g_np, work_pairs)
                    dh_u, dh_g = _pair_dists(u_np, held_pairs), _pair_dists(g_np, held_pairs)
                    w2_work_u, w2_work_g = eval_w2_numpy(dw_u, q_work), eval_w2_numpy(dw_g, q_work)
                    w2_held_u, w2_held_g = eval_w2_numpy(dh_u, q_held), eval_w2_numpy(dh_g, q_held)

                    # Assign each guided replica to Mode A (closer to w_da) vs Mode B (closer to w_db)
                    err_a = np.linalg.norm(dw_g - w_da[None, :], axis=-1)
                    err_b = np.linalg.norm(dw_g - w_db[None, :], axis=-1)
                    pick_a, idx_a, gate_a = enforce_hard_geometry_gate_and_pick(g_np, topo_pure, (-err_a).tolist())
                    pick_b, idx_b, gate_b = enforce_hard_geometry_gate_and_pick(g_np, topo_pure, (-err_b).tolist())
                    mode_ab_rmsd = round(float(kabsch_rmsd(pick_a[c1_idx], pick_b[c1_idx])), 4)

                    base_ej2._atomic_save_npz(npz_dir / f"{hid}_U_G.npz", u_coords=u_np, g_coords=g_np, dw_u=dw_u, dw_g=dw_g, dh_u=dh_u, dh_g=dh_g)
                    fit_comp = {
                        "hint_id": hid,
                        "modality": f"{mod}::DEER_5E54_5SWE",
                        "length": L_total,
                        "n_replicas": B,
                        "unguided": {
                            "work_3pair_w2_A": w2_work_u,
                            "held_6pair_w2_A": w2_held_u,
                            "work_pair0_std_A": round(float(dw_u[:, 0].std()), 3),
                        },
                        "tfg_guided": {
                            "work_3pair_w2_A": w2_work_g,
                            "work_w2_delta_A": round(w2_work_g - w2_work_u, 5),
                            "held_6pair_w2_A": w2_held_g,
                            "held_w2_delta_A": round(w2_held_g - w2_held_u, 5),
                            "work_pair0_std_A": round(float(dw_g[:, 0].std()), 3),
                            "n_closer_modeA": int((err_a < err_b).sum()),
                            "n_closer_modeB": int((err_b <= err_a).sum()),
                            "gate_modeA": gate_a,
                            "gate_modeB": gate_b,
                        },
                        "exported_modeA_vs_modeB_c1_rmsd_A": mode_ab_rmsd,
                    }
                    exports = [
                        ("modeA_5e54", pick_a, gate_a, {"work_err_modeA_A": round(float(err_a[idx_a]), 3)}),
                        ("modeB_5swe", pick_b, gate_b, {"work_err_modeB_A": round(float(err_b[idx_b]), 3)}),
                    ]

            # -----------------------------------------------------------------
            # Modality 4 & 5: 1D Chemical Probing (RMDB SHAPE & ArchiveII 2A3+DMS)
            # -----------------------------------------------------------------
            elif mod in ("chemical_probing_1d_shape", "chemical_probing_1d_dual_2a3_dms", "chemical_probing_1d_dms"):
                B = int(tpl.get("batch_replicas", 4))
                seq0 = seqs[0]
                if mod == "chemical_probing_1d_dual_2a3_dms":
                    guide_react = np.asarray(payload[tpl.get("guide_key", "guide_shape_2a3")], dtype=np.float32)
                    holdout_dms = np.asarray(payload[tpl.get("holdout_key", "holdout_dms")], dtype=np.float32)
                    holdout_src = "in_payload_holdout_dms"
                else:
                    guide_react = np.asarray(payload[tpl.get("reactivity_key", "react_norm")], dtype=np.float32)
                    comp = rmdb_dms_by_seq.get(str(row["seq_sha256"]))
                    if comp is not None and mod == "chemical_probing_1d_shape":
                        comp_npz = np.load(args.tier1_dir / str(comp["payload_relpath"]), allow_pickle=True)
                        holdout_dms = np.asarray(comp_npz["react_norm"], dtype=np.float32)
                        holdout_src = str(comp["hint_id"])
                    else:
                        holdout_dms = None
                        holdout_src = "none"

                ref_pairs = (
                    [(int(u), int(v)) for u, v in payload["ref_pairs_0based"].tolist()]
                    if "ref_pairs_0based" in payload.files
                    else []
                )
                shape_edges = vienna_shape_fold_edges(seq0, guide_react.tolist())

                v3_tape = _make_v3_tape(B, "PROB1D")
                xyz_u, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="U", guide=None, hpolish=False)
                u_np = xyz_u.numpy()

                term_2d = make_2d_ss_term(topo.rna_c1, shape_edges, name="soft_deigan_2d")
                guide = MultiModalGuide(
                    topo, [term_2d],
                    budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]),
                    mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]),
                    t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]),
                )
                xyz_g, info_g = sample_v3_tfg(
                    trunk["predict"], v3_tape, mode="guided", guide=guide,
                    hpolish=True, hpolish_rna_only=True, guide_stride=int(tpl["guide_stride"]),
                )
                g_np = xyz_g.numpy()

                u_shp_sat = eval_2d_satisfaction_3d(u_np, c1_idx, shape_edges)
                g_shp_sat = eval_2d_satisfaction_3d(g_np, c1_idx, shape_edges)
                u_ref_sat = eval_2d_satisfaction_3d(u_np, c1_idx, ref_pairs) if ref_pairs else {"sat_frac_mean": None}
                g_ref_sat = eval_2d_satisfaction_3d(g_np, c1_idx, ref_pairs) if ref_pairs else {"sat_frac_mean": None}

                def _mean_dms(arr_np: np.ndarray) -> Dict[str, Optional[float]]:
                    if holdout_dms is None:
                        return {"auroc": None, "pearson": None, "spearman": None}
                    ms = [eval_1d_probing_3d(arr_np[b, c1_idx, :], seq0, holdout_dms.tolist(), "dms") for b in range(len(arr_np))]
                    out_m = {}
                    for k in ("auroc", "pearson", "spearman"):
                        vs = [m[k] for m in ms if m[k] is not None]
                        out_m[k] = round(float(np.mean(vs)), 5) if vs else None
                    return out_m

                u_dms = _mean_dms(u_np)
                g_dms = _mean_dms(g_np)

                # Rank guided conformers strictly by guide-observable SHAPE 2D satisfaction (NEVER peek at held-out DMS!)
                pick_g, idx_g, gate_g = enforce_hard_geometry_gate_and_pick(
                    g_np, topo_pure, g_shp_sat["sat_frac_per_sample"]
                )
                pick_dms = (
                    eval_1d_probing_3d(pick_g[c1_idx], seq0, holdout_dms.tolist(), "dms")
                    if holdout_dms is not None
                    else {"auroc": None, "pearson": None, "spearman": None}
                )

                base_ej2._atomic_save_npz(npz_dir / f"{hid}_U_G.npz", u_coords=u_np, g_coords=g_np)
                fit_comp = {
                    "hint_id": hid,
                    "modality": mod,
                    "length": L_total,
                    "n_replicas": B,
                    "n_shape_deigan_edges": len(shape_edges),
                    "holdout_dms_source": holdout_src,
                    "unguided": {
                        "shape_2d_sat_mean": u_shp_sat["sat_frac_mean"],
                        "ref_2d_sat_mean": u_ref_sat["sat_frac_mean"],
                        "heldout_dms": u_dms,
                    },
                    "tfg_guided": {
                        "shape_2d_sat_mean": g_shp_sat["sat_frac_mean"],
                        "shape_2d_sat_delta": round(g_shp_sat["sat_frac_mean"] - u_shp_sat["sat_frac_mean"], 4),
                        "ref_2d_sat_mean": g_ref_sat["sat_frac_mean"],
                        "heldout_dms": g_dms,
                        "heldout_dms_auroc_delta": (
                            round(g_dms["auroc"] - u_dms["auroc"], 5)
                            if (g_dms["auroc"] is not None and u_dms["auroc"] is not None)
                            else None
                        ),
                        "selected_export_heldout_dms": pick_dms,
                        "gate": gate_g,
                    },
                }
                exports = [
                    ("guided_top1", pick_g, gate_g, {"shape_2d_sat": g_shp_sat["sat_frac_per_sample"][idx_g]}),
                ]
            else:
                raise ValueError(f"Unsupported Tier-1 modality: {mod} ({hid})")

            peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            elapsed_s = round(time.perf_counter() - t0, 2)
            fit_comp["peak_vram_gib"] = peak_gib
            fit_comp["elapsed_s"] = elapsed_s
            comparison_rows.append(fit_comp)

            # Export every conformer as Stage-2 DDP-ready .pkl.gz
            safe_slug = "".join(c if c.isalnum() else "_" for c in hid.lower()).strip("_")[:48]
            for conf_tag, xyz_exp, gate_info, extra_meta in exports:
                assert gate_info["final_export_audit"]["passes_hard_gate"], (
                    f"Hard Hpolish geometry gate FAILED on {hid}/{conf_tag}: {gate_info}"
                )
                distill_pdb_id = f"tfg_{safe_slug}_{conf_tag}"
                distill_meta = {
                    "distill_track": "tier1_wetlab_tfg_teacher",
                    "hint_id": hid,
                    "source_asset_id": src,
                    "modality": mod,
                    "conformer_tag": conf_tag,
                    "teacher_model": model_meta,
                    "rfm_v4_bindings": args.rfm_v4_bindings,
                    "gate_info": gate_info,
                    **extra_meta,
                }
                pkl_p, pkl_sha = s2io.export_distill_bioassembly_pkl_gz(
                    pkl_dir / f"{distill_pdb_id}.pkl.gz",
                    pdb_id=distill_pdb_id,
                    seq_by_entity=seq_by_entity,
                    atom_array_template=aa_tpl,
                    token_array_template=ta_tpl,
                    xyz_coords_f32=xyz_exp,
                    distill_meta=distill_meta,
                    release_date=s2io.GLOBAL_CUTOFF_DATE,
                )
                manifest_rows.append({
                    "pdb_id": distill_pdb_id,
                    "domain": "RNA",
                    "release_date": s2io.GLOBAL_CUTOFF_DATE,
                    "hint_id": hid,
                    "modality": mod,
                    "conformer_tag": conf_tag,
                    "n_chains": len(seqs),
                    "length": L_total,
                    "n_atoms": n_atoms,
                    "rnet2_stats": rnet2_stats,
                    "bioassembly_pkl": str(pkl_p),
                    "bioassembly_pkl_sha256": pkl_sha,
                    "gate_status": gate_info["gate_status"],
                    "final_export_audit": gate_info["final_export_audit"],
                    "extra_meta": extra_meta,
                })

            del trunk
            torch.cuda.empty_cache()
            print(
                f"[TFG-TEACHER] {hid} ({mod} L={L_total}) exported={len(exports)} "
                f"vram={peak_gib:.2f}GiB {elapsed_s:.1f}s",
                flush=True,
            )

    manifest_path = out_dir / "tfg_teacher_manifest.jsonl"
    manifest_sha = s2io.atomic_write_jsonl(manifest_path, manifest_rows)
    comp_path = out_dir / "tfg_unguided_vs_guided_summary.json"
    comp_sha = s2io.atomic_write_json(comp_path, {
        "engine": "generate_stage2_tfg_teacher_v1",
        "model_meta": model_meta,
        "rfm_v4_bindings": args.rfm_v4_bindings,
        "n_hints": len(comparison_rows),
        "n_exported_conformers": len(manifest_rows),
        "manifest_jsonl": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "comparisons": comparison_rows,
    })
    print(
        f"[TFG-TEACHER DONE] {len(comparison_rows)} hints -> {len(manifest_rows)} conformers "
        f"| manifest={manifest_sha[:16]} | summary={comp_sha[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
