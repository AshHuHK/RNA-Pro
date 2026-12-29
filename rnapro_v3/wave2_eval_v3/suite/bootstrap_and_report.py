"""`inner_val_v3_comp_id`-Clustered Paired Bootstrap (`B=2000`), Stratified Slices & Chinese Markdown Decision Report."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts_and_gates import CLASH_THRESHOLD, INFORMATIVE_ABS_MIN

METRIC_SPECS: Tuple[Tuple[str, bool], ...] = (
    # (metric_key, higher_is_better)
    ("rna_lddt", True),
    ("c1_lddt", True),
    ("complex_lddt", True),
    ("iface_lddt", True),
    ("rna_tm_score", True),
    ("clash_lt2_per_atom", False),
    ("clash_gt_0005", False),
    ("o3p_covalent_bad_frac", False),
    ("rg_ratio", True),
    ("regret_rna_lddt", False),
    ("pairAcc_301_rna_lddt", True),
)


def summarize_target_draws(draws: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Top-1, Mean-S, Oracle-S, Regret, and pairAcc_301 for one target's candidate pool."""
    assert len(draws) >= 1
    rks = [float(d["ranking_score"]) for d in draws]
    assert all(np.isfinite(x) for x in rks), f"Non-finite ranking_score in summarize_target_draws: {rks}"
    top1_idx = max(range(len(rks)), key=rks.__getitem__)
    top1_d = draws[top1_idx]

    def _vals(key: str) -> List[float]:
        return [float(d[key]) for d in draws if d.get(key) is not None and np.isfinite(d[key])]

    top1_out: Dict[str, Optional[float]] = {}
    mean_out: Dict[str, Optional[float]] = {}
    oracle_out: Dict[str, Optional[float]] = {}

    for key, hib in (
        ("rna_lddt", True),
        ("c1_lddt", True),
        ("complex_lddt", True),
        ("iface_lddt", True),
        ("rna_tm_score", True),
        ("clash_lt2_per_atom", False),
        ("o3p_covalent_bad_frac", False),
        ("rg_ratio", True),
    ):
        v1 = top1_d.get(key)
        top1_out[key] = float(v1) if (v1 is not None and np.isfinite(v1)) else None
        vs = _vals(key)
        mean_out[key] = float(np.mean(vs)) if vs else None
        if not vs:
            oracle_out[key] = None
        elif key == "rg_ratio":
            # Closest to 1.0
            oracle_out[key] = float(min(vs, key=lambda x: abs(x - 1.0)))
        else:
            oracle_out[key] = float(max(vs) if hib else min(vs))

    c1 = top1_out["clash_lt2_per_atom"]
    top1_out["clash_gt_0005"] = float(c1 > CLASH_THRESHOLD) if c1 is not None else None
    c_all = _vals("clash_lt2_per_atom")
    mean_out["clash_gt_0005"] = float(np.mean([float(x > CLASH_THRESHOLD) for x in c_all])) if c_all else None
    oracle_out["clash_gt_0005"] = float(min(float(x > CLASH_THRESHOLD) for x in c_all)) if c_all else None

    # Regret & pairAcc_301 on RNA lDDT (primary)
    if oracle_out["rna_lddt"] is not None and top1_out["rna_lddt"] is not None:
        top1_out["regret_rna_lddt"] = float(oracle_out["rna_lddt"] - top1_out["rna_lddt"])
    else:
        top1_out["regret_rna_lddt"] = None
    mean_out["regret_rna_lddt"] = None
    oracle_out["regret_rna_lddt"] = 0.0 if oracle_out["rna_lddt"] is not None else None

    n_inf = 0
    n_cor = 0.0
    for i in range(len(draws)):
        ui = draws[i].get("rna_lddt")
        if ui is None or not np.isfinite(ui):
            continue
        for j in range(i + 1, len(draws)):
            uj = draws[j].get("rna_lddt")
            if uj is None or not np.isfinite(uj):
                continue
            du = float(ui - uj)
            if abs(du) < INFORMATIVE_ABS_MIN:
                continue
            n_inf += 1
            ds = rks[i] - rks[j]
            if abs(ds) <= 1e-15:
                n_cor += 0.5
            elif (du > 0 and ds > 0) or (du < 0 and ds < 0):
                n_cor += 1.0
    top1_out["pairAcc_301_rna_lddt"] = float(n_cor / n_inf) if n_inf > 0 else None
    mean_out["pairAcc_301_rna_lddt"] = top1_out["pairAcc_301_rna_lddt"]
    oracle_out["pairAcc_301_rna_lddt"] = 1.0 if n_inf > 0 else None

    return {
        "top1_idx": top1_idx,
        "n_draws": len(draws),
        "n_inf_pairs": n_inf,
        "top1": top1_out,
        "mean": mean_out,
        "oracle": oracle_out,
    }


def _aggregate_arm_slice(
    target_rows: List[Dict[str, Any]],
    arm_summaries: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_targets": len(target_rows),
        "n_components": len({r["inner_val_v3_comp_id"] for r in target_rows}),
    }
    for mode in ("top1", "mean", "oracle"):
        m_dict: Dict[str, Optional[float]] = {}
        for mk, _ in METRIC_SPECS:
            vals = [
                float(arm_summaries[r["pdb_id"]][mode][mk])
                for r in target_rows
                if arm_summaries[r["pdb_id"]][mode].get(mk) is not None
            ]
            m_dict[mk] = round(float(np.mean(vals)), 5) if vals else None
        out[mode] = m_dict
    return out


def paired_cluster_bootstrap(
    target_rows: List[Dict[str, Any]],
    sum_a: Dict[str, Dict[str, Any]],
    sum_b: Dict[str, Dict[str, Any]],
    *,
    mode: str = "top1",
    metric_keys: Sequence[str] = (
        "rna_lddt",
        "c1_lddt",
        "complex_lddt",
        "iface_lddt",
        "rna_tm_score",
        "clash_lt2_per_atom",
        "clash_gt_0005",
        "o3p_covalent_bad_frac",
        "regret_rna_lddt",
        "pairAcc_301_rna_lddt",
    ),
    B: int = 2000,
    seed: int = 250630,
) -> Dict[str, Any]:
    """Paired cluster bootstrap over `inner_val_v3_comp_id` clusters (`B=2000`, deterministic seed)."""
    by_comp: Dict[str, List[str]] = defaultdict(list)
    for r in target_rows:
        by_comp[str(r["inner_val_v3_comp_id"])].append(r["pdb_id"])
    comp_ids = sorted(by_comp.keys())
    n_c = len(comp_ids)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_c, size=(B, n_c)) if n_c > 0 else np.zeros((B, 0), dtype=np.int64)

    res: Dict[str, Any] = {
        "B": int(B),
        "seed": int(seed),
        "n_targets": len(target_rows),
        "n_components": n_c,
        "mode": mode,
        "metrics": {},
    }

    for mk in metric_keys:
        # Per-cluster paired vectors (target-level lists + cluster means)
        c_va: List[List[float]] = []
        c_vb: List[List[float]] = []
        c_ma: List[float] = []
        c_mb: List[float] = []
        all_a: List[float] = []
        all_b: List[float] = []
        for cid in comp_ids:
            la, lb = [], []
            for p in by_comp[cid]:
                va = sum_a[p][mode].get(mk)
                vb = sum_b[p][mode].get(mk)
                if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                    la.append(float(va))
                    lb.append(float(vb))
            if la:
                c_va.append(la)
                c_vb.append(lb)
                c_ma.append(float(np.mean(la)))
                c_mb.append(float(np.mean(lb)))
                all_a.extend(la)
                all_b.extend(lb)

        n_active_c = len(c_ma)
        if n_active_c == 0:
            res["metrics"][mk] = None
            continue

        # Target-pooled within resampled clusters + equal-cluster-weighted bootstrap
        # Re-draw indices cleanly over active clusters if subset (e.g. iface_lddt on RNP/MIXED only)
        if n_active_c == n_c:
            idx_mat = boot_idx
        else:
            idx_mat = np.random.default_rng(seed + abs(hash(mk)) % 10000).integers(0, n_active_c, size=(B, n_active_c))

        c_sum_d = np.asarray([sum(b - a for a, b in zip(la, lb)) for la, lb in zip(c_va, c_vb)], dtype=np.float64)
        c_cnt = np.asarray([len(la) for la in c_va], dtype=np.float64)
        c_mean_d = np.asarray([mb - ma for ma, mb in zip(c_ma, c_mb)], dtype=np.float64)

        boot_pooled = np.sum(c_sum_d[idx_mat], axis=1) / np.sum(c_cnt[idx_mat], axis=1)
        boot_cluster_eq = np.mean(c_mean_d[idx_mat], axis=1)

        point_a = float(np.mean(all_a))
        point_b = float(np.mean(all_b))
        point_delta = point_b - point_a
        lo_p, hi_p = np.percentile(boot_pooled, [2.5, 97.5])
        lo_c, hi_c = np.percentile(boot_cluster_eq, [2.5, 97.5])

        wins = int(np.sum(c_mean_d > 1e-12))
        losses = int(np.sum(c_mean_d < -1e-12))
        ties = int(n_active_c - wins - losses)

        res["metrics"][mk] = {
            "n_targets_paired": len(all_a),
            "n_clusters_paired": n_active_c,
            "mean_A": round(point_a, 5),
            "mean_B": round(point_b, 5),
            "delta_B_minus_A": round(point_delta, 5),
            "ci95_pooled": [round(float(lo_p), 5), round(float(hi_p), 5)],
            "lcb95_pooled": round(float(lo_p), 5),
            "p_boot_B_gt_A": round(float(np.mean(boot_pooled > 0.0)), 4),
            "cluster_eq_delta": round(float(np.mean(c_mean_d)), 5),
            "ci95_cluster_eq": [round(float(lo_c), 5), round(float(hi_c), 5)],
            "cluster_win_tie_loss": [wins, ties, losses],
        }
    return res


def build_all_slices(panel_rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    slices: Dict[str, List[Dict[str, Any]]] = {"ALL": list(panel_rows)}
    for dom in ("RNA", "RNP", "MIXED"):
        slices[f"domain:{dom}"] = [r for r in panel_rows if r["slices"]["domain"] == dom]
    for lb in ("L_le_384", "L_385_1024", "L_gt_1024"):
        slices[f"len:{lb}"] = [r for r in panel_rows if r["slices"]["length"] == lb]
    for rn in ("rnet2_hit", "rnet2_miss"):
        slices[f"rnet2:{rn}"] = [r for r in panel_rows if r["slices"]["rnet2"] == rn]
    for rm in ("rfm_mc", "rfm_sc", "rfm_off"):
        slices[f"rfm:{rm}"] = [r for r in panel_rows if r["slices"]["rfm_mode"] == rm]
    for nm in ("short_nmr_rna", "regular_rna"):
        slices[f"rna_type:{nm}"] = [r for r in panel_rows if r["slices"]["nmr_rna"] == nm]
    return slices


def render_chinese_markdown_report(report: Dict[str, Any]) -> str:
    arms = report["arm_order"]
    lines: List[str] = [
        "# Wave-2 四臂 `f0_dev_screen (99)` 统一审计与配对 Bootstrap 决胜报告",
        "",
        f"- **评测基准**：`f0_dev_screen.jsonl`（`{report['panel_meta']['n_targets']}` 靶 / `{report['panel_meta']['n_components']}` 个 `inner_val_v3_comp_id` 独立超分量，SHA `{report['panel_meta']['manifest_sha256'][:16]}...`）",
        f"- **前缀采样数**：`S = {report['prefix_draws']}` · **Bootstrap 次数**：`B = {report['bootstrap_B']}`（按 `inner_val_v3_comp_id` 整簇配对重采样，固定种子 `{report['bootstrap_seed']}`）",
        f"- **1,692 模板禁令 SHA**：`{report['ban_1692_sha256'][:16]}...`",
        "",
        "## 一、硬门自动审计（Hard Gate Audit）",
        "| 臂名 | 门控通过 | 靶数分母 | NaN/Inf | 模板越界 | 路径越界 | 日期越界 | 禁区触碰 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        g = report["hard_gates"][arm]
        lines.append(
            f"| `{arm}` | **{'PASS' if g['gate_pass'] else 'FAIL'}** | `{g['denominator_found']}/{g['denominator_expected']}` | "
            f"`{g['n_nan_inf_hits']}` | `{g['n_template_violations']}` | `{g['n_protenix_path_violations']}` | "
            f"`{g['n_date_violations']}` | `{g['n_forbidden_split_hits']}` |"
        )

    lines.extend([
        "",
        "## 二、全量 `ALL (99)` 核心成绩单（Top-1 / Mean / Oracle）",
        "| 臂名 | Top-1 RNA lDDT | Mean RNA lDDT | Oracle RNA lDDT | Top-1 C1' lDDT | Top-1 TM | Top-1 IF lDDT | Top-1 Clash (`>0.005` 率) | Top-1 O3'-P 违约 | Top-1 Regret | `pairAcc_301` |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for arm in arms:
        a = report["slices"]["ALL"][arm]
        t1, mn, orc = a["top1"], a["mean"], a["oracle"]
        def _f(v):
            return "—" if v is None else f"{v:.4f}"
        c_str = "—" if t1["clash_lt2_per_atom"] is None else f"{t1['clash_lt2_per_atom']:.5f} ({100.0*(t1['clash_gt_0005'] or 0.0):.1f}%)"
        lines.append(
            f"| `{arm}` | **{_f(t1['rna_lddt'])}** | {_f(mn['rna_lddt'])} | {_f(orc['rna_lddt'])} | "
            f"{_f(t1['c1_lddt'])} | {_f(t1['rna_tm_score'])} | {_f(t1['iface_lddt'])} | {c_str} | "
            f"{_f(t1['o3p_covalent_bad_frac'])} | {_f(t1['regret_rna_lddt'])} | {_f(t1['pairAcc_301_rna_lddt'])} |"
        )

    lines.extend([
        "",
        "## 三、按 `inner_val_v3_comp_id` 聚类的成对 Bootstrap 95% CI（`ALL`，Top-1）",
        "| 对比 (`B vs A`) | Δ RNA lDDT (`95% CI`) | `P(B>A)` | 簇胜/平/负 | Δ IF lDDT (`95% CI`) | Δ Clash `>0.005` 率 (`95% CI`) | Δ O3'-P 违约 (`95% CI`) |",
        "|---|---|---:|---|---|---|---|",
    ])
    for pair_key, bres in report["pairwise_bootstrap_ALL_top1"].items():
        mr = bres["metrics"].get("rna_lddt")
        mi = bres["metrics"].get("iface_lddt")
        mc = bres["metrics"].get("clash_gt_0005")
        mo = bres["metrics"].get("o3p_covalent_bad_frac")
        def _ci(m):
            if m is None:
                return "—"
            return f"`{m['delta_B_minus_A']:+.4f}` (`[{m['ci95_pooled'][0]:+.4f}, {m['ci95_pooled'][1]:+.4f}]`)"
        p_str = "—" if mr is None else f"`{mr['p_boot_B_gt_A']:.3f}`"
        wtl = "—" if mr is None else f"`{mr['cluster_win_tie_loss'][0]}/{mr['cluster_win_tie_loss'][1]}/{mr['cluster_win_tie_loss'][2]}`"
        lines.append(f"| `{pair_key}` | {_ci(mr)} | {p_str} | {wtl} | {_ci(mi)} | {_ci(mc)} | {_ci(mo)} |")

    lines.extend([
        "",
        "## 四、分层诊断切片（Top-1 RNA lDDT / Clash `>0.005` 率）",
        "| 切片 (`n_targets / n_comps`) | " + " | ".join(f"`{a}`" for a in arms) + " |",
        "|---|" + "|".join("---:" for _ in arms) + "|",
    ])
    for sname, sdata in report["slices"].items():
        if sname == "ALL":
            continue
        first_arm = sdata[arms[0]]
        if first_arm["n_targets"] == 0:
            continue
        cells = []
        for a in arms:
            t1 = sdata[a]["top1"]
            rv = "—" if t1["rna_lddt"] is None else f"{t1['rna_lddt']:.4f}"
            cv = "—" if t1["clash_gt_0005"] is None else f"{100.0*t1['clash_gt_0005']:.1f}%"
            cells.append(f"{rv} / {cv}")
        lines.append(f"| `{sname}` (`{first_arm['n_targets']}/{first_arm['n_components']}`) | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines) + "\n"
