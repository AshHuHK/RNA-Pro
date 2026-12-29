#!/usr/bin/env python3
"""Strict 3-Arm Same-Tape Stage-1 Auditor on D=2025H2 (23/23): Flagship@2500 vs M=Raw+MSA & C=T001-CleanRFM@2000.

Implements 100% of Codex #1 (§257/§267) + Codex #2 (§273/§275/§279) formal 20-gate specification,
SHA-256 verification of all frozen predictions, exact tape parity checks, dual O3'-P denominators
(1613 legacy / 1622 covalent) with nesting assertions, Wilcoxon + exact sign-flip tests, and wLOO.
Read-only on all eval JSONs and predictions; NEVER touches E=2026.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics as stat
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
DEV_PANEL = V1 / "manifests/dev_2025h2_panel.jsonl"
BONDS_271 = ROOT / "group_sync_20261218/work_codex2/t002_protocol_audit_273/../"
# Locate canonical bonds271.tsv or compute exact ground-truth denominators directly from eval JSON
EXPECTED_HOST_SHA = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
EXPECTED_COV_TOTAL = 1622
EXPECTED_LEG_TOTAL = 1613

METRICS = (
    "rna_lddt",
    "iface_lddt",
    "prot_lddt",
    "complex_lddt",
    "o3p_legacy_bad_frac",
    "o3p_covalent_bad_frac",
    "clash_lt2_per_atom",
    "rna_c1_rmsd",
)
TCRIT_11 = float(student_t.ppf(0.95, 10))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _close(a: Optional[float], b: Optional[float], tol: float = 1e-10) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def _loo_min(xs: List[float]) -> float:
    """Worst leave-one-out mean (dropping the largest gain)."""
    return (sum(xs) - max(xs)) / (len(xs) - 1)


def _lcb95(xs: List[float]) -> float:
    return stat.mean(xs) - TCRIT_11 * stat.stdev(xs) / math.sqrt(len(xs))


def _flip_p(xs: List[float]) -> float:
    target = abs(math.fsum(xs))
    cnt = sum(
        abs(math.fsum(a * b for a, b in zip(xs, signs))) >= target - 1e-13
        for signs in itertools.product((-1, 1), repeat=len(xs))
    )
    return cnt / (2 ** len(xs))


def _wilcoxon_p(xs: List[float]) -> Optional[float]:
    nz = [x for x in xs if abs(x) > 1e-15]
    if not nz:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue)


def load_and_verify_arm(arm_name: str, eval_json: Path, panel: List[Dict[str, Any]], panel_sha: str) -> Dict[str, Any]:
    data = json.loads(eval_json.read_text())
    assert data["panel_sha256"] == panel_sha, f"{arm_name}: panel_sha256 mismatch!"
    assert data["host_sha"] == EXPECTED_HOST_SHA, f"{arm_name}: host_sha mismatch!"
    assert (data["n_cycle"], data["n_sample"], data["n_step"]) == (10, 5, 200), f"{arm_name}: bad budget!"
    assert data.get("gt_touched") is False, f"{arm_name}: gt_touched != False!"
    assert data.get("rna_msa_mode") == "on", f"{arm_name}: rna_msa_mode != on!"

    recs = data["records"]
    panel_pdbs = [r["pdb_id"].lower() for r in panel]
    panel_map = {r["pdb_id"].lower(): r for r in panel}
    assert [r["pdb_id"].lower() for r in recs] == panel_pdbs, f"{arm_name}: panel coverage/order mismatch!"
    assert len({r["block_g"] for r in recs}) == 23, f"{arm_name}: duplicate block_g!"

    leg_tot = 0
    cov_tot = 0
    by_pdb: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        pdb = r["pdb_id"].lower()
        pr = panel_map[pdb]
        assert str(pr.get("release_date", "")) < "2026-01-01", f"CRITICAL E=2026 VIOLATION: {pdb}"
        assert r["domain"] == pr["domain"] and r["block_g"] == pr["block_g"] and r["n_tokens"] == pr["n_tokens"]
        samps = r["samples"]
        assert len(samps) == 5, f"{arm_name}/{pdb}: expected 5 samples"
        rscores = [float(s["ranking_score"]) for s in samps]
        assert all(math.isfinite(v) for v in rscores)
        top1_i = max(range(5), key=lambda i: rscores[i])
        assert top1_i == r["top1_idx"] and r["top1"] == samps[top1_i], f"{arm_name}/{pdb}: top1 mismatch"

        npz_p = Path(r["pred_npz"])
        assert npz_p.is_file(), f"{arm_name}/{pdb}: missing {npz_p}"
        assert _sha256(npz_p) == r["pred_npz_sha256"], f"{arm_name}/{pdb}: pred_npz sha mismatch"
        with np.load(npz_p, allow_pickle=False) as z:
            xyz = z["pred_coords"]
            assert xyz.shape == (5, r["n_atoms"], 3) and np.isfinite(xyz).all()
            assert np.allclose(z["ranking_scores"], rscores, atol=1e-12, rtol=0.0)

        n_leg = int(samps[0]["o3p_legacy_n_bonds"])
        n_cov = int(samps[0]["o3p_covalent_n_bonds"])
        leg_tot += n_leg
        cov_tot += n_cov
        for s in samps:
            assert s["o3p_legacy_n_bonds"] == n_leg and s["o3p_covalent_n_bonds"] == n_cov
            assert _close(s["o3p_legacy_bad_frac"], s["o3p_legacy_n_bad"] / n_leg)
            assert _close(s["o3p_covalent_bad_frac"], s["o3p_covalent_n_bad"] / n_cov)
            gap = int(s["o3p_covalent_n_bad"]) - int(s["o3p_legacy_n_bad"])
            assert 0 <= gap <= (n_cov - n_leg), f"{arm_name}/{pdb}: O3P nesting failure"

        oracle5: Dict[str, Optional[float]] = {}
        for m in METRICS:
            vals = [s[m] for s in samps if s.get(m) is not None]
            if not vals:
                assert m in ("iface_lddt", "prot_lddt") and r["domain"] == "RNA"
                assert r["mean5"][m] is None
                oracle5[m] = None
            else:
                assert len(vals) == 5 and all(math.isfinite(v) for v in vals)
                assert _close(r["mean5"][m], stat.mean(vals), tol=1e-9)
                oracle5[m] = (min if ("rmsd" in m or "clash" in m or "o3p" in m) else max)(vals)
        r_copy = dict(r)
        r_copy["oracle5"] = oracle5
        by_pdb[pdb] = r_copy

    assert leg_tot == EXPECTED_LEG_TOTAL, f"{arm_name}: legacy O3P bonds={leg_tot} != {EXPECTED_LEG_TOTAL}"
    assert cov_tot == EXPECTED_COV_TOTAL, f"{arm_name}: covalent O3P bonds={cov_tot} != {EXPECTED_COV_TOTAL}"
    return {"meta": {k: v for k, v in data.items() if k not in ("records", "summary")}, "summary": data["summary"], "by_pdb": by_pdb, "sha256": _sha256(eval_json)}


def verify_same_tape(name_a: str, arm_a: Dict[str, Any], name_b: str, arm_b: Dict[str, Any]) -> None:
    keys = ("domain", "block_g", "n_atoms", "msa_tape_key", "diff_tape_key", "msa_rows", "input_sha256", "rna_nonq_depth")
    for pdb, ra in arm_a["by_pdb"].items():
        rb = arm_b["by_pdb"][pdb]
        for k in keys:
            assert ra[k] == rb[k], f"TAPE/INPUT MISMATCH ({name_a} vs {name_b}) on {pdb}.{k}: {ra[k]} != {rb[k]}"


def eval_20_gates(comp_name: str, arm_u: Dict[str, Any], arm_v: Dict[str, Any], groups: Dict[str, List[str]]) -> Dict[str, Any]:
    a, b, c, d, e, f = groups["RNA_all"], groups["RNA_old"], groups["RNA_novel"], groups["RNP_all"], groups["RNP_old"], groups["RNP_novel"]
    gates: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    for stat_kind in ("top1", "mean5"):
        def diff(ids: List[str], key: str) -> List[float]:
            return [float(arm_u["by_pdb"][p][stat_kind][key]) - float(arm_v["by_pdb"][p][stat_kind][key]) for p in ids]

        x = diff(a, "rna_lddt")
        y = diff(b, "rna_lddt")
        z = diff(c, "rna_lddt")
        r = diff(d, "rna_lddt")
        old_r = diff(e, "rna_lddt")
        new_r = diff(f, "rna_lddt")
        j = diff(d, "iface_lddt")
        old_j = diff(e, "iface_lddt")
        new_j = diff(f, "iface_lddt")
        prot_d = diff(d, "prot_lddt")
        cplx_d = diff(d, "complex_lddt")

        def add_gate(gname: str, checks: Dict[str, bool], info: Dict[str, Any]) -> None:
            failed = [k for k, ok in checks.items() if not ok]
            gates.append({"comp": comp_name, "stat": stat_kind, "gate": gname, "passed": int(not failed), "failed": "|".join(failed), "info": info})

        add_gate("RNA", {"mean>=.005": stat.mean(x) >= 0.005, "minLOO>0": _loo_min(x) > 0.0},
                 {"mean": round(stat.mean(x), 5), "minLOO": round(_loo_min(x), 5), "wins": f"{sum(v>0 for v in x)}/12", "wilcoxon_p": round(_wilcoxon_p(x), 5), "flip_p": round(_flip_p(x), 5)})
        add_gate("new_RNA", {"mean>=.005": stat.mean(z) >= 0.005, "wins>=4": sum(v > 0 for v in z) >= 4, "minLOO>0": _loo_min(z) > 0.0},
                 {"mean": round(stat.mean(z), 5), "minLOO": round(_loo_min(z), 5), "wins": f"{sum(v>0 for v in z)}/6", "wilcoxon_p": round(_wilcoxon_p(z), 5), "flip_p": round(_flip_p(z), 5)})
        add_gate("old_RNA", {"mean>=0": stat.mean(y) >= 0.0, "minLOO>-.005": _loo_min(y) > -0.005},
                 {"mean": round(stat.mean(y), 5), "minLOO": round(_loo_min(y), 5), "wins": f"{sum(v>0 for v in y)}/6"})
        add_gate("RNP_RNA", {"mean>=0": stat.mean(r) >= 0.0, "new>=0": stat.mean(new_r) >= 0.0, "old>-.010": stat.mean(old_r) > -0.010, "minLOO>-.005": _loo_min(r) > -0.005},
                 {"mean": round(stat.mean(r), 5), "new": round(stat.mean(new_r), 5), "old": round(stat.mean(old_r), 5), "minLOO": round(_loo_min(r), 5), "wins": f"{sum(v>0 for v in r)}/11", "wilcoxon_p": round(_wilcoxon_p(r), 5), "flip_p": round(_flip_p(r), 5)})
        add_gate("IF", {"LCB>-.010": _lcb95(j) > -0.010, "med3>-.010": sorted(j)[2] > -0.010, "minLOO>-.010": _loo_min(j) > -0.010, "old>-.010": stat.mean(old_j) > -0.010, "new>-.010": stat.mean(new_j) > -0.010, "min>=-.030": min(j) >= -0.030},
                 {"mean": round(stat.mean(j), 5), "LCB95": round(_lcb95(j), 5), "med3": round(sorted(j)[2], 5), "minLOO": round(_loo_min(j), 5), "min": round(min(j), 5), "min_pdb": d[j.index(min(j))], "wins": f"{sum(v>0 for v in j)}/11", "wilcoxon_p": round(_wilcoxon_p(j), 5), "flip_p": round(_flip_p(j), 5)})
        add_gate("Prot_Cplx", {"prot_lddt>-.005": stat.mean(prot_d) > -0.005, "complex_lddt>-.005": stat.mean(cplx_d) > -0.005},
                 {"prot_mean": round(stat.mean(prot_d), 5), "cplx_mean": round(stat.mean(cplx_d), 5)})
        for key, gbase, mx, bnd in (("o3p_covalent_bad_frac", "o3p_cov1622", 0.0025, 0.020), ("clash_lt2_per_atom", "clash", 0.0005, 0.005)):
            for dname, ps in (("RNA", a), ("RNP", d)):
                xx = diff(ps, key)
                add_gate(f"{dname}_{gbase}", {f"mean<={mx}": stat.mean(xx) <= mx, f"max<={bnd}": max(xx) <= bnd},
                         {"mean": round(stat.mean(xx), 6), "max": round(max(xx), 6), "max_pdb": ps[xx.index(max(xx))]})

        details[stat_kind] = {
            "per_target": [
                {
                    "pdb": p,
                    "domain": arm_u["by_pdb"][p]["domain"],
                    "novel": bool(arm_u["by_pdb"][p]["novel_vs_abc"]),
                    "u_rna": round(arm_u["by_pdb"][p][stat_kind]["rna_lddt"], 4),
                    "v_rna": round(arm_v["by_pdb"][p][stat_kind]["rna_lddt"], 4),
                    "d_rna": round(arm_u["by_pdb"][p][stat_kind]["rna_lddt"] - arm_v["by_pdb"][p][stat_kind]["rna_lddt"], 4),
                    "u_if": round(arm_u["by_pdb"][p][stat_kind]["iface_lddt"], 4) if arm_u["by_pdb"][p][stat_kind]["iface_lddt"] is not None else None,
                    "v_if": round(arm_v["by_pdb"][p][stat_kind]["iface_lddt"], 4) if arm_v["by_pdb"][p][stat_kind]["iface_lddt"] is not None else None,
                    "d_if": round(arm_u["by_pdb"][p][stat_kind]["iface_lddt"] - arm_v["by_pdb"][p][stat_kind]["iface_lddt"], 4) if arm_u["by_pdb"][p][stat_kind]["iface_lddt"] is not None else None,
                }
                for p in a + d
            ]
        }

    top1_pass = sum(g["passed"] for g in gates if g["stat"] == "top1")
    mean5_pass = sum(g["passed"] for g in gates if g["stat"] == "mean5")
    return {"comp": comp_name, "top1_passed": f"{top1_pass}/10", "mean5_passed": f"{mean5_pass}/10", "total_passed": f"{top1_pass + mean5_pass}/20", "gates": gates, "details": details}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m_json", type=Path, required=True)
    ap.add_argument("--c_json", type=Path, required=True)
    ap.add_argument("--f_json", type=Path, required=True)
    ap.add_argument("--out_json", type=Path, required=True)
    args = ap.parse_args()

    panel = [json.loads(l) for l in DEV_PANEL.open() if l.strip()]
    panel_sha = _sha256(DEV_PANEL)
    groups = {
        f"{dom}_{g}": [r["pdb_id"].lower() for r in panel if r["domain"] == dom and (g == "all" or bool(r["novel_vs_abc_block"]) == (g == "novel"))]
        for dom in ("RNA", "RNP")
        for g in ("all", "old", "novel")
    }
    assert [len(groups[k]) for k in ("RNA_all", "RNA_old", "RNA_novel", "RNP_all", "RNP_old", "RNP_novel")] == [12, 6, 6, 11, 2, 9]

    arm_m = load_and_verify_arm("M=Raw+MSA", args.m_json, panel, panel_sha)
    arm_c = load_and_verify_arm("C=T001-CleanRFM@2000", args.c_json, panel, panel_sha)
    arm_f = load_and_verify_arm("F=Flagship@2500", args.f_json, panel, panel_sha)

    verify_same_tape("F", arm_f, "M", arm_m)
    verify_same_tape("F", arm_f, "C", arm_c)
    verify_same_tape("C", arm_c, "M", arm_m)

    res_fm = eval_20_gates("F-M", arm_f, arm_m, groups)
    res_fc = eval_20_gates("F-C", arm_f, arm_c, groups)
    res_cm = eval_20_gates("C-M", arm_c, arm_m, groups)

    report = {
        "version": "flagship_stage1_3arm_audit_v1",
        "panel_sha256": panel_sha,
        "same_tape_verified": True,
        "arms": {
            "M": {"path": str(args.m_json), "sha256": arm_m["sha256"], "summary": arm_m["summary"]},
            "C": {"path": str(args.c_json), "sha256": arm_c["sha256"], "summary": arm_c["summary"]},
            "F": {"path": str(args.f_json), "sha256": arm_f["sha256"], "summary": arm_f["summary"]},
        },
        "comparisons": {"F-M": res_fm, "F-C": res_fc, "C-M": res_cm},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    print("=== SAME-TAPE 3-ARM VERIFICATION PASSED (23/23, 1613 legacy / 1622 covalent) ===")
    for tag, arm in (("M=Raw+MSA", arm_m), ("C=T001@2000", arm_c), ("F=Flagship@2500", arm_f)):
        s = arm["summary"]
        print(
            f"  {tag:16s} | RNA12 T1/M5/O5={s['RNA_all']['top1']['rna_lddt']:.4f}/{s['RNA_all']['mean5']['rna_lddt']:.4f}/{s['RNA_all']['oracle5']['rna_lddt']:.4f} "
            f"| Nov6 T1/M5={s['RNA_novel']['top1']['rna_lddt']:.4f}/{s['RNA_novel']['mean5']['rna_lddt']:.4f} "
            f"| Old6 T1/M5={s['RNA_old']['top1']['rna_lddt']:.4f}/{s['RNA_old']['mean5']['rna_lddt']:.4f} "
            f"| RNP_RNA T1/M5/O5={s['RNP_all']['top1']['rna_lddt']:.4f}/{s['RNP_all']['mean5']['rna_lddt']:.4f}/{s['RNP_all']['oracle5']['rna_lddt']:.4f} "
            f"| RNP_IF T1/M5/O5={s['RNP_all']['top1']['iface_lddt']:.4f}/{s['RNP_all']['mean5']['iface_lddt']:.4f}/{s['RNP_all']['oracle5']['iface_lddt']:.4f} "
            f"| Prot M5={s['RNP_all']['mean5']['prot_lddt']:.4f} "
            f"| O3P(cov) T1 RNA/RNP={s['RNA_all']['top1']['o3p_covalent_bad_frac']:.4f}/{s['RNP_all']['top1']['o3p_covalent_bad_frac']:.4f}"
        )
    for res in (res_fm, res_fc, res_cm):
        print(f"\n--- {res['comp']}: total={res['total_passed']} (top1={res['top1_passed']}, mean5={res['mean5_passed']}) ---")
        for g in res["gates"]:
            st = "PASS" if g["passed"] else f"FAIL({g['failed']})"
            print(f"  [{g['stat']:5s}] {g['gate']:18s}: {st:38s} | {g['info']}")


if __name__ == "__main__":
    main()
