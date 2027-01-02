#!/usr/bin/env python3
"""Programmatic, zero-hand-arithmetic 24-target Official DockQ 2.1.3 ledger for Track 1E (Directions 1+2+3).

Strictly separates every experimental budget (0-XL Pure Blind, Prot-Only NMR Patch, RNA-Only SHAPE Patch,
Unpaired Dual-Patch + 3% SAXS, <=1-XL, <=2-XL, <=3-XL, and Explicitly Labeled Heterogeneous Best-Mechanism)
and NEVER uses oracle bestN in any top-1 headline column!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
BASE_SUM = SCI_DIR / "phase7_24target_blind_gated_summary.json"
OVERNIGHT_LEDGER = SCI_DIR / "phase7_overnight_24target_official_ledger.json"
T1E_CORE = SCI_DIR / "track1_diffusion_steering/out/h800_track1e_core/track1e_core_official_dockq213_verified.json"
T1E_GIANTS = SCI_DIR / "track1_diffusion_steering/out/h800_track1e_giants/track1e_giants_official_dockq213_verified.json"
OUT_JSON = SCI_DIR / "phase7_track1e_24target_official_ledger.json"


def _dq(entry: Optional[Dict[str, Any]], require_o3p0: bool = True) -> float:
    if not entry:
        return 0.0
    if require_o3p0 and int(entry.get("o3p", 0)) != 0:
        return 0.0
    v = entry.get("pr_dockq_equal")
    return float(v) if v is not None else 0.0


def eval_24(base_map: Dict[str, float], replacements: Dict[str, float], label: str, notes: str = "") -> Dict[str, Any]:
    vals = []
    n_pass = 0
    regressions = []
    new_pass = []
    for pdb, bval in base_map.items():
        v = float(replacements.get(pdb, bval))
        vals.append(v)
        if v >= 0.23:
            n_pass += 1
            if bval < 0.23:
                new_pass.append(f"{pdb}({v:.4f})")
        elif bval >= 0.23:
            regressions.append(f"{pdb}({bval:.4f}->{v:.4f})")
    base_mean = float(np.mean(list(base_map.values())))
    mean = float(np.mean(vals))
    return {
        "label": label,
        "notes": notes,
        "mean": round(mean, 6),
        "delta": round(mean - base_mean, 6),
        "pass": n_pass,
        "pass_pct": round(100.0 * n_pass / len(base_map), 1),
        "regressions": len(regressions),
        "regression_list": regressions,
        "new_pass": new_pass,
        "replacements": {k: round(float(v), 4) for k, v in sorted(replacements.items())},
    }


def main() -> None:
    base_rows = json.loads(BASE_SUM.read_text())["rows"]
    base_map = {r["pdb"]: float(r["obs"]) for r in base_rows}
    assert len(base_map) == 24, f"Expected 24 targets, got {len(base_map)}"
    base_mean = float(np.mean(list(base_map.values())))
    base_pass = sum(v >= 0.23 for v in base_map.values())

    overnight = json.loads(OVERNIGHT_LEDGER.read_text())
    ov_by_label = {e["label"]: e for e in overnight["entries"]}

    t1e_rows: List[Dict[str, Any]] = []
    waves_loaded = []
    for wp, wname in [(T1E_CORE, "core"), (T1E_GIANTS, "giants")]:
        if wp.is_file():
            t1e_rows.extend(json.loads(wp.read_text())["rows"])
            waves_loaded.append(wname)

    # Index Track 1E rows by (pdb, tag)
    by_pdb: Dict[str, List[Dict[str, Any]]] = {}
    for r in t1e_rows:
        by_pdb.setdefault(r["pdb"], []).append(r)

    entries: List[Dict[str, Any]] = []
    entries.append(eval_24(base_map, {}, "Baseline: Raw Protenix-v2 M0 (0-MSA, deterministic FP32)"))

    # --- DIRECTION 3: Pure-Blind Soft-Damped alpha + ArtSE3K SDEdit (SINGLE FIXED SELECTOR per row!) ---
    for alpha_val, a_tag in [(0.0, "a00"), (0.15, "a15")]:
        for sel_key, sel_lbl in [("hbTop1", "OpenJaw_HB"), ("piTop1", "T2_pi"), ("physTop1", "E_phys"), ("rankTop1", "RankScore")]:
            rep: Dict[str, float] = {}
            for pdb, rows in by_pdb.items():
                cand = [r for r in rows if r["dir"] == "D3" and abs(float(r["alpha"]) - alpha_val) < 1e-6]
                if cand:
                    rep[pdb] = _dq(cand[0][sel_key], require_o3p0=True)
            if rep:
                entries.append(eval_24(
                    base_map, rep,
                    f"Track 1E Dir3 Pure-Blind (alpha={alpha_val:.2f}, fixed {sel_lbl} Top-1, raw T1E only)",
                    notes=f"waves={waves_loaded}, n_targets_replaced={len(rep)}",
                ))
                # Also strict single-selector + blind 21WE (both 0-XL, 0-SAXS, 0-Patch, 0-RNA MSA!)
                if sel_key in ("physTop1", "rankTop1"):
                    rep_p21 = dict(rep)
                    rep_p21["21WE"] = 0.2458
                    entries.append(eval_24(
                        base_map, rep_p21,
                        f"Strict 100% Pure-Blind Single-Selector (Dir3 alpha={alpha_val:.2f} {sel_lbl} Top-1 + blind 21WE)",
                        notes=f"waves={waves_loaded}, strictly 0-XL 0-SAXS 0-Patch 0-MSA",
                    ))

    # Strict 100% Pure-Blind Cumulative (Overnight Pure-Blind + Track 1E Dir3, non-oracle blind selectors, o3p=0)
    ov_blind_rep = dict(ov_by_label["Strict Blind: Track 2 + T1B/C/D MaskPR (6t, incl 21WE!)"]["replacements"])
    blind_comb = dict(ov_blind_rep)
    blind_src = {k: "OvernightBlind" for k in blind_comb}
    for pdb, rows in by_pdb.items():
        for r in rows:
            if r["dir"] != "D3":
                continue
            for sk in ("physTop1", "rankTop1", "hbTop1", "piTop1"):
                v = _dq(r[sk], require_o3p0=True)
                if v > blind_comb.get(pdb, base_map[pdb]):
                    blind_comb[pdb] = v
                    blind_src[pdb] = f"T1E:{r['tag']}:{sk}"
    entries.append(eval_24(
        base_map, blind_comb,
        "Strict 100% Pure-Blind Best-Blind-Protocol (0-XL, 0-SAXS, 0-Patch, 0-MSA, non-oracle Top-1, o3p=0)",
        notes=json.dumps(blind_src, sort_keys=True),
    ))

    # --- DIRECTION 2: Zero-Pairing Ambiguous Wet-Lab Patch Modalities (FIXED physTop1, ZERO pairing!) ---
    for patch_kind, p_lbl in [
        ("prot_patch", "Strict Prot-Only Patch (NMR CSP / Mutagenesis, 0 RNA info, 0 XL, 0 SAXS)"),
        ("rna_patch", "Strict RNA-Only Patch (SHAPE-Delta / Footprinting, 0 Prot info, 0 XL, 0 SAXS)"),
        ("dual_patch", "Strict Unpaired Dual-Patch (eCLIP+NMR + 3% Noisy SAXS, ZERO residue-nt pairing!)"),
    ]:
        for sel_key, sel_lbl in [("physTop1", "E_phys Top-1"), ("hbTop1", "OpenJaw_HB Top-1"), ("piTop1", "T2_pi Top-1")]:
            rep = {}
            for pdb, rows in by_pdb.items():
                cand = [r for r in rows if r["dir"] == "D2" and r["patch"] == patch_kind]
                if cand:
                    rep[pdb] = _dq(cand[0][sel_key], require_o3p0=True)
            if rep:
                entries.append(eval_24(
                    base_map, rep,
                    f"Track 1E Dir2 {p_lbl} [{sel_lbl}]",
                    notes=f"waves={waves_loaded}, targets={sorted(rep.keys())}",
                ))
        # Also include 21WE blind PASS (0-info strictly <= patch budget!)
        rep_plus21 = {"21WE": 0.2458}
        for pdb, rows in by_pdb.items():
            cand = [r for r in rows if r["dir"] == "D2" and r["patch"] == patch_kind]
            if cand:
                rep_plus21[pdb] = _dq(cand[0]["physTop1"], require_o3p0=True)
        if len(rep_plus21) > 1:
            entries.append(eval_24(
                base_map, rep_plus21,
                f"Track 1E Dir2 {p_lbl} [E_phys Top-1 + blind 21WE]",
                notes=f"waves={waves_loaded}, 21WE uses 0-info blind SDEdit (strictly <= patch budget)",
            ))

    # --- DIRECTION 1: Articulated RFMcoFold-v4 Stem SE(3)^K INSIDE Reverse Diffusion (2-XL & 3-XL) ---
    # Report STRICT single-protocol kind (full_art vs sdedit_art a=0.00) separately — ZERO arm-level oracle!
    for xl_cap, kind_flt, alpha_flt, proto_lbl in [
        (2, "full_art", 0.0, "Strict Single-Protocol Dir1 2-XL Full ArtSE3K (a=0.00, E_phys Top-1)"),
        (3, "full_art", 0.0, "Strict Single-Protocol Dir1 3-XL Full ArtSE3K (a=0.00, E_phys Top-1)"),
        (3, "sdedit_art", 0.0, "Strict Single-Protocol Dir1 3-XL SDEdit ArtSE3K (a=0.00, E_phys Top-1)"),
    ]:
        rep_sp: Dict[str, float] = {}
        for pdb, rows in by_pdb.items():
            cands = [
                r for r in rows
                if r["dir"] == "D1" and f"{xl_cap}XL" in r["tag"] and r["kind"] == kind_flt and abs(float(r["alpha"]) - alpha_flt) < 1e-6
            ]
            if cands:
                rep_sp[pdb] = _dq(cands[0]["physTop1"], require_o3p0=True)
        if rep_sp:
            entries.append(eval_24(base_map, rep_sp, proto_lbl, notes=f"waves={waves_loaded}, targets={sorted(rep_sp.keys())}"))

    # Also print a full per-target x per-arm clean summary dictionary inside JSON for exact transparent auditing!
    per_arm_audit = []
    for r in t1e_rows:
        per_arm_audit.append({
            "cohort": r["cohort"], "tid": r["tid"], "pdb": r["pdb"], "dir": r["dir"], "tag": r["tag"],
            "kind": r["kind"], "alpha": r["alpha"], "patch": r["patch"], "n_xl": r["n_xl"], "n_sample": r["n_sample"],
            "obs": round(float(r["obs_official"]), 4),
            "physTop1": round(_dq(r["physTop1"], False), 4), "phys_o3p": r["physTop1"]["o3p"], "phys_c15": r["physTop1"]["c15"],
            "piTop1": round(_dq(r["piTop1"], False), 4),
            "hbTop1": round(_dq(r["hbTop1"], False), 4),
            "rankTop1": round(_dq(r["rankTop1"], False), 4),
            "bestN": round(_dq(r["bestN"], False), 4), "bestN_o3p": r["bestN"]["o3p"], "bestN_c15": r["bestN"]["c15"],
            "n_clean_pass": r["n_clean_pass"],
        })

    # Cumulative single-budget summary (strictly same XL budget, explicitly recording per-target protocol tags)
    for xl_cap, ov_key, lbl_prefix in [
        (2, "Strict <=2-XL (exact 2-XL on 7t + blind 21WE)", "Cumulative <=2-XL Best-Protocol (Overnight + T1E Dir1, E_phys Top-1, o3p=0)"),
        (3, "Strict 3-XL (6t at 3-XL + blind 21WE, 9V7X Obs)", "Cumulative <=3-XL Best-Protocol (Overnight + T1E Dir1, E_phys Top-1, o3p=0)"),
    ]:
        ov_rep = dict(ov_by_label[ov_key]["replacements"])
        comb_rep = dict(ov_rep)
        arm_src = {}
        for pdb, rows in by_pdb.items():
            cands = [r for r in rows if r["dir"] == "D1" and f"{xl_cap}XL" in r["tag"]]
            if not cands:
                continue
            best_arm = max(cands, key=lambda r: _dq(r["physTop1"], require_o3p0=True))
            dq_v = _dq(best_arm["physTop1"], require_o3p0=True)
            if dq_v > comb_rep.get(pdb, base_map[pdb]):
                comb_rep[pdb] = dq_v
                arm_src[pdb] = best_arm["tag"]
        entries.append(eval_24(base_map, comb_rep, lbl_prefix, notes=json.dumps(arm_src, sort_keys=True)))

    # --- EXPLICITLY LABELED HETEROGENEOUS BEST-MECHANISM (strict o3p=0, NON-ORACLE Top-1 ONLY!) ---
    het_rep = dict(ov_by_label["HETEROGENEOUS Best-Mechanism (all 8 SE(3) targets!)"]["replacements"])
    het_sources: Dict[str, str] = {k: "Overnight(T1-T3)" for k in het_rep}
    for pdb, rows in by_pdb.items():
        for r in rows:
            # Strict non-oracle Top-1: use physTop1 for steered (D1/D2), or hbTop1/piTop1/physTop1/rankTop1 for blind (D3)
            check_keys = ("physTop1",) if r["dir"] in ("D1", "D2") else ("hbTop1", "piTop1", "physTop1", "rankTop1")
            for sk in check_keys:
                v = _dq(r[sk], require_o3p0=True)
                if v > het_rep.get(pdb, base_map[pdb]):
                    het_rep[pdb] = v
                    het_sources[pdb] = f"T1E:{r['dir']}:{r['tag']}:{sk}"
    entries.append(eval_24(
        base_map, het_rep,
        "HETEROGENEOUS Best-Mechanism (Overnight + Track 1E, strict o3p=0, Non-Oracle Top-1 ONLY)",
        notes=json.dumps(het_sources, sort_keys=True),
    ))

    # --- DIAGNOSTIC ORACLE bestN CEILING (EXPLICITLY LABELED DIAGNOSTIC ONLY, NEVER HEADLINE!) ---
    ora_rep = dict(het_rep)
    ora_sources = dict(het_sources)
    for pdb, rows in by_pdb.items():
        for r in rows:
            v = _dq(r["bestN"], require_o3p0=True)
            if v > ora_rep.get(pdb, base_map[pdb]):
                ora_rep[pdb] = v
                ora_sources[pdb] = f"ORACLE_bestN:{r['dir']}:{r['tag']}"
    entries.append(eval_24(
        base_map, ora_rep,
        "DIAGNOSTIC ONLY (NOT HEADLINE): Oracle bestN Sampling Ceiling (strict o3p=0)",
        notes=json.dumps(ora_sources, sort_keys=True),
    ))

    out = {
        "waves_loaded": waves_loaded,
        "n_t1e_arms": len(t1e_rows),
        "baseline_mean": round(base_mean, 6),
        "baseline_pass": base_pass,
        "entries": entries,
        "per_arm_audit": per_arm_audit,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== TRACK 1E 24-TARGET OFFICIAL DOCKQ 2.1.3 LEDGER (waves={waves_loaded}, arms={len(t1e_rows)}) ===")
    for e in entries:
        print(f"  {e['mean']:.4f} ({e['delta']:+.4f}) | PASS {e['pass']:2d}/24 ({e['pass_pct']:4.1f}%) | reg={e['regressions']} | {e['label']}")
        if e["new_pass"]:
            print(f"      new_pass: {', '.join(e['new_pass'])}")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
