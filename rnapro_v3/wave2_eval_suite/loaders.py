"""Unified Arm Loaders (`eval_f0_v3` + `interface305` + optional `phase1b_ranking` `ranker_output.jsonl`)."""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from contracts_and_gates import (
    CLASH_THRESHOLD,
    LEGACY_ROOT,
    PROTENIX_V3_PREFIX,
    assert_not_forbidden,
)
from geometry_metrics import compute_c1_lddt, compute_clash_and_o3p, compute_rg_ratio, compute_rna_tm_score


def load_ranker_overrides(ranker_jsonl: Optional[Path]) -> Dict[str, Dict[int, float]]:
    """Load `phase1b_ranking` `ranker_output.jsonl` -> `{pdb_id: {draw_id: score}}`."""
    if ranker_jsonl is None:
        return {}
    assert_not_forbidden(ranker_jsonl, "ranker_jsonl")
    out: Dict[str, Dict[int, float]] = {}
    for ln in Path(ranker_jsonl).open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = r["key"]
        pdb = str(k["target_uid"]).lower()
        did = int(k["draw_id"])
        out.setdefault(pdb, {})[did] = float(r["score_full_precision"])
    return out


def _enrich_from_coords_and_bio(
    xyz: np.ndarray,
    bioassembly_pkl: Optional[str],
    draws: List[Dict[str, Any]],
) -> None:
    """Populate `c1_lddt`, `rna_tm_score`, `rg_ratio`, and (if missing) `clash` / `o3p` from coords + bioassembly."""
    if not bioassembly_pkl or not Path(bioassembly_pkl).is_file():
        return
    if PROTENIX_V3_PREFIX not in sys.path:
        sys.path.insert(0, PROTENIX_V3_PREFIX)
    with gzip.open(bioassembly_pkl, "rb") as fh:
        bio = pickle.load(fh)
    ta, aa = bio["token_array"], bio["atom_array"]
    gt_coord = np.asarray(aa.coord, dtype=np.float32)
    gt_res = np.asarray(aa.is_resolved, dtype=bool)
    is_rna_atom = np.asarray(aa.is_rna, dtype=bool)
    atom_names = [str(x).strip() for x in aa.atom_name]

    # Resolved C1' atoms for exact C1' lDDT, RNA TM-score & Rg ratio
    c1_idx = np.asarray(
        [i for i in range(len(aa)) if is_rna_atom[i] and gt_res[i] and atom_names[i] in ("C1'", "C1*")],
        dtype=np.int64,
    )
    need_geom = any(d.get("clash_lt2_per_atom") is None or d.get("o3p_covalent_bad_frac") is None for d in draws)
    a2t = chain_atom = cov_o3p = None
    if need_geom:
        a2t = np.full(len(aa), -1, dtype=np.int64)
        for ti, a_idxs in enumerate(ta.get_annotation("atom_indices")):
            for ai in a_idxs:
                a2t[int(ai)] = ti
        ca = aa[ta.get_annotation("centre_atom_index")]
        chain_atom = np.asarray(ca.asym_id_int, dtype=np.int64)[np.maximum(a2t, 0)]
        cov_pairs = []
        if getattr(aa, "bonds", None) is not None:
            rb = aa.bonds.as_array()
            for a_r, b_r in rb[:, :2]:
                i, j = int(a_r), int(b_r)
                ni, nj = atom_names[i], atom_names[j]
                if nj == "O3'" and ni == "P":
                    i, j = j, i
                    ni, nj = nj, ni
                if ni == "O3'" and nj == "P" and is_rna_atom[i] and is_rna_atom[j] and gt_res[i] and gt_res[j]:
                    cov_pairs.append((i, j))
        cov_o3p = np.asarray(sorted(set(cov_pairs)), dtype=np.int64).reshape(-1, 2) if cov_pairs else np.zeros((0, 2), dtype=np.int64)

    for s_i, d in enumerate(draws):
        if s_i >= xyz.shape[0]:
            break
        if len(c1_idx) >= 3:
            if d.get("c1_lddt") is None:
                d["c1_lddt"] = compute_c1_lddt(xyz[s_i, c1_idx], gt_coord[c1_idx])
            if d.get("rna_tm_score") is None:
                d["rna_tm_score"] = compute_rna_tm_score(xyz[s_i, c1_idx], gt_coord[c1_idx])
            if d.get("rg_ratio") is None:
                d["rg_ratio"] = compute_rg_ratio(xyz[s_i, c1_idx], gt_coord[c1_idx])
        if need_geom and a2t is not None and chain_atom is not None and cov_o3p is not None:
            gm = compute_clash_and_o3p(xyz[s_i], gt_res, a2t, chain_atom, cov_o3p)
            if d.get("clash_lt2_per_atom") is None:
                d["clash_lt2_per_atom"] = gm["clash_lt2_per_atom"]
            if d.get("o3p_covalent_bad_frac") is None:
                d["o3p_covalent_bad_frac"] = gm["o3p_covalent_bad_frac"]


def load_arm_predictions(
    arm_path: Path,
    panel_rows: List[Dict[str, Any]],
    *,
    prefix_draws: int = 5,
    ranker_overrides: Optional[Dict[str, Dict[int, float]]] = None,
    compute_coord_metrics: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Load an evaluated arm from either `eval_f0_v3` JSON/dir or `interface305` bank directory."""
    arm_path = Path(arm_path)
    assert_not_forbidden(arm_path, "arm_path")
    panel_by_pdb = {r["pdb_id"]: r for r in panel_rows}
    overrides = ranker_overrides or {}
    out: Dict[str, Dict[str, Any]] = {}

    # Case 1: eval_f0_v3 `<tag>_eval.json` file (or dir containing one)
    eval_json: Optional[Path] = None
    if arm_path.is_file() and arm_path.suffix == ".json":
        eval_json = arm_path
    elif arm_path.is_dir() and not (arm_path / "targets").is_dir():
        cands = sorted(arm_path.glob("*_eval.json"))
        if len(cands) == 1:
            eval_json = cands[0]

    if eval_json is not None:
        ev = json.loads(eval_json.read_text(encoding="utf-8"))
        for rec in ev.get("records", []):
            pdb = str(rec["pdb_id"]).lower()
            samps = rec.get("samples", [])[:prefix_draws]
            draws: List[Dict[str, Any]] = []
            for s_i, sm in enumerate(samps):
                rk = float(overrides[pdb][s_i]) if (pdb in overrides and s_i in overrides[pdb]) else float(sm["ranking_score"])
                draws.append({
                    "draw_id": s_i,
                    "ranking_score": rk,
                    "native_ranking_score": float(sm["ranking_score"]),
                    "rna_lddt": sm.get("rna_lddt"),
                    "c1_lddt": sm.get("c1_lddt"),
                    "complex_lddt": sm.get("complex_lddt"),
                    "iface_lddt": sm.get("iface_lddt"),
                    "prot_lddt": sm.get("prot_lddt"),
                    "rna_tm_score": sm.get("rna_tm_score"),
                    "clash_lt2_per_atom": sm.get("clash_lt2_per_atom"),
                    "o3p_covalent_bad_frac": sm.get("o3p_covalent_bad_frac"),
                    "rg_ratio": sm.get("rg_ratio"),
                })
            # Optionally compute C1' lDDT / TM-score / Rg ratio from pred_npz if present
            if compute_coord_metrics and rec.get("pred_npz") and Path(rec["pred_npz"]).is_file():
                if any(d["c1_lddt"] is None or d["rna_tm_score"] is None or d["rg_ratio"] is None for d in draws):
                    with np.load(rec["pred_npz"], allow_pickle=False) as z:
                        xyz = z["pred_coords"][:prefix_draws].astype(np.float32)
                    pkl = panel_by_pdb.get(pdb, {}).get("bioassembly_pkl")
                    _enrich_from_coords_and_bio(xyz, pkl, draws)

            out[pdb] = {
                "pdb_id": pdb,
                "split": "f0_dev_screen",
                "protenix_file": rec.get("protenix_file"),
                "selected_templates": rec.get("tpl_selected", []),
                "draws": draws,
            }
        return out

    # Case 2: Node C `interface305.json` bank dir (`targets/`, `sidecars/`, `labels/`, optional `audits/`)
    if arm_path.is_dir() and (arm_path / "targets").is_dir() and (arm_path / "sidecars").is_dir():
        for sc_p in sorted((arm_path / "sidecars").glob("*.json")):
            pdb = sc_p.stem.lower()
            sc = json.loads(sc_p.read_text(encoding="utf-8"))
            tgt_p = arm_path / "targets" / f"{pdb}.npz"
            lbl_p = arm_path / "labels" / f"{pdb}.labels.npz"
            lbl_j = arm_path / "labels" / f"{pdb}.labels.json"
            aud_p = arm_path / "audits" / f"{pdb}.template_audit.json"

            with np.load(tgt_p, allow_pickle=False) as zt:
                xyz = zt["xyz"][:prefix_draws].astype(np.float32)
                scores = zt["score"][:prefix_draws].astype(np.float64)
            with np.load(lbl_p, allow_pickle=False) as zl:
                y = zl["y"][:prefix_draws].astype(np.float64)
                valid = zl["valid"][:prefix_draws].astype(bool)

            extra_draws: List[Dict[str, Any]] = []
            if lbl_j.is_file():
                lj = json.loads(lbl_j.read_text(encoding="utf-8"))
                if isinstance(lj.get("draws"), list):
                    extra_draws = lj["draws"][:prefix_draws]

            draws = []
            S = min(prefix_draws, len(scores))
            for s_i in range(S):
                nat_rk = float(scores[s_i, 0])
                rk = float(overrides[pdb][s_i]) if (pdb in overrides and s_i in overrides[pdb]) else nat_rk
                ex = extra_draws[s_i] if s_i < len(extra_draws) else {}
                draws.append({
                    "draw_id": s_i,
                    "ranking_score": rk,
                    "native_ranking_score": nat_rk,
                    "rna_lddt": float(y[s_i, 0]) if (valid[s_i, 0] and np.isfinite(y[s_i, 0])) else None,
                    "iface_lddt": float(y[s_i, 1]) if (valid[s_i, 1] and np.isfinite(y[s_i, 1])) else None,
                    "prot_lddt": float(y[s_i, 2]) if (valid[s_i, 2] and np.isfinite(y[s_i, 2])) else None,
                    "c1_lddt": ex.get("c1_lddt"),
                    "complex_lddt": ex.get("complex_lddt"),
                    "rna_tm_score": ex.get("rna_tm_score"),
                    "clash_lt2_per_atom": ex.get("clash_lt2_per_atom"),
                    "o3p_covalent_bad_frac": ex.get("o3p_covalent_bad_frac"),
                    "rg_ratio": ex.get("rg_ratio"),
                })

            if compute_coord_metrics:
                pkl = panel_by_pdb.get(pdb, {}).get("bioassembly_pkl")
                _enrich_from_coords_and_bio(xyz, pkl, draws)

            sel_tpls: List[Dict[str, Any]] = []
            if aud_p.is_file():
                aud = json.loads(aud_p.read_text(encoding="utf-8"))
                for ent in (aud.get("entries") or aud.get("raw_audit") or []):
                    if isinstance(ent, dict):
                        sel_tpls.extend(ent.get("selected_templates", []))

            out[pdb] = {
                "pdb_id": pdb,
                "split": str(sc.get("key_without_draw", {}).get("split", "f0_dev_screen")),
                "protenix_file": sc.get("source_meta", {}).get("protenix_file"),
                "selected_templates": sel_tpls,
                "draws": draws,
            }
        return out

    raise ValueError(f"Unrecognized Wave-2 arm format at: {arm_path}")
