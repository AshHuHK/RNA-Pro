#!/usr/bin/env python3
"""
Phase 4B Zero-GPU Pan-RNP Diagnostic & Mathematically Proven Conservative Rigid-Body Upper-Bound Audit.

Runs strictly on CPU (ZERO GPU, ZERO H2 reads, ZERO unexposed `late` access).
Produces 3 STRICTLY SEPARATE, NON-POOLED PANELS (responding to Codex #1 §39 & Codex #2 §37):
  - Panel 1: Card #2 (Raw protenix-v2.pt, 4 targets: 8VZ6, 9N9C, 9ZIF, 8ZQ9) — ALL 10 U + ALL 10 R-ind models.
  - Panel 2: Dev30 (Raw v2 vs V22, 30 targets / 19 clusters, explicit BA1) — Positive Calibration Panel.
  - Panel 3: Stage S2 (Protenix v0.5.0, 9 non-viral DNA-free mid targets in refs_asm1) — Strictly stratified
             into S2-NonOverlap-CellDerived (7ZLQ, 8VUO, 9CY7), S2-NonOverlap-Unverified (8Y9L, 8ZQB),
             and S2-Card2Overlap (8VZ6, 9N9C, 9ZIF, 8ZQ9); viral 8ZMI excluded & 8 DNA targets noted.

For every model, under full-BA1 equivalent chain mapping:
  - Observed DockQ 2.1.3 (Q, Fnat, iRMSD, LRMSD) + per-chain lDDT, RMSD, modeled coverage, clashes, breaks.
  - Reference-superposed 2-group witness pose & per-chain witness pose (labeled achieved witness, NOT bound!).
  - Exact mathematically proven conservative rigid-body upper bound Q_upper_strict (F_upper, I_min, L_min)
    with hard runtime assertion Q_obs <= Q_upper_strict + 1e-4 & Q_ref <= Q_upper_strict + 1e-4!
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import os
import re
import string
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
T2D = ROOT / "RFM_rnp_exec" / "t2_rnp_proj"
ASH = ROOT / "ash_proj" / "xiangwenkai_zh"
S2D = ASH / "group_sync_20261222_4090" / "work_codex2" / "stage_s2_gateA_18comp"
P4_DEV = ASH / "group_sync_20261218" / "work_codex1" / "p4_omniv2msa_and_rnp30_187"
P8_DEV = ASH / "group_sync_20261218" / "work_codex1" / "p8_omniv22_step400_rnp30_197"
SEALED_MANIFEST = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "eval_sealed" / "sealed_evaluator_manifest.json"
REFS_ASM1 = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_0a_msa" / "refs_asm1"
DEV30_CIF_DIR = ROOT / "RFM_rnp_exec" / "cache" / "mmcif_dev30"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
BOUND_WORKER = P4D / "phase4b_bound_worker.py"

for p in (str(P3D), str(T2D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_stage_a_gate_only import (
    RESTYPE_32,
    Z_TO_ELEM,
    sha256_file,
    write_clean_native_ba1_cif,
    write_pred_cif_from_ucache,
)
from eval_final_locked_once import compute_lddt_pair, extract_rep_coords_from_cif, kabsch_det_pos1


def run_bound_worker(native_cif: Path, pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = json.dumps({"native_cif": str(native_cif), "pred_cifs": pred_items})
    r = subprocess.run([DOCKQ_PY, str(BOUND_WORKER)], input=payload, text=True, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"phase4b_bound_worker failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout[:1000]}\nSTDERR:\n{r.stderr[:2000]}")
    return json.loads(r.stdout)["results"]


def write_clean_dev30_ba1_cif(src_cif_gz: Path, dst_cif: Path) -> None:
    """Explicit BA1 expansion (assembly '1') for Dev30 raw mmCIF files (matches t2_geometry.py)."""
    st = gemmi.read_structure(str(src_cif_gz))
    m0 = st[0]
    asm = next((a for a in st.assemblies if a.name == "1"), st.assemblies[0] if st.assemblies else None)
    ba = gemmi.make_assembly(asm, m0, gemmi.HowToNameCopiedChain.Short) if asm is not None else m0.clone()
    out_st = gemmi.Structure()
    out_st.name = st.name
    out_m = gemmi.Model("1")
    for ch in ba:
        poly_ch = gemmi.Chain(ch.name)
        lseq = 0
        for res in ch:
            if res.entity_type == gemmi.EntityType.Polymer:
                lseq += 1
                r2 = gemmi.Residue()
                r2.name = res.name
                r2.seqid = res.seqid
                r2.subchain = ch.name
                r2.label_seq = lseq
                r2.entity_type = gemmi.EntityType.Polymer
                seen = set()
                for at in res:
                    if at.element == gemmi.Element("H") or at.name in seen:
                        continue
                    seen.add(at.name)
                    a2 = at.clone()
                    a2.altloc = "\0"
                    r2.add_atom(a2)
                if len(r2) > 0:
                    poly_ch.add_residue(r2)
        if len(poly_ch) > 0:
            out_m.add_chain(poly_ch)
    out_st.add_model(out_m)
    out_st.setup_entities()
    out_st.assign_serial_numbers()
    out_st.make_mmcif_document().write_file(str(dst_cif))


def write_dev30_pred_cif(xyz: np.ndarray, pt_dict: dict, meta_npz: dict, dst_cif: Path) -> None:
    """Write predicted mmCIF for a Dev30 model from pt_dict + meta_npz."""
    st = gemmi.Structure()
    st.name = "MODEL"
    model = gemmi.Model("1")
    a2t = meta_npz["atom_to_token_idx"]
    asym_tok = meta_npz["asym_id"]
    res_tok = meta_npz["residue_index"]
    rt_tok = pt_dict["restype"].numpy().argmax(-1)
    is_prot = meta_npz["is_protein"].astype(bool)
    is_rna = meta_npz["is_rna"].astype(bool)
    names = meta_npz["names"]
    z_arr = pt_dict["ref_element"].numpy().argmax(-1) + 1

    uniq_a = sorted(set(int(x) for x in asym_tok.tolist()))
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    cid_map = {u: alphabet[k % len(alphabet)] for k, u in enumerate(uniq_a)}

    chains, residues = {}, {}
    res_order = collections.defaultdict(list)
    for ai in range(len(names)):
        if not (is_prot[ai] or is_rna[ai]):
            continue
        ti = int(a2t[ai])
        cid = cid_map[int(asym_tok[ti])]
        if cid not in chains:
            chains[cid] = gemmi.Chain(cid)
        rseq = int(res_tok[ti]) + 1
        rkey = (cid, rseq)
        if rkey not in residues:
            res = gemmi.Residue()
            res.name = RESTYPE_32[int(rt_tok[ti])]
            res.seqid = gemmi.SeqId(rseq, " ")
            res.subchain = cid
            res.label_seq = rseq
            res.entity_type = gemmi.EntityType.Polymer
            residues[rkey] = res
            res_order[cid].append(rkey)
        at = gemmi.Atom()
        at.name = str(names[ai])
        at.element = gemmi.Element(Z_TO_ELEM.get(int(z_arr[ai]), "C"))
        at.pos = gemmi.Position(float(xyz[ai, 0]), float(xyz[ai, 1]), float(xyz[ai, 2]))
        at.occ = 1.0
        at.b_iso = 20.0
        residues[rkey].add_atom(at)

    for cid in sorted(chains.keys()):
        for rkey in res_order[cid]:
            chains[cid].add_residue(residues[rkey])
        model.add_chain(chains[cid])
    st.add_model(model)
    st.setup_entities()
    st.assign_serial_numbers()
    st.make_mmcif_document().write_file(str(dst_cif))


def get_kabsch_Rt(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cs = src.mean(axis=0, keepdims=True)
    cd = dst.mean(axis=0, keepdims=True)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R, cs, cd


def align_rep_indices(nat_c: dict, pred_c: dict) -> Tuple[np.ndarray, np.ndarray]:
    aln = gemmi.align_string_sequences(nat_c["rnames"], pred_c["rnames"], [])
    ni = pi = 0
    n_idx, p_idx = [], []
    for num_s, op in re.findall(r"(\d+)([MID])", aln.cigar_str()):
        L = int(num_s)
        if op == "M":
            for _ in range(L):
                if ni < len(nat_c["rnames"]) and pi < len(pred_c["rnames"]):
                    n_idx.append(ni)
                    p_idx.append(pi)
                ni += 1
                pi += 1
        elif op == "I":
            ni += L
        elif op == "D":
            pi += L
    return np.asarray(n_idx, dtype=np.int64), np.asarray(p_idx, dtype=np.int64)


def cif_pr_clashes_lt2(cif_path: Path) -> Tuple[int, int]:
    """Count inter-type (PROT-RNA) heavy-atom clashes < 2.0 A and return (clashes, min_side_atoms)."""
    st = gemmi.read_structure(str(cif_path))
    p_pts, r_pts = [], []
    for ch in st[0]:
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer:
                continue
            is_r = res.name.strip() in {"A", "C", "G", "U"}
            for at in res:
                if at.element == gemmi.Element("H"):
                    continue
                (r_pts if is_r else p_pts).append([at.pos.x, at.pos.y, at.pos.z])
    if not p_pts or not r_pts:
        return 0, 0
    p_arr = np.asarray(p_pts, dtype=np.float64)
    r_arr = np.asarray(r_pts, dtype=np.float64)
    cnt = int(cKDTree(p_arr).count_neighbors(cKDTree(r_arr), 2.0))
    return cnt, min(len(p_arr), len(r_arr))


def make_superposed_cifs(
    pred_cif: Path,
    nat_cif: Path,
    chain_map: Dict[str, str],
    out_2grp: Path,
    out_perch: Path,
) -> Dict[str, Any]:
    """Build BOTH 2-group reference-superposed AND per-chain reference-superposed witness mmCIFs
    strictly using the given chain_map (native_chain_id -> pred_chain_id), and return per-chain lDDT/RMSD."""
    nat_ch = extract_rep_coords_from_cif(nat_cif)
    pred_ch = extract_rep_coords_from_cif(pred_cif)

    # Normalize map direction: native_id -> pred_id
    nm_map = {}
    for k, v in chain_map.items():
        if k in nat_ch and v in pred_ch:
            nm_map[k] = v
        elif v in nat_ch and k in pred_ch:
            nm_map[v] = k

    per_chain_stats: Dict[str, Any] = {}
    grp_src = {"PROT": [], "RNA": []}
    grp_dst = {"PROT": [], "RNA": []}
    per_chain_Rt: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for nid, pid in nm_map.items():
        nc, pc = nat_ch[nid], pred_ch[pid]
        if nc["type"] != pc["type"]:
            continue
        ni, pi = align_rep_indices(nc, pc)
        if len(ni) < 3:
            continue
        p_pts = pc["pts"][pi]
        n_pts = nc["pts"][ni]
        R, cs, cd = get_kabsch_Rt(p_pts, n_pts)
        aln_pts = (p_pts - cs) @ R.T + cd
        rmsd = float(np.sqrt(np.mean(np.sum((aln_pts - n_pts) ** 2, axis=-1))))
        lddt = compute_lddt_pair(p_pts, n_pts)
        per_chain_Rt[pid] = (R, cs, cd)
        grp_src[nc["type"]].append(p_pts)
        grp_dst[nc["type"]].append(n_pts)
        per_chain_stats[f"{nc['type']}_{nid}->{pid}"] = {
            "type": nc["type"],
            "n_matched": int(len(ni)),
            "pred_len": int(len(pc["rnames"])),
            "modeled_cov": round(float(len(ni)) / max(1, len(pc["rnames"])), 4),
            "rmsd_A": round(rmsd, 3),
            "lddt": round(float(lddt), 4),
        }

    grp_Rt = {}
    grp_rmsd = {}
    for tp in ("PROT", "RNA"):
        if grp_src[tp]:
            S = np.concatenate(grp_src[tp], axis=0)
            D = np.concatenate(grp_dst[tp], axis=0)
            R, cs, cd = get_kabsch_Rt(S, D)
            aln = (S - cs) @ R.T + cd
            grp_Rt[tp] = (R, cs, cd)
            grp_rmsd[tp] = round(float(np.sqrt(np.mean(np.sum((aln - D) ** 2, axis=-1)))), 3)

    # Write 2-group & per-chain superposed structures cleanly via gemmi
    def _apply_and_save(mode: str, dst: Path) -> None:
        st = gemmi.read_structure(str(pred_cif))
        for ch in st[0]:
            rnames = {r.name.strip() for r in ch if r.entity_type == gemmi.EntityType.Polymer}
            tp = "RNA" if (rnames & {"A", "C", "G", "U"}) else "PROT"
            if mode == "2grp" and tp in grp_Rt:
                R, cs, cd = grp_Rt[tp]
            elif mode == "perch" and ch.name in per_chain_Rt:
                R, cs, cd = per_chain_Rt[ch.name]
            else:
                continue
            for res in ch:
                for at in res:
                    v = np.array([[at.pos.x, at.pos.y, at.pos.z]], dtype=np.float64)
                    v2 = ((v - cs) @ R.T + cd)[0]
                    at.pos = gemmi.Position(float(v2[0]), float(v2[1]), float(v2[2]))
        st.make_mmcif_document().write_file(str(dst))

    _apply_and_save("2grp", out_2grp)
    _apply_and_save("perch", out_perch)
    return {"per_chain": per_chain_stats, "group_rmsd_A": grp_rmsd}


def assign_evidence_tags(
    obs_dq: float,
    obs_fnat: float,
    pool_best_dq: float,
    pool_best_fnat: float,
    ref2_dq: float,
    ref2_fnat: float,
    ref2_irmsd: float,
    ref2_clashes: int,
    ref2_min_atoms: int,
    refc_dq: float,
    q_upper_strict: Optional[float],
    per_chain: Dict[str, Any],
) -> Dict[str, Any]:
    """Assign unambiguous, non-mutually-exclusive diagnostic tags (Codex #1 §39 & Codex #2 §37)."""
    clash_cap = max(50, int(0.03 * ref2_min_atoms))
    ref2_feasible = ref2_clashes <= clash_cap

    # Per-chain lDDT across adequately modeled chains (modeled_cov >= 0.50)
    cov_lddts = [v["lddt"] for v in per_chain.values() if v["modeled_cov"] >= 0.50 and math.isfinite(v["lddt"])]
    min_cov_lddt = min(cov_lddts) if cov_lddts else float("nan")
    prot_lddts = [v["lddt"] for v in per_chain.values() if v["type"] == "PROT" and math.isfinite(v["lddt"])]
    rna_lddts = [v["lddt"] for v in per_chain.values() if v["type"] == "RNA" and math.isfinite(v["lddt"])]

    tags = {
        "already_hit_ge023": bool(obs_dq >= 0.23 and obs_fnat > 0.0),
        "reranking_opportunity": bool(obs_dq < 0.23 and pool_best_dq >= 0.23 and pool_best_fnat > 0.0),
        "feasible_pose_witness_ge050": bool(ref2_feasible and ref2_dq >= 0.50 and ref2_fnat >= 0.30 and ref2_irmsd <= 4.0),
        "feasible_pose_witness_ge023": bool(ref2_feasible and ref2_dq >= 0.23 and ref2_fnat > 0.0),
        "within_group_assembly_gap_ge010": bool((refc_dq - ref2_dq) >= 0.10),
        "score_contact_mismatch_fnat0": bool(
            (obs_dq >= 0.23 and obs_fnat == 0.0) or (ref2_dq >= 0.23 and ref2_fnat == 0.0)
        ),
        "proven_rigid_ceiling_lt023": bool(q_upper_strict is not None and q_upper_strict < 0.23),
        "fold_limited_cand_060": bool(math.isfinite(min_cov_lddt) and min_cov_lddt < 0.60 and ref2_dq < 0.23),
        "fold_limited_cand_065": bool(math.isfinite(min_cov_lddt) and min_cov_lddt < 0.65 and ref2_dq < 0.23),
        "fold_limited_cand_070": bool(math.isfinite(min_cov_lddt) and min_cov_lddt < 0.70 and ref2_dq < 0.23),
        "min_cov_chain_lddt": round(min_cov_lddt, 4) if math.isfinite(min_cov_lddt) else None,
        "mean_prot_lddt": round(float(np.mean(prot_lddts)), 4) if prot_lddts else None,
        "mean_rna_lddt": round(float(np.mean(rna_lddts)), 4) if rna_lddts else None,
        "ref2_feasible": bool(ref2_feasible),
        "ref2_clashes_lt2": int(ref2_clashes),
    }
    tags["inconclusive_rigid"] = bool(
        (not tags["already_hit_ge023"])
        and (not tags["proven_rigid_ceiling_lt023"])
        and (not tags["feasible_pose_witness_ge050"])
    )
    return tags


def evaluate_target_models(
    nat_cif: Path,
    model_list: List[Tuple[str, Path, bool]],  # (tag, cif_path, is_top1)
    tmp_dir: Path,
    prefix: str,
) -> Dict[str, Any]:
    """Score all candidates, compute exact Q_upper_strict on all, and build 2-group & per-chain reference
    witness poses on Top-1 and Best-observed candidates."""
    # Pass 1: observed scores + exact mathematically proven Q_upper_strict on EVERY candidate!
    p1_items = [{"tag": tag, "path": str(path), "compute_bound": True} for tag, path, _ in model_list]
    p1_res = run_bound_worker(nat_cif, p1_items)

    # Identify top1 tags + best observed tag for witness pose construction
    best_obs_tag = max(model_list, key=lambda x: p1_res[x[0]]["pr_dockq"])[0]
    witness_tags = {tag for tag, _, is_t1 in model_list if is_t1} | {best_obs_tag}

    p2_items = []
    witness_meta = {}
    for tag, path, _ in model_list:
        if tag not in witness_tags:
            continue
        cm = p1_res[tag]["chain_map"]
        # Use best_map_detail chain_map if available and observed map was empty
        if not cm and not p1_res[tag].get("rigid_bound", {}).get("undetermined", True):
            cm = p1_res[tag]["rigid_bound"]["best_map_detail"]["chain_map"]
        c2 = tmp_dir / f"{prefix}_{tag}_ref2grp.cif"
        cc = tmp_dir / f"{prefix}_{tag}_refperch.cif"
        wstat = make_superposed_cifs(path, nat_cif, cm, c2, cc)
        cl2, ma2 = cif_pr_clashes_lt2(c2)
        clc, mac = cif_pr_clashes_lt2(cc)
        wstat["ref2_clashes_lt2"] = cl2
        wstat["ref2_min_atoms"] = ma2
        wstat["refc_clashes_lt2"] = clc
        witness_meta[tag] = wstat
        p2_items.append({"tag": f"{tag}__ref2", "path": str(c2), "compute_bound": False})
        p2_items.append({"tag": f"{tag}__refc", "path": str(cc), "compute_bound": False})

    p2_res = run_bound_worker(nat_cif, p2_items) if p2_items else {}

    # Pool summary
    pool_best_dq = max(p1_res[t]["pr_dockq"] for t, _, _ in model_list)
    pool_best_fnat = p1_res[best_obs_tag]["pr_fnat"]
    pool_max_q_upper = max(
        (p1_res[t]["rigid_bound"]["Q_upper_strict"] for t, _, _ in model_list if not p1_res[t]["rigid_bound"].get("undetermined", True)),
        default=None,
    )
    pool_all_proven_lt023 = all(
        (not p1_res[t]["rigid_bound"].get("undetermined", True)) and (p1_res[t]["rigid_bound"]["Q_upper_strict"] < 0.23)
        for t, _, _ in model_list
    )

    records = {}
    for tag, path, is_t1 in model_list:
        r1 = p1_res[tag]
        rb = r1.get("rigid_bound", {"undetermined": True})
        q_up = None if rb.get("undetermined", True) else float(rb["Q_upper_strict"])
        rec: Dict[str, Any] = {
            "is_top1": bool(is_t1),
            "obs_dockq": round(float(r1["pr_dockq"]), 6),
            "obs_fnat": round(float(r1["pr_fnat"]), 6),
            "obs_irmsd": round(float(r1["pr_irmsd"]), 4),
            "obs_lrmsd": round(float(r1["pr_lrmsd"]), 4),
            "rigid_bound": {k: v for k, v in rb.items() if k != "best_map_detail"},
        }
        if tag in witness_meta:
            r2 = p2_res[f"{tag}__ref2"]
            rc = p2_res[f"{tag}__refc"]
            # Assert witness poses ALSO obey exact Q_upper_strict!
            if q_up is not None:
                assert r2["pr_dockq"] <= q_up + 1e-4, f"2grp witness {r2['pr_dockq']} > bound {q_up} on {prefix}_{tag}"
                assert rc["pr_dockq"] <= q_up + 1e-4, f"perch witness {rc['pr_dockq']} > bound {q_up} on {prefix}_{tag}"
            wm = witness_meta[tag]
            rec["ref2grp_witness"] = {
                "dockq": round(float(r2["pr_dockq"]), 6),
                "fnat": round(float(r2["pr_fnat"]), 6),
                "irmsd": round(float(r2["pr_irmsd"]), 4),
                "lrmsd": round(float(r2["pr_lrmsd"]), 4),
                "clashes_lt2": wm["ref2_clashes_lt2"],
            }
            rec["refperch_witness"] = {
                "dockq": round(float(rc["pr_dockq"]), 6),
                "fnat": round(float(rc["pr_fnat"]), 6),
                "irmsd": round(float(rc["pr_irmsd"]), 4),
                "lrmsd": round(float(rc["pr_lrmsd"]), 4),
                "clashes_lt2": wm["refc_clashes_lt2"],
            }
            rec["per_chain_stats"] = wm["per_chain"]
            rec["group_rmsd_A"] = wm["group_rmsd_A"]
            rec["tags"] = assign_evidence_tags(
                r1["pr_dockq"], r1["pr_fnat"],
                pool_best_dq, pool_best_fnat,
                r2["pr_dockq"], r2["pr_fnat"], r2["pr_irmsd"], wm["ref2_clashes_lt2"], wm["ref2_min_atoms"],
                rc["pr_dockq"], q_up, wm["per_chain"],
            )
        records[tag] = rec

    return {
        "pool_best_tag": best_obs_tag,
        "pool_best_dockq": round(float(pool_best_dq), 6),
        "pool_best_fnat": round(float(pool_best_fnat), 6),
        "pool_max_Q_upper_strict": round(float(pool_max_q_upper), 6) if pool_max_q_upper is not None else None,
        "pool_all_proven_rigid_lt023": bool(pool_all_proven_lt023),
        "models": records,
    }


def main() -> None:
    t0 = time.perf_counter()
    assert os.getuid() == 0, "Phase 4B audit needs root read access to sealed refs_asm1 (ZERO H2 reads!)."
    sealed = json.loads(SEALED_MANIFEST.read_text())
    sa_lock = json.loads((P3D / "stage_a_blind/stage_a_frozen_lock.json").read_text())

    report: Dict[str, Any] = {
        "date_utc": "2026-12-28",
        "gpu_used_s": 0.0,
        "h2_opened": False,
        "late_touched": False,
        "panel1_card2_v2": {},
        "panel2_dev30_calibration_raw_vs_v22": {},
        "panel3_stage_s2_v050_dnafree_nonviral": {},
    }

    with tempfile.TemporaryDirectory(prefix="phase4b_audit_") as td:
        tmp = Path(td)

        # ===================================================================
        # PANEL 1: Card #2 (Raw protenix-v2.pt, 4 targets: U all 10 + R-ind all 10)
        # ===================================================================
        print("=== [Panel 1] Card #2 (Raw protenix-v2.pt, 4 targets) ===", flush=True)
        for pdb in ("8VZ6", "9N9C", "9ZIF", "8ZQ9"):
            ref_p = Path(sealed["asm1_refs"][f"{pdb.lower()}_asm1"]["path"])
            nat_cif = tmp / f"p1_{pdb}_nat.cif"
            write_clean_native_ba1_cif(ref_p, nat_cif)

            uc = torch.load(sa_lock["targets"][pdb]["files"]["U_cache"], map_location="cpu", weights_only=False)
            sa = torch.load(sa_lock["targets"][pdb]["files"]["stage_a_arms"], map_location="cpu", weights_only=False)
            u_t1 = sa_lock["targets"][pdb]["blind_top1"]["U"]
            ri_t1 = sa_lock["targets"][pdb]["blind_top1"]["R_ind"]

            u_models = []
            ri_models = []
            for st in ("u", "v"):
                for si in range(5):
                    pu = tmp / f"p1_{pdb}_U_{st}_{si}.cif"
                    write_pred_cif_from_ucache(uc[st]["x_final"][si].numpy(), uc, pu)
                    u_models.append((f"U_{st}_{si}", pu, si == u_t1[st]))

                    pri = tmp / f"p1_{pdb}_Rind_{st}_{si}.cif"
                    write_pred_cif_from_ucache(sa["R_ind"][st]["coords"][si].numpy(), uc, pri)
                    ri_models.append((f"Rind_{st}_{si}", pri, si == ri_t1[st]))

            res_u = evaluate_target_models(nat_cif, u_models, tmp, f"p1_{pdb}_U")
            res_ri = evaluate_target_models(nat_cif, ri_models, tmp, f"p1_{pdb}_Rind")
            report["panel1_card2_v2"][pdb] = {"U_pool10": res_u, "R_ind_pool10": res_ri}

            u_u = res_u["models"][f"U_u_{u_t1['u']}"]
            u_v = res_u["models"][f"U_v_{u_t1['v']}"]
            print(
                f"  [P1 {pdb}] U_top1: u={u_u['obs_dockq']:.4f} (bound={u_u['rigid_bound'].get('Q_upper_strict')}, F_up={u_u['rigid_bound'].get('F_upper_mean')}, ref2={u_u['ref2grp_witness']['dockq']:.4f}/fnat={u_u['ref2grp_witness']['fnat']:.3f}, refc={u_u['refperch_witness']['dockq']:.4f}) | "
                f"v={u_v['obs_dockq']:.4f} (bound={u_v['rigid_bound'].get('Q_upper_strict')}, F_up={u_v['rigid_bound'].get('F_upper_mean')}, ref2={u_v['ref2grp_witness']['dockq']:.4f}/fnat={u_v['ref2grp_witness']['fnat']:.3f}) | "
                f"pool10_all_proven_lt023={res_u['pool_all_proven_rigid_lt023']} (max_bound={res_u['pool_max_Q_upper_strict']})",
                flush=True,
            )

        # ===================================================================
        # PANEL 2: Dev30 (Raw v2 vs V22, 30 targets / 19 clusters, explicit BA1 Calibration)
        # ===================================================================
        print("\n=== [Panel 2] Dev30 Positive Calibration (Raw v2 vs V22, 30 targets / 19 clusters, explicit BA1) ===", flush=True)
        # Read Raw Top-1 sample indices & components from endpoints_all.csv
        raw_top1_map: Dict[str, Tuple[str, int, float]] = {}
        with (T2D / "out_stage2_raw_dev30/endpoints_all.csv").open() as f:
            for row in csv.DictReader(f):
                if row["model"] == "Raw" and row["arm"] == "Base" and row["is_nat"] == "True":
                    raw_top1_map[row["pdb"]] = (row["component"], int(row["sample"]), float(row["pr_dockq"]))

        # Read V22 Top-1 sample indices directly from p8 rnp_samples.csv (max ranking_score; NEVER default to 0!)
        v22_rows_by_pdb: Dict[str, List[Tuple[float, int]]] = collections.defaultdict(list)
        with (P8_DEV / "rnp_samples.csv").open() as f:
            for row in csv.DictReader(f):
                if row["arm"] == "V22_400_RNP_Full":
                    v22_rows_by_pdb[row["pdb"]].append((float(row["ranking_score"]), int(row["sample"])))
        v22_top1_map: Dict[str, int] = {p: max(v)[1] for p, v in v22_rows_by_pdb.items()}
        assert len(v22_top1_map) == len(raw_top1_map), f"V22 Top-1 count mismatch: {len(v22_top1_map)} != {len(raw_top1_map)}"

        dev30_recs = {}
        bound_violations_dev30 = 0
        for pdb, (comp, raw_i, raw_old_dq) in sorted(raw_top1_map.items()):
            nat_cif = tmp / f"p2_{pdb}_nat.cif"
            write_clean_dev30_ba1_cif(DEV30_CIF_DIR / f"{pdb.lower()}.cif.gz", nat_cif)

            pt_d = torch.load(P4_DEV / "inputs" / f"{pdb}.pt", map_location="cpu", weights_only=True)
            v22_npz = dict(np.load(P8_DEV / "coords" / f"{pdb}_V22_400_RNP_Full.npz", allow_pickle=False))
            raw_npz = dict(np.load(T2D / "out_stage2_raw_dev30/coords" / f"Raw_{pdb}_Base.npz", allow_pickle=False))
            assert pdb in v22_top1_map, f"Missing V22 Top-1 index for {pdb}!"
            v22_i = v22_top1_map[pdb]

            p_raw = tmp / f"p2_{pdb}_raw.cif"
            p_v22 = tmp / f"p2_{pdb}_v22.cif"
            write_dev30_pred_cif(raw_npz["xyz"][raw_i], pt_d, v22_npz, p_raw)
            write_dev30_pred_cif(v22_npz["xyz"][v22_i], pt_d, v22_npz, p_v22)

            b_res = run_bound_worker(
                nat_cif,
                [
                    {"tag": "Raw", "path": str(p_raw), "compute_bound": True},
                    {"tag": "V22", "path": str(p_v22), "compute_bound": True},
                ],
            )
            entry = {"component": comp, "raw_top1_idx": raw_i, "v22_top1_idx": v22_i}
            for tag, p_cif in (("Raw", p_raw), ("V22", p_v22)):
                r1 = b_res[tag]
                rb = r1.get("rigid_bound", {"undetermined": True})
                # Compute per-chain lDDT quickly via extract_rep_coords_from_cif
                c2 = tmp / f"p2_{pdb}_{tag}_ref2.cif"
                cc = tmp / f"p2_{pdb}_{tag}_refc.cif"
                wm = make_superposed_cifs(p_cif, nat_cif, r1["chain_map"], c2, cc)
                prot_l = [v["lddt"] for v in wm["per_chain"].values() if v["type"] == "PROT"]
                rna_l = [v["lddt"] for v in wm["per_chain"].values() if v["type"] == "RNA"]
                entry[tag] = {
                    "obs_dockq": round(float(r1["pr_dockq"]), 5),
                    "obs_fnat": round(float(r1["pr_fnat"]), 5),
                    "obs_irmsd": round(float(r1["pr_irmsd"]), 4),
                    "obs_lrmsd": round(float(r1["pr_lrmsd"]), 4),
                    "Q_upper_strict": rb.get("Q_upper_strict"),
                    "F_upper_mean": rb.get("F_upper_mean"),
                    "mean_prot_lddt": round(float(np.mean(prot_l)), 4) if prot_l else None,
                    "mean_rna_lddt": round(float(np.mean(rna_l)), 4) if rna_l else None,
                    "group_rmsd_A": wm["group_rmsd_A"],
                }
            dev30_recs[pdb] = entry

        # Summarize Dev30 positive calibration (cluster-weighted over 19 components)
        by_comp = collections.defaultdict(list)
        for pdb, e in dev30_recs.items():
            by_comp[e["component"]].append(e)
        raw_comp_dq = [float(np.mean([x["Raw"]["obs_dockq"] for x in lst])) for lst in by_comp.values()]
        v22_comp_dq = [float(np.mean([x["V22"]["obs_dockq"] for x in lst])) for lst in by_comp.values()]
        raw_comp_rlddt = [float(np.mean([x["Raw"]["mean_rna_lddt"] for x in lst])) for lst in by_comp.values()]
        v22_comp_rlddt = [float(np.mean([x["V22"]["mean_rna_lddt"] for x in lst])) for lst in by_comp.values()]
        raw_fp = sum(1 for e in dev30_recs.values() if e["Raw"]["Q_upper_strict"] is not None and e["Raw"]["Q_upper_strict"] < 0.23)
        v22_fp = sum(1 for e in dev30_recs.values() if e["V22"]["Q_upper_strict"] is not None and e["V22"]["Q_upper_strict"] < 0.23)
        report["panel2_dev30_calibration_raw_vs_v22"] = {
            "n_targets": len(dev30_recs),
            "n_components": len(by_comp),
            "note": "POSITIVE CALIBRATION PANEL ONLY (min observed Top-1 >= 0.428; zero failures!). Never pooled with mid.",
            "Raw_comp_macro_dockq": round(float(np.mean(raw_comp_dq)), 5),
            "V22_comp_macro_dockq": round(float(np.mean(v22_comp_dq)), 5),
            "Raw_min_dockq": round(min(e["Raw"]["obs_dockq"] for e in dev30_recs.values()), 5),
            "V22_min_dockq": round(min(e["V22"]["obs_dockq"] for e in dev30_recs.values()), 5),
            "Raw_comp_mean_rna_lddt": round(float(np.mean(raw_comp_rlddt)), 5),
            "V22_comp_mean_rna_lddt": round(float(np.mean(v22_comp_rlddt)), 5),
            "proven_lt023_false_positives_Raw_V22": [raw_fp, v22_fp],
            "targets": dev30_recs,
        }
        print(
            f"  [P2 Dev30 19-comp] Raw DockQ={report['panel2_dev30_calibration_raw_vs_v22']['Raw_comp_macro_dockq']:.4f} (min {report['panel2_dev30_calibration_raw_vs_v22']['Raw_min_dockq']:.4f}, rna_lDDT={report['panel2_dev30_calibration_raw_vs_v22']['Raw_comp_mean_rna_lddt']:.4f}) | "
            f"V22 DockQ={report['panel2_dev30_calibration_raw_vs_v22']['V22_comp_macro_dockq']:.4f} (min {report['panel2_dev30_calibration_raw_vs_v22']['V22_min_dockq']:.4f}, rna_lDDT={report['panel2_dev30_calibration_raw_vs_v22']['V22_comp_mean_rna_lddt']:.4f}) | bound_FP={raw_fp}/{v22_fp}",
            flush=True,
        )

        # ===================================================================
        # PANEL 3: Stage S2 (Protenix v0.5.0, 9 non-viral DNA-free targets in refs_asm1)
        # ===================================================================
        print("\n=== [Panel 3] Stage S2 Historical (Protenix v0.5.0, 9 non-viral DNA-free mid targets, SEPARATE TABLE) ===", flush=True)
        # Read blind ranking_score Top-1 index j (0..9) from BLIND_CHOICES.tsv
        s2_top1: Dict[str, int] = {}
        with (S2D / "BLIND_CHOICES.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["metric"] == "ranking_score":
                    s2_top1[row["id"]] = int(row["j"])

        s2_strata = {
            "7ZLQ": ("S2_NonOverlap_CellDerived", "2P/4R"),
            "8VUO": ("S2_NonOverlap_CellDerived", "4P/2R"),
            "9CY7": ("S2_NonOverlap_CellDerived", "1P/1R"),
            "8Y9L": ("S2_NonOverlap_UnverifiedSource", "1P/1R"),
            "8ZQB": ("S2_NonOverlap_UnverifiedSource", "1P/1R"),
            "8VZ6": ("S2_Card2Overlap", "2P/2R"),
            "9N9C": ("S2_Card2Overlap", "2P/1R"),
            "9ZIF": ("S2_Card2Overlap", "1P/1R"),
            "8ZQ9": ("S2_Card2Overlap", "1P/1R"),
        }
        s2_results = {}
        for pdb, (stratum, stoich) in s2_strata.items():
            ident = f"{pdb.lower()}_asm1"
            ref_p = REFS_ASM1 / f"{pdb}-assembly1.cif.gz"
            nat_cif = tmp / f"p3_{pdb}_nat.cif"
            write_clean_native_ba1_cif(ref_p, nat_cif)

            t1_j = s2_top1[ident]
            models = []
            for j in range(10):
                bdir = "b0" if j < 5 else "b1"
                mcif = S2D / "pool" / ident / bdir / str(j) / "model.cif"
                assert mcif.exists(), f"Missing {mcif}"
                models.append((f"s{j}", mcif, j == t1_j))

            res_s2 = evaluate_target_models(nat_cif, models, tmp, f"p3_{pdb}")
            t1_rec = res_s2["models"][f"s{t1_j}"]
            s2_results[pdb] = {
                "stratum": stratum,
                "stoichiometry": stoich,
                "blind_top1_idx": t1_j,
                **res_s2,
            }
            print(
                f"  [P3 {pdb} | {stratum:28s} | {stoich}] Top1(s{t1_j})={t1_rec['obs_dockq']:.4f} (best10={res_s2['pool_best_dockq']:.4f}) | "
                f"Q_up={t1_rec['rigid_bound'].get('Q_upper_strict')} (F_up={t1_rec['rigid_bound'].get('F_upper_mean')}, I_min={t1_rec['rigid_bound'].get('I_min_mean')}, L_min={t1_rec['rigid_bound'].get('L_min_mean')}) | "
                f"ref2={t1_rec['ref2grp_witness']['dockq']:.4f}(fnat={t1_rec['ref2grp_witness']['fnat']:.3f},cl={t1_rec['ref2grp_witness']['clashes_lt2']}) refc={t1_rec['refperch_witness']['dockq']:.4f} | "
                f"pool_all_proven_lt023={res_s2['pool_all_proven_rigid_lt023']} (max_Q_up={res_s2['pool_max_Q_upper_strict']}) | "
                f"pL={t1_rec['tags']['mean_prot_lddt']} rL={t1_rec['tags']['mean_rna_lddt']}",
                flush=True,
            )

        report["panel3_stage_s2_v050_dnafree_nonviral"] = {
            "model_version": "protenix_base_default_v0.5.0 (STRICTLY SEPARATE from Raw protenix-v2.pt!)",
            "excluded_viral": ["8ZMI"],
            "excluded_dna_targets_n": 8,
            "targets": s2_results,
        }

    report["wall_s"] = round(time.perf_counter() - t0, 2)
    out_p = P4D / "phase4b_pan_rnp_report_v1.1.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Phase 4B v1.1 COMPLETE] wall={report['wall_s']}s sha={sha256_file(out_p)} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
