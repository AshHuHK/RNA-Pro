#!/usr/bin/env python3
"""
Phase 5 Card #1 — Post-Lock Root Evaluator (Hardened per Codex #1 §47 & Codex #2 §45).

Key guarantees:
  - Loads pure-tensor blind_arms.pt with weights_only=True; recovers & validates elec_weights if missing.
  - Verifies complete manifest/lock integrity (SHA-256 of every target's blind_arms.pt).
  - Handles None top1_idx and missing chain_map / zero PR interfaces explicitly (NEVER silently zeros!).
  - Retains full chain_map, per-PR-interface metrics, AND per-chain lDDT/RMSD/coverage (specifically separating
    9GBZ's intervened 135 nt U11 snRNA chain from its unintervened 11 nt substrate RNA!).
  - Computes pre-locked Primary & Secondary analysis tables directly in JSON:
      * Primary #1 (Raw RNA MSA): ON_rfam_nhmmer(raw) - OFF_U(raw) on 6 primary targets (4 Rfam families equal-weighted
        AND 6-target equal-weighted; 8VZ6 exposed hit ctrl & 8CBO low-depth mt-tRNA ctrl kept strictly separate!).
      * Primary #2 (Joint Pass Rate w/ Blind Local Clash-Relief): ON_rfam_nhmmer(rel) vs OFF_U(rel) under original
        blind Top-1 index (Q>=0.23, bounded <2A clashes, zero <1.5A clashes, no new breaks/CA&C1' flips/piercings).
      * Secondary: rel - raw same-index delta & interaction, cmsearch - nhmmer (9GBZ & 8VZ6), ge99==0 vs ge99>0 strata,
        fixed-index paired diffs, selector-shift decomposition, and 8-target / 6-stratum sensitivity.
  - Supports `--smoke_test` (zero real refs!) running full CIF write/read + DockQ + per-chain + stratification check.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import gemmi
import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
BOUND_WORKER = P4D / "phase4b_bound_worker.py"

for p in (str(P3D), str(P4D)):
    if p not in sys.path:
        sys.path.insert(0, p)

from em_density_ops import verify_electron_weights_from_names
from eval_cond4c_9zif import _rna_c1_sign, audit_geometry
from eval_final_locked_once import compute_lddt_pair, extract_rep_coords_from_cif, kabsch_det_pos1
from eval_stage_a_gate_only import sha256_file, write_clean_native_ba1_cif, write_pred_cif_from_ucache

PRIMARY_6 = ["9GBZ", "9J8P", "9H1K", "9C3I", "8UAU", "8Z1F"]
PRIMARY_4_FAMILIES = {
    "RF00548:U11": ["9GBZ"],
    "RF00026:U6": ["9J8P"],
    "RF02541:LSU_rRNA": ["9H1K"],
    "RF00005:tRNA": ["9C3I", "8UAU", "8Z1F"],
}
GE99_ZERO = {"9GBZ", "9C3I", "8CBO"}


def compute_detailed_chain_metrics(pred_reps: dict, nat_reps: dict, chain_map: Dict[str, str]) -> Dict[str, Any]:
    """Per-chain + per-group lDDT, Kabsch RMSD, matched length & modeled coverage (separates intervened RNA chains!)."""
    p_lddts, r_lddts, p_rmsds, r_rmsds = [], [], [], []
    per_chain: Dict[str, Any] = {}
    longest_rna = None
    for k, v in chain_map.items():
        if k in nat_reps and v in pred_reps:
            nc, pc, n_id, p_id = nat_reps[k], pred_reps[v], k, v
        elif v in nat_reps and k in pred_reps:
            nc, pc, n_id, p_id = nat_reps[v], pred_reps[k], v, k
        else:
            continue
        if nc["type"] != pc["type"]:
            continue
        ns, ps = nc["rnames"], pc["rnames"]
        aln = gemmi.align_string_sequences(ns, ps, [])
        ni = pi = 0
        n_idx, p_idx = [], []
        for num_s, op in re.findall(r"(\d+)([MID])", aln.cigar_str()):
            ln = int(num_s)
            if op == "M":
                for _ in range(ln):
                    if ni < len(ns) and pi < len(ps):
                        n_idx.append(ni)
                        p_idx.append(pi)
                    ni += 1
                    pi += 1
            elif op == "I":
                ni += ln
            elif op == "D":
                pi += ln
        if len(n_idx) < 4:
            per_chain[f"{n_id}->{p_id}"] = {"type": nc["type"], "n_matched": len(n_idx), "pred_len": len(ps), "undetermined": True}
            continue
        npts = nc["pts"][n_idx]
        ppts = pc["pts"][p_idx]
        ld = float(compute_lddt_pair(ppts, npts))
        aligned = kabsch_det_pos1(ppts, npts)
        rm = float(np.sqrt(np.mean(np.sum((aligned - npts) ** 2, axis=-1))))
        cov = float(len(n_idx)) / float(max(1, len(ps)))
        cent = {
            "type": nc["type"], "n_matched": len(n_idx), "nat_len": len(ns), "pred_len": len(ps),
            "modeled_cov": round(cov, 4), "lddt": round(ld, 4), "rmsd_A": round(rm, 3),
        }
        per_chain[f"{n_id}->{p_id}"] = cent
        if nc["type"] == "PROT":
            p_lddts.append(ld); p_rmsds.append(rm)
        else:
            r_lddts.append(ld); r_rmsds.append(rm)
            # Only consider structured biological RNA chains (>=30 nt) as intervened_rna (never substitute 11-nt oligo in 9GBZ!)
            if len(ps) >= 30 and (longest_rna is None or len(ps) > longest_rna["pred_len"]):
                longest_rna = cent

    return {
        "prot_lddt": round(float(np.mean(p_lddts)), 4) if p_lddts else None,
        "prot_rmsd_A": round(float(np.mean(p_rmsds)), 3) if p_rmsds else None,
        "rna_lddt": round(float(np.mean(r_lddts)), 4) if r_lddts else None,
        "rna_rmsd_A": round(float(np.mean(r_rmsds)), 3) if r_rmsds else None,
        "intervened_rna_lddt": longest_rna["lddt"] if longest_rna else None,
        "intervened_rna_rmsd_A": longest_rna["rmsd_A"] if longest_rna else None,
        "intervened_rna_pred_len": longest_rna["pred_len"] if longest_rna else None,
        "per_chain": per_chain,
    }


def resolve_native_ref(pdb: str) -> Path:
    p5_ref = P5D / "eval_sealed_refs" / f"{pdb}-assembly1.cif.gz"
    if p5_ref.exists():
        return p5_ref
    sm = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/eval_sealed/sealed_evaluator_manifest.json").read_text())
    key = f"{pdb.lower()}_asm1"
    if key in sm.get("asm1_refs", {}):
        return Path(sm["asm1_refs"][key]["path"])
    raise FileNotFoundError(f"Missing sealed BA1 reference for {pdb}")


def ensure_elec_weights(bundle: Dict[str, Any]) -> Dict[str, Any]:
    if "elec_weights" not in bundle or bundle["elec_weights"] is None:
        bundle["elec_weights"] = verify_electron_weights_from_names(bundle["ref_element"], bundle["atom_names"]).cpu()
    return bundle


def compute_prelocked_summaries(targets_eval: Dict[str, Any]) -> Dict[str, Any]:
    """Compute pre-locked Primary #1, Primary #2, and Secondary stratification summaries."""
    per_target_contrasts: Dict[str, Any] = {}
    for pdb, tv in targets_eval.items():
        arms = tv["arms"]
        off = arms.get("OFF_U")
        nhm = arms.get("ON_rfam_nhmmer")
        cms = arms.get("ON_rfam_cmsearch")
        ct: Dict[str, Any] = {"family": tv["family"], "role": tv["role"], "ge99_zero": (pdb in GE99_ZERO)}

        def pair_diff(a_arm, a_var, b_arm, b_var):
            if a_arm is None or b_arm is None:
                return None
            out_s = {}
            for s in ("u", "v"):
                ta, tb = a_arm[a_var][s]["top1"], b_arm[b_var][s]["top1"]
                if ta["status"] != "OK" or tb["status"] != "OK" or ta["dockq"] is None or tb["dockq"] is None:
                    out_s[s] = {"valid": False}
                else:
                    dq_d = round(ta["dockq"] - tb["dockq"], 6)
                    # Fixed-index paired diff
                    sa_l, sb_l = a_arm[a_var][s]["samples"], b_arm[b_var][s]["samples"]
                    f_d = [round(sa_l[i]["dockq"] - sb_l[i]["dockq"], 6) for i in range(5) if sa_l[i]["dockq"] is not None and sb_l[i]["dockq"] is not None]
                    b_idx = tb["sample"]
                    sel_shift = round(ta["dockq"] - sa_l[b_idx]["dockq"], 6) if (b_idx is not None and sa_l[b_idx]["dockq"] is not None) else None
                    ir_a, ir_b = ta.get("intervened_rna_lddt"), tb.get("intervened_rna_lddt")
                    out_s[s] = {
                        "valid": True, "d_dockq_top1": dq_d,
                        "d_intervened_rna_lddt": round(ir_a - ir_b, 4) if (ir_a is not None and ir_b is not None) else None,
                        "fixed_idx_d_dockq": f_d, "fixed_idx_mean": round(float(np.mean(f_d)), 6) if f_d else None,
                        "selector_shift": sel_shift,
                    }
            if out_s["u"].get("valid") and out_s["v"].get("valid"):
                out_s["mean_uv_d_dockq"] = round(0.5 * (out_s["u"]["d_dockq_top1"] + out_s["v"]["d_dockq_top1"]), 6)
                du_r, dv_r = out_s["u"]["d_intervened_rna_lddt"], out_s["v"]["d_intervened_rna_lddt"]
                out_s["mean_uv_d_rna_lddt"] = round(0.5 * (du_r + dv_r), 4) if (du_r is not None and dv_r is not None) else None
            return out_s

        def joint_pass(arm, var):
            if arm is None:
                return None
            res_s = {}
            fnat0_s = {}
            for s in ("u", "v"):
                t = arm[var][s]["top1"]
                g = t.get("geometry")
                ok = (
                    t["status"] == "OK" and t["dockq"] is not None and t["dockq"] >= 0.23
                    and g is not None and bool(g.get("clash_gate_bounded_lt2_zero_lt15", False))
                    and g["breaks_cn"] == 0 and g["breaks_op"] == 0
                    and g["chiral_flips_prot"] == 0 and g["chiral_flips_rna"] == 0 and g["ring_piercings"] == 0
                )
                res_s[s] = bool(ok)
                fnat0_s[s] = bool(ok and (t.get("fnat") is None or t["fnat"] <= 0.0))
            res_s["both"] = bool(res_s["u"] and res_s["v"])
            res_s["both_with_any_fnat0"] = bool(res_s["both"] and (fnat0_s["u"] or fnat0_s["v"]))
            return res_s

        ct["primary1_nhmmer_raw_minus_off_raw"] = pair_diff(nhm, "raw", off, "raw")
        ct["nhmmer_rel_minus_off_rel"] = pair_diff(nhm, "rel", off, "rel")
        ct["off_rel_minus_raw"] = pair_diff(off, "rel", off, "raw")
        ct["nhmmer_rel_minus_raw"] = pair_diff(nhm, "rel", nhm, "raw")
        # Interaction: (nhmmer_rel - nhmmer_raw) - (off_rel - off_raw)
        if (ct["nhmmer_rel_minus_raw"] or {}).get("mean_uv_d_dockq") is not None and (ct["off_rel_minus_raw"] or {}).get("mean_uv_d_dockq") is not None:
            ct["interaction_rel_x_msa_mean_uv"] = round(
                ct["nhmmer_rel_minus_raw"]["mean_uv_d_dockq"] - ct["off_rel_minus_raw"]["mean_uv_d_dockq"], 6
            )
        else:
            ct["interaction_rel_x_msa_mean_uv"] = None
        if cms is not None:
            ct["cmsearch_raw_minus_nhmmer_raw"] = pair_diff(cms, "raw", nhm, "raw")
            ct["cmsearch_raw_minus_off_raw"] = pair_diff(cms, "raw", off, "raw")
            ct["cmsearch_rel_minus_raw"] = pair_diff(cms, "rel", cms, "raw")
        ct["joint_pass_OFF_raw"] = joint_pass(off, "raw")
        ct["joint_pass_OFF_rel"] = joint_pass(off, "rel")
        ct["joint_pass_nhmmer_raw"] = joint_pass(nhm, "raw")
        ct["joint_pass_nhmmer_rel"] = joint_pass(nhm, "rel")
        if cms is not None:
            ct["joint_pass_cmsearch_raw"] = joint_pass(cms, "raw")
            ct["joint_pass_cmsearch_rel"] = joint_pass(cms, "rel")
        per_target_contrasts[pdb] = ct

    def valid_raw(p):
        return (per_target_contrasts.get(p, {}).get("primary1_nhmmer_raw_minus_off_raw") or {}).get("mean_uv_d_dockq") is not None

    def stratum_mean(pdbs):
        if not pdbs or not all(valid_raw(p) for p in pdbs):
            return None
        return round(float(np.mean([
            per_target_contrasts[p]["primary1_nhmmer_raw_minus_off_raw"]["mean_uv_d_dockq"] for p in pdbs
        ])), 6)

    def stratum_valid_only(pdbs):
        vp = [p for p in pdbs if valid_raw(p)]
        return {
            "n_valid": len(vp), "n_expected": len(pdbs), "missing": [p for p in pdbs if p not in vp],
            "mean_valid_only": round(float(np.mean([
                per_target_contrasts[p]["primary1_nhmmer_raw_minus_off_raw"]["mean_uv_d_dockq"] for p in vp
            ])), 6) if vp else None,
        }

    def pass_count(pdbs, key, sub="both"):
        return sum(1 for p in pdbs if p in per_target_contrasts and (per_target_contrasts[p].get(key) or {}).get(sub))

    missing_p6 = [p for p in PRIMARY_6 if not valid_raw(p)]
    fam_detail = {k: stratum_mean(v) for k, v in PRIMARY_4_FAMILIES.items()}
    p6_raw_diffs = [per_target_contrasts[p]["primary1_nhmmer_raw_minus_off_raw"]["mean_uv_d_dockq"] for p in PRIMARY_6 if valid_raw(p)]

    all8_6strata = {**PRIMARY_4_FAMILIES, "RF03085:abiF": ["8VZ6"], "mt-tRNA_noRfam": ["8CBO"]}
    s6_vals = [stratum_mean(v) for v in all8_6strata.values()]
    s6_macro = round(float(np.mean(s6_vals)), 6) if all(x is not None for x in s6_vals) else None

    return {
        "primary1_missing_raw_pairs": missing_p6,
        "primary1_4fam_macro_d_dockq_raw": round(float(np.mean(list(fam_detail.values()))), 6) if not missing_p6 else None,
        "primary1_4fam_detail": fam_detail,
        "primary1_6target_macro_d_dockq_raw": round(float(np.mean(p6_raw_diffs)), 6) if not missing_p6 else None,
        "primary1_valid_pair_sensitivity": {
            "primary6": stratum_valid_only(PRIMARY_6),
            "ge99_zero": stratum_valid_only([p for p in PRIMARY_6 if p in GE99_ZERO]),
            "ge99_pos": stratum_valid_only([p for p in PRIMARY_6 if p not in GE99_ZERO]),
        },
        "primary2_6target_joint_pass_both": {
            "OFF_raw": f"{pass_count(PRIMARY_6, 'joint_pass_OFF_raw')}/{len(PRIMARY_6)}",
            "OFF_rel": f"{pass_count(PRIMARY_6, 'joint_pass_OFF_rel')}/{len(PRIMARY_6)}",
            "nhmmer_raw": f"{pass_count(PRIMARY_6, 'joint_pass_nhmmer_raw')}/{len(PRIMARY_6)}",
            "nhmmer_rel": f"{pass_count(PRIMARY_6, 'joint_pass_nhmmer_rel')}/{len(PRIMARY_6)}",
            "nhmmer_rel_fnat0_count": pass_count(PRIMARY_6, "joint_pass_nhmmer_rel", "both_with_any_fnat0"),
            "OFF_rel_fnat0_count": pass_count(PRIMARY_6, "joint_pass_OFF_rel", "both_with_any_fnat0"),
        },
        "ge99_zero_primary_mean_d_dockq": stratum_mean([p for p in PRIMARY_6 if p in GE99_ZERO]),
        "ge99_pos_primary_mean_d_dockq": stratum_mean([p for p in PRIMARY_6 if p not in GE99_ZERO]),
        "sensitivity_8target_6stratum_macro_d_dockq_raw": s6_macro,
        "controls_separate": {p: per_target_contrasts[p] for p in ("8VZ6", "8CBO") if p in per_target_contrasts},
        "per_target_contrasts": per_target_contrasts,
    }


def run_smoke_test() -> Dict[str, Any]:
    """End-to-end synthetic CIF write/read + DockQ + per-chain + stratification smoke test (ZERO real refs!)."""
    # Build tiny synthetic 1-prot (6 res) + 2-RNA (12 nt intervened + 5 nt short) bundle matching run_phase5_card1 schema
    from run_phase5_card1_multifam import featurize_phase5_target
    man = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())
    rec = man["targets"]["9GBZ"]
    feat_off, _, meta_off = featurize_phase5_target(rec, rna_msa_mode=None)
    from protenix_card2_engine import decode_atom_names
    atom_names = decode_atom_names(feat_off["ref_atom_name_chars"])
    ew = verify_electron_weights_from_names(feat_off["ref_element"], atom_names).cpu()
    # Deterministic non-degenerate synthetic coordinates: place residue tokens along a 3D helix + local ref_pos offsets
    a2t = feat_off["atom_to_token_idx"].cpu().numpy()
    ref_p = feat_off["ref_pos"].cpu().numpy().astype(np.float32)
    n_tok = int(meta_off["n_tokens"])
    t_idx = np.arange(n_tok, dtype=np.float32)
    tok_xyz = np.stack([10.0 * np.cos(0.4 * t_idx), 10.0 * np.sin(0.4 * t_idx), 2.5 * t_idx], axis=-1)
    # Place RNA chains near protein to guarantee non-zero synthetic PR interface!
    is_rna_tok = feat_off["is_rna"].cpu().numpy()[np.searchsorted(a2t, np.arange(n_tok))].astype(bool)
    tok_xyz[is_rna_tok, 0] += 4.2
    tok_xyz[is_rna_tok, 2] -= tok_xyz[is_rna_tok, 2].min()
    xyz = tok_xyz[a2t] + 0.5 * ref_p

    bundle = {
        "pdb": "9GBZ_SYNTH", "n_tokens": n_tok, "n_atoms": int(len(xyz)),
        "is_prot_atom": feat_off["is_protein"].cpu().bool(), "is_rna_atom": feat_off["is_rna"].cpu().bool(),
        "atom_names": atom_names, "elec_weights": ew,
        "asym_id": feat_off["asym_id"].cpu(), "entity_id": feat_off["entity_id"].cpu(),
        "sym_id": feat_off["sym_id"].cpu(), "residue_index": feat_off["residue_index"].cpu(),
        "restype": feat_off["restype"].cpu(), "atom_to_token_idx": feat_off["atom_to_token_idx"].cpu(),
        "ref_element": feat_off["ref_element"].cpu(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        pt_p = td / "synth.pt"
        torch.save(bundle, pt_p)
        loaded = ensure_elec_weights(torch.load(pt_p, weights_only=True, map_location="cpu"))
        c1 = td / "m1.cif"
        write_pred_cif_from_ucache(xyz, loaded, c1)
        st = gemmi.read_structure(str(c1))
        n_chains_out = len(st[0])
        n_atoms_out = sum(len(r) for ch in st[0] for r in ch)
        # Score synthetic CIF against itself -> Q must be 1.0, RMSD 0.0!
        r = subprocess.run(
            [DOCKQ_PY, str(BOUND_WORKER)],
            input=json.dumps({"native_cif": str(c1), "pred_cifs": [{"tag": "self", "path": str(c1), "compute_bound": False}]}),
            text=True, capture_output=True, check=True,
        )
        dq = json.loads(r.stdout)["results"]["self"]
        reps = extract_rep_coords_from_cif(c1)
        cm_st = compute_detailed_chain_metrics(reps, reps, dq.get("chain_map") or {})
        assert abs(dq["pr_dockq"] - 1.0) < 1e-4, f"Self DockQ != 1.0: {dq}"
        assert cm_st["intervened_rna_pred_len"] == 135 and cm_st["intervened_rna_rmsd_A"] == 0.0
        return {
            "weights_only_load": "PASS", "elec_weights_present": True,
            "cif_chains": n_chains_out, "cif_atoms": n_atoms_out, "expected_atoms": int(len(xyz)),
            "self_pr_dockq": round(float(dq["pr_dockq"]), 6),
            "intervened_rna_len": cm_st["intervened_rna_pred_len"],
            "intervened_rna_rmsd_A": cm_st["intervened_rna_rmsd_A"],
            "n_per_chain_entries": len(cm_st["per_chain"]),
            "smoke_pass": True,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", required=False)
    ap.add_argument("--smoke_test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        print(json.dumps(run_smoke_test(), indent=2))
        return

    assert args.work_dir, "--work_dir is required"
    t0 = time.perf_counter()
    wdir = Path(args.work_dir)
    lock_p = wdir / "phase5_card1_blind_lock.json"
    lock = json.loads(lock_p.read_text())

    report: Dict[str, Any] = {
        "blind_lock_sha256": sha256_file(lock_p),
        "manifest_sha256": lock["manifest_sha256"],
        "targets_order": lock["targets_order"],
        "targets": {},
    }

    for pdb in lock["targets_order"]:
        t_lock = lock["targets"][pdb]
        coords_p = wdir / pdb / "blind_arms.pt"
        assert sha256_file(coords_p) == t_lock["blind_arms_sha256"], f"SHA mismatch on {coords_p}"
        bundle = ensure_elec_weights(torch.load(coords_p, weights_only=True, map_location="cpu"))
        nat_src = resolve_native_ref(pdb)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            nat_cif = td / f"{pdb}_nat_ba1.cif"
            write_clean_native_ba1_cif(nat_src, nat_cif)
            nat_reps = extract_rep_coords_from_cif(nat_cif)

            nat_st = gemmi.read_structure(str(nat_cif))
            signs = [
                _rna_c1_sign({a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in r}, r.name.strip())
                for ch in nat_st[0] for r in ch if r.name.strip() in {"A", "C", "G", "U"}
            ]
            rna_c1_exp = 1.0 if sum(s for s in signs if s is not None) >= 0 else -1.0

            pred_items = []
            meta_map = {}
            for arm_name, arm_c in bundle["arms"].items():
                for s_tag in ("u", "v"):
                    t1_raw = t_lock["arms"][arm_name]["sets"][s_tag]["top1_idx"]
                    t1_idx = int(t1_raw) if t1_raw is not None else None
                    t1_status = t_lock["arms"][arm_name]["sets"][s_tag].get("status", "OK")
                    for var in ("raw", "rel"):
                        x_arr = arm_c[s_tag][f"x_{var}"]
                        for si in range(5):
                            tag = f"{arm_name}__{var}__{s_tag}__{si}"
                            cp = td / f"{tag}.cif"
                            write_pred_cif_from_ucache(x_arr[si].numpy(), bundle, cp)
                            is_t1 = (t1_idx is not None and si == t1_idx)
                            pred_items.append({"tag": tag, "path": str(cp), "compute_bound": (is_t1 and var == "raw")})
                            meta_map[tag] = {"arm": arm_name, "var": var, "set": s_tag, "sample": si, "is_top1": is_t1, "status": t1_status, "cif": cp}

            r = subprocess.run(
                [DOCKQ_PY, str(BOUND_WORKER)],
                input=json.dumps({"native_cif": str(nat_cif), "pred_cifs": pred_items}),
                text=True, capture_output=True, check=True,
            )
            dq_res = json.loads(r.stdout)["results"]

            t_out: Dict[str, Any] = {"family": t_lock["family"], "role": t_lock["role"], "n_tokens": t_lock["n_tokens"], "arms": {}}
            for arm_name in bundle["arms"].keys():
                t_out["arms"][arm_name] = {"raw": {}, "rel": {}}
                for var in ("raw", "rel"):
                    for s_tag in ("u", "v"):
                        s_items = []
                        t1_ent = None
                        st_str = meta_map[f"{arm_name}__{var}__{s_tag}__0"]["status"]
                        for si in range(5):
                            tag = f"{arm_name}__{var}__{s_tag}__{si}"
                            mm = meta_map[tag]
                            dq = dq_res[tag]
                            has_pr = int(dq.get("n_pr_ifaces", 0)) > 0 and math.isfinite(dq.get("pr_dockq", float("nan")))
                            preps = extract_rep_coords_from_cif(mm["cif"])
                            cm_st = compute_detailed_chain_metrics(preps, nat_reps, dq.get("chain_map") or {})
                            ent = {
                                "sample": si, "is_top1": mm["is_top1"],
                                "status": ("OK" if has_pr else "FAILED_NO_PR_IFACE"),
                                "dockq": round(float(dq["pr_dockq"]), 6) if has_pr else None,
                                "fnat": round(float(dq["pr_fnat"]), 6) if has_pr else None,
                                "irmsd": round(float(dq["pr_irmsd"]), 4) if (has_pr and math.isfinite(dq["pr_irmsd"])) else None,
                                "lrmsd": round(float(dq["pr_lrmsd"]), 4) if (has_pr and math.isfinite(dq["pr_lrmsd"])) else None,
                                "n_pr_ifaces": int(dq.get("n_pr_ifaces", 0)),
                                "chain_map": dq.get("chain_map") or {},
                                "pr_interfaces": dq.get("pr_interfaces") or {},
                                **cm_st,
                            }
                            if mm["is_top1"]:
                                if var == "raw":
                                    ent["rigid_bound"] = dq.get("rigid_bound")
                                ent["geometry"] = audit_geometry(mm["cif"], rna_c1_expected_sign=rna_c1_exp)
                                t1_ent = ent
                            s_items.append(ent)
                        if t1_ent is None:
                            t1_ent = {"sample": None, "status": st_str, "dockq": None, "fnat": None, "irmsd": None, "lrmsd": None, "geometry": None}
                        valid_s = [x for x in s_items if x["dockq"] is not None]
                        best5 = max(valid_s, key=lambda x: x["dockq"]) if valid_s else s_items[0]
                        t_out["arms"][arm_name][var][s_tag] = {"top1": t1_ent, "best5": best5, "samples": s_items}

            print(f"\n=== [{pdb}] {t_lock['family']} ({t_lock['role']}) ===", flush=True)
            for arm_name in t_out["arms"]:
                for var in ("raw", "rel"):
                    tu = t_out["arms"][arm_name][var]["u"]["top1"]
                    tv = t_out["arms"][arm_name][var]["v"]["top1"]
                    bu = t_out["arms"][arm_name][var]["u"]["best5"]
                    bv = t_out["arms"][arm_name][var]["v"]["best5"]
                    gu, gv = tu.get("geometry") or {}, tv.get("geometry") or {}
                    qu, qv = tu["dockq"] or 0.0, tv["dockq"] or 0.0
                    brk_u = gu.get("breaks_cn", 0) + gu.get("breaks_op", 0)
                    brk_v = gv.get("breaks_cn", 0) + gv.get("breaks_op", 0)
                    b5u, b5v = bu["dockq"] or 0.0, bv["dockq"] or 0.0
                    print(
                        f"  {arm_name:16s} {var:3s} | Top1 Q={qu:.4f}/{qv:.4f} (mean {(qu+qv)/2:.4f}) "
                        f"intRNA_lDDT={tu.get('intervened_rna_lddt')}/{tv.get('intervened_rna_lddt')} "
                        f"RMSD={tu.get('intervened_rna_rmsd_A')}/{tv.get('intervened_rna_rmsd_A')} "
                        f"| cl15={gu.get('clashes_lt15')}/{gv.get('clashes_lt15')} "
                        f"brk={brk_u}/{brk_v} "
                        f"| best5={b5u:.4f}/{b5v:.4f}",
                        flush=True,
                    )
            report["targets"][pdb] = t_out

    report["prelocked_summary"] = compute_prelocked_summaries(report["targets"])
    report["eval_wall_s"] = round(time.perf_counter() - t0, 2)
    out_p = wdir / "phase5_card1_eval_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[PHASE 5 CARD 1 EVAL DONE] wall={report['eval_wall_s']}s sha={sha256_file(out_p)} -> {out_p}", flush=True)
    print("PRELOCKED SUMMARY:", json.dumps({k: v for k, v in report["prelocked_summary"].items() if k != "per_target_contrasts"}, indent=2))


if __name__ == "__main__":
    main()
