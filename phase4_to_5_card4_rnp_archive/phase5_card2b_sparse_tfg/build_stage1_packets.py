#!/usr/bin/env python3
"""Offline root-only restraint packet generator for Phase 5 Card #2B Stage-1 (Exposed Dev Targets).

Locked Stage-1 Dev Targets (per Codex #1 §63 pre-run geometric denominator eligibility rule:
primary native PR interface must retain >= 15 unrestrained contacts under common ±2 on both P1 & P2):
  - 9N9C (Cas12f homodimer 365aa x 2 + 93nt RNA; zero RNA MSA)
  - 8ZQ9 (Cas9d monomer 747aa x 1 + 159nt RNA; zero RNA MSA; partial modeled coverage)
  - 8CBO (multi-entity 255aa x 4 homotetramer + 211aa x 1 monomer + 78nt tRNA; failed MSA & EM)
Excluded pre-run (logged transparently in sealed manifest; ZERO model-outcome peeking):
  - 9H1K (only 35/59 resolved RNA nt -> K=5 common ±2 leaves only 1/34 + 3/51 = 4 contacts on P1,
    1/34 + 4/51 = 5 on P2, and 0/85 under ±4).

Security & anti-leakage hygiene (per Codex #1 §63):
  - Full multi-entity support: deduplication, >=5 spacing, derangement, hard-decoy checks, and ALL
    masks preserve `(entity_idx, res_1based)` keys (never conflating same residue numbers across
    different protein entities!).
  - ZERO native distances, decoy flags, or residue pairs printed to stdout (written strictly to
    root-only `eval_sealed_2b/stage1_sealed_manifest.json`, chmod 0600 inside chmod 0700 dir).
  - RNA 2D 2x2 diagnostic table explicitly labeled base-identity + C1'-C1' distance proxy (not
    verified H-bond base-pairing) with cross-end spacing >= 3 across both nucleotides on the RNA chain.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pathlib
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = pathlib.Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec")
OUT_DIR = ROOT / "phase5_card2b_sparse_tfg"
BLIND_DIR = OUT_DIR / "blind_packets"
SEALED_DIR = OUT_DIR / "eval_sealed_2b"

WC_WOBBLE = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
RNA3_TO_1 = {"A": "A", "U": "U", "G": "G", "C": "C", "ADE": "A", "URA": "U", "GUA": "G", "CYT": "C"}

LOCKED_STAGE1_TARGETS = ("9N9C", "8ZQ9", "8CBO")


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_cif_label_atoms(
    cif_path: pathlib.Path,
    input_sequences: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Parse assembly1 mmCIF using exact `label_entity_id`, `label_asym_id`, `label_seq_id`."""
    with gzip.open(cif_path, "rt") as f:
        d = MMCIF2Dict(f)

    def _as_list(key: str) -> List[str]:
        v = d.get(key, [])
        return [v] if isinstance(v, str) else list(v)

    cif_eids = _as_list("_entity_poly.entity_id")
    cif_seqs = [s.replace("\n", "").replace(" ", "").upper() for s in _as_list("_entity_poly.pdbx_seq_one_letter_code_can")]
    cif_eid_to_inp: Dict[str, int] = {}
    for eid, cseq in zip(cif_eids, cif_seqs):
        matched = [i for i, inp in enumerate(input_sequences) if inp["sequence"].upper() == cseq]
        if len(matched) == 1:
            cif_eid_to_inp[eid] = matched[0]
        else:
            raise RuntimeError(f"{cif_path.name}: CIF entity {eid} (len={len(cseq)}) matched {matched}")
    assert len(cif_eid_to_inp) == len(input_sequences)

    groups = _as_list("_atom_site.group_PDB")
    models = _as_list("_atom_site.pdbx_PDB_model_num")
    eids = _as_list("_atom_site.label_entity_id")
    asyms = _as_list("_atom_site.label_asym_id")
    auth_asyms = _as_list("_atom_site.auth_asym_id")
    seq_ids = _as_list("_atom_site.label_seq_id")
    comp_ids = _as_list("_atom_site.label_comp_id")
    atom_ids = _as_list("_atom_site.label_atom_id")
    elems = _as_list("_atom_site.type_symbol")
    alt_ids = _as_list("_atom_site.label_alt_id")
    xs = _as_list("_atom_site.Cartn_x")
    ys = _as_list("_atom_site.Cartn_y")
    zs = _as_list("_atom_site.Cartn_z")

    coords: Dict[Tuple[int, str], Dict[int, np.ndarray]] = {}
    heavy_atoms: Dict[Tuple[int, str], Dict[int, List[np.ndarray]]] = {}
    asym_to_auth: Dict[str, str] = {}
    entity_asyms: Dict[int, List[str]] = {i: [] for i in range(len(input_sequences))}

    for grp, mod, eid, asym, aasym, sid, comp, atom, elem, alt, x, y, z in zip(
        groups, models, eids, asyms, auth_asyms, seq_ids, comp_ids, atom_ids, elems, alt_ids, xs, ys, zs
    ):
        if grp != "ATOM" or mod != "1" or alt not in (".", "?", "A") or elem == "H":
            continue
        if eid not in cif_eid_to_inp or sid in (".", "?"):
            continue
        inp_idx = cif_eid_to_inp[eid]
        etype = input_sequences[inp_idx]["entity_type"]
        res1 = int(sid)
        xyz = np.array([float(x), float(y), float(z)], dtype=np.float64)
        key = (inp_idx, asym)
        if key not in coords:
            coords[key] = {}
            heavy_atoms[key] = {}
            entity_asyms[inp_idx].append(asym)
            asym_to_auth[asym] = aasym
        heavy_atoms[key].setdefault(res1, []).append(xyz)

        target_atom = "CA" if etype == "proteinChain" else "C1'"
        if atom == target_atom and res1 not in coords[key]:
            seq_str = input_sequences[inp_idx]["sequence"].upper()
            assert 1 <= res1 <= len(seq_str)
            if etype == "proteinChain":
                aa1 = protein_letters_3to1.get(comp.capitalize(), "X").upper()
                if aa1 != "X":
                    assert aa1 == seq_str[res1 - 1], f"{cif_path.name} ent={inp_idx} asym={asym} res1={res1}"
            else:
                nt1 = RNA3_TO_1.get(comp.upper(), "N")
                if nt1 != "N":
                    assert nt1 == seq_str[res1 - 1], f"{cif_path.name} ent={inp_idx} asym={asym} res1={res1}"
            coords[key][res1] = xyz

    for inp_idx, inp in enumerate(input_sequences):
        assert len(entity_asyms[inp_idx]) == int(inp["count"]), (
            f"{cif_path.name} ent={inp_idx}: found {len(entity_asyms[inp_idx])} copies vs count={inp['count']}"
        )

    coverage = {
        str(inp_idx): {
            "entity_type": inp["entity_type"],
            "input_length": int(inp["length"]),
            "copy_count": int(inp["count"]),
            "copies": {
                asym: {
                    "auth_asym_id": asym_to_auth[asym],
                    "n_resolved": len(coords[(inp_idx, asym)]),
                    "resolved_frac": round(len(coords[(inp_idx, asym)]) / float(inp["length"]), 4),
                }
                for asym in entity_asyms[inp_idx]
            },
        }
        for inp_idx, inp in enumerate(input_sequences)
    }

    # Native heavy-atom <= 5.0 A PR contacts keyed by `(prot_ent, prot_asym, rna_ent, rna_asym)`
    prot_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "proteinChain"]
    rna_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "rnaSequence"]
    native_contacts: Dict[str, List[List[int]]] = {}
    iface_meta: Dict[str, Dict[str, Any]] = {}
    for ep in prot_ents:
        for pa in entity_asyms[ep]:
            p_res_map = heavy_atoms[(ep, pa)]
            for er in rna_ents:
                for ra in entity_asyms[er]:
                    r_res_map = heavy_atoms[(er, ra)]
                    cs: List[List[int]] = []
                    for ps, p_xyzs in p_res_map.items():
                        A = np.array(p_xyzs)
                        for rs, r_xyzs in r_res_map.items():
                            B = np.array(r_xyzs)
                            if np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min() <= 5.0:
                                cs.append([int(ps), int(rs)])
                    if cs:
                        ikey = f"{pa}:{ra}"
                        native_contacts[ikey] = sorted(cs)
                        iface_meta[ikey] = {
                            "prot_entity": ep,
                            "prot_asym": pa,
                            "prot_auth_asym": asym_to_auth[pa],
                            "rna_entity": er,
                            "rna_asym": ra,
                            "rna_auth_asym": asym_to_auth[ra],
                            "total_contacts": len(cs),
                        }

    return {
        "coords": coords,
        "entity_asyms": entity_asyms,
        "asym_to_auth": asym_to_auth,
        "coverage": coverage,
        "native_contacts": native_contacts,
        "iface_meta": iface_meta,
    }


def compute_entity_min_dist(
    parsed: Dict[str, Any],
    ent_a: int,
    res_a: int,
    ent_b: int,
    res_b: int,
) -> Tuple[Optional[float], bool, int, int]:
    """Entity-level copy-symmetric minimum distance across ALL equivalent copy combinations."""
    asyms_a = parsed["entity_asyms"][ent_a]
    asyms_b = parsed["entity_asyms"][ent_b]
    coords = parsed["coords"]
    dists: List[float] = []
    n_tot = 0
    for ca in asyms_a:
        for cb in asyms_b:
            if ent_a == ent_b and ca == cb and res_a == res_b:
                continue
            n_tot += 1
            pa = coords[(ent_a, ca)].get(res_a)
            pb = coords[(ent_b, cb)].get(res_b)
            if pa is not None and pb is not None:
                dists.append(float(np.linalg.norm(pa - pb)))
    if not dists:
        return None, False, 0, n_tot
    return float(min(dists)), (len(dists) == n_tot), len(dists), n_tot


def greedy_spaced_draw_entity_keyed(
    pool: List[Dict[str, Any]],
    k: int,
    min_sep_a: int,
    min_sep_b: int,
    rng: random.Random,
    avoid_a: Sequence[Tuple[int, int]] = (),
    avoid_b: Sequence[Tuple[int, int]] = (),
    cross_end_same_entity: bool = False,
) -> List[Dict[str, Any]]:
    """Entity-keyed deterministic shuffled greedy draw (explicitly non-uniform over feasible k-subsets).

    Spacing is enforced per `(entity_idx, res_1based)`. When `cross_end_same_entity=True` (for
    intra-RNA 2D proxy pairs), enforces spacing across BOTH ends on the same RNA entity!
    """
    order = list(pool)
    rng.shuffle(order)
    chosen: List[Dict[str, Any]] = []
    used_a: List[Tuple[int, int]] = list(avoid_a)
    used_b: List[Tuple[int, int]] = list(avoid_b)
    for item in order:
        ea, ra = int(item["entity_a"]), int(item["res_a"])
        eb, rb = int(item["entity_b"]), int(item["res_b"])
        if any(ea == ua_e and abs(ra - ua_r) < min_sep_a for ua_e, ua_r in used_a):
            continue
        if any(eb == ub_e and abs(rb - ub_r) < min_sep_b for ub_e, ub_r in used_b):
            continue
        if cross_end_same_entity:
            if any(ea == ub_e and abs(ra - ub_r) < min_sep_a for ub_e, ub_r in used_b):
                continue
            if any(eb == ua_e and abs(rb - ua_r) < min_sep_b for ua_e, ua_r in used_a):
                continue
        chosen.append(item)
        used_a.append((ea, ra))
        used_b.append((eb, rb))
        if len(chosen) == k:
            break
    return chosen


def deterministic_derangement_pairs(items: Sequence[Tuple[int, int]], rng: random.Random) -> List[Tuple[int, int]]:
    """Fixed-point-free derangement of `(entity_idx, res_1based)` tuples without inspecting native distances."""
    n = len(items)
    assert n >= 2
    idx = list(range(n))
    for _ in range(1000):
        cand = idx[:]
        rng.shuffle(cand)
        if all(cand[i] != i for i in range(n)):
            return [items[j] for j in cand]
    return [items[(i + 1) % n] for i in range(n)]


def group_endpoints_by_entity(rows: Sequence[Dict[str, Any]], side: str) -> Dict[str, List[int]]:
    """Group endpoints strictly by entity index (`str(entity_idx) -> sorted unique res_1based list`)."""
    ek = "entity_a" if side == "a" else "entity_b"
    rk = "res_a" if side == "a" else "res_b"
    out: Dict[str, Set[int]] = {}
    for r in rows:
        out.setdefault(str(int(r[ek])), set()).add(int(r[rk]))
    return {k: sorted(v) for k, v in sorted(out.items())}


def build_all() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(OUT_DIR, 0o755)
    os.chmod(BLIND_DIR, 0o755)
    os.chmod(SEALED_DIR, 0o700)

    # Clean stale non-locked blind packet files (e.g. excluded 9H1K)
    for stale in BLIND_DIR.glob("*_blind_packets.json"):
        pdb_tag = stale.name.replace("_blind_packets.json", "")
        if pdb_tag not in LOCKED_STAGE1_TARGETS:
            stale.unlink()

    m_d0 = json.loads((ROOT / "day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
    m_p5 = json.loads((ROOT / "phase5_rnamsa_and_local/blind_workspace/phase5_blind_manifest.json").read_text())["targets"]

    target_specs = [
        {
            "pdb": "9N9C",
            "source_note": "Historical Card #2 U pool (~0.02135, zero RNA MSA, Cas12f homodimer; dev-only)",
            "rna_msa_status": "naturally_zero_hit_disabled",
            "sequences": m_d0["9N9C"]["sequences"],
            "cif_path": ROOT / "day0_gate_20261227/track_0a_msa/refs_asm1/9N9C-assembly1.cif.gz",
            "include_2x2_rna_bp": True,
            "seed_base": 20262101,
        },
        {
            "pdb": "8ZQ9",
            "source_note": "Historical Card #2 U pool (~0.011, zero RNA MSA, Cas9d monomer, partial modeled coverage; dev-only)",
            "rna_msa_status": "naturally_zero_hit_disabled",
            "sequences": m_d0["8ZQ9"]["sequences"],
            "cif_path": ROOT / "day0_gate_20261227/track_0a_msa/refs_asm1/8ZQ9-assembly1.cif.gz",
            "include_2x2_rna_bp": True,
            "seed_base": 20262201,
        },
        {
            "pdb": "8CBO",
            "source_note": "Card #1 OFF_U (~0.017) / ON_nhmmer (~0.025) / Card #2A EM (~0.023); 4-mer + monomer + 78nt tRNA; Rfam disabled for uniform U dev run",
            "rna_msa_status": "rfam_hits_present_but_explicitly_disabled",
            "sequences": m_p5["8CBO"]["sequences"],
            "cif_path": ROOT / "phase5_rnamsa_and_local/eval_sealed_refs/8CBO-assembly1.cif.gz",
            "include_2x2_rna_bp": False,
            "seed_base": 20262501,
        },
    ]

    K_PR, UB_PR, POS_CUT_PR, NEG_CUT_PR, SEP_PR = 5, 18.0, 16.0, 30.0, 5
    K_BP, UB_BP, BP_LO, BP_HI, SEP_BP = 6, 12.5, 9.5, 12.0, 3

    sealed_manifest: Dict[str, Any] = {
        "schema": "phase5_card2b_stage1_sealed_manifest_v2",
        "evidentiary_label": "Simulated Sparse Distance-Information Recovery (Dev Calibration — NOT Real Wet-Lab Validation, NOT Uninformed Blind Test)",
        "pre_run_eligibility_rule": "Primary native PR interface (largest unmasked contact count) must retain >= 15 unrestrained contacts under common ±2 mask on both P1 and P2 at uniform K=5 (pre-GPU geometric audit; zero model-outcome peeking).",
        "excluded_by_pre_run_geometric_denom_rule": {
            "9H1K": "Only 35/59 resolved RNA nt; uniform K=5 common ±2 retained only 1/34 (A:C) + 3/51 (B:C) = 4 on P1 and 1/34 + 4/51 = 5 on P2 (0/85 under ±4). Excluded pre-GPU without lowering K."
        },
        "sampling_rule": {
            "k_pr": K_PR,
            "denom_k_pr": float(K_PR),
            "upper_pr_A": UB_PR,
            "pos_cutoff_pr_A": POS_CUT_PR,
            "hard_decoy_min_all_copies_A": NEG_CUT_PR,
            "min_entity_seq_sep_pr": SEP_PR,
            "draw_method": "entity_keyed_dedup_then_deterministic_shuffled_greedy_nonuniform",
            "n_packets_per_target": 2,
            "rna_2x2_proxy_note": "Base-identity (WC/wobble) + C1'-C1' [9.5, 12.0] A distance proxy with cross-end spacing >= 3 on same RNA entity; NOT verified H-bond base-pairing.",
            "k_bp_2x2": K_BP,
            "upper_bp_A": UB_BP,
            "min_cross_end_sep_bp": SEP_BP,
        },
        "targets_order": list(LOCKED_STAGE1_TARGETS),
        "targets": {},
    }

    public_summary: Dict[str, Any] = {"targets": {}}

    for spec in target_specs:
        pdb = spec["pdb"]
        seqs = spec["sequences"]
        cif_p = spec["cif_path"]
        parsed = parse_cif_label_atoms(cif_p, seqs)

        prot_ents = [i for i, s in enumerate(seqs) if s["entity_type"] == "proteinChain"]
        rna_ents = [i for i, s in enumerate(seqs) if s["entity_type"] == "rnaSequence"]
        assert len(prot_ents) >= 1 and len(rna_ents) >= 1

        # 1. Entity-keyed positive & hard-negative pools across ALL (prot_ent, rna_ent) pairs
        pos_pool: List[Dict[str, Any]] = []
        hard_neg_pool: List[Dict[str, Any]] = []
        for ep in prot_ents:
            for er in rna_ents:
                for rp in range(1, int(seqs[ep]["length"]) + 1):
                    for rr in range(1, int(seqs[er]["length"]) + 1):
                        d_min, all_res, _, _ = compute_entity_min_dist(parsed, ep, rp, er, rr)
                        if d_min is None:
                            continue
                        row = {
                            "entity_a": ep, "res_a": rp, "atom_a": "CA",
                            "entity_b": er, "res_b": rr, "atom_b": "C1'",
                            "upper_A": UB_PR, "weight": 1.0,
                            "d_nat_min_A": round(d_min, 4),
                            "all_copies_resolved": all_res,
                        }
                        if d_min <= POS_CUT_PR:
                            pos_pool.append(row)
                        elif all_res and d_min > NEG_CUT_PR:
                            hard_neg_pool.append(row)

        # 2. Optional RNA 2D base-identity + C1'-C1' distance proxy pool (9N9C, 8ZQ9)
        bp_pool: List[Dict[str, Any]] = []
        if spec["include_2x2_rna_bp"]:
            assert len(rna_ents) == 1
            er0 = rna_ents[0]
            rseq = seqs[er0]["sequence"].upper()
            r_asym = parsed["entity_asyms"][er0][0]
            rcoords = parsed["coords"][(er0, r_asym)]
            len_r = int(seqs[er0]["length"])
            for i in range(1, len_r + 1):
                if i not in rcoords:
                    continue
                for j in range(i + 4, len_r + 1):
                    if j not in rcoords:
                        continue
                    if (rseq[i - 1], rseq[j - 1]) not in WC_WOBBLE:
                        continue
                    dij = float(np.linalg.norm(rcoords[i] - rcoords[j]))
                    if BP_LO <= dij <= BP_HI:
                        bp_pool.append(
                            {
                                "entity_a": er0, "res_a": i, "atom_a": "C1'",
                                "entity_b": er0, "res_b": j, "atom_b": "C1'",
                                "upper_A": UB_BP, "weight": 1.0,
                                "d_nat_min_A": round(dij, 4),
                                "pair_bases": f"{rseq[i-1]}-{rseq[j-1]}",
                            }
                        )

        # Identify primary native PR interface (largest unmasked contact count)
        primary_iface = max(parsed["iface_meta"].items(), key=lambda kv: kv[1]["total_contacts"])[0]

        packets_sealed: Dict[str, Any] = {}
        raw_blind_entries: List[Dict[str, Any]] = []

        for p_idx, pid in enumerate(["P1", "P2"]):
            rng = random.Random(spec["seed_base"] + p_idx * 1009)
            clean_rows = greedy_spaced_draw_entity_keyed(pos_pool, K_PR, SEP_PR, SEP_PR, rng)
            assert len(clean_rows) == K_PR, f"{pdb} {pid}: only drew {len(clean_rows)}/{K_PR}"

            drop1_rows = list(clean_rows[: K_PR - 1])
            avoid_a = [(r["entity_a"], r["res_a"]) for r in drop1_rows]
            avoid_b = [(r["entity_b"], r["res_b"]) for r in drop1_rows]
            decoy_draw = greedy_spaced_draw_entity_keyed(hard_neg_pool, 1, SEP_PR, SEP_PR, rng, avoid_a=avoid_a, avoid_b=avoid_b)
            assert len(decoy_draw) == 1
            decoy_row = dict(decoy_draw[0], is_decoy=True)
            contam20_rows = list(drop1_rows) + [decoy_row]

            # Entity-keyed fixed-point-free derangement (NO native distance peeking!)
            p_end = [(r["entity_a"], r["res_a"]) for r in clean_rows]
            r_end_perm = deterministic_derangement_pairs([(r["entity_b"], r["res_b"]) for r in clean_rows], rng)
            perm_rows: List[Dict[str, Any]] = []
            perm_acc_sat = 0
            for (ep, rp), (er, rr) in zip(p_end, r_end_perm):
                d_min, all_res, _, _ = compute_entity_min_dist(parsed, ep, rp, er, rr)
                if d_min is not None and d_min <= UB_PR:
                    perm_acc_sat += 1
                perm_rows.append(
                    {
                        "entity_a": ep, "res_a": rp, "atom_a": "CA",
                        "entity_b": er, "res_b": rr, "atom_b": "C1'",
                        "upper_A": UB_PR, "weight": 1.0,
                        "d_nat_min_A": round(d_min, 4) if d_min is not None else None,
                        "all_copies_resolved": all_res,
                    }
                )

            all_common_rows = clean_rows + contam20_rows + perm_rows
            common_prot_by_ent = group_endpoints_by_entity(all_common_rows, "a")
            common_rna_by_ent = group_endpoints_by_entity(all_common_rows, "b")
            clean_prot_by_ent = group_endpoints_by_entity(clean_rows, "a")
            clean_rna_by_ent = group_endpoints_by_entity(clean_rows, "b")

            # Verify pre-run geometric denominator rule on primary interface (>= 15 under common ±2!)
            pm_meta = parsed["iface_meta"][primary_iface]
            pm_contacts = parsed["native_contacts"][primary_iface]
            ep_str, er_str = str(pm_meta["prot_entity"]), str(pm_meta["rna_entity"])
            cp_list = common_prot_by_ent.get(ep_str, [])
            cr_list = common_rna_by_ent.get(er_str, [])
            kept_primary_pm2 = sum(
                1 for ps, rs in pm_contacts
                if all(abs(ps - e) > 2 for e in cp_list) and all(abs(rs - e) > 2 for e in cr_list)
            )
            assert kept_primary_pm2 >= 15, (
                f"{pdb} {pid}: primary iface {primary_iface} only kept {kept_primary_pm2} < 15!"
            )

            # Record per-iface common ±2 and ±4 denominators inside sealed manifest
            iface_denoms = {}
            for ik, cs in parsed["native_contacts"].items():
                im = parsed["iface_meta"][ik]
                cpl = common_prot_by_ent.get(str(im["prot_entity"]), [])
                crl = common_rna_by_ent.get(str(im["rna_entity"]), [])
                k2 = sum(1 for ps, rs in cs if all(abs(ps - e) > 2 for e in cpl) and all(abs(rs - e) > 2 for e in crl))
                k4 = sum(1 for ps, rs in cs if all(abs(ps - e) > 4 for e in cpl) and all(abs(rs - e) > 4 for e in crl))
                iface_denoms[ik] = {"total": len(cs), "common_pm2": k2, "common_pm4": k4}

            # Entity distribution of Clean restraints (crucial on multi-protein-entity 8CBO!)
            clean_ent_dist: Dict[str, int] = {}
            for r in clean_rows:
                ekey = f"prot_e{r['entity_a']}_rna_e{r['entity_b']}"
                clean_ent_dist[ekey] = clean_ent_dist.get(ekey, 0) + 1

            p_entry: Dict[str, Any] = {
                "packet_id": pid,
                "clean_entity_distribution": clean_ent_dist,
                "iface_denoms_precheck": iface_denoms,
                "arms": {
                    "Clean": {"rows": clean_rows, "denom_k": float(K_PR)},
                    "Drop1": {"rows": drop1_rows, "denom_k": float(K_PR)},
                    "Contam20": {"rows": contam20_rows, "denom_k": float(K_PR)},
                    "PermNull": {
                        "rows": perm_rows,
                        "denom_k": float(K_PR),
                        "accidental_sat_le_18A_count": perm_acc_sat,
                        "accidental_sat_le_18A_frac": round(perm_acc_sat / float(K_PR), 4),
                    },
                },
                "common_mask_endpoints_by_entity": {"prot": common_prot_by_ent, "rna": common_rna_by_ent},
                "clean_only_endpoints_by_entity": {"prot": clean_prot_by_ent, "rna": clean_rna_by_ent},
            }

            if spec["include_2x2_rna_bp"]:
                bp_rows = greedy_spaced_draw_entity_keyed(
                    bp_pool, K_BP, SEP_BP, SEP_BP, rng, cross_end_same_entity=True
                )
                assert len(bp_rows) == K_BP, f"{pdb} {pid}: only drew {len(bp_rows)}/{K_BP} cross-end spaced RNA proxy pairs!"
                bp_norm_rows = [dict(r, weight=1.0 / float(K_BP)) for r in bp_rows]
                both_rows = [dict(r, weight=1.0 / float(K_PR)) for r in clean_rows] + bp_norm_rows
                p_entry["arms"]["RNA_BP_Only"] = {"rows": bp_norm_rows, "denom_k": 1.0}
                p_entry["arms"]["Clean_Plus_RNA_BP"] = {"rows": both_rows, "denom_k": 1.0}
                bp_rna_ep = {str(rna_ents[0]): sorted({r["res_a"] for r in bp_rows} | {r["res_b"] for r in bp_rows})}
                union_rna = {
                    k: sorted(set(clean_rna_by_ent.get(k, [])) | set(bp_rna_ep.get(k, [])))
                    for k in set(clean_rna_by_ent) | set(bp_rna_ep)
                }
                p_entry["union_2x2_endpoints_by_entity"] = {"prot": clean_prot_by_ent, "rna": union_rna}

            packets_sealed[pid] = p_entry
            for arm_name, arm_d in p_entry["arms"].items():
                raw_blind_entries.append(
                    {"packet_id": pid, "arm_name": arm_name, "denom_k": arm_d["denom_k"], "rows": arm_d["rows"]}
                )

        # Obfuscate packet IDs and shuffle rows (uniform execution — never branches on condition identity)
        rng_obf = random.Random(spec["seed_base"] + 77777)
        rng_obf.shuffle(raw_blind_entries)
        blind_packets: Dict[str, Any] = {}
        opaque_map: Dict[str, Dict[str, str]] = {}
        for idx, entry in enumerate(raw_blind_entries):
            oid = f"pkt_{idx:02d}"
            shuf_rows = list(entry["rows"])
            rng_obf.shuffle(shuf_rows)
            blind_packets[oid] = {
                "opaque_id": oid,
                "denom_k": float(entry["denom_k"]),
                "restraints": [
                    {
                        "entity_a": int(r["entity_a"]), "res_a": int(r["res_a"]), "atom_a": str(r["atom_a"]),
                        "entity_b": int(r["entity_b"]), "res_b": int(r["res_b"]), "atom_b": str(r["atom_b"]),
                        "upper_A": float(r["upper_A"]), "weight": float(r["weight"]),
                    }
                    for r in shuf_rows
                ],
            }
            opaque_map[oid] = {"packet_id": entry["packet_id"], "arm_name": entry["arm_name"]}

        blind_path = BLIND_DIR / f"{pdb}_blind_packets.json"
        blind_path.write_text(
            json.dumps(
                {
                    "pdb": pdb,
                    "schema": "phase5_card2b_stage1_blind_packets_v2",
                    "execution_note": "Uniform execution across all opaque packets; labels hidden (row count/weights/overlap remain structural properties).",
                    "n_opaque_packets": len(blind_packets),
                    "packets": blind_packets,
                },
                indent=2,
            )
        )
        os.chmod(blind_path, 0o644)

        sealed_manifest["targets"][pdb] = {
            "pdb": pdb,
            "source_note": spec["source_note"],
            "rna_msa_status": spec["rna_msa_status"],
            "cif_path": str(cif_p),
            "cif_sha256": sha256_file(cif_p),
            "blind_packets_path": str(blind_path),
            "blind_packets_sha256": sha256_file(blind_path),
            "primary_iface": primary_iface,
            "coverage": parsed["coverage"],
            "iface_meta": parsed["iface_meta"],
            "feasible_pool_sizes": {
                "pos_entity_pairs_le_16A": len(pos_pool),
                "hard_neg_all_copies_resolved_gt_30A": len(hard_neg_pool),
                "rna_2d_proxy_pool": len(bp_pool),
            },
            "opaque_to_arm": opaque_map,
            "packets": packets_sealed,
        }

        public_summary["targets"][pdb] = {
            "n_opaque_packets": len(blind_packets),
            "blind_packets_sha256": sha256_file(blind_path),
            "primary_iface": primary_iface,
            "p1_iface_denoms": packets_sealed["P1"]["iface_denoms_precheck"],
            "p2_iface_denoms": packets_sealed["P2"]["iface_denoms_precheck"],
            "p1_clean_entity_dist": packets_sealed["P1"]["clean_entity_distribution"],
            "p2_clean_entity_dist": packets_sealed["P2"]["clean_entity_distribution"],
            "p1_perm_acc_le18": packets_sealed["P1"]["arms"]["PermNull"]["accidental_sat_le_18A_count"],
            "p2_perm_acc_le18": packets_sealed["P2"]["arms"]["PermNull"]["accidental_sat_le_18A_count"],
        }

    sealed_path = SEALED_DIR / "stage1_sealed_manifest.json"
    sealed_path.write_text(json.dumps(sealed_manifest, indent=2))
    os.chmod(sealed_path, 0o600)

    # Print ONLY non-secret summary (ZERO native distances, decoy identities, or pairs to stdout!)
    public_summary["sealed_manifest_sha256"] = sha256_file(sealed_path)
    print(json.dumps(public_summary, indent=2))


if __name__ == "__main__":
    build_all()
