"""Phase 7 Track B1 Offline Stage-0 Gate 0 Exhaustive Anonymous Synthetic Test Suite.

Verifies EVERY Codex #1 §451.5/§453.4 and Codex #2 §279/§281/§283 invariant purely
on anonymous synthetic data (strictly pure-CPU, zero network, zero GPU, zero real
PDB/mmCIF coordinates, zero sealed benchmark access, zero `ast.Assert`):
  - Test 1: Exact §453.4 2-Family Hierarchical Weighting Proof
  - Test 2: Blind Inference Label-Swap Invariance & Fail-Closed Supervision Rejection
  - Test 3: Out-of-Fold Mutation Invariance (Standardizer, Inner CV, & Linear-BT Weights)
  - Test 4: Same-S=10 Prefix Recompute Invariance, Full 10-Slot Consensus Dependence, & S1 Separation
  - Test 5: Fail-Closed Contract Violations (S=9, duplicates, bad SHAs, dates, NaN/Inf, sealed tags)
  - Test 6: Equivalent-Copy Permutation Invariance & Deterministic Tie-Breaking
  - Test 7: Evaluator Exact [L, H] Bounds, Resolution m=5/6/7, Envelope, G=0 -> NO_ESTIMAND, & Zero-Pair Denominator
  - Test 8: AST Audit Confirming 0 `ast.Assert` & Zero Legacy/Network/GPU Imports
  - Test 9: 2x Cold-Start Bit-Exact Verification (`deterministic_payload` SHA-256 vs `operational_metadata`)
"""
from __future__ import annotations

import ast
import copy
import datetime as _dt
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from trackb1_adapter_v1 import (  # noqa: E402
    S1DiagnosticView,
    bind_pools_and_supervision_strict,
    extract_s1_diagnostic_view,
    load_blind_pool_collection_strict,
    load_blind_target_pool_strict,
    load_supervision_table_strict,
)
from trackb1_contract_v1 import (  # noqa: E402
    BASE_CHECKPOINT_SHA256,
    L2_REG_GRID,
    LOCKED_MODEL_IDS,
    PRIMARY_MODEL_ID,
    REQUIRED_SAMPLING_SPEC,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STATUS_DELIVERED,
    STATUS_UNDELIVERED_PHYSICAL_FAILURE,
    STATUS_UNKNOWN_UNMEASURED,
    STRICT_POOL_SIZE,
    BlindCandidateRecord,
    BlindTargetPool,
    BlindTopology,
    SlotSupervisionRecord,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1IntegrityError,
    TrackB1LeakageError,
    compute_pool_manifest_sha256,
    compute_supervision_table_sha256,
    compute_target_supervision_sha256,
    compute_topology_sha256,
    sha256_hex_array,
    sha256_hex_json,
)
from trackb1_eval_v1 import (  # noqa: E402
    TIMEPOINT_LOCALREL_V3,
    TIMEPOINT_RAW,
    evaluate_compatible_sign_flip_envelope,
    evaluate_full_trackb1_suite,
    evaluate_model_comparison,
    exact_sign_flip_test,
)
from trackb1_features_v1 import (  # noqa: E402
    FEATURE_NAMES_45,
    TargetFeatureTable,
    canonicalize_equivalent_copies,
    extract_features_for_pool,
    rank_candidates_deterministic,
)
from trackb1_reranker_v1 import (  # noqa: E402
    ModelPoolPrediction,
    build_hierarchical_pairwise_dataset,
    fit_fold_standardizer,
    fit_linear_bt_with_inner_cv,
    run_outer_family_cv_dev,
    score_feature_table_blind,
)


# ---------------------------------------------------------------------------
# Fail-Closed Test Checking Utilities (Zero `ast.Assert`!)
# ---------------------------------------------------------------------------


class Gate0Failure(RuntimeError):
    """Raised when any Gate 0 verification check fails."""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise Gate0Failure(f"Gate 0 check failed: {msg}")


def _check_close(a: float, b: float, tol: float, msg: str) -> None:
    if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol):
        raise Gate0Failure(
            f"Gate 0 numeric check failed ({msg}): a={a!r}, b={b!r}, diff={abs(a - b)!r} > tol={tol!r}"
        )


def _check_raises(
    exc_type: type[BaseException],
    fn: Callable[[], Any],
    msg: str,
) -> None:
    try:
        fn()
    except exc_type:
        return
    except Exception as other:
        raise Gate0Failure(
            f"Gate 0 expected {exc_type.__name__} ({msg}), but got {type(other).__name__}: {other}"
        ) from other
    raise Gate0Failure(f"Gate 0 expected {exc_type.__name__} ({msg}), but call succeeded")


# ---------------------------------------------------------------------------
# Anonymous Synthetic RNP Topology, Blind Pool, & Supervision Builders
# ---------------------------------------------------------------------------


def _build_synthetic_rnp_topology(
    *,
    n_rna_copies: int = 1,
    rna_len: int = 5,
    n_prot_copies: int = 1,
    prot_len: int = 4,
    include_o3p: bool = True,
) -> BlindTopology:
    """Build an anonymous synthetic RNP BlindTopology (3 atoms/RNA token, 2 atoms/prot token).

    RNA token atom roles: 0=P, 1=C1', 2=O3'.
    Protein token atom roles: 0=N, 1=CA.
    """
    atom_to_token: List[int] = []
    atom_role: List[int] = []
    token_asym: List[int] = []
    token_ent: List[int] = []
    token_res: List[int] = []
    token_is_rna: List[bool] = []
    token_is_prot: List[bool] = []
    token_c1p: List[int] = []
    token_ca: List[int] = []
    o3p_pairs: List[Tuple[int, int]] = []

    tok_cursor = 0
    atom_cursor = 0
    asym_cursor = 0

    # Entity 0: RNA copies
    for _ in range(n_rna_copies):
        prev_o3p_atom: Optional[int] = None
        for r in range(rna_len):
            p_atom = atom_cursor
            c1p_atom = atom_cursor + 1
            o3p_atom = atom_cursor + 2
            atom_to_token.extend([tok_cursor, tok_cursor, tok_cursor])
            atom_role.extend([0, 1, 2])
            token_asym.append(asym_cursor)
            token_ent.append(0)
            token_res.append(r)
            token_is_rna.append(True)
            token_is_prot.append(False)
            token_c1p.append(c1p_atom)
            token_ca.append(-1)
            if include_o3p and prev_o3p_atom is not None:
                o3p_pairs.append((prev_o3p_atom, p_atom))
            prev_o3p_atom = o3p_atom
            tok_cursor += 1
            atom_cursor += 3
        asym_cursor += 1

    # Entity 1: Protein copies
    for _ in range(n_prot_copies):
        for r in range(prot_len):
            ca_atom = atom_cursor + 1
            atom_to_token.extend([tok_cursor, tok_cursor])
            atom_role.extend([0, 1])
            token_asym.append(asym_cursor)
            token_ent.append(1)
            token_res.append(r)
            token_is_rna.append(False)
            token_is_prot.append(True)
            token_c1p.append(-1)
            token_ca.append(ca_atom)
            tok_cursor += 1
            atom_cursor += 2
        asym_cursor += 1

    o3p_arr = (
        np.asarray(o3p_pairs, dtype=np.int64)
        if o3p_pairs
        else np.zeros((0, 2), dtype=np.int64)
    )
    return BlindTopology(
        n_tokens=tok_cursor,
        n_atoms=atom_cursor,
        atom_to_token=np.asarray(atom_to_token, dtype=np.int64),
        atom_role_in_token=np.asarray(atom_role, dtype=np.int64),
        token_asym_id=np.asarray(token_asym, dtype=np.int64),
        token_entity_id=np.asarray(token_ent, dtype=np.int64),
        token_entity_res_idx=np.asarray(token_res, dtype=np.int64),
        token_is_rna=np.asarray(token_is_rna, dtype=np.bool_),
        token_is_prot=np.asarray(token_is_prot, dtype=np.bool_),
        token_c1p_atom_idx=np.asarray(token_c1p, dtype=np.int64),
        token_ca_atom_idx=np.asarray(token_ca, dtype=np.int64),
        covalent_o3p_pairs=o3p_arr,
    )


def _generate_synthetic_slot_coords(
    topo: BlindTopology,
    rng: np.random.Generator,
    *,
    noise_scale: float,
    induce_clash: bool = False,
    break_o3p: bool = False,
) -> np.ndarray:
    """Generate clean, non-clashing 3D coordinates for a synthetic RNP topology."""
    coords = np.zeros((topo.n_atoms, 3), dtype=np.float64)
    # Place each chain along a distinct clean helical/linear track so O3'-P ~ 1.607 A
    for a in range(topo.n_atoms):
        t = int(topo.atom_to_token[a])
        asym = int(topo.token_asym_id[t])
        res = int(topo.token_entity_res_idx[t])
        role = int(topo.atom_role_in_token[a])
        is_rna = bool(topo.token_is_rna[t])

        if is_rna:
            # Chain offset separates copies distinctly; O3' of res r to P of res r+1 = 1.607 A
            base_x = res * 5.0
            base_y = asym * 11.0 + math.sin(res * 0.4) * 1.5
            base_z = asym * 3.5
            if role == 0:    # P
                pos = np.array([base_x, base_y, base_z], dtype=np.float64)
            elif role == 1:  # C1'
                pos = np.array([base_x + 1.7, base_y + 2.4, base_z + 0.8], dtype=np.float64)
            else:            # O3' placed 1.607 A before next residue's P
                next_y = asym * 11.0 + math.sin((res + 1) * 0.4) * 1.5
                pos = np.array([base_x + 3.393, next_y, base_z], dtype=np.float64)
        else:
            # Protein chain placed ~7.5 A away so RNA-protein interface is within 15 A
            base_x = res * 4.2 + 1.0
            base_y = 6.5 + (asym - 1) * 10.5
            base_z = 5.5 + (asym - 1) * 2.5
            if role == 0:  # N
                pos = np.array([base_x, base_y, base_z], dtype=np.float64)
            else:          # CA
                pos = np.array([base_x + 1.45, base_y + 1.2, base_z + 0.9], dtype=np.float64)
        coords[a] = pos

    # Apply smooth per-slot perturbation (preserving O3'-P bond length unless break_o3p=True)
    jitter = rng.normal(0.0, noise_scale, size=(topo.n_atoms, 3))
    coords = coords + jitter

    if not break_o3p and topo.covalent_o3p_pairs.shape[0] > 0:
        for pair in topo.covalent_o3p_pairs:
            a_o3p, a_p = int(pair[0]), int(pair[1])
            vec = coords[a_p] - coords[a_o3p]
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-6:
                coords[a_o3p] = coords[a_p] - (vec / nrm) * 1.607
    elif break_o3p and topo.covalent_o3p_pairs.shape[0] > 0:
        for pair in topo.covalent_o3p_pairs:
            coords[int(pair[0])] += np.array([2.5, 0.0, 0.0])

    if induce_clash and topo.n_atoms >= 10:
        # Force non-neighbor clash between residue 0 and a distant residue
        coords[topo.n_atoms - 1] = coords[0] + np.array([0.4, 0.0, 0.0])
        coords[topo.n_atoms - 2] = coords[1] + np.array([0.4, 0.0, 0.0])

    return coords


def _assemble_raw_blind_pool_dict(
    *,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    topo: BlindTopology,
    slot_coords: Sequence[np.ndarray],
    slot_native_scores: Sequence[Mapping[str, Optional[float]]],
    registry_id: str = "dualtrack_registry_v1",
) -> Dict[str, Any]:
    """Assemble a valid raw dict representing a strict S=10 BlindTargetPool."""
    topo_sha = compute_topology_sha256(topo)
    prov_obj = {
        "target_id": target_id,
        "family_id": family_id,
        "registry_id": registry_id,
        "synthetic_stage0": True,
    }
    prov_sha = sha256_hex_json(prov_obj)

    cand_records: List[BlindCandidateRecord] = []
    cand_dicts: List[Dict[str, Any]] = []
    for s in range(len(slot_coords)):
        arr = np.asarray(slot_coords[s], dtype=np.float64)
        csha = sha256_hex_array(arr, dtype=np.float64)
        ns = dict(slot_native_scores[s])
        cand_records.append(
            BlindCandidateRecord(
                slot_id=s,
                target_id=target_id,
                topology_sha256=topo_sha,
                coords=arr,
                coords_sha256=csha,
                native_scores=ns,
            )
        )
        cand_dicts.append(
            {
                "slot_id": s,
                "target_id": target_id,
                "topology_sha256": topo_sha,
                "coords": arr,
                "coords_sha256": csha,
                "native_scores": ns,
            }
        )

    manifest_sha = compute_pool_manifest_sha256(
        schema_version=SCHEMA_VERSION,
        target_id=target_id,
        family_id=family_id,
        partition=partition,
        release_date=release_date,
        registry_id=registry_id,
        base_checkpoint_sha256=BASE_CHECKPOINT_SHA256,
        input_provenance_sha256=prov_sha,
        sampling_spec=REQUIRED_SAMPLING_SPEC,
        topology_sha256=topo_sha,
        candidates=cand_records,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "release_date": release_date,
        "registry_id": registry_id,
        "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
        "input_provenance": prov_obj,
        "input_provenance_sha256": prov_sha,
        "sampling_spec": REQUIRED_SAMPLING_SPEC,
        "topology": topo,
        "topology_sha256": topo_sha,
        "candidates": cand_dicts,
        "pool_manifest_sha256": manifest_sha,
    }


def _assemble_raw_supervision_table(
    *,
    partition: str,
    target_entries: Sequence[Tuple[BlindTargetPool, Sequence[Tuple[str, Optional[float], Optional[str], Optional[float]]]]],
) -> Dict[str, Any]:
    """Assemble a valid raw dict for `load_supervision_table_strict`."""
    raw_targets: List[Dict[str, Any]] = []
    parsed_for_sha: Dict[str, TargetSupervisionRecord] = {}
    for pool, slot_specs in target_entries:
        slot_recs: List[SlotSupervisionRecord] = []
        slot_dicts: List[Dict[str, Any]] = []
        for s in REQUIRED_SLOT_IDS:
            r_st, r_val, l_st, l_val = slot_specs[s]
            csha = pool.candidates[s].coords_sha256
            slot_recs.append(
                SlotSupervisionRecord(
                    target_id=pool.target_id,
                    slot_id=s,
                    coords_sha256=csha,
                    raw_status=r_st,
                    raw_pr_dockq=r_val,
                    localrel_status=l_st,
                    localrel_pr_dockq=l_val,
                )
            )
            slot_dicts.append(
                {
                    "slot_id": s,
                    "coords_sha256": csha,
                    "raw_status": r_st,
                    "raw_pr_dockq": r_val,
                    "localrel_status": l_st,
                    "localrel_pr_dockq": l_val,
                }
            )
        sup_sha = compute_target_supervision_sha256(
            target_id=pool.target_id,
            family_id=pool.family_id,
            partition=partition,
            slots=slot_recs,
        )
        parsed_for_sha[pool.target_id] = TargetSupervisionRecord(
            target_id=pool.target_id,
            family_id=pool.family_id,
            partition=partition,
            slots=tuple(slot_recs),
            supervision_sha256=sup_sha,
        )
        raw_targets.append(
            {
                "target_id": pool.target_id,
                "family_id": pool.family_id,
                "partition": partition,
                "slots": slot_dicts,
                "supervision_sha256": sup_sha,
            }
        )

    tbl_sha = compute_supervision_table_sha256(
        schema_version=SCHEMA_VERSION,
        partition=partition,
        targets=parsed_for_sha,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "partition": partition,
        "targets": raw_targets,
        "table_sha256": tbl_sha,
    }


def _make_synthetic_dataset(
    *,
    partition: str,
    n_families: int,
    targets_per_family: Sequence[int],
    seed: int,
    include_localrel: bool = True,
) -> Tuple[Tuple[BlindTargetPool, ...], SupervisionTable]:
    """Generate a deterministic anonymous synthetic dataset with signal in geometry + consensus.

    Designed so that native ranking_score occasionally prefers a clashing / outlier slot,
    while true utility correlates strongly with clean geometry & high consensus.
    """
    rng = np.random.default_rng(seed)
    topo = _build_synthetic_rnp_topology(n_rna_copies=1, rna_len=6, n_prot_copies=1, prot_len=5)

    raw_pools: List[Dict[str, Any]] = []
    sup_inputs: List[Tuple[BlindTargetPool, List[Tuple[str, Optional[float], Optional[str], Optional[float]]]]] = []

    for f_idx in range(n_families):
        fam_id = f"syn_{partition.lower()}_fam_{f_idx:02d}"
        n_t = int(targets_per_family[f_idx])
        for t_idx in range(n_t):
            tid = f"{fam_id}_tgt_{t_idx:02d}"
            rel_date = (
                f"2020-{(f_idx % 9) + 1:02d}-{(t_idx % 20) + 5:02d}"
                if partition == "DEV"
                else f"2023-{(f_idx % 9) + 1:02d}-{(t_idx % 20) + 5:02d}"
            )

            # Build 10 slots:
            # - Slot 0: deceptive high native_score, but severe clash + outlier geometry (low utility)
            # - Slots 1..5: tight consensus cluster with clean geometry (high utility; slot 1 best)
            # - Slots 6..9: diverse medium/low quality decoys
            slot_coords: List[np.ndarray] = []
            slot_scores: List[Dict[str, Optional[float]]] = []
            slot_sups: List[Tuple[str, Optional[float], Optional[str], Optional[float]]] = []

            for s in REQUIRED_SLOT_IDS:
                if s == 0:
                    coords = _generate_synthetic_slot_coords(
                        topo, rng, noise_scale=1.8, induce_clash=True, break_o3p=True
                    )
                    rk = float(0.88 + rng.uniform(-0.02, 0.02))
                    raw_u = float(np.clip(0.18 + rng.uniform(-0.04, 0.04), 0.0, 1.0))
                elif 1 <= s <= 5:
                    coords = _generate_synthetic_slot_coords(
                        topo, rng, noise_scale=0.08 + 0.02 * s, induce_clash=False, break_o3p=False
                    )
                    rk = float(0.76 - 0.015 * s + rng.uniform(-0.01, 0.01))
                    raw_u = float(np.clip(0.86 - 0.04 * s + rng.uniform(-0.02, 0.02), 0.0, 1.0))
                else:
                    coords = _generate_synthetic_slot_coords(
                        topo, rng, noise_scale=0.75 + 0.15 * (s - 5), induce_clash=(s == 9), break_o3p=False
                    )
                    rk = float(0.62 - 0.03 * (s - 5) + rng.uniform(-0.02, 0.02))
                    raw_u = float(np.clip(0.45 - 0.06 * (s - 5) + rng.uniform(-0.02, 0.02), 0.0, 1.0))

                ns: Dict[str, Optional[float]] = {
                    "ranking_score": rk,
                    "ptm": float(np.clip(rk - 0.05, 0.0, 1.0)),
                    "iptm": float(np.clip(rk - 0.08, 0.0, 1.0)) if (s != 8) else None,
                    "gpde": float(max(0.5, 4.5 - 3.0 * rk)),
                    "plddt_mean_0_100": float(np.clip(55.0 + 40.0 * rk, 0.0, 100.0)),
                    "rna_mean_plddt": float(np.clip(50.0 + 42.0 * rk, 0.0, 100.0)),
                    "mean_pae": float(max(1.0, 12.0 - 8.0 * rk)),
                    "iface_mean_pae": float(max(1.5, 14.0 - 9.0 * rk)) if (s != 7) else None,
                }
                slot_coords.append(coords)
                slot_scores.append(ns)

                # Slot 9 is provably undelivered physical failure (exact 0.0) on alternating targets
                if s == 9 and (f_idx + t_idx) % 2 == 0:
                    r_st, r_val = STATUS_UNDELIVERED_PHYSICAL_FAILURE, 0.0
                else:
                    r_st, r_val = STATUS_DELIVERED, raw_u

                if include_localrel:
                    if r_st == STATUS_UNDELIVERED_PHYSICAL_FAILURE:
                        l_st, l_val = STATUS_UNDELIVERED_PHYSICAL_FAILURE, 0.0
                    else:
                        l_st = STATUS_DELIVERED
                        l_val = float(np.clip((r_val or 0.0) + 0.02, 0.0, 1.0))
                else:
                    l_st, l_val = None, None
                slot_sups.append((r_st, r_val, l_st, l_val))

            raw_p = _assemble_raw_blind_pool_dict(
                target_id=tid,
                family_id=fam_id,
                partition=partition,
                release_date=rel_date,
                topo=topo,
                slot_coords=slot_coords,
                slot_native_scores=slot_scores,
            )
            raw_pools.append(raw_p)
            pool_obj = load_blind_target_pool_strict(raw_p)
            sup_inputs.append((pool_obj, slot_sups))

    pools = load_blind_pool_collection_strict(raw_pools, expected_partition=partition)
    raw_sup = _assemble_raw_supervision_table(partition=partition, target_entries=sup_inputs)
    sup_table = load_supervision_table_strict(raw_sup, expected_partition=partition)
    return pools, sup_table


# ---------------------------------------------------------------------------
# Test 1: Exact §453.4 2-Family Hierarchical Weighting Proof
# ---------------------------------------------------------------------------


def test_1_exact_hierarchical_weighting() -> Dict[str, Any]:
    pools, _ = _make_synthetic_dataset(
        partition="DEV",
        n_families=3,
        targets_per_family=[2, 1, 1],
        seed=101,
        include_localrel=False,
    )
    fts = [extract_features_for_pool(p) for p in pools]
    # Family 0: 2 targets -> tgt 0 has EXACTLY 1 valid comparison; tgt 1 has EXACTLY 3 valid comparisons
    # Family 1: 1 target  -> tgt 2 has EXACTLY 45 valid comparisons (all 10 slots strictly distinct)
    # Family 2: 1 target  -> tgt 3 has 0 valid comparisons (all tied -> logged, not weighted)
    by_tid = {p.target_id: p for p in pools}
    t_f0_0 = by_tid["syn_dev_fam_00_tgt_00"]
    t_f0_1 = by_tid["syn_dev_fam_00_tgt_01"]
    t_f1_0 = by_tid["syn_dev_fam_01_tgt_00"]
    t_f2_0 = by_tid["syn_dev_fam_02_tgt_00"]

    # Target f0_0: 2 observed distinct slots (slot 0=0.9, slot 1=0.2), slots 2..9 UNKNOWN -> 1 valid pair
    spec_f0_0 = [
        (STATUS_DELIVERED, 0.9, None, None),
        (STATUS_DELIVERED, 0.2, None, None),
    ] + [(STATUS_UNKNOWN_UNMEASURED, None, None, None)] * 8

    # Target f0_1: 3 observed distinct slots (0.9, 0.5, 0.1), slots 3..9 UNKNOWN -> C(3,2) = 3 valid pairs
    spec_f0_1 = [
        (STATUS_DELIVERED, 0.9, None, None),
        (STATUS_DELIVERED, 0.5, None, None),
        (STATUS_DELIVERED, 0.1, None, None),
    ] + [(STATUS_UNKNOWN_UNMEASURED, None, None, None)] * 7

    # Target f1_0: 10 strictly distinct utilities -> C(10,2) = 45 valid pairs
    spec_f1_0 = [(STATUS_DELIVERED, 0.05 + 0.09 * s, None, None) for s in range(10)]

    # Target f2_0: all 10 tied at 0.5 -> 0 valid pairs
    spec_f2_0 = [(STATUS_DELIVERED, 0.5, None, None) for _ in range(10)]

    # Part A: Exact 2-family check (Family 0 & Family 1 only)
    sup_2fam = load_supervision_table_strict(
        _assemble_raw_supervision_table(
            partition="DEV",
            target_entries=[(t_f0_0, spec_f0_0), (t_f0_1, spec_f0_1), (t_f1_0, spec_f1_0)],
        ),
        expected_partition="DEV",
    )
    fts_2 = [ft for ft in fts if ft.target_id in sup_2fam.targets]
    sups_2 = [sup_2fam.targets[ft.target_id] for ft in fts_2]
    std_2 = fit_fold_standardizer(fts_2, feature_indices=range(45))
    D2, y2, w2, audit2 = build_hierarchical_pairwise_dataset(fts_2, sups_2, std_2)

    _check(audit2.target_valid_pair_counts[t_f0_0.target_id] == 1, "t_f0_0 must have 1 valid pair")
    _check(audit2.target_valid_pair_counts[t_f0_1.target_id] == 3, "t_f0_1 must have 3 valid pairs")
    _check(audit2.target_valid_pair_counts[t_f1_0.target_id] == 45, "t_f1_0 must have 45 valid pairs")
    _check(D2.shape == (2 * (1 + 3 + 45), 45), f"Unexpected D2 shape {D2.shape}")
    _check_close(audit2.family_weights["syn_dev_fam_00"], 0.5, 1e-15, "Family 1 weight == 0.5")
    _check_close(audit2.family_weights["syn_dev_fam_01"], 0.5, 1e-15, "Family 2 weight == 0.5")
    _check_close(audit2.target_weights[t_f0_0.target_id], 0.25, 1e-15, "Fam1 tgt0 weight == 0.25")
    _check_close(audit2.target_weights[t_f0_1.target_id], 0.25, 1e-15, "Fam1 tgt1 weight == 0.25")
    _check_close(audit2.target_weights[t_f1_0.target_id], 0.5, 1e-15, "Fam2 tgt0 weight == 0.5")
    _check_close(audit2.total_pos_weight, 0.5, 1e-15, "Global pos half-mass == 0.5")
    _check_close(audit2.total_neg_weight, 0.5, 1e-15, "Global neg half-mass == 0.5")
    _check_close(audit2.total_weight, 1.0, 1e-15, "Global total weight == 1.0")
    for fid in ("syn_dev_fam_00", "syn_dev_fam_01"):
        _check_close(
            audit2.family_pos_weights[fid],
            audit2.family_neg_weights[fid],
            1e-15,
            f"Family {fid} pos/neg half-mass equal",
        )
    for tid in (t_f0_0.target_id, t_f0_1.target_id, t_f1_0.target_id):
        _check_close(
            audit2.target_pos_weights[tid],
            audit2.target_neg_weights[tid],
            1e-15,
            f"Target {tid} pos/neg half-mass equal",
        )
    _check_close(float(np.sum(w2[y2 > 0.5])), 0.5, 1e-15, "Sample array pos sum == 0.5")
    _check_close(float(np.sum(w2[y2 < 0.5])), 0.5, 1e-15, "Sample array neg sum == 0.5")

    # Part B: Include 3rd family with 0 valid pairs -> explicitly audited, active weights unchanged
    sup_3fam = load_supervision_table_strict(
        _assemble_raw_supervision_table(
            partition="DEV",
            target_entries=[
                (t_f0_0, spec_f0_0),
                (t_f0_1, spec_f0_1),
                (t_f1_0, spec_f1_0),
                (t_f2_0, spec_f2_0),
            ],
        ),
        expected_partition="DEV",
    )
    sups_3 = [sup_3fam.targets[ft.target_id] for ft in fts]
    std_3 = fit_fold_standardizer(fts, feature_indices=range(45))
    _, _, _, audit3 = build_hierarchical_pairwise_dataset(fts, sups_3, std_3)
    _check(audit3.n_families_total_in_fold == 3, "All 3 families counted in fold")
    _check(audit3.n_families_active == 2, "2 active families")
    _check(audit3.zero_valid_pair_families == ("syn_dev_fam_02",), "Zero-pair family logged")
    _check(audit3.n_targets_zero_valid_pairs == 1, "Zero-pair target logged")
    _check_close(audit3.family_weights["syn_dev_fam_00"], 0.5, 1e-15, "Active fam0 still 0.5")
    _check_close(audit3.family_weights["syn_dev_fam_01"], 0.5, 1e-15, "Active fam1 still 0.5")

    return {
        "fam1_weight": audit2.family_weights["syn_dev_fam_00"],
        "fam2_weight": audit2.family_weights["syn_dev_fam_01"],
        "fam1_target_weights": [
            audit2.target_weights[t_f0_0.target_id],
            audit2.target_weights[t_f0_1.target_id],
        ],
        "zero_pair_family_logged": list(audit3.zero_valid_pair_families),
    }


# ---------------------------------------------------------------------------
# Test 2: Blind Inference Label-Swap Invariance & Supervision Rejection
# ---------------------------------------------------------------------------


def test_2_blind_label_swap_and_firewall() -> Dict[str, Any]:
    dev_pools, dev_sup = _make_synthetic_dataset(
        partition="DEV", n_families=4, targets_per_family=[2, 2, 2, 2], seed=201
    )
    test_pools, test_sup_orig = _make_synthetic_dataset(
        partition="TEST", n_families=2, targets_per_family=[2, 2], seed=202
    )

    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    dev_sups = [dev_sup.targets[ft.target_id] for ft in dev_fts]
    fitted_b1_45 = fit_linear_bt_with_inner_cv(
        dev_fts, dev_sups, model_id=PRIMARY_MODEL_ID, inner_n_folds=4, inner_seed=203
    )

    # Extract blind features & scores on TEST before mutating TEST supervision
    fts_before = [extract_features_for_pool(p) for p in test_pools]
    preds_before = {
        mid: [
            score_feature_table_blind(
                ft,
                model_id=mid,
                fitted_model=(fitted_b1_45 if mid == PRIMARY_MODEL_ID else None),
            )
            for ft in fts_before
        ]
        for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID)
    }

    # Drastically mutate TEST supervision table (invert all utilities and swap statuses)
    mutated_entries = []
    for pool in test_pools:
        orig_rec = test_sup_orig.targets[pool.target_id]
        mut_slots = []
        for s in REQUIRED_SLOT_IDS:
            orig_s = orig_rec.slots[s]
            if orig_s.raw_status == STATUS_DELIVERED and orig_s.raw_pr_dockq is not None:
                mut_slots.append((STATUS_DELIVERED, 1.0 - orig_s.raw_pr_dockq, None, None))
            else:
                mut_slots.append((STATUS_UNKNOWN_UNMEASURED, None, None, None))
        mutated_entries.append((pool, mut_slots))
    test_sup_mutated = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=mutated_entries),
        expected_partition="TEST",
    )
    _check(
        test_sup_mutated.table_sha256 != test_sup_orig.table_sha256,
        "Mutated supervision table must differ from original",
    )

    # Re-extract blind features & blind scores -> MUST be bit-exact identical
    fts_after = [extract_features_for_pool(p) for p in test_pools]
    for fb, fa in zip(fts_before, fts_after):
        _check(np.array_equal(fb.X, fa.X), f"Blind X changed on {fb.target_id}")
        _check(np.array_equal(fb.X_present, fa.X_present), f"Blind X_present changed on {fb.target_id}")
        _check(fb.feature_table_sha256 == fa.feature_table_sha256, "Blind feature SHA changed")

    for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID):
        preds_after = [
            score_feature_table_blind(
                ft,
                model_id=mid,
                fitted_model=(fitted_b1_45 if mid == PRIMARY_MODEL_ID else None),
            )
            for ft in fts_after
        ]
        for pb, pa in zip(preds_before[mid], preds_after):
            _check(pb.scores == pa.scores, f"Blind scores changed for {mid}")
            _check(pb.ranked_slot_ids == pa.ranked_slot_ids, f"Blind ranking changed for {mid}")
            _check(pb.prediction_sha256 == pa.prediction_sha256, f"Blind pred SHA changed for {mid}")

    # Inject forbidden keys at top level AND nested inside candidate/metadata -> MUST raise TrackB1LeakageError
    topo = _build_synthetic_rnp_topology()
    rng = np.random.default_rng(209)
    base_raw = _assemble_raw_blind_pool_dict(
        target_id="leak_probe_01",
        family_id="leak_fam_01",
        partition="TEST",
        release_date="2023-05-01",
        topo=topo,
        slot_coords=[_generate_synthetic_slot_coords(topo, rng, noise_scale=0.1) for _ in range(10)],
        slot_native_scores=[{"ranking_score": 0.5 + 0.01 * s} for s in range(10)],
    )
    forbidden_probes = [
        ("top", "gt_coords", [[0.0, 0.0, 0.0]]),
        ("top", "gt_atom_mask", [1, 1, 1]),
        ("top", "reference_mmcif", "/forbidden/ref.cif"),
        ("top", "pr_dockq", 0.77),
        ("top", "y_label", [0.1] * 10),
        ("top", "delivery_status", "DELIVERED"),
        ("top", "is_delivered", True),
        ("top", "oracle_score", 0.91),
        ("cand", "pr_dockq", 0.85),
        ("cand", "y_label", 1.0),
        ("cand", "gt_coords", [[1.0, 2.0, 3.0]]),
        ("prov", "oracle_slot", 2),
        ("top", "rfm2d_soft_f1", 0.65),
    ]
    for loc, key, val in forbidden_probes:
        bad = copy.deepcopy(base_raw)
        if loc == "top":
            bad[key] = val
        elif loc == "cand":
            bad["candidates"][3][key] = val
        else:
            bad["input_provenance"][key] = val
        _check_raises(
            TrackB1LeakageError,
            lambda b=bad: load_blind_target_pool_strict(b),
            f"Forbidden key `{key}` at `{loc}` must raise TrackB1LeakageError",
        )

    return {
        "n_forbidden_probes_rejected": len(forbidden_probes),
        "blind_b1_45_pred_shas": [p.prediction_sha256 for p in preds_before[PRIMARY_MODEL_ID]],
    }


# ---------------------------------------------------------------------------
# Test 3: Out-of-Fold Mutation Invariance
# ---------------------------------------------------------------------------


def test_3_oof_mutation_invariance() -> Dict[str, Any]:
    dev_pools, dev_sup = _make_synthetic_dataset(
        partition="DEV", n_families=6, targets_per_family=[2, 2, 2, 2, 2, 2], seed=301
    )
    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    dev_sups = [dev_sup.targets[ft.target_id] for ft in dev_fts]

    cv_orig = run_outer_family_cv_dev(
        dev_fts, dev_sups, n_outer_folds=3, inner_n_folds=3, outer_seed=302, inner_seed=303
    )
    fold0 = cv_orig.folds[0]
    val_fams_0 = set(fold0.val_families)
    _check(len(val_fams_0) >= 1, "Outer fold 0 must have >= 1 validation family")
    _check(cv_orig.primary_model_id == PRIMARY_MODEL_ID, "Primary model must be hard-locked B1_45")
    _check(
        cv_orig.multi_spec_oof_winner_selection_enabled is False,
        "Multi-spec OOF winner selection must be disabled",
    )

    # Mutate BOTH features AND labels on ALL held-out fold-0 targets!
    mut_fts: List[TargetFeatureTable] = []
    mut_sups: List[TargetSupervisionRecord] = []
    for ft, sup in zip(dev_fts, dev_sups):
        if ft.family_id in val_fams_0:
            X_mut = ft.X * -17.5 + 999.0
            mut_fts.append(
                TargetFeatureTable(
                    target_id=ft.target_id,
                    family_id=ft.family_id,
                    partition=ft.partition,
                    pool_manifest_sha256=ft.pool_manifest_sha256,
                    slot_ids=ft.slot_ids,
                    coords_sha256=ft.coords_sha256,
                    feature_names=ft.feature_names,
                    X=X_mut,
                    X_present=ft.X_present.copy(),
                    X_imputed_mask=ft.X_imputed_mask.copy(),
                    native_ranking_score=ft.native_ranking_score.copy(),
                    clash_lt2_per_atom=ft.clash_lt2_per_atom.copy(),
                    o3p_present_mask=ft.o3p_present_mask.copy(),
                    o3p_bad_frac=ft.o3p_bad_frac.copy(),
                    feature_table_sha256=ft.feature_table_sha256,
                )
            )
            new_slots = tuple(
                SlotSupervisionRecord(
                    target_id=sl.target_id,
                    slot_id=sl.slot_id,
                    coords_sha256=sl.coords_sha256,
                    raw_status=STATUS_UNKNOWN_UNMEASURED if sl.slot_id % 2 == 0 else STATUS_DELIVERED,
                    raw_pr_dockq=None if sl.slot_id % 2 == 0 else 0.01 * sl.slot_id,
                )
                for sl in sup.slots
            )
            mut_sups.append(
                TargetSupervisionRecord(
                    target_id=sup.target_id,
                    family_id=sup.family_id,
                    partition=sup.partition,
                    slots=new_slots,
                    supervision_sha256=compute_target_supervision_sha256(
                        target_id=sup.target_id,
                        family_id=sup.family_id,
                        partition=sup.partition,
                        slots=new_slots,
                    ),
                )
            )
        else:
            mut_fts.append(ft)
            mut_sups.append(sup)

    cv_mut = run_outer_family_cv_dev(
        mut_fts, mut_sups, n_outer_folds=3, inner_n_folds=3, outer_seed=302, inner_seed=303
    )
    fold0_mut = cv_mut.folds[0]

    for mid in ("B1_19", "B1_33", "B1_45"):
        m_orig = fold0.fitted_models[mid]
        m_mut = fold0_mut.fitted_models[mid]
        _check(
            np.array_equal(m_orig.standardizer.loc, m_mut.standardizer.loc),
            f"{mid} fold-0 standardizer loc mutated by held-out fold!",
        )
        _check(
            np.array_equal(m_orig.standardizer.scale, m_mut.standardizer.scale),
            f"{mid} fold-0 standardizer scale mutated by held-out fold!",
        )
        _check(
            m_orig.selected_l2 == m_mut.selected_l2,
            f"{mid} fold-0 selected_l2 mutated by held-out fold!",
        )
        _check(
            np.array_equal(m_orig.weights, m_mut.weights),
            f"{mid} fold-0 Linear-BT weights mutated by held-out fold!",
        )
        _check(
            m_orig.model_sha256 == m_mut.model_sha256,
            f"{mid} fold-0 model_sha256 mutated by held-out fold!",
        )

    return {
        "fold0_val_families": list(fold0.val_families),
        "fold0_b1_45_sha256": fold0.fitted_models["B1_45"].model_sha256,
        "fold0_b1_45_l2": fold0.fitted_models["B1_45"].selected_l2,
    }


# ---------------------------------------------------------------------------
# Test 4: Same-S=10 Prefix Recompute Invariance & S1 Diagnostic Separation
# ---------------------------------------------------------------------------


def test_4_prefix_recompute_and_s1_separation() -> Dict[str, Any]:
    pools, _ = _make_synthetic_dataset(
        partition="TEST", n_families=1, targets_per_family=[1], seed=401
    )
    pool = pools[0]

    # 1. Exact S=10 recompute invariance
    ft_a = extract_features_for_pool(pool)
    ft_b = extract_features_for_pool(pool)
    _check(np.array_equal(ft_a.X, ft_b.X), "Same-S=10 recompute must be bit-exact")
    _check(
        ft_a.feature_table_sha256 == ft_b.feature_table_sha256,
        "Same-S=10 feature_table_sha256 must match",
    )

    # 2. Mutate slot 9 ONLY -> verify S=10 consensus features on slots 0..8 CHANGE
    mut_coords = [c.coords.copy() for c in pool.candidates]
    mut_coords[9] = mut_coords[9] + np.array([35.0, -25.0, 40.0]) * np.linspace(
        0.5, 2.5, pool.topology.n_atoms
    )[:, None]
    mut_scores = [dict(c.native_scores) for c in pool.candidates]
    raw_mut9 = _assemble_raw_blind_pool_dict(
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        topo=pool.topology,
        slot_coords=mut_coords,
        slot_native_scores=mut_scores,
    )
    pool_mut9 = load_blind_target_pool_strict(raw_mut9)
    ft_mut9 = extract_features_for_pool(pool_mut9)

    cons_cols = slice(33, 45)
    max_cons_diff_0_8 = float(np.max(np.abs(ft_a.X[:9, cons_cols] - ft_mut9.X[:9, cons_cols])))
    _check(
        max_cons_diff_0_8 > 1e-4,
        f"S=10 consensus on slots 0..8 MUST depend on slot 9; got diff={max_cons_diff_0_8}",
    )

    # 3. S1 diagnostic view (slot 0) MUST remain bit-exact identical when slot 9 is mutated,
    #    be tagged ineligible for formal scoring, and be rejected by formal extractors/scorers.
    s1_orig = extract_s1_diagnostic_view(pool, slot_id=0)
    s1_mut9 = extract_s1_diagnostic_view(pool_mut9, slot_id=0)
    _check(s1_orig.eligible_for_formal_scoring is False, "S1 view must be ineligible for formal scoring")
    _check(s1_orig.view_mode == "S1_INTEGRITY_DIAGNOSTIC_ONLY", "S1 view mode tag mismatch")
    _check(
        s1_orig.diagnostic_sha256 == s1_mut9.diagnostic_sha256,
        "S1 diagnostic view on slot 0 must be invariant to slot 9 mutation",
    )
    _check_raises(
        TrackB1ContractError,
        lambda: extract_features_for_pool(s1_orig),  # type: ignore[arg-type]
        "Passing S1DiagnosticView to formal S=10 feature extractor must fail closed",
    )
    _check_raises(
        TrackB1ContractError,
        lambda: score_feature_table_blind(s1_orig, model_id="B0_native"),  # type: ignore[arg-type]
        "Passing S1DiagnosticView to formal scorer must fail closed",
    )

    return {
        "s10_feature_sha256": ft_a.feature_table_sha256,
        "slot9_mutation_cons_diff_0_8": round(max_cons_diff_0_8, 9),
        "s1_diagnostic_sha256": s1_orig.diagnostic_sha256,
    }


# ---------------------------------------------------------------------------
# Test 5: Fail-Closed Contract Violations
# ---------------------------------------------------------------------------


def test_5_fail_closed_contract_violations() -> Dict[str, Any]:
    topo = _build_synthetic_rnp_topology()
    rng = np.random.default_rng(501)
    base_coords = [_generate_synthetic_slot_coords(topo, rng, noise_scale=0.1) for _ in range(10)]
    base_scores = [{"ranking_score": 0.5 + 0.02 * s} for s in range(10)]

    def _fresh_valid(partition: str = "DEV", release_date: str = "2021-09-30") -> Dict[str, Any]:
        return _assemble_raw_blind_pool_dict(
            target_id="contract_tgt_01",
            family_id="contract_fam_01",
            partition=partition,
            release_date=release_date,
            topo=topo,
            slot_coords=[c.copy() for c in base_coords],
            slot_native_scores=[dict(d) for d in base_scores],
        )

    # Sanity: exact boundary dates PASS
    p_dev_edge = load_blind_target_pool_strict(_fresh_valid("DEV", "2021-09-30"))
    p_test_lo = load_blind_target_pool_strict(_fresh_valid("TEST", "2021-10-01"))
    p_test_hi = load_blind_target_pool_strict(_fresh_valid("TEST", "2025-06-30"))
    _check(p_dev_edge.release_date == "2021-09-30", "DEV boundary date failed")
    _check(p_test_lo.release_date == "2021-10-01", "TEST lower boundary date failed")
    _check(p_test_hi.release_date == "2025-06-30", "TEST upper boundary date failed")

    violations_checked = 0

    # 1. Short pool S=9
    bad_s9 = _fresh_valid()
    bad_s9["candidates"] = bad_s9["candidates"][:9]
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_s9), "S=9 short pool")
    violations_checked += 1

    # 2. Oversized pool S=11
    bad_s11 = _fresh_valid()
    extra = copy.deepcopy(bad_s11["candidates"][9])
    extra["slot_id"] = 10
    bad_s11["candidates"].append(extra)
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_s11), "S=11 pool")
    violations_checked += 1

    # 3. Duplicate slot index
    bad_dup = _fresh_valid()
    bad_dup["candidates"][9]["slot_id"] = 8
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_dup), "Duplicate slot_id")
    violations_checked += 1

    # 4. Bad coords_sha256
    bad_csha = _fresh_valid()
    bad_csha["candidates"][4]["coords_sha256"] = "0" * 64
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_csha), "Bad coords_sha256")
    violations_checked += 1

    # 5. Bad pool_manifest_sha256
    bad_msha = _fresh_valid()
    bad_msha["pool_manifest_sha256"] = "f" * 64
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_msha), "Bad manifest SHA")
    violations_checked += 1

    # 6. Bad base_checkpoint_sha256
    bad_ckpt = _fresh_valid()
    bad_ckpt["base_checkpoint_sha256"] = "a" * 64
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_ckpt), "Bad checkpoint SHA")
    violations_checked += 1

    # 7. Cross-pool target_id mismatch
    bad_tid = _fresh_valid()
    bad_tid["candidates"][2]["target_id"] = "other_target_99"
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_tid), "Cross-pool target_id")
    violations_checked += 1

    # 8. Cross-slot topology_sha256 mismatch
    bad_tsha = _fresh_valid()
    bad_tsha["candidates"][5]["topology_sha256"] = "b" * 64
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_tsha), "Cross-slot topo SHA")
    violations_checked += 1

    # 9. Out-of-window DEV date (2021-10-01)
    bad_dev_date = _fresh_valid("DEV", "2021-10-01")
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_dev_date), "DEV date 2021-10-01")
    violations_checked += 1

    # 10. Out-of-window TEST date (2025-07-01 and 2021-09-30)
    bad_test_hi = _fresh_valid("TEST", "2025-07-01")
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_test_hi), "TEST date 2025-07-01")
    violations_checked += 1
    bad_test_lo = _fresh_valid("TEST", "2021-09-30")
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_test_lo), "TEST date 2021-09-30")
    violations_checked += 1

    # 11. NaN native score & Inf coordinate
    bad_nan_score = _fresh_valid()
    bad_nan_score["candidates"][0]["native_scores"]["ptm"] = float("nan")
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_nan_score), "NaN native score")
    violations_checked += 1

    bad_inf_coord = _fresh_valid()
    bad_inf_coord["candidates"][1]["coords"][0, 0] = float("inf")
    _check_raises(TrackB1IntegrityError, lambda: load_blind_target_pool_strict(bad_inf_coord), "Inf coordinate")
    violations_checked += 1

    # 12. Wrong sampling_spec
    bad_spec = _fresh_valid()
    bad_spec["sampling_spec"] = "C5_1xS5_200"
    _check_raises(TrackB1ContractError, lambda: load_blind_target_pool_strict(bad_spec), "Wrong sampling_spec")
    violations_checked += 1

    # 13. Sealed benchmark tag contamination
    bad_sealed = _fresh_valid()
    bad_sealed["registry_id"] = "Sealed71_registry"
    _check_raises(TrackB1LeakageError, lambda: load_blind_target_pool_strict(bad_sealed), "Sealed benchmark tag")
    violations_checked += 1

    return {"n_contract_violations_rejected": violations_checked}


# ---------------------------------------------------------------------------
# Test 6: Equivalent-Copy Permutation Invariance & Deterministic Tie-Breaking
# ---------------------------------------------------------------------------


def _swap_equivalent_copies_in_structure(
    topo: BlindTopology,
    coords: np.ndarray,
    *,
    swap_rna_copies: bool = True,
    swap_prot_copies: bool = True,
) -> Tuple[BlindTopology, np.ndarray]:
    """Permute identical copies (asym 0 <-> asym 1 for RNA; asym 2 <-> asym 3 for protein)."""
    # Group tokens by asym_id
    chains: Dict[int, List[int]] = {}
    for t in range(topo.n_tokens):
        chains.setdefault(int(topo.token_asym_id[t]), []).append(t)

    # Expect asym 0,1 = RNA entity 0; asym 2,3 = protein entity 1
    new_chain_order = [
        1 if swap_rna_copies else 0,
        0 if swap_rna_copies else 1,
        3 if swap_prot_copies else 2,
        2 if swap_prot_copies else 3,
    ]
    new_to_old_tok: List[int] = []
    new_asym_ids: List[int] = []
    for new_asym, old_asym in enumerate(new_chain_order):
        t_list = chains[old_asym]
        new_to_old_tok.extend(t_list)
        new_asym_ids.extend([new_asym] * len(t_list))

    atoms_by_tok: Dict[int, List[int]] = {t: [] for t in range(topo.n_tokens)}
    for a in range(topo.n_atoms):
        atoms_by_tok[int(topo.atom_to_token[a])].append(a)

    new_to_old_atom: List[int] = []
    for old_t in new_to_old_tok:
        new_to_old_atom.extend(atoms_by_tok[old_t])

    t_perm = np.asarray(new_to_old_tok, dtype=np.int64)
    a_perm = np.asarray(new_to_old_atom, dtype=np.int64)
    old_to_new_tok = np.empty(topo.n_tokens, dtype=np.int64)
    old_to_new_tok[t_perm] = np.arange(topo.n_tokens, dtype=np.int64)
    old_to_new_atom = np.empty(topo.n_atoms, dtype=np.int64)
    old_to_new_atom[a_perm] = np.arange(topo.n_atoms, dtype=np.int64)

    raw_c1p = topo.token_c1p_atom_idx[t_perm]
    new_c1p = np.where(raw_c1p >= 0, old_to_new_atom[np.maximum(raw_c1p, 0)], -1).astype(np.int64)
    raw_ca = topo.token_ca_atom_idx[t_perm]
    new_ca = np.where(raw_ca >= 0, old_to_new_atom[np.maximum(raw_ca, 0)], -1).astype(np.int64)
    new_o3p = (
        old_to_new_atom[topo.covalent_o3p_pairs].astype(np.int64)
        if topo.covalent_o3p_pairs.shape[0] > 0
        else np.zeros((0, 2), dtype=np.int64)
    )

    new_topo = BlindTopology(
        n_tokens=topo.n_tokens,
        n_atoms=topo.n_atoms,
        atom_to_token=old_to_new_tok[topo.atom_to_token[a_perm]],
        atom_role_in_token=topo.atom_role_in_token[a_perm].copy(),
        token_asym_id=np.asarray(new_asym_ids, dtype=np.int64),
        token_entity_id=topo.token_entity_id[t_perm].copy(),
        token_entity_res_idx=topo.token_entity_res_idx[t_perm].copy(),
        token_is_rna=topo.token_is_rna[t_perm].copy(),
        token_is_prot=topo.token_is_prot[t_perm].copy(),
        token_c1p_atom_idx=new_c1p,
        token_ca_atom_idx=new_ca,
        covalent_o3p_pairs=new_o3p,
    )
    return new_topo, coords[a_perm].copy()


def test_6_copy_permutation_invariance_and_tiebreak() -> Dict[str, Any]:
    topo = _build_synthetic_rnp_topology(n_rna_copies=2, rna_len=5, n_prot_copies=2, prot_len=4)
    rng = np.random.default_rng(601)
    coords_orig = [
        _generate_synthetic_slot_coords(topo, rng, noise_scale=0.15 + 0.05 * s) for s in range(10)
    ]
    scores = [
        {
            "ranking_score": 0.65 + 0.02 * ((s * 3) % 10),
            "ptm": 0.60 + 0.01 * s,
            "iptm": 0.55 + 0.015 * s,
            "gpde": 2.5 - 0.1 * s,
            "plddt_mean_0_100": 75.0 + s,
        }
        for s in range(10)
    ]

    pool_orig = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id="homodimer_rnp_01",
            family_id="homodimer_fam_01",
            partition="TEST",
            release_date="2023-03-15",
            topo=topo,
            slot_coords=coords_orig,
            slot_native_scores=scores,
        )
    )

    # (a) Pool-wide swap of BOTH identical RNA copies AND identical protein copies
    swapped_pairs = [
        _swap_equivalent_copies_in_structure(topo, c, swap_rna_copies=True, swap_prot_copies=True)
        for c in coords_orig
    ]
    topo_swapped = swapped_pairs[0][0]
    coords_swapped_all = [p[1] for p in swapped_pairs]
    pool_swapped_all = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id="homodimer_rnp_01",
            family_id="homodimer_fam_01",
            partition="TEST",
            release_date="2023-03-15",
            topo=topo_swapped,
            slot_coords=coords_swapped_all,
            slot_native_scores=scores,
        )
    )

    # (b) Single-slot swap of identical RNA copies on slot 4 ONLY (same topology!)
    coords_swap_slot4 = [c.copy() for c in coords_orig]
    _, c4_swapped = _swap_equivalent_copies_in_structure(
        topo, coords_orig[4], swap_rna_copies=True, swap_prot_copies=False
    )
    coords_swap_slot4[4] = c4_swapped
    pool_swap_slot4 = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id="homodimer_rnp_01",
            family_id="homodimer_fam_01",
            partition="TEST",
            release_date="2023-03-15",
            topo=topo,
            slot_coords=coords_swap_slot4,
            slot_native_scores=scores,
        )
    )

    # Verify canonicalize_equivalent_copies produces bit-exact canonical coords
    c_a = canonicalize_equivalent_copies(coords_orig[4], topo)
    c_b = canonicalize_equivalent_copies(coords_swapped_all[4], topo_swapped)
    c_c = canonicalize_equivalent_copies(coords_swap_slot4[4], topo)
    _check(np.array_equal(c_a.coords, c_b.coords), "Canonical coords differ after pool-wide copy swap")
    _check(np.array_equal(c_a.coords, c_c.coords), "Canonical coords differ after slot-4 copy swap")

    ft_orig = extract_features_for_pool(pool_orig)
    ft_swap_all = extract_features_for_pool(pool_swapped_all)
    ft_swap_s4 = extract_features_for_pool(pool_swap_slot4)

    _check(
        np.array_equal(ft_orig.X, ft_swap_all.X),
        f"Features differ after pool-wide copy swap (max_diff={float(np.max(np.abs(ft_orig.X - ft_swap_all.X)))})",
    )
    _check(
        np.array_equal(ft_orig.X_present, ft_swap_all.X_present),
        "X_present differs after pool-wide copy swap",
    )
    _check(
        np.array_equal(ft_orig.X, ft_swap_s4.X),
        f"Features differ after single-slot copy swap (max_diff={float(np.max(np.abs(ft_orig.X - ft_swap_s4.X)))})",
    )

    # Verify bit-exact identical scores & rankings on B0_native, B0_phys, and fitted B1_45
    dev_pools, dev_sup = _make_synthetic_dataset(
        partition="DEV", n_families=4, targets_per_family=[1, 1, 1, 1], seed=602
    )
    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    dev_sups = [dev_sup.targets[ft.target_id] for ft in dev_fts]
    model_45 = fit_linear_bt_with_inner_cv(
        dev_fts, dev_sups, model_id=PRIMARY_MODEL_ID, inner_n_folds=4, inner_seed=603
    )

    for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID):
        fm = model_45 if mid == PRIMARY_MODEL_ID else None
        p0 = score_feature_table_blind(ft_orig, model_id=mid, fitted_model=fm)
        p1 = score_feature_table_blind(ft_swap_all, model_id=mid, fitted_model=fm)
        p2 = score_feature_table_blind(ft_swap_s4, model_id=mid, fitted_model=fm)
        _check(p0.scores == p1.scores and p0.ranked_slot_ids == p1.ranked_slot_ids, f"{mid} pool-swap diff")
        _check(p0.scores == p2.scores and p0.ranked_slot_ids == p2.ranked_slot_ids, f"{mid} slot4-swap diff")

    # (c) Deterministic tie-breaking: (score_desc, native_score_desc, slot_id_asc)
    ranked_tie = rank_candidates_deterministic(
        scores=[0.5, 0.9, 0.9, 0.9, 0.9, 0.1],
        native_ranking_scores=[0.99, 0.70, 0.85, 0.85, 0.60, 0.95],
        slot_ids=[0, 5, 4, 2, 1, 3],
    )
    # Top score = 0.9 among slots {5,4,2,1}; highest native = 0.85 among {4,2} -> slot 2 before slot 4;
    # then slot 5 (native 0.70), then slot 1 (native 0.60), then slot 0 (score 0.5), then slot 3 (score 0.1)
    _check(
        ranked_tie == (2, 4, 5, 1, 0, 3),
        f"Deterministic tie-break mismatch: got {ranked_tie}, expected (2, 4, 5, 1, 0, 3)",
    )

    return {
        "copy_swap_max_abs_diff": float(np.max(np.abs(ft_orig.X - ft_swap_all.X))),
        "tie_break_order": list(ranked_tie),
    }


# ---------------------------------------------------------------------------
# Test 7: Evaluator Exact [L, H] Bounds, Resolution m, Envelope, & G=0
# ---------------------------------------------------------------------------


def _brute_force_sign_flip(vals: Sequence[float]) -> Tuple[float, float]:
    """Direct 2^G brute-force reference oracle for small G <= 12."""
    arr = np.asarray(vals, dtype=np.float64)
    G = len(arr)
    t_obs = float(np.sum(arr))
    tol = max(1e-12, 1e-12 * max(1.0, float(np.sum(np.abs(arr)))))
    cnt_two = 0
    cnt_up = 0
    total = 1 << G
    for mask in range(total):
        s_val = 0.0
        for j in range(G):
            s_val += arr[j] if ((mask >> j) & 1) else -arr[j]
        if abs(s_val) >= abs(t_obs) - tol:
            cnt_two += 1
        if s_val >= t_obs - tol:
            cnt_up += 1
    return float(cnt_two) / float(total), float(cnt_up) / float(total)


def _mock_prediction(
    model_id: str,
    pool: BlindTargetPool,
    top1_slot: int,
) -> ModelPoolPrediction:
    ranked = (top1_slot,) + tuple(s for s in REQUIRED_SLOT_IDS if s != top1_slot)
    scores = tuple(1.0 if s == top1_slot else 0.0 for s in REQUIRED_SLOT_IDS)
    return ModelPoolPrediction(
        model_id=model_id,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        pool_manifest_sha256=pool.pool_manifest_sha256,
        slot_ids=REQUIRED_SLOT_IDS,
        scores=scores,
        ranked_slot_ids=ranked,
        top1_slot_id=top1_slot,
        prediction_sha256=sha256_hex_json({"m": model_id, "t": pool.target_id, "s": top1_slot}),
    )


def test_7_evaluator_bounds_resolution_and_g0() -> Dict[str, Any]:
    # A. Exact resolution gate: m=5 fails (p_min=0.0625), m=6 resolves at 0.05 (0.03125), m=7 resolves at 0.025 (0.015625)
    r_m5 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.0], alpha=0.05)
    _check(r_m5.G_planned == 6 and r_m5.m_nonzero_blocks == 5, "m=5 block count check")
    _check_close(r_m5.p_min_two_sided, 0.0625, 1e-15, "m=5 p_min == 0.0625")
    _check_close(float(r_m5.p_two_sided or 0.0), 0.0625, 1e-15, "m=5 exact p == 0.0625")
    _check(r_m5.resolution_pass is False and r_m5.status == "INSUFFICIENT_RESOLUTION", "m=5 must fail resolution")

    r_m6_005 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.12], alpha=0.05)
    _check(r_m6_005.m_nonzero_blocks == 6, "m=6 block count check")
    _check_close(r_m6_005.p_min_two_sided, 0.03125, 1e-15, "m=6 p_min == 0.03125")
    _check_close(float(r_m6_005.p_two_sided or 0.0), 0.03125, 1e-15, "m=6 exact p == 0.03125")
    _check(r_m6_005.resolution_pass is True and r_m6_005.status == "RESOLVED", "m=6 must resolve at alpha=0.05")

    r_m6_0025 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.12], alpha=0.025)
    _check(r_m6_0025.min_blocks_required == 7 and r_m6_0025.resolution_pass is False, "m=6 fails alpha=0.025")

    r_m7_0025 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.12, 0.08], alpha=0.025)
    _check_close(r_m7_0025.p_min_two_sided, 0.015625, 1e-15, "m=7 p_min == 0.015625")
    _check(r_m7_0025.resolution_pass is True and r_m7_0025.status == "RESOLVED", "m=7 resolves at alpha=0.025")

    # Cross-check meet-in-the-middle exact sign-flip against brute-force 2^G oracle
    for probe in (
        [0.2, -0.1, 0.3, 0.15, 0.0, 0.25, -0.05],
        [0.1, 0.1, 0.1, -0.1, -0.1, -0.1],
        [-0.3, -0.2, -0.1, -0.15, -0.25, -0.05],
    ):
        res_p = exact_sign_flip_test(probe, alpha=0.05)
        bf_two, bf_up = _brute_force_sign_flip(probe)
        _check_close(float(res_p.p_two_sided or 0.0), bf_two, 1e-15, f"Brute-force two-sided match on {probe}")
        _check_close(float(res_p.p_one_sided_upper or 0.0), bf_up, 1e-15, f"Brute-force upper match on {probe}")

    # B. G == 0 -> NO_ESTIMAND
    empty_sup = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=[]),
        expected_partition="TEST",
    )
    rep_g0 = evaluate_model_comparison([], [], empty_sup, timepoint=TIMEPOINT_RAW, alpha=0.05)
    _check(rep_g0.status == "NO_ESTIMAND", f"G=0 must return NO_ESTIMAND, got {rep_g0.status}")
    _check(rep_g0.G_planned_families == 0 and rep_g0.delta_utility_point is None, "G=0 fields")

    # C. Exact joint compatible [L, H] bounds, UNDELIVERED=0 vs UNKNOWN=?, & zero-valid-pair preservation
    pools_7, _ = _make_synthetic_dataset(
        partition="TEST", n_families=7, targets_per_family=[1] * 7, seed=701
    )
    # Construct 7 families with carefully controlled statuses:
    # Fam 0: cand picks slot 1 (DELIVERED 0.8), base picks slot 0 (UNDELIVERED 0.0) -> exact +0.8
    # Fam 1: cand picks slot 1 (DELIVERED 0.7), base picks slot 0 (DELIVERED 0.3) -> exact +0.4
    # Fam 2: cand picks slot 1 (DELIVERED 0.8), base picks slot 0 (UNKNOWN ?) -> exact [-0.2, +0.8]
    # Fam 3: BOTH pick slot 2 (UNKNOWN ?) -> joint compatible cancellation exact [0.0, 0.0]!!
    # Fam 4: cand picks slot 1 (DELIVERED 0.6), base picks slot 0 (DELIVERED 0.2) -> exact +0.4
    # Fam 5: cand picks slot 1 (DELIVERED 0.5), base picks slot 0 (DELIVERED 0.1) -> exact +0.4
    # Fam 6: ZERO valid pairs (all 10 slots tied at DELIVERED 0.5) -> exact [0.0, 0.0], PRESERVED in G=7!
    sup_entries = []
    cand_preds = []
    base_preds = []

    for idx, pool in enumerate(pools_7):
        if idx == 0:
            slots = [
                (STATUS_UNDELIVERED_PHYSICAL_FAILURE, 0.0, STATUS_UNDELIVERED_PHYSICAL_FAILURE, 0.0),
                (STATUS_DELIVERED, 0.8, STATUS_DELIVERED, 0.85),
            ] + [(STATUS_DELIVERED, 0.2, STATUS_DELIVERED, 0.25)] * 8
            c_s, b_s = 1, 0
        elif idx == 1:
            slots = [
                (STATUS_DELIVERED, 0.3, STATUS_DELIVERED, 0.35),
                (STATUS_DELIVERED, 0.7, STATUS_DELIVERED, 0.75),
            ] + [(STATUS_DELIVERED, 0.2, STATUS_DELIVERED, 0.25)] * 8
            c_s, b_s = 1, 0
        elif idx == 2:
            slots = [
                (STATUS_UNKNOWN_UNMEASURED, None, STATUS_UNKNOWN_UNMEASURED, None),
                (STATUS_DELIVERED, 0.8, STATUS_DELIVERED, 0.82),
            ] + [(STATUS_DELIVERED, 0.4, STATUS_DELIVERED, 0.42)] * 8
            c_s, b_s = 1, 0
        elif idx == 3:
            slots = [
                (STATUS_DELIVERED, 0.4, STATUS_DELIVERED, 0.42),
                (STATUS_DELIVERED, 0.6, STATUS_DELIVERED, 0.62),
                (STATUS_UNKNOWN_UNMEASURED, None, STATUS_UNKNOWN_UNMEASURED, None),
            ] + [(STATUS_DELIVERED, 0.3, STATUS_DELIVERED, 0.32)] * 7
            c_s, b_s = 2, 2  # Shared unknown slot!
        elif idx == 4:
            slots = [
                (STATUS_DELIVERED, 0.2, STATUS_DELIVERED, 0.22),
                (STATUS_DELIVERED, 0.6, STATUS_DELIVERED, 0.62),
            ] + [(STATUS_DELIVERED, 0.3, STATUS_DELIVERED, 0.32)] * 8
            c_s, b_s = 1, 0
        elif idx == 5:
            slots = [
                (STATUS_DELIVERED, 0.1, STATUS_DELIVERED, 0.12),
                (STATUS_DELIVERED, 0.5, STATUS_DELIVERED, 0.52),
            ] + [(STATUS_DELIVERED, 0.3, STATUS_DELIVERED, 0.32)] * 8
            c_s, b_s = 1, 0
        else:
            # Zero valid pairs (all slots tied at 0.5)
            slots = [(STATUS_DELIVERED, 0.5, STATUS_DELIVERED, 0.5)] * 10
            c_s, b_s = 1, 0
        sup_entries.append((pool, slots))
        cand_preds.append(_mock_prediction(PRIMARY_MODEL_ID, pool, c_s))
        base_preds.append(_mock_prediction("B0_native", pool, b_s))

    sup_7 = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=sup_entries),
        expected_partition="TEST",
    )
    rep_7 = evaluate_model_comparison(
        cand_preds, base_preds, sup_7, timepoint=TIMEPOINT_RAW, alpha=0.05
    )

    # Check exact denominator G=7 (zero-pair family 6 preserved!)
    _check(rep_7.G_planned_families == 7, f"Expected G=7, got {rep_7.G_planned_families}")
    _check(rep_7.n_zero_valid_pair_families_preserved == 1, "Zero-pair family must be preserved & counted")
    _check(rep_7.n_zero_valid_pair_targets_preserved == 1, "Zero-pair target must be preserved & counted")
    _check(rep_7.n_shared_unknown_slot_cancellations == 1, "Shared unknown slot cancellation must be counted")
    _check(rep_7.is_primary_comparison is True and rep_7.is_primary_timepoint is True, "Primary flags")

    # Exact joint bounds across G=7:
    # fam L = [0.8, 0.4, -0.2, 0.0, 0.4, 0.4, 0.0] -> mean = 1.8 / 7
    # fam H = [0.8, 0.4, +0.8, 0.0, 0.4, 0.4, 0.0] -> mean = 2.8 / 7
    _check(rep_7.delta_utility_point is None, "Must emit None point estimate when unknown diff exists")
    _check_close(float(rep_7.delta_utility_L or 0.0), 1.8 / 7.0, 1e-15, "Exact joint L == 1.8/7")
    _check_close(float(rep_7.delta_utility_H or 0.0), 2.8 / 7.0, 1e-15, "Exact joint H == 2.8/7")
    _check_close(float(rep_7.family_breakdown[3]["delta_L"]), 0.0, 1e-15, "Shared ? cancellation L==0")
    _check_close(float(rep_7.family_breakdown[3]["delta_H"]), 0.0, 1e-15, "Shared ? cancellation H==0")
    _check(rep_7.status_counts_baseline[STATUS_UNDELIVERED_PHYSICAL_FAILURE] == 1, "Undelivered=0 count")
    _check(rep_7.status_counts_baseline[STATUS_UNKNOWN_UNMEASURED] == 2, "Baseline unknown count")
    _check(rep_7.status_counts_candidate[STATUS_UNKNOWN_UNMEASURED] == 1, "Candidate unknown count")

    # Verify worst-case compatible completion p-value envelope against dense interior grid on fam 2 [-0.2, 0.8]
    env = rep_7.sign_flip_envelope
    fam_L = [0.8, 0.4, -0.2, 0.0, 0.4, 0.4, 0.0]
    fam_H = [0.8, 0.4, 0.8, 0.0, 0.4, 0.4, 0.0]
    max_grid_p_two = 0.0
    min_grid_p_two = 1.0
    for d2 in np.linspace(-0.2, 0.8, 21):
        vec = [0.8, 0.4, float(d2), 0.0, 0.4, 0.4, 0.0]
        p_t, _ = _brute_force_sign_flip(vec)
        if p_t > max_grid_p_two:
            max_grid_p_two = p_t
        if p_t < min_grid_p_two:
            min_grid_p_two = p_t
    _check_close(float(env.p_two_sided_worst or 0.0), max_grid_p_two, 1e-15, "Worst-case envelope == grid max")
    _check_close(float(env.p_two_sided_best or 0.0), min_grid_p_two, 1e-15, "Best-case envelope == grid min")
    # Worst-case non-zero block count is 4 (fam 0,1,4,5 strictly >0; fam 2 can be 0; fam 3,6 are 0)
    _check(env.m_guaranteed_nonzero == 4 and env.resolution_pass_worst_case is False, "Worst-case m == 4")

    # Secondary LocalRel v3 decomposition MUST be flagged is_primary_timepoint == False
    suite_7 = evaluate_full_trackb1_suite(
        {PRIMARY_MODEL_ID: cand_preds, "B0_native": base_preds},
        sup_7,
        alpha=0.05,
        include_localrel_secondary=True,
    )
    loc_rep = suite_7["secondary_localrel_v3_decomposition"]
    _check(loc_rep is not None, "LocalRel secondary decomposition should be present")
    _check(
        loc_rep.timepoint == TIMEPOINT_LOCALREL_V3
        and loc_rep.is_primary_timepoint is False
        and loc_rep.is_primary_comparison is False,
        "LocalRel decomposition must be strictly secondary",
    )

    return {
        "m5_p_min": r_m5.p_min_two_sided,
        "m6_p_min": r_m6_005.p_min_two_sided,
        "m7_p_min": r_m7_0025.p_min_two_sided,
        "g0_status": rep_g0.status,
        "joint_bounds_7": [round(float(rep_7.delta_utility_L or 0.0), 9), round(float(rep_7.delta_utility_H or 0.0), 9)],
        "envelope_p_two_range": [env.p_two_sided_best, env.p_two_sided_worst],
    }


# ---------------------------------------------------------------------------
# Test 8: AST Audit (0 `ast.Assert` & Zero Legacy/Network/GPU Imports)
# ---------------------------------------------------------------------------


def test_8_ast_zero_assert_and_clean_imports() -> Dict[str, Any]:
    production_files = [
        "trackb1_contract_v1.py",
        "trackb1_adapter_v1.py",
        "trackb1_features_v1.py",
        "trackb1_reranker_v1.py",
        "trackb1_eval_v1.py",
    ]
    all_py_files = production_files + ["test_trackb1_stage0_gate0_v1.py"]

    forbidden_imports = {
        "contracts",
        "io_adapters",
        "cli",
        "models",
        "rfm_v3_provider",
        "torch",
        "cuda",
        "cupy",
        "urllib",
        "requests",
        "http",
        "socket",
        "aiohttp",
        "httpx",
    }

    assert_counts: Dict[str, int] = {}
    for fname in all_py_files:
        fpath = THIS_DIR / fname
        _check(fpath.is_file(), f"Missing expected Track B1 file: {fpath}")
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        n_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        assert_counts[fname] = n_asserts
        _check(n_asserts == 0, f"Found {n_asserts} ast.Assert nodes in {fname} (must be 0)")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    _check(
                        root not in forbidden_imports,
                        f"Forbidden import `{alias.name}` in {fname}",
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    _check(
                        root not in forbidden_imports,
                        f"Forbidden from-import `{node.module}` in {fname}",
                    )

    # Also verify exact 45 features with zero rfm2d features
    _check(len(FEATURE_NAMES_45) == 45, f"Expected 45 features, got {len(FEATURE_NAMES_45)}")
    _check(
        all(not n.startswith("rfm2d_") for n in FEATURE_NAMES_45),
        "RFM2D features must be strictly excluded from FEATURE_NAMES_45",
    )

    return {
        "files_scanned": all_py_files,
        "assert_counts": assert_counts,
        "total_ast_asserts": sum(assert_counts.values()),
    }


# ---------------------------------------------------------------------------
# End-to-End Deterministic Payload Runner & Test 9 (2x Cold-Start Bit-Exact)
# ---------------------------------------------------------------------------


def run_deterministic_gate0_payload() -> Dict[str, Any]:
    """Execute Tests 1..8 plus an end-to-end synthetic DEV->TEST pipeline and return deterministic payload."""
    t1 = test_1_exact_hierarchical_weighting()
    t2 = test_2_blind_label_swap_and_firewall()
    t3 = test_3_oof_mutation_invariance()
    t4 = test_4_prefix_recompute_and_s1_separation()
    t5 = test_5_fail_closed_contract_violations()
    t6 = test_6_copy_permutation_invariance_and_tiebreak()
    t7 = test_7_evaluator_bounds_resolution_and_g0()
    t8 = test_8_ast_zero_assert_and_clean_imports()

    # End-to-end anonymous synthetic DEV (6 families) -> TEST (6 families) full pipeline check
    dev_pools, dev_sup = _make_synthetic_dataset(
        partition="DEV", n_families=6, targets_per_family=[2, 1, 2, 1, 2, 1], seed=901
    )
    test_pools, test_sup = _make_synthetic_dataset(
        partition="TEST", n_families=6, targets_per_family=[1, 2, 1, 2, 1, 1], seed=902
    )
    bound_dev = bind_pools_and_supervision_strict(dev_pools, dev_sup)
    dev_fts = [extract_features_for_pool(p) for p, _ in bound_dev]
    dev_sups = [s for _, s in bound_dev]

    cv_dev = run_outer_family_cv_dev(
        dev_fts, dev_sups, n_outer_folds=3, inner_n_folds=3, outer_seed=910, inner_seed=911
    )
    dev_eval = evaluate_full_trackb1_suite(cv_dev.oof_predictions_by_model, dev_sup, alpha=0.05)

    # Fit final locked models on full DEV and score blind TEST
    fitted_full = {
        mid: fit_linear_bt_with_inner_cv(
            dev_fts, dev_sups, model_id=mid, inner_n_folds=3, inner_seed=920
        )
        for mid in ("B1_19", "B1_33", "B1_45")
    }
    test_fts = [extract_features_for_pool(p) for p in test_pools]
    test_preds: Dict[str, List[ModelPoolPrediction]] = {
        "B0_native": [score_feature_table_blind(ft, model_id="B0_native") for ft in test_fts],
        "B0_phys": [score_feature_table_blind(ft, model_id="B0_phys") for ft in test_fts],
    }
    for mid in ("B1_19", "B1_33", "B1_45"):
        test_preds[mid] = [
            score_feature_table_blind(ft, model_id=mid, fitted_model=fitted_full[mid])
            for ft in test_fts
        ]

    test_eval = evaluate_full_trackb1_suite(test_preds, test_sup, alpha=0.05)
    prim_test = test_eval["primary_endpoint"]
    _check(prim_test.is_primary_comparison is True, "TEST primary comparison flag")
    _check(prim_test.G_planned_families == 6, "TEST G == 6")
    _check(
        prim_test.delta_utility_point is not None and prim_test.delta_utility_point > 0.0,
        f"Expected positive synthetic gain on TEST, got {prim_test.delta_utility_point}",
    )

    deterministic_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
        "primary_model_id": PRIMARY_MODEL_ID,
        "n_features_45": len(FEATURE_NAMES_45),
        "l2_grid": list(L2_REG_GRID),
        "tests": {
            "test_1_weighting": t1,
            "test_2_blind_firewall": t2,
            "test_3_oof_mutation": t3,
            "test_4_prefix_and_s1": t4,
            "test_5_contract_violations": t5,
            "test_6_copy_invariance_tiebreak": t6,
            "test_7_evaluator_bounds_resolution": t7,
            "test_8_ast_audit": t8,
        },
        "e2e_synthetic": {
            "dev_cv_sha256": cv_dev.cv_result_sha256,
            "dev_primary_report_sha256": dev_eval["primary_endpoint"].report_sha256,
            "dev_primary_delta": dev_eval["primary_endpoint"].delta_utility_point,
            "final_b1_45_model_sha256": fitted_full["B1_45"].model_sha256,
            "test_primary_report_sha256": prim_test.report_sha256,
            "test_primary_delta": prim_test.delta_utility_point,
            "test_primary_p_two_sided": prim_test.sign_flip_envelope.p_two_sided_worst,
            "test_localrel_report_sha256": test_eval["secondary_localrel_v3_decomposition"].report_sha256,
        },
    }
    return deterministic_payload


def test_9_cold_start_2x_bit_exact() -> Dict[str, Any]:
    """Run full Gate 0 payload twice in fresh cold-start subprocesses with distinct PYTHONHASHSEED."""
    script_path = str(Path(__file__).resolve())
    runs: List[Dict[str, Any]] = []
    for run_idx, hash_seed in enumerate(("11", "73"), start=1):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        proc = subprocess.run(
            [sys.executable, script_path, "--worker-dump-json"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise Gate0Failure(
                f"Cold-start worker run {run_idx} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        parsed = json.loads(proc.stdout)
        runs.append(parsed)

    sha_1 = runs[0]["deterministic_payload_sha256"]
    sha_2 = runs[1]["deterministic_payload_sha256"]
    _check(
        sha_1 == sha_2,
        f"2x Cold-start SHA-256 mismatch: run1={sha_1} != run2={sha_2}",
    )
    _check(
        runs[0]["deterministic_payload"] == runs[1]["deterministic_payload"],
        "2x Cold-start deterministic_payload dicts are not bit-exact identical",
    )
    _check(
        runs[0]["operational_metadata"]["pid"] != runs[1]["operational_metadata"]["pid"],
        "Cold-start runs must be distinct OS processes",
    )

    return {
        "cold_start_runs": 2,
        "hash_seeds_tested": ["11", "73"],
        "run1_pid": runs[0]["operational_metadata"]["pid"],
        "run2_pid": runs[1]["operational_metadata"]["pid"],
        "run1_elapsed_sec": runs[0]["operational_metadata"]["elapsed_sec"],
        "run2_elapsed_sec": runs[1]["operational_metadata"]["elapsed_sec"],
        "deterministic_payload_sha256": sha_1,
        "bit_exact_match": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    if "--worker-dump-json" in sys.argv:
        payload = run_deterministic_gate0_payload()
        payload_sha = sha256_hex_json(payload)
        elapsed = round(time.perf_counter() - t0, 6)
        envelope = {
            "deterministic_payload": payload,
            "deterministic_payload_sha256": payload_sha,
            "operational_metadata": {
                "pid": os.getpid(),
                "elapsed_sec": elapsed,
                "utc_timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "python_hash_seed": os.environ.get("PYTHONHASHSEED", "unset"),
            },
        }
        print(json.dumps(envelope, sort_keys=True))
        return 0

    # Full Gate 0 suite (Tests 1..8 in-process + Test 9 2x cold-start subprocess verification)
    inproc_payload = run_deterministic_gate0_payload()
    inproc_sha = sha256_hex_json(inproc_payload)
    t9 = test_9_cold_start_2x_bit_exact()
    _check(
        inproc_sha == t9["deterministic_payload_sha256"],
        f"In-process SHA {inproc_sha} != cold-start SHA {t9['deterministic_payload_sha256']}",
    )

    summary = {
        "gate0_status": "PASS",
        "tests_passed": 9,
        "tests_total": 9,
        "deterministic_payload_sha256": inproc_sha,
        "cold_start_verification": t9,
        "ast_audit": inproc_payload["tests"]["test_8_ast_audit"],
        "e2e_synthetic": inproc_payload["e2e_synthetic"],
        "operational_metadata": {
            "pid": os.getpid(),
            "total_elapsed_sec": round(time.perf_counter() - t0, 6),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
