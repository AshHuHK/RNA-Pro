"""Phase 7 Track B1 V3 Offline Stage-0 Gate 0 Exhaustive Anonymous Synthetic Test Suite.

Verifies EVERY Codex #1 §451.5/§453.4/§455.1/§455.3/§455.4/§455.5/§457.1/§457.3 #2/§457.4
and Codex #2 §279/§281/§283/§285 (#2 & #4)/§287 (#1, #2 & #4) invariant purely on anonymous
synthetic data (strictly pure-CPU, zero network, zero GPU, zero real PDB/mmCIF coordinates,
zero sealed benchmark access, zero `ast.Assert`):
  - Test 1: Exact §453.4 / B163 Hierarchical Weighting + B1.V3-2 `3 -> 2 -> 1` Nested-CV Every-Fit Feasibility Stops
  - Test 2: Blind Label-Swap Invariance, Firewall, & B1.V3-4 Real Unprivileged `nobody (65534:65534)` Kernel `EACCES` Isolation Proof
  - Test 3: Label-Blind Frozen Outer-Fold Assignment & Out-of-Fold Mutation Invariance (Including All-Tied Held-Out Collapse)
  - Test 4: Same-S=10 Prefix Recompute, Consensus Dependence, S1 Separation, `run_adapter_precheck`, & B1.V3-3 `AttestedFailureRecord`
  - Test 5: Fail-Closed Contract Violations + B1.1 Hardened Training-Entrypoint Negative Regressions
  - Test 6: Equivalent-Copy Permutation Invariance & Deterministic Tie-Breaking
  - Test 7: B1.3 Exact Fixed-Point `Bvec.py` Envelope (`m_endpoint_actual`), B1.2 All 8 `Baudit.py` Bypasses, B1.V3-1 Complete `Bcheck.py` 6-Precondition Regressions, & Shared-`?` Provenance
  - Test 8: Static AST Audit (`0 ast.Assert`, `0` Banned Imports, `THIS_DIR` in ALL 6 V3 `.py` Files) & V3 Markdown Table Audit (`0` Mismatches)
  - Test 9: Strict `-I -B` (+ `-O` when optimized) Cold-Start Bit-Exact Verification (Non-`-I` `PYTHONHASHSEED` cleanly gated behind `--include-non-isolated-hashseed`)
"""
from __future__ import annotations

import ast
import copy
import datetime as _dt
import errno
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from trackb1_adapter_v3 import (  # noqa: E402
    S1DiagnosticView,
    bind_pools_and_supervision_strict,
    extract_s1_diagnostic_view,
    load_attested_failure_record_strict,
    load_blind_pool_collection_strict,
    load_blind_pool_collection_with_attested_failures_strict,
    load_blind_pools_json,
    load_blind_target_pool_strict,
    load_supervision_table_strict,
    run_adapter_precheck,
    write_blind_pools_json,
)
from trackb1_contract_v3 import (  # noqa: E402
    BASE_CHECKPOINT_SHA256,
    DEFAULT_REGISTRY_ID,
    EVAL_MODE_DEV,
    EVAL_MODE_TEST,
    FAILURE_CLASS_INFRA_UNKNOWN,
    FAILURE_CLASS_POOL_GEN,
    FAILURE_CLASS_UNDELIVERED,
    FIXED_POINT_SCALE,
    L2_REG_GRID,
    LOW_POWER_DECISION_DOWNGRADE,
    LOW_POWER_DECISION_PROCEED,
    MAX_EXACT_SIGNFLIP_M,
    PRECHECK_STATUS_PASS,
    PRECHECK_STATUS_STOP,
    PRIMARY_MODEL_ID,
    REQUIRED_SAMPLING_SPEC,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STATUS_DELIVERED,
    STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
    STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND,
    STATUS_NO_ESTIMAND,
    STATUS_READY_FOR_LOCKED_EVAL,
    STATUS_RESOLVED,
    STATUS_STOP_AT_ADAPTER,
    STATUS_UNDELIVERED_PHYSICAL_FAILURE,
    STATUS_UNKNOWN_UNMEASURED,
    STOP_REASON_INFEASIBLE_NESTED_CV,
    TIMEPOINT_LOCALREL_V3,
    TIMEPOINT_RAW,
    AttestedFailureRecord,
    BlindCandidateRecord,
    BlindTargetPool,
    BlindTopology,
    EnrolledRoster,
    SlotSupervisionRecord,
    SupervisionTable,
    TargetSupervisionRecord,
    TrackB1ContractError,
    TrackB1InfeasibleTrainingError,
    TrackB1IntegrityError,
    TrackB1LeakageError,
    build_attested_failure_record,
    build_enrolled_roster,
    build_exchangeability_attestation,
    build_exposure_receipt,
    build_low_power_review_receipt,
    compute_pool_manifest_sha256,
    compute_supervision_table_sha256,
    compute_target_supervision_sha256,
    compute_topology_sha256,
    default_raw_delivery_event_id,
    freeze_outer_fold_assignment,
    sha256_hex_array,
    sha256_hex_bytes,
    sha256_hex_json,
    to_exact_fixed_point,
)
from trackb1_eval_v3 import (  # noqa: E402
    ENVELOPE_BOUND_SEMANTICS,
    evaluate_compatible_sign_flip_envelope,
    evaluate_full_trackb1_suite,
    evaluate_model_comparison,
    exact_sign_flip_test,
)
from trackb1_features_v3 import (  # noqa: E402
    FEATURE_NAMES_45,
    TargetFeatureTable,
    canonicalize_equivalent_copies,
    extract_features_for_pool,
    rank_candidates_deterministic,
)
from trackb1_reranker_v3 import (  # noqa: E402
    FittedLinearBTModel,
    ModelPoolPrediction,
    ModelPredictionBundle,
    build_baseline_arm_provenance,
    build_hierarchical_pairwise_dataset,
    build_learned_arm_provenance,
    build_prediction_bundle,
    compute_prediction_sha256,
    fit_final_locked_b1_45,
    fit_fold_standardizer,
    fit_linear_bt_with_inner_cv,
    load_fitted_model_json,
    run_outer_nested_cv,
    score_feature_table_blind,
    write_fitted_model_json,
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
    exc_types: Any,
    fn: Callable[[], Any],
    msg: str,
) -> None:
    try:
        fn()
    except exc_types:
        return
    except Exception as other:
        raise Gate0Failure(
            f"Gate 0 expected {exc_types!r} ({msg}), but got {type(other).__name__}: {other}"
        ) from other
    raise Gate0Failure(f"Gate 0 expected {exc_types!r} ({msg}), but call succeeded")


def _sys_flags_dict() -> Dict[str, Any]:
    return {
        "isolated": int(sys.flags.isolated),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
        "optimize": int(sys.flags.optimize),
        "ignore_environment": int(sys.flags.ignore_environment),
        "hash_randomization": int(sys.flags.hash_randomization),
        "safe_path": bool(getattr(sys.flags, "safe_path", False)),
    }


# ---------------------------------------------------------------------------
# Anonymous Synthetic RNP Topology, Blind Pool, Supervision, & Roster Builders
# ---------------------------------------------------------------------------


def _build_synthetic_rnp_topology(
    *,
    n_rna_copies: int = 1,
    rna_len: int = 5,
    n_prot_copies: int = 1,
    prot_len: int = 4,
    include_o3p: bool = True,
) -> BlindTopology:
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
    coords = np.zeros((topo.n_atoms, 3), dtype=np.float64)
    for a in range(topo.n_atoms):
        t = int(topo.atom_to_token[a])
        asym = int(topo.token_asym_id[t])
        res = int(topo.token_entity_res_idx[t])
        role = int(topo.atom_role_in_token[a])
        is_rna = bool(topo.token_is_rna[t])

        if is_rna:
            base_x = res * 5.0
            base_y = asym * 11.0 + math.sin(res * 0.4) * 1.5
            base_z = asym * 3.5
            if role == 0:
                pos = np.array([base_x, base_y, base_z], dtype=np.float64)
            elif role == 1:
                pos = np.array([base_x + 1.7, base_y + 2.4, base_z + 0.8], dtype=np.float64)
            else:
                next_y = asym * 11.0 + math.sin((res + 1) * 0.4) * 1.5
                pos = np.array([base_x + 3.393, next_y, base_z], dtype=np.float64)
        else:
            base_x = res * 4.2 + 1.0
            base_y = 6.5 + (asym - 1) * 10.5
            base_z = 5.5 + (asym - 1) * 2.5
            if role == 0:
                pos = np.array([base_x, base_y, base_z], dtype=np.float64)
            else:
                pos = np.array([base_x + 1.45, base_y + 1.2, base_z + 0.9], dtype=np.float64)
        coords[a] = pos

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
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> Dict[str, Any]:
    topo_sha = compute_topology_sha256(topo)
    prov_obj = {
        "target_id": target_id,
        "family_id": family_id,
        "registry_id": registry_id,
        "synthetic_stage0_v3": True,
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
    target_entries: Sequence[
        Tuple[
            BlindTargetPool,
            Sequence[Tuple[str, Optional[float], Optional[str], Optional[float]]],
        ]
    ],
    attested_failures: Sequence[AttestedFailureRecord] = (),
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> Dict[str, Any]:
    raw_targets: List[Dict[str, Any]] = []
    parsed_for_sha: Dict[str, TargetSupervisionRecord] = {}
    for pool, slot_specs in target_entries:
        slot_recs: List[SlotSupervisionRecord] = []
        slot_dicts: List[Dict[str, Any]] = []
        for s in REQUIRED_SLOT_IDS:
            r_st, r_val, l_st, l_val = slot_specs[s]
            csha = pool.candidates[s].coords_sha256
            r_ev = default_raw_delivery_event_id(pool.pool_manifest_sha256, s)
            l_ev = (
                f"LOCALREL_V3:shared:{pool.pool_manifest_sha256}:slot{s}"
                if l_st is not None
                else None
            )
            slot_recs.append(
                SlotSupervisionRecord(
                    target_id=pool.target_id,
                    slot_id=s,
                    coords_sha256=csha,
                    raw_status=r_st,
                    raw_pr_dockq=r_val,
                    raw_delivery_event_id=r_ev,
                    localrel_status=l_st,
                    localrel_pr_dockq=l_val,
                    localrel_delivery_event_id=l_ev,
                )
            )
            slot_dicts.append(
                {
                    "slot_id": s,
                    "coords_sha256": csha,
                    "raw_status": r_st,
                    "raw_pr_dockq": r_val,
                    "raw_delivery_event_id": r_ev,
                    "localrel_status": l_st,
                    "localrel_pr_dockq": l_val,
                    "localrel_delivery_event_id": l_ev,
                }
            )
        sup_sha = compute_target_supervision_sha256(
            target_id=pool.target_id,
            family_id=pool.family_id,
            partition=partition,
            release_date=pool.release_date,
            pool_manifest_sha256=pool.pool_manifest_sha256,
            slots=slot_recs,
        )
        parsed_for_sha[pool.target_id] = TargetSupervisionRecord(
            target_id=pool.target_id,
            family_id=pool.family_id,
            partition=partition,
            release_date=pool.release_date,
            pool_manifest_sha256=pool.pool_manifest_sha256,
            slots=tuple(slot_recs),
            supervision_sha256=sup_sha,
        )
        raw_targets.append(
            {
                "target_id": pool.target_id,
                "family_id": pool.family_id,
                "partition": partition,
                "release_date": pool.release_date,
                "pool_manifest_sha256": pool.pool_manifest_sha256,
                "slots": slot_dicts,
                "supervision_sha256": sup_sha,
            }
        )

    af_map = {r.target_id: r for r in attested_failures}
    tbl_sha = compute_supervision_table_sha256(
        schema_version=SCHEMA_VERSION,
        partition=partition,
        registry_id=registry_id,
        targets=parsed_for_sha,
        attested_failures=af_map,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "partition": partition,
        "registry_id": registry_id,
        "targets": raw_targets,
        "attested_failures": list(attested_failures),
        "table_sha256": tbl_sha,
    }


def _make_synthetic_dataset(
    *,
    partition: str,
    n_families: int,
    targets_per_family: Sequence[int],
    seed: int,
    include_localrel: bool = True,
    roster_id: Optional[str] = None,
    alpha: float = 0.05,
    min_m: Optional[int] = None,
    attested_failures: Sequence[AttestedFailureRecord] = (),
) -> Tuple[Tuple[BlindTargetPool, ...], SupervisionTable, EnrolledRoster]:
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
    raw_sup = _assemble_raw_supervision_table(
        partition=partition,
        target_entries=sup_inputs,
        attested_failures=attested_failures,
    )
    sup_table = load_supervision_table_strict(raw_sup, expected_partition=partition)
    eval_mode = EVAL_MODE_DEV if partition == "DEV" else EVAL_MODE_TEST
    roster = build_enrolled_roster(
        roster_id=roster_id or f"syn_{partition.lower()}_roster_{seed}",
        eval_mode=eval_mode,
        pools=pools,
        attested_failures=attested_failures,
        expected_supervision_table_sha256=sup_table.table_sha256,
        alpha=alpha,
        min_m=min_m,
    )
    return pools, sup_table, roster


def _make_unlinked_synthetic_prediction_for_slot(
    model_id: str,
    pool: BlindTargetPool,
    top1_slot: int,
    *,
    scoring_timepoint: str = TIMEPOINT_RAW,
    slot_delivery_event_ids: Optional[Sequence[str]] = None,
    arm_slot_status_overrides: Optional[Sequence[Optional[str]]] = None,
    source_model_sha256: Optional[str] = None,
) -> ModelPoolPrediction:
    """Build an unlinked synthetic ModelPoolPrediction (for negative/diagnostic tests ONLY)."""
    nat_scores = tuple(float(pool.candidates[s].native_scores["ranking_score"] or 0.0) for s in REQUIRED_SLOT_IDS)
    scores = tuple(2.0 if s == top1_slot else (1.0 - 0.01 * s) for s in REQUIRED_SLOT_IDS)
    ranked = rank_candidates_deterministic(scores, nat_scores, REQUIRED_SLOT_IDS)
    c_shas = tuple(c.coords_sha256 for c in pool.candidates)
    if slot_delivery_event_ids is None:
        if scoring_timepoint == TIMEPOINT_RAW:
            ev_ids = tuple(default_raw_delivery_event_id(pool.pool_manifest_sha256, s) for s in REQUIRED_SLOT_IDS)
        else:
            ev_ids = tuple(f"{scoring_timepoint}:{model_id}:{pool.pool_manifest_sha256}:slot{s}" for s in REQUIRED_SLOT_IDS)
    else:
        ev_ids = tuple(slot_delivery_event_ids)
    ov_tuple = None if arm_slot_status_overrides is None else tuple(arm_slot_status_overrides)
    psha = compute_prediction_sha256(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        pool_manifest_sha256=pool.pool_manifest_sha256,
        slot_ids=REQUIRED_SLOT_IDS,
        slot_coords_sha256=c_shas,
        native_ranking_scores=nat_scores,
        scores=scores,
        ranked_slot_ids=ranked,
        top1_slot_id=int(ranked[0]),
        scoring_timepoint=scoring_timepoint,
        slot_delivery_event_ids=ev_ids,
        arm_slot_status_overrides=ov_tuple,
        source_model_sha256=source_model_sha256,
    )
    return ModelPoolPrediction(
        schema_version=SCHEMA_VERSION,
        model_id=model_id,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        pool_manifest_sha256=pool.pool_manifest_sha256,
        slot_ids=REQUIRED_SLOT_IDS,
        slot_coords_sha256=c_shas,
        native_ranking_scores=nat_scores,
        scores=scores,
        ranked_slot_ids=ranked,
        top1_slot_id=int(ranked[0]),
        scoring_timepoint=scoring_timepoint,
        slot_delivery_event_ids=ev_ids,
        arm_slot_status_overrides=ov_tuple,
        source_model_sha256=source_model_sha256,
        prediction_sha256=psha,
    )


def _build_complete_confirmatory_receipts(
    *,
    dev_roster: EnrolledRoster,
    dev_sup: SupervisionTable,
    fitted_b1_45: FittedLinearBTModel,
    test_pools: Sequence[BlindTargetPool],
    test_sup: SupervisionTable,
    test_roster: EnrolledRoster,
    n_outer_folds: int = 3,
    inner_n_folds: int = 3,
    outer_seed: int = 700,
    inner_seed: int = 701,
    low_power_decision: Optional[str] = LOW_POWER_DECISION_PROCEED,
    ledger_entry_id: str = "syn_ledger_entry_001",
    extra_bundles: Sequence[ModelPredictionBundle] = (),
) -> Dict[str, Any]:
    """Build a complete, cryptographically verified 6-precondition confirmatory packet."""
    _check(fitted_b1_45.dev_refit_receipt is not None, "fitted_b1_45 must carry DevRefitReceipt")
    dev_refit = fitted_b1_45.dev_refit_receipt

    precheck = run_adapter_precheck(
        test_roster=test_roster,
        test_pools=test_pools,
        dev_roster=dev_roster,
        dev_supervision_table=dev_sup,
        n_outer_folds=n_outer_folds,
        inner_n_folds=inner_n_folds,
        outer_seed=outer_seed,
        inner_seed=inner_seed,
    )
    b1_bundle, b1_prov = build_learned_arm_provenance(
        fitted_model=fitted_b1_45,
        dev_refit_receipt=dev_refit,
        blind_pools=test_pools,
        enrolled_roster=test_roster,
        scoring_timepoint=TIMEPOINT_RAW,
    )
    b0_bundle, b0_prov = build_baseline_arm_provenance(
        model_id="B0_native",
        blind_pools=test_pools,
        enrolled_roster=test_roster,
        scoring_timepoint=TIMEPOINT_RAW,
    )
    arm_shas: Dict[str, str] = {
        f"{TIMEPOINT_RAW}:{PRIMARY_MODEL_ID}": b1_bundle.predictions_sha256,
        f"{TIMEPOINT_RAW}:B0_native": b0_bundle.predictions_sha256,
    }
    for eb in extra_bundles:
        arm_shas[f"{eb.scoring_timepoint}:{eb.model_id}"] = eb.predictions_sha256

    exposure = build_exposure_receipt(
        enrolled_roster=test_roster,
        supervision_table_sha256=test_sup.table_sha256,
        frozen_arm_predictions_sha256=arm_shas,
        exposure_count=1,
        ledger_entry_id=ledger_entry_id,
    )
    exch = build_exchangeability_attestation(
        enrolled_roster=test_roster,
        valid=True,
        registry_disjointness_verified=True,
        composite_nonpositive_null_justified=True,
        model_premise="SYMMETRIC_INDEPENDENT_FAMILY_BLOCKS_COMPOSITE_NONPOSITIVE_NULL_H0_LE_0",
        attestor_id="stage0_synthetic_audit_v3",
    )
    lp_receipt = (
        build_low_power_review_receipt(
            enrolled_roster=test_roster,
            decision=low_power_decision,
            rationale="Pre-unblinding synthetic Stage-0 low-power review record.",
            recorded_pre_unblinding=True,
        )
        if low_power_decision is not None
        else None
    )
    return {
        "precheck": precheck,
        "exposure": exposure,
        "exchangeability": exch,
        "low_power": lp_receipt,
        "dev_refit": dev_refit,
        "b1_bundle": b1_bundle,
        "b1_prov": b1_prov,
        "b0_bundle": b0_bundle,
        "b0_prov": b0_prov,
    }


# ---------------------------------------------------------------------------
# Test 1: Exact §453.4 / B163 Weighting & B1.V3-2 `3 -> 2 -> 1` Nested-CV Feasibility
# ---------------------------------------------------------------------------


def test_1_exact_weighting_and_b1_v3_2_nested_cv_feasibility() -> Dict[str, Any]:
    pools, _, _ = _make_synthetic_dataset(
        partition="DEV",
        n_families=4,
        targets_per_family=[2, 1, 1, 1],
        seed=101,
        include_localrel=False,
    )
    fts = [extract_features_for_pool(p) for p in pools]
    by_tid = {p.target_id: p for p in pools}
    t_f0_0 = by_tid["syn_dev_fam_00_tgt_00"]
    t_f0_1 = by_tid["syn_dev_fam_00_tgt_01"]
    t_f1_0 = by_tid["syn_dev_fam_01_tgt_00"]
    t_f2_0 = by_tid["syn_dev_fam_02_tgt_00"]
    t_f3_0 = by_tid["syn_dev_fam_03_tgt_00"]

    spec_f0_0 = [
        (STATUS_DELIVERED, 0.9, None, None),
        (STATUS_DELIVERED, 0.2, None, None),
    ] + [(STATUS_UNKNOWN_UNMEASURED, None, None, None)] * 8
    spec_f0_1 = [
        (STATUS_DELIVERED, 0.9, None, None),
        (STATUS_DELIVERED, 0.5, None, None),
        (STATUS_DELIVERED, 0.1, None, None),
    ] + [(STATUS_UNKNOWN_UNMEASURED, None, None, None)] * 7
    spec_f1_0 = [(STATUS_DELIVERED, 0.05 + 0.09 * s, None, None) for s in range(10)]
    spec_f2_0_act = [(STATUS_DELIVERED, 0.10 + 0.08 * s, None, None) for s in range(10)]
    spec_zero_tied = [(STATUS_DELIVERED, 0.5, None, None) for _ in range(10)]

    # Part A: Exact B163 2-family hierarchical weighting proof
    pools_2 = [t_f0_0, t_f0_1, t_f1_0]
    sup_2fam = load_supervision_table_strict(
        _assemble_raw_supervision_table(
            partition="DEV",
            target_entries=[(t_f0_0, spec_f0_0), (t_f0_1, spec_f0_1), (t_f1_0, spec_f1_0)],
        ),
        expected_partition="DEV",
    )
    roster_2fam = build_enrolled_roster(
        roster_id="b163_2fam_dev",
        eval_mode=EVAL_MODE_DEV,
        pools=pools_2,
        expected_supervision_table_sha256=sup_2fam.table_sha256,
    )
    fts_2 = [ft for ft in fts if ft.target_id in sup_2fam.targets]
    sups_2 = [sup_2fam.targets[ft.target_id] for ft in fts_2]
    std_2 = fit_fold_standardizer(fts_2, feature_indices=range(45), enrolled_roster=roster_2fam)
    D2, y2, w2, audit2 = build_hierarchical_pairwise_dataset(
        fts_2, sups_2, std_2, enrolled_roster=roster_2fam, blind_pools=pools_2, supervision_table=sup_2fam
    )

    _check(audit2.target_valid_pair_counts[t_f0_0.target_id] == 1, "t_f0_0 must have 1 valid pair")
    _check(audit2.target_valid_pair_counts[t_f0_1.target_id] == 3, "t_f0_1 must have 3 valid pairs")
    _check(audit2.target_valid_pair_counts[t_f1_0.target_id] == 45, "t_f1_0 must have 45 valid pairs")
    _check(D2.shape == (2 * (1 + 3 + 45), 45), f"Unexpected D2 shape {D2.shape}")
    _check_close(audit2.family_weights["syn_dev_fam_00"], 0.5, 1e-15, "Family 1 weight == 0.5")
    _check_close(audit2.family_weights["syn_dev_fam_01"], 0.5, 1e-15, "Family 2 weight == 0.5")
    _check_close(audit2.target_weights[t_f0_0.target_id], 0.25, 1e-15, "Fam1 tgt0 weight == 0.25")
    _check_close(audit2.target_weights[t_f0_1.target_id], 0.25, 1e-15, "Fam1 tgt1 weight == 0.25")
    _check_close(audit2.target_weights[t_f1_0.target_id], 0.5, 1e-15, "Fam2 sole tgt weight == 0.5")
    _check_close(audit2.total_pos_weight, 0.5, 1e-15, "Global pos half-mass == 0.5")
    _check_close(audit2.total_neg_weight, 0.5, 1e-15, "Global neg half-mass == 0.5")
    _check_close(audit2.total_weight, 1.0, 1e-15, "Global total weight == 1.0")
    for fid in ("syn_dev_fam_00", "syn_dev_fam_01"):
        _check_close(audit2.family_pos_weights[fid], audit2.family_neg_weights[fid], 1e-15, f"{fid} half-mass")
    for tid in (t_f0_0.target_id, t_f0_1.target_id, t_f1_0.target_id):
        _check_close(audit2.target_pos_weights[tid], audit2.target_neg_weights[tid], 1e-15, f"{tid} half-mass")
    _check_close(float(np.sum(w2[y2 > 0.5])), 0.5, 1e-15, "Sample array pos sum == 0.5")
    _check_close(float(np.sum(w2[y2 < 0.5])), 0.5, 1e-15, "Sample array neg sum == 0.5")

    # Part B: 3 active families + 1 zero-valid-pair family with inner_n_folds=4:
    #   - Every inner training fold has 2 or 3 (>= 2) active families -> FEASIBLE!
    #   - The 4th inner validation fold has ONLY the zero-pair family -> uncomputable val loss logged!
    sup_4fam = load_supervision_table_strict(
        _assemble_raw_supervision_table(
            partition="DEV",
            target_entries=[
                (t_f0_0, spec_f0_0),
                (t_f0_1, spec_f0_1),
                (t_f1_0, spec_f1_0),
                (t_f2_0, spec_f2_0_act),
                (t_f3_0, spec_zero_tied),
            ],
        ),
        expected_partition="DEV",
    )
    roster_4fam = build_enrolled_roster(
        roster_id="b163_4fam_dev",
        eval_mode=EVAL_MODE_DEV,
        pools=pools,
        expected_supervision_table_sha256=sup_4fam.table_sha256,
    )
    sups_4 = [sup_4fam.targets[ft.target_id] for ft in fts]
    std_4 = fit_fold_standardizer(fts, feature_indices=range(45), enrolled_roster=roster_4fam)
    _, _, _, audit4 = build_hierarchical_pairwise_dataset(
        fts, sups_4, std_4, enrolled_roster=roster_4fam, blind_pools=pools, supervision_table=sup_4fam
    )
    _check(audit4.n_families_total_in_fold == 4 and audit4.n_families_active == 3, "3 active of 4 enrolled")
    _check(audit4.zero_valid_pair_families == ("syn_dev_fam_03",), "Zero-pair family logged")

    fitted_4 = fit_linear_bt_with_inner_cv(
        fts,
        sups_4,
        enrolled_roster=roster_4fam,
        blind_pools=pools,
        supervision_table=sup_4fam,
        allow_roster_family_subset=False,
        inner_n_folds=4,
        inner_seed=109,
    )
    _check(
        fitted_4.inner_cv_summary["grid_metrics"][0]["n_uncomputable_val_loss_folds"] == 1,
        "Uncomputable inner validation fold must be explicitly logged",
    )
    _check(
        fitted_4.dev_refit_receipt is not None
        and fitted_4.dev_refit_receipt.min_inner_train_fit_active_families == 2
        and fitted_4.dev_refit_receipt.single_refit_verified is True,
        "DevRefitReceipt must verify single refit with min_inner >= 2",
    )

    # Part C: B1.V3-2 `3 -> 2 -> 1` Nested-CV Every-Fit >= 2 Active Families Trap Regressions!
    #   (i) 0 active, 1 active, and 2 active (inner CV leaves 1 active!) ALL fail closed!
    sup_0act = load_supervision_table_strict(
        _assemble_raw_supervision_table(
            partition="DEV",
            target_entries=[(t_f0_0, spec_zero_tied), (t_f0_1, spec_zero_tied), (t_f1_0, spec_zero_tied)],
        ),
        expected_partition="DEV",
    )
    roster_0act = build_enrolled_roster(
        roster_id="zero_active_dev",
        eval_mode=EVAL_MODE_DEV,
        pools=pools_2,
        expected_supervision_table_sha256=sup_0act.table_sha256,
    )
    _check_raises(
        TrackB1InfeasibleTrainingError,
        lambda: fit_final_locked_b1_45(pools_2, fts_2, sup_0act, enrolled_roster=roster_0act),
        "0 active training families must fail closed",
    )
    _check_raises(
        TrackB1InfeasibleTrainingError,
        lambda: fit_final_locked_b1_45(pools_2, fts_2, sup_2fam, enrolled_roster=roster_2fam, inner_n_folds=2),
        "2 active families with inner_n_folds=2 leaves only 1 active family in inner train fit -> must fail closed!",
    )

    #   (ii) K_outer=3, K_inner=2 trap on G_dev_active = 3, 4, 5 -> MUST FAIL in BOTH precheck AND run_outer_nested_cv!
    test_pools_6, _, test_roster_6 = _make_synthetic_dataset(
        partition="TEST", n_families=6, targets_per_family=[1] * 6, seed=140
    )
    trap_cases_blocked = 0
    for g_trap in (3, 4, 5):
        dp, ds, dr = _make_synthetic_dataset(
            partition="DEV", n_families=g_trap, targets_per_family=[1] * g_trap, seed=150 + g_trap
        )
        dfts = [extract_features_for_pool(p) for p in dp]
        pre = run_adapter_precheck(
            test_roster=test_roster_6,
            test_pools=test_pools_6,
            dev_roster=dr,
            dev_supervision_table=ds,
            n_outer_folds=3,
            inner_n_folds=2,
            outer_seed=700,
            inner_seed=701,
        )
        _check(
            pre.precheck_status == PRECHECK_STATUS_STOP
            and STOP_REASON_INFEASIBLE_NESTED_CV in pre.stop_reasons
            and pre.nested_cv_every_fit_feasible is False
            and pre.min_active_families_per_inner_train_fit < 2,
            f"G_dev_active={g_trap} under (K_outer=3, K_inner=2) must STOP_AT_ADAPTER in precheck!",
        )
        _check_raises(
            TrackB1InfeasibleTrainingError,
            lambda p=dp, f=dfts, s=ds, r=dr: run_outer_nested_cv(
                p, f, s, enrolled_roster=r, n_outer_folds=3, inner_n_folds=2, outer_seed=700, inner_seed=701
            ),
            f"G_dev_active={g_trap} under (K_outer=3, K_inner=2) must fail closed in run_outer_nested_cv!",
        )
        trap_cases_blocked += 1

    #   (iii) G_dev_active = 6 under (K_outer=3, K_inner=2) -> EVERY fit >= 2 -> PASSES BOTH!
    dp6, ds6, dr6 = _make_synthetic_dataset(
        partition="DEV", n_families=6, targets_per_family=[1] * 6, seed=160
    )
    dfts6 = [extract_features_for_pool(p) for p in dp6]
    pre6 = run_adapter_precheck(
        test_roster=test_roster_6,
        test_pools=test_pools_6,
        dev_roster=dr6,
        dev_supervision_table=ds6,
        n_outer_folds=3,
        inner_n_folds=2,
        outer_seed=700,
        inner_seed=701,
    )
    _check(
        pre6.precheck_status == PRECHECK_STATUS_PASS
        and pre6.nested_cv_every_fit_feasible is True
        and pre6.min_active_families_per_outer_train_fit == 4
        and pre6.min_active_families_per_inner_train_fit == 2
        and pre6.min_active_families_per_final_refit_inner_fit == 3,
        f"G_dev_active=6 under (K_outer=3, K_inner=2) must PASS precheck; got {pre6}",
    )
    cv6 = run_outer_nested_cv(
        dp6, dfts6, ds6, enrolled_roster=dr6, n_outer_folds=3, inner_n_folds=2, outer_seed=700, inner_seed=701
    )
    _check(cv6.feasibility_audit.feasible is True and cv6.feasibility_audit.min_active_inner_train_fit == 2, "cv6 ok")

    return {
        "fam1_weight": audit2.family_weights["syn_dev_fam_00"],
        "fam2_weight": audit2.family_weights["syn_dev_fam_01"],
        "fam1_target_weights": [
            audit2.target_weights[t_f0_0.target_id],
            audit2.target_weights[t_f0_1.target_id],
        ],
        "fam2_sole_target_weight": audit2.target_weights[t_f1_0.target_id],
        "zero_pair_family_logged": list(audit4.zero_valid_pair_families),
        "nested_cv_3_2_1_trap_cases_blocked": trap_cases_blocked,
        "g6_k3_k2_min_outer_inner_refit": [
            pre6.min_active_families_per_outer_train_fit,
            pre6.min_active_families_per_inner_train_fit,
            pre6.min_active_families_per_final_refit_inner_fit,
        ],
    }


# ---------------------------------------------------------------------------
# Test 2: Blind Firewall + B1.V3-4 Real Unprivileged `nobody (65534:65534)` Kernel `EACCES` Proof
# ---------------------------------------------------------------------------


def _run_isolated_blind_child(
    blind_dir: Path,
    *,
    probe_vault_dir: Path,
    probe_vault_file: Path,
    drop_to_nobody: bool,
) -> Dict[str, Any]:
    """Launch isolated blind child (`-I -B` [+ `-O`], `close_fds=True`), as `65534:65534` when root."""
    script_path = str(Path(__file__).resolve())
    cmd = [sys.executable, "-I", "-B"]
    if not __debug__:
        cmd.append("-O")
    cmd.extend(
        [
            script_path,
            "--blind-score-worker",
            "--blind-dir",
            str(blind_dir),
            "--probe-vault-dir",
            str(probe_vault_dir),
            "--probe-vault-file",
            str(probe_vault_file),
        ]
    )
    if drop_to_nobody:
        cmd.append("--expect-vault-eacces")

    minimal_env = {
        "PATH": os.environ.get("PATH", ""),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    run_kwargs: Dict[str, Any] = {
        "cwd": str(blind_dir),
        "env": minimal_env,
        "capture_output": True,
        "text": True,
        "close_fds": True,
        "check": False,
    }
    if drop_to_nobody:
        run_kwargs["user"] = 65534
        run_kwargs["group"] = 65534
        run_kwargs["extra_groups"] = []

    proc = subprocess.run(cmd, **run_kwargs)
    if proc.returncode != 0:
        raise Gate0Failure(
            f"Isolated blind child failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def test_2_blind_isolation_and_nobody_kernel_eacces() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    dev_pools, dev_sup, dev_roster = _make_synthetic_dataset(
        partition="DEV", n_families=4, targets_per_family=[2, 2, 2, 2], seed=201
    )
    test_pools, test_sup_orig, _ = _make_synthetic_dataset(
        partition="TEST", n_families=2, targets_per_family=[2, 2], seed=202
    )

    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    fitted_b1_45 = fit_final_locked_b1_45(
        dev_pools, dev_fts, dev_sup, enrolled_roster=dev_roster, inner_n_folds=4, inner_seed=203
    )

    fts_parent = [extract_features_for_pool(p) for p in test_pools]
    preds_parent = {
        mid: [
            score_feature_table_blind(
                ft,
                model_id=mid,
                fitted_model=(fitted_b1_45 if mid == PRIMARY_MODEL_ID else None),
            )
            for ft in fts_parent
        ]
        for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID)
    }

    caller_euid = os.geteuid()
    is_root = caller_euid == 0

    with tempfile.TemporaryDirectory(prefix="trackb1_v3_iso_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        # Allow nobody (65534:65534) to traverse tmp_root into blind_workspace (0755),
        # while supervision_vault is strictly 0700 0:0 (supervision.json 0400 0:0)!
        os.chmod(tmp_root, 0o755)
        blind_dir = tmp_root / "blind_workspace"
        sup_dir = tmp_root / "supervision_vault"
        blind_dir.mkdir(mode=0o755)
        sup_dir.mkdir(mode=0o700)
        os.chmod(blind_dir, 0o755)
        os.chmod(sup_dir, 0o700)

        blind_pools_path = blind_dir / "blind_pools.json"
        frozen_model_path = blind_dir / "frozen_model.json"
        write_blind_pools_json(test_pools, blind_pools_path)
        write_fitted_model_json(fitted_b1_45, frozen_model_path)
        os.chmod(blind_pools_path, 0o444)
        os.chmod(frozen_model_path, 0o444)

        sup_file = sup_dir / "supervision.json"
        sup_file.write_text(
            json.dumps({"table_sha256": test_sup_orig.table_sha256, "state": "original"}, sort_keys=True),
            encoding="utf-8",
        )
        os.chmod(sup_file, 0o400)
        sup_sha_before = sha256_hex_bytes(sup_file.read_bytes())

        child_1 = _run_isolated_blind_child(
            blind_dir,
            probe_vault_dir=sup_dir,
            probe_vault_file=sup_file,
            drop_to_nobody=is_root,
        )
        _check(child_1["sys_flags"]["isolated"] == 1, "Child 1 must run with -I")
        _check(child_1["sys_flags"]["dont_write_bytecode"] == 1, "Child 1 must run with -B")
        _check(
            child_1["workspace_files"] == ["blind_pools.json", "frozen_model.json"],
            f"Blind workspace must contain ONLY blind inputs; got {child_1['workspace_files']}",
        )
        _check(
            child_1["os_probe"]["blind_pools_write_eacces"] is True
            and child_1["os_probe"]["frozen_model_write_eacces"] is True,
            f"Child 1 must observe EACCES mutating 0444 blind inputs; got {child_1['os_probe']}",
        )
        if is_root:
            _check(
                child_1["os_probe"]["euid"] == 65534
                and child_1["os_probe"]["egid"] == 65534
                and child_1["os_probe"]["groups"] == []
                and child_1["os_probe"]["vault_dir_eacces"] is True
                and child_1["os_probe"]["vault_file_eacces"] is True
                and child_1["os_probe"]["blind_dir_create_eacces"] is True,
                f"Root caller must enforce nobody (65534:65534) kernel EACCES on vault & blind dir: {child_1['os_probe']}",
            )
            uid_switch_status = "ENFORCED_NOBODY_65534_KERNEL_EACCES"
        else:
            uid_switch_status = "SKIPPED_NON_ROOT_CALLER"

        # Mutate supervision_vault/supervision.json outside blind_dir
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
        _check(test_sup_mutated.table_sha256 != test_sup_orig.table_sha256, "Mutated sup differs")
        os.chmod(sup_file, 0o600)
        sup_file.write_text(
            json.dumps({"table_sha256": test_sup_mutated.table_sha256, "state": "mutated"}, sort_keys=True),
            encoding="utf-8",
        )
        os.chmod(sup_file, 0o400)
        sup_sha_after = sha256_hex_bytes(sup_file.read_bytes())
        _check(sup_sha_before != sup_sha_after, "External supervision file mutated")

        child_2 = _run_isolated_blind_child(
            blind_dir,
            probe_vault_dir=sup_dir,
            probe_vault_file=sup_file,
            drop_to_nobody=is_root,
        )
        _check(child_1["pid"] != child_2["pid"], "Distinct child PIDs")
        _check(
            child_1["blind_result"] == child_2["blind_result"]
            and child_1["blind_result_sha256"] == child_2["blind_result_sha256"],
            "Blind scoring changed after external supervision vault mutation!",
        )

        parent_ft_shas = [ft.feature_table_sha256 for ft in fts_parent]
        parent_pred_shas = {
            mid: [p.prediction_sha256 for p in preds_parent[mid]]
            for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID)
        }
        _check(child_1["blind_result"]["feature_table_shas"] == parent_ft_shas, "Child ft SHAs == parent")
        _check(child_1["blind_result"]["prediction_shas"] == parent_pred_shas, "Child pred SHAs == parent")
        child_sha = child_1["blind_result_sha256"]

        os_isolation_telemetry = {
            "caller_euid": caller_euid,
            "os_uid_switch_status": uid_switch_status,
            "child_1_os_probe": child_1["os_probe"],
            "child_2_os_probe": child_2["os_probe"],
            "blind_result_sha256": child_sha,
        }

        # Restore writable permissions for clean TemporaryDirectory teardown
        os.chmod(sup_file, 0o600)
        os.chmod(sup_dir, 0o755)
        os.chmod(blind_pools_path, 0o644)
        os.chmod(frozen_model_path, 0o644)

    # Recursive fail-closed firewall checks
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

    det_part = {
        "n_forbidden_probes_rejected": len(forbidden_probes),
        "separate_process_blind_result_sha256": child_sha,
        "blind_b1_45_pred_shas": [p.prediction_sha256 for p in preds_parent[PRIMARY_MODEL_ID]],
    }
    return det_part, os_isolation_telemetry


# ---------------------------------------------------------------------------
# Test 3: Label-Blind Frozen Outer Folds & Out-of-Fold Mutation Invariance
# ---------------------------------------------------------------------------


def test_3_oof_mutation_invariance() -> Dict[str, Any]:
    dev_pools, dev_sup, dev_roster = _make_synthetic_dataset(
        partition="DEV", n_families=6, targets_per_family=[2, 2, 2, 2, 2, 2], seed=301
    )
    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    frozen_folds = freeze_outer_fold_assignment(dev_roster, n_outer_folds=3, outer_seed=302)

    cv_orig = run_outer_nested_cv(
        dev_pools,
        dev_fts,
        dev_sup,
        enrolled_roster=dev_roster,
        n_outer_folds=3,
        inner_n_folds=3,
        outer_seed=302,
        inner_seed=303,
        frozen_outer_folds=frozen_folds,
    )
    fold0 = cv_orig.folds[0]
    val_fams_0 = set(fold0.val_families)
    _check(len(val_fams_0) >= 1, "Outer fold 0 must have >= 1 validation family")
    _check(cv_orig.primary_model_id == PRIMARY_MODEL_ID, "Primary model hard-locked B1_45")
    _check(cv_orig.multi_spec_oof_winner_selection_enabled is False, "No multi-spec OOF picking")

    # Mutate BOTH coords/scores AND labels on ALL fold-0 targets — even changing labels dramatically —
    # while keeping outer-fold assignment bit-exact identical (label-blind!)
    mut_pools: List[BlindTargetPool] = []
    mut_sup_entries: List[Tuple[BlindTargetPool, List[Tuple[str, Optional[float], Optional[str], Optional[float]]]]] = []
    for p in dev_pools:
        orig_sup = dev_sup.targets[p.target_id]
        if p.family_id in val_fams_0:
            mut_coords = [c.coords * 2.3 + 41.0 for c in p.candidates]
            mut_scores = [
                {k: (None if v is None else float(v * 0.5 + 0.123)) for k, v in c.native_scores.items()}
                for c in p.candidates
            ]
            raw_mp = _assemble_raw_blind_pool_dict(
                target_id=p.target_id,
                family_id=p.family_id,
                partition=p.partition,
                release_date=p.release_date,
                topo=p.topology,
                slot_coords=mut_coords,
                slot_native_scores=mut_scores,
            )
            mp = load_blind_target_pool_strict(raw_mp)
            mut_pools.append(mp)
            mut_slots = [
                (
                    STATUS_UNKNOWN_UNMEASURED if s % 2 == 0 else STATUS_DELIVERED,
                    None if s % 2 == 0 else 0.05 * s,
                    None,
                    None,
                )
                for s in REQUIRED_SLOT_IDS
            ]
            mut_sup_entries.append((mp, mut_slots))
        else:
            mut_pools.append(p)
            orig_slots = [
                (sl.raw_status, sl.raw_pr_dockq, sl.localrel_status, sl.localrel_pr_dockq)
                for sl in orig_sup.slots
            ]
            mut_sup_entries.append((p, orig_slots))

    mut_sup_tbl = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="DEV", target_entries=mut_sup_entries),
        expected_partition="DEV",
    )
    mut_roster = build_enrolled_roster(
        roster_id="syn_dev_roster_301_mut",
        eval_mode=EVAL_MODE_DEV,
        pools=mut_pools,
        expected_supervision_table_sha256=mut_sup_tbl.table_sha256,
    )
    mut_fts = [extract_features_for_pool(p) for p in mut_pools]
    cv_mut = run_outer_nested_cv(
        mut_pools,
        mut_fts,
        mut_sup_tbl,
        enrolled_roster=mut_roster,
        n_outer_folds=3,
        inner_n_folds=3,
        outer_seed=302,
        inner_seed=303,
        frozen_outer_fold_map=frozen_folds.fold_assignment,
    )
    _check(cv_mut.fold_assignment == cv_orig.fold_assignment, "Outer fold assignment must remain identical")
    fold0_mut = cv_mut.folds[0]

    for mid in ("B1_19", "B1_33", "B1_45"):
        m_orig = fold0.fitted_models[mid]
        m_mut = fold0_mut.fitted_models[mid]
        _check(np.array_equal(m_orig.standardizer.loc, m_mut.standardizer.loc), f"{mid} loc leaked!")
        _check(np.array_equal(m_orig.standardizer.scale, m_mut.standardizer.scale), f"{mid} scale leaked!")
        _check(m_orig.selected_l2 == m_mut.selected_l2, f"{mid} selected_l2 leaked!")
        _check(np.array_equal(m_orig.weights, m_mut.weights), f"{mid} weights leaked!")
        _check(m_orig.model_sha256 == m_mut.model_sha256, f"{mid} model_sha256 leaked!")

    return {
        "fold0_val_families": list(fold0.val_families),
        "frozen_outer_fold_assignment_sha256": frozen_folds.assignment_sha256,
        "fold0_b1_45_sha256": fold0.fitted_models["B1_45"].model_sha256,
        "fold0_b1_45_l2": fold0.fitted_models["B1_45"].selected_l2,
    }


# ---------------------------------------------------------------------------
# Test 4: Same-S=10 Recompute, S1 Separation, Adapter Precheck, & B1.V3-3 AttestedFailureRecord
# ---------------------------------------------------------------------------


def test_4_prefix_s1_precheck_and_b1_v3_3_attested_failures() -> Dict[str, Any]:
    pools, _, _ = _make_synthetic_dataset(
        partition="TEST", n_families=1, targets_per_family=[1], seed=401
    )
    pool = pools[0]

    ft_a = extract_features_for_pool(pool)
    ft_b = extract_features_for_pool(pool)
    _check(np.array_equal(ft_a.X, ft_b.X), "Same-S=10 recompute bit-exact")
    _check(ft_a.feature_table_sha256 == ft_b.feature_table_sha256, "Same-S=10 feature SHA")

    mut_coords = [c.coords.copy() for c in pool.candidates]
    mut_coords[9] = mut_coords[9] + np.array([35.0, -25.0, 40.0]) * np.linspace(
        0.5, 2.5, pool.topology.n_atoms
    )[:, None]
    pool_mut9 = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id=pool.target_id,
            family_id=pool.family_id,
            partition=pool.partition,
            release_date=pool.release_date,
            topo=pool.topology,
            slot_coords=mut_coords,
            slot_native_scores=[dict(c.native_scores) for c in pool.candidates],
        )
    )
    ft_mut9 = extract_features_for_pool(pool_mut9)
    max_cons_diff = float(np.max(np.abs(ft_a.X[:9, 33:45] - ft_mut9.X[:9, 33:45])))
    _check(max_cons_diff > 1e-4, f"S=10 consensus must depend on slot 9; diff={max_cons_diff}")

    s1_orig = extract_s1_diagnostic_view(pool, slot_id=0)
    s1_mut9 = extract_s1_diagnostic_view(pool_mut9, slot_id=0)
    _check(s1_orig.eligible_for_formal_scoring is False, "S1 ineligible for formal scoring")
    _check(s1_orig.diagnostic_sha256 == s1_mut9.diagnostic_sha256, "S1 slot-0 invariant to slot-9")
    _check_raises(TrackB1ContractError, lambda: extract_features_for_pool(s1_orig), "S1 rejected by extractor")  # type: ignore[arg-type]
    _check_raises(TrackB1ContractError, lambda: score_feature_table_blind(s1_orig, model_id="B0_native"), "S1 rejected by scorer")  # type: ignore[arg-type]

    # Pre-test run_adapter_precheck checks (G=0, G=5, DEV infeasible, G=6 low-power, G=10 standard)
    dev_fams_6 = {f"d{i}": 1 for i in range(6)}
    dev_act_6 = [f"d{i}" for i in range(6)]
    empty_sup = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=[]),
        expected_partition="TEST",
    )
    empty_roster = build_enrolled_roster(
        roster_id="pre_g0", eval_mode=EVAL_MODE_TEST, pools=[], expected_supervision_table_sha256=empty_sup.table_sha256
    )
    r_g0 = run_adapter_precheck(
        test_roster=empty_roster, test_pools=[], dev_family_target_counts=dev_fams_6, dev_active_family_ids=dev_act_6,
        n_outer_folds=3, inner_n_folds=2,
    )
    _check(r_g0.precheck_status == PRECHECK_STATUS_STOP and "G_TEST_ZERO" in r_g0.stop_reasons, "G=0 STOP")

    pools_5, _, roster_5 = _make_synthetic_dataset(partition="TEST", n_families=5, targets_per_family=[1] * 5, seed=405)
    r_g5 = run_adapter_precheck(
        test_roster=roster_5, test_pools=pools_5, dev_family_target_counts=dev_fams_6, dev_active_family_ids=dev_act_6,
        n_outer_folds=3, inner_n_folds=2,
    )
    _check(
        r_g5.precheck_status == PRECHECK_STATUS_STOP
        and "KNOWN_MAX_BLOCKS_BELOW_RESOLUTION_FLOOR" in r_g5.stop_reasons,
        "G=5 STOP",
    )

    pools_6, _, roster_6 = _make_synthetic_dataset(partition="TEST", n_families=6, targets_per_family=[1] * 6, seed=406)
    r_g6_ok = run_adapter_precheck(
        test_roster=roster_6, test_pools=pools_6, dev_family_target_counts=dev_fams_6, dev_active_family_ids=dev_act_6,
        n_outer_folds=3, inner_n_folds=2,
    )
    _check(
        r_g6_ok.precheck_status == PRECHECK_STATUS_PASS
        and r_g6_ok.readiness_status == STATUS_READY_FOR_LOCKED_EVAL
        and r_g6_ok.power_review_flag == "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED",
        "G=6 PASS + low-power flag",
    )

    pools_10, _, roster_10 = _make_synthetic_dataset(partition="TEST", n_families=10, targets_per_family=[1] * 10, seed=410)
    r_g10_ok = run_adapter_precheck(
        test_roster=roster_10, test_pools=pools_10, dev_family_target_counts=dev_fams_6, dev_active_family_ids=dev_act_6,
        n_outer_folds=3, inner_n_folds=2,
    )
    _check(
        r_g10_ok.precheck_status == PRECHECK_STATUS_PASS
        and r_g10_ok.power_review_flag == "STANDARD_POWER_REGIME",
        "G=10 PASS + standard power",
    )

    # --- B1.V3-3 Dedicated AttestedFailureRecord Verification (Preserves G WITHOUT Fake Pools!) ---
    af_pool_gen = build_attested_failure_record(
        target_id="syn_test_fam_af0_tgt_00",
        family_id="syn_test_fam_af0",
        partition="TEST",
        release_date="2023-04-10",
        failure_class=FAILURE_CLASS_POOL_GEN,
        provenance_sha256=sha256_hex_json({"solver_log": "provable_pool_gen_physical_failure_001"}),
    )
    af_undeliv = build_attested_failure_record(
        target_id="syn_test_fam_af1_tgt_00",
        family_id="syn_test_fam_af1",
        partition="TEST",
        release_date="2023-04-11",
        failure_class=FAILURE_CLASS_UNDELIVERED,
        provenance_sha256=sha256_hex_json({"solver_log": "provable_undelivered_failure_002"}),
    )
    af_infra = build_attested_failure_record(
        target_id="syn_test_fam_af2_tgt_00",
        family_id="syn_test_fam_af2",
        partition="TEST",
        release_date="2023-04-12",
        failure_class=FAILURE_CLASS_INFRA_UNKNOWN,
        provenance_sha256=sha256_hex_json({"infra_log": "oom_timeout_infra_unknown_003"}),
    )
    _check(af_pool_gen.utility_disposition == "0.0", "POOL_GEN -> 0.0")
    _check(af_undeliv.utility_disposition == "0.0", "UNDELIVERED -> 0.0")
    _check(af_infra.utility_disposition == "?", "INFRA_UNKNOWN -> ?")

    # Tampered AttestedFailureRecord (wrong disposition or wrong SHA) MUST fail closed!
    bad_af_disp = {
        "schema_version": SCHEMA_VERSION,
        "target_id": af_infra.target_id,
        "family_id": af_infra.family_id,
        "partition": af_infra.partition,
        "release_date": af_infra.release_date,
        "registry_id": af_infra.registry_id,
        "base_checkpoint_sha256": af_infra.base_checkpoint_sha256,
        "failure_class": FAILURE_CLASS_INFRA_UNKNOWN,
        "utility_disposition": "0.0",  # illegal! must be "?"
        "provenance_sha256": af_infra.provenance_sha256,
        "record_sha256": af_infra.record_sha256,
    }
    _check_raises(
        TrackB1ContractError,
        lambda: load_attested_failure_record_strict(bad_af_disp),
        "INFRA_UNKNOWN with 0.0 disposition must fail closed",
    )

    # Combine 6 normal S=10 TEST families + 3 AttestedFailureRecord families -> G=9 preserved WITHOUT fake pools!
    dev_p6, dev_s6, dev_r6 = _make_synthetic_dataset(partition="DEV", n_families=6, targets_per_family=[1] * 6, seed=420)
    dev_fts6 = [extract_features_for_pool(p) for p in dev_p6]
    m45 = fit_final_locked_b1_45(dev_p6, dev_fts6, dev_s6, enrolled_roster=dev_r6, inner_n_folds=3, inner_seed=421)

    af_all = (af_pool_gen, af_undeliv, af_infra)
    pools_6_af, sup_6_af, roster_9_af = _make_synthetic_dataset(
        partition="TEST",
        n_families=6,
        targets_per_family=[1] * 6,
        seed=422,
        attested_failures=af_all,
        roster_id="test_roster_6pools_3attested",
    )
    _check(len(roster_9_af.planned_family_ids) == 9, "Planned G=9 (6 pools + 3 attested failures)")
    _check(len(pools_6_af) == 6 and len(roster_9_af.attested_failures) == 3, "Zero fake 10-slot pools fabricated")

    # Binding normal pools + attested failures succeeds cleanly; unattested missing pool FAILS CLOSED!
    bound_af = bind_pools_and_supervision_strict(pools_6_af, sup_6_af, enrolled_roster=roster_9_af)
    _check(len(bound_af) == 6, "Bound 6 normal pools while verifying 3 attested failures")
    _check_raises(
        TrackB1IntegrityError,
        lambda: bind_pools_and_supervision_strict(pools_6_af[:-1], sup_6_af, enrolled_roster=roster_9_af),
        "Unattested missing pool must STILL fail closed with whole-run halt!",
    )

    pkt_af = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6,
        dev_sup=dev_s6,
        fitted_b1_45=m45,
        test_pools=pools_6_af,
        test_sup=sup_6_af,
        test_roster=roster_9_af,
        n_outer_folds=3,
        inner_n_folds=2,
    )
    _check(
        pkt_af["precheck"].precheck_status == PRECHECK_STATUS_PASS
        and pkt_af["precheck"].G_test_planned == 9
        and pkt_af["precheck"].n_test_attested_failures == 3,
        "Precheck preserves G=9 with 3 attested failures",
    )

    rep_af = evaluate_model_comparison(
        pkt_af["b1_bundle"],
        pkt_af["b0_bundle"],
        sup_6_af,
        enrolled_roster=roster_9_af,
        timepoint=TIMEPOINT_RAW,
        precheck_receipt=pkt_af["precheck"],
        exposure_receipt=pkt_af["exposure"],
        exchangeability_attestation=pkt_af["exchangeability"],
        low_power_review_receipt=pkt_af["low_power"],
        candidate_arm_provenance=pkt_af["b1_prov"],
        baseline_arm_provenance=pkt_af["b0_prov"],
        candidate_dev_refit_receipt=pkt_af["dev_refit"],
        blind_pools_for_baseline_recheck=pools_6_af,
    )
    _check(rep_af.G_planned_families == 9 and rep_af.N_planned_targets == 9, "G=9, N=9 preserved in eval")
    _check(rep_af.n_attested_failure_targets_preserved == 3, "3 attested failures preserved")
    fb_by_fam = {row["family_id"]: row for row in rep_af.family_breakdown}
    _check(
        fb_by_fam["syn_test_fam_af0"]["delta_L_exact"] == "0/1"
        and fb_by_fam["syn_test_fam_af0"]["delta_H_exact"] == "0/1",
        "ATTESTED_POOL_GEN_FAILURE -> exact [0/1, 0/1]",
    )
    _check(
        fb_by_fam["syn_test_fam_af1"]["delta_L_exact"] == "0/1"
        and fb_by_fam["syn_test_fam_af1"]["delta_H_exact"] == "0/1",
        "ATTESTED_UNDELIVERED_FAILURE -> exact [0/1, 0/1]",
    )
    _check(
        fb_by_fam["syn_test_fam_af2"]["delta_L_exact"] == "-1/1"
        and fb_by_fam["syn_test_fam_af2"]["delta_H_exact"] == "1/1",
        "ATTESTED_INFRA_UNKNOWN -> exact [-1/1, +1/1] (NO ? cancellation!)",
    )

    # Supplying a fake prediction for an AttestedFailureRecord target MUST fail closed!
    fake_pool_for_af = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id=af_pool_gen.target_id,
            family_id=af_pool_gen.family_id,
            partition="TEST",
            release_date=af_pool_gen.release_date,
            topo=pools_6_af[0].topology,
            slot_coords=[c.coords for c in pools_6_af[0].candidates],
            slot_native_scores=[dict(c.native_scores) for c in pools_6_af[0].candidates],
        )
    )
    fake_pred_af = _make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, fake_pool_for_af, 1)
    _check_raises(
        TrackB1IntegrityError,
        lambda: evaluate_model_comparison(
            list(pkt_af["b1_bundle"].predictions) + [fake_pred_af],
            pkt_af["b0_bundle"],
            sup_6_af,
            enrolled_roster=roster_9_af,
        ),
        "Supplying fake prediction for an AttestedFailureRecord must fail closed",
    )

    # Also check loader helper rejects overlap between pools and attested failures
    _check_raises(
        TrackB1IntegrityError,
        lambda: load_blind_pool_collection_with_attested_failures_strict(
            raw_pools=[
                _assemble_raw_blind_pool_dict(
                    target_id=af_pool_gen.target_id,
                    family_id=af_pool_gen.family_id,
                    partition="TEST",
                    release_date=af_pool_gen.release_date,
                    topo=pools_6_af[0].topology,
                    slot_coords=[c.coords for c in pools_6_af[0].candidates],
                    slot_native_scores=[dict(c.native_scores) for c in pools_6_af[0].candidates],
                )
            ],
            raw_attested_failures=[af_pool_gen],
            expected_partition="TEST",
        ),
        "Target appearing in BOTH pools and attested_failures must fail closed",
    )

    return {
        "s10_feature_sha256": ft_a.feature_table_sha256,
        "slot9_mutation_cons_diff_0_8": round(max_cons_diff, 9),
        "s1_diagnostic_sha256": s1_orig.diagnostic_sha256,
        "attested_failure_report_sha256": rep_af.report_sha256,
        "attested_failure_delta_bounds": [rep_af.delta_utility_L_exact, rep_af.delta_utility_H_exact],
    }


# ---------------------------------------------------------------------------
# Test 5: Contract Violations + B1.1 Hardened Training-Entrypoint Regressions
# ---------------------------------------------------------------------------


def test_5_contract_violations_and_b1_1_training_hardening() -> Dict[str, Any]:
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

    _check(load_blind_target_pool_strict(_fresh_valid("DEV", "2021-09-30")).release_date == "2021-09-30", "DEV edge")
    _check(load_blind_target_pool_strict(_fresh_valid("TEST", "2021-10-01")).release_date == "2021-10-01", "TEST lo")
    _check(load_blind_target_pool_strict(_fresh_valid("TEST", "2025-06-30")).release_date == "2025-06-30", "TEST hi")

    violations_checked = 0
    bad_cases: List[Tuple[Any, Callable[[], Any], str]] = []

    b_s9 = _fresh_valid()
    b_s9["candidates"] = b_s9["candidates"][:9]
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(b_s9), "S=9"))

    b_s11 = _fresh_valid()
    ex = copy.deepcopy(b_s11["candidates"][9])
    ex["slot_id"] = 10
    b_s11["candidates"].append(ex)
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(b_s11), "S=11"))

    b_dup = _fresh_valid()
    b_dup["candidates"][9]["slot_id"] = 8
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(b_dup), "dup slot"))

    b_csha = _fresh_valid()
    b_csha["candidates"][4]["coords_sha256"] = "0" * 64
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_csha), "bad coords SHA"))

    b_msha = _fresh_valid()
    b_msha["pool_manifest_sha256"] = "f" * 64
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_msha), "bad manifest SHA"))

    b_ckpt = _fresh_valid()
    b_ckpt["base_checkpoint_sha256"] = "a" * 64
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_ckpt), "bad ckpt SHA"))

    b_tid = _fresh_valid()
    b_tid["candidates"][2]["target_id"] = "other_target_99"
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_tid), "target_id mismatch"))

    b_tsha = _fresh_valid()
    b_tsha["candidates"][5]["topology_sha256"] = "b" * 64
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_tsha), "topo SHA mismatch"))

    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(_fresh_valid("DEV", "2021-10-01")), "DEV>cutoff"))
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(_fresh_valid("TEST", "2025-07-01")), "TEST>max"))
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(_fresh_valid("TEST", "2021-09-30")), "TEST<min"))

    b_nan = _fresh_valid()
    b_nan["candidates"][0]["native_scores"]["ptm"] = float("nan")
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_nan), "NaN score"))

    b_inf = _fresh_valid()
    b_inf["candidates"][1]["coords"][0, 0] = float("inf")
    bad_cases.append((TrackB1IntegrityError, lambda: load_blind_target_pool_strict(b_inf), "Inf coord"))

    b_spec = _fresh_valid()
    b_spec["sampling_spec"] = "C5_1xS5_200"
    bad_cases.append((TrackB1ContractError, lambda: load_blind_target_pool_strict(b_spec), "bad sampling_spec"))

    for bad_tag in ("Sealed71_registry", "H80_panel", "card5_dev", "card_6_test", "track_a_dev"):
        b_tag = _fresh_valid()
        b_tag["registry_id"] = bad_tag
        bad_cases.append((TrackB1LeakageError, lambda b=b_tag: load_blind_target_pool_strict(b), f"forbidden tag {bad_tag}"))

    for exc_t, fn, desc in bad_cases:
        _check_raises(exc_t, fn, desc)
        violations_checked += 1

    # B1.1 Training-entrypoint negative regressions
    dev_pools, dev_sup, dev_roster = _make_synthetic_dataset(
        partition="DEV", n_families=3, targets_per_family=[2, 2, 2], seed=520
    )
    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    dev_sups = [dev_sup.targets[ft.target_id] for ft in dev_fts]

    test_pools, test_sup, test_roster = _make_synthetic_dataset(
        partition="TEST", n_families=3, targets_per_family=[2, 2, 2], seed=521
    )
    test_fts = [extract_features_for_pool(p) for p in test_pools]
    test_sups = [test_sup.targets[ft.target_id] for ft in test_fts]

    dev_pools_alt, dev_sup_alt, _ = _make_synthetic_dataset(
        partition="DEV", n_families=3, targets_per_family=[2, 2, 2], seed=599
    )
    dev_sups_alt = [dev_sup_alt.targets[ft.target_id] for ft in dev_fts]

    b1_1_attacks_rejected = 0
    _check_raises(
        TrackB1ContractError,
        lambda: fit_linear_bt_with_inner_cv(
            test_fts, test_sups, enrolled_roster=test_roster, blind_pools=test_pools, supervision_table=test_sup
        ),
        "B1.1(a1): all-TEST + TEST roster",
    )
    _check_raises(
        TrackB1ContractError,
        lambda: fit_linear_bt_with_inner_cv(test_fts, test_sups, enrolled_roster=dev_roster),
        "B1.1(a2): all-TEST + DEV roster",
    )
    _check_raises(
        TrackB1IntegrityError,
        lambda: fit_linear_bt_with_inner_cv(dev_fts, dev_sups_alt, enrolled_roster=dev_roster, blind_pools=dev_pools),
        "B1.1(b): same-ID mismatched-pool DEV labels",
    )
    _check_raises(
        TrackB1ContractError,
        lambda: fit_linear_bt_with_inner_cv(
            dev_fts + [dev_fts[0]], dev_sups + [dev_sups[0]], enrolled_roster=dev_roster,
            supervision_table=dev_sup, allow_roster_family_subset=True,
        ),
        "B1.1(c): duplicate targets",
    )
    _check_raises(
        TrackB1IntegrityError,
        lambda: fit_linear_bt_with_inner_cv(
            dev_fts[1:], dev_sups[1:], enrolled_roster=dev_roster,
            supervision_table=dev_sup, allow_roster_family_subset=True,
        ),
        "B1.1(d): split family",
    )

    tampered_slots_0 = tuple(
        SlotSupervisionRecord(
            target_id=sl.target_id, slot_id=sl.slot_id, coords_sha256=sl.coords_sha256,
            raw_status=STATUS_DELIVERED, raw_pr_dockq=0.01 * sl.slot_id,
            raw_delivery_event_id=sl.raw_delivery_event_id,
            localrel_status=sl.localrel_status, localrel_pr_dockq=sl.localrel_pr_dockq,
            localrel_delivery_event_id=sl.localrel_delivery_event_id,
        )
        for sl in dev_sups[0].slots
    )
    tampered_sup_0 = TargetSupervisionRecord(
        target_id=dev_sups[0].target_id, family_id=dev_sups[0].family_id,
        partition=dev_sups[0].partition, release_date=dev_sups[0].release_date,
        pool_manifest_sha256=dev_sups[0].pool_manifest_sha256, slots=tampered_slots_0,
        supervision_sha256=compute_target_supervision_sha256(
            target_id=dev_sups[0].target_id, family_id=dev_sups[0].family_id,
            partition=dev_sups[0].partition, release_date=dev_sups[0].release_date,
            pool_manifest_sha256=dev_sups[0].pool_manifest_sha256, slots=tampered_slots_0,
        ),
    )
    _check_raises(
        TrackB1IntegrityError,
        lambda: fit_linear_bt_with_inner_cv(
            dev_fts, [tampered_sup_0] + dev_sups[1:], enrolled_roster=dev_roster, allow_roster_family_subset=False
        ),
        "B1.1(d2): tampered rehashed DEV labels violating roster expected_supervision_table_sha256",
    )

    tampered_ft = TargetFeatureTable(
        schema_version=dev_fts[0].schema_version, target_id=dev_fts[0].target_id,
        family_id=dev_fts[0].family_id, partition=dev_fts[0].partition,
        release_date=dev_fts[0].release_date, registry_id=dev_fts[0].registry_id,
        base_checkpoint_sha256=dev_fts[0].base_checkpoint_sha256,
        pool_manifest_sha256=dev_fts[0].pool_manifest_sha256,
        slot_ids=dev_fts[0].slot_ids, coords_sha256=dev_fts[0].coords_sha256,
        feature_names=dev_fts[0].feature_names, X=dev_fts[0].X + 1.0,
        X_present=dev_fts[0].X_present.copy(), X_imputed_mask=dev_fts[0].X_imputed_mask.copy(),
        native_ranking_score=dev_fts[0].native_ranking_score.copy(),
        clash_lt2_per_atom=dev_fts[0].clash_lt2_per_atom.copy(),
        o3p_present_mask=dev_fts[0].o3p_present_mask.copy(),
        o3p_bad_frac=dev_fts[0].o3p_bad_frac.copy(),
        feature_table_sha256=dev_fts[0].feature_table_sha256,
    )
    _check_raises(
        TrackB1IntegrityError,
        lambda: fit_linear_bt_with_inner_cv([tampered_ft] + dev_fts[1:], dev_sups, enrolled_roster=dev_roster),
        "B1.1(e): stale feature_table_sha256",
    )
    _check_raises(TrackB1ContractError, lambda: fit_fold_standardizer(test_fts, feature_indices=range(45)), "B1.1(f1)")
    _check_raises(TrackB1ContractError, lambda: fit_fold_standardizer(dev_fts + [dev_fts[0]], feature_indices=range(45)), "B1.1(f2)")
    _check_raises(TrackB1ContractError, lambda: run_outer_nested_cv(test_pools, test_fts, test_sup, enrolled_roster=test_roster), "B1.1(g1)")
    _check_raises(TrackB1IntegrityError, lambda: fit_final_locked_b1_45(dev_pools, dev_fts, dev_sup_alt, enrolled_roster=dev_roster), "B1.1(g2)")
    b1_1_attacks_rejected = 11

    return {
        "n_contract_violations_rejected": violations_checked,
        "n_b1_1_training_attacks_rejected": b1_1_attacks_rejected,
    }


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
    chains: Dict[int, List[int]] = {}
    for t in range(topo.n_tokens):
        chains.setdefault(int(topo.token_asym_id[t]), []).append(t)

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
    coords_orig = [_generate_synthetic_slot_coords(topo, rng, noise_scale=0.15 + 0.05 * s) for s in range(10)]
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
            target_id="homodimer_rnp_01", family_id="homodimer_fam_01",
            partition="TEST", release_date="2023-03-15", topo=topo,
            slot_coords=coords_orig, slot_native_scores=scores,
        )
    )
    swapped_pairs = [
        _swap_equivalent_copies_in_structure(topo, c, swap_rna_copies=True, swap_prot_copies=True)
        for c in coords_orig
    ]
    topo_swapped = swapped_pairs[0][0]
    pool_swapped_all = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id="homodimer_rnp_01", family_id="homodimer_fam_01",
            partition="TEST", release_date="2023-03-15", topo=topo_swapped,
            slot_coords=[p[1] for p in swapped_pairs], slot_native_scores=scores,
        )
    )
    coords_swap_slot4 = [c.copy() for c in coords_orig]
    _, c4_swapped = _swap_equivalent_copies_in_structure(
        topo, coords_orig[4], swap_rna_copies=True, swap_prot_copies=False
    )
    coords_swap_slot4[4] = c4_swapped
    pool_swap_slot4 = load_blind_target_pool_strict(
        _assemble_raw_blind_pool_dict(
            target_id="homodimer_rnp_01", family_id="homodimer_fam_01",
            partition="TEST", release_date="2023-03-15", topo=topo,
            slot_coords=coords_swap_slot4, slot_native_scores=scores,
        )
    )

    c_a = canonicalize_equivalent_copies(coords_orig[4], topo)
    c_b = canonicalize_equivalent_copies(swapped_pairs[4][1], topo_swapped)
    c_c = canonicalize_equivalent_copies(coords_swap_slot4[4], topo)
    _check(np.array_equal(c_a.coords, c_b.coords), "Canonical coords differ after pool-wide swap")
    _check(np.array_equal(c_a.coords, c_c.coords), "Canonical coords differ after slot-4 swap")

    ft_orig = extract_features_for_pool(pool_orig)
    ft_swap_all = extract_features_for_pool(pool_swapped_all)
    ft_swap_s4 = extract_features_for_pool(pool_swap_slot4)
    _check(np.array_equal(ft_orig.X, ft_swap_all.X), "Features differ after pool-wide copy swap")
    _check(np.array_equal(ft_orig.X_present, ft_swap_all.X_present), "X_present differs")
    _check(np.array_equal(ft_orig.X, ft_swap_s4.X), "Features differ after slot-4 copy swap")

    dev_pools, dev_sup, dev_roster = _make_synthetic_dataset(
        partition="DEV", n_families=4, targets_per_family=[1, 1, 1, 1], seed=602
    )
    dev_fts = [extract_features_for_pool(p) for p in dev_pools]
    model_45 = fit_final_locked_b1_45(
        dev_pools, dev_fts, dev_sup, enrolled_roster=dev_roster, inner_n_folds=4, inner_seed=603
    )

    for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID):
        fm = model_45 if mid == PRIMARY_MODEL_ID else None
        p0 = score_feature_table_blind(ft_orig, model_id=mid, fitted_model=fm)
        p1 = score_feature_table_blind(ft_swap_all, model_id=mid, fitted_model=fm)
        p2 = score_feature_table_blind(ft_swap_s4, model_id=mid, fitted_model=fm)
        _check(p0.scores == p1.scores and p0.ranked_slot_ids == p1.ranked_slot_ids, f"{mid} pool-swap diff")
        _check(p0.scores == p2.scores and p0.ranked_slot_ids == p2.ranked_slot_ids, f"{mid} slot4-swap diff")

    ranked_tie = rank_candidates_deterministic(
        scores=[0.5, 0.9, 0.9, 0.9, 0.9, 0.1],
        native_ranking_scores=[0.99, 0.70, 0.85, 0.85, 0.60, 0.95],
        slot_ids=[0, 5, 4, 2, 1, 3],
    )
    _check(ranked_tie == (2, 4, 5, 1, 0, 3), f"Deterministic tie-break mismatch: {ranked_tie}")

    return {
        "copy_swap_max_abs_diff": float(np.max(np.abs(ft_orig.X - ft_swap_all.X))),
        "tie_break_order": list(ranked_tie),
    }


# ---------------------------------------------------------------------------
# Test 7: B1.3 Exact Envelope + B1.2 Baudit + B1.V3-1 Bcheck.py + Shared-`?`
# ---------------------------------------------------------------------------


def _brute_force_exact_sign_flip(vals: Sequence[Any]) -> Tuple[Fraction, Fraction]:
    fracs = [to_exact_fixed_point(v) for v in vals]
    G = len(fracs)
    t_obs = sum(fracs, Fraction(0, 1))
    cnt_two = 0
    cnt_up = 0
    total = 1 << G
    for mask in range(total):
        s_val = Fraction(0, 1)
        for j in range(G):
            s_val += fracs[j] if ((mask >> j) & 1) else -fracs[j]
        if abs(s_val) >= abs(t_obs):
            cnt_two += 1
        if s_val >= t_obs:
            cnt_up += 1
    return Fraction(cnt_two, total), Fraction(cnt_up, total)


def test_7_bvec_baudit_bcheck_and_shared_unknown() -> Dict[str, Any]:
    # =========================================================================
    # PART A: B1.3 Exact Fixed-Point Sign-Flip Envelope & m_endpoint_actual
    # =========================================================================
    bvec_H = (1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7)
    bvec_L = (1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.2)
    env_bvec = evaluate_compatible_sign_flip_envelope(bvec_L, bvec_H, alpha=0.05)
    _check(env_bvec.tau_zero == 0 and env_bvec.tau_tie == 0, "Exact tau_0=0, tau_tie=0")
    _check(env_bvec.fixed_point_scale == FIXED_POINT_SCALE, "SCALE == 10**12")
    _check(env_bvec.envelope_bound_semantics == ENVELOPE_BOUND_SEMANTICS, "CONSERVATIVE_OUTER_BOUND tag")
    _check(
        env_bvec.p_two_sided_best_frac == Fraction(1, 32)
        and env_bvec.p_two_sided_worst_frac == Fraction(1, 32),
        f"Bvec.py non-strict p_best == p_wc == 1/32; got {env_bvec.p_two_sided_best_exact}, {env_bvec.p_two_sided_worst_exact}",
    )
    _check(env_bvec.m_endpoint_actual == 6 and env_bvec.endpoint_m_within_cap is True, "m_endpoint_actual == 6")

    # Equal positive 6-vector explicit check (non-strict p_best <= p_wc: both 1/32)
    env_eq6 = evaluate_compatible_sign_flip_envelope([0.5] * 6, [0.5] * 6, alpha=0.05)
    _check(
        env_eq6.p_two_sided_best_frac == Fraction(1, 32)
        and env_eq6.p_two_sided_worst_frac == Fraction(1, 32),
        "6 equal positive vectors -> both 1/32",
    )

    # Endpoint-actual m vs m_wc: 37 zero-straddling families have m_wc=0 BUT m_endpoint_actual=37 > 36 -> MUST FAIL CLOSED!
    _check_raises(
        TrackB1ContractError,
        lambda: evaluate_compatible_sign_flip_envelope([-0.1] * 37, [0.1] * 37, alpha=0.05),
        "m_endpoint_actual=37 > MAX_EXACT_SIGNFLIP_M=36 must fail closed even when m_wc=0!",
    )

    # Random interior-point & vertex checks against brute force
    rng_env = np.random.default_rng(7555)
    test_boxes = [
        ((1.22e-12, 0.5, 0.5, 0.5, 0.5, -0.2), (1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7)),
        ((0.1, 0.2, 0.3, 0.5, 0.5, 0.5), (0.1 + 1e-12, 0.2, 0.3, 0.5 + 1e-12, 0.5 + 2e-12, 0.6)),
        ((-0.4, -0.2, 0.1, 0.1, 0.1, -0.3), (0.3, 0.4, 0.2, 0.2, 0.2, 0.5)),
        ((-0.5, 0.1, 0.1, 0.1, 0.1, 0.1), (0.2, 0.1, 0.1, 0.1, 0.1, 0.3)),
        ((-0.8, -0.5, -0.4, -0.3, -0.2, -0.6), (-0.1, -0.2, -0.2, -0.1, -0.1, 0.2)),
    ]
    n_interior_points_checked = 0
    for box_L, box_H in test_boxes:
        env_b = evaluate_compatible_sign_flip_envelope(box_L, box_H, alpha=0.05)
        _check(env_b.p_two_sided_best_frac <= env_b.p_two_sided_worst_frac, "best <= worst")  # type: ignore[operator]
        G_b = len(box_L)
        for mask in range(1 << G_b):
            pt = [box_H[j] if ((mask >> j) & 1) else box_L[j] for j in range(G_b)]
            p_two_bf, p_up_bf = _brute_force_exact_sign_flip(pt)
            _check(env_b.p_two_sided_best_frac <= p_two_bf <= env_b.p_two_sided_worst_frac, "vertex in envelope")  # type: ignore[operator]
            res_pt = exact_sign_flip_test(pt, alpha=0.05)
            _check(res_pt.p_two_sided_frac == p_two_bf and res_pt.p_one_sided_upper_frac == p_up_bf, "exact match")
            n_interior_points_checked += 1
        for _ in range(30):
            u = rng_env.uniform(0.0, 1.0, size=G_b)
            pt = [box_L[j] + float(u[j]) * (box_H[j] - box_L[j]) for j in range(G_b)]
            res_pt = exact_sign_flip_test(pt, alpha=0.05)
            _check(env_b.p_two_sided_best_frac <= res_pt.p_two_sided_frac <= env_b.p_two_sided_worst_frac, "interior in envelope")  # type: ignore[operator]
            n_interior_points_checked += 1

    r_m5 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.0], alpha=0.05)
    _check(r_m5.m_nonzero_blocks == 5 and r_m5.status == STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND, "m=5")
    r_m6_005 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.12], alpha=0.05)
    _check(r_m6_005.p_two_sided_frac == Fraction(1, 32) and r_m6_005.status == STATUS_RESOLVED, "m=6 @ 0.05")
    r_m7_0025 = exact_sign_flip_test([0.1, 0.2, 0.15, 0.05, 0.3, 0.12, 0.08], alpha=0.025)
    _check(r_m7_0025.p_two_sided_frac == Fraction(1, 64) and r_m7_0025.status == STATUS_RESOLVED, "m=7 @ 0.025")

    huge_lcm_vec = [
        Fraction(1, 999999937), Fraction(2, 999999929), Fraction(3, 999999893),
        Fraction(4, 999999883), Fraction(5, 999999797), Fraction(6, 999999761),
    ]
    r_huge = exact_sign_flip_test(huge_lcm_vec, alpha=0.05)
    bf_huge_two, bf_huge_up = _brute_force_exact_sign_flip(huge_lcm_vec)
    _check(r_huge.p_two_sided_frac == bf_huge_two and r_huge.p_one_sided_upper_frac == bf_huge_up, "Huge-LCM")

    # =========================================================================
    # PART B: B1.2 ALL 8 Baudit.py Evaluation Bypass Attacks + G=0
    # =========================================================================
    empty_sup = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=[]), expected_partition="TEST"
    )
    empty_roster = build_enrolled_roster(
        roster_id="empty_test_roster", eval_mode=EVAL_MODE_TEST, pools=[],
        expected_supervision_table_sha256=empty_sup.table_sha256,
    )
    rep_g0 = evaluate_model_comparison([], [], empty_sup, enrolled_roster=empty_roster, timepoint=TIMEPOINT_RAW)
    _check(rep_g0.status == STATUS_NO_ESTIMAND and rep_g0.G_planned_families == 0, "G=0 -> NO_ESTIMAND")

    pools_A, sup_A, roster_A = _make_synthetic_dataset(
        partition="TEST", n_families=2, targets_per_family=[1, 1], seed=710, roster_id="audit_roster_A"
    )
    pools_B, _, _ = _make_synthetic_dataset(
        partition="TEST", n_families=2, targets_per_family=[1, 1], seed=711, roster_id="audit_roster_B"
    )
    cand_A = [_make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, p, 1) for p in pools_A]
    base_A = [_make_unlinked_synthetic_prediction_for_slot("B0_native", p, 0) for p in pools_A]
    cand_B = [_make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, p, 1) for p in pools_B]
    base_B = [_make_unlinked_synthetic_prediction_for_slot("B0_native", p, 0) for p in pools_B]

    baudit_attacks_rejected = 0
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison(cand_B, base_B, sup_A, enrolled_roster=roster_A), "Baudit #1")
    baudit_attacks_rejected += 1

    stale_shift = ModelPoolPrediction(
        schema_version=cand_A[0].schema_version, model_id=cand_A[0].model_id,
        target_id=cand_A[0].target_id, family_id=cand_A[0].family_id,
        partition=cand_A[0].partition, release_date=cand_A[0].release_date,
        pool_manifest_sha256=cand_A[0].pool_manifest_sha256, slot_ids=cand_A[0].slot_ids,
        slot_coords_sha256=cand_A[0].slot_coords_sha256,
        native_ranking_scores=cand_A[0].native_ranking_scores, scores=cand_A[0].scores,
        ranked_slot_ids=cand_A[0].ranked_slot_ids, top1_slot_id=5,
        scoring_timepoint=cand_A[0].scoring_timepoint,
        slot_delivery_event_ids=cand_A[0].slot_delivery_event_ids,
        arm_slot_status_overrides=None, source_model_sha256=None,
        prediction_sha256=cand_A[0].prediction_sha256,
    )
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison([stale_shift, cand_A[1]], base_A, sup_A, enrolled_roster=roster_A), "Baudit #2")
    baudit_attacks_rejected += 1

    bad_ranked = (5,) + tuple(s for s in REQUIRED_SLOT_IDS if s != 5)
    rehashed_bad_order = ModelPoolPrediction(
        schema_version=cand_A[0].schema_version, model_id=cand_A[0].model_id,
        target_id=cand_A[0].target_id, family_id=cand_A[0].family_id,
        partition=cand_A[0].partition, release_date=cand_A[0].release_date,
        pool_manifest_sha256=cand_A[0].pool_manifest_sha256, slot_ids=cand_A[0].slot_ids,
        slot_coords_sha256=cand_A[0].slot_coords_sha256,
        native_ranking_scores=cand_A[0].native_ranking_scores, scores=cand_A[0].scores,
        ranked_slot_ids=bad_ranked, top1_slot_id=5,
        scoring_timepoint=cand_A[0].scoring_timepoint,
        slot_delivery_event_ids=cand_A[0].slot_delivery_event_ids,
        arm_slot_status_overrides=None, source_model_sha256=None,
        prediction_sha256=compute_prediction_sha256(
            schema_version=cand_A[0].schema_version, model_id=cand_A[0].model_id,
            target_id=cand_A[0].target_id, family_id=cand_A[0].family_id,
            partition=cand_A[0].partition, release_date=cand_A[0].release_date,
            pool_manifest_sha256=cand_A[0].pool_manifest_sha256, slot_ids=cand_A[0].slot_ids,
            slot_coords_sha256=cand_A[0].slot_coords_sha256,
            native_ranking_scores=cand_A[0].native_ranking_scores, scores=cand_A[0].scores,
            ranked_slot_ids=bad_ranked, top1_slot_id=5,
            scoring_timepoint=cand_A[0].scoring_timepoint,
            slot_delivery_event_ids=cand_A[0].slot_delivery_event_ids,
            arm_slot_status_overrides=None, source_model_sha256=None,
        ),
    )
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison([rehashed_bad_order, cand_A[1]], base_A, sup_A, enrolled_roster=roster_A), "Baudit #3")
    baudit_attacks_rejected += 1

    for bad_slots, bad_top1, label in (
        ((-1, 0, 1, 2, 3, 4, 5, 6, 7, 8), -1, "negative -1"),
        ((10, 0, 1, 2, 3, 4, 5, 6, 7, 8), 10, "oob 10"),
        ((1, 1, 2, 3, 4, 5, 6, 7, 8, 9), 1, "dup 1"),
        ((1, 2, 3, 4, 5, 6, 7, 8, 9), 1, "len 9"),
    ):
        neg_pred = ModelPoolPrediction(
            schema_version=cand_A[0].schema_version, model_id=cand_A[0].model_id,
            target_id=cand_A[0].target_id, family_id=cand_A[0].family_id,
            partition=cand_A[0].partition, release_date=cand_A[0].release_date,
            pool_manifest_sha256=cand_A[0].pool_manifest_sha256, slot_ids=cand_A[0].slot_ids,
            slot_coords_sha256=cand_A[0].slot_coords_sha256,
            native_ranking_scores=cand_A[0].native_ranking_scores, scores=cand_A[0].scores,
            ranked_slot_ids=bad_slots, top1_slot_id=bad_top1,
            scoring_timepoint=cand_A[0].scoring_timepoint,
            slot_delivery_event_ids=cand_A[0].slot_delivery_event_ids,
            arm_slot_status_overrides=None, source_model_sha256=None,
            prediction_sha256=cand_A[0].prediction_sha256,
        )
        _check_raises(TrackB1IntegrityError, lambda np_p=neg_pred: evaluate_model_comparison([np_p, cand_A[1]], base_A, sup_A, enrolled_roster=roster_A), f"Baudit #4 {label}")
        baudit_attacks_rejected += 1

    pools_dev_2, sup_dev_2, _ = _make_synthetic_dataset(partition="DEV", n_families=2, targets_per_family=[1, 1], seed=712)
    cand_dev_2 = [_make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, p, 1) for p in pools_dev_2]
    base_dev_2 = [_make_unlinked_synthetic_prediction_for_slot("B0_native", p, 0) for p in pools_dev_2]
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison(cand_dev_2, base_dev_2, sup_dev_2, enrolled_roster=roster_A), "Baudit #5")
    baudit_attacks_rejected += 1

    bundle_good = build_prediction_bundle(model_id=PRIMARY_MODEL_ID, enrolled_roster=roster_A, predictions=cand_A)
    bundle_bad_sha = ModelPredictionBundle(
        schema_version=bundle_good.schema_version, model_id=bundle_good.model_id,
        partition=bundle_good.partition, scoring_timepoint=bundle_good.scoring_timepoint,
        roster_sha256=bundle_good.roster_sha256, predictions=bundle_good.predictions,
        predictions_sha256="d" * 64,
    )
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison(bundle_bad_sha, base_A, sup_A, enrolled_roster=roster_A), "Baudit #6")
    baudit_attacks_rejected += 1

    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison(cand_A, base_A, empty_sup, enrolled_roster=empty_roster), "Baudit #7a")
    _check_raises(TrackB1IntegrityError, lambda: evaluate_model_comparison([], [], sup_A, enrolled_roster=roster_A), "Baudit #7b")
    baudit_attacks_rejected += 2

    # Baudit #8: Second unblinding exposure (`exposure_count=2`) via ExposureReceipt on TEST -> TrackB1LeakageError!
    b0_bundle_A = build_prediction_bundle(model_id="B0_native", enrolled_roster=roster_A, predictions=base_A)
    exp_count_2 = build_exposure_receipt(
        enrolled_roster=roster_A,
        supervision_table_sha256=sup_A.table_sha256,
        frozen_arm_predictions_sha256={
            f"{TIMEPOINT_RAW}:{PRIMARY_MODEL_ID}": bundle_good.predictions_sha256,
            f"{TIMEPOINT_RAW}:B0_native": b0_bundle_A.predictions_sha256,
        },
        exposure_count=2,
        ledger_entry_id="illegal_second_unblind",
    )
    _check_raises(
        TrackB1LeakageError,
        lambda: evaluate_model_comparison(bundle_good, b0_bundle_A, sup_A, enrolled_roster=roster_A, exposure_receipt=exp_count_2),
        "Baudit #8: exposure_count=2 on TEST must fail closed with TrackB1LeakageError",
    )
    baudit_attacks_rejected += 1

    # =========================================================================
    # PART C: B1.V3-1 `Bcheck.py` Confirmatory 6-Precondition Regressions!
    # =========================================================================
    dev_p6, dev_s6, dev_r6 = _make_synthetic_dataset(partition="DEV", n_families=6, targets_per_family=[1] * 6, seed=740)
    dev_fts6 = [extract_features_for_pool(p) for p in dev_p6]
    m45 = fit_final_locked_b1_45(dev_p6, dev_fts6, dev_s6, enrolled_roster=dev_r6, inner_n_folds=3, inner_seed=741)

    bcheck_cases_verified = 0

    # Bcheck #1: G=5 with locked alpha=0.05 -> caller passing alpha=0.10 MUST raise ValueError!
    p5, s5, r5_005 = _make_synthetic_dataset(partition="TEST", n_families=5, targets_per_family=[1] * 5, seed=750, alpha=0.05)
    pkt5_005 = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6, dev_sup=dev_s6, fitted_b1_45=m45, test_pools=p5, test_sup=s5, test_roster=r5_005,
        n_outer_folds=3, inner_n_folds=2,
    )
    _check(pkt5_005["precheck"].precheck_status == PRECHECK_STATUS_STOP, "G=5 precheck must be STOP_AT_ADAPTER")
    _check_raises(
        ValueError,
        lambda: evaluate_model_comparison(
            pkt5_005["b1_bundle"], pkt5_005["b0_bundle"], s5, enrolled_roster=r5_005, alpha=0.10
        ),
        "Bcheck #1a: Conflicting caller alpha=0.10 override on alpha=0.05 roster MUST raise ValueError!",
    )
    # Bcheck #1b: Even if a custom G=5 roster is built with alpha=0.10, min_m=5, G=5 CANNOT confirm!
    r5_010 = build_enrolled_roster(
        roster_id="g5_alpha_010", eval_mode=EVAL_MODE_TEST, pools=p5,
        expected_supervision_table_sha256=s5.table_sha256, alpha=0.10, min_m=5,
    )
    pkt5_010 = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6, dev_sup=dev_s6, fitted_b1_45=m45, test_pools=p5, test_sup=s5, test_roster=r5_010,
        n_outer_folds=3, inner_n_folds=2,
    )
    rep_g5_010 = evaluate_model_comparison(
        pkt5_010["b1_bundle"], pkt5_010["b0_bundle"], s5, enrolled_roster=r5_010,
        precheck_receipt=pkt5_010["precheck"], exposure_receipt=pkt5_010["exposure"],
        exchangeability_attestation=pkt5_010["exchangeability"], low_power_review_receipt=pkt5_010["low_power"],
        candidate_arm_provenance=pkt5_010["b1_prov"], baseline_arm_provenance=pkt5_010["b0_prov"],
        candidate_dev_refit_receipt=pkt5_010["dev_refit"],
    )
    _check(
        rep_g5_010.primary_pass_gate["sole_primary_pass"] is False
        and rep_g5_010.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
        "Bcheck #1b: G=5 MUST NEVER confirm even with alpha=0.10!",
    )
    bcheck_cases_verified += 2

    # Build a G=6 TEST dataset that genuinely passes statistically when ALL 6 preconditions are supplied
    p6, s6, r6_005 = _make_synthetic_dataset(partition="TEST", n_families=6, targets_per_family=[1] * 6, seed=760, alpha=0.05)
    pkt6 = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6, dev_sup=dev_s6, fitted_b1_45=m45, test_pools=p6, test_sup=s6, test_roster=r6_005,
        n_outer_folds=3, inner_n_folds=2, low_power_decision=LOW_POWER_DECISION_PROCEED,
    )

    # Full 6-precondition G=6 run -> PASSES cleanly & idempotent on offline replay!
    rep_g6_pass_1 = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"], blind_pools_for_baseline_recheck=p6,
    )
    rep_g6_pass_2 = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"], blind_pools_for_baseline_recheck=p6,
    )
    _check(
        rep_g6_pass_1.status == STATUS_RESOLVED
        and rep_g6_pass_1.primary_pass_gate["sole_primary_pass"] is True
        and rep_g6_pass_1.report_sha256 == rep_g6_pass_2.report_sha256,
        "Full 6-precondition G=6 must PASS and be idempotent on offline replay",
    )
    bcheck_cases_verified += 1

    # Bcheck #2: G=6 WITHOUT low_power_review_receipt -> sole_primary_pass=False!
    rep_no_lp = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=None,
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    _check(
        rep_no_lp.primary_pass_gate["sole_primary_pass"] is False
        and rep_no_lp.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS
        and "LOW_POWER_REVIEW_RECEIPT_MISSING" in rep_no_lp.preconditions_audit["unmet_preconditions"],
        "Bcheck #2a: G=6 without low_power_review_receipt cannot confirm!",
    )

    # Bcheck #2b: G=6 with DOWNGRADE_DESCRIPTIVE -> sole_primary_pass=False!
    lp_downgrade = build_low_power_review_receipt(
        enrolled_roster=r6_005, decision=LOW_POWER_DECISION_DOWNGRADE, rationale="Downgraded pre-test"
    )
    rep_lp_down = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=lp_downgrade,
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    _check(
        rep_lp_down.primary_pass_gate["sole_primary_pass"] is False
        and rep_lp_down.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
        "Bcheck #2b: DOWNGRADE_DESCRIPTIVE cannot confirm!",
    )
    bcheck_cases_verified += 2

    # Bcheck #3: Missing exposure_receipt (NEVER defaults to 1!) -> sole_primary_pass=False!
    rep_no_exp = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=None,
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    _check(
        rep_no_exp.exposure_count is None
        and rep_no_exp.primary_pass_gate["sole_primary_pass"] is False
        and rep_no_exp.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
        "Bcheck #3: Missing exposure_receipt must NOT default exposure_count=1 and cannot confirm!",
    )
    bcheck_cases_verified += 1

    # Bcheck #4: Missing exchangeability_attestation (NEVER defaults to True!) AND valid=False -> cannot confirm!
    rep_no_exch = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=None, low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    exch_false = build_exchangeability_attestation(
        enrolled_roster=r6_005, valid=False, registry_disjointness_verified=True,
        composite_nonpositive_null_justified=True, model_premise="FAILED_SYMMETRY_CHECK",
        attestor_id="stage0_neg",
    )
    rep_exch_false = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=exch_false, low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    _check(
        rep_no_exch.primary_pass_gate["sole_primary_pass"] is False
        and rep_no_exch.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS
        and rep_exch_false.primary_pass_gate["sole_primary_pass"] is False
        and rep_exch_false.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
        "Bcheck #4: Missing or valid=False exchangeability_attestation cannot confirm!",
    )
    bcheck_cases_verified += 2

    # Bcheck #5: Missing precheck_receipt -> cannot confirm!
    rep_no_pre = evaluate_model_comparison(
        pkt6["b1_bundle"], pkt6["b0_bundle"], s6, enrolled_roster=r6_005,
        precheck_receipt=None, exposure_receipt=pkt6["exposure"],
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=pkt6["b1_prov"], baseline_arm_provenance=pkt6["b0_prov"],
        candidate_dev_refit_receipt=pkt6["dev_refit"],
    )
    _check(
        rep_no_pre.primary_pass_gate["sole_primary_pass"] is False
        and rep_no_pre.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS,
        "Bcheck #5: Missing precheck_receipt cannot confirm!",
    )
    bcheck_cases_verified += 1

    # Bcheck #6: Unlinked arbitrary synthetic score injections CANNOT confirm!
    unlinked_b1 = build_prediction_bundle(
        model_id=PRIMARY_MODEL_ID, enrolled_roster=r6_005,
        predictions=[_make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, p, 1) for p in p6],
    )
    unlinked_b0 = build_prediction_bundle(
        model_id="B0_native", enrolled_roster=r6_005,
        predictions=[_make_unlinked_synthetic_prediction_for_slot("B0_native", p, 0) for p in p6],
    )
    unlinked_exp = build_exposure_receipt(
        enrolled_roster=r6_005, supervision_table_sha256=s6.table_sha256,
        frozen_arm_predictions_sha256={
            f"{TIMEPOINT_RAW}:{PRIMARY_MODEL_ID}": unlinked_b1.predictions_sha256,
            f"{TIMEPOINT_RAW}:B0_native": unlinked_b0.predictions_sha256,
        },
        exposure_count=1, ledger_entry_id="unlinked_attack_test",
    )
    rep_unlinked = evaluate_model_comparison(
        unlinked_b1, unlinked_b0, s6, enrolled_roster=r6_005,
        precheck_receipt=pkt6["precheck"], exposure_receipt=unlinked_exp,
        exchangeability_attestation=pkt6["exchangeability"], low_power_review_receipt=pkt6["low_power"],
        candidate_arm_provenance=None, baseline_arm_provenance=None, candidate_dev_refit_receipt=None,
    )
    _check(
        rep_unlinked.primary_pass_gate["sole_primary_pass"] is False
        and rep_unlinked.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS
        and rep_unlinked.preconditions_audit["arm_provenance_ok"] is False,
        "Bcheck #6: Unlinked arbitrary synthetic scores MUST NOT unlock confirmatory PASS!",
    )
    bcheck_cases_verified += 1

    # Bcheck #7: Changing alpha (`0.05` vs `0.10`) ALWAYS changes enrolled_roster_sha256 AND report_sha256!
    r6_010 = build_enrolled_roster(
        roster_id=r6_005.roster_id, eval_mode=EVAL_MODE_TEST, pools=p6,
        expected_supervision_table_sha256=s6.table_sha256, alpha=0.10,
    )
    _check(r6_005.roster_sha256 != r6_010.roster_sha256, "alpha 0.05 vs 0.10 must change roster SHA")
    rep_a005 = evaluate_model_comparison(
        pkt6["b1_bundle"].predictions, pkt6["b0_bundle"].predictions, s6, enrolled_roster=r6_005
    )
    rep_a010 = evaluate_model_comparison(
        pkt6["b1_bundle"].predictions, pkt6["b0_bundle"].predictions, s6, enrolled_roster=r6_010
    )
    _check(
        rep_a005.report_sha256 != rep_a010.report_sha256
        and rep_a005.deterministic_payload["locked_protocol"]["alpha_exact"] == "1/20"
        and rep_a010.deterministic_payload["locked_protocol"]["alpha_exact"] == "1/10",
        "Bcheck #7: alpha 0.05 vs 0.10 MUST produce different report_sha256 and deterministic_payload!",
    )
    bcheck_cases_verified += 1

    # Bcheck #8: G=10 standard power regime (> 9) passes WITHOUT low_power_review_receipt!
    p10, s10, r10 = _make_synthetic_dataset(partition="TEST", n_families=10, targets_per_family=[1] * 10, seed=770, alpha=0.05)
    pkt10 = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6, dev_sup=dev_s6, fitted_b1_45=m45, test_pools=p10, test_sup=s10, test_roster=r10,
        n_outer_folds=3, inner_n_folds=2, low_power_decision=None,
    )
    rep_g10_pass = evaluate_model_comparison(
        pkt10["b1_bundle"], pkt10["b0_bundle"], s10, enrolled_roster=r10,
        precheck_receipt=pkt10["precheck"], exposure_receipt=pkt10["exposure"],
        exchangeability_attestation=pkt10["exchangeability"], low_power_review_receipt=None,
        candidate_arm_provenance=pkt10["b1_prov"], baseline_arm_provenance=pkt10["b0_prov"],
        candidate_dev_refit_receipt=pkt10["dev_refit"],
    )
    _check(
        rep_g10_pass.status == STATUS_RESOLVED
        and rep_g10_pass.primary_pass_gate["sole_primary_pass"] is True,
        "Bcheck #8: G=10 (> 9) with all required receipts passes without low-power review receipt",
    )
    bcheck_cases_verified += 1

    # =========================================================================
    # PART D: Shared `?` Cancellation Strict Provenance + 7-Family Post-Unblind m_wc=4
    # =========================================================================
    pools_7, _, _ = _make_synthetic_dataset(partition="TEST", n_families=7, targets_per_family=[1] * 7, seed=701)
    sup_entries = []
    cand_preds_7 = []
    base_preds_7 = []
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
            c_s, b_s = 2, 2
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
            slots = [(STATUS_DELIVERED, 0.5, STATUS_DELIVERED, 0.5)] * 10
            c_s, b_s = 1, 0
        sup_entries.append((pool, slots))
        cand_preds_7.append(_make_unlinked_synthetic_prediction_for_slot(PRIMARY_MODEL_ID, pool, c_s))
        base_preds_7.append(_make_unlinked_synthetic_prediction_for_slot("B0_native", pool, b_s))

    sup_7 = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=sup_entries), expected_partition="TEST"
    )
    roster_7 = build_enrolled_roster(
        roster_id="test_roster_7fam", eval_mode=EVAL_MODE_TEST, pools=pools_7,
        expected_supervision_table_sha256=sup_7.table_sha256,
    )
    rep_7 = evaluate_model_comparison(
        build_prediction_bundle(model_id=PRIMARY_MODEL_ID, enrolled_roster=roster_7, predictions=cand_preds_7),
        build_prediction_bundle(model_id="B0_native", enrolled_roster=roster_7, predictions=base_preds_7),
        sup_7, enrolled_roster=roster_7, timepoint=TIMEPOINT_RAW,
    )
    _check(rep_7.G_planned_families == 7 and rep_7.n_shared_unknown_slot_cancellations == 1, "Shared RAW ? cancel")
    _check(rep_7.delta_utility_L_exact == "9/35" and rep_7.delta_utility_H_exact == "2/5", "Exact [9/35, 2/5]")
    _check(
        rep_7.sign_flip_envelope.status == STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND
        and rep_7.sign_flip_envelope.m_at_worst_case == 4
        and rep_7.status == STATUS_DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS
        and rep_7.primary_pass_gate["sole_primary_pass"] is False,
        "Unlinked 7-fam preserves exact envelope INSUFFICIENT_RESOLUTION while flagging UNMET_PRECONDITIONS",
    )

    # Full-precondition 7-fam where 3 families are tied -> report.status == INSUFFICIENT_RESOLUTION_POST_UNBLIND!
    p7_real, _, _ = _make_synthetic_dataset(partition="TEST", n_families=7, targets_per_family=[1] * 7, seed=780)
    sup7_real_entries = []
    for i, pool in enumerate(p7_real):
        if i < 4:
            sl = [(STATUS_DELIVERED, 0.2, None, None)] + [(STATUS_DELIVERED, 0.85, None, None)] * 5 + [(STATUS_DELIVERED, 0.3, None, None)] * 4
        else:
            sl = [(STATUS_DELIVERED, 0.5, None, None)] * 10  # Tied -> delta = 0
        sup7_real_entries.append((pool, sl))
    sup7_real = load_supervision_table_strict(
        _assemble_raw_supervision_table(partition="TEST", target_entries=sup7_real_entries), expected_partition="TEST"
    )
    r7_real = build_enrolled_roster(
        roster_id="test_roster_7fam_real_post_unblind", eval_mode=EVAL_MODE_TEST, pools=p7_real,
        expected_supervision_table_sha256=sup7_real.table_sha256,
    )
    pkt7_real = _build_complete_confirmatory_receipts(
        dev_roster=dev_r6, dev_sup=dev_s6, fitted_b1_45=m45, test_pools=p7_real, test_sup=sup7_real, test_roster=r7_real,
        n_outer_folds=3, inner_n_folds=2, low_power_decision=LOW_POWER_DECISION_PROCEED,
    )
    rep_7_post = evaluate_model_comparison(
        pkt7_real["b1_bundle"], pkt7_real["b0_bundle"], sup7_real, enrolled_roster=r7_real,
        precheck_receipt=pkt7_real["precheck"], exposure_receipt=pkt7_real["exposure"],
        exchangeability_attestation=pkt7_real["exchangeability"], low_power_review_receipt=pkt7_real["low_power"],
        candidate_arm_provenance=pkt7_real["b1_prov"], baseline_arm_provenance=pkt7_real["b0_prov"],
        candidate_dev_refit_receipt=pkt7_real["dev_refit"],
    )
    _check(
        rep_7_post.status == STATUS_INSUFFICIENT_RESOLUTION_POST_UNBLIND
        and rep_7_post.sign_flip_envelope.m_at_worst_case <= 4
        and rep_7_post.primary_pass_gate["sole_primary_pass"] is False,
        f"Full-precondition 7-fam with m_wc<=4 must emit INSUFFICIENT_RESOLUTION_POST_UNBLIND; got {rep_7_post.status}",
    )

    # Independent post-processing (LOCALREL_V3) & single-side failure NEVER cancel `?`
    loc_cand_7 = [
        _make_unlinked_synthetic_prediction_for_slot(
            PRIMARY_MODEL_ID, pool, cand_preds_7[i].top1_slot_id, scoring_timepoint=TIMEPOINT_LOCALREL_V3
        )
        for i, pool in enumerate(pools_7)
    ]
    loc_base_7 = [
        _make_unlinked_synthetic_prediction_for_slot(
            "B0_native", pool, base_preds_7[i].top1_slot_id, scoring_timepoint=TIMEPOINT_LOCALREL_V3
        )
        for i, pool in enumerate(pools_7)
    ]
    rep_loc = evaluate_model_comparison(
        loc_cand_7, loc_base_7, sup_7, enrolled_roster=roster_7, timepoint=TIMEPOINT_LOCALREL_V3
    )
    _check(
        rep_loc.n_shared_unknown_slot_cancellations == 0
        and rep_loc.family_breakdown[3]["delta_L_exact"] == "-1/1"
        and rep_loc.family_breakdown[3]["delta_H_exact"] == "1/1",
        "Independent LOCALREL_V3 `?` must NOT cancel",
    )

    ov_fail = tuple(STATUS_UNDELIVERED_PHYSICAL_FAILURE if s == 2 else None for s in REQUIRED_SLOT_IDS)
    cand_7_sf = list(cand_preds_7)
    cand_7_sf[3] = _make_unlinked_synthetic_prediction_for_slot(
        PRIMARY_MODEL_ID, pools_7[3], 2, scoring_timepoint=TIMEPOINT_RAW,
        slot_delivery_event_ids=tuple(f"SINGLE_FAIL:{s}" for s in REQUIRED_SLOT_IDS),
        arm_slot_status_overrides=ov_fail,
    )
    rep_sf = evaluate_model_comparison(cand_7_sf, base_preds_7, sup_7, enrolled_roster=roster_7, timepoint=TIMEPOINT_RAW)
    _check(
        rep_sf.n_shared_unknown_slot_cancellations == 0
        and rep_sf.family_breakdown[3]["delta_L_exact"] == "-1/1"
        and rep_sf.family_breakdown[3]["delta_H_exact"] == "0/1",
        "Single-side failure (0.0 vs ?) must NOT cancel ([-1, 0])",
    )

    return {
        "bvec_exact_p_range": [env_bvec.p_two_sided_best_exact, env_bvec.p_two_sided_worst_exact],
        "n_interior_and_vertex_points_checked": n_interior_points_checked,
        "n_baudit_attacks_rejected": baudit_attacks_rejected,
        "n_bcheck_cases_verified": bcheck_cases_verified,
        "g6_alpha005_report_sha256": rep_a005.report_sha256,
        "g6_alpha010_report_sha256": rep_a010.report_sha256,
        "g7_post_unblind_status": rep_7_post.status,
        "joint_bounds_7_exact": [rep_7.delta_utility_L_exact, rep_7.delta_utility_H_exact],
    }


# ---------------------------------------------------------------------------
# Test 8: Static AST Audit (`0 ast.Assert`, `0` Banned Imports, `THIS_DIR`) & V3 Markdown Audit
# ---------------------------------------------------------------------------


def _audit_markdown_tables(md_path: Path) -> Dict[str, Any]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    table_count = 0
    mismatches: List[str] = []
    in_table = False
    expected_cols = 0

    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            unescaped_pipes = 0
            for idx, ch in enumerate(stripped):
                if ch == "|" and (idx == 0 or stripped[idx - 1] != "\\"):
                    unescaped_pipes += 1
            n_cols = unescaped_pipes - 1
            if not in_table:
                in_table = True
                table_count += 1
                expected_cols = n_cols
            else:
                if n_cols != expected_cols:
                    mismatches.append(
                        f"Line {lineno}: expected {expected_cols} cols, got {n_cols}: {stripped[:80]}"
                    )
        else:
            in_table = False
            expected_cols = 0

    return {"tables_audited": table_count, "mismatches": mismatches}


def test_8_ast_imports_and_markdown_audit() -> Dict[str, Any]:
    v3_py_files = [
        "trackb1_contract_v3.py",
        "trackb1_adapter_v3.py",
        "trackb1_features_v3.py",
        "trackb1_reranker_v3.py",
        "trackb1_eval_v3.py",
        "test_trackb1_stage0_gate0_v3.py",
    ]
    banned_imports = {
        "contracts",
        "io_adapters",
        "cli",
        "models",
        "rfm_v3_provider",
        "phase1b_ranking",
        "protenix",
        "torch",
        "cuda",
        "cupy",
        "urllib",
        "requests",
        "http",
        "socket",
        "aiohttp",
        "httpx",
        "trackb1_contract_v1",
        "trackb1_adapter_v1",
        "trackb1_features_v1",
        "trackb1_reranker_v1",
        "trackb1_eval_v1",
        "trackb1_contract_v2",
        "trackb1_adapter_v2",
        "trackb1_features_v2",
        "trackb1_reranker_v2",
        "trackb1_eval_v2",
    }

    assert_counts: Dict[str, int] = {}
    root_dir = Path(THIS_DIR)
    for fname in v3_py_files:
        fpath = root_dir / fname
        _check(fpath.is_file(), f"Missing expected V3 file: {fpath}")
        src = fpath.read_text(encoding="utf-8")
        _check("THIS_DIR" in src and "sys.path.insert" in src, f"Missing THIS_DIR sys.path setup in {fname}")
        tree = ast.parse(src, filename=str(fpath))
        n_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        assert_counts[fname] = n_asserts
        _check(n_asserts == 0, f"Found {n_asserts} ast.Assert nodes in {fname}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    _check(root not in banned_imports, f"Banned import `{alias.name}` in {fname}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    _check(root not in banned_imports, f"Banned from-import `{node.module}` in {fname}")

    _check(len(FEATURE_NAMES_45) == 45, f"Expected 45 features, got {len(FEATURE_NAMES_45)}")
    _check(all(not n.startswith("rfm2d_") for n in FEATURE_NAMES_45), "RFM2D features excluded")

    md_path = root_dir / "PHASE7_TRACKB1_PRELOCK_DRAFT_V3.md"
    _check(md_path.is_file(), f"Missing V3 spec: {md_path}")
    md_text = md_path.read_text(encoding="utf-8")
    md_audit = _audit_markdown_tables(md_path)
    _check(len(md_audit["mismatches"]) == 0, f"Markdown table mismatches: {md_audit['mismatches']}")
    _check(md_audit["tables_audited"] >= 6, f"Expected >= 6 tables audited, got {md_audit['tables_audited']}")
    _check("strictly monotone non-increasing" not in md_text.lower(), "Forbidden wording check")
    for token in (
        "STOP_AT_ADAPTER",
        "INFEASIBLE_NESTED_CV_FIT_LT_2_FAMILIES",
        "DIAGNOSTIC_ONLY_UNMET_PRECONDITIONS",
        "INSUFFICIENT_RESOLUTION_POST_UNBLIND",
        "CONSERVATIVE_OUTER_BOUND",
        "PROCEED_CONFIRMATORY",
        "DOWNGRADE_DESCRIPTIVE",
        "AttestedFailureRecord",
        "ATTESTED_POOL_GEN_FAILURE",
        "ATTESTED_UNDELIVERED_FAILURE",
        "ATTESTED_INFRA_UNKNOWN",
        "G_fit_active",
        "G_dev_enrolled",
        "m_endpoint_actual",
        "18/80",
        "FIXED_POINT_SCALE = 10**12",
        "MAX_EXACT_SIGNFLIP_M = 36",
    ):
        _check(token in md_text, f"Missing required V3 normative token `{token}` in V3 spec")

    return {
        "files_scanned": v3_py_files,
        "assert_counts": assert_counts,
        "total_ast_asserts": sum(assert_counts.values()),
        "markdown_tables_audited": md_audit["tables_audited"],
        "markdown_table_mismatches": 0,
    }


# ---------------------------------------------------------------------------
# End-to-End Deterministic Payload & Test 9 (Strict `-I -B`, Optional `--include-non-isolated-hashseed`)
# ---------------------------------------------------------------------------


def run_deterministic_gate0_payload() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t1 = test_1_exact_weighting_and_b1_v3_2_nested_cv_feasibility()
    t2_det, t2_os_telemetry = test_2_blind_isolation_and_nobody_kernel_eacces()
    t3 = test_3_oof_mutation_invariance()
    t4 = test_4_prefix_s1_precheck_and_b1_v3_3_attested_failures()
    t5 = test_5_contract_violations_and_b1_1_training_hardening()
    t6 = test_6_copy_permutation_invariance_and_tiebreak()
    t7 = test_7_bvec_baudit_bcheck_and_shared_unknown()
    t8 = test_8_ast_imports_and_markdown_audit()

    # Full end-to-end anonymous synthetic DEV (6 families) -> TEST (6 families) with ALL 6 receipts!
    dev_pools, dev_sup, dev_roster = _make_synthetic_dataset(
        partition="DEV", n_families=6, targets_per_family=[2, 1, 2, 1, 2, 1], seed=901, roster_id="e2e_dev_v3"
    )
    test_pools, test_sup, test_roster = _make_synthetic_dataset(
        partition="TEST", n_families=6, targets_per_family=[1, 2, 1, 2, 1, 1], seed=902, roster_id="e2e_test_v3"
    )
    bound_dev = bind_pools_and_supervision_strict(dev_pools, dev_sup, enrolled_roster=dev_roster)
    dev_fts = [extract_features_for_pool(p) for p, _ in bound_dev]

    cv_dev = run_outer_nested_cv(
        dev_pools, dev_fts, dev_sup, enrolled_roster=dev_roster,
        n_outer_folds=3, inner_n_folds=3, outer_seed=910, inner_seed=911,
    )
    dev_eval = evaluate_full_trackb1_suite(
        cv_dev.oof_bundles_by_model, dev_sup, enrolled_roster=dev_roster
    )
    _check(
        dev_eval["primary_endpoint"].eval_mode == EVAL_MODE_DEV
        and dev_eval["primary_endpoint"].confirmatory_test_claim_allowed is False
        and dev_eval["primary_endpoint"].primary_pass_gate["sole_primary_pass"] is False,
        "DEV evaluation must NEVER claim confirmatory TEST pass",
    )

    fitted_b1_45 = fit_final_locked_b1_45(
        dev_pools, dev_fts, dev_sup, enrolled_roster=dev_roster, inner_n_folds=3, inner_seed=920
    )
    fitted_all = {
        "B1_19": fit_linear_bt_with_inner_cv(
            dev_fts, [dev_sup.targets[ft.target_id] for ft in dev_fts],
            enrolled_roster=dev_roster, blind_pools=dev_pools, supervision_table=dev_sup,
            allow_roster_family_subset=False, model_id="B1_19", inner_n_folds=3, inner_seed=920,
        ),
        "B1_33": fit_linear_bt_with_inner_cv(
            dev_fts, [dev_sup.targets[ft.target_id] for ft in dev_fts],
            enrolled_roster=dev_roster, blind_pools=dev_pools, supervision_table=dev_sup,
            allow_roster_family_subset=False, model_id="B1_33", inner_n_folds=3, inner_seed=920,
        ),
        PRIMARY_MODEL_ID: fitted_b1_45,
    }

    test_bundles: Dict[str, ModelPredictionBundle] = {}
    arm_provs: Dict[str, Any] = {}
    dev_refits: Dict[str, Any] = {}
    for mid in ("B0_native", "B0_phys"):
        b, pr = build_baseline_arm_provenance(
            model_id=mid, blind_pools=test_pools, enrolled_roster=test_roster, scoring_timepoint=TIMEPOINT_RAW
        )
        test_bundles[mid] = b
        arm_provs[mid] = pr
    for mid in ("B1_19", "B1_33", PRIMARY_MODEL_ID):
        fm = fitted_all[mid]
        _check(fm.dev_refit_receipt is not None, f"{mid} must have DevRefitReceipt")
        b, pr = build_learned_arm_provenance(
            fitted_model=fm, dev_refit_receipt=fm.dev_refit_receipt,  # type: ignore[arg-type]
            blind_pools=test_pools, enrolled_roster=test_roster, scoring_timepoint=TIMEPOINT_RAW,
        )
        test_bundles[mid] = b
        arm_provs[mid] = pr
        dev_refits[mid] = fm.dev_refit_receipt

    loc_b1, loc_b1_prov = build_learned_arm_provenance(
        fitted_model=fitted_b1_45, dev_refit_receipt=fitted_b1_45.dev_refit_receipt,  # type: ignore[arg-type]
        blind_pools=test_pools, enrolled_roster=test_roster, scoring_timepoint=TIMEPOINT_LOCALREL_V3,
    )
    loc_b0, loc_b0_prov = build_baseline_arm_provenance(
        model_id="B0_native", blind_pools=test_pools, enrolled_roster=test_roster, scoring_timepoint=TIMEPOINT_LOCALREL_V3
    )
    loc_bundles = {PRIMARY_MODEL_ID: loc_b1, "B0_native": loc_b0}
    loc_provs = {PRIMARY_MODEL_ID: loc_b1_prov, "B0_native": loc_b0_prov}

    precheck_e2e = run_adapter_precheck(
        test_roster=test_roster, test_pools=test_pools, dev_roster=dev_roster, dev_supervision_table=dev_sup,
        n_outer_folds=3, inner_n_folds=3, outer_seed=910, inner_seed=911, final_refit_inner_n_folds=3, final_refit_inner_seed=920,
    )
    frozen_arm_map = {f"{TIMEPOINT_RAW}:{mid}": test_bundles[mid].predictions_sha256 for mid in test_bundles}
    frozen_arm_map[f"{TIMEPOINT_LOCALREL_V3}:{PRIMARY_MODEL_ID}"] = loc_b1.predictions_sha256
    frozen_arm_map[f"{TIMEPOINT_LOCALREL_V3}:B0_native"] = loc_b0.predictions_sha256

    exposure_e2e = build_exposure_receipt(
        enrolled_roster=test_roster, supervision_table_sha256=test_sup.table_sha256,
        frozen_arm_predictions_sha256=frozen_arm_map, exposure_count=1, ledger_entry_id="e2e_v3_single_shot",
    )
    exch_e2e = build_exchangeability_attestation(
        enrolled_roster=test_roster, valid=True, registry_disjointness_verified=True,
        composite_nonpositive_null_justified=True,
        model_premise="SYMMETRIC_INDEPENDENT_FAMILY_BLOCKS_COMPOSITE_NONPOSITIVE_NULL_H0_LE_0",
        attestor_id="e2e_v3_attestor",
    )
    lp_e2e = build_low_power_review_receipt(
        enrolled_roster=test_roster, decision=LOW_POWER_DECISION_PROCEED,
        rationale="Pre-unblinding E2E Stage-0 synthetic G=6 proceed record.", recorded_pre_unblinding=True,
    )

    test_eval = evaluate_full_trackb1_suite(
        test_bundles,
        test_sup,
        enrolled_roster=test_roster,
        precheck_receipt=precheck_e2e,
        exposure_receipt=exposure_e2e,
        exchangeability_attestation=exch_e2e,
        low_power_review_receipt=lp_e2e,
        arm_provenance_by_model=arm_provs,
        dev_refit_receipts_by_model=dev_refits,
        blind_pools_for_baseline_recheck=test_pools,
        localrel_predictions_by_model=loc_bundles,
        localrel_arm_provenance_by_model=loc_provs,
    )
    prim_test = test_eval["primary_endpoint"]
    _check(prim_test.is_primary_comparison is True and prim_test.eval_mode == EVAL_MODE_TEST, "TEST primary")
    _check(prim_test.G_planned_families == 6 and prim_test.status == STATUS_RESOLVED, "TEST G == 6 RESOLVED")
    _check(
        prim_test.delta_utility_point is not None and prim_test.delta_utility_point > 0.0,
        f"Expected positive synthetic gain on TEST, got {prim_test.delta_utility_point}",
    )
    _check(
        prim_test.primary_pass_gate["sole_primary_pass"] is True,
        f"Expected synthetic TEST sole_primary_pass=True; gate={prim_test.primary_pass_gate}",
    )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "registry_id": DEFAULT_REGISTRY_ID,
        "base_checkpoint_sha256": BASE_CHECKPOINT_SHA256,
        "primary_model_id": PRIMARY_MODEL_ID,
        "n_features_45": len(FEATURE_NAMES_45),
        "l2_grid": list(L2_REG_GRID),
        "tests": {
            "test_1_weighting_and_b1_v3_2_nested_cv": t1,
            "test_2_blind_isolation_and_firewall": t2_det,
            "test_3_oof_mutation": t3,
            "test_4_prefix_s1_precheck_and_attested_failures": t4,
            "test_5_contracts_and_b1_1_training": t5,
            "test_6_copy_invariance_tiebreak": t6,
            "test_7_bvec_baudit_bcheck_and_shared_unknown": t7,
            "test_8_ast_and_markdown_audit": t8,
        },
        "e2e_synthetic": {
            "dev_cv_sha256": cv_dev.cv_result_sha256,
            "dev_primary_report_sha256": dev_eval["primary_endpoint"].report_sha256,
            "dev_primary_delta_exact": dev_eval["primary_endpoint"].delta_utility_L_exact,
            "final_b1_45_model_sha256": fitted_b1_45.model_sha256,
            "test_primary_report_sha256": prim_test.report_sha256,
            "test_primary_delta_exact": prim_test.delta_utility_L_exact,
            "test_primary_p_two_exact": prim_test.sign_flip_envelope.p_two_sided_worst_exact,
            "test_sole_primary_pass": prim_test.primary_pass_gate["sole_primary_pass"],
            "test_localrel_report_sha256": test_eval["secondary_localrel_v3_decomposition"].report_sha256,
        },
    }
    return payload, t2_os_telemetry


def _spawn_cold_start_worker(*, isolated: bool, hash_seed: Optional[str]) -> subprocess.Popen[str]:
    script_path = str(Path(__file__).resolve())
    cmd = [sys.executable]
    if isolated:
        cmd.append("-I")
    cmd.append("-B")
    if not __debug__:
        cmd.append("-O")
    cmd.extend([script_path, "--worker-dump-json"])

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    else:
        env.pop("PYTHONHASHSEED", None)

    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        close_fds=True,
    )


def _collect_cold_start_worker(proc: subprocess.Popen[str], label: str) -> Dict[str, Any]:
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise Gate0Failure(
            f"Cold-start worker `{label}` failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )
    return json.loads(stdout)


def test_9_cold_start_isolated_verification(*, include_non_isolated_hashseed: bool = False) -> Dict[str, Any]:
    """Strict `-I -B` (+ `-O` when optimized) cold-start verification; optional non-`-I` hashseed flag."""
    p_iso_1 = _spawn_cold_start_worker(isolated=True, hash_seed=None)
    p_iso_2 = _spawn_cold_start_worker(isolated=True, hash_seed=None)
    iso_1 = _collect_cold_start_worker(p_iso_1, "iso_1")
    iso_2 = _collect_cold_start_worker(p_iso_2, "iso_2")

    expected_opt = 0 if __debug__ else 1
    for tag, run in (("iso_1", iso_1), ("iso_2", iso_2)):
        fl = run["operational_metadata"]["sys_flags"]
        _check(fl["isolated"] == 1 and fl["dont_write_bytecode"] == 1, f"{tag} must run under -I -B")
        _check(fl["optimize"] == expected_opt, f"{tag} optimize flag mismatch")

    shas = [iso_1["deterministic_payload_sha256"], iso_2["deterministic_payload_sha256"]]
    _check(len(set(shas)) == 1, f"Isolated cold-start SHA mismatch: {shas}")
    _check(iso_1["deterministic_payload"] == iso_2["deterministic_payload"], "Isolated payload dicts differ")
    pids = {iso_1["operational_metadata"]["pid"], iso_2["operational_metadata"]["pid"]}
    _check(len(pids) == 2, f"Expected 2 distinct isolated worker PIDs; got {pids}")

    result: Dict[str, Any] = {
        "strict_isolated_discipline": True,
        "isolated_pair": {
            "runs": 2,
            "run1_pid": iso_1["operational_metadata"]["pid"],
            "run2_pid": iso_2["operational_metadata"]["pid"],
            "run1_sys_flags": iso_1["operational_metadata"]["sys_flags"],
            "run2_sys_flags": iso_2["operational_metadata"]["sys_flags"],
            "sha256": iso_1["deterministic_payload_sha256"],
        },
        "non_isolated_hashseed_pair": None,
        "deterministic_payload_sha256": shas[0],
        "bit_exact_match": True,
    }

    if include_non_isolated_hashseed:
        p_hs_11 = _spawn_cold_start_worker(isolated=False, hash_seed="11")
        p_hs_73 = _spawn_cold_start_worker(isolated=False, hash_seed="73")
        hs_11 = _collect_cold_start_worker(p_hs_11, "hs_11")
        hs_73 = _collect_cold_start_worker(p_hs_73, "hs_73")
        for tag, run, expected_seed in (("hs_11", hs_11, "11"), ("hs_73", hs_73, "73")):
            fl = run["operational_metadata"]["sys_flags"]
            _check(fl["isolated"] == 0 and fl["ignore_environment"] == 0, f"{tag} must honor PYTHONHASHSEED")
            _check(fl["dont_write_bytecode"] == 1 and fl["optimize"] == expected_opt, f"{tag} flags")
            _check(run["operational_metadata"]["python_hash_seed"] == expected_seed, f"{tag} seed check")
        _check(
            hs_11["deterministic_payload_sha256"] == shas[0]
            and hs_73["deterministic_payload_sha256"] == shas[0]
            and hs_11["deterministic_payload"] == iso_1["deterministic_payload"]
            and hs_73["deterministic_payload"] == iso_1["deterministic_payload"],
            "Optional PYTHONHASHSEED pair SHA mismatch",
        )
        result["non_isolated_hashseed_pair"] = {
            "hash_seeds_tested": ["11", "73"],
            "run11_pid": hs_11["operational_metadata"]["pid"],
            "run73_pid": hs_73["operational_metadata"]["pid"],
            "run11_sys_flags": hs_11["operational_metadata"]["sys_flags"],
            "run73_sys_flags": hs_73["operational_metadata"]["sys_flags"],
            "sha256": hs_11["deterministic_payload_sha256"],
        }

    return result


def _probe_eacces_open(path: Path, mode: str) -> Tuple[bool, Optional[int]]:
    try:
        with open(path, mode):
            return False, None
    except PermissionError as exc:
        return (exc.errno == errno.EACCES), exc.errno


def _probe_eacces_listdir(path: Path) -> Tuple[bool, Optional[int]]:
    try:
        os.listdir(path)
        return False, None
    except PermissionError as exc:
        return (exc.errno == errno.EACCES), exc.errno


def _run_blind_score_worker_cli(
    blind_dir: Path,
    *,
    probe_vault_dir: Path,
    probe_vault_file: Path,
    expect_vault_eacces: bool,
) -> int:
    """Isolated unprivileged child CLI: verifies kernel EACCES and scores ONLY blind_dir."""
    euid = os.geteuid()
    egid = os.getegid()
    groups = list(os.getgroups())

    bp_eacces, bp_errno = _probe_eacces_open(blind_dir / "blind_pools.json", "ab")
    fm_eacces, fm_errno = _probe_eacces_open(blind_dir / "frozen_model.json", "ab")

    vault_dir_eacces: Optional[bool] = None
    vault_dir_errno: Optional[int] = None
    vault_file_eacces: Optional[bool] = None
    vault_file_errno: Optional[int] = None
    blind_create_eacces: Optional[bool] = None
    blind_create_errno: Optional[int] = None

    if expect_vault_eacces:
        vault_dir_eacces, vault_dir_errno = _probe_eacces_listdir(probe_vault_dir)
        vault_file_eacces, vault_file_errno = _probe_eacces_open(probe_vault_file, "rb")
        blind_create_eacces, blind_create_errno = _probe_eacces_open(
            blind_dir / "unauthorized_write.tmp", "wb"
        )
        if not (vault_dir_eacces and vault_file_eacces and blind_create_eacces and bp_eacces and fm_eacces):
            raise Gate0Failure(
                f"Kernel EACCES security probe failed under uid={euid}, gid={egid}: "
                f"vault_dir={vault_dir_eacces}({vault_dir_errno}), "
                f"vault_file={vault_file_eacces}({vault_file_errno}), "
                f"blind_create={blind_create_eacces}({blind_create_errno}), "
                f"bp_write={bp_eacces}({bp_errno}), fm_write={fm_eacces}({fm_errno})"
            )

    workspace_files = sorted(p.name for p in blind_dir.iterdir())
    pools = load_blind_pools_json(blind_dir / "blind_pools.json", expected_partition="TEST")
    model_45 = load_fitted_model_json(blind_dir / "frozen_model.json")
    fts = [extract_features_for_pool(p) for p in pools]
    pred_shas: Dict[str, List[str]] = {}
    for mid in ("B0_native", "B0_phys", PRIMARY_MODEL_ID):
        fm = model_45 if mid == PRIMARY_MODEL_ID else None
        preds = [score_feature_table_blind(ft, model_id=mid, fitted_model=fm) for ft in fts]
        pred_shas[mid] = [p.prediction_sha256 for p in preds]

    blind_result = {
        "feature_table_shas": [ft.feature_table_sha256 for ft in fts],
        "prediction_shas": pred_shas,
    }
    out = {
        "pid": os.getpid(),
        "sys_flags": _sys_flags_dict(),
        "workspace_files": workspace_files,
        "os_probe": {
            "euid": euid,
            "egid": egid,
            "groups": groups,
            "blind_pools_write_eacces": bp_eacces,
            "blind_pools_write_errno": bp_errno,
            "frozen_model_write_eacces": fm_eacces,
            "frozen_model_write_errno": fm_errno,
            "vault_dir_eacces": vault_dir_eacces,
            "vault_dir_errno": vault_dir_errno,
            "vault_file_eacces": vault_file_eacces,
            "vault_file_errno": vault_file_errno,
            "blind_dir_create_eacces": blind_create_eacces,
            "blind_dir_create_errno": blind_create_errno,
        },
        "blind_result": blind_result,
        "blind_result_sha256": sha256_hex_json(blind_result),
    }
    print(json.dumps(out, sort_keys=True))
    return 0


def main() -> int:
    t0 = time.perf_counter()
    if "--blind-score-worker" in sys.argv:
        blind_dir = Path(sys.argv[sys.argv.index("--blind-dir") + 1]).resolve()
        probe_vault_dir = Path(sys.argv[sys.argv.index("--probe-vault-dir") + 1]).resolve()
        probe_vault_file = Path(sys.argv[sys.argv.index("--probe-vault-file") + 1]).resolve()
        expect_vault_eacces = "--expect-vault-eacces" in sys.argv
        return _run_blind_score_worker_cli(
            blind_dir,
            probe_vault_dir=probe_vault_dir,
            probe_vault_file=probe_vault_file,
            expect_vault_eacces=expect_vault_eacces,
        )

    if "--worker-dump-json" in sys.argv:
        payload, os_iso = run_deterministic_gate0_payload()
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
                "sys_flags": _sys_flags_dict(),
                "os_isolation_proof": os_iso,
            },
        }
        print(json.dumps(envelope, sort_keys=True))
        return 0

    include_hashseed = "--include-non-isolated-hashseed" in sys.argv
    inproc_payload, os_iso_telemetry = run_deterministic_gate0_payload()
    inproc_sha = sha256_hex_json(inproc_payload)
    t9 = test_9_cold_start_isolated_verification(include_non_isolated_hashseed=include_hashseed)
    _check(
        inproc_sha == t9["deterministic_payload_sha256"],
        f"In-process SHA {inproc_sha} != cold-start SHA {t9['deterministic_payload_sha256']}",
    )

    summary = {
        "gate0_status": "PASS",
        "schema_version": SCHEMA_VERSION,
        "tests_passed": 9,
        "tests_total": 9,
        "deterministic_payload_sha256": inproc_sha,
        "cold_start_verification": t9,
        "os_isolation_proof": os_iso_telemetry,
        "ast_and_markdown_audit": inproc_payload["tests"]["test_8_ast_and_markdown_audit"],
        "b1_v3_2_weighting_and_nested_cv": inproc_payload["tests"]["test_1_weighting_and_b1_v3_2_nested_cv"],
        "b1_v3_3_attested_failures": inproc_payload["tests"]["test_4_prefix_s1_precheck_and_attested_failures"],
        "b1_1_training_hardening": inproc_payload["tests"]["test_5_contracts_and_b1_1_training"],
        "b1_v3_1_bcheck_baudit_bvec": inproc_payload["tests"]["test_7_bvec_baudit_bcheck_and_shared_unknown"],
        "e2e_synthetic": inproc_payload["e2e_synthetic"],
        "operational_metadata": {
            "pid": os.getpid(),
            "sys_flags": _sys_flags_dict(),
            "total_elapsed_sec": round(time.perf_counter() - t0, 6),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
