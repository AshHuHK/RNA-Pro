"""Phase 7 Card #9 (Stage A1) V2 — Offline Stage-0 Gate-0 Verification Suite.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert, strictly anonymous synthetic
verification suite closing EVERY finding from Codex #1 §455.1/§455.3/§455.5 and
Codex #2 §282/§285 #2/#3:
  01. Analytic 2-point Debye, self-term, I(0), q units (A^-1).
  02. Rigid SE(3) + atom-permutation invariance (Cromer-Mann + solvent + hydration).
  03. Chunked vs dense Debye verifier within tight float64 tolerance (rtol=1e-11, atol=1e-12).
  04. Anti-inverse-crime non-zero residual + positive recovery + A1.4 zero-leakage
      conditional invariance of public sigma_work / cov_work.
  05. Confounded negative controls MUST abstain (enantiomorph, equal-Rg alias, pure bg,
      scale boundary, singular/non-PSD cov, NaN/Inf).
  06. Localization adversarial matrix + A1.3 unified physical gate + orbit-aware legal
      loc scramble (Arm 1c) + noise-preserving whitened/un-whitened SAXS scramble (Arm 2).
  07. A1.5 exact conditional mixture entropy numerical quadrature MI regressions +
      prefix-conditioned transcript invariance across all 12 budgets.
  08. A1.6 real multi-process isolation (`proxy-server`, `blind_solver`, `locked_eval`
      separate OS subprocesses with close_fds=True, pipes, read-only manifests, trusted
      quota & Arm 4_fixed pre-commitment enforcement, empty/unavailable/rejected logging)
      + strict schema validator.
  09. A1.1/A1.2/A1.3/A1.7/A1.8 locked evaluator checks: external pre-locked roster &
      5 recomputed hash bindings, runtime fault full-G preservation, missing slot key
      fail-closed, shared-scoring-event joint completion & conservative outer bound
      labeling, post_localrel_reselect NOT_COMPUTED honesty, UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE
      gate halting at Gate 2 & Gate 3b, ALL Avec.py exact zero-tolerance fixed-point
      sign-flip regressions & m_max=22 cap, exact §282 Gate IDs, inference-validity gate,
      Step 6 IUT, and Clopper-Pearson 0/11 & 0/22 exact bounds.
  10. Static hygiene audit: 0 ast.Assert, 0 banned imports, 0 Markdown table mismatches.
  11. 2x cold-start subprocess bit-exact reproducibility logging exact child flags (-I -B / -O).
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card9_blind_solver_v2 import (
    ALL_12_BUDGET_KEYS,
    DEFAULT_SOLVER_CONFIG,
    _build_candidate_residue_centroids,
    build_legal_scrambled_loc_obs,
    build_legal_scrambled_saxs_curve,
    expected_mutual_information_from_mixtures_quadrature,
    expected_mutual_information_query_quadrature,
    run_blind_solver_batch,
    score_localization_robust,
    solve_target_all_12_budgets,
)
from card9_locked_eval_v2 import (
    EXACT_SIGN_FLIP_MAX_M,
    PRIMARY_TIMEPOINT,
    compute_evaluator_lock_sha256,
    compute_null_regime_fpr_ci,
    evaluate_frozen_study,
    evaluate_paired_comparison,
    exact_two_sided_sign_flip_test,
    run_single_chain_6step_gatekeeping,
    to_exact_fraction,
)
from card9_oracle_and_ipc_v2 import (
    ENROLLED_ROSTER_SCHEMA_VERSION,
    PipeQueryProxyClient,
    SealedQueryProxyFactory,
    canonical_json_bytes,
    compute_blind_pool_sha256,
    deserialize_fixed_length_response,
    generate_oracle_and_working_bundle,
    serialize_fixed_length_response,
    sha256_canonical,
    standardize_query_response,
    validate_working_obs_strict,
    verify_role_workspace_separation,
)
from card9_saxs_physics_v2 import (
    atomic_effective_form_factor,
    build_q_split,
    compute_inference_coarse_debye,
    compute_truth_allatom_saxs_chunked,
    compute_truth_allatom_saxs_dense_ref,
    cromer_mann_vacuum_form_factor,
    estimate_public_sigma_and_cov_from_delivered_work,
    estimate_rg_working_block,
    proper_se3_kabsch_rmsd,
    score_saxs_working_block,
    simulate_saxs_observation,
)

TRACK_A_DIR = THIS_DIR

BANNED_IMPORT_ROOTS: frozenset = frozenset(
    {"urllib", "requests", "http", "socket", "torch", "protenix"}
)


# ---------------------------------------------------------------------------
# Explicit Zero-ast.Assert Test Helpers
# ---------------------------------------------------------------------------
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"GATE0_V2_CHECK_FAILED: {message}")


def require_raises(exc_type: type, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:
        raise RuntimeError(
            f"GATE0_V2_CHECK_FAILED: expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise RuntimeError(
        f"GATE0_V2_CHECK_FAILED: expected {exc_type.__name__} to be raised, but succeeded."
    )


def _active_child_python_flags() -> List[str]:
    """Build exact child Python interpreter flags propagating -I -B and active -O."""
    flags: List[str] = ["-I", "-B"]
    opt_level = int(getattr(sys.flags, "optimize", 0))
    for _ in range(opt_level):
        flags.append("-O")
    return flags


# ---------------------------------------------------------------------------
# Anonymous Synthetic RNP Geometry Generators (ZERO Real PDB/mmCIF Coordinates)
# ---------------------------------------------------------------------------
def _rotation_matrix_from_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    v = np.asarray(axis, dtype=np.float64)
    v = v / np.linalg.norm(v)
    kx, ky, kz = float(v[0]), float(v[1]), float(v[2])
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * k_mat + (1.0 - math.cos(angle_rad)) * (k_mat @ k_mat)


def make_synthetic_rnp_atoms(
    rna_shift: Sequence[float] = (0.0, 0.0, 0.0),
    rna_rot_axis: Sequence[float] = (0.0, 0.0, 1.0),
    rna_rot_angle: float = 0.0,
    mirror_x: bool = False,
    n_prot_res: int = 8,
    n_rna_res: int = 6,
    prot_chain_id: str = "P",
    rna_chain_id: str = "R",
    chiral_offset: float = 1.0,
) -> List[Dict[str, Any]]:
    """Build an anonymous synthetic chiral multi-domain RNP (all-atom protein + RNA)."""
    atoms: List[Dict[str, Any]] = []
    for r in range(1, n_prot_res + 1):
        if r <= n_prot_res // 2:
            base = np.array(
                [5.0 * r, 1.5 * math.sin(0.9 * r) * chiral_offset, -1.5 * r],
                dtype=np.float64,
            )
        else:
            k = r - (n_prot_res // 2)
            base = np.array(
                [
                    5.0 * (n_prot_res // 2) - 1.5 * k,
                    5.5 * k * chiral_offset,
                    -1.5 * (n_prot_res // 2) + 4.5 * k,
                ],
                dtype=np.float64,
            )
        offsets = [
            ("N", "N", np.array([-0.8, 0.3, -0.5])),
            ("CA", "C", np.array([0.0, 0.0, 0.0])),
            ("C", "C", np.array([0.9, -0.2, 0.6])),
            ("O", "O", np.array([1.5, -0.8, 1.1])),
            ("CB", "S" if r % 4 == 0 else "C", np.array([-0.3, 1.1 * chiral_offset, 0.4])),
        ]
        for aname, elem, off in offsets:
            pt = base + off
            if mirror_x:
                pt = np.array([-pt[0], pt[1], pt[2]], dtype=np.float64)
            atoms.append(
                {
                    "chain_id": prot_chain_id,
                    "chain_type": "protein",
                    "res_id": r,
                    "atom_name": aname,
                    "element": elem,
                    "coord": [float(pt[0]), float(pt[1]), float(pt[2])],
                }
            )

    rna_raw_pts: List[Tuple[int, str, str, np.ndarray]] = []
    for n in range(1, n_rna_res + 1):
        phi = 0.65 * n
        base = np.array(
            [
                -4.0 + 3.0 * math.cos(phi) + 2.2 * n,
                -10.0 + 3.0 * math.sin(phi) - 1.8 * n * chiral_offset,
                -10.0 + 5.2 * n + 1.5 * math.cos(0.8 * n),
            ],
            dtype=np.float64,
        )
        offsets = [
            ("P", "P", np.array([-1.4, -0.5, -0.4])),
            ("OP1", "O", np.array([-2.1, -1.0, 0.2])),
            ("C4'", "C", np.array([0.0, 0.0, 0.0])),
            ("N1", "N", np.array([1.2, 0.8 * chiral_offset, 0.5])),
            ("C2", "C", np.array([2.0, 1.1 * chiral_offset, -0.3])),
        ]
        for aname, elem, off in offsets:
            rna_raw_pts.append((n, aname, elem, base + off))

    rna_center = np.mean([p[3] for p in rna_raw_pts], axis=0)
    rot = _rotation_matrix_from_axis_angle(rna_rot_axis, rna_rot_angle)
    shift = np.asarray(rna_shift, dtype=np.float64)

    for n, aname, elem, pt in rna_raw_pts:
        moved = (pt - rna_center) @ rot.T + rna_center + shift
        if mirror_x:
            moved = np.array([-moved[0], moved[1], moved[2]], dtype=np.float64)
        atoms.append(
            {
                "chain_id": rna_chain_id,
                "chain_type": "rna",
                "res_id": n,
                "atom_name": aname,
                "element": elem,
                "coord": [float(moved[0]), float(moved[1]), float(moved[2])],
            }
        )

    return atoms


def make_synthetic_decoy_pool(true_atoms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create a 5-candidate synthetic RAW pool with geometrically distinct RNA placements."""
    return [
        {
            "candidate_id": "CAND_00_TRUE",
            "native_score": 0.42,
            "physical_pass": True,
            "atoms": copy.deepcopy(true_atoms),
        },
        {
            "candidate_id": "CAND_01_SHIFT_FAR",
            "native_score": 0.88,
            "physical_pass": True,
            "atoms": make_synthetic_rnp_atoms(rna_shift=(16.0, 5.0, -4.0), rna_rot_angle=1.1),
        },
        {
            "candidate_id": "CAND_02_CLASH",
            "native_score": 0.95,  # Highest native score, fails physical gate!
            "physical_pass": False,
            "atoms": make_synthetic_rnp_atoms(rna_shift=(-14.0, 6.0, 8.0), rna_rot_angle=-1.3),
        },
        {
            "candidate_id": "CAND_03_EXTENDED",
            "native_score": 0.61,
            "physical_pass": True,
            "atoms": make_synthetic_rnp_atoms(rna_shift=(9.0, -11.0, 8.0), rna_rot_angle=2.1),
        },
        {
            "candidate_id": "CAND_04_SWUNG",
            "native_score": 0.50,
            "physical_pass": True,
            "atoms": make_synthetic_rnp_atoms(
                rna_shift=(-2.0, 14.0, -9.0), rna_rot_axis=(1.0, 0.3, 0.2), rna_rot_angle=1.7
            ),
        },
    ]


def build_enrolled_roster_from_study(
    non_null_items: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Sequence[Dict[str, Any]], float]],
    null_items: Sequence[Tuple[Dict[str, Any], Dict[str, Any], Sequence[Dict[str, Any]]]],
    alpha: float = 0.05,
    min_m: int = 6,
    exact_max_m: int = EXACT_SIGN_FLIP_MAX_M,
) -> Dict[str, Any]:
    """Helper constructing an external pre-locked enrolled_roster with cryptographic bindings."""
    fams: Dict[str, List[Dict[str, Any]]] = {}
    for sealed, wobs, pool, weight in non_null_items:
        fid = str(sealed["family_id"])
        fams.setdefault(fid, []).append(
            {
                "anon_target_id": str(sealed["anon_target_id"]),
                "scenario_id": str(sealed["scenario_id"]),
                "rep_id": int(sealed["rep_id"]),
                "weight": str(weight),
                "expected_blind_pool_sha256": compute_blind_pool_sha256(pool),
                "expected_working_obs_sha256": sha256_canonical(wobs),
                "expected_potential_response_table_sha256": sha256_canonical(
                    sealed["potential_response_table"]
                ),
            }
        )

    null_list: List[Dict[str, Any]] = []
    for sealed, wobs, pool in null_items:
        null_list.append(
            {
                "family_id": str(sealed["family_id"]),
                "anon_target_id": str(sealed["anon_target_id"]),
                "scenario_id": str(sealed["scenario_id"]),
                "rep_id": int(sealed["rep_id"]),
                "null_regime_classification": str(
                    sealed["hidden_params"]["null_regime_classification"]
                ),
                "null_regime_type": sealed["hidden_params"]["null_regime_type"],
                "expected_blind_pool_sha256": compute_blind_pool_sha256(pool),
                "expected_working_obs_sha256": sha256_canonical(wobs),
                "expected_potential_response_table_sha256": sha256_canonical(
                    sealed["potential_response_table"]
                ),
            }
        )

    roster: Dict[str, Any] = {
        "schema_version": ENROLLED_ROSTER_SCHEMA_VERSION,
        "evaluator_lock_id": "CARD9_STAGE_A1_EVAL_LOCK_V2",
        "alpha": alpha,
        "min_m": min_m,
        "exact_max_m": exact_max_m,
        "primary_timepoint": PRIMARY_TIMEPOINT,
        "required_budget_keys": list(ALL_12_BUDGET_KEYS),
        "non_null_families": [
            {"family_id": fid, "cells": fams[fid]} for fid in sorted(fams.keys())
        ],
        "null_regime_targets": null_list,
    }
    roster["expected_evaluator_lock_sha256"] = compute_evaluator_lock_sha256(roster)
    return roster


# ---------------------------------------------------------------------------
# TEST 1: Analytic 2-Point Debye, Self-Term, I(0), and q Units
# ---------------------------------------------------------------------------
def test_01_analytic_2point_debye_self_I0_units() -> None:
    d_angstrom = 10.0
    coords_2 = np.array([[0.0, 0.0, 0.0], [d_angstrom, 0.0, 0.0]], dtype=np.float64)
    elems_2 = ["C", "P"]
    q_zero_cross = math.pi / d_angstrom
    q_grid = np.array([0.0, 0.02, 0.10, q_zero_cross, 0.40], dtype=np.float64)

    for include_solvent in (False, True):
        f1 = atomic_effective_form_factor("C", q_grid, include_solvent=include_solvent)
        f2 = atomic_effective_form_factor("P", q_grid, include_solvent=include_solvent)
        qd = q_grid * d_angstrom
        sinc_term = np.ones_like(q_grid, dtype=np.float64)
        nz = qd != 0.0
        sinc_term[nz] = np.sin(qd[nz]) / qd[nz]
        analytic = f1 ** 2 + f2 ** 2 + 2.0 * f1 * f2 * sinc_term

        got = compute_truth_allatom_saxs_chunked(
            coords=coords_2,
            elements=elems_2,
            q_grid=q_grid,
            include_solvent=include_solvent,
            include_hydration=False,
            block_size=1,
        )
        require(
            bool(np.allclose(got, analytic, rtol=1e-13, atol=1e-14)),
            f"2-point Debye mismatch (include_solvent={include_solvent}).",
        )
        require(abs(float(got[0]) - float((f1[0] + f2[0]) ** 2)) < 1e-11, "I(0) mismatch.")
        require(
            abs(float(got[3]) - float(f1[3] ** 2 + f2[3] ** 2)) < 1e-11,
            "q-unit crossing mismatch at q=pi/d.",
        )

    I_self = compute_truth_allatom_saxs_chunked(
        coords=np.array([[1.2, -3.4, 5.6]]),
        elements=["O"],
        q_grid=q_grid,
        include_solvent=False,
        include_hydration=False,
    )
    f_o = cromer_mann_vacuum_form_factor("O", q_grid)
    require(bool(np.allclose(I_self, f_o ** 2, rtol=1e-13, atol=1e-14)), "1-atom self-term mismatch.")
    z_expected = {"H": 1.0, "C": 6.0, "N": 7.0, "O": 8.0, "P": 15.0, "S": 16.0}
    for elem, z_val in z_expected.items():
        f0 = float(cromer_mann_vacuum_form_factor(elem, np.array([0.0]))[0])
        require(abs(f0 - z_val) < 0.02, f"Cromer-Mann f_vac(0) mismatch for {elem}.")


# ---------------------------------------------------------------------------
# TEST 2: Rigid SE(3) & Atom-Permutation Invariance (Full Solvent + Hydration)
# ---------------------------------------------------------------------------
def test_02_se3_and_atom_permutation_invariance() -> None:
    atoms = make_synthetic_rnp_atoms()
    coords = np.asarray([a["coord"] for a in atoms], dtype=np.float64)
    elems = [a["element"] for a in atoms]
    q_grid = build_q_split()["q_full"]

    I_orig = compute_truth_allatom_saxs_chunked(
        coords, elems, q_grid, include_solvent=True, include_hydration=True, block_size=19
    )
    rot = _rotation_matrix_from_axis_angle([0.37, -0.81, 0.45], 2.134)
    trans = np.array([47.2, -19.8, 103.5], dtype=np.float64)
    coords_se3 = coords @ rot.T + trans[None, :]
    I_se3 = compute_truth_allatom_saxs_chunked(
        coords_se3, elems, q_grid, include_solvent=True, include_hydration=True, block_size=19
    )
    require(bool(np.allclose(I_orig, I_se3, rtol=1e-11, atol=1e-12)), "SE(3) invariance failed.")

    rng = np.random.Generator(np.random.PCG64(20270101))
    perm = rng.permutation(coords.shape[0])
    I_perm = compute_truth_allatom_saxs_chunked(
        coords_se3[perm],
        [elems[int(i)] for i in perm],
        q_grid,
        include_solvent=True,
        include_hydration=True,
        block_size=13,
    )
    require(
        bool(np.allclose(I_orig, I_perm, rtol=1e-11, atol=1e-12)),
        "Atom-permutation invariance failed.",
    )


# ---------------------------------------------------------------------------
# TEST 3: Chunked Accumulator vs Dense Reference Verifier Within Float64 Tolerance
# ---------------------------------------------------------------------------
def test_03_chunked_vs_dense_reference_tolerance() -> None:
    small_atoms = make_synthetic_rnp_atoms(n_prot_res=2, n_rna_res=2)
    s_coords = np.asarray([a["coord"] for a in small_atoms], dtype=np.float64)
    s_elems = [a["element"] for a in small_atoms]
    q_grid = build_q_split()["q_full"]
    I_dense_small = compute_truth_allatom_saxs_dense_ref(
        s_coords, s_elems, q_grid, include_solvent=True, include_hydration=True
    )
    I_chunk_b1 = compute_truth_allatom_saxs_chunked(
        s_coords, s_elems, q_grid, include_solvent=True, include_hydration=True, block_size=1
    )
    require(
        bool(np.allclose(I_chunk_b1, I_dense_small, rtol=1e-11, atol=1e-12)),
        "Chunked (block_size=1) vs dense ref mismatch.",
    )

    atoms = make_synthetic_rnp_atoms(n_prot_res=9, n_rna_res=7)
    coords = np.asarray([a["coord"] for a in atoms], dtype=np.float64)
    elems = [a["element"] for a in atoms]
    I_dense = compute_truth_allatom_saxs_dense_ref(
        coords, elems, q_grid, include_solvent=True, include_hydration=True
    )
    for bsize in (7, 13, 32, 128):
        I_chunk = compute_truth_allatom_saxs_chunked(
            coords, elems, q_grid, include_solvent=True, include_hydration=True, block_size=bsize
        )
        require(
            bool(np.allclose(I_chunk, I_dense, rtol=1e-11, atol=1e-12)),
            f"Chunked (block_size={bsize}) vs dense ref mismatch.",
        )


# ---------------------------------------------------------------------------
# TEST 4: Anti-Inverse-Crime + Positive Recovery + A1.4 Zero-Leakage Public sigma/cov
# ---------------------------------------------------------------------------
def test_04_anti_inverse_crime_positive_recovery_and_zero_leakage_sigma() -> None:
    qs = build_q_split()
    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)
    gated_pool = [c for c in pool if c["physical_pass"]]

    coords_true = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_true = [a["element"] for a in true_atoms]
    I_truth_full = compute_truth_allatom_saxs_chunked(
        coords_true, elems_true, qs["q_full"], include_solvent=True, include_hydration=True
    )
    I_truth_work = I_truth_full[qs["work_mask"]]

    # 4a. Non-zero noiseless structural residual (anti-inverse-crime)
    m_true_work, _ = compute_inference_coarse_debye(true_atoms, qs["q_work"])
    design = np.column_stack([m_true_work, np.ones_like(m_true_work)])
    coef, _, _, _ = np.linalg.lstsq(design, I_truth_work, rcond=None)
    pred = design @ coef
    rel_l2_resid = float(np.linalg.norm(I_truth_work - pred) / np.linalg.norm(I_truth_work))
    max_pointwise_rel = float(
        np.max(np.abs(I_truth_work - pred) / np.maximum(np.abs(I_truth_work), 1e-12))
    )
    require(
        rel_l2_resid > 1e-3 and max_pointwise_rel > 1e-2,
        f"Inverse-crime alert: rel_l2={rel_l2_resid}, max_work_rel={max_pointwise_rel}",
    )

    # 4b. Positive identifiable pose recovery using leak-free public sigma_work_public
    sim_a = simulate_saxs_observation(
        I_truth_full,
        qs,
        rng=np.random.Generator(np.random.PCG64(4242)),
        scale_true=1.35,
        rel_noise_base=0.015,
        high_q_noise_slope=0.06,
    )
    cids = [c["candidate_id"] for c in gated_pool]
    curves_coords = [compute_inference_coarse_debye(c["atoms"], qs["q_work"]) for c in gated_pool]
    curves = [cc[0] for cc in curves_coords]
    coords_coarse = [cc[1] for cc in curves_coords]

    res = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim_a["I_work_obs"],
        sigma_work=sim_a["sigma_work_public"],
        candidate_ids=cids,
        candidate_coarse_curves=curves,
        candidate_coarse_coords=coords_coarse,
    )
    require(
        res["status"] == "SCORED" and res["top_candidate_id"] == "CAND_00_TRUE",
        f"Positive identifiable recovery failed with leak-free public sigma: {res}",
    )

    # 4c. A1.4 Conditional Invariance Test:
    #     Mutate private noiseless I_true(q) AND private noise parameters wildly while holding
    #     delivered I_work_obs fixed -> public sigma_work & cov_work MUST be BIT-EXACT identical!
    alt_atoms = make_synthetic_rnp_atoms(rna_shift=(18.0, -9.0, 12.0), rna_rot_angle=2.4)
    I_truth_mut = compute_truth_allatom_saxs_chunked(
        np.asarray([a["coord"] for a in alt_atoms], dtype=np.float64),
        [a["element"] for a in alt_atoms],
        qs["q_full"],
    )
    require(
        not np.allclose(I_truth_mut, I_truth_full),
        "Mutated I_true must genuinely differ from original I_true.",
    )

    sim_mut_fixed_obs = simulate_saxs_observation(
        I_true_full=I_truth_mut,
        q_split=qs,
        rng=np.random.Generator(np.random.PCG64(99999)),
        scale_true=9.75,
        bg_true=5000.0,
        rel_noise_base=0.12,
        high_q_noise_slope=0.35,
        corr_fraction=0.75,
        forced_I_work_obs=sim_a["I_work_obs"],
    )
    require(
        bool(np.array_equal(sim_a["sigma_work_public"], sim_mut_fixed_obs["sigma_work_public"])),
        "A1.4 VIOLATION: mutating private I_true altered public sigma_work while I_work_obs was fixed!",
    )
    require(
        bool(np.array_equal(sim_a["cov_work_public"], sim_mut_fixed_obs["cov_work_public"])),
        "A1.4 VIOLATION: mutating private I_true altered public cov_work while I_work_obs was fixed!",
    )
    # Private oracle true sigma DID change (proving mutation reached private generator)
    require(
        not np.allclose(
            sim_a["private_oracle_noise"]["sigma_true_work"],
            sim_mut_fixed_obs["private_oracle_noise"]["sigma_true_work"],
        ),
        "Private oracle true sigma should differ under mutated I_true.",
    )

    # Also test end-to-end through generate_oracle_and_working_bundle
    gt_dummy = {
        PRIMARY_TIMEPOINT: {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
        "raw_before_localrel": {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
    }
    sealed_1, wobs_1 = generate_oracle_and_working_bundle(
        master_seed=404,
        family_id="F1",
        scenario_id="S1",
        rep_id=0,
        anon_target_id="T_LEAK_CHK",
        scenario_spec_id="SPEC_V2",
        true_atoms=true_atoms,
        true_candidate_id="CAND_00_TRUE",
        loc_obs_specs=[],
        query_menu_specs=[],
        ground_truth_eval=gt_dummy,
        q_split=qs,
        expose_cov_work=True,
        forced_I_work_obs=sim_a["I_work_obs"],
    )
    _, wobs_2 = generate_oracle_and_working_bundle(
        master_seed=808,
        family_id="F1",
        scenario_id="S1",
        rep_id=0,
        anon_target_id="T_LEAK_CHK",
        scenario_spec_id="SPEC_V2",
        true_atoms=alt_atoms,
        true_candidate_id="CAND_01_SHIFT_FAR",
        loc_obs_specs=[],
        query_menu_specs=[],
        ground_truth_eval=gt_dummy,
        q_split=qs,
        noise_cfg={"scale_true": 4.2, "rel_noise_base": 0.09},
        expose_cov_work=True,
        forced_I_work_obs=sim_a["I_work_obs"],
    )
    require(
        wobs_1["sigma_work"] == wobs_2["sigma_work"]
        and wobs_1["cov_work_optional"] == wobs_2["cov_work_optional"],
        "A1.4 VIOLATION: generate_oracle_and_working_bundle leaked private I_true into working_obs sigma/cov!",
    )
    require(
        wobs_1["sigma_work"] != sealed_1["private_oracle_noise"]["sigma_true_work"],
        "Public sigma_work must NOT copy private oracle sigma_true_work.",
    )

    # 4d. Changing random noise seed with SAME I_true MUST change BOTH I_work AND estimated sigma_work/cov_work!
    sim_seed2 = simulate_saxs_observation(
        I_truth_full,
        qs,
        rng=np.random.Generator(np.random.PCG64(7777)),
        scale_true=1.35,
        rel_noise_base=0.015,
        high_q_noise_slope=0.06,
    )
    require(
        not np.allclose(sim_a["I_work_obs"], sim_seed2["I_work_obs"]),
        "Different noise seeds must produce different I_work_obs.",
    )
    require(
        not np.allclose(sim_a["sigma_work_public"], sim_seed2["sigma_work_public"]),
        "A1.4: changing noise seed MUST change delivered-reading estimated sigma_work!",
    )
    require(
        not np.allclose(sim_a["cov_work_public"], sim_seed2["cov_work_public"]),
        "A1.4: changing noise seed MUST change delivered-reading estimated cov_work!",
    )


# ---------------------------------------------------------------------------
# TEST 5: Confounded Negative Controls MUST Abstain / Reject
# ---------------------------------------------------------------------------
def test_05_confounded_negative_controls_must_abstain() -> None:
    qs = build_q_split()
    true_atoms = make_synthetic_rnp_atoms()
    mirror_atoms = make_synthetic_rnp_atoms(mirror_x=True)

    c_true_curve, c_true_coords = compute_inference_coarse_debye(true_atoms, qs["q_work"])
    c_mir_curve, c_mir_coords = compute_inference_coarse_debye(mirror_atoms, qs["q_work"])

    rmsd_enant = proper_se3_kabsch_rmsd(c_true_coords, c_mir_coords)
    require(rmsd_enant > 3.5, f"Synthetic chiral RNP mirror RMSD too small: {rmsd_enant}")
    require(bool(np.allclose(c_true_curve, c_mir_curve, rtol=1e-12, atol=1e-12)), "Mirror curves must match.")

    coords_t = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_t = [a["element"] for a in true_atoms]
    I_truth_full = compute_truth_allatom_saxs_chunked(coords_t, elems_t, qs["q_full"])
    sim = simulate_saxs_observation(
        I_truth_full, qs, rng=np.random.Generator(np.random.PCG64(5050)), scale_true=1.2
    )

    res_enant = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work_public"],
        candidate_ids=["POSE_L", "POSE_MIRROR_D"],
        candidate_coarse_curves=[c_true_curve, c_mir_curve],
        candidate_coarse_coords=[c_true_coords, c_mir_coords],
    )
    require(res_enant["status"] == "AMBIGUOUS_ALIAS", f"Enantiomorph must abstain, got {res_enant['status']}")

    # Equal-Rg distant alias (hard-alias stress scenario, NOT proven uninformative!)
    alias_atoms = copy.deepcopy(mirror_atoms)
    for a in alias_atoms:
        a["coord"] = [a["coord"][0] + 0.08, a["coord"][1] - 0.05, a["coord"][2] + 0.04]
    c_alias_curve, c_alias_coords = compute_inference_coarse_debye(alias_atoms, qs["q_work"])
    require(proper_se3_kabsch_rmsd(c_true_coords, c_alias_coords) > 3.5, "Alias must be distant.")
    res_alias = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work_public"],
        candidate_ids=["POSE_A", "POSE_EQUAL_RG_ALIAS"],
        candidate_coarse_curves=[c_true_curve, c_alias_curve],
        candidate_coarse_coords=[c_true_coords, c_alias_coords],
    )
    require(res_alias["status"] == "AMBIGUOUS_ALIAS", f"Equal-Rg alias must abstain, got {res_alias['status']}")

    pool = [c for c in make_synthetic_decoy_pool(true_atoms) if c["physical_pass"]]
    cids = [c["candidate_id"] for c in pool]
    cc = [compute_inference_coarse_debye(c["atoms"], qs["q_work"]) for c in pool]
    curves = [x[0] for x in cc]
    coords_c = [x[1] for x in cc]

    sim_bg = simulate_saxs_observation(
        I_truth_full, qs, rng=np.random.Generator(np.random.PCG64(5051)), pure_background=True, bg_true=25.0
    )
    res_bg = score_saxs_working_block(
        qs["q_work"], sim_bg["I_work_obs"], sim_bg["sigma_work_public"], cids, curves, coords_c
    )
    require(res_bg["status"] == "UNIDENTIFIABLE_NULL", f"Pure bg must abstain, got {res_bg['status']}")

    for bad_scale, label in [(1e-10, "tiny"), (1e10, "huge"), (-1.5, "negative")]:
        res_sc = score_saxs_working_block(
            qs["q_work"],
            sim["I_work_obs"] * bad_scale,
            sim["sigma_work_public"] * abs(bad_scale),
            cids,
            curves,
            coords_c,
        )
        require(
            res_sc["status"] in ("INVALID_NUMERIC", "UNIDENTIFIABLE_NULL"),
            f"Scale boundary ({label}) must abstain, got {res_sc['status']}",
        )

    n_w = qs["q_work"].size
    res_sing = score_saxs_working_block(
        qs["q_work"], sim["I_work_obs"], sim["sigma_work_public"], cids, curves, cov_work=np.ones((n_w, n_w))
    )
    require(res_sing["status"] == "INVALID_NUMERIC", "Singular cov must return INVALID_NUMERIC.")

    non_psd = np.diag(sim["sigma_work_public"] ** 2)
    non_psd[0, 0] = -1.0
    res_npsd = score_saxs_working_block(
        qs["q_work"], sim["I_work_obs"], sim["sigma_work_public"], cids, curves, cov_work=non_psd
    )
    require(res_npsd["status"] == "INVALID_NUMERIC", "Non-PSD cov must return INVALID_NUMERIC.")

    bad_I = sim["I_work_obs"].copy()
    bad_I[2] = float("nan")
    require(
        score_saxs_working_block(qs["q_work"], bad_I, sim["sigma_work_public"], cids, curves)["status"]
        == "INVALID_NUMERIC",
        "NaN I_work must return INVALID_NUMERIC.",
    )
    bad_sig = sim["sigma_work_public"].copy()
    bad_sig[3] = float("inf")
    require(
        score_saxs_working_block(qs["q_work"], sim["I_work_obs"], bad_sig, cids, curves)["status"]
        == "INVALID_NUMERIC",
        "Inf sigma_work must return INVALID_NUMERIC.",
    )


# ---------------------------------------------------------------------------
# TEST 6: Localization Matrix + A1.3 Unified Physical Gate + Orbit-Aware & Whitened Scrambles
# ---------------------------------------------------------------------------
def test_06_localization_unified_gate_and_legal_scrambles() -> None:
    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)
    gated = [c for c in pool if c["physical_pass"]]
    centroids = {c["candidate_id"]: _build_candidate_residue_centroids(c["atoms"]) for c in pool}
    true_cents = centroids["CAND_00_TRUE"]

    def _obs(oid: str, sid: str, p: List[str], r: List[str], status: str, val: Any, cg: Any = None) -> Dict[str, Any]:
        return {
            "obs_id": oid,
            "source_id": sid,
            "prot_res_group": p,
            "rna_res_group": r,
            "reading_type": "DISTANCE_A",
            "status": status,
            "value_or_none": val,
            "noise_sd": 1.2,
            "conflict_group_id": cg,
        }

    d1 = float(np.linalg.norm(true_cents["P:2"] - true_cents["R:2"]))
    d2 = float(np.linalg.norm(true_cents["P:4"] - true_cents["R:3"]))
    d3 = float(np.linalg.norm(true_cents["P:6"] - true_cents["R:5"]))
    clean_obs = [
        _obs("O1", "SRC_1", ["P:2"], ["R:2"], "OK", round(d1, 6)),
        _obs("O2", "SRC_2", ["P:4"], ["R:3"], "OK", round(d2, 6)),
        _obs("O3", "SRC_3", ["P:6"], ["R:5"], "OK", round(d3, 6)),
    ]

    # 6a. Clean, gross outlier, dropout (zero negative evidence), all-empty, conflict, dedup
    res_clean = score_localization_robust(gated, centroids, clean_obs, DEFAULT_SOLVER_CONFIG)
    require(
        res_clean["status"] == "SCORED" and max(res_clean["scores"].items(), key=lambda kv: kv[1])[0] == "CAND_00_TRUE",
        "Clean localization failed.",
    )
    res_fp = score_localization_robust(
        gated, centroids, clean_obs + [_obs("O_FP", "SRC_FP", ["P:1"], ["R:6"], "OK", 65.0)], DEFAULT_SOLVER_CONFIG
    )
    require(max(res_fp["scores"].items(), key=lambda kv: kv[1])[0] == "CAND_00_TRUE", "Outlier broke recovery.")

    dropout_obs = clean_obs + [
        _obs(f"D{i}", f"SD{i}", [f"P:{(i % 7) + 1}"], [f"R:{(i % 5) + 1}"], "EMPTY" if i % 2 == 0 else "UNAVAILABLE", None)
        for i in range(10)
    ]
    require(
        score_localization_robust(gated, centroids, dropout_obs, DEFAULT_SOLVER_CONFIG)["scores"]
        == res_clean["scores"],
        "Dropout altered localization scores (negative evidence violation!).",
    )

    all_empty = [_obs(f"E{i}", f"S{i}", ["P:2"], ["R:2"], "EMPTY", None) for i in range(3)]
    res_empty = score_localization_robust(gated, centroids, all_empty, DEFAULT_SOLVER_CONFIG)
    require(res_empty["status"] == "ALL_EMPTY" and all(v == 0.0 for v in res_empty["scores"].values()), "All-empty failed.")

    conflict_obs = [
        _obs("C1", "SA", ["P:2"], ["R:2"], "OK", 4.0, cg="CG1"),
        _obs("C2", "SB", ["P:2"], ["R:2"], "OK", 38.0, cg="CG1"),
    ]
    res_conf = score_localization_robust(gated, centroids, conflict_obs, DEFAULT_SOLVER_CONFIG)
    require(res_conf["status"] == "CONFLICT_QUARANTINED" and res_conf["conflict_detected"], "Conflict not quarantined.")

    dup_obs = list(clean_obs) + [_obs(f"DUP{k}", "SRC_1", ["P:2"], ["R:2"], "OK", round(d1, 6)) for k in range(8)]
    res_dup = score_localization_robust(gated, centroids, dup_obs, DEFAULT_SOLVER_CONFIG)
    require(res_dup["scores"] == res_clean["scores"] and res_dup["n_dedup_active"] == 3, "Dedup failed.")

    # 6b. A1.3 Unified Physical Gate Verification!
    # CAND_02_CLASH has highest native_score=0.95 & physical_pass=False.
    # Arm 0 (unfiltered) MUST select CAND_02_CLASH; ALL comparable arms (Arm 0p, 1, 1c, 2, 3, 4*)
    # MUST exclude CAND_02_CLASH with identical physical_gate_status & n_scored_candidates!
    qs = build_q_split()
    clash_cents = centroids["CAND_02_CLASH"]
    d_clash = float(np.linalg.norm(clash_cents["P:2"] - clash_cents["R:2"]))
    gt_dummy = {
        PRIMARY_TIMEPOINT: {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
        "raw_before_localrel": {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
    }
    sealed_g, wobs_g = generate_oracle_and_working_bundle(
        master_seed=612,
        family_id="FG",
        scenario_id="SG",
        rep_id=0,
        anon_target_id="T_GATE_01",
        scenario_spec_id="SPEC_V2",
        true_atoms=true_atoms,
        true_candidate_id="CAND_00_TRUE",
        loc_obs_specs=[
            {
                "obs_id": "O_CLASH",
                "source_id": "S_C",
                "prot_res_group": ["P:2"],
                "rna_res_group": ["R:2"],
                "status": "OK",
                "override_value": round(d_clash, 6),  # matches clashing decoy!
            }
        ],
        query_menu_specs=[
            {"query_key": "QK_1", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.0},
            {"query_key": "QK_2", "prot_res_group": ["P:5"], "rna_res_group": ["R:4"], "expected_noise_sd": 1.0},
        ],
        ground_truth_eval=gt_dummy,
        q_split=qs,
    )
    pfac_g = SealedQueryProxyFactory("T_GATE_01", sealed_g["potential_response_table"], ["QK_1", "QK_2"])
    dec_g = solve_target_all_12_budgets(wobs_g, pool, pfac_g)
    br_g = dec_g["budget_results"]
    require(br_g["Arm 0"]["selected_candidate_id"] == "CAND_02_CLASH", "Arm 0 must stay unfiltered.")
    require(br_g["Arm 0"]["physical_gate_status"] == "UNFILTERED_NATIVE", "Arm 0 gate status mismatch.")
    for arm_k in ALL_12_BUDGET_KEYS:
        if arm_k == "Arm 0":
            continue
        require(
            br_g[arm_k]["physical_gate_status"] == "FILTERED_PHYSICAL_PASS"
            and br_g[arm_k]["n_scored_candidates"] == len(gated)
            and "CAND_02_CLASH" not in br_g[arm_k]["scores"]
            and br_g[arm_k]["selected_candidate_id"] != "CAND_02_CLASH",
            f"A1.3 Unified physical gate violated on {arm_k}: {br_g[arm_k]}",
        )

    # Empty-set fallback: ALL candidates physical_pass=False -> ALL comparable arms fall back identically
    pool_all_fail = copy.deepcopy(pool)
    for c in pool_all_fail:
        c["physical_pass"] = False
    pfac_fb = SealedQueryProxyFactory("T_GATE_01", sealed_g["potential_response_table"], ["QK_1", "QK_2"])
    dec_fb = solve_target_all_12_budgets(wobs_g, pool_all_fail, pfac_fb)
    for arm_k in ALL_12_BUDGET_KEYS:
        if arm_k == "Arm 0":
            continue
        require(
            dec_fb["budget_results"][arm_k]["physical_gate_status"] == "FILTER_EMPTY_FALLBACK_FULL_POOL"
            and dec_fb["budget_results"][arm_k]["n_scored_candidates"] == len(pool),
            f"Empty-set physical gate fallback diverged on {arm_k}.",
        )

    # 6c. A1.3 Orbit-Aware Legal Localization Scramble (`Arm 1c`) on Homodimer!
    prot_a = make_synthetic_rnp_atoms(n_prot_res=4, n_rna_res=4, prot_chain_id="P1", rna_chain_id="R")
    prot_b_only = [
        a
        for a in make_synthetic_rnp_atoms(
            n_prot_res=4, n_rna_res=1, prot_chain_id="P2", rna_chain_id="TMP", chiral_offset=-1.0
        )
        if a["chain_type"] == "protein"
    ]
    for a in prot_b_only:
        a["coord"] = [a["coord"][0] + 18.0, a["coord"][1] - 6.0, a["coord"][2] + 4.0]
    dimer_orig = prot_a + prot_b_only
    dimer_swapped = copy.deepcopy(dimer_orig)
    for a in dimer_swapped:
        if a["chain_id"] == "P1":
            a["chain_id"] = "P2"
        elif a["chain_id"] == "P2":
            a["chain_id"] = "P1"

    eq_perms = [{}, {"P1": "P2", "P2": "P1"}]
    cand_orig = {"candidate_id": "DIMER_1", "native_score": 0.5, "physical_pass": True, "atoms": dimer_orig, "equiv_permutations": eq_perms}
    cand_swap = {"candidate_id": "DIMER_1", "native_score": 0.5, "physical_pass": True, "atoms": dimer_swapped, "equiv_permutations": eq_perms}
    cand_decoy = {
        "candidate_id": "DIMER_2",
        "native_score": 0.5,
        "physical_pass": True,
        "atoms": [
            {**a, "coord": [a["coord"][0] + (10.0 if a["chain_type"] == "rna" else 0.0), a["coord"][1], a["coord"][2]]}
            for a in dimer_orig
        ],
        "equiv_permutations": eq_perms,
    }
    obs_dimer = [
        _obs("D1", "S1", ["P1:2"], ["R:2"], "OK", 11.5),
        _obs("D2", "S2", ["P2:3"], ["R:4"], "OK", 16.0),
    ]
    cents_orig = {c["candidate_id"]: _build_candidate_residue_centroids(c["atoms"]) for c in (cand_orig, cand_decoy)}
    cents_swap = {c["candidate_id"]: _build_candidate_residue_centroids(c["atoms"]) for c in (cand_swap, cand_decoy)}
    r_orig = score_localization_robust([cand_orig, cand_decoy], cents_orig, obs_dimer, DEFAULT_SOLVER_CONFIG)
    r_swap = score_localization_robust([cand_swap, cand_decoy], cents_swap, obs_dimer, DEFAULT_SOLVER_CONFIG)
    for cid in ("DIMER_1", "DIMER_2"):
        require(abs(r_orig["scores"][cid] - r_swap["scores"][cid]) < 1e-12, "Copy-permutation invariance violated.")

    # Orbit-changing scramble on multi-residue homodimer MUST succeed AND genuinely escape copy orbit
    st_dim_ok, scr_dim = build_legal_scrambled_loc_obs("T_DIM", "SPEC", obs_dimer, [cand_orig, cand_decoy], cents_orig)
    require(st_dim_ok == "LEGAL_SCRAMBLE" and len(scr_dim) == 2, f"Expected legal orbit-changing scramble: {st_dim_ok}")
    # Verify scrambled pairs are NOT simply (P2:2, R:2) or (P1:3, R:4) same-orbit copy swaps!
    require(
        (tuple(scr_dim[0]["prot_res_group"]), tuple(scr_dim[0]["rna_res_group"]))
        not in {(("P1:2",), ("R:2",)), (("P2:2",), ("R:2",))},
        f"Arm 1c scramble stayed inside copy-equivalence orbit! {scr_dim[0]}",
    )

    # Degenerate homodimer: ONLY 1 residue per equivalent copy (P1:1, P2:1) and 1 RNA residue (R:1)!
    # ONLY possible non-identity mapping is P1:1 <-> P2:1 which stays in the SAME copy orbit!
    degen_atoms = [
        {"chain_id": "P1", "chain_type": "protein", "res_id": 1, "atom_name": "CA", "element": "C", "coord": [0.0, 0.0, 0.0]},
        {"chain_id": "P2", "chain_type": "protein", "res_id": 1, "atom_name": "CA", "element": "C", "coord": [15.0, 0.0, 0.0]},
        {"chain_id": "R", "chain_type": "rna", "res_id": 1, "atom_name": "P", "element": "P", "coord": [4.0, 5.0, 0.0]},
    ]
    degen_cand = {"candidate_id": "DEG_1", "native_score": 0.5, "physical_pass": True, "atoms": degen_atoms, "equiv_permutations": eq_perms}
    degen_cents = {"DEG_1": _build_candidate_residue_centroids(degen_atoms)}
    obs_degen = [_obs("DG1", "S1", ["P1:1"], ["R:1"], "OK", 6.4)]
    st_degen, scr_degen = build_legal_scrambled_loc_obs("T_DEG", "SPEC", obs_degen, [degen_cand], degen_cents)
    require(
        st_degen == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE" and len(scr_degen) == 0,
        f"A1.3 VIOLATION: same-orbit homodimer copy swap was accepted as legal scramble: {st_degen}, {scr_degen}",
    )

    # 6d. A1.3 Noise-Preserving Whitened/Un-Whitened SAXS Scramble (`Arm 2`)!
    coords_t = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_t = [a["element"] for a in true_atoms]
    I_full = compute_truth_allatom_saxs_chunked(coords_t, elems_t, qs["q_full"])
    sim_ok = simulate_saxs_observation(I_full, qs, np.random.Generator(np.random.PCG64(606)))

    for use_cov in (False, True):
        cov_arg = sim_ok["cov_work_public"] if use_cov else None
        st_saxs, I_scr = build_legal_scrambled_saxs_curve(
            "T01", "SPEC1", qs["q_work"], sim_ok["I_work_obs"], sim_ok["sigma_work_public"], cov_work=cov_arg
        )
        require(st_saxs == "LEGAL_SCRAMBLE" and I_scr is not None, f"SAXS scramble failed (use_cov={use_cov}).")
        rg_o = estimate_rg_working_block(qs["q_work"], sim_ok["I_work_obs"], sim_ok["sigma_work_public"])
        rg_s = estimate_rg_working_block(qs["q_work"], I_scr, sim_ok["sigma_work_public"])
        require(rg_o is not None and rg_s is not None and abs(rg_s - rg_o) <= max(2.5, 0.20 * rg_o), "Rg not preserved.")
        # Verify exact whitened norm preservation & exact low-q Guinier preservation!
        w_mat = (
            np.linalg.inv(np.linalg.cholesky(0.5 * (cov_arg + cov_arg.T)))
            if cov_arg is not None
            else np.diag(1.0 / sim_ok["sigma_work_public"])
        )
        basis = np.exp(-((qs["q_work"] ** 2) * (rg_o ** 2)) / 3.0)
        design = np.column_stack([basis, np.ones_like(qs["q_work"])])
        coef, _, _, _ = np.linalg.lstsq(w_mat @ design, w_mat @ sim_ok["I_work_obs"], rcond=None)
        env = coef[0] * basis + coef[1]
        z_orig = w_mat @ (sim_ok["I_work_obs"] - env)
        z_scr = w_mat @ (I_scr - env)
        require(
            abs(float(np.linalg.norm(z_scr)) - float(np.linalg.norm(z_orig))) < 1e-9 * float(np.linalg.norm(z_orig)),
            f"Whitened residual norm NOT preserved (use_cov={use_cov})!",
        )
        k_low = int(np.sum((qs["q_work"] * rg_o) <= 1.25))
        if (qs["q_work"].size - k_low) < 6:
            k_low = min(4, qs["q_work"].size // 3)
        require(
            bool(np.allclose(I_scr[:k_low], sim_ok["I_work_obs"][:k_low], rtol=1e-12, atol=1e-11)),
            f"Low-q Guinier points altered by SAXS scramble (use_cov={use_cov})!",
        )

    # Strongly heteroscedastic test: sigma varies 100x across q -> whitened/un-whitened scramble
    # MUST keep |r_scr(q) / sigma(q)| bounded on the exact same scale (NOT transplanting 100x amplitude!)
    q_w = qs["q_work"]
    sig_het = np.linspace(100.0, 1.0, q_w.size)  # 100x heteroscedasticity!
    rng_h = np.random.Generator(np.random.PCG64(666))
    y_het = 2.0e5 * np.exp(-((q_w ** 2) * (15.0 ** 2)) / 3.0) + 500.0 + sig_het * rng_h.standard_normal(q_w.size)
    st_het, y_het_scr = build_legal_scrambled_saxs_curve("THET", "SPEC", q_w, y_het, sig_het)
    require(st_het == "LEGAL_SCRAMBLE" and y_het_scr is not None, "Heteroscedastic SAXS scramble failed.")
    rg_h = estimate_rg_working_block(q_w, y_het, sig_het)
    require(rg_h is not None, "Heteroscedastic Rg failed.")
    b_h = np.exp(-((q_w ** 2) * (rg_h ** 2)) / 3.0)
    des_h = np.column_stack([b_h, np.ones_like(q_w)])
    w_h = 1.0 / sig_het
    c_h, _, _, _ = np.linalg.lstsq(des_h * w_h[:, None], y_het * w_h, rcond=None)
    env_h = c_h[0] * b_h + c_h[1]
    z_het_orig = (y_het - env_h) / sig_het
    z_het_scr = (y_het_scr - env_h) / sig_het
    # Max high-q raw residual amplitude MUST remain O(sigma_high_q), NOT 100x blown up!
    require(
        float(np.max(np.abs(z_het_scr))) <= float(np.max(np.abs(z_het_orig))) + 1e-9,
        "Heteroscedastic variance profile was NOT preserved by SAXS scramble!",
    )

    # Pure background -> MUST fail SAXS scramble legality
    sim_flat = simulate_saxs_observation(
        I_full, qs, np.random.Generator(np.random.PCG64(607)), pure_background=True
    )
    st_bad, _ = build_legal_scrambled_saxs_curve(
        "T01", "SPEC1", qs["q_work"], sim_flat["I_work_obs"], sim_flat["sigma_work_public"]
    )
    require(st_bad == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", "Pure background must fail SAXS scramble legality.")


# ---------------------------------------------------------------------------
# TEST 7: A1.5 Conditional Mixture Entropy MI Regressions + Prefix-Conditioned Invariance
# ---------------------------------------------------------------------------
def test_07_mixture_entropy_mi_and_prefix_conditioned_invariance() -> None:
    # --- 7a. A1.5 Codex #1 §455.3 #5 Exact Mixture Conditional Entropy Regressions ---
    # (i) Identical equal-weight mixture {6, 26}, sigma=1 on BOTH candidates -> MI == 0 (< 1e-12),
    #     strictly less than distinguishable 10 vs 12!
    mi_ident = expected_mutual_information_from_mixtures_quadrature(
        posterior_weights=[0.5, 0.5],
        candidate_mixture_means=[[6.0, 26.0], [6.0, 26.0]],
        sigma=1.0,
    )
    mi_dist = expected_mutual_information_from_mixtures_quadrature(
        posterior_weights=[0.5, 0.5],
        candidate_mixture_means=[[10.0], [12.0]],
        sigma=1.0,
    )
    require(abs(mi_ident) < 1e-12, f"A1.5 VIOLATION: identical mixture {{6,26}} MI={mi_ident}, expected 0.0!")
    require(mi_ident < mi_dist and mi_dist > 0.30, f"A1.5 VIOLATION: distinguishable 10 vs 12 MI={mi_dist}!")

    # (ii) Posterior (0.99, 0.01) -> H(C) = 0.056001534... nats; 0 <= I(C; Y) <= H(C) ALWAYS!
    h_99_01 = -(0.99 * math.log(0.99) + 0.01 * math.log(0.01))
    require(abs(h_99_01 - 0.056001534354847345) < 1e-12, "H(0.99, 0.01) check.")
    for means_pair, label in [
        ([[6.0, 26.0], [6.0, 26.0]], "identical_bimodal"),
        ([[6.0], [26.0]], "well_separated"),
        ([[6.0, 26.0], [6.0, 16.0]], "partial_overlap"),
        ([[10.0, 14.0, 20.0], [12.0, 18.0, 24.0]], "trimodal"),
    ]:
        mi_val = expected_mutual_information_from_mixtures_quadrature([0.99, 0.01], means_pair, sigma=1.0)
        require(
            0.0 <= mi_val <= h_99_01 + 1e-15,
            f"A1.5 VIOLATION ({label}): MI={mi_val} outside [0, H(C)={h_99_01}]!",
        )

    # (iii) Copy-permutation invariance (swapping order of copy means -> bit-exact identical MI)
    mi_p1 = expected_mutual_information_from_mixtures_quadrature(
        [0.4, 0.6], [[6.0, 26.0], [10.0, 22.0]], sigma=1.2
    )
    mi_p2 = expected_mutual_information_from_mixtures_quadrature(
        [0.4, 0.6], [[26.0, 6.0], [22.0, 10.0]], sigma=1.2
    )
    require(mi_p1 == mi_p2, f"Copy-permutation invariance violated in MI: {mi_p1} != {mi_p2}")

    # (iv) Ranking monotonicity with separation
    mi_seq = [
        expected_mutual_information_from_mixtures_quadrature([0.5, 0.5], [[10.0], [10.0 + sep]], sigma=1.0)
        for sep in (0.0, 1.0, 2.0, 4.0, 10.0)
    ]
    for idx in range(len(mi_seq) - 1):
        require(mi_seq[idx] < mi_seq[idx + 1], f"MI monotonicity failed: {mi_seq}")

    # --- 7b. Prefix-Conditioned Transcript Invariance Across ALL 12 Budgets ---
    qs = build_q_split()

    def _make_4cand_atoms(d_q0: float, d_q1: float, d_q2: float) -> List[Dict[str, Any]]:
        return [
            {"chain_id": "P", "chain_type": "protein", "res_id": 1, "atom_name": "CA", "element": "C", "coord": [0.0, 0.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 2, "atom_name": "CA", "element": "N", "coord": [0.0, 20.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 3, "atom_name": "CA", "element": "O", "coord": [0.0, 40.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 4, "atom_name": "CA", "element": "C", "coord": [0.0, 60.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 1, "atom_name": "P", "element": "P", "coord": [d_q0, 0.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 2, "atom_name": "P", "element": "P", "coord": [d_q1, 20.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 3, "atom_name": "P", "element": "P", "coord": [d_q2, 40.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 4, "atom_name": "P", "element": "P", "coord": [16.0, 60.0, 0.0]},
        ]

    pool = [
        {"candidate_id": "C0", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(6.0, 6.0, 26.0)},
        {"candidate_id": "C1", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(6.0, 26.0, 26.0)},
        {"candidate_id": "C2", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(26.0, 26.0, 6.0)},
        {"candidate_id": "C3", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(26.0, 26.0, 26.0)},
    ]
    menu_specs = [
        {"query_key": "QK_3_DECOY", "prot_res_group": ["P:4"], "rna_res_group": ["R:4"], "expected_noise_sd": 1.0, "override_response_value": 16.0},
        {"query_key": "QK_0_SPLIT_HALF", "prot_res_group": ["P:1"], "rna_res_group": ["R:1"], "expected_noise_sd": 1.0, "override_response_value": 6.0},
        {"query_key": "QK_1_SPLIT_C0C1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "expected_noise_sd": 1.0, "override_response_value": 6.0},
        {"query_key": "QK_2_SPLIT_C2C3", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.0, "override_response_value": 6.0},
    ]
    gt_dummy = {
        PRIMARY_TIMEPOINT: {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.8 if c["candidate_id"] == "C0" else 0.2} for c in pool},
        "raw_before_localrel": {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.8 if c["candidate_id"] == "C0" else 0.2} for c in pool},
    }
    bundle_a, wobs_a = generate_oracle_and_working_bundle(
        master_seed=999,
        family_id="FAM_SYN_01",
        scenario_id="SCEN_AMBIG",
        rep_id=0,
        anon_target_id="T_AMBIG_01",
        scenario_spec_id="SPEC_STD_V2",
        true_atoms=pool[0]["atoms"],
        true_candidate_id="C0",
        loc_obs_specs=[],
        query_menu_specs=menu_specs,
        ground_truth_eval=gt_dummy,
        q_split=qs,
        noise_cfg={"pure_background": True, "bg_true": 20.0},
    )

    allowed_keys = [m["query_key"] for m in wobs_a["query_menu_blind_keys"]]
    dec_a = run_blind_solver_batch(
        [(wobs_a, pool, SealedQueryProxyFactory("T_AMBIG_01", bundle_a["potential_response_table"], allowed_keys))]
    )
    sha_a = dec_a["operational_metadata"]["deterministic_payload_sha256"]
    bres_a = dec_a["deterministic_payload"]["targets"][0]["budget_results"]

    require(tuple(bres_a.keys()) == ALL_12_BUDGET_KEYS, "Expected all 12 budget keys.")
    arm4_k2_a = [s["query_key"] for s in bres_a["Arm 4 (K=2)"]["query_transcript"]]
    arm4_fix_k2_a = [s["query_key"] for s in bres_a["Arm 4_fixed (K=2)"]["query_transcript"]]
    require(arm4_k2_a == ["QK_0_SPLIT_HALF", "QK_1_SPLIT_C0C1"], f"Unexpected Arm 4 (K=2): {arm4_k2_a}")
    require(arm4_fix_k2_a == ["QK_3_DECOY", "QK_0_SPLIT_HALF"], f"Unexpected Arm 4_fixed (K=2): {arm4_fix_k2_a}")

    # Mutate q_hold, hidden truth, ground-truth utilities -> bit-exact SHA match
    bundle_b = copy.deepcopy(bundle_a)
    bundle_b["I_hold_obs"] = [v + 999.0 for v in bundle_b["I_hold_obs"]]
    bundle_b["q_hold_grid"] = [v + 0.5 for v in bundle_b["q_hold_grid"]]
    bundle_b["hidden_params"]["true_candidate_id"] = "C3"
    bundle_b["ground_truth_eval"][PRIMARY_TIMEPOINT]["C0"]["pr_dockq"] = 0.01
    dec_b = run_blind_solver_batch(
        [(wobs_a, pool, SealedQueryProxyFactory("T_AMBIG_01", bundle_b["potential_response_table"], allowed_keys))]
    )
    require(
        sha_a == dec_b["operational_metadata"]["deterministic_payload_sha256"],
        "Sealed q_hold / hidden-label mutation altered solver output!",
    )

    # Mutate UNQUERIED potential_response_table entries for Arm 4 (K=2) -> bit-exact match
    table_unq = copy.deepcopy(bundle_b["potential_response_table"])
    for qk in allowed_keys:
        if qk not in set(arm4_k2_a):
            table_unq[qk] = standardize_query_response(qk, "OK", 123.456)
    dec_unq = solve_target_all_12_budgets(
        wobs_a, pool, SealedQueryProxyFactory("T_AMBIG_01", table_unq, allowed_keys)
    )
    require(
        canonical_json_bytes(dec_unq["budget_results"]["Arm 4 (K=2)"])
        == canonical_json_bytes(bres_a["Arm 4 (K=2)"]),
        "Mutating unqueried table entries altered Arm 4 (K=2)!",
    )

    # Mutate delivered answer #1 -> adaptive Arm 4 (K=2) switches Q2 to QK_2, prefix & fixed/rand unchanged
    table_c = copy.deepcopy(bundle_a["potential_response_table"])
    table_c["QK_0_SPLIT_HALF"] = standardize_query_response("QK_0_SPLIT_HALF", "OK", 26.0)
    dec_c = run_blind_solver_batch(
        [(wobs_a, pool, SealedQueryProxyFactory("T_AMBIG_01", table_c, allowed_keys))]
    )
    bres_c = dec_c["deterministic_payload"]["targets"][0]["budget_results"]
    arm4_k2_c = [s["query_key"] for s in bres_c["Arm 4 (K=2)"]["query_transcript"]]
    require(arm4_k2_c == ["QK_0_SPLIT_HALF", "QK_2_SPLIT_C2C3"], f"Expected adaptive switch to QK_2: {arm4_k2_c}")
    require(
        [s["query_key"] for s in bres_c["Arm 4_fixed (K=2)"]["query_transcript"]] == arm4_fix_k2_a,
        "Arm 4_fixed must NOT adapt to response #1!",
    )
    for non_q in ("Arm 0", "Arm 0p", "Arm 1", "Arm 1c", "Arm 2", "Arm 3"):
        require(
            canonical_json_bytes(bres_c[non_q]) == canonical_json_bytes(bres_a[non_q]),
            f"Query response leaked into non-query arm {non_q}!",
        )


# ---------------------------------------------------------------------------
# TEST 8: A1.6 Real Multi-Process Isolation, Trusted Proxy Enforcement & Schema Validator
# ---------------------------------------------------------------------------
def test_08_real_multiprocess_isolation_trusted_proxy_and_schema() -> None:
    qs = build_q_split()
    py_flags = _active_child_python_flags()

    # Build a clean 2-target synthetic study (including EMPTY & UNAVAILABLE query responses!)
    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)
    pool_sha = compute_blind_pool_sha256(pool)
    gt_eval = {
        PRIMARY_TIMEPOINT: {
            c["candidate_id"]: {
                "status": "MEASURED",
                "pr_dockq": 0.90 if c["candidate_id"] == "CAND_00_TRUE" else 0.20,
            }
            for c in pool
        },
        "raw_before_localrel": {
            c["candidate_id"]: {
                "status": "MEASURED",
                "pr_dockq": 0.85 if c["candidate_id"] == "CAND_00_TRUE" else 0.20,
            }
            for c in pool
        },
    }
    sealed, wobs = generate_oracle_and_working_bundle(
        master_seed=808,
        family_id="FAM_MP_01",
        scenario_id="SCEN_01",
        rep_id=0,
        anon_target_id="T_MP_01",
        scenario_spec_id="SPEC_MP_V2",
        true_atoms=true_atoms,
        true_candidate_id="CAND_00_TRUE",
        loc_obs_specs=[
            {"obs_id": "O1", "source_id": "S1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "status": "OK"}
        ],
        query_menu_specs=[
            {"query_key": "QK_A", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.0, "sealed_status": "OK"},
            {"query_key": "QK_B_EMP", "prot_res_group": ["P:5"], "rna_res_group": ["R:4"], "expected_noise_sd": 1.0, "sealed_status": "EMPTY"},
            {"query_key": "QK_C_UNAV", "prot_res_group": ["P:6"], "rna_res_group": ["R:5"], "expected_noise_sd": 1.0, "sealed_status": "UNAVAILABLE"},
        ],
        ground_truth_eval=gt_eval,
        q_split=qs,
        blind_pool_sha256=pool_sha,
    )
    roster = build_enrolled_roster_from_study([(sealed, wobs, pool, 1.0)], [])

    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        d_oracle = root / "oracle_gen"
        d_pool = root / "pool_gen"
        d_public = root / "public_inputs"
        d_solver = root / "blind_solver"
        d_eval = root / "locked_eval"
        for d in (d_oracle, d_pool, d_public, d_solver, d_eval):
            d.mkdir()

        # Restrict oracle vault directory & sealed files (0700 / 0400)
        os.chmod(d_oracle, 0o700)
        sealed_bundles_path = d_oracle / "sealed_bundles.json"
        sealed_tables_path = d_oracle / "potential_response_tables.json"
        proxy_audit_path = d_oracle / "proxy_audit_log.json"

        sealed_bundles_path.write_bytes(canonical_json_bytes([sealed]))
        sealed_tables_path.write_bytes(
            canonical_json_bytes(
                {
                    "T_MP_01": {
                        "potential_response_table": sealed["potential_response_table"],
                        "allowed_query_keys": [m["query_key"] for m in wobs["query_menu_blind_keys"]],
                    }
                }
            )
        )
        os.chmod(sealed_bundles_path, 0o400)
        os.chmod(sealed_tables_path, 0o400)

        # Write read-only public inputs (0444) and pre-locked roster (0444)
        wobs_path = d_public / "working_obs_list.json"
        pools_path = d_public / "blind_pools.json"
        roster_path = d_eval / "enrolled_roster.json"
        wobs_path.write_bytes(canonical_json_bytes([wobs]))
        pools_path.write_bytes(canonical_json_bytes({"T_MP_01": pool}))
        roster_path.write_bytes(canonical_json_bytes(roster))
        (d_pool / "pool_manifest.json").write_bytes(canonical_json_bytes({"T_MP_01": pool_sha}))
        for p in (wobs_path, pools_path, roster_path):
            os.chmod(p, 0o444)

        # Record pre-run SHA-256 immutability digests of read-only inputs & sealed vault
        pre_hashes = {
            "wobs": sha256_canonical(json.loads(wobs_path.read_text(encoding="utf-8"))),
            "pools": sha256_canonical(json.loads(pools_path.read_text(encoding="utf-8"))),
            "sealed": sha256_canonical(json.loads(sealed_bundles_path.read_text(encoding="utf-8"))),
            "roster": sha256_canonical(json.loads(roster_path.read_text(encoding="utf-8"))),
        }

        # Verify non-root EACCES if not UID 0; honestly disclose UID 0 DAC bypass if root
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            require_raises(PermissionError, wobs_path.write_bytes, b"tamper")

        # 8a. Launch REAL separate OS subprocesses: trusted proxy-server <-> unprivileged blind_solver!
        solver_out_path = d_solver / "solver_decisions.json"
        s2p_r, s2p_w = os.pipe()
        p2s_r, p2s_w = os.pipe()
        proxy_cmd = [
            sys.executable,
            *py_flags,
            str(TRACK_A_DIR / "card9_oracle_and_ipc_v2.py"),
            "proxy-server",
            "--sealed-tables",
            str(sealed_tables_path),
            "--audit-log",
            str(proxy_audit_path),
        ]
        solver_cmd = [
            sys.executable,
            *py_flags,
            str(TRACK_A_DIR / "card9_blind_solver_v2.py"),
            "--working-obs",
            str(wobs_path),
            "--blind-pools",
            str(pools_path),
            "--output-file",
            str(solver_out_path),
            "--proxy-mode",
            "stdio",
        ]
        proxy_proc = subprocess.Popen(
            proxy_cmd,
            stdin=s2p_r,
            stdout=p2s_w,
            stderr=subprocess.PIPE,
            cwd=str(d_oracle),
            close_fds=True,
        )
        solver_proc = subprocess.Popen(
            solver_cmd,
            stdin=p2s_r,
            stdout=s2p_w,
            stderr=subprocess.PIPE,
            cwd=str(d_solver),
            close_fds=True,
        )
        # Close parent copies of pipe FDs immediately so EOF propagates cleanly
        for fd in (s2p_r, s2p_w, p2s_r, p2s_w):
            os.close(fd)

        _, solver_err = solver_proc.communicate(timeout=120)
        _, proxy_err = proxy_proc.communicate(timeout=120)
        require(solver_proc.returncode == 0, f"blind_solver subprocess failed: {solver_err.decode()}")
        require(proxy_proc.returncode == 0, f"proxy-server subprocess failed: {proxy_err.decode()}")

        decisions = json.loads(solver_out_path.read_text(encoding="utf-8"))
        audit_log = json.loads(proxy_audit_path.read_text(encoding="utf-8"))
        solver_pid = int(decisions["operational_metadata"]["solver_pid"])
        proxy_pid = int(audit_log["server_pid"])
        require(
            len({os.getpid(), solver_pid, proxy_pid}) == 3,
            f"Expected 3 distinct OS PIDs (parent, solver, proxy), got {(os.getpid(), solver_pid, proxy_pid)}",
        )
        require(
            int(decisions["operational_metadata"]["proxy_server_pid"]) == proxy_pid,
            "Proxy server PID mismatch between solver and audit log.",
        )

        # Freeze solver_decisions.json read-only (0444) and verify pre/post immutability of inputs!
        os.chmod(solver_out_path, 0o444)
        require(
            sha256_canonical(json.loads(wobs_path.read_text(encoding="utf-8"))) == pre_hashes["wobs"]
            and sha256_canonical(json.loads(pools_path.read_text(encoding="utf-8"))) == pre_hashes["pools"]
            and sha256_canonical(json.loads(sealed_bundles_path.read_text(encoding="utf-8"))) == pre_hashes["sealed"]
            and sha256_canonical(json.loads(roster_path.read_text(encoding="utf-8"))) == pre_hashes["roster"],
            "Read-only input / sealed vault immutability violated during blind_solver execution!",
        )

        # Verify workspace separation & modes
        ver = verify_role_workspace_separation(
            d_oracle,
            d_pool,
            d_solver,
            d_eval,
            require_oracle_dir_mode=0o700,
            require_readonly_dirs=[d_public],
        )
        require(ver["status"] == "VERIFIED" and ver["four_way_kernel_uid_isolation_claimed"] is False, "Workspace check failed.")

        # 8b. Launch REAL separate OS subprocess for locked_eval CLI!
        eval_out_path = d_eval / "locked_eval_report.json"
        eval_cmd = [
            sys.executable,
            *py_flags,
            str(TRACK_A_DIR / "card9_locked_eval_v2.py"),
            "--roster",
            str(roster_path),
            "--sealed-bundles",
            str(sealed_bundles_path),
            "--solver-decisions",
            str(solver_out_path),
            "--working-obs",
            str(wobs_path),
            "--blind-pools",
            str(pools_path),
            "--proxy-audit-log",
            str(proxy_audit_path),
            "--output-file",
            str(eval_out_path),
        ]
        eval_proc = subprocess.run(
            eval_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(d_eval), close_fds=True, timeout=120
        )
        require(eval_proc.returncode == 0, f"locked_eval subprocess failed: {eval_proc.stderr.decode()}")
        eval_rep = json.loads(eval_out_path.read_text(encoding="utf-8"))
        require(
            eval_rep["cryptographic_bindings"]["recomputed_from_canonical_json"] is True
            and eval_rep["cryptographic_bindings"]["proxy_audit_cross_verified"] is True,
            f"Multi-process locked_eval verification failed: {eval_rep['cryptographic_bindings']}",
        )

        # 8c. Adversarial Trusted Proxy Subprocess Policy Tests:
        #     - Ignores caller requested_quota_K=99 and enforces authoritative K=1
        #     - Rejects Arm 4_fixed missing precommitted_keys
        #     - Rejects Arm 4_fixed deviation from precommitted_keys
        #     - Delivers & logs EMPTY and UNAVAILABLE fixed-length frames + rejected events!
        adv_audit_path = d_oracle / "adv_proxy_audit.json"
        adv_proxy = subprocess.Popen(
            [
                sys.executable,
                *py_flags,
                str(TRACK_A_DIR / "card9_oracle_and_ipc_v2.py"),
                "proxy-server",
                "--sealed-tables",
                str(sealed_tables_path),
                "--audit-log",
                str(adv_audit_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            close_fds=True,
        )
        require(adv_proxy.stdin is not None and adv_proxy.stdout is not None, "Adv proxy pipes missing.")
        adv_client = PipeQueryProxyClient(adv_proxy.stdout, adv_proxy.stdin, fixed_bytes=128)
        adv_pid = adv_client.ping()
        require(adv_pid != os.getpid(), "Adv proxy must be a separate process.")

        # Hostile quota override request (asks for K=99 on Arm 4 (K=1)!) -> proxy enforces K=1!
        s_k1 = adv_client.open_session("T_MP_01", "Arm 4 (K=1)", requested_quota_K=99)
        require(s_k1.quota_K == 1, f"Trusted proxy MUST ignore caller quota 99; got {s_k1.quota_K}")
        r_emp = s_k1.query("QK_B_EMP")
        require(r_emp["status"] == "EMPTY" and r_emp["reading_value_or_none"] is None, "EMPTY query response failed.")
        require_raises(ValueError, s_k1.query, "QK_A")  # Quota K=1 exceeded!

        # Duplicate session rejected
        require_raises(ValueError, adv_client.open_session, "T_MP_01", "Arm 4 (K=1)")
        # Unauthorized strategy rejected
        require_raises(ValueError, adv_client.open_session, "T_MP_01", "Arm 3")
        # Arm 4_fixed WITHOUT precommitted_keys rejected BEFORE opening!
        require_raises(ValueError, adv_client.open_session, "T_MP_01", "Arm 4_fixed (K=2)")

        # Arm 4_fixed WITH precommitted_keys -> enforces exact order, rejects deviation!
        s_fix = adv_client.open_session(
            "T_MP_01", "Arm 4_fixed (K=2)", precommitted_keys=["QK_C_UNAV", "QK_A"]
        )
        r_unav = s_fix.query("QK_C_UNAV")
        require(
            r_unav["status"] == "UNAVAILABLE" and r_unav["reading_value_or_none"] is None,
            "UNAVAILABLE response failed.",
        )
        # Attempt to deviate at step 2 from precommitted QK_A -> QK_B_EMP -> REJECTED!
        require_raises(ValueError, s_fix.query, "QK_B_EMP")

        adv_client.shutdown()
        _, adv_err = adv_proxy.communicate(timeout=60)
        require(adv_proxy.returncode == 0, f"Adv proxy failed: {adv_err}")

        adv_audit = json.loads(adv_audit_path.read_text(encoding="utf-8"))
        event_names = {ev["event"] for ev in adv_audit["audit_events"]}
        for required_ev in (
            "CALLER_QUOTA_OVERRIDE_IGNORED",
            "QUERY_DELIVERED_EMPTY",
            "QUERY_DELIVERED_UNAVAILABLE",
            "QUERY_REJECTED_QUOTA_EXCEEDED",
            "SESSION_REJECTED_DUPLICATE",
            "SESSION_REJECTED_UNAUTHORIZED_STRATEGY",
            "SESSION_REJECTED_MISSING_PRECOMMIT",
            "QUERY_REJECTED_PRECOMMIT_VIOLATION",
        ):
            require(
                required_ev in event_names,
                f"Trusted proxy audit log missing required event {required_ev!r}: {sorted(event_names)}",
            )

        # Workspace leak detection
        (d_solver / "sealed_oracle_leak.json").write_bytes(b"{}")
        require_raises(ValueError, verify_role_workspace_separation, d_oracle, d_pool, d_solver, d_eval)

    # 8d. Strict nested-whitelist schema validator rejections & exact 128-byte framing
    validate_working_obs_strict(wobs)
    for mutate_fn in [
        lambda w: w.__setitem__("q_hold_grid", [0.3, 0.35]),
        lambda w: w["loc_work_obs"][0].__setitem__("true_distance", 5.0),
        lambda w: w.__setitem__("scenario_spec_id", "SPEC_ENANTIOMORPH_NULL"),
        lambda w: w["I_work"].__setitem__(0, float("nan")),
        lambda w: w["sigma_work"].__setitem__(0, 0.0),
        lambda w: w.__setitem__("I_work", w["I_work"][:-1]),
        lambda w: w["query_menu_blind_keys"].append(copy.deepcopy(w["query_menu_blind_keys"][0])),
    ]:
        bad_w = copy.deepcopy(wobs)
        mutate_fn(bad_w)
        require_raises(ValueError, validate_working_obs_strict, bad_w)

    f_ok = serialize_fixed_length_response(standardize_query_response("QK_A", "OK", 12.345), fixed_bytes=128)
    f_emp = serialize_fixed_length_response(standardize_query_response("QK_A", "EMPTY", None), fixed_bytes=128)
    require(len(f_ok) == 128 and len(f_emp) == 128, "Fixed-length frame size mismatch.")
    require(deserialize_fixed_length_response(f_emp, 128)["reading_value_or_none"] is None, "EMPTY roundtrip failed.")


# ---------------------------------------------------------------------------
# TEST 9: A1.1 + A1.2 + A1.3 + A1.7 + A1.8 Locked Evaluator & Avec.py Regressions
# ---------------------------------------------------------------------------
def _make_family_record(
    fid: str,
    util_by_arm: Dict[str, Dict[str, Any]],
    weight: Any = "1",
    attach_event_keys: bool = True,
) -> Dict[str, Any]:
    tp_map: Dict[str, Dict[str, Any]] = {}
    for arm, rec in util_by_arm.items():
        r = dict(rec)
        if attach_event_keys and "event_key" not in r:
            r["event_key"] = (f"T_{fid}", "S1", 0, f"CID_{arm}", PRIMARY_TIMEPOINT, f"EV_{arm}")
        tp_map[arm] = r
    return {
        "family_id": fid,
        "cells": [
            {
                "scenario_id": "S1",
                "rep_id": 0,
                "weight": weight,
                "utilities": {
                    PRIMARY_TIMEPOINT: tp_map,
                    "raw_before_localrel": copy.deepcopy(tp_map),
                },
            }
        ],
    }


def test_09_locked_evaluator_roster_joint_completion_unidentifiable_and_avec() -> None:
    # --- 9a. G = 0 -> NO_ESTIMAND ---
    res_g0 = evaluate_paired_comparison([], "Arm 3", "Arm 1")
    require(res_g0["elementary_status"] == "NO_ESTIMAND" and res_g0["G"] == 0, "G=0 failed.")
    require(run_single_chain_6step_gatekeeping([])["status"] == "NO_ESTIMAND", "G=0 chain failed.")

    # --- 9b. A1.7 ALL Avec.py Exact Zero-Tolerance Fixed-Point Sign-Flip Regressions! ---
    # Regression 1: H = (1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7) with 7th = 0 vs 0.9e-12!
    h_with_0 = [1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7, 0.0]
    h_with_tiny = [1.22e-12, 0.5, 0.5, 0.5, 0.5, 0.7, 0.9e-12]
    t_with_0 = exact_two_sided_sign_flip_test(h_with_0)
    t_with_tiny = exact_two_sided_sign_flip_test(h_with_tiny)
    require(
        t_with_0["m"] == 6 and t_with_0["p_value_fraction"] == "1/32" and t_with_0["tau0"] == 0 and t_with_0["tau_tie"] == 0,
        f"Avec regression (7th=0) failed: {t_with_0}",
    )
    require(
        t_with_tiny["m"] == 7 and t_with_tiny["p_value_fraction"] == "1/64",
        f"Avec regression (7th=0.9e-12) failed: {t_with_tiny}",
    )
    require(t_with_tiny["p_value"] <= t_with_0["p_value"], "Monotonicity violated on Avec regression!")

    # Box with L = h_with_0 and H = h_with_tiny -> exact p_best = 1/64 <= p_wc = 1/32!
    fams_avec_box = []
    for idx, (lo_v, hi_v) in enumerate(zip(h_with_0, h_with_tiny)):
        if lo_v == hi_v:
            rec_a = {"status": "MEASURED", "pr_dockq": lo_v, "event_key": (f"TA{idx}", "S1", 0, "CA", PRIMARY_TIMEPOINT, "E1")}
            rec_b = {"status": "MEASURED", "pr_dockq": 0.0, "event_key": (f"TA{idx}", "S1", 0, "CB", PRIMARY_TIMEPOINT, "E2")}
            fams_avec_box.append(_make_family_record(f"FA{idx}", {"Arm 3": rec_a, "Arm 1": rec_b}))
        else:
            # Weight = 0.9e-12 on UNKNOWN cell -> [0, 0.9e-12], weight = 1 - 0.9e-12 on exact 0 cell!
            w_u = to_exact_fraction("0.9e-12")
            w_z = Fraction(1, 1) - w_u
            fams_avec_box.append(
                {
                    "family_id": f"FA{idx}",
                    "cells": [
                        {
                            "scenario_id": "S1",
                            "rep_id": 0,
                            "weight": w_u,
                            "utilities": {
                                PRIMARY_TIMEPOINT: {
                                    "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": (f"TA{idx}", "S1", 0, "CA", PRIMARY_TIMEPOINT, "E1")},
                                    "Arm 1": {"status": "MEASURED", "pr_dockq": 0.0, "event_key": (f"TA{idx}", "S1", 0, "CB", PRIMARY_TIMEPOINT, "E2")},
                                }
                            },
                        },
                        {
                            "scenario_id": "S2",
                            "rep_id": 0,
                            "weight": w_z,
                            "utilities": {
                                PRIMARY_TIMEPOINT: {
                                    "Arm 3": {"status": "MEASURED", "pr_dockq": 0.0, "event_key": (f"TA{idx}", "S2", 0, "C0", PRIMARY_TIMEPOINT, "E3")},
                                    "Arm 1": {"status": "MEASURED", "pr_dockq": 0.0, "event_key": (f"TA{idx}", "S2", 0, "C0", PRIMARY_TIMEPOINT, "E3")},
                                }
                            },
                        },
                    ],
                }
            )
    comp_avec = evaluate_paired_comparison(fams_avec_box, "Arm 3", "Arm 1")
    require(
        comp_avec["p_best_fraction"] == "1/64"
        and comp_avec["p_wc_fraction"] == "1/32"
        and comp_avec["p_best"] <= comp_avec["p_wc"]
        and comp_avec["bound_classification"] == "EXACT_JOINT_PRODUCT_BOX",
        f"Avec box [L, H] exact extrema failed: {comp_avec}",
    )

    # Regression 2: 500 interior-point + vertex + zero-collapsed checks across positive product boxes
    # (including negative L_g < 0 < H_g with sum(L) > 0)!
    rng_box = np.random.Generator(np.random.PCG64(4555))
    L_box = [Fraction(-1, 10), Fraction(0, 1), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10), Fraction(5, 10), Fraction(6, 10)]
    H_box = [Fraction(3, 10), Fraction(4, 10), Fraction(5, 10), Fraction(6, 10), Fraction(7, 10), Fraction(8, 10), Fraction(9, 10)]
    require(sum(L_box) > 0, "Positive product box check.")
    p_L_box = Fraction(exact_two_sided_sign_flip_test(L_box)["p_value_fraction"])
    p_H_box = Fraction(exact_two_sided_sign_flip_test(H_box)["p_value_fraction"])
    require(p_H_box <= p_L_box, f"Box monotonicity violated: p(H)={p_H_box} > p(L)={p_L_box}")

    # Test zero-collapsed vector z_box (sets zero-crossing blocks to 0)
    z_box = [Fraction(0, 1) if (lo <= 0 <= hi) else lo for lo, hi in zip(L_box, H_box)]
    p_z_box = Fraction(exact_two_sided_sign_flip_test(z_box)["p_value_fraction"])
    require(p_H_box <= p_z_box <= p_L_box, f"Zero-collapsed check failed: {p_H_box} <= {p_z_box} <= {p_L_box}")

    for _ in range(500):
        d_int = [
            lo + Fraction(int(rng_box.integers(0, 1001)), 1000) * (hi - lo)
            for lo, hi in zip(L_box, H_box)
        ]
        p_d = Fraction(exact_two_sided_sign_flip_test(d_int)["p_value_fraction"])
        require(
            p_H_box <= p_d <= p_L_box,
            f"Interior point violated exact box extrema theorem! p(H)={p_H_box}, p(d)={p_d}, p(L)={p_L_box}",
        )

    # Regression 3: Zero-crossing box (sum(L) <= 0 < sum(H)) -> p_wc == 1.0 & exact zero-sum interior achieves p == 1.0!
    fams_zc = []
    for idx in range(6):
        fams_zc.append(
            _make_family_record(
                f"FZC{idx}",
                {
                    "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None},
                    "Arm 1": {"status": "MEASURED", "pr_dockq": 0.4},
                },
            )
        )
    comp_zc = evaluate_paired_comparison(fams_zc, "Arm 3", "Arm 1")
    require(
        comp_zc["direction_ok"] is False
        and comp_zc["p_wc_fraction"] == "1/1"
        and comp_zc["p_best_fraction"] == "1/32"
        and comp_zc["elementary_status"] in ("FAIL_DIRECTION", "UNTESTABLE_INSUFFICIENT_M"),
        f"Zero-crossing box failed: {comp_zc}",
    )
    # Exact zero-sum interior point inside [-0.4, +0.6]^6 achieves p == 1.0!
    require(exact_two_sided_sign_flip_test([0.0] * 6)["p_value_fraction"] == "1/1", "Zero-sum interior point p!=1.")

    # Regression 4: Endpoints, exact ties & 1e-13 near-ties (tau_tie = 0), and arbitrary-precision int (> 2^62)
    require(exact_two_sided_sign_flip_test([0.0, 0.0, 0.0])["p_value_fraction"] == "1/1", "All-zero failed.")
    require(exact_two_sided_sign_flip_test([0.5, 0.0, 0.0])["p_value_fraction"] == "1/1", "m=1 failed.")
    t_exact_tie = exact_two_sided_sign_flip_test([1.0, 1.0, 2.0, 2.0, 2.0, -2.0])
    t_above = exact_two_sided_sign_flip_test([1.0, 1.0, 2.0, 2.0, 2.0, -2.0 + 1e-13])
    t_below = exact_two_sided_sign_flip_test([1.0, 1.0, 2.0, 2.0, 2.0, -2.0 - 1e-13])
    require(
        Fraction(t_above["p_value_fraction"]) < Fraction(t_exact_tie["p_value_fraction"])
        and Fraction(t_exact_tie["p_value_fraction"]) <= Fraction(t_below["p_value_fraction"]),
        f"1e-13 near-tie resolution failed: above={t_above['p_value_fraction']}, tie={t_exact_tie['p_value_fraction']}, below={t_below['p_value_fraction']}",
    )
    # Arbitrary-precision Gray-code fallback (> 2^62 integer sum via distinct prime denominators)
    big_denom_diffs = [
        Fraction(1, 1000000007),
        Fraction(1, 1000000009),
        Fraction(1, 1000000021),
        Fraction(1, 1000000033),
        Fraction(1, 1000000087),
        Fraction(1, 1000000093),
    ]
    t_big = exact_two_sided_sign_flip_test(big_denom_diffs)
    require(t_big["m"] == 6 and t_big["p_value_fraction"] == "1/32", f"Arbitrary-precision Gray code failed: {t_big}")

    # Regression 5: m_max = 22 exact enumeration cap -> m = 23 MUST fail closed, NEVER drop families!
    t_m23 = exact_two_sided_sign_flip_test([0.1] * 23, exact_max_m=22)
    require(
        t_m23["status"] == "EXACT_ENUM_CAP_EXCEEDED" and t_m23["G"] == 23 and t_m23["m"] == 23 and t_m23["p_value"] is None,
        f"m_max=22 cap did not fail closed: {t_m23}",
    )
    fams_23 = [
        _make_family_record(
            f"FCAP{i}",
            {
                "Arm 3": {"status": "MEASURED", "pr_dockq": 0.8},
                "Arm 1": {"status": "MEASURED", "pr_dockq": 0.2},
            },
        )
        for i in range(23)
    ]
    comp_cap = evaluate_paired_comparison(fams_23, "Arm 3", "Arm 1", exact_max_m=22)
    require(
        comp_cap["elementary_status"] == "EXACT_ENUM_CAP_EXCEEDED" and comp_cap["G"] == 23,
        f"Evaluator failed to preserve G=23 on cap exceeded: {comp_cap}",
    )

    # --- 9c. A1.2 Shared-Scoring-Event Joint Completion & Conservative Outer Bound Labeling ---
    # Shared unknown event (exact same 6-tuple event_key) cancels (+w - w = 0 -> [0, 0])!
    shared_ev = ("T_SH", "S1", 0, "CAND_SHARED", PRIMARY_TIMEPOINT, "FIXED_SLOT::CAND_SHARED")
    fam_shared = _make_family_record(
        "F_SHARED",
        {
            "Arm 4 (K=1)": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": shared_ev},
            "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": shared_ev},
        },
    )
    c_sh = evaluate_paired_comparison([fam_shared], "Arm 4 (K=1)", "Arm 3")
    require(
        c_sh["mean_L"] == 0.0
        and c_sh["mean_H"] == 0.0
        and c_sh["all_exact"] is True
        and c_sh["n_cancelled_shared_unknown_events"] == 1,
        f"A1.2 Shared-event `?` cancellation failed: {c_sh}",
    )

    # Distinct delivery_event_id on same candidate_id MUST NOT cancel!
    ev_1 = ("T_SH", "S1", 0, "CAND_SHARED", PRIMARY_TIMEPOINT, "RELAX_RUN_1")
    ev_2 = ("T_SH", "S1", 0, "CAND_SHARED", PRIMARY_TIMEPOINT, "RELAX_RUN_2")
    fam_distinct_ev = _make_family_record(
        "F_DIST_EV",
        {
            "Arm 4 (K=1)": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": ev_1},
            "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": ev_2},
        },
    )
    c_dist = evaluate_paired_comparison([fam_distinct_ev], "Arm 4 (K=1)", "Arm 3")
    require(
        c_dist["mean_L"] == -1.0 and c_dist["mean_H"] == 1.0 and c_dist["n_cancelled_shared_unknown_events"] == 0,
        f"Distinct delivery_event_id spuriously cancelled: {c_dist}",
    )

    # Unprovenanced / cross-family shared unknown event -> CONSERVATIVE_OUTER_BOUND!
    fam_unprov = _make_family_record(
        "F_UNPROV",
        {
            "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None},
            "Arm 1": {"status": "MEASURED", "pr_dockq": 0.5},
        },
        attach_event_keys=False,
    )
    c_unprov = evaluate_paired_comparison([fam_unprov], "Arm 3", "Arm 1")
    require(
        c_unprov["bound_classification"] == "CONSERVATIVE_OUTER_BOUND"
        and c_unprov["joint_attainability_proven"] is False,
        f"Unprovenanced bounds must be labeled CONSERVATIVE_OUTER_BOUND: {c_unprov}",
    )

    # Cross-family shared unknown event -> CONSERVATIVE_OUTER_BOUND!
    cross_ev = ("T_CROSS", "S1", 0, "C_X", PRIMARY_TIMEPOINT, "EV_SHARED_X")
    f_cross_1 = _make_family_record(
        "FC1",
        {
            "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": cross_ev},
            "Arm 1": {"status": "MEASURED", "pr_dockq": 0.2, "event_key": ("TC1", "S1", 0, "C1", PRIMARY_TIMEPOINT, "E1")},
        },
    )
    f_cross_2 = _make_family_record(
        "FC2",
        {
            "Arm 3": {"status": "UNKNOWN_UNMEASURED", "pr_dockq": None, "event_key": cross_ev},
            "Arm 1": {"status": "MEASURED", "pr_dockq": 0.3, "event_key": ("TC2", "S1", 0, "C2", PRIMARY_TIMEPOINT, "E2")},
        },
    )
    c_cross = evaluate_paired_comparison([f_cross_1, f_cross_2], "Arm 3", "Arm 1")
    require(
        c_cross["bound_classification"] == "CONSERVATIVE_OUTER_BOUND"
        and c_cross["joint_attainability_proven"] is False
        and len(c_cross["cross_family_shared_unknown_events"]) == 1,
        f"Cross-family shared unknown must be labeled CONSERVATIVE_OUTER_BOUND: {c_cross}",
    )

    # --- 9d. Exact §282 Gate IDs, Inference-Validity Gate, Step 6 IUT & A1.3 Control-Unidentifiable Halt ---
    def _build_6fam_chain(
        arm4_fixed_u: float = 0.78,
        arm4_rand_u: float = 0.76,
        arm2_u: float = 0.55,
        unident_arm2_idx: Optional[int] = None,
        unident_arm1c_idx: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        out = []
        for i in range(6):
            util = {
                "Arm 0": {"status": "MEASURED", "pr_dockq": 0.20},
                "Arm 0p": {"status": "MEASURED", "pr_dockq": 0.25},
                "Arm 1c": (
                    {"status": "CONTROL_UNIDENTIFIABLE", "control_status": "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", "pr_dockq": None}
                    if i == unident_arm1c_idx
                    else {"status": "MEASURED", "pr_dockq": 0.22}
                ),
                "Arm 1": {"status": "MEASURED", "pr_dockq": 0.50},
                "Arm 2": (
                    {"status": "CONTROL_UNIDENTIFIABLE", "control_status": "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", "pr_dockq": None}
                    if i == unident_arm2_idx
                    else {"status": "MEASURED", "pr_dockq": arm2_u}
                ),
                "Arm 3": {"status": "MEASURED", "pr_dockq": 0.72},
                "Arm 4_fixed (K=1)": {"status": "MEASURED", "pr_dockq": arm4_fixed_u},
                "Arm 4_rand (K=1)": {"status": "MEASURED", "pr_dockq": arm4_rand_u},
                "Arm 4 (K=1)": {"status": "MEASURED", "pr_dockq": 0.92},
                "Arm 4_fixed (K=2)": {"status": "MEASURED", "pr_dockq": arm4_fixed_u},
                "Arm 4_rand (K=2)": {"status": "MEASURED", "pr_dockq": arm4_rand_u},
                "Arm 4 (K=2)": {"status": "MEASURED", "pr_dockq": 0.95},
            }
            out.append(_make_family_record(f"F{i}", util))
        return out

    # Full 6-step pass + verify EXACT §282 Gate IDs!
    ch_pass = run_single_chain_6step_gatekeeping(_build_6fam_chain())
    gate_ids = [s["gate_id"] for s in ch_pass["steps"]]
    require(
        gate_ids == ["Gate 1", "Gate 2", "Gate 3a", "Gate 3b", "Gate 4a", "Gate 4b (Single IUT)"],
        f"Gate IDs do not match §282: {gate_ids}",
    )
    require(
        all(s["confirmatory_status"] == "PASS" for s in ch_pass["steps"])
        and ch_pass["claims"]["active_selection_attribution_k1_confirmed"] is True,
        "Full 6-step pass failed.",
    )

    # Inference-Validity Gate fallback -> finite-panel descriptive-only!
    ch_inv = run_single_chain_6step_gatekeeping(_build_6fam_chain(), inference_validity_passed=False)
    require(
        ch_inv["status"] == "DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY"
        and all(s["confirmatory_status"] == "DOWNGRADED_FINITE_PANEL_DESCRIPTIVE_ONLY" for s in ch_inv["steps"])
        and not any(ch_inv["claims"].values()),
        f"Inference-validity gate downgrade failed: {ch_inv}",
    )

    # A1.3 UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE on Arm 2 (Gate 2) -> CONTROL_UNIDENTIFIABLE (full G=6) & HALT!
    ch_u2 = run_single_chain_6step_gatekeeping(_build_6fam_chain(unident_arm2_idx=3))
    require(ch_u2["steps"][0]["confirmatory_status"] == "PASS", "Gate 1 should pass.")
    require(
        ch_u2["steps"][1]["confirmatory_status"] == "CONTROL_UNIDENTIFIABLE"
        and ch_u2["steps"][1]["comparison"]["G"] == 6
        and ch_u2["steps"][1]["comparison"]["unidentifiable_control_families"] == ["F3"],
        f"Gate 2 must halt as CONTROL_UNIDENTIFIABLE preserving G=6: {ch_u2['steps'][1]}",
    )
    for idx in (2, 3, 4, 5):
        require(
            ch_u2["steps"][idx]["confirmatory_status"] == "HALTED_BY_PRIOR_GATE",
            f"Step {idx+1} must halt after Gate 2 CONTROL_UNIDENTIFIABLE!",
        )
    require(not any(ch_u2["claims"].values()), "No claims allowed after Gate 2 halt.")

    # A1.3 UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE on Arm 1c (Gate 3b) -> CONTROL_UNIDENTIFIABLE (full G=6) & HALT!
    ch_u1c = run_single_chain_6step_gatekeeping(_build_6fam_chain(unident_arm1c_idx=4))
    require(
        ch_u1c["steps"][0]["confirmatory_status"] == "PASS"
        and ch_u1c["steps"][1]["confirmatory_status"] == "PASS"
        and ch_u1c["steps"][2]["confirmatory_status"] == "PASS"
        and ch_u1c["steps"][3]["confirmatory_status"] == "CONTROL_UNIDENTIFIABLE"
        and ch_u1c["steps"][3]["comparison"]["G"] == 6
        and ch_u1c["steps"][4]["confirmatory_status"] == "HALTED_BY_PRIOR_GATE"
        and ch_u1c["steps"][5]["confirmatory_status"] == "HALTED_BY_PRIOR_GATE"
        and ch_u1c["claims"]["joint_saxs_specificity_confirmed"] is True
        and ch_u1c["claims"]["loc_specificity_and_gate4_entry_confirmed"] is False,
        f"Gate 3b CONTROL_UNIDENTIFIABLE halt failed: {ch_u1c}",
    )

    # Step 6 Single IUT failure when only one baseline passes
    ch_iut_f = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.78, arm4_rand_u=0.92))
    require(
        ch_iut_f["steps"][5]["confirmatory_status"] != "PASS"
        and ch_iut_f["claims"]["active_selection_attribution_k1_confirmed"] is False,
        "Step 6 IUT must fail when rand fails!",
    )
    ch_iut_r = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.95, arm4_rand_u=0.76))
    require(
        ch_iut_r["steps"][5]["confirmatory_status"] != "PASS"
        and ch_iut_r["claims"]["active_selection_attribution_k1_confirmed"] is False,
        "Step 6 IUT must fail when fixed fails!",
    )

    # --- 9e. A1.8 Clopper-Pearson Exact 0/11 -> 28.49% and 0/22 -> 15.44% Bounds ---
    fpr11 = compute_null_regime_fpr_ci({f"N{i}": False for i in range(11)})
    fpr22 = compute_null_regime_fpr_ci({f"N{i}": False for i in range(22)})
    require(
        abs(fpr11["ci_upper"] - 0.2849141529181544) < 1e-12
        and abs(fpr22["ci_upper"] - 0.15437251281557457) < 1e-12
        and fpr11["assumes_iid_bernoulli_families"] is True
        and fpr11["fpr_control_claimed"] is False,
        f"Clopper-Pearson bounds mismatch: 0/11={fpr11}, 0/22={fpr22}",
    )

    # --- 9f. A1.1 External Roster, 5-Hash Tamper Rejections, Runtime Fault G=7, Missing Slot Key & NOT_COMPUTED ---
    qs = build_q_split()
    non_null_items = []
    sealed_list = []
    solver_inputs = []
    wobs_map = {}
    pool_map = {}

    for f_idx in range(7):
        fid = f"RFAM_{f_idx:02d}"
        tid = f"T_RF_{f_idx:02d}"
        t_atoms = make_synthetic_rnp_atoms(rna_shift=(0.4 * f_idx, -0.2 * f_idx, 0.1 * f_idx))
        pool_f = make_synthetic_decoy_pool(t_atoms)
        gt_f = {
            PRIMARY_TIMEPOINT: {
                c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.90 if c["candidate_id"] == "CAND_00_TRUE" else 0.15}
                for c in pool_f
            },
            "raw_before_localrel": {
                c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.85 if c["candidate_id"] == "CAND_00_TRUE" else 0.15}
                for c in pool_f
            },
        }
        s_b, w_o = generate_oracle_and_working_bundle(
            master_seed=9100,
            family_id=fid,
            scenario_id="SCEN_R",
            rep_id=0,
            anon_target_id=tid,
            scenario_spec_id="SPEC_R_V2",
            true_atoms=t_atoms,
            true_candidate_id="CAND_00_TRUE",
            loc_obs_specs=[{"obs_id": f"LO_{f_idx}", "source_id": "SL1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "status": "OK"}],
            query_menu_specs=[{"query_key": "QK_1", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.0}],
            ground_truth_eval=gt_f,
            q_split=qs,
            blind_pool_sha256=compute_blind_pool_sha256(pool_f),
        )
        non_null_items.append((s_b, w_o, pool_f, 1.0))
        sealed_list.append(s_b)
        wobs_map[tid] = w_o
        pool_map[tid] = pool_f
        solver_inputs.append(
            (w_o, pool_f, SealedQueryProxyFactory(tid, s_b["potential_response_table"], ["QK_1"]))
        )

    roster_7 = build_enrolled_roster_from_study(non_null_items, [])
    dec_7 = run_blind_solver_batch(solver_inputs)

    # Clean baseline evaluation succeeds AND post_localrel_reselect == NOT_COMPUTED!
    rep_7 = evaluate_frozen_study(roster_7, dec_7, sealed_list, wobs_map, pool_map)
    require(rep_7["planned_non_null_denominator_G"] == 7, "Expected G=7.")
    require(
        rep_7["secondary_decompositions"]["post_localrel_reselect"]["status"] == "NOT_COMPUTED"
        and rep_7["secondary_decompositions"]["post_localrel_reselect"]["comparisons"] is None,
        f"A1.2 VIOLATION: post_localrel_reselect must report NOT_COMPUTED when omitted: {rep_7['secondary_decompositions']['post_localrel_reselect']}",
    )

    # Tamper EACH of the 5 cryptographic bindings -> MUST raise ValueError!
    # 1. blind_pool_sha256
    bad_pools = copy.deepcopy(pool_map)
    bad_pools["T_RF_00"][0]["native_score"] += 0.01
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, sealed_list, wobs_map, bad_pools)

    # 2. working_obs_sha256
    bad_wobs = copy.deepcopy(wobs_map)
    bad_wobs["T_RF_00"]["I_work"][0] += 1.0
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, sealed_list, bad_wobs, pool_map)

    # 3. potential_response_table_sha256 (even if claimed digest on bundle is untouched -> recomputed catches it!)
    bad_sealed_prt = copy.deepcopy(sealed_list)
    bad_sealed_prt[0]["potential_response_table"]["QK_1"]["reading_value_or_none"] = 999.0
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, bad_sealed_prt, wobs_map, pool_map)

    # 4. solver_decisions_deterministic_payload_sha256 (tamper payload without updating claimed sha -> catches it!)
    bad_dec = copy.deepcopy(dec_7)
    bad_dec["deterministic_payload"]["targets"][0]["arm3_top1_prob"] = 0.123456
    require_raises(ValueError, evaluate_frozen_study, roster_7, bad_dec, sealed_list, wobs_map, pool_map)

    # 5. evaluator_lock_sha256
    require_raises(
        ValueError,
        evaluate_frozen_study,
        roster_7,
        dec_7,
        sealed_list,
        wobs_map,
        pool_map,
        expected_evaluator_lock_sha256="0" * 64,
    )

    # Structural rejections: duplicate target, extra target, missing sealed bundle, missing solver target
    dup_sealed = list(sealed_list) + [copy.deepcopy(sealed_list[0])]
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, dup_sealed, wobs_map, pool_map)

    extra_dec = copy.deepcopy(dec_7)
    extra_t = copy.deepcopy(extra_dec["deterministic_payload"]["targets"][0])
    extra_t["anon_target_id"] = "T_EXTRA_UNEXPECTED"
    extra_dec["deterministic_payload"]["targets"].append(extra_t)
    extra_dec["operational_metadata"]["deterministic_payload_sha256"] = sha256_canonical(
        extra_dec["deterministic_payload"]
    )
    require_raises(ValueError, evaluate_frozen_study, roster_7, extra_dec, sealed_list, wobs_map, pool_map)

    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, sealed_list[:-1], wobs_map, pool_map)

    # Missing solver decision for T_RF_06 WITHOUT fault record -> raises ValueError!
    dec_6 = copy.deepcopy(dec_7)
    dec_6["deterministic_payload"]["targets"] = [
        t for t in dec_6["deterministic_payload"]["targets"] if t["anon_target_id"] != "T_RF_06"
    ]
    dec_6["deterministic_payload"]["n_targets"] = 6
    dec_6["operational_metadata"]["deterministic_payload_sha256"] = sha256_canonical(
        dec_6["deterministic_payload"]
    )
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_6, sealed_list, wobs_map, pool_map)

    # Missing solver decision WITH pre-locked runtime fault record -> preserves FULL planned denominator G=7!
    rep_fault = evaluate_frozen_study(
        roster_7,
        dec_6,
        sealed_list,
        wobs_map,
        pool_map,
        runtime_fault_records={"T_RF_06": {"fault_type": "EVALUATOR_OR_RUNTIME_UNKNOWN"}},
    )
    require(
        rep_fault["planned_non_null_denominator_G"] == 7
        and rep_fault["primary_confirmatory_6step"]["G"] == 7
        and rep_fault["runtime_fault_targets"] == ["T_RF_06"],
        f"A1.1 VIOLATION: runtime fault silently dropped family (must keep G=7): {rep_fault['primary_confirmatory_6step']}",
    )

    # A1.2 Missing slot key in ground_truth_eval -> MUST raise ValueError (NEVER silently 0.0!)
    bad_sealed_slot = copy.deepcopy(sealed_list)
    sel_arm0 = dec_7["deterministic_payload"]["targets"][0]["budget_results"]["Arm 0"]["selected_candidate_id"]
    del bad_sealed_slot[0]["ground_truth_eval"][PRIMARY_TIMEPOINT][sel_arm0]
    require_raises(ValueError, evaluate_frozen_study, roster_7, dec_7, bad_sealed_slot, wobs_map, pool_map)


# ---------------------------------------------------------------------------
# TEST 10: Static Hygiene Audit (0 ast.Assert, 0 Banned Imports, 0 Markdown Table Mismatches)
# ---------------------------------------------------------------------------
def _audit_markdown_tables(md_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    in_code_block = False
    in_table = False
    expected_cols: Optional[int] = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            # Split strictly on unescaped '|'
            cells: List[str] = []
            buf: List[str] = []
            escaped = False
            for ch in stripped[1:-1]:
                if escaped:
                    buf.append(ch)
                    escaped = False
                elif ch == "\\":
                    escaped = True
                    buf.append(ch)
                elif ch == "|":
                    cells.append("".join(buf))
                    buf = []
                else:
                    buf.append(ch)
            cells.append("".join(buf))
            n_cols = len(cells)
            if not in_table:
                in_table = True
                expected_cols = n_cols
            else:
                require(
                    n_cols == expected_cols,
                    f"Markdown table column mismatch in {md_path.name}:{line_no}: expected {expected_cols}, got {n_cols}: {raw_line}",
                )
        else:
            in_table = False
            expected_cols = None


def test_10_static_hygiene_ast_imports_and_markdown_tables() -> None:
    v2_py_files = sorted(TRACK_A_DIR.glob("*_v2.py"))
    require(len(v2_py_files) == 5, f"Expected 5 V2 Python modules, found {len(v2_py_files)}")

    for py_path in sorted(TRACK_A_DIR.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        require(len(assert_nodes) == 0, f"Found {len(assert_nodes)} ast.Assert node(s) in {py_path.name}!")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    require(
                        root_mod not in BANNED_IMPORT_ROOTS,
                        f"Banned import {alias.name!r} found in {py_path.name}!",
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    require(
                        root_mod not in BANNED_IMPORT_ROOTS,
                        f"Banned from-import {node.module!r} found in {py_path.name}!",
                    )

    v2_md = TRACK_A_DIR / "PHASE7_CARD9_PRELOCK_DRAFT_V2.md"
    require(v2_md.exists(), "PHASE7_CARD9_PRELOCK_DRAFT_V2.md missing.")
    _audit_markdown_tables(v2_md)


# ---------------------------------------------------------------------------
# End-to-End Synthetic Multi-Family Pipeline (Used by 2x Cold-Start Worker)
# ---------------------------------------------------------------------------
def run_synthetic_end_to_end_pipeline() -> Dict[str, Any]:
    """Run deterministic multi-family synthetic pipeline (6 non-null + 2 proven-null + 1 hard-alias)."""
    qs = build_q_split()
    non_null_items = []
    null_items = []
    sealed_bundles: List[Dict[str, Any]] = []
    solver_inputs: List[Tuple[Dict[str, Any], Sequence[Dict[str, Any]], SealedQueryProxyFactory]] = []
    wobs_by_target: Dict[str, Dict[str, Any]] = {}
    pool_by_target: Dict[str, Sequence[Dict[str, Any]]] = {}

    for f_idx in range(6):
        fid = f"SYN_FAM_{f_idx:02d}"
        tid = f"T_SYN_{f_idx:02d}"
        true_atoms = make_synthetic_rnp_atoms(
            rna_shift=(0.5 * f_idx, -0.3 * f_idx, 0.2 * f_idx),
            rna_rot_angle=0.12 * f_idx,
        )
        pool = make_synthetic_decoy_pool(true_atoms)
        gt_eval = {
            PRIMARY_TIMEPOINT: {
                c["candidate_id"]: {
                    "status": "MEASURED",
                    "pr_dockq": 0.90
                    if c["candidate_id"] == "CAND_00_TRUE"
                    else (0.35 if c["candidate_id"] == "CAND_03_EXTENDED" else 0.15),
                }
                for c in pool
            },
            "raw_before_localrel": {
                c["candidate_id"]: {
                    "status": "MEASURED",
                    "pr_dockq": 0.85 if c["candidate_id"] == "CAND_00_TRUE" else 0.15,
                }
                for c in pool
            },
        }
        loc_specs = [
            {"obs_id": f"LO1_{f_idx}", "source_id": "S_L1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "status": "OK", "noise_sd": 1.5},
            {"obs_id": f"LO2_{f_idx}", "source_id": "S_L2", "prot_res_group": ["P:5"], "rna_res_group": ["R:4"], "status": "EMPTY", "noise_sd": 1.5},
        ]
        q_specs = [
            {"query_key": "QK_A", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.2},
            {"query_key": "QK_B", "prot_res_group": ["P:6"], "rna_res_group": ["R:5"], "expected_noise_sd": 1.2},
            {"query_key": "QK_C", "prot_res_group": ["P:7"], "rna_res_group": ["R:6"], "expected_noise_sd": 1.2},
        ]
        sealed, wobs = generate_oracle_and_working_bundle(
            master_seed=7000,
            family_id=fid,
            scenario_id="SCEN_MAIN",
            rep_id=0,
            anon_target_id=tid,
            scenario_spec_id="SPEC_SYN_V2",
            true_atoms=true_atoms,
            true_candidate_id="CAND_00_TRUE",
            loc_obs_specs=loc_specs,
            query_menu_specs=q_specs,
            ground_truth_eval=gt_eval,
            q_split=qs,
            noise_cfg={"scale_true": 1.25, "rel_noise_base": 0.015, "high_q_noise_slope": 0.06},
            is_null_regime=False,
            blind_pool_sha256=compute_blind_pool_sha256(pool),
        )
        validate_working_obs_strict(wobs)
        allowed = [m["query_key"] for m in wobs["query_menu_blind_keys"]]
        pfac = SealedQueryProxyFactory(tid, sealed["potential_response_table"], allowed)
        non_null_items.append((sealed, wobs, pool, 1.0))
        sealed_bundles.append(sealed)
        solver_inputs.append((wobs, pool, pfac))
        wobs_by_target[tid] = wobs
        pool_by_target[tid] = pool

    # 2 proven-uninformative null families + 1 separate hard-alias stress family
    null_specs = [
        ("SYN_NULL_00", "T_SYN_N00", "ENANTIOMORPH", "PROVEN_UNINFORMATIVE_NULL"),
        ("SYN_NULL_01", "T_SYN_N01", "PURE_BG", "PROVEN_UNINFORMATIVE_NULL"),
        ("SYN_ALIAS_00", "T_SYN_A00", "EQUAL_RG_ALIAS", "HARD_ALIAS_STRESS"),
    ]
    for n_idx, (fid, tid, n_type, n_cls) in enumerate(null_specs):
        true_atoms = make_synthetic_rnp_atoms(chiral_offset=1.0 + 0.2 * n_idx)
        if n_type == "ENANTIOMORPH":
            mirror_atoms = make_synthetic_rnp_atoms(mirror_x=True, chiral_offset=1.0 + 0.2 * n_idx)
            pool = [
                {"candidate_id": "POSE_L", "native_score": 0.5, "physical_pass": True, "atoms": true_atoms},
                {"candidate_id": "POSE_D", "native_score": 0.5, "physical_pass": True, "atoms": mirror_atoms},
            ]
            ncfg = {"scale_true": 1.1, "pure_background": False}
        elif n_type == "EQUAL_RG_ALIAS":
            mirror_atoms = make_synthetic_rnp_atoms(mirror_x=True, chiral_offset=1.0 + 0.2 * n_idx)
            alias_atoms = copy.deepcopy(mirror_atoms)
            for a in alias_atoms:
                a["coord"] = [a["coord"][0] + 0.06, a["coord"][1] - 0.04, a["coord"][2] + 0.03]
            pool = [
                {"candidate_id": "POSE_A", "native_score": 0.5, "physical_pass": True, "atoms": true_atoms},
                {"candidate_id": "POSE_B", "native_score": 0.5, "physical_pass": True, "atoms": alias_atoms},
            ]
            ncfg = {"scale_true": 1.1, "pure_background": False}
        else:
            pool = make_synthetic_decoy_pool(true_atoms)
            ncfg = {"scale_true": 1.1, "pure_background": True, "bg_true": 18.0}

        gt_eval = {
            PRIMARY_TIMEPOINT: {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
            "raw_before_localrel": {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
        }
        sealed, wobs = generate_oracle_and_working_bundle(
            master_seed=7000,
            family_id=fid,
            scenario_id="SCEN_NULL",
            rep_id=0,
            anon_target_id=tid,
            scenario_spec_id="SPEC_SYN_V2",
            true_atoms=true_atoms,
            true_candidate_id=pool[0]["candidate_id"],
            loc_obs_specs=[],
            query_menu_specs=[{"query_key": "QK_N1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "expected_noise_sd": 1.2}],
            ground_truth_eval=gt_eval,
            q_split=qs,
            noise_cfg=ncfg,
            is_null_regime=True,
            null_regime_type=n_type,
            null_regime_classification=n_cls,
            blind_pool_sha256=compute_blind_pool_sha256(pool),
        )
        validate_working_obs_strict(wobs)
        allowed = [m["query_key"] for m in wobs["query_menu_blind_keys"]]
        pfac = SealedQueryProxyFactory(tid, sealed["potential_response_table"], allowed)
        null_items.append((sealed, wobs, pool))
        sealed_bundles.append(sealed)
        solver_inputs.append((wobs, pool, pfac))
        wobs_by_target[tid] = wobs
        pool_by_target[tid] = pool

    roster = build_enrolled_roster_from_study(non_null_items, null_items)
    decisions = run_blind_solver_batch(solver_inputs)
    eval_report = evaluate_frozen_study(
        enrolled_roster=roster,
        solver_decisions=decisions,
        sealed_bundles=sealed_bundles,
        working_obs_by_target=wobs_by_target,
        pool_candidates_by_target=pool_by_target,
    )

    require(
        eval_report["proven_uninformative_null_fpr"]["n_null_families"] == 2
        and eval_report["proven_uninformative_null_fpr"]["n_false_positive_families"] == 0,
        f"Proven-uninformative null families must have 0 FP: {eval_report['proven_uninformative_null_fpr']}",
    )
    require(
        eval_report["hard_alias_stress_abstention"]["equal_rg_is_uninformative"] is False
        and eval_report["hard_alias_stress_abstention"]["n_hard_alias_families"] == 1
        and eval_report["hard_alias_stress_abstention"]["n_abstained_families"] == 1,
        f"Hard-alias stress check failed: {eval_report['hard_alias_stress_abstention']}",
    )
    require(
        eval_report["secondary_decompositions"]["post_localrel_reselect"]["status"] == "NOT_COMPUTED",
        "post_localrel_reselect must be NOT_COMPUTED when not provided.",
    )
    require(
        eval_report["q_hold_diagnostic"]["diagnostic_only_non_selecting"] is True
        and eval_report["q_hold_diagnostic"]["n_records"] == 6,
        "q_hold diagnostic check failed.",
    )
    require(eval_report["hpolish_used"] is False, "Hpolish must NEVER be used.")

    return {
        "deterministic_payload_sha256": decisions["operational_metadata"]["deterministic_payload_sha256"],
        "eval_report_sha256": sha256_canonical(eval_report),
        "n_targets": decisions["deterministic_payload"]["n_targets"],
    }


# ---------------------------------------------------------------------------
# TEST 11: 2x Cold-Start Subprocess Bit-Exact Reproducibility (Logs Exact Child Flags)
# ---------------------------------------------------------------------------
def test_11_two_cold_start_subprocesses_bit_exact() -> Dict[str, Any]:
    child_flags = _active_child_python_flags()
    cmd = [sys.executable, *child_flags, str(Path(__file__).resolve()), "--cold-start-worker"]
    proc1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, close_fds=True)
    proc2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, close_fds=True)
    stdout1, stderr1 = proc1.communicate(timeout=120)
    stdout2, stderr2 = proc2.communicate(timeout=120)
    require(proc1.returncode == 0, f"Cold-start worker 1 failed (rc={proc1.returncode}): {stderr1}")
    require(proc2.returncode == 0, f"Cold-start worker 2 failed (rc={proc2.returncode}): {stderr2}")
    out1 = json.loads(stdout1.strip())
    out2 = json.loads(stdout2.strip())
    require(
        out1["deterministic_payload_sha256"] == out2["deterministic_payload_sha256"],
        f"2x cold-start deterministic_payload SHA-256 drift: {out1} != {out2}",
    )
    require(
        out1["eval_report_sha256"] == out2["eval_report_sha256"],
        f"2x cold-start eval_report SHA-256 drift: {out1} != {out2}",
    )
    return {
        "child_flags": child_flags,
        "deterministic_payload_sha256": str(out1["deterministic_payload_sha256"]),
        "eval_report_sha256": str(out1["eval_report_sha256"]),
    }


def main() -> int:
    if "--cold-start-worker" in sys.argv:
        summary = run_synthetic_end_to_end_pipeline()
        print(json.dumps(summary, sort_keys=True))
        return 0

    tests: List[Tuple[str, Callable[[], Any]]] = [
        ("01_analytic_2point_debye_self_I0_units", test_01_analytic_2point_debye_self_I0_units),
        ("02_se3_and_atom_permutation_invariance", test_02_se3_and_atom_permutation_invariance),
        ("03_chunked_vs_dense_reference_tolerance", test_03_chunked_vs_dense_reference_tolerance),
        ("04_anti_inverse_crime_positive_recovery_and_zero_leakage_sigma", test_04_anti_inverse_crime_positive_recovery_and_zero_leakage_sigma),
        ("05_confounded_negative_controls_must_abstain", test_05_confounded_negative_controls_must_abstain),
        ("06_localization_unified_gate_and_legal_scrambles", test_06_localization_unified_gate_and_legal_scrambles),
        ("07_mixture_entropy_mi_and_prefix_conditioned_invariance", test_07_mixture_entropy_mi_and_prefix_conditioned_invariance),
        ("08_real_multiprocess_isolation_trusted_proxy_and_schema", test_08_real_multiprocess_isolation_trusted_proxy_and_schema),
        ("09_locked_evaluator_roster_joint_completion_unidentifiable_and_avec", test_09_locked_evaluator_roster_joint_completion_unidentifiable_and_avec),
        ("10_static_hygiene_ast_imports_and_markdown_tables", test_10_static_hygiene_ast_imports_and_markdown_tables),
    ]

    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")

    cold = test_11_two_cold_start_subprocesses_bit_exact()
    print(
        f"[PASS] 11_two_cold_start_subprocesses_bit_exact "
        f"(child_flags={' '.join(cold['child_flags'])}, sha256={cold['deterministic_payload_sha256']})"
    )
    print(
        json.dumps(
            {
                "gate0_status": "ALL_PASS",
                "n_tests_passed": len(tests) + 1,
                "n_tests_total": len(tests) + 1,
                "child_subprocess_flags": cold["child_flags"],
                "deterministic_payload_sha256": cold["deterministic_payload_sha256"],
                "eval_report_sha256": cold["eval_report_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
