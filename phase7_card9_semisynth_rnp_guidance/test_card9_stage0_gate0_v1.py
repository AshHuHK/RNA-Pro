"""Phase 7 Card #9 (Stage A1) — Offline Stage-0 Gate-0 Verification Suite.

Pure-CPU, zero-network, zero-GPU, zero-ast.Assert, strictly anonymous synthetic
verification suite testing every requirement of Codex #1 §451/§453 and
Codex #2 §279/§281/§283:
  1. Analytic 2-point Debye, self-term, I(0), q units (A^-1).
  2. Rigid SE(3) + atom-permutation invariance (with Cromer-Mann + solvent + hydration).
  3. Chunked vs dense Debye verifier within tight float64 tolerance (rtol=1e-11, atol=1e-12).
  4. Anti-inverse-crime non-zero noiseless residual + positive identifiable pose recovery.
  5. Confounded negative controls MUST abstain: enantiomorph mirror, equal-Rg distant alias,
     pure background, scale boundary, singular/non-PSD covariance, NaN/Inf.
  6. Localization adversarial matrix: clean, single gross outlier, correlated dropout
     (never negative evidence), all-empty, mutually exclusive conflicts, duplicate-source
     deduplication, equivalent-copy permutation invariance, legal scrambled controls.
  7. Prefix-conditioned transcript invariance across ALL 12 budget results + adaptive
     Arm 4 (K=2) query #2 response dependence vs non-adaptive Arm 4_fixed (K=2).
  8. Four-role workspace file-visibility separation, strict schema validator rejecting
     injected secret keys/hidden tags/NaN/bad shapes, and SealedQueryProxy enforcement.
  9. Locked evaluator checks: exact [L, H] missingness bounds, G=0 -> NO_ESTIMAND,
     m=5 fails resolution (0.0625) vs m=6 passes (0.03125), early-halt 6-step chain,
     Step 6 IUT failing if only one of fixed/rand passes, null FPR Clopper-Pearson CI,
     LOFO sensitivity, and strictly non-selecting q_hold diagnostic.
 10. 0 ast.Assert audit across ALL Python modules in the Track A directory.
 11. 2x cold-start subprocess execution verifying bit-exact identical deterministic_payload SHA-256.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from card9_blind_solver_v1 import (
    ALL_12_BUDGET_KEYS,
    build_legal_scrambled_loc_obs,
    build_legal_scrambled_saxs_curve,
    run_blind_solver_batch,
    score_localization_robust,
    solve_target_all_12_budgets,
)
from card9_locked_eval_v1 import (
    PRIMARY_TIMEPOINT,
    compute_null_regime_fpr_ci,
    evaluate_frozen_study,
    evaluate_paired_comparison,
    exact_two_sided_sign_flip_test,
    run_single_chain_6step_gatekeeping,
)
from card9_oracle_and_ipc_v1 import (
    SealedQueryProxyFactory,
    canonical_json_bytes,
    deserialize_fixed_length_response,
    generate_oracle_and_working_bundle,
    serialize_fixed_length_response,
    sha256_canonical,
    standardize_query_response,
    validate_working_obs_strict,
    verify_role_workspace_separation,
)
from card9_saxs_physics_v1 import (
    atomic_effective_form_factor,
    build_q_split,
    compute_inference_coarse_debye,
    compute_truth_allatom_saxs_chunked,
    compute_truth_allatom_saxs_dense_ref,
    cromer_mann_vacuum_form_factor,
    proper_se3_kabsch_rmsd,
    score_saxs_working_block,
    simulate_saxs_observation,
)

TRACK_A_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Explicit Zero-ast.Assert Test Helpers
# ---------------------------------------------------------------------------
def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"GATE0_CHECK_FAILED: {message}")


def require_raises(exc_type: type, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:
        raise RuntimeError(
            f"GATE0_CHECK_FAILED: expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise RuntimeError(f"GATE0_CHECK_FAILED: expected {exc_type.__name__} to be raised, but succeeded.")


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

    # Strongly chiral 3D triaxial protein domain (arm 1 along +x, arm 2 along +y,
    # RNA along -z/+z with orthogonal bend) so all 3 principal-axis spreads >= 4.5 A
    # and proper-SE(3) mirror RMSD (= 2 * sigma_min) is > 8 A.
    for r in range(1, n_prot_res + 1):
        if r <= n_prot_res // 2:
            base = np.array(
                [5.0 * r, 1.5 * math.sin(0.9 * r) * chiral_offset, -1.5 * r],
                dtype=np.float64,
            )
        else:
            k = r - (n_prot_res // 2)
            base = np.array(
                [5.0 * (n_prot_res // 2) - 1.5 * k, 5.5 * k * chiral_offset, -1.5 * (n_prot_res // 2) + 4.5 * k],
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

    # Asymmetric RNA stem-bend lobe protruding orthogonally into (-x, -y, +z)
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
            "native_score": 0.42,  # Intentionally NOT native top-1 so guidance must recover it
            "physical_pass": True,
            "atoms": copy.deepcopy(true_atoms),
        },
        {
            "candidate_id": "CAND_01_SHIFT_FAR",
            "native_score": 0.88,  # Native top-1 decoy!
            "physical_pass": True,
            "atoms": make_synthetic_rnp_atoms(rna_shift=(16.0, 5.0, -4.0), rna_rot_angle=1.1),
        },
        {
            "candidate_id": "CAND_02_COMPACT",
            "native_score": 0.75,
            "physical_pass": False,  # Fails Arm 0p physical sanity filter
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
            "atoms": make_synthetic_rnp_atoms(rna_shift=(-2.0, 14.0, -9.0), rna_rot_axis=(1.0, 0.3, 0.2), rna_rot_angle=1.7),
        },
    ]


# ---------------------------------------------------------------------------
# TEST 1: Analytic 2-Point Debye, Self-Term, I(0), and q Units
# ---------------------------------------------------------------------------
def test_01_analytic_2point_debye_self_I0_units() -> None:
    d_angstrom = 10.0
    coords_2 = np.array([[0.0, 0.0, 0.0], [d_angstrom, 0.0, 0.0]], dtype=np.float64)
    elems_2 = ["C", "P"]
    # Include q=0 AND q=pi/d where sin(q*d)/(q*d) == 0 exactly!
    q_zero_cross = math.pi / d_angstrom
    q_grid = np.array([0.0, 0.02, 0.10, q_zero_cross, 0.40], dtype=np.float64)

    for include_solvent in (False, True):
        f1 = atomic_effective_form_factor("C", q_grid, include_solvent=include_solvent)
        f2 = atomic_effective_form_factor("P", q_grid, include_solvent=include_solvent)
        # Analytic 2-point Debye: f1^2 + f2^2 + 2 f1 f2 sin(qd)/(qd)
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
            f"2-point Debye mismatch (include_solvent={include_solvent}): max diff={np.max(np.abs(got - analytic))}",
        )
        # Exact I(0) == (f1(0) + f2(0))^2
        expected_I0 = float((f1[0] + f2[0]) ** 2)
        require(abs(float(got[0]) - expected_I0) < 1e-11, f"I(0) mismatch: {got[0]} vs {expected_I0}")
        # Exact q-unit crossing at q = pi / d -> cross-term vanishes -> I(pi/d) == f1^2 + f2^2
        expected_cross = float(f1[3] ** 2 + f2[3] ** 2)
        require(
            abs(float(got[3]) - expected_cross) < 1e-11,
            f"q-unit crossing mismatch at q=pi/d: {got[3]} vs {expected_cross}",
        )

    # Exact 1-atom self-term check
    I_self = compute_truth_allatom_saxs_chunked(
        coords=np.array([[1.2, -3.4, 5.6]]),
        elements=["O"],
        q_grid=q_grid,
        include_solvent=False,
        include_hydration=False,
    )
    f_o = cromer_mann_vacuum_form_factor("O", q_grid)
    require(bool(np.allclose(I_self, f_o ** 2, rtol=1e-13, atol=1e-14)), "1-atom self-term mismatch.")
    # Check vacuum f_vac(0) matches atomic number Z within Cromer-Mann table precision (~0.01 e)
    z_expected = {"H": 1.0, "C": 6.0, "N": 7.0, "O": 8.0, "P": 15.0, "S": 16.0}
    for elem, z_val in z_expected.items():
        f0 = float(cromer_mann_vacuum_form_factor(elem, np.array([0.0]))[0])
        require(abs(f0 - z_val) < 0.02, f"Cromer-Mann f_vac(0) for {elem} = {f0}, expected ~{z_val}")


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

    # Arbitrary proper SE(3) rotation + translation
    rot = _rotation_matrix_from_axis_angle([0.37, -0.81, 0.45], 2.134)
    trans = np.array([47.2, -19.8, 103.5], dtype=np.float64)
    coords_se3 = coords @ rot.T + trans[None, :]

    I_se3 = compute_truth_allatom_saxs_chunked(
        coords_se3, elems, q_grid, include_solvent=True, include_hydration=True, block_size=19
    )
    require(
        bool(np.allclose(I_orig, I_se3, rtol=1e-11, atol=1e-12)),
        f"SE(3) invariance failed: max rel diff={np.max(np.abs(I_orig - I_se3) / np.maximum(1e-12, np.abs(I_orig)))}",
    )

    # Arbitrary atom permutation combined with SE(3)
    rng = np.random.Generator(np.random.PCG64(20270101))
    perm = rng.permutation(coords.shape[0])
    coords_perm = coords_se3[perm]
    elems_perm = [elems[int(i)] for i in perm]

    I_perm = compute_truth_allatom_saxs_chunked(
        coords_perm, elems_perm, q_grid, include_solvent=True, include_hydration=True, block_size=13
    )
    require(
        bool(np.allclose(I_orig, I_perm, rtol=1e-11, atol=1e-12)),
        f"Atom-permutation invariance failed: max rel diff={np.max(np.abs(I_orig - I_perm) / np.maximum(1e-12, np.abs(I_orig)))}",
    )


# ---------------------------------------------------------------------------
# TEST 3: Chunked Accumulator vs Dense Reference Verifier Within Float64 Tolerance
# ---------------------------------------------------------------------------
def test_03_chunked_vs_dense_reference_tolerance() -> None:
    # Verify extreme block_size=1 on a compact synthetic RNP, and non-dividing blocks on larger RNP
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
        f"Chunked (block_size=1) vs dense ref mismatch: max abs={np.max(np.abs(I_chunk_b1 - I_dense_small))}",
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
            f"Chunked (block_size={bsize}) vs dense ref mismatch: max abs={np.max(np.abs(I_chunk - I_dense))}",
        )


# ---------------------------------------------------------------------------
# TEST 4: Anti-Inverse-Crime Non-Zero Residual + Positive Identifiable Recovery
# ---------------------------------------------------------------------------
def test_04_anti_inverse_crime_and_positive_recovery() -> None:
    qs = build_q_split()
    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)

    coords_true = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_true = [a["element"] for a in true_atoms]
    I_truth_full = compute_truth_allatom_saxs_chunked(
        coords_true, elems_true, qs["q_full"], include_solvent=True, include_hydration=True
    )
    I_truth_work = I_truth_full[qs["work_mask"]]

    # Coarse inference curve of the EXACT true structure
    m_true_work, _ = compute_inference_coarse_debye(true_atoms, qs["q_work"])
    # Fit noiseless best [scale, background] -> residual MUST be strictly non-zero (NO inverse crime!)
    design = np.column_stack([m_true_work, np.ones_like(m_true_work)])
    coef, _, _, _ = np.linalg.lstsq(design, I_truth_work, rcond=None)
    pred = design @ coef
    rel_l2_resid = float(np.linalg.norm(I_truth_work - pred) / np.linalg.norm(I_truth_work))
    max_pointwise_rel = float(np.max(np.abs(I_truth_work - pred) / np.maximum(np.abs(I_truth_work), 1e-12)))
    # Also check full q-range structural divergence (all-atom+hydration vs coarse beads)
    m_true_full, _ = compute_inference_coarse_debye(true_atoms, qs["q_full"])
    design_full = np.column_stack([m_true_full, np.ones_like(m_true_full)])
    coef_full, _, _, _ = np.linalg.lstsq(design_full, I_truth_full, rcond=None)
    pred_full = design_full @ coef_full
    max_full_rel = float(np.max(np.abs(I_truth_full - pred_full) / np.maximum(np.abs(I_truth_full), 1e-12)))
    require(
        rel_l2_resid > 1e-3 and max_pointwise_rel > 1e-2 and max_full_rel > 5e-2,
        f"Inverse-crime alert! Noiseless heterogeneous residual too small: rel_l2={rel_l2_resid}, max_work_rel={max_pointwise_rel}, max_full_rel={max_full_rel}",
    )

    # Positive identifiable recovery under realistic correlated+shot noise
    rng = np.random.Generator(np.random.PCG64(4242))
    sim = simulate_saxs_observation(
        I_truth_full, qs, rng=rng, scale_true=1.35, rel_noise_base=0.015, high_q_noise_slope=0.06
    )
    cids = [c["candidate_id"] for c in pool]
    curves_coords = [compute_inference_coarse_debye(c["atoms"], qs["q_work"]) for c in pool]
    curves = [cc[0] for cc in curves_coords]
    coords_coarse = [cc[1] for cc in curves_coords]

    res = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work"],
        candidate_ids=cids,
        candidate_coarse_curves=curves,
        candidate_coarse_coords=coords_coarse,
    )
    require(
        res["status"] == "SCORED",
        f"Positive identifiable synthetic target failed to score: status={res['status']}, reason={res['reason']}",
    )
    require(
        res["top_candidate_id"] == "CAND_00_TRUE",
        f"Expected true pose CAND_00_TRUE recovered, got {res['top_candidate_id']}",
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

    # (5a) Enantiomorph mirror pair: proper-SE(3) RMSD must be large, curves identical -> AMBIGUOUS_ALIAS
    rmsd_enantiomorph = proper_se3_kabsch_rmsd(c_true_coords, c_mir_coords)
    require(rmsd_enantiomorph > 3.5, f"Synthetic chiral RNP mirror RMSD too small: {rmsd_enantiomorph}")
    require(bool(np.allclose(c_true_curve, c_mir_curve, rtol=1e-12, atol=1e-12)), "Mirror curves must match.")

    coords_t = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_t = [a["element"] for a in true_atoms]
    I_truth_full = compute_truth_allatom_saxs_chunked(coords_t, elems_t, qs["q_full"])
    rng = np.random.Generator(np.random.PCG64(5050))
    sim = simulate_saxs_observation(I_truth_full, qs, rng=rng, scale_true=1.2)

    res_enant = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work"],
        candidate_ids=["POSE_L", "POSE_MIRROR_D"],
        candidate_coarse_curves=[c_true_curve, c_mir_curve],
        candidate_coarse_coords=[c_true_coords, c_mir_coords],
    )
    require(
        res_enant["status"] == "AMBIGUOUS_ALIAS",
        f"Enantiomorph mirror MUST abstain as AMBIGUOUS_ALIAS, got {res_enant['status']}",
    )

    # (5b) Equal-Rg distant alias: two structurally distant poses with matched Rg & near-identical SAXS
    # Construct Pose B by slight perturbation of mirror image (proper-SE(3) RMSD > 4 A, matched Rg,
    # delta chi2 buried below noise) -> MUST abstain as AMBIGUOUS_ALIAS!
    alias_atoms = copy.deepcopy(mirror_atoms)
    for a in alias_atoms:
        a["coord"] = [a["coord"][0] + 0.08, a["coord"][1] - 0.05, a["coord"][2] + 0.04]
    c_alias_curve, c_alias_coords = compute_inference_coarse_debye(alias_atoms, qs["q_work"])
    rg_a = float(np.sqrt(np.mean(np.sum((c_true_coords - np.mean(c_true_coords, axis=0)) ** 2, axis=1))))
    rg_b = float(np.sqrt(np.mean(np.sum((c_alias_coords - np.mean(c_alias_coords, axis=0)) ** 2, axis=1))))
    require(abs(rg_a - rg_b) < 0.1, f"Alias Rg mismatch: {rg_a} vs {rg_b}")
    require(proper_se3_kabsch_rmsd(c_true_coords, c_alias_coords) > 3.5, "Alias must be structurally distant.")

    res_alias = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work"],
        candidate_ids=["POSE_A", "POSE_EQUAL_RG_ALIAS"],
        candidate_coarse_curves=[c_true_curve, c_alias_curve],
        candidate_coarse_coords=[c_true_coords, c_alias_coords],
    )
    require(
        res_alias["status"] == "AMBIGUOUS_ALIAS",
        f"Equal-Rg distant alias MUST abstain as AMBIGUOUS_ALIAS, got {res_alias['status']}",
    )

    # (5c) Pure flat background -> UNIDENTIFIABLE_NULL
    pool = make_synthetic_decoy_pool(true_atoms)
    cids = [c["candidate_id"] for c in pool]
    curves_coords = [compute_inference_coarse_debye(c["atoms"], qs["q_work"]) for c in pool]
    curves = [cc[0] for cc in curves_coords]
    coords_coarse = [cc[1] for cc in curves_coords]

    sim_bg = simulate_saxs_observation(
        I_truth_full, qs, rng=np.random.Generator(np.random.PCG64(5051)), pure_background=True, bg_true=25.0
    )
    res_bg = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim_bg["I_work_obs"],
        sigma_work=sim_bg["sigma_work"],
        candidate_ids=cids,
        candidate_coarse_curves=curves,
        candidate_coarse_coords=coords_coarse,
    )
    require(
        res_bg["status"] == "UNIDENTIFIABLE_NULL",
        f"Pure background MUST abstain as UNIDENTIFIABLE_NULL, got {res_bg['status']}",
    )

    # (5d) Scale hitting boundary (tiny 1e-10, huge 1e10, negative inverted) -> MUST abstain
    for bad_scale, label in [(1e-10, "tiny"), (1e10, "huge"), (-1.5, "negative")]:
        res_sc = score_saxs_working_block(
            q_work=qs["q_work"],
            I_work=sim["I_work_obs"] * bad_scale,
            sigma_work=sim["sigma_work"] * abs(bad_scale),
            candidate_ids=cids,
            candidate_coarse_curves=curves,
            candidate_coarse_coords=coords_coarse,
        )
        require(
            res_sc["status"] in ("INVALID_NUMERIC", "UNIDENTIFIABLE_NULL"),
            f"Scale boundary ({label}) MUST abstain, got {res_sc['status']}",
        )

    # (5e) Singular / non-PSD covariance AND NaN/Inf -> INVALID_NUMERIC
    n_w = qs["q_work"].size
    singular_cov = np.ones((n_w, n_w), dtype=np.float64)  # rank-1 singular
    res_sing = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work"],
        candidate_ids=cids,
        candidate_coarse_curves=curves,
        cov_work=singular_cov,
    )
    require(res_sing["status"] == "INVALID_NUMERIC", f"Singular cov must return INVALID_NUMERIC, got {res_sing['status']}")

    non_psd_cov = np.diag(sim["sigma_work"] ** 2)
    non_psd_cov[0, 0] = -1.0
    res_npsd = score_saxs_working_block(
        q_work=qs["q_work"],
        I_work=sim["I_work_obs"],
        sigma_work=sim["sigma_work"],
        candidate_ids=cids,
        candidate_coarse_curves=curves,
        cov_work=non_psd_cov,
    )
    require(res_npsd["status"] == "INVALID_NUMERIC", f"Non-PSD cov must return INVALID_NUMERIC, got {res_npsd['status']}")

    bad_I = sim["I_work_obs"].copy()
    bad_I[2] = float("nan")
    res_nan = score_saxs_working_block(qs["q_work"], bad_I, sim["sigma_work"], cids, curves)
    require(res_nan["status"] == "INVALID_NUMERIC", f"NaN I_work must return INVALID_NUMERIC, got {res_nan['status']}")

    bad_sig = sim["sigma_work"].copy()
    bad_sig[3] = float("inf")
    res_inf = score_saxs_working_block(qs["q_work"], sim["I_work_obs"], bad_sig, cids, curves)
    require(res_inf["status"] == "INVALID_NUMERIC", f"Inf sigma_work must return INVALID_NUMERIC, got {res_inf['status']}")


# ---------------------------------------------------------------------------
# TEST 6: Localization Adversarial Matrix & Legal Scramble Checks
# ---------------------------------------------------------------------------
def test_06_localization_adversarial_matrix() -> None:
    from card9_blind_solver_v1 import DEFAULT_SOLVER_CONFIG, _build_candidate_residue_centroids

    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)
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

    # (6a) Clean
    res_clean = score_localization_robust(pool, centroids, clean_obs, DEFAULT_SOLVER_CONFIG)
    top_clean = max(res_clean["scores"].items(), key=lambda kv: kv[1])[0]
    require(res_clean["status"] == "SCORED" and top_clean == "CAND_00_TRUE", f"Clean loc failed: {top_clean}")

    # (6b) Single gross 60 A outlier / false positive MUST still recover CAND_00_TRUE
    outlier_obs = clean_obs + [_obs("O_FP", "SRC_FP", ["P:1"], ["R:6"], "OK", 65.0)]
    res_fp = score_localization_robust(pool, centroids, outlier_obs, DEFAULT_SOLVER_CONFIG)
    top_fp = max(res_fp["scores"].items(), key=lambda kv: kv[1])[0]
    require(top_fp == "CAND_00_TRUE", f"Single outlier broke localization recovery: got {top_fp}")

    # (6c) Correlated dropout (EMPTY / UNAVAILABLE) -> NEVER negative evidence (bit-exact same scores!)
    dropout_obs = clean_obs + [
        _obs(f"DROP_{i}", f"SRC_D{i}", [f"P:{(i % 7) + 1}"], [f"R:{(i % 5) + 1}"], "EMPTY" if i % 2 == 0 else "UNAVAILABLE", None)
        for i in range(12)
    ]
    res_drop = score_localization_robust(pool, centroids, dropout_obs, DEFAULT_SOLVER_CONFIG)
    require(
        res_drop["scores"] == res_clean["scores"],
        f"Dropout altered localization scores (negative evidence violation!): {res_drop['scores']} vs {res_clean['scores']}",
    )

    # (6d) All-empty -> ALL_EMPTY, all scores 0.0
    all_empty = [_obs(f"E_{i}", f"S_{i}", ["P:2"], ["R:2"], "EMPTY", None) for i in range(4)]
    res_empty = score_localization_robust(pool, centroids, all_empty, DEFAULT_SOLVER_CONFIG)
    require(
        res_empty["status"] == "ALL_EMPTY" and all(v == 0.0 for v in res_empty["scores"].values()),
        f"All-empty localization failed: {res_empty}",
    )

    # (6e) Mutually exclusive conflicts (same-pair contradiction + unresolvable conflict_group_id)
    conflict_obs = [
        _obs("C1", "SRC_A", ["P:2"], ["R:2"], "OK", 4.0, cg="CG_1"),
        _obs("C2", "SRC_B", ["P:2"], ["R:2"], "OK", 38.0, cg="CG_1"),
    ]
    res_conf = score_localization_robust(pool, centroids, conflict_obs, DEFAULT_SOLVER_CONFIG)
    require(
        res_conf["conflict_detected"] and res_conf["status"] == "CONFLICT_QUARANTINED"
        and all(v == 0.0 for v in res_conf["scores"].values()),
        f"Mutually exclusive conflict not quarantined: {res_conf}",
    )

    # (6f) Duplicate-source deduplication (10x repeated SRC_1 -> bit-exact identical scores, zero extra votes!)
    dup_obs = list(clean_obs) + [
        _obs(f"DUP_{k}", "SRC_1", ["P:2"], ["R:2"], "OK", round(d1, 6)) for k in range(10)
    ]
    res_dup = score_localization_robust(pool, centroids, dup_obs, DEFAULT_SOLVER_CONFIG)
    require(
        res_dup["scores"] == res_clean["scores"] and res_dup["n_dedup_active"] == 3,
        f"Duplicate-source deduplication failed: {res_dup['scores']} vs {res_clean['scores']}",
    )

    # (6g) Equivalent-copy permutation invariance (homodimer protein P1, P2)
    prot_a = make_synthetic_rnp_atoms(n_prot_res=4, n_rna_res=4, prot_chain_id="P1", rna_chain_id="R")
    prot_b_only = [
        a for a in make_synthetic_rnp_atoms(n_prot_res=4, n_rna_res=1, prot_chain_id="P2", rna_chain_id="TMP", chiral_offset=-1.0)
        if a["chain_type"] == "protein"
    ]
    for a in prot_b_only:
        a["coord"] = [a["coord"][0] + 18.0, a["coord"][1] - 6.0, a["coord"][2] + 4.0]
    dimer_orig = prot_a + prot_b_only

    # Swap labels P1 <-> P2 in the structure
    dimer_swapped = copy.deepcopy(dimer_orig)
    for a in dimer_swapped:
        if a["chain_id"] == "P1":
            a["chain_id"] = "P2"
        elif a["chain_id"] == "P2":
            a["chain_id"] = "P1"

    eq_perms = [{}, {"P1": "P2", "P2": "P1"}]
    cand_orig = {"candidate_id": "DIMER_1", "native_score": 0.5, "atoms": dimer_orig, "equiv_permutations": eq_perms}
    cand_swap = {"candidate_id": "DIMER_1", "native_score": 0.5, "atoms": dimer_swapped, "equiv_permutations": eq_perms}
    cand_decoy = {
        "candidate_id": "DIMER_2",
        "native_score": 0.5,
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
    pool_orig = [cand_orig, cand_decoy]
    pool_swap = [cand_swap, cand_decoy]
    cents_orig = {c["candidate_id"]: _build_candidate_residue_centroids(c["atoms"]) for c in pool_orig}
    cents_swap = {c["candidate_id"]: _build_candidate_residue_centroids(c["atoms"]) for c in pool_swap}
    r_orig = score_localization_robust(pool_orig, cents_orig, obs_dimer, DEFAULT_SOLVER_CONFIG)
    r_swap = score_localization_robust(pool_swap, cents_swap, obs_dimer, DEFAULT_SOLVER_CONFIG)
    for cid in ("DIMER_1", "DIMER_2"):
        require(
            abs(r_orig["scores"][cid] - r_swap["scores"][cid]) < 1e-12,
            f"Equivalent-copy permutation invariance violated for {cid}: {r_orig['scores'][cid]} vs {r_swap['scores'][cid]}",
        )

    # (6h) Scrambled controls legality checks
    st_loc_ok, scr_loc = build_legal_scrambled_loc_obs("T01", "SPEC1", clean_obs, pool, centroids)
    require(st_loc_ok == "LEGAL_SCRAMBLE" and len(scr_loc) == len(clean_obs), "Expected legal loc scramble.")
    st_loc_bad, _ = build_legal_scrambled_loc_obs("T01", "SPEC1", all_empty, pool, centroids)
    require(st_loc_bad == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", "All-empty must fail loc scramble legality.")

    qs = build_q_split()
    coords_t = np.asarray([a["coord"] for a in true_atoms], dtype=np.float64)
    elems_t = [a["element"] for a in true_atoms]
    I_full = compute_truth_allatom_saxs_chunked(coords_t, elems_t, qs["q_full"])
    sim_ok = simulate_saxs_observation(I_full, qs, np.random.Generator(np.random.PCG64(606)))
    st_saxs_ok, I_scr = build_legal_scrambled_saxs_curve("T01", "SPEC1", qs["q_work"], sim_ok["I_work_obs"], sim_ok["sigma_work"])
    require(st_saxs_ok == "LEGAL_SCRAMBLE" and I_scr is not None, "Expected legal SAXS scramble.")

    sim_flat = simulate_saxs_observation(I_full, qs, np.random.Generator(np.random.PCG64(607)), pure_background=True)
    st_saxs_bad, _ = build_legal_scrambled_saxs_curve("T01", "SPEC1", qs["q_work"], sim_flat["I_work_obs"], sim_flat["sigma_work"])
    require(st_saxs_bad == "UNIDENTIFIABLE_NO_LEGAL_SCRAMBLE", "Pure background must fail SAXS scramble legality.")


# ---------------------------------------------------------------------------
# TEST 7: Prefix-Conditioned Transcript Invariance Across ALL 12 Budgets
# ---------------------------------------------------------------------------
def test_07_prefix_conditioned_transcript_invariance_all_12_budgets() -> None:
    """Codex #1 §453.2 #2:
    1. Mutating q_hold, unqueried potential table entries, and hidden truth labels
       while keeping public inputs & delivered response prefix identical ->
       bit-exact identical decisions, transcripts, and SHA-256 across ALL 12 budgets.
    2. Mutating delivered answer #1 -> legitimately changes Arm 4 (K=2) query #2
       while keeping Arm 4 query #1 prefix, Arm 4_fixed (K=2), and Arm 0..3 unchanged!
    """
    qs = build_q_split()

    # Construct 4 synthetic candidates that are near-tied on Arm 3 (pure-bg SAXS abstains &
    # native scores equal -> clean ambiguity trigger) with exact Shannon MI hierarchy:
    #   Q0 splits {C0, C1} (6A) vs {C2, C3} (26A) -> H(1/2, 1/2) = 1.000 bit (UNIQUE initial max!)
    #   Q1 splits C0 (6A) vs {C1, C2, C3} (26A)   -> H(1/4, 3/4) = 0.811 bit initially;
    #                                                1.000 bit after Q0=6A, 0.000 bit after Q0=26A!
    #   Q2 splits C2 (6A) vs {C0, C1, C3} (26A)   -> H(1/4, 3/4) = 0.811 bit initially;
    #                                                0.000 bit after Q0=6A, 1.000 bit after Q0=26A!
    #   Q3 is uninformative decoy (16A for all 4) -> 0.000 bit always!
    def _make_4cand_atoms(d_q0: float, d_q1: float, d_q2: float) -> List[Dict[str, Any]]:
        atoms = [
            {"chain_id": "P", "chain_type": "protein", "res_id": 1, "atom_name": "CA", "element": "C", "coord": [0.0, 0.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 2, "atom_name": "CA", "element": "N", "coord": [0.0, 20.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 3, "atom_name": "CA", "element": "O", "coord": [0.0, 40.0, 0.0]},
            {"chain_id": "P", "chain_type": "protein", "res_id": 4, "atom_name": "CA", "element": "C", "coord": [0.0, 60.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 1, "atom_name": "P", "element": "P", "coord": [d_q0, 0.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 2, "atom_name": "P", "element": "P", "coord": [d_q1, 20.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 3, "atom_name": "P", "element": "P", "coord": [d_q2, 40.0, 0.0]},
            {"chain_id": "R", "chain_type": "rna", "res_id": 4, "atom_name": "P", "element": "P", "coord": [16.0, 60.0, 0.0]},
        ]
        return atoms

    pool = [
        {"candidate_id": "C0", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(6.0, 6.0, 26.0)},
        {"candidate_id": "C1", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(6.0, 26.0, 26.0)},
        {"candidate_id": "C2", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(26.0, 26.0, 6.0)},
        {"candidate_id": "C3", "native_score": 0.50, "physical_pass": True, "atoms": _make_4cand_atoms(26.0, 26.0, 26.0)},
    ]

    # Put Q3 first in menu so Arm 4_fixed commits [Q3, Q0] while Arm 4 actively picks Q0 first!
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
        scenario_spec_id="SPEC_STD_V1",
        true_atoms=pool[0]["atoms"],
        true_candidate_id="C0",
        loc_obs_specs=[],
        query_menu_specs=menu_specs,
        ground_truth_eval=gt_dummy,
        q_split=qs,
        noise_cfg={"pure_background": True, "bg_true": 20.0},  # Ensures Arm 3 abstains on SAXS -> clean ambiguity trigger
    )

    allowed_keys = [m["query_key"] for m in wobs_a["query_menu_blind_keys"]]
    proxy_fac_a = SealedQueryProxyFactory("T_AMBIG_01", bundle_a["potential_response_table"], allowed_keys)
    dec_a = run_blind_solver_batch([(wobs_a, pool, proxy_fac_a)])
    sha_a = dec_a["operational_metadata"]["deterministic_payload_sha256"]
    bres_a = dec_a["deterministic_payload"]["targets"][0]["budget_results"]

    require(tuple(bres_a.keys()) == ALL_12_BUDGET_KEYS, "Expected all 12 budget results.")
    arm4_k2_keys_a = [s["query_key"] for s in bres_a["Arm 4 (K=2)"]["query_transcript"]]
    arm4_fixed_k2_keys_a = [s["query_key"] for s in bres_a["Arm 4_fixed (K=2)"]["query_transcript"]]
    require(
        arm4_k2_keys_a == ["QK_0_SPLIT_HALF", "QK_1_SPLIT_C0C1"],
        f"Expected Arm 4 (K=2) to adaptively pick [Q0, Q1] under Q0=6A, got {arm4_k2_keys_a}",
    )
    require(
        arm4_fixed_k2_keys_a == ["QK_3_DECOY", "QK_0_SPLIT_HALF"],
        f"Expected Arm 4_fixed (K=2) upfront menu order, got {arm4_fixed_k2_keys_a}",
    )

    # Collect union of ALL queried keys across all 6 query budget results so we know which entries are unqueried per arm
    # For global sealed-only invariance test, mutate q_hold, hidden truth labels, AND any entry not queried by ANY arm
    # PLUS separately test per-arm unqueried entry mutation!
    bundle_b = copy.deepcopy(bundle_a)
    bundle_b["I_hold_obs"] = [v + 999.0 for v in bundle_b["I_hold_obs"]]
    bundle_b["q_hold_grid"] = [v + 0.5 for v in bundle_b["q_hold_grid"]]
    bundle_b["hidden_params"]["true_candidate_id"] = "C3"
    bundle_b["hidden_params"]["scale_true"] = 777.0
    bundle_b["ground_truth_eval"][PRIMARY_TIMEPOINT]["C0"]["pr_dockq"] = 0.01

    # Also test exact per-arm prefix-conditioned invariance by mutating EVERY key NOT queried by Arm 4 (K=2)
    table_arm4_mut = copy.deepcopy(bundle_b["potential_response_table"])
    for qk in allowed_keys:
        if qk not in set(arm4_k2_keys_a):
            table_arm4_mut[qk] = standardize_query_response(qk, "OK", 123.456)

    # Run full batch with sealed bundle_b (keeping potential table identical for all arms) -> bit-exact SHA match
    proxy_fac_b = SealedQueryProxyFactory("T_AMBIG_01", bundle_b["potential_response_table"], allowed_keys)
    dec_b = run_blind_solver_batch([(wobs_a, pool, proxy_fac_b)])
    sha_b = dec_b["operational_metadata"]["deterministic_payload_sha256"]
    require(
        sha_a == sha_b and canonical_json_bytes(dec_a["deterministic_payload"]) == canonical_json_bytes(dec_b["deterministic_payload"]),
        f"Sealed q_hold / hidden-label mutation altered solver output! {sha_a} != {sha_b}",
    )

    # Now mutate UNQUERIED potential_response_table entries for Arm 4 (K=2) (Q2 and Q3!) and confirm Arm 4 (K=2) is bit-exact identical
    proxy_fac_unq = SealedQueryProxyFactory("T_AMBIG_01", table_arm4_mut, allowed_keys)
    dec_unq = solve_target_all_12_budgets(wobs_a, pool, proxy_fac_unq)
    require(
        canonical_json_bytes(dec_unq["budget_results"]["Arm 4 (K=2)"])
        == canonical_json_bytes(bres_a["Arm 4 (K=2)"]),
        "Mutating unqueried potential_response_table entries altered Arm 4 (K=2)!",
    )

    # Mutation 2: Mutate ONLY delivered answer #1 (QK_0_SPLIT_HALF: 6.0 -> 26.0)!
    table_c = copy.deepcopy(bundle_a["potential_response_table"])
    table_c["QK_0_SPLIT_HALF"] = standardize_query_response("QK_0_SPLIT_HALF", "OK", 26.0)
    proxy_fac_c = SealedQueryProxyFactory("T_AMBIG_01", table_c, allowed_keys)
    dec_c = run_blind_solver_batch([(wobs_a, pool, proxy_fac_c)])
    bres_c = dec_c["deterministic_payload"]["targets"][0]["budget_results"]

    arm4_k2_keys_c = [s["query_key"] for s in bres_c["Arm 4 (K=2)"]["query_transcript"]]
    arm4_fixed_k2_keys_c = [s["query_key"] for s in bres_c["Arm 4_fixed (K=2)"]["query_transcript"]]
    arm4_rand_k2_keys_c = [s["query_key"] for s in bres_c["Arm 4_rand (K=2)"]["query_transcript"]]
    arm4_rand_k2_keys_a = [s["query_key"] for s in bres_a["Arm 4_rand (K=2)"]["query_transcript"]]

    # Causal prefix Q1 identical, adaptive Q2 legitimately changes from Q1 to Q2!
    require(arm4_k2_keys_c[0] == arm4_k2_keys_a[0] == "QK_0_SPLIT_HALF", "Causal prefix query #1 must stay identical.")
    require(
        arm4_k2_keys_c[1] == "QK_2_SPLIT_C2C3" and arm4_k2_keys_c[1] != arm4_k2_keys_a[1],
        f"Expected adaptive Arm 4 (K=2) query #2 to switch to QK_2_SPLIT_C2C3, got {arm4_k2_keys_c}",
    )
    # Non-adaptive Arm 4_fixed & Arm 4_rand query keys MUST remain identical!
    require(arm4_fixed_k2_keys_c == arm4_fixed_k2_keys_a, "Arm 4_fixed (K=2) must NOT adapt query keys to answer #1!")
    require(arm4_rand_k2_keys_c == arm4_rand_k2_keys_a, "Arm 4_rand (K=2) must NOT adapt query keys to answer #1!")
    # Non-query arms Arm 0..3 MUST remain bit-exact identical!
    for non_q_arm in ("Arm 0", "Arm 0p", "Arm 1", "Arm 1c", "Arm 2", "Arm 3"):
        require(
            canonical_json_bytes(bres_c[non_q_arm]) == canonical_json_bytes(bres_a[non_q_arm]),
            f"Mutating query answer #1 leaked into non-query arm {non_q_arm}!",
        )


# ---------------------------------------------------------------------------
# TEST 8: Workspace File-Visibility Isolation, Strict Schema Validator & Proxy IPC
# ---------------------------------------------------------------------------
def test_08_workspace_isolation_schema_validator_and_proxy() -> None:
    qs = build_q_split()
    true_atoms = make_synthetic_rnp_atoms()
    pool = make_synthetic_decoy_pool(true_atoms)
    gt_eval = {
        PRIMARY_TIMEPOINT: {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
        "raw_before_localrel": {c["candidate_id"]: {"status": "MEASURED", "pr_dockq": 0.5} for c in pool},
    }
    sealed, wobs = generate_oracle_and_working_bundle(
        master_seed=808,
        family_id="FAM_W01",
        scenario_id="SCEN_01",
        rep_id=0,
        anon_target_id="T_W01",
        scenario_spec_id="SPEC_V1",
        true_atoms=true_atoms,
        true_candidate_id="CAND_00_TRUE",
        loc_obs_specs=[{"obs_id": "O1", "source_id": "S1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "status": "OK"}],
        query_menu_specs=[{"query_key": "QK_1", "prot_res_group": ["P:3"], "rna_res_group": ["R:3"], "expected_noise_sd": 1.0}],
        ground_truth_eval=gt_eval,
        q_split=qs,
    )

    # 8a. Distinct 4-role workspace verification
    with tempfile.TemporaryDirectory() as tmp_root:
        root = Path(tmp_root)
        d_oracle = root / "oracle_gen"
        d_pool = root / "pool_gen"
        d_solver = root / "blind_solver"
        d_eval = root / "locked_eval"
        for d in (d_oracle, d_pool, d_solver, d_eval):
            d.mkdir()
        (d_oracle / "sealed_oracle_bundle.json").write_bytes(canonical_json_bytes(sealed))
        (d_pool / "raw_pool.json").write_bytes(canonical_json_bytes({"n_candidates": len(pool)}))
        (d_solver / "working_obs.json").write_bytes(canonical_json_bytes(wobs))
        (d_eval / "eval_ready.json").write_bytes(b"{}")

        ver = verify_role_workspace_separation(d_oracle, d_pool, d_solver, d_eval)
        require(ver["status"] == "VERIFIED", "Clean 4-role workspace separation must verify.")
        require(ver["four_way_kernel_uid_isolation_claimed"] is False, "Must not falsely claim 4-way kernel UID isolation.")

        # Inject sealed file into blind_solver -> MUST fail closed!
        (d_solver / "sealed_oracle_leak.json").write_bytes(canonical_json_bytes(sealed))
        require_raises(ValueError, verify_role_workspace_separation, d_oracle, d_pool, d_solver, d_eval)

    # 8b. Strict nested-whitelist validator rejections
    validate_working_obs_strict(wobs)  # baseline passes

    bad_extra = copy.deepcopy(wobs)
    bad_extra["q_hold_grid"] = [0.3, 0.35]
    require_raises(ValueError, validate_working_obs_strict, bad_extra)

    bad_nested = copy.deepcopy(wobs)
    bad_nested["loc_work_obs"][0]["true_distance"] = 5.0
    require_raises(ValueError, validate_working_obs_strict, bad_nested)

    bad_leak_tag = copy.deepcopy(wobs)
    bad_leak_tag["scenario_spec_id"] = "SPEC_ENANTIOMORPH_NULL"
    require_raises(ValueError, validate_working_obs_strict, bad_leak_tag)

    bad_nan = copy.deepcopy(wobs)
    bad_nan["I_work"][0] = float("nan")
    require_raises(ValueError, validate_working_obs_strict, bad_nan)

    bad_sigma = copy.deepcopy(wobs)
    bad_sigma["sigma_work"][0] = 0.0
    require_raises(ValueError, validate_working_obs_strict, bad_sigma)

    bad_shape = copy.deepcopy(wobs)
    bad_shape["I_work"] = bad_shape["I_work"][:-1]
    require_raises(ValueError, validate_working_obs_strict, bad_shape)

    bad_dup_qk = copy.deepcopy(wobs)
    bad_dup_qk["query_menu_blind_keys"].append(copy.deepcopy(bad_dup_qk["query_menu_blind_keys"][0]))
    require_raises(ValueError, validate_working_obs_strict, bad_dup_qk)

    # 8c. SealedQueryProxy quota, key whitelist, session isolation, and exact fixed-length frame checks
    pfac = SealedQueryProxyFactory("T_W01", sealed["potential_response_table"], ["QK_1"], fixed_bytes=128)
    p1 = pfac.open_session("Arm 4 (K=1)", quota_K=1)
    require_raises(ValueError, pfac.open_session, "Arm 4 (K=1)", 1)  # cannot reuse session
    require_raises(ValueError, p1.query, "QK_UNAUTHORIZED")
    resp = p1.query("QK_1")
    require(set(resp.keys()) == {"query_key", "status", "reading_value_or_none"}, "Proxy response must be exact 3-key schema.")
    require_raises(ValueError, p1.query, "QK_1")  # quota exceeded

    frame_ok = serialize_fixed_length_response(standardize_query_response("QK_1", "OK", 12.345), fixed_bytes=128)
    frame_emp = serialize_fixed_length_response(standardize_query_response("QK_1", "EMPTY", None), fixed_bytes=128)
    require(len(frame_ok) == 128 and len(frame_emp) == 128, "Fixed-length response frames must match exact byte width.")
    require(deserialize_fixed_length_response(frame_emp, fixed_bytes=128)["reading_value_or_none"] is None, "Round-trip EMPTY failed.")


# ---------------------------------------------------------------------------
# TEST 9: Locked Evaluator Unit Checks ([L,H], G=0, m=5 vs m=6, 6-Step + IUT, FPR)
# ---------------------------------------------------------------------------
def _make_family_record(fid: str, util_by_arm: Dict[str, Dict[str, Any]], weight: float = 1.0) -> Dict[str, Any]:
    return {
        "family_id": fid,
        "cells": [
            {
                "scenario_id": "S1",
                "rep_id": 0,
                "weight": weight,
                "utilities": {
                    PRIMARY_TIMEPOINT: dict(util_by_arm),
                    "raw_before_localrel": dict(util_by_arm),
                    "post_localrel_reselect": dict(util_by_arm),
                },
            }
        ],
    }


def test_09_locked_evaluator_unit_checks() -> None:
    # (9a) G = 0 -> NO_ESTIMAND
    res_g0 = evaluate_paired_comparison([], "Arm 3", "Arm 1")
    require(res_g0["elementary_status"] == "NO_ESTIMAND" and res_g0["G"] == 0, "G=0 must yield NO_ESTIMAND.")
    chain_g0 = run_single_chain_6step_gatekeeping([])
    require(chain_g0["status"] == "NO_ESTIMAND", "G=0 gatekeeping must yield NO_ESTIMAND.")

    # (9b) Exact [L, H] missingness bounds & NO weight re-normalization
    fam_miss = {
        "family_id": "F_MISS",
        "cells": [
            {
                "scenario_id": "S1",
                "rep_id": 0,
                "weight": 0.6,
                "utilities": {
                    PRIMARY_TIMEPOINT: {
                        "Arm 3": {"status": "MEASURED", "pr_dockq": 0.8},
                        "Arm 1": {"status": "PROVABLY_UNDELIVERED", "pr_dockq": None},  # exact 0.0
                    }
                },
            },
            {
                "scenario_id": "S2",
                "rep_id": 0,
                "weight": 0.4,
                "utilities": {
                    PRIMARY_TIMEPOINT: {
                        "Arm 3": {"status": "UNKNOWN", "pr_dockq": None},  # [0, 1]
                        "Arm 1": {"status": "MEASURED", "pr_dockq": 0.5},  # [0.5, 0.5]
                    }
                },
            },
        ],
    }
    # Expected L = 0.6*(0.8 - 0.0) + 0.4*(0.0 - 0.5) = 0.48 - 0.20 = 0.28
    # Expected H = 0.6*(0.8 - 0.0) + 0.4*(1.0 - 0.5) = 0.48 + 0.20 = 0.68
    comp_miss = evaluate_paired_comparison([fam_miss], "Arm 3", "Arm 1")
    require(abs(comp_miss["mean_L"] - 0.28) < 1e-12 and abs(comp_miss["mean_H"] - 0.68) < 1e-12,
            f"Missingness [L, H] wrong: [{comp_miss['mean_L']}, {comp_miss['mean_H']}]")

    # (9c) Exact sign-flip resolution: m=5 fails (p_min=0.0625 > 0.05), m=6 resolves (0.03125), m=7 resolves 0.025 (0.015625)
    t5 = exact_two_sided_sign_flip_test([0.2, 0.2, 0.2, 0.2, 0.2])
    t6 = exact_two_sided_sign_flip_test([0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    t7 = exact_two_sided_sign_flip_test([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    require(t5["m"] == 5 and abs(t5["p_value"] - 0.0625) < 1e-12, f"m=5 exact p mismatch: {t5}")
    require(t6["m"] == 6 and abs(t6["p_value"] - 0.03125) < 1e-12, f"m=6 exact p mismatch: {t6}")
    require(t7["m"] == 7 and abs(t7["p_value"] - 0.015625) < 1e-12, f"m=7 exact p mismatch: {t7}")

    # Verify m=5 with 2 zero-diff families (G=7, m=5) STILL fails resolution gate!
    fams_m5 = [
        _make_family_record(f"F{i}", {
            "Arm 3": {"status": "MEASURED", "pr_dockq": 0.8 if i < 5 else 0.5},
            "Arm 1": {"status": "MEASURED", "pr_dockq": 0.5},
        })
        for i in range(7)
    ]
    c_m5 = evaluate_paired_comparison(fams_m5, "Arm 3", "Arm 1")
    require(
        c_m5["G"] == 7 and c_m5["m_wc"] == 5 and c_m5["elementary_status"] == "UNTESTABLE_INSUFFICIENT_M",
        f"m=5 must fail resolution even with G=7: {c_m5}",
    )

    # (9d) Single-chain 6-step gatekeeping + Step 6 IUT tests
    def _build_6fam_chain(arm4_fixed_u: float, arm4_rand_u: float, arm2_u: float = 0.55) -> List[Dict[str, Any]]:
        return [
            _make_family_record(f"F{i}", {
                "Arm 0": {"status": "MEASURED", "pr_dockq": 0.20},
                "Arm 0p": {"status": "MEASURED", "pr_dockq": 0.25},
                "Arm 1c": {"status": "MEASURED", "pr_dockq": 0.22},
                "Arm 1": {"status": "MEASURED", "pr_dockq": 0.50},
                "Arm 2": {"status": "MEASURED", "pr_dockq": arm2_u},
                "Arm 3": {"status": "MEASURED", "pr_dockq": 0.72},
                "Arm 4_fixed (K=1)": {"status": "MEASURED", "pr_dockq": arm4_fixed_u},
                "Arm 4_rand (K=1)": {"status": "MEASURED", "pr_dockq": arm4_rand_u},
                "Arm 4 (K=1)": {"status": "MEASURED", "pr_dockq": 0.92},
                "Arm 4_fixed (K=2)": {"status": "MEASURED", "pr_dockq": arm4_fixed_u},
                "Arm 4_rand (K=2)": {"status": "MEASURED", "pr_dockq": arm4_rand_u},
                "Arm 4 (K=2)": {"status": "MEASURED", "pr_dockq": 0.95},
            })
            for i in range(6)
        ]

    # Case 1: All 6 steps (all 7 elementary comparisons) PASS
    ch_pass = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.78, arm4_rand_u=0.76))
    require(
        all(s["confirmatory_status"] == "PASS" for s in ch_pass["steps"])
        and ch_pass["claims"]["active_selection_attribution_k1_confirmed"] is True,
        f"Expected full 6-step pass, got {ch_pass['claims']}",
    )
    step6_p = ch_pass["steps"][5]
    require(step6_p["m_fixed"] == 6 and step6_p["m_rand"] == 6 and step6_p["p_iut"] <= 0.05, "Step 6 separate m missing.")

    # Case 2: Step 6 IUT fails if ONLY fixed passes (rand tied -> fails)
    ch_iut_only_fixed = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.78, arm4_rand_u=0.92))
    require(
        ch_iut_only_fixed["steps"][4]["confirmatory_status"] == "PASS"
        and ch_iut_only_fixed["steps"][5]["confirmatory_status"] != "PASS"
        and ch_iut_only_fixed["claims"]["query_package_gain_k1_confirmed"] is True
        and ch_iut_only_fixed["claims"]["active_selection_attribution_k1_confirmed"] is False,
        "Step 6 IUT MUST fail if only fixed passes and rand fails!",
    )

    # Case 3: Step 6 IUT fails if ONLY rand passes (fixed higher -> fails direction)
    ch_iut_only_rand = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.95, arm4_rand_u=0.76))
    require(
        ch_iut_only_rand["steps"][5]["confirmatory_status"] != "PASS"
        and ch_iut_only_rand["claims"]["active_selection_attribution_k1_confirmed"] is False,
        "Step 6 IUT MUST fail if only rand passes and fixed fails!",
    )

    # Case 4: Early halt — Step 2 fails (`Arm 3 <= Arm 2`), MUST halt Steps 3, 4, 5, 6!
    ch_halt = run_single_chain_6step_gatekeeping(_build_6fam_chain(arm4_fixed_u=0.78, arm4_rand_u=0.76, arm2_u=0.80))
    require(ch_halt["steps"][0]["confirmatory_status"] == "PASS", "Step 1 should pass.")
    require(ch_halt["steps"][1]["confirmatory_status"] == "FAIL_DIRECTION", "Step 2 should fail.")
    for idx in (2, 3, 4, 5):
        require(
            ch_halt["steps"][idx]["confirmatory_status"] == "HALTED_BY_PRIOR_GATE",
            f"Step {idx+1} must be HALTED_BY_PRIOR_GATE after Step 2 failure, got {ch_halt['steps'][idx]['confirmatory_status']}",
        )
    require(
        not any(ch_halt["claims"].values()),
        f"No downstream confirmatory claims allowed after Step 2 failure: {ch_halt['claims']}",
    )

    # (9e) Null-regime family-level FPR Clopper-Pearson CI
    fpr0 = compute_null_regime_fpr_ci({f"NF{i}": False for i in range(8)})
    require(fpr0["fpr_point"] == 0.0 and fpr0["ci_lower"] == 0.0 and 0.30 < fpr0["ci_upper"] < 0.40, f"Unexpected 0/8 CI: {fpr0}")
    fpr_empty = compute_null_regime_fpr_ci({})
    require(fpr_empty["status"] == "NO_ESTIMAND", "Empty null set must return NO_ESTIMAND.")


# ---------------------------------------------------------------------------
# TEST 10: 0 ast.Assert Audit Across ALL Track A Python Files
# ---------------------------------------------------------------------------
def test_10_zero_ast_assert_across_all_modules() -> None:
    py_files = sorted(TRACK_A_DIR.glob("*.py"))
    require(len(py_files) >= 5, f"Expected at least 5 Python modules in {TRACK_A_DIR}, found {len(py_files)}")
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        require(
            len(assert_nodes) == 0,
            f"Found {len(assert_nodes)} ast.Assert node(s) in {py_path.name}!",
        )


# ---------------------------------------------------------------------------
# End-to-End Synthetic Multi-Family Pipeline (Used by 2x Cold-Start Worker)
# ---------------------------------------------------------------------------
def run_synthetic_end_to_end_pipeline() -> Dict[str, Any]:
    """Run deterministic multi-family synthetic pipeline (6 non-null + 2 null families)."""
    qs = build_q_split()
    sealed_bundles: List[Dict[str, Any]] = []
    solver_inputs: List[Tuple[Dict[str, Any], Sequence[Dict[str, Any]], SealedQueryProxyFactory]] = []
    weights_by_family: Dict[str, Dict[Tuple[str, int], float]] = {}
    wobs_by_target: Dict[str, Dict[str, Any]] = {}
    pool_by_target: Dict[str, Sequence[Dict[str, Any]]] = {}

    # 6 independent non-null synthetic families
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
                    "pr_dockq": 0.90 if c["candidate_id"] == "CAND_00_TRUE" else (0.35 if c["candidate_id"] == "CAND_03_EXTENDED" else 0.15),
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
            scenario_spec_id="SPEC_SYN_V1",
            true_atoms=true_atoms,
            true_candidate_id="CAND_00_TRUE",
            loc_obs_specs=loc_specs,
            query_menu_specs=q_specs,
            ground_truth_eval=gt_eval,
            q_split=qs,
            noise_cfg={"scale_true": 1.25, "rel_noise_base": 0.015, "high_q_noise_slope": 0.06},
            is_null_regime=False,
        )
        validate_working_obs_strict(wobs)
        allowed = [m["query_key"] for m in wobs["query_menu_blind_keys"]]
        pfac = SealedQueryProxyFactory(tid, sealed["potential_response_table"], allowed)
        sealed_bundles.append(sealed)
        solver_inputs.append((wobs, pool, pfac))
        weights_by_family[fid] = {("SCEN_MAIN", 0): 1.0}
        wobs_by_target[tid] = wobs
        pool_by_target[tid] = pool

    # 2 dedicated null-regime families (enantiomorph mirror + pure background)
    for n_idx, n_type in enumerate(("ENANTIOMORPH", "PURE_BG")):
        fid = f"SYN_NULL_{n_idx:02d}"
        tid = f"T_SYN_N{n_idx:02d}"
        true_atoms = make_synthetic_rnp_atoms(chiral_offset=1.0 + 0.2 * n_idx)
        if n_type == "ENANTIOMORPH":
            mirror_atoms = make_synthetic_rnp_atoms(mirror_x=True, chiral_offset=1.0 + 0.2 * n_idx)
            pool = [
                {"candidate_id": "POSE_L", "native_score": 0.5, "physical_pass": True, "atoms": true_atoms},
                {"candidate_id": "POSE_D", "native_score": 0.5, "physical_pass": True, "atoms": mirror_atoms},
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
            scenario_spec_id="SPEC_SYN_V1",
            true_atoms=true_atoms,
            true_candidate_id=pool[0]["candidate_id"],
            loc_obs_specs=[],
            query_menu_specs=[{"query_key": "QK_N1", "prot_res_group": ["P:2"], "rna_res_group": ["R:2"], "expected_noise_sd": 1.2}],
            ground_truth_eval=gt_eval,
            q_split=qs,
            noise_cfg=ncfg,
            is_null_regime=True,
            null_regime_type=n_type,
        )
        validate_working_obs_strict(wobs)
        allowed = [m["query_key"] for m in wobs["query_menu_blind_keys"]]
        pfac = SealedQueryProxyFactory(tid, sealed["potential_response_table"], allowed)
        sealed_bundles.append(sealed)
        solver_inputs.append((wobs, pool, pfac))
        wobs_by_target[tid] = wobs
        pool_by_target[tid] = pool

    decisions = run_blind_solver_batch(solver_inputs)
    eval_report = evaluate_frozen_study(
        solver_decisions=decisions,
        sealed_bundles=sealed_bundles,
        cell_weights_by_family=weights_by_family,
        working_obs_by_target=wobs_by_target,
        pool_candidates_by_target=pool_by_target,
    )

    # Verify null-regime families had 0 false positives and q_hold diagnostic is strictly non-selecting
    require(
        eval_report["null_regime_fpr"]["n_null_families"] == 2
        and eval_report["null_regime_fpr"]["n_false_positive_families"] == 0,
        f"Null regime families must have 0 FPR, got {eval_report['null_regime_fpr']}",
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
# TEST 11: 2x Cold-Start Subprocess Bit-Exact Reproducibility
# ---------------------------------------------------------------------------
def test_11_two_cold_start_subprocesses_bit_exact() -> str:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--cold-start-worker"]
    proc1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout1, stderr1 = proc1.communicate()
    stdout2, stderr2 = proc2.communicate()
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
    return str(out1["deterministic_payload_sha256"])


def main() -> int:
    if "--cold-start-worker" in sys.argv:
        summary = run_synthetic_end_to_end_pipeline()
        print(json.dumps(summary, sort_keys=True))
        return 0

    tests: List[Tuple[str, Callable[[], Any]]] = [
        ("01_analytic_2point_debye_self_I0_units", test_01_analytic_2point_debye_self_I0_units),
        ("02_se3_and_atom_permutation_invariance", test_02_se3_and_atom_permutation_invariance),
        ("03_chunked_vs_dense_reference_tolerance", test_03_chunked_vs_dense_reference_tolerance),
        ("04_anti_inverse_crime_and_positive_recovery", test_04_anti_inverse_crime_and_positive_recovery),
        ("05_confounded_negative_controls_must_abstain", test_05_confounded_negative_controls_must_abstain),
        ("06_localization_adversarial_matrix", test_06_localization_adversarial_matrix),
        ("07_prefix_conditioned_transcript_invariance_all_12_budgets", test_07_prefix_conditioned_transcript_invariance_all_12_budgets),
        ("08_workspace_isolation_schema_validator_and_proxy", test_08_workspace_isolation_schema_validator_and_proxy),
        ("09_locked_evaluator_unit_checks", test_09_locked_evaluator_unit_checks),
        ("10_zero_ast_assert_across_all_modules", test_10_zero_ast_assert_across_all_modules),
    ]

    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")

    cold_sha = test_11_two_cold_start_subprocesses_bit_exact()
    print(f"[PASS] 11_two_cold_start_subprocesses_bit_exact (sha256={cold_sha})")
    print(
        json.dumps(
            {
                "gate0_status": "ALL_PASS",
                "n_tests_passed": len(tests) + 1,
                "n_tests_total": len(tests) + 1,
                "deterministic_payload_sha256": cold_sha,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
