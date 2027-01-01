"""Phase 7 Track B1 V3 Frozen 45-Feature Extractor & Equivalent-Copy Canonicalizer.

Extracts the exact frozen 45 inference-only features for Track B1 (`19 native +
14 geometry + 12 consensus`, with external `10 RFM2D` features strictly excluded):
  - Zero access to supervision, ground-truth coordinates, or reference structures.
  - Explicit missingness/imputation tracking (`X_present`, `X_imputed_mask`);
    zero NaN/Inf leak.
  - Equivalent-copy permutation invariance via deterministic canonicalization of
    identical chemical entity copies (`token_entity_id`) and symmetry-aware
    pairwise consensus alignment.
  - Deterministic tie-break key `(score_desc, native_score_desc, slot_id_asc)`.
  - Full cryptographic re-verification (`compute_feature_table_sha256` &
    `verify_feature_table_integrity`) binding every feature table to its
    `release_date`, `registry_id`, `base_checkpoint_sha256`, `pool_manifest_sha256`,
    and per-slot `coords_sha256` (0..9).

Zero legacy imports, zero `ast.Assert`, pure CPU.
"""
from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

THIS_DIR = str(Path(__file__).resolve().parent)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from trackb1_contract_v3 import (  # noqa: E402
    BASE_CHECKPOINT_SHA256,
    CLASH_CUTOFF_A,
    CLASH_THRESHOLD_PER_ATOM,
    O3P_IDEAL_DIST_A,
    O3P_MAX_DIST_A,
    O3P_MIN_DIST_A,
    REQUIRED_SLOT_IDS,
    SCHEMA_VERSION,
    STRICT_POOL_SIZE,
    BlindTargetPool,
    BlindTopology,
    TrackB1ContractError,
    TrackB1IntegrityError,
    require_valid_sha256_hex,
    sha256_hex_array,
    sha256_hex_json,
    validate_blind_topology,
    validate_iso_date_in_partition,
    validate_no_forbidden_benchmark_tag,
    validate_nonempty_str,
    validate_partition,
    verify_blind_target_pool_integrity,
)

# ---------------------------------------------------------------------------
# Frozen 45-Feature Specification (19 Native + 14 Geometry + 12 Consensus)
# External 10 RFM2D features are STRICTLY EXCLUDED.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    index: int
    name: str
    group: str
    unit: str
    is_binary_indicator: bool
    imputation_flag_feature: Optional[str]
    default_imputed_value: float = 0.0


FEATURE_SPEC_45: Tuple[FeatureSpec, ...] = (
    # --- Family 1: Native Protenix-v2 Confidence (19 features) ---
    FeatureSpec(0, "nat_ranking_score", "native", "confidence_0_1", False, None),
    FeatureSpec(1, "nat_ranking_rel_mean", "native", "delta_confidence", False, None),
    FeatureSpec(2, "nat_ranking_rel_max", "native", "delta_confidence", False, None),
    FeatureSpec(3, "nat_ranking_z", "native", "z_score", False, None),
    FeatureSpec(4, "nat_ptm", "native", "ptm_0_1", False, None),
    FeatureSpec(5, "nat_ptm_rel_mean", "native", "delta_ptm", False, None),
    FeatureSpec(6, "nat_iptm", "native", "iptm_0_1", False, "nat_iptm_present"),
    FeatureSpec(7, "nat_iptm_present", "native", "indicator_0_1", True, None),
    FeatureSpec(8, "nat_iptm_rel_mean", "native", "delta_iptm", False, "nat_iptm_present"),
    FeatureSpec(9, "nat_gpde", "native", "angstrom", False, None),
    FeatureSpec(10, "nat_gpde_rel_mean", "native", "delta_angstrom", False, None),
    FeatureSpec(11, "nat_plddt", "native", "plddt_0_100", False, None),
    FeatureSpec(12, "nat_plddt_rel_mean", "native", "delta_plddt", False, None),
    FeatureSpec(13, "nat_rna_plddt", "native", "plddt_0_100", False, "nat_rna_plddt_present"),
    FeatureSpec(14, "nat_rna_plddt_present", "native", "indicator_0_1", True, None),
    FeatureSpec(15, "nat_mean_pae", "native", "angstrom", False, "nat_mean_pae_present"),
    FeatureSpec(16, "nat_mean_pae_present", "native", "indicator_0_1", True, None),
    FeatureSpec(17, "nat_iface_pae", "native", "angstrom", False, "nat_iface_pae_present"),
    FeatureSpec(18, "nat_iface_pae_present", "native", "indicator_0_1", True, None),
    # --- Family 2: Reference-Free Physical Geometry & Sterics (14 features) ---
    FeatureSpec(19, "geom_clash_lt2_per_atom", "geometry", "clashes_per_atom", False, None),
    FeatureSpec(20, "geom_clash_rel_mean", "geometry", "delta_clashes_per_atom", False, None),
    FeatureSpec(21, "geom_clash_gt_0005", "geometry", "indicator_0_1", True, None),
    FeatureSpec(22, "geom_clash_excess_0005", "geometry", "clashes_per_atom", False, None),
    FeatureSpec(23, "geom_clash_rna_lt2_per_atom", "geometry", "clashes_per_rna_atom", False, None),
    FeatureSpec(24, "geom_o3p_bad_frac", "geometry", "fraction_0_1", False, "geom_o3p_present"),
    FeatureSpec(25, "geom_o3p_present", "geometry", "indicator_0_1", True, None),
    FeatureSpec(26, "geom_o3p_mean_abs_dev", "geometry", "angstrom", False, "geom_o3p_present"),
    FeatureSpec(27, "geom_o3p_rel_mean", "geometry", "delta_fraction", False, "geom_o3p_present"),
    FeatureSpec(28, "geom_rna_rg", "geometry", "angstrom", False, None),
    FeatureSpec(29, "geom_rna_rg_abs_rel_dev", "geometry", "relative_ratio", False, None),
    FeatureSpec(30, "geom_rna_rg_signed_rel_dev", "geometry", "relative_ratio", False, None),
    FeatureSpec(31, "geom_log1p_n_rna_tokens", "geometry", "log_count", False, None),
    FeatureSpec(32, "geom_is_rnp_or_mixed", "geometry", "indicator_0_1", True, None),
    # --- Family 3: S=10 Candidate-Pool Structural Consensus (12 features) ---
    FeatureSpec(33, "cons_c1_lddt_mean", "consensus", "lddt_0_1", False, None),
    FeatureSpec(34, "cons_c1_lddt_median", "consensus", "lddt_0_1", False, None),
    FeatureSpec(35, "cons_c1_lddt_max", "consensus", "lddt_0_1", False, None),
    FeatureSpec(36, "cons_c1_lddt_min", "consensus", "lddt_0_1", False, None),
    FeatureSpec(37, "cons_c1_lddt_rel_mean", "consensus", "delta_lddt", False, None),
    FeatureSpec(38, "cons_rna_atom_lddt_mean", "consensus", "lddt_0_1", False, None),
    FeatureSpec(39, "cons_rna_atom_lddt_median", "consensus", "lddt_0_1", False, None),
    FeatureSpec(40, "cons_rna_atom_lddt_rel_mean", "consensus", "delta_lddt", False, None),
    FeatureSpec(41, "cons_iface_lddt_mean", "consensus", "lddt_0_1", False, "cons_iface_present"),
    FeatureSpec(42, "cons_iface_present", "consensus", "indicator_0_1", True, None),
    FeatureSpec(43, "cons_c1_rmsd_median", "consensus", "angstrom", False, None),
    FeatureSpec(44, "cons_c1_rmsd_rel_mean", "consensus", "delta_angstrom", False, None),
)

FEATURE_NAMES_45: Tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPEC_45)
FEATURE_INDEX_BY_NAME: Mapping[str, int] = {spec.name: spec.index for spec in FEATURE_SPEC_45}
BINARY_INDICATOR_FEATURE_INDICES: Tuple[int, ...] = tuple(
    spec.index for spec in FEATURE_SPEC_45 if spec.is_binary_indicator
)

MODEL_FEATURE_INDICES: Mapping[str, Tuple[int, ...]] = {
    "B1_19": tuple(range(0, 19)),
    "B1_33": tuple(range(0, 33)),
    "B1_45": tuple(range(0, 45)),
}


def get_feature_indices_for_model(model_id: str) -> Tuple[int, ...]:
    """Return frozen feature column indices for a linear Track B1 model."""
    if model_id not in MODEL_FEATURE_INDICES:
        raise TrackB1ContractError(
            f"Unknown linear feature set `{model_id}`; valid={sorted(MODEL_FEATURE_INDICES.keys())}"
        )
    return MODEL_FEATURE_INDICES[model_id]


# ---------------------------------------------------------------------------
# Deterministic Tie-Break Ranking Helper
# ---------------------------------------------------------------------------


def rank_candidates_deterministic(
    scores: Sequence[float],
    native_ranking_scores: Sequence[float],
    slot_ids: Sequence[int],
) -> Tuple[int, ...]:
    """Rank candidates by exact deterministic key `(score_desc, native_score_desc, slot_id_asc)`.

    Returns a tuple of candidate slot_ids in descending rank order (index 0 = Top-1).
    """
    n = len(scores)
    if n == 0 or len(native_ranking_scores) != n or len(slot_ids) != n:
        raise TrackB1ContractError(
            f"Mismatched or empty ranking inputs: len(scores)={len(scores)}, "
            f"len(native)={len(native_ranking_scores)}, len(slot_ids)={len(slot_ids)}"
        )
    keys: List[Tuple[float, float, int]] = []
    seen_slots: set[int] = set()
    for i in range(n):
        raw_sc = scores[i]
        raw_nat = native_ranking_scores[i]
        raw_sid = slot_ids[i]
        if isinstance(raw_sc, bool) or isinstance(raw_nat, bool) or isinstance(raw_sid, bool):
            raise TrackB1IntegrityError("Boolean values are forbidden in ranking keys")
        if not isinstance(raw_sid, (int, np.integer)):
            raise TrackB1ContractError(f"slot_id must be int; got {raw_sid!r}")
        sc = float(raw_sc)
        nat = float(raw_nat)
        sid = int(raw_sid)
        if not math.isfinite(sc) or not math.isfinite(nat):
            raise TrackB1IntegrityError(
                f"Non-finite ranking key on slot {sid}: score={sc!r}, native={nat!r}"
            )
        if sid in seen_slots:
            raise TrackB1ContractError(f"Duplicate slot_id `{sid}` in ranking input")
        seen_slots.add(sid)
        sc_clean = 0.0 if sc == 0.0 else sc
        nat_clean = 0.0 if nat == 0.0 else nat
        keys.append((-sc_clean, -nat_clean, sid))

    keys.sort()
    return tuple(k[2] for k in keys)


# ---------------------------------------------------------------------------
# Equivalent-Copy Permutation Invariance Canonicalizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalStructure:
    coords: np.ndarray                 # float64 [n_atoms, 3]
    topology: BlindTopology
    entity_copy_atom_blocks: Tuple[Tuple[np.ndarray, ...], ...]


def _extract_chain_atom_lists(
    topo: BlindTopology,
) -> Dict[Tuple[int, int], Tuple[List[int], List[int]]]:
    """Map (entity_id, asym_id) -> (ordered_tokens, ordered_atoms)."""
    tokens_by_chain: Dict[Tuple[int, int], List[int]] = {}
    for t_idx in range(topo.n_tokens):
        key = (int(topo.token_entity_id[t_idx]), int(topo.token_asym_id[t_idx]))
        tokens_by_chain.setdefault(key, []).append(t_idx)

    atoms_by_token: Dict[int, List[int]] = {t: [] for t in range(topo.n_tokens)}
    for a_idx in range(topo.n_atoms):
        atoms_by_token[int(topo.atom_to_token[a_idx])].append(a_idx)
    for t_idx in atoms_by_token:
        atoms_by_token[t_idx].sort(key=lambda a: int(topo.atom_role_in_token[a]))

    out: Dict[Tuple[int, int], Tuple[List[int], List[int]]] = {}
    for chain_key, t_list in tokens_by_chain.items():
        t_ordered = sorted(t_list, key=lambda t: int(topo.token_entity_res_idx[t]))
        a_ordered: List[int] = []
        for t in t_ordered:
            a_ordered.extend(atoms_by_token[t])
        out[chain_key] = (t_ordered, a_ordered)
    return out


def canonicalize_equivalent_copies(
    coords: np.ndarray,
    topo: BlindTopology,
) -> CanonicalStructure:
    """Deterministically canonicalize equivalent chemical entity copies (bit-exact invariant)."""
    validate_blind_topology(topo)
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape != (topo.n_atoms, 3) or not np.all(np.isfinite(pts)):
        raise TrackB1IntegrityError(
            f"Invalid coordinates passed to canonicalize_equivalent_copies: shape={pts.shape}"
        )
    pts = np.where(pts == 0.0, 0.0, pts)

    lex_all = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))
    mu_all = np.mean(pts[lex_all], axis=0)

    chains = _extract_chain_atom_lists(topo)
    chain_centroids: Dict[Tuple[int, int], np.ndarray] = {}
    chain_pts: Dict[Tuple[int, int], np.ndarray] = {}
    for ck, (_, a_list) in chains.items():
        cp = pts[np.asarray(a_list, dtype=np.int64)]
        chain_pts[ck] = cp
        chain_centroids[ck] = np.mean(cp, axis=0)

    by_entity: Dict[int, List[Tuple[int, int]]] = {}
    for ck in chains.keys():
        by_entity.setdefault(ck[0], []).append(ck)

    ordered_chains: List[Tuple[int, int]] = []
    entity_copy_counts: List[Tuple[int, int]] = []
    for ent_id in sorted(by_entity.keys()):
        ck_list = by_entity[ent_id]
        keyed: List[Tuple[Any, Tuple[int, int]]] = []
        for ck in ck_list:
            cp = chain_pts[ck]
            mu_c = chain_centroids[ck]
            d_cent = round(float(np.linalg.norm(mu_c - mu_all)), 9)
            sq = np.sum((cp - mu_c) ** 2, axis=1)
            rg_c = round(float(np.sqrt(np.mean(np.sort(sq)))), 9)
            inter_profile = tuple(
                sorted(
                    (
                        other_ck[0],
                        round(float(np.linalg.norm(mu_c - chain_centroids[other_ck])), 9),
                    )
                    for other_ck in chains.keys()
                    if other_ck != ck
                )
            )
            mu_round = tuple(round(float(v), 12) for v in mu_c)
            p0_round = tuple(round(float(v), 12) for v in cp[0])
            raw_bytes = np.ascontiguousarray(cp, dtype="<f8").tobytes()
            sort_key = (d_cent, rg_c, inter_profile, mu_round, p0_round, raw_bytes)
            keyed.append((sort_key, ck))
        keyed.sort(key=lambda item: item[0])
        for _, ck in keyed:
            ordered_chains.append(ck)
        entity_copy_counts.append((ent_id, len(keyed)))

    new_to_old_token: List[int] = []
    new_to_old_atom: List[int] = []
    new_token_asym: List[int] = []
    entity_blocks_list: List[Tuple[np.ndarray, ...]] = []

    chain_cursor = 0
    atom_cursor = 0
    for ent_id, n_copies in entity_copy_counts:
        copy_atom_blocks: List[np.ndarray] = []
        for _ in range(n_copies):
            ck = ordered_chains[chain_cursor]
            t_list, a_list = chains[ck]
            new_to_old_token.extend(t_list)
            new_token_asym.extend([chain_cursor] * len(t_list))
            new_to_old_atom.extend(a_list)
            block = np.arange(atom_cursor, atom_cursor + len(a_list), dtype=np.int64)
            copy_atom_blocks.append(block)
            atom_cursor += len(a_list)
            chain_cursor += 1
        entity_blocks_list.append(tuple(copy_atom_blocks))

    t_perm = np.asarray(new_to_old_token, dtype=np.int64)
    a_perm = np.asarray(new_to_old_atom, dtype=np.int64)

    old_to_new_token = np.empty(topo.n_tokens, dtype=np.int64)
    old_to_new_token[t_perm] = np.arange(topo.n_tokens, dtype=np.int64)

    old_to_new_atom = np.empty(topo.n_atoms, dtype=np.int64)
    old_to_new_atom[a_perm] = np.arange(topo.n_atoms, dtype=np.int64)

    canon_coords = pts[a_perm].copy()
    canon_a2t = old_to_new_token[topo.atom_to_token[a_perm]]
    canon_arole = topo.atom_role_in_token[a_perm].copy()
    canon_tasym = np.asarray(new_token_asym, dtype=np.int64)
    canon_tent = topo.token_entity_id[t_perm].copy()
    canon_tres = topo.token_entity_res_idx[t_perm].copy()
    canon_trna = topo.token_is_rna[t_perm].copy()
    canon_tprot = topo.token_is_prot[t_perm].copy()

    raw_c1p = topo.token_c1p_atom_idx[t_perm]
    canon_c1p = np.where(raw_c1p >= 0, old_to_new_atom[np.maximum(raw_c1p, 0)], -1).astype(np.int64)

    raw_ca = topo.token_ca_atom_idx[t_perm]
    canon_ca = np.where(raw_ca >= 0, old_to_new_atom[np.maximum(raw_ca, 0)], -1).astype(np.int64)

    if topo.covalent_o3p_pairs.shape[0] > 0:
        mapped_o3p = old_to_new_atom[topo.covalent_o3p_pairs]
        o3p_order = np.lexsort((mapped_o3p[:, 1], mapped_o3p[:, 0]))
        canon_o3p = mapped_o3p[o3p_order].astype(np.int64, copy=True)
    else:
        canon_o3p = np.zeros((0, 2), dtype=np.int64)

    canon_topo = BlindTopology(
        n_tokens=topo.n_tokens,
        n_atoms=topo.n_atoms,
        atom_to_token=canon_a2t,
        atom_role_in_token=canon_arole,
        token_asym_id=canon_tasym,
        token_entity_id=canon_tent,
        token_entity_res_idx=canon_tres,
        token_is_rna=canon_trna,
        token_is_prot=canon_tprot,
        token_c1p_atom_idx=canon_c1p,
        token_ca_atom_idx=canon_ca,
        covalent_o3p_pairs=canon_o3p,
    )
    return CanonicalStructure(
        coords=canon_coords,
        topology=canon_topo,
        entity_copy_atom_blocks=tuple(entity_blocks_list),
    )


def _build_copy_atom_permutations(
    entity_copy_atom_blocks: Tuple[Tuple[np.ndarray, ...], ...],
    n_atoms: int,
    *,
    max_perms: int = 24,
) -> List[np.ndarray]:
    """Generate equivalent-copy atom permutations when total group order <= max_perms."""
    total_order = 1
    per_entity_perms: List[List[Tuple[int, ...]]] = []
    for blocks in entity_copy_atom_blocks:
        k = len(blocks)
        fact = math.factorial(k)
        total_order *= fact
        if total_order > max_perms:
            return [np.arange(n_atoms, dtype=np.int64)]
        per_entity_perms.append(list(itertools.permutations(range(k))))

    if total_order == 1:
        return [np.arange(n_atoms, dtype=np.int64)]

    atom_perms: List[np.ndarray] = []
    for combo in itertools.product(*per_entity_perms):
        perm = np.arange(n_atoms, dtype=np.int64)
        for ent_idx, p_tuple in enumerate(combo):
            blocks = entity_copy_atom_blocks[ent_idx]
            for dst_copy, src_copy in enumerate(p_tuple):
                perm[blocks[dst_copy]] = blocks[src_copy]
        atom_perms.append(perm)
    return atom_perms


# ---------------------------------------------------------------------------
# Reference-Free Geometry & Consensus Primitives (Deterministic FP64)
# ---------------------------------------------------------------------------


def _rel_stats_with_mask(
    arr: np.ndarray,
    present: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(arr)
    if not np.any(present):
        z = np.zeros(n, dtype=np.float64)
        return z, z, z
    vals = arr[present]
    mu = float(np.mean(vals))
    mx = float(np.max(vals))
    sd = float(np.std(vals))
    rel_mean = np.where(present, arr - mu, 0.0)
    rel_max = np.where(present, arr - mx, 0.0)
    if sd > 1e-12:
        zscore = np.where(present, (arr - mu) / (sd + 1e-6), 0.0)
    else:
        zscore = np.zeros(n, dtype=np.float64)
    return rel_mean, rel_max, zscore


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    pc = p - np.mean(p, axis=0, keepdims=True)
    qc = q - np.mean(q, axis=0, keepdims=True)
    H = pc.T @ qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt = Vt.copy()
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    diff = pc @ R.T - qc
    sq = np.sort(np.sum(diff * diff, axis=1))
    return float(np.sqrt(np.mean(sq)))


def _pairwise_point_lddt_directed(
    pts_ref: np.ndarray,
    pts_mob: np.ndarray,
    *,
    cutoff: float = 15.0,
) -> float:
    n = len(pts_ref)
    if n < 2:
        return 1.0
    if n <= 512:
        da = np.linalg.norm(pts_ref[:, None, :] - pts_ref[None, :, :], axis=-1)
        db = np.linalg.norm(pts_mob[:, None, :] - pts_mob[None, :, :], axis=-1)
        mask = (da < cutoff) & (~np.eye(n, dtype=bool))
        if not np.any(mask):
            return 1.0
        err = np.abs(da - db)
        s = 0.25 * (
            (err < 0.5).astype(np.float64)
            + (err < 1.0).astype(np.float64)
            + (err < 2.0).astype(np.float64)
            + (err < 4.0).astype(np.float64)
        )
        cnt = np.sum(mask, axis=1)
        valid_pts = cnt > 0
        if not np.any(valid_pts):
            return 1.0
        per_pt = np.sum(s * mask, axis=1)[valid_pts] / cnt[valid_pts]
        return float(np.mean(np.sort(per_pt)))

    tree = cKDTree(pts_ref)
    nbrs = tree.query_ball_point(pts_ref, r=cutoff)
    scores: List[float] = []
    for i, nb in enumerate(nbrs):
        if len(nb) <= 1:
            continue
        idx = np.asarray([j for j in nb if j != i], dtype=np.int64)
        da = np.linalg.norm(pts_ref[idx] - pts_ref[i], axis=1)
        db = np.linalg.norm(pts_mob[idx] - pts_mob[i], axis=1)
        err = np.abs(da - db)
        sv = 0.25 * (
            (err < 0.5).astype(np.float64)
            + (err < 1.0).astype(np.float64)
            + (err < 2.0).astype(np.float64)
            + (err < 4.0).astype(np.float64)
        )
        scores.append(float(np.mean(np.sort(sv))))
    if not scores:
        return 1.0
    return float(np.mean(np.sort(np.asarray(scores, dtype=np.float64))))


def _pairwise_point_lddt_symmetric(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    cutoff: float = 15.0,
) -> float:
    return 0.5 * (
        _pairwise_point_lddt_directed(pts_a, pts_b, cutoff=cutoff)
        + _pairwise_point_lddt_directed(pts_b, pts_a, cutoff=cutoff)
    )


def _interface_lddt_directed(
    rna_ref: np.ndarray,
    prot_ref: np.ndarray,
    rna_mob: np.ndarray,
    prot_mob: np.ndarray,
    *,
    cutoff: float = 15.0,
) -> Optional[float]:
    if len(rna_ref) == 0 or len(prot_ref) == 0:
        return None
    tree_p = cKDTree(prot_ref)
    nbrs = tree_p.query_ball_point(rna_ref, r=cutoff)
    scores: List[float] = []
    for i, nb in enumerate(nbrs):
        if not nb:
            continue
        idx = np.asarray(nb, dtype=np.int64)
        da = np.linalg.norm(prot_ref[idx] - rna_ref[i], axis=1)
        db = np.linalg.norm(prot_mob[idx] - rna_mob[i], axis=1)
        err = np.abs(da - db)
        sv = 0.25 * (
            (err < 0.5).astype(np.float64)
            + (err < 1.0).astype(np.float64)
            + (err < 2.0).astype(np.float64)
            + (err < 4.0).astype(np.float64)
        )
        scores.append(float(np.mean(np.sort(sv))))
    if not scores:
        return None
    return float(np.mean(np.sort(np.asarray(scores, dtype=np.float64))))


def _compute_single_draw_geometry(
    canon_coords: np.ndarray,
    canon_topo: BlindTopology,
) -> Dict[str, Any]:
    pts = canon_coords
    n_atom = int(pts.shape[0])
    a2t = canon_topo.atom_to_token
    atom_chain = canon_topo.token_asym_id[a2t]
    atom_res = canon_topo.token_entity_res_idx[a2t]
    atom_is_rna = canon_topo.token_is_rna[a2t]

    clash_rate = 0.0
    clash_rna_rate = 0.0
    if n_atom >= 2:
        pairs = cKDTree(pts).query_pairs(r=CLASH_CUTOFF_A, output_type="ndarray")
        if len(pairs) > 0:
            i_idx = pairs[:, 0]
            j_idx = pairs[:, 1]
            non_nb = (atom_chain[i_idx] != atom_chain[j_idx]) | (
                np.abs(atom_res[i_idx] - atom_res[j_idx]) > 1
            )
            clash_rate = float(int(np.sum(non_nb))) / float(n_atom)
            rna_inv = non_nb & (atom_is_rna[i_idx] | atom_is_rna[j_idx])
            n_rna_atoms = int(np.sum(atom_is_rna))
            clash_rna_rate = float(int(np.sum(rna_inv))) / float(max(n_rna_atoms, 1))

    o3p_pairs = canon_topo.covalent_o3p_pairs
    if o3p_pairs.shape[0] > 0:
        d_o3p = np.linalg.norm(pts[o3p_pairs[:, 0]] - pts[o3p_pairs[:, 1]], axis=1)
        o3p_bad = float(int(np.sum((d_o3p < O3P_MIN_DIST_A) | (d_o3p > O3P_MAX_DIST_A)))) / float(
            o3p_pairs.shape[0]
        )
        o3p_dev = float(np.mean(np.sort(np.abs(d_o3p - O3P_IDEAL_DIST_A))))
        o3p_present = True
    else:
        o3p_bad = 0.0
        o3p_dev = 0.0
        o3p_present = False

    c1_ok = canon_topo.token_c1p_atom_idx[canon_topo.token_c1p_atom_idx >= 0]
    r_pts = pts[c1_ok] if len(c1_ok) >= 2 else pts[atom_is_rna]
    if len(r_pts) >= 2:
        lex_r = np.lexsort((r_pts[:, 2], r_pts[:, 1], r_pts[:, 0]))
        r_sorted = r_pts[lex_r]
        r_mean = np.mean(r_sorted, axis=0, keepdims=True)
        sq = np.sort(np.sum((r_sorted - r_mean) ** 2, axis=1))
        rg = float(np.sqrt(np.mean(sq)))
    else:
        rg = 0.0

    return {
        "clash_lt2_per_atom": clash_rate,
        "clash_gt_0005": float(clash_rate > CLASH_THRESHOLD_PER_ATOM),
        "clash_excess_0005": float(max(0.0, clash_rate - CLASH_THRESHOLD_PER_ATOM)),
        "clash_rna_lt2_per_atom": clash_rna_rate,
        "o3p_bad_frac": o3p_bad,
        "o3p_present": o3p_present,
        "o3p_mean_abs_dev": o3p_dev,
        "rna_rg": rg,
    }


# ---------------------------------------------------------------------------
# Feature Table V3 & Full Integrity Re-Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetFeatureTable:
    """Strictly blind 45-feature table cryptographically bound to one S=10 pool."""

    schema_version: str
    target_id: str
    family_id: str
    partition: str
    release_date: str
    registry_id: str
    base_checkpoint_sha256: str
    pool_manifest_sha256: str
    slot_ids: Tuple[int, ...]
    coords_sha256: Tuple[str, ...]
    feature_names: Tuple[str, ...]
    X: np.ndarray                     # float64 [10, 45], 100% finite (0.0 where imputed)
    X_present: np.ndarray             # bool [10, 45]
    X_imputed_mask: np.ndarray        # bool [10, 45], exact ~X_present
    native_ranking_score: np.ndarray  # float64 [10]
    clash_lt2_per_atom: np.ndarray    # float64 [10]
    o3p_present_mask: np.ndarray      # bool [10]
    o3p_bad_frac: np.ndarray          # float64 [10]
    feature_table_sha256: str


def compute_feature_table_sha256(
    *,
    schema_version: str,
    target_id: str,
    family_id: str,
    partition: str,
    release_date: str,
    registry_id: str,
    base_checkpoint_sha256: str,
    pool_manifest_sha256: str,
    slot_ids: Sequence[int],
    coords_sha256: Sequence[str],
    feature_names: Sequence[str],
    X: np.ndarray,
    X_present: np.ndarray,
    X_imputed_mask: np.ndarray,
    native_ranking_score: np.ndarray,
    clash_lt2_per_atom: np.ndarray,
    o3p_present_mask: np.ndarray,
    o3p_bad_frac: np.ndarray,
) -> str:
    """Compute canonical SHA-256 over ALL fields of a TargetFeatureTable."""
    payload = {
        "schema_version": schema_version,
        "target_id": target_id,
        "family_id": family_id,
        "partition": partition,
        "release_date": release_date,
        "registry_id": registry_id,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "pool_manifest_sha256": pool_manifest_sha256,
        "slot_ids": [int(s) for s in slot_ids],
        "coords_sha256": [str(c) for c in coords_sha256],
        "feature_names": [str(n) for n in feature_names],
        "X_sha256": sha256_hex_array(X, dtype=np.float64),
        "X_present_sha256": sha256_hex_array(X_present, dtype=np.bool_),
        "X_imputed_mask_sha256": sha256_hex_array(X_imputed_mask, dtype=np.bool_),
        "native_ranking_score_sha256": sha256_hex_array(native_ranking_score, dtype=np.float64),
        "clash_lt2_per_atom_sha256": sha256_hex_array(clash_lt2_per_atom, dtype=np.float64),
        "o3p_present_mask_sha256": sha256_hex_array(o3p_present_mask, dtype=np.bool_),
        "o3p_bad_frac_sha256": sha256_hex_array(o3p_bad_frac, dtype=np.float64),
    }
    return sha256_hex_json(payload)


def verify_feature_table_integrity(ft: TargetFeatureTable) -> TargetFeatureTable:
    """Fail-closed re-verification of EVERY field and recomputed SHA-256 on TargetFeatureTable."""
    if not isinstance(ft, TargetFeatureTable):
        raise TrackB1ContractError(
            f"Expected TargetFeatureTable; got {type(ft).__name__}"
        )
    if ft.schema_version != SCHEMA_VERSION:
        raise TrackB1ContractError(
            f"TargetFeatureTable schema_version `{ft.schema_version}` != `{SCHEMA_VERSION}`"
        )
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(ft.target_id, "target_id"), "target_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(ft.family_id, "family_id"), "family_id")
    validate_no_forbidden_benchmark_tag(validate_nonempty_str(ft.registry_id, "registry_id"), "registry_id")
    part = validate_partition(ft.partition)
    validate_iso_date_in_partition(ft.release_date, part)
    if ft.base_checkpoint_sha256 != BASE_CHECKPOINT_SHA256:
        raise TrackB1IntegrityError(
            f"TargetFeatureTable `{ft.target_id}` base_checkpoint_sha256 mismatch"
        )
    require_valid_sha256_hex(ft.pool_manifest_sha256, "pool_manifest_sha256")
    require_valid_sha256_hex(ft.feature_table_sha256, "feature_table_sha256")

    if tuple(ft.slot_ids) != REQUIRED_SLOT_IDS or any(isinstance(s, bool) for s in ft.slot_ids):
        raise TrackB1IntegrityError(
            f"TargetFeatureTable `{ft.target_id}` slot_ids must be contiguous 0..9"
        )
    if len(ft.coords_sha256) != STRICT_POOL_SIZE:
        raise TrackB1IntegrityError(
            f"TargetFeatureTable `{ft.target_id}` must carry {STRICT_POOL_SIZE} coords_sha256"
        )
    for s_idx, csha in enumerate(ft.coords_sha256):
        require_valid_sha256_hex(csha, f"ft[{ft.target_id}].coords_sha256[{s_idx}]")
    if tuple(ft.feature_names) != FEATURE_NAMES_45:
        raise TrackB1IntegrityError(
            f"TargetFeatureTable `{ft.target_id}` feature_names do not match frozen FEATURE_NAMES_45"
        )

    X = np.asarray(ft.X, dtype=np.float64)
    Xp = np.asarray(ft.X_present, dtype=np.bool_)
    Ximp = np.asarray(ft.X_imputed_mask, dtype=np.bool_)
    if X.shape != (STRICT_POOL_SIZE, len(FEATURE_NAMES_45)):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` invalid X shape {X.shape}")
    if Xp.shape != X.shape or Ximp.shape != X.shape:
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` mask shape mismatch")
    if not np.all(np.isfinite(X)):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` contains non-finite X")
    if not np.array_equal(Ximp, ~Xp):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` X_imputed_mask != ~X_present")
    if np.any(X[~Xp] != 0.0):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` non-zero imputed entry")

    rk = np.asarray(ft.native_ranking_score, dtype=np.float64)
    clash = np.asarray(ft.clash_lt2_per_atom, dtype=np.float64)
    o3p_p = np.asarray(ft.o3p_present_mask, dtype=np.bool_)
    o3p_b = np.asarray(ft.o3p_bad_frac, dtype=np.float64)
    for name, arr in (("native_ranking_score", rk), ("clash_lt2_per_atom", clash), ("o3p_bad_frac", o3p_b)):
        if arr.shape != (STRICT_POOL_SIZE,) or not np.all(np.isfinite(arr)):
            raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` invalid `{name}`")
    if o3p_p.shape != (STRICT_POOL_SIZE,):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` invalid o3p_present_mask")
    if not np.array_equal(rk, X[:, 0]):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` native_ranking_score != X[:,0]")
    if not np.array_equal(clash, X[:, 19]):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` clash_lt2_per_atom != X[:,19]")
    if not np.array_equal(o3p_b, X[:, 24]):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` o3p_bad_frac != X[:,24]")
    if not np.array_equal(o3p_p, X[:, 25] > 0.5):
        raise TrackB1IntegrityError(f"TargetFeatureTable `{ft.target_id}` o3p_present_mask != X[:,25]")

    actual_sha = compute_feature_table_sha256(
        schema_version=ft.schema_version,
        target_id=ft.target_id,
        family_id=ft.family_id,
        partition=ft.partition,
        release_date=ft.release_date,
        registry_id=ft.registry_id,
        base_checkpoint_sha256=ft.base_checkpoint_sha256,
        pool_manifest_sha256=ft.pool_manifest_sha256,
        slot_ids=ft.slot_ids,
        coords_sha256=ft.coords_sha256,
        feature_names=ft.feature_names,
        X=X,
        X_present=Xp,
        X_imputed_mask=Ximp,
        native_ranking_score=rk,
        clash_lt2_per_atom=clash,
        o3p_present_mask=o3p_p,
        o3p_bad_frac=o3p_b,
    )
    if actual_sha != ft.feature_table_sha256:
        raise TrackB1IntegrityError(
            f"TargetFeatureTable `{ft.target_id}` feature_table_sha256 mismatch: "
            f"declared `{ft.feature_table_sha256}`, computed `{actual_sha}`"
        )
    return ft


def extract_features_for_pool(pool: BlindTargetPool) -> TargetFeatureTable:
    """Extract the frozen 45 inference-only features on a strict S=10 BlindTargetPool.

    Strictly rejects S1DiagnosticView or any tampered/invalid BlindTargetPool.
    """
    if not isinstance(pool, BlindTargetPool):
        raise TrackB1ContractError(
            f"Formal S=10 feature extraction requires BlindTargetPool; got {type(pool).__name__}"
        )
    verify_blind_target_pool_integrity(pool)

    S = STRICT_POOL_SIZE
    slot_ids = tuple(int(c.slot_id) for c in pool.candidates)
    coords_shas = tuple(str(c.coords_sha256) for c in pool.candidates)

    canon_structs = [
        canonicalize_equivalent_copies(pool.candidates[s].coords, pool.topology)
        for s in range(S)
    ]
    canon_topo = canon_structs[0].topology
    canon_xyz = [cs.coords for cs in canon_structs]
    copy_atom_perms = _build_copy_atom_permutations(
        canon_structs[0].entity_copy_atom_blocks,
        canon_topo.n_atoms,
        max_perms=24,
    )

    # --- Family 1: Native Protenix-v2 Confidence (19 features) ---
    def _extract_native_col(key: str, *, mandatory: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        vals = np.zeros(S, dtype=np.float64)
        pres = np.zeros(S, dtype=np.bool_)
        for s in range(S):
            raw_v = pool.candidates[s].native_scores.get(key, None)
            if raw_v is None:
                if mandatory:
                    raise TrackB1IntegrityError(
                        f"Mandatory native score `{key}` missing on `{pool.target_id}` slot {s}"
                    )
                vals[s] = 0.0
                pres[s] = False
            else:
                fv = float(raw_v)
                if not math.isfinite(fv):
                    raise TrackB1IntegrityError(
                        f"Non-finite native score `{key}` on `{pool.target_id}` slot {s}"
                    )
                vals[s] = 0.0 if fv == 0.0 else fv
                pres[s] = True
        return vals, pres

    rk, rk_p = _extract_native_col("ranking_score", mandatory=True)
    rk_rm, rk_rmax, rk_z = _rel_stats_with_mask(rk, rk_p)

    ptm, ptm_p = _extract_native_col("ptm")
    ptm_rm, _, _ = _rel_stats_with_mask(ptm, ptm_p)

    iptm, iptm_p = _extract_native_col("iptm")
    iptm_rm, _, _ = _rel_stats_with_mask(iptm, iptm_p)

    gpde, gpde_p = _extract_native_col("gpde")
    gpde_rm, _, _ = _rel_stats_with_mask(gpde, gpde_p)

    plddt, plddt_p = _extract_native_col("plddt_mean_0_100")
    plddt_rm, _, _ = _rel_stats_with_mask(plddt, plddt_p)

    rna_plddt, rna_plddt_p = _extract_native_col("rna_mean_plddt")
    mean_pae, mean_pae_p = _extract_native_col("mean_pae")
    iface_pae, iface_pae_p = _extract_native_col("iface_mean_pae")

    # --- Family 2: Physical Geometry (14 features) ---
    geoms = [_compute_single_draw_geometry(canon_xyz[s], canon_topo) for s in range(S)]
    always_true = np.ones(S, dtype=np.bool_)

    clash = np.asarray([g["clash_lt2_per_atom"] for g in geoms], dtype=np.float64)
    clash_rm, _, _ = _rel_stats_with_mask(clash, always_true)
    clash_flag = np.asarray([g["clash_gt_0005"] for g in geoms], dtype=np.float64)
    clash_exc = np.asarray([g["clash_excess_0005"] for g in geoms], dtype=np.float64)
    clash_rna = np.asarray([g["clash_rna_lt2_per_atom"] for g in geoms], dtype=np.float64)

    o3p_bad = np.asarray([g["o3p_bad_frac"] for g in geoms], dtype=np.float64)
    o3p_p = np.asarray([g["o3p_present"] for g in geoms], dtype=np.bool_)
    o3p_dev = np.asarray([g["o3p_mean_abs_dev"] for g in geoms], dtype=np.float64)
    o3p_rm, _, _ = _rel_stats_with_mask(o3p_bad, o3p_p)

    rg = np.asarray([g["rna_rg"] for g in geoms], dtype=np.float64)
    rg_med = float(np.median(rg))
    rg_signed_dev = (rg - rg_med) / (rg_med + 1e-6)
    rg_abs_dev = np.abs(rg_signed_dev)

    n_rna_tok = int(np.sum(canon_topo.token_is_rna))
    log_n_rna = np.full(S, float(math.log1p(n_rna_tok)), dtype=np.float64)
    is_rnp_mixed = np.full(
        S,
        float(bool(np.any(canon_topo.token_is_rna) and np.any(canon_topo.token_is_prot))),
        dtype=np.float64,
    )

    # --- Family 3: S=10 Candidate-Pool Structural Consensus (12 features) ---
    c1_ok = canon_topo.token_c1p_atom_idx[canon_topo.token_c1p_atom_idx >= 0]
    rna_atom_mask = canon_topo.token_is_rna[canon_topo.atom_to_token]
    rna_atom_idx = np.flatnonzero(rna_atom_mask)
    if len(rna_atom_idx) > 2500:
        step = max(1, len(rna_atom_idx) // 2500)
        rna_atom_sub = rna_atom_idx[::step]
    else:
        rna_atom_sub = rna_atom_idx
    prot_ca_ok = canon_topo.token_ca_atom_idx[canon_topo.token_ca_atom_idx >= 0]

    c1_mat = np.ones((S, S), dtype=np.float64)
    atom_mat = np.ones((S, S), dtype=np.float64)
    rmsd_mat = np.zeros((S, S), dtype=np.float64)
    if_mat = np.zeros((S, S), dtype=np.float64)
    if_pres_mat = np.zeros((S, S), dtype=np.bool_)

    for i in range(S):
        pts_i = canon_xyz[i]
        for j in range(i + 1, S):
            pts_j_base = canon_xyz[j]

            best_perm = copy_atom_perms[0]
            if len(copy_atom_perms) > 1 and len(c1_ok) >= 2:
                best_key: Optional[Tuple[float, float]] = None
                for perm in copy_atom_perms:
                    pts_j_perm = pts_j_base[perm]
                    cand_lddt = _pairwise_point_lddt_symmetric(
                        pts_i[c1_ok], pts_j_perm[c1_ok], cutoff=15.0
                    )
                    cand_rmsd = _kabsch_rmsd(pts_i[c1_ok], pts_j_perm[c1_ok])
                    cand_key = (round(cand_lddt, 12), -round(cand_rmsd, 12))
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_perm = perm

            pts_j = pts_j_base[best_perm]
            if len(c1_ok) >= 2:
                l_ij = _pairwise_point_lddt_symmetric(pts_i[c1_ok], pts_j[c1_ok], cutoff=15.0)
                r_ij = _kabsch_rmsd(pts_i[c1_ok], pts_j[c1_ok])
            else:
                l_ij = 1.0
                r_ij = 0.0
            c1_mat[i, j] = c1_mat[j, i] = l_ij
            rmsd_mat[i, j] = rmsd_mat[j, i] = r_ij

            if len(rna_atom_sub) >= 2:
                a_ij = _pairwise_point_lddt_symmetric(
                    pts_i[rna_atom_sub], pts_j[rna_atom_sub], cutoff=15.0
                )
            else:
                a_ij = l_ij
            atom_mat[i, j] = atom_mat[j, i] = a_ij

            if len(c1_ok) >= 1 and len(prot_ca_ok) >= 1:
                s1 = _interface_lddt_directed(
                    pts_i[c1_ok], pts_i[prot_ca_ok], pts_j[c1_ok], pts_j[prot_ca_ok], cutoff=15.0
                )
                s2 = _interface_lddt_directed(
                    pts_j[c1_ok], pts_j[prot_ca_ok], pts_i[c1_ok], pts_i[prot_ca_ok], cutoff=15.0
                )
                vals_if = [v for v in (s1, s2) if v is not None]
                if vals_if:
                    if_val = float(np.mean(vals_if))
                    if_mat[i, j] = if_mat[j, i] = if_val
                    if_pres_mat[i, j] = if_pres_mat[j, i] = True

    cons_c1_mean = np.zeros(S, dtype=np.float64)
    cons_c1_med = np.zeros(S, dtype=np.float64)
    cons_c1_max = np.zeros(S, dtype=np.float64)
    cons_c1_min = np.zeros(S, dtype=np.float64)
    cons_atom_mean = np.zeros(S, dtype=np.float64)
    cons_atom_med = np.zeros(S, dtype=np.float64)
    cons_if_mean = np.zeros(S, dtype=np.float64)
    cons_if_p = np.zeros(S, dtype=np.bool_)
    cons_rmsd_med = np.zeros(S, dtype=np.float64)

    for i in range(S):
        peers = [j for j in range(S) if j != i]
        vc = np.sort(c1_mat[i, peers])
        cons_c1_mean[i] = float(np.mean(vc))
        cons_c1_med[i] = float(np.median(vc))
        cons_c1_max[i] = float(vc[-1])
        cons_c1_min[i] = float(vc[0])

        va = np.sort(atom_mat[i, peers])
        cons_atom_mean[i] = float(np.mean(va))
        cons_atom_med[i] = float(np.median(va))

        cons_rmsd_med[i] = float(np.median(np.sort(rmsd_mat[i, peers])))

        vif_mask = if_pres_mat[i, peers]
        if np.any(vif_mask):
            cons_if_mean[i] = float(np.mean(np.sort(if_mat[i, peers][vif_mask])))
            cons_if_p[i] = True
        else:
            cons_if_mean[i] = 0.0
            cons_if_p[i] = False

    cons_c1_rm, _, _ = _rel_stats_with_mask(cons_c1_mean, always_true)
    cons_atom_rm, _, _ = _rel_stats_with_mask(cons_atom_mean, always_true)
    cons_rmsd_rm, _, _ = _rel_stats_with_mask(cons_rmsd_med, always_true)

    col_pairs: List[Tuple[np.ndarray, np.ndarray]] = [
        # Native (19)
        (rk, rk_p),
        (rk_rm, rk_p),
        (rk_rmax, rk_p),
        (rk_z, rk_p),
        (ptm, ptm_p),
        (ptm_rm, ptm_p),
        (iptm, iptm_p),
        (iptm_p.astype(np.float64), always_true),
        (iptm_rm, iptm_p),
        (gpde, gpde_p),
        (gpde_rm, gpde_p),
        (plddt, plddt_p),
        (plddt_rm, plddt_p),
        (rna_plddt, rna_plddt_p),
        (rna_plddt_p.astype(np.float64), always_true),
        (mean_pae, mean_pae_p),
        (mean_pae_p.astype(np.float64), always_true),
        (iface_pae, iface_pae_p),
        (iface_pae_p.astype(np.float64), always_true),
        # Geometry (14)
        (clash, always_true),
        (clash_rm, always_true),
        (clash_flag, always_true),
        (clash_exc, always_true),
        (clash_rna, always_true),
        (o3p_bad, o3p_p),
        (o3p_p.astype(np.float64), always_true),
        (o3p_dev, o3p_p),
        (o3p_rm, o3p_p),
        (rg, always_true),
        (rg_abs_dev, always_true),
        (rg_signed_dev, always_true),
        (log_n_rna, always_true),
        (is_rnp_mixed, always_true),
        # Consensus (12)
        (cons_c1_mean, always_true),
        (cons_c1_med, always_true),
        (cons_c1_max, always_true),
        (cons_c1_min, always_true),
        (cons_c1_rm, always_true),
        (cons_atom_mean, always_true),
        (cons_atom_med, always_true),
        (cons_atom_rm, always_true),
        (cons_if_mean, cons_if_p),
        (cons_if_p.astype(np.float64), always_true),
        (cons_rmsd_med, always_true),
        (cons_rmsd_rm, always_true),
    ]

    if len(col_pairs) != len(FEATURE_NAMES_45):
        raise TrackB1IntegrityError(
            f"Internal feature count mismatch: built {len(col_pairs)}, expected {len(FEATURE_NAMES_45)}"
        )

    X_raw = np.column_stack([cp[0] for cp in col_pairs]).astype(np.float64)
    X_present = np.column_stack([cp[1] for cp in col_pairs]).astype(np.bool_)

    if not np.all(np.isfinite(X_raw)):
        raise TrackB1IntegrityError(
            f"Non-finite value produced during feature extraction on `{pool.target_id}`"
        )

    X_clean = np.where(X_present, X_raw, 0.0)
    X_clean = np.where(X_clean == 0.0, 0.0, X_clean).astype(np.float64, copy=True)
    X_imputed_mask = ~X_present

    rk_clean = X_clean[:, 0].copy()
    clash_clean = X_clean[:, 19].copy()
    o3p_bad_clean = X_clean[:, 24].copy()
    o3p_p_clean = o3p_p.copy()

    ft_sha = compute_feature_table_sha256(
        schema_version=SCHEMA_VERSION,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        registry_id=pool.registry_id,
        base_checkpoint_sha256=pool.base_checkpoint_sha256,
        pool_manifest_sha256=pool.pool_manifest_sha256,
        slot_ids=slot_ids,
        coords_sha256=coords_shas,
        feature_names=FEATURE_NAMES_45,
        X=X_clean,
        X_present=X_present,
        X_imputed_mask=X_imputed_mask,
        native_ranking_score=rk_clean,
        clash_lt2_per_atom=clash_clean,
        o3p_present_mask=o3p_p_clean,
        o3p_bad_frac=o3p_bad_clean,
    )

    return TargetFeatureTable(
        schema_version=SCHEMA_VERSION,
        target_id=pool.target_id,
        family_id=pool.family_id,
        partition=pool.partition,
        release_date=pool.release_date,
        registry_id=pool.registry_id,
        base_checkpoint_sha256=pool.base_checkpoint_sha256,
        pool_manifest_sha256=pool.pool_manifest_sha256,
        slot_ids=slot_ids,
        coords_sha256=coords_shas,
        feature_names=FEATURE_NAMES_45,
        X=X_clean,
        X_present=X_present.copy(),
        X_imputed_mask=X_imputed_mask.copy(),
        native_ranking_score=rk_clean,
        clash_lt2_per_atom=clash_clean,
        o3p_present_mask=o3p_p_clean,
        o3p_bad_frac=o3p_bad_clean,
        feature_table_sha256=ft_sha,
    )
