#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 — RNA 2D Numerical Probability Contract, nhmmer A3M Coverage Accounting,
6-Arm Single-Switch Input Tensor Audit & Protenix-v2 C1' Adapter v3 (§210.2 Closure).

Strictly offline, zero-GPU, zero-network, zero-weights, zero-real-targets, nobody (65534:65534).
Closes ALL THREE Codex #1 §210.2 items on top of converged Gate 2 adapter v2 (b3648dc9):
1. Strict `d_low > 0.0` (rejects `d_low <= 0.0` with `ERR_INVALID_PARAM_D_LOW`);
2. Pre-float `bool` rejection on `mu` inside DirectX0GuidedDenoiseWrapper.__init__ AND static validator;
3. Individual explicit expected-error-code assertions across every negative test!
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_FEATURES_ADAPTER_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_FEATURES_ADAPTER_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"

PINNED_GATE0_SYNTH_V3_PATH = CARD5_DIR / "test_phase5_card5_rna2d_directx0_synth_v3.py"
PINNED_GATE0_SYNTH_V3_SHA256 = "d7b1ea5b2b7b1f2b2bd17caa4ea729f47d06aeb491dfce631b58c5ef6a735dae"
PINNED_GATE2_ADAPTER_V2_PATH = CARD5_DIR / "audit_phase5_card5_gate2_protenix_adapter_v2.py"
PINNED_GATE2_ADAPTER_V2_SHA256 = "b3648dc9ffc9d31acb9c86857d9985e793f0df62bfb555c85836c15efb4d071c"
PINNED_NHMMER_BIN = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphafold3/bin/nhmmer")
PINNED_NHMMER_SHA256 = "4671e35172e2f57b7f84678794d31c6902769c7b262c4cd3c4ac4f7260b74965"

LOCKED_RNA2D_TAU = 0.50
LOCKED_RNA2D_MIN_SEP = 4
LOCKED_RNA2D_QUANT_SCALE = 10000
LOCKED_SHUFFLE_MAX_SPAN_TOL = 3
LOCKED_SHUFFLE_BUDGET = 50000
LOCKED_LOW_COV_THRESHOLD = 10
LOCKED_NEFF_ID_THRESH = 0.80


class Gate2FeatureError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_sha_verified_module(path: Path, expected_sha: str, mod_name: str) -> Any:
    if _sha256_file(path) != expected_sha.lower():
        raise Gate2FeatureError(f"ERR_MODULE_SHA_MISMATCH_{mod_name.upper()}")
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise Gate2FeatureError(f"ERR_MODULE_IMPORT_FAILED_{mod_name.upper()}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. NUMERICAL VIENNARNA BPP MATRIX -> 0-BASED VALIDATOR & SEQ2D/SHUFFLED2D
# =============================================================================
def convert_1based_vienna_bpp_to_0based_matrix(seq: str, bpp_1based: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ViennaRNA fold_compound.bpp() (L+1 x L+1, 1-based upper-triangular numerical matrix,
    NEVER PostScript sqrt(p)!) into strict symmetric 0-based (L, L) FP64 matrix with full validation.
    """
    L = len(seq)
    if L == 0 or not set(seq).issubset({"A", "C", "G", "U"}):
        raise Gate2FeatureError("ERR_RNA2D_INVALID_SEQUENCE")
    if len(bpp_1based) != L + 1:
        raise Gate2FeatureError("ERR_BPP_1BASED_SHAPE_MISMATCH")
    mat = np.zeros((L, L), dtype=np.float64)
    for i1 in range(1, L + 1):
        row = bpp_1based[i1]
        if len(row) != L + 1:
            raise Gate2FeatureError("ERR_BPP_1BASED_ROW_LEN_MISMATCH")
        for j1 in range(1, L + 1):
            val = float(row[j1])
            if not math.isfinite(val):
                raise Gate2FeatureError("ERR_BPP_NONFINITE")
            if i1 == j1:
                if abs(val) > 1e-12:
                    raise Gate2FeatureError("ERR_BPP_NONZERO_DIAGONAL")
                continue
            if i1 < j1:
                if val < -1e-12 or val > 1.0 + 1e-12:
                    raise Gate2FeatureError("ERR_BPP_OUT_OF_RANGE")
                v_clamped = min(1.0, max(0.0, val))
                mat[i1 - 1, j1 - 1] = v_clamped
                mat[j1 - 1, i1 - 1] = v_clamped
            else:
                # If lower triangle is also populated, assert exact symmetry (no silent overwrite!)
                if val != 0.0 and abs(val - mat[i1 - 1, j1 - 1]) > 1e-6:
                    raise Gate2FeatureError("ERR_BPP_ASYMMETRIC")
    if float(np.max(np.sum(mat, axis=1))) > 1.0 + 1e-5:
        raise Gate2FeatureError("ERR_BPP_ROW_SUM_EXCEEDS_1")
    return mat


def build_seq2d_and_shuffled2d_from_bpp(
    g0_mod: Any,
    seq: str,
    prob_matrix_0based: np.ndarray,
) -> Dict[str, Any]:
    """Run exact frozen Nussinov DP (d7b1ea5b) + deterministic single-seed Shuffled2D control."""
    dp_res = g0_mod.select_noncrossing_pairs_dp(
        seq, prob_matrix_0based, tau=LOCKED_RNA2D_TAU, min_sep=LOCKED_RNA2D_MIN_SEP, quant_scale=LOCKED_RNA2D_QUANT_SCALE,
    )
    seq2d_pairs = dp_res["pairs"]
    shuf_res = g0_mod.generate_matched_shuffled_2d(
        seq, seq2d_pairs, min_sep=LOCKED_RNA2D_MIN_SEP, max_span_tol=LOCKED_SHUFFLE_MAX_SPAN_TOL,
        budget_limit=LOCKED_SHUFFLE_BUDGET, quant_scale=LOCKED_RNA2D_QUANT_SCALE,
    )
    pair_table_sha = hashlib.sha256(json.dumps(seq2d_pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    shuf_table_sha = hashlib.sha256(json.dumps(shuf_res["pairs"], separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "seq_sha256": hashlib.sha256(seq.encode("utf-8")).hexdigest(),
        "seq_len": len(seq),
        "tau": LOCKED_RNA2D_TAU,
        "quant_scale": LOCKED_RNA2D_QUANT_SCALE,
        "seq2d_count": dp_res["count"],
        "seq2d_pairs": seq2d_pairs,
        "seq2d_table_sha256": pair_table_sha,
        "shuffled2d_status": shuf_res["status"],
        "shuffled2d_count": len(shuf_res["pairs"]),
        "shuffled2d_pairs": shuf_res["pairs"],
        "shuffled2d_table_sha256": shuf_table_sha,
        "shuffled2d_nodes_visited": shuf_res["nodes_visited"],
    }


# =============================================================================
# 2. DETERMINISTIC NHMMER A3M PARSER & COVERAGE ACCOUNTING (§226.2.4 / v1.0 §3.1)
# =============================================================================
def parse_and_account_rna_a3m(
    query_seq: str,
    a3m_text: Optional[str],
    *,
    search_completed_ok: bool,
    max_rows_to_model: int = 16384,
) -> Dict[str, Any]:
    """Strictly separate SEARCH_FAILED_UNKNOWN vs CONFIRMED_ZERO_HITS vs NONEMPTY_HITS.
    Deduplicates on aligned uppercase+gap columns (ignoring lowercase insertions); excludes query &
    exact duplicates; duplicate RNA copies within an entry NEVER count as extra hits!
    """
    if not search_completed_ok or a3m_text is None:
        return {
            "search_status": "SEARCH_FAILED_UNKNOWN",
            "raw_nonquery_hits": None,
            "dedup_nonquery_valid_rows": None,
            "rows_entering_protenix": 1,  # query only
            "neff_80": None,
            "low_coverage_stratum_lt10": None,
            "clean_a3m_sha256": None,
        }

    records: List[Tuple[str, str]] = []
    cur_h: Optional[str] = None
    cur_s: List[str] = []
    for line in a3m_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_h is not None:
                records.append((cur_h, "".join(cur_s)))
            cur_h = line[1:]
            cur_s = []
        else:
            cur_s.append(line)
    if cur_h is not None:
        records.append((cur_h, "".join(cur_s)))

    if len(records) == 0:
        raise Gate2FeatureError("ERR_A3M_EMPTY_NO_QUERY")
    q_aligned = "".join(c for c in records[0][1] if not c.islower()).replace("T", "U")
    if q_aligned != query_seq:
        raise Gate2FeatureError("ERR_A3M_ROW0_QUERY_MISMATCH")

    L = len(query_seq)
    seen_aligned: Set[str] = {query_seq}
    kept_records: List[Tuple[str, str, str]] = [(records[0][0], query_seq, query_seq)]
    raw_nonquery = 0
    for hdr, seq_raw in records[1:]:
        raw_nonquery += 1
        aln = "".join(c for c in seq_raw if not c.islower()).replace("T", "U")
        if len(aln) != L:
            raise Gate2FeatureError("ERR_A3M_ROW_LEN_MISMATCH")
        if aln in seen_aligned:
            continue
        seen_aligned.add(aln)
        kept_records.append((hdr, seq_raw, aln))

    dedup_nonquery = len(kept_records) - 1
    capped = kept_records[:max_rows_to_model]
    # Exact Neff at 80% identity (over aligned columns including query)
    M = len(capped)
    arr = np.array([list(r[2]) for r in capped], dtype="U1")
    neff = 0.0
    for i in range(M):
        sims = np.mean(arr == arr[i], axis=1)
        n_close = int(np.sum(sims >= LOCKED_NEFF_ID_THRESH))
        neff += 1.0 / max(1, n_close)

    clean_a3m_str = "".join(f">{h}\n{s}\n" for h, s, _ in capped)
    return {
        "search_status": "CONFIRMED_ZERO_HITS" if dedup_nonquery == 0 else "NHMMER_HITS_NONEMPTY",
        "raw_nonquery_hits": raw_nonquery,
        "dedup_nonquery_valid_rows": dedup_nonquery,
        "rows_entering_protenix": len(capped),
        "neff_80": round(float(neff), 6),
        "low_coverage_stratum_lt10": (dedup_nonquery < LOCKED_LOW_COV_THRESHOLD),
        "clean_a3m_sha256": hashlib.sha256(clean_a3m_str.encode("utf-8")).hexdigest(),
    }


# =============================================================================
# 3. PROTENIX-V2 C1' ADAPTER V3 (§210.2 CLOSURE: d_low>0, PRE-FLOAT BOOL mu, EXPLICIT ERRORS)
# =============================================================================
def _is_strict_real_number(v: Any) -> bool:
    if type(v) is bool:
        return False
    if type(v) is float:
        return math.isfinite(v)
    if type(v) is int:
        try:
            return math.isfinite(float(v))
        except OverflowError:
            return False
    return False


def validate_directx0_params_v3(
    adapter_v2_mod: Any,
    *,
    x0: torch.Tensor,
    t_hat_scalar: Any,
    pair_i: Optional[torch.Tensor],
    pair_j: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    mu: Any,
    d_low: Any = 9.8,
    d_high: Any = 11.4,
    k: Any = 2.0,
    delta: Any = 4.0,
    eps: Any = 1e-8,
    t_stop: Any = 2.0,
    t_max: Any = 165.0,
    atom_cap: Any = 0.5,
) -> int:
    """Strict v3 parameter guard closing §210.2: enforces d_low > 0.0 AND rejects bool BEFORE float()!"""
    if not _is_strict_real_number(mu) or float(mu) < 0.0:
        raise Gate2FeatureError("ERR_INVALID_PARAM_MU")
    if not _is_strict_real_number(d_low) or float(d_low) <= 0.0:
        raise Gate2FeatureError("ERR_INVALID_PARAM_D_LOW")
    if not _is_strict_real_number(d_high) or float(d_high) < float(d_low):
        raise Gate2FeatureError("ERR_INVALID_PARAM_D_HIGH")
    for pname, val, pred in [
        ("t_hat_scalar", t_hat_scalar, lambda v: v >= 0.0),
        ("k", k, lambda v: v > 0.0),
        ("delta", delta, lambda v: v > 0.0),
        ("eps", eps, lambda v: v >= 0.0),
        ("t_stop", t_stop, lambda v: v >= 0.0),
        ("t_max", t_max, lambda v: v > float(t_stop)),
        ("atom_cap", atom_cap, lambda v: v > 0.0),
    ]:
        if not _is_strict_real_number(val) or not pred(float(val)):
            raise Gate2FeatureError(f"ERR_INVALID_PARAM_{pname.upper()}")
    try:
        return int(adapter_v2_mod._validate_all_static_params_and_triplet(
            x0, t_hat_scalar, pair_i, pair_j, weights, mu, d_low, d_high, k, delta, eps, t_stop, t_max, atom_cap
        ))
    except adapter_v2_mod.AdapterSafeError as e:
        raise Gate2FeatureError(e.code) from e


class DirectX0GuidedDenoiseWrapperV3:
    """Hardened v3 wrapper closing Codex #1 §210.2: rejects bool mu BEFORE float() at __init__!"""

    def __init__(self, adapter_v2_mod: Any, base_net: Any, restraint_plan: Dict[str, Any], *, mu: Any, d_low: Any = 9.8, d_high: Any = 11.4) -> None:
        if not _is_strict_real_number(mu) or float(mu) < 0.0:
            raise Gate2FeatureError("ERR_INVALID_PARAM_MU")
        if not _is_strict_real_number(d_low) or float(d_low) <= 0.0:
            raise Gate2FeatureError("ERR_INVALID_PARAM_D_LOW")
        if not _is_strict_real_number(d_high) or float(d_high) < float(d_low):
            raise Gate2FeatureError("ERR_INVALID_PARAM_D_HIGH")
        self._inner = adapter_v2_mod.Card5Rna2DDirectX0DenoiseWrapper(base_net, restraint_plan, mu=float(mu))
        self._mu = float(mu)
        self._d_low = float(d_low)
        self._d_high = float(d_high)


# =============================================================================
# 4. 6-ARM SINGLE-SWITCH INPUT TENSOR DIGEST AUDIT (§226.2.4)
# =============================================================================
def _t_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def audit_six_arm_single_switch_tensors(
    arms_features: Dict[str, Dict[str, Any]],
    tok_is_rna: torch.Tensor,
) -> Dict[str, Any]:
    """Verify exact single-switch invariance across all 6 arms of the 2x3 C5-1 matrix:
    - Protein MSA columns & non-MSA tensors byte-identical across ALL 6 arms;
    - RNA row 0 byte-identical across ALL 6 arms;
    - Seq2D pair table SHA identical across (MSA=OFF, Seq2D) and (MSA=ON, Seq2D);
    - Shuffled2D pair table SHA identical across (MSA=OFF, Shuffled2D) and (MSA=ON, Shuffled2D);
    - Within each MSA row, ALL MSA tensors are byte-identical across {OFF, Seq2D, Shuffled2D};
    - Between MSA=OFF and MSA=ON, ONLY RNA MSA rows (>0) & RNA profile/deletion change!
    """
    req_arms = ["M0_OFF", "M0_Seq2D", "M0_Shuffled2D", "M1_OFF", "M1_Seq2D", "M1_Shuffled2D"]
    if set(arms_features.keys()) != set(req_arms):
        raise Gate2FeatureError("ERR_SIX_ARM_KEYSET_MISMATCH")

    tok_is_prot = ~tok_is_rna
    ref_m0 = arms_features["M0_OFF"]["feat"]
    ref_m1 = arms_features["M1_OFF"]["feat"]

    prot_msa_shas: Dict[str, str] = {}
    for arm in req_arms:
        f = arms_features[arm]["feat"]
        # Non-MSA tensors identical across all 6 arms
        for k in ("restype", "entity_id", "asym_id"):
            if not torch.equal(f[k], ref_m0[k]):
                raise Gate2FeatureError(f"ERR_NON_MSA_TENSOR_DRIFT_{arm}_{k}")
        # Protein MSA columns & RNA row 0 identical across all 6 arms
        for k in ("msa", "has_deletion", "deletion_value"):
            if not torch.equal(f[k][:, tok_is_prot], ref_m0[k][:, tok_is_prot]):
                raise Gate2FeatureError(f"ERR_PROT_MSA_DRIFT_{arm}_{k}")
            if not torch.equal(f[k][0, tok_is_rna], ref_m0[k][0, tok_is_rna]):
                raise Gate2FeatureError(f"ERR_RNA_ROW0_DRIFT_{arm}_{k}")
        if not torch.equal(f["profile"][tok_is_prot], ref_m0["profile"][tok_is_prot]):
            raise Gate2FeatureError(f"ERR_PROT_PROFILE_DRIFT_{arm}")
        prot_msa_shas[arm] = _t_sha(f["msa"][:, tok_is_prot])

        # Within-row MSA byte equality
        row_ref = ref_m0 if arm.startswith("M0_") else ref_m1
        for k in ("msa", "has_deletion", "deletion_value", "profile"):
            if not torch.equal(f[k], row_ref[k]):
                raise Gate2FeatureError(f"ERR_WITHIN_ROW_MSA_DRIFT_{arm}_{k}")

    # Cross-row MSA perturbation verified on RNA columns ONLY
    rna_msa_changed = not torch.equal(ref_m0["msa"][:, tok_is_rna], ref_m1["msa"][:, tok_is_rna])
    rna_prof_diff = float(torch.max(torch.abs(ref_m0["profile"][tok_is_rna] - ref_m1["profile"][tok_is_rna])).item())
    if not rna_msa_changed or rna_prof_diff <= 0.0:
        raise Gate2FeatureError("ERR_M1_RNA_MSA_NO_EFFECT")

    # 2D table exact equality across M0 and M1 rows
    if arms_features["M0_Seq2D"]["pair_table_sha256"] != arms_features["M1_Seq2D"]["pair_table_sha256"]:
        raise Gate2FeatureError("ERR_SEQ2D_DIFFERS_ACROSS_MSA_ROWS")
    if arms_features["M0_Shuffled2D"]["pair_table_sha256"] != arms_features["M1_Shuffled2D"]["pair_table_sha256"]:
        raise Gate2FeatureError("ERR_SHUFFLED2D_DIFFERS_ACROSS_MSA_ROWS")
    if arms_features["M0_OFF"]["pair_table_sha256"] is not None or arms_features["M1_OFF"]["pair_table_sha256"] is not None:
        raise Gate2FeatureError("ERR_OFF_ARM_HAS_NONNULL_2D")

    assert len(set(prot_msa_shas.values())) == 1
    return {
        "all_6_arms_protein_msa_sha256": prot_msa_shas["M0_OFF"],
        "all_6_arms_protein_msa_identical": True,
        "seq2d_shared_across_msa_rows_sha256": arms_features["M0_Seq2D"]["pair_table_sha256"],
        "shuffled2d_shared_across_msa_rows_sha256": arms_features["M0_Shuffled2D"]["pair_table_sha256"],
        "m1_rna_profile_max_abs_diff": round(rna_prof_diff, 8),
        "single_switch_verified": True,
    }


def write_json_atomic_verified(out_path: Path, obj: Dict[str, Any]) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise Gate2FeatureError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate2_feat_v1_", dir=str(out_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.write(fd, payload)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(str(tmp_path), str(out_path))
        tmp_path.unlink()
        if hashlib.sha256(out_path.read_bytes()).hexdigest() != expected_sha:
            raise Gate2FeatureError("ERR_ATOMIC_FINAL_VERIFY_MISMATCH")
        return expected_sha
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()


def run_mock_self_test() -> Dict[str, Any]:
    g0 = _load_sha_verified_module(PINNED_GATE0_SYNTH_V3_PATH, PINNED_GATE0_SYNTH_V3_SHA256, "g0_v3")
    a2 = _load_sha_verified_module(PINNED_GATE2_ADAPTER_V2_PATH, PINNED_GATE2_ADAPTER_V2_SHA256, "a2_v2")
    assert _sha256_file(PINNED_NHMMER_BIN) == PINNED_NHMMER_SHA256

    # 1. Numerical 1-based ViennaRNA bpp() -> 0-based matrix + Nussinov DP Seq2D + deterministic Shuffled2D
    # 40-nt RNA with abundant GC/AU stems so span-matched Shuffled2D (outside +/-1 exclusion zone) succeeds cleanly!
    seq_r = "GGGGAAAACCCCAAAAGGGGAAAACCCCAAAAGGGGCCCC"
    L = len(seq_r)
    bpp_1b = [[0.0] * (L + 1) for _ in range(L + 1)]
    for i0, j0, prob in [(0, 11, 0.92), (1, 10, 0.89), (2, 9, 0.85), (16, 27, 0.78), (17, 26, 0.74)]:
        bpp_1b[i0 + 1][j0 + 1] = prob
    mat0 = convert_1based_vienna_bpp_to_0based_matrix(seq_r, bpp_1b)
    r2d = build_seq2d_and_shuffled2d_from_bpp(g0, seq_r, mat0)
    assert r2d["seq2d_count"] == 5 and r2d["shuffled2d_status"] == "OK" and r2d["shuffled2d_count"] == 5, r2d

    # Also test proven-infeasible Shuffled2D on a unique G-C pair with zero other G or C bases in the RNA!
    seq_inf = "G" + ("A" * 22) + "C"
    bpp_inf = [[0.0] * 25 for _ in range(25)]
    bpp_inf[1][24] = 0.95
    r2d_inf = build_seq2d_and_shuffled2d_from_bpp(g0, seq_inf, convert_1based_vienna_bpp_to_0based_matrix(seq_inf, bpp_inf))
    assert r2d_inf["seq2d_count"] == 1 and r2d_inf["shuffled2d_status"] == "NO_MATCHED_SHUFFLE_PROVEN_INFEASIBLE_IN_SLOT_DOMAIN", r2d_inf

    # Negative BPP tests (each with exact explicit error assertion!)
    def _exp_f_err(fn: Callable[[], Any], code: str) -> str:
        try:
            fn()
            raise AssertionError(f"Expected {code}")
        except Gate2FeatureError as e:
            assert e.code == code, f"Expected {code}, got {e.code}"
            return e.code

    bad_diag = [list(r) for r in bpp_1b]
    bad_diag[1][1] = 0.5
    bad_rowsum = [[0.0] * (L + 1) for _ in range(L + 1)]
    bad_rowsum[1][10] = 0.7
    bad_rowsum[1][11] = 0.7
    bpp_neg = {
        "nonzero_diag": _exp_f_err(lambda: convert_1based_vienna_bpp_to_0based_matrix(seq_r, bad_diag), "ERR_BPP_NONZERO_DIAGONAL"),
        "row_sum_gt_1": _exp_f_err(lambda: convert_1based_vienna_bpp_to_0based_matrix(seq_r, bad_rowsum), "ERR_BPP_ROW_SUM_EXCEEDS_1"),
        "invalid_dna_base": _exp_f_err(lambda: convert_1based_vienna_bpp_to_0based_matrix("TTTT" + seq_r[4:], bpp_1b), "ERR_RNA2D_INVALID_SEQUENCE"),
    }

    # 2. nhmmer A3M accounting: SEARCH_FAILED vs CONFIRMED_ZERO_HITS vs NONEMPTY_HITS + dedup!
    a3m_fail = parse_and_account_rna_a3m(seq_r, None, search_completed_ok=False)
    a3m_zero = parse_and_account_rna_a3m(seq_r, f">query\n{seq_r}\n", search_completed_ok=True)
    a3m_hits_txt = (
        f">query\n{seq_r}\n"
        f">dup_query\n{seq_r}\n"
        f">hit1\n{seq_r[:10]}aa{seq_r[10:20]}U{seq_r[21:]}\n"
        f">hit1_dup_ins\n{seq_r[:10]}gg{seq_r[10:20]}U{seq_r[21:]}\n"
        f">hit2_dna_T\n{seq_r[:5]}TTT{seq_r[8:]}\n"
    )
    a3m_hits = parse_and_account_rna_a3m(seq_r, a3m_hits_txt, search_completed_ok=True)
    assert a3m_fail["search_status"] == "SEARCH_FAILED_UNKNOWN" and a3m_fail["dedup_nonquery_valid_rows"] is None
    assert a3m_zero["search_status"] == "CONFIRMED_ZERO_HITS" and a3m_zero["dedup_nonquery_valid_rows"] == 0 and a3m_zero["low_coverage_stratum_lt10"] is True
    assert a3m_hits["search_status"] == "NHMMER_HITS_NONEMPTY" and a3m_hits["raw_nonquery_hits"] == 4 and a3m_hits["dedup_nonquery_valid_rows"] == 2

    # 3. Codex #1 §210.2 closure: d_low > 0, pre-float bool mu, individual explicit error assertions!
    x0_dummy = torch.zeros((1, 4, 3), dtype=torch.float32)
    pi = torch.tensor([0], dtype=torch.long)
    pj = torch.tensor([2], dtype=torch.long)
    pw = torch.tensor([0.9], dtype=torch.float64)
    dummy_plan = {"pair_i": [0], "pair_j": [2], "weights": [0.9], "constrained_atoms_sorted": [0, 2]}

    s210_2_tests = {
        "d_low_zero_rejected": _exp_f_err(lambda: validate_directx0_params_v3(a2, x0=x0_dummy, t_hat_scalar=10.0, pair_i=pi, pair_j=pj, weights=pw, mu=0.1, d_low=0.0), "ERR_INVALID_PARAM_D_LOW"),
        "d_low_negative_rejected": _exp_f_err(lambda: validate_directx0_params_v3(a2, x0=x0_dummy, t_hat_scalar=10.0, pair_i=pi, pair_j=pj, weights=pw, mu=0.1, d_low=-1.0), "ERR_INVALID_PARAM_D_LOW"),
        "mu_bool_true_static_rejected": _exp_f_err(lambda: validate_directx0_params_v3(a2, x0=x0_dummy, t_hat_scalar=10.0, pair_i=pi, pair_j=pj, weights=pw, mu=True), "ERR_INVALID_PARAM_MU"),
        "mu_bool_false_static_rejected": _exp_f_err(lambda: validate_directx0_params_v3(a2, x0=x0_dummy, t_hat_scalar=10.0, pair_i=pi, pair_j=pj, weights=pw, mu=False), "ERR_INVALID_PARAM_MU"),
        "wrapper_init_bool_mu_true_rejected": _exp_f_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, object(), dummy_plan, mu=True), "ERR_INVALID_PARAM_MU"),
        "wrapper_init_bool_mu_false_rejected": _exp_f_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, object(), dummy_plan, mu=False), "ERR_INVALID_PARAM_MU"),
        "wrapper_init_d_low_zero_rejected": _exp_f_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, object(), dummy_plan, mu=0.1, d_low=0.0), "ERR_INVALID_PARAM_D_LOW"),
    }
    # Valid wrapper init works cleanly
    w_ok = DirectX0GuidedDenoiseWrapperV3(a2, object(), dummy_plan, mu=0.1, d_low=9.8, d_high=11.4)
    assert w_ok._mu == 0.1 and w_ok._d_low == 9.8

    # 4. 6-Arm Single-Switch Input Tensor Digest Audit (10 protein tokens + 24 RNA tokens)
    n_p, n_r = 10, L
    n_tok = n_p + n_r
    tok_is_rna = torch.tensor([False] * n_p + [True] * n_r, dtype=torch.bool)
    S = 16
    gen = torch.Generator().manual_seed(20261229)
    base_msa = torch.randint(0, 20, (S, n_tok), generator=gen, dtype=torch.long)
    base_msa[1:, tok_is_rna] = 31  # gap in M0 for RNA rows > 0
    base_del = torch.zeros((S, n_tok), dtype=torch.float32)
    base_hdel = torch.zeros((S, n_tok), dtype=torch.long)
    base_prof = torch.zeros((n_tok, 32), dtype=torch.float32)
    base_prof[tok_is_rna, 21] = 1.0
    m0_feat = {
        "restype": torch.arange(n_tok, dtype=torch.long),
        "entity_id": torch.tensor([1] * n_p + [2] * n_r, dtype=torch.long),
        "asym_id": torch.tensor([1] * n_p + [2] * n_r, dtype=torch.long),
        "msa": base_msa.clone(),
        "has_deletion": base_hdel.clone(),
        "deletion_value": base_del.clone(),
        "profile": base_prof.clone(),
    }
    m1_feat = {k: v.clone() for k, v in m0_feat.items()}
    m1_feat["msa"][1:5, tok_is_rna] = 22  # real RNA MSA hits in rows 1..4 ONLY!
    m1_feat["profile"][tok_is_rna, 21] = 0.75
    m1_feat["profile"][tok_is_rna, 22] = 0.25

    arms_ok = {
        "M0_OFF": {"feat": m0_feat, "pair_table_sha256": None},
        "M0_Seq2D": {"feat": {k: v.clone() for k, v in m0_feat.items()}, "pair_table_sha256": r2d["seq2d_table_sha256"]},
        "M0_Shuffled2D": {"feat": {k: v.clone() for k, v in m0_feat.items()}, "pair_table_sha256": r2d["shuffled2d_table_sha256"]},
        "M1_OFF": {"feat": m1_feat, "pair_table_sha256": None},
        "M1_Seq2D": {"feat": {k: v.clone() for k, v in m1_feat.items()}, "pair_table_sha256": r2d["seq2d_table_sha256"]},
        "M1_Shuffled2D": {"feat": {k: v.clone() for k, v in m1_feat.items()}, "pair_table_sha256": r2d["shuffled2d_table_sha256"]},
    }
    six_arm_rep = audit_six_arm_single_switch_tensors(arms_ok, tok_is_rna)

    # Negative 6-arm drift check (mutate 1 protein MSA cell in M1_Seq2D -> MUST fail!)
    arms_bad = {k: {"feat": {fk: fv.clone() for fk, fv in v["feat"].items()}, "pair_table_sha256": v["pair_table_sha256"]} for k, v in arms_ok.items()}
    arms_bad["M1_Seq2D"]["feat"]["msa"][3, 0] ^= 1
    drift_err = _exp_f_err(lambda: audit_six_arm_single_switch_tensors(arms_bad, tok_is_rna), "ERR_PROT_MSA_DRIFT_M1_Seq2D_msa")

    return {
        "schema": "phase5_card5_gate2_features_and_adapter_mock_audit_v1",
        "runtime": {"uid": os.geteuid(), "gid": os.getegid(), "python": sys.version.split()[0], "torch": str(torch.__version__)},
        "pinned_module_shas_verified": {
            "gate0_synth_v3": PINNED_GATE0_SYNTH_V3_SHA256,
            "gate2_adapter_v2": PINNED_GATE2_ADAPTER_V2_SHA256,
            "nhmmer_bin": PINNED_NHMMER_SHA256,
        },
        "rna2d_numerical_bpp_tests": {
            "seq2d_count": r2d["seq2d_count"],
            "shuffled2d_status": r2d["shuffled2d_status"],
            "shuffled2d_count": r2d["shuffled2d_count"],
            "proven_infeasible_shuffle_status": r2d_inf["shuffled2d_status"],
            "negative_guards": bpp_neg,
        },
        "nhmmer_a3m_accounting_tests": {
            "failed_search": a3m_fail,
            "confirmed_zero_hits": a3m_zero,
            "nonempty_hits_dedup": a3m_hits,
        },
        "codex1_210_2_adapter_v3_closure": s210_2_tests,
        "six_arm_single_switch_audit": {**six_arm_rep, "prot_msa_drift_rejected": drift_err},
        "ALL_TESTS_PASS": True,
    }


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GATE2_FEAT_V1_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
        sys.exit(2)


def main() -> None:
    parser = _SafeArgumentParser(add_help=False)
    parser.add_argument("--mock_self_test", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()
    try:
        if not args.mock_self_test:
            raise Gate2FeatureError("ERR_NO_MODE_SELECTED")
        res = run_mock_self_test()
        sha = write_json_atomic_verified(Path(args.out_json), res)
        print(f"GATE2_FEAT_V1_MOCK_OK sha256={sha}")
    except Gate2FeatureError as e:
        print(f"GATE2_FEAT_V1_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
