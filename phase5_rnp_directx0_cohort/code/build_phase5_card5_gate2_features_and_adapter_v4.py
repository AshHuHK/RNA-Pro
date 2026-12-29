#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 v4 — Complete Closure of §232.3 (Per-Arm Strict Pair-Table Type/Byte/SHA
Integrity, `seq_len` Endpoint & Count Bounds, Full 6-Key MSA Audit & Locked Adapter v3).

Supersedes v3 (1530b863, retained untouched) by closing ALL Codex #1 §232.3 findings:
1. Per-arm strict `_validate_pair_table_integrity(..., seq_len=seq_len)` applied to `expected_2d_bundle`
   AND to EVERY active `Seq2D` and `Shuffled2D` arm (`M0_Seq2D`, `M1_Seq2D`, `M0_Shuffled2D`, `M1_Shuffled2D`):
   enforces strict Python `int` indices (rejects float `0.0`!), `0 <= i < j < seq_len`, `j - i >= 4`,
   raw compact JSON SHA-256 recomputation, and exact canonical JSON byte equality!
2. Enforces `seq_len` positive integer divisibility with `tok_is_rna`, exact `seq2d_count`/`shuffled2d_count`,
   and optional explicit `expected_rna_seq` SHA/length binding.
3. Explicitly asserts `len(eb_l) == 2 and len(ea_l) == 2 and len(sd_l) == 2` in the 200-step verification.

Strictly offline, zero-GPU, zero-network, zero-weights, zero-real-targets, nobody (65534:65534).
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
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_FEATURES_ADAPTER_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_FEATURES_ADAPTER_V3")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from protenix.model import generator as ptx_gen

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

LOCKED_D_LOW_A = 9.8
LOCKED_D_HIGH_A = 11.4
LOCKED_CAUCHY_K = 2.0
LOCKED_CAUCHY_DELTA_A = 4.0
LOCKED_DIST_EPS_A = 1e-8
LOCKED_T_STOP_A = 2.0
LOCKED_T_MAX_A = 165.0
LOCKED_ATOM_CAP_A = 0.5

ALLOWED_A3M_MATCH_CHARS: Set[str] = set("ACGUT-")
ALLOWED_A3M_INS_CHARS: Set[str] = set("acgut")

FROZEN_NON_MSA_TENSOR_KEYS: Tuple[str, ...] = ("restype", "entity_id", "asym_id", "sym_id", "token_index")
FROZEN_MSA_ROW_COL_KEYS: Tuple[str, ...] = ("msa", "deletion_matrix", "has_deletion", "deletion_value")
FROZEN_MSA_TOK_KEYS: Tuple[str, ...] = ("profile", "deletion_mean")
FROZEN_ALL_MSA_KEYS: Tuple[str, ...] = FROZEN_MSA_ROW_COL_KEYS + FROZEN_MSA_TOK_KEYS
FROZEN_ALL_TENSOR_KEYS: Set[str] = set(FROZEN_NON_MSA_TENSOR_KEYS) | set(FROZEN_ALL_MSA_KEYS)

VALID_M1_SEARCH_STATUSES: Set[str] = {
    "NHMMER_HITS_NONEMPTY", "RAW_ZERO_HITS", "DEDUP_ZERO_HITS_NONEMPTY_RAW", "SEARCH_FAILED_UNKNOWN",
}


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


def _raw_tensor_bytes(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().numpy().tobytes()


def _t_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(_raw_tensor_bytes(t)).hexdigest()


# =============================================================================
# 1. STRICT NUMERICAL BPP VALIDATOR & FROZEN 2D BUNDLE BUILDER
# =============================================================================
def convert_1based_vienna_bpp_to_0based_matrix(seq: str, bpp_1based: Sequence[Sequence[float]]) -> np.ndarray:
    L = len(seq)
    if L == 0 or not set(seq).issubset({"A", "C", "G", "U"}):
        raise Gate2FeatureError("ERR_RNA2D_INVALID_SEQUENCE")
    if len(bpp_1based) != L + 1:
        raise Gate2FeatureError("ERR_BPP_1BASED_SHAPE_MISMATCH")
    for i1 in range(1, L + 1):
        row = bpp_1based[i1]
        if len(row) != L + 1:
            raise Gate2FeatureError("ERR_BPP_1BASED_ROW_LEN_MISMATCH")
        for j1 in range(1, L + 1):
            raw_v = row[j1]
            if not _is_strict_real_number(raw_v):
                raise Gate2FeatureError("ERR_BPP_NONFINITE")
            val = float(raw_v)
            if val < 0.0 or val > 1.0:
                raise Gate2FeatureError("ERR_BPP_OUT_OF_RANGE")
            if i1 == j1 and val != 0.0:
                raise Gate2FeatureError("ERR_BPP_NONZERO_DIAGONAL")

    mat = np.zeros((L, L), dtype=np.float64)
    for i1 in range(1, L + 1):
        for j1 in range(i1 + 1, L + 1):
            u_val, l_val = float(bpp_1based[i1][j1]), float(bpp_1based[j1][i1])
            if l_val != 0.0 and abs(l_val - u_val) > 1e-6:
                raise Gate2FeatureError("ERR_BPP_ASYMMETRIC")
            mat[i1 - 1, j1 - 1] = u_val
            mat[j1 - 1, i1 - 1] = u_val
    if float(np.max(np.sum(mat, axis=1))) > 1.0 + 1e-5:
        raise Gate2FeatureError("ERR_BPP_ROW_SUM_EXCEEDS_1")
    return mat


def build_seq2d_and_shuffled2d_from_bpp(g0_mod: Any, seq: str, prob_matrix_0based: np.ndarray) -> Dict[str, Any]:
    dp_res = g0_mod.select_noncrossing_pairs_dp(
        seq, prob_matrix_0based, tau=LOCKED_RNA2D_TAU, min_sep=LOCKED_RNA2D_MIN_SEP, quant_scale=LOCKED_RNA2D_QUANT_SCALE,
    )
    seq2d_pairs = dp_res["pairs"]
    shuf_res = g0_mod.generate_matched_shuffled_2d(
        seq, seq2d_pairs, min_sep=LOCKED_RNA2D_MIN_SEP, max_span_tol=LOCKED_SHUFFLE_MAX_SPAN_TOL,
        budget_limit=LOCKED_SHUFFLE_BUDGET, quant_scale=LOCKED_RNA2D_QUANT_SCALE,
    )
    seq2d_status = "2D_ACTIVE_NONEMPTY" if seq2d_pairs else "2D_UNAVAILABLE_NO_VALID_2D"
    if not seq2d_pairs:
        shuf_arm_status = "2D_UNAVAILABLE_NO_VALID_2D"
    elif shuf_res["status"] == "OK":
        shuf_arm_status = "2D_ACTIVE_NONEMPTY"
    elif shuf_res["status"] == "NO_MATCHED_SHUFFLE_BUDGET_EXHAUSTED":
        shuf_arm_status = "2D_UNAVAILABLE_SHUFFLE_BUDGET"
    else:
        shuf_arm_status = "2D_UNAVAILABLE_SHUFFLE_INFEASIBLE"

    seq2d_sha = hashlib.sha256(json.dumps(seq2d_pairs, separators=(",", ":")).encode("utf-8")).hexdigest() if seq2d_pairs else None
    shuf_sha = hashlib.sha256(json.dumps(shuf_res["pairs"], separators=(",", ":")).encode("utf-8")).hexdigest() if shuf_res["pairs"] else None
    return {
        "seq_sha256": hashlib.sha256(seq.encode("utf-8")).hexdigest(),
        "seq_len": len(seq),
        "seq2d_arm_status": seq2d_status,
        "seq2d_count": dp_res["count"],
        "seq2d_pairs": seq2d_pairs,
        "seq2d_table_sha256": seq2d_sha,
        "shuffled2d_raw_status": shuf_res["status"],
        "shuffled2d_arm_status": shuf_arm_status,
        "shuffled2d_count": len(shuf_res["pairs"]),
        "shuffled2d_pairs": shuf_res["pairs"],
        "shuffled2d_table_sha256": shuf_sha,
        "shuffled2d_nodes_visited": shuf_res["nodes_visited"],
    }


# =============================================================================
# 2. STRICT NHMMER A3M PARSER & 4-STATE COVERAGE ACCOUNTING
# =============================================================================
def parse_and_account_rna_a3m(
    query_seq: str, a3m_text: Optional[str], *, search_completed_ok: bool, max_rows_to_model: int = 16384,
) -> Dict[str, Any]:
    if not query_seq or not set(query_seq).issubset({"A", "C", "G", "U"}):
        raise Gate2FeatureError("ERR_A3M_INVALID_QUERY_SEQ")
    if not search_completed_ok or a3m_text is None:
        qt = f">query\n{query_seq}\n"
        return {
            "search_status": "SEARCH_FAILED_UNKNOWN", "raw_nonquery_hits": None, "all_gap_rows_dropped": None,
            "dedup_nonquery_valid_rows": None, "rows_entering_protenix": 1, "neff_80": None,
            "low_coverage_stratum_lt10": None, "clean_a3m_text": qt,
            "clean_a3m_sha256": hashlib.sha256(qt.encode("utf-8")).hexdigest(),
        }

    records: List[Tuple[str, str]] = []
    cur_h: Optional[str] = None
    cur_s: List[str] = []
    for raw_line in a3m_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_h is not None:
                records.append((cur_h, "".join(cur_s)))
            cur_h = line[1:].strip()
            if not cur_h:
                raise Gate2FeatureError("ERR_A3M_EMPTY_HEADER")
            cur_s = []
        else:
            if cur_h is None:
                raise Gate2FeatureError("ERR_A3M_SEQ_BEFORE_HEADER")
            cur_s.append(line)
    if cur_h is not None:
        records.append((cur_h, "".join(cur_s)))
    if len(records) == 0:
        raise Gate2FeatureError("ERR_A3M_EMPTY_NO_QUERY")

    def _norm(raw_s: str, is_q: bool) -> Tuple[str, str]:
        nf, mc = [], []
        for ch in raw_s:
            if ch in ALLOWED_A3M_MATCH_CHARS:
                cu = "U" if ch == "T" else ch
                nf.append(cu)
                mc.append(cu)
            elif ch in ALLOWED_A3M_INS_CHARS:
                if is_q:
                    raise Gate2FeatureError("ERR_A3M_QUERY_HAS_INSERTION")
                nf.append("u" if ch == "t" else ch)
            else:
                raise Gate2FeatureError("ERR_A3M_INVALID_CHAR")
        return "".join(nf), "".join(mc)

    qn, qm = _norm(records[0][1], True)
    if qm != query_seq or "-" in qm:
        raise Gate2FeatureError("ERR_A3M_ROW0_QUERY_MISMATCH")

    L = len(query_seq)
    seen: Set[str] = {query_seq}
    kept: List[Tuple[str, str, str]] = [(records[0][0], qn, query_seq)]
    raw_nq = all_gap = 0
    for hdr, sr in records[1:]:
        raw_nq += 1
        nf, aln = _norm(sr, False)
        if len(aln) != L:
            raise Gate2FeatureError("ERR_A3M_ROW_LEN_MISMATCH")
        if all(c == "-" for c in aln):
            all_gap += 1
            continue
        if aln in seen:
            continue
        seen.add(aln)
        kept.append((hdr, nf, aln))

    dedup_nq = len(kept) - 1
    capped = kept[:max_rows_to_model]
    arr = np.array([list(r[2]) for r in capped], dtype="U1")
    neff = sum(1.0 / max(1, int(np.sum(np.mean(arr == arr[i], axis=1) >= LOCKED_NEFF_ID_THRESH))) for i in range(len(capped)))
    status = "RAW_ZERO_HITS" if raw_nq == 0 else ("DEDUP_ZERO_HITS_NONEMPTY_RAW" if dedup_nq == 0 else "NHMMER_HITS_NONEMPTY")
    ct = "".join(f">{h}\n{s}\n" for h, s, _ in capped)
    return {
        "search_status": status, "raw_nonquery_hits": raw_nq, "all_gap_rows_dropped": all_gap,
        "dedup_nonquery_valid_rows": dedup_nq, "rows_entering_protenix": len(capped),
        "neff_80": round(float(neff), 6), "low_coverage_stratum_lt10": (dedup_nq < LOCKED_LOW_COV_THRESHOLD),
        "clean_a3m_text": ct, "clean_a3m_sha256": hashlib.sha256(ct.encode("utf-8")).hexdigest(),
    }


# =============================================================================
# 3. PRODUCTION-LOCKED EXECUTABLE ADAPTER V3 (§230.4.3–230.4.4 CLOSURE)
# =============================================================================
class DirectX0GuidedDenoiseWrapperV3:
    """Hard-locked production zero-VJP direct-x0 wrapper (§210.2 + §228.4 + §230.4):
    - Rejects non-locked d_low/d_high (locks strictly to [9.8, 11.4] A — rejects d_low=1!);
    - Rejects bool mu before float();
    - Validates equal-length disjoint (pair_i, pair_j, weights) AND exact constrained_atoms_sorted at __init__;
    - Rejects non-floating-point t_hat (including torch.bool -> ERR_T_HAT_NOT_FLOATING_POINT!) BEFORE float()!
    """

    def __init__(
        self,
        adapter_v2_mod: Any,
        base_denoise_net: Callable[..., torch.Tensor],
        restraint_plan: Dict[str, Any],
        *,
        mu: Any,
        d_low: Any = LOCKED_D_LOW_A,
        d_high: Any = LOCKED_D_HIGH_A,
    ) -> None:
        if not callable(base_denoise_net):
            raise Gate2FeatureError("ERR_BASE_DENOISE_NET_NOT_CALLABLE")
        if not _is_strict_real_number(mu) or float(mu) < 0.0:
            raise Gate2FeatureError("ERR_INVALID_PARAM_MU")
        if not _is_strict_real_number(d_low) or float(d_low) <= 0.0:
            raise Gate2FeatureError("ERR_INVALID_PARAM_D_LOW")
        if not _is_strict_real_number(d_high) or float(d_high) < float(d_low):
            raise Gate2FeatureError("ERR_INVALID_PARAM_D_HIGH")
        # Production path hard-locks frozen Card #5 C5-1 flat-bottom interval [9.8, 11.4] A! (§230.4)
        if float(d_low) != LOCKED_D_LOW_A:
            raise Gate2FeatureError("ERR_NON_LOCKED_D_LOW")
        if float(d_high) != LOCKED_D_HIGH_A:
            raise Gate2FeatureError("ERR_NON_LOCKED_D_HIGH")

        if type(restraint_plan) is not dict:
            raise Gate2FeatureError("ERR_INVALID_RESTRAINT_PLAN")
        for req_k in ("pair_i", "pair_j", "weights", "constrained_atoms_sorted"):
            if req_k not in restraint_plan or type(restraint_plan[req_k]) is not list:
                raise Gate2FeatureError("ERR_PLAN_MISSING_OR_NOT_LIST")
        pi_l = list(restraint_plan["pair_i"])
        pj_l = list(restraint_plan["pair_j"])
        pw_l = list(restraint_plan["weights"])
        con_l = list(restraint_plan["constrained_atoms_sorted"])
        if len(pi_l) != len(pj_l) or len(pi_l) != len(pw_l):
            raise Gate2FeatureError("ERR_PLAN_TRIPLET_LEN_MISMATCH")
        used_atoms: Set[int] = set()
        for ai, aj, w in zip(pi_l, pj_l, pw_l):
            if type(ai) is not int or type(aj) is not int or ai < 0 or aj < 0 or ai == aj:
                raise Gate2FeatureError("ERR_PLAN_INVALID_ATOM_PAIR")
            if ai in used_atoms or aj in used_atoms:
                raise Gate2FeatureError("ERR_PLAN_NON_DISJOINT_ATOMS")
            used_atoms.add(ai)
            used_atoms.add(aj)
            if not _is_strict_real_number(w) or float(w) <= 0.0 or float(w) > 1.0:
                raise Gate2FeatureError("ERR_PLAN_INVALID_WEIGHT")
        if not all(type(a) is int for a in con_l) or con_l != sorted(used_atoms):
            raise Gate2FeatureError("ERR_PLAN_CONSTRAINED_SET_MISMATCH")

        self._a2 = adapter_v2_mod
        self._base = base_denoise_net
        self._pair_i_list = pi_l
        self._pair_j_list = pj_l
        self._weights_list = [float(w) for w in pw_l]
        self._constrained_set = used_atoms
        self._mu = float(mu)
        self._d_low = float(d_low)
        self._d_high = float(d_high)
        self.step_records: List[Dict[str, Any]] = []
        self.non_constrained_max_disp: float = 0.0

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise Gate2FeatureError("ERR_ZERO_VJP_REQUIRES_NO_GRAD")
        x_noisy: torch.Tensor = kwargs["x_noisy"]
        t_hat: torch.Tensor = kwargs["t_hat_noise_level"]
        # Validate t_hat dtype BEFORE any float() cast (§230.4: catches torch.bool & int tensors!)
        if not isinstance(t_hat, torch.Tensor) or not t_hat.dtype.is_floating_point:
            raise Gate2FeatureError("ERR_T_HAT_NOT_FLOATING_POINT")
        if not isinstance(x_noisy, torch.Tensor) or not x_noisy.dtype.is_floating_point:
            raise Gate2FeatureError("ERR_X_NOISY_NOT_FLOATING_POINT")

        pre_xn_sha = _t_sha(x_noisy)
        pre_th_sha = _t_sha(t_hat)
        x0_raw = self._base(**kwargs)
        if not isinstance(x0_raw, torch.Tensor) or not x0_raw.dtype.is_floating_point or x0_raw.ndim < 2 or x0_raw.shape[-1] != 3:
            raise Gate2FeatureError("ERR_INVALID_X0_RAW_TENSOR")
        if x0_raw.requires_grad:
            raise Gate2FeatureError("ERR_ZERO_VJP_X0_REQUIRES_GRAD")
        if not torch.isfinite(x0_raw).all().item():
            raise Gate2FeatureError("ERR_NONFINITE_X0_RAW")
        if self._constrained_set and max(self._constrained_set) >= x0_raw.shape[-2]:
            raise Gate2FeatureError("ERR_CONSTRAINED_ATOM_OUT_OF_RANGE")
        if _t_sha(x_noisy) != pre_xn_sha:
            raise Gate2FeatureError("ERR_BASE_DENOISER_MUTATED_X_NOISY")
        if _t_sha(t_hat) != pre_th_sha:
            raise Gate2FeatureError("ERR_BASE_DENOISER_MUTATED_T_HAT")

        t_hat_flat = t_hat.reshape(-1)
        if t_hat_flat.numel() == 0:
            raise Gate2FeatureError("ERR_EMPTY_T_HAT")
        if not torch.isfinite(t_hat_flat).all().item():
            raise Gate2FeatureError("ERR_NONFINITE_T_HAT")
        if not torch.all(t_hat_flat == t_hat_flat[0]).item():
            raise Gate2FeatureError("ERR_HETEROGENEOUS_BATCH_T_HAT")
        t_hat_val = float(t_hat_flat[0].item())
        if t_hat_val < 0.0:
            raise Gate2FeatureError("ERR_NEGATIVE_T_HAT")

        if len(self._pair_i_list) > 0:
            pi_t, pj_t, pw_t = self._a2.convert_plan_lists_to_validated_tensors(
                self._pair_i_list, self._pair_j_list, self._weights_list, device=x0_raw.device
            )
        else:
            pi_t = pj_t = pw_t = None

        x0_raw_sha = _t_sha(x0_raw)
        if self._mu == 0.0:
            self.step_records.append({
                "step": len(self.step_records), "t_hat": t_hat_val, "active": False,
                "x_noisy_sha256": pre_xn_sha, "t_hat_sha256": pre_th_sha,
                "x0_raw_sha256": x0_raw_sha, "x0_out_sha256": x0_raw_sha,
                "x0_step_max_diff": 0.0, "energy_before_per_sample": [], "energy_after_per_sample": [],
                "realized_max_disp": 0.0,
            })
            return x0_raw

        x0_guided, info = self._a2.apply_rna2d_direct_x0_step_torch(
            x0_raw, t_hat_val, pi_t, pj_t, pw_t,
            mu=self._mu, d_low=self._d_low, d_high=self._d_high,
            k=LOCKED_CAUCHY_K, delta=LOCKED_CAUCHY_DELTA_A, eps=LOCKED_DIST_EPS_A,
            t_stop=LOCKED_T_STOP_A, t_max=LOCKED_T_MAX_A, atom_cap=LOCKED_ATOM_CAP_A,
        )
        if _t_sha(x0_raw) != x0_raw_sha:
            raise Gate2FeatureError("ERR_GUIDANCE_MUTATED_X0_RAW_INPLACE")
        n_atoms = x0_raw.shape[-2]
        uncon = [a for a in range(n_atoms) if a not in self._constrained_set]
        if uncon:
            diff_u = float(torch.max(torch.abs(x0_guided[..., uncon, :] - x0_raw[..., uncon, :])).item())
            if diff_u > self.non_constrained_max_disp:
                self.non_constrained_max_disp = diff_u
            if diff_u != 0.0:
                raise Gate2FeatureError("ERR_NON_CONSTRAINED_ATOM_DRIFT")

        step_diff = float(torch.max(torch.abs(x0_guided - x0_raw)).item())
        diff_vec = torch.linalg.norm(x0_guided - x0_raw, dim=-1)
        if diff_vec.ndim == 2:
            per_sample_max_disp = [float(torch.max(diff_vec[s]).item()) for s in range(diff_vec.shape[0])]
        else:
            per_sample_max_disp = [float(torch.max(diff_vec).item())]
        self.step_records.append({
            "step": len(self.step_records), "t_hat": t_hat_val, "active": bool(info["active"]),
            "x_noisy_sha256": pre_xn_sha, "t_hat_sha256": pre_th_sha,
            "x0_raw_sha256": x0_raw_sha, "x0_out_sha256": _t_sha(x0_guided),
            "x0_step_max_diff": step_diff,
            "energy_before_per_sample": list(info.get("energy_before_per_sample", [])),
            "energy_after_per_sample": list(info.get("energy_after_per_sample", [])),
            "per_sample_max_disp": per_sample_max_disp,
            "realized_max_disp": float(info.get("fp32_max_disp", 0.0)),
        })
        return x0_guided


# =============================================================================
# 4. COMPLETE 6-KEY MSA & FROZEN-2D SINGLE-SWITCH TENSOR AUDIT (§230.4.1–230.4.2)
# =============================================================================
def _assert_tensor_exact_bytes(a: torch.Tensor, b: torch.Tensor, err_code: str, dtype_err_code: str) -> None:
    if a.shape != b.shape:
        raise Gate2FeatureError(err_code)
    if a.dtype != b.dtype:
        raise Gate2FeatureError(dtype_err_code)
    if _raw_tensor_bytes(a) != _raw_tensor_bytes(b):
        raise Gate2FeatureError(err_code)


def _check_dual_end_exclusion(seq2d_pairs: Sequence[Tuple[int, int, float]], shuf_pairs: Sequence[Tuple[int, int, float]]) -> bool:
    for a, b, _ in shuf_pairs:
        for oi, oj, _ in seq2d_pairs:
            if abs(a - oi) <= 1 and abs(b - oj) <= 1:
                return False
    return True


def _validate_pair_table_integrity(
    pairs: Any, expected_sha: Any, err_code: str, *, seq_len: int
) -> Tuple[List[Tuple[int, int, float]], str]:
    if type(pairs) is not list or len(pairs) == 0 or type(expected_sha) is not str:
        raise Gate2FeatureError(err_code)
    used: Set[int] = set()
    norm: List[Tuple[int, int, float]] = []
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise Gate2FeatureError(err_code)
        ai, aj, w = item[0], item[1], item[2]
        if type(ai) is not int or type(aj) is not int or ai < 0 or aj >= seq_len or (aj - ai) < LOCKED_RNA2D_MIN_SEP:
            raise Gate2FeatureError(err_code)
        if ai in used or aj in used:
            raise Gate2FeatureError(err_code)
        if not _is_strict_real_number(w) or float(w) <= 0.0 or float(w) > 1.0:
            raise Gate2FeatureError(err_code)
        used.add(ai)
        used.add(aj)
        norm.append((ai, aj, float(w)))
    canon_json = json.dumps(pairs, separators=(",", ":"))
    calc_sha = hashlib.sha256(canon_json.encode("utf-8")).hexdigest()
    if calc_sha != expected_sha:
        raise Gate2FeatureError(err_code)
    return norm, canon_json


def audit_six_arm_single_switch_tensors(
    arms_features: Dict[str, Dict[str, Any]],
    tok_is_rna: torch.Tensor,
    *,
    m1_search_status: str,
    expected_2d_bundle: Dict[str, Any],
    expected_rna_seq: Optional[str] = None,
) -> Dict[str, Any]:
    """Strict 6-arm audit closing ALL §230.4 & §232.3 findings:
    - Checks ALL 6 MSA keys on RNA columns under zero/failed M1 (zero single-key drift allowed!);
    - Reports exact per-key RNA byte-change map under nonempty M1 (never mislabeling single-key change as zero!);
    - Validates `expected_2d_bundle` (`seq_len`, `seq_sha256`, counts, endpoint bounds `< seq_len`,
      disjointness, weight multiset, dual-end +/-1 exclusion) AND re-validates strict `int` types,
      bounds, raw compact JSON SHA, and canonical byte equality on EVERY active Seq2D & Shuffled2D arm!
    """
    req_arms = ["M0_OFF", "M0_Seq2D", "M0_Shuffled2D", "M1_OFF", "M1_Seq2D", "M1_Shuffled2D"]
    if set(arms_features.keys()) != set(req_arms):
        raise Gate2FeatureError("ERR_SIX_ARM_KEYSET_MISMATCH")
    if m1_search_status not in VALID_M1_SEARCH_STATUSES:
        raise Gate2FeatureError("ERR_INVALID_M1_SEARCH_STATUS")
    if not isinstance(tok_is_rna, torch.Tensor) or tok_is_rna.dtype != torch.bool or tok_is_rna.ndim != 1:
        raise Gate2FeatureError("ERR_INVALID_TOK_IS_RNA_MASK")
    n_rna_tok = int(tok_is_rna.sum().item())
    if n_rna_tok == 0 or int((~tok_is_rna).sum().item()) == 0:
        raise Gate2FeatureError("ERR_INVALID_TOK_IS_RNA_MASK")

    seq_len = expected_2d_bundle.get("seq_len")
    seq_sha = expected_2d_bundle.get("seq_sha256")
    if type(seq_len) is not int or seq_len <= 0 or seq_len > n_rna_tok or (n_rna_tok % seq_len != 0):
        raise Gate2FeatureError("ERR_EXPECTED_2D_SEQ_LEN_INVALID")
    if type(seq_sha) is not str or len(seq_sha) != 64 or not all(c in "0123456789abcdef" for c in seq_sha):
        raise Gate2FeatureError("ERR_EXPECTED_2D_SEQ_SHA_INVALID")
    if expected_rna_seq is not None:
        if len(expected_rna_seq) != seq_len or hashlib.sha256(expected_rna_seq.encode("utf-8")).hexdigest() != seq_sha:
            raise Gate2FeatureError("ERR_EXPECTED_2D_SEQ_BINDING_MISMATCH")

    exp_s2_st = expected_2d_bundle["seq2d_arm_status"]
    exp_s2_cnt = expected_2d_bundle.get("seq2d_count")
    exp_s2_pairs = expected_2d_bundle["seq2d_pairs"]
    exp_s2_sha = expected_2d_bundle["seq2d_table_sha256"]
    exp_sh_st = expected_2d_bundle["shuffled2d_arm_status"]
    exp_sh_cnt = expected_2d_bundle.get("shuffled2d_count")
    exp_sh_pairs = expected_2d_bundle["shuffled2d_pairs"]
    exp_sh_sha = expected_2d_bundle["shuffled2d_table_sha256"]

    if type(exp_s2_cnt) is not int or type(exp_sh_cnt) is not int:
        raise Gate2FeatureError("ERR_EXPECTED_2D_COUNT_MISMATCH")
    if exp_s2_cnt != (len(exp_s2_pairs) if isinstance(exp_s2_pairs, list) else 0) or exp_sh_cnt != (len(exp_sh_pairs) if isinstance(exp_sh_pairs, list) else 0):
        raise Gate2FeatureError("ERR_EXPECTED_2D_COUNT_MISMATCH")

    exp_s2_canon: Optional[str] = None
    exp_sh_canon: Optional[str] = None
    norm_s2: List[Tuple[int, int, float]] = []
    if exp_s2_st not in ("2D_ACTIVE_NONEMPTY", "2D_UNAVAILABLE_NO_VALID_2D"):
        raise Gate2FeatureError("ERR_EXPECTED_SEQ2D_STATUS_INVALID")
    if exp_s2_st == "2D_UNAVAILABLE_NO_VALID_2D":
        if exp_s2_pairs not in (None, []) or exp_s2_sha is not None or exp_s2_cnt != 0:
            raise Gate2FeatureError("ERR_EXPECTED_SEQ2D_BUNDLE_MALFORMED")
        if exp_sh_st != "2D_UNAVAILABLE_NO_VALID_2D" or exp_sh_pairs not in (None, []) or exp_sh_sha is not None or exp_sh_cnt != 0:
            raise Gate2FeatureError("ERR_SHUFFLED2D_ACTIVE_WHEN_SEQ2D_EMPTY")
    else:
        norm_s2, exp_s2_canon = _validate_pair_table_integrity(exp_s2_pairs, exp_s2_sha, "ERR_EXPECTED_SEQ2D_BUNDLE_MALFORMED", seq_len=seq_len)
        if exp_sh_st not in ("2D_ACTIVE_NONEMPTY", "2D_UNAVAILABLE_SHUFFLE_INFEASIBLE", "2D_UNAVAILABLE_SHUFFLE_BUDGET"):
            raise Gate2FeatureError("ERR_EXPECTED_SHUFFLED2D_STATUS_INVALID")
        if exp_sh_st == "2D_ACTIVE_NONEMPTY":
            norm_sh, exp_sh_canon = _validate_pair_table_integrity(exp_sh_pairs, exp_sh_sha, "ERR_EXPECTED_SHUFFLED2D_BUNDLE_MALFORMED", seq_len=seq_len)
            if len(norm_sh) != len(norm_s2) or sorted(w for _, _, w in norm_sh) != sorted(w for _, _, w in norm_s2):
                raise Gate2FeatureError("ERR_EXPECTED_SHUFFLED2D_WEIGHT_OR_COUNT_MISMATCH")
            if not _check_dual_end_exclusion(norm_s2, norm_sh):
                raise Gate2FeatureError("ERR_EXPECTED_SHUFFLED2D_EXCLUSION_VIOLATION")
        else:
            if exp_sh_pairs not in (None, []) or exp_sh_sha is not None or exp_sh_cnt != 0:
                raise Gate2FeatureError("ERR_EXPECTED_SHUFFLED2D_BUNDLE_MALFORMED")

    tok_is_prot = ~tok_is_rna
    for arm in req_arms:
        f = arms_features[arm].get("feat")
        if type(f) is not dict or set(f.keys()) != FROZEN_ALL_TENSOR_KEYS:
            raise Gate2FeatureError(f"ERR_TENSOR_KEYSET_MISMATCH_{arm}")
        st_2d = arms_features[arm].get("arm_2d_status")
        pairs = arms_features[arm].get("pairs")
        t_sha = arms_features[arm].get("pair_table_sha256")

        if arm.endswith("_OFF"):
            if st_2d != "2D_OFF" or pairs is not None or t_sha is not None:
                raise Gate2FeatureError(f"ERR_OFF_ARM_MUST_BE_2D_OFF_{arm}")
        elif arm.endswith("_Seq2D"):
            if st_2d not in ("2D_ACTIVE_NONEMPTY", "2D_UNAVAILABLE_NO_VALID_2D"):
                raise Gate2FeatureError("ERR_SEQ2D_INVALID_COLUMN_STATUS")
            if st_2d != exp_s2_st:
                raise Gate2FeatureError("ERR_SEQ2D_STATUS_MISMATCHES_FROZEN")
            if st_2d == "2D_ACTIVE_NONEMPTY":
                _, arm_canon = _validate_pair_table_integrity(pairs, t_sha, "ERR_SEQ2D_ARM_TABLE_INVALID_OR_SHA_MISMATCH", seq_len=seq_len)
                if t_sha != exp_s2_sha or arm_canon != exp_s2_canon:
                    raise Gate2FeatureError("ERR_SEQ2D_TABLE_MISMATCHES_FROZEN")
            else:
                if pairs not in (None, []) or t_sha is not None:
                    raise Gate2FeatureError("ERR_UNAVAILABLE_2D_HAS_TABLE")
        elif arm.endswith("_Shuffled2D"):
            if st_2d not in ("2D_ACTIVE_NONEMPTY", "2D_UNAVAILABLE_NO_VALID_2D", "2D_UNAVAILABLE_SHUFFLE_INFEASIBLE", "2D_UNAVAILABLE_SHUFFLE_BUDGET"):
                raise Gate2FeatureError("ERR_SHUFFLED2D_INVALID_COLUMN_STATUS")
            if exp_s2_st == "2D_UNAVAILABLE_NO_VALID_2D" and st_2d != "2D_UNAVAILABLE_NO_VALID_2D":
                raise Gate2FeatureError("ERR_SHUFFLED2D_ACTIVE_WHEN_SEQ2D_EMPTY")
            if st_2d != exp_sh_st:
                raise Gate2FeatureError("ERR_SHUFFLED2D_STATUS_MISMATCHES_FROZEN")
            if st_2d == "2D_ACTIVE_NONEMPTY":
                arm_norm, arm_canon = _validate_pair_table_integrity(pairs, t_sha, "ERR_SHUFFLED2D_ARM_TABLE_INVALID_OR_SHA_MISMATCH", seq_len=seq_len)
                if t_sha != exp_sh_sha or arm_canon != exp_sh_canon:
                    raise Gate2FeatureError("ERR_SHUFFLED2D_TABLE_MISMATCHES_FROZEN")
                if not _check_dual_end_exclusion(norm_s2, arm_norm):
                    raise Gate2FeatureError("ERR_SHUFFLED2D_VIOLATES_EXCLUSION_ZONE")
            else:
                if pairs not in (None, []) or t_sha is not None:
                    raise Gate2FeatureError("ERR_UNAVAILABLE_2D_HAS_TABLE")

    ref_m0, ref_m1 = arms_features["M0_OFF"]["feat"], arms_features["M1_OFF"]["feat"]
    prot_msa_shas: Dict[str, str] = {}
    for arm in req_arms:
        f = arms_features[arm]["feat"]
        for k in FROZEN_NON_MSA_TENSOR_KEYS:
            _assert_tensor_exact_bytes(f[k], ref_m0[k], f"ERR_NON_MSA_BYTES_DRIFT_{arm}_{k}", f"ERR_TENSOR_DTYPE_DRIFT_{arm}_{k}")
        for k in FROZEN_MSA_ROW_COL_KEYS:
            _assert_tensor_exact_bytes(f[k][:, tok_is_prot], ref_m0[k][:, tok_is_prot], f"ERR_PROT_MSA_BYTES_DRIFT_{arm}_{k}", f"ERR_TENSOR_DTYPE_DRIFT_{arm}_{k}")
            _assert_tensor_exact_bytes(f[k][0, tok_is_rna], ref_m0[k][0, tok_is_rna], f"ERR_RNA_ROW0_BYTES_DRIFT_{arm}_{k}", f"ERR_TENSOR_DTYPE_DRIFT_{arm}_{k}")
        for k in FROZEN_MSA_TOK_KEYS:
            _assert_tensor_exact_bytes(f[k][tok_is_prot], ref_m0[k][tok_is_prot], f"ERR_PROT_MSA_BYTES_DRIFT_{arm}_{k}", f"ERR_TENSOR_DTYPE_DRIFT_{arm}_{k}")
        prot_msa_shas[arm] = hashlib.sha256(_raw_tensor_bytes(f["msa"][:, tok_is_prot]) + _raw_tensor_bytes(f["deletion_matrix"][:, tok_is_prot])).hexdigest()

        row_ref = ref_m0 if arm.startswith("M0_") else ref_m1
        for k in FROZEN_ALL_MSA_KEYS:
            _assert_tensor_exact_bytes(f[k], row_ref[k], f"ERR_WITHIN_ROW_MSA_DRIFT_{arm}_{k}", f"ERR_TENSOR_DTYPE_DRIFT_{arm}_{k}")

    # Full 6-key RNA byte comparison between M0_OFF and M1_OFF (§230.4.1!)
    per_key_rna_changed: Dict[str, bool] = {}
    for k in FROZEN_ALL_MSA_KEYS:
        if ref_m0[k].dtype != ref_m1[k].dtype:
            raise Gate2FeatureError(f"ERR_M0_M1_MSA_DTYPE_MISMATCH_{k}")
    for k in FROZEN_MSA_ROW_COL_KEYS:
        per_key_rna_changed[k] = (_raw_tensor_bytes(ref_m0[k][:, tok_is_rna]) != _raw_tensor_bytes(ref_m1[k][:, tok_is_rna]))
    for k in FROZEN_MSA_TOK_KEYS:
        per_key_rna_changed[k] = (_raw_tensor_bytes(ref_m0[k][tok_is_rna]) != _raw_tensor_bytes(ref_m1[k][tok_is_rna]))

    changed_keys = sorted(k for k, v in per_key_rna_changed.items() if v)
    rna_prof_diff = float(torch.max(torch.abs(ref_m0["profile"][tok_is_rna] - ref_m1["profile"][tok_is_rna])).item())

    if m1_search_status in ("RAW_ZERO_HITS", "DEDUP_ZERO_HITS_NONEMPTY_RAW", "SEARCH_FAILED_UNKNOWN"):
        if len(changed_keys) > 0:
            raise Gate2FeatureError("ERR_M1_ZERO_OR_FAILED_HAS_TENSOR_PERTURBATION")
        m1_pert_status = "M1_SEARCH_FAILED_UNKNOWN_NO_PERTURBATION" if m1_search_status == "SEARCH_FAILED_UNKNOWN" else "M1_CONFIRMED_ZERO_HITS_NO_PERTURBATION"
    else:
        if len(changed_keys) == 0:
            m1_pert_status = "M1_HITS_PRESENT_ZERO_TENSOR_CHANGE"
        elif per_key_rna_changed["msa"] and rna_prof_diff > 0.0:
            m1_pert_status = "M1_EFFECTIVE_PERTURBATION_VERIFIED"
        else:
            m1_pert_status = "M1_PARTIAL_TENSOR_CHANGE_BELOW_EFFECTIVE_THRESHOLD"

    assert len(set(prot_msa_shas.values())) == 1
    return {
        "all_6_arms_protein_msa_and_del_sha256": prot_msa_shas["M0_OFF"],
        "seq2d_status": exp_s2_st, "seq2d_sha256": exp_s2_sha,
        "shuffled2d_status": exp_sh_st, "shuffled2d_sha256": exp_sh_sha,
        "m1_search_status": m1_search_status,
        "m1_perturbation_status": m1_pert_status,
        "m1_per_key_rna_bytes_changed": per_key_rna_changed,
        "m1_changed_rna_keys": changed_keys,
        "m1_rna_profile_max_abs_diff": round(rna_prof_diff, 8),
        "single_switch_verified": True,
    }


def write_json_atomic_verified(out_path: Path, obj: Dict[str, Any]) -> str:
    if out_path.exists() or out_path.is_symlink():
        raise Gate2FeatureError("ERR_OUTPUT_PATH_ALREADY_EXISTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(payload).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gate2_feat_v3_", dir=str(out_path.parent))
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

    def _exp_err(fn: Callable[[], Any], code: str) -> str:
        try:
            fn()
            raise AssertionError(f"Expected {code}")
        except Gate2FeatureError as e:
            assert e.code == code, f"Expected {code}, got {e.code}"
            return e.code

    # 1. Frozen 2D bundle (active + empty)
    seq_r = "GGGGAAAACCCCAAAAGGGGAAAACCCCAAAAGGGGCCCC"
    L = len(seq_r)
    bpp_1b = [[0.0] * (L + 1) for _ in range(L + 1)]
    for i0, j0, prob in [(0, 11, 0.92), (1, 10, 0.89), (2, 9, 0.85), (16, 27, 0.78), (17, 26, 0.74)]:
        bpp_1b[i0 + 1][j0 + 1] = prob
    r2d = build_seq2d_and_shuffled2d_from_bpp(g0, seq_r, convert_1based_vienna_bpp_to_0based_matrix(seq_r, bpp_1b))
    r2d_empty = build_seq2d_and_shuffled2d_from_bpp(g0, seq_r, np.zeros((L, L), dtype=np.float64))
    assert r2d["seq2d_arm_status"] == "2D_ACTIVE_NONEMPTY" and r2d["shuffled2d_arm_status"] == "2D_ACTIVE_NONEMPTY"
    assert r2d_empty["seq2d_arm_status"] == "2D_UNAVAILABLE_NO_VALID_2D" and r2d_empty["shuffled2d_arm_status"] == "2D_UNAVAILABLE_NO_VALID_2D"

    # 2. Production-locked Adapter v3 guards + FULL 200-step stepwise trajectory & per-sample assertions (§230.4.3–230.4.4!)
    dummy_plan = {"pair_i": [0, 1], "pair_j": [4, 5], "weights": [0.9, 0.8], "constrained_atoms_sorted": [0, 1, 4, 5]}
    target_coords = torch.tensor(
        [
            [0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [2.0, 1.0, 0.0], [4.0, 1.0, 0.0],
            [18.0, 0.0, 0.0], [16.0, 3.0, 0.0], [6.0, 1.0, 0.0], [8.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    bn = a2.DummyLinearDenoiseNet(target_coords)
    w_mu1_for_th = DirectX0GuidedDenoiseWrapperV3(a2, bn, dummy_plan, mu=0.1)

    adapter_v3_guards = {
        "d_low_1_non_locked_rejected": _exp_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, bn, dummy_plan, mu=0.1, d_low=1.0), "ERR_NON_LOCKED_D_LOW"),
        "d_high_20_non_locked_rejected": _exp_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, bn, dummy_plan, mu=0.1, d_high=20.0), "ERR_NON_LOCKED_D_HIGH"),
        "bool_mu_rejected": _exp_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, bn, dummy_plan, mu=True), "ERR_INVALID_PARAM_MU"),
        "empty_pair_i_nonempty_j_rejected": _exp_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, bn, {"pair_i": [], "pair_j": [4], "weights": [0.9], "constrained_atoms_sorted": [4]}, mu=0.1), "ERR_PLAN_TRIPLET_LEN_MISMATCH"),
        "bad_constrained_set_rejected": _exp_err(lambda: DirectX0GuidedDenoiseWrapperV3(a2, bn, {"pair_i": [0], "pair_j": [4], "weights": [0.9], "constrained_atoms_sorted": [0]}, mu=0.1), "ERR_PLAN_CONSTRAINED_SET_MISMATCH"),
        "bool_t_hat_rejected": _exp_err(
            lambda: torch.no_grad()(lambda: w_mu1_for_th(x_noisy=torch.zeros((2, 8, 3)), t_hat_noise_level=torch.tensor([True, True], dtype=torch.bool), input_feature_dict={}, s_inputs=torch.zeros((8, 4)), s_trunk=torch.zeros((8, 4)), z_trunk=None, pair_z=None, p_lm=None, c_l=None))(),
            "ERR_T_HAT_NOT_FLOATING_POINT",
        ),
    }

    sched_201 = ptx_gen.InferenceNoiseScheduler(s_max=160.0, s_min=4e-4, rho=7, sigma_data=16.0)(N_step=200, device=torch.device("cpu"), dtype=torch.float32)
    def _run_200(denoise_fn: Callable[..., torch.Tensor]) -> torch.Tensor:
        torch.manual_seed(20261229)
        np.random.seed(20261229)
        with torch.no_grad():
            return ptx_gen.sample_diffusion(
                denoise_net=denoise_fn,
                input_feature_dict={"atom_to_token_idx": torch.arange(8, dtype=torch.long)},
                s_inputs=torch.zeros((8, 4), dtype=torch.float32),
                s_trunk=torch.zeros((8, 4), dtype=torch.float32),
                z_trunk=torch.zeros((8, 8, 2), dtype=torch.float32),
                pair_z=torch.zeros((8, 8, 2), dtype=torch.float32),
                p_lm=torch.zeros((8, 2), dtype=torch.float32),
                c_l=torch.zeros((8, 2), dtype=torch.float32),
                noise_schedule=sched_201, N_sample=2, gamma0=0.8, gamma_min=1.0,
                noise_scale_lambda=1.003, step_scale_eta=1.5, diffusion_chunk_size=None,
                inplace_safe=False, guidance_configs=None,
            )

    dn_off = a2.DummyLinearDenoiseNet(target_coords)
    w_mu0 = DirectX0GuidedDenoiseWrapperV3(a2, a2.DummyLinearDenoiseNet(target_coords), dummy_plan, mu=0.0)
    w_mu1 = DirectX0GuidedDenoiseWrapperV3(a2, a2.DummyLinearDenoiseNet(target_coords), dummy_plan, mu=0.1)
    x_off = _run_200(dn_off)
    x_mu0 = _run_200(w_mu0)
    x_mu1 = _run_200(w_mu1)

    # Full 200/200 stepwise parity checks for OFF vs mu=0 (§230.4.3!)
    assert len(dn_off.call_trace) == 200 and len(w_mu0.step_records) == 200 and len(w_mu1.step_records) == 200
    n_step_parity = sum(
        1 for tr, rec in zip(dn_off.call_trace, w_mu0.step_records)
        if tr["x_noisy_sha256"] == rec["x_noisy_sha256"] and tr["t_hat_sha256"] == rec["t_hat_sha256"] and tr["x0_raw_sha256"] == rec["x0_out_sha256"]
    )
    assert n_step_parity == 200 and _raw_tensor_bytes(x_off) == _raw_tensor_bytes(x_mu0)

    # Full 200-step stepwise & per-sample energy check for mu=0.1 (§230.4.3!)
    active_steps = [r["step"] for r in w_mu1.step_records if r["active"]]
    changed_steps = [r["step"] for r in w_mu1.step_records if r["x0_step_max_diff"] > 0.0]
    assert active_steps == list(range(90, 160)) and set(changed_steps).issubset(set(active_steps)) and len(changed_steps) == 70
    assert w_mu1.non_constrained_max_disp == 0.0
    n_sample_strict_drop = 0
    n_sample_zero_invar = 0
    for r in w_mu1.step_records:
        if not r["active"]:
            assert r["x0_step_max_diff"] == 0.0
            continue
        eb_l, ea_l = r["energy_before_per_sample"], r["energy_after_per_sample"]
        sd_l = r["per_sample_max_disp"]
        assert len(eb_l) == 2 and len(ea_l) == 2 and len(sd_l) == 2 and sum(ea_l) < sum(eb_l)
        for eb, ea, sd in zip(eb_l, ea_l, sd_l):
            if eb > 0.0:
                assert ea < eb and sd > 0.0
                n_sample_strict_drop += 1
            else:
                assert ea == 0.0 and sd == 0.0
                n_sample_zero_invar += 1
    assert n_sample_strict_drop == 139 and n_sample_zero_invar == 1
    peak_step_disp = max(r["realized_max_disp"] for r in w_mu1.step_records)

    # 3. Full 6-Key MSA + Frozen-2D Single-Switch Audit + ALL 9 §230.4 Counterexamples!
    n_p, n_r = 10, L
    n_tok = n_p + n_r
    tok_is_rna = torch.tensor([False] * n_p + [True] * n_r, dtype=torch.bool)
    S = 8
    gen = torch.Generator().manual_seed(20261229)
    base_msa = torch.randint(0, 20, (S, n_tok), generator=gen, dtype=torch.long)
    base_msa[1:, tok_is_rna] = 31
    m0_feat = {
        "restype": torch.arange(n_tok, dtype=torch.long),
        "entity_id": torch.tensor([1] * n_p + [2] * n_r, dtype=torch.long),
        "asym_id": torch.tensor([1] * n_p + [2] * n_r, dtype=torch.long),
        "sym_id": torch.zeros(n_tok, dtype=torch.long),
        "token_index": torch.arange(n_tok, dtype=torch.long),
        "msa": base_msa.clone(),
        "deletion_matrix": torch.zeros((S, n_tok), dtype=torch.float32),
        "has_deletion": torch.zeros((S, n_tok), dtype=torch.long),
        "deletion_value": torch.zeros((S, n_tok), dtype=torch.float32),
        "profile": torch.zeros((n_tok, 32), dtype=torch.float32),
        "deletion_mean": torch.zeros(n_tok, dtype=torch.float32),
    }
    m0_feat["profile"][tok_is_rna, 21] = 1.0
    m1_eff = {k: v.clone() for k, v in m0_feat.items()}
    m1_eff["msa"][1:4, tok_is_rna] = 22
    m1_eff["profile"][tok_is_rna, 21] = 0.75
    m1_eff["profile"][tok_is_rna, 22] = 0.25

    def _mk_arms(f0: Dict[str, torch.Tensor], f1: Dict[str, torch.Tensor], b2d: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        return {
            "M0_OFF": {"feat": {k: v.clone() for k, v in f0.items()}, "arm_2d_status": "2D_OFF", "pairs": None, "pair_table_sha256": None},
            "M0_Seq2D": {"feat": {k: v.clone() for k, v in f0.items()}, "arm_2d_status": b2d["seq2d_arm_status"], "pairs": b2d["seq2d_pairs"] or None, "pair_table_sha256": b2d["seq2d_table_sha256"]},
            "M0_Shuffled2D": {"feat": {k: v.clone() for k, v in f0.items()}, "arm_2d_status": b2d["shuffled2d_arm_status"], "pairs": b2d["shuffled2d_pairs"] or None, "pair_table_sha256": b2d["shuffled2d_table_sha256"]},
            "M1_OFF": {"feat": {k: v.clone() for k, v in f1.items()}, "arm_2d_status": "2D_OFF", "pairs": None, "pair_table_sha256": None},
            "M1_Seq2D": {"feat": {k: v.clone() for k, v in f1.items()}, "arm_2d_status": b2d["seq2d_arm_status"], "pairs": b2d["seq2d_pairs"] or None, "pair_table_sha256": b2d["seq2d_table_sha256"]},
            "M1_Shuffled2D": {"feat": {k: v.clone() for k, v in f1.items()}, "arm_2d_status": b2d["shuffled2d_arm_status"], "pairs": b2d["shuffled2d_pairs"] or None, "pair_table_sha256": b2d["shuffled2d_table_sha256"]},
        }

    six_eff = audit_six_arm_single_switch_tensors(_mk_arms(m0_feat, m1_eff, r2d), tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d, expected_rna_seq=seq_r)
    assert six_eff["m1_perturbation_status"] == "M1_EFFECTIVE_PERTURBATION_VERIFIED"

    # §230.4.1: Only RNA msa changed (profile unchanged) -> MUST report PARTIAL, NOT ZERO_TENSOR_CHANGE!
    m1_msa_only = {k: v.clone() for k, v in m0_feat.items()}
    m1_msa_only["msa"][1, n_p] = 22
    six_partial = audit_six_arm_single_switch_tensors(_mk_arms(m0_feat, m1_msa_only, r2d), tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d, expected_rna_seq=seq_r)
    assert six_partial["m1_perturbation_status"] == "M1_PARTIAL_TENSOR_CHANGE_BELOW_EFFECTIVE_THRESHOLD" and six_partial["m1_changed_rna_keys"] == ["msa"]

    # §230.4.1: ALL 6 zero/failed × (deletion_matrix / deletion_mean) synchronous mutations MUST BE REJECTED!
    six_zero_fail_guards: Dict[str, str] = {}
    for st_m1 in ("RAW_ZERO_HITS", "DEDUP_ZERO_HITS_NONEMPTY_RAW", "SEARCH_FAILED_UNKNOWN"):
        for fk in ("deletion_matrix", "deletion_mean"):
            f_mut = {k: v.clone() for k, v in m0_feat.items()}
            if fk == "deletion_matrix":
                f_mut[fk][1, n_p] = 1.0
            else:
                f_mut[fk][n_p] = 1.0
            six_zero_fail_guards[f"{st_m1}_{fk}"] = _exp_err(
                lambda fm=f_mut, s=st_m1: audit_six_arm_single_switch_tensors(_mk_arms(m0_feat, fm, r2d), tok_is_rna, m1_search_status=s, expected_2d_bundle=r2d),
                "ERR_M1_ZERO_OR_FAILED_HAS_TENSOR_PERTURBATION",
            )

    # §230.4.2 + §232.3: ALL 2D column/status/reuse + float-index + out-of-range + count/seq binding counterexamples!
    a_seq_off = _mk_arms(m0_feat, m1_eff, r2d)
    for k in ("M0_Seq2D", "M1_Seq2D"):
        a_seq_off[k]["arm_2d_status"], a_seq_off[k]["pairs"], a_seq_off[k]["pair_table_sha256"] = "2D_OFF", None, None

    a_shuf_on_empty = _mk_arms(m0_feat, m1_eff, r2d_empty)
    for k in ("M0_Shuffled2D", "M1_Shuffled2D"):
        a_shuf_on_empty[k]["arm_2d_status"], a_shuf_on_empty[k]["pairs"], a_shuf_on_empty[k]["pair_table_sha256"] = "2D_ACTIVE_NONEMPTY", r2d["shuffled2d_pairs"], r2d["shuffled2d_table_sha256"]

    a_reuse_seq = _mk_arms(m0_feat, m1_eff, r2d)
    for k in ("M0_Shuffled2D", "M1_Shuffled2D"):
        a_reuse_seq[k]["pairs"], a_reuse_seq[k]["pair_table_sha256"] = r2d["seq2d_pairs"], r2d["seq2d_table_sha256"]

    r2d_forged_same = dict(r2d)
    r2d_forged_same["shuffled2d_pairs"] = r2d["seq2d_pairs"]
    r2d_forged_same["shuffled2d_table_sha256"] = r2d["seq2d_table_sha256"]

    # §232.3 exact counterexample 1: M1_Shuffled2D first pair index int -> float keeping original SHA!
    a_shuf_float = _mk_arms(m0_feat, m1_eff, r2d)
    sh_mut_pairs = [list(p) for p in r2d["shuffled2d_pairs"]]
    sh_mut_pairs[0][0] = float(sh_mut_pairs[0][0])
    a_shuf_float["M1_Shuffled2D"]["pairs"] = sh_mut_pairs

    # §232.3 exact counterexample 2: expected Shuffled2D & arms endpoints shifted +100 with recomputed SHA!
    sh_plus100 = [[p[0] + 100, p[1] + 100, p[2]] for p in r2d["shuffled2d_pairs"]]
    sh_plus100_sha = hashlib.sha256(json.dumps(sh_plus100, separators=(",", ":")).encode("utf-8")).hexdigest()
    r2d_plus100 = dict(r2d)
    r2d_plus100["shuffled2d_pairs"] = sh_plus100
    r2d_plus100["shuffled2d_table_sha256"] = sh_plus100_sha
    a_plus100 = _mk_arms(m0_feat, m1_eff, r2d_plus100)

    r2d_bad_cnt = dict(r2d)
    r2d_bad_cnt["seq2d_count"] = r2d["seq2d_count"] + 1

    six_2d_guards = {
        "seq2d_as_2d_off_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_seq_off, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d), "ERR_SEQ2D_INVALID_COLUMN_STATUS"),
        "shuffled2d_active_when_seq2d_empty_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_shuf_on_empty, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d_empty), "ERR_SHUFFLED2D_ACTIVE_WHEN_SEQ2D_EMPTY"),
        "shuffled2d_reusing_seq2d_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_reuse_seq, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d), "ERR_SHUFFLED2D_TABLE_MISMATCHES_FROZEN"),
        "forged_expected_bundle_reusing_seq2d_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_reuse_seq, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d_forged_same), "ERR_EXPECTED_SHUFFLED2D_EXCLUSION_VIOLATION"),
        "m1_shuffled2d_float_index_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_shuf_float, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d), "ERR_SHUFFLED2D_ARM_TABLE_INVALID_OR_SHA_MISMATCH"),
        "shuffled2d_plus100_out_of_seq_len_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(a_plus100, tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d_plus100), "ERR_EXPECTED_SHUFFLED2D_BUNDLE_MALFORMED"),
        "tampered_seq2d_count_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(_mk_arms(m0_feat, m1_eff, r2d), tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d_bad_cnt), "ERR_EXPECTED_2D_COUNT_MISMATCH"),
        "wrong_expected_rna_seq_rejected": _exp_err(lambda: audit_six_arm_single_switch_tensors(_mk_arms(m0_feat, m1_eff, r2d), tok_is_rna, m1_search_status="NHMMER_HITS_NONEMPTY", expected_2d_bundle=r2d, expected_rna_seq="A" * L), "ERR_EXPECTED_2D_SEQ_BINDING_MISMATCH"),
    }

    return {
        "schema": "phase5_card5_gate2_features_and_adapter_mock_audit_v4",
        "runtime": {"uid": os.geteuid(), "gid": os.getegid(), "python": sys.version.split()[0], "torch": str(torch.__version__)},
        "pinned_module_shas_verified": {
            "gate0_synth_v3": PINNED_GATE0_SYNTH_V3_SHA256,
            "gate2_adapter_v2": PINNED_GATE2_ADAPTER_V2_SHA256,
            "nhmmer_bin": PINNED_NHMMER_SHA256,
        },
        "codex1_230_4_adapter_v3_and_200step_stepwise": {
            "production_guards": adapter_v3_guards,
            "off_vs_mu0_200_step_exact_parity": n_step_parity,
            "mu0_1_active_steps": len(active_steps),
            "mu0_1_changed_steps": len(changed_steps),
            "mu0_1_non_constrained_max_disp": w_mu1.non_constrained_max_disp,
            "mu0_1_per_sample_strict_drop_and_zero_invar": [n_sample_strict_drop, n_sample_zero_invar],
            "mu0_1_peak_realized_disp_A": round(peak_step_disp, 6),
        },
        "codex1_230_4_six_arm_6key_and_frozen2d": {
            "effective_m1_status": six_eff["m1_perturbation_status"],
            "msa_only_partial_m1_status": six_partial["m1_perturbation_status"],
            "zero_and_failed_6_sync_mutations_caught": six_zero_fail_guards,
            "three_2d_column_status_and_reuse_guards": six_2d_guards,
        },
        "ALL_TESTS_PASS": True,
    }


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("GATE2_FEAT_V4_ERROR:ERR_INVALID_CLI_ARGS", file=sys.stderr)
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
        print(f"GATE2_FEAT_V4_MOCK_OK sha256={sha}")
    except Gate2FeatureError as e:
        print(f"GATE2_FEAT_V4_ERROR:{e.code}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
