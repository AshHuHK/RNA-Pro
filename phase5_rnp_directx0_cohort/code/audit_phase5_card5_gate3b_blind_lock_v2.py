#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 3B Independent Blind-Lock Post-Freeze Auditor v2 (Closing Codex #1 §244.3 & §246.2).

Supersedes v1 (6da3568c, retained untouched) with full closure of Codex #1 §246.2 additions:
  - Verifies exact `seed_for(t_idx, 'u'/'v')` formula & distinct `u != v` seeds AND distinct `u != v`
    200-step RNG projection digests (`step_rng_trace_sha256`);
  - Verifies empty-plan (`n_pairs == 0`) `confidence`, `geometry`, and `blind_selection` match `OFF` identically;
  - Verifies master-level `base_ckpt_sha256`, `locked_mu_2d == 0.1`, `planned_total_slots == 720`,
    `msa_row_sampling_policy`, and `expected_msa_cutoff == 16384`;
  - Verifies `near_cap_realized_sample_steps_num_den[1] == 350`, `0 <= num <= den` on ALL four `(num, den)`
    clipping/near-cap counters, and exact active atom-step denominators (`T09 = 16800`, `T10 = 17500`).

Strictly blind, offline, CPU-only (`CUDA_VISIBLE_DEVICES=""`), `nobody (65534:65534)`, Python `-I -B`,
network hard-blocked, zero model weights, zero reference structures, zero PDB IDs/dates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_GATE3B_AUDITOR_V2_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3B_BLIND_AUDITOR_V2")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3B_BLIND_AUDITOR_V2")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"

PINNED_G3_V3_PY = CARD5_DIR / "run_phase5_card5_gate3_h800_blind_v3.py"
PINNED_G3_V3_SHA = "682939186ca2de82d7a9ea006d3226f6e1a5db42be51d7b8109dcd83719e145d"
PINNED_BASE_CKPT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
PINNED_CPU_V3_JSON = CARD5_DIR / "live_gate3_v3_cpu_unit_test_out" / "gate3_v3_cpu_unit_test_nobody.json"
PINNED_CPU_V3_SHA = "0e5dde0064f875e9466a723a19d204e1d81b7d13b99d6de7c88167db8015dad3"
PINNED_PILOT_V2_JSON = CARD5_DIR / "live_gate3_h800_parity_pilot_v2_out" / "gate3_h800_parity_pilot_T09_v2_nobody.json"
PINNED_PILOT_V2_SHA = "4807fd67448d3ddc4996697d2df815d0ca37aa379a775c092a7c5c7b28bd7011"
PINNED_PILOT_V3_JSON = CARD5_DIR / "live_gate3_h800_parity_pilot_v3_out" / "gate3_h800_parity_pilot_T09_v3_nobody.json"
PINNED_PILOT_V3_SHA = "b3909071e6ca568ddb20dec9bc5cca04560a649832cc945b818a5483906f145a"
PINNED_RNA_PATH = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out" / "gate2_real_blind_rna_2d_and_msa_v3_nobody.json"
PINNED_RNA_SHA = "d75c69cede42b40cd90f4c0f2a4a9e0bea4922bc9954e4eb1ee55a15eb304dd7"
PINNED_6ARM_PATH = CARD5_DIR / "live_gate2_real_protenix_6arm_audit_v3_out" / "gate2_real_protenix_6arm_tensor_audit_v3_nobody.json"
PINNED_6ARM_SHA = "4f4c0e304a0eed7f6db6cc0233cb2564e09977698ed5eb665ddf9e2aa923d666"

EXECUTED_ARMS = ("M0_OFF", "M0_Seq2D", "M1_OFF", "M1_Seq2D")
UNAVAIL_ARMS = ("M0_Shuffled2D", "M1_Shuffled2D")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _reject_const(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_CONST_{tok}")


def json_loads_strict(txt: str) -> Any:
    return json.loads(txt, parse_constant=_reject_const)


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json_loads_strict(data.decode("utf-8"))
    sha = hashlib.sha256(data).hexdigest()
    stage = Path(tempfile.mkdtemp(prefix=".tmp_aud2_", dir=str(dst.parent)))
    try:
        tmp = stage / dst.name
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(str(tmp), str(dst))
        assert sha256_file(dst) == sha
        return sha
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def load_g3_v3_module() -> Any:
    assert sha256_file(PINNED_G3_V3_PY) == PINNED_G3_V3_SHA
    spec = importlib.util.spec_from_file_location("frozen_g3_v3", str(PINNED_G3_V3_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _PtBondArray:
    def __init__(self, rows: Any) -> None:
        self._arr = np.asarray(rows, dtype=np.int64)

    def as_array(self) -> np.ndarray:
        return self._arr


class _PtAtomArrayView:
    def __init__(self, pt: Dict[str, Any]) -> None:
        self.atom_name = np.array([str(x).strip() for x in pt["atom_names"]])
        self.res_name = np.array([str(x).strip() for x in pt["res_names"]])
        self.res_id = np.array([int(x) for x in pt["res_ids"]], dtype=np.int64)
        self.bonds = _PtBondArray(pt["ccd_bonds_array"])

    def __len__(self) -> int:
        return len(self.atom_name)


def reconstruct_topology_from_pt(g3: Any, pt: Dict[str, Any]) -> Dict[str, Any]:
    return g3.build_ccd_topology_descriptor_v3(
        _PtAtomArrayView(pt),
        {
            "atom_to_token_idx": pt["atom_to_token_idx"],
            "asym_id": pt["asym_id"],
            "residue_index": pt["residue_index"],
            "is_protein": pt["is_prot_atom"],
            "is_rna": pt["is_rna_atom"],
        },
    )


def _check_num_den(pair: Any, expected_den: int, label: str) -> None:
    if not (isinstance(pair, list) and len(pair) == 2):
        raise RuntimeError(f"ERR_NUM_DEN_FORMAT_{label}")
    num, den = pair[0], pair[1]
    if type(num) is not int or type(den) is not int:
        raise RuntimeError(f"ERR_NUM_DEN_TYPE_{label}")
    if den != expected_den or num < 0 or num > den:
        raise RuntimeError(f"ERR_NUM_DEN_BOUNDS_{label}_GOT_{num}/{den}_EXP_DEN_{expected_den}")


def audit_single_blind_target_v2(
    g3: Any,
    *,
    t_idx_1based: int,
    tid: str,
    pt_path: Path,
    js_path: Path,
    cm_path: Path,
    master_t_rec: Dict[str, Any],
    expected_cpu_topo_sha: str,
    expected_n_atoms: int,
    expected_m1_status: str,
    expected_seq2d_status: str,
    expected_shuf2d_status: str,
    expected_n_pairs: int,
    pilot_t09_off_sha: Optional[str] = None,
    pilot_t09_seq2d_sha: Optional[str] = None,
) -> Dict[str, Any]:
    if not (pt_path.is_file() and js_path.is_file() and cm_path.is_file()):
        raise RuntimeError(f"ERR_MISSING_TARGET_FILES_{tid}")

    pt_sha = sha256_file(pt_path)
    js_sha = sha256_file(js_path)
    cm_sha = sha256_file(cm_path)
    js = json_loads_strict(js_path.read_text(encoding="utf-8"))
    cm = json_loads_strict(cm_path.read_text(encoding="utf-8"))
    pt = torch.load(pt_path, weights_only=False, map_location="cpu")

    m_copy = copy.deepcopy(master_t_rec)
    if m_copy.pop("commit_marker_sha256", None) != cm_sha:
        raise RuntimeError(f"ERR_MASTER_COMMIT_SHA_MISMATCH_{tid}")
    if m_copy != js:
        raise RuntimeError(f"ERR_MASTER_VS_PERTARGET_JSON_MISMATCH_{tid}")

    # 1. Five-way topology verification including independent reconstruction from `.pt` metadata
    rebuilt_topo = reconstruct_topology_from_pt(g3, pt)
    if rebuilt_topo["topology_complete"] is not True:
        raise RuntimeError(f"ERR_REBUILT_PT_TOPOLOGY_INCOMPLETE_{tid}")
    rebuilt_sha = rebuilt_topo["topology_sha256"]
    if not (rebuilt_sha == expected_cpu_topo_sha == pt.get("topology_sha256") == js.get("topology_summary", {}).get("topology_sha256") == cm.get("topology_sha256")):
        raise RuntimeError(f"ERR_5WAY_TOPOLOGY_SHA_MISMATCH_{tid}")

    if (
        cm.get("commit_verified") is not True
        or cm.get("opaque_target_id") != tid
        or int(cm.get("n_atoms", -1)) != expected_n_atoms
        or cm.get("pt_sha256") != pt_sha
        or cm.get("json_sha256") != js_sha
        or js.get("blind_coords_sha256") != pt_sha
    ):
        raise RuntimeError(f"ERR_COMMIT_OR_FILE_SHA_MISMATCH_{tid}")

    if (
        js.get("m1_search_status") != expected_m1_status
        or js.get("seq2d_availability_status") != expected_seq2d_status
        or js.get("shuffled2d_availability_status") != expected_shuf2d_status
        or int(js.get("n_c1_pairs", -1)) != expected_n_pairs
    ):
        raise RuntimeError(f"ERR_GATE2_STATUS_MISMATCH_{tid}")

    # 2. Actual unavailable arm & dual-set (u, v) verification
    pt_arms = pt.get("arms", {})
    js_arms = js.get("arms", {})
    if set(pt_arms.keys()) != set(EXECUTED_ARMS) or set(js_arms.keys()) != (set(EXECUTED_ARMS) | set(UNAVAIL_ARMS)):
        raise RuntimeError(f"ERR_ARMS_SET_{tid}")

    n_unavail_groups = 0
    for arm_u in UNAVAIL_ARMS:
        u_obj = js_arms[arm_u]
        if u_obj.get("execution_status") != "NOT_EXECUTED_CONTROL_UNAVAILABLE" or u_obj.get("input_2d_availability_status") != expected_shuf2d_status:
            raise RuntimeError(f"ERR_UNAVAIL_STATUS_{tid}_{arm_u}")
        sets_u = u_obj.get("sets")
        if not isinstance(sets_u, dict) or set(sets_u.keys()) != {"u", "v"}:
            raise RuntimeError(f"ERR_UNAVAIL_MISSING_UV_SET_{tid}_{arm_u}")
        for sk in ("u", "v"):
            if not isinstance(sets_u[sk], dict) or sets_u[sk].get("status") != "NOT_EXECUTED_CONTROL_UNAVAILABLE":
                raise RuntimeError(f"ERR_UNAVAIL_SET_STATUS_{tid}_{arm_u}_{sk}")
            n_unavail_groups += 1

    # 3. Full 40-slot geometry & full-precision selection recomputation + seed/u-vs-v RNG + wrapper bounds (§246.2!)
    exp_seed_u = g3.seed_for(t_idx_1based, "u")
    exp_seed_v = g3.seed_for(t_idx_1based, "v")
    assert exp_seed_u != exp_seed_v

    n_exec_groups = 0
    n_exec_slots = 0
    per_arm_summary: Dict[str, Any] = {}
    rng_by_set: Dict[str, List[str]] = {"u": [], "v": []}
    pre_rng_by_set: Dict[str, List[Tuple[str, str]]] = {"u": [], "v": []}

    for arm_k in EXECUTED_ARMS:
        a_obj = js_arms[arm_k]
        if a_obj.get("execution_status") != "EXECUTED":
            raise RuntimeError(f"ERR_EXEC_STATUS_{tid}_{arm_k}")
        if set(pt_arms[arm_k].keys()) != {"u", "v"} or set(a_obj.get("sets", {}).keys()) != {"u", "v"}:
            raise RuntimeError(f"ERR_EXEC_UV_KEYS_{tid}_{arm_k}")
        per_arm_summary[arm_k] = {}
        for sk in ("u", "v"):
            t_c = pt_arms[arm_k][sk]
            js_s = a_obj["sets"][sk]
            exp_sd = exp_seed_u if sk == "u" else exp_seed_v
            if int(js_s.get("seed", -1)) != exp_sd:
                raise RuntimeError(f"ERR_SEED_FORMULA_MISMATCH_{tid}_{arm_k}_{sk}_GOT_{js_s.get('seed')}_EXP_{exp_sd}")
            if not isinstance(t_c, torch.Tensor) or t_c.dtype != torch.float32:
                raise RuntimeError(f"ERR_COORD_DTYPE_{tid}_{arm_k}_{sk}")
            if tuple(t_c.shape) != (5, expected_n_atoms, 3) or not torch.isfinite(t_c).all().item():
                raise RuntimeError(f"ERR_COORD_SHAPE_OR_NONFINITE_{tid}_{arm_k}_{sk}")
            if sha256_tensor(t_c) != js_s.get("coords_sha256"):
                raise RuntimeError(f"ERR_GROUP_SHA_{tid}_{arm_k}_{sk}")
            if [sha256_tensor(t_c[i]) for i in range(5)] != js_s.get("per_sample_coords_sha256"):
                raise RuntimeError(f"ERR_SAMPLE_SHA_ORDER_{tid}_{arm_k}_{sk}")

            recomputed_geoms = [g3.audit_blind_geometry_strict_v3(t_c[i].numpy(), rebuilt_topo) for i in range(5)]
            if recomputed_geoms != js_s.get("geometry"):
                raise RuntimeError(f"ERR_RECOMPUTED_GEOMETRY_MISMATCH_{tid}_{arm_k}_{sk}")
            conf_l = js_s.get("confidence")
            if not isinstance(conf_l, list) or len(conf_l) != 5:
                raise RuntimeError(f"ERR_CONF_LEN_{tid}_{arm_k}_{sk}")
            recomputed_sel = g3.select_blind_top1_strict_v3(conf_l, recomputed_geoms, executed=True, expected_n_samples=5)
            if recomputed_sel != js_s.get("blind_selection"):
                raise RuntimeError(f"ERR_RECOMPUTED_SELECTION_MISMATCH_{tid}_{arm_k}_{sk}")

            rng_by_set[sk].append(str(js_s.get("step_rng_trace_sha256", "")))
            pre_rng_by_set[sk].append((str(js_s.get("pre_cpu_rng_sha256", "")), str(js_s.get("pre_cuda_rng_sha256", ""))))

            if arm_k.endswith("_Seq2D"):
                wa = js_s.get("wrapper_audit", {})
                if int(wa.get("n_pairs", -1)) != expected_n_pairs or float(wa.get("non_constrained_max_disp_A", -1.0)) != 0.0:
                    raise RuntimeError(f"ERR_WRAPPER_META_{tid}_{arm_k}_{sk}")
                if expected_n_pairs == 0:
                    if int(wa.get("active_steps", -1)) != 0 or int(wa.get("changed_steps", -1)) != 0 or float(wa.get("overall_max_atom_cum_disp_A", -1.0)) != 0.0:
                        raise RuntimeError(f"ERR_EMPTY_PLAN_NONZERO_ACTIVITY_{tid}_{arm_k}_{sk}")
                    _check_num_den(wa.get("pre_cap_clipped_sample_steps_num_den"), 0, f"{tid}_{arm_k}_{sk}_pre_s")
                    _check_num_den(wa.get("pre_cap_clipped_atom_events_num_den"), 0, f"{tid}_{arm_k}_{sk}_pre_a")
                    _check_num_den(wa.get("near_cap_realized_sample_steps_num_den"), 0, f"{tid}_{arm_k}_{sk}_near_s")
                    _check_num_den(wa.get("near_cap_realized_atom_events_num_den"), 0, f"{tid}_{arm_k}_{sk}_near_a")
                    off_s = js_arms[arm_k.replace("_Seq2D", "_OFF")]["sets"][sk]
                    if (
                        js_s["coords_sha256"] != off_s["coords_sha256"]
                        or js_s["step_trace_sha256"] != off_s["step_trace_sha256"]
                        or js_s["confidence_tensor_shas"] != off_s["confidence_tensor_shas"]
                        or js_s["confidence"] != off_s["confidence"]
                        or js_s["blind_selection"] != off_s["blind_selection"]
                    ):
                        raise RuntimeError(f"ERR_EMPTY_PLAN_DIVERGED_FROM_OFF_{tid}_{arm_k}_{sk}")
                else:
                    exp_atom_events = 70 * 5 * (2 * expected_n_pairs)
                    if int(wa.get("active_steps", -1)) != 70 or int(wa.get("n_active_steps_observed", -1)) != 70:
                        raise RuntimeError(f"ERR_ACTIVE_STEPS_{tid}_{arm_k}_{sk}")
                    sd_zp = wa.get("per_sample_strict_drop_and_zero_plateau")
                    if not (isinstance(sd_zp, list) and len(sd_zp) == 2 and all(type(x) is int and x >= 0 for x in sd_zp) and (sd_zp[0] + sd_zp[1]) == 350):
                        raise RuntimeError(f"ERR_ACTIVE_SAMPLE_STEPS_SUM_{tid}_{arm_k}_{sk}")
                    _check_num_den(wa.get("pre_cap_clipped_sample_steps_num_den"), 350, f"{tid}_{arm_k}_{sk}_pre_s")
                    _check_num_den(wa.get("pre_cap_clipped_atom_events_num_den"), exp_atom_events, f"{tid}_{arm_k}_{sk}_pre_a")
                    _check_num_den(wa.get("near_cap_realized_sample_steps_num_den"), 350, f"{tid}_{arm_k}_{sk}_near_s")
                    _check_num_den(wa.get("near_cap_realized_atom_events_num_den"), exp_atom_events, f"{tid}_{arm_k}_{sk}_near_a")

            n_exec_groups += 1
            n_exec_slots += 5
            per_arm_summary[arm_k][sk] = {
                "status": recomputed_sel["errata_v12_pre_eval_status"],
                "n_feasible_of_5": recomputed_sel["n_feasible_of_5"],
                "feasible_top1_idx": recomputed_sel["feasible_top1_idx"],
                "raw_unconstrained_top1_idx": recomputed_sel["raw_unconstrained_top1_idx"],
                "min_cl15": min(g["clashes_lt15"] for g in recomputed_geoms),
                "min_breaks_all": min(g["breaks_all_ccd_gt22"] for g in recomputed_geoms),
                "min_chiral_flips": min(g["chiral_flips_prot"] + g["chiral_flips_rna"] for g in recomputed_geoms),
                "min_ring_piercings": min(g["ring_piercings"] for g in recomputed_geoms),
            }

    # Verify within-set RNG identity across all 4 executed arms AND distinct u vs v RNG streams (§246.2!)
    for sk in ("u", "v"):
        if len(set(rng_by_set[sk])) != 1 or len(rng_by_set[sk][0]) != 64:
            raise RuntimeError(f"ERR_WITHIN_SET_RNG_MISMATCH_{tid}_{sk}")
        if len(set(pre_rng_by_set[sk])) != 1:
            raise RuntimeError(f"ERR_WITHIN_SET_PRE_RNG_MISMATCH_{tid}_{sk}")
    if rng_by_set["u"][0] == rng_by_set["v"][0]:
        raise RuntimeError(f"ERR_U_AND_V_STEP_RNG_IDENTICAL_{tid}")

    if expected_m1_status == "RAW_ZERO_HITS":
        for col in ("OFF", "Seq2D"):
            for sk in ("u", "v"):
                s0 = js_arms[f"M0_{col}"]["sets"][sk]
                s1 = js_arms[f"M1_{col}"]["sets"][sk]
                if (
                    s1["coords_sha256"] != s0["coords_sha256"]
                    or s1["step_trace_sha256"] != s0["step_trace_sha256"]
                    or s1["confidence_tensor_shas"] != s0["confidence_tensor_shas"]
                    or s1["confidence"] != s0["confidence"]
                    or s1["blind_selection"] != s0["blind_selection"]
                ):
                    raise RuntimeError(f"ERR_RAW_ZERO_HITS_M1_M0_DRIFT_{tid}_{col}_{sk}")

    pilot_match: Optional[Dict[str, bool]] = None
    if pilot_t09_off_sha is not None and pilot_t09_seq2d_sha is not None:
        if js_arms["M0_OFF"]["sets"]["u"]["coords_sha256"] != pilot_t09_off_sha or js_arms["M0_Seq2D"]["sets"]["u"]["coords_sha256"] != pilot_t09_seq2d_sha:
            raise RuntimeError(f"ERR_T09_BATCH_VS_PILOT_DRIFT_{tid}")
        pilot_match = {"m0_off_u_bit_identical_to_pilot": True, "m0_seq2d_u_bit_identical_to_pilot": True}

    return {
        "opaque_target_id": tid,
        "topology_sha256_5way_verified": rebuilt_sha,
        "u_vs_v_seeds_and_rng_distinct": True,
        "n_executed_groups": n_exec_groups,
        "n_executed_slots": n_exec_slots,
        "n_unavailable_groups": n_unavail_groups,
        "n_unavailable_slots": n_unavail_groups * 5,
        "pilot_match": pilot_match,
        "arms_blind_summary": per_arm_summary,
    }


def run_self_test(g3: Any, scratch_parent: Path) -> Dict[str, Any]:
    """Tests positive control + §244.3 injections 1-3 + §246.2 injections 4-6 (u==v RNG, bad seed, near_cap bounds)."""
    tmp = Path(tempfile.mkdtemp(prefix=".aud3b_v2_st_", dir=str(scratch_parent)))
    try:
        sd = {"name": "st", "sequences": [{"proteinChain": {"sequence": "AP", "count": 1}}, {"rnaSequence": {"sequence": "AC", "count": 1}}]}
        fd, aa, _ = g3.SampleDictToFeatures(sd, extract_features_for_tfg=False).get_feature_dict()
        topo = g3.build_ccd_topology_descriptor_v3(aa, fd)
        tid = "T01"
        n_at = topo["n_atoms"]
        t_sha = topo["topology_sha256"]
        base_xyz = fd["ref_pos"].numpy().astype(np.float32)

        def _make_target(rng_v: str = "2" * 64, seed_v: Optional[int] = None, near_s: Optional[List[int]] = None):
            arms_pt: Dict[str, Any] = {}
            arms_js: Dict[str, Any] = {}
            for ak in EXECUTED_ARMS:
                arms_pt[ak] = {}
                arms_js[ak] = {"execution_status": "EXECUTED", "input_2d_availability_status": "2D_OFF" if ak.endswith("OFF") else "2D_UNAVAILABLE_NO_VALID_2D", "sets": {}}
                for sk in ("u", "v"):
                    coords = torch.stack([torch.from_numpy(base_xyz + float(i * 0.01)) for i in range(5)], dim=0).float()
                    arms_pt[ak][sk] = coords
                    geoms = [g3.audit_blind_geometry_strict_v3(coords[i].numpy(), topo) for i in range(5)]
                    confs = [{"ranking_score": 0.5 + 0.05 * i} for i in range(5)]
                    sel = g3.select_blind_top1_strict_v3(confs, geoms, executed=True, expected_n_samples=5)
                    wa: Dict[str, Any] = {"wrapped": False}
                    if ak.endswith("_Seq2D"):
                        wa = {
                            "wrapped": True, "n_pairs": 0, "active_steps": 0, "changed_steps": 0,
                            "non_constrained_max_disp_A": 0.0, "overall_max_atom_cum_disp_A": 0.0,
                            "pre_cap_clipped_sample_steps_num_den": [0, 0],
                            "pre_cap_clipped_atom_events_num_den": [0, 0],
                            "near_cap_realized_sample_steps_num_den": [0, 0] if near_s is None else list(near_s),
                            "near_cap_realized_atom_events_num_den": [0, 0],
                        }
                    arms_js[ak]["sets"][sk] = {
                        "seed": g3.seed_for(1, "u") if sk == "u" else (g3.seed_for(1, "v") if seed_v is None else seed_v),
                        "coords_sha256": sha256_tensor(coords),
                        "per_sample_coords_sha256": [sha256_tensor(coords[i]) for i in range(5)],
                        "step_trace_sha256": "3" * 64,
                        "step_rng_trace_sha256": "1" * 64 if sk == "u" else rng_v,
                        "pre_cpu_rng_sha256": "a" * 64 if sk == "u" else "b" * 64,
                        "pre_cuda_rng_sha256": "c" * 64 if sk == "u" else "d" * 64,
                        "confidence_tensor_shas": {"plddt_logits_sha256": "4" * 64},
                        "confidence": confs, "geometry": geoms, "blind_selection": sel, "wrapper_audit": wa,
                    }
            for ak in UNAVAIL_ARMS:
                arms_js[ak] = {
                    "execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE",
                    "input_2d_availability_status": "2D_UNAVAILABLE_NO_VALID_2D",
                    "sets": {"u": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}, "v": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}},
                }
            pt_p = {
                "opaque_target_id": tid, "n_atoms": n_at, "topology_sha256": t_sha,
                "is_prot_atom": fd["is_protein"].bool(), "is_rna_atom": fd["is_rna"].bool(),
                "asym_id": fd["asym_id"], "residue_index": fd["residue_index"], "atom_to_token_idx": fd["atom_to_token_idx"],
                "atom_names": [str(x).strip() for x in aa.atom_name], "res_names": [str(x).strip() for x in aa.res_name],
                "res_ids": [int(x) for x in aa.res_id], "ccd_bonds_array": aa.bonds.as_array().tolist(), "arms": arms_pt,
            }
            js_p = {
                "opaque_target_id": tid, "n_atoms": n_at, "topology_summary": g3.topology_public_summary(topo),
                "m1_search_status": "RAW_ZERO_HITS", "seq2d_availability_status": "2D_UNAVAILABLE_NO_VALID_2D",
                "shuffled2d_availability_status": "2D_UNAVAILABLE_NO_VALID_2D", "n_c1_pairs": 0, "arms": arms_js,
            }
            return pt_p, js_p

        def _stage_and_audit(sub: str, pt_p: Any, js_p: Any) -> Dict[str, Any]:
            d = tmp / sub
            g3.stage_and_publish_target_atomically(d / tid, tid, pt_p, copy.deepcopy(js_p), expected_n_atoms=n_at, expected_topology_sha256=t_sha)
            m = g3.verify_and_admit_committed_target(d, tid, expected_n_atoms=n_at, expected_topology_sha256=t_sha)
            return audit_single_blind_target_v2(
                g3, t_idx_1based=1, tid=tid, pt_path=d / tid / f"blind_coords_{tid}.pt", js_path=d / tid / f"blind_lock_{tid}.json",
                cm_path=d / tid / f"COMMIT_{tid}.json", master_t_rec=m, expected_cpu_topo_sha=t_sha,
                expected_n_atoms=n_at, expected_m1_status="RAW_ZERO_HITS",
                expected_seq2d_status="2D_UNAVAILABLE_NO_VALID_2D", expected_shuf2d_status="2D_UNAVAILABLE_NO_VALID_2D", expected_n_pairs=0,
            )

        # Positive control
        pt0, js0 = _make_target()
        pos = _stage_and_audit("pos", pt0, js0)
        assert pos["n_executed_slots"] == 40 and pos["n_unavailable_slots"] == 20 and pos["u_vs_v_seeds_and_rng_distinct"] is True

        def _expect_err(sub: str, pt_x: Any, js_x: Any, needle: str) -> bool:
            try:
                _stage_and_audit(sub, pt_x, js_x)
                return False
            except RuntimeError as e:
                return needle in str(e)

        pt1, js1 = _make_target(); pt1["topology_sha256"] = "f" * 64
        pt2, js2 = _make_target(); js2["arms"]["M0_OFF"]["sets"]["u"]["geometry"][0]["clashes_lt15"] += 1
        pt3, js3 = _make_target(); del js3["arms"]["M0_Shuffled2D"]["sets"]["v"]
        pt4, js4 = _make_target(rng_v="1" * 64)
        pt5, js5 = _make_target(seed_v=g3.seed_for(1, "u"))
        pt6, js6 = _make_target(near_s=[1, 0])

        c1 = _expect_err("i1", pt1, js1, "ERR_5WAY_TOPOLOGY_SHA_MISMATCH")
        c2 = _expect_err("i2", pt2, js2, "ERR_RECOMPUTED_GEOMETRY_MISMATCH")
        c3 = _expect_err("i3", pt3, js3, "ERR_UNAVAIL_MISSING_UV_SET")
        c4 = _expect_err("i4", pt4, js4, "ERR_U_AND_V_STEP_RNG_IDENTICAL")
        c5 = _expect_err("i5", pt5, js5, "ERR_SEED_FORMULA_MISMATCH")
        c6 = _expect_err("i6", pt6, js6, "ERR_NUM_DEN_BOUNDS")
        assert all((c1, c2, c3, c4, c5, c6))

        return {
            "schema": "phase5_card5_gate3b_blind_lock_auditor_selftest_v2",
            "positive_control_pass": True,
            "inj1_pt_topology_tamper_caught": c1,
            "inj2_geom_clash_tamper_caught": c2,
            "inj3_unavail_missing_v_set_caught": c3,
            "inj4_u_eq_v_rng_caught": c4,
            "inj5_bad_seed_formula_caught": c5,
            "inj6_num_gt_den_bounds_caught": c6,
            "ALL_SELFTESTS_V2_PASS": True,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_audit_real(g3: Any, blind_dir: Path) -> Dict[str, Any]:
    assert sha256_file(PINNED_CPU_V3_JSON) == PINNED_CPU_V3_SHA
    assert sha256_file(PINNED_PILOT_V2_JSON) == PINNED_PILOT_V2_SHA
    assert sha256_file(PINNED_PILOT_V3_JSON) == PINNED_PILOT_V3_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_6ARM_PATH) == PINNED_6ARM_SHA

    cpu_v3 = json_loads_strict(PINNED_CPU_V3_JSON.read_text(encoding="utf-8"))
    pilot_v2 = json_loads_strict(PINNED_PILOT_V2_JSON.read_text(encoding="utf-8"))
    pilot_v3 = json_loads_strict(PINNED_PILOT_V3_JSON.read_text(encoding="utf-8"))
    rna_idx = json_loads_strict(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    six_idx = json_loads_strict(PINNED_6ARM_PATH.read_text(encoding="utf-8"))

    master_p = blind_dir / "gate3_c5_1_blind_lock_v3_nobody.json"
    assert master_p.is_file()
    master_sha = sha256_file(master_p)
    master = json_loads_strict(master_p.read_text(encoding="utf-8"))

    # Master-level invariants (§246.2!)
    assert master.get("evaluation_state") == "NOT_YET_EXECUTED"
    assert master.get("localrel_included_in_3b") is False
    assert master.get("contains_source_pdb_ids_or_dates") is False
    assert master.get("base_ckpt_sha256") == PINNED_BASE_CKPT_SHA
    assert master.get("locked_mu_2d") == 0.1
    assert master.get("planned_total_slots") == 720
    assert master.get("expected_msa_cutoff") == 16384

    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}
    six_by_tid = {t["opaque_target_id"]: t for t in six_idx["targets"]}
    topo_digests = cpu_v3["topology_guards_v3"]["real12_topology_digests"]

    expected_tids = [f"T{i:02d}" for i in range(1, 13)]
    assert sorted(master["targets"].keys()) == expected_tids

    tot_exec_groups = tot_exec_slots = tot_unavail_groups = tot_unavail_slots = 0
    per_target_out: Dict[str, Any] = {}
    status_counts: Dict[str, int] = {}

    for t_idx, tid in enumerate(expected_tids, start=1):
        rrec, srec, tdig = rna_by_tid[tid], six_by_tid[tid], topo_digests[tid]
        tdir = blind_dir / tid
        res = audit_single_blind_target_v2(
            g3, t_idx_1based=t_idx, tid=tid,
            pt_path=tdir / f"blind_coords_{tid}.pt", js_path=tdir / f"blind_lock_{tid}.json",
            cm_path=tdir / f"COMMIT_{tid}.json", master_t_rec=master["targets"][tid],
            expected_cpu_topo_sha=tdig["topology_sha256"], expected_n_atoms=int(tdig["n_atoms"]),
            expected_m1_status=rrec["nhmmer_accounting"]["search_status"],
            expected_seq2d_status=rrec["expected_2d_bundle"]["seq2d_arm_status"],
            expected_shuf2d_status=rrec["expected_2d_bundle"]["shuffled2d_arm_status"],
            expected_n_pairs=int(srec["c1_restraint_plan"]["n_pairs_total"]),
            pilot_t09_off_sha=pilot_v3["off_vs_mu0_coords_sha256"] if tid == "T09" else None,
            pilot_t09_seq2d_sha=pilot_v3["mu01_coords_sha256"] if tid == "T09" else None,
        )
        per_target_out[tid] = res
        tot_exec_groups += res["n_executed_groups"]
        tot_exec_slots += res["n_executed_slots"]
        tot_unavail_groups += res["n_unavailable_groups"]
        tot_unavail_slots += res["n_unavailable_slots"]
        for ak in EXECUTED_ARMS:
            for sk in ("u", "v"):
                st = res["arms_blind_summary"][ak][sk]["status"]
                status_counts[st] = status_counts.get(st, 0) + 1

    assert tot_exec_groups == 96 and tot_exec_slots == 480
    assert tot_unavail_groups == 48 and tot_unavail_slots == 240
    assert int(master["executed_slots"]) == tot_exec_slots and int(master["unavailable_control_slots"]) == tot_unavail_slots

    return {
        "schema": "phase5_card5_gate3b_independent_blind_lock_audit_v2",
        "evaluation_state": "NOT_YET_EXECUTED",
        "master_blind_lock_sha256": master_sha,
        "cpu_v3_topology_anchor_sha256": PINNED_CPU_V3_SHA,
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "locked_mu_2d": 0.1,
        "n_targets_verified": 12,
        "counted_executed_groups": tot_exec_groups,
        "counted_executed_slots": tot_exec_slots,
        "counted_unavailable_groups": tot_unavail_groups,
        "counted_unavailable_slots": tot_unavail_slots,
        "counted_total_planned_slots": tot_exec_slots + tot_unavail_slots,
        "executed_group_blind_selection_status_counts": dict(sorted(status_counts.items())),
        "t09_batch_vs_pilot_bit_identical": per_target_out["T09"]["pilot_match"],
        "per_target_audit": per_target_out,
        "ALL_GATE3B_BLIND_LOCK_AUDITS_V2_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "audit_real"), required=True)
    ap.add_argument("--blind_dir", default="")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    g3 = load_g3_v3_module()
    if args.mode == "self_test":
        rep = run_self_test(g3, out_dir)
        out_p = out_dir / "gate3b_blind_auditor_selftest_v2_nobody.json"
        sha = write_json_strict_atomic(out_p, rep)
        print(f"GATE3B_BLIND_AUDITOR_SELFTEST_V2_OK sha256={sha}")
    else:
        assert args.blind_dir
        rep = run_audit_real(g3, Path(args.blind_dir))
        out_p = out_dir / "gate3b_independent_blind_lock_audit_v2_nobody.json"
        sha = write_json_strict_atomic(out_p, rep)
        print(f"GATE3B_INDEPENDENT_BLIND_AUDIT_V2_OK sha256={sha}")


if __name__ == "__main__":
    main()
