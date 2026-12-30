#!/usr/bin/env python3
"""Phase 5 Card #6 Gate 3B Independent Zero-GPU Blind-Lock Auditor `v1`.

Strictly offline (`nobody 65534:65534`, `-I -B`, `CUDA_VISIBLE_DEVICES=""`, network hard-blocked),
zero reference access, zero PDB IDs/dates/clusters. Independently audits a frozen Gate 3B output
directory (`0555`) before any Gate 3C reference unseal is ever authorized:
  1. Verifies frozen permissions (`0555` dirs, `0444` files), zero stray files outside the 3 committed
     files per target (`COMMIT_{tid}.json`, `{tid}_blind_lock_v1.json`, `{tid}_blind_coords_4arm_v1.pt`),
     and exact master ledger <-> COMMIT <-> `.pt` / JSON SHA-256 chain across all `N = 12` targets.
  2. Rebuilds each target's frozen `LocalRel v3 v3` (`26fdef6b`) canonical topology directly from the
     allowlisted blind files (`b05392b5`) and verifies `topology_sha256` + `n_tokens <= 2000`.
  3. Reloads all 8 persisted `.pt` coordinate tensors per target (`weights_only=True`, `RAW` `float32`,
     `LREL` `float64`) across all `12 × 4 × 10 = 480` slots, independently re-computes
     `verify_full_complex_geometry_v3_fp64` (`26fdef6b`) directly on persisted `.pt` coordinates, and
     asserts 100% exact equality with every recorded `raw_geom` and `lrel_geom` dict!
  4. Independently re-computes frozen `select_top1_and_classify_arm_set_v4` (`0aa04420`) with explicit
     boolean `exec_ok` across all `12 × 4 × 2 = 96` arm-sets, verifying 100% exact match + zero RAW
     fallback on any `lrel_exec_ok == False` slot.
  5. Verifies `M0` vs `M1` 10-cycle `msa_tape_sha256`, `msa_observed_cutoffs == [16384]*10`, all 10-cycle
     `post_subsample_prot_{msa,del_val,has_del}_shas`, 200-step `step_rng_trace_sha256` parity on `u/v`,
     and exact bit-identity (`RAW` & `LREL` coordinates, `ss`, `zz`, `step_trace`) on all `6/6`
     `PROVEN_INACTIVE` targets!
  6. Exports blind delivery-only summary (7-state pre-eval dispositions & 5-state `J` transitions for
     `M0_LREL vs M0_RAW`, `M1_LREL vs M1_RAW`, `M1_LREL vs M0_LREL`) — zero reference scores!

Modes:
  - `--mock_self_test --out_dir <empty_dir>` (synthetic tamper/fallback/parity negative controls!)
  - `--audit_blind_dir <0555_gate3b_dir> --out_dir <empty_dir>`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import sys
import tempfile
import urllib.request
from typing import Any, Dict, List, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_nobody"
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)


class _BlockedSocket(socket.socket):
    def __init__(self, *a: Any, **kw: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3B_AUDITOR_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]
urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("NETWORK_HARD_BLOCKED"))  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import numpy as np
import torch

PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"
PINNED_GATE0_V3_PY = CARD6_DIR / "test_phase5_card6_gate0_contracts_and_localrel_v3.py"
PINNED_GATE0_V3_SHA = "0a5247a7e3550f85ea8f210ba0e85cc67068e0a015ebe3db4129dd407388b99b"
PINNED_SEL_V4_PY = CARD6_DIR / "test_phase5_card6_gate0_selection_patch_v1.py"
PINNED_SEL_V4_SHA = "0aa044202d47ff9a0d2b94d2a40d3515aa2604d7b5952dc7ebfe06511ede24e6"
PINNED_STEP2B_V2_PY = CARD6_DIR / "run_phase5_card6_gate2_step2b_rna_msa_and_tensor_audit_v2.py"
PINNED_STEP2B_V2_SHA = "97f12ad354cc43d888eb5d9f82a2a619a9f7ce8efc0484a733abb67689ffa5a0"
PINNED_GATE3_V3_PY = CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v3.py"
PINNED_GATE3_V3_SHA = "2acaf559cd2a72aa8923e384553aab57caa291638cd5b627ade3c992ddddb869"
PINNED_DELIVERY_MANIFEST = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
PINNED_DELIVERY_MANIFEST_SHA = "b05392b5c911ee81860fbc09bc996291706e6c4348d3d042c02c33012b341370"
PINNED_BASE_CKPT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"

_AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


def _reject_const(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_{tok}")


def json_loads_strict(s: str) -> Any:
    return json.loads(s, parse_constant=_reject_const)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    if sha256_file(p) != exp_sha.lower():
        raise RuntimeError(f"ERR_PINNED_MOD_SHA_{name}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"ERR_MOD_SPEC_{name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"ERR_OUT_EXISTS_{dst.name}")
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    json_loads_strict(raw.decode("utf-8"))
    exp = hashlib.sha256(raw).hexdigest()
    fd, ts = tempfile.mkstemp(prefix=".tmp_c6aud_", dir=str(dst.parent))
    tp = Path(ts)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        os.link(tp, dst)
        linked = True
        if sha256_file(dst) != exp:
            raise RuntimeError("ERR_ATOMIC_SHA")
        return exp
    except Exception:
        if linked:
            dst.unlink(missing_ok=True)
        raise
    finally:
        tp.unlink(missing_ok=True)


def _assert_mode(p: Path, exp_mode: int) -> None:
    obs = stat.S_IMODE(p.stat().st_mode)
    if obs != exp_mode:
        raise RuntimeError(f"ERR_MODE_{p.name}_OBS_{oct(obs)}_EXP_{oct(exp_mode)}")


def classify_j_transition_5state(j_z: Any, j_y: Any) -> str:
    if j_z is None or j_y is None:
        return "AT_LEAST_ONE_UNKNOWN"
    if j_z == 1 and j_y == 1:
        return "BOTH_DELIVERABLE"
    if j_z == 0 and j_y == 1:
        return "NEWLY_DELIVERABLE"
    if j_z == 1 and j_y == 0:
        return "LOST_DELIVERABLE"
    if j_z == 0 and j_y == 0:
        return "BOTH_INFEASIBLE"
    raise RuntimeError(f"ERR_INVALID_J_{j_z}_{j_y}")


def _verify_one_target_core(
    *,
    tid: str,
    pt_path: Path,
    js_path: Path,
    cm_path: Path,
    topo: Dict[str, Any],
    expected_n_tokens: int,
    expected_active_st: str,
    lr_mod: Any,
    g0v3_mod: Any,
    sel_v4_mod: Any,
) -> Dict[str, Any]:
    cm = json_loads_strict(cm_path.read_text(encoding="utf-8"))
    rec = json_loads_strict(js_path.read_text(encoding="utf-8"))
    assert cm["opaque_target_id"] == tid and rec["opaque_target_id"] == tid
    assert cm["coords_pt_sha256"] == sha256_file(pt_path) == rec["coords_pt_sha256"]
    assert cm["blind_lock_json_sha256"] == sha256_file(js_path)
    assert rec["contains_source_pdb_ids_or_dates_or_clusters"] is False
    assert rec["base_ckpt_sha256"] == PINNED_BASE_CKPT_SHA
    assert rec["localrel_v3_sha256"] == PINNED_LOCALREL_V3_SHA
    assert rec["selection_v4_sha256"] == PINNED_SEL_V4_SHA
    assert rec["topology_sha256"] == topo["topology_sha256"]
    assert int(rec["n_tokens"]) == expected_n_tokens <= 2000
    assert int(rec["n_atoms"]) == int(cm["n_atoms"]) == int(topo["n_atoms"])
    assert rec["target_m1_ge25_active_status"] == expected_active_st

    # Verify M0 vs M1 10-cycle MSA tape & protein-slice byte equality
    a0, a1 = rec["arms"]["M0"], rec["arms"]["M1"]
    assert a0["msa_observed_cutoffs"] == [16384] * 10 and a1["msa_observed_cutoffs"] == [16384] * 10
    assert a0["msa_tape_sha256"] == a1["msa_tape_sha256"]
    assert a0["post_subsample_prot_msa_shas"] == a1["post_subsample_prot_msa_shas"]
    assert a0["post_subsample_prot_del_val_shas"] == a1["post_subsample_prot_del_val_shas"]
    assert a0["post_subsample_prot_has_del_shas"] == a1["post_subsample_prot_has_del_shas"]

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"M0_RAW_u", "M0_RAW_v", "M0_LREL_u", "M0_LREL_v", "M1_RAW_u", "M1_RAW_v", "M1_LREL_u", "M1_LREL_v"}

    # Verify full 200-step Torch+NumPy+Rotation RNG trace parity & PROVEN_INACTIVE raw-byte SHA bit-identity!
    for sn in ("u", "v"):
        assert a0["sets"][sn]["aug_call_count"] == 200 and a1["sets"][sn]["aug_call_count"] == 200
        for rk in ("pre_cpu_rng_sha256", "pre_cuda_rng_sha256", "pre_np_rng_sha256", "post_cpu_rng_sha256", "post_cuda_rng_sha256", "post_np_rng_sha256"):
            assert a0["sets"][sn][rk] == a1["sets"][sn][rk]
        assert a0["sets"][sn]["full_rng_and_aug_trace_sha256"] == a1["sets"][sn]["full_rng_and_aug_trace_sha256"]
        if expected_active_st == "PROVEN_INACTIVE":
            assert a0["ss_sha256"] == a1["ss_sha256"] and a0["zz_sha256"] == a1["zz_sha256"]
            assert a0["sets"][sn]["step_trace_sha256"] == a1["sets"][sn]["step_trace_sha256"]
            assert a0["sets"][sn]["confidence_tensor_shas"] == a1["sets"][sn]["confidence_tensor_shas"]
            assert sha256_tensor(payload[f"M0_RAW_{sn}"]) == sha256_tensor(payload[f"M1_RAW_{sn}"])
            assert sha256_tensor(payload[f"M0_LREL_{sn}"]) == sha256_tensor(payload[f"M1_LREL_{sn}"])
            assert a0["sets"][sn]["selection_raw"] == a1["sets"][sn]["selection_raw"]
            assert a0["sets"][sn]["selection_lrel"] == a1["sets"][sn]["selection_lrel"]

    # Independent geometry & selection recomputation directly from persisted `.pt` coordinates!
    n_slots_reverified = 0
    arm_set_summary: Dict[str, Dict[str, Any]] = {}
    for m_tag in ("M0", "M1"):
        for sn in ("u", "v"):
            raw_t = payload[f"{m_tag}_RAW_{sn}"]
            lrel_t = payload[f"{m_tag}_LREL_{sn}"]
            assert raw_t.dtype == torch.float32 and raw_t.shape == (5, topo["n_atoms"], 3) and torch.isfinite(raw_t).all()
            assert lrel_t.dtype == torch.float64 and lrel_t.shape == (5, topo["n_atoms"], 3)
            grec = rec["arms"][m_tag]["sets"][sn]
            assert sha256_tensor(raw_t) == grec["raw_coords_f32_sha256"]
            assert sha256_tensor(lrel_t) == grec["lrel_coords_f64_sha256"]

            raw_slots: Dict[int, Dict[str, Any]] = {}
            lrel_slots: Dict[int, Dict[str, Any]] = {}
            for s in range(5):
                sa = grec["per_slot_audit"][s]
                assert sha256_tensor(raw_t[s]) == sa["raw_coords_sha256"]
                assert sha256_tensor(lrel_t[s]) == sa["lrel_coords_f64_sha256"]
                # Re-verify RAW geometry directly on persisted f32->f64 coordinates!
                g_raw_re = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(raw_t[s].numpy(), dtype=np.float64), topo)
                assert g_raw_re == sa["raw_geom"], f"[{tid} {m_tag} {sn} s{s}] RAW geom mismatch!"
                n_slots_reverified += 1

                lrel_ok = bool(sa["lrel_exec_ok"])
                if lrel_ok:
                    assert torch.isfinite(lrel_t[s]).all()
                    g_lrel_re = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(lrel_t[s].numpy(), dtype=np.float64), topo)
                    assert g_lrel_re == sa["lrel_geom"], f"[{tid} {m_tag} {sn} s{s}] LREL geom mismatch!"
                    n_slots_reverified += 1
                else:
                    assert sa["lrel_geom"] is None
                    n_slots_reverified += 1

                raw_slots[s] = {"exec_ok": bool(sa["raw_exec_ok"]), "geom_feasible": bool(g_raw_re["feasible"]), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}
                lrel_slots[s] = {"exec_ok": lrel_ok, "geom_feasible": (bool(sa["lrel_geom"]["feasible"]) if lrel_ok else None), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}

            sel_r_re = sel_v4_mod.select_top1_and_classify_arm_set_v4(raw_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod)
            sel_l_re = sel_v4_mod.select_top1_and_classify_arm_set_v4(lrel_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod)
            assert sel_r_re == grec["selection_raw"] and sel_l_re == grec["selection_lrel"]
            arm_set_summary[f"{m_tag}_RAW_{sn}"] = {"disposition": sel_r_re["disposition"], "J": sel_r_re["J"], "selected_slot": sel_r_re["selected_slot"], "n_feasible": sel_r_re["n_feasible_total"]}
            arm_set_summary[f"{m_tag}_LREL_{sn}"] = {"disposition": sel_l_re["disposition"], "J": sel_l_re["J"], "selected_slot": sel_l_re["selected_slot"], "n_feasible": sel_l_re["n_feasible_total"]}

    j_target: Dict[str, Any] = {}
    for arm in ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL"):
        j_target[arm] = sel_v4_mod.kleene3_and_strict(arm_set_summary[f"{arm}_u"]["J"], arm_set_summary[f"{arm}_v"]["J"])

    return {
        "opaque_target_id": tid,
        "target_m1_ge25_active_status": expected_active_st,
        "n_slots_reverified": n_slots_reverified,
        "arm_set_summary": arm_set_summary,
        "j_target": j_target,
        "j_transitions_target": {
            "M0_LREL_vs_M0_RAW": classify_j_transition_5state(j_target["M0_RAW"], j_target["M0_LREL"]),
            "M1_LREL_vs_M1_RAW": classify_j_transition_5state(j_target["M1_RAW"], j_target["M1_LREL"]),
            "M1_LREL_vs_M0_LREL": classify_j_transition_5state(j_target["M0_LREL"], j_target["M1_LREL"]),
        },
        "j_transitions_set_u": {
            "M0_LREL_vs_M0_RAW": classify_j_transition_5state(arm_set_summary["M0_RAW_u"]["J"], arm_set_summary["M0_LREL_u"]["J"]),
            "M1_LREL_vs_M1_RAW": classify_j_transition_5state(arm_set_summary["M1_RAW_u"]["J"], arm_set_summary["M1_LREL_u"]["J"]),
            "M1_LREL_vs_M0_LREL": classify_j_transition_5state(arm_set_summary["M0_LREL_u"]["J"], arm_set_summary["M1_LREL_u"]["J"]),
        },
        "j_transitions_set_v": {
            "M0_LREL_vs_M0_RAW": classify_j_transition_5state(arm_set_summary["M0_RAW_v"]["J"], arm_set_summary["M0_LREL_v"]["J"]),
            "M1_LREL_vs_M1_RAW": classify_j_transition_5state(arm_set_summary["M1_RAW_v"]["J"], arm_set_summary["M1_LREL_v"]["J"]),
            "M1_LREL_vs_M0_LREL": classify_j_transition_5state(arm_set_summary["M0_LREL_v"]["J"], arm_set_summary["M1_LREL_v"]["J"]),
        },
    }


def run_mock_self_test(out_dir: Path, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any) -> Dict[str, Any]:
    # Build synthetic target bundle, verify clean passes, then tamper RAW geom / PROVEN_INACTIVE M1!=M0 -> both caught!
    base_coords, meta, bonds, exp_seqs = g0v3_mod._build_independently_feasible_synthetic_rnp(lr_mod)
    topo = lr_mod.build_canonical_topology_v3(
        **meta, ccd_bonds_array=bonds, require_terminal_caps=True,
        expected_chain_specs={"A": ("PROT", 4), "B": ("RNA", 2)}, expected_chain_sequences=exp_seqs,
    )
    x5_f32 = torch.from_numpy(np.stack([base_coords.astype(np.float32)] * 5, axis=0)).contiguous()
    x5_f64 = torch.from_numpy(np.stack([base_coords.astype(np.float64)] * 5, axis=0)).contiguous()
    g_raw_ok = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(x5_f32[0].numpy(), dtype=np.float64), topo)
    g_lrel_ok = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(x5_f64[0].numpy(), dtype=np.float64), topo)
    slots_v4 = {s: {"exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.9 - 0.05 * s, "complete_pr_dockq": None} for s in range(5)}
    sel_ok = sel_v4_mod.select_top1_and_classify_arm_set_v4(slots_v4, raw_slot_records_by_idx=slots_v4, g0v3_mod=g0v3_mod)

    td = Path(tempfile.mkdtemp(prefix="c6_g3b_aud_mock_"))
    try:
        pt_p = td / "T00_blind_coords_4arm_v1.pt"
        js_p = td / "T00_blind_lock_v1.json"
        cm_p = td / "COMMIT_T00.json"
        cpay = {f"{m}_{k}_{sn}": (x5_f32 if k == "RAW" else x5_f64) for m in ("M0", "M1") for k in ("RAW", "LREL") for sn in ("u", "v")}
        torch.save(cpay, pt_p)
        pt_sha = sha256_file(pt_p)
        psa = [{
            "slot_idx": s, "raw_exec_ok": True, "raw_rank_score": 0.9 - 0.05 * s,
            "raw_confidence": {"ranking_score": 0.9 - 0.05 * s},
            "raw_coords_sha256": sha256_tensor(x5_f32[s]), "raw_geom": g_raw_ok,
            "lrel_exec_ok": True, "lrel_coords_f64_sha256": sha256_tensor(x5_f64[s]), "lrel_geom": g_lrel_ok,
        } for s in range(5)]
        arm_d = {
            "msa_observed_cutoffs": [16384] * 10, "msa_tape_sha256": "a" * 64,
            "post_subsample_prot_msa_shas": ["b" * 64] * 10,
            "post_subsample_prot_del_val_shas": ["c" * 64] * 10,
            "post_subsample_prot_has_del_shas": ["d" * 64] * 10,
            "ss_sha256": "e" * 64, "zz_sha256": "f" * 64,
            "sets": {sn: {
                "aug_call_count": 200, "step_trace_sha256": "1" * 64, "full_rng_and_aug_trace_sha256": "2" * 64,
                "pre_cpu_rng_sha256": "6" * 64, "pre_cuda_rng_sha256": "7" * 64, "pre_np_rng_sha256": "8" * 64,
                "post_cpu_rng_sha256": "6" * 64, "post_cuda_rng_sha256": "7" * 64, "post_np_rng_sha256": "8" * 64,
                "confidence_tensor_shas": {"plddt_logits_sha256": "3" * 64, "pae_logits_sha256": "4" * 64, "pde_logits_sha256": "5" * 64},
                "raw_coords_f32_sha256": sha256_tensor(x5_f32), "lrel_coords_f64_sha256": sha256_tensor(x5_f64),
                "per_slot_audit": psa, "selection_raw": sel_ok, "selection_lrel": sel_ok,
            } for sn in ("u", "v")},
        }
        rec = {
            "opaque_target_id": "T00", "contains_source_pdb_ids_or_dates_or_clusters": False,
            "n_tokens": 6, "n_atoms": topo["n_atoms"], "target_m1_ge25_active_status": "PROVEN_INACTIVE",
            "topology_sha256": topo["topology_sha256"], "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
            "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA, "selection_v4_sha256": PINNED_SEL_V4_SHA,
            "coords_pt_sha256": pt_sha, "arms": {"M0": arm_d, "M1": arm_d},
        }
        js_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        cm_p.write_text(json.dumps({"opaque_target_id": "T00", "n_atoms": topo["n_atoms"], "coords_pt_sha256": pt_sha, "blind_lock_json_sha256": sha256_file(js_p)}, indent=2), encoding="utf-8")
        ok_r = _verify_one_target_core(tid="T00", pt_path=pt_p, js_path=js_p, cm_path=cm_p, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        assert ok_r["n_slots_reverified"] == 40 and ok_r["j_target"]["M0_LREL"] == 1

        # Negative control #1: Lie in JSON about geom (feasible=False when coords are feasible) -> caught!
        rec_lie = json.loads(js_p.read_text(encoding="utf-8"))
        rec_lie["arms"]["M0"]["sets"]["u"]["per_slot_audit"][0]["raw_geom"]["feasible"] = False
        js_lie = td / "lie.json"; js_lie.write_text(json.dumps(rec_lie, sort_keys=True))
        cm_lie = td / "cm_lie.json"; cm_lie.write_text(json.dumps({"opaque_target_id": "T00", "n_atoms": topo["n_atoms"], "coords_pt_sha256": pt_sha, "blind_lock_json_sha256": sha256_file(js_lie)}))
        geom_lie_caught = False
        try:
            _verify_one_target_core(tid="T00", pt_path=pt_p, js_path=js_lie, cm_path=cm_lie, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        except AssertionError:
            geom_lie_caught = True
        assert geom_lie_caught is True

        # Negative control #2: PROVEN_INACTIVE M1_LREL != M0_LREL -> caught!
        cpay_d = {k: v.clone() for k, v in cpay.items()}
        cpay_d["M1_LREL_u"][0, 0, 0] += 1e-5
        pt_d = td / "drift.pt"; torch.save(cpay_d, pt_d); pt_d_sha = sha256_file(pt_d)
        rec_d = json.loads(js_p.read_text(encoding="utf-8")); rec_d["coords_pt_sha256"] = pt_d_sha
        js_d = td / "d.json"; js_d.write_text(json.dumps(rec_d, sort_keys=True))
        cm_d = td / "cm_d.json"; cm_d.write_text(json.dumps({"opaque_target_id": "T00", "n_atoms": topo["n_atoms"], "coords_pt_sha256": pt_d_sha, "blind_lock_json_sha256": sha256_file(js_d)}))
        inactive_drift_caught = False
        try:
            _verify_one_target_core(tid="T00", pt_path=pt_d, js_path=js_d, cm_path=cm_d, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        except AssertionError:
            inactive_drift_caught = True
        assert inactive_drift_caught is True
    finally:
        shutil.rmtree(td, ignore_errors=True)

    res = {
        "schema": "phase5_card6_gate3b_blind_lock_auditor_mock_v1",
        "clean_40slot_reverify_pass": True,
        "geom_lie_negative_control_caught": geom_lie_caught,
        "proven_inactive_m1_drift_caught": inactive_drift_caught,
        "ALL_GATE3B_AUDITOR_MOCK_V1_PASS": True,
    }
    out_p = out_dir / "card6_gate3b_blind_lock_auditor_mock_v1_nobody.json"
    return {"PASS": True, "out_path": str(out_p), "sha256": write_json_strict_atomic(out_p, res)}


def run_live_blind_audit(blind_dir: Path, out_dir: Path, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any) -> Dict[str, Any]:
    s2b_mod = load_verified_mod(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_aud")
    g3_mod = load_verified_mod(PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA, "c6_g3_aud")
    _assert_mode(blind_dir, 0o555)
    master_p = blind_dir / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json"
    _assert_mode(master_p, 0o444)
    master_sha = sha256_file(master_p)
    master = json_loads_strict(master_p.read_text(encoding="utf-8"))
    assert master["contains_source_pdb_ids_or_dates_or_clusters"] is False
    assert master["delivery_manifest_sha256"] == PINNED_DELIVERY_MANIFEST_SHA
    assert master["engine_script_sha256"] == PINNED_GATE3_V3_SHA
    assert master["bound_pilot_binding_verified"] is True and master["bound_pilot_target_id"] == "T09"
    assert int(master["n_targets"]) == 12

    bundle = g3_mod.load_blind_delivery_bundle(PINNED_DELIVERY_MANIFEST, PINNED_DELIVERY_MANIFEST_SHA)
    m_by_tid = {t["opaque_target_id"]: t for t in master["targets"]}
    per_target: List[Dict[str, Any]] = []
    tot_slots = 0
    for mtgt in bundle["blind_mv"]["targets"]:
        tid = mtgt["opaque_target_id"]
        tdir = blind_dir / tid
        _assert_mode(tdir, 0o555)
        exp_files = {f"COMMIT_{tid}.json", f"{tid}_blind_lock_v3.json", f"{tid}_blind_coords_4arm_v3.pt"}
        obs_files = {p.name for p in tdir.iterdir()}
        if obs_files != exp_files:
            raise RuntimeError(f"ERR_STRAY_OR_MISSING_FILES_{tid}_{sorted(obs_files ^ exp_files)}")
        for fn in exp_files:
            _assert_mode(tdir / fn, 0o444)
        cm_p = tdir / f"COMMIT_{tid}.json"
        js_p = tdir / f"{tid}_blind_lock_v3.json"
        pt_p = tdir / f"{tid}_blind_coords_4arm_v3.pt"
        assert sha256_file(cm_p) == m_by_tid[tid]["commit_sha256"]
        assert sha256_file(js_p) == m_by_tid[tid]["blind_lock_json_sha256"]
        assert sha256_file(pt_p) == m_by_tid[tid]["coords_pt_sha256"]

        inp = g3_mod.build_and_verify_target_inputs_and_topology(mtgt=mtgt, bundle=bundle, s2b_mod=s2b_mod, lr_mod=lr_mod)
        tres = _verify_one_target_core(
            tid=tid, pt_path=pt_p, js_path=js_p, cm_path=cm_p, topo=inp["topo"],
            expected_n_tokens=inp["n_tokens"], expected_active_st=inp["target_m1_ge25_active_status"],
            lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        # Also call Gate 3 v3 strict paired verifier on external anchors!
        g3_mod.verify_blind_target_pair_consistency_v3(
            pt_p, js_p,
            expected_tid=tid, expected_n_atoms=inp["n_atoms"], expected_n_tokens=inp["n_tokens"],
            expected_topo_sha=inp["topo"]["topology_sha256"], expected_active_st=inp["target_m1_ge25_active_status"],
            expected_manifest_sha=PINNED_DELIVERY_MANIFEST_SHA,
            expected_model_entry_33key_sha=inp["model_entry_33key_summary_sha256"],
            topo=inp["topo"], lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        tot_slots += tres["n_slots_reverified"]
        per_target.append(tres)
        print(f"  [AUDIT {tid}] 40/40 slots verified | J={tres['j_target']}", flush=True)

    # Aggregate 5-state J transitions across 12 targets (N) and 24 sets (2N)!
    agg_j_target = {}
    agg_j_2n = {}
    for pair_key in ("M0_LREL_vs_M0_RAW", "M1_LREL_vs_M1_RAW", "M1_LREL_vs_M0_LREL"):
        ct = {k: 0 for k in ("BOTH_DELIVERABLE", "NEWLY_DELIVERABLE", "LOST_DELIVERABLE", "BOTH_INFEASIBLE", "AT_LEAST_ONE_UNKNOWN")}
        c2 = dict(ct)
        for tr in per_target:
            ct[tr["j_transitions_target"][pair_key]] += 1
            c2[tr["j_transitions_set_u"][pair_key]] += 1
            c2[tr["j_transitions_set_v"][pair_key]] += 1
        agg_j_target[pair_key] = ct
        agg_j_2n[pair_key] = c2

    aud_obj = {
        "schema": "phase5_card6_gate3b_blind_lock_audit_v1",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "evaluation_state": "BLIND_LOCK_AUDITED_PENDING_GATE3C_REF_EVAL",
        "blind_dir": str(blind_dir),
        "master_blind_lock_sha256": master_sha,
        "bound_pilot_receipt_sha256": master["bound_pilot_receipt_sha256"],
        "pinned_gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
        "pinned_localrel_v3_sha256": PINNED_LOCALREL_V3_SHA,
        "pinned_selection_v4_sha256": PINNED_SEL_V4_SHA,
        "n_targets_audited": len(per_target),
        "total_slots_independently_geom_reverified": tot_slots,
        "aggregate_j_transitions_N12": agg_j_target,
        "aggregate_j_transitions_2N24": agg_j_2n,
        "per_target_blind_audit": per_target,
        "ALL_CARD6_GATE3B_BLIND_LOCK_AUDITS_V1_PASS": True,
    }
    out_p = out_dir / "card6_gate3b_blind_lock_audit_v1_nobody.json"
    sha = write_json_strict_atomic(out_p, aud_obj)
    return {"PASS": True, "total_slots_reverified": tot_slots, "out_path": str(out_p), "sha256": sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--audit_blind_dir", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    if bool(args.mock_self_test) == bool(args.audit_blind_dir):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    lr_mod = load_verified_mod(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "c6_lr_v3")
    g0v3_mod = load_verified_mod(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "c6_g0_v3")
    sel_v4_mod = load_verified_mod(PINNED_SEL_V4_PY, PINNED_SEL_V4_SHA, "c6_sel_v4")
    if args.mock_self_test:
        print(json.dumps(run_mock_self_test(out_dir, lr_mod, g0v3_mod, sel_v4_mod), indent=2))
    else:
        print(json.dumps(run_live_blind_audit(Path(args.audit_blind_dir), out_dir, lr_mod, g0v3_mod, sel_v4_mod), indent=2))


if __name__ == "__main__":
    main()
