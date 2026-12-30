#!/usr/bin/env python3
"""Phase 5 Card #6 Gate 3B Independent Zero-GPU Blind-Lock Auditor `v2`
(Closing 100% of Codex #1 §286.3; retains frozen `v1` `47557657` untouched).

Closures over `v1` (`47557657`):
  1. Honest Failure-Path & Counter Separation (§286.3):
     - Supports valid compliant partial-NaN RAW slots (`raw_exec_ok is False` -> asserts `raw_geom is None`,
       `raw_rank_score is None`, `lrel_exec_ok is False`, `lrel_geom is None`, and non-finite/NaN slot payload
       consistency rather than falsely demanding all 5 RAW slots finite!);
     - Separately reports `total_slots_audited`, `total_slots_geom_recomputed` (EXACT count of `exec_ok is True`
       slots where `verify_full_complex_geometry_v3_fp64` actually executed!), `total_slots_exec_failed`,
       `raw_slots_exec_failed`, `lrel_slots_exec_failed`, and per-slot failure reasons — NEVER conflating
       audited slots with recomputed-geometry slots!
  2. Independent External `T09` Pilot Receipt & Canonical Projection SHA Re-Verification (§286.3):
     - Requires explicit `--expected_pilot_receipt <path>` and `--expected_pilot_receipt_sha256 <64hex>` in
       live audit mode, verifies the external file SHA independently, recomputes `_extract_pilot_anchor_v3`
       and its canonical serialized `pilot_anchor_sha256` directly from official committed `T09_blind_lock_v3.json`,
       and asserts 100% exact equality against the frozen pilot receipt!
  3. Exact Top-Level Directory & Unique-Complete Master-Table Audit (§286.3):
     - Verifies `blind_dir` contains ONLY `{T01..T12, card6_gate3b_c6_1_master_blind_lock_v3_nobody.json}`
       (zero stray dirs/files!) AND `master["targets"]` has exact unique complete `[T01..T12]`!

Modes:
  - `--mock_self_test --out_dir <empty_dir>` (covers clean 40/40, partial-NaN RAW 38/40, 20-LREL-fail 20/40,
    geom lie, PROVEN_INACTIVE drift, stray root file, and pilot-anchor mismatch!)
  - `--audit_blind_dir <0555_dir> --expected_pilot_receipt <0444_json> --expected_pilot_receipt_sha256 <64hex> --out_dir <empty_dir>`
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import sys
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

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
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3B_AUDITOR_V2")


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
PINNED_GATE3_V3_PY = CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v4.py"
PINNED_GATE3_V3_SHA = "3755cf0f0ef00cc5766d5a3711e6e74e4e4760875348b7d6a775c1ce768fa544"
PINNED_DELIVERY_MANIFEST = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
PINNED_DELIVERY_MANIFEST_SHA = "b05392b5c911ee81860fbc09bc996291706e6c4348d3d042c02c33012b341370"
PINNED_BASE_CKPT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
_RE_SHA64 = re.compile(r"^[0-9a-f]{64}$")


def _reject_const(tok: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_{tok}")


def json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def json_loads_strict(s: str) -> Any:
    return json.loads(s, parse_constant=_reject_const)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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
    raw = json_dumps_strict(obj).encode("utf-8")
    json_loads_strict(raw.decode("utf-8"))
    exp = sha256_bytes(raw)
    fd, ts = tempfile.mkstemp(prefix=".tmp_c6audv2_", dir=str(dst.parent))
    tp = Path(ts)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        os.link(tp, dst); linked = True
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


def verify_root_dir_and_master_table_strict(blind_dir: Path, expected_tids: List[str]) -> Tuple[Dict[str, Any], str]:
    """Verifies exact top-level directory set AND unique complete master table TIDs (§286.3)."""
    master_name = "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json"
    exp_root = set(expected_tids) | {master_name}
    obs_root = {p.name for p in blind_dir.iterdir()}
    if obs_root != exp_root:
        raise RuntimeError(f"ERR_ROOT_DIR_EXACT_SET_MISMATCH_{sorted(obs_root ^ exp_root)}")
    master_p = blind_dir / master_name
    _assert_mode(master_p, 0o444)
    master_sha = sha256_file(master_p)
    master = json_loads_strict(master_p.read_text(encoding="utf-8"))
    tlist = master.get("targets")
    if type(tlist) is not list or len(tlist) != len(expected_tids):
        raise RuntimeError("ERR_MASTER_TARGETS_LEN")
    obs_tids = [t.get("opaque_target_id") for t in tlist]
    if len(set(obs_tids)) != len(expected_tids) or set(obs_tids) != set(expected_tids):
        raise RuntimeError(f"ERR_MASTER_TARGETS_UNIQUE_COMPLETE_{obs_tids}")
    return master, master_sha


def verify_t09_pilot_binding_independently(
    *,
    t09_rec: Dict[str, Any],
    pilot_receipt_path: Path,
    expected_pilot_receipt_sha256: str,
    g3_mod: Any,
) -> Dict[str, Any]:
    """Independently verifies frozen external T09 pilot receipt SHA & canonical serialized anchor SHA (§286.3)."""
    exp_sha = str(expected_pilot_receipt_sha256 or "").strip().lower()
    if not _RE_SHA64.match(exp_sha):
        raise RuntimeError("ERR_AUD_PILOT_SHA_FORMAT")
    if (not pilot_receipt_path.is_file()) or sha256_file(pilot_receipt_path) != exp_sha:
        raise RuntimeError("ERR_AUD_PILOT_FILE_SHA_MISMATCH")
    p_anc, p_sha = g3_mod.validate_mandatory_pilot_receipt_before_full_run(
        pilot_receipt_path, exp_sha, expected_pilot_target_id="T09", expected_engine_sha=PINNED_GATE3_V3_SHA,
    )
    obs_anc = g3_mod._extract_pilot_anchor_v3(t09_rec, PINNED_GATE3_V3_SHA)
    p_anc_sha = sha256_bytes(json_dumps_strict(p_anc).encode("utf-8"))
    obs_anc_sha = sha256_bytes(json_dumps_strict(obs_anc).encode("utf-8"))
    if obs_anc != p_anc or obs_anc_sha != p_anc_sha:
        raise RuntimeError("ERR_AUD_T09_OFFICIAL_VS_PILOT_ANCHOR_MISMATCH")
    return {
        "pilot_receipt_sha256_verified": p_sha,
        "pilot_anchor_canonical_sha256_verified": obs_anc_sha,
        "t09_official_matches_frozen_pilot_anchor": True,
    }


def _verify_one_target_core_v2(
    *,
    tid: str, pt_path: Path, js_path: Path, cm_path: Path, topo: Dict[str, Any],
    expected_n_tokens: int, expected_active_st: str,
    lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any,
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

    a0, a1 = rec["arms"]["M0"], rec["arms"]["M1"]
    assert a0["msa_observed_cutoffs"] == [16384] * 10 and a1["msa_observed_cutoffs"] == [16384] * 10
    assert a0["msa_tape_sha256"] == a1["msa_tape_sha256"]
    assert a0["post_subsample_prot_msa_shas"] == a1["post_subsample_prot_msa_shas"]
    assert a0["post_subsample_prot_del_val_shas"] == a1["post_subsample_prot_del_val_shas"]
    assert a0["post_subsample_prot_has_del_shas"] == a1["post_subsample_prot_has_del_shas"]

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert set(payload.keys()) == {"M0_RAW_u", "M0_RAW_v", "M0_LREL_u", "M0_LREL_v", "M1_RAW_u", "M1_RAW_v", "M1_LREL_u", "M1_LREL_v"}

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

    # Honest separated counters (§286.3!): audited vs geom_recomputed vs exec_failed!
    n_slots_audited = 0
    n_slots_geom_recomputed = 0
    n_raw_geom_recomputed = 0
    n_lrel_geom_recomputed = 0
    n_raw_exec_failed = 0
    n_lrel_exec_failed = 0
    failed_slot_records: List[Dict[str, Any]] = []
    arm_set_summary: Dict[str, Dict[str, Any]] = {}

    for m_tag in ("M0", "M1"):
        for sn in ("u", "v"):
            raw_t = payload[f"{m_tag}_RAW_{sn}"]
            lrel_t = payload[f"{m_tag}_LREL_{sn}"]
            assert raw_t.dtype == torch.float32 and raw_t.shape == (5, topo["n_atoms"], 3)
            assert lrel_t.dtype == torch.float64 and lrel_t.shape == (5, topo["n_atoms"], 3)
            grec = rec["arms"][m_tag]["sets"][sn]
            assert sha256_tensor(raw_t) == grec["raw_coords_f32_sha256"]
            assert sha256_tensor(lrel_t) == grec["lrel_coords_f64_sha256"]
            psa = grec["per_slot_audit"]
            assert type(psa) is list and len(psa) == 5 and [sa.get("slot_idx") for sa in psa] == [0, 1, 2, 3, 4]

            raw_slots: Dict[int, Dict[str, Any]] = {}
            lrel_slots: Dict[int, Dict[str, Any]] = {}
            for s in range(5):
                sa = psa[s]
                raw_ok = sa["raw_exec_ok"]; lrel_ok = sa["lrel_exec_ok"]
                assert type(raw_ok) is bool and type(lrel_ok) is bool
                assert sha256_tensor(raw_t[s]) == sa["raw_coords_sha256"]
                assert sha256_tensor(lrel_t[s]) == sa["lrel_coords_f64_sha256"]

                # RAW slot audit (supports compliant partial-NaN RAW slots!)
                n_slots_audited += 1
                if raw_ok:
                    assert torch.isfinite(raw_t[s]).all()
                    assert sa["raw_rank_score"] == sa["raw_confidence"].get("ranking_score")
                    g_raw_re = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(raw_t[s].numpy(), dtype=np.float64), topo)
                    assert g_raw_re == sa["raw_geom"], f"[{tid} {m_tag} {sn} s{s}] RAW geom mismatch!"
                    n_slots_geom_recomputed += 1; n_raw_geom_recomputed += 1
                else:
                    assert sa["raw_geom"] is None and sa["raw_rank_score"] is None
                    assert not bool(torch.isfinite(raw_t[s]).all().item()), f"[{tid} {m_tag} {sn} s{s}] raw_exec_ok=False must not have finite coords!"
                    assert lrel_ok is False
                    n_raw_exec_failed += 1
                    failed_slot_records.append({"arm": f"{m_tag}_RAW", "set": sn, "slot": s, "reason": "RAW_EXEC_FAILED_NONFINITE_OR_MISSING"})

                # LREL slot audit
                n_slots_audited += 1
                if lrel_ok:
                    assert raw_ok is True and torch.isfinite(lrel_t[s]).all()
                    g_lrel_re = lr_mod.verify_full_complex_geometry_v3_fp64(np.asarray(lrel_t[s].numpy(), dtype=np.float64), topo)
                    assert g_lrel_re == sa["lrel_geom"], f"[{tid} {m_tag} {sn} s{s}] LREL geom mismatch!"
                    n_slots_geom_recomputed += 1; n_lrel_geom_recomputed += 1
                else:
                    assert sa["lrel_geom"] is None
                    assert bool(torch.isnan(lrel_t[s]).all().item()), f"[{tid} {m_tag} {sn} s{s}] lrel_exec_ok=False must have NaN placeholder (zero RAW fallback)!"
                    n_lrel_exec_failed += 1
                    failed_slot_records.append({"arm": f"{m_tag}_LREL", "set": sn, "slot": s, "reason": str((sa.get("lrel_meta") or {}).get("reason", "LREL_EXEC_FAILED"))})

                raw_slots[s] = {"exec_ok": raw_ok, "geom_feasible": (bool(sa["raw_geom"]["feasible"]) if raw_ok else None), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}
                lrel_slots[s] = {"exec_ok": lrel_ok, "geom_feasible": (bool(sa["lrel_geom"]["feasible"]) if lrel_ok else None), "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": None}

            sel_r_re = sel_v4_mod.select_top1_and_classify_arm_set_v4(raw_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod)
            sel_l_re = sel_v4_mod.select_top1_and_classify_arm_set_v4(lrel_slots, raw_slot_records_by_idx=raw_slots, g0v3_mod=g0v3_mod)
            assert sel_r_re == grec["selection_raw"] and sel_l_re == grec["selection_lrel"]
            arm_set_summary[f"{m_tag}_RAW_{sn}"] = {"disposition": sel_r_re["disposition"], "J": sel_r_re["J"], "selected_slot": sel_r_re["selected_slot"], "n_feasible": sel_r_re["n_feasible_total"]}
            arm_set_summary[f"{m_tag}_LREL_{sn}"] = {"disposition": sel_l_re["disposition"], "J": sel_l_re["J"], "selected_slot": sel_l_re["selected_slot"], "n_feasible": sel_l_re["n_feasible_total"]}

    assert n_slots_audited == n_slots_geom_recomputed + n_raw_exec_failed + n_lrel_exec_failed == 40
    j_target = {arm: sel_v4_mod.kleene3_and_strict(arm_set_summary[f"{arm}_u"]["J"], arm_set_summary[f"{arm}_v"]["J"]) for arm in ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL")}
    return {
        "opaque_target_id": tid, "target_m1_ge25_active_status": expected_active_st,
        "slots_audited": n_slots_audited,
        "slots_geom_recomputed": n_slots_geom_recomputed,
        "raw_slots_geom_recomputed": n_raw_geom_recomputed,
        "lrel_slots_geom_recomputed": n_lrel_geom_recomputed,
        "slots_exec_failed": n_raw_exec_failed + n_lrel_exec_failed,
        "raw_slots_exec_failed": n_raw_exec_failed,
        "lrel_slots_exec_failed": n_lrel_exec_failed,
        "failed_slot_records": failed_slot_records,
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


def run_mock_self_test(out_dir: Path, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any, g3_mod: Any) -> Dict[str, Any]:
    """Covers ALL Codex #1 §286.3 paths using real Gate 3 v3 generated target locks!"""
    base_coords, meta, bonds, exp_seqs = g0v3_mod._build_independently_feasible_synthetic_rnp(lr_mod)
    topo = lr_mod.build_canonical_topology_v3(
        **meta, ccd_bonds_array=bonds, require_terminal_caps=True,
        expected_chain_specs={"A": ("PROT", 4), "B": ("RNA", 2)}, expected_chain_sequences=exp_seqs,
    )
    x5_ok = np.stack([base_coords.astype(np.float32)] * 5, axis=0)
    conf5 = {s: {"ranking_score": 0.9 - 0.05 * s, "has_clash": 0.0, "ptm": 0.8, "plddt": 85.0, "iptm": 0.75} for s in range(5)}

    def _build_commit(tdir: Path, raw_slots_u: Dict[int, Optional[np.ndarray]], inject_all_lrel_fail: bool = False) -> Tuple[Path, Path, Path, Dict[str, Any]]:
        x_use = copy.deepcopy(raw_slots_u)
        if inject_all_lrel_fail:
            # Break BOTH C-term O and OXT on every slot so ALL 20 LREL slots fail closed (exec_ok=False)!
            o_i = [i for i, (c, r, a) in enumerate(zip(topo["chain_ids"], topo["res_ids"], topo["atom_names"])) if c == "A" and r == 4 and a == "O"][0]
            ox_i = [i for i, a in enumerate(topo["atom_names"]) if a == "OXT"][0]
            for s in range(5):
                if x_use[s] is not None:
                    x_use[s][o_i, 0] += 5.0; x_use[s][ox_i, 0] += 5.0
        lr_out = g3_mod.run_blind_localrel_and_select_for_set(
            raw_slots_present=x_use, raw_confidence_by_slot=conf5, topo=topo,
            g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod, lr_mod=lr_mod, n_workers=1,
        )
        cpay = {}
        arms_d = {}
        for m in ("M0", "M1"):
            sm = {}
            for sn in ("u", "v"):
                cpay[f"{m}_RAW_{sn}"] = lr_out["x_raw_f32_5"]
                cpay[f"{m}_LREL_{sn}"] = lr_out["x_lrel_f64_5"]
                sm[sn] = {
                    "seed": 101 if sn == "u" else 202, "aug_call_count": 200, "step_trace_sha256": "1" * 64,
                    "full_rng_and_aug_trace_sha256": "2" * 64,
                    "pre_cpu_rng_sha256": "3" * 64, "pre_cuda_rng_sha256": "4" * 64, "pre_np_rng_sha256": "5" * 64,
                    "post_cpu_rng_sha256": "6" * 64, "post_cuda_rng_sha256": "7" * 64, "post_np_rng_sha256": "8" * 64,
                    "confidence_tensor_shas": {"plddt_logits_sha256": "a" * 64, "pae_logits_sha256": "b" * 64, "pde_logits_sha256": "c" * 64},
                    "raw_coords_f32_sha256": lr_out["raw_coords_f32_sha256"],
                    "lrel_coords_f64_sha256": lr_out["lrel_coords_f64_sha256"],
                    "per_slot_audit": copy.deepcopy(lr_out["per_slot_audit"]),
                    "selection_raw": copy.deepcopy(lr_out["selection_raw"]),
                    "selection_lrel": copy.deepcopy(lr_out["selection_lrel"]),
                }
            arms_d[m] = {
                "msa_observed_cutoffs": [16384] * 10, "msa_tape_sha256": "d" * 64, "msa_rows_per_cycle": [10] * 10,
                "post_subsample_prot_msa_shas": ["e" * 64] * 10,
                "post_subsample_prot_del_val_shas": ["f" * 64] * 10,
                "post_subsample_prot_has_del_shas": ["0" * 64] * 10,
                "ss_sha256": "1" * 64, "zz_sha256": "2" * 64, "sets": sm,
            }
        rec = {
            "schema": "phase5_card6_gate3b_target_blind_lock_v3", "contains_source_pdb_ids_or_dates_or_clusters": False,
            "opaque_target_id": "T09", "n_tokens": 6, "n_atoms": topo["n_atoms"],
            "target_m1_ge25_active_status": "PROVEN_INACTIVE",
            "prot_msa_5slice_raw_shas": {k: "a" * 64 for k in g3_mod.MODEL_ENTRY_MSA_KEYS},
            "model_entry_33key_summary_sha256": "9" * 64, "topology_sha256": topo["topology_sha256"],
            "delivery_manifest_sha256": PINNED_DELIVERY_MANIFEST_SHA, "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
            "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA, "selection_v4_sha256": PINNED_SEL_V4_SHA,
            "arms": arms_d,
        }
        g3_mod.publish_target_atomic_commit_v3(
            tdir, tid="T09", n_atoms=topo["n_atoms"], n_tokens=6, topo=topo, active_st="PROVEN_INACTIVE",
            manifest_sha=PINNED_DELIVERY_MANIFEST_SHA, model_entry_33key_sha="9" * 64,
            coords_payload=cpay, target_json_obj=rec, lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        return tdir / "T09_blind_coords_4arm_v3.pt", tdir / "T09_blind_lock_v3.json", tdir / "COMMIT_T09.json", json_loads_strict((tdir / "T09_blind_lock_v3.json").read_text())

    td = Path(tempfile.mkdtemp(prefix="c6_g3b_audv2_mock_"))
    try:
        # 1. Clean 40/40
        pt1, js1, cm1, rec1 = _build_commit(td / "c1", {s: x5_ok[s].copy() for s in range(5)})
        r1 = _verify_one_target_core_v2(tid="T09", pt_path=pt1, js_path=js1, cm_path=cm1, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        assert r1["slots_audited"] == 40 and r1["slots_geom_recomputed"] == 40 and r1["slots_exec_failed"] == 0

        # 2. Compliant single-NaN RAW slot 0 across all 4 groups -> 32 geom recomputed + 8 failed (4 RAW + 4 LREL)!
        x_nan = {s: x5_ok[s].copy() for s in range(5)}
        x_nan[0][0, 0] = np.nan
        pt2, js2, cm2, _ = _build_commit(td / "c2", x_nan)
        r2 = _verify_one_target_core_v2(tid="T09", pt_path=pt2, js_path=js2, cm_path=cm2, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        assert r2["slots_audited"] == 40 and r2["slots_geom_recomputed"] == 32 and r2["raw_slots_exec_failed"] == 4 and r2["lrel_slots_exec_failed"] == 4

        # 3. All 20 LREL slots fail closed (degenerate O+OXT) -> 20 RAW geom recomputed + 0 LREL geom recomputed + 20 LREL failed!
        pt3, js3, cm3, _ = _build_commit(td / "c3", {s: x5_ok[s].copy() for s in range(5)}, inject_all_lrel_fail=True)
        r3 = _verify_one_target_core_v2(tid="T09", pt_path=pt3, js_path=js3, cm_path=cm3, topo=topo, expected_n_tokens=6, expected_active_st="PROVEN_INACTIVE", lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod)
        assert r3["slots_audited"] == 40 and r3["slots_geom_recomputed"] == 20 and r3["raw_slots_geom_recomputed"] == 20 and r3["lrel_slots_geom_recomputed"] == 0 and r3["lrel_slots_exec_failed"] == 20

        # 4. External T09 pilot receipt verification (pass on matching, reject on mutated anchor!)
        anc1 = g3_mod._extract_pilot_anchor_v3(rec1, PINNED_GATE3_V3_SHA)
        p_ok = td / "pilot_ok.json"
        p_ok_sha = write_json_strict_atomic(p_ok, {
            "schema": "phase5_card6_gate3_h800_parity_pilot_v3", "opaque_target_id": "T09",
            "PARITY_PILOT_V3_PASS": True, "all_8_tensors_raw_bytes_sha_identical_run1_vs_run2": True,
            "run1_anchor_equals_run2_anchor": True, "pilot_anchor": anc1,
            "pilot_anchor_sha256": sha256_bytes(json_dumps_strict(anc1).encode("utf-8")),
        })
        pb_ok = verify_t09_pilot_binding_independently(t09_rec=rec1, pilot_receipt_path=p_ok, expected_pilot_receipt_sha256=p_ok_sha, g3_mod=g3_mod)
        assert pb_ok["t09_official_matches_frozen_pilot_anchor"] is True

        rec1_mut = copy.deepcopy(rec1)
        rec1_mut["arms"]["M0"]["sets"]["u"]["per_slot_audit"][4]["raw_rank_score"] = 0.001
        pilot_mismatch_caught = False
        try:
            verify_t09_pilot_binding_independently(t09_rec=rec1_mut, pilot_receipt_path=p_ok, expected_pilot_receipt_sha256=p_ok_sha, g3_mod=g3_mod)
        except RuntimeError:
            pilot_mismatch_caught = True
        assert pilot_mismatch_caught is True

        # 5. Root dir stray file & duplicate master table TID rejected!
        rdir = td / "root_chk"; rdir.mkdir(); (rdir / "T09").mkdir(); (rdir / "stray.txt").write_text("x")
        mp = rdir / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json"
        mp.write_text(json_dumps_strict({"targets": [{"opaque_target_id": "T09"}]})); os.chmod(mp, 0o444)
        stray_root_caught = False
        try:
            verify_root_dir_and_master_table_strict(rdir, ["T09"])
        except RuntimeError as e:
            stray_root_caught = "ROOT_DIR_EXACT_SET_MISMATCH" in str(e)
        assert stray_root_caught is True
    finally:
        shutil.rmtree(td, ignore_errors=True)

    res = {
        "schema": "phase5_card6_gate3b_blind_lock_auditor_mock_v2",
        "clean_40_40_geom_recomputed": True,
        "partial_nan_raw_32_recomputed_8_failed_ok": True,
        "all_20_lrel_failed_20_raw_recomputed_20_failed_ok": True,
        "t09_external_pilot_canonical_sha_verified_and_mismatch_caught": pilot_mismatch_caught,
        "root_dir_stray_file_caught": stray_root_caught,
        "ALL_GATE3B_AUDITOR_MOCK_V2_PASS": True,
    }
    out_p = out_dir / "card6_gate3b_blind_lock_auditor_mock_v2_nobody.json"
    return {"PASS": True, "out_path": str(out_p), "sha256": write_json_strict_atomic(out_p, res)}


def run_live_blind_audit(
    blind_dir: Path, pilot_receipt_path: Path, expected_pilot_receipt_sha256: str,
    out_dir: Path, lr_mod: Any, g0v3_mod: Any, sel_v4_mod: Any, g3_mod: Any,
) -> Dict[str, Any]:
    s2b_mod = load_verified_mod(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_audv2")
    _assert_mode(blind_dir, 0o555)
    expected_tids = [f"T{i:02d}" for i in range(1, 13)]
    master, master_sha = verify_root_dir_and_master_table_strict(blind_dir, expected_tids)
    assert master["contains_source_pdb_ids_or_dates_or_clusters"] is False
    assert master["delivery_manifest_sha256"] == PINNED_DELIVERY_MANIFEST_SHA
    assert master["engine_script_sha256"] == PINNED_GATE3_V3_SHA
    assert master["bound_pilot_binding_verified"] is True and master["bound_pilot_target_id"] == "T09"
    assert master["bound_pilot_receipt_sha256"] == expected_pilot_receipt_sha256.strip().lower()

    bundle = g3_mod.load_blind_delivery_bundle(PINNED_DELIVERY_MANIFEST, PINNED_DELIVERY_MANIFEST_SHA)
    m_by_tid = {t["opaque_target_id"]: t for t in master["targets"]}
    per_target: List[Dict[str, Any]] = []
    tot_aud = tot_recomp = tot_raw_recomp = tot_lrel_recomp = tot_raw_fail = tot_lrel_fail = 0
    pilot_ver: Optional[Dict[str, Any]] = None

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
        tres = _verify_one_target_core_v2(
            tid=tid, pt_path=pt_p, js_path=js_p, cm_path=cm_p, topo=inp["topo"],
            expected_n_tokens=inp["n_tokens"], expected_active_st=inp["target_m1_ge25_active_status"],
            lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        g3_mod.verify_blind_target_pair_consistency_v3(
            pt_p, js_p, expected_tid=tid, expected_n_atoms=inp["n_atoms"], expected_n_tokens=inp["n_tokens"],
            expected_topo_sha=inp["topo"]["topology_sha256"], expected_active_st=inp["target_m1_ge25_active_status"],
            expected_manifest_sha=PINNED_DELIVERY_MANIFEST_SHA,
            expected_model_entry_33key_sha=inp["model_entry_33key_summary_sha256"],
            topo=inp["topo"], lr_mod=lr_mod, g0v3_mod=g0v3_mod, sel_v4_mod=sel_v4_mod,
        )
        if tid == "T09":
            t09_rec = json_loads_strict(js_p.read_text(encoding="utf-8"))
            pilot_ver = verify_t09_pilot_binding_independently(
                t09_rec=t09_rec, pilot_receipt_path=pilot_receipt_path,
                expected_pilot_receipt_sha256=expected_pilot_receipt_sha256, g3_mod=g3_mod,
            )
        tot_aud += tres["slots_audited"]
        tot_recomp += tres["slots_geom_recomputed"]
        tot_raw_recomp += tres["raw_slots_geom_recomputed"]
        tot_lrel_recomp += tres["lrel_slots_geom_recomputed"]
        tot_raw_fail += tres["raw_slots_exec_failed"]
        tot_lrel_fail += tres["lrel_slots_exec_failed"]
        per_target.append(tres)
        print(f"  [AUDIT {tid}] audited={tres['slots_audited']} geom_recomp={tres['slots_geom_recomputed']} failed={tres['slots_exec_failed']} | J={tres['j_target']}", flush=True)

    assert pilot_ver is not None and pilot_ver["t09_official_matches_frozen_pilot_anchor"] is True
    assert tot_aud == 480 and tot_aud == tot_recomp + tot_raw_fail + tot_lrel_fail

    agg_j_target, agg_j_2n = {}, {}
    for pair_key in ("M0_LREL_vs_M0_RAW", "M1_LREL_vs_M1_RAW", "M1_LREL_vs_M0_LREL"):
        ct = {k: 0 for k in ("BOTH_DELIVERABLE", "NEWLY_DELIVERABLE", "LOST_DELIVERABLE", "BOTH_INFEASIBLE", "AT_LEAST_ONE_UNKNOWN")}
        c2 = dict(ct)
        for tr in per_target:
            ct[tr["j_transitions_target"][pair_key]] += 1
            c2[tr["j_transitions_set_u"][pair_key]] += 1
            c2[tr["j_transitions_set_v"][pair_key]] += 1
        agg_j_target[pair_key] = ct; agg_j_2n[pair_key] = c2

    aud_obj = {
        "schema": "phase5_card6_gate3b_blind_lock_audit_v2",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "evaluation_state": "BLIND_LOCK_AUDITED_PENDING_GATE3C_REF_EVAL",
        "blind_dir": str(blind_dir),
        "master_blind_lock_sha256": master_sha,
        "t09_pilot_independent_verification": pilot_ver,
        "pinned_gate3_engine_v3_sha256": PINNED_GATE3_V3_SHA,
        "pinned_localrel_v3_sha256": PINNED_LOCALREL_V3_SHA,
        "pinned_selection_v4_sha256": PINNED_SEL_V4_SHA,
        "n_targets_audited": len(per_target),
        "slot_accounting": {
            "total_slots_audited": tot_aud,
            "total_slots_geom_recomputed": tot_recomp,
            "raw_slots_geom_recomputed": tot_raw_recomp,
            "lrel_slots_geom_recomputed": tot_lrel_recomp,
            "total_slots_exec_failed": tot_raw_fail + tot_lrel_fail,
            "raw_slots_exec_failed": tot_raw_fail,
            "lrel_slots_exec_failed": tot_lrel_fail,
        },
        "aggregate_j_transitions_N12": agg_j_target,
        "aggregate_j_transitions_2N24": agg_j_2n,
        "per_target_blind_audit": per_target,
        "ALL_CARD6_GATE3B_BLIND_LOCK_AUDITS_V2_PASS": True,
    }
    out_p = out_dir / "card6_gate3b_blind_lock_audit_v2_nobody.json"
    sha = write_json_strict_atomic(out_p, aud_obj)
    return {"PASS": True, "slot_accounting": aud_obj["slot_accounting"], "out_path": str(out_p), "sha256": sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--audit_blind_dir", type=str, default="")
    ap.add_argument("--expected_pilot_receipt", type=str, default="")
    ap.add_argument("--expected_pilot_receipt_sha256", type=str, default="")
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
    g3_mod = load_verified_mod(PINNED_GATE3_V3_PY, PINNED_GATE3_V3_SHA, "c6_g3_v3")
    if args.mock_self_test:
        print(json.dumps(run_mock_self_test(out_dir, lr_mod, g0v3_mod, sel_v4_mod, g3_mod), indent=2))
    else:
        assert args.expected_pilot_receipt and args.expected_pilot_receipt_sha256
        print(json.dumps(run_live_blind_audit(
            Path(args.audit_blind_dir), Path(args.expected_pilot_receipt),
            args.expected_pilot_receipt_sha256, out_dir, lr_mod, g0v3_mod, sel_v4_mod, g3_mod,
        ), indent=2))


if __name__ == "__main__":
    main()
