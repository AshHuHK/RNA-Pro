#!/usr/bin/env python3
"""
Phase 5 Card #6 (`C6-1`) Option B Post-Hoc Evaluator-Bugfix Addendum (`eval_v5_addendum`)
(Strictly ZERO-NETWORK, ZERO-GPU, read-only against frozen `live_gate3c_c6_1_refs_v4_root/` and
`live_gate3b_c6_1_blind_v4_out/`; permanently preserves frozen `eval_v4` `14fc0ce3` as the sole
original pre-locked primary receipt while running full 480-slot `dockq_worker_v3` `13f65261` with
mandatory zero-drift reconciliation of all 8 original valid targets / 320 slots + all 12 targets'
blind selections & `J`, logging any non-primary `PP` diagnostic key-order differences explicitly.)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

# HARD-BLOCK ALL NETWORKING AT MODULE IMPORT TIME (zero network / zero download / zero fallback!)
class _BlockedSocket:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("ERR_ADDENDUM_NETWORK_FORBIDDEN")


def _blocked_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("ERR_ADDENDUM_NETWORK_FORBIDDEN")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _blocked_net  # type: ignore[assignment]
urllib.request.urlopen = _blocked_net  # type: ignore[assignment]

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)

import gemmi

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
PROTENIX_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python"
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"

# HARD-CODED NON-OVERRIDABLE production global single-exec addendum lock
FIXED_GLOBAL_ADDENDUM_V5_LOCK = CARD6_DIR / "card6_gate3c_c6_1_global_addendum_v5_ledger.json"

# Cryptographically pinned frozen upstream & prior execution anchors (Codex #1 §317.2 & §317.5 #3!)
PINNED_ANCHORS: Dict[str, Tuple[Path, str]] = {
    "eval_v3_py": (CARD6_DIR / "eval_phase5_card6_c6_1_locked_once_v3.py", "187ee09f8497bfed332c8ca7d24e059846d3e70904d1586b9eb22775e1fd0a5f"),
    "eval_v3_preflight_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v3_external_ledger.json", "92d2e24361e757a4a8c3dc2ff5ab45a1d6929430eeb486991827a24d9b02aa4f"),
    "eval_v3_run_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v3_run_external_ledger.json", "2c14d0b31be85202285d2a62af1625ad5ae56b192b736ca850308733ff673327"),
    "eval_v3_lock": (CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v3.json", "c2e245bd292af714c6936b6a2a6e6fb2391a76c371fa0b66c3f0f768d388dc6e"),
    "eval_v4_py": (CARD6_DIR / "eval_phase5_card6_c6_1_locked_once_v4.py", "6d1a9f7a2935b173815394352b63e540facb921dfc0e004b6c4705ff1f94518c"),
    "eval_v4_ext": (CARD6_DIR / "live_gate3c_c6_1_eval_v4_external_ledger.json", "206314d116842ae4f193434b8341733655bbfddaf20c22802cd23c72438a2cbe"),
    "eval_v4_lock": (CARD6_DIR / "card6_gate3c_c6_1_global_single_exec_ledger_v4.json", "a8c76c1ccdcf7e8e44d35dbf3a5d0568226ec7d8cb9c513e46ec1f2c47d416f4"),
    "eval_v4_report": (CARD6_DIR / "live_gate3c_c6_1_eval_v4_out" / "card6_gate3c_c6_1_locked_reference_evaluation_v2_root.json", "14fc0ce322997f095c6feec5b91c3ed92355c50bc91bb7808beb22e2fe9aec58"),
    "eval_v4_erratum_v2": (CARD6_DIR / "PHASE5_CARD6_C6_1_EVAL_V4_ERRATUM_AND_GOV_V2.md", "8c1ab2f61546312cdc3d374184f269d3e341320237009e6505ae666a59020f5c"),
    "blind_v4_master": (CARD6_DIR / "live_gate3b_c6_1_blind_v4_out" / "card6_gate3b_c6_1_master_blind_lock_v3_nobody.json", "4d5c6c795822074339725b3c30091657812ae3ecf4da765a54eb9079d37f4e1e"),
    "blind_audit_v3_json": (CARD6_DIR / "live_gate3b_blind_audit_v3_out" / "card6_gate3b_blind_lock_audit_v2_nobody.json", "c2cf1f90b13cbb97b92bf4987717984e80bce223bf0e83b531dab97370c2a7ae"),
    "blind_auditor_v3_py": (CARD6_DIR / "audit_phase5_card6_gate3b_blind_lock_v3.py", "dcef34059e9e3238ef1dd8969fa0497b69c231d2072aee3b09e7e39d9084a3f4"),
    "gate3_engine_v4_py": (CARD6_DIR / "run_phase5_card6_gate3_h800_blind_v4.py", "3755cf0f0ef00cc5766d5a3711e6e74e4e4760875348b7d6a775c1ce768fa544"),
    "pilot_T09_receipt": (CARD6_DIR / "live_gate3_v4_h800_parity_pilot_T09_out" / "card6_gate3_h800_parity_pilot_T09_v3_nobody.json", "cd3f4a02d26ea32a41f14910f26e35165a26456d13e4e7ebdee2594ce811d270"),
    "dockq_worker_v2_py": (CARD6_DIR / "dockq_card6_full_iface_worker_v2.py", "5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7"),
    "dockq_worker_v3_py": (CARD6_DIR / "dockq_card6_full_iface_worker_v3.py", "13f6526183c5306a0aa200efdd11a03f556c92ce641f0427247d58c44baa4aa2"),
    "dockq_library_py": (Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/lib/python3.10/site-packages/DockQ/DockQ.py"), "7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887"),
}

ORIG_VALID_8_TIDS = ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T10")
ORIG_MISSING_4_TIDS = ("T08", "T09", "T11", "T12")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_verified_eval_v4_helpers() -> Any:
    p, exp_sha = PINNED_ANCHORS["eval_v4_py"]
    if sha256_file(p) != exp_sha:
        raise RuntimeError("ERR_EVAL_V4_HELPER_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("c6_eval_v4_helpers_frozen", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_EVAL_V4_HELPER_LOAD")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["c6_eval_v4_helpers_frozen"] = mod
    spec.loader.exec_module(mod)
    # Permanently disable any fetch function inside loaded helper module!
    mod.fetch_via_clash_proxy = _blocked_net
    return mod


def run_dockq_worker_v3_offline(
    native_cif: Path,
    native_equiv_class: Dict[str, str],
    pred_items: Sequence[Dict[str, Any]],
    *,
    worker_path: Optional[Path] = None,
    expected_worker_sha: Optional[str] = None,
) -> Dict[str, Any]:
    wp = worker_path if worker_path is not None else PINNED_ANCHORS["dockq_worker_v3_py"][0]
    exp_wsha = expected_worker_sha if expected_worker_sha is not None else PINNED_ANCHORS["dockq_worker_v3_py"][1]
    if sha256_file(wp) != exp_wsha:
        raise RuntimeError(f"ERR_DOCKQ_WORKER_SHA_MISMATCH_{wp.name}")
    dq_lib, dq_sha = PINNED_ANCHORS["dockq_library_py"]
    if sha256_file(dq_lib) != dq_sha:
        raise RuntimeError("ERR_DOCKQ_LIBRARY_SHA_MISMATCH")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    req = {
        "native_cif": str(native_cif),
        "native_chain_equiv_class": native_equiv_class,
        "pred_cifs": list(pred_items),
    }
    p = subprocess.run([DOCKQ_PY, "-I", "-B", str(wp)], input=json.dumps(req), text=True, capture_output=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"ERR_DOCKQ_WORKER_V3_FAILED_RC_{p.returncode}: {p.stderr[:300]}")
    return json.loads(p.stdout)


def reconcile_addendum_against_eval_v4(
    new_rep: Dict[str, Any],
    v4_rep: Dict[str, Any],
    *,
    orig_valid_tids: Sequence[str] = ORIG_VALID_8_TIDS,
    all_tids: Sequence[str] = tuple(f"T{i:02d}" for i in range(1, 13)),
) -> Dict[str, Any]:
    """
    Mandatory zero-drift reconciliation (Codex #1 §317.5 #1 + Codex #2 §169 #5 & §173):
      - All 12 targets: exact match on J_target, selected_slot, raw_unconstrained_top1_slot, geom_feasible, raw_rank_score;
      - All 8 originally valid targets (320 slots): exact match on complete_pr_interfaces, dockq_reason,
        pr_dockq_equal, pr_fnat_equal, pr_prec_equal, pr_irmsd_equal, pr_lrmsd_equal, pr_interfaces,
        native_to_pred_chain_map, fold, disposition, Y_prim, Y_raw;
      - Non-primary `pp_interfaces` key-order shifts (e.g., B:A -> A:B) are explicitly logged without
        ever waiving PR, mapping, fold, selection, or J discrepancies!
    """
    drifts: List[str] = []
    pp_key_diffs: List[Dict[str, Any]] = []
    n_slots_reconciled_orig8 = 0
    n_slots_blind_reconciled_all12 = 0

    orig_valid_set = set(orig_valid_tids)
    for tid in all_tids:
        t_new = new_rep["per_target_evaluation"][tid]
        t_old = v4_rep["per_target_evaluation"][tid]
        for ak in ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL"):
            a_new = t_new["arms"][ak]
            a_old = t_old["arms"][ak]
            if a_new["J_target"] != a_old["J_target"]:
                drifts.append(f"{tid}:{ak}:J_target:{a_old['J_target']}->{a_new['J_target']}")
            if tid in orig_valid_set:
                for fld in ("Y_prim", "Y_raw"):
                    if a_new[fld] != a_old[fld]:
                        drifts.append(f"{tid}:{ak}:{fld}:{a_old[fld]}->{a_new[fld]}")
            for sn in ("u", "v"):
                s_new = a_new["sets"][sn]
                s_old = a_old["sets"][sn]
                for bf in ("J", "selected_slot", "raw_unconstrained_top1_slot"):
                    if s_new[bf] != s_old[bf]:
                        drifts.append(f"{tid}:{ak}:{sn}:{bf}:{s_old[bf]}->{s_new[bf]}")
                if tid in orig_valid_set:
                    for ef in ("Y_set", "Y_raw_set", "disposition"):
                        if s_new[ef] != s_old[ef]:
                            drifts.append(f"{tid}:{ak}:{sn}:{ef}:{s_old[ef]}->{s_new[ef]}")
                for i in range(len(s_old["samples"])):
                    x_new = s_new["samples"][i]
                    x_old = s_old["samples"][i]
                    n_slots_blind_reconciled_all12 += 1
                    for bsf in ("exec_ok", "geom_feasible", "raw_rank_score"):
                        if x_new[bsf] != x_old[bsf]:
                            drifts.append(f"{tid}:{ak}:{sn}:s{i}:{bsf}:{x_old[bsf]}->{x_new[bsf]}")
                    if tid in orig_valid_set:
                        n_slots_reconciled_orig8 += 1
                        for pf in (
                            "complete_pr_interfaces", "dockq_reason",
                            "pr_dockq_equal", "pr_fnat_equal", "pr_prec_equal",
                            "pr_irmsd_equal", "pr_lrmsd_equal",
                            "pr_interfaces", "native_to_pred_chain_map", "fold",
                        ):
                            if x_new[pf] != x_old[pf]:
                                drifts.append(f"{tid}:{ak}:{sn}:s{i}:{pf}_MISMATCH")
                        if x_new.get("pp_interfaces") != x_old.get("pp_interfaces"):
                            pp_key_diffs.append({
                                "slot": f"{tid}:{ak}:{sn}:s{i}",
                                "eval_v4_pp": x_old.get("pp_interfaces"),
                                "addendum_v5_pp": x_new.get("pp_interfaces"),
                            })

    if drifts:
        raise RuntimeError(f"ERR_ADDENDUM_RECONCILIATION_DRIFT: n={len(drifts)} first={drifts[:10]}")

    return {
        "reconciliation_status": "EXACT_ZERO_DRIFT_VERIFIED",
        "n_orig_valid_targets_reconciled": len(orig_valid_tids),
        "n_orig_valid_slots_reconciled": n_slots_reconciled_orig8,
        "n_total_slots_blind_and_J_reconciled": n_slots_blind_reconciled_all12,
        "n_pr_mapping_fold_selection_J_drifts": 0,
        "n_pp_diagnostic_key_diffs": len(pp_key_diffs),
        "pp_diagnostic_key_diffs_sample": pp_key_diffs[:12],
        "pp_diagnostic_note": "PP interfaces NEVER enter PR ranking, selection, J, Y_prim, Y_raw, or R1-R4; key-order shifts logged explicitly per Codex #1 §317.3 & Codex #2 §173.",
    }


def _verify_frozen_v4_refs_readonly(
    ev4: Any,
    refs_v4_dir: Path,
    v4_rep: Dict[str, Any],
    cohort: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Strictly READ-ONLY verification of frozen `live_gate3c_c6_1_refs_v4_root/` (`0500 0:0`):
    checks exact SHA-256 of entry.cif.gz, assembly1.cif.gz, and ba1_clean.cif for ALL 12 targets,
    PLUS re-verifies revision binding, BA1 bijection, native chain order, and equiv classes!
    """
    ev4._assert_mode(refs_v4_dir, 0o500)
    v4_rfl = v4_rep["reference_fetch_ledger"]
    ref_audit: Dict[str, Any] = {}
    nat_info_by_tid: Dict[str, Any] = {}

    for tid in cohort["tids_sorted"]:
        tm = cohort["tid_to_meta"][tid]
        pdb_id = tm["pdb_id"]
        exp_rfl = v4_rfl[tid]
        if exp_rfl["pdb_id"] != pdb_id:
            raise RuntimeError(f"ERR_REF_LEDGER_PDB_MISMATCH_{tid}")

        entry_gz = refs_v4_dir / f"{pdb_id}.cif.gz"
        asm1_gz = refs_v4_dir / f"{pdb_id}-assembly1.cif.gz"
        clean_nat_cif = refs_v4_dir / f"{pdb_id}_ba1_clean.cif"
        for p in (entry_gz, asm1_gz, clean_nat_cif):
            ev4._assert_mode(p, 0o400)

        got_entry_sha = sha256_file(entry_gz)
        got_asm1_sha = sha256_file(asm1_gz)
        got_clean_sha = sha256_file(clean_nat_cif)
        if got_entry_sha != exp_rfl["entry_cif_fetch"]["sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_ENTRY_{tid}_{pdb_id}")
        if got_asm1_sha != exp_rfl["asm1_fetch"]["sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_ASM1_{tid}_{pdb_id}")
        if got_clean_sha != exp_rfl["clean_nat_cif_sha256"]:
            raise RuntimeError(f"ERR_FROZEN_REF_SHA_MISMATCH_CLEAN_{tid}_{pdb_id}")

        # Re-verify revision binding directly from frozen entry.cif.gz AND frozen assembly1.cif.gz (strictly read-only!)
        _epm, entry_rm = ev4.parse_cif_mod_parent_and_revisions_strict(entry_gz)
        _apm, asm1_rm = ev4.parse_cif_mod_parent_and_revisions_strict(asm1_gz)
        if asm1_rm != exp_rfl["nat_ba1_meta"]["cif_revision_meta"]:
            raise RuntimeError(f"ERR_FROZEN_REF_ASM1_REV_META_MISMATCH_{tid}_{pdb_id}")
        rev_chk = ev4.verify_cif_revision_binding_strict(
            entry_rm, expected_pdb_id=pdb_id, expected_revision_binding=tm["revision_binding"],
            asm1_rev_meta=asm1_rm,
        )
        nat_chains = ev4.extract_polymer_chains_from_cif(clean_nat_cif)
        st_nat = gemmi.read_structure(str(clean_nat_cif))
        nat_chain_order = [ch.name for ch in st_nat[0]]
        exp_chain_order = [c["clean_chain"] for c in exp_rfl["nat_ba1_meta"]["chains"]]
        if nat_chain_order != exp_chain_order:
            raise RuntimeError(f"ERR_FROZEN_REF_CHAIN_ORDER_MISMATCH_{tid}:{nat_chain_order}!={exp_chain_order}")

        bij_chk = ev4.verify_bijective_ba1_chain_assignment_strict(
            nat_chains, exp_rfl["nat_ba1_meta"]["chains"], cohort["mv_by_tid"][tid]["entities"],
        )
        if bij_chk["native_chain_equiv_class"] != exp_rfl["nat_ba1_meta"]["bijective_ba1_chain_check"]["native_chain_equiv_class"]:
            raise RuntimeError(f"ERR_FROZEN_REF_EQUIV_CLASS_MISMATCH_{tid}")

        nat_cpos: Dict[str, Optional[List[int]]] = {}
        cm_by_cid = {c["clean_chain"]: c for c in exp_rfl["nat_ba1_meta"]["chains"]}
        for cid, assign in bij_chk["assignments"].items():
            _, cp = ev4.resolve_exact_canonical_positions_from_label_seq(
                cm_by_cid[cid]["resolved_seq"], cm_by_cid[cid]["orig_label_seqs"], assign["canonical_seq"],
            )
            nat_cpos[cid] = cp

        ref_audit[tid] = {
            "pdb_id": pdb_id,
            "entry_cif_gz_sha256": got_entry_sha,
            "asm1_cif_gz_sha256": got_asm1_sha,
            "clean_nat_cif_sha256": got_clean_sha,
            "native_chain_order": nat_chain_order,
            "revision_binding_reverified": rev_chk["revision_binding_verified"],
            "bijective_equiv_class_reverified": True,
        }
        nat_info_by_tid[tid] = {
            "clean_nat_cif": clean_nat_cif,
            "nat_chains": nat_chains,
            "nat_equiv_class": bij_chk["native_chain_equiv_class"],
            "nat_cpos": nat_cpos,
        }

    return ref_audit, nat_info_by_tid


def run_addendum_v5_locked_once(
    blind_dir: Path,
    blind_audit_json: Path,
    refs_v4_dir: Path,
    out_dir: Path,
    batch_id: str,
) -> Dict[str, Any]:
    if os.getuid() != 0:
        raise RuntimeError("ERR_ADDENDUM_V5_MUST_RUN_AS_ROOT")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ERR_ADDENDUM_V5_MUST_HIDE_CUDA")

    # Verify ALL 17 pinned frozen anchors BEFORE acquiring lock!
    verified_shas: Dict[str, str] = {}
    for k, (p, exp) in PINNED_ANCHORS.items():
        got = sha256_file(p)
        if got != exp:
            raise RuntimeError(f"ERR_PINNED_ANCHOR_SHA_MISMATCH_{k}:{got}!={exp}")
        verified_shas[k] = got

    v4_lock = json.loads(PINNED_ANCHORS["eval_v4_lock"][0].read_text(encoding="utf-8"))
    if v4_lock.get("state") != "COMPLETED_ONCE" or v4_lock.get("report_sha256") != verified_shas["eval_v4_report"]:
        raise RuntimeError("ERR_EVAL_V4_LOCK_NOT_COMPLETED_ONCE")
    v4_rep = json.loads(PINNED_ANCHORS["eval_v4_report"][0].read_text(encoding="utf-8"))

    ev4 = load_verified_eval_v4_helpers()
    cohort = ev4.load_frozen_card6_cohort_metadata_production()
    aud, master = ev4.verify_all_pre_unseal_frozen_anchors(blind_dir, blind_audit_json, cohort)
    ref_audit, nat_info_by_tid = _verify_frozen_v4_refs_readonly(ev4, refs_v4_dir, v4_rep, cohort)

    # Acquire exclusive non-overridable global addendum lock BEFORE any worker call!
    this_script = Path(__file__).resolve()
    this_sha = sha256_file(this_script)
    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lock_path = FIXED_GLOBAL_ADDENDUM_V5_LOCK
    exec_state: Dict[str, Any] = {
        "schema": "phase5_card6_gate3c_global_addendum_v5_ledger",
        "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
        "batch_id": batch_id,
        "state": "IN_PROGRESS",
        "addendum_script_sha256": this_sha,
        "pinned_anchors_sha256": verified_shas,
        "paths": {"blind_dir": str(blind_dir), "refs_v4_dir": str(refs_v4_dir), "out_dir": str(out_dir)},
        "started_utc": started_utc,
        "first_worker_call_before_utc": None,
        "first_worker_call_after_utc": None,
        "finished_utc": None,
        "completed_tids": [],
        "report_sha256": None,
    }
    ev4._acquire_and_flush_single_exec_lock(lock_path, exec_state)

    t0 = time.perf_counter()
    raw_eval_inputs_by_tid: Dict[str, Any] = {}
    tmp_work = Path(tempfile.mkdtemp(prefix=".c6_addv5_work_", dir="/tmp"))
    os.chmod(tmp_work, 0o755)
    try:
        ev4_script = PINNED_ANCHORS["eval_v4_py"][0]
        for idx, tid in enumerate(cohort["tids_sorted"], start=1):
            tm = cohort["tid_to_meta"][tid]; pdb_id = tm["pdb_id"]; cl_id = tm["cluster_id"]
            print(f"[Card6 Addendum v5 {idx:02d}/12] Score {tid} ({pdb_id}, active={tm['target_m1_ge25_active_status']})", flush=True)
            t_pred_dir = tmp_work / f"pred_{tid}"
            t_pred_dir.mkdir(mode=0o755); os.chown(t_pred_dir, 65534, 65534)
            exp_p = subprocess.run(
                ["su", "-s", "/bin/bash", "nobody", "-c",
                 f"CUDA_VISIBLE_DEVICES='' {PROTENIX_PY} -I -B {ev4_script} --mode _export_pred_cifs_nobody --blind_dir {blind_dir} --target_id {tid} --out_dir {t_pred_dir}"],
                check=True, capture_output=True, text=True,
            )
            exp_meta = ev4.json_loads_strict(exp_p.stdout)
            tag_to_cif = {it["tag"]: Path(it["path"]) for it in exp_meta["pred_items"]}
            ninf = nat_info_by_tid[tid]

            if exec_state["first_worker_call_before_utc"] is None:
                exec_state["first_worker_call_before_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                ev4.atomic_replace_json_strict(lock_path, exec_state)

            dq_resp = run_dockq_worker_v3_offline(ninf["clean_nat_cif"], ninf["nat_equiv_class"], exp_meta["pred_items"])

            if exec_state["first_worker_call_after_utc"] is None:
                exec_state["first_worker_call_after_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                ev4.atomic_replace_json_strict(lock_path, exec_state)

            # Verify native self-check & expected PR interfaces match frozen eval_v4 100%!
            exp_t_v4 = v4_rep["per_target_evaluation"][tid]
            if dq_resp["native_self_check_ok"] != exp_t_v4["native_self_check_ok"] or dq_resp["expected_native_pr_interfaces"] != exp_t_v4["expected_native_pr_interfaces"]:
                raise RuntimeError(f"ERR_NATIVE_SELF_OR_EXPECTED_PR_DRIFT_{tid}")

            dq_batch = dq_resp["results"]
            trec = ev4.json_loads_strict((blind_dir / tid / f"{tid}_blind_lock_v3.json").read_text(encoding="utf-8"))
            v4_slots_map: Dict[str, Dict[str, Any]] = {}; samples_map: Dict[str, List[Dict[str, Any]]] = {}
            for ak in ev4.LOCKED_ARMS_4:
                m_tag, r_tag = ak.split("_")
                for sn in ev4.LOCKED_SETS_2:
                    grec = trec["arms"][m_tag]["sets"][sn]
                    v4_s: Dict[str, Any] = {}; s_out: List[Dict[str, Any]] = []
                    for s_i in range(5):
                        sa = grec["per_slot_audit"][s_i]
                        eok = bool(sa["raw_exec_ok"]) if r_tag == "RAW" else bool(sa["lrel_exec_ok"])
                        geom_d = sa["raw_geom"] if r_tag == "RAW" else sa["lrel_geom"]
                        g_feas = (bool(geom_d["feasible"]) if (eok and geom_d is not None) else None)
                        tag = f"{ak}__{sn}__s{s_i}"
                        if eok and tag in dq_batch:
                            dq = dq_batch[tag]; comp = bool(dq["complete_pr_interfaces"])
                            pr_dq = ev4.safe_fp64_or_none(dq.get("pr_dockq_equal")) if comp else None
                            n2p = dq.get("native_to_pred_chain_map", {})
                            fold = ev4.compute_fold_metrics_per_chain_and_bp_v2(
                                ev4.extract_polymer_chains_from_cif(tag_to_cif[tag]), ninf["nat_chains"], n2p,
                                nat_canon_pos_by_chain=ninf["nat_cpos"],
                            ) if n2p else {
                                "prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None,
                                "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None,
                                "rna_native_3d_bp_intrachain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                                "rna_native_3d_bp_interchain": {"status": "UNDEFINED_NO_CHAIN_MAP", "nat_bp_count": None, "pred_bp_count": None, "tp": None, "precision": None, "recall": None, "f1": None},
                                "per_chain": {},
                            }
                        else:
                            dq = {"complete_pr_interfaces": False, "reason": "SLOT_EXEC_FAILED", "native_to_pred_chain_map": {}, "pr_interfaces": {}, "pp_interfaces": {}}
                            comp = False; pr_dq = None
                            fold = {"prot_ca_rmsd_A": None, "prot_lddt_ca": None, "rna_c4p_rmsd_A": None, "rna_c1p_rmsd_A": None, "rna_tm_c3p_lnat": None, "rna_tm_c1p_lnat": None, "rna_lddt_c1p": None, "rna_native_3d_bp_intrachain": {"status": "SLOT_EXEC_FAILED", "f1": None}, "rna_native_3d_bp_interchain": {"status": "SLOT_EXEC_FAILED", "f1": None}, "per_chain": {}}
                        v4_s[str(s_i)] = {"exec_ok": eok, "geom_feasible": g_feas, "raw_rank_score": sa["raw_rank_score"], "complete_pr_dockq": pr_dq}
                        s_out.append({
                            "slot_idx": s_i, "exec_ok": eok, "raw_rank_score": sa["raw_rank_score"], "geom_feasible": g_feas,
                            "complete_pr_interfaces": comp, "dockq_reason": dq["reason"],
                            "expected_perm_budget_prod_cq_fact": dq.get("expected_perm_budget_prod_cq_fact"),
                            "n_valid_intraclass_bijections_evaluated": dq.get("n_valid_intraclass_bijections_evaluated"),
                            "pr_dockq_equal": pr_dq, "pr_fnat_equal": ev4.safe_fp64_or_none(dq.get("pr_fnat_equal")) if comp else None,
                            "pr_prec_equal": ev4.safe_fp64_or_none(dq.get("pr_prec_equal")) if comp else None,
                            "pr_irmsd_equal": ev4.safe_fp64_or_none(dq.get("pr_irmsd_equal")) if comp else None,
                            "pr_lrmsd_equal": ev4.safe_fp64_or_none(dq.get("pr_lrmsd_equal")) if comp else None,
                            "pr_interfaces": dq.get("pr_interfaces", {}), "pp_interfaces": dq.get("pp_interfaces", {}),
                            "native_to_pred_chain_map": dq.get("native_to_pred_chain_map", {}), "fold": fold,
                        })
                    v4_slots_map[f"{ak}_{sn}"] = v4_s; samples_map[f"{ak}_{sn}"] = s_out

            raw_eval_inputs_by_tid[tid] = {
                "target_header": {
                    "opaque_target_id": tid, "pdb_id": pdb_id, "cluster_id": cl_id,
                    "target_m1_ge25_active_status": tm["target_m1_ge25_active_status"], "total_ba1_len": tm["total_ba1_len"],
                    "weight_cluster_equal": ev4.frac_rec(ev4.Fraction(tm["weight_ce_exact"])),
                    "weight_target_equal": ev4.frac_rec(ev4.Fraction(tm["weight_te_exact"])),
                    "native_self_check_ok": dq_resp["native_self_check_ok"], "native_self_anomalies": dq_resp["native_self_anomalies"],
                    "expected_native_pr_interfaces": dq_resp["expected_native_pr_interfaces"],
                },
                "v4_slots": v4_slots_map, "samples": samples_map,
            }
            exec_state["completed_tids"].append(tid)
            ev4.atomic_replace_json_strict(lock_path, exec_state)
            shutil.rmtree(t_pred_dir, ignore_errors=True)

        finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_block = {
            "schema": "phase5_card6_gate3c_c6_1_post_hoc_addendum_v5",
            "post_hoc_status": "POST_HOC_EVALUATOR_BUGFIX_ADDENDUM_NOT_PRIMARY_UNSEALING",
            "original_locked_primary_receipt_preserved_untouched": verified_shas["eval_v4_report"],
            "batch_id": batch_id,
            "evaluation_state": "POST_HOC_ADDENDUM_COMPLETED_ONCE",
            "timestamps_utc": {
                "started_utc": started_utc,
                "first_worker_call_before_utc": exec_state["first_worker_call_before_utc"],
                "first_worker_call_after_utc": exec_state["first_worker_call_after_utc"],
                "finished_utc": finished_utc,
            },
            "total_addendum_wall_s": round(time.perf_counter() - t0, 3),
            "gate3b_blind_audit_slot_accounting": aud["slot_accounting"],
            "permanent_disclosures": {
                **v4_rep["permanent_disclosures"],
                "post_hoc_addendum_disclosure": "Post-hoc technical addendum proposed AFTER observing partial eval_v4 (14fc0ce3, D=2/3) results & missingness pattern; fixes ONLY dockq_worker cm dict key order to native n_chains; zero network, zero prediction changes, zero reference changes; NEVER replaces eval_v4 primary receipt.",
            },
            "verified_frozen_anchors": {**verified_shas, "addendum_script_v5_sha256": this_sha, "global_addendum_lock_path": str(lock_path)},
            "frozen_refs_v4_readonly_audit": ref_audit,
        }

        red_dir = tmp_work / "reduce_stage"; red_dir.mkdir(mode=0o755); os.chown(red_dir, 65534, 65534)
        red_in = red_dir / "reduce_in.json"
        cohort_ser = {k: v for k, v in cohort.items() if k != "mv_by_tid"}
        red_in.write_text(ev4.json_dumps_strict({"cohort": cohort_ser, "raw_eval_inputs_by_tid": raw_eval_inputs_by_tid, "meta_block": meta_block}), encoding="utf-8")
        os.chmod(red_in, 0o444)
        red_out = red_dir / "addendum_v5_reduced.json"
        subprocess.run(
            ["su", "-s", "/bin/bash", "nobody", "-c",
             f"CUDA_VISIBLE_DEVICES='' {PROTENIX_PY} -I -B {ev4_script} --mode _reduce_stats_nobody --reduce_in {red_in} --reduce_out {red_out}"],
            check=True, capture_output=True, text=True,
        )
        rep = ev4.json_loads_strict(red_out.read_text(encoding="utf-8"))

        # MANDATORY ZERO-DRIFT RECONCILIATION AGAINST FROZEN eval_v4 (14fc0ce3)!
        recon = reconcile_addendum_against_eval_v4(rep, v4_rep)
        rep["reconciliation_against_eval_v4"] = recon
        rep["side_by_side_vs_eval_v4"] = {
            "eval_v4_primary_M1_LREL_vs_M0_LREL_CE": {
                k: v4_rep["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"][k]
                for k in ("D", "A", "A_over_D", "exact_admissible_range", "nine_cell_counts")
            },
            "addendum_v5_M1_LREL_vs_M0_LREL_CE": {
                k: rep["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"][k]
                for k in ("D", "A", "A_over_D", "exact_admissible_range", "nine_cell_counts")
            },
            "eval_v4_M0_LREL_vs_M0_RAW_CE": {
                k: v4_rep["secondary_binary_contrasts_Y_prim"]["M0_LREL_vs_M0_RAW"]["cluster_equal"][k]
                for k in ("D", "A", "A_over_D", "exact_admissible_range", "nine_cell_counts")
            },
            "addendum_v5_M0_LREL_vs_M0_RAW_CE": {
                k: rep["secondary_binary_contrasts_Y_prim"]["M0_LREL_vs_M0_RAW"]["cluster_equal"][k]
                for k in ("D", "A", "A_over_D", "exact_admissible_range", "nine_cell_counts")
            },
        }

        ev4._assert_mode(refs_v4_dir, 0o500)
        out_p = out_dir / "card6_gate3c_c6_1_post_hoc_addendum_v5_root.json"
        out_sha = ev4.write_json_strict_atomic(out_p, rep)
        exec_state["state"] = "COMPLETED_ONCE"
        exec_state["finished_utc"] = finished_utc
        exec_state["report_sha256"] = out_sha
        exec_state["reconciliation_status"] = recon["reconciliation_status"]
        exec_state["n_pp_diagnostic_key_diffs"] = recon["n_pp_diagnostic_key_diffs"]
        ev4.atomic_replace_json_strict(lock_path, exec_state)
        print(f"CARD6_POST_HOC_ADDENDUM_V5_DONE sha={out_sha} wall={rep['total_addendum_wall_s']}s recon={recon['reconciliation_status']} pp_diffs={recon['n_pp_diagnostic_key_diffs']}", flush=True)
        return rep
    except Exception as exc:
        exec_state["state"] = "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"
        exec_state["error"] = repr(exc)
        exec_state["halted_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ev4.atomic_replace_json_strict(lock_path, exec_state)
        raise
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def run_synthetic_addendum_e2e_test(out_dir: Path) -> Dict[str, Any]:
    """
    100% OFFLINE, ZERO REAL DATA synthetic end-to-end addendum rehearsal (`nobody`, `-I -B`, zero GPU):
      1. Proves network is hard-blocked;
      2. Exercises synthetic 2-target addendum (T01 PPR w/ reversed PP class + T02 RNA-first):
         - worker_v2 gives T01 valid (PP='B:A') & T02 INCOMPLETE;
         - worker_v3 reconciles T01 100% identically on PR/map/fold/J while logging PP key diff 'B:A -> A:B',
           AND recovers T02 complete valid PR-DockQ!
      3. Proves tampered PR score triggers `ERR_ADDENDUM_RECONCILIATION_DRIFT`;
      4. Proves exclusive lock rejects repeat start after BOTH `COMPLETED_ONCE` AND `HALTED_ERROR`!
    """
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise RuntimeError(f"ERR_SYNTH_ADDENDUM_TEST_MUST_BE_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("ERR_SYNTH_ADDENDUM_TEST_MUST_HIDE_CUDA")

    t0 = time.perf_counter()
    # 1. Verify hard network block
    net_blocked = False
    try:
        socket.socket()
    except RuntimeError as e:
        net_blocked = "ERR_ADDENDUM_NETWORK_FORBIDDEN" in str(e)
    assert net_blocked is True

    ev4 = load_verified_eval_v4_helpers()
    fetch_blocked = False
    try:
        ev4.fetch_via_clash_proxy("https://example.invalid", Path("/tmp/nope"))
    except RuntimeError as e:
        fetch_blocked = "ERR_ADDENDUM_NETWORK_FORBIDDEN" in str(e)
    assert fetch_blocked is True

    with tempfile.TemporaryDirectory(prefix="c6_addv5_ut_", dir=str(out_dir)) as td_s:
        td = Path(td_s)

        # 2. Exclusive lock duplicate & halted rejection proof
        lk1 = td / "lock_done.json"
        ev4._acquire_and_flush_single_exec_lock(lk1, {"state": "IN_PROGRESS"})
        ev4.atomic_replace_json_strict(lk1, {"state": "COMPLETED_ONCE"})
        lk1_sha = sha256_file(lk1)
        dup_done_blocked = False
        try:
            ev4._acquire_and_flush_single_exec_lock(lk1, {"state": "IN_PROGRESS"})
        except RuntimeError as e:
            dup_done_blocked = "ALREADY_EXISTS" in str(e)
        assert dup_done_blocked and sha256_file(lk1) == lk1_sha

        lk2 = td / "lock_halt.json"
        ev4._acquire_and_flush_single_exec_lock(lk2, {"state": "IN_PROGRESS"})
        ev4.atomic_replace_json_strict(lk2, {"state": "HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"})
        lk2_sha = sha256_file(lk2)
        dup_halt_blocked = False
        try:
            ev4._acquire_and_flush_single_exec_lock(lk2, {"state": "IN_PROGRESS"})
        except RuntimeError as e:
            dup_halt_blocked = "ALREADY_EXISTS" in str(e)
        assert dup_halt_blocked and sha256_file(lk2) == lk2_sha

        # 3. Build 2 synthetic complexes: T01 (PPR, cls(B) < cls(A)) & T02 (RNA-first A:R, B:P)
        def _mk_cif(dst: Path, specs: Sequence[Tuple[str, str, int, Tuple[float, float, float]]]) -> None:
            st = gemmi.Structure(); st.name = "SYN"; m = gemmi.Model("1")
            for cid, ctype, nres, (ox, oy, oz) in specs:
                ch = gemmi.Chain(cid)
                for r_i in range(1, nres + 1):
                    res = gemmi.Residue(); res.name = "A" if ctype == "RNA" else "ALA"
                    res.seqid = gemmi.SeqId(r_i, " "); res.subchain = cid; res.label_seq = r_i; res.entity_type = gemmi.EntityType.Polymer
                    y = oy + (r_i - 1) * 3.8
                    atoms = (("P",-1.5,0,0),("O5'",-0.8,0,0),("C5'",-0.2,0.4,0),("C4'",0.3,0.9,0),("C3'",0.8,0.1,0),("O3'",1.4,-0.3,0),("C1'",0.0,1.2,0)) if ctype == "RNA" else (("N",-1.0,0,0),("CA",0,0,0),("C",1.0,0.4,0),("O",1.2,1.2,0),("CB",0,-0.8,1.0))
                    for an, dx, dy, dz in atoms:
                        a = gemmi.Atom(); a.name = an; a.element = gemmi.Element(an[0]); a.pos = gemmi.Position(ox+dx, y+dy, oz+dz); a.occ = 1.0; a.b_iso = 20.0; res.add_atom(a)
                    ch.add_residue(res)
                m.add_chain(ch)
            st.add_model(m); st.setup_entities(); st.assign_serial_numbers(); st.make_mmcif_document().write_file(str(dst))

        t1_nat = td / "t1_nat.cif"; t1_pred = td / "t1_pred.cif"
        _mk_cif(t1_nat, [("A", "PROT", 10, (0, 0, 0)), ("B", "PROT", 9, (4.2, 0, 0)), ("C", "RNA", 8, (2.1, 0, 4.0))])
        _mk_cif(t1_pred, [("A", "PROT", 10, (0, 0, 0)), ("B", "PROT", 9, (4.2, 0, 0)), ("C", "RNA", 8, (2.1, 0, 4.0))])
        cls_t1 = {"A": "PROT:zzz", "B": "PROT:aaa", "C": "RNA:r1"}

        t2_nat = td / "t2_nat.cif"; t2_pred = td / "t2_pred.cif"
        _mk_cif(t2_nat, [("A", "RNA", 8, (0, 0, 0)), ("B", "PROT", 10, (4.2, 0, 0))])
        _mk_cif(t2_pred, [("A", "PROT", 10, (4.2, 0, 0)), ("B", "RNA", 8, (0, 0, 0))])
        cls_t2_nat = {"A": "RNA:r2", "B": "PROT:p2"}; cls_t2_pred = {"A": "PROT:p2", "B": "RNA:r2"}

        w2_p, w2_s = PINNED_ANCHORS["dockq_worker_v2_py"]
        w3_p, w3_s = PINNED_ANCHORS["dockq_worker_v3_py"]
        r_t1_v2 = run_dockq_worker_v3_offline(t1_nat, cls_t1, [{"tag": "s0", "path": str(t1_pred), "pred_chain_equiv_class": cls_t1}], worker_path=w2_p, expected_worker_sha=w2_s)["results"]["s0"]
        r_t1_v3 = run_dockq_worker_v3_offline(t1_nat, cls_t1, [{"tag": "s0", "path": str(t1_pred), "pred_chain_equiv_class": cls_t1}], worker_path=w3_p, expected_worker_sha=w3_s)["results"]["s0"]
        r_t2_v2 = run_dockq_worker_v3_offline(t2_nat, cls_t2_nat, [{"tag": "s0", "path": str(t2_pred), "pred_chain_equiv_class": cls_t2_pred}], worker_path=w2_p, expected_worker_sha=w2_s)["results"]["s0"]
        r_t2_v3 = run_dockq_worker_v3_offline(t2_nat, cls_t2_nat, [{"tag": "s0", "path": str(t2_pred), "pred_chain_equiv_class": cls_t2_pred}], worker_path=w3_p, expected_worker_sha=w3_s)["results"]["s0"]

        assert r_t1_v2["complete_pr_interfaces"] and r_t1_v3["complete_pr_interfaces"]
        assert (not r_t2_v2["complete_pr_interfaces"]) and r_t2_v3["complete_pr_interfaces"]

        def _mk_rep(rt1: Dict[str, Any], rt2: Dict[str, Any]) -> Dict[str, Any]:
            def _mk_t(r: Dict[str, Any]) -> Dict[str, Any]:
                ok = bool(r["complete_pr_interfaces"])
                samp = {
                    "exec_ok": True, "geom_feasible": True, "raw_rank_score": 0.9,
                    "complete_pr_interfaces": ok, "dockq_reason": r["reason"],
                    "pr_dockq_equal": r["pr_dockq_equal"], "pr_fnat_equal": r["pr_fnat_equal"],
                    "pr_prec_equal": r["pr_prec_equal"], "pr_irmsd_equal": r["pr_irmsd_equal"],
                    "pr_lrmsd_equal": r["pr_lrmsd_equal"], "pr_interfaces": r["pr_interfaces"],
                    "pp_interfaces": r["pp_interfaces"], "native_to_pred_chain_map": r["native_to_pred_chain_map"],
                    "fold": {"ok": ok},
                }
                st = {"J": 1, "selected_slot": 0, "raw_unconstrained_top1_slot": 0, "Y_set": (1 if ok else None), "Y_raw_set": (1 if ok else None), "disposition": ("DELIVERED_PASS" if ok else "DELIVERED_EVAL_INCOMPLETE"), "samples": [samp]}
                arm = {"J_target": 1, "Y_prim": (1 if ok else None), "Y_raw": (1 if ok else None), "sets": {"u": st, "v": st}}
                return {"arms": {ak: arm for ak in ("M0_RAW", "M0_LREL", "M1_RAW", "M1_LREL")}}
            return {"per_target_evaluation": {"T01": _mk_t(rt1), "T02": _mk_t(rt2)}}

        syn_v4 = _mk_rep(r_t1_v2, r_t2_v2)
        syn_v5 = _mk_rep(r_t1_v3, r_t2_v3)
        recon = reconcile_addendum_against_eval_v4(syn_v5, syn_v4, orig_valid_tids=("T01",), all_tids=("T01", "T02"))
        assert recon["reconciliation_status"] == "EXACT_ZERO_DRIFT_VERIFIED"
        assert recon["n_pr_mapping_fold_selection_J_drifts"] == 0
        assert recon["n_pp_diagnostic_key_diffs"] == 8  # 4 arms x 2 sets x 1 slot: B:A -> A:B!

        # 4. Tampered PR drift on T01 MUST raise ERR_ADDENDUM_RECONCILIATION_DRIFT!
        syn_tampered = json.loads(json.dumps(syn_v5))
        syn_tampered["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pr_dockq_equal"] = 0.50
        drift_caught = False
        try:
            reconcile_addendum_against_eval_v4(syn_tampered, syn_v4, orig_valid_tids=("T01",), all_tids=("T01", "T02"))
        except RuntimeError as e:
            drift_caught = "ERR_ADDENDUM_RECONCILIATION_DRIFT" in str(e)
        assert drift_caught is True

        # 5. Tampered frozen reference SHA inside `_verify_frozen_v4_refs_readonly` MUST raise ERR_FROZEN_REF_SHA_MISMATCH!
        s_refs = td / "fake_refs_v4"
        s_refs.mkdir(mode=0o700)
        (s_refs / "9SYN.cif.gz").write_bytes(b"entry_bytes"); os.chmod(s_refs / "9SYN.cif.gz", 0o400)
        (s_refs / "9SYN-assembly1.cif.gz").write_bytes(b"asm1_bytes"); os.chmod(s_refs / "9SYN-assembly1.cif.gz", 0o400)
        (s_refs / "9SYN_ba1_clean.cif").write_bytes(b"TAMPERED_CLEAN"); os.chmod(s_refs / "9SYN_ba1_clean.cif", 0o400)
        os.chmod(s_refs, 0o500)
        tamper_ref_caught = False
        try:
            _verify_frozen_v4_refs_readonly(
                ev4, s_refs,
                {"reference_fetch_ledger": {"T01": {"pdb_id": "9SYN", "entry_cif_fetch": {"sha256": sha256_file(s_refs / "9SYN.cif.gz")}, "asm1_fetch": {"sha256": sha256_file(s_refs / "9SYN-assembly1.cif.gz")}, "clean_nat_cif_sha256": "0" * 64}}},
                {"tids_sorted": ["T01"], "tid_to_meta": {"T01": {"pdb_id": "9SYN"}}},
            )
        except RuntimeError as e:
            tamper_ref_caught = "ERR_FROZEN_REF_SHA_MISMATCH_CLEAN" in str(e)
        finally:
            os.chmod(s_refs, 0o700)
        assert tamper_ref_caught is True

    return {
        "schema": "phase5_card6_addendum_v5_synth_e2e_test",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "zero_real_card6_files_touched": True,
        "lock_duplicate_done_and_halt_rejected": True,
        "synth_t1_ppr_reconciled_zero_pr_drift": True,
        "synth_t1_pp_key_diffs_logged": recon["n_pp_diagnostic_key_diffs"],
        "synth_t2_rna_first_recovered_pr_dockq": r_t2_v3["pr_dockq_equal"],
        "tampered_pr_drift_caught": True,
        "tampered_frozen_ref_sha_caught": True,
        "worker_v3_sha256": w3_s,
        "ALL_ADDENDUM_V5_SYNTH_E2E_CHECKS_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic_addendum_e2e_test", "run_addendum_v5_locked_once"), required=True)
    ap.add_argument("--confirm_post_hoc_addendum_authorized", action="store_true")
    ap.add_argument("--blind_dir", default="")
    ap.add_argument("--blind_audit_json", default="")
    ap.add_argument("--refs_v4_dir", default="")
    ap.add_argument("--batch_id", default="PHASE5_CARD6_C6_1_POST_HOC_ADDENDUM_V5_20261231")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    if args.mode == "synthetic_addendum_e2e_test":
        rep = run_synthetic_addendum_e2e_test(out_dir)
        out_p = out_dir / "card6_addendum_v5_synth_e2e_test_nobody.json"
        out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"CARD6_ADDENDUM_V5_SYNTH_E2E_OK sha256={sha256_file(out_p)}")
    else:
        if not args.confirm_post_hoc_addendum_authorized:
            raise RuntimeError("ERR_MISSING_CONFIRM_POST_HOC_ADDENDUM_AUTHORIZED_FLAG")
        assert args.blind_dir and args.blind_audit_json and args.refs_v4_dir
        run_addendum_v5_locked_once(
            Path(args.blind_dir), Path(args.blind_audit_json), Path(args.refs_v4_dir), out_dir, str(args.batch_id),
        )


if __name__ == "__main__":
    main()
