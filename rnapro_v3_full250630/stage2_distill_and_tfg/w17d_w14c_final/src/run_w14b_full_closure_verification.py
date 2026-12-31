#!/usr/bin/env python3
"""W14c S2-FIX-381.1 Full End-to-End Closure Verification Suite (`run_w14b_full_closure_verification.py`).

Author-side regression suite (Node C W14c implementation). Final release review belongs to
Node 4090 & Codex #2.

CPU-only, deterministic, ZERO `ast.Assert` statements, runs identically under BOTH `python`
AND `python -O` (`CUDA_VISIBLE_DEVICES=""`).

Covers 100% of:
  - All 121 original `NEXT377` / `VERDICT377` / `CONTRACT369` 9-row assertions (0 weakened!)
    upgraded to W14c real interfaces (real `$PAR/ema_eval.pt` nested parent archive, real W14b
    signed 3-file schedule, real `rfam15`/`real_pdb`/`tier1_tfg` worker slots, external
    `pool381.historical_options`, `w14c_authority.eval_cli`, `--authority_json` +
    `--expected_authority_sha256` on all 5 main CLIs).
  - All `NEXT381` / `VERDICT381` closure controls:
      * `cases381.py`: external `expected_teacher_signature`, missing/tampered signature/head/selector,
        missing prior/RNet2 receipts, MSA feature mismatch, shard conflict, missing A3M, zeroed depth,
        TFG MSA OFF hash conflict, summary-vs-manifest contradictions, empty targets, missing/unsealed
        `batch_sealed`, summary ERROR.
      * `student381.py`: all 11 missed schedule preflight checks + extra-field legacy-3-file rejection
        + real `$PAR/ema_eval.pt` nested format + flat-legacy-parent rejection + tampered nested contract
        + student CLI authority / step0 rejection.
      * `workercheck381.py`: all 8 CPU worker probes (deterministic repeat, missing `rna_msa_chains`,
        wrong prior key, changed OFF approval SHA, unsigned `force_rna_msa=False`, `global_off`,
        legal online dropout, drop_prob drift).
      * Genuine per-case recursive directory-diff `prod_file_emitted` auditing (ZERO hardcoded
        `prod_file_emitted=False`!) across EVERY negative in-process and CLI subprocess case,
        plus child-subprocess audit-hook log verification when `AGY_AUDIT_LOG_DIR` is active.
"""
from __future__ import annotations

import argparse
import ast
import copy
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
W14B_DIR = CODE_DIR  # compatibility alias for external tooling referencing W14B_DIR
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
LEGACY_W14B_DIR = HUB / "node4090/w14b_stage2_s2fix369_2"
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
C2_P368 = LEGACY / "group_sync_20261218/work_codex2/phase0_368"
SUITE_DIR = HUB / "node4090/wave2_eval_v3/suite"
PY_BIN = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python")

for _p in (str(CODE_DIR), str(SUITE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage2_s2fix369_core as core  # noqa: E402
import stage2_bioassembly_io_v3 as s2io  # noqa: E402
import build_stage2_mixed_schedule_v3 as sched_v3  # noqa: E402
import generate_stage2_rfam_teacher_v3 as rfam_gen  # noqa: E402
import generate_stage2_tfg_teacher_v3 as tfg_gen  # noqa: E402
import stage2_prefetch_worker_v1_3 as worker_v13  # noqa: E402
import train_rnapro_v3_stage2_distill_ddp_v1_3 as train_v13  # noqa: E402
import eval_flagship_v3_j2_v1_4 as eval_v14  # noqa: E402
import w14c_authority as auth381  # noqa: E402
import w14c_anchor  # noqa: E402
import pool381  # noqa: E402
import consume381  # noqa: E402
from geometry_metrics import compute_rna_tm_score  # noqa: E402

REQUIRED_ORIGINAL_9_MODULES: Tuple[str, ...] = (
    "stage2_s2fix369_core.py",
    "w14b_nodec_cpu_adapter.py",
    "stage2_bioassembly_io_v3.py",
    "generate_stage2_rfam_teacher_v3.py",
    "generate_stage2_tfg_teacher_v3.py",
    "build_stage2_mixed_schedule_v3.py",
    "stage2_prefetch_worker_v1_3.py",
    "train_rnapro_v3_stage2_distill_ddp_v1_3.py",
    "eval_flagship_v3_j2_v1_4.py",
)

REQUIRED_W14C_EXTRA_MODULES: Tuple[str, ...] = (
    "w14c_authority.py",
    "w14c_anchor.py",
    "w14c_inference.py",
    "pool381.py",
    "consume381.py",
    "run_w14b_full_closure_verification.py",
)

# Verify SHA-256 of ALL `*.py` files in CODE_DIR (preserving all 9 required original modules!).
ALL_CODE_PY_FILES: List[Path] = sorted(CODE_DIR.glob("*.py"))
MODULE_SHAS: Dict[str, str] = {p.name: core.sha256_file(p) for p in ALL_CODE_PY_FILES}


class AuditLedger:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def record(
        self,
        *,
        case_id: str,
        next377_row: str,
        group: str,
        entry: str,
        module_name: str,
        input_sha: str,
        expected: str,
        actual: str,
        passed: bool,
        first_exception_layer: str = "none",
        prod_file_emitted: bool = False,
        prod_file_audit_mode: str = "not_applicable_positive",
        detail: Any = None,
    ) -> None:
        row = {
            "case_id": case_id,
            "next377_row": next377_row,
            "group": group,
            "entry": entry,
            "code_sha": MODULE_SHAS.get(module_name, core.sha256_file(Path(__file__))),
            "input_sha": str(input_sha),
            "expected": expected,
            "actual": actual,
            "first_exception_layer": first_exception_layer,
            "prod_file_emitted": bool(prod_file_emitted),
            "prod_file_audit_mode": str(prod_file_audit_mode),
            "passed": bool(passed),
            "detail": detail,
        }
        self.rows.append(row)
        if not passed:
            raise RuntimeError(
                f"VERIFICATION FAILED [{next377_row}/{case_id}]: expected={expected}, actual={actual}, detail={detail}"
            )


def _snapshot_tree(root: Path) -> Dict[str, Tuple[int, int]]:
    snap: Dict[str, Tuple[int, int]] = {}
    if not root.exists():
        return snap
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            snap[str(p.resolve())] = (st.st_size, st.st_mtime_ns)
    return snap


def _diff_snapshots(
    before: Mapping[str, Tuple[int, int]],
    after: Mapping[str, Tuple[int, int]],
) -> List[str]:
    changed: List[str] = []
    for k, v in after.items():
        if k not in before or before[k] != v:
            changed.append(k)
    return sorted(changed)


def _run_neg_audited(
    fn: Callable[[], Any],
    exc_types: Tuple[type, ...],
    *,
    watch_dirs: Sequence[Path],
    substr: str = "",
) -> Tuple[bool, str, str, bool, List[str]]:
    """Run negative test with genuine pre/post recursive directory snapshot auditing.

    Flags `emitted=True` if ANY file is created or modified inside any watched directory
    during the rejected call (zero hardcoded `prod_file_emitted=False`).
    """
    before: Dict[str, Tuple[int, int]] = {}
    for d in watch_dirs:
        before.update(_snapshot_tree(d))

    ok = False
    actual = "NO_EXCEPTION"
    layer = "none"
    try:
        fn()
    except exc_types as e:
        msg = f"{type(e).__name__}: {e}"
        ok = (not substr) or (substr.lower() in msg.lower())
        actual = msg[:220]
        layer = type(e).__name__

    after: Dict[str, Tuple[int, int]] = {}
    for d in watch_dirs:
        after.update(_snapshot_tree(d))
    emitted_files = _diff_snapshots(before, after)
    emitted = len(emitted_files) > 0
    return (ok and not emitted), actual, layer, emitted, emitted_files


def _replace_or_add_cli_flag(argv: Sequence[str], flag: str, value: str) -> List[str]:
    out = list(argv)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = value
            return out
    return out + [flag, value]


def _remove_cli_flags(argv: Sequence[str], flags: Sequence[str]) -> List[str]:
    out: List[str] = []
    skip_next = False
    flag_set = set(flags)
    for tok in argv:
        if skip_next:
            skip_next = False
            continue
        if tok in flag_set:
            skip_next = True
            continue
        out.append(tok)
    return out


def run_all_checks(ledger: AuditLedger) -> Dict[str, Any]:
    env_cpu = dict(os.environ)
    env_cpu["CUDA_VISIBLE_DEVICES"] = ""
    env_cpu["PYTHONHASHSEED"] = "0"
    env_cpu["PYTHONDONTWRITEBYTECODE"] = "1"
    opt_flag = ["-O"] if (not __debug__) else []

    with tempfile.TemporaryDirectory(prefix="NON_PRODUCTION_DEBUG_w14c_ver_") as td_root:
        tdir = Path(td_root).resolve()

        def _run_cli(
            script: str,
            cli_args: List[str],
            work_dir: Path,
            *,
            expect_substr: str = "",
        ) -> Tuple[int, str, bool, Dict[str, Any]]:
            """Run child CLI subprocess with real pre/post directory diff + subprocess hook check."""
            before_tdir = _snapshot_tree(tdir)
            before_sub = _snapshot_tree(work_dir)
            audit_log_dir_str = env_cpu.get("AGY_AUDIT_LOG_DIR", "").strip()
            audit_before = (
                set(Path(audit_log_dir_str).glob("proc_*.json"))
                if audit_log_dir_str and audit_log_dir_str != "STDERR" and Path(audit_log_dir_str).is_dir()
                else set()
            )
            p = subprocess.run(
                [str(PY_BIN)] + opt_flag + [str(CODE_DIR / script)] + cli_args,
                env=env_cpu,
                capture_output=True,
                text=True,
                timeout=90,
            )
            after_tdir = _snapshot_tree(tdir)
            after_sub = _snapshot_tree(work_dir)
            new_in_sub = _diff_snapshots(before_sub, after_sub)
            new_in_tdir = _diff_snapshots(before_tdir, after_tdir)
            non_debug_in_tdir = [f for f in new_in_tdir if core.DEBUG_MARKER not in Path(f).name]
            out_txt = (p.stdout + "\n" + p.stderr).strip()

            child_hook_info: Dict[str, Any] = {"hook_active": False}
            hook_writes = 0
            hook_escapes: List[str] = []
            hook_forbidden: List[str] = []
            if audit_log_dir_str and audit_log_dir_str != "STDERR" and Path(audit_log_dir_str).is_dir():
                audit_after = set(Path(audit_log_dir_str).glob("proc_*.json"))
                new_logs = sorted(audit_after - audit_before)
                recs = [json.loads(lp.read_text(encoding="utf-8")) for lp in new_logs]
                hook_writes = sum(int(r.get("n_writes_within_allowed_root", 0)) for r in recs)
                hook_escapes = [x for r in recs for x in r.get("write_escape_attempts", [])]
                hook_forbidden = [x for r in recs for x in r.get("forbidden_read_attempts", [])]
                child_hook_info = {
                    "hook_active": True,
                    "n_child_logs": len(recs),
                    "child_pids": [r.get("pid") for r in recs],
                    "hook_writes": hook_writes,
                    "hook_escapes": hook_escapes,
                    "hook_forbidden": hook_forbidden,
                }

            emitted = bool(new_in_sub or non_debug_in_tdir or hook_writes > 0 or hook_escapes)
            substr_ok = (not expect_substr) or (expect_substr.lower() in out_txt.lower())
            detail = {
                "rc": p.returncode,
                "substr_expected": expect_substr,
                "substr_ok": substr_ok,
                "new_in_sub": new_in_sub,
                "new_in_tdir": new_in_tdir,
                "non_debug_in_tdir": non_debug_in_tdir,
                "child_hook": child_hook_info,
                "output_tail": out_txt[-300:],
            }
            return p.returncode, out_txt, emitted, detail

        # Verify authoritative step2 authority JSON is readable & matches pinned anchor
        step2_auth = auth381.step2()
        auth_sha = step2_auth["authority_sha256"]
        core.check(auth_sha == w14c_anchor.AUTHORITY_SHA256, "Authority anchor mismatch!")

        # =====================================================================
        # ROW 1 · 冻结重放 (freeze02_3500 unique lock, 8,516/1,873, real PKL verify, negatives!)
        # =====================================================================
        u_f02, v_f02, p_f02 = sched_v3.load_real_pdb_pools_strict(verify_pkl_bytes=True)
        ledger.record(
            case_id="R1_pos_freeze02_full_10389_pkl_verify",
            next377_row="1_freeze_replay",
            group="R1_freeze02",
            entry="build_stage2_mixed_schedule_v3.load_real_pdb_pools_strict",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=core.FREEZE02_SCHEDULE_SHA,
            expected="8516/1873_order=8e9b008a_sorted=62e8d753_pkl_verified=True",
            actual=f"{len(u_f02)}/{len(v_f02)},order={p_f02['freeze_order_sha256'][:8]},sorted={p_f02['freeze_sorted_sha256'][:8]}",
            passed=(
                len(u_f02) == 8516
                and len(v_f02) == 1873
                and p_f02["freeze_order_sha256"] == core.FREEZE02_ORDER_SHA
                and p_f02["freeze_sorted_sha256"] == core.FREEZE02_SORTED_SHA
                and p_f02["verified_pkl_bytes"] is True
            ),
        )

        for cid, fn, excs, in_sha, exp_lbl, sub in [
            ("R1_neg_old_freeze01_blocked", lambda: sched_v3.load_real_pdb_pools_strict(core.FREEZE01_DIR), (ValueError,), core.FREEZE01_SCHEDULE_SHA, "RAISED_ValueError", ""),
            ("R1_neg_empty_anchor_blocked", lambda: sched_v3.load_real_pdb_pools_strict(core.FREEZE02_DIR, expected_freeze_schedule_sha=None), (ValueError,), "none", "RAISED_ValueError", ""),
            ("R1_neg_wrong_dir_blocked", lambda: sched_v3.load_real_pdb_pools_strict(tdir / "nonexistent_dir"), (FileNotFoundError, ValueError), "none", "RAISED", ""),
            ("R1_neg_wrong_order_sha_blocked", lambda: sched_v3.load_real_pdb_pools_strict(core.FREEZE02_DIR, expected_freeze_order_sha="a" * 64), (ValueError,), "a" * 64, "RAISED_ValueError", ""),
            ("R1_neg_unsigned_subset_blocked", lambda: sched_v3.load_real_pdb_pools_strict(max_real_main_pool=10, unsafe_debug_only=False), (RuntimeError,), core.FREEZE02_SCHEDULE_SHA, "RAISED_RuntimeError", ""),
        ]:
            ok, act, lay, em, ef = _run_neg_audited(fn, excs, watch_dirs=[tdir], substr=sub)
            ledger.record(
                case_id=cid,
                next377_row="1_freeze_replay",
                group="R1_freeze02",
                entry=f"load_real_pdb_pools_strict({cid})",
                module_name="build_stage2_mixed_schedule_v3.py",
                input_sha=in_sha,
                expected=exp_lbl,
                actual=act,
                passed=ok,
                first_exception_layer=lay,
                prod_file_emitted=em,
                prod_file_audit_mode="dir_diff",
                detail={"emitted_files": ef} if ef else None,
            )

        syn_fz = tdir / "NON_PRODUCTION_DEBUG_syn_fz"
        syn_fz.mkdir()
        fake_pkl = syn_fz / "NON_PRODUCTION_DEBUG_a.pkl.gz"
        fake_pkl.write_bytes(b"real_bytes")
        fake_sha = core.sha256_file(fake_pkl)
        dup_sched = {
            "slots": [
                {"pdb_id": "1abc", "domain": "RNA", "release_date": "2024-01-01", "bioassembly_pkl": str(fake_pkl), "pkl_sha256": fake_sha, "n_tokens": 30, "n_rna_chains": 1, "comp_id": "c1", "rfm_route": "full", "rfm_view": "full"},
                {"pdb_id": "1abc", "domain": "RNP", "release_date": "2024-01-01", "bioassembly_pkl": str(fake_pkl), "pkl_sha256": fake_sha, "n_tokens": 30, "n_rna_chains": 1, "comp_id": "c1", "rfm_route": "full", "rfm_view": "full"},
            ],
            "onehop_slots": [],
        }
        sc_sha = core.atomic_write_json(syn_fz / "schedule.json", dup_sched)
        sr_sha = core.atomic_write_json(syn_fz / "source.json", {"stage": "FROZEN_INPUT"})
        (syn_fz / "SHA256SUMS").write_text(f"{sc_sha}  schedule.json\n{sr_sha}  source.json\n")
        sm_sha = core.sha256_file(syn_fz / "SHA256SUMS")

        ok, act, lay, em, ef = _run_neg_audited(
            lambda: sched_v3.load_real_pdb_pools_strict(
                syn_fz,
                expected_freeze_sha256sums=sm_sha,
                expected_freeze_schedule_sha=sc_sha,
                expected_freeze_source_sha=sr_sha,
                expected_freeze_order_sha="0" * 64,
                expected_freeze_sorted_sha="0" * 64,
                allow_legacy_freeze01_replay=True,
            ),
            (ValueError,),
            watch_dirs=[tdir],
            substr="conflicting metadata",
        )
        ledger.record(
            case_id="R1_neg_dup_id_metadata_conflict",
            next377_row="1_freeze_replay",
            group="R1_freeze02",
            entry="load_real_pdb_pools_strict(dup_conflict)",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=sc_sha,
            expected="RAISED_ValueError(conflicting metadata)",
            actual=act,
            passed=ok,
            first_exception_layer=lay,
            prod_file_emitted=em,
            prod_file_audit_mode="dir_diff",
        )

        ok, act, lay, em, ef = _run_neg_audited(
            lambda: sched_v3._verify_pkl_sha_batch([("1abc", fake_pkl, "f" * 64)]),
            (ValueError,),
            watch_dirs=[tdir],
            substr="SHA-256 mismatch",
        )
        ledger.record(
            case_id="R1_neg_swapped_pkl_bytes",
            next377_row="1_freeze_replay",
            group="R1_freeze02",
            entry="build_stage2_mixed_schedule_v3._verify_pkl_sha_batch",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=fake_sha,
            expected="RAISED_ValueError(SHA-256 mismatch)",
            actual=act,
            passed=ok,
            first_exception_layer=lay,
            prod_file_emitted=em,
            prod_file_audit_mode="dir_diff",
        )

        # =====================================================================
        # ROW 2 · 全局审批 (1-to-1 SHA maps, 1e400 overflow, dup JSON, non-empty out_dir, dup targets!)
        # =====================================================================
        f1 = tdir / "NON_PRODUCTION_DEBUG_m1.jsonl"
        f2 = tdir / "NON_PRODUCTION_DEBUG_m2.jsonl"
        f1.write_text("{}\n")
        f2.write_text("{}\n")
        h1, h2 = core.sha256_file(f1), core.sha256_file(f2)
        ok_map = core.validate_external_digest_map([f1, f2], {str(f1): h1, str(f2): h2})
        ledger.record(
            case_id="R2_pos_exact_digest_map",
            next377_row="2_global_approval",
            group="R2_approval",
            entry="core.validate_external_digest_map",
            module_name="stage2_s2fix369_core.py",
            input_sha=h1,
            expected="exact_2_keys",
            actual=str(len(ok_map)),
            passed=(len(ok_map) == 2),
        )

        for cid, m_in in [
            ("R2_neg_missing_key_digest_map", {str(f1): h1}),
            ("R2_neg_extra_key_digest_map", {str(f1): h1, str(f2): h2, str(tdir / "extra"): h1}),
            ("R2_neg_empty_digest_map", {}),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda m=m_in: core.validate_external_digest_map([f1, f2], m),
                (ValueError,),
                watch_dirs=[tdir],
            )
            ledger.record(
                case_id=cid, next377_row="2_global_approval", group="R2_approval",
                entry="core.validate_external_digest_map", module_name="stage2_s2fix369_core.py",
                input_sha=h1, expected="RAISED_ValueError", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        for cid, js_txt in [
            ("R2_neg_json_overflow_1e400", '{"x": 1e400}'),
            ("R2_neg_json_overflow_neg1e400", '{"x": -1e400}'),
            ("R2_neg_json_nan", '{"x": NaN}'),
            ("R2_neg_json_dup_key", '{"x": 1, "x": 2}'),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda s=js_txt: core.strict_json_loads(s),
                (ValueError,),
                watch_dirs=[tdir],
            )
            ledger.record(
                case_id=cid, next377_row="2_global_approval", group="R2_approval",
                entry="core.strict_json_loads", module_name="stage2_s2fix369_core.py",
                input_sha=core.sha256_bytes(js_txt.encode()), expected="RAISED_ValueError", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        nonempty = tdir / "NON_PRODUCTION_DEBUG_nonempty"
        nonempty.mkdir()
        (nonempty / "NON_PRODUCTION_DEBUG_stale.txt").write_text("x")
        for cid, fn, excs, ent, mod in [
            ("R2_neg_rfam_nonempty_outdir", lambda: rfam_gen.preflight_rfam_targets([{"rfam_ac": "RF01315"}], rfam_acs_csv="RF01315", shard_id=0, num_shards=1, out_dir=nonempty), (RuntimeError,), "rfam_gen.preflight_rfam_targets", "generate_stage2_rfam_teacher_v3.py"),
            ("R2_neg_rfam_dup_target", lambda: rfam_gen.preflight_rfam_targets([{"rfam_ac": "RF01315"}], rfam_acs_csv="RF01315,RF01315", shard_id=0, num_shards=1, out_dir=tdir / "NON_PRODUCTION_DEBUG_empty1"), (ValueError,), "rfam_gen.preflight_rfam_targets", "generate_stage2_rfam_teacher_v3.py"),
            ("R2_neg_tfg_dup_target", lambda: tfg_gen.preflight_tfg_targets([{"hint_id": "H1"}, {"hint_id": "H1"}], hint_ids_csv="", shard_id=0, num_shards=1, out_dir=tdir / "NON_PRODUCTION_DEBUG_empty2"), (ValueError,), "tfg_gen.preflight_tfg_targets", "generate_stage2_tfg_teacher_v3.py"),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(fn, excs, watch_dirs=[tdir])
            ledger.record(
                case_id=cid, next377_row="2_global_approval", group="R2_approval",
                entry=ent, module_name=mod, input_sha="none", expected=f"RAISED_{excs[0].__name__}",
                actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # =====================================================================
        # ROW 3 · TFG (Original 21 cases via pool381.historical_options + ALL cases381 TFG controls!)
        # =====================================================================
        tfg_acc_m = LEGACY_W14B_DIR / "gpu_smoke_out/tfg_v3_smoke_accept/NON_PRODUCTION_DEBUG_tfg_teacher_manifest_shard0.jsonl"
        tfg_acc_s = LEGACY_W14B_DIR / "gpu_smoke_out/tfg_v3_smoke_accept/NON_PRODUCTION_DEBUG_tfg_teacher_summary_shard0.json"
        tfg_rej_m = LEGACY_W14B_DIR / "gpu_smoke_out/tfg_v3_smoke/NON_PRODUCTION_DEBUG_tfg_teacher_manifest_shard0.jsonl"
        tfg_rej_s = LEGACY_W14B_DIR / "gpu_smoke_out/tfg_v3_smoke/NON_PRODUCTION_DEBUG_tfg_teacher_summary_shard0.json"

        T_rows, T_sum = pool381.historical_data("T")
        J_rows, J_sum = pool381.historical_data("J")
        opts_T = pool381.historical_options("T")
        opts_J = pool381.historical_options("J")
        t0_sha = core.sha256_file(tfg_acc_m)
        r_sha = core.sha256_file(tfg_rej_m)

        # Pos 3a: authentic dual-mode T1_XSI_KTA_PMC4755865 ACCEPT via external pool381 options + summary!
        sp_ok, mp_ok, prov_ok = sched_v3.load_tfg_teacher_pool_v3(
            [tfg_acc_m],
            expected_manifest_shas={str(tfg_acc_m): t0_sha},
            summary_paths=[tfg_acc_s],
            expected_summary_shas={str(tfg_acc_s): core.sha256_file(tfg_acc_s)},
            unsafe_debug_only=True,
            **opts_T,
        )
        ledger.record(
            case_id="R3_pos_tfg_xsi_kta_full_closure",
            next377_row="3_tfg",
            group="R3_tfg",
            entry="build_stage2_mixed_schedule_v3.load_tfg_teacher_pool_v3(T)",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=t0_sha,
            expected="admitted_2_multiconf_conformers",
            actual=f"single={len(sp_ok)},multi={len(mp_ok)}",
            passed=(len(sp_ok) == 0 and len(mp_ok) == 2),
        )

        # Pos 3b: authentic live-GPU atomic paired-mode REJECT (`J`) via external pool381 options + summary!
        sp_r, mp_r, prov_r = sched_v3.load_tfg_teacher_pool_v3(
            [tfg_rej_m],
            expected_manifest_shas={str(tfg_rej_m): r_sha},
            summary_paths=[tfg_rej_s],
            expected_summary_shas={str(tfg_rej_s): core.sha256_file(tfg_rej_s)},
            unsafe_debug_only=True,
            **opts_J,
        )
        ledger.record(
            case_id="R3_pos_tfg_clean_atomic_quality_reject",
            next377_row="3_tfg",
            group="R3_tfg",
            entry="load_tfg_teacher_pool_v3(J_clean_atomic_REJECT)",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=r_sha,
            expected="admitted=0,rejected_groups=1,ineligible=1",
            actual=f"admitted={len(sp_r)+len(mp_r)},qc={prov_r['qc_counts']},rej_ids={prov_r['rejected_group_ids']}",
            passed=(len(sp_r) == 0 and len(mp_r) == 0 and prov_r["qc_counts"].get("rejected_groups") == 1),
        )

        def _run_tfg_mut(
            cid: str,
            mut_fn: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
            *,
            profile: str = "T",
            sum_mut_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
            anchor: str = "exact",
            omit_expected_sig: bool = False,
            substr: str = "",
        ) -> None:
            base_rows, base_sum = (T_rows, T_sum) if profile == "T" else (J_rows, J_sum)
            opts = dict(pool381.historical_options(profile))
            if omit_expected_sig:
                opts.pop("expected_teacher_signature", None)
            v = copy.deepcopy(base_rows)
            s = copy.deepcopy(base_sum)
            if mut_fn is not None:
                mut_fn(v)
            if sum_mut_fn is not None:
                sum_mut_fn(s)
            case_dir = tdir / f"NON_PRODUCTION_DEBUG_{cid}"
            case_dir.mkdir(exist_ok=True)
            mp = case_dir / f"NON_PRODUCTION_DEBUG_{cid}_manifest.jsonl"
            sp = case_dir / f"NON_PRODUCTION_DEBUG_{cid}_summary.json"
            msha = core.atomic_write_jsonl(mp, v)
            s["manifest_jsonl"] = str(mp)
            s["manifest_sha256"] = msha
            ssha = core.atomic_write_json(sp, s)
            pins_map = {
                "exact": {str(mp): msha},
                "wrong": {str(mp): "e" * 64},
                "partial": {str(case_dir / "NON_PRODUCTION_DEBUG_unrelated"): "e" * 64},
            }[anchor]
            ok, act, lay, em, ef = _run_neg_audited(
                lambda: sched_v3.load_tfg_teacher_pool_v3(
                    [mp],
                    expected_manifest_shas=pins_map,
                    summary_paths=[sp],
                    expected_summary_shas={str(sp): ssha},
                    unsafe_debug_only=True,
                    **opts,
                ),
                (ValueError, RuntimeError, KeyError, TypeError),
                watch_dirs=[tdir],
                substr=substr,
            )
            ledger.record(
                case_id=cid,
                next377_row="3_tfg",
                group="R3_tfg",
                entry="load_tfg_teacher_pool_v3",
                module_name="build_stage2_mixed_schedule_v3.py",
                input_sha=msha,
                expected="RAISED_ERROR",
                actual=act,
                passed=ok,
                first_exception_layer=lay,
                prod_file_emitted=em,
                prod_file_audit_mode="dir_diff",
                detail={"emitted_files": ef} if ef else None,
            )

        # All 17 original checks377 TFG negative mutations
        _run_tfg_mut("R3_neg_tfg_wrong_digest", anchor="wrong")
        _run_tfg_mut("R3_neg_tfg_partial_digest_map", anchor="partial")
        _run_tfg_mut("R3_neg_tfg_upstream_error", lambda a: a[0].update(outcome="ERROR"))
        _run_tfg_mut("R3_neg_tfg_pins_absent", lambda a: a[0].pop("pins"))
        _run_tfg_mut("R3_neg_tfg_selected_digest", lambda a: a[0].update(selected_coord_le_f32_sha256="1" * 64))
        _run_tfg_mut("R3_neg_tfg_wrong_tag_identity", lambda a: [r.update(conformer_tag=T_rows[1 - i]["conformer_tag"]) for i, r in enumerate(a)])
        _run_tfg_mut("R3_neg_tfg_selection_missing", lambda a: a[0].pop("selection_meta"))
        _run_tfg_mut("R3_neg_tfg_one_missing_mode", lambda a: a.pop())
        _run_tfg_mut("R3_neg_tfg_incomplete_declaration", lambda a: (a.pop(), a[0].update(expected_mode_tags=[a[0]["conformer_tag"]])))
        _run_tfg_mut("R3_neg_tfg_chain_mapping", lambda a: a[0].update(ordered_chain_shas=["0" * 64, "0" * 64]))
        _run_tfg_mut("R3_neg_tfg_missing_package", lambda a: a[0].update(bioassembly_pkl=None, bioassembly_pkl_sha256=None))
        _run_tfg_mut("R3_neg_tfg_bad_pkl_sha", lambda a: a[0].update(bioassembly_pkl_sha256="0" * 64))
        _run_tfg_mut("R3_neg_tfg_polish_true", lambda a: a[0].update(hpolish=True))
        _run_tfg_mut("R3_neg_tfg_pure_repair_true", lambda a: a[0].update(pure_repair=True))
        _run_tfg_mut("R3_neg_tfg_wrong_msa_depth", lambda a: a[0].update(rna_nonq_depth=-1))
        _run_tfg_mut("R3_neg_tfg_wrong_draw_selection", lambda a: a[0].update(selected_draw_id=(int(a[0]["selected_draw_id"]) + 1) % 8))
        _run_tfg_mut(
            "R3_neg_tfg_dup_physical_selection",
            lambda a: a[1].update(
                bioassembly_pkl=a[0]["bioassembly_pkl"],
                bioassembly_pkl_sha256=a[0]["bioassembly_pkl_sha256"],
                selected_draw_id=a[0]["selected_draw_id"],
                selected_coord_le_f32_sha256=a[0]["selected_coord_le_f32_sha256"],
            ),
        )

        # ALL NEXT381 / cases381.py TFG controls (closing every missed TFG ERROR!)
        _run_tfg_mut("R3_381_neg_T_omit_expected_signature", omit_expected_sig=True, substr="expected_teacher_signature")
        _run_tfg_mut("R3_381_neg_T_wrong_head", lambda a: a[0]["teacher_signature"].update(head=core.sha256_bytes(b"test")))
        _run_tfg_mut("R3_381_neg_T_missing_signature", lambda a: a[0].pop("teacher_signature"))
        _run_tfg_mut("R3_381_neg_T_different_selector", lambda a: a[0]["teacher_signature"].update(selector="INCONSISTENT_TEST_ONLY"))
        _run_tfg_mut("R3_381_neg_T_prior_evidence_missing", lambda a: a[0].pop("rfm_v4_prior"))
        _run_tfg_mut("R3_381_neg_T_rnet2_evidence_missing", lambda a: a[0].pop("rnet2_stats"))
        _run_tfg_mut("R3_381_neg_T_msa_feature_mismatch", lambda a: a[0].update(msa_feature_sha256=core.sha256_bytes(b"inconsistent fixture")))
        _run_tfg_mut("R3_381_neg_T_shard_conflict", lambda a: a[0].update(shard_id=4, num_shards=1))
        _run_tfg_mut("R3_381_neg_T_msa_off_hash_conflict", lambda a: a[0].update(msa_off_approval_sha256=core.sha256_bytes(b"inconsistent approval")))
        _run_tfg_mut("R3_381_neg_T_summary_reject_vs_accept", sum_mut_fn=lambda s: next(x for x in s["target_records"] if x["outcome"] == "ACCEPT").update(outcome="REJECT"))
        _run_tfg_mut("R3_381_neg_J_summary_accept_vs_reject", profile="J", sum_mut_fn=lambda s: next(x for x in s["target_records"] if x["outcome"] == "REJECT").update(outcome="ACCEPT"))
        _run_tfg_mut("R3_381_neg_T_summary_no_targets", sum_mut_fn=lambda s: s.update(n_planned_targets=0, target_records=[], outcome_counts={}))
        _run_tfg_mut("R3_381_neg_T_summary_missing_seal", sum_mut_fn=lambda s: s.pop("batch_sealed"))
        _run_tfg_mut("R3_381_neg_T_summary_unsealed", sum_mut_fn=lambda s: s.update(batch_sealed=False))
        _run_tfg_mut("R3_381_neg_T_summary_error", sum_mut_fn=lambda s: s["target_records"][0].update(outcome="ERROR"))

        # XSI & DEER repeated draw_id MUST RAISE ValueError!
        ok, act, lay, em, _ = _run_neg_audited(lambda: core.select_xsi_bimodal_indices([1.0, 2.0, 3.0, 4.0], np.array([1.0, 2.0, 3.0, 4.0]), [0, 0, 0, 0]), (ValueError,), watch_dirs=[tdir])
        ledger.record(case_id="R3_neg_xsi_repeated_draw_id", next377_row="3_tfg", group="R3_tfg", entry="core.select_xsi_bimodal_indices", module_name="stage2_s2fix369_core.py", input_sha="synthetic", expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")
        ok, act, lay, em, _ = _run_neg_audited(lambda: core.select_deer_bimodal_indices(np.array([[1.0], [2.0]]), np.array([1.0]), np.array([2.0]), [0, 0]), (ValueError,), watch_dirs=[tdir])
        ledger.record(case_id="R3_neg_deer_repeated_draw_id", next377_row="3_tfg", group="R3_tfg", entry="core.select_deer_bimodal_indices", module_name="stage2_s2fix369_core.py", input_sha="synthetic", expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 4 · Rfam (Real RF00167 ACCEPT via F + full 3-row R + ALL checks377 & cases381 controls!)
        # =====================================================================
        F_rows, _ = pool381.historical_data("F")
        R_rows, _ = pool381.historical_data("R")
        opts_F = pool381.historical_options("F")
        opts_R = pool381.historical_options("R")

        # Pos 4a: Authentic RF00167 real package single row (`F`) -> NO synthetic production backdoor!
        acc_mp = tdir / "NON_PRODUCTION_DEBUG_rfam_F_rf00167.jsonl"
        acc_sha = core.atomic_write_jsonl(acc_mp, F_rows)
        acc_pool, acc_prov = sched_v3.load_rfam_teacher_pool_v3(
            [acc_mp],
            expected_manifest_shas={str(acc_mp): acc_sha},
            unsafe_debug_only=True,
            **opts_F,
        )
        ledger.record(
            case_id="R4_pos_rfam_full_accept_chain",
            next377_row="4_rfam",
            group="R4_rfam",
            entry="build_stage2_mixed_schedule_v3.load_rfam_teacher_pool_v3(F_RF00167)",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=acc_sha,
            expected="admitted==1(RF00167)",
            actual=f"admitted={len(acc_pool)},ac={F_rows[0]['rfam_ac']},qc={acc_prov['qc_counts']}",
            passed=(len(acc_pool) == 1 and F_rows[0]["rfam_ac"] == "RF00167" and all(e["passed_strict_qc"] for e in acc_pool)),
        )

        # Pos 4b: Authentic full 3-row `R` roster (`RF00005` REJECT + `RF01315` REJECT + `RF02334` INELIGIBLE)
        rej_mp = tdir / "NON_PRODUCTION_DEBUG_rfam_R_rej_inel.jsonl"
        rej_sha = core.atomic_write_jsonl(rej_mp, R_rows)
        rp_pool, rp_prov = sched_v3.load_rfam_teacher_pool_v3(
            [rej_mp],
            expected_manifest_shas={str(rej_mp): rej_sha},
            unsafe_debug_only=True,
            **opts_R,
        )
        ledger.record(
            case_id="R4_pos_rfam_clean_reject_and_ineligible",
            next377_row="4_rfam",
            group="R4_rfam",
            entry="load_rfam_teacher_pool_v3(R_full_3row_REJECT+INELIGIBLE)",
            module_name="build_stage2_mixed_schedule_v3.py",
            input_sha=rej_sha,
            expected="admitted=0,rejected==2,ineligible==1",
            actual=str(rp_prov["qc_counts"]),
            passed=(len(rp_pool) == 0 and rp_prov["qc_counts"].get("rejected", 0) == 2 and rp_prov["qc_counts"].get("ineligible", 0) == 1),
        )

        # Index of RF01315 in R_rows (full 3-row roster preserved; never drop roster members!)
        rf1315_idx = next(i for i, r in enumerate(R_rows) if r.get("rfam_ac") == "RF01315")
        rf_rej_base = R_rows[rf1315_idx]

        def _run_rfam_mut(
            cid: str,
            mut_fn: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
            *,
            profile: str = "R",
            anchor: str = "exact",
            omit_expected_sig: bool = False,
            substr: str = "",
        ) -> Tuple[List[Dict[str, Any]], Path, str]:
            base_rows = R_rows if profile == "R" else F_rows
            opts = dict(pool381.historical_options(profile))
            if omit_expected_sig:
                opts.pop("expected_teacher_signature", None)
            v = copy.deepcopy(base_rows)
            if mut_fn is not None:
                mut_fn(v)
            mp = tdir / f"NON_PRODUCTION_DEBUG_{cid}.jsonl"
            msha = core.atomic_write_jsonl(mp, v)
            pins_map = {
                "exact": {str(mp): msha},
                "wrong": {str(mp): "e" * 64},
                "partial": {str(tdir / "NON_PRODUCTION_DEBUG_unrelated_r"): "e" * 64},
            }[anchor]
            ok, act, lay, em, ef = _run_neg_audited(
                lambda: sched_v3.load_rfam_teacher_pool_v3(
                    [mp],
                    expected_manifest_shas=pins_map,
                    unsafe_debug_only=True,
                    **opts,
                ),
                (ValueError, RuntimeError, KeyError, TypeError),
                watch_dirs=[tdir],
                substr=substr,
            )
            ledger.record(
                case_id=cid,
                next377_row="4_rfam",
                group="R4_rfam",
                entry=f"load_rfam_teacher_pool_v3({profile})",
                module_name="build_stage2_mixed_schedule_v3.py",
                input_sha=msha,
                expected="RAISED_ERROR",
                actual=act,
                passed=ok,
                first_exception_layer=lay,
                prod_file_emitted=em,
                prod_file_audit_mode="dir_diff",
                detail={"emitted_files": ef} if ef else None,
            )
            return v, mp, msha

        # All 10 original Rfam record-level mutations on full 3-row R roster (mutating RF01315)
        _run_rfam_mut("R4_neg_rfam_wrong_digest", anchor="wrong")
        _run_rfam_mut("R4_neg_rfam_partial_digest_map", anchor="partial")
        _run_rfam_mut("R4_neg_rfam_upstream_error", lambda a: a[rf1315_idx].update(outcome="ERROR"))
        _run_rfam_mut("R4_neg_rfam_bad_pins", lambda a: a[rf1315_idx]["pins"].update(confidence_head_sha256="0" * 64))
        _run_rfam_mut("R4_neg_rfam_gate_changed", lambda a: a[rf1315_idx].update(gates={"full_teacher_accept": False}))
        _run_rfam_mut("R4_neg_rfam_gate_bool_as_string", lambda a: a[rf1315_idx]["gates"].update(g1_plddt_ge_70="True"))
        _run_rfam_mut("R4_neg_rfam_raw_drift", lambda a: a[rf1315_idx].update(top1_rna_mean_plddt_raw=-1.0))
        _run_rfam_mut("R4_neg_rfam_draw_table_missing", lambda a: a[rf1315_idx].pop("per_draw_records"))
        _run_rfam_mut("R4_neg_rfam_outcome_unknown", lambda a: a[rf1315_idx].update(outcome="UNKNOWN"))
        _run_rfam_mut("R4_neg_rfam_false_ineligible", lambda a: a[rf1315_idx].update(outcome="INELIGIBLE", ineligible_reason="fake"))

        # Non-winning draw NaN pLDDT, non-winning draw NaN coord, PKL meta mismatch:
        # Verified BOTH at full load_rfam_teacher_pool_v3 entry AND directly at inner `_verify_rfam_record_and_recompute_v3`
        # so zero inner recomputation assertions are ever shadowed or weakened!
        with np.load(rf_rej_base["native_npz"], allow_pickle=False) as z0:
            npdata = {k: z0[k] for k in z0.files}
        rfam_ref_idx = sched_v3._load_rfam_reference_index()

        def _mut_nonwin_plddt(a: List[Dict[str, Any]]) -> None:
            x = npdata["per_atom_plddt_01_fp32"].copy()
            x[(int(a[rf1315_idx]["top1_storage_idx"]) + 1) % 4, 0] = np.nan
            p = tdir / "NON_PRODUCTION_DEBUG_nonwin_plddt_nan.npz"
            np.savez(p, **{**npdata, "per_atom_plddt_01_fp32": x})
            a[rf1315_idx].update(native_npz=str(p), native_npz_sha256=core.sha256_file(p))

        def _mut_nonwin_coord(a: List[Dict[str, Any]]) -> None:
            x = npdata["pred_coords"].copy()
            x[(int(a[rf1315_idx]["top1_storage_idx"]) + 1) % 4, 0, 0] = np.nan
            p = tdir / "NON_PRODUCTION_DEBUG_nonwin_coord_nan.npz"
            np.savez(p, **{**npdata, "pred_coords": x})
            a[rf1315_idx].update(native_npz=str(p), native_npz_sha256=core.sha256_file(p))

        def _mut_pkl_meta_mismatch(a: List[Dict[str, Any]]) -> None:
            bio = pickle.loads(gzip.decompress(Path(a[rf1315_idx]["bioassembly_pkl"]).read_bytes()))
            bio["distill_meta"]["native_npz_sha256"] = "9" * 64
            p = tdir / "NON_PRODUCTION_DEBUG_bad_meta.pkl.gz"
            with gzip.GzipFile(filename="", mode="wb", fileobj=p.open("wb"), mtime=0) as gzf:
                pickle.dump(bio, gzf)
            a[rf1315_idx].update(bioassembly_pkl=str(p), bioassembly_pkl_sha256=core.sha256_file(p))

        for cid, mfn in [
            ("R4_neg_rfam_nonwinning_plddt_nan", _mut_nonwin_plddt),
            ("R4_neg_rfam_nonwinning_coord_nan", _mut_nonwin_coord),
            ("R4_neg_rfam_pkl_meta_mismatch", _mut_pkl_meta_mismatch),
        ]:
            v_mut, _, msha_mut = _run_rfam_mut(cid, mfn)
            # Also verify inner recomputation layer catches it directly!
            ok_in, act_in, lay_in, em_in, _ = _run_neg_audited(
                lambda r=v_mut[rf1315_idx]: sched_v3._verify_rfam_record_full_closure(
                    r,
                    rfam_ref_by_ac=rfam_ref_idx,
                    policy=core.RFAM_POLICY,
                    unsafe_debug_only=True,
                    smoke_relax_gate=False,
                    expected_confidence_head_sha256=opts_R["expected_confidence_head_sha256"],
                    expected_teacher_signature=opts_R["expected_teacher_signature"],
                    batch_pins_ref=None,
                ),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
            )
            ledger.record(
                case_id=cid + "_inner_recompute",
                next377_row="4_rfam",
                group="R4_rfam",
                entry="sched_v3._verify_rfam_record_full_closure",
                module_name="build_stage2_mixed_schedule_v3.py",
                input_sha=msha_mut,
                expected="RAISED_ERROR_DIRECT",
                actual=act_in,
                passed=ok_in,
                first_exception_layer=lay_in,
                prod_file_emitted=em_in,
                prod_file_audit_mode="dir_diff",
            )

        # ALL NEXT381 / cases381.py Rfam (`F`) controls!
        _run_rfam_mut("R4_381_neg_F_omit_expected_signature", profile="F", omit_expected_sig=True, substr="expected_teacher_signature")
        _run_rfam_mut("R4_381_neg_F_wrong_head", lambda a: a[0]["teacher_signature"].update(head=core.sha256_bytes(b"test")), profile="F")
        _run_rfam_mut("R4_381_neg_F_missing_signature", lambda a: a[0].pop("teacher_signature"), profile="F")
        _run_rfam_mut("R4_381_neg_F_different_selector", lambda a: a[0]["teacher_signature"].update(selector="INCONSISTENT_TEST_ONLY"), profile="F")
        _run_rfam_mut("R4_381_neg_F_prior_evidence_missing", lambda a: a[0].pop("rfm_v4_prior"), profile="F")
        _run_rfam_mut("R4_381_neg_F_rnet2_evidence_missing", lambda a: a[0].pop("rnet2_stats"), profile="F")
        _run_rfam_mut("R4_381_neg_F_msa_feature_mismatch", lambda a: a[0].update(msa_feature_sha256=core.sha256_bytes(b"inconsistent fixture")), profile="F")
        _run_rfam_mut("R4_381_neg_F_shard_conflict", lambda a: a[0].update(shard_id=4, num_shards=1), profile="F")
        _run_rfam_mut("R4_381_neg_F_a3m_missing", lambda a: a[0]["a3m_info"].update(a3m_path="NON_PRODUCTION_DEBUG_missing.a3m"), profile="F")
        _run_rfam_mut(
            "R4_381_neg_F_wrong_depth_consistent_not_raw",
            lambda a: a[0].update(rna_unpair_num_alignments=1, rna_nonq_depth=0, depth_feat_raw=0.0, depth_feat_hex=(0.0).hex()),
            profile="F",
        )

        # Element tampering & duplicate covalent bond edge detection (`VERDICT377 §四.5`)
        class _BadElemTopo:
            asym_id_int = [1, 1]
            res_id = [1, 1]
            res_name = ["A", "A"]
            atom_name = ["P", "OP1"]
            element = ["X", "X"]
            bonds = NS(as_array=lambda: np.array([[0, 1, 1]]))
            def __len__(self): return 2

        class _DupBondTopo:
            asym_id_int = [1, 1]
            res_id = [1, 1]
            res_name = ["A", "A"]
            atom_name = ["P", "OP1"]
            element = ["P", "O"]
            bonds = NS(as_array=lambda: np.array([[0, 1, 1], [1, 0, 1]]))
            def __len__(self): return 2

        ok, act, lay, em, _ = _run_neg_audited(lambda: core.extract_atom_keys_and_bonds_from_atom_array(_BadElemTopo()), (ValueError,), watch_dirs=[tdir], substr="element")
        ledger.record(case_id="R4_neg_bad_atom_element", next377_row="4_rfam", group="R4_rfam", entry="core.extract_atom_keys_and_bonds_from_atom_array", module_name="stage2_s2fix369_core.py", input_sha="synthetic", expected="RAISED_ValueError(element)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")
        ok, act, lay, em, _ = _run_neg_audited(lambda: core.extract_atom_keys_and_bonds_from_atom_array(_DupBondTopo()), (ValueError,), watch_dirs=[tdir], substr="duplicate")
        ledger.record(case_id="R4_neg_duplicate_covalent_bond_edge", next377_row="4_rfam", group="R4_rfam", entry="core.extract_atom_keys_and_bonds_from_atom_array", module_name="stage2_s2fix369_core.py", input_sha="synthetic", expected="RAISED_ValueError(duplicate)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 5 · MSA (Real signed W14b slots 0/1/2 + real start_worker/fetch_slot + ALL workercheck381!)
        # =====================================================================
        w4_sums_map = core.parse_sha256sums_bytes((core.W4_DIR / "SHA256SUMS").read_bytes())
        rf1315_ref = rfam_ref_idx["RF01315"]
        a3m_ok = rfam_gen.verify_w4_a3m_file_strict(
            core.W4_DIR / rf1315_ref["a3m_relpath"], rf1315_ref["sequence"], expected_a3m_sha256=w4_sums_map[rf1315_ref["a3m_relpath"]]
        )
        ledger.record(
            case_id="R5_pos_w4_a3m_external_sha_verified",
            next377_row="5_msa",
            group="R5_msa",
            entry="rfam_gen.verify_w4_a3m_file_strict",
            module_name="generate_stage2_rfam_teacher_v3.py",
            input_sha=a3m_ok["a3m_sha256"],
            expected="n_raw_a3m_seqs==19",
            actual=str(a3m_ok["n_raw_a3m_seqs"]),
            passed=(a3m_ok["n_raw_a3m_seqs"] == 19),
        )

        # Load real signed W14b 3-file schedule (slots 0=real_pdb, 1=rfam15, 2=tier1_tfg signed OFF)
        legacy_sched_dir = consume381.HIST
        legacy_sched_obj = core.strict_json_loads(
            core.read_verified_bytes(legacy_sched_dir / (auth381.PRE + "stage2_schedule.json"), auth381.LEGACY["schedule"])
        )
        slot_real_pdb = legacy_sched_obj["slots"][0]
        slot_rfam15 = legacy_sched_obj["slots"][1]
        slot_tfg_off = legacy_sched_obj["slots"][2]
        core.check(
            (slot_real_pdb["source_kind"], slot_rfam15["source_kind"], slot_tfg_off["source_kind"])
            == ("real_pdb", "rfam15", "tier1_tfg"),
            "Unexpected legacy W14b slot source kinds!",
        )

        # Real resolve_slot_msa_plan checks on real slots 0, 1, 2
        plan0 = worker_v13.resolve_slot_msa_plan(slot_real_pdb, {"enable_rna_msa": True})
        plan1 = worker_v13.resolve_slot_msa_plan(slot_rfam15, {"enable_rna_msa": True})
        plan2 = worker_v13.resolve_slot_msa_plan(slot_tfg_off, {"enable_rna_msa": True})

        # Start real CPU worker (isolated scratch under tdir, real pinned search dirs, NO ban-list!)
        worker_scratch = tdir / "NON_PRODUCTION_DEBUG_worker_r5"
        worker_cfg: Dict[str, Any] = {
            "seed": 20261231,
            "scratch_dir": str(worker_scratch),
            "use_rfm": True,
            "use_rnet2": True,
            "enable_rna_msa": True,
            "allow_custom_rna_msa_index": False,
            "enable_tbm": False,
            "rfm_oof_bindings": str(core.OOF6107_BINDINGS_PATH),
            "folds_jsonl": str(core.FREEZE02_DIR / "folds.jsonl"),
            "rfm_stage2_full_bindings": str(core.DEFAULT_W12_BINDINGS_PATH),
            "expected_rfm_stage2_bindings_sha256": core.EXPECTED_W12_BINDINGS_SHA256,
            "rna_msa_index_json": str(core.PHASE0 / "stage0_shards/rna_msa_sequence357.json"),
            "rnet2_search_dirs": list(core.PINNED_RNET2_DIR_ANCHORS.keys()),
            "crop_size": 512,
            "full_max_tokens": 512,
            "rnp_interface_safe_crop": True,
            "rna_msa_drop_prob": 0.0,
            "rfm_drop_prob": 0.0,
            "rfm_corrupt_prob": 0.0,
            "rnet2_drop_prob": 0.0,
            "tbm_drop_prob": 0.5,
            "ban_attestation_json": str(auth381.PIN_BAN_ATTESTATION_PATH),
            "expected_ban_attestation_sha256": auth381.PIN_BAN_ATTESTATION_SHA,
            "template_snapshot_json": str(auth381.PIN_TEMPLATE_SNAPSHOT_PATH),
            "expected_template_snapshot_sha256": auth381.PIN_TEMPLATE_SNAPSHOT_SHA,
        }
        worker_v13.start_worker(worker_cfg)

        # Capture & forward real `feat.build_sample` across ALL 3 real slots (0=real_pdb, 1=rfam15, 2=tier1_tfg OFF)
        orig_build_sample = worker_v13._STATE["feat"].build_sample
        seen_msa_arg: Dict[str, Any] = {}
        cur_sk_holder = [""]

        def _capture_and_call(*a, **kw):
            seen_msa_arg[cur_sk_holder[0]] = kw.get("force_rna_msa")
            return orig_build_sample(*a, **kw)

        slot_metas: Dict[str, Dict[str, Any]] = {}
        with patch.object(worker_v13._STATE["feat"], "build_sample", side_effect=_capture_and_call):
            for sl in (slot_real_pdb, slot_rfam15, slot_tfg_off):
                cur_sk_holder[0] = sl["source_kind"]
                _sb, _tpl, _rnb, u_meta, _sec, _pid = worker_v13.fetch_slot(sl)
                slot_metas[sl["source_kind"]] = u_meta

        ledger.record(
            case_id="R5_pos_worker_distilled_msa_not_forced_false",
            next377_row="5_msa",
            group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.fetch_slot(real_slots_0_1_2)",
            module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=auth381.LEGACY["schedule"],
            expected="real_pdb=None,rfam15=None,tier1_tfg_signed_off=False",
            actual=f"plans={(plan0, plan1, plan2)},build_sample={seen_msa_arg},rfam_depth={slot_metas['rfam15']['rna_nonq_depth']}",
            passed=(
                plan0 == (None, "rna_msa_sequence357")
                and plan1 == (None, "distilled_signed_a3m")
                and plan2 == (False, "signed_msa_off")
                and seen_msa_arg == {"real_pdb": None, "rfam15": None, "tier1_tfg": False}
                and slot_metas["rfam15"]["req_rna_msa"] is True
                and int(slot_metas["rfam15"]["rna_nonq_depth"]) >= 1
                and slot_metas["tier1_tfg"]["req_rna_msa"] is False
                and slot_metas["tier1_tfg"]["msa_source_used"] == "signed_msa_off"
            ),
        )

        # ALL workercheck381.py probes on real worker (`start_worker` + `fetch_slot`):
        def _slot_with(base_sl: Mapping[str, Any], **overrides: Any) -> Dict[str, Any]:
            y = copy.deepcopy(dict(base_sl))
            y.update(overrides)
            y["slot_sha256"] = core.canonical_json_sha256({k: v for k, v in y.items() if k != "slot_sha256"})
            return y

        # Repeat deterministic parity on real rfam15 slot
        _sb_r1, _t_r1, _rn_r1, u_r1, _, _ = worker_v13.fetch_slot(slot_rfam15)
        _sb_r2, _t_r2, _rn_r2, u_r2, _, _ = worker_v13.fetch_slot(slot_rfam15)
        ledger.record(
            case_id="R5_381_pos_worker_rfam15_repeat_deterministic",
            next377_row="5_msa",
            group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.fetch_slot(repeat)",
            module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=slot_rfam15["slot_sha256"],
            expected="bit_identical_full_input_sha256_and_msa_feature_sha256",
            actual=f"sha1={u_r1['full_input_sha256'][:16]},sha2={u_r2['full_input_sha256'][:16]}",
            passed=(
                u_r1["full_input_sha256"] == u_r2["full_input_sha256"] == slot_metas["rfam15"]["full_input_sha256"]
                and u_r1["msa_feature_sha256"] == u_r2["msa_feature_sha256"]
                and u_r1["req_rna_msa"] is True
                and u_r1["prior_receipt"]["rfm_used"] is True
                and u_r1["rnet2_receipt"]["n_valid_tokens"] > 0
            ),
        )

        # Negative worker probes (missing_chain, wrong_prior, changed_off_sha, unsigned_force_false)
        for cid, bad_sl, sub in [
            ("R5_381_neg_worker_missing_rna_msa_chains", _slot_with(slot_rfam15, rna_msa_chains=[]), "rna_msa_chains"),
            ("R5_381_neg_worker_wrong_prior_key", _slot_with(slot_rfam15, rfm_key="MISMATCH_TEST"), "rfm_key"),
            ("R5_381_neg_worker_changed_off_approval_sha", _slot_with(slot_tfg_off, msa_off_approval_sha256=core.sha256_bytes(b"inconsistent approval")), "msa_off_approval_sha256"),
            ("R5_381_neg_worker_unsigned_force_false", _slot_with(slot_rfam15, force_rna_msa=False), "force_rna_msa"),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda sl=bad_sl: worker_v13.fetch_slot(sl),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr=sub,
            )
            ledger.record(
                case_id=cid, next377_row="5_msa", group="R5_msa",
                entry="stage2_prefetch_worker_v1_3.fetch_slot", module_name="stage2_prefetch_worker_v1_3.py",
                input_sha=bad_sl["slot_sha256"], expected=f"RAISED({sub})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # Global OFF rejected by worker!
        worker_v13._STATE["cfg"]["enable_rna_msa"] = False
        worker_v13._STATE["feat"].enable_rna_msa = False
        try:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda: worker_v13.fetch_slot(slot_rfam15),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr="global_off",
            )
        finally:
            worker_v13._STATE["cfg"]["enable_rna_msa"] = True
            worker_v13._STATE["feat"].enable_rna_msa = True
        ledger.record(
            case_id="R5_381_neg_worker_global_off_blocked", next377_row="5_msa", group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.fetch_slot(global_off)", module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=slot_rfam15["slot_sha256"], expected="RAISED(global_off)", actual=act, passed=ok,
            first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
        )

        # Drop probability drift (mutating feat without cfg) rejected!
        worker_v13._STATE["feat"].rna_msa_drop_prob = 1.0
        try:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda: worker_v13.fetch_slot(slot_rfam15),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr="probability drift",
            )
        finally:
            worker_v13._STATE["feat"].rna_msa_drop_prob = 0.0
        ledger.record(
            case_id="R5_381_neg_worker_drop_prob_drift_blocked", next377_row="5_msa", group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.fetch_slot(prob_drift)", module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=slot_rfam15["slot_sha256"], expected="RAISED(probability drift)", actual=act, passed=ok,
            first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
        )

        # Legal online dropout (`rna_msa_drop_prob=1.0` in BOTH cfg & feat) succeeds with `online_dropout` receipt!
        worker_v13._STATE["cfg"]["rna_msa_drop_prob"] = 1.0
        worker_v13._STATE["feat"].rna_msa_drop_prob = 1.0
        try:
            _sb_dr, _t_dr, _rn_dr, u_dr, _, _ = worker_v13.fetch_slot(slot_rfam15)
        finally:
            worker_v13._STATE["cfg"]["rna_msa_drop_prob"] = 0.0
            worker_v13._STATE["feat"].rna_msa_drop_prob = 0.0
        ledger.record(
            case_id="R5_381_pos_worker_legal_online_dropout",
            next377_row="5_msa",
            group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.fetch_slot(online_dropout)",
            module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=slot_rfam15["slot_sha256"],
            expected="req_rna_msa=False,reason=online_dropout,distilled_a3m_still_verified",
            actual=f"req={u_dr['req_rna_msa']},reason={u_dr['msa_source_used']},receipts={len(u_dr['distilled_a3m_receipts'])}",
            passed=(
                u_dr["req_rna_msa"] is False
                and u_dr["msa_source_used"] == "online_dropout"
                and u_dr["msa_policy"]["reason"] == "online_dropout"
                and u_dr["msa_policy"]["source"] == "distilled_signed_a3m"
                and len(u_dr["distilled_a3m_receipts"]) >= 1
                and u_dr["full_input_sha256"] != u_r1["full_input_sha256"]
            ),
        )

        # Real distilled A3M featurization through InferenceMSAFeaturizer -> true raw counter == 19!
        from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
        rf1315_row = rf_rej_base
        rf_bio_sample = pickle.loads(gzip.decompress(Path(rf1315_row["bioassembly_pkl"]).read_bytes()))
        msa_dist_feats, msa_dist_rc = worker_v13.verify_and_build_distilled_a3m_features(
            rf_bio_sample,
            {"pdb_id": "rfam15_rf01315", "rna_msa_chains": [{"chain_idx": 0, "seq_sha256": rf1315_ref["seq_sha256"], "a3m_path": str(core.W4_DIR / rf1315_ref["a3m_relpath"]), "a3m_sha256": a3m_ok["a3m_sha256"]}]},
            atom_array_cropped=rf_bio_sample["atom_array"],
            InferenceMSAFeaturizer=InferenceMSAFeaturizer,
        )
        rf00005_rows = [r for r in R_rows if r.get("rfam_ac") == "RF00005"]
        core.check(len(rf00005_rows) == 1, "Expected RF00005 row in R_rows!")
        rf00005_bio = pickle.loads(gzip.decompress(Path(rf00005_rows[0]["bioassembly_pkl"]).read_bytes()))
        ok_xm, act_xm, lay_xm, em_xm, _ = _run_neg_audited(
            lambda: worker_v13.verify_and_build_distilled_a3m_features(
                rf00005_bio,
                {"pdb_id": "rfam15_rf00005", "rna_msa_chains": [{"chain_idx": 0, "seq_sha256": rf1315_ref["seq_sha256"], "a3m_path": str(core.W4_DIR / rf1315_ref["a3m_relpath"]), "a3m_sha256": a3m_ok["a3m_sha256"]}]},
                atom_array_cropped=rf00005_bio["atom_array"],
                InferenceMSAFeaturizer=InferenceMSAFeaturizer,
            ),
            (ValueError,),
            watch_dirs=[tdir],
            substr="seq_sha256 mismatch",
        )
        ledger.record(case_id="R5_neg_distilled_a3m_cross_family_seq_mismatch", next377_row="5_msa", group="R5_msa", entry="worker_v13.verify_and_build_distilled_a3m_features", module_name="stage2_prefetch_worker_v1_3.py", input_sha=a3m_ok["a3m_sha256"], expected="RAISED_ValueError(seq_sha256 mismatch)", actual=act_xm, passed=ok_xm, first_exception_layer=lay_xm, prod_file_emitted=em_xm, prod_file_audit_mode="dir_diff")

        raw_cnt_dist = core.extract_msa_raw_int_counters(msa_dist_feats)
        nonq_dist, df_dist = core.depth_features(req_rna_msa=True, msa_raw=raw_cnt_dist)
        ledger.record(
            case_id="R5_pos_distilled_real_a3m_true_raw_counter", next377_row="5_msa", group="R5_msa",
            entry="stage2_prefetch_worker_v1_3.verify_and_build_distilled_a3m_features", module_name="stage2_prefetch_worker_v1_3.py",
            input_sha=a3m_ok["a3m_sha256"], expected="raw=19,nonq=18,hex=0x1.36b41f33d2bd9p-2",
            actual=f"raw={raw_cnt_dist},nonq={nonq_dist},hex={df_dist.hex()}",
            passed=(raw_cnt_dist.get("rna_unpair_num_alignments") == 19 and nonq_dist == 18 and df_dist.hex() == "0x1.36b41f33d2bd9p-2"),
        )

        # Neg 5a..5c
        ok, act, lay, em, _ = _run_neg_audited(lambda: tfg_gen.verify_tfg_msa_contract(tfg_msa_manifest="", expected_tfg_msa_manifest_sha256="", explicit_msa_off_arm=True, msa_off_approval_json="", expected_msa_off_approval_sha256=""), (RuntimeError,), watch_dirs=[tdir])
        ledger.record(case_id="R5_neg_tfg_unsigned_cli_msa_off", next377_row="5_msa", group="R5_msa", entry="tfg_gen.verify_tfg_msa_contract", module_name="generate_stage2_tfg_teacher_v3.py", input_sha="none", expected="RAISED_RuntimeError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        bad_a3m = tdir / "NON_PRODUCTION_DEBUG_bad.a3m"
        bad_a3m.write_text(">q\n" + "A" * len(rf1315_ref["sequence"]) + "\n")
        ok, act, lay, em, _ = _run_neg_audited(lambda: rfam_gen.verify_w4_a3m_file_strict(bad_a3m, rf1315_ref["sequence"], expected_a3m_sha256=a3m_ok["a3m_sha256"]), (ValueError,), watch_dirs=[tdir])
        ledger.record(case_id="R5_neg_a3m_sha_replaced", next377_row="5_msa", group="R5_msa", entry="rfam_gen.verify_w4_a3m_file_strict", module_name="generate_stage2_rfam_teacher_v3.py", input_sha=core.sha256_file(bad_a3m), expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")
        ok, act, lay, em, _ = _run_neg_audited(lambda: rfam_gen.verify_w4_a3m_file_strict(bad_a3m, rf1315_ref["sequence"], expected_a3m_sha256=core.sha256_file(bad_a3m)), (ValueError,), watch_dirs=[tdir], substr="query sequence mismatch")
        ledger.record(case_id="R5_neg_a3m_wrong_query", next377_row="5_msa", group="R5_msa", entry="rfam_gen.verify_w4_a3m_file_strict", module_name="generate_stage2_rfam_teacher_v3.py", input_sha=core.sha256_file(bad_a3m), expected="RAISED_ValueError(query)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        ok, act, lay, em, _ = _run_neg_audited(lambda: worker_v13.resolve_slot_msa_plan({"source_kind": "tier1_tfg", "pdb_id": "tfg_x", "msa_off_approved": True}, {"enable_rna_msa": True}), (ValueError,), watch_dirs=[tdir])
        ledger.record(case_id="R5_neg_worker_unsigned_msa_off", next377_row="5_msa", group="R5_msa", entry="worker_v13.resolve_slot_msa_plan", module_name="stage2_prefetch_worker_v1_3.py", input_sha="none", expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        fake_idx = tdir / "NON_PRODUCTION_DEBUG_fake357.json"
        fake_idx.write_text("{}")
        ok, act, lay, em, _ = _run_neg_audited(lambda: eval_v14.verify_rna_msa_index(fake_idx, allow_custom=False), (ValueError,), watch_dirs=[tdir])
        ledger.record(case_id="R5_neg_swapped_msa_index_357", next377_row="5_msa", group="R5_msa", entry="eval_v14.verify_rna_msa_index", module_name="eval_flagship_v3_j2_v1_4.py", input_sha=core.sha256_file(fake_idx), expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 6 · 条件特征 (DualRoute source/prefix/fold/window + S-only RNet2 per-seq tensor lock!)
        # =====================================================================
        rnet_real = s2io.Stage2StrictRNet2Provider()
        rn_rc = rnet_real.get_chain_receipt(rf1315_ref["sequence"])
        ledger.record(
            case_id="R6_pos_rnet2_all_4_pinned_dirs_and_receipt", next377_row="6_conditioning", group="R6_cond",
            entry="s2io.Stage2StrictRNet2Provider", module_name="stage2_bioassembly_io_v3.py",
            input_sha=rnet_real.rnet2_manifest_sha256,
            expected="4_pinned_dirs_and_valid_chain_receipt",
            actual=f"dirs={len(rnet_real.verified_manifests)},npz_sha={rn_rc['npz_sha256'][:12]},fp16_sha={rn_rc['fp16_tensor_sha256'][:12]}",
            passed=(len(rnet_real.verified_manifests) == 4 and len(rn_rc["fp16_tensor_sha256"]) == 64),
        )

        mock_c = tdir / "NON_PRODUCTION_DEBUG_rnet_empty"
        (mock_c / "chains").mkdir(parents=True)
        (mock_c / "manifest.json").write_text(json.dumps({"weights_sha256": core.EXPECTED_RNET2_WEIGHT_SHA256, "items": []}))
        ok, act, lay, em, _ = _run_neg_audited(lambda: s2io.Stage2StrictRNet2Provider([mock_c], verify_known_pins=False), (ValueError,), watch_dirs=[tdir], substr="empty per-sequence signed inventory")
        ledger.record(case_id="R6_neg_rnet2_empty_items_blocked", next377_row="6_conditioning", group="R6_cond", entry="s2io.Stage2StrictRNet2Provider", module_name="stage2_bioassembly_io_v3.py", input_sha=core.sha256_file(mock_c / "manifest.json"), expected="RAISED_ValueError(empty inventory)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        mock_c2 = tdir / "NON_PRODUCTION_DEBUG_rnet_swap"
        (mock_c2 / "chains").mkdir(parents=True)
        seq_t = "ACGU" * 8
        h_t = s2io.rnet_s.key(seq_t)
        p_t = mock_c2 / "chains" / f"{h_t}.npz"
        np.savez(p_t, s_rnet=np.full((len(seq_t), 384), 0.0, dtype=np.float16), seq_len=len(seq_t))
        orig_npz_sha = core.sha256_file(p_t)
        (mock_c2 / "manifest.json").write_text(json.dumps({
            "weights_sha256": core.EXPECTED_RNET2_WEIGHT_SHA256,
            "items": [{"seq_sha256": h_t, "length": len(seq_t), "npz_sha256": orig_npz_sha}],
        }))
        prov_a = s2io.Stage2StrictRNet2Provider([mock_c2], verify_known_pins=False)
        arr_a = prov_a._load_chain(seq_t)
        np.savez(p_t, s_rnet=np.full((len(seq_t), 384), 1.0, dtype=np.float16), seq_len=len(seq_t))
        prov_b = s2io.Stage2StrictRNet2Provider([mock_c2], verify_known_pins=False)
        ok, act, lay, em, _ = _run_neg_audited(lambda: prov_b._load_chain(seq_t), (ValueError,), watch_dirs=[tdir], substr="SHA-256 mismatch")
        ledger.record(case_id="R6_neg_rnet2_same_manifest_swapped_tensor", next377_row="6_conditioning", group="R6_cond", entry="s2io.Stage2StrictRNet2Provider._load_chain", module_name="stage2_bioassembly_io_v3.py", input_sha=orig_npz_sha, expected="RAISED_ValueError(SHA-256 mismatch)", actual=act, passed=(ok and arr_a.shape == (32, 384)), first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        s2_router = core.StrictSignedRFMv4Stage2Router()
        from rfm_v4_provider import RFMv4PriorProvider
        oof_p = RFMv4PriorProvider(mode="train_oof", bindings_json=core.OOF6107_BINDINGS_PATH, folds_jsonl=core.FREEZE02_DIR / "folds.jsonl")
        dual_rfm = worker_v13.DualRouteRFMv4Provider(oof_provider=oof_p, stage2_router=s2_router)
        ok, act, lay, em, _ = _run_neg_audited(lambda: dual_rfm.build_cond(pdb_id="rfam15_rf01315", source_kind="real_pdb"), (ValueError,), watch_dirs=[tdir], substr="contradicts")
        ledger.record(case_id="R6_neg_dual_rfm_prefix_source_conflict", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha=core.EXPECTED_W12_BINDINGS_SHA256, expected="RAISED_ValueError(contradicts)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        sample_oof_pdb = next(k for k, v in oof_p.expected_route.items() if str(v).startswith("fold") and k in oof_p.bindings)
        actual_fold_int = int(str(oof_p.expected_route[sample_oof_pdb])[4:])
        wrong_fold = (actual_fold_int + 1) % 4
        ok, act, lay, em, _ = _run_neg_audited(lambda: dual_rfm.build_cond(pdb_id=sample_oof_pdb, source_kind="real_pdb", expected_fold=wrong_fold), (ValueError,), watch_dirs=[tdir], substr="fold")
        ledger.record(case_id="R6_neg_dual_rfm_wrong_fold", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha=core.EXPECTED_OOF6107_BINDINGS_SHA256, expected="RAISED_ValueError(fold)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        ok, act, lay, em, _ = _run_neg_audited(lambda: dual_rfm.build_cond(pdb_id="rfam15_rf01315", source_kind="rfam15", expected_rfm_key="rfam15_wrong"), (ValueError,), watch_dirs=[tdir], substr="rfm_key")
        ledger.record(case_id="R6_neg_dual_rfm_wrong_key_override", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha=core.EXPECTED_W12_BINDINGS_SHA256, expected="RAISED_ValueError(rfm_key)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        ok, act, lay, em, _ = _run_neg_audited(lambda: dual_rfm.build_cond(pdb_id="rfam15_rf99999", source_kind="rfam15"), (KeyError,), watch_dirs=[tdir], substr="missing")
        ledger.record(case_id="R6_neg_dual_rfm_missing_binding", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha=core.EXPECTED_W12_BINDINGS_SHA256, expected="RAISED_KeyError(missing)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        dual_no_s2 = worker_v13.DualRouteRFMv4Provider(oof_provider=oof_p, stage2_router=None)
        ok, act, lay, em, _ = _run_neg_audited(lambda: dual_no_s2.build_cond(pdb_id="rfam15_rf01315", source_kind="rfam15"), (RuntimeError,), watch_dirs=[tdir], substr="without signed W12")
        ledger.record(case_id="R6_neg_dual_rfm_missing_prior_provider", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha="none", expected="RAISED_RuntimeError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        mock_c3 = tdir / "NON_PRODUCTION_DEBUG_rnet_conflict"
        (mock_c3 / "chains").mkdir(parents=True)
        p_t3 = mock_c3 / "chains" / f"{h_t}.npz"
        np.savez(p_t3, s_rnet=np.full((len(seq_t), 384), 2.0, dtype=np.float16), seq_len=len(seq_t))
        c3_sha = core.sha256_file(p_t3)
        (mock_c3 / "manifest.json").write_text(json.dumps({
            "weights_sha256": core.EXPECTED_RNET2_WEIGHT_SHA256,
            "items": [{"seq_sha256": h_t, "length": len(seq_t), "npz_sha256": c3_sha}],
        }))
        ok, act, lay, em, _ = _run_neg_audited(lambda: s2io.Stage2StrictRNet2Provider([mock_c2, mock_c3], verify_known_pins=False), (ValueError,), watch_dirs=[tdir], substr="Conflicting signed RNet2")
        ledger.record(case_id="R6_neg_rnet2_dual_dir_cache_conflict", next377_row="6_conditioning", group="R6_cond", entry="s2io.Stage2StrictRNet2Provider", module_name="stage2_bioassembly_io_v3.py", input_sha=c3_sha, expected="RAISED_ValueError(Conflicting)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        bad_pair = torch.zeros((4, 4, 21), dtype=torch.float32)
        bad_pair[0, 3, 0] = 1.0
        bad_val = torch.ones((4, 4), dtype=torch.float32)
        bad_val[0, 3] = 0.0
        with patch.object(dual_rfm.stage2_full_provider, "build_cond", return_value={"rfm_used": True, "rfm_pair": bad_pair, "rfm_valid": bad_val, "prior_source": "eval_full"}):
            ok, act, lay, em, _ = _run_neg_audited(lambda: dual_rfm.build_cond(pdb_id="rfam15_rf01315", source_kind="rfam15"), (ValueError,), watch_dirs=[tdir], substr="unobserved window corners")
        ledger.record(case_id="R6_neg_unobserved_window_corner_nonzero", next377_row="6_conditioning", group="R6_cond", entry="DualRouteRFMv4Provider.build_cond", module_name="stage2_prefetch_worker_v1_3.py", input_sha="synthetic_corner", expected="RAISED_ValueError(unobserved window corners)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        fp_c = tdir / "NON_PRODUCTION_DEBUG_cache_tamper.pkl.gz"
        raw_c = b"approved_immutable_bytes"
        fp_c.write_bytes(raw_c)
        h_c = core.sha256_bytes(raw_c)
        vc = core.VerifiedImmutableByteCache(maxsize=4, reverify_disk=True)
        hit_ok = vc.get_bytes(fp_c, h_c) == raw_c
        fp_c.write_bytes(raw_c + b"TAMPER")
        ok, act, lay, em, _ = _run_neg_audited(lambda: vc.get_bytes(fp_c, h_c), (ValueError,), watch_dirs=[tdir], substr="POST_CACHE_TAMPER_DETECTED")
        ledger.record(case_id="R6_neg_post_cache_hit_disk_tamper", next377_row="6_conditioning", group="R6_cond", entry="core.VerifiedImmutableByteCache.get_bytes", module_name="stage2_s2fix369_core.py", input_sha=h_c, expected="RAISED_ValueError(POST_CACHE_TAMPER)", actual=act, passed=(hit_ok and ok), first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 7 · 学生与续训 (0-ULP 8,400/8,400, W14b signed 3-file preflight + student381, real $PAR parent, 64-hex replay!)
        # =====================================================================
        unequal_cnt = 0
        total_cmp = 0
        for i in range(1000):
            sw = [1.0, 0.7, 1.0, 0.7, 1.0, 0.8, 0.7, 1.0] + ([0.5, 0.5] if i % 5 == 0 else [])
            cw = [1.0 if v != 0.7 else 0.68 + i * 0.0003 for v in sw]
            ref_m = core.compute_step_loss_multipliers(sw, cw, world_size=2)
            sk_map = {1.0: "real_pdb", 0.7: "rfam15", 0.8: "tier1_tfg", 0.5: "onehop"}
            slots_s = [
                {"slot_idx": j, "source_kind": sk_map[s_v], "conf_weight": c_v, "conf_weight_hex": c_v.hex(),
                 "slot_loss_multiplier_raw": m_v, "slot_loss_multiplier_hex": m_v.hex()}
                for j, (s_v, c_v, m_v) in enumerate(zip(sw, cw, ref_m))
            ]
            got_m = train_v13.compute_and_verify_step_multipliers_exact(
                slots_s, {"real_pdb": 1.0, "rfam15": 0.7, "tier1_tfg": 0.8, "onehop": 0.5}, world_size=2
            )
            for j, m_v in enumerate(ref_m):
                total_cmp += 1
                if got_m[j].hex() != m_v.hex():
                    unequal_cnt += 1
        ledger.record(
            case_id="R7_pos_8400_multipliers_0ulp_exact", next377_row="7_student_resume", group="R7_train",
            entry="train_v13.compute_and_verify_step_multipliers_exact", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py",
            input_sha="1000_steps_8400_slots", expected="unequal=0/8400", actual=f"unequal={unequal_cnt}/{total_cmp}",
            passed=(total_cmp == 8400 and unequal_cnt == 0),
        )

        bad_slot_1ulp = [{
            "slot_idx": 0, "source_kind": "real_pdb", "conf_weight": 1.0, "conf_weight_hex": (1.0).hex(),
            "slot_loss_multiplier_raw": math.nextafter(2.0, 0.0), "slot_loss_multiplier_hex": math.nextafter(2.0, 0.0).hex(),
        }]
        ok, act, lay, em, _ = _run_neg_audited(lambda: train_v13.compute_and_verify_step_multipliers_exact(bad_slot_1ulp, {"real_pdb": 1.0}, world_size=2), (ValueError,), watch_dirs=[tdir], substr="0-ULP")
        ledger.record(case_id="R7_neg_multiplier_1ulp_drift_blocked", next377_row="7_student_resume", group="R7_train", entry="train_v13.compute_and_verify_step_multipliers_exact", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py", input_sha="1ulp", expected="RAISED_ValueError(0-ULP)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # Load real W14b signed 3-file schedule (positive without authority -> allowed ONLY for pinned LEGACY 3 files!)
        sw_def = {"real_pdb": 1.0, "onehop": 0.5, "rfam15": 0.7, "tier1_tfg": 0.8}
        leg_sched = core.strict_json_loads(core.read_verified_bytes(legacy_sched_dir / (auth381.PRE + "stage2_schedule.json"), auth381.LEGACY["schedule"]))
        leg_steps = [core.strict_json_loads(l) for l in core.read_verified_bytes(legacy_sched_dir / (auth381.PRE + "stage2_steps.jsonl"), auth381.LEGACY["steps"]).splitlines() if l.strip()]
        leg_src = core.strict_json_loads(core.read_verified_bytes(legacy_sched_dir / (auth381.PRE + "source.json"), auth381.LEGACY["source"]))

        _so, _sm, _sb, _bsr, _shs = train_v13.validate_schedule_dir_strict(
            legacy_sched_dir,
            expected_schedule_sha=auth381.LEGACY["schedule"],
            expected_steps_sha=auth381.LEGACY["steps"],
            expected_source_sha=auth381.LEGACY["source"],
            world_size=2,
            total_steps_cli=len(leg_steps),
            cli_source_weights=sw_def,
            unsafe_debug_only=True,
        )
        ledger.record(
            case_id="R7_pos_valid_schedule_preflight",
            next377_row="7_student_resume",
            group="R7_train",
            entry="train_v13.validate_schedule_dir_strict(W14b_signed_3files)",
            module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py",
            input_sha=auth381.LEGACY["schedule"],
            expected="PASS_2_steps_8_slots",
            actual=f"steps={len(_sb)},slots={len(_so['slots'])}",
            passed=(len(_sb) == 2 and len(_so["slots"]) == 8),
        )

        # Helper to deep-copy real W14b 3 files, apply semantic mutation preserving cross-references
        # (unless disabled), so each original + §381 semantic check fires BEFORE the final LEGACY SHA pin!
        def _write_sched_mut_dir(
            subname: str,
            mut_fn: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]], None]] = None,
            *,
            refresh_slot_shas: bool = True,
            sync_source_sha: bool = True,
            sync_embedded_source: bool = True,
            dup_step_line: bool = False,
        ) -> Tuple[Path, str, str, str]:
            sd = tdir / f"NON_PRODUCTION_DEBUG_{subname}"
            sd.mkdir(exist_ok=True)
            sc = copy.deepcopy(leg_sched)
            st = copy.deepcopy(leg_steps)
            sr = copy.deepcopy(leg_src)
            if mut_fn is not None:
                mut_fn(sc, st, sr)
            if sync_embedded_source:
                sc["stats"]["source"] = copy.deepcopy(sr)
            sr_sha = core.atomic_write_json(sd / (auth381.PRE + "source.json"), sr)
            if sync_source_sha:
                sc["stats"]["source_json_sha256"] = sr_sha
            if refresh_slot_shas:
                for sl in sc.get("slots", []) + sc.get("onehop_slots", []):
                    if isinstance(sl, dict):
                        sl["slot_sha256"] = core.canonical_json_sha256({k: v for k, v in sl.items() if k != "slot_sha256"})
            sc_sha = core.atomic_write_json(sd / (auth381.PRE + "stage2_schedule.json"), sc)
            if dup_step_line:
                line0 = core.strict_json_dumps(st[0])
                p_st = sd / (auth381.PRE + "stage2_steps.jsonl")
                p_st.write_text(line0 + "\n" + line0 + "\n", encoding="utf-8")
                st_sha = core.sha256_file(p_st)
            else:
                st_sha = core.atomic_write_jsonl(sd / (auth381.PRE + "stage2_steps.jsonl"), st)
            return sd, sc_sha, st_sha, sr_sha

        def _first_rfam(sc: Dict[str, Any]) -> Dict[str, Any]:
            return next(s for s in sc["slots"] if s["source_kind"] == "rfam15")

        # Original 9 R7_neg_sched_* checks (each verifying its EXACT semantic rejection layer!)
        def _mut_misorder_lmi(sc, st, sr):
            # Swap local_mi of step 1 rank 0 slots (indices 0 and 1): [0, 1] -> [1, 0]
            sc["slots"][0]["local_mi"] = 1
            sc["slots"][1]["local_mi"] = 0

        for cid, mfn, ref_sl, sync_sr, sync_emb, dup_st, cli_sw, t_cli, exp_sub in [
            ("R7_neg_sched_source_sha_mismatch", lambda sc, st, sr: sc["stats"].update(source_json_sha256="a" * 64), True, False, True, False, sw_def, 2, "source_json_sha256"),
            ("R7_neg_sched_duplicate_step", None, True, True, True, True, sw_def, 2, "Duplicate step"),
            ("R7_neg_sched_duplicate_slot_and_single_rank", lambda sc, st, sr: sc.update(slots=[sc["slots"][0], copy.deepcopy(sc["slots"][0])] + sc["slots"][4:]), False, True, True, False, sw_def, 2, "Duplicate"),
            ("R7_neg_sched_single_rank_only", lambda sc, st, sr: sc.update(slots=[s for s in sc["slots"] if s["rank_owner"] == 0]), True, True, True, False, sw_def, 2, "rank"),
            ("R7_neg_sched_cli_weight_1ulp_override", None, True, True, True, False, {**sw_def, "real_pdb": float(np.nextafter(1.0, 2.0))}, 2, "Unsigned CLI weight drift"),
            ("R7_neg_sched_missing_field", lambda sc, st, sr: sc["slots"][0].pop("pkl_sha256"), False, True, True, False, sw_def, 2, "missing"),
            ("R7_neg_sched_tampered_slot_sha", lambda sc, st, sr: sc["slots"][0].update(slot_sha256="b" * 64), False, True, True, False, sw_def, 2, "slot_sha256"),
            ("R7_neg_sched_wrong_total_steps_cli", None, True, True, True, False, sw_def, 99, "total_steps"),
            ("R7_neg_sched_misordered_local_mi", _mut_misorder_lmi, True, True, True, False, sw_def, 2, "local_mi"),
        ]:
            sd_x, sc_x, st_x, sr_x = _write_sched_mut_dir(
                cid, mfn, refresh_slot_shas=ref_sl, sync_source_sha=sync_sr, sync_embedded_source=sync_emb, dup_step_line=dup_st
            )
            ok, act, lay, em, _ = _run_neg_audited(
                lambda sd=sd_x, sc=sc_x, st=st_x, sr=sr_x, csw=cli_sw, tc=t_cli: train_v13.validate_schedule_dir_strict(
                    sd, expected_schedule_sha=sc, expected_steps_sha=st, expected_source_sha=sr,
                    world_size=2, total_steps_cli=tc, cli_source_weights=csw, unsafe_debug_only=True,
                ),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr=exp_sub,
            )
            ledger.record(
                case_id=cid, next377_row="7_student_resume", group="R7_train",
                entry="train_v13.validate_schedule_dir_strict", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py",
                input_sha=sc_x, expected=f"RAISED({exp_sub})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # ALL 11 student381.py missed schedule preflight checks + extra-top-field legacy SHA rejection!
        for cid, mfn, exp_sub in [
            ("R7_381_neg_sched_wrong_slot_weight", lambda sc, st, sr: _first_rfam(sc).update(source_weight=91.0, source_weight_hex=(91.0).hex()), "source_weight"),
            ("R7_381_neg_sched_gap_slot_idx", lambda sc, st, sr: _first_rfam(sc).update(slot_idx=900), "slot_idx"),
            ("R7_381_neg_sched_wrong_ncycle_on_slot", lambda sc, st, sr: _first_rfam(sc).update(n_cycle=4), "n_cycle"),
            ("R7_381_neg_sched_wrong_step_counts", lambda sc, st, sr: st[0].update(n_cycle=4, main_per_rank=1, source_counts={"rfam15": 99}), "step"),
            ("R7_381_neg_sched_step_order_reversed", lambda sc, st, sr: st.reverse(), "step_order"),
            ("R7_381_neg_sched_wrong_frozen_order_source", lambda sc, st, sr: sr["real_pdb_provenance"].update(freeze_order_sha256=core.sha256_bytes(b"unexpected")), "freeze_order_sha256"),
            ("R7_381_neg_sched_wrong_prior_key", lambda sc, st, sr: _first_rfam(sc).update(rfm_key="MISMATCH_TEST"), "rfm_key"),
            ("R7_381_neg_sched_distilled_msa_forced_off_unapproved", lambda sc, st, sr: _first_rfam(sc).update(force_rna_msa=False), "force_rna_msa"),
            ("R7_381_neg_sched_missing_digest_in_slot", lambda sc, st, sr: _first_rfam(sc).update(pkl_sha256=""), "pkl_sha256"),
            ("R7_381_neg_sched_wrong_stream", lambda sc, st, sr: _first_rfam(sc).update(stream="onehop"), "stream"),
            ("R7_381_neg_sched_missing_rna_msa_chains", lambda sc, st, sr: _first_rfam(sc).pop("rna_msa_chains"), "rna_msa_chains"),
            ("R7_381_neg_sched_extra_top_field_legacy_rejected", lambda sc, st, sr: sc.update(extra_unapproved_note="tamper_test"), "historical three-file authority"),
        ]:
            sd_x, sc_x, st_x, sr_x = _write_sched_mut_dir(cid, mfn)
            ok, act, lay, em, _ = _run_neg_audited(
                lambda sd=sd_x, sc=sc_x, st=st_x, sr=sr_x: train_v13.validate_schedule_dir_strict(
                    sd, expected_schedule_sha=sc, expected_steps_sha=st, expected_source_sha=sr,
                    world_size=2, total_steps_cli=2, cli_source_weights=sw_def, unsafe_debug_only=True,
                ),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr=exp_sub,
            )
            ledger.record(
                case_id=cid, next377_row="7_student_resume", group="R7_train",
                entry="train_v13.validate_schedule_dir_strict(§381)", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py",
                input_sha=sc_x, expected=f"RAISED({exp_sub})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # Post-resume confidence_head 1-ULP mutation detected!
        class _MiniHost:
            def __init__(self, v: float = 1.0) -> None:
                self.confidence_head = torch.nn.Linear(2, 2)
                with torch.no_grad():
                    self.confidence_head.weight.fill_(v)
                    self.confidence_head.bias.zero_()

        mm_head_mut = _MiniHost(1.0)
        h_before = core.compute_canonical_confidence_head_sha256(mm_head_mut)
        with torch.no_grad():
            mm_head_mut.confidence_head.weight[0, 0] = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
        ok, act, lay, em, _ = _run_neg_audited(
            lambda: core.verify_confidence_head_sha256(mm_head_mut, h_before, stage="post_resume"),
            (RuntimeError,),
            watch_dirs=[tdir],
            substr="CONFIDENCE_HEAD_SHA_MISMATCH",
        )
        ledger.record(case_id="R7_neg_post_resume_head_1ulp_drift", next377_row="7_student_resume", group="R7_train", entry="core.verify_confidence_head_sha256", module_name="stage2_s2fix369_core.py", input_sha=h_before, expected="RAISED_RuntimeError(CONFIDENCE_HEAD_SHA_MISMATCH)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # Parent EMA positive: REAL nested `$PAR/ema_eval.pt` + external `metadata.json` + `SHA256SUMS` + `state.pt`!
        # (Explicitly format round-trip positive ONLY, NEVER production parent!)
        par_sums, par_meta = auth381.metadata()
        real_ck = torch.load(auth381.PAR / "ema_eval.pt", map_location="cpu", weights_only=True, mmap=True)
        auth_ratio = auth381.require_rnet2_max_rms_ratio(auth381.step2())
        sd_ld, st_ld, ct_ld = s2io.validate_parent_ema_archive_dict(
            real_ck,
            real_ck["ema"],
            expected_parent_step=2,
            expected_parent_arm=auth381.ARM,
            expected_parent_host_sha256=auth381.HOST,
            expected_use_rfm=True,
            expected_use_rnet2=True,
            expected_prebuild_tbm=True,
            expected_rnet2_max_rms_ratio=auth_ratio,
        )
        ledger.record(
            case_id="R7_pos_parent_ema_with_contract_loaded",
            next377_row="7_student_resume",
            group="R7_train",
            entry="s2io.validate_parent_ema_archive_dict($PAR/ema_eval.pt)+auth381.metadata",
            module_name="stage2_bioassembly_io_v3.py",
            input_sha=auth381.EMA,
            expected="step=2,keys=3831,format=rnapro_v3.ddp.1,bridge=DORMANT",
            actual=f"step={st_ld},keys={len(sd_ld)},fmt={ct_ld['format']},bridge={ct_ld['manifest']['tbm_build_id']}",
            passed=(
                st_ld == 2
                and len(sd_ld) == 3831
                and ct_ld["format"] == auth381.FORMAT
                and ct_ld["manifest"]["tbm_build_id"] == "DORMANT"
                and par_meta["step"] == 2
                and auth381.canonical(ct_ld) == auth381.canonical(par_meta["contract"])
            ),
        )

        # Parent EMA negatives: original 5 + flat legacy rejection + nested tamper + missing authority + step0 blocked!
        def _student_ns(**ov: Any) -> NS:
            base = dict(
                authority_json=auth381.A,
                expected_authority_sha256=auth_sha,
                unsafe_debug_only=1,
                allow_step0_debug=0,
                enable_tbm=0,
                expected_confidence_head_sha256=auth381.HEAD,
                init_from_stage1_ema=str(auth381.PAR / "ema_eval.pt"),
                expected_parent_ema_sha256=auth381.EMA,
                expected_parent_step=2,
                expected_parent_arm=auth381.ARM,
                expected_parent_dir=str(auth381.PAR),
                ban_attestation_json=auth381.PIN_BAN_ATTESTATION_PATH,
                expected_ban_attestation_sha256=auth381.PIN_BAN_ATTESTATION_SHA,
                template_snapshot_json=auth381.PIN_TEMPLATE_SNAPSHOT_PATH,
                expected_template_snapshot_sha256=auth381.PIN_TEMPLATE_SNAPSHOT_SHA,
                rnet2_max_rms_ratio=auth_ratio,
                crop_size=384,
                full_max_tokens=384,
            )
            base.update(ov)
            return NS(**base)

        for cid, ov, sub in [
            ("R7_neg_parent_missing_anchors", dict(expected_parent_ema_sha256="", expected_confidence_head_sha256=""), "confidence head"),
            ("R7_neg_parent_wrong_step", dict(expected_parent_step=3500), "step or arm"),
            ("R7_neg_parent_wrong_arm", dict(expected_parent_arm="wrong_arm"), "step or arm"),
            ("R7_neg_parent_wrong_dir", dict(expected_parent_dir="/tmp"), "parent directory"),
            ("R7_381_neg_parent_missing_authority", dict(expected_authority_sha256=""), "external authority"),
            ("R7_381_neg_parent_step0_debug_blocked", dict(allow_step0_debug=1), "no step0"),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda o=ov: train_v13.validate_and_load_parent_ema_strict(model=None, args=_student_ns(**o)),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr=sub,
            )
            ledger.record(
                case_id=cid, next377_row="7_student_resume", group="R7_train",
                entry="train_v13.validate_and_load_parent_ema_strict", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py",
                input_sha=auth381.EMA, expected=f"RAISED({sub})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # Missing contract on real archive, old flat legacy format, tampered nested contract
        ck_no_contract = {k: v for k, v in real_ck.items() if k != "contract"}
        ck_flat_legacy = {
            "ema_only": True,
            "step": 2,
            "ema": {"w": torch.ones(2, 2)},
            "contract": {"step": 2, "arm": auth381.ARM, "host_sha256": auth381.HOST, "use_rfm": True, "use_rnet2": True, "prebuild_tbm_bridge": True},
        }
        ck_tampered_nested = dict(real_ck, contract=copy.deepcopy(real_ck["contract"]))
        ck_tampered_nested["contract"]["config"]["enable_tbm"] = True
        for cid, bad_ck, exp_sd, sub in [
            ("R7_neg_parent_missing_contract", ck_no_contract, real_ck["ema"], "structured parent schema"),
            ("R7_381_neg_parent_flat_legacy_format_rejected", ck_flat_legacy, {"w": torch.zeros(2, 2)}, "structured parent schema"),
            ("R7_381_neg_parent_nested_contract_tampered", ck_tampered_nested, real_ck["ema"], "dormant bridge"),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(
                lambda c=bad_ck, s=exp_sd: s2io.validate_parent_ema_archive_dict(
                    c, s, expected_parent_step=2, expected_parent_arm=auth381.ARM,
                    expected_parent_host_sha256=auth381.HOST, expected_use_rfm=True, expected_use_rnet2=True,
                    expected_prebuild_tbm=True, expected_rnet2_max_rms_ratio=auth_ratio,
                ),
                (ValueError, RuntimeError),
                watch_dirs=[tdir],
                substr=sub,
            )
            ledger.record(
                case_id=cid, next377_row="7_student_resume", group="R7_train",
                entry="s2io.validate_parent_ema_archive_dict", module_name="stage2_bioassembly_io_v3.py",
                input_sha=auth381.EMA, expected=f"RAISED({sub})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
            )

        # Full 64-hex replay checks (updated for W14c extended micro/pre_clip_norms_raw_hex fields)
        def _flip_last_hex(h: str) -> str:
            return h[:-1] + ("0" if h[-1] != "0" else "1")

        h_live = core.sha256_bytes(b"live_tensor_bytes")
        h_ema = core.sha256_bytes(b"ema_tensor_bytes")
        h_in = core.sha256_bytes(b"full_input_bytes")
        rec_orig = {
            "live_sha256": h_live,
            "ema_sha256": h_ema,
            "live_sha16": h_live[:16],
            "ema_sha16": h_ema[:16],
            "loss_hex": (1.25).hex(),
            "gstats_raw_hex": {"gn_host_pre": (0.5).hex()},
            "pre_clip_norms_raw_hex": {"host": (0.5).hex()},
            "cursor": {"next_step": 3, "cum_stats": {"slots": 16}},
            "micros": [{
                "slot_idx": 0,
                "slot_sha256": "a" * 64,
                "full_input_sha256": h_in,
                "raw_input_sha256": h_in,
                "msa_feature_sha256": "c" * 64,
                "msa_policy": {"reason": "distilled_signed_a3m"},
                "rnet2_receipt": {"n_valid_tokens": 30},
                "prior_receipt": {"rfm_used": True},
                "template_receipt": {"violations": 0},
                "rnet2_injection": [{"cycle": 0, "active": True}],
                "distilled_a3m_receipts": [],
                "loss_multiplier_hex": (1.0).hex(),
                "loss_hex": (1.25).hex(),
                "depth_feat_hex": (0.0).hex(),
                "req_rna_msa": False,
                "rna_nonq_depth": 0,
                "rfm_used": True,
                "rnet2_used": True,
                "tbm_used": False,
            }],
        }
        chk_r = train_v13.verify_replay_records_strict_64(rec_orig, copy.deepcopy(rec_orig))
        ledger.record(case_id="R7_pos_replay_64hex_exact", next377_row="7_student_resume", group="R7_train", entry="train_v13.verify_replay_records_strict_64", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py", input_sha=h_live, expected="all_exact", actual=str(chk_r), passed=all(chk_r.values()))
        for cid, mfn in [
            ("R7_neg_replay_flip_64th_live", lambda r: r.update(live_sha256=_flip_last_hex(h_live))),
            ("R7_neg_replay_flip_64th_ema", lambda r: r.update(ema_sha256=_flip_last_hex(h_ema))),
            ("R7_neg_replay_flip_64th_input", lambda r: r["micros"][0].update(full_input_sha256=_flip_last_hex(h_in))),
        ]:
            r_bad = copy.deepcopy(rec_orig)
            mfn(r_bad)
            ok, act, lay, em, _ = _run_neg_audited(lambda rb=r_bad: train_v13.verify_replay_records_strict_64(rec_orig, rb), (ValueError,), watch_dirs=[tdir])
            ledger.record(case_id=cid, next377_row="7_student_resume", group="R7_train", entry="train_v13.verify_replay_records_strict_64", module_name="train_rnapro_v3_stage2_distill_ddp_v1_3.py", input_sha=h_live, expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 8 · 评测与调试 (`eval_flagship_v3_j2_v1_4.py` via `w14c_authority.eval_cli`!)
        # =====================================================================
        ev_panel_rows = [core.strict_json_loads(l) for l in auth381.verified(auth381.PANEL, step2_auth["eval"]["panel_sha256"]).splitlines() if l.strip()]
        ev_row = ev_panel_rows[0]
        ev_p_sha = step2_auth["eval"]["panel_sha256"]
        ev_pos_dir = tdir / "NON_PRODUCTION_DEBUG_eval"

        # Run R8_pos_eval_main in a clean child Python subprocess (matching current -O mode)
        # so the student-only `consume381` audit hook (which blocks Full6107 in student processes)
        # does not collide with evaluation's legitimate Full6107 read in the same process!
        ev_pos_probe = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from types import SimpleNamespace as NS\n"
            "from unittest.mock import patch\n"
            f"sys.path.insert(0, {str(CODE_DIR)!r})\n"
            f"sys.path.insert(0, {str(SUITE_DIR)!r})\n"
            "import stage2_bioassembly_io_v3 as s2io\n"
            "import eval_flagship_v3_j2_v1_4 as eval_v14\n"
            "import w14c_authority as auth381\n"
            "auth_sha = auth381.step2()['authority_sha256']\n"
            f"ev_pos_dir = Path({str(ev_pos_dir)!r})\n"
            "ev_cap = {}\n"
            "def _mock_build_ev(**kw):\n"
            "    ev_cap['requested_rfm'] = kw['use_rfm']\n"
            "    ev_cap['expected_head'] = kw['expected_confidence_head_sha256']\n"
            "    return NS(use_rfm_branch=kw['use_rfm'], use_rnet2_s_only=kw['use_rnet2']), None, {'authority_sha256': auth_sha}\n"
            "def _mock_infer_ev(rows, **kw):\n"
            "    ev_cap['received_rfm_provider'] = kw['rfm_provider'] is not None\n"
            "    ev_cap['received_strict_rnet2'] = isinstance(kw['rnet2_provider'], s2io.Stage2StrictRNet2Provider)\n"
            "    ev_cap['enable_tbm'] = kw['enable_tbm']\n"
            "    ev_cap['custom_index'] = kw['allow_custom_rna_msa_index']\n"
            "    ev_cap['model_meta_auth'] = kw['model_meta'].get('authority_sha256')\n"
            "with patch.object(s2io, 'build_flagship_j2_model_strict', _mock_build_ev), patch.object(eval_v14, 'infer_and_score_v1_2', _mock_infer_ev):\n"
            "    eval_v14.main(auth381.eval_cli(ev_pos_dir, device='cpu'))\n"
            "print('EV_CAP_JSON:' + json.dumps(ev_cap, sort_keys=True))\n"
        )
        ev_proc = subprocess.run(
            [str(PY_BIN)] + opt_flag + ["-c", ev_pos_probe],
            env=env_cpu,
            capture_output=True,
            text=True,
            timeout=90,
        )
        ev_cap: Dict[str, Any] = {}
        if ev_proc.returncode == 0:
            for ln in ev_proc.stdout.splitlines():
                if ln.startswith("EV_CAP_JSON:"):
                    ev_cap = json.loads(ln.split("EV_CAP_JSON:", 1)[1])
        else:
            ev_cap = {"rc": ev_proc.returncode, "stderr": ev_proc.stderr[-400:]}
        ledger.record(
            case_id="R8_pos_eval_main_full6107_strict_rnet2_tbm_off",
            next377_row="8_eval_debug",
            group="R8_eval",
            entry="eval_flagship_v3_j2_v1_4.main(w14c_authority.eval_cli,isolated_eval_proc)",
            module_name="eval_flagship_v3_j2_v1_4.py",
            input_sha=ev_p_sha,
            expected="rfm=True,strict_rnet2=True,tbm=False,head_pinned=True,auth_meta=True,no_dummy_dir",
            actual=str(ev_cap),
            passed=(
                ev_proc.returncode == 0
                and ev_cap.get("received_rfm_provider") is True
                and ev_cap.get("received_strict_rnet2") is True
                and ev_cap.get("enable_tbm") is False
                and ev_cap.get("expected_head") == auth381.HEAD
                and ev_cap.get("model_meta_auth") == auth_sha
                and not ev_pos_dir.exists()
            ),
        )

        # Pre-read panel gate rejections
        for cid, bad_row in [
            ("R8_neg_panel_future_date_preread", {**ev_row, "release_date": "2025-07-01"}),
            ("R8_neg_panel_missing_pkl_sha_preread", {k: v for k, v in ev_row.items() if k != "pkl_sha256"}),
            ("R8_neg_panel_sealed_id_preread", {**ev_row, "pdb_id": "sealed71_x"}),
        ]:
            ok, act, lay, em, _ = _run_neg_audited(lambda r=bad_row: eval_v14.preflight_eval_panel_before_any_read([r]), (ValueError,), watch_dirs=[tdir])
            ledger.record(case_id=cid, next377_row="8_eval_debug", group="R8_eval", entry="eval_v14.preflight_eval_panel_before_any_read", module_name="eval_flagship_v3_j2_v1_4.py", input_sha=ev_p_sha, expected="RAISED_ValueError", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # Eval CLI negative controls built from genuine `w14c_authority.eval_cli` (so each hits its exact gate!)
        ev_neg_dir = tdir / "NON_PRODUCTION_DEBUG_eval_neg"
        base_ev_args = auth381.eval_cli(ev_neg_dir, device="cpu")
        for cid, mod_argv, excs, sub in [
            ("R8_neg_eval_unsigned_oof_mode", _replace_or_add_cli_flag(base_ev_args, "--rfm_v4_mode", "train_oof"), (ValueError, RuntimeError), "Full6107"),
            ("R8_neg_eval_unapproved_tbm_on", _replace_or_add_cli_flag(base_ev_args, "--enable_tbm", "1"), (ValueError, RuntimeError), "TBM"),
            ("R8_neg_eval_empty_rfm_bindings", _replace_or_add_cli_flag(base_ev_args, "--rfm_v4_bindings", ""), (ValueError, RuntimeError), "Full6107"),
            ("R8_neg_eval_missing_head_prod", _replace_or_add_cli_flag(base_ev_args, "--expected_confidence_head_sha256", ""), (ValueError, RuntimeError), "confidence head"),
            ("R8_neg_eval_debug_prod_tag_collision", _replace_or_add_cli_flag(base_ev_args, "--tag", "prod_like_tag"), (ValueError, RuntimeError), "NON_PRODUCTION_DEBUG"),
            ("R8_381_neg_eval_missing_authority", _remove_cli_flags(base_ev_args, ("--authority_json", "--expected_authority_sha256")), (SystemExit, ValueError, RuntimeError), ""),
        ]:
            ok, act, lay, em, ef = _run_neg_audited(
                lambda av=mod_argv: eval_v14.main(av),
                excs,
                watch_dirs=[tdir],
                substr=sub,
            )
            ledger.record(
                case_id=cid, next377_row="8_eval_debug", group="R8_eval",
                entry="eval_flagship_v3_j2_v1_4.main", module_name="eval_flagship_v3_j2_v1_4.py",
                input_sha=ev_p_sha, expected=f"RAISED({sub or 'ERROR'})", actual=act, passed=ok,
                first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff",
                detail={"emitted_files": ef} if ef else None,
            )

        leg_tbm = tdir / "NON_PRODUCTION_DEBUG_legacy_tbm.json"
        leg_sha = core.atomic_write_json(leg_tbm, {
            "tbm_authorized": True, "tbm_accepted_dir": "/x/freeze01/tbm/accepted",
            "tbm_build_id": "a" * 64, "tbm_catalog_sha256": "b" * 64, "tbm_bridge_weights_sha256": "c" * 64,
        })
        ok, act, lay, em, _ = _run_neg_audited(lambda: core.verify_tbm_approval_artifact(leg_tbm, leg_sha), (RuntimeError,), watch_dirs=[tdir], substr="freeze01/tbm/accepted")
        ledger.record(case_id="R8_neg_legacy_freeze01_tbm_blocked", next377_row="8_eval_debug", group="R8_eval", entry="core.verify_tbm_approval_artifact", module_name="stage2_s2fix369_core.py", input_sha=leg_sha, expected="RAISED_RuntimeError(freeze01)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        ex_real = u_f02[0]
        ok, act, lay, em, _ = _run_neg_audited(lambda: eval_v14.load_verified_bioassembly_bytes_only(Path(ex_real["bioassembly_pkl"]), "f" * 64, pdb_id=ex_real["pdb_id"]), (ValueError,), watch_dirs=[tdir], substr="SHA-256 mismatch")
        ledger.record(case_id="R8_neg_eval_pkl_bytes_tamper", next377_row="8_eval_debug", group="R8_eval", entry="eval_v14.load_verified_bioassembly_bytes_only", module_name="eval_flagship_v3_j2_v1_4.py", input_sha=ex_real["pkl_sha256"], expected="RAISED_ValueError(SHA-256 mismatch)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        ok, act, lay, em, _ = _run_neg_audited(
            lambda: eval_v14.infer_and_score_v1_2(
                [ev_row], model=NS(use_rfm_branch=True, use_rnet2_s_only=True), cfg=NS(enable_tf32=False),
                model_meta={"authority_sha256": auth_sha}, out_dir=tdir / "NON_PRODUCTION_DEBUG_ev_empty_rfm",
                tag="NON_PRODUCTION_DEBUG_empty_rfm", seed_prefix="S",
                device=torch.device("cpu"), rfm_provider=None, rnet2_provider=None, non_prod_debug=True,
            ),
            (RuntimeError,),
            watch_dirs=[tdir],
            substr="requires signed rfm_provider",
        )
        ledger.record(case_id="R8_neg_eval_infer_empty_rfm_provider", next377_row="8_eval_debug", group="R8_eval", entry="eval_v14.infer_and_score_v1_2", module_name="eval_flagship_v3_j2_v1_4.py", input_sha=ev_p_sha, expected="RAISED_RuntimeError(requires signed rfm_provider)", actual=act, passed=ok, first_exception_layer=lay, prod_file_emitted=em, prod_file_audit_mode="dir_diff")

        # =====================================================================
        # ROW 9 · 交付 & 既有回归 (AST 0 assert on ALL *.py in CODE_DIR, metrics369/rgeom369 bit-exact,
        # W6 10-pkg, 35 RNAs, 8-nt layout, 739 crosswalk, CLI hard-blocks + missing-authority CLIs!)
        # =====================================================================
        missing_req = [m for m in (REQUIRED_ORIGINAL_9_MODULES + REQUIRED_W14C_EXTRA_MODULES) if m not in MODULE_SHAS]
        per_mod_asserts = {
            p.name: sum(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(p.read_bytes(), filename=str(p))))
            for p in ALL_CODE_PY_FILES
        }
        tot_asserts = sum(per_mod_asserts.values())
        ledger.record(
            case_id="R9_ast_zero_asserts_all_9_modules",
            next377_row="9_delivery",
            group="R9_regression",
            entry="ast.parse(sorted(CODE_DIR.glob('*.py')))",
            module_name="stage2_s2fix369_core.py",
            input_sha=core.canonical_json_sha256(MODULE_SHAS),
            expected="0_asserts_and_all_required_modules_present",
            actual=f"asserts={tot_asserts},n_files={len(ALL_CODE_PY_FILES)},missing={missing_req}",
            passed=(tot_asserts == 0 and len(missing_req) == 0),
            detail={"per_file_asserts": per_mod_asserts},
        )

        # metrics369 & rgeom369 bit-exact checks (`N=1025`, 24 perms)
        m369_ns: Dict[str, Any] = {}
        exec(compile((C2_P368 / "metrics369.py").read_bytes(), "metrics369.py", "exec"), m369_ns)
        r369_ns: Dict[str, Any] = {"__file__": str(C2_P368 / "rgeom369.py")}
        exec(compile((C2_P368 / "rgeom369.py").read_bytes(), str(C2_P368 / "rgeom369.py"), "exec"), r369_ns)

        ref1025 = np.arange(1025, dtype=np.float64)[:, None] * np.array([[50.0, 0.0, 0.0]])
        ref1025[1] = [30.0, 0.0, 0.0]
        ref1025[-1] = ref1025[-2] + [10.0, 0.0, 0.0]
        pred1025 = ref1025.copy()
        pred1025[1] = [35.0, 0.0, 0.0]
        l1025 = core.lddt(pred1025, ref1025)
        ledger.record(case_id="R9_strict_30A_N1025", next377_row="9_delivery", group="R9_regression", entry="core.lddt", module_name="stage2_s2fix369_core.py", input_sha="N1025", expected="1.0", actual=str(l1025), passed=(l1025 == 1.0 and m369_ns["lddt"](pred1025, ref1025) == 1.0))

        grid = np.arange(12, dtype=np.float64)[:, None] * np.array([[3.0, 0.0, 0.0]])
        trap120 = [grid, grid, grid, grid * 1.20]
        c_ref = m369_ns["consensus"](trap120, [0.1, 0.1, 0.1, 0.2], [0, 1, 2, 3], compute_rna_tm_score)
        p24_ok = all(
            core.consensus([trap120[i] for i in perm], [[0.1, 0.1, 0.1, 0.2][i] for i in perm], list(perm), compute_rna_tm_score)["sym_pairwise_c1_lddt_mean_hex"] == c_ref["sym_pairwise_c1_lddt_mean_raw"].hex()
            for perm in itertools.permutations(range(4))
        )
        ledger.record(case_id="R9_24perm_bitexact_vs_metrics369", next377_row="9_delivery", group="R9_regression", entry="core.consensus", module_name="stage2_s2fix369_core.py", input_sha="24perms", expected="True", actual=str(p24_ok), passed=p24_ok)

        # W6 10-package exact replay (`2/10`, `37 vs 30` clashes, `10/10` mirrors!)
        w6_pkls = sorted((HUB / "node4090/w6_stage2_distill_engine").glob("*/bioassemblies/*.pkl.gz"))
        w6_stats = {"n": 0, "n_centers": 0, "bond_counts": 0, "o3p": 0, "over015": 0, "non_o3p_bad": 0, "nb20_all": 0, "nb20_old_scope": 0, "old_export_abs_pass": 0, "mirrors_rejected": 0}
        for pp in w6_pkls:
            bio = pickle.loads(gzip.decompress(pp.read_bytes()))
            aa = bio["atom_array"]
            seqs = list(bio["sequences"].values())
            ak, bd, el = core.extract_atom_topology_with_elements(aa)
            g_w = core.native_abs_geom_audit(aa.coord, seqs, ak, bd, elements=el)
            g_r = r369_ns["native_abs_geom_audit"](aa.coord, seqs, ak, bd)
            core.check(all(g_w[k] == g_r[k] for k in ("ncenters", "chiral_bad", "non_o3p_bad", "o3p_bad_145_178", "nb_clash_20", "passes_hard_gate")), f"rgeom369 mismatch on {pp.name}")
            mir = aa.coord.copy()
            mir[:, 0] *= -1.0
            g_m = core.native_abs_geom_audit(mir, seqs, ak, bd, elements=el)
            w6_stats["n"] += 1
            w6_stats["n_centers"] += g_w["ncenters"]
            w6_stats["bond_counts"] += g_w["non_o3p_total"]
            w6_stats["o3p"] += g_w["o3p_total"]
            w6_stats["over015"] += g_w["over015"]
            w6_stats["non_o3p_bad"] += g_w["non_o3p_bad"]
            w6_stats["nb20_all"] += g_w["nb_clash_20"]
            w6_stats["nb20_old_scope"] += g_w["nonadjacent_clash_20"]
            w6_stats["old_export_abs_pass"] += int(g_w["passes_hard_gate"])
            w6_stats["mirrors_rejected"] += int(not g_m["passes_hard_gate"] and g_m["n_flipped"] == g_m["ncenters"])
        tg369 = json.loads((C2_P368 / "testgeom369.json").read_text())["fixture_replay"]
        ledger.record(case_id="R9_w6_10pkg_exact_match_testgeom369", next377_row="9_delivery", group="R9_regression", entry="core.native_abs_geom_audit", module_name="stage2_s2fix369_core.py", input_sha=core.RCCD369_SHA256, expected=str(tg369), actual=str(w6_stats), passed=all(w6_stats[k] == tg369[k] for k in w6_stats), detail=w6_stats)

        # 35 historical RNAs chirality (`4,940/4,940` mirrors blocked, `0` raw flips!)
        cal_rows = [json.loads(l) for l in (LEGACY / "group_sync_20261218/work_codex2/phase0_366/cal367.jsonl").open() if l.strip()]
        cat = {r["pdb_id"]: r for r in (json.loads(l) for l in (core.FREEZE02_DIR / "catalog.jsonl").open() if l.strip())}
        pred_dir = HUB / "node4090/w3_inner84_reranker_topo/predictions/inner84_D_1a_v2a"
        ccd = core.load_rccd369()
        h_centers = h_raw_bad = h_mir_bad = h_mir_struct = 0
        for r in cal_rows:
            p = r["pdb"]
            bio = pickle.loads(gzip.decompress(Path(cat[p]["bioassembly_pkl"]).read_bytes()))
            aa = bio["atom_array"]
            with np.load(pred_dir / f"{p}.npz", allow_pickle=False) as z:
                pr = z["pred_coords"][r["top"]].astype(np.float64)
            mir = pr.copy()
            mir[:, 0] *= -1.0
            by_res: Dict[Tuple[int, int, str], Dict[str, int]] = {}
            for i in range(len(aa)):
                rn = str(aa.res_name[i]).strip().upper()
                if rn in ("A", "C", "G", "U") and bool(aa.is_rna[i]):
                    by_res.setdefault((int(aa.asym_id_int[i]), int(aa.res_id[i]), rn), {})[str(aa.atom_name[i]).strip()] = i
            st_mb = 0
            for (_a, _rid, rn), tab in by_res.items():
                for cname, y in ccd[rn]["centers"].items():
                    req_ns = [cname] + list(y["neighbors"])
                    if not all(n in tab for n in req_ns):
                        continue
                    t = np.asarray([tab[n] for n in req_ns], dtype=np.int64)
                    vref = float(y["triple_product_A3"])
                    h_centers += 1
                    if core._chiral_triple_product(pr, t) / vref < 0.5:
                        h_raw_bad += 1
                    if core._chiral_triple_product(mir, t) / vref < 0.5:
                        h_mir_bad += 1
                        st_mb += 1
            if st_mb > 0:
                h_mir_struct += 1
        ledger.record(case_id="R9_hist35_4940_mirrors_blocked_0fp", next377_row="9_delivery", group="R9_regression", entry="core.load_rccd369", module_name="stage2_s2fix369_core.py", input_sha=core.RCCD369_SHA256, expected="4940/0/4940/35", actual=f"{h_centers}/{h_raw_bad}/{h_mir_bad}/{h_mir_struct}", passed=(h_centers == 4940 and h_raw_bad == 0 and h_mir_bad == 4940 and h_mir_struct == 35))

        # 8-nt multi-chain layout & 739/739 crosswalk369 & 26 same-seq pairs
        layout_ok = all(core.classify_rfm_route_and_view(lens) == exp for lens, exp in [([508, 508], ("full", "full", 1024)), ([508, 509], ("full", "window_1024_512_right", 1025)), ([746, 746], ("full", "window_1024_512_right", 1500)), ([746, 747], ("OFF", "OFF", 1501))])
        cw_by_exp, _, _ = core.load_verified_tfg_crosswalk369()
        cw_ok = len(cw_by_exp) == 739 and all(s2_router.resolve_tfg_key(export_pdb_id=ep)[0] == row["rfm_key"] for ep, row in cw_by_exp.items())
        tier1_hints = list(sched_v3._load_tier1_reference_index().values())
        sseq = core.audit_same_seq_shape_dms_pairs(tier1_hints)
        ledger.record(case_id="R9_layout_crosswalk739_sameseq26", next377_row="9_delivery", group="R9_regression", entry="core.classify_rfm_route_and_view+crosswalk369", module_name="stage2_s2fix369_core.py", input_sha=core.CROSSWALK369_SHA256, expected="layout=True,cw739=True,sseq=26", actual=f"layout={layout_ok},cw={len(cw_by_exp)}/{cw_ok},sseq={sseq['n_shared_seq_shas']}", passed=(layout_ok and cw_ok and sseq["n_shared_seq_shas"] == 26))

        # Original 3 CLI hard-blocks (upgraded per 023/compat_pool.md so EVERY case hits its exact semantic violation!)
        # + 5 NEW CLI missing-authority hard-blocks covering ALL 5 main business CLIs!
        cli_cases: List[Tuple[str, str, List[str], str]] = [
            (
                "R9_cli_rfam_empty_ckpt",
                "generate_stage2_rfam_teacher_v3.py",
                [
                    "--unsafe_debug_only", "1", "--allow_step0_debug", "0", "--enable_tbm", "0",
                    "--expected_confidence_head_sha256", auth381.HEAD,
                    "--authority_json", str(auth381.A), "--expected_authority_sha256", auth_sha,
                ],
                "unapproved parent",
            ),
            (
                "R9_cli_tfg_unsigned_msa_off",
                "generate_stage2_tfg_teacher_v3.py",
                [
                    "--unsafe_debug_only", "1", "--allow_step0_debug", "0", "--enable_tbm", "0",
                    "--ckpt_path", str(auth381.PAR / "ema_eval.pt"),
                    "--expected_parent_ema_sha256", auth381.EMA,
                    "--expected_parent_step", "2", "--expected_parent_arm", auth381.ARM,
                    "--rnet2_max_rms_ratio", str(auth_ratio),
                    "--expected_confidence_head_sha256", auth381.HEAD,
                    "--authority_json", str(auth381.A), "--expected_authority_sha256", auth_sha,
                    "--shard_id", "0", "--num_shards", "1", "--n_cycle", "4", "--n_step", "200",
                    "--seed_prefix", auth381.SEEDS["tfg"],
                    "--hint_ids", ",".join(auth381.ROSTER["tfg"]),
                    "--dance_replicas", "4",
                    "--explicit_msa_off_arm", "1",
                ],
                "unauthorized ON/OFF policy",
            ),
            (
                "R9_cli_sched_allow_repaired",
                "build_stage2_mixed_schedule_v3.py",
                [
                    "--rfam_manifests", "x", "--expected_rfam_manifest_shas", "{}",
                    "--tfg_manifests", "y", "--expected_tfg_manifest_shas", "{}",
                    "--stage_tag", "STAGE2_DEBUG_SMOKE", "--unsafe_debug_only", "1", "--allow_step0_debug", "0",
                    "--total_steps", "3", "--world_size", "2", "--main_per_rank", "4",
                    "--verify_real_pkl_bytes", "1", "--force_onehop_on_last_step", "1", "--seed", "20261231",
                    "--expected_confidence_head_sha256", auth381.HEAD,
                    "--authority_json", str(auth381.A), "--expected_authority_sha256", auth_sha,
                    "--rfam_summaries", "r", "--expected_rfam_summary_shas", "{}",
                    "--tfg_summaries", "t", "--expected_tfg_summary_shas", "{}",
                    "--rfam_allow_repaired_geom_gate", "1",
                ],
                "W14c/schedule: repaired geometry forbidden",
            ),
            ("R9_381_cli_rfam_missing_authority", "generate_stage2_rfam_teacher_v3.py", [], "--authority_json"),
            ("R9_381_cli_tfg_missing_authority", "generate_stage2_tfg_teacher_v3.py", [], "--authority_json"),
            ("R9_381_cli_sched_missing_authority", "build_stage2_mixed_schedule_v3.py", ["--rfam_manifests", "x", "--expected_rfam_manifest_shas", "{}", "--tfg_manifests", "y", "--expected_tfg_manifest_shas", "{}"], "--authority_json"),
            ("R9_381_cli_train_missing_authority", "train_rnapro_v3_stage2_distill_ddp_v1_3.py", [], "--authority_json"),
            ("R9_381_cli_eval_missing_authority", "eval_flagship_v3_j2_v1_4.py", ["--panel", str(auth381.PANEL), "--tag", "NON_PRODUCTION_DEBUG_noauth"], "--authority_json"),
        ]
        for cid, sc, extra, exp_sub in cli_cases:
            sub = tdir / f"NON_PRODUCTION_DEBUG_{cid}"
            sub.mkdir()
            args_with_out = extra + ["--out_dir", str(sub)] if sc != "train_rnapro_v3_stage2_distill_ddp_v1_3.py" else extra + ["--out_dir", str(sub)]
            rc, out_txt, emitted, det = _run_cli(sc, args_with_out, sub, expect_substr=exp_sub)
            passed_cli = (rc != 0) and (not emitted) and bool(det["substr_ok"])
            ledger.record(
                case_id=cid,
                next377_row="9_delivery",
                group="R9_regression",
                entry=f"CLI:{sc}",
                module_name=sc,
                input_sha="cli",
                expected=f"rc!=0,prod_emitted=False,substr={exp_sub}",
                actual=f"rc={rc},emitted={emitted},substr_ok={det['substr_ok']}",
                passed=passed_cli,
                first_exception_layer="cli_hard_block",
                prod_file_emitted=emitted,
                prod_file_audit_mode="cli_dir_diff_and_hook",
                detail=det,
            )

    row_counts = dict(Counter(r["next377_row"] for r in ledger.rows))
    neg_rows = [r for r in ledger.rows if "_neg_" in r["case_id"] or "_cli_" in r["case_id"]]
    all_neg_audited = all(r["prod_file_audit_mode"] in ("dir_diff", "cli_dir_diff_and_hook") for r in neg_rows)
    return {
        "package_edition": core.PACKAGE_EDITION,
        "python_optimize_O": not __debug__,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "authority_sha256": auth_sha,
        "module_shas": MODULE_SHAS,
        "n_code_py_files": len(ALL_CODE_PY_FILES),
        "n_cases": len(ledger.rows),
        "n_passed": sum(int(r["passed"]) for r in ledger.rows),
        "n_failed": sum(int(not r["passed"]) for r in ledger.rows),
        "n_neg_and_cli_cases": len(neg_rows),
        "all_neg_cases_dir_audited": all_neg_audited,
        "any_prod_file_emitted_on_neg": any(r["prod_file_emitted"] for r in neg_rows),
        "cases_by_next377_row": row_counts,
        "ledger": ledger.rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="W14c S2-FIX-381.1 Full End-to-End Closure Verification")
    ap.add_argument("--out_json", type=Path, required=True)
    args = ap.parse_args()
    ledger = AuditLedger()
    res = run_all_checks(ledger)
    core.check(
        res["n_failed"] == 0
        and res["all_neg_cases_dir_audited"]
        and not res["any_prod_file_emitted_on_neg"]
        and not res["cuda_initialized"],
        "W14c verification failed!",
    )
    sha = core.atomic_write_json(args.out_json, res)
    print(
        f"[W14C-VERIFY PASS] edition={res['package_edition']} opt_O={res['python_optimize_O']} "
        f"cases={res['n_passed']}/{res['n_cases']} neg_audited={res['n_neg_and_cli_cases']} "
        f"rows={len(res['cases_by_next377_row'])}/9 cuda={res['cuda_initialized']} "
        f"out={args.out_json.name} sha={sha[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
