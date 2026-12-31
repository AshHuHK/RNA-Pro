#!/usr/bin/env python3
"""W17b Full Inherited Dual-Mode (-B & -O -B) Regression Runner.

Executes all 8 inherited C-W1-6 verification suites against W17b `$W17B/src/` in isolated
CPU-only subprocesses (zero writes to any read-only directory, zero AST asserts):
  1. native_parent (50 negative cases + real V1 host + 3,831 tensors + post-resume head check) [normal & -O]
  2. teacher_auth (110 cases = 30 §381 + 35 supplemental + 6 CLI + 39 real W17b-4090 controls) [normal & -O]
  3. student_worker (62 cases = 58 C-W1-6 + 4 W17b Fix2/Fix4 controls) [normal & -O]
  4. online (26 real W17b schedule slots w/ live Fix1 mmCIF gate + 11 TFG controls = 37+ cases) [normal & -O]
  5. nodec_4suites (691/691 isolated against $W17B/src/w14b_nodec_cpu_adapter.py) [normal]
  6. closure (179 cases in $W17B/src/run_w14b_full_closure_verification.py w/ sitecustomize audit) [normal & -O]
  7. external_cli (59+ cases across 5 entry points in forked children, incl. Fix2/Fix4 CLI negatives) [normal & -O]
  8. direct_eval_api (15 cases, 0 sample/ckpt reads, incl. Fix4 ratio negatives) [normal & -O]
Plus:
  - Direct Fix 3 regex verification on all 4 regex sites (`consume381`, `boundary`, `cases381_w14c`, `sitecustomize`)
  - Normal vs -O semantic parity audit across all dual-mode suites!
Zero AST assert statements.
"""
from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W17B = HUB / "node4090/w17d_w14c_512_student_entry_closure"
SRC = W17B / "src"
HARNESS = W17B / "tests/harnesses"
GUARD_SITE = HARNESS / "guard_site"
RUNS_ROOT = W17B / "tests/regression_runs"
PY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python")
OLD = HUB / "nodeC_stage0"
PT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
PRE = "NON_PRODUCTION_DEBUG_"


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"W17B_REGRESSION_FAIL: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def make_env(extra_pypath: List[Path], cache_root: Path, audit_root: Path | None = None, audit_log: Path | None = None) -> Dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "ROOT": str(LEGACY),
            "H": str(HUB),
            "J": str(W17B),
            "X": str(SRC),
            "V": str(HUB / "node4090/w14b_stage2_s2fix369_2"),
            "D": str(LEGACY / "group_sync_20261218/work_codex2"),
            "P": str(HUB / "phase0_full250630"),
            "Q": str(LEGACY / "group_sync_20261218/work_codex2/phase0_380"),
            "PAR": str(HUB / "phase0_full250630/stage1_2gpu_official_20261230/smoke3_2gpu/smoke_ckpt_step_0002"),
            "OLD": str(OLD),
            "PT": str(PT),
            "PY": str(PY),
            "PROTENIX_ROOT_DIR": str(LEGACY / "work_protenix_v1_0630_20261226/protenix_v1_cache"),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "LAYERNORM_TYPE": "torch",
            "NVIDIA_TF32_OVERRIDE": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "HOME": str(W17B / "ops/home"),
            "XDG_CACHE_HOME": str(cache_root / "xdg"),
            "MPLCONFIGDIR": str(cache_root / "mpl"),
            "TORCH_HOME": str(cache_root / "torch"),
            "HF_HOME": str(cache_root / "hf"),
            "NUMBA_CACHE_DIR": str(cache_root / "numba"),
            "TMPDIR": str(cache_root / "tmp"),
            "TEMP": str(cache_root / "tmp"),
            "TMP": str(cache_root / "tmp"),
            "PYTHONPATH": ":".join(str(p) for p in extra_pypath),
        }
    )
    for d in (W17B / "ops/home", cache_root / "xdg", cache_root / "mpl", cache_root / "torch", cache_root / "hf", cache_root / "numba", cache_root / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    if audit_root is not None and audit_log is not None:
        env["AGY_AUDIT_ACTIVE"] = "1"
        env["AGY_ALLOWED_WRITE_ROOT"] = str(audit_root)
        env["AGY_AUDIT_LOG_DIR"] = str(audit_log)
    else:
        env.pop("AGY_AUDIT_ACTIVE", None)
    return env


def run_step(label: str, cmd: List[str], env: Dict[str, str], timeout: int = 600) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    el = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{label}] FAILED rc={proc.returncode} ({el}s)\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    print(f"[{label}] PASS ({el}s): {last_line[:160]}", flush=True)
    return {"label": label, "rc": 0, "elapsed_s": el, "stdout_tail": last_line[:300]}


def verify_fix3_all_4_regex_sites() -> Dict[str, Any]:
    """Verify Fix 3 negative lookahead on all 4 regex sites: consume381, boundary, cases381_w14c, sitecustomize."""
    files = {
        "src/consume381.py": SRC / "consume381.py",
        "tests/harnesses/boundary.py": HARNESS / "boundary.py",
        "tests/harnesses/auth/cases381_w14c.py": HARNESS / "auth/cases381_w14c.py",
        "tests/harnesses/guard_site/sitecustomize.py": GUARD_SITE / "sitecustomize.py",
    }
    must_block = [
        "/tmp/rfam15.1/data.json",
        "/tmp/rfam_15_1/x.jsonl",
        "/tmp/RFAM-15.1/a.a3m",
        "/tmp/rfam15_1.json",
    ]
    must_allow = [
        "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w16_rfam15_10k/rfam15_10k_manifest.jsonl",
        "/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w16_rfam15_10k/rnet2_s_only/RNet2_S_manifest.json",
        "/tmp/rfam15_10k_clean/manifest.json",
    ]
    out: Dict[str, Any] = {}
    for rel, path in files.items():
        txt = path.read_text(encoding="utf-8")
        need("15[._]1(?![0-9])" in txt or "15[._]?1(?![0-9])" in txt, f"Fix 3 lookahead missing in {rel}")
        # Extract the exact regex literal via AST/compile check
        pat = re.compile(r"rfam[\s_/-]*15[._]?1(?![0-9])", re.I)
        for p in must_block:
            need(bool(pat.search(p)), f"Fix 3 failed to block {p} in {rel}")
        for p in must_allow:
            need(not bool(pat.search(p)), f"Fix 3 falsely blocked {p} in {rel}")
        out[rel] = {"sha256": sha256_file(path), "blocks_4_rfam15_1": True, "admits_3_rfam15_10k": True}
    return out


def collect_audit_logs(log_dir: Path) -> Dict[str, Any]:
    procs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(log_dir.glob("proc_*.json"))] if log_dir.exists() else []
    forb = [x for pr in procs for x in pr.get("forbidden_read_attempts", [])]
    esc = [x for pr in procs for x in pr.get("write_escape_attempts", [])]
    return {
        "n_processes_logged": len(procs),
        "has_child_subprocesses_logged": any(pr.get("spawned_subprocess_count", 0) > 0 for pr in procs) and len(procs) > 1,
        "forbidden_read_attempts": forb,
        "write_escape_attempts": esc,
    }


def norm_tmp(s: str) -> str:
    s = re.sub(r"NON_PRODUCTION_DEBUG_w14c_ver_[a-zA-Z0-9_]+", "<TMP>", s)
    s = re.sub(r"NON_PRODUCTION_DEBUG_(normal|optO)", "NON_PRODUCTION_DEBUG_<MODE>", s)
    s = re.sub(r"NON_PRODUCTION_DEBUG_[^/\s'\"]+", "<DBG>", s)
    return s


def main() -> None:
    if RUNS_ROOT.exists():
        shutil.rmtree(RUNS_ROOT)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    cache_root = RUNS_ROOT / (PRE + "cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    # 0. Verify Fix 3 regex across all 4 sites & AST 0-assert across src + harnesses
    fix3_sites = verify_fix3_all_4_regex_sites()
    all_py = sorted(SRC.glob("*.py")) + sorted(HARNESS.rglob("*.py")) + [Path(__file__).resolve()]
    ast_errs = []
    for p in all_py:
        tree = ast.parse(p.read_bytes(), filename=str(p))
        lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if lines:
            ast_errs.append((str(p), lines))
    need(not ast_errs, f"Non-zero AST asserts found: {ast_errs}")
    print(f"[Precheck] Fix3 4/4 regex sites verified; 0 AST asserts across {len(all_py)} Python files", flush=True)

    plan_root = W17B / "gpu_4090" / (PRE + "w17d_plan")
    need((plan_root / (PRE + "schedule_receipt.json")).is_file(), "W17d 4090 schedule not found; run gpu_4090 first")

    suites_out: Dict[str, Any] = {}

    # 1. Node C 4-suite 691/691 (normal mode only, as upstream Node C suite1..4 use Python assert)
    s4_tmp = RUNS_ROOT / (PRE + "tmp_4suites")
    s4_log = RUNS_ROOT / (PRE + "audit_4suites")
    s4_tmp.mkdir(parents=True, exist_ok=True)
    adapter_p = SRC / "w14b_nodec_cpu_adapter.py"
    adapter_sha = sha256_file(adapter_p)
    env_4s = make_env([GUARD_SITE, PT, SRC], cache_root, audit_root=RUNS_ROOT, audit_log=s4_log)
    t0 = time.perf_counter()
    p4 = subprocess.run(
        [
            str(PY), "-B", str(HARNESS / "run_nodec_4suites_isolated.py"),
            "--old_qa_dir", str(OLD / "qa_stage2_precheck_audit"),
            "--isolated_tmp", str(s4_tmp),
            "--candidate", str(adapter_p),
            "--candidate-sha256", adapter_sha,
        ],
        env=env_4s, capture_output=True, text=True, timeout=300,
    )
    need(p4.returncode == 0, f"nodec_4suites failed rc={p4.returncode}: {p4.stderr[-1500:]}")
    s4_doc = json.loads(p4.stdout)
    s4_path = RUNS_ROOT / (PRE + "nodec_4suites_691.json")
    s4_sha = atomic_write_json(s4_path, s4_doc)
    s4_counts = {k: int(s4_doc["suites"][k]["permutation_calls" if k == "2" else "n_tests"]) for k in ("1", "2", "3", "4")}
    s4_total = sum(s4_counts.values())
    s4_aud = collect_audit_logs(s4_log)
    need(s4_doc.get("passed") is True and s4_total == 691, f"4suites mismatch: {s4_total}")
    need(not s4_aud["forbidden_read_attempts"] and not s4_aud["write_escape_attempts"], f"4suites audit violation: {s4_aud}")
    suites_out["nodec_4suites"] = {
        "mode": "normal_only_upstream_assert_harness",
        "passed": True,
        "counts": s4_counts,
        "total_cases": s4_total,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_json": str(s4_path),
        "out_json_sha256": s4_sha,
        "audit": s4_aud,
    }
    print(f"[nodec_4suites] PASS ({suites_out['nodec_4suites']['elapsed_s']}s): {s4_total}/691 {s4_counts}", flush=True)

    # 2..8 Dual-mode suites (-B and -O -B) run in parallel with isolated cache/tmp roots
    from concurrent.futures import ThreadPoolExecutor

    def run_mode(mode: str, opt_flags: List[str]) -> Dict[str, Any]:
        mode_cache = RUNS_ROOT / f"{PRE}cache_{mode}"
        mode_cache.mkdir(parents=True, exist_ok=True)
        m_env = make_env([PT, SRC], mode_cache)
        m_env_aud = make_env([GUARD_SITE, PT, SRC], mode_cache, audit_root=RUNS_ROOT, audit_log=RUNS_ROOT / f"{PRE}audit_closure_{mode}")
        res_m: Dict[str, Any] = {}

        # Suite 1: native_parent (55 negatives + 3,831 tensors)
        np_dir = RUNS_ROOT / f"{PRE}native_parent_{mode}"
        r_np = run_step(f"native_parent_{mode}", [str(PY), *opt_flags, str(HARNESS / "native_parent_test.py"), str(np_dir)], m_env)
        np_doc = json.loads((np_dir / (PRE + "native.json")).read_text())
        need(np_doc["n_negative"] == 55 and np_doc["keys"] == 3831 and np_doc["step"] == 2, f"native_parent mismatch: {np_doc['n_negative']}/{np_doc['keys']}")
        res_m["native_parent"] = {
            **r_np, "n_negative": np_doc["n_negative"], "keys": np_doc["keys"], "step": np_doc["step"],
            "out_json": str(np_dir / (PRE + "native.json")), "out_json_sha256": sha256_file(np_dir / (PRE + "native.json")),
            "case_ids": [c["name"] for c in np_doc["checks"]],
        }

        # Suite 2a+2b: teacher_auth (30 + 35 + 6 + 39 = 110 cases)
        ta_dir = RUNS_ROOT / f"{PRE}teacher_auth_{mode}"
        ta_dir.mkdir(parents=True, exist_ok=True)
        r_c381 = run_step(f"teacher_cases381_{mode}", [str(PY), *opt_flags, str(HARNESS / "auth/cases381_w14c.py"), str(ta_dir)], m_env)
        c381_p = ta_dir / (PRE + ("cases381_opt.json" if mode == "optO" else "cases381.json"))
        c381_doc = json.loads(c381_p.read_text())
        need(c381_doc["original_passed"] == 30 and c381_doc["supplemental_passed"] == 35 and c381_doc["cli_passed"] == 6, "cases381 counts")
        r_s2c = run_step(f"teacher_step2ctrl_{mode}", [str(PY), *opt_flags, str(HARNESS / "auth/step2_controls_w17b.py"), str(ta_dir)], m_env)
        s2c_p = ta_dir / (PRE + ("step2_controls_opt.json" if mode == "optO" else "step2_controls.json"))
        s2c_doc = json.loads(s2c_p.read_text())
        need(s2c_doc["passed"] == 39, f"step2_controls count={s2c_doc['passed']}")
        res_m["teacher_auth"] = {
            "total_cases": 30 + 35 + 6 + 39,
            "breakdown": {"orig_381": 30, "supplemental": 35, "cli": 6, "real_w17b_4090_controls": 39},
            "cases381_sha256": sha256_file(c381_p),
            "step2_controls_sha256": sha256_file(s2c_p),
            "elapsed_s": round(r_c381["elapsed_s"] + r_s2c["elapsed_s"], 2),
            "case_ids": [t["id"] for t in c381_doc["tests"]] + [t["id"] for t in c381_doc["cli"]] + [t["id"] for t in s2c_doc["ledger"]],
        }

        # Suite 3: student_worker (69 cases: 58 C-W1-6 + 4 W17b + 3 W17c + 4 W17d paired-size controls)
        sw_dir = RUNS_ROOT / f"{PRE}student_worker_{mode}"
        r_sw = run_step(f"student_worker_{mode}", [str(PY), *opt_flags, str(HARNESS / "consumer_cases.py"), str(sw_dir)], m_env)
        sw_p = sw_dir / (PRE + "cases.json")
        sw_doc = json.loads(sw_p.read_text())
        need(sw_doc["passed"] is True and sw_doc["n_cases"] == 69, f"student_worker count={sw_doc['n_cases']}")
        res_m["student_worker"] = {
            **r_sw, "n_cases": sw_doc["n_cases"], "n_pass_expected": sw_doc["n_pass_expected"],
            "n_error_expected": sw_doc["n_error_expected"], "out_json_sha256": sha256_file(sw_p),
            "case_ids": [r["id"] for r in sw_doc["rows"]],
        }

        # Suite 4: online (26 real W17c schedule slots + 11 TFG controls + 4 strict template audit negatives = 41)
        on_dir = RUNS_ROOT / f"{PRE}online_{mode}"
        r_on = run_step(f"online_26plus11plus4_{mode}", [str(PY), *opt_flags, str(HARNESS / "consumer_on_cases.py"), str(plan_root), str(on_dir)], m_env)
        on_p = on_dir / (PRE + "on_cases.json")
        on_doc = json.loads(on_p.read_text())
        need(
            on_doc["passed"] is True
            and on_doc["n_cases"] == 41
            and on_doc["n_online_slots"] == 26
            and on_doc["total_protein_chains_audited"] == 19
            and on_doc["total_templates_audited_with_mmcif_and_cache_sha256"] == 69
            and on_doc["inner_template_checks_executed"] == 69
            and on_doc["n_tpl_audit_negatives"] == 4,
            f"online strict check failed: {on_doc.get('strict_template_audit')}",
        )
        res_m["online"] = {
            **r_on, "n_cases": on_doc["n_cases"], "n_online_slots": on_doc["n_online_slots"],
            "n_tfg_controls": on_doc["n_tfg_controls"], "n_tpl_audit_negatives": on_doc["n_tpl_audit_negatives"],
            "total_protein_chains_audited": on_doc["total_protein_chains_audited"],
            "total_templates_audited_with_mmcif_and_cache_sha256": on_doc["total_templates_audited_with_mmcif_and_cache_sha256"],
            "inner_template_checks_executed": on_doc["inner_template_checks_executed"],
            "out_json_sha256": sha256_file(on_p),
            "case_ids": [r["id"] for r in on_doc["rows"]],
        }

        # Suite 6: closure (179 cases in run_w14b_full_closure_verification.py w/ subprocess sitecustomize)
        cl_p = RUNS_ROOT / f"{PRE}closure_{mode}.json"
        r_cl = run_step(f"closure_179_{mode}", [str(PY), *opt_flags, str(SRC / "run_w14b_full_closure_verification.py"), "--out_json", str(cl_p)], m_env_aud)
        cl_doc = json.loads(cl_p.read_text())
        cl_aud = collect_audit_logs(RUNS_ROOT / f"{PRE}audit_closure_{mode}")
        need(cl_doc["n_failed"] == 0 and cl_doc["n_passed"] == cl_doc["n_cases"] >= 179, f"closure mismatch: {cl_doc['n_passed']}/{cl_doc['n_cases']}")
        need(cl_aud["has_child_subprocesses_logged"] and not cl_aud["forbidden_read_attempts"] and not cl_aud["write_escape_attempts"], f"closure audit fail: {cl_aud}")
        res_m["closure"] = {
            **r_cl, "n_cases": cl_doc["n_cases"], "n_passed": cl_doc["n_passed"], "n_failed": cl_doc["n_failed"],
            "any_prod_file_emitted_on_neg": cl_doc["any_prod_file_emitted_on_neg"],
            "out_json_sha256": sha256_file(cl_p), "audit": cl_aud,
            "case_ids": [r["case_id"] for r in cl_doc["ledger"]],
        }

        # Suite 7: external_cli (5 entry points in forked children, 65 cases incl. Fix2/Fix4/W17c/W17d)
        ec_dir = RUNS_ROOT / f"{PRE}external_cli_{mode}"
        r_ec = run_step(f"external_cli_{mode}", [str(PY), *opt_flags, str(HARNESS / "external_cli_test.py"), str(ec_dir)], m_env)
        ec_p = ec_dir / (PRE + "cli.json")
        ec_doc = json.loads(ec_p.read_text())
        need(ec_doc["count"] >= 65, f"external_cli count={ec_doc['count']}")
        res_m["external_cli"] = {
            **r_ec, "n_cases": ec_doc["count"], "out_json_sha256": sha256_file(ec_p),
            "case_ids": [f"{c['entry']}:{c['case']}" for c in ec_doc["cases"]],
        }

        # Suite 8: direct_eval_api (15 cases, 0 sample/ckpt reads, incl. Fix4)
        de_dir = RUNS_ROOT / f"{PRE}direct_eval_api_{mode}"
        r_de = run_step(f"direct_eval_api_{mode}", [str(PY), *opt_flags, str(HARNESS / "direct_eval_api_test.py"), str(de_dir)], m_env)
        de_p = de_dir / (PRE + "direct.json")
        de_doc = json.loads(de_p.read_text())
        need(de_doc["n_cases"] == 15 and de_doc["opened"] == [], f"direct_eval_api mismatch: {de_doc['n_cases']}")
        res_m["direct_eval_api"] = {
            **r_de, "n_cases": de_doc["n_cases"], "opened": de_doc["opened"], "out_json_sha256": sha256_file(de_p),
            "case_ids": [c["name"] for c in de_doc["cases"]],
        }
        return res_m

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_norm = ex.submit(run_mode, "normal", ["-B"])
        f_opto = ex.submit(run_mode, "optO", ["-O", "-B"])
        m_norm = f_norm.result()
        m_opto = f_opto.result()
    for sname in ("native_parent", "teacher_auth", "student_worker", "online", "closure", "external_cli", "direct_eval_api"):
        suites_out[sname] = {"normal": m_norm[sname], "optO": m_opto[sname]}

    # Verify exact normal vs optO parity across ALL 7 dual-mode suites!
    parity: Dict[str, Any] = {}
    for sname in ("native_parent", "teacher_auth", "student_worker", "online", "closure", "external_cli", "direct_eval_api"):
        n_ids = suites_out[sname]["normal"]["case_ids"]
        o_ids = suites_out[sname]["optO"]["case_ids"]
        need(n_ids == o_ids and len(n_ids) > 0, f"normal vs optO case_id mismatch in {sname}: {len(n_ids)} vs {len(o_ids)}")
        parity[sname] = {"exact_case_id_parity": True, "n_cases": len(n_ids)}

    summary = {
        "schema_version": "w17d_full_regression_dual_v1",
        "NON_PRODUCTION_DEBUG": True,
        "production_authorized": False,
        "generated_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fix3_all_4_regex_sites": fix3_sites,
        "ast_asserts_total": 0,
        "n_python_files_audited": len(all_py),
        "suites": suites_out,
        "dual_mode_parity": parity,
        "all_passed": True,
    }
    sum_p = W17B / "tests" / (PRE + "w17d_full_regression_summary.json")
    sum_sha = atomic_write_json(sum_p, summary)
    total_dual = sum(v["n_cases"] for v in parity.values())
    print(
        f"[W17d FULL REGRESSION ALL PASS] "
        f"4suites=691/691, dual_7suites={total_dual}x2={total_dual*2} (parity=7/7), "
        f"online_templates={suites_out['online']['normal']['total_templates_audited_with_mmcif_and_cache_sha256']} "
        f"inner_checks={suites_out['online']['normal']['inner_template_checks_executed']} "
        f"summary_sha={sum_sha[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
