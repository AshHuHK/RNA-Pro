#!/usr/bin/env python3
"""Read-only independent validator for W17d (`$W17D/qa/validate_w17d.py`).

Safe to execute under strict audit hooks (NEVER reads banned_template_pdbs_250630.json
or any sealed/E=2026/D=2025H2 file; writes ZERO bytes to disk).
Works identically in both `python -B` and `python -O -B`. Zero AST assert statements.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict


W17D = Path(__file__).resolve().parents[1]
HUB = W17D.parents[1]
SRC = W17D / "src"
CW16_SUMS = HUB / "nodeC_wave1/c_w1_6_w14c_stage2_closure/SHA256SUMS"
W17A_SUMS = HUB / "node4090/w17a_w14c_audit_and_w15_w16_provenance/SHA256SUMS"
W17B_SUMS = HUB / "node4090/w17b_w14c_final_closure/SHA256SUMS"
W17C_SUMS = HUB / "node4090/w17c_w14c_cache_and_loop_closure/SHA256SUMS"
PIN_CW16_SUMS_SHA = "5de69b2b66ddd82aabb2c57610c08382fa0c82aa6ab3a586aa2a6519fe58fe13"
PIN_W17A_SUMS_SHA = "87920feb7271e744a14d1084f5def394de6798ad0acca30464247ca1dba9103b"
PIN_W17B_SUMS_SHA = "3f71df9e624947b3665a8199f9d6c06f5fa54c0c4f621822d6da86d84681b6d3"
PIN_W17C_SUMS_SHA = "5032a250746ff9e07d6f4a758c27ea4ce506e07a56ba7b9170d5507e458f9d56"
PIN_BAN_ATT_SHA = "bf72d873a31d635a6f39d81d9f4bd4d52cd45ca992fc360be739842265412a48"
PIN_TPL_SNAP_SHA = "dd5e836bb208113876bc932aae8fdb3769f7d00020f352485ff98d5a414b49cf"


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(f"VALIDATE_W17D_FAIL: {msg}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums() -> Dict[str, Any]:
    sums_path = W17D / "SHA256SUMS"
    need(sums_path.is_file(), f"Missing {sums_path}")
    entries: Dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        need(len(digest) == 64 and rel not in entries, f"Malformed/dup SHA256SUMS line: {line}")
        entries[rel] = digest

    actual_files = sorted(
        str(p.relative_to(W17D))
        for p in W17D.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    need(sorted(entries.keys()) == actual_files, f"SHA256SUMS file-set mismatch: listed={len(entries)} disk={len(actual_files)}")
    for rel, exp in entries.items():
        got = sha256_file(W17D / rel)
        need(got == exp, f"SHA256 mismatch on {rel}: {got} != {exp}")
    return {"n_files_verified": len(entries), "sha256sums_sha256": sha256_file(sums_path)}


def verify_zero_ast_asserts() -> Dict[str, Any]:
    py_files = sorted(W17D.rglob("*.py"))
    need(len(py_files) >= 25, f"Too few .py files: {len(py_files)}")
    bad = []
    for p in py_files:
        tree = ast.parse(p.read_bytes(), filename=str(p))
        lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        if lines:
            bad.append((str(p.relative_to(W17D)), lines))
    need(not bad, f"AST asserts found: {bad}")
    return {"n_py_files": len(py_files), "total_ast_asserts": 0}


def verify_authority_and_src() -> Dict[str, Any]:
    if str(SRC) not in sys.path[:2]:
        sys.path.insert(0, str(SRC))
    import w14c_anchor as anc
    import w14c_authority as wa
    import consume381 as c381

    auth_sha = sha256_file(wa.A)
    need(auth_sha == anc.AUTHORITY_SHA256, "anchor vs authority SHA mismatch")
    auth = wa.step2()
    need(auth["NON_PRODUCTION_DEBUG"] is True and auth["production_authorized"] is False, "non-prod flags violated")
    need(auth["ban_attestation"]["sha256"] == PIN_BAN_ATT_SHA, "ban attestation SHA drift")
    need(auth["template_snapshot"]["sha256"] == PIN_TPL_SNAP_SHA, "template snapshot SHA drift")
    need(sha256_file(wa.PIN_TEMPLATE_SNAPSHOT_PATH) == PIN_TPL_SNAP_SHA, "template snapshot file SHA drift")
    sizes = wa.require_allowed_student_debug_sizes(auth)
    need(sizes == ((384, 384), (512, 512)), f"unexpected allowed_student_debug_sizes: {sizes}")
    ratio = wa.require_rnet2_max_rms_ratio(auth)
    need(ratio == 0.25, f"unexpected smoke2 authority ratio: {ratio}")
    for fname, exp in auth["code"].items():
        got = sha256_file(SRC / fname)
        need(got == exp, f"src/{fname} SHA drift")
    need(bool(c381.forbidden.search("/tmp/rfam15.1/x.json")), "Fix 3 failed to block rfam15.1")
    need(not bool(c381.forbidden.search("/tmp/w16_rfam15_10k/x.json")), "Fix 3 falsely blocked w16_rfam15_10k")
    return {
        "authority_sha256": auth_sha,
        "template_snapshot_sha256": PIN_TPL_SNAP_SHA,
        "template_snapshot_n_entries": auth["template_snapshot"]["n_entries"],
        "allowed_student_debug_sizes": [list(p) for p in sizes],
        "n_src_pinned": len(auth["code"]),
        "ratio": ratio,
    }


def verify_fixes_dual() -> Dict[str, Any]:
    tdir = W17D / "tests"
    n = json.loads((tdir / "NON_PRODUCTION_DEBUG_w17d_fixes_normal.json").read_text(encoding="utf-8"))
    o = json.loads((tdir / "NON_PRODUCTION_DEBUG_w17d_fixes_optO.json").read_text(encoding="utf-8"))
    need(n["python_optimize"] == 0 and o["python_optimize"] == 1, "fixes opt flags wrong")
    need(n["all_passed"] and o["all_passed"] and n["n_total"] == o["n_total"] == n["n_passed"] == o["n_passed"] == 89, "fixes counts fail")
    norm = lambda s: re.sub(r"w17d_fixes_[a-zA-Z0-9_]+", "<TMP>", str(s))
    for a, b in zip(n["cases"], o["cases"]):
        for k in ("case_id", "group", "expected", "actual", "passed"):
            need(a.get(k) == b.get(k), f"fixes parity mismatch {a.get('case_id')}.{k}")
        need(norm(a.get("primary_reason", "")) == norm(b.get("primary_reason", "")), f"fixes reason parity mismatch {a.get('case_id')}")
    return {"n_cases_each_mode": n["n_total"], "exact_parity": True}


def verify_full_regression() -> Dict[str, Any]:
    p = W17D / "tests/NON_PRODUCTION_DEBUG_w17d_full_regression_summary.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    need(doc["all_passed"] is True and doc["production_authorized"] is False and doc["ast_asserts_total"] == 0, "regression summary fail")
    need(doc["suites"]["nodec_4suites"]["total_cases"] == 691 and doc["suites"]["nodec_4suites"]["passed"] is True, "nodec_4suites fail")
    need(len(doc["dual_mode_parity"]) == 7 and all(v["exact_case_id_parity"] for v in doc["dual_mode_parity"].values()), "dual parity fail")
    need(len(doc["fix3_all_4_regex_sites"]) == 4, "Fix 3 4 sites fail")
    for mode in ("normal", "optO"):
        on_m = doc["suites"]["online"][mode]
        need(
            on_m["n_cases"] == 41
            and on_m["n_online_slots"] == 26
            and on_m["total_protein_chains_audited"] == 19
            and on_m["total_templates_audited_with_mmcif_and_cache_sha256"] == 69
            and on_m["inner_template_checks_executed"] == 69
            and on_m["n_tpl_audit_negatives"] == 4,
            f"online strict check failed ({mode}): {on_m}",
        )
    return {
        "nodec_4suites": 691,
        "dual_mode_suites": {k: v["n_cases"] for k, v in doc["dual_mode_parity"].items()},
        "online_26_19_69_inner_checks": 69,
    }


def verify_gpu4090() -> Dict[str, Any]:
    p = W17D / "gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    need(doc["all_passed"] is True and doc["production_authorized"] is False, "gpu4090 summary fail")
    need(doc["authorized_student_debug_sizes"] == [[384, 384], [512, 512]], "gpu summary sizes mismatch")
    need(doc["historical_h800_student_vram_attribution"]["historical_student_size"] == {"crop_size": 384, "full_max_tokens": 384}, "VRAM attribution size wrong")
    need(doc["historical_h800_student_vram_attribution"]["peak_alloc_gib_by_step_and_rank"] == [[8.03, 21.85], [25.03, 27.10], [28.50, 27.10]], "VRAM peak values wrong")
    need(doc["student_512_h800_vram_status"] == "UNMEASURED", "512 VRAM status must be UNMEASURED")
    need(doc["phase1_teachers"]["rfam_gpu0"]["accept_ids"] == ["rfam15_rf00167"], "rfam teacher accept fail")
    need(doc["phase1_teachers"]["tfg_gpu1"]["accept_ids"] == ["tfg_t1_rmdb_classic_002_add71_std_0001_dms_guided_top1"], "tfg teacher accept fail")
    need(doc["phase2_w17d_schedule"]["built"] is True, "w17d schedule not built")
    ev = doc["phase3_dual_4090_6u79_eval"]
    need(ev["all_11_arrays_byte_identical_gpu0_vs_gpu1"] is True and ev["n_arrays_compared"] == 11, "6u79 11/11 parity fail")
    need(ev["pred_coords_max_abs_angstrom_gpu0_vs_gpu1"] == 0.0, "6u79 max_abs != 0.0")
    need(ev["gpu0"]["pred_npz_sha256"] == ev["gpu1"]["pred_npz_sha256"], "6u79 npz sha mismatch")
    return {
        "6u79_npz_sha256": ev["gpu0"]["pred_npz_sha256"],
        "w17d_schedule_sha256": doc["phase2_w17d_schedule"]["shas"]["schedule"],
        "historical_h800_384_peak_gib": [28.50, 27.10],
        "student_512_h800_vram_status": doc["student_512_h800_vram_status"],
    }


def verify_readonly_upstreams() -> Dict[str, Any]:
    cw = sha256_file(CW16_SUMS)
    w17a = sha256_file(W17A_SUMS)
    w17b = sha256_file(W17B_SUMS)
    w17c = sha256_file(W17C_SUMS)
    need(cw == PIN_CW16_SUMS_SHA, f"C-W1-6 SHA256SUMS mutated! {cw}")
    need(w17a == PIN_W17A_SUMS_SHA, f"W17a SHA256SUMS mutated! {w17a}")
    need(w17b == PIN_W17B_SUMS_SHA, f"W17b SHA256SUMS mutated! {w17b}")
    need(w17c == PIN_W17C_SUMS_SHA, f"W17c SHA256SUMS mutated! {w17c}")
    return {"cw16_sums_intact": True, "w17a_sums_intact": True, "w17b_sums_intact": True, "w17c_sums_intact": True}


def main() -> None:
    report = {
        "validator": "validate_w17d.py",
        "python_optimize": sys.flags.optimize,
        "sha256sums": verify_sha256sums(),
        "ast_asserts": verify_zero_ast_asserts(),
        "authority_and_src": verify_authority_and_src(),
        "fixes_dual_89x2": verify_fixes_dual(),
        "full_regression": verify_full_regression(),
        "gpu_4090": verify_gpu4090(),
        "readonly_upstreams": verify_readonly_upstreams(),
        "NON_PRODUCTION_DEBUG": True,
        "production_authorized": False,
        "ALL_CHECKS_PASSED": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
