#!/usr/bin/env python3
"""Read-only isolated launcher for Node C's SHA256-verified 4-suite (691/691) harness.

Reads suite1/suite2/suite3/suite4/qa_support directly from read-only
$OLD/qa_stage2_precheck_audit/ after verifying their SHA-256 against its SHA256SUMS,
and redirects TemporaryDirectory(dir=Q/'tmp') into an isolated directory under $J/regression/
so ZERO bytes are ever written to $OLD.
Zero AST assert statements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import traceback
import types
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_old_harness(old_q: Path) -> None:
    sums_path = old_q / "SHA256SUMS"
    pins = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        h, rel = line.split(None, 1)
        pins[rel] = h
    req = (
        "verify_stage2_fixes_adversarial.py",
        "qa_support.py",
        "suite1.py",
        "suite4.py",
        "symmetry/suite2.py",
        "geometry/suite3.py",
        "ops/inputs.sha256",
    )
    for rel in req:
        if rel not in pins:
            raise RuntimeError(f"Missing {rel} in {sums_path}")
        got = _sha256_file(old_q / rel)
        if got != pins[rel]:
            raise RuntimeError(f"SHA-256 mismatch on read-only harness {rel}: {got} != {pins[rel]}")


def _load(path: Path, name: str, expected_sha: str | None = None) -> types.ModuleType:
    data = path.read_bytes()
    if expected_sha is not None and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("Adapter SHA-256 mismatch")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(data, str(path), "exec"), module.__dict__)
    finally:
        sys.path.pop(0)
    return module


def main() -> int:
    if not __debug__:
        raise RuntimeError("4-suite adversarial tests require Python assertions enabled (non -O)")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old_qa_dir", type=Path, required=True)
    ap.add_argument("--isolated_tmp", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--candidate-sha256", required=True)
    args = ap.parse_args()

    old_q = args.old_qa_dir.resolve()
    iso_tmp = args.isolated_tmp.resolve()
    iso_tmp.mkdir(parents=True, exist_ok=True)
    for k in ("TMPDIR", "TEMP", "TMP"):
        os.environ[k] = str(iso_tmp)

    _verify_old_harness(old_q)

    # Redirect ONLY TemporaryDirectory(dir=old_q/'tmp') into iso_tmp so $OLD stays 100% read-only.
    orig_td = tempfile.TemporaryDirectory
    old_tmp = (old_q / "tmp").resolve()

    def _isolated_td(*targs, **tkwargs):
        d = tkwargs.get("dir", None)
        if d is not None and Path(d).resolve() == old_tmp:
            tkwargs["dir"] = str(iso_tmp)
        return orig_td(*targs, **tkwargs)

    tempfile.TemporaryDirectory = _isolated_td  # type: ignore[assignment]

    sys.path.insert(0, str(old_q))
    import qa_support
    import suite1
    import suite4

    candidate = _load(args.candidate.resolve(), "stage2_reviewed_adapter", args.candidate_sha256)
    suites = {
        1: suite1,
        2: _load(old_q / "symmetry/suite2.py", "suite2"),
        3: _load(old_q / "geometry/suite3.py", "suite3"),
        4: suite4,
    }

    def controls():
        def bad_gate(**kw):
            if type(kw["nat_geom_ok"]) is not bool or not all(type(kw[k]) is float for k in ["plddt", "pw", "top1_pw"]):
                return False
            kw["plddt"] = round(kw["plddt"], 6)
            kw["pw"] = round(kw["pw"], 5)
            kw["nat_geom_ok"] |= kw["rep_geom_ok"]
            return suite1.teacher_accept(**kw)

        m = types.SimpleNamespace(
            gate_defaults=lambda: dict(suite1.POLICY, rfam_allow_repaired_geom_gate=1),
            teacher_accept=bad_gate,
            tfg_accept=lambda **kw: kw["export_ok"],
        )
        b = suite1.run(m)["failed"]

        def wrong_depth(**kw):
            import math
            return 0, math.log1p(kw["msa_rows"]) / math.log(1025)

        d = suite4.run(types.SimpleNamespace(depth_features=wrong_depth, require_teacher_signature=lambda **kw: True))["failed"]
        req1 = {
            "cli_rfam_allow_repaired_geom_gate",
            "p_rounds_up",
            "pw_rounds_up",
            "false_nat_geom_ok",
            "tfg_pure_repair_fallback_pass_False_True_True",
        }
        req4 = {
            "empty_ckpt",
            "unbound_rfm_full",
            "unbound_rfm_oof",
            "wrong_head",
            "wrong_selector",
            "unexpected_bytes_ckpt",
            "mixed_rna_protein_req_True_n10_extra173",
        }
        return dict(passed=req1.issubset(b) and req4.issubset(d), suite1_rejections=b, suite4_rejections=d)

    report = dict(
        mode="ADAPTER_TEST",
        candidate_sha256=args.candidate_sha256,
        production_authorized=False,
        source_list_sha256=qa_support.sha(qa_support.PINS),
        suites={},
        controls=controls(),
    )
    for i, m in suites.items():
        try:
            r = m.run(candidate)
            json.dumps(r, allow_nan=False)
        except Exception as e:
            r = dict(passed=False, error=type(e).__name__, message=str(e)[:500])
            traceback.print_exc()
        report["suites"][str(i)] = r
        print("Suite", i, "PASS" if r.get("passed") is True else "FAIL", file=sys.stderr, flush=True)

    success = report["controls"]["passed"] and len(report["suites"]) == 4 and all(
        x.get("passed") is True for x in report["suites"].values()
    )
    report.update(passed=success, adapter_checked=True)
    b = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n").encode()
    sys.stdout.buffer.write(b)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
