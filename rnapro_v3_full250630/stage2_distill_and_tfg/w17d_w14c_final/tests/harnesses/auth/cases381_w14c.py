"""W17b §381 input mutations (30 original + 35 supplemental + 6 CLI = 71 cases).
Fix 3 applied: rfam[\\s_/-]*15[._]1(?![0-9]) blocks rfam15.1 while admitting w16_rfam15_10k.
Run as CPU-only child in both Python modes (-B and -O -B). Zero AST assert statements.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve()
J = Path(os.environ["J"]).resolve()
X = J / "src"
CASE_HASH = "f670723bb68ed8541611ab8886f2d2f9fee4ded8f0a484b55f7dfd063fb80673"
LEDGER_HASH = "7d1b60f62ec9aa8b7641ae7ba4a92684a6aadf67854854da88f2a0b53bbdeee6"
TAG = "NON_PRODUCTION_DEBUG_"
# Fix 3: negative lookahead (?![0-9]) prevents false blocking of rfam15_10k while blocking rfam15.1.
BAD = re.compile(
    r"2025h2|[/_]e[=_-]?2026(?:[/_.-]|$)|sealed[_-]?71|lockbox|mc[_-]?blindtest|"
    r"rfam[\s_/-]*15[._]1(?![0-9])|sharc|tb[_-]?seq|banned|ban_future|banlist|ban_list|exclusion_ids",
    re.I,
)
WRITES = []
ACTIVE = False


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def path_guard(p, write):
    if not isinstance(p, (bytes, str, os.PathLike)):
        return
    path = os.fsdecode(p)
    if BAD.search(path) or BAD.search(os.path.realpath(path)):
        raise PermissionError("out of scope")
    if write and path != "/dev/null":
        resolved = Path(p).resolve()
        need(
            any(d in resolved.parents or d == resolved for d in (J / "tests/regression_runs", J / "ops")),
            "write out of scope: " + str(resolved),
        )
        if ACTIVE:
            WRITES.append(str(resolved))


def guard(event, args):
    if event == "open":
        path_guard(args[0], args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    if event in ("os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.utime"):
        path_guard(args[0], True)
    if event == "os.rename":
        path_guard(args[0], True)
        path_guard(args[1], True)
    if event in ("os.listdir", "os.scandir"):
        path_guard(args[0], False)
    if ACTIVE and event in ("subprocess.Popen", "os.system", "os.fork", "os.posix_spawn"):
        raise PermissionError("unexpected nested command")


need(not os.getenv("CUDA_VISIBLE_DEVICES") and sys.dont_write_bytecode, "requires env.sh CPU and -B")
sys.addaudithook(guard)
if str(X) not in sys.path[:2]:
    sys.path.insert(0, str(X))
import pool381 as pool
import build_stage2_mixed_schedule_v3 as sc
import w14c_authority as wa
from w14c_anchor import AUTHORITY_SHA256

C = sc.core
for module in (pool, sc, wa, C):
    need(Path(module.__file__).resolve().parent == X, "wrong module")
Q = C.LEGACY_ROOT / "group_sync_20261218/work_codex2/phase0_380"
need(
    C.sha256_file(Q / "cases381.py") == CASE_HASH and C.sha256_file(Q / "cases381.json") == LEDGER_HASH,
    "upstream §381 changed",
)
original = C.strict_json_loads((Q / "cases381.json").read_bytes())["tests"]
ck = C.sha256_bytes
tests = []


def snap(d):
    return {str(p.relative_to(d)): (C.sha256_file(p) if p.is_file() else "/") for p in sorted(d.rglob("*"))}


def difference(before, after):
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def reason_for(name):
    if name.endswith(("_wrong_head", "_missing_signature", "_different_selector")):
        return "external expected_teacher_signature required"
    for suffix, cause in {
        "_signature_absent_with_external": "missing teacher_signature",
        "_different_selector_with_external": "teacher_signature: selector",
        "_prior_evidence_missing": "missing rfm_v4_prior",
        "_rnet2_evidence_missing": "missing rnet2_stats",
        "_msa_feature_mismatch": "MSA replay: msa_feature_sha256",
        "_shard_conflict": "row: shard_id",
        "_a3m_missing": "Rfam A3M receipt",
        "_wrong_depth_consistent_not_raw": "MSA replay: rna_unpair_num_alignments",
        "_msa_off_hash_conflict": "MSA OFF approval: msa_off_approval_sha256",
        "_summary_reject_vs_accept": "TFG target outcome/reasons",
        "_summary_accept_vs_reject": "TFG target outcome/reasons",
        "_summary_no_targets": "TFG empty target_records",
        "_summary_missing_seal": "summary: missing batch_sealed",
        "_summary_unsealed": "summary: batch_sealed",
        "_summary_error": "TFG target outcome",
    }.items():
        if name.endswith(suffix):
            return cause
    return ""


def case(name, t, act=None, summary=None, *, want="ERROR", expsig=False, extra=None, opts_change=None):
    global ACTIVE
    rows, s = pool.historical_data(t)
    if t in ("F", "R"):
        s = None
    opts = pool.historical_options(t)
    signed = C.canonical_json_sha256(opts)
    if not expsig:
        opts.pop("expected_teacher_signature")
    if act:
        act(rows)
    if summary:
        summary(s)
    ident = ck(json.dumps([rows, s], sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    orig = original[len(tests)] if extra is None else None
    if orig:
        need(
            (name, want, ident, expsig) == tuple(orig[k] for k in ("id", "want", "case_sha256", "external_signature")),
            "differs from pinned §381 input " + name,
        )
    p = Path.cwd() / name
    p.mkdir()
    mp, sp = p / (TAG + "manifest.jsonl"), p / (TAG + "summary.json")
    mh = C.atomic_write_jsonl(mp, rows)
    opts.update(unsafe_debug_only=True, expected_manifest_shas={str(mp): mh})
    if s is not None:
        s.update(manifest_jsonl=str(mp), manifest_sha256=mh)
        sh = C.atomic_write_json(sp, s)
        opts.update(summary_paths=[sp], expected_summary_shas={str(sp): sh})
    if opts_change:
        opts_change(opts)
    cause = reason_for(name) if extra is None else extra
    before = snap(p)
    detail = {}
    WRITES.clear()
    ACTIVE = True
    try:
        if t in ("F", "R"):
            x, prov = sc.load_rfam_teacher_pool_v3([mp], **opts)
            n = len(x)
        else:
            x, y, prov = sc.load_tfg_teacher_pool_v3([mp], **opts)
            n = len(x) + len(y)
        got = "ACCEPT" if n else "REJECT"
        detail.update(count=n, qc=prov["qc_counts"], receipts=prov["feature_receipts"])
    except (ValueError, RuntimeError, TypeError, IndexError, OSError, KeyError) as e:
        got = "ERROR"
        detail["why"] = type(e).__name__ + ": " + str(e).replace(str(p), "<fixture>")
    finally:
        ACTIVE = False
    changed = difference(before, snap(p))
    emitted = bool(changed or WRITES)
    good = want == got and not emitted and (got != "ERROR" or (bool(cause) and cause in detail["why"]))
    if want != "ERROR":
        good = good and detail.get("count") == dict(F=1, T=2, J=0, R=0)[t]
    tests.append(
        dict(
            id=name,
            case_sha256=ident,
            external_signature=expsig,
            approval_sha256=signed,
            want=want,
            got=got,
            first_error_expected=cause,
            ok=good,
            original_mismatch=not orig["ok"] if orig else None,
            observed_writes=list(WRITES),
            before_sha256=C.canonical_json_sha256(before),
            changed_paths=changed,
            prod_file_emitted=emitted,
            **detail,
        )
    )
    if not good:
        print("FAILED", name, detail.get("why", ""), changed, WRITES, file=sys.stderr)


def inputs():
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    import torch
    import protenix.data.tokenizer

    case("F_unchanged", "F", want="ACCEPT", expsig=True)
    case("T_unchanged", "T", want="ACCEPT", expsig=True)
    case("J_unchanged", "J", want="REJECT", expsig=True)
    for t in ("T", "F"):
        def alter(f):
            return lambda a: f(a[0])

        case(t + "_wrong_head", t, alter(lambda r: r["teacher_signature"].update(head=ck(b"test"))))
        case(t + "_missing_signature", t, alter(lambda r: r.pop("teacher_signature")))
        case(t + "_signature_absent_with_external", t, alter(lambda r: r.pop("teacher_signature")), expsig=True)
        case(t + "_different_selector", t, alter(lambda r: r["teacher_signature"].update(selector="INCONSISTENT_TEST_ONLY")))
        case(t + "_different_selector_with_external", t, alter(lambda r: r["teacher_signature"].update(selector="INCONSISTENT_TEST_ONLY")), expsig=True)
        case(t + "_prior_evidence_missing", t, alter(lambda r: r.pop("rfm_v4_prior")), expsig=True)
        case(t + "_rnet2_evidence_missing", t, alter(lambda r: r.pop("rnet2_stats")), expsig=True)
        case(t + "_msa_feature_mismatch", t, alter(lambda r: r.update(msa_feature_sha256=ck(b"inconsistent fixture"))), expsig=True)
        case(t + "_shard_conflict", t, alter(lambda r: r.update(shard_id=4, num_shards=1)), expsig=True)
    if Path("NON_PRODUCTION_DEBUG_missing.a3m").exists():
        raise RuntimeError("missing-file fixture not isolated")
    case("F_a3m_missing", "F", lambda a: a[0]["a3m_info"].update(a3m_path="NON_PRODUCTION_DEBUG_missing.a3m"), expsig=True)
    case("F_wrong_depth_consistent_not_raw", "F", lambda a: a[0].update(rna_unpair_num_alignments=1, rna_nonq_depth=0, depth_feat_raw=0.0, depth_feat_hex=(0.0).hex()), expsig=True)
    case("T_msa_off_hash_conflict", "T", lambda a: a[0].update(msa_off_approval_sha256=ck(b"inconsistent approval")), expsig=True)
    case("T_summary_reject_vs_accept", "T", summary=lambda s: next(x for x in s["target_records"] if x["outcome"] == "ACCEPT").update(outcome="REJECT"), expsig=True)
    case("J_summary_accept_vs_reject", "J", summary=lambda s: next(x for x in s["target_records"] if x["outcome"] == "REJECT").update(outcome="ACCEPT"), expsig=True)
    case("T_summary_no_targets", "T", summary=lambda s: s.update(n_planned_targets=0, target_records=[], outcome_counts={}), expsig=True)
    case("T_summary_missing_seal", "T", summary=lambda s: s.pop("batch_sealed"), expsig=True)
    case("T_summary_unsealed", "T", summary=lambda s: s.update(batch_sealed=False), expsig=True)
    case("T_summary_error", "T", summary=lambda s: s["target_records"][0].update(outcome="ERROR"), expsig=True)
    need(len(tests) == 30 and sum(t["original_mismatch"] for t in tests) == 19, "original case count")
    case("R_reject_ineligible", "R", want="REJECT", expsig=True, extra="")
    for t in ("F", "T"):
        def plus(cid, cause, act=None, opts_change=None):
            case(t + "_" + cid, t, act, expsig=True, extra=cause, opts_change=opts_change)

        plus("explicit_wrong_head", "teacher_signature: head", lambda a: a[0]["teacher_signature"].update(head=ck(b"test")))
        plus("conflicting_external_selector", "external signature not approved", opts_change=lambda o: o["expected_teacher_signature"].update(selector="SELF"))
        plus("wrong_files", "teacher_signature: files", lambda a: next(iter(a[0]["teacher_signature"]["files"].values())).update(path="/missing"))
        plus("wrong_pins", "row: pins", lambda a: a[0]["pins"].update(tbm_policy="ON"))
        plus("prior_tensor", "rfm_v4_prior", lambda a: a[0]["rfm_v4_prior"].update(n_valid_pairs=0))
        plus("S_tensor", "rnet2_stats", lambda a: a[0]["rnet2_stats"]["chain_receipts"][0].update(fp16_tensor_sha256=ck(b"test")))
        plus("missing_count", "MSA replay: missing rna_unpair_num_alignments", lambda a: a[0].pop("rna_unpair_num_alignments"))
        plus("tape_mismatch", "MSA replay: msa_tape_sha256", lambda a: a[0].update(msa_tape_sha256=ck(b"test")))
        plus("empty_manifest", "empty or malformed manifest", lambda a: a.clear())
        plus("shard_type", "row: num_shards", lambda a: a[0].update(num_shards=True))
        plus("duplicate_key", "Rfam target roster" if t == "F" else "TFG emitted mode count", lambda a: a.append(a[0]))
    case("T_no_summary", "T", expsig=True, extra="single authorised summary required", opts_change=lambda o: o.pop("summary_paths"))
    for cid, cause, mutation in [
        ("counts", "summary: outcome_counts", lambda h: h.update(outcome_counts={"ACCEPT": 2})),
        ("wrong_mode", "TFG planned modes: expected_mode_tags", lambda h: h["target_records"][0].update(expected_mode_tags=["bogus"])),
        ("missing_key", "TFG target roster", lambda h: h["target_records"].pop()),
        ("summary_wrong_n", "TFG planned modes: n_modes_emitted", lambda h: h["target_records"][0].update(n_modes_emitted=1)),
        ("extra_key", "TFG target roster", lambda h: h["target_records"].append(h["target_records"][0])),
        ("missing_exclusion", "eligibility: missing ineligible_reason", lambda h: h["target_records"][1].pop("ineligible_reason")),
        ("wrong_exclusion", "eligibility: ineligible_reason", lambda h: h["target_records"][1].update(ineligible_reason="changed")),
        ("bad_exclusion_len", "eligibility: length", lambda h: h["target_records"][1].update(length=99)),
        ("wrong_summary_source", "summary: schema_version", lambda h: h.update(schema_version="rfam_teacher_summary_s2fix369_2")),
    ]:
        case("T_" + cid, "T", summary=mutation, expsig=True, extra=cause)
    case("T_reject_signed_consistent_reasons", "T", summary=lambda s: s["target_records"][0].update(outcome="REJECT", rejection_reasons=["forged"]), expsig=True, extra="TFG summary vs row: outcome")
    case("J_accept_signed_consistent_reasons", "J", summary=lambda s: s["target_records"][0].update(outcome="ACCEPT", rejection_reasons=[]), expsig=True, extra="TFG summary vs row: outcome")
    import torch
    need(not torch.cuda.is_initialized(), "GPU initialized")
    print(C.strict_json_dumps(dict(tests=tests, optimized=bool(sys.flags.optimize), cuda_initialized=False)))


def child(cmd, cwd):
    argv = [sys.executable, "-B"] + (["-O"] if sys.flags.optimize else []) + [str(HERE)] + cmd
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)


def cli(d):
    cases = []
    for label, needle in [
        ("missing_authority", "--authority_json"),
        ("missing_expected_sha", "--expected_authority_sha256"),
        ("wrong_authority", "external authority required"),
        ("repair", "repaired geometry forbidden"),
        ("step0", "no step0"),
        ("bad_weight", "schedule parameters"),
    ]:
        p = d / (TAG + label)
        p.mkdir()
        argv = [
            "--child-cli", "--stage_tag", "STAGE2_DEBUG_SMOKE", "--unsafe_debug_only", "1",
            "--allow_step0_debug", str(int(label == "step0")), "--total_steps", "3",
            "--main_per_rank", "4", "--force_onehop_on_last_step", "1", "--world_size", "2",
            "--rfam_allow_repaired_geom_gate", str(int(label == "repair")),
            "--expected_confidence_head_sha256", wa.HEAD,
            "--w_real", "5.0" if label == "bad_weight" else "1.0",
            "--out_dir", str(p),
        ]
        for src in ("rfam", "tfg"):
            argv.extend(["--" + src + "_manifests", "x", "--expected_" + src + "_manifest_shas", "{}", "--" + src + "_summaries", "y", "--expected_" + src + "_summary_shas", "{}"])
        if label != "missing_authority":
            argv.extend(["--authority_json", str(wa.A)])
        if label != "missing_expected_sha":
            argv.extend(["--expected_authority_sha256", AUTHORITY_SHA256 if label != "wrong_authority" else ck(b"test")])
        before = snap(p)
        run = child(argv, p)
        changed = difference(before, snap(p))
        observed = next((json.loads(l[7:]) for l in run.stdout.splitlines() if l.startswith("WRITES ")), None)
        ok = run.returncode != 0 and not changed and observed == [] and needle in run.stderr
        cases.append(dict(id=label, rc=run.returncode, why=run.stderr.rstrip().splitlines()[-1], expected=needle, changed_paths=changed, child_writes=observed, prod_file_emitted=bool(changed or observed), ok=ok))
    return cases


def main():
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=TAG) as td:
        d = Path(td)
        run = child(["--child-inputs"], d)
        if run.stderr:
            print(run.stderr, file=sys.stderr)
        need(run.returncode == 0, "inputs child failed")
        payload = C.strict_json_loads(run.stdout.splitlines()[-1])
        tests_out = payload["tests"]
        for t in tests_out:
            need(C.canonical_json_sha256(snap(d / t["id"])) == t["before_sha256"], "parent child snapshot mismatch")
        need(sorted(p.name for p in d.iterdir()) == sorted(t["id"] for t in tests_out), "unexpected child output")
        cmd = cli(d)
    doc = dict(
        NON_PRODUCTION_DEBUG=True,
        production_authorized=False,
        legacy_parent_is_production=False,
        original_inputs_sha256=CASE_HASH,
        original_ledger_sha256=LEDGER_HASH,
        original_passed=sum(t["ok"] for t in tests_out[:30]),
        repaired=sum(t["ok"] and t["original_mismatch"] for t in tests_out[:30]),
        supplemental_passed=sum(t["ok"] for t in tests_out[30:]),
        supplemental_n=len(tests_out) - 30,
        cli_passed=sum(t["ok"] for t in cmd),
        cli_n=len(cmd),
        cli=cmd,
        parent_snapshot_verified=len(tests_out),
        **payload,
    )
    f = out_dir / (TAG + ("cases381_opt.json" if sys.flags.optimize else "cases381.json"))
    print(f.name, C.atomic_write_json(f, doc), doc["original_passed"], doc["repaired"], doc["supplemental_passed"], doc["cli_passed"])
    need(all(t["ok"] for t in tests_out + cmd), "one or more wrong outcomes")


if __name__ == "__main__":
    if sys.argv[1:] == ["--child-inputs"]:
        inputs()
    elif sys.argv[1:2] == ["--child-cli"]:
        ACTIVE = True
        try:
            sc.main(sys.argv[2:])
        finally:
            print("WRITES " + json.dumps(WRITES))
    else:
        main()
