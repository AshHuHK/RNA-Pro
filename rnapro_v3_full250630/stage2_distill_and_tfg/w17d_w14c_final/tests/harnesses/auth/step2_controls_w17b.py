"""W17b Step-2 real teacher read-back + 39 real-package controls against freshly generated W17b 4090 teachers.
Runs in both Python modes (-B and -O -B). Zero AST assert statements.
"""
import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases381_w14c as harness

p, sc, C = harness.pool, harness.sc, harness.C
HERE = Path(__file__).resolve()
J = Path(os.environ["J"]).resolve()
WRONG = C.sha256_bytes(b"contradictory controlled fixture")


def teacher_dir(kind):
    return J / "gpu_4090" / (p.PREFIX + kind + "_teacher")


def readback(auth):
    report = dict(
        NON_PRODUCTION_DEBUG=True,
        production_authorized=False,
        authority_sha256=auth["authority_sha256"],
        teachers={},
        optimized=bool(sys.flags.optimize),
        source="gpu_4090_w17b_teachers",
    )
    for k in ("rfam", "tfg"):
        d = teacher_dir(k)
        s = d / (p.PREFIX + k + "_teacher_summary_shard0.json")
        m = d / (p.PREFIX + k + "_teacher_manifest_shard0.jsonl")
        art = dict(manifest_sha256s={str(m): C.sha256_file(m)}, summary_sha256s={str(s): C.sha256_file(s)})
        rows = getattr(sc, "load_" + k + "_teacher_pool_v3")(**sc._teacher_args(art, auth, k))
        report["teachers"][k] = rows[-1]
    return report


def run_source(kind, d, proof, auth):
    path = teacher_dir(kind)
    mp = path / (p.PREFIX + kind + "_teacher_manifest_shard0.jsonl")
    sp = path / (p.PREFIX + kind + "_teacher_summary_shard0.json")
    template = [C.strict_json_loads(l) for l in C.read_verified_bytes(mp, proof["manifest_sha256s"][str(mp)]).splitlines()]
    summary = C.strict_json_loads(C.read_verified_bytes(sp, proof["summary_sha256s"][str(sp)]))
    for row in template:
        for k in ("native_npz", "bioassembly_pkl"):
            orig = Path(row[k])
            target = d / orig.relative_to(path)
            p.require(target.resolve() == target and d in target.parents, "input relocation")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(C.read_verified_bytes(orig, row[k + "_sha256"]))
            row[k] = str(target)
    trial = []

    def case(name, error="", change=None, modify=None):
        rows = deepcopy(template)
        sm = deepcopy(summary)
        if change:
            change(rows, sm)
        m = d / mp.name
        s = d / sp.name
        sha = C.atomic_write_jsonl(m, rows)
        sm.update(manifest_jsonl=str(m), manifest_sha256=sha)
        sh = C.atomic_write_json(s, sm)
        artifacts = dict(manifest_sha256s={str(m): sha}, summary_sha256s={str(s): sh})
        opts = sc._teacher_args(artifacts, deepcopy(auth), kind)
        if modify:
            modify(opts)
        before = harness.snap(d)
        harness.WRITES.clear()
        harness.ACTIVE = True
        got = ""
        actual = None
        try:
            result = getattr(sc, "load_" + kind + "_teacher_pool_v3")(**opts)
            actual = result[-1]["qc_counts"]
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            got = type(exc).__name__ + ": " + str(exc).replace(str(d), "<fixture>")
        finally:
            harness.ACTIVE = False
        changes = harness.difference(before, harness.snap(d))
        emitted = bool(changes or harness.WRITES)
        ok = not emitted and (error in got if error else not got and actual == proof["qc_counts"])
        trial.append(
            dict(
                id=kind + "_" + name,
                first_exception=got,
                expected=error or "original QC",
                counts=actual,
                ok=ok,
                prod_file_emitted=emitted,
                changed_paths=changes,
                child_writes=list(harness.WRITES),
            )
        )
        if not ok:
            print(trial[-1], file=sys.stderr)

    case("exact_relocation")
    case("summary_unsealed", "summary: missing batch_sealed", lambda r, s: s.pop("batch_sealed"))
    case("summary_count_drift", "summary: outcome_counts", lambda r, s: s.update(outcome_counts={}))
    case("summary_wrong_code", "summary: pins", lambda r, s: s["pins"].update(code_sha256=WRONG))
    case("mismatched_owner", "row: authority_sha256", lambda r, s: r[0].update(authority_sha256=WRONG))
    case("manifest_unlisted", "row: seed_prefix", lambda r, s: r[0].update(seed_prefix="UNAPPROVED"))
    case("summary_bad_shard", "summary: num_shards", lambda r, s: s.update(num_shards=2))
    case("missing_teacher_signature", "external expected_teacher_signature required", modify=lambda o: o.pop("expected_teacher_signature"))
    case("missing_summary", "single authorised summary required", modify=lambda o: o.pop("summary_paths"))
    case("wrong_prior", "rfm_v4_prior", lambda r, s: r[0]["rfm_v4_prior"].update(window_starts=[4]))
    case("wrong_s_receipt", "rnet2_stats", lambda r, s: r[0]["rnet2_stats"]["chain_receipts"][0].update(length=1))
    case("wrong_raw_count", "MSA replay: rna_unpair_num_alignments", lambda r, s: r[0].update(rna_unpair_num_alignments=1))
    case("wrong_tape", "MSA replay: msa_tape_sha256", lambda r, s: r[0].update(msa_tape_sha256=WRONG))
    case("wrong_features", "MSA replay: msa_feature_sha256", lambda r, s: r[0].update(msa_feature_sha256=WRONG))
    case("force_MSA_off", "teacher MSA routing override", lambda r, s: r[0].update(force_rna_msa=False))
    if kind == "tfg":
        case("wrong_guide", "DMS guide evidence: guide_edges", lambda r, s: r[0]["selection_meta"]["guide_edges"].pop())
        case("wrong_score", "TFG guide scores: all_scores_hex", lambda r, s: r[0]["selection_meta"]["all_scores_hex"].pop())
        case("partner_evidence", "TFG holdout isolation: same_seq_pair_evidence", lambda r, s: r[0]["same_seq_pair_evidence"].update(partner_hints=[]))
        case("wrong_chain", "TFG A3M receipts", lambda r, s: r[0]["rna_msa_chains"][0].update(seq_sha256=WRONG))
        case("wrong_MSA_arm", "MSA OFF approval: msa_off_approved", lambda r, s: r[0].update(msa_off_approved=True))
        case("count_mode", "TFG planned modes: n_modes_emitted", lambda r, s: s["target_records"][0].update(n_modes_emitted=2))
        case("wrong_roster", "TFG target roster", lambda r, s: s["target_records"].reverse())
    else:
        case("wrong_planned", "Rfam summary: n_planned", lambda r, s: s.update(n_planned=0))
        case("wrong_roster", "Rfam target roster", lambda r, s: r[0].update(rfam_ac="UNKNOWN"))
    return trial


def main():
    suffix = "_opt" if sys.flags.optimize else ""
    auth = p.authority_module().step2()
    if sys.argv[1:2] == ["--child"]:
        active = C.strict_json_loads(Path(sys.argv[2]).read_bytes())
        import torch
        import protenix.data.tokenizer
        from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer

        result = []
        for kind in ("rfam", "tfg"):
            d = Path.cwd() / (p.PREFIX + kind)
            d.mkdir()
            result.extend(run_source(kind, d, active["teachers"][kind], auth))
        p.require(not torch.cuda.is_initialized(), "GPU")
        print(C.strict_json_dumps(dict(ledger=result, child_tree_sha256=C.canonical_json_sha256(harness.snap(Path.cwd())))))
        return

    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(out_dir)
    active = readback(auth)
    rb_path = out_dir / (p.PREFIX + "w17b_4090_teachers" + suffix + "_readback.json")
    C.atomic_write_json(rb_path, active)

    with tempfile.TemporaryDirectory(dir=out_dir, prefix=p.PREFIX) as tmp:
        args = [sys.executable, "-B"] + (["-O"] if suffix else []) + [str(HERE), "--child", str(rb_path)]
        proc = subprocess.run(args, cwd=tmp, text=True, stdout=subprocess.PIPE, check=True)
        data = C.strict_json_loads(proc.stdout.splitlines()[-1])
        p.equal(data["child_tree_sha256"], C.canonical_json_sha256(harness.snap(Path(tmp))), "parent tree check")
    tests = data["ledger"]
    p.require(all(t["ok"] for t in tests) and len(tests) == 39, f"unexpected real case count={len(tests)}")
    data.update(
        NON_PRODUCTION_DEBUG=True,
        production_authorized=False,
        authority_sha256=auth["authority_sha256"],
        optimized=bool(sys.flags.optimize),
        passed=len(tests),
        parent_tree_verified=True,
    )
    print(len(tests), C.atomic_write_json(out_dir / (p.PREFIX + "step2_controls" + suffix + ".json"), data))


if __name__ == "__main__":
    main()
