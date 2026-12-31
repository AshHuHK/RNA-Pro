"""W17b Real W14b signed slot & worker regressions (58 original + 4 Fix2/Fix4 controls = 62 cases).
Runs in both Python modes (-B and -O -B). Zero AST assert statements.
"""
from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["X"]).resolve()))
import consume381 as c
import train_rnapro_v3_stage2_distill_ddp_v1_3 as t
import stage2_prefetch_worker_v1_3 as w
import w14c_authority as z
import torch

C = c.core
P = c.PRE
NEED = c.need
D = Path(__file__).resolve().parent


def load(path, sha):
    return C.strict_json_loads(z.verified(path, sha))


original = load(c.HIST / (P + "stage2_schedule.json"), z.LEGACY["schedule"])
src = load(c.HIST / (P + "source.json"), z.LEGACY["source"])
steps = [C.strict_json_loads(l) for l in z.verified(c.HIST / (P + "stage2_steps.jsonl"), z.LEGACY["steps"]).splitlines()]


def config(where, real=False):
    return dict(
        seed=20261231,
        scratch_dir=str(where / (P + "scratch")),
        use_rfm=True,
        use_rnet2=True,
        enable_rna_msa=True,
        allow_custom_rna_msa_index=False,
        enable_tbm=False,
        rfm_oof_bindings=str(C.OOF6107_BINDINGS_PATH),
        folds_jsonl=str(C.FREEZE02_DIR / "folds.jsonl"),
        rfm_stage2_full_bindings=str(C.DEFAULT_W12_BINDINGS_PATH),
        rna_msa_index_json=str(w.DEFAULT_RNA_MSA_357_JSON),
        rnet2_search_dirs=list(C.PINNED_RNET2_DIR_ANCHORS),
        ban_attestation_json=str(z.PIN_BAN_ATTESTATION_PATH),
        expected_ban_attestation_sha256=z.PIN_BAN_ATTESTATION_SHA,
        template_snapshot_json=str(z.PIN_TEMPLATE_SNAPSHOT_PATH),
        expected_template_snapshot_sha256=z.PIN_TEMPLATE_SNAPSHOT_SHA,
        crop_size=384 if real else 512,
        full_max_tokens=384 if real else 512,
        rnp_interface_safe_crop=True,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        rnet2_drop_prob=0.0,
        tbm_drop_prob=0.5,
    )


def fetch(slot, cfg):
    b, tpl, rn, audit, _, pid = w.fetch_slot(slot)
    samp = torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
    cond = torch.load(io.BytesIO(rn), map_location="cpu", weights_only=False) if rn is not None else None
    c.verify_delivery(slot, cfg, samp, tpl, cond, audit, w._STATE["date_gate"], w._STATE["authority"]["authority_sha256"])
    return dict(
        pdb=slot["pdb_id"],
        slot_idx=slot["slot_idx"],
        slot_sha256=slot["slot_sha256"],
        worker_pid=pid,
        cond2d=samp["cond_2d"]["prior_source"],
        rfm_present=bool(samp["cond_2d"]["rna_2d_available"]),
        **audit,
    )


def snap():
    return {str(p.relative_to(OUT)): (p.stat().st_size, p.stat().st_mtime_ns) for p in OUT.rglob("*") if p.is_file()}


def probe(name, target, fn, extra=None):
    before = snap()
    status = "PASS"
    actual = {}
    error = ""
    layer = ""
    at = len(EVENTS)
    try:
        actual = fn() or {}
    except Exception as e:
        status = "ERROR"
        error = str(e)
        last = traceback.extract_tb(e.__traceback__)[-1]
        layer = f"{Path(last.filename).name}:{last.lineno}:{last.name}"
    after = snap()
    changed = sorted(p for p, v in after.items() if before.get(p) != v)
    write_events = sorted(set(EVENTS[at:]))
    prod = [p for p in changed + write_events if not any(part.startswith(P) for part in Path(p).parts)]
    ok = (status == "PASS" if target is None else status == "ERROR" and target.casefold() in error.casefold()) and not prod
    rec = dict(
        id=name,
        expected="ERROR" if target else "PASS",
        expected_error_substring=target,
        actual=status,
        first_error=error,
        error_layer=layer,
        changed=changed,
        file_writes=write_events,
        prod_file_emitted=bool(prod),
        passed=ok,
        evidence=actual,
        inputs=extra,
    )
    ROWS.append(rec)
    print(name, status, ok, error[:200], flush=True)
    return actual


def validate(path, pins, auth=None, n=2):
    return t.validate_schedule_dir_strict(
        path,
        expected_schedule_sha=pins["schedule"],
        expected_steps_sha=pins["steps"],
        expected_source_sha=pins["source"],
        world_size=2,
        total_steps_cli=n,
        cli_source_weights=c.WEIGHTS,
        unsafe_debug_only=True,
        authority=auth,
    )


def test_student():
    def test(name, match, mutation):
        a, b, d = copy.deepcopy((original, steps, src))
        s = next(x for x in a["slots"] if x["source_kind"] == "rfam15")
        mutation(s, b, d, a)
        root = OUT / (P + name)
        root.mkdir()
        hs = C.atomic_write_json(root / (P + "source.json"), d)
        a["stats"]["source_json_sha256"] = hs
        if name != "stale_slot_sha":
            for sl in a["slots"] + a["onehop_slots"]:
                sl["slot_sha256"] = c.digest({k: v for k, v in sl.items() if k != "slot_sha256"})
        pins = dict(
            schedule=C.atomic_write_json(root / (P + "stage2_schedule.json"), a),
            steps=C.atomic_write_jsonl(root / (P + "stage2_steps.jsonl"), b),
            source=hs,
        )
        probe(name, match, lambda: validate(root, pins)[4], pins)

    test("attached_unmodified", None, lambda *x: None)
    test("wrong_slot_weight", "source_weight", lambda s, *x: s.update(source_weight=91.0, source_weight_hex=(91.0).hex()))
    test("stale_slot_sha", "slot_sha256 mismatch", lambda s, *x: s.update(source_weight=91.0))
    test("multiplier_ulp", "0-ULP slot multiplier", lambda s, *x: s.update(slot_loss_multiplier_raw=math.nextafter(s["slot_loss_multiplier_raw"], math.inf)))
    test("gap_slot_idx", "contiguous slot_idx", lambda s, *x: s.update(slot_idx=900))
    test("wrong_ncycle_on_slot", "slot n_cycle", lambda s, *x: s.update(n_cycle=4))
    test("wrong_step_counts", "step counts", lambda s, b, *x: b[0].update(n_cycle=4, main_per_rank=1, source_counts={"rfam15": 99}))
    test("step_order", "step_order", lambda s, b, *x: b.reverse())
    test("wrong_frozen_order_source", "freeze_order_sha256", lambda s, b, d, a: d["real_pdb_provenance"].update(freeze_order_sha256=C.sha256_bytes(b"unexpected")))
    test("wrong_prior_key", "rfm_key", lambda s, *x: s.update(rfm_key="MISMATCH_TEST"))
    test("distilled_msa_forced_off_unapproved", "unsigned force_rna_msa", lambda s, *x: s.update(force_rna_msa=False))
    test("missing_digest_in_slot", "pkl_sha256", lambda s, *x: s.update(pkl_sha256=""))
    test("wrong_stream", "stream", lambda s, *x: s.update(stream="onehop"))
    test("missing_rna_msa_chains", "rna_msa_chains", lambda s, *x: s.pop("rna_msa_chains"))
    test("unauthorized_rehash", "historical three-file authority", lambda s, b, d, a: a.update(custom="1"))
    test("cli_seed_override", "slot_seed_tag", lambda s, *x: s.update(slot_seed_tag=s["slot_seed_tag"] + "X"))
    test("broken_confidence", "conf_weight raw", lambda s, *x: s.update(conf_weight=math.nextafter(s["conf_weight"], math.inf)))
    test("step_sum_ulp", "step multiplier sum", lambda s, b, *x: b[0].update(slot_loss_multiplier_sum_raw=math.nextafter(b[0]["slot_loss_multiplier_sum_raw"], math.inf)))
    test("source_counts_only", "step source_counts", lambda s, b, *x: b[0].update(source_counts={}))
    test("source_order_only", "embedded source", lambda s, b, d, a: a["stats"]["source"].update(seed=5))
    test("mix_counts", "schedule source mix", lambda s, b, d, a: a["stats"].update(source_counts={}))
    test("tfg_tier_counts", "tier counts", lambda s, b, d, a: a["stats"].update(tfg_tier_counts={}))
    test("bad_msa_order", "MSA chain order", lambda s, *x: s["rna_msa_chains"][0].update(chain_idx=1))
    test("bad_stream_consistent", "mi order", lambda s, *x: s.update(mi=99))
    test("bad_source_plus_weight", "source_weight by source_kind", lambda s, *x: s.update(source_weight=0.6, source_weight_hex=(0.6).hex()))
    test("wrong_step_counts_alone", "step counts", lambda s, b, *x: b[0].update(main_per_rank=1))


def mutated(x, **fields):
    y = dict(x, **fields)
    y["slot_sha256"] = c.digest({k: v for k, v in y.items() if k != "slot_sha256"})
    return y


def test_worker():
    cfg = config(OUT)
    # W17b Fix 2 & W17c Fix 1: worker refuses start_worker with wrong ban_attestation or template_snapshot
    bad_cfg = dict(cfg, expected_ban_attestation_sha256="0" * 64)
    probe("w17b_worker_bad_ban_att", "ban_attestation", lambda: w.start_worker(bad_cfg))
    bad_ts_cfg = dict(cfg, expected_template_snapshot_sha256="0" * 64)
    probe("w17c_worker_bad_tpl_snap", "template_snapshot", lambda: w.start_worker(bad_ts_cfg))
    bad_sz_cfg = dict(cfg, crop_size=384, full_max_tokens=512)
    probe("w17d_worker_mixed_384_512", "mismatched student debug size", lambda: w.start_worker(bad_sz_cfg))

    w.start_worker(cfg)
    cases = [s for s in original["slots"] if s["source_kind"] in c.DIST]
    a, b = cases[:2]
    refs = {r["slot_idx"]: r for r in json.loads((Path(os.environ["Q"]) / "worker381.json").read_text())["slots"]}
    for sl in cases:
        def compare():
            record = fetch(sl, cfg)
            ref = refs[sl["slot_idx"]]
            for k in (
                "cond2d", "rfm_present", "msa_source_used", "req_rna_msa",
                "rna_unpair_num_alignments_raw", "rna_nonq_depth", "depth_feat_raw",
                "msa_rows", "msa_feature_sha256", "rnet2_stats",
            ):
                NEED(record[k] == ref[k], "original worker381 mismatch " + k)
            from unittest.mock import patch
            with patch.object(w._STATE["DataPipeline"], "get_template_raw_features", return_value={}):
                blank = fetch(sl, cfg)
            record["no_template_control_raw_input"] = blank["raw_input_sha256"]
            record["reference_raw_input"] = ref["full_input_sha256"]
            NEED(blank["raw_input_sha256"] == ref["full_input_sha256"], "reference raw input " + blank["raw_input_sha256"])
            NEED(record["template_receipt"]["checked_templates"] == 0, "template selected on RNA")
            return record

        probe("worker381_slot_" + str(sl["slot_idx"]), None, compare)
    probes = [
        ("repeat", a, None),
        ("missing_chain", mutated(a, rna_msa_chains=[]), "rna_msa_chains"),
        ("wrong_prior", mutated(a, rfm_key="MISMATCH_TEST"), "rfm_key"),
        ("changed_off_sha", mutated(b, msa_off_approval_sha256=C.sha256_bytes(b"inconsistent approval")), "msa_off_approval_sha256"),
        ("unsigned_force_false", mutated(a, force_rna_msa=False), "unsigned force_rna_msa"),
        ("global_off", a, "global_off"),
        ("dropout", a, None),
        ("repeat_after", a, None),
    ]
    results = {}
    for idx, s, target in probes:
        cfg["enable_rna_msa"] = w._STATE["feat"].enable_rna_msa = idx != "global_off"
        cfg["rna_msa_drop_prob"] = w._STATE["feat"].rna_msa_drop_prob = 1.0 if idx == "dropout" else 0.0
        results[idx] = probe(idx, target, lambda: fetch(s, cfg), dict(slot=s["slot_sha256"], policy=dict(cfg)))
    if all(results[k] for k in ("repeat", "repeat_after", "dropout")):
        base, after, drop = (results[k] for k in ("repeat", "repeat_after", "dropout"))
        NEED(base["full_input_sha256"] == after["full_input_sha256"] != drop["full_input_sha256"], "repeat digest")
        NEED(drop["msa_source_used"] == "online_dropout" and drop["req_rna_msa"] is False and drop["rna_nonq_depth"] == 0, "legal dropout evidence")
    probe("unsigned_pkl_change", "unapproved slot", lambda: fetch(mutated(a, bioassembly_pkl="unapproved"), cfg))
    probe("unsigned_seed_drift", "slot_seed_tag", lambda: fetch(mutated(a, slot_seed_tag="x"), cfg))
    probe("unsigned_probability", "probability drift", lambda: probability_drift(a, cfg))
    cfg["rfm_drop_prob"] = w._STATE["feat"].rfm_drop_prob = 1.0
    cfg["rnet2_drop_prob"] = 1.0
    probe("rfm_rnet_dropout", None, lambda: fetch(a, cfg))
    probe("wrong_key_even_if_dropped", "rfm_key", lambda: fetch(mutated(a, rfm_key="INVALID"), cfg))
    cfg["rfm_drop_prob"] = w._STATE["feat"].rfm_drop_prob = 0.0
    cfg["rnet2_drop_prob"] = 0.0
    first = original["slots"][0]
    probe("real_357_oof_RNA", None, lambda: fetch(first, cfg))
    cfg["rfm_corrupt_prob"] = w._STATE["feat"].rfm_corrupt_prob = 1.0
    probe("rfm_corruption", None, lambda: fetch(a, cfg))


def probability_drift(a, cfg):
    w._STATE["feat"].rna_msa_drop_prob = 1.0
    try:
        return fetch(a, cfg)
    finally:
        w._STATE["feat"].rna_msa_drop_prob = cfg["rna_msa_drop_prob"]


def cli_checks():
    auth = z.step2()
    pin = auth["authority_sha256"]
    ratio = z.require_rnet2_max_rms_ratio(auth)
    base = dict(
        arm=P + "student_preflight",
        out_dir=OUT / (P + "must_stay_absent"),
        schedule_dir=OUT / (P + "attached_unmodified"),
        authority_json=z.A,
        expected_authority_sha256=pin,
        unsafe_debug_only=1,
        allow_step0_debug=0,
        init_from_stage1_ema=z.PAR / "ema_eval.pt",
        expected_parent_ema_sha256=z.EMA,
        expected_parent_step=2,
        expected_parent_arm=z.ARM,
        expected_parent_dir=z.PAR,
        expected_confidence_head_sha256=z.HEAD,
        rnet2_max_rms_ratio=ratio,
        ban_attestation_json=z.PIN_BAN_ATTESTATION_PATH,
        expected_ban_attestation_sha256=z.PIN_BAN_ATTESTATION_SHA,
        template_snapshot_json=z.PIN_TEMPLATE_SNAPSHOT_PATH,
        expected_template_snapshot_sha256=z.PIN_TEMPLATE_SNAPSHOT_SHA,
        total_steps=3,
        parity_smoke=3,
        expected_schedule_sha=z.LEGACY["schedule"],
        expected_steps_sha=z.LEGACY["steps"],
        expected_source_sha=z.LEGACY["source"],
    )

    def check(**kw):
        argv = []
        for key, value in dict(base, **kw).items():
            argv.extend(["--" + key, str(value)])
        return t.main(argv)

    wrong = "0" * 64
    for name, msg, kwargs in [
        ("bad_authority", "external authority required", dict(expected_authority_sha256=wrong)),
        ("unapproved_step", "unapproved step", dict(expected_parent_step=0)),
        ("legacy_parent", "unapproved parent", dict(init_from_stage1_ema="")),
        ("resume_without_parent", "unapproved parent", dict(init_from_stage1_ema="", resume=OUT, resume_expected_sums_sha=wrong)),
        ("resume_wrong_head", "confidence head not approved", dict(expected_confidence_head_sha256=wrong, resume=OUT, resume_expected_sums_sha=wrong)),
        ("resume_wrong_arm", "unapproved step or arm", dict(expected_parent_arm="wrong", resume=OUT, resume_expected_sums_sha=wrong)),
        ("resume_no_sha", "resume_expected_sums_sha", dict(resume=OUT)),
        ("wrong_parent_directory", "parent directory required", dict(expected_parent_dir=OUT)),
        ("changed_drop", "student policy rna_msa_drop_prob", dict(rna_msa_drop_prob=math.nextafter(0.5, 0.0))),
        ("global_off_cli", "student switches", dict(enable_rna_msa=0)),
        ("no_rnet_cli", "student switches", dict(use_rnet2=0)),
        ("step0_cli", "no production", dict(allow_step0_debug=1)),
        ("production_cli", "no production", dict(unsafe_debug_only=0)),
        # W17b Fix 2 & Fix 4 CLI negatives
        ("w17b_bad_ratio_075", "rnet2_max_rms_ratio", dict(rnet2_max_rms_ratio=0.75)),
        ("w17b_bad_ban_att_sha", "ban_attestation", dict(expected_ban_attestation_sha256=wrong)),
        ("w17b_bad_ban_att_path", "ban_attestation", dict(ban_attestation_json=z.PANEL)),
        # W17c Fix 1 CLI negatives
        ("w17c_bad_tpl_snap_sha", "template_snapshot", dict(expected_template_snapshot_sha256=wrong)),
        ("w17c_bad_tpl_snap_path", "template_snapshot", dict(template_snapshot_json=z.PANEL)),
        # W17d NEXT391 paired size CLI negatives
        ("w17d_mixed_384_512", "mismatched student debug size", dict(crop_size=384, full_max_tokens=512)),
        ("w17d_mixed_512_384", "mismatched student debug size", dict(crop_size=512, full_max_tokens=384)),
        ("w17d_unapproved_256_256", "unapproved student debug size", dict(crop_size=256, full_max_tokens=256)),
    ]:
        probe("cli_" + name, msg, lambda kw=kwargs: check(**kw))
    NEED(not base["out_dir"].exists(), "unexpected output")


def monitor(event, args):
    if event == "open" and args[2] & (os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_RDWR | os.O_TRUNC):
        targets = args[:1]
    elif event in ("os.rename", "os.link", "os.symlink"):
        targets = args[1:2]
    else:
        return
    for p in targets:
        if not isinstance(p, (bytes, str, os.PathLike)):
            continue
        path = Path(os.fsdecode(p)).resolve()
        if path.is_relative_to(OUT):
            EVENTS.append(str(path.relative_to(OUT)))
        elif path.is_relative_to(z.J / "ops"):
            EVENTS.append("NON_PRODUCTION_DEBUG_env_cache/" + str(path.relative_to(z.J / "ops")))
        elif str(path) != "/dev/null":
            raise PermissionError("outside CPU test scratch: " + str(path))


if __name__ == "__main__":
    NEED(not torch.cuda.is_initialized() and not os.environ.get("CUDA_VISIBLE_DEVICES"), "CPU only")
    ROWS = []
    EVENTS = []
    OUT = Path(sys.argv[1]).resolve()
    NEED(OUT.name.startswith(P), "test destination")
    OUT.mkdir(parents=True, exist_ok=False)
    sys.addaudithook(monitor)
    test_student()
    cli_checks()
    test_worker()
    NEED(not torch.cuda.is_initialized(), "GPU initialized")
    report = dict(
        NON_PRODUCTION_DEBUG=True,
        production_authorized=False,
        rows=ROWS,
        n_cases=len(ROWS),
        n_pass_expected=sum(1 for x in ROWS if x["expected"] == "PASS"),
        n_error_expected=sum(1 for x in ROWS if x["expected"] == "ERROR"),
        optimized=sys.flags.optimize,
        passed=all(x["passed"] for x in ROWS),
        authority=z.step2()["authority_sha256"],
    )
    C.atomic_write_json(OUT / (P + "cases.json"), report)
    NEED(report["passed"], "cases failed")
    print("PASS", len(ROWS))
