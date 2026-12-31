"""W17b Native step-2 reader and model verification, under both Python semantics (-B & -O -B).
Retains all 47 C-W1-6 negative cases + adds Fix 4 parameterized rnet2_max_rms_ratio checks (50 negatives total).
Zero AST assert statements.
"""
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as b

run = Path(sys.argv[1]).resolve()
b.allowed_writes = (run, *b.allowed_writes)
import torch
import stage2_bioassembly_io_v3 as io
import w14c_authority as wa

torch.set_num_threads(2)
wa.output_dir(run)
run.mkdir(parents=True, exist_ok=False)
os.chdir(run)
auth = wa.step2()
ratio = wa.require_rnet2_max_rms_ratio(auth)
p = wa.PAR / "ema_eval.pt"
b.need(b.digest(p) == wa.EMA, "EMA digest")
ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
meta = b.read(wa.PAR / "metadata.json")
b.need(ck["step"] == meta["step"] == 2 and ck["contract"] == meta["contract"], "checkpoint matches metadata")


def validate(c, step=2, arm=wa.ARM, exp_ratio=ratio, **settings):
    return io.validate_parent_ema_archive_dict(
        c, target, expected_parent_step=step, expected_parent_arm=arm,
        expected_rnet2_max_rms_ratio=exp_ratio, **settings,
    )


def files():
    return sorted(str(f) for f in run.rglob("*"))


tests = []


def reject(name, expected, method, *args, **kw):
    before = files()
    try:
        method(*args, **kw)
    except (KeyError, ValueError, RuntimeError) as exc:
        if expected not in str(exc):
            raise RuntimeError(f"{name}: expected {expected!r} in {str(exc)!r}") from exc
        after = files()
        tests.append(dict(name=name, reason=str(exc), expected=expected, prod_file_emitted=after != before))
        b.need(before == after, name + " unexpected output")
    else:
        raise RuntimeError(name + " was accepted")


target = ck["ema"]
mini = dict(ema_only=True, step=2, ema={"w": torch.ones(2, 2)})
for i, ct in enumerate([
    dict(step=2),
    dict(step=2, arm="fixture"),
    dict(step=2, arm="fixture", host_sha256=wa.HOST, use_rfm=True, use_rnet2=True, prebuild_tbm_bridge=True),
    dict(step=2, arm="fixture", host_sha256="0" * 64),
]):
    reject("flat_381_" + str(i), "structured parent schema", validate, dict(mini, contract=ct), 2 if i else None, "fixture" if i else None)
for field, v, msg in [
    ("version", "x", "ema_only/version"),
    ("step", True, "parent step"),
    ("step", 3, "parent step"),
    ("ema_only", 1, "ema_only/version"),
    ("frozen_sha256", "0", "frozen host"),
    ("ema", {}, "parent key set"),
]:
    reject(field + "_" + str(v), msg, validate, dict(ck, **{field: v}))
for f, v, msg in [
    ("config.arm", "WRONG", "approved stage1 config"),
    ("world_size", 1, "contract version"),
    ("config.enable_tbm", True, "dormant bridge"),
    ("manifest.tbm_build_id", "active", "dormant bridge"),
    ("config.seed", 0, "approved stage1 config"),
    ("manifest.unbound", "x", "digest"),
    ("config.use_rfm", False, "switch use_rfm"),
    ("config.enable_rna_msa", False, "switch enable_rna_msa"),
    ("config.prebuild_tbm_bridge", False, "switch prebuild_tbm_bridge"),
    ("config.use_rnet2", False, "switch use_rnet2"),
]:
    ct = copy.deepcopy(ck["contract"])
    where, _, key = f.rpartition(".")
    (ct[where] if where else ct)[key] = v
    reject(f, msg, validate, dict(ck, contract=ct))
for field in ck["contract"]:
    ct = ck["contract"].copy()
    del ct[field]
    reject("missing_" + field, "nested contract", validate, dict(ck, contract=ct))
for key, reason in [("step", "metadata/step"), ("ranks", "metadata ranks/cursor"), ("contract", "metadata binding")]:
    alt = copy.deepcopy(meta)
    if key == "step":
        alt["step"] = 3
    elif key == "contract":
        alt[key]["world_size"] = 1
    else:
        alt[key][0]["cursor"]["next_step"] = 4
    real = wa.verified
    with mock.patch.object(wa, "verified", lambda path, pin: wa.canonical(alt) if path.name == "metadata.json" else real(path, pin)):
        reject("metadata_" + key, reason, wa.metadata)

# W17b Fix 4 native negatives: missing ratio, wrong ratio (0.75 on 0.25 ckpt), non-positive ratio
reject("w17b_fix4_missing_ratio", "positive finite", validate, ck, exp_ratio=None)
reject("w17b_fix4_wrong_ratio_075", "rnet2_max_rms_ratio mismatch", validate, ck, exp_ratio=0.75)
reject("w17b_fix4_nonpos_ratio", "finite > 0", validate, ck, exp_ratio=0.0)

a = dict(
    authority_json=wa.A,
    expected_authority_sha256=auth["authority_sha256"],
    unsafe_debug_only=1,
    allow_step0_debug=0,
    enable_tbm=0,
    expected_confidence_head_sha256=wa.HEAD,
    init_from_stage1_ema=str(p),
    expected_parent_dir=str(wa.PAR),
    expected_parent_ema_sha256=wa.EMA,
    expected_parent_step=2,
    expected_parent_arm=wa.ARM,
    rnet2_max_rms_ratio=ratio,
    ban_attestation_json=str(wa.PIN_BAN_ATTESTATION_PATH),
    expected_ban_attestation_sha256=wa.PIN_BAN_ATTESTATION_SHA,
    template_snapshot_json=str(wa.PIN_TEMPLATE_SNAPSHOT_PATH),
    expected_template_snapshot_sha256=wa.PIN_TEMPLATE_SNAPSHOT_SHA,
    crop_size=384,
    full_max_tokens=384,
    out_dir=run,
)
for k, v, msg in [
    ("authority_json", p, "external authority"),
    ("expected_authority_sha256", "0" * 64, "external authority"),
    ("expected_parent_dir", str(wa.PAR.parent), "directory required"),
    ("init_from_stage1_ema", str(wa.PAR / "state.pt"), "unapproved parent"),
    ("unsafe_debug_only", 0, "no production"),
    ("allow_step0_debug", 1, "no step0"),
    ("enable_tbm", 1, "no TBM"),
    ("expected_parent_step", 0, "unapproved step"),
    ("expected_parent_arm", "X", "unapproved step or arm"),
    ("expected_confidence_head_sha256", "0" * 64, "confidence head not approved"),
    ("template_snapshot_json", str(wa.PANEL), "template_snapshot_json"),
    ("expected_template_snapshot_sha256", "0" * 64, "template_snapshot_sha256"),
    ("crop_size", 512, "mismatched student debug size"),
    ("full_max_tokens", 512, "mismatched student debug size"),
    ("out_dir", wa.J, "isolated debug destination"),
]:
    reject(k, msg, wa.verify_student, SimpleNamespace(**{**a, k: v}))
reject("w17d_unapproved_256_256", "unapproved student debug size", wa.verify_student, SimpleNamespace(**{**a, "crop_size": 256, "full_max_tokens": 256}))

print("loading real host", len(tests), flush=True)
host, cfg, h = io.load_frozen_protenix_host("protenix_base_20250630_v1.0.0", torch.device("cpu"))
b.need(h == wa.HOST, "raw V1")
io.enforce_fp32_strict(cfg)
m = io.UnifiedFlagshipV3J2Model(
    host,
    use_rfm_branch=True,
    use_rnet2_s_only=True,
    prebuild_tbm_bridge=True,
    prediff_blocks=2,
    init_seed=20261230,
    rnet2_max_rms_ratio=ratio,
)
target = m.trainable_state_dict()
for k, v in target.items():
    if k.startswith("tbm_bridge."):
        bad = ck["ema"].copy()
        bad[k] = bad[k] + 1
        reject("bridge_" + k, "bridge changed", validate, dict(ck, ema=bad))
for subtype in ["nan", "shape", "dtype"]:
    bad = ck["ema"].copy()
    k = next(k for k, v in bad.items() if v.dtype == torch.float32 and v.ndim >= 2)
    bad[k] = {"nan": bad[k] * float("nan"), "shape": bad[k].flatten(), "dtype": bad[k].double()}[subtype]
    reject("tensor_" + subtype, "tensor " + k, validate, dict(ck, ema=bad))

loaded, step, ct = validate(ck)
b.need(step == 2 and ct == meta["contract"] and set(loaded) == set(target), "native")
stage, ema, contract = wa.load_student_parent(m, SimpleNamespace(**a), auth)
b.need(stage == 2 and ema == wa.EMA and contract == meta["contract"], "student parent")
head = io.core.verify_confidence_head_sha256(m.host, wa.HEAD, stage="resume")
with torch.no_grad():
    param = next(m.host.confidence_head.parameters())
    old = param.clone()
    param.add_(1.0)
    reject("changed_head_after_resume", "CONFIDENCE_HEAD_SHA_MISMATCH", io.core.verify_confidence_head_sha256, m.host, wa.HEAD, stage="resume")
    param.copy_(old)
b.need(m.verify_frozen_intact() and not torch.cuda.is_initialized(), "frozen or CUDA drift")
b.need(not files(), "spurious files")
b.write(
    run / (b.PRE + "native.json"),
    dict(
        optimized=bool(sys.flags.optimize),
        checks=tests,
        n_negative=len(tests),
        step=stage,
        keys=len(loaded),
        parent_ema_sha256=ema,
        manifest=wa.SUM,
        head=head,
        frozen=m.frozen_sha256,
        authority=auth["authority_sha256"],
        rnet2_max_rms_ratio=ratio,
        writer=b.deps[b.H / "shared_code/ddp_resume_state.py"],
        production=False,
    ),
)
print("PASS", stage, len(tests), len(loaded))
