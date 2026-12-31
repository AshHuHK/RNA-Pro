"""W17b Five real entry points in isolated child processes. Checks first rejection AND scans output.
Retains all 49 C-W1-6 cases + adds W17b Fix 2 (ban attestation CLI) & Fix 4 (rnet2_max_rms_ratio CLI) negatives.
Zero AST assert statements.
"""
import contextlib
import importlib
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as b

run = Path(sys.argv[1]).resolve()
b.need(run.name.startswith(b.PRE), "scope")
b.allowed_writes = (run, *b.allowed_writes)
run.mkdir(parents=True, exist_ok=False)
os.chdir(run)
import stage2_bioassembly_io_v3
import w14c_authority as w
from w14c_anchor import AUTHORITY_SHA256

auth = w.step2()
names = {
    "rfam": "generate_stage2_rfam_teacher_v3",
    "tfg": "generate_stage2_tfg_teacher_v3",
    "schedule": "build_stage2_mixed_schedule_v3",
    "student": "train_rnapro_v3_stage2_distill_ddp_v1_3",
    "eval": "eval_flagship_v3_j2_v1_4",
}
results = []


def snapshot():
    return {str(p.relative_to(run)): b.digest(p) for p in run.rglob("*") if p.is_file()}


def probe(name, desc, cmd, reason, expect_argparse=False):
    out = run / (b.PRE + name + "_" + desc)
    out.mkdir()
    cmd[cmd.index("--out_dir") + 1] = str(out)
    before = snapshot()
    r, t = os.pipe()
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        os.chdir(out)
        buf = io.StringIO()
        attempts = []

        def record(event, args):
            if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)) and args[2] & (
                os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_APPEND
            ):
                path = os.fsdecode(args[0])
                if path != "/dev/null":
                    attempts.append(path)
            if event in ("subprocess.Popen", "os.fork", "os.exec", "os.system", "os.posix_spawn"):
                attempts.append("unexpected nested process " + event)
                raise PermissionError("no subprocess expected after argument rejection")

        sys.addaudithook(record)
        fail = "RETURNED"
        try:
            with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
                module.main(cmd)
        except SystemExit as x:
            lines = buf.getvalue().strip().splitlines()
            fail = "argparse " + str(x.code) + " " + (lines[-1] if lines else "")
        except BaseException as x:
            fail = type(x).__name__ + " " + str(x)
        os.write(t, json.dumps(dict(reason=fail[:1000], open_writes=attempts[:10], child_pid=os.getpid())).encode())
        os._exit(0)
    os.close(t)
    with os.fdopen(r) as pipe:
        info = json.loads(pipe.read())
    pid2, rc = os.waitpid(pid, 0)
    after = snapshot()
    actual = info["reason"]
    bad = bool(after != before or info["open_writes"])
    info.update(entry=name, case=desc, expected=reason, prod_file_emitted=bad, files_before=len(before), files_after=len(after))
    ok_prefix = ("argparse 2" in actual) if expect_argparse else actual.startswith("ValueError W14c:")
    b.need(not bad and rc == 0 and pid2 == pid == info["child_pid"] and reason in actual and ok_prefix, str(info))
    results.append(info)


for name, mod in names.items():
    module = importlib.import_module(mod)
    b.need(Path(module.__file__).resolve().parent == b.X, "foreign entrypoint")
    dest = run / (b.PRE + name)
    if name in ("rfam", "tfg"):
        base = b.teacher_argv(name, run, auth)
    elif name == "eval":
        base = w.eval_cli(dest)
    elif name == "student":
        base = (
            b.common(auth)
            + b.parent(auth)
            + [
                "--arm", b.PRE + "student",
                "--out_dir", str(dest),
                "--schedule_dir", str(run),
                "--expected_parent_dir", str(w.PAR),
                "--init_from_stage1_ema", str(w.PAR / "ema_eval.pt"),
                "--ban_attestation_json", str(w.PIN_BAN_ATTESTATION_PATH),
                "--expected_ban_attestation_sha256", w.PIN_BAN_ATTESTATION_SHA,
                "--template_snapshot_json", str(w.PIN_TEMPLATE_SNAPSHOT_PATH),
                "--expected_template_snapshot_sha256", w.PIN_TEMPLATE_SNAPSHOT_SHA,
            ]
        )
    else:
        base = b.common(auth) + ["--out_dir", str(dest)]
        for src in ("rfam", "tfg"):
            for field in ("summaries", "manifests"):
                base += ["--" + src + "_" + field, "unused"]
            for field in ("summary", "manifest"):
                base += ["--expected_" + src + "_" + field + "_shas", "{}"]

    def mutate(desc, key, value, reason, expect_argparse=False):
        cmd = list(base)
        if key in cmd:
            i = cmd.index(key)
            del cmd[i : i + 2]
        if value is not None:
            cmd.extend([key, str(value)])
        probe(name, desc, cmd, reason, expect_argparse=expect_argparse)

    mutate("missing_file", "--authority_json", None, "required: --authority_json", expect_argparse=True)
    mutate("missing_digest", "--expected_authority_sha256", None, "required: --expected_authority_sha256", expect_argparse=True)
    mutate("substitution", "--authority_json", w.PANEL, "external authority required")
    mutate("self_digest", "--expected_authority_sha256", b.digest(w.PANEL), "external authority required")
    mutate("head", "--expected_confidence_head_sha256", "0" * 64, "confidence head not approved")
    mutate("bridge", "--enable_tbm", 1, "no TBM")
    mutate("step0", "--allow_step0_debug", 1, "no step0")
    if name != "schedule":
        mutate("arm", "--expected_parent_arm", "other", "unapproved step or arm")
        # Fix 4: CLI rnet2_max_rms_ratio mismatch & non-positive rejected on all 4 model-loading entry points
        mutate("w17b_ratio_wrong_075", "--rnet2_max_rms_ratio", "0.75", "rnet2_max_rms_ratio")
        mutate("w17b_ratio_zero", "--rnet2_max_rms_ratio", "0.0", "finite > 0")
    if name == "eval":
        for desc, key, value, why in [
            ("pair", "--teacher_signature_json", w.A, "no self-supplied"),
            ("panel", "--approved_panel_sha256", "0" * 64, "external eval panel"),
            ("full", "--expected_rfm_bindings_sha256", "0" * 64, "approved Full6107"),
            ("single", "--expected_rnet2_manifest_sha256", "0" * 64, "RNet2 binding"),
            ("trunk", "--trunk_only", 1, "eval procedure"),
        ]:
            mutate(desc, key, value, why)
    if name in ("rfam", "tfg"):
        mutate("unexpected_id", "--rfam_acs" if name == "rfam" else "--hint_ids", "not_on_roster", name + " plan")
        mutate("shard", "--shard_id", 1, "unauthorized sampler or shard")
    if name == "student":
        mutate("directory", "--expected_parent_dir", run, "parent directory required")
        # Fix 2: CLI ban attestation path/sha enforcement on student preflight
        mutate("w17b_ban_att_bad_path", "--ban_attestation_json", str(w.PANEL), "ban_attestation")
        mutate("w17b_ban_att_bad_sha", "--expected_ban_attestation_sha256", "0" * 64, "ban_attestation")
        # W17c Fix 1: CLI template_snapshot path/sha enforcement on student preflight
        mutate("w17c_tpl_snap_bad_path", "--template_snapshot_json", str(w.PANEL), "template_snapshot")
        mutate("w17c_tpl_snap_bad_sha", "--expected_template_snapshot_sha256", "0" * 64, "template_snapshot")
        # W17d (NEXT391): CLI paired student debug size enforcement (rejects mixed & unapproved sizes)
        for sdesc, cs, fmt, why in [
            ("w17d_size_384_512", 384, 512, "mismatched student debug size"),
            ("w17d_size_512_384", 512, 384, "mismatched student debug size"),
            ("w17d_size_256_256", 256, 256, "unapproved student debug size"),
            ("w17d_size_640_640", 640, 640, "unapproved student debug size"),
        ]:
            probe(name, sdesc, list(base) + ["--crop_size", str(cs), "--full_max_tokens", str(fmt)], why)
    print(name, len(results), flush=True)

b.need(not snapshot() and not stage2_bioassembly_io_v3.torch.cuda.is_initialized(), "side effects")
b.write(
    run / (b.PRE + "cli.json"),
    dict(
        profile=AUTHORITY_SHA256,
        mode=sys.flags.optimize,
        modules={k: b.digest(b.X / (m + ".py")) for k, m in names.items()},
        cases=results,
        count=len(results),
    ),
)
print("PASS", len(results))
