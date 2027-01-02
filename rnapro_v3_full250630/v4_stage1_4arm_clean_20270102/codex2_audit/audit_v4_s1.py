#!/usr/bin/env python3
"""V4-S1 CPU audit. Preparation is intentionally distinct from a signed-package decision."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_common import (HERE, ROOT, checked, key, lines, lock_cpu, manifests, need,
                          output, read, sha)

PUBLIC = Path("/inspire/ssd/project/sais-bio/public")
WORK = PUBLIC/"xiangwenkai_zh/group_sync_20261218/work_codex2"
P3 = PUBLIC/"xiangwenkai/Protenix_v3"
FREEZE = WORK/"phase0_362/freeze02_3500"
TAGS = WORK/"phase0_410/tags411.jsonl"
RAW_FILE = P3/"checkpoint/protenix_base_20250630_v1.0.0.pt"
MSA = ROOT.parent/"phase0_full250630/stage0_shards/rna_msa_sequence357.json"
DATA = ROOT/"data_v4_2500"


def run(a):
    import audit_static
    strict = not a.prepare
    need(sys.flags.optimize in (0,1), "unsupported mode")
    if strict:
        checked(ROOT/"SHA256SUMS", a.package_sha256)
    from audit_baseline import verify,reports,FOUR,BUNDLE
    four = a.world_size==1
    if strict and not four:
        need(a.package_sha256==BUNDLE,"two-rank mode only for original bundle")
    baseline=verify(legacy=not four)
    start = audit_static.inventory(strict,four)
    print("collecting signed sources and allocation",flush=True)
    import audit_tape
    report, main, aux, src = audit_tape.audit(DATA,FREEZE,TAGS)
    slots = main+aux
    result = dict(tape=report,world_size=a.world_size,baseline=baseline)
    import audit_smoke
    import gate413
    import receipt_tests
    result["decisions"] = gate413.self_test()
    result["panel_tests"] = receipt_tests.run()
    result["smoke_negatives"] = audit_smoke.self_test()
    import audit_runs
    result["log_check"] = audit_runs.row_test()
    watch = audit_static.Watch()
    watch.helper = checked(PUBLIC/"xiangwenkai_zh/work_protenix_v2_rna_20261224/rfm_protenix_v2_modules.py",
                           "0e19d8cb6191069a50ac31f79626917e53088b58d40f6d66be11536d7af13b34")
    sys.addaudithook(watch)
    sys.path.insert(0,str(ROOT))
    import contracts
    contracts.setup()
    import torch
    torch.set_num_threads(1)
    if four:
        import audit_guard365
        print("checking autocast, THP and prefetch workers",flush=True)
        result["guard365"]=audit_guard365.exercise()
    result["environment"] = audit_static.env_receipt(P3, RAW_FILE, MSA)
    import audit_math
    print("checking independent dense objectives",flush=True)
    result["math"] = audit_math.run_candidate()
    if four:
        import gate417,audit_four,audit_virtual,audit_sites
        result["gate417"]=gate417.demo()
        result["baseline_reports"]=reports()
        result["four"]=audit_four.exercise()
        result["physical_sites"]=audit_sites.exercise(slots,list(lines(DATA/"crop_replay.jsonl")),src)
        result["virtual"]=audit_virtual.exercise(slots)
        import audit_packet
        result["four_receipts"]=audit_packet.self_test()
    import audit_crop
    import crop_safe
    print("checking views",flush=True)
    result["crop"] = audit_crop.audit(DATA,slots,src,a.physical,crop_safe.Sampler,TAGS.parent/"geom411.jsonl")
    if (ROOT/"state.py").is_file():
        print("checking two-rank CPU state",flush=True)
        import audit_state
        result["state"] = audit_state.exercise()
    print("checking host",flush=True)
    import audit_host
    result["host"] = audit_host.model_check(RAW_FILE, fast=a.fast)
    print("checking input pipeline",flush=True)
    import audit_features
    result["features"] = audit_features.fixtures()
    result["real_pair"] = audit_features.actual(main,src,Path(os.environ["TMPDIR"]))
    if strict or (ROOT/"environment.json").is_file():
        result["environment_lock"] = audit_static.verify_environment(
            P3, PUBLIC/"xiangwenkai_zh/work_protenix_v1_0630_20261226/v2_clean/core/v2_dataset.py")
    if strict or (ROOT/"train_ddp.py").is_file():
        import audit_training
        result["training"] = audit_training.audit(four)
        result["training_functions"] = audit_training.fingerprint()
    result["watch"] = watch.verify(P3)
    end = audit_static.inventory(strict,four)
    need(verify(legacy=not four)==baseline,"tape changed")
    changed = sorted(k for k,h in start["files"].items() if end["files"].get(k)!=h)
    need(not changed, "source changed during tests "+str(changed))
    result["snapshot"] = start
    result["package_sha256"] = None if not strict else sha(checked(ROOT/"SHA256SUMS",a.package_sha256))
    if a.smoke:
        packet = read(checked(a.smoke,a.smoke_sha256))
        max_atoms = max(u["n_atoms"] for u in lines(DATA/"crop_replay.jsonl") if u["slot_idx"]<20000)
        if four:
            result["smoke"]=audit_packet.validate(packet,a.package_sha256,slots,result["baseline"]["identity"])
        else:
            result["smoke"] = audit_smoke.validate(packet,a.package_sha256,report["files"]["schedule.json"],
                                                result["crop"]["view_sha256"],slots,max_atoms)
    return result


def run_dual(a):
    if not a.prepare:
        need(not a.fast, "--fast is only valid with --prepare")
        need(a.package_sha256, "supply the independent release manifest pin or use --prepare")
        checked(ROOT/"SHA256SUMS",a.package_sha256)
    need(bool(a.smoke)==bool(a.smoke_sha256) and not (a.smoke and a.prepare), "signed smoke input")
    need(a.out is not None and not a.out.exists(), "choose an unused --out path")
    if (HERE/"SHA256SUMS").exists():
        manifests(HERE)
    folder = HERE/".work"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        jobs = []
        for label, flag in (("plain", []),("optimized",["-O"])):
            w = Path(tmp)/label
            w.mkdir()
            env = os.environ.copy()
            for k in ("HOME","TMPDIR","TEMP","TMP","XDG_CACHE_HOME","MPLCONFIGDIR","TORCH_HOME","NUMBA_CACHE_DIR"):
                env[k] = str(w)
            for k in ("PYTHONOPTIMIZE","PYTHONPATH","LOCAL_RANK","RANK","WORLD_SIZE","MASTER_ADDR","MASTER_PORT"):
                env.pop(k,None)
            env.update(PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", NUMPY_MADVISE_HUGEPAGE="0")
            cmd = [sys.executable,*flag,"-B",str(Path(__file__).resolve()),*sys.argv[1:],"--child",str(w/"child.json")]
            jobs.append((w,subprocess.Popen(cmd,env=env)))
        codes = [p.wait() for w,p in jobs]
        need(codes==[0,0],f"one or both modes rejected {codes}")
        x,y = [read(w/"child.json") for w,p in jobs]
        need([x.pop("opt"),y.pop("opt")]==[0,1], "wrong optimization modes")
        if a.prepare:
            # Additional files may be created by the implementer while preparation runs.
            for v in (x,y):
                v["snapshot"] = v["snapshot"]["files"]
        need(key(x)==key(y),"ordinary and optimized outputs differ: "+
             str([k for k in x if x[k]!=y.get(k)]))
        status = "PREP_ONLY" if a.prepare else ("CPU_AND_SMOKE_RECEIPTS_PASS" if a.smoke else "CPU_PASS")
        packet = dict(status=status, common_sha256=key(x), modes=[0,1], result=x,
                      gpu_evidence="CHECKED" if a.smoke else "PENDING", launch_authorized=False)
        output(a.out,packet)
        print(status,sha(a.out),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world_size","--world-size",type=int,choices=(1,2),default=1,
                   help="1 for four independent arms, 2 only for the §357 legacy package")
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--fast",action="store_true",help="Skip discarded random initialization only")
    p.add_argument("--package-sha256")
    p.add_argument("--physical",default="32",help="physical views per mode or full")
    p.add_argument("--smoke",type=Path)
    p.add_argument("--smoke-sha256")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--child",type=Path,help=argparse.SUPPRESS)
    a = p.parse_args()
    sys.dont_write_bytecode = True
    os.umask(0o077)
    lock_cpu()
    if a.physical!="full":
        a.physical = int(a.physical)
    if a.child:
        need(a.child.resolve().is_relative_to(HERE/".work") and a.child.name=="child.json", "worker receipt")
        output(a.child,dict(run(a),opt=sys.flags.optimize))
    else:
        run_dual(a)


if __name__ == "__main__":
    main()

