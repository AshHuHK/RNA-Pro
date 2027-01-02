"""Source inventory and runtime evidence for the stage-one route. No training is executed."""
import ast
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from audit_common import read, BANNED, HERE, LEGACY, RAW, ALLOC, ROOT, checked, key, manifests, need, reject, sha

REQUIRED = {"build_schedule.py", "contracts.py", "crop_safe.py", "loss_stream.py", "host.py",
            "prefetch_v4.py", "state.py", "train_ddp.py", "preflight.py", "replay_crops.py",
            "tests/test_v4_cpu.py"}
ALLOWED = REQUIRED | {"tests/real_cpu.py","tests/gloo_cpu.py","tests/prefetch_cpu.py","tests/test_advanced_cpu.py","tests/test_virtual_cpu.py"}
TRAINING = {"train_ddp.py", "host.py", "crop_safe.py", "prefetch_v4.py", "loss_stream.py",
            "contracts.py", "state.py"}
HEAD_SHA = "5b79308417267c7072b9d220c78970d458ea44b94450e5e3f14140459331f1b4"


def check_ast(code, name, check_route):
    tree = ast.parse(code, filename=name)
    for v in ast.walk(tree):
        need(not isinstance(v,ast.Assert), f"removable assertion in {name}:{getattr(v,'lineno',0)}")
        if not check_route:
            continue
        names = []
        if isinstance(v,(ast.Import,ast.ImportFrom)):
            names = [n.name for n in v.names]
            if isinstance(v,ast.ImportFrom):
                names.append(v.module or "")
        elif isinstance(v,ast.Call):
            names = [ast.unparse(v.func)]
            if names[0] in ("exec","eval","__import__","importlib.import_module"):
                need(False, f"unexpected dynamic route in {name}")
        elif isinstance(v,ast.Constant) and isinstance(v.value,str):
            if any(c in v.value for c in ("/",".pt",".npz",".pkl")):
                names=[v.value]
        for value in names:
            need(not LEGACY.search(value), f"legacy route {name}:{v.lineno}")
    return tree


def inventory(strict=False,four=False):
    files = {}
    for p in [*ROOT.glob("*.py"), *(ROOT/"tests").rglob("*.py")]:
        name = str(p.relative_to(ROOT))
        if p.is_relative_to(HERE) or name.startswith(("runtime/","reports/")):
            continue
        need(not p.is_symlink() and p.resolve()==p, "linked source")
        need(name in ALLOWED, f"source outside reviewed inventory: {name}")
        check_ast(p.read_bytes(), name, name in TRAINING)
        files[name] = sha(p)
    for f in HERE.glob("*.py"):
        check_ast(f.read_bytes(), f.name, False)
    missing = sorted(REQUIRED - set(files))
    if strict:
        need(not missing, f"absent implementation: {missing}")
        need((ROOT/"launch_v4.sh").is_file(), "no launcher")
        launcher = (ROOT/"launch_v4.sh").read_text()
        need(not LEGACY.search(launcher) and not BANNED.search(launcher) and
             all(s in launcher for s in ("CUDA_VISIBLE_DEVICES=",'preflight.py --expect "$V4_SHA256"',
                          'NVIDIA_TF32_OVERRIDE=0','CUBLAS_WORKSPACE_CONFIG=:4096:8',
                          '--nproc_per_node=2', 'train_ddp.py', 'PYTHONHASHSEED=0')), "launcher drift")
        if four:
            need(all(x in launcher for x in ('--world_size','--gpu_id','--cpu_range','FRONTIER_TOPO',
                 'SIGMA_MULTISCALE','taskset','CUDA_VISIBLE_DEVICES="$gpu"')),"single GPU launcher")
        entries = manifests(ROOT)
        need(set(files) <= entries.keys() and "launch_v4.sh" in entries, "unbound code")
        expected = set()
        def walk(folder):
            for f in folder.iterdir():
                if folder==ROOT and f.name in ("codex2_audit","runtime","SHA256SUMS",".git"):
                    continue
                need(not f.is_symlink(),"linked entry")
                if f.is_dir():
                    walk(f)
                elif f.is_file():
                    expected.add(f.relative_to(ROOT).as_posix())
        walk(ROOT)
        need(expected==set(entries),"unsealed input, code or receipt")
        need({k for k in entries if k.endswith(".py")}==set(files),"unreviewed source")
        need("environment.json" in entries and "REPORT_V4_S1_IMPL.md" in entries,"release evidence")
        stems={"crops","gloo","unit","real","prefetch"}
        if four:
            stems.update({"sites","four_real","advanced","virtual"})
            stems.update(p.name[:-7] for p in (ROOT/"reports").glob("*_[01].json"))
        for stem in sorted(stems):
            a,b = (ROOT/"reports"/f"{stem}_{n}.json" for n in (0,1))
            need(a.read_bytes()==b.read_bytes(),"normal/optimized candidate evidence drift "+stem)
        need(read(ROOT/"reports/crops_0.json")["new_view_hash"]==entries["data_v4_2500/crop_replay.jsonl"],
             "crop evidence not bound")
        need(read(ROOT/"reports/gloo_0.json")["replay_equal"] is True and
             read(ROOT/"reports/unit_0.json")["ast_assert"]==0,"candidate checks")
        for name in ("schedule.json","steps.jsonl","allocation.json","crop_replay.jsonl","legacy395.json"):
            need("data_v4_2500/"+name in entries, "manifest missing "+name)
    reject(lambda: check_ast("assert True", "synthetic", True),"removable assertion")
    reject(lambda: check_ast("import rfm_v4_provider", "synthetic", True),"legacy import")
    return dict(files=files,missing=missing)


def env_receipt(p3, raw, msa):
    import torch
    from audit_tape import MSA_SHA
    checked(p3/"protenix/model/modules/head.py", HEAD_SHA)
    checked(msa, MSA_SHA)
    checked(raw, RAW)
    import contracts as c
    need(c.RAW_SHA==RAW and c.ALLOC_SHA==ALLOC and c.SEED==20270102, "candidate pins")
    need((c.P3,c.RAW,c.MSA)==(p3,raw,msa), "unexpected input path")
    need(c.ROOT.resolve()==ROOT, "candidate shadowed")
    need(not torch.cuda.is_initialized(), "CUDA initialized")
    dependencies = {name:metadata.version(name) for name in ("numpy","scipy","torch","biotite")}
    need(dependencies == {"numpy":"2.4.3","scipy":"1.17.1","torch":"2.7.1","biotite":"1.4.0"}
         and sys.version_info[:2] == (3,12), "change from tested CPU environment")
    return dict(raw=RAW, msa=MSA_SHA, head=HEAD_SHA, python=platform.python_version(),
                libs=dependencies, torch_cuda_build=torch.version.cuda, threads=torch.get_num_threads(),
                precision=torch.get_float32_matmul_precision(), visible=os.environ.get("CUDA_VISIBLE_DEVICES"))


class Watch:
    """Fail at the point of access, also remember caught errors."""
    def __init__(self):
        self.hits = []
        self.raw_opens = 0
        self.utility = "rfm_protenix_v2_modules"
        self.helper = None
        self.uses = 0

    def __call__(self, event, args):
        if event not in ("open","import") or not args or not isinstance(args[0], (str,bytes)):
            return
        v = os.fsdecode(args[0])
        if v.endswith("protenix_base_20250630_v1.0.0.pt"):
            self.raw_opens += 1
        # p2_assembly_dataset imports a coordinate helper defined in an older
        # file. Only this exact source import is allowed, never a model or cache.
        if self.utility in v and self.helper is not None:
            if event == "import" and v == self.utility:
                return
            if event=="open" and (v == str(self.helper) or
                    (v.startswith(str(self.helper.parent/"__pycache__")+"/"+self.utility+".") and v.endswith(".pyc"))):
                self.uses += 1
                return
        if BANNED.search(v) or LEGACY.search(v):
            self.hits.append(event)
            raise ValueError("unapproved resource or optional route")

    def verify(self, p3):
        import torch
        need(not self.hits and not torch.cuda.is_initialized(), "unexpected dynamic access")
        need(self.raw_opens>0,"no RAW checkpoint read")
        need(all(not LEGACY.search(s) for s in tuple(sys.modules) if s!=self.utility), "legacy module loaded")
        if self.utility in sys.modules:
            need(Path(sys.modules[self.utility].__file__).resolve()==self.helper,"unexpected v2 helper")
        for name, m in list(sys.modules.items()):
            f = getattr(m,"__file__",None)
            if name.startswith("protenix.") and f:
                need(Path(f).resolve().is_relative_to(p3), "Protenix module shadowed")
            if name+".py" in TRAINING:
                need(Path(f).resolve()==ROOT/(name+".py"), "production module shadowed")
        return dict(hits=0, raw_opened=True, initialized_cuda=False, pinned_p2_helper_imported=self.utility in sys.modules)


def verify_environment(p3, legacy):
    e = read(ROOT/"environment.json")
    need(e["raw"]==RAW and e["allocation"]==ALLOC and e["python"]==platform.python_version(),
         "environment mismatch")
    need(set(e["packages"])=={"numpy","scipy","torch","biotite","biopython","einops","ml-collections",
                              "pandas","dm-tree","tqdm"}, "package list")
    for name, version in e["packages"].items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = None
        need(version==actual,"dependency changed "+name)
    py = {p.relative_to(p3).as_posix():sha(p) for sub in ("protenix","configs")
          for p in (p3/sub).rglob("*.py") if "__pycache__" not in p.parts}
    need(len(py)>50 and py==e["deps"], "external source pins")
    checked(legacy,e["legacy_512"])
    return dict(environment=sha(ROOT/"environment.json"),verified_external_sources=len(py))

