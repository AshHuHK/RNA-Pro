"""W17b non-production test boundary. Runs before application imports in harness processes.
Fix 3 applied: rfam[\\s_/-]*15[._]1(?![0-9]) blocks rfam15.1 while admitting w16_rfam15_10k.
Zero AST assert statements.
"""
import datetime as dt
import hashlib, json, math, os, re, sys
from pathlib import Path

G = Path(__file__).resolve().parent
J = Path(os.environ["J"]).resolve()
X = Path(os.environ["X"]).resolve()
Q = Path(os.environ["Q"]).resolve()
PAR = Path(os.environ["PAR"]).resolve()
H = Path(os.environ["H"])
V = Path(os.environ["V"])
D = Path(os.environ["D"])
P = Path(os.environ["P"])
PT = Path(os.environ["PT"])
RT = Path(os.environ["PROTENIX_ROOT_DIR"])
LEG = Path(os.environ["ROOT"])
M = "NON_PRODUCTION_DEBUG"
PRE = M + "_"
HEAD = "ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd"
HOST = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
CUTOFF = dt.date(2025, 6, 30)
DATE_SHA = "8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142"
OOF = "687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7"
W12 = "b8ccd1e40c4ffa7e71ae110082ba6480aeeaebad95cea996004395a43906a5bf"
MSA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
FOLDS = "e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438"
VAULT = "f3564de586e49d4ca2c63e72ff43185290b89be9010fb304d67c4fa127506785"
NO_MSA = "4c214f703380259a2561df4df29600e99cf668ded05b93007d4762a5335847f2"
W15 = H / "node4090/w15_tier1_legal_rna_msa"
W15_MAN = W15 / "tier1_legal_msa_manifest.json"
W15_MAN_SHA = "af305ab8a27c41e3021192e8672adcf2fdf065c0b32ca5ed57bd9c39bfbefb6a"
W15_SHA = "7b86a3faecf926aec130d0bba8ca373bc846b0470b41b2e6862f80c0dbec911a"
TARGETS = [
    "T1_RMDB_CLASSIC_033_RNAPZ11_STD_0002_dms",
    "T1_RMDB_CLASSIC_002_ADD71_STD_0001_dms",
    "T1_RMDB_CLASSIC_039_TRNAPH_DMS_0001_dms",
    "T1_RMDB_CLASSIC_032_NEIL1_DMS_0002_dms",
]
ARM = "RNAPRO_V3_STAGE1_3500_2GPU_OFFICIAL"
PARENT_SHA = "b8cb28b11e939b7f955c05608a574bcd85231ddabea956848e0be61dc1741aa7"
PAR_SUM = "996a315616f6e260b9335b2586bd1893415c1ea4d89908626fa307a2cf68c59a"
AUTH = J / "authority" / (PRE + "authority.json")
FIX = G / "fixture" / (PRE + "short_tfg.json")
FIX_SHA = "676405e81fc3ec08a7fd43533022e7fc0333e9d3d7d2c3b8d615f4b6a3c94af9"


def need(ok, why):
    if not ok:
        raise ValueError(why)


need(G == J / "tests/harnesses" and X == J / "src" and V == H / "node4090/w14b_stage2_s2fix369_2", "root mismatch")
need(sys.dont_write_bytecode, "-B required")
for k, v in {
    "PYTHONHASHSEED": "0",
    "LAYERNORM_TYPE": "torch",
    "NVIDIA_TF32_OVERRIDE": "0",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}.items():
    need(os.environ.get(k) == v, k)
if sys.path[0] != str(PT):
    sys.path.insert(0, str(PT))
if str(X) not in sys.path[:3]:
    sys.path.insert(1, str(X))

allowed_writes = tuple([J / "tests/regression_runs"] + [J / "ops" / i for i in ["home", "cache", "tmp"]])
# Fix 3: rfam15.1 blocked; w16_rfam15_10k admitted via negative lookahead (?![0-9]).
forbidden = re.compile(
    r"(?:d[_-]?2025h2|2025h2|[/_]e[=_-]?2026(?:[/_.-]|$)|sealed[_-]?71|lockbox|mc[_-]?blindtest|"
    r"rfam[\s_/-]*15[._]1(?![0-9])|sharc|tb[_-]?seq|banned|ban_future|banlist|ban_list|exclusion_ids|"
    r"/rfm_v4_full_export/|/rfm_v4_runs/full/|/perchain_rna_tbm_v2/)",
    re.I,
)


def blocked(path):
    return forbidden.search(path) or forbidden.search(os.path.realpath(path))


def touch(path, write=False):
    if not isinstance(path, (bytes, str, os.PathLike)):
        return
    p = os.fsdecode(path)
    if blocked(p):
        raise PermissionError("out-of-scope input denied before read")
    if write:
        if p == "/dev/null" or p.startswith(("/dev/nvidia", "/dev/shm/", "/dev/pts/")):
            return
        real = Path(p).resolve()
        if not any(real.is_relative_to(root) for root in allowed_writes):
            raise PermissionError("write outside debug area: " + str(real))


def guard(event, args):
    if event == "open":
        touch(args[0], bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.utime"):
        touch(args[0], True)
    elif event == "os.rename":
        touch(args[0], True)
        touch(args[1], True)
    elif event in ("os.listdir", "os.scandir"):
        touch(args[0])


sys.addaudithook(guard)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def checked(p, expected):
    raw = Path(p).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, "SHA mismatch " + str(p))
    return raw


def strict(raw):
    def pairs(ps):
        out = dict(ps)
        need(len(out) == len(ps), "duplicate key")
        return out

    def finite(s):
        f = float(s)
        need(math.isfinite(f), "nonfinite")
        return f

    return json.loads(raw, object_pairs_hook=pairs, parse_float=finite, parse_constant=finite)


def write(p, r):
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(r, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def read(p):
    return strict(Path(p).read_bytes())


deps = {
    H / "shared_code/ddp_resume_state.py": "d9546811da7fb63cd0cc6d182f269a36930560370eaf75ae5fcb5612451361af",
    LEG / "work_protenix_v1_0630_20261226/v1_core/v1_host_loader.py": "773d99abedd8d2472a2d57b6d865400986ce621212a0be5d49c5ed389a4cbd4b",
    PT / "protenix/__init__.py": "2736ff45f82f5c2ae6fd243801f786562d4ddfa6326f19cce66a72c6b9e28602",
    P / "unified_model_v3_j2.py": "0d1e14068c1a481a77cfd7580665ee277fb63d9443bf4401c5476595fd040a32",
    Q / "NEXT381.md": "f58eaf11d2daaec72eef80b3d925045f42e21942dc2dba8e61f6944750ada658",
    Q / "VERDICT381.md": "fc8c85b8824e779336900a31a4963463fcae24d8055757902ceacee5bdb302d2",
}
for _p, _d in deps.items():
    checked(_p, _d)


def common(a):
    return [
        "--authority_json", str(AUTH),
        "--expected_authority_sha256", a["authority_sha256"],
        "--unsafe_debug_only", "1",
        "--allow_step0_debug", "0",
        "--enable_tbm", "0",
        "--expected_confidence_head_sha256", HEAD,
    ]


def parent(a=None):
    out = [
        "--expected_parent_step", "2",
        "--expected_parent_arm", ARM,
        "--expected_parent_ema_sha256", PARENT_SHA,
    ]
    if a is not None:
        out += ["--rnet2_max_rms_ratio", str(a["expected_rnet2_max_rms_ratio"])]
    return out


def teacher_argv(tag, run, a):
    args = common(a) + parent(a) + [
        "--ckpt_path", str(PAR / "ema_eval.pt"),
        "--out_dir", str(run / (PRE + tag)),
        "--n_cycle", "4", "--n_step", "200",
        "--seed_prefix", a["seed_prefix"][tag],
    ]
    if tag == "rfam":
        args += ["--n_sample", "4", "--rfam_acs", "RF00167"]
    else:
        args += [
            "--hint_ids", ",".join(TARGETS),
            "--dance_replicas", "4",
            "--tfg_msa_manifest", str(W15_MAN),
            "--expected_tfg_msa_manifest_sha256", W15_MAN_SHA,
        ]
    return args
