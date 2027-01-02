"""V4-S1 common paths and fail-closed, content-addressed input contracts."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
from datetime import date

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_v4_2500"
PUB = Path("/inspire/ssd/project/sais-bio/public")
LEGACY = PUB / "xiangwenkai_zh"
V1 = LEGACY / "work_protenix_v1_0630_20261226"
P2 = LEGACY / "work_phase2_20261225/p2_data"
P3 = PUB / "xiangwenkai/Protenix_v3"
RT = PUB / "Protein/data/AI_Models/protenix_v1_dataset"
HUB = ROOT.parent
PHASE = HUB / "phase0_full250630"
C2 = LEGACY / "group_sync_20261218/work_codex2"
F = C2 / "phase0_362/freeze02_3500"
TAGS = C2 / "phase0_410/tags411.jsonl"
MSA = PHASE / "stage0_shards/rna_msa_sequence357.json"
RAW_NAME = "protenix_base_20250630_v1.0.0"
RAW = P3 / "checkpoint" / (RAW_NAME + ".pt")
RAW_SHA = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
ALLOC_SHA = "362695d84ef974973c8cfb58f60fae9cf4916b7d3d6fe0386d1e091b8482add3"
BASE_ARMS = ("NATIVE", "BALANCED")
ARMS = BASE_ARMS + ("FRONTIER_TOPO","SIGMA_MULTISCALE")
SEED = 20270102
PINS = {
    F/"catalog.jsonl": "5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a",
    F/"exposure.jsonl": "924634acafcaa135b9dac639bfc94142a85d8ca33d9111e44e299c1384378144",
    F/"folds.jsonl": "e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438",
    F/"index.tsv": "53d80612212edfc3f13756057f51f2fc53eb7dec694474bc3341d644fcef85ef",
    F/"onehop_final.jsonl": "ba6365b84893b77ab89bceb6e7e00a887ba9a1c62d866a18da1d91aad15a4812",
    TAGS: "4fea41983e8fc86f8f5c4e72ba112f0cb28b04e250b77299e7e9e8a19c3f6887",
    MSA: "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb",
    F/"schedule.json": "ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda",
    F/"crop_replay.jsonl": "f0d26e7eabda73d2d7003a10f4468adda2c28c38b57858f79d650c52982f79f3",
}


def require(good, message):
    if not good:
        raise ValueError(str(message))


def canon(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned(path):
    data = path.read_bytes()
    require(sha(data) == PINS[path], f"source digest {path.name}")
    return data


def rows(path):
    return (json.loads(line) for line in pinned(path).splitlines())


def seed(*parts):
    return int(sha(canon([SEED, *parts]))[:8], 16)


def write_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(f.name, 0o640)
    os.replace(f.name, path)


def save(path, value):
    write_bytes(path, canon(value) + b"\n")


def sources():
    out = {}
    for filename, count in (("catalog.jsonl", 8516), ("onehop_final.jsonl", 1873)):
        before = len(out)
        for record in rows(F/filename):
            pid = record["pdb_id"]
            require(pid not in out and pid.isalnum() and pid == pid.lower(), "duplicate or invalid PDB")
            require(date.fromisoformat(record["release_date"]) <= date(2025,6,30), "date")
            require((record["domain"] == "ONEHOP_RBP") == (count == 1873), "pool")
            out[pid] = record
        require(len(out) == before + count, "source count")
    return out


def setup():
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE","0")
    if sys.platform.startswith("linux"):
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(41,1,0,0,0)!=0:  # PR_SET_THP_DISABLE, this process and its descendants
            err=ctypes.get_errno()
            raise OSError(err,"PR_SET_THP_DISABLE: "+os.strerror(err))
    os.environ.update(PROTENIX_ROOT_DIR=str(RT), LAYERNORM_TYPE="torch",
                      PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    sys.dont_write_bytecode = True
    for d in (P3, P2, V1/"v1_core", LEGACY/"work_protenix_v2_rna_20261224",
              V1/"v2_clean/core", PHASE, HUB/"shared_code"):
        if str(d) not in sys.path:
            sys.path.append(str(d))
    sys.path.remove(str(P3))
    sys.path.insert(0, str(P3))

