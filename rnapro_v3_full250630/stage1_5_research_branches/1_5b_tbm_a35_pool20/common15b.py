"""Pinned read-only sources, wave-local outputs and A35 compact ABI."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path('/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229')
WAVE = ROOT / 'nodeC_wave1'
HERE = WAVE / 'c_w1_2_15b_a35_pool20'
STAGE = ROOT / 'nodeC_stage0/perchain_rna_tbm_v2'
OLD = STAGE / 'frozen_rule_control'
PROD = ROOT / 'phase0_full250630'
HIST = Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh')
WORK = HIST / 'group_sync_20261218/work_codex2'
FZ = WORK / 'phase0_348/freeze01'
V = WORK / 'phase0_364'
Z = WORK / 'phase0_362/freeze02_3500'
P3 = Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
V2 = HIST / 'work_protenix_v1_0630_20261226/v2_clean/core'
ADAPTER = HIST / 'work_tbm_p0_search3d_v2_20261229/codex2_gpu1_audit_and_h800/h800_tbm_adapter'
DATA = Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
POOL = HERE / 'pool'
SEED = 20261230

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

require(__debug__ and Path(__file__).resolve().parent == HERE and HERE.resolve() == HERE, 'wrong runtime or work tree')
if sys.path[0] != str(P3):
    sys.path.insert(0, str(P3))
sys.dont_write_bytecode = True

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        fn = os.fsdecode(args[0])
        name = fn.lower().replace('_','').replace('-','').replace(' ','')
        if any(t in name for t in ('d2025h2','e2026/','e=2026','sealed71','lockbox','mcblindtest','rfam15.1',
                                   'sharc','tbseq','bannedtemplatepdbs','banfuture250630')):
            raise PermissionError('excluded source')
        if args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND):
            if fn != '/dev/null' and not Path(fn).resolve().is_relative_to(HERE):
                raise PermissionError('output outside member work directory: ' + fn)
sys.addaudithook(guard)
import numpy as np

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(path, expected):
    require(digest(path) == expected, f'hash mismatch {path}')
    return path

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)

def canon(obj):
    return json.dumps(obj, separators=(',', ':'), sort_keys=True, allow_nan=False)

def write(path, data):
    require(path.resolve().is_relative_to(HERE), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    with tmp.open('xb') as f:
        f.write(data if isinstance(data,bytes) else data.encode())
    tmp.replace(path)

def emit(path, obj):
    write(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')

def dump(path, data):
    write(path, ''.join(canon(o)+'\n' for o in data))

def seal(path):
    files = sorted(p for p in path.rglob('*') if p.is_file() and p != path/'SHA256SUMS')
    require(files and all(p.resolve() == p for p in files), path)
    write(path/'SHA256SUMS', ''.join(f'{digest(p)}  {p.relative_to(path)}\n' for p in files))
    return digest(path/'SHA256SUMS')

def cpu_only():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('PYTHONHASHSEED')=='0','CPU isolation')

def load_v2():
    check(V2/'v2_bridge.py','59178ab9411d9820bd9f83135b7c00941bf94b1460b8bcadbce4c99dad4e5226')
    sys.path.insert(1, str(V2))
    import v2_bridge
    require(Path(v2_bridge.__file__).resolve()==V2/'v2_bridge.py','unexpected bridge')
    return v2_bridge

def payload(base, meta):
    key = meta['key']
    require(key==f"{meta['pdb']}_a{meta['aid']}_{meta['seq_sha256'][:16]}",'chain binding')
    name = f'npz/{key[:2]}/{key}.npz'
    require(meta['relpath']==name and (base/name).resolve().is_relative_to(base.resolve()),'payload path')
    raw = (base/name).read_bytes()
    require(sha(raw)==meta['payload_sha256'], 'bad compact bytes '+key)
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
