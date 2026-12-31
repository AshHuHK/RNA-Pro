"""One-shot Wave 2A selector. Only polished K2 scores and safety can decide a rank.

All paths in selections_locked.json are relative to the channel root. Slot 0 is
the matched no-force control. A null choice is a failed rule, never a fallback.
Coordinates are represented by manifest digests only. Their contents and all
raw confidence files remain outside this selector.
"""
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
WAVE = Path(__file__).resolve().parents[1]
TEAM = WAVE.parents[1]
CANDIDATES = TEAM/'audits/b15_w1c_audit/oof_candidates.json'
RUNLIST = TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
OOF_SHA = '0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
RUN_SHA = '36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'
SEED = 20261231
ARTIFACT = 'selections_locked.json'
RULES = ('R0_Slot1','R1_Conf3D','R2_Conf3D_WithF')
COORDS = ('raw.npz','raw_ions.npz','polished.npz','polished_ions.npz')
GATES = ('all_clash_lt15','all_clash_lt20','o3p_gt2','o3p_lt13','o3p_missing',
         'c1_chirality_nonpos','ccd_bond_outliers')
HEX = re.compile('[0-9a-f]{64}')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(blob):
    return sha256(blob).hexdigest()

def read(path):
    require(path.resolve()==path, f'Unexpected alias {path}')
    return path.read_bytes()

def checked(path, expected):
    blob = read(path)
    require(digest(blob)==expected, f'Checksum mismatch {path}')
    return blob

def unique(items):
    out = {}
    for key,value in items:
        require(key not in out, f'Duplicate JSON key {key}')
        out[key] = value
    return out

def decode(blob):
    return json.loads(blob,object_pairs_hook=unique)

def registry():
    data = decode(checked(CANDIDATES,OOF_SHA))
    run = checked(RUNLIST,RUN_SHA).decode()
    rows = list(csv.DictReader(io.StringIO(run),delimiter='\t'))
    require(len(rows)==len(data)==12 and {r['id'] for r in rows}==data.keys(), 'Panel mismatch')
    slots = {}
    for r in rows:
        name,seq = r['id'],r['sequence']
        entry = data[name]
        require(entry['seq']==seq and digest(seq.encode())==r['sha256'], f'Sequence mismatch {name}')
        ids = [v['slot'] for v in entry['candidates']]
        require(all(type(i) is int for i in ids) and ids==list(range(1,len(ids)+1)), f'Bad slots {name}')
        if name=='8FYH':
            require(not ids and entry['status']=='no_fold' and entry['fold'] is None,'Bad no-fold control')
        else:
            require(1<=len(ids)<=5 and entry['status']=='ok' and entry['fold'],f'Missing fold {name}')
        slots[name] = ids
    require(sum(map(len,slots.values()))==44,'Incomplete candidate panel')
    return slots

def parse_manifest(blob):
    require(blob.endswith(b'\n'), 'Incomplete manifest')
    files = {}
    for line in blob.decode().splitlines():
        h,filename = line.split('  ',1)
        require(HEX.fullmatch(h) and filename not in files and
                re.fullmatch('[a-zA-Z0-9_]+[.](json|npz)',filename),'Malformed or duplicate manifest entry')
        files[filename] = h
    require(set(COORDS)|{'meta.json','polished_conf.json'} <= files.keys(), 'Incomplete sealed K2 sample')
    return files

def record(name,slot):
    if slot==0:
        directory = TEAM/'exp/w1b_g4_v2/results'/name/str(SEED)/'K2_NoForceV2_a00'
    else:
        directory = WAVE/'oof'/name/str(SEED)/f'slot{slot}'
    manifest = read(directory/'SHA256SUMS')
    files = parse_manifest(manifest)
    m = decode(checked(directory/'meta.json',files['meta.json']))
    conf = decode(checked(directory/'polished_conf.json',files['polished_conf.json']))
    require(read(directory/'SHA256SUMS')==manifest,f'Manifest changed {directory}')
    expected = 'CoordTwoStage' if slot else 'NoForceV2'
    require((m['name'],m['seed'],m['entity'],m['arm'])==(name,SEED,'K2',expected),
            f'Wrong sample {directory}')
    if slot:
        require(type(m['slot']) is int and m['slot']==slot and m['oof_sha']==OOF_SHA,
                f'Wrong slot or OOF input {directory}')
    tape = m['tape_sha']
    require(isinstance(tape,str) and HEX.fullmatch(tape),f'Missing tape identity {directory}')
    ok = m['polished']
    gates = {k:ok[k] for k in GATES}
    require(all(type(n) is int and n>=0 for n in gates.values()),f'Bad safety counts {directory}')
    safe = ok['all_safety_ok']
    require(type(safe) is bool and safe==(not any(gates.values())),f'Inconsistent seven gates {directory}')
    score = conf['ranking_score']
    require(type(score) in (float,int) and math.isfinite(score),f'Invalid ranking score {directory}')
    return dict(slot=slot,directory=directory.relative_to(TEAM).as_posix(),tape_sha=tape,
                ranking_score=score,eligible=safe,gates=gates,manifest_sha256=digest(manifest),
                meta_sha256=files['meta.json'],polished_conf_sha256=files['polished_conf.json'],
                coord_sha256={k:files[k] for k in COORDS})

def choose(name,records):
    """The selected index applies to both endpoints. No raw score enters here."""
    ids = [r['slot'] for r in records]
    require(ids==list(range(len(ids))) and bool(ids),f'Noncontiguous slots {name}')
    require((len(ids)==1)==(name=='8FYH'),f'Unexpected missing slots {name}')
    require(len({r['tape_sha'] for r in records})==1,f'Unpaired tapes {name}')
    eligible = [r for r in records if r['eligible']]
    def best(rows):
        if not rows:
            return None
        return min(rows,key=lambda r:(-r['ranking_score'],r['slot']))['slot']
    r0 = 0 if name=='8FYH' else 1
    r1 = best(eligible if name=='8FYH' else [r for r in eligible if r['slot']>0])
    r2 = best(eligible)
    chosen = dict(zip(RULES,(r0,r1,r2)))
    failures = {rule:'no_eligible_polished_K2' for rule,v in chosen.items() if v is None}
    return dict(selected=chosen,failures=failures,slots=records)

def build():
    targets = {}
    for name,slots in registry().items():
        targets[name] = choose(name,[record(name,i) for i in [0,*slots]])
    return dict(seed=SEED,entity='K2',oof_sha=OOF_SHA,runlist_sha=RUN_SHA,
                selection_endpoint='polished',raw_slot='same_as_polished',
                control_slot=0,no_fold='8FYH',targets=targets)

def publish(result):
    """Stage both files, then commit with a single same-filesystem directory rename.

    A published directory is nonempty. POSIX rename refuses to replace it even
    if two independent selectors finish at the same time.
    """
    destination = WAVE/'selection'
    if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
        raise FileExistsError(f'Selection directory already populated {destination}')
    payload = (json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    checksum = f'{digest(payload)}  {ARTIFACT}\n'.encode()
    with tempfile.TemporaryDirectory(prefix='.selection.',dir=WAVE) as tmp:
        stage = Path(tmp)
        for filename,blob in ((ARTIFACT,payload),('SHA256SUMS',checksum)):
            with (stage/filename).open('xb') as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
        stage.rename(destination)
    return digest(payload)

def main():
    result = build()
    checksum = publish(result)
    print(ARTIFACT,checksum,flush=True)
    failed = False
    for rule in RULES:
        fields = []
        for name,row in result['targets'].items():
            s = row['selected'][rule]
            if s is None:
                failed = True
                print('ALERT',rule,name,row['failures'][rule],file=sys.stderr)
            fields.append(f'{name}='+('FAIL' if s is None else 'F' if s==0 else str(s)))
        print(rule,*fields,flush=True)
    return 2 if failed else 0

if __name__=='__main__':
    sys.exit(main())
