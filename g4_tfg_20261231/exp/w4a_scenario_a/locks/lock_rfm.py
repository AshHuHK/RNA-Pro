"""Wave 4A process 1. Rank all Gs before any layer-count information exists here."""
import csv
import encodings.cp437
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not sys.dont_write_bytecode:
    raise RuntimeError('Requires CPU-only python -B with assertions enabled')
import numpy as np

HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
TEAM = WAVE.parents[1]
BASE = TEAM.parent
RF = BASE/'work_rfmcofold_v4_g4_20261230/results'
SEQ = TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
OOF = TEAM/'audits/b15_w1c_audit/oof_candidates.json'
ROUTES = RF/'routes.tsv'
CWH = RF/'cwh.npz'
OUT = WAVE/'inputs_rfm'
RFM = OUT/'rfm_sets_locked.json'
AUDIT = OUT/'access_audit.json'
SEAL = OUT/'SHA256SUMS'
PINS = {
    SEQ:'36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343',
    ROUTES:'c8ccb3b1b219342890c03ce51cc7a88c624209e98d17ab53778721d0b471521e',
    CWH:'a9fabe3217275578bf51bbe77d58eaf09d1d094c990b72c32fc8bacad4254aa7',
    OOF:'0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a',
}
READS = []
WRITES = []
MEMBERS = []

def relative(p):
    return p.relative_to(BASE).as_posix()

def guard(event,args):
    if event=='open':
        name,mode,flags = args
        assert isinstance(name,str) and mode in ('r','x'),args
        path = Path(name)
        if mode=='r':
            assert path in PINS and not flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT),args
            READS.append(relative(path))
        else:
            assert path in (RFM,AUDIT,SEAL) and flags & os.O_EXCL,args
            WRITES.append(relative(path))
        print('AUDIT',mode,relative(path),flush=True)
    elif event=='os.mkdir':
        assert Path(args[0])==OUT,args
    elif event in ('os.listdir','os.scandir','os.system','os.rename','os.remove',
                   'os.rmdir','subprocess.Popen','socket.connect'):
        raise PermissionError(event)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def locked(path):
    assert path.resolve()==path
    blob = path.read_bytes()
    assert sha(blob)==PINS[path],path
    return blob

def records(path):
    return list(csv.DictReader(io.StringIO(locked(path).decode()),delimiter='\t'))

def serialize(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()

def write_once(path,blob):
    with path.open('xb') as fp:
        fp.write(blob)
        fp.flush()
        os.fsync(fp.fileno())
    return sha(blob)

def degree(h,g):
    """Fixed ascending j order. Both the pair sum and each accumulation are FP32."""
    h = np.asarray(h,dtype=np.float32)
    scores = {}
    for i in g:
        total = np.float32(0)
        for j in g:
            if i!=j:
                total = np.float32(total+np.float32(h[i,j]+h[j,i]))
        scores[i] = total
    return scores

def summarize(h,g):
    score = degree(h,g)
    rank = sorted(g,key=lambda i:(-score[i],i))
    groups = {}
    for i in rank:
        groups.setdefault(float(score[i]),[]).append(i)
    ties = [dict(score=v,indices=ii) for v,ii in groups.items() if len(ii)>1]
    bounds = {}
    for k in (8,12):
        last = rank[k-1]
        first = rank[k] if len(rank)>k else None
        gap = float(np.float32(score[last]-score[first])) if first is not None else None
        assert gap is None or gap>=0
        bounds[f'Top{k}'] = dict(last_in=last,first_out=first,gap=gap,
                                 tied=gap==0.0 if gap is not None else None)
    return dict(Top8=sorted(rank[:8]),Top12=sorted(rank[:12]),
                scores={str(i):float(score[i]) for i in g},boundaries=bounds,ties=ties)

def build():
    seqs = records(SEQ)
    routes = records(ROUTES)
    proposals = json.loads(locked(OOF))
    assert len(seqs)==len(proposals)==12
    assert {r['id'] for r in seqs}==proposals.keys()
    output = {}
    # Verify the entire container before unpacking exactly one routed member
    # per covered target. Matrix values remain in this process.
    with zipfile.ZipFile(io.BytesIO(locked(CWH))) as archive:
        for row in seqs:
            name,seq = row['id'],row['sequence']
            route, = [r for r in routes if r['id']==name]
            assert row['sha256']==route['chain_sha256']==sha(seq.encode())
            g = [i for i,v in enumerate(seq) if v=='G']
            assert len(g)>=12
            fold = route['teacher']
            entry = proposals[name]
            if name=='8FYH':
                assert not fold and route['route']=='no_fold' and entry['status']=='no_fold'
                output[name] = dict(status='no_fold',fold=None,key=None,Top8=None,Top12=None,
                                    Slot1=None,scores=None,boundaries=None,ties=None)
                continue
            assert fold in ('fold1','fold2','fold3') and route['route']=='ok'
            assert route['same_pdb']==route['exact']=='False'
            key = fold+'_'+name
            assert entry['key']==key and entry['fold']==fold
            member = key+'.npy'
            assert member not in MEMBERS
            MEMBERS.append(member)
            print('AUDIT member',member,flush=True)
            h = np.lib.format.read_array(io.BytesIO(archive.read(member)),allow_pickle=False)
            assert h.shape==(len(seq),len(seq)) and np.isfinite(h).all()
            assert 0<=h.min()<=h.max()<=1 and sha(h.tobytes())==entry['cwh_sha']
            first = entry['candidates'][0]
            assert first['slot']==1
            slot = first['core']
            assert len(slot)==8 and all(type(i) is int for i in slot)
            assert slot==sorted(set(slot)) and set(slot)<=set(g)
            output[name] = dict(status='ok',fold=fold,key=key,cwh_sha=entry['cwh_sha'],
                                Slot1=slot,**summarize(h,g))
    assert len(MEMBERS)==11
    assert sorted(READS)==sorted(map(relative,PINS))
    return dict(index_base=0,order='descending FP32 bidirectional G degree, then ascending sequence index',
                targets=output)

def main():
    assert OUT.resolve()==OUT and not any(p.exists() or p.is_symlink() for p in (RFM,AUDIT,SEAL))
    # Resolve NumPy format helpers on synthetic bytes before installing the
    # application-data guard. No input file is opened during this preparation.
    dummy = io.BytesIO()
    np.lib.format.write_array(dummy,np.zeros(1,dtype=np.float32),allow_pickle=False)
    dummy.seek(0)
    np.lib.format.read_array(dummy,allow_pickle=False)
    sys.addaudithook(guard)
    payload = serialize(build())
    audit = serialize(dict(read_manifest={relative(k):v for k,v in PINS.items()},
                           read_events=READS,unpacked_members=MEMBERS,
                           permitted_writes=list(map(relative,(RFM,AUDIT,SEAL))),
                           precision='float32',cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
    OUT.mkdir(exist_ok=True)
    data_hash = write_once(RFM,payload)
    audit_hash = write_once(AUDIT,audit)
    manifest = f'{data_hash}  {RFM.name}\n{audit_hash}  {AUDIT.name}\n'.encode()
    seal_hash = write_once(SEAL,manifest)
    assert WRITES==list(map(relative,(RFM,AUDIT,SEAL)))
    print(manifest.decode(),end='')
    print(seal_hash,' SHA256SUMS',flush=True)

if __name__=='__main__':
    main()
