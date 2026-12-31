"""Wave 5A immutable pool builder. CPU only. Five data files, no structure inputs."""
import csv
import encodings.cp437
import hashlib
import io
from itertools import permutations,product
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
W4 = TEAM/'exp/w4a_scenario_a'
SET = W4/'inputs_rfm/rfm_sets_locked.json'
LAYERS = W4/'inputs_a1/m.json'
SEQ = TEAM/'audits/b03_panel_audit/runlist_Post21.tsv'
ROUTES = RF/'routes.tsv'
CWH = RF/'cwh.npz'
PINS = {
    SET:'86ad7f6a07104954425b9da0a229c62dd88604b3572f05dab94ed5f29b2b6c08',
    LAYERS:'3c91786664175bd1cb2704f604775f3a264ecff39116108b31816a892f09c929',
    SEQ:'36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343',
    ROUTES:'c8ccb3b1b219342890c03ce51cc7a88c624209e98d17ab53778721d0b471521e',
    CWH:'a9fabe3217275578bf51bbe77d58eaf09d1d094c990b72c32fc8bacad4254aa7',
}
OUTPUTS = tuple(WAVE/name for name in ('candidates_P6.json','candidates_P6plus2.json',
                                      'cwh_scores.json','rfm2d_only_prelocked.json'))
AUDIT = HERE/'pool_access.json'
SEAL = WAVE/'inputs.sha256'
READS = []
WRITES = []
MEMBERS = []
TINY = np.finfo(np.float32).tiny
ORDERS = tuple(permutations((1,2,3)))
BITS = tuple(product((0,1),repeat=3))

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
            assert path in (*OUTPUTS,AUDIT,SEAL) and flags & os.O_EXCL,args
            WRITES.append(relative(path))
        print('AUDIT',mode,relative(path),flush=True)
    elif event in ('os.mkdir','os.listdir','os.scandir','os.system','os.rename','os.remove',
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

def directed_score(h,rings):
    """One ordered scalar FP32 addition per directed edge, including ring closure."""
    total = np.float32(0)
    for layer in rings:
        for i,j in zip(layer,layer[1:]+layer[:1]):
            total = np.float32(total + np.log(np.maximum(h[i,j],TINY)))
    assert total.dtype==np.float32 and np.isfinite(total)
    return float(total)

def enumerate_all(s,m,h):
    assert len(s)==4*m and s==sorted(set(s))
    groups = [s[a*m:(a+1)*m] for a in range(4)]
    by_bits = []
    for bits in BITS:
        columns = [v[::-1] if bit else v for bit,v in zip((0,*bits),groups)]
        graphs = []
        for ordinal,order in enumerate(ORDERS,1):
            rings = [[columns[a][k] for a in (0,*order)] for k in range(m)]
            graphs.append((directed_score(h,rings),bits,ordinal,rings))
        by_bits.append(graphs)
    return by_bits

def select(s,m,h):
    by_bits = enumerate_all(s,m,h)
    key = lambda r:(-r[0],r[1],r[2])
    other = sorted((min(layer,key=key) for layer in by_bits[1:]),key=key)
    chosen = by_bits[0]+other[:2]
    slots = [dict(slot=i,rings=r[3]) for i,r in enumerate(chosen,1)]
    scores = {str(i):r[0] for i,r in enumerate(chosen,1)}
    best = {pool:min(range(1,n+1),key=lambda i:(-scores[str(i)],i))
            for pool,n in [('P6',6),('P6plus2',8)]}
    # Independently recover bits and ring order from each command.
    checks = []
    for rec in slots:
        rings = rec['rings']
        assert sorted(i for layer in rings for i in layer)==s
        lookup = {i:divmod(k,m) for k,i in enumerate(s)}
        order = tuple(lookup[i][0] for i in rings[0])
        assert order[0]==0 and sorted(order)==list(range(4))
        bits = tuple(lookup[rings[0][order.index(a)]][1]//(m-1) for a in (1,2,3))
        for level,layer in enumerate(rings):
            for a,i in zip(order,layer):
                assert lookup[i]==(a,m-1-level if (0,*bits)[a] else level)
        checks.append((bits,ORDERS.index(order[1:])+1))
    assert checks[:6]==[((0,0,0),i) for i in range(1,7)]
    assert len({bits for bits,i in checks})==3
    assert len({tuple(tuple(q) for q in rings) for group in by_bits for _,_,_,rings in group})==48
    assert [v[0] for v in other]==sorted((max(v[0] for v in g) for g in by_bits[1:]),reverse=True)
    assert checks[6:]==[(bits,i) for _,bits,i,_ in other[:2]]
    assert all(float(np.float32(v))==v for v in scores.values())
    assert best['P6plus2']==best['P6'] or best['P6plus2']==7
    return slots,scores,best,checks[6:]

def build():
    rfm = json.loads(locked(SET))['targets']
    obj = json.loads(locked(LAYERS))
    layers = obj.get('targets',obj.get('m',obj))
    seqs = records(SEQ)
    routes = records(ROUTES)
    assert len(seqs)==len(rfm)==12 and {r['id'] for r in seqs}==rfm.keys()
    p6,expanded,scores,top,extras = {},{},{},{},{}
    with zipfile.ZipFile(io.BytesIO(locked(CWH))) as archive:
        for row in seqs:
            name,seq = row['id'],row['sequence']
            route, = [r for r in routes if r['id']==name]
            assert row['sha256']==route['chain_sha256']==sha(seq.encode())
            m = layers[name]
            if isinstance(m,dict):
                m = m['m']
            assert type(m) is int and m in (2,3)
            fold = route['teacher']
            entry = rfm[name]
            if name=='8FYH':
                assert not fold and route['route']=='no_fold' and entry['status']=='no_fold'
                slots,scores[name],top[name] = [],{},dict(P6=0,P6plus2=0)
            else:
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
                s = entry['Top'+str(4*m)]
                assert all(type(i) is int and 0<=i<len(seq) and seq[i]=='G' for i in s)
                slots,scores[name],top[name],extras[name] = select(s,m,h.astype(np.float32))
            p6[name] = dict(m=m,slots=slots[:6])
            expanded[name] = dict(m=m,slots=slots)
    assert len(MEMBERS)==11 and sorted(READS)==sorted(map(relative,PINS))
    return [dict(targets=t) for t in (p6,expanded,scores,top)],extras

def audit_serialized(payloads):
    p6,p8,scores,top = [json.loads(blob)['targets'] for blob in payloads]
    assert len(p6)==12 and p6.keys()==p8.keys()==scores.keys()==top.keys()
    assert sum(len(v['slots']) for v in p6.values())==66
    assert sum(len(v['slots']) for v in p8.values())==88
    for name,cmd in p8.items():
        n = 0 if name=='8FYH' else 8
        assert p6[name]==dict(m=cmd['m'],slots=cmd['slots'][:6])
        assert [r['slot'] for r in cmd['slots']]==list(range(1,n+1))
        assert all(set(r)=={'slot','rings'} for r in cmd['slots'])
        assert set(scores[name])=={str(i) for i in range(1,n+1)}
        for pool,k in [('P6',6),('P6plus2',8)]:
            v = [scores[name][str(i)] for i in range(1,min(n,k)+1)]
            assert top[name][pool]==(v.index(max(v))+1 if v else 0)

def main():
    assert not any(p.exists() or p.is_symlink() for p in (*OUTPUTS,AUDIT,SEAL))
    dummy = io.BytesIO()
    np.lib.format.write_array(dummy,np.zeros(1,dtype=np.float32),allow_pickle=False)
    dummy.seek(0)
    np.lib.format.read_array(dummy,allow_pickle=False)
    sys.addaudithook(guard)
    for m in (2,3):
        _,_,best,ext = select(list(range(4*m)),m,np.zeros((4*m,4*m),dtype=np.float32))
        assert best==dict(P6=1,P6plus2=1) and ext==[((0,0,1),1),((0,1,0),1)]
    docs,extras = build()
    payloads = [serialize(v) for v in docs]
    audit_serialized(payloads)
    file_hashes = {path.name:sha(blob) for path,blob in zip(OUTPUTS,payloads)}
    audit = serialize(dict(read_manifest={relative(k):v for k,v in PINS.items()},
                           read_events=READS,unpacked_members=MEMBERS,
                           permitted_writes=list(map(relative,(AUDIT,*OUTPUTS,SEAL))),
                           precision='float32',cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                           extra_slots_bits_BCD_and_order_ordinal=extras,output_hashes=file_hashes,
                           order='ascending A, BCD bits 0 ascending 1 descending, directed edge i to j',
                           status='PASS',P6=66,P6plus2=88))
    print('AUDIT PASS',write_once(AUDIT,audit),flush=True)
    for path,blob in zip(OUTPUTS,payloads):
        assert write_once(path,blob)==file_hashes[path.name]
    manifest = ''.join(f'{h}  {name}\n' for name,h in file_hashes.items()).encode()
    seal_hash = write_once(SEAL,manifest)
    assert WRITES==list(map(relative,(AUDIT,*OUTPUTS,SEAL)))
    print(manifest.decode(),end='')
    print(seal_hash,' inputs.sha256',flush=True)

if __name__=='__main__':
    main()
