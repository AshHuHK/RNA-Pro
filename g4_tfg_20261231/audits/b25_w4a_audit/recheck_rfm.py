"""Label-free reproduction of FP32 degree and Slot1, no evaluation imports."""
from pathlib import Path
from hashlib import sha256
import numpy as np,csv,json,os
D=Path(__file__).resolve().parent;T=D.parents[1];R=T.parent;A=T/'exp/w4a_scenario_a'
P=A/'inputs_rfm'
data=[T/'audits/b03_panel_audit/runlist_Post21.tsv',R/'work_rfmcofold_v4_g4_20261230/results/routes.tsv',T/'audits/b15_w1c_audit/oof_candidates.json',R/'work_rfmcofold_v4_g4_20261230/results/cwh.npz']
def sha(f):return sha256(f.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def tsv(f):
    with f.open() as h:return {r['id']:r for r in csv.DictReader(h,delimiter='\t')}
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
record=read(P/'access_audit.json')
assert record['read_events']==[str(x.relative_to(R)) for x in data] and record['cuda_visible_devices']==''
assert record['read_manifest']=={str(x.relative_to(R)):sha(x) for x in data}
assert list(map(sha,data))==['36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343','c8ccb3b1b219342890c03ce51cc7a88c624209e98d17ab53778721d0b471521e','0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a','a9fabe3217275578bf51bbe77d58eaf09d1d094c990b72c32fc8bacad4254aa7']
seq,routes,prior=tsv(data[0]),tsv(data[1]),read(data[2])
assert sha(P/'rfm_sets_locked.json')=='86ad7f6a07104954425b9da0a229c62dd88604b3572f05dab94ed5f29b2b6c08'
lock=read(P/'rfm_sets_locked.json')['targets']
assert len(lock)==12 and lock.keys()==seq.keys()==prior.keys()
members=[]
with np.load(data[3],allow_pickle=False) as archive:
    for k,row in seq.items():
        r=routes[k];s=row['sequence'];z=lock[k];t=r['teacher']
        assert sha256(s.encode()).hexdigest()==r['chain_sha256']==row['sha256'] and s==prior[k]['seq']
        if k=='8FYH':
            assert not t and r['route']==z['status']=='no_fold' and not any(z[x] for x in ('Slot1','Top8','Top12'));continue
        assert t in ('fold1','fold2','fold3') and r['exact']==r['same_pdb']=='False' and r['route']=='ok'
        key=t+'_'+k;members.append(key+'.npy')
        assert z['key']==prior[k]['key']==key and z['fold']==t
        h=archive[key]
        assert h.shape==(len(s),len(s)) and sha256(h.tobytes()).hexdigest()==z['cwh_sha']==prior[k]['cwh_sha']
        g=np.flatnonzero(np.array(list(s))=='G');h=h[np.ix_(g,g)]
        v=h.astype('f4');np.fill_diagonal(v,0)
        degree=(v+v.T).cumsum(axis=1,dtype='f4')[:,-1]
        assert {str(i):float(x) for i,x in zip(g,degree)}==z['scores']
        rank=g[np.lexsort((g,-degree))].tolist()
        for size in (8,12):
            field='Top'+str(size)
            assert sorted(rank[:size])==z[field]
            b=z['boundaries'][field];last=rank[size-1];outside=rank[size] if len(rank)>size else None
            gap=None if outside is None else float(np.float32(z['scores'][str(last)])-np.float32(z['scores'][str(outside)]))
            assert b==dict(last_in=last,first_out=outside,gap=gap,tied=gap==0 if gap!=None else None)
        assert z['ties']==[dict(indices=[i for i in rank if z['scores'][str(i)]==v],score=v) for v in sorted(set(z['scores'].values()),reverse=True) if list(z['scores'].values()).count(v)>1]
        u=h.astype('f8');np.fill_diagonal(u,0.)
        slot=sorted(g[np.argsort(-np.sqrt(u.max(0)*u.max(1)),kind='stable')[:8]].tolist())
        assert slot==prior[k]['candidates'][0]['core']==z['Slot1']
        print(k,key,len(g),z['Slot1']==z['Top8'],z['boundaries']['Top8']['gap'],z['boundaries']['Top12']['gap'])
assert members==record['unpacked_members'] and len(members)==11
print('Verified 4 external reads, 11 degree vectors, 22 cutoffs, 11 Slot1 sets, 8FYH abstention')
