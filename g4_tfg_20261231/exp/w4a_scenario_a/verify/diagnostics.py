"""Audit dynamic assignments on predicted geometry only, without any reference data."""
from pathlib import Path
from itertools import permutations
import csv,json,os,sys
import numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
here=Path(__file__).resolve().parent
wave=here.parent
partial='--partial' in sys.argv

def read(p):return json.loads(p.read_bytes())

def measured(out,label,S,c,h):
    with np.load(out/(label+'.npz'),allow_pickle=False) as r:
        atoms={(i,n):y for i,n,y in zip(r['token'],r['atom_name'],r['xyz'][0])}
    with np.load(out/(label+'_ions.npz'),allow_pickle=False) as k:
        ions=k['xyz'][0]
    o=np.array([atoms[i,'O6'] for i in S])
    delta=ions[:,None,:]-o[None,:,:]
    bonds=np.array([[atoms[S[a],u]-atoms[S[b],v] for u,v in [('N1','O6'),('N2','N7')]] for a,b in h['edges']])
    errors=[]
    for vec,key in [(delta,c['all_d']),(ions[0]-ions[1],c['kk']),(bonds,h['contacts'])]:
        diff=np.abs(np.linalg.norm(vec,axis=-1)-np.array(key,dtype=np.float32))
        assert np.max(diff)<1.e-5
        errors.append(float(np.max(diff)))
    return max(errors)

def stats(u,arm,stage,d):
    n=len(u['S'])
    c,h=d['coord'],d['hog']
    assert c['candidates']==(2 if n==8 else 34650)
    assert h['candidates']==(1260 if n==8 else 1247400)
    for record in [c,h]:
        assert 1<=record['ties']<=record['candidates']
        assert (record['gap']==0)==(record['ties']>1)
    a=np.array(c['all_d'],dtype=np.float32)
    assert a.shape==(2,n)
    hit=(a>=np.float32(2.5))&(a<=np.float32(3.2))
    sel=np.zeros_like(hit)
    ids=range(2) if n==12 else [c['ion']]
    for ion,row in zip(ids,c['indices']):sel[ion,row]=True
    assert sel.sum()==(16 if n==12 else 8)
    assert np.array_equal(a[sel],np.array(c['contacts'],dtype=np.float32).flatten())
    assert (hit&sel).sum()==c['in_window'] and (hit&sel).any(0).sum()==c['assigned_covered']
    assert hit.sum()==c['all_hits'] and hit.any(0).sum()==c['all_covered']
    groups=c['groups']
    rings=h['rings']
    assert sorted(i for r in rings for i in r)==list(range(n)) and all(len(r)==4 for r in rings)
    assert h['edges']==[[a,b] for r in rings for a,b in zip(r,r[1:]+r[:1])]
    if n==12:
        assert sel.all(0).sum()==4 and sel.any(0).all()
        assert groups==[np.flatnonzero(arr).tolist() for arr in [sel.all(0),sel[0]&~sel[1],sel[1]&~sel[0]]]
        assert d['groups_matched']==sum(sorted(q) in groups for q in rings)
        assert d['best_intersection']==max(sum(len(set(g)&set(q)) for g,q in zip(p,rings)) for p in permutations(groups))
    else:
        assert not groups and d['groups_matched'] is None and d['best_intersection'] is None
    hd=np.array(h['contacts'],dtype=np.float32)
    ok=(hd>=np.float32(2.5))&(hd<=np.float32(3.3))
    assert ok.sum()==h['in_window'] and ok.all(-1).sum()==h['both']
    return dict(uid=u['uid'],name=u['id'],n=n,arm=arm,stage=stage,active_hog=d.get('hog_active'),
        kk=c['kk'],coord_id=c['best_idx'],ion=c['ion'],coord_ties=c['ties'],coord_gap=c['gap'],
        coord_changed=c.get('changed'),hits=c['in_window'],covered=c['assigned_covered'],
        all_hits=c['all_hits'],all_covered=c['all_covered'],hog_id=h['best_idx'],hog_ties=h['ties'],
        hog_gap=h['gap'],hog_changed=h.get('changed'),hog_hits=h['in_window'],hog_double=h['both'],
        groups_matched=d['groups_matched'],best_intersection=d['best_intersection'])

def summarize(rows):
    for arm in ['C','T']:
        for n in [8,12]:
            pool=[r for r in rows if r['arm']==arm and r['n']==n]
            steps=[r for r in pool if type(r['stage']) is int]
            p=[r for r in pool if r['stage']=='polished']
            if not p:continue
            print(arm,n,len(p),'endpoints',len(steps),'steps')
            for ch in ['coord','hog']:
                print(ch,'ties',sum(r[ch+'_ties']>1 for r in steps),'changed',
                      sum(r[ch+'_changed'] is True for r in steps),'of',len(steps)-len(p))
            print('polished assigned hits',sum(r['hits'] for r in p),'of',len(p)*(8 if n==8 else 16),
                  'H-bond windows',sum(r['hog_hits'] for r in p),'of',2*n*len(p))
            if n==12:
                print('all groups matched',sum(r['groups_matched']==3 for r in steps),'steps',
                    sum(r['groups_matched']==3 for r in p),'polished')
def main():
    rows=[]
    err=[]
    for u in read(wave/'unique_sets.json')['entries']:
        for arm in ('C','T'):
            out=wave/'results'/u['id']/str(u['seed'])/u['uid']/arm
            if partial and not (out/'SHA256SUMS').exists():continue
            trajectory=read(out/'forces.json')
            assert len(trajectory)==66
            for i,d in enumerate(trajectory):
                row=stats(u,arm,94+i,d)
                for ch in ('coord','hog'):
                    assert row[ch+'_changed']==(None if i==0 else trajectory[i-1][ch]['best_idx']!=d[ch]['best_idx'])
                rows.append(row)
            endpoints=read(out/'diagnostics.json')
            for label in ('raw','polished'):
                d=endpoints[label]
                rows.append(stats(u,arm,label,d))
                err.append(measured(out,label,u['S'],d['coord'],d['hog']))
    print('Rows',len(rows),'endpoints',len(err),'max distance CPU/GPU difference',max(err,default=None))
    summarize(rows)
    if not partial:
        assert len(rows)==3400 and len(err)==100
        with (here/'diagnostics.tsv').open('x') as f:
            t=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
            t.writeheader()
            t.writerows(rows)
if __name__=='__main__':main()
