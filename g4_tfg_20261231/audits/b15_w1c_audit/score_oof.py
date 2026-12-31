"""Only after the label-free process has exited and the candidate bytes are locked."""
from pathlib import Path
import os,sys,hashlib,math,csv,json,numpy as np
from itertools import combinations,permutations
from functools import lru_cache
D=Path(__file__).resolve().parent
T=D.parents[1];ROOT=T.parent
R=ROOT/'work_rfmcofold_v4_g4_20261230/results'
B=D.parent/'b03_panel_audit'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__
for line in (D/'oof_candidates.sha256').read_text().splitlines():
    h,name=line.split('  ',1);assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
assert hashlib.sha256((D/'oof_candidates.json').read_bytes()).hexdigest()=='0689b314e69a620cb1dcaa455fd60e8c701a003bd7eec430e229e1f50035486a'
sys.path.insert(0,str(B))
from census import load,tsv,table,sha
def canon(seq):
    q=tuple(seq)
    return min(q[j:]+q[:j] for j in range(4))
def keys(Q):
    directed=tuple(canon(q) for q in Q)
    return dict(members=sorted(sum(Q,[])),layers=sorted(tuple(sorted(q)) for q in Q),
                cycles=sorted(directed),path=min(directed,directed[::-1]))
def optimum(mat,core):
    # Independent recursion anchors the largest remaining index and retains only the optimal score.
    @lru_cache(None)
    def one(q):
        return max(sum(math.log(max(float(mat[i,j]),1e-30)) for i,j in zip(v,v[1:]+v[:1]))
                   for rest in permutations(q[1:]) for v in [(q[0],)+rest])
    @lru_cache(None)
    def f(sub):
        if not sub:return 0.
        return max(one(t+(sub[-1],))+f(tuple(i for i in sub[:-1] if i not in t)) for t in combinations(sub[:-1],3))
    return f(tuple(core))
def main():
    idx=load(B/'reference/index.json')
    panel={r['id']:r for r in tsv(B/'Post21.tsv')}
    ext={r['id']:json.loads(r['Q']) for r in tsv(B/'extended_reference.tsv')}
    candidates=load(D/'oof_candidates.json')
    assert set(panel)==set(candidates) and len(panel)==12
    results=[];status=[];examples=[]
    with np.load(R/'cwh.npz',allow_pickle=False) as z:
        for k,v in candidates.items():
            r=idx[k];s=v['seq']
            assert s==r['seq'] and r['panel']=='Post21' and '2021-09-30'<panel[k]['ordinal1']<='2025-06-30'
            assert (v['fold'] or '')==panel[k]['teacher'] and bool(v['fold'])==(panel[k]['oof']=='True')
            good=keys(r['rings0']);wide=keys(ext.get(k,r['rings0']))
            gold=set(tuple(sorted(p)) for p in r['cww0'])
            obs=set(r['FR3D_observed'])
            evaluations=[]
            for entry in v['candidates']:
                item=entry['candidate'];Q=item['rings']
                pred=keys(Q);g=[i for i,x in enumerate(s) if x=='G']
                u=z[v['key']]
                assert hashlib.sha256(u.tobytes()).hexdigest()==v['cwh_sha']
                # Verify maximal log probability with a separate exact enumeration over subsets.
                score=optimum(u,entry['core'])
                assert abs(score-item['sum_log_p'])<1e-10
                pairs=set(tuple(sorted(p)) for p in item['pairs'] if set(p)<=obs)
                f1=2*len(gold&pairs)/(len(gold)+len(pairs)) if len(gold)+len(pairs) else 1.
                out=dict(id=k,slot=entry['slot'],rule=item['rule'],n_layers=len(Q),ties=item['order_ties'],
                         logp=item['sum_log_p'],dp_diff=score-item['sum_log_p'],cww_f1=f1)
                out.update({t:int(pred[t]==a) for t,a in good.items()})
                out.update({'ext_'+t:int(pred[t]==a) for t,a in wide.items()})
                out.update(joint=int(out['path'] and f1>=.7),overlap_cycles=len(set(pred['cycles'])&set(good['cycles'])))
                evaluations.append(out)
                examples.append(dict(id=k,slot=entry['slot'],rule=item['rule'],fold=v['fold'],sequence=s,
                    target_Q=r['rings0'],candidate_Q=Q,canonical=item['pairs'],whole_path=out['path']))
            fields=['members','layers','cycles','path','joint','ext_members','ext_layers','ext_cycles','ext_path']
            row=dict(id=k,family=r['family'],clean18=int(r['clean18']),oof=int(bool(v['fold'])),fold=v['fold'],count=len(evaluations),
                     truth_layers=len(r['rings0']),ext_truth_layers=len(ext.get(k,r['rings0'])))
            for t in fields:
                ranks=[q['slot'] for q in evaluations if q[t]]
                row[t+'_first']=int(1 in ranks);row[t+'_any']=int(bool(ranks));row[t+'_slots']=ranks
            status.append(row);results+=evaluations
    groups={'oof11':[r for r in status if r['oof']],'clean18':[r for r in status if r['clean18']],'Post21_coverage':status}
    assert list(map(len,groups.values()))==[11,7,12]
    summary=[]
    for key,g in groups.items():
        m=dict(group=key,n=len(g),families=len({x['family'] for x in g}),offers=sum(r['count'] for r in g))
        for fld in fields:
            for suffix in ('first','any'):m[fld+'_'+suffix]=sum(r[fld+'_'+suffix] for r in g)
        summary.append(m)
    table(D/'oof_scores.tsv',results);table(D/'oof_targets.tsv',status);table(D/'oof_groups.tsv',summary)
    table(D/'oof_labels_separate.tsv',examples)
    print('CPU after lock',len(results),max(abs(r['dp_diff']) for r in results))
if __name__=='__main__':main()
