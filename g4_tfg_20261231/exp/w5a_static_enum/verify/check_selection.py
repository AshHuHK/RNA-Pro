"""Independent decisions from the sealed, unrounded features only. No reference or other arms."""
import hashlib,json,os
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
W=HERE.parent
D=W.parents[1]
OUT=W/'selection'
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def decide(rows,pre):
    slots=sorted(i for i,r in rows.items() if i and r['safe'])
    cmd=[i for i in slots if rows[i]['self_rings']]
    fallback=0 if rows[0]['safe'] else None
    allslots=([0] if fallback==0 else [])+slots
    def cmp(i):
        p=rows[i]
        return (-p['self_path'],-p['self_rings'],-p['self_edges'],-p['coord_contacts'],p['clashscore'],i)
    def hybrid(i):
        p=rows[i]
        return (-p['self_path'],-p['self_rings'],-p['sum_log_p'],p['clashscore'],i)
    def unmask(i):
        p=rows[i]
        return (-p['unmasked_path'],-p['unmasked_rings'],p['clashscore'],i)
    return dict(R_SelfCmd=min(cmd,key=cmp,default=fallback),
                R_SelfUnmasked_WithF=min(allslots,key=unmask) if any(rows[i]['unmasked_rings'] for i in allslots) else fallback,
                R_SelfPlusRFM=min(cmd,key=hybrid,default=fallback),
                R_Conf3D=min(slots,key=lambda i:(-rows[i]['ranking_score'],i),default=fallback),
                R_RFM2D_Only=pre if pre in slots else fallback,
                R_Slot1_ABCD=1 if 1 in slots else fallback)
def main():
    for line in (OUT/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert sha(OUT/f)==h
    access=load(OUT/'access.json')
    allowed={'checks.py','self_geom.py','rules.py','lock_selection.py','pre_gpu.sha256',
             'candidates_P6.json','candidates_P6plus2.json','cwh_scores.json','rfm2d_only_prelocked.json',
             'SHA256SUMS','inputs.sha256','prelaunch.sha256','verified.json','meta.json',
             'polished_conf.json','polished.npz','polished_ions.npz','runlist_Post21.tsv',
             'reduce','probe','reduce_wwPDB_het_dict.txt'}
    for k,h in access.items():
        assert Path(k).name in allowed and sha(D/k)==h,k
    for end in ('/polished.npz','/polished_ions.npz','/polished_conf.json','/meta.json'):
        assert sum(k.endswith(end) for k in access)==100
    pre=load(W/'rfm2d_only_prelocked.json')['targets']
    scores=load(W/'cwh_scores.json')['targets']
    doc=load(OUT/'selections_locked.json')
    assert doc['primary']==['P6','R_SelfCmd'] and doc['seed']==20261239
    assert doc['targets'].keys()==pre.keys()==scores.keys()
    result={};controls=set();bad=[];diff=[]
    count=0
    for n,target in doc['targets'].items():
        slots={int(k):v for k,v in target['slots'].items()}
        for s,r in slots.items():
            assert r['sum_log_p']==scores[n].get(str(s))
            assert r['safe']==r['gates']['all_safety_ok']
            assert r['manifest_sha256']==sha(W/r['path']/'SHA256SUMS')
            if not r['safe']:bad.append([n,s])
            if r['gpu_count_disagreements']:diff.append([n,s,r['gpu_count_disagreements']])
        result[n]={}
        for key,k in [('P6',6),('P6plus2',8)]:
            chosen=decide({i:p for i,p in slots.items() if i<=k},pre[n][key])
            assert chosen==target['pools'][key]['selected']
            assert list(chosen)==doc['rules']
            count+=len(chosen)
            result[n][key]=list(chosen.values())
            if chosen['R_SelfCmd']:controls.add((n,chosen['R_SelfCmd']))
    assert count==144
    print('decisions',count,'access files',len(access),'unsafe',bad,'count disagreements',diff)
    print('rules',doc['rules'])
    for n,p in result.items():print(n,p['P6'],p['P6plus2'])
    print('Jswap all de-duplicated non-F',sorted(controls))
    with (HERE/'choices.json').open('x') as f:json.dump(dict(rules=doc['rules'],rows=result,Jswap=sorted(controls),unsafe=bad,disagreements=diff),f,indent=2)
if __name__=='__main__':main()
