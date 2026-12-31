"""Input/decision reconstruction before GPU. No crystal or ideal membership reads."""
from pathlib import Path
import sys,os,csv,hashlib,json,itertools
import numpy as np
from selection import rank,RULES
D=Path(__file__).resolve().parent; T=D.parents[1]; R=T.parent
A=T/'exp/w5a_static_enum'; E=T/'exp/w5a_controls'; W4=T/'exp/w4a_scenario_a'
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(T/'audits/b22_wave4_consult'))
from wrong_set import jmax
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(p):
    h={}
    for row in p.read_text().splitlines():
        pin,file=row.split('  ',1);f=p.parent/file
        assert f.is_relative_to(A) and '..' not in f.parts and f.resolve()==f
        assert file not in h and sha(f)==pin,(p,file)
        h[file]=pin
    return h
def output(p,v):
    with p.open('x') as f:json.dump(v,f,sort_keys=True,indent=1,allow_nan=False);f.write('\n')
assert sha(A/'SHA256SUMS')=='16838f73db57b667b8bb3a1de6a13f90b18529fdc389d6e018654f28d1930419'
assert sha(A/'selection/selections_locked.json')=='8ea37e042eb66ac9b18e83053778d967be75901b8c5f8ede59939bf8a3636084'
master=verify(A/'SHA256SUMS')
nested=[f for f in master if Path(f).name in ('SHA256SUMS','inputs.sha256','prelaunch.sha256','pre_gpu.sha256')]
for f in nested:verify(A/f)
print('A verified',len(master),len(nested))
assert len(master)==1265
locked=read(A/'selection/selections_locked.json')
assert locked['seed']==20261239 and locked['prelaunch_sha']==sha(A/'prelaunch.sha256')
p6,p8,scores,picks=[read(A/(x+'.json'))['targets'] for x in ('candidates_P6','candidates_P6plus2','cwh_scores','rfm2d_only_prelocked')]
pooldata=read(A/'locks/pool_access.json')
gpu=read(A/'static1/verified.json')
access=read(A/'selection/access.json')
rf=R/'work_rfmcofold_v4_g4_20261230/results'
roster=T/'audits/b03_panel_audit/runlist_Post21.tsv'
sfile=W4/'inputs_rfm/rfm_sets_locked.json'; cwh=rf/'cwh.npz'
src=[sfile,W4/'inputs_a1/m.json',roster,rf/'routes.tsv',cwh]
assert pooldata['read_events']==[str(p.relative_to(R)) for p in src]
assert pooldata['read_manifest']=={str(p.relative_to(R)):h for p,h in zip(src,[
 '86ad7f6a07104954425b9da0a229c62dd88604b3572f05dab94ed5f29b2b6c08','3c91786664175bd1cb2704f604775f3a264ecff39116108b31816a892f09c929',
 '36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343','c8ccb3b1b219342890c03ce51cc7a88c624209e98d17ab53778721d0b471521e',
 'a9fabe3217275578bf51bbe77d58eaf09d1d094c990b72c32fc8bacad4254aa7'])}
for p in [sfile,roster,rf/'routes.tsv',cwh]:assert sha(p)==pooldata['read_manifest'][str(p.relative_to(R))]
assert set(gpu['external_data'])=={str(p.relative_to(T)) for p in [roster,A/'candidates_P6plus2.json',T/'audits/b06_p0_and_kernel_audit/ccd.json',T/'exp/w1b_g4_v2/src/ccd_targets.json']}
assert all(sha(T/p)==h for p,h in gpu['external_data'].items())
tools=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/v2_overnight/mc3d_phase0_data/validation_tools')
allow={str(tools/n) for n in ['reduce','probe','reduce_wwPDB_het_dict.txt']}|{str(roster.relative_to(T))}
allow|={str((A/f).relative_to(T)) for f in ['cpu/checks.py','cpu/lock_selection.py','cpu/pre_gpu.sha256','cpu/rules.py','cpu/self_geom.py','prelaunch.sha256','inputs.sha256','rfm2d_only_prelocked.json','cwh_scores.json','candidates_P6plus2.json','candidates_P6.json','src/SHA256SUMS','static1/SHA256SUMS','static1/verified.json']}
for item in gpu['inventory'].values():
    allow.update(str((A/item['path']/f).relative_to(T)) for f in ['SHA256SUMS','meta.json','polished.npz','polished_ions.npz','polished_conf.json'])
assert set(access)==allow and all(sha(T/p)==v for p,v in access.items())
print('Generation, GPU and selection data lists matched',len(src),4,len(allow))
def graphset(s,h):
    m=len(s)//4
    def graph(bits,perm):
        q=[[s[seg*m+(m-1-j if bits&(8>>seg) else j)] for seg in (0,)+perm] for j in range(m)]
        values=[h[a,b] for row in q for a,b in zip(row,row[1:]+row[:1])]
        v=np.log(np.clip(np.asarray(values,dtype='f4'),np.finfo('f4').tiny,None))
        return float(np.cumsum(v,dtype='f4')[-1]),q
    layers=[[graph(bits,perm) for perm in itertools.permutations([1,2,3])] for bits in range(8)]
    allg=[edges(q) for r in layers for v,q in r]
    assert len(set(allg))==48
    alt=[max(g,key=lambda z:z[0]) for g in layers[1:]]
    return layers[0]+sorted(alt,key=lambda z:-z[0])[:2],set(allg)
def edges(q):return frozenset((a,b) for row in q for a,b in zip(row,row[1:]+row[:1]))
def tab(p):return {r['id']:r for r in csv.DictReader(p.read_text().splitlines(),delimiter='\t')}
seq=tab(roster); routes=tab(rf/'routes.tsv')
rfm=read(sfile)['targets']; mats=np.load(cwh,allow_pickle=False)
selected={};job={k:{'RNA':[]} for k in seq};wrong={};controls=[];members=[];nchoice=0
for k in sorted(seq):
    target=locked['targets'][k]
    m=target['m']
    assert m==p6[k]['m']==p8[k]['m'] and m in [2,3]
    assert p6[k]['slots']==p8[k]['slots'][:6]
    if k=='8FYH':
        assert rfm[k]['status']=='no_fold' and not p8[k]['slots']
        g=[]
    else:
        s=rfm[k]['Top'+str(4*m)]
        hkey=rfm[k]['key'];members.append(hkey+'.npy')
        assert hkey==routes[k]['teacher']+'_'+k and routes[k]['teacher'] in ('fold1','fold2','fold3')
        mat=mats[hkey]
        assert hashlib.sha256(mat.tobytes()).hexdigest()==rfm[k]['cwh_sha']
        g,allg=graphset(s,mat)
        assert p8[k]['slots']==[dict(slot=i,rings=q) for i,(v,q) in enumerate(g,1)]
        assert scores[k]=={str(i):v for i,(v,q) in enumerate(g,1)}
        j=jmax(seq[k]['sequence'],s)
        if j:
            js,_=graphset(j,mat)
            wrong[k]=dict(S=j,scores={str(i):v for i,(v,q) in enumerate(js[:6],1)},pre=1+int(np.argmax([v for v,q in js[:6]])))
            for i,(v,q) in enumerate(js[:6],1):job[k]['W'+str(i)]=q
        if k in ['8K7W_A','8U5R_A']:job[k]['X1']=g[0][1]
    rows={int(i):r for i,r in target['slots'].items()}
    assert set(rows)==set(range(len(g)+1))
    for s,r in rows.items():
        assert r['safe']==r['gates']['all_safety_ok'] and not r['gpu_count_disagreements']
        if s:assert r['sum_log_p']==g[s-1][0]
    selected[k]={}
    for pool,n in [('P6',6),('P6plus2',8)]:
        pre=1+int(np.argmax([v for v,q in g[:n]])) if g else 0
        assert picks[k][pool]==pre
        votes=rank({s:r for s,r in rows.items() if s<=n},pre)
        assert votes==target['pools'][pool]['selected']
        selected[k][pool]=votes
        nchoice+=len(votes)
    for s in sorted({v[RULES[0]] for v in selected[k].values() if v[RULES[0]]}):
        q=g[s-1][1]; swap=[r[:] for r in q]
        swap[0][0],swap[1][1]=swap[1][1],swap[0][0]
        rev=[r[:1]+r[:0:-1] for r in q]
        assert edges(swap) not in allg and len(edges(q)-edges(swap))==4
        other=[i for i,(_,gg) in enumerate(g,1) if edges(gg)==edges(rev)]
        job[k]['S'+str(s)]=swap
        if not other:job[k]['R'+str(s)]=rev
        controls.append(dict(id=k,slot=s,Jswap=swap,Jrev=rev,Jrev_in_pool=other,tape_sha=rows[s]['tape_sha']))
assert len(members)==11 and sorted(members)==sorted(pooldata['unpacked_members'])
assert controls==read(A/'verify/controls_needed.json')
assert nchoice==144 and len(wrong)==7 and sum(map(len,job.values()))==61
print('all 528 scored and 88 selected slots matched, 144 decisions matched; 7 swapped pools')
print({k:sorted(v) for k,v in job.items()})
output(E/'jobs.json',job)
output(D/'prechecked.json',dict(selected=selected,wrong=wrong,controls=controls,master=sha(A/'SHA256SUMS'),selection=sha(A/'selection/selections_locked.json'),inputs=sha(E/'jobs.json'),slots=88,nchoice=nchoice))
