"""Pair all five arms using the same archived v2 samples. Score first-pick and all seeds separately."""
from lock import *
late=D.parent/'lig_w1_d4_tfg'
assert sha(late/'SHA256SUMS')=='3294a020ed6a27b87ae6eb137e23294776568f1e2930c4aacac06a3355bbd567'
verify(late/'SHA256SUMS')
def table(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
key=lambda r:(r['target'],int(r['seed']),r['arm'])
arms=['NoForce','Diag_Oracle_cWW_NC17_TFG','Diag_J_2D_shuf','Diag_EarlyMid_Oracle_2D','Diag_EarlyMid_J_2D_shuf']
rank={key(r):r for a in (late,D) for r in table(a/'ranks.tsv')}
dose={key(r):float(r['applied']) for r in table(D/'budgets.tsv')}
dose.update({(r['target'],int(r['seed']),'Diag_'+r['arm']):float(r['applied']) for r in table(late/'dose_individual.tsv')})
metrics='geo2 valid safe full20 lrms pli pocket_c1 c1 lddt30 ligand_contact_f1 nc17_f1 cww_f1 probe_clashes'.split()
data={};checks=0
for root in (late,D):
    for r in load(root/'eval/all/poses.json'):
        if r['target'] not in ('8D28','8KHH') or r['arm'] not in arms or r['base']!='v2':continue
        k=key(r);q=rank[k];x=(*k,r['state'])
        assert q['tape_sha']==r['expected_tape_sha']==rank[k[:2]+('NoForce',)]['tape_sha']
        if r['state']=='raw':assert q['raw_sha']==r['pose_sha']
        row=dict(target=k[0],arm=k[2],seed=k[1],state=x[-1],rank=int(q['rank']),w0_rank=int(q['w0_rank']),dose=0. if k[2]=='NoForce' else dose[k],
                 **{a:r[a] for a in metrics},pose_sha=r['pose_sha'],tape_sha=q['tape_sha'])
        if x in data:
            assert k[2]=='NoForce' and data[x]==row
            checks+=1
        data[x]=row
assert checks==18 and len(data)==90
rows=list(data.values())
write('paired.tsv',rows)
out=[]
for state in ('raw','with_rollback'):
    for arm in arms:
        for mode,condition in [('all',lambda r:True),('top1',lambda r:r['rank']==1),('w0_top1',lambda r:r['w0_rank']==1)]:
            q=[r for r in rows if r['state']==state and r['arm']==arm and condition(r)]
            assert len(q)==(6 if mode=='all' else 2)
            row=dict(state=state,arm=arm,subset=mode,n=len(q),dose=st.mean(r['dose'] for r in q),
                **{k:(sum if k in ['geo2','valid','safe','full20','probe_clashes'] else st.mean)(r[k] for r in q if r[k]!=None) for k in metrics},
                best=min(r['lrms'] for r in q),**{t:','.join('%.4f'%r['lrms'] for r in q if r['target']==t) for t in ('8D28','8KHH')})
            out.append(row)
            if mode!='w0_top1':print(state,arm,mode,*[round(row[k],5) for k in ('dose','geo2','valid','safe','lrms','pli','pocket_c1','c1','best')],row['8D28'],row['8KHH'])
write('summary.tsv',out)
print('PASS',len(data),'W1 matching NoForce',checks)
