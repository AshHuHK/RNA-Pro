"""Validate source locks, pack controls solely from the precommitted unordered sets."""
from pathlib import Path
import csv,os,sys,random,hashlib,json,collections
D=Path(__file__).resolve().parent; T=D.parents[1]; A=T/'exp/w4a_scenario_a';E=T/'exp/w4a_controls'
B3=T/'audits/b03_panel_audit'; B22=D.parent/'b22_wave4_consult';F=T/'exp/w1b_g4_v2'
sys.path.insert(0,str(B22));from wrong_set import jmax
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def lines(f):return [s.split('  ',1) for s in f.read_text().splitlines()]
def check(f):
    for h,name in lines(f):
        assert sha(f.parent/name)==h,name
def write(p,r):
    with p.open('x') as f:json.dump(r,f,sort_keys=True,indent=1);f.write('\n')
def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert 'Verified 4 external reads' in (D/'recheck_rfm.log').read_text()
    assert sha(A/'SHA256SUMS')=='5bbbf52d318ebf794394764adaeeb313d9c6b569ef5a9627f57fa69c85a50fa9'
    assert sha(B22/'SHA256SUMS')=='feabced18cee21bb24f2ff0d308722ada96be9b06ae33ff9ed7e50c759af6fdb'
    assert len(lines(A/'SHA256SUMS'))==859
    check(A/'inputs.sha256');check(B22/'SHA256SUMS')
    ms=[A/'SHA256SUMS']+[A/s for h,s in lines(A/'SHA256SUMS') if s.endswith('SHA256SUMS')]
    for p in ms:check(p)
    print('A manifests',len(ms))
    with (B3/'runlist_Post21.tsv').open() as h:seqs={r['id']:r['sequence'] for r in csv.DictReader(h,delimiter='\t')}
    timeline=[(A/k).stat().st_mtime_ns for k in ['inputs_rfm/SHA256SUMS','inputs_a1/SHA256SUMS','inputs_a2/SHA256SUMS','unique_sets.json']]
    assert timeline==sorted(timeline)
    assert lines(A/'inputs_a1/rfm_parent.sha256')==[[sha(A/'inputs_rfm/SHA256SUMS'),'exp/w4a_scenario_a/inputs_rfm/SHA256SUMS']]
    assert read(A/'inputs_a2/inputs.json')=={p:sha(A/p) for p in ('inputs_a1/m.json','inputs_rfm/rfm_sets_locked.json')}
    m=read(A/'inputs_a1/m.json');rfm=read(A/'inputs_rfm/rfm_sets_locked.json')['targets']
    u=read(A/'unique_sets.json');mapping=read(A/'logical_map.json');r={e['uid']:e for e in u['entries']}
    assert len(r)==25 and len({(v['id'],tuple(v['S'])) for v in r.values()})==25
    assert set(mapping)=={'A1_ext','A1_7Q48_8','A2_RFM_m','A2_RFM_Slot1'}
    used=collections.Counter()
    for branch,v in mapping.items():
        inp=read(A/('inputs_'+branch[:2].lower())/(branch+'.json'))
        assert v.keys()==inp.keys() and (set(v)=={'7Q48'} if branch=='A1_7Q48_8' else set(v)==set(seqs))
        for k,uid in v.items():
            if branch.startswith('A2'):
                field='Slot1' if branch.endswith('Slot1') else 'Top'+str(4*m[k])
                assert inp[k]==rfm[k][field]
            if uid=='F':
                assert inp[k] is None and k=='8FYH' and branch.startswith('A2');continue
            used[uid]+=1
            assert r[uid]['S']==inp[k] and r[uid]['id']==k and r[uid]['S']==sorted(set(r[uid]['S']))
    assert sum(used.values())==35 and r.keys()==used.keys()
    allowed={A/'unique_sets.json', B3/'runlist_Post21.tsv',F/'src/ccd_targets.json',T/'audits/b06_p0_and_kernel_audit/ccd.json'}
    frozen=read(A/'verify/frozen.json');fpins={s:h for h,s in lines(F/'SHA256SUMS')}
    for k in seqs:
        for e in (('LI2','K2') if k in ('7Q48','8U5R_A') else ('K2',)):
            root=F/'results'/k/'20261231';tp=root/(e+'_tape.npz');nf=root/(e+'_NoForceV2_a00')
            if e=='K2':
                allowed.add(tp);assert sha(nf/'SHA256SUMS')==frozen[k]['f_manifest_sha']
            check(nf/'SHA256SUMS')
            assert sha(tp)==fpins[str(tp.relative_to(F))]==frozen[k]['tape_sha']==read(nf/'meta.json')['tape_sha']
            for ff in [nf/'SHA256SUMS']+[nf/s for h,s in lines(nf/'SHA256SUMS')]:
                assert sha(ff)==fpins[str(ff.relative_to(F))]
    acc=read(A/'setrun2/verified.json')
    assert acc['external_data']=={str(f.relative_to(T)):sha(f) for f in allowed}
    assert acc['verified_after']==4092 and acc['plan_sha']==sha(A/'unique_sets.json') and acc['src_sha']==sha(A/'src/SHA256SUMS')
    for lab in ('setrun1','setrun2'):
        g=read(A/lab/'gate/gate.json')
        for v,n in [('all',200),('stride',66)]:
            assert (g['verified_after'],g[v]['vjps'],g[v]['exact_steps'],g[v]['max_diff'])==(4092,n,200,0)
    # Every J depends on its own S plus sequence, never a reference graph.
    plan=[]
    def add(uid,arm,e,tag,S):
        k=r[uid]['id']
        plan.append(dict(id=k,uid=uid,arm=arm,tag=tag,entity=e,seed=20261231,S=S,tape_sha=frozen[k]['tape_sha']))
    assert u['sentinels']==['u18','u25']
    for uid in u['sentinels']:
        S=list(r[uid]['S']);random.Random(20261231+int(uid[1:])).shuffle(S)
        assert S!=r[uid]['S'];add(uid,'T','K2','replica',S)
    jsets={}
    for uid,entry in r.items():
        k,S=entry['id'],entry['S']
        assert (entry['seed'],entry['entity'],entry['tape_sha'])==(20261231,'K2',frozen[k]['tape_sha'])
        j=jmax(seqs[k],S);jsets[uid]=j
        if j is None:
            assert len(S)==seqs[k].count('G');continue
        if mapping['A1_ext'][k]==uid:add(uid,'C','K2','J',j)
        add(uid,'T','K2','J',j)
    for uid in ['u01','u25']:add(uid,'T','LI2','ion',r[uid]['S'])
    counts=collections.Counter(v['tag']+'_'+v['arm'] for v in plan)
    print('groups',counts,'runs',len(plan),'distinct',len(set((v['id'],tuple(sorted(v['S'])),v['entity'],v['arm']) for v in plan)))
    assert counts==dict(replica_T=2,J_T=20,J_C=7,ion_T=2)
    write(D/'input_check.json',dict(master=sha(A/'SHA256SUMS'),read_count=len(allowed),manifest_count=len(ms),timeline=timeline,used=used,jsets=jsets,counts=counts))
    write(E/'plan.json',plan)
if __name__=='__main__':main()
