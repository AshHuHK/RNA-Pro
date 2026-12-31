"""Read-only cross-check of the locked-input chain, two processes, gates and results."""
import os,sys,json,hashlib
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parents[1]
D=R.parents[1]
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def verify(p,base=None):
    if base is None:base=p.parent
    n=0
    for line in p.read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha(base/name)==h,(p,name)
        n+=1
    assert n>0
    return n

def main():
    assert sha(R/'inputs.sha256')=='bd0f6739f9977560fe3a9570b70a29b8195e02734337e0cb6ef2db4c265fba69'
    verify(R/'inputs.sha256')
    verify(R/'inputs_a1/rfm_parent.sha256',D)
    for rel,h in read(R/'inputs_a2/inputs.json').items():assert sha(R/rel)==h
    assert len(read(R/'inputs_rfm/access_audit.json')['read_manifest'])==4
    for name in ('setrun1','setrun2'):
        gate=R/name/'gate'
        g=read(gate/'gate.json')
        assert g['verified_before']==g['verified_after']==4092
        assert g['model']=='protenix_base_default_v0.5.0'
        assert g['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
        for m,n in [('all',200),('stride',66)]:
            assert g[m]['vjps']==n and g[m]['max_diff']==0. and g[m]['exact_steps']==200
            assert sha(gate/'native.npz')==sha(gate/f'zero_{m}.npz')
        assert sha(gate/'native.npz')==sha(R/'setrun1/gate/native.npz')
        print(name,'verified 4092, gate native SHA',sha(gate/'native.npz'))
    plan=read(R/'unique_sets.json')
    mapping=read(R/'logical_map.json')
    table={r['uid']:r for r in plan['entries']}
    assert len(table)==len(plan['entries'])==25
    for branch,lookup in mapping.items():
        locked=read(R/('inputs_'+branch[:2].lower())/(branch+'.json'))
        assert locked.keys()==lookup.keys()
        for n,v in locked.items():
            if v is None:
                assert n=='8FYH' and lookup[n]=='F'
            else:
                r=table[lookup[n]]
                assert r['id']==n and r['S']==v
        print(branch,'count',len(lookup),'F',sum(x=='F' for x in lookup.values()))
    c=Counter(uid for b in mapping.values() for uid in b.values() if uid!='F')
    assert set(c)==set(table) and sum(c.values())==35
    print('sizes',Counter(len(r['S']) for r in table.values()),'multiplicities',Counter(c.values()))
    if '--partial' in sys.argv:return
    job=read(R/'setrun2/verified.json')
    assert job['verified_after']==4092 and job['src_sha']==sha(R/'src/SHA256SUMS')
    assert job['plan_sha']==sha(R/'unique_sets.json')
    assert len(job['inventory'])==50
    expected={'audits/b03_panel_audit/runlist_Post21.tsv','audits/b06_p0_and_kernel_audit/ccd.json',
              'exp/w1b_g4_v2/src/ccd_targets.json','exp/w4a_scenario_a/unique_sets.json'}
    expected.update(f"exp/w1b_g4_v2/results/{r['id']}/20261231/K2_tape.npz" for r in table.values())
    assert set(job['external_data'])==expected
    for rel,h in job['external_data'].items():assert sha(D/rel)==h
    for r in table.values():
        for arm in ('C','T'):
            item=job['inventory'][r['uid']+'/'+arm]
            assert item['path']==f"results/{r['id']}/20261231/{r['uid']}/{arm}"
            assert item['sha']==sha(R/item['path']/'SHA256SUMS')
    manifests=sorted(p for p in R.rglob('SHA256SUMS') if p.parent!=R)
    n=sum(verify(p) for p in manifests)
    print('nested SHA256SUMS',len(manifests),'checked',n)
    print('integrity PASS, 16 GPU data inputs within channel, 12 shared tapes, 50 unique trajectories')
if __name__=='__main__':main()
