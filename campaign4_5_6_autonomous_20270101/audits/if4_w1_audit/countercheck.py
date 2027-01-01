"""Post-lock checks for dose confounding, missing receptor atoms, hydrogen eligibility and peer source integrity."""
from replay import *
import ast
from statistics import median
from collections import defaultdict
def verify(f,pinned=None):
    if pinned:check(f,pinned)
    ok=set()
    for line in f.read_text().splitlines():
        h,name=line.split('  ',1);p=(A/name).resolve()
        assert p not in ok
        assert p.is_relative_to(T) or p==CAL or (p.parent==RAW and p.stem in L.Q and date(p.stem))
        check(p,h);ok.add(p)
    return len(ok)
def archive():
    name='2aa8d29f508527bc840af136cd0ccdfc4c2f7eaa49eb6ec393ecdef471fc4cc8'
    counts={'root':verify(A/'SHA256SUMS',name)}
    assert counts['root']==203
    for path in ['frozen.sha256','inputs.sha256','diagnostic/phase_a.sha256','diagnostic/phase_b.sha256','diagnostic/a.inputs','diagnostic/b.inputs']:
        counts[path]=verify(A/path)
    for q in ('a','b'):
        for k in [f'w0{i}' for i in range(1,9)]:
            for suffix in ['tsv','jsonl','sources']:
                z=q+k+'.'+suffix
                assert sha(A/'diagnostic'/z)==sha(A/'replay'/z)
    events=list(map(json.loads,(D/'timeline.jsonl').read_text().splitlines()))
    changes=[e for e in events if 'energy_iface.py' in e['updates']]
    e0=changes[-1];digest=e0['updates']['energy_iface.py'][2]
    assert digest==sha(A/'energy_iface.py')=='75539caa5d5f0d86210cbd104ce1200c29af1a0d2203ba2b7b65cb60a9ba8b7a'
    fr=next(e for e in events if 'frozen.sha256' in e['updates'])
    assert fr['updates']['frozen.sha256'][2]==sha(A/'frozen.sha256') and e0['utc']<fr['utc']
    files=['energy_iface.py','prelock.time','frozen.sha256','diagnostic/aw01.log','diagnostic/phase_a.sha256','diagnostic/phase_b.sha256','SHA256SUMS']
    tick=[(A/p).stat().st_mtime for p in files]
    assert tick==sorted(tick)
    names={}
    for code in ['energy_iface','frames','kinematics','projection']:
        src=(A/(code+'.py')).read_text()
        tree=ast.parse(src);items=set()
        for n in ast.walk(tree):
            if isinstance(n,ast.Call):items.add(ast.unparse(n.func))
            if isinstance(n,ast.Constant) and type(n.value)==str:
                assert not any(k in n.value for k in L.Q) and 'cif' not in n.value.lower() and '.npz' not in n.value
        suspicious=[n for n in sorted(items) if n in ['open','eval','exec','__import__','Path'] or n.endswith(('.load','.read','.open','.read_text','.read_bytes'))]
        assert not suspicious,suspicious
        names[code]=dict(n_calls=len(items),flags=suspicious)
    return dict(sha=name,counts=counts,first_final_energy_seen=e0['utc'],first_freeze_seen=fr['utc'],
             freeze_and_directory_same_poll='diagnostic' in fr['updates'],energy_sha=digest,mtime=dict(zip(files,tick)),static=names)
def qsample(z,mode):
    return [t for t in z if t['kind']==mode]
def displacement():
    data=read(A/'diagnostic/p0b.tsv');pairs=defaultdict(dict)
    for z in data:pairs[z['id'],z['kind'],z['idx']][z['arm']]=z
    dose=defaultdict(set);d=read(D/'dose.tsv')
    for z in d:
        if z['identifiable']=='1':dose[z['arm']].add((z['id'],z['kind'],z['idx']))
    joint=set.intersection(*[dose[j] for j in ['J_perm_DA','J_shift_stack','NonSpec_Compress']])
    def better(t):return float(t['D'])>1.e-7 and int(t['accepted']) and float(t['dl'])<0
    ans={'joint_ok':len(joint),'maxmove':max(float(z['D']) for z in data)}
    for kind in ['mid','real']:
        allv=[p for i,p in pairs.items() if (i[1]=='real')==(kind=='real')]
        tw=Counter((int(better(p['TrueForce'])),int(better(p['RepulsionOnly']))) for p in allv)
        tv=[p['TrueForce'] for p in allv]
        att=[float(t['Datt']) for t in tv]
        rivals={k:sum(float(p[k]['after_lrms'])<2. and int(p[k]['hard_after'])==0 for p in allv) for k in en.ARMS}
        ans[kind]=dict(n=len(allv),paired={str(k):v for k,v in tw.items()},Datt=median(att),hits_no_hard=rivals,
            hard_after=sum(int(x['hard_after']) for x in tv),Datt_lt_1pct=sum(float(p['Datt'])<.01*float(p['D']) for p in tv))
    return ans
@t.no_grad()
def receptor():
    out=[]
    for key,rank in sorted(frozen):
        r=frozen[key,rank];k=r['target'];obj,pos,u,v,err,mask=model(key,rank,'pred')
        x,_,_=L.pred(E/'lig_w0_v2/results'/k/str(r['seed'])/'L0/raw.npz',k,0)
        y,_=L.reference(k);labels=sorted(x);common=t.tensor([s in y for s in labels])
        dn=t.cdist(pos,v,compute_mode='donot_use_mm_for_euclid_dist')
        cross=dn[common]
        d=dict(id=k,rank=rank,common_min=cross.min().item(),complete_min=dn.min().item(),common20=int((cross<2).sum()),full20=int((dn<2).sum()),
               n_channel=obj.nperm,extra=[labels[i] for i in t.where((dn.amin(1)<2)&~common)[0].tolist()])
        # Check actual ligand hydrogen site counts in donor_h. No H created by the permutation.
        mol=L.graph(r['ccd']);dh,ix=en.donor_h(u[None],obj.df)
        assert all(mol.GetAtomWithIdx(j).GetTotalNumHs()>=count for j,count in Counter(ix).items())
        assert sorted(obj.dp.tolist())==list(range(len(obj.ld))) and sorted(obj.ap.tolist())==list(range(len(obj.la)))
        d.update(ligand_donor_H=len(ix))
        h=obj.f['hydrogen'];rh=obj.f['parent']
        for label,p in [('raw',u),('projected',v)]:
            distances=t.cdist(p,h,compute_mode='donot_use_mm_for_euclid_dist')
            a,j=t.where(obj.exempt&(distances<obj.hlim[:,None]))
            cs=en.dot(en.unit(pos[rh[j]]-h[j]),en.unit(p[a]-h[j]))
            d[label+'_exempt']=len(a)
            d[label+'_weak_angle']=int((cs>-.75).sum())
            d[label+'_acute']=int((cs>0).sum())
            d[label+'_excludedV']=float((6*(obj.hlim[a]-distances[a,j]).square())[cs>-.75].sum())
        out.append(d)
    ref={r['id']:r for r in read(A/'posthoc_overlap.tsv')}
    for t0 in out:
        if t0['rank']!=1:continue
        assert all(abs(t0[k]-float(ref[t0['id']][k]))<1.e-4 for k in ['common_min','complete_min','common20','full20'])
    return out
if __name__=='__main__':
    audit=archive();print(audit['counts'])
    effect=displacement();print(effect)
    v=receptor()
    print(v[0])
    print('exempt',[(c,sum(r[c] for r in v)) for c in ['raw_exempt','raw_weak_angle','raw_acute','projected_exempt','projected_weak_angle','projected_acute']])
    put(D/'archive_a.json',audit);put(D/'dose_challenge.json',effect);table(D/'projection69.tsv',v)
