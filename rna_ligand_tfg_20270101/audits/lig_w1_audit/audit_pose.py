"""Reconstruct scores, controls and selected seeds from pre-existing artifacts. No execution of the code under review."""
from reeval import *
from collections import Counter,defaultdict
import ast
NAT='GC CG AU UA GU UG'.split()
def check_code():
    f=A/'hpolish_v3.py';g=ast.parse(f.read_text())
    banned={'open','exec','eval','__import__','read_text','read_bytes','load','system','popen','execfile','fromfile','loadtxt','save','savez','urlopen','run'}
    fields=[q.value for q in ast.walk(g) if isinstance(q,ast.Constant) and isinstance(q.value,str)]
    names=[q.id for q in ast.walk(g) if isinstance(q,ast.Name)]+[q.attr for q in ast.walk(g) if isinstance(q,ast.Attribute)]
    assert not set(names)&banned
    assert not [s for s in fields if any(t in s.upper() for t in L.Q)]
    assert {q.name for q in ast.walk(g) if isinstance(q,ast.alias)}=={'os','numpy','torch','Chem'}
    return dict(source=sha(f),batch=sha(A/'polish_batch.py'),chem=sha(A/'blind_chem.py'),guide=sha(A/'energy/guide.py'),blocked_io_hits=0,target_strings=0)
def controls(label):
    rows=[]
    for k in TYPEA:
        z=label[k];seq=L.Q[k]['seq'];x,u=L.reference(k)
        pos=sorted({i-1 for (i,a),y in x.items() if np.min(L.norm(y-u))<4.5})
        assert pos==z['pocket']
        t=z['true_edges'];j=z['shuf_edges']
        ok=L.resolved(k,x)
        joint={(a-1,b-1,v) for a,b,v in load(LW/(k+'.json'))['joint'] if a in ok and b in ok}
        assert set(map(tuple,t))==joint
        labelset=lambda a:Counter((v,min(4,int(math.log2(b-i)))) for i,b,v in a)
        degrees=lambda a:Counter(q for i,b,v in a for q in (i,b))
        typed=lambda a:Counter((q,v) for i,b,v in a for q in (i,b))
        count=lambda a:sum(v=='cWW' and seq[i]+seq[b] in NAT for i,b,v in a)
        pairs=lambda a:{(i,b) for i,b,v in a}
        assert all(0<=i<b<len(seq) for i,b,v in t+j) and len(j)==len(pairs(j)) and len(t)==len(pairs(t))
        assert labelset(t)==labelset(j) and degrees(t)==degrees(j) and not pairs(t)&pairs(j)
        p=z['pocket'];q=z['wrong_pocket'] or z['relaxed_pocket']
        pattern=lambda a:(len(a),a[-1]-a[0]+1,sum(i!=h+1 for i,h in zip(a[1:],a[:-1]))+1)
        bases=lambda a:Counter(seq[i] for i in a)
        assert pattern(p)==pattern(q) and not set(p)&set(q)
        missing=bases(p)-(Counter(seq)-bases(p))
        delta=sum((bases(p)-bases(q)).values())
        assert (not delta)==bool(z['wrong_pocket']) and delta==sum(missing.values())
        rows.append(dict(target=k,edges=len(t),NC=sum(v!='cWW' for i,b,v in t),
          degree=True,category_distance_hist=True,edge_overlap=0,canonical_true=count(t),canonical_J=count(j),
          typed_degree_moves=sum((typed(t)-typed(j)).values()),adjacent_true=sum(b-i<=3 for i,b,v in t),adjacent_J=sum(b-i<=3 for i,b,v in j),
          nc_same=degrees([a for a in t if a[2]!='cWW'])==degrees([a for a in j if a[2]!='cWW']),
          pocket_size=len(p),width=pattern(p)[1],blocks=pattern(p)[2],intersection=0,composition_substitutions=delta,
          unavoidable_shortage=dict(missing),strict=not delta,true_bases=dict(bases(p)),control_bases=dict(bases(q))))
    return rows
def tape(label):
    seen=[];jobs=set();tapes={};budgets=[];prefix={}
    for m,k,s,a in cases():
        if a==NO:continue
        p=pose(m,k,s,a);pre=orig(m,k,s);b=load(pre/'meta.json')
        for name,tag in [('raw.npz','raw_sha'),('tape.npz','tape_sha'),('features.json','features_sha'),('input.json','input_sha')]:
            assert sha(pre/name)==b[tag],(k,s,name)
        h=load(p/'meta.json');z=label[k];g=load(p/'steps.json')
        assert all(h[t]==b[t] for t in ['input_sha','seq_sha','weights','ccd','tape_sha','atom_order_sha','features_sha','atoms_sha'])
        assert h['diagnostic']=='ORACLE DIAGNOSTIC' and (h['name'],h['seed'],h['arm'])==(k,s,a)
        assert h['diag_sha']==sha(A/'blocks.sha256') and h['label_sha']==sha(A/'block_labels.json')
        assert all(sha(p/q)==h[t] for q,t in [('trace.json','trace_sha'),('raw_conf.json','conf_sha'),('steps.json','log_sha'),('raw.npz','raw_sha')])
        assert h['raw_sha']!=b['raw_sha']
        j=A/h['host_run'];jobs.add(j);assert h['gates_sha']==sha(j/'gate0/SHA256SUMS')
        seen.append((k,s,a,sha(p/'meta.json')))
        edges=z['true_edges'] if a==EDGE else z['shuf_edges'] if a==SHUF else []
        pocket=z['pocket'] if a==FOOT else z['wrong_pocket'] if a==WRONG else z['relaxed_pocket'] if a==RELAX else []
        assert (g['edges'],g['pocket'])==(edges,pocket)
        assert g['updates']==h['updates']==200 and g['vjps']==h['vjps']==66
        assert h['rate']==.10 and [v['i'] for v in g['steps']]==list(range(94,160))
        steps=load(p/'trace.json');old=load(pre/'steps.json')
        assert len(steps)==len(old)==200 and steps[:95]==old[:95]
        for v in g['steps']:assert v['eff_amp']==.10 and not v['pass2'] and 0<v['actual_rms']<=v['requested_rms']*1.00001
        a1=[v['requested_rms'] for v in g['steps']];b1=[v['actual_rms'] for v in g['steps']]
        assert prefix.setdefault((k,s),a1)==a1
        assert tapes.setdefault((k,s),b['tape_sha'])==h['tape_sha']
        gg=np.array(g['guide']);assert gg.shape==(66,4) and np.isfinite(gg).all() and abs(gg[:,2]-1).max()<1.e-5
        assert (gg[:,3].max()>0)==bool(pocket)
        budgets.append(dict(target=k,seed=s,arm=a,tape=b['tape_sha'],rate=h['rate'],request=sum(a1),applied=sum(b1),
                    dose=sum(b1)/sum(a1),prefix=sum(i==v for i,v in zip(steps,old)),steps=len(b1),max_lig_force=float(gg[:,3].max())))
    assert len(tapes)==9 and len(seen)==45 and len(set(seen))==45 and len(jobs)==1
    j=jobs.pop();gate=j/'gate0';raw=orig('v2','7EOI',SEEDS[0]);g=load(gate/'gate.json');host=load(j/'host.json')
    verify(j/'SHA256SUMS');verify(gate/'SHA256SUMS')
    assert sha(gate/'tape.npz')==sha(raw/'tape.npz')==g['tape_sha']
    assert host['verified_before']==g['verified_after']==4174 and host['math_sdpa'] and not host['tf32'] and host['dtype']=='fp32'
    assert host['sha256']=='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'
    assert host['labels_sha']==sha(A/'block_labels.json') and host['cycles']==10 and host['steps']==200
    with np.load(raw/'raw.npz',allow_pickle=False) as z:xyz=z['xyz']
    for name,n in [('full',200),('window',66)]:
        gatepass=g[name]
        assert gatepass['vjps']==n and gatepass['max_diff']==0 and gatepass['exact_steps']==200 and gatepass['max_force_grad_dx']==[0,0,0]
        assert gatepass['input_sha256']==g['native_input_sha256']==load(raw/'steps.json')
        for mode in [name,'native']:
            u=np.load(gate/(mode+'.npy'),allow_pickle=False)
            assert u.dtype==xyz.dtype and np.array_equal(u.view('i4'),xyz.view('i4'))
    check=load(j/'verified.json')
    assert check['verified_after']==4174 and set(seen)=={(r['target'],r['seed'],r['arm'],r['sha']) for r in check['inventory']}
    return budgets
def ranks():
    old={(r['base'],r['target'],r['seed']):r for r in load(B/'seeds.json') if r['arm']=='L0'}
    assert len(old)==48
    nr=defaultdict(list)
    for m,k,s,a in cases():
        d=orig(m,k,s) if a==NO else pose(m,k,s,a)
        conf=load(d/'raw_conf.json');value=conf['ranking_score']
        assert math.isfinite(value) and value==conf['summary_confidence']['ranking_score']
        nr[m,k,a].append((-value,s))
    ranks={}
    for (m,k,a),terms in nr.items():
        assert len(terms)==3
        for i,(neg,s) in enumerate(sorted(terms),1):
            ranks[m,k,s,a]=i
            if a==NO:assert old[m,k,s]['rank']==i
    return old,ranks
def evalrows():
    old,rk=ranks()
    rows=[];mov=[]
    basechecks='geo2 lrms pli c1 pocket_c1 lddt30 safe pb_pass full15 full20 bond_bad tetra_fail outside_narrow valid cww_f1 nc17_f1 probe_clashes'.split()
    for (m,k,s,a,stage),(p,h,target) in paths():
        q=load(O/(h+'.json'));assert q['target']==k and q['sha']==h
        stat=q['m'];z=load(LW/(h+'.json'))
        valid=L.resolved(k,L.reference(k)[0])
        for tag,pre in [('joint',''),('rna','rna_'),('fr','fr_')]:
            stat.update(L.lw_metrics(load(LW/(k+'.json'))[tag],z[tag],valid,pre))
        b=old[m,k,s]
        if a==NO and stage=='raw':
            assert b['raw_sha']==h
            for name in basechecks:assert stat[name]==b[name],(k,s,m,name,stat[name],b[name])
        pp=p.parent;pol=load(pp/'polish.json')
        flag='raw' if stage=='raw' or stage=='with_rollback' and pol['rollback'] else 'fixed_budget'
        info=pol[flag]
        assert pol['skipped']==pol['raw']['safe'] and pol['rollback']==bool(pol['why'])
        for u,v in [('nb15','full15'),('nb20','full20'),('flipped','tetra_fail'),('bond_bad','bond_bad'),('narrow','outside_narrow'),('safe','safe')]:
            assert info[u]==stat[v],(p,u,v)
        for u in ('pb_pass','pb_complete','stereo_ok','lig_chiral_fail','lig_ez_fail'):assert info['chem'][u]==stat[u]
        with np.load(orig(m,k,s)/'raw.npz',allow_pickle=False) as base,np.load(p,allow_pickle=False) as arr:
            assert set(arr)==set(base) and all(np.array_equal(arr[t],base[t]) for t in base if t!='xyz')
        row=dict(base=m,target=k,family=L.Y[k]['family'],release=L.Y[k]['ordinal1'],seed=s,arm=a,state=stage,
                 rank=rk[m,k,s,a],w0_rank=b['rank'],pose_sha=h,skip=pol['skipped'],rollback=pol['rollback'],reason=pol['why'],**stat)
        rows.append(row)
        if stage!='with_rollback':continue
        assert h==pol[flag+'_sha']
        if pol['skipped'] or pol['rollback']:
            assert h==pol['raw_sha']
            if pol['skipped']:assert not pol['stages'] and pol['fixed_budget_sha']==h
        if not pol['skipped']:assert [v['hard'] for v in pol['stages']]==[24,256,4096]
        with np.load(pp/'raw.npz',allow_pickle=False) as raw,np.load(pp/'fixed_budget.npz',allow_pickle=False) as fix:
            xyz=raw['xyz'][0].astype(float);d=fix['xyz'][0].astype(float)-xyz
            rna=raw['token']<len(L.Q[k]['seq'])
            dl=d[~rna]
            span=float(L.norm(dl-dl.mean(0)).max())
            rmax=float(L.norm(d[rna]).max());lmax=float(L.norm(dl).max())
            assert span<2e-5 and rmax<1.48002 and lmax<.22002
        changed=h!=pol['raw_sha']
        assert changed==(not pol['skipped'] and not pol['rollback'])
        if changed:assert stat['safe'] and not stat['outside_narrow'] and not stat['rr205'] and not stat['ll205'] and stat['rl_vdw_min']>0
        mov.append(dict(base=m,target=k,seed=s,arm=a,skip=pol['skipped'],rollback=pol['rollback'],accepted=changed,reason=pol['why'],
                   fixed_rna_max=rmax,fixed_lig_max=lmax,lig_shift_scatter=span,corrected_floor=stat['rl_floor_bad']))
    return rows,mov
def partner(rows):
    peer=load(A/'eval/all/poses.json')
    key=lambda r:tuple(r[t] for t in ('base','target','seed','arm','state'))
    pos={key(t):t for t in peer};assert len(rows)==len(peer)==len(pos)==279
    keys='pose_sha lrms lrms_chain c1 pocket_c1 pli lddt30 ligand_contact_f1 full15 full20 rr15 rr20 rl15 rl20 ll15 ll20 missing_link short_link break_link outside_narrow sugar1 sugar2 sugar3 sugar4 tetra_fail bond_bad lig_chiral_fail lig_ez_fail stereo_ok pb_complete pb_n pb_pass probe_atoms probe_clashes probe_worst clashscore cww_tp cww_true cww_pred nc17_tp nc17_true nc17_pred cww_f1 nc17_f1 geo2 valid safe'.split()
    differences=[]
    for r in rows:
        p=pos[key(r)]
        for k in keys:
            if p[k]!=r[k]:differences.append(dict(key=key(r),field=k,A=p[k],B=r[k]))
    return dict(fields=keys,n=len(rows)*len(keys),differences=differences)
def run():
    stop();assert not (X/'SHA256SUMS').exists()
    check=check_code();labels=load(A/'block_labels.json')
    ctl=controls(labels);print('CONTROL',ctl)
    budgets=tape(labels);print('tape',len(budgets),min(q['dose'] for q in budgets),max(q['dose'] for q in budgets))
    rows,mov=evalrows()
    assert len(rows)==279 and len(mov)==93
    print('poses',len(rows),'unique',len(set(x['pose_sha'] for x in rows)),'moves',Counter((a['skip'],a['rollback']) for a in mov))
    print('horn max',max(z['horn_delta'] for z in rows))
    write(X/'audit_code.json',check)
    table(X/'controls.tsv',ctl);table(X/'budget.tsv',budgets)
    table(X/'geometry_moves.tsv',mov);table(X/'poses.tsv',rows);write(X/'poses.json',rows)
if __name__=='__main__':run()
