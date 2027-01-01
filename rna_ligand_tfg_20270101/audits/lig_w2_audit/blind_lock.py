"""Verify the resumed 4 x 3 x 4 blind experiment against frozen arrays and independently rank raw predictions."""
from lig import *
import ast
def graphs():
    d=W/'blind_preds_w0'
    assert verify(d)=='a9cd6a88449b3e5f79bc95fb62d66a1efffae397ff78708149f5bd5616c6e6c2'
    assert verify(B49)=='4d1aa7b3b3aa8ee1d29ee687c6c640f840a1d6339acba7f12f76782aec5ab893'
    fake=load(B49/'chem_count_alignment.json')
    assert fake['zero_based'] and fake['source']==sha(d/'SHA256SUMS')
    assigned=load(A/'blind.json');assert set(assigned)==set(W0)
    results=[]
    for k in W0:
        seq=L.Q[k]['seq']
        with np.load(d/(k+'.npz'),allow_pickle=False) as m:
            assert m['seq_sha']==digest(seq.encode())
            v=m['lw18'];mask=(v>=m['thresholds'])&np.triu(np.ones(v.shape[:2],bool),1)[...,None]
            expected={(int(i),int(j),str(m['classes'][a])) for i,j,a in zip(*np.nonzero(mask))}
        real=assigned[k]['blind'];j=assigned[k]['shuffle']
        assert set(map(tuple,real))==expected and len(real)==len(expected)
        assert sorted(j)==sorted(fake['variants'][k]['edges'])
        degree=lambda e:collections.Counter(q for i,j,c in e for q in (i,j))
        bins=lambda e:collections.Counter((c,min(4,int(math.log2(j-i)))) for i,j,c in e)
        compat=lambda e:sum(c=='cWW' and seq[i]+seq[j] in 'AU UA GU UG GC CG'.split() for i,j,c in e)
        pairs=lambda e:{(i,j) for i,j,c in e}
        assert degree(real)==degree(j) and bins(real)==bins(j) and compat(real)==compat(j) and not pairs(j)&pairs(real)
        assert len(pairs(j))==len(real)
        results.append(dict(target=k,n=len(real),nc=sum(c!='cWW' for i,t,c in real),eligible=compat(real),degree=True,bin_ok=True,overlap=0))
    return assigned,results
def check_restart():
    before=verify(A,'pre_resume.sha256');engine=sha(A/'engine.sha256');resume=verify(A,'resume.sha256')
    for line in (A/'engine.sha256').read_text().splitlines():
        sig,path=line.split('  ',1)
        assert (A/path).resolve().is_relative_to(A) or (A/path).resolve()==NATIVE/'src/SHA256SUMS'
        assert sha(A/path)==sig
    def code(p):
        g=ast.parse(p.read_text())
        return {t.name:ast.dump(t) for t in g.body if isinstance(t,(ast.FunctionDef,ast.ClassDef))}
    a,b=code(A/'run_blind.py'),code(A/'resume_blind.py')
    assert a.keys()==b.keys() and {n for n in a if a[n]!=b[n]}=={'audit','integrity','main'}
    assert a['Force']==b['Force'] and a['arms']==b['arms']
    assert sha(A/'energy/guide.py')==sha(A48/'energy/guide.py')
    assert sha(A/'loop_matched.py')=='17df64e20136862507150234f7166f3f8766c332f98d1d5135e9417224ee2dc7'
    assert (A/'gpubl1.log').read_text().count('DONE ')==18
    match=verify(A,'match.sha256')
    c=code(A/'matched.py')
    assert match=='19749e688d8480fdef3fa3e0b553bfdb69bc07f66e447c6671ddbed4edf624b2'
    assert c.keys()==b.keys() and {n for n in c if b[n]!=c[n]}=={'audit','integrity','main','Force'}
    assert c['arms']==a['arms']
    assert verify(A,'calibration.sha256')=='55b54ac56ddcf529aef4f672bf938c84a78410883464e2d679f432f970e3e88b'
    gs=[]
    for n in ('gpubl1','gpubl2','gpubl3'):
        j=A/n;check_host(j,V2)
        assert load(j/'host.json')['labels_sha']==sha(A/'blind.json')
        gs.append(gate(j/'gate0',NATIVE/'results/7EOI/20270101/L0'))
    return gs,{'gpubl1':engine,'gpubl2':resume,'gpubl3':match},before
def calibration(k,s,arm,ref,current,inactive,blind_dx):
    p=A/'calibration/v2'/k/str(s)/arm
    m=load(p/'meta.json')
    assert (m['name'],m['seed'],m['arm'],m['host_run'],m['rate'],m['diagnostic'])==(k,s,arm,'gpubl2',.04,'FROZEN BLIND')
    assert m['diag_sha']==sha(A/'resume.sha256') and m['label_sha']==sha(A/'blind.json')
    for tag in ('features_sha','tape_sha','atoms_sha','input_sha','atom_order_sha','weights','seq_sha','ccd'):assert m[tag]==ref[tag]
    for f,h in [('raw.npz','raw_sha'),('steps.json','log_sha'),('trace.json','trace_sha'),('raw_conf.json','conf_sha')]:assert sha(p/f)==m[h]
    old,new=[load(x/'steps.json') for x in (p,current)]
    for tag in ('edges','mode','pocket','updates','vjps','guide_fields'):assert old[tag]==new[tag]
    assert not old.get('inactive_from_blind') and len(old['steps'])==66 and inactive
    for a,b in zip(old['steps'],new['steps'],strict=True):
        for tag in ('requested_rms','i','env','eff_amp','t','pass2'):assert a[tag]==b[tag]
        assert abs(a['actual_rms']/a['requested_rms']-1)<1.e-5
    u,v=[load(x/'trace.json') for x in (p,current)]
    assert len(u)==len(v)==200
    diff=next(i for i in range(200) if u[i]!=v[i])
    assert diff==min(inactive)+1
    n=min(inactive)-94
    assert old['steps'][:n]==new['steps'][:n] and old['guide'][:n]==new['guide'][:n]
    assert old['guide'][n][:2]==new['guide'][n][:2]
    ratio=blind_dx/sum(row['actual_rms'] for row in old['steps'])
    return dict(target=k,seed=s,arm=arm,raw_before=m['raw_sha'],raw_after=sha(current/'raw.npz'),
       masked=inactive,first_diff=diff,original_ratio=ratio,pass_original=.90<=ratio<=1.10)
def main():
    assigned,tests=graphs();gates,engines,before=check_restart()
    inv=[];jobs=[];dose=[];ratios=[];joint=[]
    for k in W0:
        for s in range(20270101,20270104):
            b=NATIVE/'results'/k/str(s)/'L0';verify(b);ref=load(b/'meta.json')
            assert sha(b/'tape.npz')==ref['tape_sha'] and sha(b/'raw.npz')==ref['raw_sha']
            dx={};budget=None;blind_zero=[]
            for a in ARMS:
                p=A/'poses/v2'/k/str(s)/a
                if a==NO:
                    assert sha(p/'raw.npz')==ref['raw_sha']
                    score=confidence(b)
                else:
                    m=load(p/'meta.json');name=m['host_run']
                    assert m['diag_sha']==engines[name] and m['label_sha']==sha(A/'blind.json')
                    assert m['gates_sha']==sha(A/name/'gate0/SHA256SUMS')
                    assert (m['name'],m['seed'],m['arm'],m['diagnostic'],m['rate'])==(k,s,a,'FROZEN BLIND',.04)
                    for key in ['input_sha','features_sha','atom_order_sha','atoms_sha','seq_sha','weights','ccd','tape_sha']:assert m[key]==ref[key]
                    for key,file in [('raw_sha','raw.npz'),('conf_sha','raw_conf.json'),('log_sha','steps.json'),('trace_sha','trace.json')]:
                        assert sha(p/file)==m[key]
                    hs=load(p/'trace.json')
                    assert len(hs)==200 and hs[:95]==load(b/'steps.json')[:95]
                    info=load(p/'steps.json');steps=info['steps'];stats=np.asarray(info['guide'])
                    assert info['mode']==('compress' if a==COMP else 'edge')
                    assert info['edges']==(assigned[k]['blind'] if a==BL else assigned[k]['shuffle'] if a==J2 else []) and not info['pocket']
                    assert m['updates']==info['updates']==200 and m['vjps']==info['vjps']==66 and stats.shape==(66,4)
                    assert np.isfinite(stats).all() and (stats[:,3]==0).all() and (stats[:,1]>=0).all()
                    assert all(r['eff_amp']==.04 and not r['pass2'] for r in steps)
                    assert [r['i'] for r in steps]==list(range(94,160))
                    zero=[];vjp0=[];inactive=info.get('inactive_from_blind',[])
                    assert inactive==([] if a==BL else blind_zero), (k,s,a,blind_zero,inactive)
                    for row,z in zip(steps,stats,strict=True):
                        v=row['requested_rms'];w=row['actual_rms']
                        assert abs(v-.04*row['env']*row['t'])<1.e-10 and v>0
                        if row['i'] in inactive:assert z[2]==row['vjp_rms']==w==0
                        else:assert abs(z[2]-min(z[1]/1e-9,1))<1.e-5
                        if z[1]==0:zero.append(row['i']);assert z[2]==row['vjp_rms']==w==0
                        if row['vjp_rms']==0:vjp0.append(row['i']);assert w==0
                        else:assert abs(w/v-1)<1.e-5
                    if a==BL:
                        blind_zero=vjp0
                        assert zero==vjp0
                    else:assert vjp0==blind_zero
                    if k=='8D28' and s in (20270101,20270102) and a in (J2,COMP):
                        joint.append(calibration(k,s,a,ref,p,inactive,dx[BL]))
                    vals=[t['requested_rms'] for t in steps]
                    if budget is None:budget=vals
                    assert budget==vals
                    dx[a]=sum(t['actual_rms'] for t in steps)
                    dose.append(dict(target=k,seed=s,arm=a,host=name,tape=ref['tape_sha'],requested=sum(vals),actual=dx[a],
                                 relative=dx[a]/sum(vals),inactive_from_blind=inactive,zero_direct=zero,zero_vjp=vjp0,vjps=len(steps),max_ligand_force=float(stats[:,3].max())))
                    score=confidence(p)
                    jobs.append((k,s,a,sha(p/'meta.json')))
                inv.append(dict(base='v2',target=k,arm=a,seed=s,tape_sha=ref['tape_sha'],raw_sha=sha(p/'raw.npz'),score=score))
            for m,n in [(BL,J2),(BL,COMP),(J2,COMP)]:
                ratio=dx[m]/dx[n]
                ratios.append(dict(target=k,seed=s,a=m,b=n,ratio=ratio,passed=.90<=ratio<=1.10))
    rank(inv)
    for r in inv:r['w0_rank']=next(a['rank'] for a in inv if a['target']==r['target'] and a['seed']==r['seed'] and a['arm']==NO)
    assert collections.Counter(r['host'] for r in dose)=={'gpubl1':18,'gpubl2':2,'gpubl3':16}
    assert len(inv)==48 and len(jobs)==len(dose)==len(ratios)==36
    assert len(joint)==4 and sum(not q['pass_original'] for q in joint)==2
    verify(A/'gpubl3')
    post=load(A/'gpubl3/verified.json');assert post['verified_after']==4174
    assert set(jobs)=={(r['target'],r['seed'],r['arm'],r['sha']) for r in post['inventory']}
    assert (A/'gpubl2.log').read_text().count('REUSED ')==18
    assert (A/'gpubl3.log').read_text().count('REUSED ')==20
    peers=read(A/'ranks.tsv');assert len(peers)==len(inv)
    for t in peers:
        q,=[r for r in inv if (r['target'],r['arm'],r['seed'])==(t['target'],t['arm'],int(t['seed']))]
        assert q['rank']==int(t['rank']) and q['w0_rank']==int(t['w0_rank']) and q['raw_sha']==t['raw_sha'] and q['tape_sha']==t['tape_sha']
    table(X/'calibration.tsv',joint)
    table(X/'blind_graphs.tsv',tests);table(X/'dose.tsv',dose);table(X/'dose_ratio.tsv',ratios)
    put(X/'rank_blind.json',dict(ranks=inv,gates=gates,before=before,sources=engines,calibration=joint,ratios=ratios,doses=dose))
    print('OK',len(inv),sum(r['vjps'] for r in dose),len(ratios),min(r['ratio'] for r in ratios),max(r['ratio'] for r in ratios),sum(q['passed'] for q in ratios))
if __name__=='__main__':main()
