"""Independent label-free reconstruction of every locked selection. No scoring imports."""
import json,csv,os,sys,math,re
from pathlib import Path
D=Path(__file__).resolve().parent;T=D.parents[1];E=T/'exp/w2_w3_controls'
sys.path.insert(0,str(E))
from oof_js import A17,SEED,SEL,SEQ_PIN,OOF,OOF_PIN,SRC_PIN,RULES,sha,read,offers,selected
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
A11=T/'exp/w1b_g4_v2'
FAMPIN='fd15fb254b01de3f64cdbe3ea5745755e1342940b09b5cb014dd0a2af0f13d4d'
ROSTER=T/'audits/b03_panel_audit/runlist_Post21.tsv'
def check(d,f='SHA256SUMS'):
    out={}
    for l in (d/f).read_text().splitlines():
        h,p=l.split('  ',1)
        assert len(h)==64 and p not in out and sha(d/p)==h,(d,p)
        out[p]=h
    assert out
    return out
def gate0(job):
    d=job/'gate';check(d);check(job)
    m=read(d/'gate.json')
    assert m['status']=='PASS' and m['model']=='protenix_base_default_v0.5.0'
    assert m['sha256']=='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
    assert m['cycles']==10 and m['steps']==200 and m['verified_before']==m['verified_after']==4092
    assert read(job/'verified.json')['verified_after']==4092
    for label,n in [('all',200),('stride',66)]:
        v=m[label]
        assert v['vjps']==n and v['exact_steps']==200 and v['max_diff']==0 and v['tail_slots']==40 and v['updates']==200
        assert v['max_force_grad_dx']==[0,0,0] and all(u['actual_rms']==0. for u in v['steps'])
        assert sha(d/('zero_'+label+'.npz'))==sha(d/'native.npz')
    for name in ['native.npz','tape.npz']:
        assert sha(d/name)==sha(T/'exp/p0_native_post21/batchA/7Q48/20261231'/name)
def audit_source():
    assert sha(A17/'src/SHA256SUMS')==SRC_PIN
    assert sha(A17/'family_src/SHA256SUMS')==FAMPIN
    assert sha(OOF)==OOF_PIN and sha(ROSTER)==SEQ_PIN
    check(A17/'src');check(A17/'family_src')
    for name in ['engine.py','run_oof.py','guides_oof.py','lock_selection.py']:
        p=A17/'src'/name
        assert not p.is_symlink()
        src=p.read_text();compile(src,str(p),'exec')
        for t in ('oracle_decoys','labels_separate','oof_scores','oof_breakdown','oof_targets','/Post21.tsv','reference/','OOF.md','evaluate.py','family_src','run_family'):
            assert t not in src,(name,t)
    data=read(OOF)
    expected={str(p.relative_to(T)) for p in [ROSTER,OOF,T/'audits/b06_p0_and_kernel_audit/ccd.json',A11/'src/ccd_targets.json']}
    for name,row in data.items():
        if row['candidates']:expected.add(str((A11/'results'/name/str(SEED)/'K2_tape.npz').relative_to(T)))
    return expected
def result_folder(k,n):
    return (A17/'oof'/k/str(SEED)/f'slot{n}' if n else A11/'results'/k/str(SEED)/'K2_NoForceV2_a00')
def verify_choices():
    expected=audit_source()
    assert check(SEL.parent)=={SEL.name:sha(SEL)}
    receipt=read(A17/'oofrun1/verified.json')
    assert set(receipt['external_data'])==expected,receipt['external_data']
    assert read(A17/'famrun1/verified.json')['frozen_selection']==sha(SEL)
    for v in ('oofrun1','famrun1'):gate0(A17/v)
    inv={(r['name'],r['slot']):r for r in receipt['inventory']}
    assert len(inv)==len(receipt['inventory'])==44
    x=read(SEL);known=read(OOF)
    assert x['entity']=='K2' and x['control_slot']==0 and x['no_fold']=='8FYH'
    assert x['targets'].keys()==known.keys()
    allj=offers()
    assert allj.keys()==inv.keys()
    gates=['all_clash_lt15','all_clash_lt20','o3p_gt2','o3p_lt13','o3p_missing','c1_chirality_nonpos','ccd_bond_outliers']
    rows=[];picks={}
    for k,v in known.items():
        choices=x['targets'][k];slots=choices['slots'];n=len(v['candidates'])
        assert [s['slot'] for s in slots]==list(range(n+1))
        assert (n==0)==(k=='8FYH')
        tp=sha(A11/'results'/k/str(SEED)/'K2_tape.npz')
        all_scores={}
        for i,r in enumerate(slots):
            f=result_folder(k,i)
            assert str(f.relative_to(T))==r['directory'] and f.resolve()==f
            hashes=check(f)
            assert sha(f/'SHA256SUMS')==r['manifest_sha256']
            assert hashes['meta.json']==r['meta_sha256'] and hashes['polished_conf.json']==r['polished_conf_sha256']
            assert {key:hashes[key] for key in ('raw.npz','polished.npz','raw_ions.npz','polished_ions.npz')}==r['coord_sha256']
            m=read(f/'meta.json');score=read(f/'polished_conf.json')['ranking_score']
            assert m['name']==k and m['seed']==SEED and not m['oracle'] and m['entity']=='K2' and m['tape_sha']==r['tape_sha']==tp
            assert m['arm']==('CoordTwoStage' if i else 'NoForceV2') and m['eff_amp']==(.12 if i else 0.)
            if i:
                entry=v['candidates'][i-1]
                assert m['slot']==entry['slot']==i and m['rings']==entry['candidate']['rings'] and m['fold']==v['fold']
                assert m['oof_sha']==OOF_PIN and m['src_sha']==SRC_PIN and m['adjacency']==entry['adjacency']
                assert inv[k,i]==dict(name=k,slot=i,tape=tp,sha=sha(f/'SHA256SUMS'))
            else:assert 'rings' not in m
            assert math.isfinite(score) and score==r['ranking_score']
            measured={g:m['polished'][g] for g in gates}
            assert r['gates']==measured and all(type(n) is int and n>=0 for n in measured.values())
            good=sum(measured.values())==0
            assert good==r['eligible']==m['polished']['all_safety_ok']
            if good:all_scores[i]=score
            rows.append(dict(id=k,slot=i,safe=good,score=score,manifest=r['manifest_sha256']))
        ordered=sorted(all_scores,key=lambda i:(all_scores[i],-i),reverse=True)
        conf=next((i for i in ordered if i or not n),None)
        want=dict(zip(RULES,(int(n>0),conf,ordered[0] if ordered else None)))
        assert want==choices['selected']
        assert {t for t,a in want.items() if a is None}==set(choices['failures'])
        picks[k]=want
    assert len(rows)==56
    return dict(n_picked=len(selected()),picks=picks,candidates=rows,external_data=sorted(expected))
def submit():
    assert not (E/'approved.json').exists() and not (D/'SHA256SUMS').exists()
    assert not (T/'STOP').exists() and not (T/'PAUSE').exists()
    doc=(T/'CHANNEL_LOG.md').read_text()
    assert re.findall(r'^## (\d+)\. (\w+)',doc,re.M)[-1]==('17','codex_a')
    master,selection=sys.argv[1:]
    assert master==sha(A17/'SHA256SUMS') and selection==sha(SEL)
    assert sha(A11/'SHA256SUMS')=='ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7'
    receipt=check(A17)
    check(E,'locked.sha256');check(D,'prereg.sha256');check(D,'negatives.sha256')
    assert len(list((A17/'oof').glob('*/*/*/SHA256SUMS')))==44 and len(list((A17/'family').glob('*/*/*/SHA256SUMS')))==18
    rec=verify_choices()
    assert sha(A17/'SHA256SUMS')==master and check(A17)==receipt and sha(SEL)==selection
    (D/'selection_audit.json').write_text(json.dumps(rec,indent=1)+'\n')
    with (E/'approved.json').open('x') as h:
        json.dump(dict(master=master,selection=selection,methods=sha(E/'locked.sha256'),n_picked=rec['n_picked']),h)
        h.write('\n')
    print('PASS source, selections, 44 trajectories and 12 fallback slots',len(receipt),rec['n_picked'],rec['picks'])
if __name__=='__main__':submit()
