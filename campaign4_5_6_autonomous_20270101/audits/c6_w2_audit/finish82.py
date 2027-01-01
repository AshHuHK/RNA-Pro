"""Immutable-input and output join audit. Run after all workers close."""
from base82 import *
from tabulate82 import A0,A1,A2,A3,O,S,MEAN,legacy,contrasts
def locks():
    for d,names in [(F,('panel.lock','engine.sha256','writer.sha256')),(D,('dispatch.lock','resume.sha256','bench_pins.sha256','cross82.lock'))]:
        for name in names:
            for line in (d/name).read_text().splitlines():
                h,p=line.split(maxsplit=1);check(d/p,h)
    sig=load(D/'review81/packages.json')
    assert verify(A,sig['a']['sha'])==sig['a'] and verify(OM,sig['openmm']['sha'])==sig['openmm']
    dirs=[D/'legacy',D/'fold',D/'paired_cpu',D/'dev_verified',D/'review81',D/'method',INPUT,HP,NEW]+[PRED/m for m in (A1,A2,A3,O)]
    sig['artifacts']={str(d.relative_to(T)):verify(d) for d in dirs}
    for p in (F/'results').glob('*/*/*'):verify(p)
    assert len(list((F/'results').glob('*/*/*/SHA256SUMS')))==36
    assert len(read(D/'tapes.tsv'))==18 and len(read(D/'gates.tsv'))==2
    assert len(read(D/'identity_check.tsv'))==51
    assert all(v['pred_identical']==v['receipt_identical']=='True' for v in read(D/'labels82.tsv')) and len(read(D/'labels82.tsv'))==20
    return sig
def audit():
    z=locks();labels,files=index();devids={r['sha256'] for r in read(A/'manifest.tsv')}
    assert len({sha(f) for f in files.values()})==len(files)==203
    assert labels==load(D/'registry.json')
    fold=load(D/'fold/all.json');old=legacy()
    v=old+fold;assert len(v)==708;ix={(t['key'],t['mode']):t for t in v};assert len(ix)==708
    hp=[];omm=[]
    for k,r in labels.items():
        f=files[k];p=pinned(k);h=sha(f)
        assert sha(p)==h==ix[k,A0]['pose'] and h not in devids
        for mode in [A1,A2]+([A3] if k.startswith('n') else [])+([O] if k[0] in 'mn' else []):
            w=dst(k,mode);a=load(w/'entry.json');y=load(check(w/'receipt.json',a['receipt']));b=ix[k,mode]
            assert (a['output'],a['input'],a['status'])==(b['pose'],h,b['status'])
            assert b['rank']==ix[k,A0]['rank'] and b['seed']==ix[k,A0]['seed']
            if a['output']:check(w/'final.cif',a['output'])
            if mode==O:
                assert y['input_sha']==h and y['method_sha']==sha(OM/'minimize.py')
                if a['ok']:
                    assert y['context_properties']=={'Threads':'1','DeterministicForces':'true'}
                    assert y['status']=='success' and y['output_sha']==b['pose'] and y['platform']=='CPU'
                    assert (y['max_iterations'],y['restraint_k_kcal_mol_A2'],y['seed'],y['tolerance_kj_mol_nm'])==(200,10.,20270101,10.)
                else:assert b['pose'] is None
                if 'energy_rise' in a:assert a['energy_rise']==b.get('energy_rise')
                omm.append(dict(a,energy_change=b.get('delta_E'),energy_rise=b.get('energy_rise'),safe=b.get('safe')))
            else:
                assert a['ok'] and not a['error'] and y['pb_policy']=='on' and y['probe_policy']=='off' and y['device']=='cpu'
                assert y['input_sha256']==h and y['output_sha256']==b['pose'] and y['mode']==mode
                assert a['pkg']==(sha(HP/'SHA256SUMS') if mode==A1 else load(D/'v42_pins.json')['source'])
                if y['status']!='accepted':assert h==b['pose']
                assert y['after']['safe']==b['safe']
                stages=y.get('stages',[]);extra={}
                if stages and mode in (A2,A3):
                    assert [t['hard'] for t in stages]==[24,256,4096]
                    assert all(v['steps']<=n for v,n in zip(stages,[48,72,96]))
                    assert not stages[0]['oh_changed'] and not stages[2]['oh_changed']
                    extra=dict(rescan=stages[1]['oh_rescanned'],switched=stages[1]['oh_changed'])
                hp.append(dict(**a,**extra,iterations=[v.get('steps') for v in stages],safe=b['safe']))
    assert len(hp)==442 and len(omm)==63
    print('sha and joins',len(v),len(hp),len(omm),flush=True)
    assert len(read(D/'RNP_precision.tsv'))==sum(r.get('ok',True) and r['panel']=='RNP' for r in fold)
    assert len(read(D/'global_shift.tsv'))==sum(r.get('ok',True) for r in fold)
    diagnostic=[load(p) for p in sorted((D/'reductions').glob('*.json'))]
    assert all(v['safe']==False and v['ulp']==abs(v['scalar']-v['batch']) for v in diagnostic)
    z.update(scores=len(v),new_rnp=36,repeat_diagnostics=len(diagnostic),dev_hashes=len(devids),distinct_inputs=len(labels),no_identical_dev_cif=True)
    tab(S/'receipts_hp.tsv',hp);tab(S/'receipts_omm.tsv',omm);put(S/'verified.json',z)
def timing():
    times=read(D/'paired_cpu/times.tsv');assert len(times)==51
    rows=[]
    for r in times:
        k=r['key'];m=r['mode'];a=load(dst(k,m)/'entry.json')
        assert a['status']==r['status'] and a['output']==(r['output'] or None) and a['input']==r['input'],(k,m)
        r['identical']=True
        if m!=O:
            r['receipt_equal']=r['receipt']==a['receipt']
        else:
            p=D/'paired_cpu'/k/m;w=dst(k,m)
            left,right=[load(q/'receipt.json') for q in (p,w)]
            r['same_energies']=all(left.get(n)==right.get(n) for n in ['energy_before_kj_mol','energy_after_kj_mol'])
    for kind in ['m','n']:
        for mode in (A1,A2,A3,O):
            ran=[t for t in times if t['key'][0]==kind and t['mode']==mode]
            if not ran:continue
            other={q['key']:q for q in times if q['mode']==O}
            assert all(str(other[t['key']]['cpu'])==t['cpu'] for t in ran)
            rows.append(dict(panel='RNP' if kind=='n' else 'MON',mode=mode,n=len(ran),median_body=statistics.median(float(t['body']) for t in ran),
                median_wall=statistics.median(float(t['wall']) for t in ran) if mode==O else None,
                median_ratio_om_to_method=statistics.median(float(other[t['key']]['body'])/float(t['body']) for t in ran)))
    print('timings',rows,flush=True)
    tab(S/'repeat.tsv',times);tab(S/'time_summary.tsv',rows)
def by_family():
    f=load(D/'fold/all.json');ids={v['pdb']:v['family'] for v in load(M/'inventory.json') if v['name']}
    ids.update({v['id']:v['family'] for v in meta().values()})
    ids.update({v['id']:v['family'] for v in read(U/'b03_panel_audit/Post21.tsv')})
    g=[dict(r,target=ids[r['target']]) for r in f+legacy() if r['panel'] in ['G4','RNP','MON']]
    assert all(len({r['target'] for r in g if r['panel']==pn})==n for pn,n in [('G4',8),('MON',8),('RNP',6)])
    tab(S/'family_contrasts.tsv',contrasts(g))
def seal_root(folder):
    assert folder in (D,F) and not (folder/'SHA256SUMS').exists()
    files=sorted(p for p in folder.rglob('*') if p.is_file() and not set(p.relative_to(folder).parts)&{'runtime','__pycache__'})
    assert all(not p.is_symlink() and p.resolve().is_relative_to(folder) for p in files)
    print('sealing',folder.name,len(files),flush=True)
    text=''.join(sha(p)+'  ./'+str(p.relative_to(folder))+'\n' for p in files)
    save(folder/'SHA256SUMS',text.encode())
    print(folder.name,verify(folder))
if __name__=='__main__':
    if sys.argv[1]=='join':audit();timing();by_family();lock(S);print('tables',verify(S))
    elif sys.argv[1]=='exp':seal_root(F)
    elif sys.argv[1]=='audit':verify(F);verify(S);seal_root(D)
    else:raise ValueError('join|exp|audit')
