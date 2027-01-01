from base82 import *
import re,ast,zipfile,gemmi
X=D/'review81'
def seals():
    a=verify(A,'a27f8fbbd4c3e18da4b9160824ebb180d2d4aafa9cfea1cc75de21452d0f73d4')
    o=verify(OM,'5da8bdf2b5a01eae9963a8bc7c9951a0c4e56eeca8b13d17ea9a28f070e3e983')
    assert (a['n'],o['n'])==(1418,615)
    z=verify(NEW,'e6508bea1a5e8a1851d4823047e2492902db94902848e281062afbeb2d49564e')
    print(stamp(),a,o,z,flush=True)
    for folder,fn in [(A,i) for i in ('freeze.sha256','distribution.sha256','candidate_c.sha256','inputs.sha256')]+[(OM,'method.sha256')]:
        for ln in (folder/fn).read_text().splitlines():
            h,f=ln.split(maxsplit=1);check(folder/f,h)
    for f,h in load(D/'v42_pins.json')['files'].items():check(NEW/f,h)
    for fn in ['minimize.py','openmm_cpu.sh']:assert (D/'method'/fn).read_bytes()==(OM/fn).read_bytes()
    wheel=check(A/'dist/hpolish_rna-0.2.0-py3-none-any.whl','17bf69b37adf508137d1e1cccd773be2e00266157acae5d121599838edf4c286')
    members={}
    with zipfile.ZipFile(wheel) as w:
        paths=sorted(p for p in w.namelist() if p.startswith('hpolish_rna/'))
        assert paths==sorted(str(p.relative_to(NEW)) for p in (NEW/'hpolish_rna').rglob('*') if p.is_file())
        for p in paths:
            assert w.read(p)==(NEW/p).read_bytes()
            members[p]=sha(NEW/p)
    c={k:sha(HP/k) if (HP/k).exists() else None for k in members}
    for k in ('hpolish_rna/chemistry.py','hpolish_rna/data/ligands.json','hpolish_rna/data/rna.json'):assert members[k]==c[k]
    return dict(a=a,openmm=o,pkg=z,wheel=sha(wheel),members=members,same_as_010=[k for k in members if members[k]==c[k]])
def dates():
    logs=load(R/'inventory.json');nps=meta();mon=load(M/'inventory.json');use=[]
    for k in logs:use.append((k['target'][:4],k['day'],k['panel']))
    for k in nps.values():use.append((k['id'],k['ordinal1'],'RNP'))
    for k in mon:
        if k['name']:use.append((k['pdb'],k['ordinal1'],'MON'))
    seen={};rows=[]
    for name,day,panel in sorted(set(use)):
        assert '2021-09-30'<day<='2025-06-30' if panel!='PreRegression' else day<='2021-09-30'
        if name not in seen:
            f=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(name+'.cif')
            b=gemmi.cif.read_file(str(f)).sole_block()
            assert [v for i,v in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if i=='1']==[day]
            seen[name]=(day,sha(f))
        assert seen[name][0]==day
        rows.append(dict(panel=panel,pdb=name,ordinal1=day,source=seen[name][1]))
    return rows
def scan(days,dev):
    ids=set([r['pdb'] for r in days]+[r['target'] for r in dev]+[f'rx{i:02}' for i in range(1,7)])
    ids|={'20270401','20270402','20270403','20270301','20270302','20270303','foldbench','/inspire/','c6_w2','panel.tsv'}
    scan=[]
    for p in sorted((NEW/'hpolish_rna').glob('*.py'))+[OM/'minimize.py']:
        src=p.read_text();a=ast.parse(src);bad=[]
        names=[v.value for v in ast.walk(a) if isinstance(v,ast.Constant) and isinstance(v.value,(str,int)) and not isinstance(v.value,bool)]
        for token in ids:
            if any(token.lower() in str(s).lower() for s in names):bad.append(token)
        # Review callsites with possible file and external effects.
        for f in ast.walk(a):
            if isinstance(f,ast.Call):
                call=ast.unparse(f.func)
                if call.rsplit('.',1)[-1] in ('open','exec','eval','run','system','load','loadtxt','read_text','read_bytes','read_file','urlopen','Popen','getenv','fromfile','tofile','connect','import_module'):
                    scan.append(dict(file=p.name,line=f.lineno,call=call,args=ast.unparse(f)[:170]))
            if isinstance(f,ast.FunctionDef) and f.name=='polish_bytes':
                assert [x.arg for x in f.args.args+f.args.kwonlyargs]==['raw','mode','device','ccd_path','pb','probe','tools']
                assert '_reference' not in ast.unparse(f) and 'audit_cif' not in ast.unparse(f)
        assert not bad,(p.name,bad)
    return scan
def developers():
    dev=read(A/'manifest.tsv');assert len(dev)==78 and len(set(r['sha256'] for r in dev))==78
    assert len(set(r['target'] for r in dev if r['panel']=='w0'))==8
    assert set(r['target'] for r in dev if r['panel']=='rnp')==set(['fb04','fb05','fb06','fb07','fb08'])
    assert collections.Counter((r['panel'],r['base']) for r in dev)=={('w0','v2'):24,('w0','v1def'):24,('rnp','v2'):15,('rnp','v1def'):15}
    for r in dev:check(T/r['raw'],r['sha256'])
    poses=read(A/'eval/main/poses.tsv');assert len(poses)==312 and all(v['report_disagrees']=='0' for v in poses)
    for r in poses:
        if r['mode']=='raw':assert r['raw_sha']==r['output_sha'];continue
        u=T/r['source'];check(u/'polished.cif',r['output_sha']);q=load(check(u/'receipt.json',r['receipt_sha']))
        assert q['mode']==r['mode'] and q['input_sha256']==r['raw_sha'] and q['output_sha256']==r['output_sha']
        assert q['probe_policy']=='off' and q['pb_policy']=='on' and q['device']=='cpu' and not q.get('error')
    return dev
def openmm(dev):
    first=read(OM/'manifest.tsv');second={r['case_id']:r for r in read(OM/'repeat.tsv')}
    assert len(first)==len(second)==65
    mon={sha(pinned(k)):k for k in load(D/'registry.json') if k.startswith('m')}
    assert len(mon)==27
    d={r['sha256']:r for r in dev}
    vals=[];count=collections.Counter()
    for a in first:
        i=a['case_id'];b=second[i];h=a['input_sha'];label=a['panel']
        assert a['status']==b['status'] and a['output_sha']==b['output_sha'] and b['input_sha']==h
        for r in (a,b):
            check(OM/r['input'],h)
            if r['status']=='success':check(OM/r['output'],r['output_sha'])
            check(OM/r['receipt'],r['receipt_sha'])
        x,y=[load(OM/r['receipt']) for r in (a,b)]
        assert x.get('error')==y.get('error') and x['status']==a['status']
        if label=='w0':
            assert d[h]['rank']=='1' and d[h]['base']=='v2'
            assert x['status']=='param_fail' and x['stage']=='parameterize_h' and 'No template found' in x['error']
        else:
            assert x['status']=='success' and x['output_sha']==a['output_sha']
            if label=='rnp':assert d[h]['panel']=='rnp'
        count[label,a['status']]+=1
        v=dict(key=mon.get(h),case=i,panel=label,result=a['status'],input=h,output=a['output_sha'],energy_rise=(x['energy_after_kj_mol']>x['energy_before_kj_mol']+.01 if a['status']=='success' else None))
        if label=='monomer':
            o=dst(mon[h],'openmm');r=load(o/'entry.json')
            v['b_output']=r['output'];v['b_equal']=r['output']==a['output_sha']
            assert r['input']==h and r['ok']
        vals.append(v)
    assert count=={('monomer','success'):27,('rnp','success'):30,('w0','param_fail'):8}
    print('OpenMM matches',sum(bool(z.get('b_equal')) for z in vals),count)
    return vals
if __name__=='__main__':
    z=seals();dev=developers();days=dates();calls=scan(days,dev);mm=openmm(dev)
    put(X/'packages.json',z);tab(X/'dates.tsv',days);tab(X/'io.tsv',calls);tab(X/'openmm.tsv',mm)
    lock(X);print(stamp(),verify(X))
