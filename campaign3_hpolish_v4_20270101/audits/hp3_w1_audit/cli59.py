"""Real module subprocesses with a clean CPU context. Both stdout and written audit records checked."""
import launch59
from c3 import *
from source59 import metadata
import os
TOOLS=Path(os.environ['HPOLISH_PROBE_DIR'])
assert os.environ['PYTHONPATH'].split(':')[0] and Path(os.environ['PYTHONPATH'].split(':')[0]).resolve()==PK
def run(args,expect,tag):
    stop();raw=[sys.executable,'-m','hpolish_rna',*map(str,args)]
    print(tag,stamp(),flush=True)
    p=subprocess.run(raw,capture_output=True,timeout=900)
    if p.returncode!=expect:print(p.returncode,p.stderr.decode()[-600:],p.stdout.decode()[-400:],flush=True)
    assert p.returncode==expect
    return json.loads(p.stdout)
def fresh():
    root=D/'cli';root.mkdir(exist_ok=True)
    slug='p0101';src=D/'inputs'/(slug+'.cif')
    flags=['--mode','v4_allh','--ccd',D/'inputs/graphs.json','--pb','on','--probe','off','--device','cpu']
    rows=[]
    for n in [1,2]:
        out=root/f'K2_{n}.cif';audit=root/f'K2_{n}.json'
        if not (out.exists() and audit.exists()):
            q=run(['polish','--in',src,'--out',out,'--audit-json',audit]+flags,0,'polish'+str(n))
            assert q==load(audit)
        assert sha(out)==sha(D/'pred/v4_allh'/src.name) and sha(audit)==sha(D/'pred/v4_allh'/(slug+'.json'))
        assert metadata(out.read_bytes())[0]==metadata(src.read_bytes())[0]
        rows.append(dict(cmd='polish',item=src.name,exact=True,code=0,sha=sha(out),report=sha(audit)))
    aq=root/'audit.json'
    if not aq.exists():
        q=run(['audit','--cif',out,'--ref',out,'--audit-json',aq,'--probe','on','--pb','on'],0,'audit')
        assert load(aq)==q
    q=load(aq)
    assert q['checks']['safe'] and q['checks']['probe']['status']=='checked' and q['comparison']['matched']==58 and q['comparison']['rna_c1_rmsd']<1.e-4
    rows.append(dict(cmd='audit',item=out.name,code=0,report=sha(aq)))
    ids=['p0021','p0024','p0032','p0033','p0048','p0054','p0055','p0072','p0101']
    t=root/'batch.tsv'
    if not t.exists():table(t,[dict(input='../inputs/'+k+'.cif',id=k) for k in ids])
    folder=root/'out';index=folder/'_summary.json'
    if not index.exists():
        q=run(['batch','--manifest',t,'--out-dir',folder]+flags,1,'batch')
        assert load(index)==q
    q=load(index);assert [r['id'] for r in q['rows']]==ids
    for r in q['rows']:
        s=r['id'];assert not r['error']
        for f in [s+'.cif',s+'.json']:assert sha(folder/f)==sha(D/'pred/v4_allh'/f)
        rows.append(dict(cmd='batch',item=s,exact=True,code=1,status=r['status'],sha=sha(folder/(s+'.cif')),report=sha(folder/(s+'.json'))))
    table(D/'cli.tsv',rows)
def strict():
    src=load(D/'baseline.json');baseline={r['slug']:r for r in src if r['mode']=='raw'}
    regress=[r for r in load(D/'final.json') if r['mode']=='v4_allh' and r['probe_clashes']>baseline[r['slug']]['probe_clashes']]
    root=D/'probe_strict';root.mkdir(exist_ok=True)
    passed=[];plans=[]
    for r in regress:
        k=r['slug'];assert r['status']=='accepted'
        plans.append(dict(id=k,input='../inputs/'+k+'.cif'))
        passed.append(dict(slug=k,panel=r['panel'],base=r['base'],target=r['target'],seed=r['seed'],arm=r['arm'],rank=r['rank'],
                   raw=baseline[k]['probe_clashes'],v4=r['probe_clashes'],raw_safe=baseline[k]['safe'],v4_safe=r['safe'],raw_valid=baseline[k].get('valid'),v4_valid=r.get('valid')))
    if plans:
        t=root/'selected.tsv'
        if not t.exists():table(t,plans)
        dest=root/'batch'
        if not (dest/'_summary.json').exists():
            run(['batch','--manifest',t,'--out-dir',dest,'--ccd',D/'inputs/graphs.json','--mode','v4_allh','--pb','on','--probe','on'],1,'strict_probe')
        for r in passed:
            k=r['slug'];q=load(dest/(k+'.json'))
            assert q['status']=='rollback' and q['reasons']==['PROBE_REGRESSION']
            assert q['before']['probe']['clashes']==r['raw'] and q['candidate']['probe']['clashes']==r['v4']
            assert sha(D/'inputs'/(k+'.cif'))==sha(dest/(k+'.cif'))
        table(D/'strict.tsv',passed)
    put(D/'strict.json',passed)
if __name__=='__main__':fresh() if sys.argv[1]=='first' else strict()
