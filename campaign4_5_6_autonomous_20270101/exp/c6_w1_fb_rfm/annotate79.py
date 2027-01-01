"""Offline native monomer metrics. Read frozen native ranks and J controls first."""
import sys
sys.path[:0]=['../../audits/c6_w1_audit','../../audits/hp3_w2_audit','../../audits/hp3_w1_audit']
from common import *
import subprocess
import cif62,physical62,shape62,reference,fold
assert F==Path.cwd()
check(F/'lw.py','3395554ad27edfa7a583c4a116e7da719ac11038b88361f1146a42899c822391')
check(F/'foldbench_inputs.json','184248c7c62db7b3f183c12c66ee11a26e184d495a1f9198782288aebf408edf')
desc=load(F/'foldbench_inputs.json');cinv={r['name']:r for r in load(F/'inventory.json') if r['name']}
seqs={z['name']:z['sequences'][0]['rnaSequence']['sequence'] for z in desc}
assert set(seqs)==set(cinv)
cases={name:dict(seq=s,protein='') for name,s in seqs.items()}
cif62.cases=cases;cif62.INPUT=sha(F/'foldbench_inputs.json');cif62.descs=desc;cif62.B=F
cif62.folder=lambda b,n,s:src('F',n,s)
def lwput(node,name,x,mask):
    xyz=[[i,a,p] for (h,i,a),p in sorted(x.items()) if i in mask['lw_ids']]
    put(F/'lw_input'/(node+'.json'),dict(id=node,seq=seqs[name],xyz=xyz))
def ref(name):
    r=cinv[name];seq=seqs[name];b,dt,h=fold.public(r['pdb'])
    assert r['ordinal1']==dt and r['cif']==h and r['scope'] in ('standard','terminal_GTP')
    d,alt=fold.coords(b,{'A'});x={}
    assert alt==r['alt']==0
    for (i,n),(v,c) in d['A'].items():
        if c=='GTP':
            assert i==1 and seq[0]=='G' and r['scope']=='terminal_GTP'
            n={'PA':'P','O1A':'OP1','O2A':'OP2'}.get(n,n)
            if n not in set(itertools.chain(*reference.bonds['G'])):continue
        else:assert seq[i-1]==c
        assert ('r',i,n) not in x
        x['r',i,n]=v
    assert sum(n=="C1'" for g,i,n in x)==len(seq)
    ok=[i for i,c in enumerate(seq,1) if all(('r',i,n) in x for n in reference.baseatoms[c])]
    mask=dict(n_ca=0,n_c1=len(seq),lw_ids=ok)
    lwput('ref_'+name,name,x,mask)
    put(F/'masks'/(name+'.json'),dict(id=r['pdb'],sha=h,ordinal1=dt,mask=mask,n=len(x)))
    return x,mask
def score(v):
    stop();name=v['id'];s=v['seed'];j=('F',name,s);p=src(*j);o=dest(*j)
    verify(o,v['manifest']);assert sha(p/'SHA256SUMS')==v['rawfolder']
    raw,extra=cif62.original('v2',name,s)
    assert extra['ranking_score']==v['score'] and extra['rotations']==200
    q=load(o/'receipt.json');b=(o/'polished.cif').read_bytes()
    assert sha(o/'polished.cif')==q['output_sha256'] and q['input_sha256']==extra['source']
    polish=cif62.decode(name,b)
    assert raw['keys']==polish['keys'] and raw['cat_sha']==polish['cat_sha'] and raw['byte_sha']==polish['byte_sha']
    assert eq(polish['xyz'],arr(o/'with_rollback.npz')['xyz'][0])
    if v['status']!='accepted':assert eq(raw['xyz'],polish['xyz'])
    z=[];y,mask=refs[name]
    for mode,t,gate in [('raw',raw,'before'),('v4',polish,'after')]:
        node=f'{name}_{s}_{mode}'
        x=dict(zip(t['keys'],t['xyz'],strict=True))
        g,detail=physical62.measure(x,seqs[name]);physical62.concordance(g,q[gate])
        shape,diff=shape62.shape(x,y,cases[name],mask)
        lwput(node,name,x,mask)
        put(F/'details'/(node+'.json'),dict(**detail,**diff))
        z.append(dict(name=name,id=cinv[name]['pdb'],seed=s,rank=v['rank'],score=v['score'],node=node,mode=mode,status=mode if mode=='raw' else v['status'],**g,**shape))
    return z,dict(name=name,seed=s,**extra)
def annotate():
    cache={};todo=sorted((F/'lw_input').glob('*.json'));assert len(todo)==63
    with subprocess.Popen(['bash','annotate.sh','lw.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as w:
        for f in todo:
            stop();r=load(f);node=r.pop('id');assert node==f.stem
            hh=hashlib.sha256(dump(r).encode()).hexdigest();p=F/'lw_calls'/f.name
            if p.exists():
                obj=load(p);assert obj['input_hash']==hh
            elif hh in cache:obj=dict(cache[hh],id=node)
            else:
                print(dump(dict(r,id=node)),file=w.stdin,flush=True)
                obj=json.loads(w.stdout.readline());obj['input_hash']=hh
            assert obj['id']==node and set(map(tuple,obj['joint']))==set(map(tuple,obj['rna']))&set(map(tuple,obj['fr']))
            cache[hh]=obj;put(p,obj)
        w.stdin.close();assert w.wait(timeout=90)==0
    print('LW',len(todo),len(cache))
if __name__=='__main__':
    b=verify(F/'blind');j=verify(F/'J_2D_shuf')
    for obj in ('native.json','gpu1a/SHA256SUMS'):
        while not (F/obj).exists():stop();time.sleep(4)
    ranked=load(F/'native.json');assert len(ranked)==27
    for name in seqs:
        vs=[v for v in ranked if v['id']==name]
        assert len(vs)==3 and [r['rank'] for r in sorted(vs,key=lambda q:(-q['score'],q['seed']))]==[1,2,3]
    put(F/'before_scoring.json',dict(locked=sha(F/'native.json'),blind=b,controls=j,protocol=sha(F/'PLAN.md'),strata=sha(F/'declared.tsv')))
    g=F/'gpu1a/gate0';verify(g);verify(F/'gpu1a')
    sent=F/'sentinel_fb01/v2';x,z=cif62.original('v2','fb01',20270301,sent)
    h0=load(g/'gate.json')
    for m in ('full','window'):
        assert h0[m]['max_diff']==0. and h0[m]['exact_steps']==200
    for m in ('native','full','window'):
        assert eq(np.load(g/(m+'.npy'),allow_pickle=False),arr(sent/'raw.npz')['xyz'])
    for m in ('raw.npz','steps.json','input.json','raw_conf.json','raw.cif','features.json','tape.npz'):
        assert sha(sent/m)==sha(src('F','fb01',20270301)/m)
    refs={k:ref(k) for k in seqs}
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(score,ranked))
    geo=sum([r[0] for r in results],[]);checks=[r[1] for r in results]
    put(F/'geometry.json',geo);put(F/'verified.json',checks)
    print('MEASURED',len(geo))
    annotate()
