"""Independent benchmark of full, native heavy coordinates using frozen §62 metrics."""
from base82 import *
from vector82 import compare_receipt
import protein82 as prot
sys.path[:0]=[str(B62),str(R)]
import cif62,physical62,shape62,reference,fold,facts,gemmi
assert 'hpolish_rna' not in sys.modules
G=D/'fold';data=load(D/'registry.json')
mons={r['name']:r for r in load(M/'inventory.json') if r['name']};new=meta()
mcase={v['name']:dict(seq=v['sequences'][0]['rnaSequence']['sequence'],protein='') for v in load(M/'foldbench_inputs.json')}
cases={**mcase,**{i:dict(r,inter_residue_contacts_5A=r['RP_res']) for i,r in new.items()}}
oldcase=cif62.cases.copy();oldinput=cif62.INPUT;olddesc=cif62.descs;oldB=cif62.B;oldfolder=cif62.folder
assert mcase['fb01']['seq']==oldcase['fb01']['seq']
def config(kind):
    if kind=='RNP':
        cif62.cases=cases;cif62.INPUT=sha(F/'fb_rnp_exp_inputs.json');cif62.descs=load(F/'fb_rnp_exp_inputs.json');cif62.B=F;cif62.folder=new_path
    elif kind=='MON':
        cif62.cases=cases;cif62.INPUT=sha(M/'foldbench_inputs.json');cif62.descs=load(M/'foldbench_inputs.json');cif62.B=M;cif62.folder=lambda b,n,s:M/'results'/n/str(s)
    else:
        assert kind=='old8UPT'
        cif62.cases=oldcase;cif62.INPUT=oldinput;cif62.descs=olddesc;cif62.B=oldB;cif62.folder=oldfolder
def ref(name):
    rt=cases[name];s=rt['seq'];p=rt['protein']
    if p:
        r=new[name];pub,dt,h=fold.public(r['id']);assert h==r['source_sha']
        b=gemmi.cif.read_file(str(check(fold.RNP/(r['tag']+'.cif'),r['ref_sha']))).sole_block()
        spec=r['local'];refsha=r['ref_sha']
    else:
        r=mons[name];b,dt,h=fold.public(r['pdb']);assert h==r['cif'];spec={'rna':'A'};refsha=h
    assert '2021-09-30'<dt==r['ordinal1']<='2025-06-30'
    m,alt=fold.coords(b,list(spec.values()));y={};dy={}
    for tag,chain in spec.items():
        for (i,n),(pos,c) in m[chain].items():
            g=tag[0];dy[g,i,n]=pos
            if g=='p':assert facts.seq1(c)==p[i-1]
            elif c in 'ACGU':assert s[i-1]==c
            elif c=='GTP':
                assert i==1 and s[i-1]=='G'
                n={'PA':'P','O1A':'OP1','O2A':'OP2'}.get(n,n)
                if n not in set(itertools.chain(*reference.bonds['G'])):continue
            else:assert [r['rc'],i,c] in r['mods']
            assert (g,i,n) not in y;y[g,i,n]=pos
    mask=dict(n_ca=sum(g=='p' and a=='CA' for g,i,a in y),n_c1=sum(g=='r' and a=="C1'" for g,i,a in y))
    assert (mask['n_ca'],mask['n_c1'])==(r.get('ca',0),r.get('c1',len(s)))
    full=set()
    if p:
        order=sorted(dy)
        full=shape62.contacts(np.asarray([dy[j] for j in order]),np.array([g=='p' for g,i,a in order]),np.array([i for g,i,a in order]))
        assert len(full)==r['RP_res']
    put(G/'masks'/(name+'.json'),dict(source_sha=h,ref_sha=refsha,day=dt,**mask,contacts=full,chosen_from_alt=alt,public_alt=r['alt'],n_y=len(y),n_raw_ref=len(dy)))
    return y,mask,full
def available(k):
    v=data[k];return ready(k) and all((dst(k,mode)/'entry.json').exists() for mode in modes(v)[1:])
def modes(v):
    return ['raw']+([] if v['panel']=='old8UPT' else ['openmm'])+['v4_allh','v42_allh']+(['v42_rnp'] if v['panel']=='RNP' else [])
def score(k):
    stop();v=data[k];name=v['name'];s=v['seed'];b=v['base'];kind=v['panel'];cfg=cases[name]
    config(kind);p=pinned(k);h=sha(p);y,mask,full=refs[name];o=G/'cases'/k
    if (o/'summary.json').exists():return load(o/'summary.json')
    raw,extra=cif62.original(b,name,s)
    assert h==extra['source']
    if kind!='old8UPT':assert extra['rotations']==200
    if kind=='MON':
        z,=[r for r in load(M/'native.json') if (r['id'],r['seed'])==(name,s)]
        assert z['rawfolder']==extra['input_sig'] and z['score']==extra['ranking_score']
    top=prot.topology(raw) if raw['prot'] else None;result=[];metrics={}
    for mode in modes(v):
        row=dict(key=k,mode=mode,**v,score=extra['ranking_score'],ordinal1=(new if top else mons)[name]['ordinal1'])
        rec=None;t=raw
        if mode=='raw':row.update(status='raw',pose=h,ok=True)
        else:
            w=dst(k,mode);a=load(w/'entry.json')
            assert (a['key'],a['mode'],a['input'])==(k,mode,h)
            rec=load(check(w/'receipt.json',a['receipt']))
            row.update(status=a['status'],ok=a['ok'],body=a['body'],wall=a['wall'],pose=a['output'],reasons=a.get('reasons',[]))
            if mode=='openmm':
                assert rec['input_sha']==h and rec['method_sha']==sha(D/'method/minimize.py')
                row.update(stage=rec['stage'],solver=a['solver'])
                if not a['ok']:
                    assert not (w/'final.cif').exists()
                    result.append(row);continue
                assert rec['platform']=='CPU' and rec['output_sha']==a['output']
                eb=rec['energy_before_kj_mol'];ea=rec['energy_after_kj_mol']
                row.update(delta_E=ea-eb,energy_rise=ea>eb+.01,elapsed=rec['elapsed_s'],startup=rec['startup_s'])
            else:
                assert rec['mode']==mode and a['ok'] and rec['device']=='cpu'
                assert rec['input_sha256']==h and rec['output_sha256']==a['output']
                if a['status']!='accepted':assert h==a['output']
            t=cif62.decode(name,check(w/'final.cif',a['output']).read_bytes())
            assert t['keys']==raw['keys'] and t['cat_sha']==raw['cat_sha'] and eq(t['plddt'],raw['plddt'])
            if mode in ('v4_allh','v42_allh'):assert t['byte_sha']==raw['byte_sha']
        x=dict(zip(t['keys'],t['xyz'],strict=True))
        if row['pose'] not in metrics:
            g,detail=physical62.measure(x,cfg['seq']);shape,diff=shape62.shape(x,y,cfg,mask)
            if full:
                assert set(diff['ref_contacts'])<=full
                shape['full_fnat']=len(set(diff['pred_contacts'])&full)/len(full)
            metrics[row['pose']]=(g,detail,shape,diff)
        g,detail,shape,diff=metrics[row['pose']];row.update(**g,**shape)
        dct=dict(**detail,**diff)
        if top:
            u,det=prot.inspect(raw,t,top,mode);row.update(u);dct.update(protein=det)
        diff_r=np.linalg.norm(raw['xyz'][raw['prot']:].astype(float)-t['xyz'][t['prot']:].astype(float),axis=1)
        row['max_r']=diff_r.max()
        if mode.startswith('v4'):
            assert row['max_r']<=1.48002
            for test,gate in [(result[0],'before'),(row,'after')]:compare_receipt(physical62,test,rec[gate],raw,t,cfg['seq'],k,mode,gate)
            if mode=='v42_rnp' and rec['status']=='accepted':
                assert rec['after']['protein']['ok']
                assert row['eligible']==rec['after']['protein']['movable_atoms'],(k,row['eligible'],rec['after']['protein'])
        if kind=='MON' and mode in ('raw','v4_allh'):
            z,=[r for r in load(M/'geometry.json') if (r['name'],r['seed'],r['mode'])==(name,s,'raw' if mode=='raw' else 'v4')]
            for f in ('r30','c1','probe_clashes','safe','link_bad','narrow','nb20','nb15','flipped'):assert z[f]==row[f],(k,f,z[f],row[f])
        put(o/(mode+'.json'),dct);result.append(row)
    out=dict(rows=result,provenance=extra);put(o/'summary.json',out);return out
def run():
    global refs
    refs={name:ref(name) for name in cases}
    todo=[k for k in data if k[0]!='p'];assert len(todo)==69
    with ProcessPoolExecutor(2) as pool:
        while todo:
            stop();jobs=[k for k in todo if available(k)]
            if not jobs:time.sleep(5);continue
            for k,y in zip(jobs,pool.map(score,jobs),strict=True):
                todo.remove(k);print(stamp(),k,69-len(todo))
    vs=[];provenance={}
    for k in sorted(data):
        if k[0]=='p':continue
        z=load(G/'cases'/k/'summary.json');vs.extend(z['rows']);provenance[k]=z['provenance']
    def grp(r):return (r['panel'],r['base'],r['name'])
    ranks={}
    for a,group in itertools.groupby(sorted([v for v in vs if v['mode']=='raw'],key=grp),grp):
        group=sorted(group,key=lambda v:(-v['score'],v['seed']));assert len(group)==3
        for i,w in enumerate(group,1):ranks[w['key']]=i
    for w in vs:
        rank=ranks[w['key']];assert w['rank'] in (None,rank);w['rank']=rank
    assert len(vs)==27*4+36*5+6*3
    put(G/'verified.json',provenance);put(G/'all.json',vs);tab(G/'all.tsv',vs);lock(G);print(stamp(),verify(G))
if __name__=='__main__':run()
