"""Campaign 6 A2 offline CPU evaluation. Verified source rosters, fixed denominators."""
from pathlib import Path
import os, sys, csv, io, json, hashlib, tempfile, argparse, multiprocessing, itertools
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from statistics import mean,median

D=Path(__file__).resolve().parent
C=D.parent
T=D.parents[2]
E=T/'exp'
U=T/'audits'
M=E/'c6_w1_fb_rfm'
R=U/'hp3_w2_audit'
L=U/'lig_w0_triage'
W=E/'hp3_w1_dev'
P=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
TMP=D/'runtime'
assert __debug__ and sys.dont_write_bytecode and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and TMP.resolve()==TMP
TMP.mkdir(exist_ok=True)
for k in ('HOME','TMPDIR','TMP','TEMP','NUMBA_CACHE_DIR','XDG_CACHE_HOME','MPLCONFIGDIR'):
    os.environ[k]=str(TMP)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
tempfile.tempdir=str(TMP)
import numpy as np
import gemmi
from scipy.spatial import cKDTree

def guard():
    if any((T/f).exists() for f in ('PAUSE','STOP')): raise SystemExit(3)
    assert not (C/'SHA256SUMS').exists() and not (D/'SHA256SUMS').exists()
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p): return digest(p.read_bytes())
def checked(p,h):
    assert sha(p)==h,p
    return p
def files(p,h):
    return {line[66:].removeprefix("./"):line[:64] for line in checked(p,h).read_text().splitlines()}
def read(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def load(p):return json.loads(p.read_bytes())
def dump(obj):return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else list(v))
def write(p,data):
    with tempfile.NamedTemporaryFile('w',dir=TMP,delete=False) as f:f.write(data)
    os.replace(f.name,p)
def save(p,rows):
    s=io.StringIO();w=csv.DictWriter(s,list(dict.fromkeys(k for row in rows for k in row)),delimiter='\t',lineterminator='\n')
    w.writeheader()
    for row in rows:w.writerow({k:dump(v) if isinstance(v,(list,dict,tuple)) else int(v) if isinstance(v,(bool,np.bool_)) else v for k,v in row.items()})
    write(p,s.getvalue())
guard()
V={'v2':E/'hp3_w2_foldbench_v2','v1def':E/'hp3_w2_foldbench_v1def'}
SIG={M:'fd29b4301e39d5a4cd975ffa568427b4f9a9aaafe75ddff34b80a8fed401328a',
 R:'acb071f7e02bceaa87fa1529b17c97bae2dc9c3cdcb204803e8f6e760f9271e3',
 L:'b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4',
 W:'9b18f69aa29a5d18fff2652d93153e5dc784be593e625afcca755aad2e5c3795',
 V['v2']:'4aaeae8f2a6c47c8403815d1261974faa2fcad169d1a64fe78d8f8e4aa12e610',
 V['v1def']:'a9a7e87bc4b4d56ba5ae8633f72d419b02fdb214530040b317824ec8fc9617d9'}
PINS={p:files(p/'SHA256SUMS',h) for p,h in SIG.items()}
def frozen(root,name):return checked(root/name,PINS[root][name])
for name in ('allatom.py','lig_eval_core.py','graphs.json','deps_eval.sha256'):frozen(L,name)
for p,h in files(L/'deps_eval.sha256',PINS[L]['deps_eval.sha256']).items():checked(Path(p),h)
sys.path.insert(0,str(L))
import lig_eval_core as lig
import allatom as aa
assert lig.posebusters.__version__=='0.7.1'
FB={f'fb{i:02d}' for i in range(4,9)}
W0=set('7E9I 7EOI 7TD7 8Q6N 8U5J 9BZC 8D28 8KHH'.split())
assert set(lig.Q)==set(lig.Y)==W0
META={r['pdb']:r for r in read(frozen(M,'inventory.tsv')) if r['name']}
assert len(META)==9
SEQS={r['name']:r['sequences'][0]['rnaSequence']['sequence'] for r in load(frozen(M,'foldbench_inputs.json'))}
assert set(SEQS)=={q['name'] for q in META.values()}
RINFO={f'fb{i:02d}':r for i,r in enumerate(read(checked(U/'hp3_w1_audit/foldbench_w2_manifest.tsv',
    'e803c32549f9630f0866dccb4e6ab5c151dce67efb0f0828c6486f82739ec503')),1) if f'fb{i:02d}' in FB}
def key(r): return r['panel'],r['base'],r['target'],int(r['seed'])
def catalogue():
    sources={};old={}
    for k,r in META.items():
        for s in range(20270301,20270304):
            sources['monomer','v2',k,s]=frozen(M,f"results/{r['name']}/{s}/raw.cif")
    for b,root in V.items():
        for k in sorted(FB):
            for s in range(20270201,20270204):
                sources['rnp',b,k,s]=frozen(root,f'results/{k}/{s}/raw.cif')
    for r in read(frozen(M,'per_call.tsv')):
        if r['caller']=='joint' and r['mode']=='raw':
            old['monomer','v2',r['id'],int(r['seed'])]=r
    for r in read(frozen(R,'scores.tsv')):
        if r['code'] in FB and r['mode']=='raw':
            old['rnp',r['base'],r['code'],int(r['seed'])]=r
    for r in load(frozen(L,'ranking.json')):
        if (r['base'],r['arm'],r['rank'])!=('v2','L0',1): continue
        k,s=r['target'],int(r['seed'])
        assert k in W0
        src=frozen(W,f'integration/v4_a/v2/{k}/{s}/raw.cif')
        rec=load(frozen(L,'per_pose/'+r['id']+'.json'))
        assert rec['locked']==r
        sources['w0','v2',k,s]=src
        old['w0','v2',k,s]=dict(**rec['metrics'],rank=1)
    assert len(sources)==65 and set(sources)==set(old)
    return sources,old
SOURCES,OLD=catalogue()
def seq(k):
    panel,_,t,_=k
    return SEQS[META[t]['name']] if panel=='monomer' else RINFO[t]['seq'] if panel=='rnp' else lig.Q[t]['seq']
def unpack(b,fields):
    return (tuple(map(gemmi.cif.as_string,row)) for row in b.find('_atom_site.',fields.split()))
def read_cif(data,k):
    panel,base,t,s=k
    b=gemmi.cif.read_string(data).sole_block()
    out={};ids={};ligand={};rna=seq(k);elements=[]
    fields='label_asym_id label_seq_id label_comp_id label_atom_id type_symbol Cartn_x Cartn_y Cartn_z'
    for ch,i,c,a,el,x,y,z in unpack(b,fields):
        v=np.asarray([x,y,z],np.float32)
        assert el.upper() not in ('H','D') and np.isfinite(v).all()
        elements.append((ch,i,c,a,el))
        if panel=='w0' and c==lig.Q[t]['ccd']:
            assert a not in ligand
            ligand[a]=v
            continue
        i=int(i)
        group='r' if c in ('A','U','C','G') else 'p'
        if group=='r':
            assert i>=1 and c==rna[i-1]
        else:
            assert panel=='rnp' and 1<=i<=len(RINFO[t]['protein'])
        assert ids.setdefault(group,ch)==ch and (group,i,a) not in out
        out[group,i,a]=v
    assert len(ids)==(2 if panel=='rnp' else 1) and len(set(ids.values()))==len(ids)
    assert {i for g,i,a in out if g=='r' and a=="C1'"}==set(range(1,len(rna)+1))
    if panel=='w0':
        names=lig.G[lig.Q[t]['ccd']]['names'];assert set(ligand)==set(names)
        u=np.stack([ligand[a] for a in names])
    else:
        assert not ligand
        u=np.empty((0,3),np.float32)
    return out,u,elements

@lru_cache(None)
def reference(panel,t):
    guard()
    if panel=='rnp':
        assert t in FB
        r=RINFO[t];a=load(frozen(R,'masks/'+t+'.json'));mask=a['mask']
        assert mask['target']==r['id'] and mask['ordinal1']==r['ordinal1'] and mask['sha']==r['ref_sha']
        assert '2021-09-30'<mask['ordinal1']<='2025-06-30'
        y={(g,int(i),n):np.asarray(xyz,np.float32) for g,i,n,xyz in a['data']}
        assert len(y)==mask['n']
        return y,mask
    assert panel=='monomer' and t in META
    r=META[t];a=load(frozen(M,'masks/'+r['name']+'.json'))
    assert a['id']==t and a['ordinal1']==r['ordinal1'] and a['sha']==r['cif']
    assert '2021-09-30'<a['ordinal1']<='2025-06-30'
    b=gemmi.cif.read_file(str(checked(P/(t+'.cif'),r['cif']))).sole_block()
    assert [dt for j,dt in b.find('_pdbx_audit_revision_history.',['ordinal','revision_date']) if j=='1']==[r['ordinal1']]
    y={};oc={}
    fields='label_asym_id label_seq_id label_comp_id label_atom_id type_symbol pdbx_PDB_model_num occupancy label_alt_id Cartn_x Cartn_y Cartn_z'
    for ch,i,c,n,el,m,occ,alt,x0,x1,x2 in unpack(b,fields):
        if ch!='A' or m!='1' or float(occ)<=0 or el.upper() in ('H','D'):continue
        if c=="GTP":
            assert int(i)==1 and r["scope"]=="terminal_GTP"
            c="G";n={"PA":"P","O1A":"OP1","O2A":"OP2"}.get(n,n)
            if n not in set(itertools.chain(*lig.BOND["G"])):continue
        idx=("r",int(i),n)
        assert c==SEQS[r['name']][int(i)-1]
        weight=(float(occ),alt in ('','A'))
        if idx in oc and weight<=oc[idx]:continue
        oc[idx]=weight;y[idx]=np.asarray([x0,x1,x2],np.float32)
    assert len(y)==a["n"]
    return y,dict(a['mask'],sha=r['cif'],ordinal1=r['ordinal1'])

def physical(x,rna):
    keys=sorted(x);xyz=np.stack([x[z] for z in keys]);pairs=[];counts=Counter()
    for l,r in sorted(cKDTree(xyz).query_pairs(2.0001)):
        g,i,a=keys[l];h,j,b=keys[r]
        if g==h and (i==j or (j==i+1 and (g,a,b) in [('p','C','N'),('r',"O3'",'P')])):continue
        d=float(lig.norm(xyz[l]-xyz[r]))
        if d<2:
            name=g+g if g==h else 'rp'
            pairs.append([name,keys[l],keys[r],d]);counts[name+'20']+=1
            if d<1.5:counts[name+'15']+=1
    out={cat+lim:counts[cat+lim] for cat in ('rr','rp','pp') for lim in ('15','20')}
    for f in ('15','20'):out['nb'+f]=out['rr'+f]+out['rp'+f]
    flips=[];missing=[];bad=[];links=[];lengths=[]
    for i,c in enumerate(rna,1):
        for a,b in lig.BOND[c]:
            if 'OP3' in (a,b) and ('r',i,'OP3') not in x:continue
            if ('r',i,a) not in x or ('r',i,b) not in x:
                bad.append([i,a,b,None]);continue
            d=float(lig.norm(x['r',i,a]-x['r',i,b]));lengths.append(d)
            if d<1. or d>2.:bad.append([i,a,b,d])
        if i<len(rna):
            if ('r',i,"O3'") in x and ('r',i+1,'P') in x:
                links.append([i,float(lig.norm(x['r',i,"O3'"]-x['r',i+1,'P']))])
            else:missing.append(i)
        for a,neigh in lig.SUGAR.items():
            d=np.stack([x['r',i,b if b!='N9' or c in 'AG' else 'N1']-x['r',i,a] for b in neigh])
            assert d.dtype==np.float32
            vol=float(np.linalg.det(d))
            if vol*lig.IDEAL[c][a]<=0:flips.append([i,a,vol])
    lens=[v for i,v in links]
    out.update(link_min=min(lens),link_max=max(lens),link_missing=len(missing),link_count=len(lens),
               link_short=sum(v<1.3 for v in lens),link_break=sum(v>2. for v in lens),
               narrow=sum(not 1.52<=v<=1.70 for v in lens),bond_bad=len(bad),bond_count=len(lengths),
               bond_min=min(lengths),bond_max=max(lengths),flipped=len(flips),sugar_count=4*len(rna))
    out['link_bad']=sum(out[z] for z in ('link_short','link_break','link_missing'))
    for idx,a in enumerate(lig.SUGAR,1):out['sugar'+str(idx)]=sum(j==a for _,j,_ in flips)
    assert sum(out['sugar'+str(j)] for j in range(1,5))==out['flipped']
    out['rna_safe']=not any(out[n] for n in ('rr20','link_bad','flipped','bond_bad'))
    out['safe']=out['rna_safe'] and not out['rp20']
    out['safe_plus_pp']=out['safe'] and not out['pp20']
    out['safe_narrow']=out['safe'] and not out['narrow']
    return out,dict(pairs=pairs,bond_errors=bad,links=links,link_missing=missing,sugar=flips)

def distances(x,y):
    d=x[:,None,:]-y[None,:,:]
    return np.sqrt(np.einsum('ijk,ijk->ij',d,d))
def shape(x,y,mask):
    common=sorted(x.keys()&y.keys())
    xx,yy=[np.stack([t[k] for k in common]) for t in (x,y)]
    assert xx.dtype==yy.dtype==np.float32
    n=len(common)
    prot=np.asarray([g=='p' for g,i,a in common]);ids=np.asarray([i for g,i,a in common])
    ca=np.asarray([g=='p' and a=='CA' for g,i,a in common])
    c1=np.asarray([g=='r' and a=="C1'" for g,i,a in common])
    assert ca.sum()==mask['n_ca'] and c1.sum()==mask['n_c1']
    out=dict(n_common=n,n_ca=int(ca.sum()),n_c1=int(c1.sum()),
             c1=lig.rms(lig.align(xx[c1],yy[c1])(xx[c1]),yy[c1]))
    if prot.any():
        f=lig.align(xx[ca],yy[ca])
        out.update(ca=lig.rms(f(xx[ca]),yy[ca]),dock_c1=lig.rms(f(xx[c1]),yy[c1]))
        def contacts(v):
            pr=np.flatnonzero(prot);rn=np.flatnonzero(~prot)
            i,j=np.where(distances(v[pr],v[rn])<5)
            return set(zip(ids[pr[i]].tolist(),ids[rn[j]].tolist()))
        ref=contacts(yy);pred=contacts(xx);h=len(ref&pred)
        assert len(ref)
        out.update(n_contacts=len(ref),tp_contacts=h,pred_contacts=len(pred),fnat=h/len(ref),
                   contact_f1=2*h/(len(ref)+len(pred)))
    total=Counter();hits=Counter();uid=ids+prot.astype(int)*10000
    for i in range(0,n,128):
        j=min(i+128,n)
        dy=distances(yy[i:j],yy[i:])
        valid=(dy<30)&(uid[i:j,None]!=uid[None,i:])&(np.arange(i,j)[:,None]<np.arange(i,n)[None,:])
        left=prot[i:j,None];right=prot[None,i:]
        dif=np.abs(dy-distances(xx[i:j],xx[i:]))
        points=sum((dif<t).astype(np.uint8) for t in (.5,1.,2.,4.))
        for typ,m in [('r',~(left|right)),('p',left&right),('i',left!=right)]:
            for lim in (15,30):
                k=typ+str(lim);choose=valid&m
                if lim==15:choose&=dy<15
                total[k]+=int(choose.sum());hits[k]+=int(points[choose].sum())
    for k,n in total.items():
        if n:out['pairs_'+k]=n;out[k]=hits[k]/(4*n)
    assert 'r30' in out and ('i15' in out)==bool(prot.any())
    return out

def measure(k,data,original):
    panel,_,t,_=k
    x,u,ids=read_cif(data,k);x0,u0,ids0=original
    assert ids==ids0 and x.keys()==x0.keys()
    rna=seq(k)
    out,det=physical(x,rna)
    moved={q:float(lig.norm(x[q]-x0[q])) for q in x}
    back={'N','CA','C','O','CB'}
    out['rna_move']=max(moved[q] for q in x if q[0]=='r')
    if panel=='rnp':
        out['protein_move']=max(moved[q] for q in x if q[0]=='p')
        out['backbone_move']=max(moved[q] for q in x if q[0]=='p' and q[2] in back)
        out['sidechain_move']=max(moved[q] for q in x if q[0]=='p' and q[2] not in back)
        out['backbone_changed']=sum(moved[q]!=0 for q in x if q[0]=='p' and q[2] in back)
    rr={(i,a):v for (g,i,a),v in x.items() if g=='r'}
    if panel=='w0':
        assert t in W0
        ccd=lig.Q[t]['ccd'];ions=lig.pts([])
        y,v=lig.reference(t)
        out.update(lig.score_frame(rr,u,y,v,ccd))
        geo,inside=lig.physical(rr,u,ions,rna,ccd)
        pb,report=lig.pose(ccd,u,rr,ions,rna)
        assert geo['rna_ok']==out['rna_safe'] and geo['rr20']==out['rr20'] and geo['tetra_fail']==out['flipped']
        out.update(geo);out.update(pb)
        out.update(safe=geo['geometry_full'] and pb['pb_pass'] and pb['stereo_ok'],r30=out['lddt30'],
                   ligand_move=float(lig.norm(u-u0).max()),ccd=ccd,ordinal1=lig.Y[t]['ordinal1'])
        out['valid']=out['safe'] and out['lrms']<2.
        out['safe_plus_pp']=out['safe']
        out['safe_narrow']=out['safe'] and not out['narrow']
        det.update(ligand=inside,pb=report)
    else:
        y,mask=reference(panel,t)
        out.update(shape(x,y,mask));out.update(ordinal1=mask['ordinal1'],ref_sha=mask['sha'])
    with tempfile.TemporaryDirectory(dir=TMP) as q:
        aa.D=Path(q)
        out.update(aa.assess_probe({(i-1,a):v for (i,a),v in rr.items()},rna))
    return out,det

def compare(k,m):
    old=OLD[k]
    def val(q):
        s=str(q)
        return {'True':1.,'False':0.}[s] if s in ('True','False') else float(s)
    fields='rr15 rr20 rp15 rp20 pp15 pp20 nb15 nb20 flipped sugar1 sugar2 sugar3 sugar4 bond_bad link_bad link_missing link_break link_short narrow safe safe_plus_pp probe_atoms probe_clashes'.split()
    if k[0]=='w0':fields='rr15 rr20 rl15 rl20 ll15 ll20 tetra_fail sugar1 sugar2 sugar3 sugar4 bond_bad missing_link break_link short_link safe valid pb_pass stereo_ok probe_atoms probe_clashes'.split()
    delta={q:val(m[q])-val(old[q]) for q in fields}
    other=['c1','clashscore','r30']+(['ca','dock_c1','fnat','p15','i15'] if k[0]=='rnp' else [])
    if k[0]=='w0':other=['lrms','c1','clashscore','pli','lddt30']
    diff={'delta_'+q:val(m[q])-val(old[q]) for q in other}
    return dict(fields=len(fields),changed=[q for q,d in delta.items() if d],**diff)
def raw_job(r):
    guard()
    k=key(r);src=SOURCES[k];data=src.read_bytes()
    assert digest(data)==r['input_sha'] and data==(C/r['input']).read_bytes()
    original=read_cif(data,k)
    m,details=measure(k,data,original)
    check=compare(k,m)
    return dict(case_id=r['case_id'],rank=int(OLD[k]['rank']),metrics=m,details=details,check=check)

def roster():
    records=read(C/'inputs.tsv')
    assert len(records)==len(SOURCES)==len({r['case_id'] for r in records})==65
    assert {key(r) for r in records}==set(SOURCES)
    for r in records:
        panel,b,t,s=key(r)
        assert r['input']==f"inputs/{r['case_id']}.cif"
        assert not '/' in r['case_id'] and '..' not in r['case_id']
        checked(C/r['input'],r['input_sha'])
        p=E/f'lig_w0_v2/results/{t}/{s}/L0/raw.npz' if panel=='w0' else SOURCES[key(r)]
        assert T/r['source']==p
        checked(p,r['source_sha'])
        assert r['input_sha']==sha(SOURCES[key(r)])
    return records

def pool_run(op,jobs):
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('fork')) as pool:
        results=[]
        for j,row in enumerate(pool.map(op,jobs),1):
            results.append(row)
            if j%10==0:print('Verified',j,'/',len(jobs),flush=True)
    return results
def baseline():
    records=roster()
    results=pool_run(raw_job,records)
    write(D/'raw.jsonl',''.join(dump(row)+'\n' for row in results))
    save(D/'raw_check.tsv',[dict(case_id=r['case_id'],**r['check']) for r in results])
    assert not any(r['check']['changed'] for r in results)
    print('Baselines verified',len(results))
