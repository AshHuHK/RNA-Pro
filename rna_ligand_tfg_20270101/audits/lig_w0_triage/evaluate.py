"""Post-lock offline evaluation on fixed raw predictions; no filtering, no new rank."""
from lig_eval_core import *
from lock import models,guard
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linear_sum_assignment
import time,traceback
CACHE=D/'per_pose'
def inputs():
    guard(D,'ranking.sha256');guard(D,'methods.sha256')
    assert not (D/'SHA256SUMS').exists()
    rows=load(D/'ranking.json')
    assert len(rows)==96 and len(set(r['id'] for r in rows))==96
    return rows
def sample(r):
    assert not any((T/k).exists() for k in ('PAUSE','STOP'))
    p=models[r['base']]/'results'/r['target']/str(r['seed'])/r['arm']/'raw.npz'
    assert sha(p)==r['raw_sha']
    return pred(p,r['target'],2*(r['arm']=='L0_MG2'))
def payloads(rows):
    def send(i,k,x):print(dump(dict(id=i,seq=Q[k]['seq'],xyz=[[m,n,v.tolist()] for (m,n),v in sorted(x.items())])),flush=True)
    for k in Q:send(k,k,reference(k)[0])
    for r in rows:send(r['id'],r['target'],sample(r)[0])
def lw(ann,k,ident):
    ok=resolved(k,reference(k)[0]);m=dict(annotated_bases=len(ok))
    for ch in ('joint','fr','rna'):
        m.update(lw_metrics(ann[k][ch],ann[ident][ch],ok,'' if ch=='joint' else ch+'_'))
    return m
@lru_cache(None)
def mg(k):
    reference(k)
    p=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    b=gemmi.cif.read_file(str(p)).sole_block()
    ids=set()
    for a,op,names in b.find('_pdbx_struct_assembly_gen.',['assembly_id','oper_expression','asym_id_list']):
        if a=='1':
            assert gemmi.cif.as_string(op)=='1'
            ids.update(gemmi.cif.as_string(names).split(','))
    assert Y[k]['RNA'] in ids and Y[k]['lig_asym'] in ids
    got={}
    for row in b.find('_atom_site.','label_asym_id label_comp_id type_symbol occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'.split()):
        ch,c,e,o,u,v,w,num=map(gemmi.cif.as_string,row)
        if num=='1' and ch in ids and c=='MG' and e.upper()=='MG' and float(o)>0:
            if ch not in got or float(o)>got[ch][0]:got[ch]=(float(o),[u,v,w])
    return pts([got[s][1] for s in sorted(got)])
def ion_sites(k,x,u,ions,y,v,metrics):
    # Extra descriptive evaluation only for deposited Mg, no other element substitutions.
    truth=mg(k)
    ca=[(i,"C1'") for i in metrics['pocket1']]
    f=align(*[pts([z[a] for a in ca]) for z in (x,y)])
    dist=ds(f(ions),truth);cnt=len(ions)+len(truth)
    out=dict(mg_true=len(truth),mg_pred=len(ions))
    for lim in (2,3):
        i,j=linear_sum_assignment((dist>lim)*1.e4+dist)
        tp=int((dist[i,j]<=lim).sum())
        out.update({f'mg_tp{lim}':tp,f'mg_f1_{lim}':2*tp/cnt if cnt else None,f'mg_precision{lim}':tp/len(ions) if len(ions) else None,
                    f'mg_recall{lim}':tp/len(truth) if len(truth) else None})
    return out,dist.tolist()
def measure(r):
    k=r['target'];key=Q[k]['ccd'];seq=Q[k]['seq']
    x,u,ions=sample(r)
    y,v=reference(k)
    m=score_frame(x,u,y,v,key)
    m['horn_delta']=crossfit(x,u,y,v,key,m)
    m.update(family=Y[k]['family'],n_nt=len(seq),release=Y[k]['ordinal1'],ccd=key)
    site,q=ion_sites(k,x,u,ions,y,v,m);m.update(site)
    g,d=physical(x,u,ions,seq,key);d['mg_dist']=q;m.update(g)
    # No coordinate edits for either pass. Test each Mg prediction again without ions.
    pb,details=pose(key,u,x,ions,seq)
    no,details0=pose(key,u,x,pts([]),seq) if len(ions) else (pb,details)
    assert pb['stereo_ok']==no['stereo_ok']
    m.update(pb)
    m.update(pb_noion=no['pb_pass'],pb_noion_complete=no['pb_complete'],pb_noion_failed=no['pb_failed'],pb_noion_missing=no['pb_missing'])
    d.update(pb_full=details,pb_noion=details0)
    try:
        m.update(assess_probe({(i-1,a):t for (i,a),t in x.items()},seq),probe_ok=True)
    except Exception:
        m['probe_ok']=False;d['probe_err']=traceback.format_exc()
    m['chemistry']=m['pb_pass'] and m['stereo_ok']
    m['safe']=m['geometry_full'] and m['chemistry']
    m['safe_noion']=m['geometry_noion'] and m['pb_noion'] and m['stereo_ok']
    m['geo2']=m['lrms']<2;m['geo4']=m['lrms']<4
    m['valid']=m['geo2'] and m['safe'];m['valid_noion']=m['geo2'] and m['safe_noion']
    m['valid4']=m['geo4'] and m['safe']
    m['A_geom']=m['pocket_c1']>2.5
    m['B']=m['pocket_c1']<2.5 and not m['geo2']
    m['D']=m['geo2'] and not m['safe']
    return dict(metrics=m,details=d,locked=r)
def save(r):
    dest=CACHE/(r['id']+'.json')
    if dest.exists():
        assert load(dest)['locked']==r
        return r['id']+' cached'
    z=measure(r)
    put(dest,z)
    return r['id']+' done'
def verify_ref():
    checks=[]
    for k in Q:
        x,u=reference(k);g=Q[k]['ccd']
        m=score_frame(x,u,x,u,g)
        assert m['lrms']<1.e-3 and m['pli']==m['lddt30']==1.0
        z=crossfit(x,u,x,u,g,m)
        ch,db=stereo(g,ligand(g,u))
        print('control',k,m['n_c1'],m['n_pocket'],len(mg(k)),ch,db,z,file=sys.stderr)
        checks.append(dict(target=k,ccd=g,full_length=len(Q[k]['seq']),c1=m['n_c1'],pocket=m['n_pocket'],bases=len(resolved(k,x)),
                           mg=len(mg(k)),self_rms=m['lrms'],self_cross=z,ccd_stereo_disagree=ch,ccd_ez_disagree=db))
    return checks
def read_lw(rows):
    ann={}
    with (D/'annotations.jsonl').open() as f:
        for l in f:
            t=json.loads(l)
            assert t['id'] not in ann
            ann[t['id']]=t
            assert set(map(tuple,t['joint']))==set(map(tuple,t['fr']))&set(map(tuple,t['rna']))
    assert set(ann)==set(Q)|{r['id'] for r in rows}
    return ann
def merge(rows):
    ann=read_lw(rows)
    refs=[]
    for k in Q:
        metrics=lw(ann,k,k)
        assert metrics['cww_true']>0 and metrics['cww_f1']==1.
        refs.append(dict(target=k,**metrics))
    data=[]
    for r in rows:
        t=load(CACHE/(r['id']+'.json'));assert t['locked']==r
        m=dict(**r,**t['metrics'],**lw(ann,r['target'],r['id']))
        for q in ('cww','nc17'):m['low_'+q]=m[q+'_true']>=3 and m[q+'_f1']<.5
        m['A_2D']=m['low_cww'] or m['low_nc17'];m['A']=m['A_geom'] or m['A_2D']
        data.append(m)
    assert len(data)==96
    out('reference_pairs',refs);out('seeds',data);put(D/'seeds.json',data)
    print('merged',len(data),'probe',sum(m['probe_ok'] for m in data),'PB',sum(m['pb_complete'] for m in data))
if __name__=='__main__':
    rs=inputs()
    stage=sys.argv[1]
    if stage=='dump_lw':payloads(rs)
    elif stage=='measure':
        q=verify_ref()
        if (D/'ref_self.json').exists():assert q==load(D/'ref_self.json')
        else:put(D/'ref_self.json',q)
        CACHE.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,item in enumerate(pool.map(save,rs),1):print(i,item,flush=True)
    elif stage=='merge':merge(rs)
    elif stage=='repeat':
        # One predeclared L0_MG2 case per ligand, each on a single CPU process.
        for r in rs:
            if r['seed']==20270101 and r['arm']=='L0_MG2' and r['base']=='v1def':
                q=load(CACHE/(r['id']+'.json'));z=measure(r)
                assert dump(q)==dump(z),r['id']
                print(r['id'],'match')
    else:raise ValueError(stage)
