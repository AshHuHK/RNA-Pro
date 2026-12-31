"""C-W1-5. Historical internal diagnosis, never a model selection or deployment path."""
from engine import *
import argparse
PANEL_SHA='b887e62984427fe1014fb85ca31245715d2326078f8aa65b26cde34eae97e196'
HEAD_SHA='ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd'
ARMS=('native','conditioned_step0','ema2500','ema3500')
def reference(g):
    q=strict(exact(E/'diagnostics.json',PANEL_SHA))
    need(q['scope']==SCOPE and q['input_pins']=={str(p):v for p,v in PINS.items()},'panel scope')
    need([r['pdb_id'] for r in q['panel']]==list(PANEL) and len(q['records'])==len(PANEL),'panel identity')
    for row in q['panel']:g.preflight(row)
    g.expected=q['feature_pins']
    return q

def score_after_selection(bio,xyz):
    """Independent internal health indicators. Not a production geometry gate."""
    from scipy.spatial.distance import cdist
    aa=bio['atom_array']
    rna=aa.is_rna.astype(bool)
    names=aa.atom_name.astype(str)
    resolved=aa.is_resolved.astype(bool)
    idx=np.flatnonzero((names=="C1'")&rna&resolved)
    need(len(idx)>=2 and np.isfinite(aa.coord[idx]).all(),'C1 anchors')
    ref=cdist(aa.coord[idx],aa.coord[idx]);d=cdist(xyz[idx],xyz[idx])
    mask=(ref<30.)&~np.eye(len(idx),dtype=bool)
    counts=mask.sum(1);ok=counts>0
    need(ok.any(),'no C1 neighbors')
    delta=np.abs(d-ref)
    value=sum(((delta<h)&mask).sum(1) for h in (.5,1.,2.,4.))
    lddt=float(np.mean(value[ok]/(4*counts[ok])))
    links=[]
    for a,b in aa.bonds.as_array()[:,:2]:
        if not (rna[a] and rna[b]):continue
        if (names[a],names[b])==('P',"O3'"):a,b=b,a
        if (names[a],names[b])==("O3'",'P'):
            need(aa.asym_id_int[a]==aa.asym_id_int[b] and aa.res_id[a]+1==aa.res_id[b],'unexpected linkage')
            links.append(math.dist(xyz[a],xyz[b]))
    need(len(links)>0,'no observed backbone links')
    return dict(c1_lddt_30A=lddt,n_resolved_c1=len(idx),n_scored_c1=int(ok.sum()),
                n_input_o3p=len(links),o3p_outside_145_178=sum(not 1.45<=d<=1.78 for d in links),
                o3p_outside_152_170=sum(not 1.52<=d<=1.70 for d in links))

def check_inputs(info,exp,active):
    expected=dict(exp)
    if not active:expected['conditions']=None
    if encode(expected)!=encode(info):
        diff=[k for k in set(info)|set(exp) if expected.get(k)!=info.get(k)]
        raise ValueError('changed diagnostic features: '+str(diff))

def test_negative(g,doc):
    results={}
    for k,v in [('pdb_id','unknown'),('release_date','2099-01-01'),('release_date',None),
                ('pkl_sha256',''),('pkl_sha256','0'*64),('bioassembly_pkl','other'),('domain','bad')]:
        row={**doc['panel'][0],k:v}
        try:g.preflight(row)
        except ValueError:results[f'{k}-{len(results)}']=True
        else:raise ValueError('manifest mutation accepted')
    q=dt.date(2025,6,30);until=q-dt.timedelta(days=60)
    for k,d,obsolete,expected in [('aaaa',until,set(),False),('bbbb',until,set(),True),
             ('cccc',until+dt.timedelta(days=1),set(),False),('dddd',until,{'dddd'},False),('eeee',None,set(),False)]:
        results['donor_'+k]=eligible({k:d} if d is not None else {},'aaaa',q,obsolete,k)==expected
    for k in ('rfm_sha256','s_sha256','file_sha256','mode','T'):
        ex=doc['records'][0]
        altered={**ex,'conditions':{**ex['conditions'],k:None}}
        try:check_inputs(altered,ex,True)
        except ValueError:results[k]=True
        else:raise ValueError('changed condition accepted')
    need(all(results.values()),'negative control')
    return results

def observed_code():
    src={}
    for m in tuple(sys.modules.values()):
        filename=vars(m).get('__file__') if isinstance(m,types.ModuleType) else None
        if filename and filename.endswith('.py'):
            path=Path(filename)
            if path.parent in CODE or path.is_relative_to(PT):src[str(path)]=file_sha(path)
    src[str(OM/'stage1f_omniv2_msa_train.py')]=PINS[OM/'stage1f_omniv2_msa_train.py']
    return src

def cpu():
    setup()
    need(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    g=Boundary();g.metadata();doc=reference(g)
    controls=test_negative(g,doc)
    import torch
    need(not torch.cuda.is_initialized(),'CUDA initialized')
    prof=(1,1,2);device=torch.device('cpu')
    h,cfg=host_model(device,prof)
    need(head_sha(h)==HEAD_SHA,'host head')
    arms={}
    for k in ('native','conditioned_step0'):
        active=k!='native'
        model=j2(h) if active else None
        f,rn,panel=make(g,active)
        rows=[]
        for i,row in enumerate(panel):
            data,info,t=build(g,f,rn,row)
            check_inputs(info,doc['records'][i],active)
            result=dict(pdb_id=row['pdb_id'],feature_receipt=info,prepare_s=t)
            if i==0:
                pred,x=infer(h,cfg,model,data,info,device,prof)
                pred['post_selection']=score_after_selection(data[0],x[pred['top1_idx']])
                result['forward']=pred
            rows.append(result)
            print(k,row['pdb_id'],'verified',flush=True)
            del data
        arms[k]=rows
        need(head_sha(h)==HEAD_SHA and not torch.cuda.is_initialized() and not g.denied,'CPU guard')
        if active:check_frozen(model)
    need(g.extra==doc['feature_pins'],'feature inventory')
    a,b=[v[0]['forward'] for v in arms.values()]
    for k in ('ranking_scores','rna_mean_plddt','xyz_sha256','post_selection'):need(a[k]==b[k],'CPU step0 parity')
    for k in ('msa_rng_sha256','diffusion_rng_sha256'):need(a['audit'][k]==b['audit'][k],'matched RNG')
    need(b['audit']['rnet2_cycles'][0]['residual_rms']==0.,'Step0 residual')
    result=dict(scope=SCOPE,panel_sha256=PANEL_SHA,profile=prof,host_sha256=HOST_SHA,head_sha256=HEAD_SHA,
        frozen_sha256=model.frozen_sha256,cpu_only=True,forward_targets=[PANEL[0]],feature_targets=list(PANEL),
        cpu_parity=True,passed=True,arms=arms,checks=controls,code=observed_code())
    return result

def gpu(arm,tag,approval):
    setup()
    need(arm in ARMS and bool(approval)==arm.startswith('ema'),'external approval needed only for EMA')
    need(re.fullmatch(r'[a-z0-9_]{1,48}',tag) and os.environ.get('CUDA_VISIBLE_DEVICES') in ('0','1'),'GPU tag')
    start=time.perf_counter()
    g=Boundary()
    seal=sums((E/'SHA256SUMS').read_bytes())
    control=strict(exact(E/'cpu_check.json',seal['cpu_check.json']))
    need(control['passed'] and control['head_sha256']==HEAD_SHA and control['panel_sha256']==PANEL_SHA,'missing CPU control')
    for path,dg in control['code'].items():exact(Path(path),dg)
    if arm!='native':
        full=strict(exact(E/'full6107_check.json',seal['full6107_check.json']))
        need(full['passed'] and full['n_bindings']==6107 and full['binding_sha256']==PINS[BIND],'prior audit')
    g.metadata();doc=reference(g)
    out=E/'runs'/('NON_PRODUCTION_DEBUG_'+tag+'_'+arm)
    need(out.resolve()==out and not out.exists(),'fresh output required')
    import torch
    need(torch.cuda.device_count()==1 and 'H800' in torch.cuda.get_device_name(0),'requires one assigned H800')
    profile=(10,5,200);dev=torch.device('cuda:0')
    host,cfg=host_model(dev,profile)
    need(head_sha(host)==HEAD_SHA,'native head mismatch')
    active=arm!='native'
    model=j2(host) if active else None
    ema=None
    if model is not None:
        need(model.frozen_sha256==control['frozen_sha256'],'frozen hash mismatch')
        if arm.startswith('ema'):ema=lock_ema(g,model,int(arm[3:]),approval)
    need(head_sha(host)==HEAD_SHA,'loaded head changed')
    f,rn,panel=make(g,active)
    artifacts={};records=[]
    setup_time=time.perf_counter()-start
    for i,row in enumerate(panel):
        data,info,pre=build(g,f,rn,row)
        check_inputs(info,doc['records'][i],active)
        pred,x=infer(host,cfg,model,data,info,dev,profile)
        pred['post_selection']=score_after_selection(data[0],x[pred['top1_idx']])
        if model is not None:check_frozen(model)
        need(head_sha(host)==HEAD_SHA and not g.denied,'model protection')
        need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,'precision drift')
        buf=io.BytesIO()
        np.savez(buf,coordinates=x,ranking_scores=np.asarray(pred['ranking_scores'],np.float64),draw_id=np.arange(5))
        key=f"NON_PRODUCTION_DEBUG_{row['pdb_id']}.npz"
        artifacts[key]=buf.getvalue()
        records.append(dict(pdb_id=row['pdb_id'],feature_receipt=info,prepare_s=pre,forward=pred,archive=key,archive_sha256=sha(artifacts[key])))
        print(arm,row['pdb_id'],pred['timing_forward_s'],'s',flush=True)
        del data
    need(g.extra==doc['feature_pins'],'incomplete feature audit')
    elapsed=time.perf_counter()-start
    aggregate=sum(v['forward']['timing_forward_s']for v in records)
    receipt=dict(scope=SCOPE,panel_sha256=PANEL_SHA,arm=arm,host_sha256=HOST_SHA,head_sha256=HEAD_SHA,ema=ema,
            profile=profile,device=torch.cuda.get_device_name(0),cuda_device=os.environ['CUDA_VISIBLE_DEVICES'],
            records=records,setup_s=setup_time,forward_total_s=aggregate,forward_draws_per_s=len(records)*5/aggregate,
            wall_through_diagnostics_s=elapsed,tf32=False,dtype='fp32',unrepaired=True,tbm=False,
            code=observed_code(),script_sums_sha256=file_sha(E/'SHA256SUMS'))
    artifacts['NON_PRODUCTION_DEBUG_receipt.json']=encode(receipt)
    out.mkdir(parents=True,exist_ok=False)
    for k,v in artifacts.items():(out/k).write_bytes(v)
    (out/'SHA256SUMS').write_text(''.join(f'{sha(v)}  {k}\n' for k,v in sorted(artifacts.items())))
    print('receipt',out,sha(artifacts['NON_PRODUCTION_DEBUG_receipt.json']),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('arm',choices=(*ARMS,'cpu'))
    a.add_argument('--tag')
    a.add_argument('--checkpoint-sums')
    args=a.parse_args()
    if args.arm=='cpu':
        need(not args.tag and not args.checkpoint_sums,'CPU options')
        report=cpu()
        output=E/'cpu_check.json'
        if output.exists():
            previous=strict(output.read_bytes())
            for v in (report,previous):
                for seq in v['arms'].values():
                    for x in seq:
                        x.pop('prepare_s')
                        if 'forward' in x:x['forward'].pop('timing_forward_s')
            need(encode(report)==encode(previous),'CPU verification mismatch')
        else:output.write_bytes(encode(report))
        print('CPU PASS',file_sha(output))
    else:gpu(args.arm,args.tag,args.checkpoint_sums)

