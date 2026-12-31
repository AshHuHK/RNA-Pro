"""Immutable C10 S5/200 bank, S4 prefix and paired S4/20. Offline F/C/FP/CP comparison."""
from contract import *
import argparse, re, bridge
from recovery import seal, runtime_sources,validate
from timer import Timer
from train_stage15c_confidence_c1 import feeding
import engine as e
from engine import torch, conf
import scoring as sc
LOCKED_SEEDS=(20261230,)
PROTOCOL={'cycles':10,'budgets':[[5,200],[4,200],[4,20]],'seeds':list(LOCKED_SEEDS),'method':'shared S4 prefix, one additional draw for S5',
          'mapping':sc.RULE,'version':'C1_W5_W8_prediction_only_v1','scope':'mechanism only, OOF held components, no deployment authorization'}

def local_dir(value):
    check(re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,64}',value),'local directory only')
    return Z/value
def write_pt(path,x):
    with path.open('xb')as h:torch.save(e.move(x,'cpu'),h)
    test=torch.load(path,map_location='cpu',weights_only=True)
    check(e.statehash(test)==e.statehash(x),'serialization parity')
    return sha(path)
def source_digests():
    return {**runtime_sources(),**{n:sha(Z/n) for n in ('scoring.py','summaries.py','timer.py','eval_stage15c_4arms.py')}}
def configuration(a,x,base,slots):
    return dict(protocol=dict(PROTOCOL,seeds=list(a.seeds)),mode=a.panel,model=base,schedule=signature(x),sources=source_digests(),targets=slots)
def requests(slots,seeds):
    for s in slots:
        for seed0 in seeds:
            yield s,seed0,f"{s['pdb_id']}_{seed0}"
@torch.no_grad()
def generate(a,x,base,slots,model,cfg,dev,out):
    check(dev.type!='cpu' or a.panel=='cpu-control','CPU restricted to replay control')
    cfg0=configuration(a,x,base,slots)
    manifest=dict(**cfg0,entries=[])
    emit(out/'protocol.json',cfg0)
    with feeding(slots,a.workers,a.main_window,a.accepted_bridge) as fetch:
        for s in slots:
            with a.timer.record('input',s['pdb_id']):
                inputs,gt,audit,topo=e.unpack(fetch(s),s,dev)
            check(topo is not None and not audit['is_cropped'],'whole input required')
            audit.pop('cpu_seconds',None)
            audit['inputs_sha']=e.statehash(inputs)
            for _,seed0,key in requests([s],a.seeds):
                tag='C1eval|'+key
                with a.timer.record('C10 trunk',key):
                    state,rn=e.trunk(model,inputs,tag)
                contact=conf.compute_contact_prob(distogram_logits=model.host.distogram_head(state['z_trunk']),
                                                **conf.get_bin_params(cfg.loss.distogram))
                entry=dict(key=key,pdb=s['pdb_id'],domain=s['domain'],component=s['comp_id'],seed=seed0,audit=audit,
                           context_file=key+'.context.pt',truth_file=key+'.truth.pt',rollouts={})
                ctx=dict(inputs=inputs,state=state,topology=topo,contact=contact)
                entry['context_sha256']=write_pt(out/entry['context_file'],ctx)
                entry['truth_sha256']=write_pt(out/entry['truth_file'],gt)
                print('context',key,flush=True)
                for steps,n in [(200,5),(20,4)]:
                    with a.timer.record('rollout',key,steps,n):
                        xyz,rec=e.rollout(model.host,state,tag,steps=steps,draws=n)
                    with a.timer.record('original native prediction',key,steps,n):
                        pred,tensors=sc.predictive(model.host.confidence_head,state,xyz,topo,contact,cfg)
                    check(e.statehash(xyz)==rec['rollout_sha'],'coordinates changed')
                    filename=key+f'.S{n}_{steps}.pt'
                    sig=write_pt(out/filename,dict(coordinates=xyz,ids=list(range(n)),seed=seed0,target=key,
                              original_predictions=pred,original_arrays_sha=e.statehash(tensors)))
                    entry['rollouts'][str(steps)]=dict(file=filename,sha256=sig,**rec,
                                prefix4_sha=e.statehash(xyz[:4]),geometry_sha=signature(sc.geometry(xyz,topo)))
                    print('bank',key,steps,n,rec['denoised_draw_steps'],flush=True)
                    del pred,tensors,xyz
                check(entry['rollouts']['200']['noise_groups'][:2]==entry['rollouts']['20']['noise_groups'],'noise prefix')
                manifest['entries'].append(entry)
                del ctx,state
    check(e.frozen_digest(model)==base['frozen_model'],'generator changed')
    emit(out/'bank.json',manifest)
    a.timer.save(out)
    seal(out)
    print('bank sha256',sha(out/'bank.json'),flush=True)

def verified_read(folder,name,h):
    path=folder/name
    check(path.resolve().parent==folder and not path.is_symlink() and sha(path)==h,'bank member')
    return torch.load(path,map_location='cpu',weights_only=True)

@torch.no_grad()
def evaluate(a,x,base,slots,model,head,cfg,dev,bank,out,expected):
    check(not bank.is_symlink() and sha(bank/'bank.json')==expected,'bank SHA')
    m=json.loads((bank/'bank.json').read_text())
    entries=m.pop('entries')
    check(m==configuration(a,x,base,slots),'locked evaluation context')
    jobs=list(requests(slots,a.seeds))
    check(len(entries)==len(jobs),'target coverage')
    side_digest='native-identical-control'
    if a.panel!='cpu-control':
        check(a.sidecar and a.sidecar_sha,'sidecar digest required')
        pt=Path(a.sidecar).resolve()
        check(pt.is_relative_to(Z) and sha(pt)==a.sidecar_sha,'sidecar SHA')
        ck=torch.load(pt,map_location='cpu',weights_only=True)
        validate(e,ck,base,signature(x),ck['step'])
        check(ck['role']==('ema-study' if a.parent_ema else 'native-dryrun'),'checkpoint role')
        check((ck['step']==250 and a.parent_ema) or (ck['step'] in (3,4,5) and a.parent_ema is None),'endpoint')
        check(ck['head_sha']==e.statehash(ck['ema']) and ck['head_sha']!=base['native_head'],'EMA identity')
        head.load_state_dict(ck['ema'],strict=True)
        side_digest=a.sidecar_sha
        del ck
    head.eval().requires_grad_(False)
    results=[]
    for (slot,seed0,key),r in zip(jobs,entries,strict=True):
        check((r['pdb'],r['domain'],r['component'],r['seed'],r['key'])==(slot['pdb_id'],slot['domain'],slot['comp_id'],seed0,key),'panel drift')
        ctx=verified_read(bank,r['context_file'],r['context_sha256'])
        check(e.statehash(ctx['inputs'])==r['audit']['inputs_sha'],'saved input identity')
        state=e.move(ctx['state'],dev);topo=ctx['topology'];contact=ctx['contact'].to(dev)
        for steps,n in [(200,5),(20,4)]:
            info=r['rollouts'][str(steps)]
            data=verified_read(bank,info['file'],info['sha256'])
            coords=data['coordinates'].to(dev)
            check(data['ids']==list(range(n)) and data['seed']==seed0 and data['target']==key,'stable IDs')
            check(e.statehash(coords)==info['rollout_sha'] and e.statehash(coords[:4])==info['prefix4_sha'],'coordinate digest')
            geom=sc.geometry(coords,topo)
            check(signature(geom)==info['geometry_sha'],'geometry drift')
            with a.timer.record('F native self replay',key,steps,n):
                old,oa=sc.predictive(model.host.confidence_head,state,coords,topo,contact,cfg)
            check(old==data['original_predictions'] and e.statehash(oa)==data['original_arrays_sha'],'native self replay')
            with a.timer.record('C head',key,steps,n):
                new,na=sc.predictive(head,state,coords,topo,contact,cfg)
            check(e.statehash(coords)==info['rollout_sha'],'prediction altered coordinates')
            scalars=dict(F=old,C=new)
            with a.timer.record('F C FP CP ranking',key,steps,n):
                ranks={k:sc.rank(scalars,geom,slot['domain'],k)for k in ([5,4] if steps==200 else [4])}
            # No experimental label handle enters the prediction or ranking functions.
            gt=e.move(verified_read(bank,r['truth_file'],r['truth_sha256']),dev)
            with a.timer.record('geometry quality and calibration',key,steps,n):
                quality=sc.quality(state,coords,gt,slot['domain'])
                cal=sc.calibration(cfg,state,coords,gt,dict(F=oa,C=na))
            check(e.statehash(coords)==info['rollout_sha'],'changed predictions')
            for k,arms in ranks.items():
                abilities=[z['utility']for z in quality[:k]]
                for arm,values in arms.items():
                    i=values['selected']
                    values.update(quality=quality[i],geometry=geom[i],regret=max(abilities)-abilities[i],
                                  calibration=cal[arm[0]][i])
                results.append(dict(target=r['pdb'],seed=seed0,component=r['component'],domain=r['domain'],L=r['audit']['L'],
                          steps=steps,S=k,oracle=max(abilities),mean=math.fsum(abilities)/k,
                          draws=list(range(k)),coordinates=e.statehash(coords[:k]),geometry=geom[:k],
                          measures=quality[:k],arms=arms,native_replay_exact=True,
                          calibration={h:q[:k]for h,q in cal.items()},
                          scalar_predictions={h:{u:(v[:k] if isinstance(v,list) else v)for u,v in q.items()}for h,q in scalars.items()}))
            del data,coords,oa,na,gt
        del ctx,state
        print('replayed',key,flush=True)
    check(len(results)==3*len(jobs) and e.frozen_digest(model)==base['frozen_model'],'panel/parent')
    emit(out/'per_target.json',results)
    from summaries import report
    summary=report(results)
    emit(out/'comparison.json',dict(**m,bank_sha=expected,head_sidecar_sha=side_digest,
         control=a.panel=='cpu-control',candidate_order_shared=True,decisions=dict(ranking='UNDETERMINED',teacher='UNDETERMINED'),
         findings=summary))
    a.timer.save(out)
    seal(out)
    print('offline comparison',sha(out/'comparison.json'),flush=True)

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['bank','rescore','cpu-control'])
    p.add_argument('--out',required=True,type=local_dir)
    p.add_argument('--bank',type=local_dir)
    p.add_argument('--bank-sha')
    p.add_argument('--parent-ema',type=Path)
    p.add_argument('--parent-sha')
    p.add_argument('--main-window',type=int,choices=(512,640),default=512)
    p.add_argument('--accepted-640',action='store_true')
    p.add_argument('--sidecar',type=Path)
    p.add_argument('--sidecar-sha')
    p.add_argument('--workers',type=int,default=1,choices=[1,2,3])
    p.add_argument('--bench-rnp',action='store_true',help='native engineering timing only, one reserved RNP and separate seed')
    bridge.args(p)
    a=p.parse_args()
    bridge.validate(a)
    check(not a.bench_rnp or (a.action!='cpu-control' and not a.parent_ema),'timing is native only')
    a.seeds=(20261231,) if a.bench_rnp else LOCKED_SEEDS
    check((a.main_window==640)==a.accepted_640,'parent decision')
    x=plan();check(x==json.loads((Z/'schedule_c1.json').read_text()),'tape')
    if a.action=='cpu-control':
        check(not os.environ.get('CUDA_VISIBLE_DEVICES') and not a.sidecar and not a.parent_ema,'CPU control only')
        a.panel='cpu-control';slots=x['panel'][21:22];a.seeds=(20261229,)
        dev=torch.device('cpu');torch.set_num_threads(3)
    else:
        check(torch.cuda.device_count()==1,'single visible evaluation device')
        dev=torch.device('cuda',0);torch.cuda.set_device(dev)
        a.panel='mechanism-24';slots=x['panel']
        if a.bench_rnp:
            a.panel='timing-1';slots=slots[11:12]
            check(slots[0]['pdb_id']=='7q4l' and slots[0]['domain']=='RNP','timing panel')
    if a.action=='rescore':check(a.bank and a.bank_sha and a.sidecar and a.sidecar_sha,'pin both bank and sidecar')
    else:check(not any([a.bank,a.bank_sha,a.sidecar,a.sidecar_sha]),'bank is generated before sidecar evaluation')
    a.out.mkdir(exist_ok=False)
    a.timer=Timer(torch,dev,a.action)
    with a.timer.record('initialize'):
        model,head,cfg,base=e.build(dev,a.parent_ema,a.parent_sha,a.main_window,a.bridge_ema,a.bridge_sha)
    if a.action in ('bank','cpu-control'):
        generate(a,x,base,slots,model,cfg,dev,a.out)
    if a.action=='cpu-control':
        a.timer=Timer(torch,dev,'cpu-rescore')
        dest=a.out/'replay'
        dest.mkdir()
        evaluate(a,x,base,slots,model,head,cfg,dev,a.out,dest,sha(a.out/'bank.json'))
    if a.action=='rescore':
        evaluate(a,x,base,slots,model,head,cfg,dev,a.bank,a.out,a.bank_sha)
if __name__=='__main__':run()
