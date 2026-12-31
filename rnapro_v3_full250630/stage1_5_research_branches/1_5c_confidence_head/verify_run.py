"""Post-flight CPU validator for identical trajectories and weighted gradients."""
from contract import *
import argparse,re
from train_stage15c_confidence_c1 import bench_250
from recovery import runtime_sources

def folder(x):
    check(re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,64}',x),'run directory')
    p=Z/x
    check(not p.is_symlink() and p.resolve().parent==Z,'run location')
    return p
def read(p):
    return json.loads(p.read_text())
def receipt(p,n):
    return read(p/f'head_{n:04d}.json')
def checked(p):
    sums=(p/'SHA256SUMS').read_text().splitlines()
    files={f.name for f in p.iterdir() if f.is_file() and f.name!='SHA256SUMS'}
    for item in sums:
        h,name=item.split('  ',1)
        check(name in files and not (p/name).is_symlink() and sha(p/name)==h,'unverified output '+name)
        files.remove(name)
    check(not files,'unlisted files')
    return sha(p/'SHA256SUMS')

def validate(p,pl):
    pin=checked(p)
    cfg=read(p/'run_config.json')
    summary=read(p/'report.json')
    n=summary['steps']
    check(n==cfg['steps'] and (n in (3,4,5) if cfg['mode']=='native-dryrun' else n==250),'endpoint')
    check(cfg['sources']==runtime_sources() and cfg['tape_sha256']==signature(pl) and cfg['inputs']==pl['pins'],'source mismatch')
    check(summary['generator']==cfg['generator'] and summary['all_generator_tensors_and_buffers_bitwise_unchanged'],'parent drift')
    check(summary['generator']['host_sha']==HOST_SHA and summary['head_registry']==12901966,'frozen generator')
    check(0<summary['exact_changed_elements']==sum(summary['changed_counts'].values())<=12901888,'updated parameters')
    check(summary['changed_counts']['lower_bins']==summary['changed_counts']['upper_bins']==0,'bins changed')
    check(summary['slots']==8*n+2*((94*n)//250) and summary['draws']==4*summary['slots']
          and summary['denoised_draw_steps']==80*summary['slots'],'total work')
    logs=[]
    dates={r['pdb']:r for r in read(Z/'cpu_pkls.json')['records']}
    traces=[]
    for t in range(1,n+1):
        l=read(p/f'step_{t:04d}.json')
        check(l['step']==t and l['lr_applied']==lr(t) and l['ema_decay']==.985,'optimizer schedule')
        check(l['optimizer_registered']==12901966 and l['n_gradient']==12901888 and l['gradient_tensors']==246
              and l['optimizer_state_tensors']==246 and set(l['grad_absent'])=={'lower_bins','upper_bins'},'gradient coverage')
        check(0<l['grad_norm_after']<=1.00001 and math.isfinite(l['gradient_norm']),'clip')
        check([r['rank']for r in l['ranks']]==[0,1],'ranks')
        costs=[];trace=[]
        for r in l['ranks']:
            slots=[s for s in pl['training']if s['step']==t and s['rank']==r['rank']]
            check(not r['tf32'] and 0<r['allocated']<=r['reserved'] and r['free']>0,'memory')
            check(len(slots)==len(r['micros']) and abs(math.fsum(z['weight']for z in r['micros'])-1)<1e-12,'micro weights')
            for sl,m in zip(slots,r['micros'],strict=True):
                check((m['slot'],m['pdb'],m['uid'],m['source'],m['weight'])==
                      (sl['slot_idx'],sl['pdb_id'],sl['uid'],sl['pkl_sha256'],sl['weight']),'source replay')
                d=dates[m['pdb']]
                check(m['date']==d['release_date'] and m['pkl_release_date']==d['pkl_release_date'] and
                      m['template_cutoff']==d['template_cutoff'],'template dates')
                if sl['domain']==AUX or cfg['generator']['main_crop']==512:check(m['L']==sl['crop512'],'crop')
                check((m['cycles'],m['draws'],m['steps'],m['denoised_draw_steps'])==(10,4,20,80),'real denoising')
                check(all(m[k]>0 for k in ('trunk_gpu_s','rollout_gpu_s','objective_gpu_s')),'timing')
                check(len(m['per_draw'])==4,'loss draws')
                for c in m['per_draw']:
                    check(abs(c['loss']-(c['pae']+c['pde']+c['plddt']+.10*c['resolved']))<1e-5*(1+abs(c['loss'])),'loss composition')
                check(m['means']['loss']==math.fsum(c['loss']for c in m['per_draw'])/4,'per-draw weight')
                costs.append(m['weight']*m['means']['loss'])
                trace.append({k:v for k,v in m.items() if k not in ('cpu_seconds','wall_s','wait_seconds','trunk_gpu_s','rollout_gpu_s','objective_gpu_s')})
        check(l['global_loss']==math.fsum(costs)/2,'global loss weighting')
        traces.append(signature(dict(micros=trace,optimizer={k:l[k]for k in ('grad_sha','preclip_sha','ema_sha','live_sha','global_loss','lr_applied')})))
        logs.append(l)
    check(summary['timing']==bench_250(logs),'ETA')
    check(summary['final_ema_sha']==logs[-1]['ema_sha'] and summary['final_live_sha']==logs[-1]['live_sha'],'terminal state')
    for rec in summary['snapshots']:
        check(receipt(p,rec['step'])==rec and sha(p/rec['file'])==rec['sha256'],'sidecar receipt')
    return dict(run=p.name,sums_sha=pin,steps=n,source=cfg['generator'],timing=summary['timing'],traces=traces,slots=summary['slots'],
        actual_updated=summary['exact_changed_elements'],registered=summary['head_registry'],gradient=logs[-1]['n_gradient'],
        final_optimizer=receipt(p,n)['optimizer_sha'],head_sha=summary['final_ema_sha'],live_sha=summary['final_live_sha'],
        peak_by_rank=summary['peak_by_rank'],restored=summary['restored'],sidecar_sha=receipt(p,n)['sha256'])
def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'verify on CPU only')
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=folder)
    ap.add_argument('--against',type=folder)
    a=ap.parse_args()
    pl=plan()
    out=validate(a.run,pl)
    if a.against:
        other=validate(a.against,pl)
        for k in ['steps','source','traces','actual_updated','final_optimizer','head_sha','live_sha']:
            check(out[k]==other[k],'restored trajectory differs in '+k)
        t=out['restored']['step']
        check(out['restored']['input_sha256']==receipt(a.against,t)['sha256'],'restart source')
        out.update(against=a.against.name,verified_recovery=True,recomputed_steps=out['steps']-t)
    print(canon(out))
if __name__=='__main__':main()
